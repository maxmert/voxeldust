//! The Transfer Saga FSM — THE single owner of a transfer's lifecycle (the cure for
//! R1: the old system had no owner, no timeouts, no compensation, and one lost ack
//! wedged a player forever).
//!
//! PURE: `step(state, event) -> (state', actions)` — no I/O, no clocks, no channels.
//! The orchestrator wraps it with persistence (group-committed WAL at the two
//! crash-critical points) and at-least-once delivery; the harness drives it with a
//! virtual clock and fault injection. Proptests below assert global properties:
//! totality (no event panics in any state), terminality (every run ends `Done` or
//! `Aborted`), and the compensation invariant (a frozen source is ALWAYS thawed or
//! committed — never left frozen).
//!
//! Pipeline (integration resolution of the 3-way COMMIT conflict):
//! ```text
//! [AwaitProvision →] Preparing → Cutting → Freezing → CommittingCas → Swapping
//!        → Demoting → Promoting → Releasing → Done
//! any pre-CAS failure → Aborting (thaw if frozen, abort the dest) → Aborted
//! ```
//! The directory CAS is the commit point; everything after it is forward-only.
//! Source authority is retained until the CAS wins — a failed/slow destination
//! always returns the player to a live source (B2: never "warp into nothing").

use serde::{Deserialize, Serialize};
use vd_core::entity_kind::DurabilityClass;
use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId, SessionId, TransferId};
use vd_wire::intershard::TRANSIENT_BATCH_STEP;
use vd_wire::seams::directory::DirectoryKey;
use vd_wire::seams::transfer_control::{PrepareReject, PrepareResult, TransferControl};

/// Immutable per-saga context, fixed at creation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SagaCtx {
    pub transfer: TransferId,
    pub session: SessionId,
    pub subject: DirectoryKey,
    /// The fence the subject held when the saga was created — the CAS expectation.
    pub expected_fence: Fence,
    pub source: NodeId,
    pub dest: NodeId,
    /// HR2: the durability class drives the commit fan-out on ONE machinery —
    /// `Durable` rides the full per-entity FSM to a directory CAS; `Transient`
    /// (debris/projectiles) commits via the BATCHED `TransientGo` go-token (one
    /// orchestrator fsync per batch, not per item). Carried here so the persisted
    /// checkpoint and the FSM proptests are class-aware from the first transfer.
    pub class: DurabilityClass,
    /// ★ THE EXTERIOR WALK (the ruler switch; owner-approved 2026-09-03). The subject is a driven child's
    /// EXTERIOR — the authorship of its placement — moving from one parent's shard to another's. The
    /// same FSM, minus every gateway step: no session to prepare, cut, freeze at the gateway, swap the
    /// route of, or release. `start` opens at the source flush, the CAS win goes straight to the demote,
    /// and the promote ack ends it. `false` for every occupant crossing, which is byte-identical.
    pub exterior: bool,
    /// Warp-class transfers must await destination provisioning first.
    pub needs_provision: bool,
    /// The realms the subject crosses BETWEEN (1d.1): stamped onto the `StubCrossing` envelope the
    /// saga emits to the dest at commit. Carried VERBATIM (the saga never matches on realm — HR3);
    /// the dest finds the adopted dot by entity, so these are faithful provenance, not a key.
    pub from_realm: RealmId,
    pub to_realm: RealmId,
    /// ★DEAD FIELD — threaded VERBATIM from `CrossingRequest.to_parent`, whose consumer
    /// (`rebind_pose_to_dest`) has since been DELETED (D-PLACE-1): nothing reads it on the saga path;
    /// the RECEIVER forms an `Area` dest's frame from its own roster at adopt (`place_arriving_pose`).
    /// Kept because the saga ctx mirrors the frozen wire carriers (postcard is positional); flag-day
    /// removal ledgered D-WIRE-1. `None` for every non-crossing construction. ★ A loose hand-over carries its
    /// request's value too (slice 2's part 2f; the step 1 plan's §3.73 item 4), so each grant of one id is the same
    /// grant, byte for byte.
    pub to_parent: Option<RealmId>,
}

/// The saga deadline budget (Slice 2a) — the ONE home for the two timeout thresholds (HR "no magic
/// numbers"; never an inline literal in the producer). Two values because the FSM's `Timeout` splits
/// by phase into two RISK CLASSES:
/// - `redrive_deadline_ticks` — the CHEAP, idempotent re-drive of a POST-COMMIT step (re-emit a
///   Demote/Promote/crossing the consumer re-acks WITHOUT re-effect). Firing "early" on a merely-slow
///   saga costs nothing, so this can be tight (fast recovery from a lost saga-ack).
/// - `abort_deadline_ticks` — the DESTRUCTIVE pre-freeze/freeze/compensation timeout (aborts a
///   possibly-healthy player back to the source). MUST be sized FAR above the deployment's worst-case
///   healthy pre-freeze round-trip, else a slow-but-alive link triggers an abort storm. ⚠️ INTERIM: a
///   fixed tick deadline is NOT a crash-vs-slow discriminator (only a kill emits `NodeUnreachable`);
///   the real trigger is lease-lapse liveness (D-3, owed). Sized per deployment as
///   `ceil(MULT · (round_trip + retry_delay + 2·max_extra_delay + stagger))`, MULT ≥ 1.5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SagaTuning {
    pub redrive_deadline_ticks: u64,
    pub abort_deadline_ticks: u64,
}

/// DEV/test deadline defaults — the lockstep-capstone-safe values (worst healthy post-commit dwell
/// ≈ 3 ticks ≪ 8; worst healthy pre-freeze dwell ≈ 3 ≪ 24). PRODUCTION sets both explicitly from
/// config (`OrchestratorConfig.saga`, env-driven in the bin) per the false-timeout formula — NEVER a
/// `0` (which would fire every tick = abort storm), which is why `SagaTuning` derives no zero Default.
pub const DEFAULT_REDRIVE_DEADLINE_TICKS: u64 = 8;
pub const DEFAULT_ABORT_DEADLINE_TICKS: u64 = 24;

impl Default for SagaTuning {
    fn default() -> SagaTuning {
        SagaTuning {
            redrive_deadline_ticks: DEFAULT_REDRIVE_DEADLINE_TICKS,
            abort_deadline_ticks: DEFAULT_ABORT_DEADLINE_TICKS,
        }
    }
}

/// A mis-tuned [`SagaTuning`] — rejected LOUD at boot, never a silent abort storm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SagaTuningError {
    #[error(
        "saga deadline must be >= 1 tick (a 0-tick deadline fires EVERY scan = an abort storm)"
    )]
    ZeroDeadline,
    #[error(
        "abort_deadline_ticks ({abort}) must be >= redrive_deadline_ticks ({redrive}): the \
         DESTRUCTIVE abort deadline must never be tighter than the cheap re-drive"
    )]
    AbortTighterThanRedrive { redrive: u64, abort: u64 },
}

impl SagaTuning {
    /// Reject a mis-tuned budget at boot (the bin calls this after reading the env). Both deadlines
    /// must be ≥ 1 (a 0 fires every scan tick — the catastrophic abort storm), and the DESTRUCTIVE
    /// `abort_deadline_ticks` must be ≥ the cheap `redrive_deadline_ticks` (an abort tighter than the
    /// re-drive would abort a healthy saga before it ever re-drove). The bitwise `|` keeps both
    /// zero-check operands covered (HR5). The defaults + every in-process rig satisfy this trivially.
    ///
    /// # Errors
    /// [`SagaTuningError`] for a 0 deadline or an abort-below-redrive ordering.
    pub fn validate(&self) -> Result<(), SagaTuningError> {
        if (self.redrive_deadline_ticks < 1) | (self.abort_deadline_ticks < 1) {
            return Err(SagaTuningError::ZeroDeadline);
        }
        if self.abort_deadline_ticks < self.redrive_deadline_ticks {
            return Err(SagaTuningError::AbortTighterThanRedrive {
                redrive: self.redrive_deadline_ticks,
                abort: self.abort_deadline_ticks,
            });
        }
        Ok(())
    }
}

/// THE ARMED CROSSING-REQUEST TTL (D-WORLD-2 cure) — the window after which a still-standing
/// `RequestInFlight` latch re-emits its `CrossingRequest`, DERIVED from the saga deadline family the
/// way [`crate::rlm::derive_arrival_shield_ticks`] derives, never a literal. A re-drive must never
/// race a LIVE-but-slow saga (the re-emit is absorbed idempotently, but firing inside a healthy
/// window would be noise and would let the exhaustion abort below pre-empt a saga that is merely
/// slow), so the window is the worst HEALTHY resolve a started crossing saga can take: one
/// destructive pre-CAS budget (`abort_deadline_ticks`) plus one cheap re-drive per post-commit phase
/// (`POST_COMMIT_STEPS · redrive_deadline_ticks`) — the exact saga term the arrival shield uses —
/// `+ 1` to make the bound strict. Saturating into the `u32` config field
/// (`StubConfig::request_ttl_ticks`); defaults derive to `24 + 4·8 + 1 = 57`.
#[must_use]
pub fn derive_request_ttl_ticks(saga: &SagaTuning) -> u32 {
    let ticks = saga
        .abort_deadline_ticks
        .saturating_add(crate::rlm::POST_COMMIT_STEPS.saturating_mul(saga.redrive_deadline_ticks))
        .saturating_add(1);
    u32::try_from(ticks).unwrap_or(u32::MAX)
}

/// THE CROSSING RE-DRIVE BUDGET (D-WORLD-2 cure) — how many ttl re-drives a stranded latch spends
/// before the source declares the dest UNRESOLVABLE and takes the LOCAL pre-CAS abort (clear the
/// latch, bump the attempt, arm the containment cooldown; the entity stays simulated at the source).
/// DERIVED as the saga's own patience ratio — as many cheap re-drive windows as fit inside one
/// destructive abort budget (`abort_deadline_ticks / redrive_deadline_ticks`; defaults derive to
/// `24 / 8 = 3`). The `.max(1)` floors a degenerate hand-built pair at one honest re-drive, and the
/// `.max(1)` on the divisor keeps a (validate-rejected) zero redrive deadline from panicking here.
/// Total strand-to-self-heal bound: `(budget + 1) · ttl` ticks (`4 · 57 = 228` at the defaults).
#[must_use]
pub fn derive_crossing_redrive_budget(saga: &SagaTuning) -> u32 {
    let ratio = saga.abort_deadline_ticks / saga.redrive_deadline_ticks.max(1);
    u32::try_from(ratio.max(1)).unwrap_or(u32::MAX)
}

/// ★ THE RE-DRIVES THAT A ROW OUTLIVES (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 5.3, ★ CORRECTED by
/// §3.68 item 1): a hand-over's rows at a shard live this many of the saga's re-drive periods after its last NEW row
/// there, so a step that the fabric loses this many times less one in a row still meets its row. The track's choice
/// under PH30, named once here.
pub const ROWS_LIFE_REDRIVES: u64 = 32;

/// ★ THE ROWS' LIFE W (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 items 2.4 and 5.3, ★ CORRECTED by §3.68
/// item 1): how many local ticks a shard keeps a hand-over's rows after its last NEW row there, how long a placing step
/// waits for its head, and how long a crossing waits for its dot (`StubConfig::rows_life_ticks`). DERIVED from the
/// saga's own re-drive period, never a literal:
/// `ROWS_LIFE_REDRIVES · redrive_deadline_ticks`; the defaults derive to `32 · 8 = 256` (about 5 s at 50 Hz). It
/// saturates into the `u32` config field, as [`derive_request_ttl_ticks`] does.
///
/// Example: a copy of a crate's batch that the fabric loses 31 times in a row still meets its row at the galaxy's
/// shard.
#[must_use]
pub fn derive_rows_life_ticks(saga: &SagaTuning) -> u32 {
    u32::try_from(ROWS_LIFE_REDRIVES.saturating_mul(saga.redrive_deadline_ticks))
        .unwrap_or(u32::MAX)
}

/// D-3 dead-vs-slow discriminator tuning (ONE reviewed home, beside [`SagaTuning`]). A peer is
/// confirmed dead only after `n_consecutive_unreachable` `NodeUnreachable` notices with NO intervening
/// word of it — so a single recoverable blip toward a HEALTHY peer never confirms it dead (the CSCALE-1
/// cure). Defaults reproduce the kill-only behavior (`n_consecutive_unreachable == 1`).
///
/// ★ THE NOTICES HAVE NO WINDOW OF TIME (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 1; FOUND by the sweep of
/// random faults). A word of the peer takes its notices back, and so does its link where it answers again (F8-15a), so
/// notices that stand are one silence, however far apart they came. Before, they had to fall inside 30 ticks, and only
/// the first three of a silence are that close together; where the orchestrator hung for half a second between them, the
/// peer's death was never confirmed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LivenessTuning {
    /// Consecutive `NodeUnreachable` notices (no intervening word) required before a peer's dead bit
    /// flips. `1` = the kill-only stand-in of the rigs. Prod ≥ 3 (survives a transient blip).
    pub n_consecutive_unreachable: u32,
}

/// DEV/test liveness default — kill-only-equivalent (`n_consecutive_unreachable == 1`), so a default
/// cluster confirms a permanent kill exactly as the pre-D-3 stand-in did and every existing crash cell
/// stays byte-identical. PRODUCTION sets `n_consecutive_unreachable` ≥ 3 from env (the CSCALE-1 margin).
impl Default for LivenessTuning {
    fn default() -> LivenessTuning {
        LivenessTuning {
            n_consecutive_unreachable: 1,
        }
    }
}

/// A mis-tuned [`LivenessTuning`] — rejected LOUD at boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LivenessTuningError {
    #[error(
        "n_consecutive_unreachable must be >= 1 (0 would confirm a peer dead with no evidence)"
    )]
    ZeroConsecutive,
}

impl LivenessTuning {
    /// Reject a budget that would confirm a peer dead with no evidence.
    ///
    /// # Errors
    /// [`LivenessTuningError::ZeroConsecutive`] for a zero confirmation count.
    pub fn validate(&self) -> Result<(), LivenessTuningError> {
        if self.n_consecutive_unreachable == 0 {
            return Err(LivenessTuningError::ZeroConsecutive);
        }
        Ok(())
    }

    /// The CLOUD dead-vs-slow set (cloud-ready k3d Slice 2): `n = 3` (CSCALE-1: survives a transient blip).
    ///
    /// It is NOT the split-brain safety budget: `should_reap` reassigns a lapsed key only PAST
    /// `lease_expires + max` (universe ticks), sized in
    /// [`DirectoryTuning::cloud`](crate::directory::DirectoryTuning::cloud) so `ttl+max > THETA_MAX*grace` — THAT
    /// is the two-clock-domain margin. Pairs with [`DirectoryTuning::cloud`](crate::directory::DirectoryTuning::cloud).
    #[must_use]
    pub const fn cloud() -> LivenessTuning {
        LivenessTuning {
            n_consecutive_unreachable: 3,
        }
    }
}

/// The sub-phase of the D-7d transient post-commit tail ([`SagaState::BatchHandoff`]): which
/// choreography ack the saga is awaiting. Each phase has ONE pending egress the producer re-emits on a
/// `Timeout` (idempotent — the shard journals by `(transfer, step)`), and any phase resolves on a
/// dead-participant notice (the D-7d kill cells). The transient analogue of the durable
/// `Demoting`→`Promoting`→`Releasing` walk, but driven by the shard↔shard adopt-before-drop acks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BatchHandoffPhase {
    /// Awaiting the dest's `BatchAdopted` (it now holds the batch as the uncounted `Arriving` tier).
    AwaitAdopt,
    /// Awaiting the source's `DropApplied`(release): it flipped `Held→Departing` (now uncounted).
    AwaitRelease,
    /// Awaiting the dest's `DropApplied`(promote-confirm): `Arriving→Held` (the dest now counts it).
    AwaitPromote,
    /// Awaiting the source's `SourceRetired` (the new D-7d ack): it dropped the retained `Departing`
    /// copy — the choreography is complete and the saga may tombstone.
    ///
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1 (lllllllllllll)): A LOOSE THING'S HAND-OVER ENDS
    /// ONLY WHERE ITS SOURCE HOLDS NO COPY OF IT, OR CAN HOLD NONE. The promote alone comes here too, and the saga leaves
    /// this phase in two ways alone: the source says that it holds no copy (`SourceRetired`), or it can hold none any more
    /// (`SourceUnreachable`: its process ended, or another computer holds the realm that the thing left). A source that is
    /// only cut off keeps the saga here (`SourceSilent`). Example: System 7's computer is cut off for a minute while its
    /// crate flies into the galaxy, and the galaxy takes the crate alone. System 7's computer still holds the old crate.
    /// Behind the heal the saga tells it so, and the old crate goes before anybody sees two crates.
    AwaitComplete,
    /// ★ D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61): the source is dead after the adopt, so
    /// the orchestrator promotes the destination alone and waits here for the destination's proof (`DestDropApplied`).
    /// A timeout sends the promote again; a dead destination ends the saga with the abandon, as in every phase. The
    /// saga stays live until the promote acts, so an acknowledgement that the destination sent before the promote
    /// came meets a live saga and never brings a discard. Appended last, so a stored saga reads the older phases
    /// unchanged. Example: System 7 dies after the galaxy adopted its crate; the saga promotes the galaxy's copy and
    /// waits for the galaxy's proof.
    ///
    /// ★ CORRECTED (F8-16c; §3.125, rule B-9): "dead" is what the orchestrator hears, and a computer that is only cut off
    /// reads the same. So the proof goes on to `AwaitComplete` and not to the end, and a destination that holds no copy
    /// goes on to `KeepAtSource`: the source can hold the only one.
    PromoteAlone,
    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b); D-PHYS-1 (hhhhhhh)): the destination refused the batch
    /// (it cannot place its thing), so the orchestrator tells the source to keep the thing and waits here for the
    /// source's acknowledgement (`SourceKept`). A timeout sends the keep again. The destination holds nothing of the
    /// batch, so its death changes nothing here; the source's death past its budget is the loss before the adopt, as
    /// in `AwaitAdopt`. Appended last, so a stored saga reads the older phases unchanged. Example: System 7 refused a
    /// crate that floated out of a hull whose realm still named System 7 as its parent; the ship's shard keeps the
    /// crate, and the saga ends at its acknowledgement.
    ///
    /// ★ F8-16c (§3.125, rule B-9): two more ways come here, and in both the source can hold the only copy: a source that is
    /// silent before the adopt, and the promote alone whose destination holds no copy (it started again behind its adopt).
    /// A source that is only cut off keeps the saga here (`SourceSilent`). Example: System 7's computer is cut off, the
    /// galaxy's computer took the crate and starts again. Nobody holds the crate but System 7's computer. Behind the heal
    /// the saga tells it to keep the crate, and the crate crosses anew.
    KeepAtSource,
}

/// The saga's phase. Serializable: the two durable checkpoints persist it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SagaState {
    /// Waiting for the destination shard to exist (warp class only).
    AwaitProvision,
    /// `PrepareSubscribe` issued; awaiting ghost-ready / spatial verdict.
    Preparing,
    /// `RequestCut` issued; awaiting the client's confirmed CUT_MARKER seq.
    Cutting,
    /// `FreezeSource` + `FlushSource` issued. The POSE-BEFORE-PROMOTE gate: the commit (CAS) is
    /// reachable only once BOTH conditions land, in either order — `frozen_drained` (the gateway's
    /// `SourceFrozen` input-drain watermark) AND `flushed` (the source shipped its pose via
    /// `SourceFlushed`). A lost flush therefore BLOCKS the commit; the machine can never emit a
    /// poseless crossing (closing the silent-pose-loss hole). 1d.1.
    ///
    /// `marker_seq` is the gateway's placeholder until the record comes, and from then on the newest input that the record
    /// holds (★ F8-16a, rule 18).
    Freezing {
        marker_seq: u64,
        frozen_drained: Option<u64>,
        flushed: bool,
    },
    /// The directory CAS is in flight — THE commit point. `marker_seq`: the newest input that the source's record holds;
    /// `drained_seq`: the newest one that the gateway gave the source before its cut.
    CommittingCas { marker_seq: u64, drained_seq: u64 },
    /// TRANSIENT (D-7) SHORT-PATH commit: the batched `TransientGo` go-token is in flight (HR2 — the
    /// SAME commit point + `CasWon` feedback as the durable CAS, fanned out by `commit_action`).
    /// Entered DIRECTLY by `start` for a Transient subject (skipping Prepare/Cut/Freeze — a
    /// session-less batch has no client cut, no per-subject pose flush). `CasWon` ends it at `Done`
    /// with NO Swapping/Demoting/Promoting: the source→dest set hand-off is the shard↔shard
    /// adopt-before-drop choreography (the runtime's `BatchAdopted`→`TransientDrop`), not an FSM tail.
    /// `step_id` is the batch's `(transfer, step)` idempotency phase ([`TRANSIENT_BATCH_STEP`]).
    BatchCommitting { step_id: u32 },
    /// TRANSIENT (D-7d) POST-COMMIT TAIL: the go-token committed; the saga is NOT yet tombstoned but
    /// owns the adopt-before-drop choreography to its terminal — the transient twin of the durable
    /// `Demoting`/`Promoting` tail (HR2: ONE recovery machinery, the SAME `scan_deadlines` producer
    /// re-drives both). Replaces the D-7a/b/c tombstone-at-commit + ledger-driven handlers: keeping the
    /// saga alive is exactly what lets the producer see a stranded handoff and inject the dead-resolution
    /// (the D-7d kill cells). `new_fence` is the committed go-token fence (the SOLE promote authority,
    /// carried VERBATIM into every choreography egress — re-anchors the dest even with the source dead).
    BatchHandoff {
        phase: BatchHandoffPhase,
        new_fence: Fence,
    },
    /// CAS won: the gateway route swap (`CommitAuthority`) is in flight.
    Swapping { new_fence: Fence },
    /// Authority flipped; the saga has pushed the ORDERED `Demote` to the source — the
    /// fence-enforced `Owned→Frozen→Ghost` that REPLACES the 1c.8 cooperative poll (D-2).
    /// Awaiting the source's `DemoteAcked` (proof-of-freeze) BEFORE the dest is promoted — the
    /// binding demote-before-promote ordering. `dest_delivered` LATCHES an early `DestDelivered`:
    /// the gateway's standing delivery watermark can fire while still here (the dest is already
    /// delivering from its autonomous adopt-promote, retained in 1d.5b.1), so it is captured now
    /// and carried into `Promoting` — the release gate can never lose it (no park). 1d.5b.1.
    Demoting {
        new_fence: Fence,
        dest_delivered: bool,
    },
    /// `DemoteAcked` landed: the saga pushed the ordered `Promote` to the dest. The source
    /// subscription is RELEASED only once BOTH the dest acked the promote (`promote_acked`) AND
    /// delivered ≥1 frame to every observer (`dest_delivered`) — the seamless no-vanish gate (the
    /// FORK-0a overlap held through the dest's first frame). The two conditions land in either
    /// order; `promoting_advance` fires `ReleaseSubscribe` only when both are true. 1d.5b.1.
    Promoting {
        new_fence: Fence,
        promote_acked: bool,
        dest_delivered: bool,
        /// D-37 Slice 2d: `Some(target)` iff this `Promoting` was reached via a forward RE-HOME
        /// (`ReHoming → CasWon`), carrying the LIVE re-home target so a `Promoting` `Timeout`
        /// re-drives the dedicated `A::ReHomeAdopt → target` (the SELF-SUFFICIENT orchestrator
        /// re-drive egress) instead of `A::Promote → ctx.dest` — which is the confirmed-dead
        /// original dest a re-home fired BECAUSE of. `None` for a normal demote-promote `Promoting`
        /// (the Timeout re-emits the ordered Promote). Without this field the re-home ADOPT was a
        /// producer-less phase leaning on transport at-least-once (DEFERRED D-6 precondition 1 / D-37).
        rehome_target: Option<NodeId>,
    },
    /// D-37 forward re-home: the committed owner was permanently KILLED, so the saga is re-targeting the
    /// subject onto a LIVE capability-matched shard `target`. `ReHomeCommit` is in flight (the directory
    /// CAS at `prev_fence` → `prev_fence+1` naming `target`); its `CasWon` advances to `Promoting{target}`
    /// plus the `ReHome` adopt, while `CasLost` (someone else won the key — rule 3) terminates as a clean
    /// no-op. `prev_fence` is the fence the dead owner was committed at (the CAS expectation). Reached from
    /// `Promoting` via the producer-injected `ReHomeTo` once the dead dest is confirmed and the abort budget
    /// elapsed. ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (c)): ALSO once a run of the first destination's
    /// answers "no copy" is as old as the abort budget (the destination is alive and holds no copy).
    ReHoming { target: NodeId, prev_fence: Fence },
    /// `ReleaseSubscribe` issued for the source subscription.
    Releasing { new_fence: Fence },
    /// Terminal success.
    Done { new_fence: Fence },
    /// Compensation in flight: thaw the source if frozen, abort the destination.
    Aborting {
        reason: AbortReason,
        /// `ThawSource` is outstanding (the FreezeSource compensator).
        awaiting_thaw: bool,
        /// `AbortTransfer` (dest teardown) is outstanding.
        awaiting_abort_ack: bool,
    },
    /// Terminal failure: the subject is alive and authoritative on the SOURCE.
    Aborted { reason: AbortReason },
    /// ★ F8-11 PART A (ruling PH80; the step 1 plan's §3.110 part A (a)): the re-home of a run of "no copy" answers
    /// (`ReHomeAfterDemote`) is in its commit, as in `ReHoming`: the directory's CAS at `prev_fence` naming `target`.
    /// Its `CasWon` orders the first destination to demote and waits in `ReHomeDemoting`, or adopts at once where the
    /// first destination is the target; its `CasLost` ends it as in `ReHoming`.
    ReHomingAfterDemote { target: NodeId, prev_fence: Fence },
    /// ★ F8-11 PART A (§3.110 part A (b) and (c)): the re-home of a run of "no copy" answers committed at `new_fence`
    /// naming `target`, and the first destination (`ctx.dest`) is ordered to demote at that fence. The target adopts
    /// only at the first destination's `DemoteAck` (only that shard's acknowledgement moves the state), or at its
    /// latched death past D-3's reassign horizon (`DestUnreachable`). A deadline sends the order again. No shard holds
    /// the thing here, as in `Demoting`: a crossing's demote before its promote, for a re-home. Example: a late promote
    /// flipped the galaxy's copy of a player just before the re-home's commit; System 7 lands the player only after the
    /// galaxy demoted that copy, so no tick has two shards that hold the player.
    ReHomeDemoting { new_fence: Fence, target: NodeId },
}

/// Why a saga aborted. Typed end-to-end (client feedback derives from this).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AbortReason {
    ProvisionFailed,
    ProvisionTimeout,
    PrepareRejected(PrepareReject),
    PrepareTimeout,
    CutTimeout,
    FreezeTimeout,
    /// The CAS lost: someone else moved the fence — this saga no-ops (rule 3).
    CasLost,
    /// Operator/system requested cancellation before the commit point.
    Cancelled,
    /// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): the hand-over's session ended before its commit (the client
    /// logged out, or the reaper revoked the lease of its gateway), so no gateway answers the walk again. The hand-over
    /// clears its lock at once, and the subject's record goes ([`SagaAction::EndSession`]).
    SessionEnded,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): a standing re-home whose thing is not lost
    /// ([`SagaEvent::NotLost`]).
    NotLost,
}

/// Everything the saga can observe. Delivery is at-least-once: every handler is
/// idempotent (duplicates and stale events are no-ops).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SagaEvent {
    ProvisionReady,
    ProvisionFailed,
    Prepared(PrepareResult),
    CutConfirmed {
        marker_seq: u64,
    },
    SourceFrozen {
        drained_seq: u64,
    },
    /// The SOURCE shipped its authoritative pose (the reply to `FlushSource`). The pose itself
    /// rides the runtime wrapper (`LiveSaga.flushed_pose`), NOT this event — the FSM stays
    /// pose-free; `drained_seq` is the newest input that the record holds. ★ Where the gateway cut the stick behind a
    /// later one, the commit takes the cut back to it (F8-16a, rule 18; [`goes_back_to_the_record`]).
    SourceFlushed {
        drained_seq: u64,
    },
    CasWon {
        new_fence: Fence,
    },
    CasLost {
        current: Fence,
    },
    RouteSwapped,
    /// 1d.5b.1 (D-2) — the source acked it demoted `Owned→Frozen→Ghost` and stopped simulating
    /// (proof-of-freeze, the reply to the ordered `Demote`). Drives `Demoting → Promoting` (the
    /// dest promote is reachable ONLY after this — demote-before-promote).
    DemoteAcked,
    /// 1d.5b.1 (D-2) — the dest acked it holds the promote (the reply to the ordered `Promote`).
    /// One half of the `Promoting → Releasing` gate (with `DestDelivered`).
    PromoteAcked,
    /// 1d.5b.1 (D-2) — the gateway's STANDING delivery watermark: the dest delivered ≥1 frame to
    /// every current observer. Latched in `Demoting` (it can arrive before `DemoteAcked`) and the
    /// other half of the `Promoting → Releasing` gate — the source sub releases only AFTER the dest
    /// is delivered+rendered (the seamless no-vanish property).
    DestDelivered,
    Released,
    SourceThawed,
    DestAborted,
    /// D-7d transient post-commit tail (`BatchHandoff`) — the adopt-before-drop acks routed through
    /// `deliver` to advance the phase (replacing the D-7a/b/c ledger-driven read-only handlers). The
    /// dest adopted the batch (uncounted `Arriving`) → drives `AwaitAdopt→AwaitRelease`.
    BatchAdopted,
    /// D-7d — the SOURCE acked its release `DropApplied`(`TRANSIENT_RELEASE_STEP`): `Held→Departing`
    /// (now uncounted) → drives `AwaitRelease→AwaitPromote` (the dest promote is reachable only now —
    /// the source is uncounted BEFORE the dest counts, so the holder set is never `{source, dest}`).
    SourceDropApplied,
    /// D-7d — the DEST acked its promote-confirm `DropApplied`(`TRANSIENT_DROP_STEP`): `Arriving→Held`
    /// (the dest now counts it) → drives `AwaitPromote→AwaitComplete`. ★ F8-16c (§3.125, rule B-9): from the promote alone
    /// too, and from `AwaitAdopt`: there the destination says that it holds the thing by this very hand-over already (a late
    /// request started an ended hand-over a second time).
    DestDropApplied,
    /// D-7d — the SOURCE acked it RETIRED the retained `Departing` copy (`TRANSIENT_COMPLETE_STEP`, the
    /// NEW ack `on_release_complete` now emits): the choreography is complete → `AwaitComplete→Done`.
    SourceRetired,
    /// D-7d DEAD-RESOLUTION — `scan_deadlines` learned (via a kill-only `NodeUnreachable`) that the
    /// SOURCE is unreachable while the saga is in a POST-adopt `BatchHandoff` phase
    /// (`AwaitRelease`/`AwaitPromote`/`AwaitComplete`) AND the redrive deadline elapsed: the dest already
    /// adopted, so self-promote it from the go-token (zero loss). Terminal on first fire. Distinct from
    /// [`SourceUnreachablePreAdopt`] (the producer emits this ONLY for a post-adopt phase; a stale one
    /// reaching `AwaitAdopt` falls through the terminal-absorb no-op catch-all).
    /// ★ CORRECTED by D2b (slice 2; the step 1 plan's §3.61): no longer terminal from `AwaitRelease` or
    /// `AwaitPromote` — the saga sends the promote and waits in `BatchHandoffPhase::PromoteAlone` for the proof. The
    /// producer emits it once (`PromoteAlone` is not a post-adopt phase it resolves); a stale one there is a no-op.
    /// ★ CORRECTED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): in `AwaitComplete` it comes only where the
    /// source can hold no copy any more (its process ended, or another computer holds the realm that the thing left), and
    /// it ends the saga there. So a source that ended before the promote's proof gives it twice in one hand-over: the
    /// promote alone, then the end.
    SourceUnreachable,
    /// R-6d3c — the SOURCE is confirmed unreachable while the saga is in `BatchHandoff::AwaitAdopt`
    /// (PRE-adopt: the dest never received the batch). Distinct from [`SourceUnreachable`] (post-adopt,
    /// self-promote): this resolves as an ACCOUNTED LOSS — discard-to-dest + count — NEVER a self-promote
    /// of an empty dest. Terminal on first fire (the producer emits it ONLY for `AwaitAdopt`; a stale one
    /// reaching a post-adopt phase falls through the terminal-absorb no-op catch-all).
    /// ★ F8-10: in `KeepAtSource` too. ★ CORRECTED (F8-16c; §3.125, rule B-9): in both phases only where the source can hold
    /// no copy any more. The thing is lost there, and it is counted. A source that is only cut off gives `SourceSilent`.
    SourceUnreachablePreAdopt,
    /// D-7d — the DEST is unreachable mid-`BatchHandoff`: the only promote target is gone, so ABANDON
    /// the source's retained copy as an accounted loss-within-budget. Terminal on first fire.
    DestUnreachable,
    /// The phase's adaptive deadline (k·RTT, hard-capped) elapsed.
    Timeout,
    /// Pre-commit cancellation request.
    Cancel,
    /// D-37 forward re-home: `scan_deadlines` confirmed the committed dest dead (in `Promoting`), the
    /// abort budget elapsed, AND `select_rehome_target` found a LIVE capability-matched `target`. Drives
    /// `Promoting → ReHoming{target}`. The producer carries the chosen `target` (the pure FSM cannot
    /// select — selection needs the roster + liveness); a `None` selection injects nothing (the saga
    /// stays parked, honest, never a forced re-home). ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (c)): the
    /// second producer is a run of the first destination's answers "no copy" to the promote, as old as the abort budget
    /// (`no_copy_event` in the orchestrator); the same selection, the same arm. Example: the galaxy answers "no copy" to a
    /// player's promote for 31 ticks, so the saga re-homes the player to System 7, the owner of its flushed place.
    ReHomeTo {
        target: NodeId,
    },
    /// ★ D10 with D5 (rulings PH47 and PH48; wire minors 52 and 53; the step 1 plan's §3.62 item 6.4): the
    /// destination's proof says that it holds nothing of the hand-over — no copy in any tier and no kept batch —
    /// for the saga's own adopt id (0 for the query). In `AwaitPromote` the saga sends D5's re-solicit to its source;
    /// in `PromoteAlone` the source is silent, and it can hold the only copy: the saga tells it to keep the thing
    /// (`KeepAtSource`). ★ CORRECTED (F8-16c; §3.125, rule B-9): it ended there with a counted loss, and a source that came
    /// back held a copy that nobody stepped any more. A stale one in any other state is the terminal-absorb no-op.
    DestHoldsNoCopy,
    /// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): the directory holds no head of the hand-over's session at
    /// one of its deadlines (`scan_deadlines` reads it only for a hand-over that names a session, in a state that
    /// [`ends_with_session`] names). Before the commit the hand-over aborts at once; after it, it is done. Either way the
    /// subject's record goes, as at a log-out. A stale one in any other state is the terminal-absorb no-op.
    SessionEnded,
    /// ★ F7-1 PART (d), THE OVERTAKEN END (ruling PH60; the step 1 plan's §3.90 item 3 (d)): at one of the hand-over's
    /// deadlines its promote was acknowledged and the directory's head of its thing names a fence newer than its own
    /// (`scan_deadlines` reads the head at each deadline). A later hand-over of the thing committed, so this one may wait
    /// for a delivery that never comes. ★ F6-5 PART (b) (ruling PH68; the step 1 plan's §3.98 item 4 (b)): `Promoting`
    /// with its promote acknowledged moves to `Releasing` and releases its source's picture, with the head first
    /// ([`overtaken_end`]); a hull's exterior walk ends `Done` with its tombstone. A stale one in any other state is the
    /// terminal-absorb no-op. The event never leaves the orchestrator. Example: a player re-homed to System 7 at fence 3
    /// crosses into the galaxy again at fence 4, and at the older hand-over's next deadline it releases.
    Overtaken,
    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b)): the saga's destination refused its batch
    /// (`TransferAck::Rejected` at the batch's step): it cannot place the batch's thing, and it holds nothing of it.
    /// `AwaitAdopt` moves to `KeepAtSource` and sends the keep; in each other state it is the no-op. The runtime
    /// delivers it only from the saga's destination node. Example: System 7 refuses a crate whose pose stands in the
    /// frame of a hull that left System 7.
    DestRefused,
    /// ★ F8-10 (§3.109 part (b)): the saga's source acknowledged the keep (`CrossingAbortedAck` of the batch): it holds
    /// the thing again. `KeepAtSource` ends (`Done`, `Tombstone`); in each other state it is the no-op. The runtime
    /// delivers it only from the saga's source node.
    SourceKept,
    /// ★ F8-11 PART A (ruling PH80; the step 1 plan's §3.110 part A (a); D-PHYS-1 (nnnnnn)): a run of the first
    /// destination's answers "no copy" is as old as the abort budget, and the live owner of the realm of the flushed
    /// place is `target`. As `ReHomeTo`, but the target adopts only when the first destination is fenced: `Promoting`
    /// moves to `ReHomingAfterDemote` with the re-home's commit; in each other state it is the no-op. The runtime
    /// produces it only from the run (`no_copy_event`); a dead first destination still gives `ReHomeTo`. Example: the
    /// galaxy answered "no copy" four times for a player that walked out of System 7, and the player goes back to
    /// System 7 only after the galaxy demoted its own copy.
    ReHomeAfterDemote {
        target: NodeId,
    },
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): at a deadline of a loose hand-over its source is silent
    /// past the abort budget and D-3's horizon, and nobody knows that it can hold no copy (no word that its process ended,
    /// and the realm that the thing left names no other computer). Before the adopt the source holds the thing alone, so
    /// `AwaitAdopt` moves to `KeepAtSource` and sends the keep. In every other state it changes nothing: `AwaitComplete` and
    /// `KeepAtSource` wait. No word goes to a computer that reads none, so none piles up on its line, and the source's first
    /// word brings the phase's re-drive back. The event never leaves the orchestrator. Example: System 7's computer is cut
    /// off behind its crate, which the galaxy took alone. The hand-over waits for as long as the cut lasts, and behind the
    /// heal System 7 hears that its old crate is over.
    SourceSilent,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): at a deadline of a STANDING re-home ([`start_rehome`]) its
    /// thing is not lost: the holder renewed the thing's lease and it runs, or the record went, or it stands at another
    /// fence. `ReHoming` ends (`Aborted`, `Tombstone`) with no word and no commit; in each other state it is the no-op. The
    /// event never leaves the orchestrator. Example: the cable of System 7's computer was out for eight seconds, and the
    /// directory took each of its players for lost. The computer renews their leases behind the heal, and each mark goes.
    NotLost,
}

/// What the wrapper must do after a step. The saga never performs effects itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SagaAction {
    Send(TransferControl),
    /// Tell the SOURCE shard to ship the subject's authoritative pose (1d.1). Emitted alongside
    /// `Send(FreezeSource)` on entering `Freezing`. UNIT: the wrapper resolves the target
    /// (`SagaCtx.source`) and the step phase (`FLUSH_SOURCE_STEP`); the FSM holds no transport
    /// detail. Read-only at the source ⇒ no compensator (the abort `ThawSource` is the only undo).
    FlushSource,
    /// Emit the entity-STATE crossing (`StubCrossing`) to the DEST (1d.1), carrying the stored
    /// flushed pose at the post-CAS authority `fence`. Emitted in the `CasWon` batch (forward-only)
    /// and re-emitted on a post-commit `Swapping` timeout — the dest journal dedups by
    /// `(transfer, STUB_CROSSING_STEP)`. Carries `fence` (the new authority fence) so a receiver
    /// can reject a stale crossing (fence rule 1); the wrapper fills pose/realms/entity from the
    /// stored flush + `SagaCtx`.
    EmitCrossing {
        fence: Fence,
    },
    /// Push the ORDERED `Demote` to the SOURCE shard (1d.5b.1, D-2): demote the subject
    /// `Owned→Frozen→Ghost` at the post-CAS `new_owner_fence`. UNIT: the wrapper resolves the
    /// target (`SagaCtx.source`) + the step (`DEMOTE_STEP`); the FSM holds no transport detail.
    /// Pure egress to the source (its `DemoteAck` is the synchronous-free reply) — no compensator
    /// (post-commit, forward-only). Re-emitted on a `Demoting` timeout (idempotent at the source).
    Demote {
        new_owner_fence: Fence,
    },
    /// Push the ORDERED `Promote` to the DEST shard (1d.5b.1, D-2): confirm the subject
    /// `Ghost→Owned` at `new_fence`. Emitted ONLY after `DemoteAcked` (demote-before-promote).
    /// UNIT: the wrapper resolves the target (`SagaCtx.dest`) + the step (`PROMOTE_STEP`). Pure
    /// egress (its `PromoteAck` is the reply). Re-emitted on a `Promoting` timeout (idempotent).
    Promote {
        new_fence: Fence,
    },
    /// Issue the directory CAS (commit point for a DURABLE subject). Carries the
    /// expectation; the wrapper fills `transfer`/`new_owner` from the `SagaCtx`.
    IssueCommitCas {
        expected: Fence,
    },
    /// D-37 forward re-home commit (the SAME single commit point, re-targeted): the wrapper calls
    /// `commit_cas(subject, expected, Shard(target))` — bumping the fence to `expected+1` (the
    /// fence-monotone invariant: a resurrected dead owner holds `< expected+1` and self-fences), clearing
    /// any lock, and naming `target` BEFORE the adopt (so the target is a legitimate owner when the
    /// `ReHome` lands). Feeds `CasWon`/`CasLost` back exactly like `IssueCommitCas` (HR3 one commit
    /// machinery), but to `target` (a live roster shard) rather than the hardcoded `ctx.dest`.
    ReHomeCommit {
        expected: Fence,
        target: NodeId,
    },
    /// D-37 forward re-home adopt: emit the dedicated `InterShardFlow::ReHome` to `target` carrying the
    /// stashed flushed pose (`ReHomeState::PoseOnly`), so the target reconstructs the subject as Owned at
    /// `new_fence` and acks `PromoteAck`. The Some/None build (Entity subject + a stashed pose) lives in
    /// `emit_rehome` (a monomorphic helper, unit-tested both ways) so this arm stays a branchless dispatch.
    ReHomeAdopt {
        new_fence: Fence,
        target: NodeId,
    },
    /// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): push the ordered `Demote` to `node`, a shard that a re-home
    /// moves the subject away from, at the re-home's fence. Emitted beside each `ReHomeAdopt` toward the hand-over's
    /// first destination (`SagaCtx.dest`) where it is not the target ([`demote_first_destination`]), so the commit and
    /// each re-drive send it. The shard ends its copy by the existing arm (D1 and its guard); its `DemoteAck` changes no
    /// state of the re-home. UNIT: the wrapper resolves the step (`DEMOTE_STEP`).
    DemoteFormer {
        node: NodeId,
        new_owner_fence: Fence,
    },
    /// ★ F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (c)): send the hand-over's gateway the directory's head of the
    /// subject, on the saga lane, right before a release, so the gateway reads where the player is before it closes any
    /// picture. Emitted before each `Send(ReleaseSubscribe)` ([`release_with_head`]: the move to `Releasing`, each
    /// deadline in `Releasing`, the overtaken end); never for an exterior walk, which releases nothing. Where a re-home's
    /// head was lost (the orchestrator died after the re-home's commit), this head moves the session to the holder; where
    /// nothing was lost, the head names the route's own fence and moves nothing. UNIT: the wrapper reads the head from
    /// its directory and resolves the gateway; the FSM holds no transport detail.
    HeadToGateway,
    /// Issue the BATCHED `TransientGo` go-token (commit point for a TRANSIENT
    /// subject) — the same Fence-CAS amortized across a batch (HR2). Present and
    /// classified now; the batched transient flow is driven at P3.
    IssueTransientGo {
        expected: Fence,
    },
    /// D-7d transient tail egress — tell the SOURCE to RELEASE the batch (`Held→Departing`). The wrapper
    /// resolves the target (`SagaCtx.source`) + step (`TRANSIENT_RELEASE_STEP`); `fence` is the committed
    /// go-token fence carried VERBATIM. Emitted on `AwaitAdopt+BatchAdopted`; re-emitted on a `Timeout`
    /// in `AwaitRelease` (idempotent — the source journals by `(transfer, RELEASE_STEP)`).
    EmitTransientRelease {
        fence: Fence,
    },
    /// D-7d — tell the DEST to PROMOTE the batch (`Arriving→Held`, re-anchored to the go-token `fence`).
    /// Target `SagaCtx.dest` + step `TRANSIENT_DROP_STEP`. Emitted on `AwaitRelease+SourceDropApplied`
    /// (the source is uncounted first) OR DIRECTLY on a dead-source resolution (the go-token is the SOLE
    /// authority — legitimate with the source dead). Re-emitted on a `Timeout` in `AwaitPromote`, and (★ D2b) in
    /// `PromoteAlone`, where the saga waits for the proof after a dead-source resolution.
    EmitTransientPromote {
        fence: Fence,
    },
    /// D-7d — tell the SOURCE the handoff is complete (`ReleaseComplete`): retire the retained
    /// `Departing` copy + ack `SourceRetired`. Target `SagaCtx.source` + step `TRANSIENT_RELEASE_STEP`.
    /// Emitted on `AwaitPromote+DestDropApplied`; re-emitted on a `Timeout` in `AwaitComplete`.
    /// ★ F8-16c (§3.125, rule B-9): on each way into `AwaitComplete`. A source that was cut off never heard the release, so
    /// its copy goes at this word (`Held` with the batch as its outbound, as a `Departing` one).
    EmitReleaseComplete {
        fence: Fence,
    },
    /// D-7d dead-DEST resolution egress — tell the SOURCE to ABANDON the batch (drop the retained
    /// `Departing` copy as an accounted loss-within-budget). Target `SagaCtx.source` + step
    /// `TRANSIENT_ABANDON_STEP`. A PROPER new action (NOT a repurposed `ReleaseComplete`, whose
    /// semantics are "clean retire, no loss"): abandon = "this batch is dead, count the drop".
    EmitTransientAbandon {
        fence: Fence,
    },
    /// R-6d3c — tell the DEST to DISCARD any late-replayed `Arriving` copy of this batch + poison its
    /// adopt (the source died in `AwaitAdopt`, PRE-adopt). Target `SagaCtx.dest` + step
    /// `TRANSIENT_DISCARD_STEP`. A PROPER new action (NOT the source-addressed `EmitTransientAbandon`,
    /// NOT `EmitTransientPromote` of an empty dest): the dest never received the batch, so there is
    /// nothing to promote — only a possible late replay to neutralize.
    EmitTransientDiscard {
        fence: Fence,
    },
    /// R-6d3c — count the batch lost because the SOURCE crashed PRE-adopt (distinct from the dead-DEST
    /// `EmitTransientAbandon` loss so the two failure causes are never conflated in the ledger). The
    /// wrapper counts it in `scan_deadlines` PRE-delivery (this executor arm is a straight-line no-op);
    /// the anti-double-resolution guarantee is the phase-structure (post-adopt phases cannot route here)
    /// + the dest adopt-poison, NOT this counter or the budget-gate ordering.
    CountBatchLostSourceCrash,
    /// Durable checkpoint — exactly two per happy path (after Prepared, at CAS won),
    /// group-committed by the wrapper.
    PersistCheckpoint,
    /// Surface a typed rejection to the client (cosmetic feedback).
    NotifyRejected(AbortReason),
    /// Clear the directory transfer-lock for the subject (Slice 2a, closes D-1). Emitted ONLY at the
    /// TERMINAL `Aborted` edge (after BOTH compensator acks — so the gateway's `apply_abort` has
    /// pruned the session journal, closing RACE-1: a re-transfer's `PrepareSubscribe` finds no stale
    /// journal to discard). The wrapper executes via `DirectoryCore::abort_clear` (the stale-fence
    /// re-read — the aborter's `expected_fence` is stale by definition). Idempotent (a re-driven
    /// terminal whose lock already cleared is a no-op). A successful COMMIT clears the lock at the CAS;
    /// this is the ABORT counterpart, so an aborted subject can immediately re-transfer.
    ClearTransferLock,
    /// The saga reached a terminal state; the wrapper may GC after tombstoning.
    Tombstone,
    /// ★ D5's RE-SOLICIT (ruling PH47; wire minor 53; the step 1 plan's §3.62 item 7): ask the SOURCE to ship the
    /// hand-over's batch again to its destination, as the grant named it (the node, the realm and the realm's
    /// `fence`, the go-token's fence). Emitted on `AwaitPromote+DestHoldsNoCopy`. The source acts by its state (it
    /// journals no step), so a re-emit is harmless: the destination's row of the batch step refuses a second copy in
    /// one life.
    ///
    /// ★ ALSO ON `AwaitAdopt+Timeout` (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 3; it replaces CA-1
    /// S3's probe `EmitReSolicit`, deleted): a batch whose item met a late copy of another batch at the destination is
    /// not applied there, so the source must ship it again. The re-solicit is a send to the source too, so a DEAD
    /// source's send still fails (`NodeUnreachable`) and the pre-adopt discard stays reachable, as with the probe.
    /// Example: a crate comes back to the galaxy in B2 while a late copy of its old batch waits there; at B2's timeout
    /// System 7 ships B2 again, and the galaxy adopts it after the late copy's discard.
    EmitTransientReSolicit {
        fence: Fence,
    },
    /// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): THE END OF A HAND-OVER WHOSE SESSION ENDED, as a log-out
    /// ends: revoke the subject's record where it still stands at `fence` (before the commit the source's fence, after it
    /// the commit's or the re-home's), then send its head with no record to each shard that the hand-over named (the
    /// source, the destination and the re-home's `target`), so each one removes its copy. Where the record moved on (a
    /// newer hand-over holds it), nothing goes: that hand-over meets the same rule. Example: a player logs out while the
    /// galaxy's shard is down; the record goes, and System 7 removes the body that a re-home brought there.
    EndSession {
        fence: Fence,
        target: Option<NodeId>,
    },
    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b)): tell the SOURCE to keep the thing whose batch the
    /// destination refused: `CrossingAborted { subject: the thing's key, transfer: the batch }` to `SagaCtx.source`, on
    /// the saga lane. Emitted on `AwaitAdopt+DestRefused`, and again at each timeout (and each dead destination's
    /// notice) in `KeepAtSource`; a second keep changes nothing at the source and is acknowledged. UNIT: the wrapper
    /// resolves the target and the subject. ★ F8-16c (§3.125, rule B-9): on each way into `KeepAtSource`.
    EmitTransientKeep,
}

/// The class-appropriate commit action (HR2 fan-out on ONE FSM): Durable subjects
/// commit via the directory CAS, Transient subjects via the batched go-token.
#[must_use]
fn commit_action(ctx: &SagaCtx) -> SagaAction {
    match ctx.class {
        DurabilityClass::Durable => SagaAction::IssueCommitCas {
            expected: ctx.expected_fence,
        },
        DurabilityClass::Transient => SagaAction::IssueTransientGo {
            expected: ctx.expected_fence,
        },
    }
}

/// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): WHETHER THE END OF ITS SESSION ENDS A HAND-OVER IN `state`. True in
/// each state that waits for the gateway or for the client, before the commit (the provision, the preparation, the cut,
/// the freeze, and an abort that waits for its acknowledgements) and after it (the swap of the route, the demote, the
/// promote, a re-homed one too, and the release). False where the directory decides (a commit in flight may have won;
/// a re-home's commit), on a loose thing's walk (it names no session), and at the end. Example: a player logs out
/// while its hand-over waits in the promote for a picture; the hand-over ends at its next deadline.
#[must_use]
pub fn ends_with_session(state: &SagaState) -> bool {
    match state {
        SagaState::AwaitProvision
        | SagaState::Preparing
        | SagaState::Cutting
        | SagaState::Freezing { .. }
        | SagaState::Aborting { .. }
        | SagaState::Swapping { .. }
        | SagaState::Demoting { .. }
        | SagaState::Promoting { .. }
        | SagaState::ReHomeDemoting { .. }
        | SagaState::Releasing { .. } => true,
        SagaState::CommittingCas { .. }
        | SagaState::ReHoming { .. }
        | SagaState::ReHomingAfterDemote { .. }
        | SagaState::BatchCommitting { .. }
        | SagaState::BatchHandoff { .. }
        | SagaState::Done { .. }
        | SagaState::Aborted { .. } => false,
    }
}

/// The initial state + actions for a freshly created saga. HR2 fan-out at the FIRST of the two
/// structural class branches (the other is `commit_action`): a `Transient` batch takes the SHORT
/// PATH straight to the commit point; a `Durable` subject takes the full per-entity walk.
#[must_use]
pub fn start(ctx: &SagaCtx) -> (SagaState, Vec<SagaAction>) {
    // THE EXTERIOR WALK opens at the flush: nothing at a gateway to prepare or cut. The freeze state
    // is entered with the gateway half already satisfied (`frozen_drained: Some(0)` — no input stream
    // exists), so the source's flushed pose alone advances it to the CAS.
    if ctx.exterior {
        return (
            SagaState::Freezing {
                marker_seq: 0,
                frozen_drained: Some(0),
                flushed: false,
            },
            vec![SagaAction::FlushSource],
        );
    }
    match ctx.class {
        // TRANSIENT (D-7): the SHORT FSM PATH. A session-less debris batch CANNOT traverse the
        // durable session walk (no client `CUT_MARKER`, no per-subject pose flush, no ordered
        // demote/promote — blocker B), so it commits straight at the batched go-token and is `Done`.
        // `needs_provision` is durable-warp only; a transient batch crosses between live realms.
        DurabilityClass::Transient => (
            SagaState::BatchCommitting {
                step_id: TRANSIENT_BATCH_STEP,
            },
            vec![commit_action(ctx)],
        ),
        // DURABLE: the full per-entity walk (warp class awaits destination provisioning first).
        DurabilityClass::Durable => {
            if ctx.needs_provision {
                (SagaState::AwaitProvision, vec![])
            } else {
                (
                    SagaState::Preparing,
                    vec![SagaAction::Send(TransferControl::PrepareSubscribe {
                        transfer: ctx.transfer,
                        session: ctx.session,
                        dest: ctx.dest,
                    })],
                )
            }
        }
    }
}

/// THE ADOPT OF A COMMITTED RE-HOME (D-37's `ReHoming → CasWon`; ★ F8-11, ruling PH80, the step 1 plan's §3.110 part A:
/// also `ReHomeDemoting`'s end and `ReHomingAfterDemote`'s `CasWon` where the first destination is the target): the
/// saga enters `Promoting` with the live target and sends the adopt there ([`re_home_adopt`]). The release gate
/// (`PromoteAcked` and `DestDelivered`) then drives `Releasing → Done`, never `Done` on the promote.
fn re_homed(ctx: &SagaCtx, new_fence: Fence, target: NodeId) -> (SagaState, Vec<SagaAction>) {
    (
        SagaState::Promoting {
            new_fence,
            promote_acked: false,
            // ★ AN EXTERIOR WALK HAS NO OBSERVER TO DELIVER TO (F1; the step 1 plan's §3.37 item 2), as at its first
            // commit: the target's ack alone ends a hull's re-home. An occupant's re-home still waits for its delivery
            // to observers.
            dest_delivered: ctx.exterior,
            // D-37 Slice 2d: carry the LIVE target so a Promoting Timeout re-drives the ReHome adopt HERE, not Promote
            // to the dead dest — the re-home's self-sufficient re-drive.
            rehome_target: Some(target),
        },
        // ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): the adopt orders the first destination to demote.
        re_home_adopt(ctx, new_fence, target),
    )
}

/// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): the actions of a re-home's adopt at `new_fence` on `target` —
/// the adopt, and the order to demote toward the hand-over's first destination where that shard is not the target
/// ([`demote_first_destination`]). Emitted at the re-home's commit and at each re-drive.
///
/// Example: a player's commit named the galaxy at fence 2, and the galaxy's shard was cut off. The re-home brings the
/// player back to System 7 at fence 3, so the galaxy is ordered to demote at fence 3 at the commit and at each re-drive.
fn re_home_adopt(ctx: &SagaCtx, new_fence: Fence, target: NodeId) -> Vec<SagaAction> {
    let mut actions = vec![SagaAction::ReHomeAdopt { new_fence, target }];
    actions.extend(demote_first_destination(ctx, new_fence, target));
    actions
}

/// ★ F6-1: the order to demote toward the hand-over's first destination (`ctx.dest`) at a re-home's `new_fence`, where
/// that shard is not the re-home's `target`; `None` where it is (a standing re-home parks with its dead owner as both).
#[must_use]
pub fn demote_first_destination(
    ctx: &SagaCtx,
    new_fence: Fence,
    target: NodeId,
) -> Option<SagaAction> {
    (ctx.dest != target).then_some(SagaAction::DemoteFormer {
        node: ctx.dest,
        new_owner_fence: new_fence,
    })
}

/// D-37 Slice 3: the initial state for a STANDING forward re-home — a saga created OUTSIDE a transfer
/// (by the reaper) to recover a subject whose committed owner was permanently KILLED (lease lapsed, key
/// unlocked, no live saga). It ARMS in `ReHoming{target}` (the chosen live capability-matched shard) —
/// the standing analogue of the in-flight CELL-1/2 re-home — but the CONSERVATIVE Slice-3 split PARKS
/// here with NO `ReHomeCommit`: a pre-freeze death has NO flushed pose, and the adopt state is
/// unrecoverable until the RealmId-keyed redb lands (D-6/P7). Slice 4 turns the empty action list into
/// `vec![ReHomeCommit{expected: prev_fence, target}]` + fills the adopt — committing authority off the
/// corpse and reconstructing the dot TOGETHER, so authority never names a node that cannot hold the dot.
/// Branchless (HR5): a standing re-home is always a Durable per-key recovery (transient batches are never
/// standing-re-homed — they live and die in a single realm), so there is no class fan-out here.
#[must_use]
pub fn start_rehome(target: NodeId, prev_fence: Fence) -> (SagaState, Vec<SagaAction>) {
    (SagaState::ReHoming { target, prev_fence }, vec![])
}

/// THE transition function. Total over (state, event); unknown combinations are
/// idempotent no-ops (at-least-once delivery makes duplicates routine, not errors).
#[must_use]
pub fn step(ctx: &SagaCtx, state: SagaState, event: SagaEvent) -> (SagaState, Vec<SagaAction>) {
    use BatchHandoffPhase as P;
    use SagaAction as A;
    use SagaEvent as E;
    use SagaState as S;

    match (state, event) {
        // ---- provisioning (warp class) ------------------------------------------
        (S::AwaitProvision, E::ProvisionReady) => (
            S::Preparing,
            vec![A::Send(TransferControl::PrepareSubscribe {
                transfer: ctx.transfer,
                session: ctx.session,
                dest: ctx.dest,
            })],
        ),
        (S::AwaitProvision, E::ProvisionFailed) => {
            abort_from_pre_freeze(ctx, AbortReason::ProvisionFailed)
        }
        (S::AwaitProvision, E::Timeout) => {
            abort_from_pre_freeze(ctx, AbortReason::ProvisionTimeout)
        }
        (S::AwaitProvision, E::Cancel) => abort_from_pre_freeze(ctx, AbortReason::Cancelled),

        // ---- prepare --------------------------------------------------------------
        (S::Preparing, E::Prepared(PrepareResult::Ready)) => (
            S::Cutting,
            vec![
                A::PersistCheckpoint, // durable point 1: the dest ghost exists
                A::Send(TransferControl::RequestCut {
                    transfer: ctx.transfer,
                    session: ctx.session,
                }),
            ],
        ),
        (S::Preparing, E::Prepared(PrepareResult::Rejected(reject))) => {
            abort_from_pre_freeze(ctx, AbortReason::PrepareRejected(reject))
        }
        (S::Preparing, E::Timeout) => abort_from_pre_freeze(ctx, AbortReason::PrepareTimeout),
        (S::Preparing, E::Cancel) => abort_from_pre_freeze(ctx, AbortReason::Cancelled),

        // ---- cut ------------------------------------------------------------------
        (S::Cutting, E::CutConfirmed { marker_seq }) => (
            S::Freezing {
                marker_seq,
                frozen_drained: None,
                flushed: false,
            },
            vec![
                A::Send(TransferControl::FreezeSource {
                    transfer: ctx.transfer,
                    session: ctx.session,
                    marker_seq,
                    dest: ctx.dest,
                }),
                A::FlushSource,
            ],
        ),
        (S::Cutting, E::Timeout) => abort_from_pre_freeze(ctx, AbortReason::CutTimeout),
        (S::Cutting, E::Cancel) => abort_from_pre_freeze(ctx, AbortReason::Cancelled),

        // ---- freeze (the pose-before-promote gate) ---------------------------------------
        // Both arms record their condition and defer the COMMIT decision to `freezing_advance`,
        // which fires the CAS only when BOTH conditions have landed (in any order).
        (
            S::Freezing {
                marker_seq,
                flushed,
                ..
            },
            E::SourceFrozen { drained_seq },
        ) => freezing_advance(ctx, marker_seq, Some(drained_seq), flushed),
        (S::Freezing { frozen_drained, .. }, E::SourceFlushed { drained_seq }) => {
            freezing_advance(ctx, drained_seq, frozen_drained, true)
        }
        // Freeze failed/timed out: the source MUST be thawed (the compensator). A pending flush
        // needs no undo (it is a read on the source).
        (S::Freezing { .. }, E::Timeout) => abort_with_thaw(ctx, AbortReason::FreezeTimeout),
        (S::Freezing { .. }, E::Cancel) => abort_with_thaw(ctx, AbortReason::Cancelled),

        // ---- the commit point --------------------------------------------------------
        // THE EXTERIOR WALK: no route to swap, so the CAS win goes straight to the demote, with the
        // envelope to the destination beside it. `dest_delivered` is taken as true: an exterior has
        // no observer sub to wait on (the ghost row across the band is the owed seamlessness gate).
        (S::CommittingCas { .. }, E::CasWon { new_fence }) if ctx.exterior => (
            S::Demoting {
                new_fence,
                dest_delivered: true,
            },
            vec![
                A::PersistCheckpoint,
                A::EmitCrossing { fence: new_fence },
                A::Demote {
                    new_owner_fence: new_fence,
                },
            ],
        ),
        (
            S::CommittingCas {
                marker_seq,
                drained_seq,
            },
            E::CasWon { new_fence },
        ) => {
            let mut won = vec![A::PersistCheckpoint]; // durable point 2: authority flipped
            won.extend(goes_back_to_the_record(ctx, marker_seq, drained_seq));
            won.extend([
                A::Send(TransferControl::CommitAuthority {
                    transfer: ctx.transfer,
                    session: ctx.session,
                    new_fence,
                    subject: ctx.subject, // carried VERBATIM (Realm or Entity); the dest adopts the Entity
                }),
                // The entity-STATE crossing rides the SAME post-CAS batch (forward-only). The gate
                // above guarantees a pose was flushed, so the wrapper always has one to ship.
                A::EmitCrossing { fence: new_fence },
            ]);
            (S::Swapping { new_fence }, won)
        }
        // The CAS lost: someone else moved the fence. This saga no-ops and unwinds
        // — the source was never demoted, so thaw it and tear down the dest.
        (S::CommittingCas { .. }, E::CasLost { .. }) => abort_with_thaw(ctx, AbortReason::CasLost),
        // A CAS in flight cannot time out into an abort: it may have WON durably.
        // The wrapper must re-read the directory head and re-deliver CasWon/CasLost
        // (this is why Timeout here re-issues, never aborts).
        (S::CommittingCas { .. }, E::Timeout) => (state, vec![commit_action(ctx)]),

        // ---- transient batch commit (D-7): the SHORT FSM PATH commit point ------------------
        // The batched go-token committed (HR2 — the SAME `CasWon` feedback as the durable CAS): the
        // saga enters the POST-COMMIT TAIL (D-7d), NOT a tombstone. The go-token's commit fence rides
        // `new_fence` (the dest realm-lease fence) and is the SOLE promote authority hereafter. Keeping
        // the saga alive through the adopt-before-drop choreography is what lets `scan_deadlines` see a
        // stranded handoff and resolve it (the D-7d kill cells) — the transient twin of the durable
        // post-commit `Swapping→Demoting→Promoting` tail, ONE recovery machinery (HR2).
        (S::BatchCommitting { .. }, E::CasWon { new_fence }) => (
            S::BatchHandoff {
                phase: P::AwaitAdopt,
                new_fence,
            },
            // NO egress: the dest adopts AUTONOMOUSLY off the source's `TransientBatch` envelope (the
            // fabric redelivers it at-least-once); the saga just awaits the dest's `BatchAdopted`.
            vec![],
        ),
        // A go-token in flight re-drives idempotently on Timeout (the ledger write is keyed by
        // `(transfer, step)` — a re-record is a no-op), NEVER an abort — the transient twin of the
        // CommittingCas re-issue (forward-only at the commit point). ✅ Slice-2a producer drives it.
        (S::BatchCommitting { .. }, E::Timeout) => (state, vec![commit_action(ctx)]),

        // ---- D-7d transient post-commit tail (BatchHandoff): the adopt-before-drop choreography ------
        // PHASE 1→2: the dest ADOPTED (uncounted `Arriving`) → tell the SOURCE to RELEASE (`Held→
        // Departing`). The dest promote does NOT fire yet (gated on the source's `DropApplied`), so the
        // source is uncounted BEFORE the dest counts — the holder set is never `{source, dest}`.
        (
            S::BatchHandoff {
                phase: P::AwaitAdopt,
                new_fence,
            },
            E::BatchAdopted,
        ) => (
            S::BatchHandoff {
                phase: P::AwaitRelease,
                new_fence,
            },
            vec![A::EmitTransientRelease { fence: new_fence }],
        ),
        // PHASE 2→3: the source released (now uncounted) → PROMOTE the dest (`Arriving→Held`).
        (
            S::BatchHandoff {
                phase: P::AwaitRelease,
                new_fence,
            },
            E::SourceDropApplied,
        ) => (
            S::BatchHandoff {
                phase: P::AwaitPromote,
                new_fence,
            },
            vec![A::EmitTransientPromote { fence: new_fence }],
        ),
        // PHASE 3→4: the dest promote-confirmed (it now counts the batch) → tell the SOURCE to RETIRE
        // its retained `Departing` copy (`ReleaseComplete`).
        // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): THE DESTINATION HOLDS THE THING, SO THE SOURCE'S COPY IS
        // OVER, in each phase in which the destination can say so. The promote alone: its source is silent, and a computer
        // that is only cut off still holds the old copy, so the hand-over does not end at the proof (it did, with no word to
        // the source, and behind the heal two computers stepped one crate for good). And `AwaitAdopt`: the hand-over ended
        // once, and a late request started it again.
        (
            S::BatchHandoff {
                phase: P::AwaitAdopt | P::AwaitPromote | P::PromoteAlone,
                new_fence,
            },
            E::DestDropApplied,
        ) => (
            S::BatchHandoff {
                phase: P::AwaitComplete,
                new_fence,
            },
            vec![A::EmitReleaseComplete { fence: new_fence }],
        ),
        // PHASE 4→DONE: the source retired the last copy → the choreography is complete, tombstone.
        (
            S::BatchHandoff {
                phase: P::AwaitComplete,
                new_fence,
            },
            E::SourceRetired,
        ) => (S::Done { new_fence }, vec![A::Tombstone]),
        // Timeout re-drive: re-emit the CURRENT phase's pending egress idempotently (the shard journals
        // by `(transfer, step)`, so a re-emit is a no-op). `AwaitAdopt` awaits the dest's `BatchAdopted`.
        // ★ CORRECTED (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 3): its Timeout sends D5's
        // re-solicit, so the source ships the batch again (a destination does not apply a batch whose item met a late
        // copy of another batch, limit 11.1). It replaces CA-1 S3's probe and keeps the probe's part: it is the
        // phase's orch→source egress, so a dead source's send fails and the source's latched death becomes
        // reachable (the gate for the `SourceUnreachablePreAdopt` discard). It never advances the phase; the saga
        // still leaves `AwaitAdopt` only via `BatchAdopted` (happy) or `SourceUnreachablePreAdopt` (dead-source
        // loss).
        (
            S::BatchHandoff {
                phase: P::AwaitAdopt,
                new_fence,
            },
            E::Timeout,
        ) => (state, vec![A::EmitTransientReSolicit { fence: new_fence }]),
        (
            S::BatchHandoff {
                phase: P::AwaitRelease,
                new_fence,
            },
            E::Timeout,
        ) => (state, vec![A::EmitTransientRelease { fence: new_fence }]),
        (
            S::BatchHandoff {
                phase: P::AwaitPromote,
                new_fence,
            },
            E::Timeout,
        ) => (state, vec![A::EmitTransientPromote { fence: new_fence }]),
        (
            S::BatchHandoff {
                phase: P::AwaitComplete,
                new_fence,
            },
            E::Timeout,
        ) => (state, vec![A::EmitReleaseComplete { fence: new_fence }]),
        // D-7d / R-6d3c DEAD-RESOLUTION. SOURCE dead, POST-ADOPT phase: the dest provably holds the batch and
        // the go-token is the SOLE promote authority → self-promote the dest (zero loss). R-6d3c narrowed this
        // from the former phase-WILDCARD (which mis-self-promoted an empty dest in AwaitAdopt — the D-6 #1
        // residual).
        // ★ CORRECTED by D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61): the resolution no
        // longer tombstones at once. From `AwaitRelease` or `AwaitPromote` the saga sends the promote and waits in
        // `PromoteAlone` for the destination's proof; the producer then gives timeouts only (never a second
        // dead-source event), so the resolution counts once and the D-37 forever-bounce stays impossible. From
        // `AwaitComplete` the promote is already proven and the dead source holds the only other copy, so the saga
        // ends at once and sends nothing.
        // ★ CORRECTED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): from `AwaitComplete` only where the source
        // can hold no copy any more; the producer reads that. A source that is only cut off gives `SourceSilent`, which
        // changes nothing there (the last arm).
        (
            S::BatchHandoff {
                phase: P::AwaitRelease | P::AwaitPromote,
                new_fence,
            },
            E::SourceUnreachable,
        ) => (
            S::BatchHandoff {
                phase: P::PromoteAlone,
                new_fence,
            },
            vec![A::EmitTransientPromote { fence: new_fence }],
        ),
        (
            S::BatchHandoff {
                phase: P::AwaitComplete,
                new_fence,
            },
            E::SourceUnreachable,
        ) => (S::Done { new_fence }, vec![A::Tombstone]),
        // ★ D2b: the promote alone waits for its proof. A timeout sends the promote again (idempotent at the
        // destination, which journals the step). ★ CORRECTED (F8-16c; §3.125, rule B-9): the proof goes on to
        // `AwaitComplete` (the arm of phase 3 to 4 above).
        (
            S::BatchHandoff {
                phase: P::PromoteAlone,
                new_fence,
            },
            E::Timeout,
        ) => (state, vec![A::EmitTransientPromote { fence: new_fence }]),
        // ★ D10 with D5 (rulings PH47 and PH48; the step 1 plan's §3.62 item 6.4): the destination holds nothing of
        // the hand-over (it restarted after its adopt, before the promote). In `AwaitPromote` the source still holds
        // the thing, so the saga asks it to ship the batch again and waits in its phase: the destination adopts the
        // new copy with a new id, its acknowledgement gives the saga that id, and the next timeout's promote names it.
        // ★ In `PromoteAlone` the source is silent and can hold the only copy, so it keeps the thing (F8-16c; ruling PH83;
        // the step 1 plan's §3.125, rule B-9; the arm of the keep below). It ended with a counted loss.
        (
            S::BatchHandoff {
                phase: P::AwaitPromote,
                new_fence,
            },
            E::DestHoldsNoCopy,
        ) => (state, vec![A::EmitTransientReSolicit { fence: new_fence }]),
        // SOURCE dead, PRE-ADOPT (`AwaitAdopt`, entered on `CasWon` with no egress, exited only by
        // `BatchAdopted`): the dest NEVER received the batch → NEVER self-promote an empty dest. Resolve
        // as an ACCOUNTED loss: tell the dest to DISCARD any late-replayed `Arriving` copy + poison its
        // adopt (`EmitTransientDiscard`), count the loss (`CountBatchLostSourceCrash`), and Tombstone. The
        // producer emits `SourceUnreachablePreAdopt` ONLY for `AwaitAdopt` (a restart-within-budget wins
        // via its durable outbox replay first — the budget-gate in `rehome_event_for`).
        // ★ CORRECTED (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): only where the source can hold no copy any
        // more, here and in `KeepAtSource`. A source that is only cut off holds the thing alone: it keeps it (the arm below).
        //
        // CA-1 S3/S4 — this discard is now LIVE and OVER-DISCARD-SAFE (retires the R-6d4-F2 tripwire). The
        // confirm-dead trigger toward the source is made reachable by the AwaitAdopt Timeout's egress above
        // (★ since slice 2's part 2d, D5's re-solicit in place of the probe `EmitReSolicit`). The over-discard
        // hole the tripwire warned of — a LIVE dest that DID adopt but whose `BatchAdopted` ack was
        // lost/in-flight — is closed by the runtime's order: ★ F8-16b, it reads its line before it judges a
        // deadline, so a `BatchAdopted` arriving on the exact budget-maturity tick moves the saga out of
        // `AwaitAdopt` first (before, a latch in a pass of its own). The
        // dest re-drives `BatchAdopted` every tick it holds `Arriving`, so the word is re-presented
        // continuously (liveness). Residual: a sustained dest→orch shed of EVERY ack across the whole abort
        // window (then the dest is anyway latched dead → the dest-dead arm) — the non-sheddable-ack
        // transport refinement is ledgered (DEFERRED.md). This arm stays the reachable-NOW correctness (a
        // direct-inject test drives it without the trigger).
        (
            S::BatchHandoff {
                phase: P::AwaitAdopt | P::KeepAtSource,
                new_fence,
            },
            E::SourceUnreachablePreAdopt,
        ) => (
            S::Done { new_fence },
            vec![
                A::EmitTransientDiscard { fence: new_fence },
                A::CountBatchLostSourceCrash,
                A::Tombstone,
            ],
        ),
        // ★ F8-10 (ruling PH79; the step 1 plan's §3.109 parts (b) and (d)): THE DESTINATION REFUSED THE BATCH. It
        // cannot place the thing and holds nothing of it, so the source keeps the thing: the saga sends the keep and
        // waits for its acknowledgement. A timeout sends the keep again, and so does a dead destination's notice (it
        // holds nothing, so no abandon may destroy the source's thing; D-7d's choice 1 acts where the destination holds
        // or can hold the batch). The acknowledgement ends the saga; the go-token leaves with it (2e). A source that can
        // hold no copy any more is the loss before the adopt (the arm above).
        // ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): THE SOURCE KEEPS THE THING IN TWO MORE CASES, because it
        // can hold the only copy: it is silent before the adopt (the destination never said that it took the batch; a copy
        // that it took all the same gets its discard at its own word, `adopt_for`), and the promote alone finds no copy at
        // the destination. Then the saga waits for the source's word for as long as the source is silent (`SourceSilent`
        // changes nothing in `KeepAtSource`).
        // ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): AND WHERE THE PROMOTE WAITS. The destination lost its copy, the
        // source gave the thing once more, and the destination cannot place it now. The source's copy is the only one.
        (
            S::BatchHandoff {
                phase: P::AwaitAdopt,
                new_fence,
            },
            E::DestRefused | E::SourceSilent,
        )
        | (
            S::BatchHandoff {
                phase: P::AwaitPromote,
                new_fence,
            },
            E::DestRefused,
        )
        | (
            S::BatchHandoff {
                phase: P::PromoteAlone,
                new_fence,
            },
            E::DestHoldsNoCopy,
        ) => (
            S::BatchHandoff {
                phase: P::KeepAtSource,
                new_fence,
            },
            vec![A::EmitTransientKeep],
        ),
        (
            S::BatchHandoff {
                phase: P::KeepAtSource,
                ..
            },
            E::Timeout | E::DestUnreachable,
        ) => (state, vec![A::EmitTransientKeep]),
        (
            S::BatchHandoff {
                phase: P::KeepAtSource,
                new_fence,
            },
            E::SourceKept,
        ) => (S::Done { new_fence }, vec![A::Tombstone]),
        // DEST dead: the only promote target is gone → ABANDON the source's retained copy as an accounted
        // loss-within-budget. ★ The go-token leaves with the saga at `Tombstone`, as at each other end of a
        // loose hand-over (D4, slice 2's part 2e; the step 1 plan's §3.71).
        (S::BatchHandoff { new_fence, .. }, E::DestUnreachable) => (
            S::Done { new_fence },
            vec![A::EmitTransientAbandon { fence: new_fence }, A::Tombstone],
        ),

        // ---- post-commit: forward-only -------------------------------------------------
        // The route swapped: push the ORDERED `Demote` to the source (the fence-enforced
        // `Owned→Frozen→Ghost` that REPLACES the 1c.8 poll). `dest_delivered` starts false.
        (S::Swapping { new_fence }, E::RouteSwapped) => (
            S::Demoting {
                new_fence,
                dest_delivered: false,
            },
            vec![A::Demote {
                new_owner_fence: new_fence,
            }],
        ),
        // Post-commit timeouts retry the same command (idempotent), never abort:
        // the directory already says the dest owns the subject.
        (S::Swapping { new_fence }, E::Timeout) => (
            S::Swapping { new_fence },
            vec![
                A::Send(TransferControl::CommitAuthority {
                    transfer: ctx.transfer,
                    session: ctx.session,
                    new_fence,
                    subject: ctx.subject, // idempotent re-send carries the same subject
                }),
                // Re-emit the crossing too (at-least-once for the entity state, same window as the
                // route-swap retry); the dest journal dedups a redelivery.
                A::EmitCrossing { fence: new_fence },
            ],
        ),
        // Latch an early `DestDelivered` so the `Promoting` release gate never loses it. Monotone
        // (idempotent re-arrival). ⚠️ PRODUCTION-DEAD since 1d.5b.3b: with the dest sub announced
        // only at PROMOTE (`SubscriptionReady` relocated to `on_saga_promote`, strict ordering), the
        // dest cannot DELIVER a frame while the saga is still in `Demoting` — `DestDelivered` can
        // only arrive in `Promoting`+. Kept as a DEFENSIVE/harness arm (the
        // `an_early_delivery_in_demoting` unit test injects the event directly; HR5 coverage holds).
        (S::Demoting { new_fence, .. }, E::DestDelivered) => (
            S::Demoting {
                new_fence,
                dest_delivered: true,
            },
            vec![],
        ),
        // DemoteAcked (proof-of-freeze) — the ONLY exit from Demoting: the source is now Ghost, so
        // push the ordered `Promote` to the dest (demote-BEFORE-promote). Carry the latched
        // `dest_delivered` forward so an early delivery still counts toward the release gate.
        (
            S::Demoting {
                new_fence,
                dest_delivered,
            },
            E::DemoteAcked,
        ) => (
            S::Promoting {
                new_fence,
                promote_acked: false,
                dest_delivered,
                rehome_target: None,
            },
            vec![A::Promote { new_fence }],
        ),
        // D-37 CELL 1 (permanent kill of the SOURCE post-commit, in Demoting): the ordered Demote will
        // NEVER `DemoteAcked` because the source is a confirmed-dead corpse — and its held claim is moot
        // (the dead-aware oracle `verify_authority_unique_excluding` excludes it; the directory already
        // committed authority to the dest at `new_fence`). So SELF-PROMOTE the already-committed live dest:
        // the EXACT structural analogue of the transient `(BatchHandoff, SourceUnreachable)` self-promote
        // above, and of the `DemoteAcked` exit — carrying the latched `dest_delivered` forward so the
        // `Promoting` release gate never loses an early delivery. The wasted `ReleaseSubscribe` to the dead
        // source on the way to Done is tolerated by the forward-only `Releasing` timeout. AUTHORITY-UNIQUE
        // holds (the corpse holds nothing; one live owner at `new_fence`). The PRODUCER (scan_deadlines)
        // only injects this once the source is latched dead past D-3's reassign horizon (D-3 evidence-gated; ★ F8-1,
        // the step 1 plan's §3.89) — a live-but-slow
        // source merely re-drives via the Demoting `Timeout` arm below.
        (
            S::Demoting {
                new_fence,
                dest_delivered,
            },
            E::SourceUnreachable,
        ) => (
            S::Promoting {
                new_fence,
                promote_acked: false,
                dest_delivered,
                rehome_target: None,
            },
            vec![A::Promote { new_fence }],
        ),
        // A Demoting timeout RE-EMITS the ordered Demote (idempotent at the source — `self_fence_skipped`),
        // never aborts: post-commit is forward-only. ✅ Slice 2a: the production `Timeout` PRODUCER
        // (`saga_runtime::scan_deadlines`, `now - since >= redrive_deadline_ticks`) now drives this in
        // production — a never-acked Demoting saga RE-DRIVES within one redrive window, never PARKS
        // (the R1 cure for lost saga-acks). A starved DELIVERY watermark is a different wedge (`Promoting`, below).
        (
            S::Demoting {
                new_fence,
                dest_delivered,
            },
            E::Timeout,
        ) => (
            S::Demoting {
                new_fence,
                dest_delivered,
            },
            vec![A::Demote {
                new_owner_fence: new_fence,
            }],
        ),
        // ---- promoting: the seamless no-vanish release gate (PromoteAcked AND DestDelivered) ----
        (
            S::Promoting {
                new_fence,
                dest_delivered,
                rehome_target,
                ..
            },
            E::PromoteAcked,
        ) => promoting_advance(ctx, new_fence, true, dest_delivered, rehome_target),
        (
            S::Promoting {
                new_fence,
                promote_acked,
                rehome_target,
                ..
            },
            E::DestDelivered,
        ) => promoting_advance(ctx, new_fence, promote_acked, true, rehome_target),
        // ★ F7-1 PART (d), THE OVERTAKEN END (ruling PH60; the step 1 plan's §3.90 item 3 (d)): a later hand-over
        // of the thing committed after this one's acknowledged promote, so this one waits for a delivery that the later
        // one's move may never give. The holder acknowledged, so the thing is safe. ★ F6-5 PART (b) (ruling PH68; the
        // step 1 plan's §3.98 item 4 (b)): THE OVERTAKEN END IS A RELEASE ([`overtaken_end`]). The gateway keeps this
        // hand-over's progress beside the later one's (F6-5 part (a)), so the release closes the pictures that only this
        // hand-over names; before F6-5 it ended with no message and its source's picture stayed open ((ssss)).
        (
            S::Promoting {
                new_fence,
                promote_acked: true,
                ..
            },
            E::Overtaken,
        ) => overtaken_end(ctx, new_fence),
        // A Promoting timeout RE-EMITS the ordered Promote (idempotent at the dest — promotes_redelivered),
        // never aborts. ✅ Slice 2a: `scan_deadlines` drives this in production (redrive_deadline_ticks).
        // ⚠️ a STARVED delivery watermark (the dest never latches `DeliveredToObservers`) is a DIFFERENT
        // wedge the producer cannot cure — re-driving Promote re-acks PromoteAck but cannot re-arm the
        // standing watermark; the producer cures lost saga-ACKS only. ★ After a RE-HOME the watermark moves to the
        // target (F4, DEFERRED D-36): the gateway learns the target from the head that rides with each `ReHomeAdopt`.
        // ✅ D-37 Slice 2d: a RE-HOMED Promoting (`rehome_target = Some`) re-drives the DEDICATED ReHome
        // ADOPT to the LIVE `target`, NOT `A::Promote` to the confirmed-dead `ctx.dest` (which a re-home
        // fired BECAUSE of) — the SELF-SUFFICIENT orchestrator re-drive egress that stops the re-home adopt
        // depending on transport at-least-once (closes DEFERRED D-6 precondition 1's re-home half / D-37).
        // Re-emission is idempotent at the target (`on_re_home` journal-gates `RE_HOME_STEP` →
        // re_home_redelivered, re-acks PromoteAck). A normal Promoting (`None`) re-emits the ordered Promote.
        (
            S::Promoting {
                new_fence,
                promote_acked,
                dest_delivered,
                rehome_target,
            },
            E::Timeout,
        ) => (
            S::Promoting {
                new_fence,
                promote_acked,
                dest_delivered,
                rehome_target,
            },
            match rehome_target {
                // ★ F6-1 (ruling PH55): each re-drive orders the first destination to demote too.
                Some(target) => re_home_adopt(ctx, new_fence, target),
                // Stage B2 (§4v cure 2, the recovery the promote-defer comment prescribes): a normal
                // Promoting re-drive re-emits the CROSSING beside the Promote — re-driving the Promote
                // alone can never cure a lost/undrained crossing (the dest defers until
                // `STUB_CROSSING_STEP` journals, and that journal dedups the re-emit, so the pair is
                // idempotent — the proven D-37-2d template).
                None => vec![
                    A::EmitCrossing { fence: new_fence },
                    A::Promote { new_fence },
                ],
            },
        ),
        // ---- D-37 forward re-home: the committed owner was permanently KILLED ------------------------
        // The producer (scan_deadlines) confirmed the committed dest dead in Promoting, the abort budget
        // elapsed, AND selected a live capability-matched `target` → re-target the subject onto it. ★ F7-1
        // (ruling PH60; §3.90 item 3 (c)): or a run of the dest's answers "no copy" reached the abort budget (the
        // dest is alive and holds no copy), with the same selection. The
        // re-home commit is the SAME single commit point re-pointed (HR3): bump the fence to
        // `new_fence+1` (the fence-monotone invariant — a resurrected dead dest is then strictly stale and
        // self-fences) and name `target` BEFORE the adopt.
        (S::Promoting { new_fence, .. }, E::ReHomeTo { target }) => (
            S::ReHoming {
                target,
                prev_fence: new_fence,
            },
            vec![A::ReHomeCommit {
                expected: new_fence,
                target,
            }],
        ),
        // The re-home CAS won: the directory now names `target` at the bumped fence. Adopt the subject
        // there (the dedicated `ReHome` arm, NOT `Promote` — the target reconstructs state, no ghost to
        // flip) and enter `Promoting{target}`. The release gate (PromoteAcked AND DestDelivered) then
        // drives `Releasing → Done` — NEVER Done-on-promote. ★ The player's client follows the re-home (F4; ruling
        // PH50; the step 1 plan's §3.77; it ends D-36's wedge): the executor sends the gateway the directory's head of
        // the player with each `ReHomeAdopt`, the gateway moves the route to `target` and waits for the picture there,
        // so the delivery watermark comes from a living shard.
        (S::ReHoming { target, .. }, E::CasWon { new_fence }) => re_homed(ctx, new_fence, target),
        // The re-home CAS LOST (rule 3): some other writer moved the fence past `prev_fence` — this saga
        // is the loser and no-ops. The entity is alive at the CAS winner; no compensation (the re-home
        // froze nothing new). Defensive in the single-orchestrator in-process model (the Entity key is
        // unlocked + the reaper leaves it for re-home, so nothing else races it); reachable under
        // N-orchestrator partition (D-32). Terminal.
        (S::ReHoming { .. }, E::CasLost { .. }) => (
            S::Aborted {
                reason: AbortReason::CasLost,
            },
            vec![A::Tombstone],
        ),
        // ★ F8-16c (ruling PH83; §3.125, rule B-11): the thing of a standing re-home is not lost, so the mark goes. It holds
        // no lock and moved nothing, so nobody hears a word.
        (S::ReHoming { .. }, E::NotLost) => (
            S::Aborted {
                reason: AbortReason::NotLost,
            },
            vec![A::Tombstone],
        ),
        // ---- ★ F8-11 PART A: the re-home of a run of "no copy" answers adopts only when the first destination is
        // fenced (ruling PH80; the step 1 plan's §3.110 part A; D-PHYS-1 (nnnnnn)). The first destination answered each
        // promote, so it is alive, and a promote of the older fence that came after its copy was granted may have
        // flipped that copy. The order to demote fences each copy there that does not simulate, and the one that does
        // (F6-1's guard), so its acknowledgement proves that no older promote can flip a copy there any more. Only then
        // does the target adopt: the rule of a crossing (demote before promote), for a re-home.
        (S::Promoting { new_fence, .. }, E::ReHomeAfterDemote { target }) => (
            S::ReHomingAfterDemote {
                target,
                prev_fence: new_fence,
            },
            vec![A::ReHomeCommit {
                expected: new_fence,
                target,
            }],
        ),
        (S::ReHomingAfterDemote { target, .. }, E::CasWon { new_fence }) => {
            match demote_first_destination(ctx, new_fence, target) {
                // The first destination is not the target: order it to demote, and wait for its answer.
                Some(order) => (S::ReHomeDemoting { new_fence, target }, vec![order]),
                // The first destination is the target: nothing there to fence, so it adopts at once.
                None => re_homed(ctx, new_fence, target),
            }
        }
        (S::ReHomingAfterDemote { .. }, E::CasLost { .. }) => (
            S::Aborted {
                reason: AbortReason::CasLost,
            },
            vec![A::Tombstone],
        ),
        // The first destination took the order (the runtime delivers only that shard's `DemoteAck`), or it died and
        // D-3's reassign horizon of its death passed: the target adopts, as at a re-home's `CasWon`.
        (S::ReHomeDemoting { new_fence, target }, E::DemoteAcked | E::DestUnreachable) => {
            re_homed(ctx, new_fence, target)
        }
        // A deadline sends the order again (a lost order or a lost answer).
        (S::ReHomeDemoting { new_fence, target }, E::Timeout) => (
            S::ReHomeDemoting { new_fence, target },
            demote_first_destination(ctx, new_fence, target)
                .into_iter()
                .collect(),
        ),
        (S::Releasing { new_fence }, E::Released) => (S::Done { new_fence }, vec![A::Tombstone]),
        // ★ F6-5 (ruling PH68; §3.98 item 4 (c)): the release again, with the head first ((wwww): a restored hand-over
        // whose re-home's head died with the orchestrator moves the session to the holder before the release).
        (S::Releasing { new_fence }, E::Timeout) => {
            (S::Releasing { new_fence }, release_with_head(ctx))
        }

        // ---- ★ F6-2: a hand-over whose session ended ends as a log-out ends -------------------------
        // (ruling PH56; the step 1 plan's §3.86 item 5.) A hand-over that names no session (a hull's exterior walk, a
        // loose thing) never ends by this event, whatever delivers it.
        (state, E::SessionEnded) if ctx.session == SessionId::NONE => (state, vec![]),
        (
            S::AwaitProvision | S::Preparing | S::Cutting | S::Freezing { .. } | S::Aborting { .. },
            E::SessionEnded,
        ) => session_ended_before_the_commit(ctx),
        (
            S::Swapping { new_fence } | S::Demoting { new_fence, .. } | S::Releasing { new_fence },
            E::SessionEnded,
        ) => session_ended_after_the_commit(new_fence, None),
        (
            S::Promoting {
                new_fence,
                rehome_target,
                ..
            },
            E::SessionEnded,
        ) => session_ended_after_the_commit(new_fence, rehome_target),
        // ★ F8-11 (§3.110 part A (c)): the re-home committed and names its target.
        (S::ReHomeDemoting { new_fence, target }, E::SessionEnded) => {
            session_ended_after_the_commit(new_fence, Some(target))
        }

        // ---- compensation ---------------------------------------------------------------
        (
            S::Aborting {
                reason,
                awaiting_thaw,
                awaiting_abort_ack,
            },
            event,
        ) => step_aborting(ctx, reason, awaiting_thaw, awaiting_abort_ack, event),

        // ---- idempotent no-ops -------------------------------------------------------------
        // Terminal states absorb everything; unknown (state, event) pairs are
        // duplicates or stale deliveries under at-least-once — never errors.
        (terminal @ (S::Done { .. } | S::Aborted { .. }), _) => (terminal, vec![]),
        (state, _) => (state, vec![]),
    }
}

/// ★ THE CUT GOES BACK TO THE RECORD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 18; FOUND on the real path by
/// M36): the word to the gateway that the cut stands behind the input `held`, the newest one that the source's record
/// holds. `cut` is the newest one that the gateway gave the source, and the inputs between the two were on their way when
/// the record left. The gateway kept a copy of each, so they go to the destination with the ones that waited at the cut,
/// and each input counts once for the player. `None` where the record holds them all. It is said once, at the win, right
/// before the commit on the same lane: no thaw can come behind it. No new word: the freeze's own command, a second time.
///
/// **Example.** A player flies out of System 7 and turns the mouse all the while. System 7's record leaves with the input 148, and
/// the gateway gave System 7 the 149 in that tick. The galaxy's computer takes the player up at 148, so it hears the 149
/// too, and the look of that tick turns the player there. Before, it was lost, and the body faced 4° beside the view.
fn goes_back_to_the_record(ctx: &SagaCtx, held: u64, cut: u64) -> Option<SagaAction> {
    (held < cut).then_some(SagaAction::Send(TransferControl::FreezeSource {
        transfer: ctx.transfer,
        session: ctx.session,
        marker_seq: held,
        dest: ctx.dest,
    }))
}

/// The pose-before-promote gate's decision (1d.1), hoisted out of the two `Freezing` arms so the
/// branch is covered ONCE: the CAS (commit) fires only when BOTH the gateway freeze
/// (`frozen_drained`) AND the source flush (`flushed`) have landed — otherwise the saga stays in
/// `Freezing`, recording the condition that just arrived. `CommittingCas` holds both numbers: the
/// newest input that the gateway gave the source (`drained_seq`) and ★ the newest one that the source's
/// record holds (`marker_seq`; F8-16a, rule 18, [`goes_back_to_the_record`]).
fn freezing_advance(
    ctx: &SagaCtx,
    marker_seq: u64,
    frozen_drained: Option<u64>,
    flushed: bool,
) -> (SagaState, Vec<SagaAction>) {
    match (frozen_drained, flushed) {
        (Some(drained_seq), true) => (
            SagaState::CommittingCas {
                marker_seq,
                drained_seq,
            },
            vec![commit_action(ctx)],
        ),
        _ => (
            SagaState::Freezing {
                marker_seq,
                frozen_drained,
                flushed,
            },
            vec![],
        ),
    }
}

/// The seamless-release gate's decision (1d.5b.1), hoisted out of the two `Promoting` arms so the
/// branch is covered ONCE (mirroring `freezing_advance`): `ReleaseSubscribe` fires only when BOTH
/// the dest acked the ordered promote (`promote_acked`) AND the gateway reported the dest delivered
/// to every observer (`dest_delivered`) — otherwise the saga stays in `Promoting`, recording the
/// condition that just arrived. Releasing the source sub only after the dest is delivered+rendered
/// is the seamless no-vanish property (the FORK-0a overlap held through the dest's first frame).
fn promoting_advance(
    ctx: &SagaCtx,
    new_fence: Fence,
    promote_acked: bool,
    dest_delivered: bool,
    rehome_target: Option<NodeId>,
) -> (SagaState, Vec<SagaAction>) {
    match (promote_acked, dest_delivered) {
        // THE EXTERIOR WALK ends at the promote ack: there is no source subscription to release.
        (true, true) if ctx.exterior => {
            (SagaState::Done { new_fence }, vec![SagaAction::Tombstone])
        }
        (true, true) => (SagaState::Releasing { new_fence }, release_with_head(ctx)),
        // Stay in Promoting recording the condition that just arrived — preserving `rehome_target`
        // so a re-homed saga's later Timeout still re-drives the adopt to the live target (D-37 2d).
        _ => (
            SagaState::Promoting {
                new_fence,
                promote_acked,
                dest_delivered,
                rehome_target,
            },
            vec![],
        ),
    }
}

/// ★ F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (c)): THE ONE SHAPE OF EACH RELEASE — the directory's head of the
/// subject to the gateway, then the release of the source's picture. The gateway reads them in this order on the saga
/// lane, so a head that a re-home's death lost moves the session to the holder before the release closes any picture.
///
/// **Example.** A player's hand-over toward the galaxy was re-homed to System 7, and the orchestrator died before the
/// re-home's head reached the gateway. At the restored hand-over's deadline the head moves the stick to System 7, and the
/// release then finds System 7's picture as the player's own and keeps it.
fn release_with_head(ctx: &SagaCtx) -> Vec<SagaAction> {
    vec![
        SagaAction::HeadToGateway,
        SagaAction::Send(TransferControl::ReleaseSubscribe {
            transfer: ctx.transfer,
            session: ctx.session,
            src: ctx.source,
        }),
    ]
}

/// ★ F6-5 PART (b) (ruling PH68; the step 1 plan's §3.98 item 4 (b)): THE OVERTAKEN END IS A RELEASE. A player's
/// hand-over moves to `Releasing` at its own fence and releases its source's picture, with the head first; the
/// gateway's `Released` then ends it `Done` as an ordinary one ends. A hull's exterior walk has no picture to release
/// and ends `Done` with its tombstone, as before F6-5.
///
/// **Example.** A player walks from System 7 into the galaxy, the galaxy acknowledges, and the player turns back into
/// System 7 before the galaxy's picture reaches the client. The later hand-over commits, and at the older one's next
/// deadline the older one releases the picture of System 7 that it started from.
fn overtaken_end(ctx: &SagaCtx, new_fence: Fence) -> (SagaState, Vec<SagaAction>) {
    match ctx.exterior {
        true => (SagaState::Done { new_fence }, vec![SagaAction::Tombstone]),
        false => (SagaState::Releasing { new_fence }, release_with_head(ctx)),
    }
}

/// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): the end of a hand-over whose session ended before its commit. It
/// aborts at once and clears its lock; no compensator goes to the gateway (it holds no session to thaw or to tear down,
/// and it drops each command of one, `transfer_unroutable`), and no rejection goes to a client that left. Then the
/// subject's record goes at the source's fence, the fence that the hand-over found. The lock is cleared first, because
/// the directory refuses to revoke a locked record.
fn session_ended_before_the_commit(ctx: &SagaCtx) -> (SagaState, Vec<SagaAction>) {
    (
        SagaState::Aborted {
            reason: AbortReason::SessionEnded,
        },
        vec![
            SagaAction::ClearTransferLock,
            SagaAction::EndSession {
                fence: ctx.expected_fence,
                target: None,
            },
            SagaAction::Tombstone,
        ],
    )
}

/// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): the end of a hand-over whose session ended after its commit. It is
/// done: the subject's record goes at `new_fence` (the commit's, or a re-home's), and a re-home's `target` gets the head
/// beside the source and the destination.
fn session_ended_after_the_commit(
    new_fence: Fence,
    target: Option<NodeId>,
) -> (SagaState, Vec<SagaAction>) {
    (
        SagaState::Done { new_fence },
        vec![
            SagaAction::EndSession {
                fence: new_fence,
                target,
            },
            SagaAction::Tombstone,
        ],
    )
}

/// Abort before any freeze happened: tear down the dest; the source never stopped.
fn abort_from_pre_freeze(ctx: &SagaCtx, reason: AbortReason) -> (SagaState, Vec<SagaAction>) {
    if ctx.exterior {
        return abort_exterior(reason);
    }
    (
        SagaState::Aborting {
            reason,
            awaiting_thaw: false,
            awaiting_abort_ack: true,
        },
        vec![
            SagaAction::Send(TransferControl::AbortTransfer {
                transfer: ctx.transfer,
                session: ctx.session,
            }),
            SagaAction::NotifyRejected(reason),
        ],
    )
}

/// Abort after FreezeSource was issued: the compensator chain MUST thaw the source.
/// THE EXTERIOR WALK's abort: nothing at a gateway to thaw or to ack, so the saga is terminal at once.
/// The source learns through the rejection's `CrossingAborted`, which clears its latch and thaws the
/// child it froze — the same reply an occupant's source gets.
fn abort_exterior(reason: AbortReason) -> (SagaState, Vec<SagaAction>) {
    (
        SagaState::Aborted { reason },
        vec![
            SagaAction::NotifyRejected(reason),
            SagaAction::ClearTransferLock,
            SagaAction::Tombstone,
        ],
    )
}

fn abort_with_thaw(ctx: &SagaCtx, reason: AbortReason) -> (SagaState, Vec<SagaAction>) {
    if ctx.exterior {
        return abort_exterior(reason);
    }
    (
        SagaState::Aborting {
            reason,
            awaiting_thaw: true,
            awaiting_abort_ack: true,
        },
        vec![
            SagaAction::Send(TransferControl::ThawSource {
                transfer: ctx.transfer,
                session: ctx.session,
            }),
            SagaAction::Send(TransferControl::AbortTransfer {
                transfer: ctx.transfer,
                session: ctx.session,
            }),
            SagaAction::NotifyRejected(reason),
        ],
    )
}

/// Compensation bookkeeping: both acks must arrive (in any order, any number of
/// times) before the saga is terminally `Aborted`.
fn step_aborting(
    ctx: &SagaCtx,
    reason: AbortReason,
    awaiting_thaw: bool,
    awaiting_abort_ack: bool,
    event: SagaEvent,
) -> (SagaState, Vec<SagaAction>) {
    // TIMEOUT (Slice 2a): the deadline producer RE-DRIVES the still-outstanding compensator command(s)
    // — a saga PARKED in Aborting (a dropped `ThawSource`/`AbortTransfer` ack) would otherwise never
    // reach terminal (the FSM's landing pad was a no-op before 2a; the "wrapper's retry" never
    // existed). State + awaiting flags UNCHANGED; `apply_thaw`/`apply_abort` re-ack idempotently. NO
    // `ClearTransferLock` here — that fires only on the terminal edge below. The two `if`s are SPLIT
    // (not `&&`) so each false arm stays a covered region (HR5).
    if let SagaEvent::Timeout = event {
        let mut actions = Vec::new();
        if awaiting_thaw {
            actions.push(SagaAction::Send(TransferControl::ThawSource {
                transfer: ctx.transfer,
                session: ctx.session,
            }));
        }
        if awaiting_abort_ack {
            actions.push(SagaAction::Send(TransferControl::AbortTransfer {
                transfer: ctx.transfer,
                session: ctx.session,
            }));
        }
        return (
            SagaState::Aborting {
                reason,
                awaiting_thaw,
                awaiting_abort_ack,
            },
            actions,
        );
    }
    let (awaiting_thaw, awaiting_abort_ack) = match event {
        SagaEvent::SourceThawed => (false, awaiting_abort_ack),
        SagaEvent::DestAborted => (awaiting_thaw, false),
        _ => (awaiting_thaw, awaiting_abort_ack),
    };
    if awaiting_thaw || awaiting_abort_ack {
        (
            SagaState::Aborting {
                reason,
                awaiting_thaw,
                awaiting_abort_ack,
            },
            vec![],
        )
    } else {
        // TERMINAL: clear the directory lock (D-1) at the terminal edge — after BOTH compensator acks,
        // so the gateway's `apply_abort` has pruned the session journal (RACE-1 closed), then tombstone.
        (
            SagaState::Aborted { reason },
            vec![SagaAction::ClearTransferLock, SagaAction::Tombstone],
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;
    use vd_core::pose::RealmId;
    use vd_wire::seams::transfer_control::SpatialReject;

    fn ctx(needs_provision: bool) -> SagaCtx {
        ctx_class(needs_provision, DurabilityClass::Durable)
    }

    fn ctx_class(needs_provision: bool, class: DurabilityClass) -> SagaCtx {
        SagaCtx {
            transfer: TransferId(1),
            session: SessionId(2),
            subject: DirectoryKey::Realm(RealmId::System(3)),
            expected_fence: Fence(5),
            source: NodeId(10),
            dest: NodeId(20),
            class,
            needs_provision,
            from_realm: RealmId::System(3),
            to_realm: RealmId::System(4),
            // A System dest needs no parent (the frame is a one-field lift) — the FSM tests never rebind.
            to_parent: None,
            exterior: false,
        }
    }

    /// Drive a state through events, collecting all actions.
    fn drive(
        c: &SagaCtx,
        mut state: SagaState,
        events: &[SagaEvent],
    ) -> (SagaState, Vec<SagaAction>) {
        let mut all = Vec::new();
        for &e in events {
            let (next, actions) = step(c, state, e);
            state = next;
            all.extend(actions);
        }
        (state, all)
    }

    #[test]
    fn durable_commit_issues_a_directory_cas() {
        let c = ctx(false); // Durable
        let (state, actions) = drive_from_freeze(&c);
        assert_eq!(
            state,
            SagaState::CommittingCas {
                marker_seq: 9,
                drained_seq: 9,
            }
        );
        assert!(
            actions.contains(&SagaAction::IssueCommitCas { expected: Fence(5) }),
            "Durable commits via the directory CAS: {actions:?}"
        );
        assert!(
            !actions
                .iter()
                .any(|a| matches!(a, SagaAction::IssueTransientGo { .. })),
            "no go-token for a Durable subject"
        );
    }

    #[test]
    fn transient_takes_the_short_path_to_the_batched_go_token() {
        // HR2 fan-out at `start` (D-7, the FIRST class branch): a Transient subject SKIPS
        // Prepare/Cut/Freeze and enters BatchCommitting DIRECTLY, issuing the batched TransientGo
        // go-token (NOT a per-entity CAS, NOT the session walk). CasWon enters the post-commit
        // `BatchHandoff` tail (D-7d) — the saga OWNS the adopt-before-drop choreography to its terminal
        // (the transient twin of the durable demote/promote tail), tombstoning only at `SourceRetired`.
        let c = ctx_class(false, DurabilityClass::Transient);
        let (state, actions) = start(&c);
        assert_eq!(
            state,
            SagaState::BatchCommitting {
                step_id: TRANSIENT_BATCH_STEP
            },
            "a Transient subject enters the short path directly from start"
        );
        assert_eq!(
            actions,
            vec![SagaAction::IssueTransientGo { expected: Fence(5) }],
            "the short path issues the batched go-token immediately (no PrepareSubscribe)"
        );

        // CasWon (the go-token committed) → the POST-COMMIT TAIL (D-7d), NOT a tombstone: the saga now
        // owns the adopt-before-drop choreography (the transient twin of the durable demote/promote tail).
        let new_fence = Fence(5).next();
        let (tail, actions) = step(&c, state, SagaEvent::CasWon { new_fence });
        assert_eq!(
            tail,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitAdopt,
                new_fence
            },
            "CasWon enters the post-commit handoff tail awaiting the dest's BatchAdopted"
        );
        assert_eq!(
            actions,
            vec![],
            "no egress on entering AwaitAdopt — the dest adopts autonomously off the redelivered envelope"
        );

        // The choreography acks walk the tail to Done, each emitting exactly its one egress.
        let (s, acts) = step(&c, tail, SagaEvent::BatchAdopted);
        assert_eq!(
            s,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitRelease,
                new_fence
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::EmitTransientRelease { fence: new_fence }]
        );
        let (s, acts) = step(&c, s, SagaEvent::SourceDropApplied);
        assert_eq!(
            s,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitPromote,
                new_fence
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::EmitTransientPromote { fence: new_fence }]
        );
        let (s, acts) = step(&c, s, SagaEvent::DestDropApplied);
        assert_eq!(
            s,
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitComplete,
                new_fence
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::EmitReleaseComplete { fence: new_fence }]
        );
        let (done, acts) = step(&c, s, SagaEvent::SourceRetired);
        assert_eq!(done, SagaState::Done { new_fence });
        assert_eq!(acts, vec![SagaAction::Tombstone]);

        // A go-token Timeout in BatchCommitting re-drives the SAME go-token idempotently (forward-only,
        // never aborts) — the transient twin of the CommittingCas re-issue.
        let (held, actions) = step(&c, state, SagaEvent::Timeout);
        assert_eq!(held, state);
        assert_eq!(
            actions,
            vec![SagaAction::IssueTransientGo { expected: Fence(5) }]
        );

        // Each BatchHandoff phase RE-EMITS its one pending egress on a Timeout (the producer re-drive,
        // idempotent — the shard journals by step). ★ CORRECTED (slice 2's part 2d; the step 1 plan's §3.65 item 3):
        // AwaitAdopt sends D5's re-solicit to the SOURCE in place of CA-1 S3's probe `EmitReSolicit` (still the
        // phase's orch→source egress; it never advances the phase).
        let await_adopt = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence,
        };
        assert_eq!(
            step(&c, await_adopt, SagaEvent::Timeout),
            (
                await_adopt,
                vec![SagaAction::EmitTransientReSolicit { fence: new_fence }]
            )
        );
        let await_release = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitRelease,
            new_fence,
        };
        assert_eq!(
            step(&c, await_release, SagaEvent::Timeout),
            (
                await_release,
                vec![SagaAction::EmitTransientRelease { fence: new_fence }]
            )
        );
        let await_promote = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitPromote,
            new_fence,
        };
        assert_eq!(
            step(&c, await_promote, SagaEvent::Timeout),
            (
                await_promote,
                vec![SagaAction::EmitTransientPromote { fence: new_fence }]
            )
        );
        let await_complete = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitComplete,
            new_fence,
        };
        assert_eq!(
            step(&c, await_complete, SagaEvent::Timeout),
            (
                await_complete,
                vec![SagaAction::EmitReleaseComplete { fence: new_fence }]
            )
        );
    }

    /// ★ G-ADOPT-RESOLICIT, THE SAGA'S PART (limit 11.1; ruling PH49; the step 1 plan's §3.65 items 3 and 7; written
    /// before its run): a loose hand-over in `BatchHandoff::AwaitAdopt` sends D5's re-solicit to its source at the phase's
    /// timeout, so a live source ships the batch again, and a batch that waited at its destination (an item met a late
    /// copy of its thing) lands at a later delivery. The send to a dead source still fails, as the old probe's did, so the
    /// pre-adopt discard stays reachable. The phase does not change.
    ///
    /// Predicted on today's code: FAILS (it sends the old probe `EmitReSolicit`, which a live source answers with
    /// nothing).
    #[test]
    fn g_adopt_resolicit_a_waiting_adopt_asks_the_source_to_ship_again() {
        let c = ctx_class(false, DurabilityClass::Transient);
        let new_fence = Fence(5).next();
        let await_adopt = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence,
        };
        assert_eq!(
            step(&c, await_adopt, SagaEvent::Timeout),
            (
                await_adopt,
                vec![SagaAction::EmitTransientReSolicit { fence: new_fence }]
            )
        );
    }

    #[test]
    fn batch_handoff_resolves_terminally_on_a_dead_participant() {
        // D-7d / R-6d3c dead-resolution arms (terminal on FIRST fire — straight to Done + Tombstone,
        // NEVER back to BatchHandoff, so the D-37 forever-bounce is structurally impossible). A dead DEST
        // abandons the source's retained copy (accounted loss) from EVERY phase (the `..` phase wildcard).
        // A dead SOURCE splits BY PHASE (R-6d3c): a POST-ADOPT phase self-promotes the dest from the
        // go-token (zero loss, `SourceUnreachable`); PRE-adopt `AwaitAdopt` discards-to-dest + counts the
        // loss (`SourceUnreachablePreAdopt`) — NEVER self-promotes an empty dest.
        // ★ CORRECTED by D2b (slice 2; ruling PH48; the step 1 plan's §3.61): the dead source's resolution after the
        // adopt no longer ends at once. Before the promote's proof it promotes the dest alone and waits in
        // `PromoteAlone`; after the proof (`AwaitComplete`) it ends at once with no egress.
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        // DEST-dead abandon: every phase (unchanged wildcard arm; ★ D2b adds `PromoteAlone`).
        for phase in [
            BatchHandoffPhase::AwaitAdopt,
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitPromote,
            BatchHandoffPhase::AwaitComplete,
            BatchHandoffPhase::PromoteAlone,
        ] {
            let st = SagaState::BatchHandoff {
                phase,
                new_fence: nf,
            };
            assert_eq!(
                step(&c, st, SagaEvent::DestUnreachable),
                (
                    SagaState::Done { new_fence: nf },
                    vec![
                        SagaAction::EmitTransientAbandon { fence: nf },
                        SagaAction::Tombstone
                    ]
                ),
                "dead dest → abandon the source copy as accounted loss, then Done"
            );
        }
        // SOURCE-dead POST-ADOPT, before the promote's proof: self-promote the dest from the go-token and wait
        // for its proof (★ CORRECTED by D2b: it went to Done with a tombstone).
        for phase in [
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitPromote,
        ] {
            let st = SagaState::BatchHandoff {
                phase,
                new_fence: nf,
            };
            assert_eq!(
                step(&c, st, SagaEvent::SourceUnreachable),
                (
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::PromoteAlone,
                        new_fence: nf,
                    },
                    vec![SagaAction::EmitTransientPromote { fence: nf }]
                ),
                "dead source POST-adopt → self-promote the dest from the go-token, then wait for its proof"
            );
        }
        // SOURCE-dead after the promote's proof (`AwaitComplete`): the dest holds the batch and the dead source holds
        // the only other copy, so the saga ends at once and sends nothing (★ CORRECTED by D2b: it sent the promote;
        // ★ F8-16c: the producer gives the event here only where the source can hold no copy any more).
        let await_complete = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitComplete,
            new_fence: nf,
        };
        assert_eq!(
            step(&c, await_complete, SagaEvent::SourceUnreachable),
            (
                SagaState::Done { new_fence: nf },
                vec![SagaAction::Tombstone]
            ),
            "dead source after the promote's proof → Done, no promote again"
        );
        // SOURCE-dead PRE-ADOPT (AwaitAdopt): discard-to-dest + count the loss, then Done.
        let await_adopt = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: nf,
        };
        assert_eq!(
            step(&c, await_adopt, SagaEvent::SourceUnreachablePreAdopt),
            (
                SagaState::Done { new_fence: nf },
                vec![
                    SagaAction::EmitTransientDiscard { fence: nf },
                    SagaAction::CountBatchLostSourceCrash,
                    SagaAction::Tombstone
                ]
            ),
            "dead source PRE-adopt → discard-to-dest + count the loss (NEVER self-promote an empty dest)"
        );
    }

    /// ★ D2b (slice 2; ruling PH48; the step 1 plan's §3.60 item 3 and §3.61): the promote alone waits for the
    /// destination's proof. A timeout sends the promote again; ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.125,
    /// rule B-9): the proof goes on to `AwaitComplete` and tells the source that its copy is over (it ended the saga);
    /// a dead destination abandons (the list in the test above); every other event changes nothing, a stale
    /// dead-source event among them, so the resolution counts once. Example: System 7 died after the galaxy adopted
    /// its crate; the saga sends the galaxy the promote until the galaxy proves it, and then it tells System 7, which
    /// can be cut off only.
    #[test]
    fn promote_alone_waits_for_the_destinations_proof() {
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        let st = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::PromoteAlone,
            new_fence: nf,
        };
        assert_eq!(
            step(&c, st, SagaEvent::Timeout),
            (st, vec![SagaAction::EmitTransientPromote { fence: nf }]),
            "a timeout sends the promote again"
        );
        assert_eq!(
            step(&c, st, SagaEvent::DestDropApplied),
            (
                SagaState::BatchHandoff {
                    phase: BatchHandoffPhase::AwaitComplete,
                    new_fence: nf,
                },
                vec![SagaAction::EmitReleaseComplete { fence: nf }]
            ),
            "the destination's proof goes on: the source is told that its copy is over"
        );
        let unchanged: Vec<(SagaState, Vec<SagaAction>)> = [
            SagaEvent::SourceUnreachable,
            SagaEvent::SourceUnreachablePreAdopt,
            SagaEvent::SourceSilent,
            SagaEvent::BatchAdopted,
            SagaEvent::SourceDropApplied,
            SagaEvent::SourceRetired,
        ]
        .into_iter()
        .map(|event| step(&c, st, event))
        .collect();
        assert_eq!(
            unchanged,
            vec![(st, vec![]); 6],
            "every other event in PromoteAlone changes nothing"
        );
    }

    /// ★ G-CRATE-ENDS, THE MACHINE'S PART (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1
    /// (lllllllllllll)): A LOOSE THING'S HAND-OVER ENDS ONLY WHERE ITS SOURCE HOLDS NO COPY OF IT, OR CAN HOLD NONE.
    /// Required, all exact:
    /// - (a) from the promote alone each way to the end passes the source: with the proof it is told that its copy is over,
    ///   with "no copy" it is told to keep the thing, and the end comes at its own word, or where it can hold no copy any
    ///   more (then a thing that nobody else holds is counted as lost);
    /// - (b) a source that is silent before the adopt keeps the thing, and in each other phase its silence changes nothing;
    /// - (c) a destination that holds the thing by this hand-over already, before the adopt: the source's copy is over.
    ///
    /// Example: System 7's computer is cut off for a minute while its crate flies into the galaxy. The galaxy takes the
    /// crate alone, and the hand-over waits for System 7's word for as long as the cut lasts.
    #[test]
    fn g_crate_ends_a_loose_hand_over_ends_where_its_source_holds_no_copy() {
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        let at = |phase| SagaState::BatchHandoff {
            phase,
            new_fence: nf,
        };
        let done = SagaState::Done { new_fence: nf };
        let ends = |begins: BatchHandoffPhase, events: &[SagaEvent]| {
            let mut state = at(begins);
            let mut said = Vec::new();
            for event in events {
                let (next, actions) = step(&c, state, *event);
                state = next;
                said.extend(actions);
            }
            (state, said)
        };
        let is_over = SagaAction::EmitReleaseComplete { fence: nf };
        let keep = SagaAction::EmitTransientKeep;
        let lost = [
            SagaAction::EmitTransientDiscard { fence: nf },
            SagaAction::CountBatchLostSourceCrash,
            SagaAction::Tombstone,
        ];
        let alone = BatchHandoffPhase::PromoteAlone;
        // (a) The ways out of the promote alone.
        assert_eq!(
            [
                ends(alone, &[SagaEvent::DestDropApplied]),
                ends(
                    alone,
                    &[SagaEvent::DestDropApplied, SagaEvent::SourceRetired]
                ),
                ends(
                    alone,
                    &[SagaEvent::DestDropApplied, SagaEvent::SourceUnreachable]
                ),
                ends(alone, &[SagaEvent::DestHoldsNoCopy]),
                ends(alone, &[SagaEvent::DestHoldsNoCopy, SagaEvent::SourceKept]),
                ends(
                    alone,
                    &[
                        SagaEvent::DestHoldsNoCopy,
                        SagaEvent::SourceUnreachablePreAdopt
                    ]
                ),
            ],
            [
                (at(BatchHandoffPhase::AwaitComplete), vec![is_over]),
                (done, vec![is_over, SagaAction::Tombstone]),
                (done, vec![is_over, SagaAction::Tombstone]),
                (at(BatchHandoffPhase::KeepAtSource), vec![keep]),
                (done, vec![keep, SagaAction::Tombstone]),
                (done, [vec![keep], lost.to_vec()].concat()),
            ],
        );
        // (b) A silent source, phase by phase.
        let phases = [
            BatchHandoffPhase::AwaitAdopt,
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitPromote,
            BatchHandoffPhase::AwaitComplete,
            BatchHandoffPhase::PromoteAlone,
            BatchHandoffPhase::KeepAtSource,
        ];
        let [before_the_adopt, others @ ..] =
            phases.map(|phase| ends(phase, &[SagaEvent::SourceSilent]));
        assert_eq!(
            before_the_adopt,
            (at(BatchHandoffPhase::KeepAtSource), vec![keep])
        );
        let [_, waits @ ..] = phases.map(|phase| (at(phase), vec![]));
        assert_eq!(others, waits);
        // (c) A hand-over that a late request started a second time.
        assert_eq!(
            ends(
                BatchHandoffPhase::AwaitAdopt,
                &[SagaEvent::DestDropApplied, SagaEvent::SourceRetired]
            ),
            (done, vec![is_over, SagaAction::Tombstone]),
        );
    }

    /// ★ G-FOLLOWS 6, THE MACHINE'S PART (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): A DESTINATION THAT REFUSES A
    /// LOOSE THING'S BATCH HOLDS NOTHING OF IT. Required, exact: before the adopt, and where the promote waits for its proof, the
    /// source keeps the thing and is told so; in each other phase, and in every state of a player's or a ship's hand-over, the
    /// refusal changes nothing.
    ///
    /// Example: a crate floats out of a ship into the galaxy, and the galaxy's computer starts again before the crate's promote.
    /// The batch comes once more, and the galaxy cannot place the crate now, because the ship flew into System 7 in the meantime.
    /// The crate floats on in the ship.
    ///
    /// PREDICTED before the rule: FAILS where the promote waits: the refusal changes nothing there, and no computer moves the crate
    /// any more, because its source released it.
    #[test]
    fn g_follows_6_a_refused_batch_keeps_its_thing_also_where_the_promote_waits() {
        let nf = Fence(6);
        let at = |phase| SagaState::BatchHandoff {
            phase,
            new_fence: nf,
        };
        let loose = ctx_class(false, DurabilityClass::Transient);
        let phases = [
            BatchHandoffPhase::AwaitAdopt,
            BatchHandoffPhase::AwaitPromote,
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitComplete,
            BatchHandoffPhase::PromoteAlone,
            BatchHandoffPhase::KeepAtSource,
        ];
        let keeps = (
            at(BatchHandoffPhase::KeepAtSource),
            vec![SagaAction::EmitTransientKeep],
        );
        let stays = |phase| (at(phase), vec![]);
        let [_, _, others @ ..] = phases;
        let refused = phases.map(|phase| step(&loose, at(phase), SagaEvent::DestRefused));
        assert_eq!(
            refused.to_vec(),
            [vec![keeps; 2], others.map(stays).to_vec()].concat(),
            "a loose thing's hand-over, by phase"
        );
        let is_loose = |state: &SagaState| matches!(state, SagaState::BatchHandoff { .. });
        for state in every_state().into_iter().filter(|state| !is_loose(state)) {
            let next = step(&ctx(false), state, SagaEvent::DestRefused);
            assert_eq!(next, (state, vec![]), "a player's or a ship's hand-over");
        }
    }

    /// ★ G-KEEP-FSM (F8-10; ruling PH79; the step 1 plan's §3.109 item 4 (3), written before its run): the destination
    /// refused the batch, so the saga keeps the thing at its source. `AwaitAdopt` with `DestRefused` goes to
    /// `KeepAtSource` and sends the keep; `KeepAtSource` with `Timeout` sends the keep again; with `SourceKept` it ends
    /// (`Done`, `Tombstone`); with `DestUnreachable` it stays and sends the keep again (the destination holds nothing,
    /// so no abandon); with `SourceUnreachablePreAdopt` it ends with the discard and the counted loss. `DestRefused` in
    /// each other phase (★ RESTATED, F8-16c: but `AwaitPromote`, G-FOLLOWS 6), and `SourceKept` in each phase but
    /// `KeepAtSource`, change nothing. Example: System 7 refused a
    /// crate that floated out of a hull; the saga tells the ship's shard to keep it and ends at its acknowledgement.
    /// PREDICTED: does not build on the scaffold (the phase, the events and the action are new); PASSES after the
    /// build.
    #[test]
    fn g_keep_fsm_a_refused_batch_keeps_its_thing_at_its_source() {
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        let at = |phase| SagaState::BatchHandoff {
            phase,
            new_fence: nf,
        };
        let keep = at(BatchHandoffPhase::KeepAtSource);
        assert_eq!(
            step(
                &c,
                at(BatchHandoffPhase::AwaitAdopt),
                SagaEvent::DestRefused
            ),
            (keep, vec![SagaAction::EmitTransientKeep]),
            "the refusal moves the saga to KeepAtSource and sends the keep"
        );
        assert_eq!(
            step(&c, keep, SagaEvent::Timeout),
            (keep, vec![SagaAction::EmitTransientKeep]),
            "a timeout sends the keep again"
        );
        assert_eq!(
            step(&c, keep, SagaEvent::SourceKept),
            (
                SagaState::Done { new_fence: nf },
                vec![SagaAction::Tombstone]
            ),
            "the source's acknowledgement ends the saga"
        );
        assert_eq!(
            step(&c, keep, SagaEvent::DestUnreachable),
            (keep, vec![SagaAction::EmitTransientKeep]),
            "a dead destination holds nothing: no abandon, the keep again"
        );
        assert_eq!(
            step(&c, keep, SagaEvent::SourceUnreachablePreAdopt),
            (
                SagaState::Done { new_fence: nf },
                vec![
                    SagaAction::EmitTransientDiscard { fence: nf },
                    SagaAction::CountBatchLostSourceCrash,
                    SagaAction::Tombstone
                ]
            ),
            "a dead source past its budget: the discard and the counted loss, as before the adopt"
        );
        let others = [
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitComplete,
            BatchHandoffPhase::PromoteAlone,
            BatchHandoffPhase::KeepAtSource,
        ];
        let refused: Vec<(SagaState, Vec<SagaAction>)> = others
            .into_iter()
            .map(|phase| step(&c, at(phase), SagaEvent::DestRefused))
            .collect();
        assert_eq!(
            refused,
            others
                .into_iter()
                .map(|phase| (at(phase), vec![]))
                .collect::<Vec<_>>(),
            "a refusal in each other phase changes nothing"
        );
        let kept_elsewhere = [
            BatchHandoffPhase::AwaitAdopt,
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitPromote,
            BatchHandoffPhase::AwaitComplete,
            BatchHandoffPhase::PromoteAlone,
        ];
        let acknowledged: Vec<(SagaState, Vec<SagaAction>)> = kept_elsewhere
            .into_iter()
            .map(|phase| step(&c, at(phase), SagaEvent::SourceKept))
            .collect();
        assert_eq!(
            acknowledged,
            kept_elsewhere
                .into_iter()
                .map(|phase| (at(phase), vec![]))
                .collect::<Vec<_>>(),
            "an acknowledgement of a keep in each other phase changes nothing"
        );
    }

    /// ★ D10 with D5 (rulings PH47 and PH48; the step 1 plan's §3.62 item 6.4; ★ ADDED with 2c's rules, written
    /// before its run): the destination holds no copy of the hand-over. In `AwaitPromote` the saga asks its source to
    /// ship the batch again and keeps its phase; ★ RESTATED (F8-16c; §3.125, rule B-9): in `PromoteAlone` it tells its
    /// source to keep the thing (it ended there); in every other phase
    /// the event changes nothing. Example: the galaxy restarted after it adopted a crate and before the crate's promote;
    /// the saga asks System 7 for the crate's batch again. Predicted: PASS.
    #[test]
    fn a_destination_with_no_copy_gets_the_batch_again_or_leaves_the_thing_at_its_source() {
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        let at = |phase| SagaState::BatchHandoff {
            phase,
            new_fence: nf,
        };
        assert_eq!(
            step(
                &c,
                at(BatchHandoffPhase::AwaitPromote),
                SagaEvent::DestHoldsNoCopy
            ),
            (
                at(BatchHandoffPhase::AwaitPromote),
                vec![SagaAction::EmitTransientReSolicit { fence: nf }]
            ),
            "the promote that found no copy asks the source for the batch again"
        );
        assert_eq!(
            step(
                &c,
                at(BatchHandoffPhase::PromoteAlone),
                SagaEvent::DestHoldsNoCopy
            ),
            (
                at(BatchHandoffPhase::KeepAtSource),
                vec![SagaAction::EmitTransientKeep]
            ),
            "with a silent source, the thing stays at its source"
        );
        let others = [
            BatchHandoffPhase::AwaitAdopt,
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitComplete,
        ];
        let unchanged: Vec<(SagaState, Vec<SagaAction>)> = others
            .into_iter()
            .map(|phase| step(&c, at(phase), SagaEvent::DestHoldsNoCopy))
            .collect();
        assert_eq!(
            unchanged,
            others
                .into_iter()
                .map(|phase| (at(phase), vec![]))
                .collect::<Vec<_>>(),
            "in every other phase the event changes nothing"
        );
    }

    #[test]
    fn await_adopt_source_unreachable_is_a_noop() {
        // The CROSSED event: a stale post-adopt `SourceUnreachable` reaching `AwaitAdopt` must NOT
        // self-promote an empty dest — the producer never emits it there (it emits
        // `SourceUnreachablePreAdopt`), so it falls through the terminal-absorb no-op catch-all.
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        let st = SagaState::BatchHandoff {
            phase: BatchHandoffPhase::AwaitAdopt,
            new_fence: nf,
        };
        assert_eq!(
            step(&c, st, SagaEvent::SourceUnreachable),
            (st, vec![]),
            "a stale SourceUnreachable at AwaitAdopt is an idempotent no-op (never self-promotes)"
        );
    }

    #[test]
    fn post_adopt_source_unreachable_pre_adopt_is_a_noop() {
        // The CROSSED event: a stale `SourceUnreachablePreAdopt` reaching a POST-adopt phase must NOT
        // discard a batch the dest already holds — the producer never emits it there, so it falls
        // through the terminal-absorb no-op catch-all.
        let c = ctx_class(false, DurabilityClass::Transient);
        let nf = Fence(5).next();
        for phase in [
            BatchHandoffPhase::AwaitRelease,
            BatchHandoffPhase::AwaitPromote,
            BatchHandoffPhase::AwaitComplete,
        ] {
            let st = SagaState::BatchHandoff {
                phase,
                new_fence: nf,
            };
            assert_eq!(
                step(&c, st, SagaEvent::SourceUnreachablePreAdopt),
                (st, vec![]),
                "a stale SourceUnreachablePreAdopt at a post-adopt phase is an idempotent no-op"
            );
        }
    }

    /// Drive a fresh saga to the commit-issue point and return (state, actions there). The
    /// pose-before-promote gate needs BOTH the freeze and the flush; the SECOND (here the flush)
    /// is where the commit action is emitted.
    fn drive_from_freeze(c: &SagaCtx) -> (SagaState, Vec<SagaAction>) {
        let (state, _) = drive(
            c,
            start(c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 9 },
                SagaEvent::SourceFrozen { drained_seq: 9 },
            ],
        );
        step(c, state, SagaEvent::SourceFlushed { drained_seq: 9 })
    }

    #[test]
    fn happy_path_reaches_done_with_two_checkpoints() {
        let c = ctx(false);
        let (state, mut actions) = start(&c);
        assert_eq!(state, SagaState::Preparing);
        let (state, rest) = drive(
            &c,
            state,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 17 },
                SagaEvent::SourceFrozen { drained_seq: 17 },
                SagaEvent::SourceFlushed { drained_seq: 17 },
                SagaEvent::CasWon {
                    new_fence: Fence(6),
                },
                SagaEvent::RouteSwapped,
                // The ordered demote-before-promote tail (1d.5b.1): source demote-ack, then the
                // dest promote-ack + the delivery watermark gate the source-sub release.
                SagaEvent::DemoteAcked,
                SagaEvent::PromoteAcked,
                SagaEvent::DestDelivered,
                SagaEvent::Released,
            ],
        );
        actions.extend(rest);
        assert_eq!(
            state,
            SagaState::Done {
                new_fence: Fence(6)
            }
        );

        let checkpoints = actions
            .iter()
            .filter(|a| **a == SagaAction::PersistCheckpoint)
            .count();
        assert_eq!(
            checkpoints, 2,
            "exactly two durable points on the happy path"
        );
        assert_eq!(actions.last(), Some(&SagaAction::Tombstone));

        // 1d.1: the source is told to flush its pose on entering Freezing, and the entity-state
        // crossing is emitted at commit, stamped with the new authority fence.
        assert!(
            actions.contains(&SagaAction::FlushSource),
            "the source is told to flush its pose: {actions:?}"
        );
        assert!(
            actions.contains(&SagaAction::EmitCrossing { fence: Fence(6) }),
            "the crossing is emitted at the new authority fence: {actions:?}"
        );

        // The full command sequence, in order.
        let sends: Vec<TransferControl> = actions
            .iter()
            .filter_map(|a| match a {
                SagaAction::Send(cmd) => Some(*cmd),
                _ => None,
            })
            .collect();
        assert_eq!(
            sends,
            vec![
                TransferControl::PrepareSubscribe {
                    transfer: c.transfer,
                    session: c.session,
                    dest: c.dest,
                },
                TransferControl::RequestCut {
                    transfer: c.transfer,
                    session: c.session,
                },
                TransferControl::FreezeSource {
                    transfer: c.transfer,
                    session: c.session,
                    marker_seq: 17,
                    dest: c.dest,
                },
                TransferControl::CommitAuthority {
                    transfer: c.transfer,
                    session: c.session,
                    new_fence: Fence(6),
                    subject: c.subject,
                },
                TransferControl::ReleaseSubscribe {
                    transfer: c.transfer,
                    session: c.session,
                    src: c.source,
                },
            ]
        );
    }

    #[test]
    fn warp_class_awaits_provision_and_aborts_safely_on_failure() {
        let c = ctx(true);
        let (state, actions) = start(&c);
        assert_eq!(state, SagaState::AwaitProvision);
        assert!(actions.is_empty(), "nothing to do until the dest exists");

        // Provisioning failure: the player snaps back to a live source — the saga
        // never touched it (no thaw needed).
        let (state, actions) = step(&c, state, SagaEvent::ProvisionFailed);
        assert_eq!(
            state,
            SagaState::Aborting {
                reason: AbortReason::ProvisionFailed,
                awaiting_thaw: false,
                awaiting_abort_ack: true,
            }
        );
        assert!(actions.contains(&SagaAction::NotifyRejected(AbortReason::ProvisionFailed)));
        let (state, _) = step(&c, state, SagaEvent::DestAborted);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::ProvisionFailed
            }
        );
    }

    #[test]
    fn provision_success_proceeds_to_prepare() {
        let c = ctx(true);
        let (state, _) = start(&c);
        let (state, actions) = step(&c, state, SagaEvent::ProvisionReady);
        assert_eq!(state, SagaState::Preparing);
        assert_eq!(
            actions,
            vec![SagaAction::Send(TransferControl::PrepareSubscribe {
                transfer: c.transfer,
                session: c.session,
                dest: c.dest,
            })]
        );
    }

    #[test]
    fn spatial_rejection_aborts_with_typed_feedback() {
        let c = ctx(false);
        let (state, _) = start(&c);
        let reject = PrepareReject::Spatial(SpatialReject::Obstructed);
        let (state, actions) = step(
            &c,
            state,
            SagaEvent::Prepared(PrepareResult::Rejected(reject)),
        );
        let expected_reason = AbortReason::PrepareRejected(reject);
        assert!(actions.contains(&SagaAction::NotifyRejected(expected_reason)));
        // No thaw: the source was never frozen.
        let has_thaw = actions
            .iter()
            .any(|a| matches!(a, SagaAction::Send(TransferControl::ThawSource { .. })));
        assert!(!has_thaw);
        let (state, _) = step(&c, state, SagaEvent::DestAborted);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: expected_reason
            }
        );
    }

    #[test]
    fn terminal_abort_clears_the_transfer_lock_via_both_paths() {
        // Slice 2a: the terminal Aborted edge emits ClearTransferLock (+ Tombstone) so the directory
        // lock clears (D-1) — via BOTH the pre-freeze path (no thaw) and the freeze path (thaw first).
        let c = ctx(false);
        let reject = PrepareReject::Spatial(SpatialReject::Obstructed);
        // (a) pre-freeze: Prepared-rejected → AbortTransfer; DestAborted → terminal.
        let (state, _) = step(
            &c,
            start(&c).0,
            SagaEvent::Prepared(PrepareResult::Rejected(reject)),
        );
        let (state, actions) = step(&c, state, SagaEvent::DestAborted);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::PrepareRejected(reject)
            }
        );
        assert!(
            actions.contains(&SagaAction::ClearTransferLock),
            "pre-freeze terminal abort clears the lock: {actions:?}"
        );
        assert!(actions.contains(&SagaAction::Tombstone));

        // (b) freeze path: freeze timeout → thaw + abort; SourceThawed then DestAborted → terminal.
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 5 },
                SagaEvent::Timeout, // freeze timeout → abort_with_thaw
                SagaEvent::SourceThawed,
            ],
        );
        let (state, actions) = step(&c, state, SagaEvent::DestAborted);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::FreezeTimeout
            }
        );
        assert!(
            actions.contains(&SagaAction::ClearTransferLock),
            "freeze-path terminal abort clears the lock too: {actions:?}"
        );
    }

    #[test]
    fn aborting_timeout_re_emits_only_the_outstanding_compensators() {
        // Slice 2a finding #6: a saga PARKED in Aborting (a dropped compensator ack) is re-driven by
        // the deadline producer's Timeout — re-emitting ONLY the still-outstanding command(s), state
        // and awaiting flags unchanged (apply_thaw/apply_abort re-ack idempotently).
        let c = ctx(false);
        let thaw = SagaAction::Send(TransferControl::ThawSource {
            transfer: c.transfer,
            session: c.session,
        });
        let abort = SagaAction::Send(TransferControl::AbortTransfer {
            transfer: c.transfer,
            session: c.session,
        });
        let r = AbortReason::FreezeTimeout;

        // BOTH outstanding: Timeout re-emits both (thaw before abort).
        let both = SagaState::Aborting {
            reason: r,
            awaiting_thaw: true,
            awaiting_abort_ack: true,
        };
        let (state, actions) = step(&c, both, SagaEvent::Timeout);
        assert_eq!(state, both);
        assert_eq!(actions, vec![thaw, abort]);

        // THAW-only (the abort ack already landed): re-emit ThawSource only.
        let thaw_only = SagaState::Aborting {
            reason: r,
            awaiting_thaw: true,
            awaiting_abort_ack: false,
        };
        let (state, actions) = step(&c, thaw_only, SagaEvent::Timeout);
        assert_eq!(state, thaw_only);
        assert_eq!(actions, vec![thaw]);

        // ABORT-only (the thaw ack already landed): re-emit AbortTransfer only.
        let abort_only = SagaState::Aborting {
            reason: r,
            awaiting_thaw: false,
            awaiting_abort_ack: true,
        };
        let (state, actions) = step(&c, abort_only, SagaEvent::Timeout);
        assert_eq!(state, abort_only);
        assert_eq!(actions, vec![abort]);
    }

    #[test]
    fn saga_tuning_validate_rejects_a_mistuned_budget() {
        // Slice 2a hardening (audit wf_75a8d57d): a 0 deadline (the abort-storm trap) or an abort
        // tighter than the re-drive is rejected LOUD at boot — never a silent abort storm.
        assert_eq!(SagaTuning::default().validate(), Ok(()));
        // ZeroDeadline — both operands of the bitwise `|`.
        assert_eq!(
            SagaTuning {
                redrive_deadline_ticks: 0,
                abort_deadline_ticks: 24,
            }
            .validate(),
            Err(SagaTuningError::ZeroDeadline)
        );
        assert_eq!(
            SagaTuning {
                redrive_deadline_ticks: 8,
                abort_deadline_ticks: 0,
            }
            .validate(),
            Err(SagaTuningError::ZeroDeadline)
        );
        // The destructive abort deadline below the cheap re-drive is rejected.
        assert_eq!(
            SagaTuning {
                redrive_deadline_ticks: 8,
                abort_deadline_ticks: 4,
            }
            .validate(),
            Err(SagaTuningError::AbortTighterThanRedrive {
                redrive: 8,
                abort: 4
            })
        );
    }

    #[test]
    fn the_request_ttl_derivation_outlasts_the_worst_healthy_saga_resolve() {
        // D-WORLD-2 cure: the armed crossing-request ttl is DERIVED, never picked. At the defaults it
        // is one destructive pre-CAS budget + one cheap re-drive per post-commit phase, strictly:
        // 24 + 4*8 + 1 = 57. The value equality doubles as the formula pin (a re-tuned constant that
        // silently changed the derivation would fail here).
        let saga = SagaTuning::default();
        assert_eq!(derive_request_ttl_ticks(&saga), 57);
        assert_eq!(
            u64::from(derive_request_ttl_ticks(&saga)),
            saga.abort_deadline_ticks
                + crate::rlm::POST_COMMIT_STEPS * saga.redrive_deadline_ticks
                + 1,
        );
        // The u32 saturation arm: a (nonsense) u64::MAX budget must clamp, never wrap.
        assert_eq!(
            derive_request_ttl_ticks(&SagaTuning {
                redrive_deadline_ticks: u64::MAX,
                abort_deadline_ticks: u64::MAX,
            }),
            u32::MAX,
        );
    }

    #[test]
    fn the_redrive_budget_derivation_is_the_saga_patience_ratio() {
        // D-WORLD-2 cure: as many cheap re-drive windows as fit inside one destructive abort budget.
        // Defaults: 24 / 8 = 3 re-drives before the local exhaustion abort.
        assert_eq!(derive_crossing_redrive_budget(&SagaTuning::default()), 3);
        // An equal pair derives to exactly one re-drive (the ratio floor is reached, not the .max).
        assert_eq!(
            derive_crossing_redrive_budget(&SagaTuning {
                redrive_deadline_ticks: 8,
                abort_deadline_ticks: 8,
            }),
            1,
        );
        // A validate-rejected inverted pair still derives the honest floor of ONE re-drive (defensive
        // — the `.max(1)` on the ratio).
        assert_eq!(
            derive_crossing_redrive_budget(&SagaTuning {
                redrive_deadline_ticks: 8,
                abort_deadline_ticks: 4,
            }),
            1,
        );
        // A validate-rejected zero redrive deadline must not divide by zero (the `.max(1)` divisor).
        assert_eq!(
            derive_crossing_redrive_budget(&SagaTuning {
                redrive_deadline_ticks: 0,
                abort_deadline_ticks: 24,
            }),
            24,
        );
        // The u32 saturation arm: a u64::MAX ratio must clamp, never wrap.
        assert_eq!(
            derive_crossing_redrive_budget(&SagaTuning {
                redrive_deadline_ticks: 0,
                abort_deadline_ticks: u64::MAX,
            }),
            u32::MAX,
        );
    }

    /// ★ The rows' life W (slice 2's part 2d; the step 1 plan's §3.65 item 5.3): 32 re-drive periods, 256 ticks at the
    /// defaults, saturating into the `u32` field.
    #[test]
    fn the_rows_life_is_thirty_two_re_drive_periods() {
        assert_eq!(derive_rows_life_ticks(&SagaTuning::default()), 256);
        assert_eq!(
            derive_rows_life_ticks(&SagaTuning {
                redrive_deadline_ticks: u64::MAX,
                abort_deadline_ticks: 24,
            }),
            u32::MAX,
        );
    }

    #[test]
    fn liveness_tuning_validate_rejects_a_budget_with_no_evidence() {
        // D-3 Slice 0: the dead-vs-slow confirmation budget. The rigs' default (n=1) and the cloud's (n=3) validate;
        // a 0 confirmation count would confirm a peer dead with no evidence, and it is rejected LOUD at boot.
        assert_eq!(LivenessTuning::default().validate(), Ok(()));
        assert_eq!(LivenessTuning::cloud().n_consecutive_unreachable, 3);
        assert_eq!(LivenessTuning::cloud().validate(), Ok(()));
        let none = LivenessTuning {
            n_consecutive_unreachable: 0,
        };
        assert_eq!(none.validate(), Err(LivenessTuningError::ZeroConsecutive));
    }

    #[test]
    fn a_stray_non_timeout_event_in_aborting_is_a_noop() {
        // The match's `_` arm: a stray event (neither SourceThawed/DestAborted nor Timeout) in
        // Aborting leaves state + flags unchanged and emits nothing (an at-least-once duplicate).
        let c = ctx(false);
        let aborting = SagaState::Aborting {
            reason: AbortReason::CutTimeout,
            awaiting_thaw: false,
            awaiting_abort_ack: true,
        };
        let (state, actions) = step(&c, aborting, SagaEvent::Prepared(PrepareResult::Ready));
        assert_eq!(state, aborting);
        assert!(actions.is_empty());
    }

    #[test]
    fn freeze_timeout_always_thaws_the_source() {
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 5 },
            ],
        );
        assert_eq!(
            state,
            SagaState::Freezing {
                marker_seq: 5,
                frozen_drained: None,
                flushed: false,
            }
        );
        let (state, actions) = step(&c, state, SagaEvent::Timeout);
        let thaw = SagaAction::Send(TransferControl::ThawSource {
            transfer: c.transfer,
            session: c.session,
        });
        assert!(actions.contains(&thaw), "the compensator MUST fire");
        // Acks may arrive in any order; both are required for terminality.
        let (state, _) = step(&c, state, SagaEvent::DestAborted);
        let (state, _) = step(&c, state, SagaEvent::SourceThawed);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::FreezeTimeout
            }
        );
    }

    #[test]
    fn cancel_during_freeze_thaws_the_source() {
        // The deterministic twin of the (Freezing, Cancel) arm — the proptests only
        // hit it probabilistically, and coverage must never depend on random draws.
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 5 },
            ],
        );
        let (state, actions) = step(&c, state, SagaEvent::Cancel);
        let thaw = SagaAction::Send(TransferControl::ThawSource {
            transfer: c.transfer,
            session: c.session,
        });
        assert!(actions.contains(&thaw), "the compensator MUST fire");
        let (state, _) = step(&c, state, SagaEvent::DestAborted);
        let (state, _) = step(&c, state, SagaEvent::SourceThawed);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::Cancelled
            }
        );
    }

    #[test]
    fn cutting_cancel_aborts_from_pre_freeze_deterministically() {
        // The deterministic twin of the (Cutting, Cancel) arm — like the (Freezing, Cancel) twin above,
        // the proptests only hit it probabilistically, so coverage must never depend on random draws.
        // `Prepared(Ready)` advances Preparing → Cutting; a Cancel there aborts BEFORE the freeze (no thaw
        // compensator needed) and rejects the transfer.
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[SagaEvent::Prepared(PrepareResult::Ready)],
        );
        assert_eq!(state, SagaState::Cutting);
        let (next, actions) = step(&c, state, SagaEvent::Cancel);
        assert_eq!(
            next,
            SagaState::Aborting {
                reason: AbortReason::Cancelled,
                awaiting_thaw: false,
                awaiting_abort_ack: true,
            }
        );
        assert!(actions.contains(&SagaAction::NotifyRejected(AbortReason::Cancelled)));
        assert!(
            actions.contains(&SagaAction::Send(TransferControl::AbortTransfer {
                transfer: c.transfer,
                session: c.session,
            }))
        );
    }

    #[test]
    fn cutting_timeout_aborts_from_pre_freeze_deterministically() {
        // The deterministic twin of the (Cutting, Timeout) arm — the proptests only hit it by a
        // random draw (MEASURED 2026-09-12: one coverage run missed the line), so coverage must
        // never depend on it. A Timeout in Cutting aborts BEFORE the freeze (no thaw compensator)
        // and rejects the transfer as a cut timeout.
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[SagaEvent::Prepared(PrepareResult::Ready)],
        );
        assert_eq!(state, SagaState::Cutting);
        let (next, actions) = step(&c, state, SagaEvent::Timeout);
        assert_eq!(
            next,
            SagaState::Aborting {
                reason: AbortReason::CutTimeout,
                awaiting_thaw: false,
                awaiting_abort_ack: true,
            }
        );
        assert!(actions.contains(&SagaAction::NotifyRejected(AbortReason::CutTimeout)));
        assert!(
            actions.contains(&SagaAction::Send(TransferControl::AbortTransfer {
                transfer: c.transfer,
                session: c.session,
            }))
        );
    }

    #[test]
    fn cut_confirmed_issues_freeze_and_flush() {
        // 1d.1: entering Freezing issues BOTH FreezeSource (to the gateway) and FlushSource (to
        // the source), and the state carries the two ungated sub-flags.
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[SagaEvent::Prepared(PrepareResult::Ready)],
        );
        let (next, acts) = step(&c, state, SagaEvent::CutConfirmed { marker_seq: 5 });
        assert_eq!(
            next,
            SagaState::Freezing {
                marker_seq: 5,
                frozen_drained: None,
                flushed: false,
            }
        );
        assert!(
            acts.contains(&SagaAction::Send(TransferControl::FreezeSource {
                transfer: c.transfer,
                session: c.session,
                marker_seq: 5,
                dest: c.dest,
            }))
        );
        assert!(acts.contains(&SagaAction::FlushSource));
    }

    #[test]
    fn pose_before_promote_gate_requires_both_freeze_and_flush() {
        // The CAS fires ONLY once BOTH the gateway freeze and the source flush land — in either
        // order — so a poseless crossing is unrepresentable. Both stay-arms and both advance-paths
        // are exercised here (deterministically, not by proptest draw).
        let c = ctx(false);
        let (in_freezing, _) = drive(
            &c,
            start(&c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 5 },
            ],
        );

        // ORDER A — freeze first stays; the flush completes the commit.
        let (after_frozen, acts) =
            step(&c, in_freezing, SagaEvent::SourceFrozen { drained_seq: 5 });
        assert_eq!(
            after_frozen,
            SagaState::Freezing {
                marker_seq: 5,
                frozen_drained: Some(5),
                flushed: false,
            }
        );
        assert!(acts.is_empty(), "freeze alone issues no commit");
        let (committed_a, acts) = step(
            &c,
            after_frozen,
            SagaEvent::SourceFlushed { drained_seq: 5 },
        );
        assert_eq!(
            committed_a,
            SagaState::CommittingCas {
                marker_seq: 5,
                drained_seq: 5,
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::IssueCommitCas {
                expected: c.expected_fence
            }]
        );

        // ORDER B — flush first stays; the freeze completes, and CommittingCas holds both: the GATEWAY watermark (7) and the
        // record's own number (99). ★ RESTATED (F8-16a, rule 18): before, the record's number was thrown away.
        let (after_flush, acts) = step(
            &c,
            in_freezing,
            SagaEvent::SourceFlushed { drained_seq: 99 },
        );
        assert_eq!(
            after_flush,
            SagaState::Freezing {
                marker_seq: 99,
                frozen_drained: None,
                flushed: true,
            }
        );
        assert!(acts.is_empty(), "flush alone issues no commit");
        let (committed_b, acts) = step(&c, after_flush, SagaEvent::SourceFrozen { drained_seq: 7 });
        assert_eq!(
            committed_b,
            SagaState::CommittingCas {
                marker_seq: 99,
                drained_seq: 7,
            },
            "each of the two numbers in its place"
        );
        assert_eq!(
            acts,
            vec![SagaAction::IssueCommitCas {
                expected: c.expected_fence
            }]
        );
    }

    /// ★ G-LOOKS, AT THE SAGA: THE CUT GOES BACK TO THE RECORD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
    /// 18; written before its run). The gateway cuts the stick at the newest input that it gave the source, and the record
    /// can hold fewer: the last ones were on their way when it left. Required: where it does, the word of the win tells the
    /// gateway the record's own number, once, before the commit; in both orders of the two answers. Where the record holds
    /// all, or more (a cut that an older build stated), the commit goes alone, and so does a commit that is said again.
    ///
    /// PREDICTED on the text before: FAILS where the record holds fewer (the commit goes alone, and nobody ever acts on the
    /// inputs between the two numbers for the player).
    ///
    /// **Example.** A player flies out of System 7 and turns the mouse all the while. System 7's record leaves with the input
    /// 148, and the gateway gave System 7 the 149 in that tick. The galaxy's computer takes the player up at 148, so the 149
    /// comes to it too, and the look of that tick turns the player there.
    #[test]
    fn g_looks_the_cut_goes_back_to_the_input_that_the_record_holds() {
        let c = ctx(false);
        let win = SagaEvent::CasWon {
            new_fence: Fence(6),
        };
        let says = |cut: u64, held: u64, record_first: bool| {
            let mut answers = [
                SagaEvent::SourceFrozen { drained_seq: cut },
                SagaEvent::SourceFlushed { drained_seq: held },
            ];
            answers[..].rotate_left(usize::from(record_first));
            let begins = [
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed {
                    marker_seq: u64::MAX,
                },
            ];
            let (state, _) = drive(&c, start(&c).0, &begins);
            let (state, asks) = drive(&c, state, &answers);
            assert_eq!(asks, [commit_action(&c)]);
            let (state, won) = step(&c, state, win);
            (won, step(&c, state, SagaEvent::Timeout).1)
        };
        let goes_back = |held| {
            SagaAction::Send(TransferControl::FreezeSource {
                transfer: c.transfer,
                session: c.session,
                marker_seq: held,
                dest: c.dest,
            })
        };
        let commits = [
            SagaAction::Send(TransferControl::CommitAuthority {
                transfer: c.transfer,
                session: c.session,
                new_fence: Fence(6),
                subject: c.subject,
            }),
            SagaAction::EmitCrossing { fence: Fence(6) },
        ];
        for (cut, held) in [(149, 148), (149, 0), (148, 148), (148, 150)] {
            let mut wants = vec![SagaAction::PersistCheckpoint];
            wants.extend((held < cut).then(|| goes_back(held)));
            wants.extend(commits);
            for record_first in [false, true] {
                assert_eq!(
                    says(cut, held, record_first),
                    (wants.clone(), commits.to_vec()),
                    "the cut at {cut}, the record at {held}, it came first: {record_first}"
                );
            }
        }
    }

    #[test]
    fn cas_loser_unwinds_with_thaw() {
        let c = ctx(false);
        let (state, _) = drive(
            &c,
            start(&c).0,
            &[
                SagaEvent::Prepared(PrepareResult::Ready),
                SagaEvent::CutConfirmed { marker_seq: 9 },
                SagaEvent::SourceFrozen { drained_seq: 9 },
                SagaEvent::SourceFlushed { drained_seq: 9 }, // gate: both, to reach CommittingCas
            ],
        );
        let (state, actions) = step(&c, state, SagaEvent::CasLost { current: Fence(99) });
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, SagaAction::Send(TransferControl::ThawSource { .. }))),
            "the frozen source must thaw when the CAS loses"
        );
        let (state, _) = drive(
            &c,
            state,
            &[SagaEvent::SourceThawed, SagaEvent::DestAborted],
        );
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::CasLost
            }
        );
    }

    #[test]
    fn cas_timeout_reissues_never_aborts() {
        // A CAS may have durably WON while its reply was lost: timing out into an
        // abort would risk double-authority. The only legal move is re-issue.
        let c = ctx(false);
        let state = SagaState::CommittingCas {
            marker_seq: 1,
            drained_seq: 1,
        };
        let (next, actions) = step(&c, state, SagaEvent::Timeout);
        assert_eq!(next, state);
        assert_eq!(
            actions,
            vec![SagaAction::IssueCommitCas {
                expected: c.expected_fence
            }]
        );
    }

    #[test]
    fn post_commit_timeouts_retry_forward_only() {
        let c = ctx(false);
        let state = SagaState::Swapping {
            new_fence: Fence(7),
        };
        let (next, actions) = step(&c, state, SagaEvent::Timeout);
        assert_eq!(next, state);
        assert_eq!(
            actions,
            vec![
                SagaAction::Send(TransferControl::CommitAuthority {
                    transfer: c.transfer,
                    session: c.session,
                    new_fence: Fence(7),
                    subject: c.subject,
                }),
                // 1d.1: the crossing is re-emitted alongside the route-swap retry (at-least-once).
                SagaAction::EmitCrossing { fence: Fence(7) },
            ]
        );
        let state = SagaState::Releasing {
            new_fence: Fence(7),
        };
        let (next, actions) = step(&c, state, SagaEvent::Timeout);
        assert_eq!(next, state);
        // ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (c); NOT PREDICTED BY NAME, in the class of
        // tests that item 6 named): the release again, with the player's head first.
        assert_eq!(
            actions,
            vec![
                SagaAction::HeadToGateway,
                SagaAction::Send(TransferControl::ReleaseSubscribe {
                    transfer: c.transfer,
                    session: c.session,
                    src: c.source,
                }),
            ]
        );
    }

    #[test]
    fn duplicates_and_stale_events_are_noops() {
        let c = ctx(false);
        // A duplicate Prepared in Cutting state: no-op.
        let state = SagaState::Cutting;
        let (next, actions) = step(&c, state, SagaEvent::Prepared(PrepareResult::Ready));
        assert_eq!(next, state);
        assert!(actions.is_empty());
        // Terminal states absorb everything.
        for terminal in [
            SagaState::Done {
                new_fence: Fence(1),
            },
            SagaState::Aborted {
                reason: AbortReason::CasLost,
            },
        ] {
            let (next, actions) = step(&c, terminal, SagaEvent::Timeout);
            assert_eq!(next, terminal);
            assert!(actions.is_empty());
        }
    }

    #[test]
    fn ordered_demote_before_promote_gates_release_on_both_acks() {
        // 1d.5b.1: the binding ordered demote-before-promote tail. RouteSwapped pushes the Demote;
        // DemoteAcked (proof-of-freeze) ALONE advances to Promoting + pushes the Promote; the source
        // sub releases ONLY after BOTH PromoteAcked AND DestDelivered (here PromoteAcked first).
        let c = ctx(false);
        let (state, acts) = step(
            &c,
            SagaState::Swapping {
                new_fence: Fence(6),
            },
            SagaEvent::RouteSwapped,
        );
        assert_eq!(
            state,
            SagaState::Demoting {
                new_fence: Fence(6),
                dest_delivered: false,
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::Demote {
                new_owner_fence: Fence(6)
            }],
            "entering Demoting pushes the ordered Demote to the source"
        );

        let (state, acts) = step(&c, state, SagaEvent::DemoteAcked);
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: None,
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::Promote {
                new_fence: Fence(6)
            }],
            "the demote-ack ALONE advances to Promoting + pushes the Promote (demote-before-promote)"
        );

        // PromoteAcked alone does NOT release — the delivery half is still pending.
        let (state, acts) = step(&c, state, SagaEvent::PromoteAcked);
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: true,
                dest_delivered: false,
                rehome_target: None,
            }
        );
        assert!(acts.is_empty(), "promote-ack alone holds the source sub");

        // DestDelivered completes the gate → ReleaseSubscribe. ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98
        // item 4 (c)): the release goes with the player's head first.
        let (state, acts) = step(&c, state, SagaEvent::DestDelivered);
        assert_eq!(
            state,
            SagaState::Releasing {
                new_fence: Fence(6)
            }
        );
        assert_eq!(
            acts,
            vec![
                SagaAction::HeadToGateway,
                SagaAction::Send(TransferControl::ReleaseSubscribe {
                    transfer: c.transfer,
                    session: c.session,
                    src: c.source,
                })
            ]
        );
    }

    #[test]
    fn promoting_gate_completes_in_either_arrival_order() {
        // The reverse order (DestDelivered before PromoteAcked) — covers the OTHER promoting_advance
        // arm, so the two-condition gate is exercised both ways (mirrors the freeze/flush gate).
        let c = ctx(false);
        let promoting = SagaState::Promoting {
            new_fence: Fence(6),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        };
        let (state, acts) = step(&c, promoting, SagaEvent::DestDelivered);
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            }
        );
        assert!(acts.is_empty(), "delivery alone holds the source sub");
        let (state, acts) = step(&c, state, SagaEvent::PromoteAcked);
        assert_eq!(
            state,
            SagaState::Releasing {
                new_fence: Fence(6)
            }
        );
        // ★ CORRECTED by F6-5 (§3.98 item 4 (c)): the head, then the release.
        assert_eq!(
            acts.len(),
            2,
            "the second condition fires the head and ReleaseSubscribe"
        );
    }

    #[test]
    fn an_early_delivery_in_demoting_is_latched_and_carried_into_promoting() {
        // DEFENSIVE coverage of the latch carry-forward. ⚠️ COUNTERFACTUAL IN PRODUCTION since
        // 1d.5b.3b: the dest sub is announced only at PROMOTE (strict ordering), so the dest cannot
        // deliver while still in Demoting — this injects `DestDelivered` directly to keep the
        // (Demoting, DestDelivered) latch arm covered. The latch + carry-forward stay correct so the
        // gate is robust if a future reorder ever surfaces an early delivery. Demoting latches it,
        // and DemoteAcked carries it forward so
        // a single later PromoteAcked completes the gate — no lost-delivery park.
        let c = ctx(false);
        let demoting = SagaState::Demoting {
            new_fence: Fence(6),
            dest_delivered: false,
        };
        let (state, acts) = step(&c, demoting, SagaEvent::DestDelivered);
        assert_eq!(
            state,
            SagaState::Demoting {
                new_fence: Fence(6),
                dest_delivered: true,
            },
            "early delivery is latched in Demoting"
        );
        assert!(acts.is_empty());
        let (state, acts) = step(&c, state, SagaEvent::DemoteAcked);
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            },
            "the latched delivery is carried into Promoting"
        );
        assert_eq!(
            acts,
            vec![SagaAction::Promote {
                new_fence: Fence(6)
            }]
        );
        // PromoteAcked ALONE now completes the gate (delivery already counted) → ReleaseSubscribe.
        let (state, _) = step(&c, state, SagaEvent::PromoteAcked);
        assert_eq!(
            state,
            SagaState::Releasing {
                new_fence: Fence(6)
            }
        );
    }

    #[test]
    fn a_confirmed_dead_source_in_demoting_self_promotes_the_committed_dest() {
        // D-37 CELL 1: a post-commit Demoting saga whose SOURCE is permanently killed never gets its
        // DemoteAcked (the corpse never replies). Injecting SourceUnreachable self-promotes the
        // already-committed live dest — the structural analogue of the DemoteAcked exit — carrying the
        // latched `dest_delivered` forward so the Promoting release gate never loses an early delivery.
        let c = ctx(false);
        let demoting = SagaState::Demoting {
            new_fence: Fence(6),
            dest_delivered: true,
        };
        let (state, acts) = step(&c, demoting, SagaEvent::SourceUnreachable);
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: false,
                dest_delivered: true,
                rehome_target: None,
            },
            "a confirmed-dead source self-promotes the committed dest, carrying dest_delivered forward"
        );
        assert_eq!(
            acts,
            vec![SagaAction::Promote {
                new_fence: Fence(6)
            }]
        );
    }

    #[test]
    fn start_rehome_arms_parked_in_rehoming() {
        // D-37 Slice 3: the STANDING re-home constructor arms in ReHoming{target, prev_fence} with NO
        // actions (the CONSERVATIVE split parks — no ReHomeCommit/adopt until Slice 4 reloads the pose from
        // the RealmId-keyed redb). prev_fence is carried as the future ReHomeCommit CAS expectation.
        assert_eq!(
            start_rehome(NodeId(9), Fence(5)),
            (
                SagaState::ReHoming {
                    target: NodeId(9),
                    prev_fence: Fence(5),
                },
                vec![],
            ),
        );
    }

    /// ★ G-MARK (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-11): a standing re-home whose thing is not lost ends with
    /// no word and no commit, and the event changes nothing in any other state. Example: the marked player's computer speaks
    /// again, and the mark goes; a hand-over in its promote that got this event by a fault would go on.
    #[test]
    fn g_mark_a_standing_re_home_whose_thing_is_not_lost_ends_with_no_word() {
        let c = ctx(false);
        let (mark, _) = start_rehome(NodeId(5), Fence(3));
        let went = SagaState::Aborted {
            reason: AbortReason::NotLost,
        };
        assert_eq!(
            step(&c, mark, SagaEvent::NotLost),
            (went, vec![SagaAction::Tombstone])
        );
        let others = every_state()
            .into_iter()
            .filter(|state| !matches!(state, SagaState::ReHoming { .. }));
        for state in others {
            assert_eq!(
                step(&c, state, SagaEvent::NotLost),
                (state, vec![]),
                "{state:?}"
            );
        }
    }

    #[test]
    fn rehome_to_a_live_target_commits_adopts_then_aborts_on_cas_loss() {
        // D-37 CELL 2: a Promoting saga whose committed dest was permanently KILLED re-homes onto a LIVE
        // target. ReHomeTo{target} → ReHoming + ReHomeCommit (the CAS at prev_fence, the fence-monotone
        // bump); CasWon → Promoting at the target + the DEDICATED ReHome adopt; CasLost (rule 3) → a clean
        // Aborted no-op (the entity is alive at the CAS winner — no compensation).
        let c = ctx(false);
        let promoting = SagaState::Promoting {
            new_fence: Fence(6),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        };
        let (state, acts) = step(&c, promoting, SagaEvent::ReHomeTo { target: NodeId(9) });
        assert_eq!(
            state,
            SagaState::ReHoming {
                target: NodeId(9),
                prev_fence: Fence(6),
            }
        );
        assert_eq!(
            acts,
            vec![SagaAction::ReHomeCommit {
                expected: Fence(6),
                target: NodeId(9),
            }]
        );
        // CasWon: the directory now names the target at the bumped fence → adopt there, re-enter Promoting
        // carrying `rehome_target: Some(target)` (D-37 2d) so a later Timeout re-drives the adopt here.
        let (state, acts) = step(
            &c,
            state,
            SagaEvent::CasWon {
                new_fence: Fence(7),
            },
        );
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(7),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: Some(NodeId(9)),
            }
        );
        // ★ CORRECTED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4; predicted before the run): the adopt also
        // orders the hand-over's first destination (`ctx.dest`, NodeId(20)) to demote at the re-home's fence, because it
        // is not the target.
        assert_eq!(
            acts,
            vec![
                SagaAction::ReHomeAdopt {
                    new_fence: Fence(7),
                    target: NodeId(9),
                },
                SagaAction::DemoteFormer {
                    node: NodeId(20),
                    new_owner_fence: Fence(7),
                },
            ]
        );
        // CasLost from ReHoming → a clean terminal no-op (rule 3; the entity is alive at the CAS winner).
        let (state, acts) = step(
            &c,
            SagaState::ReHoming {
                target: NodeId(9),
                prev_fence: Fence(6),
            },
            SagaEvent::CasLost { current: Fence(8) },
        );
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::CasLost,
            }
        );
        assert_eq!(acts, vec![SagaAction::Tombstone]);
    }

    #[test]
    fn ordered_tail_timeouts_re_emit_forward_only() {
        // A Demoting timeout re-emits the Demote; a Promoting timeout re-emits the crossing AND the
        // Promote (Stage B2) — idempotent re-drives, never aborts (post-commit is forward-only). ✅ Slice 2a: the
        // `saga_runtime::scan_deadlines` producer drives these in production (the FSM arms here are
        // the landing pads; the producer-driven path is covered in `saga_runtime`'s own tests).
        let c = ctx(false);
        let demoting = SagaState::Demoting {
            new_fence: Fence(6),
            dest_delivered: true,
        };
        let (state, acts) = step(&c, demoting, SagaEvent::Timeout);
        assert_eq!(
            state, demoting,
            "the latched delivery survives the re-drive"
        );
        assert_eq!(
            acts,
            vec![SagaAction::Demote {
                new_owner_fence: Fence(6)
            }]
        );
        let promoting = SagaState::Promoting {
            new_fence: Fence(6),
            promote_acked: true,
            dest_delivered: false,
            rehome_target: None,
        };
        let (state, acts) = step(&c, promoting, SagaEvent::Timeout);
        assert_eq!(state, promoting, "the acked flags survive the re-drive");
        // Stage B2: the Promoting re-drive re-emits the CROSSING beside the Promote — the promote alone
        // can never cure a lost/undrained crossing (the dest defers until the crossing step journals,
        // and that journal dedups the re-emit, so the pair stays idempotent).
        assert_eq!(
            acts,
            vec![
                SagaAction::EmitCrossing { fence: Fence(6) },
                SagaAction::Promote {
                    new_fence: Fence(6)
                },
            ]
        );
    }

    #[test]
    fn a_rehomed_promoting_timeout_redrives_the_adopt_to_the_live_target() {
        // D-37 Slice 2d: the SELF-SUFFICIENT re-home re-drive egress. A Promoting reached via a forward
        // re-home carries `rehome_target: Some(target)`, so a Timeout re-emits the dedicated `ReHomeAdopt`
        // to the LIVE target — NOT `A::Promote` to the confirmed-dead `ctx.dest` (which the re-home fired
        // BECAUSE of). This is what gives the re-home adopt an orchestrator re-drive instead of leaning on
        // transport at-least-once (DEFERRED D-6 precondition 1 / D-37). Covers the `Some` arm of the Timeout
        // branch (the `None` arm is covered above). The state survives the re-drive unchanged (idempotent).
        let c = ctx(false);
        let rehomed = SagaState::Promoting {
            new_fence: Fence(7),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: Some(NodeId(9)),
        };
        let (state, acts) = step(&c, rehomed, SagaEvent::Timeout);
        assert_eq!(state, rehomed, "the re-home target survives the re-drive");
        // ★ CORRECTED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4; predicted before the run): each re-drive also
        // orders the first destination to demote at the re-home's fence, because a lost order would leave its copy.
        assert_eq!(
            acts,
            vec![
                SagaAction::ReHomeAdopt {
                    new_fence: Fence(7),
                    target: NodeId(9),
                },
                SagaAction::DemoteFormer {
                    node: NodeId(20),
                    new_owner_fence: Fence(7),
                },
            ],
            "a re-homed Promoting Timeout re-drives the adopt to the live target, not Promote to the dead dest"
        );
    }

    /// ★ G-DEMOTE-FORMER, THE MACHINE'S PART (F6-1; ruling PH55; the step 1 plan's §3.86 item 4; written before its run):
    /// a re-home's adopt orders the hand-over's first destination to demote at the re-home's fence only where that shard
    /// is not the re-home's target. Where the re-home's target is the first destination (its shard came back in time),
    /// the commit and each re-drive give the adopt alone. Example: the galaxy's shard comes back before the budget ends,
    /// and the orchestrator re-homes the player to the galaxy itself; no order to demote goes there.
    #[test]
    fn g_demote_former_only_a_first_destination_that_is_not_the_target_demotes() {
        let c = ctx(false);
        assert_eq!(
            demote_first_destination(&c, Fence(7), NodeId(9)),
            Some(SagaAction::DemoteFormer {
                node: NodeId(20),
                new_owner_fence: Fence(7),
            }),
            "the first destination is not the target: it demotes at the re-home's fence"
        );
        assert_eq!(
            demote_first_destination(&c, Fence(7), NodeId(20)),
            None,
            "the first destination is the target: no order to demote"
        );
        let to_itself = SagaState::ReHoming {
            target: NodeId(20),
            prev_fence: Fence(6),
        };
        let (state, acts) = step(
            &c,
            to_itself,
            SagaEvent::CasWon {
                new_fence: Fence(7),
            },
        );
        let adopt = vec![SagaAction::ReHomeAdopt {
            new_fence: Fence(7),
            target: NodeId(20),
        }];
        assert_eq!(
            acts, adopt,
            "the commit to the first destination: the adopt alone"
        );
        assert_eq!(
            step(&c, state, SagaEvent::Timeout),
            (state, adopt),
            "a re-drive to the first destination: the adopt alone"
        );
    }

    /// One sample of each state of the walk, both sides of the commit and both ends (★ F6-2's gates read each one).
    fn every_state() -> Vec<SagaState> {
        vec![
            SagaState::AwaitProvision,
            SagaState::Preparing,
            SagaState::Cutting,
            SagaState::Freezing {
                marker_seq: 3,
                frozen_drained: Some(4),
                flushed: false,
            },
            SagaState::Aborting {
                reason: AbortReason::PrepareTimeout,
                awaiting_thaw: false,
                awaiting_abort_ack: true,
            },
            SagaState::CommittingCas {
                marker_seq: 3,
                drained_seq: 4,
            },
            SagaState::BatchCommitting { step_id: 1 },
            SagaState::BatchHandoff {
                phase: BatchHandoffPhase::AwaitAdopt,
                new_fence: Fence(6),
            },
            SagaState::Swapping {
                new_fence: Fence(6),
            },
            SagaState::Demoting {
                new_fence: Fence(6),
                dest_delivered: false,
            },
            SagaState::Promoting {
                new_fence: Fence(6),
                promote_acked: true,
                dest_delivered: false,
                rehome_target: None,
            },
            SagaState::Promoting {
                new_fence: Fence(7),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: Some(NodeId(9)),
            },
            SagaState::ReHoming {
                target: NodeId(9),
                prev_fence: Fence(6),
            },
            SagaState::Releasing {
                new_fence: Fence(6),
            },
            SagaState::Done {
                new_fence: Fence(6),
            },
            SagaState::Aborted {
                reason: AbortReason::CasLost,
            },
        ]
    }

    /// ★ G-SESSION-ENDED (F6-2; ruling PH56; the step 1 plan's §3.86 item 5): A HAND-OVER WHOSE SESSION ENDED ENDS AS A
    /// LOG-OUT ENDS. Before the commit it aborts at once: it clears its lock, its subject's record goes at the source's
    /// fence, and no compensator goes to a gateway that holds no session. After the commit it is done: the record goes at
    /// the commit's fence, and a re-homed one names its re-home's target too. Example: a player logs out while the galaxy's
    /// shard is down and its hand-over waits in the promote toward System 7; the hand-over is done, and its record goes.
    #[test]
    fn g_session_ended_each_state_ends_as_a_log_out_ends() {
        let c = ctx(false);
        let before = (
            SagaState::Aborted {
                reason: AbortReason::SessionEnded,
            },
            vec![
                SagaAction::ClearTransferLock,
                SagaAction::EndSession {
                    fence: Fence(5),
                    target: None,
                },
                SagaAction::Tombstone,
            ],
        );
        let after = |new_fence, target| {
            (
                SagaState::Done { new_fence },
                vec![
                    SagaAction::EndSession {
                        fence: new_fence,
                        target,
                    },
                    SagaAction::Tombstone,
                ],
            )
        };
        let states = every_state();
        let required = [
            Some(before.clone()),
            Some(before.clone()),
            Some(before.clone()),
            Some(before.clone()),
            Some(before),
            None,
            None,
            None,
            Some(after(Fence(6), None)),
            Some(after(Fence(6), None)),
            Some(after(Fence(6), None)),
            Some(after(Fence(7), Some(NodeId(9)))),
            None,
            Some(after(Fence(6), None)),
            None,
            None,
        ];
        assert_eq!(
            states.len(),
            required.len(),
            "one requirement for each state"
        );
        for (state, required) in states.into_iter().zip(required) {
            let required = required.unwrap_or((state, vec![]));
            assert_eq!(
                step(&c, state, SagaEvent::SessionEnded),
                required,
                "the session's end in {state:?}"
            );
        }
    }

    /// ★ G-OVERTAKEN-ARM (F7-1 part (d); the step 1 plan's §3.90 item 4; its prediction written before its run): THE
    /// OVERTAKEN END TAKES ONLY A `Promoting` WITH ITS PROMOTE ACKNOWLEDGED, with a re-home or none; every other state of
    /// [`every_state`] (a `Promoting` with no acknowledgement, `Demoting`, `Releasing`, `Done` and the others) absorbs
    /// it. PREDICTED: PASSES with the build. Example: a player's hand-over re-homed to System 7 at fence 3, its promote
    /// acknowledged, ends when a later crossing of the player committed; a hand-over whose promote was not acknowledged
    /// goes on. ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (b)): the end is a release (`Releasing`
    /// at its own fence, the head and then the release), no longer `Done` with no message.
    #[test]
    fn g_overtaken_arm_ends_only_a_promoting_whose_promote_was_acknowledged() {
        let c = ctx(false);
        let rehomed = SagaState::Promoting {
            new_fence: Fence(8),
            promote_acked: true,
            dest_delivered: false,
            rehome_target: Some(NodeId(9)),
        };
        let release_at = |new_fence| {
            (
                SagaState::Releasing { new_fence },
                vec![
                    SagaAction::HeadToGateway,
                    SagaAction::Send(TransferControl::ReleaseSubscribe {
                        transfer: c.transfer,
                        session: c.session,
                        src: c.source,
                    }),
                ],
            )
        };
        assert_eq!(
            step(&c, rehomed, SagaEvent::Overtaken),
            release_at(Fence(8)),
            "a re-homed hand-over, its promote acknowledged"
        );
        for state in every_state() {
            let acknowledged = matches!(
                state,
                SagaState::Promoting {
                    promote_acked: true,
                    ..
                }
            );
            let required = if acknowledged {
                release_at(Fence(6))
            } else {
                (state, vec![])
            };
            assert_eq!(
                step(&c, state, SagaEvent::Overtaken),
                required,
                "the overtaken end in {state:?}"
            );
        }
    }

    /// ★ G-OVERTAKEN-RELEASES (F6-5; ruling PH68; the step 1 plan's §3.98 item 6; its prediction written before its run):
    /// THE OVERTAKEN END IS A RELEASE. A player's hand-over in `Promoting` with its promote acknowledged moves to
    /// `Releasing` at its own fence, and its last action is the release of its source's picture; the gateway's
    /// `Released` then ends it `Done` with its tombstone. A hull's exterior walk ends `Done` with its tombstone, as
    /// before. Every other state of [`every_state`] absorbs the event. PREDICTED on `c19c2eac`: FAILS (`Done`, and no
    /// message); PASSES after the build. The action before the release (the head) is G-HEAD-WITH-RELEASE's.
    ///
    /// **Example.** A player walks from System 7 into the galaxy, the galaxy acknowledges, and the player turns back into
    /// System 7 before the galaxy's picture reaches the client. The later hand-over commits, and at the older one's next
    /// deadline the older one releases the picture of System 7 that it started from.
    #[test]
    fn g_overtaken_releases_the_overtaken_end_is_a_release() {
        let c = ctx(false);
        let release = SagaAction::Send(TransferControl::ReleaseSubscribe {
            transfer: c.transfer,
            session: c.session,
            src: c.source,
        });
        let releasing = SagaState::Releasing {
            new_fence: Fence(6),
        };
        let done = (
            SagaState::Done {
                new_fence: Fence(6),
            },
            vec![SagaAction::Tombstone],
        );
        for state in every_state() {
            let acknowledged = matches!(
                state,
                SagaState::Promoting {
                    promote_acked: true,
                    ..
                }
            );
            let required = if acknowledged {
                (releasing, 2, Some(release))
            } else {
                (state, 0, None)
            };
            let (next, acts) = step(&c, state, SagaEvent::Overtaken);
            assert_eq!(
                (next, acts.len(), acts.last().copied()),
                required,
                "the overtaken end in {state:?}"
            );
        }
        assert_eq!(
            step(&c, releasing, SagaEvent::Released),
            done,
            "the gateway's answer ends the release"
        );
        let exterior = SagaCtx {
            exterior: true,
            session: SessionId::NONE,
            ..ctx(false)
        };
        let acknowledged = SagaState::Promoting {
            new_fence: Fence(6),
            promote_acked: true,
            dest_delivered: false,
            rehome_target: None,
        };
        assert_eq!(
            step(&exterior, acknowledged, SagaEvent::Overtaken),
            done,
            "a hull's exterior walk ends as before"
        );
    }

    /// ★ G-HEAD-WITH-RELEASE (F6-5; ruling PH68; the step 1 plan's §3.98 item 6; its prediction written before its run):
    /// EACH RELEASE GOES WITH THE HEAD FIRST. The move to `Releasing` (the promote's acknowledgement after the delivery,
    /// and the delivery after the acknowledgement, with a re-home or none), the overtaken end and each deadline in
    /// `Releasing` give exactly the head and then the release. A hull's exterior walk never sends the head: it ends `Done`
    /// at the promote's acknowledgement and at the overtaken end. PREDICTED on `c19c2eac`: does not build (the action is
    /// new); PASSES after the build.
    ///
    /// **Example.** The orchestrator dies after a re-home, and the restored hand-over waits in `Releasing`: at each
    /// deadline it sends the player's head and then the release, so the gateway follows the re-home first.
    #[test]
    fn g_head_with_release_each_release_goes_with_the_head_first() {
        let c = ctx(false);
        let exterior = SagaCtx {
            exterior: true,
            session: SessionId::NONE,
            ..ctx(false)
        };
        let promoting = |promote_acked, dest_delivered, rehome_target| SagaState::Promoting {
            new_fence: Fence(6),
            promote_acked,
            dest_delivered,
            rehome_target,
        };
        let releasing = SagaState::Releasing {
            new_fence: Fence(6),
        };
        let with_head = (
            releasing,
            vec![
                SagaAction::HeadToGateway,
                SagaAction::Send(TransferControl::ReleaseSubscribe {
                    transfer: c.transfer,
                    session: c.session,
                    src: c.source,
                }),
            ],
        );
        let done = (
            SagaState::Done {
                new_fence: Fence(6),
            },
            vec![SagaAction::Tombstone],
        );
        let rows = [
            (
                &c,
                promoting(false, true, None),
                SagaEvent::PromoteAcked,
                &with_head,
            ),
            (
                &c,
                promoting(true, false, None),
                SagaEvent::DestDelivered,
                &with_head,
            ),
            (
                &c,
                promoting(false, true, Some(NodeId(9))),
                SagaEvent::PromoteAcked,
                &with_head,
            ),
            (
                &c,
                promoting(true, false, Some(NodeId(9))),
                SagaEvent::DestDelivered,
                &with_head,
            ),
            (
                &c,
                promoting(true, false, None),
                SagaEvent::Overtaken,
                &with_head,
            ),
            (
                &c,
                promoting(true, false, Some(NodeId(9))),
                SagaEvent::Overtaken,
                &with_head,
            ),
            (&c, releasing, SagaEvent::Timeout, &with_head),
            (
                &exterior,
                promoting(false, true, None),
                SagaEvent::PromoteAcked,
                &done,
            ),
            (
                &exterior,
                promoting(true, false, None),
                SagaEvent::Overtaken,
                &done,
            ),
        ];
        for (at, state, event, required) in rows {
            assert_eq!(&step(at, state, event), required, "{event:?} in {state:?}");
        }
    }

    /// ★ G-SESSION-ENDED (F6-2): A HAND-OVER THAT NAMES NO SESSION NEVER ENDS BY THE SESSION'S END, in any state, whatever
    /// delivers it. Example: a hull's exterior walk toward the galaxy waits in the promote; a stray `SessionEnded` changes
    /// nothing, and the hull's record stays.
    #[test]
    fn g_session_ended_no_session_changes_nothing() {
        let c = SagaCtx {
            session: SessionId::NONE,
            ..ctx(false)
        };
        for state in every_state() {
            assert_eq!(
                step(&c, state, SagaEvent::SessionEnded),
                (state, vec![]),
                "no session in {state:?}"
            );
        }
    }

    /// ★ G-SESSION-ENDED (F6-2): `ends_with_session` NAMES EXACTLY THE STATES THAT THE SESSION'S END CHANGES, so the
    /// orchestrator reads a session's head only where its answer can end the hand-over. Example: a hand-over in its CAS
    /// (the directory may have committed it already) is not asked; its own commit decides.
    #[test]
    fn g_session_ended_the_asked_states_are_the_changed_states() {
        let c = ctx(false);
        for state in every_state() {
            let changed = step(&c, state, SagaEvent::SessionEnded).0 != state;
            assert_eq!(ends_with_session(&state), changed, "{state:?}");
        }
    }

    // ---- proptests over the whole machine -------------------------------------------

    fn arb_event() -> impl Strategy<Value = SagaEvent> {
        prop_oneof![
            Just(SagaEvent::ProvisionReady),
            Just(SagaEvent::ProvisionFailed),
            Just(SagaEvent::Prepared(PrepareResult::Ready)),
            Just(SagaEvent::Prepared(PrepareResult::Rejected(
                PrepareReject::VersionFloor
            ))),
            (0u64..100).prop_map(|s| SagaEvent::CutConfirmed { marker_seq: s }),
            (0u64..100).prop_map(|s| SagaEvent::SourceFrozen { drained_seq: s }),
            (0u64..100).prop_map(|s| SagaEvent::SourceFlushed { drained_seq: s }),
            (0u64..10).prop_map(|f| SagaEvent::CasWon {
                new_fence: Fence(f)
            }),
            (0u64..10).prop_map(|f| SagaEvent::CasLost { current: Fence(f) }),
            Just(SagaEvent::RouteSwapped),
            Just(SagaEvent::DemoteAcked),
            Just(SagaEvent::PromoteAcked),
            Just(SagaEvent::DestDelivered),
            Just(SagaEvent::Released),
            Just(SagaEvent::SourceThawed),
            Just(SagaEvent::DestAborted),
            Just(SagaEvent::Timeout),
            Just(SagaEvent::Cancel),
            // ★ F6-2: the session's end at any state (a NONE session ignores it).
            Just(SagaEvent::SessionEnded),
            // ★ F7-1 part (d): the overtaken end at any state (only an acknowledged `Promoting` takes it).
            Just(SagaEvent::Overtaken),
            // ★ F8-10: the destination's refusal and the source's keep at any state (only `AwaitAdopt` and
            // `KeepAtSource` take them).
            Just(SagaEvent::DestRefused),
            Just(SagaEvent::SourceKept),
            // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A): the re-home of a run of "no copy" answers.
            Just(SagaEvent::ReHomeAfterDemote { target: NodeId(9) }),
            // ★ F8-16c (§3.125, rule B-9): a silent source, in every state.
            Just(SagaEvent::SourceSilent),
            // ★ F8-16c (§3.125, rule B-11): a thing that is not lost, in every state.
            Just(SagaEvent::NotLost),
        ]
    }

    proptest! {
        /// Totality: no event sequence panics, and every state the machine visits
        /// keeps the compensation invariant — if FreezeSource was ever sent, then by
        /// the time the machine is terminal, ThawSource or CommitAuthority was sent.
        /// ★ F6-2 (ruling PH56): or EndSession — the session ended, so no gateway can carry
        /// a thaw (it drops each command of a session it does not hold), and the head with
        /// no record removes the frozen copy at the source instead of thawing it.
        #[test]
        fn no_sequence_panics_and_frozen_sources_are_never_stranded(
            provision in proptest::bool::ANY,
            class in prop_oneof![
                Just(DurabilityClass::Durable),
                Just(DurabilityClass::Transient),
            ],
            events in proptest::collection::vec(arb_event(), 0..64),
        ) {
            // Both classes (D-7): the Durable walk AND the Transient short path are total + keep the
            // compensation invariant (a Transient never freezes, so the invariant holds vacuously).
            let c = ctx_class(provision, class);
            let (mut state, mut actions) = start(&c);
            for e in events {
                let (next, acts) = step(&c, state, e);
                state = next;
                actions.extend(acts);
            }
            let froze = actions.iter().any(|a| matches!(
                a, SagaAction::Send(TransferControl::FreezeSource { .. })));
            let resolved = actions.iter().any(|a| matches!(
                a,
                SagaAction::Send(TransferControl::ThawSource { .. })
                    | SagaAction::Send(TransferControl::CommitAuthority { .. })
                    | SagaAction::EndSession { .. }
            ));
            if froze && matches!(state, SagaState::Aborted { .. } | SagaState::Done { .. }) {
                prop_assert!(resolved, "frozen source neither thawed, committed nor ended");
            }
        }

        /// Terminality: feeding the machine its own expected progression events
        /// (whatever state it is in) always reaches Done or Aborted in bounded steps.
        #[test]
        fn driving_with_matching_events_terminates(
            provision in proptest::bool::ANY,
            // D-37: when set, re-home ONCE from the first Promoting (ReHomeTo → ReHoming → CasWon →
            // Promoting), proving the forward-re-home path ALSO reaches a terminal in bounded steps.
            rehome in proptest::bool::ANY,
            // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A): when set, that re-home is a run's
            // (ReHomeAfterDemote → ReHomingAfterDemote → CasWon → ReHomeDemoting → DemoteAcked → Promoting).
            after_demote in proptest::bool::ANY,
            class in prop_oneof![
                Just(DurabilityClass::Durable),
                Just(DurabilityClass::Transient),
            ],
        ) {
            let c = ctx_class(provision, class);
            let (mut state, _) = start(&c);
            let mut rehomed = false;
            for _ in 0..16 {
                let event = match state {
                    SagaState::AwaitProvision => SagaEvent::ProvisionReady,
                    SagaState::Preparing => SagaEvent::Prepared(PrepareResult::Ready),
                    SagaState::Cutting => SagaEvent::CutConfirmed { marker_seq: 1 },
                    // The transient short path: CasWon ends BatchCommitting at the post-commit tail
                    // (D-7d), then the adopt-before-drop choreography acks walk it to Done.
                    SagaState::BatchCommitting { .. } => SagaEvent::CasWon { new_fence: Fence(9) },
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::AwaitAdopt,
                        ..
                    } => SagaEvent::BatchAdopted,
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::AwaitRelease,
                        ..
                    } => SagaEvent::SourceDropApplied,
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::AwaitPromote,
                        ..
                    } => SagaEvent::DestDropApplied,
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::AwaitComplete,
                        ..
                    } => SagaEvent::SourceRetired,
                    // ★ D2b: the promote alone goes on at the destination's proof (★ F8-16c: to `AwaitComplete`).
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::PromoteAlone,
                        ..
                    } => SagaEvent::DestDropApplied,
                    // ★ F8-10: the keep ends at the source's acknowledgement.
                    SagaState::BatchHandoff {
                        phase: BatchHandoffPhase::KeepAtSource,
                        ..
                    } => SagaEvent::SourceKept,
                    // The pose-before-promote gate needs BOTH conditions: feed the flush first
                    // (stays Freezing), then the freeze advances to the commit.
                    SagaState::Freezing { flushed: false, .. } => {
                        SagaEvent::SourceFlushed { drained_seq: 1 }
                    }
                    SagaState::Freezing { .. } => SagaEvent::SourceFrozen { drained_seq: 1 },
                    SagaState::CommittingCas { .. } => SagaEvent::CasWon { new_fence: Fence(9) },
                    SagaState::Swapping { .. } => SagaEvent::RouteSwapped,
                    // The ordered tail: DemoteAcked leaves Demoting → Promoting; then the two-flag
                    // gate (PromoteAcked then DestDelivered) reaches Releasing (mirrors Freezing).
                    SagaState::Demoting { .. } => SagaEvent::DemoteAcked,
                    // D-37: re-home ONCE from the first Promoting (the committed dest "died") — proving
                    // the re-home path terminates too. The CasWon below walks ReHoming back to Promoting.
                    SagaState::Promoting {
                        promote_acked: false,
                        ..
                    } if rehome && !rehomed => {
                        rehomed = true;
                        if after_demote {
                            SagaEvent::ReHomeAfterDemote { target: NodeId(9) }
                        } else {
                            SagaEvent::ReHomeTo { target: NodeId(9) }
                        }
                    }
                    SagaState::ReHoming { .. } | SagaState::ReHomingAfterDemote { .. } => {
                        SagaEvent::CasWon { new_fence: Fence(9) }
                    }
                    SagaState::ReHomeDemoting { .. } => SagaEvent::DemoteAcked,
                    SagaState::Promoting {
                        promote_acked: false,
                        ..
                    } => SagaEvent::PromoteAcked,
                    SagaState::Promoting { .. } => SagaEvent::DestDelivered,
                    SagaState::Releasing { .. } => SagaEvent::Released,
                    SagaState::Aborting { awaiting_thaw: true, .. } => SagaEvent::SourceThawed,
                    SagaState::Aborting { .. } => SagaEvent::DestAborted,
                    SagaState::Done { .. } | SagaState::Aborted { .. } => break,
                };
                let (next, _) = step(&c, state, event);
                state = next;
            }
            prop_assert!(
                matches!(state, SagaState::Done { .. } | SagaState::Aborted { .. }),
                "did not terminate: {state:?}"
            );
        }

        /// The CAS commit point is a one-way door: after CasWon, no sequence of
        /// events ever produces a ThawSource or AbortTransfer.
        #[test]
        fn post_commit_is_forward_only(
            events in proptest::collection::vec(arb_event(), 0..64),
        ) {
            let c = ctx(false);
            let mut state = SagaState::Swapping { new_fence: Fence(6) };
            let mut actions = Vec::new();
            for e in events {
                let (next, acts) = step(&c, state, e);
                state = next;
                actions.extend(acts);
            }
            let unwound = actions.iter().any(|a| matches!(
                a,
                SagaAction::Send(TransferControl::ThawSource { .. })
                    | SagaAction::Send(TransferControl::AbortTransfer { .. })
            ));
            prop_assert!(!unwound, "post-commit compensation is forbidden");
        }
    }
}

#[cfg(test)]
mod exterior_walk_tests {
    use super::*;
    use vd_core::pose::RealmId;

    fn exterior_ctx() -> SagaCtx {
        SagaCtx {
            transfer: TransferId(9),
            session: SessionId::NONE,
            subject: DirectoryKey::Ship(vd_core::EntityId::pack(
                vd_core::entity_kind::EntityKind::Ship,
                1,
                1,
                0,
            )),
            expected_fence: Fence(1),
            source: NodeId(2),
            dest: NodeId(3),
            class: DurabilityClass::Durable,
            exterior: true,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::Galaxy(1),
            to_parent: None,
        }
    }

    #[test]
    fn the_exterior_walk_opens_at_the_flush_and_never_speaks_to_a_gateway() {
        let ctx = exterior_ctx();
        let (state, actions) = start(&ctx);
        assert_eq!(
            state,
            SagaState::Freezing {
                marker_seq: 0,
                frozen_drained: Some(0),
                flushed: false
            }
        );
        assert_eq!(actions, vec![SagaAction::FlushSource]);
        // The flushed pose alone reaches the CAS: the gateway half was satisfied at the start.
        let (state, actions) = step(&ctx, state, SagaEvent::SourceFlushed { drained_seq: 0 });
        assert_eq!(
            state,
            SagaState::CommittingCas {
                marker_seq: 0,
                drained_seq: 0
            }
        );
        assert_eq!(
            actions,
            vec![SagaAction::IssueCommitCas { expected: Fence(1) }]
        );
        // The CAS win skips the route swap: the envelope and the demote go out together.
        let (state, actions) = step(
            &ctx,
            state,
            SagaEvent::CasWon {
                new_fence: Fence(2),
            },
        );
        assert_eq!(
            state,
            SagaState::Demoting {
                new_fence: Fence(2),
                dest_delivered: true
            }
        );
        assert_eq!(
            actions,
            vec![
                SagaAction::PersistCheckpoint,
                SagaAction::EmitCrossing { fence: Fence(2) },
                SagaAction::Demote {
                    new_owner_fence: Fence(2)
                },
            ]
        );
        let (state, actions) = step(&ctx, state, SagaEvent::DemoteAcked);
        assert_eq!(
            actions,
            vec![SagaAction::Promote {
                new_fence: Fence(2)
            }]
        );
        // The promote ack ends it: nothing to release at a gateway.
        let (state, actions) = step(&ctx, state, SagaEvent::PromoteAcked);
        assert_eq!(
            state,
            SagaState::Done {
                new_fence: Fence(2)
            }
        );
        assert_eq!(actions, vec![SagaAction::Tombstone]);
    }

    #[test]
    fn the_exterior_walk_aborts_terminally_with_no_thaw_to_await() {
        let ctx = exterior_ctx();
        let (state, _) = start(&ctx);
        let (state, actions) = step(&ctx, state, SagaEvent::Timeout);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::FreezeTimeout
            }
        );
        assert_eq!(
            actions,
            vec![
                SagaAction::NotifyRejected(AbortReason::FreezeTimeout),
                SagaAction::ClearTransferLock,
                SagaAction::Tombstone,
            ]
        );
        // The pre-freeze arm is the same terminal shape.
        let (state, actions) = abort_from_pre_freeze(&ctx, AbortReason::Cancelled);
        assert_eq!(
            state,
            SagaState::Aborted {
                reason: AbortReason::Cancelled
            }
        );
        assert_eq!(actions.len(), 3);
    }

    /// ★ F1 (the step 1 plan's §3.37 gate 2, written before the run): A HULL'S RE-HOME ENDS AT THE TARGET'S ACK. The
    /// re-home's commit enters `Promoting` with `dest_delivered: true`, because an exterior walk has no observer to deliver
    /// to (as at its first commit), and the target's ack ends the walk. An occupant's re-home commit is unchanged: it still
    /// waits for its delivery to observers.
    ///
    /// **Example.** The galaxy's shard dies after a hull's commit; the orchestrator re-homes the hull to System 7, and
    /// System 7's ack ends the walk at once.
    #[test]
    fn g_hull_rehome_saga_a_hulls_re_home_ends_at_the_targets_ack() {
        let ctx = exterior_ctx();
        let promoting = SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: true,
            rehome_target: None,
        };
        let rehome = step(&ctx, promoting, SagaEvent::ReHomeTo { target: NodeId(2) });
        assert_eq!(
            rehome,
            (
                SagaState::ReHoming {
                    target: NodeId(2),
                    prev_fence: Fence(2)
                },
                vec![SagaAction::ReHomeCommit {
                    expected: Fence(2),
                    target: NodeId(2)
                }]
            )
        );
        let committed = step(
            &ctx,
            rehome.0,
            SagaEvent::CasWon {
                new_fence: Fence(3),
            },
        );
        assert_eq!(
            committed,
            (
                SagaState::Promoting {
                    new_fence: Fence(3),
                    promote_acked: false,
                    dest_delivered: true,
                    rehome_target: Some(NodeId(2)),
                },
                vec![
                    SagaAction::ReHomeAdopt {
                        new_fence: Fence(3),
                        target: NodeId(2)
                    },
                    // ★ CORRECTED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4; found by reading after the
                    // design's correction, predicted before the run): the galaxy (`ctx.dest`, NodeId(3)) is not the
                    // target, so it is ordered to demote at the re-home's fence and releases a copy of the hull.
                    SagaAction::DemoteFormer {
                        node: NodeId(3),
                        new_owner_fence: Fence(3)
                    },
                ]
            ),
            "the hull's re-home has no observer to wait on"
        );
        assert_eq!(
            step(&ctx, committed.0, SagaEvent::PromoteAcked),
            (
                SagaState::Done {
                    new_fence: Fence(3)
                },
                vec![SagaAction::Tombstone]
            ),
            "the target's ack ends the walk"
        );
        let occupant = SagaCtx {
            exterior: false,
            ..exterior_ctx()
        };
        let (state, _) = step(
            &occupant,
            SagaState::ReHoming {
                target: NodeId(2),
                prev_fence: Fence(2),
            },
            SagaEvent::CasWon {
                new_fence: Fence(3),
            },
        );
        assert_eq!(
            state,
            SagaState::Promoting {
                new_fence: Fence(3),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: Some(NodeId(2)),
            },
            "an occupant's re-home still waits for its delivery to observers"
        );
    }

    #[test]
    fn an_occupant_walk_is_untouched_by_the_exterior_flag() {
        let ctx = SagaCtx {
            exterior: false,
            ..exterior_ctx()
        };
        let (state, actions) = start(&ctx);
        assert_eq!(state, SagaState::Preparing);
        assert_eq!(
            actions.len(),
            1,
            "the durable walk still prepares at the gateway"
        );
    }
}

/// ★ F8-11 PART A (ruling PH80; the step 1 plan's §3.110 item 4 (3); D-PHYS-1 (nnnnnn)): G-REHOME-FENCED-FSM, the state
/// machine's arms of the re-home of a run of "no copy" answers (§3.110 part A (a) to (c)), for a player's walk and a
/// hull's exterior walk, and the death re-home (`ReHomeTo`) as before. Each prediction was written before its run. On
/// the scaffold the gate does not build (the event and the states are new).
#[cfg(test)]
mod rehome_fenced_tests {
    use super::*;

    /// The hand-over's source (System 7's shard), the target of each re-home here.
    const SOURCE: NodeId = NodeId(10);

    /// The hand-over's first destination (the galaxy's shard).
    const FIRST: NodeId = NodeId(20);

    /// A player's walk out of System 7 into the galaxy: its session, from SOURCE to FIRST.
    fn player() -> SagaCtx {
        SagaCtx {
            transfer: TransferId(1),
            session: SessionId(2),
            subject: DirectoryKey::Entity(vd_core::EntityId(7)),
            expected_fence: Fence(1),
            source: SOURCE,
            dest: FIRST,
            class: DurabilityClass::Durable,
            needs_provision: false,
            from_realm: RealmId::System(7),
            to_realm: RealmId::Galaxy(1),
            to_parent: None,
            exterior: false,
        }
    }

    /// A hull's exterior walk on the same way: no session.
    fn hull() -> SagaCtx {
        SagaCtx {
            session: SessionId::NONE,
            subject: DirectoryKey::Ship(vd_core::EntityId(8)),
            exterior: true,
            ..player()
        }
    }

    /// The hand-over's promote at fence 2, with no re-home: the state in which a run of answers ripens.
    fn promoting() -> SagaState {
        SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        }
    }

    /// The re-home's wait for the first destination's answer, at fence 3, toward `target`.
    fn waits(target: NodeId) -> SagaState {
        SagaState::ReHomeDemoting {
            new_fence: Fence(3),
            target,
        }
    }

    /// The adopt of a committed re-home at fence 3 on `target` for `ctx`: `Promoting` with the live target, the adopt,
    /// and the order to the first destination where it is not the target.
    fn adopted(ctx: &SagaCtx, target: NodeId) -> (SagaState, Vec<SagaAction>) {
        let mut actions = vec![SagaAction::ReHomeAdopt {
            new_fence: Fence(3),
            target,
        }];
        if target != FIRST {
            actions.push(SagaAction::DemoteFormer {
                node: FIRST,
                new_owner_fence: Fence(3),
            });
        }
        (
            SagaState::Promoting {
                new_fence: Fence(3),
                promote_acked: false,
                dest_delivered: ctx.exterior,
                rehome_target: Some(target),
            },
            actions,
        )
    }

    /// The order to the first destination to demote at fence 3.
    fn order() -> SagaAction {
        SagaAction::DemoteFormer {
            node: FIRST,
            new_owner_fence: Fence(3),
        }
    }

    /// ★ G-REHOME-FENCED-FSM (a) and (c): the run's event in `Promoting` goes to the re-home's commit; a lost commit
    /// ends the hand-over as `ReHoming`'s does; the event changes nothing in any other state. PREDICTED before the run:
    /// as asserted, for a player and a hull.
    ///
    /// **Example.** The galaxy answered "no copy" four times: the orchestrator commits the player's re-home to System 7
    /// at fence 3, and it sends nothing to System 7 yet.
    #[test]
    fn g_rehome_fenced_fsm_the_runs_event_commits_and_adopts_nothing() {
        for ctx in [player(), hull()] {
            assert_eq!(
                step(
                    &ctx,
                    promoting(),
                    SagaEvent::ReHomeAfterDemote { target: SOURCE }
                ),
                (
                    SagaState::ReHomingAfterDemote {
                        target: SOURCE,
                        prev_fence: Fence(2),
                    },
                    vec![SagaAction::ReHomeCommit {
                        expected: Fence(2),
                        target: SOURCE,
                    }],
                ),
                "the run's event in Promoting ({ctx:?})"
            );
            assert_eq!(
                step(
                    &ctx,
                    SagaState::ReHomingAfterDemote {
                        target: SOURCE,
                        prev_fence: Fence(2),
                    },
                    SagaEvent::CasLost { current: Fence(4) }
                ),
                (
                    SagaState::Aborted {
                        reason: AbortReason::CasLost,
                    },
                    vec![SagaAction::Tombstone],
                ),
                "a lost commit ({ctx:?})"
            );
            let demoting = SagaState::Demoting {
                new_fence: Fence(2),
                dest_delivered: false,
            };
            assert_eq!(
                step(
                    &ctx,
                    demoting,
                    SagaEvent::ReHomeAfterDemote { target: SOURCE }
                ),
                (demoting, vec![]),
                "the run's event outside Promoting ({ctx:?})"
            );
        }
    }

    /// ★ G-REHOME-FENCED-FSM (a): the won commit orders the first destination to demote and waits, where the first
    /// destination is not the target; where it is the target, there is nothing to fence and it adopts at once (no
    /// order). PREDICTED before the run: as asserted, for a player and a hull.
    ///
    /// **Example.** The player's re-home to System 7 commits: the galaxy is ordered to demote at fence 3, and System 7
    /// waits. A thing whose flushed place is in the galaxy's own realm re-homes to the galaxy itself, which adopts at
    /// once.
    #[test]
    fn g_rehome_fenced_fsm_the_won_commit_orders_the_first_destination_first() {
        for ctx in [player(), hull()] {
            assert_eq!(
                step(
                    &ctx,
                    SagaState::ReHomingAfterDemote {
                        target: SOURCE,
                        prev_fence: Fence(2),
                    },
                    SagaEvent::CasWon {
                        new_fence: Fence(3)
                    }
                ),
                (waits(SOURCE), vec![order()]),
                "the won commit toward another shard ({ctx:?})"
            );
            assert_eq!(
                step(
                    &ctx,
                    SagaState::ReHomingAfterDemote {
                        target: FIRST,
                        prev_fence: Fence(2),
                    },
                    SagaEvent::CasWon {
                        new_fence: Fence(3)
                    }
                ),
                adopted(&ctx, FIRST),
                "the won commit toward the first destination itself ({ctx:?})"
            );
        }
    }

    /// ★ G-REHOME-FENCED-FSM (b) and (c): in the wait, the first destination's acknowledgement and its death past D-3's
    /// horizon adopt; a deadline sends the order again; the end of the player's session ends the hand-over with the
    /// target named (a hull's walk names no session: no change); any other event changes nothing. PREDICTED before the
    /// run: as asserted, for a player and a hull.
    ///
    /// **Example.** The galaxy acknowledges the order at fence 3, and System 7 lands the player from its bytes. Had the
    /// galaxy's shard died, System 7 would land it once D-3's horizon of that death passed.
    #[test]
    fn g_rehome_fenced_fsm_the_wait_ends_at_the_first_destinations_answer() {
        for ctx in [player(), hull()] {
            for event in [SagaEvent::DemoteAcked, SagaEvent::DestUnreachable] {
                assert_eq!(
                    step(&ctx, waits(SOURCE), event),
                    adopted(&ctx, SOURCE),
                    "{event:?} in the wait ({ctx:?})"
                );
            }
            assert_eq!(
                step(&ctx, waits(SOURCE), SagaEvent::Timeout),
                (waits(SOURCE), vec![order()]),
                "a deadline in the wait ({ctx:?})"
            );
            assert_eq!(
                step(&ctx, waits(SOURCE), SagaEvent::PromoteAcked),
                (waits(SOURCE), vec![]),
                "another event in the wait ({ctx:?})"
            );
        }
        assert_eq!(
            step(&player(), waits(SOURCE), SagaEvent::SessionEnded),
            (
                SagaState::Done {
                    new_fence: Fence(3)
                },
                vec![
                    SagaAction::EndSession {
                        fence: Fence(3),
                        target: Some(SOURCE),
                    },
                    SagaAction::Tombstone,
                ],
            ),
            "the session's end in the wait (a player)"
        );
        assert_eq!(
            step(&hull(), waits(SOURCE), SagaEvent::SessionEnded),
            (waits(SOURCE), vec![]),
            "the session's end in the wait (a hull: no session)"
        );
        assert_eq!(
            (
                ends_with_session(&SagaState::ReHomingAfterDemote {
                    target: SOURCE,
                    prev_fence: Fence(2),
                }),
                ends_with_session(&waits(SOURCE)),
            ),
            (false, true),
            "the session's end: not in the re-home's commit, yes in the wait"
        );
    }

    /// ★ G-REHOME-FENCED-FSM (d): the death re-home does not change: `ReHomeTo` in `Promoting` commits, and its won
    /// commit adopts at once with the order beside the adopt. PREDICTED before the run: as asserted, for a player and a
    /// hull.
    ///
    /// **Example.** The galaxy's shard died, and D-3's horizon of its death passed: System 7 lands the player at the
    /// re-home's commit, because the dead shard paused its realm by D-3's own bound.
    #[test]
    fn g_rehome_fenced_fsm_the_death_re_home_adopts_at_its_commit() {
        for ctx in [player(), hull()] {
            assert_eq!(
                step(&ctx, promoting(), SagaEvent::ReHomeTo { target: SOURCE }),
                (
                    SagaState::ReHoming {
                        target: SOURCE,
                        prev_fence: Fence(2),
                    },
                    vec![SagaAction::ReHomeCommit {
                        expected: Fence(2),
                        target: SOURCE,
                    }],
                ),
                "the death re-home's event ({ctx:?})"
            );
            assert_eq!(
                step(
                    &ctx,
                    SagaState::ReHoming {
                        target: SOURCE,
                        prev_fence: Fence(2),
                    },
                    SagaEvent::CasWon {
                        new_fence: Fence(3)
                    }
                ),
                adopted(&ctx, SOURCE),
                "the death re-home's won commit ({ctx:?})"
            );
        }
    }
}
