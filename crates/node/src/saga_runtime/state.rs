//! THE LIVE-SAGA SET: every transfer in flight, and the queues feeding it.
//!
//! Owns: the resource the schedule single-writes — the live sagas by id, the create-on-trigger
//! queue, the standing re-home queue, the rejection ledger with its hard ceiling, and the batched
//! go-tokens one tick produced. Plus the arrival classifier that answers which realm a saga is
//! currently delivering INTO, which is what lets a destination realm be held alive while somebody is
//! on the way to it.
//!
//! Does NOT own: the FSM. The saga itself is a pure `fn step(State, Event) -> (State, Vec<Action>)`
//! in `vd_sim::saga`; everything here is the wrapper that routes its actions and remembers its
//! place.

use super::LivenessTracker;
use bevy_ecs::prelude::Resource;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{BatchId, Fence, NodeId, TransferId, UniverseTick};
use vd_sim::capability::ShardProfile;
use vd_sim::directory::DirectoryCore;
use vd_sim::io::Bytes;
use vd_sim::saga::{AbortReason, LivenessTuning, SagaCtx, SagaState, SagaTuning};
use vd_wire::seams::directory::DirectoryKey;

/// One live (in-flight) transfer's identity for the mid-flight AUTHORITY-UNIQUE oracle (1d.5b.3d):
/// the subject key + the source/dest shards. The oracle EXCUSES the post-CAS, pre-demote window (the
/// source still holds the subject `Owned` at the old fence while the directory already records the
/// dest) ONLY for a subject with a live saga of this exact (source→dest) shape — so a real split-brain
/// is never masked. Typed `DirectoryKey` (NOT the `String` `SagaView`) so the oracle matches Entity keys.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActiveTransfer {
    pub subject: DirectoryKey,
    pub source: NodeId,
    pub dest: NodeId,
}

/// One live saga: the pure FSM (ctx + state) plus the wrapper-only routing — the gateway
/// `NodeId` to send `TransferControl` to (resolved at creation from the session's
/// directory record; not the FSM's concern).
pub(crate) struct LiveSaga {
    pub(crate) ctx: SagaCtx,
    pub(crate) state: SagaState,
    pub(crate) gateway: NodeId,
    /// The universe tick of the most recent transition that advanced this saga (set
    /// at creation, refreshed on every write-back). A PARKED saga receives no events,
    /// so `commit_result` is never re-entered for it and `since` stays put — which is
    /// exactly when it entered its current (stuck) state. The admin view reports
    /// `now - since` as staleness so a 2am operator sees how long a saga has been wedged.
    /// ★ F8-16b: the ticks of a hang of the orchestrator's own computer count for nothing here
    /// ([`LiveSagas::did_not_live`]), nor in each other tick below that a budget counts from.
    pub(crate) since: UniverseTick,
    /// The source's authoritative pose, stashed when its `SourceFlushed` reply arrives (1d.1) and
    /// read by the `EmitCrossing` executor at/after commit. The pose-before-promote gate guarantees
    /// it is `Some` before the CAS for an Entity subject, so `EmitCrossing` never ships a None pose.
    /// (The TLV state blob joins this at 1d.6; pose-only now.)
    pub(crate) flushed_pose: Option<StampedPose>,
    /// The ruler switch, slice 2 — the exterior blob the source flushed beside the pose (empty for an
    /// occupant), carried verbatim onto the envelope.
    pub(crate) flushed_state: Vec<u8>,
    /// D-3 — WHICH participant was first observed CONFIRMED-DEAD and WHEN, while this saga awaits a
    /// destructive resolution (`None` otherwise). A DESTRUCTIVE resolution (dest-abandon, source
    /// discard/self-promote, dest re-home) waits the LARGE `abort_deadline_ticks` measured FROM the tick
    /// here — NOT from `since` (which `scan_deadlines` re-arms to `now` on every fire, making a `now -
    /// since >= abort` gate structurally unsatisfiable). R-6d3c keys it by `NodeId`: a CAUSE-SWITCH (dest
    /// confirmed dead → the dest RECOVERS via `record_ack` → the SOURCE is confirmed dead) RE-ANCHORS to
    /// `now` (`dead_budget_elapsed`), so the new participant's budget is never measured from the OTHER
    /// participant's stale first-dead observation. RAM-ONLY (NOT persisted in `SagaSnapshot`): on rehydrate
    /// it re-derives `None`, so a restarted orchestrator re-accrues the abort budget from scratch rather
    /// than firing an irreversible resolution immediately.
    pub(crate) dead_observed_since: Option<(NodeId, UniverseTick)>,
    /// ★ THE ADOPT ID (D10; ruling PH48; wire minor 54; the step 1 plan's §3.60 item 2.4 and §3.62 item 6.1): the adopt
    /// id of the newest acknowledgement ([`TransferAck::CopyAdopted`]) from the saga's destination; `None` while no
    /// acknowledgement came in this life of the orchestrator. The promote names it (0 with none: the query). RAM-ONLY:
    /// a restarted orchestrator learns it again from the destination's re-drive, or asks with the query.
    ///
    /// ★ F8-16b: the arm of the line that keeps it moves the saga out of `AwaitAdopt` in the same step
    /// ([`adopt_for`](super::adopt_for)), before any deadline is judged. So CA-1's flag (the destination took the batch,
    /// so its source's death is no loss) and the pass of its own that read it ahead of the scan are gone.
    ///
    /// [`TransferAck::CopyAdopted`]: vd_wire::intershard::TransferAck::CopyAdopted
    pub(crate) adopt: Option<u64>,
    /// The universe tick this saga was INSERTED — the age anchor for the arrival shield's leak bound.
    /// Deliberately NOT [`LiveSaga::since`], which `scan_deadlines` re-arms to `now` on every re-drive:
    /// anchoring the cap there would refresh the shield forever on exactly the wedged saga the cap exists
    /// to bound. RAM-ONLY (not in [`SagaSnapshot`]) — a rehydrated saga re-derives it to the recovered
    /// clock, the established precedent of `dead_observed_since`, so a restart grants a
    /// fresh budget rather than instantly expiring a recovered arrival.
    pub(crate) opened: UniverseTick,
    /// ★ F7-1, THE RUN OF "NO COPY" ANSWERS (ruling PH60; the step 1 plan's §3.90 item 3 (c)): the first destination's
    /// answers "no copy" to the promote while this hand-over waits in `Promoting` with no re-home. RAM-ONLY (NOT in
    /// [`SagaSnapshot`]), as `dead_observed_since`: a rebuilt orchestrator starts with no run, so the rule acts later,
    /// never earlier.
    pub(crate) no_copy: NoCopyRun,
}

impl LiveSaga {
    /// Each tick that a budget of this hand-over counts from goes on by `ticks` ([`LiveSagas::did_not_live`]).
    fn did_not_live(&mut self, ticks: u64) {
        let later = |tick: UniverseTick| UniverseTick(tick.0.saturating_add(ticks));
        self.since = later(self.since);
        self.opened = later(self.opened);
        self.dead_observed_since = self
            .dead_observed_since
            .map(|(node, tick)| (node, later(tick)));
        self.no_copy.since = self.no_copy.since.map(later);
    }
}

/// ★ F7-1, THE RUN OF "NO COPY" ANSWERS (ruling PH60; the step 1 plan's §3.90 item 3 (c)) of one hand-over: the tick of
/// the run's first answer, and whether an answer came since the hand-over's last deadline. An answer arms it
/// ([`no_copy_arms`](super::no_copy_arms)); each deadline reads it and ends it or acts
/// ([`no_copy_event`](super::no_copy_event)). A deadline with no answer since the deadline before ends the run: a silent
/// destination is never read as a refusal.
///
/// Example: the galaxy answers "no copy" to a player's promote at ticks 9, 17, 25 and 33 after the hand-over was stored.
/// The run starts at tick 9; at the deadline of tick 40 it is 31 ticks old, past the abort budget of 24, so the
/// hand-over brings the player back to System 7.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct NoCopyRun {
    /// The tick of the run's first answer; `None` with no run.
    pub(crate) since: Option<UniverseTick>,
    /// Whether an answer came since the hand-over's last deadline.
    pub(crate) fresh: bool,
}

/// One hand-off whose arrival shield ran out of budget — reported so the lift is LOUD. Carries what a
/// 2am operator needs to find it: which transfer, which realm it was holding, what phase it is stuck in,
/// and for how long.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpiredArrival {
    pub transfer: TransferId,
    pub realm: RealmId,
    pub state: String,
    pub age_ticks: u64,
}

/// ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 3 (b)): THE REALMS THAT THE LIVE HAND-OVERS WANT ALIVE at one sweep
/// of the lifecycle reconciler, from one walk over the live hand-overs ([`SagaRuntimeRes::wanted_realms`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WantedRealms {
    /// Each realm that a live hand-over wants alive: the arrival set within its age, and each realm that a hand-over
    /// waits for.
    pub realms: BTreeSet<RealmId>,
    /// Each hand-over whose arrival shield ran out of its budget (as [`SagaRuntimeRes::arriving_dest_realms`]).
    pub expired: Vec<ExpiredArrival>,
    /// The count of the hand-overs that want a realm because they wait for its owner.
    pub waits: u64,
    /// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (a)): each realm that a hand-over waits for, with the
    /// other side of that hand-over: the realm's parent at the crossing, or `None` where the realm is neither side. The
    /// first hand-over in their order names a realm's side.
    pub waited: BTreeMap<RealmId, Option<RealmId>>,
}

/// THE ARRIVAL CLASSIFIER: the realm this saga is currently delivering its subject INTO, or `None` if
/// nobody is on their way anywhere because of it. EXHAUSTIVE with no wildcard — a new saga shape does
/// not compile until someone decides which side of this line it falls on.
///
/// `None` for the three terminal/compensating shapes (a compensating saga sends the subject BACK to the
/// source, so the shield must drop immediately rather than after a timeout), and `None` for the two
/// RE-HOME shapes. A re-home is a recovery hand-off between MACHINES, not a move between PLACES: the
/// standing re-home fabricates its realm fields ([`rehome_ctx`]'s `PLACEHOLDERS` — an entity-derived
/// `System(entity)` that names no real realm) and parks indefinitely by design, so including it would
/// pin one garbage realm alive forever per orphaned entity on the first machine failure; and a crossing
/// that DEGRADED into a re-home is re-targeting away from a destination whose node is already confirmed
/// dead, where the zombie force-reap must be allowed to run.
pub(crate) fn arrival_dest(live: &LiveSaga) -> Option<RealmId> {
    match live.state {
        SagaState::Aborting { .. } | SagaState::Aborted { .. } | SagaState::Done { .. } => None,
        SagaState::ReHoming { .. }
        // ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A): the re-home of a run of answers, in its commit and in
        // its wait for the first destination's answer.
        | SagaState::ReHomingAfterDemote { .. }
        | SagaState::ReHomeDemoting { .. }
        | SagaState::Promoting {
            rehome_target: Some(_),
            ..
        } => None,
        SagaState::AwaitProvision
        | SagaState::Preparing
        | SagaState::Cutting
        | SagaState::Freezing { .. }
        | SagaState::CommittingCas { .. }
        | SagaState::BatchCommitting { .. }
        | SagaState::BatchHandoff { .. }
        | SagaState::Swapping { .. }
        | SagaState::Demoting { .. }
        | SagaState::Promoting {
            rehome_target: None,
            ..
        }
        | SagaState::Releasing { .. } => Some(live.ctx.to_realm),
    }
}

/// The arrival shield of one hand-over ([`SagaRuntimeRes::arriving_dest_realms`]): `Some(Ok(realm))` while it shields
/// `realm`, `Some(Err(..))` past its age (the hand-over is reported), `None` where nobody is on the way.
fn shield_of(
    transfer: TransferId,
    live: &LiveSaga,
    now: UniverseTick,
    max_age: u64,
) -> Option<Result<RealmId, ExpiredArrival>> {
    let realm = arrival_dest(live)?;
    let age = now.0.saturating_sub(live.opened.0);
    if age > max_age {
        Some(Err(ExpiredArrival {
            transfer,
            realm,
            state: format!("{:?}", live.state),
            age_ticks: age,
        }))
    } else {
        Some(Ok(realm))
    }
}

/// ★ F7-7, (dd)'s CURE (ruling PH72; the step 1 plan's §3.102 item 3 (b)): THE REALM THAT A HAND-OVER WAITS FOR — the
/// realm of its flushed place, where the hand-over waits in `Promoting` and the record of its thing names a holder that
/// `dead` states dead. D-37's cell 2 re-homes the thing to that realm's live owner (the destination's when the thing
/// goes down, the source's when it goes up: F7-1's frame), so that realm must have an owner. `None` in any other state,
/// with no flushed place (a standing re-home's form), with no record (part (c): no owner), or with a live holder (a
/// wedged hand-over keeps the shield's leak bound). No age bound: the want ends when the re-home commits (the record then
/// names a live owner), when the holder answers again, or when the hand-over ends. It names no kind of thing and no kind
/// of realm. The state is read first, so only a hand-over in `Promoting` with a flushed place costs a lookup in the
/// directory and one in `dead`.
///
/// **Example.** A player walks from System 7 into its planet, and the planet's computer dies after the commit. The
/// player's record names the dead computer, and its flushed place is in the planet's frame, so the hand-over wants the
/// planet.
fn waits_for(
    live: &LiveSaga,
    dir: &DirectoryCore,
    dead: &dyn Fn(NodeId) -> bool,
) -> Option<RealmId> {
    if !matches!(live.state, SagaState::Promoting { .. }) {
        return None;
    }
    let realm = live.flushed_pose.map(|pose| pose.frame.realm())?;
    let holder = dir.head(live.ctx.subject)?.authority.node();
    dead(holder).then_some(realm)
}

/// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (a)): THE OTHER SIDE OF A HAND-OVER, from the realm that it
/// waits for: the source where that realm is the destination, the destination where it is the source, and `None` where
/// it is neither. By F7-1's frame the waited realm is the child side of its crossing (SL2: a crossing goes between a
/// realm and its parent), so the other side is its parent at the crossing.
///
/// **Example.** A player walks from System 7 into its planet and waits for the planet's next owner. The other side is
/// System 7, the planet's parent.
fn side_of(ctx: &SagaCtx, realm: RealmId) -> Option<RealmId> {
    if realm == ctx.to_realm {
        Some(ctx.from_realm)
    } else if realm == ctx.from_realm {
        Some(ctx.to_realm)
    } else {
        None
    }
}

/// A pending create-on-trigger. Enqueued by [`SagaRuntimeRes::start_transfer`] and processed
/// next tick (a stub-shard boundary-crossing request wires the real trigger at Slice 1d). ★ D2a (slice 2; the step 1
/// plan's §3.61): a loose start that a request queued in the orchestrator's inbox starts in that same tick, so its saga
/// is stored before its grant leaves. ★ Part 2f (§3.73 item 4): it waits in [`SagaRuntimeRes::loose_starts`], by its id.
pub(crate) struct PendingStart {
    pub(crate) ctx: SagaCtx,
    pub(crate) gateway: NodeId,
}

/// D-37 Slice 3: a STANDING re-home detected by the expiry reaper — an `Entity` key whose committed
/// owner is confirmed-dead, lease lapsed, and key UNLOCKED (no live saga). Enqueued by
/// [`reap_lapsed_leases`] and drained the SAME tick by [`process_rehome_starts`] (a within-barrier
/// hand-off, RAM-only). It is NOT separately WAL'd: the durable artifacts are the directory
/// record + the armed re-home saga (persisted in the same group-commit barrier); a kill-9 in the
/// enqueue→drain window loses only this RAM list, and on reboot the reaper re-detects the still-dead
/// record that no live saga owns (the directory IS the durable trigger) and re-enqueues — idempotent recovery
/// with no new WAL family. ★ The mark locks nothing (F8-16c; rule B-11). Carries only REAL recoverable values (no fabricated pose — HR1: the dead
/// owner's store is sealed; the dot reconstruction is owed Slice 4/D-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingReHome {
    /// The orphaned `Entity` directory key to recover.
    pub(crate) subject: DirectoryKey,
    /// The confirmed-dead committed owner (the re-home `source`/provenance; the CAS expectation owner).
    pub(crate) dead_owner: NodeId,
    /// The fence the dead owner was committed at — Slice 4's `ReHomeCommit` CAS expectation (`fence+1`).
    pub(crate) prev_fence: Fence,
}

/// Slice 3f-D (Mechanism Y): a durable orchestrator record that a CROSSING-ORIGIN durable saga tombstoned
/// ABORTED (a pre-CAS failure), so the SOURCE's `RequestInFlight` crossing latch must be POSITIVELY cleared
/// — a lost RAM enqueue would otherwise strand the entity's latch forever. Held in
/// [`SagaRuntimeRes::pending_abort_replies`] (keyed by the aborted `TransferId`) AND persisted
/// (`StoreKey::AbortReply`), so an orchestrator restart BETWEEN the abort and the source's ack re-emits
/// `CrossingAborted` via rehydrate → the latch still clears (a RAM-only map would have lost it on the kill).
/// Dropped by the source's `CrossingAbortedAck`, or SELF-REAPED when `source` is confirmed dead (D-37
/// already re-homed the entity → the abort is moot). Self-describing (carries `transfer`), so rehydrate
/// never parses the store key. NO generation/attempt field is needed: the 3f-D1 attempt-stamp already
/// makes each crossing ATTEMPT's id UNIQUE (`crossing_transfer_id(subject, subject_fence, attempt)`), so
/// there is no ABA on the `TransferId` key.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct PendingAbortReply {
    /// The aborted crossing's `TransferId` — the map key AND the id the source latch keys on.
    pub transfer: TransferId,
    /// The SOURCE shard to re-emit `CrossingAborted` to (and whose death triggers the moot-abort reap).
    pub source: NodeId,
    /// The subject key echoed back in `CrossingAborted` (the source's latch is entity-keyed).
    pub subject: DirectoryKey,
}

/// ★ THE LIVE HAND-OVERS, AND ONE INDEX OF THEM BY THEIR THING (F8-2; ruling PH61; the step 1 plan's §3.91 item 3
/// (a)). This type is the only way to add or remove a live hand-over, so the index never disagrees with the hand-overs:
/// the start of a hand-over adds it, its end removes it, and the orchestrator's restart builds both again from the
/// stored hand-overs. Each entry keeps the thing that its hand-over named at its insert (no code changes the thing of
/// a stored hand-over), and its removal reads that thing, so no entry of the index outlives its hand-over. A question
/// "does a live hand-over name this thing?" is one lookup, never a walk over the hand-overs.
///
/// **Example.** A pilot flies a ship from the galaxy into System 7. While that hand-over lives, the index names the
/// ship's key, so a reaper of System 7's dead computer leaves the key to the hand-over. When the hand-over ends, the
/// index forgets the key.
#[derive(Default)]
pub(crate) struct LiveSagas {
    by_id: BTreeMap<TransferId, Indexed>,
    by_thing: BTreeSet<(DirectoryKey, TransferId)>,
}

/// One live hand-over, and the thing that the index names for it (its thing at its insert).
struct Indexed {
    thing: DirectoryKey,
    live: LiveSaga,
}

impl LiveSagas {
    /// Add the hand-over `transfer`, or put `live` in place of the hand-over of that id. Returns the hand-over that it
    /// replaced.
    pub(crate) fn insert(&mut self, transfer: TransferId, live: LiveSaga) -> Option<LiveSaga> {
        let replaced = self.remove(&transfer);
        let thing = live.ctx.subject;
        let _ = self.by_thing.insert((thing, transfer));
        let _ = self.by_id.insert(transfer, Indexed { thing, live });
        replaced
    }

    /// Remove the hand-over `transfer` and its entry in the index. Returns it.
    pub(crate) fn remove(&mut self, transfer: &TransferId) -> Option<LiveSaga> {
        let gone = self.by_id.remove(transfer)?;
        let _ = self.by_thing.remove(&(gone.thing, *transfer));
        Some(gone.live)
    }

    /// ★ Whether a live hand-over names `thing` (F8-2; §3.91 item 3 (b)): one lookup in the index.
    #[must_use]
    pub(crate) fn owns(&self, thing: DirectoryKey) -> bool {
        self.of_thing(thing).next().is_some()
    }

    /// ★ Each live hand-over that names `thing` (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9): one range read of
    /// the index, never a walk over the hand-overs. Example: a crate's hand-over out of System 7 still waits for System 7's
    /// word, and the crate asks to go back there; the index names the older hand-over.
    pub(crate) fn of_thing(&self, thing: DirectoryKey) -> impl Iterator<Item = &LiveSaga> {
        self.by_thing
            .range((thing, TransferId(0))..=(thing, TransferId(u128::MAX)))
            .filter_map(|(_, transfer)| self.get(transfer))
    }

    /// The hand-over `transfer`.
    #[must_use]
    pub(crate) fn get(&self, transfer: &TransferId) -> Option<&LiveSaga> {
        self.by_id.get(transfer).map(|entry| &entry.live)
    }

    /// The hand-over `transfer`, to change its state (never its thing: see the type's note).
    pub(crate) fn get_mut(&mut self, transfer: &TransferId) -> Option<&mut LiveSaga> {
        self.by_id.get_mut(transfer).map(|entry| &mut entry.live)
    }

    /// Whether the hand-over `transfer` lives.
    #[must_use]
    pub(crate) fn contains_key(&self, transfer: &TransferId) -> bool {
        self.by_id.contains_key(transfer)
    }

    /// The count of live hand-overs.
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.by_id.len()
    }

    /// Each live hand-over with its id, in the order of the ids.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&TransferId, &LiveSaga)> {
        self.by_id
            .iter()
            .map(|(transfer, entry)| (transfer, &entry.live))
    }

    /// Each live hand-over with its id, in the order of the ids, to change its state (never its thing).
    pub(crate) fn iter_mut(&mut self) -> impl Iterator<Item = (&TransferId, &mut LiveSaga)> {
        self.by_id
            .iter_mut()
            .map(|(transfer, entry)| (transfer, &mut entry.live))
    }

    /// ★ A DEADLINE COUNTS THE TICKS THAT THE ORCHESTRATOR LIVED (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2):
    /// behind a hang of its computer the clock of the universe went on by `ticks` ticks in which the orchestrator heard
    /// nobody. A silence of that time says nothing about the other computers, so each tick that a budget of a hand-over
    /// counts from goes on by it. On schedule `ticks` is nought, and that is one comparison; behind a hang it is one walk
    /// over the live hand-overs, as the scan of the deadlines makes at each tick.
    ///
    /// **Example.** A crate's source died, and the galaxy took the crate. In that moment the orchestrator's whole computer
    /// stands for five seconds. When it goes on, no word is in its line yet. The crate is not lost: the orchestrator waits
    /// for the galaxy's word as long as it does on any other day.
    pub(crate) fn did_not_live(&mut self, ticks: u64) {
        if ticks > 0 {
            for (_, live) in self.iter_mut() {
                live.did_not_live(ticks);
            }
        }
    }

    /// Each live hand-over, in the order of the ids.
    pub(crate) fn values(&self) -> impl Iterator<Item = &LiveSaga> {
        self.by_id.values().map(|entry| &entry.live)
    }

    /// ★ G-INDEX's check (F8-2; §3.91 item 4): the index holds exactly one entry for each live hand-over, at the thing
    /// that the hand-over names now. A walk over the hand-overs: for a gate, never for a rule.
    #[must_use]
    pub(crate) fn index_holds(&self) -> bool {
        let named: BTreeSet<(DirectoryKey, TransferId)> = self
            .by_id
            .iter()
            .map(|(transfer, entry)| (entry.live.ctx.subject, *transfer))
            .collect();
        named == self.by_thing
    }
}

/// The tests read a live hand-over by its id as they read a map.
#[cfg(test)]
impl std::ops::Index<&TransferId> for LiveSagas {
    type Output = LiveSaga;

    fn index(&self, transfer: &TransferId) -> &LiveSaga {
        &self.by_id[transfer].live
    }
}

/// The live-saga set + the trigger queue, resource-wrapped (single writer: this schedule).
#[derive(Resource, Default)]
pub struct SagaRuntimeRes {
    pub(crate) sagas: LiveSagas,
    pub(crate) pending: Vec<PendingStart>,
    /// ★ THIS TICK'S LOOSE STARTS (slice 2's part 2f; the step 1 plan's §3.73 item 4): the hand-overs of loose things
    /// that this tick's requests started, by their ids. `process_loose_starts` drains it at the end of the same tick
    /// (D2a), so it is empty between ticks. It is a map, so a second request of one id in that tick finds the first
    /// one's destination with one lookup and no walk. Example: two requests of one crate come in one tick, the first
    /// one toward System 7 and the second one toward System 8; both grants name System 7.
    pub(crate) loose_starts: BTreeMap<TransferId, PendingStart>,
    /// D-37 Slice 3: standing re-homes the reaper detected THIS sweep, drained the same tick by
    /// [`process_rehome_starts`]. RAM-only (a within-barrier hand-off): see [`PendingReHome`] for why
    /// no WAL family is needed (the locked record + armed saga are the durable artifacts; the reaper
    /// re-detects on reboot). Always empty BETWEEN ticks (drained at the end of every barrier).
    pub(crate) pending_rehome: Vec<PendingReHome>,
    /// Typed client-facing rejections awaiting the surfacing system. BOUNDED ring
    /// (`REJECTION_LEDGER_CAP`): the PROPER consumer — the typed rejection→client channel —
    /// lands at Slice 1c.9 (CPO-4) and drains via `std::mem::take` (lifetime ONE cycle,
    /// matching `pending`). Until then this is capped so it can NEVER grow without limit on
    /// the orchestrator at MMO scale (audit ROB-1): on overflow the OLDEST rejections are
    /// shed with a counted + warned drop (`rejections_dropped`) — never an unbounded leak,
    /// never silent.
    pub rejected: Vec<(TransferId, AbortReason)>,
    /// Rejections shed because `rejected` reached `REJECTION_LEDGER_CAP` before the 1c.9
    /// consumer drained it — the loud overflow ALERT (0 in any healthy run).
    pub rejections_dropped: u64,
    /// The deadline budget the `scan_deadlines` producer reads (Slice 2a). Set from
    /// `OrchestratorConfig.saga` in `register_orchestrator`; `Default` is the dev/test value
    /// ([`SagaTuning::default`]) for the in-process rigs.
    pub(crate) tuning: SagaTuning,
    /// THE batched `TransientGo` go-token ledger (HR2/D-7): one record per `BatchId` =
    /// `(commit_fence, source, dest)`. Written by the `IssueTransientGo` executor at the transient
    /// SHORT-PATH commit point — ONE write per batch regardless of item count (G-TIER); the
    /// `BatchAdopted`/`DropApplied` handlers read it to drive the D-7b structural drop-before-promote
    /// (release the source, gate the dest promote, then ReleaseComplete the source). The
    /// `TRANSIENT-AUTHORITY-HELD` oracle cross-checks every Held transient's set
    /// anchor against a committed go-token — a transient is NEVER a directory `OwnerRecord`
    /// (burst-isolation: a 1000-debris burst writes ZERO directory rows). Stored in the tick that sends
    /// the grant (D-6, D2a).
    ///
    /// ★ BOUNDED (D4, slice 2's part 2e; the step 1 plan's §3.71): a token lives exactly as long as its
    /// saga. `commit_result` removes it in the step that removes the saga, and its store record in the same
    /// write; a boot loads a token only with its live saga. So the ledger holds the hand-overs in flight and
    /// never the ended ones, and the oracle reads the harness's own list of every token it saw. Example: a
    /// crate goes out of System 7 and comes back; at rest this map is empty. One place writes it
    /// ([`super::note_go`]): a re-driven go writes the same values again, and ★ a hand-over that goes on with its realm's
    /// next computer writes that computer and the realm's new fence (F8-16c, rule C-4; the step 1 plan's §3.126).
    pub(crate) batch_goes: BTreeMap<BatchId, (Fence, NodeId, NodeId)>,
    /// THE G-TIER observable (D-7c): a MONOTONIC count of go-token WRITES (incremented once per
    /// emitted `BatchGo`; ★ a hand-over that goes on with its realm's next computer counts once more, F8-16c's
    /// rule C-4). `batch_goes.len()` alone is FALSE-GREEN
    /// for the "write rate scales with BATCH count, not ITEM count" claim — the map collapses N
    /// same-key writes to one entry, so a per-item-write regression would leave `len` at 1 yet inflate
    /// THIS counter to N. The G-TIER gate asserts `batch_go_writes == distinct-batch-count` (== 1 for a
    /// 1000-item single batch). The metric is forward-compatible with [[D-6]]'s durable WAL: one
    /// in-memory write per batch is exactly one fsync per batch. It counts within one life: a restart
    /// starts it at the number of live tokens (★ D4, §3.71).
    pub(crate) batch_go_writes: u64,
    /// D-3 the dead-vs-slow discriminator (CSCALE-1 cure): evidence-gated + clearable (was the insert-only
    /// `dead_participants` set). Fed by the `Inbound::NodeUnreachable` arm (`record_unreachable`) + cleared
    /// by ANY successful inbound (`record_ack`); `scan_deadlines` reads the latch (`is_latched_dead`, past D-3's
    /// reassign horizon of the death: ★ F8-1, ruling PH59, the step 1 plan's §3.89) to resolve a
    /// `BatchHandoff` saga whose source/dest is dead. A single recoverable blip no longer confirms a HEALTHY
    /// peer dead (needs `n_consecutive_unreachable` notices with no word of it between them), and the DESTRUCTIVE dest-abandon is
    /// further gated behind the LARGE `abort_deadline_ticks` from the per-saga `dead_observed_since`.
    pub(crate) liveness: LivenessTracker,
    /// D-7d anti-vacuity observables (orchestrator-side: the dest cannot tell a self-promote from a
    /// normal promote, so the resolution is counted HERE where it is decided). `source_unreachable`
    /// counts dead-SOURCE self-promote resolutions (BatchCommittedAt, zero loss); `dest_unreachable`
    /// counts dead-DEST abandon resolutions (BatchDroppedWithinBudget). Both 0 on every healthy run —
    /// `> 0` is the proof a crash cell's resolution actually fired (not that the happy path completed).
    /// ★ F8-16c (the step 1 plan's §3.125, rule B-9): at most two in one hand-over, the promote alone and then the end where
    /// the source can hold no copy any more.
    pub(crate) source_unreachable_resolutions: u64,
    pub(crate) dest_unreachable_resolutions: u64,
    /// R-6d3c anti-vacuity observable: dead-SOURCE PRE-adopt resolutions (`AwaitAdopt` +
    /// `SourceUnreachablePreAdopt`) — the batch is counted lost (discard-to-dest, NOT self-promote).
    /// Distinct from `source_unreachable_resolutions` (post-adopt, zero-loss self-promote) so the two
    /// dead-source causes are never conflated in the ledger. 0 on every healthy run and on a RESTART
    /// recovery; `> 0` is the never-restart cell's proof its resolution fired.
    /// ★ F8-16c (the step 1 plan's §3.125, rule B-9): only where the source can hold no copy any more, so a crate behind a
    /// broken cable is never counted here.
    pub(crate) batch_lost_source_crash: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): the deadlines of loose hand-overs at which the source was
    /// silent past its budget and D-3's horizon, and nobody knew that it can hold no copy. Example: System 7's cable is
    /// broken for a minute behind its crate, which the galaxy took alone; the hand-over waits, and each eighth tick counts
    /// here.
    pub(crate) source_silent_deadlines: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): how often a loose thing's hand-over went on with another computer,
    /// because the realm that the thing goes into went to that one. Example: the galaxy goes to another computer while a crate is
    /// on its way out of System 7.
    pub(crate) hand_overs_followed: u64,
    /// ★ F6-2 (ruling PH56; the step 1 plan's §3.86 item 5) anti-vacuity observable: the hand-overs that the end of their
    /// session ended at a deadline ([`super::deadlines::session_event`]). 0 on every run where each client stays to the
    /// end of its hand-over; `> 0` proves that a log-out cell's end fired.
    pub(crate) sessions_ended: u64,
    /// D-6 — durable writes STAGED this tick by `commit_result` (saga snapshots + go-tokens, encoded at
    /// the monomorphic call site), drained to the [`StoreRes`] + group-committed ONCE at the end of
    /// `drive_sagas` (the ~1-fsync/tick barrier). `Some(bytes)` = put, `None` = delete (a tombstoned
    /// saga and its go-token; at a boot, a token with no live saga). Held on the runtime (not threaded
    /// through `commit_result`) so the persist stays a straight-line push; the single drain+commit is the
    /// only place that touches the store for sagas.
    pub(crate) pending_writes: Vec<(Vec<u8>, Option<Bytes>)>,
    /// D-3 anti-vacuity observable: total `NodeUnreachable` notices fed to the liveness tracker. A
    /// CSCALE-1 flap cell asserts this is `> 0` (the blip was genuinely observed — the path the OLD
    /// insert-only code would have abandoned on) AND that `dest_unreachable_resolutions == 0` (the cure:
    /// a recoverable blip toward a healthy dest no longer abandons the batch). 0 on a no-fault run.
    pub(crate) liveness_notices: u64,
    /// R-4d M3 orchestrator-side shed observable: total `Inbound::SendShed` notices seen. A shed is a
    /// LOCAL transport refusal (a lane hit its retry-buffer byte cap, or an oversize frame) — it says
    /// NOTHING about the peer's liveness, so it is counted here and NEVER fed to `record_unreachable`
    /// (the false-confirm cure). 0 on a healthy run; `> 0` cross-references the mesh `reliable_shed`
    /// counter (an ALERT: a saturated retry buffer / a mis-sized frame).
    pub(crate) sends_shed: u64,
    /// The peer-reset notices seen (a dialed-in peer's connection died, or a peer restarted). A
    /// session fact, not a node fact: counted here so the mesh's notice is never silent, and NEVER
    /// fed to the liveness tracker — a restarted shard is the same node and its durable flows
    /// replay to it by design.
    pub(crate) peer_resets: u64,
    /// D-3 Slice 4: the universe tick the expiry REAPER last swept, re-armed on fire so the O(directory)
    /// sweep runs at most once per `reaper_interval_ticks` (never per tick — like `scan_deadlines`' `since`).
    pub(crate) last_reap_tick: UniverseTick,
    /// D-3 Slice 4 CAP freeze: the reaper does NOT act before this tick. Set on rehydrate to
    /// `now + recovery_grace_ticks` — a FIXED post-restart freeze (belt-and-suspenders atop the RAM-empty
    /// tracker, which is the PRIMARY freeze: an empty tracker confirms nobody dead until fresh notices
    /// re-accrue). 0 at genesis (a fresh orchestrator has no stale leases to reap, so no freeze needed).
    pub(crate) liveness_quiesced_until: UniverseTick,
    /// D-37 forward re-home target roster: `NodeId → ShardProfile` for the shards a re-home may land on,
    /// set from `OrchestratorConfig.roster` (the cluster builder maps each stub shard to the empty
    /// profile). RAM-only operational config (rebuilt on rehydrate, like `liveness`/`clock_peers`).
    /// `select_rehome_target` reads it for the lowest LIVE capability-matched shard; an EMPTY roster
    /// (`Default`) ⇒ no target ⇒ the saga stays parked (honest), which every legacy rig expects.
    pub(crate) roster: BTreeMap<NodeId, ShardProfile>,
    /// Slice 3f-B: durable `CrossingRequest`s that RESOLVED (subject + dest-realm + session all found in
    /// the directory) and STARTED a crossing saga. A monotonic count; a redelivered request for an
    /// already-live crossing is absorbed by `process_starts`' `contains_key`/`lock_transfer` guard and
    /// does NOT re-increment (the count reflects distinct started sagas, not requests seen). 0 until the
    /// first durable boundary crossing lands.
    pub(crate) crossings_started: u64,
    /// The ruler switch, slice 1 — exterior sagas started (a hull's placement authorship moving).
    pub(crate) exterior_crossings_started: u64,
    /// The ruler switch, slice 1 — exterior requests whose sender does not hold the exterior: dropped.
    pub(crate) exterior_request_unattested: u64,
    /// Slice 3f-B: durable `CrossingRequest`s whose SUBJECT owner was found but whose dest-`Realm` OR
    /// `Session` head was UNRESOLVED, so no saga could start this tick. Counted-only for now — the
    /// abort-reply egress that clears the source latch is a LATER sub-slice (3f-D); until then a lost
    /// crossing here is re-driven by the source's ongoing boundary detection (the `ReDriven` class).
    pub(crate) crossing_unresolved: u64,
    /// ★ F1 (the step 1 plan's §3.37 item 4): durable and exterior crossing requests whose destination realm's owner
    /// is latched dead (`LivenessTracker::is_latched_dead`). No saga starts toward a dead shard; the source re-drives
    /// the same request, as for a destination with no head. ★ A LOOSE THING'S REQUEST TOO (slice 2's part 2f; §3.73
    /// item 5): no grant goes out and no saga starts, and a live hand-over toward a dead shard gets no second grant.
    pub(crate) crossing_dest_dead: u64,
    /// ★ F6-1, THE PROMOTE'S OWN ACKNOWLEDGEMENT (ruling PH55; the step 1 plan's §3.86 item 4): `PromoteAck`s from a node
    /// that is not the promoter of their saga in `Promoting` (the re-home's target, else the first destination). They
    /// move nothing. Example: the galaxy's late acknowledgement of a promote at fence 2, after a re-home brought the
    /// player back to System 7 at fence 3.
    pub(crate) promote_acks_foreign: u64,
    /// ★ F8-11, THE DEMOTER'S OWN ACKNOWLEDGEMENT (ruling PH80; the step 1 plan's §3.110 part A (b)): `DemoteAck`s from
    /// a node that is not the demoter of their saga in `ReHomeDemoting` (the first destination, which the re-home
    /// orders to demote). They move nothing. Example: System 7's late acknowledgement of the crossing's demote at fence
    /// 2, while the re-home waits for the galaxy's answer to its order at fence 3.
    pub(crate) demote_acks_foreign: u64,
    /// ★ F8-16c, A PICTURE COUNTS ONLY WHERE ITS COMPUTER HAS THE REALM (ruling PH83; the step 1 plan's §3.126, rule C-4): the
    /// gateway's words "the player sees their next picture" (`DeliveredToObservers`) about a computer that has not the realm of
    /// the player's place. They move nothing; the gateway says the word again in each tick. Example: a picture of the galaxy that
    /// waited on a broken cable comes when another computer runs the galaxy.
    pub(crate) deliveries_foreign: u64,
    /// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (c)): the answers "no copy" to a durable promote that armed
    /// their hand-over's run (from its first destination, while it waits in `Promoting` with no re-home). Example: the
    /// galaxy answers "no copy" to a player's promote because the gateway's link to it is cut and it made no copy.
    pub(crate) promote_no_copy_answers: u64,
    /// ★ F7-1: the hand-overs that a run of "no copy" answers re-homed to the live owner of the realm of their flushed
    /// place (the lower realm of the crossing). Example: System 7 lands the player again from its bytes.
    pub(crate) promote_no_copy_rehomes: u64,
    /// ★ F7-1 PART (d), THE OVERTAKEN END (ruling PH60; the step 1 plan's §3.90 item 3 (d)): the hand-overs in `Promoting`
    /// with their promote acknowledged that ended at a deadline because the directory's head of their thing named a newer
    /// fence (a later hand-over of the thing committed). Example: a player re-homed to System 7 at fence 3 crosses into
    /// the galaxy again at fence 4, and the older hand-over ends at its next deadline.
    pub(crate) hand_overs_overtaken: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): the standing re-homes (the marks of lost things) that
    /// ended because their thing was not lost. Monotone; 0 in a run in which no computer was cut off for seven seconds. The
    /// orchestrator's memory only: the admin's view does not name it. Example: System 7's computer had no cable for eight
    /// seconds, and 40 pilots flew there: 40.
    pub(crate) standing_rehomes_ended: u64,
    /// ★ F6-3, THE FLUSH THAT IS NOT TRUE (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): the source's refusal
    /// of a `FlushSource` (`TransferAck::Rejected` at `FLUSH_SOURCE_STEP`) that cancelled its saga in `Freezing`.
    /// Example: a player flies out of System 7, turns back before the flush, and System 7 answers that the player no
    /// longer leaves; the hand-over aborts at once, not at the freeze's deadline.
    pub(crate) flush_refusals: u64,
    /// ★ F6-3: refusals of a flush that moved nothing — from a node that is not the saga's source, for a saga that is
    /// not in `Freezing`, or for no live saga (a late copy).
    pub(crate) flush_refusals_foreign: u64,
    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b); D-PHYS-1 (hhhhhhh)): a destination's refusal of a loose
    /// thing's batch (`TransferAck::Rejected` at `TRANSIENT_BATCH_STEP`) that moved its saga from `AwaitAdopt` to
    /// `KeepAtSource`. Example: System 7 refuses a crate that floated out of a hull whose realm still names System 7;
    /// the saga tells the ship's shard to keep the crate.
    pub(crate) transient_refusals: u64,
    /// ★ F8-10: refusals of a batch that moved nothing — from a node that is not the saga's destination, for a saga
    /// that is not in `AwaitAdopt` (a redelivered refusal), or for no live saga.
    pub(crate) transient_refusals_foreign: u64,
    /// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (b); D-PHYS-1 (rrrrr)): the heads of lapsed `Session` rows
    /// that the reaper's sweep sent to their holders, which are not latched dead and not retired (one a row in each
    /// reassign horizon). `0` while each holder renews. Example: a gateway's process starts again; each row of its
    /// earlier life gets its head once, 7 s after its last renewal.
    pub(crate) session_rows_probed: u64,
    /// ★ THE LATE REQUEST (slice 2's part 2d; ruling PH49; the step 1 plan's §3.68 item 5): durable and exterior crossing
    /// requests at a fence older than their subject's head. The thing moved on after the request, so no saga starts.
    /// Example: a copy of a player's first request out of System 7, at fence 1, comes after the player went into the
    /// galaxy and came back; the head names System 7 at fence 3, and the request starts nothing. ★ The sender of a
    /// hull's late request gets the hull's head (§3.70 item 8): its lease can be older than the head.
    pub(crate) crossing_request_late: u64,
    /// ★ A REQUEST THAT IS OVER (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10): durable and exterior crossing requests
    /// whose hand-over this orchestrator aborted and whose source did not acknowledge the abort yet. Nothing starts: the
    /// source asks again under its next number once it hears the abort. ★ And loose requests whose hand-over only waits for its
    /// source's keep (rule B-9): they get no grant. `0` in a run with no cut line.
    pub(crate) crossing_request_over: u64,
    /// Slice 3f-B: durable `CrossingRequest`s whose SUBJECT had no directory `OwnerRecord` at all (the
    /// entity's authority already moved / was revoked between the source's latch and this resolve). No
    /// owner to reply to ⇒ a counted drop.
    pub(crate) crossing_subject_gone: u64,
    /// Slice 3f-C: transient `TransientCrossingRequest`s whose dest `Realm` head RESOLVED, so a
    /// `TransientCrossingGrant` was emitted back to the transport-origin. A redelivered request re-grants
    /// the SAME deterministic `batch` id (idempotent at the source), so this counts grants EMITTED. ★ Each grant of a
    /// live hand-over is that hand-over's own grant again (the echo; slice 2's part 2f; §3.73 item 4).
    pub(crate) transient_crossings_granted: u64,
    /// Slice 3f-C: transient `TransientCrossingRequest`s whose dest `Realm` head was UNRESOLVED — no grant
    /// emitted (the source re-requests; the grant is idempotent, so a later-resolving realm still grants).
    pub(crate) transient_dest_unresolved: u64,
    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9): loose requests that started nothing, because their sender
    /// does not hold the realm that they name, or holds it at a newer fence. Example: System 7's old computer comes back
    /// from behind a broken cable, and another computer runs System 7 now.
    pub(crate) transient_request_unattested: u64,
    /// ★ F8-16c (rule B-9): loose requests that got no grant, because a live hand-over of the same thing left from the
    /// computer that they go to, which can still hold the old copy. The thing's shard asks again. Example: a crate that
    /// flies back into System 7 in the ticks behind a heal.
    pub(crate) transient_request_waits: u64,
    /// ★ D10 (ruling PH48; wire minor 54): the loose hand-over's old acknowledgements received — `BatchAdopted` and
    /// the promote's `DropApplied` (step 12), which name no copy. This build no longer sends them, so they move no
    /// saga: counted only (a shard of an older build in the cluster, D-31).
    pub(crate) transient_old_acks: u64,
    /// ★ D10's proof rules (the step 1 plan's §3.62 item 6.4): the promote's proofs that moved no saga — an older id's
    /// "no copy", a proof after the saga moved on (a promote sent again before the first proof came), a proof from a
    /// node that is not the saga's destination, or a proof for no live saga. Counted only.
    pub(crate) transient_other_proofs: u64,
    /// Slice 3f-D (Mechanism Y): crossing-origin durable-abort replies pending a source ack, keyed by the
    /// aborted `TransferId`. DURABLE (persisted via `StoreKey::AbortReply` + rehydrated) — the whole point is
    /// crash-durability of the latch-clear obligation, so an orchestrator restart between the abort and the
    /// source's ack re-emits `CrossingAborted` and the source latch still clears. `scan_deadlines` re-emits
    /// per entry (throttled to `redrive_deadline_ticks`) until a `CrossingAbortedAck` drops it (or a
    /// dead-source reap). Empty on `Default`. See [`PendingAbortReply`].
    pub(crate) pending_abort_replies: BTreeMap<TransferId, PendingAbortReply>,
    /// Slice 3f-D: the universe tick the abort-reply RE-EMIT pass last fired (like `scan_deadlines`' per-saga
    /// `since`, but ONE runtime-level cadence gate for the whole pending set) — so the re-emit runs at most
    /// once per `redrive_deadline_ticks`, never a per-tick storm against an alive-but-ack-stalled source. RAM
    /// throttle only (NOT persisted): a rebuilt orchestrator re-emits once immediately on its first post-restart
    /// scan, which is exactly the harmless prompt behaviour rehydrate wants (the source re-acks). 0 at genesis.
    pub(crate) last_abort_reply_emit: UniverseTick,
}

/// One batched `TransientGo` go-token emitted by the `IssueTransientGo` executor, COLLECTED by
/// `run_to_quiescence` (which is deliberately denied a `runtime` handle — `commit_result`'s
/// write-back soundness rests on it) and recorded into [`SagaRuntimeRes::batch_goes`] by
/// `commit_result`. ★ F8-16c (rule C-4): also the go of a hand-over that goes on with its realm's next computer
/// ([`super::goes_on_with_its_realm`]), recorded by the scan of the deadlines.
/// `batch` is the `BatchId` (the transient saga's transfer); `fence` is the dest
/// realm-lease fence the batch committed at; `source`/`dest` are the shards the D-7b handoff commands
/// (`TransientRelease`/`TransientDrop`/`ReleaseComplete`) target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BatchGo {
    pub(crate) batch: BatchId,
    pub(crate) fence: Fence,
    pub(crate) source: NodeId,
    pub(crate) dest: NodeId,
}

/// Hard ceiling on the un-drained rejection ledger (operational param, ONE home — no inline
/// literal). Sized to absorb a large abort burst between 1c.9 drain cycles; beyond it the
/// oldest rejections are shed (counted) rather than grow the orchestrator without bound.
pub(crate) const REJECTION_LEDGER_CAP: usize = 1024;

impl SagaRuntimeRes {
    /// Whether `node` has been LATCHED dead by the D-3 liveness tracker (RLM Step 3e: the reconciler's
    /// BUG-A zombie check reads this to tell a live head from a dead-but-recorded one). Delegates to the
    /// private liveness latch — the ONE authority on confirmed-dead nodes (`should_reap` reads the same).
    #[must_use]
    pub fn is_node_latched_dead(&self, node: NodeId) -> bool {
        self.liveness.is_latched_dead(node)
    }

    /// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 3 (d)): whether no crossing may start toward `node`: it is
    /// latched dead, or it is gone for good by the launcher's word (`retired`: its process ended, or its stop is ordered).
    ///
    /// **Example.** The galaxy's computer crashed 60 ms ago, and no message to it has failed yet. A player who flies out
    /// of System 7 in this moment stays in System 7 until the galaxy's next computer runs.
    pub(crate) fn reads_gone(&self, node: NodeId, retired: &dyn Fn(NodeId) -> bool) -> bool {
        self.liveness.is_latched_dead(node) | retired(node)
    }

    /// Construct with the deadline budget from config (Slice 2a). The production path
    /// (`register_orchestrator`) calls this with `cfg.saga`; `Default` is the dev/test value.
    #[must_use]
    pub fn with_tuning(tuning: SagaTuning) -> SagaRuntimeRes {
        // The dev/test path: the kill-equivalent liveness default (n == 1) — a permanent kill's first
        // NodeUnreachable confirms, so the existing crash cells keep their behavior.
        Self::with_tunings(tuning, LivenessTuning::default())
    }

    /// The production constructor (`register_orchestrator`): the saga deadline budget + the D-3 dead-vs-slow
    /// confirmation tuning, both from `OrchestratorConfig`. Prod sets `n_consecutive_unreachable >= 3` (the
    /// CSCALE-1 margin) so a single recoverable blip never confirms a healthy peer dead.
    #[must_use]
    pub fn with_tunings(tuning: SagaTuning, liveness: LivenessTuning) -> SagaRuntimeRes {
        SagaRuntimeRes {
            tuning,
            liveness: LivenessTracker::new(liveness),
            ..SagaRuntimeRes::default()
        }
    }

    /// Re-tune the dead-vs-slow discriminator after construction — for a test scenario that needs a
    /// specific confirmation margin (the CSCALE-1 flap cells run `n_consecutive_unreachable == 3` so a
    /// short blip stays below the threshold). Prod configures it via [`with_tunings`] / `OrchestratorConfig`.
    pub fn set_liveness_tuning(&mut self, liveness: LivenessTuning) {
        self.liveness.set_tuning(liveness);
    }

    /// Seed the D-37 re-home target roster (set in `register_orchestrator` from `OrchestratorConfig.roster`,
    /// re-seeded on rehydrate). A test rig calls this to make a re-home target available; the default
    /// (empty) roster makes `select_rehome_target` return `None` (the saga parks — honest).
    pub fn set_roster(&mut self, roster: BTreeMap<NodeId, ShardProfile>) {
        self.roster = roster;
    }

    /// Trigger a new transfer (create-on-trigger). `ctx.subject` MUST already be a directory
    /// record — [`drive_sagas`] asserts `lock_transfer` succeeds (a missing/already-locked
    /// subject refuses the start). `gateway` is the session's gateway (the caller resolves it
    /// from the `Session` directory record).
    ///
    /// 1c CONTRACT (audit CPO-4): a lock refusal is currently a silent drop (acceptable while
    /// the only caller is a test rig). When the 1c rejection-surfacing channel lands, refusals
    /// MUST route through that SAME channel with a typed reason (SubjectLocked /
    /// SubjectUnrecorded) so a shard-initiated trigger (1d) always learns its fate.
    pub fn start_transfer(&mut self, ctx: SagaCtx, gateway: NodeId) {
        self.pending.push(PendingStart { ctx, gateway });
    }

    /// Live saga count (the oracle/admin surface; bounded — terminal sagas are tombstoned).
    #[must_use]
    pub fn live(&self) -> usize {
        self.sagas.len()
    }

    /// ★ F8-2 (ruling PH61; the step 1 plan's §3.91 item 3 (b)): whether a live hand-over names `key` (one lookup in
    /// the index of the live hand-overs by their thing). A reaper of a dead holder's keys leaves such a key to its
    /// hand-over ([`revoke_holder_keys`](crate::rlm_runtime::revoke_holder_keys)).
    ///
    /// **Example.** A ship's crossing into System 7 committed, and System 7's computer died. This answers true for the
    /// ship's key until the hand-over re-homes the ship or ends.
    #[must_use]
    pub fn owns(&self, key: DirectoryKey) -> bool {
        self.sagas.owns(key)
    }

    /// ★ G-INDEX's check (F8-2; ruling PH61; the step 1 plan's §3.91 item 4): the index of the live hand-overs by their
    /// thing holds exactly one entry for each live hand-over, at the thing that it names. A walk over the hand-overs: the
    /// harness asserts it after each step of each orchestrator; never on a tick of the game.
    #[must_use]
    pub fn hand_overs_are_indexed(&self) -> bool {
        self.sagas.index_holds()
    }

    /// THE ARRIVAL SET — every realm a live hand-off is currently delivering someone INTO, so the
    /// lifecycle reconciler can refuse to shut down a place somebody is on their way to.
    ///
    /// DERIVED fresh from the live sagas on every call, never stored. That is the whole safety argument:
    /// there is no clearing path to forget, no eviction rule, and no second source of truth that could
    /// disagree. When `commit_result` tombstones a saga the realm leaves this set on the same sweep, for
    /// free; when a crossing aborts, [`arrival_dest`] classifies it out immediately rather than after a
    /// timeout; and because the saga snapshot persists its whole context, the set re-forms on the first
    /// sweep after an orchestrator restart. The fact and the thing that needs the fact are the same
    /// object, in the same process, on the same tick — there is no message to lose and no race to win.
    /// `max_age` is the leak bound: a single hand-off may hold its destination for that many ticks and
    /// no longer. `0` DISARMS the shield entirely (the inert default). Expiry is evaluated PER HAND-OFF,
    /// not per realm, so one wedged crossing cannot drag down every other arrival at a busy destination.
    /// Returns the shielded realms plus every hand-off whose budget ran out, so the caller can say so
    /// loudly rather than dropping a player's protection in silence.
    #[must_use]
    pub fn arriving_dest_realms(
        &self,
        now: UniverseTick,
        max_age: u64,
    ) -> (BTreeSet<RealmId>, Vec<ExpiredArrival>) {
        let mut shielded = BTreeSet::new();
        let mut expired = Vec::new();
        if max_age == 0 {
            return (shielded, expired); // disarmed
        }
        for (transfer, live) in self.sagas.iter() {
            match shield_of(*transfer, live, now, max_age) {
                Some(Ok(realm)) => {
                    shielded.insert(realm);
                }
                Some(Err(lapsed)) => expired.push(lapsed),
                None => {}
            }
        }
        (shielded, expired)
    }

    /// ★ F7-7, (dd)'s CURE (ruling PH72; the step 1 plan's §3.102 item 3 (b)): THE WANTED REALMS — in ONE walk over the
    /// live hand-overs (the walk that the arrival set makes; no second pass), the arrival set within its age
    /// ([`SagaRuntimeRes::arriving_dest_realms`], arm C's leak bound) and each realm that a hand-over waits for
    /// ([`waits_for`]: the realm of its flushed place, its thing's holder `dead`). Both are reasons to want a realm alive
    /// for an arrival, so both join arm C, and a want flows up the realm's whole chain. `dead` is the reconciler's own
    /// death (the latch, or the launcher's word), so the want and arm B read one death: at the sweep where a dead head
    /// leaves arm B, the wait wants the realm, its dead head is force-reaped, its cell stays, and the next sweep starts
    /// the realm again by the launcher's fenced mint. `max_age == 0` disarms arm C whole, the wait too (the inert
    /// default: no reconciler sweeps).
    ///
    /// **Example.** A player walks from System 7 into its planet, the promote is late, and the planet's computer dies
    /// 3 s after the hand-over began (past the shield's age). The sweep wants the planet; the planet starts again on a new
    /// computer, and the player lands there.
    #[must_use]
    pub fn wanted_realms(
        &self,
        now: UniverseTick,
        max_age: u64,
        dir: &DirectoryCore,
        dead: &dyn Fn(NodeId) -> bool,
    ) -> WantedRealms {
        let mut wanted = WantedRealms::default();
        if max_age == 0 {
            return wanted; // disarmed
        }
        for (transfer, live) in self.sagas.iter() {
            match shield_of(*transfer, live, now, max_age) {
                Some(Ok(realm)) => {
                    wanted.realms.insert(realm);
                }
                Some(Err(lapsed)) => wanted.expired.push(lapsed),
                None => {}
            }
            if let Some(realm) = waits_for(live, dir, dead) {
                wanted.realms.insert(realm);
                wanted.waits += 1;
                // ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (a)): with the other side of its hand-over.
                let _ = wanted
                    .waited
                    .entry(realm)
                    .or_insert(side_of(&live.ctx, realm));
            }
        }
        wanted
    }

    /// Operator-facing view of every live (in-flight) saga — the admin snapshot's
    /// `sagas` list, the 2am `curl` that AAA-1 promised. Bounded: terminal sagas are
    /// tombstoned, so this is the in-flight set only, in deterministic `TransferId`
    /// order (BTreeMap). `SagaState` is `Debug`-only and lives in `vd-sim`, so the
    /// operator string is its `{:?}` (wire cannot depend on sim — admin.rs §SagaView).
    #[must_use]
    pub fn views(&self) -> Vec<vd_wire::admin::SagaView> {
        self.sagas
            .values()
            .map(|live| vd_wire::admin::SagaView {
                transfer: live.ctx.transfer.to_string(),
                state: format!("{:?}", live.state),
                since: live.since,
            })
            .collect()
    }

    /// The subject + source/dest of every LIVE (in-flight) saga — the typed ground truth the
    /// mid-flight AUTHORITY-UNIQUE oracle (1d.5b.3d) keys its W1 transfer-window excuse on. Empty once
    /// every saga is tombstoned, so the POST-QUIESCE oracle is strict (no transfer ⇒ no excuse). In
    /// deterministic `TransferId` order (BTreeMap). Orchestrator-only state — a shard never holds it.
    #[must_use]
    pub fn active_transfers(&self) -> Vec<ActiveTransfer> {
        self.sagas
            .values()
            .map(|live| ActiveTransfer {
                subject: live.ctx.subject,
                source: live.ctx.source,
                dest: live.ctx.dest,
            })
            .collect()
    }

    /// The batched-transient go-tokens that STAND now, one for each live loose hand-over past its go-decision
    /// (★ D4, the step 1 plan's §3.71) — `(BatchId, commit_fence)`. The harness adds them to its own list after
    /// each step, and the `TRANSIENT-AUTHORITY-HELD` oracle cross-checks every Held transient against that list
    /// (D-7). In deterministic `BatchId` order (BTreeMap). Orchestrator-only state (a shard never holds it).
    #[must_use]
    pub fn batch_goes(&self) -> Vec<(BatchId, Fence)> {
        self.batch_goes
            .iter()
            .map(|(batch, (fence, _src, _dst))| (*batch, *fence))
            .collect()
    }

    /// ★ THE LIVE LOOSE HAND-OVERS PAST THEIR GO-DECISION (slice 2's part 2e; D4; the step 1 plan's §3.71), each as the
    /// token that it must have: its id and the fence of its commit, in the order of the ids. The harness compares them
    /// with [`batch_goes`](Self::batch_goes) after each step: no token without its live hand-over, and no such hand-over
    /// without its token. A player's or a hull's hand-over commits in the directory and has no token.
    ///
    /// Example: a crate is between System 7 and the galaxy, so this list holds its hand-over. When the galaxy holds the
    /// crate and System 7 retired its copy, the list is empty.
    #[must_use]
    pub fn decided_batches(&self) -> Vec<(BatchId, Fence)> {
        self.sagas
            .iter()
            .filter_map(|(transfer, live)| match live.state {
                SagaState::BatchHandoff { new_fence, .. } => Some((BatchId(*transfer), new_fence)),
                _ => None,
            })
            .collect()
    }

    /// The MONOTONIC go-token write count (D-7c G-TIER observable): how many `BatchGo`s have been
    /// recorded, regardless of how many collapsed onto the same `BatchId`. The gate
    /// asserts this equals the distinct-batch count (NOT the item count) — the proof the orchestrator
    /// write rate scales with batch count, never burst size.
    #[must_use]
    pub fn batch_go_writes(&self) -> u64 {
        self.batch_go_writes
    }

    /// D-7d — the count of dead-SOURCE self-promote resolutions (the dest was self-promoted from the
    /// go-token after the source died mid-handoff). 0 on every healthy run; `> 0` proves a SOURCE-kill
    /// cell's resolution fired (anti-vacuity for `BatchCommittedAt`).
    #[must_use]
    pub fn source_unreachable_resolutions(&self) -> u64 {
        self.source_unreachable_resolutions
    }

    /// D-7d — the count of dead-DEST abandon resolutions (the source's retained copy was dropped as an
    /// accounted loss after the dest died mid-handoff). 0 on every healthy run; `> 0` proves a DEST-kill
    /// cell's resolution fired (anti-vacuity for `BatchDroppedWithinBudget`).
    #[must_use]
    pub fn dest_unreachable_resolutions(&self) -> u64 {
        self.dest_unreachable_resolutions
    }

    /// R-6d3c — the count of dead-SOURCE PRE-adopt resolutions (`AwaitAdopt` +
    /// `SourceUnreachablePreAdopt`): the batch was counted lost + discarded-to-dest (NOT self-promoted).
    /// 0 on every healthy run and on a RESTART recovery; `> 0` proves the never-restart cell's resolution
    /// fired (anti-vacuity for the accounted-loss-on-detection).
    #[must_use]
    pub fn batch_lost_source_crash(&self) -> u64 {
        self.batch_lost_source_crash
    }

    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-9) — the deadlines at which a loose hand-over's source was
    /// silent and nobody knew that it can hold no copy. 0 on every run where no computer is cut off.
    #[must_use]
    pub fn source_silent_deadlines(&self) -> u64 {
        self.source_silent_deadlines
    }

    /// ★ F8-16c (rule C-4) — how often a loose thing's hand-over went on with its realm's next computer. 0 on every run where no
    /// realm changes its computer.
    #[must_use]
    pub fn hand_overs_followed(&self) -> u64 {
        self.hand_overs_followed
    }

    /// ★ F8-16c (rule B-9) — the loose requests that started nothing, because their sender does not hold the realm that they
    /// name at the fence that they name.
    #[must_use]
    pub fn transient_request_unattested(&self) -> u64 {
        self.transient_request_unattested
    }

    /// ★ F8-16c (rule B-9) — the loose requests that got no grant while an older copy of their thing can still stand where
    /// they go.
    #[must_use]
    pub fn transient_request_waits(&self) -> u64 {
        self.transient_request_waits
    }

    /// ★ F6-2 (ruling PH56) — the count of hand-overs that the end of their session ended at a deadline. 0 on every run
    /// where each client stays to the end of its hand-over; `> 0` proves that a log-out cell's end fired.
    #[must_use]
    pub fn sessions_ended(&self) -> u64 {
        self.sessions_ended
    }

    /// D-3 anti-vacuity: total `NodeUnreachable` notices observed (the CSCALE-1 flap cell asserts `> 0`,
    /// so the blip genuinely exercised the path the old insert-only code would have abandoned on).
    #[must_use]
    pub fn liveness_notices(&self) -> u64 {
        self.liveness_notices
    }

    /// R-4d M3 orchestrator-side shed observable: total `Inbound::SendShed` notices seen. 0 on a healthy
    /// run; `> 0` = a lane hit its retry cap or an oversize frame was refused (cross-reference the mesh
    /// `reliable_shed` counter). A shed NEVER accrues to the liveness tracker — the regression proof is
    /// that a burst of sheds toward a live peer leaves it un-confirmed-dead.
    #[must_use]
    pub fn sends_shed(&self) -> u64 {
        self.sends_shed
    }

    /// The peer-reset notices seen (see the field). 0 on a run where no peer restarts.
    #[must_use]
    pub fn peer_resets(&self) -> u64 {
        self.peer_resets
    }

    /// Slice 3f-B — durable crossing sagas STARTED from a resolved `CrossingRequest` (subject, dest-realm,
    /// and session all in the directory). Monotonic; a redelivered request for a live crossing does not
    /// re-count (the `contains_key`/`lock_transfer` guard absorbs it).
    /// The ruler switch, slice 1 — exterior sagas started.
    #[must_use]
    pub fn exterior_crossings_started(&self) -> u64 {
        self.exterior_crossings_started
    }

    /// The ruler switch, slice 1 — exterior requests dropped because the sender does not hold the key.
    #[must_use]
    pub fn exterior_request_unattested(&self) -> u64 {
        self.exterior_request_unattested
    }

    #[must_use]
    pub fn crossings_started(&self) -> u64 {
        self.crossings_started
    }

    /// Slice 3f-D (Mechanism Y) — the number of durable crossing-abort replies STAGED and awaiting a source
    /// `CrossingAbortedAck` (the persisted latch-clear obligations). Bumps at the pre-CAS abort tombstone
    /// (`commit_result`), drops when the source acks (or a dead-source ownership reap in `scan_deadlines`).
    /// The 3g abort/crash-leg observable: `>= 1` mid-flight proves the Mechanism-Y path ran (a non-crossing
    /// abort stages NOTHING); `== 0` after the ack proves the round-trip reaped it; restored from the WAL by
    /// `rehydrate` so a `>= 1` immediately post-restart proves the entry rode the store, not RAM survival.
    #[must_use]
    pub fn pending_abort_replies_len(&self) -> usize {
        self.pending_abort_replies.len()
    }

    /// Slice 3f-B — durable `CrossingRequest`s the subject was known for but the dest-realm OR session head
    /// was unresolved (no saga started this tick). The drop is source-healed (D-WORLD-2): the source's
    /// armed ttl re-drive re-presents the SAME request a budgeted number of times, then aborts LOCALLY
    /// (its latch clears; the entity's next crossing fires) — so a persistent count here is an
    /// unhosted/unresolvable realm being retried, never a permanent strand.
    #[must_use]
    pub fn crossing_unresolved(&self) -> u64 {
        self.crossing_unresolved
    }

    /// ★ F1 (the step 1 plan's §3.37 item 4): crossing requests refused because the destination realm's owner is
    /// latched dead. A run of these is a dead destination's realm being asked for until it comes back.
    #[must_use]
    pub fn crossing_dest_dead(&self) -> u64 {
        self.crossing_dest_dead
    }

    /// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): `PromoteAck`s from a node that is not their saga's promoter.
    /// They moved nothing.
    #[must_use]
    pub fn promote_acks_foreign(&self) -> u64 {
        self.promote_acks_foreign
    }

    /// ★ F8-11 (ruling PH80; the step 1 plan's §3.110 part A (b)): `DemoteAck`s from a node that is not their saga's
    /// demoter. They moved nothing.
    #[must_use]
    pub fn demote_acks_foreign(&self) -> u64 {
        self.demote_acks_foreign
    }

    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-4): the gateway's words about the picture of a computer that has
    /// not the realm of the player's place. They moved nothing.
    #[must_use]
    pub fn deliveries_foreign(&self) -> u64 {
        self.deliveries_foreign
    }

    /// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (c)): the answers "no copy" to a durable promote that armed
    /// their hand-over's run.
    #[must_use]
    pub fn promote_no_copy_answers(&self) -> u64 {
        self.promote_no_copy_answers
    }

    /// ★ F7-1: the hand-overs that a run of "no copy" answers re-homed to the realm of the thing's flushed place.
    #[must_use]
    pub fn promote_no_copy_rehomes(&self) -> u64 {
        self.promote_no_copy_rehomes
    }

    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-11): the marks of lost things that went because their thing
    /// was not lost.
    #[must_use]
    pub fn standing_rehomes_ended(&self) -> u64 {
        self.standing_rehomes_ended
    }

    /// ★ F7-1 PART (d) (ruling PH60; the step 1 plan's §3.90 item 3 (d)): the hand-overs that a later commit of their
    /// thing overtook, ended at a deadline.
    #[must_use]
    pub fn hand_overs_overtaken(&self) -> u64 {
        self.hand_overs_overtaken
    }

    /// ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): the source's refusals of a flush that cancelled
    /// their saga in `Freezing`.
    #[must_use]
    pub fn flush_refusals(&self) -> u64 {
        self.flush_refusals
    }

    /// ★ F6-3: refusals of a flush that moved nothing (a foreign sender, another state, or no live saga).
    #[must_use]
    pub fn flush_refusals_foreign(&self) -> u64 {
        self.flush_refusals_foreign
    }

    /// ★ F8-10 (ruling PH79; the step 1 plan's §3.109 part (b)): the destinations' refusals of a loose thing's batch
    /// that moved their saga to `KeepAtSource`.
    #[must_use]
    pub fn transient_refusals(&self) -> u64 {
        self.transient_refusals
    }

    /// ★ F8-10: refusals of a batch that moved nothing (a foreign sender, another phase, or no live saga).
    #[must_use]
    pub fn transient_refusals_foreign(&self) -> u64 {
        self.transient_refusals_foreign
    }

    /// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (b)): the heads of lapsed `Session` rows sent to holders that
    /// are not latched dead.
    #[must_use]
    pub fn session_rows_probed(&self) -> u64 {
        self.session_rows_probed
    }

    /// ★ Slice 2's part 2d (the step 1 plan's §3.68 item 5): crossing requests refused because their subject's head is
    /// newer than their fence: late copies of finished crossings.
    #[must_use]
    pub fn crossing_request_late(&self) -> u64 {
        self.crossing_request_late
    }

    /// ★ F8-16c (the step 1 plan's §3.125, rule B-10): crossing requests that came again behind the abort of their hand-over,
    /// before their source acknowledged it: they start nothing.
    #[must_use]
    pub fn crossing_request_over(&self) -> u64 {
        self.crossing_request_over
    }

    /// Slice 3f-B — durable `CrossingRequest`s whose subject had no directory owner (authority already
    /// moved/revoked); a counted drop with no reply target.
    #[must_use]
    pub fn crossing_subject_gone(&self) -> u64 {
        self.crossing_subject_gone
    }

    /// Slice 3f-C — transient `TransientCrossingGrant`s emitted for a resolved dest realm.
    #[must_use]
    pub fn transient_crossings_granted(&self) -> u64 {
        self.transient_crossings_granted
    }

    /// Slice 3f-C — transient `TransientCrossingRequest`s dropped because the dest realm was unresolved.
    #[must_use]
    pub fn transient_dest_unresolved(&self) -> u64 {
        self.transient_dest_unresolved
    }
}
