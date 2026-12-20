//! DEAD OR MERELY SLOW: the discriminator, and the reaper that may act on it.
//!
//! Owns: the per-peer evidence ledger (consecutive unreachable notices, cleared by any success) and
//! the AND-gate that decides whether a directory record may be reaped — a lease that lapsed AND a
//! peer confirmed dead AND the post-restart freeze elapsed AND no live saga still holds the subject.
//!
//! Does NOT own: the timing budget. Every window here comes from the tuning struct, because the
//! ordering that prevents split-brain — a holder self-fences strictly before anyone may reassign —
//! is a relationship between budgets, not a property of any one of them.

use super::{PendingReHome, SagaRuntimeRes};
use vd_core::{Fence, NodeId, UniverseTick};
use vd_sim::directory::DirectoryCore;
use vd_sim::saga::LivenessTuning;
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

/// D-3 dead-vs-slow EVIDENCE for one peer: how many CONSECUTIVE `NodeUnreachable` notices (no
/// intervening successful inbound) have been observed toward it, and when the run STARTED — the
/// abort-budget anchor, PRESERVED across the run (never re-armed per notice, unlike the saga's `since`).
#[derive(Clone, Copy, Debug)]
struct UnreachEvidence {
    consecutive: u32,
    first_unreachable_tick: UniverseTick,
    /// D-3 Strong-AND MONOTONE latch WITH ITS ANCHOR: `Some(F)` from the moment `consecutive` first reaches
    /// `n_consecutive_unreachable`, where F is the first notice of the run that reached it; held across the later
    /// window RESETS (the redial backoff spaces late notices past the window, so a fresh run never stands long).
    /// Cleared only by `record_ack` removing the whole entry. `should_reap` gates on the latch at `lease_expires +
    /// max`. ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): the anchor F is the earliest tick from which the
    /// node sent nothing more (each inbound removes the entry), so a hand-over's dead-shard rule acts only past
    /// `F + reassign horizon` ([`LivenessTracker::past_reassign_horizon`]).
    latched_since: Option<UniverseTick>,
}

/// D-3 the dead-vs-slow discriminator (the CSCALE-1 cure). Replaces the insert-only / never-cleared
/// `dead_participants` set: a peer is CONFIRMED dead only after `n_consecutive_unreachable`
/// `NodeUnreachable` notices within `unreachable_window_ticks` with NO intervening successful inbound —
/// so a single recoverable blip toward a HEALTHY peer never confirms it dead, and a recovered peer
/// un-marks itself on its next inbound (clear-on-ack). RAM-only: rebuilt EMPTY on rehydrate (the D-6
/// freeze — a restarted orchestrator confirms nobody dead until fresh post-restart notices re-accrue,
/// so an orchestrator outage never mass-orphans). The default tuning (`n == 1`) is kill-equivalent.
#[derive(Default)]
pub(crate) struct LivenessTracker {
    seen: std::collections::BTreeMap<NodeId, UnreachEvidence>,
    tuning: LivenessTuning,
}

impl LivenessTracker {
    pub(crate) fn new(tuning: LivenessTuning) -> LivenessTracker {
        LivenessTracker {
            seen: std::collections::BTreeMap::new(),
            tuning,
        }
    }

    /// A `NodeUnreachable` toward `node` at `now`: EXTEND its consecutive run, or START a fresh run if
    /// the window since the run's first notice has elapsed (a stale run is not evidence of a live death).
    pub(crate) fn record_unreachable(&mut self, node: NodeId, now: UniverseTick) {
        let ev = self.seen.entry(node).or_insert(UnreachEvidence {
            consecutive: 0,
            first_unreachable_tick: now,
            latched_since: None,
        });
        if now.0.saturating_sub(ev.first_unreachable_tick.0) > self.tuning.unreachable_window_ticks
        {
            // A stale run RESETS its consecutive count + anchor — but the `latched_since` MONOTONE latch and
            // its anchor are deliberately PRESERVED (only `record_ack` clears them): the redial backoff makes
            // late notices arrive past the window, so an ongoing partition resets its run repeatedly, yet a
            // peer that once reached `n` stays latched dead, anchored at its first latching run's first notice.
            ev.consecutive = 1;
            ev.first_unreachable_tick = now;
        } else {
            ev.consecutive = ev.consecutive.saturating_add(1);
        }
        if ev.consecutive >= self.tuning.n_consecutive_unreachable {
            // ★ F8-1: the FIRST latching run's anchor stays (a later run that reaches `n` again keeps it).
            let _ = ev.latched_since.get_or_insert(ev.first_unreachable_tick);
        }
    }

    /// ANY successful inbound from `node`: it is alive — clear its evidence, INCLUDING the monotone latch
    /// (the whole entry is removed; idempotent). The clear-on-ack that makes a recoverable blip non-fatal
    /// and un-latches a peer that came back.
    pub(crate) fn record_ack(&mut self, node: NodeId) {
        self.seen.remove(&node);
    }

    /// D-3 Strong-AND: is `node` PERSISTENTLY confirmed dead — the MONOTONE latch (set the first tick its
    /// consecutive run reached `n`, held across window resets until a live inbound clears the whole entry). The
    /// latch survives to `should_reap`'s `lease_expires + max` reassign horizon, so the ttl+max split-brain deadline
    /// is never defeated by a stale evidence run. RAM-only ⇒ empty on rehydrate (the D-6 mass-orphan freeze holds: a
    /// restarted orchestrator latches nobody until fresh post-restart notices re-accrue). No freshness/`now` term —
    /// the latch IS the persistence; the reassign-timing gate lives in `should_reap` and, for a hand-over's
    /// dead-shard rules, in [`past_reassign_horizon`](LivenessTracker::past_reassign_horizon). ★ F8-1 (ruling PH59;
    /// the step 1 plan's §3.89): the only death that any rule reads (the freshness-gated pulse is gone: with the
    /// shipped re-dials it ended about 7 ticks after the latch, so a rule that needed it through a budget never
    /// acted, N9).
    pub(crate) fn is_latched_dead(&self, node: NodeId) -> bool {
        self.latched_since(node).is_some()
    }

    /// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): THE ANCHOR OF `node`'s LATCHED DEATH — the first notice
    /// of the run that set the latch, or `None` where `node` is not latched dead. Every inbound of `node` came at or
    /// before it.
    pub(crate) fn latched_since(&self, node: NodeId) -> Option<UniverseTick> {
        self.seen.get(&node).and_then(|ev| ev.latched_since)
    }

    /// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): whether `now` is STRICTLY past D-3's reassign horizon of
    /// `node`'s latched death — `now > F + horizon`, where F is [`latched_since`](LivenessTracker::latched_since), as
    /// the reaper's strict `now > lease_expires + max`. `false` where `node` is not latched dead.
    ///
    /// **Example.** The galaxy's shard dies; the first notice comes at tick 1 007 and the latch at tick 1 031. With
    /// the rigs' horizon of 140 ticks the rules may act from tick 1 148.
    pub(crate) fn past_reassign_horizon(
        &self,
        node: NodeId,
        now: UniverseTick,
        horizon: u64,
    ) -> bool {
        self.latched_since(node)
            .is_some_and(|since| now.0 > since.0.saturating_add(horizon))
    }

    /// ★ F8-2 PART (c) (ruling PH61; the step 1 plan's §3.91 item 3 (c)): THE LAUNCHER'S WORD IS A DEATH. Where the
    /// launcher states `node` retired (`retired`: it minted `node`, and `node` runs no more, so it never sends again) and
    /// no latch stands, latch `node` dead with its anchor at `now`, as if a run of notices had latched it at `now`. A
    /// latch that stands keeps its anchor. A word that was wrong is cleared by the node's next message
    /// ([`record_ack`](LivenessTracker::record_ack)), as each latch is.
    ///
    /// **Example.** The orchestrator starts again after the cloud's pod went down, and the galaxy's computer died with
    /// that pod. No message goes to it, so no notice comes. At the next deadline of a hand-over that names it, the
    /// launcher's word latches it, and from then the hand-over's dead-shard rules act on it.
    pub(crate) fn latch_retired(&mut self, node: NodeId, now: UniverseTick, retired: bool) {
        if retired {
            let evidence = self.seen.entry(node).or_insert(UnreachEvidence {
                consecutive: 0,
                first_unreachable_tick: now,
                latched_since: None,
            });
            let _ = evidence.latched_since.get_or_insert(now);
        }
    }

    /// Re-tune the discriminator (the prod config path sets it via `with_tunings`; a test scenario that
    /// needs a specific confirmation margin — e.g. the CSCALE-1 flap cells at `n = 3` — sets it here).
    pub(crate) fn set_tuning(&mut self, tuning: LivenessTuning) {
        self.tuning = tuning;
    }
}

/// D-3 Slice 4 + Strong-AND split-brain fix: the CAP AND-gate deciding if a directory record may be REAPED.
/// All THREE must hold (never OR): (1) the post-restart quiesce window has elapsed (a rebuilt orchestrator
/// does not reap until its liveness evidence has had time to re-accrue); (2) `now` is past the SPLIT-BRAIN
/// DEADLINE `lease_expires + max_self_fence_grace_ticks` — the upper bound (across the two clock domains,
/// sized by [`THETA_MAX`](vd_sim::directory::THETA_MAX) so it dominates a CPU-throttled holder's self-fence)
/// on WHEN a partitioned holder has provably hard-stopped its own authority. This subsumes the lapse gate
/// (a live lease has `lease_expires >= now`) and is the CORE FIX: the old gate reaped at `lease_expires`
/// (=ttl), while a holder self-fences at `grace > ttl` — a verified ~ttl→grace two-holder split-brain
/// window. Reaping only at ttl+max means the holder is PROVABLY self-fenced first (zero zombie window).
/// (3) the owner is PERSISTENTLY confirmed dead — [`is_latched_dead`](LivenessTracker::is_latched_dead), the
/// MONOTONE latch (never a freshness-gated pulse, which would expire far before ttl+max once the redial
/// backoff spaces notices past the window). The evidence gate that (a) never reaps a slow-but-
/// alive holder and (b) realizes the binding CAP choice: the RAM tracker is empty on rehydrate ⇒ nobody
/// latched ⇒ an orchestrator outage FREEZES recovery, NEVER mass-orphans. Three monomorphic `if`s (HR5; no
/// short-circuit `&&`); each corner is covered.
///
/// The third leg is widened by THE LAUNCHER'S OWN TRUTH
/// (2026-09-06): a holder is dead when the latch says so OR when the launcher that minted it says
/// it is retired (minted here, no longer live — a shard that died with its pod, which nobody ever
/// sends to, so the latch never fires). MEASURED in k3d: leases nine thousand ticks past expiry still
/// listed their dead holders. The timing legs stand untouched (the quiesce window, the split-brain
/// deadline), so a slow-but-alive holder is still never reaped, and a static shard nobody minted
/// still needs the latch — the CAP choice is unchanged. Bitwise `|`: both operands covered (HR5).
#[must_use]
pub(crate) fn should_reap_with(
    record: &OwnerRecord,
    now: UniverseTick,
    liveness: &LivenessTracker,
    quiesced_until: UniverseTick,
    max_self_fence_grace_ticks: u64,
    retired: &dyn Fn(NodeId) -> bool,
) -> bool {
    if now.0 < quiesced_until.0 {
        return false;
    }
    let reassign_after = record
        .lease_expires
        .0
        .saturating_add(max_self_fence_grace_ticks);
    if now.0 <= reassign_after {
        return false;
    }
    let node = record.authority.node();
    if !(liveness.is_latched_dead(node) | retired(node)) {
        return false;
    }
    true
}

/// D-3 Slice 4 + D-37 Slice 3: the orchestrator expiry REAPER. Once per `reaper_interval_ticks` (re-armed
/// via `last_reap_tick`, never per tick — an O(directory) sweep), resolve every lapsed-AND-confirmed-dead
/// lease, fanned out by key family:
/// - **`Session`** → FULLY REVOKE (the client reconnects via its ResumeTicket — a well-defined path).
/// - **`Entity` (UNLOCKED)** → enqueue a STANDING re-home (D-37 Slice 3): recovered onto a live shard via
///   [`process_rehome_starts`], NOT revoked — revoking would `HeldNowhere`-strand the entity. A LOCKED
///   `Entity` (a saga already owns the key, e.g. an in-flight CELL-1/2 re-home) is LEFT to that saga.
/// - **`Realm`/`Ship`** → LEFT (the durable Realm/Ship re-home is owed Slice 4; the dead realm is the honest
///   `RealmHeldNowhere` residual — revoking a player's ship realm would freeze the ship forever).
///
/// Collect-then-act (the immutable `entries()` borrow ends before the `revoke`/`pending_rehome` mutations).
/// INERT when `reaper_interval_ticks == 0` (the pre-D-3 default). Runs INSIDE the D-6 group-commit barrier
/// (before the directory reconcile, and immediately before `process_rehome_starts`) so a revoke / a locked +
/// armed re-home is captured by the same tick's reconcile + commit (durable — never resurrects on a kill-9).
///
/// A standing re-home of an `Entity` key also asks whether a LIVE hand-over already owns the key's recovery, not just
/// `record.in_transfer`: `commit_cas` CLEARS `in_transfer` at the commit point while a POST-commit
/// `Promoting`/`ReHoming` saga lives on (it re-homes a dead committed owner via `scan_deadlines`), so a dead-owner key
/// can be UNLOCKED yet still owned by an in-flight saga. Without this check the reaper would arm a SECOND re-home on
/// that key — a double recovery-arm that steals the lock and leaks a parked saga (audit `wf_3b9eb7f0`). This makes
/// "one re-home arm per key" an ENFORCED invariant (the in_transfer lock alone does not, post-commit). ★ F8-2 (ruling
/// PH61; the step 1 plan's §3.91 item 3 (b)): the question is one lookup in the index of the live hand-overs by their
/// thing ([`LiveSagas::owns`](super::LiveSagas::owns)), never a walk over every live hand-over for each key.
///
/// ★ F7-6, THE DIRECTORY ASKS ABOUT A ROW THAT ITS HOLDER STOPPED RENEWING (ruling PH71; the step 1 plan's §3.101 item 3
/// (b)): in the same pass, a `Session` row past the quiesce and past its reassign deadline whose holder is NOT latched
/// dead and NOT retired gets its head sent to its holder once in each reassign horizon ([`probe_due`]), counted by
/// `session_rows_probed`. A live holder answers by its own state (a gateway releases a row that it does not hold); a dead
/// holder that no beat reaches is latched by the probe's own held message, and a later sweep reaps the row.
pub(crate) fn reap_lapsed_leases(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    now: UniverseTick,
    retired: &dyn Fn(NodeId) -> bool,
    outbox: &mut vd_sim::runtime::OutboundBox,
) {
    let interval = dir.tuning().reaper_interval_ticks;
    if (interval == 0) | (now.0.saturating_sub(runtime.last_reap_tick.0) < interval) {
        return;
    }
    runtime.last_reap_tick = now;
    let quiesced_until = runtime.liveness_quiesced_until;
    // The split-brain reassign deadline term (D-3 Strong-AND): `should_reap` reaps only PAST
    // `lease_expires + max_self_fence_grace_ticks`, so a partitioned holder has provably self-fenced first.
    let max_grace = dir.tuning().max_self_fence_grace_ticks;
    // ★ F7-6 (§3.101 item 3 (b)): the reassign horizon, the period of the probe of a lapsed row of a live holder.
    let horizon = dir
        .tuning()
        .lease_ttl_ticks
        .saturating_add(max_grace)
        .max(1);
    // ONE pass over the past-deadline-AND-latched-dead leases; collect per family, then act.
    let mut to_revoke: Vec<(DirectoryKey, Fence)> = Vec::new();
    let mut to_rehome: Vec<PendingReHome> = Vec::new();
    let mut to_probe: Vec<(NodeId, DirectoryKey)> = Vec::new();
    for (key, record) in dir.entries() {
        if !should_reap_with(
            record,
            now,
            &runtime.liveness,
            quiesced_until,
            max_grace,
            retired,
        ) {
            // ★ F7-6: a lapsed `Session` row of a holder that nothing says is dead, once a horizon. Past the quiesce and
            // past the reassign deadline, `should_reap_with` keeps a row only where its holder is neither latched dead
            // nor retired, so this branch does not ask the holder's liveness again.
            if probe_due(key, record, now, max_grace, horizon, interval)
                & (now.0 >= quiesced_until.0)
            {
                to_probe.push((record.authority.node(), *key));
            }
            continue;
        }
        match key {
            DirectoryKey::Session(_) => to_revoke.push((*key, record.fence)),
            // Standing re-home a dead-owner Entity ONLY when it is BOTH unlocked AND has no live saga: a
            // post-commit `Promoting` saga's key is UNLOCKED (commit_cas cleared the lock) yet still owned
            // by that in-flight saga (which re-homes it itself) — arming a second re-home here would
            // double-arm + leak. Bitwise `&` (HR5: both predicates always evaluated, no short-circuit gap).
            DirectoryKey::Entity(_) if record.in_transfer.is_none() & !runtime.sagas.owns(*key) => {
                to_rehome.push(PendingReHome {
                    subject: *key,
                    dead_owner: record.authority.node(),
                    prev_fence: record.fence,
                });
            }
            // A LOCKED Entity, an Entity a live saga still owns, a Realm, or a Ship → left for the owning
            // saga / Slice 4 (never double-armed).
            DirectoryKey::Entity(_) | DirectoryKey::Realm(_) | DirectoryKey::Ship(_) => {}
        }
    }
    for (key, fence) in to_revoke {
        let _ = dir.revoke(key, fence);
    }
    runtime.pending_rehome.extend(to_rehome);
    runtime.session_rows_probed += to_probe.len() as u64;
    for (holder, key) in to_probe {
        super::push_head(holder, key, dir, outbox);
    }
}

/// ★ F7-6 (ruling PH71; the step 1 plan's §3.101 item 3 (b)): whether the sweep at `now` sends the head of `key` to its
/// holder, by the row alone: a `Session` row past its reassign deadline (`lease_expires + max_grace`), at the one sweep
/// in each reassign horizon (`horizon` ticks) that falls first after the deadline: `(now − deadline − 1) mod horizon <
/// interval`, the sweeps being `interval` ticks apart. No state is kept: the row's own deadline decides the sweep. The
/// caller adds the quiesce; the holder's liveness is `should_reap_with`'s. One branch, so the remainder is computed only
/// for a lapsed `Session` row and never for the directory's other rows (HR5: G-PROBE covers both arms).
///
/// **Example.** With a lease of 40 ticks, a max grace of 100 and a sweep each 4 ticks, a row whose lease ran out at the
/// tick 40 is probed at the sweeps 144, 284, 424 and so on.
#[must_use]
pub(crate) fn probe_due(
    key: &DirectoryKey,
    record: &OwnerRecord,
    now: UniverseTick,
    max_grace: u64,
    horizon: u64,
    interval: u64,
) -> bool {
    let deadline = record.lease_expires.0.saturating_add(max_grace);
    if !matches!(key, DirectoryKey::Session(_)) | (now.0 <= deadline) {
        return false;
    }
    (now.0 - deadline - 1) % horizon < interval
}
