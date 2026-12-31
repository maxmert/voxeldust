//! The in-memory Authority Directory core: ONE fenced, single-writer answer to
//! "who owns key X" (`docs/design/transfer_protocol.md` §4; the P3 redb backing
//! swaps in behind this same core via the Store seam — records never reshape).
//!
//! Binding semantics (fence rules 1–5):
//! - The fence CAS is the ONLY commit point; COMMIT and ABORT race on the same
//!   expected fence — the winner bumps it, the loser observes `Lost` and no-ops.
//! - Grants are idempotent BY FENCE: re-granting the same (key, owner, fence) is a
//!   success no-op; a different owner at a stale-or-equal fence is rejected with the
//!   current record (the caller compares — hints never decide authority).
//! - `in_transfer` is ENFORCED: a key locked by a saga refuses concurrent grants
//!   and revokes until commit/abort clears it.

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId, TickId, TransferId, UniverseTick};
use vd_wire::seams::directory::{AuthorityRef, CasOutcome, DirectoryKey, OwnerRecord};

use crate::runtime::{ClockSample, LeaseClock};

/// Directory-side operational parameters (ONE reviewed struct — never inline
/// literals at use sites). The D-3 lease-liveness knobs default INERT (renew/reaper
/// intervals 0 = no heartbeat / no sweep, exactly like `realm_recheck_interval == 0`)
/// so a default-tuned cluster behaves identically to pre-D-3; production sets them from env.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DirectoryTuning {
    /// Soft lease length granted on every grant/renewal, in universe ticks.
    pub lease_ttl_ticks: u64,
    /// How often (in the holder's LOCAL ticks) an authority holder re-sends `LeaseRenew`.
    /// `0` = INERT (no heartbeat producer fires). Prod ≈ `lease_ttl_ticks / 4`.
    pub lease_renew_interval_ticks: u64,
    /// How many renew intervals must fit inside one TTL (the renewal safety margin: a lease
    /// survives losing `min_renews_before_lapse - 1` consecutive renewals). Used by `validate`.
    pub min_renews_before_lapse: u32,
    /// A holder whose lease provably lapsed THIS many LOCAL ticks ago hard-stops its own authority
    /// (self-fence-before-grant, D-3 Slice 5) — strictly BEFORE the orchestrator may reassign.
    pub self_fence_grace_ticks: u64,
    /// The orchestrator waits `lease_ttl_ticks + max_self_fence_grace_ticks` after a lapse before
    /// reassigning — the upper bound on a holder's self-fence, so no overlap (= no split-brain).
    pub max_self_fence_grace_ticks: u64,
    /// How often (universe ticks) the orchestrator sweeps for lapsed-AND-confirmed-dead leases.
    /// `0` = INERT (no reaper). Prod a small interval (the sweep is O(directory) like `scan_deadlines`).
    pub reaper_interval_ticks: u64,
    /// A FIXED post-restart freeze (universe ticks) after a rehydrate before the reaper may act —
    /// belt-and-suspenders atop the RAM-only liveness tracker (which is the real CAP freeze: an empty
    /// tracker confirms nobody dead until fresh post-restart `NodeUnreachable`s re-accrue). NOT
    /// downtime-proportional (the virtual clock cannot measure wall-time).
    pub recovery_grace_ticks: u64,
}

/// The CPU-throttle safety budget for the D-3 split-brain reassign ordering: the worst-case ratio of
/// wall-elapsed time to a holder's accrued LOCAL ticks (≥ 1; `2` = a holder pinned at half its nominal
/// tick rate by a k8s 50%-CPU cgroup for a whole reassign window). A throttled holder accrues its
/// `self_fence_grace_ticks` LOCAL ticks — hence self-fences — `THETA_MAX`× later in wall-clock than a
/// nominal one, while the (non-throttled) orchestrator's reassign deadline `lease_expires + max` counts
/// universe ticks. The safety inequality `THETA_MAX * grace < ttl + max` (enforced by
/// [`DirectoryTuning::validate`], consumed by `should_reap`) makes the orchestrator's reassign STRICTLY
/// outlast even the slowest admissible holder's self-fence, so a key is never granted while the old holder
/// still asserts authority (zero zombie window). A POLICY choice (a pod throttled worse than this for a
/// whole reassign window is mis-provisioned and k8s liveness-fails first); RATIFY against a throttled-pod
/// load test before locking. Deployment REQUIREMENT: the orchestrator pod runs at Guaranteed QoS (a CPU
/// reservation), so it is the non-throttled reference frame — if IT throttled it would reassign LATER in
/// wall-clock, which only WIDENS the margin.
///
/// ★ SINCE F8-16b (rule 8; the step 1 plan's §3.124) A HOLDER COUNTS THE PERIODS THAT PASSED
/// ([`ClockSample::own_time`]) and not its ticks, so a throttled holder stops in time too: in its next tick, before anything of the
/// picture leaves it. (Some words of that tick go out before it stops, and each of them carries the holder's old fence, so nobody
/// takes them.) The factor stays in the inequality: it is the room out of which the terms below are paid.
///
/// MARGIN BUDGET (★ RESTATED by F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5). The directory gives a key away
/// `ttl + max` ticks of the universe behind the last renewal at the soonest. The holder stops where that renewal is `grace + 1`
/// periods ago by its lease clock ([`LeaseClock`]), which is never behind the universe while the orchestrator runs. At 20 ticks a second that
/// is 140 against 61, so 79 ticks stay, and at 50 it is 350 against 151. (Before, the holder counted from the ARRIVAL of the answer:
/// later by up to a renew interval, or by as much as the answer waited in a line.) They pay for THE RESERVE OF THE UNIVERSE'S CLOCK: an
/// orchestrator that starts again right behind the last renewal goes ahead by one window of its reserve at most (57 ticks at 20 a
/// second), so its horizon comes sooner by that, and in a cut no word tells the holder. 22 ticks stay, a little over a second. (It gives
/// nothing away for `recovery_grace_ticks` behind its start either.)
///
/// They do not pay for A MACHINE THAT STOOD, its own clock with it, for longer than they last: it hears of it from the first new word of the
/// universe's clock ([`LeaseClock::stood`]), a way there and back behind its wake. What it says until then carries its old fence.
///
/// RATIFY the wall-clock budget WITH `THETA_MAX` against the throttled-pod load test; if a
/// deployment tightens `max` toward `THETA_MAX*grace`, promote the tight bound into `validate` (it is not
/// enforced today — the shipped derivation satisfies it by construction; see DEFERRED.md).
pub const THETA_MAX: u64 = 2;

/// `x` floored at 1 — a `const fn` max (`Ord::max` is not const-callable) used by [`DirectoryTuning::cloud`]
/// so a low `tick_hz` never collapses a per-second cadence knob (`hz/2`, `hz/5`) to 0, which the cloud
/// profile would otherwise reject as inert D-3.
const fn floor1(x: u64) -> u64 {
    if x == 0 { 1 } else { x }
}

/// A mis-tuned [`DirectoryTuning`] — rejected LOUD at boot (the bin calls `validate` after env read),
/// never a silent lease-liveness misconfiguration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DirectoryTuningError {
    #[error(
        "lease renewal is too sparse: lease_renew_interval_ticks ({interval}) * \
         min_renews_before_lapse ({renews}) = {product} must be <= lease_ttl_ticks ({ttl}) so a \
         lease survives losing renewals (a renewal heartbeat that cannot fit the TTL lapses a live holder)"
    )]
    RenewTooSparse {
        interval: u64,
        renews: u32,
        product: u64,
        ttl: u64,
    },
    #[error(
        "self_fence_grace_ticks ({grace}) must be > lease_ttl_ticks ({ttl}): a holder must keep \
         authority through its whole lease and only self-fence AFTER it provably lapsed"
    )]
    SelfFenceWithinTtl { ttl: u64, grace: u64 },
    #[error(
        "THETA_MAX ({theta}) * self_fence_grace_ticks ({grace}) must be < lease_ttl_ticks ({ttl}) + \
         max_self_fence_grace_ticks ({max}): the orchestrator reassigns a lapsed key only PAST \
         lease_expires + max (universe ticks), so that deadline must STRICTLY outlast even the slowest \
         admissible (THETA_MAX-throttled) holder's self-fence (grace LOCAL ticks ⇒ grace*THETA_MAX \
         wall-clock) — else the orchestrator could grant the key while the old holder still asserts \
         authority (a two-holder split-brain). Grow max_self_fence_grace_ticks or shrink the grace/ttl."
    )]
    SelfFenceRacesReassign {
        ttl: u64,
        grace: u64,
        max: u64,
        theta: u64,
    },
}

impl Default for DirectoryTuning {
    fn default() -> DirectoryTuning {
        DirectoryTuning {
            lease_ttl_ticks: 100,
            lease_renew_interval_ticks: 0,
            min_renews_before_lapse: 4,
            self_fence_grace_ticks: 150,
            max_self_fence_grace_ticks: 50,
            reaper_interval_ticks: 0,
            recovery_grace_ticks: 200,
        }
    }
}

impl DirectoryTuning {
    /// The CLOUD lease-liveness set (cloud-ready k3d Slice 2) — a DERIVED coherent tuning keyed off `tick_hz`,
    /// so it is ONE function of the tick rate, never scattered literals (no-magic-numbers). Targets, all as
    /// wall-clock seconds × `tick_hz`: a partitioned owner keeps authority ≤ 2 s (`lease_ttl`), renews 4×/TTL
    /// (survives losing 3 renewals), self-fences ≈ 3 s after its last confirmed round-trip, the orchestrator's
    /// reassign-after slack is 1 s (`max`), the reaper sweeps 5×/s, recovery-grace is 4 s. Satisfies
    /// [`DirectoryTuning::validate`] (the ordering proof + the `const` assertion below).
    ///
    /// DISTINCT from [`Default`](DirectoryTuning::default), which stays INERT (`renew=0` ⇒ the whole D-3 system
    /// off) for dev/test/in-process rigs — the cloud profile SUPPLIES this ACTIVE set + rejects re-zeroing it
    /// (`vd_io_prod::boot::resolve_d3`), closing the "boots green with no split-brain protection" hole.
    ///
    /// The split-brain SAFETY MARGIN LIVES HERE, in `max_self_fence_grace_ticks`. `should_reap` reassigns a
    /// lapsed key only PAST `lease_expires + max` (universe ticks) — the load-bearing consumer of `+max`
    /// (it is NOT dead code / a mere witness). A partitioned holder self-fences `grace` LOCAL ticks after
    /// its last confirmation, i.e. up to `grace * THETA_MAX` wall-clock under a CPU throttle. Sizing
    /// `max = THETA_MAX*grace + M - ttl` (M ≥ 1 tick slack) makes `ttl + max > THETA_MAX*grace`, so the
    /// orchestrator's reassign STRICTLY outlasts the slowest admissible holder's self-fence — zero zombie
    /// window. @50Hz: grace=150, THETA_MAX=2, ttl=100, M=hz ⇒ max = 300+50-100 = 250 = 5·hz; reassign
    /// horizon ttl+max = 350 (7 s), margin (ttl+max) − THETA_MAX·grace = 50 (1 s). The evidence gate is a
    /// SEPARATE concern: `should_reap` also requires the peer be PERSISTENTLY confirmed dead
    /// (`LivenessTracker::is_latched_dead`, the monotone latch).
    ///
    /// `renew`/`reaper` floor at 1 (`.max(1)`) so a low `tick_hz` (`hz/2`, `hz/5`) never collapses a knob to
    /// 0 — which the cloud profile rejects as inert (`resolve_d3` InertD3). Coherence holds down to hz≈5
    /// (`renew*min ≤ ttl`); a lower hz fails `validate` LOUD at boot (never silent).
    #[must_use]
    pub const fn cloud(tick_hz: u32) -> DirectoryTuning {
        let hz = tick_hz as u64;
        DirectoryTuning {
            lease_ttl_ticks: 2 * hz,                    // T_ttl = 2 s
            lease_renew_interval_ticks: floor1(hz / 2), // ttl / 4 (floored ≥ 1)
            min_renews_before_lapse: 4,
            self_fence_grace_ticks: 3 * hz, // detect a partition ≈ 3 s
            // The split-brain budget: THETA_MAX*grace + M - ttl (M = hz slack) = 5*hz. ttl+max = 7*hz is the
            // `should_reap` reassign horizon; ttl+max > THETA_MAX*grace by hz (1 s) of positive margin.
            max_self_fence_grace_ticks: 5 * hz,
            reaper_interval_ticks: floor1(hz / 5), // ~5 sweeps/s (floored ≥ 1)
            recovery_grace_ticks: 4 * hz,          // 4 s post-restart quiesce
        }
    }
}

/// Compile-time proof that the derived cloud set satisfies every [`DirectoryTuning::validate`] ordering at
/// EVERY shipped tick rate `{10, 20, 50}` — a mis-derivation (esp. an integer-division floor collapsing a
/// knob, or the split-brain inequality slipping at some hz) fails the BUILD, not a test (mirrors the DRY
/// asserts in `vd-bins`). A PURE const block (const-evaluated, never codegen'd) so it adds no runtime region
/// to cover; the runtime `validate()` is additionally exercised for cloud() across tick rates (incl. the
/// low-hz `floor1` clamp) in the unit tests.
const _: () = {
    let hzs = [10u32, 20, 50];
    let mut i = 0;
    while i < hzs.len() {
        let c = DirectoryTuning::cloud(hzs[i]);
        assert!(
            c.lease_renew_interval_ticks * c.min_renews_before_lapse as u64 <= c.lease_ttl_ticks,
            "cloud renew cadence must fit the TTL (RenewTooSparse)"
        );
        assert!(
            c.self_fence_grace_ticks > c.lease_ttl_ticks,
            "cloud self-fence grace must exceed the TTL (SelfFenceWithinTtl)"
        );
        // The Strong-AND split-brain inequality: the reassign horizon (ttl+max) STRICTLY outlasts the slowest
        // admissible (THETA_MAX-throttled) holder's self-fence (THETA_MAX*grace).
        assert!(
            THETA_MAX * c.self_fence_grace_ticks < c.lease_ttl_ticks + c.max_self_fence_grace_ticks,
            "cloud reassign horizon must strictly outlast a THETA_MAX-throttled self-fence"
        );
        assert!(
            c.lease_renew_interval_ticks != 0 && c.reaper_interval_ticks != 0,
            "cloud D-3 knobs must never floor to 0 (inert)"
        );
        i += 1;
    }
};

impl DirectoryTuning {
    /// Reject a mis-tuned lease-liveness budget at boot. Enforces the binding ordering chain so the
    /// heartbeat keeps live leases alive AND a holder always self-fences before the orchestrator
    /// reassigns (the no-split-brain invariant). An INERT renew interval (`0`) skips the renewal
    /// margin check — there is no heartbeat to under-provision.
    ///
    /// # Errors
    /// [`DirectoryTuningError`] for a renewal too sparse to survive the TTL, a self-fence grace inside the
    /// TTL (too eager), or a `THETA_MAX`-throttled self-fence that RACES the orchestrator's `ttl+max`
    /// reassign deadline (`THETA_MAX*grace >= ttl+max` — a possible split-brain overlap).
    pub fn validate(&self) -> Result<(), DirectoryTuningError> {
        // ALL D-3 checks are gated on the heartbeat being ACTIVE (`lease_renew_interval_ticks != 0`):
        // when inert (renewal off — the pre-D-3 default, every existing in-process rig, and the dev
        // cluster) no lease is ever renewed, reaped, or self-fenced, so the ordering chain is vacuous and
        // a large `lease_ttl_ticks` with default graces is fine. The bitwise `&` keeps both operands
        // covered with no short-circuit branch (HR5, mirroring `SagaTuning::validate`'s `|`).
        let active = self.lease_renew_interval_ticks != 0;
        let product = self
            .lease_renew_interval_ticks
            .saturating_mul(self.min_renews_before_lapse as u64);
        if active & (product > self.lease_ttl_ticks) {
            return Err(DirectoryTuningError::RenewTooSparse {
                interval: self.lease_renew_interval_ticks,
                renews: self.min_renews_before_lapse,
                product,
                ttl: self.lease_ttl_ticks,
            });
        }
        if active & (self.self_fence_grace_ticks <= self.lease_ttl_ticks) {
            return Err(DirectoryTuningError::SelfFenceWithinTtl {
                ttl: self.lease_ttl_ticks,
                grace: self.self_fence_grace_ticks,
            });
        }
        // The Strong-AND split-brain ordering: `should_reap` reassigns a lapsed key only PAST
        // `lease_expires + max` (universe ticks); that deadline must STRICTLY outlast even the slowest
        // admissible (THETA_MAX-throttled) holder's self-fence (grace LOCAL ticks ⇒ grace*THETA_MAX
        // wall-clock). Saturating so a pathological huge grace/max can never wrap into a false pass.
        if active
            & (self.self_fence_grace_ticks.saturating_mul(THETA_MAX)
                >= self
                    .lease_ttl_ticks
                    .saturating_add(self.max_self_fence_grace_ticks))
        {
            return Err(DirectoryTuningError::SelfFenceRacesReassign {
                ttl: self.lease_ttl_ticks,
                grace: self.self_fence_grace_ticks,
                max: self.max_self_fence_grace_ticks,
                theta: THETA_MAX,
            });
        }
        Ok(())
    }

    /// ★ F8-1 (ruling PH59; the step 1 plan's §3.89 item 3): D-3's REASSIGN HORIZON of a death, in universe ticks —
    /// how long after the first notice of a node's latched death a hand-over waits before it gives that node's thing to
    /// another shard or drops it. Where the renewals are armed it is the reaper's own horizon, `lease_ttl +
    /// max_self_fence_grace`, which [`validate`](DirectoryTuning::validate) holds past a `THETA_MAX`-throttled holder's
    /// self-fence; where they are off (`lease_renew_interval_ticks == 0`) no holder renews or fences itself, and the
    /// horizon is 0. One branch, covered both ways by its gate (HR5).
    ///
    /// **Example.** The cloud set at 20 ticks a second: 40 + 100 = 140 ticks (7 s). A player's hand-over into a galaxy
    /// whose shard died re-homes the player only past those 140 ticks, when the galaxy's shard has fenced its realm.
    #[must_use]
    pub const fn reassign_horizon_ticks(&self) -> u64 {
        if self.lease_renew_interval_ticks == 0 {
            0
        } else {
            self.lease_ttl_ticks
                .saturating_add(self.max_self_fence_grace_ticks)
        }
    }
}

/// THE proactive self-fence predicate (D-3 Slice 5) — ONE source of truth for the split-brain-critical
/// fence-rule-4 timing, shared by EVERY authority holder (the shard's `Realm`, the gateway's `Session`),
/// so the two can never drift apart. A holder self-fences (hard-stops its own authority) iff ALL hold:
///
/// - `held` — it currently holds the lease (an unowned holder has nothing to fence);
/// - `grace != 0` — the proactive timer is ARMED (`0` = INERT, the pre-D-3 default and every legacy rig);
/// - `recheck != 0` — the round-trip CONFIRMATION channel exists (without periodic head re-reads there is
///   no `confirmed` tick to measure against, so the timer must stay inert — never fire on a config that
///   cannot observe its own liveness);
/// - `own_time - confirmed > grace` — the last round-trip confirmation is STALER than the grace, i.e.
///   the holder has been out of contact with the orchestrator longer than fence rule 4 permits. Saturating
///   so a (clock-skew) confirmation stamped in the future reads as zero staleness, never a panic.
///
/// `own_time` MUST be the partition-surviving time of the holder's own computer (it goes on regardless of
/// `ClockSync`); `confirmed` advances ONLY on a round-trip that affirmed ownership, so it freezes under a
/// partition while the time goes on. ★ A LEASE AGES BY THE TIME THAT PASSED (F8-16b, ruling PH83; the step 1 plan's §3.124
/// part A2, rule 8; an older gap that a reader found), and not by the ticks that its holder took: both are read on
/// [`crate::runtime::ClockSample::own_time`], which counts the periods of a hang too. **Example.** A planet's computer hangs
/// for ten seconds, and the orchestrator gives the planet to another one after seven. In its first tick behind the hang the
/// first computer knows that its lease is ten seconds old, and it holds nothing until it has asked. The split-brain-safe
/// sizing `lease_ttl < grace <= lease_ttl +
/// max_self_fence_grace` (the holder self-fences AFTER its lease lapses but BEFORE the orchestrator's
/// reassign window opens) is enforced by [`DirectoryTuning::validate`]. Branchless bitwise `&` (HR5): every
/// operand is one region with no short-circuit, so a single armed call covers them all and only the
/// caller's `if` carries the two-arm branch.
#[must_use]
pub fn lease_self_fence_due(
    held: bool,
    grace: u64,
    recheck: u64,
    own_time: TickId,
    confirmed: TickId,
) -> bool {
    held & (grace != 0) & (recheck != 0) & (own_time.0.saturating_sub(confirmed.0) > grace)
}

/// ★ HOW A HOLDER READS THE AGE OF ITS LEASE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5): the one function for each
/// holder, a shard for its realm and a gateway for its sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LeaseTerms {
    /// How long a lease lives behind a renewal, in ticks of the universe ([`DirectoryTuning::lease_ttl_ticks`]).
    pub ttl: u64,
    /// The time between two renewals ([`DirectoryTuning::lease_renew_interval_ticks`]). 0: nobody renews.
    pub renew: u64,
    /// For how long a holder goes on with no confirmation ([`DirectoryTuning::self_fence_grace_ticks`]). 0: it never stops.
    pub grace: u64,
}

impl LeaseTerms {
    /// ★ Whether an answer about a lease can count now (F8-16c, rule C-5 (g)): a holder that reads the age of its lease knows it only once
    /// its lease clock runs ([`LeaseClock`]), and before that it asks for nothing. A cluster that renews no lease, or in which no holder
    /// ever stops, asks at once.
    ///
    /// **Example.** The planet's computer starts. For its first quarter of a second it does not know where the universe is, so it could not
    /// say how old "the planet is yours" is. Then it asks, once.
    #[must_use]
    pub fn can_count(&self, clock: &ClockSample, leases: &LeaseClock) -> bool {
        (self.renew == 0) | (self.grace == 0) | leases.at(clock.own_time()).is_some()
    }

    /// ★ A LEASE IS AS OLD AS ITS RECORD SAYS. The moment from which `record`, which names this computer, confirms its lease, in the
    /// computer's own time: when the universe was at the tick of the lease's last renewal ([`LeaseClock`]), and never when the answer
    /// came. `None`: the holder holds nothing on it, renews the lease and reads it again. That is so where
    /// - the renewal is longer ago than the grace;
    /// - it is from before this computer's program began: the record is one of an earlier life of it;
    /// - the lease clock does not run yet, or the renewal lies more than a beat ahead of it (the orchestrator started again, and the
    ///   words of its clock wait in a line): nobody can say how old the record is. (Up to a beat ahead is the way of a word, and it
    ///   counts as now.)
    ///
    /// Where nobody renews, or no holder ever stops, a record says nothing about its age, and the answer itself counts.
    ///
    /// **Why.** An answer can wait in a line for longer than a lease lives. Before, the old holder went on for another grace behind
    /// it, although the directory had given its realm away.
    ///
    /// **Example.** The planet's cable breaks, and thirteen seconds later another computer runs the planet. The line toward the old
    /// computer heals first, and it brings an answer from before the cut: "the planet is yours". It speaks of a renewal fourteen
    /// seconds ago, so the old computer stays still and asks again. Before, two computers ran the planet for three seconds.
    #[must_use]
    pub fn confirmed_at(
        &self,
        record: &OwnerRecord,
        clock: &ClockSample,
        leases: &LeaseClock,
    ) -> Option<TickId> {
        if (self.renew == 0) | (self.grace == 0) {
            return Some(clock.heard_since());
        }
        let own = clock.own_time();
        let now = leases.at(own)?.0;
        let renewed = record.lease_expires.0.saturating_sub(self.ttl);
        let age = now.saturating_sub(renewed);
        let is_known = renewed <= now + self.renew;
        let is_young = age <= self.grace;
        own.0
            .checked_sub(age)
            .filter(|_| is_known & is_young)
            .map(TickId)
    }
}

/// THE cadence guard (D-3) — ONE source for "does something that goes once in `interval` go now", shared by every
/// producer (the shard's realm recheck and its renewals, the gateway's, the reconciler's sweep), so the
/// `interval == 0 ⇒ INERT` convention can never be written two ways. `true` iff the cadence is ARMED (`interval != 0`:
/// `0` disables, the pre-D-3 default) AND a multiple of it lies among the last `covers` periods up to `at`, that one
/// included. A pass covers one period at least. The `&&` short-circuits, so nothing is divided by `0`.
///
/// ★ F8-17b (rule (m); ruling PH83; the step 1 plan's §3.128): a shard and a gateway ask
/// [`ClockSample::beats`](crate::runtime::ClockSample::beats) and never this function with a number of their ticks.
#[must_use]
pub fn due_within(interval: u64, at: u64, covers: u64) -> bool {
    interval != 0 && at % interval < covers.max(1)
}

/// A mis-tuned proactive self-fence cadence — rejected LOUD at a NODE's boot (the shard/gateway bin calls
/// [`validate_self_fence_cadence`] after env read), never a silent mass-self-fence of HEALTHY holders. The
/// recheck cadence (`realm_recheck_interval` / `session_recheck_interval`) is a NODE-side knob the
/// orchestrator never sees, so this check CANNOT live in [`DirectoryTuning::validate`] — it is the node's
/// own guard, complementary to the orchestrator's `lease_ttl < grace <= lease_ttl + max` ordering chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum SelfFenceCadenceError {
    #[error(
        "the proactive self-fence is ARMED (self_fence_grace_ticks = {grace}) but its confirmation \
         channel is OFF (recheck interval = 0): with no round-trip to re-arm the `confirmed` stamp, \
         every held lease would self-fence the instant the grace elapses"
    )]
    NoConfirmationChannel { grace: u64 },
    #[error(
        "self_fence_grace_ticks ({grace}) must be >= 2 * recheck interval ({recheck}) so a HEALTHY \
         holder observes at least one full affirming round-trip well inside the grace: the `confirmed` \
         stamp re-arms only once per recheck cadence, so a smaller grace lets it go stale past the \
         deadline between on-time replies and a perfectly live holder self-fences with no partition"
    )]
    GraceBelowRecheckMargin { grace: u64, recheck: u64 },
}

/// Reject a mis-tuned proactive self-fence cadence at a node's boot (D-3 Slice 5). When the self-fence is
/// ARMED (`grace != 0`) the confirmation channel MUST exist (`recheck != 0`) and the grace MUST span at
/// least two recheck cycles (`grace >= 2 * recheck`) — so a healthy holder, whose `confirmed` stamp
/// re-arms only once per recheck cadence (plus round-trip latency, assumed under one cadence), never
/// crosses the deadline between on-time replies. INERT configs (`grace == 0`) always pass — there is no
/// self-fence to mis-provision. This is the node-side complement to [`DirectoryTuning::validate`]'s
/// orchestrator-side `lease_ttl < grace <= lease_ttl + max` chain (the node cannot see `lease_ttl`).
///
/// # Errors
/// [`SelfFenceCadenceError`] when the self-fence is armed without a confirmation channel, or with a grace
/// below the two-recheck margin.
pub fn validate_self_fence_cadence(grace: u64, recheck: u64) -> Result<(), SelfFenceCadenceError> {
    if grace == 0 {
        return Ok(()); // INERT: no proactive self-fence to mis-provision
    }
    if recheck == 0 {
        return Err(SelfFenceCadenceError::NoConfirmationChannel { grace });
    }
    if grace < recheck.saturating_mul(2) {
        return Err(SelfFenceCadenceError::GraceBelowRecheckMargin { grace, recheck });
    }
    Ok(())
}

/// Outcome of a grant attempt (the wire reply is the resulting head record; this
/// typed outcome is for the orchestrator's own logic and tests).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GrantOutcome {
    /// The record now shows the owner as requested. Its fence is the asked fence, except for a key with no record: that
    /// key starts at the larger of the asked fence and the fence after the directory's water (★ F7-3; ruling PH65; the
    /// step 1 plan's §3.95 item 3), so the asking node takes the fence from the head that the grant answers.
    Granted,
    /// Refused: the key is held at an equal-or-higher fence by someone else, or is
    /// locked by an in-flight transfer. The current record is returned unchanged.
    Refused { current: OwnerRecord },
}

/// Outcome of a revoke attempt.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RevokeOutcome {
    Revoked,
    /// Stale fence or transfer-locked: the record stands.
    Refused {
        current: OwnerRecord,
    },
    UnknownKey,
}

/// The pure directory state machine. Single writer by construction (owned by the
/// orchestrator node; everyone else talks through the seam).
#[derive(Debug)]
pub struct DirectoryCore {
    records: BTreeMap<DirectoryKey, OwnerRecord>,
    tuning: DirectoryTuning,
    /// D-6 (D-alpha) the per-tick DURABILITY DELTA: every key whose persisted snapshot CHANGED since the
    /// last group-commit. `Some(record)` ⇒ the row must be PUT at this value; `None` ⇒ the row was REMOVED
    /// and must be DELETEd. Every mutator arm that actually touches `records` records its post-state here
    /// (NO-CHANGE arms — `Refused`/`Lost`/`false`/`UnknownKey` — stage nothing); the group-commit barrier
    /// drains it ONCE per tick via [`take_dirty`](Self::take_dirty) straight into the same `commit()`.
    /// Within-tick collapse is automatic (last write to a key wins via `BTreeMap::insert`), so N renews of
    /// one key in a tick cost ONE staged delta. This REPLACES the old O(directory) delete-all-then-
    /// put-current reconcile: the store already holds every prior tick's snapshot, so persisting only this
    /// tick's deltas reconstructs the byte-identical durable set (the test-only differential oracle pins
    /// incremental == full). `restore` starts it EMPTY — restored rows are already durable, owing no delta.
    dirty: BTreeMap<DirectoryKey, Option<OwnerRecord>>,
    /// ★ THE WATER (F7-3; ruling PH65; the step 1 plan's §3.95 item 3): the largest fence that a revoke took. A revoke
    /// raises it to the fence of the record that it removes, and it never falls. A grant of a key with no record starts
    /// past it. A key's fence only rises while the key has a record, and only a revoke removes a record, so the revoked
    /// fence is the largest of that life, and each fence of a key is used once (`Fence`'s rule: never reused). One
    /// value for the whole directory at any count of keys: no set grows, and no pass walks the keys.
    ///
    /// Example: the reaper revokes a hull's key at fence 10, and the water is 10. System 7's new shard asks for the key
    /// at fence 1 and gets fence 11, so the galaxy's berth row at fence 9 reads as older.
    water: Fence,
    /// Whether a revoke raised [`water`](Self::water) since the last [`take_water`](Self::take_water). The group commit
    /// writes the water in the same commit as the revoke's delete, so a restart never sees the delete without it.
    water_dirty: bool,
    /// ★ THE KEYS BY HOLDER (F8-9; ruling PH82; the step 1 plan's §3.112 item 3 (a)): what a question about one holder
    /// needs, so that it reads that holder's keys alone and never passes over the whole record.
    holders: HolderIndex,
}

/// ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (c)): how a realm's exterior key got the holder that it has
/// ([`DirectoryCore::take_moved_exteriors`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExteriorChange {
    /// From none: a first grant, or a grant after a revoke.
    Granted,
    /// From another holder: the commit of a crossing or of a re-home.
    Committed,
    /// From the store, at the start of this life of the orchestrator. What the life before it had to say about the
    /// realm, and did not say to everybody, went with its process.
    Restored,
}

/// ★ THE KEYS BY HOLDER (F8-9; ruling PH82; the step 1 plan's §3.112 item 3 (a)). For each holder's node: its realm
/// keys and hull keys (the keys that the reapers revoke), its count of realm keys (the shard roster), and its count of
/// the sessions that it holds as a gateway. Each change of a record's holder keeps it (a grant that makes a record or
/// moves it to another holder, a commit, a revoke), and a restore builds it from the records. A renewal, a lock, an
/// abort and a grant at the same holder leave it. Its size follows the realm, hull and session keys, and no call passes
/// over it.
///
/// **Example.** A shard that holds System 7 and two parked hulls dies. The launcher's reaper reads the three keys of
/// that shard from here, and never reads the 100 000 keys of the players.
#[derive(Debug, Default, PartialEq, Eq)]
struct HolderIndex {
    /// Each holder's realm keys and hull keys.
    reapable: BTreeMap<NodeId, BTreeSet<DirectoryKey>>,
    /// Each holder's count of realm keys: the shard roster is the set of its nodes.
    realms: BTreeMap<NodeId, u64>,
    /// Each gateway's count of the sessions that it holds as a gateway.
    sessions: BTreeMap<NodeId, u64>,
    /// Grows where a node takes its first realm key or gives up its last one: where the shard roster can change.
    roster_changes: u64,
    /// Each node that took a realm key or a hull key since the last [`DirectoryCore::take_gained`].
    gained: BTreeSet<NodeId>,
    /// ★ F8-9b (ruling PH83; the step 1 plan's §3.113 item 3 (b)): each realm whose key took a holder, moved to another
    /// one or was revoked since the last [`DirectoryCore::take_moved_realms`].
    moved_realms: BTreeSet<RealmId>,
    /// ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (c)): each realm whose exterior key took a holder since
    /// the last [`DirectoryCore::take_moved_exteriors`], and how.
    moved_exteriors: BTreeMap<RealmId, ExteriorChange>,
}

impl HolderIndex {
    /// The index of `records`, as a restore builds it.
    fn of<'a>(
        records: impl IntoIterator<Item = (&'a DirectoryKey, &'a OwnerRecord)>,
    ) -> HolderIndex {
        let mut index = HolderIndex::default();
        for (key, record) in records {
            index.add(*key, record.authority);
        }
        for how in index.moved_exteriors.values_mut() {
            *how = ExteriorChange::Restored;
        }
        index
    }

    /// `key` is now held by `authority`.
    fn add(&mut self, key: DirectoryKey, authority: AuthorityRef) {
        let node = authority.node();
        match key {
            DirectoryKey::Realm(realm) => {
                let _ = self.reapable.entry(node).or_default().insert(key);
                let count = self.realms.entry(node).or_insert(0);
                self.roster_changes += u64::from(*count == 0);
                *count += 1;
                let _ = self.gained.insert(node);
                let _ = self.moved_realms.insert(realm);
            }
            DirectoryKey::Ship(_) => {
                let _ = self.reapable.entry(node).or_default().insert(key);
                let _ = self.gained.insert(node);
            }
            DirectoryKey::Session(_) => {
                if let AuthorityRef::Gateway(gateway) = authority {
                    *self.sessions.entry(gateway).or_insert(0) += 1;
                }
            }
            DirectoryKey::Entity(_) => {}
        }
        if let Some(realm) = key.exterior_realm() {
            let granted = ExteriorChange::Granted;
            let _ = self.moved_exteriors.entry(realm).or_insert(granted);
        }
    }

    /// `key` is no longer held by `authority`.
    fn remove(&mut self, key: DirectoryKey, authority: AuthorityRef) {
        let node = authority.node();
        match key {
            DirectoryKey::Realm(realm) => {
                self.forget_reapable(node, key);
                let last = count_down(&mut self.realms, node);
                self.roster_changes += u64::from(last);
                let _ = self.moved_realms.insert(realm);
            }
            DirectoryKey::Ship(_) => self.forget_reapable(node, key),
            DirectoryKey::Session(_) => {
                if let AuthorityRef::Gateway(gateway) = authority {
                    let _ = count_down(&mut self.sessions, gateway);
                }
            }
            DirectoryKey::Entity(_) => {}
        }
    }

    /// `key` leaves `node`'s realm and hull keys, and `node` leaves the map where it holds no more of them.
    fn forget_reapable(&mut self, node: NodeId, key: DirectoryKey) {
        let keys = self
            .reapable
            .get_mut(&node)
            .expect("a held realm or hull key is in its holder's set");
        let _ = keys.remove(&key);
        if keys.is_empty() {
            let _ = self.reapable.remove(&node);
        }
    }

    /// `key` moves from `old` to `new` (nothing where the holder stays).
    fn moved(&mut self, key: DirectoryKey, old: AuthorityRef, new: AuthorityRef) {
        if old != new {
            self.remove(key, old);
            self.add(key, new);
            if let Some(realm) = key.exterior_realm() {
                let committed = ExteriorChange::Committed;
                let _ = self.moved_exteriors.insert(realm, committed);
            }
        }
    }
}

/// One down from `node`'s count in `counts`, which holds one or more; `node` leaves the map at nought. Returns whether
/// that was its last one.
fn count_down(counts: &mut BTreeMap<NodeId, u64>, node: NodeId) -> bool {
    let count = counts
        .get_mut(&node)
        .expect("a held key is counted at its holder");
    *count -= 1;
    let last = *count == 0;
    if last {
        let _ = counts.remove(&node);
    }
    last
}

impl DirectoryCore {
    #[must_use]
    pub fn new(tuning: DirectoryTuning) -> DirectoryCore {
        DirectoryCore {
            records: BTreeMap::new(),
            tuning,
            dirty: BTreeMap::new(),
            water: Fence::GENESIS,
            water_dirty: false,
            holders: HolderIndex::default(),
        }
    }

    /// The directory's operational tuning (the D-3 reaper reads `reaper_interval_ticks` for its cadence
    /// and the lease/grace knobs; ONE reviewed config home — never an inline literal).
    #[must_use]
    pub fn tuning(&self) -> DirectoryTuning {
        self.tuning
    }

    /// Reconstruct the directory from durably-persisted records (D-6 orchestrator rehydrate). The
    /// persisted `(key, record)` pairs ARE the authority-of-record at the last group-commit, so they
    /// are installed VERBATIM (bypassing `grant`'s fence/lock logic — recovery RESTORES state, it does
    /// not re-decide it; the single commit point is unchanged). The `Directory` key family is persisted
    /// independently of the saga WAL (a distinct prefix) so io-prod can split it into its own file
    /// without a cross-file atomic transaction (the D-32 partitioning seam).
    ///
    /// ★ F7-3: the `water` is the one written with the records (`GENESIS` from a store that holds none). It is already
    /// durable, so it owes no write.
    #[must_use]
    pub fn restore(
        tuning: DirectoryTuning,
        records: impl IntoIterator<Item = (DirectoryKey, OwnerRecord)>,
        water: Fence,
    ) -> DirectoryCore {
        let records: BTreeMap<DirectoryKey, OwnerRecord> = records.into_iter().collect();
        let holders = HolderIndex::of(&records);
        DirectoryCore {
            records,
            tuning,
            dirty: BTreeMap::new(),
            water,
            water_dirty: false,
            holders,
        }
    }

    /// D-6 (D-alpha) drain this tick's durable directory deltas (`key → Some(put)|None(delete)`), clearing
    /// the set. The group-commit barrier calls this ONCE per tick; the drained deltas stage straight into
    /// the same `commit()`, so the durable Directory family always matches RAM at the commit point. Empty
    /// between ticks with no directory mutation (the barrier then stages nothing — the per-family no-write
    /// guard, the write-amp win over the old full reconcile).
    #[must_use]
    pub fn take_dirty(&mut self) -> BTreeMap<DirectoryKey, Option<OwnerRecord>> {
        std::mem::take(&mut self.dirty)
    }

    /// Whether any durable directory delta is pending this tick (an assert/oracle hook; the barrier drains
    /// unconditionally). `false` exactly when no mutator changed a row since the last [`take_dirty`].
    #[must_use]
    pub fn has_dirty(&self) -> bool {
        !self.dirty.is_empty()
    }

    /// ★ The water (F7-3): the largest fence that a revoke took.
    #[must_use]
    pub fn water(&self) -> Fence {
        self.water
    }

    /// ★ F7-3: the water to write in this tick's commit, if a revoke raised it since the last call (the call clears the
    /// mark). The group commit calls it once a tick with [`take_dirty`](Self::take_dirty).
    #[must_use]
    pub fn take_water(&mut self) -> Option<Fence> {
        let raised = std::mem::take(&mut self.water_dirty);
        raised.then_some(self.water)
    }

    /// The gateways this record shows holding a SESSION — the routers that currently have somebody to
    /// route, and therefore the only ones that need to be told anything.
    ///
    /// Taken from the record for the same reason as [`realm_holders`](Self::realm_holders): a roster of
    /// gateways in configuration is a second copy of a fact, and a second copy drifts. A gateway holding
    /// no session is routing nobody, so telling it nothing is correct rather than an omission — it learns
    /// the moment it takes a session, because taking one changes this record. A session held by a SHARD is not a thing
    /// this record can mean; it is not counted, and silently addressing it as a gateway would spread the defect.
    ///
    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): read from the holder index, one entry for each
    /// gateway that holds a session; never a pass over the record.
    #[must_use]
    pub fn session_gateways(&self) -> Vec<NodeId> {
        self.holders.sessions.keys().copied().collect()
    }

    /// Whether `node` is one of the [`session_gateways`](Self::session_gateways): one lookup in the holder index.
    #[must_use]
    pub fn is_session_gateway(&self, node: NodeId) -> bool {
        self.holders.sessions.contains_key(&node)
    }

    /// THE SHARD ROSTER: every distinct node this record shows holding a REALM, ascending.
    ///
    /// This is the answer to "whose frames may a router read", and it is deliberately taken from HERE
    /// rather than from anything a node says about itself. A node appears in this list only by having
    /// been granted a realm through the fence commit, which one writer performs — so it cannot put
    /// itself here. Node class is authority, and authority is derived from this record; it was the one
    /// authority fact in the system that was being inferred somewhere else.
    ///
    /// REALM keys only. An `Entity`'s authority is a shard too, but it is a shard BECAUSE it holds the
    /// realm that entity is in, so the realm set is both smaller and the truer statement. `Ship` and
    /// `Session` are deliberately excluded: a session's authority is a GATEWAY, and a router admitting
    /// gateways as shards would be admitting its own peers.
    ///
    /// Ascending + deduplicated, so one set of holders has ONE encoding and an unchanged roster is
    /// byte-identical rather than merely equal — which is what lets the sender skip an unchanged push
    /// without keeping a second copy to diff against.
    ///
    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): read from the holder index, one entry for each holder
    /// of a realm; never a pass over the record.
    #[must_use]
    pub fn realm_holders(&self) -> Vec<NodeId> {
        self.holders.realms.keys().copied().collect()
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): a count that grows where a node takes its first realm
    /// key or gives up its last one, so where the shard roster ([`realm_holders`](Self::realm_holders)) can change. The
    /// roster's sender reads the roster only at a tick where this count grew.
    #[must_use]
    pub fn roster_changes(&self) -> u64 {
        self.holders.roster_changes
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (b)): the nodes that took a realm key or a hull key since
    /// the last call (the call clears the set). Each sweep of the realm manager takes it and asks the launcher about
    /// each one, so a key that comes to a node after its retirement is revoked too. After a restore the set names each
    /// holder of such a key (the restore builds the index with the same call), so the first sweep asks about each one.
    /// An orchestrator with no realm manager never takes the set: it holds at most one entry for each node of its
    /// static cluster.
    pub fn take_gained(&mut self) -> BTreeSet<NodeId> {
        std::mem::take(&mut self.holders.gained)
    }

    /// ★ F8-9b (ruling PH83; the step 1 plan's §3.113 item 3 (b)): the realms whose key took a holder, moved to another
    /// holder or was revoked since the last call (the call clears the set). The reconciler decides these realms again
    /// at its next sweep ([`DemandLedger::note_heads`](crate::rlm::DemandLedger::note_heads)). A renewal, a lock, an
    /// abort and a grant at the same holder change no decision of the reconciler, and they name no realm. After a
    /// restore the set names each realm that has a key.
    ///
    /// **Example.** A new shard takes the home planet's key, and the next sweep decides the home planet again.
    pub fn take_moved_realms(&mut self) -> BTreeSet<RealmId> {
        std::mem::take(&mut self.holders.moved_realms)
    }

    /// ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (c)): the realms whose exterior key took a holder since
    /// the last call (the call clears the set), each with how it did ([`ExteriorChange`]; a commit is named over what
    /// came before it). The holder of a realm's exterior key is the shard of its parent, so these are the realms whose
    /// place in the tree can be new. A renewal, a lock, an abort and a grant at the same holder name none. After a
    /// restore the set names each realm whose exterior key has a holder.
    ///
    /// **Example.** A ship flies from System 7 into the galaxy. The commit gives the ship's exterior key to the galaxy's
    /// shard, and the next call names the ship.
    pub fn take_moved_exteriors(&mut self) -> BTreeMap<RealmId, ExteriorChange> {
        std::mem::take(&mut self.holders.moved_exteriors)
    }

    /// ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 2 (g)): the realms that `node` holds, in their order. A
    /// shard of a demand-spawned cluster holds one.
    pub fn realms_of(&self, node: NodeId) -> impl Iterator<Item = RealmId> + '_ {
        // In the order of the keys a holder's realm keys stand before its hull keys.
        self.reapable_keys_of(node).map_while(|key| match key {
            DirectoryKey::Realm(realm) => Some(realm),
            _ => None,
        })
    }

    /// The one realm that `node` holds (F8-15e; ruling PH83). `None` where it holds none, or more than one (an anchor):
    /// then the directory does not say in which of them a thing at that shard is.
    #[must_use]
    pub fn one_realm_of(&self, node: NodeId) -> Option<RealmId> {
        let mut realms = self.realms_of(node);
        realms.next().filter(|_| realms.next().is_none())
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): `node`'s realm keys and hull keys, in the order of
    /// the keys; none where it holds none. The reapers read this, never the whole record.
    pub fn reapable_keys_of(&self, node: NodeId) -> impl Iterator<Item = DirectoryKey> + '_ {
        self.holders
            .reapable
            .get(&node)
            .into_iter()
            .flatten()
            .copied()
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): whether the holder index is exactly the index of the
    /// records. One pass over the record: the harness asks it after each step of each node, never the game.
    #[must_use]
    pub fn holder_index_is_exact(&self) -> bool {
        let built = HolderIndex::of(&self.records);
        (built.reapable == self.holders.reapable)
            & (built.realms == self.holders.realms)
            & (built.sessions == self.holders.sessions)
    }

    /// Assign authority at `fence`. Idempotent by fence; refuses stale fences,
    /// equal-fence owner changes, and transfer-locked keys.
    pub fn grant(
        &mut self,
        key: DirectoryKey,
        owner: AuthorityRef,
        fence: Fence,
        now: UniverseTick,
    ) -> GrantOutcome {
        let lease_expires = UniverseTick(now.0.saturating_add(self.tuning.lease_ttl_ticks));
        match self.records.get_mut(&key) {
            None => {
                // ★ THE WATER (F7-3): a key with no record starts past every fence that a revoke took, so no fence of
                // the key's earlier life comes again.
                let record = OwnerRecord {
                    authority: owner,
                    fence: fence.max(self.water.next()),
                    lease_expires,
                    in_transfer: None,
                };
                self.records.insert(key, record);
                self.dirty.insert(key, Some(record)); // new row → durable PUT
                self.holders.add(key, owner); // ★ F8-9: the key's first holder
                GrantOutcome::Granted
            }
            Some(record) => {
                if record.in_transfer.is_some() {
                    return GrantOutcome::Refused { current: *record };
                }
                if fence == record.fence && owner == record.authority {
                    // Idempotent re-grant: refresh the lease, change nothing else. The lease_expires DID
                    // change, so it is a durable delta (the lease is part of the persisted record).
                    record.lease_expires = lease_expires;
                    self.dirty.insert(key, Some(*record));
                    return GrantOutcome::Granted;
                }
                if fence <= record.fence {
                    return GrantOutcome::Refused { current: *record };
                }
                self.holders.moved(key, record.authority, owner); // ★ F8-9: a move to another holder
                *record = OwnerRecord {
                    authority: owner,
                    fence,
                    lease_expires,
                    in_transfer: None,
                };
                self.dirty.insert(key, Some(*record)); // owner/fence changed → durable PUT
                GrantOutcome::Granted
            }
        }
    }

    /// Soft liveness renewal: extends the lease iff the fence matches exactly.
    /// Loss-tolerant by design (the lease just lapses); returns whether it applied.
    pub fn renew(&mut self, key: DirectoryKey, fence: Fence, now: UniverseTick) -> bool {
        let ttl = self.tuning.lease_ttl_ticks;
        match self.records.get_mut(&key) {
            Some(record) if record.fence == fence => {
                record.lease_expires = UniverseTick(now.0.saturating_add(ttl));
                // D-alpha decision A: the lease HEARTBEAT participates — the refreshed lease_expires is a
                // durable delta so a kill-9 cannot resurrect a lease at a stale expiry the reaper would
                // misjudge. Within-tick collapse keeps repeated renews of one key to a single staged delta.
                self.dirty.insert(key, Some(*record));
                true
            }
            _ => false,
        }
    }

    /// Revoke before reassignment. Requires the exact current fence and no
    /// in-flight transfer; the record is removed (the key becomes grantable at a
    /// higher fence — the holder self-fences on receipt of the revoke).
    ///
    /// ★ F7-3: the water keeps the removed fence, so the key's next grant comes past it.
    pub fn revoke(&mut self, key: DirectoryKey, fence: Fence) -> RevokeOutcome {
        match self.records.get(&key) {
            None => RevokeOutcome::UnknownKey,
            Some(record) => {
                if record.in_transfer.is_some() || record.fence != fence {
                    return RevokeOutcome::Refused { current: *record };
                }
                self.holders.remove(key, record.authority); // ★ F8-9: the key leaves its holder
                self.records.remove(&key);
                self.dirty.insert(key, None); // row removed → durable DELETE (the COMP-2 anti-zombie)
                // ★ THE WATER (F7-3): the removed fence is the largest of the key's life (the exact fence above).
                self.water_dirty |= fence > self.water;
                self.water = self.water.max(fence);
                RevokeOutcome::Revoked
            }
        }
    }

    /// Mark a key as locked by a transfer saga (at most one per key; P2 drives
    /// this — the field's enforcement exists from day one).
    pub fn lock_transfer(&mut self, key: DirectoryKey, transfer: TransferId) -> bool {
        match self.records.get_mut(&key) {
            Some(record) if record.in_transfer.is_none() => {
                record.in_transfer = Some(transfer);
                self.dirty.insert(key, Some(*record)); // in_transfer set → durable PUT
                true
            }
            _ => false,
        }
    }

    /// THE commit point: CAS on the fence. The winner flips authority to
    /// `new_owner`, bumps the fence, and clears the transfer lock; a loser (stale
    /// `expected`) observes `Lost` and MUST no-op (fence rule 3).
    ///
    /// SINGLE-KEY ONLY (correct for P2 — only childless dots cross). ⚠️ DEFERRED D-33: the
    /// compound ship handoff (P8) needs an ATOMIC N+1-key commit — bump `Ship(ShipId)` AND
    /// re-parent every `ChildOf` `OwnerRecord` under ONE lock so a passenger's authority can
    /// never flip on a different tick than its hull's. That grows additively to a
    /// `commit_cas_bundle(primary, slaved, …)`; this single-key form stays the N=0 case (HR3).
    pub fn commit_cas(
        &mut self,
        key: DirectoryKey,
        expected: Fence,
        new_owner: AuthorityRef,
        now: UniverseTick,
    ) -> CasOutcome {
        let ttl = self.tuning.lease_ttl_ticks;
        match self.records.get_mut(&key) {
            Some(record) => match Fence::cas_next(record.fence, expected) {
                Some(new_fence) => {
                    self.holders.moved(key, record.authority, new_owner); // ★ F8-9: the commit's new holder
                    *record = OwnerRecord {
                        authority: new_owner,
                        fence: new_fence,
                        lease_expires: UniverseTick(now.0.saturating_add(ttl)),
                        in_transfer: None,
                    };
                    self.dirty.insert(key, Some(*record)); // THE commit point → durable PUT
                    CasOutcome::Won { new_fence }
                }
                None => CasOutcome::Lost {
                    current: record.fence,
                },
            },
            None => CasOutcome::Lost {
                current: Fence::GENESIS,
            },
        }
    }

    /// The abort CAS: same fence race as commit (mutual exclusion by construction),
    /// but authority STAYS with the current owner; only the lock clears.
    ///
    /// ⚠️ This BUMPS the fence (via `cas_next`). It is the FENCE-MOVING abort arm — use it ONLY where the
    /// abort genuinely races a commit on a known-current `expected` fence. Do NOT route a TERMINAL abort
    /// through it: a terminal abort of a SURVIVING source must be FENCE-NEUTRAL (use [`abort_clear`]) or it
    /// strands the source one fence behind the directory and wedges a post-abort logout `LeaseRevoke`
    /// (FENCE-9; see the D-6 abort-path note). A future N-orchestrator router (D-32) wiring terminal aborts
    /// MUST dispatch to `abort_clear`, never here — the `abort_clear_is_fence_neutral` pin guards the producer.
    pub fn abort_cas(&mut self, key: DirectoryKey, expected: Fence) -> CasOutcome {
        match self.records.get_mut(&key) {
            Some(record) => match Fence::cas_next(record.fence, expected) {
                Some(new_fence) => {
                    record.fence = new_fence;
                    record.in_transfer = None;
                    self.dirty.insert(key, Some(*record)); // fence bumped + lock cleared → durable PUT
                    CasOutcome::Won { new_fence }
                }
                None => CasOutcome::Lost {
                    current: record.fence,
                },
            },
            None => CasOutcome::Lost {
                current: Fence::GENESIS,
            },
        }
    }

    /// Clear the transfer lock at TERMINAL abort (Slice 2a, closes D-1), RE-READING the head. The
    /// aborter's `expected_fence` (fixed at saga creation) is STALE by definition once any phase bumped
    /// the head, so a fence-matched [`abort_cas`](Self::abort_cas) would also Lose. This re-derives the
    /// current head and clears the lock IFF it is still held by THIS `transfer` — NEVER steals another
    /// saga's lock. The fence is UNCHANGED (FENCE-NEUTRAL): an abort is NOT an ownership change — this
    /// never writes `record.authority`, the source keeps the avatar — so the directory fence must stay
    /// put, keeping `directory.fence == source.entity_fence` (FENCE-9). That is load-bearing: a bumped
    /// fence would strand the surviving source one fence behind, and a post-abort `LeaseRevoke{fence}`
    /// (logout) / re-transfer keyed at the source's fence would be permanently Refused. A stale in-flight
    /// crossing cannot exist here to fence out: `EmitCrossing` is emitted only POST-commit (`CasWon →
    /// Swapping`) and post-commit phases NEVER abort, so the `in_transfer == Some(this)` guard is reachable
    /// only pre/at-CAS (⚠️ this no-bump correctness is contingent on crossings staying post-commit-only).
    /// Idempotent: a re-driven terminal whose lock already cleared (`None`) or moved to another transfer
    /// (`Some(other)`) is a `Lost` no-op — driven by the lock, NOT the fence value.
    pub fn abort_clear(&mut self, key: DirectoryKey, transfer: TransferId) -> CasOutcome {
        match self.records.get_mut(&key) {
            Some(record) if record.in_transfer == Some(transfer) => {
                record.in_transfer = None;
                self.dirty.insert(key, Some(*record)); // lock cleared (fence-neutral) → durable PUT
                CasOutcome::Won {
                    new_fence: record.fence,
                }
            }
            Some(record) => CasOutcome::Lost {
                current: record.fence,
            },
            None => CasOutcome::Lost {
                current: Fence::GENESIS,
            },
        }
    }

    /// Hint head-read (a mid-flip read never rejects).
    #[must_use]
    pub fn head(&self, key: DirectoryKey) -> Option<OwnerRecord> {
        self.records.get(&key).copied()
    }

    /// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-6): SINCE WHEN NOBODY HEARS THE HOLDER OF `key`: the end of
    /// its lease, where the record stands, the holders renew their leases, and this lease ended. `None` else: the holder is
    /// heard, or nobody holds the key, or no lease is renewed at all.
    ///
    /// **Example.** The cable of System 7's computer broke at tick 200, and its last lease lasts until tick 240. From tick
    /// 241 on the answer is 240.
    #[must_use]
    pub fn silent_since(&self, key: DirectoryKey, now: UniverseTick) -> Option<UniverseTick> {
        let renews = self.tuning.lease_renew_interval_ticks != 0;
        let lease = self.head(key).map(|record| record.lease_expires);
        lease.filter(|end| renews & (*end < now))
    }

    /// Every record, in key order — the oracle's AUTHORITY-UNIQUE ground truth and
    /// the admin snapshot's directory dump.
    pub fn entries(&self) -> impl Iterator<Item = (&DirectoryKey, &OwnerRecord)> {
        self.records.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drawn::draw;

    /// ★ F8-16c (rule B-6): a holder is silent from the tick behind the end of its lease on, and only where the holders renew.
    #[test]
    fn a_holder_whose_lease_ended_is_silent_since_that_end() {
        let answers = [DirectoryTuning::cloud(20), DirectoryTuning::default()].map(|tuning| {
            let mut dir = DirectoryCore::new(tuning);
            let key = DirectoryKey::Realm(vd_core::pose::RealmId::System(7));
            let nobody = dir.silent_since(key, UniverseTick(500));
            let owner = AuthorityRef::Shard(NodeId(5));
            let _ = dir.grant(key, owner, Fence(1), UniverseTick(100));
            let end = 100 + tuning.lease_ttl_ticks;
            let ask = |dir: &DirectoryCore, tick| dir.silent_since(key, UniverseTick(tick));
            let (at_the_end, behind) = (ask(&dir, end), ask(&dir, end + 1));
            let _ = dir.renew(key, Fence(1), UniverseTick(end + 30));
            (nobody, at_the_end, behind, ask(&dir, end + 31))
        });
        assert_eq!(
            answers,
            [
                (None, None, Some(UniverseTick(140)), None),
                (None, None, None, None)
            ],
            "(nobody holds the key; at the end of the lease; one tick behind it; behind a renewal)"
        );
    }
    use vd_core::{NodeId, SessionId};

    // A const can't use `..Default::default()`, so spell the D-3 knobs (the defaults) explicitly. Kept
    // INERT (renew/reaper 0) — these directory unit tests exercise grant/renew/revoke/CAS, not the D-3
    // heartbeat/reaper systems (those are node-level, tested there).
    const TUNING: DirectoryTuning = DirectoryTuning {
        lease_ttl_ticks: 100,
        lease_renew_interval_ticks: 0,
        min_renews_before_lapse: 4,
        self_fence_grace_ticks: 150,
        max_self_fence_grace_ticks: 50,
        reaper_interval_ticks: 0,
        recovery_grace_ticks: 200,
    };
    const NOW: UniverseTick = UniverseTick(50);

    fn key() -> DirectoryKey {
        DirectoryKey::Session(SessionId(7))
    }
    fn shard(n: u64) -> AuthorityRef {
        AuthorityRef::Shard(NodeId(n))
    }

    /// Minor 9's address list, from the record and nothing else: the gateways are the nodes holding
    /// SESSION keys — sorted, deduplicated, and a session held by a SHARD (a defect elsewhere) is
    /// never addressed as a gateway (silently spreading it is the failure the arm refuses).
    #[test]
    fn session_gateways_reads_the_record_sorted_deduped_and_refuses_a_shard_held_session() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(
            DirectoryKey::Session(SessionId(1)),
            AuthorityRef::Gateway(NodeId(9)),
            Fence(1),
            NOW,
        );
        let _ = dir.grant(
            DirectoryKey::Session(SessionId(2)),
            AuthorityRef::Gateway(NodeId(4)),
            Fence(1),
            NOW,
        );
        // A second session on the SAME gateway — the dedup input.
        let _ = dir.grant(
            DirectoryKey::Session(SessionId(3)),
            AuthorityRef::Gateway(NodeId(9)),
            Fence(1),
            NOW,
        );
        // A session held by a SHARD: a defect elsewhere, refused as an address here.
        let _ = dir.grant(
            DirectoryKey::Session(SessionId(4)),
            AuthorityRef::Shard(NodeId(2)),
            Fence(1),
            NOW,
        );
        // A REALM key: never a session address, whatever holds it.
        let _ = dir.grant(
            DirectoryKey::Realm(RealmId::System(7)),
            AuthorityRef::Shard(NodeId(2)),
            Fence(1),
            NOW,
        );
        assert_eq!(
            dir.session_gateways(),
            vec![NodeId(4), NodeId(9)],
            "sorted, deduplicated, gateways only"
        );
        assert_eq!(
            [4, 9, 2, 5].map(|node| dir.is_session_gateway(NodeId(node))),
            [true, true, false, false],
            "the same nodes, one lookup each"
        );
        assert_eq!(
            dir.realm_holders(),
            vec![NodeId(2)],
            "and the roster content is the realm holders, from the same record"
        );
    }

    #[test]
    fn fresh_grant_creates_the_record_with_a_lease() {
        let mut dir = DirectoryCore::new(TUNING);
        assert_eq!(
            dir.grant(key(), shard(1), Fence(1), NOW),
            GrantOutcome::Granted
        );
        let record = dir.head(key()).expect("record exists");
        assert_eq!(record.authority, shard(1));
        assert_eq!(record.fence, Fence(1));
        assert_eq!(record.lease_expires, UniverseTick(150));
        assert_eq!(record.in_transfer, None);
    }

    #[test]
    fn regrant_same_owner_same_fence_is_an_idempotent_lease_refresh() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert_eq!(
            dir.grant(key(), shard(1), Fence(1), UniverseTick(80)),
            GrantOutcome::Granted
        );
        assert_eq!(
            dir.head(key()).expect("record").lease_expires,
            UniverseTick(180),
            "lease refreshed, nothing else moved"
        );
    }

    #[test]
    fn stale_or_equal_fence_owner_changes_are_refused_with_the_current_record() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(5), NOW);
        let current = dir.head(key()).expect("record");
        // Equal fence, different owner.
        assert_eq!(
            dir.grant(key(), shard(2), Fence(5), NOW),
            GrantOutcome::Refused { current }
        );
        // Stale fence.
        assert_eq!(
            dir.grant(key(), shard(2), Fence(4), NOW),
            GrantOutcome::Refused { current }
        );
        // A HIGHER fence wins ownership (recovery/reassignment path).
        assert_eq!(
            dir.grant(key(), shard(2), Fence(6), NOW),
            GrantOutcome::Granted
        );
        assert_eq!(dir.head(key()).expect("record").authority, shard(2));
    }

    #[test]
    fn transfer_lock_blocks_grants_and_revokes() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(9)));
        assert!(
            !dir.lock_transfer(key(), TransferId(10)),
            "one saga per key"
        );
        let current = dir.head(key()).expect("record");
        assert_eq!(
            dir.grant(key(), shard(2), Fence(2), NOW),
            GrantOutcome::Refused { current }
        );
        assert_eq!(
            dir.revoke(key(), Fence(1)),
            RevokeOutcome::Refused { current }
        );
    }

    #[test]
    fn lock_on_unknown_key_is_refused() {
        let mut dir = DirectoryCore::new(TUNING);
        assert!(!dir.lock_transfer(key(), TransferId(1)));
    }

    #[test]
    fn renew_extends_only_on_exact_fence() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(3), NOW);
        assert!(dir.renew(key(), Fence(3), UniverseTick(70)));
        assert_eq!(
            dir.head(key()).expect("record").lease_expires,
            UniverseTick(170)
        );
        assert!(!dir.renew(key(), Fence(2), UniverseTick(70)), "stale fence");
        assert!(
            !dir.renew(key(), Fence(4), UniverseTick(70)),
            "future fence"
        );
        assert!(
            !dir.renew(DirectoryKey::Realm(RealmId::Planet(1)), Fence(1), NOW),
            "unknown key"
        );
    }

    #[test]
    fn revoke_requires_exact_fence_and_frees_the_key() {
        let mut dir = DirectoryCore::new(TUNING);
        assert_eq!(dir.revoke(key(), Fence(1)), RevokeOutcome::UnknownKey);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let current = dir.head(key()).expect("record");
        assert_eq!(
            dir.revoke(key(), Fence(2)),
            RevokeOutcome::Refused { current }
        );
        assert_eq!(dir.revoke(key(), Fence(1)), RevokeOutcome::Revoked);
        assert_eq!(dir.head(key()), None);
        // Re-grantable afterwards. ★ CORRECTED by F7-3: a first grant comes past the water (here the asked fence 2 is
        // already past the revoked fence 1), never at a fence of the key's earlier life.
        assert_eq!(
            dir.grant(key(), shard(2), Fence(2), NOW),
            GrantOutcome::Granted
        );
    }

    #[test]
    fn commit_cas_flips_authority_and_clears_the_lock() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(5)));
        let outcome = dir.commit_cas(key(), Fence(1), shard(2), UniverseTick(60));
        assert_eq!(
            outcome,
            CasOutcome::Won {
                new_fence: Fence(2)
            }
        );
        let record = dir.head(key()).expect("record");
        assert_eq!(record.authority, shard(2));
        assert_eq!(record.in_transfer, None);
        assert_eq!(record.lease_expires, UniverseTick(160));
    }

    #[test]
    fn commit_and_abort_are_mutually_exclusive_on_the_same_fence() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let won = dir.commit_cas(key(), Fence(1), shard(2), NOW);
        let new_fence = Fence(2);
        assert_eq!(won, CasOutcome::Won { new_fence });
        // The racing abort sees the bumped fence and LOSES — it must no-op.
        assert_eq!(
            dir.abort_cas(key(), Fence(1)),
            CasOutcome::Lost { current: new_fence }
        );
        assert_eq!(
            dir.head(key()).expect("record").authority,
            shard(2),
            "the loser changed nothing"
        );
    }

    #[test]
    fn abort_cas_keeps_authority_and_clears_the_lock() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(5)));
        let outcome = dir.abort_cas(key(), Fence(1));
        assert_eq!(
            outcome,
            CasOutcome::Won {
                new_fence: Fence(2)
            }
        );
        let record = dir.head(key()).expect("record");
        assert_eq!(record.authority, shard(1), "abort retains the source");
        assert_eq!(record.in_transfer, None);
        // And the racing commit now loses.
        assert_eq!(
            dir.commit_cas(key(), Fence(1), shard(2), NOW),
            CasOutcome::Lost { current: Fence(2) }
        );
    }

    #[test]
    fn abort_clear_clears_the_lock_by_re_reading_the_stale_head() {
        // Slice 2a (D-1): the aborter's expected fence is STALE (the head advanced) — abort_clear
        // re-reads + clears IFF still held by THIS transfer, keeping authority. FENCE-NEUTRAL: an abort
        // is not an ownership change, so the fence does NOT move (the lock cleared at the SAME fence).
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(5)));
        // The aborter does NOT know the head fence — it just names its transfer.
        let outcome = dir.abort_clear(key(), TransferId(5));
        assert_eq!(
            outcome,
            CasOutcome::Won {
                new_fence: Fence(1)
            }
        );
        let record = dir.head(key()).expect("record");
        assert_eq!(record.authority, shard(1), "abort retains the source owner");
        assert_eq!(record.in_transfer, None, "the lock cleared");
        assert_eq!(
            record.fence,
            Fence(1),
            "abort is fence-neutral: no ownership change, no bump (FENCE-9)"
        );
    }

    #[test]
    fn abort_clear_is_fence_neutral() {
        // Pin the fence-neutral contract at the unit boundary: a future re-introduction of the bump (or
        // a D-33 bundle-abort that bumps per passenger) is caught here. Authority unchanged, lock cleared,
        // fence stays put — so directory.fence == source.entity_fence (no surviving-source stranding).
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(3), NOW);
        assert!(dir.lock_transfer(key(), TransferId(7)));
        assert_eq!(
            dir.abort_clear(key(), TransferId(7)),
            CasOutcome::Won {
                new_fence: Fence(3)
            }
        );
        let record = dir.head(key()).expect("record");
        assert_eq!(record.fence, Fence(3), "the fence did not move on abort");
        assert_eq!(record.in_transfer, None, "the lock cleared");
        assert_eq!(record.authority, shard(1), "the source still owns");
    }

    #[test]
    fn abort_clear_is_an_idempotent_noop_when_already_clear() {
        // A re-driven terminal abort (the lock already cleared): Lost no-op, fence unchanged. The first
        // clear is fence-neutral (stays Fence(1)), so the second observes the same fence.
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(5)));
        let _ = dir.abort_clear(key(), TransferId(5)); // clears the lock, fence stays Fence(1)
        assert_eq!(
            dir.abort_clear(key(), TransferId(5)),
            CasOutcome::Lost { current: Fence(1) },
            "the second clear is a no-op (lock already None)"
        );
    }

    #[test]
    fn abort_clear_never_steals_another_sagas_lock() {
        // The lock is held by a DIFFERENT transfer: abort_clear must NOT clear it (a stale abort of
        // saga A cannot unlock a live saga B that re-acquired the key).
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.lock_transfer(key(), TransferId(9)));
        assert_eq!(
            dir.abort_clear(key(), TransferId(5)),
            CasOutcome::Lost { current: Fence(1) },
            "a stale abort of transfer 5 leaves transfer 9's lock intact"
        );
        assert_eq!(
            dir.head(key()).expect("record").in_transfer,
            Some(TransferId(9)),
            "the other saga's lock survives"
        );
    }

    #[test]
    fn abort_clear_on_an_unknown_key_is_a_genesis_loss() {
        let mut dir = DirectoryCore::new(TUNING);
        assert_eq!(
            dir.abort_clear(key(), TransferId(5)),
            CasOutcome::Lost {
                current: Fence::GENESIS
            },
        );
    }

    #[test]
    fn cas_on_unknown_keys_loses_at_genesis() {
        let mut dir = DirectoryCore::new(TUNING);
        assert_eq!(
            dir.commit_cas(key(), Fence(1), shard(1), NOW),
            CasOutcome::Lost {
                current: Fence::GENESIS
            }
        );
        assert_eq!(
            dir.abort_cas(key(), Fence(1)),
            CasOutcome::Lost {
                current: Fence::GENESIS
            }
        );
    }

    #[test]
    fn entries_iterate_in_key_order_for_the_oracle() {
        let mut dir = DirectoryCore::new(TUNING);
        let k1 = DirectoryKey::Session(SessionId(1));
        let k2 = DirectoryKey::Session(SessionId(2));
        let _ = dir.grant(k2, shard(2), Fence(1), NOW);
        let _ = dir.grant(k1, shard(1), Fence(1), NOW);
        let keys: Vec<DirectoryKey> = dir.entries().map(|(k, _)| *k).collect();
        assert_eq!(keys, vec![k1, k2], "BTreeMap order, deterministic");
    }

    #[test]
    fn due_within_is_inert_at_zero_and_finds_a_multiple_among_the_periods() {
        // The shared cadence guard (D-3): disarmed at interval 0 (nothing is divided by 0); otherwise true exactly where
        // one of the covered periods is a multiple of the interval. A pass that covers none counts as one of one period.
        assert!(!due_within(0, 5, 1), "interval 0 ⇒ INERT, never due");
        assert!(!due_within(0, 5, 100), "whatever the pass covers");
        assert!(
            due_within(2, 0, 1),
            "genesis tick 0 is a multiple of everything"
        );
        for covers in [0, 1] {
            assert!(due_within(2, 4, covers), "on a multiple ⇒ due");
            assert!(!due_within(2, 5, covers), "off a multiple ⇒ not due");
        }
        // The periods 11, 12 and 13, and then 10 to 13.
        assert!(!due_within(10, 13, 3), "10 is not among them");
        assert!(due_within(10, 13, 4), "10 is among them");
    }

    #[test]
    fn validate_self_fence_cadence_guards_the_grace_against_the_recheck_cadence() {
        // INERT (grace 0) always passes — no self-fence to mis-provision (recheck value irrelevant).
        assert_eq!(validate_self_fence_cadence(0, 0), Ok(()));
        assert_eq!(validate_self_fence_cadence(0, 200), Ok(()));
        // Armed but NO confirmation channel ⇒ rejected (would self-fence the instant the grace elapses).
        assert_eq!(
            validate_self_fence_cadence(150, 0),
            Err(SelfFenceCadenceError::NoConfirmationChannel { grace: 150 })
        );
        // Armed with too small a grace vs the recheck cadence ⇒ rejected (the review's mass-fence trip:
        // grace 120 < 2 * recheck 200 = 400; a healthy holder would self-fence with no partition).
        assert_eq!(
            validate_self_fence_cadence(120, 200),
            Err(SelfFenceCadenceError::GraceBelowRecheckMargin {
                grace: 120,
                recheck: 200
            })
        );
        // Armed with the two-recheck margin ⇒ OK (the rigs' grace 5 vs recheck 2: 5 >= 4).
        assert_eq!(validate_self_fence_cadence(5, 2), Ok(()));
    }

    // ---- D-3 Slice 0: DirectoryTuning::validate (the lease-liveness ordering chain) ----------------

    #[test]
    fn directory_tuning_default_and_a_prod_config_validate() {
        assert_eq!(DirectoryTuning::default().validate(), Ok(()));
        // A representative prod config: heartbeat every ttl/4, 4 renews fit the ttl exactly, and the reassign
        // horizon ttl+max = 300 strictly outlasts a THETA_MAX-throttled self-fence (2*130 = 260 < 300).
        let prod = DirectoryTuning {
            lease_ttl_ticks: 100,
            lease_renew_interval_ticks: 25,
            min_renews_before_lapse: 4,
            self_fence_grace_ticks: 130,
            max_self_fence_grace_ticks: 200,
            reaper_interval_ticks: 8,
            recovery_grace_ticks: 200,
        };
        assert_eq!(prod.validate(), Ok(()));
    }

    #[test]
    fn cloud_tuning_is_derived_coherent_and_scales_with_tick_hz() {
        // Slice 2: the DERIVED cloud set is ACTIVE (renew != 0, unlike the inert default) and satisfies every
        // validate() ordering — exercising the ACTIVE branch the dev default leaves vacuous.
        let c = DirectoryTuning::cloud(50);
        assert_eq!(c.lease_ttl_ticks, 100);
        assert_eq!(c.lease_renew_interval_ticks, 25);
        assert_eq!(c.min_renews_before_lapse, 4);
        assert_eq!(c.self_fence_grace_ticks, 150);
        assert_eq!(c.max_self_fence_grace_ticks, 250); // 5*hz — the split-brain reassign budget (was hz)
        assert_eq!(c.reaper_interval_ticks, 10);
        assert_eq!(c.recovery_grace_ticks, 200);
        assert_eq!(c.validate(), Ok(()));
        assert_ne!(
            c.lease_renew_interval_ticks, 0,
            "cloud is ACTIVE — the whole point vs the inert default"
        );
        // renew*min == ttl (the heartbeat exactly fits the TTL).
        assert_eq!(
            c.lease_renew_interval_ticks * c.min_renews_before_lapse as u64,
            c.lease_ttl_ticks
        );
        // The Strong-AND split-brain inequality holds with POSITIVE margin: the reassign horizon (ttl+max=350)
        // STRICTLY outlasts a THETA_MAX-throttled self-fence (2*150=300), by exactly hz (1 s) @50Hz.
        assert!(
            THETA_MAX * c.self_fence_grace_ticks < c.lease_ttl_ticks + c.max_self_fence_grace_ticks
        );
        assert_eq!(
            (c.lease_ttl_ticks + c.max_self_fence_grace_ticks)
                - THETA_MAX * c.self_fence_grace_ticks,
            50,
        );
        // Derived from tick_hz → coherent at EVERY shipped rate, including low-hz where the hz/5 reaper
        // (and hz/2 renew) would otherwise floor to 0 (the `floor1` guard keeps them ≥ 1, never inert).
        for hz in [10u32, 20, 50, 100, 144] {
            let d = DirectoryTuning::cloud(hz);
            assert_eq!(d.validate(), Ok(()), "cloud({hz}) must validate");
            assert_ne!(
                d.reaper_interval_ticks, 0,
                "reaper must floor to >= 1 at hz={hz}"
            );
            assert_ne!(
                d.lease_renew_interval_ticks, 0,
                "renew must floor to >= 1 at hz={hz}"
            );
        }
        // Exercise `floor1`'s CLAMP arm at runtime (the `{10,20,50}+` rates only hit the pass-through arm):
        // at hz=4, hz/5 = 0 would be inert, so floor1 raises the reaper to 1 (the `if x == 0 { 1 }` region).
        assert_eq!(DirectoryTuning::cloud(4).reaper_interval_ticks, 1);
    }

    /// ★ G-REASSIGN-HORIZON (F8-1; ruling PH59; the step 1 plan's §3.89 item 4): the reassign horizon is the reaper's
    /// `lease_ttl + max_self_fence_grace` where the renewals are armed, 7 s at each shipped rate, and 0 where they are
    /// off. PREDICTED before the run: 140 at 20 ticks a second, 350 at 50, 0 for the inert default.
    ///
    /// **Example.** On the cloud at 20 ticks a second, a crate's hand-over toward a galaxy whose shard died ends 140
    /// ticks after the first notice of the death; on a dev cluster with no renewals it ends at the abort budget.
    #[test]
    fn g_reassign_horizon_is_the_reapers_where_the_renewals_are_armed() {
        assert_eq!(
            (
                DirectoryTuning::cloud(20).reassign_horizon_ticks(),
                DirectoryTuning::cloud(50).reassign_horizon_ticks(),
                DirectoryTuning::default().reassign_horizon_ticks(),
            ),
            (140, 350, 0)
        );
    }

    #[test]
    fn cloud_node_self_fence_cadence_is_coherent() {
        // The node-side proactive self-fence uses the SAME grace + a hz/2 recheck; the cadence guard passes.
        let c = DirectoryTuning::cloud(50);
        assert_eq!(
            validate_self_fence_cadence(c.self_fence_grace_ticks, 25),
            Ok(())
        );
    }

    #[test]
    fn directory_tuning_rejects_a_too_sparse_renewal() {
        // 30 * 4 = 120 > 100: a heartbeat that cannot fit 4 renews in the TTL lapses a live holder.
        let t = DirectoryTuning {
            lease_renew_interval_ticks: 30,
            min_renews_before_lapse: 4,
            ..DirectoryTuning::default()
        };
        assert_eq!(
            t.validate(),
            Err(DirectoryTuningError::RenewTooSparse {
                interval: 30,
                renews: 4,
                product: 120,
                ttl: 100,
            })
        );
    }

    #[test]
    fn directory_tuning_rejects_a_self_fence_within_the_ttl() {
        // grace == ttl: the holder would self-fence before its lease even expires (too eager). The check
        // is gated on an ACTIVE heartbeat, so set a valid renew interval to reach it.
        let t = DirectoryTuning {
            lease_renew_interval_ticks: 10,
            self_fence_grace_ticks: 100,
            ..DirectoryTuning::default()
        };
        assert_eq!(
            t.validate(),
            Err(DirectoryTuningError::SelfFenceWithinTtl {
                ttl: 100,
                grace: 100,
            })
        );
    }

    #[test]
    fn directory_tuning_rejects_a_self_fence_racing_the_reassign() {
        // Strong-AND split-brain inequality: THETA_MAX(2) * grace must be STRICTLY < ttl + max. The
        // zero-margin EQUALITY (2*150 == 100+200) is REJECTED — a THETA_MAX-throttled holder self-fences
        // exactly as the orchestrator reassigns, no slack. Gated on an active heartbeat (renew != 0).
        let racing = DirectoryTuning {
            lease_renew_interval_ticks: 10,
            lease_ttl_ticks: 100,
            self_fence_grace_ticks: 150,
            max_self_fence_grace_ticks: 200,
            ..DirectoryTuning::default()
        };
        assert_eq!(
            racing.validate(),
            Err(DirectoryTuningError::SelfFenceRacesReassign {
                ttl: 100,
                grace: 150,
                max: 200,
                theta: THETA_MAX,
            })
        );
        // ONE tick of positive margin (2*150 = 300 < 100 + 201 = 301) → accepted.
        assert_eq!(
            DirectoryTuning {
                max_self_fence_grace_ticks: 201,
                ..racing
            }
            .validate(),
            Ok(())
        );
        // INERT (renew == 0) SUPPRESSES the guard even with numerically-racing graces — covers the
        // `active & (...)` false arm (HR5): a dev/in-process default is never rejected for its inert D-3.
        assert_eq!(
            DirectoryTuning {
                lease_renew_interval_ticks: 0,
                self_fence_grace_ticks: 10_000,
                max_self_fence_grace_ticks: 0,
                ..DirectoryTuning::default()
            }
            .validate(),
            Ok(())
        );
    }

    /// ★ G-LEASE-READ 2, THE AGE OF A RECORD (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5; written before its run). The
    /// shipped lease times at 20 ticks a second: a lease lives for 40 ticks, a holder goes on for 60 with no confirmation. The
    /// universe is at `1 000 + k` in this computer's own tick `k`, and now it is in its own tick 201. Required, exact:
    /// - a record confirms the lease from the moment of its renewal, and a renewal of 60 periods ago is the last that does;
    /// - one that lies up to a beat (10 ticks) ahead of the lease clock counts from now, and a later one says nothing;
    /// - one from before this computer's program began says nothing: another life of it renewed the lease;
    /// - where nobody renews or no holder ever stops the answer itself counts, and it is as old as a hang;
    /// - with no word of the universe's clock nobody can say how old the record is.
    ///
    /// PREDICTED before the rule: FAILS at the first record: each answer counts from its arrival.
    #[test]
    fn g_lease_read_2_a_record_is_as_old_as_its_renewal() {
        let terms = LeaseTerms {
            ttl: 40,
            renew: 10,
            grace: 60,
        };
        let heard_at = |own: u64| LeaseClock::known(TickId(own), UniverseTick(1_000 + own));
        let old = heard_at(200);
        let at = |terms: LeaseTerms, renewed: u64, own: u64, passed: u64, leases: &LeaseClock| {
            let record = OwnerRecord {
                authority: shard(1),
                fence: Fence(1),
                lease_expires: UniverseTick(renewed + 40),
                in_transfer: None,
            };
            let clock = ClockSample {
                local_tick: TickId(own),
                passed,
                ..ClockSample::default()
            };
            terms.confirmed_at(&record, &clock, leases)
        };
        let some = |own: u64| Some(TickId(own));
        assert_eq!(
            [1_200, 1_170, 1_141, 1_140, 900].map(|tick| at(terms, tick, 201, 1, &old)),
            [some(200), some(170), some(141), None, None],
            "[G-LEASE-READ 2] renewed 1, 31, 60, 61 and 301 periods ago"
        );
        assert_eq!(
            [1_202, 1_211, 1_212, 9_000].map(|tick| at(terms, tick, 201, 1, &old)),
            [some(201), some(201), None, None],
            "[G-LEASE-READ 2] renewed 1, 10, 11 and 7 799 ticks ahead of the lease clock"
        );
        let young = heard_at(5);
        assert_eq!(
            [1_001, 1_000, 999].map(|tick| at(terms, tick, 6, 1, &young)),
            [some(1), some(0), None],
            "[G-LEASE-READ 2] renewed in the first period of this computer's program, at its start, and before it"
        );
        let unheard = LeaseClock::default();
        assert_eq!(
            [
                at(LeaseTerms { renew: 0, ..terms }, 900, 201, 1, &old),
                at(LeaseTerms { grace: 0, ..terms }, 900, 201, 1, &old),
                at(LeaseTerms { grace: 0, ..terms }, 900, 201, 5, &old),
                at(terms, 1_200, 201, 1, &unheard),
            ],
            [some(201), some(201), some(197), None],
            "[G-LEASE-READ 2] nobody renews; no holder stops; no holder stops, behind a hang of four periods; no word of the clock"
        );
    }

    // ── D-6 (D-alpha): the per-tick durability DELTA set ─────────────────────────────────────────────
    // Every mutator arm that CHANGES a row stages a delta (`Some` = PUT, `None` = DELETE); every NO-CHANGE
    // arm (Refused/Lost/false/UnknownKey) stages NOTHING. The group-commit barrier drains the set once per
    // tick; these pins guarantee the incremental reconcile carries exactly the rows that moved.

    #[test]
    fn grant_fresh_stages_a_put_of_the_new_record() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.has_dirty(), "a fresh grant is a durable change");
        let head = dir.head(key()).expect("record");
        let dirty = dir.take_dirty();
        assert_eq!(
            dirty.get(&key()),
            Some(&Some(head)),
            "the staged PUT is the current record"
        );
        assert!(!dir.has_dirty(), "take_dirty cleared the set");
        assert!(dir.take_dirty().is_empty(), "a second drain is empty");
    }

    #[test]
    fn grant_idempotent_lease_refresh_stages_a_put() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty(); // clear the create
        let _ = dir.grant(key(), shard(1), Fence(1), UniverseTick(80)); // re-grant: lease moves
        let head = dir.head(key()).expect("record");
        assert_eq!(head.lease_expires, UniverseTick(180));
        assert_eq!(
            dir.take_dirty().get(&key()),
            Some(&Some(head)),
            "the refreshed lease is a durable delta"
        );
    }

    #[test]
    fn grant_higher_fence_replace_stages_the_new_owner() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty();
        let _ = dir.grant(key(), shard(2), Fence(5), NOW);
        let head = dir.head(key()).expect("record");
        assert_eq!(head.fence, Fence(5));
        assert_eq!(dir.take_dirty().get(&key()), Some(&Some(head)));
    }

    #[test]
    fn grant_refused_arms_stage_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(5), NOW);
        let _ = dir.take_dirty();
        // equal-fence different-owner, and stale-fence — both Refused.
        let _ = dir.grant(key(), shard(2), Fence(5), NOW);
        let _ = dir.grant(key(), shard(2), Fence(4), NOW);
        assert!(!dir.has_dirty(), "a refused grant changes no row");
        // refused-while-locked is the third Refused arm (in_transfer.is_some()).
        let _ = dir.lock_transfer(key(), TransferId(1));
        let _ = dir.take_dirty();
        let _ = dir.grant(key(), shard(9), Fence(99), NOW);
        assert!(!dir.has_dirty(), "a grant onto a locked key changes no row");
    }

    #[test]
    fn renew_match_stages_a_put_mismatch_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty();
        assert!(dir.renew(key(), Fence(1), UniverseTick(80)));
        let head = dir.head(key()).expect("record");
        assert_eq!(
            dir.take_dirty().get(&key()),
            Some(&Some(head)),
            "decision A: the heartbeat renew is a durable delta"
        );
        assert!(!dir.renew(key(), Fence(99), NOW), "fence mismatch");
        assert!(!dir.has_dirty(), "a no-op renew stages nothing");
    }

    #[test]
    fn lock_transfer_stages_a_put_relock_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty();
        assert!(dir.lock_transfer(key(), TransferId(1)));
        let head = dir.head(key()).expect("record");
        assert_eq!(head.in_transfer, Some(TransferId(1)));
        assert_eq!(dir.take_dirty().get(&key()), Some(&Some(head)));
        assert!(!dir.lock_transfer(key(), TransferId(2)), "already locked");
        assert!(!dir.has_dirty(), "a refused lock stages nothing");
    }

    #[test]
    fn commit_cas_won_stages_lost_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty();
        let _ = dir.commit_cas(key(), Fence(1), shard(2), NOW); // Won: flips owner, bumps fence
        let head = dir.head(key()).expect("record");
        assert_eq!(head.authority, shard(2));
        assert_eq!(dir.take_dirty().get(&key()), Some(&Some(head)));
        let _ = dir.commit_cas(key(), Fence(1), shard(3), NOW); // stale expected → Lost
        assert!(!dir.has_dirty(), "a lost CAS changes no row");
    }

    #[test]
    fn abort_cas_won_stages_the_bumped_unlocked_record() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.lock_transfer(key(), TransferId(1));
        let _ = dir.take_dirty();
        let _ = dir.abort_cas(key(), Fence(1)); // Won: bumps fence, clears lock
        let head = dir.head(key()).expect("record");
        assert_eq!(head.in_transfer, None);
        assert_eq!(head.fence, Fence(2));
        assert_eq!(dir.take_dirty().get(&key()), Some(&Some(head)));
        let _ = dir.abort_cas(key(), Fence(1)); // stale → Lost
        assert!(!dir.has_dirty());
    }

    #[test]
    fn abort_clear_won_stages_the_unlocked_record_redrive_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.lock_transfer(key(), TransferId(7));
        let _ = dir.take_dirty();
        let _ = dir.abort_clear(key(), TransferId(7)); // Won: clears lock, fence-neutral
        let head = dir.head(key()).expect("record");
        assert_eq!(head.in_transfer, None);
        assert_eq!(head.fence, Fence(1), "abort_clear is fence-neutral");
        assert_eq!(dir.take_dirty().get(&key()), Some(&Some(head)));
        let _ = dir.abort_clear(key(), TransferId(7)); // lock already cleared → Lost
        assert!(!dir.has_dirty(), "a re-driven terminal stages nothing");
    }

    #[test]
    fn revoke_stages_a_delete_refused_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        let _ = dir.take_dirty();
        assert_eq!(dir.revoke(key(), Fence(1)), RevokeOutcome::Revoked);
        assert_eq!(
            dir.take_dirty().get(&key()),
            Some(&None),
            "revoke stages a DELETE (the COMP-2 anti-zombie)"
        );
        // wrong-fence refuse + unknown-key on a now-absent record stage nothing.
        let _ = dir.grant(key(), shard(1), Fence(3), NOW);
        let _ = dir.take_dirty();
        let _ = dir.revoke(key(), Fence(99)); // Refused
        let _ = dir.revoke(DirectoryKey::Realm(RealmId::Planet(1)), Fence(1)); // UnknownKey
        assert!(!dir.has_dirty());
    }

    #[test]
    fn cas_on_a_missing_key_stages_nothing() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.commit_cas(key(), Fence(1), shard(1), NOW); // None → Lost
        let _ = dir.abort_cas(key(), Fence(1)); // None → Lost
        let _ = dir.abort_clear(key(), TransferId(1)); // None → Lost
        assert!(!dir.has_dirty(), "a CAS on an absent key changes no row");
    }

    #[test]
    fn within_tick_changes_to_one_key_collapse_to_one_delta() {
        let mut dir = DirectoryCore::new(TUNING);
        let _ = dir.grant(key(), shard(1), Fence(1), NOW);
        assert!(dir.renew(key(), Fence(1), UniverseTick(80)));
        assert!(dir.lock_transfer(key(), TransferId(1)));
        let head = dir.head(key()).expect("record");
        let dirty = dir.take_dirty();
        assert_eq!(dirty.len(), 1, "three mutations on one key → one delta");
        assert_eq!(
            dirty.get(&key()),
            Some(&Some(head)),
            "the last write wins (locked, lease-refreshed)"
        );
    }

    #[test]
    fn restore_starts_with_no_pending_deltas() {
        let rec = OwnerRecord {
            authority: shard(1),
            fence: Fence(3),
            lease_expires: UniverseTick(200),
            in_transfer: None,
        };
        let dir = DirectoryCore::restore(TUNING, [(key(), rec)], Fence::GENESIS);
        assert!(
            !dir.has_dirty(),
            "restored rows are already durable — they owe no delta"
        );
    }

    /// ★ G-WATER (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (f); written before its run, after the build: it
    /// reads the new staging call). A revoke at fence 9 sets the water and marks it changed once; a revoke at 3 after
    /// it leaves 9 and marks nothing; a refused revoke (another fence, or a lock) and an unknown key move nothing; a
    /// first grant asked at 1 starts at 10, and one asked at 50 takes 50; a restore with a water starts its first
    /// grants past it and marks nothing.
    ///
    /// Example: the reaper revokes a hull's key at fence 9. System 7's new shard asks for the key at fence 1 and gets
    /// fence 10, so a row of the hull's earlier life reads as older.
    #[test]
    fn g_water_a_revoke_raises_the_water_and_a_first_grant_starts_past_it() {
        let other = DirectoryKey::Realm(RealmId::Planet(1));
        let third = DirectoryKey::Realm(RealmId::Planet(2));
        let mut dir = DirectoryCore::new(TUNING);
        let at_birth = (dir.water(), dir.take_water());
        let _ = dir.grant(key(), shard(1), Fence(9), NOW);
        let _ = dir.grant(other, shard(1), Fence(3), NOW);
        let revoked_at_nine = dir.revoke(key(), Fence(9));
        let after_nine = (dir.water(), dir.take_water(), dir.take_water());
        let revoked_at_three = dir.revoke(other, Fence(3));
        let after_three = (dir.water(), dir.take_water());
        let _ = dir.grant(third, shard(1), Fence(1), NOW);
        let third_head = dir.head(third).expect("granted");
        let wrong_fence = dir.revoke(third, Fence(99));
        let _ = dir.lock_transfer(third, TransferId(5));
        let locked_head = dir.head(third).expect("locked");
        let locked = dir.revoke(third, third_head.fence);
        let unknown = dir.revoke(other, Fence(3));
        let after_refusals = (dir.water(), dir.take_water());
        let first_grants = (
            dir.grant(key(), shard(2), Fence(1), NOW),
            dir.head(key()).map(|record| record.fence),
            dir.grant(other, shard(2), Fence(50), NOW),
            dir.head(other).map(|record| record.fence),
        );
        let mut restored =
            DirectoryCore::restore(TUNING, Vec::<(DirectoryKey, OwnerRecord)>::new(), Fence(12));
        let restored_reading = (
            restored.water(),
            restored.take_water(),
            restored.has_dirty(),
        );
        let _ = restored.grant(key(), shard(1), Fence(1), NOW);
        assert_eq!(
            (
                at_birth,
                (revoked_at_nine, after_nine),
                (revoked_at_three, after_three),
                third_head.fence,
                (wrong_fence, locked, unknown),
                after_refusals,
                first_grants,
                restored_reading,
                restored.head(key()).map(|record| record.fence),
            ),
            (
                (Fence::GENESIS, None),
                (RevokeOutcome::Revoked, (Fence(9), Some(Fence(9)), None)),
                (RevokeOutcome::Revoked, (Fence(9), None)),
                Fence(10),
                (
                    RevokeOutcome::Refused {
                        current: third_head
                    },
                    RevokeOutcome::Refused {
                        current: locked_head
                    },
                    RevokeOutcome::UnknownKey
                ),
                (Fence(9), None),
                (
                    GrantOutcome::Granted,
                    Some(Fence(10)),
                    GrantOutcome::Granted,
                    Some(Fence(50))
                ),
                (Fence(12), None, false),
                Some(Fence(13)),
            ),
            "[G-WATER] the water keeps the largest revoked fence, and a first grant starts past it"
        );
    }

    /// One of 32 keys of one of the four families.
    fn drawn_key(state: &mut u64) -> DirectoryKey {
        use vd_core::EntityId;
        use vd_core::entity_kind::EntityKind;
        let i = draw(state) % 32;
        match draw(state) % 4 {
            0 => DirectoryKey::Session(SessionId(u128::from(i))),
            1 => DirectoryKey::Entity(EntityId::pack(EntityKind::Player, 1, i, 0)),
            2 => DirectoryKey::Realm(RealmId::System(i)),
            _ => DirectoryKey::Ship(EntityId::pack(EntityKind::Ship, 1, i, 0)),
        }
    }

    /// One of eight holders: a gateway (nodes 0 and 1) or a shard (nodes 2 to 7).
    fn drawn_holder(state: &mut u64) -> AuthorityRef {
        match draw(state) % 8 {
            n @ 0..=1 => AuthorityRef::Gateway(NodeId(n)),
            n => AuthorityRef::Shard(NodeId(n)),
        }
    }

    /// One drawn call of the directory on `key`, at the fence of its head (1 where it has none), with `holder` where
    /// the call names one: a grant at the next fence (three in ten) or at the same one, a renewal, a lock, a commit, an
    /// abort of each form, a revoke.
    fn drawn_call(
        dir: &mut DirectoryCore,
        state: &mut u64,
        key: DirectoryKey,
        holder: AuthorityRef,
        now: UniverseTick,
    ) {
        let fence = dir.head(key).map_or(Fence(1), |record| record.fence);
        match draw(state) % 10 {
            0..=2 => {
                let _ = dir.grant(key, holder, fence.next(), now);
            }
            3 => {
                let _ = dir.grant(key, holder, fence, now);
            }
            4 => {
                let _ = dir.renew(key, fence, now);
            }
            5 => {
                let _ = dir.lock_transfer(key, TransferId(1));
            }
            6 => {
                let _ = dir.commit_cas(key, fence, holder, now);
            }
            7 => {
                let _ = dir.abort_cas(key, fence);
            }
            8 => {
                let _ = dir.abort_clear(key, TransferId(1));
            }
            _ => {
                let _ = dir.revoke(key, fence);
            }
        }
    }

    /// What the holder index answers, by one pass over the record (the forms before F8-9): the realm holders, the
    /// session gateways, and each node's realm keys and hull keys.
    type ByPass = (
        Vec<NodeId>,
        Vec<NodeId>,
        BTreeMap<NodeId, Vec<DirectoryKey>>,
    );

    fn by_pass(dir: &DirectoryCore) -> ByPass {
        let mut holders = BTreeSet::new();
        let mut gateways = BTreeSet::new();
        let mut reapable: BTreeMap<NodeId, Vec<DirectoryKey>> = BTreeMap::new();
        for (key, record) in dir.entries() {
            let node = record.authority.node();
            match (key, record.authority) {
                (DirectoryKey::Realm(_), _) => {
                    let _ = holders.insert(node);
                    reapable.entry(node).or_default().push(*key);
                }
                (DirectoryKey::Ship(_), _) => reapable.entry(node).or_default().push(*key),
                (DirectoryKey::Session(_), AuthorityRef::Gateway(gateway)) => {
                    let _ = gateways.insert(gateway);
                }
                (DirectoryKey::Session(_) | DirectoryKey::Entity(_), _) => {}
            }
        }
        (
            holders.into_iter().collect(),
            gateways.into_iter().collect(),
            reapable,
        )
    }

    /// The same three answers, read from the holder index (the drawn holders are nodes 0 to 7).
    fn by_index(dir: &DirectoryCore) -> ByPass {
        let reapable = (0..8)
            .map(|n| {
                (
                    NodeId(n),
                    dir.reapable_keys_of(NodeId(n)).collect::<Vec<_>>(),
                )
            })
            .filter(|(_, keys)| !keys.is_empty())
            .collect();
        (dir.realm_holders(), dir.session_gateways(), reapable)
    }

    /// ★ G-HOLDER-EXACT (F8-9; ruling PH82; the step 1 plan's §3.112 item 4 gate 1): 400 random calls of the directory
    /// in each of 50 runs, over 32 keys of each family and eight holders (two gateways, six shards). After each call:
    /// - the holder index is exactly the index of the records, and its three answers are those of one pass over the
    ///   record (the forms before F8-9);
    /// - the count of roster changes grew exactly where the set of the realm holders changed;
    /// - the set of the nodes that gained a key names the new holder exactly where a realm key or a hull key took one.
    ///
    /// At the end of each run a restore of the records builds the same index, and its set of the nodes that gained a
    /// key names each holder of a realm key or a hull key (a new orchestrator asks the launcher about each one). The
    /// last claim shows that the runs are not empty: each kind of change of a holder came more than a hundred times.
    #[test]
    fn g_holder_exact_the_index_follows_each_change_of_a_holder() {
        let (mut first, mut moved, mut left, mut roster) = (0u64, 0u64, 0u64, 0u64);
        for seed in 1..=50u64 {
            let mut state = seed;
            let mut dir = DirectoryCore::new(TUNING);
            for call in 0..400u64 {
                let key = drawn_key(&mut state);
                let holder = drawn_holder(&mut state);
                let now = UniverseTick(call);
                let was = dir.head(key).map(|record| record.authority);
                let (holders, changes) = (dir.realm_holders(), dir.roster_changes());
                drawn_call(&mut dir, &mut state, key, holder, now);
                let is = dir.head(key).map(|record| record.authority);
                first += u64::from(was.is_none() & is.is_some());
                moved += u64::from(was.is_some() & is.is_some() & (was != is));
                left += u64::from(was.is_some() & is.is_none());
                let roster_moved = dir.realm_holders() != holders;
                roster += u64::from(roster_moved);
                let reapable = matches!(key, DirectoryKey::Realm(_) | DirectoryKey::Ship(_));
                let gained: BTreeSet<NodeId> = is
                    .filter(|_| reapable & (was != is))
                    .map(AuthorityRef::node)
                    .into_iter()
                    .collect();
                assert_eq!(
                    (
                        dir.holder_index_is_exact(),
                        by_index(&dir),
                        dir.roster_changes() > changes,
                        dir.take_gained(),
                    ),
                    (true, by_pass(&dir), roster_moved, gained),
                    "(seed {seed}, call {call}: the index is exact; its answers are the pass's; the roster's count \
                     grew where the holders changed; the node that gained a key)"
                );
            }
            let mut restored = DirectoryCore::restore(
                TUNING,
                dir.entries().map(|(key, record)| (*key, *record)),
                dir.water(),
            );
            let holders: BTreeSet<NodeId> = by_pass(&dir).2.keys().copied().collect();
            assert_eq!(
                (
                    restored.holder_index_is_exact(),
                    by_index(&restored),
                    restored.take_gained()
                ),
                (true, by_index(&dir), holders),
                "(seed {seed}: a restore builds the same index and names each holder)"
            );
        }
        let least = first.min(moved).min(left).min(roster);
        assert!(
            least > 100,
            "each kind of change came: {first} first holders, {moved} moves, {left} ends, {roster} changes of the \
             roster"
        );
    }

    /// ★ G-ROSTER-CHANGES (F8-9; ruling PH82; the step 1 plan's §3.112 item 4 gate 2): the count of roster changes,
    /// call by call, and the roster after each one. It grows at a node's first realm key and where its last one leaves
    /// (by a commit or by a revoke). It stays at a second realm key, at a renewal, at a lock, at a commit from a node
    /// that keeps another realm to a node that holds one, at a hull's key and at a session.
    #[test]
    fn g_roster_changes_the_count_grows_where_a_node_takes_its_first_realm_or_loses_its_last() {
        let realm = |i| DirectoryKey::Realm(RealmId::System(i));
        let hull = DirectoryKey::Ship(vd_core::EntityId::pack(
            vd_core::entity_kind::EntityKind::Ship,
            1,
            1,
            0,
        ));
        let mut dir = DirectoryCore::new(TUNING);
        let mut seen: Vec<(&str, u64, Vec<u64>)> = Vec::new();
        let mut read = |call: &'static str, dir: &DirectoryCore| {
            let holders = dir.realm_holders().into_iter().map(|node| node.0).collect();
            seen.push((call, dir.roster_changes(), holders));
        };
        read("the start", &dir);
        let _ = dir.grant(realm(1), shard(3), Fence(1), NOW);
        read("node 3 takes its first realm", &dir);
        let _ = dir.grant(realm(2), shard(3), Fence(1), NOW);
        read("node 3 takes a second realm", &dir);
        let _ = dir.renew(realm(1), Fence(1), NOW);
        let _ = dir.lock_transfer(realm(1), TransferId(9));
        let _ = dir.grant(hull, shard(6), Fence(1), NOW);
        let _ = dir.grant(key(), AuthorityRef::Gateway(NodeId(9)), Fence(1), NOW);
        read("a renewal, a lock, a hull's key, a session", &dir);
        let _ = dir.commit_cas(realm(1), Fence(1), shard(4), NOW);
        read("realm 1 moves to node 4, its first", &dir);
        let _ = dir.grant(realm(3), shard(4), Fence(1), NOW);
        let _ = dir.commit_cas(realm(3), Fence(1), shard(3), NOW);
        read("realm 3 moves between two nodes that keep another", &dir);
        let _ = dir.commit_cas(realm(1), Fence(2), shard(3), NOW);
        read("node 4 gives up its last realm", &dir);
        for i in [1, 2, 3] {
            let fence = dir.head(realm(i)).expect("held").fence;
            let _ = dir.revoke(realm(i), fence);
        }
        read("node 3 loses its three realms", &dir);
        assert_eq!(
            seen,
            [
                ("the start", 0, vec![]),
                ("node 3 takes its first realm", 1, vec![3]),
                ("node 3 takes a second realm", 1, vec![3]),
                ("a renewal, a lock, a hull's key, a session", 1, vec![3]),
                ("realm 1 moves to node 4, its first", 2, vec![3, 4]),
                (
                    "realm 3 moves between two nodes that keep another",
                    2,
                    vec![3, 4]
                ),
                ("node 4 gives up its last realm", 3, vec![3]),
                ("node 3 loses its three realms", 4, vec![]),
            ],
            "[G-ROSTER-CHANGES] (the call, the count, the roster)"
        );
    }

    /// ★ G-HEADS-MOVED (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4 gate 6; written before its run): THE
    /// DIRECTORY NAMES EACH REALM WHOSE KEY CHANGED ITS HOLDER, once, and no other one.
    /// (a) Call by call, after each one: a first grant, a commit to another shard and a revoke name their realm; two
    ///     changes between two reads name both realms; a renewal, a lock, a refused revoke, an abort, a grant at the
    ///     same holder, a commit to the same holder, and a hull's, a player's and a session's key name none; a restore
    ///     names each realm that has a key.
    /// (b) 400 drawn calls in each of 50 runs, over 32 keys of each family and eight holders: after each call the names
    ///     are the realm of the call exactly where a realm's key took a holder, moved to another one or was revoked.
    ///
    /// PREDICTED on the scaffold (the directory names nothing): FAILS.
    ///
    /// **Example.** The home planet's computer dies, and a new one takes the home planet's key. The next sweep decides
    /// the home planet again, and no other realm.
    #[test]
    fn g_heads_moved_the_directory_names_each_realm_whose_key_changed_its_holder() {
        use vd_core::EntityId;
        use vd_core::entity_kind::EntityKind;
        let realm = |n: u64| DirectoryKey::Realm(RealmId::System(n));
        let thing = |kind: EntityKind| EntityId::pack(kind, 1, 1, 0);
        let mut dir = DirectoryCore::new(TUNING);
        let mut seen: Vec<(&str, Vec<u64>)> = Vec::new();
        let systems = |names: BTreeSet<RealmId>| -> Vec<u64> {
            (0..10)
                .filter(|n| names.contains(&RealmId::System(*n)))
                .collect()
        };
        let mut read = |call: &'static str, dir: &mut DirectoryCore| {
            seen.push((call, systems(dir.take_moved_realms())));
        };
        read("the start", &mut dir);
        let _ = dir.grant(realm(1), shard(3), Fence(1), NOW);
        read("a first grant", &mut dir);
        let _ = dir.renew(realm(1), Fence(1), NOW);
        let _ = dir.lock_transfer(realm(1), TransferId(9));
        let _ = dir.revoke(realm(1), Fence(1));
        let _ = dir.abort_clear(realm(1), TransferId(9));
        read("a renewal, a lock, a refused revoke, an abort", &mut dir);
        let _ = dir.grant(realm(1), shard(3), Fence(2), NOW);
        let _ = dir.commit_cas(realm(1), Fence(2), shard(3), NOW);
        read("a grant and a commit at the same holder", &mut dir);
        let _ = dir.grant(
            DirectoryKey::Ship(thing(EntityKind::Ship)),
            shard(3),
            Fence(1),
            NOW,
        );
        let _ = dir.grant(
            DirectoryKey::Entity(thing(EntityKind::Player)),
            shard(3),
            Fence(1),
            NOW,
        );
        let _ = dir.grant(key(), AuthorityRef::Gateway(NodeId(9)), Fence(1), NOW);
        read("a hull's key, a player's, a session's", &mut dir);
        let _ = dir.commit_cas(realm(1), Fence(3), shard(4), NOW);
        read("a commit to another shard", &mut dir);
        let _ = dir.grant(realm(2), shard(4), Fence(1), NOW);
        let _ = dir.revoke(realm(1), Fence(4));
        read("a first grant and a revoke", &mut dir);
        read("no call", &mut dir);
        let mut restored = DirectoryCore::restore(
            TUNING,
            dir.entries().map(|(key, record)| (*key, *record)),
            dir.water(),
        );
        read("a restore", &mut restored);
        assert_eq!(
            seen,
            [
                ("the start", vec![]),
                ("a first grant", vec![1]),
                ("a renewal, a lock, a refused revoke, an abort", vec![]),
                ("a grant and a commit at the same holder", vec![]),
                ("a hull's key, a player's, a session's", vec![]),
                ("a commit to another shard", vec![1]),
                ("a first grant and a revoke", vec![1, 2]),
                ("no call", vec![]),
                ("a restore", vec![2]),
            ],
            "[G-HEADS-MOVED (a)] (the call, the systems named since the last read)"
        );

        let (mut named, mut other) = (0u64, 0u64);
        for seed in 1..=50u64 {
            let mut state = seed;
            let mut dir = DirectoryCore::new(TUNING);
            for call in 0..400u64 {
                let key = drawn_key(&mut state);
                let holder = drawn_holder(&mut state);
                let was = dir.head(key).map(|record| record.authority);
                drawn_call(&mut dir, &mut state, key, holder, UniverseTick(call));
                let is = dir.head(key).map(|record| record.authority);
                let moved: BTreeSet<RealmId> = match key {
                    DirectoryKey::Realm(realm) if was != is => BTreeSet::from([realm]),
                    _ => BTreeSet::new(),
                };
                named += moved.len() as u64;
                other += u64::from(moved.is_empty() & (was != is));
                assert_eq!(
                    dir.take_moved_realms(),
                    moved,
                    "[G-HEADS-MOVED (b)] (seed {seed}, call {call} on {key:?}: the realms named)"
                );
            }
        }
        assert!(
            named.min(other) > 100,
            "{named} changes of a realm's holder, {other} changes of another key's holder"
        );
    }

    /// ★ G-EXTERIORS-MOVED (F8-14a; ruling PH83; the step 1 plan's §3.115 item 3 (c), written before its run): the
    /// directory names each realm whose exterior key took a holder since the last read, and how: from none (a grant),
    /// from another holder (a commit), or from the store (a restore).
    /// (a) One call after the other: the start names none; a first grant names the hull, granted; a renewal, a lock, a
    ///     refused revoke, an abort, a grant and a commit at the same holder name none; a commit to another shard names
    ///     it, committed; two changes between two reads (a commit, then a revoke and a new grant) name it once,
    ///     committed; a revoke names none, and the grant after it names the hull, granted; the key of the hull's realm, a
    ///     player's and a session's name none; a restore names each hull whose exterior key has a holder, restored
    ///     (★ CHANGED after the review of F8-14a's code: a restore read as a grant); a commit after the restore and before
    ///     the first read names its hull committed.
    /// (b) 400 drawn calls in each of 50 runs, over 32 keys of each family and eight holders: after each call the names
    ///     are the hull of the call exactly where its exterior key took a holder or moved to another one.
    ///
    /// The code before F8-14a has no such call, so this gate has no red run.
    ///
    /// **Example.** A ship flies from System 7 into the galaxy. The commit gives the ship's exterior key to the galaxy's
    /// shard, and the realm manager moves the ship's row in that tick. It reads no other ship.
    #[test]
    fn g_exteriors_moved_the_directory_names_each_hull_whose_exterior_key_took_a_holder() {
        use vd_core::EntityId;
        use vd_core::entity_kind::EntityKind;
        let ship = |n: u64| EntityId::pack(EntityKind::Ship, 1, n, 0);
        let exterior = |n: u64| DirectoryKey::Ship(ship(n));
        let mut dir = DirectoryCore::new(TUNING);
        use ExteriorChange::{Committed, Granted, Restored};
        let mut seen: Vec<(&str, BTreeMap<u64, ExteriorChange>)> = Vec::new();
        let mut read = |call: &'static str, dir: &mut DirectoryCore| {
            let named = dir.take_moved_exteriors();
            let hulls = (1..4).filter_map(|n| Some((n, *named.get(&RealmId::Ship(ship(n)))?)));
            let hulls: BTreeMap<u64, ExteriorChange> = hulls.collect();
            assert_eq!(
                hulls.len(),
                named.len(),
                "({call}: the call names hulls alone)"
            );
            seen.push((call, hulls));
        };
        read("the start", &mut dir);
        let _ = dir.grant(exterior(1), shard(3), Fence(1), NOW);
        read("a first grant", &mut dir);
        let _ = dir.renew(exterior(1), Fence(1), NOW);
        let _ = dir.lock_transfer(exterior(1), TransferId(9));
        let _ = dir.revoke(exterior(1), Fence(1));
        let _ = dir.abort_clear(exterior(1), TransferId(9));
        read("a renewal, a lock, a refused revoke, an abort", &mut dir);
        let _ = dir.grant(exterior(1), shard(3), Fence(2), NOW);
        let _ = dir.commit_cas(exterior(1), Fence(2), shard(3), NOW);
        read("a grant and a commit at the same holder", &mut dir);
        let _ = dir.commit_cas(exterior(1), Fence(3), shard(4), NOW);
        read("a commit to another shard", &mut dir);
        let _ = dir.commit_cas(exterior(1), Fence(4), shard(5), NOW);
        let _ = dir.revoke(exterior(1), Fence(5));
        let _ = dir.grant(exterior(1), shard(6), Fence(9), NOW);
        read("a commit, a revoke and a grant", &mut dir);
        let _ = dir.revoke(exterior(1), Fence(9));
        read("a revoke", &mut dir);
        let _ = dir.grant(exterior(1), shard(6), Fence(12), NOW);
        read("the grant after it", &mut dir);
        let inside = DirectoryKey::Realm(RealmId::Ship(ship(1)));
        let player = DirectoryKey::Entity(EntityId::pack(EntityKind::Player, 1, 1, 0));
        let _ = dir.grant(inside, shard(3), Fence(1), NOW);
        let _ = dir.grant(player, shard(3), Fence(1), NOW);
        let _ = dir.grant(key(), AuthorityRef::Gateway(NodeId(9)), Fence(1), NOW);
        read("the hull's realm, a player, a session", &mut dir);
        let _ = dir.grant(exterior(2), shard(3), Fence(1), NOW);
        let _ = dir.grant(exterior(3), shard(3), Fence(1), NOW);
        // The key's first grant starts past the water (F7-3), so the revoke names the fence of its head.
        let fence = dir.head(exterior(3)).expect("a holder").fence;
        assert_eq!(dir.revoke(exterior(3), fence), RevokeOutcome::Revoked);
        let restore = || {
            DirectoryCore::restore(
                TUNING,
                dir.entries().map(|(key, record)| (*key, *record)),
                dir.water(),
            )
        };
        read("a restore", &mut restore());
        let mut restored = restore();
        let fence = restored.head(exterior(2)).expect("a holder").fence;
        let _ = restored.commit_cas(exterior(2), fence, shard(4), NOW);
        read("a restore and a commit", &mut restored);
        let named =
            |hulls: &[(u64, ExteriorChange)]| hulls.iter().copied().collect::<BTreeMap<_, _>>();
        assert_eq!(
            seen,
            [
                ("the start", named(&[])),
                ("a first grant", named(&[(1, Granted)])),
                ("a renewal, a lock, a refused revoke, an abort", named(&[])),
                ("a grant and a commit at the same holder", named(&[])),
                ("a commit to another shard", named(&[(1, Committed)])),
                ("a commit, a revoke and a grant", named(&[(1, Committed)])),
                ("a revoke", named(&[])),
                ("the grant after it", named(&[(1, Granted)])),
                ("the hull's realm, a player, a session", named(&[])),
                ("a restore", named(&[(1, Restored), (2, Restored)])),
                (
                    "a restore and a commit",
                    named(&[(1, Restored), (2, Committed)])
                ),
            ],
            "[G-EXTERIORS-MOVED (a)] (the call, the hulls named since the last read, how each key got its holder)"
        );

        let (mut granted, mut moved, mut other) = (0u64, 0u64, 0u64);
        for seed in 1..=50u64 {
            let mut state = seed;
            let mut dir = DirectoryCore::new(TUNING);
            for call in 0..400u64 {
                let key = drawn_key(&mut state);
                let holder = drawn_holder(&mut state);
                let was = dir.head(key).map(|record| record.authority);
                drawn_call(&mut dir, &mut state, key, holder, UniverseTick(call));
                let is = dir.head(key).map(|record| record.authority);
                let named: BTreeMap<RealmId, ExteriorChange> = match (key, is) {
                    (DirectoryKey::Ship(ship), Some(_)) if was != is => {
                        let how = was.map_or(Granted, |_| Committed);
                        BTreeMap::from([(RealmId::Ship(ship), how)])
                    }
                    _ => BTreeMap::new(),
                };
                granted += u64::from(named.values().any(|how| *how == Granted));
                moved += u64::from(named.values().any(|how| *how == Committed));
                other += u64::from(named.is_empty() & (was != is));
                assert_eq!(
                    dir.take_moved_exteriors(),
                    named,
                    "[G-EXTERIORS-MOVED (b)] (seed {seed}, call {call} on {key:?}: the hulls named)"
                );
            }
        }
        assert!(
            granted.min(moved).min(other) > 100,
            "{granted} grants, {moved} moves and {other} other changes of a holder"
        );
    }
}
