//! RLM Step 3 — the orchestrator-side RUNTIME for the realm-lifecycle reconciler (spec
//! `scripts/rlm_step3_reconciler_spec.md` §2.4/§3.3). The PURE decision kernel lives in
//! [`vd_sim::rlm`]; this module is the Bevy glue that (3c) ingests re-asserted `RealmDemand`s into the
//! kernel's ledger, and (3d) EXECUTES the kernel's decisions against a [`RealmSpawner`] — the mem twin
//! in-process, a real cluster launcher in production. The DECIDE (pure, `vd_sim::rlm::reconcile`) and
//! EXECUTE (this file's [`RlmReconcilerRes::drive`]) halves are separate so the identical decision logic
//! drives both the deterministic harness and the async cluster.
//!
//! INERT by default: with `RlmTuning::reconcile_interval_ticks == 0` the reconcile sweep never runs, so an
//! orchestrator that does not opt in is byte-identical (the walk/canonical gate).

use std::collections::{BTreeMap, BTreeSet};

use bevy_ecs::prelude::{Res, ResMut, Resource};
use vd_sim::directory::{DirectoryCore, RevokeOutcome};
use vd_sim::io::{Inbound, MsgClass, RealmSpawner};
use vd_sim::rlm::{
    DemandLedger, LifecycleAction, RlmTuning, desired_alive, reconcile, running_live,
};
use vd_sim::runtime::InboundBox;
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::DirectoryKey;

use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::RealmPath;
use vd_core::{Fence, NodeId, UniverseTick};

/// Exponential-backoff cap: a launch-failure streak past this stops widening the retry window (`2^10 ×`
/// the spin-up cooldown) — the retry never hard-stops (a transient cluster-full self-heals) but never
/// hammers a permanently-unschedulable realm either.
const BACKOFF_CAP: u32 = 10;

/// RLM 5f — the ONE arming decision (Tier-A, both arms covered): resolve the orchestrator's [`RlmTuning`]
/// from the launcher's `--demand` flag. When `demand` is set the reconciler is ARMED with a live budget
/// whose launch-TTL is floored by the MEASURED process boot latency (so a slow real fork is never re-spun
/// mid-boot); when unset it is the fully-INERT default (`reconcile_interval_ticks == 0` ⇒ never sweeps ⇒
/// boot byte-identical). NOT a per-kind fork (HR3) — a value selection on ONE struct. The caller must
/// [`RlmTuning::validate`] the result and fail loud (mirrors the saga-budget validate at boot).
#[must_use]
pub fn resolve_rlm_tuning(
    demand: bool,
    tick_hz: u32,
    boot_ticks_p99: u64,
    settle: u64,
) -> RlmTuning {
    if demand {
        RlmTuning::cloud_with_boot(tick_hz, boot_ticks_p99, settle)
    } else {
        RlmTuning::default()
    }
}

/// The launch-set shape (RLM Step 5e): `path → { minted node → mint tick }` — both [`LaunchLedger::minted`]
/// and the crash-recovery seed a rebuilt orchestrator feeds [`RlmReconcilerRes::with_launch_seed`] (the
/// spawner's `launch_ledger_seed()` projection). ONE name for the shape (DRY), keyed by the lineage
/// [`RealmPath`] so it is galaxy-unique + deterministic.
pub type LaunchSeed = BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>>;

/// The EXECUTE-side launch bookkeeping (BUG-B): every node the reconciler minted per realm coord, so a
/// re-issue never orphans a prior node, plus the launch-failure backoff streak. Keyed by the lineage
/// [`RealmPath`] (`Ord`, deterministic). Drained by the launch-reconcile step when a head appears or a
/// minted node ages out of the spawner's live set (slice 3d).
#[derive(Default, Debug)]
pub struct LaunchLedger {
    /// `path → { minted node → mint tick }` — the SET of live launches per coord (never one overwriting
    /// ticket, so re-issuing a spawn cannot lose the prior node).
    pub minted: BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>>,
    /// The nodes a crash-recovery seed put here (2026-09-06): their mint ticks are from BEFORE the
    /// restart, so the first head seen after it would read as a fork of thousands of ticks (measured:
    /// 3,533 against a real 130-182) and poison the launch budget tuned from the gauge. They drain
    /// with their entries; a fresh mint is never in here.
    pub seeded: std::collections::BTreeSet<NodeId>,
    /// `path → consecutive launch failures` — the exponential-backoff streak (slice 3d).
    pub fail_streak: BTreeMap<RealmPath, u32>,
}

impl LaunchLedger {
    /// The live-launch view the kernel's [`vd_sim::rlm::reconcile`] reads as the "launching" fact (BUG-B):
    /// `path → { node → mint tick }`. Borrowed directly — it IS the source of truth for minted-not-leased.
    #[must_use]
    pub fn live(&self) -> &BTreeMap<RealmPath, BTreeMap<NodeId, UniverseTick>> {
        &self.minted
    }
}

/// The orchestrator's realm-lifecycle reconciler state (RLM Step 3). Holds the RAM demand ledger, the
/// launch bookkeeping, the timing budget, the [`RealmSpawner`] EXECUTE seam (`Box<dyn>` mirroring
/// `StoreRes`), the crash-quiesce watermark, and honesty counters surfaced in the admin snapshot.
#[derive(Resource)]
pub struct RlmReconcilerRes {
    ledger: DemandLedger,
    launches: LaunchLedger,
    tuning: RlmTuning,
    /// THE execute seam: the mem twin in-process, a real k8s launcher in prod. Object-safe (no
    /// per-monomorphization coverage debt — `io/mod.rs:444`), exactly like `StoreRes`.
    spawner: Box<dyn RealmSpawner + Send + Sync>,
    /// Crash-recovery freeze: teardown is blocked until `now >= rlm_quiesced_until` so a rebuilt
    /// orchestrator (empty ledger) never mass-reaps before demands re-accrue (mirror
    /// `liveness_quiesced_until`).
    rlm_quiesced_until: UniverseTick,

    /// The ruler switch, slice 4 — exterior crossings whose cell and launch record moved house.
    pub reparents_applied: u64,
    /// The ruler switch, slice 4 — reparents this reconciler could not resolve (counted, not assumed).
    pub reparents_unresolved: u64,
    /// `ExteriorMoved` statements pushed to session gateways (one per gateway per applied reparent).
    pub exterior_moves_told: u64,
    // ---- honesty counters (0 on a quiescent run; surfaced in the admin snapshot) ----
    /// `SpinUp` intents executed.
    pub spins_requested: u64,
    /// `spawn_realm` refusals (drives the backoff + the stuck alarm).
    pub spins_failed: u64,
    /// `Kill`s executed (a reclaimed realm).
    pub teardowns_reaped: u64,
    /// `ForceReap`s executed (a zombie cleaned — BUG-A).
    pub force_reaps: u64,
    /// Realm heads force-revoked because their holder is RETIRED by the launcher (a shard that died
    /// with the launcher's pod), demanded or not — foundation slice 5.
    pub retired_heads_reaped: u64,
    /// ★ F7-8 (ruling PH73; the step 1 plan's §3.103 item 3 (a)): the keys revoked with a force-reap — each `Realm` and
    /// `Ship` key of a holder whose realm head a force-reap of the same sweep revoked, except a key that a live hand-over
    /// owns. Monotone; 0 on a healthy run. The orchestrator's memory only: the admin's view does not name it.
    pub force_reap_keys_revoked: u64,
    /// Saga-class frames that did not decode to a `RealmDemand` payload (ROB honesty; 0 in a healthy run).
    pub undecodable_demands: u64,
    /// Demands whose SENDER the directory head does not show holding the demanded realm's PARENT or the
    /// realm ITSELF (own-coord keep-alive) — including demands whose realm resolves to no head at all.
    /// MEASURE-ONLY (owner ruling 2026-08-15, docs/design/owner_decisions_2026-08-15.md item 11): counted
    /// and warned, and the demand is processed UNCHANGED — the warm-ahead path must never eat a blind
    /// window. Refusal is deferred to cloud, where mTLS names the sender.
    pub demand_sender_mismatch: u64,
    /// Last sweep's desired-realm count (gauge).
    pub desired_gauge: u64,
    /// Last sweep's running-realm count (gauge).
    pub running_gauge: u64,
    /// RLM 5f-4: the MAX observed launch→head-up latency (universe ticks), monotone. The measured pod boot
    /// the launch-TTL is tuned from (`VD_BOOT_TICKS_P99`, 5f-4j); 0 until a demand-spawned head first
    /// appears. Surfaced in the admin snapshot (RlmView).
    boot_ticks_observed_max: u64,
    /// MONOTONE total of realm-sweeps where a pending arrival was the SOLE reason a realm stayed alive.
    /// ZERO on every healthy run — a healthy crossing's destination is already held up by the source
    /// shard's own keep-alive, so this only moves when that cover has lapsed and the arrival is genuinely
    /// the last thing standing between a player and a reaped destination.
    pub arrival_shield_vetoes: u64,
    /// How many realms the arrival shield is holding up RIGHT NOW (last sweep's gauge).
    pub arrival_shield_gauge: u64,
    /// MONOTONE count of hand-offs whose arrival shield ran out of budget and was lifted. `> 0` means a
    /// hand-off is wedged and a player may have been dropped onto the orphan-recovery path — the loudest
    /// number in this struct, and 0 in every healthy run.
    pub arrivals_shield_expired: u64,
    /// ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 3 (b)): how many hand-overs want a realm RIGHT NOW because they
    /// wait for its owner (the thing's holder dead, the thing's flushed place in that realm; last sweep's gauge). 0 on a
    /// healthy run.
    pub arrival_waits_gauge: u64,
    /// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (b)): MONOTONE count of the cells that the reconciler made
    /// for the realms that hand-overs wait for (and for the realms above them), from the lineage that its ledger names.
    /// 0 on a healthy run with no restart.
    pub want_cells_made: u64,
    /// ★ F8-12: MONOTONE count of the waited realms, sweep by sweep, that no cell's path named (nothing made; the next
    /// sweep looks again). 0 on a healthy run.
    pub want_cells_unnamed: u64,
    /// Which hand-offs have already been alarmed about, so a wedged one alarms once rather than every
    /// sweep forever. Pruned each sweep to the still-expiring set — bounded by the live saga count.
    arrivals_shield_expired_seen: std::collections::BTreeSet<vd_core::TransferId>,
    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (e)): the launcher's live set, read once at the start of
    /// each sweep, with the nodes that the sweep's own spin-ups mint and without those that its kills end. The clock's
    /// dynamic peers and `reconcile_launches` read it; a node in it at one sweep and not at the next has retired.
    live_seen: BTreeSet<NodeId>,
    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (b)): each node that a kill of the last sweep ended. It
    /// left `live_seen` in that sweep, so the difference of the two live sets does not show it: the next sweep asks
    /// about it.
    ask_next: BTreeSet<NodeId>,
    /// ★ F8-9: each node that retired and still holds a realm key or a hull key. The launcher's reaper reads the keys
    /// of these nodes alone; a node leaves the set where it holds no such key. Empty in the steady state.
    retired_holding: BTreeSet<NodeId>,
    /// ★ F8-9: MONOTONE count of the keys that the launcher's reaper read (G-REAP-QUIET). 0 in the steady state.
    pub reaper_keys_read: u64,
}

impl RlmReconcilerRes {
    /// Build the reconciler around a validated tuning + an execute-seam spawner. `rlm_quiesced_until` is
    /// `0` (no freeze) at a cold boot; the crash-restart path re-arms it (slice 3e). Genesis/inert boot →
    /// an EMPTY launch seed (byte-identical); the crash-restart path uses [`with_launch_seed`].
    #[must_use]
    pub fn new(
        tuning: RlmTuning,
        spawner: Box<dyn RealmSpawner + Send + Sync>,
    ) -> RlmReconcilerRes {
        RlmReconcilerRes::with_launch_seed(tuning, spawner, BTreeMap::new())
    }

    /// Build the reconciler with a PRE-SEEDED launch ledger (RLM Step 5e crash-recovery entry point).
    /// `launch_seed` (`path → {node → mint tick}`) is the spawner's `launch_ledger_seed()` projection of the
    /// shards a rebuilt orchestrator recovered from its durable launch ledger — so the FIRST reconcile
    /// sweep sees them as already-launched (`launch_present`) and does NOT re-spawn a survivor. It is the
    /// crash-recovery half of the double-spawn guard: the RAM-only demand ledger comes up EMPTY, so this
    /// seed is the only thing suppressing a spurious re-spawn until demands re-accrue (bridged meanwhile by
    /// the Step-4a quiesce freeze). SUPERSET of the pre-crash `minted` (vet D5) — a head-up survivor whose
    /// `minted[path]` was empty pre-crash is re-seeded here, and drained on sweep-1 once the head is seen.
    #[must_use]
    pub fn with_launch_seed(
        tuning: RlmTuning,
        spawner: Box<dyn RealmSpawner + Send + Sync>,
        launch_seed: LaunchSeed,
    ) -> RlmReconcilerRes {
        let seeded = launch_seed
            .values()
            .flat_map(|nodes| nodes.keys().copied())
            .collect();
        RlmReconcilerRes {
            ledger: DemandLedger::default(),
            launches: LaunchLedger {
                minted: launch_seed,
                seeded,
                fail_streak: BTreeMap::new(),
            },
            tuning,
            spawner,
            rlm_quiesced_until: UniverseTick(0),
            reparents_applied: 0,
            reparents_unresolved: 0,
            exterior_moves_told: 0,
            spins_requested: 0,
            spins_failed: 0,
            teardowns_reaped: 0,
            force_reaps: 0,
            retired_heads_reaped: 0,
            force_reap_keys_revoked: 0,
            undecodable_demands: 0,
            demand_sender_mismatch: 0,
            desired_gauge: 0,
            running_gauge: 0,
            boot_ticks_observed_max: 0,
            arrival_shield_vetoes: 0,
            arrival_shield_gauge: 0,
            arrivals_shield_expired: 0,
            arrival_waits_gauge: 0,
            want_cells_made: 0,
            want_cells_unnamed: 0,
            arrivals_shield_expired_seen: std::collections::BTreeSet::new(),
            live_seen: BTreeSet::new(),
            ask_next: BTreeSet::new(),
            retired_holding: BTreeSet::new(),
            reaper_keys_read: 0,
        }
    }

    /// The MAX observed launch→head-up latency (universe ticks) — the measured pod boot (RLM 5f-4). Read by
    /// the admin snapshot; 5f-4j feeds it back into `VD_BOOT_TICKS_P99` to tune the launch-TTL.
    #[must_use]
    pub fn boot_ticks_observed_max(&self) -> u64 {
        self.boot_ticks_observed_max
    }

    /// ★ F8-12, (qqqqqqq)'s CURE (ruling PH81; the step 1 plan's §3.111 item 3 (b)): THE CELL OF A WAITED REALM. Where
    /// a hand-over waits for a realm (F7-7's want) and the ledger holds no cell of it (after the orchestrator's restart
    /// the ledger is empty, D-6), the realm's lineage comes from the ledger: its own where any cell's path names it,
    /// else its side's (its parent at the crossing) extended by its own level, as the ruler switch derives a child's
    /// coord ([`RlmReconcilerRes::reparent`]). The cell of the realm and of each realm above it that has none is made
    /// empty, so the want is arm C on it in the same sweep, and a dead ancestor's head is force-reaped on its own cell.
    /// Nothing runs where `waited` is empty (the steady state); else one pass over the cells. It names no kind of thing
    /// or of realm.
    ///
    /// **Example.** A player walks from System 7 into its planet, the planet's shard dies, and the orchestrator
    /// restarts. System 7's `Empty` report names System 7 again, so the planet's cell is made under System 7's lineage,
    /// and the planet starts again on a new shard.
    pub fn cells_for_waits(&mut self, waited: &BTreeMap<RealmId, Option<RealmId>>) {
        if waited.is_empty() {
            return; // the steady state: no hand-over waits for a dead holder
        }
        let named: BTreeSet<RealmId> = waited
            .iter()
            .flat_map(|(realm, side)| std::iter::once(*realm).chain(*side))
            .collect();
        let lineages = self.ledger.lineages_of(&named);
        for (realm, side) in waited {
            match lineage_of_wait(&lineages, *realm, *side) {
                Some(path) => {
                    let made = self.ledger.ensure_chain(&path);
                    self.want_cells_made += made;
                    if made > 0 {
                        tracing::info!(
                            ?realm,
                            ?path,
                            made,
                            "WANT CELL: a waited realm with no cell took its lineage from the ledger (F8-12)"
                        );
                    }
                }
                None => self.want_cells_unnamed += 1,
            }
        }
    }

    /// Read the demand ledger (the reconcile system + tests).
    #[must_use]
    pub fn ledger(&self) -> &DemandLedger {
        &self.ledger
    }

    /// LIFT THE SHIELD LOUDLY. A hand-off that has held its destination past the whole derived budget is
    /// not slow, it is wedged; its protection is withdrawn so the realm can be reclaimed, and the player
    /// falls back to the orphan-recovery path that already exists for someone whose owner is gone. This
    /// is the failure mode chosen deliberately over pinning one realm forever per wedged hand-off.
    ///
    /// Alarms ONCE per hand-off, not once per sweep: a wedged saga re-reports every tick forever, and an
    /// error line per tick is how a real alarm gets muted by the people who need to see it. The set of
    /// already-alarmed transfers is pruned to the ones still expiring, so it cannot grow without bound.
    pub fn report_expired_arrivals(&mut self, expired: &[crate::saga_runtime::ExpiredArrival]) {
        for e in expired {
            if self.arrivals_shield_expired_seen.insert(e.transfer) {
                self.arrivals_shield_expired += 1;
                tracing::error!(
                    transfer = ?e.transfer,
                    realm = %e.realm,
                    state = %e.state,
                    age_ticks = e.age_ticks,
                    "ARRIVAL SHIELD EXPIRED — a hand-off has held its destination realm alive past its \
                     whole budget and is wedged, not slow. The shield is lifting: the realm may now be \
                     reclaimed and the subject falls back to orphan recovery.",
                );
            }
        }
        let still: std::collections::BTreeSet<vd_core::TransferId> =
            expired.iter().map(|e| e.transfer).collect();
        self.arrivals_shield_expired_seen
            .retain(|t| still.contains(t));
    }

    /// ★ A CHILD MOVED HOUSE (the ruler switch, slice 4): an exterior crossing committed, `child` is
    /// now `to_realm`'s child. ★ So is a hull that its re-home brought back (F4). Each of its demand cells goes
    /// under its new path (the coord the new
    /// parent's own cell gives, plus the child's level) and its launch record rewritten, so a restart
    /// rehydrates it under its true parent and the old cell is not desired for ever. Counted rather
    /// than assumed when the new parent has no cell here or the child has no live node.
    pub fn reparent(
        &mut self,
        child: RealmId,
        to_realm: RealmId,
        dir: &DirectoryCore,
    ) -> Option<RealmCoord> {
        let tracked = self.ledger.coord_of_realm(child);
        let parent = self.ledger.coord_of_realm(to_realm);
        let node = dir
            .head(DirectoryKey::Realm(child))
            .map(|r| r.authority.node());
        let (Some(_), Some(parent), Some(node)) = (tracked, parent, node) else {
            self.reparents_unresolved += 1;
            tracing::warn!(
                ?child,
                ?to_realm,
                "REPARENT UNRESOLVED: no cell for the child, no cell for the new parent, or no live node",
            );
            return None;
        };
        let coord = parent.child(vd_core::worldgen::level_of(child));
        self.ledger.rekey(&coord);
        if let Err(e) = self.spawner.reparent_realm(node, &coord) {
            tracing::warn!(
                ?child,
                ?node,
                ?e,
                "REPARENT: the launch record could not be rewritten"
            );
        }
        self.reparents_applied += 1;
        tracing::info!(
            ?child,
            ?to_realm,
            ?node,
            "REPARENTED: the child's cell and launch record moved house"
        );
        Some(coord)
    }

    /// ★ THE PEER BOOK: where a node this reconciler's spawner launched listens (`None` for a stranger).
    #[must_use]
    pub fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
        self.spawner.addr_of(node)
    }

    /// This reconciler's timing budget.
    #[must_use]
    pub fn tuning(&self) -> &RlmTuning {
        &self.tuning
    }

    /// The launcher's own answer now: its live demand-spawned nodes (RLM 5f-4c). It costs one probe of each child, so
    /// the sweep asks it once and publishes what it saw ([`live_nodes_seen`](RlmReconcilerRes::live_nodes_seen)).
    #[must_use]
    pub fn live_nodes(&self) -> std::collections::BTreeSet<NodeId> {
        self.spawner.live_nodes()
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (e)): the launcher's live set as the last sweep read it,
    /// with that sweep's own mints and kills. Each sweep republishes it into
    /// [`DynamicClockPeers`](crate::orchestrator::DynamicClockPeers), so a spawned shard receives the `ClockSync`
    /// broadcast (and therefore syncs, then authors and demands its own children), and a sweep asks the launcher once.
    #[must_use]
    pub fn live_nodes_seen(&self) -> &BTreeSet<NodeId> {
        &self.live_seen
    }

    /// The launcher's own truth about a node it minted: retired means gone for good (see
    /// `RealmSpawner::retired`). The lease reaper reads this beside the liveness latch.
    #[must_use]
    pub fn retired(&self, node: NodeId) -> bool {
        self.spawner.retired(node)
    }

    /// Set the crash-recovery quiesce watermark (slice 3e boot path): teardown is blocked until `now`
    /// reaches it, so a rebuilt orchestrator (empty ledger) never mass-reaps before demands re-accrue.
    pub fn arm_quiesce(&mut self, until: UniverseTick) {
        self.rlm_quiesced_until = until;
    }

    /// The crash-recovery freeze watermark: teardown is blocked while `now < rlm_quiesced_until`. `0` when
    /// unarmed (genesis boot / inert). Read by the boot path's post-recover assertion + the E2E freeze proof.
    #[must_use]
    pub fn rlm_quiesced_until(&self) -> UniverseTick {
        self.rlm_quiesced_until
    }

    /// Slice 3d — the ONLY impure step: run the pure kernel decision, apply its ledger delta, then EXECUTE
    /// each action against the [`RealmSpawner`] (spawn / kill / force-reap), reconcile the launch
    /// bookkeeping, and refresh the gauges. `dir` is the live directory (read for heads, staged for revoke
    /// — the caller commits it in the group-commit barrier, slice 3e); `liveness_dead` is the
    /// orchestrator's `is_latched_dead`. Deterministic given identical inputs (the pure kernel decides;
    /// this only executes).
    ///
    /// ★ F8-2 (ruling PH61; the step 1 plan's §3.91 item 3 (b)): `owned` states each key that a live hand-over names
    /// (the saga runtime's index); the launcher's reaper leaves such a key to its hand-over.
    pub fn reconcile_and_drive(
        &mut self,
        dir: &mut DirectoryCore,
        liveness_dead: &dyn Fn(NodeId) -> bool,
        owned: &dyn Fn(DirectoryKey) -> bool,
        now: UniverseTick,
        arriving: &BTreeSet<RealmId>,
    ) {
        let left = self.read_live();
        self.find_retired(dir, &left);
        self.reap_retired_heads(dir, owned);
        // ★ DEAD IS THE LATCH **OR** THE LAUNCHER'S OWN LEDGER (foundation slice 5, 2026-09-06). The
        // latch needs frames to fail; a shard that died with this orchestrator's pod has no address,
        // gets no frames, and would hold its head "running" forever. `RealmSpawner::retired` is the
        // launcher's truth about a node it minted. Bitwise `|`: both operands covered (HR5).
        let spawner = &*self.spawner;
        let dead = |node: NodeId| liveness_dead(node) | spawner.retired(node);
        let (actions, delta) = reconcile(
            &self.ledger,
            dir,
            &dead,
            self.launches.live(),
            &self.tuning,
            now,
            self.rlm_quiesced_until,
            arriving,
        );
        // Count the shield BY NAME every sweep it is load-bearing — the cure for this subsystem's
        // history of guarantees that held silently and then stopped holding just as silently. The
        // gauge is this sweep's count; the total is monotone, so a wedged hand-off is a climbing
        // number an operator can see rather than an absence nobody notices.
        self.arrival_shield_gauge = delta.arrival_shielded.len() as u64;
        self.arrival_shield_vetoes += self.arrival_shield_gauge;
        self.ledger.apply_delta(&delta);
        // ★ F7-8 (ruling PH73; the step 1 plan's §3.103 item 3 (a)): each holder whose realm head a force-reap of this
        // sweep revoked. Empty in the steady state.
        let mut reaped: BTreeSet<NodeId> = BTreeSet::new();
        for action in actions {
            match action {
                LifecycleAction::SpinUp { coord } => self.exec_spinup(&coord, now),
                LifecycleAction::Kill { path, node, fence } => {
                    self.exec_kill(dir, &path, node, fence, now);
                }
                LifecycleAction::ForceReap { path, node, fence } => {
                    if self.exec_force_reap(dir, &path, node, fence) {
                        let _ = reaped.insert(node);
                    }
                }
            }
        }
        self.revoke_force_reaped_keys(dir, &reaped, owned);
        self.reconcile_launches(dir, now);
        self.update_gauges(dir, liveness_dead, now, arriving);
    }

    /// Execute a `SpinUp` — with an exponential backoff on the per-coord failure streak so a transient
    /// cluster-full self-heals when capacity returns but a permanently-unschedulable realm never hammers
    /// the launcher. The attempt (success OR failure) anchors `spawn_watermark` (min-dwell + backoff clock).
    fn exec_spinup(&mut self, coord: &RealmCoord, now: UniverseTick) {
        let path = coord.path().clone();
        let streak = self.launches.fail_streak.get(&path).copied().unwrap_or(0);
        if streak > 0 {
            let backoff = self
                .tuning
                .spinup_cooldown_ticks
                .saturating_mul(1u64 << streak.min(BACKOFF_CAP));
            let since = self
                .ledger
                .get(&path)
                .map_or(u64::MAX, |c| now.0.saturating_sub(c.spawn_watermark.0));
            if since < backoff {
                return; // still backing off after a launch failure — re-derived next sweep
            }
        }
        self.spins_requested += 1;
        self.ledger.mark_spawned(coord, now);
        match self.spawner.spawn_realm(coord, now) {
            Ok(node) => {
                self.launches
                    .minted
                    .entry(path.clone())
                    .or_default()
                    .insert(node, now);
                let _ = self.live_seen.insert(node); // ★ F8-9: the sweep's own mint is live
                // ★ THE STREAK IS NOT CLEARED HERE, AND THAT IS THE FIX (owner ruling 2026-08-24 —
                // slice S1's third part).
                //
                // It used to be. A successful fork+exec was treated as a successful LAUNCH — but all a
                // successful fork proves is that a process started, not that a realm came up. A child
                // that starts and then exits at once (it refuses its durable store, its port is taken,
                // its config is wrong) therefore never engaged the backoff, and the reconciler respawned
                // it at the base cooldown FOREVER. That failure mode arrives the moment a store can
                // refuse — which is exactly what the rest of this slice built.
                //
                // A launch is proven by the realm's HEAD appearing in the directory, so the streak is
                // cleared THERE (see `reconcile_launches`), and a child that dies without ever getting
                // a head is counted as the failure it is.
            }
            Err(e) => {
                self.spins_failed += 1;
                let streak = self.launches.fail_streak.entry(path.clone()).or_default();
                *streak += 1;
                // LOUD, not silent. This arm used to be `Err(_)` — it bumped the counter and threw the
                // reason away, so a demand spawn that failed left NO trace of WHY. `SpawnError`
                // carries a full `LaunchFailed { reason }` (the launcher already names the child's log
                // and the likely cause), and discarding it is what made the standing 1-in-8 fly-out
                // spawn failure undiagnosable: the gate could say a spawn failed but nothing could say
                // what happened. Nothing in this file is worth knowing silently.
                tracing::warn!(
                    realm = ?path,
                    error = %e,
                    fail_streak = *streak,
                    spins_failed = self.spins_failed,
                    "demand spawn FAILED — the reconciler backs off and retries",
                );
            }
        }
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (b) and (e)): the launcher stops `node` (a kill or a
    /// force-reap of this sweep). A node that the launcher stopped leaves the live set of the sweep, so the clock's
    /// peers do not name it. It may still hold another key (a hull parked in its realm), so the next sweep asks the
    /// launcher about it, and the reaper takes that key. A node that the launcher does not run (an anchor, a node that
    /// is gone already) changes nothing.
    fn end_node(&mut self, node: NodeId) {
        if self.spawner.kill_realm(node).is_ok() {
            let _ = self.live_seen.remove(&node);
            let _ = self.ask_next.insert(node);
        }
    }

    /// Execute a `Kill` — tear down the pod (idempotent: any `SpawnError` converges) then revoke the head.
    /// A REFUSED revoke (a fence race — a newer owner grabbed the realm) leaves the head + cell so the next
    /// sweep re-decides rather than desyncing (critique H-1).
    fn exec_kill(
        &mut self,
        dir: &mut DirectoryCore,
        path: &RealmPath,
        node: NodeId,
        fence: Fence,
        now: UniverseTick,
    ) {
        self.end_node(node);
        if apply_revoke(dir, path, fence) {
            self.ledger.mark_reaped(path, now);
            self.launches.minted.remove(path);
            self.teardowns_reaped += 1;
        }
    }

    /// ★ REAP EVERY REALM HEAD A RETIRED SHARD STILL HOLDS, DEMANDED OR NOT (foundation slice 5, 2026-09-06). The
    /// kernel judges only the realms in its demand ledger, and a rebuilt orchestrator's ledger is empty. MEASURED in
    /// k3d: after a pod restart the durable directory still named the dead universe and galaxy shards; a login
    /// re-spawned only the home it demanded, the fresh home asked for a galaxy no launch record could name, and the
    /// first login always died on the bootstrap TTL. A head whose holder this launcher minted and no longer runs is a
    /// zombie by the launcher's own truth, whoever wants the realm. ★ F8-9 (ruling PH82; the step 1 plan's §3.112
    /// item 3 (b)): each sweep reads the keys of the nodes that retired (`retired_holding`) alone, never the whole
    /// directory, as the forms before it did. A refused revoke (a transfer lock) stands until the next sweep.
    ///
    /// ★ EVERY KEY A RETIRED SHARD HOLDS, not the realm keys alone (the dormant-then-return hull,
    /// MEASURED 2026-09-20 12:35: the tree drained, the window re-spawned it, and the new hull
    /// addressed its parent as the FIRST planet's node for a minute — "PEER LOCATE UNANSWERED").
    /// A hull learns its parent from its EXTERIOR key (`Ship(hull)`): whoever authors its
    /// placement. The dead planet's exterior lease stood, the new planet's grant at genesis was
    /// refused against it, and the hull read the corpse. The reaper now revokes the exterior
    /// keys of a retired shard with its realm keys, so the new parent's grant lands. ★ F8-2 (ruling PH61; the step 1
    /// plan's §3.91 item 3 (b)): except a key that a live hand-over names (`owned`), which the hand-over moves or ends.
    fn reap_retired_heads(
        &mut self,
        dir: &mut DirectoryCore,
        owned: &dyn Fn(DirectoryKey) -> bool,
    ) {
        let holders = std::mem::take(&mut self.retired_holding);
        let (attempts, read) = revoke_holder_keys(dir, &holders, owned);
        self.reaper_keys_read += read;
        self.retired_heads_reaped += self.settle_revoked_keys(attempts);
        // A node keeps its place while it holds a key that a live hand-over owns (or that a lock kept).
        self.retired_holding = holders
            .into_iter()
            .filter(|node| dir.reapable_keys_of(*node).next().is_some())
            .collect();
    }

    /// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (e)): the launcher's live set, read once at the start of
    /// each sweep. Returns each node that left it since the sweep before: such a node has retired (or a caller outside
    /// the sweep stopped it).
    fn read_live(&mut self) -> Vec<NodeId> {
        let live = self.spawner.live_nodes();
        let left = self.live_seen.difference(&live).copied().collect();
        self.live_seen = live;
        left
    }

    /// ★ F8-9, THE LAUNCHER'S REAPER FINDS EACH RETIREMENT ONCE (ruling PH82; the step 1 plan's §3.112 item 3 (b)). A
    /// node that the launcher minted and that runs no more never runs again (`RealmSpawner::retired`), so the launcher
    /// is asked only where a retirement can be new:
    /// - about each node that left its live set since the sweep before (`left`);
    /// - about each node that a kill of the sweep before ended (`ask_next`);
    /// - about each node that took a realm key or a hull key since the sweep before
    ///   ([`DirectoryCore::take_gained`]): a late commit can move a key to a node that already retired, and a restored
    ///   directory names each holder there, so the first sweep of a new orchestrator asks about each node of an
    ///   earlier life.
    ///
    /// Each one found retired that holds such a key joins `retired_holding`. In the steady state nothing is asked.
    ///
    /// **Example.** The galaxy's computer dies, and its process is gone. At the next sweep the galaxy's node is not in
    /// the live set, the launcher says that it retired, and the reaper reads the galaxy's realm key and the keys of the
    /// hulls in the galaxy, and no other key.
    fn find_retired(&mut self, dir: &mut DirectoryCore, left: &[NodeId]) {
        let mut asked = std::mem::take(&mut self.ask_next);
        asked.append(&mut dir.take_gained());
        asked.extend(left.iter().copied());
        let spawner = &*self.spawner;
        for node in asked {
            if spawner.retired(node) & dir.reapable_keys_of(node).next().is_some() {
                let _ = self.retired_holding.insert(node);
            }
        }
    }

    /// ★ F7-8, THE FORCE-REAP TAKES EACH OTHER KEY OF THE DEAD HOLDER (ruling PH73; the step 1 plan's §3.103 item 3 (a)):
    /// after the sweep's actions, the one revoke of a dead holder's keys ([`revoke_holder_keys`]) for each holder in
    /// `reaped` (each holder whose realm head a force-reap of this sweep revoked), except a key that a live hand-over
    /// owns, as the launcher's reaper does for a retired node. It runs in the same sweep as the realm's head, so in the
    /// same commit and before any `SpinUp` of the realm: no new shard of the realm can read a head of a hull that names
    /// the dead holder (D-PHYS-1 (kk), (fffffff)). For a minted holder the launcher's reaper of the next sweep would revoke
    /// the same keys; for a holder that the launcher did not mint (an anchor) nothing else does. An empty set costs one
    /// test; else one pass over the directory, in a sweep that a death causes.
    ///
    /// **Example.** The planet's computer, which the launcher did not start, dies with a hull parked on the planet. The
    /// sweep that force-reaps the planet's head revokes the hull's key too, so the planet's new computer takes the hull
    /// past the water and re-stamps its row.
    fn revoke_force_reaped_keys(
        &mut self,
        dir: &mut DirectoryCore,
        reaped: &BTreeSet<NodeId>,
        owned: &dyn Fn(DirectoryKey) -> bool,
    ) {
        if reaped.is_empty() {
            return;
        }
        let (attempts, _read) = revoke_holder_keys(dir, reaped, owned);
        self.force_reap_keys_revoked += self.settle_revoked_keys(attempts);
    }

    /// The record keeping of a revoke of a dead holder's keys, for the launcher's reaper and for F7-8's force-reap
    /// ([`revoke_force_reaped_keys`](RlmReconcilerRes::revoke_force_reaped_keys)): it returns the count of the keys
    /// revoked, and for each realm key that the revoke tried, the launch that put the head up is over, so its minted entry
    /// goes (as a `ForceReap` does), or the pending-launch guard would hold the re-spawn for a whole launch TTL. A refused
    /// revoke stands until a later sweep.
    fn settle_revoked_keys(&mut self, attempts: Vec<(DirectoryKey, RevokeOutcome)>) -> u64 {
        let mut revoked = 0;
        for (key, outcome) in attempts {
            revoked += u64::from(outcome == RevokeOutcome::Revoked);
            if let DirectoryKey::Realm(rid) = key {
                self.launches
                    .minted
                    .retain(|path, _| path.realm_id() != Some(rid));
            }
        }
        revoked
    }

    /// Execute a `ForceReap` (BUG-A zombie) — kill the corpse (idempotent) + force-revoke the stale head so
    /// it stops reading "running". The ledger cell is kept: if still demanded the next sweep re-spawns a
    /// FRESH incarnation (monotone ids never resurrect the dead one); else it retires. ★ F7-8 (ruling PH73; the step 1
    /// plan's §3.103 item 3 (a)): returns whether the head is gone (revoked, or no record left), which puts the holder's
    /// other keys into the sweep's revoke; a refused revoke (a lock) keeps them with the head.
    fn exec_force_reap(
        &mut self,
        dir: &mut DirectoryCore,
        path: &RealmPath,
        node: NodeId,
        fence: Fence,
    ) -> bool {
        self.force_reaps += 1;
        self.end_node(node);
        let landed = apply_revoke(dir, path, fence);
        self.launches.minted.remove(path);
        landed
    }

    /// Drain the launch bookkeeping (BUG-B). A minted node is kept ONLY while its realm has no head yet AND
    /// it is EITHER still live per the spawner OR within the launch-TTL grace (a real pod may still be
    /// registering — the mem twin registers instantly, but a k8s pod takes a moment). It is dropped once
    /// the head appears (launch succeeded) or it has neither shown up nor stayed live past the TTL (a
    /// silent async failure) — so a `SpinUp` re-fires for a genuinely-dead launch but never double-spawns a
    /// still-pending one. Bitwise operators (no short-circuit false-arm, HR5).
    fn reconcile_launches(&mut self, dir: &DirectoryCore, now: UniverseTick) {
        // ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (e)): the live set that this sweep read once.
        let live = &self.live_seen;
        let ttl = self.tuning.launch_ttl_ticks;
        let mut observed_boot = self.boot_ticks_observed_max;
        // Split the borrow so the streak can be written while the minted set is walked — the two live in
        // one struct and this loop must now touch both.
        let LaunchLedger {
            minted,
            seeded,
            fail_streak,
        } = &mut self.launches;
        for (path, nodes) in &mut *minted {
            let rid = path
                .realm_id()
                .expect("a lifecycle realm path is non-empty");
            let head_up = dir.head(DirectoryKey::Realm(rid)).is_some();
            if head_up {
                // THE ONLY PROOF A LAUNCH WORKED: the realm registered. Clearing the streak here rather
                // than at the fork is what stops a child that starts and dies from looking like a
                // success (see `exec_spinup`).
                fail_streak.remove(path);
                // RLM 5f-4: the head appeared — the launch→head-up latency (now - mint tick) is the MEASURED
                // pod boot. Fold the max over the draining minted nodes into the monotone gauge so 5f-4j can
                // tune the launch-TTL from real cluster boots. (These nodes drain in the retain below.)
                for (node, minted_at) in nodes.iter() {
                    // A re-seeded launch's mint tick is pre-crash: not a boot this process saw.
                    if !seeded.contains(node) {
                        observed_boot = observed_boot.max(now.0.saturating_sub(minted_at.0));
                    }
                }
            }
            nodes.retain(|node, minted_at| {
                let within_ttl = now.0.saturating_sub(minted_at.0) < ttl;
                let alive = live.contains(node);
                // A CHILD THAT DIED WITHOUT EVER REGISTERING IS A FAILED LAUNCH, and it must be counted
                // as one or nothing ever backs off. Distinguished from the two innocent cases by the
                // three facts already in hand: no head appeared, the process is gone, and it has had
                // longer than the launch window to get there.
                let died_before_registering = !head_up & !alive & !within_ttl;
                if died_before_registering {
                    *fail_streak.entry(path.clone()).or_default() += 1;
                }
                !head_up & (alive | within_ttl)
            });
        }
        self.boot_ticks_observed_max = observed_boot;
        minted.retain(|_, nodes| !nodes.is_empty());
        seeded.retain(|node| minted.values().any(|nodes| nodes.contains_key(node)));
    }

    /// Refresh the observability gauges (desired + running realm counts among tracked cells) using the
    /// public kernel predicates — not a second decision. Branchless (`u64::from(bool)`, HR5).
    fn update_gauges(
        &mut self,
        dir: &DirectoryCore,
        liveness_dead: &dyn Fn(NodeId) -> bool,
        now: UniverseTick,
        arriving: &BTreeSet<RealmId>,
    ) {
        let mut desired = 0u64;
        let mut running = 0u64;
        let spawner = &*self.spawner;
        let dead = |node: NodeId| liveness_dead(node) | spawner.retired(node);
        for (_path, cell) in self.ledger.iter() {
            let head = dir.head(DirectoryKey::Realm(cell.coord.lowered()));
            let rl = running_live(head, &dead);
            running += u64::from(rl);
            // The same three arms the decision uses — a gauge that disagreed with the decision would
            // be worse than no gauge.
            let arrival = arriving.contains(&cell.coord.lowered());
            desired += u64::from(desired_alive(cell, now, &self.tuning, rl, arrival));
        }
        self.desired_gauge = desired;
        self.running_gauge = running;
    }
}

/// Revoke a realm head, returning `true` iff the head is now gone (revoked or already absent) and `false`
/// on a REFUSED revoke (a stale fence / a concurrent re-home lock — leave the head, retry next sweep). All
/// three [`RevokeOutcome`] arms are handled exhaustively (critique H-1: a refused revoke self-heals rather
/// than desyncing).
fn apply_revoke(dir: &mut DirectoryCore, path: &RealmPath, fence: Fence) -> bool {
    let rid = path
        .realm_id()
        .expect("a lifecycle realm path is non-empty");
    match dir.revoke(DirectoryKey::Realm(rid), fence) {
        RevokeOutcome::Revoked | RevokeOutcome::UnknownKey => true,
        RevokeOutcome::Refused { .. } => false,
    }
}

/// Demand PROVENANCE (owner ruling 2026-08-15, docs/design/owner_decisions_2026-08-15.md item 11): when
/// a demand names realm X, the LAWFUL senders are the process the directory head shows holding X's
/// PARENT, or the process holding X ITSELF (the own-coord keep-alive). Anything else — including a
/// realm whose heads are unresolvable — is a mismatch the caller counts. Pure head-reads, no realm-kind
/// branch (a system's demand and an area's resolve identically).
fn demand_sender_is_lawful(dir: &DirectoryCore, child: &RealmCoord, from: NodeId) -> bool {
    let own = dir.head(DirectoryKey::Realm(child.lowered()));
    let parent = child
        .path()
        .parent_realm()
        .and_then(|rid| dir.head(DirectoryKey::Realm(rid)));
    own.is_some_and(|record| record.authority.node() == from)
        || parent.is_some_and(|record| record.authority.node() == from)
}

/// ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (b)): THE LINEAGE OF A WAITED REALM, from the lineages that
/// the ledger names: its own where any cell's path names it (so a hull's realm keeps its re-keyed row), else its side's
/// extended by its own level (as the ruler switch derives a child's coord), else `None`.
///
/// **Example.** The ledger names System 7 and not its planet; the planet's side is System 7, so the planet's lineage is
/// System 7's with the planet's level after it.
fn lineage_of_wait(
    lineages: &BTreeMap<RealmId, RealmPath>,
    realm: RealmId,
    side: Option<RealmId>,
) -> Option<RealmPath> {
    let own = lineages.get(&realm).cloned();
    let below_side = side.and_then(|s| lineages.get(&s)).map(|above| {
        let mut levels = above.levels().to_vec();
        levels.push(vd_core::worldgen::level_of(realm));
        RealmPath::from_levels(levels)
    });
    own.or(below_side)
}

/// Slice 3c — INGEST: fold every re-asserted `RealmDemand` on the `Saga` class into the kernel ledger
/// (the SOURCE-AGNOSTIC ingress — an AoI demand and a player-spawn demand are indistinguishable). Mirrors
/// `serve_directory`'s decode; a Saga frame that is not a `RealmDemand` is skipped (it is another
/// service's — `Directory`/`SagaAck`), and an undecodable one is counted (honesty, parity with
/// `orchestrator.rs`). Sender provenance is MEASURED per demand ([`demand_sender_is_lawful`]) and never
/// gates: a mismatch counts + warns and the demand is honored unchanged (owner ruling 2026-08-15 —
/// observe mode only; enforcement waits for cloud mTLS).
pub fn record_realm_demands(
    inbox: Res<InboundBox>,
    dir: Res<crate::orchestrator::DirectoryRes>,
    mut rlm: ResMut<RlmReconcilerRes>,
) {
    for msg in &inbox.0 {
        let Inbound::Wire { from, class, bytes } = msg else {
            continue;
        };
        if *class != MsgClass::Saga {
            continue;
        }
        let flow = match postcard::from_bytes::<InterShardFlow>(bytes) {
            Ok(flow) => flow,
            Err(_) => {
                rlm.undecodable_demands += 1;
                tracing::error!("undecodable saga-class message (RLM demand ingest)");
                continue;
            }
        };
        let InterShardFlow::RealmDemand(demand) = flow else {
            continue;
        };
        if !demand_sender_is_lawful(&dir.0, &demand.child, *from) {
            rlm.demand_sender_mismatch += 1;
            tracing::warn!(
                from = from.0,
                child = ?demand.child.path(),
                "realm demand from a sender the directory shows holding neither the realm's \
                 parent nor the realm itself — measured, demand honored (observe mode)"
            );
        }
        rlm.ledger.record_demand(
            &demand.child,
            demand.verb,
            demand.universe_tick,
            demand.parent_fence,
        );
    }
}

/// ★ REVOKE EACH `Realm` AND `Ship` KEY THAT A DEAD HOLDER HOLDS, EXCEPT A KEY THAT A LIVE HAND-OVER OWNS (F8-2; ruling
/// PH61; the step 1 plan's §3.91 item 3 (b)). The one revoke of a dead holder's keys: the launcher's reaper calls it
/// with the nodes that retired (a node that it minted and that runs no more), F7-8's force-reap with the holders whose
/// realm head it revoked, and the harness's stand-in for a launcher (a spare that takes a dead shard's realm) with that
/// shard. `owned` states each key that a live hand-over names (the saga runtime's index,
/// [`SagaRuntimeRes::owns`](crate::saga_runtime::SagaRuntimeRes::owns)); such a key stays at its dead holder until its
/// hand-over moves it (D-37's cell 2, F1, F8-1) or ends it (F6-2's log-out, F7-1's overtaken end), because a revoke
/// would leave the hand-over's re-home no record to commit against, and the thing would be lost with its bytes (N6,
/// D-PHYS-1 (cccccc)). A lock refuses a revoke as before (a refused revoke stands until the next sweep).
///
/// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): the keys come from the directory's index by holder
/// ([`DirectoryCore::reapable_keys_of`]), so the call reads the keys of `holders` alone, never the whole directory (the
/// pass of F8-2's form: 2.05 to 2.70 ms at 100 000 keys, at each tick of the cloud set). Returns each key that it tried
/// to revoke, with the outcome (holder by holder, each holder's keys in their order), and the count of the keys that it
/// read.
///
/// **Example.** A pilot flies a ship from the galaxy into System 7 as System 7's computer dies; the crossing committed.
/// The launcher's reaper revokes System 7's realm key and the key of a ship parked there, and it leaves the flying
/// ship's key, so the hand-over re-homes that ship to System 7's new computer.
pub fn revoke_holder_keys(
    dir: &mut DirectoryCore,
    holders: &BTreeSet<NodeId>,
    owned: &dyn Fn(DirectoryKey) -> bool,
) -> (Vec<(DirectoryKey, RevokeOutcome)>, u64) {
    let keys: Vec<DirectoryKey> = holders
        .iter()
        .flat_map(|node| dir.reapable_keys_of(*node))
        .collect();
    let read = keys.len() as u64;
    let held: Vec<(DirectoryKey, Fence)> = keys
        .into_iter()
        .filter(|key| !owned(*key))
        .map(|key| {
            let head = dir.head(key).expect("an indexed key has its record");
            (key, head.fence)
        })
        .collect();
    let attempts = held
        .into_iter()
        .map(|(key, fence)| (key, dir.revoke(key, fence)))
        .collect();
    (attempts, read)
}

/// Slice 3e — the orchestrator's realm-lifecycle reconcile SWEEP, chained BETWEEN `drive_sagas_core` (the
/// reaper + rehome-arm) and `commit_barrier` (the ONE fsync). Reads this tick's post-CAS directory heads +
/// the D-3 liveness latch, runs the pure kernel decision, and executes it — staging any grant/revoke into
/// the SAME `dir.dirty` set the barrier drains (persist-before-effect). INERT by default
/// (`reconcile_interval_ticks == 0` ⇒ returns immediately ⇒ byte-identical to a build without RLM); when
/// active it sweeps every `reconcile_interval_ticks` universe ticks (the scale cadence — a knob to bound
/// the orchestrator's per-tick reconcile cost under heavy realm churn).
pub fn reconcile_realm_lifecycle(
    clock: Res<vd_sim::runtime::ClockSample>,
    mut dir: ResMut<crate::orchestrator::DirectoryRes>,
    mut runtime: ResMut<crate::saga_runtime::SagaRuntimeRes>,
    mut rlm: ResMut<RlmReconcilerRes>,
    mut dynamic_peers: ResMut<crate::orchestrator::DynamicClockPeers>,
    mut outbox: ResMut<vd_sim::runtime::OutboundBox>,
) {
    // The ruler switch, slice 4: committed exterior crossings move house every tick, ahead of the
    // sweep cadence, so a cell is never swept under a stale path.
    for (child, to_realm, parent_node) in std::mem::take(&mut runtime.pending_reparents) {
        let Some(coord) = rlm.reparent(child, to_realm, &dir.0) else {
            continue; // unresolved: counted inside, and nothing to tell
        };
        // ★ THE SKY FOLLOWS THE HULL (slice 5): every session gateway hears the child's new coord, so
        // a session aboard re-derives its chain. Addressed from the record (the gateways holding
        // sessions, like the shard roster); a producer-less one-shot, so `Retained` — the durable
        // outbox replays it across a crash of this process.
        let flow = InterShardFlow::ExteriorMoved(vd_wire::intershard::ExteriorMoved {
            child: coord,
            parent_node,
            at: clock.universe_tick,
        });
        for gateway in dir.0.session_gateways() {
            outbox.push_flow_durable(
                gateway,
                MsgClass::Saga,
                &flow,
                vd_sim::io::Durability::Retained,
            );
            rlm.exterior_moves_told += 1;
        }
    }
    let interval = rlm.tuning().reconcile_interval_ticks;
    if interval == 0 {
        return; // INERT: the byte-identical default (no reconciler wired) — DynamicClockPeers stays empty.
    }
    let now = clock.universe_tick;
    if !now.0.is_multiple_of(interval) {
        return; // scale cadence: sweep only every `interval` ticks.
    }
    let dead = |node: NodeId| runtime.is_node_latched_dead(node);
    // ★ F8-2 (ruling PH61; the step 1 plan's §3.91 item 3 (b)): the keys that a live hand-over names, read in the saga
    // runtime's index (one lookup a key); the launcher's reaper leaves them to their hand-overs.
    let owned = |key: DirectoryKey| runtime.owns(key);
    // THE ARRIVAL SET, read from the same saga runtime this system already borrows, on the same tick,
    // right after `drive_sagas_core` produced it. No message to lose, no countdown to beat. ★ F7-7 (ruling PH72; the
    // step 1 plan's §3.102 item 3 (b)): with each realm that a hand-over waits for, by the sweep's own death (the latch
    // or the launcher's word, as `reconcile_and_drive` reads it).
    let wanted = {
        let gone = |node: NodeId| runtime.is_node_latched_dead(node) | rlm.retired(node);
        runtime.wanted_realms(now, rlm.tuning().arrival_shield_ticks, &dir.0, &gone)
    };
    rlm.report_expired_arrivals(&wanted.expired);
    rlm.arrival_waits_gauge = wanted.waits;
    // ★ F8-12 (ruling PH81; the step 1 plan's §3.111 item 3 (b)): a waited realm with no cell takes its lineage from
    // the ledger before the sweep reads the want.
    rlm.cells_for_waits(&wanted.waited);
    rlm.reconcile_and_drive(&mut dir.0, &dead, &owned, now, &wanted.realms);
    // RLM 5f-4c: republish the live spawned-node roster so the clock broadcast (next tick) reaches every
    // demand-spawned shard — a node spawned in THIS sweep is included immediately, a reaped one drops next
    // sweep. Assigned (not merged) so the set can only shrink when the roster does (no unbounded growth).
    // ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (e)): the live set that the sweep read once, with its own
    // mints and kills.
    dynamic_peers.0.clone_from(rlm.live_nodes_seen());
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::World;
    use vd_sim::io::mem::{MemHub, MemSpawner};
    use vd_wire::intershard::{DemandVerb, RealmDemand};

    use vd_core::realm_coord::RealmCoord;
    use vd_core::realm_path::{RealmKindTag, RealmLevel};
    use vd_core::{Fence, MsgId};

    fn sys(seed: u64) -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(vec![RealmLevel::new(
            RealmKindTag::System,
            seed,
        )]))
        .expect("one-level path has a leaf")
    }

    fn spawner() -> Box<dyn RealmSpawner + Send + Sync> {
        Box::new(MemSpawner::new(MemHub::new(), NodeId(1000), 8))
    }

    /// One expired arrival, as the shield reports it when a hand-off runs out of budget.
    fn expired(transfer: u128) -> crate::saga_runtime::ExpiredArrival {
        crate::saga_runtime::ExpiredArrival {
            transfer: vd_core::TransferId(transfer),
            realm: RealmId::Planet(7),
            state: "Promoting".to_owned(),
            age_ticks: 999,
        }
    }

    #[test]
    fn a_committed_exterior_crossing_rekeys_the_childs_cell_under_its_new_parent() {
        // The ruler switch, slice 4: the hull's cell moves from under System 41 to under System 42;
        // its watermarks ride along; an unresolvable reparent is counted, never assumed.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        let hull_entity = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 1, 0);
        let hull = RealmId::Ship(hull_entity);
        let old = sys(41).child(vd_core::worldgen::level_of(hull));
        rlm.ledger
            .record_demand(&sys(41), DemandVerb::SpinUp, UniverseTick(1), Fence(1));
        rlm.ledger
            .record_demand(&sys(42), DemandVerb::SpinUp, UniverseTick(1), Fence(1));
        rlm.ledger
            .record_demand(&old, DemandVerb::SpinUp, UniverseTick(5), Fence(1));
        let _ = dir.grant(
            DirectoryKey::Realm(hull),
            vd_wire::seams::directory::AuthorityRef::Shard(NodeId(1_007)),
            Fence(1),
            UniverseTick(1),
        );
        rlm.reparent(hull, sys(42).lowered(), &dir);
        let new = sys(42).child(vd_core::worldgen::level_of(hull));
        assert!(rlm.ledger.get(old.path()).is_none(), "the old cell is gone");
        let cell = rlm.ledger.get(new.path()).expect("the cell moved");
        assert_eq!(cell.coord, new);
        assert_eq!(
            cell.last_demand_tick,
            UniverseTick(5),
            "its watermarks rode along"
        );
        assert_eq!(rlm.reparents_applied, 1);
        // No cell for the new parent: unresolved, counted, nothing moved.
        rlm.reparent(hull, sys(43).lowered(), &dir);
        assert_eq!(rlm.reparents_unresolved, 1);
        assert!(rlm.ledger.get(new.path()).is_some());
    }

    /// ★ G-REHOME-PARENT, ONE ROW (F4; ruling PH50; the step 1 plan's §3.77 item 10 and §3.78; written before its run): a
    /// move takes EVERY row of the child, because a realm has one parent. The old parent's last keep-alive can make a row
    /// again under the old path after a move (found by F4's first red runs), so a hull that a re-home brings back can have
    /// two rows. Required, exact, for a move to each of the two parents: one row, under the parent that the note names,
    /// with the newest of each tick and no drain (one of the two rows does not drain).
    ///
    /// Example: a hull flies out of System 41 into System 42, and System 41's last keep-alive comes after the commit, so
    /// the hull has a row under each star system. System 42's shard dies, and the hull is System 41's child again: one row,
    /// under System 41.
    ///
    /// Predicted on today's code: FAILS at the first move (two rows stay).
    #[test]
    fn g_rehome_parent_a_move_takes_every_row_of_the_child() {
        let hull = RealmId::Ship(vd_core::EntityId::pack(
            vd_core::entity_kind::EntityKind::Ship,
            1,
            1,
            0,
        ));
        for parent in [41, 42] {
            let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
            let mut dir = DirectoryCore::new(DirectoryTuning::default());
            let _ = dir.grant(
                DirectoryKey::Realm(hull),
                vd_wire::seams::directory::AuthorityRef::Shard(NodeId(1_007)),
                Fence(1),
                UniverseTick(1),
            );
            let level = vd_core::worldgen::level_of(hull);
            let (under_41, under_42) = (sys(41).child(level), sys(42).child(level));
            for (coord, verb, at) in [
                (&sys(41), DemandVerb::SpinUp, 1),
                (&sys(42), DemandVerb::SpinUp, 1),
                (&under_41, DemandVerb::KeepAlive, 9),
                (&under_41, DemandVerb::Empty, 3),
                (&under_42, DemandVerb::KeepAlive, 5),
                (&under_42, DemandVerb::Empty, 8),
            ] {
                rlm.ledger
                    .record_demand(coord, verb, UniverseTick(at), Fence(at));
            }
            rlm.ledger.mark_spawned(&under_41, UniverseTick(2));
            rlm.ledger.mark_spawned(&under_42, UniverseTick(4));
            rlm.ledger.mark_reaped(under_41.path(), UniverseTick(7));
            let mut drains = vd_sim::rlm::LedgerDelta::default();
            drains
                .set_draining
                .insert(under_42.path().clone(), Some(UniverseTick(6)));
            rlm.ledger.apply_delta(&drains);
            let moved = rlm.reparent(hull, sys(parent).lowered(), &dir);
            let rows: Vec<_> = rlm
                .ledger
                .iter()
                .filter(|(_, cell)| cell.coord.lowered() == hull)
                .map(|(path, cell)| (path.clone(), cell.clone()))
                .collect();
            let home = sys(parent).child(level);
            assert_eq!(moved, Some(home.clone()));
            assert_eq!(
                rows,
                vec![(
                    home.path().clone(),
                    vd_sim::rlm::LedgerCell {
                        coord: home,
                        last_demand_tick: UniverseTick(9),
                        last_empty_tick: Some(UniverseTick(8)),
                        spawn_watermark: UniverseTick(4),
                        teardown_watermark: UniverseTick(7),
                        draining_since: None,
                        last_fence: Fence(9),
                    }
                )],
                "one row, under System {parent}"
            );
            assert_eq!(rlm.reparents_applied, 1);
        }
    }

    #[test]
    fn a_reparent_the_spawner_refuses_to_record_still_moves_the_childs_cell() {
        // TWO records say who a hull's parent is: the reconciler's own cell, which the running world
        // reads every tick, and the launch record, which only a restart reads. The move applies to the
        // cell at once. A spawner that cannot rewrite the launch record is WARNED about, never allowed
        // to hold the move back — the live world must agree with the directory the same tick the
        // hand-over commits.
        //
        // Example: the hull's exterior crosses from System 41 to System 42. The reconciler re-keys the
        // hull's cell under System 42 and counts the move applied, even though the launcher refused to
        // rewrite the hull's launch record.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), Box::new(FailingSpawner));
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        let hull_entity = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 1, 0);
        let hull = RealmId::Ship(hull_entity);
        let old = sys(41).child(vd_core::worldgen::level_of(hull));
        rlm.ledger
            .record_demand(&sys(42), DemandVerb::SpinUp, UniverseTick(1), Fence(1));
        rlm.ledger
            .record_demand(&old, DemandVerb::SpinUp, UniverseTick(5), Fence(1));
        let _ = dir.grant(
            DirectoryKey::Realm(hull),
            vd_wire::seams::directory::AuthorityRef::Shard(NodeId(1_007)),
            Fence(1),
            UniverseTick(1),
        );
        let new = rlm
            .reparent(hull, sys(42).lowered(), &dir)
            .expect("the cell moves house");
        assert_eq!(new, sys(42).child(vd_core::worldgen::level_of(hull)));
        assert_eq!((rlm.reparents_applied, rlm.reparents_unresolved), (1, 0));
        assert!(rlm.ledger.get(old.path()).is_none(), "the old cell is gone");
        assert!(
            rlm.ledger.get(new.path()).is_some(),
            "the new cell is there"
        );
    }

    #[test]
    fn a_child_that_starts_and_dies_without_registering_is_counted_as_a_failed_launch() {
        // THE RESPAWN LOOP, CLOSED (owner ruling 2026-08-24, slice S1).
        //
        // A successful fork used to count as a successful LAUNCH and clear the failure streak. But a
        // fork only proves a process started — not that a realm came up. A child that starts and exits
        // at once (it refuses its durable store, its port is taken, its config is wrong) therefore never
        // engaged the backoff, and the reconciler respawned it at the base cooldown forever.
        //
        // That failure mode is not hypothetical: the rest of this slice built a store that REFUSES, and
        // a refusing shard is exactly a child that starts and dies.
        //
        // RED BEFORE THE FIX: with the streak cleared at the fork, the assertion below reads zero.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        let dir = DirectoryCore::new(DirectoryTuning::default());
        let coord = sys(41);
        let path = coord.path().clone();

        // A launch that forks fine…
        rlm.exec_spinup(&coord, UniverseTick(1));
        let child = *rlm
            .launches
            .minted
            .get(&path)
            .and_then(|n| n.keys().next())
            .expect("the fork minted a child");
        assert_eq!(
            rlm.launches.fail_streak.get(&path).copied(),
            None,
            "a fork that succeeded is not yet a failure — nothing is known about it yet"
        );
        assert!(
            !rlm.launches.minted.is_empty(),
            "the child is being watched"
        );

        // …and then the child DIES, and no realm head ever appeared. This is the shape of a shard that
        // starts and immediately refuses its durable store — which is precisely what the rest of this
        // slice built, and why this loop had to be closed before that refusal shipped.
        rlm.spawner.kill_realm(child).expect("the child dies");
        let past_ttl = UniverseTick(1 + rlm.tuning.launch_ttl_ticks + 1);
        let _ = rlm.read_live(); // each sweep reads the launcher's live set first (F8-9)
        rlm.reconcile_launches(&dir, past_ttl);

        assert_eq!(
            rlm.launches.fail_streak.get(&path).copied(),
            Some(1),
            "a child that died without ever registering must count as a failed launch, or nothing ever \
             backs off and the reconciler respawns it forever"
        );
        assert!(
            rlm.launches.minted.is_empty(),
            "and it stops being watched — it is gone"
        );
    }

    #[test]
    fn a_launch_is_proven_by_the_realm_registering_and_that_is_what_clears_the_streak() {
        // THE OTHER HALF, and the reason the streak moved: a launch is successful when the REALM comes
        // up, not when the process does. Without this the streak would only ever grow and a realm that
        // recovered would stay in backoff forever — which would be a different bug of the same family.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        let coord = sys(42);
        let path = coord.path().clone();

        // Start from a realm that has already failed twice.
        rlm.launches.fail_streak.insert(path.clone(), 2);
        rlm.exec_spinup(&coord, UniverseTick(1));
        assert_eq!(
            rlm.launches.fail_streak.get(&path).copied(),
            Some(2),
            "forking does not clear the streak"
        );

        // Now the realm registers — the only thing that proves the launch worked.
        dir.grant(
            DirectoryKey::Realm(coord.lowered()),
            AuthorityRef::Shard(NodeId(1000)),
            Fence(1),
            UniverseTick(2),
        );
        rlm.reconcile_launches(&dir, UniverseTick(2));

        assert_eq!(
            rlm.launches.fail_streak.get(&path).copied(),
            None,
            "the head appearing is what clears the streak"
        );
    }

    #[test]
    fn a_wedged_handoff_alarms_once_and_can_alarm_again_after_it_clears() {
        // AN ALARM NOBODY TESTED IS AN ALARM THAT FAILS QUIETLY. This is the operator-facing end of the
        // arrival shield: it fires when a hand-off has held its destination realm alive past its ENTIRE
        // budget, which means wedged rather than slow.
        //
        // ONCE PER HAND-OFF, not once per sweep — and that is the whole subtlety. A wedged saga re-reports
        // every single tick, forever. An error line per tick at 20Hz is not an alarm; it is how a real
        // alarm gets muted by the people who most need to see it.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        assert_eq!(rlm.arrivals_shield_expired, 0);

        rlm.report_expired_arrivals(&[expired(1)]);
        assert_eq!(rlm.arrivals_shield_expired, 1, "the first sighting alarms");

        // The same wedged hand-off, still wedged, sweep after sweep: counted ONCE.
        rlm.report_expired_arrivals(&[expired(1)]);
        rlm.report_expired_arrivals(&[expired(1)]);
        assert_eq!(
            rlm.arrivals_shield_expired, 1,
            "a hand-off that stays wedged does not re-alarm every tick"
        );

        // A DIFFERENT wedged hand-off is its own alarm — the dedup is per hand-off, not a global latch
        // that would swallow every later failure.
        rlm.report_expired_arrivals(&[expired(1), expired(2)]);
        assert_eq!(rlm.arrivals_shield_expired, 2);

        // THE PRUNE, which is what stops the memory of alarmed hand-offs growing without bound — and what
        // makes the alarm re-armable. Once a transfer stops being reported it is forgotten…
        rlm.report_expired_arrivals(&[]);
        // …so if it ever wedges again, that is a NEW event and it alarms again. Without the prune this
        // would stay silent forever after the first occurrence, which is the failure mode that looks
        // exactly like "the problem went away".
        rlm.report_expired_arrivals(&[expired(1)]);
        assert_eq!(
            rlm.arrivals_shield_expired, 3,
            "a hand-off that wedges, clears, and wedges again alarms both times"
        );
    }

    #[test]
    fn resolve_rlm_tuning_arms_only_under_demand() {
        // --demand OFF => the fully-INERT default (never sweeps; boot byte-identical); validate vacuous.
        let inert = resolve_rlm_tuning(false, 20, 100, 10);
        assert_eq!(inert, RlmTuning::default());
        assert_eq!(inert.reconcile_interval_ticks, 0);
        assert_eq!(inert.validate(), Ok(()));
        // --demand ON => the boot-floored live budget; validate-clean; min_dwell covers the measured boot.
        let armed = resolve_rlm_tuning(true, 20, 100, 10);
        assert_eq!(armed, RlmTuning::cloud_with_boot(20, 100, 10));
        assert_eq!(armed.reconcile_interval_ticks, 1);
        assert_eq!(armed.validate(), Ok(()));
        assert!(armed.min_dwell_ticks() >= 100 + 10);
    }

    fn demand_frame(coord: &RealmCoord, verb: DemandVerb, tick: u64, fence: u64) -> Inbound {
        demand_frame_from(coord, verb, tick, fence, NodeId(7))
    }

    /// [`demand_frame`] with a caller-chosen SENDER — the provenance tests name who is demanding.
    fn demand_frame_from(
        coord: &RealmCoord,
        verb: DemandVerb,
        tick: u64,
        fence: u64,
        from: NodeId,
    ) -> Inbound {
        let bytes = postcard::to_allocvec(&InterShardFlow::RealmDemand(RealmDemand {
            child: coord.clone(),
            parent_fence: Fence(fence),
            verb,
            universe_tick: UniverseTick(tick),
        }))
        .expect("encode");
        Inbound::Wire {
            from,
            class: MsgClass::Saga,
            bytes: bytes.into(),
        }
    }

    fn run(inbound: Vec<Inbound>) -> RlmReconcilerRes {
        // No directory heads: every sender is UNRESOLVABLE — measured, never gating (the demand
        // still folds; the provenance tests below pin all four sender classes explicitly).
        run_with_dir(DirectoryCore::new(DirectoryTuning::default()), inbound)
    }

    /// [`run`] with caller-built directory heads — the provenance tests grant who holds what.
    fn run_with_dir(dir: DirectoryCore, inbound: Vec<Inbound>) -> RlmReconcilerRes {
        crate::init_test_tracing();
        let mut world = World::new();
        world.insert_resource(InboundBox(inbound));
        world.insert_resource(crate::orchestrator::DirectoryRes(dir));
        world.insert_resource(RlmReconcilerRes::new(RlmTuning::cloud(20), spawner()));
        let mut schedule = vd_sim::schedule::tick_schedule();
        schedule.add_systems(record_realm_demands);
        schedule.run(&mut world);
        world.remove_resource::<RlmReconcilerRes>().expect("res")
    }

    /// Ingest `inbound` into an EXISTING reconciler through the UNCHANGED `record_realm_demands` system
    /// (mirrors [`run`] but folds into a res that already carries state), returning it for the next drive.
    fn ingest_into(rlm: RlmReconcilerRes, inbound: Vec<Inbound>) -> RlmReconcilerRes {
        crate::init_test_tracing();
        let mut world = World::new();
        world.insert_resource(InboundBox(inbound));
        world.insert_resource(crate::orchestrator::DirectoryRes(DirectoryCore::new(
            DirectoryTuning::default(),
        )));
        world.insert_resource(rlm);
        let mut schedule = vd_sim::schedule::tick_schedule();
        schedule.add_systems(record_realm_demands);
        schedule.run(&mut world);
        world.remove_resource::<RlmReconcilerRes>().expect("res")
    }

    #[test]
    fn ingest_folds_each_verb_into_the_ledger() {
        let rlm = run(vec![
            demand_frame(&sys(7), DemandVerb::SpinUp, 100, 1),
            demand_frame(&sys(8), DemandVerb::Empty, 100, 1),
            demand_frame(&sys(7), DemandVerb::KeepAlive, 104, 1),
        ]);
        // sys(7): SpinUp then KeepAlive → last_demand_tick advanced.
        assert_eq!(
            rlm.ledger()
                .get(sys(7).path())
                .expect("cell present")
                .last_demand_tick,
            UniverseTick(104)
        );
        // sys(8): Empty → last_empty latched, never demanded.
        assert_eq!(
            rlm.ledger()
                .get(sys(8).path())
                .expect("cell present")
                .last_empty_tick,
            Some(UniverseTick(100))
        );
        assert_eq!(rlm.ledger().len(), 2);
        assert_eq!(rlm.undecodable_demands, 0);
    }

    #[test]
    fn ingest_counts_an_undecodable_saga_frame() {
        let garbage = Inbound::Wire {
            from: NodeId(7),
            class: MsgClass::Saga,
            bytes: vec![0xFF, 0x00].into(),
        };
        let rlm = run(vec![garbage]);
        assert_eq!(rlm.undecodable_demands, 1);
        assert!(rlm.ledger().is_empty());
    }

    #[test]
    fn ingest_skips_wrong_class_and_non_demand_saga_and_non_wire() {
        // A wrong-class frame (Snapshot), a Saga frame that is a Directory op (another service's), and a
        // non-Wire inbound are ALL skipped — none touches the ledger or the counter.
        let directory_saga = {
            let bytes = postcard::to_allocvec(&InterShardFlow::Directory(
                vd_wire::seams::directory::DirectoryOp::HeadRead {
                    key: vd_wire::seams::directory::DirectoryKey::Realm(
                        vd_core::pose::RealmId::System(7),
                    ),
                },
            ))
            .expect("encode");
            Inbound::Wire {
                from: NodeId(7),
                class: MsgClass::Saga,
                bytes: bytes.into(),
            }
        };
        let wrong_class = Inbound::Wire {
            from: NodeId(7),
            class: MsgClass::Snapshot,
            bytes: vec![0x00].into(),
        };
        let non_wire = Inbound::NodeUnreachable {
            to: NodeId(9),
            class: MsgClass::Saga,
            undelivered: MsgId(0),
        };
        let rlm = run(vec![directory_saga, wrong_class, non_wire]);
        assert!(rlm.ledger().is_empty());
        assert_eq!(
            rlm.undecodable_demands, 0,
            "a valid non-demand frame is not undecodable"
        );
    }

    // ---- demand provenance (owner ruling 2026-08-15, item 11: measure-only) ----------------------

    /// A two-level coord (System 1 → Planet `seed`) so the PARENT arm of the provenance check has a
    /// resolvable head to name.
    fn planet_in_sys1(seed: u64) -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(vec![
            RealmLevel::new(RealmKindTag::System, 1),
            RealmLevel::new(RealmKindTag::Planet, seed),
        ]))
        .expect("two-level path has a leaf")
    }

    #[test]
    fn a_demand_from_the_parents_holder_or_the_realms_own_holder_is_lawful() {
        // OWN-holder arm: node 7 holds System(7) itself (the own-coord keep-alive) — no mismatch.
        let mut own = dir();
        grant(&mut own, RealmId::System(7), 7, 1);
        let rlm = run_with_dir(
            own,
            vec![demand_frame_from(
                &sys(7),
                DemandVerb::KeepAlive,
                100,
                1,
                NodeId(7),
            )],
        );
        assert_eq!(
            rlm.demand_sender_mismatch, 0,
            "the realm's own holder is lawful"
        );
        assert_eq!(rlm.ledger().len(), 1);

        // PARENT-holder arm: node 7 holds System(1); it demands the planet UNDER it — no mismatch
        // (the child's own head does not exist yet; that is exactly the warm-ahead spin-up shape).
        let mut parent = dir();
        grant(&mut parent, RealmId::System(1), 7, 1);
        let rlm = run_with_dir(
            parent,
            vec![demand_frame_from(
                &planet_in_sys1(4),
                DemandVerb::SpinUp,
                100,
                1,
                NodeId(7),
            )],
        );
        assert_eq!(
            rlm.demand_sender_mismatch, 0,
            "the parent's holder is lawful"
        );
        assert_eq!(rlm.ledger().len(), 1);
    }

    #[test]
    fn a_mismatched_sender_is_counted_and_the_demand_is_still_honored() {
        // BOTH heads resolve — to node 8 — and node 7 demands: a mismatch, counted + warned, and the
        // demand folds into the ledger UNCHANGED (observe mode: the warm-ahead path never eats a
        // blind window; enforcement waits for cloud mTLS).
        let mut d = dir();
        grant(&mut d, RealmId::System(1), 8, 1);
        grant(&mut d, RealmId::Planet(4), 8, 1);
        let rlm = run_with_dir(
            d,
            vec![demand_frame_from(
                &planet_in_sys1(4),
                DemandVerb::SpinUp,
                100,
                1,
                NodeId(7),
            )],
        );
        assert_eq!(rlm.demand_sender_mismatch, 1, "the stranger is measured");
        assert_eq!(
            rlm.ledger()
                .get(planet_in_sys1(4).path())
                .expect("the demand was honored despite the mismatch")
                .last_demand_tick,
            UniverseTick(100)
        );
    }

    #[test]
    fn an_unresolvable_head_is_counted_and_the_demand_is_still_honored() {
        // NO head resolves (empty directory — e.g. a rebuilt orchestrator before re-grants): counted
        // as unresolvable, and the demand is still honored (the same observe-only rule).
        let rlm = run(vec![demand_frame(&sys(7), DemandVerb::SpinUp, 100, 1)]);
        assert_eq!(
            rlm.demand_sender_mismatch, 1,
            "unresolvable is measured too"
        );
        assert_eq!(
            rlm.ledger()
                .get(sys(7).path())
                .expect("the demand was honored despite no resolvable head")
                .last_demand_tick,
            UniverseTick(100)
        );
    }

    #[test]
    fn reconciler_res_new_is_inert_gauges_zero() {
        let rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        assert_eq!(rlm.tuning().reconcile_interval_ticks, 0);
        assert_eq!(rlm.spins_requested, 0);
        assert_eq!(rlm.desired_gauge, 0);
        assert!(rlm.ledger().is_empty());
        assert!(rlm.launches.live().is_empty());
    }

    // ---- slice 3d — reconcile_and_drive (execute) -----------------------------------------------

    use vd_sim::directory::{DirectoryCore, DirectoryTuning};
    use vd_sim::io::SpawnError;
    use vd_sim::rlm::LedgerDelta;
    use vd_wire::seams::directory::{AuthorityRef, DirectoryKey};

    use vd_core::pose::RealmId;

    fn dir() -> DirectoryCore {
        DirectoryCore::new(DirectoryTuning::default())
    }

    fn grant(dir: &mut DirectoryCore, rid: RealmId, node: u64, fence: u64) {
        dir.grant(
            DirectoryKey::Realm(rid),
            AuthorityRef::Shard(NodeId(node)),
            Fence(fence),
            UniverseTick(0),
        );
    }

    fn head_present(dir: &DirectoryCore, rid: RealmId) -> bool {
        dir.head(DirectoryKey::Realm(rid)).is_some()
    }

    /// A spawner that always refuses — for the launch-failure backoff test and for the reparent whose
    /// launch record cannot be rewritten.
    struct FailingSpawner;
    impl RealmSpawner for FailingSpawner {
        fn spawn_realm(&self, _c: &RealmCoord, _t: UniverseTick) -> Result<NodeId, SpawnError> {
            Err(SpawnError::UnknownNode(NodeId(0)))
        }
        fn kill_realm(&self, _n: NodeId) -> Result<(), SpawnError> {
            Ok(())
        }
        fn live_nodes(&self) -> std::collections::BTreeSet<NodeId> {
            std::collections::BTreeSet::new()
        }
        fn reparent_realm(&self, _n: NodeId, _c: &RealmCoord) -> Result<(), SpawnError> {
            Err(SpawnError::LaunchFailed {
                reason: "a refusing spawner keeps no launch record".into(),
            })
        }
    }

    /// A spawner that reports a spawn Ok but whose node NEVER shows up live (a silent async failure — a
    /// crash-looped pod). Models the BUG-B "spawned but vanished" case the mem twin can't produce.
    struct GhostSpawner;
    impl RealmSpawner for GhostSpawner {
        fn spawn_realm(&self, _c: &RealmCoord, _t: UniverseTick) -> Result<NodeId, SpawnError> {
            Ok(NodeId(999))
        }
        fn kill_realm(&self, _n: NodeId) -> Result<(), SpawnError> {
            Ok(())
        }
        fn live_nodes(&self) -> std::collections::BTreeSet<NodeId> {
            std::collections::BTreeSet::new()
        }
    }

    #[test]
    fn drive_spawns_a_demanded_realm_once_then_holds_while_launching() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1);
        assert_eq!(
            rlm.launches.minted.get(sys(7).path()).map(BTreeMap::len),
            Some(1)
        );
        // Next sweep: launching (minted, no head) ⇒ NO second spawn (BUG-B).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(101),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1, "no double-spawn while launching");
        // RLM 5d C-1 idempotency-by-coord.path: a genuinely RE-ISSUED SpinUp on the still-launching coord
        // is ALSO a no-op. The suppression is keyed on the minted node under `sys(7).path()` (the lineage
        // path), NOT on the incarnation — the allocator WOULD mint a fresh NodeId/cookie, but `launch_present`
        // for the path blocks the emit. So a re-issued demand can never orphan a second incarnation.
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(102), Fence(2));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(102),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.spins_requested, 1,
            "a re-issued SpinUp on a live/launching coord is idempotent (path-keyed, not incarnation-keyed)"
        );
        assert_eq!(
            rlm.launches.minted.get(sys(7).path()).map(BTreeMap::len),
            Some(1),
            "still exactly one minted node for the path — no second incarnation"
        );
    }

    #[test]
    fn ingest_reconcile_drive_5f3a_bootstrap_ride_spins_the_whole_home_lineage() {
        // RLM 5f-3a — the OQ-4 "ride" contract (Layer-2, ingest→reconcile→drive). ONE synthetic RealmDemand
        // for the player's DEEPEST home realm — the Area-A box at x=25, resolved by the REAL 5f-2 resolver
        // `container_coord_at` to the 5-level lineage [Universe(0), Galaxy(1), System(7), Planet(7),
        // Area(7)] — injected through the UNCHANGED source-agnostic `record_realm_demands` ingress, must
        // spin up the WHOLE ancestor chain in ONE reconcile sweep, STRUCTURALLY via
        // ledger→reconcile→ancestor_close→spawn. ANTI-BYPASS: this test ONLY ever pushes a Wire{Saga} demand
        // frame (`demand_frame` → `record_realm_demands`); it NEVER calls `spawn_realm` / a direct spawn
        // hook, so passing proves the seed rode the ONE machinery.
        use RealmKindTag::{Area, Galaxy, Planet, System, Universe};
        use vd_core::pose::RealmId;
        use vd_core::worldgen::coord_of_realm;
        use vd_physics::worldgen::realm_regions_for;

        // NAMED in the FIXTURE forest: the deepest realm there is an AREA, which players build and the
        // generator never makes. Naming a generated realm instead would give a 3-level chain and the test
        // would claim to prove a 5-level one. The realm used to be said as the position (25,0,0) and
        // descended for; the descent is gone, so the test names what it always meant.
        let deepest = coord_of_realm(&realm_regions_for(0), RealmId::Area(7))
            .expect("the fixture forest holds the deep area home");
        let lin = |levels: &[(RealmKindTag, u64)]| -> RealmPath {
            RealmPath::from_levels(levels.iter().map(|&(k, s)| RealmLevel::new(k, s)).collect())
        };
        let expected: std::collections::BTreeSet<RealmPath> = [
            lin(&[(Universe, 0)]),
            lin(&[(Universe, 0), (Galaxy, 1)]),
            lin(&[(Universe, 0), (Galaxy, 1), (System, 7)]),
            lin(&[(Universe, 0), (Galaxy, 1), (System, 7), (Planet, 7)]),
            lin(&[
                (Universe, 0),
                (Galaxy, 1),
                (System, 7),
                (Planet, 7),
                (Area, 7),
            ]),
        ]
        .into_iter()
        .collect();

        // Ingest ONE Wire{Saga} demand for the deepest home (build the World exactly like `run`), then
        // reconcile+drive at tick 100 (NONZERO — a post-ClockSync tick).
        let mut rlm = run(vec![demand_frame(&deepest, DemandVerb::SpinUp, 100, 1)]);
        let mut d = dir();
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.spins_requested, 5,
            "one leaf demand spins the whole 5-level home lineage in one sweep"
        );
        assert_eq!(rlm.undecodable_demands, 0);
        let minted: std::collections::BTreeSet<RealmPath> =
            rlm.launches.minted.keys().cloned().collect();
        assert_eq!(
            minted, expected,
            "minted EXACTLY the whole Universe→Area ancestor chain — nothing missing, nothing extra"
        );

        // A SECOND sweep at the next tick is a NO-OP: the chain is launching (minted, no head) ⇒ nothing
        // re-spawns (idempotent, launching-not-double-spawned).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(101),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.spins_requested, 5,
            "second sweep is idempotent — a launching chain is not re-spawned"
        );

        // Control — the fence is CARRIED, not AUTHORISING: a re-injected demand for the SAME home with a
        // DIFFERENT `parent_fence` yields the byte-identical spawn set (reconcile never reads `last_fence`
        // for a decision, rlm.rs ~206-208). spins_requested stays 5.
        let mut rlm = ingest_into(
            rlm,
            vec![demand_frame(&deepest, DemandVerb::SpinUp, 102, 999)],
        );
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(102),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.spins_requested, 5,
            "a different parent_fence changes nothing — the fence is carried, never authorising"
        );
    }

    #[test]
    fn a_recovered_launch_seed_suppresses_the_respawn_on_the_first_sweep() {
        // RLM 5e-3b (D10): the crash-recovery half of idempotency-by-coord.path. A rebuilt orchestrator
        // seeded (from the durable launch ledger) with a survivor for `sys(7)` does NOT re-spawn it on the
        // first sweep even under a re-asserted SpinUp — `launch_present` is true from the SEED (read by the
        // pure kernel before any drain). The empty-seed control arm proves the seed is the differentiator.
        let seed: LaunchSeed = [(
            sys(7).path().clone(),
            [(NodeId(50), UniverseTick(90))].into_iter().collect(),
        )]
        .into_iter()
        .collect();
        let mut seeded = RlmReconcilerRes::with_launch_seed(RlmTuning::cloud(20), spawner(), seed);
        let mut d = dir();
        seeded
            .ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        seeded.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(
            seeded.spins_requested, 0,
            "the recovered launch seed suppresses the re-spawn (path-keyed launch_present)"
        );

        // Control: the SAME demand with an EMPTY (genesis) seed DOES spawn — so it is the seed, not some
        // other guard, that suppressed the re-spawn above.
        let mut cold = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d2 = dir();
        cold.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        cold.reconcile_and_drive(
            &mut d2,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(
            cold.spins_requested, 1,
            "an unseeded (genesis) reconciler spawns the demanded realm"
        );
    }

    #[test]
    fn drive_launch_reconcile_drops_a_minted_node_once_its_head_appears() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.launches.minted.get(sys(7).path()).map(BTreeMap::len),
            Some(1)
        );
        // The shard self-grants its head ⇒ the launch reconcile drains the minted node.
        grant(&mut d, RealmId::System(7), 50, 1);
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(102),
            &BTreeSet::new(),
        );
        assert!(
            !rlm.launches.minted.contains_key(sys(7).path()),
            "head appeared ⇒ launch drained (BUG-B)"
        );
    }

    #[test]
    fn drive_kills_a_teardown_ready_realm_and_revokes_its_head() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 3);
        let now = UniverseTick(500);
        rlm.ledger.record_demand(
            &sys(7),
            DemandVerb::Empty,
            UniverseTick(now.0 - 2),
            Fence(1),
        );
        let mut open = LedgerDelta::default();
        open.set_draining.insert(
            sys(7).path().clone(),
            Some(UniverseTick(now.0 - rlm.tuning.teardown_drain_ticks)),
        );
        rlm.ledger.apply_delta(&open);
        rlm.reconcile_and_drive(&mut d, &|_n| false, &|_k| false, now, &BTreeSet::new());
        assert_eq!(rlm.teardowns_reaped, 1);
        assert!(
            !head_present(&d, RealmId::System(7)),
            "head revoked on kill"
        );
        // Post-kill gauges: nothing desired, nothing running.
        assert_eq!(rlm.desired_gauge, 0);
        assert_eq!(rlm.running_gauge, 0);
    }

    #[test]
    fn drive_reaps_a_head_whose_shard_died_with_its_launcher_without_any_wire_evidence() {
        // THE POD SHAPE (measured in k3d): the orchestrator and every shard it forked die together.
        // The rebuilt orchestrator's durable directory still names the dead shard as the realm's
        // head; no frame ever goes to a node with no address, so the latch NEVER fires. Here the
        // latch is silent throughout (`|_| false`); the launcher's own ledger must carry the reap.
        let t = RlmTuning::cloud(20);
        let cd = t.spinup_cooldown_ticks;
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let mut rlm = RlmReconcilerRes::new(t, Box::new(sp.clone()));
        let mut d = dir();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1);
        assert_eq!(sp.live_nodes(), BTreeSet::from([NodeId(1000)]));
        // The shard registered (its head is up), then the pod died: the process is simply gone.
        grant(&mut d, RealmId::System(7), 1000, 3);
        // ★ The dead shard also held a hull's EXTERIOR key (it authored the hull's placement): the
        // dormant-then-return hull read its parent off this record for a minute.
        let hull = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 1, 0);
        d.grant(
            DirectoryKey::Ship(hull),
            AuthorityRef::Shard(NodeId(1000)),
            Fence(3),
            UniverseTick(0),
        );
        sp.crash(NodeId(1000));
        // Still demanded (the login re-asserts it); the latch stays silent ⇒ the ledger says dead ⇒
        // ForceReap: the stale head is force-revoked this sweep and nothing spawns in the same sweep.
        rlm.ledger.record_demand(
            &sys(7),
            DemandVerb::SpinUp,
            UniverseTick(100 + cd),
            Fence(2),
        );
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100 + cd),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.retired_heads_reaped, 2,
            "reaped by the launcher's truth, before the kernel: the realm key and the hull's exterior key"
        );
        assert_eq!(
            rlm.force_reaps, 0,
            "nothing left for the kernel's zombie arm"
        );
        assert!(
            !head_present(&d, RealmId::System(7)),
            "the dead shard's head is gone"
        );
        assert_eq!(
            d.head(DirectoryKey::Ship(hull)),
            None,
            "the dead shard's exterior lease is gone with it"
        );
        // The re-spawned planet leases the hull's exterior key at genesis, as every parent does:
        // GRANTED now, where the dead record refused it.
        assert_eq!(
            d.grant(
                DirectoryKey::Ship(hull),
                AuthorityRef::Shard(NodeId(1001)),
                Fence::GENESIS.next(),
                UniverseTick(100 + cd),
            ),
            vd_sim::directory::GrantOutcome::Granted
        );
        assert_eq!(rlm.running_gauge, 0, "the gauge agrees with the decision");
        // Next sweep, past the cooldown: head gone, still demanded ⇒ a FRESH shard (a new id, never
        // the dead one), so the login's peer locate is answered by a launch record that exists.
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100 + 2 * cd),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 2);
        assert_eq!(sp.live_nodes(), BTreeSet::from([NodeId(1001)]));
    }

    #[test]
    fn a_rebuilt_orchestrator_reaps_every_head_its_dead_shards_hold_demanded_or_not() {
        // The restart shape: the directory came back from disk naming shards this launcher minted
        // before the pod died. Nobody demands the galaxy yet (the ledger is empty); its head must go
        // all the same, or the fresh home asks for a parent no launch record can name.
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), Box::new(sp.clone()));
        let mut d = dir();
        // Two shards this launcher minted: the home (demanded below) and the galaxy (never demanded).
        let home = sp.spawn_realm(&sys(7), UniverseTick(1)).expect("home");
        let galaxy = sp.spawn_realm(&sys(8), UniverseTick(1)).expect("galaxy");
        grant(&mut d, RealmId::System(7), home.0, 3);
        grant(&mut d, RealmId::System(8), galaxy.0, 4);
        // A head an ANCHOR holds (a static shard the operator booked, below the mint band) and a
        // session row: neither is the launcher's to judge.
        grant(&mut d, RealmId::System(9), 2, 5);
        d.grant(
            DirectoryKey::Session(vd_core::SessionId(77)),
            AuthorityRef::Gateway(NodeId(2)),
            Fence(6),
            UniverseTick(0),
        );
        // A third minted shard whose head is transfer-locked when it dies: the revoke is refused and
        // the head stands for this sweep.
        let locked = sp.spawn_realm(&sys(10), UniverseTick(1)).expect("locked");
        grant(&mut d, RealmId::System(10), locked.0, 7);
        assert!(d.lock_transfer(
            DirectoryKey::Realm(RealmId::System(10)),
            vd_core::TransferId(1)
        ));
        // The pod dies: every minted shard is gone, with no wire evidence.
        sp.crash(home);
        sp.crash(galaxy);
        sp.crash(locked);
        // The launch bookkeeping a crash-recovery seed leaves behind: a minted entry for the home
        // (reaped below ⇒ dropped) and one for the anchor's realm (kept: its head is not ours).
        rlm.launches
            .minted
            .entry(sys(7).path().clone())
            .or_default()
            .insert(home, UniverseTick(1));
        rlm.launches
            .minted
            .entry(sys(9).path().clone())
            .or_default()
            .insert(NodeId(2), UniverseTick(1));
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.retired_heads_reaped, 2);
        // The reader the lease reaper uses: the launcher's word on a node it minted, and silence
        // on an anchor it never did.
        assert!(rlm.retired(home));
        assert!(!rlm.retired(NodeId(2)));
        // The reaped realm's OLD pending launch went with its head; the entry now names only the
        // fresh shard this sweep spun up for the demand. The anchor's realm kept its entry.
        let home_minted = rlm.launches.minted.get(sys(7).path()).expect("re-spawned");
        assert!(!home_minted.contains_key(&home), "the dead launch is gone");
        assert_eq!(home_minted.len(), 1, "one fresh launch pending");
        // The anchor realm's entry survived the reap (its head is not ours) and was then drained by
        // the launch bookkeeping the normal way: its head is up.
        assert!(!rlm.launches.minted.contains_key(sys(9).path()));
        assert!(!head_present(&d, RealmId::System(7)));
        assert!(
            !head_present(&d, RealmId::System(8)),
            "undemanded, reaped all the same"
        );
        assert!(
            head_present(&d, RealmId::System(9)),
            "the anchor's head is not ours to judge"
        );
        assert!(
            d.head(DirectoryKey::Session(vd_core::SessionId(77)))
                .is_some(),
            "a session row is never a realm head"
        );
        assert!(
            head_present(&d, RealmId::System(10)),
            "transfer-locked: refused, stands"
        );
        // The demanded home is re-spawned FRESH (a new id, never the dead one).
        assert_eq!(rlm.spins_requested, 1);
        assert_eq!(sp.live_nodes(), BTreeSet::from([NodeId(1003)]));
    }

    #[test]
    fn a_reseeded_launch_never_feeds_the_boot_gauge_but_a_fresh_one_does() {
        // The restart shape: the seed carries a pre-crash mint tick (1); the head appears at 5,000.
        let t = RlmTuning::cloud(20);
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let seeded = sp.spawn_realm(&sys(7), UniverseTick(1)).expect("seeded");
        let mut seed = LaunchSeed::new();
        seed.entry(sys(7).path().clone())
            .or_default()
            .insert(seeded, UniverseTick(1));
        let mut rlm = RlmReconcilerRes::with_launch_seed(t, Box::new(sp.clone()), seed);
        let mut d = dir();
        grant(&mut d, RealmId::System(7), seeded.0, 3);
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(5_000),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.boot_ticks_observed_max(),
            0,
            "a pre-crash mint is not a boot we saw"
        );
        assert!(rlm.launches.seeded.is_empty(), "drained with its entry");
        // A fresh fork: minted at 5,000, its head up at 5,050 ⇒ the gauge reads fifty.
        rlm.ledger
            .record_demand(&sys(8), DemandVerb::SpinUp, UniverseTick(5_000), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(5_000),
            &BTreeSet::new(),
        );
        let fresh = *sp.live_nodes().iter().max().expect("a fresh shard");
        grant(&mut d, RealmId::System(8), fresh.0, 4);
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(5_050),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.boot_ticks_observed_max(), 50);
    }

    #[test]
    fn drive_force_reaps_a_zombie_then_respawns_next_sweep() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 3);
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        // node 50 DEAD ⇒ zombie ⇒ ForceReap (force-revoke the stale head).
        rlm.reconcile_and_drive(
            &mut d,
            &|n| n == NodeId(50),
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.force_reaps, 1);
        assert!(
            !head_present(&d, RealmId::System(7)),
            "zombie head force-revoked"
        );
        assert_eq!(
            rlm.spins_requested, 0,
            "no spawn the same sweep as the reap"
        );
        // Next sweep: head gone, still demanded ⇒ re-spawn (self-heal).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(101),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1);
    }

    // ---- ★ F7-8: the force-reap of a dead holder's realm takes each other key of that holder with it ----------------

    /// The key of the hull `n` (`Ship(h_n)` in the step 1 plan's §3.103 item 4).
    fn hull(n: u64) -> DirectoryKey {
        DirectoryKey::Ship(vd_core::EntityId::pack(
            vd_core::entity_kind::EntityKind::Ship,
            1,
            n,
            0,
        ))
    }

    /// Grant `key` to the shard `node` at `fence`.
    fn grant_key(dir: &mut DirectoryCore, key: DirectoryKey, node: NodeId, fence: u64) {
        let _ = dir.grant(
            key,
            AuthorityRef::Shard(node),
            Fence(fence),
            UniverseTick(0),
        );
    }

    /// Where `key`'s head is: its holder and its fence, or `None` with no record.
    fn at(dir: &DirectoryCore, key: DirectoryKey) -> Option<(NodeId, Fence)> {
        dir.head(key).map(|r| (r.authority.node(), r.fence))
    }

    /// The directory of G-REAP-KEYS (a) and (b): the anchor (node 50, under the test spawner's band, so never retired)
    /// holds System 7 (fence 3, demanded), System 8 (fence 2, no cell), the parked hull h1 (fence 5) and the hull h2
    /// (fence 6) that a live hand-over owns; the live node 60 holds the hull h3 (fence 4).
    fn anchor_directory(rlm: &mut RlmReconcilerRes) -> DirectoryCore {
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 3);
        grant(&mut d, RealmId::System(8), 50, 2);
        grant_key(&mut d, hull(1), NodeId(50), 5);
        grant_key(&mut d, hull(2), NodeId(50), 6);
        grant_key(&mut d, hull(3), NodeId(60), 4);
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        d
    }

    /// One sweep of G-REAP-KEYS (a) and (b): node 50 latched dead, the hull h2 owned by a live hand-over.
    fn anchor_sweep(rlm: &mut RlmReconcilerRes, d: &mut DirectoryCore) {
        rlm.reconcile_and_drive(
            d,
            &|n| n == NodeId(50),
            &|k| k == hull(2),
            UniverseTick(100),
            &BTreeSet::new(),
        );
    }

    /// ★ G-REAP-KEYS (a) THE ANCHOR (F7-8; ruling PH73; the step 1 plan's §3.103 item 4, gate 1; written before its run):
    /// one sweep force-reaps System 7's head at the dead anchor and, in the same sweep, revokes each other `Realm` and
    /// `Ship` key of the anchor, except the key that a live hand-over owns; a key of a live node stays. Then the water
    /// gives a later request for h1 the fence 6. PREDICTED on `4fca3082`: FAILS (System 8's head and h1 stay at node 50,
    /// and the later request is refused).
    ///
    /// **Example.** The planet's computer, which the launcher did not start, dies with a parked hull's key; the
    /// orchestrator reaps the planet and the hull's key together, so the planet's new computer can take the hull.
    #[test]
    fn g_reap_keys_a_the_force_reap_takes_each_other_key_of_the_anchor() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = anchor_directory(&mut rlm);
        anchor_sweep(&mut rlm, &mut d);
        let _ = d.grant(
            hull(1),
            AuthorityRef::Shard(NodeId(70)),
            Fence::GENESIS.next(),
            UniverseTick(101),
        );
        assert_eq!(
            (
                rlm.force_reaps,
                at(&d, DirectoryKey::Realm(RealmId::System(7))),
                at(&d, DirectoryKey::Realm(RealmId::System(8))),
                at(&d, hull(1)),
                at(&d, hull(2)),
                at(&d, hull(3)),
                rlm.force_reap_keys_revoked,
            ),
            (
                1,
                None,
                None,
                Some((NodeId(70), Fence(6))),
                Some((NodeId(50), Fence(6))),
                Some((NodeId(60), Fence(4))),
                2,
            ),
            "[G-REAP-KEYS (a)] (the force-reaps, System 7, System 8, h1 after node 70's request, h2, h3, the keys revoked \
             with the force-reap)"
        );
    }

    /// ★ G-REAP-KEYS (b) THE REFUSED REVOKE (F7-8; §3.103 item 4, gate 2; written before its run): gate 1's directory
    /// with System 7's head locked by a transfer. The force-reap's revoke is refused, so the anchor's other keys stay
    /// with it: they go with its head at a later sweep. PREDICTED on `4fca3082`: PASSES (the control of part (a)'s
    /// condition).
    #[test]
    fn g_reap_keys_b_a_refused_head_keeps_the_holders_other_keys() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = anchor_directory(&mut rlm);
        assert!(d.lock_transfer(
            DirectoryKey::Realm(RealmId::System(7)),
            vd_core::TransferId(1)
        ));
        anchor_sweep(&mut rlm, &mut d);
        assert_eq!(
            (
                at(&d, DirectoryKey::Realm(RealmId::System(7))),
                at(&d, DirectoryKey::Realm(RealmId::System(8))),
                at(&d, hull(1)),
                rlm.force_reap_keys_revoked,
            ),
            (
                Some((NodeId(50), Fence(3))),
                Some((NodeId(50), Fence(2))),
                Some((NodeId(50), Fence(5))),
                0,
            ),
            "[G-REAP-KEYS (b)] (System 7, System 8, h1, the keys revoked with the force-reap)"
        );
    }

    /// ★ G-REAP-KEYS (c) THE MINTED NODE (F7-8; §3.103 item 4, gate 3; written before its run): a node that the spawner
    /// minted holds System 7's head (demanded) and the hull h1, and the latch reads it dead while the launcher's live set
    /// still holds it. The first sweep force-reaps it (the launcher stops it) and revokes h1 with the head; the second
    /// sweep asks for System 7 again, and the launcher's reaper has nothing left to revoke. PREDICTED on `4fca3082`: FAILS
    /// at the first sweep (the launcher's reaper revokes h1 at the start of the second sweep).
    #[test]
    fn g_reap_keys_c_a_minted_nodes_keys_go_with_its_force_reap() {
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), Box::new(sp.clone()));
        let node = sp.spawn_realm(&sys(7), UniverseTick(1)).expect("minted");
        let mut d = dir();
        grant(&mut d, RealmId::System(7), node.0, 3);
        grant_key(&mut d, hull(1), node, 5);
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|n| n == node,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        let after_first = at(&d, hull(1));
        rlm.reconcile_and_drive(
            &mut d,
            &|n| n == node,
            &|_k| false,
            UniverseTick(101),
            &BTreeSet::new(),
        );
        let named = d
            .entries()
            .filter(|(_, r)| r.authority.node() == node)
            .count();
        assert_eq!(
            (
                after_first,
                rlm.spins_requested,
                rlm.retired_heads_reaped,
                named
            ),
            (None, 1, 0, 0),
            "[G-REAP-KEYS (c)] (h1 after the first sweep, the spins after the second, the launcher's reaps, the keys \
             that name the node)"
        );
    }

    /// The wall time of `run`, in milliseconds.
    // A hand-run measurement of WALL time, which is the thing it measures; the orchestrator's own clock is what this
    // lint protects, and no orchestrator logic reads the wall here.
    #[allow(clippy::disallowed_methods)]
    fn wall_ms(run: impl FnOnce()) -> f64 {
        let start = std::time::Instant::now();
        run();
        start.elapsed().as_secs_f64() * 1.0e3
    }

    /// The directory of G-REAP-KEYS-COST: `n` keys at the live node 3 (a key in ten a hull's, a key in ten a realm's
    /// with no cell in the ledger, the rest players'), and the anchor (node 50) with System 7's head (fence 3, demanded)
    /// and ten parked hulls' keys (fence 5).
    fn cost_directory(rlm: &mut RlmReconcilerRes, n: u64) -> DirectoryCore {
        let mut d = dir();
        for i in 1..=n {
            let key = match i % 10 {
                0 => DirectoryKey::Ship(vd_core::EntityId::pack(
                    vd_core::entity_kind::EntityKind::Ship,
                    2,
                    i,
                    0,
                )),
                5 => DirectoryKey::Realm(RealmId::System(1_000_000 + i)),
                _ => DirectoryKey::Entity(vd_core::EntityId::pack(
                    vd_core::entity_kind::EntityKind::Player,
                    2,
                    i,
                    0,
                )),
            };
            grant_key(&mut d, key, NodeId(3), 1);
        }
        grant(&mut d, RealmId::System(7), 50, 3);
        for h in 1..=10 {
            grant_key(&mut d, hull(h), NodeId(50), 5);
        }
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        d
    }

    /// ★ G-REAP-KEYS-COST (F7-8; the step 1 plan's §3.103 item 5; a reading in a release build on this Mac, not a gate;
    /// its prediction written before its run). One sweep of the realm manager over a directory of 100 000 keys, three
    /// rounds of two sweeps: the anchor alive (no force-reap, so part (a) tests an empty set), and the anchor latched
    /// dead (one force-reap, so part (a) makes its one pass and revokes the anchor's ten hulls). The difference is part
    /// (a)'s pass. PREDICTED: 1.5 to 4 ms (F8-2's pass of the launcher's reaper: 2.05 to 2.70 ms at 100 000 keys).
    ///
    /// `cargo test --release -p vd-node --lib g_reap_keys_cost -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a timing reading: run in a release build on the owner's word"]
    fn g_reap_keys_cost_one_sweep_with_a_force_reap_over_the_directory() {
        let n = 100_000;
        for round in 1..=3 {
            let mut alive = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
            let mut alive_dir = cost_directory(&mut alive, n);
            let alive_ms = wall_ms(|| {
                alive.reconcile_and_drive(
                    &mut alive_dir,
                    &|_n| false,
                    &|_k| false,
                    UniverseTick(100),
                    &BTreeSet::new(),
                );
            });
            let mut dead = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
            let mut dead_dir = cost_directory(&mut dead, n);
            let dead_ms = wall_ms(|| {
                dead.reconcile_and_drive(
                    &mut dead_dir,
                    &|node| node == NodeId(50),
                    &|_k| false,
                    UniverseTick(100),
                    &BTreeSet::new(),
                );
            });
            assert_eq!(
                (
                    alive.force_reap_keys_revoked,
                    dead.force_reaps,
                    dead.force_reap_keys_revoked
                ),
                (0, 1, 10),
                "[G-REAP-KEYS-COST] (the keys revoked with no force-reap, the force-reaps, the keys revoked with it)"
            );
            println!(
                "G-REAP-KEYS-COST, {n} keys, round {round}: a sweep with no force-reap {alive_ms:.3} ms, with one \
                 {dead_ms:.3} ms, the difference {:.3} ms",
                dead_ms - alive_ms
            );
        }
    }

    #[test]
    fn drive_backs_off_after_a_launch_failure_then_retries() {
        let t = RlmTuning::cloud(20);
        let cd = t.spinup_cooldown_ticks;
        let mut rlm = RlmReconcilerRes::new(t, Box::new(FailingSpawner));
        let mut d = dir();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        // Sweep 1: spawn fails ⇒ streak 1.
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1);
        assert_eq!(rlm.spins_failed, 1);
        assert_eq!(
            rlm.launches.fail_streak.get(sys(7).path()).copied(),
            Some(1)
        );
        // Sweep 2 at now = 100 + cooldown: eligible per reconcile, but within the 2×cooldown backoff ⇒ skip.
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100 + cd),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 1, "still backing off ⇒ no 2nd attempt");
        // Sweep 3 at now = 100 + 2×cooldown: past the backoff ⇒ retry (fails again).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100 + 2 * cd),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.spins_requested, 2, "past backoff ⇒ retry");
        assert_eq!(rlm.spins_failed, 2);
        // The failing spawner still kills + lists cleanly (a launcher that can't create can still reap).
        assert!(FailingSpawner.kill_realm(NodeId(0)).is_ok());
        assert!(FailingSpawner.live_nodes().is_empty());
    }

    #[test]
    fn drive_launch_reconcile_holds_a_pending_launch_then_drops_it_past_ttl() {
        let t = RlmTuning::cloud(20);
        let ttl = t.launch_ttl_ticks;
        let mut rlm = RlmReconcilerRes::new(t, Box::new(GhostSpawner));
        let mut d = dir();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        // Sweep 1: spawns (minted 999), NOT live yet, but within the launch TTL ⇒ HELD (a real pod may
        // still be registering — never drop a just-launched node).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert!(
            rlm.launches.minted.contains_key(sys(7).path()),
            "a fresh launch is held through its TTL grace"
        );
        // Sweep past the TTL, still no head + never live ⇒ a silent-async-failure is dropped so a fresh
        // SpinUp re-fires next sweep (BUG-B silent-failure self-heal).
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100 + ttl),
            &BTreeSet::new(),
        );
        assert!(
            !rlm.launches.minted.contains_key(sys(7).path()),
            "a launch that never went live is dropped past its TTL"
        );
        assert!(GhostSpawner.kill_realm(NodeId(999)).is_ok());
    }

    #[test]
    fn drive_gauges_reflect_desired_and_running() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 1); // sys7 has a live head
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::KeepAlive, UniverseTick(100), Fence(1));
        rlm.ledger
            .record_demand(&sys(8), DemandVerb::SpinUp, UniverseTick(100), Fence(1)); // desired, not running
        rlm.reconcile_and_drive(
            &mut d,
            &|_n| false,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(rlm.running_gauge, 1, "only sys7 has a live head");
        assert_eq!(rlm.desired_gauge, 2, "both are demanded");
    }

    #[test]
    fn drive_quiesce_blocks_teardown() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        rlm.arm_quiesce(UniverseTick(10_000));
        assert_eq!(
            rlm.rlm_quiesced_until(),
            UniverseTick(10_000),
            "the freeze watermark reads back what was armed"
        );
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 3);
        let now = UniverseTick(500);
        rlm.ledger.record_demand(
            &sys(7),
            DemandVerb::Empty,
            UniverseTick(now.0 - 2),
            Fence(1),
        );
        rlm.reconcile_and_drive(&mut d, &|_n| false, &|_k| false, now, &BTreeSet::new());
        assert_eq!(rlm.teardowns_reaped, 0, "quiesce blocks the reap");
        assert!(head_present(&d, RealmId::System(7)));
    }

    #[test]
    fn exec_kill_leaves_the_head_and_cell_on_a_refused_revoke() {
        // A Kill whose revoke is REFUSED (a fence race — a newer owner grabbed the realm between the
        // decision and the drive) must LEAVE the head + the cell so the next sweep re-decides, and must NOT
        // count a reap (critique H-1: a refused revoke self-heals rather than desyncing). The synchronous
        // integration path can't produce this race, so the defensive branch is covered by driving
        // `exec_kill` directly with a stale fence.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 50, 5); // head now at fence 5
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::Empty, UniverseTick(100), Fence(1));
        rlm.exec_kill(
            &mut d,
            sys(7).path(),
            NodeId(50),
            Fence(3),
            UniverseTick(200),
        ); // stale fence 3
        assert_eq!(rlm.teardowns_reaped, 0, "a refused revoke counts no reap");
        assert!(
            head_present(&d, RealmId::System(7)),
            "the newer owner's head stands"
        );
        assert!(
            rlm.ledger().get(sys(7).path()).is_some(),
            "the cell is retained for a retry"
        );
    }

    #[test]
    fn apply_revoke_covers_revoked_refused_and_unknown() {
        let mut d = dir();
        grant(&mut d, RealmId::System(7), 1, 5);
        // Refused (stale fence) ⇒ false, head stands.
        assert!(!apply_revoke(&mut d, sys(7).path(), Fence(3)));
        assert!(
            head_present(&d, RealmId::System(7)),
            "a refused revoke leaves the head"
        );
        // Revoked (matching fence) ⇒ true, head gone.
        assert!(apply_revoke(&mut d, sys(7).path(), Fence(5)));
        assert!(!head_present(&d, RealmId::System(7)));
        // UnknownKey (already gone) ⇒ true.
        assert!(apply_revoke(&mut d, sys(7).path(), Fence(5)));
    }

    // ---- slice 3e — the reconcile_realm_lifecycle system (chain wiring) --------------------------

    fn lifecycle_world(rlm: RlmReconcilerRes, tick: u64) -> World {
        let mut world = World::new();
        let cs = vd_sim::runtime::ClockSample {
            universe_tick: UniverseTick(tick),
            ..vd_sim::runtime::ClockSample::default()
        };
        world.insert_resource(cs);
        world.insert_resource(crate::orchestrator::DirectoryRes(DirectoryCore::new(
            DirectoryTuning::default(),
        )));
        world.insert_resource(crate::saga_runtime::SagaRuntimeRes::with_tuning(
            vd_sim::saga::SagaTuning::default(),
        ));
        world.insert_resource(crate::orchestrator::DynamicClockPeers::default());
        world.insert_resource(vd_sim::runtime::OutboundBox::default());
        world.insert_resource(rlm);
        world
    }

    #[test]
    fn a_committed_move_is_told_to_every_session_gateway_and_an_unresolved_one_is_not() {
        // The ruler switch, slice 5: the hull's cell moves under System 42 and every gateway holding a
        // session hears the hull's new coord; a move the ledger cannot resolve tells nobody.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner());
        let hull_entity = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 1, 1, 0);
        let hull = RealmId::Ship(hull_entity);
        let old = sys(41).child(vd_core::worldgen::level_of(hull));
        rlm.ledger
            .record_demand(&sys(41), DemandVerb::SpinUp, UniverseTick(1), Fence(1));
        rlm.ledger
            .record_demand(&sys(42), DemandVerb::SpinUp, UniverseTick(1), Fence(1));
        rlm.ledger
            .record_demand(&old, DemandVerb::SpinUp, UniverseTick(5), Fence(1));
        let mut world = lifecycle_world(rlm, 9);
        {
            let dir = &mut world.resource_mut::<crate::orchestrator::DirectoryRes>().0;
            let _ = dir.grant(
                DirectoryKey::Realm(hull),
                vd_wire::seams::directory::AuthorityRef::Shard(NodeId(1_007)),
                Fence(1),
                UniverseTick(1),
            );
            let _ = dir.grant(
                DirectoryKey::Session(vd_core::SessionId(1)),
                vd_wire::seams::directory::AuthorityRef::Gateway(NodeId(5)),
                Fence(1),
                UniverseTick(1),
            );
        }
        world
            .resource_mut::<crate::saga_runtime::SagaRuntimeRes>()
            .pending_reparents
            .extend([
                (hull, sys(42).lowered(), NodeId(1_042)),
                (hull, sys(43).lowered(), NodeId(1_043)),
            ]);
        let _ = run_lifecycle(&mut world);
        let out = &world.resource::<vd_sim::runtime::OutboundBox>().0;
        assert_eq!(
            out.len(),
            1,
            "one statement, to the one gateway holding a session"
        );
        let (to, class, bytes, durability) = &out[0];
        assert_eq!(*to, NodeId(5));
        assert_eq!(*class, MsgClass::Saga);
        assert_eq!(*durability, vd_sim::io::Durability::Retained);
        assert_eq!(
            postcard::from_bytes::<InterShardFlow>(bytes),
            Ok(InterShardFlow::ExteriorMoved(
                vd_wire::intershard::ExteriorMoved {
                    child: sys(42).child(vd_core::worldgen::level_of(hull)),
                    parent_node: NodeId(1_042),
                    at: UniverseTick(9),
                }
            ))
        );
        let rlm = world.resource::<RlmReconcilerRes>();
        assert_eq!(rlm.exterior_moves_told, 1);
        assert_eq!(rlm.reparents_applied, 1);
        assert_eq!(
            rlm.reparents_unresolved, 1,
            "System 43 has no cell: nothing told"
        );
    }

    fn run_lifecycle(world: &mut World) -> u64 {
        let mut sched = vd_sim::schedule::tick_schedule();
        sched.add_systems(reconcile_realm_lifecycle);
        sched.run(world);
        world.resource::<RlmReconcilerRes>().spins_requested
    }

    #[test]
    fn reconcile_system_is_inert_when_interval_zero() {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::default(), spawner()); // interval 0
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut world = lifecycle_world(rlm, 100);
        assert_eq!(run_lifecycle(&mut world), 0, "inert tuning ⇒ no sweep");
        // RLM 5f-4c: the inert path returns BEFORE the publish ⇒ DynamicClockPeers stays empty
        // (byte-identical — the clock broadcast reaches only the static peers).
        assert!(
            world
                .resource::<crate::orchestrator::DynamicClockPeers>()
                .0
                .is_empty(),
            "inert reconciler publishes no dynamic clock peers"
        );
    }

    #[test]
    fn reconcile_system_republishes_the_live_spawned_roster_as_clock_peers() {
        // RLM 5f-4c (the blocker fix): an armed sweep that spins a realm up must publish the spawned node
        // into DynamicClockPeers, so the next clock broadcast reaches it — without ClockSync a spawned shard
        // gates off all authoring and would be mute. Published SET == the spawner's live roster EXACTLY
        // (assignment, not merge ⇒ a reaped node drops next sweep; no unbounded growth at 100K).
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut world = lifecycle_world(rlm, 100);
        assert!(
            world
                .resource::<crate::orchestrator::DynamicClockPeers>()
                .0
                .is_empty(),
            "empty before the first sweep"
        );
        assert_eq!(run_lifecycle(&mut world), 1, "the demanded realm spins up");
        let published = world
            .resource::<crate::orchestrator::DynamicClockPeers>()
            .0
            .clone();
        let live = world.resource::<RlmReconcilerRes>().live_nodes();
        assert_eq!(
            published, live,
            "DynamicClockPeers mirrors the live roster exactly"
        );
        assert!(
            !published.is_empty(),
            "the spawned node is now a clock peer"
        );
    }

    #[test]
    fn reconcile_system_sweeps_on_the_cadence() {
        // interval 1 (cloud) ⇒ every tick: a demanded realm with no head spins up.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut world = lifecycle_world(rlm, 100);
        assert_eq!(run_lifecycle(&mut world), 1);
    }

    #[test]
    fn boot_ticks_observed_max_records_the_launch_to_head_latency_monotonically() {
        use vd_wire::seams::directory::AuthorityRef;
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        let mut dir = DirectoryCore::new(DirectoryTuning::default());
        let dead = |_n: NodeId| false;
        // Demand + reconcile at tick 100 ⇒ sys(7) spins up (a node minted AT 100), no head yet ⇒ boot 0.
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        rlm.reconcile_and_drive(
            &mut dir,
            &dead,
            &|_k| false,
            UniverseTick(100),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.boot_ticks_observed_max(),
            0,
            "no head up yet ⇒ no boot measured"
        );
        // The realm head appears (the shard booted); reconcile at 137 ⇒ launch(100)→head(137) = 37 ticks.
        let _ = dir.grant(
            DirectoryKey::Realm(RealmId::System(7)),
            AuthorityRef::Shard(NodeId(50)),
            Fence(1),
            UniverseTick(137),
        );
        rlm.reconcile_and_drive(
            &mut dir,
            &dead,
            &|_k| false,
            UniverseTick(137),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.boot_ticks_observed_max(),
            37,
            "launch(100)→head(137) = 37 ticks"
        );
        // A LATER, SHORTER boot does NOT lower the monotone max (the `.max()` keep arm).
        rlm.ledger
            .record_demand(&sys(8), DemandVerb::SpinUp, UniverseTick(200), Fence(1));
        rlm.reconcile_and_drive(
            &mut dir,
            &dead,
            &|_k| false,
            UniverseTick(200),
            &BTreeSet::new(),
        );
        let _ = dir.grant(
            DirectoryKey::Realm(RealmId::System(8)),
            AuthorityRef::Shard(NodeId(51)),
            Fence(1),
            UniverseTick(203),
        );
        rlm.reconcile_and_drive(
            &mut dir,
            &dead,
            &|_k| false,
            UniverseTick(203),
            &BTreeSet::new(),
        );
        assert_eq!(
            rlm.boot_ticks_observed_max(),
            37,
            "a 3-tick boot does not lower the 37-tick max (monotone)"
        );
    }

    #[test]
    fn reconcile_system_skips_off_cadence_ticks() {
        let t = RlmTuning {
            reconcile_interval_ticks: 4,
            ..RlmTuning::cloud(20)
        };
        // now = 101 ⇒ 101 % 4 != 0 ⇒ skip.
        let mut off = RlmReconcilerRes::new(t, spawner());
        off.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut w_off = lifecycle_world(off, 101);
        assert_eq!(run_lifecycle(&mut w_off), 0, "off-cadence tick ⇒ skip");
        // now = 104 ⇒ 104 % 4 == 0 ⇒ sweep.
        let mut on = RlmReconcilerRes::new(t, spawner());
        on.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut w_on = lifecycle_world(on, 104);
        assert_eq!(run_lifecycle(&mut w_on), 1, "on-cadence tick ⇒ sweep");
    }

    #[test]
    fn reconcile_system_consults_liveness_for_a_running_realm() {
        // A realm WITH a live head ⇒ the sweep evaluates `running_live(Some, dead)`, invoking the liveness
        // closure that bridges to `SagaRuntimeRes::is_node_latched_dead`.
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::KeepAlive, UniverseTick(100), Fence(1));
        let mut world = lifecycle_world(rlm, 100);
        world
            .resource_mut::<crate::orchestrator::DirectoryRes>()
            .0
            .grant(
                DirectoryKey::Realm(RealmId::System(7)),
                AuthorityRef::Shard(NodeId(50)),
                Fence(1),
                UniverseTick(0),
            );
        run_lifecycle(&mut world);
        assert_eq!(
            world.resource::<RlmReconcilerRes>().running_gauge,
            1,
            "the live realm is counted ⇒ the liveness closure was consulted"
        );
    }

    // ── ★ G-WANT-CELL (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 4) ──────────────────────────────────

    /// A lineage of `levels`, root to leaf.
    fn path_on(levels: &[(RealmKindTag, u64)]) -> RealmPath {
        RealmPath::from_levels(
            levels
                .iter()
                .map(|(kind, seed)| RealmLevel::new(*kind, *seed))
                .collect(),
        )
    }

    /// The coord of the lineage `levels`.
    fn coord_on(levels: &[(RealmKindTag, u64)]) -> RealmCoord {
        RealmCoord::from_path(path_on(levels)).expect("a lineage has a leaf")
    }

    /// One case of gate 4: the cells of the ledger (each by an `Empty` report at tick 10), and the waited realm P2 with
    /// its side. Returns the cells after the call (their paths), and the two counters.
    fn want_cell_case(
        cells: &[&[(RealmKindTag, u64)]],
        waited: &BTreeMap<RealmId, Option<RealmId>>,
    ) -> (Vec<RealmPath>, u64, u64) {
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
        for levels in cells {
            rlm.ledger.record_demand(
                &coord_on(levels),
                DemandVerb::Empty,
                UniverseTick(10),
                Fence(1),
            );
        }
        rlm.cells_for_waits(waited);
        (
            rlm.ledger.iter().map(|(path, _)| path.clone()).collect(),
            rlm.want_cells_made,
            rlm.want_cells_unnamed,
        )
    }

    /// ★ G-WANT-CELL (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 4; written before its run): THE CELL OF
    /// A WAITED REALM, on [`RlmReconcilerRes::cells_for_waits`]. The waited realm is the planet P2, and S1 is its side.
    /// Required, exact, each case alone (the cells after the call, `want_cells_made`, `want_cells_unnamed`):
    /// (a) P2 has its own cell [S1, P2] (and [S1]): nothing made;
    /// (b) P2 has no cell, S1 has its own: [S1, P2] made (made 1);
    /// (c) neither has a cell, and the cell [S1, P3] names S1: [S1] and [S1, P2] made (made 2);
    /// (d) no cell names P2 or S1 (the only cell [S9]): nothing made, unnamed 1;
    /// (e) P2's side `None`, and the only cell [S1, P2, A9]: [S1] and [S1, P2] made (made 2);
    /// (f) an empty `waited`, the cell [S1]: nothing made, the counters 0.
    /// PREDICTED on `f34b7f44` with the scaffold (nothing made, nothing counted): (b), (c), (d) and (e) FAIL; (a) and
    /// (f) PASS.
    ///
    /// **Example.** The orchestrator restarted while a player waits for its dead planet. The planet's sibling reports
    /// `Empty`, and its path names the system, so the reconciler makes the system's cell and the planet's cell.
    #[test]
    fn g_want_cell_a_waited_realm_with_no_cell_takes_its_lineage_from_the_ledger() {
        use RealmKindTag::{Area, Planet, System};
        let s1: &[(RealmKindTag, u64)] = &[(System, 1)];
        let p2: &[(RealmKindTag, u64)] = &[(System, 1), (Planet, 2)];
        let p3: &[(RealmKindTag, u64)] = &[(System, 1), (Planet, 3)];
        let a9: &[(RealmKindTag, u64)] = &[(System, 1), (Planet, 2), (Area, 9)];
        let s9: &[(RealmKindTag, u64)] = &[(System, 9)];
        let wait = |side: Option<RealmId>| BTreeMap::from([(RealmId::Planet(2), side)]);
        let on_s1 = wait(Some(RealmId::System(1)));
        let got = vec![
            ("a", want_cell_case(&[s1, p2], &on_s1)),
            ("b", want_cell_case(&[s1], &on_s1)),
            ("c", want_cell_case(&[p3], &on_s1)),
            ("d", want_cell_case(&[s9], &on_s1)),
            ("e", want_cell_case(&[a9], &wait(None))),
            ("f", want_cell_case(&[s1], &BTreeMap::new())),
        ];
        let required = vec![
            ("a", (vec![path_on(s1), path_on(p2)], 0, 0)),
            ("b", (vec![path_on(s1), path_on(p2)], 1, 0)),
            ("c", (vec![path_on(s1), path_on(p2), path_on(p3)], 2, 0)),
            ("d", (vec![path_on(s9)], 0, 1)),
            ("e", (vec![path_on(s1), path_on(p2), path_on(a9)], 2, 0)),
            ("f", (vec![path_on(s1)], 0, 0)),
        ];
        for ((name, g), (_, r)) in got.iter().zip(&required) {
            println!("  reading [G-WANT-CELL] ({name}): {g:?}; required {r:?}");
        }
        assert_eq!(
            got, required,
            "[G-WANT-CELL] each case: (the cells after the call, made, unnamed)"
        );
    }

    /// ★ G-WANT-CELL-COST (F8-12; ruling PH81; the step 1 plan's §3.111 item 5): a timing reading, with no claim of its
    /// own past the counts. A ledger of `cells` cells, each a planet under its own system ([S_i, P_i]: no system has a
    /// cell of its own), and `waits` waited planets, each under one of those systems, with no cell. One call makes the
    /// cells of each waited planet and of its system (the first sweep of a wait); the next call finds them (each later
    /// sweep of a wait); a call with an empty `waited` is the steady state.
    ///
    /// **Example.** 10 000 realms run, and the orchestrator restarted while 100 players wait for their dead planets;
    /// each sweep makes one pass over the 10 000 cells until the planets' new shards take them.
    /// `cargo test --release -p vd-node --lib g_want_cell_cost -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a timing reading: run in a release build on the owner's word"]
    fn g_want_cell_cost_one_pass_over_many_cells() {
        use RealmKindTag::{Planet, System};
        for cells in [1_000u64, 10_000] {
            for waits in [1u64, 100] {
                let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), spawner());
                for i in 0..cells {
                    rlm.ledger.record_demand(
                        &coord_on(&[(System, i), (Planet, i)]),
                        DemandVerb::Empty,
                        UniverseTick(10),
                        Fence(1),
                    );
                }
                let waited: BTreeMap<RealmId, Option<RealmId>> = (0..waits)
                    .map(|i| (RealmId::Planet(1_000_000 + i), Some(RealmId::System(i))))
                    .collect();
                let first_ms = wall_ms(|| rlm.cells_for_waits(&waited));
                let again_ms = wall_ms(|| rlm.cells_for_waits(&waited));
                let steady_ms = wall_ms(|| rlm.cells_for_waits(&BTreeMap::new()));
                println!(
                    "G-WANT-CELL-COST, {cells} cells, {waits} waits: the first sweep {first_ms:.4} ms, a later sweep \
                     {again_ms:.4} ms, the steady state {steady_ms:.6} ms"
                );
                assert_eq!(
                    (rlm.want_cells_made, rlm.want_cells_unnamed),
                    (2 * waits, 0),
                    "(the cells made: each waited planet's and its system's; unnamed)"
                );
            }
        }
    }

    /// The steady state of G-ORCH-PASS-COST and G-REAP-QUIET: a directory of `keys` keys and a ledger of `cells` cells,
    /// on `launcher`. The cells are the realms of `cells / 10` systems and of the planets under them, each demanded one
    /// tick before `now` and each head at one of 500 live shards; the other keys are a hull's in ten (at the shards),
    /// and half each the players' (at the shards) and their sessions' (at the gateway, node 10).
    fn pass_cost_world(
        launcher: Box<dyn RealmSpawner + Send + Sync>,
        keys: u64,
        cells: u64,
        now: UniverseTick,
    ) -> (RlmReconcilerRes, DirectoryCore) {
        use RealmKindTag::{Planet, System};
        let shard = |i: u64| NodeId(2_000 + i % 500);
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), launcher);
        let mut d = dir();
        let systems = cells / 10;
        for i in 0..cells {
            let levels = [(System, i % systems), (Planet, i)];
            let coord = coord_on(&levels[..1 + usize::from(i >= systems)]);
            rlm.ledger.record_demand(
                &coord,
                DemandVerb::KeepAlive,
                UniverseTick(now.0 - 1),
                Fence(1),
            );
            grant_key(&mut d, DirectoryKey::Realm(coord.lowered()), shard(i), 1);
        }
        for i in 0..keys - cells {
            let thing = |kind| vd_core::EntityId::pack(kind, 2, i, 0);
            match i % 20 {
                0 | 1 => grant_key(
                    &mut d,
                    DirectoryKey::Ship(thing(vd_core::entity_kind::EntityKind::Ship)),
                    shard(i),
                    1,
                ),
                n if n % 2 == 0 => {
                    grant_key(
                        &mut d,
                        DirectoryKey::Entity(thing(vd_core::entity_kind::EntityKind::Player)),
                        shard(i),
                        1,
                    );
                }
                _ => {
                    let _ = d.grant(
                        DirectoryKey::Session(vd_core::SessionId(u128::from(i))),
                        AuthorityRef::Gateway(NodeId(10)),
                        Fence(1),
                        UniverseTick(0),
                    );
                }
            }
        }
        (rlm, d)
    }

    /// The least and the most of `calls` warm calls of `run`, in ms (one call before them warms the caches).
    fn warm_ms(calls: u32, mut run: impl FnMut()) -> (f64, f64) {
        run();
        (0..calls).fold((f64::MAX, 0.0), |(least, most), _| {
            let ms = wall_ms(&mut run);
            (least.min(ms), most.max(ms))
        })
    }

    /// ★ G-ORCH-PASS-COST (F8-9; ruling PH82; the step 1 plan's §3.112 item 2): a timing reading, with no claim of its
    /// own past the counts. Each pass that the orchestrator makes at each tick over all its keys or all its cells, in
    /// the steady state of [`pass_cost_world`] (no action): (A) the launcher's reaper, (B) the shard roster's read of
    /// the realm holders (each tick) and (B') of the session gateways (at a change), (C) the admin snapshot that the
    /// orchestrator's program builds after each tick, (E) the reconcile kernel and (E') its gauges, and (S) the whole
    /// sweep of the realm manager. Its predictions are written before its run (the step 1 plan's §3.112 item 2).
    ///
    /// **Example.** 50 000 players online hold about 100 000 keys, and 10 000 realms run; each tick of the orchestrator
    /// makes each of these passes, and none of them finds a change.
    /// `cargo test --release -p vd-node --lib g_orch_pass_cost -- --ignored --nocapture --test-threads=1`
    #[test]
    #[ignore = "a timing reading: run in a release build on the owner's word"]
    fn g_orch_pass_cost_each_pass_of_a_tick_at_scale() {
        let now = UniverseTick(10_000);
        for (keys, cells) in [(10_000u64, 1_000u64), (100_000, 1_000), (100_000, 10_000)] {
            let (mut rlm, mut d) = pass_cost_world(spawner(), keys, cells, now);
            let arriving = BTreeSet::new();
            let sweep = warm_ms(5, || {
                rlm.reconcile_and_drive(&mut d, &|_n| false, &|_k| false, now, &arriving)
            });
            let reaper = warm_ms(5, || {
                let retired = rlm.retired_holding.clone();
                let _ = revoke_holder_keys(&mut d, &retired, &|_k| false);
            });
            let kernel = warm_ms(5, || {
                let spawner = &*rlm.spawner;
                let _ = reconcile(
                    &rlm.ledger,
                    &d,
                    &|n| spawner.retired(n),
                    rlm.launches.live(),
                    &rlm.tuning,
                    now,
                    rlm.rlm_quiesced_until,
                    &arriving,
                );
            });
            let gauges = warm_ms(5, || rlm.update_gauges(&d, &|_n| false, now, &arriving));
            let mut holders = Vec::new();
            let roster = warm_ms(5, || holders = d.realm_holders());
            let mut gateways = Vec::new();
            let gateway_read = warm_ms(5, || gateways = d.session_gateways());
            let mut world = World::new();
            world.insert_resource(vd_sim::runtime::ClockSample {
                universe_tick: now,
                ..Default::default()
            });
            world.insert_resource(crate::orchestrator::DirectoryRes(d));
            let mut rows = (0, 0);
            let snapshot = warm_ms(5, || {
                let snap = crate::orchestrator::admin_snapshot(&mut world, 0);
                rows = (snap.directory.len(), snap.leases.len());
            });
            println!(
                "G-ORCH-PASS-COST, {keys} keys, {cells} cells (ms a call, least to most of 5 warm calls): \
                 (A) the reaper {:.4} to {:.4}; (B) realm_holders {:.4} to {:.4}; (B') session_gateways {:.4} to \
                 {:.4}; (C) the admin snapshot {:.4} to {:.4}; (E) the kernel {:.4} to {:.4}; (E') the gauges {:.4} \
                 to {:.4}; (S) the whole sweep {:.4} to {:.4}",
                reaper.0,
                reaper.1,
                roster.0,
                roster.1,
                gateway_read.0,
                gateway_read.1,
                snapshot.0,
                snapshot.1,
                kernel.0,
                kernel.1,
                gauges.0,
                gauges.1,
                sweep.0,
                sweep.1,
            );
            assert_eq!(
                (
                    rlm.spins_requested,
                    rlm.teardowns_reaped,
                    rlm.retired_heads_reaped,
                    rlm.running_gauge,
                    rlm.desired_gauge,
                ),
                (0, 0, 0, cells, cells),
                "(the steady state: no spin-up, no kill, no revoke; each cell running and desired)"
            );
            assert_eq!(
                rows,
                (keys as usize, keys as usize),
                "(the snapshot's directory and leases rows)"
            );
            assert_eq!(holders.len(), 500, "(the shards that hold a realm head)");
            assert_eq!(
                gateways,
                vec![NodeId(10)],
                "(the one gateway that holds the sessions)"
            );
        }
    }

    // ── ★ THE LAUNCHER'S REAPER READS THE RETIRED NODES ALONE, AND A SWEEP ASKS FOR THE LIVE SET ONCE (F8-9; ruling
    // PH82; the step 1 plan's §3.112 item 4, gates 7 to 9 and 11) ────────────────────────────────────────────────────

    /// One sweep at `now` with no latch set and no arrival, where a live hand-over owns each key of `owned`.
    fn sweep_with_owned(
        rlm: &mut RlmReconcilerRes,
        d: &mut DirectoryCore,
        owned: &BTreeSet<DirectoryKey>,
        now: u64,
    ) {
        rlm.reconcile_and_drive(
            d,
            &|_n| false,
            &|key| owned.contains(&key),
            UniverseTick(now),
            &BTreeSet::new(),
        );
    }

    /// The keys whose record names `node`, by one pass over the record.
    fn keys_at(d: &DirectoryCore, node: NodeId) -> Vec<DirectoryKey> {
        d.entries()
            .filter(|(_, record)| record.authority.node() == node)
            .map(|(key, _)| *key)
            .collect()
    }

    const SYSTEM_7: DirectoryKey = DirectoryKey::Realm(RealmId::System(7));

    /// The world of G-REAP-RETIRED: a launcher that minted one node (1000), a directory where that node holds System 7
    /// (fence 3) and the hulls 1 and 2 (fences 5 and 6), and a reconciler of the cloud's tuning on that launcher.
    fn one_minted_node() -> (MemSpawner, NodeId, RlmReconcilerRes, DirectoryCore) {
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let node = sp.spawn_realm(&sys(7), UniverseTick(1)).expect("minted");
        let rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), Box::new(sp.clone()));
        let mut d = dir();
        for (key, fence) in [(SYSTEM_7, 3), (hull(1), 5), (hull(2), 6)] {
            grant_key(&mut d, key, node, fence);
        }
        (sp, node, rlm, d)
    }

    /// ★ G-REAP-RETIRED (a) THE DEATH (F8-9; the step 1 plan's §3.112 item 4 gate 7): while the node runs, no key goes.
    /// Its process dies; at the next sweep its realm's key and the free hull's key go. The hull of a live hand-over
    /// keeps its key until the hand-over ends, and it goes at the sweep after that.
    ///
    /// **Example.** System 7's computer dies with two hulls in System 7; one of them flies out as the computer dies.
    /// The orchestrator takes System 7 and the parked hull at once, and the flying hull stays with its hand-over.
    #[test]
    fn g_reap_retired_a_a_dead_nodes_keys_go_at_the_next_sweep() {
        let (sp, node, mut rlm, mut d) = one_minted_node();
        let flying = BTreeSet::from([hull(2)]);
        sweep_with_owned(&mut rlm, &mut d, &flying, 100);
        let runs = keys_at(&d, node);
        sp.crash(node);
        sweep_with_owned(&mut rlm, &mut d, &flying, 101);
        let first = keys_at(&d, node);
        sweep_with_owned(&mut rlm, &mut d, &flying, 102);
        let second = keys_at(&d, node);
        sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), 103);
        assert_eq!(
            (
                runs,
                first,
                second,
                keys_at(&d, node),
                rlm.retired_heads_reaped
            ),
            (
                vec![SYSTEM_7, hull(1), hull(2)],
                vec![hull(2)],
                vec![hull(2)],
                vec![],
                3
            ),
            "[G-REAP-RETIRED (a)] the node's keys (while it runs, at the sweep after its death, at the next one, at \
             the sweep after the hand-over ended), and the keys that the launcher's reaper took"
        );
    }

    /// ★ G-REAP-RETIRED (b) THE LATE COMMIT (gate 7): the sweep that found the node's death is over when a hand-over
    /// commits a hull toward that node. The next sweep takes the hull's key.
    #[test]
    fn g_reap_retired_b_a_key_that_a_late_commit_brings_to_a_dead_node_goes_at_the_next_sweep() {
        let (sp, node, mut rlm, mut d) = one_minted_node();
        grant_key(&mut d, hull(3), NodeId(60), 4);
        sp.crash(node);
        sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), 100);
        let after_death = keys_at(&d, node);
        let _ = d.commit_cas(
            hull(3),
            Fence(4),
            AuthorityRef::Shard(node),
            UniverseTick(100),
        );
        let committed = keys_at(&d, node);
        sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), 101);
        assert_eq!(
            (
                after_death,
                committed,
                keys_at(&d, node),
                rlm.retired_heads_reaped
            ),
            (vec![], vec![hull(3)], vec![], 4),
            "[G-REAP-RETIRED (b)] the node's keys (after its death, after the late commit, at the next sweep), and the \
             keys that the launcher's reaper took"
        );
    }

    /// ★ G-REAP-RETIRED (c) THE EARLIER LIFE (gate 7): the orchestrator's program and the node die together. The new
    /// orchestrator restores the directory from its store, with a new reconciler on the same launch record. Its first
    /// sweep takes the node's three keys.
    #[test]
    fn g_reap_retired_c_a_new_orchestrators_first_sweep_takes_the_keys_of_an_earlier_life() {
        let (sp, node, _earlier, d) = one_minted_node();
        sp.crash(node);
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), Box::new(sp.clone()));
        let mut restored = DirectoryCore::restore(
            DirectoryTuning::default(),
            d.entries().map(|(key, record)| (*key, *record)),
            d.water(),
        );
        sweep_with_owned(&mut rlm, &mut restored, &BTreeSet::new(), 100);
        assert_eq!(
            (keys_at(&restored, node), rlm.retired_heads_reaped),
            (vec![], 3),
            "[G-REAP-RETIRED (c)] the node's keys after the first sweep, and the keys that the launcher's reaper took"
        );
    }

    /// ★ G-REAP-RETIRED (d) THE SWEEP'S OWN KILL (gate 7): System 7 is empty and its drain is over, so the sweep stops
    /// its node and revokes its realm's key. The hulls parked in it keep their keys in that sweep; the next sweep takes
    /// them.
    ///
    /// **Example.** The last player leaves a planet with two hulls parked on it, and the orchestrator stops the
    /// planet's computer. One sweep later no key names that computer, so the planet's next computer can take the hulls.
    #[test]
    fn g_reap_retired_d_the_keys_of_a_node_that_the_sweep_stopped_go_at_the_next_sweep() {
        let (_sp, node, mut rlm, mut d) = one_minted_node();
        let now = 500;
        let empty_at = UniverseTick(now - 2);
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::Empty, empty_at, Fence(1));
        let mut drained = LedgerDelta::default();
        let since = UniverseTick(now - rlm.tuning.teardown_drain_ticks);
        drained
            .set_draining
            .insert(sys(7).path().clone(), Some(since));
        rlm.ledger.apply_delta(&drained);
        sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), now);
        let stopped = (keys_at(&d, node), rlm.teardowns_reaped);
        sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), now + 1);
        assert_eq!(
            (stopped, keys_at(&d, node), rlm.retired_heads_reaped),
            ((vec![hull(1), hull(2)], 1), vec![], 2),
            "[G-REAP-RETIRED (d)] the node's keys and the kills at the sweep that stopped it, its keys at the next \
             sweep, and the keys that the launcher's reaper took"
        );
    }

    /// ★ G-REAP-RETIRED (e) THE SWEEP'S OWN FORCE-REAP (gate 7): the latch reads the node dead while its process runs.
    /// The sweep stops it, revokes its realm's key and the free hull's key (F7-8), and leaves the key of the hull that
    /// a live hand-over owns. That key goes at the sweep after the hand-over ended.
    #[test]
    fn g_reap_retired_e_an_owned_key_of_a_force_reaped_node_goes_after_its_hand_over() {
        let (_sp, node, mut rlm, mut d) = one_minted_node();
        rlm.ledger
            .record_demand(&sys(7), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        let mut sweep = |rlm: &mut RlmReconcilerRes, owned: Option<DirectoryKey>, now: u64| {
            rlm.reconcile_and_drive(
                &mut d,
                &|n| n == node,
                &|key| Some(key) == owned,
                UniverseTick(now),
                &BTreeSet::new(),
            );
            keys_at(&d, node)
        };
        let reaped = sweep(&mut rlm, Some(hull(2)), 100);
        let owned = sweep(&mut rlm, Some(hull(2)), 101);
        let ended = sweep(&mut rlm, None, 102);
        assert_eq!(
            (
                reaped,
                owned,
                ended,
                rlm.force_reaps,
                rlm.retired_heads_reaped
            ),
            (vec![hull(2)], vec![hull(2)], vec![], 1, 1),
            "[G-REAP-RETIRED (e)] the node's keys (at the force-reap, at the next sweep, at the sweep after the \
             hand-over ended), the force-reaps, and the keys that the launcher's reaper took"
        );
    }

    /// The next of the tests' own deterministic numbers (splitmix64).
    fn draw(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Whether a drawn number says yes, once in `n` on average.
    fn once_in(state: &mut u64, n: u64) -> bool {
        draw(state).is_multiple_of(n)
    }

    /// ★ G-REAP-EQUAL (F8-9; the step 1 plan's §3.112 item 4 gate 8): random runs of the whole realm manager, 300
    /// sweeps in each of 50. Six systems are demanded or report themselves empty, so the sweeps mint nodes and stop
    /// them; each new node takes its realm's key after a drawn delay; twelve hulls move between nodes that run and
    /// nodes that are gone (a late commit); nodes crash; live hand-overs own hull keys and end; transfers lock keys and
    /// unlock them.
    ///
    /// Before each sweep one pass over the record finds the keys that must go: the realm keys and hull keys of each
    /// node that the launcher retired, less each key that a live hand-over owns or a lock holds. The sweep's reaper
    /// takes exactly that many keys, and none of those keys keeps its record. The last claim shows that the runs are
    /// not empty: each case came more than a hundred times.
    #[test]
    fn g_reap_equal_a_sweep_takes_exactly_the_keys_that_one_pass_over_the_record_finds() {
        let tuning = RlmTuning {
            demand_ttl_ticks: 4,
            empty_grace_ticks: 2,
            teardown_cooldown_ticks: 1,
            teardown_drain_ticks: 1,
            spinup_cooldown_ticks: 1,
            launch_ttl_ticks: 2,
            ..RlmTuning::cloud(20)
        };
        assert_eq!(tuning.validate(), Ok(()), "(a lawful tuning)");
        let (mut crashed, mut late, mut kept, mut locked, mut stopped, mut taken) =
            (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
        for seed in 1..=50u64 {
            let mut state = seed;
            let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
            let mut rlm = RlmReconcilerRes::new(tuning, Box::new(sp.clone()));
            let mut d = dir();
            let mut owned: BTreeSet<DirectoryKey> = BTreeSet::new();
            let mut busy = [true; 6];
            for now in 100..400u64 {
                let at_now = UniverseTick(now);
                for (i, busy) in busy.iter_mut().enumerate() {
                    *busy ^= once_in(&mut state, 12);
                    let verb = if *busy {
                        DemandVerb::KeepAlive
                    } else {
                        DemandVerb::Empty
                    };
                    rlm.ledger
                        .record_demand(&sys(i as u64), verb, at_now, Fence(1));
                }
                let launched: Vec<(RealmId, NodeId)> = rlm
                    .launches
                    .live()
                    .iter()
                    .flat_map(|(path, nodes)| nodes.keys().map(move |node| (path, *node)))
                    .filter_map(|(path, node)| Some((path.realm_id()?, node)))
                    .collect();
                for (realm, node) in launched {
                    if once_in(&mut state, 2) {
                        grant(&mut d, realm, node.0, 1);
                    }
                }
                let live: Vec<NodeId> = sp.live_nodes().into_iter().collect();
                if once_in(&mut state, 8) & !live.is_empty() {
                    let node = live[draw(&mut state) as usize % live.len()];
                    crashed += u64::from(!keys_at(&d, node).is_empty());
                    sp.crash(node);
                }
                let moving = hull(draw(&mut state) % 12);
                let toward = if once_in(&mut state, 2) & !live.is_empty() {
                    live[draw(&mut state) as usize % live.len()]
                } else {
                    let minted = live.last().map_or(1, |node| node.0 - 999);
                    NodeId(1000 + draw(&mut state) % minted)
                };
                match d.head(moving) {
                    None => grant_key(&mut d, moving, toward, 1),
                    Some(record) => {
                        let _ =
                            d.commit_cas(moving, record.fence, AuthorityRef::Shard(toward), at_now);
                    }
                }
                late += u64::from(sp.retired(toward));
                let flying = hull(draw(&mut state) % 12);
                let ends = owned.remove(&flying);
                if !ends & once_in(&mut state, 2) {
                    let _ = owned.insert(flying);
                }
                let in_transfer = hull(draw(&mut state) % 12);
                let transfer = vd_core::TransferId(1);
                let _ = d.abort_clear(hull(draw(&mut state) % 12), transfer);
                if once_in(&mut state, 3) {
                    let _ = d.lock_transfer(in_transfer, transfer);
                }

                // One pass over the record: what must go at this sweep.
                let dead: Vec<(DirectoryKey, bool)> = d
                    .entries()
                    .filter(|(_, record)| sp.retired(record.authority.node()))
                    .map(|(key, record)| (*key, record.in_transfer.is_some()))
                    .collect();
                kept += dead.iter().filter(|(key, _)| owned.contains(key)).count() as u64;
                locked += dead.iter().filter(|(_, lock)| *lock).count() as u64;
                let must_go: Vec<DirectoryKey> = dead
                    .into_iter()
                    .filter(|(key, lock)| !owned.contains(key) & !lock)
                    .map(|(key, _)| key)
                    .collect();
                let before = (rlm.retired_heads_reaped, sp.live_nodes());
                sweep_with_owned(&mut rlm, &mut d, &owned, now);
                let left: Vec<DirectoryKey> = must_go
                    .iter()
                    .copied()
                    .filter(|key| d.head(*key).is_some())
                    .collect();
                assert_eq!(
                    (rlm.retired_heads_reaped - before.0, left),
                    (must_go.len() as u64, vec![]),
                    "[G-REAP-EQUAL] (seed {seed}, tick {now}: the keys that the reaper took, and those of the pass's \
                     keys that stayed; the pass found {must_go:?})"
                );
                taken += must_go.len() as u64;
                stopped += before
                    .1
                    .difference(&sp.live_nodes())
                    .filter(|node| !keys_at(&d, **node).is_empty())
                    .count() as u64;
            }
        }
        let least = [crashed, late, kept, locked, stopped, taken]
            .into_iter()
            .min();
        assert!(
            least > Some(100),
            "each case came: {crashed} crashes of a node with a key, {late} moves to a node that is gone, {kept} keys \
             of a live hand-over at such a node, {locked} locked keys at such a node, {stopped} nodes that a sweep \
             stopped with a hull's key, {taken} keys taken"
        );
    }

    /// ★ G-REAP-QUIET (F8-9; the step 1 plan's §3.112 item 4 gate 9): a directory of 10 000 keys, and one minted node
    /// that holds ten more hulls. While the node runs, the reaper reads no key at a sweep. The node dies: the next
    /// sweep reads and takes its ten keys, and the sweep after that reads none.
    #[test]
    fn g_reap_quiet_the_reaper_reads_the_keys_of_a_dead_node_once_and_no_other_key() {
        let now = UniverseTick(10_000);
        let sp = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let (mut rlm, mut d) = pass_cost_world(Box::new(sp.clone()), 10_000, 100, now);
        let node = sp.spawn_realm(&sys(999), now).expect("minted");
        for n in 0..10 {
            grant_key(&mut d, hull(n), node, 1);
        }
        let mut counts = Vec::new();
        for tick in 0..4 {
            if tick == 2 {
                sp.crash(node);
            }
            sweep_with_owned(&mut rlm, &mut d, &BTreeSet::new(), now.0 + tick);
            counts.push((rlm.reaper_keys_read, rlm.retired_heads_reaped));
        }
        assert_eq!(
            counts,
            [(0, 0), (0, 0), (10, 10), (10, 10)],
            "[G-REAP-QUIET] the keys that the reaper read and took so far, after each of four sweeps; the node dies \
             before the third one"
        );
    }

    /// The in-process launcher, which counts each question for its live set.
    struct CountingLauncher {
        launcher: MemSpawner,
        asked: std::sync::Arc<std::sync::atomic::AtomicU64>,
    }
    impl RealmSpawner for CountingLauncher {
        fn spawn_realm(&self, coord: &RealmCoord, at: UniverseTick) -> Result<NodeId, SpawnError> {
            self.launcher.spawn_realm(coord, at)
        }
        fn kill_realm(&self, node: NodeId) -> Result<(), SpawnError> {
            self.launcher.kill_realm(node)
        }
        fn live_nodes(&self) -> BTreeSet<NodeId> {
            let _ = self
                .asked
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.launcher.live_nodes()
        }
        fn retired(&self, node: NodeId) -> bool {
            self.launcher.retired(node)
        }
    }

    /// ★ G-LIVE-ONCE (F8-9; the step 1 plan's §3.112 item 4 gate 11): each run of the realm manager's system asks the
    /// launcher for its live set once, and the clock's peers are the launcher's live set after the sweep: with the
    /// nodes that the sweep minted, and without those that it stopped by a kill or by a force-reap.
    ///
    /// The run: Systems 7 and 8 are demanded, and the first sweep mints a node for each one. System 7 is empty and its
    /// drain is over, and the second sweep stops its node. System 8's node is latched dead while it runs, and the third
    /// sweep stops it (a force-reap); no realm is asked for in that sweep.
    #[test]
    fn g_live_once_a_sweep_asks_for_the_live_set_once_and_the_clocks_peers_equal_it() {
        let launcher = MemSpawner::new(MemHub::new(), NodeId(1000), 8);
        let asked = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        let counting = CountingLauncher {
            launcher: launcher.clone(),
            asked: std::sync::Arc::clone(&asked),
        };
        let mut rlm = RlmReconcilerRes::new(RlmTuning::cloud(20), Box::new(counting));
        for i in [7, 8] {
            rlm.ledger
                .record_demand(&sys(i), DemandVerb::SpinUp, UniverseTick(100), Fence(1));
        }
        let mut world = lifecycle_world(rlm, 100);
        let run = |world: &mut World, tick: u64| {
            world
                .resource_mut::<vd_sim::runtime::ClockSample>()
                .universe_tick = UniverseTick(tick);
            let _ = run_lifecycle(world);
            let peers = world
                .resource::<crate::orchestrator::DynamicClockPeers>()
                .0
                .clone();
            let questions = asked.swap(0, std::sync::atomic::Ordering::Relaxed);
            (questions, peers == launcher.live_nodes(), peers)
        };
        let minted = run(&mut world, 100);
        for (i, node) in [(7, 1000), (8, 1001)] {
            grant(
                &mut world.resource_mut::<crate::orchestrator::DirectoryRes>().0,
                RealmId::System(i),
                node,
                1,
            );
        }
        {
            let mut rlm = world.resource_mut::<RlmReconcilerRes>();
            let since = UniverseTick(500 - rlm.tuning.teardown_drain_ticks);
            rlm.ledger
                .record_demand(&sys(7), DemandVerb::Empty, UniverseTick(498), Fence(1));
            let mut drained = LedgerDelta::default();
            drained
                .set_draining
                .insert(sys(7).path().clone(), Some(since));
            rlm.ledger.apply_delta(&drained);
        }
        let killed = run(&mut world, 500);
        world
            .resource_mut::<crate::saga_runtime::SagaRuntimeRes>()
            .liveness
            .record_unreachable(NodeId(1001), UniverseTick(501));
        let force_reaped = run(&mut world, 501);
        let node = |n| BTreeSet::from([NodeId(n)]);
        assert_eq!(
            [minted, killed, force_reaped],
            [
                (1, true, BTreeSet::from([NodeId(1000), NodeId(1001)])),
                (1, true, node(1001)),
                (1, true, BTreeSet::new()),
            ],
            "[G-LIVE-ONCE] (the questions for the live set, whether the peers equal the launcher's set, the peers) \
             after the sweep that minted two nodes, the one that stopped System 7's, and the one that force-reaped \
             System 8's"
        );
    }
}
