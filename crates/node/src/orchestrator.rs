//! Orchestrator-kind systems: the DurableUniverseClock driver, the analytic-clock
//! broadcast, and the Directory service over the frozen seam
//! (`docs/design/transfer_protocol.md` §4, `identity_persistence.md` §clock).
//!
//! The orchestrator is the SINGLE WRITER of the directory and the owner of
//! universe time. In P1 the write-ahead ceiling is confirmed by the in-memory
//! stand-in (exactly what a memory store does); the P3 redb wrapper persists
//! `ReserveCeiling` actions before confirming — the clock discipline is identical.

use bevy_ecs::prelude::{IntoScheduleConfigs, Res, ResMut, Resource, Schedule, World};
use vd_core::{EpochId, NodeId, UniverseTick};
use vd_sim::directory::{DirectoryCore, DirectoryTuning};
use vd_sim::io::mem::{MemHub, MemSpawner, MemStore};
use vd_sim::io::{Inbound, MsgClass, RealmSpawner, Store};
use vd_sim::rlm::{ClockBounds, RlmTuning};
use vd_sim::runtime::{ClockSample, InboundBox, OutboundBox};
use vd_wire::intershard::{InterShardFlow, PeerLocated};
use vd_wire::seams::directory::{DirectoryOp, DirectoryReply};

use crate::peer_book::PeerBook;
use crate::rlm_runtime::{
    RlmReconcilerRes, reconcile_realm_lifecycle, record_realm_demands, send_launcher_orders,
};
use crate::universe_clock::{CeilingClock, ClockAction};

/// Orchestrator configuration (composer-provided; ONE struct, no inline literals).
#[derive(Clone, Debug)]
pub struct OrchestratorConfig {
    pub epoch: EpochId,
    /// ★ How far ahead the universe's time is reserved on the disk, and when that is renewed (F8-16b).
    pub clock: ClockBounds,
    /// Nodes that receive the per-tick `ClockSync` broadcast (gateways + shards).
    pub clock_peers: Vec<NodeId>,
    pub directory: DirectoryTuning,
    /// The saga deadline budget (Slice 2a) — the timeout producer's two thresholds. The bin reads
    /// it from env; in-process rigs use `SagaTuning::default()`.
    pub saga: vd_sim::saga::SagaTuning,
    /// The D-3 dead-vs-slow confirmation tuning. The bin reads it from env with a PROD-SAFE default
    /// (`n_consecutive_unreachable >= 3` — the CSCALE-1 margin so a single recoverable blip never
    /// confirms a healthy peer dead); in-process rigs use `LivenessTuning::default()` (kill-equivalent
    /// `n == 1`, so the existing crash cells keep their behavior).
    pub liveness: vd_sim::saga::LivenessTuning,
    /// D-37 forward re-home target roster: `NodeId → ShardProfile` for the shards a re-home may land on.
    /// The cluster builder maps each stub shard to the empty profile; the prod bin leaves it EMPTY for
    /// now (ledgered — prod re-home parks until the per-shard-profile roster config lands; P3 is
    /// harness-driven). An empty roster ⇒ `select_rehome_target` returns `None` ⇒ the saga stays parked.
    pub roster: std::collections::BTreeMap<NodeId, vd_sim::capability::ShardProfile>,
    /// RLM Step 3 — the realm-lifecycle reconciler's timing budget. DEFAULT is INERT
    /// (`reconcile_interval_ticks == 0` ⇒ the reconcile sweep never runs ⇒ byte-identical to a build
    /// without RLM); the live-AoI orchestrator boot sets `RlmTuning::cloud(tick_hz)`.
    pub rlm: RlmTuning,
}

/// The directory, resource-wrapped (single writer: this node's schedule).
#[derive(Resource)]
pub struct DirectoryRes(pub DirectoryCore);

/// The authoritative universe clock, resource-wrapped.
#[derive(Resource)]
pub struct UniverseClockRes(pub CeilingClock);

#[derive(Resource, Clone, Debug)]
struct ClockPeers(Vec<NodeId>);

/// RLM 5f-4c: the runtime set of DEMAND-SPAWNED shard nodes that ALSO receive the per-tick `ClockSync`
/// broadcast. Republished from the spawner's live roster each reconcile sweep
/// ([`reconcile_realm_lifecycle`](crate::rlm_runtime::reconcile_realm_lifecycle)). A spawned shard gates ALL
/// its authoring on `has_synced`, so without this it would never sync ⇒ never demand its own children,
/// never detect an occupant leaving, never report ready. EMPTY in the inert default (the reconciler never
/// sweeps) ⇒ the broadcast is byte-identical to the static-only one. Disjoint from [`ClockPeers`] by
/// construction (spawned nodes get fresh F2 ids, never a static-roster id).
#[derive(Resource, Clone, Debug, Default)]
pub struct DynamicClockPeers(pub(crate) std::collections::BTreeSet<NodeId>);

/// ★ THE ADDRESSES THAT THIS NODE'S OWN TRANSPORT HOLDS (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (b)),
/// read only: the computers that the operator started and that the launcher did not. The orchestrator's program
/// installs it from its mesh, so an address that the boot's resolver finds again is always the newest one. A rig has no
/// addresses, so it installs nothing.
///
/// **Example.** The launcher starts the planet's shard. The gateway has a word for it and no address, and the planet
/// has a word for the gateway. Both ask the orchestrator: the planet's address is in the launch records, the gateway's
/// is here.
#[derive(Resource)]
pub struct BookedAddresses(pub BookedAddress);

/// Where a node listens, as an IPv6 address (an IPv4 one is mapped) and a port. `None`: this program has no address of
/// it.
pub type BookedAddress = Box<dyn Fn(NodeId) -> Option<([u8; 16], u16)> + Send + Sync>;

/// Orchestrator-side honesty counters — tolerated anomalies that must never be silent.
#[derive(Resource, Debug, Default, PartialEq, Eq)]
pub struct OrchestratorStats {
    /// Saga-class frames that failed to decode at the directory ingress (a malformed
    /// or garbage envelope). Dropped, never mis-applied, but counted so a decode
    /// regression is observable rather than log-only (ROB-E2E-1; mirrors the gateway
    /// and stub `undecodable`). 0 in any healthy run.
    pub undecodable: u64,
    /// `PeerLocate` asks answered: from the launch ledger, or (F8-15a) from the addresses of this node's own transport.
    pub peer_locates_answered: u64,
    /// `PeerLocate` asks about a computer that neither of the two names, or whose stop is ordered and which still
    /// closes (★ F8-15b): unanswered, counted.
    pub peer_locates_unknown: u64,
    /// ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (b)): `PeerLocate` asks answered with "it ended".
    pub peer_ends_told: u64,
    /// ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 3 (b)): the refused renewals answered with the key's head
    /// (D-3's net).
    pub renewals_answered: u64,
    /// ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (i)): how many times this orchestrator began to hear
    /// nobody ([`judge_own_link`]). One at the start of a cluster is healthy: no other computer runs yet.
    pub heard_nobody: u64,
}

/// Install the orchestrator systems. Genesis-reserves the clock ceiling and
/// confirms it in memory (the durable wrapper arrives with redb at P3).
///
/// # Panics
/// On a reserve that holds no time — an operator configuration error, failed loud at boot.
pub fn register_orchestrator(world: &mut World, schedule: &mut Schedule, cfg: &OrchestratorConfig) {
    // D-6: every orchestrator has a durable Store. The default uses a FRESH MemStore (genesis) — the
    // ~5 unrelated unit-test/bin call sites need no churn, and `drive_sagas`'s `StoreRes` is always
    // present. A caller that needs a RECOVERABLE (kill-9-survivable) orchestrator passes a retained
    // handle via [`register_orchestrator_with_store`]; redb is the io-prod backend (DEFERRED).
    //
    // RLM Step 3/4a — the default realm spawner is a fresh in-process `MemSpawner` (ids minted from a
    // high base so they never collide with hand-picked test node ids). INERT unless `cfg.rlm` is active;
    // a live-AoI / harness / bootstrap boot passes its OWN spawner (Step 5 supplies the real k8s launcher).
    register_orchestrator_with_store(
        world,
        schedule,
        cfg,
        Box::new(MemStore::new()),
        Box::new(MemSpawner::new(MemHub::new(), NodeId(1_000_000), 8)),
        // Genesis in-process boot: no recovered launches (byte-identical).
        crate::rlm_runtime::LaunchSeed::new(),
    );
}

/// As [`register_orchestrator`], but against a caller-provided durable [`Store`] (D-6). A NON-EMPTY
/// store (a prior orchestrator's committed WAL) is RE-HYDRATED — the clock resumes forward, the
/// directory + sagas + go-tokens restore, and the existing Slice-2a Timeout producer re-drives each
/// in-flight saga to terminal; an EMPTY store is a fresh genesis. The harness retains the concrete
/// handle to re-attach it to a rebuilt orchestrator (the kill-9 crash cells).
pub fn register_orchestrator_with_store(
    world: &mut World,
    schedule: &mut Schedule,
    cfg: &OrchestratorConfig,
    store: Box<dyn Store + Send + Sync>,
    spawner: Box<dyn RealmSpawner + Send + Sync>,
    // RLM Step 5e: the crash-recovery launch seed (`SpawnCore::launch_ledger_seed()` projected on the
    // concrete spawner BEFORE boxing) — the shards a rebuilt orchestrator recovered, so the first reconcile
    // sweep does not re-spawn a survivor. EMPTY at genesis / for the in-process `MemSpawner` (byte-identical).
    launch_seed: crate::rlm_runtime::LaunchSeed,
) {
    // RLM Step 4a — `rlm_quiesced_until` carries the crash-recovery FREEZE watermark out of the boot
    // discriminant (RECOVER arms it from the recovered ceiling; GENESIS leaves it `0` = unarmed). It must
    // be captured HERE because the recover-vs-genesis distinction is erased once the match collapses.
    let (clock, directory, mut runtime, rlm_quiesced_until) = match crate::saga_runtime::rehydrate(
        store.as_ref(),
        cfg.clock,
        cfg.saga,
        cfg.liveness,
        cfg.directory,
        cfg.rlm,
    ) {
        // RECOVER: the rebuilt orchestrator resumes its durable state (no in-flight transfer vanishes). The
        // realm reconciler's RAM demand ledger is EMPTY, so the freeze holds teardown until demands re-accrue.
        Some(r) => (r.clock, r.directory, r.runtime, r.rlm_quiesced_until),
        // GENESIS: a fresh orchestrator reserves the clock ceiling + starts with an empty directory/saga set.
        // Nothing to freeze — no realm was ever running, so teardown is unarmed (`rlm_quiesced_until = 0`).
        None => {
            let (mut clock, ClockAction::ReserveCeiling(ceiling)) =
                CeilingClock::genesis(cfg.epoch, cfg.clock).expect("a reserve that holds time");
            clock
                .confirm_ceiling(ceiling)
                .expect("genesis ceiling confirms exactly once");
            (
                clock,
                DirectoryCore::new(cfg.directory),
                crate::saga_runtime::SagaRuntimeRes::with_tunings(cfg.saga, cfg.liveness),
                UniverseTick(0),
            )
        }
    };
    // D-37: seed the re-home target roster (RAM-only operational config — re-seeded on recover too, like
    // clock_peers; the dead-vs-slow tracker rebuilds empty but its config survives). Single-point wiring.
    runtime.set_roster(cfg.roster.clone());
    // ★ F8-14b: what the realm manager's new life starts from, read before the clock and the store become resources.
    let (now, stops) = (
        clock.now(),
        crate::saga_runtime::written_stops(store.as_ref()),
    );
    world.insert_resource(UniverseClockRes(clock));
    world.insert_resource(DirectoryRes(directory));
    world.insert_resource(ClockPeers(cfg.clock_peers.clone()));
    world.insert_resource(DynamicClockPeers::default());
    // The roster publisher's memory of what it last sent. Inserted HERE, beside every other resource the
    // schedule reads, because a system whose parameter is missing does not degrade — bevy fails the whole
    // tick, so the orchestrator dies on its first one and every login hangs at `AwaitingWelcome` with
    // nothing in any counter to explain why. That is precisely what happened when this line was absent.
    world.insert_resource(PublishedShardRoster::default());
    world.insert_resource(OrchestratorStats::default());
    world.insert_resource(PeerBook::default());
    world.insert_resource(runtime);
    world.insert_resource(crate::saga_runtime::StoreRes(store));
    // RLM Step 3 — the realm-lifecycle reconciler. INERT by default (`cfg.rlm` zero ⇒ the sweep never
    // runs ⇒ byte-identical). The caller INJECTS the spawner (register_orchestrator supplies an in-process
    // MemSpawner; a live-AoI / harness / bootstrap boot supplies one tied to its own hub; Step 5 supplies
    // the real k8s launcher) — so this is the ONE construction site and no downstream rig has to re-insert
    // and clobber the boot-armed quiesce (RLM Step 4a — the E2E harness overwrite is gone).
    // The arrival shield's leak bound is the ONE value that needs BOTH budgets — how long a hand-off can
    // take (the saga deadlines) and how fast a realm can be reclaimed (the lifecycle windows). This is
    // the only place they are both in scope, so it is derived here rather than guessed in either.
    // An INERT reconciler leaves it at zero: a disarmed shield on a reconciler that never sweeps.
    let rlm_tuning = vd_sim::rlm::RlmTuning {
        arrival_shield_ticks: if cfg.rlm.reconcile_interval_ticks == 0 {
            0
        } else {
            vd_sim::rlm::derive_arrival_shield_ticks(&cfg.rlm, &cfg.saga)
        },
        ..cfg.rlm
    };
    let mut reconciler = RlmReconcilerRes::with_launch_seed(rlm_tuning, spawner, launch_seed);
    // RLM Step 4a — arm the crash-recovery freeze on RECOVER (a no-op `arm_quiesce(0)` on GENESIS). Teardown
    // is blocked until `now >= rlm_quiesced_until`, so a rebuilt orchestrator with an empty demand ledger
    // never reaps a still-occupied realm before its parent's `KeepAlive` (or a login demand) re-accrues.
    reconciler.arm_quiesce(rlm_quiesced_until);
    // ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (d)): the launches of an earlier life wait from now on, and
    // each stop that it decided is ordered again before the first tick.
    reconciler.resume(&world.resource::<DirectoryRes>().0, now, &stops);
    world.insert_resource(reconciler);
    // RLM Step 3e chain. `record_realm_demands` folds this tick's re-asserted demands BEFORE `serve_directory` (so they
    // are fresh). `drive_sagas_core` runs the saga FSMs + the reaper + rehome-arm (mutating the directory).
    // `reconcile_realm_lifecycle` then reads the post-CAS heads + liveness and stages its grant/revoke into the SAME
    // `dir.dirty` set. `commit_barrier` is the ONE fsync at the chain tail — it drains every mutation this tick and
    // runs BEFORE the node's flush phase sends `outbox` (persist-before-effect; the D-6 + COMP-2 guarantees are
    // preserved — the barrier was only MOVED out of `drive_sagas`, not reordered). ★ F8-14b: `send_launcher_orders`
    // stands between the sweep and the barrier, so the row of a stop is in the commit of the revoke that goes with it.
    // ★ F8-15a: `judge_own_link` stands behind the inbox of the tick, which `drive_sagas_core` reads, and before the
    // sweep that acts on a death.
    schedule.add_systems(
        (
            advance_and_broadcast_clock,
            record_realm_demands,
            serve_directory,
            serve_peer_locates,
            crate::saga_runtime::drive_sagas_core,
            judge_own_link,
            reconcile_realm_lifecycle,
            send_launcher_orders,
            publish_shard_roster,
            crate::saga_runtime::commit_barrier,
        )
            .chain(),
    );
}

/// ★ AN ORCHESTRATOR THAT HEARS NOBODY JUDGES NOBODY (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (i)). Where
/// each computer that this node's clock names is silent at one time, the fault is this node's own cable, and the
/// silence says nothing about any of them ([`LivenessTracker::judge_own_link`](crate::saga_runtime::LivenessTracker)).
/// While that state holds, no death by silence counts, no lease is reaped and no realm is taken down. When a first word
/// comes, each computer gets D-3's horizon again to say its own first word, and the takedowns wait at least as long as
/// they do after a restart of this node, because the demands of a parent come back as late as its link does. A process
/// that the launcher saw end is dead all the time: that word needs no cable.
///
/// Its cost in a cluster that works is one comparison a tick; while the state holds, one lookup for each named
/// computer.
///
/// **Example.** Somebody pulls the cable of the orchestrator's computer and plugs it in again after 20 seconds. The
/// players on the planets walked all the time and still do. Before, the orchestrator took each planet from its computer
/// and stopped each computer that it had started.
fn judge_own_link(
    clock: Res<ClockSample>,
    dir: Res<DirectoryRes>,
    fixed: Res<ClockPeers>,
    launched: Res<DynamicClockPeers>,
    mut runtime: ResMut<crate::saga_runtime::SagaRuntimeRes>,
    mut rlm: ResMut<RlmReconcilerRes>,
    mut stats: ResMut<OrchestratorStats>,
) {
    let now = clock.universe_tick;
    let Some(hears_nobody) = runtime.liveness.judge_own_link(&fixed.0, &launched.0, now) else {
        return;
    };
    let lease = dir.0.tuning();
    let horizon = lease.reassign_horizon_ticks();
    let wait = |grace: u64| {
        let until = now.0.saturating_add(grace.max(horizon));
        UniverseTick(if hears_nobody { u64::MAX } else { until })
    };
    runtime.liveness_quiesced_until = wait(lease.recovery_grace_ticks);
    let grace = rlm.tuning().recovery_grace_ticks;
    rlm.arm_quiesce(wait(grace));
    stats.heard_nobody += u64::from(hears_nobody);
    if hears_nobody {
        tracing::warn!(
            named = fixed.0.len() + launched.0.len(),
            "THIS ORCHESTRATOR HEARS NOBODY: each computer that its clock names is silent, so it judges none of them \
             until one answers (healthy at the start of a cluster)"
        );
    } else {
        tracing::warn!(
            "this orchestrator hears a computer again: each of them has D-3's horizon to answer"
        );
    }
}

/// The last roster this orchestrator published, so an unchanged one is not re-sent every tick.
///
/// Holding the sent VALUE rather than a dirty flag is deliberate: the roster is derived from the
/// ownership record by a pure read, so "has it changed" is answerable by comparing the answer, and no
/// mutator anywhere has to remember to raise a flag. A flag is a second thing to keep in step, and
/// keeping two things in step is the defect this whole change exists to remove.
///
/// ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): the roster is read only at a tick where the directory's
/// count of roster changes grew ([`DirectoryCore::roster_changes`]). The index by holder keeps that count at the one
/// place where a key changes its holder, so no mutator raises a flag of its own; the sent value is still compared.
#[derive(Resource, Default)]
struct PublishedShardRoster {
    /// The directory's count of roster changes at the last read.
    changes: u64,
    /// The roster that was sent last.
    nodes: Vec<NodeId>,
    /// MONOTONE count of the reads of the roster (G-ROSTER-QUIET): one at each tick where the count grew.
    reads: u64,
}

/// Tell every gateway which nodes the ownership record shows holding a realm — the fact a router needs
/// to decide whose frames it may read at all.
///
/// WHY THE ORCHESTRATOR SAYS IT. A node cannot put itself on this list: it gets here by holding a realm
/// in the record, and that record changes only through the fence commit, which this process performs.
/// Node class is authority, and authority is derived from the record — it was the one authority fact in
/// the system that a router was inferring from somewhere else, and the cost was measured: 14,884 frames
/// from a running planet shard discarded on one cluster, including every position of the player who had
/// just re-homed into it.
///
/// SENT ON CHANGE, AS A WHOLE LEVEL. An unchanged roster sends nothing, so a settled cluster pays
/// nothing per tick; a changed one sends the complete set, so a gateway that missed a message is
/// corrected by the next change rather than left permanently deaf to a live shard. The set is sorted and
/// deduplicated at its source, so "changed" is a byte comparison and not a judgement.
///
/// ADDRESSED FROM THE SAME RECORD. The gateways are the nodes the record shows holding SESSIONS — so
/// this needs no roster of gateways in config to drift out of date, and a gateway that holds no session
/// is told nothing because it is routing nobody.
fn publish_shard_roster(
    clock: Res<ClockSample>,
    dir: Res<DirectoryRes>,
    mut published: ResMut<PublishedShardRoster>,
    mut outbox: ResMut<OutboundBox>,
) {
    let changes = dir.0.roster_changes();
    if changes == published.changes {
        return; // ★ F8-9: no node took its first realm or gave up its last one, so nothing to read
    }
    published.changes = changes;
    published.reads += 1;
    let nodes = dir.0.realm_holders();
    if nodes == published.nodes {
        return; // nothing moved: a settled cluster costs nothing
    }
    published.nodes.clone_from(&nodes);
    let flow = InterShardFlow::ShardRoster(vd_wire::intershard::ShardRoster {
        nodes,
        at: clock.universe_tick,
    });
    outbox.push_flow_to(
        &mut dir.0.session_gateways().into_iter(),
        MsgClass::Saga,
        &flow,
        vd_sim::io::Durability::Ephemeral,
    );
}

/// Advance the authoritative clock by the periods that passed (★ F8-16b, rule 1) and broadcast `ClockSync` to every
/// peer (Membership class — re-derivable, loss-tolerated), ★ but for each one for which four words of the clock wait already
/// ([`OutboundBox::push_clock`]; F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a)).
fn advance_and_broadcast_clock(
    mut clock: ResMut<UniverseClockRes>,
    mut sample: ResMut<ClockSample>,
    peers: Res<ClockPeers>,
    dynamic: Res<DynamicClockPeers>,
    mut outbox: ResMut<OutboundBox>,
) {
    let before = clock.0.now();
    let (now, action) = clock
        .0
        .advance_by(sample.passed)
        .expect("the in-memory wrapper always confirms the ceiling ahead of use");
    if let Some(ClockAction::ReserveCeiling(ceiling)) = action {
        clock
            .0
            .confirm_ceiling(ceiling)
            .expect("in-memory reservation confirms immediately");
    }
    sample.universe_tick = now;
    sample.elapsed = now.0 - before.0;
    sample.epoch = clock.0.epoch();

    // The clock broadcast is a small Membership-class flow (re-derivable, loss-tolerated). ★ F8-14c (ruling PH83; the
    // step 1 plan's §3.117 item 3 (e)): it is encoded ONCE a tick, and its bytes are shared by the peers (D-PHYS-1
    // (oooooooo): a re-encode for each peer grew with the count of the shards, at each tick).
    let flow = InterShardFlow::Directory(DirectoryOp::ClockSync {
        universe_tick: now,
        epoch: clock.0.epoch(),
    });
    // RLM 5f-4c: the STATIC peers (in cfg order) THEN the runtime DYNAMIC set (demand-spawned shards,
    // sorted). `dynamic` is empty in the inert default ⇒ byte-identical to the static-only broadcast; the
    // two are disjoint by construction (fresh F2 ids vs the static roster) so the chain never double-sends
    // — and a stray overlap would only cost a harmless duplicate Membership ClockSync (loss-tolerated).
    outbox.push_clock(&mut peers.0.iter().chain(dynamic.0.iter()).copied(), &flow);
}

/// Serve directory operations arriving on the Saga class; replies return to the
/// sender. The directory is authority-of-record — callers compare the returned
/// head against what they requested (hints never decide authority).
///
/// ★ F8-15e (ruling PH83; the step 1 plan's §3.123 item 3 (a)): the head of a driven realm's exterior key, or of a
/// player, names a shard, and a gateway that reads it wants to know in which realm that is, and what stands round it. So
/// the realm manager says the place to that gateway too, after this tick's commits
/// ([`RlmReconcilerRes::asks_for_place`](crate::rlm_runtime::RlmReconcilerRes::asks_for_place)).
pub(crate) fn serve_directory(
    inbox: Res<InboundBox>,
    clock: Res<ClockSample>,
    mut dir: ResMut<DirectoryRes>,
    mut rlm: ResMut<crate::rlm_runtime::RlmReconcilerRes>,
    mut stats: ResMut<OrchestratorStats>,
    mut outbox: ResMut<OutboundBox>,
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
                stats.undecodable += 1;
                tracing::error!("undecodable saga-class message from {from}");
                continue;
            }
        };
        // Only Directory ops are this service's; SagaAck (gateway → saga) is `drive_sagas`',
        // and Saga commands flow OUT to the gateway, never in — skip the non-Directory arms.
        let InterShardFlow::Directory(op) = flow else {
            continue;
        };
        if let DirectoryOp::HeadRead { key } = &op {
            rlm.asks_for_place(*from, *key, &dir.0);
        }
        if let Some(reply) = apply_directory_op(&mut dir.0, op, &clock, &mut stats) {
            // Wrap the reply in its own InterShardFlow arm (DRY-1 site 4 + the dispatch
            // fix): the requester decodes InterShardFlow once and routes by variant, so a
            // reply and a Saga(TransferControl) on the same MsgClass::Saga never collide.
            outbox.push_flow(
                *from,
                MsgClass::Saga,
                &InterShardFlow::DirectoryReply(reply),
            );
        }
    }
}

/// ★ THE PEER BOOK'S ANSWER (D-RLM-6 mechanism C): a node with a frame for a node it has no lane to asks on the
/// Membership class; the answer goes back to the asker on the same class. A shard that the launcher started is found in
/// the launch ledger's live slot. ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (b)): a computer that the
/// operator started is found in the addresses that this node's own transport holds ([`BookedAddresses`]). A launched
/// shard knows at its start its running ancestors and the fixed computers that the launcher was told of, and no other
/// way teaches it an address. Before, a shard learned an address from the first connection that came in, which any
/// program could dial. A stranger gets no answer, and the ask is counted: a wrong address is worse than none.
///
/// **Example.** The operator starts a second gateway, and a player comes to the planet through it. The planet's shard
/// has no address for its first word to that gateway. It asks here, gets the address with the next message, and the
/// player sees the ground.
///
/// ★ ONLY AN END IS TOLD AS AN END (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3 (b)): where the launcher
/// started the computer and its process ended, the answer is "it ended" ([`PeerLocated::ended`]). A shard whose stop is
/// ordered and which still closes its store gets no answer: it has no address for a new sender, and it did not end yet.
/// For these two this node's own transport is not asked, because it can still hold the address that the shard had.
///
/// **Example.** A ship's computer ended, and the gateway asks where it listens. It hears that the computer ended, and
/// it forgets the ship. Before, it heard the ship's old address and dialed it for ever.
fn serve_peer_locates(
    inbox: Res<InboundBox>,
    clock: Res<ClockSample>,
    rlm: Res<crate::rlm_runtime::RlmReconcilerRes>,
    booked: Option<Res<BookedAddresses>>,
    mut stats: ResMut<OrchestratorStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let booked = |node: NodeId| booked.as_ref().and_then(|book| (book.0)(node));
    for msg in &inbox.0 {
        let Inbound::Wire { from, class, bytes } = msg else {
            continue;
        };
        if *class != MsgClass::Membership {
            continue;
        }
        let Ok(InterShardFlow::PeerLocate(ask)) = postcard::from_bytes::<InterShardFlow>(bytes)
        else {
            continue; // this class carries other words too, and none of them is an ask
        };
        let (node, at) = (ask.node, clock.universe_tick);
        let (closes, ended) = (rlm.retired(node), rlm.ended(node));
        let answer = match rlm.addr_of(node) {
            Some(address) => Some(address),
            None if closes => None,
            None => booked(node),
        };
        let answer = match answer {
            Some((ip, port)) => {
                stats.peer_locates_answered += 1;
                PeerLocated { node, ip, port, at }
            }
            None if ended => {
                stats.peer_ends_told += 1;
                PeerLocated::ended(node, at)
            }
            None => {
                stats.peer_locates_unknown += 1;
                tracing::warn!(
                    asker = ?from,
                    ?node,
                    closes,
                    "PEER LOCATE UNANSWERED: the computer still closes its store, or nobody here knows it",
                );
                continue;
            }
        };
        let answer = InterShardFlow::PeerLocated(answer);
        outbox.push_flow(*from, MsgClass::Membership, &answer);
    }
}

/// One directory operation → at most one reply. An applied renewal replies nothing; reads,
/// side-effecting ops and ★ a refused renewal (F7-4) return the resulting head/outcome.
fn apply_directory_op(
    dir: &mut DirectoryCore,
    op: DirectoryOp,
    clock: &ClockSample,
    stats: &mut OrchestratorStats,
) -> Option<DirectoryReply> {
    let now = clock.universe_tick;
    match op {
        DirectoryOp::LeaseGrant { key, owner, fence } => {
            // Outcome is communicated through the resulting head: the caller
            // compares the owner and takes the fence (★ F7-3: a key with no record
            // starts past the directory's water, so the fence may be past the asked
            // one) — a refusal returns the standing record.
            let _ = dir.grant(key, owner, fence, now);
            Some(DirectoryReply::Head {
                key,
                record: dir.head(key),
            })
        }
        DirectoryOp::LeaseRenew { key, fence } => {
            // An applied renewal stays silent (loss-tolerated). ★ F7-4, D-3's NET (ruling PH66; the step 1 plan's §3.96
            // item 3 (b)): a refused renewal is answered with the key's head, so a holder that the directory moved on
            // (another holder, a newer fence, no record) learns it at its next renewal, by the rule of its own arm.
            // Example: the galaxy's shard renews a player's lease at fence 2 after a re-home gave the player to
            // System 7 at fence 3; the galaxy gets the head that names System 7, and its copy becomes a ghost.
            let refused = !dir.renew(key, fence, now);
            stats.renewals_answered += u64::from(refused);
            refused.then(|| DirectoryReply::Head {
                key,
                record: dir.head(key),
            })
        }
        DirectoryOp::LeaseRevoke { key, fence } => {
            let _ = dir.revoke(key, fence);
            Some(DirectoryReply::Head {
                key,
                record: dir.head(key),
            })
        }
        DirectoryOp::CommitCas {
            key,
            expected,
            transfer: _,
            new_owner,
        } => Some(DirectoryReply::CasResult {
            key,
            outcome: dir.commit_cas(key, expected, new_owner, now),
        }),
        DirectoryOp::AbortCas {
            key,
            expected,
            transfer: _,
        } => Some(DirectoryReply::CasResult {
            key,
            outcome: dir.abort_cas(key, expected),
        }),
        DirectoryOp::HeadRead { key } => Some(DirectoryReply::Head {
            key,
            record: dir.head(key),
        }),
        DirectoryOp::ClockSync { .. } => {
            // The orchestrator OWNS the clock; an inbound sync is a peer's
            // misdirected broadcast — answer with the authoritative value.
            Some(DirectoryReply::ClockNow {
                universe_tick: now,
                epoch: clock.epoch,
            })
        }
    }
}

/// Build the read-only admin snapshot from a (live or test) orchestrator world —
/// the bin publishes this through `vd-io-prod`'s admin shell after each tick, so a
/// 2am `curl` (and the process-tier parity test) sees the real directory.
#[must_use]
pub fn admin_snapshot(
    world: &mut bevy_ecs::prelude::World,
    world_generation: u64,
) -> vd_wire::admin::AdminSnapshot {
    let clock = *world.resource::<ClockSample>();
    let mut snapshot = vd_wire::admin::AdminSnapshot::shaped_empty(
        clock.universe_tick,
        clock.epoch,
        world_generation,
    );
    if let Some(dir) = world.get_resource::<DirectoryRes>() {
        snapshot.directory = dir
            .0
            .entries()
            .map(|(key, record)| vd_wire::admin::directory_entry_view(key, record))
            .collect();
        // D-3 Slice 4: per-record lease health, so a lapsed-pending lease (negative ticks_remaining —
        // awaiting reaper confirmation / a D-37 re-home) is VISIBLE to a 2am operator, never a silent wedge.
        snapshot.leases = dir
            .0
            .entries()
            .map(|(_, record)| vd_wire::admin::LeaseHealthView {
                node: record.authority.node(),
                lease_expires: record.lease_expires,
                // Negative = LAPSED. Straight-line cast (no uncoverable fallback branch, HR5); universe
                // ticks are far below i64::MAX so the cast is exact.
                ticks_remaining: record.lease_expires.0 as i64 - clock.universe_tick.0 as i64,
            })
            .collect();
    }
    // AAA-1: the in-flight sagas — the "curl a stuck saga at 2am" promise. A saga that
    // parks (e.g. a P3-stub TransientGo, or a Demoting tail awaiting the band predicate)
    // stays in this set with its state + staleness visible, never silently wedged.
    if let Some(sagas) = world.get_resource::<crate::saga_runtime::SagaRuntimeRes>() {
        snapshot.sagas = sagas.views();
    }
    // RLM 5f-4: the demand-reconciler observability view — counters + gauges + the measured pod boot. All
    // zero on an inert orchestrator (byte-identical to before). Absent on a non-orchestrator world (the
    // shaped-empty default). `pub` counter fields are read directly; boot latency via its getter.
    if let Some(rlm) = world.get_resource::<crate::rlm_runtime::RlmReconcilerRes>() {
        snapshot.rlm = vd_wire::admin::RlmView {
            spins_requested: rlm.spins_requested,
            spins_failed: rlm.spins_failed,
            teardowns_reaped: rlm.teardowns_reaped,
            force_reaps: rlm.force_reaps,
            retired_heads_reaped: rlm.retired_heads_reaped,
            undecodable_demands: rlm.undecodable_demands,
            demand_sender_mismatch: rlm.demand_sender_mismatch,
            desired_gauge: rlm.desired_gauge,
            running_gauge: rlm.running_gauge,
            boot_ticks_observed_max: rlm.boot_ticks_observed_max(),
            arrival_shield_vetoes: rlm.arrival_shield_vetoes,
            arrival_shield_gauge: rlm.arrival_shield_gauge,
        };
    }
    snapshot
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::app::{NodeConfig, build_app};
    use vd_core::pose::RealmId;
    use vd_core::{Fence, SessionId, UniverseTick};
    use vd_sim::capability::NodeKind;
    use vd_sim::io::Transport;
    use vd_sim::io::mem::MemHub;
    use vd_wire::seams::directory::{AuthorityRef, CasOutcome, DirectoryKey};

    const ORCH: NodeId = NodeId(1);
    const SHARD: NodeId = NodeId(2);
    const GATEWAY: NodeId = NodeId(3);

    fn cfg() -> OrchestratorConfig {
        OrchestratorConfig {
            epoch: EpochId(7),
            clock: crate::universe_clock::GAME,
            clock_peers: vec![SHARD, GATEWAY],
            directory: DirectoryTuning {
                lease_ttl_ticks: 100,
                ..DirectoryTuning::default()
            },
            saga: vd_sim::saga::SagaTuning::default(),
            liveness: vd_sim::saga::LivenessTuning::default(),
            roster: std::collections::BTreeMap::new(),
            rlm: RlmTuning::default(),
        }
    }

    fn flow_bytes(op: DirectoryOp) -> vd_sim::io::Bytes {
        vd_sim::io::bytes(postcard::to_allocvec(&InterShardFlow::Directory(op)).expect("encode"))
    }

    /// A spawner that launched exactly one node, at one address (the peer book's source of truth).
    struct OneLaunched(NodeId);
    impl RealmSpawner for OneLaunched {
        fn spawn_realm(
            &self,
            _coord: &vd_core::realm_coord::RealmCoord,
            _at: UniverseTick,
        ) -> Result<NodeId, vd_sim::io::SpawnError> {
            Err(vd_sim::io::SpawnError::LaunchFailed {
                reason: "a fixture spawner launches nothing".into(),
            })
        }
        fn kill_realm(&self, _node: NodeId) -> Result<(), vd_sim::io::SpawnError> {
            Ok(())
        }
        fn live_nodes(&self) -> std::collections::BTreeSet<NodeId> {
            std::collections::BTreeSet::from([self.0])
        }
        fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
            (node == self.0).then_some((
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 0, 0, 5],
                7_600,
            ))
        }
    }

    #[test]
    fn a_peer_locate_is_answered_from_the_launch_ledger_and_a_stranger_gets_no_answer() {
        // THE PEER BOOK: a shard with a frame for node 1007 and no lane asks; the orchestrator answers
        // from its live slot. A node it never launched is unanswered and counted.
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator_with_store(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![],
                ..cfg()
            },
            Box::new(MemStore::new()),
            Box::new(OneLaunched(NodeId(1_007))),
            crate::rlm_runtime::LaunchSeed::new(),
        );
        let mut asker = hub.register(SHARD, 64);
        let ask = |node: NodeId| {
            vd_sim::io::bytes(
                postcard::to_allocvec(&InterShardFlow::PeerLocate(
                    vd_wire::intershard::PeerLocate {
                        node,
                        at: UniverseTick(3),
                    },
                ))
                .expect("encode"),
            )
        };
        // A fixture guard. This spawner LAUNCHES nothing and KILLS nothing, so the address below can
        // only have come from its launch ledger — never from a realm started during this tick.
        let ledger = OneLaunched(NodeId(1_007));
        assert_eq!(
            ledger.live_nodes(),
            std::collections::BTreeSet::from([NodeId(1_007)])
        );
        assert_eq!(ledger.kill_realm(NodeId(1_007)), Ok(()));
        assert_eq!(
            ledger.spawn_realm(&one_system(), UniverseTick(3)),
            Err(vd_sim::io::SpawnError::LaunchFailed {
                reason: "a fixture spawner launches nothing".into()
            })
        );
        asker
            .send(ORCH, MsgClass::Membership, ask(NodeId(1_007)))
            .expect("sent");
        asker
            .send(ORCH, MsgClass::Membership, ask(NodeId(2_222)))
            .expect("sent");
        // The Membership class carries more than the peer book's asks. A clock sync riding the same
        // class is skipped in silence — it is not a question this serves.
        asker
            .send(
                ORCH,
                MsgClass::Membership,
                vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::ClockSync {
                        universe_tick: UniverseTick(3),
                        epoch: EpochId(7),
                    }))
                    .expect("encode"),
                ),
            )
            .expect("sent");
        hub.pump();
        let _ = orch.step_tick();
        hub.pump();
        let at = orch.world_mut().resource::<ClockSample>().universe_tick;
        // Full-value equality, no destructuring (the codebase convention): ONE answer reaches the
        // asker, for the launched node only — nothing for the stranger, nothing for the clock sync.
        assert_eq!(
            asker.drain_inbound(),
            vec![Inbound::Wire {
                from: ORCH,
                class: MsgClass::Membership,
                bytes: vd_sim::io::bytes(
                    postcard::to_allocvec(&InterShardFlow::PeerLocated(
                        vd_wire::intershard::PeerLocated {
                            node: NodeId(1_007),
                            ip: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 0, 0, 5],
                            port: 7_600,
                            at,
                        }
                    ))
                    .expect("encode"),
                ),
            }]
        );
        let stats = orch.world_mut().resource::<OrchestratorStats>();
        assert_eq!(
            (stats.peer_locates_answered, stats.peer_locates_unknown),
            (1, 1)
        );
    }

    /// ★ G-BOOKED-ANSWER (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; written before its run): no computer is
    /// answered over the connection that it dialed, so each one asks for the address of whoever it has a word for. The
    /// orchestrator answers for the shards that it launched and for the computers that the operator started. For a
    /// shard that it launched the launch record counts, whatever the transport's book still says.
    #[test]
    fn g_booked_answer_a_computer_that_the_operator_started_is_located_too() {
        const LAUNCHED: NodeId = NodeId(1_007);
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator_with_store(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![],
                ..cfg()
            },
            Box::new(MemStore::new()),
            Box::new(OneLaunched(LAUNCHED)),
            crate::rlm_runtime::LaunchSeed::new(),
        );
        let ip = |last: u8| [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, 10, 0, 0, last];
        let book = std::collections::BTreeMap::from([
            (GATEWAY, (ip(9), 7_555)),
            (LAUNCHED, (ip(1), 7_001)),
        ]);
        world.insert_resource(BookedAddresses(Box::new(move |node| {
            book.get(&node).copied()
        })));
        let mut asker = hub.register(SHARD, 64);
        for node in [GATEWAY, LAUNCHED, NodeId(2_222)] {
            let ask = vd_wire::intershard::PeerLocate {
                node,
                at: UniverseTick(3),
            };
            let ask = postcard::to_allocvec(&InterShardFlow::PeerLocate(ask)).expect("encode");
            asker
                .send(ORCH, MsgClass::Membership, vd_sim::io::bytes(ask))
                .expect("sent");
        }
        hub.pump();
        let _ = orch.step_tick();
        hub.pump();
        let at = orch.world_mut().resource::<ClockSample>().universe_tick;
        let answer = |node, ip, port| {
            let answer = vd_wire::intershard::PeerLocated { node, ip, port, at };
            let bytes = postcard::to_allocvec(&InterShardFlow::PeerLocated(answer));
            Inbound::Wire {
                from: ORCH,
                class: MsgClass::Membership,
                bytes: vd_sim::io::bytes(bytes.expect("encode")),
            }
        };
        let stats = orch.world_mut().resource::<OrchestratorStats>();
        let read = (
            asker.drain_inbound(),
            stats.peer_locates_answered,
            stats.peer_locates_unknown,
        );
        let wanted = vec![
            answer(GATEWAY, ip(9), 7_555),
            answer(LAUNCHED, ip(5), 7_600),
        ];
        assert_eq!(read, (wanted, 2, 1));
    }

    /// A one-level lineage — the shape a spawner is asked to launch.
    fn one_system() -> vd_core::realm_coord::RealmCoord {
        vd_core::realm_coord::RealmCoord::from_path(vd_core::realm_path::RealmPath::from_levels(
            vec![vd_core::realm_path::RealmLevel::new(
                vd_core::realm_path::RealmKindTag::System,
                7,
            )],
        ))
        .expect("a one-level lineage has a leaf")
    }

    #[test]
    fn an_armed_reconciler_gets_a_derived_arrival_shield_an_inert_one_gets_none() {
        // THE ONE PLACE the hand-off budget is computed, and until now only its INERT side ever ran in a
        // test — the branch that derives the real number had never executed. That is the branch a live
        // deployment always takes, so the tested path and the shipped path were opposites.
        //
        // It is derived HERE because this is the only place both inputs are in scope: how long a hand-off
        // may legitimately take (the saga deadlines) and how fast a realm can be reclaimed (the lifecycle
        // windows). Both ends of one hand-off read this same number.
        let armed_rlm = vd_sim::rlm::RlmTuning::cloud(20);
        assert_ne!(
            armed_rlm.reconcile_interval_ticks, 0,
            "fixture guard: a cloud tuning must actually sweep, or this test proves nothing"
        );
        let saga = vd_sim::saga::SagaTuning::default();
        let expected = vd_sim::rlm::derive_arrival_shield_ticks(&armed_rlm, &saga);
        assert_ne!(expected, 0, "the derivation yields a real window, not zero");

        for (rlm, want, why) in [
            (
                armed_rlm,
                expected,
                "an armed reconciler derives the budget",
            ),
            (
                RlmTuning::default(),
                0,
                "an inert one leaves the shield disarmed — nothing sweeps, nothing needs shielding",
            ),
        ] {
            let hub = MemHub::new();
            let mut orch = build_app(
                NodeConfig {
                    node_id: ORCH,
                    kind: NodeKind::Orchestrator,
                },
                hub.register(ORCH, 64),
            );
            let (world, schedule) = orch.parts_mut();
            register_orchestrator(world, schedule, &OrchestratorConfig { rlm, saga, ..cfg() });
            assert_eq!(
                world
                    .resource::<crate::rlm_runtime::RlmReconcilerRes>()
                    .tuning()
                    .arrival_shield_ticks,
                want,
                "{why}"
            );
        }
    }

    #[test]
    fn clock_advances_and_broadcasts_to_every_peer() {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(world, schedule, &cfg());
        let mut shard_t = hub.register(SHARD, 64);
        let mut gateway_t = hub.register(GATEWAY, 64);

        let report = orch.step_tick();
        assert_eq!(report.sent, 2, "one ClockSync per peer");
        hub.pump();
        let expected_sync = Inbound::Wire {
            from: ORCH,
            class: MsgClass::Membership,
            bytes: postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::ClockSync {
                universe_tick: UniverseTick(1),
                epoch: EpochId(7),
            }))
            .expect("encode")
            .into(),
        };
        for t in [&mut shard_t, &mut gateway_t] {
            assert_eq!(t.drain_inbound(), vec![expected_sync.clone()]);
        }
        // The sample tracks the authoritative clock.
        assert_eq!(
            orch.world_mut().resource::<ClockSample>().universe_tick,
            UniverseTick(1)
        );

        // The clock keeps advancing across the reservation boundary (the memory
        // wrapper confirms reservations inline — many chunks' worth).
        for _ in 0..200 {
            let _ = orch.step_tick();
        }
        assert_eq!(
            orch.world_mut().resource::<ClockSample>().universe_tick,
            UniverseTick(201)
        );
    }

    #[test]
    fn the_shard_roster_publishes_on_change_to_session_gateways_and_settles_silent() {
        // Minor 9's roster lane, at its source: the level ships ONLY when the record's realm-holder
        // set changes, addressed to the nodes the record shows holding SESSIONS. A settled cluster
        // pays nothing per tick; a gateway holding no session is told nothing (it routes nobody).
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(world, schedule, &cfg());
        let mut gateway_t = hub.register(GATEWAY, 64);
        // The record: SHARD holds a realm (the roster's content), GATEWAY holds a session (the
        // roster's address list).
        {
            let mut dir = orch.world_mut().resource_mut::<DirectoryRes>();
            let _ = dir.0.grant(
                DirectoryKey::Realm(RealmId::System(7)),
                AuthorityRef::Shard(SHARD),
                Fence(1),
                UniverseTick(0),
            );
            let _ = dir.0.grant(
                DirectoryKey::Session(SessionId(9)),
                AuthorityRef::Gateway(GATEWAY),
                Fence(1),
                UniverseTick(0),
            );
        }
        // Full-inbound VALUE equality, the clock test's own discipline — no filter, no arm to leave
        // dead. Tick 1 delivers the ClockSync (every peer's) and the changed roster; tick 2, with
        // the record settled, delivers the ClockSync alone (send-on-change measured as absence).
        let sync_at = |tick: u64| Inbound::Wire {
            from: ORCH,
            class: MsgClass::Membership,
            bytes: postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::ClockSync {
                universe_tick: UniverseTick(tick),
                epoch: EpochId(7),
            }))
            .expect("encode")
            .into(),
        };
        let roster_msg = Inbound::Wire {
            from: ORCH,
            class: MsgClass::Saga,
            bytes: postcard::to_allocvec(&InterShardFlow::ShardRoster(
                vd_wire::intershard::ShardRoster {
                    nodes: vec![SHARD],
                    at: UniverseTick(1),
                },
            ))
            .expect("encode")
            .into(),
        };
        let _ = orch.step_tick();
        hub.pump();
        assert_eq!(
            gateway_t.drain_inbound(),
            vec![sync_at(1), roster_msg],
            "the changed level ships once, beside the tick's ClockSync"
        );
        // SETTLED: the next tick ships no roster (send-on-change).
        let _ = orch.step_tick();
        hub.pump();
        assert_eq!(
            gateway_t.drain_inbound(),
            vec![sync_at(2)],
            "a settled record re-ships nothing"
        );
    }

    /// ★ G-ROSTER-QUIET (F8-9; ruling PH82; the step 1 plan's §3.112 item 4 gate 10): the roster is read only at a tick
    /// where the set of the realm holders can have changed, and it goes whole to a gateway with a session, as before.
    /// The gateway here (node 12) is no clock peer, so it hears the rosters alone. What changed before each tick:
    /// - 1: node 2 takes two realms, and the gateway takes a session: read and sent;
    /// - 2: nothing: not read;
    /// - 3: a renewal, a player's key, a hull's key at a new node, a second session: not read;
    /// - 4: a commit moves a realm to node 5, its first: read and sent;
    /// - 5: node 6 takes a realm and gives it up: read, and not sent (the set is the same);
    /// - 6: node 5 gives up its realm: read and sent.
    ///
    /// **Example.** 50 000 players are online, and 500 shards hold 10 000 realms. At a tick where no shard takes its
    /// first realm and none gives up its last one, the roster costs one comparison of two numbers.
    #[test]
    fn g_roster_quiet_the_roster_is_read_only_where_the_realm_holders_can_change() {
        const ROUTER: NodeId = NodeId(12);
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(world, schedule, &cfg());
        let mut router = hub.register(ROUTER, 64);
        let take = |dir: &mut DirectoryCore, key: DirectoryKey, holder: AuthorityRef| {
            let _ = dir.grant(key, holder, Fence(1), UniverseTick(0));
        };
        let realm = |i| DirectoryKey::Realm(RealmId::System(i));
        let session = |i| DirectoryKey::Session(SessionId(i));
        let thing = |kind| vd_core::EntityId::pack(kind, 1, 1, 0);
        let shard = |n| AuthorityRef::Shard(NodeId(n));
        let changes: [&dyn Fn(&mut DirectoryCore); 6] = [
            &|dir| {
                take(dir, realm(7), shard(2));
                take(dir, realm(8), shard(2));
                take(dir, session(1), AuthorityRef::Gateway(ROUTER));
            },
            &|_dir| {},
            &|dir| {
                use vd_core::entity_kind::EntityKind::{Player, Ship};
                assert!(dir.renew(realm(7), Fence(1), UniverseTick(2)));
                take(dir, DirectoryKey::Entity(thing(Player)), shard(2));
                take(dir, DirectoryKey::Ship(thing(Ship)), shard(4));
                take(dir, session(2), AuthorityRef::Gateway(ROUTER));
            },
            &|dir| {
                let _ = dir.commit_cas(realm(8), Fence(1), shard(5), UniverseTick(3));
            },
            &|dir| {
                take(dir, realm(9), shard(6));
                let _ = dir.revoke(realm(9), Fence(1));
            },
            &|dir| {
                let _ = dir.revoke(realm(8), Fence(2));
            },
        ];
        let mut seen = Vec::new();
        for change in changes {
            change(&mut orch.world_mut().resource_mut::<DirectoryRes>().0);
            let _ = orch.step_tick();
            hub.pump();
            let reads = orch.world_mut().resource::<PublishedShardRoster>().reads;
            seen.push((reads, router.drain_inbound()));
        }
        let sent = |nodes: &[u64], tick: u64| {
            let roster = vd_wire::intershard::ShardRoster {
                nodes: nodes.iter().copied().map(NodeId).collect(),
                at: UniverseTick(tick),
            };
            vec![Inbound::Wire {
                from: ORCH,
                class: MsgClass::Saga,
                bytes: postcard::to_allocvec(&InterShardFlow::ShardRoster(roster))
                    .expect("encode")
                    .into(),
            }]
        };
        assert_eq!(
            seen,
            [
                (1, sent(&[2], 1)),
                (1, vec![]),
                (1, vec![]),
                (2, sent(&[2, 5], 4)),
                (3, vec![]),
                (4, sent(&[2], 6)),
            ],
            "[G-ROSTER-QUIET] (the reads of the roster so far, what the gateway got) after each tick"
        );
    }

    /// ★ G-CLOCK-WAITS 4 (b), THE ORCHESTRATOR'S BROADCAST (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a); written before
    /// its run): four words of the clock wait for the shard. Required: the next tick says its word to the gateway alone, and the clock
    /// goes on. PREDICTED before the rule: FAILS: both are told.
    #[test]
    fn g_clock_waits_4_b_the_orchestrator_does_not_tell_a_peer_that_is_behind() {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(world, schedule, &cfg());
        let (_shard, _gateway) = (hub.register(SHARD, 64), hub.register(GATEWAY, 64));
        let first = orch.step_tick().sent;
        let held = |peer: NodeId| if peer == SHARD { 256 } else { 0 };
        let mut outbox = orch.world_mut().resource_mut::<OutboundBox>();
        outbox.push_clock(
            &mut [SHARD, GATEWAY].into_iter(),
            &InterShardFlow::Directory(DirectoryOp::ClockSync {
                universe_tick: UniverseTick(1),
                epoch: EpochId(7),
            }),
        );
        outbox.0.clear();
        outbox.count_clock(&held);
        let then = orch.step_tick().sent;
        let at = orch.world_mut().resource::<ClockSample>().universe_tick;
        assert_eq!(
            (first, then, at),
            (2, 1, UniverseTick(2)),
            "[G-CLOCK-WAITS 4 (b)] words sent in the first tick and in the one with a peer behind, and the clock"
        );
    }

    #[test]
    fn clock_broadcast_also_reaches_dynamic_spawned_peers() {
        // RLM 5f-4c: a demand-spawned shard (in DynamicClockPeers) receives the SAME ClockSync as the static
        // peers, so it can sync + author. The static peers are unaffected (union, not replacement). The
        // inert reconciler (cfg's default RlmTuning) never republishes, so the seeded set survives the tick.
        const SPAWNED: NodeId = NodeId(1000);
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        {
            let (world, schedule) = orch.parts_mut();
            register_orchestrator(world, schedule, &cfg());
            world.insert_resource(DynamicClockPeers([SPAWNED].into_iter().collect()));
        }
        let mut shard_t = hub.register(SHARD, 64);
        let mut gateway_t = hub.register(GATEWAY, 64);
        let mut spawned_t = hub.register(SPAWNED, 64);

        let report = orch.step_tick();
        assert_eq!(
            report.sent, 3,
            "static SHARD + GATEWAY + the dynamic spawned node"
        );
        hub.pump();
        let expected_sync = Inbound::Wire {
            from: ORCH,
            class: MsgClass::Membership,
            bytes: postcard::to_allocvec(&InterShardFlow::Directory(DirectoryOp::ClockSync {
                universe_tick: UniverseTick(1),
                epoch: EpochId(7),
            }))
            .expect("encode")
            .into(),
        };
        for t in [&mut shard_t, &mut gateway_t, &mut spawned_t] {
            assert_eq!(
                t.drain_inbound(),
                vec![expected_sync.clone()],
                "every peer, static + dynamic, receives ClockSync"
            );
        }
    }

    /// ★ F8-14c, GATE 4, G-CLOCK-ONCE (ruling PH83; the step 1 plan's §3.117 item 4): one tick of an orchestrator whose
    /// clock names 400 shards of a fixed number and 600 started ones, while two gateways hold sessions and one shard holds
    /// its first realm. Required, exact: 1 000 clock messages, one to each shard in the order of the numbers, and two
    /// messages of the roster, one to each gateway; each of the two is written ONCE, and its bytes are the message's own
    /// encoding. PREDICTED on the code before F8-14c: FAILS (1 000 buffers and 2).
    ///
    /// **Example.** A thousand shards run, and each one hears the tick 20 times a second. The orchestrator writes that
    /// message 20 times a second, and not 20 000 times.
    #[test]
    fn g_clock_once_a_message_to_a_thousand_shards_is_written_once() {
        use std::collections::BTreeSet;
        let fixed: Vec<NodeId> = (100..500).map(NodeId).collect();
        let started: BTreeSet<NodeId> = (1_000..1_600).map(NodeId).collect();
        let everybody: Vec<NodeId> = fixed.iter().chain(&started).copied().collect();
        let gateways = [NodeId(5), NodeId(6)];
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            MemHub::new().register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        let clock_peers = fixed.clone();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers,
                ..cfg()
            },
        );
        world.insert_resource(DynamicClockPeers(started));
        let dir = &mut world.resource_mut::<DirectoryRes>().into_inner().0;
        let mut grant = |key, owner| dir.grant(key, owner, Fence(1), UniverseTick(0));
        let _ = grant(
            DirectoryKey::Realm(RealmId::System(7)),
            AuthorityRef::Shard(fixed[0]),
        );
        for (session, gateway) in [(1, 0), (2, 1), (3, 1)] {
            let key = DirectoryKey::Session(SessionId(session));
            let _ = grant(key, AuthorityRef::Gateway(gateways[gateway]));
        }
        schedule.run(world);
        let out = &world.resource::<OutboundBox>().0;
        // Who gets `flow`, and in how many buffers.
        let sent = |flow: &InterShardFlow| {
            let written = postcard::to_allocvec(flow).expect("encode");
            let of_it = || out.iter().filter(|sent| sent.2[..] == written[..]);
            let peers: Vec<NodeId> = of_it().map(|sent| sent.0).collect();
            let buffers: BTreeSet<*const u8> = of_it().map(|sent| sent.2.as_ptr()).collect();
            (peers, buffers.len())
        };
        let clock = sent(&InterShardFlow::Directory(DirectoryOp::ClockSync {
            universe_tick: UniverseTick(1),
            epoch: EpochId(7),
        }));
        let roster = sent(&InterShardFlow::ShardRoster(
            vd_wire::intershard::ShardRoster {
                nodes: vec![fixed[0]],
                at: UniverseTick(1),
            },
        ));
        assert_eq!(
            (out.len(), clock, roster),
            (1_002, (everybody, 1), (gateways.to_vec(), 1)),
            "[G-CLOCK-ONCE] (the messages of the tick; the peers and the buffers of the clock's one; those of the roster)"
        );
    }

    /// Drive one directory op through a stepped orchestrator and return the raw
    /// delivered inbound (tests assert FULL wire values — no destructuring).
    fn roundtrip(op: DirectoryOp) -> Vec<Inbound> {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![],
                ..cfg()
            },
        );
        let mut requester = hub.register(SHARD, 64);
        requester
            .send(ORCH, MsgClass::Saga, flow_bytes(op))
            .expect("sent");
        hub.pump();
        let _ = orch.step_tick();
        hub.pump();
        requester.drain_inbound()
    }

    /// The expected wire form of one directory reply from the orchestrator — wrapped in
    /// the InterShardFlow::DirectoryReply envelope (the dispatch split).
    fn reply_wire(reply: &DirectoryReply) -> Inbound {
        Inbound::Wire {
            from: ORCH,
            class: MsgClass::Saga,
            bytes: postcard::to_allocvec(&InterShardFlow::DirectoryReply(*reply))
                .expect("encode")
                .into(),
        }
    }

    #[test]
    fn grants_reads_and_revokes_reply_with_the_head() {
        let key = DirectoryKey::Realm(RealmId::System(5));
        let replies = roundtrip(DirectoryOp::LeaseGrant {
            key,
            owner: AuthorityRef::Shard(SHARD),
            fence: Fence(1),
        });
        // Full-value equality (no destructuring): the grant happened at the
        // orchestrator's universe tick 1, so the lease expires at 1 + ttl.
        assert_eq!(
            replies,
            vec![reply_wire(&DirectoryReply::Head {
                key,
                record: Some(vd_wire::seams::directory::OwnerRecord {
                    authority: AuthorityRef::Shard(SHARD),
                    fence: Fence(1),
                    lease_expires: UniverseTick(101),
                    in_transfer: None,
                }),
            })]
        );

        assert_eq!(
            roundtrip(DirectoryOp::HeadRead { key }),
            vec![reply_wire(&DirectoryReply::Head { key, record: None })],
            "separate orchestrator: empty directory"
        );

        assert_eq!(
            roundtrip(DirectoryOp::LeaseRevoke {
                key,
                fence: Fence(1),
            }),
            vec![reply_wire(&DirectoryReply::Head { key, record: None })],
            "unknown key revoke leaves nothing"
        );
    }

    /// ★ CORRECTED BY F7-4 (ruling PH66; the step 1 plan's §3.96 item 5, predicted before the build): before, this test
    /// was `renewals_are_silent_and_cas_replies_with_the_outcome` and stated that a renewal of a key with no record
    /// gets no reply. D-3's net answers every refused renewal with the key's head, here a head with no record; an
    /// applied renewal stays silent (G-RENEW-ANSWER).
    #[test]
    fn a_refused_renewal_gets_the_head_and_cas_replies_with_the_outcome() {
        let unknown = DirectoryKey::Session(SessionId(1));
        assert_eq!(
            roundtrip(DirectoryOp::LeaseRenew {
                key: unknown,
                fence: Fence(1),
            }),
            vec![reply_wire(&DirectoryReply::Head {
                key: unknown,
                record: None
            })],
            "a renewal of a key with no record is refused and answered with the head with no record"
        );

        let key = DirectoryKey::Session(SessionId(2));
        let lost = reply_wire(&DirectoryReply::CasResult {
            key,
            outcome: CasOutcome::Lost {
                current: Fence::GENESIS,
            },
        });
        assert_eq!(
            roundtrip(DirectoryOp::CommitCas {
                key,
                expected: Fence(1),
                transfer: vd_core::TransferId(9),
                new_owner: AuthorityRef::Gateway(GATEWAY),
            }),
            vec![lost.clone()],
            "CAS on an unknown key loses at genesis"
        );
        assert_eq!(
            roundtrip(DirectoryOp::AbortCas {
                key,
                expected: Fence(1),
                transfer: vd_core::TransferId(9),
            }),
            vec![lost]
        );
    }

    /// One orchestrator that takes `ops`, each in a tick of its own from [`SHARD`]: the replies to each op, the
    /// directory's heads of `keys` after the last op, and the count of the answered renewals.
    fn replies_and_heads(
        ops: Vec<DirectoryOp>,
        keys: &[DirectoryKey],
    ) -> (
        Vec<Vec<Inbound>>,
        Vec<Option<vd_wire::seams::directory::OwnerRecord>>,
        u64,
    ) {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        {
            let (world, schedule) = orch.parts_mut();
            register_orchestrator(
                world,
                schedule,
                &OrchestratorConfig {
                    clock_peers: vec![],
                    ..cfg()
                },
            );
        }
        let mut requester = hub.register(SHARD, 64);
        let replies = ops
            .into_iter()
            .map(|op| {
                requester
                    .send(ORCH, MsgClass::Saga, flow_bytes(op))
                    .expect("sent");
                hub.pump();
                let _ = orch.step_tick();
                hub.pump();
                requester.drain_inbound()
            })
            .collect();
        let (world, _) = orch.parts_mut();
        let dir = &world.resource::<DirectoryRes>().0;
        let heads = keys.iter().map(|key| dir.head(*key)).collect();
        (
            replies,
            heads,
            world.resource::<OrchestratorStats>().renewals_answered,
        )
    }

    /// ★ G-RENEW-ANSWER (F7-4, D-3's net; ruling PH66; the step 1 plan's §3.96 item 5; written before its run): for a
    /// player's, a hull's, a realm's and a session's key, each granted at fence 1 and moved to another holder at fence
    /// 2, a renewal at fence 2 is applied with no reply, and a renewal at fence 1 (the former holder's) gets the key's
    /// head; a renewal of a key with no record gets the head with no record. The orchestrator counts each answer.
    ///
    /// Predicted on `e99c7fdc`: no refused renewal gets a reply, and the count is 0 (FAILS); the applied renewals PASS.
    /// The control (2), no answer: it fails.
    #[test]
    fn g_renew_answer_a_refused_renewal_gets_the_head_and_an_applied_one_nothing() {
        const OTHER: NodeId = NodeId(77);
        let keys = [
            DirectoryKey::Entity(vd_core::EntityId(0xBEEF)),
            DirectoryKey::Ship(vd_core::EntityId::pack(
                vd_core::entity_kind::EntityKind::Ship,
                1,
                1,
                0,
            )),
            DirectoryKey::Realm(RealmId::System(7)),
            DirectoryKey::Session(SessionId(3)),
        ];
        let missing = DirectoryKey::Entity(vd_core::EntityId(0xCAFE));
        // A session is a gateway's; every other key is a shard's.
        let holder = |key: DirectoryKey, node: NodeId| match key {
            DirectoryKey::Session(_) => AuthorityRef::Gateway(node),
            _ => AuthorityRef::Shard(node),
        };
        let ops = keys
            .iter()
            .flat_map(|key| {
                [
                    DirectoryOp::LeaseGrant {
                        key: *key,
                        owner: holder(*key, SHARD),
                        fence: Fence(1),
                    },
                    DirectoryOp::CommitCas {
                        key: *key,
                        expected: Fence(1),
                        transfer: vd_core::TransferId(9),
                        new_owner: holder(*key, OTHER),
                    },
                    DirectoryOp::LeaseRenew {
                        key: *key,
                        fence: Fence(2),
                    },
                    DirectoryOp::LeaseRenew {
                        key: *key,
                        fence: Fence(1),
                    },
                ]
            })
            .chain([DirectoryOp::LeaseRenew {
                key: missing,
                fence: Fence(1),
            }])
            .collect();
        let (replies, heads, answered) = replies_and_heads(ops, &keys);
        // The replies to each key's two renewals (the third and the fourth op of its four), and to the missing key's.
        let readings: Vec<(Vec<Inbound>, Vec<Inbound>)> = replies
            .chunks(4)
            .take(keys.len())
            .map(|four| (four[2].clone(), four[3].clone()))
            .collect();
        let required: Vec<(Vec<Inbound>, Vec<Inbound>)> = keys
            .iter()
            .zip(&heads)
            .map(|(key, record)| {
                (
                    vec![],
                    vec![reply_wire(&DirectoryReply::Head {
                        key: *key,
                        record: *record,
                    })],
                )
            })
            .collect();
        assert_eq!(
            (readings, replies.last().cloned(), answered),
            (
                required,
                Some(vec![reply_wire(&DirectoryReply::Head {
                    key: missing,
                    record: None,
                })]),
                5
            ),
            "(each key's applied renewal gets nothing and its refused renewal gets its head; the missing key's renewal \
             gets the head with no record; five answers counted)"
        );
    }

    #[test]
    fn misdirected_clock_sync_answers_with_the_authoritative_clock() {
        assert_eq!(
            roundtrip(DirectoryOp::ClockSync {
                universe_tick: UniverseTick(999),
                epoch: EpochId(1),
            }),
            vec![reply_wire(&DirectoryReply::ClockNow {
                universe_tick: UniverseTick(1),
                epoch: EpochId(7),
            })],
            "the orchestrator's own clock, not the peer's claim"
        );
    }

    #[test]
    fn garbage_and_wrong_class_messages_are_survived() {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![],
                ..cfg()
            },
        );
        let mut requester = hub.register(SHARD, 64);
        requester
            .send(ORCH, MsgClass::Saga, vec![0xFF, 0x01].into())
            .expect("sent");
        requester
            .send(
                ORCH,
                MsgClass::Control,
                flow_bytes(DirectoryOp::HeadRead {
                    key: DirectoryKey::Session(SessionId(1)),
                }),
            )
            .expect("sent");
        hub.pump();
        let report = orch.step_tick();
        assert_eq!(report.drained, 2);
        assert_eq!(
            report.sent, 0,
            "garbage replied nothing, wrong class ignored"
        );
        // The Saga-class decode failure is COUNTED, never silent (ROB-E2E-1); the
        // wrong-class (Control) message is skipped before decode, so it adds nothing.
        assert_eq!(
            orch.world_mut().resource::<OrchestratorStats>().undecodable,
            1
        );
    }

    #[test]
    fn admin_snapshot_reflects_the_live_directory() {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![],
                ..cfg()
            },
        );
        // Empty-but-shaped before any state exists (the P0 demo promise).
        let _ = orch.step_tick();
        let snap = admin_snapshot(orch.world_mut(), 0);
        assert_eq!(snap.universe_tick, 1);
        assert_eq!(snap.epoch, 7);
        assert_eq!(snap.directory, vec![]);
        // No saga has been triggered, so the (present) saga runtime renders an empty
        // list — the saga view is populated from real state, never fabricated (AAA-1).
        assert_eq!(snap.sagas, vec![]);
        assert_eq!(
            snap.leases,
            vec![],
            "no records ⇒ no lease-health rows (D-3)"
        );

        // A granted lease appears in the dump.
        let mut requester = hub.register(SHARD, 64);
        requester
            .send(
                ORCH,
                MsgClass::Saga,
                flow_bytes(DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Realm(vd_core::pose::RealmId::System(5)),
                    owner: AuthorityRef::Shard(SHARD),
                    fence: Fence(1),
                }),
            )
            .expect("sent");
        hub.pump();
        let _ = orch.step_tick();
        let snap = admin_snapshot(orch.world_mut(), 0);
        assert_eq!(snap.directory.len(), 1);
        assert_eq!(snap.directory[0].authority, "shard:node-2");
        assert_eq!(snap.directory[0].fence, Fence(1));
        // D-3: the granted lease shows up as a lease-health row — the holder + a POSITIVE ticks_remaining
        // (a fresh lease, not lapsed). A lapsed lease would render a negative value (operator-visible).
        assert_eq!(snap.leases.len(), 1);
        assert_eq!(snap.leases[0].node, SHARD);
        assert!(
            snap.leases[0].ticks_remaining > 0,
            "a freshly-granted lease has positive ticks_remaining (not lapsed)"
        );

        // A world without a directory (non-orchestrator) stays shaped-empty.
        let mut bare = bevy_ecs::prelude::World::new();
        bare.insert_resource(ClockSample::default());
        assert_eq!(admin_snapshot(&mut bare, 0).directory, vec![]);
        assert_eq!(admin_snapshot(&mut bare, 0).leases, vec![]);
        // RLM 5f-4: no reconciler resource ⇒ the zero RLM view (the get_resource None arm).
        assert_eq!(
            admin_snapshot(&mut bare, 0).rlm,
            vd_wire::admin::RlmView::default(),
            "a world without a reconciler renders the zero RLM view"
        );
    }

    #[test]
    fn admin_snapshot_surfaces_the_live_rlm_counters() {
        use crate::rlm_runtime::RlmReconcilerRes;
        use vd_sim::io::mem::{MemHub, MemSpawner};
        let mut world = bevy_ecs::prelude::World::new();
        world.insert_resource(ClockSample::default());
        // A reconciler with observed activity — set the pub counters directly to prove the snapshot READS
        // them (not merely renders defaults). boot_ticks_observed_max stays 0 (no head came up here).
        let mut rlm = RlmReconcilerRes::new(
            RlmTuning::default(),
            Box::new(MemSpawner::new(MemHub::new(), NodeId(1000), 8)),
        );
        rlm.spins_requested = 4;
        rlm.spins_failed = 1;
        rlm.teardowns_reaped = 2;
        rlm.running_gauge = 3;
        rlm.demand_sender_mismatch = 5;
        world.insert_resource(rlm);
        let snap = admin_snapshot(&mut world, 0);
        assert_eq!(snap.rlm.spins_requested, 4);
        assert_eq!(snap.rlm.spins_failed, 1);
        assert_eq!(snap.rlm.teardowns_reaped, 2);
        assert_eq!(snap.rlm.running_gauge, 3);
        assert_eq!(snap.rlm.demand_sender_mismatch, 5);
        assert_eq!(
            snap.rlm.boot_ticks_observed_max, 0,
            "no head up ⇒ no boot measured"
        );
    }

    #[test]
    fn unreachable_peer_notices_are_skipped_by_the_dispatcher() {
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 64),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                clock_peers: vec![SHARD],
                ..cfg()
            },
        );
        let _shard_endpoint = hub.register(SHARD, 64);
        hub.kill(SHARD);
        // Tick 1 broadcasts ClockSync toward the dead peer; the failure surfaces
        // on a later drain as NodeUnreachable, which the dispatcher skips.
        let _ = orch.step_tick();
        hub.pump();
        let report = orch.step_tick();
        assert_eq!(report.unreachable, 1, "the notice arrived and was observed");
    }
}
