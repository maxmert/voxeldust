//! The orchestrator binary: directory + universe clock + the read-only admin
//! endpoint (the 2am `curl`). The sim thread builds the admin snapshot after the tick in which a reader asked for it
//! (F8-9) and hands it over through a cell — the HTTP task never touches the sim thread.

use std::path::PathBuf;
use std::sync::Arc;

use vd_io_prod::admin::MeshMetrics;
use vd_io_prod::mesh::{MeshConfig, spawn_mesh};
use vd_io_prod::runtime::{EnvConfig, TickPacer};
use vd_io_prod::store::{RedbStore, RefusedRows, StoreError, StoreTuning};
use vd_io_prod::trust::ClusterTrust;
use vd_node::app::{NodeConfig, TickPrologue, build_app};
use vd_node::orchestrator::{OrchestratorConfig, admin_snapshot, register_orchestrator_with_store};
// D-6 D-delta (feature `store-test-hooks`, ABSENT from release): the crash-proof sentinel inject.
#[cfg(feature = "store-test-hooks")]
use vd_bins::SHARD;
#[cfg(feature = "store-test-hooks")]
use vd_core::pose::RealmId;
#[cfg(feature = "store-test-hooks")]
use vd_core::{Fence, UniverseTick};
#[cfg(feature = "store-test-hooks")]
use vd_node::orchestrator::DirectoryRes;
use vd_sim::capability::NodeKind;
use vd_sim::io::Store as _;
#[cfg(feature = "store-test-hooks")]
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey};

/// ★ THE SHARDS OF A STORE THAT THIS ORCHESTRATOR DOES NOT TAKE (the step 1 plan's §3.116 item 8). One rule for its two
/// stores: a refusal deletes nothing and leaves the shards, and a wipe ends them first.
struct OldWorld {
    /// The launched shards' folder.
    workdir: PathBuf,
    /// The host that they bind.
    host: std::net::Ipv4Addr,
    times: vd_bins::proc_launch::StopTimes,
}

impl OldWorld {
    /// A refused store is about to be deleted, because the operator allows a new world. The shards that the two stores name
    /// (`copies`), and each other shard that runs from the folder, end first: nothing would name them after the wipe, and
    /// they would hold their ports and their realms' stores for ever. Where the end of one is not certain, the new world does
    /// not begin.
    fn end(&self, copies: &[RefusedRows]) -> Result<(), StoreError> {
        let stopped = vd_bins::proc_launch::stop_every_shard(
            &self.workdir,
            self.host,
            vd_bins::launched::SHARD_PROGRAM,
            copies,
            self.times,
        );
        tracing::warn!(
            ?stopped,
            "a new world begins here: each shard of the old one was asked to stop"
        );
        if stopped.left.is_empty() {
            return Ok(());
        }
        Err(StoreError::Open(format!(
            "the end of the old world's shard(s) {:?} (the node, the process number) is not certain. Nothing is deleted. \
             End them by hand, then start again",
            stopped.left
        )))
    }

    /// The store is refused and stays. So do its shards: they pause with their players, and an orchestrator of their own
    /// world finds them again (ruling PH52: "With players we should not kill shard").
    ///
    /// **Example.** The operator starts yesterday's build by mistake. The home planet's players wait, and today's build finds
    /// the planet's shard and goes on.
    fn stays(&self, error: &StoreError) {
        tracing::error!(
            %error,
            shards = ?vd_bins::proc_launch::running_shards(&self.workdir),
            "REFUSING to start. Nothing is deleted, and the `shards` (the node, the process number) run on: an orchestrator \
             of their own world finds them again"
        );
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    vd_bins::init_tracing();
    let env = EnvConfig::from_process_env();
    // This process holds one open file for each shard that it starts, so the shell's own limit is no bound for a cluster.
    match vd_bins::raise_open_files() {
        Ok(files) => tracing::info!(files, "the limit of open files"),
        Err(error) => tracing::warn!(%error, "each shard needs one open file here"),
    }
    // Cloud-ready k3d Slice 2: run the footgun preflight FIRST — before ANY durable action (the M3 boot-counter
    // increment inside resolve_process_incarnation, the store open). DevTest = a no-op passthrough; Cloud fails
    // LOUD on an ephemeral escape / a manual VD_PROCESS_INCARNATION / a missing-or-under-temp VD_STORE_DURABLE_
    // ROOT. The orchestrator holds no auth key ⇒ dev_pubkey = None. `profile` threads into resolve_d3 below.
    // Stringify so main's default `{:?}` print surfaces the actionable Display guidance (e.g. "cloud profile
    // forbids VD_STORE_EPHEMERAL_OK …") in the pod's `kubectl logs`, never a bare Debug variant dump — the
    // SAME operator-facing posture as `check_durable_path` below.
    let profile =
        vd_io_prod::boot::enforce_cloud_preflight(&env, None).map_err(|e| e.to_string())?;
    let local = env.node_id("VD_NODE_ID")?;
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()?;
    let trust = ClusterTrust::from_der_dir(std::path::Path::new(&env.string("VD_TRUST_DIR")?))?;
    // D-3 lease-liveness config (cloud-ready k3d Slice 2): ONE resolution (HR3) for this `profile`. DevTest =
    // the INERT defaults (byte-identical to before — dev/test/in-process rigs unbroken); Cloud = the DERIVED
    // active split-brain set (`DirectoryTuning::cloud` + `LivenessTuning::cloud`, whose window dominates the
    // confirmed-dead run) + the inert-D-3 rejection. `resolve_d3` runs `directory.validate` +
    // `liveness.validate` + `validate_against` (the R-4c cross-check, against the SAME DEFAULT redial backoff
    // the mesh dials with — now shared consts, so `mesh_cfg`'s values equal them) + `validate_self_fence_cadence`
    // internally — those individual validates MOVED there. `profile` was resolved by `enforce_cloud_preflight`
    // at the top (before any durable action). ★ F8-15a: it stands before the mesh, because the leases say how long a
    // silent link lives.
    let tick_hz: u32 = env.parse("VD_TICK_HZ")?;
    let d3 = vd_io_prod::boot::resolve_d3(
        &env,
        profile,
        vd_io_prod::boot::NodeRole::Orchestrator,
        tick_hz,
    )
    .map_err(|e| e.to_string())?;
    let directory = d3.directory;
    let liveness = d3.liveness;
    // Named so R-4c can cross-validate the SAME transport redial backoff the mesh runs with (below).
    let mesh_cfg = MeshConfig {
        idle_timeout: d3.link_idle,
        ..MeshConfig::new(
            local,
            env.parse("VD_BIND")?,
            env.peer_book("VD_PEERS")?,
            env.parse("VD_OUTBOUND_CAP")?,
            // R-2b: per-process incarnation stamped on reliable frames (default 0; R-6 durable counter).
            // R-6a: the DURABLE MONOTONE process incarnation (VD_PROCESS_INCARNATION explicit wins for dev/test;
            // else the VD_BOOT_STATE_DIR boot-counter that survives a CrashLoop / clock rewind).
            vd_bins::resolve_process_incarnation(&env)?,
            vd_bins::world_generation(),
        )
    };
    // R-4d M4: RETAIN the MeshControl (was discarded) so the admin `/metrics` endpoint can read
    // the live mesh reliability counters (`MeshControl::stats()` — a pure atomic load off the hot path).
    // R-6d3a: `spawn_mesh` takes an optional durable outbox; the orchestrator wires `None` — its saga flows
    // re-drive via `scan_deadlines`, so they need no transport outbox (the outbox is for the producer-less
    // shard one-shots, wired at R-6d3b).
    let (transport, control) = spawn_mesh(runtime.handle(), &trust, &mesh_cfg, None)?;
    let control = Arc::new(control);
    let mut node = build_app(
        NodeConfig {
            node_id: local,
            kind: NodeKind::Orchestrator,
        },
        transport,
    );
    let (world, schedule) = node.parts_mut();
    // ★ F8-15a (ruling PH83; the step 1 plan's §3.118 item 3 (b)): this node's own mesh answers for the computers that
    // the operator started. The launcher answers for those that it started itself.
    let addresses = Arc::clone(&control);
    world.insert_resource(vd_node::orchestrator::BookedAddresses(Box::new(
        move |node| addresses.booked_address(node),
    )));
    // Slice 2a saga deadline budget: defaults to the documented dev values, overridable per
    // deployment per the false-timeout formula (a present-but-bad value fails loud). `validate`
    // rejects a 0 / abort-below-redrive override at boot — LOUD config error, never a silent
    // production abort storm (audit wf_75a8d57d).
    let saga = vd_sim::saga::SagaTuning {
        redrive_deadline_ticks: env.parse_or(
            "VD_SAGA_REDRIVE_DEADLINE",
            vd_sim::saga::DEFAULT_REDRIVE_DEADLINE_TICKS,
        )?,
        abort_deadline_ticks: env.parse_or(
            "VD_SAGA_ABORT_DEADLINE",
            vd_sim::saga::DEFAULT_ABORT_DEADLINE_TICKS,
        )?,
    };
    saga.validate()?;
    // D-6 Slice D: the DURABLE redb Store (Store A — directory + saga WAL + clock ceiling). HR1: durable
    // state lives on a PERSISTENT volume keyed by path, NEVER under /tmp (the old /tmp/{shard_id} data-loss
    // bug). VD_STORE_PATH is REQUIRED (no silent in-memory fallback) and a temp path is REJECTED LOUD at
    // boot. A non-empty file is RE-HYDRATED (clock resumes forward, directory + in-flight sagas restore +
    // re-drive); an empty/new file is genesis. The off-tick writer fsyncs off the tick thread (C2).
    let store_path = PathBuf::from(env.string("VD_STORE_PATH")?);
    // Create the parent FIRST so the ephemeral check can canonicalize it (resolve symlinks).
    if let Some(parent) = store_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    // HR1 DURABLE-PATH GUARD — the SHARED `check_durable_path` (F2, DRY with the M3 boot-counter + the R-6d
    // outbox: ONE guard for every node durable path). When `VD_STORE_DURABLE_ROOT` is declared it is an
    // ALLOW-list (the store must canonicalize UNDER the mounted persistent volume — catching a k8s `emptyDir`
    // mounted outside the volume that a prefix DENY-list cannot enumerate); otherwise the temp deny-list (the
    // dev-safety net against the old `/tmp` data-loss bug). `VD_STORE_EPHEMERAL_OK=1` is the explicit dev/test
    // escape (a throwaway $TMPDIR cluster cleaned by `dev-cluster down`). The REQUIRED `VD_STORE_PATH` (no
    // in-memory fallback) still stands.
    let durable_root = env
        .string("VD_STORE_DURABLE_ROOT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from);
    let ephemeral_ok = vd_bins::parse_bool_env(&env, "VD_STORE_EPHEMERAL_OK")?;
    // Stringify so main's default `{:?}` error print surfaces the Display message (the "Refusing to boot"
    // guidance) rather than the struct-Debug of BootCounterError.
    vd_io_prod::boot::check_durable_path(&store_path, durable_root.as_deref(), ephemeral_ok)
        .map_err(|e| e.to_string())?;
    if ephemeral_ok {
        tracing::warn!(
            "orchestrator durable store at {} has VD_STORE_EPHEMERAL_OK set (a dev/test escape) — recovery \
             survives a restart but NOT a host reboot / tmp reap. Never production.",
            store_path.display()
        );
    }
    // D-6 D-delta sentinel (feature-gated): VD_STORE_TEST_SENTINEL_SEED enables the SIGKILL-mid-fsync
    // scenario — the orchestrator plants a distinct Realm grant whose durable store-key the writer pauses
    // on (pre-fsync) so the crash test can SIGKILL it in a deterministic submitted-but-not-durable window.
    // The pause-key bytes are computed via the ONE barrier encoder (no drift); the marker rides the store path.
    #[cfg(feature = "store-test-hooks")]
    let sentinel = match env.string("VD_STORE_TEST_SENTINEL_SEED") {
        Ok(s) => {
            let seed: u64 = s
                .parse()
                .map_err(|_| format!("VD_STORE_TEST_SENTINEL_SEED is not a u64: {s:?}"))?;
            let key = DirectoryKey::Realm(RealmId::System(seed));
            let prefix = vd_node::saga_runtime::directory_store_key(&key);
            let marker = store_path.with_extension("paused");
            Some((key, prefix, marker))
        }
        Err(_) => None,
    };
    let writer_channel_depth = env.parse_or(
        "VD_STORE_CHANNEL_DEPTH",
        StoreTuning::default().writer_channel_depth,
    )?;
    // Reject 0 LOUD: a 0-depth (rendezvous) channel couples the sim thread to the fsync — the exact
    // off-tick property C2 exists to provide. Never a silent mis-config (audit wf_ed40e95e MEDIUM).
    if writer_channel_depth == 0 {
        return Err(
            "VD_STORE_CHANNEL_DEPTH must be >= 1 — a 0 (rendezvous) channel couples the sim thread to the \
             off-tick fsync, defeating C2. Refusing to boot."
                .into(),
        );
    }
    let store_tuning = StoreTuning {
        writer_channel_depth,
        #[cfg(feature = "store-test-hooks")]
        pause_on_key_prefix: sentinel.as_ref().map(|(_, prefix, _)| prefix.clone()),
        #[cfg(feature = "store-test-hooks")]
        pause_marker_path: sentinel.as_ref().map(|(_, _, marker)| marker.clone()),
        // R-6d4-B4's fault / poll-override hooks are unit-test-only ⇒ never set by the orchestrator bin.
        #[cfg(feature = "store-test-hooks")]
        fail_fsync_on_key_prefix: None,
        #[cfg(feature = "store-test-hooks")]
        wait_poll_override: None,
    };
    // THE LABEL (owner ruling 2026-08-24 Q1 condition 1). Verified BEFORE any family is scanned, so a
    // store from another world, another coordinate unit or another epoch is refused rather than read as
    // records — our encoding is positional, so the wrong shape decodes without an error.
    let store_stamp = vd_bins::durable_stamp(
        &env,
        vd_core::store_stamp::StoreRole::Directory,
        vd_core::EpochId(0),
    )?;
    // THE EXPLICIT WAY FORWARD from a refusal — and the ONLY one. `VD_STORE_ALLOW_GENESIS` deletes the
    // file and starts a new world here; unset (the default) the refusal simply stands. It is named in
    // the refusal's own message, so an operator reading a log has the next step in front of them.
    let allow_genesis = vd_bins::parse_bool_env(&env, "VD_STORE_ALLOW_GENESIS")?;
    // The host that a launched shard binds, and the realm manager's times: a wipe below needs both to end the old world's
    // shards first.
    let launch_store_path = store_path.with_file_name(vd_bins::LAUNCH_STORE_NAME);
    let fork_host: std::net::Ipv4Addr = env.parse_or(
        "VD_RLM_BIND_HOST",
        vd_node::rlm_spawn::SpawnTuning::dev().bind_host,
    )?;
    let demand = vd_bins::parse_bool_env(&env, "VD_DEMAND")?;
    let (rlm, stop_times) = vd_bins::realm_budget(&env, demand, tick_hz)?;
    let old_world = OldWorld {
        workdir: vd_bins::realm_workdir(&launch_store_path),
        host: fork_host,
        times: stop_times,
    };
    let (mut store, durability) = vd_io_prod::store::open_or_wipe(
        &store_path,
        allow_genesis,
        || {
            old_world.end(&[
                vd_bins::launch_rows_of_any_world(&launch_store_path)?,
                vd_bins::launch_rows_of_any_world(&store_path)?,
            ])
        },
        |p| RedbStore::open(p, store_tuning.clone(), store_stamp),
    )
    .inspect_err(|error| old_world.stays(error))?;
    // The Store is now durable. THE DURABLE OUTBOX HAS LANDED, so this line states what is true now,
    // not what was owed: the transport is at-least-once for a source that stays up (R-1..R-5 + M3), and a
    // shard's producer-less flows now survive the shard's own crash through its durable outbox (R-6d —
    // the frame is on disk before it leaves and the next boot re-drives it). The orchestrator keeps its
    // directory store and NO outbox on purpose: every flow it starts is re-driven from that state.
    tracing::info!(
        "orchestrator durable store at {} (redb, off-tick fsync), and NO outbox by design — the \
         orchestrator re-drives its own flows from the directory state it just opened. The mesh \
         transport is at-least-once for a source that stays up (R-1..R-5 + M3), and a shard's \
         producer-less flows survive a shard crash through that shard's durable outbox (R-6d, \
         VD_OUTBOX_PATH).",
        store_path.display()
    );
    // RLM Step 5e: the REAL demand-driven realm spawner, wired LIVE but INERT (`RlmTuning::default()` below
    // ⇒ the reconciler never sweeps ⇒ `spawn_realm` is never called ⇒ boot is byte-identical). It forks real
    // `vd-shard` processes (`ProcLaunchBackend`) driven by the 100%-covered `SpawnCore` kernel. Its launch
    // ledger lives in a SEPARATE `launch.redb` beside the saga WAL — isolating the write-ahead-before-fork
    // durability barrier + decoupling launch fsyncs from the per-tick universe-clock barrier (zero edits to
    // the depth-1 D-6 writer core). 5f arms `RlmTuning` + adds the `--demand` launcher that assembles the
    // COMPLETE shard boot-env; the anchors here are the subset the orchestrator's own env carries (unused
    // while inert — the 5e kill-9 gate builds its own full anchors).
    //
    // ★ The main store holds a second copy of each launch record, written in the tick's own commit (the step 1 plan's
    // §3.116 item 8), so a lost `launch.redb` gives up no running shard.
    vd_io_prod::boot::check_durable_path(&launch_store_path, durable_root.as_deref(), ephemeral_ok)
        .map_err(|e| e.to_string())?;
    // The launch ledger is low-write-rate (one write-ahead + one confirm per spawn), so the default writer
    // channel depth suffices — no need to mirror the saga WAL's tuned depth.
    //
    // RLM 5e-5 kill-9 gate (store-test-hooks, ABSENT from release): `VD_RLM_TEST_LAUNCH_PAUSE` parks the
    // launch.redb writer just before it fsyncs the FIRST batch carrying a launch-intent key (the
    // write-ahead record) and drops a `.paused` marker. A start leaves only when the disk has its record (F8-14b), so
    // the test can SIGKILL in the pre-fork window: no child forks, and the batch is not durable, so rehydrate is clean
    // (no orphan, no F2 id-reuse).
    #[cfg(feature = "store-test-hooks")]
    let launch_tuning = if vd_bins::parse_bool_env(&env, "VD_RLM_TEST_LAUNCH_PAUSE")? {
        StoreTuning {
            pause_on_key_prefix: Some(vd_node::saga_runtime::rlm_launch_prefix()),
            pause_marker_path: Some(launch_store_path.with_extension("paused")),
            ..StoreTuning::default()
        }
    } else {
        StoreTuning::default()
    };
    #[cfg(not(feature = "store-test-hooks"))]
    let launch_tuning = StoreTuning::default();
    let launch_stamp = vd_bins::durable_stamp(
        &env,
        vd_core::store_stamp::StoreRole::LaunchLedger,
        vd_core::EpochId(0),
    )?;
    let (launch_store, launch_durability) = vd_io_prod::store::open_or_wipe(
        &launch_store_path,
        allow_genesis,
        || {
            old_world.end(&[
                vd_bins::launch_rows_of_any_world(&launch_store_path)?,
                store
                    .scan(&vd_node::saga_runtime::rlm_launch_prefix())
                    .into_iter()
                    .map(|(key, row)| (key, row.to_vec()))
                    .collect(),
            ])
        },
        |p| RedbStore::open(p, launch_tuning.clone(), launch_stamp),
    )
    .inspect_err(|error| old_world.stays(error))?;
    // RLM 5f — ARM the reconciler when `--demand` (VD_DEMAND) is set; otherwise the fully-INERT default
    // (byte-identical boot). ONE value selection on `OrchestratorConfig.rlm` (HR3 — not a per-kind fork).
    // `VD_DEMAND` XOR `VD_STATIC_FOREST` fail-loud: an armed sweep would reap the pre-spawned static-forest
    // heads (they have no demand cell), so the two boot modes are mutually exclusive. The times came from
    // `realm_budget` above (`VD_BOOT_TICKS_P99` and its siblings, the gateway reads the same). `validate`
    // rejects a mis-ordered budget LOUD at boot, mirroring `saga.validate()?` above.
    let static_forest = vd_bins::parse_bool_env(&env, "VD_STATIC_FOREST")?;
    if demand & static_forest {
        return Err(
            "VD_DEMAND and VD_STATIC_FOREST are mutually exclusive: an armed demand reconciler \
                    would reap the externally pre-spawned static-forest realm heads"
                .into(),
        );
    }
    rlm.validate().map_err(|e| e.to_string())?;
    // RLM 5f — the env a demand-spawned shard inherits (single-sourced + unit-tested in vd_bins). Each key
    // is carried only if present + non-empty ⇒ byte-identical child env; the set is unused while inert.
    let mut spawn_anchors = vd_bins::spawn_anchors_from_env(&env);
    spawn_anchors.push(("VD_ORCH", local.0.to_string()));
    // THE HAND-OFF BUDGET every shard this orchestrator launches inherits — the source-side half of the
    // arrival shield, single-sourced + unit-tested in `vd_bins`. Inert reconciler ⇒ no key ⇒ the child
    // stays disarmed and boots byte-identically.
    spawn_anchors.extend(vd_bins::handoff_hold_anchor(demand, &rlm, &saga));
    // D-WORLD-2 — the crossing re-drive pair every demand-spawned shard inherits, derived from THIS
    // orchestrator's LIVE saga budget (the same derivation the static launcher runs over the default).
    spawn_anchors.extend(vd_bins::crossing_redrive_env(&saga));
    // The child's VD_PEERS anchors: this orchestrator (self) + the gateway (if booked). The per-realm
    // ANCESTOR closure is computed per-spawn by SpawnCore; only these static anchors are held here.
    // ★ Booked at the address a child can DIAL: in a pod this orchestrator binds every interface, so
    // its children dial the fork host (the pod's IP, the same `VD_RLM_BIND_HOST` the shards bind).
    let mut anchor_peers: Vec<(vd_core::NodeId, std::net::SocketAddr)> = vec![(
        local,
        vd_bins::reachable_at(env.parse("VD_BIND")?, fork_host),
    )];
    if let Some(gw) = env.peer_book("VD_PEERS")?.get(&vd_bins::GATEWAY).copied() {
        anchor_peers.push((vd_bins::GATEWAY, gw));
    }
    let backend = vd_bins::proc_launch::ProcLaunchBackend::new(
        Arc::clone(&control),
        vd_bins::proc_launch::ProcSpawnTuning {
            exe: vd_bins::launched::SHARD_PROGRAM,
            workdir: old_world.workdir,
            host: fork_host,
            stop: stop_times,
            anchors: spawn_anchors,
        },
    )?;
    // ★ F8-14b: the ledger with the one question that the tick may ask its disk: is the last commit written? It fails
    // loud where the ledger's writer died, as the main store's barrier does.
    let launch_store = vd_node::rlm_spawn::LaunchStore::new(
        Box::new(launch_store),
        Box::new(move || launch_durability.all_on_disk()),
    );
    // RLM 5f-4g: the F2 allocator's id base + port band — real operational params (env-overridable, ONE default each =
    // the `dev()` single-host loopback bases). A demand LAUNCHER passes the orchestrator its per-slot band
    // (`VD_RLM_FIRST_PORT` / `VD_RLM_PORT_LIMIT`, derived from the devproto SlotPorts), so the ports of the slot's
    // shards go round inside its own band (F8-15b); unset, the whole-u16-space `dev()` default applies. This is NOT a
    // shard-kind fork — the same knobs configure every orchestrator (HR3). The kill-9 subtests set disjoint bands
    // through these same knobs.
    let dev_tuning = vd_node::rlm_spawn::SpawnTuning::dev();
    let spawn_tuning = vd_node::rlm_spawn::SpawnTuning {
        first_node: env.parse_or("VD_RLM_FIRST_NODE", dev_tuning.first_node)?,
        first_port: env.parse_or("VD_RLM_FIRST_PORT", dev_tuning.first_port)?,
        port_limit: env.parse_or("VD_RLM_PORT_LIMIT", dev_tuning.port_limit)?,
        // ★ THE ADDRESS FORKED SHARDS BIND (foundation slice 5, 2026-09-06): loopback on one host; in
        // a pod, the pod's own IP (`VD_RLM_BIND_HOST` from the downward API), so the gateway pod
        // reaches a forked shard at `<pod ip>:<band port>`. Not a shard-kind fork: every
        // orchestrator reads the same key (HR3).
        bind_host: fork_host,
    };
    // `SpawnCore::new` == rehydrate (recover + adopt the launch.redb survivors). RLM 5e-5 D6 CONTROL
    // (store-test-hooks): `VD_RLM_TEST_REHYDRATE_DISABLE` rebuilds via `water_only` — cursors only, NO adopt —
    // so a re-issued spawn DOUBLE-spawns a survivor, the falsifiable twin proving rehydrate/adopt is
    // load-bearing. Release builds have exactly ONE construction path (byte-identical).
    #[cfg(feature = "store-test-hooks")]
    let spawn_core = if vd_bins::parse_bool_env(&env, "VD_RLM_TEST_REHYDRATE_DISABLE")? {
        vd_node::rlm_spawn::SpawnCore::water_only(
            launch_store,
            &mut store,
            backend,
            spawn_tuning,
            anchor_peers,
        )
    } else {
        vd_node::rlm_spawn::SpawnCore::new(
            launch_store,
            &mut store,
            backend,
            spawn_tuning,
            anchor_peers,
        )
    };
    #[cfg(not(feature = "store-test-hooks"))]
    let spawn_core = vd_node::rlm_spawn::SpawnCore::new(
        launch_store,
        &mut store,
        backend,
        spawn_tuning,
        anchor_peers,
    );
    // RLM 5e-5 (store-test-hooks): ORDER ONE real spawn over launch.redb at boot — the reconciler is inert,
    // so the kill-9 gate needs this hook to produce a killable launch. The first ticks write its record and start it
    // (F8-14b). Idempotent by `coord.path()` (a rehydrated survivor already in the live set is NOT re-spawned — the
    // crash-recovery guard, in the flesh).
    #[cfg(feature = "store-test-hooks")]
    if let Some(hex) = env
        .string("VD_RLM_TEST_SPAWN_COORD")
        .ok()
        .filter(|v| !v.is_empty())
    {
        use vd_sim::io::RealmSpawner;
        let path = vd_core::realm_path::RealmPath::from_env_string(&hex)
            .map_err(|e| format!("VD_RLM_TEST_SPAWN_COORD: {e:?}"))?;
        let coord = vd_core::realm_coord::RealmCoord::from_path(path)
            .ok_or("VD_RLM_TEST_SPAWN_COORD: empty realm path")?;
        if !spawn_core.launch_ledger_seed().contains_key(coord.path()) {
            spawn_core
                .spawn_realm(&coord, UniverseTick(0))
                .map_err(|e| format!("RLM boot spawn: {e:?}"))?;
        }
    }
    // RLM Step 5e: project the recovered launch set (rehydrated from launch.redb) into the reconciler's
    // crash-recovery SEED — computed on the CONCRETE SpawnCore before it is boxed as a `dyn RealmSpawner`,
    // so a rebuilt orchestrator's first sweep does not re-spawn a survivor. EMPTY at genesis (byte-identical).
    let launch_seed = spawn_core.launch_ledger_seed();
    let realm_spawner: Box<dyn vd_sim::io::RealmSpawner + Send + Sync> = Box::new(spawn_core);
    register_orchestrator_with_store(
        world,
        schedule,
        &OrchestratorConfig {
            epoch: vd_core::EpochId(env.parse("VD_EPOCH")?),
            reserve_chunk: env.parse("VD_RESERVE_CHUNK")?,
            clock_peers: env.node_list("VD_CLOCK_PEERS")?,
            directory,
            saga,
            liveness,
            // Track R / 1d.2: the D-37 capability roster from VD_ROSTER (parsed by the EXISTING
            // `EnvConfig::node_list`), each an empty/stub `ShardProfile`. Since the Stage-C fix the
            // roster is a CAPABILITY CHECK only — the re-home target itself is the live directory
            // owner of the stashed pose's realm (`select_rehome_target`), never a roster pick, so an
            // absent VD_ROSTER no longer changes who is chosen (a node without a profile is accepted
            // on the strength of hosting the realm). SCOPE (M-2): this local playground is 2-shard;
            // the N-entry k3d roster is ledgered to cloud #123 in DEFERRED.md.
            roster: {
                let mut roster = std::collections::BTreeMap::new();
                for node in env.node_list("VD_ROSTER").unwrap_or_default() {
                    roster.insert(
                        node,
                        vd_sim::capability::ShardProfile::build(
                            vd_sim::capability::CapRequest::default(),
                        )
                        .expect("the empty ShardProfile is coherent"),
                    );
                }
                roster
            },
            rlm,
        },
        Box::new(store),
        // RLM Step 5e: the REAL `SpawnCore<ProcLaunchBackend>` built above (was a placeholder `MemSpawner`).
        // INERT unless `VD_DEMAND` armed `rlm` above (5f) — with it unset the reconciler never sweeps.
        realm_spawner,
        launch_seed,
    );

    // The admin endpoint, served off-thread. ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (d)): the sim thread
    // builds the snapshot only after a reader asks (it wrote two strings for each key of the directory after EACH
    // tick).
    let cell = Arc::new(vd_io_prod::admin::AskedSnapshot::new(
        vd_io_prod::admin::SNAPSHOT_ASK_WAIT,
    ));
    let admin_addr: std::net::SocketAddr = env.parse("VD_ADMIN_ADDR")?;
    let served = Arc::clone(&cell);
    // R-4d M4: the live mesh-metrics source shares the retained MeshControl.
    let metrics = Arc::new(MeshMetrics(Arc::clone(&control)));
    // RLM RG-4: the ONE shared bind+serve helper (was an inline runtime.spawn + a private `Published`), so the
    // gateway (RG-4a5) and the orchestrator serve through the identical `SnapshotSource` contract.
    vd_bins::spawn_admin_server(runtime.handle(), admin_addr, served, metrics);

    // PERSIST-BEFORE-EFFECT (Slice D parked-flush): split each tick into run_schedule (stages + submits
    // this tick's durable batch via the group-commit barrier) and flush_outbox (sends the tick's egress),
    // and DEFER the outbox by one tick — flush tick T's sends only after batch T is durable. The off-tick
    // writer ~always finishes within one tick at 50Hz, so the deferred flush waits on an already-durable
    // batch (the wait IS the disk-stall back-pressure, and fails LOUD if the writer died — a refusal is
    // never a loss). No effect ever leaves the orchestrator before the state authorizing it is durable.
    //
    // WHY gating on `last_submitted()` is correct (and stays correct under the owed idle-fsync-skip,
    // DEFERRED.md D-6 #2 — holistic audit `wf_ed40e95e`): every flushed effect depends on a PAST-or-same-tick
    // commit, and a same-tick state change STAGES a durable delta (the directory dirty-set / saga pending_writes)
    // ⇒ is submitted ⇒ reflected in `last_submitted`; a past commit is ≤ `last_submitted` by definition. So
    // `last_submitted()` at flush time ALWAYS covers the flushed tick's effect-state. Today the barrier also
    // stages the Clock key every tick, so `last_submitted` advances every tick — but even if a future write-amp
    // pass skips that on a FULLY IDLE tick, an idle tick has no state-dependent egress (only loss-tolerant
    // ClockSync, gated on the durable clock CEILING), so the gate holds. SHUTDOWN (cloud-ready k3d Slice 1):
    // the loop is now `while !shutdown` — on SIGTERM/SIGINT it BREAKS and runs the graceful drain below (flush
    // the final parked outbox + return → `RedbStore::Drop` joins the off-tick writer for a final fsync). A
    // HARD kill (SIGKILL / OOM / the SIGKILL escalation after the grace) still skips the drain, and that path
    // stays recovery-covered: rehydrate restores the last durable state + the Slice-2a producer re-drives
    // every saga command idempotently (all egress today is re-driven saga commands + loss-tolerant ClockSync;
    // a future RELIABLE non-re-driven effect would extend the drain's final-flush, the seam is already here).
    let mut pacer = TickPacer::new(tick_hz); // R-4c hoisted VD_TICK_HZ (also feeds validate_against)
    let mut parked: Option<(TickPrologue, u64)> = None;
    #[cfg(feature = "store-test-hooks")]
    let mut sentinel_injected = false;
    // Cloud-ready k3d Slice 3: the k8s probe surface (a SEPARATE port from the topology-rich /admin+/metrics).
    // Orchestrator readiness = its OWN serving capability (`orch_ready(true)` from the first tick), NOT the
    // whole-cluster `cluster_bootstrapped()` latch — which would deadlock a cold-start orchestrator (a shard
    // must dial IT to register) and stay Ready forever after every shard died. S4 note: the orchestrator's mesh
    // Service must be headless / publishNotReadyAddresses so a shard can dial it before the cluster is warm.
    let health = vd_io_prod::probe::new_health_cell();
    let shutdown_linger = vd_bins::resolve_shutdown_linger(&env)?;
    if let Some((probe_addr, probe_tuning)) = vd_bins::resolve_probe(&env)? {
        vd_bins::spawn_probe_server(
            runtime.handle(),
            probe_addr,
            Arc::new(vd_io_prod::probe::PublishedHealth::new(
                Arc::clone(&health),
                probe_tuning.stall_deadline(tick_hz),
            )),
            // the orchestrator carries no incarnation cookie (RLM 5c: /whoami is realm-shard-only).
            None,
        );
    }
    // Slice 1: SIGTERM/SIGINT flips this flag; the loop breaks to run the graceful drain below. The
    // with-health variant ALSO de-routes (/readyz 503) on the shutdown edge + marks `draining` so /healthz
    // stays LIVE through the final-fsync park (never a kubelet SIGKILL mid-write).
    let shutdown =
        vd_bins::install_shutdown_flag_with_health(runtime.handle(), Arc::clone(&health));
    // Cloud reschedule re-plumb: the peer-addr auto-resolver (production caller of update_peer_addr) — spawned
    // iff VD_PEER_HOSTS is set (cloud deploy), a no-op in-process. The orchestrator INITIATES to shards (realm
    // grants), so it must re-plumb a rescheduled shard's new IP. Shares the tick loop's shutdown flag + the
    // retained-for-/metrics `control` Arc.
    vd_bins::spawn_peer_resolver_if_configured(
        &env,
        runtime.handle(),
        Arc::clone(&control),
        Arc::clone(&shutdown),
    )?;
    {
        let (world, schedule) = node.parts_mut();
        vd_bins::order_record::write_if_asked("orchestrator", world, schedule);
    }
    while !shutdown.load(std::sync::atomic::Ordering::Relaxed) {
        // Flush the PREVIOUS tick's outbox now that its batch is durable. The world outbox still holds only
        // that tick's sends (this runs before the next run_schedule refills it), so the defer is exact.
        if let Some((prologue, seq)) = parked.take() {
            durability.wait_durable_through(seq);
            let _ = node.flush_outbox(prologue);
        }
        // D-delta: inject the sentinel grant ONCE, the first tick a shard's realm (grant A) is already in
        // the directory — i.e. in a PRIOR tick's batch, so by block-on-prior A is durable BEFORE this tick's
        // sentinel batch (B) is even submitted. The next run_schedule stages B; the writer pauses pre-fsync.
        #[cfg(feature = "store-test-hooks")]
        if let Some((key, _, _)) = sentinel.as_ref()
            && !sentinel_injected
        {
            let mut dir = node.world_mut().resource_mut::<DirectoryRes>();
            let a_durable = dir.0.entries().any(|(k, r)| {
                matches!(k, DirectoryKey::Realm(_)) && matches!(r.authority, AuthorityRef::Shard(_))
            });
            if a_durable {
                dir.0
                    .grant(*key, AuthorityRef::Shard(SHARD), Fence(1), UniverseTick(0));
                sentinel_injected = true;
                // ★ The next tick waits for the paused writer for ever, so it answers no reader. The view of this tick
                // is the last one, and the crash test reads both grants from it (since F8-9 a view is built on an ask
                // only).
                cell.ask();
            }
        }
        // Advance: run this tick's schedule (commit() submits this tick's batch); park its seq for next tick.
        let prologue = node.run_schedule();
        parked = Some((prologue, durability.last_submitted()));
        if cell.take_ask() {
            cell.publish(admin_snapshot(
                node.world_mut(),
                vd_bins::world_generation(),
            ));
        }
        // S3: publish the liveness heartbeat + readiness (orchestrator = own-serving, always ready once
        // ticking). `publish_tick` preserves `draining` so a post-SIGTERM tick cannot re-route.
        vd_io_prod::probe::publish_tick(&health, node.tick().0, vd_node::health::orch_ready(true));
        let _ = pacer.wait();
    }
    // S3 drain LINGER (default 0): the shutdown edge already set /readyz=503; linger in Terminating so k8s
    // de-routes + in-flight admin/mesh work settles before the final flush + exit (/healthz stays LIVE).
    std::thread::sleep(shutdown_linger);
    // GRACEFUL DRAIN (Slice 1): the loop broke on SIGTERM/SIGINT. Flush the FINAL parked outbox — wait for
    // its batch to be durable, then send it. Best-effort: this egress is re-driven saga commands +
    // loss-tolerant ClockSync, so an unsent frame is recovery-covered on the peer's next need, but flushing
    // it here cuts the successor's re-drive work. Then RETURN: dropping `node` drops the boxed `RedbStore`,
    // whose `Drop` drains the writer channel + JOINS the off-tick writer thread (a final fsync) — so the
    // durable directory / saga WAL / clock ceiling are consistent on disk before exit. `runtime` (declared
    // earlier) drops AFTER `node`, tearing down the mesh + admin tasks last. This makes a routine
    // rolling-deploy / pod-stop a clean flush-and-exit instead of a hard SIGKILL crash-path.
    if let Some((prologue, seq)) = parked.take() {
        durability.wait_durable_through(seq);
        let _ = node.flush_outbox(prologue);
    }
    tracing::info!("orchestrator drained on shutdown signal — flushed store, exiting cleanly");
    Ok(())
}
