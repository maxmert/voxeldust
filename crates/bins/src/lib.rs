//! `vd-bins` library — the SINGLE SOURCE OF TRUTH for standing up a local cluster
//! of the node binaries, shared by the `vd-devcluster` launcher AND the
//! `process_parity` real-binary test. Without this shared module the two would
//! hand-duplicate the `VD_*` env contract (the dev-cluster keys + the optional prod-only R-6a durable-
//! incarnation keys `VD_BOOT_STATE_DIR`/`VD_BOOT_DURABLE_ROOT`/`VD_BOOT_STATE_EPHEMERAL_OK`), the 14 operational params, the
//! node roster, the dev auth identity, the peer-book formatter, and the child
//! teardown — and silently DRIFT (the parity gate would stay green while the
//! agent's cluster shipped half-configured). Everything that defines "what a dev
//! cluster IS" lives here, once.
//!
//! This is Tier-B (process glue): exercised by the process-tier parity + smoke
//! tests, not the coverage gate.

// ★ THE AIR'S STANDS OVER A DRY SEA FLOOR (ruling B25; gate G-AIR-UNDER): the nearest deep, lit floor
// and a stand's facing back toward the coast, read by the stand example and the gate alike.
pub mod air;
pub mod air_stand;
// ★ AN ARTIFACT AS A PLAIN FILE, FOR THE BENCHES (ruling B10 item 2): one reader and one writer, so
// the washboard bench's variant artifact is the shoreline bench's input.
pub mod artifact_boot;
pub mod artifact_file;
pub mod artifact_source;
pub mod artifact_store;
pub mod artifact_worker;
pub mod asset_forms;
pub mod body_ground;
pub mod body_start;
pub mod disk_cache;
pub mod fine_source;
pub mod ground;
pub mod lowland_fill;
// ★ THE PLANET'S LIVE WEATHER (ruling B147): the storm list behind the sim's weather seam, its secret epoch in the realm store.
pub mod weather_source;
// ★ THE SOLVE'S CLASS (ruling B91): a solve thread lowers its own scheduling class below the tick and the window.
pub mod thread_class;
// ★ THE ORDER RECORD'S WRITER (the move to Bevy 0.20, UP3): each server binary's built schedule, under VD_ORDER_RECORD.
pub mod order_record;
// ★ THE DRAINAGE GATES, ONE COPY (plan step 1, ruling B6): G-HACK, G-BREACH, the spill census and
// the three stands, read by the R1 bench, the drain census and the shipped-ground instrument alike.
pub mod drainage_gates;
// ★ THE GRID'S SCRATCHES, AS NUMBERS (ruling B2 step 3; gate G-GRID): the cone, the rotation and
// the long-axis histogram that measure what the square grid does to a river and to a lake.
pub mod grid_bias;
// ★ THE FILE OF A LAUNCHED SHARD (F8-14b, ruling PH83): its lock says that the shard runs, and the shard writes its number and
// "closing" into it.
pub mod launched;
pub mod proc_launch;
// ★ THE WASHBOARD'S TWO CURES, AS A WHAT-IF (ruling B10 item 2): the seeded spread of the drain
// direction (Rho8) and the two-neighbour split (D∞) over a routed state, and the slope-facing reading
// that sees a 45° washboard in the ground itself.
pub mod router_variants;
// ★ THE SHORE'S GEOMETRY, AS NUMBERS (plan step 1, ruling B6; the owner: "shores are squared like
// teeth"): the shipped column with its ground base, the zero contour, the window bearings and the
// flat null. The shore law and its bench left with ruling B22 (2026-09-28); the column is now the
// plain ground.
pub mod shore_geometry;
// ★ THE SHORE'S SHAPE, AS NUMBERS (survey §1.6–§2.3): the divider, the four-fold moment, the lakes'
// loops and the synthetic controls whose answers are known before they read our shore.
pub mod shore_shape;
// ★ THE SKYLINE MARCH AND ITS BREAK RULE, ONCE (01 §6.1; 11 §3; ruling B6 item 2): M1b's four
// stations and the reference stand read one rule, so our number and the reference's are one
// instrument.
pub mod skyline;
// ★ EARTH AS A MEASURING STICK ON THE HOME PLANET'S GRID (rulings B36 item 7, B79 Q1, B99 step 1): the relief, the
// rain and the wind readers and the one binning rule the Earth benches share; the data stays outside the repo.
pub mod earth;
// ★ THE ONE COPY OF THE BELTS' LAW FOR THE BENCHES (ruling B60 item 3: the second cliff's cause): the wedge by the
// node's crust and the Andean coast, switched in the copy only; the game's law is untouched.
pub mod belts_copy;
// ★ THE ONE COPY OF THE INITIAL LAND FOR THE BENCHES (ruling B58 item 2: the stepped coasts' cause): the cell's
// mean of the plate terms, switched in the copy only; the game's land is untouched.
pub mod land_copy;
// ★ THE ONE COPY OF THE MACRO SOLVE FOR THE BENCHES (rulings B10, B37, B38): the routing variants and the belts'
// laws, switched in the copy only; the game's solve is untouched.
pub mod solve_copy;
// ★ THE HOME PLANET SOLVED IN THE GATE'S OWN PROCESS (ruling B19 item 2): the solved ground the
// moving-eye gate and the picture gate seat their stands on, and the dry stand under the gate's star.
pub mod solved;
// ★ THE PINNED STANDS OF THE GROUND STEP (ruling B36 item 8; the design §2.2): the places every phase measures,
// chosen once by `examples/stands_rule.rs` and never moved; and THE RELIEF RULE, one copy for the world's bodies
// and for Earth's real heights (`examples/earth_relief.rs`, bench M0-4).
pub mod stands;

// The dev-control-only helpers (Tier-B process-gate glue): `flight` is the ONE pilot every cluster
// gate flies (rendezvous-and-park + label-asserted crossing legs); `scene_camera` reconstructs the
// client's live capture camera for the GPU pixel gates. Both lean on `vd-client-harness`, which is
// an optional dep enabled by the `dev-control` feature.
#[cfg(feature = "dev-control")]
pub mod flight;
pub mod memory;
#[cfg(feature = "dev-control")]
pub mod scene_camera;
// The Slice-D pixel-gate instrument (window lane §2.8/§2.11): the straddled capture, the pilot
// camera reconstruction and the drawn-footprint reading the three acceptance gates share.
#[cfg(feature = "dev-control")]
pub mod pixel;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

use ed25519_dalek::SigningKey;
use vd_core::NodeId;
use vd_devproto::{DevRequest, DevResponse, SlotPorts, WORKTREE_SLOT_CEILING};
use vd_io_prod::runtime::hex32_encode;
use vd_io_prod::runtime::{ConfigError, EnvConfig};
use vd_sim::rlm::ClockBounds;

// ---- graceful shutdown (cloud-ready k3d, Slice 1) ----------------------------

/// Install a SHUTDOWN flag flipped on SIGTERM (the signal k8s sends on pod-stop/rolling-deploy, BEFORE
/// its SIGKILL escalation after `terminationGracePeriodSeconds`) or SIGINT (dev Ctrl-C). The three server
/// bins' synchronous tick loops poll this flag each iteration and BREAK to run their graceful drain — so a
/// routine pod-stop stops being a hard SIGKILL crash-path (every restart re-hydrating from the durable
/// store) and becomes a clean flush → fsync → exit. Spawns ONE task on the node's EXISTING tokio runtime
/// (no new thread, no new dependency — tokio's `signal` rides `features = ["full"]`). Returns the flag the
/// loop polls; the caller runs the drain AFTER the loop (see each bin). If the SIGTERM handler cannot be
/// installed (unreachable on the unix deploy/dev targets) it degrades to Ctrl-C only — never a hard failure.
#[must_use]
pub fn install_shutdown_flag(
    runtime: &tokio::runtime::Handle,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let flag = Arc::new(AtomicBool::new(false));
    let set = Arc::clone(&flag);
    spawn_signal_watcher(runtime, move || set.store(true, Ordering::Relaxed));
    flag
}

/// [`install_shutdown_flag`] + the S3 readiness DE-ROUTE. On the SIGTERM edge the SAME signal task, BEFORE it
/// sets the flag, publishes NotReady+draining into the shared health cell (`probe::publish_draining`): `/readyz`
/// goes 503 the instant SIGTERM arrives — the loop-head `!shutdown` check would otherwise SKIP the in-body
/// health publish on the exit tick, keeping the pod Ready through termination — and `draining` keeps `/healthz`
/// LIVE through the graceful final-fsync park (never a kubelet SIGKILL mid-write). The tick loop still polls the
/// returned flag; `publish_tick` preserves `draining`, so it cannot un-drain in the one-tick race.
#[must_use]
pub fn install_shutdown_flag_with_health(
    runtime: &tokio::runtime::Handle,
    health: vd_io_prod::probe::HealthCell,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    install_shutdown_flag_and_say(runtime, health, || {})
}

/// [`install_shutdown_flag_with_health`] for a program that SAYS its stop to somebody (F8-14b: a launched shard writes
/// "closing" into its own file). `say` runs first, on the signal's own task: a main loop that is in the middle of a long
/// tick does not delay it.
#[must_use]
pub fn install_shutdown_flag_and_say(
    runtime: &tokio::runtime::Handle,
    health: vd_io_prod::probe::HealthCell,
    say: impl FnOnce() + Send + 'static,
) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    let flag = Arc::new(AtomicBool::new(false));
    let set = Arc::clone(&flag);
    spawn_signal_watcher(runtime, move || {
        say();
        vd_io_prod::probe::publish_draining(&health);
        set.store(true, Ordering::Relaxed);
    });
    flag
}

/// Spawn ONE task on the node's existing tokio runtime that awaits SIGTERM (the k8s pod-stop signal) or SIGINT
/// (dev Ctrl-C) and runs `on_signal` once. If the SIGTERM handler cannot be installed (not the unix
/// deploy/dev target) it degrades to Ctrl-C only — never a hard failure. Shared by the two shutdown installers.
fn spawn_signal_watcher(
    runtime: &tokio::runtime::Handle,
    on_signal: impl FnOnce() + Send + 'static,
) {
    runtime.spawn(async move {
        let ctrl_c = tokio::signal::ctrl_c();
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = term.recv() => {}
                    _ = ctrl_c => {}
                }
            }
            // SIGTERM handler unavailable (not the unix deploy/dev path) — still honour Ctrl-C.
            Err(_) => {
                let _ = ctrl_c.await;
            }
        }
        on_signal();
    });
}

/// S3: spawn the k8s probe HTTP server (`/healthz` + `/readyz`) on the node's existing tokio runtime — the
/// sibling of [`install_shutdown_flag`], byte-identical to the orchestrator's admin spawn. Body-light,
/// unauthenticated (a kubelet `httpGet` presents no token; access is NetworkPolicy-gated in S4). Binds a plain
/// `TcpListener` + `axum::serve(probe_router(source))`; a bind failure is fatal (a probe-less pod would be
/// silently un-restartable / never-Ready in k8s).
/// `cookie` (RLM 5c) is `Some` ONLY on a spawned realm shard (its `VD_INCARNATION_COOKIE`) — it mounts
/// the `/whoami` echo the realm spawner's pid-reuse guard reads (Step 5e); the orchestrator + gateway pass
/// `None` (bare-status routes only).
pub fn spawn_probe_server(
    runtime: &tokio::runtime::Handle,
    addr: SocketAddr,
    source: std::sync::Arc<dyn vd_io_prod::probe::HealthSource>,
    cookie: Option<String>,
) {
    runtime.spawn(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .unwrap_or_else(|e| panic!("probe server failed to bind {addr}: {e}"));
        axum::serve(listener, vd_io_prod::probe::probe_router(source, cookie))
            .await
            .expect("probe server");
    });
}

/// RLM RG-4: spawn the read-only admin HTTP endpoint (`/admin/snapshot` + `/metrics`) on `addr` — the orchestrator's +
/// gateway's 2am `curl`. Mirrors [`spawn_probe_server`]: a detached task that binds then serves forever, and a bind
/// failure is a LOUD panic (a mis-set `VD_ADMIN_ADDR` must not boot silently un-observable). ONE helper both bins call
/// — the `snapshot` source is a cell that the sim thread fills (the gateway's after every tick; ★ F8-9, ruling PH82:
/// the orchestrator's only after a reader asks), so a `curl` never touches the sim thread, and `metrics` is a pure
/// atomic load off the live mesh.
pub fn spawn_admin_server(
    runtime: &tokio::runtime::Handle,
    addr: SocketAddr,
    snapshot: std::sync::Arc<dyn vd_io_prod::admin::SnapshotSource>,
    metrics: std::sync::Arc<dyn vd_io_prod::admin::MetricsSource>,
) {
    runtime.spawn(async move {
        let listener = tokio::net::TcpListener::bind(addr)
            .await
            .unwrap_or_else(|e| panic!("admin server failed to bind {addr}: {e}"));
        axum::serve(listener, vd_io_prod::admin::admin_router(snapshot, metrics))
            .await
            .expect("admin server");
    });
}

// ---- node roster -------------------------------------------------------------

/// The fixed P1 node identities. ONE definition for the launcher + parity test.
pub const ORCH: NodeId = NodeId(1);
pub const GATEWAY: NodeId = NodeId(2);
pub const SHARD: NodeId = NodeId(3);
/// The SIBLING-star realm-shard ([`WorldRoster::sibling`] — the galaxy's lowest-seed ring sibling of
/// the home system) — a [`ClusterShape::Chain`] `up`'s sixth node. Matches the harness `DEST`
/// (`tests/src/lib.rs`). HR3: this is a `NodeId` in a SET, never a shard KIND — adding it is a roster
/// extension, never a code branch on a shard kind.
///
/// SCOPE (M-2): a fixed handful of extra shards for the LOCAL process clusters. The N-shard k3d
/// roster generalization (a `Vec` of shard ids/addrs, N-entry rosters) is ledgered as a separate
/// cloud (#123) slice in `docs/design/DEFERRED.md`.
pub const SHARD_B: NodeId = NodeId(4);
/// The GALAXY between-space shard ([`WorldRoster::galaxy`] — the home region's PARENT). It OWNS the
/// star systems as its CHILDREN, so every inter-system crossing routes THROUGH it (leave the home
/// system → land in the galaxy → the galaxy shard detects the entry into the next system), and
/// authority can REST in the between-space so a multi-hop dot is NEVER orphaned. Spawned by a
/// [`ClusterShape::Dual`] or [`Chain`](ClusterShape::Chain) `up`. HR3: one more `NodeId` in a SET,
/// never a shard KIND.
pub const GALAXY: NodeId = NodeId(5);

/// NODE-PER-REALM (task #149): the INNER-planet realm-shard ([`WorldRoster::inner`] — the home
/// system's smallest-sma mover) on its OWN node, so a flight into its SOI is a CROSS-NODE saga, not a
/// co-hosted local relabel. Present only in a [`ClusterShape::Chain`] `up`. HR3: one more `NodeId` in
/// the roster, never a shard KIND.
pub const PLANET_SHARD: NodeId = NodeId(6);
/// RESERVED (unused): the Station realm-shard slot. THE world generates no Station — stations are
/// player-built, so no seed emits one (D-WORLD-1) — but the node id and its `ClusterAddrs` /
/// `DevPortScheme` slots stay reserved, so the leg returns as a roster extension when the
/// block/station slice grows THE world, never as a Tier-A port renumbering.
pub const STATION_A_SHARD: NodeId = NodeId(7);
/// RESERVED (unused): the Area realm-shard slot — see [`STATION_A_SHARD`].
pub const AREA_A_SHARD: NodeId = NodeId(8);

/// The GALAXY realm seed — must match `vd_core::worldgen`'s Galaxy (`System(1)`, the between-systems
/// space) and the harness `GALAXY_SEED`. The galaxy shard hosts `RealmId::System(GALAXY_SEED)`.
pub const GALAXY_SEED: u64 = 1;

/// RLM RG-4 — the deterministic port band a [`Demand`](ClusterShape::Demand) cluster mints its
/// demand-spawned shards' QUIC + probe + admin ports from (`VD_RLM_FIRST_PORT`/`VD_RLM_PORT_LIMIT`). The
/// spawner mints ports deterministically off `first_port` (the k-th spawn's probe = `first_port + 2k + 1`)
/// for crash-recovery determinism, so it needs a FIXED band, not OS-assigned ports. Chosen BESIDE the
/// `rlm_kill9` bands (42000–45000 and 46000–48000) so the two process-tier test binaries never collide when run in parallel.
pub const RLM_DEMAND_FIRST_PORT: u32 = 45_000;
/// The exclusive upper bound of [`RLM_DEMAND_FIRST_PORT`]'s band (1000 ports ⇒ ~500 demand shards).
pub const RLM_DEMAND_PORT_LIMIT: u32 = 46_000;

/// The TOPOLOGY shape of a dev cluster — how many stub shards it spawns. A DATA value the shared env
/// builders fan out on (booking extra peers / rosters), NOT a shard-kind match in a feature (HR3): every
/// spawned shard runs the SAME `vd-shard` binary; the shape only says which node ids are in the roster.
/// Every static shape pre-books realms OF THE WORLD, derived through [`world_roster`] — the retired
/// `Triple`/`Forest` shapes named realms THE world does not contain (`System(8)`, `Planet(7)`,
/// `Station(7)`, `Area(7)`), so their extra shards died at boot and their gates pinned green on
/// clusters that never stood (D-WORLD-8).
///
/// - [`Single`](ClusterShape::Single): orchestrator + gateway + the home shard (the base `up`) —
///   login/snapshot/boot guards/render+parity smokes AND the shipped cloud topology
///   (`deploy/k3d/50-shard.yaml`).
/// - [`Dual`](ClusterShape::Dual): + the [`GALAXY`] shard hosting the home region's PARENT — the
///   one-hop autonomous crossing over THE world's own home shell (raw protocol, zero navigation).
/// - [`Chain`](ClusterShape::Chain): + [`GALAXY`], the [`PLANET_SHARD`] inner planet, and the
///   [`SHARD_B`] sibling star — down, up, out, and sideways-through-the-parent, each realm its OWN
///   node so every re-home is a uniform CROSS-NODE saga (no `VD_HELD_REALMS` co-hosting; the
///   source==dest degenerate case never arises).
/// - [`Demand`](ClusterShape::Demand): RLM RG-4 — orchestrator + gateway ONLY, with NO shard pre-booked. The
///   ONLY way a player reaches a world is the armed demand reconciler spinning one up on the fly at login
///   (`VD_DEMAND=1`, mutually exclusive with the static forest). No book names that just-spawned shard: it
///   greets the gateway (RG-0..3), and the gateway asks the orchestrator for its address. This is the shape the
///   demand-login e2e (`crates/bins/tests/rlm_demand_login.rs`) stands up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClusterShape {
    Single,
    Dual,
    Chain,
    Demand,
}

/// ONE extra realm-shard beyond the base orchestrator+gateway+home trio: its roster [`NodeId`], the
/// [`RealmId`](vd_core::pose::RealmId) it SINGLY hosts, and its QUIC + probe bind. The shape's fan-out
/// ([`realm_shards`]) returns these as DATA the env builders + the launcher iterate — never a
/// shard-KIND branch (HR3). Each carries its realm so the shard bin can boot the right realm KIND
/// (`VD_REALM_KIND`), not just a `System(seed)`.
#[derive(Clone, Copy, Debug)]
pub struct RealmShard {
    pub node: NodeId,
    pub realm: vd_core::pose::RealmId,
    pub quic: SocketAddr,
    pub probe: SocketAddr,
}

impl ClusterShape {
    /// RLM RG-4: is this the DEMAND shape (orchestrator + gateway only, the reconciler armed, NO static
    /// shard)? The `*_env` builders fan out on this to emit `VD_DEMAND` + drop `VD_STATIC_FOREST`/the booked
    /// shard — data, not a shard-KIND branch. `false` for every static shape (byte-identical).
    #[must_use]
    pub fn is_demand(self) -> bool {
        matches!(self, ClusterShape::Demand)
    }
}

/// The realms a shape pre-books BEYOND the always-present home realm, in spawn order — the ONE
/// fan-out both [`roster_realms`] and [`realm_shards`] read, so the realm list and the shard list can
/// never disagree. Every entry comes off [`world_roster`], the only place allowed to name a realm.
fn extra_roster_realms(shape: ClusterShape, roster: &WorldRoster) -> Vec<vd_core::pose::RealmId> {
    match shape {
        ClusterShape::Single | ClusterShape::Demand => Vec::new(),
        ClusterShape::Dual => vec![roster.galaxy],
        ClusterShape::Chain => vec![roster.galaxy, roster.inner, roster.sibling],
    }
}

/// EVERY realm a static `shape` pre-books (home first, then the extras in spawn order) — the
/// readiness roster: `up` returns 0 only once `AdminSnapshot::realms_present` holds over exactly this
/// list, so a crossing can never resolve an ungranted head. [`Demand`](ClusterShape::Demand)
/// pre-books NOTHING (its worlds spin up on login/AoI demand), so its list is EMPTY. Addr-free by
/// design (J5): enumerating realms must not require inventing placeholder addresses.
#[must_use]
pub fn roster_realms(shape: ClusterShape, p: &DevClusterParams) -> Vec<vd_core::pose::RealmId> {
    if shape.is_demand() {
        return Vec::new();
    }
    let roster = world_roster(p);
    let mut realms = vec![roster.home];
    realms.extend(extra_roster_realms(shape, &roster));
    realms
}

/// The single-realm shards `shape` stands up BEYOND the base orchestrator + gateway + home shard —
/// each extra roster realm zipped onto its fixed node/port slot ([`GALAXY`], [`PLANET_SHARD`],
/// [`SHARD_B`], in roster order). ONE data fan-out for the env builders and the launcher: Single and
/// Demand spawn none, Dual spawns the galaxy, Chain the galaxy + inner planet + sibling star. The
/// home shard is NOT listed (it is the always-present base).
#[must_use]
pub fn realm_shards(
    shape: ClusterShape,
    a: &ClusterAddrs,
    p: &DevClusterParams,
) -> Vec<RealmShard> {
    if shape.is_demand() || shape == ClusterShape::Single {
        return Vec::new(); // no world derivation on the shapes that book no extra shard
    }
    let roster = world_roster(p);
    let slots: [(NodeId, SocketAddr, SocketAddr); 3] = [
        (GALAXY, a.galaxy, a.galaxy_probe),
        (PLANET_SHARD, a.planet, a.planet_probe),
        (SHARD_B, a.shard_b, a.shard_b_probe),
    ];
    extra_roster_realms(shape, &roster)
        .into_iter()
        .zip(slots)
        .map(|(realm, (node, quic, probe))| RealmShard {
            node,
            realm,
            quic,
            probe,
        })
        .collect()
}

// ---- dev auth identity -------------------------------------------------------

/// DEV-ONLY Ed25519 login seed for the localhost cluster. The gateway boots with
/// its verifying key; clients mint logins with the seed. NEVER a production
/// secret — a fixed dev constant so the identity is reproducible. (Structurally
/// fencing it behind a dev/test compile guard is tracked for the prod-build phase.)
pub const DEV_AUTH_SEED: [u8; 32] = [0x42; 32];

/// THE LOG LEVEL EVERY NODE BOOTS AT — `RUST_LOG` when the operator sets one, [`DEFAULT_LOG_FILTER`]
/// otherwise.
///
/// One function, called by every binary, because it was five copies of the same literal. A hardcoded
/// filter also meant any diagnostic added to chase a live defect had to be shipped at `info` or never
/// seen, which is how a debugging line ends up permanently in a hot path.
pub fn init_tracing() {
    tracing_subscriber::fmt()
        .with_env_filter(
            std::env::var("RUST_LOG").unwrap_or_else(|_| DEFAULT_LOG_FILTER.to_owned()),
        )
        .init();
}

/// The level a node logs at when the operator names none.
pub const DEFAULT_LOG_FILTER: &str = "info";

/// The 32-byte DEV verifying key (derived once from [`DEV_AUTH_SEED`]). The gateway passes
/// `Some(dev_auth_pubkey_bytes())` to `vd_io_prod::boot::enforce_cloud_preflight` so a cloud profile REFUSES
/// to boot with the built-in dev key (cloud-ready k3d Slice 2). Passed by-value into io-prod (which cannot
/// depend on vd-bins) to avoid a circular dependency.
#[must_use]
pub fn dev_auth_pubkey_bytes() -> [u8; 32] {
    SigningKey::from_bytes(&DEV_AUTH_SEED)
        .verifying_key()
        .to_bytes()
}

/// The hex verifying key the gateway boots with (`VD_AUTH_PUBKEY`).
#[must_use]
pub fn dev_auth_pubkey_hex() -> String {
    hex32_encode(&dev_auth_pubkey_bytes())
}

/// The hex signing seed clients mint logins with (`VD_AUTH_SIGNING_KEY` in the
/// cluster contract). Dev-only — see [`DEV_AUTH_SEED`].
#[must_use]
pub fn dev_auth_signing_key_hex() -> String {
    hex32_encode(&DEV_AUTH_SEED)
}

/// S4b (cloud-ready k3d): derive the `(verifying-key hex, signing-seed hex)` pair for a PRODUCTION session-auth
/// key from a 32-byte `seed`. The verifying key → the gateway's `VD_AUTH_PUBKEY` / the `vd-auth` Secret (the
/// cloud profile VETOES the built-in dev key, `boot::CloudProfileError::DevAuthKey`); the signing seed → the
/// legitimate clients OUT-OF-BAND, NEVER a server Secret. PURE (the OS-CSPRNG read that supplies `seed` lives in
/// the `vd-devcluster gen-authkey` tool) so it is unit-testable; feeding [`DEV_AUTH_SEED`] reproduces the dev key.
#[must_use]
pub fn auth_keypair_hex_from_seed(seed: &[u8; 32]) -> (String, String) {
    let signing = SigningKey::from_bytes(seed);
    (
        hex32_encode(&signing.verifying_key().to_bytes()),
        hex32_encode(seed),
    )
}

// ---- operational parameters --------------------------------------------------

/// Every operational knob a dev cluster is configured with — ONE typed struct
/// (CLAUDE.md: operational params in one place, never scattered literals). The
/// launcher and the parity test both render their env from `DEV`.
#[derive(Clone, Copy, Debug)]
pub struct DevClusterParams {
    pub tick_hz: u32,
    pub outbound_cap: u32,
    pub epoch: u64,
    pub lease_ttl: u64,
    pub session_seed: u64,
    pub max_sessions: u32,
    pub max_buffered_inputs: u32,
    pub realm_seed: u64,
    pub move_speed: f64,
    pub tick_dt: f64,
    pub mint_seed: u64,
    pub input_log_cap: u32,
    pub realm_recheck: u64,
    pub snapshot_budget: u32,
    /// RLM RG-4 (demand cluster): the predictive AoI horizon (`VD_BOOT_TICKS_P99`) — how far ahead a
    /// demand-spawned shard warms a child realm BEFORE an occupant reaches it, AND the orchestrator's own
    /// RLM-tuning read. 0 ⇒ reactive-only (spin up on arrival — the login IS the trigger); a visual walk-in
    /// bumps it. Emitted ONLY by the [`Demand`](ClusterShape::Demand) arm; absent (⇒ shard default) elsewhere.
    pub boot_ticks_p99: u64,
    /// RLM RG-4 (demand cluster): the universe seed (`VD_UNIVERSE_SEED`) the orchestrator + every
    /// demand-spawned shard generate their realm forest from. 0 = the default Walk-scale forest (the seed the
    /// shard bin already defaults to), so a demand cluster's forest matches the static clusters' byte-for-byte.
    pub universe_seed: u64,
}

/// The standard dev-cluster parameters (fast ticks for snappy bring-up).
pub const DEV: DevClusterParams = DevClusterParams {
    tick_hz: 50,
    outbound_cap: 256,
    epoch: 1,
    lease_ttl: 10_000,
    session_seed: 23,
    max_sessions: 8,
    // The canonical cut-window-sized default (kept below the transport per-tick caps — the
    // drain-burst invariant); sourced from the ONE config struct, never an inline literal.
    max_buffered_inputs: vd_connection_plane::gateway::TransportTuning::DEFAULT_MAX_BUFFERED_INPUTS
        as u32,
    realm_seed: vd_core::worldgen::HOME_SYSTEM_SEED,
    // The realistic-demo flight speed (RLM Slice 3). A ship spends real seconds flying from where a body
    // becomes VISIBLE (angular size crosses θ_min — ~318 m for a planet) to where it CROSSES containment
    // (~4 m planet SOI), so the demand loop boots the child DURING that flight — the spin-up-ahead is a
    // natural consequence of visibility-radius ≫ crossing-radius, not a predictive horizon
    // (`boot_ticks_p99` stays 0). Rides `VD_SPEED` into the shard, so `visual_demand`'s `occupant_v_max`
    // IS the sim's integrated speed, and the AoI lead is measured against the speed actually flown.
    //
    // THROWAWAY (tiny world). This is the BOOST/warp figure — the number the pilot gets holding the boost
    // key; releasing it cruises at a fraction of this (`CRUISE_FRACTION`, client-side, since the axes ride
    // the wire as a magnitude). Sized for the interstellar leg: neighbouring stars sit ~12 km apart, so a
    // hop is ~24 s — long enough to watch one star wake ahead while the one behind goes to sleep, short
    // enough to fly repeatedly. Cruise then lands at 15 m/s, which crosses a 300 m system in ~20 s.
    // Speed is a plain configured number with no cap anywhere — this is the whole reason warp needs no
    // special machinery, only a bigger one of these.
    move_speed: 500.0,
    tick_dt: 0.02,
    mint_seed: 11,
    input_log_cap: 4096,
    // The self-fence realm-head recheck cadence (D-3), INERT (0) in dev — the self-fence is off (grace 0). The
    // VU-AoI parent-resolution / up-relay the observation cascade needs is DECOUPLED from this in
    // `parent_headread_due` (it falls back to a tick-derived demand cadence when this is 0), so leaving the
    // self-fence off does not disable the cascade.
    realm_recheck: 0,
    snapshot_budget: 1100,
    // ★ MEASURED, NOT CHOSEN (2026-08-29). This was 0, which left the gateway waiting the fallback
    // three seconds plus one demand window for a home realm to become routable.
    //
    // MEASURED on THE world at S12's census, debug build: a demand-spawned shard ran 43, 43, 43, 56
    // and 56 seconds and was KILLED each time, still booting. The gateway had given up long before.
    // Its own log said "the dynamic home realm did not become routable inside the bounded bootstrap
    // TTL", which reads like a failure and was in fact a healthy shard being shot while it worked.
    //
    // 6000 ticks at 50 Hz was TWO MINUTES — deliberately generous while the honest question was
    // whether a shard EVER becomes routable at this census.
    //
    // ★ RE-MEASURED 2026-09-04 on the RELEASE build (the owner's rule for window flights): the
    // orchestrator's `rlm.boot_ticks_observed_max` read 216 ticks (4.3 s) over seventeen demand
    // spawns on the sixth flight — a star system, a star, seven planets and the hull. The value here
    // is that measurement, doubled and rounded to a whole ten seconds, so a spawn twice as slow is
    // still not shot while it works. It is also the AoI's predictive horizon (F7): a pilot's wake-ahead
    // lead is `speed × 10 s`, no longer `speed × 2 min`, so the galaxy wakes what the pilot can reach
    // and not two minutes of everything. A DEBUG shard boots in 43–56 s at this census — and the
    // process gates run debug binaries (`cargo test` spawns `target/debug`): under 500 ticks the
    // gateway closed both of the two-ships gate's clients at login while the galaxy shard was still
    // planting (2026-09-05: closed at +14 s, the last shard announced at +58 s). The bound must
    // cover the boot of the binary that runs: a debug build gets the measured debug boot, doubled
    // and rounded up (3 500 ticks, 70 s at 50 Hz); a release build keeps the measured 500. This is a
    // fact about the binary's speed, not a second world — the same census boots under both.
    boot_ticks_p99: if cfg!(debug_assertions) { 3_500 } else { 500 },
    // ★ THE HOME SEED (owner ruling 2026-08-20): the one world every player starts in, chosen from
    // the measured candidate table — see `vd_physics::worldgen::HOME_SEED` for its provenance and the
    // discovery-permanence law. Matches the shard/gateway bins' own VD_UNIVERSE_SEED default.
    universe_seed: vd_physics::worldgen::HOME_SEED,
};

/// SCALE-MAXSESSIONS-VS-K (compile-time): the gateway must admit at least K =
/// `max_clients_per_worktree` sessions, or the last dev-control client window for a
/// slot could never log in. A regression here fails the BUILD, not a flaky test.
const _: () = assert!(
    DEV.max_sessions as u64 >= vd_devproto::DevPortScheme::DEFAULT.max_clients_per_worktree as u64,
    "DEV.max_sessions must be >= max_clients_per_worktree (K) so every client logs in",
);

/// TICK-PAIR (compile-time): `tick_hz` (the pacer rate) and `tick_dt` (the shard's
/// integration step) are ONE physical quantity — the tick period — expressed twice.
/// If they drift (e.g. retuning tick_hz without flipping tick_dt) the shard silently
/// integrates motion at the wrong dt while the pacer ticks at the wrong rate: avatar
/// speed, snapshot cadence, and the client interp buffer all desync with no error.
/// A drift fails the BUILD (audit DRY-A).
const _: () = assert!(
    {
        let diff = 1.0 / (DEV.tick_hz as f64) - DEV.tick_dt;
        // const-context abs(): both signs checked explicitly.
        diff < 1e-9 && diff > -1e-9
    },
    "DEV.tick_dt must equal 1/DEV.tick_hz (one tick period, two encodings)",
);

/// The tolerance for [`validate_tick_pair`] — matches the compile-time TICK-PAIR assert above.
pub const TICK_DT_EPSILON: f64 = 1e-9;

/// A `VD_TICK_DT` that does not match `1/VD_TICK_HZ` — rejected LOUD at shard boot. (Manual `Display`/`Error`
/// impls: `vd-bins` does not depend on `thiserror`, and this keeps it out of the dep set.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TickPairError {
    pub tick_hz: u32,
    pub tick_dt: f64,
    pub expected: f64,
}

impl std::fmt::Display for TickPairError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "VD_TICK_DT {} must equal 1/VD_TICK_HZ = {} (VD_TICK_HZ={}); they are ONE tick period expressed \
             twice — a cloud ConfigMap that retunes one but not the other silently integrates motion at the \
             wrong step",
            self.tick_dt, self.expected, self.tick_hz
        )
    }
}

impl std::error::Error for TickPairError {}

/// TICK-PAIR (RUNTIME): the shard reads `VD_TICK_DT` and `VD_TICK_HZ` as INDEPENDENT env vars, so the
/// compile-time [`DEV`] assert above cannot catch a cloud ConfigMap that changes one without the other. This
/// cross-checks the env-supplied pair at shard boot — a drift silently integrates the avatar's motion at the
/// wrong `dt` (no crash) otherwise. `tick_hz.max(1)` mirrors `TickPacer::new`'s degenerate-0 floor.
///
/// # Errors
/// [`TickPairError`] when `tick_dt` differs from `1/tick_hz` by more than [`TICK_DT_EPSILON`].
pub fn validate_tick_pair(tick_hz: u32, tick_dt: f64) -> Result<(), TickPairError> {
    let expected = 1.0 / f64::from(tick_hz.max(1));
    if (tick_dt - expected).abs() > TICK_DT_EPSILON {
        return Err(TickPairError {
            tick_hz,
            tick_dt,
            expected,
        });
    }
    Ok(())
}

/// DRAIN-BURST (compile-time): the gateway cut-buffer drain (`apply_commit`) pushes up to
/// `max_buffered_inputs` frames to the dest in ONE tick; it MUST stay within the dest
/// `BoundedInbox` floor or a full drain plus any co-arriving frame sheds a conserved (unreliable)
/// input (1c.5 / DEFERRED D-8). The floor formula lives ONCE in `vd_io_prod::mesh`; this asserts
/// the shipped DEV config honors it (enforce, don't just document — the only previously
/// convention-only half of the invariant). A retune that violates it fails the BUILD.
const _: () = assert!(
    DEV.max_buffered_inputs as usize
        <= vd_io_prod::mesh::inbound_capacity_for(DEV.outbound_cap as usize),
    "DEV.max_buffered_inputs must stay within the dest inbox floor inbound_capacity_for(outbound_cap) — the drain-burst invariant (D-8)",
);

/// The DRAIN-BURST invariant violated at RUNTIME: the gateway's cut-buffer drain (`max_buffered_inputs`
/// frames in one tick) exceeds the dest shard's `BoundedInbox` floor `inbound_capacity_for(outbound_cap)`,
/// so a full drain plus a co-arriving frame sheds a CONSERVED (unreliable) input at the transfer-commit
/// moment (D-8). Carries the offending pair + the computed floor for the boot log.
#[derive(Debug, PartialEq, Eq)]
pub struct DrainBurstError {
    pub outbound_cap: usize,
    pub max_buffered_inputs: usize,
    pub floor: usize,
}

impl std::fmt::Display for DrainBurstError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "DRAIN-BURST invariant violated (D-8): VD_MAX_BUFFERED_INPUTS={} exceeds the dest inbox floor \
             inbound_capacity_for(VD_OUTBOUND_CAP={})={} — a full cut-buffer drain would shed a conserved input",
            self.max_buffered_inputs, self.outbound_cap, self.floor
        )
    }
}

impl std::error::Error for DrainBurstError {}

/// DRAIN-BURST (RUNTIME): the runtime twin of the compile-time [`DEV`] assert above, mirroring
/// [`validate_tick_pair`]. The const assert covers only the DEV pair; a cloud ConfigMap can lower
/// `VD_OUTBOUND_CAP` (shrinking the dest inbox floor) WITHOUT lowering the gateway's
/// `VD_MAX_BUFFERED_INPUTS`, which silently sheds a conserved resume-input at the transfer-commit moment
/// (no crash). This cross-checks the env-supplied pair at gateway boot. The floor formula stays ONCE in
/// `vd_io_prod::mesh` (enforce, don't just document — the previously convention-only runtime half).
///
/// # Errors
/// [`DrainBurstError`] when `max_buffered_inputs` exceeds `inbound_capacity_for(outbound_cap)`.
pub fn validate_drain_burst(
    outbound_cap: usize,
    max_buffered_inputs: usize,
) -> Result<(), DrainBurstError> {
    let floor = vd_io_prod::mesh::inbound_capacity_for(outbound_cap);
    if max_buffered_inputs > floor {
        return Err(DrainBurstError {
            outbound_cap,
            max_buffered_inputs,
            floor,
        });
    }
    Ok(())
}

// ---- the env contract --------------------------------------------------------

/// The bind addresses of the three fixed cluster nodes (admin is the orchestrator's
/// read-only HTTP endpoint).
#[derive(Clone, Copy, Debug)]
pub struct ClusterAddrs {
    pub orchestrator: SocketAddr,
    pub gateway: SocketAddr,
    pub shard: SocketAddr,
    pub admin: SocketAddr,
    /// RLM RG-4 — the GATEWAY's read-only admin HTTP bind (the gateway analogue of [`admin`](Self::admin),
    /// which is the orchestrator's). `Some` ONLY where a cluster wants the gateway's `/admin/snapshot`
    /// (`GatewayView`) + `/metrics` scrapeable — the [`Demand`](ClusterShape::Demand) cluster and every cloud
    /// pod. `None` everywhere else keeps [`gateway_env`] from emitting `VD_ADMIN_ADDR`, so existing
    /// every static cluster is byte-identical (no extra port bound).
    pub gateway_admin: Option<SocketAddr>,
    /// The k8s /healthz+/readyz probe listeners (S3) — one per node (each needs its own kubelet-reachable
    /// port). Named fields (no offset math), matching the existing style.
    pub orchestrator_probe: SocketAddr,
    pub gateway_probe: SocketAddr,
    pub shard_probe: SocketAddr,
    /// The SIBLING-star realm-shard's ([`SHARD_B`]) QUIC bind + probe. Populated for every cluster
    /// (data, no branch); dialed/spawned ONLY by a [`Chain`](ClusterShape::Chain) `up`. N-shard
    /// generalization (a `Vec` of shard addrs) is ledgered to cloud #123 in `docs/design/DEFERRED.md`.
    pub shard_b: SocketAddr,
    pub shard_b_probe: SocketAddr,
    /// The GALAXY between-space shard's QUIC bind + probe. Populated for every cluster (data, no
    /// branch); dialed/spawned by a [`Dual`](ClusterShape::Dual)/[`Chain`](ClusterShape::Chain) `up`.
    /// Twin of the [`shard_b`](Self::shard_b) pair — one more shard in the roster, never a shard KIND.
    pub galaxy: SocketAddr,
    pub galaxy_probe: SocketAddr,
    /// NODE-PER-REALM (task #149) — the inner-planet realm-shard's ([`PLANET_SHARD`]) QUIC bind +
    /// probe, dialed/spawned ONLY by a [`Chain`](ClusterShape::Chain) `up`; plus the RESERVED
    /// station/area slots (see [`STATION_A_SHARD`] — THE world generates neither yet, so nothing binds
    /// them, but the port offsets hold so the legs return as a roster extension, never a renumbering).
    pub planet: SocketAddr,
    pub planet_probe: SocketAddr,
    pub station: SocketAddr,
    pub station_probe: SocketAddr,
    pub area: SocketAddr,
    pub area_probe: SocketAddr,
}

impl ClusterAddrs {
    /// Reserve a full, INTERNALLY DISTINCT set of loopback addresses for one process-tier cluster —
    /// the one fixture every such test builds its addresses from.
    ///
    /// WHY THIS EXISTS RATHER THAN 17 SEPARATE CALLS. [`reserve_udp_addr`]/[`reserve_tcp_addr`] bind
    /// `:0`, read the address, and DROP the socket immediately. Called seventeen times in a struct
    /// literal, each reservation is released before the next is taken, so the OS is free to hand the
    /// SAME ephemeral port back twice and two fields of one cluster silently alias. Holding all
    /// seventeen sockets simultaneously and dropping them together makes that aliasing STRUCTURALLY
    /// impossible. (It does NOT remove the machine-wide TOCTOU between the drop and the child's real
    /// bind — see `D-GATE-1` in `docs/design/DEFERRED.md`; the complete fix is per-fixture port bands.)
    ///
    /// DISTINCTNESS IS PER PROTOCOL, AND THAT IS DELIBERATE. UDP and TCP are SEPARATE port
    /// namespaces: a UDP field and a TCP field legitimately holding the same port number is not a
    /// collision. Asserting all seventeen are distinct as one set would therefore invent a fresh
    /// ~1-in-227 flake per call, across ~20 call sites — a flakiness fix that adds flakiness.
    ///
    /// `gateway_admin` is left `None` (the byte-identical default that keeps [`gateway_env`] from
    /// emitting `VD_ADMIN_ADDR`); a cluster that wants it adds it with [`Self::with_gateway_admin`].
    #[must_use]
    pub fn reserve() -> ClusterAddrs {
        // Every field bound AT ONCE. Each socket lives until the end of this function, so no two
        // fields can be handed the same port within their own namespace.
        let udp: [std::net::UdpSocket; 8] = std::array::from_fn(|_| {
            std::net::UdpSocket::bind("127.0.0.1:0").expect("reserve cluster udp")
        });
        let tcp: [std::net::TcpListener; 9] = std::array::from_fn(|_| {
            std::net::TcpListener::bind("127.0.0.1:0").expect("reserve cluster tcp")
        });
        let u = |i: usize| udp[i].local_addr().expect("udp addr");
        let t = |i: usize| tcp[i].local_addr().expect("tcp addr");
        ClusterAddrs {
            // QUIC binds (UDP) — every node's `VD_BIND`.
            orchestrator: u(0),
            gateway: u(1),
            shard: u(2),
            shard_b: u(3),
            galaxy: u(4),
            planet: u(5),
            station: u(6),
            area: u(7),
            // Admin + k8s probe listeners (TCP) — `VD_ADMIN_ADDR` / `VD_PROBE_ADDR`.
            admin: t(0),
            orchestrator_probe: t(1),
            gateway_probe: t(2),
            shard_probe: t(3),
            shard_b_probe: t(4),
            galaxy_probe: t(5),
            planet_probe: t(6),
            station_probe: t(7),
            area_probe: t(8),
            gateway_admin: None,
        }
    }

    /// Add the gateway's read-only admin HTTP bind (the Demand cluster + every cloud pod want it).
    #[must_use]
    pub fn with_gateway_admin(mut self, addr: SocketAddr) -> ClusterAddrs {
        self.gateway_admin = Some(addr);
        self
    }

    /// The slot-port → loopback-address mapping — ONE definition shared by the `vd-devcluster`
    /// launcher and the process smokes that read the same slot (a test re-deriving the mapping by
    /// hand is the exact hand-computed-port hazard `vd-devproto` forbids). The station/area fields
    /// stay populated from their RESERVED port slots (data, no branch); nothing binds them until the
    /// block/station slice grows THE world.
    #[must_use]
    pub fn for_slot(ports: SlotPorts) -> ClusterAddrs {
        ClusterAddrs {
            orchestrator: loopback(ports.orchestrator),
            gateway: loopback(ports.gateway),
            shard: loopback(ports.shard),
            admin: loopback(ports.admin),
            // ★ THE GATEWAY'S OWN COUNTERS, READABLE FROM A RUNNING CLUSTER (2026-09-01). The
            // orchestrator has had an admin listener since RG-4; the gateway never did, so how many
            // windows it opened and how many rows it discarded could not be read at all. That gap
            // stopped a live diagnosis dead: a player inside a ship saw one realm, and telling "the
            // parent was never asked" from "the parent answered and the answer was dropped" needs
            // exactly those two numbers. The slot books the port either way; this hands it over.
            gateway_admin: Some(loopback(ports.admin_gateway)),
            orchestrator_probe: loopback(ports.probe_orchestrator),
            gateway_probe: loopback(ports.probe_gateway),
            shard_probe: loopback(ports.probe_shard),
            shard_b: loopback(ports.shard_b),
            shard_b_probe: loopback(ports.probe_shard_b),
            galaxy: loopback(ports.galaxy),
            galaxy_probe: loopback(ports.probe_galaxy),
            planet: loopback(ports.planet),
            planet_probe: loopback(ports.probe_planet),
            station: loopback(ports.station),
            station_probe: loopback(ports.probe_station),
            area: loopback(ports.area),
            area_probe: loopback(ports.probe_area),
        }
    }

    /// The eight QUIC (UDP) binds, in field order. Used by the distinctness tests.
    #[must_use]
    pub fn udp_binds(&self) -> [SocketAddr; 8] {
        [
            self.orchestrator,
            self.gateway,
            self.shard,
            self.shard_b,
            self.galaxy,
            self.planet,
            self.station,
            self.area,
        ]
    }

    /// The nine always-present admin/probe (TCP) listeners, in field order. `gateway_admin` is
    /// excluded because it is optional; a caller that sets it supplies its own reservation.
    #[must_use]
    pub fn tcp_binds(&self) -> [SocketAddr; 9] {
        [
            self.admin,
            self.orchestrator_probe,
            self.gateway_probe,
            self.shard_probe,
            self.shard_b_probe,
            self.galaxy_probe,
            self.planet_probe,
            self.station_probe,
            self.area_probe,
        ]
    }
}

/// Format a peer address book as the `id=addr,…` string the nodes parse from
/// `VD_PEERS` (`EnvConfig::peer_book`). ONE formatter (was `book`/`book_string`).
#[must_use]
pub fn book(pairs: &[(NodeId, SocketAddr)]) -> String {
    pairs
        .iter()
        .map(|(id, addr)| format!("{}={addr}", id.0))
        .collect::<Vec<_>>()
        .join(",")
}

/// THE ADDRESS A LAUNCHER IS REACHED AT BY THE SHARDS IT FORKS (foundation slice 5, 2026-09-06).
/// On one host the orchestrator binds a loopback address, and that address is dialable as it is.
/// In a pod it binds every interface (`0.0.0.0:9000`), and a child that dials the unspecified
/// address fails with "invalid remote address" — MEASURED in k3d: every forked shard booted, ticked
/// and synced, and none could renew its lease, so the gateway closed every login on the bootstrap
/// TTL. The reachable address is the host the launcher forks its shards on (`VD_RLM_BIND_HOST`, the
/// pod's own IP) at the bind's port. Not a shard-kind fork: every launcher reads the same rule (HR3).
#[must_use]
pub fn reachable_at(bind: SocketAddr, fork_host: std::net::Ipv4Addr) -> SocketAddr {
    if bind.ip().is_unspecified() {
        SocketAddr::from((fork_host, bind.port()))
    } else {
        bind
    }
}

fn str_pair(key: &'static str, value: impl ToString) -> (&'static str, String) {
    (key, value.to_string())
}

/// A per-LAUNCH monotone process incarnation (wall-clock milliseconds since the UNIX epoch). The mesh's
/// at-least-once receiver (R-3') resets its dedup high-water only when a peer's incarnation INCREASES — so a
/// node that restarts (its per-(peer,class) seq counter resets to 0) while a peer keeps running must come up
/// at a STRICTLY HIGHER incarnation than the value that peer's SURVIVING ledger still holds, or the restarted
/// sender's fresh seq0.. would be silently deduped away (a silent-data-loss landmine that only bites after a
/// restart — exactly the case R-3' exists to survive). A fresh `up` reads the clock again ⇒ a higher value (a real
/// process teardown+respawn is ≫1ms apart). BEST-EFFORT for dev: a sub-ms crash-loop restart could mint an EQUAL
/// incarnation (the same-ms residual) and a wall-clock REWIND a LOWER one — BOTH are accepted dev residuals closed by
/// R-6 (P6/P7)'s durable monotone boot counter. Not a production identity source.
#[must_use]
pub fn launch_incarnation() -> u64 {
    u64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis(),
    )
    .unwrap_or(u64::MAX)
}

/// The sidecar file (under `VD_BOOT_STATE_DIR`) holding the R-6a durable monotone boot-counter.
pub const BOOT_COUNTER_NAME: &str = "boot.counter";

/// Strict boolean env parse — the shared `1/true/yes | 0/false/no | error` ladder (a present-but-unrecognized
/// value is a LOUD config error, never a fail-OPEN footgun that silently disables a safety guard). Absent ⇒
/// `false` (the production-safe default).
///
/// # Errors
/// A present-but-non-boolean value.
pub fn parse_bool_env(env: &EnvConfig, key: &str) -> Result<bool, Box<dyn std::error::Error>> {
    // DRY (Slice 2): the bool-parsing lives ONCE in `EnvConfig::bool`; this thin wrapper keeps the historic
    // `Box<dyn Error>` signature its callers use.
    env.bool(key).map_err(Into::into)
}

/// Resolve THE process incarnation stamped on every reliable frame (R-6a / M3), in precedence order:
/// 1. `VD_PROCESS_INCARNATION` if EXPLICITLY set (the dev/test/loopback path via [`common_env`], and the
///    future orchestrator-issued path) — WINS, so dev keeps the cheap [`launch_incarnation`] value and the
///    provisioning slice can supersede at zero rework.
/// 2. else `VD_BOOT_STATE_DIR` present ⇒ the DURABLE MONOTONE self-counter ([`vd_io_prod::boot::BootCounter`]
///    — survives a k8s CrashLoop restart / a wall-clock rewind). Guarded by
///    [`vd_io_prod::boot::check_durable_path`] (an allow-list under `VD_BOOT_DURABLE_ROOT` if declared, else
///    the temp deny-list; `VD_BOOT_STATE_EPHEMERAL_OK=1` is the explicit dev escape). The genesis floor is
///    [`launch_incarnation`] so a re-provisioned pod with a FRESH volume still exceeds a peer's surviving
///    wall-clock-era ledger; steady state is purely counter+1.
/// 3. else ⇒ FAIL LOUD (a prod pod that forgets both must NOT silently revert to the unsafe wall-clock path)
///    unless `VD_BOOT_STATE_EPHEMERAL_OK=1` (then the wall-clock value, for a throwaway dev/test node).
///
/// # Errors
/// A non-durable/mis-configured boot path, a corrupt counter file, or a mis-set env value.
pub fn resolve_process_incarnation(env: &EnvConfig) -> Result<u64, Box<dyn std::error::Error>> {
    // (1) An explicit value wins (dev/test via common_env; a future orchestrator-issued value).
    if env.string("VD_PROCESS_INCARNATION").is_ok() {
        return Ok(env.parse::<u64>("VD_PROCESS_INCARNATION")?);
    }
    let ephemeral_ok = parse_bool_env(env, "VD_BOOT_STATE_EPHEMERAL_OK")?;
    // An EMPTY/whitespace value is treated as ABSENT — an unset-var expansion (`export X=$UNSET`) must NOT
    // fail-OPEN the durability guard (an empty `VD_BOOT_DURABLE_ROOT` would make the allow-list pass every
    // path) nor write the counter into CWD (an empty `VD_BOOT_STATE_DIR`).
    let non_empty = |key: &str| {
        env.string(key)
            .ok()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    // (2) The durable monotone self-counter on a persistent volume.
    if let Some(dir) = non_empty("VD_BOOT_STATE_DIR") {
        let path = PathBuf::from(dir).join(BOOT_COUNTER_NAME);
        let durable_root = non_empty("VD_BOOT_DURABLE_ROOT").map(PathBuf::from);
        vd_io_prod::boot::check_durable_path(&path, durable_root.as_deref(), ephemeral_ok)?;
        return Ok(vd_io_prod::boot::BootCounter::increment_on_boot(
            &path,
            launch_incarnation(),
        )?);
    }
    // (3) Neither set: fail loud unless the explicit ephemeral escape (then the unsafe wall-clock value).
    if ephemeral_ok {
        return Ok(launch_incarnation());
    }
    Err("no durable process incarnation: set VD_BOOT_STATE_DIR to a persistent path (the M3 durable monotone \
         boot-counter — required in the cloud so a CrashLoop/reschedule restart is not silently deduped), or \
         set VD_PROCESS_INCARNATION explicitly. Set VD_BOOT_STATE_EPHEMERAL_OK=1 ONLY to accept the wall-clock \
         incarnation for a throwaway dev/test node. Refusing to boot."
        .into())
}

/// The per-node durable OUTBOX (R-6d) — opened iff `VD_OUTBOX_PATH` names a non-empty path, else `None` (a
/// node with no producer-less durable reliable flow runs without one, and `step_tick` stays byte-identical).
/// The path is guarded by the SAME [`check_durable_path`] the M3 boot-counter uses (F2, DRY): an ALLOW-list
/// under `VD_STORE_DURABLE_ROOT` when declared (the mounted persistent volume — catches a k8s `emptyDir` a
/// prefix deny-list cannot enumerate), else the temp DENY-list; `VD_OUTBOX_EPHEMERAL_OK=1` is the explicit
/// dev/test escape (a throwaway cluster legitimately stores its outbox under `$TMPDIR`).
///
/// [`check_durable_path`]: vd_io_prod::boot::check_durable_path
///
/// # Errors
/// A non-durable / mis-configured outbox path, an unopenable store, or a mis-set boolean env value.
pub fn open_node_outbox(
    env: &EnvConfig,
) -> Result<Option<vd_io_prod::outbox::NodeOutbox>, Box<dyn std::error::Error>> {
    let path = match env.string("VD_OUTBOX_PATH") {
        Ok(p) if !p.trim().is_empty() => std::path::PathBuf::from(p),
        _ => return Ok(None), // absent / empty ⇒ no durable outbox on this node
    };
    // Create the parent FIRST so the guard can canonicalize it (resolve symlinks) — mirrors the store path.
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let durable_root = env
        .string("VD_STORE_DURABLE_ROOT")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .map(std::path::PathBuf::from);
    let ephemeral_ok = parse_bool_env(env, "VD_OUTBOX_EPHEMERAL_OK")?;
    vd_io_prod::boot::check_durable_path(&path, durable_root.as_deref(), ephemeral_ok)?;
    // THE LABEL. The epoch is zero here because a node's outbox is opened BEFORE the universe clock has
    // spoken — it carries frames, not world state, so the world's own epoch is not yet knowable and
    // stating a guess would refuse every restart. What it DOES carry is the seed and both generations,
    // which is what stops one world's undelivered frames being replayed into another.
    let stamp = durable_stamp(
        env,
        vd_core::store_stamp::StoreRole::Outbox,
        vd_core::EpochId(0),
    )?;
    let allow_genesis = parse_bool_env(env, "VD_STORE_ALLOW_GENESIS")?;
    Ok(Some(vd_io_prod::store::open_allowing_genesis(
        &path,
        allow_genesis,
        |p| {
            vd_io_prod::outbox::NodeOutbox::open(
                p,
                vd_io_prod::store::StoreTuning::default(),
                stamp,
            )
        },
    )?))
}

/// THE ONE PLACE A DURABLE FILE'S LABEL IS BUILT (owner ruling 2026-08-24 Q1 condition 1; D-48).
///
/// Every opener in every binary calls this, so two files written by one cluster can never disagree about
/// which world they belong to. The two generations inside are DERIVED — from the coordinate tier table
/// and from the world's own shaping constants — so no caller can state one, which is the whole point: a
/// number a caller could state is a number a caller could state wrongly.
///
/// The seed is read the same way every world-deriving process reads it, so a mismatch between a store's
/// label and the world a process actually booted is impossible rather than merely unlikely.
///
/// # Errors
/// Whatever the environment reader returns for a malformed seed — a world nobody can name is not a world
/// to open a store against.
/// ★ THE WORLD THIS PROCESS SERVES, as one number — the SAME fold the saved-file label uses.
///
/// One source, two readers: the label a store is written with, and the tag this node offers on every
/// transport handshake. Computing it twice from two places is how they would eventually disagree, and a
/// disagreement here is a player standing in the wrong place with nothing logged.
#[must_use]
pub fn world_generation() -> u64 {
    // ★ THE RECIPE's VERSION is folded in (the voxel foundation, slice 5; ruling V6 Part D, V9 S5-2:
    // tolerance zero): a build whose generator moved one byte serves a different world, so it refuses a
    // store written under the old recipe and a peer built with it. The seed is already part of the
    // label the store carries.
    vd_seed::digest::fnv1a_u64(
        vd_core::store_stamp::world_generation(&vd_physics::worldgen::world_shape_constants()),
        u64::from(vd_terrain::GENERATOR_VERSION),
    )
}

/// ★ THE HOME SYSTEM of THE world — the ONE named in `vd_core::worldgen::HOME_SYSTEM` (ruling V13
/// L27): the star system the dev cluster's static shard hosts and the process-tier gates log into,
/// whose named earth-like planet (`vd_core::worldgen::HOME_PLANET`) is the home body every world
/// identity is measured on (slice 5).
pub const HOME_SYSTEM: u64 = vd_core::worldgen::HOME_SYSTEM_SEED;

/// ★ THE HOME BODY (slice 5; re-named by ruling V13 L27): THE HOME PLANET named in
/// `vd_core::worldgen::HOME_PLANET` — the earth-like planet of the home system — at the look radius
/// the forest states for it, as the generator defines it — the body whose eight golden chunks are
/// the world identity's MEASURED half. A planet the ladder refuses (above the address) is passed over;
/// `None` when no planet of the home system is accepted (a world nobody can name).
#[must_use]
pub fn home_body(universe_seed: u64) -> Option<vd_terrain::BodyDefinition> {
    // ★ THE CHARTER THE LAW READS (the landform arc, slice 8b stage 3). The home planet's own
    // realm authors these two whole numbers; the generator's own literals in
    // `vd_terrain::home` state the same pair, and `charter_pin` proves the forest and the
    // literals agree. A body whose charter the forest cannot derive is no body at all.
    let facts = facts_of_charter(&home_body_charter(universe_seed)?);
    let (rows, _) = home_system_boot(universe_seed);
    rows.into_iter()
        .filter(|r| r.parent == Some(vd_core::worldgen::HOME_SYSTEM))
        .find_map(|p| match (p.realm, p.look) {
            (
                vd_core::pose::RealmId::Planet(seed),
                Some(vd_core::geometry::Boundary::Shell { r }),
            ) if p.realm == vd_core::worldgen::HOME_PLANET => {
                vd_terrain::BodyDefinition::from_seed(seed, r, facts)
            }
            _ => None,
        })
}

/// ★ ANY BODY OF THE HOME SYSTEM by its seed (2026-12-13, ruling B398's tools: every fix for every body): [`home_body`]'s own
/// construction — its charter from the system's subtree, its look radius from the system's boot rows — for the planet or moon
/// `planet_seed` names; `None` where the system holds no such body or the ladder refuses it. A tool's path, never the game's.
#[must_use]
pub fn home_system_body(
    universe_seed: u64,
    planet_seed: u64,
) -> Option<vd_terrain::BodyDefinition> {
    let realm = vd_core::pose::RealmId::Planet(planet_seed);
    let held = std::collections::BTreeSet::from([vd_core::pose::RealmId::System(HOME_SYSTEM)]);
    let lineage = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
    let facts = facts_of_charter(&body_charter(universe_seed, &held, &lineage, realm)?);
    let (rows, _) = home_system_boot(universe_seed);
    rows.into_iter()
        .filter(|r| r.realm == realm)
        .find_map(|p| match p.look {
            Some(vd_core::geometry::Boundary::Shell { r }) => {
                vd_terrain::BodyDefinition::from_seed(planet_seed, r, facts)
            }
            _ => None,
        })
}

/// ★ THE HOME PLANET'S CHARTER, as its own realm authors it (slice 8b stage 2's author, read here by
/// stage 3's law). The same subtree [`home_body`] reads, asked for the body's physical facts.
#[must_use]
pub fn home_body_charter(universe_seed: u64) -> Option<vd_core::look::BodyCharter> {
    let held = std::collections::BTreeSet::from([vd_core::pose::RealmId::System(HOME_SYSTEM)]);
    let lineage = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
    body_charter(
        universe_seed,
        &held,
        &lineage,
        vd_core::worldgen::HOME_PLANET,
    )
}

/// ★ THE CHARTER OF ANY BODY of a subtree (slice 8b stage 3): what a measurement that walks a whole
/// system asks, once per body. A shard asks [`boot_charter`] for its own body and never for
/// anybody else's — this is the tool's path, not the game's.
#[must_use]
pub fn body_charter(
    universe_seed: u64,
    held: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    body: vd_core::pose::RealmId,
) -> Option<vd_core::look::BodyCharter> {
    let config = vd_physics::worldgen::UniverseConfig::world(DEV.move_speed, DEV.tick_dt);
    vd_physics::worldgen::body_charter_in_subtree(universe_seed, &config, held, lineage, body)
}

/// ★ THE TWO WORDS THE RELIEF LAW READS, taken off a realm's charter (slice 8b stage 3). One place
/// for the copy on this side of the wire; the client does the same two-word copy on its own side,
/// because no crate sits under both `vd-bins` and `vd-client` that may name `vd-terrain`.
/// ★ THE SEA THE REALM STATES (slice 8b stage 6, ruling T8; slice 8c stage C5, the design's §6):
/// the level the SOLVE found for the body's water inventory over its eroded shape — the artifact's
/// own word, whole metres over the ladder radius — written into the charter as whole millimetres
/// with the sea flag, where the water is liquid at the surface. A dry, frozen or steaming world, or
/// a realm whose artifact is not here yet, states no sea. ONE solve (the artifact's) and no second
/// one: the 8b bisection over the recipe's one-humped relief is deleted, because the solve's own
/// bisection over the two-humped field IS that mechanism on the shape the water stands on.
#[must_use]
pub fn charter_with_sea(
    charter: vd_core::look::BodyCharter,
    sea_m: Option<i32>,
) -> vd_core::look::BodyCharter {
    let Some(sea_m) = sea_m else {
        return charter;
    };
    let liquid = match (charter.t_surface_mk, charter.p_surf_pa) {
        (Some(t_mk), Some(p_pa)) => {
            vd_physics::worldgen::water_is_liquid(f64::from(t_mk) / 1_000.0, f64::from(p_pa))
        }
        _ => false,
    };
    if !liquid {
        return charter;
    }
    vd_core::look::BodyCharter {
        sea_offset_mm: Some(sea_m.saturating_mul(1_000)),
        flags: charter.flags | vd_core::look::CHARTER_FLAG_HAS_SEA,
        ..charter
    }
}

#[must_use]
pub fn facts_of_charter(charter: &vd_core::look::BodyCharter) -> vd_terrain::BodyFacts {
    vd_terrain::BodyFacts::new(charter.gravity_mm_s2, charter.bulk_density_kgm3)
}

/// The home planet's ORBIT around its star, as the home system's shard authors it — so a picture
/// gate can stand an account on the planet's DAY side (the star's direction from the planet's centre
/// is minus the planet's position in the system, in the planet's own frame while the planet does not
/// spin). `None` where the world names no home planet.
#[must_use]
pub fn home_orbit(universe_seed: u64) -> Option<vd_physics::celestial::OrbitalElements> {
    let body = home_body(universe_seed)?;
    let (_, movers) = home_system_boot(universe_seed);
    let planet = vd_core::pose::RealmId::Planet(body.seed());
    movers.into_iter().find_map(|(realm, motion)| {
        (realm == planet)
            .then(|| motion.kepler_elements())
            .flatten()
    })
}

/// ★ A PARENT'S GRAVITY FIELD (rulings B143, PH16; the design §3.3): ★ A REALM COUNTS THE PULL OF ITS CHILDREN ONLY —
/// each child body at the place its parent authors for it at the instant (a fixed child at its static offset, a moving
/// one where its own motion puts it) — plus, for a realm that IS a body told no charter (a star's), that body at its own
/// centre. Never a mass of a region of space and never the realm's own position. Newton's superposition of point
/// masses; the integrators read it at an occupant's point. `None` where the realm holds no mass at all (the galaxy today,
/// a hull). The fixed children are summed first, then the moving ones, so the home system's sum keeps its order (the
/// star first). The walk over the parent's BODIES each read is registered beside the per-tick mover walk (SL9; a star
/// system's few bodies).
///
/// **Example.** A hull in the home system between two planets feels the star (the realm `Star(…)`, a child fixed at the
/// system's centre) and both planets, each from where its orbit puts it now. The star system itself adds nothing.
#[must_use]
pub fn field_of_parent(
    masses: &vd_physics::worldgen::FieldMasses,
    movers: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
) -> Option<vd_core::law::FieldFn> {
    let fixed: Vec<(f64, vd_core::glam::DVec3)> = masses
        .children
        .iter()
        .filter_map(|(_, gm, at)| at.map(|at| (*gm, at)))
        .collect();
    let moving: Vec<(f64, vd_physics::motion::Motion)> = masses
        .children
        .iter()
        .filter(|(_, _, at)| at.is_none())
        .filter_map(|(realm, gm, _)| movers.get(realm).map(|motion| (*gm, motion.clone())))
        .collect();
    if masses.own_gm.is_none() && fixed.is_empty() && moving.is_empty() {
        return None;
    }
    let own = masses.own_gm.unwrap_or(0.0);
    Some(vd_core::law::FieldFn(std::sync::Arc::new(
        move |at, secs| {
            let still = fixed.iter().fold(
                vd_core::law::point_mass_pull(own, at),
                |pull, (gm, centre)| pull + vd_core::law::point_mass_pull(*gm, at - *centre),
            );
            moving.iter().fold(still, |pull, (gm, motion)| {
                pull + vd_core::law::point_mass_pull(*gm, at - centre_of(motion, secs))
            })
        },
    )))
}

/// Where the motion of a child body puts its centre at `secs`, in its parent's frame, metres.
fn centre_of(motion: &vd_physics::motion::Motion, secs: f64) -> vd_core::glam::DVec3 {
    let anchor = motion.state_at(secs).anchor();
    anchor.delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine)
}

/// ★ THE BODIES THAT HOLD THE THINGS of a parent's realm (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 5):
/// each child body where its parent authors it at the instant; the one in whose sphere of influence a place is holds it
/// ([`vd_core::law::Bodies::holder`]). It reads the masses and the motions that [`field_of_parent`] reads. `None` where no
/// child body moves: there a thing that did not live for some time has nothing to go on beside.
///
/// **Example.** The home system's star stands at the centre and its planets and moons move. A hull 200 km over the home planet
/// is held by the home planet, and one between two planets by the star.
#[must_use]
pub fn bodies_of_parent(
    masses: &vd_physics::worldgen::FieldMasses,
    movers: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
) -> Option<vd_core::law::BodiesFn> {
    let bodies: Vec<_> = masses
        .children
        .iter()
        .map(|(realm, gm, at)| (*realm, *gm, *at, movers.get(realm).cloned()))
        .filter(|(_, gm, at, motion)| (*gm > 0.0) & (at.is_some() | motion.is_some()))
        .collect();
    let any_moves = bodies.iter().any(|(_, _, at, _)| at.is_none());
    any_moves.then(|| {
        vd_core::law::BodiesFn(std::sync::Arc::new(move |secs| {
            let stand: Vec<_> = bodies
                .iter()
                .map(|(realm, gm, at, motion)| {
                    let moves = || motion.as_ref().map(|motion| centre_of(motion, secs));
                    (*realm, *gm, at.or_else(moves).unwrap_or_default())
                })
                .collect();
            vd_core::law::Bodies::new(&stand)
        }))
    })
}

/// ★ A BODY'S OWN PULL ADDED TO ITS REALM'S FIELD (rulings B140, B143, PH15): the `G·M` word of the charter its parent
/// told it, at its centre — the field its occupants fall in — over whatever field its children already make. The word
/// is what the body IS; nothing here reads or writes where the body is (its place is its parent's statement, SL1).
#[must_use]
pub fn with_own_body(field: Option<vd_core::law::FieldFn>, gm_m3_s2: u64) -> vd_core::law::FieldFn {
    // ★ ONE `G·M` (PH-Q5, PH15): the star system reads this body's pull through the same function on the same word.
    let gm = vd_core::law::gm_of_word(gm_m3_s2);
    vd_core::law::FieldFn(std::sync::Arc::new(move |at, secs| {
        vd_core::law::point_mass_pull(gm, at)
            + field
                .as_ref()
                .map_or(vd_core::glam::DVec3::ZERO, |f| f.at(at, secs))
    }))
}

/// ★ THE STAR'S DIRECTION IN A HOME-SYSTEM BODY'S OWN AXES at `secs` since genesis (rulings B136 and B140): the star
/// system's closed form of the body's place and attitude, the star at the system's origin — what a gate or a stand tool
/// (the generator, never a realm) reads to seat a stand where the star stands at a height; the body's pole is its own `+Z`.
/// `None` for a body the home system does not move.
///
/// **Example.** The home planet at the clock's start: the star's direction in the ground's own axes, so the gate's circle
/// where the star stands 15° up is the circle the turning planet shows at that tick.
#[must_use]
pub fn sun_in_body(
    universe_seed: u64,
    body: vd_core::pose::RealmId,
    secs: f64,
) -> Option<vd_core::glam::DVec3> {
    let (_, movers) = home_system_boot(universe_seed);
    let row = movers
        .into_iter()
        .find(|(realm, _)| *realm == body)?
        .1
        .state_at(secs);
    let at = row
        .anchor()
        .delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
    Some(row.orientation.inverse() * -at.normalize())
}

/// The home planet's [`sun_in_body`].
#[must_use]
pub fn home_sun_in_body(universe_seed: u64, secs: f64) -> Option<vd_core::glam::DVec3> {
    let body = home_body(universe_seed)?;
    sun_in_body(
        universe_seed,
        vd_core::pose::RealmId::Planet(body.seed()),
        secs,
    )
}

/// The home system's world for a gate: its rows and its PLANETS' orbits by realm — slice 8s S6 reads
/// the airy planets' places at a tick to stand between two of them. The moons the system authors (ruling B137 Q2) are
/// satellites, not orbits about the system's origin, and are left out.
#[must_use]
pub fn home_system_world(
    universe_seed: u64,
) -> (
    Vec<vd_core::geometry::RealmRegion>,
    Vec<(
        vd_core::pose::RealmId,
        vd_physics::celestial::OrbitalElements,
    )>,
) {
    let (regions, movers) = home_system_boot(universe_seed);
    let planets = movers
        .into_iter()
        .filter_map(|(realm, motion)| motion.kepler_elements().map(|e| (realm, e)))
        .collect();
    (regions, planets)
}

/// ★ THE SOLVE WORDS OF A CHARTER (slice 8c stage C3): the charter's ONE mapping (`vd_client::surface::charter_words`,
/// which the client's surface laws read too since ruling B75) with the census's system age — shared by the shard's boot,
/// the cross-pin and the bench, so a field can never be read into the wrong word.
#[must_use]
pub fn solve_words_of(c: &vd_core::look::BodyCharter) -> vd_terrain::solve::SolveWords {
    vd_terrain::solve::SolveWords {
        age_yr: (vd_physics::taxonomy::SYSTEM_AGE_GYR * 1.0e9) as u64,
        ..vd_client::surface::charter_words(c)
    }
}

/// The home system's boot world: its rows and its movers, exactly as its shard builds them.
fn home_system_boot(
    universe_seed: u64,
) -> (
    Vec<vd_core::geometry::RealmRegion>,
    Vec<(vd_core::pose::RealmId, vd_physics::motion::Motion)>,
) {
    let config = vd_physics::worldgen::UniverseConfig::world(DEV.move_speed, DEV.tick_dt);
    let system_realm = vd_core::pose::RealmId::System(HOME_SYSTEM);
    let system_lineage = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
    let held = std::collections::BTreeSet::from([system_realm]);
    vd_physics::worldgen::shard_boot_world(
        universe_seed,
        &config,
        &held,
        system_realm,
        &system_lineage,
    )
}

/// ★ THE WORLD IDENTITY this process serves (slice 5): the declared tag and the measured self-check of
/// the home body, the two numbers a client must state at login.
///
/// # Errors
/// When the home body cannot be named: a world with no home planet is not a world to serve.
pub fn world_identity(universe_seed: u64) -> Result<vd_terrain::WorldIdentity, String> {
    let body = home_body(universe_seed).ok_or_else(|| {
        "the home system holds no round planet the generator can define".to_owned()
    })?;
    // ★ THROUGH THE GOLDEN FIELDS (slice 8c stage C4c): the artifact's read is part of the shape
    // both hosts must compute identically, so the self-check reads it from literals in the build.
    let fields = vd_terrain::home::home_golden_fields();
    vd_terrain::WorldIdentity::of(universe_seed, &body, Some(&fields)).ok_or_else(|| {
        "the home body cannot be self-checked: a golden key names no chunk".to_owned()
    })
}

pub fn durable_stamp(
    env: &EnvConfig,
    role: vd_core::store_stamp::StoreRole,
    epoch: vd_core::EpochId,
) -> Result<vd_core::store_stamp::StoreStamp, Box<dyn std::error::Error>> {
    // Read EXACTLY as every world-deriving process reads it, default included — a store labelled with a
    // seed the process did not actually boot would refuse the right file for the wrong reason.
    let seed: u64 = env.parse_or("VD_UNIVERSE_SEED", vd_physics::worldgen::HOME_SEED)?;
    Ok(vd_core::store_stamp::StoreStamp::new(
        role,
        seed,
        epoch,
        &vd_physics::worldgen::world_shape_constants(),
    ))
}

/// Cloud-ready k3d Slice 2 — the shared shard/gateway D-3 boot step (HR3: ONE place, so the two node bins
/// cannot drift on the footgun preflight or the derived config). Runs `enforce_cloud_preflight` (fail-loud on
/// ephemeral escapes / manual incarnation / a bad durable root / the dev auth key) then `resolve_d3`. MUST be
/// called BEFORE [`boot_mesh_and_replay`] — the preflight has to veto a manual `VD_PROCESS_INCARNATION` /
/// ephemeral boot-state escape BEFORE that resolves the M3 durable boot-counter (a durable action). The gateway
/// passes `Some(dev_auth_pubkey_bytes())`; the shard passes `None` (it has no auth key). Returns the resolved
/// D-3 config; the node reads `node_self_fence_grace` + `node_recheck` from it (the orchestrator's
/// `directory`/`liveness` fields are inert for a node role and ignored).
///
/// # Errors
/// Any cloud-profile violation or incoherent D-3 tuning (boxed, printed `Refusing to boot`).
pub fn resolve_node_d3(
    env: &EnvConfig,
    role: vd_io_prod::boot::NodeRole,
    dev_pubkey: Option<[u8; 32]>,
) -> Result<vd_io_prod::boot::ResolvedD3, Box<dyn std::error::Error>> {
    let profile = vd_io_prod::boot::enforce_cloud_preflight(env, dev_pubkey)?;
    let tick_hz: u32 = env.parse("VD_TICK_HZ")?;
    vd_io_prod::boot::resolve_d3(env, profile, role, tick_hz)
}

/// S3: resolve the k8s probe server config, or `None` if `VD_PROBE_ADDR` is unset (the in-process/parity rigs
/// stay byte-identical until they opt in — the dev cluster, the probe process test, and every cloud pod set
/// it). `VD_PROBE_STALL_TICKS` overrides the wedge budget (defaults to [`ProbeTuning::DEFAULT`]); a present but
/// `< 2` value fails LOUD via `validate()`. NOT folded into `resolve_d3` — a probe is a different concern with
/// no inert/split-brain hazard, and it is meaningful in DevTest too (the process tests curl it).
///
/// # Errors
/// A malformed `VD_PROBE_ADDR` / `VD_PROBE_STALL_TICKS`, or a stall budget `< 2`.
pub fn resolve_probe(
    env: &EnvConfig,
) -> Result<Option<(SocketAddr, vd_node::health::ProbeTuning)>, Box<dyn std::error::Error>> {
    let Ok(addr_str) = env.string("VD_PROBE_ADDR") else {
        return Ok(None);
    };
    if addr_str.trim().is_empty() {
        return Ok(None);
    }
    let addr: SocketAddr = env.parse("VD_PROBE_ADDR")?;
    let tuning = vd_node::health::ProbeTuning {
        stall_deadline_ticks: env.parse_or(
            "VD_PROBE_STALL_TICKS",
            vd_node::health::ProbeTuning::DEFAULT.stall_deadline_ticks,
        )?,
    };
    tuning.validate()?;
    Ok(Some((addr, tuning)))
}

/// RLM RG-4: resolve the admin HTTP bind, or `None` if `VD_ADMIN_ADDR` is unset or empty (every
/// in-process/parity rig stays byte-identical until it opts in; the demand cluster + every cloud pod set it).
/// Twin of [`resolve_probe`] — a different concern (a read-only observability endpoint, no inert/split-brain
/// hazard), meaningful in DevTest too (the demand-login e2e curls the gateway's snapshot).
///
/// # Errors
/// A malformed `VD_ADMIN_ADDR`.
pub fn resolve_admin(env: &EnvConfig) -> Result<Option<SocketAddr>, Box<dyn std::error::Error>> {
    let Ok(addr_str) = env.string("VD_ADMIN_ADDR") else {
        return Ok(None);
    };
    if addr_str.trim().is_empty() {
        return Ok(None);
    }
    Ok(Some(env.parse("VD_ADMIN_ADDR")?))
}

/// R-6d3b-2b: THE one node boot sequence shared by `shard.rs` + `gateway.rs` (HR3 — no per-kind fork). It
/// (1) resolves the process incarnation EXACTLY ONCE (finding C — a second [`resolve_process_incarnation`]
/// would double-increment the durable BootCounter), (2) opens the durable outbox (`Some` iff `VD_OUTBOX_PATH`
/// is set) + wraps it as the cloneable `SharedOutbox`, (3) spawns the mesh WITH the sink (the
/// durable-before-send gate LIVE), then (4) REPLAYS the retained rows BEFORE the transport is handed to
/// `build_app`. Returns the transport + `MeshControl`; the caller MUST keep the control AND the owning tokio
/// runtime alive for the whole tick loop (dropping control closes the endpoint; dropping the runtime stops the
/// tasks of the links and their lanes).
///
/// The replay fences on DURABILITY (block A submit), NOT DELIVERY (block C QUIC send) — so it does NOT hang
/// on peers down at boot; their rows are RETAINED, and their lanes send them when a link stands. A poison
/// or roster-gone row is QUARANTINED (RETAINED + loud-counted) and the boot PROCEEDS (RC-2a) — one bad row
/// never wedges the node; only a transient wedge (`LaneStuck`/`LaneDead`/`FenceTimeout`) refuses to boot.
///
/// # Errors
/// A bad incarnation source; an unopenable/non-durable outbox path; a `spawn_mesh` failure; or a replay that
/// hits a transient wedge.
///
/// `link_idle`: how long a silent link to another computer lives ([`vd_io_prod::boot::ResolvedD3::link_idle`]).
pub fn boot_mesh_and_replay(
    env: &EnvConfig,
    runtime: &tokio::runtime::Handle,
    trust: &vd_io_prod::trust::ClusterTrust,
    link_idle: Duration,
) -> Result<
    (
        vd_io_prod::mesh::MeshTransport,
        vd_io_prod::mesh::MeshControl,
    ),
    Box<dyn std::error::Error>,
> {
    use vd_io_prod::mesh::{MeshConfig, spawn_mesh};

    let local = env.node_id("VD_NODE_ID")?;
    let peers = env.peer_book("VD_PEERS")?;
    let new_incarnation = resolve_process_incarnation(env)?; // FINDING C: resolve ONCE, thread everywhere

    let shared: Option<vd_io_prod::outbox::SharedOutbox> = open_node_outbox(env)?.map(|ob| {
        std::sync::Arc::new(std::sync::Mutex::new(
            Box::new(ob) as Box<dyn vd_io_prod::outbox::OutboxSink + Send>
        ))
    });

    let (mut transport, control) = spawn_mesh(
        runtime,
        trust,
        &MeshConfig {
            idle_timeout: link_idle,
            ..MeshConfig::new(
                local,
                env.parse("VD_BIND")?,
                peers.clone(),
                env.parse("VD_OUTBOUND_CAP")?,
                new_incarnation,
                world_generation(),
            )
        },
        shared.clone(),
    )?;

    // Boot replay BEFORE `build_app` consumes the transport (a lane starts with its first frame).
    if let Some(sh) = shared.as_ref() {
        let counts = vd_io_prod::outbox::replay_outbox(sh, &mut transport, &peers)?;
        if counts.replayed > 0 || counts.quarantined > 0 {
            tracing::info!(
                replayed = counts.replayed,
                quarantined = counts.quarantined,
                "boot replay: re-drove retained durable outbox rows (quarantined rows RETAINED for next boot)"
            );
        }
    }
    Ok((transport, control))
}

/// Spawn the peer-address AUTO-RESOLVER IFF `VD_PEER_HOSTS` is set — the production caller of
/// [`vd_io_prod::mesh::spawn_peer_resolver`] that re-plumbs a rescheduled BOOKED peer (new pod IP, same DNS
/// name) for INITIATED traffic. The cloud deploy sets `VD_PEER_HOSTS` (docker/entrypoint.sh); every in-process
/// / dev / parity rig leaves it UNSET, so this is a no-op — byte-identical to today. HR3: the ONE resolver
/// wiring shared by every node bin (shard / gateway / orchestrator). The default re-resolve interval
/// ([`vd_io_prod::mesh::DEFAULT_PEER_RERESOLVE_INTERVAL`], 500 ms) is well under the cloud confirmed-dead
/// liveness window, so a rescheduled peer is re-plumbed before the saga declares it dead — coherent by
/// construction (not a tunable, so no boot cross-check is owed).
///
/// # Errors
/// A MALFORMED `VD_PEER_HOSTS`, or a host for a peer NOT booked in `VD_PEERS` (a config drift), fails LOUD;
/// absence is a clean no-op.
pub fn spawn_peer_resolver_if_configured(
    env: &EnvConfig,
    runtime: &tokio::runtime::Handle,
    control: std::sync::Arc<vd_io_prod::mesh::MeshControl>,
    shutdown: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<(), Box<dyn std::error::Error>> {
    let hosts = match env.peer_hosts("VD_PEER_HOSTS") {
        Ok(hosts) => hosts,
        // Absent ⇒ no auto-resolver (in-process / dev / parity rigs) — byte-identical to today.
        Err(vd_io_prod::runtime::ConfigError::Missing(_)) => return Ok(()),
        // Present but malformed ⇒ fail loud (never a silent mis-parse).
        Err(other) => return Err(Box::new(other)),
    };
    // Drift guard: every re-resolved peer MUST be booked in VD_PEERS — a host for an unbooked peer is a config
    // bug (the auto-resolver only re-plumbs booked peers; it never invents a dial target).
    let booked = env.peer_book("VD_PEERS")?;
    for id in hosts.keys() {
        if !booked.contains_key(id) {
            return Err(format!(
                "VD_PEER_HOSTS lists peer {} which is not in VD_PEERS — the auto-resolver only re-plumbs booked peers",
                id.0
            )
            .into());
        }
    }
    let resolver: std::sync::Arc<dyn vd_io_prod::mesh::AddrResolver> =
        std::sync::Arc::new(vd_io_prod::mesh::SystemDnsResolver);
    vd_io_prod::mesh::spawn_peer_resolver(
        runtime,
        control,
        hosts,
        resolver,
        vd_io_prod::mesh::PeerResolveTuning::default(),
        shutdown,
    );
    Ok(())
}

/// The env every node shares (trust bundle + transport knobs + the per-launch process incarnation).
#[must_use]
pub fn common_env(trust_dir: &str, p: &DevClusterParams) -> Vec<(&'static str, String)> {
    // ★ WHERE A REALM'S OWN FILE GOES (D-MOVE-2). The slot's work directory, which is the trust
    // directory's parent — so a realm's store is reaped by `down` with everything else, exactly as the
    // orchestrator's is.
    //
    // The DIRECTORY is common to every node; the FILENAME is the realm's own, built by the shard from
    // its own name. That split is deliberate: one place decides where files live, and one place decides
    // what a realm's file is called, so a writer and a reader cannot disagree about either.
    // ★ THE REALMS' MEMORY OUTLIVES THE SLOT (2026-09-22, the on-foot ground): `down` reaps the slot's
    // work directory whole, and the realm stores lived in it — so every restart forgot every planet's
    // solved artifact, the first login after it re-solved the home planet for 165 s, and no ground
    // existed for anyone meanwhile (the owner: "no land is loading till I'm boarded"). The stores now
    // live in a `realms/<slot>` directory BESIDE the work directory, which `down` leaves alone; a
    // store from another world or generator is refused by its label and re-solved, never misread.
    let realm_store_dir = realm_store_dir(
        std::path::Path::new(trust_dir)
            .parent()
            .unwrap_or_else(|| std::path::Path::new(".")),
    )
    .display()
    .to_string();
    let mut env = vec![
        ("VD_TRUST_DIR", trust_dir.to_owned()),
        ("VD_REALM_STORE_DIR", realm_store_dir),
        str_pair("VD_OUTBOUND_CAP", p.outbound_cap),
        str_pair("VD_TICK_HZ", p.tick_hz),
        str_pair("VD_PROCESS_INCARNATION", launch_incarnation()),
        // Step 5 slice B — every shard of THE (armed) world must carry the hand-off hold budget or
        // refuse to boot; only the shard bin reads the key, and it is deliberately NOT a spawn-anchor
        // harvest key, so a demand orchestrator still hands its children `handoff_hold_anchor`'s
        // value (the same derivation, from its own live tunings).
        static_handoff_hold_env(p),
    ];
    // D-WORLD-2 cure — every STATICALLY launched shard flies the armed crossing re-drive posture.
    // A static cluster hosts a SUBSET of THE world, which is exactly where an unresolved-dest
    // crossing bites (an unhosted realm's head can NEVER resolve), so the static path derives the
    // same pair the demand orchestrator hands its spawned children — from the default saga budget a
    // static cluster runs (its orchestrator env sets no VD_SAGA_* override).
    env.extend(crossing_redrive_env(&vd_sim::saga::SagaTuning::default()));
    env
}

/// THE CROSSING RE-DRIVE PAIR every shard boots with (the D-WORLD-2 cure): the request ttl and the
/// re-drive budget that turn an unresolved-dest crossing drop from a PERMANENT STRAND (latched
/// forever, no reply, no re-emit) into a bounded self-heal — re-drive `budget` times at the `ttl`
/// cadence, then abort locally, clear the latch, and let the entity's next crossing fire. DERIVED on
/// the launcher, never a literal, from the deployment's SAGA deadlines (the only inputs it has):
/// `ttl = abort + POST_COMMIT_STEPS·redrive + 1` (strictly outlasting the worst HEALTHY saga resolve,
/// so a re-drive never races a live-but-slow saga — [`vd_sim::saga::derive_request_ttl_ticks`]) and
/// `budget = abort / redrive` (the saga's own patience ratio —
/// [`vd_sim::saga::derive_crossing_redrive_budget`]). The static launcher feeds the default budget
/// ([`common_env`]); a DEMAND orchestrator feeds its LIVE budget into its spawn anchors, so the two
/// launch modes cannot disagree with the saga tuning they actually run.
///
/// ★ AND THE ROWS' LIFE W (slice 2's part 2d; ruling PH49; the step 1 plan's §3.65 item 5.3 and §3.68 item 1): how long
/// a shard keeps a hand-over's rows, and how long a placing step waits for its head and a crossing for its dot,
/// `32 · redrive` ([`vd_sim::saga::derive_rows_life_ticks`]), from the same deadlines.
#[must_use]
pub fn crossing_redrive_env(saga: &vd_sim::saga::SagaTuning) -> [(&'static str, String); 3] {
    [
        (
            "VD_CROSSING_TTL_TICKS",
            vd_sim::saga::derive_request_ttl_ticks(saga).to_string(),
        ),
        (
            "VD_CROSSING_REDRIVE_BUDGET",
            vd_sim::saga::derive_crossing_redrive_budget(saga).to_string(),
        ),
        // ★ Slice 2's part 2d (the step 1 plan's §3.65 item 5.3): the rows' life W from the same saga deadlines.
        (
            "VD_ROWS_LIFE_TICKS",
            vd_sim::saga::derive_rows_life_ticks(saga).to_string(),
        ),
    ]
}

/// ★ THE DEADLINES OF THE HAND-OVERS, read once for the two programs that hold them (F8-15e, a review's finding; ruling
/// PH83; the step 1 plan's §3.123): the orchestrator runs its hand-overs by them, and the gateway keeps a word about where
/// a realm stands for as long as a hand-over can ask for it (`AskTuning::derive`). The keys are
/// `VD_SAGA_REDRIVE_DEADLINE` and `VD_SAGA_ABORT_DEADLINE`, with the documented values of `vd_sim::saga` where a key is
/// not there. The orchestrator and the gateway must read the same values.
///
/// # Errors
/// A key that is present and does not parse, and a pair that `SagaTuning::validate` refuses.
pub fn resolve_saga_tuning(
    env: &EnvConfig,
) -> Result<vd_sim::saga::SagaTuning, Box<dyn std::error::Error>> {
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
    Ok(saga)
}

/// ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (d) and (e)): THE REALM MANAGER'S TIMES, read once for the two
/// programs that hold them. The orchestrator decides with them, and the gateway keeps a login waiting by them
/// (`SeedInjectorConfig::bootstrap_ttl_from_rlm`), so the gateway never gives up a login while the orchestrator still waits
/// for the shard that closes. The two times of a stop are the launcher's own, and the bound for the stop's word counts
/// them.
///
/// The keys: `VD_BOOT_TICKS_P99` (the MEASURED boot of a shard floors the launch limit; 0: the ~3 s default),
/// `VD_REALM_SETTLE_TICKS` (a small margin after a boot; 0), `VD_REALM_DRAIN_GRACE_MS` (how long a stopped shard may take
/// to say that it closes; 3 s) and `VD_REALM_CLOSE_GRACE_MS` (how long it may take to close then; 30 s). The orchestrator
/// and the gateway must read the same values. Without `demand` the tuning is the INERT default.
///
/// # Errors
/// A key that is present and does not parse.
pub fn realm_budget(
    env: &EnvConfig,
    demand: bool,
    tick_hz: u32,
) -> Result<(vd_sim::rlm::RlmTuning, proc_launch::StopTimes), ConfigError> {
    let stop = stop_times(env)?;
    let mut rlm = vd_node::rlm_runtime::resolve_rlm_tuning(
        demand,
        tick_hz,
        env.parse_or("VD_BOOT_TICKS_P99", 0)?,
        env.parse_or("VD_REALM_SETTLE_TICKS", 0)?,
    );
    if demand {
        rlm.stop_ttl_ticks = vd_sim::rlm::stop_ttl_ticks(tick_hz, stop.answer, stop.close);
    }
    Ok((rlm, stop))
}

/// The two times of a stop, as this process's environment states them (the keys: [`realm_budget`]). The orchestrator and
/// the cluster tool stop a shard by the same two.
///
/// # Errors
/// A key that is present and does not parse.
pub fn stop_times(env: &EnvConfig) -> Result<proc_launch::StopTimes, ConfigError> {
    let ms = |key: &str, default: Duration| {
        let default = u64::try_from(default.as_millis()).unwrap_or(u64::MAX);
        env.parse_or(key, default).map(Duration::from_millis)
    };
    let default = proc_launch::StopTimes::default();
    Ok(proc_launch::StopTimes {
        answer: ms("VD_REALM_DRAIN_GRACE_MS", default.answer)?,
        close: ms("VD_REALM_CLOSE_GRACE_MS", default.close)?,
    })
}

/// RLM RG-4: the shard-spawn boot anchors a DEMAND orchestrator carries in its OWN env — the 5 must-parse
/// params a forked shard consumes inside `spawn_realm` (a shard refuses to boot without them). The
/// orchestrator's [`spawn_anchors_from_env`] harvest forwards each to every demand-spawned child. In a static
/// cluster these already ride each shard's [`shard_env`]; a demand orchestrator has NO static shard, so it
/// must carry them itself. (`VD_TRUST_DIR`/`VD_TICK_HZ`/`VD_OUTBOUND_CAP` already ride [`common_env`], and the
/// seed + boot horizon ride the demand orchestrator arm directly — see [`orchestrator_env`].)
#[must_use]
pub fn shard_spawn_anchor_env(p: &DevClusterParams) -> Vec<(&'static str, String)> {
    vec![
        str_pair("VD_TICK_DT", p.tick_dt),
        str_pair("VD_SPEED", p.move_speed),
        str_pair("VD_SNAPSHOT_BUDGET", p.snapshot_budget),
        str_pair("VD_MINT_SEED", p.mint_seed),
        str_pair("VD_INPUT_LOG_CAP", p.input_log_cap),
    ]
}

/// THE HAND-OFF BUDGET a STATICALLY launched shard boots with (Step 5 slice B). Since the one-world
/// change every shard boots THE world, whose interest bands are ARMED — and an AoI-armed shard now
/// REFUSES to boot with a zero hold budget (the shard-side boot fence): a source that falls silent
/// about a departing occupant while its parent still counts on it is the gap the hand-off ledger
/// closes, and a fence beats running half a ledger. A DEMAND cluster's shards inherit the value from
/// [`handoff_hold_anchor`]; a static launcher has no orchestrator spawn-env to inherit from, so it
/// states the SAME derivation here — `derive_arrival_shield_ticks` over the armed RLM windows at this
/// cluster's tick rate and the default saga budget, the identical two inputs the demand path reads —
/// so the two launch modes cannot disagree about the one duration a hand-off has.
///
/// ★ The gateway is told too (F8-16b): how far each computer's clock goes on past the orchestrator's newest word is derived
/// from it ([`clock_bounds`]), and one that nobody told stands where a word is late.
#[must_use]
pub fn static_handoff_hold_env(p: &DevClusterParams) -> (&'static str, String) {
    let rlm = vd_node::rlm_runtime::resolve_rlm_tuning(true, p.tick_hz, 0, 0);
    let saga = vd_sim::saga::SagaTuning::default();
    (
        "VD_HANDOFF_HOLD_TICKS",
        vd_sim::rlm::derive_arrival_shield_ticks(&rlm, &saga).to_string(),
    )
}

/// RLM RG-4 — the DEMAND orchestrator's env: orchestrator + gateway ONLY. NO static shard is booked (the
/// only shard is demand-spawned at runtime), NO `VD_STATIC_FOREST` and NO `VD_ROSTER` (nothing static to
/// re-home onto), and the reconciler is ARMED (`VD_DEMAND=1`, mutually exclusive with the static forest). It
/// carries every [`shard_spawn_anchor_env`] param + the universe seed + the predictive boot horizon + the RLM
/// port band in its OWN env, so its [`spawn_anchors_from_env`] harvest can boot a demand-spawned shard. The
/// gateway asks this orchestrator for that shard's address.
fn demand_orchestrator_env(
    a: &ClusterAddrs,
    p: &DevClusterParams,
    store_path: &str,
) -> Vec<(&'static str, String)> {
    let mut env = vec![
        str_pair("VD_NODE_ID", ORCH.0),
        str_pair("VD_BIND", a.orchestrator),
        ("VD_PEERS", book(&[(GATEWAY, a.gateway)])), // NO shard — it does not exist until demand spawns it.
        str_pair("VD_EPOCH", p.epoch),
        ("VD_CLOCK_PEERS", GATEWAY.0.to_string()), // drive the universe clock to the gateway (the one booked follower).
        str_pair("VD_LEASE_TTL", p.lease_ttl),
        str_pair("VD_ADMIN_ADDR", a.admin),
        str_pair("VD_PROBE_ADDR", a.orchestrator_probe),
        ("VD_STORE_PATH", store_path.to_owned()),
        ("VD_STORE_EPHEMERAL_OK", "1".to_owned()),
        // ARM the reconciler. NO VD_STATIC_FOREST (the XOR gate the bin fail-loud-checks): an armed sweep atop
        // externally pre-spawned static heads would reap them (they carry no demand cell).
        ("VD_DEMAND", "1".to_owned()),
        str_pair("VD_UNIVERSE_SEED", p.universe_seed),
        // RLM realistic-demo Slice 3: a demand cluster is a VISUAL-DEMAND cluster — the compressed-real
        // 5-planet Kepler geometry with the per-realm AoI band LIVE, so a MOVING occupant's
        // `evaluate_realm_aoi` spins a child realm up as it crosses into visibility (angular size ≥ θ_min) and
        // reaps it as it falls back out (the whole point of the demand loop). `spawn_anchors_from_env`
        // forwards this to every demand-spawned shard (VD_SPEED + VD_TICK_DT — the band's occupant-speed/tick
        // inputs — already ride the anchors). A STATIONARY login (rlm_demand_login) lands at the star (System
        // 7): the inner planets already IN visibility spin up, the outer ones are culled — no spurious demand
        // beyond what is genuinely in view.
        str_pair("VD_BOOT_TICKS_P99", p.boot_ticks_p99),
        str_pair("VD_RLM_FIRST_PORT", RLM_DEMAND_FIRST_PORT),
        str_pair("VD_RLM_PORT_LIMIT", RLM_DEMAND_PORT_LIMIT),
    ];
    // The 5 shard-spawn anchors the orchestrator's harvest forwards to every demand-spawned child.
    env.extend(shard_spawn_anchor_env(p));
    env
}

/// The orchestrator's node-specific env (directory + clock + admin + the D-6 durable Store). `store_path`
/// is the redb file location (REQUIRED by the bin — no in-memory fallback). Dev/test clusters store under a
/// $TMPDIR work dir cleaned by `down`, so this also sets `VD_STORE_EPHEMERAL_OK` to clear the bin's HR1
/// persistent-volume guard (a production deploy builds its env elsewhere with a real volume + no opt-in).
#[must_use]
pub fn orchestrator_env(
    a: &ClusterAddrs,
    p: &DevClusterParams,
    store_path: &str,
    shape: ClusterShape,
) -> Vec<(&'static str, String)> {
    // RLM RG-4: the demand cluster is a wholly different roster (orchestrator + gateway only) — not the static
    // fan-out below, which always books a shard + marks VD_STATIC_FOREST.
    if shape.is_demand() {
        return demand_orchestrator_env(a, p, store_path);
    }
    // ONE data fan-out (HR3): in a MULTI-shard cluster the orchestrator INITIATES realm-grants /
    // re-home to every extra realm-shard, so it books them AND drives the universe clock to each (a
    // follower whose clock never advances can never win its realm lease). Each extra shard is ALSO
    // added to `VD_ROSTER` (the D-37 re-home candidate set; the crossing itself resolves via the
    // directory head, NOT the roster — see the bin note). In Single mode the list is EMPTY — these
    // keys are byte-identical to the pre-Track-R env. The peer/clock/roster lists GROW with the shape
    // (data, no per-kind branch): Dual adds the galaxy; Chain adds galaxy + inner planet + sibling.
    let extra_shards: Vec<(NodeId, SocketAddr)> = realm_shards(shape, a, p)
        .iter()
        .map(|s| (s.node, s.quic))
        .collect();
    let mut peers = vec![(GATEWAY, a.gateway), (SHARD, a.shard)];
    peers.extend_from_slice(&extra_shards);
    let mut clock_ids = vec![GATEWAY.0, SHARD.0];
    clock_ids.extend(extra_shards.iter().map(|(id, _)| id.0));
    let clock_peers = clock_ids
        .iter()
        .map(u64::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let mut env = vec![
        str_pair("VD_NODE_ID", ORCH.0),
        str_pair("VD_BIND", a.orchestrator),
        ("VD_PEERS", book(&peers)),
        str_pair("VD_EPOCH", p.epoch),
        ("VD_CLOCK_PEERS", clock_peers),
        str_pair("VD_LEASE_TTL", p.lease_ttl),
        str_pair("VD_ADMIN_ADDR", a.admin),
        str_pair("VD_PROBE_ADDR", a.orchestrator_probe),
        ("VD_STORE_PATH", store_path.to_owned()),
        ("VD_STORE_EPHEMERAL_OK", "1".to_owned()),
        // RLM 5f: every harness shape STATICALLY pre-spawns its shards (each self-grants a realm head the
        // orchestrator did not demand), so an ARMED demand reconciler would reap them. Mark the static-boot
        // mode so the orchestrator's `VD_DEMAND` XOR `VD_STATIC_FOREST` gate fails loud on a misconfig; inert
        // while `VD_DEMAND` is unset (byte-identical). 5f-4's root-chain demand boot omits this marker.
        ("VD_STATIC_FOREST", "1".to_owned()),
    ];
    if !extra_shards.is_empty() {
        // The D-37 re-home candidate SET: every extra shard the orchestrator may re-home an orphan onto.
        // `select_rehome_target` is realm-BLIND (lowest live capable node) — a D-37 concern, NOT the
        // crossing (which resolves `head(Realm(to_realm))`, HR3-clean). For the crossing this roster's only
        // job is that each dest is a known re-home target; the head resolution comes from its realm grant.
        env.push((
            "VD_ROSTER",
            extra_shards
                .iter()
                .map(|(id, _)| id.0.to_string())
                .collect::<Vec<_>>()
                .join(","),
        ));
    }
    env
}

/// RLM RG-4 — the DEMAND gateway's env. Books ONLY the orchestrator — NO shard, because the home shard is
/// demand-spawned at runtime: it greets the gateway (RG-0..3), and the gateway asks the orchestrator for its
/// address the first time that it has something to say to it. NO CLIENT either: a client has no address
/// (see [`gateway_env`]). `VD_DEMAND=1` arms the gateway's dynamic-home login route (a login emits a
/// `RealmDemand`, waits for the just-spawned home head, and routes to the dynamically-minted node).
/// `VD_SHARD` stays [`SHARD`] as the login-home DEFAULT id — the dynamic-home resolve supersedes it
/// per-login, but the bin still parses the key.
fn demand_gateway_env(
    a: &ClusterAddrs,
    auth_pubkey_hex: &str,
    p: &DevClusterParams,
) -> Vec<(&'static str, String)> {
    let peers = vec![(ORCH, a.orchestrator)]; // NO shard booked — the orchestrator answers for its address.
    let mut env = vec![
        str_pair("VD_NODE_ID", GATEWAY.0),
        str_pair("VD_BIND", a.gateway),
        ("VD_PEERS", book(&peers)),
        str_pair("VD_ORCH", ORCH.0),
        str_pair("VD_SHARD", SHARD.0),
        ("VD_AUTH_PUBKEY", auth_pubkey_hex.to_owned()),
        // ★ THE GATEWAY MUST WAIT AS LONG AS THE ORCHESTRATOR (2026-08-29). Without this the gateway
        // kept the fallback three-second budget while the orchestrator was told the real one, so it
        // Closed healthy logins whose shard was still booting — and its own error message blamed the
        // realm. The two sides derive their windows from the SAME measured number or they disagree.
        str_pair("VD_BOOT_TICKS_P99", p.boot_ticks_p99),
        str_pair("VD_SESSION_SEED", p.session_seed),
        str_pair("VD_MAX_SESSIONS", p.max_sessions),
        str_pair("VD_MAX_BUFFERED_INPUTS", p.max_buffered_inputs),
        str_pair("VD_PROBE_ADDR", a.gateway_probe),
        static_handoff_hold_env(p),
        ("VD_DEMAND", "1".to_owned()), // arm the dynamic-home login route + the trusted seed injector.
    ];
    env.extend(world_env(p));
    if let Some(admin) = a.gateway_admin {
        env.push(str_pair("VD_ADMIN_ADDR", admin));
    }
    env
}

/// The inputs a node needs to BUILD THE WORLD — required by any node that answers a spatial question.
///
/// A shard has carried these forever (it integrates motion with them). The gateway needs them too and did
/// not have them: it decides which realm a login lands in, and it was doing that against a hardcoded
/// walk-scale world while the shards ran whatever `VD_UNIVERSE_SCALE` said — the login side and the
/// simulating side describing different universes from the same seed. Shared here so the two node kinds
/// cannot be handed different numbers by being edited in different places.
///
/// (`VD_UNIVERSE_SCALE` is deliberately absent: it is exported cluster-wide and inherited by every spawned
/// node, so listing it here would make one value have two sources.)
#[must_use]
fn world_env(p: &DevClusterParams) -> [(&'static str, String); 2] {
    [
        str_pair("VD_TICK_DT", p.tick_dt),
        str_pair("VD_SPEED", p.move_speed),
    ]
}

/// The gateway's node-specific env. NO CLIENT IS EVER BOOKED HERE. A client has no address: the gateway
/// answers it over the connection that the client itself dialed, and all that the gateway holds for it ends
/// with that connection (the step 1 plan's §3.118 item 3 (e)). A booked (dialed) lane would find a restarted
/// client at the same address and would send the dead process's frames — an old Welcome and old subscriptions
/// — into the new process, which is half of the vanished-client wedge. The mesh refuses a client that names a
/// booked computer. The client still binds its own QUIC port, because it needs an endpoint to dial FROM.
#[must_use]
pub fn gateway_env(
    a: &ClusterAddrs,
    auth_pubkey_hex: &str,
    p: &DevClusterParams,
    shape: ClusterShape,
) -> Vec<(&'static str, String)> {
    // RLM RG-4: the demand gateway books no static shard — a wholly different roster from the static fan-out.
    if shape.is_demand() {
        return demand_gateway_env(a, auth_pubkey_hex, p);
    }
    // ONE data fan-out (HR3): in a MULTI-shard cluster the gateway must BOOK every extra realm-shard
    // (to route a transferred client's inputs / cut-drains onto it — the durable session-route swap at
    // `CommitAuthority` migrates the route to each successive source shard, so ALL of them must be
    // dialable) AND class each as a KNOWN shard (`VD_KNOWN_SHARDS`, consumed by the gateway bin's
    // `known_shards` set) so a shard→gateway frame reaches `on_shard_frame` instead of dropping as an
    // unknown peer. `VD_SHARD` (the LOGIN shard) stays SHARD in every mode. In Single mode neither an
    // extra peer nor `VD_KNOWN_SHARDS` is emitted — byte-identical to the pre-Track-R env. The lists
    // GROW with the shape (data, no per-kind branch): Dual adds the galaxy; Chain adds galaxy + inner
    // planet + sibling.
    let extra_shards: Vec<(NodeId, SocketAddr)> = realm_shards(shape, a, p)
        .iter()
        .map(|s| (s.node, s.quic))
        .collect();
    let mut peers = vec![(ORCH, a.orchestrator), (SHARD, a.shard)];
    peers.extend_from_slice(&extra_shards);
    let mut env = vec![
        str_pair("VD_NODE_ID", GATEWAY.0),
        str_pair("VD_BIND", a.gateway),
        ("VD_PEERS", book(&peers)),
        str_pair("VD_ORCH", ORCH.0),
        str_pair("VD_SHARD", SHARD.0),
        ("VD_AUTH_PUBKEY", auth_pubkey_hex.to_owned()),
        str_pair("VD_SESSION_SEED", p.session_seed),
        str_pair("VD_MAX_SESSIONS", p.max_sessions),
        str_pair("VD_MAX_BUFFERED_INPUTS", p.max_buffered_inputs),
        str_pair("VD_PROBE_ADDR", a.gateway_probe),
        static_handoff_hold_env(p),
    ];
    env.extend(world_env(p));
    // RLM RG-4: the gateway publishes its /admin/snapshot (GatewayView) ONLY where the cluster booked an
    // admin bind (the Demand cluster + cloud pods). `None` ⇒ no VD_ADMIN_ADDR ⇒ byte-identical.
    if let Some(admin) = a.gateway_admin {
        env.push(str_pair("VD_ADMIN_ADDR", admin));
    }
    if !extra_shards.is_empty() {
        // The gateway bin unions this into `known_shards` over the login `shard` (via `node_list`), so the
        // routable-shard roster is {SHARD, DEST[, GALAXY]} — every shard's frames are node-class dispatchable.
        env.push((
            "VD_KNOWN_SHARDS",
            extra_shards
                .iter()
                .map(|(id, _)| id.0.to_string())
                .collect::<Vec<_>>()
                .join(","),
        ));
    }
    env
}

/// The HOME stub-shard's node-specific env (realm + movement + snapshot budget). In a multi-shard
/// shape it also BOOKS every extra realm-shard so the cross-shard mesh can carry transfer traffic
/// (each shard books the others). In Single mode the peer book is byte-identical to the base `up`.
/// The home shard boots THE world's seed neighbourhood — its own 150 m shell IS the crossing
/// boundary; nothing is injected.
///
/// ★ THE SHARD CARRIES ITS DURABLE OUTBOX (foundation slice 4). `work_dir` is the slot's work
/// directory; the shard's outbox file is [`node_outbox_path`] inside it, one file per node id. A
/// shard says things nobody re-says for it — "this occupant left your interest" is sent once — so a
/// crash between the send and the acknowledgement used to lose the message and freeze a figure on a
/// player's screen. With the file open, the frame is on disk before it leaves and the next boot
/// re-drives it. The gateway is given none by decision: it holds only what it derived from others.
#[must_use]
pub fn shard_env(
    a: &ClusterAddrs,
    p: &DevClusterParams,
    shape: ClusterShape,
    work_dir: &std::path::Path,
) -> Vec<(&'static str, String)> {
    // The home shard books every OTHER realm-shard so the cross-shard mesh can carry transfer traffic
    // (each shard books the others). The list GROWS with the shape (ONE data fan-out, no per-kind
    // branch): Dual books the galaxy; Chain books galaxy + inner planet + sibling. In Single mode the
    // book is byte-identical to the pre-Track-R env.
    let mut peers = vec![(ORCH, a.orchestrator), (GATEWAY, a.gateway)];
    peers.extend(realm_shards(shape, a, p).iter().map(|s| (s.node, s.quic)));
    let mut env = vec![
        str_pair("VD_NODE_ID", SHARD.0),
        str_pair("VD_BIND", a.shard),
        ("VD_PEERS", book(&peers)),
        // No `VD_REALM_KIND`: the System-7 source shard is a System realm, which is the shard bin's
        // ABSENT-default (`realm_from_kind_seed("", seed) == System(seed)`) — so the env stays BYTE-IDENTICAL
        // to the pre-NODE-PER-REALM shard env (the process_parity/inert-parity gate), and the Forest's extra
        // realm-shards carry their non-System KIND via `realm_shard_env`.
        str_pair("VD_REALM_SEED", p.realm_seed),
        str_pair("VD_SPEED", p.move_speed),
        str_pair("VD_TICK_DT", p.tick_dt),
        str_pair("VD_ORCH", ORCH.0),
        str_pair("VD_MINT_SEED", p.mint_seed),
        str_pair("VD_INPUT_LOG_CAP", p.input_log_cap),
        str_pair("VD_REALM_RECHECK", p.realm_recheck),
        str_pair("VD_SNAPSHOT_BUDGET", p.snapshot_budget),
        str_pair("VD_PROBE_ADDR", a.shard_probe),
    ];
    // NO `VD_HELD_REALMS` in ANY shape: co-hosting retired with the --triple shape (NODE-PER-REALM —
    // every realm its own shard, every re-home a uniform CROSS-NODE saga). The shard bin keeps the
    // parse (a shape with no consumer is exactly what rotted into the CRITICAL — ledgered D-WORLD-6).
    env.extend(shard_outbox_env(work_dir, SHARD));
    env
}

/// The `VD_REALM_KIND` env token for a realm KIND (`system` | `planet` | `station` | `area` | `ship`). The
/// shard bin ([`crate`]'s `shard.rs`) reads this beside `VD_REALM_SEED` to build its `own_realm` of the
/// right KIND (NODE-PER-REALM) — before this a shard could only host `System(seed)`. Monomorphic (the
/// `RealmId` arm match covered here), reusing the `VD_HELD_REALMS` `realm_token` kind vocabulary; the seed
/// is irrelevant to the KIND token, so any seed of the wanted kind maps to the right word.
#[must_use]
pub fn realm_kind_token(realm: vd_core::pose::RealmId) -> &'static str {
    use vd_core::pose::RealmId;
    match realm {
        RealmId::System(_) => "system",
        RealmId::Planet(_) => "planet",
        RealmId::Station(_) => "station",
        RealmId::Area(_) => "area",
        RealmId::Star(_) => "star",
        RealmId::Ship(_) => "ship",
        // A galaxy and the universe become hostable realms at S9 — a galaxy owns its star systems and the
        // universe owns its galaxies — so each needs its own word here, not a borrowed one.
        RealmId::Galaxy(_) => "galaxy",
        RealmId::Universe => "universe",
    }
}

/// Parse a `VD_REALM_KIND` token + a `VD_REALM_SEED` into the shard's `own_realm` (the inverse of
/// [`realm_kind_token`]). A shard hosts EXACTLY ONE realm; its KIND is this token, its seed is `VD_REALM_SEED`.
/// ABSENT/empty token ⇒ `System(seed)` (the pre-NODE-PER-REALM default, so every legacy shard boot is
/// byte-identical). A `ship` kind is rejected here (a Ship realm keys on an entity id, not a seed — P8, never a
/// booted realm-shard).
///
/// # Errors
/// An unrecognized kind token.
pub fn realm_from_kind_seed(kind: &str, seed: u64) -> Result<vd_core::pose::RealmId, String> {
    use vd_core::pose::RealmId;
    match kind.trim() {
        "" | "system" => Ok(RealmId::System(seed)),
        "planet" => Ok(RealmId::Planet(seed)),
        "station" => Ok(RealmId::Station(seed)),
        "area" => Ok(RealmId::Area(seed)),
        "star" => Ok(RealmId::Star(seed)),
        // ★ THE TWO THAT BECAME HOSTABLE AT S9. A galaxy owns its star systems and the universe owns its
        // galaxies, so each can be a realm-shard's own realm. The universe ignores the seed because there
        // is exactly one — the token still carries a value so every kind reads as `kind:value`.
        "galaxy" => Ok(RealmId::Galaxy(seed)),
        "universe" => Ok(RealmId::Universe),
        other => Err(format!(
            "VD_REALM_KIND {other:?} is not one of system|planet|station|area|star|galaxy|universe (a \
             realm-shard hosts one seed-keyed realm; Ship realms key on an entity id and are never booted \
             as a realm-shard)"
        )),
    }
}

/// THE node-specific env for ONE extra realm-shard (galaxy / inner planet / sibling star), each
/// hosting EXACTLY its own realm (NO `VD_HELD_REALMS`) — the ONE builder every extra shard boots
/// through (HR3: one tooling, never a per-realm builder). Twin of [`shard_env`]: it books ORCH +
/// GATEWAY + the home shard + every OTHER realm-shard of the shape (each shard books the others so
/// the cross-shard mesh carries a re-home between any pair), and emits `VD_REALM_KIND` +
/// `VD_REALM_SEED` so the shard bin boots the right realm KIND. A DISTINCT mint per node (derived
/// from the home mint) so no two shards alias entity ids. NO boundary-file injection — the SEED
/// neighbourhood boots (`realm_neighbourhood_for(own)` = own + ancestors + DIRECT children), which is
/// how the containment detector fires each cross-node re-home. `work_dir` means what it means in
/// [`shard_env`]: the slot directory this shard's own durable outbox file lives in.
#[must_use]
pub fn realm_shard_env(
    a: &ClusterAddrs,
    p: &DevClusterParams,
    shape: ClusterShape,
    shard: RealmShard,
    work_dir: &std::path::Path,
) -> Vec<(&'static str, String)> {
    let mut peers = vec![
        (ORCH, a.orchestrator),
        (GATEWAY, a.gateway),
        (SHARD, a.shard),
    ];
    // Book every OTHER extra realm-shard (skip self) so each shard can mesh a transfer to any other.
    peers.extend(
        realm_shards(shape, a, p)
            .iter()
            .filter(|s| s.node != shard.node)
            .map(|s| (s.node, s.quic)),
    );
    // A distinct mint per node so no two shards ever alias an entity id. The galaxy/sibling shards
    // keep their HISTORIC offsets (`+12`/`+6`, matching the harness galaxy=23 / dest=17 vs home=11);
    // any other realm-shard derives from its node id above a BASE (`+100`) that clears the small
    // historic offsets — so the planet's node-id 6 never collides with the sibling's `+6`. All mints
    // pairwise distinct (asserted in `every_shape_names_only_realms_of_the_world`).
    const REALM_SHARD_MINT_BASE: u64 = 100;
    let mint = match shard.node {
        GALAXY => p.mint_seed.wrapping_add(12),
        SHARD_B => p.mint_seed.wrapping_add(6),
        other => p
            .mint_seed
            .wrapping_add(REALM_SHARD_MINT_BASE)
            .wrapping_add(other.0),
    };
    let mut env = vec![
        str_pair("VD_NODE_ID", shard.node.0),
        str_pair("VD_BIND", shard.quic),
        ("VD_PEERS", book(&peers)),
        str_pair("VD_REALM_KIND", realm_kind_token(shard.realm)),
        str_pair("VD_REALM_SEED", realm_seed_of(shard.realm)),
        str_pair("VD_SPEED", p.move_speed),
        str_pair("VD_TICK_DT", p.tick_dt),
        str_pair("VD_ORCH", ORCH.0),
        str_pair("VD_MINT_SEED", mint),
        str_pair("VD_INPUT_LOG_CAP", p.input_log_cap),
        str_pair("VD_REALM_RECHECK", p.realm_recheck),
        str_pair("VD_SNAPSHOT_BUDGET", p.snapshot_budget),
        str_pair("VD_PROBE_ADDR", shard.probe),
    ];
    // Its OWN outbox file, named by its node id in the same work dir (see `shard_env`) — a galaxy
    // shard and a planet shard in one slot never open one file.
    env.extend(shard_outbox_env(work_dir, shard.node));
    env
}

/// The seed a seed-keyed realm hosts (`VD_REALM_SEED`). A `Ship` realm has no seed (it keys on an entity id);
/// it is never a booted realm-shard, so it maps to 0 for token totality only.
fn realm_seed_of(realm: vd_core::pose::RealmId) -> u64 {
    use vd_core::pose::RealmId;
    match realm {
        RealmId::System(s)
        | RealmId::Planet(s)
        | RealmId::Station(s)
        | RealmId::Area(s)
        | RealmId::Star(s)
        | RealmId::Galaxy(s) => s,
        // Neither of these keys on a seed of its own. A ship keys on an entity id; the universe is one
        // thing and has no seed to key on. Both map to 0 for totality, and neither is a seed-keyed
        // realm-shard boot.
        RealmId::Ship(_) | RealmId::Universe => 0,
    }
}

// THE AUTHORED PLAYGROUND IS GONE (SL5) — the born-inside source shell, the two-box crossing
// playground, the seed-forest and visual-scale scene emitters, and the boundary-file override that
// planted them. Each was a second world a cluster could stand up in place of THE one. The LAST
// emitter (`write_world_regions` / `vd-devcluster emit-world-scene`, the `--realm-boxes` file) is
// DELETED too (Slice C1, window_lane.md §2.11 — D-LANE-6 🟩, owner decision 10 THE DRAW LAW): the
// client draws its world from the COMPOSED STREAM alone. One world, one source — the stream.

// ---- shell-safe value quoting ------------------------------------------------

/// POSIX-single-quote a value for safe emission into a `KEY=VALUE` line that a
/// shell will `eval`/source. Wraps in `'…'` and renders each embedded `'` as
/// `'\''`, so a path with spaces or shell metacharacters (e.g. a `$TMPDIR`
/// containing `$(…)`) can never word-split or inject.
#[must_use]
pub fn sh_quote(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('\'');
    for ch in value.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    out
}

// ---- shared process / net glue ----------------------------------------------

/// `127.0.0.1:port` — the ONE loopback-address constructor for the dev tooling (was
/// hand-inlined in every bin and test).
#[must_use]
pub fn loopback(port: u16) -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], port))
}

/// Reserve an ephemeral loopback UDP address (bind `:0`, read it back, drop) — the
/// QUIC bind addr a node/client will reuse. Inherently TOCTOU-racy, fine for the
/// local test/dev tiers. (One definition; was `reserve_addr`/`reserve_udp`.)
#[must_use]
pub fn reserve_udp_addr() -> SocketAddr {
    std::net::UdpSocket::bind("127.0.0.1:0")
        .expect("reserve udp")
        .local_addr()
        .expect("addr")
}

/// Reserve an ephemeral loopback TCP address (for an admin / dev-control port).
#[must_use]
pub fn reserve_tcp_addr() -> SocketAddr {
    std::net::TcpListener::bind("127.0.0.1:0")
        .expect("reserve tcp")
        .local_addr()
        .expect("addr")
}

// ---- the dev-control round-trip ------------------------------------------------

/// Read budget for one dev-control reply. Generous: the longest legitimate server-side
/// stall is a `wait-until`/`screenshot --at-tick` bounded by its own tick budget, and a
/// `record` paces up to 3600 frames; past this the CLIENT is wedged and the caller should
/// fail loud rather than hang forever.
pub const DEVCTL_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// ONE dev-control JSON-line round-trip (connect → one request line → one response line)
/// — the SINGLE definition of the wire framing the whole HR6 loop depends on, shared by
/// `vdctl`, the SCALE-1 load test, and the G-RENDER-SMOKE gate (was three hand copies
/// that could drift). A fresh connection per request, like `vdctl`. The read is bounded
/// by [`DEVCTL_READ_TIMEOUT`] so a wedged client can never hang the caller.
///
/// # Errors
/// A connect/IO failure, an empty reply (the client closed the connection), or an
/// undecodable response — each as a human-readable string.
pub fn dev_roundtrip(port: u16, request: &DevRequest) -> Result<DevResponse, String> {
    use std::io::{BufRead, BufReader, Write};
    let addr = loopback(port);
    let stream = std::net::TcpStream::connect(addr).map_err(|e| format!("connect {addr}: {e}"))?;
    stream
        .set_read_timeout(Some(DEVCTL_READ_TIMEOUT))
        .map_err(|e| format!("set read timeout: {e}"))?;
    let mut writer = stream
        .try_clone()
        .map_err(|e| format!("clone stream: {e}"))?;
    let mut line = serde_json::to_string(request).map_err(|e| e.to_string())?;
    line.push('\n');
    writer
        .write_all(line.as_bytes())
        .map_err(|e| format!("write: {e}"))?;
    writer.flush().ok();

    let mut reply = String::new();
    BufReader::new(stream)
        .read_line(&mut reply)
        .map_err(|e| format!("read: {e}"))?;
    if reply.trim().is_empty() {
        return Err("no response (client closed the connection)".to_owned());
    }
    // On a decode failure the reply's own bytes are the diagnosis (a JSON `null` where a number
    // was expected is how a NaN or an infinity travels), so the neighbourhood of every `null`
    // rides the error, bounded — the key stands just before its value.
    serde_json::from_str(reply.trim()).map_err(|e| {
        let text = reply.trim();
        let nulls: Vec<String> = text
            .match_indices("null")
            .take(DECODE_ERROR_NULLS_SHOWN)
            .map(|(i, _)| {
                let from = text
                    .char_indices()
                    .map(|(j, _)| j)
                    .rfind(|j| *j <= i.saturating_sub(DECODE_ERROR_NULL_CONTEXT))
                    .unwrap_or(0);
                text[from..i + 4].to_owned()
            })
            .collect();
        format!("decode response: {e} — the nulls in the reply: {nulls:?}")
    })
}

/// How many `null`s a decode error names, and how many bytes before each (the key and a little
/// of the row it sits in): enough to find the field, never the whole state.
const DECODE_ERROR_NULLS_SHOWN: usize = 24;
const DECODE_ERROR_NULL_CONTEXT: usize = 96;

// ---- the dev-cluster on-disk layout (ONE definition) ---------------------------

/// The runfile's filename inside a slot workdir — the atomic claim AND the durable kill
/// record (every PID in it is reaped by `down`, TERM→KILL by process group).
pub const RUNFILE_NAME: &str = "cluster.pids";
/// The mTLS trust-bundle dir name inside a slot workdir (generated by `up`).
pub const TRUST_DIR_NAME: &str = "trust";
/// The orchestrator's durable redb Store filename inside a slot workdir (D-6). Lives in the work dir so
/// `down`'s `remove_dir_all(work)` reaps it with the slot — ONE layout definition, shared by the launcher.
pub const ORCH_STORE_NAME: &str = "orchestrator.redb";
/// RLM Step 5e: the realm spawner's launch-ledger redb, a SIBLING of [`ORCH_STORE_NAME`] in the SAME dir
/// (so `down` reaps it too). A SEPARATE file/writer from the saga WAL — it isolates the write-ahead-
/// before-fork durability barrier and decouples launch fsyncs from the per-tick universe-clock barrier
/// (zero edits to the depth-1 D-6 writer core).
pub const LAUNCH_STORE_NAME: &str = "launch.redb";

/// The directory of the launched shards' logs, own files and outboxes, beside the launch ledger `ledger` (or beside the
/// orchestrator's store, its sibling): ONE place builds it, so the launcher and a tool that reads the ledger look at the
/// same files.
#[must_use]
pub fn realm_workdir(ledger: &std::path::Path) -> PathBuf {
    ledger.with_file_name("realm-logs")
}

/// ★ WHERE ONE NODE'S UNDELIVERED FRAMES GO (R-6d) — the ONE place the outbox filename is built.
///
/// Named by the NODE, in the slot's own work directory, so `down` reaps it with everything else and
/// two shards in one slot never open one file. A node's outbox holds what it has said and nobody has
/// acknowledged yet (the batch of a crate that flies to another realm, say), so the file belongs to the
/// node that owes the message, not to the realm the node hosts. The launcher takes the file of an ended
/// shard away ([`proc_launch`], rule B-7).
///
/// The twin of [`realm_store_path`]: one place decides WHERE files live, one place decides WHAT a
/// file is called, so a writer and a reader cannot disagree about either.
#[must_use]
pub fn node_outbox_path(dir: &std::path::Path, node: NodeId) -> String {
    dir.join(format!("outbox-{}.redb", node.0))
        .display()
        .to_string()
}

/// ★ A FORKED SHARD'S OWN BOOT-STATE DIR (foundation slice 5, 2026-09-06): the launcher's dir with one
/// sub-directory per node, so a dozen children under one orchestrator pod never share one boot counter
/// file. `None` when the launcher has no boot-state dir (the dev cluster mints incarnations from the
/// wall clock instead). Example: the orchestrator pod's `/var/lib/vd-boot/state` gives the system
/// shard `/var/lib/vd-boot/state/realm-1000`.
#[must_use]
pub fn child_boot_state_dir(
    anchors: &[(&'static str, String)],
    node: NodeId,
) -> Option<(&'static str, String)> {
    anchors
        .iter()
        .find(|(k, v)| (*k == "VD_BOOT_STATE_DIR") & !v.trim().is_empty())
        .map(|(_, dir)| {
            (
                "VD_BOOT_STATE_DIR",
                std::path::Path::new(dir)
                    .join(format!("realm-{}", node.0))
                    .display()
                    .to_string(),
            )
        })
}

/// The two keys that turn a shard's durable outbox ON, for a node in a dev/test slot work dir.
///
/// `VD_OUTBOX_EPHEMERAL_OK` rides along because every dev cluster and every process gate keeps its
/// slot under `$TMPDIR`, which the durability guard denies by default. A cloud shard sets neither key
/// here — its manifest names a path on the mounted volume and takes no escape.
fn shard_outbox_env(work_dir: &std::path::Path, node: NodeId) -> [(&'static str, String); 2] {
    [
        ("VD_OUTBOX_PATH", node_outbox_path(work_dir, node)),
        ("VD_OUTBOX_EPHEMERAL_OK", "1".to_owned()),
    ]
}

/// A process-tier test's own work directory (`$TMPDIR/<tag>-<pid>-work`), CLEARED and created here —
/// the twin of a dev-cluster slot's work dir. Every node file the test's cluster writes goes in it,
/// so two suites never open one shard's outbox, and a stale file from an earlier run can never be
/// replayed into this one.
///
/// # Panics
/// The directory cannot be created (a test with nowhere to write is a test that must fail loud).
#[must_use]
pub fn fresh_work_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("{tag}-{}-work", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("test work dir");
    dir
}

/// A slot's working directory (`$TMPDIR/vd-devcluster/slot-N`) — the SINGLE definition of
/// the launcher's on-disk layout (was re-derived inline by the launcher AND each process
/// smoke test, a silent-drift risk on the exact contract leak-freedom depends on).
#[must_use]
pub fn slot_workdir(slot: u16) -> PathBuf {
    std::env::temp_dir()
        .join("vd-devcluster")
        .join(format!("slot-{slot}"))
}

/// The slot's mTLS trust bundle dir (clients read it via the env contract or, in tests,
/// directly from here).
#[must_use]
pub fn slot_trust_dir(slot: u16) -> PathBuf {
    slot_workdir(slot).join(TRUST_DIR_NAME)
}

/// The slot's runfile (see [`RUNFILE_NAME`]).
#[must_use]
pub fn slot_runfile(slot: u16) -> PathBuf {
    slot_workdir(slot).join(RUNFILE_NAME)
}

/// Append an EXTRA process to a slot's kill record — for a test-spawned process that must
/// not outlive the slot (e.g. the G-RENDER-SMOKE capture client: its in-test kill guard
/// dies with a SIGKILL of the test runner, but the runfile survives, so the next
/// pre-clean `down` reaps the orphan instead of leaving it to poison the slot's ports).
/// The process MUST be spawned in its own process group (`process_group(0)`), matching
/// the launcher's nodes — `down` signals by group id.
///
/// # Errors
/// If the runfile cannot be opened/written (the slot is not up).
pub fn record_extra_pid(slot: u16, pid: u32) -> Result<(), String> {
    use std::io::Write;
    let path = slot_runfile(slot);
    let mut file = std::fs::OpenOptions::new()
        .append(true)
        .open(&path)
        .map_err(|e| format!("open runfile {}: {e}", path.display()))?;
    writeln!(file, "{pid}").map_err(|e| format!("append pid: {e}"))
}

// ---- test-reserved slots + the cluster-down guard -------------------------------

/// Test-reserved slots ABOVE the worktree auto-derivation ceiling, so a process-tier test
/// can never collide with a developer's live `dev-cluster.sh up` (whose slot is always
/// `< WORKTREE_SLOT_CEILING`) — and each test owns a DISTINCT slot so the suites can
/// never collide with each other. ONE registry (was per-test consts that could silently
/// overlap).
pub const SMOKE_SLOT: u16 = WORKTREE_SLOT_CEILING + 16; // 80: dev_cluster_smoke up/down
pub const RECOVERY_SLOT: u16 = WORKTREE_SLOT_CEILING + 17; // 81: dev_cluster_smoke recovery
pub const RENDER_SMOKE_SLOT: u16 = WORKTREE_SLOT_CEILING + 18; // 82: G-RENDER-SMOKE
/// Track R / 1d.2: the dual-shard crossing smoke's slot (distinct from every other test slot).
pub const CROSSING_SLOT: u16 = WORKTREE_SLOT_CEILING + 19; // 83: dual_cluster_crossing_smoke
/// RLM demand-walk (VU): the `up --demand` launcher smoke's slot.
pub const DEMAND_SMOKE_SLOT: u16 = WORKTREE_SLOT_CEILING + 20; // 84: demand_cluster_smoke
/// ★ THE CARD'S SEAM PROBE (ruling F9 item 2, step 1): the slot the seam measurement's client runs
/// on, so it can never collide with G-RENDER-SMOKE's.
pub const GPU_SEAM_SLOT: u16 = WORKTREE_SLOT_CEILING + 21; // 85: gpu_seam

/// Run one `vd-devcluster` subcommand against a slot (the launcher binary path comes from
/// the calling test's `env!("CARGO_BIN_EXE_vd-devcluster")`).
///
/// # Panics
/// If the launcher cannot be spawned at all (a build/setup failure, not a test outcome).
pub fn devcluster(launcher: &str, sub: &str, slot: u16) -> ExitStatus {
    Command::new(launcher)
        .args([sub, "--slot", &slot.to_string()])
        .status()
        .unwrap_or_else(|e| panic!("run vd-devcluster {sub}: {e}"))
}

/// Tear a test's dev cluster down on drop — even if an assertion panics, the slot's
/// processes are reaped and its workdir removed (the leak-freedom every process-tier
/// test stands on; was hand-duplicated per test).
pub struct DevClusterDown {
    launcher: String,
    slot: u16,
}

impl DevClusterDown {
    #[must_use]
    pub fn new(launcher: &str, slot: u16) -> DevClusterDown {
        DevClusterDown {
            launcher: launcher.to_owned(),
            slot,
        }
    }
}

impl Drop for DevClusterDown {
    fn drop(&mut self) {
        let _ = devcluster(&self.launcher, "down", self.slot);
    }
}

/// Spawn one node binary with the shared `common` env merged over its node-specific
/// env — the exact merge every in-process cluster bring-up needs, once. (The
/// `vd-devcluster` launcher wraps this with process-group + log redirection it alone
/// requires; the parity/load tests use this plain form.)
///
/// TEST SUPPORT ONLY — every caller is a process-tier test under `crates/bins/tests/`; the launcher
/// binary has its own wrapper over [`spawn_node_grouped`]. That is why this may assert the process
/// tier: see [`cluster_tier`].
///
/// # Panics
/// If the calling thread does not hold the process tier ([`cluster_tier`]) — forking a real node
/// binary concurrently with another cluster is what makes the gate lie, so it fails LOUD with the
/// remedy rather than flaking later. This is a tripwire, not the mechanism: it cannot see a test
/// that shells out to the launcher or goes through [`spawn_node_grouped`], which is why the
/// source-scanning test in this crate covers those bypass classes too.
///
/// # Errors
/// Propagates the OS spawn error (e.g. the binary is missing).
pub fn spawn_node(
    bin: &str,
    common: &[(&'static str, String)],
    node_env: &[(&'static str, String)],
) -> std::io::Result<Child> {
    assert!(tier_held_by_current_thread(), "{TIER_REMEDY}");
    let mut cmd = Command::new(bin);
    for (k, v) in common.iter().chain(node_env.iter()) {
        cmd.env(k, v);
    }
    cmd.spawn()
}

// ---- shared launcher primitives (RLM 5c DRY lift) ----------------------------
// These four were private to the `vd-devcluster` launcher; the RLM real-process realm spawner
// (`proc_launch::ProcLaunchBackend`) needs the IDENTICAL launch/kill/liveness primitives, so they live
// here as ONE path both share (HR3/DRY). No libc — process-group signalling is via the POSIX `kill` tool
// (RLM Step-5 OQ-3). The plain [`spawn_node`] above stays byte-identical for its 12+ process-tier callers.

/// Resolve a sibling binary (e.g. `vd-shard`) next to THIS process's executable in the cargo target dir.
/// Tries the exe's own dir first (the deploy/launcher layout: bins beside each other in `target/debug`),
/// then its parent (the `cargo test` layout: a test binary lives in `target/debug/deps`, one level BELOW
/// the real bins) — so the SAME resolver serves the launcher AND a process-tier test that forks a bin.
///
/// # Errors
/// The binary is absent in both candidate dirs (a build that never produced it).
pub fn sibling_binary(name: &str) -> Result<PathBuf, String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let dir = exe
        .parent()
        .ok_or("launcher has no parent dir")?
        .to_path_buf();
    let beside = dir.join(name);
    if beside.exists() {
        return Ok(beside);
    }
    // `cargo test` fallback: the bins are in the parent of `deps/`.
    if let Some(up) = dir.parent() {
        let up_candidate = up.join(name);
        if up_candidate.exists() {
            return Ok(up_candidate);
        }
    }
    Err(format!(
        "{name} not found next to the launcher ({}) or its parent; run `cargo build` first",
        beside.display()
    ))
}

/// A signal that these programs send.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Signal {
    /// The soft one: the process is asked to end its work.
    Term,
    /// The hard one: the process ends at once.
    Kill,
}

/// Send `signal` to the process GROUP led by `pid`, and say whether the system took it. A group that is already gone is
/// expected and silenced.
///
/// ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (c)): by the system call. Before, this started the program
/// `kill` for each signal and hid its failure, and the server image has no such program (`docker/server.Dockerfile`), so
/// in a pod the soft signal never reached a shard: each stopped shard was ended by force 3 s later, in the middle of its
/// work.
pub fn signal_group(pid: u32, signal: Signal) -> bool {
    send_signal(pid, true, signal)
}

/// Send `signal` to the SINGLE process `pid` — the one-process twin of [`signal_group`], for a child spawned WITHOUT its
/// own process group.
pub fn signal_pid(pid: u32, signal: Signal) -> bool {
    send_signal(pid, false, signal)
}

/// What the system call names for the process `pid` or for its group. The numbers 0 and 1 are refused: to the system, 0 means
/// this process's own group, and minus 1 means every process of the machine.
fn signal_target(pid: u32, group: bool) -> Option<libc::pid_t> {
    let pid = libc::pid_t::try_from(pid).ok().filter(|pid| *pid > 1)?;
    Some(if group { -pid } else { pid })
}

/// The one place that sends a signal.
fn send_signal(pid: u32, group: bool, signal: Signal) -> bool {
    let Some(target) = signal_target(pid, group) else {
        return false;
    };
    let number = match signal {
        Signal::Term => libc::SIGTERM,
        Signal::Kill => libc::SIGKILL,
    };
    // SAFETY: a system call with two numbers; it reads and writes no memory of this process.
    if unsafe { libc::kill(target, number) } == 0 {
        return true;
    }
    let error = std::io::Error::last_os_error();
    // On macOS a group whose only process has ended and is not read yet answers EPERM.
    let gone = (error.raw_os_error() == Some(libc::ESRCH))
        | (cfg!(target_os = "macos") & (error.raw_os_error() == Some(libc::EPERM)));
    if !gone {
        tracing::warn!(pid, ?signal, %error, "a signal did not leave");
    }
    false
}

/// ★ Let this process hold as many open files as the system allows it (the step 1 plan's §3.116 item 8), and give the
/// limit that stands now. The orchestrator holds one open file for each shard that it started ([`launched`]), and a shell
/// of macOS gives a program 256.
///
/// **Example.** On a machine whose shell gives 256 files, the 240th star system got no shard, because the launcher could
/// not open that shard's own file.
///
/// # Errors
/// The system refuses. The older limit stands.
pub fn raise_open_files() -> Result<u64, String> {
    /// macOS takes no greater soft limit (its manual, `setrlimit(2)`: "use min(OPEN_MAX, rlim_max)").
    #[cfg(target_os = "macos")]
    const ALLOWED: libc::rlim_t = 10_240;
    #[cfg(not(target_os = "macos"))]
    const ALLOWED: libc::rlim_t = libc::rlim_t::MAX;

    let refused = |what: &str| format!("{what}: {}", std::io::Error::last_os_error());
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: the system writes the two numbers of `limit`, which lives through the call.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) } != 0 {
        return Err(refused("the limit of open files cannot be read"));
    }
    let stands = limit.rlim_cur;
    limit.rlim_cur = stands.max(limit.rlim_max.min(ALLOWED));
    // SAFETY: the system reads the two numbers of `limit`, which lives through the call.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &limit) } != 0 {
        return Err(refused(&format!("the limit of open files stays {stands}")));
    }
    Ok(limit.rlim_cur)
}

/// Is `pid` still a live process? (The signal 0 is the POSIX existence probe: it asks and sends nothing.)
///
/// NOTE (RLM 5e): this is PID-REUSE-UNSAFE for an ADOPTED orphan after an orchestrator restart — a
/// recycled pid answers "alive". Owned-slot liveness uses [`std::process::Child::try_wait`] (a real
/// `waitpid` on a handle we own); a shard of another process is judged by the lock of its own file
/// ([`crate::launched`], F8-14b), never by this probe alone.
#[must_use]
pub fn pid_alive(pid: u32) -> bool {
    let Some(pid) = libc::pid_t::try_from(pid).ok().filter(|pid| *pid > 0) else {
        return false;
    };
    // SAFETY: a system call with two numbers; it reads and writes no memory of this process.
    let there = unsafe { libc::kill(pid, 0) } == 0;
    there || (std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM))
}

/// [`launch_records`] as `(node, coord, pid)`. ★ F8-14b: where a record names no number (the orchestrator died between the
/// start and the word of it), the number is the one that the shard wrote into its own file, so a caller that ends the
/// shards of a cluster finds that one too.
///
/// # Panics
/// As [`launch_records`].
#[must_use]
pub fn launch_rows(
    path: &std::path::Path,
) -> Vec<(NodeId, vd_core::realm_coord::RealmCoord, Option<u32>)> {
    let workdir = realm_workdir(path);
    launch_records(path)
        .into_iter()
        .map(|record| {
            let written = || {
                let file = std::fs::File::open(launched::own_file_path(&workdir, record.node));
                launched::Said::read(&file.ok()?).ok()?.pid
            };
            (record.node, record.coord, record.pid.or_else(written))
        })
        .collect()
}

/// ★ The launch rows of the store at `path`, whatever world its label names (the step 1 plan's §3.116 item 8): a store of
/// another world names shards that run all the same. The rows are bytes, and nothing of them is adopted. A store that is
/// not there holds none.
///
/// # Errors
/// The store does not open: it is damaged, or an orchestrator holds it.
pub fn launch_rows_of_any_world(
    path: &std::path::Path,
) -> Result<vd_io_prod::store::RefusedRows, vd_io_prod::store::StoreError> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    vd_io_prod::store::scan_refused_for_reaping(path, &vd_node::saga_runtime::rlm_launch_prefix())
}

/// Reopen a `launch.redb` read-only and decode the durable RLM launch records — reading
/// back through the SAME frozen postcard shape the spawner wrote. DROPS the store (joins its writer, releases
/// the redb process-exclusive lock) before returning, so a subsequent boot can open it. The caller MUST ensure
/// NO orchestrator holds the file (kill + reap first). Shared by the kill-9 crash gate + the demand-login e2e
/// (RLM RG-4) — both reap the shards the ORCHESTRATOR forked, which its own process-group reap never reaches. (The
/// cluster tool and an orchestrator that wipes a store read past the label: [`launch_rows_of_any_world`].)
///
/// # Panics
/// If `launch.redb` cannot be reopened or a row fails to decode (a corrupt durable ledger is a hard test
/// failure, not a tolerated state).
#[must_use]
pub fn launch_records(path: &std::path::Path) -> Vec<vd_node::rlm_spawn::LaunchIntent> {
    use vd_sim::io::Store as _;
    let (store, _durability) = vd_io_prod::store::RedbStore::open(
        path,
        vd_io_prod::store::StoreTuning::default(),
        // A TEST HELPER reopening a ledger the orchestrator wrote, so it must present the SAME label
        // the orchestrator built — read from this process's own environment, exactly as the
        // orchestrator read it. A hand-written label here would pass while production failed.
        durable_stamp(
            &EnvConfig::from_process_env(),
            vd_core::store_stamp::StoreRole::LaunchLedger,
            vd_core::EpochId(0),
        )
        .expect("the launch ledger's label"),
    )
    .expect("reopen launch.redb");
    let records = store
        .scan(&vd_node::saga_runtime::rlm_launch_prefix())
        .into_iter()
        .map(|(_, v)| postcard::from_bytes(&v).expect("decode LaunchIntent"))
        .collect();
    drop(store);
    records
}

/// The launch ledger's durable high-water `(next_node, next_port)` — `None` on a virgin ledger. A
/// diagnosis probe (with [`launch_rows`]): a restart that mints an id below this water reuses an id,
/// which the F2 rule forbids.
#[must_use]
pub fn launch_water(path: &std::path::Path) -> Option<(u64, u32)> {
    let store = vd_io_prod::store::RedbStore::open(
        path,
        vd_io_prod::store::StoreTuning::default(),
        durable_stamp(
            &EnvConfig::from_process_env(),
            vd_core::store_stamp::StoreRole::LaunchLedger,
            vd_core::EpochId(0),
        )
        .expect("the launch ledger's label"),
    )
    .expect("reopen launch.redb");
    let water = vd_node::rlm_spawn::launch_water(&store.0);
    drop(store);
    water
}

/// SIGKILL + poll-until-gone every forked shard named by a launch row's number (a row with no number names a shard
/// that never started). Shared by the kill-9 crash gate + the demand-login e2e (RLM RG-4) to clean up the
/// demand-spawned shards the orchestrator forked. ★ F8-14b: for a test whose world is thrown away; the cluster tool
/// stops its shards and lets them close their stores ([`proc_launch::stop_every_shard`]).
pub fn reap_forked(rows: &[(NodeId, vd_core::realm_coord::RealmCoord, Option<u32>)]) {
    for (_, _, pid) in rows {
        if let Some(pid) = pid {
            signal_group(*pid, Signal::Kill);
            let start = std::time::Instant::now();
            while start.elapsed() < std::time::Duration::from_secs(5) && pid_alive(*pid) {
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        }
    }
}

/// Spawn one node binary with `common` env merged over `node_env`, redirecting stdout+stderr to `log`,
/// and (unix) making the child LEAD ITS OWN PROCESS GROUP (`process_group(0)` ⇒ child pid == pgid) so a
/// later [`signal_group`] reaches the whole subtree and a recycled bare pid can't be hit by accident.
/// `exe` is a resolved path (via [`sibling_binary`]); `log` is a PARAMETER (each caller names its own
/// per-node log file). `input` is the child's standard input: its own file for a shard of the realm spawner
/// ([`crate::launched`], F8-14b), this process's own for a node of the dev-cluster launcher. The grouped+logged spawn that
/// both share.
///
/// # Errors
/// Propagates the OS spawn error (e.g. the binary is missing) or a `log` handle-clone failure.
pub fn spawn_node_grouped(
    exe: &std::path::Path,
    common: &[(&'static str, String)],
    node_env: &[(&'static str, String)],
    input: std::process::Stdio,
    log: std::fs::File,
) -> std::io::Result<Child> {
    let err = log.try_clone()?;
    let mut cmd = Command::new(exe);
    for (k, v) in common.iter().chain(node_env.iter()) {
        cmd.env(k, v);
    }
    cmd.stdin(input).stdout(log).stderr(err);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn()
}

/// One blocking HTTP/1.1 GET: the whole answer, or `None` where nobody answers in time — the SINGLE place the request
/// framing lives. ★ `within` bounds ALL of it (the step 1 plan's §3.116 item 8): the connection, the question and the whole
/// answer. So a page that takes the question and is silent, or that says one byte a second, holds the caller no longer.
fn http_get(addr: SocketAddr, path: &str, within: Option<Duration>) -> Option<String> {
    use std::io::{Read, Write};
    let until = within.map(|within| Instant::now() + within);
    let left = || until.map(|until| until.saturating_duration_since(Instant::now()));
    let mut stream = match left() {
        Some(left) => std::net::TcpStream::connect_timeout(&addr, left).ok()?,
        None => std::net::TcpStream::connect(addr).ok()?,
    };
    stream.set_write_timeout(left()).ok()?; // no time left is an error, so the answer is none
    let request = format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stream.write_all(request.as_bytes()).ok()?;
    let (mut answer, mut part) = (Vec::new(), [0_u8; 4096]);
    loop {
        stream.set_read_timeout(left()).ok()?;
        match stream.read(&mut part) {
            Ok(0) => return String::from_utf8(answer).ok(),
            Ok(count) => answer.extend_from_slice(&part[..count]),
            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
}

/// The BODY of an admin page on a `200`, else `None` (unreachable / non-200 / malformed / not whole `within` the time).
#[must_use]
pub fn admin_get_body(addr: SocketAddr, path: &str, within: Option<Duration>) -> Option<String> {
    let response = http_get(addr, path, within)?;
    if !response.starts_with("HTTP/1.1 200") {
        return None;
    }
    response
        .split_once("\r\n\r\n")
        .map(|(_, body)| body.to_owned())
}

/// S3: the graceful-drain LINGER (`VD_SHUTDOWN_LINGER_MS`, default 0 = no linger). After SIGTERM de-routes
/// `/readyz` (503) on the shutdown edge, the bin sleeps this long in Terminating BEFORE its final drain +
/// exit, so k8s removes the pod from the Service endpoints and any in-flight requests finish (connection
/// draining) — the standard `preStop`-sleep pattern, here as an app-side knob so the de-route is observable
/// AND traffic stops before the process goes away. Must stay well below `terminationGracePeriodSeconds`.
///
/// # Errors
/// A malformed `VD_SHUTDOWN_LINGER_MS`.
pub fn resolve_shutdown_linger(env: &EnvConfig) -> Result<Duration, Box<dyn std::error::Error>> {
    Ok(Duration::from_millis(
        env.parse_or("VD_SHUTDOWN_LINGER_MS", 0)?,
    ))
}

/// One blocking HTTP/1.1 GET returning the numeric status code (`Some(200)` / `Some(503)` / `Some(404)`), or
/// `None` on a connect/IO failure (a not-yet-bound or refused probe port). S3 needs this because
/// [`admin_get_body`] collapses every non-200 to `None` and so cannot distinguish a Ready `/readyz` (200) from
/// a NotReady one (503). ONE shared status-parsing client (HR3), used by the probe process test.
#[must_use]
pub fn http_get_status(addr: SocketAddr, path: &str, within: Option<Duration>) -> Option<u16> {
    // "HTTP/1.1 200 OK" → 200
    http_get(addr, path, within)?
        .lines()
        .next()?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

// THE SCALE KNOB IS GONE — the enum, its resolver, and its parser. It was read from the environment,
// and a live cluster was measured holding TWO of its values at once: the orchestrator on one world, its
// own gateway on another, in a single launch. The owner's ruling, made twice, is one world all the time.
// Nothing selects a universe any more, so nothing can select a different one. The shard's boundary-file
// override (the same knob class: a file that REPLACED the world's geometry at one process while its
// neighbours booted the real one) is gone with it — its error enum, resolver, parser, in-realm guard,
// and the containment-band builder that served only it (D-WORLD-4/4b).

/// The env keys a DEMAND-SPAWNED shard inherits from the orchestrator's own env (RLM 5f). ONE list so the
/// spawn-anchor set is single-sourced + unit-testable. Each is forwarded ONLY if present + non-empty (see
/// [`spawn_anchors_from_env`]), so an absent key ⇒ byte-identical child env; the whole set is unused while
/// the reconciler is inert (`spawn_realm` never runs).
#[must_use]
pub fn spawn_anchor_keys() -> &'static [&'static str] {
    &[
        "VD_TRUST_DIR",
        "VD_TICK_HZ",
        "VD_TICK_DT",
        "VD_SPEED",
        "VD_SNAPSHOT_BUDGET",
        "VD_UNIVERSE_SEED",
        "VD_OUTBOUND_CAP",
        // A forked shard's must-parse boot params (consumed only inside `spawn_realm`).
        "VD_MINT_SEED",
        "VD_INPUT_LOG_CAP",
        // RLM 5f-4: a demand-spawned shard needs these LIVE too — WITHOUT VD_BOOT_TICKS_P99 its predictive
        // AoI horizon is 0 (the walk-in predictive spin-up is silently dead); WITHOUT
        // VD_LEASE_RENEW_INTERVAL its realm lease is never renewed (liveness inert).
        // ★ The other lease keys need no line here (F8-16c; the step 1 plan's §3.126): a launched shard inherits the launcher's whole
        // environment ([`spawn_node_grouped`]), so it resolves the set that its launcher runs by ([`resolve_node_d3`]).
        //
        // `VD_SPAWN_POSES` USED TO RIDE HERE and no longer does. It holds UNIVERSE-ABSOLUTE positions, and
        // a shard has no way to read one: turning it into "3 m from this planet's centre" means subtracting
        // the placements of every realm above, which is knowing where you yourself sit. The shard used to
        // load it and relabel, planting players at their star. The gateway reads it, converts once at
        // login, and hands the shard a pose already measured in the shard's own frame.
        "VD_BOOT_TICKS_P99",
        "VD_LEASE_RENEW_INTERVAL",
        // THE DURABLE OUTBOX (foundation slice 4, 2026-09-06): a demand-spawned shard opens one at
        // `<realm workdir>/outbox-<node>.redb` (`ProcLaunchBackend::child_env` derives the path per
        // child), and the guard that admits that path needs the SAME fact the orchestrator's own store
        // has: the durable root (k3d: `/var/lib/vd`, which the realm workdir sits under), or the
        // orchestrator's dev store escape (a slot under `$TMPDIR`), which `child_env` turns into the
        // child's outbox escape. The cloud profile forbids every escape, and the orchestrator's own
        // preflight refuses a stray one, so the escape never reaches a cloud child by this road.
        "VD_STORE_DURABLE_ROOT",
        "VD_STORE_EPHEMERAL_OK",
        // look_horizon.md slice 5 (G-IDENTICAL): the fixture plant must reach every DEMAND-SPAWNED
        // shard too, or the cluster splits across two worlds — the exact defect the no-choice boot
        // deleted. Absent ⇒ byte-identical child env ⇒ THE plain world.
        "VD_FIXTURE_PLANT",
    ]
}

/// ★ WHERE THE REALMS' FILES LIVE FOR A SLOT (2026-09-22): a `realms/<slot>` directory BESIDE the
/// slot's work directory, never inside it — `down` reaps the work directory whole, and a realm's
/// memory (its solved artifact, its berths) must outlive a restart. ONE place builds it, so the
/// cluster's environment, a tool writing a berth and a test reading a store cannot disagree.
#[must_use]
pub fn realm_store_dir(work: &std::path::Path) -> std::path::PathBuf {
    let slot_name = work
        .file_name()
        .map_or_else(|| "slot".to_owned(), |n| n.to_string_lossy().into_owned());
    work.parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .join("realms")
        .join(slot_name)
}

/// ★ WHERE ONE REALM'S FILE LIVES (D-MOVE-2) — the ONE place the name is built, so a tool that writes
/// a row and a shard that reads it can never disagree about which file they mean.
///
/// Named by the realm, in the slot's own work directory, so `down` reaps it with everything else.
#[must_use]
pub fn realm_store_path(dir: &std::path::Path, realm: vd_core::pose::RealmId) -> String {
    dir.join(format!("realm-{}.redb", realm_file_token(realm)))
        .display()
        .to_string()
}

/// A realm's name as a filename: its kind and its number, with nothing a file system dislikes.
///
/// A built realm's number is up to 128 bits, so it is written in full — a truncated name would give
/// two hulls one file, and the second would silently overwrite the first.
#[must_use]
pub fn realm_file_token(realm: vd_core::pose::RealmId) -> String {
    use vd_core::pose::RealmId;
    match realm {
        RealmId::Universe => "universe".to_owned(),
        RealmId::Galaxy(s) => format!("galaxy-{s}"),
        RealmId::System(s) => format!("system-{s}"),
        RealmId::Planet(s) => format!("planet-{s}"),
        RealmId::Station(s) => format!("station-{s}"),
        RealmId::Area(s) => format!("area-{s}"),
        RealmId::Star(s) => format!("star-{s}"),
        RealmId::Ship(id) => format!("ship-{}", id.0),
    }
}

/// This process's own environment, as a shard reads it — so a gate can drive [`open_realm_store`] the
/// way the shipped boot does, rather than by building a config a shard never builds.
#[must_use]
pub fn process_env() -> EnvConfig {
    EnvConfig::from_process_env()
}

/// ★ WHAT THIS REALM REMEMBERS — its own store, opened at boot (D-MOVE-2; owner rulings 2026-09-01).
///
/// **A SHARD HAS NEVER OPENED A FILE BEFORE THIS.** The orchestrator has one and the outbox has one; a
/// realm has had none, and the shard binary's own note calls it later work. Everything the seed makes
/// is computed — the same number gives the same stars in every process — so nothing needed storing.
/// What a PLAYER made cannot be computed, and stops existing when the process stops unless it is
/// written down.
///
/// **ABSENT MEANS NO STORE, WHICH IS EXACTLY TODAY'S BEHAVIOUR.** Every existing cluster and every
/// existing test sets no path, gets no file, and boots byte-identically. Only a realm that must
/// remember something is given one.
///
/// **THE FILE'S LABEL IS CHECKED BEFORE ANY ROW.** The rows carry no field names, so a file from a
/// world measured differently decodes without complaint and puts a hangar in the wrong place. A
/// mismatch refuses to open and names the escape, exactly as the orchestrator's does.
///
/// # Errors
/// The path is stated but the file cannot be opened, or its label names a different world.
pub fn open_realm_store(
    env: &EnvConfig,
    own_realm: vd_core::pose::RealmId,
) -> Result<Option<vd_io_prod::store::RedbStore>, Box<dyn std::error::Error>> {
    // A realm is told the DIRECTORY and works out its own filename, so a writer and a reader cannot
    // disagree about which file a realm means. An explicit path still wins, for a tool pointed at one
    // file. Neither stated ⇒ no store, which is exactly what every shard had before this existed.
    let path = match env.string("VD_REALM_STORE").ok().filter(|s| !s.is_empty()) {
        Some(explicit) => std::path::PathBuf::from(explicit),
        None => match env
            .string("VD_REALM_STORE_DIR")
            .ok()
            .filter(|s| !s.is_empty())
        {
            Some(dir) => {
                std::path::PathBuf::from(realm_store_path(std::path::Path::new(&dir), own_realm))
            }
            None => return Ok(None),
        },
    };
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }
    let stamp = durable_stamp(
        env,
        vd_core::store_stamp::StoreRole::RealmStore,
        vd_core::EpochId(0),
    )?;
    let allow_genesis = parse_bool_env(env, "VD_STORE_ALLOW_GENESIS")?;
    let (store, _durability) =
        vd_io_prod::store::open_allowing_genesis(&path, allow_genesis, |p| {
            vd_io_prod::store::RedbStore::open(p, vd_io_prod::store::StoreTuning::default(), stamp)
        })?;
    Ok(Some(store))
}

/// Everything this realm remembered, read in ONE scan per family.
///
/// **ONE SCAN, NEVER A LOOKUP PER CHILD (SL9).** A parent's built children are unbounded, so the
/// berths share one prefix and are read whole. A cost that grows with the number of children is a
/// defect here as everywhere.
///
/// **A ROW THAT DOES NOT DECODE STOPS THE BOOT.** Skipping it would start a realm that has quietly
/// forgotten a hull somebody built — and a hangar that reports a ship missing is worse than one that
/// refuses to open and says why.
///
/// # Errors
/// A stored row does not decode.
pub fn read_realm_store(
    store: &vd_io_prod::store::RedbStore,
) -> Result<
    (
        Vec<vd_core::built::Berth>,
        Option<vd_core::built::BuiltBody>,
    ),
    String,
> {
    use vd_sim::io::Store as _;
    let berths = store
        .scan(&vd_sim::stub::built_store::berth_prefix())
        .into_iter()
        .map(|(_, v)| vd_sim::stub::built_store::decode_berth(&v))
        .collect::<Result<Vec<_>, String>>()?;
    let body = store
        .scan(&vd_sim::stub::built_store::body_key())
        .into_iter()
        .next()
        .map(|(_, v)| vd_sim::stub::built_store::decode_body(&v))
        .transpose()?;
    Ok((berths, body))
}

/// THE world config as THIS PROCESS boots it: [`UniverseConfig::world`] plus the fixture plant
/// named by `VD_FIXTURE_PLANT` (look_horizon.md slice 5 `G-IDENTICAL` — the SL5 fixture-forest
/// doctrine's process-tier path). ABSENT or empty ⇒ THE world exactly, byte-identical to the
/// pre-plant boot. The ONE lawful value today is `"station-area"`
/// ([`vd_physics::worldgen::FixturePlant::StationArea`]). Every world-deriving call in this crate
/// and in the bins routes through HERE, and the key rides [`spawn_anchor_keys`], so a cluster is
/// planted whole or not at all — two processes cannot disagree about content any more than they
/// can about scale.
///
/// # Panics
/// On any other value: refusing to boot beats booting half a cluster onto a different world.
#[must_use]
pub fn process_world_config(
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) -> vd_physics::worldgen::UniverseConfig {
    let base = vd_physics::worldgen::UniverseConfig::world(occupant_v_max_mps, tick_dt_s);
    match std::env::var("VD_FIXTURE_PLANT").as_deref() {
        Err(_) | Ok("") => base,
        Ok("station-area") => base.with_station_area_plant(),
        Ok(other) => panic!(
            "VD_FIXTURE_PLANT={other:?} names no fixture plant (the one lawful value is \
             \"station-area\") — refusing to boot onto an unstateable world",
        ),
    }
}

/// Build the spawned-child anchor env from the orchestrator's own env — each [`spawn_anchor_keys`] key
/// carried iff present + non-empty (absent ⇒ byte-identical child env). The caller appends the
/// node-specific anchors (VD_ORCH + the VD_PEERS ancestor closure) after this.
#[must_use]
pub fn spawn_anchors_from_env(env: &EnvConfig) -> Vec<(&'static str, String)> {
    spawn_anchor_keys()
        .iter()
        .filter_map(|&key| {
            env.string(key)
                .ok()
                .filter(|v| !v.is_empty())
                .map(|v| (key, v))
        })
        .collect()
}

/// THE HAND-OFF BUDGET a demand orchestrator hands every shard it launches, as a spawn anchor — or
/// `None` when the reconciler is inert, which leaves the child's budget at zero and its behaviour exactly
/// as it was before the hand-off ledger existed.
///
/// A hand-off has two ends and ONE duration. The destination is shielded from the reaper for it; the
/// source keeps speaking for its departing occupant — counting itself occupied, so its one-bit
/// `ChildLive` heartbeat keeps beating to its parent (NO pose crosses: the per-occupant position
/// up-relay is DELETED, Step 5 slice D / SL2) — for the same one. Both read
/// `derive_arrival_shield_ticks`, so the two ends cannot
/// drift apart under a later re-tune; a source that fell silent before its destination stopped waiting is
/// the gap the whole ledger exists to close.
///
/// It is derived on the ORCHESTRATOR because that is the only place where both inputs are in scope: how
/// long a hand-off may legitimately take (the saga deadlines) and how fast a realm can be reclaimed (the
/// lifecycle windows). A shard re-deriving it from the half it happens to know would be guessing.
#[must_use]
pub fn handoff_hold_anchor(
    demand: bool,
    rlm: &vd_sim::rlm::RlmTuning,
    saga: &vd_sim::saga::SagaTuning,
) -> Option<(&'static str, String)> {
    demand.then(|| {
        (
            "VD_HANDOFF_HOLD_TICKS",
            vd_sim::rlm::derive_arrival_shield_ticks(rlm, saga).to_string(),
        )
    })
}

/// ★ THE BOUNDS OF THIS COMPUTER'S CLOCK (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2), by what its launcher told
/// it: `VD_HANDOFF_HOLD_TICKS`, for how many ticks a hand-over keeps a thing's own place books. One that was not told goes no
/// further than the orchestrator's words, so it stands where one is late, and its log says so.
///
/// ★ The launchers derive the hold from the SHIPPED budget of a hand-over. So whoever gives the orchestrator another budget
/// by hand (`VD_SAGA_*`) gives each computer its `VD_HANDOFF_HOLD_TICKS` too.
///
/// # Errors
/// A value that is no number.
pub fn clock_bounds(env: &EnvConfig, tick_hz: u32) -> Result<ClockBounds, ConfigError> {
    let hold = env.parse_or("VD_HANDOFF_HOLD_TICKS", 0_u64)?;
    if hold == 0 {
        tracing::warn!(
            "VD_HANDOFF_HOLD_TICKS is not set: this computer's clock stands where a word of the orchestrator is late"
        );
    }
    Ok(ClockBounds::of_hold(hold, tick_hz))
}

/// ★ THE BOUNDS OF THE UNIVERSE'S CLOCK at the orchestrator (F8-16b): by the same derivation as what the launchers hand down
/// ([`static_handoff_hold_env`], [`handoff_hold_anchor`]), also where it launches nobody itself. So the disk always holds as
/// much time as any other computer goes on by.
#[must_use]
pub fn orchestrator_clock_bounds(saga: &vd_sim::saga::SagaTuning, tick_hz: u32) -> ClockBounds {
    let armed = vd_node::rlm_runtime::resolve_rlm_tuning(true, tick_hz, 0, 0);
    vd_sim::rlm::derive_clock_bounds(&armed, saga, tick_hz)
}

/// Resolve the shard's realm SUBJECTIVE time multiplier (D-45(a)): `VD_REALM_TIME_MULTIPLIER` (the
/// per-realm override) else `VD_TIME_MULTIPLIER` (the orchestrator-wide default) else `1.0` (universe
/// rate — byte-identical). Feeds `StubConfig::time_multiplier` (dilates OCCUPANT movement inside the
/// realm, never the celestial orbit).
///
/// # Errors
/// [`ConfigError::Unparseable`] for a value that is not a finite `f64 > 0` (time must move forward at a
/// finite positive rate; a frozen/negative realm clock is an operator error, rejected LOUD at boot).
pub fn resolve_time_multiplier(env: &EnvConfig) -> Result<f64, ConfigError> {
    let raw = env
        .string("VD_REALM_TIME_MULTIPLIER")
        .or_else(|_| env.string("VD_TIME_MULTIPLIER"))
        .unwrap_or_default();
    parse_time_multiplier(raw.trim())
}

/// The `str -> multiplier` map (monomorphic, off the env body so each arm is covered once, HR5). Empty ⇒
/// `1.0`; a finite `f64 > 0` ⇒ that rate; anything else ⇒ loud.
fn parse_time_multiplier(raw: &str) -> Result<f64, ConfigError> {
    if raw.is_empty() {
        return Ok(1.0);
    }
    let unparseable = || ConfigError::Unparseable {
        key: "VD_TIME_MULTIPLIER".to_owned(),
        value: raw.to_owned(),
    };
    let value: f64 = raw.parse().map_err(|_| unparseable())?;
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(unparseable())
    }
}

/// RLM 5f RG-2 — the default reactive-greeting cadence in SECONDS (the shard reannounces its presence to
/// each booked peer it has not heard from for this long). Scaled to ticks at boot from the live tick rate;
/// `VD_PRESENCE_INTERVAL_TICKS` overrides the computed default outright.
pub const PRESENCE_REANNOUNCE_SECS: f64 = 1.0;

/// RLM 5f RG-2 — build a DEMAND-spawned shard's reactive-greeting policy ([`PresenceAnnounce`]), or `None`
/// for a STATIC shard (⇒ no greeting ⇒ byte-identical). The trigger is `VD_INCARNATION_COOKIE`, which ONLY
/// the demand spawner sets on a forked child (`proc_launch::child_env`); a static dev-cluster/k3d shard never
/// carries it. The greet set is EVERY booked peer (`VD_PEERS` = the ancestor closure ∪ {orchestrator,
/// gateway}) — the cloud-completeness widening (a parent must hear a just-spawned child for a crossing-in),
/// not the gateway alone. The cadence is `PRESENCE_REANNOUNCE_SECS` scaled to ticks by the live `tick_dt`,
/// overridable by `VD_PRESENCE_INTERVAL_TICKS`; a zero override fails LOUD ([`PresenceAnnounce::new`]).
///
/// # Errors
/// A malformed `VD_PEERS`, an unparseable `VD_PRESENCE_INTERVAL_TICKS`, or a zero interval — an operator
/// misconfig fails loud at boot rather than silently disabling reachability.
pub fn resolve_presence(
    env: &EnvConfig,
    tick_dt: f64,
) -> Result<Option<vd_sim::stub::PresenceAnnounce>, String> {
    // A static shard never carries the spawner's incarnation cookie ⇒ it inserts no greeting policy.
    if env
        .string("VD_INCARNATION_COOKIE")
        .unwrap_or_default()
        .is_empty()
    {
        return Ok(None);
    }
    // The default cadence scales with the tick rate (≈ PRESENCE_REANNOUNCE_SECS of real time); the env knob
    // overrides it with an explicit tick count.
    let default_ticks = (PRESENCE_REANNOUNCE_SECS / tick_dt).ceil().max(1.0) as u64;
    let interval_ticks: u64 = env
        .parse_or("VD_PRESENCE_INTERVAL_TICKS", default_ticks)
        .map_err(|e| e.to_string())?;
    let peers: std::collections::BTreeSet<vd_core::NodeId> = env
        .peer_book("VD_PEERS")
        .map_err(|e| e.to_string())?
        .into_keys()
        .collect();
    vd_sim::stub::PresenceAnnounce::new(peers, interval_ticks).map(Some)
}

/// THE HOMES a gateway boots with: which realm each account appears in, and where inside it.
///
/// Every account lives in the world's default home realm — a name, chosen by lineage position, never by
/// measuring anything. The fallback pose is that realm's OWN CENTRE, so there is no offset to justify; in
/// this world the nearest child's surface is about twelve metres away, which makes a star system's origin
/// empty space by construction rather than by a chosen number. The `VD_SPAWN_POSES` stand-in then supplies
/// per-account offsets FROM THAT CENTRE.
///
/// This replaces a map of UNIVERSE-ABSOLUTE positions that the router made usable by descending the whole
/// forest and subtracting each realm's stored centre. An orbiting realm stores its centre as zero, so that
/// walk read every orbiting planet as sitting on its own star: measured through the shipped boot, all five
/// planets of the first star system answered `4.16 m INSIDE` while answering `13.76`–`140.31 m OUTSIDE` in
/// their own frames. A home stated as a name plus a realm-local pose has nothing to descend.
///
/// # Errors
/// [`ConfigError::Unparseable`] on a malformed `VD_SPAWN_POSES` entry, or on a world with no home realm to
/// name (a degenerate forest — stated loud at boot rather than putting every account somewhere arbitrary).
pub fn resolve_homes(
    env: &EnvConfig,
    world: &vd_physics::worldgen::WorldView,
) -> Result<vd_core::home::HomeRegistry, ConfigError> {
    let offsets = resolve_spawn_poses(env)?;
    homes_from_offsets(world, &offsets)
}

/// The `(world, per-account offsets) -> registry` build (monomorphic, off the env body so each arm is
/// covered once, HR5). Each offset is read as METRES FROM THE HOME REALM'S OWN CENTRE.
fn homes_from_offsets(
    world: &vd_physics::worldgen::WorldView,
    offsets: &std::collections::BTreeMap<vd_core::AccountId, SpawnPose>,
) -> Result<vd_core::home::HomeRegistry, ConfigError> {
    use vd_core::home::{HomeRegistry, StoredHome};
    let degenerate = || ConfigError::Unparseable {
        key: "VD_SPAWN_POSES".to_owned(),
        value: "this world names no home realm (its root has no grandchild)".to_owned(),
    };
    let home = vd_core::worldgen::default_home_realm(world.regions()).ok_or_else(degenerate)?;
    let at = |realm: vd_core::pose::RealmId, offset, orient| {
        StoredHome::in_realm_facing(world.regions(), realm, offset, orient).ok_or_else(|| {
            ConfigError::Unparseable {
                key: "VD_SPAWN_POSES".to_owned(),
                value: format!("the world the gateway holds does not name the realm {realm:?}"),
            }
        })
    };
    // The FALLBACK home stands off the centre by the derived clearing (T2: the star realm sits
    // AT the centre now; zero on the walk fixture — byte-identical there). Explicit per-account
    // offsets stay verbatim: an operator states where an account spawns — and, since slice 7, IN
    // WHICH REALM the world holds (a planet's surface for a picture), the home system by default.
    let mut homes = HomeRegistry::new(at(
        home,
        world.default_home_offset_m(),
        vd_core::glam::DQuat::IDENTITY,
    )?);
    for (account, spawn) in offsets {
        homes = homes.with_account(
            *account,
            at(spawn.realm.unwrap_or(home), spawn.offset_m, spawn.orient)?,
        );
    }
    Ok(homes)
}

/// One stand-in spawn: an optional realm the world holds (the home system when absent) and the
/// offset from that realm's own centre, in metres — kept as the metres the operator stated, so a
/// spawn on a planet's surface (3 351 km from its centre, MEASURED as the first picture flight's
/// defect: the cell half of a lattice position was discarded and the login landed at the centre)
/// arrives whole.
#[derive(Clone, Debug, PartialEq)]
pub struct SpawnPose {
    pub realm: Option<vd_core::pose::RealmId>,
    pub offset_m: vd_core::glam::DVec3,
    /// The facing the account is born with, in the realm's own frame — identity unless stated. A
    /// picture from a planet's surface is born with the radial as its up (slice 7); the real answer,
    /// an up the realm's gravity function states (ruling V11), is not this stand-in's.
    pub orient: vd_core::glam::DQuat,
}

/// The stand-in's realm name: `Planet(<seed>)` or `System(<seed>)`, the two realm kinds a
/// seed-generated world holds; anything else is unparseable, loud.
fn parse_spawn_realm(raw: &str) -> Option<vd_core::pose::RealmId> {
    let raw = raw.trim();
    let (kind, rest) = raw.split_once('(')?;
    let seed = rest.strip_suffix(')')?.trim().parse::<u64>().ok()?;
    match kind.trim() {
        "Planet" => Some(vd_core::pose::RealmId::Planet(seed)),
        "System" => Some(vd_core::pose::RealmId::System(seed)),
        _ => None,
    }
}

/// The stand-in's facing: four finite numbers with a non-zero length, normalised.
fn parse_spawn_facing(raw: &str) -> Option<vd_core::glam::DQuat> {
    let q = raw
        .split(',')
        .map(|c| c.trim().parse::<f64>().ok())
        .collect::<Option<Vec<f64>>>()?;
    if q.len() != 4 {
        return None;
    }
    let q = vd_core::glam::DQuat::from_xyzw(q[0], q[1], q[2], q[3]);
    if !q.is_finite() || q.length() < f64::EPSILON {
        return None;
    }
    Some(q.normalize())
}

/// Resolve the per-account spawn OFFSETS from the `VD_SPAWN_POSES` STAND-IN — the seam the P7 durable
/// per-account home store replaces with ZERO caller reshape.
///
/// Format: `account=x,y,z` or `account=Realm(seed):x,y,z` entries separated by `;`, where `account` is
/// the decimal [`AccountId`] u128, the optional `Realm(seed)` names a realm the gateway's world holds
/// (`Planet(…)` or `System(…)`; the home system when absent — slice 7 added it so a picture gate can
/// stand an account on a planet's surface), and `x,y,z` is a position measured FROM THAT REALM'S OWN
/// CENTRE, at rest. An optional `@qx,qy,qz,qw` after the position is the facing the account is born
/// with (a unit quaternion in the realm's frame; normalised here; identity when absent). ABSENT / empty
/// ⇒ an EMPTY map ⇒ every account takes the registry's fallback home.
/// Models `resolve_time_multiplier` (an `unwrap_or_default` read + a monomorphic parse).
///
/// # Errors
/// [`ConfigError::Unparseable`] on any malformed entry (a missing `=`, a non-numeric account, or a position
/// that is not exactly three finite `f64`s) — an operator typo fails LOUD at boot, never a silently dropped
/// spawn point.
pub fn resolve_spawn_poses(
    env: &EnvConfig,
) -> Result<std::collections::BTreeMap<vd_core::AccountId, SpawnPose>, ConfigError> {
    let raw = env.string("VD_SPAWN_POSES").unwrap_or_default();
    parse_spawn_poses(raw.trim())
}

/// The `str -> per-account spawn-pose map` parse (monomorphic, off the env body so each arm is covered
/// once, HR5). Empty ⇒ an empty map; each `account=x,y,z` entry ⇒ an at-rest absolute pose in the
/// Universe-root frame; anything malformed ⇒ loud.
fn parse_spawn_poses(
    raw: &str,
) -> Result<std::collections::BTreeMap<vd_core::AccountId, SpawnPose>, ConfigError> {
    use vd_core::glam::DVec3;
    let mut map = std::collections::BTreeMap::new();
    if raw.is_empty() {
        return Ok(map);
    }
    let unparseable = |entry: &str| ConfigError::Unparseable {
        key: "VD_SPAWN_POSES".to_owned(),
        value: entry.to_owned(),
    };
    for entry in raw.split(';').filter(|e| !e.trim().is_empty()) {
        let (acct_raw, coords_raw) = entry.split_once('=').ok_or_else(|| unparseable(entry))?;
        let account = vd_core::AccountId(
            acct_raw
                .trim()
                .parse::<u128>()
                .map_err(|_| unparseable(entry))?,
        );
        // An optional realm before the coordinates: `Planet(7):x,y,z`.
        let (realm, coords_raw) = match coords_raw.rsplit_once(':') {
            Some((realm_raw, rest)) => (
                Some(parse_spawn_realm(realm_raw).ok_or_else(|| unparseable(entry))?),
                rest,
            ),
            None => (None, coords_raw),
        };
        // An optional facing after the position: `x,y,z@qx,qy,qz,qw`.
        let (coords_raw, orient_raw) = match coords_raw.split_once('@') {
            Some((c, q)) => (c, Some(q)),
            None => (coords_raw, None),
        };
        let coords = coords_raw
            .split(',')
            .map(|c| c.trim().parse::<f64>())
            .collect::<Result<Vec<f64>, _>>()
            .map_err(|_| unparseable(entry))?;
        if coords.len() != 3 {
            return Err(unparseable(entry));
        }
        let orient = match orient_raw {
            Some(q) => parse_spawn_facing(q).ok_or_else(|| unparseable(entry))?,
            None => vd_core::glam::DQuat::IDENTITY,
        };
        map.insert(
            account,
            SpawnPose {
                realm,
                offset_m: DVec3::new(coords[0], coords[1], coords[2]),
                orient,
            },
        );
    }
    Ok(map)
}

/// A boot's seed-derived world: the shard's realm REGIONS and the per-realm orbital ELEMENTS of the movers
/// it authors. Named because both the visual and the scale boot arms return exactly this pair.
///
/// It used to be a triple, the third element being each realm's ORIGIN CHAIN — the ancestor list a shard
/// folded to work out where IT sat in the universe. A realm is never told where it sits; only its parent
/// knows that, and the conversion happens there. Nothing is handed a chain any more.
type BootWorld = (
    Vec<vd_core::geometry::RealmRegion>,
    std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
);

/// The containment region forest + the moving-child roster for a shard booting at `scale`, hosting
/// `held_realms` (own realm `hosted`). `Walk` ⇒ the seed NEIGHBOURHOOD + an EMPTY roster — BYTE-IDENTICAL
/// to the pre-FA-5 boot (the exact `realm_neighbourhood_for_held`, and `RealmRegions::with_moving_children`
/// with an empty map is a no-op vs `new`). `Visual` ⇒ the FA-5 single-system forest (`realm_regions_for_config`)
/// plus its orbiting planets as movers (`moving_children_for_config`) — the SAME `(seed, visual config)`
/// builds BOTH, so the regions and the moving roster can NEVER derive from different elements (the vet
/// all-shard-seams-same-config rule; the shard authors each planet's live pose against the same region set).
/// `VisualDemand` ⇒ that SAME compressed-real geometry with the AoI band LIVE (`visual_demand(occupant_v_max_mps,
/// tick_dt_s)`) — the demand cluster spins its children up as a moving occupant crosses into their visibility
/// and reaps them behind. `occupant_v_max_mps` (= `move_speed · time_multiplier`) + `tick_dt_s` feed the
/// `VisualDemand` AoI band ONLY (ignored by `Walk`/`Visual`); they close the M-2 two-home owe (the band's tick
/// dt = the live cluster's). Both visual arms route through [`visual_regions_and_movers`] (the orbit-slowdown
/// knob + the one build path).
/// The WORST-INSTANT reach of every child region — what the boot hands `guard_regions_nest` so the
/// fence can judge a mover at its APOAPSIS instead of at the zeroed centre it stores (the placement
/// arc S4; audit finding 27's cure). The boot is the one party that may name how a child moves: a
/// mover's bound is [`vd_physics::motion::Motion::max_excursion_m`] — THE one closed-form
/// worst-instant accessor, never a re-derived `a·(1+e)` beside it (the batch-review DRY finding: the
/// declared single writer was the one expression nobody called); a static child is judged EXACTLY at
/// its authored offset. The fence itself consumes the map kind-blind.
///
/// THE MOVER ROSTER IS THE NEIGHBOURHOOD'S, NOT THE HOSTED REALM'S (batch review, MAJOR — the
/// zero-reach hole): a shard plants rows it does not author — its OWN row, its ancestors' — and a
/// MOVER among them stores a zeroed centre by construction, so keying the reach on the hosted
/// shard's own moving roster judged that mover at `Fixed(0,0,0)`: the size-only verdict the fence
/// was rebuilt to ban, silently lenient on every shard that does not host the mover's parent (one
/// forest, a different verdict per shard). The roster is therefore derived HERE, from THE world
/// itself, for EVERY parent a region row names — so every mover row gets its Excursion on every
/// shard that plants it, and the `None` arm below is reachable only by a genuinely static child.
/// Boot-time-only knowledge, discarded after the guard: the sim's runtime roster stays the hosted
/// realm's own authored children (SL1 — a realm is never handed its own placement to run with).
/// The reach roster of the subtree this process plants (slice 5: read from the planted subtree, never
/// from the whole forest — that built 3.5 million bodies per shard boot).
#[must_use]
pub fn child_reaches(
    universe_seed: u64,
    held: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    regions: &[vd_core::geometry::RealmRegion],
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) -> std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::geometry::ChildReach> {
    vd_physics::worldgen::child_reaches_planted(
        universe_seed,
        &process_world_config(occupant_v_max_mps, tick_dt_s),
        held,
        lineage,
        regions,
    )
}

#[must_use]
pub fn boot_regions_and_movers(
    universe_seed: u64,
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    hosted: vd_core::pose::RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) -> BootWorld {
    boot_regions_and_movers_in_lineage(
        universe_seed,
        held_realms,
        hosted,
        occupant_v_max_mps,
        tick_dt_s,
        &std::collections::BTreeSet::new(),
    )
}

/// ★ THE BOOT WORLD FOR A SHARD THAT KNOWS ITS OWN LINEAGE (owner ruling 2026-08-30) — the ONE
/// implementation; [`boot_regions_and_movers`] is this with an empty lineage.
///
/// A shard BELOW a star system cannot find itself from its own name. A planet's identifier is a
/// one-way hash of its system's, and a player's apartment is not in the seed at all — the generator
/// emits no station and no area, so no search can ever produce one.
///
/// It does not have to. THE PARENT ALREADY TOLD IT: a spawn demand carries a `RealmCoord`, which
/// names every ancestor by kind and seed, and the orchestrator mints the whole chain in one sweep.
/// The lineage here is that coordinate, read back.
///
/// A realm's parent never changes while it runs — a planet does not change star system, a city does
/// not move to another planet — so this is a fact stated ONCE, at boot, and never maintained.
#[must_use]
pub fn boot_regions_and_movers_in_lineage(
    universe_seed: u64,
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    hosted: vd_core::pose::RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
) -> BootWorld {
    let (regions, movers, _) = boot_world_lit(
        universe_seed,
        held_realms,
        hosted,
        occupant_v_max_mps,
        tick_dt_s,
        lineage,
    );
    (regions, movers)
}

/// A shard's boot world with its light: the regions it holds, its movers' orbits by realm, and
/// the photometric draw of every lit body.
pub type LitBootWorld = (
    Vec<vd_core::geometry::RealmRegion>,
    std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
    Vec<(
        vd_core::pose::RealmId,
        vd_physics::worldgen::StarPhotometrics,
    )>,
);

/// ★ EVERYTHING A SHARD BOOT NEEDS, FROM ONE SUBTREE BUILD (2026-08-30): its regions, its mover
/// roster, and the marker draws for the children it may state a point of light about.
///
/// The boot used to fold its subtree TWICE — once for the regions, once for the draws — and each
/// fold builds the star-system layer, 233 222 bodies on THE world. A shard's boot is what a player
/// waits through at login, so paying for it twice is paid by them.
#[must_use]
pub fn boot_world_lit(
    universe_seed: u64,
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    hosted: vd_core::pose::RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
) -> LitBootWorld {
    boot_world_built(
        universe_seed,
        held_realms,
        hosted,
        occupant_v_max_mps,
        tick_dt_s,
        lineage,
        &[],
        None,
    )
}

/// ★ THE SAME WORLD, PLUS WHAT PEOPLE BUILT HERE (D-MOVE-2) — THE one implementation;
/// [`boot_world_lit`] is this with no berths, which is what a realm holding no built children has.
///
/// The berths are lowered by the SAME code every generated body goes through, and appended last, so a
/// realm with nothing built gets a byte-identical world (SL5 — the physics crate's own gate asserts it).
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn boot_world_built(
    universe_seed: u64,
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    hosted: vd_core::pose::RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    berths: &[(vd_core::pose::RealmId, vd_core::built::Berth)],
    own_row: Option<(
        &[vd_core::pose::RealmId],
        vd_core::geometry::Boundary,
        vd_core::geometry::Boundary,
    )>,
) -> LitBootWorld {
    let (regions, movers, lit) = vd_physics::worldgen::shard_boot_world_built(
        universe_seed,
        &process_world_config(occupant_v_max_mps, tick_dt_s),
        held_realms,
        hosted,
        lineage,
        berths,
        own_row,
    );
    (regions, movers.into_iter().collect(), lit)
}

/// ★ THE CHARTER A SHARD DERIVES FOR ITS OWN BODY (the landform arc, slice 8b stage 2; crossing A1).
///
/// The same world [`boot_world_built`] reads, asked one more question: what are the hosted realm's
/// physical facts, as whole numbers? Derived LOCALLY from the subtree the shard already boots — no
/// message, no wire arm, nothing across a realm boundary (slice 8b §4.2 rule 1; V13's A2 approval is
/// kept unspent).
///
/// `None` for a realm with no body in the seed — a hull, a station, an area, a star system — and for
/// a body whose facts will not all fit the units the record states them in. Its shard then states no
/// surface at all (§4.2 rule 2): it does not guess and it does not default.
#[must_use]
pub fn boot_charter(
    universe_seed: u64,
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    hosted: vd_core::pose::RealmId,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
) -> Option<vd_core::look::BodyCharter> {
    vd_physics::worldgen::body_charter_in_subtree(
        universe_seed,
        &process_world_config(occupant_v_max_mps, tick_dt_s),
        held_realms,
        lineage,
        hosted,
    )
}

/// The WORLD a node boots into, for the SAME `scale` [`boot_regions_and_movers`] selects its regions from.
///
/// Both nodes must describe the same universe or the game is incoherent: the gateway decides which realm a
/// login lands in, and the shard decides what is around them once there. The gateway used to hardcode the
/// walk world regardless of what the shards were told to run, so a visual-scale cluster placed its players
/// by walk-scale geometry — a login resolved in a world with different stars in different places than the
/// one that would then simulate it. Deriving both from `scale` here is what makes that unstateable.
///
/// `Walk` is the HAND-PLACED world (its station and area are fixtures, not generated content); the visual
/// arms are seed-generated. `occupant_v_max_mps`/`tick_dt_s` feed the live AoI band exactly as they do for
/// the regions, so the world a gateway holds carries the same bands the shard evaluates.
/// ★ THE WORLD A GATEWAY BOOTS WITH (foundation slice 5, 2026-09-06): the system layer plus the HOME
/// system's own subtree, where every login lands. Returns the view and the home's lineage set. The
/// full forest ([`boot_world`]) stays for tools and oracles; a serving process never builds it.
///
/// Example: the gateway needs the home system's bound to place a spawn, the home's chain to the root
/// to derive a login's lineage, and the sky. All three are in this view; the other 233 219 systems'
/// planets are not, and the gateway never asks for them.
#[must_use]
pub fn boot_world_for_home(
    universe_seed: u64,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) -> (
    vd_physics::worldgen::WorldView,
    std::collections::BTreeSet<vd_core::pose::RealmId>,
) {
    use vd_physics::worldgen::WorldView;
    let config = process_world_config(occupant_v_max_mps, tick_dt_s);
    let layer = vd_physics::worldgen::system_layer_view(universe_seed, &config);
    let home = vd_core::worldgen::default_home_realm(layer.regions())
        .expect("THE world's system layer names a home system (the first system under the galaxy)");
    let held: std::collections::BTreeSet<vd_core::pose::RealmId> = std::iter::once(home).collect();
    let lineage: std::collections::BTreeSet<vd_core::pose::RealmId> =
        [vd_core::worldgen::UNIVERSE, vd_core::worldgen::GALAXY, home]
            .into_iter()
            .collect();
    (
        WorldView::planted(universe_seed, &config, &held, &lineage),
        lineage,
    )
}

#[must_use]
pub fn boot_world(
    universe_seed: u64,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
) -> vd_physics::worldgen::WorldView {
    use vd_physics::worldgen::WorldView;
    // THE OTHER HALF OF THE MEASURED DISAGREEMENT. A live cluster was read process by process: the
    // orchestrator held `visual-demand` and its own gateway held `visual`, from one launch of one script.
    // This function is where the gateway's half of that came from — three arms, and nothing to stop the
    // two ends being handed different ones. Now there is one world and no argument to get wrong.
    WorldView::generated(
        universe_seed,
        &process_world_config(occupant_v_max_mps, tick_dt_s),
    )
}

/// THE WINDOW LANE's marker roster for one shard boot (Slice A, docs/design/window_lane.md
/// §2.2/§2.8): per DIRECT child of a held realm, the photometric DATUM `(class_code, luma_lsun)`
/// drawn from that child's own generation stream (the owner-ruled R4 datum — the parent authors a
/// sleeping child's point of light). Derived from THE world (`system_photometrics_for_config`,
/// the SAME `(seed, config)` every other boot seam reads — SL5) and FILTERED to the booted
/// forest's direct children of the held realms, so a shard holds datums for exactly the children
/// it may state markers about and nothing else. Empty wherever no child carries a draw (walk
/// stations/areas). Since look_horizon.md slice 1 the BAG is built per child by the sim's
/// `current_bodies` through the one `vd_core::look::marker_bag` codec — the datum here plus the
/// child's own circumscribed extent — so a child with NO draw still states a correctly-sized
/// point of light (the presence floor).
/// THE STAR CATALOGUE this shard states, folded once at boot (S11) — the galaxy's stars and the
/// generation folded from their own bytes.
///
/// ★ THE BOOT IS THE ONLY PARTY THAT CAN DO THIS, and that is structural rather than convenient: the
/// generator crate and the simulation crate cannot see each other (physics → core, sim → wire → core,
/// and no path between). The marker roster crosses that same boundary the same way.
///
/// Returns an EMPTY catalogue on every shard that parents no star systems — which is most of them. A
/// planet states no sky, and an empty catalogue is stated to nobody.
#[must_use]
pub fn star_catalogue_for_boot(
    universe_seed: u64,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    regions: &[vd_core::geometry::RealmRegion],
) -> (
    Vec<vd_core::look::StarRow>,
    u64,
    Option<vd_core::pose::FrameRef>,
) {
    // ★ THE SKY IS FOLDED FROM THE SYSTEM LAYER (owner ruling 2026-08-29). This used to take the
    // FULL forest — every planet and every moon — and keep one row in sixteen. MEASURED on THE
    // world: 3 500 479 objects built to state 233 220 star rows.
    //
    // The `regions` argument is now unused for the fold and stays only so callers do not change in
    // this pass; the rows are byte-identical either way, which the identity gate measures.
    let _ = regions;
    let config = process_world_config(occupant_v_max_mps, tick_dt_s);
    let rows = vd_physics::worldgen::sky_from_system_layer(universe_seed, &config);
    let generation = vd_core::look::catalogue_generation(
        &postcard::to_allocvec(&rows).expect("closed wire types serialize infallibly"),
    );
    // ★ THE FRAME THE SKY IS STATED IN (owner ruling 2026-09-02 R1): the parent of the stars —
    // the galaxy — read off the same layer the rows came from, never a kind test. The composer
    // lifts every observer's origin into it to place the star cloud. A world with no star states
    // no sky and no frame.
    let layer = vd_physics::worldgen::system_layer_view(universe_seed, &config);
    let sky_frame = rows.first().and_then(|first| {
        let star = layer.regions().iter().find(|r| r.realm == first.realm)?;
        vd_core::pose::frame_for_realm(star.parent?, None)
    });
    (rows, generation, sky_frame)
}

#[must_use]
pub fn child_luma_draws(
    universe_seed: u64,
    occupant_v_max_mps: f64,
    tick_dt_s: f64,
    regions: &[vd_core::geometry::RealmRegion],
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    lineage: &std::collections::BTreeSet<vd_core::pose::RealmId>,
) -> std::collections::BTreeMap<vd_core::pose::RealmId, (u8, f64)> {
    let config = process_world_config(occupant_v_max_mps, tick_dt_s);
    child_luma_from_draws(
        regions,
        held_realms,
        &vd_physics::worldgen::subtree_photometrics(universe_seed, &config, held_realms, lineage),
    )
}

/// ★ THE MARKER ROSTER FROM DRAWS ALREADY IN HAND (2026-08-30) — the ONE filter;
/// [`child_luma_draws`] is this with the draws folded for you.
///
/// A shard boot already builds its own subtree to get its regions and movers. Folding the draws
/// there too costs nothing, and it saves a SECOND fold of the star-system layer — 233 222 bodies on
/// THE world — at every shard boot.
#[must_use]
pub fn child_luma_from_draws(
    regions: &[vd_core::geometry::RealmRegion],
    held_realms: &std::collections::BTreeSet<vd_core::pose::RealmId>,
    draws: &[(
        vd_core::pose::RealmId,
        vd_physics::worldgen::StarPhotometrics,
    )],
) -> std::collections::BTreeMap<vd_core::pose::RealmId, (u8, f64)> {
    // ★ THE DIRECT CHILDREN, LOOKED UP — NOT RE-SCANNED PER ROW (2026-08-29).
    //
    // This asked, for every photometric row, whether ANY region carried it as a held realm's child.
    // That is a walk of the whole region list per row, so the pair cost rows × regions. It was
    // harmless while a shard held a handful of children and fatal the moment a galaxy shard held its
    // 233 220: MEASURED, the covering test ran 2 h 23 min at 5.9 GB without finishing.
    //
    // Built once, read by lookup. SL9 names this exact shape — finding which realms a parent holds is
    // a LOOKUP, never a scan, and a cost that grows with the child count is a defect.
    let children_of_held: std::collections::BTreeSet<vd_core::pose::RealmId> = regions
        .iter()
        .filter(|r| r.parent.is_some_and(|parent| held_realms.contains(&parent)))
        .map(|r| r.realm)
        .collect();
    draws
        .iter()
        .filter(|(realm, _)| {
            // A held realm's DIRECT children (their markers) — and the held realm's OWN datum
            // (ruling C: its running self-look carries its colour through the wake handover).
            held_realms.contains(realm) || children_of_held.contains(realm)
        })
        .map(|(realm, draw)| (*realm, vd_physics::worldgen::marker_datum(draw)))
        .collect()
}

// ---- THE WORLD ROSTER — the ONE derivation point for every named realm of THE world -----------

/// THE named realms every process cluster stands on — DERIVED from THE world, never stated.
///
/// WHY THIS EXISTS. The retired cluster shapes named their realms as constants (`System(8)`,
/// `Planet(7)`, `Station(7)`, `Area(7)`) and THE world contains NONE of them: worldgen has no
/// Station/Area arm at all (stations are player-built — those legs return here as roster entries when
/// the block/station slice grows THE world), and a sibling star's seed is generated, never `8`. A
/// cluster naming a realm the world does not contain boots a shard that fails `guard_regions_nest`
/// with 0 ambient roots and DIES — and an occupant steered toward an unhosted realm is dropped with no
/// reply (`saga_runtime`'s "CROSSING UNRESOLVED"). That drop WAS a permanent strand; since the
/// D-WORLD-2 cure the source's armed ttl re-drive retries it a budgeted number of times and then
/// aborts locally, clearing its latch — bounded self-heal, but still a crossing the cluster cannot
/// serve. So this struct is the ONLY place allowed to name a realm of THE world, and it derives
/// every name through [`boot_regions_and_movers`] — the SAME call the shard bin boots with — so the
/// roster and the booted world cannot disagree.
///
/// The three `*_m` fields are the FLIGHT-LAW margins ([`world_roster`] asserts them): every static
/// cluster's gate flies the ±Z polar corridor, and these are what make that corridor provably unable
/// to reach a realm no shard hosts.
#[derive(Clone, Debug, PartialEq)]
pub struct WorldRoster {
    /// The login realm: `default_home_realm` over THE world's regions — the NAMED home system
    /// (`vd_core::worldgen::HOME_SYSTEM`, ruling V13 L27), found under the galaxy.
    pub home: vd_core::pose::RealmId,
    /// The home system's authored placement in the GALAXY's frame — read from the galaxy-hosted
    /// boot, the parent that authors it (SL1), never folded from the root. It used to be asserted
    /// ZERO (J1: the first system under the galaxy happened to sit at the galaxy's origin, which
    /// made a home↔galaxy crossing an identity in the drawn space); the named home sits where the
    /// galaxy puts it, and every gate that read ZERO now reads this.
    pub home_centre: vd_core::glam::DVec3,
    /// The home region's PARENT — the between-systems space every departure lands in.
    pub galaxy: vd_core::pose::RealmId,
    /// The home system's INNERMOST mover — smallest SEMI-MAJOR AXIS, deliberately NOT smallest epoch
    /// radius (the two coincide only at e ≈ 0).
    pub inner: vd_core::pose::RealmId,
    /// The inner mover's orbital elements, exactly as the home shard authors them (the rendezvous
    /// aims by these).
    pub inner_elements: vd_physics::celestial::OrbitalElements,
    /// The galaxy's lowest-seed ring sibling of the home system (lowest seed for determinism).
    pub sibling: vd_core::pose::RealmId,
    /// The sibling's authored placement in the GALAXY's frame — read from the galaxy-hosted boot, the
    /// parent that authors it (SL1), never folded from the root.
    pub sibling_centre: vd_core::glam::DVec3,
    /// I-POLE: the farthest any mover reaches out of the orbital plane PLUS its whole containment
    /// reach (`max over movers of sma·(1+e)·|sin i| + planet_soi + outset`), taken over BOTH systems
    /// the static legs fly — the HOME system and its ring SIBLING, whose orbits are a different
    /// per-system draw (batch review: the sibling's margins used to be a bare comment). Every polar
    /// waypoint a flight plan states uses `|z| >= 2 · pole_altitude_m` — clear of every planet at
    /// every orbital phase by construction.
    pub pole_altitude_m: f64,
    /// I-AXIS: the closest any orbit — home OR ring sibling — comes to the polar (±Z) axis
    /// (`min over movers of sma·(1−e)·cos i`). Asserted `> 2 · planet_soi` per system — what
    /// licenses every ±Z corridor leg, including the chain gate's creep into the sibling.
    pub axis_clearance_m: f64,
    /// I-RADIAL: the smallest clear gap between adjacent orbits, in the home system AND the ring
    /// sibling (`min over adjacent movers of sma_{n+1}·(1−e_{n+1}) − sma_n·(1+e_n)`). Asserted wider
    /// than one planet's containment release reach per system — what licenses the rendezvous and the
    /// lift off the inner planet.
    pub radial_gap_m: f64,
}

/// The planets of a system's mover roster: the movers on their own orbit about the system's origin (a moon the system
/// authors is a satellite of one of them, ruling B137 Q2).
fn planets_of(
    movers: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
) -> std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::celestial::OrbitalElements> {
    movers
        .iter()
        .filter_map(|(realm, motion)| motion.kepler_elements().map(|e| (*realm, e)))
        .collect()
}

/// ★ A PLANET WITH ITS MOONS, as one body for the corridor laws (ruling B137 Q2): each planet's shell is the larger of
/// its own realm's and the farthest its moons reach about it (a moon's apoapsis about its planet and its own shell), so a
/// ±Z corridor clear of the group is clear of every moon. A satellite names its primary (`about`).
fn group_shells(
    movers: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_physics::motion::Motion>,
    shells: &std::collections::BTreeMap<vd_core::pose::RealmId, f64>,
) -> std::collections::BTreeMap<vd_core::pose::RealmId, f64> {
    let planets = planets_of(movers);
    let mut groups: std::collections::BTreeMap<vd_core::pose::RealmId, f64> = planets
        .keys()
        .map(|realm| (*realm, shells.get(realm).copied().unwrap_or(0.0)))
        .collect();
    for (moon, motion) in movers {
        if let vd_physics::motion::Motion::Satellite { about, orbit, .. } = motion.path() {
            let reach = orbit.sma * (1.0 + orbit.ecc) + shells.get(moon).copied().unwrap_or(0.0);
            let group = groups
                .get_mut(about)
                .expect("a satellite's primary is a planet of the same roster");
            *group = group.max(reach);
        }
    }
    groups
}

/// The three ±Z corridor margins over ONE system's mover set — one derivation for the home system
/// AND its ring sibling, so the two cannot be computed by different arithmetic (the chain gate flies
/// the same polar corridor into both).
struct CorridorMargins {
    axis_clearance_m: f64,
    /// The I-AXIS margin NET of each orbit's own 2× shell (the per-planet law's slack).
    axis_net_m: f64,
    pole_altitude_m: f64,
    radial_gap_m: f64,
}

fn corridor_margins(
    movers: &std::collections::BTreeMap<
        vd_core::pose::RealmId,
        vd_physics::celestial::OrbitalElements,
    >,
    shells: &std::collections::BTreeMap<vd_core::pose::RealmId, f64>,
    outset_m: f64,
) -> CorridorMargins {
    use vd_physics::motion::Motion;
    // THE TRUE-SIZE RESTATEMENT (the taxonomy arc's in-system re-solve; the asserts' own
    // standing instruction — "restate the corridor, never this assert"): planet shells are
    // PER-PLANET gravitational SOIs now, so every law reads each mover's OWN shell rather than
    // one config radius. The apoapsis terms read THE one worst-instant accessor
    // (`Motion::max_excursion_m`) — never a re-derived `a·(1+e)` beside it.
    let shell_of = |realm: &vd_core::pose::RealmId| -> f64 {
        shells
            .get(realm)
            .copied()
            .expect("every mover the boot authors has a rostered region shell")
    };
    let axis_clearance_m = movers
        .values()
        .map(|e| e.sma * (1.0 - e.ecc) * e.inclination.cos())
        .fold(f64::INFINITY, f64::min);
    // NET I-AXIS margin: each orbit's polar-axis clearance beyond 2× ITS OWN shell.
    let axis_net_m = movers
        .iter()
        .map(|(r, e)| e.sma * (1.0 - e.ecc) * e.inclination.cos() - 2.0 * shell_of(r))
        .fold(f64::INFINITY, f64::min);
    let pole_altitude_m = movers
        .iter()
        .map(|(r, e)| {
            Motion::Kepler(*e).max_excursion_m(vd_core::pose::Tier::Fine)
                * e.inclination.sin().abs()
                + shell_of(r)
                + outset_m
        })
        .fold(0.0_f64, f64::max);
    let mut by_sma: Vec<(
        &vd_core::pose::RealmId,
        &vd_physics::celestial::OrbitalElements,
    )> = movers.iter().collect();
    by_sma.sort_by(|a, b| a.1.sma.total_cmp(&b.1.sma));
    // NET I-RADIAL gap: adjacent worst-instant annuli separated beyond BOTH planets' own shells.
    let radial_gap_m = by_sma
        .windows(2)
        .map(|w| {
            w[1].1.sma * (1.0 - w[1].1.ecc)
                - Motion::Kepler(*w[0].1).max_excursion_m(vd_core::pose::Tier::Fine)
                - shell_of(w[0].0)
                - shell_of(w[1].0)
        })
        .fold(f64::INFINITY, f64::min);
    CorridorMargins {
        axis_clearance_m,
        axis_net_m,
        pole_altitude_m,
        radial_gap_m,
    }
}

/// Assert the I-AXIS / I-POLE / I-RADIAL flight-law preconditions for ONE system's margins — run for
/// the home system AND the ring sibling, naming the system so a violated corridor names its world.
fn assert_corridor_margins(system: &str, m: &CorridorMargins, outset_m: f64, shell_m: f64) {
    // I-AXIS: no orbit may come within 2× ITS OWN shell of the polar (±Z) axis, or a ±Z corridor
    // leg could thread a planet's shell and strand the dot on an unhosted realm (J-0).
    assert!(
        m.axis_net_m > 0.0,
        "I-AXIS violated ({system}): an orbit approaches the polar (±Z) axis to within 2× its \
         own shell (net margin {:.2} m) — a ±Z corridor leg could thread a planet shell; the \
         world changed under the static flight law, so restate the corridor, never this assert",
        m.axis_net_m,
    );
    // I-POLE: the polar park height (2 × pole_altitude) must itself stay INSIDE the system shell, or a
    // "lift off the planet" polar waypoint would exit the system and fire an unintended crossing.
    assert!(
        2.0 * m.pole_altitude_m + outset_m < shell_m,
        "I-POLE violated ({system}): the polar park height 2×{:.2} m (+ the release outset \
         {outset_m:.2} m) does not fit inside the system shell ({shell_m:.2} m) — an in-system \
         polar waypoint would exit the system; restate the corridor, never this assert",
        m.pole_altitude_m,
    );
    // I-RADIAL: adjacent worst-instant annuli must be separated beyond BOTH planets' own shells
    // plus the release outset, so a ship parked at one orbit's rendezvous is provably clear of
    // both neighbours (and the lift off the inner planet never grazes the next orbit out).
    assert!(
        m.radial_gap_m > outset_m,
        "I-RADIAL violated ({system}): adjacent orbits leave only {:.2} m of clear gap beyond \
         the two shells, within the release outset ({outset_m:.2} m) — the rendezvous/park and \
         the inner-planet lift-off are no longer licensed; restate the corridor, never this \
         assert",
        m.radial_gap_m,
    );
}

/// Derive [`WorldRoster`] from THE world and ASSERT the flight-law preconditions (I-AXIS / I-POLE /
/// I-RADIAL, plus J1) — so a world change that invalidates the static clusters' ±Z corridor fails
/// LOUD at derivation, never as a dot stranded mid-gate on a realm no shard hosts.
///
/// # Panics
/// When THE world stops satisfying a precondition the static flight law stands on, or degenerates
/// (no home realm, no movers, no ring sibling). The cure is restating the corridor against the new
/// world — NEVER weakening an assert.
#[must_use]
pub fn world_roster(p: &DevClusterParams) -> WorldRoster {
    // ★ THE LAYER, NOT THE WHOLE FOREST (2026-08-29). `world` is read for exactly two things below:
    // which realm is home, and which galaxy holds it. Both are star-system questions, and the system
    // layer answers them with identical rows. Building the full forest here built every planet and
    // moon in the galaxy — 3 500 479 bodies, about 7 GB — and discarded all but two lookups.
    let world = vd_physics::worldgen::system_layer_view(
        p.universe_seed,
        &process_world_config(p.move_speed, p.tick_dt),
    );
    let home = vd_core::worldgen::default_home_realm(world.regions())
        .expect("THE world names a home realm (root → galaxy → system)");
    let galaxy = world
        .regions()
        .iter()
        .find(|r| r.realm == home)
        .and_then(|r| r.parent)
        .expect("the home realm nests under a parent (the galaxy)");

    // The HOME shard's own boot: the movers are the children the home realm authors (SL1 — a parent
    // authors its children's placements; nothing here folds an absolute from the root).
    let held_home = std::collections::BTreeSet::from([home]);
    let (_, movers) =
        boot_regions_and_movers(p.universe_seed, &held_home, home, p.move_speed, p.tick_dt);
    assert!(
        !movers.is_empty(),
        "THE world's home system authors orbiting movers — a moverless home has no flight law to check",
    );
    // ★ THE PLANETS: the movers on their own orbit about the system's origin; the moons the system authors (ruling B137
    // Q2) are satellites of them, judged with their planet below.
    let planets = planets_of(&movers);
    let (inner, inner_elements) = planets
        .iter()
        .min_by(|a, b| a.1.sma.total_cmp(&b.1.sma))
        .map(|(realm, elements)| (*realm, *elements))
        .expect("non-empty movers");

    // Per-planet containment reach: each planet's OWN shell (its gravitational SOI at its
    // drawn mass) plus the band's release outset — read off the SAME regions the boot holds.
    let config = vd_physics::worldgen::UniverseConfig::world(p.move_speed, p.tick_dt);
    let (home_regions, _) =
        boot_regions_and_movers(p.universe_seed, &held_home, home, p.move_speed, p.tick_dt);
    let shells_of = |regions: &[vd_core::geometry::RealmRegion], parent: vd_core::pose::RealmId| {
        regions
            .iter()
            .filter(|r| r.parent == Some(parent))
            .map(|r| (r.realm, r.shape.finite_extent()))
            .collect::<std::collections::BTreeMap<_, _>>()
    };
    let shell_of_realm = |regions: &[vd_core::geometry::RealmRegion],
                          realm: vd_core::pose::RealmId| {
        regions
            .iter()
            .find(|r| r.realm == realm)
            .expect("the booted neighbourhood rosters its own realm")
            .shape
            .finite_extent()
    };
    let home_shells = group_shells(&movers, &shells_of(&home_regions, home));
    let home_shell_m = shell_of_realm(&home_regions, home);

    // I-AXIS / I-POLE / I-RADIAL over the HOME system's planets, each with its moons.
    let home_margins = corridor_margins(&planets, &home_shells, config.band.outset_m);
    assert_corridor_margins(
        "the home system",
        &home_margins,
        config.band.outset_m,
        home_shell_m,
    );

    // The GALAXY-hosted boot: the ring placements the galaxy authors for its systems — read from the
    // parent that authors them (SL1; the same discipline the demand suite's neighbour_system uses).
    let held_gal = std::collections::BTreeSet::from([galaxy]);
    let (gal_regions, _) =
        boot_regions_and_movers(p.universe_seed, &held_gal, galaxy, p.move_speed, p.tick_dt);
    // J1, RE-BASED (ruling V13 L27, 2026-09-09): the galaxy AUTHORS the home system's placement, and
    // the roster carries it for every gate that reads where the home draws from the galaxy side.
    // It used to assert ZERO — the first system under the galaxy sat at the galaxy's origin, so a
    // home↔galaxy crossing was an identity in the drawn space. The named home sits where the galaxy
    // puts it; the identity is gone and nothing stood on it but the old asserts.
    let home_region = gal_regions
        .iter()
        .find(|r| r.realm == home)
        .expect("the galaxy authors the home system's placement");
    let home_centre = home_region
        .centre_m(&gal_regions)
        .expect("the galaxy authors its own home system's placement");
    assert!(
        home_centre.is_finite(),
        "J1: the home system's authored placement is a finite point of the galaxy: {home_centre:?}"
    );
    let (sibling, sibling_region) = gal_regions
        .iter()
        .filter(|r| r.parent == Some(galaxy) && r.realm != home)
        .filter_map(|r| match r.realm {
            vd_core::pose::RealmId::System(seed) => Some((seed, r)),
            _ => None,
        })
        .min_by_key(|(seed, _)| *seed)
        .map(|(seed, r)| (vd_core::pose::RealmId::System(seed), r))
        .expect("the multi-star galaxy has a ring sibling of the home system");
    // INVERTED at the cell activation (real-scale addendum §A4.8 row 11): the generator now emits
    // NORMALIZED centres, so a placement carries its magnitude in the INTEGER half — the
    // pre-activation assert ("fits inside one lattice cell") measured the hole this arc closes.
    // Measured on the HOME since 2026-09-09: the named home stands off the galaxy's origin, and the
    // lowest-seed sibling is now the system that sits AT the origin, whose cell is lawfully zero.
    assert_ne!(
        home_region.center.in_parents_frame().cell(),
        vd_core::glam::I64Vec3::ZERO,
        "the home's authored placement rides the integer lattice (normalized centre)",
    );
    // ★ THE FOURTEENTH SITE, AND THE TYPE FOUND IT (slice S9). This read the SIBLING's own step to
    // flatten a centre the GALAXY authored — 2048× wrong the moment those two steps differed, in
    // shipped code rather than a test. It is exactly the defect `ParentCentre` exists to make
    // unwriteable, and the compiler refused it the first time the field carried the type.
    let sibling_centre = sibling_region
        .centre_m(&gal_regions)
        .expect("the galaxy authors its own ring sibling's placement");
    assert_ne!(
        sibling_centre, home_centre,
        "J1: the sibling is NOT where the home is — two systems on one point would be two \
         authorities over one position",
    );

    // The SIBLING shard's own boot: the chain gate's leg E flies the SAME ±Z polar corridor into the
    // ring sibling, whose planets are a DIFFERENT per-system draw (ecc/inclination come off the
    // sibling's own seed stream) — so its corridor margins are ASSERTED here too, never argued from
    // the home's (batch review: the "≥140 m under every sibling planet" clearance was a bare
    // comment; a seed or world-number change widening the sibling's inclinations would have strung
    // the creep through a planet shell with every assert still green).
    let held_sib = std::collections::BTreeSet::from([sibling]);
    let (_, sib_movers) =
        boot_regions_and_movers(p.universe_seed, &held_sib, sibling, p.move_speed, p.tick_dt);
    assert!(
        !sib_movers.is_empty(),
        "THE world's ring sibling authors orbiting movers — a moverless sibling has no corridor \
         margins to check",
    );
    let (sib_regions, _) =
        boot_regions_and_movers(p.universe_seed, &held_sib, sibling, p.move_speed, p.tick_dt);
    let sib_shells = group_shells(&sib_movers, &shells_of(&sib_regions, sibling));
    let sib_shell_m = shell_of_realm(&sib_regions, sibling);
    let sib_margins = corridor_margins(&planets_of(&sib_movers), &sib_shells, config.band.outset_m);
    assert_corridor_margins(
        "the ring sibling",
        &sib_margins,
        config.band.outset_m,
        sib_shell_m,
    );

    WorldRoster {
        home,
        galaxy,
        home_centre,
        inner,
        inner_elements,
        sibling,
        sibling_centre,
        // The roster carries the WORST case over both systems, so a flight plan sized by these
        // fields is licensed in whichever system a leg flies.
        pole_altitude_m: home_margins
            .pole_altitude_m
            .max(sib_margins.pole_altitude_m),
        axis_clearance_m: home_margins
            .axis_clearance_m
            .min(sib_margins.axis_clearance_m),
        radial_gap_m: home_margins.radial_gap_m.min(sib_margins.radial_gap_m),
    }
}

/// Serialize a co-hosted realm SET to the `VD_HELD_REALMS` env format (`kind:seed` comma-separated, e.g.
/// `system:7,planet:7,station:7,area:7`). NO launcher produces it since co-hosting retired with the
/// --triple shape (D-WORLD-6); the codec + the shard-side [`parse_held_realms`] keep unit coverage so
/// the parse cannot rot silently. Sorted (BTreeSet order) so the env is deterministic.
#[must_use]
pub fn held_realms_env(realms: &std::collections::BTreeSet<vd_core::pose::RealmId>) -> String {
    realms
        .iter()
        .map(|r| realm_token(*r))
        .collect::<Vec<_>>()
        .join(",")
}

/// The `kind:seed` token for ONE realm (the `VD_HELD_REALMS` element). Monomorphic — the `RealmId` arm
/// match is covered here, off the iterator body. A `Ship` realm keys on its entity id (a `u128`), encoded
/// as `ship:<u128>` for totality (ships are P8 — never in a P3 `VD_HELD_REALMS` — but the codec stays
/// exhaustive so a future ship co-host round-trips).
fn realm_token(realm: vd_core::pose::RealmId) -> String {
    use vd_core::pose::RealmId;
    match realm {
        RealmId::System(s) => format!("system:{s}"),
        RealmId::Planet(s) => format!("planet:{s}"),
        RealmId::Station(s) => format!("station:{s}"),
        RealmId::Area(s) => format!("area:{s}"),
        RealmId::Star(s) => format!("star:{s}"),
        RealmId::Ship(id) => format!("ship:{}", id.0),
        RealmId::Galaxy(s) => format!("galaxy:{s}"),
        // Seedless, and written with a seed of 0 so the token shape stays `kind:value` for every kind —
        // a parser that had to special-case one word is a parser that will one day forget to.
        RealmId::Universe => "universe:0".to_owned(),
    }
}

/// Parse the `VD_HELD_REALMS` env value (`kind:seed` comma-separated) into the co-hosted realm set. ABSENT
/// or EMPTY ⇒ `{fallback}` (the single-realm default — a shard with no co-hosting knob holds exactly its
/// own realm, byte-identical). A malformed token fails LOUD. `fallback` (this shard's own realm) is ALWAYS
/// included even if the env omits it (a shard always hosts its own realm). The inverse of [`held_realms_env`].
///
/// # Errors
/// Returns the offending token string when a `kind:seed` element is unrecognized or the seed is not a `u64`.
pub fn parse_held_realms(
    raw: &str,
    fallback: vd_core::pose::RealmId,
) -> Result<std::collections::BTreeSet<vd_core::pose::RealmId>, String> {
    let mut set = std::collections::BTreeSet::from([fallback]);
    for token in raw.split(',').map(str::trim).filter(|t| !t.is_empty()) {
        set.insert(parse_realm_token(token)?);
    }
    Ok(set)
}

/// Parse ONE `kind:seed` token into a `RealmId` (monomorphic — the split/kind/seed error arms are covered
/// here off the CSV loop body). `ship:<u128>` decodes an entity-keyed Ship realm (the inverse of the ship
/// arm in [`realm_token`]; P8, never in a P3 rig — kept for round-trip totality).
fn parse_realm_token(token: &str) -> Result<vd_core::pose::RealmId, String> {
    use vd_core::pose::RealmId;
    let (kind, seed_str) = token
        .split_once(':')
        .ok_or_else(|| format!("VD_HELD_REALMS token {token:?} is not `kind:seed`"))?;
    if kind == "ship" {
        let raw: u128 = seed_str
            .parse()
            .map_err(|_| format!("VD_HELD_REALMS token {token:?} has a non-u128 ship id"))?;
        return Ok(RealmId::Ship(vd_core::EntityId(raw)));
    }
    let seed: u64 = seed_str
        .parse()
        .map_err(|_| format!("VD_HELD_REALMS token {token:?} has a non-u64 seed"))?;
    match kind {
        "system" => Ok(RealmId::System(seed)),
        "planet" => Ok(RealmId::Planet(seed)),
        "station" => Ok(RealmId::Station(seed)),
        "area" => Ok(RealmId::Area(seed)),
        "star" => Ok(RealmId::Star(seed)),
        other => Err(format!(
            "VD_HELD_REALMS token {token:?} has unknown kind {other:?}"
        )),
    }
}

// ---- the process-tier lock ---------------------------------------------------

/// THE lock every cluster-booting test holds for its whole body.
///
/// WHY IT EXISTS. `cargo test` runs the test fns inside ONE binary CONCURRENTLY (one thread per
/// test). A test that boots real node binaries needs several CPUs for a few seconds AND needs the
/// ports it reserved to still be free when the children actually bind them. Two such tests running
/// at once contend for both, so whichever wins passes and the others see `/readyz` 503 or an
/// unreachable listener — and WHICH ones fail shuffles run to run. That is a gate that lies: a real
/// regression is indistinguishable from the noise. Serializing at the source makes a green run mean
/// something, no matter how the binary is invoked — by `cargo test --workspace`, by a `just` recipe,
/// or by a developer running it directly. It is deliberately NOT a `justfile` flag, because a flag
/// leaves the documented `cargo test --workspace` still lying.
///
/// THREE THINGS THE CALLER MUST KNOW:
///
/// 1. **Declare it FIRST in the test body**, before any `Cluster` local:
///    ```ignore
///    #[test]
///    fn my_process_test() {
///        let _tier = vd_bins::cluster_tier();
///        let mut cluster = Cluster::new();
///        // ...
///    }
///    ```
///    Rust drops locals in REVERSE declaration order, so declaring the guard first makes it outlive
///    `Cluster::drop` ([`Cluster`]'s `Drop`, which kills AND `wait`s). That wait is what actually
///    frees the bound ports — see [`Cluster::kill_and_reap`], whose doc explains why the reap is
///    load-bearing. Releasing the tier before the reap would hand the next test a set of ports the
///    previous cluster's children still hold.
///
/// 2. **Poison is recovered, deliberately.** A test that panics while holding the tier poisons the
///    mutex; propagating that would turn ONE genuine failure into N spurious ones and re-create the
///    exact "which failure is real?" problem this removes. The lock guards scheduling, not data, so
///    there is no invariant a panic could have broken.
///
/// 3. **THE PREMISE — this is a PROCESS-LOCAL guard.** It is sufficient only because `cargo test`
///    runs test EXECUTABLES sequentially while parallelising WITHIN each one. It gives NO protection
///    under `cargo-nextest` (process per test), nor against two concurrent `cargo` invocations, nor
///    against anything else on the machine holding a port. The complete fix is deterministic
///    per-fixture port bands; see the ledger entry in `docs/design/DEFERRED.md`.
static CLUSTER_TIER: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The thread currently holding [`CLUSTER_TIER`], so [`spawn_node`] can refuse to fork a real binary
/// from a test that forgot the guard. A separate, always-briefly-held lock rather than a field on the
/// guard: the tripwire must be readable from code that does NOT hold the tier.
static TIER_OWNER: std::sync::Mutex<Option<std::thread::ThreadId>> = std::sync::Mutex::new(None);

/// RAII handle for the process tier. Hold it for the whole test body; see [`cluster_tier`].
pub struct ClusterTier {
    /// Held for the guard's lifetime. Never read — the lock IS the effect.
    _guard: std::sync::MutexGuard<'static, ()>,
}

impl Drop for ClusterTier {
    fn drop(&mut self) {
        // Clear the owner BEFORE `_guard` drops (Drop::drop runs ahead of field drops), so the tier is
        // never observably free-but-owned.
        *TIER_OWNER
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }
}

/// Acquire THE process tier — the first statement of every test that boots real node binaries.
/// Blocks until the previous holder's cluster is fully reaped. See [`CLUSTER_TIER`] for the rules.
#[must_use]
pub fn cluster_tier() -> ClusterTier {
    let guard = CLUSTER_TIER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *TIER_OWNER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(std::thread::current().id());
    ClusterTier { _guard: guard }
}

/// Does the calling thread hold the process tier? The tripwire [`spawn_node`] checks.
#[must_use]
pub fn tier_held_by_current_thread() -> bool {
    *TIER_OWNER
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        == Some(std::thread::current().id())
}

/// The remedy a forgotten-guard panic prints. One string so the message, the doc and the
/// source-scanning test cannot drift apart.
pub const TIER_REMEDY: &str = "this test forks a real node binary but does not hold the process tier — add \
     `let _tier = vd_bins::cluster_tier();` as the FIRST statement of the test body \
     (first, so it outlives the Cluster reap that frees the ports)";

// ---- RAII child guard --------------------------------------------------------

/// Owns spawned child processes and KILLS them on drop — so a partial spawn, an
/// early `?`, or a panic can never leak a node holding its ports. Disarm with
/// [`Cluster::into_pids`] only AFTER a durable kill-record (the runfile) exists;
/// the children then outlive the launcher and `down` reaps them by recorded PID.
#[derive(Default)]
pub struct Cluster {
    children: Vec<(&'static str, Child)>,
}

impl Cluster {
    #[must_use]
    pub fn new() -> Cluster {
        Cluster {
            children: Vec::new(),
        }
    }

    pub fn push(&mut self, name: &'static str, child: Child) {
        self.children.push((name, child));
    }

    #[must_use]
    pub fn pids(&self) -> Vec<u32> {
        self.children.iter().map(|(_, c)| c.id()).collect()
    }

    /// The display labels of the spawned children, in spawn order.
    #[must_use]
    pub fn names(&self) -> Vec<&'static str> {
        self.children.iter().map(|(name, _)| *name).collect()
    }

    /// The first child found already exited (a bring-up failure signal).
    pub fn first_exited(&mut self) -> Option<(&'static str, ExitStatus)> {
        for (name, child) in &mut self.children {
            if let Ok(Some(status)) = child.try_wait() {
                return Some((name, status));
            }
        }
        None
    }

    /// SIGKILL + REAP the most-recently-pushed child labelled `name`, and REMOVE it from the reap set (so
    /// its bind port frees for an immediate restart). Panics if no such child is present. For CrashLoop /
    /// restart process tests: the child stays RAII-reaped by the `Cluster` until this is called, so a panic
    /// between spawn and kill never leaks it (unlike a bare `Child`, which does not kill on drop).
    /// SIGKILL the named child and REAP it (block on `wait()`) before returning. The `wait()` reap is
    /// LOAD-BEARING for the immediate same-address restart pattern (e.g. `outbox_sigkill_restart`): it releases
    /// the kernel's hold on the bound UDP port + the redb lock synchronously, so the boot-2 process can rebind
    /// the SAME `reserve_udp_addr()` without a bind race. Dropping the `wait()` (or a future `into_pids`-style
    /// disarm here) would make same-addr restart tests non-deterministically flaky. Reaps the LAST child of the
    /// given name (rposition) so a restart re-`push`ed under the same name kills the right generation.
    pub fn kill_and_reap(&mut self, name: &'static str) {
        let idx = self
            .children
            .iter()
            .rposition(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("Cluster has no child named {name} to kill"));
        let (_, mut child) = self.children.remove(idx);
        let _ = child.kill(); // SIGKILL on Unix
        let _ = child.wait(); // reap (release the port + the redb lock + the zombie) — load-bearing, see doc
    }

    /// SIGTERM (the GRACEFUL k8s pod-stop signal) the most-recently-pushed child labelled `name`,
    /// and DELIBERATELY LEAVE IT IN THE REAP SET. Panics if no such child is present.
    ///
    /// This is the drain-observing twin of [`Cluster::kill_and_reap`] (which SIGKILLs and REMOVES).
    /// Keeping the child owned is the whole point: a graceful-shutdown test must stay alive across
    /// the drain window to observe it, and every assertion in that window can fail. A bare
    /// `std::process::Child` does NOT kill on drop, so a child held outside the `Cluster` purely to
    /// be signalled leaks a running node on the first failed assertion — which then competes for CPU
    /// with every later test in the binary and makes the next failure MORE likely. Signalling
    /// through the `Cluster` keeps RAII cover for the entire drain.
    pub fn sigterm(&mut self, name: &'static str) {
        let idx = self
            .children
            .iter()
            .rposition(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("Cluster has no child named {name} to SIGTERM"));
        signal_pid(self.children[idx].1.id(), Signal::Term);
    }

    /// Block until the most-recently-pushed child labelled `name` EXITS ON ITS OWN, then remove it
    /// from the reap set. Panics if no such child is present. The graceful counterpart to
    /// [`Cluster::kill_and_reap`]: it never signals, so it proves the child terminated by itself —
    /// which is exactly what a SIGTERM-drain test must assert. Returns the exit status.
    pub fn wait_for_exit(&mut self, name: &'static str) -> ExitStatus {
        let idx = self
            .children
            .iter()
            .rposition(|(n, _)| *n == name)
            .unwrap_or_else(|| panic!("Cluster has no child named {name} to wait for"));
        let (_, mut child) = self.children.remove(idx);
        child
            .wait()
            .unwrap_or_else(|e| panic!("wait for {name} to exit: {e}"))
    }

    /// Disarm: hand back the PIDs and forget the children WITHOUT killing them
    /// (the runfile is now the kill record). Call only once bring-up succeeded.
    #[must_use]
    pub fn into_pids(mut self) -> Vec<u32> {
        let pids = self.pids();
        self.children.clear(); // Drop now kills nothing
        pids
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        for (_, child) in &mut self.children {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(test)]
mod cluster_addrs_tests {
    use super::ClusterAddrs;
    use std::collections::BTreeSet;

    #[test]
    fn reserve_yields_eight_distinct_udp_and_nine_distinct_tcp() {
        let a = ClusterAddrs::reserve();
        // TWO separate sets, never one of seventeen — UDP and TCP are separate port namespaces, so a
        // cross-protocol port match is legal and asserting against it would invent a flake.
        let udp: BTreeSet<_> = a.udp_binds().into_iter().collect();
        let tcp: BTreeSet<_> = a.tcp_binds().into_iter().collect();
        assert_eq!(udp.len(), 8);
        assert_eq!(tcp.len(), 9);
        assert_eq!(a.gateway_admin, None);
    }

    #[test]
    fn reserve_binds_each_field_at_its_real_protocol() {
        // THE RED CONTROL for the reservation drift this fixture removes: `shard_b` becomes `VD_BIND`
        // (a QUIC/UDP bind), but thirteen hand-rolled literals reserved it with the TCP helper — so
        // they proved a TCP port free and then bound UDP on that number. Re-binding each field at the
        // protocol it will actually be used with is what pins the mapping.
        let a = ClusterAddrs::reserve();
        for addr in a.udp_binds() {
            std::net::UdpSocket::bind(addr)
                .unwrap_or_else(|e| panic!("{addr} must be free as UDP: {e}"));
        }
        for addr in a.tcp_binds() {
            std::net::TcpListener::bind(addr)
                .unwrap_or_else(|e| panic!("{addr} must be free as TCP: {e}"));
        }
    }

    #[test]
    fn with_gateway_admin_sets_only_that_field() {
        let base = ClusterAddrs::reserve();
        let extra = super::reserve_tcp_addr();
        let with = base.with_gateway_admin(extra);
        assert_eq!(with.gateway_admin, Some(extra));
        assert_eq!(with.udp_binds(), base.udp_binds());
        assert_eq!(with.tcp_binds(), base.tcp_binds());
    }

    #[test]
    fn two_reservations_do_not_overlap_within_a_protocol() {
        // Holding BOTH sets alive at once is the point: it proves `reserve()` does not hand the same
        // port to two live clusters, which a one-at-a-time reservation cannot promise.
        let a = ClusterAddrs::reserve();
        let b = ClusterAddrs::reserve();
        let udp: BTreeSet<_> = a.udp_binds().into_iter().chain(b.udp_binds()).collect();
        let tcp: BTreeSet<_> = a.tcp_binds().into_iter().chain(b.tcp_binds()).collect();
        assert_eq!(udp.len(), 16);
        assert_eq!(tcp.len(), 18);
    }
}

#[cfg(test)]
mod cluster_tier_tests {
    use super::{TIER_REMEDY, cluster_tier, spawn_node, tier_held_by_current_thread};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    /// Run `f` with the panic hook silenced, so a DELIBERATE panic does not spam the gate log and
    /// make a green run look alarming. Restores the previous hook.
    fn without_panic_noise<T>(f: impl FnOnce() -> T) -> T {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let out = f();
        std::panic::set_hook(prev);
        out
    }

    #[test]
    fn the_tier_admits_exactly_one_holder_at_a_time() {
        // THE property: N threads racing for the tier are serialized. `inside` counts concurrent
        // holders; `peak` records the largest count ever observed. If the lock did nothing, several
        // threads would overlap and peak would exceed 1.
        let inside = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let threads: Vec<_> = (0..8)
            .map(|_| {
                let inside = Arc::clone(&inside);
                let peak = Arc::clone(&peak);
                std::thread::spawn(move || {
                    let _tier = cluster_tier();
                    let now = inside.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(now, Ordering::SeqCst);
                    // Hold long enough that a broken lock would demonstrably overlap.
                    std::thread::sleep(std::time::Duration::from_millis(5));
                    inside.fetch_sub(1, Ordering::SeqCst);
                })
            })
            .collect();
        for t in threads {
            t.join().expect("tier thread");
        }
        assert_eq!(peak.load(Ordering::SeqCst), 1);
        assert_eq!(inside.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn a_panicking_holder_does_not_poison_the_tier() {
        // One genuine failure must not cascade into N spurious ones — see the `CLUSTER_TIER` doc.
        let panicked = without_panic_noise(|| {
            std::thread::spawn(|| {
                let _tier = cluster_tier();
                panic!("a test failed while holding the tier");
            })
            .join()
        });
        assert!(panicked.is_err(), "the holder thread must have panicked");
        // The tier is still usable afterwards.
        let _tier = cluster_tier();
        assert!(tier_held_by_current_thread());
    }

    #[test]
    fn the_tier_is_still_held_while_a_later_declared_local_drops() {
        // WHY THIS MATTERS: a `Cluster`'s drop is what kills AND reaps its children, and the reap is
        // what actually frees the ports. Declaring the guard FIRST (so it drops LAST) is what keeps
        // the tier held across that reap. This asserts the convention really has that effect.
        struct Probe(Arc<AtomicBool>);
        impl Drop for Probe {
            fn drop(&mut self) {
                self.0
                    .store(tier_held_by_current_thread(), Ordering::SeqCst);
            }
        }

        let held_at_drop = Arc::new(AtomicBool::new(false));
        {
            let _tier = cluster_tier(); // FIRST  ⇒ drops LAST
            let _probe = Probe(Arc::clone(&held_at_drop)); // SECOND ⇒ drops FIRST
        }
        assert!(held_at_drop.load(Ordering::SeqCst));
    }

    #[test]
    fn declaring_the_guard_last_releases_the_tier_before_the_reap() {
        // The NEGATIVE twin of the test above — the mistake the doc warns against. Keeping both
        // arms makes the ordering rule an asserted property rather than a comment.
        struct Probe(Arc<AtomicBool>);
        impl Drop for Probe {
            fn drop(&mut self) {
                self.0
                    .store(tier_held_by_current_thread(), Ordering::SeqCst);
            }
        }

        let held_at_drop = Arc::new(AtomicBool::new(true));
        {
            let _probe = Probe(Arc::clone(&held_at_drop)); // FIRST  ⇒ drops LAST
            let _tier = cluster_tier(); // SECOND ⇒ drops FIRST
        }
        assert!(!held_at_drop.load(Ordering::SeqCst));
    }

    #[test]
    fn spawn_node_without_the_tier_guard_fails_loud() {
        // The tripwire fires BEFORE `Command::spawn`, so a path that does not exist is fine —
        // reaching an OS error would itself mean the assert did not fire.
        assert!(!tier_held_by_current_thread());
        let caught = without_panic_noise(|| {
            std::panic::catch_unwind(|| {
                let _ = spawn_node("/nonexistent/vd-shard", &[], &[]);
            })
        });
        let payload = caught.expect_err("spawn_node must panic without the tier");
        let msg = payload
            .downcast_ref::<String>()
            .map_or("<not a String>", String::as_str);
        assert!(
            msg.contains("cluster_tier"),
            "the panic must name the remedy; got: {msg}"
        );
        assert_eq!(msg, TIER_REMEDY);
    }

    // ---- the source-scanning completeness test --------------------------------------------------

    /// Every call that ends up forking a real node binary. `spawn_node` is tripwired at runtime, but
    /// the other three are not reachable by that assert — a test can shell out to the launcher, go
    /// through the grouped spawner, or drive the RLM process backend — so the only way to prove
    /// COMPLETE coverage is to read the sources.
    const BOOT_CALLS: [&str; 5] = [
        "Cluster::new(",
        "spawn_node(",
        "spawn_node_grouped(",
        "ProcLaunchBackend::new(",
        "devcluster(",
    ];

    /// `(name, is_test, body)` for every `fn` with a body in `src`.
    fn functions(src: &str) -> Vec<(String, bool, String)> {
        let bytes = src.as_bytes();
        let mut out = Vec::new();
        for (idx, _) in src.match_indices("fn ") {
            // A real definition is preceded by whitespace or a keyword boundary, and the name is an
            // identifier followed by `(` or `<`.
            let after = &src[idx + 3..];
            let name: String = after
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect();
            if name.is_empty() {
                continue;
            }
            let Some(rel) = src[idx..].find('{') else {
                continue;
            };
            let open = idx + rel;
            // Reject `fn` inside a string/comment cheaply: the char before must not be alphanumeric.
            if idx > 0 && (bytes[idx - 1].is_ascii_alphanumeric() || bytes[idx - 1] == b'_') {
                continue;
            }
            let mut depth = 0usize;
            let mut end = open;
            for (i, c) in src[open..].char_indices() {
                if c == '{' {
                    depth += 1;
                } else if c == '}' {
                    depth -= 1;
                    if depth == 0 {
                        end = open + i;
                        break;
                    }
                }
            }
            // `#[test]` (or `#[tokio::test]`) within the attributes just above the fn. Step back by
            // CHARS, not bytes — these sources contain multi-byte punctuation and a byte offset can
            // land mid-character.
            // THE ATTRIBUTE BLOCK, not a fixed character window: an item's attributes run from
            // the last blank line before it, and a long `#[ignore = "…"]` citation can be far
            // more than a couple of hundred characters (the true-scale pixel parks are), which
            // used to push `#[test]` out of a 200-char look-back and make the scanner declare a
            // whole file silent — the anti-vacuity arm firing on its own parser.
            let block_start = src[..idx].rfind("\n\n").map_or(0, |i| i + 2);
            let is_test = src[block_start..idx].contains("test]");
            out.push((name, is_test, src[open..=end].to_owned()));
        }
        out
    }

    /// Does `body` call `callee`? Substring plus a `(` is enough here: these are distinctive
    /// snake_case fixture names, and a false POSITIVE only adds a guard that is harmless.
    fn calls(body: &str, callee: &str) -> bool {
        body.contains(&format!("{callee}("))
    }

    #[test]
    fn every_cluster_booting_test_holds_the_tier() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests");
        let mut offenders: Vec<String> = Vec::new();
        let mut checked = 0usize;
        let mut guarded = 0usize;

        let mut entries: Vec<_> = std::fs::read_dir(&dir)
            .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
            .map(|e| e.expect("dir entry").path())
            .filter(|p| p.extension().is_some_and(|x| x == "rs"))
            .collect();
        entries.sort();
        assert!(!entries.is_empty(), "no process-tier test sources found");

        // ANTI-VACUITY, per file: if the parser ever regresses it would find nothing and the test
        // would pass while measuring nothing. A file that NAMES a boot call must yield at least one
        // booting test. Self-calibrating — no hard-coded count to drift.
        let mut silent_files: Vec<String> = Vec::new();

        for path in entries {
            let src = std::fs::read_to_string(&path).expect("read test source");
            let fns = functions(&src);
            let file_names_a_boot = BOOT_CALLS.iter().any(|c| src.contains(c));
            let mut found_here = 0usize;

            // Seed: functions that name a boot call directly.
            let mut boots: Vec<String> = fns
                .iter()
                .filter(|(_, _, body)| BOOT_CALLS.iter().any(|c| body.contains(c)))
                .map(|(n, _, _)| n.clone())
                .collect();
            // Close transitively: a helper that calls a booting helper also boots. This is the
            // bypass class the runtime tripwire structurally cannot see.
            loop {
                let before = boots.len();
                for (name, _, body) in &fns {
                    if !boots.contains(name) && boots.iter().any(|b| calls(body, b)) {
                        boots.push(name.clone());
                    }
                }
                if boots.len() == before {
                    break;
                }
            }

            for (name, is_test, body) in &fns {
                if !is_test || !boots.contains(name) {
                    continue;
                }
                checked += 1;
                found_here += 1;
                if body.contains("cluster_tier()") {
                    guarded += 1;
                } else {
                    offenders.push(format!(
                        "{}::{name}",
                        path.file_name().unwrap_or_default().to_string_lossy()
                    ));
                }
            }

            if file_names_a_boot && found_here == 0 {
                silent_files.push(
                    path.file_name()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .into(),
                );
            }
        }

        assert!(
            checked > 0,
            "the scanner found no cluster-booting tests — it has stopped measuring anything"
        );
        assert_eq!(
            silent_files,
            Vec::<String>::new(),
            "these files name a cluster boot call but the scanner attributed it to no test — \
             the fn/attribute parser has regressed and is no longer measuring them"
        );
        assert_eq!(guarded, checked);
        assert_eq!(
            offenders,
            Vec::<String>::new(),
            "these tests boot a real cluster without the process tier. {TIER_REMEDY}"
        );
    }
}

#[cfg(test)]
mod world_roster_tests {
    use super::*;

    // (The per-case TempDir helper died with the deleted scene emitter's test — Slice C1,
    // D-LANE-6 🟩: nothing in this module writes a file any more.)

    #[test]
    fn child_luma_draws_cover_exactly_the_held_realms_direct_system_children() {
        // THE WINDOW LANE's boot plumbing (Slice A + C1 → look_horizon slice 1): the marker
        // roster a shard boots with holds a photometric DATUM for EXACTLY the direct children of
        // its held realms that carry a draw — the galaxy shard gets one per star system (the
        // stellar draws) and a system shard gets its planets (the Slice-C1 REFLECTED draws). The
        // bag framing moved to the sim's one marker-bag call. Both counts are DERIVED below.
        let world = boot_world(DEV.universe_seed, DEV.move_speed, DEV.tick_dt);
        let regions = world.regions();
        // Named via the lineage, never a seed literal: a planet's parent IS a star system, and
        // that system's parent IS the galaxy (the ambient Universe/Galaxy shells are System-tagged
        // shells too, so kind-matching alone cannot pick a star system out).
        let a_planet = regions
            .iter()
            .find(|r| matches!(r.realm, vd_core::pose::RealmId::Planet(_)))
            .expect("THE world holds planets");
        let a_system = a_planet.parent.expect("a planet nests under its system");
        let galaxy = regions
            .iter()
            .find(|r| r.realm == a_system)
            .and_then(|r| r.parent)
            .expect("a system nests under the galaxy");
        let draws = child_luma_draws(
            DEV.universe_seed,
            DEV.move_speed,
            DEV.tick_dt,
            regions,
            &std::collections::BTreeSet::from([galaxy]),
            &std::collections::BTreeSet::new(),
        );
        // DERIVED FROM THE WORLD, never a literal. This read `3` — the census of a world that no
        // longer exists — so it failed the moment the galaxy grew. The galaxy carries no draw of its
        // own, so there is no "+1" here, unlike the held-system case below.
        let expected_systems = regions.iter().filter(|r| r.parent == Some(galaxy)).count();
        assert_eq!(
            draws.len(),
            expected_systems,
            "one marker datum per system of THE world"
        );
        for (realm, (class_code, luma_lsun)) in &draws {
            assert!(matches!(realm, vd_core::pose::RealmId::System(_)));
            assert!(*class_code <= 6, "a minted Morgan-Keenan class code");
            assert!(*luma_lsun > 0.0, "a positive main-sequence luminosity");
        }
        // A SYSTEM shard's roster (Slice C1): its planets carry the REFLECTED marker draw
        // (window_lane.md §1.1 item 3b, per direct child — the flag day made it load-bearing:
        // a sleeping realm appears ONLY as its parent's marker).
        let planets = child_luma_draws(
            DEV.universe_seed,
            DEV.move_speed,
            DEV.tick_dt,
            regions,
            &std::collections::BTreeSet::from([a_system]),
            &std::collections::BTreeSet::new(),
        );
        let expected_children = regions
            .iter()
            .filter(|r| r.parent == Some(a_system))
            .count();
        // One datum per direct child (9 reflected planets + the T2 star child) PLUS the held
        // system's OWN datum (ruling C: its running self-look carries its colour).
        assert_eq!(
            planets.len(),
            expected_children + 1,
            "each child's marker datum + the held realm's own"
        );
        for (realm, (class_code, luma_lsun)) in &planets {
            assert!(
                matches!(
                    realm,
                    vd_core::pose::RealmId::Planet(_)
                        | vd_core::pose::RealmId::Star(_)
                        | vd_core::pose::RealmId::System(_)
                ),
                "{realm:?}"
            );
            assert!(
                *class_code <= 6,
                "a reflector carries its illuminator's class"
            );
            assert!(
                luma_lsun.is_finite() && *luma_lsun >= 0.0,
                "a finite reflected luminosity"
            );
        }
        assert!(
            planets.contains_key(&a_system),
            "the own datum rides the map"
        );
        assert_eq!(
            planets
                .keys()
                .filter(|r| matches!(r, vd_core::pose::RealmId::Star(_)))
                .count(),
            1,
            "the star child's marker datum"
        );
    }

    /// The look carrier's arity meets the world fence HERE — the one crate that sees both
    /// (look_horizon.md slice 2): the wire's structural bound is 2 (the Q3 ruling: it STAYS 2),
    /// and THE world's measured climb fits it — the exact predicate every world-deriving
    /// process's boot (the shard's and the gateway's) runs before serving anything.
    #[test]
    fn the_look_carrier_arity_is_two_and_the_worlds_measured_climb_fits_it() {
        assert_eq!(vd_wire::session_flow::LOOK_CARRIER_ARITY, 2);
        let config = vd_physics::worldgen::UniverseConfig::world(DEV.move_speed, DEV.tick_dt);
        assert_eq!(
            vd_physics::worldgen::guard_visibility_climb_bounded(
                DEV.universe_seed,
                &config,
                vd_wire::session_flow::LOOK_CARRIER_ARITY,
            ),
            Ok(()),
        );
    }

    /// ★ G-WAKE-RADIUS, ON THE WORLD (owner ruling 2026-08-29, replacing G-INTEREST-BAND).
    ///
    /// A galaxy shard holds every star system of THE world, and each one carries a LIVE wake radius
    /// derived from its own size. This is the shipped-cluster half of the law the physics crate
    /// pins: a radius never reads a realm's contents, so a shard that builds only its own subtree
    /// derives the same number the whole world does.
    ///
    /// ★ WHAT THIS REPLACED, AND WHY. The old test pinned a SECOND band taken as the maximum over a
    /// system's planets. That band could not survive a shard building only its own subtree — the
    /// planets are one level too deep — and on THE world every one of the 233 220 systems carried a
    /// reach of ZERO, measured. The old test also recomputed the mover roster INSIDE a loop over
    /// every system, which is the quadratic shape this arc has now removed seven times.
    #[test]
    fn g_wake_radius_every_system_the_galaxy_shard_holds_carries_one() {
        let config = vd_physics::worldgen::UniverseConfig::world(DEV.move_speed, DEV.tick_dt);
        let held = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
        let (rows, _) = vd_physics::worldgen::shard_boot_world(
            DEV.universe_seed,
            &config,
            &held,
            vd_core::worldgen::GALAXY,
            &std::collections::BTreeSet::new(),
        );
        let systems: Vec<_> = rows
            .iter()
            .filter(|r| r.parent == Some(vd_core::worldgen::GALAXY))
            .collect();
        // DERIVED, never a literal — the old spelling read `3`, the census of a retired world.
        let expected = vd_physics::worldgen::system_layer_view(DEV.universe_seed, &config)
            .regions()
            .iter()
            .filter(|r| r.parent == Some(vd_core::worldgen::GALAXY))
            .count();
        assert_eq!(
            systems.len(),
            expected,
            "the galaxy shard holds every star system of THE world",
        );
        let without_a_radius = systems
            .iter()
            .filter(|r| r.aoi.spin_up_r_m() <= 0.0)
            .count();
        assert_eq!(
            without_a_radius, 0,
            "no star system is left without a radius — that is the pop this ruling removed",
        );
        // The band is a real band: released strictly further out than it is claimed, so an occupant
        // loitering on the edge cannot make a system flap.
        let unordered = systems
            .iter()
            .filter(|r| r.aoi.tear_down_r_m() <= r.aoi.spin_up_r_m())
            .count();
        assert_eq!(
            unordered, 0,
            "every system's release radius sits outside its claim radius"
        );
    }

    #[test]
    fn world_roster_derives_every_name_from_the_world_and_the_corridor_margins_hold() {
        // `world_roster` itself asserts I-AXIS/I-POLE/I-RADIAL/J1 — reaching the assertions below
        // means THE world passed them. This test pins the STRUCTURE of the derivation (lineage
        // positions, never seeds — a seed literal here would be a second place naming a realm).
        let roster = world_roster(&DEV);
        let world = boot_world(DEV.universe_seed, DEV.move_speed, DEV.tick_dt);
        for realm in [roster.home, roster.galaxy, roster.inner, roster.sibling] {
            assert!(
                world.contains_realm(realm),
                "{realm} must be a realm THE world contains",
            );
        }
        // Lineage: home nests under galaxy; the sibling is a DISTINCT system beside home; the inner
        // mover is one of the home shard's own authored movers, at the smallest semi-major axis.
        let region_parent = |realm| {
            world
                .regions()
                .iter()
                .find(|r| r.realm == realm)
                .and_then(|r| r.parent)
        };
        assert_eq!(region_parent(roster.home), Some(roster.galaxy));
        assert_eq!(region_parent(roster.sibling), Some(roster.galaxy));
        assert_ne!(roster.sibling, roster.home);
        assert_eq!(region_parent(roster.inner), Some(roster.home));
        let held = std::collections::BTreeSet::from([roster.home]);
        let (_, movers) = boot_regions_and_movers(
            DEV.universe_seed,
            &held,
            roster.home,
            DEV.move_speed,
            DEV.tick_dt,
        );
        assert_eq!(
            movers.get(&roster.inner).and_then(|m| m.kepler_elements()),
            Some(roster.inner_elements)
        );
        // The innermost PLANET (the moons the system authors orbit their planets, ruling B137 Q2).
        for elements in movers.values().filter_map(|m| m.kepler_elements()) {
            assert!(
                roster.inner_elements.sma <= elements.sma,
                "the inner mover has the smallest semi-major axis",
            );
        }
        // The margins are real distances, not degenerate zeros — and PRINTED, so a world change
        // shows its measured numbers in the gate log rather than only a pass/fail.
        assert!(roster.axis_clearance_m > 0.0 && roster.axis_clearance_m.is_finite());
        assert!(roster.pole_altitude_m > 0.0 && roster.pole_altitude_m.is_finite());
        assert!(roster.radial_gap_m > 0.0 && roster.radial_gap_m.is_finite());
        // The named home stands off the galaxy's origin, and its sibling stands elsewhere (the
        // lowest-seed sibling is the system AT the origin, lawfully at zero since 2026-09-09).
        assert!(roster.home_centre.length() > 0.0 && roster.home_centre.is_finite());
        assert_ne!(roster.sibling_centre, roster.home_centre);
        eprintln!(
            "[world-roster] home {} at {:.3e} m | galaxy {} | inner {} | sibling {} at {:.1} m; axis clearance \
             {:.2} m, pole altitude {:.2} m, radial gap {:.2} m",
            roster.home,
            roster.home_centre.length(),
            roster.galaxy,
            roster.inner,
            roster.sibling,
            roster.sibling_centre.length(),
            roster.axis_clearance_m,
            roster.pole_altitude_m,
            roster.radial_gap_m,
        );
    }
}

#[cfg(test)]
mod incarnation_tests {
    use super::*;
    use std::collections::BTreeMap;
    use vd_core::pose::RealmId;

    fn env(pairs: &[(&str, &str)]) -> EnvConfig {
        EnvConfig::new(
            pairs
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect::<BTreeMap<_, _>>(),
        )
    }

    // ---- RLM 5f RG-2: the reactive-greeting boot policy -----------------------------------------
    #[test]
    fn resolve_presence_is_none_for_a_static_shard() {
        // No VD_INCARNATION_COOKIE ⇒ a static shard ⇒ no greeting policy (byte-identical boot).
        let e = env(&[("VD_PEERS", "2=127.0.0.1:9000")]);
        assert!(resolve_presence(&e, 0.02).expect("ok").is_none());
    }

    #[test]
    fn resolve_presence_greets_every_booked_peer_at_the_scaled_default() {
        let e = env(&[
            ("VD_INCARNATION_COOKIE", "abc123"),
            (
                "VD_PEERS",
                "2=127.0.0.1:9000,3=127.0.0.1:9001,30=127.0.0.1:9002",
            ),
        ]);
        let p = resolve_presence(&e, 0.02)
            .expect("ok")
            .expect("a demand shard greets");
        // Greets the FULL booked set (ancestors + orchestrator + gateway), not the gateway alone.
        assert_eq!(
            p.peers,
            std::collections::BTreeSet::from([
                vd_core::NodeId(2),
                vd_core::NodeId(3),
                vd_core::NodeId(30),
            ]),
        );
        // Default cadence scales with the tick rate: PRESENCE_REANNOUNCE_SECS (1.0s) / 0.02s = 50 ticks.
        assert_eq!(p.interval_ticks, 50);
    }

    #[test]
    fn resolve_presence_honors_the_tick_override() {
        let e = env(&[
            ("VD_INCARNATION_COOKIE", "abc"),
            ("VD_PEERS", "2=127.0.0.1:9000"),
            ("VD_PRESENCE_INTERVAL_TICKS", "77"),
        ]);
        assert_eq!(
            resolve_presence(&e, 0.02)
                .expect("ok")
                .expect("some")
                .interval_ticks,
            77,
        );
    }

    #[test]
    fn resolve_presence_rejects_a_zero_interval_override() {
        let e = env(&[
            ("VD_INCARNATION_COOKIE", "abc"),
            ("VD_PEERS", "2=127.0.0.1:9000"),
            ("VD_PRESENCE_INTERVAL_TICKS", "0"),
        ]);
        assert!(resolve_presence(&e, 0.02).is_err());
    }

    // ---- RLM RG-4a4: the admin HTTP bind resolver -----------------------------------------------
    #[test]
    fn resolve_admin_is_none_when_unset_or_empty() {
        // Unset ⇒ None (byte-identical: no admin server binds). An explicitly EMPTY value is also None
        // (a ConfigMap that sets VD_ADMIN_ADDR="" must not try to bind "").
        assert!(resolve_admin(&env(&[])).expect("ok").is_none());
        assert!(
            resolve_admin(&env(&[("VD_ADMIN_ADDR", "   ")]))
                .expect("ok")
                .is_none()
        );
    }

    #[test]
    fn resolve_admin_parses_a_socket_addr() {
        let a = resolve_admin(&env(&[("VD_ADMIN_ADDR", "127.0.0.1:9099")]))
            .expect("ok")
            .expect("some");
        assert_eq!(a, "127.0.0.1:9099".parse().expect("addr"));
    }

    #[test]
    fn resolve_admin_rejects_a_malformed_addr() {
        assert!(resolve_admin(&env(&[("VD_ADMIN_ADDR", "not-an-addr")])).is_err());
    }

    #[test]
    fn validate_tick_pair_accepts_matched_rejects_drift() {
        // Matched: 50 Hz ⇔ 0.02 s.
        assert_eq!(validate_tick_pair(50, 0.02), Ok(()));
        assert_eq!(validate_tick_pair(20, 0.05), Ok(()));
        assert_eq!(validate_tick_pair(10, 0.1), Ok(()));
        // Drift: 50 Hz but a 20 Hz dt (the ConfigMap-retune-one-not-the-other footgun) → loud.
        assert_eq!(
            validate_tick_pair(50, 0.05),
            Err(TickPairError {
                tick_hz: 50,
                tick_dt: 0.05,
                expected: 0.02
            })
        );
        // Within epsilon → accepted (float slack).
        assert_eq!(validate_tick_pair(50, 0.02 + TICK_DT_EPSILON / 2.0), Ok(()));
        // Degenerate tick_hz=0 floors to 1 (⇔ dt 1.0), mirroring TickPacer.
        assert_eq!(validate_tick_pair(0, 1.0), Ok(()));
    }

    #[test]
    fn validate_drain_burst_accepts_the_floor_rejects_overshoot() {
        // The shipped DEV pair is within the dest inbox floor (the runtime twin of the const assert).
        assert_eq!(
            validate_drain_burst(DEV.outbound_cap as usize, DEV.max_buffered_inputs as usize),
            Ok(())
        );
        let floor = vd_io_prod::mesh::inbound_capacity_for(DEV.outbound_cap as usize);
        // A ConfigMap lowering VD_OUTBOUND_CAP (shrinking the floor) without the gateway's drain burst is the
        // D-8 silent-shed footgun → loud (usize::MAX inputs overshoot ANY floor).
        assert_eq!(
            validate_drain_burst(DEV.outbound_cap as usize, usize::MAX),
            Err(DrainBurstError {
                outbound_cap: DEV.outbound_cap as usize,
                max_buffered_inputs: usize::MAX,
                floor,
            })
        );
        // Exactly AT the floor is accepted — the boundary is inclusive (`>` floor is the reject).
        assert_eq!(
            validate_drain_burst(DEV.outbound_cap as usize, floor),
            Ok(())
        );
    }

    #[test]
    fn auth_keypair_from_seed_is_deterministic_and_matches_dev() {
        // The dev seed reproduces the dev key exactly (the derivation is the same SigningKey path).
        let (pubkey, signing) = auth_keypair_hex_from_seed(&DEV_AUTH_SEED);
        assert_eq!(pubkey, dev_auth_pubkey_hex());
        assert_eq!(signing, dev_auth_signing_key_hex());
        // A different seed → a different verifying key (a real gen-authkey key is NOT the vetoed dev key).
        let (other_pubkey, other_signing) = auth_keypair_hex_from_seed(&[0x01u8; 32]);
        assert_ne!(other_pubkey, pubkey);
        assert_ne!(other_signing, signing);
    }

    #[test]
    fn parse_bool_env_ladder() {
        assert!(parse_bool_env(&env(&[("K", "1")]), "K").expect("1"));
        assert!(parse_bool_env(&env(&[("K", "TRUE")]), "K").expect("TRUE"));
        assert!(parse_bool_env(&env(&[("K", "yes")]), "K").expect("yes"));
        assert!(!parse_bool_env(&env(&[("K", "0")]), "K").expect("0"));
        assert!(!parse_bool_env(&env(&[("K", "false")]), "K").expect("false"));
        assert!(!parse_bool_env(&env(&[("K", "")]), "K").expect("empty"));
        assert!(!parse_bool_env(&env(&[]), "K").expect("absent = false"));
        assert!(
            parse_bool_env(&env(&[("K", "maybe")]), "K").is_err(),
            "a non-boolean is loud"
        );
    }

    #[test]
    fn resolve_prefers_an_explicit_incarnation() {
        assert_eq!(
            resolve_process_incarnation(&env(&[("VD_PROCESS_INCARNATION", "42")]))
                .expect("explicit wins"),
            42
        );
        // Explicit-but-unparseable is a loud error (not a silent fall-through).
        assert!(resolve_process_incarnation(&env(&[("VD_PROCESS_INCARNATION", "nope")])).is_err());
    }

    #[test]
    fn resolve_uses_the_durable_counter_and_increments() {
        let dir = std::env::temp_dir().join(format!("vd-resolve-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("scratch");
        let _ = std::fs::remove_file(dir.join(BOOT_COUNTER_NAME));
        // The scratch dir is under temp ⇒ the deny-list would reject it; EPHEMERAL_OK=1 is the test escape.
        let e = env(&[
            ("VD_BOOT_STATE_DIR", dir.to_str().expect("utf8")),
            ("VD_BOOT_STATE_EPHEMERAL_OK", "1"),
        ]);
        let first = resolve_process_incarnation(&e).expect("boot1");
        let second = resolve_process_incarnation(&e).expect("boot2");
        assert!(first >= 1);
        assert_eq!(
            second,
            first + 1,
            "the durable counter increments monotonically"
        );
    }

    #[test]
    fn an_empty_durable_root_does_not_fail_open_the_guard() {
        // An empty VD_BOOT_DURABLE_ROOT (an `export X=$UNSET` mistake) must be treated as ABSENT — NOT
        // flip the allow-list into "root='' matches every path". A temp VD_BOOT_STATE_DIR must still be
        // rejected by the deny-list (no ephemeral escape).
        let temp_dir = std::env::temp_dir().join("vd-empty-root-test");
        let e = env(&[
            ("VD_BOOT_STATE_DIR", temp_dir.to_str().expect("utf8")),
            ("VD_BOOT_DURABLE_ROOT", ""),
        ]);
        assert!(
            resolve_process_incarnation(&e).is_err(),
            "an empty durable root must not disable the temp deny-list"
        );
    }

    #[test]
    fn resolve_fails_loud_when_no_durable_source() {
        // Neither VD_PROCESS_INCARNATION nor VD_BOOT_STATE_DIR, no ephemeral escape ⇒ refuse to boot.
        assert!(resolve_process_incarnation(&env(&[])).is_err());
        // With the explicit ephemeral escape, fall back to the wall-clock value (> 0).
        assert!(
            resolve_process_incarnation(&env(&[("VD_BOOT_STATE_EPHEMERAL_OK", "1")]))
                .expect("escape")
                > 0
        );
    }

    /// A unique temp dir per case, removed on drop (the success cases open a real redb file).
    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            TempDir(std::env::temp_dir().join(format!(
                "vd-obx-{tag}-{}-{:p}",
                std::process::id(),
                &tag
            )))
        }
        fn file(&self, name: &str) -> String {
            self.0.join(name).display().to_string()
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn a_launcher_bound_everywhere_is_reached_at_its_fork_host() {
        use std::net::Ipv4Addr;
        // A pod: bound to every interface ⇒ the children dial the pod's own IP at the bind's port.
        assert_eq!(
            reachable_at(
                "0.0.0.0:9000".parse().expect("addr"),
                Ipv4Addr::new(10, 42, 0, 12)
            ),
            "10.42.0.12:9000".parse::<SocketAddr>().expect("addr")
        );
        // One host: a loopback bind is dialable as it is, whatever the fork host says.
        assert_eq!(
            reachable_at(
                "127.0.0.1:9000".parse().expect("addr"),
                Ipv4Addr::new(10, 42, 0, 12)
            ),
            "127.0.0.1:9000".parse::<SocketAddr>().expect("addr")
        );
    }

    #[test]
    fn a_forked_shard_gets_its_own_boot_state_dir_under_the_launchers() {
        let anchors = vec![("VD_BOOT_STATE_DIR", "/var/lib/vd-boot/state".to_owned())];
        assert_eq!(
            child_boot_state_dir(&anchors, NodeId(1000)),
            Some((
                "VD_BOOT_STATE_DIR",
                "/var/lib/vd-boot/state/realm-1000".to_owned()
            ))
        );
        // No dir at the launcher (the dev cluster) ⇒ nothing derived; a blank one counts as absent.
        assert_eq!(child_boot_state_dir(&[], NodeId(1000)), None);
        assert_eq!(
            child_boot_state_dir(&[("VD_BOOT_STATE_DIR", "  ".to_owned())], NodeId(7)),
            None
        );
    }

    #[test]
    fn open_node_outbox_absent_or_blank_path_is_none() {
        assert!(open_node_outbox(&env(&[])).expect("absent ok").is_none());
        assert!(
            open_node_outbox(&env(&[("VD_OUTBOX_PATH", "   ")]))
                .expect("blank ok")
                .is_none(),
            "a blank path is treated as absent (an unset-var expansion must not open a CWD store)"
        );
    }

    #[test]
    fn open_node_outbox_refuses_a_temp_path_without_the_escape() {
        let d = TempDir::new("reject");
        // NodeOutbox is not Debug, so match rather than expect_err (which would need Ok: Debug).
        let e = match open_node_outbox(&env(&[("VD_OUTBOX_PATH", &d.file("out.redb"))])) {
            Err(e) => e,
            Ok(_) => panic!("a temp path with no durable-root + no escape must be refused"),
        };
        assert!(
            e.to_string().contains("temp"),
            "the refusal names the temp hazard: {e}"
        );
    }

    #[test]
    fn open_node_outbox_opens_under_the_ephemeral_escape() {
        let d = TempDir::new("escape");
        let path = d.file("out.redb");
        let ob = open_node_outbox(&env(&[
            ("VD_OUTBOX_PATH", &path),
            ("VD_OUTBOX_EPHEMERAL_OK", "1"),
        ]))
        .expect("opens with the ephemeral escape");
        assert!(ob.is_some(), "a Some outbox on a valid escape path");
        assert!(
            std::path::Path::new(&path).exists(),
            "the redb file was created"
        );
    }

    #[test]
    fn open_node_outbox_allow_lists_a_path_under_the_declared_root() {
        // F2: a declared VD_STORE_DURABLE_ROOT admits a path UNDER it (the cloud PV case) even under $TMPDIR,
        // where the deny-list would reject it; a path OUTSIDE the root is still refused.
        let d = TempDir::new("root");
        let root = d.0.display().to_string();
        let inside = open_node_outbox(&env(&[
            ("VD_OUTBOX_PATH", &d.file("sub/out.redb")),
            ("VD_STORE_DURABLE_ROOT", &root),
        ]))
        .expect("a path under the declared root is admitted");
        assert!(inside.is_some());

        let outside = TempDir::new("outside");
        let e = match open_node_outbox(&env(&[
            ("VD_OUTBOX_PATH", &outside.file("x.redb")),
            ("VD_STORE_DURABLE_ROOT", &root),
        ])) {
            Err(e) => e,
            Ok(_) => panic!("a path outside the declared root must be refused"),
        };
        assert!(
            e.to_string().contains("durable root"),
            "names the root violation: {e}"
        );
    }

    // ---- RLM 5f: the spawned-child anchor env ----------------------------------------------------

    /// ★ F8-14b: the realm manager's times are read once for the orchestrator and the gateway, and the bound for a stop's
    /// word counts the two times that the launcher holds. Without a demand cluster the tuning is the inert default.
    #[test]
    fn the_two_times_of_a_stop_are_in_the_realm_managers_bound() {
        use crate::proc_launch::StopTimes;
        let bounds = |pairs: &[(&str, &str)], demand: bool| {
            let (rlm, stop) = realm_budget(&env(pairs), demand, 20).expect("a budget");
            (rlm.launch_ttl_ticks, rlm.stop_ttl_ticks, stop)
        };
        let secs = |answer, close| StopTimes {
            answer: Duration::from_secs(answer),
            close: Duration::from_secs(close),
        };
        let own = [
            ("VD_BOOT_TICKS_P99", "500"),
            ("VD_REALM_DRAIN_GRACE_MS", "5000"),
            ("VD_REALM_CLOSE_GRACE_MS", "60000"),
        ];
        assert_eq!(
            [bounds(&[], true), bounds(&own, true), bounds(&own, false)],
            [
                (60, 860, secs(3, 30)),    // 3 s for a boot; 3 + 30 + 10 s for a stop
                (500, 1_500, secs(5, 60)), // 5 + 60 + 10 s
                (0, 0, secs(5, 60)),       // the inert default: no sweep, no wait
            ]
        );
        let bad = realm_budget(&env(&[("VD_REALM_CLOSE_GRACE_MS", "long")]), true, 20);
        assert!(bad.is_err(), "a wrong value is loud, never the default");
    }

    /// ★ F8-14b: a signal never names this process's own group (0) or every process of the machine (minus 1).
    #[test]
    fn a_signal_names_one_process_or_its_group_and_never_all() {
        let targets = [0, 1, 2, 4_711, u32::MAX]
            .map(|pid| [false, true].map(|group| signal_target(pid, group)));
        assert_eq!(
            targets,
            [
                [None, None],
                [None, None],
                [Some(2), Some(-2)],
                [Some(4_711), Some(-4_711)],
                [None, None],
            ]
        );
    }

    /// The existence probe asks and sends nothing: this process lives, and a process that ended and was read does not.
    #[test]
    fn the_existence_probe_tells_a_living_process_from_an_ended_one() {
        let mut ended = Command::new("true").spawn().expect("a short process");
        let _ = ended.wait();
        assert_eq!(
            [std::process::id(), ended.id(), u32::MAX].map(pid_alive),
            [true, false, false]
        );
    }

    /// ★ The limit of open files rises to what the system allows, and it never sinks (the step 1 plan's §3.116 item 8).
    #[test]
    fn the_limit_of_open_files_rises_and_never_sinks() {
        let limit = || {
            let mut limit = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            // SAFETY: the system writes the two numbers of `limit`, which lives through the call.
            let read = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) };
            assert_eq!(read, 0);
            (limit.rlim_cur, limit.rlim_max)
        };
        let (before, most) = limit();
        let raised = raise_open_files();
        let (after, _) = limit();
        assert_eq!([raised, raise_open_files()], [Ok(after), Ok(after)]);
        assert!(after >= before.max(most.min(10_240)));
    }

    /// ★ The time of a question bounds all of it (the step 1 plan's §3.116 item 8): a page that takes the question and says
    /// nothing, and one that says one byte each 50 ms, hold the caller no longer than that time. A whole answer comes whole.
    #[test]
    fn a_question_to_a_page_ends_within_its_time() {
        use std::io::{Read, Write};
        fn silent(_: &mut std::net::TcpStream) {
            std::thread::sleep(Duration::from_secs(3));
        }
        fn slow(caller: &mut std::net::TcpStream) {
            let words = "HTTP/1.1 200 OK\r\n\r\nthis answer needs three seconds";
            for byte in words.bytes().cycle().take(60) {
                let _ = caller.write_all(&[byte]);
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        fn whole(caller: &mut std::net::TcpStream) {
            let _ = caller.write_all(b"HTTP/1.1 200 OK\r\n\r\nthe cookie");
        }
        let asked = [silent, slow, whole].map(|talk| {
            let door = std::net::TcpListener::bind("127.0.0.1:0").expect("a page");
            let page = door.local_addr().expect("its address");
            std::thread::spawn(move || {
                let (mut caller, _) = door.accept().expect("a caller");
                let _ = caller.read(&mut [0_u8; 512]);
                talk(&mut caller);
            });
            let begin = Instant::now();
            let answer = admin_get_body(page, "/whoami", Some(Duration::from_millis(300)));
            (answer, begin.elapsed() < Duration::from_millis(1_500))
        });
        assert_eq!(
            asked,
            [
                (None, true),
                (None, true),
                (Some("the cookie".to_owned()), true)
            ],
            "(the answer, whether the caller was free in time) of a silent page, a slow one and a good one"
        );
    }

    /// ★ G-LEASE-TIMES 1 (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5; D-PHYS-1 (iiiiiiiiiiiiii)): EACH PROGRAM RENEWS ITS
    /// LEASES AND READS THEIR AGE BY THE ONE RESOLVED SET (`vd_io_prod::boot::resolve_d3`), and none reads a key by itself. (The life of
    /// a lease is ADDED with the causes' clock: the age of a lease is counted with it.)
    ///
    /// **Example.** The cloud profile states no lease key: it derives the set from the tick rate, and at 20 ticks a second a lease is
    /// renewed at each tenth tick. The orchestrator ran by that set. The computer of a planet read the key alone, found none, and
    /// renewed nothing.
    ///
    /// PREDICTED before the rule: FAILS: both programs read the key.
    #[test]
    fn g_lease_times_1_each_program_renews_by_the_resolved_set() {
        let programs = [
            ("shard", include_str!("bin/shard.rs")),
            ("gateway", include_str!("bin/gateway.rs")),
        ];
        let keys = ["\"VD_LEASE_RENEW_INTERVAL\"", "\"VD_LEASE_TTL\""];
        let resolved = [
            "lease_renew_interval_ticks: d3.directory.lease_renew_interval_ticks,",
            "lease_ttl_ticks: d3.directory.lease_ttl_ticks,",
        ];
        assert_eq!(
            programs.map(|(name, text)| {
                let by_itself = keys.iter().any(|key| text.contains(key));
                let takes_both = resolved.iter().all(|line| text.contains(line));
                (name, by_itself, takes_both)
            }),
            [("shard", false, true), ("gateway", false, true)],
            "(the program, whether it reads a key by itself, whether it takes both resolved times)"
        );
    }

    /// ★ G-LEASE-TIMES 2, A SHARD THAT THE LAUNCHER STARTS runs by the launcher's own lease times, because it inherits the launcher's
    /// whole environment beside the keys that are stated for it.
    ///
    /// PREDICTED before the rule: PASSES. It guards the fact on which the lease times of a launched shard stand.
    #[test]
    fn g_lease_times_2_a_launched_program_inherits_the_launchers_environment() {
        let path = std::env::temp_dir().join(format!("vd-child-env-{}", std::process::id()));
        let log = std::fs::File::create(&path).expect("a log");
        let stated = [("VD_FOR_ALL", "1".to_owned())];
        let own = [("VD_FOR_ONE", "2".to_owned())];
        let program = std::path::Path::new("/usr/bin/env");
        let mut child =
            spawn_node_grouped(program, &stated, &own, std::process::Stdio::null(), log)
                .expect("a program that prints its environment");
        assert!(child.wait().expect("its end").success());
        let said = std::fs::read_to_string(&path).expect("what it printed");
        std::fs::remove_file(&path).expect("the log goes");
        let inherited = format!("PATH={}", std::env::var("PATH").expect("a search path"));
        assert_eq!(
            [inherited.as_str(), "VD_FOR_ALL=1", "VD_FOR_ONE=2"]
                .map(|line| said.lines().any(|said| said == line)),
            [true; 3],
            "the launcher's own variable, one for each child, one for this child"
        );
    }

    #[test]
    fn spawn_anchors_forward_the_5f4_keys_and_stay_byte_identical_when_absent() {
        // Absent 5f-4 keys ⇒ EXACTLY the pre-5f-4 anchor set (byte-identical spawned-child env), and each
        // present key is carried in list order.
        let base = env(&[
            ("VD_TRUST_DIR", "/t"),
            ("VD_TICK_HZ", "50"),
            ("VD_UNIVERSE_SEED", "7"),
        ]);
        assert_eq!(
            spawn_anchors_from_env(&base),
            vec![
                ("VD_TRUST_DIR", "/t".to_owned()),
                ("VD_TICK_HZ", "50".to_owned()),
                ("VD_UNIVERSE_SEED", "7".to_owned()),
            ],
            "only the present pre-5f-4 keys, in list order — the 5f-4 keys absent ⇒ byte-identical"
        );
        // The 5f-4 keys are forwarded when present, in list order (after the earlier keys).
        let armed = env(&[
            ("VD_TICK_HZ", "50"),
            ("VD_BOOT_TICKS_P99", "100"),
            // Set, and deliberately NOT forwarded: a spawned shard cannot read a universe-absolute pose.
            ("VD_SPAWN_POSES", "5=1,2,3"),
            ("VD_LEASE_RENEW_INTERVAL", "25"),
        ]);
        assert_eq!(
            spawn_anchors_from_env(&armed),
            vec![
                ("VD_TICK_HZ", "50".to_owned()),
                ("VD_BOOT_TICKS_P99", "100".to_owned()),
                ("VD_LEASE_RENEW_INTERVAL", "25".to_owned()),
            ],
            "the 5f-4 keys reach the spawned shard so its predictive AoI and lease liveness live — and the \
             universe-absolute spawn map does NOT, because no realm can read one"
        );
        // An empty value is dropped, never forwarded as an empty string.
        assert!(
            spawn_anchors_from_env(&env(&[("VD_BOOT_TICKS_P99", "")])).is_empty(),
            "an empty value is not forwarded"
        );
    }

    #[test]
    fn the_handoff_budget_reaches_a_spawned_shard_and_matches_the_arrival_shield() {
        // The two ends of one hand-off are handed the SAME duration — not by two derivations that happen
        // to agree today, but by reading one. This test fails the day someone gives the source its own.
        let rlm = vd_sim::rlm::RlmTuning::cloud(50);
        let saga = vd_sim::saga::SagaTuning {
            redrive_deadline_ticks: 40,
            abort_deadline_ticks: 200,
        };
        let shield = vd_sim::rlm::derive_arrival_shield_ticks(&rlm, &saga);
        assert_eq!(
            handoff_hold_anchor(true, &rlm, &saga),
            Some(("VD_HANDOFF_HOLD_TICKS", shield.to_string())),
            "a demand orchestrator hands its shards the arrival-shield duration verbatim"
        );
        // The number is the real derivation, not an accidental zero that would make the equality vacuous.
        assert!(shield > 0, "the derived budget is a real window: {shield}");
        // An INERT reconciler hands down nothing, so the child parses no key, defaults to zero, and lets
        // go of a departing occupant the instant it is told to — exactly as before the ledger existed.
        assert_eq!(handoff_hold_anchor(false, &rlm, &saga), None);
    }

    #[test]
    fn the_crossing_redrive_pair_reaches_every_shard_and_matches_the_derivations() {
        // D-WORLD-2: the launcher hands its shards the SAME ttl/budget the vd-sim derivations state —
        // one derivation, read at both launch modes. Fails the day someone plants a literal.
        let saga = vd_sim::saga::SagaTuning {
            redrive_deadline_ticks: 40,
            abort_deadline_ticks: 200,
        };
        assert_eq!(
            crossing_redrive_env(&saga),
            [
                (
                    "VD_CROSSING_TTL_TICKS",
                    vd_sim::saga::derive_request_ttl_ticks(&saga).to_string(),
                ),
                (
                    "VD_CROSSING_REDRIVE_BUDGET",
                    vd_sim::saga::derive_crossing_redrive_budget(&saga).to_string(),
                ),
                // ★ ADDED by slice 2's part 2d: the rows' life W rides the same env.
                (
                    "VD_ROWS_LIFE_TICKS",
                    vd_sim::saga::derive_rows_life_ticks(&saga).to_string(),
                ),
            ],
        );
        // Every STATIC cluster's shared env carries the pair (the walk gate's cluster is static — the
        // exact rig whose unhosted-planet graze stranded the dot before the cure).
        let common = common_env("trust", &DEV);
        let pair = crossing_redrive_env(&vd_sim::saga::SagaTuning::default());
        for (k, v) in pair {
            assert_eq!(
                common.iter().find(|(ck, _)| *ck == k).map(|(_, cv)| cv),
                Some(&v),
                "common_env must carry {k} at the derived value",
            );
        }
        // The defaults derive to a REAL armed posture (never a vacuous zero).
        let armed = vd_sim::saga::derive_request_ttl_ticks(&vd_sim::saga::SagaTuning::default());
        assert!(armed > 0, "the derived ttl is a real window: {armed}");
    }

    /// ★ THE HAND-OVERS' DEADLINES ARE READ ONCE FOR TWO PROGRAMS (F8-15e, a review's finding; ruling PH83; the step 1
    /// plan's §3.123). **Example.** An operator with a slow line between two halls sets the deadlines to 40 and 200
    /// ticks. The orchestrator drives its hand-overs by them, and the gateway keeps the word where a hull stands for
    /// 1 280 ticks and not for 256, so the passenger of a hand-over that takes that long still finds the star.
    #[test]
    fn resolve_saga_tuning_defaults_reads_both_deadlines_and_is_loud_on_bad() {
        let read = |pairs: &[(&str, &str)]| resolve_saga_tuning(&env(pairs)).ok();
        let tuning = |redrive_deadline_ticks, abort_deadline_ticks| {
            Some(vd_sim::saga::SagaTuning {
                redrive_deadline_ticks,
                abort_deadline_ticks,
            })
        };
        let (redrive, abort) = ("VD_SAGA_REDRIVE_DEADLINE", "VD_SAGA_ABORT_DEADLINE");
        assert_eq!(read(&[]), Some(vd_sim::saga::SagaTuning::default()));
        assert_eq!(read(&[(redrive, "40"), (abort, "200")]), tuning(40, 200));
        assert_eq!(read(&[(abort, "200")]), tuning(8, 200));
        let long = read(&[(redrive, "40"), (abort, "200")]).expect("a lawful pair");
        let asks = vd_connection_plane::gateway::AskTuning::derive(&long);
        assert_eq!(asks.place_life_ticks, 1_280);
        // A word that is no number, a deadline of nought, and an abort before the first re-drive are refused.
        assert_eq!(read(&[(redrive, "soon")]), None);
        assert_eq!(read(&[(abort, "soon")]), None);
        assert_eq!(read(&[(redrive, "0")]), None);
        assert_eq!(read(&[(redrive, "40")]), None);
    }

    #[test]
    fn resolve_time_multiplier_defaults_reads_env_override_and_is_loud_on_bad() {
        // ABSENT / empty ⇒ 1.0 (universe rate, byte-identical).
        assert_eq!(resolve_time_multiplier(&env(&[])), Ok(1.0));
        assert_eq!(
            resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "")])),
            Ok(1.0),
        );
        // The orchestrator-wide default is read + trimmed.
        assert_eq!(
            resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "  0.5 ")])),
            Ok(0.5),
        );
        // The per-realm override WINS over the global.
        assert_eq!(
            resolve_time_multiplier(&env(&[
                ("VD_TIME_MULTIPLIER", "0.5"),
                ("VD_REALM_TIME_MULTIPLIER", "2.0"),
            ])),
            Ok(2.0),
        );
        // Non-numeric / zero / negative / non-finite all fail LOUD (time moves forward at a finite rate).
        assert!(resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "fast")])).is_err());
        assert!(resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "0")])).is_err());
        assert!(resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "-1")])).is_err());
        assert!(resolve_time_multiplier(&env(&[("VD_TIME_MULTIPLIER", "inf")])).is_err());
    }

    #[test]
    fn resolve_spawn_poses_is_empty_by_default_parses_entries_and_is_loud_on_bad() {
        use vd_core::glam::{DQuat, DVec3};
        // ABSENT / empty ⇒ EMPTY map (every login origin-at-rest, byte-identical).
        assert_eq!(
            resolve_spawn_poses(&env(&[])),
            Ok(std::collections::BTreeMap::new())
        );
        assert_eq!(
            resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "  ")])),
            Ok(std::collections::BTreeMap::new()),
        );
        // A well-formed multi-entry value parses to at-rest ABSOLUTE poses in the Universe-root frame.
        let got = resolve_spawn_poses(&env(&[(
            "VD_SPAWN_POSES",
            " 5=11,-22,33 ; 7 = 1.5, 2.5, 3.5 ",
        )]))
        .expect("well-formed entries parse");
        let at = |x, y, z| DVec3::new(x, y, z);
        let mut want = std::collections::BTreeMap::new();
        want.insert(
            vd_core::AccountId(5),
            SpawnPose {
                realm: None,
                offset_m: at(11.0, -22.0, 33.0),
                orient: DQuat::IDENTITY,
            },
        );
        want.insert(
            vd_core::AccountId(7),
            SpawnPose {
                realm: None,
                offset_m: at(1.5, 2.5, 3.5),
                orient: DQuat::IDENTITY,
            },
        );
        assert_eq!(got, want);
        // A realm before the coordinates (slice 7): a planet's surface, or a system by name.
        let got = resolve_spawn_poses(&env(&[(
            "VD_SPAWN_POSES",
            "5=Planet(99):1,2,3; 6 = System( 7 ) : 4,5,6",
        )]))
        .expect("a named realm parses");
        assert_eq!(
            got[&vd_core::AccountId(5)],
            SpawnPose {
                realm: Some(vd_core::pose::RealmId::Planet(99)),
                offset_m: at(1.0, 2.0, 3.0),
                orient: DQuat::IDENTITY,
            }
        );
        // A facing after the position (slice 7): normalised; a zero, short or non-numeric one is loud.
        let facing = resolve_spawn_poses(&env(&[(
            "VD_SPAWN_POSES",
            "5=Planet(99):1,2,3@0,2,0,2; 6=4,5,6 @ 0, 0, 0, 1",
        )]))
        .expect("a facing parses");
        assert_eq!(
            facing[&vd_core::AccountId(5)],
            SpawnPose {
                realm: Some(vd_core::pose::RealmId::Planet(99)),
                offset_m: at(1.0, 2.0, 3.0),
                orient: DQuat::from_xyzw(0.0, 2.0, 0.0, 2.0).normalize(),
            }
        );
        assert_eq!(facing[&vd_core::AccountId(6)].orient, DQuat::IDENTITY);
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2,3@0,0,0,0")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2,3@0,0,1")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2,3@0,0,0,x")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2,3@0,0,0,inf")])).is_err());
        assert_eq!(
            got[&vd_core::AccountId(6)].realm,
            Some(vd_core::pose::RealmId::System(7))
        );
        // A realm kind the world does not generate, or a malformed name: loud.
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=Ship(1):1,2,3")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=Planet:1,2,3")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=Planet(x):1,2,3")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=Planet(1:1,2,3")])).is_err());
        // Malformed entries all fail LOUD: missing '=', a non-numeric account, wrong coord count, bad float.
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5,1,2,3")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "abc=1,2,3")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2")])).is_err());
        assert!(resolve_spawn_poses(&env(&[("VD_SPAWN_POSES", "5=1,2,x")])).is_err());
    }

    #[test]
    fn the_boot_builds_the_one_world_and_nothing_can_select_another() {
        use std::collections::BTreeSet;
        // ONE WORLD, ONE TEST. There used to be one of these PER SCALE, which is the defect's own shape
        // rather than a proof against it — a live cluster was measured running two scales at once, the
        // orchestrator on one and its gateway on another. Nothing selects a universe now, so what is left
        // to pin is the property that matters: the boot's REGIONS and its MOVER ROSTER come from the same
        // world, and therefore cannot describe different universes to the two halves that read them.
        let hosted = RealmId::System(7);
        let held: BTreeSet<RealmId> = [hosted].into_iter().collect();
        let (regions, moving) = boot_regions_and_movers(0, &held, hosted, 15.0, 0.02);
        let world = vd_physics::worldgen::UniverseConfig::world(15.0, 0.02);
        assert_eq!(
            regions,
            vd_physics::worldgen::realm_neighbourhood_for_config(0, &held, &world),
            "the boot scopes to THE world's neighbourhood: own realm, ancestors, authored children",
        );
        let expected_movers: std::collections::BTreeMap<_, _> =
            vd_physics::worldgen::moving_children_for_config(0, &world, hosted)
                .into_iter()
                .collect();
        assert_eq!(
            moving, expected_movers,
            "and the movers come from that SAME world, so regions and orbits cannot disagree",
        );
    }

    // ---- Co-hosting: the VD_HELD_REALMS env round-trip + parse guards ---------------------------

    #[test]
    fn held_realms_env_round_trips_all_four_realm_kinds() {
        // Every RealmId kind serializes + re-parses (the `realm_token` / `parse_realm_token` arms). NO
        // launcher produces VD_HELD_REALMS since co-hosting retired with --triple (D-WORLD-6); the codec
        // keeps unit coverage so the shard-side parse cannot rot silently.
        let set = std::collections::BTreeSet::from([
            RealmId::System(7),
            RealmId::Planet(7),
            RealmId::Station(7),
            RealmId::Area(7),
        ]);
        let wire = held_realms_env(&set);
        // Sorted by `RealmId`'s derived Ord (variant declaration order Planet<System<Ship<Station<Area).
        assert_eq!(
            wire, "planet:7,system:7,station:7,area:7",
            "sorted kind:seed CSV"
        );
        assert_eq!(
            parse_held_realms(&wire, RealmId::System(7)).expect("round-trips"),
            set,
        );
        // A Station/Area/Planet token each survives the round-trip (covers all four `parse_realm_token`
        // match arms via a distinct-kind fallback).
        assert_eq!(
            parse_held_realms("area:42", RealmId::Area(42)).expect("area token"),
            std::collections::BTreeSet::from([RealmId::Area(42)]),
        );
        // The Ship arm (P8, never in a P3 rig) round-trips for codec totality — `ship:<u128>`.
        let ship = RealmId::Ship(vd_core::EntityId(0xDEAD_BEEF));
        let ship_set = std::collections::BTreeSet::from([ship]);
        assert_eq!(
            parse_held_realms(&held_realms_env(&ship_set), RealmId::System(7)),
            Ok(std::collections::BTreeSet::from([RealmId::System(7), ship])),
        );
        assert!(
            parse_held_realms("ship:notanumber", RealmId::System(7))
                .expect_err("a non-u128 ship id is loud")
                .contains("non-u128 ship id"),
        );
    }

    #[test]
    fn parse_held_realms_defaults_to_the_fallback_when_absent_or_empty() {
        // ABSENT / EMPTY ⇒ exactly `{fallback}` (the single-realm byte-identical default). Whitespace-only
        // and stray commas degrade to the same (the `filter(!is_empty)` arm).
        let fallback = RealmId::System(9);
        let only = std::collections::BTreeSet::from([fallback]);
        assert_eq!(parse_held_realms("", fallback).expect("empty"), only);
        assert_eq!(parse_held_realms("  ", fallback).expect("blank"), only);
        assert_eq!(parse_held_realms(" , ,", fallback).expect("commas"), only);
        // The fallback is ALWAYS included even if the env omits it (a shard always hosts its own realm).
        assert_eq!(
            parse_held_realms("planet:9", fallback).expect("adds fallback"),
            std::collections::BTreeSet::from([fallback, RealmId::Planet(9)]),
        );
    }

    #[test]
    fn parse_held_realms_is_loud_on_a_malformed_token() {
        // Every parse-error arm fails LOUD (a co-hosting misconfig must never silently degrade): no colon,
        // an unknown kind, a non-u64 seed.
        let fb = RealmId::System(7);
        assert!(
            parse_held_realms("system7", fb)
                .expect_err("no colon is loud")
                .contains("not `kind:seed`")
        );
        assert!(
            parse_held_realms("moon:7", fb)
                .expect_err("unknown kind is loud")
                .contains("unknown kind")
        );
        assert!(
            parse_held_realms("system:x", fb)
                .expect_err("non-u64 seed is loud")
                .contains("non-u64 seed")
        );
    }

    // ---- Track R / 1d.2: the dual-shard env builders + boundaries helper --------------------------

    /// The slot work dir these env-shape tests state. Nothing is written here — the builders only
    /// name a file inside it — so a fixed path keeps the expected strings readable.
    fn test_work_dir() -> &'static std::path::Path {
        std::path::Path::new("/tmp/vd-slot")
    }

    /// Loopback addrs distinct per role so a mis-booked peer is visible in an assert. Every field is a
    /// unique port, so a `book(...)` mismatch shows up as a wrong port string.
    fn dual_addrs() -> ClusterAddrs {
        ClusterAddrs {
            orchestrator: loopback(9001),
            gateway: loopback(9002),
            shard: loopback(9003),
            admin: loopback(9004),
            gateway_admin: None,
            orchestrator_probe: loopback(9005),
            gateway_probe: loopback(9006),
            shard_probe: loopback(9007),
            shard_b: loopback(9008),
            shard_b_probe: loopback(9009),
            galaxy: loopback(9010),
            galaxy_probe: loopback(9011),
            planet: loopback(9012),
            planet_probe: loopback(9013),
            station: loopback(9014),
            station_probe: loopback(9015),
            area: loopback(9016),
            area_probe: loopback(9017),
        }
    }

    /// Look up a key's value in a rendered env vec (None if absent).
    fn env_value<'a>(env: &'a [(&'static str, String)], key: &str) -> Option<&'a str> {
        env.iter().find(|(k, _)| *k == key).map(|(_, v)| v.as_str())
    }

    // ---- RLM RG-4b: the DEMAND cluster env ------------------------------------------------------
    #[test]
    fn demand_orchestrator_env_arms_the_reconciler_and_books_no_shard() {
        let a = dual_addrs();
        let d = orchestrator_env(&a, &DEV, "store", ClusterShape::Demand);
        // ARMED, and NOT the static forest (the exact XOR misconfig the bin fail-loud-rejects).
        assert_eq!(env_value(&d, "VD_DEMAND"), Some("1"));
        assert_eq!(env_value(&d, "VD_STATIC_FOREST"), None);
        assert_eq!(env_value(&d, "VD_ROSTER"), None);
        // The gateway is the ONLY booked peer + clock follower — NO shard exists until demand spawns one.
        assert_eq!(
            env_value(&d, "VD_PEERS"),
            Some(format!("{}={}", GATEWAY.0, a.gateway)).as_deref()
        );
        assert_eq!(
            env_value(&d, "VD_CLOCK_PEERS"),
            Some(GATEWAY.0.to_string()).as_deref()
        );
        // It carries the seed + boot horizon + RLM port band + the 5 shard-spawn anchors its harvest forwards.
        assert_eq!(
            env_value(&d, "VD_UNIVERSE_SEED"),
            Some(DEV.universe_seed.to_string()).as_deref()
        );
        // NO WORLD KNOB IS EXPORTED, and that is now the property worth pinning. This used to assert the
        // cluster exported a scale — and a live cluster was measured with its orchestrator on one value
        // and its own gateway on another, in a single launch, because a knob that exists can be set twice.
        // Asserting its ABSENCE is the assertion that could have caught that; asserting its value never
        // could, because both halves were individually "correct".
        assert_eq!(
            env_value(&d, "VD_UNIVERSE_SCALE"),
            None,
            "there is one world; nothing selects it, so nothing may be handed a different one",
        );
        assert_eq!(
            env_value(&d, "VD_BOOT_TICKS_P99"),
            Some(DEV.boot_ticks_p99.to_string()).as_deref()
        );
        assert_eq!(
            env_value(&d, "VD_RLM_FIRST_PORT"),
            Some(RLM_DEMAND_FIRST_PORT.to_string()).as_deref()
        );
        assert_eq!(
            env_value(&d, "VD_RLM_PORT_LIMIT"),
            Some(RLM_DEMAND_PORT_LIMIT.to_string()).as_deref()
        );
        assert_eq!(
            env_value(&d, "VD_TICK_DT"),
            Some(DEV.tick_dt.to_string()).as_deref()
        );
        assert_eq!(
            env_value(&d, "VD_MINT_SEED"),
            Some(DEV.mint_seed.to_string()).as_deref()
        );
    }

    #[test]
    fn demand_gateway_env_arms_dynamic_home_and_books_no_shard() {
        let a = dual_addrs();
        let g = gateway_env(&a, "pub", &DEV, ClusterShape::Demand);
        assert_eq!(env_value(&g, "VD_DEMAND"), Some("1"));
        // VD_SHARD stays the login-home DEFAULT id, but SHARD is NOT booked in VD_PEERS.
        assert_eq!(
            env_value(&g, "VD_SHARD"),
            Some(SHARD.0.to_string()).as_deref()
        );
        let peers = env_value(&g, "VD_PEERS").expect("peers");
        assert!(
            !peers.contains(&format!("{}={}", SHARD.0, a.shard)),
            "no static shard booked: {peers}"
        );
        assert!(
            peers.contains(&format!("{}={}", ORCH.0, a.orchestrator)),
            "the orchestrator is booked: {peers}"
        );
        // A CLIENT IS NEVER BOOKED: the gateway learns it from the connection it dialed in on.
        // The book holds exactly the orchestrator.
        assert_eq!(peers, format!("{}={}", ORCH.0, a.orchestrator));
        // No static-shard roster key (there are no static shards).
        assert_eq!(env_value(&g, "VD_KNOWN_SHARDS"), None);
    }

    #[test]
    fn demand_gateway_env_emits_admin_addr_only_when_booked() {
        let mut a = dual_addrs();
        assert_eq!(
            env_value(
                &gateway_env(&a, "pub", &DEV, ClusterShape::Demand),
                "VD_ADMIN_ADDR"
            ),
            None
        );
        a.gateway_admin = Some(loopback(9099));
        assert_eq!(
            env_value(
                &gateway_env(&a, "pub", &DEV, ClusterShape::Demand),
                "VD_ADMIN_ADDR"
            ),
            Some(loopback(9099).to_string()).as_deref()
        );
    }

    #[test]
    fn orchestrator_env_dual_books_the_galaxy_clock_and_roster_inert_when_single() {
        let a = dual_addrs();
        let single = orchestrator_env(&a, &DEV, "store", ClusterShape::Single);
        let dual = orchestrator_env(&a, &DEV, "store", ClusterShape::Dual);

        // VD_ROSTER: absent single, present=GALAXY dual (the D-37 re-home candidate set).
        assert_eq!(env_value(&single, "VD_ROSTER"), None);
        assert_eq!(
            env_value(&dual, "VD_ROSTER"),
            Some(GALAXY.0.to_string()).as_deref()
        );

        // VD_CLOCK_PEERS: {GW,SHARD} single vs {GW,SHARD,GALAXY} dual (the galaxy's follower clock
        // must advance or it never wins its realm lease).
        assert_eq!(
            env_value(&single, "VD_CLOCK_PEERS"),
            Some(format!("{},{}", GATEWAY.0, SHARD.0)).as_deref()
        );
        assert_eq!(
            env_value(&dual, "VD_CLOCK_PEERS"),
            Some(format!("{},{},{}", GATEWAY.0, SHARD.0, GALAXY.0)).as_deref()
        );

        // VD_PEERS: the galaxy is booked ONLY in dual (each initiator books it).
        let galaxy_book = format!("{}={}", GALAXY.0, a.galaxy);
        assert!(
            !env_value(&single, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
        assert!(
            env_value(&dual, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
    }

    #[test]
    fn orchestrator_env_chain_books_all_three_extras_in_roster_clock_and_peers() {
        // The Chain orchestrator drives the clock to EVERY extra realm-shard and lists each in the
        // re-home roster, so the galaxy (the between-space parent), the inner planet, and the sibling
        // star all win their leases and rest authority.
        let a = dual_addrs();
        let chain = orchestrator_env(&a, &DEV, "store", ClusterShape::Chain);

        // VD_ROSTER = {GALAXY, PLANET, SIBLING} in roster order.
        assert_eq!(
            env_value(&chain, "VD_ROSTER"),
            Some(format!("{},{},{}", GALAXY.0, PLANET_SHARD.0, SHARD_B.0)).as_deref()
        );
        // VD_CLOCK_PEERS = {GW, SHARD, GALAXY, PLANET, SIBLING} — every follower's clock must advance.
        assert_eq!(
            env_value(&chain, "VD_CLOCK_PEERS"),
            Some(format!(
                "{},{},{},{},{}",
                GATEWAY.0, SHARD.0, GALAXY.0, PLANET_SHARD.0, SHARD_B.0
            ))
            .as_deref()
        );
        // VD_PEERS books ALL THREE extra shards.
        let peers = env_value(&chain, "VD_PEERS").expect("VD_PEERS is always emitted");
        assert!(peers.contains(&format!("{}={}", GALAXY.0, a.galaxy)));
        assert!(peers.contains(&format!("{}={}", PLANET_SHARD.0, a.planet)));
        assert!(peers.contains(&format!("{}={}", SHARD_B.0, a.shard_b)));
    }

    #[test]
    fn gateway_env_dual_books_the_galaxy_and_emits_known_shards_inert_when_single() {
        let a = dual_addrs();
        let single = gateway_env(&a, "pub", &DEV, ClusterShape::Single);
        let dual = gateway_env(&a, "pub", &DEV, ClusterShape::Dual);

        // VD_KNOWN_SHARDS: absent single, =GALAXY dual (so a galaxy frame is node-class dispatchable).
        assert_eq!(env_value(&single, "VD_KNOWN_SHARDS"), None);
        assert_eq!(
            env_value(&dual, "VD_KNOWN_SHARDS"),
            Some(GALAXY.0.to_string()).as_deref()
        );

        // The galaxy peer is booked ONLY in dual; VD_SHARD (the login shard) stays SHARD in both.
        let galaxy_book = format!("{}={}", GALAXY.0, a.galaxy);
        assert!(
            !env_value(&single, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
        assert!(
            env_value(&dual, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
        assert_eq!(
            env_value(&single, "VD_SHARD"),
            Some(SHARD.0.to_string()).as_deref()
        );
        assert_eq!(
            env_value(&dual, "VD_SHARD"),
            Some(SHARD.0.to_string()).as_deref()
        );
    }

    #[test]
    fn gateway_env_chain_books_and_lists_all_three_extras_as_known_shards() {
        // The Chain gateway must BOOK every extra shard (the durable session-route swaps to each
        // successive source across the multi-hop walk) and class each as known (so each shard→gateway
        // frame is node-class dispatchable), while VD_SHARD (the login shard) stays SHARD.
        let a = dual_addrs();
        let chain = gateway_env(&a, "pub", &DEV, ClusterShape::Chain);

        assert_eq!(
            env_value(&chain, "VD_KNOWN_SHARDS"),
            Some(format!("{},{},{}", GALAXY.0, PLANET_SHARD.0, SHARD_B.0)).as_deref()
        );
        let peers = env_value(&chain, "VD_PEERS").expect("VD_PEERS is always emitted");
        assert!(peers.contains(&format!("{}={}", GALAXY.0, a.galaxy)));
        assert!(peers.contains(&format!("{}={}", PLANET_SHARD.0, a.planet)));
        assert!(peers.contains(&format!("{}={}", SHARD_B.0, a.shard_b)));
        assert_eq!(
            env_value(&chain, "VD_SHARD"),
            Some(SHARD.0.to_string()).as_deref()
        );
    }

    #[test]
    fn shard_env_dual_books_the_galaxy_inert_when_single_and_injects_no_boundaries() {
        let a = dual_addrs();
        let single = shard_env(&a, &DEV, ClusterShape::Single, test_work_dir());
        let dual = shard_env(&a, &DEV, ClusterShape::Dual, test_work_dir());
        let galaxy_book = format!("{}={}", GALAXY.0, a.galaxy);
        // Each shard books the other ONLY in dual (the cross-shard mesh); single is byte-identical.
        assert!(
            !env_value(&single, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
        assert!(
            env_value(&dual, "VD_PEERS")
                .expect("VD_PEERS is always emitted")
                .contains(&galaxy_book)
        );
        // The home shard hosts the home realm in both modes, and NO boundary is injected in ANY shape:
        // THE world's own home shell IS the crossing boundary (the seed neighbourhood boots).
        assert_eq!(
            env_value(&dual, "VD_REALM_SEED"),
            Some(DEV.realm_seed.to_string()).as_deref()
        );
        for env in [
            &single,
            &dual,
            &shard_env(&a, &DEV, ClusterShape::Chain, test_work_dir()),
        ] {
            // The SL5 guard, key-shape not key-name: NO shape's env carries ANY boundary-file key
            // (the deleted injection knobs must stay deleted, whatever a revival would call itself).
            assert_eq!(
                env.iter().find(|(k, _)| k.contains("BOUNDARIES")),
                None,
                "no boundary-file injection key in any shape's shard env (SL5)"
            );
            assert_eq!(env_value(env, "VD_HELD_REALMS"), None);
        }
    }

    #[test]
    fn single_shard_env_is_byte_identical_to_dual_false() {
        // H-1 inert-parity: the `ClusterShape::Single` arm of every builder emits EXACTLY the pre-Track-R
        // env, so a single-shard `up` / the process_parity gate stays byte-identical. (Asserted
        // field-by-field against the hand-written expected today's env — a regression flips this loud.)
        let a = dual_addrs();

        let orch = orchestrator_env(&a, &DEV, "store", ClusterShape::Single);
        assert_eq!(
            orch,
            vec![
                ("VD_NODE_ID", ORCH.0.to_string()),
                ("VD_BIND", a.orchestrator.to_string()),
                ("VD_PEERS", book(&[(GATEWAY, a.gateway), (SHARD, a.shard)])),
                ("VD_EPOCH", DEV.epoch.to_string()),
                ("VD_CLOCK_PEERS", format!("{},{}", GATEWAY.0, SHARD.0)),
                ("VD_LEASE_TTL", DEV.lease_ttl.to_string()),
                ("VD_ADMIN_ADDR", a.admin.to_string()),
                ("VD_PROBE_ADDR", a.orchestrator_probe.to_string()),
                ("VD_STORE_PATH", "store".to_owned()),
                ("VD_STORE_EPHEMERAL_OK", "1".to_owned()),
                // (No outbox key: the orchestrator keeps no outbox by design, and a forked child derives
                // its own outbox escape from THIS store escape — `child_env`, slice 5 — so nothing stray
                // rides the anchors for the cloud preflight to refuse.)
                // RLM 5f-1: the static-boot marker (every harness shape pre-spawns its shards, so an armed
                // `VD_DEMAND` reconciler must be refused). INERT while `VD_DEMAND` is unset ⇒ boot behaviour
                // stays byte-identical; only the env LIST grew by this one marker.
                ("VD_STATIC_FOREST", "1".to_owned()),
            ]
        );

        let gw = gateway_env(&a, "pub", &DEV, ClusterShape::Single);
        assert_eq!(
            gw,
            vec![
                ("VD_NODE_ID", GATEWAY.0.to_string()),
                ("VD_BIND", a.gateway.to_string()),
                (
                    "VD_PEERS",
                    book(&[(ORCH, a.orchestrator), (SHARD, a.shard)])
                ),
                ("VD_ORCH", ORCH.0.to_string()),
                ("VD_SHARD", SHARD.0.to_string()),
                ("VD_AUTH_PUBKEY", "pub".to_owned()),
                ("VD_SESSION_SEED", DEV.session_seed.to_string()),
                ("VD_MAX_SESSIONS", DEV.max_sessions.to_string()),
                (
                    "VD_MAX_BUFFERED_INPUTS",
                    DEV.max_buffered_inputs.to_string()
                ),
                ("VD_PROBE_ADDR", a.gateway_probe.to_string()),
                static_handoff_hold_env(&DEV),
                // The gateway now BUILDS THE WORLD (it decides which realm a login lands in), so it carries
                // the same two world inputs every shard always has. It used to resolve logins against a
                // hardcoded walk-scale universe no matter which one the shards were told to run.
                ("VD_TICK_DT", DEV.tick_dt.to_string()),
                ("VD_SPEED", DEV.move_speed.to_string()),
            ]
        );

        let shard = shard_env(&a, &DEV, ClusterShape::Single, test_work_dir());
        assert_eq!(
            shard,
            vec![
                ("VD_NODE_ID", SHARD.0.to_string()),
                ("VD_BIND", a.shard.to_string()),
                (
                    "VD_PEERS",
                    book(&[(ORCH, a.orchestrator), (GATEWAY, a.gateway)])
                ),
                ("VD_REALM_SEED", DEV.realm_seed.to_string()),
                ("VD_SPEED", DEV.move_speed.to_string()),
                ("VD_TICK_DT", DEV.tick_dt.to_string()),
                ("VD_ORCH", ORCH.0.to_string()),
                ("VD_MINT_SEED", DEV.mint_seed.to_string()),
                ("VD_INPUT_LOG_CAP", DEV.input_log_cap.to_string()),
                ("VD_REALM_RECHECK", DEV.realm_recheck.to_string()),
                ("VD_SNAPSHOT_BUDGET", DEV.snapshot_budget.to_string()),
                ("VD_PROBE_ADDR", a.shard_probe.to_string()),
                // Foundation slice 4: the shard's own durable outbox, named by its node id in the
                // slot work dir, plus the escape the $TMPDIR slot needs. The two keys are the ONLY
                // growth in this env — every other value is what it was.
                ("VD_OUTBOX_PATH", node_outbox_path(test_work_dir(), SHARD)),
                ("VD_OUTBOX_EPHEMERAL_OK", "1".to_owned()),
            ]
        );
    }

    // ---- NODE-PER-REALM realm-shard env builders ------------------------------------------------

    #[test]
    fn realm_kind_token_round_trips_through_realm_from_kind_seed() {
        use vd_core::pose::RealmId;
        for realm in [
            RealmId::System(7),
            RealmId::Planet(7),
            RealmId::Station(7),
            RealmId::Area(7),
        ] {
            let token = realm_kind_token(realm);
            let seed = realm_seed_of(realm);
            assert_eq!(
                realm_from_kind_seed(token, seed),
                Ok(realm),
                "the VD_REALM_KIND token round-trips for {realm}"
            );
        }
        // An ABSENT/empty kind defaults to System(seed) — the byte-identical legacy shard boot.
        assert_eq!(realm_from_kind_seed("", 7), Ok(RealmId::System(7)));
        // An unknown kind fails LOUD (never a silent wrong realm).
        assert!(realm_from_kind_seed("nope", 7).is_err());
    }

    #[test]
    fn realm_shards_zip_the_roster_realms_onto_their_fixed_slots() {
        // realm_shards and roster_realms read the SAME fan-out, so the shard list is exactly the
        // roster's extras zipped onto the fixed node/port slots — and the shapes that book nothing
        // list nothing.
        let a = dual_addrs();
        let roster = world_roster(&DEV);
        for shape in [ClusterShape::Single, ClusterShape::Demand] {
            assert!(
                realm_shards(shape, &a, &DEV).is_empty(),
                "{shape:?} books no extra realm-shard"
            );
        }
        let dual = realm_shards(ClusterShape::Dual, &a, &DEV);
        assert_eq!(
            dual.iter().map(|s| (s.node, s.realm)).collect::<Vec<_>>(),
            vec![(GALAXY, roster.galaxy)],
        );
        assert_eq!((dual[0].quic, dual[0].probe), (a.galaxy, a.galaxy_probe));
        let chain = realm_shards(ClusterShape::Chain, &a, &DEV);
        assert_eq!(
            chain.iter().map(|s| (s.node, s.realm)).collect::<Vec<_>>(),
            vec![
                (GALAXY, roster.galaxy),
                (PLANET_SHARD, roster.inner),
                (SHARD_B, roster.sibling),
            ],
        );
        assert_eq!((chain[1].quic, chain[1].probe), (a.planet, a.planet_probe));
        assert_eq!(
            (chain[2].quic, chain[2].probe),
            (a.shard_b, a.shard_b_probe)
        );
    }

    #[test]
    fn every_shape_names_only_realms_of_the_world() {
        // THE GUARD (D-WORLD-8's cure): every realm a shape pre-books must be a realm THE world
        // contains. The retired Triple/Forest shapes named System(8)/Planet(7)/Station(7)/Area(7) —
        // none exist on THE world — so their extra shards died at boot (`guard_regions_nest`, 0
        // ambient roots) and the gates atop them pinned green on clusters that never stood. This
        // test alone would have caught that rot the day the world changed.
        let world = boot_world(DEV.universe_seed, DEV.move_speed, DEV.tick_dt);
        let a = dual_addrs();
        let roster = world_roster(&DEV);
        // The home shard the env builders wire (`VD_REALM_SEED = DEV.realm_seed`) must BE the
        // roster's derived home realm — or the readiness gate would wait on a realm no shard hosts.
        assert_eq!(
            roster.home,
            vd_core::pose::RealmId::System(DEV.realm_seed),
            "DEV.realm_seed drifted from THE world's home realm",
        );
        for shape in [
            ClusterShape::Single,
            ClusterShape::Dual,
            ClusterShape::Chain,
            ClusterShape::Demand,
        ] {
            let realms = roster_realms(shape, &DEV);
            for realm in &realms {
                assert!(
                    world.contains_realm(*realm),
                    "{shape:?} pre-books {realm}, which THE world does not contain — a shard for it \
                     dies at boot and any occupant steered into it strands permanently",
                );
            }
            let shards = realm_shards(shape, &a, &DEV);
            // The realm list IS home + the shard list (ONE fan-out, no drift), and Demand books none.
            let expected: Vec<vd_core::pose::RealmId> = if shape.is_demand() {
                Vec::new()
            } else {
                std::iter::once(roster.home)
                    .chain(shards.iter().map(|s| s.realm))
                    .collect()
            };
            assert_eq!(realms, expected, "{shape:?}: roster == home + realm_shards");
            // Roster NODES pairwise distinct (including the base trio — an aliased node id would
            // silently merge two shards' peer-book entries).
            let mut nodes = vec![ORCH.0, GATEWAY.0, SHARD.0];
            nodes.extend(shards.iter().map(|s| s.node.0));
            let node_set: std::collections::BTreeSet<u64> = nodes.iter().copied().collect();
            assert_eq!(node_set.len(), nodes.len(), "{shape:?}: node ids alias");
            // MINTS pairwise distinct across the home shard + every realm-shard (an aliased mint
            // lets two shards mint the same entity id).
            let mut mints = vec![
                env_value(&shard_env(&a, &DEV, shape, test_work_dir()), "VD_MINT_SEED")
                    .expect("home mint emitted")
                    .to_owned(),
            ];
            for shard in &shards {
                mints.push(
                    env_value(
                        &realm_shard_env(&a, &DEV, shape, *shard, test_work_dir()),
                        "VD_MINT_SEED",
                    )
                    .expect("realm-shard mint emitted")
                    .to_owned(),
                );
            }
            let mint_set: std::collections::BTreeSet<&String> = mints.iter().collect();
            assert_eq!(mint_set.len(), mints.len(), "{shape:?}: mint seeds alias");
        }
    }

    #[test]
    fn chain_home_shard_env_books_all_three_extras_and_never_cohosts() {
        // The Chain home shard books EVERY other realm-shard (the cross-shard mesh) and, crucially,
        // sets NO `VD_HELD_REALMS` — each realm is its own node, so the source==dest co-hosting is gone.
        let a = dual_addrs();
        let env = shard_env(&a, &DEV, ClusterShape::Chain, test_work_dir());
        let peers = env_value(&env, "VD_PEERS").expect("VD_PEERS is always emitted");
        for shard in realm_shards(ClusterShape::Chain, &a, &DEV) {
            assert!(
                peers.contains(&format!("{}={}", shard.node.0, shard.quic)),
                "the home shard books realm-shard node {}",
                shard.node.0,
            );
        }
        assert_eq!(
            env_value(&env, "VD_HELD_REALMS"),
            None,
            "no shape co-hosts — VD_HELD_REALMS must be absent (each realm on its own node)"
        );
        // The home shard is still a System realm via the absent-default (no VD_REALM_KIND emitted).
        assert_eq!(env_value(&env, "VD_REALM_KIND"), None);
        assert_eq!(
            env_value(&env, "VD_REALM_SEED"),
            Some(DEV.realm_seed.to_string()).as_deref()
        );
    }

    #[test]
    fn chain_realm_shard_env_hosts_one_realm_with_its_kind_and_books_the_others() {
        // The inner-planet realm-shard: hosts EXACTLY the roster's inner mover (VD_REALM_KIND=planet,
        // VD_REALM_SEED=its generated seed), no co-hosting, a distinct mint, and books ORCH + GATEWAY +
        // the home shard + every OTHER realm-shard (never itself).
        use vd_core::pose::RealmId;
        let a = dual_addrs();
        let roster = world_roster(&DEV);
        let planet = realm_shards(ClusterShape::Chain, &a, &DEV)
            .into_iter()
            .find(|s| s.realm == roster.inner)
            .expect("the inner-planet realm-shard is in the Chain set");
        let env = realm_shard_env(&a, &DEV, ClusterShape::Chain, planet, test_work_dir());
        assert_eq!(
            env_value(&env, "VD_NODE_ID"),
            Some(planet.node.0.to_string()).as_deref()
        );
        assert_eq!(env_value(&env, "VD_REALM_KIND"), Some("planet"));
        let RealmId::Planet(inner_seed) = roster.inner else {
            panic!("the roster's inner mover is a planet, got {}", roster.inner);
        };
        assert_eq!(
            env_value(&env, "VD_REALM_SEED"),
            Some(inner_seed.to_string()).as_deref()
        );
        // NO co-hosting, NO boundary-file key of any name — the seed neighbourhood boots (SL5).
        assert_eq!(env_value(&env, "VD_HELD_REALMS"), None);
        assert_eq!(
            env.iter().find(|(k, _)| k.contains("BOUNDARIES")),
            None,
            "no boundary-file injection key in a realm-shard env (SL5)"
        );
        // Books ORCH + GATEWAY + the home shard + every OTHER realm-shard, but NOT itself.
        let peers = env_value(&env, "VD_PEERS").expect("VD_PEERS is always emitted");
        assert!(peers.contains(&format!("{}={}", ORCH.0, a.orchestrator)));
        assert!(peers.contains(&format!("{}={}", GATEWAY.0, a.gateway)));
        assert!(peers.contains(&format!("{}={}", SHARD.0, a.shard)));
        assert!(
            !peers.contains(&format!("{}={}", planet.node.0, planet.quic)),
            "a realm-shard does not book ITSELF"
        );
        for other in realm_shards(ClusterShape::Chain, &a, &DEV)
            .into_iter()
            .filter(|s| s.node != planet.node)
        {
            assert!(
                peers.contains(&format!("{}={}", other.node.0, other.quic)),
                "the inner-planet shard books the OTHER realm-shard node {}",
                other.node.0,
            );
        }
        // The galaxy/sibling realm-shards keep their HISTORIC distinct mints (harness galaxy=23 /
        // dest=17 vs home=11); the planet derives from its node id.
        let galaxy = realm_shards(ClusterShape::Chain, &a, &DEV)
            .into_iter()
            .find(|s| s.node == GALAXY)
            .expect("the galaxy realm-shard is in the Chain set");
        assert_eq!(
            env_value(
                &realm_shard_env(&a, &DEV, ClusterShape::Chain, galaxy, test_work_dir()),
                "VD_MINT_SEED"
            ),
            Some(DEV.mint_seed.wrapping_add(12).to_string()).as_deref()
        );
    }
}
