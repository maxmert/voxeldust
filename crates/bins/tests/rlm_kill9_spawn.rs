//! RLM Step 5e-5 PROCESS GATE — the kill-9 crash-safety CAPSTONE of the real-process realm spawner.
//!
//! Drives the REAL orchestrator bin (its `SpawnCore<ProcLaunchBackend>` over a REAL `launch.redb`, forking
//! REAL `vd-shard` processes) through the crash windows the durable write-ahead ledger exists to survive.
//! Because the reconciler is INERT in the bin (`RlmTuning::default()`), a store-test-hooks boot-spawn hook
//! (`VD_RLM_TEST_SPAWN_COORD`) drives exactly ONE real spawn so there is something to crash.
//!
//! FIVE arms (each on a DISJOINT, bounded F2 port band via `VD_RLM_FIRST_PORT`/`VD_RLM_PORT_LIMIT`,
//! `--test-threads=1`):
//!  - **D1 (mid-fsync, pre-fork):** `VD_RLM_TEST_LAUNCH_PAUSE` parks the launch.redb writer just before it
//!    fsyncs the write-ahead record. A start leaves only when the disk has its record (F8-14b), so a SIGKILL here forks NO
//!    child (proven DIRECTLY: the child has no file of its own and its probe port never answers `/whoami`) and
//!    leaves launch.redb EMPTY (the un-fsynced batch is lost). The parked disk holds no tick: the orchestrator serves its
//!    admin page all the time. ★ The orchestrator's own store holds the second copy of the record (the step 1 plan's §3.116
//!    item 8), so boot-2 judges it ("its start never left"), takes it away and re-drives the spawn EXACTLY ONCE under the
//!    next id — no double-spawn, no F2 id-reuse, no orphan.
//!  - **ADOPT (full-anchor survivor):** boot-1 spawns a survivor that boots + serves `/whoami`; the
//!    orchestrator is killed but the child survives; boot-2 rehydrates + ADOPTS it (the lock of its own file, F8-14b),
//!    so the boot-spawn idempotency guard sees it already launched ⇒ NO relaunch (one ledger row).
//!  - ★ **LOST-LEDGER (the step 1 plan's §3.116 item 8):** the same, and `launch.redb` is deleted between the two boots. The
//!    orchestrator's own store holds the copy of the record, so the survivor is adopted all the same.
//!  - ★ **REFUSED (item 8):** boot-2 is the orchestrator of another world. It refuses the store, deletes nothing and leaves the
//!    survivor; with `VD_STORE_ALLOW_GENESIS=1` it ends the survivor before its new world begins.
//!  - **D6 (anti-vacuity CONTROL):** the SAME survivor, but boot-2 rebuilds via `water_only`
//!    (`VD_RLM_TEST_REHYDRATE_DISABLE`) ⇒ no adopt ⇒ the guard re-spawns ⇒ a SECOND shard starts for one
//!    realm — the double-spawn the recovery seed prevents (proving rehydrate/adopt is load-bearing).
//!
//! The window between a start and the record of its number (D-RLM-5) is held elsewhere: `launch_gates` gate 6 stops the
//! orchestrator at each step of a start, and `rlm_proc_spawn_smoke` gate 9 (c) takes the number of a real shard from the
//! shard's own file.
//!
//! Gated on `store-test-hooks`: only that build of `vd-orchestrator` carries the boot-spawn + pause hooks.
#![cfg(feature = "store-test-hooks")]

use std::net::{Ipv4Addr, SocketAddr};
use std::process::Child;
use std::time::{Duration, Instant};

use vd_bins::launched::{SHARD_PROGRAM, Said, held, own_file_path};
use vd_bins::proc_launch::{StopTimes, realm_log_path, stop_every_shard};
use vd_bins::{
    Cluster, ClusterAddrs, ClusterShape, DEV, admin_get_body, common_env, launch_records,
    launch_rows, orchestrator_env, realm_workdir, reap_forked, shard_spawn_anchor_env, spawn_node,
};
use vd_core::NodeId;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
use vd_io_prod::trust::ClusterTrust;
use vd_wire::admin::AdminSnapshot;

const DEADLINE: Duration = Duration::from_secs(30);
/// ★ How long a forked debug-build shard may take to serve its page (F8-14b; the same number and reason as
/// `rlm_proc_spawn_smoke`'s: it folds the star-system layer of 233 220 systems first).
const BOOT_DEADLINE: Duration = Duration::from_secs(180);
/// Let the idle launch.redb writer fsync the record with the number before a kill (the ticks after the word stage it and
/// commit it). Generous vs the ms an idle writer actually needs, well under `DEADLINE`.
const NUMBER_SETTLE: Duration = Duration::from_secs(2);

/// A Planet lineage `[Universe, Galaxy(g), System(s), Planet(p)]`.
fn planet(g: u64, s: u64, p: u64) -> RealmCoord {
    RealmCoord::from_path(RealmPath::from_levels(vec![
        RealmLevel::new(RealmKindTag::Universe, 0),
        RealmLevel::new(RealmKindTag::Galaxy, g),
        RealmLevel::new(RealmKindTag::System, s),
        RealmLevel::new(RealmKindTag::Planet, p),
    ]))
    .expect("planet path has a leaf")
}

/// ★ THE SPAWNED COORD — THE world's OWN inner planet, derived through `world_roster` and never a
/// stated seed (re-derived 2026-08-21, the gate-pass arc).
///
/// It used to be the literal `planet(2, 7, 7)`, justified as *"Planet(2,7,7) EXISTS in the default
/// (Walk-scale) seed forest"*. That default is gone: there is ONE world and it is generated, its
/// planet ids are `child_seed(system, PLANET_SALT, n)` avalanches, and `Planet(7)` is `PLANET_A` —
/// a realm of the retired hand-placed fixture, which `vd_core::worldgen` asserts THE world does not
/// contain. A shard forked onto a realm the world has no forest for boots into an EMPTY
/// neighbourhood and its nest fence refuses it ("0 ambient roots"), so the adopt and D6 arms could
/// only ever have timed out on "the forked shard never served /whoami". That is D-WORLD-8, and
/// `rlm_proc_spawn_smoke` was fixed for it; this file was not. Same derivation as that file's.
fn the_worlds_inner_planet() -> RealmCoord {
    let roster = vd_bins::world_roster(&DEV);
    // ★ CORRECTED (F8-14b): this still named the `System(1)` stand-in that slice S9 took away, so all three arms stopped here.
    let vd_core::pose::RealmId::Galaxy(galaxy_seed) = roster.galaxy else {
        panic!("the galaxy realm is a Galaxy, got {}", roster.galaxy);
    };
    let vd_core::pose::RealmId::System(home_seed) = roster.home else {
        panic!("the home realm is a System, got {}", roster.home);
    };
    let vd_core::pose::RealmId::Planet(inner_seed) = roster.inner else {
        panic!("the inner mover is a Planet, got {}", roster.inner);
    };
    planet(galaxy_seed, home_seed, inner_seed)
}

/// SIGKILL + REAP on drop — panic-safety so a failed assertion before the explicit kill never leaks the
/// orchestrator child (std `Child` does NOT kill on drop). `take` disarms it for the explicit kill+reap.
struct KillOnDrop(Option<Child>);
impl Drop for KillOnDrop {
    fn drop(&mut self) {
        if let Some(mut c) = self.0.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

fn admin(addr: SocketAddr) -> Option<AdminSnapshot> {
    let body = admin_get_body(addr, "/admin/snapshot", Some(Duration::from_secs(2)))?;
    serde_json::from_str(&body).ok()
}

/// A full `ClusterAddrs` with fresh reserved ports for one orchestrator boot (no gateway/shard peers are
/// spawned — the orchestrator boots standalone, exactly as `orchestrator_crash.rs` does).
fn addrs() -> ClusterAddrs {
    ClusterAddrs::reserve()
}

fn wait_for_marker(marker: &std::path::Path) {
    let start = Instant::now();
    while !marker.exists() {
        assert!(
            start.elapsed() < DEADLINE,
            "the launch.redb writer never parked on the write-ahead record (marker absent) — pause not wired?"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_for_admin(addr: SocketAddr) {
    let start = Instant::now();
    while admin(addr).is_none() {
        assert!(
            start.elapsed() < DEADLINE,
            "the orchestrator never served admin (boot-spawn wedged / rehydrate panic?)"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// Wait until the shard `node` has written its number into its own file: its process runs.
fn wait_for_number(f: &Fixture, node: u64) {
    let file = own_file_path(&realm_workdir(&f.launch_path), NodeId(node));
    let number = || Said::read(&std::fs::File::open(&file).ok()?).ok()?.pid;
    let start = Instant::now();
    while number().is_none() {
        assert!(
            start.elapsed() < DEADLINE,
            "the boot spawn never started the shard of node {node}"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

fn wait_for_whoami(probe: SocketAddr) {
    let start = Instant::now();
    while admin_get_body(probe, "/whoami", Some(Duration::from_millis(300))).is_none() {
        assert!(
            start.elapsed() < BOOT_DEADLINE,
            "the forked shard never served /whoami (did not boot?)"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Wait until the orchestrator at `addr` has run ten ticks more. A wrong start leaves in the first ones.
fn wait_ten_ticks(addr: SocketAddr) {
    let tick = || admin(addr).map(|snapshot| snapshot.universe_tick);
    let start = Instant::now();
    let mut first = None;
    while tick().is_none_or(|now| now < *first.get_or_insert(now) + 10) {
        assert!(
            start.elapsed() < DEADLINE,
            "the orchestrator ran no ten ticks"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The open own file of the shard `node`: its lock says for ever whether the shard runs, also where the name goes.
fn own_file(f: &Fixture, node: u64) -> std::fs::File {
    let path = own_file_path(&realm_workdir(&f.launch_path), NodeId(node));
    std::fs::File::open(path).expect("the shard's own file")
}

/// One test's private trust dir + store paths (the store survives across boots — it IS the crash subject).
struct Fixture {
    trust_dir: std::path::PathBuf,
    common: Vec<(&'static str, String)>,
    store_str: String,
    launch_path: std::path::PathBuf,
}
impl Drop for Fixture {
    fn drop(&mut self) {
        // ★ Each shard of this arm ends with it, also where the arm fails: a shard that ran on held the ports of the arm's next
        // run, and the shard of that run could not start.
        let workdir = realm_workdir(&self.launch_path);
        let times = StopTimes::default();
        let _ = stop_every_shard(&workdir, Ipv4Addr::LOCALHOST, SHARD_PROGRAM, &[], times);
        // This test's own folder (the trust, the stores, the shards' logs), and the folder beside it with their realm stores.
        let base = self.trust_dir.parent().expect("the test's own folder");
        let _ = std::fs::remove_dir_all(vd_bins::realm_store_dir(base));
        let _ = std::fs::remove_dir_all(base);
    }
}

fn fixture(tag: &str) -> Fixture {
    let trust = ClusterTrust::generate("vd-rlm-kill9").expect("trust");
    let base = std::env::temp_dir().join(format!("vd-rlm-kill9-{tag}-{}", std::process::id()));
    let trust_dir = base.join("trust");
    std::fs::create_dir_all(&trust_dir).expect("trust dir");
    trust.write_der_dir(&trust_dir).expect("write trust");
    let store = base.join("orchestrator.redb");
    let launch_path = store.with_file_name(vd_bins::LAUNCH_STORE_NAME);
    let _ = std::fs::remove_file(&store);
    let _ = std::fs::remove_file(&launch_path);
    let _ = std::fs::remove_file(launch_path.with_extension("paused"));
    let common = common_env(&trust_dir.display().to_string(), &DEV);
    Fixture {
        store_str: store.display().to_string(),
        trust_dir,
        common,
        launch_path,
    }
}

/// Build a boot env for the orchestrator: base + shard anchors + the RLM test hooks the caller supplies.
fn orch_env(
    f: &Fixture,
    a: &ClusterAddrs,
    hooks: &[(&'static str, String)],
) -> Vec<(&'static str, String)> {
    let mut env = orchestrator_env(a, &DEV, &f.store_str, ClusterShape::Single);
    env.extend(shard_spawn_anchor_env(&DEV));
    env.extend(hooks.iter().cloned());
    env
}

#[test]
fn d1_sigkill_mid_fsync_forks_no_child_and_rehydrates_clean() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();
    let f = fixture("d1");
    let hex = the_worlds_inner_planet().path().to_env_string();
    let child_probe: SocketAddr = (Ipv4Addr::LOCALHOST, 42_001).into(); // FIRST_PORT 42000 ⇒ probe 42001

    // ---- boot-1: spawn-coord + PAUSE + first-port. The record's write parks, so the start does not leave. ----
    let a1 = addrs();
    let env1 = orch_env(
        &f,
        &a1,
        &[
            ("VD_RLM_TEST_SPAWN_COORD", hex.clone()),
            ("VD_RLM_FIRST_PORT", "42000".to_string()),
            ("VD_RLM_PORT_LIMIT", "43000".to_string()),
            ("VD_RLM_TEST_LAUNCH_PAUSE", "1".to_string()),
        ],
    );
    let mut orch1 = KillOnDrop(Some(
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env1).expect("spawn orch1"),
    ));

    // The writer parked on the write-ahead record (the honest pre-fsync signal). ★ F8-14b: the parked disk holds no tick,
    // so the orchestrator serves its admin page (before: its main thread stood in the wait for the disk).
    let marker = f.launch_path.with_extension("paused");
    wait_for_marker(&marker);
    wait_ten_ticks(a1.admin); // its own store has written the commit of the start's tick

    // DIRECT no-fork witness: a start makes the child's own file first, and the child probe port never binds. A pgid scan
    // would be vacuous — a forked shard leads its OWN group.
    let own_file = own_file_path(&realm_workdir(&f.launch_path), NodeId(1_000));
    let page = admin_get_body(child_probe, "/whoami", Some(Duration::from_millis(300)));
    assert_eq!(
        (own_file.exists(), page),
        (false, None),
        "a vd-shard forked in the pre-fork mid-fsync window (its own file; its page)"
    );

    // SIGKILL + reap the parked orchestrator (releases the launch.redb lock + ports).
    let mut victim = orch1.0.take().expect("orch1 present");
    victim.kill().expect("SIGKILL orch1");
    victim.wait().expect("reap orch1");
    drop(orch1); // disarmed

    // The un-fsynced batch was LOST — launch.redb has NO row, so no start left. This is the D1 durability guarantee (no
    // process without its record on the disk). ★ The orchestrator's own store holds the record, with no number.
    assert_eq!(
        (launch_rows(&f.launch_path), second_copy(&f)),
        (
            vec![],
            vec![(NodeId(1_000), the_worlds_inner_planet(), None)]
        ),
        "the launch ledger's rows (one there: the writer did not park before its fsync); the orchestrator's own copy"
    );
    let _ = std::fs::remove_file(&marker);

    // ---- boot-2: SAME store, NO pause ⇒ the record of the start that never left goes, and the boot-spawn re-drives
    // spawn_realm EXACTLY ONCE under the next id (a number never comes twice, F2). ----
    let a2 = addrs();
    let env2 = orch_env(
        &f,
        &a2,
        &[
            ("VD_RLM_TEST_SPAWN_COORD", hex.clone()),
            ("VD_RLM_FIRST_PORT", "42000".to_string()),
            ("VD_RLM_PORT_LIMIT", "43000".to_string()),
        ],
    );
    let mut cluster = Cluster::new();
    cluster.push(
        "vd-orchestrator-boot2",
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env2).expect("spawn orch2"),
    );
    wait_for_admin(a2.admin);
    wait_for_number(&f, 1_001); // the re-drive forked its shard
    std::thread::sleep(NUMBER_SETTLE); // let the idle writer fsync the record with the number
    drop(cluster); // reap boot-2 orchestrator (the forked shard survives — reaped below)

    // EXACTLY ONE row, for the requested coord, and no process of the id 1000 ever ran (a start makes the shard's log).
    // NO double-spawn.
    let recorded: Vec<_> = launch_records(&f.launch_path)
        .into_iter()
        .map(|record| (record.node, record.coord, record.pid.is_some()))
        .collect();
    reap_forked(&launch_rows(&f.launch_path));
    let never_ran = realm_log_path(&realm_workdir(&f.launch_path), NodeId(1_000));
    assert_eq!(
        (recorded, never_ran.exists()),
        (
            vec![(NodeId(1_001), the_worlds_inner_planet(), true)],
            false
        ),
        "boot-2 re-drove the spawn exactly once: (the next id, the requested coord, the record names its number); whether a \
         process of the id 1000 ran"
    );
}

/// The launch records in the orchestrator's own store: the second copy of them (the step 1 plan's §3.116 item 8).
fn second_copy(f: &Fixture) -> Vec<(NodeId, RealmCoord, Option<u32>)> {
    let store = std::path::Path::new(&f.store_str);
    let rows = vd_bins::launch_rows_of_any_world(store).expect("the orchestrator's own store");
    rows.iter()
        .map(|(_, row)| {
            let record: vd_node::rlm_spawn::LaunchIntent =
                postcard::from_bytes(row).expect("a launch record");
            (record.node, record.coord, record.pid)
        })
        .collect()
}

/// Boot-1 of the arms with a survivor: a NORMAL boot whose boot-spawn starts the inner planet's shard on the port band from
/// `first_port`. The shard serves its page and its record names its number; then the ORCHESTRATOR ALONE is killed (the
/// shard leads its own process group, so it lives on). Returns the hooks of the boot, for the boots after it, and the
/// address of the shard's page.
fn a_survivor(f: &Fixture, first_port: u16) -> (Vec<(&'static str, String)>, SocketAddr) {
    let hex = the_worlds_inner_planet().path().to_env_string();
    let hooks = vec![
        ("VD_RLM_TEST_SPAWN_COORD", hex),
        ("VD_RLM_FIRST_PORT", first_port.to_string()),
        ("VD_RLM_PORT_LIMIT", (first_port + 1_000).to_string()),
    ];
    let env = orch_env(f, &addrs(), &hooks);
    let mut orch = KillOnDrop(Some(
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env).expect("spawn orch1"),
    ));
    let page: SocketAddr = (Ipv4Addr::LOCALHOST, first_port + 1).into(); // the second port of the first pair
    wait_for_whoami(page);
    std::thread::sleep(NUMBER_SETTLE);
    let mut victim = orch.0.take().expect("orch1 present");
    victim.kill().expect("SIGKILL orch1");
    victim.wait().expect("reap orch1");
    (hooks, page)
}

/// Boot-2 of the arms that adopt: the same stores and the same boot-spawn, for ten ticks. Required: the ledger's one row
/// names the survivor (no shard was started beside it, also none that ended at once), and the survivor serves its page.
fn boot_2_adopts_the_survivor(f: &Fixture, hooks: &[(&'static str, String)], page: SocketAddr) {
    let own = own_file(f, 1_000);
    let number = Said::read(&own).expect("its own file").pid;
    let a2 = addrs();
    let env = orch_env(f, &a2, hooks);
    let mut cluster = Cluster::new();
    cluster.push(
        "vd-orchestrator-boot2",
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env).expect("spawn orch2"),
    );
    wait_ten_ticks(a2.admin);
    drop(cluster); // reap boot-2 orchestrator

    let rows = launch_rows(&f.launch_path);
    let alive = held(&own);
    let answers = admin_get_body(page, "/whoami", Some(Duration::from_millis(300))).is_some();
    let second = realm_log_path(&realm_workdir(&f.launch_path), NodeId(1_001));
    reap_forked(&[(NodeId(1_000), the_worlds_inner_planet(), number)]);
    assert_eq!(
        (rows, alive, answers, second.exists()),
        (
            vec![(NodeId(1_000), the_worlds_inner_planet(), number)],
            true,
            true,
            false
        ),
        "the ledger's rows; whether the survivor runs; whether its page answers; whether a second shard was started"
    );
}

#[test]
fn adopt_a_survivor_is_recovered_without_relaunch() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();
    let f = fixture("adopt");
    let (hooks, page) = a_survivor(&f, 43_000);
    boot_2_adopts_the_survivor(&f, &hooks, page);
}

/// ★ LOST-LEDGER (the step 1 plan's §3.116 item 8). Predicted on the text before the cure: FAILS (the ids start again at
/// 1000, the ledger names nobody, and nobody can stop the survivor).
///
/// **Example.** A cleaner of old files deletes `launch.redb` while the home planet's computer runs. The orchestrator starts
/// again, and the planet goes on with its players.
#[test]
fn a_lost_launch_ledger_gives_up_no_running_shard() {
    let _tier = vd_bins::cluster_tier();
    let f = fixture("lost");
    let (hooks, page) = a_survivor(&f, 46_000);
    std::fs::remove_file(&f.launch_path).expect("the launch ledger goes");
    boot_2_adopts_the_survivor(&f, &hooks, page);
}

/// ★ REFUSED (item 8). Required: (a) an orchestrator of another world refuses the store, deletes nothing, and the shard runs
/// on; (b) where the operator allows a new world, the shard has ended before the first tick of it. Predicted on the text
/// before the cure: (a) holds; (b) FAILS (the wiped ledger forgets the shard, and it runs on).
///
/// **Example.** The operator starts yesterday's build by mistake. The players of the home planet wait, and today's build
/// finds their planet's computer again. When the operator asks for a new world, the old planet's computer ends first.
#[test]
fn a_refused_store_leaves_the_shards_and_a_new_world_ends_them_first() {
    let _tier = vd_bins::cluster_tier();
    let f = fixture("refused");
    let (mut hooks, page) = a_survivor(&f, 47_000);
    let own = own_file(&f, 1_000);
    let number = Said::read(&own).expect("its own file").pid;
    let _reap = OnDrop(move || reap_forked(&[(NodeId(1_000), the_worlds_inner_planet(), number)]));
    let stores = || [&f.launch_path, &std::path::PathBuf::from(&f.store_str)].map(|p| p.exists());

    // (a) No boot-spawn from here on: the old world's planet is no realm of the other world.
    hooks.retain(|(key, _)| *key != "VD_RLM_TEST_SPAWN_COORD");
    hooks.push(("VD_UNIVERSE_SEED", (DEV.universe_seed + 1).to_string()));
    let env = orch_env(&f, &addrs(), &hooks);
    let mut refuses =
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env).expect("spawn orch2");
    let start = Instant::now();
    let status = loop {
        if let Some(status) = refuses.try_wait().expect("the orchestrator's end") {
            break status;
        }
        assert!(
            start.elapsed() < DEADLINE,
            "the other world's orchestrator did not refuse"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    let answers = admin_get_body(page, "/whoami", Some(Duration::from_millis(300))).is_some();
    assert_eq!(
        (status.success(), stores(), held(&own), answers),
        (false, [true, true], true, true),
        "(a) whether it served; the two stores; whether the shard runs; whether its page answers"
    );

    // (b)
    hooks.push(("VD_STORE_ALLOW_GENESIS", "1".to_string()));
    let a3 = addrs();
    let env = orch_env(&f, &a3, &hooks);
    let mut cluster = Cluster::new();
    cluster.push(
        "vd-orchestrator-boot3",
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env).expect("spawn orch3"),
    );
    wait_for_admin(a3.admin);
    let runs_in_the_new_world = held(&own);
    drop(cluster);
    assert!(
        !runs_in_the_new_world,
        "(b) the old world's shard has ended when the new world serves its first page"
    );
}

/// Run `F` at the end of a test, also after a failed assertion.
struct OnDrop<F: Fn()>(F);
impl<F: Fn()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

#[test]
fn d6_control_an_unseeded_rebuild_double_spawns_a_survivor() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();
    let f = fixture("d6");
    let hex = the_worlds_inner_planet().path().to_env_string();
    let child_probe: SocketAddr = (Ipv4Addr::LOCALHOST, 44_001).into(); // FIRST_PORT 44000 ⇒ probe 44001

    // ---- boot-1: NORMAL — a survivor boots (same as the ADOPT arm). ----
    let a1 = addrs();
    let env1 = orch_env(
        &f,
        &a1,
        &[
            ("VD_RLM_TEST_SPAWN_COORD", hex.clone()),
            ("VD_RLM_FIRST_PORT", "44000".to_string()),
            ("VD_RLM_PORT_LIMIT", "45000".to_string()),
        ],
    );
    let mut orch1 = KillOnDrop(Some(
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env1).expect("spawn orch1"),
    ));
    wait_for_whoami(child_probe);
    std::thread::sleep(NUMBER_SETTLE);
    let mut victim = orch1.0.take().expect("orch1 present");
    victim.kill().expect("SIGKILL orch1");
    victim.wait().expect("reap orch1");
    drop(orch1);

    // ---- boot-2: REHYDRATE-DISABLED (water_only) ⇒ no adopt ⇒ empty seed ⇒ the guard re-spawns. ----
    let a2 = addrs();
    let env2 = orch_env(
        &f,
        &a2,
        &[
            ("VD_RLM_TEST_SPAWN_COORD", hex.clone()),
            ("VD_RLM_FIRST_PORT", "44000".to_string()),
            ("VD_RLM_PORT_LIMIT", "45000".to_string()),
            ("VD_RLM_TEST_REHYDRATE_DISABLE", "1".to_string()),
        ],
    );
    let mut cluster = Cluster::new();
    cluster.push(
        "vd-orchestrator-boot2",
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env2).expect("spawn orch2"),
    );
    wait_for_admin(a2.admin);
    // ★ CORRECTED (F8-14b), before its run: a SECOND shard starts for the one realm, under a new id. The log that its start
    // makes is the witness. Its record is none: the survivor holds the realm's store, so the second shard ends at that lock,
    // and the word of its end takes its record away (before F8-14b nobody heard that end, and two records stayed).
    let second_log = realm_log_path(&realm_workdir(&f.launch_path), NodeId(1_001));
    let start = Instant::now();
    while !second_log.exists() {
        assert!(
            start.elapsed() < DEADLINE,
            "an unseeded rebuild started no second shard"
        );
        std::thread::sleep(Duration::from_millis(50));
    }
    std::thread::sleep(NUMBER_SETTLE);
    drop(cluster);

    // The falsifiable twin of the ADOPT arm: rehydrate/adopt is load-bearing. The survivor still runs, and the ledger names
    // it with its genesis id.
    let rows = launch_rows(&f.launch_path);
    let survivor: Vec<_> = rows
        .iter()
        .filter(|row| row.0 == NodeId(1_000))
        .map(|row| row.1.clone())
        .collect();
    let page = admin_get_body(child_probe, "/whoami", Some(Duration::from_millis(300)));
    reap_forked(&rows);
    assert_eq!(
        (survivor, page.is_some()),
        (vec![the_worlds_inner_planet()], true),
        "the survivor's record and its page, beside the second start: {rows:?}"
    );
}

#[test]
fn demand_with_static_forest_fails_loud() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();
    // RLM 5f-1 SAFETY: an ARMED demand reconciler must NEVER boot atop externally pre-spawned static heads
    // (it would reap them — they carry no demand cell). `orchestrator_env` marks the static-boot mode
    // (VD_STATIC_FOREST), so adding VD_DEMAND is the exact misconfig the XOR gate rejects: the orchestrator
    // must EXIT non-zero and NEVER serve admin (the reconciler is never armed on a bad config).
    let f = fixture("demandxor");
    let a = addrs();
    let env = orch_env(&f, &a, &[("VD_DEMAND", "1".to_string())]);
    let mut child =
        spawn_node(env!("CARGO_BIN_EXE_vd-orchestrator"), &f.common, &env).expect("spawn orch");
    let start = Instant::now();
    let status = loop {
        if let Some(s) = child.try_wait().expect("try_wait orch") {
            break s;
        }
        assert!(
            admin(a.admin).is_none(),
            "the orchestrator served admin despite the VD_DEMAND + VD_STATIC_FOREST misconfig"
        );
        assert!(
            start.elapsed() < DEADLINE,
            "the misconfigured orchestrator never exited (the XOR gate did not fire?)"
        );
        std::thread::sleep(Duration::from_millis(50));
    };
    assert!(
        !status.success(),
        "boot MUST fail loud on VD_DEMAND + VD_STATIC_FOREST, got {status:?}"
    );
}
