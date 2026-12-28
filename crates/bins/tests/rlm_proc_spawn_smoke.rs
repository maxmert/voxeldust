//! RLM Step 5c-2b PROCESS GATES — the real-process proof of `ProcLaunchBackend` (the "hands" behind the
//! 100%-covered `SpawnCore` kernel). vd-bins is Tier-B (§1.1), so `ProcLaunchBackend`'s starts, words and
//! stops are proven HERE, forking a REAL `vd-shard`, not by the coverage gate.
//!
//! They drive the backend DIRECTLY (playing the kernel's role: `mint_cookie` → build `LaunchSpec` → `start` →
//! `take_words`), which is the right shape for a Tier-B backend unit — the kernel→backend integration is Tier-A-proven
//! in `vd_node::rlm_spawn` and `vd_node::rlm_runtime::launch_gates`. Against real forked shards: 1. A spawned PLANET
//! boots (its coord/profile resolve without a crash) and echoes the EXACT minted incarnation cookie on `/whoami`; a
//! spawned GALAXY-lineage shard boots too (`profile_for(Galaxy)` did NOT refuse — the un-collapsed `VD_OWN_COORD`
//! carries `signal_relay`); a stop ENDS and REAPS the planet; a second backend adopts the galaxy's shard and stops
//! it. 2. ★ G-SURVIVOR-LOCK (F8-14b, ruling PH83; the step 1 plan's §3.116 item 4 gate 9): a shard of an earlier
//! orchestrator is judged by the lock of its own file. 3. ★ G-LAUNCH-OFF-TICK (gate 10): no call of the tick waits for
//! a process, and the two times of a stop. 4. ★ G-PAGE-BOUND and G-STOP-EVERY (§3.116 item 8): shards that hang hold no
//! order back, and the cluster tool ends each shard of a cluster or keeps the folder that names it. 5. ★ G-PORTS-PROC
//! (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): the ports of a shard that ended serve the
//!      next one, and nothing that was meant for the old one reaches it.
//!
//! NOTE (scope, per the 5c vet): the "self-granted realm head appears in the orchestrator `/admin/snapshot`"
//! integration (a shard dialing a live orchestrator + the directory) is proven where a full demand cluster
//! runs — `node_per_realm_walk` (the spawn-path self-grant) and slice 5f (the orchestrator driving
//! `ProcLaunchBackend`). These gates prove the ProcLaunchBackend MECHANISM: fork → boot-with-coord → identity
//! → stop → reap, and the judgement after a restart.
//!
//! Run: `cargo test -p vd-bins --test rlm_proc_spawn_smoke -- --nocapture`

use std::fs::{File, Permissions, TryLockError};
use std::net::{Ipv4Addr, SocketAddr, TcpListener, UdpSocket};
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::{Duration, Instant};

use vd_bins::launched::{SHARD_PROGRAM, Said, held, own_file_path};
use vd_bins::proc_launch::{
    LOGS_KEPT, ProcLaunchBackend, ProcSpawnTuning, StopTimes, realm_log_path,
};
use vd_bins::{DEV, common_env, pid_alive, reserve_tcp_addr, reserve_udp_addr};
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
use vd_core::store_stamp::{StoreRole, StoreStamp};
use vd_core::{EpochId, NodeId, UniverseTick};
use vd_io_prod::mesh::{MeshConfig, MeshControl, MeshStatsSnapshot, MeshTransport, spawn_mesh};
use vd_io_prod::outbox::{NodeOutbox, messages_left};
use vd_io_prod::store::{RedbStore, StoreTuning};
use vd_io_prod::trust::ClusterTrust;
use vd_node::rlm_spawn::{
    Found, LaunchBackend, LaunchIntent, LaunchSpec, LaunchStore, LaunchWord, SpawnCore,
    SpawnTuning, Survivor,
};
use vd_node::saga_runtime::rlm_launch_store_key;
use vd_sim::io::mem::MemStore;
use vd_sim::io::{MsgClass, RealmSpawner as _, Store as _, Transport as _};
use vd_wire::intershard::{InterShardFlow, PeerLocate};

/// ★ RAISED FROM 30 s (2026-08-30). What these tests prove is that a spawned shard BOOTS, is
/// identified and is reaped — never how fast. Thirty seconds was written when a galaxy held three
/// star systems; it now holds 233 220, and a debug-build shard folds the star-system layer before
/// it can answer anything. The same reason raised the dev cluster's and the boot guard's.
const BOOT_DEADLINE: Duration = Duration::from_secs(180);
/// How long a word may take that waits for no process: the looks are 0.1 s and 1 s apart, and this machine can be loaded.
const WORD_DEADLINE: Duration = Duration::from_secs(10);

/// THE world's own inner planet and its galaxy, derived through `world_roster` — never a
/// stated seed: a realm THE world does not contain has an empty containment forest and the shard
/// refuses to boot (0 ambient roots), which is exactly the death the retired walk-forest coords
/// hid (D-WORLD-8).
fn planet_and_galaxy() -> (RealmCoord, RealmCoord) {
    use vd_core::pose::RealmId;
    let roster = vd_bins::world_roster(&DEV);
    // ★ S9: the galaxy is a GALAXY, not the `System(1)` stand-in it used to borrow. The seed it
    // carries is unchanged, so the shard boots the identical realm — only its name is honest now.
    let (RealmId::Galaxy(g), RealmId::System(s), RealmId::Planet(p)) =
        (roster.galaxy, roster.home, roster.inner)
    else {
        panic!(
            "the roster names a galaxy, a system and a planet: {} {} {}",
            roster.galaxy, roster.home, roster.inner
        );
    };
    let coord = |levels: &[(RealmKindTag, u64)]| {
        let levels = levels
            .iter()
            .map(|(kind, seed)| RealmLevel::new(*kind, *seed));
        RealmCoord::from_path(RealmPath::from_levels(levels.collect())).expect("a leaf")
    };
    use RealmKindTag::{Galaxy, Planet, System, Universe};
    (
        coord(&[(Universe, 0), (Galaxy, g), (System, s), (Planet, p)]),
        // `profile_for(Galaxy)` must not refuse (`VD_OWN_COORD` carries `signal_relay`).
        coord(&[(Universe, 0), (Galaxy, g)]),
    )
}

/// The first `count` star systems of THE world: as many different realms. Shards that run side by side need a realm each,
/// because one realm's store opens for one shard alone.
fn star_systems(count: usize) -> Vec<RealmCoord> {
    use RealmKindTag::{Galaxy, System, Universe};
    use vd_core::pose::RealmId;
    let config = vd_bins::process_world_config(DEV.move_speed, DEV.tick_dt);
    let layer = vd_physics::worldgen::system_layer_view(DEV.universe_seed, &config);
    let RealmId::Galaxy(galaxy) = vd_bins::world_roster(&DEV).galaxy else {
        panic!("the roster names a galaxy");
    };
    let systems = layer.regions().iter().filter_map(|region| {
        let RealmId::System(seed) = region.realm else {
            return None;
        };
        let levels = [(Universe, 0), (Galaxy, galaxy), (System, seed)];
        let levels = levels.map(|(kind, seed)| RealmLevel::new(kind, seed));
        Some(RealmCoord::from_path(RealmPath::from_levels(levels.to_vec())).expect("a leaf"))
    });
    let systems: Vec<RealmCoord> = systems.take(count).collect();
    assert_eq!(systems.len(), count, "the world holds enough star systems");
    systems
}

/// A throwaway mesh + trust bundle: the trust is WRITTEN to a dir (the forked shards read it via
/// `VD_TRUST_DIR`); the `MeshControl` is this test-process's own (the `book_peer` target — harmless here,
/// the shards dial out on their own). Everything the shards + backends of one test need. At its end each shard that a test
/// started and that still runs is ended, also after a failed assertion.
///
/// Whether it still runs is told by the lock of its own file, and never by its number alone: the system can give the number
/// of an ended shard to another program of this machine.
struct Harness {
    rt: tokio::runtime::Runtime,
    control: Arc<MeshControl>,
    trust_dir: PathBuf,
    /// This test's own folder.
    base: PathBuf,
    workdir: PathBuf,
    /// Each started shard's number, with its own file held open.
    started: Vec<(u32, File)>,
}

impl Harness {
    fn new(tag: &str) -> Harness {
        Harness::with_shards_in(tag, Path::new("work"))
    }

    /// The same, with the launched shards' folder at `shards` under this test's own folder.
    fn with_shards_in(tag: &str, shards: &Path) -> Harness {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .enable_all()
            .build()
            .expect("rt");
        let trust = ClusterTrust::generate("rlm-proc-spawn-smoke").expect("trust");
        let base = std::env::temp_dir().join(format!("rlm-proc-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&base);
        let trust_dir = base.join("trust");
        let workdir = base.join(shards);
        std::fs::create_dir_all(&trust_dir).expect("trust dir");
        std::fs::create_dir_all(&workdir).expect("work dir");
        trust.write_der_dir(&trust_dir).expect("write trust");
        let (_tx, ctl) = spawn_mesh(
            rt.handle(),
            &trust,
            &MeshConfig::new(
                NodeId(1),
                reserve_udp_addr(),
                std::collections::BTreeMap::new(),
                64,
                0,
                vd_bins::world_generation(),
            ),
            None,
        )
        .expect("mesh");
        Harness {
            rt,
            control: Arc::new(ctl),
            trust_dir,
            base,
            workdir,
            started: Vec::new(),
        }
    }

    /// A launcher: a life of the orchestrator. `linger_ms`: how long a shard that was asked to stop stays before it ends (the
    /// shipped drain knob, here in the place of a large store that closes).
    fn launcher(&self, linger_ms: u64) -> ProcLaunchBackend {
        let mut anchors = anchors(&self.trust_dir);
        anchors.push(("VD_SHUTDOWN_LINGER_MS", linger_ms.to_string()));
        let tuning = ProcSpawnTuning {
            exe: SHARD_PROGRAM,
            workdir: self.workdir.clone(),
            host: Ipv4Addr::LOCALHOST,
            stop: StopTimes::default(),
            logs_kept: LOGS_KEPT,
            anchors,
        };
        ProcLaunchBackend::new(Arc::clone(&self.control), tuning).expect("the launcher's thread")
    }

    /// Order the start of `coord`'s shard as the node `node`, and give its record as the kernel writes it before the start.
    fn order(&self, launcher: &ProcLaunchBackend, node: u64, coord: &RealmCoord) -> LaunchIntent {
        let node = NodeId(node);
        let (addr, probe) = (reserve_udp_addr(), reserve_tcp_addr());
        let cookie = launcher.mint_cookie(node);
        launcher.start(LaunchSpec {
            node,
            coord: coord.clone(),
            addr,
            probe,
            cookie,
            // The RLM 5d VD_PEERS book the kernel would compute (ancestor closure ∪ anchors). Here a fixture
            // naming an unreachable orchestrator — the child parses it into its peer book + boots (a real ancestor
            // closure is exercised by the Tier-A `closure_peers_*` tests).
            peers: vec![(NodeId(1), SocketAddr::from((Ipv4Addr::LOCALHOST, 1)))],
        });
        LaunchIntent {
            node,
            coord: coord.clone(),
            port: addr.port(),
            probe_port: probe.port(),
            at_tick: UniverseTick(0),
            cookie,
            pid: None,
        }
    }

    /// Start `coord`'s shard and wait for the word that it runs: its record with its number.
    fn run(&mut self, launcher: &ProcLaunchBackend, node: u64, coord: &RealmCoord) -> LaunchIntent {
        let record = self.order(launcher, node, coord);
        let words = words_until(launcher, WORD_DEADLINE, 1);
        let [LaunchWord::Runs { node: said, pid }] = words.as_slice() else {
            panic!("the shard did not start: {words:?}");
        };
        assert_eq!(*said, record.node);
        self.runs(record, *pid)
    }

    /// The shard of `record` runs under `pid`: its record with its number.
    fn runs(&mut self, record: LaunchIntent, pid: u32) -> LaunchIntent {
        let file = File::open(own_file_path(&self.workdir, record.node)).expect("its own file");
        self.started.push((pid, file));
        LaunchIntent {
            pid: Some(pid),
            ..record
        }
    }

    /// Whether the shard with the number `pid`, which this test started, holds its own file: the file is open since its
    /// start, so a deleted name changes nothing.
    fn holds_its_file(&self, pid: Option<u32>) -> bool {
        let own = self.started.iter().find(|(number, _)| Some(*number) == pid);
        held(&own.expect("a started shard").1)
    }
}

impl Drop for Harness {
    fn drop(&mut self) {
        for (pid, file) in &self.started {
            if let Err(TryLockError::WouldBlock) = file.try_lock() {
                vd_bins::signal_group(*pid, vd_bins::Signal::Kill);
            }
            read_the_end_of(*pid);
        }
        // This test's own folder, and the folder beside it that holds its shards' realm stores.
        let _ = std::fs::remove_dir_all(vd_bins::realm_store_dir(&self.base));
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

/// The fixed anchors every forked shard inherits — the shard boot-env contract MINUS the per-realm vars
/// that the backend's `child_env` supplies (`VD_NODE_ID`/`VD_BIND`/`VD_PROBE_ADDR`/`VD_OWN_COORD`/
/// `VD_INCARNATION_COOKIE`/`VD_REALM_KIND`/`VD_REALM_SEED`). `common_env` gives the trust + transport knobs;
/// the rest are the shard's must-parse operational params (from `DEV`). `VD_ORCH`/`VD_PEERS` name an
/// unreachable orchestrator — the shard boots + binds its probe (so `/whoami` answers) without ever
/// syncing; the mechanism proof needs no live clock.
fn anchors(trust_dir: &std::path::Path) -> Vec<(&'static str, String)> {
    let mut env = common_env(trust_dir.to_str().expect("utf8 trust dir"), &DEV);
    env.extend([
        ("VD_SNAPSHOT_BUDGET", DEV.snapshot_budget.to_string()),
        ("VD_TICK_DT", DEV.tick_dt.to_string()),
        ("VD_SPEED", DEV.move_speed.to_string()),
        ("VD_ORCH", "1".to_string()),
        ("VD_MINT_SEED", DEV.mint_seed.to_string()),
        ("VD_INPUT_LOG_CAP", DEV.input_log_cap.to_string()),
        // The dev store escape: this fixture's work dir is under `$TMPDIR`, and the launcher turns the
        // orchestrator's store escape into each child's outbox escape (slice 4).
        ("VD_STORE_EPHEMERAL_OK", "1".to_string()),
        // NOTE: VD_PEERS is NO LONGER an anchor — RLM 5d makes the backend emit it from
        // the kernel-computed LaunchSpec.peers (the ancestor closure). The specs above fill it.
    ]);
    env
}

/// What a launcher that starts again says of `records`: the judgements, and the running shards that no record names.
fn adopt(launcher: &ProcLaunchBackend, records: &[LaunchIntent]) -> (Vec<Survivor>, Vec<NodeId>) {
    let Found { judged, strangers } = launcher.adopt(records);
    (judged, strangers.into_iter().collect())
}

/// The words of `launcher` until `count` of them came or `deadline` passes.
fn words_until(launcher: &ProcLaunchBackend, deadline: Duration, count: usize) -> Vec<LaunchWord> {
    let start = Instant::now();
    let mut words = launcher.take_words();
    while (words.len() < count) && (start.elapsed() < deadline) {
        std::thread::sleep(Duration::from_millis(20));
        words.extend(launcher.take_words());
    }
    words
}

/// The one end that `launcher` says within `deadline`: the node, the reason, and how long it took.
fn end_within(launcher: &ProcLaunchBackend, deadline: Duration) -> (NodeId, String, Duration) {
    let start = Instant::now();
    let words = words_until(launcher, deadline, 1);
    let took = start.elapsed();
    match words.as_slice() {
        [LaunchWord::Ended { node, reason }] => (*node, reason.clone(), took),
        _ => panic!("one end was due within {deadline:?}, and the words are {words:?}"),
    }
}

/// Wait until the shard of `record` serves its admin page, and give its answer.
fn whoami(record: &LaunchIntent) -> String {
    let probe = SocketAddr::from((Ipv4Addr::LOCALHOST, record.probe_port));
    let start = Instant::now();
    while start.elapsed() < BOOT_DEADLINE {
        let page = vd_bins::admin_get_body(probe, "/whoami", Some(Duration::from_millis(500)));
        if let Some(cookie) = page {
            return cookie;
        }
        std::thread::sleep(Duration::from_millis(100));
    }
    panic!(
        "the shard {:?} did not boot in {BOOT_DEADLINE:?}",
        record.node
    );
}

/// Whether the shard of `record` serves its admin page now.
fn page_answers(record: &LaunchIntent) -> bool {
    let probe = SocketAddr::from((Ipv4Addr::LOCALHOST, record.probe_port));
    vd_bins::admin_get_body(probe, "/whoami", Some(Duration::from_millis(500))).is_some()
}

/// Send a signal that the programs of this project do not send, from outside.
fn from_outside(signal: &str, record: &LaunchIntent) {
    let pid = record.pid.expect("a started shard").to_string();
    let sent = Command::new("kill").args([signal, &pid]).status();
    assert!(sent.expect("the kill program").success());
}

/// Read the end of a shard that this test process started and that no launcher holds any more. On a real machine the
/// system's first process does it, because the orchestrator that started the shard is gone.
fn read_the_end_of(pid: u32) {
    let pid = libc::pid_t::try_from(pid).expect("a process number");
    // SAFETY: a system call that writes nothing (no status is asked for); a number that is no child answers an error.
    let _ = unsafe { libc::waitpid(pid, std::ptr::null_mut(), libc::WNOHANG) };
}

#[test]
fn proc_launch_backend_forks_boots_identifies_and_reaps_a_real_shard() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("smoke");
    let (planet, galaxy) = planet_and_galaxy();
    let first = h.launcher(0);

    // --- 1: a Planet and a Galaxy shard both boot; each echoes its EXACT cookie on /whoami. ---
    let planet = h.run(&first, 1_000, &planet);
    let galaxy = h.run(&first, 1_001, &galaxy);
    assert_eq!(
        [whoami(&planet), whoami(&galaxy)],
        [planet.cookie.to_env_string(), galaxy.cookie.to_env_string()],
        "each shard echoes the EXACT incarnation cookie that the backend minted"
    );

    // --- 2: a stop ENDS and REAPS the planet's shard (D2). ---
    first.stop(planet.node);
    let (ended, reason, _) = end_within(&first, WORD_DEADLINE);
    assert_eq!(ended, planet.node);
    assert!(reason.contains("exit status: 0"), "a clean end: {reason}");
    assert!(
        !pid_alive(planet.pid.expect("a number")),
        "no dead process is left (a zombie would still answer the signal 0)"
    );

    // --- 3 (RLM 5e-4): an orchestrator RESTART. A SECOND backend holds no handle of the galaxy's shard. It ADOPTS it from
    // its record, and its stop ends it. ---
    drop(first);
    let second = h.launcher(0);
    assert_eq!(
        adopt(&second, std::slice::from_ref(&galaxy)),
        (vec![Survivor::Lives], vec![])
    );
    second.stop(galaxy.node);
    let (ended, reason, _) = end_within(&second, WORD_DEADLINE);
    assert_eq!(
        (ended, reason.as_str()),
        (galaxy.node, "no process holds its own file")
    );
}

/// ★ G-ENDED-FILES 6 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-7; written before its run): a start finds no outbox
/// of another world. The numbers of the shards begin anew with a new world, and an outbox names its world, so the shard of the
/// new world refuses to boot on the old file. Required: with such a file under its number the shard boots all the same, and its
/// admin page answers with its cookie.
///
/// PREDICTED on the text before the rule: FAILS (the shard ends at once, and no page answers).
///
/// **Example.** The operator starts a new world on the disk of the old one. The home planet's computer is the first shard of
/// both worlds. It starts at once. Before, each start failed until the numbers had passed all shards of the old world.
#[test]
fn g_ended_files_6_a_start_finds_no_outbox_of_another_world() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("other-world");
    let old = vd_bins::node_outbox_path(&h.workdir, NodeId(1_000));
    let stamp = StoreStamp::new(StoreRole::Outbox, 77, EpochId(0), &[]);
    drop(NodeOutbox::open(old, StoreTuning::default(), stamp).expect("the old world's outbox"));
    let launcher = h.launcher(0);
    let (planet, _) = planet_and_galaxy();
    let planet = h.run(&launcher, 1_000, &planet);
    assert_eq!(
        whoami(&planet),
        planet.cookie.to_env_string(),
        "[G-ENDED-FILES 6] the shard of the new world serves its page"
    );
}

/// ★ GATE 9, G-SURVIVOR-LOCK (F8-14b; the step 1 plan's §3.116 item 4): a launcher that starts again judges each shard of
/// its earlier life by the lock of the shard's own file. Required:
/// (a) a shard whose admin page does not answer yet (it boots) lives, for as long as it runs, and its end is a word within
///     2 s;
/// (b) a record with no process has ended at the boot: its lock is free; its start never left; another program has its
///     number, and that program gets no signal;
/// (c) a record with no number gets the shard's own number as a word, and a stop ends the shard by it;
/// (d) a start never takes the file of a running shard, and neither does the order to forget the refused node: the shard's
///     number, its lock and the file's name stay;
/// (e) the files: the one of a forgotten node goes, a free one with no record goes at the boot, and a held one with no
///     record stays and is told as a stranger;
/// (f) ★ G-ENDED-FILES 4 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-7): with the own file the outbox of that shard
///     goes too, of a forgotten node and at the boot, and its log stays. Two are real outboxes: one shard was stopped, and one
///     was killed. The outbox of the running shard stays.
///
/// Predicted on the text before F8-14b: (a) FAILS (the first silent page reads as the end of the shard). On the text before
/// rule B-7: (f) FAILS (each outbox stays).
///
/// **Example.** The orchestrator restarts while the home planet's computer repairs its store. The planet's computer is not
/// given up, and nobody starts a second one.
#[test]
fn g_survivor_lock_a_restart_judges_each_shard_by_the_lock_of_its_file() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("lock");
    let realms = star_systems(4);
    let first = h.launcher(0);
    let silent = h.run(&first, 1_000, &realms[0]);
    let unnamed = h.run(&first, 1_001, &realms[1]);
    let unrecorded = h.run(&first, 1_002, &realms[2]);
    let ended = h.run(&first, 1_003, &realms[3]);
    first.stop(ended.node);
    let _ = end_within(&first, WORD_DEADLINE);
    drop(first);
    let file = |record: &LaunchIntent| own_file_path(&h.workdir, record.node);
    // A file that a crash left: its shard ended, and no record names it.
    let stray = LaunchIntent {
        node: NodeId(1_004),
        ..ended.clone()
    };
    std::fs::write(file(&stray), "7\n").expect("a stray file");
    let outbox = |record: &LaunchIntent| -> PathBuf {
        vd_bins::node_outbox_path(&h.workdir, record.node).into()
    };
    let stamp = StoreStamp::new(StoreRole::Outbox, 0, EpochId(0), &[]);
    let empty = NodeOutbox::open(outbox(&stray), StoreTuning::default(), stamp);
    drop(empty.expect("the outbox of that shard"));

    let second = h.launcher(0);
    let never_started = LaunchIntent {
        node: NodeId(1_005),
        pid: None,
        ..ended.clone()
    };
    let renumbered = LaunchIntent {
        node: NodeId(1_006),
        pid: Some(std::process::id()), // this test's own number: no shard program has it
        ..ended.clone()
    };
    let no_number = LaunchIntent {
        pid: None,
        ..unnamed.clone()
    };
    let page_was_silent = !page_answers(&silent);
    let (judged, strangers) = adopt(
        &second,
        &[
            silent.clone(),
            no_number,
            ended.clone(),
            never_started,
            renumbered,
        ],
    );
    let gone = |reason: String| Survivor::Ended { reason };
    let me = std::process::id();
    assert_eq!(
        judged,
        [
            Survivor::Lives,
            Survivor::Lives,
            gone("no process holds its own file".to_owned()),
            gone("its start never left".to_owned()),
            gone(format!(
                "its own file is gone, and no process of {SHARD_PROGRAM} has its number {me}"
            )),
        ],
        "[9] (a), (c) and (b): the five judgements"
    );
    assert_eq!(
        strangers,
        [unrecorded.node],
        "[9] (e) the one running shard that no record names"
    );
    assert!(
        page_was_silent,
        "[9] (a) the fixture: the shard still boots"
    );

    // (c): the number comes as a word, and nothing else comes: the silent shard is not given up.
    let words = words_until(&second, Duration::from_secs(3), 2);
    assert_eq!(
        words,
        [LaunchWord::Runs {
            node: unnamed.node,
            pid: unnamed.pid.expect("a number"),
        }],
        "[9] (a) and (c): the number of the unnamed shard is the one word in 3 s"
    );
    second.stop(unnamed.node);
    let (node, reason, _) = end_within(&second, WORD_DEADLINE);
    assert_eq!(
        (node, reason.as_str()),
        (unnamed.node, "no process holds its own file"),
        "[9] (c) the stop reaches it by its own number"
    );

    // (d): the running shard keeps its file.
    let _ = h.order(&second, silent.node.0, &realms[0]);
    let (node, reason, _) = end_within(&second, WORD_DEADLINE);
    assert_eq!(node, silent.node);
    assert!(
        reason.starts_with("a running process holds"),
        "[9] (d) the second start is refused: {reason}"
    );
    second.forget(silent.node);
    let no_shard = NodeId(9_999);
    second.stop(no_shard); // its word says that the order before it was obeyed
    assert_eq!(end_within(&second, WORD_DEADLINE).0, no_shard);
    let own = File::open(file(&silent)).expect("[9] (d) the running shard's file has its name");
    let number = Said::read(&own).expect("its own file").pid;
    assert_eq!(
        (number, held(&own)),
        (silent.pid, true),
        "[9] (d) the file names the running shard, and that shard holds it"
    );

    // (a): its end from outside is a word.
    from_outside("-KILL", &silent);
    let (node, _, took) = end_within(&second, WORD_DEADLINE);
    println!("[G-SURVIVOR-LOCK] reading: the end of a survivor is a word after {took:?}");
    assert_eq!(node, silent.node);
    assert!(
        took <= Duration::from_secs(2),
        "[9] (a) within 2 s: {took:?}"
    );

    // (e): the files. The end of the second backend finishes its orders first.
    // The stopped shard ended within its boot, so it can have left no outbox, half of one or a whole one.
    let half = vd_io_prod::store::unfinished(&outbox(&ended));
    let left = [&ended, &silent].map(|record| messages_left(&outbox(record)).ok());
    println!(
        "[G-ENDED-FILES 4] reading: the messages left in the outbox of a shard that was stopped, and of one that was killed: \
         {left:?}; half an outbox of the first one: {}",
        half.exists()
    );
    second.forget(ended.node);
    second.forget(silent.node);
    drop(second);
    assert_eq!(
        [&ended, &silent, &stray, &unrecorded].map(|record| file(record).exists()),
        [false, false, false, true],
        "[9] (e) the files of: two forgotten nodes; no record and no process; no record and a running shard"
    );
    assert_eq!(
        (
            left,
            half.exists(),
            [&ended, &silent, &stray, &unrecorded].map(|record| outbox(record).exists()),
            [&ended, &silent].map(|record| realm_log_path(&h.workdir, record.node).exists()),
        ),
        ([Some(0); 2], false, [false, false, false, true], [true; 2]),
        "[G-ENDED-FILES 4] (f) the messages left; half an outbox; the outboxes of the four; the logs of the two that ended"
    );
}

/// ★ GATE 9 (g), G-SURVIVOR-NO-FILE: a shard whose file is gone, because a hand or a cleaner of old files deleted it.
/// Required: a launcher that starts again reads that it lives (a process of the shard program has its number); a stop
/// signals it only after its own page answered with its cookie, so it is still running while it boots, and then it ends
/// cleanly.
///
/// **Example.** A cluster runs for four days on the owner's machine, and the system deletes the old files of its temporary
/// folder. The orchestrator starts again. The home planet's computer keeps running, and a later stop still ends it.
#[test]
fn g_survivor_lock_g_a_shard_whose_file_is_gone_lives_and_is_stopped_by_its_page() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("nofile");
    let (planet, _) = planet_and_galaxy();
    let first = h.launcher(0);
    let shard = h.run(&first, 1_000, &planet);
    drop(first);
    std::fs::remove_file(own_file_path(&h.workdir, shard.node)).expect("the file goes");

    let second = h.launcher(0);
    let (judged, _) = adopt(&second, std::slice::from_ref(&shard));
    second.stop(shard.node);
    let early = second.take_words();
    let answered = whoami(&shard);
    // Its page answered, so the next look signals it. Its number is free when its end is read.
    let pid = shard.pid.expect("a number");
    let start = Instant::now();
    let mut words = second.take_words();
    while words.is_empty() && (start.elapsed() < WORD_DEADLINE) {
        read_the_end_of(pid);
        std::thread::sleep(Duration::from_millis(50));
        words.extend(second.take_words());
    }
    let gone =
        format!("its own file is gone, and no process of {SHARD_PROGRAM} has its number {pid}");
    assert_eq!(
        (judged, early, answered, words),
        (
            vec![Survivor::Lives],
            vec![],
            shard.cookie.to_env_string(),
            vec![LaunchWord::Ended {
                node: shard.node,
                reason: gone,
            }]
        )
    );
}

/// ★ GATE 9 (h), G-SURVIVOR-SHUT (the step 1 plan's §3.116 item 8): the system does not open the files of two shards when
/// the launcher starts again (mode 000 here; on a full machine it is the limit of open files). Later it opens the one of the
/// first. Required: both shards live; each one's end is a word within 2 s, the first by the lock of its file, and the
/// second by its number, because its file stays shut.
///
/// Predicted on the text before the cure: FAILS, no word comes (one failed open was kept for ever).
///
/// **Example.** The orchestrator of a large cluster starts again and has no free file for the home planet's shard. A
/// second later it has one. When that shard crashes, the planet gets a new one.
#[test]
fn g_survivor_lock_h_a_file_that_does_not_open_at_the_boot_is_opened_later() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("shut");
    let realms = star_systems(2);
    let first = h.launcher(0);
    let shards = [
        h.run(&first, 1_000, &realms[0]),
        h.run(&first, 1_001, &realms[1]),
    ];
    drop(first);
    let mode = |shard: &LaunchIntent, bits: u32| {
        let file = own_file_path(&h.workdir, shard.node);
        std::fs::set_permissions(file, Permissions::from_mode(bits)).expect("the file's mode");
    };
    shards.iter().for_each(|shard| mode(shard, 0o000));
    let second = h.launcher(0);
    let (judged, _) = adopt(&second, &shards);
    assert_eq!(judged, [Survivor::Lives, Survivor::Lives]);
    let early = words_until(&second, Duration::from_millis(1_500), 1);
    assert_eq!(early, [], "[9] (h) both live while they run");
    mode(&shards[0], 0o600);
    std::thread::sleep(Duration::from_millis(1_500)); // one look more: the first file is open now

    let ends = shards.each_ref().map(|shard| {
        from_outside("-KILL", shard);
        let end = end_within(&second, WORD_DEADLINE);
        println!(
            "[G-SURVIVOR-SHUT] reading: the end is a word after {:?}: {}",
            end.2, end.1
        );
        end
    });
    let number = shards[1].pid.expect("a number");
    let by_number = format!("and no process of {SHARD_PROGRAM} has its number {number}");
    assert_eq!(
        ends.each_ref().map(|(node, _, _)| *node),
        [shards[0].node, shards[1].node]
    );
    assert_eq!(
        (ends[0].1.as_str(), ends[1].1.ends_with(&by_number)),
        ("no process holds its own file", true),
        "[9] (h) the first by its lock, the second by its number: {}",
        ends[1].1
    );
    let slowest = ends.iter().map(|(_, _, took)| *took).max();
    assert!(
        slowest <= Some(Duration::from_secs(2)),
        "[9] (h) within 2 s: {slowest:?}"
    );
}

/// ★ G-PAGE-BOUND (the step 1 plan's §3.116 item 8): two shards of an earlier life have no file any more, and the page of
/// each takes a question and never answers. Both are to stop. The launcher looks at them again and again, and then eight
/// star systems need a shard in one tick. Required: the eight shards run within 3 s, and no signal goes to the process that
/// has the number of the two.
///
/// Predicted on the text before the cure: FAILS at about 9 s (each look asked both pages for half a second each, and one
/// order was obeyed between two looks).
///
/// **Example.** The shards of two moons hang after a long night. A player who flies into the next star system waits for its
/// shard no longer than before.
#[test]
fn g_page_bound_two_silent_pages_hold_no_start_back() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("pages");
    let realms = star_systems(9);
    let first = h.launcher(0);
    let running = h.run(&first, 1_000, &realms[0]);
    drop(first);
    let hanging = [1_001, 1_002].map(|node| {
        let page = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a page that never answers");
        let probe_port = page.local_addr().expect("its address").port();
        let record = LaunchIntent {
            node: NodeId(node),
            probe_port,
            ..running.clone()
        };
        (page, record)
    });
    let second = h.launcher(0);
    let records = hanging.each_ref().map(|(_, record)| record.clone());
    let (judged, strangers) = adopt(&second, &records);
    assert_eq!(
        (judged, strangers),
        (vec![Survivor::Lives, Survivor::Lives], vec![running.node]),
        "the fixture: a process of the shard program has the number of both"
    );
    for record in &records {
        second.stop(record.node);
    }
    // ★ Two looks at both of them and the time between two looks: where a look counted from the start of the one before it, the
    // looks fill the whole time from here on. (Without this wait all eight orders fall into the gap before the first look at
    // both, and the gate says nothing about the looks.)
    std::thread::sleep(Duration::from_secs(3));
    let start = Instant::now();
    let ordered: Vec<LaunchIntent> = (1_010..)
        .zip(&realms[1..])
        .map(|(node, realm)| h.order(&second, node, realm))
        .collect();
    let words = words_until(&second, Duration::from_secs(60), ordered.len());
    let took = start.elapsed();
    println!("[G-PAGE-BOUND] reading: eight shards ran after {took:?} beside two silent pages");
    let started: Vec<(NodeId, u32)> = words
        .iter()
        .filter_map(|word| match word {
            LaunchWord::Runs { node, pid } => Some((*node, *pid)),
            LaunchWord::Ended { .. } => None,
        })
        .collect();
    let nodes: Vec<NodeId> = started.iter().map(|(node, _)| *node).collect();
    let wanted: Vec<NodeId> = ordered.iter().map(|record| record.node).collect();
    for (record, (_, pid)) in ordered.into_iter().zip(started) {
        let _ = h.runs(record, pid);
    }
    assert_eq!(nodes, wanted, "each start is a word: {words:?}");
    assert!(took < Duration::from_secs(3), "[G-PAGE-BOUND] {took:?}");
    assert!(
        h.holds_its_file(running.pid),
        "no signal goes to a process that only has the number"
    );
}

/// The first of `count` ports in a row that no program holds now.
fn free_ports(count: u16) -> u16 {
    let free = |port: u16| {
        let here = (Ipv4Addr::LOCALHOST, port);
        UdpSocket::bind(here).is_ok() & TcpListener::bind(here).is_ok()
    };
    let row = |first: &u16| (*first < u16::MAX - count) && (*first..*first + count).all(free);
    let tries = std::iter::repeat_with(|| reserve_udp_addr().port());
    tries.take(200).find(row).expect("a row of free ports")
}

/// A computer of the test that holds an old address of the shard 1 000 and says something to it again and again.
struct OldFriend {
    mesh: MeshTransport,
    control: MeshControl,
}

impl OldFriend {
    /// It speaks from now on until its mesh counted enough.
    fn speaks_until(&mut self, enough: impl Fn(&MeshStatsSnapshot) -> bool) {
        let ask = InterShardFlow::PeerLocate(PeerLocate {
            node: NodeId(77),
            at: UniverseTick(0),
        });
        let ask = vd_sim::io::bytes(postcard::to_allocvec(&ask).expect("encode"));
        let start = Instant::now();
        while !enough(&self.control.stats()) {
            // A full lane refuses the message, and that says nothing here.
            let _ = self
                .mesh
                .send(NodeId(1_000), MsgClass::Membership, Arc::clone(&ask));
            assert!(
                start.elapsed() < WORD_DEADLINE,
                "{:?}",
                self.control.stats()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

/// ★ G-PORTS-PROC (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): THE PORTS OF A SHARD THAT ENDED SERVE THE
/// NEXT ONE, AND NOTHING OF THE OLD ONE REACHES IT. The launcher has a band of two pairs of ports. A star system starts
/// and stops five times, each time as a new number. A computer that spoke with the first shard keeps its old address
/// and says something to it all the time. Required: each of the five serves its own page at its pair, and the pairs go
/// round, so three of the five got a pair that an earlier one had; the first shard takes the words of the old friend,
/// and none of the later ones does, although the friend dials the third and the fifth. PREDICTED on the code before:
/// FAILS at the third start (the band is used up).
///
/// **Example.** A ship lands and its computer ends. The next ship's computer listens at the same port. The gateway
/// still has words for the first ship, and none of them reaches the second one.
#[test]
fn g_ports_proc_the_ports_of_an_ended_shard_serve_the_next_one() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("ports");
    let realm = star_systems(1).remove(0);
    let first_port = free_ports(4);
    let ledger = MemStore::new();
    let core = SpawnCore::new(
        LaunchStore::synchronous(Box::new(ledger.clone())),
        &mut MemStore::new(),
        h.launcher(0),
        SpawnTuning {
            first_node: 1_000,
            first_port,
            port_limit: u32::from(first_port) + 4,
            bind_host: Ipv4Addr::LOCALHOST,
        },
        vec![(NodeId(1), SocketAddr::from((Ipv4Addr::LOCALHOST, 1)))],
    );
    let trust = ClusterTrust::from_der_dir(&h.trust_dir).expect("the trust that the shards read");
    let door = SocketAddr::from((Ipv4Addr::LOCALHOST, first_port));
    let mut cfg = MeshConfig::new(
        NodeId(7),
        reserve_udp_addr(),
        std::collections::BTreeMap::from([(NodeId(1_000), door)]),
        64,
        0,
        vd_bins::world_generation(),
    );
    cfg.redial_backoff_max = Duration::from_millis(500);
    cfg.idle_timeout = Duration::from_secs(2);
    let (mesh, control) = spawn_mesh(h.rt.handle(), &trust, &cfg, None).expect("the old friend");
    let mut friend = OldFriend { mesh, control };

    let (mut pairs, mut pages, mut taken) = (Vec::new(), Vec::new(), Vec::new());
    for life in 0..5 {
        let node = core
            .spawn_realm(&realm, UniverseTick(life))
            .expect("a free pair of ports");
        let start = Instant::now();
        let record = loop {
            let ended = core.take_ended();
            assert!(
                ended.is_empty(),
                "the shard of the life {life} starts: {ended:?}"
            );
            let _ = core.send_orders();
            let row = ledger.get(&rlm_launch_store_key(node));
            let record =
                row.map(|row| postcard::from_bytes::<LaunchIntent>(&row).expect("a record"));
            if let Some(record) = record.filter(|record| record.pid.is_some()) {
                break record;
            }
            assert!(
                start.elapsed() < WORD_DEADLINE,
                "the word of the life {life}"
            );
            std::thread::sleep(Duration::from_millis(20));
        };
        let pid = record.pid.expect("its number");
        let record = h.runs(record, pid);
        pages.push(whoami(&record) == record.cookie.to_env_string());
        pairs.push(record.port - first_port);
        // The first shard takes the friend's words. In each later life the friend dials the old address three times.
        let dials = friend.control.stats().dials;
        friend.speaks_until(|stats| match life {
            0 => stats.reliable_acked > 0,
            _ => stats.dials >= dials + 3,
        });
        core.kill_realm(node).expect("a stop");
        let start = Instant::now();
        let mut ended = Vec::new();
        while ended.is_empty() {
            let _ = core.send_orders();
            ended.extend(core.take_ended().into_iter().map(|end| end.node));
            assert!(
                start.elapsed() < WORD_DEADLINE,
                "the end of the life {life}"
            );
            std::thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(ended, [node]);
        let _ = core.send_orders();
        taken.push(friend.control.stats().reliable_acked);
    }
    println!("[G-PORTS-PROC] reading: the pairs {pairs:?}, the messages taken {taken:?}");
    assert_eq!(
        (pairs, pages, taken[0] > 0, &taken[1..]),
        (
            vec![0, 2, 0, 2, 0],
            vec![true; 5],
            true,
            [taken[0]; 4].as_slice()
        ),
        "[G-PORTS-PROC] (the first port of each life; its own page answers there; the first shard took the friend's \
         words; how many were taken until the end of each later life)"
    );
}

/// A store file of a cluster of another world, with `rows` in it.
fn store_of_another_world(path: &Path, role: StoreRole, rows: &[(NodeId, Vec<u8>)]) {
    let constants = vd_physics::worldgen::world_shape_constants();
    let label = StoreStamp::new(role, DEV.universe_seed + 1, EpochId(0), &constants);
    let (mut store, _) = RedbStore::open(path, StoreTuning::default(), label).expect("a store");
    for (node, row) in rows {
        store.put(&rlm_launch_store_key(*node), &row.clone().into());
    }
    store.commit();
}

/// ★ G-STOP-EVERY (the step 1 plan's §3.116 item 8, points 2, 4 and 12): `vd-devcluster down` on the folder of a cluster of
/// another world whose runfile is gone. Five shards run from it, each one known by another way: by a record of the launch
/// ledger; by a row of that ledger that does not decode; by a record that only the orchestrator's own store holds; by no
/// record, only by its own file; and a sixth record names the number of a process that is a shard of ANOTHER cluster, its
/// file is gone, and its page never answers. Required:
/// (a) the first `down` ends the four shards, fails, names the sixth node, keeps the folder and touches the other
///     cluster's shard not at all;
/// (b) after that process has ended, `down` succeeds and the folder is gone;
/// (c) where the ledger is damaged, `down` stops nothing, fails, names the running shard by its node and its number, and
///     keeps the folder.
///
/// Predicted on the text before the cure: (a) FAILS: the tool says "already down", deletes the folder, and all shards run on.
///
/// **Example.** The machine loses its power while a cluster starts, and its runfile is empty. `vd-devcluster down` still
/// ends the home planet's shard before it deletes the folder.
#[test]
fn g_stop_every_the_cluster_tool_ends_each_shard_or_keeps_the_folder() {
    let _tier = vd_bins::cluster_tier();
    let slot = Path::new("vd-devcluster/slot-0");
    let mut h = Harness::with_shards_in("down", &slot.join("realm-logs"));
    let mut other_cluster = Harness::new("other");
    let folder = h.base.join(slot);
    let realms = star_systems(5);
    let launcher = h.launcher(0);
    let named = h.run(&launcher, 1_000, &realms[0]);
    let unread = h.run(&launcher, 1_001, &realms[1]);
    let copied = h.run(&launcher, 1_002, &realms[2]);
    let stranger = h.run(&launcher, 1_003, &realms[3]);
    drop(launcher);
    let launcher = other_cluster.launcher(0);
    let foreign = other_cluster.run(&launcher, 1_000, &realms[4]);
    drop(launcher);
    let page = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).expect("a page that never answers");
    let uncertain = LaunchIntent {
        node: NodeId(1_004),
        probe_port: page.local_addr().expect("its address").port(),
        ..foreign.clone()
    };
    let row = |record: &LaunchIntent| {
        let row = postcard::to_allocvec(record).expect("a record");
        (record.node, row)
    };
    let (ledger, main) = (
        folder.join(vd_bins::LAUNCH_STORE_NAME),
        folder.join(vd_bins::ORCH_STORE_NAME),
    );
    store_of_another_world(
        &ledger,
        StoreRole::LaunchLedger,
        &[row(&named), (unread.node, vec![0xFF]), row(&uncertain)],
    );
    store_of_another_world(&main, StoreRole::Directory, &[row(&copied)]);

    // The tool finds the slot's folder under this test's own folder, and its two times are short.
    let base = h.base.clone();
    let down = || {
        let out = Command::new(env!("CARGO_BIN_EXE_vd-devcluster"))
            .args(["down", "--slot", "0"])
            .env("TMPDIR", &base)
            .env("VD_REALM_DRAIN_GRACE_MS", "1000")
            .env("VD_REALM_CLOSE_GRACE_MS", "2000")
            .output()
            .expect("the cluster tool");
        let text = String::from_utf8_lossy(&out.stderr).into_owned();
        println!("[G-STOP-EVERY] reading: {} {text}", out.status);
        (out.status.success(), text)
    };
    let shards = [&named, &unread, &copied, &stranger].map(|record| record.pid);

    let (done, text) = down();
    assert_eq!(
        (
            done,
            shards.map(|pid| h.holds_its_file(pid)),
            other_cluster.holds_its_file(foreign.pid),
            folder.exists(),
        ),
        (false, [false; 4], true, true),
        "[G-STOP-EVERY] (a) whether `down` is done; the four shards; the other cluster's shard; the folder"
    );
    assert!(text.contains("1004"), "(a) it names the sixth: {text}");

    from_outside("-KILL", &foreign);
    let ended = foreign.pid.expect("a number");
    let start = Instant::now();
    while pid_alive(ended) && (start.elapsed() < WORD_DEADLINE) {
        read_the_end_of(ended);
        std::thread::sleep(Duration::from_millis(20));
    }
    let (done, text) = down();
    assert_eq!((done, folder.exists()), (true, false), "(b) {text}");

    // (c)
    std::fs::create_dir_all(&h.workdir).expect("the shards' folder");
    let launcher = h.launcher(0);
    let running = h.run(&launcher, 1_000, &realms[0]);
    drop(launcher);
    std::fs::write(&ledger, "not a store").expect("a damaged ledger");
    let (done, text) = down();
    let number = running.pid.expect("a number").to_string();
    assert_eq!(
        (
            done,
            h.holds_its_file(running.pid),
            folder.exists(),
            text.contains(&number)
        ),
        (false, true, true, true),
        "[G-STOP-EVERY] (c) whether `down` is done; its shard; the folder; the number in: {text}"
    );
}

/// ★ GATE 10, G-LAUNCH-OFF-TICK (F8-14b; the step 1 plan's §3.116 item 4): eight shards are ordered in one tick. Required:
/// (a) the eight orders take less than 50 ms together, and each start is a word (before F8-14b: at least 2 000 ms, a
///     quarter of a second for each shard);
/// (b) a shard that is killed from outside is a word that it ended;
/// (c) a shard that needs 5 s to close ends by itself after that time;
/// (d) a shard that does not obey is ended after 3 s;
/// (e) no dead process is left, and a stop of a shard that still boots ends it by the soft signal, within 3 s.
///
/// **Example.** A player flies into a star system with seven planets. The orchestrator orders eight computers in one tick,
/// and no other player notices it.
#[test]
fn g_launch_off_tick_eight_starts_hold_no_tick_and_a_stop_waits_for_a_shard_that_closes() {
    let _tier = vd_bins::cluster_tier();
    let mut h = Harness::new("offtick");
    let realms = star_systems(8);
    let launcher = h.launcher(5_000);
    let start = Instant::now();
    let ordered: Vec<LaunchIntent> = (1_000..)
        .zip(&realms)
        .map(|(node, realm)| h.order(&launcher, node, realm))
        .collect();
    let orders_took = start.elapsed();
    let words = words_until(&launcher, Duration::from_secs(60), ordered.len());
    let all_run = start.elapsed();
    println!(
        "[G-LAUNCH-OFF-TICK] reading: eight orders took {orders_took:?}, and the eighth shard ran after {all_run:?}"
    );
    let numbers: Vec<(NodeId, u32)> = words
        .iter()
        .filter_map(|word| match word {
            LaunchWord::Runs { node, pid } => Some((*node, *pid)),
            LaunchWord::Ended { .. } => None,
        })
        .collect();
    let said: Vec<NodeId> = numbers.iter().map(|(node, _)| *node).collect();
    let nodes: Vec<NodeId> = ordered.iter().map(|record| record.node).collect();
    assert_eq!(
        said, nodes,
        "[10] (a) each start is a word, in the order of the orders: {words:?}"
    );
    let records: Vec<LaunchIntent> = ordered
        .into_iter()
        .zip(numbers)
        .map(|(record, (_, pid))| h.runs(record, pid))
        .collect();
    assert!(
        orders_took < Duration::from_millis(50),
        "[10] (a) the orders hold no tick: {orders_took:?}"
    );

    // (e) Five shards still boot: a stop ends each one at once.
    let (kept, booting) = records.split_at(3);
    let start = Instant::now();
    for record in booting {
        launcher.stop(record.node);
    }
    let words = words_until(&launcher, WORD_DEADLINE, booting.len());
    let took = start.elapsed();
    println!("[G-LAUNCH-OFF-TICK] reading: five booting shards ended after {took:?}");
    let mut ended: Vec<NodeId> = words
        .iter()
        .filter_map(|word| match word {
            LaunchWord::Ended { node, .. } => Some(*node),
            LaunchWord::Runs { .. } => None,
        })
        .collect();
    ended.sort_unstable(); // two looks can see their ends in another order
    let nodes: Vec<NodeId> = booting.iter().map(|record| record.node).collect();
    assert_eq!(ended, nodes, "[10] (e) each booting shard ends: {words:?}");
    let by_force = words.iter().filter(
        |word| matches!(word, LaunchWord::Ended { reason, .. } if reason.contains("signal: 9")),
    );
    assert_eq!(
        (by_force.count(), took < Duration::from_secs(3)),
        (0, true),
        "[10] (e) by the soft signal, within 3 s: {took:?}, {words:?}"
    );

    // The other three boot.
    for record in kept {
        assert_eq!(whoami(record), record.cookie.to_env_string());
    }
    let (crashes, closes, hangs) = (&kept[0], &kept[1], &kept[2]);

    // (b)
    from_outside("-KILL", crashes);
    let (node, reason, took) = end_within(&launcher, WORD_DEADLINE);
    println!("[G-LAUNCH-OFF-TICK] reading: a crash is a word after {took:?}: {reason}");
    assert_eq!(node, crashes.node, "[10] (b)");
    assert!(reason.contains("signal: 9"), "[10] (b) {reason}");

    // (c)
    launcher.stop(closes.node);
    let (node, reason, took) = end_within(&launcher, Duration::from_secs(40));
    println!(
        "[G-LAUNCH-OFF-TICK] reading: a shard that closes for 5 s ended after {took:?}: {reason}"
    );
    assert_eq!(node, closes.node, "[10] (c)");
    assert!(
        reason.contains("exit status: 0") & (took >= Duration::from_secs(5)),
        "[10] (c) it closed by itself: {took:?}, {reason}"
    );

    // (d)
    from_outside("-STOP", hangs);
    launcher.stop(hangs.node);
    let (node, reason, took) = end_within(&launcher, Duration::from_secs(40));
    println!("[G-LAUNCH-OFF-TICK] reading: a shard that hangs ended after {took:?}: {reason}");
    assert_eq!(node, hangs.node, "[10] (d)");
    assert!(
        reason.contains("signal: 9")
            & (took >= Duration::from_secs(3))
            & (took < Duration::from_secs(5)),
        "[10] (d) it was ended after the first time: {took:?}, {reason}"
    );

    let alive = records
        .iter()
        .filter_map(|record| record.pid)
        .filter(|pid| pid_alive(*pid))
        .count();
    assert_eq!(alive, 0, "[10] (e) no dead process is left");
}
