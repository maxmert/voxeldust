//! `ProcLaunchBackend` (RLM Step 5c-2b) — the REAL-process [`LaunchBackend`], the "hands" that start a
//! `vd-shard` behind the 100%-covered decision kernel ([`vd_node::rlm_spawn::SpawnCore`]).
//!
//! This is Tier-B (§1.1 of `scripts/rlm_step5_real_spawner_spec.md`): it carries NO policy — every order is
//! a syscall / mesh push the kernel drives — so it is proven by the process gates
//! (`crates/bins/tests/rlm_proc_spawn_smoke.rs`, `rlm_kill9_spawn.rs`), never by coverage. All the branching worth
//! covering lives in the kernel.
//!
//! # ★ F8-14b: one thread beside the tick (ruling PH83; the step 1 plan's §3.116 item 3 (b))
//!
//! Every method of the port returns at once: an order goes into a channel, and a word comes out of a second one. ONE
//! THREAD does the work. It starts one process after another, looks at its children ten times a second and at the
//! survivors once a second, sends the signals and says each word. So no start, no signal and no question about a process
//! holds the orchestrator's tick or a thread of the mesh, and one start at a time bounds the starts of a crowded sweep.
//!
//! ## Who runs is told by a lock, not by a question
//!
//! Each shard has one file of its own ([`crate::launched`]), and it holds the operating system's lock on that file for as
//! long as it runs. After a restart of the orchestrator the lock answers for each record: it is free, so the process
//! ended; it is held, so OUR process runs. No page, no time-out and no cookie takes part. ★ Where the file is gone or the
//! system does not open it, the process number decides ([`crate::launched::process_of`]), and a signal goes only to a
//! process that its own admin page has named as this shard once (the step 1 plan's §3.116 item 8).
//!
//! **Example.** The home planet's computer repairs its store, which takes 14 minutes, and the orchestrator starts again
//! in the middle of it. The planet's file is locked, so the planet's computer runs, and nobody starts a second one.
//! Before, the orchestrator asked the computer's admin page, which a shard serves only after its repair, read the
//! silence as its death, and started a second computer that could not open the store.
//!
//! ## The two times of a stop
//!
//! A shard that is asked to stop writes "closing" into its file at once. A shard that has not written it after the first
//! time ([`StopTimes::answer`]) hangs, and its process is ended. A shard that wrote it has the second time
//! ([`StopTimes::close`]) to end its work and to close its store.
//!
//! **Example.** The last player leaves the home planet, and its computer closes a store of 32 GB in 11 seconds. Before,
//! it was killed after 3 seconds, and the next player who came waited 14 minutes for the repair.
//!
//! ## What an ended shard leaves
//!
//! ★ F8-16c (the step 1 plan's §3.125, rule B-7). A shard's number never comes again, so nobody reads its files behind its end
//! but a person. When the shard ended for certain and no disk has its record any more, its outbox, its boot counter and its
//! own file go. Its log stays, and so does an outbox that still holds a message, which shows what the shard owed when it
//! crashed: both until [`ProcSpawnTuning::logs_kept`] other shards ended behind it.
//!
//! **Example.** 50 ships with their computers start and stop each hour. After a month the folder holds 200 logs. Before, it
//! held 36 000 logs and 36 000 outboxes, on the same disk as the orchestrator's store.
//!
//! The start is the SHARED [`crate::spawn_node_grouped`] and the signals are the SHARED [`crate::signal_group`] that the
//! dev-cluster launcher also uses (the 5c DRY lift); [`stop_every_shard`] is the one stop for a program that is not the
//! launcher (the cluster tool, and an orchestrator that is about to delete a store of another world).

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions, TryLockError};
use std::io::ErrorKind;
use std::net::{Ipv4Addr, SocketAddr};
use std::path::{Path, PathBuf};
use std::process::{Child, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use vd_core::NodeId;
use vd_core::incarnation::IncarnationCookie;
use vd_io_prod::mesh::MeshControl;
use vd_io_prod::store::RefusedRows;
use vd_node::rlm_spawn::{Found, LaunchBackend, LaunchIntent, LaunchSpec, LaunchWord, Survivor};
use vd_node::saga_runtime::rlm_launch_node;

use crate::Signal;
use crate::launched::{
    LAUNCHED_KEY, Process, Said, held, node_of_own_file, own_file_path, process_of,
};

/// The time between two looks at the children of this process: one `waitpid` each, so the word of an end is at most this
/// old.
const CHILD_LOOK: Duration = Duration::from_millis(100);
/// The time between two looks at the shards that an earlier orchestrator started: one question to a lock each.
const SURVIVOR_LOOK: Duration = Duration::from_secs(1);
/// How long the admin page of a shard whose file is gone may take to answer. It is also the part of one pass over the shards
/// in which a page is asked at all ([`Others::pass`]).
const PAGE_TIMEOUT: Duration = Duration::from_millis(500);

/// How many ended shards keep their log where the environment names no number ([`ProcSpawnTuning::logs_kept`]).
pub const LOGS_KEPT: usize = 200;

/// ★ F8-14b: the two times of a stop. The realm manager's bound for the stop's word counts the same two
/// ([`vd_sim::rlm::stop_ttl_ticks`]); [`crate::realm_budget`] reads them once for both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StopTimes {
    /// How long a shard may take to say that it closes (`VD_REALM_DRAIN_GRACE_MS`).
    pub answer: Duration,
    /// How long a shard that said it may take to end (`VD_REALM_CLOSE_GRACE_MS`).
    pub close: Duration,
}

impl Default for StopTimes {
    fn default() -> StopTimes {
        StopTimes {
            answer: vd_sim::rlm::STOP_ANSWER,
            close: vd_sim::rlm::STOP_CLOSE,
        }
    }
}

/// The operational parameters of the real spawner — the ONE config struct (no inline magic numbers), like
/// the kernel's `SpawnTuning`. The orchestrator bin fills it at boot; the process gates fill it for their rigs.
#[derive(Clone)]
pub struct ProcSpawnTuning {
    /// The ONE shard executable (HR3) resolved next to this process — always `"vd-shard"`.
    pub exe: &'static str,
    /// The directory of each launched shard's `realm-<node>.log` (its standard output and error), of its own file
    /// `realm-<node>.pid` and of its outbox. Nothing but the files of launched shards belongs there.
    pub workdir: PathBuf,
    /// The host that every launched shard binds (the kernel's `SpawnTuning::bind_host`): where the admin page of a shard
    /// whose file is gone is asked.
    pub host: Ipv4Addr,
    /// See [`StopTimes`].
    pub stop: StopTimes,
    /// ★ F8-16c: how many ended shards keep their log, and beside it an outbox that still holds messages
    /// (`VD_REALM_LOGS_KEPT`; [`LOGS_KEPT`]).
    pub logs_kept: usize,
    /// The fixed env EVERY spawned shard inherits (the cluster-wide anchors: `VD_TRUST_DIR`, tick rate,
    /// universe seed/scale, `VD_ORCH`, …). The per-realm vars (`VD_NODE_ID`/`VD_BIND`/`VD_OWN_COORD`/…) are
    /// derived per launch from the [`LaunchSpec`] and merged OVER these.
    pub anchors: Vec<(&'static str, String)>,
}

/// An order of the tick to the launcher's thread.
enum Order {
    Start(Box<LaunchSpec>),
    Stop(NodeId),
    /// A shard of an earlier orchestrator that runs.
    Watch(Box<Adopted>),
    /// The files of a node with no record go, except where a process holds its own file.
    Forget(NodeId),
}

/// The real-process [`LaunchBackend`]: starts a `vd-shard` per realm and books it into the orchestrator's
/// mesh. Cheap to hold (two channels); the reconciler drives it as `&dyn LaunchBackend` inside a
/// [`vd_node::rlm_spawn::SpawnCore`].
pub struct ProcLaunchBackend {
    /// The orchestrator's own mesh control surface — the real [`LaunchBackend::book_peer`] target.
    control: Arc<MeshControl>,
    /// The same as the thread's: a shard of an earlier orchestrator is judged here, at once.
    tuning: ProcSpawnTuning,
    /// `None` only while this backend is dropped: the thread ends when no more order can come.
    orders: Option<Sender<Order>>,
    thread: Option<JoinHandle<()>>,
    /// Only the thread of the tick reads it.
    words: Mutex<Receiver<LaunchWord>>,
    /// A per-backend monotone sequence mixed into each cookie so two spawns in the same nanosecond still
    /// differ.
    mint_seq: AtomicU64,
}

impl ProcLaunchBackend {
    /// Build the backend against the orchestrator's mesh `control` (for `book_peer`) and `tuning`, and start its thread.
    ///
    /// # Errors
    /// The system gives no thread.
    pub fn new(
        control: Arc<MeshControl>,
        tuning: ProcSpawnTuning,
    ) -> std::io::Result<ProcLaunchBackend> {
        let (orders, orders_in) = channel();
        let (words_out, words) = channel();
        let hands = Hands {
            tuning: tuning.clone(),
            words: words_out,
            children: BTreeMap::new(),
            survivors: Others::default(),
        };
        let thread = std::thread::Builder::new()
            .name("vd-launcher".to_owned())
            .spawn(move || hands.work(&orders_in))?;
        Ok(ProcLaunchBackend {
            control,
            tuning,
            orders: Some(orders),
            thread: Some(thread),
            words: Mutex::new(words),
            mint_seq: AtomicU64::new(0),
        })
    }

    /// Give an order to the thread. Where the thread ended nothing can start or stop a shard any more, so the
    /// orchestrator stops here, loud, as it does where its store's writer died.
    fn order(&self, order: Order) {
        let sent = self.orders.as_ref().map(|orders| orders.send(order));
        assert!(
            matches!(sent, Some(Ok(()))),
            "the launcher's thread ended: no shard can start or stop any more"
        );
    }
}

impl Drop for ProcLaunchBackend {
    /// The thread obeys each order that it has and lets its shards run on: each start has its record on the disk, so the
    /// next orchestrator judges each one by that record and its lock.
    fn drop(&mut self) {
        self.orders = None;
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl LaunchBackend for ProcLaunchBackend {
    fn mint_cookie(&self, node: NodeId) -> IncarnationCookie {
        // A per-launch NONCE (not a secret — the guard relies on the child holding its probe port). Wall
        // nanos differ across a restart; the sequence differs within a process; the node id spreads them.
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = self.mint_seq.fetch_add(1, Ordering::Relaxed);
        IncarnationCookie(nanos ^ (u128::from(node.0) << 40) ^ (u128::from(seq) << 8))
    }

    fn start(&self, spec: LaunchSpec) {
        self.order(Order::Start(Box::new(spec)));
    }

    fn stop(&self, node: NodeId) {
        self.order(Order::Stop(node));
    }

    fn take_words(&self) -> Vec<LaunchWord> {
        let words = self.words.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = Vec::new();
        loop {
            match words.try_recv() {
                Ok(word) => out.push(word),
                Err(TryRecvError::Empty) => return out,
                Err(TryRecvError::Disconnected) => {
                    panic!("the launcher's thread ended: no word of a shard comes any more")
                }
            }
        }
    }

    fn adopt(&self, recorded: &[LaunchIntent]) -> Found {
        let named: BTreeSet<NodeId> = recorded.iter().map(|record| record.node).collect();
        let (mut strangers, mut ended) = (Vec::new(), Vec::new());
        for own in own_files(&self.tuning.workdir) {
            if named.contains(&own.node) {
                continue;
            }
            if own.runs {
                tracing::error!(
                    node = own.node.0,
                    pid = own.pid,
                    file = %own.path.display(),
                    "THE LAUNCHER found a shard that runs (or whose file does not open) and that no launch record names. It \
                     keeps its realm, and no other shard gets its number; nobody but `vd-devcluster down` stops it"
                );
                strangers.push(own.node);
            } else {
                ended.push(own.node);
            }
        }
        let judged = recorded
            .iter()
            .map(|record| {
                let mut found = Adopted::of(&self.tuning.workdir, self.tuning.host, record);
                match found.judge(self.tuning.exe) {
                    Life::Ended(reason) => Survivor::Ended { reason },
                    Life::Runs | Life::Unknown { .. } => {
                        self.order(Order::Watch(Box::new(found)));
                        Survivor::Lives
                    }
                }
            })
            .collect();
        // An earlier orchestrator died between the end of these shards and the end of their files. The thread knows each
        // survivor first, so no log of a shard that runs goes with them.
        for node in ended {
            self.forget(node);
        }
        Found { judged, strangers }
    }

    fn forget(&self, node: NodeId) {
        self.order(Order::Forget(node));
    }

    fn book_peer(&self, node: NodeId, addr: SocketAddr) {
        // The production side of the 5b layering fix: push the child's addr into THIS orchestrator's mesh
        // so it can initiate to the freshly-launched shard (CA-1 S2), no DNS.
        self.control.update_peer_addr(node, addr);
    }
}

/// The signals of one stop.
#[derive(Default)]
struct Stop {
    /// When the soft signal went.
    asked: Option<Instant>,
    /// When the word "closing" was read first.
    closing: Option<Instant>,
    /// When the last hard signal went.
    pressed: Option<Instant>,
}

impl Stop {
    /// The signal that is due at `now` to a shard that has said that it closes, or has not: the soft one first, and a hard
    /// one when the shard is late, again after each further [`StopTimes::answer`]. It stays due until it is [`Stop::sent`].
    fn due(&mut self, now: Instant, closing: bool, times: StopTimes) -> Option<Signal> {
        let Some(asked) = self.asked else {
            return Some(Signal::Term);
        };
        if closing {
            let _ = self.closing.get_or_insert(now);
        }
        let late_at = match (self.pressed, self.closing) {
            (Some(pressed), _) => pressed + times.answer,
            (None, Some(closing)) => closing + times.close,
            (None, None) => asked + times.answer,
        };
        (now >= late_at).then_some(Signal::Kill)
    }

    /// `signal` went at `now`.
    fn sent(&mut self, now: Instant, signal: Signal) {
        match signal {
            Signal::Term => self.asked = Some(now),
            Signal::Kill => self.pressed = Some(now),
        }
    }

    /// Send the signal that is due to the process group `pid`, which is certainly this shard's. A signal that did not go is
    /// due again at the next look.
    fn press(&mut self, pid: u32, now: Instant, closing: bool, times: StopTimes) {
        if let Some(signal) = self.due(now, closing, times)
            && crate::signal_group(pid, signal)
        {
            self.sent(now, signal);
        }
    }
}

/// Whether the shard of the own file `file` can run: a process holds it, or it does not open, so nothing certain says that
/// the shard ended. A file that is not there is no shard's.
fn may_run(file: &std::io::Result<File>) -> bool {
    match file {
        Ok(file) => held(file),
        Err(error) => error.kind() != ErrorKind::NotFound,
    }
}

/// One own file in the launcher's folder.
struct OwnFileFound {
    node: NodeId,
    path: PathBuf,
    /// The number that the shard wrote into it, where it can be read.
    pid: Option<u32>,
    /// See [`may_run`].
    runs: bool,
}

/// Each own file in `workdir`, by its shard's number. A folder that is not there holds none: no shard was ever started.
fn own_files(workdir: &Path) -> Vec<OwnFileFound> {
    let entries = match std::fs::read_dir(workdir) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Vec::new(),
        Err(error) => {
            tracing::error!(
                folder = %workdir.display(),
                %error,
                "THE LAUNCHER cannot read its folder; a running shard that no record names stays unknown"
            );
            return Vec::new();
        }
    };
    let mut found: Vec<OwnFileFound> = entries
        .filter_map(|entry| {
            let path = entry.ok()?.path();
            let node = node_of_own_file(&path.file_name()?.to_string_lossy())?;
            let file = File::open(&path);
            let said = file.as_ref().ok().and_then(|file| Said::read(file).ok());
            Some(OwnFileFound {
                node,
                path,
                pid: said.and_then(|said| said.pid),
                runs: may_run(&file),
            })
        })
        .collect();
    found.sort_by_key(|own| own.node);
    found
}

/// Each shard that runs from `workdir` by its own file, with its number. For a program that must name them and may not
/// touch them.
#[must_use]
pub fn running_shards(workdir: &Path) -> Vec<(NodeId, Option<u32>)> {
    let running = own_files(workdir).into_iter().filter(|own| own.runs);
    running.map(|own| (own.node, own.pid)).collect()
}

/// What one look says about a shard that this process did not start.
#[derive(Debug, PartialEq, Eq)]
enum Life {
    /// Its lock is held: it runs, and the number in its file is its number.
    Runs,
    /// Nothing certain says that it ended.
    Unknown {
        /// What is wrong.
        why: String,
        /// The start of the process of the shard program that has its number now, where the system tells one.
        since: Option<u64>,
    },
    /// No process of it runs. Certain.
    Ended(String),
}

/// A shard's own file, as this process has it.
enum Own {
    /// Open from the first look on, so a deleted name takes nothing away.
    Open(File),
    /// There is no such name. It is never looked for again: a file that somebody makes later under this name is not the
    /// one that the shard holds, so its free lock would say nothing about the shard.
    Gone,
    /// The system does not open it now (it has no free file, or the file's mode refuses). Each look tries again.
    Shut(std::io::Error),
}

impl Own {
    fn open(path: &Path) -> Own {
        match File::open(path) {
            Ok(file) => Own::Open(file),
            Err(error) if error.kind() == ErrorKind::NotFound => Own::Gone,
            Err(error) => Own::Shut(error),
        }
    }
}

/// A shard that another process started: an earlier life of the orchestrator, or, for [`stop_every_shard`], the
/// orchestrator.
struct Adopted {
    node: NodeId,
    /// Its number: the record's, or the one that it wrote itself.
    pid: Option<u32>,
    /// Its admin page, and the cookie that the page answers with. `None`: no record that can be read names them.
    page: Option<(SocketAddr, IncarnationCookie)>,
    path: PathBuf,
    own: Own,
    /// The start of the process with its number, once that process was certainly this shard: its page answered with its
    /// cookie. The same start later is the same process, so the page is asked no more.
    since: Option<u64>,
    stop: Option<Stop>,
    /// Whether an unknown answer was told.
    told: bool,
}

/// What one look at a shard of another process gave.
struct Look {
    node: NodeId,
    life: Life,
    /// The number that this look learned from the shard's own file.
    learned: Option<u32>,
    /// Whether an unknown answer is new.
    first: bool,
}

impl Adopted {
    /// The shard `node`, with its file opened and nothing else known of it.
    fn at(workdir: &Path, node: NodeId) -> Adopted {
        let path = own_file_path(workdir, node);
        Adopted {
            node,
            pid: None,
            page: None,
            own: Own::open(&path),
            path,
            since: None,
            stop: None,
            told: false,
        }
    }

    /// The shard of `record`.
    fn of(workdir: &Path, host: Ipv4Addr, record: &LaunchIntent) -> Adopted {
        let probe = SocketAddr::from((host, record.probe_port));
        Adopted {
            pid: record.pid,
            page: Some((probe, record.cookie)),
            ..Adopted::at(workdir, record.node)
        }
    }

    /// Whether the shard runs. ONLY A CERTAIN WORD SAYS "ENDED" (ruling PH52): the lock of its file is free; or the file is
    /// gone or shut, and the system says that no process of the shard program `exe` has its number, or that the process
    /// with the number is another one than before; or the file is gone and its record names no number (the file is made
    /// inside the start, so the start never came that far).
    fn judge(&mut self, exe: &str) -> Life {
        if let Own::Shut(_) = self.own {
            self.own = Own::open(&self.path);
        }
        let why = match &self.own {
            Own::Open(file) => match file.try_lock() {
                Ok(()) => return Life::Ended("no process holds its own file".to_owned()),
                Err(TryLockError::WouldBlock) => return Life::Runs,
                Err(TryLockError::Error(e)) => format!("its lock says nothing: {e}"),
            },
            Own::Gone => "its own file is gone".to_owned(),
            Own::Shut(e) => format!("its own file does not open: {e}"),
        };
        let Some(pid) = self.pid else {
            if matches!(self.own, Own::Gone) & self.page.is_some() {
                return Life::Ended("its start never left".to_owned());
            }
            return Life::Unknown { why, since: None };
        };
        match process_of(pid, exe) {
            Process::Gone => Life::Ended(format!(
                "{why}, and no process of {exe} has its number {pid}"
            )),
            Process::Since(since) if self.since.is_some_and(|known| known != since) => Life::Ended(
                format!("{why}, and its number {pid} is the number of another process now"),
            ),
            Process::Since(since) => Life::Unknown {
                why: format!("{why}, and a process of {exe} has its number {pid}"),
                since: Some(since),
            },
            Process::Unsaid => Life::Unknown {
                why: format!("{why}, and the system does not say who has its number {pid}"),
                since: None,
            },
        }
    }

    /// One look: judge the shard, learn its number, and send the signal that is due.
    ///
    /// A signal goes only to a process that is certainly this shard at this look: its lock is held; or the process with its
    /// number is the one that its page has named. `may_ask`: the page may be asked now, which can take [`PAGE_TIMEOUT`].
    /// The start of the process is read BEFORE the question: the page answers for a shard that runs, so the process that
    /// had the number before the question is that shard. What a shard with no file writes cannot be read, so it has the
    /// long time.
    ///
    /// The second word of the result: whether the page was asked.
    fn look(&mut self, may_ask: bool, exe: &str, times: StopTimes) -> (Look, bool) {
        let life = self.judge(exe);
        let said = match &self.own {
            Own::Open(file) => Said::read(file).ok(),
            Own::Gone | Own::Shut(_) => None,
        };
        let mut learned = None;
        if self.pid.is_none() {
            learned = said.and_then(|said| said.pid);
            self.pid = learned;
        }
        let mut asked = false;
        if let (Life::Unknown { since, .. }, Some(_), None, true) =
            (&life, &self.stop, self.since, may_ask)
            && let (Some(_), Some((page, cookie))) = (since, self.page)
        {
            asked = true;
            let answer = crate::admin_get_body(page, "/whoami", Some(PAGE_TIMEOUT));
            self.since = since.filter(|_| answer == Some(cookie.to_env_string()));
        }
        let certain = match &life {
            Life::Runs => true,
            Life::Unknown { since, .. } => since.is_some() & (*since == self.since),
            Life::Ended(_) => false,
        };
        if let (Some(stop), Some(pid), true) = (&mut self.stop, self.pid, certain) {
            let closing = said.is_none_or(|said| said.closing);
            stop.press(pid, Instant::now(), closing, times);
        }
        let unknown = matches!(life, Life::Unknown { .. });
        let look = Look {
            node: self.node,
            life,
            learned,
            first: unknown & !std::mem::replace(&mut self.told, unknown),
        };
        (look, asked)
    }
}

/// The shards of this launcher's folder that another process started, by their node.
#[derive(Default)]
struct Others {
    shards: BTreeMap<NodeId, Adopted>,
    /// The shard whose page was asked last. The next pass begins after it, so each silent page is asked in its turn.
    asked: Option<NodeId>,
}

impl Others {
    /// Look at each shard once. ★ A page is asked only while less than [`PAGE_TIMEOUT`] of this pass is used, so a pass takes
    /// at most two such times, however many shards hang with no file.
    ///
    /// **Example.** Two hundred moons lost their shards' files, and all their pages hang. A player who flies into the next
    /// star system waits at most one second longer for its shard.
    fn pass(&mut self, exe: &str, times: StopTimes) -> Vec<Look> {
        let begin = Instant::now();
        let mut nodes: Vec<NodeId> = self.shards.keys().copied().collect();
        let after = self.asked;
        let next = nodes.partition_point(|node| after.is_some_and(|last| *node <= last));
        nodes.rotate_left(next);
        nodes
            .into_iter()
            .filter_map(|node| self.look(node, begin.elapsed() < PAGE_TIMEOUT, exe, times))
            .collect()
    }

    /// Look at the shard `node`, if it is one of these. A shard that ended leaves the set.
    fn look(&mut self, node: NodeId, may_ask: bool, exe: &str, times: StopTimes) -> Option<Look> {
        let (look, asked) = self.shards.get_mut(&node)?.look(may_ask, exe, times);
        if asked {
            self.asked = Some(node);
        }
        if let Life::Ended(_) = look.life {
            self.shards.remove(&node);
        }
        Some(look)
    }
}

/// A shard that this process started.
struct Started {
    child: Child,
    /// This process's own handle of the shard's file: the word "closing" is read through it, also where the name is gone.
    file: File,
    since: Instant,
    stop: Option<Stop>,
}

/// The launcher's thread: the one place that starts, asks and signals a process.
struct Hands {
    tuning: ProcSpawnTuning,
    words: Sender<LaunchWord>,
    children: BTreeMap<NodeId, Started>,
    survivors: Others,
}

impl Hands {
    /// Obey the orders in their order, and look at the shards at each cadence, until no more order can come.
    fn work(mut self, orders: &Receiver<Order>) {
        let mut children_at = Instant::now();
        let mut survivors_at = children_at;
        loop {
            let now = Instant::now();
            if now >= children_at {
                self.look_at_children(now);
                children_at = now + CHILD_LOOK;
            }
            if now >= survivors_at {
                for look in self.survivors.pass(self.tuning.exe, self.tuning.stop) {
                    self.tell(look);
                }
                // From the end of the pass: the orders have at least this time between two of them.
                survivors_at = Instant::now() + SURVIVOR_LOOK;
            }
            let wait = children_at
                .min(survivors_at)
                .saturating_duration_since(Instant::now());
            match orders.recv_timeout(wait) {
                Ok(order) => self.obey(order),
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }
    }

    /// Say a word to the tick. Where the orchestrator ends, nobody hears it.
    fn say(&self, word: LaunchWord) {
        let _ = self.words.send(word);
    }

    fn ended(&self, node: NodeId, reason: String) {
        self.say(LaunchWord::Ended { node, reason });
    }

    fn obey(&mut self, order: Order) {
        match order {
            Order::Start(spec) => match self.start(&spec) {
                Ok(started) => {
                    let pid = started.child.id();
                    self.children.insert(spec.node, started);
                    self.say(LaunchWord::Runs {
                        node: spec.node,
                        pid,
                    });
                }
                Err(reason) => self.ended(spec.node, reason),
            },
            Order::Stop(node) => self.stop(node),
            Order::Watch(shard) => {
                self.survivors.shards.insert(shard.node, *shard);
            }
            Order::Forget(node) => self.forget(node),
        }
    }

    /// ★ The files of a node with no record go (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-7). ★ Not where a process
    /// holds its own file: it is the file of a shard that runs, which no record of this life names, and it is the only thing
    /// that names that shard.
    ///
    /// The own file goes LAST. It names the shard, so an orchestrator that dies in the middle gives the same order again at its
    /// next start, and each step changes nothing where it was done before.
    ///
    /// **Example.** The last player leaves a planet, and its computer closes and ends. Its outbox, its boot counter and its own
    /// file go, and its log stays.
    fn forget(&self, node: NodeId) {
        let own = own_file_path(&self.tuning.workdir, node);
        if may_run(&File::open(&own)) {
            tracing::error!(
                node = node.0,
                file = %own.display(),
                "THE LAUNCHER keeps the files of a node with no record: a running shard holds its own file, or that file does \
                 not open"
            );
            return;
        }
        self.clear_outbox(node);
        self.clear_boot_counter(node);
        self.clear_old_logs(node);
        remove(&own);
    }

    /// The outbox of the ended shard `node` goes where no message is left in it. One that the shard did not finish to make
    /// ([`vd_io_prod::store::unfinished`]) never held any.
    fn clear_outbox(&self, node: NodeId) {
        let outbox = self.outbox(node);
        remove(&vd_io_prod::store::unfinished(&outbox));
        match vd_io_prod::outbox::messages_left(&outbox) {
            Ok(0) => remove(&outbox),
            Ok(left) => tracing::warn!(
                node = node.0,
                left,
                file = %outbox.display(),
                "THE LAUNCHER keeps the outbox of an ended shard beside its log: these messages never arrived, and nobody \
                 sends them any more"
            ),
            Err(error) => tracing::warn!(
                node = node.0,
                file = %outbox.display(),
                %error,
                "THE LAUNCHER keeps the outbox of an ended shard beside its log: it does not open"
            ),
        }
    }

    fn outbox(&self, node: NodeId) -> PathBuf {
        crate::node_outbox_path(&self.tuning.workdir, node).into()
    }

    /// The boot counter of the ended shard `node` goes with its folder. A launcher with no boot volume gives no shard one.
    fn clear_boot_counter(&self, node: NodeId) {
        let Some((_, folder)) = crate::child_boot_state_dir(&self.tuning.anchors, node) else {
            return;
        };
        let folder = Path::new(&folder);
        let counter = folder.join(crate::BOOT_COUNTER_NAME);
        let gone = vd_io_prod::boot::BootCounter::remove(&counter)
            .and_then(|()| std::fs::remove_dir(folder));
        tell_of_a_file_that_stays(folder, gone);
    }

    /// `node` ended: of the logs of the ended shards, the [`ProcSpawnTuning::logs_kept`] with the newest last words stay, and
    /// an older one goes with the outbox that stayed beside it. The numbers do not say which one is new: a shard that ran for
    /// a month has a low one. At most as many go at one time as stay, so a folder full of old logs holds no start back.
    fn clear_old_logs(&self, node: NodeId) {
        let (mut logs, mut runs) = (Vec::new(), BTreeSet::new());
        // A folder that does not open names nothing, and the next end reads it again.
        let entries = std::fs::read_dir(&self.tuning.workdir).into_iter();
        for entry in entries.flatten().flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            runs.extend(node_of_own_file(&name).filter(|own| *own != node));
            let said = entry.metadata().and_then(|file| file.modified()).ok();
            logs.extend(said.zip(node_of_log(&name)));
        }
        runs.extend(self.children.keys().chain(self.survivors.shards.keys()));
        logs.retain(|(_, ended)| !runs.contains(ended));
        logs.sort_unstable();
        let kept = self.tuning.logs_kept;
        let old = logs.len().saturating_sub(kept).min(kept.max(1));
        for (_, ended) in &logs[..old] {
            remove(&self.outbox(*ended));
            remove(&realm_log_path(&self.tuning.workdir, *ended));
        }
    }

    /// Start a shard: its own file is opened and LOCKED, and the shard gets the same open file as its standard input.
    ///
    /// ★ F8-16c (rule B-7): a number is started once in a world, so an outbox under it is of an older world, whose shard ended.
    /// It goes. (An outbox names its world, and the shard of another one refuses to boot on it.)
    fn start(&self, spec: &LaunchSpec) -> Result<Started, String> {
        let workdir = &self.tuning.workdir;
        let exe = crate::sibling_binary(self.tuning.exe)?;
        std::fs::create_dir_all(workdir)
            .map_err(|e| format!("realm workdir {}: {e}", workdir.display()))?;
        let path = own_file_path(workdir, spec.node);
        let refused = |e: std::io::Error| format!("the shard's own file {}: {e}", path.display());
        // Not truncated before the lock is ours: the file of a shard that runs is that shard's.
        let file = OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(refused)?;
        match file.try_lock() {
            Ok(()) => {}
            Err(TryLockError::WouldBlock) => {
                return Err(format!(
                    "a running process holds {}: a shard of an earlier cluster still runs under this id \
                     (`vd-devcluster down` stops it)",
                    path.display()
                ));
            }
            Err(TryLockError::Error(e)) => return Err(refused(e)),
        }
        file.set_len(0).map_err(refused)?;
        remove(&self.outbox(spec.node));
        let own = file.try_clone().map_err(refused)?;
        let log_path = realm_log_path(workdir, spec.node);
        let log = File::create(&log_path)
            .map_err(|e| format!("realm log {}: {e}", log_path.display()))?;
        let node_env = child_env(&self.tuning, spec);
        let child =
            crate::spawn_node_grouped(&exe, &self.tuning.anchors, &node_env, Stdio::from(own), log)
                .map_err(|e| format!("spawn realm {}: {e}", spec.node.0))?;
        Ok(Started {
            child,
            file,
            since: Instant::now(),
            stop: None,
        })
    }

    /// A stop: the soft signal goes now, and the looks do the rest. A second order for a node changes nothing.
    fn stop(&mut self, node: NodeId) {
        let now = Instant::now();
        if let Some(started) = self.children.get_mut(&node) {
            let _ = started.stop.get_or_insert_default();
            self.look_at_child(node, now);
        } else if let Some(shard) = self.survivors.shards.get_mut(&node) {
            let _ = shard.stop.get_or_insert_default();
            // An order asks no page: the next passes do.
            let look = self
                .survivors
                .look(node, false, self.tuning.exe, self.tuning.stop);
            look.into_iter().for_each(|look| self.tell(look));
        } else {
            // Its end was said before the stop came. Each stop gets a word all the same.
            self.ended(node, "no process of it runs".to_owned());
        }
    }

    fn look_at_children(&mut self, now: Instant) {
        let nodes: Vec<NodeId> = self.children.keys().copied().collect();
        for node in nodes {
            self.look_at_child(node, now);
        }
    }

    /// Ask one child of this process (a real non-blocking `waitpid`, which also takes its corpse away).
    ///
    /// The number of a child is safe to signal: the system gives it to no other program before this thread has read the
    /// child's end.
    fn look_at_child(&mut self, node: NodeId, now: Instant) {
        let Some(started) = self.children.get_mut(&node) else {
            return;
        };
        let end = match started.child.try_wait() {
            Ok(None) => {
                if let Some(stop) = &mut started.stop {
                    // What cannot be read is taken as "closing": the shard has the long time.
                    let said = Said::read(&started.file).ok();
                    let closing = said.is_none_or(|said| said.closing);
                    stop.press(started.child.id(), now, closing, self.tuning.stop);
                }
                return;
            }
            Ok(Some(status)) => format!(
                "its process ended after {:.1?} ({status})",
                started.since.elapsed()
            ),
            // The system knows no such child any more: its end was read already.
            Err(e) => format!("its process is no child of the launcher any more ({e})"),
        };
        self.children.remove(&node);
        let log = realm_log_path(&self.tuning.workdir, node);
        self.ended(
            node,
            format!("{end}; its own words are in {}", log.display()),
        );
    }

    /// Say what one look at a shard of an earlier orchestrator gave.
    fn tell(&self, look: Look) {
        let node = look.node;
        if let Some(pid) = look.learned {
            self.say(LaunchWord::Runs { node, pid });
        }
        match look.life {
            Life::Unknown { why, .. } if look.first => tracing::warn!(
                node = node.0,
                %why,
                "THE LAUNCHER cannot tell whether a shard of an earlier orchestrator runs; it counts as running"
            ),
            Life::Runs | Life::Unknown { .. } => {}
            Life::Ended(reason) => self.ended(node, reason),
        }
    }
}

/// Take a file away. A file that is not there is what the caller wants.
fn remove(path: &Path) {
    tell_of_a_file_that_stays(path, std::fs::remove_file(path));
}

/// `gone` is the answer to the delete of `path`. One that was not there is gone too.
fn tell_of_a_file_that_stays(path: &Path, gone: std::io::Result<()>) {
    match gone {
        Err(error) if error.kind() != ErrorKind::NotFound => {
            tracing::warn!(file = %path.display(), %error, "THE LAUNCHER cannot delete a file of an ended shard");
        }
        _ => {}
    }
}

/// The log of the shard `node`: its standard output and error.
#[must_use]
pub fn realm_log_path(workdir: &Path, node: NodeId) -> PathBuf {
    workdir.join(format!("realm-{}.log", node.0))
}

/// The shard whose log has this name, or `None` where the name is another one's.
fn node_of_log(name: &str) -> Option<NodeId> {
    let number = name.strip_prefix("realm-")?.strip_suffix(".log")?;
    number.parse().ok().map(NodeId)
}

/// What [`stop_every_shard`] found and left.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stopped {
    /// How many shards the records name, also those whose record cannot be read.
    pub recorded: usize,
    /// Each node whose record cannot be read. Its own file alone says whether it runs.
    pub unread: Vec<NodeId>,
    /// Each running shard that no record names.
    pub strangers: Vec<NodeId>,
    /// Each node whose end is not certain after the times of a stop, with its number where one is known.
    pub left: Vec<(NodeId, Option<u32>)>,
}

/// ★ STOP EVERY SHARD OF A CLUSTER AND WAIT FOR THE ENDS, for a program that is not the launcher (F8-14b; the step 1 plan's
/// §3.116 item 8): the cluster tool after its orchestrator ended, and an orchestrator that is about to delete a store of
/// another world. `copies` are the launch rows of each store of the cluster, the launch ledger's first: where two hold a
/// record of one node, the first one that can be read counts. A shard that runs from `workdir` and that no row names is
/// stopped too: its own file names it.
///
/// The rule is the launcher's own: a shard is judged by its lock, and a shard that closes its store is left alone until it
/// has closed it.
///
/// **Example.** `vd-devcluster down` on a cluster whose home planet runs: the planet's computer closes its store in 11
/// seconds, and the next cluster of the slot opens it at once. Before, the tool killed it, and the next start repaired the
/// store for 14 minutes.
#[must_use]
pub fn stop_every_shard(
    workdir: &Path,
    host: Ipv4Addr,
    exe: &str,
    copies: &[RefusedRows],
    times: StopTimes,
) -> Stopped {
    let mut records: BTreeMap<NodeId, Option<LaunchIntent>> = BTreeMap::new();
    for (key, row) in copies.iter().flatten() {
        let Some(node) = rlm_launch_node(key) else {
            continue; // no key of this family that any build writes
        };
        let known = records.entry(node).or_default();
        if known.is_none() {
            *known = postcard::from_bytes(row).ok();
        }
    }
    let running = running_shards(workdir).into_iter().map(|(node, _)| node);
    let strangers: Vec<NodeId> = running.filter(|node| !records.contains_key(node)).collect();
    let recorded = records.iter().map(|(node, record)| match record {
        Some(record) => Adopted::of(workdir, host, record),
        None => Adopted::at(workdir, *node),
    });
    let unnamed = strangers.iter().map(|node| Adopted::at(workdir, *node));
    let mut others = Others::default();
    for shard in recorded.chain(unnamed) {
        let stop = Some(Stop::default());
        others.shards.insert(shard.node, Adopted { stop, ..shard });
    }
    // The hard signal itself has one more first time to end the process.
    let until = Instant::now() + times.answer + times.close + times.answer;
    loop {
        let _ = others.pass(exe, times);
        if others.shards.is_empty() | (Instant::now() >= until) {
            break;
        }
        std::thread::sleep(CHILD_LOOK);
    }
    let unread = records.iter().filter(|(_, record)| record.is_none());
    Stopped {
        recorded: records.len(),
        unread: unread.map(|(node, _)| *node).collect(),
        strangers,
        left: others
            .shards
            .values()
            .map(|shard| (shard.node, shard.pid))
            .collect(),
    }
}

/// The per-realm env the child shard reads at boot, merged OVER [`ProcSpawnTuning::anchors`]. The
/// profile is DERIVED by the child from `VD_OWN_COORD` (HR3 — 5a's `profile_for(own_coord.profile_kind)`);
/// `VD_INCARNATION_COOKIE`/`VD_PROBE_ADDR` arm the `/whoami` identity echo.
///
/// ★ `VD_REALM_KIND`/`VD_REALM_SEED` ARE A LOSSY COPY OF THE LEAF, and since 2026-09-01 the child
/// reads the LEAF instead. Both are still sent, for a child that predates the change and for a
/// hand-launched shard that states no lineage.
///
/// They cannot disagree with the coord, because they are MADE from it — one line below. But the
/// copy is narrower than the original: a realm name is up to 128 bits and that seed is 64, so a
/// built realm's identity did not survive the round trip. The word list refused "ship" outright,
/// which hid the narrowing behind a louder refusal.
fn child_env(tuning: &ProcSpawnTuning, spec: &LaunchSpec) -> Vec<(&'static str, String)> {
    let realm = spec.coord.lowered();
    // The child's outbox lives beside its log in the realm workdir; under a dev slot that is
    // `$TMPDIR`, which the outbox guard refuses unless the ORCHESTRATOR itself runs on the dev
    // store escape — the one fact that says "this cluster is a throwaway".
    let dev_escape = tuning
        .anchors
        .iter()
        .any(|(k, v)| (*k == "VD_STORE_EPHEMERAL_OK") & (v == "1"));
    let mut env = vec![
        ("VD_NODE_ID", spec.node.0.to_string()),
        ("VD_BIND", spec.addr.to_string()),
        ("VD_PROBE_ADDR", spec.probe.to_string()),
        ("VD_OWN_COORD", spec.coord.path().to_env_string()),
        ("VD_INCARNATION_COOKIE", spec.cookie.to_env_string()),
        ("VD_REALM_KIND", crate::realm_kind_token(realm).to_string()),
        ("VD_REALM_SEED", crate::realm_seed_of(realm).to_string()),
        // RLM 5d: the ancestor-closure peer book (∪ anchors) the kernel computed — the child dials its
        // parent chain up to root without DNS. `book` is the ONE VD_PEERS formatter (DRY, reused).
        ("VD_PEERS", crate::book(&spec.peers)),
        // THE DURABLE OUTBOX (slice 4): one file per spawned shard, beside its log in the realm
        // workdir. The guard's facts (durable root / dev escape) ride the spawn anchors.
        (
            "VD_OUTBOX_PATH",
            crate::node_outbox_path(&tuning.workdir, spec.node),
        ),
        // ★ F8-14b: "your standard input is your own file" ([`crate::launched`]).
        (LAUNCHED_KEY, "1".to_owned()),
    ];
    if dev_escape {
        env.push(("VD_OUTBOX_EPHEMERAL_OK", "1".to_owned()));
    }
    // Its own boot counter, under the launcher's boot volume (the cloud shape; see the anchor keys).
    env.extend(crate::child_boot_state_dir(&tuning.anchors, spec.node));
    env
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The signals of a stop over its looks, one each 100 ms: `closes_at` is when the shard says that it closes.
    fn signals(closes_at: Option<u64>, until_ms: u64) -> Vec<(u64, Signal)> {
        let start = Instant::now();
        let mut stop = Stop::default();
        (0..=until_ms / 100)
            .map(|look| look * 100)
            .filter_map(|ms| {
                let closing = closes_at.is_some_and(|at| ms >= at);
                let now = start + Duration::from_millis(ms);
                let signal = stop.due(now, closing, StopTimes::default())?;
                stop.sent(now, signal);
                Some((ms, signal))
            })
            .collect()
    }

    /// ★ F8-14b: the two times of a stop. A shard that says nothing gets the hard signal 3 s after the soft one, and again
    /// each 3 s. A shard that says at 0.2 s, or at its last look, that it closes gets it 30 s after that word.
    #[test]
    fn a_stop_waits_for_a_shard_that_closes_and_ends_one_that_hangs() {
        assert_eq!(
            [
                signals(None, 6_100),
                signals(Some(200), 30_300),
                signals(Some(3_000), 32_900),
            ],
            [
                vec![
                    (0, Signal::Term),
                    (3_000, Signal::Kill),
                    (6_000, Signal::Kill)
                ],
                vec![(0, Signal::Term), (30_200, Signal::Kill)],
                vec![(0, Signal::Term)],
            ]
        );
    }

    /// ★ A signal that did not go is due again, and it does not count: the hard one comes 3 s after the soft one LEFT.
    #[test]
    fn a_signal_that_did_not_go_stays_due() {
        let start = Instant::now();
        let mut stop = Stop::default();
        let mut due = |ms: u64, goes: bool| {
            let now = start + Duration::from_millis(ms);
            let signal = stop.due(now, false, StopTimes::default());
            if let (Some(signal), true) = (signal, goes) {
                stop.sent(now, signal);
            }
            signal
        };
        assert_eq!(
            [
                due(0, false),
                due(1_000, true),
                due(3_900, true),
                due(4_000, false),
                due(4_100, true),
                due(4_200, true),
            ],
            [
                Some(Signal::Term),
                Some(Signal::Term),
                None,
                Some(Signal::Kill),
                Some(Signal::Kill),
                None,
            ]
        );
    }

    /// A shard with no file and the number of this test's own process, whose start `since` was learned. The second word: the
    /// name of this test's program.
    fn shard_with_my_number(node: u64, since: Option<u64>) -> (Adopted, String) {
        let program = std::env::current_exe().expect("this program");
        let name = program.file_name().expect("its name").to_string_lossy();
        let shard = Adopted {
            pid: Some(std::process::id()),
            since,
            ..Adopted::at(Path::new("/no/such/folder"), NodeId(node))
        };
        (shard, name.into_owned())
    }

    /// ★ A number that another process has now is no shard's number any more (the step 1 plan's §3.116 item 8): the same start
    /// is the same process, and another start says that the shard ended.
    ///
    /// **Example.** The home planet's shard lost its file and crashed, and a moon's shard got its number. The planet gets a
    /// new shard, and no signal for the planet's shard reaches the moon's.
    #[test]
    fn a_later_process_with_the_number_of_a_shard_is_not_that_shard() {
        let me = std::process::id();
        let (_, name) = shard_with_my_number(1_000, None);
        let Process::Since(mine) = process_of(me, &name) else {
            panic!("the system names this program {name}");
        };
        let judge = |since: Option<u64>, program: &str| {
            let (mut shard, _) = shard_with_my_number(1_000, since);
            shard.judge(program)
        };
        let runs = || Life::Unknown {
            why: format!("its own file is gone, and a process of {name} has its number {me}"),
            since: Some(mine),
        };
        let ended = |why: String| Life::Ended(format!("its own file is gone, and {why}"));
        assert_eq!(
            [
                judge(None, &name),
                judge(Some(mine), &name),
                judge(Some(mine + 1), &name),
                judge(Some(mine), "vd-shard"),
            ],
            [
                runs(),
                runs(),
                ended(format!(
                    "its number {me} is the number of another process now"
                )),
                ended(format!("no process of vd-shard has its number {me}")),
            ]
        );
    }

    /// ★ One pass over the shards of an earlier orchestrator asks silent pages for [`PAGE_TIMEOUT`] and no longer, however many
    /// there are, and each page is asked in its turn. A question that no page answers sends no signal.
    ///
    /// **Example.** The files of six star systems' shards are gone, and all six hang. A player who flies to a seventh one
    /// waits at most a second longer for its shard.
    #[test]
    fn a_pass_asks_silent_pages_for_a_bounded_time_and_each_one_in_its_turn() {
        // Nobody reads these doors: the system takes the connection and the question, and no answer comes.
        let doors: Vec<std::net::TcpListener> = (0..6)
            .map(|_| std::net::TcpListener::bind("127.0.0.1:0").expect("a page"))
            .collect();
        let mut others = Others::default();
        let mut program = String::new();
        for (node, door) in (1_000..).zip(&doors) {
            let (shard, name) = shard_with_my_number(node, None);
            program = name;
            let page = door.local_addr().expect("its address");
            let shard = Adopted {
                page: Some((page, IncarnationCookie(7))),
                stop: Some(Stop::default()),
                ..shard
            };
            others.shards.insert(shard.node, shard);
            door.set_nonblocking(true).expect("a door that never waits");
        }
        let asked = || -> Vec<usize> {
            let calls =
                |door: &std::net::TcpListener| std::iter::from_fn(|| door.accept().ok()).count();
            doors.iter().map(calls).collect()
        };
        let looks = others.pass(&program, StopTimes::default());
        let first = asked();
        for _ in 0..5 {
            let _ = others.pass(&program, StopTimes::default());
        }
        let each: Vec<usize> = first.iter().zip(asked()).map(|(a, b)| a + b).collect();
        // Two at most: the time of a pass is read before each question.
        let in_one_pass: usize = first.iter().sum();
        assert_eq!(
            (
                looks.len(),
                (1..=2).contains(&in_one_pass),
                others.shards.len()
            ),
            (6, true, 6),
            "{in_one_pass} pages asked in one pass"
        );
        assert!(each.iter().all(|calls| *calls >= 1), "{each:?}");
    }

    /// ★ F8-16c (rule B-7): the launcher's folder, with a boot volume beside it. Its shards are played: their files stand, and no
    /// process runs.
    struct Folder {
        base: PathBuf,
        hands: Hands,
        _words: Receiver<LaunchWord>,
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }

    impl Folder {
        fn new(tag: &str, logs_kept: usize) -> Folder {
            let name = format!("vd-ended-files-{tag}-{}", std::process::id());
            let base = std::env::temp_dir().join(name);
            let _ = std::fs::remove_dir_all(&base);
            let workdir = base.join("realm-logs");
            std::fs::create_dir_all(&workdir).expect("a folder");
            let boot = base.join("boot").display().to_string();
            let (words, _words) = channel();
            let tuning = ProcSpawnTuning {
                exe: crate::launched::SHARD_PROGRAM,
                workdir,
                host: Ipv4Addr::LOCALHOST,
                stop: StopTimes::default(),
                logs_kept,
                anchors: vec![("VD_BOOT_STATE_DIR", boot)],
            };
            Folder {
                base,
                hands: Hands {
                    tuning,
                    words,
                    children: BTreeMap::new(),
                    survivors: Others::default(),
                },
                _words,
            }
        }

        fn own_file(&self, node: u64) -> PathBuf {
            own_file_path(&self.hands.tuning.workdir, NodeId(node))
        }

        fn log(&self, node: u64) -> PathBuf {
            realm_log_path(&self.hands.tuning.workdir, NodeId(node))
        }

        fn outbox(&self, node: u64) -> PathBuf {
            crate::node_outbox_path(&self.hands.tuning.workdir, NodeId(node)).into()
        }

        fn boot_folder(&self, node: u64) -> PathBuf {
            let state = crate::child_boot_state_dir(&self.hands.tuning.anchors, NodeId(node));
            state.expect("a boot volume").1.into()
        }

        /// The log of the shard `node`, whose last word came at the second `at`.
        fn says(&self, node: u64, at: u64) {
            let log = File::create(self.log(node)).expect("a log");
            log.set_modified(UNIX_EPOCH + Duration::from_secs(at))
                .expect("its time");
        }

        /// The five files of the shard `node`, whose last word came at the second `at`, and its outbox, which is open.
        fn shard(&self, node: u64, at: u64) -> vd_io_prod::outbox::NodeOutbox {
            self.says(node, at);
            std::fs::write(self.own_file(node), "7\n").expect("its own file");
            let counter = self.boot_folder(node).join(crate::BOOT_COUNTER_NAME);
            let _ = vd_io_prod::boot::BootCounter::increment_on_boot(&counter, 1).expect("a boot");
            let vars = [
                ("VD_OUTBOX_PATH", self.outbox(node).display().to_string()),
                ("VD_OUTBOX_EPHEMERAL_OK", "1".to_owned()),
            ];
            let env = vars.map(|(key, value)| (key.to_owned(), value)).into();
            crate::open_node_outbox(&vd_io_prod::runtime::EnvConfig::new(env))
                .expect("an outbox")
                .expect("its path is named")
        }

        /// Whether the shard's own file, its boot folder, its outbox and its log stand.
        fn stands(&self, node: u64) -> [bool; 4] {
            let files = [
                self.own_file(node),
                self.boot_folder(node),
                self.outbox(node),
                self.log(node),
            ];
            files.map(|file| file.exists())
        }

        /// Which of `nodes` have a log.
        fn logs(&self, nodes: impl IntoIterator<Item = u64>) -> Vec<u64> {
            let mut left: Vec<u64> = nodes.into_iter().collect();
            left.retain(|node| self.log(*node).exists());
            left
        }
    }

    /// ★ G-ENDED-FILES 1 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-7; written before its run): nothing but the log of
    /// an ended shard stays. Required, exact, of its own file, its boot folder, its outbox and its log: all four stand while it
    /// runs, and the log alone behind the order to forget it. A launcher that died in the middle of that order does it again at
    /// its next start, and a node that never had a file loses none. Half an outbox, which a shard that was stopped within its
    /// boot can leave, goes too.
    ///
    /// PREDICTED on the text before the rule: FAILS, because the boot folder and the outbox stay.
    ///
    /// **Example.** 50 ships with their computers start and stop each hour. After a month the launcher's folder holds the newest
    /// 200 logs. Before, it held 36 000 logs and 36 000 outboxes.
    #[test]
    fn g_ended_files_1_nothing_but_the_log_of_an_ended_shard_stays() {
        let folder = Folder::new("one", 3);
        drop(folder.shard(1_000, 1));
        drop(folder.shard(1_001, 2));
        let runs = folder.stands(1_000);
        std::fs::write(vd_io_prod::store::unfinished(&folder.outbox(1_000)), "half").expect("half");
        // The launcher died behind the first two files of this one.
        let counter = folder.boot_folder(1_001).join(crate::BOOT_COUNTER_NAME);
        for gone in [folder.outbox(1_001), counter] {
            std::fs::remove_file(gone).expect("a file of the shard");
        }
        for node in [1_000, 1_001, 1_000, 1_002] {
            folder.hands.forget(NodeId(node));
        }
        let files = std::fs::read_dir(&folder.hands.tuning.workdir).expect("the folder");
        assert_eq!(
            (
                [
                    runs,
                    folder.stands(1_000),
                    folder.stands(1_001),
                    folder.stands(1_002)
                ],
                files.count()
            ),
            (
                [
                    [true; 4],
                    [false, false, false, true],
                    [false, false, false, true],
                    [false; 4]
                ],
                2
            ),
            "[G-ENDED-FILES 1] (the shard runs; it ended; the launcher died in the middle; no shard), and the files that stay"
        );
    }

    /// ★ G-ENDED-FILES 2 (rule B-7): an outbox that still holds a message stays beside the log, because it shows what the shard
    /// owed when it crashed. It goes with that log. An outbox that a process holds open, so that nobody can read it, stays too.
    ///
    /// PREDICTED on the text before the rule: FAILS (the boot folders stay, and the outboxes stay for good).
    ///
    /// **Example.** A freighter's computer crashes in the tick in which it sends a crate to System 7. Its outbox stays with the
    /// crate's message in it, for as long as its log stays.
    #[cfg(feature = "store-test-hooks")]
    #[test]
    fn g_ended_files_2_an_outbox_with_a_message_goes_with_its_log() {
        let folder = Folder::new("two", 2);
        let mut owes = folder.shard(1_000, 1);
        let saga = vd_sim::io::MsgClass::Saga;
        let _ = owes.seed_reliable_row(NodeId(1_000), NodeId(3), saga, 1, 0, b"a crate");
        drop(owes);
        let open = folder.shard(1_001, 2);
        let mut seen = Vec::new();
        for node in [1_000, 1_001] {
            folder.hands.forget(NodeId(node));
            seen.push(folder.stands(node));
        }
        drop(open);
        for (node, at) in [(1_002, 3), (1_003, 4)] {
            drop(folder.shard(node, at));
            folder.hands.forget(NodeId(node));
            seen.extend([folder.stands(1_000), folder.stands(1_001)]);
        }
        let log_and_outbox = [false, false, true, true];
        assert_eq!(
            seen,
            [
                log_and_outbox,
                log_and_outbox,
                [false; 4],
                log_and_outbox,
                [false; 4],
                [false; 4],
            ],
            "[G-ENDED-FILES 2] (with a message; held open; both behind a third end; both behind a fourth)"
        );
    }

    /// ★ G-ENDED-FILES 3 (rule B-7): the logs of the shards that ended last stay, whatever their numbers are, and the log of a
    /// shard that runs always does: by its own file; as a shard of an earlier orchestrator whose file is gone; as a child of
    /// this one whose file is gone. Where a folder holds many old logs, at most as many go at one end as stay, so no start waits
    /// for them.
    ///
    /// PREDICTED on the text before the rule: FAILS (each log stays).
    ///
    /// **Example.** The home planet's computer runs for a month and crashes. Its number is the lowest of all, and its log is the
    /// one that somebody wants to read.
    #[test]
    fn g_ended_files_3_the_newest_logs_stay_and_the_logs_of_running_shards() {
        let mut folder = Folder::new("three", 3);
        for (node, at) in [(1_007, 0), (1_008, 0), (1_009, 0)] {
            drop(folder.shard(node, at));
        }
        let runs = File::open(folder.own_file(1_007)).expect("its own file");
        runs.try_lock().expect("the shard holds its own file");
        for node in [1_008, 1_009] {
            std::fs::remove_file(folder.own_file(node)).expect("a hand deletes the file");
        }
        let survivor = Adopted::at(&folder.hands.tuning.workdir, NodeId(1_008));
        let _ = folder
            .hands
            .survivors
            .shards
            .insert(NodeId(1_008), survivor);
        let child = std::process::Command::new("sleep").arg("60").spawn();
        let started = Started {
            child: child.expect("a child process"),
            file: File::open(folder.log(1_009)).expect("an open file"),
            since: Instant::now(),
            stop: None,
        };
        let _ = folder.hands.children.insert(NodeId(1_009), started);
        for (node, at) in (1_001..=1_006).zip(1..).chain([(1_000, 7)]) {
            drop(folder.shard(node, at));
            folder.hands.forget(NodeId(node));
        }
        let stay = folder.logs(1_000..=1_009);
        // The logs of an older build, which left no own file.
        (1_100..1_110).for_each(|node| folder.says(node, 100 + node));
        let heap = [(); 5].map(|()| {
            folder.hands.forget(NodeId(1_200));
            folder.logs(1_000..=1_200).len() - 3 // the three that run
        });
        let mut child = folder.hands.children.remove(&NodeId(1_009)).expect("it");
        child.child.kill().expect("its end");
        let _ = child.child.wait();
        assert_eq!(
            (stay, heap),
            (
                vec![1_000, 1_005, 1_006, 1_007, 1_008, 1_009],
                [10, 7, 4, 3, 3]
            ),
            "[G-ENDED-FILES 3] (the logs behind seven ends; the count behind each further end over ten older ones)"
        );
    }

    /// ★ G-ENDED-FILES 5 (rule B-7; 4 is in the process test G-SURVIVOR-LOCK): the launcher touches no other name. Required: where
    /// no log is kept, the one of the ended shard goes, and each other file of the folder stands.
    ///
    /// **Example.** Somebody copies the log of a crashed computer to `realm-1001.log.old` before they read it. The copy stays.
    #[test]
    fn g_ended_files_5_no_other_name_is_touched() {
        let folder = Folder::new("five", 0);
        drop(folder.shard(1_001, 1));
        let others = [
            "realm-x.log",
            "realm-1001.log.old",
            "realm-01002.log",
            "outbox-3.redb",
            "realm-7.redb",
            "notes.txt",
        ]
        .map(|name| folder.hands.tuning.workdir.join(name));
        for other in &others {
            std::fs::write(other, "somebody's").expect("another file");
        }
        for node in [1_001, 1_003] {
            folder.hands.forget(NodeId(node));
        }
        assert_eq!(
            (folder.stands(1_001), others.map(|other| other.exists())),
            ([false; 4], [true; 6]),
            "[G-ENDED-FILES 5] (the ended shard; the other files)"
        );
    }

    /// The defaults are the realm manager's own two times, so its bound for the word counts what the launcher does.
    #[test]
    fn the_times_of_a_stop_are_the_realm_managers() {
        assert_eq!(
            StopTimes::default(),
            StopTimes {
                answer: Duration::from_secs(3),
                close: Duration::from_secs(30),
            }
        );
    }
}
