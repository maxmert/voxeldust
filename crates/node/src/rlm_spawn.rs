//! RLM Step 5b — `SpawnCore`, the DECISION half of the real-process realm spawner.
//!
//! The [`vd_sim::io::RealmSpawner`] contract has two independent halves (spec
//! `scripts/rlm_step5_real_spawner_spec.md` §1.1): a DECISION kernel that owns the F2 monotone ids, the dev bind
//! ports, the durable launch ledger, and the bookkeeping of the launched nodes (this module, Tier-A, vd-node);
//! and a LAUNCH BACKEND that actually forks/execs a `vd-shard` (or, later, admits a k8s pod) and books it
//! into the mesh (Tier-B, vd-bins, slice 5c). The seam between them is [`LaunchBackend`] — an object-safe
//! port so the decision logic is exercised to 100% against a deterministic fake here, and the OS shim
//! carries NO branching worth covering. This is the same DECIDE-vs-EXECUTE split the reconciler already
//! uses ([`crate::rlm_runtime`]) and the same layering fix the spec's §1.2 correction demands: vd-node
//! cannot reach `vd-io-prod`'s `MeshControl`, so peer-booking is delegated THROUGH the backend
//! ([`LaunchBackend::book_peer`]) rather than held as a mesh handle in the kernel.
//!
//! # ★ F8-14b: ORDERS AND WORDS (ruling PH83; the step 1 plan's §3.116 item 3 (a))
//!
//! Nothing here holds the orchestrator's tick. The realm manager gives ORDERS (a start, a stop, a move) and reads
//! WORDS (this process runs, that process ended); no call asks a process or waits for the disk.
//!
//! - AN ORDER IS STAGED. `spawn_realm` gives the node's id at once and stages the node's record; `send_orders`, once at
//!   each tick, makes one commit of all that was staged, and it gives a start to the backend only when the disk has the
//!   commit that holds its record. So the write-ahead rule stands (no process without its record) with one commit a
//!   tick and no wait.
//! - A WORD ENDS A NODE. A launched node keeps its slot from its order until the backend says that its process ended, also
//!   while a stop runs. The slot, the record and the node's places in the indexes go in [`RealmSpawner::take_ended`] and
//!   nowhere else, so [`RealmSpawner::retired`] changes in that one call of a tick.
//!
//! - ★ THE RECORDS STAND ON TWO DISKS (item 8 of the same section): each row of the ledger is also a row of the
//!   orchestrator's own store, in the tick's one commit there. At a boot the two copies become one ([`join_copies`]), so
//!   the loss of one of the two files gives up no shard and gives no id twice. A running shard that no record names (both
//!   files were lost) is a STRANGER: its id is never minted again, and it is never taken for one that ended.
//!
//! **Example.** A player flies into a star system with ten planets. The sweep orders ten starts: ten ids, one commit. At
//! the next tick the disk has the records, and the backend starts the ten computers one after another beside the tick.
//! Before, each start held the tick for a quarter of a second, and each player in the game stood still for the time of
//! the ten.
//!
//! # What 5b owns
//!
//! - **F2 monotone allocation** — every realm gets a fresh `NodeId` from a cursor that only ever advances. A torn-down
//!   (or crashed) id is retired forever, so a stale dead-node latch can never shadow a new incarnation. The cursor is a
//!   DURABLE high-water ([`StoreKey::RlmWater`]) that is on the disk before a process runs under an id of it, and NEVER
//!   re-derived from `max(survivors)` — so even after every survivor's record is deleted, the next mint still lands
//!   strictly above every id that ever ran. The dev bind ports go round their band (★ F8-15b; the step 1 plan's §3.119
//!   item 3 (f)): a shard's two ports come back when its process ended.
//! - **A write-ahead launch ledger** — one durable record per launched node ([`StoreKey::RlmLaunch`]), on the disk
//!   before its process starts, so a rebuilt orchestrator reconstructs EXACTLY the children it started pre-crash
//!   and judges each one with the backend, once.
//!
//! # What 5b does NOT own (deferred, by the slice plan)
//!
//! - The OS process shim (slice 5c).
//! - The ancestor-closure peer set + real host:port addressing across pods (slice 5d).
//! - Rebuilding the reconciler's `LaunchLedger` (node→path) from the recovered records on restart (slice
//!   5e) — 5b delivers and proves the durable node→coord SUBSTRATE ([`SpawnCore::live_slots`]); 5e consumes
//!   it.
//!
//! Coverage: Tier-A — 100% region + branch (HR5). The generic `SpawnCore<B>` is a shim of straight lines over
//! [`SpawnInner`], which is not generic and holds every rule, so its branches are covered once whatever the backend
//! is; the real backend is a separate Tier-B binary.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use serde::{Deserialize, Serialize};

use vd_core::incarnation::IncarnationCookie;
use vd_core::pose::RealmId;
use vd_core::realm_coord::RealmCoord;
use vd_core::realm_path::RealmPath;
use vd_core::{NodeId, UniverseTick};
use vd_sim::io::{Bytes, EndedNode, RealmSpawner, SpawnError, Store, StoreRow};
use vd_wire::seams::directory::DirectoryKey;

use crate::saga_runtime::{encode, rlm_launch_prefix, rlm_launch_store_key, rlm_water_store_key};

/// The operational parameters of the dev-scale allocator — the ONE config struct (no inline magic
/// numbers). Production/5d overrides every field; [`SpawnTuning::dev`] is the single-host loopback default.
#[derive(Clone, Copy)]
pub struct SpawnTuning {
    /// The first `NodeId` the F2 cursor mints. Chosen ABOVE the hand-picked scenario ids so a minted id
    /// never collides with a statically-planted one (same guidance as `MemSpawner::new`'s `first_node`).
    pub first_node: u64,
    /// The first port of the band. Each launched shard gets a pair of ports of it, one for the mesh and one for its
    /// page.
    pub first_port: u16,
    /// RLM 5f-4g: the EXCLUSIVE end of the port band (a `u32` so it can name 65 536, the end of all ports: the `dev()`
    /// default). No pair leaves the band, so a demand cluster stays off the ports of the neighbouring slot (the
    /// launcher sets this from `SlotPorts::spawn_port_end`). ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3
    /// (f)): THE PORTS GO ROUND THE BAND, and a pair comes back when its shard ended. So the band bounds the shards
    /// that run at one time, and not their number over the years. Before, no port ever came back, and a used-up band
    /// started no shard any more.
    pub port_limit: u32,
    /// The dev bind host every port hangs off (loopback). 5d generalizes to real per-pod addresses.
    pub bind_host: Ipv4Addr,
}

impl SpawnTuning {
    /// Base of the dev `NodeId` range — above any scenario's statically-picked ids.
    const DEV_FIRST_NODE: u64 = 1_000;
    /// Base of the dev loopback port range.
    const DEV_FIRST_PORT: u16 = 42_000;

    /// The single-host loopback defaults for local `just run`/tests. `port_limit` is the WHOLE u16 space
    /// (65536), so the raw default is byte-identical to the pre-5f-4g allocator; a demand LAUNCHER passes a
    /// bounded per-slot `port_limit` (`SlotPorts::spawn_port_end`) to keep the band inside its slot.
    #[must_use]
    pub const fn dev() -> SpawnTuning {
        SpawnTuning {
            first_node: Self::DEV_FIRST_NODE,
            first_port: Self::DEV_FIRST_PORT,
            port_limit: u16::MAX as u32 + 1,
            bind_host: Ipv4Addr::LOCALHOST,
        }
    }
}

/// The launch arguments the decision kernel hands the backend for one realm. The backend derives the
/// child's `ShardProfile` from `coord` (its `VD_OWN_COORD` env — same path `shard.rs` already walks in 5a),
/// so no profile is passed separately; `addr` is the kernel-allocated dev bind, `probe` the admin/health
/// bind, and `cookie` the incarnation nonce that the child echoes on its `/whoami` page. All are minted by the kernel
/// and passed IN so the backend carries zero policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchSpec {
    /// The freshly minted id this realm will run under.
    pub node: NodeId,
    /// The realm's full lineage coord (→ the child's `VD_OWN_COORD`).
    pub coord: RealmCoord,
    /// The dev bind address the child listens on and the kernel books into the mesh.
    pub addr: SocketAddr,
    /// The admin/health bind (→ the child's `VD_PROBE_ADDR`).
    pub probe: SocketAddr,
    /// The incarnation nonce (→ the child's `VD_INCARNATION_COOKIE`), in the record on the disk before the process
    /// starts.
    pub cookie: IncarnationCookie,
    /// The child's `VD_PEERS` book (RLM Step 5d): the ANCESTOR CLOSURE — every live shard on `coord`'s
    /// `parent()`-to-root chain — plus the fixed anchors (orchestrator + gateway). Computed when the start leaves by
    /// [`closure_peers`] from the kernel's slots (the ONLY component holding every node's coord AND
    /// addr), so the child can dial its parent chain up to root without DNS. Excludes self/siblings/
    /// descendants (their address comes from the orchestrator after a miss). Rides this INTERNAL spec, NOT the frozen
    /// `RealmSpawner` seam.
    pub peers: Vec<(NodeId, SocketAddr)>,
}

/// ★ F8-14b: what the backend learned about a node that it was told to start or to stop, or that it adopted.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LaunchWord {
    /// The node's process runs under this number.
    Runs { node: NodeId, pid: u32 },
    /// The node's process ended, or never started. Certain: it never runs again. The reason is for the log line.
    Ended { node: NodeId, reason: String },
}

/// ★ F8-14b: the judgement about a node of an earlier life of this orchestrator, made at its boot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Survivor {
    /// Its process still runs, or nothing certain says that it ended.
    Lives,
    /// No process of it runs: it ended, or it never started. Certain. The reason is for the log line.
    Ended { reason: String },
}

/// ★ What the backend found on its machine at the boot of this orchestrator ([`LaunchBackend::adopt`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Found {
    /// One judgement for each record, in the order of the records.
    pub judged: Vec<Survivor>,
    /// The nodes that run and that no record names: the shards of a life whose records are lost. Nobody can stop them
    /// from here, because nothing says which realm they serve.
    pub strangers: Vec<NodeId>,
}

/// The start/stop/word/booking port (RLM Step 5b) — object-safe, so [`SpawnCore`]'s decision logic
/// is covered against a deterministic fake and the real OS shim (5c) carries no coverable branching. NONE of its
/// methods decides policy — the policy is entirely in [`SpawnCore`]. ★ F8-14b (the step 1 plan's §3.116 item 3 (a)):
/// every method RETURNS AT ONCE; the work of an order happens beside the tick, and its result comes as a
/// [`LaunchWord`].
pub trait LaunchBackend: Send + Sync {
    /// Mint a fresh incarnation nonce for `node`, called by the kernel BEFORE the start so it can be
    /// persisted in the record (Step 5c D3). The real backend draws std entropy; the fake is
    /// deterministic. Kept OUT of the kernel so the deterministic sim/node core never touches rng.
    fn mint_cookie(&self, node: NodeId) -> IncarnationCookie;

    /// An order: bring `spec`'s shard up. The word is [`LaunchWord::Runs`] with the process's number, or
    /// [`LaunchWord::Ended`] where it could not start.
    fn start(&self, spec: LaunchSpec);

    /// An order: end `node`'s process (or delete its pod). The word is [`LaunchWord::Ended`] when the process has
    /// ended. The reconciler is the SOLE kill authority, so the kernel only calls this for a `kill_realm`.
    fn stop(&self, node: NodeId);

    /// The words since the last call, in the order in which the backend learned them.
    fn take_words(&self) -> Vec<LaunchWord>;

    /// Judge the nodes that an EARLIER LIFE of this orchestrator recorded (RLM Step 5e), once, at the boot, with one
    /// judgement for each record, in their order: a DIFFERENT process started them, so the backend has no handle of them.
    /// A record names no number where that life ended before the word of it. Only a certain end is [`Survivor::Ended`]; a
    /// node that lives is watched from here on, and its number (where the record names none) and its end come as words.
    /// What the backend keeps on its own disk about a node with no record goes, except where a process of it still runs:
    /// such a node is told loud and named as a stranger ([`Found::strangers`]).
    fn adopt(&self, recorded: &[LaunchIntent]) -> Found;

    /// `node` ended before, and the disk has no record of it any more: what the backend keeps on its own disk about it
    /// goes, except where a process holds it all the same. Until this call it stays, so a restart can judge each record
    /// that it finds.
    fn forget(&self, node: NodeId);

    /// Announce `node`'s reachable `addr` to the mesh (real: `MeshControl::update_peer_addr`; fake:
    /// record). Called ONCE per ordered start and once per survivor on rehydrate — the layering fix that
    /// keeps the mesh handle OUT of the kernel (vd-node cannot depend on vd-io-prod).
    fn book_peer(&self, node: NodeId, addr: SocketAddr);
}

/// ★ F8-14b (the step 1 plan's §3.116 item 3 (a)): THE LAUNCH LEDGER'S STORE, WITH THE ONE QUESTION THE TICK MAY ASK IT:
/// is the last commit on the disk? A production store commits through a writer beside the tick, and a second commit
/// waits for the one before it, so the kernel commits only where the answer is yes.
pub struct LaunchStore {
    store: Box<dyn Store + Send + Sync>,
    /// Whether every commit so far is on the disk. It never waits. Where the writer died before it wrote them the question
    /// does not return (it panics): "not yet" would be its answer for ever, and no shard would start again. So an
    /// orchestrator with no launch ledger stops, as it does when its main store's writer dies.
    on_disk: Box<dyn Fn() -> bool + Send + Sync>,
}

impl LaunchStore {
    /// A store whose writer runs beside the tick, with the question to that writer.
    #[must_use]
    pub fn new(
        store: Box<dyn Store + Send + Sync>,
        on_disk: Box<dyn Fn() -> bool + Send + Sync>,
    ) -> LaunchStore {
        LaunchStore { store, on_disk }
    }

    /// A store whose `commit` returns when the batch is safe (the memory store of a test): the answer is always yes.
    #[must_use]
    pub fn synchronous(store: Box<dyn Store + Send + Sync>) -> LaunchStore {
        LaunchStore::new(store, Box::new(|| true))
    }
}

/// The durable launch record (write-ahead of the start). Self-describing (carries its own `node`)
/// so the rehydrate `scan` reconstructs the slots without parsing keys. Written with `pid: None` before the process
/// starts, and again with its number when the backend says that it runs. ★ F8-14b: a record with no number is a node
/// whose start the disk knows and whose word this orchestrator did not hear before it ended; the backend judges it at
/// the next boot as each other record (D-RLM-5). `cookie` and `probe_port` name the child's `/whoami` page (the process
/// gates and the cluster tool read them, and a backend that lost its own file about a survivor asks that page).
/// Public (data only — no logic, so zero coverage burden) so the RLM 5e-5 process-tier crash gate can reopen
/// `launch.redb` and decode the recovered rows to assert on the ledger (row count, node id, pid) — reading
/// back through the SAME frozen postcard shape the spawner wrote, no re-implementation.
#[derive(Clone, Serialize, Deserialize)]
pub struct LaunchIntent {
    pub node: NodeId,
    pub coord: RealmCoord,
    pub port: u16,
    pub probe_port: u16,
    pub at_tick: UniverseTick,
    pub cookie: IncarnationCookie,
    pub pid: Option<u32>,
}

/// The durable F2 high-water — a SINGLE record (no payload key). On the disk before a process starts under an id of it,
/// so a rehydrate resumes strictly above every id that ever ran, independent of which survivors remain. ★ F8-15b:
/// `next_port` is no water any more: it is the port behind the pair that was given last, and the ports go round their
/// band. Where the two copies of it differ, the larger one moves only the place where the next search begins.
#[derive(Serialize, Deserialize)]
struct WaterMark {
    next_node: u64,
    next_port: u32,
}

/// ★ F8-14b: how far a launched node is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    /// Its start is ordered and has not left to the backend.
    Ordered,
    /// Its start left, or an earlier life started it: its process runs, or the word of its end is on its way.
    Started,
    /// Its stop is ordered. The slot stays until the word of its end.
    Stopping,
}

/// One launched node's in-RAM record — the recovered node→realm binding the reconciler needs to map a
/// surviving pod back to its desired coord (slice 5e consumes it via [`SpawnCore::live_slots`]). ★ F8-14a (ruling PH83;
/// the step 1 plan's §3.115): the slot holds the launch record whole, as the store holds it, so a move of the realm
/// writes the record again without a read of the store.
#[derive(Clone)]
pub struct LiveSlot {
    record: LaunchIntent,
    addr: SocketAddr,
    stage: Stage,
}

impl LiveSlot {
    /// The realm this node serves (its full lineage coord).
    #[must_use]
    pub fn coord(&self) -> &RealmCoord {
        &self.record.coord
    }
    /// The node's booked mesh address.
    #[must_use]
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }
    /// The universe tick the realm was spawned at (staleness accounting).
    #[must_use]
    pub fn at_tick(&self) -> UniverseTick {
        self.record.at_tick
    }
    /// The two ports that this node holds: the mesh's and its page's.
    fn ports(&self) -> [u16; 2] {
        [self.record.port, self.record.probe_port]
    }
}

/// Each node that was ordered to start and whose process has not ended by a word of the backend, with two indexes over
/// their paths. Only [`LiveNodes::insert`] and [`LiveNodes::remove`] change them, so no index can drift.
#[derive(Default)]
struct LiveNodes {
    slots: BTreeMap<NodeId, LiveSlot>,
    /// RLM Step 5e (D3): the nodes of each path, so [`closure_peers`] resolves each ancestor with an exact-key lookup —
    /// O(depth·log L) per spawn — instead of the O(depth·L) full scan that would go O(depth·K²) under a warp-burst
    /// subtree spin-up. ★ F8-14a: a set, because two shards of one realm can live for a while (an older one that has not
    /// ended, D-PHYS-1 (uuuuuuuu)), and the end of the older one must not hide the newer one.
    by_path: BTreeMap<RealmPath, BTreeSet<NodeId>>,
    /// ★ F8-14a (the step 1 plan's §3.115 item 3 (c)): for each realm that can move (a realm with an exterior key), the
    /// nodes whose path runs through it: the records that a move of that realm writes again.
    under: BTreeMap<RealmId, BTreeSet<NodeId>>,
    /// ★ F8-15b (the step 1 plan's §3.119 item 3 (f)): the ports that these nodes hold, two for each of them, from the
    /// order of its start to the word of its end.
    ports: BTreeSet<u16>,
}

impl LiveNodes {
    /// Add a launched node (the ONLY insert path).
    fn insert(&mut self, node: NodeId, slot: LiveSlot) {
        let path = slot.coord().path();
        self.by_path.entry(path.clone()).or_default().insert(node);
        for realm in movable(path) {
            self.under.entry(realm).or_default().insert(node);
        }
        self.ports.extend(slot.ports());
        self.slots.insert(node, slot);
    }

    /// Remove a launched node by id (the ONLY remove path) and return its slot. The callers (the word of its end, a move)
    /// ALWAYS pass a node that has a slot, so the `.expect` panic body is in stdlib, not a coverable caller branch (HR5).
    fn remove(&mut self, node: NodeId) -> LiveSlot {
        let slot = self
            .slots
            .remove(&node)
            .expect("a live node's slot is removed once");
        let path = slot.coord().path();
        leave(&mut self.by_path, path, node);
        for realm in movable(path) {
            leave(&mut self.under, &realm, node);
        }
        for port in slot.ports() {
            let _ = self.ports.remove(&port);
        }
        slot
    }

    /// The newest node of `path` that no stop names (ids are monotone): the one that a new shard of the realm's subtree
    /// dials.
    fn at(&self, path: &RealmPath) -> Option<(NodeId, SocketAddr)> {
        self.by_path.get(path)?.iter().rev().find_map(|node| {
            let slot = &self.slots[node];
            (slot.stage != Stage::Stopping).then_some((*node, slot.addr))
        })
    }

    /// The nodes that run or start: each slot that no stop names.
    fn running(&self) -> BTreeSet<NodeId> {
        self.slots
            .iter()
            .filter(|(_, slot)| slot.stage != Stage::Stopping)
            .map(|(node, _)| *node)
            .collect()
    }
}

/// The realms on `path` that can move: each one with an exterior key ([`DirectoryKey::exterior_of`]).
fn movable(path: &RealmPath) -> impl Iterator<Item = RealmId> + '_ {
    path.levels()
        .iter()
        .map(|level| level.to_realm_id())
        .filter(|realm| DirectoryKey::exterior_of(*realm).is_some())
}

/// `node` leaves the set of `key`; an empty set leaves the index.
fn leave<K: Ord>(index: &mut BTreeMap<K, BTreeSet<NodeId>>, key: &K, node: NodeId) {
    let nodes = index.get_mut(key).expect("an index entry of a live node");
    nodes.remove(&node);
    if nodes.is_empty() {
        index.remove(key);
    }
}

/// The mutable, lock-guarded interior — allocator cursors, the launched nodes, what waits for the disk, and the durable
/// store. All ordered collections (`BTreeMap`/`BTreeSet`): deterministic iteration, no default-hasher ban.
/// ★ F8-14b: no field grows with the nodes that ended (D-PHYS-1 (eeeeeeee)): a retired id is told by the mint band and by
/// the absence of its slot. Every rule of the kernel is a method here, over `&dyn LaunchBackend`.
struct SpawnInner {
    /// The first id of the mint band ([`SpawnTuning::first_node`]): a node below it was never minted
    /// here — an anchor or a static peer — so `retired` never judges it.
    first_node: u64,
    /// F2 node cursor — only ever advances (persisted in [`WaterMark`]).
    next_node: u64,
    /// The port behind the pair that was given last: where the search for the next free pair begins (`u32`, because it
    /// is 65 536 after the last pair of all ports). ★ F8-15b: it goes round the band, and only the search reads it, so
    /// a mark of an older build, or one outside the band, starts the round again.
    next_port: u32,
    /// The band of the ports (from [`SpawnTuning`]): its first port and its EXCLUSIVE end.
    first_port: u16,
    port_limit: u32,
    /// The dev bind host every allocated port hangs off.
    bind_host: Ipv4Addr,
    /// ★ The shards that ran at the boot and that no record names ([`Found::strangers`]): their ids stand in no band of
    /// this launcher, so `retired` never judges them.
    strangers: BTreeSet<NodeId>,
    /// Each node that was ordered to start and whose process has not ended by a word of the backend.
    live: LiveNodes,
    /// The durable launch ledger + high-water. Its committed contents survive an orchestrator kill-9.
    ledger: LaunchStore,
    /// The fixed anchors appended to EVERY child's `VD_PEERS` (RLM Step 5d): the orchestrator + gateway,
    /// which are never part of a realm lineage but every shard must reach. A construction input (a test
    /// fixture in 5d; the orchestrator fills the real `(ORCH, bind)`/`(GATEWAY, bind)` at 5e). The
    /// per-start ANCESTOR set is computed dynamically from `live`; only these static anchors are held here.
    anchor_peers: Vec<(NodeId, SocketAddr)>,
    /// ★ F8-14b: what was staged since the last commit, by key (`None` deletes); the newest value of a key wins.
    rows: BTreeMap<Vec<u8>, Option<Bytes>>,
    /// ★ What was staged since the last `send_orders`, for the copy in the orchestrator's own store.
    copy: BTreeMap<Vec<u8>, Option<Bytes>>,
    /// ★ F8-14b: the starts whose record waits in `rows`, in the order of their orders.
    staged_starts: Vec<NodeId>,
    /// ★ F8-14b: the starts whose record is in the last commit, in the order of their orders.
    committed_starts: Vec<NodeId>,
    /// ★ F8-14b: the stops that the next `send_orders` gives to the backend.
    stops: Vec<NodeId>,
    /// ★ F8-14b: the nodes whose stop came before their start left. No process of them ever runs, so their word is
    /// certain at once.
    never_started: Vec<NodeId>,
    /// ★ F8-14b: the nodes that ended and whose record's delete waits in `rows`.
    staged_ends: Vec<NodeId>,
    /// ★ F8-14b: the nodes that ended and whose record's delete is in the last commit: the backend forgets them when the
    /// disk has it.
    committed_ends: Vec<NodeId>,
    /// How many launched nodes ended in this life (monotone, observability).
    ended: u64,
}

impl SpawnInner {
    /// The interior over the two copies of the records, which become one: the cursors that they hold (or genesis), and no
    /// node.
    fn resume(
        mut ledger: LaunchStore,
        main: &mut dyn Store,
        tuning: &SpawnTuning,
        anchor_peers: Vec<(NodeId, SocketAddr)>,
    ) -> SpawnInner {
        join_copies(&mut *ledger.store, main);
        let water = resume_water(&*ledger.store, tuning);
        SpawnInner {
            first_node: tuning.first_node,
            next_node: water.next_node,
            next_port: water.next_port,
            first_port: tuning.first_port,
            port_limit: tuning.port_limit,
            bind_host: tuning.bind_host,
            strangers: BTreeSet::new(),
            live: LiveNodes::default(),
            ledger,
            anchor_peers,
            rows: BTreeMap::new(),
            copy: BTreeMap::new(),
            staged_starts: Vec::new(),
            committed_starts: Vec::new(),
            stops: Vec::new(),
            never_started: Vec::new(),
            staged_ends: Vec::new(),
            committed_ends: Vec::new(),
            ended: 0,
        }
    }

    /// Judge each record of an earlier life once: a node whose process lives gets its slot again and its address in the
    /// mesh's book (the restart forgot it); the record of a node that ended goes with the next commit, and the node is
    /// retired. ★ The next id stands above each stranger, also after its end: the raised water is a row of the next commit.
    fn take_survivors(&mut self, backend: &dyn LaunchBackend) {
        let records = read_records(&*self.ledger.store);
        let found = backend.adopt(&records);
        self.strangers = found.strangers.into_iter().collect();
        let above = |node: &NodeId| node.0.saturating_add(1);
        let lowest = self.strangers.last().map_or(self.next_node, above);
        if lowest > self.next_node {
            self.next_node = lowest;
            self.stage_water();
        }
        for (record, survivor) in records.into_iter().zip(found.judged) {
            let node = record.node;
            match survivor {
                Survivor::Lives => {
                    let addr = SocketAddr::from((self.bind_host, record.port));
                    backend.book_peer(node, addr);
                    let stage = Stage::Started;
                    self.live.insert(
                        node,
                        LiveSlot {
                            record,
                            addr,
                            stage,
                        },
                    );
                }
                Survivor::Ended { reason } => {
                    tracing::info!(
                        node = node.0,
                        realm = ?record.coord.path(),
                        reason,
                        "LAUNCH LEDGER: a shard of an earlier life ended; its record goes"
                    );
                    self.delete_record(node);
                }
            }
        }
    }

    /// Whether `node` was minted here, in this life or in an earlier one (the water is durable). ★ Never for a stranger.
    fn minted(&self, node: NodeId) -> bool {
        (node.0 >= self.first_node) & (node.0 < self.next_node) & !self.strangers.contains(&node)
    }

    /// One row of this tick: for the ledger's next commit, and for the copy in the orchestrator's own store.
    fn stage(&mut self, key: Vec<u8>, row: Option<Bytes>) {
        let _ = self.copy.insert(key.clone(), row.clone());
        let _ = self.rows.insert(key, row);
    }

    /// The row of the cursors as they stand.
    fn stage_water(&mut self) {
        let water = WaterMark {
            next_node: self.next_node,
            next_port: self.next_port,
        };
        self.stage(rlm_water_store_key(), Some(encode(&water)));
    }

    /// The row of the launch record `record`.
    fn stage_record(&mut self, record: &LaunchIntent) {
        self.stage(rlm_launch_store_key(record.node), Some(encode(record)));
    }

    /// A start is ordered: the id and the F2 pair of ports, the slot, and the staged record with the raised water. The
    /// mesh knows the address before anything names the node.
    fn order_start(
        &mut self,
        coord: &RealmCoord,
        at_tick: UniverseTick,
        backend: &dyn LaunchBackend,
    ) -> Result<NodeId, SpawnError> {
        // The pair is found before the number is minted, so a refused start burns nothing.
        let Some(port) = self.free_pair() else {
            let (first, limit) = (self.first_port, self.port_limit);
            return Err(SpawnError::LaunchFailed {
                reason: format!(
                    "no free pair of ports in the band [{first}, {limit}): a launched shard holds each one"
                ),
            });
        };
        let node = NodeId(self.next_node);
        self.next_node += 1;
        self.next_port = u32::from(port) + 2;
        let record = LaunchIntent {
            node,
            coord: coord.clone(),
            port,
            probe_port: port + 1,
            at_tick,
            cookie: backend.mint_cookie(node),
            pid: None,
        };
        let addr = SocketAddr::from((self.bind_host, record.port));
        backend.book_peer(node, addr);
        self.stage_water();
        self.stage_record(&record);
        self.staged_starts.push(node);
        let stage = Stage::Ordered;
        self.live.insert(
            node,
            LiveSlot {
                record,
                addr,
                stage,
            },
        );
        Ok(node)
    }

    /// ★ THE PORTS GO ROUND (F8-15b, ruling PH83; the step 1 plan's §3.119 item 3 (f)): the first port of the first
    /// free pair behind the pair that was given last, round the band. A pair is free where no launched shard holds one
    /// of its two ports, and a shard holds its pair until the word of its end, so also while it still closes its store.
    /// `None`: no pair of the band is free. A search looks at one pair more than it finds held.
    ///
    /// A port can come back, because a message never reaches a wrong shard: the handshake of the mesh names the dialed
    /// node (§3.118 item 3 (a)), so the new shard on an old port refuses a sender that dials the one before it. And a
    /// pair comes back only after each free one behind it was given.
    ///
    /// **Example.** The band has 32 pairs, and 50 ships start their computers each hour. After ten hours each ship
    /// still gets its two ports. Before, the 33rd start was refused, and no star system, planet or ship could start any
    /// more.
    fn free_pair(&self) -> Option<u16> {
        let first = u32::from(self.first_port);
        let pairs = self.port_limit.saturating_sub(first) / 2;
        let behind = |mark: u32| mark.checked_sub(first).map(|ports| ports.div_ceil(2));
        let from = behind(self.next_port).filter(|pair| *pair < pairs);
        let from = from.unwrap_or(0);
        let port_of = |step: u32| (first + 2 * ((from + step) % pairs)) as u16;
        let held = |port: u16| self.live.ports.contains(&port);
        let mut round = (0..pairs).map(port_of);
        round.find(|port| !(held(*port) | held(*port + 1)))
    }

    /// A stop is ordered. A start that has not left is taken back; a process that runs gets the backend's stop at the
    /// next `send_orders`. The slot stays until the word.
    fn order_stop(&mut self, node: NodeId) -> Result<(), SpawnError> {
        let minted = self.minted(node);
        let Some(slot) = self.live.slots.get_mut(&node) else {
            return Err(if minted {
                SpawnError::AlreadyKilled(node) // it ended
            } else {
                SpawnError::UnknownNode(node)
            });
        };
        match slot.stage {
            Stage::Stopping => return Err(SpawnError::AlreadyKilled(node)),
            Stage::Ordered => self.never_started.push(node),
            Stage::Started => self.stops.push(node),
        }
        slot.stage = Stage::Stopping;
        Ok(())
    }

    /// The launch record of each node whose path runs through a realm of `landed` names the new place, staged with the
    /// other rows of the tick (see [`RealmSpawner::move_realms`]).
    fn move_realms(&mut self, landed: &BTreeMap<RealmId, RealmPath>) {
        let nodes: BTreeSet<NodeId> = landed
            .keys()
            .filter_map(|realm| self.live.under.get(realm))
            .flatten()
            .copied()
            .collect();
        for node in nodes {
            let mut slot = self.live.remove(node);
            if let Some(place) = slot.coord().path().moved(landed) {
                slot.record.coord = RealmCoord::from_path(place).expect("a place has a leaf");
                self.stage_record(&slot.record);
            }
            self.live.insert(node, slot);
        }
    }

    /// The words since the last call: a number goes into its record, an end takes the slot, the record and the places in
    /// the indexes with it. A late word about a node that is gone changes nothing.
    fn hear(&mut self, words: Vec<LaunchWord>) -> Vec<EndedNode> {
        let mut ended = Vec::new();
        for node in std::mem::take(&mut self.never_started) {
            ended.extend(self.end(node, "its stop came before its start left".into()));
        }
        for word in words {
            match word {
                LaunchWord::Runs { node, pid } => self.note_pid(node, pid),
                LaunchWord::Ended { node, reason } => ended.extend(self.end(node, reason)),
            }
        }
        ended
    }

    /// The process of `node` runs under `pid`: its record names the number.
    fn note_pid(&mut self, node: NodeId, pid: u32) {
        if let Some(slot) = self.live.slots.get_mut(&node) {
            slot.record.pid = Some(pid);
            let row = encode(&slot.record);
            self.stage(rlm_launch_store_key(node), Some(row));
        }
    }

    /// The process of `node` ended: it is retired from here on.
    fn end(&mut self, node: NodeId, reason: String) -> Option<EndedNode> {
        if !self.live.slots.contains_key(&node) {
            return None;
        }
        let _ = self.live.remove(node);
        self.delete_record(node);
        self.ended += 1;
        Some(EndedNode { node, reason })
    }

    /// The record of `node`, which ended, goes with the next commit, and the backend forgets the node after that commit.
    fn delete_record(&mut self, node: NodeId) {
        self.stage(rlm_launch_store_key(node), None);
        self.staged_ends.push(node);
    }

    /// The work of one tick's `send_orders`: the stops leave at once (a process that runs has its record until its word);
    /// where the disk has the last commit, the starts of that commit leave, the backend forgets the nodes whose records
    /// that commit deleted, and what was staged since then becomes the next commit. A tick with nothing staged and nothing
    /// on its way to the disk asks nothing.
    ///
    /// ★ It returns the rows that this tick staged, for the copy in the orchestrator's own store, also where the ledger's
    /// disk is behind.
    fn send_orders(&mut self, backend: &dyn LaunchBackend) -> Vec<StoreRow> {
        for node in std::mem::take(&mut self.stops) {
            backend.stop(node);
        }
        let on_its_way = !(self.committed_starts.is_empty() & self.committed_ends.is_empty());
        let quiet = self.rows.is_empty() & !on_its_way;
        if !quiet && (self.ledger.on_disk)() {
            self.write_and_start(backend);
        }
        std::mem::take(&mut self.copy).into_iter().collect()
    }

    /// The disk has the last commit: its starts leave, its ended nodes are forgotten, and the staged rows become the next
    /// commit.
    fn write_and_start(&mut self, backend: &dyn LaunchBackend) {
        for node in std::mem::take(&mut self.committed_starts) {
            if let Some(spec) = self.take_start(node) {
                backend.start(spec);
            }
        }
        for node in std::mem::take(&mut self.committed_ends) {
            backend.forget(node);
        }
        self.commit_rows();
    }

    /// The start of `node`, whose record is on the disk, or `None` where a stop took it back.
    fn take_start(&mut self, node: NodeId) -> Option<LaunchSpec> {
        let slot = self.live.slots.get_mut(&node)?;
        if slot.stage != Stage::Ordered {
            return None;
        }
        slot.stage = Stage::Started;
        let (record, addr) = (slot.record.clone(), slot.addr);
        // RLM 5d: the child's VD_PEERS book — the ancestor closure (from the slots, the ONLY holder of
        // every node's coord+addr) ∪ the fixed anchors — so the shard can dial its parent chain immediately (no DNS).
        let peers = closure_peers(&record.coord, &self.live, &self.anchor_peers);
        Some(LaunchSpec {
            node,
            coord: record.coord,
            addr,
            probe: SocketAddr::from((self.bind_host, record.probe_port)),
            cookie: record.cookie,
            peers,
        })
    }

    /// One commit of all that is staged, or none where nothing is. The caller knows that the disk has the commit before
    /// it, so the store's `commit` does not wait.
    fn commit_rows(&mut self) {
        if self.rows.is_empty() {
            return;
        }
        for (key, row) in std::mem::take(&mut self.rows) {
            match row {
                Some(bytes) => self.ledger.store.put(&key, &bytes),
                None => self.ledger.store.delete(&key),
            }
        }
        self.ledger.store.commit();
        self.committed_starts = std::mem::take(&mut self.staged_starts);
        self.committed_ends = std::mem::take(&mut self.staged_ends);
    }

    /// Where a node that runs or starts listens; `None` for a node that stops, so nobody is sent to it. Every slot hangs
    /// off the ONE configured bind host, and that host is an `Ipv4Addr` by TYPE ([`SpawnTuning::bind_host`]), so the
    /// sixteen octets are always the IPv4-mapped form, and a match on the slot's address family would leave an arm no
    /// input can reach (HR5).
    fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
        let ip = self.bind_host.to_ipv6_mapped().octets();
        self.live
            .slots
            .get(&node)
            .filter(|slot| slot.stage != Stage::Stopping)
            .map(|slot| (ip, slot.addr.port()))
    }

    /// Each path of `realm` that a launch record names (see [`RealmSpawner::paths_of`]).
    fn paths_of(&self, realm: RealmId) -> BTreeSet<RealmPath> {
        let nodes = self.live.under.get(&realm).into_iter().flatten();
        nodes
            .filter_map(|node| self.live.slots[node].coord().path().down_to(realm))
            .collect()
    }

    /// The length of each set of the kernel (G-SETS-BOUNDED).
    #[cfg(test)]
    fn lengths(&self) -> Vec<usize> {
        vec![
            self.strangers.len(),
            self.live.slots.len(),
            self.live.by_path.len(),
            self.live.under.len(),
            self.live.ports.len(),
            self.rows.len(),
            self.copy.len(),
            self.staged_starts.len(),
            self.committed_starts.len(),
            self.stops.len(),
            self.never_started.len(),
            self.staged_ends.len(),
            self.committed_ends.len(),
        ]
    }

    /// The launched nodes in the reconciler's shape (see [`SpawnCore::launch_ledger_seed`]).
    fn seed(&self) -> crate::rlm_runtime::LaunchSeed {
        let mut seed = crate::rlm_runtime::LaunchSeed::new();
        for (node, slot) in &self.live.slots {
            let _ = seed
                .entry(slot.coord().path().clone())
                .or_default()
                .insert(*node, slot.at_tick());
        }
        seed
    }
}

/// The decision half of the real-process [`RealmSpawner`] (RLM Step 5b). Generic over the [`LaunchBackend`]
/// so the identical policy drives the deterministic fake (tests) and the OS shim (5c) — the reconciler
/// holds it as `&dyn RealmSpawner`. The state is behind an `Arc<Mutex<..>>`, like `MemSpawner`'s.
pub struct SpawnCore<B: LaunchBackend> {
    inner: Arc<Mutex<SpawnInner>>,
    backend: B,
}

impl<B: LaunchBackend> SpawnCore<B> {
    /// Genesis construction: an orchestrator starting with no durable launch history. Defined AS
    /// rehydrate-over-an-empty-store — one construction path (DRY): an empty store yields exactly the
    /// genesis cursors and an empty live set. `main` is the orchestrator's own store, with the second copy of the records.
    #[must_use]
    pub fn new(
        ledger: LaunchStore,
        main: &mut dyn Store,
        backend: B,
        tuning: SpawnTuning,
        anchor_peers: Vec<(NodeId, SocketAddr)>,
    ) -> SpawnCore<B> {
        SpawnCore::rehydrate(ledger, main, backend, tuning, anchor_peers)
    }

    /// Rebuild from a durable store after an orchestrator restart: resume the F2 high-water (NEVER
    /// `max(survivors)`), and judge each record once ([`LaunchBackend::adopt`]): a node whose process lives gets its slot
    /// again and its address in the mesh's book (the restart forgot it); the record of a node that ended goes with the
    /// next commit, and the node is retired. ★ F8-14b: a record with no process number is judged as each other one, so a
    /// process that was started just before the crash is found again (D-RLM-5). ★ The records are those of both copies:
    /// the ledger's and the one in the orchestrator's own store, `main` ([`join_copies`]).
    #[must_use]
    pub fn rehydrate(
        ledger: LaunchStore,
        main: &mut dyn Store,
        backend: B,
        tuning: SpawnTuning,
        anchor_peers: Vec<(NodeId, SocketAddr)>,
    ) -> SpawnCore<B> {
        let mut inner = SpawnInner::resume(ledger, main, &tuning, anchor_peers);
        inner.take_survivors(&backend);
        SpawnCore::holding(inner, backend)
    }

    /// Rebuild the F2 ALLOCATOR CURSORS ONLY (the durable high-water) with NO slot — deliberately
    /// SKIPPING the survivor pass [`rehydrate`](SpawnCore::rehydrate) runs. Resuming the high-water keeps F2 intact (the
    /// next mint is still strictly above every id that ever ran, so NO id-reuse), but with no slot
    /// `launch_ledger_seed` comes up empty and the reconciler's minted-guard is NOT pre-seeded.
    ///
    /// This exists for the RLM 5e-5 crash-gate **D6 CONTROL arm**: a rebuilt orchestrator constructed this
    /// way re-issues a spawn for a coord whose survivor it did NOT adopt → a genuine DOUBLE-SPAWN — the
    /// falsifiable twin that proves [`rehydrate`](SpawnCore::rehydrate)'s adopt path is
    /// LOAD-BEARING, not vacuous. It is a cursor-only constructor selected by a store-test-hooks env in the
    /// bin, NOT a shard-kind fork (HR3-neutral).
    #[must_use]
    pub fn water_only(
        ledger: LaunchStore,
        main: &mut dyn Store,
        backend: B,
        tuning: SpawnTuning,
        anchor_peers: Vec<(NodeId, SocketAddr)>,
    ) -> SpawnCore<B> {
        SpawnCore::holding(
            SpawnInner::resume(ledger, main, &tuning, anchor_peers),
            backend,
        )
    }

    fn holding(inner: SpawnInner, backend: B) -> SpawnCore<B> {
        SpawnCore {
            inner: Arc::new(Mutex::new(inner)),
            backend,
        }
    }

    fn lock(&self) -> MutexGuard<'_, SpawnInner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The recovered node→realm bindings — the substrate slice 5e reads to rebuild the reconciler's
    /// `LaunchLedger` (node→path) after a restart. A snapshot clone (deterministic order), with the nodes that stop.
    #[must_use]
    pub fn live_slots(&self) -> BTreeMap<NodeId, LiveSlot> {
        self.lock().live.slots.clone()
    }

    /// How many launched nodes ended in this life (their number, not their list: F8-14b, D-PHYS-1 (eeeeeeee)).
    #[must_use]
    pub fn ended_count(&self) -> u64 {
        self.lock().ended
    }

    /// Project the slots into the reconciler's `LaunchLedger` shape (`path → {node →
    /// at_tick}`) — the RLM Step 5e CRASH-RECOVERY SEED. Computed on the concrete `SpawnCore` BEFORE it is
    /// boxed as a `dyn RealmSpawner` and handed to the reconciler, so a restarted orchestrator's FIRST
    /// reconcile sweep already knows which coords are launched and does NOT re-spawn a survivor (the
    /// double-spawn guard's crash-recovery half — the RAM-only demand ledger comes up empty, so the seed is
    /// the ONLY thing suppressing a spurious re-spawn until demands re-accrue).
    ///
    /// SUPERSET of the pre-crash launches in flight (vet D5), NOT byte-identical: the reconciler lets a launch go
    /// the moment its realm registers, whereas a slot stays until its process ends — so a
    /// survivor whose shard self-granted its head pre-crash was no launch in flight then, but its
    /// slot re-seeds it here. Safe: the re-seeded head-up entry goes on sweep-1 (the launch reconcile
    /// sees the head), and the empty post-crash demand ledger means no `SpinUp` is decided regardless.
    #[must_use]
    pub fn launch_ledger_seed(&self) -> crate::rlm_runtime::LaunchSeed {
        self.lock().seed()
    }

    /// The length of each set of the kernel, as a reading that a test keeps while the orchestrator holds the launcher
    /// (G-SETS-BOUNDED).
    #[cfg(test)]
    pub(crate) fn lengths(&self) -> Box<dyn Fn() -> Vec<usize>> {
        let inner = Arc::clone(&self.inner);
        Box::new(move || inner.lock().expect("one thread").lengths())
    }
}

impl<B: LaunchBackend> RealmSpawner for SpawnCore<B> {
    fn spawn_realm(&self, coord: &RealmCoord, at_tick: UniverseTick) -> Result<NodeId, SpawnError> {
        self.lock().order_start(coord, at_tick, &self.backend)
    }

    fn kill_realm(&self, node: NodeId) -> Result<(), SpawnError> {
        self.lock().order_stop(node)
    }

    fn live_nodes(&self) -> BTreeSet<NodeId> {
        self.lock().live.running()
    }

    fn addr_of(&self, node: NodeId) -> Option<([u8; 16], u16)> {
        self.lock().addr_of(node)
    }

    fn path_of(&self, node: NodeId) -> Option<RealmPath> {
        let inner = self.lock();
        let slot = inner.live.slots.get(&node);
        slot.map(|slot| slot.coord().path().clone())
    }

    fn paths_of(&self, realm: RealmId) -> BTreeSet<RealmPath> {
        self.lock().paths_of(realm)
    }

    /// ★ LIVE REALMS MOVED HOUSE (the ruler switch, slice 4; F8-14a, the step 1 plan's §3.115 item 3 (c)): the launch
    /// record of each shard whose path runs through a realm of `landed` is written again with its new place, all of them
    /// in the tick's one commit; `rehydrate` reads exactly these records, so a restart adopts each realm under its TRUE
    /// parent. The node, its ports and its cookie stay: the process did not move, only its place in the tree.
    ///
    /// The directory holds the truth: a crash that loses this write leaves a record under the old path, and the
    /// first tick of the next life moves it (item 3 (d)).
    fn move_realms(&self, landed: &BTreeMap<RealmId, RealmPath>) {
        self.lock().move_realms(landed);
    }

    /// Minted by this launcher's monotone allocator, and its process ended (its slot is gone, by a word of the backend or
    /// by the backend's judgement at the boot). The band is `[first_node, next_node)` — the water is durable, so a
    /// restart still knows what it once minted. ★ F8-14b: a node whose stop still runs is not retired.
    fn retired(&self, node: NodeId) -> bool {
        let inner = self.lock();
        inner.minted(node) & !inner.live.slots.contains_key(&node)
    }

    fn take_ended(&self) -> Vec<EndedNode> {
        let words = self.backend.take_words();
        self.lock().hear(words)
    }

    fn send_orders(&self) -> Vec<StoreRow> {
        self.lock().send_orders(&self.backend)
    }
}

/// The `VD_PEERS` book for a child at `coord` (RLM Step 5d): the ANCESTOR CLOSURE ∪ the fixed `anchors`.
///
/// Walks `coord.parent()` to the root and, for each ancestor whose `RealmPath` a slot serves that no stop names,
/// collects `(node, bind_addr)`; then appends `anchors` (the orchestrator + gateway — never part of a
/// lineage, always reachable). Excludes `coord` itself, siblings, descendants, and any ancestor that no node
/// serves (their address comes from the orchestrator after a miss). Deterministic order (the `parent()` walk is
/// leaf→root; `live` lookups are exact; `anchors` in caller order) — no wall-clock, no rng.
///
/// SCALE (RLM 5e D3): each ancestor is resolved by an EXACT-KEY lookup in the index by path ([`LiveNodes::at`]) —
/// O(depth·log L) per spawn — not a full scan of the live nodes (which would be O(depth·L), i.e. O(depth·K²) under a
/// warp-burst subtree spin-up).
///
/// The book is what the child knows at its first tick, and no more. An ancestor that starts later, or that starts
/// again on another node, has a node number that the book does not hold. The child then gets `UnknownPeer` for its
/// first word, keeps that word, and asks the orchestrator with `PeerLocate` (D-RLM-6's mechanism C, an address after
/// a miss and never a push).
fn closure_peers(
    coord: &RealmCoord,
    live: &LiveNodes,
    anchors: &[(NodeId, SocketAddr)],
) -> Vec<(NodeId, SocketAddr)> {
    let mut peers = Vec::new();
    let mut ancestor = coord.parent();
    while let Some(a) = ancestor {
        peers.extend(live.at(a.path()));
        ancestor = a.parent();
    }
    peers.extend_from_slice(anchors);
    peers
}

/// ★ THE TWO COPIES OF THE LAUNCHER'S RECORDS BECOME ONE (the step 1 plan's §3.116 item 8), at each boot and before the
/// first read of them: each record that one of the two stores holds is in both from here on (where both hold a record of
/// one node, the ledger's), and so is the larger one of the two waters.
///
/// No word says which store is right, and none is needed: a record too many is the record of a node that ended or that
/// never started, and the backend's judgement ends it; a record too few would be a shard that nobody can stop. It covers a
/// crash with either store ahead, a lost file, and a file that came back as an old copy.
///
/// **Example.** A cleaner of old files deletes `launch.redb` while the home planet's computer runs. At the next start of
/// the orchestrator the record of that computer comes from the orchestrator's own store, and the planet goes on.
fn join_copies(ledger: &mut dyn Store, main: &mut dyn Store) {
    let prefix = rlm_launch_prefix();
    let mut rows: BTreeMap<Vec<u8>, Bytes> = main.scan(&prefix).into_iter().collect();
    rows.extend(ledger.scan(&prefix));
    let waters = [read_water(main), read_water(ledger)].into_iter().flatten();
    let water = waters.reduce(|a, b| WaterMark {
        next_node: a.next_node.max(b.next_node),
        next_port: a.next_port.max(b.next_port),
    });
    rows.extend(water.map(|water| (rlm_water_store_key(), encode(&water))));
    write_through(ledger, &rows);
    write_through(main, &rows);
}

/// Write `rows` and wait until the disk has them: a read shows only what is written.
fn write_through(store: &mut dyn Store, rows: &BTreeMap<Vec<u8>, Bytes>) {
    for (key, row) in rows {
        store.put(key, row);
    }
    store.commit();
    store.flush();
}

/// Every launch record of the store, by ascending node id (the key's order).
fn read_records(store: &dyn Store) -> Vec<LaunchIntent> {
    store
        .scan(&rlm_launch_prefix())
        .iter()
        .map(|(_key, value)| postcard::from_bytes(value).expect("decode persisted launch intent"))
        .collect()
}

/// Read the durable F2 high-water, if any (the single [`StoreKey::RlmWater`] record). `None` on a virgin
/// store (genesis). A branchless helper — the `.expect` panic body is in stdlib, not a coverable branch
/// (HR5); the `.map` closure runs only when a record exists (covered by every rehydrate-with-history test).
fn read_water(store: &dyn Store) -> Option<WaterMark> {
    store
        .scan(&rlm_water_store_key())
        .into_iter()
        .next()
        .map(|(_key, value)| {
            postcard::from_bytes(&value).expect("decode persisted launch high-water")
        })
}

/// The durable F2 high-water as `(next_node, next_port)` — a diagnosis door for the ledger probes
/// (`launch_dump`): `None` on a virgin ledger. Reads exactly what [`SpawnCore::rehydrate`] resumes from.
#[must_use]
pub fn launch_water(store: &dyn Store) -> Option<(u64, u32)> {
    read_water(store).map(|w| (w.next_node, w.next_port))
}

/// The cursors that a new life starts from: the ones on the disk, or genesis on a virgin store. The ONE path of both
/// constructors, so the band of the operator is checked at each of them, loud: it must end inside the ports that exist,
/// and it must hold a pair. ★ F8-15b: the mark of the ports needs no check, because it only says where the next search
/// begins.
///
/// **Example.** An operator writes the two ends of the band in the wrong order. The orchestrator stops at its start and
/// says so, and does not run with a launcher that can start nothing.
fn resume_water(store: &dyn Store, tuning: &SpawnTuning) -> WaterMark {
    assert!(
        tuning.port_limit <= u16::MAX as u32 + 1,
        "SpawnTuning port_limit exceeds the u16 port space"
    );
    assert!(
        tuning.port_limit >= u32::from(tuning.first_port) + 2,
        "SpawnTuning's band holds no pair of ports"
    );
    read_water(store).unwrap_or(WaterMark {
        next_node: tuning.first_node,
        next_port: u32::from(tuning.first_port),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex as StdMutex;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use vd_core::realm_path::{RealmKindTag, RealmLevel, RealmPath};
    use vd_sim::io::mem::MemStore;

    // ---- a deterministic in-process LaunchBackend ------------------------------------------------

    #[derive(Default)]
    struct FakeInner {
        /// Each start in its order: what the kernel threads INTO the backend (ports, cookie, peers).
        started: Vec<LaunchSpec>,
        stopped: Vec<NodeId>,
        booked: Vec<(NodeId, SocketAddr)>,
        /// The `(node, pid)` of each record that a rehydrate asked about, in their order.
        adopted: Vec<(NodeId, Option<u32>)>,
        /// The nodes of an earlier life whose process ended; each other one lives.
        gone: BTreeMap<NodeId, String>,
        /// The nodes that run and that no record names.
        strangers: Vec<NodeId>,
        /// Each node that the backend forgot, in the order of the calls.
        forgotten: Vec<NodeId>,
        words: Vec<LaunchWord>,
    }

    /// Cheap-cloneable handle (state behind `Arc<Mutex<..>>`) so a test retains a view after moving one
    /// clone into the `SpawnCore` — mirrors `MemSpawner`/`MemHub`. A word comes only when a test says it.
    #[derive(Clone, Default)]
    struct FakeBackend {
        inner: Arc<StdMutex<FakeInner>>,
    }

    impl FakeBackend {
        fn g(&self) -> MutexGuard<'_, FakeInner> {
            self.inner.lock().unwrap_or_else(PoisonError::into_inner)
        }
        /// The process of `node` runs under `pid`.
        fn runs(&self, node: NodeId, pid: u32) {
            self.g().words.push(LaunchWord::Runs { node, pid });
        }
        /// The process of `node` ended.
        fn ends(&self, node: NodeId, reason: &str) {
            self.g().words.push(LaunchWord::Ended {
                node,
                reason: reason.to_owned(),
            });
        }
        /// At a restart: the process of `node` is not there.
        fn gone(&self, node: NodeId) {
            self.g().gone.insert(node, "no process of it".to_owned());
        }
        fn booked(&self) -> Vec<(NodeId, SocketAddr)> {
            self.g().booked.clone()
        }
        fn stopped(&self) -> Vec<NodeId> {
            self.g().stopped.clone()
        }
        fn started(&self) -> Vec<NodeId> {
            self.g().started.iter().map(|spec| spec.node).collect()
        }
        fn specs(&self) -> Vec<LaunchSpec> {
            self.g().started.clone()
        }
        fn adopted(&self) -> Vec<(NodeId, Option<u32>)> {
            self.g().adopted.clone()
        }
        fn forgotten(&self) -> Vec<NodeId> {
            self.g().forgotten.clone()
        }
    }

    impl LaunchBackend for FakeBackend {
        fn mint_cookie(&self, node: NodeId) -> IncarnationCookie {
            // Deterministic (no entropy) so the Tier-A tests are byte-stable — the real backend draws std
            // entropy. Keyed on the node so distinct spawns get distinct cookies.
            IncarnationCookie(u128::from(node.0))
        }
        fn start(&self, spec: LaunchSpec) {
            self.g().started.push(spec);
        }
        fn stop(&self, node: NodeId) {
            self.g().stopped.push(node);
        }
        fn take_words(&self) -> Vec<LaunchWord> {
            std::mem::take(&mut self.g().words)
        }
        fn adopt(&self, recorded: &[LaunchIntent]) -> Found {
            let mut g = self.g();
            g.adopted
                .extend(recorded.iter().map(|record| (record.node, record.pid)));
            let judge = |record: &LaunchIntent| match g.gone.get(&record.node) {
                Some(reason) => Survivor::Ended {
                    reason: reason.clone(),
                },
                None => Survivor::Lives,
            };
            Found {
                judged: recorded.iter().map(judge).collect(),
                strangers: g.strangers.clone(),
            }
        }
        fn forget(&self, node: NodeId) {
            self.g().forgotten.push(node);
        }
        fn book_peer(&self, node: NodeId, addr: SocketAddr) {
            self.g().booked.push((node, addr));
        }
    }

    // ---- a store whose disk the test holds -------------------------------------------------------

    /// A store that counts its commits and its waits.
    struct CountingStore {
        store: MemStore,
        commits: Arc<AtomicU64>,
        waits: Arc<AtomicU64>,
    }

    impl Store for CountingStore {
        fn put(&mut self, key: &[u8], value: &Bytes) {
            self.store.put(key, value);
        }
        fn delete(&mut self, key: &[u8]) {
            self.store.delete(key);
        }
        fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)> {
            self.store.scan(prefix)
        }
        fn get(&self, key: &[u8]) -> Option<Bytes> {
            self.store.get(key)
        }
        fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)> {
            self.store.range(from, to, limit)
        }
        fn commit(&mut self) {
            self.commits.fetch_add(1, Ordering::Relaxed);
            self.store.commit();
        }
        fn flush(&mut self) {
            self.waits.fetch_add(1, Ordering::Relaxed);
            self.store.flush();
        }
    }

    /// What a test keeps of a store: the counts, and whether the disk has the last commit.
    #[derive(Clone, Default)]
    struct Disk {
        commits: Arc<AtomicU64>,
        waits: Arc<AtomicU64>,
        /// How often the disk was asked whether it has the last commit.
        questions: Arc<AtomicU64>,
        behind: Arc<AtomicBool>,
    }

    impl Disk {
        fn commits(&self) -> u64 {
            self.commits.load(Ordering::Relaxed)
        }
        fn waits(&self) -> u64 {
            self.waits.load(Ordering::Relaxed)
        }
        fn questions(&self) -> u64 {
            self.questions.load(Ordering::Relaxed)
        }
        /// The disk has the last commit, or it has not.
        fn hold(&self, held: bool) {
            self.behind.store(held, Ordering::Relaxed);
        }
        fn ledger(&self, store: MemStore) -> LaunchStore {
            let (behind, questions) = (Arc::clone(&self.behind), Arc::clone(&self.questions));
            let on_disk = move || {
                questions.fetch_add(1, Ordering::Relaxed);
                !behind.load(Ordering::Relaxed)
            };
            LaunchStore::new(
                Box::new(CountingStore {
                    store,
                    commits: Arc::clone(&self.commits),
                    waits: Arc::clone(&self.waits),
                }),
                Box::new(on_disk),
            )
        }
    }

    // ---- fixtures --------------------------------------------------------------------------------

    /// A system coord `[Universe, Galaxy(g), System(s)]` (a real multi-level lineage, not a stand-in).
    fn system(g: u64, s: u64) -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(vec![
            RealmLevel::new(RealmKindTag::Universe, 0),
            RealmLevel::new(RealmKindTag::Galaxy, g),
            RealmLevel::new(RealmKindTag::System, s),
        ]))
        .expect("3-level path has a leaf")
    }

    /// The ship `n`, as a level of a lineage: a realm that can move.
    fn ship(n: u64) -> RealmLevel {
        let kind = vd_core::entity_kind::EntityKind::Ship;
        RealmLevel::for_ship(vd_core::EntityId::pack(kind, 1, n, 0))
    }

    /// A tuning with small explicit bases so ids/ports are easy to assert on. `port_limit` is the WHOLE u16
    /// space (like `dev()`), so the allocator behaves exactly as pre-5f-4g for every existing test.
    fn tuning(first_node: u64, first_port: u16) -> SpawnTuning {
        SpawnTuning {
            first_node,
            first_port,
            port_limit: u16::MAX as u32 + 1,
            bind_host: Ipv4Addr::LOCALHOST,
        }
    }

    /// A tuning with an explicit BOUNDED port band `[first_port, port_limit)` — for the 5f-4g band-exhaustion
    /// proofs (a demand cluster passes such a per-slot band so its spawn ports stay inside its slot).
    fn banded_tuning(first_node: u64, first_port: u16, port_limit: u32) -> SpawnTuning {
        SpawnTuning {
            first_node,
            first_port,
            port_limit,
            bind_host: Ipv4Addr::LOCALHOST,
        }
    }

    fn addr(port: u16) -> SocketAddr {
        SocketAddr::from((Ipv4Addr::LOCALHOST, port))
    }

    /// A launcher over `store`, with the tests' base id and port and no anchors. The second copy of the records is empty.
    fn over(store: MemStore, backend: &FakeBackend) -> SpawnCore<FakeBackend> {
        SpawnCore::new(
            LaunchStore::synchronous(Box::new(store)),
            &mut MemStore::new(),
            backend.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        )
    }

    fn core(backend: &FakeBackend, tuning: SpawnTuning) -> SpawnCore<FakeBackend> {
        // Empty anchors: these kernel tests don't spawn under a live-ancestor lineage, so the VD_PEERS
        // closure is exercised directly in the `closure_peers_*` tests below (not through spawn_realm).
        SpawnCore::new(
            LaunchStore::synchronous(Box::new(MemStore::new())),
            &mut MemStore::new(),
            backend.clone(),
            tuning,
            Vec::new(),
        )
    }

    /// The end of `orders` ticks: what was ordered is on the disk after the first, and with the backend after the second.
    fn ticks(sc: &SpawnCore<FakeBackend>, orders: u32) {
        for _ in 0..orders {
            let _ = sc.send_orders();
        }
    }

    /// The launch record of `node` on the disk.
    fn record(store: &MemStore, node: NodeId) -> Option<LaunchIntent> {
        store
            .get(&rlm_launch_store_key(node))
            .map(|bytes| postcard::from_bytes(&bytes).expect("decode persisted intent"))
    }

    /// The nodes that `take_ended` names, in their order.
    fn ended(sc: &SpawnCore<FakeBackend>) -> Vec<NodeId> {
        sc.take_ended().into_iter().map(|e| e.node).collect()
    }

    const T: UniverseTick = UniverseTick(7);

    // ---- tests -----------------------------------------------------------------------------------

    #[test]
    fn genesis_is_empty_and_mints_from_the_configured_base() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        assert_eq!(sc.live_nodes(), BTreeSet::new());
        assert_eq!(sc.ended_count(), 0);

        let a = sc.spawn_realm(&system(1, 1), T).expect("first spawn");
        assert_eq!(a, NodeId(1_000));
        assert_eq!(fake.booked(), vec![(NodeId(1_000), addr(42_000))]);
        assert_eq!(
            fake.started(),
            Vec::new(),
            "an order starts nothing on its tick"
        );
        ticks(&sc, 2);
        assert_eq!(fake.started(), vec![NodeId(1_000)]);
    }

    #[test]
    fn a_launched_nodes_address_is_answered_as_mapped_octets_and_a_strangers_is_not() {
        // THE PEER BOOK reads the slot: IPv4 rides IPv4-mapped in sixteen octets.
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        let a = sc.spawn_realm(&system(1, 1), T).expect("spawn a");
        let (ip, port) = sc.addr_of(a).expect("launched here");
        assert_eq!(port, 42_000);
        assert_eq!(&ip[..12], &[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff]);
        assert_eq!(
            std::net::Ipv4Addr::from([ip[12], ip[13], ip[14], ip[15]]),
            addr(42_000).ip()
        );
        assert_eq!(sc.addr_of(NodeId(9_999)), None, "a stranger has no slot");
        sc.kill_realm(a).expect("stop a");
        assert_eq!(sc.addr_of(a), None, "nobody is sent to a node that stops");
    }

    #[test]
    fn spawn_mints_monotone_ids_and_books_each_peer_once() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));

        let a = sc.spawn_realm(&system(1, 1), T).expect("spawn a");
        let b = sc.spawn_realm(&system(1, 2), T).expect("spawn b");
        assert_eq!((a, b), (NodeId(1_000), NodeId(1_001)));

        // One booking per spawn; the two-port stride means each realm gets a bind port TWO above the last
        // (bind 42000/probe 42001 for a; bind 42002/probe 42003 for b).
        assert_eq!(fake.booked().len(), 2);
        assert_eq!(
            sc.live_nodes(),
            BTreeSet::from([NodeId(1_000), NodeId(1_001)])
        );
        let slots = sc.live_slots();
        assert_eq!(slots[&NodeId(1_000)].addr(), addr(42_000));
        assert_eq!(slots[&NodeId(1_001)].addr(), addr(42_002));
        assert_eq!(slots[&NodeId(1_000)].coord(), &system(1, 1));
        assert_eq!(slots[&NodeId(1_000)].at_tick(), T);

        // The kernel minted the cookie + allocated the probe port and threaded BOTH into the backend
        // (bind and probe are the adjacent pair; the cookie is the deterministic mint of b's id).
        ticks(&sc, 2);
        assert_eq!(
            fake.specs()[1],
            LaunchSpec {
                node: NodeId(1_001),
                coord: system(1, 2),
                addr: addr(42_002),
                probe: addr(42_003),
                cookie: IncarnationCookie(1_001),
                peers: Vec::new(),
            }
        );
    }

    /// ★ GATE 1, G-LAUNCH-ONE-COMMIT (F8-14b; the step 1 plan's §3.116 item 4): one tick orders ten launches, one stop and
    /// one move, on a disk that the test holds.
    ///
    /// **Example.** A player flies into a star system with ten planets while a ship crosses into it. One commit holds all
    /// of it, the tick waits for nothing, and the ten computers start when the disk has their records.
    #[test]
    fn g_launch_one_commit_ten_launches_a_stop_and_a_move_make_one_commit_and_no_wait() {
        let fake = FakeBackend::default();
        let disk = Disk::default();
        let store = MemStore::new();
        let sc = SpawnCore::new(
            disk.ledger(store.clone()),
            &mut MemStore::new(),
            fake.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        );
        let old = sc.spawn_realm(&system(9, 1), T).expect("the realm to stop");
        let (home, away) = (system(9, 2).child(ship(1)), system(1, 77).child(ship(1)));
        let hull = sc.spawn_realm(&home, T).expect("the realm to move");
        ticks(&sc, 2);
        fake.runs(old, 9_000);
        fake.runs(hull, 9_001);
        assert_eq!(ended(&sc), Vec::new());
        ticks(&sc, 1);
        assert_eq!(fake.started(), vec![old, hull]);
        ticks(&sc, 1);
        let (before, asked) = (disk.commits(), disk.questions());
        let waited = disk.waits(); // the boot's own: it reads the records only when both disks have them

        // The tick: ten launches, one stop, one move.
        let ten: Vec<NodeId> = (1..=10)
            .map(|s| sc.spawn_realm(&system(1, s), T).expect("spawn"))
            .collect();
        sc.kill_realm(old).expect("stop");
        sc.move_realms(&BTreeMap::from([(
            ship(1).to_realm_id(),
            away.path().clone(),
        )]));
        assert_eq!(disk.commits(), before, "an order commits nothing by itself");
        let rows = sc.send_orders();
        assert_eq!(disk.commits(), before + 1, "one commit for all of the tick");
        let written = rows.iter().filter(|(key, row)| store.get(key) == *row);
        assert_eq!(
            (rows.len(), written.count()),
            (12, 12),
            "the rows for the second copy are those of the commit: ten records, the moved one and the water"
        );
        assert_eq!(disk.waits(), waited, "the tick waits for no disk");
        assert_eq!(disk.questions(), asked + 1, "one question to the disk");
        assert_eq!(
            fake.started(),
            vec![old, hull],
            "no start before its record is on the disk"
        );
        assert_eq!(
            fake.stopped(),
            vec![old],
            "a stop needs no record of this ledger"
        );
        assert_eq!(record(&store, hull).expect("its record").coord, away);

        // The disk is behind: five more orders make no commit, and nothing starts.
        disk.hold(true);
        let five: Vec<NodeId> = (11..=15)
            .map(|s| sc.spawn_realm(&system(1, s), T).expect("spawn"))
            .collect();
        let rows = [(); 3].map(|()| sc.send_orders().len());
        assert_eq!(
            rows,
            [6, 0, 0],
            "the second copy gets five records and the water in their tick, also while this disk is behind"
        );
        assert_eq!(disk.commits(), before + 1);
        assert_eq!(fake.started(), vec![old, hull]);

        // The disk has the first commit: its ten starts leave in the order of their orders, and the five become the next.
        disk.hold(false);
        ticks(&sc, 1);
        assert_eq!(disk.commits(), before + 2);
        assert_eq!(fake.started()[2..], ten[..]);
        ticks(&sc, 1);
        assert_eq!(fake.started()[12..], five[..]);

        assert_eq!(
            disk.questions(),
            asked + 6,
            "one question a tick, also while the disk was behind"
        );

        // A tick that ordered nothing commits nothing and asks the disk nothing.
        ticks(&sc, 5);
        assert_eq!(disk.commits(), before + 2);
        assert_eq!(disk.questions(), asked + 6);
        assert_eq!(disk.waits(), waited);
    }

    /// ★ GATE 2, G-LAUNCH-WORDS (F8-14b; the step 1 plan's §3.116 item 4): each node that ended is named once, by
    /// `take_ended` and by nothing else, and its record, its place in the index and `retired` change in that call.
    #[test]
    fn g_launch_words_each_end_is_said_once_and_changes_everything_in_one_step() {
        let fake = FakeBackend::default();
        let disk = Disk::default();
        let store = MemStore::new();
        let sc = SpawnCore::new(
            disk.ledger(store.clone()),
            &mut MemStore::new(),
            fake.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        );
        let runs = sc.spawn_realm(&system(1, 1), T).expect("one that crashes");
        let fails = sc
            .spawn_realm(&system(1, 2), T)
            .expect("one that never comes up");
        let stops = sc
            .spawn_realm(&system(1, 3), T)
            .expect("one that is stopped");
        ticks(&sc, 2);
        let early = sc
            .spawn_realm(&system(1, 4), T)
            .expect("one that is stopped before its start left");
        sc.kill_realm(early).expect("stop it at once");
        fake.runs(runs, 9_001);
        fake.runs(stops, 9_003);
        fake.ends(fails, "fork: EAGAIN");
        assert!(
            !sc.retired(fails),
            "a word changes nothing before it is taken"
        );
        assert!(!sc.retired(early));

        // The launch that failed and the one that never left, each with its reason.
        assert_eq!(
            sc.take_ended(),
            vec![
                EndedNode {
                    node: early,
                    reason: "its stop came before its start left".to_owned(),
                },
                EndedNode {
                    node: fails,
                    reason: "fork: EAGAIN".to_owned(),
                },
            ]
        );
        assert!(sc.retired(fails));
        assert!(sc.retired(early));
        assert_eq!(ended(&sc), Vec::new(), "each end is said once");
        ticks(&sc, 2);
        assert_eq!(
            fake.started(),
            vec![runs, fails, stops],
            "a start that was taken back never leaves"
        );
        assert_eq!(
            fake.stopped(),
            Vec::new(),
            "no process of it, so no stop leaves either"
        );

        // The records: the numbers of the two that run, and none of the two that ended.
        assert_eq!(record(&store, runs).expect("runs").pid, Some(9_001));
        assert_eq!(record(&store, stops).expect("stops").pid, Some(9_003));
        assert!(record(&store, fails).is_none());
        assert!(record(&store, early).is_none());

        // A stop: the node is not among the live ones at once, and it retires at its word.
        sc.kill_realm(stops).expect("stop");
        assert_eq!(sc.live_nodes(), BTreeSet::from([runs]));
        assert!(!sc.retired(stops), "its process still closes its store");
        ticks(&sc, 2);
        assert!(
            record(&store, stops).is_some(),
            "its record stays until its word"
        );
        fake.ends(stops, "exit 0");
        fake.ends(runs, "signal 9");
        assert_eq!(ended(&sc), vec![stops, runs]);
        assert!(sc.retired(stops));
        assert!(sc.retired(runs));
        assert_eq!(sc.ended_count(), 4);

        // The backend forgets a node when the disk has the delete of its record, and not before: the two that ended first
        // are forgotten; the two of now wait for their commit.
        assert_eq!(fake.forgotten(), vec![early, fails]);
        disk.hold(false);
        ticks(&sc, 1);
        disk.hold(true);
        ticks(&sc, 3);
        assert_eq!(
            fake.forgotten(),
            vec![early, fails],
            "the disk has no delete of them yet"
        );
        disk.hold(false);
        ticks(&sc, 1);
        assert_eq!(fake.forgotten(), vec![early, fails, stops, runs]);

        // Late words about nodes that are gone, and words about a stranger, change nothing.
        fake.runs(runs, 1);
        fake.ends(runs, "again");
        fake.ends(NodeId(9_999), "a stranger");
        assert_eq!(ended(&sc), Vec::new());
        ticks(&sc, 2);
        assert_eq!(store.scan(&rlm_launch_prefix()), Vec::new());
        assert_eq!(sc.ended_count(), 4);
    }

    #[test]
    fn a_failed_launch_burns_its_id_and_its_ports() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        let a = sc.spawn_realm(&system(1, 1), T).expect("ordered");
        ticks(&sc, 2);
        fake.ends(a, "fork: EAGAIN");
        assert_eq!(ended(&sc), vec![a]);
        assert_eq!(sc.live_nodes(), BTreeSet::new());

        // The burned id/port pair is retired — the next spawn lands strictly above them (F2): id 1001, and
        // bind 42002 (the failed spawn consumed the 42000/42001 pair).
        let next = sc.spawn_realm(&system(1, 2), T).expect("retry spawns");
        assert_eq!(next, NodeId(1_001));
        assert_eq!(fake.booked()[1], (NodeId(1_001), addr(42_002)));
    }

    #[test]
    fn a_stop_answers_by_what_the_node_is() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        let a = sc.spawn_realm(&system(1, 1), T).expect("spawn");
        ticks(&sc, 2);

        assert_eq!(sc.kill_realm(a), Ok(()));
        assert_eq!(
            fake.stopped(),
            Vec::new(),
            "the stop leaves at the end of the tick"
        );
        ticks(&sc, 1);
        assert_eq!(fake.stopped(), vec![a]);
        assert_eq!(sc.live_nodes(), BTreeSet::new());

        // A stop of a node that stops, and of one that ended: killed already. A stop of a stranger: unknown.
        assert_eq!(sc.kill_realm(a), Err(SpawnError::AlreadyKilled(a)));
        fake.ends(a, "exit 0");
        assert_eq!(ended(&sc), vec![a]);
        assert_eq!(sc.kill_realm(a), Err(SpawnError::AlreadyKilled(a)));
        assert_eq!(
            sc.kill_realm(NodeId(9_999)),
            Err(SpawnError::UnknownNode(NodeId(9_999)))
        );
        assert_eq!(
            sc.kill_realm(NodeId(2)),
            Err(SpawnError::UnknownNode(NodeId(2))),
            "an anchor below the band is not this launcher's"
        );
        ticks(&sc, 1);
        assert_eq!(fake.stopped(), vec![a], "one stop leaves once");
    }

    #[test]
    fn only_a_node_of_the_mint_band_retires() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        let a = sc.spawn_realm(&system(1, 1), T).expect("spawn a");
        assert!(!sc.retired(a));
        assert!(
            !sc.retired(NodeId(2)),
            "an anchor below the band is never retired here"
        );
        assert!(!sc.retired(NodeId(1_001)), "not minted yet");
    }

    #[test]
    fn the_launch_water_reader_says_none_on_a_virgin_ledger_and_the_cursor_after() {
        assert_eq!(launch_water(&MemStore::new()), None);
        assert_eq!(
            launch_water(&store_with_water(1_005, 42_010)),
            Some((1_005, 42_010))
        );
    }

    /// Two shards of one realm side by side: a new child's peer book names the newer one, a node that stops is no peer, and
    /// the end of the older one leaves the newer one in the index.
    #[test]
    fn the_newest_shard_of_a_path_that_no_stop_names_answers() {
        let fake = FakeBackend::default();
        let sc = core(&fake, tuning(1_000, 42_000));
        let parent = system(1, 1);
        let at =
            |sc: &SpawnCore<FakeBackend>| sc.lock().live.at(parent.path()).map(|(node, _)| node);
        let first = sc.spawn_realm(&parent, T).expect("the first");
        let second = sc.spawn_realm(&parent, T).expect("the second");
        ticks(&sc, 2);
        let both = at(&sc);
        sc.kill_realm(second).expect("the second stops");
        let one = at(&sc);
        let third = sc.spawn_realm(&parent, T).expect("the third");
        ticks(&sc, 2);
        fake.ends(first, "exit 0");
        fake.ends(second, "exit 0");
        assert_eq!(ended(&sc), vec![first, second]);
        let after = at(&sc);
        sc.kill_realm(third).expect("the third stops");
        assert_eq!(
            (both, one, after, at(&sc)),
            (Some(second), Some(first), Some(third), None)
        );
        // A child of the path that starts now dials nobody: its parent stops.
        let _ = sc
            .spawn_realm(&parent.child(ship(1)), T)
            .expect("a child of the path");
        ticks(&sc, 2);
        assert_eq!(fake.specs()[3].peers, Vec::new());
    }

    /// The paths of `realm` that the kernel's records name, and the path of each of `nodes`.
    fn named(
        sc: &SpawnCore<FakeBackend>,
        realm: RealmId,
        nodes: &[NodeId],
    ) -> (Vec<RealmPath>, Vec<Option<RealmPath>>) {
        (
            sc.paths_of(realm).into_iter().collect(),
            nodes.iter().map(|node| sc.path_of(*node)).collect(),
        )
    }

    /// ★ THE LAUNCH RECORDS OF A MOVE (the ruler switch, slice 4; F8-14a, the step 1 plan's §3.115 item 3 (c)). A carrier
    /// C flies from System 1 to System 2 of one galaxy, with the small ship S in its bay; System 1's shard and the shard
    /// of another ship D there stay. D's shard stops while C moves. Required, exact:
    /// - before the move the records name one path of C, `System 1 / C`, and each node its own path;
    /// - after it C's record and S's record name System 2, by one commit of the store and no wait for the disk, and the
    ///   other two did not change;
    /// - a second call for the same move writes nothing;
    /// - a restart adopts each realm at the path that its record names.
    #[test]
    fn a_move_writes_the_record_of_each_shard_under_the_realm_and_a_restart_reads_them() {
        let (fake, disk, store) = (FakeBackend::default(), Disk::default(), MemStore::new());
        let sc = SpawnCore::new(
            disk.ledger(store.clone()),
            &mut MemStore::new(),
            fake.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        );
        let waited = disk.waits(); // the boot's own
        let (from, to) = (system(1, 1), system(1, 2));
        let (carrier, small, other) = (ship(1), ship(2), ship(3));
        let coords = [
            from.clone(),
            from.child(carrier),
            from.child(carrier).child(small),
            from.child(other),
        ];
        let nodes = coords
            .clone()
            .map(|coord| sc.spawn_realm(&coord, T).expect("spawn"));
        ticks(&sc, 2);
        sc.kill_realm(nodes[3])
            .expect("the other ship's shard stops");
        let at = |coord: &RealmCoord| Some(coord.path().clone());
        let realm = carrier.to_realm_id();
        let place = to.child(carrier);
        let landed = BTreeMap::from([(realm, place.path().clone())]);
        let before = named(&sc, realm, &nodes);
        let commits = disk.commits();
        sc.move_realms(&landed);
        let after = named(&sc, realm, &nodes);
        ticks(&sc, 1);
        let moved = disk.commits();
        sc.move_realms(&landed);
        ticks(&sc, 1);
        let moved_to = [
            at(&from),
            at(&place),
            at(&place.child(small)),
            at(&from.child(other)),
        ];
        assert_eq!(
            (before, after.clone(), moved, disk.commits(), disk.waits()),
            (
                (
                    vec![from.child(carrier).path().clone()],
                    coords.iter().map(at).collect()
                ),
                (vec![place.path().clone()], moved_to.to_vec()),
                commits + 1,
                commits + 1,
                waited
            ),
            "(the names before; the names after; the commits after the move and after the same move again; the waits)"
        );
        let next = over(store, &FakeBackend::default());
        assert_eq!(
            named(&next, realm, &nodes),
            after,
            "the restart reads the records"
        );
        assert_eq!(
            next.path_of(NodeId(9_999)),
            None,
            "a node with no record here"
        );
    }

    /// The restart judges each record once: a node that lives is a launched node again, whether or not its record names
    /// its number; the record of a node that ended goes, and the node is retired.
    ///
    /// **Example.** The orchestrator dies just after it started the galaxy's computer, before the record named its
    /// number. The next orchestrator finds the computer by the record and the lock, and starts no second one.
    #[test]
    fn rehydrate_judges_each_record_once_rebooks_the_living_and_retires_the_rest() {
        let store = MemStore::new();
        let (a, b, c) = {
            let fake = FakeBackend::default();
            let sc = over(store.clone(), &fake);
            let a = sc.spawn_realm(&system(1, 1), T).expect("spawn a");
            let b = sc.spawn_realm(&system(1, 2), T).expect("spawn b");
            let c = sc.spawn_realm(&system(1, 3), T).expect("spawn c");
            ticks(&sc, 2);
            fake.runs(a, 9_001);
            fake.runs(c, 9_003);
            assert_eq!(ended(&sc), Vec::new());
            ticks(&sc, 1);
            (a, b, c)
        }; // the orchestrator "dies": RAM gone, the committed store survives.

        let fresh = FakeBackend::default();
        fresh.gone(c);
        let sc = over(store.clone(), &fresh);
        assert_eq!(
            fresh.adopted(),
            vec![(a, Some(9_001)), (b, None), (c, Some(9_003))]
        );
        assert_eq!(sc.live_nodes(), BTreeSet::from([a, b]));
        assert_eq!(sc.live_slots()[&b].coord(), &system(1, 2));
        assert_eq!(fresh.booked(), vec![(a, addr(42_000)), (b, addr(42_002))]);
        assert!(sc.retired(c));
        assert_eq!(ended(&sc), Vec::new(), "the boot's judgement is no word");
        assert_eq!(fresh.forgotten(), Vec::new());
        ticks(&sc, 1);
        assert!(record(&store, c).is_none());
        ticks(&sc, 1);
        assert_eq!(fresh.forgotten(), vec![c], "its record is gone");
        assert_eq!(record(&store, a).expect("a").pid, Some(9_001));

        // A survivor is stopped as any other node, and the F2 water resumed past all three.
        sc.kill_realm(b).expect("stop b");
        ticks(&sc, 1);
        assert_eq!(fresh.stopped(), vec![b]);
        assert_eq!(fresh.started(), Vec::new(), "no survivor starts again");
        let d = sc.spawn_realm(&system(1, 4), T).expect("spawn d");
        assert_eq!(d, NodeId(1_003));
    }

    #[test]
    fn rehydrate_resumes_past_deleted_survivors_never_maxplusone() {
        let store = MemStore::new();
        {
            let fake = FakeBackend::default();
            let sc = over(store.clone(), &fake);
            sc.spawn_realm(&system(1, 1), T).expect("spawn a"); // 1_000
            sc.spawn_realm(&system(1, 2), T).expect("spawn b"); // 1_001
            let c = sc.spawn_realm(&system(1, 3), T).expect("spawn c"); // 1_002
            ticks(&sc, 2);
            fake.ends(c, "exit 1");
            assert_eq!(ended(&sc), vec![c]); // the record of 1_002 deleted
            ticks(&sc, 1);
        }

        // Only A,B survive in the ledger; C's intent is gone. max(survivors)+1 would WRONGLY be 1_002.
        let sc = over(store, &FakeBackend::default());
        assert_eq!(
            sc.live_nodes(),
            BTreeSet::from([NodeId(1_000), NodeId(1_001)])
        );
        // The durable high-water resumes at 1_003 — strictly above C, the retired id, not above the
        // surviving max. This is the F2 guarantee a `max(survivors)+1` allocator would violate.
        let d = sc.spawn_realm(&system(1, 4), T).expect("spawn d");
        assert_eq!(d, NodeId(1_003));
    }

    /// A disk that holds `records` (each node with its realm and its number) and the water `(next_node, next_port)`.
    fn disk_with(records: &[(NodeId, RealmCoord, Option<u32>)], water: (u64, u32)) -> MemStore {
        let mut store = store_with_water(water.0, water.1);
        for (node, coord, pid) in records {
            let record = LaunchIntent {
                pid: *pid,
                ..live_slot(coord.clone(), 42_000).record
            };
            let record = LaunchIntent {
                node: *node,
                ..record
            };
            store.put(&rlm_launch_store_key(*node), &encode(&record));
        }
        store.commit();
        store
    }

    /// ★ THE TWO COPIES OF THE RECORDS BECOME ONE (the step 1 plan's §3.116 item 8). The launcher's disk names the nodes
    /// 1 000 and 1 001 and holds the water of an older day with a higher port; the orchestrator's own store names 1 001
    /// (at an older place, with no number) and 1 002, and it holds the newer water. Required, exact: the restart judges
    /// the three nodes, 1 001 as the launcher's disk names it; both disks hold the same rows; and the next start gets the
    /// higher id and the higher port.
    ///
    /// **Example.** The operator puts a copy of yesterday's launch file back. The star system whose computer was started
    /// this morning keeps that computer.
    #[test]
    fn a_restart_joins_the_two_copies_of_the_records() {
        let [a, b, c] = [1_000, 1_001, 1_002].map(NodeId);
        let ledger = disk_with(
            &[(a, system(1, 1), Some(7)), (b, system(1, 2), Some(8))],
            (1_002, 42_010),
        );
        let main = disk_with(
            &[(b, system(9, 2), None), (c, system(1, 3), Some(9))],
            (1_003, 42_006),
        );
        let fake = FakeBackend::default();
        let sc = SpawnCore::new(
            LaunchStore::synchronous(Box::new(ledger.clone())),
            &mut main.clone(),
            fake.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        );
        assert_eq!(
            fake.adopted(),
            vec![(a, Some(7)), (b, Some(8)), (c, Some(9))]
        );
        assert_eq!(sc.live_slots()[&b].coord(), &system(1, 2));
        assert_eq!(main.scan(&[]), ledger.scan(&[]), "one set of rows");
        assert_eq!(main.scan(&[]).len(), 4, "three records and the water");
        let next = sc.spawn_realm(&system(1, 4), T).expect("spawn");
        assert_eq!(
            (next, sc.addr_of(next).map(|(_, port)| port)),
            (NodeId(1_003), Some(42_010))
        );
    }

    /// ★ A STRANGER (the step 1 plan's §3.116 item 8): both files were lost, and a shard of the earlier life runs under the
    /// id 1 004. Required, exact: the next start gets the id 1 005; the stranger is never retired, so the reaper takes no
    /// key of it; and the raised water is on the disk with the next commit, so its id does not come back after its end.
    ///
    /// **Example.** The operator deletes the orchestrator's folder while a star system's computer runs. The next cluster
    /// gives that computer's number to nobody, and it takes nothing away from it.
    #[test]
    fn a_stranger_keeps_its_id_and_is_never_retired() {
        let store = MemStore::new();
        let fake = FakeBackend::default();
        let stranger = NodeId(1_004);
        fake.g().strangers.push(stranger);
        let sc = over(store.clone(), &fake);
        ticks(&sc, 1);
        assert!(!sc.retired(stranger));
        assert_eq!(sc.live_nodes(), BTreeSet::new(), "no record, so no slot");
        assert_eq!(
            launch_water(&store),
            Some((1_005, 42_000)),
            "the raised water is on the disk"
        );

        // The stranger ended, and the orchestrator starts again.
        let next = over(store, &FakeBackend::default());
        assert_eq!(
            next.spawn_realm(&system(1, 1), T).expect("spawn"),
            NodeId(1_005)
        );
    }

    /// What was ordered and is not on the disk is lost with the orchestrator, and no process of it ever ran.
    #[test]
    fn an_order_that_the_disk_never_had_leaves_no_process_and_no_record() {
        let store = MemStore::new();
        let fake = FakeBackend::default();
        {
            let sc = over(store.clone(), &fake);
            sc.spawn_realm(&system(1, 1), T).expect("ordered");
        }
        assert_eq!(fake.started(), Vec::new());
        let sc = over(store, &fake);
        assert_eq!(sc.live_nodes(), BTreeSet::new());
        let a = sc.spawn_realm(&system(1, 1), T).expect("ordered again");
        assert_eq!(a, NodeId(1_000), "nothing ran under the id, so it is free");
    }

    /// ★ G-PORTS (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): THE PORTS GO ROUND. A band of eight pairs
    /// serves 10 000 starts. A draw says how many shards run at one time, from none to seven, and which one ends next.
    /// Some of them are told to stop long before they end. The orchestrator starts again after each 1 000 starts.
    /// Required at each start: the first pair behind the last one given, round the band, that no shard holds, from the
    /// order of its start to the word of its end. PREDICTED on the code before: FAILS at the ninth start.
    ///
    /// **Example.** Fifty ships with their computers start each hour. Before, no star system, planet or ship could
    /// start after ten hours. Now the ports of the ships that landed serve the next ones.
    #[test]
    fn g_ports_a_ten_thousand_starts_go_round_a_band_of_eight_pairs() {
        const PAIRS: u16 = 8;
        let band = banded_tuning(1_000, 42_000, 42_000 + 2 * u32::from(PAIRS));
        let (ledger, main) = (MemStore::new(), MemStore::new());
        let fake = FakeBackend::default();
        let life = || {
            SpawnCore::new(
                LaunchStore::synchronous(Box::new(ledger.clone())),
                &mut main.clone(),
                fake.clone(),
                band,
                Vec::new(),
            )
        };
        let mut seed = 1u64;
        let mut draw = |of: usize| {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            usize::try_from(seed >> 33).expect("a small number") % of
        };
        // One tick's orders, with the rows of the second copy written as the orchestrator writes them.
        let tick = |sc: &SpawnCore<FakeBackend>| {
            let mut copy = main.clone();
            for (key, row) in sc.send_orders() {
                match row {
                    Some(row) => copy.put(&key, &row),
                    None => copy.delete(&key),
                }
            }
            copy.commit();
        };
        let mut sc = life();
        let (mut held, mut last): (BTreeMap<u16, NodeId>, u16) = (BTreeMap::new(), PAIRS - 1);
        let (mut starts, mut most) = (0u64, 0);
        while starts < 10_000 {
            let wanted = draw(usize::from(PAIRS));
            while held.len() > wanted {
                let pair = *held.keys().nth(draw(held.len())).expect("a held pair");
                let node = held[&pair];
                let _ = sc.kill_realm(node); // it may be told already
                tick(&sc);
                if draw(3) == 0 {
                    break; // it still closes its store
                }
                fake.ends(node, "exit");
                assert_eq!(ended(&sc), [node]);
                let _ = held.remove(&pair);
            }
            while held.len() < wanted {
                let behind = (1..=PAIRS).map(|step| (last + step) % PAIRS);
                let free = behind.into_iter().find(|pair| !held.contains_key(pair));
                last = free.expect("fewer than eight run");
                let node = sc.spawn_realm(&system(1, starts), T).expect("a free pair");
                let given = fake.g().booked.last().copied();
                assert_eq!(
                    given,
                    Some((NodeId(1_000 + starts), addr(42_000 + 2 * last))),
                    "[G-PORTS] the pair of the start {starts}, beside {held:?}"
                );
                let _ = held.insert(last, node);
                (starts, most) = (starts + 1, most.max(held.len()));
                if starts % 1_000 == 0 {
                    tick(&sc);
                    tick(&sc);
                    sc = life();
                    assert_eq!(sc.live_slots().len(), held.len(), "(each of them runs on)");
                }
            }
            tick(&sc);
            tick(&sc);
        }
        assert_eq!(most, 7, "(the draw reaches seven at one time)");
    }

    /// ★ G-PORTS: A FULL BAND REFUSES, LOUD, AND ONE END FREES A PAIR. Two bands: one of two pairs far under the last
    /// port, and one of a single pair at the last two ports that exist. Required: with a shard on each pair the next
    /// start is refused, names the band and burns no number; it is refused too while one of the shards still closes its
    /// store; it gets that shard's pair after the word of the end. PREDICTED on the code before: FAILS after the word.
    #[test]
    fn g_ports_b_a_full_band_refuses_loudly_and_one_end_frees_a_pair() {
        let last = tuning(1_000, u16::MAX - 1);
        for (band, pairs) in [(banded_tuning(1_000, 42_000, 42_004), 2), (last, 1)] {
            let fake = FakeBackend::default();
            let sc = core(&fake, band);
            for number in 0..pairs {
                let node = sc.spawn_realm(&system(1, number), T).expect("a pair");
                assert_eq!(node, NodeId(1_000 + number));
            }
            let start = || sc.spawn_realm(&system(1, 9), T);
            let while_all_run = start();
            ticks(&sc, 2);
            sc.kill_realm(NodeId(1_000)).expect("a stop");
            ticks(&sc, 1);
            let while_one_closes = start();
            fake.ends(NodeId(1_000), "exit");
            assert_eq!(ended(&sc), [NodeId(1_000)]);
            let after_its_end = start();
            let (first, limit) = (band.first_port, band.port_limit);
            let refused = Err(SpawnError::LaunchFailed {
                reason: format!(
                    "no free pair of ports in the band [{first}, {limit}): a launched shard holds each one"
                ),
            });
            let next = NodeId(1_000 + pairs);
            assert_eq!(
                (
                    while_all_run,
                    while_one_closes,
                    after_its_end,
                    fake.g().booked.last()
                ),
                (
                    refused.clone(),
                    refused,
                    Ok(next),
                    Some(&(next, addr(first)))
                ),
                "[G-PORTS] (a start while all of them run; while one closes; after its end; the pair)"
            );
        }
    }

    /// ★ G-PORTS: A BAND THAT AN OLDER BUILD USED UP SERVES AGAIN, and so does a mark outside the band. The mark on the
    /// disk stands at the end of the band, under its first port, or far above it. Required: the next start gets the
    /// first pair of the band, and its number follows the last one that was given. PREDICTED on the code before: FAILS
    /// (it refuses the start, and it refuses to boot at the two others).
    #[test]
    fn g_ports_c_a_mark_at_the_end_of_the_band_or_outside_it_starts_the_round_again() {
        for mark in [42_016, 41_000, 42_100, u32::MAX] {
            let fake = FakeBackend::default();
            let sc = SpawnCore::new(
                LaunchStore::synchronous(Box::new(store_with_water(1_500, mark))),
                &mut MemStore::new(),
                fake.clone(),
                banded_tuning(1_000, 42_000, 42_016),
                Vec::new(),
            );
            assert_eq!(sc.spawn_realm(&system(1, 1), T), Ok(NodeId(1_500)));
            let given = fake.booked();
            assert_eq!(given, [(NodeId(1_500), addr(42_000))], "the mark {mark}");
        }
    }

    /// ★ G-PORTS: A BAND THAT MOVED GOES ROUND THE SHARDS THAT STILL RUN. An operator moves the band by one port while
    /// a shard runs on 42 002 and 42 003, so that shard stands on one port of each of two pairs of the new band.
    /// Required: the starts get the pairs behind the mark that touch none of its ports; then the band is full until the
    /// shard ends.
    /// PREDICTED on the code before: FAILS (it gives 42 004, which is in the middle of a pair).
    #[test]
    fn g_ports_d_a_band_that_moved_goes_round_the_shards_that_still_run() {
        let store = MemStore::new();
        let fake = FakeBackend::default();
        let life = |first_port: u16, limit: u32| {
            SpawnCore::new(
                LaunchStore::synchronous(Box::new(store.clone())),
                &mut MemStore::new(),
                fake.clone(),
                banded_tuning(1_000, first_port, limit),
                Vec::new(),
            )
        };
        let sc = life(42_000, 42_004);
        for number in 0..2 {
            let _ = sc.spawn_realm(&system(1, number), T).expect("a pair");
        }
        ticks(&sc, 2);
        fake.ends(NodeId(1_000), "exit");
        assert_eq!(ended(&sc), [NodeId(1_000)]);
        ticks(&sc, 2);
        let sc = life(42_001, 42_009);
        let port_of = |started: Result<NodeId, SpawnError>| {
            let node = started.ok()?;
            Some(sc.addr_of(node).expect("it runs").1)
        };
        let mut ports: Vec<Option<u16>> = (2..5)
            .map(|number| port_of(sc.spawn_realm(&system(1, number), T)))
            .collect();
        fake.ends(NodeId(1_001), "exit");
        assert_eq!(ended(&sc), [NodeId(1_001)]);
        ports.extend((5..8).map(|number| port_of(sc.spawn_realm(&system(1, number), T))));
        let wanted = [
            Some(42_005),
            Some(42_007),
            None,
            Some(42_001),
            Some(42_003),
            None,
        ];
        assert_eq!(
            ports, wanted,
            "[G-PORTS] three starts beside the shard, three after its end"
        );
    }

    #[test]
    #[should_panic(expected = "holds no pair of ports")]
    fn an_inverted_band_cannot_be_constructed() {
        // RLM 5f-4g: port_limit < first_port is a misconfiguration: the band holds no pair, so construction refuses
        // loudly rather than yielding a dead allocator.
        let _ = core(
            &FakeBackend::default(),
            banded_tuning(1_000, 42_000, 41_000),
        );
    }

    /// Build a `MemStore` carrying a single durable high-water record (the F2 resume cursor) for the
    /// band-guard `#[should_panic]` proofs.
    fn store_with_water(next_node: u64, next_port: u32) -> MemStore {
        let store = MemStore::new();
        let retained = store.clone();
        let mut s = store;
        s.put(
            &rlm_water_store_key(),
            &encode(&WaterMark {
                next_node,
                next_port,
            }),
        );
        s.commit();
        retained
    }

    #[test]
    #[should_panic(expected = "port_limit exceeds the u16 port space")]
    fn a_port_limit_above_the_u16_space_is_rejected_at_construction() {
        // RLM 5f-4g: a hand-rolled tuning whose band end exceeds 65536 would silently wrap the `as u16` mint
        // casts to port 0 — rejected LOUDLY at construction instead.
        let _ = core(
            &FakeBackend::default(),
            banded_tuning(1_000, 65_000, 70_000),
        );
    }

    #[test]
    fn a_launch_record_names_the_cookie_and_the_ports_before_the_start_and_the_number_after_it() {
        let store = MemStore::new();
        let fake = FakeBackend::default();
        let sc = over(store.clone(), &fake);
        let a = sc.spawn_realm(&system(1, 1), T).expect("spawn");
        ticks(&sc, 1);
        assert_eq!(fake.started(), Vec::new());
        let before = record(&store, a).expect("on the disk before its start leaves");
        assert_eq!(before.cookie, IncarnationCookie(1_000));
        assert_eq!(before.pid, None);
        assert_eq!((before.port, before.probe_port), (42_000, 42_001));
        ticks(&sc, 1);
        assert_eq!(fake.started(), vec![a]);
        fake.runs(a, 9_001);
        assert_eq!(ended(&sc), Vec::new());
        ticks(&sc, 1);
        let after = record(&store, a).expect("the same record");
        assert_eq!(after.pid, Some(9_001));
        assert_eq!(after.cookie, before.cookie);
        assert_eq!((after.port, after.probe_port), (42_000, 42_001));
    }

    #[test]
    fn water_only_resumes_the_cursor_but_recovers_no_live_children() {
        // RLM 5e-5 D6 CONTROL substrate: a store carrying an ADVANCED water + one survivor. `water_only` resumes the F2
        // cursor ABOVE the survivor (so F2 still holds — NO id-reuse) but DELIBERATELY skips the survivor pass, so
        // nothing is recovered live / adopted / booked.
        let store = MemStore::new();
        {
            let sc = over(store.clone(), &FakeBackend::default());
            sc.spawn_realm(&system(1, 1), T).expect("spawn");
            ticks(&sc, 2);
        }

        let fresh = FakeBackend::default();
        let sc = SpawnCore::water_only(
            LaunchStore::synchronous(Box::new(store)),
            &mut MemStore::new(),
            fresh.clone(),
            tuning(1_000, 42_000),
            Vec::new(),
        );

        // The deliberate skip: NO slot, NO seed entry, NO adopt, NO booking — the empty seed is what
        // makes a re-issued spawn a genuine double-spawn (the falsifiable twin of the adopt path).
        assert_eq!(sc.live_nodes(), BTreeSet::new());
        assert_eq!(
            sc.launch_ledger_seed(),
            crate::rlm_runtime::LaunchSeed::new()
        );
        assert_eq!(fresh.adopted(), Vec::new());
        assert_eq!(fresh.booked(), Vec::new());

        // But the F2 cursor RESUMED past the survivor (the Some arm of `read_water`) — the next mint is
        // strictly ABOVE 1000, never a reuse of the survivor's id.
        let n = sc.spawn_realm(&system(1, 2), T).expect("spawn");
        assert_eq!(n, NodeId(1_001));
    }

    #[test]
    fn water_only_over_a_virgin_store_starts_at_genesis() {
        // The `read_water` None arm: a virgin store yields the genesis cursors (base id/port), same as `new`.
        let sc = SpawnCore::water_only(
            LaunchStore::synchronous(Box::new(MemStore::new())),
            &mut MemStore::new(),
            FakeBackend::default(),
            tuning(1_000, 42_000),
            Vec::new(),
        );
        assert_eq!(sc.live_nodes(), BTreeSet::new());
        let n = sc.spawn_realm(&system(1, 1), T).expect("spawn");
        assert_eq!(n, NodeId(1_000));
    }

    #[test]
    fn two_coords_sharing_a_lowered_leaf_get_distinct_full_path_ledger_rows() {
        // RLM 5e-5 D2 (Tier-A, authoritative): `system(2,7)` and `system(3,7)` both LOWER to
        // `RealmId::System(7)` (the single-galaxy-lossy aliasing, D-41-gated). The launch ledger is
        // FULL-`RealmPath`-keyed, so the two spawns get DISTINCT rows — no cross-galaxy double-spawn.
        let store = MemStore::new();
        let sc = over(store.clone(), &FakeBackend::default());

        // The lowered() collision is REAL (not a contrived fixture).
        assert_eq!(system(2, 7).lowered(), system(3, 7).lowered());

        sc.spawn_realm(&system(2, 7), T).expect("spawn a");
        sc.spawn_realm(&system(3, 7), T).expect("spawn b");
        ticks(&sc, 1);

        // The seed carries TWO distinct full-path keys (not one aliased entry).
        let seed = sc.launch_ledger_seed();
        assert_eq!(seed.len(), 2);
        assert!(seed.contains_key(system(2, 7).path()));
        assert!(seed.contains_key(system(3, 7).path()));

        // The durable ledger holds TWO rows decoding to the two DISTINCT full paths.
        let rows: BTreeSet<RealmPath> = read_records(&store)
            .into_iter()
            .map(|intent| intent.coord.path().clone())
            .collect();
        assert_eq!(
            rows,
            BTreeSet::from([system(2, 7).path().clone(), system(3, 7).path().clone()])
        );
        // The DIRECTORY-head aliasing (both → RealmId::System(7)) is by-design + D-41-gated — NOT asserted.
    }

    #[test]
    fn dev_tuning_is_loopback_with_documented_bases() {
        let t = SpawnTuning::dev();
        assert_eq!(t.first_node, 1_000);
        assert_eq!(t.first_port, 42_000);
        assert_eq!(t.bind_host, Ipv4Addr::LOCALHOST);
        // RLM 5f-4g: the raw default band is the WHOLE u16 space (exclusive end 65536), so the allocator is
        // byte-identical to pre-5f-4g — a demand LAUNCHER narrows this to a per-slot band.
        assert_eq!(t.port_limit, 65_536);
    }

    #[test]
    fn launch_ledger_seed_projects_live_into_the_reconciler_shape() {
        // RLM 5e-3b: the crash-recovery seed projector — slots (node→{coord,at_tick}) → path→{node→at_tick},
        // the exact LaunchLedger.minted shape the rebuilt reconciler is seeded with.
        let sc = core(&FakeBackend::default(), tuning(1_000, 42_000));
        let a = sc
            .spawn_realm(&system(1, 1), UniverseTick(5))
            .expect("spawn a");
        let b = sc
            .spawn_realm(&system(1, 2), UniverseTick(6))
            .expect("spawn b");
        let seed = sc.launch_ledger_seed();
        assert_eq!(seed.len(), 2);
        assert_eq!(
            seed[system(1, 1).path()],
            [(a, UniverseTick(5))].into_iter().collect()
        );
        assert_eq!(
            seed[system(1, 2).path()],
            [(b, UniverseTick(6))].into_iter().collect()
        );
    }

    // ---- closure_peers (RLM 5d VD_PEERS ancestor closure) ----------------------------------------

    /// A coord from a lineage of `(kind, seed)` levels.
    fn coord_of(levels: &[(RealmKindTag, u64)]) -> RealmCoord {
        RealmCoord::from_path(RealmPath::from_levels(
            levels
                .iter()
                .map(|(k, s)| RealmLevel::new(*k, *s))
                .collect(),
        ))
        .expect("a non-empty lineage has a leaf")
    }

    /// A live slot serving `coord`, bound at `addr(port)`.
    fn live_slot(coord: RealmCoord, port: u16) -> LiveSlot {
        LiveSlot {
            record: LaunchIntent {
                node: NodeId(0),
                coord,
                port,
                probe_port: port + 1,
                at_tick: T,
                cookie: IncarnationCookie(0),
                pid: None,
            },
            addr: addr(port),
            stage: Stage::Started,
        }
    }

    #[test]
    fn closure_peers_collects_live_ancestors_leaf_to_root_then_anchors() {
        let leaf = coord_of(&[
            (RealmKindTag::Universe, 0),
            (RealmKindTag::Galaxy, 2),
            (RealmKindTag::System, 7),
        ]);
        let galaxy = coord_of(&[(RealmKindTag::Universe, 0), (RealmKindTag::Galaxy, 2)]);
        let universe = coord_of(&[(RealmKindTag::Universe, 0)]);
        let sibling = coord_of(&[
            (RealmKindTag::Universe, 0),
            (RealmKindTag::Galaxy, 2),
            (RealmKindTag::System, 8),
        ]);
        let mut live = LiveNodes::default();
        live.insert(NodeId(10), live_slot(galaxy, 5_010)); // Galaxy ancestor — INCLUDED
        live.insert(NodeId(11), live_slot(universe, 5_011)); // Universe ancestor — INCLUDED
        live.insert(NodeId(12), live_slot(sibling, 5_012)); // sibling System — EXCLUDED
        live.insert(NodeId(13), live_slot(leaf.clone(), 5_013)); // the leaf itself — EXCLUDED (never books self)
        let anchors = vec![(NodeId(1), addr(9_001)), (NodeId(2), addr(9_002))];

        // Ancestors leaf→root (Galaxy then Universe), THEN the anchors; no sibling, no self.
        assert_eq!(
            closure_peers(&leaf, &live, &anchors),
            vec![
                (NodeId(10), addr(5_010)),
                (NodeId(11), addr(5_011)),
                (NodeId(1), addr(9_001)),
                (NodeId(2), addr(9_002)),
            ]
        );
    }

    #[test]
    fn closure_peers_on_a_root_coord_is_just_the_anchors() {
        // A root coord has NO parent → the walk runs zero iterations; a live descendant is ignored.
        let root = coord_of(&[(RealmKindTag::Universe, 0)]);
        let descendant = coord_of(&[(RealmKindTag::Universe, 0), (RealmKindTag::Galaxy, 2)]);
        let mut live = LiveNodes::default();
        live.insert(NodeId(10), live_slot(descendant, 5_010));
        let anchors = vec![(NodeId(1), addr(9_001))];
        assert_eq!(
            closure_peers(&root, &live, &anchors),
            vec![(NodeId(1), addr(9_001))]
        );
    }

    #[test]
    fn closure_peers_skips_an_ancestor_not_yet_live() {
        // D3: an ancestor walked but ABSENT from `live` contributes nothing (the not-found arm). Only the
        // Galaxy ancestor is live; the Universe ancestor is missing.
        let leaf = coord_of(&[
            (RealmKindTag::Universe, 0),
            (RealmKindTag::Galaxy, 2),
            (RealmKindTag::System, 7),
        ]);
        let galaxy = coord_of(&[(RealmKindTag::Universe, 0), (RealmKindTag::Galaxy, 2)]);
        let mut live = LiveNodes::default();
        live.insert(NodeId(10), live_slot(galaxy, 5_010));
        let anchors = vec![(NodeId(1), addr(9_001))];
        // Galaxy included; Universe (absent) skipped; then the anchor.
        assert_eq!(
            closure_peers(&leaf, &live, &anchors),
            vec![(NodeId(10), addr(5_010)), (NodeId(1), addr(9_001))]
        );
    }
}
