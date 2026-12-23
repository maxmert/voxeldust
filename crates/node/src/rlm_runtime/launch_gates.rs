//! ★ THE GATES OF F8-14b: ORDERS, WORDS, AND ONE PROCESS FOR ONE REALM (ruling PH83; the step 1 plan's §3.116 item 4, gates
//! 4 to 8; written before their runs). A whole orchestrator runs here: its own systems in their order, its own commit at
//! the end of each tick, and the launcher's own core over a second store. Under the launcher stands a MACHINE of the test.
//! Its processes outlive the orchestrator, each of them starts, asks for its realm's key and ends as the test says, and the
//! launcher hears of it only by its words.
//!
//! The world is that of the gates of F8-14a: the `Universe` at the shard 49 and its `Galaxy 1` at the shard 50, two anchors
//! that the launcher does not run, and star systems and hulls that it starts.
//!
//! ★ F8-14c and F8-15a (ruling PH83; the step 1 plan's §3.117 item 4 and §3.118 item 4): the gates of a cut cable (an
//! anchor and a launched shard are cut off; the orchestrator itself is cut off) run on the same rig, under the bounds
//! of [`D3`].
//!
//! ★ THE REVIEW OF F8-14b (the step 1 plan's §3.116 item 8): the launcher's disk can be slow ([`Manners::writes_in`]) and it
//! can be lost ([`g_lost_ledger_a_lost_disk_gives_up_no_running_shard`]).

use std::sync::{Arc, Mutex, MutexGuard};

use vd_core::EpochId;
use vd_core::incarnation::IncarnationCookie;
use vd_sim::capability::NodeKind;
use vd_sim::directory::DirectoryTuning;
use vd_sim::io::mem::{MemHub, MemStore, MemTransport};
use vd_sim::io::{Bytes, Durability, Store, Transport};
use vd_sim::saga::{LivenessTuning, SagaTuning};
use vd_wire::intershard::{DemandVerb, PeerLocate};
use vd_wire::seams::directory::{AuthorityRef, CasOutcome, DirectoryOp};

use super::move_gates::{GALAXY, UNIVERSE, exterior, galaxy, hull, hull_in, short, system};
use super::*;
use crate::app::{NodeConfig, OutboundBox, ShardNode, TickReport, build_app};
use crate::orchestrator::{
    BookedAddresses, DirectoryRes, OrchestratorConfig, OrchestratorStats, UniverseClockRes,
    register_orchestrator_with_store,
};
use crate::peer_book::PeerBook;
use crate::rlm_spawn::{
    Found, LaunchBackend, LaunchIntent, LaunchSpec, LaunchStore, LaunchWord, SpawnCore,
    SpawnTuning, Survivor,
};
use crate::saga_runtime::{SagaRuntimeRes, rlm_launch_prefix, rlm_water_store_key, written_stops};

const ORCH: NodeId = NodeId(1);

/// How the processes of the machine behave, in ticks. `None`: never.
#[derive(Clone, Copy, Debug)]
struct Manners {
    /// From its start to its request for its realm's key.
    boots_in: Option<u64>,
    /// From its start to its end by itself.
    dies_in: Option<u64>,
    /// From the signal of its stop to its end.
    closes_in: Option<u64>,
    /// From a commit of the launcher's store to its write on the disk.
    writes_in: u64,
}

/// A shard that boots in two ticks and closes in one.
const QUICK: Manners = Manners {
    boots_in: Some(2),
    dies_in: None,
    closes_in: Some(1),
    writes_in: 0,
};
/// A shard that needs 40 ticks to close its store.
const SLOW: Manners = Manners {
    closes_in: Some(40),
    ..QUICK
};
/// A shard that ends one tick after its start, before it asks for its realm's key.
const DIES: Manners = Manners {
    boots_in: None,
    dies_in: Some(1),
    closes_in: Some(1),
    writes_in: 0,
};
/// A shard that hangs: it never asks for its realm's key, and no signal ends it.
const HANGS: Manners = Manners {
    boots_in: None,
    dies_in: None,
    closes_in: None,
    writes_in: 0,
};

/// Rows by key, the newest one of each key (`None`: a delete).
type Batch = BTreeMap<Vec<u8>, Option<Bytes>>;

/// The launcher's store on a disk that writes each commit [`Manners::writes_in`] ticks after it was given. A read shows
/// what is written, as the production store's does. Cheap to clone: each clone is the same store.
#[derive(Clone)]
struct SlowDisk(Arc<Mutex<Slow>>);

struct Slow {
    /// What is written.
    disk: MemStore,
    writes_in: u64,
    now: u64,
    staged: Batch,
    /// The commits that wait for their write, the oldest first, each with its tick.
    waits: Vec<(u64, Batch)>,
}

impl SlowDisk {
    fn over(disk: &MemStore, writes_in: u64) -> SlowDisk {
        SlowDisk(Arc::new(Mutex::new(Slow {
            disk: disk.clone(),
            writes_in,
            now: 0,
            staged: Batch::new(),
            waits: Vec::new(),
        })))
    }
    fn at(&self) -> MutexGuard<'_, Slow> {
        self.0.lock().expect("one thread")
    }
    /// One tick passes.
    fn pass(&self) {
        let mut slow = self.at();
        slow.now += 1;
        let now = slow.now;
        slow.write_until(now);
    }
    /// Whether the last commit is written.
    fn written(&self) -> bool {
        self.at().waits.is_empty()
    }
}

impl Slow {
    /// Write each commit whose tick is `until` or earlier.
    fn write_until(&mut self, until: u64) {
        let late = self.waits.iter().position(|(at, _)| *at > until);
        let due = late.unwrap_or(self.waits.len());
        for (key, row) in self.waits.drain(..due).flat_map(|(_, batch)| batch) {
            match row {
                Some(bytes) => self.disk.put(&key, &bytes),
                None => self.disk.delete(&key),
            }
        }
        self.disk.commit();
    }
}

impl Store for SlowDisk {
    fn put(&mut self, key: &[u8], value: &Bytes) {
        let _ = self.at().staged.insert(key.to_vec(), Some(value.clone()));
    }
    fn delete(&mut self, key: &[u8]) {
        let _ = self.at().staged.insert(key.to_vec(), None);
    }
    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)> {
        self.at().disk.scan(prefix)
    }
    fn get(&self, key: &[u8]) -> Option<Bytes> {
        self.at().disk.get(key)
    }
    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)> {
        self.at().disk.range(from, to, limit)
    }
    fn commit(&mut self) {
        let mut slow = self.at();
        let (now, batch) = (slow.now, std::mem::take(&mut slow.staged));
        let at = now + slow.writes_in;
        slow.waits.push((at, batch));
        slow.write_until(now);
    }
    fn flush(&mut self) {
        self.at().write_until(u64::MAX);
    }
}

/// One process of the machine.
#[derive(Clone, Debug)]
struct Process {
    realm: RealmId,
    /// When it asks for its realm's key.
    ready_at: Option<u64>,
    /// When it ends.
    ends_at: Option<u64>,
    stops: bool,
}

/// What stands on the machine: its processes, the launcher's file for each of them, and the words that the launcher has
/// not taken.
#[derive(Clone, Debug)]
struct Site {
    now: u64,
    manners: Manners,
    runs: BTreeMap<NodeId, Process>,
    files: BTreeSet<NodeId>,
    words: Vec<LaunchWord>,
    starts: Vec<NodeId>,
    stops: Vec<NodeId>,
    /// The most processes of one realm at one time.
    most: usize,
}

impl Site {
    /// One tick passes: each process whose time came ends, and the launcher hears it. Returns the nodes that ended.
    fn pass(&mut self) -> Vec<NodeId> {
        self.now += 1;
        let now = self.now;
        let ended: Vec<NodeId> = self
            .runs
            .iter()
            .filter(|(_, process)| process.ends_at.is_some_and(|at| at <= now))
            .map(|(node, _)| *node)
            .collect();
        for node in &ended {
            let _ = self.runs.remove(node);
            let (node, reason) = (*node, "exit".to_owned());
            self.words.push(LaunchWord::Ended { node, reason });
        }
        ended
    }

    /// The shards that ask for their realm's key now, each with its realm.
    fn ready(&self) -> Vec<(NodeId, RealmId)> {
        self.runs
            .iter()
            .filter(|(_, process)| {
                !process.stops & process.ready_at.is_some_and(|at| at <= self.now)
            })
            .map(|(node, process)| (*node, process.realm))
            .collect()
    }

    /// The process of `node` ends in the next tick, by itself.
    fn crash(&mut self, node: NodeId) {
        let at = self.now + 1;
        self.runs.get_mut(&node).expect("a process").ends_at = Some(at);
    }

    /// The process of `node` asks for its realm's key from the next tick on.
    fn boot(&mut self, node: NodeId) {
        let at = self.now + 1;
        self.runs.get_mut(&node).expect("a process").ready_at = Some(at);
    }
}

/// The machine. Cheap to clone: each clone is the same machine.
#[derive(Clone)]
struct Machine(Arc<Mutex<Site>>);

impl Machine {
    fn new(manners: Manners) -> Machine {
        Machine::of(Site {
            now: 0,
            manners,
            runs: BTreeMap::new(),
            files: BTreeSet::new(),
            words: Vec::new(),
            starts: Vec::new(),
            stops: Vec::new(),
            most: 0,
        })
    }
    fn of(site: Site) -> Machine {
        Machine(Arc::new(Mutex::new(site)))
    }
    fn at(&self) -> MutexGuard<'_, Site> {
        self.0.lock().expect("one thread")
    }
}

impl LaunchBackend for Machine {
    fn mint_cookie(&self, node: NodeId) -> IncarnationCookie {
        IncarnationCookie(u128::from(node.0))
    }
    fn start(&self, spec: LaunchSpec) {
        let mut site = self.at();
        site.starts.push(spec.node);
        if site.runs.contains_key(&spec.node) {
            // As the launcher's own rule: the process that runs holds the file of this node.
            let (node, reason) = (spec.node, "a running process holds its file".to_owned());
            site.words.push(LaunchWord::Ended { node, reason });
            return;
        }
        let (now, manners) = (site.now, site.manners);
        let after = |ticks: Option<u64>| ticks.map(|ticks| now + ticks);
        let process = Process {
            realm: spec.coord.lowered(),
            ready_at: after(manners.boots_in),
            ends_at: after(manners.dies_in),
            stops: false,
        };
        let same = |other: &&Process| other.realm == process.realm;
        let beside = site.runs.values().filter(same).count();
        site.most = site.most.max(beside + 1);
        let _ = site.files.insert(spec.node);
        site.words.push(LaunchWord::Runs {
            node: spec.node,
            pid: number_of(spec.node),
        });
        let _ = site.runs.insert(spec.node, process);
    }
    fn stop(&self, node: NodeId) {
        let mut site = self.at();
        site.stops.push(node);
        let closed_at = site.manners.closes_in.map(|ticks| site.now + ticks);
        if let Some(process) = site.runs.get_mut(&node) {
            process.stops = true;
            process.ends_at = process.ends_at.or(closed_at);
        }
    }
    fn take_words(&self) -> Vec<LaunchWord> {
        std::mem::take(&mut self.at().words)
    }
    fn adopt(&self, recorded: &[LaunchIntent]) -> Found {
        let mut site = self.at();
        site.words.clear(); // the words of the earlier life went with it
        let known: BTreeSet<NodeId> = recorded.iter().map(|record| record.node).collect();
        let runs: BTreeSet<NodeId> = site.runs.keys().copied().collect();
        site.files
            .retain(|node| known.contains(node) | runs.contains(node));
        let mut judged = Vec::new();
        for record in recorded {
            let node = record.node;
            if !runs.contains(&node) {
                let reason = "no process of it".to_owned();
                judged.push(Survivor::Ended { reason });
                continue;
            }
            if record.pid.is_none() {
                let pid = number_of(node);
                site.words.push(LaunchWord::Runs { node, pid });
            }
            judged.push(Survivor::Lives);
        }
        let strangers = runs.difference(&known).copied().collect();
        Found { judged, strangers }
    }
    fn forget(&self, node: NodeId) {
        let mut site = self.at();
        let site = &mut *site;
        site.files
            .retain(|file| (*file != node) | site.runs.contains_key(file)); // a held file stays
    }
    fn book_peer(&self, _: NodeId, _: std::net::SocketAddr) {}
}

/// The number of `node`'s process.
fn number_of(node: NodeId) -> u32 {
    u32::try_from(node.0).expect("a small node") + 1
}

/// A demand of one tick: the realm, and the word about it.
type Said<'a> = (&'a RealmCoord, DemandVerb);

/// ★ F8-14c: D-3's bounds of a death under which an orchestrator runs here, and the shards of a fixed number that its
/// clock names (the launcher did not start them).
struct D3 {
    directory: DirectoryTuning,
    liveness: LivenessTuning,
    anchors: Vec<NodeId>,
}

impl D3 {
    /// One notice latches a shard, and the renewals are off, so the reassign horizon is 0 ticks.
    fn off() -> D3 {
        D3 {
            directory: DirectoryTuning::default(),
            liveness: LivenessTuning::default(),
            anchors: vec![],
        }
    }

    /// The shipped cloud set at 20 ticks a second: three notices latch a shard, and the horizon is 140 ticks.
    fn cloud() -> D3 {
        D3 {
            directory: DirectoryTuning::cloud(20),
            liveness: LivenessTuning {
                n_consecutive_unreachable: 3,
                unreachable_window_ticks: 30,
                retry_delay_ticks_hint: 10,
            },
            anchors: vec![],
        }
    }
}

/// One life of an orchestrator over its two disks and the machine.
struct Life {
    hub: MemHub,
    orch: ShardNode<MemTransport>,
    /// The galaxy's shard, which says the demands.
    sky: MemTransport,
    /// The endpoint of each launched shard that the orchestrator's clock names.
    shards: BTreeMap<NodeId, MemTransport>,
    /// The endpoint of each shard that the launcher did not start and that the clock names.
    anchors: BTreeMap<NodeId, MemTransport>,
    /// The orchestrator's store, and the launcher's.
    disks: [MemStore; 2],
    machine: Machine,
    /// What stands between the launcher and its disk.
    slow: SlowDisk,
    /// The length of each set of the launcher.
    lengths: Box<dyn Fn() -> Vec<usize>>,
    /// What the orchestrator's last tick did.
    report: TickReport,
}

impl Life {
    /// A first life: the `Universe` and the galaxy hold their keys, and one tick has passed.
    fn first(manners: Manners) -> Life {
        Life::first_under(manners, &D3::off())
    }

    /// [`first`](Life::first) under the bounds `d3`.
    fn first_under(manners: Manners, d3: &D3) -> Life {
        let disks = [MemStore::new(), MemStore::new()];
        let mut life = Life::under(disks, Machine::new(manners), d3);
        life.sky_stands();
        life.tick(&[]);
        life
    }

    /// The `Universe` and the galaxy hold their keys, also where the orchestrator's own disk was lost.
    fn sky_stands(&mut self) {
        let universe = galaxy().parent().expect("a galaxy has a parent");
        self.grant(DirectoryKey::Realm(universe.lowered()), UNIVERSE);
        self.grant(DirectoryKey::Realm(galaxy().lowered()), GALAXY);
    }

    /// The life that starts on what the two disks and the machine hold.
    fn on(disks: [MemStore; 2], machine: Machine) -> Life {
        Life::under(disks, machine, &D3::off())
    }

    /// [`on`](Life::on) under the bounds `d3`.
    fn under(disks: [MemStore; 2], machine: Machine, d3: &D3) -> Life {
        crate::init_test_tracing();
        let hub = MemHub::new();
        let mut orch = build_app(
            NodeConfig {
                node_id: ORCH,
                kind: NodeKind::Orchestrator,
            },
            hub.register(ORCH, 4_096),
        );
        let slow = SlowDisk::over(&disks[1], machine.at().manners.writes_in);
        let watched = slow.clone();
        let launcher = SpawnCore::rehydrate(
            LaunchStore::new(Box::new(slow.clone()), Box::new(move || watched.written())),
            &mut disks[0].clone(),
            machine.clone(),
            SpawnTuning {
                first_node: 1_000,
                first_port: 1_024,
                port_limit: 65_536,
                bind_host: std::net::Ipv4Addr::LOCALHOST,
            },
            vec![],
        );
        let (seed, lengths) = (launcher.launch_ledger_seed(), launcher.lengths());
        let cfg = OrchestratorConfig {
            epoch: EpochId(1),
            reserve_chunk: 64,
            clock_peers: d3.anchors.clone(),
            directory: d3.directory,
            saga: SagaTuning::default(),
            liveness: d3.liveness,
            roster: BTreeMap::new(),
            rlm: RlmTuning {
                stop_ttl_ticks: 60,
                recovery_grace_ticks: 10,
                ..short()
            },
        };
        assert_eq!(cfg.rlm.validate(), Ok(()), "(a lawful tuning)");
        let (world, schedule) = orch.parts_mut();
        let store = Box::new(disks[0].clone());
        register_orchestrator_with_store(world, schedule, &cfg, store, Box::new(launcher), seed);
        let sky = hub.register(GALAXY, 4_096);
        let link = |node: &NodeId| (*node, hub.register(*node, 4_096));
        let anchors = d3.anchors.iter().map(link).collect();
        Life {
            hub,
            orch,
            sky,
            shards: BTreeMap::new(),
            anchors,
            disks,
            machine,
            slow,
            lengths,
            report: TickReport::default(),
        }
    }

    fn dir(&mut self) -> &mut DirectoryCore {
        let world = self.orch.world_mut();
        &mut world.resource_mut::<DirectoryRes>().into_inner().0
    }

    fn rlm(&mut self) -> &RlmReconcilerRes {
        self.orch.world_mut().resource::<RlmReconcilerRes>()
    }

    /// The shard `node` takes `key`, if nobody holds it.
    fn grant(&mut self, key: DirectoryKey, node: NodeId) {
        let shard = AuthorityRef::Shard(node);
        let _ = self.dir().grant(key, shard, Fence(1), UniverseTick(0));
    }

    /// The hull 1 crosses: its new parent's shard is `node`.
    fn cross(&mut self, node: NodeId) {
        let fence = self.dir().head(exterior(1)).expect("a parent").fence;
        let to = AuthorityRef::Shard(node);
        assert_eq!(
            self.dir()
                .commit_cas(exterior(1), fence, to, UniverseTick(0)),
            CasOutcome::Won {
                new_fence: fence.next()
            },
            "(the crossing commits)"
        );
    }

    /// The shard that holds the key of the realm of `coord`.
    fn holder(&mut self, coord: &RealmCoord) -> Option<NodeId> {
        let head = self.dir().head(DirectoryKey::Realm(coord.lowered()))?;
        Some(head.authority.node())
    }

    /// The hub knows each launched shard that the orchestrator's clock names, and no other one.
    fn meet(&mut self) {
        let live = self.rlm().live_nodes_seen().clone();
        let gone: Vec<NodeId> = self.shards.keys().copied().collect();
        for node in gone.into_iter().filter(|node| !live.contains(node)) {
            self.hub.deregister(node);
            let _ = self.shards.remove(&node);
        }
        for node in live {
            let hub = &self.hub;
            let _ = self
                .shards
                .entry(node)
                .or_insert_with(|| hub.register(node, 64));
        }
    }

    /// The bytes of a demand that comes in the orchestrator's next tick: the realm, and the word about it.
    fn demand(&mut self, child: &RealmCoord, verb: DemandVerb) -> Bytes {
        let clock = self.orch.world_mut().resource::<UniverseClockRes>();
        let demand = InterShardFlow::RealmDemand(RealmDemand {
            child: child.clone(),
            parent_fence: Fence(1),
            verb,
            universe_tick: UniverseTick(clock.0.now().0 + 1),
        });
        postcard::to_allocvec(&demand).expect("encode").into()
    }

    /// ★ F8-14c: the link of `node`, which was cut, stands again. Its first word reads the head of a key, as each node
    /// does that paused. A node whose process was stopped meanwhile says nothing.
    fn answers(&mut self, node: NodeId) {
        let key = DirectoryKey::Realm(galaxy().lowered());
        let reads = InterShardFlow::Directory(DirectoryOp::HeadRead { key });
        let reads: Bytes = postcard::to_allocvec(&reads).expect("encode").into();
        for links in [&mut self.anchors, &mut self.shards] {
            if let Some(link) = links.get_mut(&node) {
                *link = self.hub.reregister(node, 4_096);
                let _ = link
                    .send(ORCH, MsgClass::Saga, reads.clone())
                    .expect("sent");
            }
        }
    }

    /// One tick: the machine's processes go on, each shard that is ready asks for its realm's key, the demands come, and
    /// the orchestrator runs its whole schedule. ★ F8-14c: a process that ended answers nothing, so the messages to it
    /// come back. ★ At its end the launcher's records are the same on both disks, where the launcher's one wrote all that
    /// it was given (the review of F8-14b, point 1).
    fn tick(&mut self, said: &[Said<'_>]) {
        self.slow.pass();
        let ended = self.machine.at().pass();
        for node in ended {
            self.hub.kill(node);
        }
        let ready = self.machine.at().ready();
        for (node, realm) in ready {
            self.grant(DirectoryKey::Realm(realm), node);
        }
        self.meet();
        for (child, verb) in said {
            let bytes = self.demand(child, *verb);
            let _ = self.sky.send(ORCH, MsgClass::Saga, bytes).expect("sent");
        }
        self.hub.pump();
        self.report = self.orch.step_tick();
        self.hub.pump();
        for link in self.shards.values_mut().chain(self.anchors.values_mut()) {
            let _ = link.drain_inbound();
        }
        let rows = |disk: &MemStore| {
            let mut rows = disk.scan(&rlm_launch_prefix());
            rows.extend(disk.scan(&rlm_water_store_key()));
            rows
        };
        if self.slow.written() {
            let [main, ledger] = [&self.disks[0], &self.disks[1]].map(rows);
            assert!(
                main == ledger,
                "(the launcher's records stand on both disks: {} and {} rows)",
                main.len(),
                ledger.len()
            );
        }
    }

    /// Says `said` at each tick until `cond` holds: the count of the ticks.
    fn until(&mut self, said: &[Said<'_>], cond: impl Fn(&mut Life) -> bool) -> usize {
        let mut ticks = 0;
        while !cond(self) {
            assert!(ticks < 200, "(the state comes in time)");
            self.tick(said);
            ticks += 1;
        }
        ticks
    }

    /// Says `said` until a shard holds the key of the realm of `coord`: that shard.
    fn started(&mut self, said: &[Said<'_>], coord: &RealmCoord) -> NodeId {
        let _ = self.until(said, |life| life.holder(coord).is_some());
        self.holder(coord).expect("a holder")
    }

    /// Says `said` until the launcher gave a stop to the machine.
    fn stopped(&mut self, said: &[Said<'_>]) {
        let _ = self.until(said, |life| !life.machine.at().stops.is_empty());
    }

    /// Says `said` at each tick until the process of `node` ends, and for 20 ticks more.
    fn over_the_end_of(&mut self, said: &[Said<'_>], node: NodeId) -> Over {
        let mut orders = vec![self.rlm().spins_requested]; // the starts ordered so far, after each tick
        while self.machine.at().runs.contains_key(&node) {
            assert!(orders.len() < 200, "(the process ends in time)");
            self.tick(said);
            orders.push(self.rlm().spins_requested);
        }
        for _ in 0..20 {
            self.tick(said);
        }
        let end = orders.len() - 1;
        let after = self.rlm().spins_requested;
        let starts = [
            orders[end - 1] - orders[0],
            orders[end] - orders[end - 1],
            after - orders[end],
        ];
        Over {
            ticks: end,
            starts,
            most: self.machine.at().most,
        }
    }

    /// Writes `tick` into `left` for each key of `keys` that its holder does not hold any more, once.
    fn gone(&mut self, keys: &[(DirectoryKey, NodeId)], left: &mut [Option<u64>], tick: u64) {
        for (left, (key, node)) in left.iter_mut().zip(keys) {
            let holder = self.dir().head(*key).map(|head| head.authority.node());
            *left = left.or((holder != Some(*node)).then_some(tick));
        }
    }

    /// The nodes of the processes that run for the realm of `coord`.
    fn runs(&self, coord: &RealmCoord) -> Vec<NodeId> {
        let (site, realm) = (self.machine.at(), coord.lowered());
        let of_it = site.runs.iter().filter(|(_, p)| p.realm == realm);
        of_it.map(|(node, _)| *node).collect()
    }

    /// The launcher's records on its disk: each node, its realm's place, and the number of its process.
    fn records(&self) -> Vec<(NodeId, RealmPath, Option<u32>)> {
        let rows = self.disks[1].scan(&rlm_launch_prefix());
        rows.iter()
            .map(|(_, row)| {
                let record: LaunchIntent = postcard::from_bytes(row).expect("a launch record");
                (record.node, record.coord.path().clone(), record.pid)
            })
            .collect()
    }

    /// The counters of the realm manager: the starts that it ordered, the launches that failed, and the waits that passed
    /// their bound.
    fn counted(&mut self) -> [u64; 3] {
        let rlm = self.rlm();
        [rlm.spins_requested, rlm.spins_failed, rlm.launches_overdue]
    }

    /// ★ F8-15b: the orchestrator has a message for `node`, which its next tick sends.
    fn says_to(&mut self, node: NodeId) {
        let mut outbox = self.orch.world_mut().resource_mut::<OutboundBox>();
        let message = vec![7].into();
        outbox
            .0
            .push((node, MsgClass::Saga, message, Durability::Ephemeral));
    }

    /// ★ F8-15b: whom the orchestrator's transport was told to forget since the last look, and how many messages the
    /// last tick dropped because they are for nobody.
    fn forgot(&self) -> (Vec<NodeId>, usize) {
        (self.hub.take_forgotten(ORCH), self.report.forgotten)
    }

    /// ★ F8-15b: how many questions about a lost computer are open, and how many ends the orchestrator remembers.
    fn questions(&mut self) -> [usize; 2] {
        self.orch.world_mut().resource::<PeerBook>().lengths()
    }

    /// The length of each set that the launcher, the machine's files, the two disks, the realm manager and (F8-14c) the
    /// liveness tracker keep for the launched shards.
    fn all_lengths(&mut self) -> Vec<usize> {
        let mut all = (self.lengths)();
        all.push(self.machine.at().files.len());
        all.push(self.records().len());
        all.push(written_stops(&self.disks[0]).len());
        let rlm = self.rlm();
        let launches = &rlm.launches;
        all.extend([
            launches.nodes.len(),
            launches.minted.len(),
            launches.fail_streak.len(),
            rlm.live_seen.len(),
            rlm.ask_next.len(),
            rlm.retired_holding.len(),
            rlm.stop_rows.len(),
            rlm.ledger.iter().count(),
        ]);
        let runtime = self.orch.world_mut().resource::<SagaRuntimeRes>();
        all.extend(runtime.liveness.lengths());
        all
    }
}

/// What a run shows over the end of a process ([`Life::over_the_end_of`]).
#[derive(Debug, PartialEq, Eq)]
struct Over {
    /// How many ticks passed until the process ended.
    ticks: usize,
    /// The starts that the realm manager ordered before the tick of the end, in it, and in the 20 ticks after it.
    starts: [u64; 3],
    /// The most processes that one realm ever had at one time.
    most: usize,
}

const KEEP: DemandVerb = DemandVerb::KeepAlive;
const EMPTY: DemandVerb = DemandVerb::Empty;

/// ★ GATE 4, G-LAUNCH-FAILS-ONCE: System 7 is wanted at each tick, and each shard that starts for it dies one tick after
/// its start, before it asks for the realm's key. Required, exact:
/// - each such end is ONE failure, counted in the tick that reads the word (two ticks after the order), and the streak
///   grows by one with it;
/// - the orders of the starts stand 4, 8, 16 and 32 ticks apart (the cooldown of 2 ticks, doubled by each failure);
/// - then a shard boots and registers: the streak goes, and the count of the failures stays;
/// - a shard that is stopped counts nothing;
/// - after that the next failure is the first of a new streak: the next start comes 4 ticks after it.
///
/// PREDICTED on the code before F8-14b: FAILS (that code counts a failure only after the launch limit of 6 ticks).
///
/// **Example.** The star system's store is damaged, and each computer that opens it exits at once. The second try comes
/// after two seconds, the third one after four more, and the log line of each failure names the reason.
#[test]
fn g_launch_fails_once_at_its_word_and_each_next_start_waits_longer() {
    /// The ticks of the orders of starts, and those of the counted failures with the streak after each one.
    type Tries = (Vec<u64>, Vec<(u64, u32)>);
    fn tries(life: &mut Life, said: &[Said<'_>], home: &RealmCoord, ticks: u64) -> Tries {
        let (mut orders, mut failures) = (Vec::new(), Vec::new());
        let mut before = life.counted();
        for tick in 0..ticks {
            life.tick(said);
            let now = life.counted();
            let streak = life.rlm().launches.fail_streak.get(home.path()).copied();
            orders.extend((now[0] > before[0]).then_some(tick));
            failures.extend((now[1] > before[1]).then_some((tick, streak.unwrap_or(0))));
            before = now;
        }
        (orders, failures)
    }
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let idle = [(&sky, KEEP), (&home, EMPTY)];
    let mut life = Life::first(DIES);
    let first = tries(&mut life, &wanted, &home, 60);
    life.machine.at().manners = QUICK;
    let node = life.started(&wanted, &home);
    let streaks = life.rlm().launches.fail_streak.len();
    let counted = life.counted();
    life.stopped(&idle);
    let _ = life.until(&idle, |life| life.runs(&system(7)).is_empty());
    let after_the_stop = life.counted();
    life.machine.at().manners = DIES;
    for _ in 0..20 {
        life.tick(&idle); // no row is left, so the next order is the first of a new row
    }
    let second = tries(&mut life, &wanted, &home, 8);
    assert_eq!(
        (first, second),
        (
            (vec![0, 4, 12, 28], vec![(2, 1), (6, 2), (14, 3), (30, 4)]),
            (vec![0, 4], vec![(2, 1), (6, 2)])
        ),
        "[G-LAUNCH-FAILS-ONCE] (the ticks of the starts' orders; the ticks of the failures, each with its streak): from \
         the first try on, and again after the realm registered and was stopped"
    );
    assert_eq!(
        (node, streaks, counted, after_the_stop),
        (NodeId(1_004), 0, [5, 4, 0], [5, 4, 0]),
        "[G-LAUNCH-FAILS-ONCE] (the shard that registered, the streaks then; the starts, the failures and the overdue \
         waits at its registration, and after its stop)"
    );
}

/// ★ GATE 5, G-ONE-PROCESS (a): System 7 is empty and its shard is stopped; a player comes back at once, and the shard needs
/// 40 ticks to close its store. Required, exact: no start is ordered before the word that the process ended, one is
/// ordered in the tick of the word, and System 7 never has two processes. PREDICTED on the code before F8-14b: FAILS (the
/// second start comes in the first ticks after the stop, while the first process still closes).
///
/// **Example.** The last player leaves the home planet, whose computer needs 11 seconds to close its store. A second later
/// another player flies there. The new computer starts when the old one is done, on a store that nobody holds.
#[test]
fn g_one_process_a_a_realm_starts_again_after_the_word_of_its_stop() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let mut life = Life::first(SLOW);
    let first = life.started(&wanted, &home);
    life.stopped(&[(&sky, KEEP), (&home, EMPTY)]);
    let over = life.over_the_end_of(&wanted, first);
    assert_eq!(
        (over, life.holder(&home), life.counted()),
        (
            Over {
                ticks: 40,
                starts: [0, 1, 0],
                most: 1
            },
            Some(NodeId(1_001)),
            [2, 0, 0]
        ),
        "[G-ONE-PROCESS (a)] (over the end of the first process; the holder at the end; the starts, the failures and the \
         overdue waits)"
    );
}

/// ★ GATE 5 (b): the shard of System 7 is cut off, so the orchestrator latches it dead and force-reaps it, and players
/// still want the realm. Its process obeys the stop and closes for 40 ticks. Required, exact: as (a). PREDICTED on the code
/// before F8-14b: FAILS.
///
/// **Example.** The network of one machine fails for a second. The star system's computer there gets a stop, and the new
/// computer of the star system starts after the old one closed the store, never beside it.
#[test]
fn g_one_process_b_a_force_reaped_realm_starts_again_after_the_word_of_its_stop() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let mut life = Life::first(SLOW);
    let first = life.started(&wanted, &home);
    life.hub.kill(first);
    life.stopped(&wanted);
    let reaps = life.rlm().force_reaps;
    let over = life.over_the_end_of(&wanted, first);
    assert_eq!(
        (reaps, over, life.holder(&home), life.counted()),
        (
            1,
            Over {
                ticks: 40,
                starts: [0, 1, 0],
                most: 1
            },
            Some(NodeId(1_001)),
            [2, 0, 0]
        ),
        "[G-ONE-PROCESS (b)] (the force-reaps; over the end of the first process; the holder at the end; the starts, the \
         failures and the overdue waits)"
    );
}

/// ★ GATE 5 (c): a launched shard of System 7 boots, and another shard, which the launcher did not start, takes the key
/// first. Required, exact: the next sweep stops the launched one and not the holder, its end is no failure, and no other
/// start is ordered. PREDICTED on the code before F8-14b: FAILS (the launched shard is forgotten and runs for ever).
///
/// **Example.** A computer of an earlier life of the cluster ends a long repair of its store and takes the star system. The
/// new computer that was started for the star system is stopped; before the cure it ran on for nothing.
#[test]
fn g_one_process_c_a_second_shard_of_a_held_realm_is_stopped() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let boots_late = Manners {
        boots_in: Some(30),
        ..SLOW
    };
    let mut life = Life::first(boots_late);
    let _ = life.until(&wanted, |life| !life.machine.at().starts.is_empty());
    let (holder, second) = (NodeId(60), life.machine.at().starts[0]);
    life.grant(DirectoryKey::Realm(home.lowered()), holder);
    life.tick(&wanted);
    let stops = life.machine.at().stops.clone();
    let over = life.over_the_end_of(&wanted, second);
    assert_eq!(
        (stops, over, life.holder(&home), life.counted()),
        (
            vec![second],
            Over {
                ticks: 40,
                starts: [0, 0, 0],
                most: 1
            },
            Some(holder),
            [1, 0, 0]
        ),
        "[G-ONE-PROCESS (c)] (the stops after the first sweep; over the end of the second shard; the holder at the end; \
         the starts, the failures and the overdue waits)"
    );
}

/// ★ GATE 5 (d): the shard of System 7 crashes, and a new one is started. While the new one boots, a late commit gives the
/// realm's key to the dead shard once more, and the reaper takes it away. Required, exact: no other start is ordered, and
/// the new shard registers. PREDICTED on the code before F8-14b: FAILS (the revoke ends the new launch, so a second one
/// starts beside it).
///
/// **Example.** The star system's computer crashes in the second in which a ship's hand-over still names it. The new
/// computer of the star system is the only one that starts.
#[test]
fn g_one_process_d_a_late_key_of_a_dead_shard_starts_nothing_beside_a_boot() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let boots_in_five = Manners {
        boots_in: Some(5),
        ..QUICK
    };
    let mut life = Life::first(boots_in_five);
    let first = life.started(&wanted, &home);
    life.machine.at().crash(first);
    let _ = life.until(&wanted, |life| life.machine.at().starts.len() == 2);
    let revoked = life.rlm().retired_heads_reaped;
    life.grant(DirectoryKey::Realm(home.lowered()), first);
    assert_eq!(life.holder(&home), Some(first), "(the late key)");
    life.tick(&wanted);
    let late = life.rlm().retired_heads_reaped - revoked;
    let second = life.started(&wanted, &home);
    for _ in 0..20 {
        life.tick(&wanted);
    }
    let most = life.machine.at().most;
    assert_eq!(
        (late, second, life.runs(&home), most, life.counted()),
        (1, NodeId(1_001), vec![NodeId(1_001)], 1, [2, 0, 0]),
        "[G-ONE-PROCESS (d)] (the late keys that the reaper took; the shard that registered; the processes at the end; \
         the most at one time; the starts, the failures and the overdue waits)"
    );
}

/// ★ GATE 5 (e): a hull parked in System 7 is empty and its shard is stopped; while the process closes, a tug's crossing
/// takes the hull into the galaxy, and there a player wants it. Required, exact: no start before the word, one start in
/// its tick, at the hull's new place, and no row of the stop is left. PREDICTED on the code before F8-14b: FAILS (a second
/// start at the new place while the first process still closes).
///
/// **Example.** An empty ship's computer closes its store while another ship drags the hull out of the star system. The
/// word of its end finds the ship by its computer, and not by the place where the ship stood.
#[test]
fn g_one_process_e_a_hull_that_moves_while_its_shard_closes_starts_once() {
    let (sky, home) = (galaxy(), system(7));
    let (bay, out) = (hull_in(&home, 1), hull_in(&sky, 1));
    let mut life = Life::first(SLOW);
    life.grant(DirectoryKey::Realm(home.lowered()), NodeId(107));
    life.grant(exterior(1), NodeId(107));
    let first = life.started(&[(&home, KEEP), (&bay, KEEP)], &bay);
    let left = [(&home, KEEP), (&bay, EMPTY)];
    life.stopped(&left);
    for _ in 0..5 {
        life.tick(&left);
    }
    life.cross(GALAXY);
    let over = life.over_the_end_of(&[(&sky, KEEP), (&out, KEEP)], first);
    let second = NodeId(1_001);
    let stops = written_stops(&life.disks[0]);
    assert_eq!(
        (over, life.records(), life.runs(&out), stops),
        (
            Over {
                ticks: 35,
                starts: [0, 1, 0],
                most: 1
            },
            vec![(second, out.path().clone(), Some(number_of(second)))],
            vec![second],
            vec![]
        ),
        "[G-ONE-PROCESS (e)] (over the end of the first process; the launcher's records, the hull's processes and the \
         written stops at the end)"
    );
    assert_eq!(hull(1), out.lowered(), "(one realm at both places)");
}

/// A deep copy of what `disk` holds.
fn copy_of(disk: &MemStore) -> MemStore {
    let mut copy = MemStore::new();
    for (key, row) in disk.scan(&[]) {
        copy.put(&key, &row);
    }
    copy.commit();
    copy
}

/// The two disks and the machine at the end of one tick.
type Snapshot = ([MemStore; 2], Site);

/// ★ GATE 6, G-STOP-SURVIVES: the orchestrator ends at each tick of a life of System 7's shard, and starts again on what
/// its two disks held and on the machine as it stood. In that life the shard starts, a player leaves, the shard is stopped
/// and closes for three ticks, a player comes back meanwhile, and the next shard starts. Each of the two disks holds its
/// commit of that tick, or only the one of the tick before (four cases), and after the restart a player wants System 7 or
/// nobody does. ★ The same over a launcher's disk that writes each commit three ticks late (F8-14b's review, point 10),
/// where the orchestrator's own disk is whole or one tick behind. Required for each of those restarts, exact:
/// - at each tick each process has a launch record on the disk, and System 7 never has two processes;
/// - each stop that a row of the store names is ordered again before the first sweep, where its process still runs;
/// - at the end no such row is left, and each launch record names a process with its number;
/// - where System 7 is wanted, one shard runs and holds its key; where it is not, no process, no record, no file of the
///   launcher and no row of the realm manager is left.
///
/// PREDICTED on the code before F8-14b: FAILS (a restart after a start whose number was not written drops the process; a
/// restart after a stop does not order the stop again).
///
/// **Example.** The power of the orchestrator's machine fails in the second in which it stops a star system's computer.
/// After the restart that computer is stopped, or it serves its star system again. It never runs on with nobody who knows
/// it.
#[test]
fn g_stop_survives_a_restart_at_each_tick_of_a_shards_life() {
    let quick = Manners {
        closes_in: Some(3),
        ..QUICK
    };
    let slow = Manners {
        writes_in: 3,
        ..quick
    };
    let runs = [
        restarts_of(quick, 36, 6, &[[0, 0], [1, 0], [0, 1], [1, 1]]),
        restarts_of(slow, 60, 12, &[[0, 0], [1, 0]]),
    ];
    println!(
        "  reading [G-STOP-SURVIVES]: the restarts, and the stops ordered again before a first sweep: {:?}",
        [runs[0].counts, runs[1].counts]
    );
    assert_eq!(
        runs.map(|run| (run.wrong, run.counts[0], run.counts[1] > 0)),
        [(vec![], 288, true), (vec![], 240, true)],
        "[G-STOP-SURVIVES] with a quick disk and with a slow one, of so many restarts each one that ends wrong: (the \
         tick, how far each disk is behind, whether System 7 is wanted; its processes, its holder, the launcher's files, \
         whether its row stands; the written stops that were not ordered again, those left at the end, whether the records \
         are the processes with their numbers, the most processes at one time, the ticks of a process with no record)"
    );
}

/// One restart that ends wrong: when and how it was made, what stands at its end, and what went wrong on the way (the text
/// of the gate's claim names each field).
type Wrong = (
    (usize, [usize; 2], bool),
    (Vec<NodeId>, Option<NodeId>, Vec<NodeId>, bool),
    (Vec<NodeId>, Vec<NodeId>, bool, usize, usize),
);

/// What the restarts of one life show.
struct Restarts {
    wrong: Vec<Wrong>,
    /// The restarts, and the stops that they ordered again before their first sweep.
    counts: [usize; 2],
}

/// Gate 6's life of System 7's shard under `manners`, of `ticks` ticks, with a player there for the first `full` ones, and
/// a restart at each tick of it with each of `behinds` (how many ticks each of the two disks is behind).
fn restarts_of(manners: Manners, ticks: usize, full: usize, behinds: &[[usize; 2]]) -> Restarts {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let idle = [(&sky, KEEP), (&home, EMPTY)];
    let mut life = Life::first(manners);
    let snapshot = |life: &Life| -> Snapshot {
        let site = life.machine.at().clone();
        ([copy_of(&life.disks[0]), copy_of(&life.disks[1])], site)
    };
    let mut seen = vec![snapshot(&life)];
    for tick in 0..ticks {
        let stopped = !life.machine.at().stops.is_empty();
        let said = if (tick < full) | stopped {
            &wanted
        } else {
            &idle
        };
        life.tick(said);
        seen.push(snapshot(&life));
    }
    let site = &seen[ticks].1;
    assert_eq!(
        (site.starts.len(), site.stops.len(), site.most),
        (2, 1, 1),
        "(the life has two starts and one stop)"
    );

    let (mut wrong, mut restarts, mut again) = (Vec::new(), 0, 0);
    for at in 1..seen.len() {
        for behind in behinds.iter().copied() {
            for is_wanted in [true, false] {
                let disk = |i: usize| copy_of(&seen[at - behind[i]].0[i]);
                let machine = Machine::of(seen[at].1.clone());
                machine.at().stops.clear();
                let disks = [disk(0), disk(1)];
                let mut to_stop = written_stops(&disks[0]);
                to_stop.retain(|node| machine.at().runs.contains_key(node));
                let mut life = Life::on(disks, machine);
                let mut unrecorded = 0;
                for tick in 0..40 {
                    // An empty star system's own shard says so, from its registration on.
                    let says = is_wanted | life.holder(&home).is_some();
                    let said = if is_wanted { &wanted } else { &idle };
                    life.tick(&said[..1 + usize::from(says)]);
                    if tick == 0 {
                        let stops = life.machine.at().stops.clone();
                        to_stop.retain(|node| !stops.contains(node));
                        again += stops.len();
                    }
                    let recorded: BTreeSet<NodeId> =
                        life.records().iter().map(|record| record.0).collect();
                    let runs = life.runs(&home);
                    unrecorded += runs.iter().filter(|n| !recorded.contains(n)).count();
                }
                let runs = life.runs(&home);
                let numbered: Vec<_> = runs
                    .iter()
                    .map(|node| (*node, home.path().clone(), Some(number_of(*node))))
                    .collect();
                let known = life.records() == numbered;
                let files: Vec<NodeId> = life.machine.at().files.iter().copied().collect();
                let row = life.rlm().ledger().get(home.path()).is_some();
                let held = life.holder(&home);
                let most = life.machine.at().most;
                let stops = written_stops(&life.disks[0]);
                let ends_well = (runs.len() == usize::from(is_wanted))
                    & (held == runs.first().copied())
                    & (row == is_wanted)
                    & (files == runs);
                let lawful =
                    to_stop.is_empty() & stops.is_empty() & known & (most <= 1) & (unrecorded == 0);
                restarts += 1;
                if !(ends_well & lawful) {
                    wrong.push((
                        (at, behind, is_wanted),
                        (runs, held, files, row),
                        (to_stop, stops, known, most, unrecorded),
                    ));
                }
            }
        }
    }
    Restarts {
        wrong,
        counts: [restarts, again],
    }
}

/// ★ GATE 6 (b) (the review of F8-14b, point 10): A SHARD THAT HANGS OVER THE RESTART. System 7 is empty and its shard is
/// stopped, and no signal ends the process. A player comes back, and the orchestrator starts again. Required, exact: the
/// stop is ordered again before the first sweep; for 80 ticks no other process starts, and the wait is told overdue once;
/// the stop's row stays on the disk; then the process ends, and the next start is ordered in the tick of its word, with
/// no row of a stop left. PREDICTED on the text before the review's cures: passes (the reader found the case sound).
///
/// **Example.** A star system's computer hangs while it closes. The orchestrator starts again, stops that computer once
/// more, and tells the operator that it waits. No second computer opens the same store.
#[test]
fn g_stop_survives_b_a_shard_that_hangs_over_a_restart_is_stopped_again() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let hangs_at_its_end = Manners {
        closes_in: None,
        ..QUICK
    };
    let mut life = Life::first(hangs_at_its_end);
    let node = life.started(&wanted, &home);
    life.stopped(&[(&sky, KEEP), (&home, EMPTY)]);
    for _ in 0..5 {
        life.tick(&wanted);
    }
    let (disks, machine) = (life.disks.clone(), life.machine.clone());
    drop(life);
    {
        let mut site = machine.at();
        site.starts.clear();
        site.stops.clear();
    }
    let mut life = Life::on(disks, machine);
    life.tick(&wanted);
    let again = life.machine.at().stops.clone();
    for _ in 0..80 {
        life.tick(&wanted);
    }
    let waits = (life.runs(&home), life.counted());
    let row = written_stops(&life.disks[0]);
    life.machine.at().crash(node);
    life.tick(&wanted);
    let at_the_word = (life.counted(), written_stops(&life.disks[0]));
    let _ = life.until(&wanted, |life| life.holder(&system(7)).is_some());
    let next = life.runs(&home);
    assert_eq!(
        (again, waits, row, at_the_word, next),
        (
            vec![node],
            (vec![node], [0, 0, 1]),
            vec![node],
            ([1, 0, 1], vec![]),
            vec![NodeId(1_001)]
        ),
        "[G-STOP-SURVIVES (b)] the stops in the first tick; (the processes, and the starts, failures and overdue waits) \
         after 80 ticks; the written stops then; (the counts, the written stops) in the tick of the word; the process at \
         the end"
    );
}

/// What one life of the orchestrator leaves of Systems 7, 8 and 9 (G-LOST-LEDGER).
#[derive(Debug, PartialEq, Eq)]
struct Kept {
    /// For each system: its processes, the holder of its key, and the fence of the key.
    systems: Vec<(Vec<NodeId>, Option<NodeId>, Option<Fence>)>,
    /// The starts that this life gave to the machine.
    starts: Vec<NodeId>,
    /// The launched shards that the clock names.
    clock: Vec<NodeId>,
    /// The nodes of the launcher's records.
    recorded: Vec<NodeId>,
}

/// ★ G-LOST-LEDGER (the review of F8-14b, point 1; the step 1 plan's §3.116 item 8): the shards of Systems 7 and 8 run with
/// players, the orchestrator ends, and a disk is lost: (i) the launcher's, (ii) the orchestrator's own, (iii) both, or (iv)
/// the launcher's disk comes back as a copy from before System 8's start. Then the orchestrator starts again, and a player
/// wants System 9 too. Required for each case, exact, after 40 ticks:
/// - Systems 7 and 8 have the one process that they had, and it holds the key at the fence that it had;
/// - System 9 has one process, whose id no process has or had;
/// - the clock names each shard that a record names: all three, and in (iii) the new one alone.
///
/// The orchestrator starts once more on what the first restart left, and the same holds with no start. Then System 7 is
/// empty: its process ends, but in (iii), where no record names it, nobody can stop it.
///
/// PREDICTED on the text before the cure: FAILS in (i), (iii) and (iv) (the ids of the running shards are given again, their
/// keys go again and again, and a second process of a system starts); (ii) passes.
///
/// **Example.** A cleaner of old files deletes the launcher's file on the owner's machine, and the orchestrator starts
/// again while two players walk on the planets of Systems 7 and 8. Both stay where they are, and a third player flies to
/// System 9.
#[test]
fn g_lost_ledger_a_lost_disk_gives_up_no_running_shard() {
    let (sky, seven, eight, nine) = (galaxy(), system(7), system(8), system(9));
    let wanted = [(&sky, KEEP), (&seven, KEEP), (&eight, KEEP), (&nine, KEEP)];
    let left = [(&sky, KEEP), (&seven, EMPTY), (&eight, KEEP), (&nine, KEEP)];
    let one_life = |disks: &[MemStore; 2], machine: &Machine| -> (Life, Kept) {
        machine.at().starts.clear();
        let mut life = Life::on(disks.clone(), machine.clone());
        life.sky_stands();
        for _ in 0..40 {
            life.tick(&wanted);
        }
        let mut systems = Vec::new();
        for coord in [&seven, &eight, &nine] {
            let head = life.dir().head(DirectoryKey::Realm(coord.lowered()));
            let fence = head.map(|head| head.fence);
            systems.push((life.runs(coord), life.holder(coord), fence));
        }
        let starts = life.machine.at().starts.clone();
        let kept = Kept {
            systems,
            starts,
            clock: life.rlm().live_nodes_seen().iter().copied().collect(),
            recorded: life.records().iter().map(|record| record.0).collect(),
        };
        (life, kept)
    };

    let mut before = Life::first(QUICK);
    let _ = before.started(&wanted[..2], &seven);
    before.tick(&wanted[..2]);
    let old = copy_of(&before.disks[1]);
    let _ = before.started(&wanted[..3], &eight);
    before.tick(&wanted[..3]);
    let site = before.machine.at().clone();
    let [main, ledger] = &before.disks;
    let cases = [
        [copy_of(main), MemStore::new()],
        [MemStore::new(), copy_of(ledger)],
        [MemStore::new(), MemStore::new()],
        [copy_of(main), old],
    ];
    let seen: Vec<_> = cases
        .iter()
        .map(|disks| {
            let machine = Machine::of(site.clone());
            let (_, first) = one_life(disks, &machine);
            let (mut life, second) = one_life(disks, &machine);
            for _ in 0..60 {
                life.tick(&left);
            }
            (first, second, life.runs(&seven))
        })
        .collect();

    let [old_7, old_8, new_9] = [1_000, 1_001, 1_002].map(NodeId);
    let kept = |starts: &[NodeId], named: &[NodeId]| Kept {
        systems: [old_7, old_8, new_9]
            .map(|node| (vec![node], Some(node), Some(Fence(1))))
            .to_vec(),
        starts: starts.to_vec(),
        clock: named.to_vec(),
        recorded: named.to_vec(),
    };
    let case = |named: &[NodeId], left: &[NodeId]| {
        (kept(&[new_9], named), kept(&[], named), left.to_vec())
    };
    let all = [old_7, old_8, new_9];
    assert_eq!(
        seen,
        [
            case(&all, &[]),
            case(&all, &[]),
            case(&[new_9], &[old_7]),
            case(&all, &[]),
        ],
        "[G-LOST-LEDGER] with no launcher's disk, with no disk of its own, with none of the two, and with an old copy of \
         the launcher's disk: what the first restart leaves, what the second one leaves, and System 7's processes 60 ticks \
         after its last player left"
    );
}

/// ★ F8-14c, GATE 2 (g) (ruling PH83; the step 1 plan's §3.117 item 4): AN ORDERED STOP IS NO END. System 7 is empty, its
/// shard is stopped, and the process closes its store for 40 ticks. Required, exact: from the order on the shard is gone
/// for good (no crossing goes to it), and its process has ended only from the launcher's word on. A hand-over reads the
/// second word, because a process that still closes can hold what it held. PREDICTED on the code before F8-14c: does not
/// build (it has no second word).
///
/// **Example.** The last player leaves the home planet, and the planet's computer writes its store for 11 seconds. In
/// these seconds nobody crosses to the planet. A hand-over that still names that computer waits, and it goes on when the
/// computer is off.
#[test]
fn g_ended_party_g_an_ordered_stop_is_no_end() {
    let (sky, home) = (galaxy(), system(7));
    let idle = [(&sky, KEEP), (&home, EMPTY)];
    let mut life = Life::first(SLOW);
    let node = life.started(&[(&sky, KEEP), (&home, KEEP)], &home);
    // (gone for good, its process ended)
    let words = |life: &mut Life| (life.rlm().retired(node), life.rlm().ended(node));
    let runs = words(&mut life);
    life.stopped(&idle);
    let mut closes = Vec::new();
    while life.machine.at().runs.contains_key(&node) {
        closes.push(words(&mut life));
        life.tick(&idle);
    }
    let closed = words(&mut life);
    assert_eq!(
        (runs, closes, closed),
        ((false, false), vec![(true, false); 40], (true, true)),
        "[G-ENDED-PARTY (g)] (gone for good, its process ended) while the shard runs, in each tick while it closes, and \
         after the word"
    );
}

/// The shard of System 7 in [`cut`] and in [`alone`]: the launcher did not start it.
const SEVEN: NodeId = NodeId(107);
/// The gateway there. It hears the clock too, and the launcher did not start it either.
const GATEWAY: NodeId = NodeId(3);

/// What two cut-off shards keep ([`cut`]), in ticks from the cut on.
#[derive(Debug, PartialEq, Eq)]
struct Cut {
    /// When the keys of System 7, and of the hull 7 that is parked there, left their anchor.
    anchor: [Option<u64>; 2],
    /// When the keys of System 8, and of the hull 8, left the shard that the launcher started.
    launched: [Option<u64>; 2],
    /// When the launcher stopped the process of that shard.
    stopped: Option<u64>,
    /// When the next process of System 7, and the next one of System 8, started.
    next: [Option<u64>; 2],
    /// The corrections that the audit of the paced kernel made.
    corrected: u64,
}

/// System 7 runs at an anchor and System 8 at a launched shard, each one with a hull parked in it, and a player wants both
/// systems. The links of both shards are cut at one time, the gateway's link stands, and the run goes on for 320 ticks
/// under the bounds `d3`. The links of both shards stand again from the tick `back_in` on.
fn cut(d3: D3, back_in: Option<u64>) -> Cut {
    let (sky, seven, eight) = (galaxy(), system(7), system(8));
    let wanted = [(&sky, KEEP), (&seven, KEEP), (&eight, KEEP)];
    let anchors = vec![GATEWAY, SEVEN];
    let mut life = Life::first_under(QUICK, &D3 { anchors, ..d3 });
    life.grant(DirectoryKey::Realm(seven.lowered()), SEVEN);
    let launched = life.started(&wanted, &eight);
    let keys = [
        (DirectoryKey::Realm(seven.lowered()), SEVEN),
        (exterior(7), SEVEN),
        (DirectoryKey::Realm(eight.lowered()), launched),
        (exterior(8), launched),
    ];
    life.grant(exterior(7), SEVEN);
    life.grant(exterior(8), launched);
    life.tick(&wanted);
    life.hub.kill(SEVEN);
    life.hub.kill(launched);
    let (mut left, mut stopped, mut next) = ([None; 4], None, [None; 2]);
    for tick in 1..=320 {
        if back_in == Some(tick) {
            life.answers(SEVEN);
            life.answers(launched);
        }
        life.tick(&wanted);
        life.gone(&keys, &mut left, tick);
        stopped = stopped.or(life.machine.at().stops.contains(&launched).then_some(tick));
        for (next, coord) in next.iter_mut().zip([&seven, &eight]) {
            let runs = life.runs(coord);
            *next = next.or(runs.iter().any(|node| *node != launched).then_some(tick));
        }
    }
    let [seven_at, hull_seven_at, eight_at, hull_eight_at] = left;
    Cut {
        anchor: [seven_at, hull_seven_at],
        launched: [eight_at, hull_eight_at],
        stopped,
        next,
        corrected: life.rlm().ledger().pace_counts().corrections,
    }
}

/// ★ F8-15a, G-SHARD-HORIZON (ruling PH83; the step 1 plan's §3.118 item 4; amends G-ANCHOR-HORIZON of F8-14c, §3.117
/// item 4): the links of an anchor and of a launched shard are cut at one time ([`cut`]). One rule holds for both,
/// because both can still run behind the cut, with players in them. Required, exact, in ticks from the cut on:
/// - with the shipped cloud set (the notices come in the ticks 2, 3 and 4): the two keys of each shard stand for D-3's
///   horizon and go in tick 143 (2 + 140, and strictly past it). The launched shard's process is stopped in that tick,
///   and the next process of each system starts in tick 145;
/// - with the renewals off, where the horizon is 0 and one notice latches: the keys go in tick 3, the process is
///   stopped there, and the next ones start in tick 5;
/// - with the cloud set, and both links standing again from tick 102 on: each shard keeps both keys to the end, no
///   process is stopped and none starts;
/// - in each run the audit of the paced kernel corrects nothing, and each sweep agrees with its specification (the check
///   of a debug build).
///
/// PREDICTED on the code before F8-15a: FAILS (the launched shard's keys go in tick 4 and in tick 2, and its process is
/// stopped there, also where its link stands again later).
///
/// **Example.** The cable of the planet's computer is out for five seconds, and ten players walk on that planet. The
/// planet and the ship that is parked on it stay with that computer, whoever started it. If the cable stays out, that
/// computer pauses the planet by itself, and then the orchestrator stops it and starts another one.
#[test]
fn g_shard_horizon_a_cut_off_shard_keeps_its_realm_for_its_bound() {
    let runs = [
        cut(D3::cloud(), None),
        cut(D3::off(), None),
        cut(D3::cloud(), Some(102)),
    ];
    let wanted = [(Some(143), Some(145)), (Some(3), Some(5)), (None, None)];
    assert_eq!(
        runs,
        wanted.map(|(gone, next)| Cut {
            anchor: [gone; 2],
            launched: [gone; 2],
            stopped: gone,
            next: [next; 2],
            corrected: 0
        }),
        "[G-SHARD-HORIZON] with the shipped cloud set, with the renewals off, and with the cloud set and both links \
         back in tick 102"
    );
}

/// The shards that the launcher started for the Systems 8 and 9 in [`alone`].
const EIGHT: NodeId = NodeId(1_000);
const NINE: NodeId = NodeId(1_001);

/// What an orchestrator does over a cut of its own cable ([`alone`]), in ticks from the cut on.
#[derive(Debug, PartialEq, Eq)]
struct Alone {
    /// When the keys left their holders: System 7 and the hull 7 parked there, System 8 and the hull 8, and System 9.
    left: [Option<u64>; 5],
    /// When the row of a player's session left its gateway.
    session: Option<u64>,
    /// The shards that it stopped after the cut, and those that it started.
    stops: Vec<NodeId>,
    starts: Vec<NodeId>,
    /// The corrections that the audit of the paced kernel made.
    corrected: u64,
}

/// The orchestrator's own cable is cut for 400 ticks: the gateway, the anchor of System 7, the launched shards of the
/// Systems 8 and 9 and the galaxy's shard, which says the demands, all go silent at one time. Then the cable is whole,
/// and each of these nodes but the ones of `dead` answers in that tick. System 8 says from then on that nobody is in
/// it, as an empty realm does, and the galaxy says 60 ticks later that a player wants all three systems, because its
/// own link needs that time. The run goes on for 600 ticks.
fn alone(dead: &[NodeId]) -> Alone {
    let (sky, seven, eight, nine) = (galaxy(), system(7), system(8), system(9));
    let wanted = [(&sky, KEEP), (&seven, KEEP), (&eight, KEEP), (&nine, KEEP)];
    let anchors = vec![GATEWAY, SEVEN];
    let d3 = D3 {
        anchors,
        ..D3::cloud()
    };
    let mut life = Life::first_under(QUICK, &d3);
    life.grant(DirectoryKey::Realm(seven.lowered()), SEVEN);
    let launched = [&eight, &nine].map(|coord| life.started(&wanted, coord));
    assert_eq!(launched, [EIGHT, NINE], "(the two launched shards)");
    life.grant(exterior(7), SEVEN);
    life.grant(exterior(8), EIGHT);
    let session = DirectoryKey::Session(vd_core::SessionId(5));
    let gateway = AuthorityRef::Gateway(GATEWAY);
    let _ = life
        .dir()
        .grant(session, gateway, Fence(1), UniverseTick(0));
    let keys = [
        (DirectoryKey::Realm(seven.lowered()), SEVEN),
        (exterior(7), SEVEN),
        (DirectoryKey::Realm(eight.lowered()), EIGHT),
        (exterior(8), EIGHT),
        (DirectoryKey::Realm(nine.lowered()), NINE),
        (session, GATEWAY),
    ];
    life.tick(&wanted);
    let nodes = [GATEWAY, SEVEN, EIGHT, NINE];
    nodes.iter().for_each(|node| life.hub.kill(*node));
    let before = life.machine.at().starts.len();
    let mut left = [None; 6];
    for tick in 1..=600 {
        let said: &[Said<'_>] = match tick {
            ..400 => &[],
            400..460 => &[(&eight, EMPTY)],
            _ => &wanted,
        };
        let answer = nodes
            .iter()
            .filter(|node| (tick == 400) & !dead.contains(node));
        answer.for_each(|node| life.answers(*node));
        life.tick(said);
        life.gone(&keys, &mut left, tick);
    }
    let [seven, hull_seven, eight, hull_eight, nine, session] = left;
    let site = life.machine.at().clone();
    Alone {
        left: [seven, hull_seven, eight, hull_eight, nine],
        session,
        stops: site.stops,
        starts: site.starts[before..].to_vec(),
        corrected: life.rlm().ledger().pace_counts().corrections,
    }
}

/// ★ F8-15a, G-ISOLATED-ORCHESTRATOR (ruling PH83; the step 1 plan's §3.118 item 4): an orchestrator that hears nobody
/// judges nobody ([`alone`]). Required:
/// - (a) each node answers after the cut: no key leaves its holder, no lease is reaped, no process is stopped and none
///   starts. System 8, which says that it is empty before its parent can say that a player wants it, stays too;
/// - (b) only the shard of System 9 answers after the cut: the others are judged from its first word on, and not from
///   the cut on. The keys of the Systems 7 and 8 and of their hulls go in tick 541 (400 + 140, and strictly past it),
///   the gateway's session row at the first sweep of the reaper from tick 540 on (it comes each 4 ticks), System 8's
///   process is stopped, and the next processes of the two systems start;
/// - in each run the audit of the paced kernel corrects nothing, and each sweep agrees with its specification.
///
/// PREDICTED on the code before F8-15a: FAILS in both (the keys of the launched shards go in tick 4 and their processes
/// are stopped, and those of System 7 go in tick 143).
///
/// **Example.** Somebody pulls the cable of the orchestrator's computer and plugs it in again 20 seconds later. Each
/// planet, each ship and each player is where they were. Before, the orchestrator stopped every planet's computer.
#[test]
fn g_isolated_orchestrator_one_that_hears_nobody_judges_nobody() {
    let all_back = alone(&[]);
    assert_eq!(
        all_back,
        Alone {
            left: [None; 5],
            session: None,
            stops: vec![],
            starts: vec![],
            corrected: 0
        },
        "[G-ISOLATED-ORCHESTRATOR (a)] each node answers after the cut"
    );
    let mut one_back = alone(&[GATEWAY, SEVEN, EIGHT]);
    let session = one_back.session.take();
    assert_eq!(
        one_back,
        Alone {
            left: [Some(541), Some(541), Some(541), Some(541), None],
            session: None,
            stops: vec![EIGHT],
            starts: vec![NodeId(1_002), NodeId(1_003)],
            corrected: 0
        },
        "[G-ISOLATED-ORCHESTRATOR (b)] the shard of System 9 alone answers after the cut"
    );
    assert!(
        (Some(540)..Some(544)).contains(&session),
        "[G-ISOLATED-ORCHESTRATOR (b)] the session row goes in tick {session:?}"
    );
}

/// ★ GATE 7, G-LATE-WORD: a shard of System 7 starts and never registers; it registers after 100 ticks; then it is stopped,
/// and no signal ends it for 100 ticks more, while a player wants System 7. Required, exact: the wait of the start is
/// counted and told once, at its limit of 6 ticks, and that of the stop once, at its limit of 60; no other shard starts;
/// the count stays when the shard registers and when its word comes; the next start is ordered in the tick of that word.
/// PREDICTED on the code before F8-14b: does not build (it has no such count).
///
/// **Example.** A planet's computer repairs its store for fourteen minutes. The log says once that it is late. No second
/// computer tries to open the same store, and the planet works when the repair is over.
#[test]
fn g_late_word_a_wait_that_passes_its_bound_is_told_once_and_starts_nothing() {
    let (sky, home) = (galaxy(), system(7));
    let wanted = [(&sky, KEEP), (&home, KEEP)];
    let mut life = Life::first(HANGS);
    life.tick(&wanted);
    // The tick, from the order on, in which the count of the overdue waits grew, and the counts after 100 ticks.
    let overdue = |life: &mut Life| {
        let before = life.counted()[2];
        let mut grew = Vec::new();
        for tick in 1..=100 {
            life.tick(&wanted);
            let grown = life.counted()[2] - before;
            grew.extend((grown > grew.len() as u64).then_some(tick));
        }
        (grew, life.counted(), life.machine.at().starts.len())
    };
    let the_start = overdue(&mut life);
    let node = life.machine.at().starts[0];
    life.machine.at().boot(node);
    life.tick(&wanted);
    let registered = (life.holder(&home), life.counted());
    life.stopped(&[(&sky, KEEP), (&home, EMPTY)]);
    let the_stop = overdue(&mut life);
    life.machine.at().crash(node);
    life.tick(&wanted);
    let at_the_word = life.counted();
    assert_eq!(
        (the_start, registered, the_stop, at_the_word),
        (
            (vec![6], [1, 0, 1], 1),
            (Some(NodeId(1_000)), [1, 0, 1]),
            (vec![60], [1, 0, 2], 1),
            [2, 0, 2]
        ),
        "[G-LATE-WORD] the start: (the ticks in which a wait was told; the starts, the failures and the overdue waits; the \
         processes that started); at the registration: (the holder; the counts); the stop, as the start; the counts in the \
         tick of the word"
    );
}

/// ★ G-ENDED-ANSWER (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): ONLY AN END IS TOLD AS AN END. A node asks
/// the orchestrator where six computers listen: a shard that runs; one that is told to stop and still closes its store;
/// one that ended; one that ended in an earlier life of the orchestrator; a number that nobody ever gave; and the
/// gateway, which the operator started. The orchestrator's own transport still holds the old address of each of the
/// first four, as the production mesh does for each shard that the launcher started. Required: an address, nothing, "it
/// ended", "it ended", nothing, an address.
///
/// RESTATED BEFORE ITS RUN: PREDICTED on the code before: FAILS: the second, the third and the fourth get the old
/// address.
///
/// **Example.** The gateway lost the computer of a ship and asks where it is. The ship's last player left and its
/// computer ended, so the answer is that it ended, and the gateway keeps nothing for it. Before, the answer was the old
/// address, and the gateway dialed it for ever.
#[test]
fn g_ended_answer_only_an_end_is_told_as_an_end() {
    const GATEWAY: NodeId = NodeId(3);
    const NOBODY: NodeId = NodeId(5_000);
    let sky = galaxy();
    let [old, gone, closes, runs] = [7, 8, 9, 10].map(system);
    let lives_and_ends = |life: &mut Life, realm: &RealmCoord| {
        let node = life.started(&[(&sky, KEEP), (realm, KEEP)], realm);
        let _ = life.over_the_end_of(&[(&sky, KEEP), (realm, EMPTY)], node);
        node
    };
    let mut earlier = Life::first(QUICK);
    let first = lives_and_ends(&mut earlier, &old);
    let mut life = Life::on(earlier.disks.clone(), earlier.machine.clone());
    let second = lives_and_ends(&mut life, &gone);
    life.machine.at().manners = SLOW;
    let both = [(&sky, KEEP), (&closes, KEEP), (&runs, KEEP)];
    let third = life.started(&both[..2], &closes);
    let fourth = life.started(&both, &runs);
    life.machine.at().stops.clear();
    let said = [(&sky, KEEP), (&closes, EMPTY), (&runs, KEEP)];
    life.stopped(&said);
    assert_eq!(
        [first, second, third, fourth],
        [1_000, 1_001, 1_002, 1_003].map(NodeId)
    );
    assert!(
        life.machine.at().runs.contains_key(&third),
        "(it still closes)"
    );

    let here = |port: u16| {
        (
            std::net::Ipv4Addr::LOCALHOST.to_ipv6_mapped().octets(),
            port,
        )
    };
    let ports = [
        (first, 1_024),
        (second, 1_026),
        (third, 1_028),
        (fourth, 1_030),
        (GATEWAY, 7_500),
    ];
    let booked = BTreeMap::from(ports.map(|(node, port)| (node, here(port))));
    let booked = BookedAddresses(Box::new(move |node| booked.get(&node).copied()));
    life.orch.world_mut().insert_resource(booked);
    let counts = |life: &mut Life| {
        let stats = life.orch.world_mut().resource::<OrchestratorStats>();
        [
            stats.peer_locates_answered,
            stats.peer_ends_told,
            stats.peer_locates_unknown,
        ]
    };
    let before = counts(&mut life);
    let _ = life.sky.drain_inbound();
    for node in [fourth, third, second, first, NOBODY, GATEWAY] {
        let at = UniverseTick(0);
        let ask = InterShardFlow::PeerLocate(PeerLocate { node, at });
        let ask: Bytes = postcard::to_allocvec(&ask).expect("encode").into();
        let _ = life
            .sky
            .send(ORCH, MsgClass::Membership, ask)
            .expect("sent");
    }
    life.tick(&said);
    let answer = |event: Inbound| match event {
        Inbound::Wire { bytes, .. } => match postcard::from_bytes(&bytes) {
            Ok(InterShardFlow::PeerLocated(answer)) => Some((answer.node, answer.address())),
            _ => None,
        },
        _ => None,
    };
    let heard = life.sky.drain_inbound().into_iter();
    let answers: BTreeMap<NodeId, _> = heard.filter_map(answer).collect();
    let after = counts(&mut life);
    let ended = None;
    assert_eq!(
        (answers, [0, 1, 2].map(|k| after[k] - before[k])),
        (
            BTreeMap::from([
                (fourth, Some(here(1_030))),
                (second, ended),
                (first, ended),
                (GATEWAY, Some(here(7_500))),
            ]),
            [2, 2, 2]
        ),
        "[G-ENDED-ANSWER] (each answer: the address, or that the computer ended; how many addresses and how many ends \
         were told, and how many questions have no answer)"
    );
}

/// ★ G-ORCH-FORGETS (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4): THE ORCHESTRATOR FORGETS A SHARD THAT
/// ENDED, IN THE TICK OF THE WORD. The shard of System 7 is told to stop and closes its store for 40 ticks, and the
/// orchestrator has a message for it in each tick. Required, exact: nothing is forgotten while the shard closes; in the
/// tick of the word the transport is told once to forget it, and that tick's message is dropped; each later message is
/// dropped with no question. After 1 024 ticks the memory of the end goes too. One more message goes out and comes
/// back; the launcher's ledger answers it, so the transport is told once more, and no question stays. PREDICTED on the
/// code before: FAILS (the transport is told nothing).
///
/// **Example.** A star system's computer ended because nobody was near. The orchestrator keeps no lane and no window
/// for it, and after a year of flights it holds the computers that run now and no other one.
#[test]
fn g_orch_forgets_a_shard_that_ended_in_the_tick_of_its_word() {
    const LOOKS: usize = 60;
    let (sky, home) = (galaxy(), system(7));
    let mut life = Life::first(SLOW);
    let node = life.started(&[(&sky, KEEP), (&home, KEEP)], &home);
    let idle = [(&sky, KEEP), (&home, EMPTY)];
    life.stopped(&idle);
    let _ = life.forgot();
    let mut seen = Vec::new();
    for _ in 0..LOOKS {
        life.says_to(node);
        life.tick(&idle);
        let runs = life.machine.at().runs.contains_key(&node);
        seen.push((runs, life.forgot()));
    }
    let closing = seen.iter().filter(|(runs, _)| *runs).count();
    let mut wanted = vec![(true, (vec![], 0)); closing];
    wanted.push((false, (vec![node], 1)));
    wanted.resize(LOOKS, (false, (vec![], 1)));
    assert_eq!(
        seen, wanted,
        "[G-ORCH-FORGETS] each tick: (the shard's process runs; whom the transport forgot; the messages dropped)"
    );

    let long = |life: &mut Life| {
        for _ in 0..1_100 {
            life.tick(&idle);
        }
        (life.forgot(), life.questions())
    };
    let the_memory_went = long(&mut life);
    life.says_to(node);
    let mut later = Vec::new();
    for _ in 0..4 {
        life.tick(&idle);
        later.push((life.forgot(), life.questions()));
    }
    let nothing = (vec![], 0);
    let again = [
        (nothing.clone(), [0, 0]),
        ((vec![node], 0), [0, 1]),
        (nothing.clone(), [0, 1]),
        (nothing.clone(), [0, 1]),
    ];
    assert_eq!(
        (the_memory_went, later, long(&mut life)),
        ((nothing.clone(), [0, 0]), again.to_vec(), (nothing, [0, 0])),
        "[G-ORCH-FORGETS] 1 100 ticks after the word; the four ticks from a late message on; 1 100 ticks after that: \
         ((whom the transport forgot; the messages dropped); [the open questions; the remembered ends])"
    );
}

/// ★ GATE 8, G-SETS-BOUNDED: a thousand star systems start and register; then half of them are stopped, and the shards of
/// the other half crash; then a thousand others each start twice and die before they register. Nobody wants any of them at
/// the end. Required, exact: each set of the launcher, of the realm manager and of the two disks, and the launcher's files,
/// are as long at the end as before the first start (0), and each of them that a running shard needs held a thousand while
/// the thousand ran. PREDICTED on the code before F8-14b: FAILS (the launcher keeps each node that ever ended).
///
/// ★ F8-14c (ruling PH83; the step 1 plan's §3.117 item 4, gate 3): and each set of the liveness tracker. The clock's
/// message of the tick in which a process ended comes back, one tick after the word. PREDICTED on the code before F8-14c:
/// FAILS in this set alone (500 entries after the first thousand, and 2 500 at the end).
///
/// **Example.** The cluster runs for a year, and players visit a million star systems. The orchestrator's memory holds the
/// computers that run now, and not the ones of last spring.
#[test]
fn g_sets_bounded_a_shard_that_ended_leaves_nothing() {
    let systems = |from: u64, to: u64| (from..to).map(system).collect::<Vec<_>>();
    fn say(of: &[RealmCoord], verb: DemandVerb) -> Vec<Said<'_>> {
        of.iter().map(|coord| (coord, verb)).collect()
    }
    let mut life = Life::first(QUICK);
    let before = life.all_lengths();
    let (stopped, crashed) = (systems(0, 500), systems(500, 1_000));
    life.tick(&say(&systems(0, 1_000), KEEP));
    for _ in 0..12 {
        life.tick(&say(&stopped, EMPTY));
    }
    let running = life.all_lengths();
    let _ = life.until(&say(&stopped, EMPTY), |life| {
        life.machine.at().runs.len() == crashed.len()
    });
    {
        let mut site = life.machine.at();
        let left: Vec<NodeId> = site.runs.keys().copied().collect();
        for node in left {
            site.crash(node);
        }
    }
    for _ in 0..5 {
        life.tick(&[]);
    }
    let (after_the_first, counted) = (life.all_lengths(), life.counted());
    life.machine.at().manners = DIES;
    life.tick(&say(&systems(1_000, 2_000), KEEP));
    for _ in 0..25 {
        life.tick(&[]);
    }
    let zeros = vec![0; before.len()];
    assert_eq!(
        (before, after_the_first, life.all_lengths()),
        (zeros.clone(), zeros.clone(), zeros),
        "[G-SETS-BOUNDED] the length of each set: before the first start, after the first thousand, after the second one"
    );
    assert_eq!(
        (running, counted, life.counted()),
        (
            vec![
                0, 1_000, 1_000, 0, 2_000, 0, 0, 0, 0, 0, 0, 0, 0, // the launcher
                1_000, 1_000, 0, // the files, the records, the written stops
                0, 0, 0, 1_000, 0, 0, 0, 1_000, // the realm manager
                0, 0 // the liveness tracker
            ],
            [1_000, 0, 0],
            [3_000, 2_000, 0]
        ),
        "[G-SETS-BOUNDED] (the lengths while the first thousand run; the starts, the failures and the overdue waits after \
         the first thousand, and at the end)"
    );
}
