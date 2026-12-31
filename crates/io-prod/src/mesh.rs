//! THE MESH: how the programs of the game speak to each other (F8-15a, ruling PH83; the step 1 plan's §3.118). Each
//! program has one QUIC endpoint, and each link stands under the cluster's mutual trust ([`crate::trust`]).
//!
//! - `link`: when a peer is dialed again, and when the game hears that it cannot be reached. Two pure rules.
//! - `peer`: the link toward one peer. One task dials it, says the notices and sends the datagrams.
//! - `door`: what waits toward a peer, in bytes. The one bound of each queue.
//! - `lane`: one reliable class toward one peer, with its own queue, its own numbers, its own disk round and its own
//!   stream.
//! - `serve`: the door of a node, and what comes in over a connection.
//! - `inbox`: what came and the game did not read yet, in rooms that are bounded by their bytes.
//! - this file: the configuration, the counters, the two ledgers (what a lane still owes, what a node already took),
//!   and the game's side ([`MeshTransport`], [`MeshControl`]).
//!
//! A peer that is slow, gone or unknown costs nobody but itself, and a slow class toward it costs no other class. A
//! computer is spoken to over this node's own dial. A client has no address, so it is answered over the connection that
//! it dialed, and that connection is its session.
//!
//! A frame says who it is from. That word can be trusted, because each link is mutually authenticated against the
//! cluster's trust and one connection speaks for one name. A source address says nothing.

mod door;
#[cfg(test)]
mod ended_gates;
mod inbox;
mod lane;
mod link;
mod peer;
mod pictures;
mod serve;

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use tokio::sync::{Semaphore, watch};
use tokio::task::JoinHandle;
use tokio::time::Instant;
use vd_core::{MsgId, NodeId};
use vd_sim::io::{
    Bytes, Durability, Inbound, MsgClass, PeerLink, PeerResetCause, SendError, Transport,
    waiting_weight as weight,
};

use self::door::Part;
use self::inbox::{Inbox, Queued};
use self::link::{Pace, Series};
use self::peer::{
    CLOSED_ADDRESS_CHANGED, CLOSED_BLIP, CLOSED_PEER_ENDED, PeerLane, Since, Standing, close,
};
use self::serve::{ClientLink, HeardFrom};
use crate::outbox::{OUTBOX_WRITER_CHANNEL_DEPTH, OutboxKey, OutboxSink, SharedOutbox};
use crate::trust::{ClusterTrust, Dialer, LinkRole};
use crate::{OutFrame, ProdIoError, ReliableFrame};

/// The 1-byte tag consumed FIRST on every mesh uni stream (before the `wire::framing` loop; never inside
/// `frame_payload`). A DATA stream carries [`ReliableFrame`]s; an ACK stream carries [`crate::AckFrame`]s back over the
/// SAME connection. The loopback bridge (lib.rs) is a SEPARATE transport that writes NO tag and never interoperates
/// with the mesh.
const STREAM_KIND_DATA: u8 = 0x00;
const STREAM_KIND_ACK: u8 = 0x01;

/// What a uni stream carries, by its first byte.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamKind {
    Data,
    Ack,
}

/// Classify the first byte of a stream. `None`: nothing that this mesh knows, so the stream is dropped whole.
fn stream_kind(tag: u8) -> Option<StreamKind> {
    if tag == STREAM_KIND_DATA {
        Some(StreamKind::Data)
    } else if tag == STREAM_KIND_ACK {
        Some(StreamKind::Ack)
    } else {
        None
    }
}

/// A lock that stays in use after another task died with it: each value behind one of these locks is whole at each
/// moment.
fn lock<T: ?Sized>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Mesh configuration — ONE struct, no inline literals at use sites.
#[derive(Clone, Debug)]
pub struct MeshConfig {
    pub local: NodeId,
    pub bind: SocketAddr,
    /// Where the computers listen that this program knows at its boot. The game books others later
    /// ([`Transport::book_peer`]).
    pub peers: BTreeMap<NodeId, SocketAddr>,
    /// What this program is to those that it dials. A client has no door: it dials its gateway and is answered over
    /// that same connection.
    pub role: LinkRole,
    /// How much this node holds for its game before the game reads it, in bytes: so much of the computers' words, so much of
    /// their datagrams, as much again of the clients' ones, and so much of the ground's tiles. The newest datagrams count,
    /// so an older one goes. A reliable frame waits at its sender.
    pub inbox_max_bytes: u32,
    /// How many connections may shake hands at one time at this node's door. Others wait. A connection that stands
    /// holds no place here, so no count of served peers stops a node.
    pub max_handshakes: usize,
    /// How many clients this node serves at one time. One more is refused, counted
    /// ([`MeshStats::client_links_refused`]).
    pub clients_max: usize,
    /// The steps between two dials of a peer that does not answer: from `min`, doubled each time, up to `max`. A dead
    /// host is never dialed at the tick rate.
    pub redial_backoff_min: Duration,
    pub redial_backoff_max: Duration,
    /// A link that this program dialed ends when nothing came from the peer for this long. For two computers of a
    /// cluster the boot derives it from the leases, because the game must hear of a silent death before a lease is
    /// given to another computer.
    pub idle_timeout: Duration,
    /// The number of this process's life, stamped on every reliable frame. A higher one tells a receiver that the
    /// sender RESTARTED, so it starts its count again. Bins pass `VD_PROCESS_INCARNATION`.
    pub process_incarnation: u64,
    /// ★ THE WORLD THIS PROCESS SERVES, as the generation folded over its shape constants.
    ///
    /// It rides on the transport handshake beside the coordinate unit, and two nodes that disagree about
    /// EITHER cannot connect at all. The unit alone was not enough: two builds can count in the same
    /// millimetres and still disagree about how big the galaxy is, and then they shake hands, decode every
    /// message cleanly, and put the same player in two different places. Nothing crashes. Nothing logs.
    ///
    /// Supplied by the boot, because the world's shape lives in the world generator and this crate cannot
    /// reach it — which is the same reason the saved-data label takes it as an argument.
    pub world_generation: u64,
    /// The at-least-once redelivery tuning. Checked LOUD at the boot.
    pub reliability: MeshReliabilityTuning,
}

/// The default of [`MeshConfig::max_handshakes`].
pub const DEFAULT_MAX_HANDSHAKES: usize = 256;
/// The default of [`MeshConfig::clients_max`].
pub const DEFAULT_CLIENTS_MAX: usize = 4096;
/// The default of [`MeshConfig::idle_timeout`], and what a node's door always states. Of the two ends' times the
/// shorter one counts, so the program that dials decides.
pub const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(20);
/// How often in one idle time the program that dials gives a sign of life. A link survives the loss of all but one of
/// them.
const SIGNS_OF_LIFE_PER_IDLE: u32 = 4;
/// How many streams the other end of a connection may hold open. One task reads each, and it holds one message of 1 MiB at
/// most. A peer opens one stream for each reliable class and one for its acknowledgements, six of them. The other places are
/// for the classes to come.
const STREAMS_PER_CONNECTION: u32 = 16;

/// What one lane may hold that its peer did not take yet. 4 MiB.
///
/// ★ It holds what one tick says, whatever that is (F8-17c, ruling PH86; the step 1 plan's §3.129). A gateway serves
/// [`DEFAULT_CLIENTS_MAX`] clients at most. Where all of them fly near each other in one star system, that system's
/// computer says 2.1 MB of datagrams to the gateway in one tick.
pub const DEFAULT_RETRY_BUFFER_MAX_BYTES: usize = 4 * 1024 * 1024;
/// The default of [`MeshConfig::inbox_max_bytes`]: 16 MiB, the windows of four lanes. One computer holds a quarter of the
/// datagrams' room at most ([`Inbox`]). That is seven ticks of a star system with a thousand pilots, and one whole tick of
/// one whose pilots fill the gateway. So a gateway that is late for longer has the newest level whole.
pub const DEFAULT_INBOX_MAX_BYTES: u32 = 16 * 1024 * 1024;
/// The ground's lane has room for what its producers fill it with and for one more of the longest messages, so it
/// never refuses a tile (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (n)).
const _: () = assert!(
    DEFAULT_RETRY_BUFFER_MAX_BYTES
        >= vd_sim::runtime::BULK_AHEAD_BYTES + vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize
);
/// How many steps of the redial series pass before the game hears the first time that a peer cannot be reached. A short
/// cut costs no notice.
pub const DEFAULT_CONFIRM_UNREACHABLE_AFTER_RETRIES: u32 = 3;
/// The redial series starts with this step and doubles it up to [`DEFAULT_REDIAL_BACKOFF_MAX`]. ONE home: the rigs of the
/// scenarios play the same series.
pub const DEFAULT_REDIAL_BACKOFF_MIN: Duration = Duration::from_millis(50);
/// See [`DEFAULT_REDIAL_BACKOFF_MIN`].
pub const DEFAULT_REDIAL_BACKOFF_MAX: Duration = Duration::from_secs(5);

/// The peer-address auto-resolver cadence — the missing PRODUCTION caller of [`MeshControl::update_peer_addr`].
/// A background task re-resolves each booked peer's DNS name this often and pushes a CHANGED address, so a
/// rescheduled peer (new pod IP, SAME DNS name) is re-plumbed for INITIATED traffic. Deliberately a FEW HUNDRED
/// ms — WELL under the time in which the orchestrator confirms a silent peer dead (6.5 s in the cloud's set) so the
/// re-plumb lands before a moved-but-recoverable peer is declared dead; NOT a multiple of the redial backoff
/// (which is deliberately larger). It is a FIXED const (not operator-tunable), so this coherence holds BY
/// CONSTRUCTION — there is NO boot cross-check (`vd-bins` `spawn_peer_resolver_if_configured` records "not a
/// tunable, so no boot cross-check is owed"); a future move to an operator-tunable interval must add one.
pub const DEFAULT_PEER_RERESOLVE_INTERVAL: Duration = Duration::from_millis(500);
/// A short settle after boot before the FIRST re-resolve: the entrypoint already resolved the initial addrs,
/// so the first tick is a no-op on an unchanged cluster; this just avoids racing that boot resolution.
pub const DEFAULT_PEER_RERESOLVE_INITIAL_DELAY: Duration = Duration::from_secs(1);

/// Peer-address auto-resolver tuning — the ONE config home (no inline literals at use sites), mirroring
/// [`MeshReliabilityTuning`]. Plain (not `Serialize`): operational tuning, never persisted. A FAILED resolve is
/// simply retried at the next `interval` (no separate failure backoff — the interval already paces the resolves
/// far below any CoreDNS-hammering rate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PeerResolveTuning {
    /// How often the auto-resolver re-resolves each peer's DNS name. Must be > 0 (a 0 interval busy-spins).
    pub interval: Duration,
    /// A settle after boot before the first re-resolve.
    pub initial_delay: Duration,
}

impl Default for PeerResolveTuning {
    fn default() -> Self {
        PeerResolveTuning {
            interval: DEFAULT_PEER_RERESOLVE_INTERVAL,
            initial_delay: DEFAULT_PEER_RERESOLVE_INITIAL_DELAY,
        }
    }
}

/// A `PeerResolveTuning` field out of range — surfaced loud at boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PeerResolveTuningError {
    #[error("peer re-resolve interval must be > 0")]
    IntervalZero,
}

impl PeerResolveTuning {
    /// Reject an out-of-range field (fail-loud at boot). Equality-comparable typed error (HR5(d)).
    ///
    /// # Errors
    /// [`PeerResolveTuningError::IntervalZero`] if the interval is zero (a 0 timer busy-spins).
    pub fn validate(&self) -> Result<(), PeerResolveTuningError> {
        if self.interval.is_zero() {
            return Err(PeerResolveTuningError::IntervalZero);
        }
        Ok(())
    }
}

/// At-least-once redelivery tuning — the ONE config home for the redelivering transport (no inline
/// literals at use sites). Plain (not `Serialize`): operational tuning, never persisted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshReliabilityTuning {
    /// What one lane may hold that its peer did not take yet, in bytes. The lane's door refuses a frame that passes it,
    /// and the game keeps that frame and gives it again. It must hold at least one MAXIMAL FRAMED frame
    /// (`MAX_STREAM_FRAME_BYTES` `total_len` + the 4-byte length prefix).
    pub retry_buffer_max_bytes: usize,
    /// The steps of the redial series before the first `NodeUnreachable` of a peer that is owed something. At least 1.
    pub confirm_unreachable_after_retries: u32,
}

impl Default for MeshReliabilityTuning {
    fn default() -> Self {
        MeshReliabilityTuning {
            retry_buffer_max_bytes: DEFAULT_RETRY_BUFFER_MAX_BYTES,
            confirm_unreachable_after_retries: DEFAULT_CONFIRM_UNREACHABLE_AFTER_RETRIES,
        }
    }
}

/// A `MeshReliabilityTuning` field out of range — surfaced loud at `spawn_mesh` boot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MeshReliabilityTuningError {
    #[error(
        "retry_buffer_max_bytes must be >= one maximal framed frame (max stream frame + 4-byte prefix)"
    )]
    RetryBufferTooSmall,
    #[error("confirm_unreachable_after_retries must be >= 1")]
    ConfirmRetriesZero,
}

impl MeshReliabilityTuning {
    /// Reject an out-of-range field (fail-loud at boot). Branchless-faithful: one `if` per arm, in
    /// order, each returning its specific typed error (HR5(d) — equality-comparable, no `matches!`).
    ///
    /// # Errors
    /// The specific [`MeshReliabilityTuningError`] for the first out-of-range field.
    pub fn validate(&self) -> Result<(), MeshReliabilityTuningError> {
        // The cap is on the length ON THE WIRE = `total_len` (<= MAX_STREAM_FRAME_BYTES) + the 4-byte length prefix, so
        // one MAXIMAL framed frame is `MAX + size_of::<u32>()`.
        if self.retry_buffer_max_bytes
            < vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize + std::mem::size_of::<u32>()
        {
            return Err(MeshReliabilityTuningError::RetryBufferTooSmall);
        }
        if self.confirm_unreachable_after_retries < 1 {
            return Err(MeshReliabilityTuningError::ConfirmRetriesZero);
        }
        Ok(())
    }
}

impl MeshConfig {
    /// Sane defaults for the operational fields (windows/timeouts); the caller
    /// supplies topology (`local`/`bind`/`peers`).
    #[must_use]
    pub fn new(
        local: NodeId,
        bind: SocketAddr,
        peers: BTreeMap<NodeId, SocketAddr>,
        process_incarnation: u64,
        world_generation: u64,
    ) -> MeshConfig {
        MeshConfig {
            local,
            bind,
            peers,
            role: LinkRole::default(),
            inbox_max_bytes: DEFAULT_INBOX_MAX_BYTES,
            max_handshakes: DEFAULT_MAX_HANDSHAKES,
            clients_max: DEFAULT_CLIENTS_MAX,
            redial_backoff_min: DEFAULT_REDIAL_BACKOFF_MIN,
            redial_backoff_max: DEFAULT_REDIAL_BACKOFF_MAX,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            process_incarnation,
            world_generation,
            reliability: MeshReliabilityTuning::default(),
        }
    }

    /// A half-configured mesh never comes up. The first field that is out of its range is said by its name.
    fn validate(&self) -> Result<(), ProdIoError> {
        self.reliability
            .validate()
            .map_err(|e| ProdIoError::Tuning(e.to_string()))?;
        let wrong = if self.idle_timeout.is_zero() {
            "idle_timeout must be > 0"
        } else if self.redial_backoff_min.is_zero() {
            "redial_backoff_min must be > 0"
        } else if self.redial_backoff_max < self.redial_backoff_min {
            "redial_backoff_max must be >= redial_backoff_min"
        } else if self.inbox_max_bytes < vd_wire::framing::MAX_STREAM_FRAME_BYTES {
            "inbox_max_bytes must hold one longest message"
        } else {
            return Ok(());
        };
        Err(ProdIoError::Tuning(wrong.to_owned()))
    }
}

/// How a connection tells life from silence. The program that dials gives a sign of life [`SIGNS_OF_LIFE_PER_IDLE`]
/// times in each `idle`, and a connection over which nothing came for `idle` ends. Of the two ends' times the shorter
/// one counts.
///
/// ★ AND WHAT QUIC HOLDS OF THE DATAGRAMS (F8-17c, ruling PH86; the step 1 plan's §3.129): it has two queues of its own, one
/// for what it did not send yet, and one for what this node did not read yet. Where one is full, the oldest go and nobody
/// says so. So each holds what a lane holds, `window`. (The library's numbers are 1 MiB and 1.25 MB, and one tick of a star
/// system with a full gateway is 2.1 MB: G-LINE 4.)
fn connection_config(idle: Duration, window: usize) -> Result<quinn::TransportConfig, ProdIoError> {
    let timeout = quinn::IdleTimeout::try_from(idle)
        .map_err(|e| ProdIoError::Tuning(format!("idle_timeout: {e}")))?;
    let mut config = quinn::TransportConfig::default();
    config.keep_alive_interval(Some(idle / SIGNS_OF_LIFE_PER_IDLE));
    config.max_idle_timeout(Some(timeout));
    config.max_concurrent_uni_streams(quinn::VarInt::from_u32(STREAMS_PER_CONNECTION));
    config.datagram_send_buffer_size(window);
    config.datagram_receive_buffer_size(Some(window));
    Ok(config)
}

/// ★ THE SOCKET OF THIS NODE, with `room` bytes in the kernel for what comes while this node's task is late (F8-17c, ruling PH86;
/// the step 1 plan's §3.129). What finds no room there is lost, no counter of this node sees it, and nobody sends a datagram
/// again. So it holds what a lane holds: one tick of the one that says the most.
///
/// The system can allow less. Linux gives 208 KiB until its node's `net.core.rmem_max` says more. This node runs with what it
/// gets, and says so once.
///
/// **Example.** System 7 says 2.1 MB in one tick to a gateway full of pilots, and the gateway's computer is busy for some
/// milliseconds. With the 768 KiB that this kind of computer gives by itself, up to a tenth of the pilots' places was lost
/// in such a tick (RUN: the kernel counted each packet).
fn socket(bind: SocketAddr, room: usize) -> Result<std::net::UdpSocket, ProdIoError> {
    let socket = std::net::UdpSocket::bind(bind)?;
    let options = quinn::udp::UdpSocketState::new((&socket).into())?;
    let _ = options.set_recv_buffer_size((&socket).into(), room); // a system that refuses says so by what it gives
    let given = options.recv_buffer_size((&socket).into())?;
    if given < room {
        tracing::warn!(
            room,
            given,
            "the system gives this node's socket less room than one tick needs; a busy moment loses datagrams \
             (Linux: raise net.core.rmem_max)"
        );
    }
    Ok(socket)
}

/// Transport honesty counters — every dropped frame is COUNTED, never silent. Surfaced via [`MeshControl::stats`].
#[derive(Debug, Default)]
pub struct MeshStats {
    /// Unreliable datagrams dropped because the encoded payload exceeded the path
    /// datagram MTU — should be ZERO once snapshots are content-partitioned upstream;
    /// a nonzero value is a partitioner-budget misconfiguration ALERT.
    pub datagrams_dropped_too_large: AtomicU64,
    /// Datagrams that QUIC refused to queue, and those for which an older one went out of its full queue.
    pub datagrams_dropped_send: AtomicU64,
    /// ★ SENDER (F8-17c): parts of a picture that stayed here, because their line carries less than a tick says
    /// ([`pictures::Pictures`]). The next tick says newer ones, so nothing is lost.
    pub pictures_left_out: AtomicU64,
    /// Unreliable datagrams with no link to carry them, and those that came before their client had a name.
    pub datagrams_dropped_no_link: AtomicU64,
    /// Datagrams that came and went before the game read them, because newer ones took their room ([`Inbox`]).
    pub inbound_dropped_unreliable: AtomicU64,
    /// RECEIVER: a reliable frame of a process that has a successor.
    pub stale_incarnation_drop: AtomicU64,
    /// RECEIVER: a reliable frame that an earlier link carried, dropped BEFORE it can touch the high-water.
    pub stale_epoch_drop: AtomicU64,
    /// RECEIVER: a reliable frame that this node already took — an expected replay, so the game never sees a copy.
    pub dedup_drop: AtomicU64,
    /// RECEIVER: a reliable frame leaving a contiguity GAP (`seq > hw+1`) — a MUST-BE-0 alert.
    pub gap_drop: AtomicU64,
    /// SENDER: a reliable frame that no stream can carry, because it is longer than the longest one. It is refused, and
    /// the game hears it (`SendShed`).
    pub reliable_shed: AtomicU64,
    /// SENDER: reliable frames that their peers said they have. A value stuck at 0 while reliable traffic flows is an
    /// ALERT: no acknowledgement comes back.
    pub reliable_acked: AtomicU64,
    /// A client that this node refused: its name is a computer's, a newer connection of the same client is here, or
    /// [`MeshConfig::clients_max`] clients are here. Also warned at the site.
    pub client_links_refused: AtomicU64,
    /// A client's link that ended because a newer connection of the same client came. A steady climb means churn, not a
    /// defect.
    pub client_links_replaced: AtomicU64,
    /// The dials that started.
    pub dials: AtomicU64,
    /// The links that this node dialed and that ended.
    pub links_lost: AtomicU64,
    /// SENDER (the group commit): retained rows MIRRORED to the durable outbox. With [`MeshStats::outbox_batches`] it
    /// says how well the batching works — rows ÷ batches is the average number of frames that shared one disk sync.
    pub outbox_rows_retained: AtomicU64,
    /// SENDER: durability BARRIERS submitted — one for each stage with a retained frame, never one per frame. This is
    /// the count of disk syncs that the lanes asked for.
    pub outbox_batches: AtomicU64,
    /// The peer book: the answers of the orchestrator that went into it ([`Transport::book_peer`]). An answer that
    /// comes while the link stands is not one of them.
    pub peers_booked: AtomicU64,
}

/// A snapshot of the mesh counters (loads the atomics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshStatsSnapshot {
    pub datagrams_dropped_too_large: u64,
    pub datagrams_dropped_send: u64,
    pub pictures_left_out: u64,
    pub datagrams_dropped_no_link: u64,
    pub inbound_dropped_unreliable: u64,
    pub stale_incarnation_drop: u64,
    pub stale_epoch_drop: u64,
    pub dedup_drop: u64,
    pub gap_drop: u64,
    pub reliable_shed: u64,
    pub reliable_acked: u64,
    pub client_links_refused: u64,
    pub client_links_replaced: u64,
    pub dials: u64,
    pub links_lost: u64,
    pub outbox_rows_retained: u64,
    pub outbox_batches: u64,
    pub peers_booked: u64,
    /// ★ F8-15b (ruling PH83; the step 1 plan's §3.119 item 3 (c)): how many computers this node has an address of, and
    /// of how many it remembers what they said. Both follow the computers that run, so a steady climb is a leak.
    pub computers_known: u64,
    pub computers_heard: u64,
}

/// ★ THIS NODE'S OWN NOTICE TO ITSELF — neither waits nor drops (2026-08-29; [`Inbox`]).
fn push_notice(net: &MeshNet, event: Inbound) {
    net.inbox.notice(event);
}

/// WHAT EVERY TASK OF THE MESH SHARES.
struct MeshNet {
    local: NodeId,
    role: LinkRole,
    world_generation: u64,
    incarnation: u64,
    handle: tokio::runtime::Handle,
    endpoint: quinn::Endpoint,
    dialer: Dialer,
    /// How a connection that this node dials tells life from silence.
    dialed: Arc<quinn::TransportConfig>,
    /// The steps of the dials and of the notices.
    series: Series,
    reliability: MeshReliabilityTuning,
    clients_max: usize,
    /// Where each computer listens. Each dial reads it again, so a computer that moved is dialed at its new address.
    topology: Mutex<BTreeMap<NodeId, SocketAddr>>,
    /// Counts the computers that moved to another address, so a dial that runs hears of it.
    moves: watch::Sender<u64>,
    /// The connections that this node dialed and that stand.
    connections: Mutex<BTreeMap<NodeId, Standing>>,
    /// The clients that are here now.
    clients: Mutex<BTreeMap<NodeId, ClientLink>>,
    /// What this node took from each computer. It is as old as this process, never as one connection: a frame that
    /// comes again over a later link must find it. It goes with the word that the computer ended
    /// ([`MeshNet::forget`]). What a client sent is remembered by its own connection.
    books: Mutex<BTreeMap<NodeId, HeardFrom>>,
    /// The computers with which a link ended since the game asked last ([`Transport::take_lost_links`]).
    lost: Mutex<BTreeSet<NodeId>>,
    /// The rounds to the disk that may run at one time. The store's queue has a fixed depth and refuses loudly where it
    /// is full, so no count of peers may fill it.
    disk_rounds: Semaphore,
    inbox: Inbox,
    stats: MeshStats,
}

impl MeshNet {
    /// `peer` listens at `addr` now. A changed address ends the link to the old one and a running dial toward it, so
    /// the lanes go on at the new one. The same address again changes nothing: a word that is said twice must not cut a
    /// good link. A first address ends no link to the peer, because nobody could dial before it. But the name is the
    /// computer's alone from now on, so a client that took it goes.
    fn book(&self, peer: NodeId, addr: SocketAddr) {
        let before = lock(&self.topology).insert(peer, addr);
        if before.is_some_and(|old| old != addr) {
            self.moves.send_modify(|moves| *moves += 1);
            self.end_link(peer, CLOSED_ADDRESS_CHANGED);
        }
        self.refuse_a_client_named(peer);
    }

    /// Where `peer` listens, as far as this node knows.
    fn address_of(&self, peer: NodeId) -> Option<SocketAddr> {
        lock(&self.topology).get(&peer).copied()
    }

    /// Whether `node` is the name of a computer, as far as this node knows: its own name, one whose address it has,
    /// or one that spoke to it.
    fn is_a_computer(&self, node: NodeId) -> bool {
        let known = || lock(&self.books).contains_key(&node);
        node == self.local || self.address_of(node).is_some() || known()
    }

    /// ★ THE COMPUTER `node` ENDED FOR GOOD (F8-15b; the step 1 plan's §3.119 item 3 (c)): its address goes, the link
    /// that this node dialed to it ends, and the memory of what it said goes too. A connection over which it spoke is
    /// not cut: whoever hears it there has its own hold of the memory, so its last words still come once each. A dial
    /// that runs now ends with its queue, and one that has just come up finds no address and closes.
    fn forget(&self, node: NodeId) {
        let _ = lock(&self.topology).remove(&node);
        self.end_link(node, CLOSED_PEER_ENDED);
        let _ = lock(&self.books).remove(&node);
        let _ = lock(&self.lost).remove(&node);
    }

    /// A link with the computer `node` ended, and the game asks for it with [`Transport::take_lost_links`].
    fn lose(&self, node: NodeId) {
        let _ = lock(&self.lost).insert(node);
    }

    /// How this node stands to `node`. Each table is asked by itself, so no two of the locks are ever held together.
    fn link_with(&self, node: NodeId) -> PeerLink {
        let dialed = lock(&self.connections).contains_key(&node);
        let of_a_client = lock(&self.clients).contains_key(&node);
        let heard = lock(&self.books).get(&node).map(HeardFrom::is_here);
        if dialed | of_a_client | (heard == Some(true)) {
            PeerLink::Up
        } else if heard.is_some() | self.address_of(node).is_some() {
            PeerLink::Down
        } else {
            PeerLink::Unknown
        }
    }

    /// End the link that this node dialed to `peer`, because a new word says that it leads to the wrong place: the peer
    /// moved, restarted or ended. The lanes go on over the next one, and its dial waits for nothing.
    ///
    /// ★ THE NETWORK'S OWN THREADS DO IT (F8-17c). The game asks for it where a computer ended or moved, and to close a
    /// connection takes the lock that QUIC's task holds while it sends.
    fn end_link(&self, peer: NodeId, why: (u32, &'static [u8])) {
        if let Some(standing) = lock(&self.connections).remove(&peer) {
            let ends = async move { standing.leads_nowhere(why) };
            drop(self.handle.spawn(ends));
        }
    }
}

/// The receiver dedup state for ONE `(peer, class)` — pure, `Copy`, the unit-testable core of the
/// contiguity verdict. `primed=false` distinguishes "hw=0, nothing delivered yet" from "delivered seq0
/// (hw=0)". A computer's state is as old as this process ([`MeshNet::books`]), so a straggler of an old link can never
/// corrupt a fresh link's watermark.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct RecvState {
    /// Sender process-incarnation. A HIGHER value ⇒ the sender restarted ⇒ RESET (the sender-restart
    /// seq-reset cure); a LOWER value ⇒ a straggler from a since-restarted sender ⇒ drop.
    incarnation: u64,
    /// Per-(peer,class) redial counter. A LOWER value ⇒ an old-stream straggler ⇒ `StaleEpoch` BEFORE any
    /// hw compare (the reverted-R-1 CRITICAL cure); a HIGHER value ⇒ adopt-forward WITHOUT resetting hw.
    epoch: u32,
    /// Highest CONTIGUOUS seq DELIVERED to the inbox; next expected = `hw + 1`.
    hw: u64,
    /// False until the first frame of this incarnation is delivered (so a first-frame seq>0 after a reset
    /// surfaces as a Gap, never a silent Dedup of a lower never-delivered seq).
    primed: bool,
}

/// THE BOOK OF ONE PEER: everything that this node remembers of what the peer sent. One lock holds it, because the
/// streams of two links of one peer overlap for a moment, and a verdict must read and write its state in one step.
///
/// The incarnation lives HERE, beside the classes rather than inside each of them, because a peer restarts
/// ONCE — not once per class, and the game must be told exactly once.
#[derive(Default)]
struct PeerRecv {
    /// The highest sender incarnation seen from this peer on ANY class. `None` until the first frame ever,
    /// so a first contact is never mistaken for a restart.
    incarnation: Option<u64>,
    /// The per-class dedup states (the pre-existing inner map, unchanged in meaning).
    classes: BTreeMap<MsgClass, RecvState>,
}

/// The contiguity verdict for one reliable frame. Distinct arms (not a bool) so each is equality-asserted
/// in unit tests (HR5(d)) and counted on its own never-silent [`MeshStats`] counter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Verdict {
    /// Deliver: contiguous advance (`seq == hw+1`) or a fresh-entry prime.
    Accept,
    /// Deliver: the FIRST frame of a higher incarnation (the sender restarted). Distinct from `Accept`
    /// only for the counter/coverage; delivered identically.
    Reset,
    /// Drop: a straggler from a since-restarted sender (`inc < recorded`). hw untouched.
    StaleIncarnation,
    /// Drop: a straggler on an OLD stream (`epoch < recorded`), dropped BEFORE the hw compare — the
    /// cross-stream-race cure. hw untouched.
    StaleEpoch,
    /// Drop: an expected replay (`seq <= hw`) — the sim never sees a dup. hw untouched.
    Dedup,
    /// Drop: a contiguity GAP (`seq > hw+1`) — a MUST-BE-0 alert (the wire epoch keeps it genuinely 0 in a
    /// healthy run; a reset-window reorder or a mid-window inbox-drop can surface it transiently). hw untouched.
    Gap,
}

/// THE receiver verdict ladder — pure, tokio-free, fully unit-testable. Mutates `st` in place and returns
/// the [`Verdict`]. The order (incarnation ▸ epoch ▸ seq) is load-bearing: incarnation dominates epoch
/// dominates seq. STALE-EPOCH is decided BEFORE any hw compare — the reverted-R-1 CRITICAL cure (a6f8e7d /
/// 731b377). For `Accept`/`Reset` it advances `hw` (to `seq`) + sets `primed`. The CALLER took the frame's place
/// in the game's queue before it asks, so a frame that is counted here is always delivered.
fn classify_reliable(st: &mut RecvState, incarnation: u64, epoch: u32, seq: u64) -> Verdict {
    // A1: higher incarnation ⇒ the sender restarted. Reset to the NOT-PRIMED shape and FALL THROUGH so the
    // first frame primes via the seq0 gate — NEVER set hw=seq here (that would bury a lower late frame: the
    // reverted CRITICAL's twin). A reset-window redial reorder then surfaces as Gap, never a silent Dedup.
    if incarnation > st.incarnation {
        *st = RecvState {
            incarnation,
            epoch,
            hw: 0,
            primed: false,
        };
        return prime_or_contiguous(st, seq, true);
    }
    // A2: lower incarnation ⇒ a straggler from a since-restarted sender. NEVER touch hw.
    if incarnation < st.incarnation {
        return Verdict::StaleIncarnation;
    }
    // A3: THE CURE — an older epoch is dropped WITHOUT consulting hw (an old-stream straggler can never
    // advance the watermark past a never-delivered low).
    if epoch < st.epoch {
        return Verdict::StaleEpoch;
    }
    // A4: a newer epoch ⇒ adopt-forward. hw is CARRIED (a redial replays base..; base == hw+1 keeps it
    // contiguous), NEVER reset (the bug one candidate design made).
    if epoch > st.epoch {
        st.epoch = epoch;
    }
    prime_or_contiguous(st, seq, false)
}

/// Monomorphic helper (keeps `classify_reliable`'s branching coverable per-arm; HR5(a)). Primes ONLY at
/// seq0 — a restarted sender ALWAYS resets `next_seq` to 0, so a fresh-incarnation first-frame seq>0 is a
/// genuine reset-window loss/reorder (Gap), never a prime. A brand-new ENTRY (not a restart) may legitimately
/// adopt-forward from a sender base>0 (documented: trust the sender's delivery frontier).
fn prime_or_contiguous(st: &mut RecvState, seq: u64, fresh_incarnation: bool) -> Verdict {
    if !st.primed {
        if seq == 0 {
            st.hw = 0;
            st.primed = true;
            return if fresh_incarnation {
                Verdict::Reset
            } else {
                Verdict::Accept
            };
        }
        if !fresh_incarnation {
            // adopt-forward: a brand-new entry whose first observed frame is seq>0.
            st.hw = seq;
            st.primed = true;
            return Verdict::Accept;
        }
        // fresh incarnation + first frame seq>0 ⇒ a reset-window loss/reorder. VISIBLE, never primed.
        return Verdict::Gap;
    }
    if seq == st.hw + 1 {
        // Contiguous advance. `fresh_incarnation` is always false here (a fresh incarnation is never primed
        // at this point — it routes through the prime branch above), so this arm is unconditionally Accept.
        st.hw = seq;
        return Verdict::Accept;
    }
    if seq <= st.hw {
        return Verdict::Dedup;
    }
    Verdict::Gap
}

/// Did this peer RESTART? Pure, monomorphic, unit-testable (HR5(a)) — the peer-level twin of the per-class
/// incarnation arm in [`classify_reliable`].
///
/// Records `incoming` as the peer's high-water incarnation and answers whether it is a RESTART. A first
/// contact (`None`) is recorded and is NOT a restart: nobody held a session for a peer never heard from.
/// An equal incarnation is the same process still talking; a lower one is a straggler from a process this
/// node has already replaced.
fn peer_restarted(seen: &mut Option<u64>, incoming: u64) -> bool {
    match *seen {
        None => {
            *seen = Some(incoming);
            false
        }
        Some(prev) if incoming > prev => {
            *seen = Some(incoming);
            true
        }
        Some(_) => false,
    }
}

/// R-6d4-A: expose the REAL receiver dedup ladder to the outbox both-ends-restart replay proptest via an
/// OPAQUE `RecvCell` wrapper — its `DedupLedger` drives the SAME [`classify_reliable`] the mesh receiver
/// uses, so a dedup/incarnation-reset mutation turns the proptest RED (not a hand-rolled dedup that could
/// silently drift from production). Test-only (`#[cfg(test)]`), no release surface. A child mod may `use`
/// its parent's private `classify_reliable`/`RecvState`/`Verdict` (no re-export, no visibility widening).
#[cfg(test)]
pub(crate) mod recv_test_hooks {
    use super::{RecvState, Verdict, classify_reliable};

    /// One opaque per-`(peer, class)` receiver dedup cell wrapping the REAL [`RecvState`] + ladder.
    pub(crate) struct RecvCell(RecvState);
    impl RecvCell {
        /// A fresh (never-primed) cell — the shape the real ledger inserts on a first frame.
        #[must_use]
        pub(crate) fn fresh() -> Self {
            RecvCell(RecvState {
                incarnation: 0,
                epoch: 0,
                hw: 0,
                primed: false,
            })
        }
        /// Deliver one frame through the REAL verdict ladder; `true` iff a FIRST delivery (`Accept`/`Reset`),
        /// `false` for a drop (`Dedup`/`StaleIncarnation`/`StaleEpoch`/`Gap`).
        pub(crate) fn accept(&mut self, incarnation: u64, epoch: u32, seq: u64) -> bool {
            matches!(
                classify_reliable(&mut self.0, incarnation, epoch, seq),
                Verdict::Accept | Verdict::Reset
            )
        }
    }
}

/// A frame that waits for its acknowledgement.
struct RetainedFrame {
    frame: ReliableFrame,
    /// Whether this frame has a row on the disk. Its row goes when the frame goes ([`ReliableLaneSender::on_ack`]).
    retained: bool,
}

/// Why [`ReliableLaneSender::assign_and_retain`] did not take a frame: FRAMED, it exceeds `MAX_STREAM_FRAME_BYTES`, so
/// no stream can ever carry it. Nothing is kept and no number is burned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Unframable;

/// WHAT ONE LANE OWES ITS PEER: the numbers of its frames, and those frames that have no acknowledgement. Pure:
/// no socket, no task, no clock. The receiver takes a lane's frames in one unbroken series, so a kept frame is never
/// thrown away, and a link that ended is followed by the same frames again from the first one that has no
/// acknowledgement.
struct ReliableLaneSender {
    /// The peer that this lane speaks to, for the key of each row on the disk.
    peer: NodeId,
    /// The number of this process's life, stamped on every frame.
    incarnation: u64,
    /// The links that this lane outlived. A straggler of an earlier link carries an earlier number, so the receiver
    /// drops it BEFORE it can touch the high-water.
    epoch: u32,
    /// The next number to give. It never goes back.
    next_seq: u64,
    /// The next number that the present link has not carried.
    sent: u64,
    /// The first number that has no acknowledgement: `retry` holds exactly `base..next_seq`. It never goes back.
    base: u64,
    retry: BTreeMap<u64, RetainedFrame>,
    /// The part of each frame of `retry` in what waits behind the lane's door, in the same order, and since when the frame
    /// waits for the line. A part that goes gives its room back.
    parts: VecDeque<(Part, Since)>,
    /// How many frames of `retry` have a row on the disk. A lane with none never asks for the store's lock.
    rows: usize,
}

impl ReliableLaneSender {
    fn new(peer: NodeId, incarnation: u64) -> ReliableLaneSender {
        ReliableLaneSender {
            peer,
            incarnation,
            epoch: 0,
            next_seq: 0,
            sent: 0,
            base: 0,
            retry: BTreeMap::new(),
            parts: VecDeque::new(),
            rows: 0,
        }
    }

    /// The ONE `OutboxKey` constructor: a release keys the exact row that its retain wrote.
    fn outbox_key(&self, class: MsgClass, seq: u64) -> OutboxKey {
        OutboxKey {
            peer: self.peer,
            class,
            incarnation: self.incarnation,
            seq,
        }
    }

    /// Whether the peer is still owed a frame of this lane.
    fn owes(&self) -> bool {
        !self.retry.is_empty()
    }

    /// The keys of the rows that this lane still has on the disk.
    fn kept_rows(&self) -> Vec<OutboxKey> {
        let kept = self.retry.iter().filter(|(_, kept)| kept.retained);
        kept.map(|(seq, kept)| self.outbox_key(kept.frame.class, *seq))
            .collect()
    }

    /// Since when the oldest frame of this lane waits. None, where the lane owes nothing.
    fn oldest(&self) -> Option<Since> {
        self.parts.front().map(|(_, since)| *since)
    }

    /// The disk has the row of each frame, so from `now` on the newest ones wait for the line.
    fn waits_for_the_line(&mut self, now: Instant) {
        let newest = self.parts.iter_mut().rev();
        let newest = newest.take_while(|(_, since)| since.is_none());
        newest.for_each(|(_, since)| *since = Some(now));
    }

    /// The next frame that the present link has not carried.
    fn unsent(&self) -> Option<&ReliableFrame> {
        self.retry.get(&self.sent).map(|kept| &kept.frame)
    }

    /// The link that carried this lane ended. The next one carries everything again that has no acknowledgement. The
    /// count wraps after 2^32 links, which is 6 years at one link in each 50 ms.
    fn on_link_lost(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        self.sent = self.base;
    }

    /// Retire the acked prefix on a cumulative acknowledgement. Ignores an ack minted against a
    /// DIFFERENT incarnation (a since-restarted sender) or a since-superseded `epoch` — retiring on either
    /// could drop a frame the current lane still owes. The retire loop is CLAMPED to `next_seq` (never remove a key we
    /// never assigned — defends a torn/duplicated/forged `ack_through`) and MONOTONE (`base` never rolls back).
    /// Returns the number of frames RETIRED (0 for a stale/duplicate/lower ack).
    ///
    /// The peer can say more than this link carried: it took frames over the link before, and that link ended before it
    /// could say so. Those frames do not go again.
    fn on_ack(
        &mut self,
        ack_incarnation: u64,
        ack_epoch: u32,
        ack_through: u64,
        mut sink: Option<&mut dyn OutboxSink>,
    ) -> usize {
        if !self.concerns(ack_incarnation, ack_epoch, ack_through) {
            return 0;
        }
        let base_before = self.base;
        while self.base < self.next_seq && self.base <= ack_through {
            if let Some(rf) = self.retry.remove(&self.base) {
                self.rows -= usize::from(rf.retained);
                // Release ONLY a frame that has a row: a lane of ephemeral frames must NOT stage a tombstone per
                // acknowledged one.
                if rf.retained
                    && let Some(s) = sink.as_deref_mut()
                {
                    s.release(&self.outbox_key(rf.frame.class, self.base));
                }
            }
            self.base += 1;
        }
        debug_assert!(self.base <= self.next_seq);
        self.sent = self.sent.max(self.base);
        (self.base - base_before) as usize
    }

    /// Whether this acknowledgement can retire anything: it is asked before the disk's lock is taken.
    fn concerns(&self, ack_incarnation: u64, ack_epoch: u32, ack_through: u64) -> bool {
        let of_this_link = ack_incarnation == self.incarnation && ack_epoch == self.epoch;
        of_this_link && self.owes() && self.base <= ack_through
    }

    /// Give a frame its number and keep it, IF it frames within the stream cap. The lane's door bounded what it weighs.
    /// `durable` with a `sink`: its row is staged there in the same step, so the rows on the disk are exactly the kept
    /// frames that need one. Pure: a write that fails later never takes the number back.
    fn assign_and_retain(
        &mut self,
        from: NodeId,
        class: MsgClass,
        bytes: &[u8],
        durable: bool,
        sink: Option<&mut dyn OutboxSink>,
    ) -> Result<u64, Unframable> {
        let seq = self.next_seq;
        // Built at the WORST-CASE epoch, so an ACCEPTED frame frames within the cap at EVERY later epoch: the varint of
        // `epoch` grows from 1 byte to 5 as the links come and go. The real epoch stands on each write.
        let mut frame = ReliableFrame {
            from,
            class,
            incarnation: self.incarnation,
            epoch: u32::MAX,
            seq,
            bytes: bytes.to_vec(),
        };
        // ONE encode, for the check and for the row.
        let encoded = vd_wire::framing::encode_frame(&frame).map_err(|_| Unframable)?;
        frame.epoch = self.epoch;
        let retained = durable && sink.is_some();
        if let Some(s) = sink
            && retained
        {
            s.retain(&self.outbox_key(class, seq), &encoded);
        }
        let _ = self.retry.insert(seq, RetainedFrame { frame, retained });
        self.rows += usize::from(retained);
        self.next_seq += 1;
        Ok(seq)
    }
}

/// THE GAME'S SIDE OF THE MESH: it implements [`Transport`] over the queues of the peers. Nothing here waits.
pub struct MeshTransport {
    net: Arc<MeshNet>,
    /// The peers that this node speaks to: each computer from its first frame on, each client while it is here.
    peers: BTreeMap<NodeId, PeerLane>,
    /// The pace toward a gateway whose session ended, for the next dial of it.
    paces: BTreeMap<NodeId, Pace>,
    /// The lanes write the kept frames here. It is held by this side and by the lanes alone, so the store closes with
    /// them.
    outbox: Option<SharedOutbox>,
    next_msg_id: u64,
    /// ★ WHAT THE GAME SAYS BETWEEN TWO LOOKS AT WHAT CAME IS ONE TICK (F8-17c): the looks so far. A tick's pictures go over a link
    /// together or not at all ([`pictures::Pictures`]).
    tick: u64,
}

/// Lifecycle handle of one mesh node.
pub struct MeshControl {
    net: Arc<MeshNet>,
}

impl MeshControl {
    /// The actual bound address (resolves `:0` bindings for tests/config handoff).
    ///
    /// # Errors
    /// Propagates the socket query failure.
    pub fn local_addr(&self) -> Result<SocketAddr, ProdIoError> {
        Ok(self.net.endpoint.local_addr()?)
    }

    /// Hard-kill this node's endpoint: peers' subsequent sends surface as
    /// `NodeUnreachable` on their side.
    pub fn kill(&self) {
        self.net
            .endpoint
            .close(quinn::VarInt::from_u32(1), b"killed by harness");
    }

    /// A transient CONNECTION blip: end every link that this node dialed. The endpoint STAYS BOUND, so each lane that
    /// owes something is dialed again and carries its window again. DISTINCT from [`MeshControl::kill`] (which closes
    /// the endpoint — a permanent death).
    pub fn drop_connections(&self) {
        let dialed = std::mem::take(&mut *lock(&self.net.connections));
        for standing in dialed.values() {
            close(&standing.connection, CLOSED_BLIP);
        }
    }

    /// Say where a computer listens now: the boot's resolver found a new address behind its name, or the launcher
    /// started it. This and [`Transport::book_peer`] are the only ways into the book; nothing that comes in over a
    /// connection writes it.
    pub fn update_peer_addr(&self, peer: NodeId, addr: SocketAddr) {
        self.net.book(peer, addr);
    }

    /// Where this node dials `peer` now. `None` if it has no address of it.
    #[must_use]
    pub fn current_peer_addr(&self, peer: NodeId) -> Option<SocketAddr> {
        self.net.address_of(peer)
    }

    /// [`MeshControl::current_peer_addr`] in the form that goes from one computer to another: the bytes of an IPv6
    /// address (an IPv4 one is mapped) and the port. It is what [`Transport::book_peer`] takes at the other end.
    #[must_use]
    pub fn booked_address(&self, peer: NodeId) -> Option<([u8; 16], u16)> {
        let addr = self.current_peer_addr(peer)?;
        let ip = match addr.ip() {
            std::net::IpAddr::V4(v4) => v4.to_ipv6_mapped(),
            std::net::IpAddr::V6(v6) => v6,
        };
        Some((ip.octets(), addr.port()))
    }

    /// The transport honesty counters (never silent).
    #[must_use]
    pub fn stats(&self) -> MeshStatsSnapshot {
        let stats = &self.net.stats;
        let read = |counter: &AtomicU64| counter.load(Ordering::Relaxed);
        MeshStatsSnapshot {
            datagrams_dropped_too_large: read(&stats.datagrams_dropped_too_large),
            datagrams_dropped_send: read(&stats.datagrams_dropped_send),
            pictures_left_out: read(&stats.pictures_left_out),
            datagrams_dropped_no_link: read(&stats.datagrams_dropped_no_link),
            inbound_dropped_unreliable: read(&stats.inbound_dropped_unreliable),
            stale_incarnation_drop: read(&stats.stale_incarnation_drop),
            stale_epoch_drop: read(&stats.stale_epoch_drop),
            dedup_drop: read(&stats.dedup_drop),
            gap_drop: read(&stats.gap_drop),
            reliable_shed: read(&stats.reliable_shed),
            reliable_acked: read(&stats.reliable_acked),
            client_links_refused: read(&stats.client_links_refused),
            client_links_replaced: read(&stats.client_links_replaced),
            dials: read(&stats.dials),
            links_lost: read(&stats.links_lost),
            outbox_rows_retained: read(&stats.outbox_rows_retained),
            outbox_batches: read(&stats.outbox_batches),
            peers_booked: read(&stats.peers_booked),
            computers_known: lock(&self.net.topology).len() as u64,
            computers_heard: lock(&self.net.books).len() as u64,
        }
    }
}

/// Spawn one mesh node onto an existing tokio runtime. A computer of the cluster opens its door; a client has none.
///
/// # Errors
/// A field of the configuration out of its range, TLS-config or socket-bind failures.
pub fn spawn_mesh(
    handle: &tokio::runtime::Handle,
    trust: &ClusterTrust,
    cfg: &MeshConfig,
    outbox: Option<SharedOutbox>,
) -> Result<(MeshTransport, MeshControl), ProdIoError> {
    // FAIL LOUD before the endpoint binds or any task starts.
    cfg.validate()?;
    let window = cfg.reliability.retry_buffer_max_bytes;
    let dialed = connection_config(cfg.idle_timeout, window)?;
    let at_the_door = connection_config(DEFAULT_IDLE_TIMEOUT, window)?;
    let door = match cfg.role {
        LinkRole::Node => {
            let mut door = trust.door_config(cfg.world_generation, cfg.local)?;
            door.transport_config(Arc::new(at_the_door));
            Some(door)
        }
        LinkRole::Client => None,
    };
    let endpoint = {
        let _guard = handle.enter();
        quinn::Endpoint::new(
            quinn::EndpointConfig::default(),
            door,
            socket(cfg.bind, window)?,
            Arc::new(quinn::TokioRuntime),
        )?
    };
    let net = Arc::new(MeshNet {
        local: cfg.local,
        role: cfg.role,
        world_generation: cfg.world_generation,
        incarnation: cfg.process_incarnation,
        handle: handle.clone(),
        endpoint,
        dialer: trust.dialer(cfg.world_generation, cfg.role)?,
        dialed: Arc::new(dialed),
        series: Series {
            min: cfg.redial_backoff_min,
            max: cfg.redial_backoff_max,
        },
        reliability: cfg.reliability,
        clients_max: cfg.clients_max,
        topology: Mutex::new(cfg.peers.clone()),
        moves: watch::Sender::new(0),
        connections: Mutex::default(),
        clients: Mutex::default(),
        books: Mutex::default(),
        lost: Mutex::default(),
        // Each round holds its place until the disk has its batch, so the store's queue never fills.
        disk_rounds: Semaphore::new(OUTBOX_WRITER_CHANNEL_DEPTH / 2),
        inbox: Inbox::new(cfg.inbox_max_bytes),
        stats: MeshStats::default(),
    });
    if cfg.role == LinkRole::Node {
        drop(handle.spawn(serve::accept(Arc::clone(&net), cfg.max_handshakes)));
    }
    Ok((
        MeshTransport {
            net: Arc::clone(&net),
            peers: BTreeMap::new(),
            paces: BTreeMap::new(),
            outbox,
            next_msg_id: 0,
            tick: 0,
        },
        MeshControl { net },
    ))
}

/// ★ A FAILED DIAL IS SAID, ONCE FOR EACH REASON (slice S3's fleet half; the link's task knows which reason it said
/// last). It used to discard its reason and retry forever, so two nodes that count positions in different units
/// produced an ENDLESS RETRY WITH NO LOG LINE ANYWHERE.
///
/// Two things go in the line that nothing else can supply. The REASON. And THE TAG WE OFFERED, because the failures
/// this catches — two nodes counting positions in different units, or serving worlds of different SIZES, or another
/// node behind the address — are all refused by the transport with `no_application_protocol`, which carries no field
/// and no value. An operator reading that alone has nothing to compare; reading it beside our tag, they compare it with
/// the other node's boot line or admin view and are done.
fn report_dial_failure(net: &MeshNet, dest: NodeId, addr: SocketAddr, reason: &str) {
    tracing::error!(
        peer = dest.0,
        %addr,
        reason,
        offered_tag = %String::from_utf8_lossy(&net.dialer.tag(dest)),
        "DIAL FAILED. If the reason mentions the application protocol, the program at this address does not answer to \
         the tag above. Compare the tag with the other node's boot line or its admin view, and look at WHICH SEGMENT \
         differs: a different `unit-` means the two builds count positions in different steps; a different `world-` \
         means they count the same way but disagree about how big the world is; a different `to-` means that another \
         node listens at this address now. Retrying; this line repeats only if the reason changes."
    );
}

impl Transport for MeshTransport {
    fn send_durable(
        &mut self,
        to: NodeId,
        class: MsgClass,
        bytes: Bytes,
        durability: Durability,
    ) -> Result<MsgId, SendError> {
        // A node never dials itself. There is no queue to fill and nobody to ask about.
        if to == self.net.local {
            return Err(SendError::QueueFull(bytes));
        }
        let peer = match self.peers.entry(to) {
            Entry::Occupied(peer) => peer.into_mut(),
            // A computer whose address this node has is dialed now. Nobody else can be: the node runtime asks the
            // orchestrator, and the frame goes when the answer is booked.
            Entry::Vacant(_) if self.net.address_of(to).is_none() => {
                return Err(SendError::UnknownPeer(bytes));
            }
            Entry::Vacant(peer) => {
                let pace = self.paces.get(&to).copied();
                let pace = pace.unwrap_or_else(|| Pace::new(self.net.series));
                peer.insert(PeerLane::dialing(&self.net, to, pace, self.outbox.clone()))
            }
        };
        let msg_id = MsgId(self.next_msg_id);
        let frame = OutFrame {
            to,
            class,
            bytes,
            msg_id,
            durability,
        };
        match peer.send(&self.net, to, frame, self.tick) {
            Ok(()) => {
                self.next_msg_id += 1;
                Ok(msg_id)
            }
            Err(frame) => Err(SendError::QueueFull(frame.bytes)),
        }
    }

    fn book_peer(&mut self, node: NodeId, ip: [u8; 16], port: u16) {
        // A link that stands is the better proof of where the node listens: an answer that comes late cuts no good
        // link.
        if lock(&self.net.connections).contains_key(&node) {
            return;
        }
        let v6 = std::net::Ipv6Addr::from(ip);
        let addr = match v6.to_ipv4_mapped() {
            Some(v4) => SocketAddr::new(std::net::IpAddr::V4(v4), port),
            None => SocketAddr::new(std::net::IpAddr::V6(v6), port),
        };
        self.net.book(node, addr);
        self.net.stats.peers_booked.fetch_add(1, Ordering::Relaxed);
    }

    fn drain_inbound(&mut self) -> Vec<Inbound> {
        self.tick += 1;
        let net = Arc::clone(&self.net);
        net.inbox.read(|queued| self.hear(queued))
    }

    fn local_id(&self) -> NodeId {
        self.net.local
    }

    fn peer_link(&self, node: NodeId) -> PeerLink {
        // A computer that moved can speak to this node while this node still dials its old door. So this node's own
        // need of a link counts first.
        if self.peers.get(&node).is_some_and(PeerLane::seeks) {
            return PeerLink::Down;
        }
        self.net.link_with(node)
    }

    fn waiting(&self, to: NodeId, class: MsgClass) -> usize {
        self.peers.get(&to).map_or(0, |peer| peer.waiting(class))
    }

    fn take_lost_links(&mut self) -> Vec<NodeId> {
        let lost = std::mem::take(&mut *lock(&self.net.lost));
        lost.into_iter().collect()
    }

    fn forget_peer(&mut self, node: NodeId) {
        if let Some(peer) = self.peers.remove(&node) {
            peer.forget();
        }
        let _ = self.paces.remove(&node);
        self.net.forget(node);
    }
}

impl MeshTransport {
    /// Take one entry of the queue of the words: what the game hears of it.
    fn hear(&mut self, queued: Queued) -> Option<Inbound> {
        match queued {
            Queued::Frame(frame) => Some(frame),
            Queued::ClientUp(client, path) => {
                let answers = PeerLane::answering(&self.net, client, path);
                let _ = self.peers.insert(client, answers);
                None
            }
            Queued::LinkDown(peer, pace) => {
                let _ = self.peers.remove(&peer);
                if let Some(pace) = pace {
                    let _ = self.paces.insert(peer, pace);
                }
                Some(Inbound::PeerReset {
                    node: peer,
                    cause: PeerResetCause::ConnectionLost,
                })
            }
        }
    }
}

/// R-6d3b-2b (RC-2b): a boot-replay liveness probe layered on top of the FROZEN [`Transport`] seam (a NEW
/// io-prod PUBLIC supertrait — the `sim::io::Transport` seam itself is UNTOUCHED). `replay_outbox` uses it to
/// distinguish a transiently-full lane (retry) from a permanently DEAD one, so a dead lane fast-fails
/// ([`ReplayError::LaneDead`]) instead of a ~10s corpse-spin.
///
/// [`ReplayError::LaneDead`]: crate::outbox::ReplayError::LaneDead
pub trait ReplayTransport: Transport {
    /// True iff this node speaks to `peer` and each of its queues still has its task. A peer with NO queue (a roster
    /// miss) also reports `false` — but `replay_outbox`'s pre-send membership check catches that first.
    fn lane_alive(&self, peer: NodeId) -> bool;

    /// ★ HOW MANY RETAINED ROWS THIS TRANSPORT HAS MIRRORED, ever — the boot replay's fence anchor.
    ///
    /// The fence used to count SUBMITS, on the rule "one send, one submit". The group commit (2026-09-06)
    /// ended that rule: a lane drains its whole queue into ONE batch and asks the disk ONCE, so two
    /// replayed rows toward one shard now produce ONE submit and a submit-counting fence waits forever.
    /// ROWS are exact however they were grouped. Counted AFTER the submit that carries them, so a reading of
    /// N means those N rows have been handed to the disk.
    fn durable_rows_retained(&self) -> u64;
}

impl ReplayTransport for MeshTransport {
    fn lane_alive(&self, peer: NodeId) -> bool {
        self.peers.get(&peer).is_some_and(PeerLane::alive)
    }

    fn durable_rows_retained(&self) -> u64 {
        self.net.stats.outbox_rows_retained.load(Ordering::Relaxed)
    }
}

// ---- Peer-address AUTO-RESOLVER (CA-1: the production caller of update_peer_addr) -------------------------

/// The DNS-resolution seam for the peer auto-resolver — INJECTED so production uses the system resolver
/// (getaddrinfo, which picks up k8s pod DNS) while a test injects a deterministic in-memory resolver (no
/// getaddrinfo → no flake). `resolve` returns `None` on a failed/NXDOMAIN/empty lookup — a strict NO-OP for the
/// caller (NEVER a topology eviction: a peer mid-reschedule must not be stranded).
pub trait AddrResolver: Send + Sync {
    /// Resolve `host:port` to ONE socket address, or `None` on any failure.
    fn resolve(&self, hostport: &str) -> Option<SocketAddr>;
}

/// The production [`AddrResolver`]: the BLOCKING system resolver (getaddrinfo via nsswitch/resolv.conf). The
/// auto-resolver calls it OFF the runtime worker (`spawn_blocking`).
pub struct SystemDnsResolver;

impl AddrResolver for SystemDnsResolver {
    fn resolve(&self, hostport: &str) -> Option<SocketAddr> {
        resolve_first(hostport)
    }
}

/// The first resolved address for `host:port`, or `None`. The MONOMORPHIC helper the trait impl shares — the
/// `?` lives here, not in a generic body (HR5(a) branchless-shim).
fn resolve_first(hostport: &str) -> Option<SocketAddr> {
    use std::net::ToSocketAddrs;
    hostport.to_socket_addrs().ok()?.next()
}

/// The change-gate for ONE resolved peer address (the monomorphic core — every arm exercised deterministically
/// by the tests): push ONLY a successful-AND-CHANGED address; a failed (`None`) or unchanged resolve is a strict
/// NO-OP (never an eviction, and no line in the log at each interval).
///
/// ★ F8-15b (the step 1 plan's §3.119 item 3): changed against the book as it stands, never against what the resolver
/// itself said last. The book has a second writer, the orchestrator's answer. Where that one was an old address, the
/// resolver's own memory said "unchanged" for ever, and this node dialed the old address until the name moved again.
fn apply_resolved(control: &MeshControl, id: NodeId, resolved: Option<SocketAddr>) {
    let Some(addr) = resolved else {
        return; // failed / NXDOMAIN: keep the last-known addr, retry next interval
    };
    if control.current_peer_addr(id) == Some(addr) {
        return; // unchanged
    }
    control.update_peer_addr(id, addr);
    // A re-plumb is a notable cloud event (a peer rescheduled to a new address) — log it LOUD so a live
    // reschedule proof (S6) can confirm the auto-resolver actually pushed, not just that recovery happened.
    tracing::info!(peer = id.0, %addr, "peer-resolver: re-plumbed a peer to its new address");
}

/// Spawn the peer-address AUTO-RESOLVER — the missing production caller of [`MeshControl::update_peer_addr`]. A
/// background task (OFF the tick path, on the node's existing runtime) that every `tuning.interval` re-resolves
/// each `(NodeId, "host:port")` via the injected [`AddrResolver`] (in `spawn_blocking` — getaddrinfo blocks) and
/// pushes a CHANGED address, so a rescheduled peer (new pod IP, same DNS name) is re-plumbed for INITIATED
/// reliable traffic. The change is against the CURRENT book, so the first tick is a no-op on an
/// unchanged cluster. Exits within one interval of `shutdown` being set (drains with the tick loop — it holds an
/// `Arc<MeshControl>`, so it MUST exit for the endpoint to close). Returns the task handle.
pub fn spawn_peer_resolver(
    handle: &tokio::runtime::Handle,
    control: Arc<MeshControl>,
    hosts: BTreeMap<NodeId, String>,
    resolver: Arc<dyn AddrResolver>,
    tuning: PeerResolveTuning,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) -> JoinHandle<()> {
    handle.spawn(peer_resolver_loop(
        control, hosts, resolver, tuning, shutdown,
    ))
}

async fn peer_resolver_loop(
    control: Arc<MeshControl>,
    hosts: BTreeMap<NodeId, String>,
    resolver: Arc<dyn AddrResolver>,
    tuning: PeerResolveTuning,
    shutdown: Arc<std::sync::atomic::AtomicBool>,
) {
    tokio::time::sleep(tuning.initial_delay).await;
    let mut ticker = tokio::time::interval(tuning.interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    while !shutdown.load(Ordering::Relaxed) {
        ticker.tick().await;
        if shutdown.load(Ordering::Relaxed) {
            return;
        }
        for (id, host) in &hosts {
            // getaddrinfo BLOCKS — off the runtime worker so a slow/hung resolver never stalls it.
            let host = host.clone();
            let resolver = Arc::clone(&resolver);
            let resolved = tokio::task::spawn_blocking(move || resolver.resolve(&host))
                .await
                .ok()
                .flatten();
            apply_resolved(&control, *id, resolved);
        }
    }
}

/// The label a test opens a store under. One place, so a test never states a generation by hand — the
/// whole point of the mechanism is that those two numbers are derived and un-stateable.
#[cfg(test)]
fn test_stamp() -> vd_core::store_stamp::StoreStamp {
    vd_core::store_stamp::StoreStamp::new(
        vd_core::store_stamp::StoreRole::Directory,
        0,
        vd_core::EpochId(0),
        &[],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::time::Instant;

    use crate::AckEntry;
    use crate::store::DurabilityHandle;
    use vd_sim::io::ShedReason;

    const DEADLINE: Duration = Duration::from_secs(20);

    // ---- Pure ReliableLaneSender FSM tests (no tokio/quinn — the at-least-once correctness core) ----

    const FROM: NodeId = NodeId(1);
    /// R-6d2c: the lane's DEST peer (the first `OutboxKey` field). Distinct from `FROM` (the local sender)
    /// so a test that DOES wire a sink can tell a mis-keyed row from a correct one. For every sink-less FSM
    /// test its value is behaviourally inert (the outbox is only touched when a `Some(sink)` is passed).
    const PEER: NodeId = NodeId(2);
    const CLASS: MsgClass = MsgClass::Saga;

    #[test]
    fn sender_assigns_monotone_seq_and_retains() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"a", false, None),
            Ok(0)
        );
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"bb", false, None),
            Ok(1)
        );
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"ccc", false, None),
            Ok(2)
        );
        assert_eq!(lane.next_seq, 3);
        assert_eq!(
            lane.retry.keys().copied().collect::<Vec<_>>(),
            vec![0, 1, 2]
        );
        assert_eq!(
            lane.retry[&1].frame.bytes, b"bb",
            "the retained frame holds its payload"
        );
        // Frames are stamped with the lane's incarnation + current epoch (0).
        let f0 = &lane.retry[&0].frame;
        assert_eq!((f0.incarnation, f0.epoch, f0.seq), (7, 0, 0));
    }

    #[test]
    fn r6c_a_per_class_ack_incarnation_retires_each_lane_against_its_own() {
        // L4: acks carry a PER-CLASS incarnation, so two lanes at DIFFERENT incarnations (the future
        // connection-reuse-across-a-restart case) each retire against ITS OWN. The single frame-level scalar
        // that preceded R-6c was last-class-wins (ack_egress overwrote it each loop iteration) and would
        // stall whichever lane did not match the emitted scalar.
        let mut saga = ReliableLaneSender::new(PEER, 5);
        let mut ghost = ReliableLaneSender::new(PEER, 9);
        assert_eq!(
            saga.assign_and_retain(FROM, MsgClass::Saga, b"a", false, None),
            Ok(0)
        );
        assert_eq!(
            ghost.assign_and_retain(FROM, MsgClass::GhostReliable, b"b", false, None),
            Ok(0)
        );

        // The ack frame carries each class's own incarnation, and each lane reads its own entry.
        let entries = [
            AckEntry {
                class: MsgClass::Saga,
                incarnation: 5,
                epoch: 0,
                ack_through: 0,
            },
            AckEntry {
                class: MsgClass::GhostReliable,
                incarnation: 9,
                epoch: 0,
                ack_through: 0,
            },
        ];
        assert_eq!(
            saga.on_ack(
                entries[0].incarnation,
                entries[0].epoch,
                entries[0].ack_through,
                None
            ),
            1
        );
        assert_eq!(
            ghost.on_ack(
                entries[1].incarnation,
                entries[1].epoch,
                entries[1].ack_through,
                None
            ),
            1
        );
        assert!(
            saga.retry.is_empty() && ghost.retry.is_empty(),
            "both classes' windows retired against their own incarnation"
        );

        // The MISFIRE the per-class design removes: a WRONG-incarnation ack (what a shared last-class-wins
        // scalar would apply to the non-matching lane) retires NOTHING — a silent send stall.
        let mut stalled = ReliableLaneSender::new(PEER, 9);
        assert_eq!(
            stalled.assign_and_retain(FROM, MsgClass::GhostReliable, b"c", false, None),
            Ok(0)
        );
        assert_eq!(
            stalled.on_ack(5, 0, 0, None),
            0,
            "an ack minted at a wrong incarnation retires nothing"
        );
        assert_eq!(
            stalled.retry.len(),
            1,
            "the lane's window is stranded — the latent stall R-6c removes"
        );
    }

    #[test]
    fn a_lost_link_does_not_roll_back_seq() {
        // A link that ends never burns or re-uses a seq — the next assign is the next monotone value, at the bumped
        // epoch.
        let mut lane = ReliableLaneSender::new(PEER, 0);
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"x", false, None),
            Ok(0)
        );
        lane.on_link_lost();
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"y", false, None),
            Ok(1)
        ); // not reused 0, not skipped 2
        assert_eq!(
            lane.retry[&1].frame.epoch, 1,
            "the assign after the loss carries the bumped epoch"
        );
        assert_eq!(lane.retry.keys().copied().collect::<Vec<_>>(), vec![0, 1]);
    }

    /// Carry each frame that the present link has not carried: their numbers, in the order in which they go.
    fn carry(lane: &mut ReliableLaneSender) -> Vec<u64> {
        let mut seqs = Vec::new();
        while let Some(frame) = lane.unsent() {
            seqs.push(frame.seq);
            lane.sent += 1;
        }
        seqs
    }

    #[test]
    fn the_next_link_carries_the_window_again_in_its_order() {
        let mut lane = ReliableLaneSender::new(PEER, 0);
        for b in [b"a".as_slice(), b"b", b"c"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        assert_eq!(carry(&mut lane), vec![0, 1, 2]);
        assert_eq!(
            carry(&mut lane),
            Vec::<u64>::new(),
            "each frame goes once over one link"
        );
        lane.on_link_lost();
        assert_eq!(lane.epoch, 1, "the next link has the next epoch");
        assert_eq!(
            lane.unsent().map(|frame| frame.bytes.clone()),
            Some(b"a".to_vec()),
            "original seq+payload preserved"
        );
        assert_eq!(carry(&mut lane), vec![0, 1, 2]);
        lane.on_link_lost();
        assert_eq!((lane.epoch, carry(&mut lane)), (2, vec![0, 1, 2]));
    }

    #[test]
    fn a_link_that_ends_in_the_middle_of_the_window_is_followed_by_the_whole_window() {
        // The first link carried one frame of two, the second one carried nothing, and a frame came between them.
        let mut lane = ReliableLaneSender::new(PEER, 0);
        lane.assign_and_retain(FROM, CLASS, b"0", false, None)
            .expect("fits");
        lane.assign_and_retain(FROM, CLASS, b"1", false, None)
            .expect("fits");
        lane.sent += 1;
        lane.on_link_lost();
        lane.assign_and_retain(FROM, CLASS, b"2", false, None)
            .expect("fits");
        lane.on_link_lost();
        assert_eq!((lane.epoch, carry(&mut lane)), (2, vec![0, 1, 2]));
    }

    #[test]
    fn a_frame_that_comes_after_a_lost_link_goes_once_and_last() {
        let mut lane = ReliableLaneSender::new(PEER, 0);
        lane.assign_and_retain(FROM, CLASS, b"0", false, None)
            .expect("fits");
        assert_eq!(carry(&mut lane), vec![0]);
        lane.on_link_lost();
        lane.assign_and_retain(FROM, CLASS, b"1", false, None)
            .expect("fits");
        assert_eq!(
            carry(&mut lane),
            vec![0, 1],
            "each retained seq exactly once, ascending"
        );
    }

    /// The peer took the frames 0 to 2 over the first link, and that link ended before the acknowledgement came. Over
    /// the next one the first frame goes again, and its acknowledgement names all three. The other two do not go again.
    #[test]
    fn an_acknowledgement_can_name_frames_that_only_the_lost_link_carried() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        for b in [b"a".as_slice(), b"b", b"c", b"d"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        lane.sent = 3;
        lane.on_link_lost();
        lane.sent += 1;
        assert_eq!(lane.on_ack(7, 1, 2, None), 3);
        assert_eq!((lane.base, lane.sent), (3, 3));
        assert_eq!(carry(&mut lane), vec![3]);
    }

    #[test]
    fn retry_keys_are_contiguous_below_next_seq() {
        let mut lane = ReliableLaneSender::new(PEER, 0);
        for b in [b"a".as_slice(), b"b", b"c"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        lane.on_link_lost();
        lane.assign_and_retain(FROM, CLASS, b"d", false, None)
            .expect("fits");
        assert_eq!(
            lane.retry.keys().copied().collect::<Vec<_>>(),
            vec![0, 1, 2, 3]
        );
        assert!(
            lane.retry.keys().all(|&k| k < lane.next_seq),
            "all retry keys < next_seq"
        );
    }

    #[test]
    fn an_unframable_reliable_frame_is_rejected_not_retained() {
        // The cap is on the FRAMED size (envelope varints + codec byte), NOT the raw payload — a payload
        // at exactly MAX frames OVER the cap. assign must REJECT it without retaining or burning a seq:
        // an un-framable frame can never be sent, so retaining it would poison the lane (replayed-and-
        // failed every redial). (Regression for the off-by-the-header poison window, audit wf_93fc5909.)
        let mut lane = ReliableLaneSender::new(PEER, 7);
        let at_cap = vec![0u8; vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize];
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, &at_cap, false, None),
            Err(Unframable)
        );
        assert!(
            lane.retry.is_empty(),
            "an un-framable frame is NOT retained"
        );
        assert_eq!(lane.next_seq, 0, "a rejected assign does not burn a seq");
        // The lane is NOT poisoned: a normal frame after a rejection assigns cleanly at seq 0.
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"ok", false, None),
            Ok(0)
        );
    }

    /// A frame never weighs less behind its door than it has bytes on the wire, also where each of its numbers is
    /// at its greatest. So what waits in a lane is never more than the window says.
    #[test]
    fn a_frame_never_weighs_less_than_on_the_wire() {
        for payload in [0usize, 1, 200, 70_000, 900_000] {
            let frame = ReliableFrame {
                from: NodeId(u64::MAX),
                class: MsgClass::Bulk,
                incarnation: u64::MAX,
                epoch: u32::MAX,
                seq: u64::MAX,
                bytes: vec![7; payload],
            };
            let frame = vd_wire::framing::encode_frame(&frame).expect("it goes over a stream");
            let extra = frame.len() - payload;
            assert!(
                (1..=weight(0)).contains(&extra),
                "a payload of {payload} bytes: its frame adds {extra}"
            );
        }
        assert_eq!(weight(1_000), 1_064);
        assert_eq!(weight(usize::MAX), usize::MAX);
    }

    #[test]
    fn an_accepted_frame_stays_framable_at_every_replay_epoch() {
        // assign checks at epoch=u32::MAX, so a frame it ACCEPTS frames within the cap at EVERY replay
        // re-stamp (replay only raises the epoch). GUARD: find the LARGEST near-cap payload assign accepts,
        // then re-stamp the retained frame to u32::MAX and confirm it STILL frames. Removing the
        // worst-case-epoch headroom (checking at the live epoch instead) would accept a larger payload that
        // overflows once replay re-stamps it — the relocated poison (audit wf_93fc5909). incarnation =
        // u64::MAX for the worst-case envelope too.
        let max = vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize;
        let accepted = (0..48)
            .map(|d| max - d)
            .find(|&n| {
                ReliableLaneSender::new(PEER, u64::MAX)
                    .assign_and_retain(FROM, CLASS, &vec![0u8; n], false, None)
                    .is_ok()
            })
            .expect("some near-cap payload is accepted");
        let mut lane = ReliableLaneSender::new(PEER, u64::MAX);
        let seq = lane
            .assign_and_retain(FROM, CLASS, &vec![0u8; accepted], false, None)
            .expect("accepted");
        let mut replayed = lane.retry[&seq].frame.clone();
        replayed.epoch = u32::MAX;
        assert!(
            vd_wire::framing::encode_frame(&replayed).is_ok(),
            "an accepted near-cap frame must still frame at the max replay epoch"
        );
    }

    #[test]
    fn a_fresh_lane_starts_at_epoch_0_whatever_its_sibling_lived_through() {
        let mut a = ReliableLaneSender::new(PEER, 5);
        a.assign_and_retain(FROM, MsgClass::Control, b"x", false, None)
            .expect("fits");
        a.on_link_lost(); // A -> epoch 1
        let mut b = ReliableLaneSender::new(PEER, 5);
        b.assign_and_retain(FROM, MsgClass::Saga, b"y", false, None)
            .expect("fits");
        assert_eq!(
            b.retry[&0].frame.epoch, 0,
            "a fresh lane starts at epoch 0, never a sibling's"
        );
    }

    #[test]
    fn reliability_tuning_validate_rejects_each_zeroed_field() {
        assert_eq!(MeshReliabilityTuning::default().validate(), Ok(()));
        let too_small = MeshReliabilityTuning {
            retry_buffer_max_bytes: 0,
            ..MeshReliabilityTuning::default()
        };
        assert_eq!(
            too_small.validate().expect_err("rejected"),
            MeshReliabilityTuningError::RetryBufferTooSmall
        );
        let confirm_zero = MeshReliabilityTuning {
            confirm_unreachable_after_retries: 0,
            ..MeshReliabilityTuning::default()
        };
        assert_eq!(
            confirm_zero.validate().expect_err("rejected"),
            MeshReliabilityTuningError::ConfirmRetriesZero
        );
    }

    /// Each field of the configuration that is out of its range is said by its name, and a good one is not.
    #[test]
    fn the_configuration_names_the_field_that_is_out_of_its_range() {
        let addr: SocketAddr = "127.0.0.1:0".parse().expect("addr");
        let good = MeshConfig::new(NodeId(1), addr, BTreeMap::new(), 0, 0);
        let said = |change: fn(&mut MeshConfig)| {
            let mut cfg = good.clone();
            change(&mut cfg);
            cfg.validate().map_err(|why| why.to_string())
        };
        assert_eq!(said(|_| {}), Ok(()));
        let wrong = |why: &str| Err(format!("mesh tuning: {why}"));
        assert_eq!(
            said(|cfg| cfg.idle_timeout = Duration::ZERO),
            wrong("idle_timeout must be > 0")
        );
        assert_eq!(
            said(|cfg| cfg.redial_backoff_min = Duration::ZERO),
            wrong("redial_backoff_min must be > 0")
        );
        assert_eq!(
            said(|cfg| cfg.redial_backoff_max = Duration::from_millis(1)),
            wrong("redial_backoff_max must be >= redial_backoff_min")
        );
        assert_eq!(
            said(|cfg| cfg.inbox_max_bytes = vd_wire::framing::MAX_STREAM_FRAME_BYTES - 1),
            wrong("inbox_max_bytes must hold one longest message")
        );
        let endless = connection_config(Duration::MAX, 1).map(|_| ());
        assert!(endless.is_err(), "QUIC cannot count this many milliseconds");
    }

    #[test]
    fn retry_buffer_cap_must_hold_one_maximal_framed_frame() {
        // R-4b: the byte cap is on the length ON THE WIRE (total_len + the 4-byte length prefix). validate must
        // reject a cap that could not retain ONE maximal framed frame (review aa95e10c off-by-envelope):
        // `MAX` alone is short by the prefix; `MAX + size_of::<u32>()` is the minimum that boots.
        let max = vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize;
        let at_max = MeshReliabilityTuning {
            retry_buffer_max_bytes: max,
            ..MeshReliabilityTuning::default()
        };
        assert_eq!(
            at_max
                .validate()
                .expect_err("MAX alone is short by the 4-byte prefix"),
            MeshReliabilityTuningError::RetryBufferTooSmall
        );
        let one_frame = MeshReliabilityTuning {
            retry_buffer_max_bytes: max + std::mem::size_of::<u32>(),
            ..MeshReliabilityTuning::default()
        };
        assert_eq!(one_frame.validate(), Ok(()));
    }

    // ---- Pure classify_reliable receiver-verdict tests (tokio-free — the R-3' contiguity correctness core) ----

    fn rs(incarnation: u64, epoch: u32, hw: u64, primed: bool) -> RecvState {
        RecvState {
            incarnation,
            epoch,
            hw,
            primed,
        }
    }

    #[test]
    fn classify_primes_at_seq0_then_advances_contiguously() {
        let mut st = rs(5, 0, 0, false);
        assert_eq!(classify_reliable(&mut st, 5, 0, 0), Verdict::Accept);
        assert_eq!((st.hw, st.primed), (0, true));
        assert_eq!(classify_reliable(&mut st, 5, 0, 1), Verdict::Accept);
        assert_eq!(classify_reliable(&mut st, 5, 0, 2), Verdict::Accept);
        assert_eq!(st.hw, 2);
    }

    #[test]
    fn classify_dedups_at_and_below_hw_without_moving_hw() {
        let mut st = rs(5, 0, 3, true);
        assert_eq!(classify_reliable(&mut st, 5, 0, 3), Verdict::Dedup);
        assert_eq!(classify_reliable(&mut st, 5, 0, 0), Verdict::Dedup);
        assert_eq!(st.hw, 3, "a dedup never moves the high-water");
    }

    #[test]
    fn classify_gaps_above_hw_plus_one_without_moving_hw() {
        let mut st = rs(5, 0, 3, true);
        assert_eq!(classify_reliable(&mut st, 5, 0, 5), Verdict::Gap);
        assert_eq!(st.hw, 3, "a gap never moves the high-water");
    }

    #[test]
    fn classify_drops_stale_epoch_before_any_hw_compare() {
        // THE reverted-R-1 CRITICAL cure (a6f8e7d/731b377): an old-stream straggler (lower epoch) is dropped
        // BEFORE the hw compare, so it can never advance the watermark past a never-delivered low.
        let mut st = rs(5, 3, 10, true);
        assert_eq!(classify_reliable(&mut st, 5, 2, 999), Verdict::StaleEpoch);
        assert_eq!(
            (st.epoch, st.hw),
            (3, 10),
            "a stale-epoch straggler leaves epoch AND hw untouched"
        );
    }

    #[test]
    fn classify_adopts_a_higher_epoch_and_carries_hw() {
        let mut st = rs(5, 3, 10, true);
        // A redial replays from base==hw+1 at the new epoch — contiguous, hw CARRIED (never reset).
        assert_eq!(classify_reliable(&mut st, 5, 4, 11), Verdict::Accept);
        assert_eq!((st.epoch, st.hw), (4, 11));
        // A replay of an already-delivered seq at the adopted epoch dedups.
        assert_eq!(classify_reliable(&mut st, 5, 4, 8), Verdict::Dedup);
        assert_eq!(st.hw, 11);
    }

    #[test]
    fn classify_drops_a_lower_incarnation_straggler_leaving_state_untouched() {
        let mut st = rs(5, 2, 7, true);
        let before = st;
        assert_eq!(
            classify_reliable(&mut st, 4, 0, 0),
            Verdict::StaleIncarnation
        );
        assert_eq!(
            st, before,
            "a straggler from a since-restarted sender changes nothing"
        );
    }

    #[test]
    fn classify_higher_incarnation_reset_window_reorder_is_gap_not_dedup() {
        // CRITICAL#1 fix: at a fresh incarnation, a reset-window reorder (seq2 before seq1) surfaces as Gap,
        // NEVER a silent Dedup that buries a lower never-delivered seq (the reverted CRITICAL's twin).
        let mut st = rs(5, 7, 10, true);
        assert_eq!(
            classify_reliable(&mut st, 6, 0, 0),
            Verdict::Reset,
            "a fresh incarnation primes at seq0"
        );
        assert_eq!(
            (st.incarnation, st.epoch, st.hw, st.primed),
            (6, 0, 0, true)
        );
        assert_eq!(
            classify_reliable(&mut st, 6, 0, 2),
            Verdict::Gap,
            "seq2 before seq1 ⇒ Gap, NOT a silent Dedup"
        );
        assert_eq!(st.hw, 0, "the gap did not advance hw");
        assert_eq!(
            classify_reliable(&mut st, 6, 0, 1),
            Verdict::Accept,
            "seq1 fills the gap"
        );
        assert_eq!(st.hw, 1);
    }

    #[test]
    fn classify_fresh_incarnation_first_frame_seq_gt_0_is_gap_and_unprimed() {
        // A restarted sender ALWAYS resets next_seq to 0 — a fresh-incarnation first-frame seq>0 is a genuine
        // reset-window loss, never a prime.
        let mut st = rs(5, 0, 4, true);
        assert_eq!(classify_reliable(&mut st, 9, 0, 3), Verdict::Gap);
        assert_eq!(
            (st.incarnation, st.hw, st.primed),
            (9, 0, false),
            "the reset shape, not primed"
        );
    }

    #[test]
    fn classify_fresh_entry_adopts_forward_from_a_nonzero_first_seq() {
        // A brand-new ENTRY (not a restart: inc == recorded) whose first observed frame is seq5 trusts the
        // sender's delivery frontier (documented adopt-forward).
        let mut st = rs(5, 0, 0, false);
        assert_eq!(classify_reliable(&mut st, 5, 0, 5), Verdict::Accept);
        assert_eq!((st.hw, st.primed), (5, true));
    }

    // ---- Pure ReliableLaneSender::on_ack retire tests (the sender half of the R-3' cumulative ack) ----

    #[test]
    fn on_ack_retires_the_acked_prefix_and_advances_base() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        for b in [b"a".as_slice(), b"b", b"c", b"d"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        assert_eq!(lane.on_ack(7, 0, 1, None), 2, "retires seq 0 and 1"); // epoch 0 == lane epoch
        assert_eq!(lane.base, 2);
        assert_eq!(lane.retry.keys().copied().collect::<Vec<_>>(), vec![2, 3]);
    }

    #[test]
    fn on_ack_ignores_a_stale_epoch_ack() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        lane.assign_and_retain(FROM, CLASS, b"a", false, None)
            .expect("fits");
        lane.on_link_lost(); // epoch -> 1
        lane.assign_and_retain(FROM, CLASS, b"b", false, None)
            .expect("fits");
        assert_eq!(
            lane.on_ack(7, 0, 5, None),
            0,
            "an ack at the OLD epoch 0 retires nothing"
        );
        assert_eq!(lane.base, 0, "a stale-epoch ack retires nothing");
        assert_eq!(lane.retry.len(), 2);
    }

    #[test]
    fn on_ack_ignores_a_prior_incarnation_ack() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        lane.assign_and_retain(FROM, CLASS, b"a", false, None)
            .expect("fits");
        assert_eq!(
            lane.on_ack(6, 0, 0, None),
            0,
            "an ack against a DIFFERENT incarnation retires nothing"
        );
        assert_eq!(lane.base, 0);
    }

    #[test]
    fn on_ack_is_monotone_a_lower_ack_never_rolls_base_back() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        for b in [b"a".as_slice(), b"b", b"c", b"d", b"e", b"f"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        assert_eq!(lane.on_ack(7, 0, 4, None), 5, "retire 0..=4"); // base -> 5
        assert_eq!(lane.base, 5);
        assert_eq!(
            lane.on_ack(7, 0, 1, None),
            0,
            "a reordered LOWER ack retires nothing"
        );
        assert_eq!(lane.base, 5, "base is monotone");
        assert_eq!(lane.retry.keys().copied().collect::<Vec<_>>(), vec![5]);
    }

    #[test]
    fn on_ack_clamps_to_next_seq_so_base_never_overruns() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        lane.assign_and_retain(FROM, CLASS, b"a", false, None)
            .expect("fits");
        lane.assign_and_retain(FROM, CLASS, b"b", false, None)
            .expect("fits");
        assert_eq!(
            lane.on_ack(7, 0, 999, None),
            2,
            "a forged/torn ack_through is clamped to next_seq"
        );
        assert_eq!(lane.base, lane.next_seq, "base clamped to next_seq");
        assert_eq!(lane.base, 2);
        assert!(lane.retry.is_empty(), "everything assigned was acked");
    }

    #[test]
    fn the_next_link_starts_at_the_first_frame_without_an_acknowledgement() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        for b in [b"a".as_slice(), b"b", b"c"] {
            lane.assign_and_retain(FROM, CLASS, b, false, None)
                .expect("fits");
        }
        assert_eq!(carry(&mut lane), vec![0, 1, 2]);
        lane.on_ack(7, 0, 0, None); // retire seq0, base -> 1
        lane.on_link_lost();
        assert_eq!(carry(&mut lane), vec![1, 2], "it starts at base, not 0");
    }

    #[test]
    fn on_ack_never_advances_base_past_next_seq_under_interleaving() {
        // A bounded deterministic sweep of {assign, carry one, on_ack(current epoch, ahead-of-window), lost link,
        // on_ack(stale epoch)}: base <= sent <= next_seq must hold ALWAYS (so the first frame of the next link is
        // Accept-or-Dedup, never a Gap) and retry stays exactly base..next_seq.
        let mut lane = ReliableLaneSender::new(PEER, 1);
        for step in 0u64..200 {
            match step % 5 {
                0 => {
                    lane.assign_and_retain(FROM, CLASS, b"x", false, None)
                        .expect("fits");
                }
                1 => lane.sent += u64::from(lane.unsent().is_some()),
                2 => {
                    lane.on_ack(1, lane.epoch, step / 2, None); // an ack sometimes ahead of next_seq
                }
                3 => lane.on_link_lost(),
                _ => {
                    lane.on_ack(1, lane.epoch.wrapping_sub(1), step, None); // a stale-epoch ack: ignored
                }
            }
            assert!(
                lane.base <= lane.sent && lane.sent <= lane.next_seq,
                "the three counts stay in their order (step {step})"
            );
            assert!(
                lane.retry
                    .keys()
                    .all(|&k| k >= lane.base && k < lane.next_seq),
                "retry stays exactly base..next_seq (step {step})"
            );
        }
    }

    // ---- What a lane owes its peer (pure) ----

    #[test]
    fn a_lane_owes_while_its_window_holds_a_frame() {
        let mut lane = ReliableLaneSender::new(PEER, 1);
        assert!(!lane.owes(), "a fresh lane (empty window) owes nothing");
        lane.assign_and_retain(FROM, CLASS, b"x", false, None)
            .expect("fits");
        assert!(lane.owes());
        lane.sent += 1;
        assert!(
            lane.owes(),
            "a frame that went out is owed until its acknowledgement"
        );
        lane.on_ack(1, 0, 0, None); // retire the only frame
        assert!(!lane.owes(), "a drained window owes nothing");
    }

    /// ★ THE NODE'S SOCKET HAS THE ROOM OF ONE TICK, as far as the system gives it (F8-17c). A socket as the system makes it
    /// has less, on each kind of computer that runs the game.
    #[test]
    fn the_nodes_socket_asks_the_system_for_the_room_of_one_tick() {
        let here = SocketAddr::from(([127, 0, 0, 1], 0));
        let room = |socket: &std::net::UdpSocket| {
            let options = quinn::udp::UdpSocketState::new(socket.into()).expect("its options");
            options.recv_buffer_size(socket.into()).expect("its room")
        };
        let plain = std::net::UdpSocket::bind(here).expect("a socket");
        let ours = socket(here, DEFAULT_RETRY_BUFFER_MAX_BYTES).expect("the node's socket");
        let (plain, ours) = (room(&plain), room(&ours));
        assert!(ours > plain, "{ours} and {plain}");
    }

    fn runtime() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("tokio runtime")
    }

    /// Bind ephemeral ports for `n` nodes and build the shared address book.
    fn cluster(
        handle: &tokio::runtime::Handle,
        trust: &ClusterTrust,
        n: u64,
    ) -> (Vec<MeshTransport>, Vec<MeshControl>) {
        // Two passes: bind everyone on :0 first, then a second mesh per node would
        // re-bind — instead bind once and patch the shared book afterward is not
        // possible with quinn. So: bind sequentially, accumulating the book; lanes
        // are created from the FULL book, which requires knowing addresses up
        // front. Solution: pre-bind plain UDP sockets to reserve ports.
        let mut book = BTreeMap::new();
        let mut reserved = Vec::new();
        for i in 0..n {
            let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("reserve port");
            let addr = socket.local_addr().expect("addr");
            book.insert(NodeId(i + 1), addr);
            reserved.push((NodeId(i + 1), socket));
        }
        let mut transports = Vec::new();
        let mut controls = Vec::new();
        for (id, socket) in reserved {
            let addr = socket.local_addr().expect("addr");
            drop(socket); // release the port for quinn to take
            let (t, c) = spawn_mesh(
                handle,
                trust,
                &MeshConfig::new(id, addr, book.clone(), 0, 0),
                None,
            )
            .expect("mesh node");
            transports.push(t);
            controls.push(c);
        }
        (transports, controls)
    }

    #[test]
    fn a_booked_peer_with_no_lane_is_dialed_on_the_first_send_and_an_unbooked_one_is_refused() {
        // THE PEER BOOK, the mesh half (D-RLM-6 mechanism C): A knows nobody. A send to B is refused as
        // UnknownPeer — the trigger the node runtime asks on. Once A books B's address through the
        // seam, the SAME send dials a lane lazily and B receives the frame.
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let a = NodeId(1);
        let b = NodeId(2);
        let [addr_a, addr_b] = reserve_addrs();
        let node = |id, addr| MeshConfig::new(id, addr, BTreeMap::new(), 0, 0);
        let (mut ta, ctl_a) =
            spawn_mesh(rt.handle(), &trust, &node(a, addr_a), None).expect("spawn A");
        let (mut tb, _ctl_b) =
            spawn_mesh(rt.handle(), &trust, &node(b, addr_b), None).expect("spawn B");
        assert_eq!(
            ta.send(b, MsgClass::Control, vec![0xA].into()),
            Err(SendError::UnknownPeer(vec![0xA].into())),
            "no lane, no address: refused by name"
        );
        // B's own address, in the form in which the orchestrator answers, and one of the other family.
        ctl_a.update_peer_addr(b, addr_b);
        let (ip, port) = ctl_a.booked_address(b).expect("booked");
        assert_eq!(
            (&ip[10..], port),
            ([0xff, 0xff, 127, 0, 0, 1].as_slice(), addr_b.port())
        );
        let far = std::net::Ipv6Addr::new(0xfd00, 0, 0, 0, 0, 0, 0, 7);
        ctl_a.update_peer_addr(b, SocketAddr::from((far, 9)));
        assert_eq!(ctl_a.booked_address(b), Some((far.octets(), 9)));
        assert_eq!(ctl_a.booked_address(NodeId(3)), None);
        ta.book_peer(b, ip, port);
        assert_eq!(ctl_a.current_peer_addr(b), Some(addr_b));
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("booked: the send dials the lane itself");
        let got_b = wait_for(&mut tb, |g| g.iter().any(|m| is_wire(m, a, 0xA)));
        assert_eq!(got_b.len(), 1);
        let stats = ctl_a.stats();
        assert_eq!((stats.peers_booked, stats.dials), (1, 1));
    }

    /// ★ THE SAME ADDRESS AGAIN CUTS NO GOOD LINK (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (g)). The
    /// orchestrator starts again and books the address of a shard that runs on: the same one as before. Required: the
    /// link to that shard stands. Another address ends the link, because the shard is somewhere else now.
    #[test]
    fn the_same_address_again_ends_no_link() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        let (a, b) = (NodeId(1), NodeId(2));
        nodes[0]
            .send(b, MsgClass::Control, vec![0xA].into())
            .expect("A dials B");
        let _ = wait_for(&mut nodes[1], |g| g.iter().any(|m| is_wire(m, a, 0xA)));
        let its_own = controls[0].current_peer_addr(b).expect("B's address");
        let [another, _] = reserve_addrs();
        let links = [its_own, another].map(|addr| {
            controls[0].update_peer_addr(b, addr);
            nodes[0].peer_link(b)
        });
        assert_eq!(links, [PeerLink::Up, PeerLink::Down]);
    }

    /// ★ AN ANSWER CUTS NO GOOD LINK (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4). A's link with B ended and
    /// stands again, and only then the orchestrator's answer to A's question comes, with an address that B had before.
    /// Required: A keeps the address that it dialed, books nothing, and its next message goes over the same link. After
    /// that link ended, the next answer counts. PREDICTED without this rule: FAILS (the answer cuts the link, and A
    /// dials a door where nobody listens).
    #[test]
    fn an_answer_that_comes_while_the_link_stands_books_nothing() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        let (a, b) = (NodeId(1), NodeId(2));
        nodes[0]
            .send(b, MsgClass::Control, vec![0xA].into())
            .expect("A dials B");
        let _ = wait_for(&mut nodes[1], |g| g.iter().any(|m| is_wire(m, a, 0xA)));
        let (ip, port) = controls[0].booked_address(b).expect("B's address");
        let [an_old_door, _] = reserve_addrs();
        let booked = |ctl: &MeshControl| (ctl.booked_address(b), ctl.stats().peers_booked);
        nodes[0].book_peer(b, ip, an_old_door.port());
        let while_it_stands = booked(&controls[0]);
        nodes[0]
            .send(b, MsgClass::Control, vec![0xB].into())
            .expect("over the same link");
        let _ = wait_for(&mut nodes[1], |g| g.iter().any(|m| is_wire(m, a, 0xB)));
        let dials = controls[0].stats().dials;

        controls[0].drop_connections();
        nodes[0].book_peer(b, ip, an_old_door.port());
        assert_eq!(
            (while_it_stands, dials, booked(&controls[0])),
            (
                (Some((ip, port)), 0),
                1,
                (Some((ip, an_old_door.port())), 1)
            ),
            "(the address and the count of the answers taken, while the link stands; the dials; the same after its end)"
        );
    }

    /// Whether `event` is a frame of `from` that starts with `first`.
    fn is_wire(event: &Inbound, from: NodeId, first: u8) -> bool {
        matches!(event, Inbound::Wire { from: f, bytes, .. } if *f == from && bytes[0] == first)
    }

    /// The peer resets among `events`.
    fn resets(events: &[Inbound]) -> Vec<(NodeId, PeerResetCause)> {
        let reset = |event: &Inbound| match event {
            Inbound::PeerReset { node, cause } => Some((*node, *cause)),
            _ => None,
        };
        events.iter().filter_map(reset).collect()
    }

    /// A gateway that knows no address of any client.
    fn gateway(
        rt: &tokio::runtime::Runtime,
        trust: &ClusterTrust,
        addr: SocketAddr,
    ) -> (MeshTransport, MeshControl) {
        let cfg = MeshConfig::new(NodeId(1), addr, BTreeMap::new(), 0, 0);
        spawn_mesh(rt.handle(), trust, &cfg, None).expect("spawn the gateway")
    }

    /// The process `life` of the client `id`, which knows the gateway at `gateway` alone.
    fn client(
        rt: &tokio::runtime::Runtime,
        trust: &ClusterTrust,
        id: u64,
        addr: SocketAddr,
        gateway: SocketAddr,
        life: u64,
    ) -> (MeshTransport, MeshControl) {
        let book = BTreeMap::from([(NodeId(1), gateway)]);
        let mut cfg = MeshConfig::new(NodeId(id), addr, book, life, 0);
        cfg.role = LinkRole::Client;
        spawn_mesh(rt.handle(), trust, &cfg, None).expect("spawn a client")
    }

    fn wait_for(
        t: &mut MeshTransport,
        mut predicate: impl FnMut(&[Inbound]) -> bool,
    ) -> Vec<Inbound> {
        let started = Instant::now();
        let mut got = Vec::new();
        while !predicate(&got) {
            got.extend(t.drain_inbound());
            std::thread::sleep(Duration::from_millis(2));
            assert!(started.elapsed() < DEADLINE, "timed out; got {got:?}");
        }
        got
    }

    #[test]
    fn three_node_mesh_full_exchange_with_verified_sender_identity() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 3);
        // Every node sends one tagged message to every other node.
        let ids: Vec<NodeId> = nodes.iter().map(MeshTransport::local_id).collect();
        for sender in &mut nodes {
            let from = sender.local_id();
            for &to in &ids {
                if to == from {
                    continue;
                }
                let tag = vec![from.0 as u8, to.0 as u8];
                sender
                    .send(to, MsgClass::Control, vd_sim::io::bytes(tag))
                    .expect("accepted");
            }
        }
        for node in &mut nodes {
            let me = node.local_id();
            let got = wait_for(node, |g| g.len() >= 2);
            assert_eq!(got.len(), 2);
            for msg in got {
                let Inbound::Wire { from, bytes, .. } = msg else {
                    panic!("wire expected, got {msg:?}");
                };
                assert_eq!(
                    bytes.to_vec(),
                    vec![from.0 as u8, me.0 as u8],
                    "the in-frame sender identity matches the actual sender"
                );
            }
        }
    }

    /// ★ G-LINE 12 OVER THE SHIPPED DOOR (F8-17c; written before its run): WHAT A CLIENT SAYS STANDS IN THE CLIENTS' ROOMS. The game
    /// of the gateway is late, and a client says two thousand inputs of 500 bytes, a megabyte, and two hundred small words.
    /// The game hears its 64 newest inputs at most, and each other one is counted. It hears 64 of the words, and at its next
    /// looks the other ones, each one and in their order. In the computers' rooms it would hear all of them at once.
    #[test]
    fn what_a_client_says_stands_in_the_clients_rooms() {
        const SAID: u64 = 2_000;
        const PART: usize = 64;
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let [here, there] = reserve_addrs();
        let (mut gateway, control) = gateway(&rt, &trust, here);
        let (mut player, _) = client(&rt, &trust, 100, there, here, 1);
        let hello = player.send(NodeId(1), MsgClass::Control, vec![1].into());
        hello.expect("an empty lane takes it");
        let _ = wait_for(&mut gateway, |came| !came.is_empty());
        for n in 0..SAID {
            let mut input = n.to_le_bytes().to_vec();
            input.resize(500, 0);
            let said = player.send(NodeId(1), MsgClass::Input, input.into());
            said.expect("the window takes a megabyte");
        }
        for n in 0..200_u64 {
            let word = n.to_le_bytes().to_vec();
            let said = player.send(NodeId(1), MsgClass::Control, word.into());
            said.expect("the window takes two hundred words");
        }
        let gone = || control.stats().inbound_dropped_unreliable;
        let started = Instant::now();
        while gone() == 0 {
            assert!(
                started.elapsed() < DEADLINE,
                "a client holds more than its part"
            );
            std::thread::sleep(Duration::from_millis(2));
        }
        // The part of the words fills in the same way: the client's own queue holds the rest of them.
        std::thread::sleep(Duration::from_millis(200));
        let (mut words, mut inputs) = (Vec::new(), Vec::new());
        while words.len() < 200 {
            assert!(started.elapsed() < DEADLINE, "each word comes");
            let (before, looks_first) = (words.len(), words.is_empty());
            for event in gateway.drain_inbound() {
                let Inbound::Wire { class, bytes, .. } = event else {
                    panic!("a frame, and not {event:?}");
                };
                let n = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"));
                match class {
                    MsgClass::Control => words.push(n),
                    _ if looks_first => inputs.push(n),
                    _ => {}
                }
            }
            let came = words.len() - before;
            assert!(came <= PART, "{came} words in one look");
            std::thread::sleep(Duration::from_millis(2));
        }
        assert_eq!(words, (0..200).collect::<Vec<_>>());
        assert!(inputs.len() <= PART, "{} inputs in one look", inputs.len());
        assert!(inputs.is_sorted(), "in their order");
        assert!(inputs[0] > 0, "the older ones went");
    }

    #[test]
    fn a_dead_peer_never_blocks_traffic_to_live_peers() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 3);
        // Kill node 3; node 1 saturates the dead lane THEN talks to node 2.
        controls[2].kill();
        std::thread::sleep(Duration::from_millis(50));
        let dead = NodeId(3);
        let live = NodeId(2);
        for n in 0..16u8 {
            // RELIABLE sends to the dead peer bounce as NodeUnreachable.
            let _ = nodes[0].send(dead, MsgClass::Saga, vec![n].into());
        }
        nodes[0]
            .send(live, MsgClass::Control, vec![42].into())
            .expect("the live lane is unaffected by the dead one");
        let got = wait_for(&mut nodes[1], |g| !g.is_empty());
        let Inbound::Wire { from, bytes, .. } = &got[0] else {
            panic!("wire expected");
        };
        assert_eq!((*from, bytes.to_vec()), (NodeId(1), vec![42]));
        // And the dead lane surfaces unreachable notices for RELIABLE sends.
        let notices = wait_for(&mut nodes[0], |g| {
            g.iter()
                .filter(|m| matches!(m, Inbound::NodeUnreachable { .. }))
                .count()
                >= 1
        });
        let unreachable_to: Vec<NodeId> = notices
            .iter()
            .filter_map(|m| match m {
                Inbound::NodeUnreachable { to, .. } => Some(*to),
                // Nothing else says that a peer cannot be reached (the arms are named, so a new one is read here).
                Inbound::Wire { .. }
                | Inbound::SendShed { .. }
                | Inbound::PeerReset { .. }
                | Inbound::NodeReachable { .. } => None,
            })
            .collect();
        assert!(unreachable_to.iter().all(|to| *to == dead));
    }

    #[test]
    fn unreliable_sends_to_a_dead_peer_are_dropped_silently_no_bounce() {
        // Datagrams are latest-wins: their loss is correct, never a NodeUnreachable.
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        controls[1].kill();
        std::thread::sleep(Duration::from_millis(50));
        for n in 0..8u8 {
            let _ = nodes[0].send(NodeId(2), MsgClass::Snapshot, vec![n].into());
        }
        // Give the writer time to attempt + fail + back off, then confirm NO bounce.
        std::thread::sleep(Duration::from_millis(300));
        let drained = nodes[0].drain_inbound();
        assert!(
            !drained
                .iter()
                .any(|m| matches!(m, Inbound::NodeUnreachable { .. })),
            "unreliable loss must not bounce: {drained:?}"
        );
    }

    #[test]
    fn per_peer_backpressure_returns_the_payload() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        // Queues of 2 toward a peer that never takes anything (killed before traffic).
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        controls[1].kill();
        std::thread::sleep(Duration::from_millis(50));
        // Each frame's payload is a fifth of the lane's window, and its frame adds a little. So the lane takes four of
        // them, and the fifth one is refused with its payload. Nothing is thrown away.
        let payload = |n: u8| vec![n; DEFAULT_RETRY_BUFFER_MAX_BYTES / 5];
        let mut refused = None;
        for n in 0..16u8 {
            match nodes[0].send(NodeId(2), MsgClass::Bulk, payload(n).into()) {
                Ok(_) => std::thread::sleep(Duration::from_millis(20)),
                Err(SendError::QueueFull(bytes)) => {
                    refused = Some((n, bytes));
                    break;
                }
                Err(SendError::UnknownPeer(_)) => panic!("a booked peer is never unknown"),
            }
        }
        let (n, bytes) = refused.expect("the bounded lane refuses");
        assert_eq!(n, 4, "the number of the refused frame");
        assert!(
            bytes.to_vec() == payload(n),
            "the refused payload is returned intact"
        );
        assert_eq!(controls[0].stats().reliable_shed, 0, "nothing was shed");
        // Another class toward the same dead peer has its own lane.
        nodes[0]
            .send(NodeId(2), MsgClass::Control, vec![1].into())
            .expect("a full lane refuses its own class alone");
    }

    #[test]
    fn an_oversize_datagram_is_dropped_but_counted_never_silent() {
        // GW-1: a too-large unreliable payload (past the path MTU) is dropped — but
        // COUNTED on the transport's honesty metric, never silently lost.
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        // A payload far above any datagram MTU (well under the wire::framing stream cap so the
        // length guard doesn't reject it first).
        let huge = vd_sim::io::bytes(vec![7u8; 64 * 1024]);
        nodes[0]
            .send(NodeId(2), MsgClass::Snapshot, huge)
            .expect("enqueued");
        let started = Instant::now();
        loop {
            let dropped = controls[0].stats().datagrams_dropped_too_large;
            if dropped >= 1 {
                break;
            }
            assert!(
                started.elapsed() < DEADLINE,
                "the oversize datagram was never counted"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// A peer with no address is refused with its frame, and never silently: the node keeps the frame and asks the
    /// orchestrator for the address. A client that spoke is the one other case; it is answered over its own connection
    /// (`ca1_reply_on_connection_…` below).
    #[test]
    fn unknown_destinations_are_loud_backpressure() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 2);
        let err = nodes[0]
            .send(NodeId(99), MsgClass::Control, vec![7].into())
            .expect_err("not in the address book");
        // Since the peer book (D-RLM-6 mechanism C, 2026-09-03) a destination with no lane and no
        // address is refused as UNKNOWN — the frame is handed back so the node keeps it and asks
        // the orchestrator where the peer listens — never as a full queue.
        assert_eq!(err, SendError::UnknownPeer(vec![7].into()));
    }

    /// A CLIENT IS ANSWERED OVER ITS OWN CONNECTION. The gateway has no address of it. Once the client spoke, the
    /// answer reaches it (i), its acknowledgement comes back over the same connection (ii), and nobody is called
    /// unreachable.
    #[test]
    fn ca1_reply_on_connection_reaches_a_client_that_is_not_in_the_book() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut tb, _ctl_b) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        assert_eq!(
            ta.send(b, MsgClass::Control, vec![0xA].into()),
            Err(SendError::UnknownPeer(vec![0xA].into())),
            "before its first word there is no way to the client"
        );
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("a client that is here is answered without an address");
        let _ = wait_for(&mut tb, |g| g.iter().any(|m| is_wire(m, a, 0xA)));
        let started = Instant::now();
        while ctl_a.stats().reliable_acked == 0 {
            let heard = ta.drain_inbound();
            assert_eq!(heard, Vec::new(), "nothing happened to the client");
            std::thread::sleep(Duration::from_millis(5));
            assert!(
                started.elapsed() < DEADLINE,
                "the acknowledgement of the answer never came back"
            );
        }
    }

    /// The picture of a player rides datagrams, and they reach a client over the connection that it dialed itself.
    #[test]
    fn ca1_reply_on_connection_delivers_an_unreliable_snapshot_datagram() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut tb, _ctl_b) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        // Sent again and again at the picture's cadence: a datagram has no second try of its own.
        let started = Instant::now();
        loop {
            ta.send(b, MsgClass::Snapshot, vec![0xC5, 0xC5, 0xC5].into())
                .expect("a client that is here has a queue for its datagrams");
            if tb.drain_inbound().iter().any(|m| is_wire(m, a, 0xC5)) {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
            assert!(
                started.elapsed() < DEADLINE,
                "the client never got a picture: {:?}",
                ctl_a.stats()
            );
        }
    }

    #[test]
    fn stream_kind_classifies_the_three_arms() {
        // CA-1 pure classifier: DATA / ACK / unknown-drop (the dispatcher's three routing arms, HR5 per-arm).
        assert_eq!(stream_kind(STREAM_KIND_DATA), Some(StreamKind::Data));
        assert_eq!(stream_kind(STREAM_KIND_ACK), Some(StreamKind::Ack));
        assert_eq!(stream_kind(0x7F), None);
    }

    /// The way to a client ends with its connection. First the gateway's queue toward it refuses, and behind the word
    /// of the end there is no such peer any more. Nothing dials it.
    #[test]
    fn ca1_the_way_back_ends_with_the_clients_connection() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut tb, ctl_b) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("the answer goes");
        let _ = wait_for(&mut tb, |g| g.iter().any(|m| is_wire(m, a, 0xA)));
        ctl_b.kill();
        let started = Instant::now();
        while ta.send(b, MsgClass::Control, vec![0xA].into())
            != Err(SendError::QueueFull(vec![0xA].into()))
        {
            std::thread::sleep(Duration::from_millis(10));
            assert!(started.elapsed() < DEADLINE, "the lane never ended");
        }
        let heard = wait_for(&mut ta, |g| !resets(g).is_empty());
        assert_eq!(heard.len(), 1, "one word of the end: {heard:?}");
        assert_eq!(
            ta.send(b, MsgClass::Control, vec![0xA].into()),
            Err(SendError::UnknownPeer(vec![0xA].into()))
        );
        assert_eq!(ctl_a.stats().dials, 0, "a client is never dialed");
    }

    /// A gateway has places for a count of clients. One more is refused, and it is counted.
    #[test]
    fn ca1_one_client_too_many_is_refused_and_counted() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let a = NodeId(1);
        let [addr_a, addr_b, addr_c] = reserve_addrs();
        let mut cfg = MeshConfig::new(a, addr_a, BTreeMap::new(), 0, 0);
        cfg.clients_max = 1;
        let (mut ta, ctl_a) = spawn_mesh(rt.handle(), &trust, &cfg, None).expect("spawn A");
        let (mut tb, _cb) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        let (mut tc, _cc) = client(&rt, &trust, 3, addr_c, addr_a, 0);
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("B->A");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, NodeId(2), 0xB)));
        tc.send(a, MsgClass::Control, vec![0xC].into())
            .expect("C->A");
        // The refused client hears the end of its connection, and the gateway's game hears nothing of it.
        let heard = wait_for(&mut tc, |g| !resets(g).is_empty());
        assert_eq!(resets(&heard), vec![(a, PeerResetCause::ConnectionLost)]);
        assert_eq!(ctl_a.stats().client_links_refused, 1);
        assert_eq!(ta.drain_inbound(), Vec::new());
    }

    /// Reserve N ephemeral loopback ports (bind + drop, as `cluster()` does) so quinn can bind them.
    /// The asymmetric CA-1 tests build their nodes by hand, and every one of them needs this.
    fn reserve_addrs<const N: usize>() -> [SocketAddr; N] {
        // Hold EVERY socket while the addresses are read, and drop them only afterwards. Binding and
        // dropping one at a time lets the OS hand the SAME port back for the next one, and two nodes on
        // one port is an AddrInUse at spawn.
        let socks: [std::net::UdpSocket; N] = std::array::from_fn(|_| {
            std::net::UdpSocket::bind("127.0.0.1:0").expect("reserve a loopback port")
        });
        let addrs = std::array::from_fn(|i| socks[i].local_addr().expect("the reserved address"));
        drop(socks);
        addrs
    }

    /// ★ THE VANISHED CLIENT, HALF ONE (2026-09-05): a client that dies while the gateway owes it NOTHING is still a
    /// PEER RESET. The old code went quiet there, so the gateway kept a session for a process that no longer existed,
    /// and the next login of that client could not get in. Nothing was owed, so nobody is called unreachable.
    #[test]
    fn a_clients_death_is_a_peer_reset_even_with_nothing_owed() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut tb, ctl_b) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        // The gateway answers once and WAITS for the acknowledgement: its window is empty then.
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("the answer goes");
        let started = Instant::now();
        while ctl_a.stats().reliable_acked == 0 {
            std::thread::sleep(Duration::from_millis(5));
            assert!(started.elapsed() < DEADLINE, "the window never emptied");
        }
        ctl_b.kill();
        let heard = wait_for(&mut ta, |g| !resets(g).is_empty());
        assert_eq!(
            heard,
            vec![Inbound::PeerReset {
                node: b,
                cause: PeerResetCause::ConnectionLost,
            }],
            "the death of a client is one word, and it is all that the game hears"
        );
    }

    /// ★ A CLIENT THAT LEFT LEAVES NOTHING BEHIND. A gateway that served a thousand clients over a day holds nothing of
    /// them: no memory of their frames, no place in its table and no queue. And no end of a session is the loss of a
    /// computer: neither side names the other one, so nobody asks the orchestrator about a player.
    #[test]
    fn a_client_that_left_leaves_nothing_behind() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let (mut ta, _ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut tb, ctl_b) = client(&rt, &trust, 2, addr_b, addr_a, 0);
        tb.send(a, MsgClass::Control, vec![0xB].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        let held = |ta: &MeshTransport| {
            (
                lock(&ta.net.clients).len(),
                ta.peers.len(),
                lock(&ta.net.books).len(),
            )
        };
        assert_eq!(
            held(&ta),
            (1, 1, 0),
            "a client is not in the computers' book"
        );
        assert_eq!(ta.peer_link(b), PeerLink::Up);
        ctl_b.kill();
        let _ = wait_for(&mut ta, |g| !resets(g).is_empty());
        let _ = wait_for(&mut tb, |g| !resets(g).is_empty());
        assert_eq!(held(&ta), (0, 0, 0));
        assert_eq!(
            (ta.take_lost_links(), tb.take_lost_links()),
            (Vec::new(), Vec::new())
        );
        assert_eq!(
            (ta.peer_link(b), tb.peer_link(a)),
            (PeerLink::Unknown, PeerLink::Down),
            "the gateway holds nothing of the client, and the client knows where the gateway listens"
        );
    }

    /// THE OTHER HALF: a COMPUTER that dies KEEPS its book. It is dialed again, and its flows go on against the SAME
    /// watermarks. Its death is an unreachability, never the end of a session.
    #[test]
    fn a_booked_peers_death_keeps_its_receive_ledger() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        let (a, b) = (NodeId(1), NodeId(2));
        nodes[1]
            .send(a, MsgClass::Control, vec![0xB].into())
            .expect("B->A booked send");
        let _ = wait_for(&mut nodes[0], |g| g.iter().any(|m| is_wire(m, b, 0xB)));
        controls[1].kill();
        // ONE frame toward the corpse. It is kept and dialed for, and the game hears that nobody answers.
        nodes[0]
            .send(b, MsgClass::Control, vec![0xC].into())
            .expect("A->B booked send toward a killed peer");
        let heard = wait_for(&mut nodes[0], |g| !g.is_empty());
        let unreachable = Inbound::NodeUnreachable {
            to: b,
            class: MsgClass::Control,
            undelivered: MsgId(0),
        };
        assert_eq!(heard[0], unreachable);
        assert_eq!(resets(&heard), Vec::new());
        assert!(
            lock(&nodes[0].net.books).contains_key(&b),
            "B's dedup watermarks wait for B to come back"
        );
    }

    /// A computer that comes back as a new process at its old address. A's link still leads to the old process, and
    /// nobody told A that it ended. The first word of the new process ends that link at once, so what A owes reaches
    /// the new process long before the silence of the old link is noticed.
    #[test]
    fn a_restarted_computer_is_dialed_again_at_its_first_word() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b] = reserve_addrs();
        let book = BTreeMap::from([(a, addr_a), (b, addr_b)]);
        let node = |id, addr, life| MeshConfig::new(id, addr, book.clone(), life, 0);
        let (mut ta, ctl_a) =
            spawn_mesh(rt.handle(), &trust, &node(a, addr_a, 0), None).expect("spawn A");
        // The first process has a runtime of its own, so it can die without a word.
        let rt_b1 = runtime();
        let (mut tb1, ctl_b1) =
            spawn_mesh(rt_b1.handle(), &trust, &node(b, addr_b, 1), None).expect("spawn B");
        tb1.send(a, MsgClass::Control, vec![0xB1].into())
            .expect("B1->A");
        ta.send(b, MsgClass::Control, vec![0xA1].into())
            .expect("A->B1");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB1)));
        let _ = wait_for(&mut tb1, |g| g.iter().any(|m| is_wire(m, a, 0xA1)));
        drop((tb1, ctl_b1));
        rt_b1.shutdown_timeout(Duration::from_secs(5));
        ta.send(b, MsgClass::Control, vec![0xA2].into())
            .expect("A owes this to the computer, whichever process it is");
        let (mut tb2, _ctl_b2) =
            spawn_mesh(rt.handle(), &trust, &node(b, addr_b, 2), None).expect("spawn B again");
        let started = Instant::now();
        tb2.send(a, MsgClass::Control, vec![0xB2].into())
            .expect("B2->A");
        let _ = wait_for(&mut tb2, |g| g.iter().any(|m| is_wire(m, a, 0xA2)));
        let after = started.elapsed();
        assert!(
            after < DEFAULT_IDLE_TIMEOUT / 4,
            "the frame reached the new process after {after:?}"
        );
        let heard = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB2)));
        assert_eq!(resets(&heard), vec![(b, PeerResetCause::Reincarnated)]);
        assert_eq!(ctl_a.stats().links_lost, 1);
    }

    /// ★ THE VANISHED CLIENT, HALF TWO (2026-09-05): A NEW PROCESS OF A CLIENT TAKES THE WAY BACK, while the old one
    /// still looks alive. The gateway's game hears one end, before the first word of the new process. Its answer
    /// reaches the new process, and the old one hears the end of its own session.
    #[test]
    fn a_restarted_client_takes_the_way_back_and_the_old_session_ends_first() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b1, addr_b2] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        // Two live processes of one client. The second one is the harder case of a restart: the connection of the first
        // one is still open.
        let (mut tb1, _ctl_b1) = client(&rt, &trust, 2, addr_b1, addr_a, 0);
        let (mut tb2, _ctl_b2) = client(&rt, &trust, 2, addr_b2, addr_a, 1);
        tb1.send(a, MsgClass::Control, vec![0xB1].into())
            .expect("B1->A");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB1)));
        ta.send(b, MsgClass::Control, vec![0xA1].into())
            .expect("A->B1");
        let _ = wait_for(&mut tb1, |g| g.iter().any(|m| is_wire(m, a, 0xA1)));

        tb2.send(a, MsgClass::Control, vec![0xB2].into())
            .expect("B2->A");
        let heard = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB2)));
        assert_eq!(heard.len(), 2, "one end and one word: {heard:?}");
        assert_eq!(
            resets(&heard[..1]),
            vec![(b, PeerResetCause::ConnectionLost)]
        );
        assert_eq!(ctl_a.stats().client_links_replaced, 1);

        ta.send(b, MsgClass::Control, vec![0xA2].into())
            .expect("A->B2");
        let _ = wait_for(&mut tb2, |g| g.iter().any(|m| is_wire(m, a, 0xA2)));
        let old = wait_for(&mut tb1, |g| !resets(g).is_empty());
        assert_eq!(resets(&old), vec![(a, PeerResetCause::ConnectionLost)]);
        assert_eq!(old.len(), 1, "the old process got nothing more: {old:?}");
    }

    /// ★ WHAT THE GATEWAY OWED A DEAD PROCESS NEVER REACHES ITS SUCCESSOR (2026-10-21; DEFERRED D-11's restart
    /// starvation). A client dies SILENTLY with answers on their way, and a new process of the same client dials in. It
    /// gets the next answer and none of the old ones, and nobody is called unreachable.
    #[test]
    fn a_dead_clients_window_never_reaches_its_successor() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b1, addr_b2] = reserve_addrs();
        let (mut ta, _ctl_a) = gateway(&rt, &trust, addr_a);
        // The first process on a runtime of its own, so it can die without a word: its runtime dropped.
        let rt_b1 = runtime();
        let (mut tb1, _ctl_b1) = client(&rt_b1, &trust, 2, addr_b1, addr_a, 0);
        tb1.send(a, MsgClass::Control, vec![0xB1].into())
            .expect("B1->A");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB1)));
        ta.send(b, MsgClass::Control, vec![0xA1].into())
            .expect("A->B1");
        let _ = wait_for(&mut tb1, |g| g.iter().any(|m| is_wire(m, a, 0xA1)));
        drop(tb1);
        rt_b1.shutdown_background();
        for tag in [0xC1u8, 0xC2, 0xC3] {
            ta.send(b, MsgClass::Control, vec![tag].into())
                .expect("A->B1 toward the dead process");
        }
        std::thread::sleep(Duration::from_millis(200));
        let (mut tb2, _ctl_b2) = client(&rt, &trust, 2, addr_b2, addr_a, 1);
        tb2.send(a, MsgClass::Control, vec![0xB2].into())
            .expect("B2->A");
        let mut heard = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB2)));
        ta.send(b, MsgClass::Control, vec![0xA2].into())
            .expect("A->B2");
        let mut got = wait_for(&mut tb2, |g| g.iter().any(|m| is_wire(m, a, 0xA2)));
        // A little longer, for a late frame or a late notice to show.
        std::thread::sleep(Duration::from_millis(500));
        got.extend(tb2.drain_inbound());
        heard.extend(ta.drain_inbound());
        assert_eq!(
            got.len(),
            1,
            "the answer and nothing of the old process: {got:?}"
        );
        assert_eq!(heard.len(), 2, "one end and one word: {heard:?}");
        assert_eq!(resets(&heard), vec![(b, PeerResetCause::ConnectionLost)]);
    }

    /// THE NEWEST CONNECTION OF A CLIENT IS ITS SESSION, also where the same process dials a second time: its line was
    /// cut for a moment, and the gateway did not notice yet. The way back moves to the new connection, so the player
    /// does not wait until the old one is found dead.
    #[test]
    fn a_client_that_dials_again_gets_the_way_back() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_b1, addr_b2] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        // One client, one number of its life, two connections.
        let (mut tb1, _ctl_b1) = client(&rt, &trust, 2, addr_b1, addr_a, 0);
        let (mut tb2, _ctl_b2) = client(&rt, &trust, 2, addr_b2, addr_a, 0);
        tb1.send(a, MsgClass::Control, vec![0xB1].into())
            .expect("the first connection");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB1)));
        tb2.send(a, MsgClass::Control, vec![0xB2].into())
            .expect("the second connection");
        let heard = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xB2)));
        assert_eq!(resets(&heard), vec![(b, PeerResetCause::ConnectionLost)]);
        assert_eq!(ctl_a.stats().client_links_replaced, 1);
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("the answer");
        let _ = wait_for(&mut tb2, |g| g.iter().any(|m| is_wire(m, a, 0xA)));
    }

    /// ★ THE NAME OF A COMPUTER IS NEVER A CLIENT'S. A client took the name of a computer that the gateway did not know
    /// yet. The gateway hears of the computer: the orchestrator's answer names its address (`booked`), or the computer
    /// speaks to it. The client goes then, and its session with it. What the gateway says under that name reaches the
    /// computer, and the client does not come in again.
    ///
    /// **Example.** A tester starts the bench client 900. Its number is the one of the universe's computer, and the
    /// gateway spoke with that computer never before. Before this rule the gateway's words for the universe went to the
    /// tester, and nobody could log in.
    fn a_client_with_the_name_of_a_computer_goes(booked: bool) {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (a, b) = (NodeId(1), NodeId(2));
        let [addr_a, addr_player, addr_b] = reserve_addrs();
        let (mut ta, ctl_a) = gateway(&rt, &trust, addr_a);
        let (mut player, _ctl_player) = client(&rt, &trust, 2, addr_player, addr_a, 0);
        player
            .send(a, MsgClass::Control, vec![0xC1].into())
            .expect("the client dials its gateway");
        let _ = wait_for(&mut ta, |g| g.iter().any(|m| is_wire(m, b, 0xC1)));

        let book = BTreeMap::from([(a, addr_a), (b, addr_b)]);
        let cfg = MeshConfig::new(b, addr_b, book, 0, 0);
        let (mut tb, _ctl_b) = spawn_mesh(rt.handle(), &trust, &cfg, None).expect("spawn B");
        let door = (
            std::net::Ipv4Addr::LOCALHOST.to_ipv6_mapped().octets(),
            addr_b.port(),
        );
        if booked {
            ta.book_peer(b, door.0, door.1);
        } else {
            tb.send(a, MsgClass::Control, vec![0xB].into())
                .expect("the computer speaks first");
        }
        let heard = wait_for(&mut ta, |g| !resets(g).is_empty());
        assert_eq!(resets(&heard), [(b, PeerResetCause::ConnectionLost)]);
        ta.book_peer(b, door.0, door.1);
        ta.send(b, MsgClass::Control, vec![0xA].into())
            .expect("a word for the computer");
        let _ = wait_for(&mut tb, |g| g.iter().any(|m| is_wire(m, a, 0xA)));

        let its_end = |g: &[Inbound]| resets(g) == [(a, PeerResetCause::ConnectionLost)];
        let _ = wait_for(&mut player, its_end);
        player
            .send(a, MsgClass::Control, vec![0xC2].into())
            .expect("the client dials again");
        let _ = wait_for(&mut player, its_end);
        assert_eq!(ctl_a.stats().client_links_refused, 2);
        let of_the_client = |m: &Inbound| is_wire(m, b, 0xC2);
        assert!(!ta.drain_inbound().iter().any(of_the_client));
    }

    #[test]
    fn a_client_goes_when_the_computer_of_its_name_is_booked() {
        a_client_with_the_name_of_a_computer_goes(true);
    }

    #[test]
    fn a_client_goes_when_the_computer_of_its_name_speaks() {
        a_client_with_the_name_of_a_computer_goes(false);
    }

    /// The pure peer-level restart decision (HR5(a): every arm equality-asserted off the sockets).
    #[test]
    fn peer_restarted_answers_first_contact_restart_and_straggler() {
        let mut seen = None;
        assert!(
            !peer_restarted(&mut seen, 4),
            "a first contact is not a restart"
        );
        assert_eq!(seen, Some(4));
        assert!(!peer_restarted(&mut seen, 4), "the same process is quiet");
        assert_eq!(seen, Some(4));
        assert!(
            !peer_restarted(&mut seen, 3),
            "a straggler from an older process is not news"
        );
        assert_eq!(seen, Some(4), "and it never lowers the high-water mark");
        assert!(
            peer_restarted(&mut seen, 5),
            "a higher incarnation restarts"
        );
        assert_eq!(seen, Some(5));
        assert!(!peer_restarted(&mut seen, 5), "and it says so only once");
    }

    /// ★ NO NOTICE IS LOST, HOWEVER MANY COME IN ONE TICK. A computer whose own cable is cut hears about each of its
    /// peers in the same tick, and a big cluster has ten thousand of them. The older room held a few hundred notices
    /// and threw the oldest ones away, so the hand-overs toward those peers waited for ever.
    #[test]
    fn each_notice_of_one_tick_is_heard() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 1);
        let lost = |n: u64| Inbound::NodeUnreachable {
            to: NodeId(n),
            class: CLASS,
            undelivered: MsgId(n),
        };
        (0..10_000).for_each(|n| push_notice(&nodes[0].net, lost(n)));
        let heard = nodes[0].drain_inbound();
        assert_eq!(heard.len(), 10_000);
        assert_eq!(heard, (0..10_000).map(lost).collect::<Vec<_>>());
        assert_eq!(nodes[0].drain_inbound(), Vec::new(), "each one once");
    }

    /// ★ A NOTICE IS HEARD BEFORE THE FRAME THAT IT BELONGS TO. The word that a computer restarted goes into its room,
    /// and then the first frame of the new process goes into the queue. The game reads both rooms while the mesh fills
    /// them, so it must never read the frame first: it would take the word of the new process for one of the old one.
    /// PREDICTED for the older order (the notices are read, then the whole queue): many frames come too early.
    #[test]
    fn a_notice_is_heard_before_the_frame_that_it_belongs_to() {
        const PAIRS: u64 = 20_000;
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 1);
        let net = Arc::clone(&nodes[0].net);
        let handle = rt.handle().clone();
        let mesh = std::thread::spawn(move || {
            for n in 0..PAIRS {
                push_notice(&net, Inbound::NodeReachable { node: NodeId(n) });
                let frame = Inbound::Wire {
                    from: NodeId(n),
                    class: CLASS,
                    bytes: vec![].into(),
                };
                let speaker = inbox::Speaker::Computer;
                let room = handle.block_on(net.inbox.room(&speaker, CLASS, 0));
                net.inbox.frame(room.expect("the game reads"), frame);
            }
        });
        let started = Instant::now();
        let (mut notices, mut frames, mut early) = (0u64, 0u64, 0u64);
        while (frames < PAIRS) & (started.elapsed() < DEADLINE) {
            for event in nodes[0].drain_inbound() {
                match event {
                    Inbound::Wire { from, .. } => {
                        frames += 1;
                        early += u64::from(from.0 >= notices);
                    }
                    _ => notices += 1,
                }
            }
        }
        assert_eq!((notices, frames, early), (PAIRS, PAIRS, 0));
        mesh.join().expect("the writer ends");
    }

    #[test]
    fn no_self_lane_exists() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 2);
        let me = nodes[0].local_id();
        let err = nodes[0]
            .send(me, MsgClass::Control, vec![1].into())
            .expect_err("a node never dials itself");
        // A node never dials itself, whatever the topology says about its own address.
        assert_eq!(err, SendError::QueueFull(vec![1].into()));
    }

    /// The scalability volume bound: 4 nodes, every pair exchanging a sustained
    /// burst concurrently. Catches serialization collapse across lanes (the
    /// property), not raw throughput. RELIABLE class so no-loss is a valid assertion.
    #[test]
    fn mesh_volume_all_pairs_burst() {
        const BURST: usize = 200;
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 4);
        let ids: Vec<NodeId> = nodes.iter().map(MeshTransport::local_id).collect();
        let started = Instant::now();
        for round in 0..BURST {
            for sender in &mut nodes {
                let from = sender.local_id();
                for &to in &ids {
                    if to == from {
                        continue;
                    }
                    // Sustained send with per-peer back-pressure tolerated (retry).
                    let mut payload = vd_sim::io::bytes(vec![(round % 251) as u8]);
                    loop {
                        match sender.send(to, MsgClass::Saga, payload) {
                            Ok(_) => break,
                            Err(SendError::QueueFull(returned)) => {
                                payload = returned;
                                std::thread::sleep(Duration::from_micros(200));
                            }
                            Err(SendError::UnknownPeer(_)) => {
                                panic!("a booked peer is never unknown")
                            }
                        }
                    }
                }
            }
        }
        // Every node receives 3 peers * BURST messages (reliable: no loss).
        for node in &mut nodes {
            let got = wait_for(node, |g| {
                g.iter()
                    .filter(|m| matches!(m, Inbound::Wire { .. }))
                    .count()
                    >= 3 * BURST
            });
            assert_eq!(got.len(), 3 * BURST, "no loss, no duplication on QUIC");
        }
        assert!(
            started.elapsed() < DEADLINE,
            "all-pairs burst collapsed: {:?}",
            started.elapsed()
        );
    }

    /// R-4e3 (item 3): a CORRELATED multi-peer outage. 8 nodes all-pairs; kill HALF (4)
    /// SIMULTANEOUSLY; keep driving the 4 survivors. Each survivor's sends to the 4 DEAD peers bounce
    /// `NodeUnreachable` into its OWN inbox (backoff-paced, R-4a) — the scale risk is that bounce storm
    /// evicting a SURVIVING peer's reliable inbound. Assert (exact, completion-gated) survivor 1 receives every frame
    /// from survivors 2/3/4 loss-free. The notices have a room of their own, and a reliable frame waits for its place,
    /// so nothing can evict it. (The post-R-4b audit proved slow≠unreachable are disjoint; this proves a MASS outage
    /// too.)
    #[test]
    fn a_correlated_half_cluster_outage_never_evicts_surviving_peer_traffic() {
        const N: u64 = 8;
        const SURVIVORS: usize = 4; // ids 1..=4 survive; 5..=8 die together
        const BURST: usize = 100; // < 256 ⇒ a u8 round is a unique per-frame id within a lane
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-outage").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, N);
        let ids: Vec<NodeId> = nodes.iter().map(MeshTransport::local_id).collect();

        // Warm up all-pairs so every lane exists before the outage (sentinel payload 255, excluded below).
        for sender in &mut nodes {
            let from = sender.local_id();
            for &to in &ids {
                if to != from {
                    let _ = sender.send(to, MsgClass::Saga, vec![255u8].into());
                }
            }
        }
        // Kill the second half SIMULTANEOUSLY (the correlated outage).
        for c in &controls[SURVIVORS..] {
            c.kill();
        }
        std::thread::sleep(Duration::from_millis(50)); // let the CONNECTION_CLOSE propagate

        // The NO-LOSS traffic: each survivor sends BURST reliable to the OTHER survivors (this is what
        // must arrive loss-free). A FEW sends to each DEAD node then trigger the bounce stressor without
        // flooding a dead lane's retry buffer with QueueFull retry-spin (which would only slow the test,
        // not change what it proves).
        let survivor_ids = ids[..SURVIVORS].to_vec();
        let dead_ids = ids[SURVIVORS..].to_vec();
        for round in 0..BURST {
            for node in nodes[..SURVIVORS].iter_mut() {
                let from = node.local_id();
                for &to in &survivor_ids {
                    if to == from {
                        continue;
                    }
                    let mut payload = vd_sim::io::bytes(vec![round as u8]);
                    loop {
                        match node.send(to, MsgClass::Saga, payload) {
                            Ok(_) => break,
                            Err(SendError::QueueFull(returned)) => {
                                payload = returned;
                                std::thread::sleep(Duration::from_micros(200));
                            }
                            Err(SendError::UnknownPeer(_)) => {
                                panic!("a booked peer is never unknown")
                            }
                        }
                    }
                }
            }
        }
        // A handful to each dead node from every survivor — enough to make each dead lane owe a
        // redelivery and (after `confirm_unreachable_after_retries` backoff-paced failed replays) bounce.
        for node in nodes[..SURVIVORS].iter_mut() {
            for &dead in &dead_ids {
                for _ in 0..4u8 {
                    let _ = node.send(dead, MsgClass::Saga, vec![254u8].into());
                }
            }
        }

        // Survivor 1: wait until it has (a) every BURST round from EACH of survivors 2/3/4 AND (b) the
        // dead-lane bounce stressor is ACTIVELY present (≥ one NodeUnreachable per dead lane — the bounces
        // lag the Wire because they need `confirm_unreachable_after_retries` backoff-paced failed replays,
        // so gating on BOTH is what makes the non-eviction assertion non-vacuous). Both are drained into
        // node 1's ONE inbox concurrently — the exact eviction-competition the test exists to disprove.
        let survivor_senders = [NodeId(2), NodeId(3), NodeId(4)];
        let dead_lanes = N as usize - SURVIVORS; // 4 killed peers → ≥4 bounces expected
        let got = wait_for(&mut nodes[0], |g| {
            let wire_ok = survivor_senders.iter().all(|s| {
                g.iter()
                    .filter(|m| {
                        matches!(m, Inbound::Wire { from, bytes, .. } if from == s && bytes[0] != 255)
                    })
                    .count()
                    >= BURST
            });
            let bounces = g
                .iter()
                .filter(|m| matches!(m, Inbound::NodeUnreachable { .. }))
                .count();
            wire_ok && bounces >= dead_lanes
        });
        for s in survivor_senders {
            let rounds: BTreeSet<u8> = got
                .iter()
                .filter_map(|m| match m {
                    Inbound::Wire { from, bytes, .. } if *from == s && bytes[0] != 255 => {
                        Some(bytes[0])
                    }
                    _ => None,
                })
                .collect();
            assert_eq!(
                rounds.len(),
                BURST,
                "survivor 1 lost/duped frames from surviving peer {s}"
            );
        }
    }

    /// Unreliable datagrams deliver best-effort: on localhost a steady (non-flooding)
    /// snapshot stream arrives, exercising the end-to-end send_datagram/read_datagram
    /// path with newest-wins semantics.
    #[test]
    fn unreliable_datagrams_deliver_best_effort() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 2);
        // Pace the sends so the datagram send-queue never saturates: every one lands.
        for n in 0..20u8 {
            nodes[0]
                .send(NodeId(2), MsgClass::Snapshot, vec![n].into())
                .expect("enqueued");
            std::thread::sleep(Duration::from_millis(5));
        }
        let got = wait_for(&mut nodes[1], |g| {
            g.iter()
                .filter(|m| matches!(m, Inbound::Wire { .. }))
                .count()
                >= 10
        });
        // At least half arrived (best-effort, no flooding) and all are snapshots.
        assert!(got.len() >= 10, "datagrams delivered: {}", got.len());
        for msg in &got {
            assert!(
                matches!(
                    msg,
                    Inbound::Wire {
                        class: MsgClass::Snapshot,
                        ..
                    }
                ),
                "snapshot datagram: {msg:?}"
            );
        }
    }

    /// R-2b: TWO reliable classes to the SAME live peer ride SEPARATE per-(peer,class) uni streams on
    /// one connection — both arrive with no loss/dup. This is the regression guard the process tier
    /// (gateway↔orchestrator carries Saga+Membership; gateway↔shard carries Control+Saga) implicitly
    /// depends on; no prior unit test exercised the multi-stream-per-connection path. The per-class
    /// split REMOVES cross-class ordering, so either RELATIVE arrival order is acceptable (asserted).
    #[test]
    fn two_reliable_classes_to_one_live_peer_both_arrive() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, _controls) = cluster(rt.handle(), &trust, 2);
        nodes[0]
            .send(NodeId(2), MsgClass::Control, vec![0xC0].into())
            .expect("control enqueued");
        nodes[0]
            .send(NodeId(2), MsgClass::Saga, vec![0x5A].into())
            .expect("saga enqueued");
        let got = wait_for(&mut nodes[1], |g| {
            g.iter()
                .filter(|m| matches!(m, Inbound::Wire { .. }))
                .count()
                >= 2
        });
        // Both classes landed exactly once (no loss, no dup), in EITHER relative order.
        let mut by_class: BTreeMap<MsgClass, Vec<u8>> = BTreeMap::new();
        for msg in &got {
            if let Inbound::Wire { class, bytes, .. } = msg {
                by_class.insert(*class, bytes.to_vec());
            }
        }
        assert_eq!(by_class.get(&MsgClass::Control), Some(&vec![0xC0]));
        assert_eq!(by_class.get(&MsgClass::Saga), Some(&vec![0x5A]));
        assert_eq!(got.len(), 2, "exactly two reliable frames, no duplication");
    }

    /// R-2b: a reliable frame whose FRAMED size exceeds the cap is REJECTED before retention (counted on
    /// `reliable_shed`, bounced `SendShed{Unframable}` — R-4d M3: a shed, NOT a peer-unreachability), so it
    /// can never poison the lane. The payload is EXACTLY `MAX_STREAM_FRAME_BYTES` — IN the off-by-the-header
    /// poison window (the framed envelope pushes it over the cap) that the prior raw-payload `> MAX` check
    /// let slip through to wedge the lane (audit `wf_93fc5909`). The follow-up normal frame proves the lane
    /// is NOT poisoned — it still delivers — and exercises the reconnect-resets-an-existing-lane-stream path.
    #[test]
    fn an_oversize_reliable_frame_is_rejected_and_the_lane_survives() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let (mut nodes, controls) = cluster(rt.handle(), &trust, 2);
        // Exactly MAX: raw len is NOT > MAX (the old buggy check passed it), but framed (envelope + codec
        // byte) IS over the cap, so the framed-size check rejects it.
        let at_cap =
            vd_sim::io::bytes(vec![0u8; vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize]);
        nodes[0]
            .send(NodeId(2), MsgClass::Saga, at_cap)
            .expect("enqueued (the bound is on the framed size, not the queue)");
        let started = Instant::now();
        loop {
            if controls[0].stats().reliable_shed >= 1 {
                break;
            }
            assert!(
                started.elapsed() < DEADLINE,
                "the over-cap reliable frame was never shed-counted"
            );
            std::thread::sleep(Duration::from_millis(5));
        }
        // The caller learns it did not deliver (bounced as a SendShed, NOT NodeUnreachable — the peer is
        // alive; R-4d M3), with the Unframable reason (a permanent oversize reject).
        let bounced = wait_for(&mut nodes[0], |g| {
            g.iter().any(|m| matches!(m, Inbound::SendShed { .. }))
        });
        assert!(
            bounced.iter().any(|m| matches!(
                m,
                Inbound::SendShed {
                    class: MsgClass::Saga,
                    reason: ShedReason::Unframable,
                    ..
                }
            )),
            "over-cap reliable bounces SendShed{{Unframable}} for its class"
        );
        // And it is NEVER mis-reported as a peer-unreachability (the false-confirm cure).
        assert!(
            !bounced
                .iter()
                .any(|m| matches!(m, Inbound::NodeUnreachable { .. })),
            "an oversize shed must not surface as NodeUnreachable"
        );
        // THE LANE IS NOT POISONED: a normal Saga frame on the same lane still delivers exactly once.
        nodes[0]
            .send(NodeId(2), MsgClass::Saga, vec![0x77].into())
            .expect("normal frame enqueued");
        let got = wait_for(&mut nodes[1], |g| {
            g.iter().any(|m| matches!(m, Inbound::Wire { .. }))
        });
        assert!(
            got.iter().any(|m| matches!(
                m,
                Inbound::Wire { class: MsgClass::Saga, bytes, .. } if bytes.as_ref() == [0x77]
            )),
            "the lane survived the over-cap rejection: the next reliable frame delivers"
        );
    }

    /// R-2b: a mis-tuned reliability field is rejected LOUD at `spawn_mesh` boot — before the endpoint
    /// binds or any task spawns.
    #[test]
    fn spawn_mesh_rejects_a_zero_reliability_field() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let mut cfg = MeshConfig::new(
            NodeId(1),
            "127.0.0.1:0".parse().expect("addr"),
            BTreeMap::new(),
            0,
            0,
        );
        cfg.reliability.retry_buffer_max_bytes = 0; // below one max frame ⇒ invalid
        // `match` (not `expect_err`): the Ok type `(MeshTransport, MeshControl)` is not `Debug`. The Ok
        // arm panics without formatting, so the validation must fail loud BEFORE any endpoint binds.
        match spawn_mesh(rt.handle(), &trust, &cfg, None) {
            Err(ProdIoError::Tuning(_)) => {}
            Err(other) => panic!("expected a Tuning error, got {other:?}"),
            Ok(_) => panic!("a zero tuning field must be rejected at boot"),
        }
    }

    /// ★ NO COUNT OF PEERS FILLS THE STORE'S QUEUE. The store refuses loudly where its queue is full, so a boot used to
    /// refuse more peers than that queue is deep. Now the rounds to the disk have a bound of their own. Three hundred
    /// lanes give the store one kept message each in the same moment, and each of them gets its row.
    #[test]
    fn more_lanes_than_the_stores_queue_is_deep_all_keep_their_messages() {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(8)
            .enable_all()
            .build()
            .expect("tokio runtime");
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        let peers = OUTBOX_WRITER_CHANNEL_DEPTH as u64 + 44;
        // Nobody listens there: the frames are kept, and that is all that counts here.
        let [addr, nowhere] = reserve_addrs();
        let book: BTreeMap<NodeId, SocketAddr> =
            (0..peers).map(|n| (NodeId(100 + n), nowhere)).collect();
        let path = temp_outbox_path("fan-out");
        let _g = TempOutbox { path: path.clone() };
        let tuning = crate::store::StoreTuning::default();
        let store = crate::outbox::NodeOutbox::open(&path, tuning, test_stamp()).expect("open");
        let store: SharedOutbox = Arc::new(Mutex::new(Box::new(store)));
        let cfg = MeshConfig::new(NodeId(1), addr, book.clone(), 0, 0);
        let (mut node, control) =
            spawn_mesh(rt.handle(), &trust, &cfg, Some(store.clone())).expect("spawn");
        for peer in book.keys() {
            node.send_durable(*peer, MsgClass::Saga, vec![7].into(), Durability::Retained)
                .expect("each peer has its own queue");
        }
        let started = Instant::now();
        while control.stats().outbox_rows_retained < peers {
            std::thread::sleep(Duration::from_millis(5));
            assert!(started.elapsed() < DEADLINE, "{:?}", control.stats());
        }
        lock(&store).commit();
        assert_eq!(lock(&store).scan_all().len() as u64, peers);
        assert!(book.keys().all(|peer| node.lane_alive(*peer)));
    }

    // ---- R-6d2c: durable-outbox write-through / delete-through (the FSM half; sink=None in prod) ----

    /// A recording `OutboxSink` for the FSM tests: `retain`/`release` push to `Vec`s so a test asserts the
    /// EXACT keys (and, for retain, the framed value) the lane staged. `commit`/`scan_all`/`gc_below` are
    /// inert — the R-6d2c FSM tests never call them (the fsync barrier + boot replay are R-6d3). R-6d3a adds
    /// `submit_barrier` returning a MONOTONE non-zero seq (never aliased to genesis `0`) + an always-durable
    /// handle, so a gate-fired assertion is unambiguous without a real store/writer.
    #[derive(Default)]
    struct MockOutboxSink {
        retained: Vec<(OutboxKey, Vec<u8>)>,
        released: Vec<OutboxKey>,
        next_submit: u64,
    }
    impl OutboxSink for MockOutboxSink {
        fn retain(&mut self, key: &OutboxKey, framed: &[u8]) {
            self.retained.push((*key, framed.to_vec()));
        }
        fn release(&mut self, key: &OutboxKey) {
            self.released.push(*key);
        }
        fn commit(&mut self) {}
        fn scan_all(&self) -> Vec<(OutboxKey, Vec<u8>)> {
            Vec::new()
        }
        fn gc_below(&mut self, _incarnation: u64) {}
        fn gc_replayed(&mut self, _replayed_keys: &[OutboxKey]) {}
        fn submit_barrier(&mut self) -> Option<(u64, DurabilityHandle)> {
            // Mirror `NodeOutbox`: a barrier only when something was staged (a retain happened). The FSM
            // tests always retain before submitting, so return a monotone seq + an always-durable handle.
            self.next_submit += 1;
            Some((self.next_submit, DurabilityHandle::already_durable()))
        }
        fn durability(&self) -> DurabilityHandle {
            DurabilityHandle::already_durable()
        }
    }

    /// The EXACT framed value the write-through mirrors for `(from, class, incarnation, seq, bytes)`: the
    /// `encode_frame` output at the worst-case epoch `u32::MAX` (the L2 seam contract — R-6d3 replay strips
    /// the envelope, `decode_frame`s, then re-stamps epoch). Reproduces `assign_and_retain`'s `encoded` byte
    /// for byte, so T1 pins the stored VALUE, not just its key.
    fn expected_encoded(
        from: NodeId,
        class: MsgClass,
        incarnation: u64,
        seq: u64,
        bytes: &[u8],
    ) -> Vec<u8> {
        vd_wire::framing::encode_frame(&ReliableFrame {
            from,
            class,
            incarnation,
            epoch: u32::MAX,
            seq,
            bytes: bytes.to_vec(),
        })
        .expect("frame encodes")
    }

    /// A per-process-unique redb path for the T8 real-`NodeOutbox` glue test; the guard removes it on drop.
    fn temp_outbox_path(tag: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "vd-mesh-outbox-{tag}-{}-{:p}.redb",
            std::process::id(),
            &tag
        ))
    }
    struct TempOutbox {
        path: std::path::PathBuf,
    }
    impl Drop for TempOutbox {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    #[test]
    fn r6d2c_t1_durable_with_sink_retains_exact_key_and_encoded_value() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"x", true, Some(&mut mock)),
            Ok(0)
        );
        // ONE row: keyed peer=DEST (PEER≠FROM), the lane's incarnation, the assigned seq, the per-send class,
        // AND the u32::MAX-epoch framed value (the replay contract). Covers `durable ∧ sink=Some`.
        assert_eq!(
            mock.retained,
            vec![(
                OutboxKey {
                    peer: PEER,
                    class: CLASS,
                    incarnation: 7,
                    seq: 0,
                },
                expected_encoded(FROM, CLASS, 7, 0, b"x"),
            )]
        );
        assert!(mock.released.is_empty());
    }

    #[test]
    fn r6d2c_t2_durable_false_with_sink_records_nothing() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        // durable=false with a LIVE sink: the `&& durable` false-arm ⇒ no retain, `retained` flag stays false.
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"x", false, Some(&mut mock)),
            Ok(0)
        );
        assert!(mock.retained.is_empty());
    }

    #[test]
    fn r6d2c_t3_durable_true_no_sink_is_a_noop_matching_prod() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        // durable=true but sink=None (the prod path until R-6d3): the RAM assign happens; nothing is mirrored.
        assert_eq!(lane.assign_and_retain(FROM, CLASS, b"x", true, None), Ok(0));
        // seq still advances exactly as an ordinary send — `durable` is behaviourally inert without a sink.
        assert_eq!(lane.assign_and_retain(FROM, CLASS, b"y", true, None), Ok(1));
    }

    #[test]
    fn r6d2c_t4_on_ack_releases_only_the_retained_retired_keys() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        // seq0 durable (mirrored), seq1 ephemeral (not) — same lane, same ack window.
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"a", true, Some(&mut mock)),
            Ok(0)
        );
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"b", false, Some(&mut mock)),
            Ok(1)
        );
        // The ack retires BOTH (base -> 2) ...
        assert_eq!(lane.on_ack(7, 0, 1, Some(&mut mock)), 2);
        // ... but ONLY the durable seq0 releases an outbox row — the strict-subset property.
        assert_eq!(
            mock.released,
            vec![OutboxKey {
                peer: PEER,
                class: CLASS,
                incarnation: 7,
                seq: 0,
            }]
        );
    }

    #[test]
    fn r6d2c_t5_on_ack_with_no_sink_releases_nothing() {
        let mut lane = ReliableLaneSender::new(PEER, 7);
        // A durable frame retained WITHOUT a sink (nothing mirrored) then acked WITHOUT a sink: retire, no panic.
        assert_eq!(lane.assign_and_retain(FROM, CLASS, b"a", true, None), Ok(0));
        assert_eq!(lane.on_ack(7, 0, 0, None), 1);
    }

    #[test]
    fn r6d2c_t6_a_stale_ack_releases_nothing_even_with_a_live_sink() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"a", true, Some(&mut mock)),
            Ok(0)
        );
        // Wrong incarnation ⇒ the guard returns 0 BEFORE the retire loop ⇒ no release despite the live sink.
        assert_eq!(lane.on_ack(999, 0, 0, Some(&mut mock)), 0);
        assert!(mock.released.is_empty());
    }

    #[test]
    fn r6d2c_t7_a_lost_link_does_not_double_retain() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"a", true, Some(&mut mock)),
            Ok(0)
        );
        assert_eq!(carry(&mut lane), vec![0]);
        lane.on_link_lost();
        assert_eq!(carry(&mut lane), vec![0]);
        assert_eq!(
            (mock.retained.len(), lane.rows),
            (1, 1),
            "a frame goes again, but it has one row"
        );
        assert_eq!(lane.on_ack(7, 1, 0, Some(&mut mock)), 1);
        assert_eq!((mock.released.len(), lane.rows), (1, 0));
    }

    #[test]
    fn r6d2c_t8_real_node_outbox_stores_a_replay_decodable_frame() {
        let path = temp_outbox_path("glue");
        let _g = TempOutbox { path: path.clone() };
        let mut ob = crate::outbox::NodeOutbox::open(
            &path,
            crate::store::StoreTuning::default(),
            test_stamp(),
        )
        .expect("open");
        let mut lane = ReliableLaneSender::new(PEER, 3);
        lane.assign_and_retain(FROM, MsgClass::Saga, b"payload", true, Some(&mut ob))
            .expect("assign");
        ob.commit();
        let scanned = ob.scan_all();
        assert_eq!(scanned.len(), 1);
        let (k, v) = &scanned[0];
        let expected_key = OutboxKey {
            peer: PEER,
            class: MsgClass::Saga,
            incarnation: 3,
            seq: 0,
        };
        assert_eq!(*k, expected_key);
        // `scan_all` ALREADY stripped the OUTBOX_FORMAT_VERSION envelope — `decode_frame` reads the value
        // DIRECTLY (a second strip would eat the frame's u32 length-prefix). The stored value is a wire frame,
        // byte-identical to `write_reliable_frame`'s output, so R-6d3 boot replay round-trips it.
        let (rf, _) = vd_wire::framing::decode_frame::<ReliableFrame>(v).expect("replay-decodes");
        assert_eq!(rf.bytes, b"payload");
        // F2 (review): pin the FULL stored value byte-for-byte through the REAL redb `encode_value`/`decode_value`
        // envelope round-trip — not just `rf.bytes`. R-6d3 boot-replay dedups on (from, incarnation, seq), so a
        // future envelope/version-byte bug that shifted those header bytes must fail HERE, not silently survive.
        assert_eq!(
            *v,
            expected_encoded(FROM, MsgClass::Saga, 3, 0, b"payload"),
            "the redb-stored value is the exact u32::MAX-epoch wire frame"
        );
        // F1 (review): the FULL lifecycle through REAL redb — an ack RELEASES the row, netting `scan_all` to
        // empty. This is precisely what the MockOutboxSink tests CANNOT prove: their `released` log is driven by
        // the `retained` BOOKKEEPING bit, so neutering the actual `s.retain()` store write leaves them green
        // (mutation-blind). Here the retain WROTE a real redb row and on_ack's release must DELETE that SAME row
        // — proving `outbox_key` is single-sourced identically across retain + release, and that neither half is
        // a no-op. seq0 acked at the lane's (incarnation=3, epoch=0) ⇒ base -> 1, one release fired.
        assert_eq!(lane.on_ack(3, 0, 0, Some(&mut ob)), 1);
        ob.commit();
        assert!(
            ob.scan_all().is_empty(),
            "the acked durable row is deleted from redb — retain+release net to empty"
        );
    }

    #[test]
    fn r6d2c_t10_on_ack_releases_every_retained_key_in_a_multi_durable_window() {
        let mut mock = MockOutboxSink::default();
        let mut lane = ReliableLaneSender::new(PEER, 7);
        // TWO durable frames retired by ONE ack — the ONLY test exercising the `sink.as_deref_mut()` re-borrow
        // across loop iterations (on_ack:585). A regression to a move-out API (`sink.take()`) would release only
        // seq0 and slip every other test (each of which retires ≤1 durable seq). Pins the multi-release contract.
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"a", true, Some(&mut mock)),
            Ok(0)
        );
        assert_eq!(
            lane.assign_and_retain(FROM, CLASS, b"b", true, Some(&mut mock)),
            Ok(1)
        );
        assert_eq!(lane.on_ack(7, 0, 1, Some(&mut mock)), 2);
        assert_eq!(
            mock.released,
            vec![
                OutboxKey {
                    peer: PEER,
                    class: CLASS,
                    incarnation: 7,
                    seq: 0,
                },
                OutboxKey {
                    peer: PEER,
                    class: CLASS,
                    incarnation: 7,
                    seq: 1,
                },
            ],
            "both durable seqs released, in ascending base order"
        );
    }

    /// R-6d3b-2a: the boot-replay END-TO-END over real QUIC — the headline proof that `replay_outbox`
    /// re-drives every retained prior-incarnation row, DELIVERS it, and GCs the prior window, all WITHOUT the
    /// deadlock the vetted §2 would have caused (the lanes re-mirror while replay holds no lock) and
    /// WITHOUT the premature-gc data loss (the count-anchored fence waits for all fresh rows durable before
    /// gc). Pre-seeds a real `NodeOutbox` with rows at incarnation 1, spawns A at incarnation 2 wired to it,
    /// replays, asserts B receives the payloads + the incarnation-1 window is swept. (A hang ⇒ the deadlock
    /// regressed; the `wait_for`/`DEADLINE` backstop fails loud.)
    #[test]
    fn replay_outbox_redrives_retained_rows_delivers_and_gcs_the_prior_incarnation() {
        let rt = runtime();
        let trust = ClusterTrust::generate("vd-mesh-test").expect("trust");
        // Reserve two loopback ports (bind + read + drop — quinn re-binds them).
        let mut book = BTreeMap::new();
        let mut reserved = Vec::new();
        for id in [NodeId(1), NodeId(2)] {
            let socket = std::net::UdpSocket::bind("127.0.0.1:0").expect("reserve port");
            let addr = socket.local_addr().expect("addr");
            book.insert(id, addr);
            reserved.push((id, addr, socket));
        }
        // Pre-seed a real NodeOutbox: 2 retained rows keyed to B (NodeId(2)) at the PRIOR incarnation 1,
        // simulating rows left durable by a crashed prior process.
        let path = temp_outbox_path("replay");
        let _g = TempOutbox { path: path.clone() };
        let mut ob = crate::outbox::NodeOutbox::open(
            &path,
            crate::store::StoreTuning::default(),
            test_stamp(),
        )
        .expect("open");
        for seq in 0..2u64 {
            let framed = expected_encoded(NodeId(1), MsgClass::Saga, 1, seq, &[50 + seq as u8]);
            ob.retain(
                &OutboxKey {
                    peer: NodeId(2),
                    class: MsgClass::Saga,
                    incarnation: 1,
                    seq,
                },
                &framed,
            );
        }
        // R-6d3b-2b: a THIRD row keyed to a peer NOT in the book (NodeId 9, roster-gone) — the MIXED F1 proof
        // that a re-driven row is swept while a QUARANTINED row is RETAINED (never blanket-gc'd by incarnation).
        ob.retain(
            &OutboxKey {
                peer: NodeId(9),
                class: MsgClass::Saga,
                incarnation: 1,
                seq: 0,
            },
            &expected_encoded(NodeId(1), MsgClass::Saga, 1, 0, &[99]),
        );
        ob.commit();
        assert_eq!(
            ob.scan_all().len(),
            3,
            "2 routable + 1 roster-gone prior-incarnation rows pre-seeded"
        );
        let shared: SharedOutbox = Arc::new(Mutex::new(Box::new(ob) as Box<dyn OutboxSink + Send>));

        // Spawn A at the FRESH incarnation 2 wired to the shared outbox; B plain.
        let mut a = None;
        let mut b = None;
        for (id, addr, socket) in reserved {
            drop(socket); // release the port for quinn
            let cfg = MeshConfig::new(id, addr, book.clone(), 2, 0); // incarnation 2 == new_incarnation
            let outbox = (id == NodeId(1)).then(|| shared.clone());
            let (t, _c) = spawn_mesh(rt.handle(), &trust, &cfg, outbox).expect("mesh");
            if id == NodeId(1) {
                a = Some(t);
            } else {
                b = Some(t);
            }
        }
        let mut a = a.expect("A");
        let mut b = b.expect("B");

        // Boot replay: re-drive the 2 routable rows through A (fence on durability, gc ONLY the re-driven
        // keys); QUARANTINE the roster-gone NodeId-9 row (retained, counted).
        let counts = crate::outbox::replay_outbox(&shared, &mut a, &book).expect("replay ok");
        assert_eq!(
            counts,
            crate::outbox::ReplayCounts {
                replayed: 2,
                quarantined: 1
            },
            "2 re-driven + 1 quarantined"
        );

        // B receives BOTH replayed payloads (re-drive proof; the test COMPLETING is the no-deadlock proof).
        let got = wait_for(&mut b, |g| {
            g.iter()
                .filter(|m| {
                    matches!(
                        m,
                        Inbound::Wire {
                            class: MsgClass::Saga,
                            ..
                        }
                    )
                })
                .count()
                >= 2
        });
        let payloads: std::collections::BTreeSet<u8> = got
            .iter()
            .filter_map(|m| match m {
                Inbound::Wire {
                    class: MsgClass::Saga,
                    bytes,
                    ..
                } => Some(bytes[0]),
                _ => None,
            })
            .collect();
        assert!(
            payloads.contains(&50) && payloads.contains(&51),
            "both replayed payloads delivered, got {payloads:?}"
        );

        // MIXED F1 proof: the RE-DRIVEN peer-2 incarnation-1 rows are gc_replayed-swept (gc ran STRICTLY after
        // they were durable — finding D / HIGH-3), BUT the QUARANTINED roster-gone peer-9 incarnation-1 row is
        // RETAINED (never blanket-swept by incarnation — the F1 no-loss invariant).
        let remaining = shared
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .scan_all();
        assert!(
            !remaining
                .iter()
                .any(|(k, _)| k.peer == NodeId(2) && k.incarnation == 1),
            "the re-driven peer-2 prior-incarnation rows were gc_replayed-swept; remaining {remaining:?}"
        );
        assert!(
            remaining
                .iter()
                .any(|(k, _)| k.peer == NodeId(9) && k.incarnation == 1),
            "the QUARANTINED roster-gone peer-9 row is RETAINED (F1 no-loss); remaining {remaining:?}"
        );
        let _ = &mut a;
    }
}
