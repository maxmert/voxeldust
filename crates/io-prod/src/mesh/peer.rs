//! THE LINK TOWARD ONE PEER (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3). One task dials the peer, says to
//! the game that the peer cannot be reached, and sends the datagrams. None of these waits for a lane, for the disk or
//! for a slow stream; each lane ([`super::lane`]) reads the link that this task holds and writes its own frames over
//! it.
//!
//! Two kinds of a link exist, and nothing else in the mesh asks which one it is:
//! - toward a COMPUTER of the cluster. The link is a detail under the lanes: where it ends, it comes back at the pace
//!   of [`Pace`], and each lane goes on with the first frame that has no acknowledgement.
//! - A SESSION, between a client and its gateway. The link is the session: where it ends, both ends forget everything
//!   about it, and the game of each end hears one word, behind the last frame.
//!
//! **Example.** The cable of the planet's computer is out for a minute. The star system dials it again and again, and
//! its game hears that the planet cannot be reached. When the cable is back, the link stands again and each message of
//! the hand-over goes over it. A player whose own line was cut hears the end of the session, and logs in again.

use std::collections::{BTreeMap, VecDeque};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{Notify, mpsc, watch};
use tokio::time::Instant;
use vd_core::{MsgId, NodeId};
use vd_sim::io::{Inbound, MsgClass, Reliability};

use super::lane::Door;
use super::link::{Evidence, Pace};
use super::serve::{Hearing, read_acks};
use super::{MeshNet, Queued, lock, push_notice, report_dial_failure};
use crate::outbox::SharedOutbox;
use crate::trust::LinkRole;
use crate::{AckEntry, AckFrame, DatagramFrame, OutFrame};

/// The reasons with which this node closes a connection. The other end reads the text.
pub(super) const CLOSED_BLIP: (u32, &[u8]) = (2, b"drop_connections blip");
pub(super) const CLOSED_ADDRESS_CHANGED: (u32, &[u8]) = (3, b"the peer's address changed");
pub(super) const CLOSED_PEER_RESTARTED: (u32, &[u8]) = (4, b"a new process speaks for this peer");
pub(super) const CLOSED_STREAM_BROKE: (u32, &[u8]) = (5, b"a stream of this link broke");
pub(super) const CLOSED_PEER_ENDED: (u32, &[u8]) = (6, b"the process of this peer ended");

pub(super) fn close(connection: &quinn::Connection, (code, why): (u32, &[u8])) {
    connection.close(quinn::VarInt::from_u32(code), why);
}

/// A connection that this node dialed and that stands, and what its peer is owed.
pub(super) struct Standing {
    pub(super) connection: quinn::Connection,
    owed: Arc<Owed>,
}

impl Standing {
    /// End the connection, because a new word says that it leads to the wrong place. That word is as good as a
    /// progress: the next dial goes to the right place, so it waits for nothing.
    ///
    /// **Example.** The planet's computer was away for a minute, so the star system dials it once in five seconds. It
    /// comes back as a new process and speaks first. The star system's next dial goes at once and not after five
    /// seconds.
    pub(super) fn leads_nowhere(&self, why: (u32, &[u8])) {
        self.owed.progressed();
        close(&self.connection, why);
    }
}

/// One connection to a peer, while it stands.
#[derive(Clone)]
pub(super) struct Up {
    /// Each connection of a link has the next number.
    pub(super) number: u64,
    pub(super) connection: quinn::Connection,
    /// The newest acknowledgements that came over this connection.
    pub(super) acks: watch::Receiver<Option<AckFrame>>,
}

impl Up {
    /// What the peer said last of the frames of `class`. An acknowledgement names all frames up to the newest one, so
    /// the last word is enough.
    pub(super) fn newest_ack(&mut self, class: MsgClass) -> Option<AckEntry> {
        let acks = self.acks.borrow_and_update();
        let entries = &acks.as_ref()?.entries;
        entries.iter().find(|ack| ack.class == class).copied()
    }
}

/// WHAT THE LANES TOWARD ONE PEER OWE IT: each class with a frame that has no acknowledgement, and the id of its newest
/// message. The link's task reads it: a peer that is owed something is dialed, and its silence is said to the game.
#[derive(Default)]
pub(super) struct Owed {
    classes: Mutex<BTreeMap<MsgClass, MsgId>>,
    /// A class came that owed nothing before.
    more: Notify,
    /// The peer took something since the last look ([`Owed::take_progress`]), or a new word said where it is.
    progress: AtomicBool,
    /// This node has something for the peer and no link to it, so it dials.
    seeks: AtomicBool,
    /// The peer ended for good, so it is owed nothing any more.
    ended: AtomicBool,
}

impl Owed {
    /// Whether the peer ended for good. A lane reads it at its own end: the rows that it still has are for nobody then.
    pub(super) fn ended(&self) -> bool {
        self.ended.load(Ordering::Acquire)
    }

    pub(super) fn owe(&self, class: MsgClass, newest: MsgId) {
        if lock(&self.classes).insert(class, newest).is_none() {
            self.more.notify_one();
        }
    }

    /// The peer took something of `class`; `still` says whether that class owes more.
    pub(super) fn taken(&self, class: MsgClass, still: bool) {
        self.progressed();
        if !still {
            let _ = lock(&self.classes).remove(&class);
        }
    }

    fn progressed(&self) {
        self.progress.store(true, Ordering::Relaxed);
    }

    /// Whether this node has something for the peer and no link to it.
    fn seek(&self, seeks: bool) {
        self.seeks.store(seeks, Ordering::Relaxed);
    }

    fn first(&self) -> Option<(MsgClass, MsgId)> {
        let classes = lock(&self.classes);
        classes.iter().next().map(|(class, id)| (*class, *id))
    }

    fn take_progress(&self) -> bool {
        self.progress.swap(false, Ordering::Relaxed)
    }
}

/// The way back to a client over the connection that it dialed itself.
#[derive(Clone)]
pub(super) struct ReplyPath {
    pub(super) link: watch::Receiver<Option<Up>>,
    pub(super) owed: Arc<Owed>,
}

/// THE GAME'S SIDE OF ONE PEER: one queue for the datagrams and one for each reliable class. A full queue refuses its
/// own class and no other one.
pub(super) struct PeerLane {
    path: ReplyPath,
    outbox: Option<SharedOutbox>,
    datagrams: mpsc::Sender<OutFrame>,
    /// Each lane is opened at its first frame.
    reliable: BTreeMap<MsgClass, Door>,
}

impl PeerLane {
    /// Toward a peer whose address this node has. Its link is dialed at the first frame.
    pub(super) fn dialing(
        net: &Arc<MeshNet>,
        peer: NodeId,
        pace: Pace,
        outbox: Option<SharedOutbox>,
    ) -> PeerLane {
        let (up, link) = watch::channel(None);
        let (datagrams, said) = mpsc::channel(net.outbound_capacity);
        let owed = Arc::new(Owed::default());
        let task = DialedLink {
            net: Arc::clone(net),
            peer,
            pace,
            evidence: Evidence::new(
                net.series,
                net.reliability.confirm_unreachable_after_retries,
            ),
            up,
            owed: Arc::clone(&owed),
            said,
            held: VecDeque::new(),
            failed: None,
            told: false,
        };
        drop(net.handle.spawn(task.run()));
        PeerLane {
            path: ReplyPath { link, owed },
            outbox,
            datagrams,
            reliable: BTreeMap::new(),
        }
    }

    /// Toward a client that is here now.
    pub(super) fn answering(net: &Arc<MeshNet>, path: ReplyPath) -> PeerLane {
        let (datagrams, mut said) = mpsc::channel(net.outbound_capacity);
        let (net_of_task, link) = (Arc::clone(net), path.link.clone());
        drop(net.handle.spawn(async move {
            let up = link.borrow().clone();
            if let Some(up) = up {
                let _ = carry(&net_of_task, &up.connection, &mut said).await;
            }
        }));
        PeerLane {
            path,
            outbox: None, // what is said in a session ends with it, so no disk keeps it
            datagrams,
            reliable: BTreeMap::new(),
        }
    }

    /// The peer ended for good. Its queues go with everything in them, and with them the tasks of its link and of its
    /// lanes. The word stands first, so each lane finds it at its end and takes its rows from the disk.
    pub(super) fn forget(self) {
        self.path.owed.ended.store(true, Ordering::Release);
    }

    /// Whether each queue still has its task.
    pub(super) fn alive(&self) -> bool {
        !self.datagrams.is_closed() && self.reliable.values().all(Door::is_open)
    }

    /// Whether this node has something for the peer and no link to it. The peer can speak to this node at the same
    /// time, over a link that it dialed itself.
    pub(super) fn seeks(&self) -> bool {
        self.path.owed.seeks.load(Ordering::Relaxed)
    }

    /// How many bytes wait in the lane of `class`.
    pub(super) fn waiting(&self, class: MsgClass) -> usize {
        self.reliable.get(&class).map_or(0, Door::waits)
    }

    /// Give one frame to its queue. A refused frame comes back.
    pub(super) fn send(
        &mut self,
        net: &Arc<MeshNet>,
        peer: NodeId,
        frame: OutFrame,
    ) -> Result<(), OutFrame> {
        let class = frame.class;
        match class.reliability() {
            Reliability::Unreliable => self
                .datagrams
                .try_send(frame)
                .map_err(mpsc::error::TrySendError::into_inner),
            Reliability::Reliable => {
                let (outbox, path) = (&self.outbox, &self.path);
                let open = || Door::open(net, peer, class, outbox.clone(), path);
                self.reliable.entry(class).or_insert_with(open).give(frame)
            }
        }
    }
}

/// Send each datagram that the game gives, until the connection ends (`true`) or the game has no more use for the peer
/// (`false`). A datagram never waits: QUIC sends it before the data of any stream.
async fn carry(
    net: &MeshNet,
    connection: &quinn::Connection,
    said: &mut mpsc::Receiver<OutFrame>,
) -> bool {
    let closed = connection.closed();
    tokio::pin!(closed);
    loop {
        tokio::select! {
            biased;
            _ = &mut closed => return true,
            frame = said.recv() => match frame {
                Some(frame) => send_datagram(net, connection, &frame),
                None => return false,
            },
        }
    }
}

/// One datagram. The newest state counts, so a lost one is no failure, and each loss is counted.
fn send_datagram(net: &MeshNet, connection: &quinn::Connection, frame: &OutFrame) {
    // A datagram is delimited by QUIC, so it has no frame of its own and carries no number (the 20 Hz path stays bare).
    let payload = postcard::to_allocvec(&DatagramFrame {
        from: net.local,
        class: frame.class,
        bytes: frame.bytes.to_vec(),
    })
    .expect("a datagram's frame serializes infallibly");
    let room = connection.max_datagram_size();
    if room.is_none_or(|room| payload.len() > room) {
        // A snapshot is cut to its size before it comes here, so this is a wrong budget and not a load.
        net.stats
            .datagrams_dropped_too_large
            .fetch_add(1, Ordering::Relaxed);
        tracing::warn!(
            "datagram payload {} exceeds the path MTU budget; dropped (counted)",
            payload.len()
        );
        return;
    }
    let lost = match connection.send_datagram(payload.into()) {
        Ok(()) => return,
        Err(quinn::SendDatagramError::ConnectionLost(_)) => &net.stats.datagrams_dropped_no_link,
        Err(_) => &net.stats.datagrams_dropped_send,
    };
    lost.fetch_add(1, Ordering::Relaxed);
}

/// How a dial ended.
enum Dialed {
    /// There is a link. The dial started at this moment.
    Up(Instant, quinn::Connection),
    /// There is none. The dial started at this moment, and this is why it failed; nothing, where this node has no
    /// address of the peer.
    Failed(Instant, Option<(SocketAddr, String)>),
    /// The peer listens at another address now, so this dial was given up.
    Moved,
}

/// The task of a link that this node dials.
struct DialedLink {
    net: Arc<MeshNet>,
    peer: NodeId,
    pace: Pace,
    evidence: Evidence,
    up: watch::Sender<Option<Up>>,
    owed: Arc<Owed>,
    said: mpsc::Receiver<OutFrame>,
    /// The datagrams that wait for the running dial.
    held: VecDeque<OutFrame>,
    /// Why the last dial failed, as the log has it. It goes with the next link.
    failed: Option<String>,
    /// The game heard that the peer cannot be reached. The next link takes that word back.
    told: bool,
}

/// ★ WHETHER A REASON FOR A FAILED DIAL IS NEWS, after the one that was `said` last, which it replaces. A dial fails
/// again and again, and a line for each is no alarm: it is how a real alarm gets muted by the people who most need it.
/// So a reason is said once, and again after another one. Each link has its own memory: a noisy peer silences no other.
fn is_news(said: &mut Option<String>, why: &str) -> bool {
    let news = said.as_deref() != Some(why);
    *said = Some(why.to_owned());
    news
}

impl DialedLink {
    async fn run(mut self) {
        for number in 1.. {
            let Some(connection) = self.reach().await else {
                return;
            };
            if !self.serve(number, connection).await {
                return;
            }
        }
    }

    /// Wait until the peer is owed something or a datagram is there, and dial until there is a link. `None`: the game
    /// has no more use for the peer.
    ///
    /// Each dial that fails names the peer as lost, so the node asks the orchestrator where it listens now. The end of
    /// a link alone is not enough: the peer can speak to this node over a link of its own, and then the question about
    /// it was closed while this node still dials its old door.
    ///
    /// **Example.** The gateway starts again at another address and dials the planet's computer, which has a frame for
    /// it. That computer dials the old address, fails, asks and hears the new one.
    async fn reach(&mut self) -> Option<quinn::Connection> {
        loop {
            while self.held.is_empty() && self.owed.first().is_none() {
                self.owed.seek(false);
                self.evidence.clear(); // nothing is to say, so its silence says nothing
                tokio::select! {
                    biased;
                    () = self.owed.more.notified() => {}
                    frame = self.said.recv() => self.held.push_back(frame?),
                }
            }
            self.owed.seek(true);
            match self.dial().await? {
                Dialed::Up(began, connection) => {
                    self.pace.dialed(began);
                    self.failed = None; // a later failure is news again
                    return Some(connection);
                }
                Dialed::Failed(began, why) => {
                    self.pace.dialed(began);
                    let lost = self.held.len() as u64;
                    self.held.clear();
                    self.count_lost(lost);
                    if let Some((addr, why)) = why
                        && is_news(&mut self.failed, &why)
                    {
                        report_dial_failure(&self.net, self.peer, addr, &why);
                    }
                    self.lost();
                }
                // What failed at the old address says nothing about the new one, so its first dial waits for nothing.
                Dialed::Moved => self.pace.progressed(),
            }
        }
    }

    /// One dial at the pace. The notices and the datagrams go on while it runs. It ends at the word that the peer
    /// listens at another address now, because a dial toward an address where nothing listens lasts for seconds.
    /// `None`: the game has no more use for the peer.
    async fn dial(&mut self) -> Option<Dialed> {
        // The watch stands before the address is read, so no move is missed between the two.
        let mut moves = self.net.moves.subscribe();
        let addr = self.net.address_of(self.peer);
        let (net, owed) = (Arc::clone(&self.net), Arc::clone(&self.owed));
        let dial = dial(&net, self.peer, addr, self.pace.next(Instant::now()), &owed);
        tokio::pin!(dial);
        loop {
            if self.owed.first().is_some() {
                self.evidence.stand(Instant::now());
            } else {
                self.evidence.clear(); // the datagrams alone are no evidence
            }
            let due = self.evidence.due();
            tokio::select! {
                biased;
                end = &mut dial => return Some(end),
                _ = moves.changed() => {
                    if self.net.address_of(self.peer) != addr {
                        return Some(Dialed::Moved);
                    }
                }
                () = tokio::time::sleep_until(due.unwrap_or_else(Instant::now)), if due.is_some() => {
                    self.say_unreachable();
                    self.evidence.said(Instant::now());
                }
                () = self.owed.more.notified() => {}
                frame = self.said.recv() => {
                    self.held.push_back(frame?);
                    if self.held.len() > self.net.outbound_capacity {
                        self.held.pop_front(); // the oldest state counts least
                        self.net.stats.datagrams_dropped_no_link.fetch_add(1, Ordering::Relaxed);
                    }
                }
            }
        }
    }

    /// One notice for the peer, with the newest message of the first class that it is owed.
    fn say_unreachable(&mut self) {
        if let Some((class, undelivered)) = self.owed.first() {
            self.told = true;
            let to = self.peer;
            push_notice(
                &self.net,
                Inbound::NodeUnreachable {
                    to,
                    class,
                    undelivered,
                },
            );
        }
    }

    fn count_lost(&self, datagrams: u64) {
        self.net
            .stats
            .datagrams_dropped_no_link
            .fetch_add(datagrams, Ordering::Relaxed);
    }

    /// This node has no way to the peer now, so its game asks where the peer listens. A client asks nobody, and nobody
    /// asks about a peer that ended for good.
    fn lost(&self) {
        if (self.net.role == LinkRole::Node) & !self.owed.ended() {
            self.net.lose(self.peer);
        }
    }

    /// Serve one connection to its end. `false`: this link has no next connection.
    async fn serve(&mut self, number: u64, connection: quinn::Connection) -> bool {
        self.evidence.clear();
        self.owed.seek(false);
        if std::mem::take(&mut self.told) {
            push_notice(&self.net, Inbound::NodeReachable { node: self.peer });
        }
        let began = Instant::now();
        let (acked, acks) = watch::channel(None);
        self.up.send_replace(Some(Up {
            number,
            connection: connection.clone(),
            acks,
        }));
        for frame in std::mem::take(&mut self.held) {
            send_datagram(&self.net, &connection, &frame);
        }
        // A computer is never answered over its own dial, so nothing but its acknowledgements comes back here. A
        // gateway answers its client over this same connection.
        let session = self.net.role == LinkRole::Client;
        let listener = if session {
            let hearing = Hearing::of_gateway(&self.net, &connection, self.peer, acked);
            self.net
                .handle
                .spawn(async move { Arc::new(hearing).hear().await })
        } else {
            self.net.handle.spawn(read_acks(connection.clone(), acked))
        };
        let ended = carry(&self.net, &connection, &mut self.said).await;
        if !ended {
            // The game has no more use for the peer. The lanes still write what it gave them before.
            tokio::select! {
                () = self.up.closed() => {}
                _ = connection.closed() => {}
            }
            self.net.forget_connection(self.peer, &connection);
            return false;
        }
        self.up.send_replace(None);
        self.net.stats.links_lost.fetch_add(1, Ordering::Relaxed);
        self.net.forget_connection(self.peer, &connection);
        if self.owed.take_progress() | (began.elapsed() >= self.net.series.max) {
            self.pace.progressed();
        }
        if session {
            let _ = listener.await; // each frame that arrived is in the game's queue now
            self.net.end_session(self.peer, Some(self.pace)).await;
        }
        self.lost();
        !session
    }
}

/// One dial toward `peer` at `addr`: it starts at `at`, and it lasts at most one longest step.
async fn dial(
    net: &MeshNet,
    peer: NodeId,
    addr: Option<SocketAddr>,
    at: Instant,
    owed: &Arc<Owed>,
) -> Dialed {
    tokio::time::sleep_until(at).await;
    let began = Instant::now();
    net.stats.dials.fetch_add(1, Ordering::Relaxed);
    let Some(addr) = addr else {
        return Dialed::Failed(began, None); // the next dial reads the address again
    };
    let connection = match reach(net, peer, addr).await {
        Ok(connection) => connection,
        Err(why) => return Dialed::Failed(began, Some((addr, why))),
    };
    // The book of addresses closes the connections that it finds in the registry. So this one goes in first, and then
    // the address is read again: one of the two sees the other's change.
    let standing = || Standing {
        connection: connection.clone(),
        owed: Arc::clone(owed),
    };
    let _ = lock(&net.connections).insert(peer, standing());
    if net.address_of(peer) != Some(addr) {
        standing().leads_nowhere(CLOSED_ADDRESS_CHANGED);
    }
    Dialed::Up(began, connection)
}

async fn reach(net: &MeshNet, peer: NodeId, addr: SocketAddr) -> Result<quinn::Connection, String> {
    let config = net.dialer.config(peer, Arc::clone(&net.dialed));
    let config = config.map_err(|why| why.to_string())?;
    // The name is pinned to the cluster's certificate: who the peer is comes from that and from the tag of its door.
    let dial = net.endpoint.connect_with(config, addr, "localhost");
    let dial = dial.map_err(|why| why.to_string())?;
    let end = tokio::time::timeout(net.series.max, dial).await;
    let end = end.map_err(|_| "no answer from this address".to_owned())?;
    end.map_err(|why| why.to_string())
}

impl MeshNet {
    /// A connection ended. The registry holds it no more, unless a newer one took its place.
    fn forget_connection(&self, peer: NodeId, connection: &quinn::Connection) {
        let mut registry = lock(&self.connections);
        let held = registry
            .get(&peer)
            .map(|standing| standing.connection.stable_id());
        if held == Some(connection.stable_id()) {
            let _ = registry.remove(&peer);
        }
    }

    /// The end of a session with `peer`, for the game: no datagram of it stays, and one word stands behind its last
    /// frame. Its place in the queue is taken first, so nothing waits while the word is said.
    async fn end_session(&self, peer: NodeId, pace: Option<Pace>) {
        let _ = lock(&self.inbox.unreliable).forget(peer);
        if let Ok(place) = self.inbox.reliable_tx.reserve().await {
            place.send(Queued::LinkDown(peer, pace));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use vd_sim::io::Durability;

    use super::super::{MeshConfig, spawn_mesh};
    use super::*;
    use crate::trust::ClusterTrust;

    #[tokio::test]
    async fn what_is_owed_is_the_newest_message_of_the_first_class_until_its_lane_owes_nothing() {
        let owed = Owed::default();
        assert_eq!(owed.first(), None);
        owed.owe(MsgClass::Saga, MsgId(4));
        owed.owe(MsgClass::Saga, MsgId(6));
        owed.owe(MsgClass::Bulk, MsgId(5));
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(6))));
        // The link's task was woken, and one word is enough for more than one class.
        owed.more.notified().await;

        // The planet took a part of the words of the hand-over: this is a progress, and more is owed.
        assert!(!owed.take_progress());
        owed.taken(MsgClass::Saga, true);
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(6))));
        assert!(owed.take_progress());
        assert!(!owed.take_progress());

        owed.taken(MsgClass::Saga, false);
        assert_eq!(owed.first(), Some((MsgClass::Bulk, MsgId(5))));
        owed.taken(MsgClass::Bulk, false);
        assert_eq!(owed.first(), None);
        // A class that owed nothing before wakes the link's task again.
        owed.owe(MsgClass::Saga, MsgId(9));
        owed.more.notified().await;
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(9))));
    }

    /// ★ A SILENCE COUNTS ONLY WHILE THE PEER IS OWED SOMETHING. The star system owes the planet a message, and nobody
    /// answers at the planet's door, so the evidence stands. Then nothing is owed any more: the evidence goes, and it
    /// does not come back where datagrams alone wait for a link. The next time that something is owed, the game hears
    /// of the silence after its whole time again, and not at once for a silence of long ago.
    /// PREDICTED for the older task, which never took the evidence back: [true, true, true].
    #[tokio::test]
    async fn a_silence_counts_only_while_the_peer_is_owed_something() {
        let peer = NodeId(2);
        let door = std::net::UdpSocket::bind("127.0.0.1:0").expect("a door that answers nothing");
        let book = BTreeMap::from([(peer, door.local_addr().expect("its address"))]);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let cfg = MeshConfig::new(NodeId(1), here, book, 8, 0, 0);
        let tasks = tokio::runtime::Handle::current();
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let (datagrams, said) = mpsc::channel(8);
        let (up, _link) = watch::channel(None);
        let mut link = DialedLink {
            net: Arc::clone(&mesh.net),
            peer,
            pace: Pace::new(mesh.net.series),
            evidence: Evidence::new(mesh.net.series, 3),
            up,
            owed: Arc::default(),
            said,
            held: VecDeque::new(),
            failed: None,
            told: false,
        };
        let mut stands = Vec::new();
        for step in 0..3 {
            match step {
                0 => link.owed.owe(MsgClass::Saga, MsgId(4)),
                1 => link.owed.taken(MsgClass::Saga, false),
                _ => {
                    let frame = OutFrame {
                        to: peer,
                        class: MsgClass::Snapshot,
                        bytes: vec![7].into(),
                        msg_id: MsgId(5),
                        durability: Durability::Ephemeral,
                    };
                    assert!(datagrams.try_send(frame).is_ok());
                }
            }
            let look = tokio::time::timeout(Duration::from_millis(50), link.reach()).await;
            assert!(look.is_err(), "there is no link");
            stands.push(link.evidence.due().is_some());
        }
        assert_eq!(stands, [true, false, false]);
    }

    /// ★ A REFUSAL THAT NOBODY CAN READ IS A NETWORK OUTAGE (slice S3's fleet half). Two nodes that count positions in
    /// different units are refused with `no_application_protocol`: no field, no value, no unit. The dial used to
    /// discard that reason and to retry for ever, so the whole event was an endless silent loop.
    #[test]
    fn the_same_reason_is_said_once_and_a_new_reason_is_said_again() {
        let mut said = None;
        let mut news = |why| is_news(&mut said, why);
        assert!(news("no application protocol"));
        assert!(!news("no application protocol"));
        // Another reason is another fault, and it must be heard.
        assert!(news("connection refused"));
        assert!(!news("connection refused"));
        assert!(news("no application protocol"));
    }

    /// Without this, a peer that failed once and came back would stay silent through its NEXT failure: the alarm would
    /// be a one-shot latch and not a report of how it stands now.
    #[test]
    fn a_link_that_stood_makes_the_next_failure_news_again() {
        let mut said = None;
        assert!(is_news(&mut said, "no application protocol"));
        said = None; // what a link that comes up does
        assert!(is_news(&mut said, "no application protocol"));
    }

    /// One memory for all peers would let a noisy one silence a second, truly different fault.
    #[test]
    fn each_link_says_its_own_failure() {
        let (mut of_the_planet, mut of_the_ship) = (None, None);
        assert!(is_news(&mut of_the_planet, "no application protocol"));
        assert!(is_news(&mut of_the_ship, "no application protocol"));
        assert!(!is_news(&mut of_the_planet, "no application protocol"));
    }
}
