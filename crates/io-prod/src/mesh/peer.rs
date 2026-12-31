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

use tokio::sync::{Notify, watch};
use tokio::time::Instant;
use vd_core::{MsgId, NodeId};
use vd_sim::io::{Inbound, MsgClass, Reliability};

use super::door::{Door, Given, Waiting};
use super::lane::Lane;
use super::link::{Evidence, Pace};
use super::pictures::{Line, Pictures};
use super::serve::{Hearing, read_acks};
use super::{MeshNet, lock, push_notice, report_dial_failure};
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

/// Since when a frame waits for the line. None, while it waits for the disk.
pub(super) type Since = Option<Instant>;

/// WHAT THE LANES TOWARD ONE PEER OWE IT: each class with a frame that has no acknowledgement, the id of its newest message, and
/// since when its oldest one waits. The link's task reads it: a peer that is owed something is dialed, its silence is said
/// to the game, and the pictures share the line with a frame that waits for too long ([`Pictures`]).
#[derive(Default)]
pub(super) struct Owed {
    classes: Mutex<BTreeMap<MsgClass, (MsgId, Since)>>,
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

    /// The peer is owed this message too.
    pub(super) fn owe(&self, class: MsgClass, newest: MsgId) {
        let mut classes = lock(&self.classes);
        let before = classes.get(&class).map(|(_, since)| *since);
        let _ = classes.insert(class, (newest, before.flatten()));
        drop(classes);
        if before.is_none() {
            self.more.notify_one();
        }
    }

    /// Since when the oldest frame waits that `class` owes. None, where the class owes nothing.
    pub(super) fn waits(&self, class: MsgClass, oldest: Option<Since>) {
        let mut classes = lock(&self.classes);
        let owes = classes.remove(&class).zip(oldest);
        classes.extend(owes.map(|((newest, _), since)| (class, (newest, since))));
    }

    /// The peer took something of `class`, and the oldest one that is left waits since then ([`Owed::waits`]).
    pub(super) fn taken(&self, class: MsgClass, oldest: Option<Since>) {
        self.progressed();
        self.waits(class, oldest);
    }

    /// Since when the oldest frame of all classes waits for the line.
    fn since(&self) -> Since {
        let classes = lock(&self.classes);
        classes.values().filter_map(|(_, since)| *since).min()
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
        let first = classes.iter().next();
        first.map(|(class, (newest, _))| (*class, *newest))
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

/// THE GAME'S SIDE OF ONE PEER: one door for the datagrams and one for each reliable class. A full window refuses its own
/// class and no other one.
pub(super) struct PeerLane {
    path: ReplyPath,
    outbox: Option<SharedOutbox>,
    datagrams: Door,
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
        let (datagrams, said) = Door::with(net.reliability.retry_buffer_max_bytes);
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
            held_tick: 0,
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
    pub(super) fn answering(net: &Arc<MeshNet>, client: NodeId, path: ReplyPath) -> PeerLane {
        let (datagrams, said) = Door::with(net.reliability.retry_buffer_max_bytes);
        let session = carry_in_a_session(Arc::clone(net), client, path.clone(), said);
        drop(net.handle.spawn(session));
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
        self.datagrams.is_open() && self.reliable.values().all(Door::is_open)
    }

    /// Whether this node has something for the peer and no link to it. The peer can speak to this node at the same
    /// time, over a link that it dialed itself.
    pub(super) fn seeks(&self) -> bool {
        self.path.owed.seeks.load(Ordering::Relaxed)
    }

    /// How many bytes wait in the lane of `class`. All classes of datagrams have one door together.
    pub(super) fn waiting(&self, class: MsgClass) -> usize {
        match class.reliability() {
            Reliability::Unreliable => self.datagrams.waits(),
            Reliability::Reliable => self.reliable.get(&class).map_or(0, Door::waits),
        }
    }

    /// Give one frame of a tick to its queue. A refused frame comes back.
    pub(super) fn send(
        &mut self,
        net: &Arc<MeshNet>,
        peer: NodeId,
        frame: OutFrame,
        tick: u64,
    ) -> Result<(), OutFrame> {
        let class = frame.class;
        match class.reliability() {
            Reliability::Unreliable => self.datagrams.give(frame, tick),
            Reliability::Reliable => {
                let (outbox, path) = (&self.outbox, &self.path);
                let open = || Lane::open(net, peer, class, outbox.clone(), path);
                let door = self.reliable.entry(class).or_insert_with(open);
                door.give(frame, tick)
            }
        }
    }
}

/// Send each datagram that the game gives, until the connection ends (`true`) or the game has no more use for the peer
/// (`false`). QUIC sends a datagram before the data of any stream. Where the line cannot carry each tick's pictures, some ticks'
/// ones stay here ([`Pictures`]), and the log says it once for each connection. A datagram that is no picture always goes.
async fn carry(
    net: &MeshNet,
    peer: NodeId,
    connection: &quinn::Connection,
    owed: &Owed,
    said: &mut Given,
) -> bool {
    let closed = connection.closed();
    tokio::pin!(closed);
    let mut pictures = Pictures::default();
    let mut told = false;
    loop {
        let waiting = tokio::select! {
            biased;
            _ = &mut closed => return true,
            waiting = said.queue.recv() => waiting,
        };
        let Some(waiting) = waiting else {
            return false;
        };
        let (frame, line) = (&waiting.frame, || read_line(net, connection, owed));
        if frame.class.is_a_picture() && !pictures.go(waiting.tick, frame.bytes.len(), line) {
            let left_out = &net.stats.pictures_left_out;
            left_out.fetch_add(1, Ordering::Relaxed);
            if !std::mem::replace(&mut told, true) {
                tracing::info!(
                    peer = peer.0,
                    "the line to this peer carries less than a tick says, so the pictures of some ticks stay here \
                     (counted: pictures_left_out)"
                );
            }
        } else {
            send_datagram(net, connection, frame);
        }
    }
}

/// What this link's line looks like now.
fn read_line(net: &MeshNet, connection: &quinn::Connection, owed: &Owed) -> Line {
    let (path, room) = (
        connection.stats().path,
        connection.datagram_send_buffer_space(),
    );
    Line {
        now: Instant::now(),
        queued: net.reliability.retry_buffer_max_bytes.saturating_sub(room),
        since: owed.since(),
        window: path.cwnd,
        round_trip: path.rtt,
    }
}

/// Send the datagrams of a session with a client, over the connection that the client dialed.
async fn carry_in_a_session(net: Arc<MeshNet>, client: NodeId, path: ReplyPath, mut said: Given) {
    let up = path.link.borrow().clone();
    if let Some(up) = up {
        let _ = carry(&net, client, &up.connection, &path.owed, &mut said).await;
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
    // Where QUIC's own queue is full, an older one goes for this one.
    let is_full = connection.datagram_send_buffer_space() == 0;
    let lost = match connection.send_datagram(payload.into()) {
        Ok(()) if is_full => &net.stats.datagrams_dropped_send,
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
    said: Given,
    /// The datagrams that wait for the running dial ([`DialedLink::holds`]), and the tick of the pictures among them.
    held: VecDeque<Waiting>,
    held_tick: u64,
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
                    waiting = self.said.queue.recv() => self.holds(waiting?),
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
                waiting = self.said.queue.recv() => self.holds(waiting?),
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

    /// ★ KEEP A DATAGRAM FOR THE LINK THAT THE RUNNING DIAL MAY BRING, the newest ones: the oldest state counts least. Of the
    /// pictures only those of the newest tick stay, so a link that comes up begins with a young picture and not with a second
    /// of old ones. All of them hold half of the window at most, so the game's next tick always finds room for what it says.
    ///
    /// **Example.** The gateway's computer starts again. System 7 dials it for a second and says its level at each tick. The
    /// link comes, and the first level that goes over it is the one of this tick.
    fn holds(&mut self, waiting: Waiting) {
        let before = self.held.len() + 1;
        if waiting.frame.class.is_a_picture() && self.held_tick != waiting.tick {
            self.held_tick = waiting.tick;
            self.held.retain(|held| !held.frame.class.is_a_picture());
        }
        self.held.push_back(waiting);
        while self.said.is_half_full() && self.held.pop_front().is_some() {}
        self.count_lost((before - self.held.len()) as u64);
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
        for waiting in std::mem::take(&mut self.held) {
            send_datagram(&self.net, &connection, &waiting.frame);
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
        let (net, owed, said) = (&self.net, &self.owed, &mut self.said);
        let ended = carry(net, self.peer, &connection, owed, said).await;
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
            self.net.inbox.end_session(self.peer, Some(self.pace));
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
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use vd_sim::io::{Durability, Transport};

    use super::super::{
        DEFAULT_IDLE_TIMEOUT, DEFAULT_RETRY_BUFFER_MAX_BYTES, MeshConfig, connection_config,
        socket, spawn_mesh, weight,
    };
    use super::*;
    use crate::outbox::{OutboxKey, OutboxSink};
    use crate::store::DurabilityHandle;
    use crate::trust::ClusterTrust;

    #[tokio::test]
    async fn what_is_owed_is_the_newest_message_of_the_first_class_until_its_lane_owes_nothing() {
        let owed = Owed::default();
        assert_eq!(owed.first(), None);
        let start = Instant::now();
        let at = |second| start + Duration::from_secs(second);
        assert_eq!(owed.since(), None);
        owed.owe(MsgClass::Saga, MsgId(4));
        assert_eq!(owed.since(), None, "it waits for the disk");
        owed.waits(MsgClass::Saga, Some(Some(at(2))));
        owed.owe(MsgClass::Saga, MsgId(6));
        assert_eq!(owed.since(), Some(at(2)), "the older one waits still");
        owed.owe(MsgClass::Bulk, MsgId(5));
        owed.waits(MsgClass::Bulk, Some(Some(at(1))));
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(6))));
        assert_eq!(owed.since(), Some(at(1)), "the ground waits longest");
        // The link's task was woken, and one word is enough for more than one class.
        owed.more.notified().await;

        // The planet took a part of the words of the hand-over: this is a progress, and more is owed.
        assert!(!owed.take_progress());
        owed.taken(MsgClass::Saga, Some(Some(at(3))));
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(6))));
        assert!(owed.take_progress());
        assert!(!owed.take_progress());

        // A word that comes behind them changes nothing at the time of the oldest one, and a new oldest one does.
        owed.owe(MsgClass::Bulk, MsgId(7));
        assert_eq!(owed.since(), Some(at(1)));
        owed.taken(MsgClass::Bulk, Some(Some(at(9))));
        assert_eq!(owed.since(), Some(at(3)));
        // The planet took all that went over the line. The one word that is left waits for the disk.
        owed.taken(MsgClass::Saga, Some(None));
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(6))));
        assert_eq!(owed.since(), Some(at(9)));
        owed.taken(MsgClass::Saga, None);
        assert_eq!(owed.first(), Some((MsgClass::Bulk, MsgId(7))));
        owed.taken(MsgClass::Bulk, None);
        assert_eq!((owed.first(), owed.since()), (None, None));
        // A class that owed nothing before wakes the link's task again.
        owed.owe(MsgClass::Saga, MsgId(9));
        owed.more.notified().await;
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(9))));
    }

    /// The task of a link toward `peer` whose datagrams have room for `window` bytes, before its first step, and the game's
    /// side of them.
    fn a_link(net: &Arc<MeshNet>, peer: NodeId, window: usize) -> (Door, DialedLink) {
        let (datagrams, said) = Door::with(window);
        let link = DialedLink {
            net: Arc::clone(net),
            peer,
            pace: Pace::new(net.series),
            evidence: Evidence::new(net.series, 3),
            up: watch::Sender::new(None),
            owed: Arc::default(),
            said,
            held: VecDeque::new(),
            held_tick: 0,
            failed: None,
            told: false,
        };
        (datagrams, link)
    }

    fn a_datagram(to: NodeId, n: u64, bytes: usize) -> OutFrame {
        OutFrame {
            to,
            class: MsgClass::Snapshot,
            bytes: vec![7; bytes].into(),
            msg_id: MsgId(n),
            durability: Durability::Ephemeral,
        }
    }

    /// ★ G-LINE 5 (F8-17c; written before its run): WHILE A DIAL RUNS THE NEWEST DATAGRAMS WAIT FOR ITS LINK, HALF OF THE
    /// WINDOW AT MOST. Nobody answers at the planet's door, and System 7 goes on saying its places. The older ones go, and
    /// each one is counted. The game's side finds room for the other half in each tick. Where the dial fails, all of them go,
    /// and the door has its whole room again.
    ///
    /// Before, 256 of them waited, whatever they weighed.
    #[tokio::test]
    async fn while_a_dial_runs_the_newest_datagrams_wait_for_its_link() {
        let peer = NodeId(2);
        let door = std::net::UdpSocket::bind("127.0.0.1:0").expect("a door that answers nothing");
        let book = BTreeMap::from([(peer, door.local_addr().expect("its address"))]);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let mut cfg = MeshConfig::new(NodeId(1), here, book, 0, 0);
        cfg.redial_backoff_max = Duration::from_millis(400); // a dial lasts so long
        let tasks = tokio::runtime::Handle::current();
        let (mesh, control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let each = weight(1_000);
        let (datagrams, mut link) = a_link(&mesh.net, peer, 20 * each);
        for tick in 0..5 {
            for n in 0..10 {
                // (An input is no picture, so the bound alone decides here.)
                let frame = OutFrame {
                    class: MsgClass::Input,
                    ..a_datagram(peer, 10 * tick + n, 1_000)
                };
                let given = datagrams.give(frame, tick);
                assert!(given.is_ok(), "the next tick finds its room");
            }
            let look = tokio::time::timeout(Duration::from_millis(20), link.reach()).await;
            assert!(look.is_err(), "there is no link");
            assert_eq!(
                datagrams.waits(),
                10 * each,
                "the newest half of the window"
            );
        }
        let held = link.held.iter().map(|waiting| waiting.frame.msg_id.0);
        assert_eq!(held.collect::<Vec<_>>(), (40..50).collect::<Vec<_>>());
        assert_eq!(control.stats().datagrams_dropped_no_link, 40);
        // (Each look above dropped the dial that ran. This one runs to its end.)
        let look = tokio::time::timeout(Duration::from_millis(900), link.reach()).await;
        assert!(look.is_err(), "there is no link");
        assert_eq!((datagrams.waits(), link.held.len()), (0, 0));
        assert_eq!(control.stats().datagrams_dropped_no_link, 50);
    }

    /// ★ G-LINE 5, OF THE PICTURES ONLY THOSE OF THE NEWEST TICK WAIT FOR A DIAL (F8-17c, the reader's C5; written before its run).
    /// The gateway's computer does not answer, and System 7 says two parts of its level in each tick. A program of a player says one
    /// input in each tick, and an input is no picture. When the link comes, the level of this tick goes over it, and each input.
    ///
    /// Before, up to two megabytes of pictures waited, whatever their age. They went out first, and while they filled the line the
    /// pictures of each new tick stayed.
    #[tokio::test]
    async fn of_the_pictures_only_those_of_the_newest_tick_wait_for_a_dial() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        let tasks = tokio::runtime::Handle::current();
        let (mesh, control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let (datagrams, mut link) = a_link(&mesh.net, peer, usize::MAX);
        for tick in 0..5 {
            for (part, class) in [
                (0, MsgClass::RealmSnapshot),
                (1, MsgClass::Input),
                (2, MsgClass::Snapshot),
            ] {
                let frame = OutFrame {
                    class,
                    ..a_datagram(peer, 10 * tick + part, 1_000)
                };
                assert!(datagrams.give(frame, tick).is_ok());
            }
        }
        // (What the task of the link does with each of them while its dial runs.)
        while let Ok(waiting) = link.said.queue.try_recv() {
            link.holds(waiting);
        }
        let held = link.held.iter().map(|waiting| waiting.frame.msg_id.0);
        assert_eq!(held.collect::<Vec<_>>(), [1, 11, 21, 31, 40, 41, 42]);
        assert_eq!(control.stats().datagrams_dropped_no_link, 8);
        assert_eq!(datagrams.waits(), 7 * weight(1_000));
    }

    /// A disk that has a row when the test says so. One that is gone takes nothing more.
    struct SlowDisk {
        has: DurabilityHandle,
        is_gone: bool,
    }

    impl OutboxSink for SlowDisk {
        fn retain(&mut self, _: &OutboxKey, _: &[u8]) {}
        fn release(&mut self, _: &OutboxKey) {}
        fn commit(&mut self) {}
        fn scan_all(&self) -> Vec<(OutboxKey, Vec<u8>)> {
            Vec::new()
        }
        fn gc_below(&mut self, _: u64) {}
        fn gc_replayed(&mut self, _: &[OutboxKey]) {}
        fn submit_barrier(&mut self) -> Option<(u64, DurabilityHandle)> {
            (!self.is_gone).then(|| (1, self.has.clone()))
        }
        fn durability(&self) -> DurabilityHandle {
            self.has.clone()
        }
    }

    /// Wait for it, twenty seconds at most.
    async fn until(what: &str, mut is_so: impl FnMut() -> bool) {
        let began = Instant::now();
        while !is_so() {
            assert!(began.elapsed() < Duration::from_secs(20), "never: {what}");
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    }

    /// ★ G-LINE 13 (F8-17c, the reader's C3; written before its run): THE DISK's TIME IS NOT THE LINE's. The disk of System 7's computer
    /// works for as long as the test wants, and a word of a hand-over must be on the disk before it goes out.
    ///
    /// 1. No link stands, and one such word is said. It is owed at once, so the gateway is dialed. It waits for the line from the
    ///    moment on in which the disk has it, and not before.
    /// 2. A link stands. A word goes over it that no disk keeps, and the word of the hand-over comes behind it. The gateway says that it
    ///    has the first one while the disk works. So nothing waits for the line, and the pictures have the whole of it.
    #[tokio::test]
    async fn a_word_that_waits_for_the_disk_does_not_wait_for_the_line() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let tasks = tokio::runtime::Handle::current();
        let cfg = MeshConfig::new(peer, here, BTreeMap::new(), 0, 0);
        let (mut gateway, at_the_gateway) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let gateway_at = at_the_gateway.local_addr().expect("its address");
        for book in [BTreeMap::new(), BTreeMap::from([(peer, gateway_at)])] {
            let (disk, _, has_through) = DurabilityHandle::controllable();
            let disk = SlowDisk {
                has: disk,
                is_gone: false,
            };
            let disk: SharedOutbox = Arc::new(Mutex::new(Box::new(disk)));
            let is_linked = !book.is_empty();
            let cfg = MeshConfig::new(NodeId(1), here, book, 0, 0);
            let (mesh, control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
            let pace = Pace::new(mesh.net.series);
            let mut lane = PeerLane::dialing(&mesh.net, peer, pace, Some(disk));
            let owed = Arc::clone(&lane.path.owed);
            let mut says = |n, durability| {
                let word = OutFrame {
                    class: MsgClass::Saga,
                    durability,
                    ..a_datagram(peer, n, 100)
                };
                assert!(lane.send(&mesh.net, peer, word, 0).is_ok());
            };
            if is_linked {
                // (The first word only makes the link. The second one is on it before the next one is said.)
                says(1, Durability::Ephemeral);
                let has_it = || control.stats().reliable_acked == 1;
                until("the gateway has the first word", has_it).await;
                says(2, Durability::Ephemeral);
                while owed.first().is_none() {
                    tokio::task::yield_now().await;
                }
            }
            says(3, Durability::Retained);
            let of_the_hand_over = Some((MsgClass::Saga, MsgId(3)));
            until("it is owed", || owed.first() == of_the_hand_over).await;
            until("nothing waits for the line", || owed.since().is_none()).await;
            tokio::time::sleep(Duration::from_millis(30)).await;
            assert_eq!((owed.first(), owed.since()), (of_the_hand_over, None));

            let before = Instant::now();
            has_through.store(1, Ordering::Release);
            if is_linked {
                until("the gateway has all", || owed.first().is_none()).await;
            } else {
                until("it waits for the line", || owed.since().is_some()).await;
                assert!(owed.since().is_some_and(|since| since >= before));
            }
        }
        assert_eq!(gateway.drain_inbound().len(), 3);
    }

    /// ★ G-LINE 14 (F8-17c, an outside reader's point; written before the cure): A LANE WHOSE STORE IS GONE OWES NOTHING. The disk of
    /// System 7's computer takes nothing more. A word of a hand-over must be on the disk before it goes out, so it never goes,
    /// and its lane ends. An older word of that lane waits for the line since before.
    /// - The lane owes the gateway nothing from then on. So no picture makes room for its words, and nobody dials for them.
    ///   PREDICTED on the text before: FAILS (the class was owed for ever).
    ///
    /// **Example.** The disk of System 7's computer is full, and a thousand pilots are at one gateway over a slow line. Before, their
    /// pictures had one half of the line, and the other half stayed free for a word that never comes.
    #[tokio::test]
    async fn a_lane_whose_store_is_gone_owes_nothing() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let tasks = tokio::runtime::Handle::current();
        let cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let disk = SlowDisk {
            has: DurabilityHandle::controllable().0,
            is_gone: true,
        };
        let disk: SharedOutbox = Arc::new(Mutex::new(Box::new(disk)));
        let pace = Pace::new(mesh.net.series);
        let mut lane = PeerLane::dialing(&mesh.net, peer, pace, Some(disk));
        let owed = Arc::clone(&lane.path.owed);
        let mut says = |n, durability| {
            let word = OutFrame {
                class: MsgClass::Saga,
                durability,
                ..a_datagram(peer, n, 100)
            };
            assert!(lane.send(&mesh.net, peer, word, 0).is_ok());
        };
        says(1, Durability::Ephemeral);
        until("the first word waits for the line", || {
            owed.since().is_some()
        })
        .await;
        assert_eq!(owed.first(), Some((MsgClass::Saga, MsgId(1))));
        says(2, Durability::Retained);
        until("the lane owes nothing", || owed.first().is_none()).await;
        assert_eq!(owed.since(), None);
    }

    /// ★ WHAT WAITED FOR A DIAL GOES OVER ITS LINK (F8-17c), and the door has its whole room again. System 7 says ten places
    /// while its dial to the gateway runs. All ten wait for the link, and all ten come.
    #[tokio::test]
    async fn what_waited_for_a_dial_goes_over_its_link() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let tasks = tokio::runtime::Handle::current();
        let cfg = MeshConfig::new(peer, here, BTreeMap::new(), 0, 0);
        let (mut gateway, at_the_gateway) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let book = BTreeMap::from([(peer, at_the_gateway.local_addr().expect("its address"))]);
        let cfg = MeshConfig::new(NodeId(1), here, book, 0, 0);
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let (datagrams, mut link) = a_link(&mesh.net, peer, usize::MAX);
        assert!((0..10).all(|n| datagrams.give(a_datagram(peer, n, 1_000), 0).is_ok()));
        let connection = link.reach().await.expect("a link");
        assert_eq!(link.held.len(), 10, "they wait for the link");
        assert_eq!(datagrams.waits(), 10 * weight(1_000));
        let came = async {
            let mut came = 0;
            while came < 10 {
                tokio::time::sleep(Duration::from_millis(2)).await;
                came += gateway.drain_inbound().len();
            }
        };
        tokio::select! {
            _ = link.serve(1, connection) => panic!("the link stands"),
            () = came => {}
            () = tokio::time::sleep(Duration::from_secs(20)) => panic!("they do not come"),
        }
        assert_eq!(datagrams.waits(), 0);
    }

    /// ★ THE DATAGRAMS HAVE ONE DOOR TOGETHER, AND EACH CLASS OF WORDS HAS ITS OWN (F8-17c). Who asks what waits for a peer asks
    /// it of a class, and hears of a place what waits of all datagrams.
    #[tokio::test]
    async fn the_datagrams_have_one_door_together_and_each_class_of_words_its_own() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        let tasks = tokio::runtime::Handle::current();
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let mut lane = PeerLane::dialing(&mesh.net, peer, Pace::new(mesh.net.series), None);
        let said = [
            (MsgClass::Snapshot, 1_000),
            (MsgClass::Input, 100),
            (MsgClass::Saga, 500),
        ];
        for (class, bytes) in said {
            let frame = OutFrame {
                class,
                ..a_datagram(peer, 0, bytes)
            };
            assert!(lane.send(&mesh.net, peer, frame, 0).is_ok());
        }
        // (No task of the line ran yet: this test has one thread, and it did not wait.)
        let asked = [
            MsgClass::Snapshot,
            MsgClass::RealmSnapshot,
            MsgClass::Saga,
            MsgClass::Control,
        ];
        let waits = asked.map(|class| lane.waiting(class));
        let (places, word) = (weight(1_000) + weight(100), weight(500));
        assert_eq!(waits, [places, places, word, 0]);
    }

    /// ★ THE TASK OF A LINK READS ITS LINE (F8-17c). The planet's computer has one word and one picture for the gateway. The word
    /// waits since a moment, the picture stands in QUIC's own queue, and QUIC knows the line. When the gateway has both,
    /// nothing waits.
    #[tokio::test]
    async fn the_task_of_a_link_reads_its_line() {
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let tasks = tokio::runtime::Handle::current();
        let cfg = MeshConfig::new(peer, here, BTreeMap::new(), 0, 0);
        let (mut gateway, at_the_gateway) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let gateway_at = at_the_gateway.local_addr().expect("its address");
        let cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let connection = reach(&mesh.net, peer, gateway_at).await.expect("a link");
        let owed = Owed::default();
        let read = || read_line(&mesh.net, &connection, &owed);
        let line = read();
        assert_eq!((line.queued, line.since), (0, None));
        assert!((line.window > 2_000) & (line.round_trip > Duration::ZERO));
        // (One thread, and no wait until the look: QUIC's own task takes nothing out of its queue in between.)
        let since = Instant::now();
        owed.owe(MsgClass::Saga, MsgId(1));
        owed.waits(MsgClass::Saga, Some(Some(since)));
        send_datagram(&mesh.net, &connection, &a_datagram(peer, 0, 1_000));
        let line = read();
        assert!(
            (1_000..1_100).contains(&line.queued),
            "a picture and its head"
        );
        assert_eq!(line.since, Some(since));
        let comes = async {
            while gateway.drain_inbound().is_empty() {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        };
        let came = tokio::time::timeout(Duration::from_secs(20), comes).await;
        assert!(came.is_ok(), "the gateway has it");
        owed.taken(MsgClass::Saga, None);
        let line = read();
        assert_eq!((line.queued, line.since), (0, None));
    }

    /// ★ THE GAME'S THREAD NEVER ASKS QUIC (F8-17c). QUIC's task holds the lock of a connection while it sends a burst. A flush that
    /// asked a connection waited for it: 40 to 80 ms at one tick in a hundred (RUN). So nothing of the game's side of a peer
    /// names a connection. (This reads the text of this file.)
    #[test]
    fn the_games_side_of_a_peer_names_no_connection() {
        let text = include_str!("peer.rs");
        let from = text.find("\nimpl PeerLane {\n").expect("the game's side");
        let side = &text[from..];
        let side = &side[..side.find("\n}\n").expect("its end")];
        assert!(
            side.contains("pub(super) fn send("),
            "it is the whole of it"
        );
        assert!(!side.contains("connection."), "{side}");
        assert!(!side.contains("quinn::"), "{side}");

        // The same for the whole of the game's side, and the one thing that it asks of a link, its end, is the network's work.
        let text = include_str!("../mesh.rs");
        let part = |from: &str, to: &str| {
            let text = &text[text.find(from).expect("it is there")..];
            text[..text.find(to).expect("its end")].to_owned()
        };
        for side in ["Transport for MeshTransport", "MeshTransport"] {
            let side = part(&format!("\nimpl {side} {{\n"), "\n}\n");
            assert!(!side.contains("connection."), "{side}");
            assert!(!side.contains("quinn::"), "{side}");
        }
        let ends = part("    fn end_link(", "\n    }\n");
        assert!(ends.contains("self.handle.spawn("), "{ends}");
    }

    /// ★ QUIC HOLDS ONE TICK FOR A NODE THAT DOES NOT READ YET (F8-17c). System 7 says one tick of a full gateway, 2.1 MB, and the
    /// gateway's program is busy in that moment. When it reads, each datagram is there.
    ///
    /// The library's own number is 1.25 MB. The oldest ones go then, and nobody says so.
    #[tokio::test]
    async fn quic_holds_one_tick_for_a_node_that_does_not_read_yet() {
        const SAID: u64 = 2_100;
        const LONG: Duration = Duration::from_secs(20);
        let peer = NodeId(2);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        // The gateway's door as each node has it, and nobody behind it who reads.
        let window = DEFAULT_RETRY_BUFFER_MAX_BYTES;
        let mut door = trust.door_config(0, peer).expect("a door");
        let queues = connection_config(DEFAULT_IDLE_TIMEOUT, window).expect("its queues");
        door.transport_config(Arc::new(queues));
        let gateway = quinn::Endpoint::new(
            quinn::EndpointConfig::default(),
            Some(door),
            socket(here, window).expect("its socket"),
            Arc::new(quinn::TokioRuntime),
        );
        let gateway = gateway.expect("an endpoint");
        let gateway_at = gateway.local_addr().expect("its address");
        let cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        let tasks = tokio::runtime::Handle::current();
        let (mesh, control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let comes = async { gateway.accept().await.expect("a dial").await };
        let (heard, said) = tokio::join!(comes, reach(&mesh.net, peer, gateway_at));
        let (heard, said) = (heard.expect("a link"), said.expect("a link"));
        for n in 0..SAID {
            send_datagram(&mesh.net, &said, &a_datagram(peer, n, 1_000));
        }
        assert_eq!(control.stats().datagrams_dropped_send, 0);
        // Each of them arrives, and nobody reads.
        let arrive = async {
            while heard.stats().frame_rx.datagram < SAID {
                tokio::time::sleep(Duration::from_millis(2)).await;
            }
        };
        let arrive = tokio::time::timeout(LONG, arrive).await;
        assert!(arrive.is_ok(), "the line lost some of them");
        let mut here = 0;
        let soon = Duration::from_millis(200);
        while let Ok(Ok(_)) = tokio::time::timeout(soon, heard.read_datagram()).await {
            here += 1;
        }
        assert_eq!(here, SAID, "how many are there when the node reads");
    }

    /// ★ EACH DATAGRAM THAT QUIC PUSHES OUT IS COUNTED (F8-17c). System 7 says two thousand places in one moment, and QUIC's
    /// own queue toward the gateway has room for half of them. The newest ones come, and the counter says how many did not.
    ///
    /// Before, nobody knew of them: QUIC takes the oldest ones out of its full queue and says nothing.
    #[tokio::test]
    async fn each_datagram_that_quic_pushes_out_is_counted() {
        const SAID: u64 = 2_000;
        let peer = NodeId(2);
        let port = std::net::UdpSocket::bind("127.0.0.1:0").expect("a port");
        let gateway_at = port.local_addr().expect("its address");
        drop(port);
        let trust = ClusterTrust::generate("vd-peer-test").expect("trust");
        let here = "127.0.0.1:0".parse().expect("an address");
        let tasks = tokio::runtime::Handle::current();
        let cfg = MeshConfig::new(peer, gateway_at, BTreeMap::new(), 0, 0);
        let (mut gateway, _) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let mut cfg = MeshConfig::new(NodeId(1), here, BTreeMap::new(), 0, 0);
        cfg.reliability.retry_buffer_max_bytes = weight(1 << 20);
        let (mesh, control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let link = reach(&mesh.net, peer, gateway_at).await.expect("a link");
        // (One thread, and no wait in the loop: QUIC's own task takes nothing out of its queue in between.)
        for n in 0..SAID {
            let mut bytes = vec![0; 1_000];
            bytes[..8].copy_from_slice(&n.to_le_bytes());
            let place = OutFrame {
                bytes: bytes.into(),
                ..a_datagram(peer, n, 0)
            };
            send_datagram(&mesh.net, &link, &place);
        }
        let lost = control.stats().datagrams_dropped_send;
        assert!((900..1_000).contains(&lost), "{lost} went out of the queue");
        let mut came = Vec::new();
        let began = Instant::now();
        while (came.len() as u64) < SAID - lost {
            assert!(
                began.elapsed() < Duration::from_secs(20),
                "{} came",
                came.len()
            );
            tokio::time::sleep(Duration::from_millis(5)).await;
            for event in gateway.drain_inbound() {
                if let Inbound::Wire { bytes, .. } = event {
                    let n = bytes[..8].try_into().expect("eight bytes");
                    came.push(u64::from_le_bytes(n));
                }
            }
        }
        came.sort_unstable(); // a datagram has no order
        assert!(came.into_iter().eq(lost..SAID), "the newest ones came");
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
        let cfg = MeshConfig::new(NodeId(1), here, book, 0, 0);
        let tasks = tokio::runtime::Handle::current();
        let (mesh, _control) = spawn_mesh(&tasks, &trust, &cfg, None).expect("a mesh");
        let (datagrams, mut link) = a_link(&mesh.net, peer, 1_000);
        let mut stands = Vec::new();
        for step in 0..3 {
            match step {
                0 => link.owed.owe(MsgClass::Saga, MsgId(4)),
                1 => link.owed.taken(MsgClass::Saga, None),
                _ => {
                    assert!(datagrams.give(a_datagram(peer, 5, 1), 0).is_ok());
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
