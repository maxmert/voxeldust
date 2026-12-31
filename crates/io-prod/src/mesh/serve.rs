//! WHAT COMES IN OVER A CONNECTION (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (a), (b), (e), (f)): the door
//! of a node, the frames that it hears there, and the acknowledgements that go back.
//!
//! One connection speaks for one name. A COMPUTER speaks under its name over one connection after another, and this
//! node remembers for the life of its process what it took from that name, so a frame that comes again is dropped. A
//! CLIENT's memory is as old as its connection, because its connection is its session.
//!
//! **Example.** The planet's computer loses the cable to the star system for a minute and dials it again. The star
//! system drops the messages that it had already and takes the others in their order. A player who loses the line is
//! another case: the gateway's game hears that the session ended, and the next connection of that player starts with
//! nothing.

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{Notify, OnceCell, Semaphore, watch};
use tokio::task::JoinSet;
use vd_core::NodeId;
use vd_sim::io::{Inbound, MsgClass, PeerResetCause};

use super::inbox::{Queued, Room, Speaker};
use super::peer::{CLOSED_PEER_RESTARTED, Owed, ReplyPath, Up, close};
use super::{
    MeshNet, PeerRecv, RecvState, STREAM_KIND_ACK, StreamKind, Verdict, classify_reliable, lock,
    peer_restarted, push_notice, stream_kind,
};
use crate::trust::{LinkRole, dialed_by};
use crate::{
    AckEntry, AckFrame, DatagramFrame, ReliableFrame, read_one_ack_frame, read_one_reliable_frame,
    write_ack_frame,
};

/// The reasons with which this node ends a connection that it hears. The other end reads the text.
const REFUSED_NAME: (u32, &[u8]) = (
    10,
    b"one connection speaks for one name, and not for this one",
);
const REFUSED_FULL: (u32, &[u8]) = (11, b"this node has no room for another client");
const REFUSED_OLDER: (u32, &[u8]) = (12, b"a newer connection of this client is here");
const REFUSED_SILENT: (u32, &[u8]) = (13, b"no word came in time");
const REPLACED: (u32, &[u8]) = (14, b"a newer connection of this client came");

/// A client that this node serves.
pub(super) struct ClientLink {
    /// Its process and the count of the connections that this node took: of two connections of one client the greater
    /// one is the newer one.
    order: (u64, u64),
    connection: quinn::Connection,
    /// Closes when the end of this link stands in the game's queue.
    ended: watch::Receiver<()>,
}

/// End a connection that this node hears, and say why on both sides.
fn refuse(connection: &quinn::Connection, node: NodeId, why: (u32, &[u8])) {
    tracing::warn!(
        node = node.0,
        why = %String::from_utf8_lossy(why.1),
        "this node refused a connection"
    );
    close(connection, why);
}

/// THE DOOR. A connection holds one of the `handshakes` places only until it stands, so no count of served connections
/// stops a node.
pub(super) async fn accept(net: Arc<MeshNet>, handshakes: usize) {
    let places = Arc::new(Semaphore::new(handshakes.max(1)));
    for number in 0.. {
        let Ok(place) = Arc::clone(&places).acquire_owned().await else {
            return;
        };
        let Some(incoming) = net.endpoint.accept().await else {
            return; // the endpoint closed
        };
        let net_of_task = Arc::clone(&net);
        drop(net.handle.spawn(async move {
            // A dial lasts at most one longest step, so its handshake does too.
            let limit = net_of_task.series.max;
            let Ok(Ok(connection)) = tokio::time::timeout(limit, incoming).await else {
                return; // another cluster, another world or another door
            };
            drop(place);
            let role = dialed_by(&connection, net_of_task.world_generation, net_of_task.local);
            match role {
                Some(LinkRole::Node) => {
                    let hearing = Arc::new(Hearing::of_computer(&net_of_task, &connection));
                    Arc::clone(&hearing).hear().await;
                    hearing.ends();
                }
                Some(LinkRole::Client) => serve_client(net_of_task, connection, number).await,
                None => {} // unreachable: the handshake took one of the two tags
            }
        }));
    }
}

/// Serve one connection of a client, from its first word to its last one.
async fn serve_client(net: Arc<MeshNet>, connection: quinn::Connection, number: u64) {
    let (acked, acks) = watch::channel(None);
    let (up, link) = watch::channel(Some(Up {
        number: 0,
        connection: connection.clone(),
        acks,
    }));
    let (gone, ended) = watch::channel(());
    let seat = Seat {
        number,
        path: ReplyPath {
            link,
            owed: Arc::new(Owed::default()),
        },
        ended,
        spoke: AtomicBool::new(false),
    };
    let hearing = Arc::new(Hearing::new(
        &net,
        &connection,
        OnceCell::new(),
        Some(seat),
        Some(acked),
    ));
    let limit = net.series.max;
    tokio::join!(
        Arc::clone(&hearing).hear(),
        // The lanes toward the client end with the connection.
        async {
            let _ = connection.closed().await;
            drop(up);
        },
        hearing.speaks_in_time(limit),
    );
    if let Some(Some(caller)) = hearing.caller.get() {
        net.end_session_of_client(caller.node);
    }
    drop(gone);
}

/// Who speaks over a connection, and what this node took from them.
pub(super) struct Caller {
    node: NodeId,
    book: Arc<Mutex<PeerRecv>>,
}

/// What this node holds of a computer that spoke to it.
pub(super) struct HeardFrom {
    book: Arc<Mutex<PeerRecv>>,
    /// How many of its connections this node hears now. A new link and the one before it stand together for a moment.
    links: u32,
}

impl HeardFrom {
    /// Whether the computer speaks over a connection that stands.
    pub(super) fn is_here(&self) -> bool {
        self.links > 0
    }
}

/// What a client's connection holds until its first word, and for the way back to it.
struct Seat {
    number: u64,
    path: ReplyPath,
    ended: watch::Receiver<()>,
    spoke: AtomicBool,
}

/// One connection that this node hears.
pub(super) struct Hearing {
    net: Arc<MeshNet>,
    connection: quinn::Connection,
    /// Whose rooms its frames need.
    speaker: Speaker,
    /// Its first frame says who speaks. `None` inside: the speaker was refused.
    caller: OnceCell<Option<Caller>>,
    /// A client that dialed this node.
    seat: Option<Seat>,
    /// Where the acknowledgements go that come back over this same connection. Between two computers none does.
    acked: Option<watch::Sender<Option<AckFrame>>>,
    /// The classes that were heard here: each acknowledgement names all of them.
    heard: Mutex<BTreeSet<MsgClass>>,
    /// A frame was heard.
    due: Notify,
}

impl Hearing {
    fn new(
        net: &Arc<MeshNet>,
        connection: &quinn::Connection,
        caller: OnceCell<Option<Caller>>,
        seat: Option<Seat>,
        acked: Option<watch::Sender<Option<AckFrame>>>,
    ) -> Hearing {
        // (The door's tag said it before the first frame: a client sits in a seat.)
        let speaker = match seat {
            Some(_) => net.inbox.a_client(),
            None => Speaker::Computer,
        };
        Hearing {
            net: Arc::clone(net),
            connection: connection.clone(),
            speaker,
            caller,
            seat,
            acked,
            heard: Mutex::new(BTreeSet::new()),
            due: Notify::new(),
        }
    }

    /// A computer of the cluster dialed this node.
    fn of_computer(net: &Arc<MeshNet>, connection: &quinn::Connection) -> Hearing {
        Hearing::new(net, connection, OnceCell::new(), None, None)
    }

    /// This node is a client, and it dialed `gateway`. What it takes there is as old as the connection.
    pub(super) fn of_gateway(
        net: &Arc<MeshNet>,
        connection: &quinn::Connection,
        gateway: NodeId,
        acked: watch::Sender<Option<AckFrame>>,
    ) -> Hearing {
        let caller = Caller {
            node: gateway,
            book: Arc::default(),
        };
        let caller = OnceCell::new_with(Some(Some(caller)));
        Hearing::new(net, connection, caller, None, Some(acked))
    }

    /// Hear the connection to its end. Each frame that arrived is in the game's queue then.
    pub(super) async fn hear(self: Arc<Self>) {
        tokio::join!(self.streams(), self.datagrams(), self.acknowledge());
    }

    /// The connection of a computer ended, behind its last frame. A connection that never said who speaks is no loss.
    fn ends(&self) {
        if let Some(Some(caller)) = self.caller.get() {
            self.net.hears_no_more(caller);
        }
    }

    /// Each stream has its own task, so a slow class holds up no other one.
    async fn streams(self: &Arc<Self>) {
        let mut readers = JoinSet::new();
        loop {
            tokio::select! {
                biased;
                stream = self.connection.accept_uni() => match stream {
                    Ok(stream) => {
                        let _ = readers.spawn(Arc::clone(self).stream(stream));
                    }
                    Err(_) => break,
                },
                Some(_) = readers.join_next() => {}
            }
        }
        while readers.join_next().await.is_some() {}
    }

    async fn stream(self: Arc<Self>, mut stream: quinn::RecvStream) {
        let mut kind = [0u8; 1];
        if stream.read_exact(&mut kind).await.is_err() {
            return;
        }
        match (stream_kind(kind[0]), &self.acked) {
            (Some(StreamKind::Data), _) => self.frames(stream).await,
            (Some(StreamKind::Ack), Some(acked)) => read_ack_stream(stream, acked).await,
            (Some(StreamKind::Ack), None) | (None, _) => {} // nothing of this kind belongs here
        }
    }

    async fn frames(&self, mut stream: quinn::RecvStream) {
        while let Some(frame) = read_one_reliable_frame(&mut stream).await {
            let Some(caller) = self.caller.get_or_init(|| self.meet(&frame)).await else {
                return; // refused, and its connection ends
            };
            if caller.node != frame.from {
                self.refuse(frame.from, REFUSED_NAME);
                return;
            }
            // ★ WAIT FOR ROOM: this is the back-pressure. While this task waits it does not read its stream, so QUIC
            // slows the sender of this class and of no other one. No lock is held here.
            let bytes = frame.bytes.len();
            let room = self.net.inbox.room(&self.speaker, frame.class, bytes);
            let Some(room) = room.await else {
                return;
            };
            deliver(room, &self.net, caller, &frame);
            let _ = lock(&self.heard).insert(frame.class);
            self.due.notify_one();
        }
    }

    /// The first frame says who speaks here.
    async fn meet(&self, frame: &ReliableFrame) -> Option<Caller> {
        let node = frame.from;
        if let Some(seat) = &self.seat {
            return self.take_seat(seat, node, frame.incarnation).await;
        }
        if node == self.net.local {
            self.refuse(node, REFUSED_NAME);
            return None;
        }
        let book = self.net.book_of(node); // from now on no client takes this name
        self.net.refuse_a_client_named(node);
        Some(Caller { node, book })
    }

    /// ★ A CLIENT COMES IN (§3.118 item 3 (e)). It is refused where its name is a computer's, where a newer connection
    /// of the same client is here, and where the table is full. An older connection of the same client ends first, and
    /// its end stands in the game's queue before the first word of the new one.
    async fn take_seat(&self, seat: &Seat, node: NodeId, process: u64) -> Option<Caller> {
        seat.spoke.store(true, Ordering::Relaxed);
        let order = (process, seat.number);
        loop {
            let held = {
                let mut clients = lock(&self.net.clients);
                let held = clients
                    .get(&node)
                    .map(|c| (c.order, c.connection.clone(), c.ended.clone()));
                let a_computer = self.net.is_a_computer(node);
                let refused = match &held {
                    _ if a_computer => Some(REFUSED_NAME),
                    Some((newer, _, _)) if *newer > order => Some(REFUSED_OLDER),
                    Some(_) => None,
                    None => (clients.len() >= self.net.clients_max).then_some(REFUSED_FULL),
                };
                if let Some(why) = refused {
                    let refused = &self.net.stats.client_links_refused;
                    refused.fetch_add(1, Ordering::Relaxed);
                    self.refuse(node, why);
                    return None;
                }
                let Some(held) = held else {
                    let link = ClientLink {
                        order,
                        connection: self.connection.clone(),
                        ended: seat.ended.clone(),
                    };
                    let _ = clients.insert(node, link);
                    let came = Queued::ClientUp(node, seat.path.clone());
                    self.net.inbox.link(came);
                    return Some(Caller {
                        node,
                        book: Arc::default(),
                    });
                };
                held
            };
            let (_, connection, mut ended) = held;
            close(&connection, REPLACED);
            self.net
                .stats
                .client_links_replaced
                .fetch_add(1, Ordering::Relaxed);
            while ended.changed().await.is_ok() {}
        }
    }

    fn refuse(&self, node: NodeId, why: (u32, &[u8])) {
        refuse(&self.connection, node, why);
    }

    /// A client that says nothing holds nothing: its connection ends.
    async fn speaks_in_time(&self, limit: Duration) {
        tokio::select! {
            _ = self.connection.closed() => return,
            () = tokio::time::sleep(limit) => {}
        }
        let spoke = self
            .seat
            .as_ref()
            .is_some_and(|seat| seat.spoke.load(Ordering::Relaxed));
        if !spoke {
            close(&self.connection, REFUSED_SILENT);
        }
    }

    /// Between two computers a datagram stands for itself. A client's name counts only after its first frame was taken.
    async fn datagrams(&self) {
        while let Ok(datagram) = self.connection.read_datagram().await {
            // A malformed one is dropped: a carrier of the newest state tolerates a loss.
            let Ok(frame) = postcard::from_bytes::<DatagramFrame>(&datagram) else {
                continue;
            };
            let known = match self.caller.get() {
                Some(caller) => caller.as_ref().is_some_and(|c| c.node == frame.from),
                None => self.seat.is_none(),
            };
            if !known {
                self.net
                    .stats
                    .datagrams_dropped_no_link
                    .fetch_add(1, Ordering::Relaxed);
                continue;
            }
            let gone = self
                .net
                .inbox
                .datagram(&self.speaker, frame.from, frame.class, frame.bytes);
            self.net
                .stats
                .inbound_dropped_unreliable
                .fetch_add(gone, Ordering::Relaxed);
        }
    }

    /// The acknowledgements of what was heard here go back over this same connection, on one stream. Each one names the
    /// newest frame of each class, so the newest one is enough. Each frame wakes this task, so it needs no clock.
    async fn acknowledge(&self) {
        let mut stream: Option<quinn::SendStream> = None;
        let mut said: Vec<AckEntry> = Vec::new();
        loop {
            // The write stands outside this select: a write that is cut in its middle breaks the stream for good.
            tokio::select! {
                biased;
                _ = self.connection.closed() => return,
                () = self.due.notified() => {}
            }
            let entries = self.newest();
            if entries == said {
                continue;
            }
            let frame = AckFrame {
                entries: entries.clone(),
            };
            if self.write_acks(&mut stream, &frame).await.is_err() {
                return; // the connection is gone
            }
            said = entries;
        }
    }

    /// The newest frame that this node took of each class that was heard here. The two locks are never held together.
    fn newest(&self) -> Vec<AckEntry> {
        let Some(Some(caller)) = self.caller.get() else {
            return Vec::new();
        };
        let heard: Vec<MsgClass> = lock(&self.heard).iter().copied().collect();
        let book = lock(&caller.book);
        let of = |class: MsgClass| {
            book.classes.get(&class).map(|state| AckEntry {
                class,
                incarnation: state.incarnation,
                epoch: state.epoch,
                ack_through: state.hw,
            })
        };
        heard.into_iter().filter_map(of).collect()
    }

    async fn write_acks(
        &self,
        stream: &mut Option<quinn::SendStream>,
        frame: &AckFrame,
    ) -> Result<(), ()> {
        let stream = match stream {
            Some(stream) => stream,
            None => {
                let mut opened = self.connection.open_uni().await.map_err(|_| ())?;
                opened.write_all(&[STREAM_KIND_ACK]).await.map_err(|_| ())?;
                stream.insert(opened)
            }
        };
        write_ack_frame(stream, frame).await
    }
}

/// The acknowledgements that a computer sends back over the connection that this node dialed. Nothing else comes there.
pub(super) async fn read_acks(
    connection: quinn::Connection,
    acked: watch::Sender<Option<AckFrame>>,
) {
    while let Ok(mut stream) = connection.accept_uni().await {
        let mut kind = [0u8; 1];
        let read = stream.read_exact(&mut kind).await;
        if read.is_ok() && stream_kind(kind[0]) == Some(StreamKind::Ack) {
            read_ack_stream(stream, &acked).await;
        }
    }
}

async fn read_ack_stream(mut stream: quinn::RecvStream, acked: &watch::Sender<Option<AckFrame>>) {
    while let Some(ack) = read_one_ack_frame(&mut stream).await {
        let _ = acked.send_replace(Some(ack));
    }
}

/// Take one frame, or count why it is dropped. Its room among the words of the game was taken before, so the frame cannot be
/// lost behind the lock, and nothing waits under it.
fn deliver(room: Room, net: &MeshNet, caller: &Caller, frame: &ReliableFrame) {
    let mut book = lock(&caller.book);
    // ★ THE COMPUTER RESTARTED: a new process speaks under this name. The game hears it once, before the first frame of
    // the new process: the notice goes first, and `drain_inbound` keeps that order. This node's own link still leads to
    // the old process, so it ends now and not after a silence.
    if peer_restarted(&mut book.incarnation, frame.incarnation) {
        net.end_link(frame.from, CLOSED_PEER_RESTARTED);
        push_notice(
            net,
            Inbound::PeerReset {
                node: frame.from,
                cause: PeerResetCause::Reincarnated,
            },
        );
    }
    let state = book.classes.entry(frame.class).or_insert(RecvState {
        incarnation: frame.incarnation,
        epoch: frame.epoch,
        hw: 0,
        primed: false,
    });
    let dropped = match classify_reliable(state, frame.incarnation, frame.epoch, frame.seq) {
        Verdict::Accept | Verdict::Reset => {
            let word = Inbound::Wire {
                from: frame.from,
                class: frame.class,
                bytes: vd_sim::io::bytes(frame.bytes.clone()),
            };
            net.inbox.frame(room, word);
            return;
        }
        Verdict::StaleIncarnation => &net.stats.stale_incarnation_drop,
        Verdict::StaleEpoch => &net.stats.stale_epoch_drop,
        Verdict::Dedup => &net.stats.dedup_drop,
        Verdict::Gap => {
            tracing::warn!(
                from = frame.from.0,
                seq = frame.seq,
                "reliable contiguity GAP (seq > hw+1) — MUST-BE-0 alert"
            );
            &net.stats.gap_drop
        }
    };
    dropped.fetch_add(1, Ordering::Relaxed);
}

impl MeshNet {
    /// The computer `node` speaks over one more connection: what this node took from it. It is as old as this process,
    /// so a frame that comes again over a later connection finds it here.
    fn book_of(&self, node: NodeId) -> Arc<Mutex<PeerRecv>> {
        let mut books = lock(&self.books);
        let heard = books.entry(node).or_insert_with(|| HeardFrom {
            book: Arc::default(),
            links: 0,
        });
        heard.links += 1;
        Arc::clone(&heard.book)
    }

    /// One connection of a computer ended, and the game hears that a link with it is lost. Where the computer was
    /// forgotten since, this is no news: the memory that this connection held is no longer the one of its name.
    fn hears_no_more(&self, caller: &Caller) {
        let mut books = lock(&self.books);
        let heard = books.get_mut(&caller.node);
        let Some(heard) = heard.filter(|heard| Arc::ptr_eq(&heard.book, &caller.book)) else {
            return;
        };
        heard.links -= 1;
        drop(books);
        self.lose(caller.node);
    }

    /// `node` is a computer of the cluster: this node heard its first word or its address. So no client speaks under
    /// that name. A client that took it before goes, and what this node says under the name goes to the computer.
    pub(super) fn refuse_a_client_named(&self, node: NodeId) {
        if let Some(client) = lock(&self.clients).get(&node) {
            let refused = &self.stats.client_links_refused;
            refused.fetch_add(1, Ordering::Relaxed);
            refuse(&client.connection, node, REFUSED_NAME);
        }
    }

    /// The end of a client's link. The table gives the place back in the moment in which the word of the end stands in
    /// the game's queue, so the next connection of the same client stands behind it.
    fn end_session_of_client(&self, client: NodeId) {
        let mut clients = lock(&self.clients);
        self.inbox.end_session(client, None);
        let _ = clients.remove(&client);
    }
}
