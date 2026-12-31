//! WHAT CAME FOR THE GAME AND THE GAME DID NOT READ YET (F8-17c, ruling PH86; the step 1 plan's §3.129). The game reads
//! all of it once a tick, so a room fills only while a tick is late.
//!
//! ★ EACH ROOM IS BOUNDED BY ITS BYTES, NEVER BY THE NUMBER OF WORDS. What a full room does depends on who may lose what,
//! so there is a room for each case:
//!
//! - A RELIABLE WORD waits at its sender. The task that reads a stream holds one frame until there is room for it, and
//!   meanwhile it reads nothing more. So QUIC slows the sender of that class and of no other one, and nothing is ever
//!   lost. MEASURED before this rule: one reliable frame that a full queue dropped during the gateway's
//!   boot left a hole that nothing filled again, and no player could enter the world. The ground's tiles have a room of
//!   their own, so a landing never makes the word of a session wait.
//! - OF THE DATAGRAMS THE NEWEST COUNT: the next tick's position beats a resend of the last one's. One computer holds a
//!   quarter of this room at most, so whoever says too much loses its own older ones. Where all of them together say too
//!   much, the oldest ones of everybody go until half of the room is free.
//! - A NOTICE is this node telling itself something (a peer cannot be reached, a frame was refused). It neither waits nor
//!   goes: a wait would stall this node against itself, and a loss would strand a hand-over. Its room has no bound (F8-15a,
//!   ruling PH83): a computer whose own cable is cut tells itself so about each of its peers in one tick, and a big cluster
//!   has ten thousand of them. Time bounds it: a peer that stays away gives one notice in each longest step of the redial
//!   series.
//!
//! ★ THE CLIENTS HAVE ROOMS OF THEIR OWN, one for their words and one for their datagrams. Anybody can run a client, and some
//! of them are broken or want to do harm. So no number of them takes the room of a word that a computer of the cluster says.
//! One client holds a small part of each of these rooms ([`A_CLIENTS_PART`]). And a frame of a client weighs a KiB at least
//! ([`A_CLIENTS_FRAME`]), because it costs the game's thread a look, whatever it says. So one client gives the game 64 words
//! and 64 datagrams in one tick at most, and all clients together 16 384 of each. Where the clients together say too much, each
//! one keeps the same share, so a thousand broken ones take no newest input of a player away.
//!
//! **Example.** The gateway's tick is late by half a second. System 7 goes on saying its levels, and twenty broken clients
//! send forty megabytes. Their own older words go, and nobody else's. Before, all datagrams stood in one queue of 2 048
//! places and the oldest went, so one such client took System 7 out of every player's picture.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};
use vd_core::NodeId;
use vd_sim::io::{Bytes, Inbound, MsgClass};

use super::link::Pace;
use super::peer::ReplyPath;
use super::{lock, weight};

/// One entry of the queue of the words. A client's coming and the end of a link stand in the same queue as the frames, so
/// the game hears each of them in its place: a client before its first word, an end behind the last one.
pub(super) enum Queued {
    Frame(Inbound),
    /// A client is here, and this is the way back to it.
    ClientUp(NodeId, ReplyPath),
    /// The session with this peer ended. A peer that this node dialed itself is dialed again at this pace.
    LinkDown(NodeId, Option<Pace>),
}

/// Who says a frame, and so whose rooms it needs.
pub(super) enum Speaker {
    /// A computer of the cluster.
    Computer,
    /// A client, with the room for its own words ([`Inbox::a_client`]).
    Client(Arc<Semaphore>),
}

/// The room of one frame. It is free again when this value goes: when the game has the frame, or where the frame was
/// taken before.
pub(super) struct Room {
    _of_all: OwnedSemaphorePermit,
    /// A client's frame has its place in the part of this client too.
    _of_one: Option<OwnedSemaphorePermit>,
}

struct Entry {
    queued: Queued,
    /// None for a word about a link: each connection has two of them at most.
    _room: Option<Room>,
}

/// The rooms of one node.
pub(super) struct Inbox {
    words: mpsc::UnboundedSender<Entry>,
    came: Mutex<mpsc::UnboundedReceiver<Entry>>,
    of_computers: Rooms,
    of_clients: Rooms,
    /// The computers alone say tiles.
    room_of_tiles: Arc<Semaphore>,
    /// What each room holds at most, in bytes.
    most: usize,
    notices: Mutex<Vec<Inbound>>,
}

/// The rooms for the computers of the cluster, or for the clients.
struct Rooms {
    words: Arc<Semaphore>,
    datagrams: Mutex<Datagrams>,
    /// What a frame weighs here at least.
    least: usize,
}

impl Rooms {
    /// Two rooms of `most` bytes. One speaker holds one part of `parts` of the datagrams' room at most. Where a `share` is
    /// given, a full room leaves each speaker the same share and so many bytes at least.
    fn new(most: usize, parts: usize, least: usize, share: Option<usize>) -> Rooms {
        Rooms {
            words: Arc::new(Semaphore::new(most)),
            datagrams: Mutex::new(Datagrams::new(most, most / parts, share)),
            least,
        }
    }

    fn weighs(&self, bytes: usize) -> usize {
        weight(bytes).max(self.least)
    }
}

/// Room for `weight` bytes in a room of `most`. What is heavier than the whole room waits for the whole room. `None`: the
/// room is closed, and nobody closes one: a node that ends takes its tasks with it.
async fn take(room: &Arc<Semaphore>, weight: usize, most: usize) -> Option<OwnedSemaphorePermit> {
    let weight = u32::try_from(weight.min(most)).unwrap_or(u32::MAX);
    let room = Arc::clone(room).acquire_many_owned(weight);
    room.await.ok()
}

impl Inbox {
    /// Each room has `most` bytes: those for the words and for the datagrams of the computers, the same two for the clients,
    /// and the one for the ground's tiles.
    pub(super) fn new(most: u32) -> Inbox {
        let (words, came) = mpsc::unbounded_channel();
        let most = most as usize;
        Inbox {
            words,
            came: Mutex::new(came),
            of_computers: Rooms::new(most, A_COMPUTERS_PART, 0, None),
            of_clients: Rooms::new(most, A_CLIENTS_PART, A_CLIENTS_FRAME, Some(A_CLIENTS_FRAME)),
            room_of_tiles: Arc::new(Semaphore::new(most)),
            most,
            notices: Mutex::default(),
        }
    }

    /// One more client, with the room for its own words.
    pub(super) fn a_client(&self) -> Speaker {
        Speaker::Client(Arc::new(Semaphore::new(self.most / A_CLIENTS_PART)))
    }

    fn rooms_of(&self, speaker: &Speaker) -> &Rooms {
        match speaker {
            Speaker::Computer => &self.of_computers,
            Speaker::Client(_) => &self.of_clients,
        }
    }

    /// ★ WAIT FOR ROOM for a frame of `class` with so many bytes: this is the back-pressure. A client's frame waits for the
    /// part of this client first, so a client that says too much waits for itself. Then who came first is served first,
    /// whoever it is. `None`: the room is closed ([`take`]).
    pub(super) async fn room(
        &self,
        speaker: &Speaker,
        class: MsgClass,
        bytes: usize,
    ) -> Option<Room> {
        let rooms = self.rooms_of(speaker);
        let weight = rooms.weighs(bytes);
        let (room, of_one) = match (speaker, class) {
            (Speaker::Client(own), _) => {
                let own = take(own, weight, self.most / A_CLIENTS_PART).await?;
                (&rooms.words, Some(own))
            }
            (Speaker::Computer, MsgClass::Bulk) => (&self.room_of_tiles, None),
            (Speaker::Computer, _) => (&rooms.words, None),
        };
        Some(Room {
            _of_all: take(room, weight, self.most).await?,
            _of_one: of_one,
        })
    }

    /// One frame, in the room that was taken for it.
    pub(super) fn frame(&self, room: Room, frame: Inbound) {
        self.push(Queued::Frame(frame), Some(room));
    }

    /// One word about a link, in its place among the frames.
    pub(super) fn link(&self, queued: Queued) {
        self.push(queued, None);
    }

    fn push(&self, queued: Queued, room: Option<Room>) {
        let entry = Entry {
            queued,
            _room: room,
        };
        let _ = self.words.send(entry); // the other end stands beside this one
    }

    /// One datagram of `from`. How many older ones went for it.
    pub(super) fn datagram(
        &self,
        speaker: &Speaker,
        from: NodeId,
        class: MsgClass,
        bytes: Vec<u8>,
    ) -> u64 {
        let rooms = self.rooms_of(speaker);
        let weight = rooms.weighs(bytes.len());
        let bytes = vd_sim::io::bytes(bytes);
        lock(&rooms.datagrams).push(from, class, bytes, weight)
    }

    /// This node's own notice to itself.
    pub(super) fn notice(&self, event: Inbound) {
        lock(&self.notices).push(event);
    }

    /// The end of a session with `peer`, for the game: no datagram of it stays, and one word stands behind its last frame.
    pub(super) fn end_session(&self, peer: NodeId, pace: Option<Pace>) {
        // (The peer is a client of this node, or the gateway of this client.)
        lock(&self.of_clients.datagrams).forget(peer);
        lock(&self.of_computers.datagrams).forget(peer);
        self.link(Queued::LinkDown(peer, pace));
    }

    /// ★ WHAT IS HERE NOW, for the game: this node's own notices, then the words, then the datagrams. The notices go first,
    /// because "this peer cannot be reached" changes how the tick reads everything behind it. The datagrams go last,
    /// because only they can be replaced by the next tick.
    ///
    /// A notice goes into its room before the frame that it belongs to goes into the queue: the word that a computer
    /// restarted stands before the first frame of its new process. So the words that are here are counted BEFORE the notices
    /// are read, and only so many are taken. A word that comes in the meantime waits for the next tick, because its notice
    /// can have come in the meantime too.
    pub(super) fn read(&self, mut hear: impl FnMut(Queued) -> Option<Inbound>) -> Vec<Inbound> {
        let mut came = lock(&self.came);
        let here = came.len();
        let mut out = std::mem::take(&mut *lock(&self.notices));
        for _ in 0..here {
            let Ok(entry) = came.try_recv() else {
                break;
            };
            out.extend(hear(entry.queued));
        }
        drop(came);
        for rooms in [&self.of_computers, &self.of_clients] {
            let datagrams = lock(&rooms.datagrams).read(); // the lock is free again behind this line
            out.extend(datagrams);
        }
        out
    }
}

/// The most that one computer holds of the room of the computers' datagrams: one part of so many. A quarter is one whole
/// tick of a star system whose pilots fill a gateway.
const A_COMPUTERS_PART: usize = 4;
/// The most that one client holds of a room of the clients: one part of so many, 64 KiB in the shipped rooms. A client says
/// twenty inputs a second and a word now and then, so its inputs of three seconds have their place.
const A_CLIENTS_PART: usize = 256;
/// What a frame of a client weighs at least, in bytes. An empty word costs the game's thread as much as a full one.
const A_CLIENTS_FRAME: usize = 1_024;

/// The datagrams of each peer, in the order in which they came.
///
/// ★ WHO LOSES WHERE THERE IS NO ROOM. (1) ONE PEER HOLDS ITS PART OF THE ROOM AT MOST ([`A_COMPUTERS_PART`],
/// [`A_CLIENTS_PART`]). Where it says more, its own oldest ones go, so a program that says too much takes no word of anybody
/// else away. (2) WHERE ALL OF THEM TOGETHER PASS THE BOUND, HALF OF THE ROOM IS MADE FREE. Of the COMPUTERS the oldest ones
/// go, whoever said them. A star system says a thousand times as much as a ship, and that is no fault of it. So the newest
/// level of the star system stays whole, and so does the newest word of each ship. Of the CLIENTS each one keeps its newest
/// ones, and all of them the same share. Each client has the same few things to say, so who says more is broken.
///
/// (REFUSED: an equal share for each computer. A gateway that is full hears four thousand ships. Each share would be four
/// kilobytes, and no level of a star system is whole in them. REFUSED for the clients: the oldest ones of all go. Three
/// hundred broken clients say so much behind the input of a player that it is always among the oldest.)
struct Datagrams {
    of: BTreeMap<NodeId, OfPeer>,
    /// What all of them weigh together, the most that they may, and the most that one peer may.
    bytes: usize,
    most: usize,
    most_of_one: usize,
    /// What each peer keeps at least of a full room, where all of them have the same share of it.
    share: Option<usize>,
    /// The number of the next one. All peers' datagrams are counted together.
    next: u64,
}

#[derive(Default)]
struct OfPeer {
    came: VecDeque<Came>,
    bytes: usize,
}

struct Came {
    number: u64,
    class: MsgClass,
    bytes: Bytes,
    weight: usize,
}

impl OfPeer {
    /// Each one before the number `from` goes, and of the others the oldest ones until `most` bytes are left. How many
    /// went, and what they weigh.
    fn keep(&mut self, from: u64, most: usize) -> (u64, usize) {
        let (mut count, before) = (0, self.bytes);
        let goes = |oldest: &Came, bytes: usize| (oldest.number < from) | (bytes > most);
        while self
            .came
            .front()
            .is_some_and(|oldest| goes(oldest, self.bytes))
        {
            let oldest = self.came.pop_front();
            self.bytes -= oldest.map_or(0, |oldest| oldest.weight);
            count += 1;
        }
        (count, before - self.bytes)
    }
}

impl Datagrams {
    fn new(most: usize, most_of_one: usize, share: Option<usize>) -> Datagrams {
        Datagrams {
            of: BTreeMap::new(),
            bytes: 0,
            most,
            most_of_one,
            share,
            next: 0,
        }
    }

    /// One more of `from`. How many older ones went for it.
    fn push(&mut self, from: NodeId, class: MsgClass, bytes: Bytes, weight: usize) -> u64 {
        let number = self.next;
        self.next += 1;
        self.bytes += weight;
        let of = self.of.entry(from).or_default();
        of.bytes += weight;
        of.came.push_back(Came {
            number,
            class,
            bytes,
            weight,
        });
        let (mut gone, weight) = of.keep(0, self.most_of_one);
        self.bytes -= weight;
        if self.bytes > self.most {
            gone += self.makes_room();
        }
        gone
    }

    /// Half of the room is free behind it. How many went.
    fn makes_room(&mut self) -> u64 {
        let half = self.most / 2;
        let mut gone = 0;
        if let Some(least) = self.share {
            let share = half / self.of.len();
            gone += self.keep(0, share.max(least));
        }
        if self.bytes > half {
            let from = self.first_of_the_newest(half);
            gone += self.keep(from, usize::MAX);
        }
        gone
    }

    /// The same for each peer: its datagrams before the number `from` go, and then its oldest ones until `most` bytes are left.
    fn keep(&mut self, from: u64, most: usize) -> u64 {
        let mut gone = 0;
        for of in self.of.values_mut() {
            let (count, weight) = of.keep(from, most);
            self.bytes -= weight;
            gone += count;
        }
        gone
    }

    /// The number from which on all of them together weigh `most` bytes at most. (The numbers of what went already are no
    /// part of it. Counted too, one computer that says too much would take the words of all others away.)
    fn first_of_the_newest(&self, most: usize) -> u64 {
        let came = self.of.values().flat_map(|of| &of.came);
        let mut here: Vec<(u64, usize)> = came.map(|came| (came.number, came.weight)).collect();
        here.sort_unstable_by_key(|(number, _)| std::cmp::Reverse(*number));
        let mut together = 0;
        for (number, weight) in here {
            together += weight;
            if together > most {
                return number + 1;
            }
        }
        0
    }

    fn forget(&mut self, peer: NodeId) {
        let of = self.of.remove(&peer);
        self.bytes -= of.map_or(0, |of| of.bytes);
    }

    /// All of them, of one peer after the other.
    fn read(&mut self) -> impl Iterator<Item = Inbound> + use<> {
        self.bytes = 0;
        let of = std::mem::take(&mut self.of);
        of.into_iter().flat_map(|(from, of)| {
            let event = move |Came { class, bytes, .. }| Inbound::Wire { from, class, bytes };
            of.came.into_iter().map(event)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;

    const SYSTEM: NodeId = NodeId(7);
    const SHIP: NodeId = NodeId(9);
    const PLAYER: NodeId = NodeId(100);

    /// The payload that makes a frame weigh so much.
    fn bytes(weight: usize, n: usize) -> Vec<u8> {
        let mut bytes = vec![0; weight - super::weight(0)];
        bytes[..8].copy_from_slice(&(n as u64).to_le_bytes());
        bytes
    }

    /// A computer says one datagram.
    fn says(inbox: &Inbox, from: NodeId, weight: usize, n: usize) -> u64 {
        let class = MsgClass::RealmSnapshot;
        inbox.datagram(&Speaker::Computer, from, class, bytes(weight, n))
    }

    /// A client says one.
    fn a_client_says(inbox: &Inbox, from: NodeId, weight: usize, n: usize) -> u64 {
        let bytes = bytes(weight, n);
        inbox.datagram(&inbox.a_client(), from, MsgClass::Input, bytes)
    }

    /// Whether this word has its room now. It gives it back.
    async fn has_room(inbox: &Inbox, speaker: &Speaker, class: MsgClass, bytes: usize) -> bool {
        let room = inbox.room(speaker, class, bytes);
        tokio::time::timeout(Duration::from_millis(50), room)
            .await
            .is_ok_and(|room| room.is_some())
    }

    /// The number that [`bytes`] wrote into a payload.
    fn number(bytes: &[u8]) -> u64 {
        let n = bytes[..8].try_into().expect("eight bytes");
        u64::from_le_bytes(n)
    }

    /// The numbers of what the game reads, each with its peer.
    fn reads(inbox: &Inbox) -> Vec<(NodeId, u64)> {
        let events = inbox.read(|queued| match queued {
            Queued::Frame(frame) => Some(frame),
            Queued::ClientUp(..) | Queued::LinkDown(..) => None,
        });
        let numbered = |event: Inbound| {
            let Inbound::Wire { from, bytes, .. } = event else {
                panic!("a frame, and not {event:?}");
            };
            (from, number(&bytes))
        };
        events.into_iter().map(numbered).collect()
    }

    fn of(who: NodeId, numbers: std::ops::Range<u64>) -> Vec<(NodeId, u64)> {
        numbers.map(|n| (who, n)).collect()
    }

    /// ★ G-LINE 2, THE ROOM ITSELF: A NODE THAT SAYS TOO MUCH LOSES ITS OWN WORDS ALONE. The room holds forty thousand bytes.
    /// System 7 says three datagrams of a thousand, and a ship says thirty. The ship holds a quarter of the room at most, so
    /// from its eleventh one on each new one takes its oldest one away. What System 7 said stays.
    #[test]
    fn a_peer_that_says_too_much_loses_its_own_oldest_words_alone() {
        let inbox = Inbox::new(40_000);
        assert!((0..3).all(|n| says(&inbox, SYSTEM, 1_000, n) == 0));
        let gone: Vec<u64> = (0..30).map(|n| says(&inbox, SHIP, 1_000, n)).collect();
        assert_eq!(gone, [vec![0; 10], vec![1; 20]].concat());
        let here = reads(&inbox);
        assert_eq!(here, [of(SYSTEM, 0..3), of(SHIP, 20..30)].concat());
        // The game read all of it, so the whole room is there again.
        assert_eq!(reads(&inbox), []);
        let gone: Vec<u64> = (0..11).map(|n| says(&inbox, SHIP, 1_000, n)).collect();
        assert_eq!(gone, [vec![0; 10], vec![1]].concat());
    }

    /// ★ G-LINE 6: BEHIND A HANG THE NEWEST LEVEL OF EACH PEER IS WHOLE. The game of a gateway stands still for twenty ticks. In
    /// each of them System 7 says a level of a hundred datagrams, and each of a hundred ships says one. The room has place for
    /// five ticks of them. Whenever the game wakes up, the newest is there: the whole last level of System 7, and the last word
    /// of each ship. The room never passes its bound, and it counts each one that goes.
    ///
    /// **Example.** A gateway with a thousand pilots hangs for a second. In its next tick each pilot sees System 7 as it is now.
    /// With an equal share for each peer System 7 would have the room of ten datagrams, and no level of it would be whole.
    #[test]
    fn behind_a_hang_the_newest_level_of_each_peer_is_whole() {
        let inbox = Inbox::new(1_000_000);
        let ships = || (0..100).map(|k| NodeId(1_000 + k));
        let mut gone = 0;
        for tick in 0..20 {
            gone += (0..100)
                .map(|n| says(&inbox, SYSTEM, 1_000, 100 * tick + n))
                .sum::<u64>();
            gone += ships()
                .map(|ship| says(&inbox, ship, 1_000, tick))
                .sum::<u64>();
            let datagrams = lock(&inbox.of_computers.datagrams);
            assert!(datagrams.bytes <= datagrams.most);
            let came = datagrams.of.values().flat_map(|of| &of.came);
            let together: usize = came.map(|came| weight(came.bytes.len())).sum();
            assert_eq!(datagrams.bytes, together, "one count of the room");
            assert!((tick < 3) | (together >= 500_000), "half of it is in use");
            let here = |who: NodeId| -> Vec<u64> {
                let came = datagrams.of[&who].came.iter();
                came.map(|came| number(&came.bytes)).collect()
            };
            let level: Vec<u64> = (0..100).map(|n| (100 * tick + n) as u64).collect();
            assert!(here(SYSTEM).ends_with(&level), "tick {tick}");
            assert!(ships().all(|ship| here(ship).last() == Some(&(tick as u64))));
        }
        let here = reads(&inbox).len() as u64;
        assert_eq!(gone + here, 20 * 200, "each one is here or counted");
    }

    /// ★ G-LINE 6, WHAT WENT ALREADY DOES NOT COUNT (F8-17c, the reader's C6; written before its run). The room holds a hundred
    /// datagrams. Eight ships say eight each. One computer says a thousand, and it holds the newest 25 of them, its quarter.
    /// Then System 7 says a level of twelve, and the room is full. The oldest half goes: of each ship the newest word is there,
    /// and the level is whole.
    ///
    /// Before, half of the NUMBERS went. The loud computer had used up a thousand of them, so all words of the ships were in the
    /// older half, and it lost nothing.
    #[test]
    fn who_says_too_much_takes_no_newest_word_of_a_ship_away() {
        const LOUD: NodeId = NodeId(3);
        let inbox = Inbox::new(100_000);
        let ships = || (0..8).map(|k| NodeId(1_000 + k));
        for n in 0..8 {
            ships().for_each(|ship| assert_eq!(says(&inbox, ship, 1_000, n), 0));
        }
        let gone: u64 = (0..1_000).map(|n| says(&inbox, LOUD, 1_000, n)).sum();
        assert_eq!(gone, 975);
        let gone: u64 = (0..12).map(|n| says(&inbox, SYSTEM, 1_000, n)).sum();
        assert_eq!(gone, 51, "half of the room is free");
        let here = reads(&inbox);
        let whole = [of(LOUD, 975..1_000), of(SYSTEM, 0..12)].concat();
        assert!(whole.iter().all(|word| here.contains(word)), "{here:?}");
        assert!(ships().all(|ship| here.contains(&(ship, 7))), "{here:?}");
    }

    /// ★ G-LINE 12 (F8-17c; written before its run): NO NUMBER OF CLIENTS TAKES A WORD OF A COMPUTER OR THE NEWEST INPUT OF A PLAYER
    /// AWAY. The game of a gateway stands still. System 7 says a level of a thousand datagrams, and Ann says one input. Then
    /// broken clients say a thousand datagrams each. The level is whole, and Ann's input is there.
    ///
    /// A hundred of them have room beside each other, 64 KiB each. A thousand of them have not, so each one keeps the same share, its
    /// newest eight at least. A client that says empty ones holds no more of them than one that says full ones. Each one that went is
    /// counted.
    ///
    /// **Example.** Before, the clients stood in one room with System 7, and each held a quarter of it at most. Five broken
    /// clients pushed System 7 out of the pictures of each player of the gateway.
    #[test]
    fn no_number_of_clients_takes_a_word_of_a_computer_or_a_newest_input_away() {
        for (clients, keeps) in [(100, 64), (1_000, 8)] {
            let inbox = Inbox::new(16 << 20);
            for n in 0..1_000 {
                assert_eq!(says(&inbox, SYSTEM, 1_000, n), 0);
            }
            assert_eq!(a_client_says(&inbox, PLAYER, 100, 7), 0);
            let broken = || (0..clients).map(|k| NodeId(200 + k));
            let mut gone = 0;
            for n in 0..100 {
                for client in broken() {
                    let weight = if client.0 % 2 == 0 { 1_024 } else { 72 };
                    gone += a_client_says(&inbox, client, weight, n);
                }
            }
            let here = reads(&inbox);
            assert_eq!(here[..1_000], of(SYSTEM, 0..1_000));
            assert_eq!(here[1_000], (PLAYER, 7));
            let theirs = &here[1_001..];
            assert_eq!(gone + theirs.len() as u64, 100 * clients);
            for client in broken() {
                let its = theirs.iter().filter(|(who, _)| *who == client);
                let its: Vec<u64> = its.map(|(_, n)| *n).collect();
                assert!((keeps..=64).contains(&its.len()), "{client:?}: {its:?}");
                assert!(its.iter().copied().eq(100 - its.len() as u64..100));
            }
        }
    }

    /// ★ G-LINE 12, THE WORDS: THE CLIENTS FILL THEIR OWN ROOM ALONE, AND ONE CLIENT FILLS ITS OWN PART ALONE. A broken client says
    /// one empty word after another. Sixty-four of them have room, and the next one waits. Ann's word does not. Then more
    /// broken clients fill the whole room of the clients, so Ann's next word waits for the game. A word of System 7 and a
    /// tile of the ground have their room at once.
    #[tokio::test]
    async fn the_clients_fill_their_own_room_alone() {
        const WORD: MsgClass = MsgClass::Control;
        let inbox = Inbox::new(16 << 20);
        let ann = inbox.a_client();
        let mut held = Vec::new();
        for client in 0..256 {
            let broken = inbox.a_client();
            assert!(has_room(&inbox, &ann, WORD, 0).await, "client {client}");
            for _ in 0..64 {
                held.push(soon(inbox.room(&broken, WORD, 0)).await);
            }
            if client == 0 {
                assert!(!has_room(&inbox, &broken, WORD, 0).await);
                assert!(!has_room(&inbox, &broken, MsgClass::Bulk, 0).await);
            }
        }
        assert!(!has_room(&inbox, &ann, WORD, 0).await, "the room is full");
        for class in [MsgClass::Saga, MsgClass::Bulk] {
            assert!(has_room(&inbox, &Speaker::Computer, class, 1 << 20).await);
        }
        // The game reads one word, and Ann's one has its room. A word that is longer than a client's part goes as well.
        drop(held.pop());
        assert!(has_room(&inbox, &ann, WORD, 0).await);
        drop(held);
        assert!(has_room(&inbox, &ann, WORD, 1 << 20).await);
    }

    /// What `waits` brings. A test whose word waits for ever ends here.
    async fn soon<T>(waits: impl Future<Output = T>) -> T {
        let end = tokio::time::timeout(Duration::from_secs(5), waits).await;
        end.expect("it waits for a room that nobody frees")
    }

    /// The end of a session takes its datagrams along, with their bytes, and it stands behind the words that came before it.
    /// It needs no room, so it stands there also where the room is full.
    #[tokio::test]
    async fn a_session_that_ends_takes_its_datagrams_along() {
        let inbox = Inbox::new(4_000);
        let room = inbox.room(&Speaker::Computer, MsgClass::Control, 5_000);
        let room = soon(room).await;
        let word = Inbound::Wire {
            from: PLAYER,
            class: MsgClass::Control,
            bytes: vec![1].into(),
        };
        inbox.frame(room.expect("the whole room"), word.clone());
        assert_eq!(says(&inbox, PLAYER, 500, 0), 0); // (a player's own program hears its gateway as a computer)
        assert_eq!(says(&inbox, SYSTEM, 500, 1), 0);
        inbox.end_session(PLAYER, None);
        inbox.end_session(PLAYER, None); // a second word of an end counts nothing twice
        assert_eq!(says(&inbox, SYSTEM, 500, 2), 0);
        let weighs = |rooms: &Rooms| lock(&rooms.datagrams).bytes;
        assert_eq!(
            weighs(&inbox.of_computers),
            1_000,
            "what is here weighs so much"
        );
        let mut ends = 0;
        let events = inbox.read(|queued| match queued {
            Queued::Frame(frame) => {
                assert_eq!(ends, 0, "the end stands behind the last word");
                Some(frame)
            }
            Queued::LinkDown(..) => {
                ends += 1;
                None
            }
            Queued::ClientUp(..) => panic!("nobody came"),
        });
        assert_eq!((events.len(), ends), (3, 2));
        assert_eq!(events[0], word);

        // The same for a client whose session ends at its gateway.
        let inbox = Inbox::new(16 << 20);
        assert_eq!(a_client_says(&inbox, PLAYER, 2_000, 3), 0);
        assert_eq!(a_client_says(&inbox, SHIP, 3_000, 4), 0);
        inbox.end_session(PLAYER, None);
        assert_eq!(weighs(&inbox.of_clients), 3_000);
        assert_eq!(reads(&inbox), of(SHIP, 4..5));
    }

    /// ★ A WORD WAITS FOR ITS ROOM, AND THE GROUND WAITS IN ANOTHER ONE. The room of the words is full, so the next word
    /// waits. A tile does not. The game reads, and the word has its room. A message that is heavier than the whole room
    /// waits for the whole room, and then it goes.
    ///
    /// **Example.** A player lands, and the ground of the planet fills the room of the tiles while the gateway's tick is
    /// late. The word that the player stands on the planet now comes in at once.
    #[tokio::test]
    async fn a_word_waits_for_its_room_and_the_ground_waits_in_another_one() {
        let inbox = Arc::new(Inbox::new(1_000));
        let word = |n: usize| Inbound::Wire {
            from: SYSTEM,
            class: MsgClass::Control,
            bytes: bytes(400, n).into(),
        };
        let payload = 400 - weight(0);
        for n in 0..2 {
            let room = inbox.room(&Speaker::Computer, MsgClass::Control, payload);
            let room = soon(room).await;
            inbox.frame(room.expect("there is room"), word(n));
        }
        let waits = Arc::clone(&inbox);
        let mut waits = tokio::spawn(async move {
            let room = waits.room(&Speaker::Computer, MsgClass::Saga, payload);
            waits.frame(room.await.expect("the node runs"), word(2));
        });
        let look = tokio::time::timeout(Duration::from_millis(50), &mut waits).await;
        assert!(look.is_err(), "a full room takes no word");
        let tile = has_room(&inbox, &Speaker::Computer, MsgClass::Bulk, 1_000_000).await;
        assert!(tile, "the tiles have a room of their own");

        assert_eq!(reads(&inbox), of(SYSTEM, 0..2));
        soon(waits).await.expect("the word has its room");
        assert_eq!(reads(&inbox), of(SYSTEM, 2..3));
        let heavy = has_room(&inbox, &Speaker::Computer, MsgClass::Saga, 1_000_000).await;
        assert!(heavy, "an empty room takes each one");
    }

    /// A reading, not a gate (`-- --ignored --nocapture`, in release): what one datagram costs where the room is full and
    /// five thousand peers go on speaking.
    #[test]
    #[ignore = "a reading of the time, for a quiet machine"]
    fn reading_a_full_room_of_five_thousand_peers() {
        let inbox = Inbox::new(16 << 20);
        let speak = |rounds: usize| {
            (0..rounds * 5_000)
                .map(|n| says(&inbox, NodeId(1_000 + n as u64 % 5_000), 1_000, n))
                .sum::<u64>()
        };
        let _ = speak(4);
        #[allow(clippy::disallowed_methods)]
        let began = std::time::Instant::now();
        let gone = speak(20);
        let each = began.elapsed().as_nanos() / 100_000;
        println!("[G-LINE] reading: a full room, 5 000 peers: {each} ns a datagram, {gone} went");
    }
}
