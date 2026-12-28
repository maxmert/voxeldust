//! ★ THE GATES G-FORGET-PEER AND G-LOST-LINK (F8-15b, ruling PH83; the step 1 plan's §3.119 item 4), G-WAITING,
//! G-OLD-DOOR AND G-NEW-PROCESS (F8-15a; §3.118 item 4). Real meshes over real QUIC, a real store, and computers that
//! die without a word. The gates stand inside the crate, because what a mesh holds of a computer is private to it.
//!
//! **Example.** A ship's computer ended because its last player left. The gateway still has 40 messages for it and
//! dials its old door. At the word of its end the gateway keeps nothing of it, and the planet's computer notices
//! nothing.

use std::collections::BTreeMap;
use std::net::{SocketAddr, UdpSocket};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio::runtime::Runtime;
use vd_core::NodeId;
use vd_sim::io::{Durability, Inbound, MsgClass, PeerLink, Transport};

use super::{MeshConfig, MeshControl, MeshTransport, lock, spawn_mesh, test_stamp};
use crate::outbox::{NodeOutbox, OutboxSink, SharedOutbox};
use crate::store::StoreTuning;
use crate::trust::ClusterTrust;

/// The computer under test, two others that run or come later, and the one that ends.
const ONE: NodeId = NodeId(1);
const TWO: NodeId = NodeId(2);
const FOUR: NodeId = NodeId(4);
const ENDED: NodeId = NodeId(3);

/// The longest step of the redial series, and how long a link lives with no packet.
const LONGEST_STEP: Duration = Duration::from_millis(100);
const IDLE: Duration = Duration::from_secs(1);

/// Everything that comes at all comes sooner.
const IN_TIME: Duration = Duration::from_secs(15);

/// The three classes over which a computer speaks here. What goes over the last one is kept on the disk.
const CLASSES: [(MsgClass, Durability); 3] = [
    (MsgClass::Control, Durability::Ephemeral),
    (MsgClass::Saga, Durability::Ephemeral),
    (MsgClass::GhostReliable, Durability::Retained),
];

/// Look again and again until `done` holds or the time is over.
fn comes(mut done: impl FnMut() -> bool) -> bool {
    let started = Instant::now();
    let mut came = done();
    while !came & (started.elapsed() < IN_TIME) {
        std::thread::sleep(Duration::from_millis(5));
        came = done();
    }
    came
}

/// A door on this machine for each of `nodes`. All of them are held at one time, so no two are the same.
fn doors(nodes: &[NodeId]) -> BTreeMap<NodeId, SocketAddr> {
    let bind = |node: &NodeId| (*node, UdpSocket::bind("127.0.0.1:0").expect("a free port"));
    let held: Vec<(NodeId, UdpSocket)> = nodes.iter().map(bind).collect();
    let address =
        |(node, socket): &(NodeId, UdpSocket)| (*node, socket.local_addr().expect("its address"));
    held.iter().map(address).collect()
}

/// One computer: its mesh on a runtime of its own, so its tasks count alone and it can die without a word.
struct Computer {
    rt: Runtime,
    mesh: MeshTransport,
    control: MeshControl,
    /// Each message that its game read: from whom, over which class, and its number.
    heard: Vec<(NodeId, MsgClass, u8)>,
}

impl Computer {
    /// `id` listens at its door of `doors` and knows the door of each other one there.
    fn start(
        trust: &ClusterTrust,
        id: NodeId,
        doors: &BTreeMap<NodeId, SocketAddr>,
        disk: Option<&Disk>,
    ) -> Computer {
        Computer::start_with(trust, id, doors, disk, &|_| {})
    }

    fn start_with(
        trust: &ClusterTrust,
        id: NodeId,
        doors: &BTreeMap<NodeId, SocketAddr>,
        disk: Option<&Disk>,
        tune: &dyn Fn(&mut MeshConfig),
    ) -> Computer {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime");
        let mut cfg = MeshConfig::new(id, doors[&id], doors.clone(), 64, 0, 0);
        cfg.redial_backoff_min = LONGEST_STEP / 10;
        cfg.redial_backoff_max = LONGEST_STEP;
        cfg.idle_timeout = IDLE;
        tune(&mut cfg);
        let outbox = disk.map(|disk| Arc::clone(&disk.outbox));
        let (mesh, control) = spawn_mesh(rt.handle(), trust, &cfg, outbox).expect("a mesh");
        Computer {
            rt,
            mesh,
            control,
            heard: Vec::new(),
        }
    }

    /// Its process is gone, and it said no word about it.
    fn dies(self) {
        let Computer {
            rt, mesh, control, ..
        } = self;
        drop((mesh, control));
        rt.shutdown_timeout(IN_TIME);
    }

    /// The message `number` for `to`, over each of the three classes.
    fn says(&mut self, to: NodeId, number: u8) {
        for (class, durability) in CLASSES {
            let sent = self
                .mesh
                .send_durable(to, class, vec![number].into(), durability);
            assert!(
                sent.is_ok(),
                "the message {number} for {to:?} over {class:?}: {sent:?}"
            );
        }
    }

    /// Its game reads what came.
    fn reads(&mut self) {
        for event in self.mesh.drain_inbound() {
            if let Inbound::Wire { from, class, bytes } = event {
                self.heard.push((from, class, bytes[0]));
            }
        }
    }

    /// Its game reads until it has `messages` from `from`.
    fn reads_until(&mut self, from: NodeId, messages: usize) {
        let came = comes(|| {
            self.reads();
            self.heard.iter().filter(|(of, _, _)| *of == from).count() >= messages
        });
        assert!(came, "{messages} messages of {from:?}: {:?}", self.heard);
    }

    /// The numbers that its game read from `from`, over each of the three classes, in the order in which they came.
    fn numbers(&self, from: NodeId) -> [Vec<u8>; 3] {
        CLASSES.map(|(class, _)| {
            let of = self
                .heard
                .iter()
                .filter(|(f, c, _)| (*f, *c) == (from, class));
            of.map(|(_, _, number)| *number).collect()
        })
    }

    fn tasks(&self) -> usize {
        self.rt.metrics().num_alive_tasks()
    }

    /// The number of its tasks, once 40 looks in 0.2 s read the same: the last task of a link ends a little after the
    /// link. RUN (2026-12-22, a machine with much other work): the gate counted such a task into the number from before
    /// and read one task less than nothing after.
    fn settled_tasks(&self) -> usize {
        let look = |_| {
            std::thread::sleep(Duration::from_millis(5));
            self.tasks()
        };
        let mut looks = Vec::new();
        let settled = comes(|| {
            looks = (0..40).map(look).collect();
            looks.iter().all(|tasks| *tasks == looks[0])
        });
        assert!(settled, "(its tasks come and go: {looks:?})");
        looks[0]
    }

    /// The computers of which this one remembers what they said.
    fn remembers(&self) -> Vec<NodeId> {
        lock(&self.mesh.net.books).keys().copied().collect()
    }

    /// Everything that this computer said was taken, and no more than `links` connections stand.
    fn rests(&self, said: u64, links: usize) {
        let rest = || {
            let taken = self.control.stats().reliable_acked;
            (taken, self.control.net.endpoint.open_connections()) == (said, links)
        };
        assert!(comes(rest), "{:?}", self.control.stats());
    }
}

/// The store of the kept messages, in a file that goes with the test.
struct Disk {
    path: PathBuf,
    outbox: SharedOutbox,
}

fn open(path: &PathBuf) -> NodeOutbox {
    NodeOutbox::open(path, StoreTuning::default(), test_stamp()).expect("the store opens")
}

/// How many rows stand in `store` for each computer.
fn rows_of(store: &dyn OutboxSink) -> BTreeMap<NodeId, usize> {
    let mut rows = BTreeMap::new();
    for (key, _) in store.scan_all() {
        *rows.entry(key.peer).or_default() += 1;
    }
    rows
}

impl Disk {
    fn new(tag: &str) -> Disk {
        let file = format!("vd-ended-gates-{tag}-{}.redb", std::process::id());
        let path = std::env::temp_dir().join(file);
        let _ = std::fs::remove_file(&path);
        let outbox: SharedOutbox = Arc::new(Mutex::new(Box::new(open(&path))));
        Disk { path, outbox }
    }

    fn rows(&self) -> BTreeMap<NodeId, usize> {
        rows_of(&**lock(&self.outbox))
    }

    /// The rows as the next process reads them, from a copy of the file.
    fn rows_after_a_crash(&self) -> BTreeMap<NodeId, usize> {
        let copy = self.path.with_extension("copy");
        let _ = std::fs::copy(&self.path, &copy).expect("a copy of the file");
        let rows = rows_of(&open(&copy));
        let _ = std::fs::remove_file(&copy);
        rows
    }
}

impl Drop for Disk {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// How many packets come to `door` in ten longest steps of the redial series.
fn packets_at(door: SocketAddr) -> usize {
    let listener = UdpSocket::bind(door).expect("the door of a computer that is gone");
    let until = Instant::now() + 10 * LONGEST_STEP;
    let mut packets = 0;
    let mut buf = [0u8; 2_048];
    while let Some(rest) = until.checked_duration_since(Instant::now()) {
        let rest = rest.max(Duration::from_millis(1));
        listener.set_read_timeout(Some(rest)).expect("a time bound");
        packets += usize::from(listener.recv_from(&mut buf).is_ok());
    }
    packets
}

/// What a mesh still holds of a computer, and what it still does for it.
#[derive(Debug, PartialEq, Eq)]
struct Left {
    /// The tasks beyond those from before the first message for that computer.
    tasks: usize,
    packets: usize,
    rows: BTreeMap<NodeId, usize>,
    address: Option<SocketAddr>,
    remembers: bool,
    link: PeerLink,
    /// Whether a new message for it has no address.
    refuses: bool,
}

/// ★ G-FORGET-PEER: NOTHING OF AN ENDED COMPUTER STAYS. A computer spoke with this one, and its process is gone. This
/// one owes it nine small messages over three classes, three of them kept on the disk, and as many of the ground's
/// tiles as one lane's window holds. Then the game says that the computer ended. Required: no task, no packet, no row,
/// no address and no memory of it stays, a new message for it has no address, and the computer beside it takes every
/// message once.
/// PREDICTED on the code before (the seam's default does nothing): FAILS in each reading.
#[test]
fn g_forget_peer_nothing_of_an_ended_computer_stays() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, TWO, ENDED]);
    let disk = Disk::new("nothing");
    let mut one = Computer::start(&trust, ONE, &doors, Some(&disk));
    let mut two = Computer::start(&trust, TWO, &doors, None);
    let mut ended = Computer::start(&trust, ENDED, &doors, None);
    ended.says(ONE, 1);
    one.reads_until(ENDED, 3);
    ended.dies();
    one.says(TWO, 1);
    two.reads_until(ONE, 3);
    one.rests(3, 1);
    let (tasks, dials) = (one.settled_tasks(), one.control.stats().dials);

    for number in 1..=3 {
        one.says(ENDED, number);
    }
    let tile = vd_sim::io::bytes(vec![7; 900_000]);
    let mut taken = || {
        let sent = one.mesh.send(ENDED, MsgClass::Bulk, Arc::clone(&tile));
        sent.is_ok()
    };
    let tiles = (0..6).take_while(|_| taken()).count();
    assert_eq!(tiles, 4, "(the lane of the tiles is full)");
    let dials_again = || {
        let kept = disk.rows().get(&ENDED) == Some(&3);
        kept & (one.control.stats().dials >= dials + 3)
    };
    assert!(comes(dials_again), "(it dials a door where nobody listens)");

    one.mesh.forget_peer(ENDED);
    one.says(TWO, 2);
    let _ = comes(|| one.tasks() <= tasks);
    let _ = comes(|| !disk.rows().contains_key(&ENDED));
    lock(&disk.outbox).commit(); // the acknowledged rows of the other computer leave with the next batch
    let left = Left {
        tasks: one.tasks().saturating_sub(tasks),
        packets: packets_at(doors[&ENDED]),
        rows: disk.rows(),
        address: one.control.current_peer_addr(ENDED),
        remembers: one.remembers().contains(&ENDED),
        link: one.mesh.peer_link(ENDED),
        refuses: one
            .mesh
            .send(ENDED, MsgClass::Saga, vec![9].into())
            .is_err(),
    };
    let nothing = Left {
        tasks: 0,
        packets: 0,
        rows: BTreeMap::new(),
        address: None,
        remembers: false,
        link: PeerLink::Unknown,
        refuses: true,
    };
    assert_eq!(
        left, nothing,
        "[G-FORGET-PEER] what stays of the ended computer"
    );
    two.reads_until(ONE, 6);
    assert_eq!(
        (two.numbers(ONE), one.mesh.peer_link(TWO)),
        ([vec![1, 2], vec![1, 2], vec![1, 2]], PeerLink::Up),
        "[G-FORGET-PEER] (what the other computer took; the link with it)"
    );
}

/// ★ G-FORGET-PEER: THE KEPT MESSAGES OF THE OTHERS STAY. Two doors answer nothing: one computer ended, and one is not
/// there yet. This one owes each of them nine messages, three of them kept on the disk. Required at the word of the
/// end: the rows of the ended computer leave the disk, those of the other one stay there, also for the next process,
/// and that one takes its nine messages once and in their order when it comes. PREDICTED on the code before: FAILS (no
/// row leaves).
#[test]
fn g_forget_peer_the_kept_messages_of_the_others_stay() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, ENDED, FOUR]);
    let silent = |node: NodeId| UdpSocket::bind(doors[&node]).expect("a door that answers nothing");
    let (_nobody, not_yet) = (silent(ENDED), silent(FOUR));
    let disk = Disk::new("others");
    let mut one = Computer::start(&trust, ONE, &doors, Some(&disk));
    for number in 1..=3 {
        one.says(ENDED, number);
        one.says(FOUR, number);
    }
    let both = BTreeMap::from([(ENDED, 3), (FOUR, 3)]);
    assert!(comes(|| disk.rows() == both), "(the disk has the rows)");

    one.mesh.forget_peer(ENDED);
    one.mesh.forget_peer(NodeId(77)); // a computer of which this one knows nothing
    let _ = comes(|| !disk.rows().contains_key(&ENDED));
    let the_other = BTreeMap::from([(FOUR, 3)]);
    assert_eq!(
        (disk.rows(), disk.rows_after_a_crash()),
        (the_other.clone(), the_other),
        "[G-FORGET-PEER] (the rows on the disk; the same as the next process reads them)"
    );
    drop(not_yet);
    let mut four = Computer::start(&trust, FOUR, &doors, None);
    four.reads_until(ONE, 9);
    assert_eq!(
        four.numbers(ONE),
        [vec![1, 2, 3], vec![1, 2, 3], vec![1, 2, 3]],
        "[G-FORGET-PEER] what the computer that came later took"
    );
}

/// ★ G-FORGET-PEER: ITS LAST WORDS STILL COME. The word of a computer's end can come before its own last messages. Some
/// of them wait for the game, and some are still on their way over the connection that stands. Required: the game reads
/// every one of them once, in its order. Nothing of the computer stays then, and the end of its connection is no news.
/// PREDICTED on the code before: the words come, and it FAILS in the memory alone.
#[test]
fn g_forget_peer_the_last_words_of_an_ended_computer_still_come() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, ENDED]);
    let mut one = Computer::start(&trust, ONE, &doors, None);
    let mut ended = Computer::start(&trust, ENDED, &doors, None);
    for number in 1..=40 {
        ended.says(ONE, number);
    }
    ended.rests(120, 1); // each of them waits for the game now
    one.mesh.forget_peer(ENDED);
    for number in 41..=60 {
        ended.says(ONE, number);
    }
    one.reads_until(ENDED, 180);
    ended.dies();
    let gone = comes(|| one.control.net.endpoint.open_connections() == 0);
    assert!(gone, "(its connection ends after a silence)");
    std::thread::sleep(IDLE / 2);
    one.reads();
    let words: Vec<u8> = (1..=60).collect();
    assert_eq!(
        (
            one.numbers(ENDED),
            one.remembers(),
            one.mesh.take_lost_links(),
            one.mesh.peer_link(ENDED),
        ),
        (
            [words.clone(), words.clone(), words],
            Vec::new(),
            Vec::new(),
            PeerLink::Unknown
        ),
        "[G-FORGET-PEER] (its words over each class; the computers remembered; the links lost; the link)"
    );
}

/// ★ G-LOST-LINK: THE END OF A PROCESS IS SAID, AND THEN NEVER AGAIN. Two computers dialed each other, and one process
/// ends without a word. This one owes it nothing, so no dial and no notice would ever tell its game. Required: its mesh
/// names the other computer once or twice (one link each), within three times the link's idle time, and never again; it
/// states that no link with it stands. PREDICTED on the code before: FAILS (nobody is named).
///
/// **Example.** The planet's computer stops while no player is near. The star system hears it, asks the orchestrator
/// and forgets it. Before, it kept the planet's lanes for ever.
#[test]
fn g_lost_link_the_end_of_a_process_is_said_and_then_never_again() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, ENDED]);
    let mut one = Computer::start(&trust, ONE, &doors, None);
    let mut ended = Computer::start(&trust, ENDED, &doors, None);
    let never_dialed = one.mesh.peer_link(ENDED);
    one.says(ENDED, 1);
    ended.says(ONE, 1);
    one.reads_until(ENDED, 3);
    ended.reads_until(ONE, 3);
    one.rests(3, 2);
    let stands = (one.mesh.take_lost_links(), one.mesh.peer_link(ENDED));
    ended.dies();
    let died = Instant::now();
    let mut named: Vec<(NodeId, Duration)> = Vec::new();
    while died.elapsed() < 6 * IDLE {
        let now = died.elapsed();
        named.extend(
            one.mesh
                .take_lost_links()
                .into_iter()
                .map(|node| (node, now)),
        );
        std::thread::sleep(Duration::from_millis(10));
    }
    let right = |(node, after): &(NodeId, Duration)| (*node == ENDED) & (*after < 3 * IDLE);
    assert_eq!(
        (
            (1..=2).contains(&named.len()),
            named.iter().all(right),
            never_dialed,
            stands,
            one.mesh.peer_link(ENDED),
        ),
        (
            true,
            true,
            PeerLink::Down,
            (Vec::new(), PeerLink::Up),
            PeerLink::Down
        ),
        "[G-LOST-LINK] (named once or twice; in time and by its name; the link before the first message, while it \
         stands and after the end); named: {named:?}"
    );
}

/// ★ G-LOST-LINK: A LINK THAT ONLY THE OTHER ONE DIALED COUNTS TOO, AND A LINK COMES BACK. This computer has no address
/// of the other one, which dials it. Required: the link stands from the first word on; after a cut it is named as lost,
/// and it stands again with the next word; what the other one said comes once. The same for a link that this one dialed
/// itself.
/// PREDICTED on the code before: FAILS (nobody is named, and a link always stands).
#[test]
fn g_lost_link_a_link_that_only_the_other_one_dialed_counts_too() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, TWO]);
    let alone = BTreeMap::from([(ONE, doors[&ONE])]);
    let mut one = Computer::start(&trust, ONE, &alone, None);
    let mut two = Computer::start(&trust, TWO, &doors, None);
    let mut links = vec![one.mesh.peer_link(TWO), two.mesh.peer_link(ONE)];
    let mut lost = Vec::new();
    for number in 1..=2 {
        two.says(ONE, number);
        one.reads_until(TWO, 3 * usize::from(number));
        links.extend([one.mesh.peer_link(TWO), two.mesh.peer_link(ONE)]);
        two.rests(3 * u64::from(number), 1);
        two.control.drop_connections();
        let named = comes(|| {
            lost.extend(one.mesh.take_lost_links());
            lost.extend(two.mesh.take_lost_links());
            lost.len() >= 2 * usize::from(number)
        });
        links.extend([one.mesh.peer_link(TWO), two.mesh.peer_link(ONE)]);
        lost.sort_unstable();
        assert_eq!(
            (named, lost.len()),
            (true, 2 * usize::from(number)),
            "[G-LOST-LINK] each of the two names the other one at the cut {number}: {lost:?}"
        );
    }
    let (up, down) = ([PeerLink::Up; 2], [PeerLink::Down; 2]);
    let wanted = [[PeerLink::Unknown, PeerLink::Down], up, down, up, down].concat();
    assert_eq!(
        (links, one.numbers(TWO)),
        (wanted, [vec![1, 2], vec![1, 2], vec![1, 2]]),
        "[G-LOST-LINK] (how the two stand to each other at each step; what came)"
    );
}

/// ★ G-WAITING: A LANE SAYS WHAT WAITS IN IT, and the producer of the ground's tiles reads it. This computer has three
/// messages of 1 000 bytes on the tiles' lane for one that is not there yet. Required: 3 192 bytes wait in that lane,
/// and nothing in another lane or toward a computer that nobody spoke to. A message that no stream can carry leaves
/// nothing behind. When the other computer comes, the lane is empty again.
/// PREDICTED on the code before (the seam's default): FAILS (nothing waits).
/// ★ G-CLOCK-WAITS 3 (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5 (a)): and so does the lane of the clock's words. Two of
/// them, of nine bytes, count 146 bytes, and the smallest frame counts [`WAITING_FRAME_BYTES`](vd_sim::io::WAITING_FRAME_BYTES), so
/// fewer than four frames wait where fewer than four times that many bytes do.
///
/// **Example.** A player lands over a slow line. The gateway sees that 2.5 MiB of the ground still wait for the line,
/// so it makes no more parts of a tile. When the player turns to another planet, that planet's ground comes next.
#[test]
fn g_waiting_a_lane_says_how_much_waits_in_it() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let doors = doors(&[ONE, TWO, FOUR]);
    let mut one = Computer::start(&trust, ONE, &doors, None);
    let waits = |one: &Computer| {
        [
            (TWO, MsgClass::Bulk),
            (TWO, MsgClass::Control),
            (FOUR, MsgClass::Bulk),
            (TWO, MsgClass::Membership),
        ]
        .map(|(node, class)| one.mesh.waiting(node, class))
    };
    let mut read = vec![waits(&one)];
    let give = |one: &mut Computer, payload: usize| {
        let sent = one.mesh.send(TWO, MsgClass::Bulk, vec![7; payload].into());
        assert!(sent.is_ok(), "(a message of {payload} bytes)");
    };
    (0..3).for_each(|_| give(&mut one, 1_000));
    let clock = |one: &mut Computer| one.mesh.send(TWO, MsgClass::Membership, vec![7; 9].into());
    assert!((0..2).all(|_| clock(&mut one).is_ok()));
    read.push(waits(&one));
    give(&mut one, vd_wire::framing::MAX_STREAM_FRAME_BYTES as usize);
    let _ = comes(|| one.control.stats().reliable_shed == 1);
    read.push(waits(&one));
    let _two = Computer::start(&trust, TWO, &doors, None);
    let _ = comes(|| waits(&one)[0] + waits(&one)[3] == 0);
    read.push(waits(&one));
    let held = [3_192, 0, 0, 146];
    assert_eq!(
        read,
        [[0; 4], held, held, [0; 4]],
        "[G-WAITING] (the tiles' lane, another lane, a third computer, the clock's lane) before, with three messages and two words of \
         the clock, after one that no stream can carry, and after the other computer came"
    );
    assert_eq!(super::weight(0), vd_sim::io::WAITING_FRAME_BYTES);
}

/// ★ G-OLD-DOOR: A COMPUTER THAT MOVED AND SPEAKS FIRST IS ASKED FOR. This computer has a message for the other one and
/// dials its old door, where nobody answers. The other one started again at another door and speaks to this one first,
/// so a link stands, and this one's message waits all the same. Required: the mesh says that the link is down, and it
/// names the other computer as lost, so the node asks the orchestrator. With the new address the message arrives, and
/// the link stands.
/// PREDICTED on the code before: FAILS (nobody is named, and the link is called up).
///
/// **Example.** The planet's computer starts again at another port and says to the star system that its realm runs. The
/// star system still has a message of a hand-over for it. Before, the star system dialed the old port for ever.
#[test]
fn g_old_door_a_computer_that_moved_and_speaks_first_is_asked_for() {
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let old = doors(&[ONE, TWO]);
    let _nobody = UdpSocket::bind(old[&TWO]).expect("a door that answers nothing");
    let mut one = Computer::start(&trust, ONE, &old, None);
    one.says(TWO, 1);
    let mut new = doors(&[TWO]);
    let _ = new.insert(ONE, old[&ONE]);
    let mut two = Computer::start(&trust, TWO, &new, None);
    two.says(ONE, 1);
    one.reads_until(TWO, 3);
    let _ = one.mesh.take_lost_links();
    let named = comes(|| one.mesh.take_lost_links() == [TWO]);
    let while_it_seeks = one.mesh.peer_link(TWO);
    // The orchestrator's answer: the address in its form on the wire.
    let loopback = std::net::Ipv4Addr::LOCALHOST.to_ipv6_mapped().octets();
    one.mesh.book_peer(TWO, loopback, new[&TWO].port());
    two.reads_until(ONE, 3);
    assert_eq!(
        (named, while_it_seeks, one.mesh.peer_link(TWO)),
        (true, PeerLink::Down, PeerLink::Up),
        "[G-OLD-DOOR] (the computer is named as lost; the link before its new address is known; the link after)"
    );
}

/// ★ G-NEW-PROCESS: THE FIRST WORD OF A NEW PROCESS COSTS NO LONG SILENCE. This computer sends the other one datagrams
/// alone, and its link was cut three times, so its next dial would wait for two seconds. Then a new process of the
/// other computer speaks first, and this one ends the link that it has just dialed, because that link can lead to the
/// old process. Required: its datagrams arrive again within half a second. (The old process still answers at its door
/// here, so the next dial needs no luck.)
/// PREDICTED on the code before: FAILS (the next dial waits for its two seconds).
///
/// **Example.** The planet's computer starts again. The orchestrator dials it and sends the clock, and at that moment
/// the planet's first word comes. Before, the planet stood without a clock for up to five seconds more.
#[test]
fn g_new_process_its_first_word_costs_no_long_silence() {
    const STEP: Duration = Duration::from_secs(2);
    let trust = ClusterTrust::generate("vd-ended-gates").expect("trust");
    let old = doors(&[ONE, TWO]);
    let process = |id: NodeId, doors: &BTreeMap<NodeId, SocketAddr>, life: u64| {
        let tune = move |cfg: &mut MeshConfig| {
            (cfg.redial_backoff_min, cfg.redial_backoff_max) = (STEP / 4, STEP);
            cfg.process_incarnation = life;
        };
        Computer::start_with(&trust, id, doors, None, &tune)
    };
    let (mut one, mut two) = (process(ONE, &old, 0), process(TWO, &old, 0));
    two.says(ONE, 1);
    one.reads_until(TWO, 3);
    // How long it takes until a datagram with this mark arrives. One goes out at each look.
    let arrives = |one: &mut Computer, two: &mut Computer, mark: u8| {
        let from = Instant::now();
        let came = comes(|| {
            let _ = one.mesh.send(TWO, MsgClass::Snapshot, vec![mark].into());
            two.reads();
            two.heard.contains(&(ONE, MsgClass::Snapshot, mark))
        });
        assert!(came, "(a datagram arrives after the cut {mark})");
        from.elapsed()
    };
    let _ = arrives(&mut one, &mut two, 0);
    for cut in 1..=3 {
        one.control.drop_connections();
        let _ = arrives(&mut one, &mut two, cut); // 0.5 s, 1 s and 2 s after the dial before
    }
    let mut moved = doors(&[TWO]);
    let _ = moved.insert(ONE, old[&ONE]);
    let mut new = process(TWO, &moved, 1);
    new.says(ONE, 2);
    one.reads_until(TWO, 6); // the first link ended before the game reads this
    let silence = arrives(&mut one, &mut two, 4);
    assert!(
        silence <= STEP / 4,
        "[G-NEW-PROCESS] the datagrams arrive again {silence:?} after the first word of the new process"
    );
}
