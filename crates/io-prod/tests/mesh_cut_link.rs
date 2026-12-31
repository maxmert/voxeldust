//! THE LINK BETWEEN TWO PROGRAMS, CUT AND HEALED (F8-15a; ruling PH83; the step 1 plan's §3.118 item 4). Real meshes
//! over real QUIC, with a relay for the packets between them that can be cut in each direction, as a cable or a switch
//! is.
//!
//! What must hold, whatever the cut: two computers of the cluster lose no message and take none twice, in their order;
//! a computer that goes silent is noticed; a client's session ends with its connection, and each side hears it.
//!
//! **Example.** The cable of the planet's computer is out for a minute while a player walks from the star system onto
//! the planet. When it is back, each message of the hand-over is there once, and the player stands on the planet.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::net::{IpAddr, SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use vd_core::NodeId;
use vd_io_prod::mesh::{MeshConfig, MeshControl, MeshTransport, spawn_mesh};
use vd_io_prod::trust::{ClusterTrust, LinkRole};
use vd_node::app::{NodeConfig, build_app};
use vd_sim::capability::NodeKind;
use vd_sim::io::{Durability, Inbound, MsgClass, PeerResetCause, SendError, Transport};
use vd_sim::runtime::{BULK_AHEAD_BYTES, OutboundBox};
use vd_sim::stub::built_store::RECORD_PART_BYTES;

/// How long a link of these cells lives without a packet.
const IDLE: Duration = Duration::from_secs(2);

/// How soon after a heal everything must be there.
const IN_TIME: Duration = Duration::from_secs(20);

const A: NodeId = NodeId(1);
const B: NodeId = NodeId(2);
const GATEWAY: NodeId = NodeId(10);

fn computer(_cfg: &mut MeshConfig) {}

fn client(cfg: &mut MeshConfig) {
    cfg.role = LinkRole::Client;
}

fn room_for_clients(cfg: &mut MeshConfig, clients: usize) {
    cfg.clients_max = clients;
}

fn handshakes_at_once(cfg: &mut MeshConfig, handshakes: usize) {
    cfg.max_handshakes = handshakes;
}

fn idle(cfg: &mut MeshConfig) {
    cfg.idle_timeout = IDLE;
}

/// How many clients this node refused.
fn refused(ctl: &MeshControl) -> u64 {
    ctl.stats().client_links_refused
}

fn runtime() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("runtime")
}

fn free_port() -> SocketAddr {
    let socket = UdpSocket::bind("127.0.0.1:0").expect("a free port");
    socket.local_addr().expect("its address")
}

/// A relay in front of `target`: it forwards toward it while `forward` and back from it while `backward`, else it
/// drops.
fn relay(target: SocketAddr, forward: Arc<AtomicBool>, backward: Arc<AtomicBool>) -> SocketAddr {
    let front = UdpSocket::bind("127.0.0.1:0").expect("front");
    let addr = front.local_addr().expect("its address");
    std::thread::spawn(move || {
        let mut backs: BTreeMap<SocketAddr, UdpSocket> = BTreeMap::new();
        let mut buf = vec![0u8; 65_536];
        loop {
            let Ok((n, from)) = front.recv_from(&mut buf) else {
                continue;
            };
            if !forward.load(Ordering::Relaxed) {
                continue;
            }
            let back = backs.entry(from).or_insert_with(|| {
                let back = UdpSocket::bind("127.0.0.1:0").expect("back");
                let (rx, tx) = (
                    back.try_clone().expect("clone"),
                    front.try_clone().expect("clone"),
                );
                let backward = Arc::clone(&backward);
                std::thread::spawn(move || {
                    let mut buf = vec![0u8; 65_536];
                    loop {
                        let Ok((n, _)) = rx.recv_from(&mut buf) else {
                            continue;
                        };
                        if backward.load(Ordering::Relaxed) {
                            let _ = tx.send_to(&buf[..n], from);
                        }
                    }
                });
                back
            });
            let _ = back.send_to(&buf[..n], target);
        }
    });
    addr
}

/// The cable between two computers `a` and `b`: each direction on its own.
struct Cable {
    a_to_b: Arc<AtomicBool>,
    b_to_a: Arc<AtomicBool>,
}

impl Cable {
    fn whole() -> Cable {
        Cable {
            a_to_b: Arc::new(AtomicBool::new(true)),
            b_to_a: Arc::new(AtomicBool::new(true)),
        }
    }

    /// The address at which `a` finds `b`, through this cable.
    fn door_of_b(&self, b: SocketAddr) -> SocketAddr {
        relay(b, Arc::clone(&self.a_to_b), Arc::clone(&self.b_to_a))
    }

    /// The address at which `b` finds `a`, through this cable.
    fn door_of_a(&self, a: SocketAddr) -> SocketAddr {
        relay(a, Arc::clone(&self.b_to_a), Arc::clone(&self.a_to_b))
    }

    fn cut(&self) {
        self.a_to_b.store(false, Ordering::Relaxed);
        self.cut_answers();
    }

    /// Only the packets from `b` to `a` are lost.
    fn cut_answers(&self) {
        self.b_to_a.store(false, Ordering::Relaxed);
    }

    fn heal(&self) {
        self.a_to_b.store(true, Ordering::Relaxed);
        self.b_to_a.store(true, Ordering::Relaxed);
    }
}

/// One program: its mesh, and what its game's thread does with it at each tick.
struct Program {
    mesh: MeshTransport,
    ctl: MeshControl,
    /// What the orchestrator answers where this program asks for an address.
    doors: BTreeMap<NodeId, SocketAddr>,
    staged: VecDeque<(NodeId, MsgClass, u64)>,
    /// Each frame that the game's thread read: who sent it, and its number.
    heard: Vec<(NodeId, u64)>,
    /// Each link that ended: how many frames the game had read then, who, and why.
    ends: Vec<(usize, NodeId, PeerResetCause)>,
    /// Each notice of a peer that cannot be reached.
    notices: Vec<(Instant, NodeId)>,
    /// Each word that takes the notices of a peer back.
    reached: Vec<NodeId>,
}

impl Program {
    fn say(&mut self, to: NodeId, number: u64) {
        self.staged.push_back((to, MsgClass::Saga, number));
    }

    /// One tick of the game's thread: send what is staged (a peer with no address is asked for, and its frames wait in
    /// their order), then read.
    fn tick(&mut self) {
        let mut waits: BTreeSet<NodeId> = BTreeSet::new();
        for (to, class, number) in std::mem::take(&mut self.staged) {
            let sent = if waits.contains(&to) {
                Err(SendError::QueueFull(vec![].into()))
            } else {
                self.mesh
                    .send(to, class, number.to_be_bytes().to_vec().into())
            };
            if let Err(why) = sent {
                self.staged.push_back((to, class, number));
                let _ = waits.insert(to);
                if let (SendError::UnknownPeer(_), Some(door)) = (why, self.doors.get(&to)) {
                    let IpAddr::V4(ip) = door.ip() else {
                        panic!("a loopback address of IPv4");
                    };
                    self.mesh
                        .book_peer(to, ip.to_ipv6_mapped().octets(), door.port());
                }
            }
        }
        for message in self.mesh.drain_inbound() {
            match message {
                // (The places come as datagrams. How many of them a cut cable takes is no question of these cells.)
                Inbound::Wire {
                    class: MsgClass::RealmSnapshot,
                    ..
                } => {}
                Inbound::Wire { from, bytes, .. } => {
                    let number = u64::from_be_bytes(bytes[..].try_into().expect("a number"));
                    self.heard.push((from, number));
                }
                Inbound::PeerReset { node, cause } => {
                    self.ends.push((self.heard.len(), node, cause));
                }
                Inbound::NodeUnreachable { to, .. } => self.notices.push((Instant::now(), to)),
                Inbound::NodeReachable { node } => self.reached.push(node),
                Inbound::SendShed { .. } => panic!("nothing is shed in these cells"),
            }
        }
    }
}

fn program(
    rt: &tokio::runtime::Runtime,
    trust: &ClusterTrust,
    (id, addr): (NodeId, SocketAddr),
    book: &[(NodeId, SocketAddr)],
    doors: &[(NodeId, SocketAddr)],
    incarnation: u64,
    tune: impl Fn(&mut MeshConfig),
) -> Program {
    let book: BTreeMap<_, _> = book.iter().copied().chain([(id, addr)]).collect();
    let mut cfg = MeshConfig::new(id, addr, book, incarnation, 0);
    idle(&mut cfg);
    tune(&mut cfg);
    let (mesh, ctl) = spawn_mesh(rt.handle(), trust, &cfg, None).expect("a mesh node");
    Program {
        mesh,
        ctl,
        doors: doors.iter().copied().collect(),
        staged: VecDeque::new(),
        heard: Vec::new(),
        ends: Vec::new(),
        notices: Vec::new(),
        reached: Vec::new(),
    }
}

/// Run the programs' ticks until `done` or for `limit`; says whether `done` came.
fn run_until<const N: usize>(
    programs: &mut [&mut Program; N],
    limit: Duration,
    done: impl Fn(&[&mut Program; N]) -> bool,
) -> bool {
    let start = Instant::now();
    loop {
        for program in programs.iter_mut() {
            program.tick();
        }
        if done(programs) {
            return true;
        }
        if start.elapsed() >= limit {
            return false;
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn run<const N: usize>(programs: &mut [&mut Program; N], time: Duration) {
    let _ = run_until(programs, time, |_| false);
}

/// ★ AT REST NOTHING WAITS BEHIND ANY DOOR (F8-17c, ruling PH86; the step 1 plan's §3.129): each frame gave its room back,
/// whatever became of it. The peer has it, a newer one took its place while no link was there, or its link ended. What does
/// not come back makes the door smaller for ever, and one day it takes nothing more.
fn rests<const N: usize>(programs: &mut [&mut Program; N], pairs: [(usize, NodeId); 2]) {
    let waits = |p: &[&mut Program; N]| {
        let classes = [MsgClass::Saga, MsgClass::RealmSnapshot];
        let doors = pairs
            .iter()
            .flat_map(|pair| classes.map(|class| (*pair, class)));
        let waits = doors.map(|((i, peer), class)| p[i].mesh.waiting(peer, class));
        waits.collect::<Vec<usize>>()
    };
    let _ = run_until(programs, IN_TIME, |p| waits(p) == [0; 4]);
    assert_eq!(
        waits(programs),
        [0; 4],
        "the bytes that wait behind the doors"
    );
}

fn numbers(from: NodeId, range: std::ops::Range<u64>) -> Vec<(NodeId, u64)> {
    range.map(|n| (from, n)).collect()
}

// ---- G-CUT: a cable that is cut and healed ----

/// `a` has the address of `b`. `b` asks for the one of `a`, as a parent's shard asks for the shard of a ship that the
/// launcher started. Ten numbered frames each way before the cut, ten in it and ten after it.
fn a_cable_is_cut_and_healed(cut: impl Fn(&Cable), length: Duration) {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-cut-link").expect("trust");
    let (addr_a, addr_b) = (free_port(), free_port());
    let cable = Cable::whole();
    let (door_a, door_b) = (cable.door_of_a(addr_a), cable.door_of_b(addr_b));
    let mut a = program(&rt, &trust, (A, addr_a), &[(B, door_b)], &[], 1, computer);
    let mut b = program(&rt, &trust, (B, addr_b), &[], &[(A, door_a)], 1, computer);
    // The one that has the address speaks first.
    (0..10).for_each(|n| a.say(B, n));
    let first = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[1].heard.len() == 10);
    assert!(first, "the ten frames before the cut arrive at b");
    (0..10).for_each(|n| b.say(A, n));
    let answers = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[0].heard.len() == 10);
    assert!(answers, "the ten answers before the cut arrive at a");
    run(&mut [&mut a, &mut b], Duration::from_millis(500)); // the acknowledgements
    cut(&cable);
    for n in 10..20 {
        a.say(B, n);
        b.say(A, n);
        // Places, too. In the cut there is no use for them, and they give their room back all the same.
        for _ in 0..100 {
            let place = || vec![0; 300].into();
            let _ = a.mesh.send(B, MsgClass::RealmSnapshot, place());
            let _ = b.mesh.send(A, MsgClass::RealmSnapshot, place());
        }
    }
    run(&mut [&mut a, &mut b], length);
    cable.heal();
    for n in 20..30 {
        a.say(B, n);
        b.say(A, n);
    }
    let _ = run_until(&mut [&mut a, &mut b], IN_TIME, |p| {
        (p[0].heard.len() >= 30) & (p[1].heard.len() >= 30)
    });
    run(&mut [&mut a, &mut b], Duration::from_secs(1)); // a copy that comes late shows here
    rests(&mut [&mut a, &mut b], [(0, B), (1, A)]);
    let read = (b.heard, a.heard);
    assert_eq!(read, (numbers(A, 0..30), numbers(B, 0..30)));
}

#[test]
fn g_cut_a_short_cut_loses_nothing() {
    a_cable_is_cut_and_healed(
        Cable::cut,
        IDLE.min(Duration::from_secs(4)) - Duration::from_secs(1),
    );
}

#[test]
fn g_cut_a_cut_longer_than_the_link_lives_loses_nothing_and_doubles_nothing() {
    a_cable_is_cut_and_healed(Cable::cut, IDLE + Duration::from_secs(5));
}

/// The frames arrive and their acknowledgements do not, until both ends gave the link up.
#[test]
fn g_cut_the_answers_alone_are_lost_and_no_frame_comes_twice() {
    a_cable_is_cut_and_healed(Cable::cut_answers, IDLE * 2 + Duration::from_secs(3));
}

/// `a` gives the link up and dials again while `b` still believes in the old connection.
#[test]
fn g_cut_the_dialing_side_alone_loses_the_link_and_is_answered_again() {
    a_cable_is_cut_and_healed(Cable::cut_answers, IDLE + Duration::from_millis(500));
}

// ---- G-LONE-FRAME ----

/// One frame alone goes into a cable that is cut in that moment. Nothing else is ever said.
fn a_lone_frame(the_dialing_side_says_it: bool) {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-lone-frame").expect("trust");
    let (addr_a, addr_b) = (free_port(), free_port());
    let cable = Cable::whole();
    let (door_a, door_b) = (cable.door_of_a(addr_a), cable.door_of_b(addr_b));
    let mut a = program(&rt, &trust, (A, addr_a), &[(B, door_b)], &[], 1, computer);
    let mut b = program(&rt, &trust, (B, addr_b), &[], &[(A, door_a)], 1, computer);
    a.say(B, 0);
    let there = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[1].heard.len() == 1);
    assert!(there, "the link is up");
    b.say(A, 0);
    let answered = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[0].heard.len() == 1);
    assert!(answered, "and answered");
    run(&mut [&mut a, &mut b], Duration::from_millis(500));
    cable.cut();
    if the_dialing_side_says_it {
        a.say(B, 1);
    } else {
        b.say(A, 1);
    }
    run(&mut [&mut a, &mut b], IDLE + Duration::from_secs(5));
    cable.heal();
    let _ = run_until(&mut [&mut a, &mut b], IN_TIME, |p| {
        p[0].heard.len() + p[1].heard.len() >= 3
    });
    run(&mut [&mut a, &mut b], Duration::from_secs(1));
    let read = (b.heard, a.heard);
    let wanted = if the_dialing_side_says_it {
        (numbers(A, 0..2), numbers(B, 0..1))
    } else {
        (numbers(A, 0..1), numbers(B, 0..2))
    };
    assert_eq!(read, wanted, "the lone frame came once, by itself");
}

#[test]
fn g_lone_frame_of_the_side_that_dialed() {
    a_lone_frame(true);
}

#[test]
fn g_lone_frame_of_the_side_that_answers() {
    a_lone_frame(false);
}

// ---- G-SILENT-COMPUTER ----

/// The clock of the orchestrator goes to a computer each 50 ms. Returns the seconds of each notice after `from`.
fn notices_of_a_silent_computer(a: &mut Program, from: Instant, time: Duration) -> Vec<f64> {
    let mut next = Instant::now();
    while from.elapsed() < time {
        if Instant::now() >= next {
            a.staged.push_back((B, MsgClass::Membership, 7));
            next += Duration::from_millis(50);
        }
        a.tick();
        std::thread::sleep(Duration::from_millis(5));
    }
    let notices = a.notices.iter();
    notices.map(|(at, _)| (*at - from).as_secs_f64()).collect()
}

/// The notices come at `wanted` seconds after `zero`, each within a quarter of a second, and no other one before the
/// last.
fn come_at(notices: &[f64], zero: f64, wanted: &[f64]) {
    let read: Vec<f64> = notices.iter().take(wanted.len()).copied().collect();
    assert_eq!(read.len(), wanted.len(), "the notices {notices:?}");
    for (at, due) in read.iter().zip(wanted) {
        assert!(
            (at - zero - due).abs() <= 0.25,
            "a notice {due} s after {zero:.2} s; the notices {notices:?}"
        );
    }
}

#[test]
fn g_silent_computer_a_cable_is_cut() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-silent").expect("trust");
    let (addr_a, addr_b) = (free_port(), free_port());
    let cable = Cable::whole();
    let door_b = cable.door_of_b(addr_b);
    let mut a = program(&rt, &trust, (A, addr_a), &[(B, door_b)], &[], 1, computer);
    let mut b = program(&rt, &trust, (B, addr_b), &[], &[], 1, computer);
    a.say(B, 0);
    let there = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[1].heard.len() == 1);
    assert!(there, "the link is up");
    // A computer that answers gives no notice, so there is none to take back.
    let live = notices_of_a_silent_computer(&mut a, Instant::now(), Duration::from_secs(3));
    assert_eq!((live, a.reached.len()), (Vec::<f64>::new(), 0));
    cable.cut();
    let cut = Instant::now();
    let notices = notices_of_a_silent_computer(&mut a, cut, IDLE + Duration::from_millis(7_500));
    let first = notices
        .first()
        .copied()
        .expect("a silent computer is noticed");
    let after = first - IDLE.as_secs_f64();
    assert!(
        (0.1..=0.75).contains(&after),
        "the first notice comes {after:.2} s after the link's end"
    );
    come_at(&notices, first, &[0.0, 0.4, 1.2, 2.8, 6.0]);
    // The cable is back. One word takes the notices back, and no other one follows it.
    let before = (a.notices.len(), a.reached.len());
    cable.heal();
    let healed = Instant::now();
    let _ = notices_of_a_silent_computer(&mut a, healed, Duration::from_secs(8));
    assert_eq!(before.1, 0, "nothing is taken back while the cable is cut");
    assert_eq!(a.reached, [B], "the notices are taken back once");
    let late = a.notices[before.0..].iter();
    let late: Vec<Duration> = late.map(|(at, _)| *at - healed).collect();
    assert!(late.len() <= 1, "the notices after the heal: {late:?}");
}

#[test]
fn g_silent_computer_nothing_listens_there() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-silent").expect("trust");
    let mut a = program(
        &rt,
        &trust,
        (A, free_port()),
        &[(B, free_port())],
        &[],
        1,
        computer,
    );
    let notices = notices_of_a_silent_computer(&mut a, Instant::now(), Duration::from_secs(12));
    come_at(&notices, 0.0, &[0.35, 0.75, 1.55, 3.15, 6.35, 11.35]);
}

// ---- G-CLIENTS ----

/// A gateway and the relay in front of its door.
fn gateway(
    rt: &tokio::runtime::Runtime,
    trust: &ClusterTrust,
    room: usize,
    book: &[(NodeId, SocketAddr)],
) -> (Program, SocketAddr) {
    let addr = free_port();
    let tune = |cfg: &mut MeshConfig| room_for_clients(cfg, room);
    let gateway = program(rt, trust, (GATEWAY, addr), book, &[], 1, tune);
    (gateway, addr)
}

/// The gateway's game answers each frame of a client with the frame's number and 100 more.
fn answer_each(gateway: &mut Program, answered: &mut usize) {
    for at in *answered..gateway.heard.len() {
        let (from, number) = gateway.heard[at];
        gateway.say(from, number + 100);
    }
    *answered = gateway.heard.len();
}

#[test]
fn g_clients_come_one_after_another_and_each_is_answered() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-clients").expect("trust");
    let (mut gate, door) = gateway(&rt, &trust, 2, &[]);
    let mut answered = 0;
    let mut answers = Vec::new();
    for n in 0..5u64 {
        let id = (NodeId(900 + n), free_port());
        let mut player = program(&rt, &trust, id, &[(GATEWAY, door)], &[], 1, client);
        player.say(GATEWAY, n);
        let start = Instant::now();
        while player.heard.is_empty() & (start.elapsed() < Duration::from_secs(5)) {
            player.tick();
            gate.tick();
            answer_each(&mut gate, &mut answered);
            std::thread::sleep(Duration::from_millis(5));
        }
        answers.push(player.heard.clone());
        player.ctl.kill(); // the player leaves the game
        run(&mut [&mut gate], Duration::from_millis(300));
    }
    let wanted: Vec<_> = (0..5).map(|n| numbers(GATEWAY, 100 + n..101 + n)).collect();
    assert_eq!(answers, wanted, "each player got its own answer");
}

#[test]
fn g_clients_past_the_room_are_refused_and_the_others_play_on() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-clients").expect("trust");
    let (mut gate, door) = gateway(&rt, &trust, 2, &[]);
    let mut players: Vec<Program> = (0..3u64)
        .map(|n| {
            let id = (NodeId(900 + n), free_port());
            program(&rt, &trust, id, &[(GATEWAY, door)], &[], 1, client)
        })
        .collect();
    let mut answered = 0;
    let mut talk = |players: &mut Vec<Program>, gate: &mut Program, time: Duration| {
        let start = Instant::now();
        while start.elapsed() < time {
            players.iter_mut().for_each(Program::tick);
            gate.tick();
            answer_each(gate, &mut answered);
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    players[0].say(GATEWAY, 1);
    talk(&mut players, &mut gate, Duration::from_secs(1));
    players[1].say(GATEWAY, 2);
    talk(&mut players, &mut gate, Duration::from_secs(1));
    players[2].say(GATEWAY, 3);
    talk(&mut players, &mut gate, Duration::from_secs(1));
    players[0].say(GATEWAY, 4);
    players[1].say(GATEWAY, 5);
    talk(&mut players, &mut gate, Duration::from_secs(1));
    let heard: Vec<_> = players.iter().map(|p| p.heard.clone()).collect();
    let two_play = vec![
        vec![(GATEWAY, 101), (GATEWAY, 104)],
        vec![(GATEWAY, 102), (GATEWAY, 105)],
        vec![],
    ];
    assert_eq!(heard, two_play);
    assert!(refused(&gate.ctl) >= 1, "the third one is refused, counted");
    // Two players have two links, and nothing gives an order between two links, so the words are sorted by player.
    let mut words = gate.heard.clone();
    words.sort_unstable();
    let of_the_two = vec![
        (NodeId(900), 1),
        (NodeId(900), 4),
        (NodeId(901), 2),
        (NodeId(901), 5),
    ];
    assert_eq!(words, of_the_two, "and nothing of it reaches the game");
    let end = (0, GATEWAY, PeerResetCause::ConnectionLost);
    assert_eq!(players[2].ends.first(), Some(&end), "and it hears so");
}

#[test]
fn g_clients_hear_that_their_link_ended_and_so_does_the_gateway() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-clients").expect("trust");
    let (mut gate, addr) = gateway(&rt, &trust, 8, &[]);
    let cable = Cable::whole();
    let door = cable.door_of_b(addr);
    let id = NodeId(900);
    let mut player = program(
        &rt,
        &trust,
        (id, free_port()),
        &[(GATEWAY, door)],
        &[],
        1,
        client,
    );
    let mut answered = 0;
    let mut talk = |player: &mut Program, gate: &mut Program, time: Duration| {
        let start = Instant::now();
        while start.elapsed() < time {
            player.tick();
            gate.tick();
            answer_each(gate, &mut answered);
            std::thread::sleep(Duration::from_millis(5));
        }
    };
    player.say(GATEWAY, 1);
    talk(&mut player, &mut gate, Duration::from_secs(1));
    cable.cut();
    talk(&mut player, &mut gate, IDLE + Duration::from_secs(5));
    let lost = PeerResetCause::ConnectionLost;
    let ends = (player.ends.clone(), gate.ends.clone());
    let once_each = (vec![(1, GATEWAY, lost)], vec![(1, id, lost)]);
    assert_eq!(ends, once_each, "after the last frame, once at each end");
    cable.heal();
    player.say(GATEWAY, 2); // a new login
    talk(&mut player, &mut gate, Duration::from_secs(7));
    assert_eq!(player.heard, vec![(GATEWAY, 101), (GATEWAY, 102)]);
}

/// A player's program ends without a word, and the player starts it again while the gateway still believes in the old
/// link. The gateway's game ends the old session at its `PeerReset`; until then it goes on to send the old session's
/// frames.
#[test]
fn g_clients_that_come_back_as_a_new_process_get_nothing_of_the_old_session() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-clients").expect("trust");
    let (mut gate, addr) = gateway(&rt, &trust, 8, &[]);
    let (first_cable, second_cable) = (Cable::whole(), Cable::whole());
    let (first_door, second_door) = (first_cable.door_of_b(addr), second_cable.door_of_b(addr));
    let id = NodeId(900);
    let mut first = program(
        &rt,
        &trust,
        (id, free_port()),
        &[(GATEWAY, first_door)],
        &[],
        1,
        client,
    );
    first.say(GATEWAY, 1);
    let there = run_until(&mut [&mut first, &mut gate], IN_TIME, |p| {
        p[1].heard.len() == 1
    });
    assert!(there, "the first login");
    first_cable.cut(); // the program is gone without a word
    let mut second = program(
        &rt,
        &trust,
        (id, free_port()),
        &[(GATEWAY, second_door)],
        &[],
        2,
        client,
    );
    second.say(GATEWAY, 2);
    // The session of the gateway's game: 1 until it hears that the first link ended, then 2.
    let start = Instant::now();
    let mut said = 0u64;
    while (second.heard.len() < 20) & (start.elapsed() < Duration::from_secs(10)) {
        let session = 1 + u64::from(!gate.ends.is_empty() & (gate.heard.len() == 2));
        gate.say(id, session * 1_000 + said);
        said += 1;
        gate.tick();
        if !gate.ends.is_empty() & (session == 1) {
            gate.staged.clear(); // the game drops what it held for the old session
        }
        second.tick();
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(second.heard.len() >= 20, "the new session is served");
    let old: Vec<_> = second.heard.iter().filter(|(_, n)| *n < 2_000).collect();
    assert_eq!(
        old,
        Vec::<&(NodeId, u64)>::new(),
        "nothing of the old session"
    );
    let frames = gate.heard.clone();
    assert_eq!(frames, vec![(id, 1), (id, 2)]);
    let ends: Vec<_> = gate.ends.iter().map(|(at, node, _)| (*at, *node)).collect();
    assert_eq!(
        ends,
        vec![(1, id)],
        "the old link's end stands between the two logins"
    );
}

/// A client may not speak under the name of a computer whose address this node has.
#[test]
fn g_clients_that_name_a_computer_of_the_cluster_are_refused() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-clients").expect("trust");
    let shard = NodeId(20);
    let (mut gate, door) = gateway(&rt, &trust, 8, &[(shard, free_port())]);
    let mut liar = program(
        &rt,
        &trust,
        (shard, free_port()),
        &[(GATEWAY, door)],
        &[],
        1,
        client,
    );
    liar.say(GATEWAY, 1);
    run(&mut [&mut liar, &mut gate], Duration::from_secs(2));
    assert_eq!(gate.heard, vec![], "no frame under that name");
    assert!(refused(&gate.ctl) >= 1, "refused, counted");
}

// ---- G-MANY-LINKS ----

#[test]
fn g_many_links_a_served_link_takes_no_place_of_a_handshake() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-many-links").expect("trust");
    let addr = free_port();
    let few = |cfg: &mut MeshConfig| handshakes_at_once(cfg, 2);
    let mut orchestrator = program(&rt, &trust, (A, addr), &[], &[], 1, few);
    let mut shards: Vec<Program> = (0..12u64)
        .map(|n| {
            let id = (NodeId(100 + n), free_port());
            program(&rt, &trust, id, &[(A, addr)], &[], 1, computer)
        })
        .collect();
    for (n, shard) in (0u64..).zip(&mut shards) {
        shard.say(A, n);
    }
    let start = Instant::now();
    while (orchestrator.heard.len() < 12) & (start.elapsed() < Duration::from_secs(10)) {
        shards.iter_mut().for_each(Program::tick);
        orchestrator.tick();
        std::thread::sleep(Duration::from_millis(5));
    }
    let mut heard = orchestrator.heard.clone();
    heard.sort_unstable();
    let all: Vec<_> = (0..12u64).map(|n| (NodeId(100 + n), n)).collect();
    assert_eq!(heard, all, "each of the twelve is served");
}

// ---- G-WRONG-DOOR ----

/// The address of a computer that ended belongs to another computer now, and a sender still has it.
#[test]
fn g_wrong_door_a_frame_never_goes_to_another_program() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-wrong-door").expect("trust");
    let (gone, tenant, door) = (NodeId(42), NodeId(43), free_port());
    let mut a = program(
        &rt,
        &trust,
        (A, free_port()),
        &[(gone, door)],
        &[],
        1,
        computer,
    );
    let mut other = program(&rt, &trust, (tenant, door), &[], &[], 1, computer);
    a.say(gone, 1);
    run(&mut [&mut a, &mut other], Duration::from_secs(4));
    assert_eq!(other.heard, vec![], "the frame was not for this computer");
    let toward: BTreeSet<NodeId> = a.notices.iter().map(|(_, to)| *to).collect();
    assert_eq!(toward, BTreeSet::from([gone]), "and the sender hears so");
    assert!(
        a.notices.len() >= 3,
        "as of a silent computer: {:?}",
        a.notices
    );
}

// ---- G-ADDRESS ----

/// The planet's computer starts again at another address. The star system dials the old one, where nobody answers any
/// more, and such a dial lasts for three seconds here. The word of the new address comes after one second, while the
/// dial runs, and ends it.
#[test]
fn g_address_a_dial_to_the_old_address_ends_at_the_word_of_the_new_one() {
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-address").expect("trust");
    // The old door takes each packet and answers none.
    let gone = UdpSocket::bind("127.0.0.1:0").expect("the old door");
    gone.set_nonblocking(true).expect("a look without a wait");
    let (old, new) = (gone.local_addr().expect("its address"), free_port());
    let mut a = program(&rt, &trust, (A, free_port()), &[(B, old)], &[], 1, computer);
    a.say(B, 1);
    run(&mut [&mut a], Duration::from_secs(1));
    let knocks = gone.recv(&mut [0u8; 2_048]).is_ok();
    assert_eq!((knocks, a.ctl.stats().dials), (true, 1), "one dial runs");
    let mut b = program(&rt, &trust, (B, new), &[], &[], 1, computer);
    a.ctl.update_peer_addr(B, new);
    let told = Instant::now();
    let there = run_until(&mut [&mut a, &mut b], IN_TIME, |p| p[1].heard == [(A, 1)]);
    let after = told.elapsed().as_secs_f64();
    println!("[G-ADDRESS] b reads the word {after:.3} s after a was told its new address");
    assert!(there, "the word arrives at the new address");
    assert!(after <= 0.5, "it took {after:.2} s");
}

// ---- G-SLOW-LINE ----

/// The slowest line that the game is made for (ruling B86): 10 Mbit a second.
const SLOW_LINE_BYTES_PER_S: f64 = 1_250_000.0;

/// The queue of a home router in front of such a line: about 50 ms of it.
const ROUTER_BYTES: f64 = 65_536.0;

/// The line of one player behind a home router. What goes toward the player passes at `SLOW_LINE_BYTES_PER_S`, and a
/// packet that finds the router's queue full is lost. The other direction is free. Its door, and the count of the lost packets.
fn slow_line(target: SocketAddr) -> (SocketAddr, Arc<AtomicUsize>) {
    let lost = Arc::new(AtomicUsize::new(0));
    let counts = Arc::clone(&lost);
    let front = UdpSocket::bind("127.0.0.1:0").expect("front");
    let addr = front.local_addr().expect("its address");
    let back = UdpSocket::bind("127.0.0.1:0").expect("back");
    let (toward, from_target) = (
        front.try_clone().expect("clone"),
        back.try_clone().expect("clone"),
    );
    let player: Arc<Mutex<SocketAddr>> = Arc::new(Mutex::new(addr));
    let its_address = Arc::clone(&player);
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 65_536];
        loop {
            let Ok((n, from)) = front.recv_from(&mut buf) else {
                continue;
            };
            *player.lock().expect("the player's address") = from;
            let _ = back.send_to(&buf[..n], target);
        }
    });
    let (router, line) = std::sync::mpsc::channel::<(Instant, Vec<u8>)>();
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 65_536];
        let mut free_at = Instant::now();
        loop {
            let Ok((n, _)) = from_target.recv_from(&mut buf) else {
                continue;
            };
            let now = Instant::now();
            let starts = free_at.max(now);
            let queued = (starts - now).as_secs_f64() * SLOW_LINE_BYTES_PER_S;
            if queued + n as f64 <= ROUTER_BYTES {
                free_at = starts + Duration::from_secs_f64(n as f64 / SLOW_LINE_BYTES_PER_S);
                let _ = router.send((free_at, buf[..n].to_vec()));
            } else {
                let _ = counts.fetch_add(1, Ordering::Relaxed);
            }
        }
    });
    std::thread::spawn(move || {
        for (at, packet) in line {
            std::thread::sleep(at.saturating_duration_since(Instant::now()));
            let player = *its_address.lock().expect("the player's address");
            let _ = toward.send_to(&packet, player);
        }
    });
    (addr, lost)
}

// ---- G-LINE 11: more than the line carries ----

/// What a gateway says to one player at each tick ([`more_than_the_line_carries`]).
#[derive(Clone, Copy)]
struct Says {
    who: &'static str,
    /// The picture: so many datagrams of so many bytes.
    picture: (usize, usize),
    /// The bytes of each word of a tick.
    words: fn(usize) -> Vec<usize>,
    /// Whether the game keeps the ground ahead of the line, as it does while a player lands.
    ground: bool,
}

/// What came over the slowest line, where a tick says more than it carries.
struct Came {
    /// How old each picture was when its last part came, in seconds, of those that came whole.
    whole: Vec<f64>,
    /// The most ticks from one whole picture to the next one, and from one of which a part came to the next one. The start and
    /// the end of the run count too.
    gaps: (usize, usize),
    /// Of how many pictures a part came and another one did not, and how many parts these lack together.
    broken: (usize, usize),
    /// The packets that the router threw away, and the datagrams that QUIC pushed out of its own queue.
    lost: (usize, u64),
    /// How many pictures stayed at the gateway, by the count of its mesh.
    stayed: usize,
    /// Of the hundred small datagrams that are no picture, one with each tick, how many came.
    others: usize,
    /// How old each word was when it came, in seconds, and how many were said.
    words: (Vec<f64>, usize),
    /// How many bytes of the ground came until the end of the last tick.
    ground: usize,
}

/// The gateway's node says all this to a player at each tick, a hundred ticks at twenty a second. It speaks through the
/// game's own flush. The line toward the player is the slowest one.
fn more_than_the_line_carries(says: Says) -> Came {
    const TICK: Duration = Duration::from_millis(50);
    const TICKS: usize = 100;
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-crowd-line").expect("trust");
    let (mut gate, addr) = gateway(&rt, &trust, 8, &[]);
    let id = NodeId(900);
    let (door, lost_packets) = slow_line(addr);
    let (its_door, book) = ((id, free_port()), [(GATEWAY, door)]);
    let mut player = program(&rt, &trust, its_door, &book, &[], 1, client);
    player.say(GATEWAY, 1);
    let there = run_until(&mut [&mut player, &mut gate], IN_TIME, |p| {
        p[1].heard.len() == 1
    });
    assert!(there, "the login");
    let cfg = NodeConfig {
        node_id: GATEWAY,
        kind: NodeKind::Gateway,
    };
    let Program { mesh, ctl, .. } = gate;
    let mut gate = build_app(cfg, mesh);

    let start = Instant::now();
    // The player's program reads all the time: which class, of which tick, and when.
    let mut mesh = player.mesh;
    let reads = std::thread::spawn(move || {
        let mut came = Vec::new();
        while start.elapsed() < TICK * (TICKS as u32 + 40) {
            for message in mesh.drain_inbound() {
                let Inbound::Wire { class, bytes, .. } = message else {
                    panic!("the link stands: {message:?}");
                };
                let tick = u64::from_be_bytes(bytes[..8].try_into().expect("a number"));
                came.push((class, tick as usize, bytes.len(), start.elapsed()));
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        came
    });
    let numbered = |tick: usize, size: usize| -> vd_sim::io::Bytes {
        let mut bytes = vec![0u8; size];
        bytes[..8].copy_from_slice(&(tick as u64).to_be_bytes());
        bytes.into()
    };
    let (parts, part) = says.picture;
    let (mut said, mut words_said) = (Vec::new(), 0);
    for tick in 0..TICKS {
        let mut outbox = gate.world_mut().resource_mut::<OutboundBox>();
        let place = numbered(tick, part);
        let places = (0..parts).map(|_| (MsgClass::RealmSnapshot, place.clone()));
        let words = (says.words)(tick);
        words_said += words.len();
        let words = words.into_iter();
        let words = words.map(|size| (MsgClass::Control, numbered(tick, size)));
        let other = (MsgClass::SignalDelta, numbered(tick, 20));
        let news = places.chain(words).chain([other]);
        let news = news.map(|(class, bytes)| (id, class, bytes, Durability::Ephemeral));
        outbox.0.extend(news);
        while says.ground && outbox.bulk_room(id) > 0 {
            outbox.push_bulk(id, numbered(tick, 32 * 1024));
        }
        said.push(start.elapsed());
        let report = gate.step_tick();
        assert_eq!(report.staging_shed, 0, "tick {tick}");
        let next = TICK * (tick as u32 + 1);
        std::thread::sleep(next.saturating_sub(start.elapsed()));
    }
    let came = reads.join().expect("the player's program");
    let age = |tick: usize, at: Duration| (at - said[tick]).as_secs_f64();
    let mut pictures: BTreeMap<usize, (usize, Duration)> = BTreeMap::new();
    let (mut words, mut ground, mut others) = (Vec::new(), 0, 0);
    for (class, tick, size, at) in came {
        match class {
            MsgClass::Control => words.push(age(tick, at)),
            MsgClass::Bulk => ground += usize::from(at <= TICK * TICKS as u32) * size,
            MsgClass::SignalDelta => others += 1,
            _ => {
                let (count, last) = pictures.entry(tick).or_default();
                *count += 1;
                *last = at;
            }
        }
    }
    // (Counted from one, so that the start is a picture too.)
    let gap = |pictures: &BTreeMap<usize, (usize, Duration)>| {
        let ticks = pictures.keys().map(|tick| tick + 1);
        let ticks: Vec<usize> = [0].into_iter().chain(ticks).chain([TICKS + 1]).collect();
        let most = ticks.windows(2).map(|two| two[1] - two[0]).max();
        most.expect("the start and the end")
    };
    let some = gap(&pictures);
    let lacks = pictures.values().map(|(count, _)| parts - count);
    let lacks: Vec<usize> = lacks.filter(|lacks| *lacks > 0).collect();
    pictures.retain(|_, (count, _)| *count == parts);
    let whole = pictures.iter().map(|(tick, (_, at))| age(*tick, *at));
    let whole: Vec<f64> = whole.collect();
    Came {
        whole,
        gaps: (gap(&pictures), some),
        broken: (lacks.len(), lacks.iter().sum()),
        lost: (
            lost_packets.load(Ordering::Relaxed),
            ctl.stats().datagrams_dropped_send,
        ),
        stayed: ctl.stats().pictures_left_out as usize / parts,
        others,
        words: (words, words_said),
        ground,
    }
}

/// What G-LINE 11 asks of what came over one line.
struct Asks {
    /// How many parts of its picture fill a packet of the longest size.
    fill: usize,
    /// How many pictures of a hundred come whole at least.
    whole: usize,
    /// The most ticks from one picture of which a part came to the next one.
    stands: usize,
    /// How old nine of ten words are at most, and each one, in seconds.
    words: (f64, f64),
    /// How much of the ground comes at least, as a part of all that the line carries in the time.
    ground: f64,
}

/// ★ G-LINE 11 (F8-17c, ruling PH86; the step 1 plan's §3.129; written before its run): WHERE A LINE CANNOT CARRY EVERYTHING, THE
/// PICTURES THAT GO ARE WHOLE AND YOUNG, AND NEITHER THE PICTURE NOR THE WORDS NOR THE GROUND STOP FOR EACH OTHER. The slowest line
/// carries 62 kB in a tick.
///
/// 1. A player stands in a crowd of a thousand ships: 100 kB a tick. The parts are as long as a datagram can be.
/// 2. The computer of a star system speaks to a gateway over such a line. The parts are the places of its pilots, four of
///    them fill a packet, and 4 kB of words go with each tick.
/// 3. The star system has a port full of parked ships, so its words are 16 kB a tick.
/// 4. A player flies into a port. Their picture is small, a twelfth of the line. At tick 20 the port comes, 1 MiB of words in
///    one moment.
/// 5. A player lands in a crowd. Its picture alone fills nine tenths of the line, and the game keeps the ground ahead of it.
///
/// Required, of each line: a part of a picture lacks only where the router threw its packet away. Nine of ten pictures are
/// younger than a quarter of a second when they are whole, and each one is younger than half a second. (It waits for 20 ms at
/// most, its own way over the line takes 85 ms, and the router's queue 52 ms.) From one whole picture to the next pass ten
/// ticks at most, half a second. A small datagram that is no picture goes at each tick, and only the router takes some. The
/// gateway's mesh counts each picture that stayed.
/// A picture stands for six ticks at most: half of the line carries the crowd's picture in four, and the router's losses
/// take the line's speed down for one or two more. In the port of line 4 it stands for three at most. Each word comes: nine
/// of ten within 0.42 s, and each one within half a second. That is the 100 ms and the three round trips, of 60 ms each, that
/// a word may wait, the tick until it is seen to wait, and the picture that is on the line then. The port's 1 MiB takes 0.84 s
/// of the whole line, so it may take two seconds. The ground of line 5 gets two fifths of the line at least: its half, less
/// the start, the heads of the packets and what the router threw away.
///
/// Before (RUN), QUIC held all pictures in one queue, and each one was as old as that queue was long: 2.5 s behind five seconds
/// of such a line, and the oldest 2.9 s. Few words went in what the pictures left of each packet. Beside the port 43 of the 100
/// words did not come in seven seconds. And with the words strictly before the pictures the player of line 4 saw no picture for
/// thirteen ticks.
#[test]
fn g_line_11_where_a_line_cannot_carry_everything_nothing_stops_for_the_other_things() {
    let soon = (0.42, 0.5);
    let into_a_port = |tick: usize| match tick {
        20 => vec![256 * 1024; 4],
        _ => vec![100],
    };
    let says = |who, picture, words, ground| Says {
        who,
        picture,
        words,
        ground,
    };
    let asks = |fill, (whole, stands), words, ground| Asks {
        fill,
        whole,
        stands,
        words,
        ground,
    };
    let (crowd, system) = ((91, 1_100), (295, 340));
    let lines: [(Says, Asks); 5] = [
        (
            says("a player in a crowd", crowd, |_| vec![100], false),
            asks(1, (33, 6), soon, 0.0),
        ),
        (
            says("a star system", system, |_| vec![4_000], false),
            asks(4, (33, 6), soon, 0.0),
        ),
        (
            says("a star system with a port", system, |_| vec![16_000], false),
            asks(4, (25, 6), soon, 0.0),
        ),
        (
            says("a player flies into a port", (5, 1_000), into_a_port, false),
            asks(1, (90, 3), (2.0, 2.0), 0.0),
        ),
        (
            says(
                "a player lands in a crowd",
                (51, 1_100),
                |_| vec![100],
                true,
            ),
            asks(1, (33, 6), soon, 0.4),
        ),
    ];
    let came = std::thread::scope(|scope| {
        let runs = lines.each_ref().map(|(says, _)| {
            let says = *says;
            scope.spawn(move || more_than_the_line_carries(says))
        });
        runs.map(|line| line.join().expect("a line"))
    });
    let carries = SLOW_LINE_BYTES_PER_S * 5.0; // in the hundred ticks
    let mut wrong = Vec::new();
    for ((says, asks), came) in lines.iter().zip(came) {
        let ages = |ages: &[f64]| {
            let mut ages = ages.to_vec();
            ages.sort_by(f64::total_cmp);
            let at = |part: f64| {
                let at = (ages.len().saturating_sub(1)) as f64 * part;
                ages.get(at as usize).copied().unwrap_or(f64::MAX)
            };
            (at(0.9), at(1.0))
        };
        let ((words, said), whole) = (&came.words, came.whole.len());
        let (pictures, heard) = (ages(&came.whole), ages(words));
        let ground = came.ground as f64 / carries;
        let read = format!(
            "{}: {whole} pictures of 100 whole, at most {} ticks from one to the next and {} where a part counts, nine of ten within {:.3} s, the oldest {:.3} s; {:?} broken and \
             their missing parts, {:?} packets lost by the router and datagrams by QUIC, {} stayed; {} others; {} words of {said}, nine of ten within {:.3} s, the \
             oldest {:.3} s; the ground {:.0} % of the line",
            says.who,
            came.gaps.0,
            came.gaps.1,
            pictures.0,
            pictures.1,
            came.broken,
            came.lost,
            came.stayed,
            came.others,
            words.len(),
            heard.0,
            heard.1,
            100.0 * ground
        );
        println!("[G-LINE 11] {read}");
        let is_young = |ages: (f64, f64), most: (f64, f64)| (ages.0 <= most.0) & (ages.1 <= most.1);
        let holds = [
            (whole >= asks.whole) & (came.gaps.0 <= 10),
            came.gaps.1 <= asks.stands,
            (came.broken.1 <= asks.fill * came.lost.0) & (came.lost.1 == 0),
            came.others >= 90,
            // (A picture of which the router threw away each part is in no count.)
            (98..=100).contains(&(whole + came.broken.0 + came.stayed)),
            is_young(pictures, (0.25, 0.5)),
            words.len() == *said,
            is_young(heard, asks.words),
            ground >= asks.ground,
        ];
        if holds != [true; 9] {
            wrong.push(format!("{holds:?} {read}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// ★ G-SLOW-LINE: A LANDING OVER THE SLOWEST LINE. The gateway has the ground's tiles in parts of 32 KiB, and each
/// fourth part is one of the rock's record, 512 KiB. Two parts come at each tick, about 6 MiB a second: five times what
/// the line carries. The gateway gives a part to its mesh as the game does, while no more than [`BULK_AHEAD_BYTES`]
/// wait there for this player. A pose goes out at each tick and a word on `Control` at each fifth one. Required: the
/// poses and the words do not wait for the ground, not even for one of its large parts, which takes 0.4 s on this line;
/// no part of the ground is refused; and each part that comes is young: what the player needs now stands behind some
/// seconds of the line at most, and not behind everything that was made before.
/// PREDICTED on the code before: FAILS. Its mesh says that nothing waits, so the game gives part after part until the
/// lane refuses one.
#[test]
fn g_slow_line_the_ground_stops_neither_the_poses_nor_the_words() {
    const TICK: Duration = Duration::from_millis(50);
    const TICKS: usize = 120;
    const PART: usize = 32 * 1024;
    const PARTS_A_TICK: usize = 2;
    const TICKS_A_WORD: usize = 5;
    let rt = runtime();
    let trust = ClusterTrust::generate("vd-slow-line").expect("trust");
    let (mut gate, addr) = gateway(&rt, &trust, 8, &[]);
    let id = NodeId(900);
    let (door, _) = slow_line(addr);
    let mut player = program(
        &rt,
        &trust,
        (id, free_port()),
        &[(GATEWAY, door)],
        &[],
        1,
        client,
    );
    player.say(GATEWAY, 1);
    let there = run_until(&mut [&mut player, &mut gate], IN_TIME, |p| {
        p[1].heard.len() == 1
    });
    assert!(there, "the login");

    let numbered = |n: usize, size: usize| -> vd_sim::io::Bytes {
        let mut bytes = vec![0u8; size];
        bytes[..8].copy_from_slice(&(n as u64).to_be_bytes());
        bytes.into()
    };
    let part = |n: usize| {
        let size = if n.is_multiple_of(4) {
            RECORD_PART_BYTES
        } else {
            PART
        };
        numbered(n, size)
    };
    let start = Instant::now();
    let mut said_at: Vec<Instant> = Vec::new();
    // What the gateway's game holds for the player: the parts of the ground and the words, each class in its order.
    let (mut parts, mut words) = (0usize, VecDeque::new());
    let mut given_at: Vec<Instant> = Vec::new(); // when each part went into the mesh
    let mut waits_at_most = 0usize;
    // What the player's game read: the age of each pose, of each word and of each part at its arrival, and how many
    // bytes of the ground came.
    let (mut poses, mut heard, mut ground, mut came) = (Vec::new(), Vec::new(), Vec::new(), 0usize);
    while start.elapsed() < TICK * TICKS as u32 {
        let due = TICK * said_at.len() as u32;
        if start.elapsed() >= due {
            let n = said_at.len();
            said_at.push(Instant::now());
            parts += PARTS_A_TICK;
            let _ = gate.mesh.send(id, MsgClass::Snapshot, numbered(n, 1_000)); // refused: this pose is lost
            words.extend(n.is_multiple_of(TICKS_A_WORD).then_some(n));
        }
        while words.front().is_some_and(|n| {
            gate.mesh
                .send(id, MsgClass::Control, numbered(*n, 8))
                .is_ok()
        }) {
            let _ = words.pop_front();
        }
        while (parts > 0) && gate.mesh.waiting(id, MsgClass::Bulk) < BULK_AHEAD_BYTES {
            let sent = gate.mesh.send(id, MsgClass::Bulk, part(given_at.len()));
            assert!(sent.is_ok(), "the lane has room for what the game gives");
            given_at.push(Instant::now());
            parts -= 1;
        }
        waits_at_most = waits_at_most.max(gate.mesh.waiting(id, MsgClass::Bulk));
        let _ = gate.mesh.drain_inbound();
        for message in player.mesh.drain_inbound() {
            let Inbound::Wire { class, bytes, .. } = message else {
                panic!("the link stands: {message:?}");
            };
            let n = u64::from_be_bytes(bytes[..8].try_into().expect("a number")) as usize;
            let age = |at: &[Instant]| at[n].elapsed().as_secs_f64();
            match class {
                MsgClass::Bulk => {
                    ground.push(age(&given_at));
                    came += bytes.len();
                }
                MsgClass::Snapshot => poses.push(age(&said_at)),
                _ => heard.push(age(&said_at)),
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    let oldest = |ages: &[f64]| ages.iter().copied().fold(0.0, f64::max);
    let read = format!(
        "{} poses of {TICKS}, the oldest {:.3} s; {} words of {}, the oldest {:.3} s; {} KiB of the ground, the \
         oldest part {:.3} s; at most {} KiB wait",
        poses.len(),
        oldest(&poses),
        heard.len(),
        TICKS / TICKS_A_WORD,
        oldest(&heard),
        came / 1024,
        oldest(&ground),
        waits_at_most / 1024
    );
    println!("{read}");
    let line_carries = SLOW_LINE_BYTES_PER_S * (TICK * TICKS as u32).as_secs_f64();
    assert!(
        came as f64 >= line_carries / 2.0,
        "the line is loaded: {read}"
    );
    assert!(
        poses.len() * 10 >= TICKS * 9,
        "nine poses of ten come: {read}"
    );
    assert!(oldest(&poses) <= 0.25, "and each one is fresh: {read}");
    let words = TICKS / TICKS_A_WORD;
    assert_eq!(heard.len(), words, "each word comes: {read}");
    assert!(oldest(&heard) <= 0.25, "before a large part ends: {read}");
    // What waits at most, and one large part more, over the line; and half a second for the machine.
    let ahead = (BULK_AHEAD_BYTES + RECORD_PART_BYTES) as f64;
    assert!(waits_at_most as f64 <= ahead, "the brake holds: {read}");
    let young = ahead / SLOW_LINE_BYTES_PER_S + 0.5;
    assert!(oldest(&ground) <= young, "the ground is young: {read}");
}
