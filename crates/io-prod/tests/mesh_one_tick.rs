//! ★ G-LINE (the physics track's F8-17c, ruling PH86; the step 1 plan's §3.129): THE LINE BETWEEN TWO COMPUTERS TAKES
//! WHAT ONE TICK SAYS.
//!
//! The game gives the line its words once a tick, all of them in one moment. Before, each lane toward a computer had 256
//! places. What found no place waited for the next tick, and past 4 096 waiting frames the oldest went, words of
//! hand-overs among them. So a number of words bounded the game, on a line that carries a hundred times as much.
//!
//! THE LAW UNDER TEST: a queue is bounded by the bytes that wait in it, never by the number of words.
//!
//! **Example.** A thousand pilots fly near each other in System 7 and sit at one gateway. System 7's computer says 1 168
//! datagrams to that gateway in each tick. Before, 256 of them went. From some 220 pilots on, the ships and System 7
//! itself left the pilots' pictures, again and again.

use std::collections::BTreeMap;
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use vd_core::NodeId;
use vd_io_prod::mesh::{
    DEFAULT_CLIENTS_MAX, DEFAULT_RETRY_BUFFER_MAX_BYTES, MeshConfig, MeshControl, MeshTransport,
    spawn_mesh,
};
use vd_io_prod::trust::ClusterTrust;
use vd_node::app::{NodeConfig, ShardNode, build_app};
use vd_sim::capability::NodeKind;
use vd_sim::io::{Durability, Inbound, MsgClass, Transport, WAITING_FRAME_BYTES};
use vd_sim::runtime::OutboundBox;

const GATEWAY: NodeId = NodeId(2);
const SYSTEM: NodeId = NodeId(7);
const SHIP: NodeId = NodeId(9);

/// One tick of a star system with a thousand pilots of one gateway, as the cost reading of the shard says it: the parts
/// of the level, and one place for each pilot's own ship. How many, and how many bytes each.
const LEVEL: [(usize, usize); 2] = [(168, 950), (1_000, 340)];
/// The questions of one tick beside ten thousand parked ships: who serves this ship?
const QUESTIONS: (usize, usize) = (11_110, 75);
/// Words of another class in the same tick.
const WORDS: (usize, usize) = (1_000, 250);
/// Nothing here takes so long, on a loaded machine too.
const PATIENCE: Duration = Duration::from_secs(60);

/// The nodes of a test, with one runtime of its own for each of them, as in a cluster.
struct Net {
    trust: ClusterTrust,
    runtimes: Vec<tokio::runtime::Runtime>,
}

impl Net {
    fn new() -> Net {
        Net {
            trust: ClusterTrust::generate("vd-one-tick").expect("trust"),
            runtimes: Vec::new(),
        }
    }

    fn node(
        &mut self,
        id: NodeId,
        at: SocketAddr,
        book: &[(NodeId, SocketAddr)],
    ) -> (MeshTransport, MeshControl) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .expect("a runtime");
        let cfg = MeshConfig::new(id, at, book.iter().copied().collect(), 1, 0);
        let node = spawn_mesh(runtime.handle(), &self.trust, &cfg, None).expect("a mesh");
        self.runtimes.push(runtime);
        node
    }
}

fn a_port() -> SocketAddr {
    let socket = UdpSocket::bind("127.0.0.1:0").expect("a port");
    socket.local_addr().expect("its address")
}

/// The word with this number, of so many bytes.
fn word(n: usize, bytes: usize) -> Vec<u8> {
    let mut word = vec![0_u8; bytes];
    word[..8].copy_from_slice(&(n as u64).to_le_bytes());
    word
}

/// The numbers of what came from `who`, for each class in its order.
fn numbers(events: Vec<Inbound>, who: NodeId, heard: &mut BTreeMap<MsgClass, Vec<u64>>) {
    for event in events {
        if let Inbound::Wire { from, class, bytes } = event
            && from == who
        {
            let n = bytes[..8].try_into().expect("eight bytes");
            heard.entry(class).or_default().push(u64::from_le_bytes(n));
        }
    }
}

/// Wait until the peer has each reliable word of this class.
fn is_taken(node: &MeshTransport, peer: NodeId, class: MsgClass) {
    let began = Instant::now();
    while node.waiting(peer, class) > 0 {
        assert!(began.elapsed() < PATIENCE, "the peer takes nothing");
        std::thread::sleep(Duration::from_millis(1));
    }
}

/// ★ G-LINE 1: ONE TICK OF A CROWDED STAR SYSTEM GOES OUT IN THAT TICK. The line takes each word at once. Each reliable
/// one comes once and in its order, and each datagram comes.
///
/// Before (RUN), each lane had 256 places, and its task took some words out of them while the game gave the tick. So the line
/// refused 784 of the 1 168 datagrams, 9 543 of the 11 110 questions and 458 of the 1 000 other words.
#[test]
fn g_line_1_one_tick_of_a_crowded_star_system_goes_out_in_that_tick() {
    one_tick_goes_out(&LEVEL);
}

/// ★ G-LINE 4: AND ONE TICK OF A GATEWAY THAT IS FULL. A gateway serves 4 096 clients at most. All of them fly near each
/// other in System 7, so its computer says 4 784 datagrams to that gateway in one tick, 2.05 MB. Each one comes.
///
/// (QUIC holds the datagrams that wait for the line in a queue of its own, and drops the oldest ones where it is full, at
/// both ends. The library's numbers are 1 MiB and 1.25 MB.)
#[test]
fn g_line_4_one_tick_of_a_full_gateway_goes_out_in_that_tick() {
    let [(parts, part), (_, place)] = LEVEL;
    let parts = parts * DEFAULT_CLIENTS_MAX / 1_000;
    one_tick_goes_out(&[(parts, part), (DEFAULT_CLIENTS_MAX, place)]);
}

/// Give the line one tick of System 7 with this level, and hold that each word of it comes.
fn one_tick_goes_out(level: &[(usize, usize)]) {
    let mut net = Net::new();
    let gateway_at = a_port();
    let (mut gateway, heard_by) = net.node(GATEWAY, gateway_at, &[]);
    let (mut system, said_by) = net.node(SYSTEM, a_port(), &[(GATEWAY, gateway_at)]);
    // The link stands before the tick.
    let hello = system.send(GATEWAY, MsgClass::Saga, word(0, 8).into());
    hello.expect("an empty lane takes it");
    is_taken(&system, GATEWAY, MsgClass::Saga);
    assert_eq!(gateway.drain_inbound().len(), 1);

    let level = level.iter().flat_map(|(count, bytes)| vec![*bytes; *count]);
    let tick = [
        (MsgClass::RealmSnapshot, level.collect::<Vec<usize>>()),
        (MsgClass::Saga, vec![QUESTIONS.1; QUESTIONS.0]),
        (MsgClass::Control, vec![WORDS.1; WORDS.0]),
    ];
    let mut refused = Vec::new();
    for (class, words) in &tick {
        let words = words.iter().enumerate();
        let given = words.map(|(n, bytes)| system.send(GATEWAY, *class, word(n, *bytes).into()));
        refused.push(given.filter(Result::is_err).count());
    }
    assert_eq!(refused, [0, 0, 0], "what the line refused of each class");

    let (began, mut heard) = (Instant::now(), BTreeMap::new());
    let wanted: usize = tick.iter().map(|(_, words)| words.len()).sum();
    while heard.values().map(Vec::len).sum::<usize>() < wanted && began.elapsed() < PATIENCE {
        numbers(gateway.drain_inbound(), SYSTEM, &mut heard);
        std::thread::sleep(Duration::from_millis(5));
    }
    for (class, words) in &tick {
        let mut came = heard.remove(class).unwrap_or_default();
        if *class == MsgClass::RealmSnapshot {
            came.sort_unstable(); // a datagram has no order
        }
        let wanted: Vec<u64> = (0..words.len() as u64).collect();
        assert_eq!(came.len(), wanted.len(), "how many came of {class:?}");
        assert_eq!(came, wanted, "{class:?}");
    }
    let (said, heard) = (said_by.stats(), heard_by.stats());
    let lost = [
        said.datagrams_dropped_send,
        said.datagrams_dropped_no_link,
        said.pictures_left_out,
        heard.inbound_dropped_unreliable,
        heard.gap_drop,
    ];
    assert_eq!(lost, [0; 5]);
}

/// One tick of System 7 with a thousand pilots of one gateway, beside ten thousand parked ships: how many words of each
/// class. The questions come with each tenth tick.
fn a_tick(tick: u64) -> [(MsgClass, Vec<usize>); 3] {
    let level = LEVEL.iter().flat_map(|(count, bytes)| vec![*bytes; *count]);
    let questions = if tick.is_multiple_of(10) {
        QUESTIONS.0
    } else {
        0
    };
    [
        (MsgClass::RealmSnapshot, level.collect()),
        (MsgClass::Saga, vec![QUESTIONS.1; questions]),
        (MsgClass::Control, vec![WORDS.1; WORDS.0 / 10]),
    ]
}

/// System 7's node with the game's own flush, and the word that opens its link behind it.
fn a_node_that_speaks(
    system: MeshTransport,
    gateway: &mut MeshTransport,
) -> ShardNode<MeshTransport> {
    let cfg = NodeConfig {
        node_id: SYSTEM,
        kind: NodeKind::StubShard,
    };
    let mut system = build_app(cfg, system);
    says(&mut system, MsgClass::Saga, [word(0, 8)]);
    let began = Instant::now();
    let _ = system.step_tick();
    while gateway.drain_inbound().is_empty() {
        assert!(began.elapsed() < PATIENCE, "no link");
        std::thread::sleep(Duration::from_millis(1));
    }
    system
}

/// Stage these words for the gateway, as a system of the game does.
fn says(
    system: &mut ShardNode<MeshTransport>,
    class: MsgClass,
    words: impl IntoIterator<Item = Vec<u8>>,
) {
    let mut outbox = system.world_mut().resource_mut::<OutboundBox>();
    let words = words.into_iter();
    let staged = words.map(|word| (GATEWAY, class, word.into(), Durability::Ephemeral));
    outbox.0.extend(staged);
}

/// ★ G-LINE 8: THE SAME THROUGH THE GAME'S OWN FLUSH ([`vd_node::app`]), twenty ticks one after another. Each word leaves
/// in the tick in which it was said. None waits for the next tick, and none is thrown away. The gateway hears each level
/// whole, and each reliable word once and in its order.
///
/// (A tick waits here until the gateway has the one before it, so a slow machine fails nothing. How old the words get at
/// the pace of the game is a reading, below.)
#[test]
fn g_line_8_twenty_ticks_of_a_crowded_star_system_go_out_each_in_its_own_tick() {
    let mut net = Net::new();
    let gateway_at = a_port();
    let (mut gateway, heard_by) = net.node(GATEWAY, gateway_at, &[]);
    let (system, said_by) = net.node(SYSTEM, a_port(), &[(GATEWAY, gateway_at)]);
    let mut system = a_node_that_speaks(system, &mut gateway);
    let mut said: BTreeMap<MsgClass, usize> = BTreeMap::new();
    let mut heard = BTreeMap::new();
    for tick in 0..20 {
        for (class, words) in a_tick(tick) {
            let from = said.entry(class).or_default();
            let numbered = words.iter().enumerate();
            let staged = numbered.map(|(n, bytes)| word(*from + n, *bytes));
            says(&mut system, class, staged.collect::<Vec<_>>());
            *from += words.len();
        }
        let report = system.step_tick();
        let stays = [
            report.backpressured,
            report.staging_shed,
            report.unknown_peers,
        ];
        assert_eq!(stays, [0; 3], "tick {tick}: what did not leave in it");
        let (began, wanted) = (Instant::now(), said.values().sum::<usize>());
        while heard.values().map(Vec::len).sum::<usize>() < wanted {
            assert!(began.elapsed() < PATIENCE, "tick {tick} did not come whole");
            numbers(gateway.drain_inbound(), SYSTEM, &mut heard);
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    for (class, count) in said {
        let mut came = heard.remove(&class).unwrap_or_default();
        if class == MsgClass::RealmSnapshot {
            came.sort_unstable(); // a datagram has no order
        }
        assert!(came.into_iter().eq(0..count as u64), "{class:?}");
    }
    let (said, heard) = (said_by.stats(), heard_by.stats());
    let lost = [
        said.datagrams_dropped_send,
        said.datagrams_dropped_no_link,
        said.pictures_left_out,
        heard.inbound_dropped_unreliable,
        heard.gap_drop,
    ];
    assert_eq!(lost, [0; 5]);
}

/// The middle one, one in ten and the longest of these times, in milliseconds.
fn times(mut each: Vec<f64>) -> String {
    each.sort_by(f64::total_cmp);
    let at = |part: f64| each[((each.len() - 1) as f64 * part) as usize];
    format!("{:.2} / {:.2} / {:.2} ms", at(0.5), at(0.9), at(1.0))
}

/// ★ THE READING OF THE TWO AGES, at the pace of the game (ignored; `cargo test --release --test mesh_one_tick reading --
/// --ignored --nocapture`): how old is a level of the crowded star system when the gateway has it whole? And how long does a
/// word of a hand-over wait behind the eleven thousand questions that went into its own lane before it?
#[test]
#[ignore = "a reading of times on a quiet machine"]
fn reading_the_two_ages_of_a_crowds_words() {
    for (name, period) in [("20", 50), ("50", 20)] {
        let mut net = Net::new();
        let gateway_at = a_port();
        let (mut gateway, heard_by) = net.node(GATEWAY, gateway_at, &[]);
        let (system, said_by) = net.node(SYSTEM, a_port(), &[(GATEWAY, gateway_at)]);
        let mut system = a_node_that_speaks(system, &mut gateway);
        const TICKS: u64 = 200;
        const A_LEVEL: usize = LEVEL[0].0 + LEVEL[1].0;
        let start = Instant::now();
        // The gateway's side: when each level was whole, and when the last word of each tick's Saga lane came.
        let reader = std::thread::spawn(move || {
            let mut came: BTreeMap<u64, usize> = BTreeMap::new();
            let (mut whole, mut words) = (BTreeMap::new(), BTreeMap::new());
            while start.elapsed() < Duration::from_millis(period * (TICKS + 50)) {
                for event in gateway.drain_inbound() {
                    let Inbound::Wire { class, bytes, .. } = event else {
                        continue;
                    };
                    let tick = u64::from_le_bytes(bytes[..8].try_into().expect("eight bytes"));
                    let now = start.elapsed();
                    if class == MsgClass::RealmSnapshot {
                        let came = came.entry(tick).or_default();
                        *came += 1;
                        if *came == A_LEVEL {
                            whole.insert(tick, now);
                        }
                    } else if class == MsgClass::Saga {
                        words.insert(tick, now);
                    }
                }
                std::thread::sleep(Duration::from_micros(200));
            }
            (whole, words)
        });
        let (mut said, mut flush) = (BTreeMap::new(), Vec::new());
        for tick in 0..TICKS {
            for (class, words) in a_tick(tick) {
                let words = words.iter().map(|bytes| word(tick as usize, *bytes));
                says(&mut system, class, words.collect::<Vec<_>>());
            }
            says(&mut system, MsgClass::Saga, [word(tick as usize, 250)]);
            let began = start.elapsed();
            said.insert(tick, began);
            let report = system.step_tick();
            flush.push((start.elapsed() - began).as_secs_f64() * 1e3);
            assert_eq!(report.staging_shed, 0, "tick {tick}");
            let next = Duration::from_millis(period * (tick + 1));
            std::thread::sleep(next.saturating_sub(start.elapsed()));
        }
        let (whole, words) = reader.join().expect("the reader");
        let age = |came: &BTreeMap<u64, Duration>, asks: &dyn Fn(u64) -> bool| {
            let came = came.iter().filter(|(tick, _)| asks(**tick));
            times(
                came.map(|(tick, at)| (*at - said[tick]).as_secs_f64() * 1e3)
                    .collect(),
            )
        };
        println!(
            "[THE TWO AGES] {name} ticks a second, {} of {TICKS} levels whole, {} left out",
            whole.len(),
            said_by.stats().pictures_left_out as usize / A_LEVEL
        );
        println!(
            "  the flush of a tick:                                 {}",
            times(flush)
        );
        println!(
            "  a level is whole behind its tick:                    {}",
            age(&whole, &|_| true)
        );
        println!(
            "  the word of a hand-over, no question before it:      {}",
            age(&words, &|t| !t.is_multiple_of(10))
        );
        println!(
            "  the word of a hand-over behind {} questions:     {}",
            QUESTIONS.0,
            age(&words, &|t| t.is_multiple_of(10))
        );
        println!(
            "  the star system's line {:?}\n  the gateway's line {:?}",
            said_by.stats(),
            heard_by.stats()
        );
    }
}

/// ★ G-LINE 2: A NODE THAT SAYS TOO MUCH LOSES ITS OWN WORDS ALONE. The gateway's tick is late. System 7 said one tick,
/// and then a ship says 40 MB. What the gateway holds for its game has a bound, and the ship passed it, so the ship's
/// older words go. System 7's stay, and so does the newest word of the ship.
///
/// Before, the datagrams of all computers and of all clients stood in one queue of 2 048 places, and the oldest went,
/// whoever had said it. So one program that said too much took the sky of everybody else.
#[test]
fn g_line_2_a_node_that_says_too_much_loses_its_own_words_alone() {
    const SAID: usize = 40_000;
    let mut net = Net::new();
    let gateway_at = a_port();
    let (mut gateway, heard_by) = net.node(GATEWAY, gateway_at, &[]);
    let (mut system, _) = net.node(SYSTEM, a_port(), &[(GATEWAY, gateway_at)]);
    let (mut ship, _) = net.node(SHIP, a_port(), &[(GATEWAY, gateway_at)]);
    let say = |node: &mut MeshTransport, from: usize, to: usize| {
        for n in from..to {
            let began = Instant::now();
            let give = |node: &mut MeshTransport| {
                node.send(GATEWAY, MsgClass::RealmSnapshot, word(n, 1_000).into())
            };
            while give(node).is_err() {
                assert!(began.elapsed() < PATIENCE, "the line takes nothing");
                std::thread::sleep(Duration::from_micros(200));
            }
            // (A line takes only so much at one time. This one is not the thing under test.)
            if n % 500 == 499 {
                std::thread::sleep(Duration::from_millis(4));
            }
        }
        // Behind the last datagram one reliable word, so that all of them are there when it is.
        std::thread::sleep(Duration::from_millis(200));
        let given = node.send(GATEWAY, MsgClass::Saga, word(0, 8).into());
        given.expect("an empty lane takes it");
        is_taken(node, GATEWAY, MsgClass::Saga);
    };
    for node in [&mut system, &mut ship] {
        say(node, 0, 1); // the links stand
    }
    let _ = gateway.drain_inbound();
    say(&mut system, 0, 1_000);
    say(&mut ship, 0, SAID);

    let events = gateway.drain_inbound();
    let heard = [SYSTEM, SHIP].map(|who| {
        let mut heard = BTreeMap::new();
        numbers(events.clone(), who, &mut heard);
        heard.remove(&MsgClass::RealmSnapshot).unwrap_or_default()
    });
    let [of_the_system, of_the_ship] = heard;
    assert_eq!(
        of_the_system.len(),
        1_000,
        "what is here of System 7's tick"
    );
    assert_eq!(of_the_ship.last(), Some(&(SAID as u64 - 1)));
    let lost = heard_by.stats().inbound_dropped_unreliable;
    assert!(lost > 0, "the ship passed no bound: the test says nothing");
    assert!(of_the_ship.len() < SAID);
}

/// ★ G-LINE 3: A PEER THAT TAKES NOTHING HOLDS NO MORE THAN THE WINDOW. Nobody answers at the gateway's door. The lane takes
/// words up to its window in bytes, and it refuses the next one.
///
/// Before (RUN), it refused the 411th, with a tenth of the window in use.
#[test]
fn g_line_3_a_peer_that_takes_nothing_holds_no_more_than_the_window() {
    const BYTES: usize = 1_000;
    let mut net = Net::new();
    let silent = UdpSocket::bind("127.0.0.1:0").expect("a door that answers nothing");
    let at = silent.local_addr().expect("its address");
    let (mut system, _) = net.node(SYSTEM, a_port(), &[(GATEWAY, at)]);
    let mut taken = 0;
    while system
        .send(GATEWAY, MsgClass::Saga, word(taken, BYTES).into())
        .is_ok()
    {
        taken += 1;
    }
    let weight = BYTES + WAITING_FRAME_BYTES;
    assert_eq!(taken, DEFAULT_RETRY_BUFFER_MAX_BYTES / weight);
    let waits = system.waiting(GATEWAY, MsgClass::Saga);
    assert_eq!(waits, taken * weight);
}
