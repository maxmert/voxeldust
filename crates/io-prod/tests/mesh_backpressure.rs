//! ★ THE RELIABLE LANE MUST NOT LOSE A FRAME WHEN NOBODY IS DRAINING (2026-08-29).
//!
//! THE DEFECT THIS GATE EXISTS FOR, measured on a live cluster and not argued. The gateway starts
//! accepting mesh traffic as its FIRST act, and the only place the inbound queue is emptied is the
//! first simulation tick — which is about fifty seconds later, because the gateway folds a galaxy's
//! sky in between. The queue filled and the application DISCARDED a reliable frame that QUIC had
//! delivered correctly.
//!
//! That drop was unrecoverable. This transport replays a lane only when its LINK is gone,
//! and an inbox drop leaves the link perfectly healthy — so nothing was ever
//! re-sent. The receiver honestly refused to advance its watermark past a frame it never got, and the
//! two nodes talked past the hole for the life of the process: ONE drop, then a contiguity-gap warning
//! roughly four hundred times every eight seconds, forever. No player could enter the world.
//!
//! ★ WHY `mesh_load` CANNOT CATCH THIS. In that gate the receiver's room holds the FULL backlog. That is the
//! right call for a throughput gate and it is exactly why the real
//! case is invisible there: production cannot pre-size a room to the traffic it has not seen yet.
//! So this gate fills the DEFAULT room and stalls the drain on purpose.
//!
//! THE CURE UNDER TEST: the reliable reader takes ROOM for a frame before it takes the frame, and waits when the
//! room is full. Not reading is how QUIC's flow control is applied — the sender stalls on its own
//! stream window and the frame stays inside the transport, which is where an undeliverable frame
//! belongs. Nothing is dropped, so nothing needs re-requesting.
//!
//! ★ THE WAIT ITSELF IS A CLAIM (F8-17c, ruling PH86; the step 1 plan's §3.129; FOUND by an outside reader): the queue
//! behind the room has no bound of its own, so without the wait no frame would be lost either, and a long hang of the
//! game would fill the memory of its computer. So this gate reads how much waits at the sender while nobody drains.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use vd_core::NodeId;
use vd_io_prod::mesh::{
    DEFAULT_INBOX_MAX_BYTES, DEFAULT_RETRY_BUFFER_MAX_BYTES, MeshConfig, MeshControl,
    MeshTransport, spawn_mesh,
};
use vd_io_prod::trust::ClusterTrust;
use vd_sim::io::{Inbound, MsgClass, Transport, WAITING_FRAME_BYTES};

const SENDER: NodeId = NodeId(1);
const RECEIVER: NodeId = NodeId(2);

/// How many reliable frames the sender pushes, and how long each one is. Chosen against real limits, not picked
/// (★ RESTATED by F8-17c, whose rooms count bytes and no places):
/// - ABOVE the receiver's room for words with quinn's 1.25 MB stream window beside it, so the sender's own `write_all`
///   genuinely stalls and flow control is really exercised rather than assumed;
/// - BELOW that room with the 4 MiB window of the sender's lane beside it, so the push below ends while nobody drains.
const FRAMES: u64 = 3_000;
const PAYLOAD_BYTES: usize = 6_436;
/// What quinn lets one stream carry before its other end reads.
const STREAM_WINDOW_BYTES: usize = 1_250_000;
/// What the sender says in all, and the room of the receiver.
const PUSHED: usize = FRAMES as usize * (PAYLOAD_BYTES + WAITING_FRAME_BYTES);
const ROOM: usize = DEFAULT_INBOX_MAX_BYTES as usize;
const _: () = {
    assert!(PUSHED > ROOM + STREAM_WINDOW_BYTES);
    assert!(PUSHED < ROOM + DEFAULT_RETRY_BUFFER_MAX_BYTES);
};
/// How long the receiver refuses to drain. This is the gateway's boot fold, modelled.
const STALL: Duration = Duration::from_secs(10);

fn runtime(worker_threads: usize) -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()
        .expect("tokio runtime")
}

fn reserve() -> SocketAddr {
    UdpSocket::bind("127.0.0.1:0")
        .expect("reserve port")
        .local_addr()
        .expect("addr")
}

/// Spawn one node with the DEFAULT rooms — the whole point of this gate.
fn spawn_node(
    handle: &tokio::runtime::Handle,
    trust: &ClusterTrust,
    id: NodeId,
    addr: SocketAddr,
    book: &BTreeMap<NodeId, SocketAddr>,
) -> (MeshTransport, MeshControl) {
    let cfg = MeshConfig::new(id, addr, book.clone(), 1, 0);
    spawn_mesh(handle, trust, &cfg, None).expect("mesh node")
}

#[test]
fn a_receiver_that_stalls_loses_no_reliable_frame_and_reports_no_gap() {
    let rt = runtime(4);
    let trust = ClusterTrust::generate("voxeldust").expect("trust");
    let recv_addr = reserve();
    let send_addr = reserve();

    let (mut receiver, recv_ctl) =
        spawn_node(rt.handle(), &trust, RECEIVER, recv_addr, &BTreeMap::new());
    let (mut sender, _send_ctl) = spawn_node(
        rt.handle(),
        &trust,
        SENDER,
        send_addr,
        &BTreeMap::from([(RECEIVER, recv_addr)]),
    );

    // THE SENDER PUSHES EVERYTHING while the receiver is asleep at the till.
    let payload = vec![0_u8; PAYLOAD_BYTES];
    for seq in 0..FRAMES {
        let mut body = payload.clone();
        body[..8].copy_from_slice(&seq.to_le_bytes());
        loop {
            match sender.send(RECEIVER, MsgClass::Saga, body.clone().into()) {
                Ok(_) => break,
                // The SENDER's own staging is full — that is lawful back-pressure on this side and
                // not the thing under test. Wait and retry.
                Err(_) => std::thread::sleep(Duration::from_micros(200)),
            }
        }
    }

    // ★ NOBODY DRAINS. This is the gateway's fifty-second boot fold, modelled.
    std::thread::sleep(STALL);
    // ★ WHAT DOES NOT FIT INTO THE RECEIVER'S ROOM WAITS AT THE SENDER.
    let waits = sender.waiting(RECEIVER, MsgClass::Saga);
    assert!(
        waits >= PUSHED - ROOM,
        "{waits} bytes wait at the sender, and {PUSHED} went toward a room of {ROOM}"
    );

    // Now start reading, and keep reading until everything has arrived.
    let mut seen: BTreeSet<u64> = BTreeSet::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    while seen.len() < FRAMES as usize && Instant::now() < deadline {
        for ev in receiver.drain_inbound() {
            if let Inbound::Wire { from, class, bytes } = ev {
                assert_eq!(from, SENDER);
                assert_eq!(class, MsgClass::Saga);
                let mut n = [0_u8; 8];
                n.copy_from_slice(&bytes[..8]);
                assert!(
                    seen.insert(u64::from_le_bytes(n)),
                    "a frame was delivered twice"
                );
            }
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    let stats = recv_ctl.stats();

    // ★ THE VERDICT, in two statements that fail for different reasons.
    //
    // (1) NOTHING WAS LOST. Before the cure this is where it failed: the queue held 2048 frames and 4000
    //     were sent into a receiver that read none of them.
    assert_eq!(
        seen.len(),
        FRAMES as usize,
        "{} of {FRAMES} reliable frames arrived — a stalled receiver lost {}",
        seen.len(),
        FRAMES as usize - seen.len()
    );
    // (2) AND THE TRIPWIRE NEVER FIRED. The gap counter is not a recovery path and never was — after
    //     this cure it is an assertion. A gap on a QUIC stream cannot come from the wire, so a
    //     non-zero here means we made the hole ourselves.
    assert_eq!(
        stats.gap_drop, 0,
        "a contiguity gap appeared on a QUIC stream — the wire cannot reorder, so we dropped it"
    );
}
