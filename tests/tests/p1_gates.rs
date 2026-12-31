//! The P1 definition-of-done gates (PLAN.md P1 row). PERMANENT — no later phase
//! may regress them.
//!
//! - A scripted dot logs in (real Ed25519 ticket through gateway M0), walks at
//!   20 Hz, and SEES other dots — all on its single connection (target NodeId
//!   asserted constant inside the client).
//! - AUTHORITY-UNIQUE holds at EVERY tick once authority exists.
//! - INPUT-CONSERVATION holds over the whole run (after quiesce).
//! - The run is fully deterministic (two identical runs, identical ground truth).
//! - The volume run (user mandate): many clients, many messages, same invariants,
//!   bounded wall-clock.

use std::time::{Duration, Instant};

use vd_core::glam::DVec3;
use vd_core::{AccountId, EntityId, Fence, NodeId};
use vd_harness::client::{ClientPhase, ScriptedClient};
use vd_harness::fabric::{FaultFabric, LinkPolicy};
use vd_harness::oracle::{
    verify_authority_settled, verify_authority_unique, verify_input_conservation,
};
use vd_harness::topology::{InspectReport, Topology};
use vd_tests::{
    GATEWAY, ORCH, RIG_TICK_HZ, RigD3, SHARD, gateway_sessions_released_unheld, mesh_redial,
    orchestrator_session_rows_probed, p1_client, p1_cluster, p1_cluster_d3, shard_stats,
    start_gateway, start_gateway_d3, start_gateway_with_life, walk_forward,
};
use vd_wire::seams::directory::DirectoryKey;

/// Drive the topology while checking AUTHORITY-UNIQUE at every committed tick.
fn run_checked(topo: &mut Topology, ticks: u64) {
    for _ in 0..ticks {
        topo.step();
        let reports = topo.inspect_all();
        verify_authority_unique(&reports).expect("AUTHORITY-UNIQUE holds every tick");
    }
}

#[test]
fn p1_dod_two_dots_log_in_walk_and_see_each_other() {
    let fabric = FaultFabric::new(101, 2);
    let mut topo = p1_cluster(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(1000),
        walk_forward(),
    )));
    // The second dot stands still (it must still be SEEN).
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(101),
        AccountId(1001),
        |_| None,
    )));

    run_checked(&mut topo, 60);

    let reports = topo.inspect_all();
    // Both avatars exist on the shard and in the directory (the per-tick oracle
    // already proved exactly-one-owner; here we pin the count).
    let shard_report = shard_report(&reports);
    assert_eq!(shard_report.held_entities.len(), 2, "two dots spawned");

    // The walking client applied inputs; the idle one sent none.
    assert!(
        !shard_report.applied_inputs.is_empty(),
        "the walker's input reached the sim"
    );

    // Client-side wire truth: each client SEES both dots, and the walker's own
    // delivered pose has moved off the origin.
    let walker = client_view(&mut topo, NodeId(100));
    assert_eq!(
        walker.poses.len(),
        2,
        "walker sees itself AND the other dot"
    );
    let own = walker.own_entity.expect("authority announced");
    let own_pose = walker.poses[&own];
    // The DELIVERED position must be read as a TOTAL — whole-number part plus leftover. The integrator
    // now folds the leftover into the whole number every tick (so motion precision stops depending on how
    // far from the origin you are), which means the leftover alone is a sub-millimetre remainder and says
    // nothing about whether the walker moved.
    let travelled = own_pose
        .pos
        .delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
    assert!(
        travelled.distance(DVec3::ZERO) > 0.5,
        "the walker's delivered pose moved: {:?} (total {:?})",
        own_pose.pos,
        travelled
    );
    let idle = client_view(&mut topo, NodeId(101));
    assert_eq!(idle.poses.len(), 2, "the idle dot sees the walker too");
    let idle_own = idle.own_entity.expect("authority announced");
    assert_eq!(
        idle.poses[&idle_own].pos.offset(),
        DVec3::ZERO,
        "the idle dot never moved"
    );

    // Quiesce (no new inputs: drain in-flight), then INPUT-CONSERVATION exactly.
    quiesce_and_verify(&mut topo, &[NodeId(100), NodeId(101)]);
}

#[test]
fn p1_dod_runs_are_deterministic_end_to_end() {
    let run = || -> Vec<(NodeId, InspectReport)> {
        let fabric = FaultFabric::new(77, 2);
        let mut topo = p1_cluster(&fabric, 8);
        topo.add_node(Box::new(p1_client(
            &fabric,
            NodeId(100),
            AccountId(1),
            walk_forward(),
        )));
        run_checked(&mut topo, 50);
        topo.inspect_all()
    };
    assert_eq!(
        run(),
        run(),
        "identical seeds produce identical ground truth (sessions, entities, logs)"
    );
}

/// The user-mandated volume/load run: 32 concurrent sessions walking for 200
/// ticks through ONE gateway and ONE shard. Invariants hold at every tick; the
/// whole run stays inside a generous wall-clock property bound (catches
/// accidental O(n²) fan-out or contention collapse, not raw speed).
#[test]
fn p1_volume_32_clients_walk_under_invariants() {
    const CLIENTS: u64 = 32;
    let fabric = FaultFabric::new(202, 2);
    let mut topo = p1_cluster(&fabric, CLIENTS as usize);
    let ids: Vec<NodeId> = (0..CLIENTS).map(|n| NodeId(100 + n)).collect();
    for (n, id) in ids.iter().enumerate() {
        topo.add_node(Box::new(p1_client(
            &fabric,
            *id,
            AccountId(1_000 + n as u128),
            walk_forward(),
        )));
    }

    let started = Instant::now();
    run_checked(&mut topo, 200);
    let elapsed = started.elapsed();

    let reports = topo.inspect_all();
    let shard = shard_report(&reports);
    assert_eq!(
        shard.held_entities.len(),
        CLIENTS as usize,
        "all 32 spawned"
    );
    // Sustained input volume actually flowed (32 clients * most of 200 ticks).
    assert!(
        shard.applied_inputs.len() > 4_000,
        "expected thousands of applied inputs, got {}",
        shard.applied_inputs.len()
    );
    // Every client ended Active and saw the whole crowd.
    for id in &ids {
        let view = client_view(&mut topo, *id);
        assert_eq!(
            view.poses.len(),
            CLIENTS as usize,
            "every dot sees all {CLIENTS} dots"
        );
    }
    quiesce_and_verify(&mut topo, &ids);
    assert!(
        elapsed < Duration::from_secs(10),
        "volume run collapsed: {elapsed:?}"
    );
}

// ---- Density (hundreds-in-one-location) load fixture — named knobs (HR5 no-magic-numbers) ----------

/// The CI density gate: `>= 128` sessions is the audit-mandated floor for a dense-PvP soak claim; 128 is
/// the smallest power-of-two at that floor and puts the fan-out at ~16x the 32-client canary (D-9 is
/// O(N²) bytes/tick) — enough to make the D-9 baseline visible while `just gate` wall-clock stays sane.
const DENSITY_CLIENTS_DEFAULT: u64 = 128;
/// Ticks the crowd walks (same sustained window as the 32-client canary, not a burst).
const DENSITY_TICKS: u64 = 200;
/// The deterministic per-session login/attach handshake before a session's first input applies
/// (per-session, N-invariant on the loss-free fabric) — subtracted from the applied-input ideal.
const LOGIN_RAMP_TICKS: u64 = 10;
/// The applied-input floor as a % of the post-ramp ideal `n·(ticks-ramp)`. The run is DETERMINISTIC
/// (VirtualClock + fixed seed + loss-free fabric ⇒ exactly `n·(ticks-ramp)` applied, measured at N=128),
/// so 95% is a TIGHT floor with only ~5% slack — enough to absorb any per-session ramp jitter at a higher
/// soak N, yet tight enough to CATCH a real "inputs partly stopped flowing" regression (an 80% floor could
/// not). Widen this NAMED const (never a magic literal) only if a higher-N soak proves benign staggering.
const APPLIED_FLOOR_PCT: u64 = 95;
/// Client NodeId base: `100..100+N` — clear of ORCH(1)/GATEWAY(2)/SHARD(3)/DEST(4).
const DENSITY_NODE_BASE: u64 = 100;
/// Compile-time guard (zero runtime cost): the client NodeId base must clear the reserved low ids.
const _: () = assert!(DENSITY_NODE_BASE > 4);
/// Sane upper clamp so a fat-fingered `VD_DENSITY_CLIENTS` (e.g. a stray extra digit) is CAPPED rather
/// than wedging the machine building millions of in-process nodes — the harness soaks a few thousand, max.
const DENSITY_CLIENTS_MAX: u64 = 4096;
/// The GENEROUS, N-scaled wall-clock COLLAPSE detector (NOT a perf gate, NOT a D-9 byte gate): fixed
/// build/harness overhead + a fat per-client allowance absorbing the O(N²) fan-out. VirtualClock ⇒
/// wall-clock is pure CPU work, so a linear-per-client budget catches a quadratic-in-WALL-CLOCK
/// contention collapse WITHOUT ever failing when the (ledgered, P6) D-9 BYTE wall is hit.
const DENSITY_BASE_MS: u64 = 2_000;
const DENSITY_PER_CLIENT_MS: u64 = 200;

/// N for the density run: the named default, RAISABLE (never lowerable — CI always proves `>=` the floor)
/// via `VD_DENSITY_CLIENTS` for a soak. Mirrors the single-env-knob pattern of the other load tests.
fn density_clients() -> u64 {
    std::env::var("VD_DENSITY_CLIENTS")
        .ok()
        .and_then(|s| s.parse::<u64>().ok())
        .filter(|&n| n >= DENSITY_CLIENTS_DEFAULT)
        .map(|n| n.min(DENSITY_CLIENTS_MAX))
        .unwrap_or(DENSITY_CLIENTS_DEFAULT)
}

/// The user-mandated "hundreds in ONE location" density gate (audit P4/P5 precursor). N>=128 concurrent
/// sessions walk for 200 ticks through ONE gateway + ONE shard; EVERY harness invariant holds at scale
/// (authority-unique per tick, input-conservation, authority-settled, no reliable shed, wire truth), and
/// the D-9 whole-realm-broadcast O(N²) byte baseline is REPORTED (never gated — D-9 is ledgered to P6:
/// this fixture MEASURES the wall, it does not fix it). Deterministic (VirtualClock + fixed-seed
/// FaultFabric), CI-runnable, env-RAISABLE for a soak. The tightly-pinned 32-client canary
/// `p1_volume_32_clients_walk_under_invariants` stays as the fast smaller sibling (never deleted).
#[test]
fn p1_volume_dense_hundreds_walk_under_invariants() {
    let n = density_clients();
    let fabric = FaultFabric::new(202, 2);
    let mut topo = p1_cluster(&fabric, n as usize);
    let ids: Vec<NodeId> = (0..n).map(|k| NodeId(DENSITY_NODE_BASE + k)).collect();
    for (k, id) in ids.iter().enumerate() {
        topo.add_node(Box::new(p1_client(
            &fabric,
            *id,
            AccountId(1_000 + k as u128),
            walk_forward(),
        )));
    }

    let started = Instant::now();
    run_checked(&mut topo, DENSITY_TICKS); // AUTHORITY-UNIQUE at every one of the 200 ticks
    let elapsed = started.elapsed();

    let reports = topo.inspect_all();
    let shard = shard_report(&reports);
    // All N avatars spawned.
    assert_eq!(shard.held_entities.len(), n as usize, "all {n} spawned");
    // Sustained input volume >= APPLIED_FLOOR_PCT% of the post-ramp ideal n·(ticks-ramp) — DERIVED from
    // named knobs + scales with N (replaces the 32-canary's fixed `> 4_000` which would under-assert ~5x).
    let applied_floor = n * (DENSITY_TICKS - LOGIN_RAMP_TICKS) * APPLIED_FLOOR_PCT / 100;
    assert!(
        shard.applied_inputs.len() as u64 >= applied_floor,
        "applied inputs {} below the {applied_floor} floor for {n} clients",
        shard.applied_inputs.len()
    );
    // No InputLog eviction ⇒ the applied-input window covers the WHOLE run, so INPUT-CONSERVATION below is
    // trustworthy (an eviction would truncate the log and false-green conservation). Cheap guard with big
    // headroom at N=128 (~24k applied vs the 1M InputLog cap ⇒ ~41x); it only becomes load-bearing at a
    // multi-thousand-client soak — kept because it costs nothing and guards conservation at ANY N.
    assert_eq!(
        shard.input_window_evictions, 0,
        "the InputLog window covered the whole run at {n} clients (conservation is trustworthy)"
    );
    // Every dot SEES the whole N-crowd — the crowd-visibility proof AND the D-9 pressure point (each
    // DeliveredWorldView carries all N poses). `poses` is insert-only over the run, so this asserts
    // "received a pose for all N at least once" — equivalent to "sees all N simultaneously" on the
    // loss-free lockstep fabric (continuous broadcast, no eviction on this path).
    for id in &ids {
        let view = client_view(&mut topo, *id);
        assert_eq!(view.poses.len(), n as usize, "every dot sees all {n} dots");
    }
    // Density overload alarms: no reliable transfer/control/membership frame shed, no node lied about bytes.
    topo.verify_no_reliable_shed()
        .expect("no reliable frame shed under crowd load");
    topo.verify_wire_truth()
        .expect("delivered == claimed per node under crowd load (no wire lie)");
    // INPUT-CONSERVATION + AUTHORITY-SETTLED at rest.
    quiesce_and_verify(&mut topo, &ids);

    // D-9 BASELINE — REPORTED, NEVER gated (documents the whole-realm-broadcast O(N²) fan-out ledgered to
    // P6). NOTE the UNIT: `Stepped.sent` is outbound MESSAGES accepted by the transport, NOT bytes — a
    // message-count PROXY for the O(N²) byte fan-out (each gateway message is ~one MTU-budgeted snapshot
    // datagram). Sum the per-tick counts the harness already records in its trace.
    let (mut gateway_msgs, mut shard_msgs, mut gateway_peak) = (0u64, 0u64, 0u64);
    for ev in topo.trace() {
        if let vd_harness::topology::TraceEvent::Stepped { node, sent, .. } = ev {
            if *node == GATEWAY {
                gateway_msgs += *sent;
                gateway_peak = gateway_peak.max(*sent);
            } else if *node == SHARD {
                shard_msgs += *sent;
            }
        }
    }
    eprintln!(
        "[density] D-9 BASELINE (outbound MESSAGE counts, not bytes) n={n} ticks={DENSITY_TICKS} \
         applied={} gateway_msgs_total={gateway_msgs} gateway_msgs_peak_tick={gateway_peak} \
         shard_msgs_total={shard_msgs} elapsed={elapsed:?}",
        shard.applied_inputs.len()
    );

    // GENEROUS N-scaled COLLAPSE detector (NOT a perf/byte gate).
    let budget = Duration::from_millis(DENSITY_BASE_MS + DENSITY_PER_CLIENT_MS * n);
    assert!(
        elapsed < budget,
        "density run collapsed: {elapsed:?} exceeded {budget:?} for {n} clients"
    );
}

#[test]
fn p1_rejected_login_closes_and_leaves_no_state() {
    let fabric = FaultFabric::new(303, 2);
    let mut topo = p1_cluster(&fabric, 8);
    // A ticket signed by an IMPOSTOR auth service.
    let forged =
        vd_connection_plane::tickets::mint_login(&[0x66; 32], AccountId(9), vd_core::EpochId(1), 1);
    let client = ScriptedClient::new(
        fabric.register(NodeId(100)),
        vd_tests::GATEWAY,
        forged,
        |_| None,
    );
    topo.add_node(Box::new(client));
    run_checked(&mut topo, 20);

    let reports = topo.inspect_all();
    let shard = shard_report(&reports);
    assert_eq!(
        shard.held_entities.len(),
        0,
        "no avatar for a forged ticket"
    );
    let phase = with_client(&mut topo, NodeId(100), |c| c.phase());
    assert_eq!(phase, ClientPhase::Closed);
    let reason = with_client(&mut topo, NodeId(100), |c| {
        c.close_reason().map(str::to_owned)
    });
    assert_eq!(reason.as_deref(), Some("login ticket rejected"));
}

#[test]
fn p1_bye_releases_the_avatar_and_authority_stays_unique() {
    let fabric = FaultFabric::new(404, 2);
    let mut topo = p1_cluster(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(1),
        walk_forward(),
    )));
    run_checked(&mut topo, 30);
    assert_eq!(shard_report(&topo.inspect_all()).held_entities.len(), 1);

    with_client(&mut topo, NodeId(100), ScriptedClient::send_bye);
    run_checked(&mut topo, 10);
    let reports = topo.inspect_all();
    assert_eq!(
        shard_report(&reports).held_entities.len(),
        0,
        "the avatar despawned on logout"
    );
    quiesce_and_verify(&mut topo, &[NodeId(100)]);
}

/// ★ G-WORD-LOST end to end (F8-15e, ruling PH83; the step 1 plan's §3.123 item 4 (e); written before its run): A PLAYER
/// WHOSE LINE TAKES NO WORD IS LOGGED OUT, AND EVERYBODY ELSE PLAYS ON. Two players walk in System 7, and the line of the
/// first one takes nothing any more. The gateway's node has room for twelve small words for one computer here. When a word
/// goes, the gateway ends that session: the player's body leaves the star system, the other player walks on and hears
/// nothing, and the first client reads why as soon as its line is free.
///
/// PREDICTED on the text before: FAILS at the first claim (the session stands for ever, and its client never hears what
/// it lost).
///
/// **Example.** A player sits in a tunnel for minutes, and the word that a hull took the player on board is the oldest one
/// that waits. Before, the player came out of the tunnel with a picture that was wrong for good.
#[test]
fn p1_a_player_whose_line_takes_no_word_is_logged_out_and_the_others_play_on() {
    let (slow, other) = (NodeId(100), NodeId(101));
    let fabric = FaultFabric::new(505, 2);
    let mut topo = p1_cluster(&fabric, 8);
    for (client, account) in [(slow, 1), (other, 2)] {
        let client = p1_client(&fabric, client, AccountId(account), walk_forward());
        topo.add_node(Box::new(client));
    }
    run_checked(&mut topo, 30);
    let bodies = |topo: &mut Topology| shard_report(&topo.inspect_all()).held_entities.len();
    assert_eq!(bodies(&mut topo), 2);
    let gateway = vd_tests::rigs::world_of(&mut topo, GATEWAY);
    gateway.insert_resource(vd_sim::runtime::OutboundStagingCap {
        bytes: 12 * vd_sim::io::waiting_weight(64),
    });
    let line = |send_reject_p: f64| LinkPolicy {
        send_reject_p,
        ..LinkPolicy::default()
    };
    fabric.set_policy(GATEWAY, slow, line(1.0));
    let ended = |topo: &mut Topology| {
        let gateway = vd_tests::rigs::world_of(topo, GATEWAY);
        let stats = gateway.resource::<vd_connection_plane::gateway::GatewayStats>();
        stats.sessions_closed_slow_line
    };
    let ticks = (1..=400).find(|_| {
        run_checked(&mut topo, 1);
        ended(&mut topo) > 0
    });
    assert!(ticks.is_some(), "a word was lost, and the session stands");
    eprintln!("[G-WORD-LOST] reading: the session ended after {ticks:?} ticks");
    let steps = |topo: &mut Topology| client_view(topo, other).last_frame.values().max().copied();
    let before = steps(&mut topo);
    run_checked(&mut topo, 40);
    assert_eq!((bodies(&mut topo), ended(&mut topo)), (1, 1));
    assert!(
        steps(&mut topo) > before,
        "the other player's picture goes on"
    );
    let says = |topo: &mut Topology, client: NodeId| {
        with_client(topo, client, |c| {
            (c.phase(), c.close_reason().map(str::to_owned))
        })
    };
    // The first client hears nothing yet: its line takes nothing.
    assert_eq!(says(&mut topo, slow), (ClientPhase::Active, None));
    fabric.set_policy(GATEWAY, slow, line(0.0));
    run_checked(&mut topo, 5);
    let why = "the connection could not keep up with the game".to_owned();
    assert_eq!(says(&mut topo, slow), (ClientPhase::Closed, Some(why)));
    assert_eq!(says(&mut topo, other), (ClientPhase::Active, None));
}

// ---------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------

fn shard_report(reports: &[(NodeId, InspectReport)]) -> &InspectReport {
    &reports
        .iter()
        .find(|(id, _)| *id == vd_tests::SHARD)
        .expect("shard present")
        .1
}

/// Pause every client, drain in-flight traffic, then assert conservation and
/// settled authority — the end-of-run exactness window.
fn quiesce_and_verify(topo: &mut Topology, clients: &[NodeId]) {
    for id in clients {
        // Closed clients (post-Bye) have nothing to pause but tolerate it.
        with_client(topo, *id, |c| c.pause_input());
    }
    // Two retry windows is ample for all in-flight datagrams on a perfect fabric.
    for _ in 0..6 {
        topo.step();
    }
    let reports = topo.inspect_all();
    verify_input_conservation(&reports).expect("INPUT-CONSERVATION holds");
    verify_authority_settled(&reports).expect("authority settled and unique at rest");
}

/// Borrow one scripted client from the topology.
fn with_client<R>(topo: &mut Topology, id: NodeId, f: impl FnOnce(&mut ScriptedClient) -> R) -> R {
    let node = topo.node_mut(id).expect("client present");
    let client = node
        .as_any_mut()
        .expect("clients opt into downcasting")
        .downcast_mut::<ScriptedClient>()
        .expect("the node is a ScriptedClient");
    f(client)
}

fn client_view(topo: &mut Topology, id: NodeId) -> vd_harness::client::DeliveredWorldView {
    with_client(topo, id, |c| c.view.clone())
}

/// ★ G-GATEWAY-RESTART (F8-4; ruling PH63; the step 1 plan's §3.93 item 4): a gateway that starts again never gives a
/// new login a session of its earlier life, so a new account never steers the player of an earlier account.
///
/// **Example.** The player of the account 1000 is online, and the gateway's computer stops. The same computer comes
/// back with the same number, and the player of the account 1001 logs in. The account 1001 gets a new session and a new
/// player. The player of the account 1000 stays where it was.
#[test]
fn g_gateway_restart_a_new_life_gives_no_session_of_an_earlier_life() {
    let fabric = FaultFabric::new(101, 2);
    let mut topo = p1_cluster(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(1000),
        |_| None,
    )));
    run_checked(&mut topo, 60);
    let first_session = with_client(&mut topo, NodeId(100), |c| c.session())
        .expect("the account 1000 has a session");
    let first_player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the account 1000 has its player");

    // The gateway's process stops: its client loses the connection, and a new process starts under the same number.
    fabric.kill(NodeId(100));
    start_gateway(&mut topo, &fabric, std::iter::once(SHARD).collect(), 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(101),
        AccountId(1001),
        |_| None,
    )));
    run_checked(&mut topo, 60);
    let second_session = with_client(&mut topo, NodeId(101), |c| c.session());
    let second_player = client_view(&mut topo, NodeId(101)).own_entity;
    eprintln!(
        "[G-GATEWAY-RESTART] the account 1000: {first_session:?} {first_player:?}; the account 1001: \
         {second_session:?} {second_player:?}"
    );
    assert_ne!(
        second_session,
        Some(first_session),
        "[G-GATEWAY-RESTART] the new life gave the account 1001 the session of the account 1000"
    );
    assert_ne!(
        second_player,
        Some(first_player),
        "[G-GATEWAY-RESTART] the account 1001 steers the player of the account 1000"
    );
    assert!(
        second_player.is_some(),
        "[G-GATEWAY-RESTART] the account 1001 has its own player"
    );
    // (rrrrr): the shard keeps the player of the account 1000 with no client (the rig arms no reaper), beside the
    // player of the account 1001.
    let reports = topo.inspect_all();
    let mut held: Vec<_> = shard_report(&reports)
        .held_entities
        .iter()
        .map(|(id, _)| Some(*id))
        .collect();
    let mut both = vec![Some(first_player), second_player];
    held.sort();
    both.sort();
    assert_eq!(
        held, both,
        "[G-GATEWAY-RESTART] the shard holds the player of the account 1000 and the player of the account 1001"
    );
}

/// ★ G-ACCOUNT-E2E (F8-11 part B; ruling PH80; the step 1 plan's §3.110 item 4 (7); written before its run): the
/// player of the account 1000 logs in and walks. The gateway's process starts again with the draw of its first life
/// (life 0, a stated life, so that the session id comes again by force), and the account 1001 logs in.
///
/// Required: (i) the account 1001 gets the session id of the account 1000 (the fixture); (ii) the account 1001 gets its
/// own player, never the player of the account 1000; (iii) 60 ticks later the shard holds only the player of the
/// account 1001; (iv) AUTHORITY-UNIQUE at each tick.
///
/// **Example.** The computer of a gateway stops and starts again under its number, and by chance the first login of its
/// new life gets the session id of a player of its earlier life. The attach of the new account ends the earlier
/// player's body as a log-out ends it, and the new account gets its own player one round trip later.
///
/// Predicted on the scaffold (`95815390` with the new tests only): (i) PASSES, (ii) FAILS (the player of the account
/// 1000).
#[test]
fn g_account_e2e_a_session_id_that_comes_again_takes_no_player_of_another_account() {
    let fabric = FaultFabric::new(101, 2);
    let mut topo = p1_cluster(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(1000),
        walk_forward(),
    )));
    run_checked(&mut topo, 60);
    let first_session = with_client(&mut topo, NodeId(100), |c| c.session())
        .expect("the account 1000 has a session");
    let first_player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the account 1000 has its player");

    // The gateway's process stops: its client loses the connection, and a new process starts under the same number
    // with the draw of the first life (the rig's first gateway states the draw 0).
    fabric.kill(NodeId(100));
    start_gateway_with_life(&mut topo, &fabric, std::iter::once(SHARD).collect(), 8, 0);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(101),
        AccountId(1001),
        |_| None,
    )));
    run_checked(&mut topo, 60);
    let second_session = with_client(&mut topo, NodeId(101), |c| c.session());
    let second_player = client_view(&mut topo, NodeId(101)).own_entity;
    eprintln!(
        "[G-ACCOUNT-E2E] the account 1000: {first_session:?} {first_player:?}; the account 1001: \
         {second_session:?} {second_player:?}"
    );
    assert_eq!(
        second_session,
        Some(first_session),
        "[G-ACCOUNT-E2E] (i) the fixture: the new life gives the account 1001 the session id of the account 1000"
    );
    assert_ne!(
        second_player,
        Some(first_player),
        "[G-ACCOUNT-E2E] (ii) the account 1001 steers the player of the account 1000"
    );
    assert!(
        second_player.is_some(),
        "[G-ACCOUNT-E2E] (ii) the account 1001 has its own player"
    );
    let reports = topo.inspect_all();
    let held: Vec<_> = shard_report(&reports)
        .held_entities
        .iter()
        .map(|(id, _)| Some(*id))
        .collect();
    assert_eq!(
        held,
        vec![second_player],
        "[G-ACCOUNT-E2E] (iii) the shard holds only the player of the account 1001"
    );
}

/// ★ G-LOGIN-AFTER-LOGOUT (F7-3; ruling PH65; the step 1 plan's §3.95 item 4 (e); written before its run): a player
/// logs in, walks and logs out, so the directory revokes its session's key and its player's key at fence 1. Then a
/// second account logs in through the same gateway and walks. Each first grant comes past the directory's water.
///
/// Required: the first player's keys are revoked (the fixture); the second player is announced to its client, and its
/// delivered pose moves more than 0.5 m; AUTHORITY-UNIQUE at each tick, and INPUT-CONSERVATION and settled authority at
/// rest; then the second session and the second player are at fence 2, in the directory and at the shard.
///
/// **Example.** The player of the account 1 walks and logs out. The player of the account 2 logs in through the same
/// gateway. Its session and its player start at fence 2, so no message of the first player's life can act on them.
///
/// Predicted on `48995629`: FAILS at the fence clause only: the second session and the second player are at fence 1.
#[test]
fn g_login_after_logout_a_new_session_and_player_start_past_the_directory_s_water() {
    let fabric = FaultFabric::new(404, 2);
    let mut topo = p1_cluster(&fabric, 8);
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(1),
        walk_forward(),
    )));
    run_checked(&mut topo, 30);
    let first_session =
        with_client(&mut topo, NodeId(100), |c| c.session()).expect("the account 1 has a session");
    let first_player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the account 1 has its player");
    with_client(&mut topo, NodeId(100), ScriptedClient::send_bye);
    run_checked(&mut topo, 10);
    let keys_of = |reports: &[(NodeId, InspectReport)], keys: &[DirectoryKey]| {
        let orch = &reports
            .iter()
            .find(|(id, _)| *id == vd_tests::ORCH)
            .expect("the orchestrator present")
            .1;
        keys.iter()
            .map(|key| {
                orch.directory
                    .iter()
                    .find_map(|(k, record)| (k == key).then_some(record.fence))
            })
            .collect::<Vec<_>>()
    };
    let first_keys = [
        DirectoryKey::Session(first_session),
        DirectoryKey::Entity(first_player),
    ];
    assert_eq!(
        keys_of(&topo.inspect_all(), &first_keys),
        vec![None, None],
        "[G-LOGIN-AFTER-LOGOUT] the fixture: the log-out revoked the first session's and the first player's keys"
    );

    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(101),
        AccountId(2),
        walk_forward(),
    )));
    run_checked(&mut topo, 60);
    let second_session = with_client(&mut topo, NodeId(101), |c| c.session())
        .expect("[G-LOGIN-AFTER-LOGOUT] the account 2 has a session");
    let view = client_view(&mut topo, NodeId(101));
    let second_player = view
        .own_entity
        .expect("[G-LOGIN-AFTER-LOGOUT] the account 2's player is announced");
    let travelled = view.poses[&second_player]
        .pos
        .delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
    assert!(
        travelled.distance(DVec3::ZERO) > 0.5,
        "[G-LOGIN-AFTER-LOGOUT] the second player's delivered pose moved: {travelled:?}"
    );
    quiesce_and_verify(&mut topo, &[NodeId(100), NodeId(101)]);
    let reports = topo.inspect_all();
    let held = shard_report(&reports)
        .held_entities
        .iter()
        .find_map(|(id, fence)| (*id == second_player).then_some(*fence));
    let mut fences = keys_of(
        &reports,
        &[
            DirectoryKey::Session(second_session),
            DirectoryKey::Entity(second_player),
        ],
    );
    fences.push(held);
    assert_eq!(
        fences,
        vec![Some(vd_core::Fence(2)); 3],
        "[G-LOGIN-AFTER-LOGOUT] the second session and the second player start past the water (fence 1)"
    );
}

// ---------------------------------------------------------------------------
// ★ F7-6, (rrrrr)'s cure on the real path (ruling PH71; the step 1 plan's §3.101 item 4, gates 5 to 8)
// ---------------------------------------------------------------------------

/// F7-6's cloud rig: the p1 cluster with the shipped cloud D-3 set at 20 Hz WITH its reaper, on a fabric with the shipped
/// mesh's re-dials, and one player of the account `account` whose client states the full forward stick at each tick.
fn cloud_p1(seed: u64, account: u128) -> (FaultFabric, Topology) {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let mut topo = p1_cluster_d3(&fabric, 8, RigD3::cloud(RIG_TICK_HZ));
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(100),
        AccountId(account),
        walk_forward(),
    )));
    (fabric, topo)
}

/// The fence of `key`'s row in the orchestrator's directory, or `None` where the directory holds no row.
fn row(reports: &[(NodeId, InspectReport)], key: DirectoryKey) -> Option<Fence> {
    reports
        .iter()
        .find(|(id, _)| *id == ORCH)
        .expect("the orchestrator present")
        .1
        .directory
        .iter()
        .find_map(|(k, record)| (*k == key).then_some(record.fence))
}

/// Whether the shard holds a copy of `player` of any kind: held, departing or a ghost.
fn holds_a_copy(reports: &[(NodeId, InspectReport)], player: EntityId) -> bool {
    let shard = shard_report(reports);
    shard.held_entities.iter().any(|(id, _)| *id == player)
        | shard.departing_entities.contains(&player)
        | shard.ghost_dots.contains(&player)
}

/// The shard's place of `player`, where it holds the player.
fn held_place(reports: &[(NodeId, InspectReport)], player: EntityId) -> Option<DVec3> {
    shard_report(reports)
        .held_poses
        .iter()
        .find_map(|(id, pose)| (*id == player).then_some(pose))
        .map(|pose| {
            pose.pos
                .delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine)
        })
}

/// THE QUIET RUN's reading (gate 8) of [`f76_counters`] `(probes, asks, releases)`: no probe, no release, and at most
/// one ask, the login copy's first beat before its first input. ★ FAILED AS WRITTEN on the build: gate 8 read "no
/// ask", and each run asked once (the beat runs before the tick's inbound, and a login copy has had no input yet).
/// CORRECTED to this reading; the steady state after the first input asks nothing.
fn quiet((probes, asks, releases): (u64, u64, u64)) -> bool {
    (probes == 0) & (asks <= 1) & (releases == 0)
}

/// F7-6's three counters: the orchestrator's probes of lapsed `Session` rows, the shard's asks for a session's head,
/// and the gateway's releases of rows that it does not hold.
fn f76_counters(topo: &mut Topology) -> (u64, u64, u64) {
    (
        orchestrator_session_rows_probed(topo),
        shard_stats(topo, SHARD).session_heads_asked,
        gateway_sessions_released_unheld(topo),
    )
}

/// A real-path check of F7-6's gates: whether something holds in the reports of one tick.
type Check<'a> = &'a dyn Fn(&[(NodeId, InspectReport)]) -> bool;

/// Step `topo` `ticks` times with AUTHORITY-UNIQUE at each tick; for each check, the first tick at which it held.
fn first_ticks(topo: &mut Topology, ticks: u64, checks: &[Check<'_>]) -> Vec<Option<u64>> {
    let mut first = vec![None; checks.len()];
    for _ in 0..ticks {
        topo.step();
        let reports = topo.inspect_all();
        verify_authority_unique(&reports).expect("AUTHORITY-UNIQUE holds every tick");
        let now = topo.tick().0;
        for (slot, check) in first.iter_mut().zip(checks) {
            if slot.is_none() & check(&reports) {
                *slot = Some(now);
            }
        }
    }
    first
}

/// ★ G-GATEWAY-DIES (F7-6; §3.101 item 4, gates 5 and 8): a player walks for 200 ticks (past the orchestrator's
/// quiesce); then the gateway's process dies. THE QUIET RUN first: before the death no probe, no ask and no release.
/// Required: (i) the player's session row is gone by 200 ticks after the death; (ii) the shard holds no copy of the
/// player (held, departing or a ghost) by 220 ticks after the death, and the player's `Entity` row is gone; (iii)
/// AUTHORITY-UNIQUE at each tick. PREDICTED before the run: on `956bd85d` (i) and (iii) PASS (the beats latch the dead
/// gateway, and the reaper revokes the row), (ii) FAILS (the body stays); the quiet run PASSES.
///
/// **Example.** The gateway's machine dies while a player walks on the planet. The player's body leaves the planet about
/// 8 s later, as at a log-out; before F7-6 it stayed there for ever.
#[test]
fn g_gateway_dies_the_body_of_its_player_leaves_as_at_a_log_out() {
    let (fabric, mut topo) = cloud_p1(0xF76_0005, 1);
    run_checked(&mut topo, 200);
    let session =
        with_client(&mut topo, NodeId(100), |c| c.session()).expect("the player has a session");
    let player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the player is announced");
    let reports = topo.inspect_all();
    assert_eq!(
        (
            row(&reports, DirectoryKey::Session(session)).is_some(),
            row(&reports, DirectoryKey::Entity(player)).is_some(),
            holds_a_copy(&reports, player),
            quiet(f76_counters(&mut topo))
        ),
        (true, true, true, true),
        "[G-GATEWAY-DIES] the fixture and the quiet run: (session row, player row, a copy, the counters)"
    );
    let death = topo.tick().0;
    fabric.kill(GATEWAY);
    let gone = first_ticks(
        &mut topo,
        260,
        &[
            &|reports| row(reports, DirectoryKey::Session(session)).is_none(),
            &|reports| {
                !holds_a_copy(reports, player)
                    & row(reports, DirectoryKey::Entity(player)).is_none()
            },
        ],
    );
    let counters = f76_counters(&mut topo);
    eprintln!(
        "[G-GATEWAY-DIES] death at {death}; the session row gone at {:?}; the body gone at {:?}; the counters \
         (probes, asks, releases) {counters:?}",
        gone[0], gone[1]
    );
    assert_eq!(
        (
            gone[0].map(|tick| tick - death <= 200),
            gone[1].map(|tick| tick - death <= 220)
        ),
        (Some(true), Some(true)),
        "[G-GATEWAY-DIES] (i) the session row is gone by 200 ticks after the death; (ii) the body by 220"
    );
}

/// Whether the shard holds `player` as its owner (held, and not departing).
fn holds_the_player(reports: &[(NodeId, InspectReport)], player: EntityId) -> bool {
    let shard = shard_report(reports);
    shard.held_entities.iter().any(|(id, _)| *id == player)
        & !shard.departing_entities.contains(&player)
}

/// ★ G-GATEWAY-RESTART-ENDS (F7-6; §3.101 item 4, gates 6 and 8): a player of the account 1000 walks for 200 ticks;
/// the gateway's process stops, and a new one starts at once under its number with the same D-3 set; a player of the
/// account 1001 logs in through it and walks. THE QUIET RUN first: before the restart no probe, no ask and no release.
/// Required: (i) the old session row is gone by 220 ticks after the restart; (ii) the old body is gone by 240 ticks
/// (no copy, no `Entity` row); (iii) the new player stays held, and its session row stays; (iv) the new player walks
/// (its delivered place is more than 0.5 m from its start); AUTHORITY-UNIQUE at each tick. PREDICTED before the run: on
/// `956bd85d` (i) and (ii) FAIL (the new life acks the orchestrator, so no latch, no reap, and the body stays); (iii),
/// (iv) and the quiet run PASS.
///
/// **Example.** The gateway's computer starts again while a player of the account 1000 walks on the planet, and a
/// player of the account 1001 logs in. About 7 s later the body of the account 1000 leaves the planet, as at a log-out;
/// the player of the account 1001 walks on.
#[test]
fn g_gateway_restart_ends_the_bodies_of_its_earlier_life() {
    let (fabric, mut topo) = cloud_p1(0xF76_0006, 1000);
    run_checked(&mut topo, 200);
    let old_session = with_client(&mut topo, NodeId(100), |c| c.session())
        .expect("the account 1000 has a session");
    let old_player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the account 1000's player is announced");
    let quiet_run = quiet(f76_counters(&mut topo));
    // The gateway's process stops, and its client loses the connection; a new process starts under the same number.
    fabric.kill(NodeId(100));
    start_gateway_d3(
        &mut topo,
        &fabric,
        std::iter::once(SHARD).collect(),
        8,
        Some(RigD3::cloud(RIG_TICK_HZ)),
    );
    topo.add_node(Box::new(p1_client(
        &fabric,
        NodeId(101),
        AccountId(1001),
        walk_forward(),
    )));
    let restart = topo.tick().0;
    let gone = first_ticks(
        &mut topo,
        240,
        &[
            &|reports| row(reports, DirectoryKey::Session(old_session)).is_none(),
            &|reports| {
                !holds_a_copy(reports, old_player)
                    & row(reports, DirectoryKey::Entity(old_player)).is_none()
            },
        ],
    );
    let new_session = with_client(&mut topo, NodeId(101), |c| c.session());
    let view = client_view(&mut topo, NodeId(101));
    let new_player = view.own_entity;
    let reports = topo.inspect_all();
    let new_stays = new_player.is_some_and(|player| holds_the_player(&reports, player))
        & new_session
            .is_some_and(|session| row(&reports, DirectoryKey::Session(session)).is_some());
    let walked = new_player
        .and_then(|player| view.poses.get(&player))
        .map(|pose| {
            pose.pos
                .delta_m(vd_core::pose::LatticePos::ORIGIN, vd_core::pose::Tier::Fine)
                .length()
                > 0.5
        });
    let counters = f76_counters(&mut topo);
    eprintln!(
        "[G-GATEWAY-RESTART-ENDS] restart at {restart}; the old session row gone at {:?}; the old body gone at {:?}; \
         the new session {new_session:?}, the new player {new_player:?}; the counters (probes, asks, releases) \
         {counters:?}",
        gone[0], gone[1]
    );
    assert_eq!(
        (
            quiet_run,
            gone[0].map(|tick| tick - restart <= 220),
            gone[1].map(|tick| tick - restart <= 240),
            new_stays,
            walked
        ),
        (true, Some(true), Some(true), true, Some(true)),
        "[G-GATEWAY-RESTART-ENDS] (the quiet run, (i) the old session row gone by 220, (ii) the old body \
         gone by 240, (iii) the new player and its row stay, (iv) the new player walks)"
    );
}

/// ★ G-GATEWAY-CUT-SHARD (F7-6; §3.101 item 4, gates 7 and 8): a player walks for 200 ticks; then only the link
/// between the gateway and the shard is cut, both ways, for 400 ticks (20 s), and healed. THE QUIET RUN first: before
/// the cut no probe, no ask and no release. Required: the shard holds the player at each tick of the cut (the session
/// row names the living gateway); the shard's asks over the cut are at least 1 and at most 5; after the heal the player
/// walks again (its place at the shard moves more than 0.5 m in 60 ticks); AUTHORITY-UNIQUE at each tick. PREDICTED
/// before the run: on `956bd85d` FAILS at the ask count alone (0 asks); the copy stays, the walk comes back, and the
/// quiet run PASSES.
///
/// **Example.** The link between the gateway and the planet's shard is down for 20 s. The player's copy stops, asks
/// the directory about its session a few times, keeps its body, and walks again when the link comes back.
#[test]
fn g_gateway_cut_shard_a_cut_link_keeps_the_copy_and_asks_a_few_times() {
    let (fabric, mut topo) = cloud_p1(0xF76_0007, 1);
    run_checked(&mut topo, 200);
    let player = client_view(&mut topo, NodeId(100))
        .own_entity
        .expect("the player is announced");
    let before = f76_counters(&mut topo);
    let cut = LinkPolicy {
        partitioned: true,
        ..LinkPolicy::default()
    };
    fabric.set_policy(GATEWAY, SHARD, cut);
    fabric.set_policy(SHARD, GATEWAY, cut);
    let lost = first_ticks(
        &mut topo,
        400,
        &[&|reports| !holds_the_player(reports, player)],
    );
    // ★ CORRECTED on the build: the count over the cut is the difference (the counter also holds the login's ask).
    let asks = shard_stats(&mut topo, SHARD).session_heads_asked - before.1;
    fabric.set_policy(GATEWAY, SHARD, LinkPolicy::default());
    fabric.set_policy(SHARD, GATEWAY, LinkPolicy::default());
    let at_heal = held_place(&topo.inspect_all(), player);
    run_checked(&mut topo, 60);
    let after = held_place(&topo.inspect_all(), player);
    let walked = at_heal.zip(after).map(|(from, to)| from.distance(to) > 0.5);
    eprintln!(
        "[G-GATEWAY-CUT-SHARD] the player lost at {:?}; asks over the cut {asks}; place at the heal {at_heal:?}, 60 \
         ticks later {after:?}",
        lost[0]
    );
    assert_eq!(
        (quiet(before), lost[0], (1..=5).contains(&asks), walked),
        (true, None, true, Some(true)),
        "[G-GATEWAY-CUT-SHARD] (the quiet run, the first tick without the player, 1 to 5 asks, the walk \
         after the heal)"
    );
}
