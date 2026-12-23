//! THE dual-shard PROCESS-cluster crossing proof — a real-protocol client on the production mesh,
//! with ZERO navigation, crosses THE WORLD'S OWN home shell (`home_shell_m`, read off
//! `boot_world(DEV.universe_seed, …)` below — this headline used to say "150 m", the retired
//! walk-scale radius, three orders under anything the world has drawn since the true-size re-solve)
//! and the directory CAS re-homes its `Entity` onto the pre-booked galaxy shard.
//!
//! Stands up `vd-devcluster up --dual` as REAL BINARIES over localhost QUIC under mTLS: orchestrator +
//! gateway + the HOME shard + the GALAXY shard (the home region's parent), every realm derived through
//! `world_roster` — NOTHING is injected. The old smoke planted an authored born-inside boundary
//! file whose geometry existed nowhere in THE world; this one flies the world as
//! shipped: the login spawns at the home system's T2 standoff, and the client holds
//! `movement: [-1,0,0]` (world +Z at identity orientation — the polar corridor on the side the spawn
//! stands, licensed by the I-AXIS assert below) for EXACTLY `exit_ticks`, then holds zero. (The
//! header used to say `[1,0,0]` and −Z in four places while the body flew the opposite way; −Z from
//! the standoff goes straight through the star realm at the system centre, which was MEASURED to
//! leave the dot's Entity head on the home shard.) Leaving the shell, the home shard's containment detector
//! fires the `CrossingRequest` AUTONOMOUSLY, the orchestrator resolves the directory heads, THE
//! transfer saga runs (the client stamps the in-band CUT_MARKER on request), and the CAS re-homes the
//! dot's `Entity` authority onto the galaxy shard.
//!
//! ANTI-VACUITY: the crossing fires from THE world's own geometry (no `trigger`/`start_transfer`, no
//! planted boundary file); the SOURCE side is ESTABLISHED first — the home shard is observed owning
//! the admitted dot's Entity row BEFORE the leg, and afterwards THAT SAME row rests with the dest
//! while the home owns none (moved, never copied — batch review: the poll used to break on ANY
//! dest-owned row); the C1 gate (`AdminSnapshot::realms_present` over `roster_realms(Dual)`)
//! guarantees every pre-booked head resolves before the flight, so the crossing can never count
//! `crossing_unresolved` — which since J-0 was a PERMANENT STRAND (now a bounded ttl-redrive +
//! local-abort self-heal, D-WORLD-2 — still a crossing this smoke must never need).
//! The flight is BOUNDED: `exit_ticks` parks the dot beyond the release edge and provably still
//! inside the galaxy's own shell — asserted from THE world, never a literal, and the park is PRINTED
//! by the derivation below rather than described here (it used to say "~3 release-edges", a figure
//! measured on a world that has since been re-solved twice), so no leg can reach a realm this
//! cluster does not host.
//!
//! SCOPE (M-2): the LOCAL process playground. The N-shard k3d roster generalization is ledgered to
//! cloud (#123) in `docs/design/DEFERRED.md`. This is Tier-B process glue (coverage-exempt); the
//! Tier-A verdicts it stands on (the env builders, the port scheme, `AdminSnapshot::realms_present`,
//! the roster derivation) are covered by their own unit tests.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

use vd_bins::{
    CROSSING_SLOT, ClusterAddrs, ClusterShape, DEV, DEV_AUTH_SEED, DevClusterDown, GATEWAY, SHARD,
    admin_get_body, devcluster, loopback, realm_shards, roster_realms, slot_trust_dir,
    world_roster,
};
use vd_core::{AccountId, EpochId, NodeId, TickId};
use vd_devproto::{CLIENT_NODE_BASE, DevPortScheme};
use vd_io_prod::mesh::{MeshConfig, MeshTransport, spawn_mesh};
use vd_io_prod::runtime::TickPacer;
use vd_io_prod::trust::{ClusterTrust, LinkRole};
use vd_physics::worldgen::UniverseConfig;
use vd_sim::io::{Inbound, MsgClass, Transport};
use vd_wire::admin::AdminSnapshot;
use vd_wire::channels::{ClientControlMsg, InputDatagram, ServerControlMsg};
use vd_wire::version::ProtoVersion;

/// A generous deadline: `up --dual` boots 4 processes + the C1 all-realms grant, then the client logs
/// in, flies the bounded +Z exit leg, and the crossing + saga self-drive to the directory CAS. Real
/// QUIC handshakes over loopback.
/// The gate deadline FLOOR, seconds — extended at run time by the derived governed leg, which is
/// where the leg's actual duration comes from. (This doc used to call it a "~1 s" leg two lines
/// above calling it "a ~minutes flight"; the true-size exit is the latter, and `leg_s` prints it.)
// ★ RAISED 2026-08-31, AND THE NUMBER IS MEASURED. These tests spawn REAL nodes built in DEBUG, and a
// debug shard folds THE world's 233 220 star systems before it can answer anything: MEASURED, ~50 s
// from process start to "planting the containment forest", against ~0.8 s for the same fold in
// release. The dev cluster's own bring-up measures 101 s end to end.
//
// So these deadlines are sized for the BUILD the tests actually run, not for the shipped one. What
// each test proves is that its node CONVERGES — ready, drained, re-routed — never how fast. A test
// that means to measure speed would say so and would not be run on a debug binary.
const DEADLINE_FLOOR_S: u64 = 240;

/// Run one `vd-devcluster up --dual` against the crossing slot (the launcher path from `CARGO_BIN_EXE`).
fn up_dual(launcher: &str, slot: u16) -> std::process::ExitStatus {
    std::process::Command::new(launcher)
        .args(["up", "--slot", &slot.to_string(), "--dual"])
        .status()
        .expect("run vd-devcluster up --dual")
}

/// A minimal real-protocol client that logs in, flies the BOUNDED +Z exit leg, then parks — enough to
/// make the home shard grant its avatar and integrate it out of the home shell with zero navigation.
struct LoginClient {
    transport: MeshTransport,
    session: bool,
    subscribed: bool,
    /// Set when the gateway asks for the cut (`ServerControlMsg::RequestCut`): the NEXT input carries
    /// `is_cut_marker = true` — the client's half of the transfer cut (mirrors the real client / the
    /// harness `ScriptedClient`). Without this the saga parks at `Cutting` forever and never CAS-commits.
    emit_marker_next: bool,
    /// How many MOVING inputs remain before the throttle cuts to zero — the flight bound. Inputs keep
    /// flowing every tick after it reaches zero (the cut marker must still have a carrier); only the
    /// movement axes zero out, parking the dot well inside the galaxy shell.
    move_ticks_left: u64,
    next_seq: u64,
    tick: u64,
}

impl LoginClient {
    fn new(transport: MeshTransport, exit_ticks: u64) -> LoginClient {
        LoginClient {
            transport,
            session: false,
            subscribed: false,
            emit_marker_next: false,
            move_ticks_left: exit_ticks,
            next_seq: 0,
            tick: 0,
        }
    }

    /// Send `Hello` the way the real client does: ONCE, the first time the transport accepts it.
    /// Returns whether the send was accepted. A second ACCEPTED `Hello` from the same node is, by
    /// the gateway's rule since 2026-09-05, a NEW PROCESS (a re-login), never a retry.
    fn send_hello(&mut self, account: AccountId) -> bool {
        let hello = ClientControlMsg::Hello {
            version: ProtoVersion::CURRENT,
            login: vd_connection_plane::tickets::mint_login(
                &DEV_AUTH_SEED,
                account,
                EpochId(1),
                account.0 as u64,
            ),
        };
        let bytes = postcard::to_allocvec(&hello).expect("encode hello");
        self.transport
            .send(GATEWAY, MsgClass::Control, bytes.into())
            .is_ok()
    }

    /// Drain inbound (noting the welcome + the first subscription), then FLY: once subscribed, send a
    /// forward input datagram every tick — `[-1, 0, 0]` is world +Z at identity orientation, the
    /// polar corridor on the side the spawn stands — for `exit_ticks` ticks, then hold `[0, 0, 0]`. The bounded leg takes the dot out of
    /// the home shell (the detector fires the crossing purely geometrically, nothing hand-fed) and
    /// parks it; every later tick still carries an input so the cut marker has a carrier.
    fn step(&mut self) {
        for msg in self.transport.drain_inbound() {
            if let Inbound::Wire {
                class: MsgClass::Control,
                bytes,
                ..
            } = msg
            {
                match postcard::from_bytes::<ServerControlMsg>(&bytes) {
                    Ok(ServerControlMsg::Welcome { .. }) => self.session = true,
                    Ok(ServerControlMsg::SubscriptionOpened { .. }) => self.subscribed = true,
                    // The gateway's cut request — stamp the CUT_MARKER on the next input so the transfer
                    // saga can advance past `Cutting` to the directory CAS (the client's half of the cut).
                    Ok(ServerControlMsg::RequestCut { .. }) => self.emit_marker_next = true,
                    _ => {}
                }
            }
        }
        self.tick += 1;
        if self.subscribed {
            self.next_seq += 1;
            let is_cut_marker = self.emit_marker_next;
            self.emit_marker_next = false;
            let movement = if self.move_ticks_left > 0 {
                self.move_ticks_left -= 1;
                // +Z, the licensed polar corridor on the side the spawn stands: movement
                // [1,0,0] is world −Z, so a −Z exit from the T2 spawn standoff (which sits at
                // twice the STAR's bound on +Z) flies straight through the star realm at the
                // system centre — measured: the dot never reached the galaxy, its Entity head
                // stayed on the home shard.
                [-1.0, 0.0, 0.0]
            } else {
                [0.0, 0.0, 0.0] // PARKED — the flight is bounded by construction
            };
            let input = InputDatagram {
                seq: self.next_seq,
                is_cut_marker,
                client_tick: TickId(self.tick),
                movement,
                look: [0.0, 0.0],
                action_bits: 0,
            };
            let bytes = postcard::to_allocvec(&input).expect("encode input");
            let _ = self.transport.send(GATEWAY, MsgClass::Input, bytes.into());
        }
    }
}

/// Fetch the orchestrator admin snapshot's directory rows as `(key, authority)` pairs, or empty on a
/// not-yet-answering endpoint. Reuses the SHARED `admin_get_body` HTTP client (never a hand-inlined GET).
fn directory_rows(admin: SocketAddr) -> Vec<(String, String)> {
    let Some(body) = admin_get_body(admin, "/admin/snapshot", Some(Duration::from_secs(2))) else {
        return Vec::new();
    };
    let Ok(value) = serde_json::from_str::<serde_json::Value>(&body) else {
        return Vec::new();
    };
    value["directory"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|e| {
                    Some((
                        e["key"].as_str()?.to_owned(),
                        e["authority"].as_str()?.to_owned(),
                    ))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// A directory row proving `authority` OWNS a player Entity: an `ent-…` key (distinct from a realm
/// row) resting with that shard. Asked twice — of the HOME shard before the leg (the source side
/// ESTABLISHED, batch review: any galaxy-owned `ent-` row used to end the poll with no proof the
/// home ever held it) and of the GALAXY shard after (the CAS moved it).
fn owns_an_entity(rows: &[(String, String)], authority: &str) -> Option<String> {
    rows.iter()
        .find(|(key, a)| key.starts_with("ent-") && a == authority)
        .map(|(key, _)| key.clone())
}

#[test]
fn a_dot_re_homes_home_to_galaxy_over_the_process_dual_shard_tier() {
    // FIRST statement: hold the process tier for the whole body, so it outlives the cluster reap
    // that frees the ports. See `vd_bins::cluster_tier`.
    let _tier = vd_bins::cluster_tier();

    // ---- I-AXIS FIRST (the flight law's licence for the polar +Z leg) --------------------------------
    // `world_roster` asserts I-AXIS/I-POLE/I-RADIAL/J1 internally; re-stated here with the measured
    // margin so a corridor regression names its number in THIS gate's failure, not a distant panic.
    let roster = world_roster(&DEV);
    let config = UniverseConfig::world(DEV.move_speed, DEV.tick_dt);
    // I-AXIS is asserted PER-PLANET inside `world_roster` (each orbit clears the polar axis by
    // 2× its OWN shell — the true-size restatement); the gross clearance is printed here so a
    // corridor regression names its number in THIS gate's failure too.
    eprintln!(
        "DUAL-CROSSING: I-AXIS gross polar clearance {:.3e} m (per-planet net margins asserted \
         at derivation)",
        roster.axis_clearance_m,
    );

    // ---- THE BOUNDED FLIGHT, computed from THE world (J3: exit bounds are computed, never
    // inherited) — TRUE-SIZE RESTATEMENT (the taxonomy arc's in-system re-solve): the home shell is
    // `home_shell_m`, printed with the leg below, and the dot flies it GOVERNED (the speed law's
    // ceiling, not a 10 m foot step). This comment used to quote "~1.58e11 m", which is seed 0's
    // `TARGET_SYSTEM_BOUND_HOME_M` and not the shell of the world this cluster boots — the code four
    // lines down has always read the live one. The input holds full +Z for the CLOSED-FORM governed
    // leg time to the release edge (the flight-table gate measures the integrator against that same
    // closed form inside its own derived band) plus one wake budget of pad; the overshoot past the shell in that pad — even ramping toward the
    // galaxy ceiling — is bounded by `v_cap(home)·pad·e` and must stay far inside the galaxy
    // and far short of the ring sibling's wake radius, ASSERTED below, derived throughout.
    let world = vd_bins::boot_world(DEV.universe_seed, DEV.move_speed, DEV.tick_dt);
    let home_shell_m = world
        .regions()
        .iter()
        .find(|r| r.realm == roster.home)
        .map(|r| r.shape.finite_extent())
        .expect("THE world contains the home region");
    let release_edge_m = home_shell_m + config.band.outset_m;
    let tau_s = {
        let cadence = (((1.0 / DEV.tick_dt).round() as u64) / 2).max(1);
        vd_core::flight::FlightTuning::derive(
            DEV.move_speed,
            DEV.tick_dt,
            cadence,
            u32::try_from(DEV.boot_ticks_p99).expect("boot p99 fits"),
        )
        .tau_s
    };
    let cap_home = vd_core::flight::realm_speed_cap_mps(
        home_shell_m,
        DEV.move_speed,
        vd_core::flight::TRAVERSE_S,
    );
    let leg_s =
        vd_core::flight::leg_time_s(release_edge_m, cap_home, DEV.move_speed, cap_home, tau_s)
            .expect("the exit leg holds a cruise segment at the home ceiling");
    // The input holds for up to TWICE the closed-form leg (the safety ceiling — the approach
    // governor's per-child arms near the star and the orbital plane drag the early cruise a
    // little under the bare ceiling, so a bare closed-form cut-off can park the dot short);
    // the drive LOOP below stops on the DIRECTORY FLIP itself, so the input is cut within a
    // poll of the crossing and the worst pre-flip position is one governed step past the
    // release edge.
    let exit_ticks = 2 * (leg_s / DEV.tick_dt).ceil() as u64;
    let overshoot_bound_m = cap_home * tau_s * std::f64::consts::E;
    let galaxy_shell_m = world
        .regions()
        .iter()
        .find(|r| r.realm == roster.galaxy)
        .map(|r| r.shape.finite_extent())
        .expect("THE world contains the galaxy region");
    let sibling_wake_clear_m = roster.sibling_centre.length()
        - world
            .regions()
            .iter()
            .find(|r| r.realm == roster.sibling)
            .map(|r| r.aoi.spin_up_r_m())
            .expect("the sibling region is rostered");
    assert!(
        release_edge_m + overshoot_bound_m < galaxy_shell_m,
        "the bounded flight stays INSIDE the galaxy shell ({galaxy_shell_m:.3e} m): worst park \
         {:.3e} m over {exit_ticks} ticks",
        release_edge_m + overshoot_bound_m,
    );
    assert!(
        release_edge_m + overshoot_bound_m < sibling_wake_clear_m,
        "…and far SHORT of the ring sibling's wake radius ({sibling_wake_clear_m:.3e} m clear)",
    );
    eprintln!(
        "DUAL-CROSSING: governed exit leg {leg_s:.1} s => input ceiling {exit_ticks} ticks \
         (feedback-stopped on the flip), overshoot bound {overshoot_bound_m:.3e} m",
    );

    let launcher = env!("CARGO_BIN_EXE_vd-devcluster");
    let slot = CROSSING_SLOT;
    let _ = devcluster(launcher, "down", slot); // clean slate (idempotent)
    let _guard = DevClusterDown::new(launcher, slot);

    let ports = DevPortScheme::DEFAULT
        .slot_ports(slot)
        .expect("crossing slot resolves");
    let addrs = ClusterAddrs::for_slot(ports);

    // The DEST authority DERIVED from the shape's own shard list — never a literal node string.
    let dest_node = realm_shards(ClusterShape::Dual, &addrs, &DEV)
        .first()
        .map(|s| s.node)
        .expect("Dual pre-books the galaxy realm-shard");
    let dest_authority = format!("shard:{dest_node}");
    let home_authority = format!("shard:{SHARD}");

    // ---- WIRING: stand up the 4-process dual cluster ------------------------------------------------
    // `up --dual` spawns orchestrator + gateway + the HOME shard + the GALAXY shard, every shard booting
    // THE world's seed neighbourhood (NO boundary injection), and — the C1 gate — returns 0 ONLY after
    // every pre-booked realm is granted in the ONE directory (so the crossing's dest head resolves,
    // never `unresolved`).
    assert!(
        up_dual(launcher, slot).success(),
        "up --dual must reach the C1 all-realms ready gate and exit 0 (gateway known_shards={{GALAXY}}, \
         orchestrator roster has the galaxy shard, the directory holds home + galaxy realm heads)",
    );

    // The C1 gate proof, read straight off the admin snapshot through the SAME Tier-A predicate the
    // launcher's readiness poll uses: every roster realm rests with a shard.
    let admin = loopback(ports.admin);
    let snapshot = admin_get_body(admin, "/admin/snapshot", Some(Duration::from_secs(2)))
        .and_then(|body| serde_json::from_str::<AdminSnapshot>(&body).ok())
        .expect("the orchestrator admin snapshot parses");
    let expected_realms = roster_realms(ClusterShape::Dual, &DEV);
    assert!(
        snapshot.realms_present(&expected_realms),
        "C1: every pre-booked realm ({expected_realms:?}) must be shard-granted in the ONE directory \
         before the flight: {:?}",
        directory_rows(admin),
    );

    // ---- THE CROSSING: a real client logs in; the bounded +Z leg fires the re-home AUTONOMOUSLY ------
    // Load the launcher's mTLS trust bundle + bind at the client-0 QUIC port of the slot
    // (`CLIENT_NODE_BASE` → client_quic(0)), then log in on the home shard. The avatar spawns at the
    // home star's centre; the bounded forward flight takes it out of the shell.
    let trust =
        ClusterTrust::from_der_dir(&slot_trust_dir(slot)).expect("load launcher trust bundle");
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .enable_all()
        .build()
        .expect("client runtime");
    // STRUCTURAL one-connection invariant: the client books ONLY the gateway.
    let client_book = BTreeMap::from([(GATEWAY, loopback(ports.gateway))]);
    let client_bind = loopback(ports.client_quic(0).expect("client-0 quic port"));
    let (transport, control) = spawn_mesh(
        rt.handle(),
        &trust,
        &MeshConfig {
            role: LinkRole::Client,
            ..MeshConfig::new(
                NodeId(CLIENT_NODE_BASE),
                client_bind,
                client_book,
                64,
                0,
                vd_bins::world_generation(),
            )
        },
        None,
    )
    .expect("client mesh");
    std::mem::forget(control); // keep the endpoint alive for the test's duration
    let mut client = LoginClient::new(transport, exit_ticks);

    let deadline = Duration::from_secs(DEADLINE_FLOOR_S + (2.5 * leg_s).ceil() as u64);
    let started = Instant::now();
    let mut pacer = TickPacer::new(DEV.tick_hz);
    let mut hello_retry = Instant::now();
    let mut hello_sent = client.send_hello(AccountId(1000));

    // ---- SOURCE SIDE ESTABLISHED (batch review): the HOME shard owns the freshly admitted dot's
    // Entity row BEFORE the crossing can commit — measured off the ONE directory, so the headline
    // below is provably a MOVE off the home shard, never satisfiable by an entity that somehow
    // began life on the dest. The admit lands within the login handshake; the exit leg takes
    // ~`exit_ticks` more ticks and the saga longer still, so this poll always wins the race.
    let subject_key = loop {
        client.step();
        // Children may still be settling the QUIC handshake, so the lane may refuse the first
        // sends: retry until the transport ACCEPTS the `Hello` once; the reliable lane delivers it.
        if !hello_sent && hello_retry.elapsed() > Duration::from_millis(500) {
            hello_retry = Instant::now();
            hello_sent = client.send_hello(AccountId(1000));
        }
        if let Some(key) = owns_an_entity(&directory_rows(admin), &home_authority) {
            break key;
        }
        assert!(
            started.elapsed() < deadline,
            "the HOME shard never owned the admitted dot's Entity row (session={}) — the source \
             side was never established, so a crossing could prove nothing. directory={:?}",
            client.session,
            directory_rows(admin),
        );
        let _ = pacer.wait();
    };
    eprintln!("DUAL-CROSSING: source established — {home_authority} owns {subject_key}");

    loop {
        client.step();
        // THE PROOF: poll the ONE directory until the galaxy owns an Entity — the dot re-homed
        // home → galaxy across real processes.
        if owns_an_entity(&directory_rows(admin), &dest_authority).is_some() {
            break;
        }
        assert!(
            started.elapsed() < deadline,
            "the dot never re-homed to the galaxy (session={}): the world's-own-shell crossing did \
             not flip an Entity head to {dest_authority}. directory={:?}",
            client.session,
            directory_rows(admin),
        );
        let _ = pacer.wait();
    }

    // The dest-owns flip IS the proof; assert it once more explicitly for the failure message, and
    // pin MOVED-NOT-COPIED (batch review: the count below used to be computed and then discarded):
    // THE established subject row flipped to the dest, and the home shard is left owning NO Entity
    // row at all.
    let final_rows = directory_rows(admin);
    assert!(
        owns_an_entity(&final_rows, &dest_authority).is_some(),
        "the galaxy shard must own the re-homed dot's Entity row: {final_rows:?}",
    );
    assert_eq!(
        final_rows
            .iter()
            .find(|(key, _)| *key == subject_key)
            .map(|(_, authority)| authority.as_str()),
        Some(dest_authority.as_str()),
        "THE SAME Entity row the home shard owned before the leg ({subject_key}) rests with the \
         dest after it — the CAS moved the established subject, not some other row: {final_rows:?}",
    );
    let home_entity_rows = final_rows
        .iter()
        .filter(|(key, authority)| key.starts_with("ent-") && *authority == home_authority)
        .count();
    let dest_entity_rows = final_rows
        .iter()
        .filter(|(key, authority)| key.starts_with("ent-") && *authority == dest_authority)
        .count();
    assert!(
        dest_entity_rows >= 1,
        "the galaxy holds >= 1 re-homed Entity ({dest_entity_rows}); the directory CAS committed the \
         crossing: {final_rows:?}",
    );
    assert_eq!(
        home_entity_rows, 0,
        "MOVED, NOT COPIED: the home shard holds no Entity authority after the commit (the \
         directory keys one row per entity — a lingering home-owned row would be a rival \
         authority): {final_rows:?}",
    );
    // Belt-and-suspenders anti-vacuity: the whole run's client actually established a session (the
    // crossing's `Session` head resolved), so the re-home was a real logged-in dot, not a phantom.
    assert!(
        client.session,
        "the client established a session (the crossing route's Session head resolved)"
    );
}
