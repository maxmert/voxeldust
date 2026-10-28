//! **M8-1 — THE RESIDENCY BAND ON A MOVING EYE** (the voxel foundation, slice 8 step 4; ruling V14
//! D8-3 (A): the reach plus the interpolation buffer, no new data).
//!
//! Every picture of steps 8p to 3 was a STILL stand. This gate moves the eye over the home planet
//! three ways and reads THE BAND'S GAP every frame — the stamp's `chunks_urgent`, the wanted
//! chunks inside their rung's own territory that are not resident. The band is complete when the
//! gap is zero; the assertion is that it is zero on every FRAME of the walk. The two hull legs are
//! MEASURED and reported, never asserted — see `HULL_LEG_MPS`: at 240 m/s the band holds while the
//! eye stays over the finest ring's territory and breaks the moment that ring enters; at 528 m/s
//! it breaks throughout. The ask goes to the owner with the numbers (the slice discussion §16.3).
//!
//! 1. **THE WALK.** The own character walks on foot over the ground at the foot speed (1.4 m/s):
//!    the placeholder walk the suit ruling keeps until the suit lands (on a floor the foot speed
//!    is the character's own).
//! 2. **THE HULL AT 240 m/s.** A player-built hull is berthed INSIDE THE PLANET'S REALM, 500 m
//!    over the highest ground along its path (read from the recipe), the character boards it (walks into its wake, the crossing commits), and
//!    pushes: its stick is the hull's push (the temporary control seam), scaled by the hull's own
//!    rating. The gate holds the push until the hull passes 240 m/s and releases it; the hull
//!    coasts (the live ambient has no pull and no drag), and the gate reads the band for a minute.
//! 3. **THE HULL AT 528 m/s.** The gate holds the push again until 528 m/s and reads the band
//!    again — and REPORTS it: the gap per rung, the deepest queue, the lead. MEASURED 2026-09-09 (eighth run):
//!    the lead is applied (the wanted set is computed one buffer ahead) and the band still goes
//!    incomplete on every sample, 1 822 urgent chunks at the worst, across rungs 0 to 5, the queue
//!    at 2 798 — a THROUGHPUT wall (the eye sweeps more chunks per second than the workers build),
//!    which no lead of a few chunks can bridge. The lever is the owner's (the slice discussion
//!    §16), so this leg reports and the ask goes up with its numbers.
//!
//! The speeds are MEASURED, never assumed: the planet's row moves through the hull's frame, and
//! two polls a known interval apart give the speed the gate then names. The gates fly the shipped
//! path (the suit ruling of 2026-09-05): berth a hull, board it, push — never a walking dot at
//! warp. SL10 clause 7 holds on the client: its lead is the interpolation buffer's own delivered
//! poses, and this gate is what measures whether that lead is enough (D8-3 A). It is, on the walk
//! and at 240 m/s; at 528 m/s the band fails by throughput, not by lead, so the ask that goes to
//! the owner is not R-18 (a stated lead) but the build rate (the slice discussion §16).
//!
//! GPU-required + LOCAL, like the other picture gates; `just terrain-moving-eye`. Under a plain
//! `cargo test --workspace` this file compiles to zero tests.
#![cfg(all(feature = "dev-control", feature = "render"))]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::time::{Duration, Instant};

use vd_bins::memory::MemoryRead;
use vd_bins::{
    Cluster, ClusterAddrs, ClusterShape, DEV, DevClusterParams, admin_get_body, common_env,
    dev_auth_pubkey_hex, dev_auth_signing_key_hex, dev_roundtrip, gateway_env, launch_rows,
    orchestrator_env, realm_store_path, reap_forked, reserve_tcp_addr, reserve_udp_addr,
};
use vd_client_harness::capture::{
    capture_rel_path, motion_rel_for, probe_rel_for, render_rel_for, state_rel_for,
};
use vd_client_harness::eye;
use vd_client_harness::manifest::CaptureKind;
use vd_client_harness::motion_census::{
    MotionPicture, TRUTH_RESIDUAL_PX, TRUTH_SHARE, TruthFrame, TruthRead, motion_truth,
};
use vd_client_harness::pop::{
    BoundaryRead, Frame, PairRead, RENDER_EDGE_REACH_PX, SEAM_RULE, display_edge_reach_px,
    edge_separation_per_m, frame_camera, judge_pair, sum_reads,
};
use vd_client_harness::probe::display_probe;
use vd_core::EntityId;
use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::pose::{RealmId, frame_for_realm};
use vd_devproto::{
    DevBandRelease, DevLadderForget, DevPhase, DevRequest, DevResponse, DevSceneSwap, DevState,
    WaitField, WaitOp, WaitPredicate,
};
use vd_io_prod::trust::ClusterTrust;
use vd_wire::admin::AdminSnapshot;

const CLIENT_ACCOUNT_BASE: u64 = 1000;
/// The walker's eye over the ground.
const EYE_HEIGHT_M: f64 = 1.8;
/// How far over the highest ground along its path the hull flies, and how densely that ground is
/// read from the recipe (at rung 2, with the dropped octaves' bound added).
const HULL_CLEARANCE_M: f64 = 500.0;
const PATH_SAMPLE_M: f64 = 100.0;
/// The day side, as the picture gate stands it: the star this high over the horizon.
const SUN_ELEVATION_DEG: f64 = 15.0;
const SUN_OFF_NOSE_DEG: f64 = 120.0;
/// THE FOOT SPEED the walk leg commands, in metres per second: the character's own walk.
const WALK_MPS: f64 = 1.4;
/// THE HULL LEGS' speeds, in metres per second: a fast hull and the fastest one the slice names
/// (ruling V14 M8-1). Both are read and REPORTED, never asserted. MEASURED on six runs of
/// 2026-09-09/10 at 240 m/s, 1 400 m down to 960 m over rising ground: three runs green (the queue
/// at 102, 144, 109), three red — the seventh (68 urgent, the queue at 333, beside a stray shard),
/// the eleventh (7 urgent on 24 frames, the queue at 213, in the leg's last two seconds, when the
/// eye fell under 990 m and rung 0 entered) and the twelfth (34 urgent on 59 frames, the queue at
/// 338). At 528 m/s the band is incomplete on every frame (the
/// queue at 2 800, rungs 0 to 5). A leg that flaps at the machine's edge is reported, not asserted.
/// The hull's legs (ruling V14 D8-5: a hull at 1.4, 240 and 528 m/s — the walking pace flown, never
/// a walking dot; the suit ruling). The slow leg first, from rest.
const HULL_LEG_MPS: [f64; 3] = [1.4, 240.0, 528.0];
/// How far below a leg's named speed the measured speed may fall.
const SPEED_SHORTFALL: f64 = 0.9;
/// How long each leg is read, and how often.
const LEG_S: f64 = 60.0;
const SAMPLE_MS: u64 = 40;
/// THE POP DETECTOR (step 6, ruling V14 M8-3): every this many seconds of a leg the client
/// records a pair of consecutive frames (the picture, the probe and the frame's own stamp), and
/// after the leg the pairs are judged: the colour step at every pixel whose rung changed between
/// the two frames, against the floor of the pixels whose rung did not. Two frames at the
/// client's own rate.
const POP_PAIR_EVERY_S: f64 = 2.0;
const POP_PAIR_FPS: u32 = 60;
/// ★ THE FRAMES A PAIR RECORDS (2026-10-01, the eye's rule, "Patches by eye"): the pair's two, and the
/// two frames after them. The eye's reading (`vd_client_harness::eye`) judges the step between the middle
/// two with a frame on each side: a pop HOLDS its new state after the step and stood still before it, a
/// flicker does not — and with a lone frame on one side, a flicker of that frame reads as a held step (a
/// dip in the lone frame before the step differs from both frames after it alike). The other judges read
/// the first two.
const POP_PAIR_FRAMES: u32 = 4;
/// ★ HOW MANY PAIRS A LEG RECORDS, whatever its length: [`LEG_S`] over [`POP_PAIR_EVERY_S`],
/// derived so the two can never disagree. A leg of the gate's own length records a pair every
/// two seconds exactly as it always did; a LONG leg (the departure's climb, a soak's walk)
/// spreads the same count over its own length instead of recording hundreds of pairs and
/// spending the leg judging them.
const POP_PAIRS_PER_LEG: f64 = LEG_S / POP_PAIR_EVERY_S;
/// ★ THE LANDING (the temporal path's T2): the pilot's login onto the solved world, while the ladder
/// streams in — the one moment of a flight where thousands of chunks land in view (MEASURED on the
/// flights of 2026-09-30: 12 000 drawn and 2 600 still pending two seconds after the pilot's window held
/// its artifacts). From the first chunk drawn until nothing is pending, the flight records a pair every
/// this many seconds, at most [`LANDING_PAIRS`] of them, and judges them as it judges a leg's; the
/// landing is REPORTED (ruling B27: the login may hide behind a loading screen). The game carries no
/// test-only switch for a known pop (the owner, 2026-10-01: "Please make sure that we don't build any
/// seams inside the game to support the tests"): the eye's rule proves it sees a pop on its own frames
/// (`vd_client_harness::eye`'s tests), and the login's own pops are read every flight.
const LANDING_PAIR_EVERY_S: f64 = 0.5;
const LANDING_PAIRS: usize = 40;
/// ★ THE DEPARTURE LEG (owner 2026-09-15, the two-radii cutoff's replacement): the hull climbs
/// STRAIGHT UP from its berth — the stick along the berth's own radial, no torque, the same three
/// numbers every other leg pushes with — until it stands this many body radii from the centre.
/// The owner's window flight lost the ground at 1.25 radii and got it back at 1.80; this leg flies
/// through that band and eight radii past it, with the pop detector running and the drawn chunk
/// count sampled the whole way.
const DEPARTURE_RADII: f64 = 10.0;
/// ★ THE DESCENT LEG (slice 8s S7, G-SKY-LANDING): the hull climbs to this many scale heights
/// OVER THE SHELL'S TOP (the stamp's sky row states the shell) and stops there, pushes down to the
/// rated cruise (`HULL_LEG_MPS[2]`), falls through the whole air under the body's gravity with the
/// pop detector recording pairs, and arrests the fall with a full push up where the arrest needs
/// half the altitude left. THE SKY JUDGE reads every pair: over the sky's pixels (the probe's
/// "nothing", outside the overlay) the widest channel step, against the law's allowance — the air's
/// brightness changes no faster than its density `e^(−z/H)`, so over a step `Δr` of the eye the sky
/// moves at most `2 · 255 · Δr / H` levels (the in-scatter and the transmittance, a factor each),
/// never under one level (a channel step). A step past the allowance is a pop.
const DESCENT_MARGIN_SCALE_HEIGHTS: f64 = 1.0;
/// How long the arrest of the fall may take before the leg gives up waiting for the altitude to rise.
const DESCENT_ARREST_DEADLINE: Duration = Duration::from_secs(90);
/// How many half-length reads the descent adds while the air's drag keeps the hull above the
/// arrest altitude — bounded, so a hull that floats never reads forever.
const DESCENT_EXTRA_READS: u8 = 4;
/// The channel's levels, the ceiling a step can reach.
const CHANNEL_LEVELS: f64 = 255.0;
/// THE TURNING LEG (step 6, D-TERRAIN-5 item 11): at 240 m/s the hull holds its turn axis for
/// half of this at the leg's start and the opposite axis for the other half, then coasts on the
/// new heading — the wanted set on a heading the lead never asked for, and the drawn scene under
/// a hull that yaws. MEASURED on the first turning leg (a five-second hold, no counter-turn): the
/// turn axis is a torque and the hull kept spinning at about fifty degrees a second for the
/// rest of the leg, so the counter-turn brings the spin back to rest (a torque of the same
/// size for the same time), and the yaw is read on the course.
const TURN_S: f64 = 4.0;
const TURN_AXES: [f32; 3] = [0.0, 1.0, 0.0];
/// The turn axis's angular acceleration, degrees a second per second of hold (MEASURED on the
/// second turning leg: 29° after 1.3 s, 128° after 2.6 s).
const TURN_ACCEL_DEG_S2: f64 = 37.0;
const SPIN_RATE_WINDOW: Duration = Duration::from_millis(500);
/// At rest within this: the shortest hold the round trip allows (about 0.05 s) changes the rate
/// by two degrees a second, so a smaller rate cannot be corrected without overshooting
/// (MEASURED: 1.3 → 2.7°/s on a 0.04 s hold). The one stop rule of `cancel_spin`.
const SPIN_REST_DEG_S: f64 = 2.0;
const SPIN_CANCEL_ROUNDS: u32 = 4;
const SPIN_HOLD_MAX_S: f64 = 3.0;
/// How long a push may take to reach a leg's speed before the gate gives up.
const PUSH_DEADLINE: Duration = Duration::from_secs(60);
/// The interval two polls stand apart when a speed is measured.
const SPEED_INTERVAL: Duration = Duration::from_millis(2_000);
/// How far from the character the hull is berthed, along its nose: inside its wake by far, and a
/// half-minute walk.
const BERTH_STANDOFF_M: f64 = 40.0;
const LOGIN_DEADLINE: Duration = Duration::from_secs(120);
const BOARDING_DEADLINE: Duration = Duration::from_secs(300);
/// THE BOARDINGS (DEFERRED item 15, the boarding that never settled — one run in five): the
/// gate boards once; a diagnosis flight sets `VD_BOARDINGS=<n>` and boards `n` times with `n`
/// fresh pilots before the legs, each settle printing its course, so the race recurs with its
/// course in the log.
const BOARDINGS_ENV: &str = "VD_BOARDINGS";
/// THE LEGS TO FLY (`VD_LEGS`): a comma list naming which hull legs run, so a diagnosis flight can
/// fly the walk, the boarding and ONE hull leg instead of the whole hour. A name is either an index
/// into `HULL_LEG_MPS` (`0` = 1.4 m/s, `1` = 240 m/s, `2` = 528 m/s) or the word `turn` for the
/// turning leg. `VD_LEGS=0` flies the walk, the boarding and the 1.4 m/s leg alone. The knob absent
/// flies every leg, which is the gate.
const LEGS_ENV: &str = "VD_LEGS";
/// How far apart a diagnosis flight's berths stand along the flight path, in metres.
const BERTH_SPACING_M: f64 = 200.0;
const TERRAIN_WAIT_TICKS: u64 = 3_600;
/// The hull's own push, ten gravities (the shipyard's own default), whole micro-metres per second
/// per second: stated here so the legs' push times are derived, never guessed.
const HULL_PUSH_MICRO_MPS2: i64 = 98_100_000;

struct ChildGuard(Child);
impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct Fixture {
    base: PathBuf,
    trust_dir: PathBuf,
    common: Vec<(&'static str, String)>,
    store_str: String,
    launch_path: PathBuf,
    cwd: PathBuf,
}

impl Drop for Fixture {
    fn drop(&mut self) {
        // Kept on a failure, or on request (`VD_KEEP_FIXTURE`): the recorded pairs and their dumps
        // are the pop detector's raw material for an offline reading.
        if std::thread::panicking() || std::env::var_os(KEEP_FIXTURE_ENV).is_some() {
            eprintln!(
                "terrain_moving_eye: the fixture is KEPT for diagnosis at {}",
                self.base.display()
            );
            return;
        }
        let _ = std::fs::remove_dir_all(&self.base);
    }
}

/// Keep the fixture (the runs with every recorded pair) after a green flight.
const KEEP_FIXTURE_ENV: &str = "VD_KEEP_FIXTURE";

/// THE FOOT SHARE the walk leg measured (the stick's share that walks at `WALK_MPS`), as bits:
/// the boardings walk into their hulls at it.
static FOOT_SHARE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// THE SOAK: the walk leg's length in seconds (`VD_WALK_S`), the minute by default. A ten-minute
/// walk tells a working set that plateaus from a slow leak (MEASURED on every minute-long walk: the
/// client's large allocations grew by about 80 MB over the leg).
const WALK_S_ENV: &str = "VD_WALK_S";

/// How often a running leg prints THE MEMORY, in seconds.
const MEMORY_COURSE_S: f64 = 60.0;

/// The walk leg's length: the environment's, else the leg's own.
fn walk_s() -> f64 {
    std::env::var(WALK_S_ENV)
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(LEG_S)
}

fn fixture() -> Fixture {
    let trust = ClusterTrust::generate("vd-terrain-moving-eye").expect("trust");
    let base = std::env::temp_dir().join(format!("vd-terrain-moving-eye-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let trust_dir = base.join("trust");
    std::fs::create_dir_all(&trust_dir).expect("trust dir");
    trust.write_der_dir(&trust_dir).expect("write trust");
    let cwd = base.join("capture-cwd");
    std::fs::create_dir_all(&cwd).expect("capture cwd");
    let store = base.join("orchestrator.redb");
    let launch_path = store.with_file_name(vd_bins::LAUNCH_STORE_NAME);
    let common = common_env(&trust_dir.display().to_string(), &DEV);
    Fixture {
        store_str: store.display().to_string(),
        base,
        trust_dir,
        common,
        launch_path,
        cwd,
    }
}

struct ForkedReaper(PathBuf);
impl Drop for ForkedReaper {
    fn drop(&mut self) {
        if self.0.exists() {
            reap_forked(&launch_rows(&self.0));
        }
    }
}

fn demand_addrs(gateway_admin: SocketAddr) -> ClusterAddrs {
    ClusterAddrs {
        gateway_admin: Some(gateway_admin),
        ..ClusterAddrs::reserve()
    }
}

/// Boot the demand cluster with the spawn poses inside the home planet.
fn boot_demand_cluster(
    f: &Fixture,
    a: &ClusterAddrs,
    p: &DevClusterParams,
    spawn_poses: &str,
) -> Cluster {
    let mut cluster = Cluster::new();
    cluster.push(
        "vd-orchestrator",
        vd_bins::spawn_node(
            env!("CARGO_BIN_EXE_vd-orchestrator"),
            &f.common,
            &orchestrator_env(a, p, &f.store_str, ClusterShape::Demand),
        )
        .expect("spawn orchestrator"),
    );
    let mut gw = gateway_env(a, &dev_auth_pubkey_hex(), p, ClusterShape::Demand);
    gw.push(("VD_SPAWN_POSES", spawn_poses.to_owned()));
    cluster.push(
        "vd-gateway",
        vd_bins::spawn_node(env!("CARGO_BIN_EXE_vd-gateway"), &f.common, &gw)
            .expect("spawn gateway"),
    );
    cluster
}

/// The capture client for one leg: the agent index picks the account, the pilot view rides the
/// own character.
fn spawn_capture_client(
    f: &Fixture,
    gateway: SocketAddr,
    name: &str,
    agent_index: u64,
    quic_port: u16,
    devctl_port: u16,
) -> Child {
    spawn_capture_client_on(f, gateway, name, agent_index, quic_port, devctl_port, None)
}

/// ★ THE CAPTURE CLIENT ON A STATED PICTURE PATH (G-AIR-UNDER, 2026-09-30): `Some(true)` draws the
/// temporal path (`VD_TEMPORAL=1`), `Some(false)` today's multisampled path whatever the gate's own
/// environment says, `None` inherits it (every flight leg).
fn spawn_capture_client_on(
    f: &Fixture,
    gateway: SocketAddr,
    name: &str,
    agent_index: u64,
    quic_port: u16,
    devctl_port: u16,
    temporal: Option<bool>,
) -> Child {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_client"));
    for (k, v) in &f.common {
        cmd.env(k, v);
    }
    match temporal {
        Some(true) => {
            cmd.env("VD_TEMPORAL", "1");
        }
        Some(false) => {
            cmd.env_remove("VD_TEMPORAL");
        }
        None => {}
    }
    cmd.env("VD_AUTH_SIGNING_KEY", dev_auth_signing_key_hex());
    // THE INSTRUMENT RUNS AT THE WHOLE MACHINE (ruling F6): the game's default is a share of the
    // cores, but the stands' capture grids and the flights' settle deadlines were measured at every
    // core, so the harness states the whole count unless the knob names another (the knob is how
    // the share itself is measured). MEASURED: at the share of three the ground stand settled at
    // tick 2 389 against a capture tick of 1 200.
    if std::env::var_os("VD_TERRAIN_WORKERS").is_none() {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        cmd.env("VD_TERRAIN_WORKERS", cores.to_string());
    }
    cmd.current_dir(&f.cwd);
    cmd.args([
        "--name",
        name,
        "--agent-index",
        &agent_index.to_string(),
        "--gateway",
        &gateway.to_string(),
        "--client-quic",
        &quic_port.to_string(),
        "--trust-dir",
        &f.trust_dir.display().to_string(),
        "--dev-control",
        &devctl_port.to_string(),
        "--allow-dev-control",
        "--capture",
        "--capture-pilot",
    ]);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    cmd.spawn().expect("spawn capture client")
}

fn await_listener(port: u16, child: &mut Child) {
    let started = Instant::now();
    loop {
        if std::net::TcpStream::connect(vd_bins::loopback(port)).is_ok() {
            return;
        }
        if let Ok(Some(status)) = child.try_wait() {
            panic!(
                "the capture client exited before serving dev-control ({status}) — GPU \
                 precondition: this gate needs a working adapter (WGPU_BACKENDS/WGPU_POWER_PREF)"
            );
        }
        assert!(
            started.elapsed() < LOGIN_DEADLINE,
            "the capture client never served dev-control on {port}"
        );
        std::thread::sleep(Duration::from_millis(200));
    }
}

fn round_trip(port: u16, req: &DevRequest) -> DevResponse {
    dev_roundtrip(port, req).unwrap_or_else(|e| {
        panic!("dev-control round-trip on {port} failed: {e} — capture client gone?")
    })
}

fn poll(port: u16) -> DevState {
    match round_trip(port, &DevRequest::State) {
        DevResponse::State { state } => state,
        other => panic!("a state poll answered {other:?}"),
    }
}

fn await_active(devctl: u16) -> DevState {
    let started = Instant::now();
    loop {
        if let Ok(DevResponse::State { state }) = dev_roundtrip(devctl, &DevRequest::State)
            && state.phase == DevPhase::Active
            && state.snapshots_applied >= 5
            && !state.realm_boxes.is_empty()
        {
            return state;
        }
        assert!(
            started.elapsed() < LOGIN_DEADLINE,
            "the demand login onto the planet never converged"
        );
        std::thread::sleep(Duration::from_millis(100));
    }
}

/// Wait until the ladder has landed whole: a first chunk drawn, every body in the window drawn from
/// its own artifact ([`await_window_solved`]), then nothing pending. The wait POLLS and prints its
/// time course (MEASURED 2026-09-10: a boarding that never settled — the lead eye 5 591 km from the
/// drawn one, 238 000 builds in three minutes — left only its last state behind; the course is what
/// a diagnosis needs).
fn await_settled(devctl: u16, leg: &str) {
    let reply = round_trip(
        devctl,
        &DevRequest::WaitUntil {
            predicate: WaitPredicate {
                field: WaitField::TerrainChunksDrawn,
                op: WaitOp::Ge,
                value: 1,
            },
            max_ticks: TERRAIN_WAIT_TICKS,
        },
    );
    assert!(
        matches!(reply, DevResponse::State { .. }),
        "{leg}: the terrain never drew a chunk: {reply:?}"
    );
    vd_bins::pixel::await_window_solved(devctl, &format!("terrain_moving_eye/{leg}"));
    let started = Instant::now();
    let deadline = Duration::from_millis(TERRAIN_WAIT_TICKS * 1_000 / 20);
    let mut printed = 0u64;
    loop {
        let st = poll(devctl);
        let stamp = st
            .terrain_stamp
            .as_ref()
            .unwrap_or_else(|| panic!("{leg}: no terrain stamp while settling: {st:?}"));
        if stamp.chunks_pending == 0 {
            return;
        }
        let secs = started.elapsed().as_secs();
        if secs / SETTLE_COURSE_S > printed {
            printed = secs / SETTLE_COURSE_S;
            let own = vd_bins::pixel::own_pose(&st).map(|(p, _)| p);
            eprintln!(
                "terrain_moving_eye/{leg}: settling t {secs:4} s — {} drawn, {} pending, {} \
                 urgent {:?}, {} revealed, lead {:.1} m, {:.0} m up, rungs {}..{}, origin \
                 {:?}, own {:?}, windows {:?}",
                stamp.chunks_drawn,
                stamp.chunks_pending,
                stamp.chunks_urgent,
                stamp.urgent_per_rung,
                stamp.chunks_revealed,
                stamp.lead_m,
                stamp.altitude_m,
                stamp.rung_min,
                stamp.rung_max,
                st.origin,
                own,
                st.entity_windows
            );
        }
        assert!(
            started.elapsed() < deadline,
            "{leg}: the terrain never settled (pending {} after {deadline:?}): {st:?}",
            stamp.chunks_pending
        );
        std::thread::sleep(Duration::from_millis(SETTLE_POLL_MS));
    }
}

/// The settle wait's poll period, and how often it prints its course.
const SETTLE_POLL_MS: u64 = 250;
const SETTLE_COURSE_S: u64 = 2;

/// Set the sticky throttle: the character's walk on foot, or the hull's push once boarded.
fn throttle(devctl: u16, axes: [f32; 3]) {
    let reply = round_trip(devctl, &DevRequest::Move { axes });
    assert!(
        matches!(reply, DevResponse::Ack),
        "the throttle {axes:?} was refused: {reply:?}"
    );
}

fn label_of(realm: RealmId) -> String {
    frame_for_realm(realm, None)
        .expect("every realm of THE world has a frame")
        .label()
}

/// What one leg measured: the worst gap, the deepest queue, the fewest chunks on screen, the
/// samples taken, and the lead the band ran on.
#[derive(Debug, Default)]
struct LegRead {
    samples: u64,
    max_urgent: u64,
    urgent_samples: u64,
    /// THE FRAMES WITH A GAP across the leg, from the renderer's own counter (every frame, not
    /// every poll): the band's verdict.
    gap_frames: u64,
    /// THE THREE RATES' counters across the leg (M8-2a): frames drawn, chunks built and the
    /// nanoseconds spent, chunks harvested, harvests that filled their cap.
    frames: u64,
    built: u64,
    build_nanos: u64,
    harvested: u64,
    harvest_full: u64,
    harvest_nanos: u64,
    /// The parent cache across the leg: hits, builds, waits.
    parent_hits: u64,
    parent_builds: u64,
    parent_waits: u64,
    max_revealed: u64,
    revealed_samples: u64,
    max_pending: u64,
    min_drawn: u64,
    /// THE CLIENT'S MEMORY at the leg's end and its growth over the leg (ruling V17 item 1),
    /// from the operating system's footprint: a client whose footprint grows with the chunks it
    /// uploads, past what it draws, leaks the upload.
    memory_end: MemoryRead,
    memory_grew: MemoryRead,
    max_lead_m: f64,
    /// ★ THE BOUNDED ASK across the leg (ruling F9 item 1): the samples whose ask was bound at
    /// all, the builders' lowest and highest measured capacity, the eye's fastest measured speed,
    /// and the TIGHTEST deliverable horizons seen (the sample whose finest rung came in farthest).
    /// Empty horizons mean the bound never bound on this leg — the tier rule's own radii stood.
    bound_samples: u64,
    min_rate: f64,
    max_rate: f64,
    max_speed_mps: f64,
    tightest_horizon_m: Vec<f64>,
    /// ★ THE CARD AS A SECOND BUILDER across the leg (ruling F9 item 2): the chunks the card
    /// built, the card's own nanoseconds over them, and the nanoseconds the frames GRANTED it.
    /// The card's measured time for one box and the boxes its budget allows a frame are read at
    /// the leg's last sample, because both are already smoothed readings and not counters.
    card_boxes: u64,
    card_nanos: u64,
    card_budget_nanos: u64,
    card_per_box_ms: f64,
    card_boxes_per_frame: f64,
    /// The card's own capacity as the bounded ask reads it, and whether the card's time is the
    /// DEVICE's own reading or the host's wall clock (review item 1a).
    card_capacity_per_s: f64,
    card_device_timed: bool,
    /// ★ THE STAND-DOWN RULE across the leg (the owner's step after Step 15): how many frames
    /// judged the queue for the card, and how many of them stood the card down because the CPU
    /// workers could finish the queue before that ground reaches the screen.
    card_judged: u64,
    card_stood_down: u64,
    /// THE WORST SINGLE FRAME of the leg, in milliseconds, from the stamp's own rolling peak.
    frame_peak_ms: f32,
    /// ★ THE FRAME'S OWN WORK at the leg's first and last sample (the frame bar's instrument):
    /// the piece, its nanoseconds in all, its worst single frame, and how many times it ran. The
    /// leg's own cost is the difference of the two.
    work_first: Vec<(String, u64, u64, u64)>,
    work_last: Vec<(String, u64, u64, u64)>,
    /// THE WORST SINGLE FRAME OF THIS LEG, per piece. The stamp's own peak is a ROLLING one over
    /// the last second, and the flight samples every 40 ms, so the largest reading of the leg's
    /// samples is the leg's own worst frame — not the whole run's (review item 8).
    work_peak: std::collections::BTreeMap<String, u64>,
    /// THE POP DETECTOR'S reading across the leg's pairs (step 6): how many pairs were judged,
    /// how many were not two consecutive frames (left out), and the sum of the judged.
    pop_pairs: u64,
    pop_skipped: u64,
    pop: PairRead,
    /// ★ THE POP DETECTOR ON THE DISPLAY PICTURE (T2, the design §12.3, reading 2): the pairs read on the
    /// reconstruction's output, and their sum.
    display_pairs: u64,
    pop_display: PairRead,
    /// ★ THE EYE (ruling B27): the steps read, the steps holding a pop the eye sees, the pops.
    eye_steps: u64,
    eye_pop_steps: u64,
    eye_pops: Vec<String>,
    /// ★ G-ALPHA (T2): the display pictures' pixels whose alpha is not 255, over the leg's pairs.
    alpha_bad: u64,
    /// ★ G-RESET (T2): the frames whose history restarted past the client's first frame, named.
    reset_bad: Vec<String>,
    /// ★ THE MOTION TRUTH across the leg's pairs (the temporal path's T1, G-MOTION-TRUTH): the pairs
    /// whose second frame carried its motion (a flight under the motion prepass), and the still
    /// ground's residual against the pop detector's reprojection, summed.
    motion_pairs: u64,
    motion: TruthRead,
    /// ★ THE PAIRS WHOSE OWN MOTION IS NOT TRUE: each pair is judged alone as well, because a frame
    /// whose motion is wrong is a defect however few frames share it. MEASURED (2026-09-29, the
    /// design's control 1 at 240 m/s): the engine's own rule put up to 8.7 px on the chunks that came
    /// into view at the picture's bottom edge in two pairs, which the leg's pooled share hid in two
    /// flights of three.
    motion_untrue_pairs: Vec<String>,
    /// ★ THE SKY JUDGE across the leg's pairs (S7): the pairs read, the widest channel step over
    /// the sky's pixels, how many pairs stepped past the law's allowance, and the largest
    /// allowance the law gave (the eye's largest step between two frames).
    sky_pairs: u64,
    sky_widest: f64,
    sky_over: u64,
    sky_allowed_max: f64,
    /// ★ THE SKY'S LAG of each frame the leg read ([`sky_lag`]).
    sky_lag: Vec<(f64, f64)>,
    /// ★ THE BOARDING INSTRUMENT across the leg (2026-09-14): the band at the leg's FIRST sample
    /// (drawn, pending, urgent) — the sample that reads the whole-band rebuild a boarding cost;
    /// the ladders the terrain forgot before the leg started and over the leg, with the last
    /// forget; the scene swaps the view took and the last one's facing; and the gateway's own
    /// forced/deferred origin-swap counters at the leg's first and last sample.
    first_drawn: u64,
    first_pending: u64,
    first_urgent: u64,
    forgets_start: u64,
    forgets_end: u64,
    last_forget: Option<DevLadderForget>,
    swaps: u64,
    swap: Option<DevSceneSwap>,
    /// The WHOLESALE releases the terrain counted over the leg, and the last one it read.
    releases_start: u64,
    releases_end: u64,
    last_release: Option<DevBandRelease>,
    /// The frames whose own pose was stated in another realm's frame than the picture's origin.
    foreign_start: u64,
    foreign_end: u64,
    /// ★ THE CAMERA'S REFUSAL over the leg (2026-09-15): the frames the camera held its eye
    /// because the own pose named another realm, and the eye's largest single-frame jump against
    /// the largest single-frame displacement of the delivered pose in the picture's own frame.
    refusals_start: u64,
    refusals_end: u64,
    jump_m: f64,
    step_m: f64,
    gw_forced: (u64, u64),
    gw_deferred: (u64, u64),
    /// ★ THE WINDOW FRAME'S PARTS over the leg (minor 35): the gateway's counters at the start and
    /// the end — parts held apart, ticks expired undrawn, parts refused, and the composer passes
    /// that waited on a part (each one a picture drawn from part of a tick before minor 35).
    gw_parts: (GatewayParts, GatewayParts),
}

/// One recorded frame of a pair, read back from the run: its picture, its probe, its stamp, its
/// motion when the flight drew one (T1), and its render picture before the history when the flight
/// ran the reconstruction (T2).
struct PairFrame {
    rgba: image::RgbaImage,
    probe: image::RgbaImage,
    render: Option<image::RgbaImage>,
    stamp: vd_devproto::DevTerrainStamp,
    capture_frame: Option<u64>,
    motion: Option<MotionPicture>,
}

fn pair_frame(run: &Path, label: &str, index: u32) -> Option<PairFrame> {
    let rel = capture_rel_path(CaptureKind::Frame, &format!("{label}-{index:04}"));
    let rgba = image::open(run.join(&rel)).ok()?.to_rgba8();
    let probe = image::open(run.join(probe_rel_for(&rel))).ok()?.to_rgba8();
    let state: DevState =
        serde_json::from_str(&std::fs::read_to_string(run.join(state_rel_for(&rel))).ok()?).ok()?;
    let motion = std::fs::read(run.join(motion_rel_for(&rel)))
        .ok()
        .and_then(|bytes| MotionPicture::from_bytes(&bytes).ok());
    let render = image::open(run.join(render_rel_for(&rel)))
        .ok()
        .map(|i| i.to_rgba8());
    Some(PairFrame {
        rgba,
        probe,
        render,
        capture_frame: state.capture_frame,
        stamp: state.terrain_stamp?,
        motion,
    })
}

/// A recorded frame as the detector reads it: its bytes and the camera its stamp states. ★ Under the
/// reconstruction (T2, the design §12.3) the seam law reads the RENDER picture before the history, on
/// the probe's grid, at the frame's own jitter — so the history can never hide a pop from it.
fn frame_of(f: &PairFrame, w: usize, h: usize) -> Frame<'_> {
    Frame {
        rgba: f.render.as_ref().map_or(f.rgba.as_raw(), |r| r.as_raw()),
        probe: f.probe.as_raw(),
        width: w,
        height: h,
        camera: frame_camera(f.stamp.eye_body_m, f.stamp.camera_body_xyzw, w, h),
        // The overlay's rectangle, the stamp's own: its readouts are not the ground. An empty
        // rectangle (no overlay drawn) masks nothing.
        hud: {
            let r = f.stamp.hud_rect_px.map(f64::from);
            ((r[2] > r[0]) & (r[3] > r[1])).then_some(r)
        },
        jitter_px: f
            .stamp
            .reconstruction
            .map_or([0.0; 2], |r| r.jitter_px.map(f64::from)),
        // ★ THE OCCLUSION EDGES APART (T2): a jittered render picture draws a silhouette as a stair that
        // moves between two frames; the depth test's own separation names those pixels.
        edge_separation_per_m: if f.stamp.reconstruction.is_some() {
            edge_separation_per_m(w, h)
        } else {
            0.0
        },
        edge_reach_px: RENDER_EDGE_REACH_PX,
    }
}

/// ★ THE PROBE UNDER THE DISPLAY PICTURE (T2, the design §12.3): the render grid's probe read at the
/// nearest sample under each display pixel (`display_probe`); the picture's own probe where there is no
/// reconstruction (the two share one grid).
fn picture_probe(f: &PairFrame) -> Vec<u8> {
    let (dw, dh) = f.rgba.dimensions();
    let (pw, ph) = f.probe.dimensions();
    let jitter = f
        .stamp
        .reconstruction
        .map_or([0.0; 2], |r| r.jitter_px.map(f64::from));
    display_probe(
        f.probe.as_raw(),
        [pw as usize, ph as usize],
        [dw as usize, dh as usize],
        jitter,
    )
}

/// ★ THE DISPLAY PICTURE AS THE DETECTOR READS IT (T2, the design §12.3, the pop detector's reading 2):
/// the reconstruction's output, the probe under each display pixel, the unjittered camera at the
/// display size. ★ Its silhouettes are judged apart too, with the depth test's own separation (the
/// RENDER grid's) and the display pixel's own reach (`display_edge_reach_px`): MEASURED (2026-09-30, the
/// 240 m/s leg's first pairs) a near dune's crest against the far basin slides over it by parallax, and
/// 1 000–3 500 of its display pixels a pair stepped past the floor, where the render picture read two.
fn display_frame_of<'a>(f: &'a PairFrame, probe: &'a [u8]) -> Frame<'a> {
    let (w, h) = f.rgba.dimensions();
    let (w, h) = (w as usize, h as usize);
    let (rw, rh) = f.probe.dimensions();
    let (rw, rh) = (rw as usize, rh as usize);
    Frame {
        rgba: f.rgba.as_raw(),
        probe,
        width: w,
        height: h,
        camera: frame_camera(f.stamp.eye_body_m, f.stamp.camera_body_xyzw, w, h),
        hud: {
            let r = f.stamp.hud_rect_px.map(f64::from);
            ((r[2] > r[0]) & (r[3] > r[1])).then_some(r)
        },
        jitter_px: [0.0; 2],
        edge_separation_per_m: edge_separation_per_m(rw, rh),
        edge_reach_px: display_edge_reach_px(rw, w),
    }
}

/// THE POP DETECTOR's judgement of a leg's pairs: the judged pairs' sum, and how many pairs were
/// left out — a frame missing, or the two not consecutive (the stamp's own frame counter), or
/// not of one size or one body.
/// THE SKY JUDGE of one pair (S7, G-SKY-LANDING): THE AIR's step — the mean colour over the sky
/// region of both frames, against the law's allowance for the eye's step between them. The region
/// is every column's run of sky from the top (the probe's "nothing" kind in BOTH frames) minus a
/// MARGIN at its end, so the horizon's anti-aliased edge and the ground's own motion never enter:
/// the margin is one pixel (the edge) plus how far the horizon moves across the frame for the eye's
/// step (`Δ · px_per_rad / horizon`), rounded up. Pixels under the overlay are left out. MEASURED
/// before this form: a per-pixel widest step read 13–22 levels on a WALK at 1.4 m/s — the edge
/// pixels and the stars, which shift under a pixel and swing tens of levels while the air stands
/// still. The stars stay inside the region; a sub-pixel shift moves their light between pixels and
/// leaves the mean where it was. `None` where a frame has no sky row (no body with air under the
/// eye) or the region is empty.
fn judge_sky_pair(
    a: &PairFrame,
    b: &PairFrame,
    (pa, pb): (&[u8], &[u8]),
    w: usize,
    h: usize,
) -> Option<(f64, f64)> {
    // ★ THE DISPLAY PICTURE (T2, the design §12.3): the judge reads the picture the player sees through the
    // probe under each of its pixels (`picture_probe`), so an up-scaled picture is read at its own size.
    let sky = a.stamp.sky.as_ref()?;
    let scale_height_m = (sky.top_m - sky.bottom_m) / vd_client::sky::SHELL_TOP_SCALE_HEIGHTS;
    let (ea, eb) = (
        DVec3::from_array(a.stamp.eye_body_m),
        DVec3::from_array(b.stamp.eye_body_m),
    );
    let dr = (eb.length() - ea.length()).abs();
    let step_m = (eb - ea).length();
    let allowed = (2.0 * CHANNEL_LEVELS * dr / scale_height_m).max(1.0);
    let px_per_rad = h as f64 / vd_core::geometry::REFERENCE_VIEW_FOV_Y_RAD;
    let margin = 1 + (step_m * px_per_rad / a.stamp.horizon_m.max(1.0)).ceil() as usize;
    let hud = a.stamp.hud_rect_px.map(f64::from);
    let under_hud = |x: usize, y: usize| {
        (hud[2] > hud[0])
            & (hud[3] > hud[1])
            & ((x as f64 + 0.5) >= hud[0])
            & ((x as f64 + 0.5) <= hud[2])
            & ((y as f64 + 0.5) >= hud[1])
            & ((y as f64 + 0.5) <= hud[3])
    };
    let (ra, rb) = (a.rgba.as_raw(), b.rgba.as_raw());
    let is_sky = |probe: &[u8], i: usize| {
        vd_client_harness::probe::decode_probe([probe[i], probe[i + 1], probe[i + 2]]).kind == 0
    };
    let mut sum_a = [0u64; 3];
    let mut sum_b = [0u64; 3];
    let mut n = 0u64;
    for x in 0..w {
        // The column's run of sky from the top, in both frames.
        let mut run = 0usize;
        while run < h {
            let i = (run * w + x) * 4;
            if !is_sky(pa, i) || !is_sky(pb, i) {
                break;
            }
            run += 1;
        }
        let keep = run.saturating_sub(margin);
        for y in 0..keep {
            if under_hud(x, y) {
                continue;
            }
            let i = (y * w + x) * 4;
            for c in 0..3 {
                sum_a[c] += u64::from(ra[i + c]);
                sum_b[c] += u64::from(rb[i + c]);
            }
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let step = (0..3)
        .map(|c| (sum_a[c] as f64 - sum_b[c] as f64).abs() / n as f64)
        .fold(0.0_f64, f64::max);
    Some((step, allowed))
}

/// ★ THE SKY'S LAG (the design §6.3 and §12.3: the sky judge's lag reading, T2): one frame's display
/// picture against its own render picture — the frame as the main passes drew it, before the history,
/// so it holds no trail — over the sky region of the display's probe: each column's run of sky from the
/// top, less a margin at its end (one pixel for the horizon's edge and two render pixels for the
/// jitter's reach, in display pixels), outside the overlay. It returns the signed mean step of the
/// channel whose mean moved most, and the widest channel's mean absolute step, in levels. The sky
/// pixels reproject by rotation alone, so the history can trail the air's glow by its parallax (about
/// 0.23 display pixels a frame at 528 m/s, §6.3): a trail shows as a step that grows with the speed,
/// and the walk's step is the floor (the stars, drawn after the reconstruction, stand on the display
/// alone on every leg). Read, never judged: the owner rules a target. `None` without a render picture
/// or a sky region. Example: the hull flies level at 528 m/s toward the glow over the horizon; if the
/// history trails it, each frame's display shows the glow where the frames before it drew it, and the
/// signed step on that leg moves away from the walk's.
fn sky_lag(f: &PairFrame, q: &[u8]) -> Option<(f64, f64)> {
    let render = f.render.as_ref()?;
    let (dw, dh) = f.rgba.dimensions();
    let (dw, dh) = (dw as usize, dh as usize);
    let (rw, rh) = render.dimensions();
    let (rw, rh) = (rw as usize, rh as usize);
    let margin = 1 + (2 * dh).div_ceil(rh.max(1));
    let hud = f.stamp.hud_rect_px.map(f64::from);
    let under_hud = |x: usize, y: usize| {
        (hud[2] > hud[0])
            & (hud[3] > hud[1])
            & ((x as f64 + 0.5) >= hud[0])
            & ((x as f64 + 0.5) <= hud[2])
            & ((y as f64 + 0.5) >= hud[1])
            & ((y as f64 + 0.5) <= hud[3])
    };
    let is_sky =
        |i: usize| vd_client_harness::probe::decode_probe([q[i], q[i + 1], q[i + 2]]).kind == 0;
    let (d, r) = (f.rgba.as_raw(), render.as_raw());
    let mut signed = [0i64; 3];
    let mut absolute = [0u64; 3];
    let mut n = 0u64;
    for x in 0..dw {
        let mut run = 0usize;
        while run < dh && is_sky((run * dw + x) * 4) {
            run += 1;
        }
        for y in 0..run.saturating_sub(margin) {
            if under_hud(x, y) {
                continue;
            }
            let i = (y * dw + x) * 4;
            let j = (((2 * y + 1) * rh / (2 * dh)) * rw + (2 * x + 1) * rw / (2 * dw)) * 4;
            for c in 0..3 {
                let step = i64::from(d[i + c]) - i64::from(r[j + c]);
                signed[c] += step;
                absolute[c] += step.unsigned_abs();
            }
            n += 1;
        }
    }
    if n == 0 {
        return None;
    }
    let widest = signed
        .map(|s| s as f64 / n as f64)
        .into_iter()
        .fold(0.0_f64, |a, b| if b.abs() > a.abs() { b } else { a });
    let mean = absolute
        .iter()
        .map(|&a| a as f64 / n as f64)
        .fold(0.0_f64, f64::max);
    Some((widest, mean))
}

/// The sky judge's sum over a leg: pairs read, the widest step, the pairs past their allowance,
/// the largest allowance.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct SkyRead {
    pairs: u64,
    widest: f64,
    over: u64,
    allowed_max: f64,
}

/// What a leg's pairs read: the pairs judged and left out; the pop detector on the render picture (its
/// silhouettes apart) and, under the reconstruction, on the display picture; the sky judge; the motion
/// truth (the pairs that carried a motion, their sum, the untrue pairs); G-ALPHA's and G-RESET's findings.
#[derive(Default)]
struct PairsRead {
    judged: u64,
    skipped: u64,
    pop: PairRead,
    display_pairs: u64,
    pop_display: PairRead,
    /// ★ THE EYE (ruling B27): the steps it read, the steps holding a pop it sees, and those pops.
    eye_steps: u64,
    eye_pop_steps: u64,
    eye_pops: Vec<String>,
    sky: SkyRead,
    /// ★ THE SKY'S LAG of each frame read ([`sky_lag`]).
    sky_lag: Vec<(f64, f64)>,
    truth: (u64, TruthRead, Vec<String>),
    alpha_bad: u64,
    reset_bad: Vec<String>,
}

fn judge_pairs(pairs: &[(PathBuf, String)]) -> PairsRead {
    let cell = |rung: u8| f64::from(vd_seed::ladder::cell_m(rung));
    let mut reads = Vec::new();
    let mut displays = Vec::new();
    let mut out = PairsRead::default();
    let mut sky = SkyRead::default();
    let mut skipped = 0u64;
    let mut truth = (0u64, TruthRead::default(), Vec::new());
    for (run, label) in pairs {
        let (Some(a), Some(b)) = (pair_frame(run, label, 0), pair_frame(run, label, 1)) else {
            skipped += 1;
            eprintln!("terrain_moving_eye: the pair {label} lacks a frame, a probe or a stamp");
            continue;
        };
        let consecutive = b.stamp.frames == a.stamp.frames + 1;
        let same = a.rgba.dimensions() == b.rgba.dimensions() && a.stamp.realm == b.stamp.realm;
        if !consecutive || !same {
            skipped += 1;
            eprintln!(
                "terrain_moving_eye: the pair {label} is terrain frames {} and {} ({}), left out \
                 — capture frames {:?} and {:?}, ticks {:?} and {:?}, the eye moved {:.3} m",
                a.stamp.frames,
                b.stamp.frames,
                if same {
                    "not consecutive"
                } else {
                    "not one picture"
                },
                a.capture_frame,
                b.capture_frame,
                a.stamp.tick,
                b.stamp.tick,
                (DVec3::from_array(b.stamp.eye_body_m) - DVec3::from_array(a.stamp.eye_body_m))
                    .length()
            );
            continue;
        }
        // ★ G-ALPHA AND G-RESET (T2): under the reconstruction every display pixel is opaque, and the
        // history restarts only at the client's own first frame (a boarding, a swap, a rung's arrival
        // never restart it).
        for f in [&a, &b] {
            if let Some(r) = f.stamp.reconstruction {
                out.alpha_bad += f.rgba.pixels().filter(|p| p.0[3] != u8::MAX).count() as u64;
                if r.resets != [1, 0, 0, 0] {
                    out.reset_bad.push(format!(
                        "{label}: frame {} reads the restarts {:?} (the first frame, a lost device, a \
                         display size, a tool's jump)",
                        f.stamp.frames, r.resets
                    ));
                }
            }
        }
        // The probe's grid: the render picture's (under an up-scale the display picture is larger).
        let (w, h) = a.probe.dimensions();
        let (w, h) = (w as usize, h as usize);
        let (fa, fb) = (frame_of(&a, w, h), frame_of(&b, w, h));
        reads.push(judge_pair(&fa, &fb, &cell));
        // ★ THE DISPLAY PICTURE (T2): the probe under each display pixel; the pop detector reads the
        // reconstruction's output where it ran, and the sky judge reads it always.
        let (qa, qb) = (picture_probe(&a), picture_probe(&b));
        if a.render.is_some() & b.render.is_some() {
            let (da, db) = (display_frame_of(&a, &qa), display_frame_of(&b, &qb));
            displays.push(judge_pair(&da, &db, &cell));
        }
        // ★ THE SEAM LAW BY EYE (ruling B27): the pair's recorded frames on the DISPLAY picture (the
        // engine's screen dither on it), the step between the middle two of four.
        read_by_eye(run, label, [&a, &b], &cell, &mut out);
        // ★ THE MOTION TRUTH (T1): the second frame's still ground against the reference through
        // the first frame's camera.
        if let Some(motion) = &b.motion {
            let now = TruthFrame {
                probe: b.probe.as_raw(),
                motion,
                camera: fb.camera,
                jitter_px: fb.jitter_px,
            };
            let pair = motion_truth(&fa.camera, &now, &cell);
            if !pair.meets_target() {
                truth.2.push(format!(
                    "{label}: {:.3} px under which {TRUTH_SHARE} of {} still pixels stand (the \
                     worst {:.3} px), {:.3} px for {} new-chunk pixels",
                    pair.still.at(TRUTH_SHARE),
                    pair.still.judged,
                    pair.still.worst_px,
                    pair.new_rows.at(TRUTH_SHARE),
                    pair.new_rows.judged
                ));
            }
            truth.0 += 1;
            truth.1 = truth.1.plus(&pair);
        }
        out.sky_lag
            .extend([sky_lag(&a, &qa), sky_lag(&b, &qb)].into_iter().flatten());
        let (dw, dh) = a.rgba.dimensions();
        if let Some((step, allowed)) = judge_sky_pair(&a, &b, (&qa, &qb), dw as usize, dh as usize)
        {
            sky.pairs += 1;
            sky.widest = sky.widest.max(step);
            sky.over += u64::from(step > allowed);
            sky.allowed_max = sky.allowed_max.max(allowed);
            if step > allowed {
                eprintln!(
                    "terrain_moving_eye: THE SKY STEPPED on the pair {label}: {step:.3} levels \
                     against the law's {allowed:.2}"
                );
            }
        }
    }
    out.judged = reads.len() as u64;
    out.skipped = skipped;
    if out.eye_steps > 0 {
        eprintln!(
            "terrain_moving_eye: THE EYE read {} steps, {} holding a pop it sees",
            out.eye_steps, out.eye_pop_steps
        );
    }
    out.pop = sum_reads(&reads);
    out.display_pairs = displays.len() as u64;
    out.pop_display = sum_reads(&displays);
    out.sky = sky;
    out.truth = truth;
    out
}

/// ★ THE EYE'S READING of one recorded pair (ruling B27): the pair's first two frames and the frames the
/// flight recorded after them, while each is the next frame of one picture; on the display picture,
/// with the engine's screen dither, at the reference display — the pops the eye sees go to the leg.
fn read_by_eye(
    run: &Path,
    label: &str,
    pair: [&PairFrame; 2],
    cell: &dyn Fn(u8) -> f64,
    out: &mut PairsRead,
) {
    let more: Vec<PairFrame> = (2..POP_PAIR_FRAMES)
        .map_while(|k| pair_frame(run, label, k))
        .collect();
    let mut recorded: Vec<&PairFrame> = pair.to_vec();
    for f in &more {
        let last = recorded[recorded.len() - 1];
        if (f.stamp.frames != last.stamp.frames + 1)
            || (f.rgba.dimensions() != last.rgba.dimensions())
        {
            break;
        }
        recorded.push(f);
    }
    let probes: Vec<Vec<u8>> = recorded.iter().map(|f| picture_probe(f)).collect();
    let frames: Vec<Frame<'_>> = recorded
        .iter()
        .zip(&probes)
        .map(|(f, p)| display_frame_of(f, p))
        .collect();
    let Some(reading) = eye::read_step(&frames, cell, true, eye::REFERENCE_DISPLAY) else {
        return;
    };
    out.eye_steps += 1;
    out.eye_pop_steps += u64::from(!reading.pops.is_empty());
    for s in &reading.pops {
        out.eye_pops.push(format!(
            "{label}: a {:?} of {:?} ground (rung {}) {} px, {:.0} square arcminutes at ({}, {}), \
             contrast {:.4} on {:.1} cd/m² against the eye's {:.4}: level {:.2}",
            s.meeting,
            s.group,
            s.rung,
            s.pixels,
            s.area_arcmin2,
            s.at.0,
            s.at.1,
            s.contrast,
            s.field_cd_m2,
            s.threshold,
            s.visibility
        ));
    }
}

/// Which hull legs this flight runs (`VD_LEGS`): the indices into [`HULL_LEG_MPS`], and whether the
/// turning leg runs. The knob absent means every leg — the gate's own shape.
fn legs_wanted() -> (Vec<usize>, bool, bool, bool) {
    let Some(raw) = std::env::var(LEGS_ENV).ok() else {
        return ((0..HULL_LEG_MPS.len()).collect(), true, true, true);
    };
    let mut legs = Vec::new();
    let mut turning = false;
    let mut departure = false;
    let mut descent = false;
    for name in raw.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        if name.eq_ignore_ascii_case("turn") {
            turning = true;
        } else if name.eq_ignore_ascii_case("up") {
            departure = true;
        } else if name.eq_ignore_ascii_case("down") {
            descent = true;
        } else {
            let i: usize = name
                .parse()
                .unwrap_or_else(|_| panic!("{LEGS_ENV}: {name:?} is not a leg index or `turn`"));
            assert!(i < HULL_LEG_MPS.len(), "{LEGS_ENV}: no leg {i}");
            legs.push(i);
        }
    }
    (legs, turning, departure, descent)
}

/// ★ HOW LONG THE DEPARTURE'S CLIMB TAKES, in seconds: the time a hull at its own rated push needs
/// to cover the gap from its berth to [`DEPARTURE_RADII`] body radii, from rest —
/// `√(2 · distance / push)`. Derived from the hull's own rating and the body's own radius, never a
/// literal: a hull with a stronger rating flies the same leg in less time.
fn departure_s(radius_m: f64, berth_radius_m: f64) -> f64 {
    let push_mps2 = HULL_PUSH_MICRO_MPS2 as f64 / 1.0e6;
    let climb_m = (DEPARTURE_RADII * radius_m - berth_radius_m).max(0.0);
    (2.0 * climb_m / push_mps2).sqrt()
}

/// ★ THE GATEWAY'S ORIGIN-SWAP COUNTERS (the walk-aboard blank, `window.rs` `advance_covering`):
/// the swaps the window lane DEFERRED because the new chain did not cover the lineage, and the
/// swaps it FORCED after a whole hold. A forced swap ships a level with the hull alone.
fn gateway_swaps(admin: SocketAddr) -> (u64, u64) {
    let Some(body) = admin_get_body(admin, "/admin/snapshot", Some(Duration::from_secs(2))) else {
        return (0, 0);
    };
    let Ok(snapshot) = serde_json::from_str::<AdminSnapshot>(&body) else {
        return (0, 0);
    };
    snapshot
        .gateway
        .map(|g| (g.window_origin_swap_forced, g.window_origin_swap_deferred))
        .unwrap_or((0, 0))
}

/// ★ THE GATEWAY'S WINDOW-FRAME PART COUNTERS (minor 35, the far planets that blink): the parts it
/// held apart while their tick arrived, the ticks it let expire undrawn, the parts it refused, and the
/// composer passes that waited on a part.
#[derive(Clone, Copy, Debug, Default)]
struct GatewayParts {
    held: u64,
    expired: u64,
    malformed: u64,
    awaiting: u64,
}

fn gateway_parts(admin: SocketAddr) -> GatewayParts {
    let Some(body) = admin_get_body(admin, "/admin/snapshot", Some(Duration::from_secs(2))) else {
        return GatewayParts::default();
    };
    let Ok(snapshot) = serde_json::from_str::<AdminSnapshot>(&body) else {
        return GatewayParts::default();
    };
    snapshot
        .gateway
        .map(|g| GatewayParts {
            held: g.window_parts_held,
            expired: g.window_part_ticks_expired,
            malformed: g.window_parts_malformed,
            awaiting: g.window_pictures_awaiting_parts,
        })
        .unwrap_or_default()
}

/// ★ THE BOARDING INSTRUMENT, printed whole (2026-09-14): what the gateway's window lane did with
/// the origin swap, what the client's view took at it, and what the client's terrain forgot.
fn print_boarding_instrument(tag: &str, st: &DevState, gw: (u64, u64)) {
    let stamp = st.terrain_stamp.as_ref();
    eprintln!(
        "terrain_moving_eye/{tag}: THE BOARDING INSTRUMENT — the gateway forced {} origin swaps \
         and deferred {}; the view took {} swaps, the last {:?}; the terrain forgot {} ladders, \
         the last {:?}; the terrain released a band wholesale {} times, the last {:?}; the eye \
         stood in another realm's frame on {} frames; the camera refused the own pose on {} \
         frames and the eye's largest single-frame jump is {:.3} m against a delivered step of \
         {:.3} m; the band reads {} drawn, {} pending, {} \
         urgent; origin {:?}; rows {:?}",
        gw.0,
        gw.1,
        stamp.map_or(0, |s| s.scene_swaps),
        stamp.and_then(|s| s.swap.clone()),
        stamp.map_or(0, |s| s.ladders_forgotten),
        stamp.and_then(|s| s.last_forget.clone()),
        stamp.map_or(0, |s| s.band_releases),
        stamp.and_then(|s| s.last_release.clone()),
        stamp.map_or(0, |s| s.eye_foreign_frames),
        stamp.map_or(0, |s| s.eye_refusals),
        stamp.map_or(0.0, |s| s.eye_jump_m),
        stamp.map_or(0.0, |s| s.eye_step_m),
        stamp.map_or(0, |s| s.chunks_drawn),
        stamp.map_or(0, |s| s.chunks_pending),
        stamp.map_or(0, |s| s.chunks_urgent),
        st.origin,
        st.realm_boxes.iter().map(|b| &b.realm).collect::<Vec<_>>()
    );
}

/// * THE GAP'S OWN LINE (2026-09-16, the walk-gap measurement -- THE FLIGHT TEST ONLY, no product
///   code). The time course prints every twenty-fifth sample, so a band that goes incomplete on
///   seven samples of 1 234 can leave nothing in the log. This states ONE sample whole, and the
///   counters DIFFERENCED against the sample before it: the chunks the workers finished in that
///   interval and the mean wall time each of them cost. That mean is the nearest thing the stamp
///   carries to a per-chunk build time.
///
/// * WHAT THE STAMP NOW CARRIES (2026-09-16): the worst SINGLE chunk's build and its key, and the
///   LATCHED gap row - the missing urgent chunks by name, what the previous descent called each of
///   them, and what the descent did on that frame. `gap_record` prints the latched row.
fn gap_line(t: f64, stamp: &vd_devproto::DevTerrainStamp, prev: Option<(f64, [u64; 6])>) -> String {
    let now = [
        stamp.built_chunks,
        stamp.build_nanos,
        stamp.harvested,
        stamp.harvest_full,
        stamp.harvest_nanos,
        stamp.parent_waits,
    ];
    let (dt, d) = match prev {
        Some((pt, pv)) => (
            t - pt,
            [
                now[0].saturating_sub(pv[0]),
                now[1].saturating_sub(pv[1]),
                now[2].saturating_sub(pv[2]),
                now[3].saturating_sub(pv[3]),
                now[4].saturating_sub(pv[4]),
                now[5].saturating_sub(pv[5]),
            ],
        ),
        None => (0.0, [0u64; 6]),
    };
    let per_chunk_ms = if d[0] > 0 {
        d[1] as f64 / d[0] as f64 / 1.0e6
    } else {
        0.0
    };
    format!(
        "t {t:6.2} s - {} URGENT {:?}, {} pending, {} drawn {:?}, {} revealed, lead {:.2} m, \
         the builders at {:.0} chunks/s, the eye at {:.2} m/s, the ask bound to {:?}, rungs \
         {}..{}; since the sample before ({:.3} s): {} chunks built in {:.1} ms, {:.2} ms a \
         chunk; {} harvested ({} full caps) in {:.1} ms; the parent cache waited {} times; the \
         frame's peak {:.1} ms; {:.0} m up",
        stamp.chunks_urgent,
        stamp.urgent_per_rung,
        stamp.chunks_pending,
        stamp.chunks_drawn,
        stamp.chunks_per_rung,
        stamp.chunks_revealed,
        stamp.lead_m,
        stamp.build_rate_per_s,
        stamp.eye_speed_mps,
        stamp
            .ask_horizon_m
            .iter()
            .map(|m| m.round() as i64)
            .collect::<Vec<i64>>(),
        stamp.rung_min,
        stamp.rung_max,
        dt,
        d[0],
        d[1] as f64 / 1.0e6,
        per_chunk_ms,
        d[2],
        d[3],
        d[4] as f64 / 1.0e6,
        d[5],
        stamp.frame_peak_ms,
        stamp.altitude_m,
    )
}

/// THE LATCHED GAP ROW (2026-09-16, the walk-gap measurement -- THE FLIGHT TEST ONLY): the last
/// frame whose band went incomplete, named. A gap lasts ONE frame and the poll is every
/// forty-five milliseconds, so the live count sees about half of them; the stamp latches the last
/// row and this prints it whenever `urgent_frames` moved.
///
/// Each missing chunk states what the PREVIOUS descent's set called it: `absent` means this very
/// frame's own descent first wanted it (no builder could have had it), `urgent` means the ring
/// asked earlier and a builder is late. The DRAWN eye's own reading follows, so a chunk urgent for
/// the LEAD eye alone is told from one the picture already needs.
fn gap_record(t: f64, frames: u64, gap: &vd_devproto::DevBandGap, peak: (u64, &str)) -> String {
    let misses = gap
        .misses
        .iter()
        .map(|m| {
            format!(
                "{} (rung {}) was {}, {:.0} m from the drawn eye, its territory {}, the \
                 horizon {:.0} m, the drawn eye {} it",
                m.key,
                m.rung,
                m.was,
                m.near_drawn_m,
                m.territory_m.map_or_else(
                    || "unbounded (the top rung)".to_owned(),
                    |t| format!("{t:.0} m")
                ),
                m.horizon_m,
                if m.drawn_urgent {
                    "WANTS"
                } else {
                    "does NOT want"
                }
            )
        })
        .collect::<Vec<String>>();
    // ★ THE GAP'S BODY (2026-09-27): its angular width at the drawn eye, in reference pixels, so a
    // far body drawn as a point reads apart from the ground under the walker.
    let body_px = if gap.body_distance_m > gap.body_radius_m {
        2.0 * (gap.body_radius_m / gap.body_distance_m).asin() / vd_client::ladder_view::pixel_rad()
    } else {
        f64::INFINITY
    };
    format!(
        "t {t:6.2} s - THE LATCHED GAP of frame {} (this sample's frame {frames}): {} urgent \
         missing in {} (a body {:.0} m in radius {:.0} m from the eye, {body_px:.2} px wide); \
         the descent {} this frame, the lead eye had drifted {:.3} m of a {:.3} m step, {:.3} s \
         since the last descent, the lead {:.3} m; the worst single chunk ever built {:.1} ms \
         ({}); MISSING: {:?}",
        gap.frame,
        gap.urgent,
        gap.realm,
        gap.body_radius_m,
        gap.body_distance_m,
        if gap.descent {
            "RE-CUT the ring"
        } else {
            "did not run"
        },
        gap.drift_m,
        gap.step_m,
        gap.since_descent_s,
        gap.lead_m,
        peak.0 as f64 / 1.0e6,
        peak.1,
        misses
    )
}

/// ★ ONE POP PAIR: two consecutive frames at the client's rate under `label`, and the run the client wrote
/// them in; `None`, named in the log, when the client did not record both.
fn record_pair(devctl: u16, leg: &str, label: String, cwd: &Path) -> Option<(PathBuf, String)> {
    let reply = round_trip(
        devctl,
        &DevRequest::Record {
            fps: POP_PAIR_FPS,
            secs: f64::from(POP_PAIR_FRAMES) / f64::from(POP_PAIR_FPS),
            label: Some(label.clone()),
            consecutive: true,
            around_swap: None,
        },
    );
    match reply {
        DevResponse::Recorded { path, frames } if frames == u64::from(POP_PAIR_FRAMES) => {
            let run = Path::new(&path);
            let run = if run.is_absolute() {
                run.to_path_buf()
            } else {
                cwd.join(run)
            };
            Some((run, label))
        }
        other => {
            eprintln!("terrain_moving_eye/{leg}: the pair {label} was not recorded: {other:?}");
            None
        }
    }
}

/// ★ G-CROSSING (the design §12.4, the temporal path's T2; 2026-10-01): the frames a record holds around a
/// scene swap, and how many of them come before it (the readback ring holds eight).
const CROSSING_FRAMES: u32 = 16;
const CROSSING_BEFORE: u32 = 4;
/// A display pixel that steps more than this many levels from one frame to the next counts as changed
/// (the share beside the mean step; the engine's dither moves a still pixel by one level).
const CROSSING_STEP_LEVELS: u8 = 3;
/// ★ THE SWAP'S TOLERANCE (ruling B31, 2026-10-02, the owner: "We need to have very seamless experience,
/// believable, without any visual flickering or jumps. So if half-level provides that, then it's ok"): the
/// swap pair's mean step may stand over the widest pair beside it by at most HALF A LEVEL — the eight-bit
/// rounding of one display level, under anything the eye sees (the eye's rule, B27, judges what it sees
/// on every leg) — and its share of pixels past [`CROSSING_STEP_LEVELS`] by at most one in ten thousand.
const CROSSING_MEAN_TOLERANCE_LEVELS: f64 = 0.5;
/// See [`CROSSING_MEAN_TOLERANCE_LEVELS`].
const CROSSING_SHARE_TOLERANCE: f64 = 1e-4;

/// G-CROSSING's reading of one swap: the swap pair's mean step and share past [`CROSSING_STEP_LEVELS`],
/// and the widest of the pairs beside it (its mean step, and its share).
struct CrossingRead {
    swap_mean: f64,
    swap_share: f64,
    beside_mean: f64,
    beside_share: f64,
}

impl CrossingRead {
    /// Does the swap show, by ruling B31's tolerance?
    fn shows(&self) -> bool {
        (self.swap_mean > self.beside_mean + CROSSING_MEAN_TOLERANCE_LEVELS)
            | (self.swap_share > self.beside_share + CROSSING_SHARE_TOLERANCE)
    }
}

/// ★ RECORD AROUND THE NEXT SCENE SWAP (G-CROSSING): a second control connection asks the client for
/// [`CROSSING_FRAMES`] consecutive frames, [`CROSSING_BEFORE`] of them before its next scene swap, while
/// the first connection flies the crossing (a boarding); the thread answers the record's reply.
fn record_crossing(
    devctl: u16,
    label: String,
) -> std::thread::JoinHandle<Result<DevResponse, String>> {
    std::thread::spawn(move || {
        dev_roundtrip(
            devctl,
            &DevRequest::Record {
                fps: POP_PAIR_FPS,
                secs: f64::from(CROSSING_FRAMES) / f64::from(POP_PAIR_FPS),
                label: Some(label),
                consecutive: true,
                around_swap: Some(CROSSING_BEFORE),
            },
        )
    })
}

/// ★ G-CROSSING'S READING of one recorded crossing (the design §12.4: "the display picture's change in the
/// swap frame no larger than in the frames beside it"): each consecutive pair's mean step of the display
/// picture (the widest channel, every pixel outside the overlay) and its share of pixels past
/// [`CROSSING_STEP_LEVELS`]; the swap pair — its second frame counts one scene swap more — against the
/// widest of the pairs beside it (two on each side); and the history's restarts on every frame (G-RESET).
/// Prints every pair. `None` when the record holds no swap pair.
fn read_crossing(run: &Path, label: &str, frames: u32, what: &str) -> Option<CrossingRead> {
    use vd_client_harness::pop::HUD_MARGIN_PX;
    let held: Vec<PairFrame> = (0..frames)
        .map_while(|k| pair_frame(run, label, k))
        .collect();
    let mut steps: Vec<(f64, f64, bool)> = Vec::new();
    for pair in held.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        let consecutive = b.stamp.frames == a.stamp.frames + 1;
        let same = a.rgba.dimensions() == b.rgba.dimensions();
        if !(consecutive && same) {
            eprintln!(
                "terrain_moving_eye/{what}: G-CROSSING — frames {} and {} are not one picture's next frame",
                a.stamp.frames, b.stamp.frames
            );
            return None;
        }
        let w = a.rgba.dimensions().0 as usize;
        let hud = b.stamp.hud_rect_px.map(f64::from);
        let mut sum = 0u64;
        let mut past = 0u64;
        let mut n = 0u64;
        for (i, (pa, pb)) in a
            .rgba
            .as_raw()
            .chunks_exact(4)
            .zip(b.rgba.as_raw().chunks_exact(4))
            .enumerate()
        {
            let (x, y) = ((i % w) as f64 + 0.5, (i / w) as f64 + 0.5);
            let under = (hud[2] > hud[0])
                & (x >= hud[0] - HUD_MARGIN_PX)
                & (y >= hud[1] - HUD_MARGIN_PX)
                & (x <= hud[2] + HUD_MARGIN_PX)
                & (y <= hud[3] + HUD_MARGIN_PX);
            if under {
                continue;
            }
            let step = (0..3).map(|c| pa[c].abs_diff(pb[c])).max().unwrap_or(0);
            sum += u64::from(step);
            past += u64::from(step > CROSSING_STEP_LEVELS);
            n += 1;
        }
        let swap = b.stamp.scene_swaps > a.stamp.scene_swaps;
        let mean = sum as f64 / n.max(1) as f64;
        let share = past as f64 / n.max(1) as f64;
        eprintln!(
            "terrain_moving_eye/{what}: G-CROSSING — frames {} → {}: the mean step {mean:.3} levels, {share:.5}              of the pixels past {CROSSING_STEP_LEVELS} levels{}",
            a.stamp.frames,
            b.stamp.frames,
            if swap { " ← THE SWAP" } else { "" }
        );
        steps.push((mean, share, swap));
    }
    let restarts: Vec<[u64; 4]> = held
        .iter()
        .filter_map(|f| f.stamp.reconstruction.map(|r| r.resets))
        .collect();
    eprintln!(
        "terrain_moving_eye/{what}: G-CROSSING — {} frames read, the history's restarts on them {:?}",
        held.len(),
        restarts.iter().collect::<std::collections::BTreeSet<_>>()
    );
    let at = steps.iter().position(|s| s.2)?;
    let beside: Vec<(f64, f64)> = steps
        .iter()
        .enumerate()
        .filter(|(j, _)| (*j != at) & (j.abs_diff(at) <= 2))
        .map(|(_, s)| (s.0, s.1))
        .collect();
    Some(CrossingRead {
        swap_mean: steps[at].0,
        swap_share: steps[at].1,
        beside_mean: beside.iter().map(|b| b.0).fold(0.0_f64, f64::max),
        beside_share: beside.iter().map(|b| b.1).fold(0.0_f64, f64::max),
    })
}

/// The judged pairs' readings on a leg's read: the pop detector on both pictures, G-ALPHA, G-RESET,
/// the sky judge and the motion truth.
fn take_pairs(read: &mut LegRead, judged: PairsRead) {
    let (motion_pairs, motion, untrue_pairs) = judged.truth;
    read.motion_pairs = motion_pairs;
    read.motion = motion;
    read.motion_untrue_pairs = untrue_pairs;
    read.sky_pairs = judged.sky.pairs;
    read.sky_widest = judged.sky.widest;
    read.sky_over = judged.sky.over;
    read.sky_allowed_max = judged.sky.allowed_max;
    read.sky_lag = judged.sky_lag;
    read.pop_pairs = judged.judged;
    read.pop_skipped += judged.skipped;
    read.pop = judged.pop;
    read.display_pairs = judged.display_pairs;
    read.pop_display = judged.pop_display;
    read.eye_steps = judged.eye_steps;
    read.eye_pop_steps = judged.eye_pop_steps;
    read.eye_pops = judged.eye_pops;
    read.alpha_bad = judged.alpha_bad;
    read.reset_bad = judged.reset_bad;
}

/// ★ THE LANDING'S READ ([`LANDING_PAIR_EVERY_S`]): from the first chunk drawn, a pair every half second
/// until the window holds its artifacts and nothing is pending (or [`LANDING_PAIRS`] were recorded),
/// judged as a leg's pairs. The eye stands still, so every pixel whose rung changed is a chunk that
/// landed.
fn read_landing(devctl: u16, leg: &str, cwd: &Path) -> LegRead {
    let reply = round_trip(
        devctl,
        &DevRequest::WaitUntil {
            predicate: WaitPredicate {
                field: WaitField::TerrainChunksDrawn,
                op: WaitOp::Ge,
                value: 1,
            },
            max_ticks: TERRAIN_WAIT_TICKS,
        },
    );
    assert!(
        matches!(reply, DevResponse::State { .. }),
        "{leg}: the terrain never drew a chunk: {reply:?}"
    );
    let mut read = LegRead::default();
    let mut pairs: Vec<(PathBuf, String)> = Vec::new();
    let started = Instant::now();
    while pairs.len() < LANDING_PAIRS {
        let st = poll(devctl);
        let pending = st.terrain_stamp.as_ref().map_or(0, |s| s.chunks_pending);
        if (pending == 0) & vd_bins::pixel::unsolved_realms(&st).is_empty() {
            break;
        }
        assert!(
            started.elapsed() < vd_bins::pixel::SOLVE_DEADLINE,
            "{leg}: the landing never ended (pending {pending} after {:?})",
            vd_bins::pixel::SOLVE_DEADLINE
        );
        let label = format!("pop-landing-{:03}", pairs.len());
        match record_pair(devctl, leg, label, cwd) {
            Some(pair) => pairs.push(pair),
            None => read.pop_skipped += 1,
        }
        std::thread::sleep(Duration::from_secs_f64(LANDING_PAIR_EVERY_S));
    }
    eprintln!(
        "terrain_moving_eye/{leg}: THE LANDING — {} pairs recorded over {:.1} s of the ladder's          arrival",
        pairs.len(),
        started.elapsed().as_secs_f64()
    );
    take_pairs(&mut read, judge_pairs(&pairs));
    print_pairs(leg, &read);
    read
}

/// Read the band for `secs` seconds, one sample every `SAMPLE_MS`: the instrument is the stamp
/// the renderer writes every frame, polled through dev-control — never a sleep standing in for
/// a measurement.
#[allow(clippy::too_many_arguments)] // one leg's whole instrument list
fn read_band(
    devctl: u16,
    client_pid: u32,
    leg: &str,
    secs: f64,
    cwd: &Path,
    planet: RealmId,
    turn_until_s: Option<f64>,
    gw_admin: SocketAddr,
) -> LegRead {
    let mut read = LegRead {
        min_drawn: u64::MAX,
        gw_forced: (0, 0),
        gw_deferred: (0, 0),
        ..LegRead::default()
    };
    // ★ THE GATEWAY'S ORIGIN-SWAP COUNTERS at the leg's start: a FORCED swap ships a level with
    // the hull alone, which is the suspected cause of the band's rebuild.
    let (forced_start, deferred_start) = gateway_swaps(gw_admin);
    let parts_start = gateway_parts(gw_admin);
    let memory_start = MemoryRead::of(client_pid);
    let mut next_memory_s = MEMORY_COURSE_S;
    let started = Instant::now();
    // The counters at the first and the last sample: the leg's differences.
    let mut first: Option<[u64; 15]> = None;
    let mut last = [0u64; 15];
    let mut last_drawn = 0u64;
    let slug: String = leg
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '-' })
        .collect();
    let mut pairs: Vec<(PathBuf, String)> = Vec::new();
    let mut next_pair_s = 0.0;
    // THE PAIR INTERVAL follows the LEG's own length: a leg of the gate's length records a pair
    // every `POP_PAIR_EVERY_S` exactly as before, and a long leg records the same COUNT of pairs
    // spread over its own length.
    let pair_every_s = (secs / POP_PAIRS_PER_LEG).max(POP_PAIR_EVERY_S);
    // THE TURN: the axis held from the leg's start to half of `turn_until_s`, the opposite axis
    // to `turn_until_s`, then released (a torque and its counter-torque).
    let mut phase = u8::from(turn_until_s.is_some());
    if phase == 1 {
        throttle(devctl, TURN_AXES);
    }
    // * THE GAP'S OWN LINE carries three things across the samples: the previous sample's own
    // line (printed when a gap OPENS, so the log holds the sample before it), the previous
    // sample's counters (differenced) and the previous sample's urgent count (so the sample
    // AFTER a gap closes is printed too).
    let mut prev_line: Option<String> = None;
    let mut prev_counters: Option<(f64, [u64; 6])> = None;
    let mut prev_urgent: u64 = 0;
    // THE GAP LATCH's own reading at the sample before (2026-09-16): the count of frames whose
    // band went incomplete, so a moved count prints the row the stamp latched.
    let mut prev_urgent_frames: u64 = u64::MAX;
    while started.elapsed().as_secs_f64() < secs {
        let t = started.elapsed().as_secs_f64();
        if phase == 1 && turn_until_s.is_some_and(|until| t >= until * 0.5) {
            throttle(devctl, [-TURN_AXES[0], -TURN_AXES[1], -TURN_AXES[2]]);
            phase = 2;
        }
        if phase == 2 && turn_until_s.is_some_and(|until| t >= until) {
            throttle(devctl, [0.0, 0.0, 0.0]);
            let residual = cancel_spin(devctl, planet, leg);
            eprintln!(
                "terrain_moving_eye/{leg}: the turn is done at t {:.1} s, the residual spin \
                 {residual:.1}°/s",
                started.elapsed().as_secs_f64()
            );
            phase = 3;
        }
        // THE POP DETECTOR's pair: two frames at the client's rate, on the leg's clock.
        if started.elapsed().as_secs_f64() >= next_pair_s {
            let label = format!("pop-{slug}-{:03}", pairs.len());
            match record_pair(devctl, leg, label, cwd) {
                Some(pair) => pairs.push(pair),
                None => read.pop_skipped += 1,
            }
            next_pair_s += pair_every_s;
        }
        let st = poll(devctl);
        let stamp = st
            .terrain_stamp
            .as_ref()
            .unwrap_or_else(|| panic!("{leg}: no terrain stamp while the leg runs: {st:?}"));
        last = [
            stamp.urgent_frames,
            stamp.frames,
            stamp.built_chunks,
            stamp.build_nanos,
            stamp.harvested,
            stamp.harvest_full,
            stamp.parent_hits,
            stamp.parent_builds,
            stamp.parent_waits,
            stamp.harvest_nanos,
            // ★ THE CARD (ruling F9 item 2): what it built, what its boxes cost it, what the
            // frames granted it.
            stamp.card_boxes,
            stamp.card_nanos,
            stamp.card_budget_nanos,
            // ★ THE STAND-DOWN RULE: the frames that judged the queue, and those that stood the
            // card down.
            stamp.card_judged,
            stamp.card_stood_down,
        ];
        first.get_or_insert(last);
        // ★ THE BOARDING INSTRUMENT: the band at the leg's FIRST sample, and the forgets and
        // swaps the whole leg saw.
        if read.samples == 0 {
            read.first_drawn = stamp.chunks_drawn;
            read.first_pending = stamp.chunks_pending;
            read.first_urgent = stamp.chunks_urgent;
            read.forgets_start = stamp.ladders_forgotten;
            read.releases_start = stamp.band_releases;
            read.foreign_start = stamp.eye_foreign_frames;
            read.refusals_start = stamp.eye_refusals;
        }
        read.forgets_end = stamp.ladders_forgotten;
        read.releases_end = stamp.band_releases;
        read.foreign_end = stamp.eye_foreign_frames;
        read.refusals_end = stamp.eye_refusals;
        read.jump_m = stamp.eye_jump_m;
        read.step_m = stamp.eye_step_m;
        // ★ THE EYE NEVER JUMPS FARTHER THAN THE PILOT WAS DELIVERED (2026-09-15, the camera's
        // refusal), read on EVERY sample of every leg — the boarding's origin swap lands between
        // the settle and the leg's first sample, so a gate that reads only the settle reads the
        // counters before the disagreement exists. Both numbers are measured between two readings
        // of ONE realm's frame, so an origin swap is not a jump; the bound is the flight's own
        // largest delivered step, never a literal.
        assert!(
            stamp.eye_jump_m <= stamp.eye_step_m,
            "{leg}: the eye jumped {:.3} m in one frame while the delivered pose moved at most \
             {:.3} m in the picture's own frame — the camera placed an eye from a pose stated in \
             another realm ({} refusals, {} foreign frames)",
            stamp.eye_jump_m,
            stamp.eye_step_m,
            stamp.eye_refusals,
            stamp.eye_foreign_frames
        );
        if stamp.last_release.is_some() {
            read.last_release = stamp.last_release.clone();
        }
        read.swaps = stamp.scene_swaps;
        if stamp.last_forget.is_some() {
            read.last_forget = stamp.last_forget.clone();
        }
        if stamp.swap.is_some() {
            read.swap = stamp.swap.clone();
        }
        // THE MEMORY COURSE, once a minute: the footprint's growth since the leg began, so a
        // slow leak reads as a slope over a long leg (the soak).
        if started.elapsed().as_secs_f64() >= next_memory_s {
            let now_memory = MemoryRead::of(client_pid);
            eprintln!(
                "terrain_moving_eye/{leg}: THE MEMORY at t {:5.1} s — {}; grown by {}",
                started.elapsed().as_secs_f64(),
                now_memory,
                now_memory.since(memory_start)
            );
            next_memory_s += MEMORY_COURSE_S;
        }
        // THE TIME COURSE, every twenty-fifth sample: how the queue and the gap move, so a
        // capacity wall (the queue grows steadily) and a release storm (the screen empties at
        // once) read differently.
        if read.samples.is_multiple_of(25) {
            eprintln!(
                "terrain_moving_eye/{leg}: t {:5.1} s — {} drawn, {} pending, {} urgent {:?}, \
                 {} revealed, lead {:.1} m, {:.0} m up, rungs {}..{} {:?}, the builders at \
                 {:.0} chunks/s and the eye at {:.0} m/s with the ask bound to {:?}; the frame at \
                 {:.1} ms over {:?} with {} casters; the planet turned {:.1}° in the window",
                started.elapsed().as_secs_f64(),
                stamp.chunks_drawn,
                stamp.chunks_pending,
                stamp.chunks_urgent,
                stamp.urgent_per_rung,
                stamp.chunks_revealed,
                stamp.lead_m,
                stamp.altitude_m,
                stamp.rung_min,
                stamp.rung_max,
                stamp.chunks_per_rung,
                stamp.build_rate_per_s,
                stamp.eye_speed_mps,
                stamp
                    .ask_horizon_m
                    .iter()
                    .map(|m| m.round() as i64)
                    .collect::<Vec<i64>>(),
                stamp.frame_ms,
                stamp
                    .passes_ms
                    .iter()
                    .map(|(name, cpu, gpu)| format!("{name} {cpu:.1}/{gpu:.1}"))
                    .collect::<Vec<String>>(),
                stamp.shadow_casters,
                turned_deg(planet_facing(&st, planet))
            );
        }
        // EVERY GAP FRAME, not only the sampled ones (2026-09-16): the latch moves whenever a
        // frame's band went incomplete, so this prints a row the live count never showed.
        if stamp.urgent_frames != prev_urgent_frames {
            if let Some(gap) = stamp.last_gap.as_ref() {
                eprintln!(
                    "terrain_moving_eye/{leg}: {}",
                    gap_record(
                        t,
                        stamp.frames,
                        gap,
                        (stamp.build_peak_nanos, stamp.build_peak_key.as_str())
                    )
                );
            }
            prev_urgent_frames = stamp.urgent_frames;
        }
        let line = gap_line(t, stamp, prev_counters);
        if stamp.chunks_urgent > 0
            && prev_urgent == 0
            && let Some(before) = prev_line.as_deref()
        {
            eprintln!("terrain_moving_eye/{leg}: THE GAP, the sample BEFORE - {before}");
        }
        if stamp.chunks_urgent > 0 {
            eprintln!("terrain_moving_eye/{leg}: THE GAP - {line}");
        } else if prev_urgent > 0 {
            eprintln!("terrain_moving_eye/{leg}: THE GAP, the sample AFTER - {line}");
        }
        prev_urgent = stamp.chunks_urgent;
        prev_counters = Some((
            t,
            [
                stamp.built_chunks,
                stamp.build_nanos,
                stamp.harvested,
                stamp.harvest_full,
                stamp.harvest_nanos,
                stamp.parent_waits,
            ],
        ));
        prev_line = Some(line);
        read.samples += 1;
        read.max_urgent = read.max_urgent.max(stamp.chunks_urgent);
        read.urgent_samples += u64::from(stamp.chunks_urgent > 0);
        read.max_revealed = read.max_revealed.max(stamp.chunks_revealed);
        read.revealed_samples += u64::from(stamp.chunks_revealed > 0);
        read.max_pending = read.max_pending.max(stamp.chunks_pending);
        read.min_drawn = read.min_drawn.min(stamp.chunks_drawn);
        last_drawn = stamp.chunks_drawn;
        read.max_lead_m = read.max_lead_m.max(stamp.lead_m);
        // ★ THE BOUNDED ASK (ruling F9 item 1): what the client measured, and how far in the
        // finest rung came. The tightest sample is the one whose finest rung stands nearest.
        read.max_rate = read.max_rate.max(stamp.build_rate_per_s);
        read.min_rate = if read.min_rate > 0.0 {
            read.min_rate.min(stamp.build_rate_per_s)
        } else {
            stamp.build_rate_per_s
        };
        read.max_speed_mps = read.max_speed_mps.max(stamp.eye_speed_mps);
        // The card's two smoothed readings, and the leg's own worst frame.
        read.card_per_box_ms = stamp.card_per_box_ms;
        read.card_boxes_per_frame = stamp.card_boxes_per_frame;
        read.card_capacity_per_s = stamp.card_capacity_per_s;
        read.card_device_timed = stamp.card_device_timed;
        read.frame_peak_ms = read.frame_peak_ms.max(stamp.frame_peak_ms);
        if read.work_first.is_empty() {
            read.work_first = stamp.frame_work_ns.clone();
        }
        read.work_last = stamp.frame_work_ns.clone();
        for (name, _, peak, _) in &stamp.frame_work_ns {
            let worst = read.work_peak.entry(name.clone()).or_insert(0);
            *worst = (*worst).max(*peak);
        }
        if !stamp.ask_horizon_m.is_empty() {
            read.bound_samples += 1;
            let tightest = read.tightest_horizon_m.first().copied().unwrap_or(f64::MAX);
            if stamp.ask_horizon_m[0] < tightest {
                read.tightest_horizon_m = stamp.ask_horizon_m.clone();
            }
        }
        std::thread::sleep(Duration::from_millis(SAMPLE_MS));
    }
    let (forced_end, deferred_end) = gateway_swaps(gw_admin);
    read.gw_forced = (forced_start, forced_end);
    read.gw_deferred = (deferred_start, deferred_end);
    read.gw_parts = (parts_start, gateway_parts(gw_admin));
    take_pairs(&mut read, judge_pairs(&pairs));
    let first = first.unwrap_or(last);
    // A counter that went backwards (a client restart mid-leg) is refused, not wrapped.
    assert!(
        first.iter().zip(last.iter()).all(|(a, b)| a <= b),
        "{leg}: a stamp counter went backwards — the client restarted during the leg"
    );
    read.gap_frames = last[0].saturating_sub(first[0]);
    read.frames = last[1].saturating_sub(first[1]);
    read.built = last[2].saturating_sub(first[2]);
    read.build_nanos = last[3].saturating_sub(first[3]);
    read.harvested = last[4].saturating_sub(first[4]);
    read.harvest_full = last[5].saturating_sub(first[5]);
    read.parent_hits = last[6].saturating_sub(first[6]);
    read.parent_builds = last[7].saturating_sub(first[7]);
    read.parent_waits = last[8].saturating_sub(first[8]);
    read.harvest_nanos = last[9].saturating_sub(first[9]);
    read.card_boxes = last[10].saturating_sub(first[10]);
    read.card_nanos = last[11].saturating_sub(first[11]);
    read.card_budget_nanos = last[12].saturating_sub(first[12]);
    read.card_judged = last[13].saturating_sub(first[13]);
    read.card_stood_down = last[14].saturating_sub(first[14]);
    read.memory_end = MemoryRead::of(client_pid);
    read.memory_grew = read.memory_end.since(memory_start);
    // THE CLIENT'S MEMORY over the leg (ruling V17 item 1): the footprint at the end, and what
    // grew, beside the chunks the leg uploaded — the growth per uploaded chunk, not per drawn
    // chunk, is what a leak reads as.
    eprintln!(
        "terrain_moving_eye/{leg}: THE MEMORY — at the end {}; over the leg it grew by {} \
         while {} chunks were harvested and the screen ended at {} chunks",
        read.memory_end, read.memory_grew, read.harvested, last_drawn
    );
    // THE THREE RATES (M8-2a, ruling V15): what the workers build, what the engine harvests, and
    // the frames — per second of the leg — with the mean build time and the share of frames whose
    // harvest filled its cap. A harvest at its cap on most frames is the wall.
    eprintln!(
        "terrain_moving_eye/{leg}: THE THREE RATES — {:.1} frames/s, the workers ran {:.0} \
         jobs/s ({:.2} ms of wall time each, a wait on a sibling's parent included), the engine \
         harvested {:.0} chunks/s ({:.2} ms of the main thread each), the harvest filled its cap \
         on {} of {} frames",
        read.frames as f64 / secs,
        read.built as f64 / secs,
        if read.built > 0 {
            read.build_nanos as f64 / read.built as f64 / 1.0e6
        } else {
            0.0
        },
        read.harvested as f64 / secs,
        if read.harvested > 0 {
            read.harvest_nanos as f64 / read.harvested as f64 / 1.0e6
        } else {
            0.0
        },
        read.harvest_full,
        read.frames
    );
    // ★ THE BOUNDED ASK (ruling F9 item 1): what the client measured about its builders and its
    // own motion, and how far in the finest rungs came. With the bound in force the band's gap
    // below is read at the DRAWN rung — the ask no longer holds a finer chunk the picture is not
    // waiting for, so a column whose finest chunk is absent but whose next-rung chunk is drawn
    // counts as COMPLETE, which is the number ruling F9 asks for.
    eprintln!(
        "terrain_moving_eye/{leg}: THE BOUNDED ASK — the builders measured {:.0} to {:.0} \
         chunks/s, the eye up to {:.1} m/s; the ask was bound on {} of {} samples; the tightest \
         horizons (metres, finest rung first) {:?}",
        read.min_rate,
        read.max_rate,
        read.max_speed_mps,
        read.bound_samples,
        read.samples,
        read.tightest_horizon_m
            .iter()
            .map(|m| m.round() as i64)
            .collect::<Vec<i64>>()
    );
    // ★ THE CARD AS A SECOND BUILDER (ruling F9 item 2): what the card built over this leg, what
    // one box cost it as it measured itself, and how much of its share of the frames it used. A
    // card that is off, or one the self-check refused, reads zeroes on every count.
    eprintln!(
        "terrain_moving_eye/{leg}: THE CARD — built {} boxes ({:.0} a second, {:.0} % of the \
         chunks built), {:.2} ms a box by {}; the frames granted it {:.2} ms each \
         and it spent {:.2} ms of each ({:.0} % of its budget); its budget allows {:.1} boxes a \
         frame and it states {:.0} chunks/s of capacity; the stand-down rule judged {} frames and \
         stood the card down on {} of them ({:.0} %)",
        read.card_boxes,
        read.card_boxes as f64 / secs,
        if read.built + read.card_boxes > 0 {
            100.0 * read.card_boxes as f64 / (read.built + read.card_boxes) as f64
        } else {
            0.0
        },
        read.card_per_box_ms,
        if read.card_device_timed {
            "the device's own clock"
        } else {
            "the host's wall clock"
        },
        if read.frames > 0 {
            read.card_budget_nanos as f64 / read.frames as f64 / 1.0e6
        } else {
            0.0
        },
        if read.frames > 0 {
            read.card_nanos as f64 / read.frames as f64 / 1.0e6
        } else {
            0.0
        },
        if read.card_budget_nanos > 0 {
            100.0 * read.card_nanos as f64 / read.card_budget_nanos as f64
        } else {
            0.0
        },
        read.card_boxes_per_frame,
        read.card_capacity_per_s,
        read.card_judged,
        read.card_stood_down,
        if read.card_judged > 0 {
            100.0 * read.card_stood_down as f64 / read.card_judged as f64
        } else {
            0.0
        }
    );
    // ★ THE FRAME'S WORK (ruling F9 item 1's frame bar): what the bounded ask's own pieces cost
    // the MAIN THREAD, per frame of this leg. A frame rate that falls with the bound on is one of
    // these pieces or none of them, and this line is how the flight says which.
    eprintln!(
        "terrain_moving_eye/{leg}: THE FRAME'S WORK — {}",
        frame_work(&read)
    );
    // THE LEG'S WORST SINGLE FRAME, from the stamp's own rolling peak over one second: the
    // measurement a second builder on the renderer's device is judged by, beside the mean.
    eprintln!(
        "terrain_moving_eye/{leg}: THE FRAME'S PEAK — the worst single frame {:.1} ms",
        read.frame_peak_ms
    );
    eprintln!(
        "terrain_moving_eye/{leg}: THE PARENT CACHE — {} hits, {} builds, {} waits ({:.0} % hit)",
        read.parent_hits,
        read.parent_builds,
        read.parent_waits,
        if read.parent_hits + read.parent_builds > 0 {
            100.0 * read.parent_hits as f64 / (read.parent_hits + read.parent_builds) as f64
        } else {
            0.0
        }
    );
    eprintln!(
        "terrain_moving_eye/{leg}: {} samples over {secs:.0} s — the band's gap peaked at {} \
         urgent chunks ({} samples with a gap, {} FRAMES with a gap); the reveals past the \
         horizon at {} chunks ({} samples); the queue at {} pending, {} chunks on screen at the \
         least, the lead up to {:.1} m",
        read.samples,
        read.max_urgent,
        read.urgent_samples,
        read.gap_frames,
        read.max_revealed,
        read.revealed_samples,
        read.max_pending,
        read.min_drawn,
        read.max_lead_m
    );
    // ★ THE BOARDING INSTRUMENT for this leg (2026-09-14).
    eprintln!(
        "terrain_moving_eye/{leg}: THE BOARDING INSTRUMENT — the leg's FIRST sample read {} \
         drawn, {} pending, {} urgent; the terrain had forgotten {} ladders at the start and {} \
         at the end, the last {:?}; the view had taken {} scene swaps, the last {:?}; the \
         terrain released a realm's band wholesale {} times at the start and {} at the end, the \
         last {:?}; the eye stood in another realm's frame on {} frames at the start and {} at \
         the end; the camera refused the own pose on {} frames at the start and {} at the end, \
         and the eye's largest single-frame jump is {:.3} m against a delivered step of {:.3} m; \
         gateway forced {} origin swaps (from {}) and deferred {} (from {})",
        read.first_drawn,
        read.first_pending,
        read.first_urgent,
        read.forgets_start,
        read.forgets_end,
        read.last_forget,
        read.swaps,
        read.swap,
        read.releases_start,
        read.releases_end,
        read.last_release,
        read.foreign_start,
        read.foreign_end,
        read.refusals_start,
        read.refusals_end,
        read.jump_m,
        read.step_m,
        read.gw_forced.1,
        read.gw_forced.0,
        read.gw_deferred.1,
        read.gw_deferred.0
    );
    let (p0, p1) = read.gw_parts;
    eprintln!(
        "terrain_moving_eye/{leg}: THE WINDOW FRAME'S PARTS — over the leg the gateway held {} \
         parts apart while their tick arrived, built {} pictures from the newest WHOLE tick while \
         a newer tick waited on a part (before minor 35 each was a picture with that part's realms \
         missing), let {} ticks expire undrawn and refused {} parts",
        p1.held.saturating_sub(p0.held),
        p1.awaiting.saturating_sub(p0.awaiting),
        p1.expired.saturating_sub(p0.expired),
        p1.malformed.saturating_sub(p0.malformed)
    );
    print_pairs(leg, &read);
    read
}

/// ★ WHAT A LEG'S PAIRS READ, printed: the sky judge, the pop detector on both pictures with the seam
/// law's verdict, G-ALPHA, G-RESET and the motion truth.
fn print_pairs(leg: &str, read: &LegRead) {
    eprintln!(
        "terrain_moving_eye/{leg}: THE SKY JUDGE — {} pairs read, the widest step of the air's \
         mean {:.3} levels, {} pairs past the law's allowance (the largest allowance {:.2} levels)",
        read.sky_pairs, read.sky_widest, read.sky_over, read.sky_allowed_max
    );
    if !read.sky_lag.is_empty() {
        let mut signed: Vec<f64> = read.sky_lag.iter().map(|l| l.0).collect();
        let mut mean: Vec<f64> = read.sky_lag.iter().map(|l| l.1).collect();
        signed.sort_by(f64::total_cmp);
        mean.sort_by(f64::total_cmp);
        eprintln!(
            "terrain_moving_eye/{leg}: THE SKY'S LAG (T2; the display's sky against its own frame's \
             render picture) — {} frames: the signed step {:+.3} levels at the median ({:+.3} to \
             {:+.3}), the mean step {:.3} at the median (the widest {:.3})",
            signed.len(),
            signed[signed.len() / 2],
            signed[0],
            signed[signed.len() - 1],
            mean[mean.len() / 2],
            mean[mean.len() - 1]
        );
    }
    eprintln!(
        "terrain_moving_eye/{leg}: THE POP DETECTOR — {} pairs judged ({} left out), {} pixels \
         compared ({} nearer than the limit, which reached {:.0} m; {} off the first frame), {} \
         crossed a rung boundary, the floor at {} levels, {} past the floor, the widest {} \
         levels; per boundary (finer rung, crossed, past the floor, widest) {:?}",
        read.pop_pairs,
        read.pop_skipped,
        read.pop.compared,
        read.pop.near_skipped,
        read.pop.near_limit_m,
        read.pop.off_frame,
        read.pop.crossed(),
        read.pop.floor(),
        read.pop.over_floor(),
        read.pop.widest(),
        read.pop
            .boundary_reads()
            .iter()
            .map(|b| (b.finer, b.crossed, b.over_floor, b.widest))
            .collect::<Vec<_>>()
    );
    let (edges, edge_widest) = read.pop.edge_read();
    if edges > 0 {
        eprintln!(
            "terrain_moving_eye/{leg}: THE RENDER PICTURE'S SILHOUETTES (T2, read apart from the seam \
             law) — {edges} pixels, the widest step {edge_widest} levels"
        );
    }
    if read.display_pairs > 0 {
        let d = &read.pop_display;
        eprintln!(
            "terrain_moving_eye/{leg}: THE POP DETECTOR ON THE DISPLAY PICTURE (T2) — {} pairs, {} \
             pixels compared ({} nearer than the limit; {} off the first frame), {} crossed a rung \
             boundary, the floor at {} levels, {} past the floor, the widest {} levels; per boundary \
             (finer rung, crossed, past the floor, widest) {:?}",
            read.display_pairs,
            d.compared,
            d.near_skipped,
            d.off_frame,
            d.crossed(),
            d.floor(),
            d.over_floor(),
            d.widest(),
            d.boundary_reads()
                .iter()
                .map(|b| (b.finer, b.crossed, b.over_floor, b.widest))
                .collect::<Vec<_>>()
        );
    }
    if read.alpha_bad > 0 {
        eprintln!(
            "terrain_moving_eye/{leg}: G-ALPHA — {} display pixels are not opaque",
            read.alpha_bad
        );
    }
    for bad in &read.reset_bad {
        eprintln!("terrain_moving_eye/{leg}: G-RESET — {bad}");
    }
    if read.motion_pairs > 0 {
        let m = &read.motion;
        eprintln!(
            "terrain_moving_eye/{leg}: THE MOTION TRUTH — {} pairs, {} still ground pixels judged: \
             {:.3} px under which {TRUTH_SHARE} of them stand (the target {TRUTH_RESIDUAL_PX} px), \
             the worst {:.3} px; THE NEW CHUNKS' still pixels: {} judged, {:.3} px under which \
             {TRUTH_SHARE} of them stand, the worst {:.3} px ({} of their pixels moving); left out: \
             {} moving, {} nearer than the reference's limit (which reached {:.0} m), {} behind the \
             last eye, {} with no motion written",
            read.motion_pairs,
            m.still.judged,
            m.still.at(TRUTH_SHARE),
            m.still.worst_px,
            m.new_rows.judged,
            m.new_rows.at(TRUTH_SHARE),
            m.new_rows.worst_px,
            m.new_moving,
            m.moving,
            m.near,
            m.limit_m,
            m.behind,
            m.uncovered
        );
        for pair in &read.motion_untrue_pairs {
            eprintln!("terrain_moving_eye/{leg}: A PAIR'S MOTION IS NOT TRUE — {pair}");
        }
    }
    for (picture, bad) in seam_breaches(read) {
        eprintln!(
            "terrain_moving_eye/{leg}: the level rule (a reading since ruling B27: {} of a boundary's \
             crossed pixels plus {} a pair past the floor) is past its allowance on the {picture} \
             picture — per boundary (finer rung, crossed, past the floor, widest) {:?}",
            SEAM_RULE.share,
            SEAM_RULE.per_pair,
            bad.iter()
                .map(|b| (b.finer, b.crossed, b.over_floor, b.widest))
                .collect::<Vec<_>>()
        );
    }
    eprintln!(
        "terrain_moving_eye/{leg}: THE EYE (ruling B27) read {} steps on the display picture, {} \
         holding a pop it sees",
        read.eye_steps, read.eye_pop_steps
    );
    for pop in &read.eye_pops {
        eprintln!("terrain_moving_eye/{leg}: A POP THE EYE SEES — {pop}");
    }
}

/// THE LEVEL RULE on a leg (`SEAM_RULE`; a READING since ruling B27 made the eye's rule the law): per
/// picture read, the boundaries whose pixels past the floor exceed the rule's allowance over the leg's
/// pairs; empty where it holds.
fn seam_breaches(read: &LegRead) -> Vec<(&'static str, Vec<BoundaryRead>)> {
    [
        ("render", read.pop_pairs, &read.pop),
        ("display", read.display_pairs, &read.pop_display),
    ]
    .into_iter()
    .map(|(picture, pairs, pop)| (picture, SEAM_RULE.breaches(pop, pairs)))
    .filter(|(_, bad)| !bad.is_empty())
    .collect()
}

/// THE PLANET'S MOTION THROUGH THE EYE'S FRAME: where the planet's row stands in the picture. For
/// a character on the planet it stands still; for a character inside a flying hull it moves at
/// the hull's own speed, the other way.
/// How long a boarding waits for the planet's row to reach the window after the origin swap.
const PLANET_ROW_DEADLINE: Duration = Duration::from_secs(20);

/// Wait until the planet's row is in the pilot's window (the realm feed re-delivers it after the
/// origin swap; MEASURED once: a speed poll right after "settled" found the hull's own box alone).
fn await_planet_row(devctl: u16, planet: RealmId) {
    let label = format!("{planet:?}");
    let started = Instant::now();
    loop {
        let st = poll(devctl);
        if st.realm_boxes.iter().any(|b| b.realm == label) {
            return;
        }
        assert!(
            started.elapsed() < PLANET_ROW_DEADLINE,
            "the planet's row {label} never reached the window after the boarding: {st:?}"
        );
        std::thread::sleep(Duration::from_millis(SETTLE_POLL_MS));
    }
}

/// The planet's box facing in the pilot's window: how the planet's frame turns in the frame the
/// window draws (the hull's, aboard), as a quaternion.
fn planet_facing(state: &DevState, planet: RealmId) -> vd_core::glam::DQuat {
    let label = format!("{planet:?}");
    let row = state
        .realm_boxes
        .iter()
        .find(|b| b.realm == label)
        .unwrap_or_else(|| panic!("the planet's row {label} is in the window: {state:?}"));
    vd_core::glam::DQuat::from_array(row.facing).normalize()
}

/// How far a facing has turned from the identity, in degrees, 0 to 360 (its own axis's sense).
fn turned_deg(q: vd_core::glam::DQuat) -> f64 {
    let v = DVec3::new(q.x, q.y, q.z).length();
    (2.0 * v.atan2(q.w)).to_degrees().rem_euclid(360.0)
}

fn planet_centre(state: &DevState, planet: RealmId) -> DVec3 {
    let label = format!("{planet:?}");
    let row = state
        .realm_boxes
        .iter()
        .find(|b| b.realm == label)
        .unwrap_or_else(|| panic!("the planet's row {label} is in the window: {state:?}"));
    DVec3::from_array(row.center)
}

/// The speed of the eye through the planet, MEASURED from two polls `SPEED_INTERVAL` apart, in
/// metres per second.
fn measure_speed(devctl: u16, planet: RealmId) -> f64 {
    // ★ A MEASUREMENT THAT READS TWO FRAMES AS ONE IS A WRONG MEASUREMENT (2026-09-15, the
    // camera's own rule applied to the instrument). The planet's box is stated in the realm the
    // window composes the picture in; a boarding swaps that realm from the planet to the hull, and
    // the two readings then differ by the planet's RADIUS with nothing having moved. MEASURED
    // before this check: the 1.4 m/s hull leg reported "coasted at about 3 175 000 m/s" in four
    // flights of six — 6 351 km over the two-second window — and the push never fired, so the leg
    // never flew at its own speed. A pair that straddles an origin change is refused and read
    // again.
    let started = Instant::now();
    loop {
        let a = poll(devctl);
        let t0 = Instant::now();
        let c0 = hull_in_planet(&a, planet);
        std::thread::sleep(SPEED_INTERVAL);
        let b = poll(devctl);
        let dt = t0.elapsed().as_secs_f64();
        let c1 = hull_in_planet(&b, planet);
        if a.origin == b.origin {
            return (c1 - c0).length() / dt;
        }
        assert!(
            started.elapsed() < PUSH_DEADLINE,
            "the window's origin changed under every speed reading: {:?} then {:?}",
            a.origin,
            b.origin
        );
        eprintln!(
            "terrain_moving_eye: the speed reading straddled an origin swap ({:?} then {:?}) — \
             reading it again",
            a.origin, b.origin
        );
    }
}

/// THE HULL'S PLACE IN THE PLANET'S FRAME, from the planet's box in the pilot's window: the
/// facing's inverse on the centre's negative. Rotation-invariant — MEASURED with the box's centre
/// alone: a hull spinning five degrees a second read 587 km/s, the centre swinging on a 6 371 km
/// lever, and the push to 528 m/s never fired.
fn hull_in_planet(state: &DevState, planet: RealmId) -> DVec3 {
    planet_facing(state, planet).inverse() * -planet_centre(state, planet)
}

/// THE YAW RATE of the hull, degrees a second, signed about the turn axis: the planet's facing in
/// the window read twice, `SPIN_RATE_WINDOW` apart.
fn yaw_rate_deg_s(devctl: u16, planet: RealmId) -> f64 {
    let q0 = planet_facing(&poll(devctl), planet);
    let t0 = Instant::now();
    std::thread::sleep(SPIN_RATE_WINDOW);
    let q1 = planet_facing(&poll(devctl), planet);
    let dt = t0.elapsed().as_secs_f64();
    let r = (q1 * q0.inverse()).normalize();
    let axis = DVec3::new(r.x, r.y, r.z);
    let angle = 2.0 * axis.length().atan2(r.w);
    let signed = if axis.y < 0.0 { -angle } else { angle };
    signed.to_degrees() / dt
}

/// CANCEL THE SPIN: the turn axis is a torque (MEASURED: a hold turned the hull at
/// `TURN_ACCEL_DEG_S2` a second for every second held, and it kept spinning after release), so
/// after the counter-turn a residual rate remains; each round reads the rate and holds the
/// opposite axis for the time that rate takes to cancel, until the hull is at rest within
/// `SPIN_REST_DEG_S`. The product's own answer is a ship's safety block (ruling 2026-08-27, item
/// 4: slowing is gameplay); the instrument closes the loop itself.
fn cancel_spin(devctl: u16, planet: RealmId, leg: &str) -> f64 {
    let mut rate = yaw_rate_deg_s(devctl, planet);
    for round in 0..SPIN_CANCEL_ROUNDS {
        if rate.abs() < SPIN_REST_DEG_S {
            break;
        }
        let hold_s = (rate.abs() / TURN_ACCEL_DEG_S2).min(SPIN_HOLD_MAX_S);
        let sign = if rate > 0.0 { 1.0 } else { -1.0 };
        throttle(
            devctl,
            [
                -sign * TURN_AXES[0],
                -sign * TURN_AXES[1],
                -sign * TURN_AXES[2],
            ],
        );
        std::thread::sleep(Duration::from_secs_f64(hold_s));
        throttle(devctl, [0.0, 0.0, 0.0]);
        let after = yaw_rate_deg_s(devctl, planet);
        eprintln!(
            "terrain_moving_eye/{leg}: spin round {round}: {rate:.1}°/s, held the opposite axis \
             {hold_s:.2} s, now {after:.1}°/s"
        );
        rate = after;
    }
    rate
}

/// Push the hull along its nose until it passes `target_mps`, then release the stick: the hull
/// coasts. The push time is derived from the hull's own rating and the speed it has; the speed is
/// then measured, and the push repeated while it falls short.
fn push_to(devctl: u16, planet: RealmId, target_mps: f64) -> f64 {
    let push_mps2 = HULL_PUSH_MICRO_MPS2 as f64 / 1.0e6;
    let started = Instant::now();
    let mut speed = measure_speed(devctl, planet);
    while speed < target_mps {
        assert!(
            started.elapsed() < PUSH_DEADLINE,
            "the hull never reached {target_mps} m/s (at {speed:.1} m/s)"
        );
        let need_s = (target_mps - speed) / push_mps2;
        throttle(devctl, [1.0, 0.0, 0.0]);
        std::thread::sleep(Duration::from_secs_f64(need_s.max(0.05)));
        throttle(devctl, [0.0, 0.0, 0.0]);
        speed = measure_speed(devctl, planet);
        eprintln!("terrain_moving_eye: pushed {need_s:.2} s, the hull flies at {speed:.1} m/s");
    }
    speed
}

/// A stand on the planet: the character's offset in the planet's frame and its facing.
struct Stand {
    offset_m: DVec3,
    orient: vd_core::glam::DQuat,
}

fn stand(d: DVec3, height_m: f64, surface_m: f64, forward: DVec3) -> Stand {
    let up = (d - forward * forward.dot(d)).normalize();
    let right = forward.cross(up).normalize();
    let basis = vd_core::glam::DMat3::from_cols(right, up, -forward);
    Stand {
        offset_m: d * (surface_m + height_m),
        orient: vd_core::glam::DQuat::from_mat3(&basis).normalize(),
    }
}

/// How far the walker's path is checked, in metres: the leg's read at the foot speed and the speed
/// polls before it, a quarter over.
fn walk_path_m() -> f64 {
    WALK_MPS * (walk_s() + WALK_SETTLE_S) * 1.25
}

/// The seconds the walk's speed polls take before the read starts, bounded above.
const WALK_SETTLE_S: f64 = 30.0;

fn spawn_entry(account: u64, planet_seed: u64, st: &Stand) -> String {
    format!(
        "{account}=Planet({planet_seed}):{},{},{}@{},{},{},{}",
        st.offset_m.x,
        st.offset_m.y,
        st.offset_m.z,
        st.orient.x,
        st.orient.y,
        st.orient.z,
        st.orient.w
    )
}

/// The shipyard stand-in's mint for the hull with serial `seq`, restated so the gate knows the
/// hull's name.
fn minted_hull(seq: u64) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, seq, 0))
}

/// Write a hull into THE PLANET'S file and its own: a berth inside the planet's realm, stated
/// in the planet's frame, where the planet's shard reads it when it boots. Serial `seq` names
/// it (a diagnosis flight plants one hull per boarding: a boarded hull keeps its pilot's body,
/// and a third pilot found the berth blocked — MEASURED 2026-09-11, the crossing never
/// committed; players collide).
fn plant_hull(
    f: &Fixture,
    planet: RealmId,
    berth_m: DVec3,
    facing: vd_core::glam::DQuat,
    seq: u64,
) -> RealmId {
    let parent_store = realm_store_path(&vd_bins::realm_store_dir(&f.base), planet);
    let ship_store = realm_store_path(&vd_bins::realm_store_dir(&f.base), minted_hull(seq));
    let out = Command::new(env!("CARGO_BIN_EXE_vd-build-ship"))
        .args([
            "--parent-store",
            &parent_store,
            "--ship-store",
            &ship_store,
            "--owner",
            "1001",
            "--seq",
            &seq.to_string(),
            "--max-push-micro-mps2",
            &HULL_PUSH_MICRO_MPS2.to_string(),
            "--berth-x-m",
            &berth_m.x.to_string(),
            "--berth-y-m",
            &berth_m.y.to_string(),
            "--berth-z-m",
            &berth_m.z.to_string(),
            // ★ PARKED UPRIGHT (2026-09-27): the pilot's own attitude at this berth — its up the
            // ground's vertical, its nose the pilot's forward — so the hull yaws about the vertical.
            "--berth-facing-x",
            &facing.x.to_string(),
            "--berth-facing-y",
            &facing.y.to_string(),
            "--berth-facing-z",
            &facing.z.to_string(),
            "--berth-facing-w",
            &facing.w.to_string(),
        ])
        .output()
        .expect("the shipyard's stand-in runs");
    assert!(
        out.status.success(),
        "vd-build-ship: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let printed = String::from_utf8_lossy(&out.stdout);
    let hull = minted_hull(seq);
    assert!(
        printed.contains(&hull.to_string()),
        "the tool names the hull it built ({hull}); it printed {printed:?}",
    );
    hull
}

/// The verdict of one leg: the band never incomplete on any sample.
fn assert_band_complete(leg: &str, read: &LegRead) {
    assert!(read.samples > 0, "{leg}: no sample");
    assert!(read.min_drawn > 0, "{leg}: the ground left the screen");
    assert_eq!(
        read.gap_frames,
        0,
        "{leg}: THE BAND WENT INCOMPLETE on {} frames — {} urgent chunks missing at the worst \
         sample, on {} of {} samples (the queue peaked at {} pending, the lead ran up to {:.1} m). \
         Read the time course: a queue that grows steadily is a throughput wall (the workers' \
         build rate), a gap with a shallow queue is the band's rule (the lead, the territory, the \
         skyline).",
        read.gap_frames,
        read.max_urgent,
        read.urgent_samples,
        read.samples,
        read.max_pending,
        read.max_lead_m
    );
    assert_eq!(
        read.max_urgent, 0,
        "{leg}: a sample saw a gap no frame counted"
    );
}

/// ONE JOB AT A TIME, enforced: a failed run keeps its fixture and its shards keep running; a
/// later run beside them measures the machine, not the band (the seventh run of 2026-09-09
/// failed the 240 m/s leg beside such a shard). The gate refuses to start while any process of
/// an earlier fixture runs.
fn refuse_stray_fixtures() {
    let out = Command::new("ps")
        .args(["-Ao", "command"])
        .output()
        .expect("ps lists the processes");
    let listing = String::from_utf8_lossy(&out.stdout);
    let strays: Vec<&str> = listing
        .lines()
        .filter(|l| l.contains("vd-terrain-moving-eye-") && !l.contains(" ps "))
        .collect();
    assert!(
        strays.is_empty(),
        "an earlier run's fixture still runs; stop it first (one job at a time): {strays:#?}"
    );
}

#[test]
fn the_band_stays_complete_on_a_walk_and_on_two_hull_legs() {
    refuse_stray_fixtures();
    let _tier = vd_bins::cluster_tier();
    let body = vd_bins::home_body(DEV.universe_seed).expect("the home planet");
    let planet = RealmId::Planet(body.seed());
    // THE STAND: the day side, the star `SUN_ELEVATION_DEG` up over the shoulder — on the SOLVED
    // ground, the first walkable land along the circle where the star stands that high
    // (`walkable_stand`). The nose points along the ground.
    // ★ THE STAR IN THE PLANET'S OWN AXES (rulings B136 and B140: the planet turns).
    let sun =
        vd_bins::home_sun_in_body(DEV.universe_seed, 0.0).expect("the star over the home planet");
    let along = sun.cross(DVec3::Z).normalize();
    let zenith = (90.0_f64 - SUN_ELEVATION_DEG).to_radians();
    let d0 = (sun * zenith.cos() + along * zenith.sin()).normalize();
    // ★ ON THE SOLVED GROUND (2026-09-27, the solved-world walk): every leg flies once each
    // artifact in the window is held (`await_window_solved`), so every stand is read off the home
    // planet's OWN artifact, solved here by its shard's own solve. MEASURED before: read off the
    // recipe's own relief, the walker's eye stood 1 453 m under the solved sea for the whole walk,
    // and the 1.4 m/s hull leg flew 327 m under the solved ground.
    let solved = vd_bins::solved::solve_home(&body, "terrain_moving_eye");
    let (d, level, h) = vd_bins::solved::walkable_stand(
        &solved,
        sun,
        d0,
        walk_path_m(),
        EYE_HEIGHT_M,
        SUN_OFF_NOSE_DEG,
        "terrain_moving_eye",
    );
    // The walker faces LEVEL: it walks along its nose, and a nose tilted down walks into the
    // ground (MEASURED on the first run: 8° down, under the surface after 13 m, and with the eye
    // under the surface the horizon is zero, no wall is raised, and everything within the reach
    // is wanted — 1 930 chunks pending on a walk).
    let walker = stand(d, EYE_HEIGHT_M, h, level);
    // THE HULL'S ALTITUDE, FROM THE SOLVED GROUND: the hull flies level along the pilot's forward
    // for the longest leg's distance, and the drawn surface under that path (the ground, or the
    // water over it) rises where it rises; the berth stands
    // `HULL_CLEARANCE_M` over the highest of it along the path (MEASURED on the first hull leg at a
    // stated 300 m: the hull flew into rising ground 12 km on, the eye stood under the surface,
    // and the ladder collapsed to a dozen chunks). Nothing here states a height; the world does.
    // The whole flight: both legs at their speeds for their read and their two speed polls, and
    // the two pushes (a push from rest to `v` at the hull's rating covers `v² / 2a`), a fifth
    // over (refutation R4-4: the first form read the probe leg alone, 40 km of a 50 km flight).
    let push_mps2 = HULL_PUSH_MICRO_MPS2 as f64 / 1.0e6;
    let read_s = LEG_S + 2.0 * SPEED_INTERVAL.as_secs_f64();
    let leg_m = HULL_LEG_MPS
        .iter()
        .map(|v| v * read_s + v * v / (2.0 * push_mps2))
        .sum::<f64>()
        * 1.2;
    // ★ THE PATH IS THE PILOT'S FORWARD (2026-09-27): a hull's push follows the pilot's facing
    // (`stub::dot::stick_from_input`), not the hull's nose, and the pilot boards facing `level`.
    // MEASURED on the solved stand: over 31 km the 528 m/s leg rose 171 m over the ground, where a
    // path along the planet frame's `−Z` (1.36° over level there) would have climbed about 740 m.
    let mut highest = h;
    let mut s_m = 0.0;
    while s_m <= leg_m {
        let p = d * h + level * s_m;
        let q = p.normalize();
        let hq = solved.ground_m(q, 2);
        highest = highest.max(hq + solved.body.dropped_bound_m(2));
        // Between two samples the surface may stand higher than at either (the bound holds AT a
        // sampled direction): the clearance carries that (refutation R4-30).
        if ((s_m / PATH_SAMPLE_M).round() as u64).is_multiple_of(20) {
            eprintln!(
                "terrain_moving_eye: the ground {:.0} m along the path stands {:.0} m over the stand",
                s_m,
                hq - h
            );
        }
        s_m += PATH_SAMPLE_M;
    }
    let hull_m = highest - h + HULL_CLEARANCE_M;
    eprintln!(
        "terrain_moving_eye: the ground along the {leg_m:.0} m path rises to {:.0} m over the \
         stand's surface; the hull flies {hull_m:.0} m over it",
        highest - h
    );
    let pilot = stand(d, hull_m, h, level);
    let boardings: u64 = std::env::var(BOARDINGS_ENV)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    // One pilot's stand and one berth per boarding, spaced along the path so no boarded hull's
    // body stands in a later pilot's way.
    let mut pilots: Vec<Stand> = Vec::new();
    let mut berths: Vec<DVec3> = Vec::new();
    for b in 0..boardings {
        let db = (d * h + level * (BERTH_SPACING_M * b as f64)).normalize();
        let hb = solved.ground_m(db, 0);
        let pb = stand(db, hull_m + (h - hb).max(0.0), hb, level);
        berths.push(pb.offset_m + level * BERTH_STANDOFF_M);
        pilots.push(pb);
    }
    // THE BERTH: the hull's centre `BERTH_STANDOFF_M` ahead of the pilot's stand, level with it,
    // in the planet's frame, PARKED UPRIGHT in the pilot's own attitude (its berth's facing, since
    // 2026-09-27): its up is the ground's vertical and its nose the pilot's forward, so a push flies
    // it along the ground, rising slowly as the curve falls away, and a yaw turns it about the
    // vertical. MEASURED before the facing, at the earlier stand 1.36° south: planted in the
    // planet's axes it stood rolled about 127° about its nose, the turning leg yawed it about a
    // nearly horizontal axis, and the descent that followed pushed sideways and flew 6.7 km into
    // the ground.
    let berth = pilot.offset_m + level * BERTH_STANDOFF_M;
    let mut spawn_list = vec![spawn_entry(CLIENT_ACCOUNT_BASE, body.seed(), &walker)];
    for (b, pb) in pilots.iter().enumerate() {
        spawn_list.push(spawn_entry(
            CLIENT_ACCOUNT_BASE + 1 + b as u64,
            body.seed(),
            pb,
        ));
    }
    let spawn_poses = spawn_list.join(";");
    eprintln!(
        "terrain_moving_eye: {planet:?}, surface {h:.1} m, the walker at {:?}, the pilot at {:?}, \
         the hull berthed at {berth:?} (nose −Z, {:.2}° off level)",
        walker.offset_m,
        pilot.offset_m,
        (DVec3::NEG_Z.dot(d)).asin().to_degrees()
    );

    let f = fixture();
    let hulls: Vec<RealmId> = berths
        .iter()
        .enumerate()
        .map(|(b, bm)| plant_hull(&f, planet, *bm, pilots[b].orient, 1 + b as u64))
        .collect();
    let gw_admin = reserve_tcp_addr();
    let a = demand_addrs(gw_admin);
    let _reaper = ForkedReaper(f.launch_path.clone());
    let _cluster = boot_demand_cluster(&f, &a, &DEV, &spawn_poses);

    // ---- LEG 1: THE WALK.
    let walk = {
        let client_quic = reserve_udp_addr();
        let devctl = reserve_tcp_addr().port();
        let mut client = ChildGuard(spawn_capture_client(
            &f,
            a.gateway,
            "walk",
            0,
            client_quic.port(),
            devctl,
        ));
        await_listener(devctl, &mut client.0);
        let landed = await_active(devctl);
        assert_eq!(
            landed.location.as_deref(),
            Some(label_of(planet).as_str()),
            "the walker lands on the planet: {landed:?}"
        );
        await_settled(devctl, "walk");
        // ★ THE STANDS' ARTIFACT IS THE DRAWN ONE (2026-09-27): the head the client holds for the
        // ground under the walker is the artifact solved here, which the stands were seated on.
        let settled = poll(devctl);
        assert_eq!(
            settled.terrain_stamp.as_ref().and_then(|s| s.artifact_held),
            Some(solved.artifact.digest()),
            "the walker's ground is the artifact the stands were seated on"
        );
        // THE FOOT SPEED is COMMANDED BY FEEDBACK: the share seeds from the shared parameter and
        // the shard's own speed law scales it; the gate measures the speed the shard gives and
        // corrects the share until the walk is the foot speed (MEASURED on the first run: the
        // seed alone walked at 0.52 m/s). The walk covers about 84 m in its minute — a rung-0
        // chunk and a third: the eye's own chunk changes once.
        let (speed, share) = walk_at(devctl, WALK_MPS);
        FOOT_SHARE.store(share.to_bits(), std::sync::atomic::Ordering::Relaxed);
        let read = read_band(
            devctl,
            client.0.id(),
            "walk",
            walk_s(),
            &f.cwd,
            planet,
            None,
            gw_admin,
        );
        throttle(devctl, [0.0, 0.0, 0.0]);
        eprintln!("terrain_moving_eye/walk: the character walked at {speed:.2} m/s");
        assert!(
            speed >= WALK_MPS * SPEED_SHORTFALL,
            "the walk is slower than the foot speed: {speed:.2} m/s"
        );
        let _ = round_trip(devctl, &DevRequest::Close);
        read
    };

    // ---- LEGS 2 AND 3: THE HULL. (A diagnosis flight boards `boardings` times with fresh
    // pilots and flies the legs on the last; `VD_LEGS` names which legs it flies.)
    let (wanted_legs, wanted_turn, wanted_departure, wanted_descent) = legs_wanted();
    let mut landing: Option<LegRead> = None;
    // ★ G-CROSSING'S VERDICTS (ruling B31): each boarding's swap that shows, or that was not read.
    let mut crossing_seams: Vec<String> = Vec::new();
    let reads: Vec<(String, LegRead)> = {
        let mut boarded: Option<(ChildGuard, u16)> = None;
        for b in 0..boardings {
            let client_quic = reserve_udp_addr();
            let devctl = reserve_tcp_addr().port();
            let mut client = ChildGuard(spawn_capture_client(
                &f,
                a.gateway,
                "hull",
                1 + b,
                client_quic.port(),
                devctl,
            ));
            await_listener(devctl, &mut client.0);
            let landed = await_active(devctl);
            assert_eq!(
                landed.location.as_deref(),
                Some(label_of(planet).as_str()),
                "the pilot lands on the planet: {landed:?}"
            );
            let tag = format!("hull {}, before boarding", b + 1);
            // ★ THE LANDING (T2): the first pilot's login, while the ladder streams in.
            if b == 0 {
                landing = Some(read_landing(devctl, "landing", &f.cwd));
            }
            await_settled(devctl, &tag);
            // BOARD: walk into the hull's wake; its shard spawns by the ordinary demand and the
            // crossing commits when it runs. The aim is the berth in the planet's frame, which
            // the pilot stands in until the crossing.
            let berth_b = berths[b as usize];
            let hull_b = hulls[b as usize];
            // ★ G-CROSSING: the first boarding's frames around its scene swap, on a second connection.
            let crossing_label = format!("crossing-boarding-{}", b + 1);
            let crossing = (b == 0).then(|| record_crossing(devctl, crossing_label.clone()));
            // At the foot speed (the walk's own measured share): a player's boarding, never the
            // dev stick's pass-through (item 15).
            vd_bins::flight::cross_leg_at(
                devctl,
                "into the hull",
                move |_tick| berth_b,
                &label_of(hull_b),
                BOARDING_DEADLINE,
                f32::from_bits(FOOT_SHARE.load(std::sync::atomic::Ordering::Relaxed)),
            );
            let aboard = poll(devctl);
            assert_eq!(
                aboard.location.as_deref(),
                Some(label_of(hull_b).as_str()),
                "the pilot is aboard: {aboard:?}"
            );
            // From inside the hull the planet's ground is drawn: the ladder lands whole.
            let tag = format!("hull {}, aboard", b + 1);
            await_settled(devctl, &tag);
            // ★ G-CROSSING, READ (reported; the owner rules the gate's target with the T2 report).
            if let Some(handle) = crossing {
                match handle.join() {
                    Ok(Ok(DevResponse::Recorded { path, frames })) => {
                        let run = Path::new(&path);
                        let run = if run.is_absolute() {
                            run.to_path_buf()
                        } else {
                            f.cwd.join(run)
                        };
                        let frames = u32::try_from(frames).unwrap_or(0);
                        match read_crossing(&run, &crossing_label, frames, "boarding") {
                            Some(read) => {
                                let verdict = format!(
                                    "the swap frame's mean step {:.3} levels and share {:.5} past {CROSSING_STEP_LEVELS} \
                                     levels, against {:.3} and {:.5} beside it (ruling B31: half a level, one in ten \
                                     thousand)",
                                    read.swap_mean,
                                    read.swap_share,
                                    read.beside_mean,
                                    read.beside_share
                                );
                                eprintln!(
                                    "terrain_moving_eye/boarding: G-CROSSING — {verdict}: {}",
                                    if read.shows() {
                                        "THE SWAP SHOWS"
                                    } else {
                                        "the swap does not show"
                                    }
                                );
                                if read.shows() {
                                    crossing_seams.push(format!("boarding {}: {verdict}", b + 1));
                                }
                            }
                            None => crossing_seams
                                .push(format!("boarding {}: the record holds no swap pair", b + 1)),
                        }
                    }
                    other => crossing_seams
                        .push(format!("boarding {}: the record failed: {other:?}", b + 1)),
                }
            }
            // The planet's row must be in the window before a leg reads the hull's speed or
            // heading from it (the realm feed re-delivers after the origin swap).
            await_planet_row(devctl, planet);
            eprintln!(
                "terrain_moving_eye: boarding {} of {boardings} settled",
                b + 1
            );
            // ★ THE BOARDING INSTRUMENT, right at the settle (2026-09-14).
            let settled = poll(devctl);
            print_boarding_instrument(
                &format!("boarding {}", b + 1),
                &settled,
                gateway_swaps(gw_admin),
            );
            // ★ THE BOARDING KEEPS THE BAND (2026-09-14, the boarding measurement's own gate).
            // A pilot who walks aboard a berthed hull looks at the same ground from the same
            // height: nothing new is wanted, so nothing may be thrown away. Two counters say it —
            // the ladders the terrain forgot because a realm's row missed a frame's scene, and the
            // frames that released a realm's whole band at once. MEASURED BEFORE THE CURE: seven
            // forgets and one wholesale release of 7 289 chunks on the swap's own frame, five runs
            // of six.
            let stamp = settled
                .terrain_stamp
                .as_ref()
                .expect("the client stamps every frame once the ground is drawn");
            assert_eq!(
                (stamp.ladders_forgotten, stamp.band_releases),
                (0, 0),
                "the boarding threw the band away: last forget {:?}, last release {:?}",
                stamp.last_forget,
                stamp.last_release
            );
            // ★ THE EYE NEVER JUMPS FARTHER THAN THE PILOT WAS DELIVERED (2026-09-15, the camera's
            // refusal). Both numbers are read between two readings of ONE realm's frame, so an
            // origin swap is not a jump; the bound is the flight's own largest delivered step, not
            // a literal. MEASURED BEFORE THE CURE: the camera flattened a pose stated in the hull
            // into the planet's picture, the eye stood at the planet's CENTRE, and the jump read
            // the planet's whole radius against a walking step.
            assert!(
                stamp.eye_jump_m <= stamp.eye_step_m,
                "the eye jumped {:.3} m in one frame while the pilot was delivered at most \
                 {:.3} m: the camera placed an eye from a pose stated in another realm ({} \
                 refusals so far, {} foreign frames)",
                stamp.eye_jump_m,
                stamp.eye_step_m,
                stamp.eye_refusals,
                stamp.eye_foreign_frames
            );
            if let Some((prev, prev_devctl)) = boarded.take() {
                let _ = round_trip(prev_devctl, &DevRequest::Close);
                drop(prev);
            }
            boarded = Some((client, devctl));
        }
        let (client, devctl) = boarded.expect("at least one boarding");
        let mut reads: Vec<(String, LegRead)> = Vec::new();
        for i in &wanted_legs {
            let target = HULL_LEG_MPS[*i];
            let leg = format!("hull {target} m/s");
            // `push_to` returns at or past the target, or panics at its deadline: the speed
            // needs no second assertion (refutation R4-7).
            let speed = push_to(devctl, planet, target);
            let read = read_band(
                devctl,
                client.0.id(),
                &leg,
                LEG_S,
                &f.cwd,
                planet,
                None,
                gw_admin,
            );
            eprintln!(
                "terrain_moving_eye/{leg}: leg {} coasted at {speed:.1} m/s",
                i + 2
            );
            reads.push((leg, read));
        }
        // THE TURNING LEG, LAST (after the straight legs, so their readings keep their history —
        // MEASURED with the turn before the 528 m/s leg: the push then fired along the turned
        // nose, the hull climbed, the ground left the view). The heading before and after, from
        // the planet's box as the pilot's window states it (the hull's own box is its frame; the
        // planet turns in it when the hull yaws).
        if wanted_turn {
            let leg = "hull turning";
            let before = planet_facing(&poll(devctl), planet);
            let read = read_band(
                devctl,
                client.0.id(),
                leg,
                LEG_S,
                &f.cwd,
                planet,
                Some(TURN_S),
                gw_admin,
            );
            let after = planet_facing(&poll(devctl), planet);
            let turned = before.angle_between(after).to_degrees();
            eprintln!(
                "terrain_moving_eye/{leg}: the turn and its counter-turn over {TURN_S} s left \
                 the heading {turned:.1}° from the start (the planet's box facing before \
                 {before:?}, after {after:?})"
            );
            reads.push((leg.to_owned(), read));
        }
        // ★ THE DESCENT LEG (slice 8s S7, G-SKY-LANDING): up to one scale height over the shell's
        // top and stopped there, down to the rated cruise, the fall through the whole air with the
        // pop detector recording, the sky judged on every pair, the fall arrested.
        if wanted_descent {
            let leg = "hull descent";
            let a_mps2 = HULL_PUSH_MICRO_MPS2 as f64 / 1.0e6;
            let g_mps2 = {
                let system = RealmId::System(vd_bins::HOME_SYSTEM);
                let held = std::collections::BTreeSet::from([system]);
                let lineage = std::collections::BTreeSet::from([vd_core::worldgen::GALAXY]);
                let charter =
                    vd_bins::body_charter(vd_bins::DEV.universe_seed, &held, &lineage, planet)
                        .expect("the home planet states a charter");
                f64::from(charter.gravity_mm_s2) / 1000.0
            };
            let altitude =
                |st: &DevState| -> f64 { st.terrain_stamp.as_ref().map_or(0.0, |s| s.altitude_m) };
            let state = poll(devctl);
            let sky = state
                .terrain_stamp
                .as_ref()
                .and_then(|s| s.sky.clone())
                .expect("the home planet's sky row is on the stamp");
            let shell_m = sky.top_m - sky.bottom_m;
            let scale_height_m = shell_m / vd_client::sky::SHELL_TOP_SCALE_HEIGHTS;
            let start_alt_m = shell_m + DESCENT_MARGIN_SCALE_HEIGHTS * scale_height_m;
            let now_alt_m = altitude(&state);
            let climb_m = (start_alt_m - now_alt_m).max(0.0);
            // Up at (a − g) for t1, down at (a + g) for t2 = t1·(a − g)/(a + g): at rest at the top.
            let up_net = a_mps2 - g_mps2;
            let down_net = a_mps2 + g_mps2;
            let t1 = (2.0 * climb_m / (up_net * (1.0 + up_net / down_net))).sqrt();
            let t2 = t1 * up_net / down_net;
            eprintln!(
                "terrain_moving_eye/{leg}: the shell is {shell_m:.0} m (H {scale_height_m:.0} m); \
                 the climb from {now_alt_m:.0} m to {start_alt_m:.0} m: up {t1:.1} s at \
                 {up_net:.1} m/s², down {t2:.1} s at {down_net:.1} m/s²"
            );
            throttle(devctl, [0.0, 0.0, 1.0]);
            std::thread::sleep(Duration::from_secs_f64(t1));
            throttle(devctl, [0.0, 0.0, -1.0]);
            std::thread::sleep(Duration::from_secs_f64(t2));
            throttle(devctl, [0.0, 0.0, 0.0]);
            let top_alt_m = altitude(&poll(devctl));
            // The fall: a push down UNTIL THE MEASURED radial speed reaches the rated cruise (the
            // climb's own residual is whatever it is — MEASURED on the first descent: the hull was
            // still rising at the top, a fixed push never reversed it, and the eye climbed
            // through the whole read), then the body's gravity alone, to the altitude where a
            // full push up needs half of what is left to arrest.
            let v0 = HULL_LEG_MPS[2];
            let radial_speed = || {
                let before = altitude(&poll(devctl));
                std::thread::sleep(SPEED_INTERVAL);
                let after = altitude(&poll(devctl));
                (after - before) / SPEED_INTERVAL.as_secs_f64()
            };
            throttle(devctl, [0.0, 0.0, -1.0]);
            let push_started = Instant::now();
            let mut v_r = radial_speed();
            while v_r > -v0 && push_started.elapsed() < PUSH_DEADLINE {
                v_r = radial_speed();
            }
            throttle(devctl, [0.0, 0.0, 0.0]);
            let fall_alt_m = altitude(&poll(devctl));
            let v_down = (-v_r).max(0.0);
            let end_alt_m = (v_down * v_down + 2.0 * g_mps2 * fall_alt_m) / (a_mps2 + g_mps2);
            let drop_m = (fall_alt_m - end_alt_m).max(0.0);
            let t_fall = (-v_down + (v_down * v_down + 2.0 * g_mps2 * drop_m).sqrt()) / g_mps2;
            eprintln!(
                "terrain_moving_eye/{leg}: stopped at {top_alt_m:.0} m; pushed down to \
                 {v_down:.0} m/s in {:.1} s (at {fall_alt_m:.0} m); the fall from there to \
                 {end_alt_m:.0} m takes {t_fall:.0} s under gravity ({g_mps2:.2} m/s²)",
                push_started.elapsed().as_secs_f64()
            );
            let mut read = read_band(
                devctl,
                client.0.id(),
                leg,
                t_fall,
                &f.cwd,
                planet,
                None,
                gw_admin,
            );
            // ★ THE AIR'S OWN DRAG (MEASURED on the second descent: 76 s of free fall predicted
            // 23 km, the hull stood at 38 km — the realm's air slows a hull): the read goes on in
            // halves of the free-fall time until the arrest altitude is reached, and the sky
            // judge's readings are merged, so the densest air is flown through too.
            let mut extra = 0u8;
            while altitude(&poll(devctl)) > end_alt_m && extra < DESCENT_EXTRA_READS {
                extra += 1;
                let more = read_band(
                    devctl,
                    client.0.id(),
                    leg,
                    t_fall * 0.5,
                    &f.cwd,
                    planet,
                    None,
                    gw_admin,
                );
                read.sky_pairs += more.sky_pairs;
                read.sky_widest = read.sky_widest.max(more.sky_widest);
                read.sky_over += more.sky_over;
                read.sky_allowed_max = read.sky_allowed_max.max(more.sky_allowed_max);
                read.sky_lag.extend(more.sky_lag);
                read.min_drawn = read.min_drawn.min(more.min_drawn);
                read.samples += more.samples;
                eprintln!(
                    "terrain_moving_eye/{leg}: the read went on ({extra}): the hull at {:.0} m \
                     against the arrest altitude {end_alt_m:.0} m",
                    altitude(&poll(devctl))
                );
            }
            // The arrest: a full push up until the altitude rises.
            throttle(devctl, [0.0, 0.0, 1.0]);
            let arrest_started = Instant::now();
            let mut last_alt = altitude(&poll(devctl));
            let lowest = loop {
                std::thread::sleep(Duration::from_millis(SETTLE_POLL_MS));
                let alt = altitude(&poll(devctl));
                if alt > last_alt || arrest_started.elapsed() > DESCENT_ARREST_DEADLINE {
                    break alt.min(last_alt);
                }
                last_alt = alt;
            };
            throttle(devctl, [0.0, 0.0, 0.0]);
            eprintln!(
                "terrain_moving_eye/{leg}: the fall arrested; the lowest altitude {lowest:.0} m \
                 (the arrest took {:.1} s); the fewest chunks drawn on any of its {} samples: {}",
                arrest_started.elapsed().as_secs_f64(),
                read.samples,
                read.min_drawn
            );
            // ★ G-SKY-LANDING: no pair's sky stepped past the law's allowance.
            assert!(
                read.sky_over == 0,
                "{leg}: THE SKY POPPED on {} of {} pairs — the widest step {:.3} levels against \
                 an allowance of at most {:.2} (ruling SL8: a seam is a defect)",
                read.sky_over,
                read.sky_pairs,
                read.sky_widest,
                read.sky_allowed_max
            );
            reads.push((leg.to_owned(), read));
        }
        // ★ THE DEPARTURE LEG, LAST (owner 2026-09-15): the hull climbs STRAIGHT UP off the home
        // planet, through the band where the two-radii cutoff used to take the ground away, and
        // out toward `DEPARTURE_RADII` body radii.
        //
        // THE STICK IS THE PILOT'S OWN UP — the `Space` key, `[forward, strafe, vertical]` with the
        // vertical alone. A hull's push is `facing · (0, vertical, −forward)` (`stub::dot::
        // stick_from_input`): the pilot's FACING carries it, not the hull's nose, and the STRAFE
        // slot is not a push at all — it is the yaw turn. She boarded standing on the planet's
        // surface, so her own up IS the berth's radial, and nothing turns her during the climb, so
        // the push stays radial the whole way. No torque, no second berth, no new machinery: one
        // key a player holds. MEASURED BEFORE THIS FORM: a stick that wrote the radial into all
        // three slots put the radial's biggest component into the strafe slot, where it became a
        // YAW; the hull never climbed and the altitude fell from 1 139 m to 940 m in six seconds,
        // which is free fall.
        if wanted_departure {
            let leg = "hull departure";
            let berth_radius_m = berths[boardings as usize - 1].length();
            let secs = departure_s(body.ladder().radius_m(), berth_radius_m);
            let up = [0.0_f32, 0.0, 1.0];
            let altitude_now = |st: &DevState| -> f64 {
                st.terrain_stamp
                    .as_ref()
                    .map_or(0.0, |s| s.altitude_m + s.surface_m)
            };
            let before_m = altitude_now(&poll(devctl));
            eprintln!(
                "terrain_moving_eye/{leg}: the hull climbs from {:.0} m ({:.3} radii) toward \
                 {DEPARTURE_RADII} radii at {:.1} m/s², holding the stick {up:?} for {secs:.0} s \
                 (it passes the old two-radii cutoff at about {:.0} s)",
                before_m,
                before_m / body.ladder().radius_m(),
                HULL_PUSH_MICRO_MPS2 as f64 / 1.0e6,
                secs * (2.0 / DEPARTURE_RADII).sqrt(),
            );
            throttle(devctl, up);
            let read = read_band(
                devctl,
                client.0.id(),
                leg,
                secs,
                &f.cwd,
                planet,
                None,
                gw_admin,
            );
            throttle(devctl, [0.0, 0.0, 0.0]);
            // WHERE THE CLIMB ENDED: the STAMP's own radius over the planet's centre. The pilot's
            // own row is stated in the HULL's frame once she is aboard, so its length is her seat,
            // never her height.
            let after_m = altitude_now(&poll(devctl));
            eprintln!(
                "terrain_moving_eye/{leg}: the climb ended {after_m:.0} m from the centre ({:.2} \
                 body radii, from {:.2}); the fewest chunks drawn on any of its {} samples: {}",
                after_m / body.ladder().radius_m(),
                before_m / body.ladder().radius_m(),
                read.samples,
                read.min_drawn,
            );
            // ★ THE LEG MUST ACTUALLY LEAVE: a climb that never passes the deleted cutoff proves
            // nothing about it. Two body radii is the number that was there.
            assert!(
                after_m > 2.0 * body.ladder().radius_m(),
                "{leg}: the hull ended {after_m:.0} m from the centre, short of the two body radii \
                 the deleted cutoff stood at ({:.0} m) — the climb did not fly",
                2.0 * body.ladder().radius_m()
            );
            reads.push((leg.to_owned(), read));
        }
        let _ = round_trip(devctl, &DevRequest::Close);
        reads
    };
    // The verdicts, after every leg has flown (so every leg's numbers are always in the log).
    for (leg, read) in &reads {
        report_leg(leg, read);
    }
    assert_band_complete("walk", &walk);
    // ★ G-ALPHA AND G-RESET (the temporal path's T2): on every leg drawn under the reconstruction, every
    // display pixel is opaque, and the history never restarts past the client's own first frame.
    let legs: Vec<(&str, &LegRead)> = std::iter::once(("walk", &walk))
        .chain(landing.iter().map(|read| ("landing", read)))
        .chain(reads.iter().map(|(leg, read)| (leg.as_str(), read)))
        .collect();
    let transparent: Vec<String> = legs
        .iter()
        .filter(|(_, read)| read.alpha_bad > 0)
        .map(|(leg, read)| format!("{leg}: {} pixels", read.alpha_bad))
        .collect();
    assert!(
        transparent.is_empty(),
        "G-ALPHA: display pixels that are not opaque — {}",
        transparent.join("; ")
    );
    let restarted: Vec<String> = legs
        .iter()
        .flat_map(|(leg, read)| {
            read.reset_bad
                .iter()
                .map(move |bad| format!("{leg}, {bad}"))
        })
        .collect();
    assert!(
        restarted.is_empty(),
        "G-RESET: the history restarted on the player's path — {}",
        restarted.join("; ")
    );
    // ★ G-MOTION-TRUTH (the temporal path's T1): on every leg that recorded the motion (a flight under
    // the motion prepass), the still ground's residual meets the proposed target over the leg AND in
    // every pair alone. A flight without the motion reads nothing here.
    let untrue: Vec<String> = std::iter::once(("walk", &walk))
        .chain(landing.iter().map(|read| ("landing", read)))
        .chain(reads.iter().map(|(leg, read)| (leg.as_str(), read)))
        .filter(|(_, read)| read.motion_pairs > 0)
        .flat_map(|(leg, read)| {
            let pooled = (!read.motion.meets_target()).then(|| {
                format!(
                    "{leg}: {:.3} px under which {TRUTH_SHARE} of {} still ground pixels stand, \
                     and {:.3} px for {} still pixels of chunks new in their frame",
                    read.motion.still.at(TRUTH_SHARE),
                    read.motion.still.judged,
                    read.motion.new_rows.at(TRUTH_SHARE),
                    read.motion.new_rows.judged
                )
            });
            pooled.into_iter().chain(
                read.motion_untrue_pairs
                    .iter()
                    .map(move |pair| format!("{leg}, the pair {pair}")),
            )
        })
        .collect();
    assert!(
        untrue.is_empty(),
        "THE MOTION IS NOT TRUE (G-MOTION-TRUTH, the target {TRUTH_RESIDUAL_PX} px): {}",
        untrue.join("; ")
    );
    // ★ THE SEAM LAW BY EYE (ruling B27, the owner: "Yes, as it stands"), LAST, so every gate above reads
    // first: on EVERY FLIGHT LEG — the walk and the hull's legs (the owner, 2026-09-30: "not an option
    // during flight - whole experience should be extremely believable and seamless") — no step holds a
    // pop the eye sees on the display picture, and every leg read its steps; the landing is REPORTED
    // (the same answer: "It's ok to have any sequence after login (we can have the loading screen before
    // all meshes are loaded)").
    let unread: Vec<&str> = legs
        .iter()
        .filter(|(leg, read)| (*leg != "landing") & (read.eye_steps == 0))
        .map(|(leg, _)| *leg)
        .collect();
    assert!(
        unread.is_empty(),
        "THE EYE read no step on the legs {unread:?} (the pairs' frames: {POP_PAIR_FRAMES} a pair)"
    );
    let seen: Vec<String> = legs
        .iter()
        .filter(|(leg, _)| *leg != "landing")
        .flat_map(|(leg, read)| read.eye_pops.iter().map(move |pop| format!("{leg}, {pop}")))
        .collect();
    assert!(
        seen.is_empty(),
        "THE SEAM LAW BY EYE (ruling B27): {} pops the eye sees on the flight legs — {}",
        seen.len(),
        seen.join("; ")
    );
    assert!(
        crossing_seams.is_empty(),
        "G-CROSSING (ruling B31): {}",
        crossing_seams.join("; ")
    );
    assert!(
        landing.as_ref().is_some_and(|l| l.pop_pairs > 0),
        "THE LANDING judged no pair: {:?}",
        landing.as_ref().map(|l| (l.pop_pairs, l.pop_skipped))
    );
    eprintln!(
        "terrain_moving_eye: THE BAND HELD on every frame of the walk — {walk:?}; the hull \
         legs read {reads:?}"
    );
}

/// THE FRAME'S WORK across a leg, piece by piece: the mean milliseconds a frame, how many times
/// the piece ran against the frames drawn, and ITS WORST SINGLE FRAME OF THIS LEG (the stamp's
/// peak rolls over one second and the flight samples every 40 ms, so the largest of the leg's
/// samples is the leg's own worst frame).
fn frame_work(read: &LegRead) -> String {
    let frames = read.frames.max(1) as f64;
    let mut out: Vec<String> = Vec::new();
    for (name, total, _, runs) in &read.work_last {
        let before = read
            .work_first
            .iter()
            .find(|(n, _, _, _)| n == name)
            .map(|(_, t, _, r)| (*t, *r))
            .unwrap_or((0, 0));
        let ns = total.saturating_sub(before.0) as f64;
        let ran = runs.saturating_sub(before.1);
        out.push(format!(
            "{name} {:.3} ms a frame (ran {ran} times over {} frames, the worst frame {:.3} ms)",
            ns / frames / 1.0e6,
            read.frames,
            read.work_peak.get(name).copied().unwrap_or(0) as f64 / 1.0e6
        ));
    }
    out.join("; ")
}

/// A HULL LEG'S REPORT: measured and named, never asserted (the file's doc). The ground must stay
/// on screen (coarser rungs cover what the finer ones miss); the rest is the number the owner
/// reads.
fn report_leg(leg: &str, read: &LegRead) {
    assert!(read.samples > 0, "{leg}: no sample");
    assert!(read.min_drawn > 0, "{leg}: the ground left the screen");
    if read.max_urgent == 0 {
        eprintln!("terrain_moving_eye/{leg}: THE BAND HELD on every frame");
    } else {
        eprintln!(
            "terrain_moving_eye/{leg}: THE BAND WENT INCOMPLETE (reported, not asserted) on {} \
             frames: {} urgent chunks missing at the worst sample, on {} of {} samples; the queue \
             peaked at {} pending; the lead ran up to {:.1} m. A throughput wall: the eye sweeps \
             more chunks per second than the workers build. The lever is the owner's (slice 8 \
             discussion §16).",
            read.gap_frames,
            read.max_urgent,
            read.urgent_samples,
            read.samples,
            read.max_pending,
            read.max_lead_m
        );
    }
}

/// Walk at `target_mps` by feedback: a share of the stick, the speed measured, the share
/// corrected, until the walk is within a tenth of the target (or the correction loop is spent,
/// and the gate then judges the measured speed).
fn walk_at(devctl: u16, target_mps: f64) -> (f64, f32) {
    let mut share = target_mps / DEV.move_speed;
    let mut speed = 0.0;
    let mut round = 0;
    while round < 5 {
        throttle(devctl, [share as f32, 0.0, 0.0]);
        // The stick reaches the shard and the delivered pose the picture: a settling pause
        // before the two polls, so the measurement is the steady walk.
        std::thread::sleep(SPEED_INTERVAL);
        speed = measure_speed_of_walker(devctl);
        eprintln!("terrain_moving_eye/walk: share {share:.5} of the stick walks at {speed:.2} m/s");
        if (speed - target_mps).abs() <= target_mps * 0.1 {
            break;
        }
        if speed > 0.0 {
            share *= target_mps / speed;
        } else {
            share *= 2.0;
        }
        round += 1;
    }
    (speed, share as f32)
}

/// The walker's speed, MEASURED from its own row two polls apart.
fn measure_speed_of_walker(devctl: u16) -> f64 {
    let a = poll(devctl);
    let t0 = Instant::now();
    let p0 = vd_bins::pixel::own_pose(&a)
        .expect("the walker's own row")
        .0;
    std::thread::sleep(SPEED_INTERVAL);
    let b = poll(devctl);
    let dt = t0.elapsed().as_secs_f64();
    let p1 = vd_bins::pixel::own_pose(&b)
        .expect("the walker's own row")
        .0;
    (p1 - p0).length() / dt
}

// ------------------------------------------------------------------------------------------------
// ★ G-AIR-UNDER (ruling B25, 2026-09-30): THE AIR REACHES EVERY GROUND.
// ------------------------------------------------------------------------------------------------

/// The deep floor the air gate stands over lies at least this far under the sea, metres.
const AIR_FLOOR_UNDER_M: f64 = 4_000.0;
/// The two eyes stand this high: over the floor (under the air's ground sphere, the sea) and over
/// the sea (the control), metres.
const AIR_EYE_OVER_M: f64 = 2_000.0;
/// The least star elevation at the floor, degrees: the air shows its haze only where it is lit.
const AIR_MIN_SUN_DEG: f64 = 10.0;
/// The stand looks back at the coast this far under the level, degrees: the eye's level row then
/// stands in the frame's upper half, over the rising ground, with ground on both sides of it.
const AIR_PITCH_DEG: f64 = 2.0;
/// The judge's bands (`vd_client_harness::air_line`): eight rows average the dunes' shading and stay
/// thin against the air's own slope; ten bands each side read 160 rows round the level.
const AIR_BAND_ROWS: usize = 8;
const AIR_BANDS_EACH_SIDE: usize = 10;

/// ★ THE ROW UNDER THE EYE'S LEVEL at the picture's centre column: the first row whose ray points
/// under the local level (perpendicular to the radial from the body's centre).
fn level_row(state: &DevState, planet: RealmId, w: usize, h: usize) -> usize {
    let camera = vd_bins::pixel::pilot_camera(state, w, h);
    let radial = (camera.eye - planet_centre(state, planet)).normalize();
    let (_, cam_up, back) = camera.basis();
    let tan_half = (camera.fov_y * 0.5).tan();
    (0..h)
        .find(|&y| {
            let ndc_y = 1.0 - (y as f64 + 0.5) / h as f64 * 2.0;
            (-back + cam_up * (ndc_y * tan_half)).dot(radial) < 0.0
        })
        .expect("the level row stands in the frame")
}

/// One air stand's picture: the capture client on its path, the settle on the solved ground, one
/// picture, and the judge at the eye's level. Returns the stamp's sky row and the reading.
fn air_picture(
    f: &Fixture,
    gateway: SocketAddr,
    planet: RealmId,
    name: &str,
    agent: u64,
    temporal: bool,
) -> (
    vd_devproto::state::DevSkyStamp,
    vd_client_harness::air_line::LevelStep,
) {
    let client_quic = reserve_udp_addr();
    let devctl = reserve_tcp_addr().port();
    let mut client = ChildGuard(spawn_capture_client_on(
        f,
        gateway,
        name,
        agent,
        client_quic.port(),
        devctl,
        Some(temporal),
    ));
    await_listener(devctl, &mut client.0);
    let landed = await_active(devctl);
    assert_eq!(
        landed.location.as_deref(),
        Some(label_of(planet).as_str()),
        "{name}: the eye stands on the planet: {landed:?}"
    );
    vd_bins::pixel::await_window_solved(devctl, &format!("terrain_moving_eye/{name}"));
    await_settled(devctl, name);
    let shot = round_trip(
        devctl,
        &DevRequest::Screenshot {
            at_tick: None,
            label: Some(name.to_owned()),
        },
    );
    let rel = match shot {
        DevResponse::Captured { path, .. } => path,
        other => panic!("{name}: the screenshot was not captured: {other:?}"),
    };
    // Under the temporal path the probe stands on the RENDER grid beside the render picture; the
    // multisampled picture and its probe share one grid.
    let picture_rel = if temporal {
        render_rel_for(&rel)
    } else {
        rel.clone()
    };
    let picture = image::open(f.cwd.join(&picture_rel))
        .unwrap_or_else(|e| panic!("{name}: open {picture_rel}: {e}"))
        .to_rgba8();
    let probe = image::open(f.cwd.join(probe_rel_for(&rel)))
        .unwrap_or_else(|e| panic!("{name}: open the probe: {e}"))
        .to_rgba8();
    let (w, h) = (picture.width() as usize, picture.height() as usize);
    assert_eq!(
        (probe.width() as usize, probe.height() as usize),
        (w, h),
        "{name}: the probe is the picture's grid"
    );
    let run_dir = f
        .cwd
        .join(&rel)
        .parent()
        .and_then(Path::parent)
        .expect("shots/<name>.png sits in a run dir")
        .to_path_buf();
    let state: DevState = serde_json::from_str(
        &std::fs::read_to_string(run_dir.join(state_rel_for(&rel)))
            .unwrap_or_else(|e| panic!("{name}: read the state file: {e}")),
    )
    .expect("the state file decodes");
    let sky = state
        .terrain_stamp
        .as_ref()
        .and_then(|s| s.sky.clone())
        .unwrap_or_else(|| panic!("{name}: the stamp states the air"));
    let row = level_row(&state, planet, w, h);
    let step = vd_client_harness::air_line::level_step(
        picture.as_raw(),
        probe.as_raw(),
        w,
        h,
        row,
        AIR_BAND_ROWS,
        AIR_BANDS_EACH_SIDE,
    )
    .unwrap_or_else(|| panic!("{name}: no ground on both sides of the level row {row}"));
    eprintln!(
        "terrain_moving_eye/{name}: the eye {:+.0} m over the air's ground sphere; the level row \
         {row}; the step at the level {:.1} levels, the largest elsewhere {:.1} ({} pairs)",
        sky.eye_r_m - sky.bottom_m,
        step.at_level,
        step.largest_elsewhere,
        step.pairs_elsewhere
    );
    (sky, step)
}

/// ★ G-AIR-UNDER (ruling B25, 2026-09-30): the owner flew low over the dry sea floor and the haze
/// vanished under the eye's level. The gate stands an eye [`AIR_EYE_OVER_M`] over the solved floor
/// at least [`AIR_FLOOR_UNDER_M`] under the sea nearest the flight's walkable coast stand
/// (`vd_bins::air_stand`), UNDER the air's ground sphere, looking back at the rising coast. On each
/// path (today's multisampled one and the temporal one) it asserts:
/// 1. THE AIR RESTS ON THE SEA: the stamp's air ground sphere is the solve's sea, to a metre (law 1);
/// 2. the stand tests what it claims: the eye stands under the sphere;
/// 3. NO LINE AT THE EYE'S LEVEL: the ground's colour steps no more across the level row than
///    between any other two neighbouring bands (`vd_client_harness::air_line`).
///
/// MEASURED before the cure (the eye 2 135 m under the old sphere, eight-row bands): 28.8 levels at
/// the level against 6.9 elsewhere; after it, on the gate's own stand (the eye 2 019 m under the
/// sphere): 0.8 against 4.0 (multisampled) and 4.2 (temporal). A control eye OVER the sphere was
/// tried and taken out: 2 km over the sea its level row saw only sky (the coast stands about 100 m
/// over the sea there), so it could judge nothing; the judge's reading of plain ground is its own
/// tests' and the passing pictures'.
#[test]
fn the_air_reaches_every_ground_under_the_sea() {
    refuse_stray_fixtures();
    let _tier = vd_bins::cluster_tier();
    let body = vd_bins::home_body(DEV.universe_seed).expect("the home planet");
    let planet = RealmId::Planet(body.seed());
    // ★ THE STAR IN THE PLANET'S OWN AXES (rulings B136 and B140: the planet turns).
    let sun =
        vd_bins::home_sun_in_body(DEV.universe_seed, 0.0).expect("the star over the home planet");
    let along = sun.cross(DVec3::Z).normalize();
    let zenith = (90.0_f64 - SUN_ELEVATION_DEG).to_radians();
    let d0 = (sun * zenith.cos() + along * zenith.sin()).normalize();
    let solved = vd_bins::solved::solve_home(&body, "terrain_moving_eye");
    let sea = solved.body.sea_radius_m();
    assert!(sea > 0.0, "the home planet's solve states a sea");
    let search = vd_bins::air_stand::FloorSearch {
        sphere_m: sea,
        depth_m: AIR_FLOOR_UNDER_M,
        min_sun_deg: AIR_MIN_SUN_DEG,
        bearings: 72,
        step_m: 2_000.0,
        reach_m: 3_000_000.0,
    };
    // FROM THE COAST: the search starts at the flight's own walkable stand on land, so the floor's
    // eyes look back at the rising coast and the ground stands on both sides of their level row.
    // MEASURED on the first run: started over the open ocean where the star stands 15° up, the stand
    // looked back across a wide flat basin, and the rows round its level were all sky.
    let (coast, _, _) = vd_bins::solved::walkable_stand(
        &solved,
        sun,
        d0,
        walk_path_m(),
        EYE_HEIGHT_M,
        SUN_OFF_NOSE_DEG,
        "terrain_moving_eye",
    );
    let floor = vd_bins::air_stand::nearest_floor(&|d| solved.ground_m(d, 0), coast, sun, &search)
        .expect("a lit floor deep under the sea lies within the reach");
    let nose = vd_bins::air_stand::facing(floor.dir, floor.back, AIR_PITCH_DEG) * DVec3::NEG_Z;
    let under = stand(floor.dir, AIR_EYE_OVER_M, floor.ground_m, nose);
    eprintln!(
        "terrain_moving_eye/air: the floor {:.0} m under the sea, {:.1} km from the stand, the star \
         {:.1}° up",
        sea - floor.ground_m,
        floor.along_m / 1000.0,
        sun.dot(floor.dir).asin().to_degrees()
    );
    let spawn_poses = spawn_entry(CLIENT_ACCOUNT_BASE, body.seed(), &under);
    let f = fixture();
    let gw_admin = reserve_tcp_addr();
    let a = demand_addrs(gw_admin);
    let _reaper = ForkedReaper(f.launch_path.clone());
    let _cluster = boot_demand_cluster(&f, &a, &DEV, &spawn_poses);
    for (name, temporal) in [("air-under-msaa", false), ("air-under-temporal", true)] {
        let (sky, step) = air_picture(&f, a.gateway, planet, name, 0, temporal);
        assert!(
            (sky.bottom_m - sea).abs() <= 1.0,
            "{name}: the air's ground sphere {:.1} m is the solve's sea {sea:.1} m (law 1)",
            sky.bottom_m
        );
        assert!(
            sky.eye_r_m < sky.bottom_m,
            "{name}: the eye stands under the air's ground sphere ({:.0} m against {:.0} m)",
            sky.eye_r_m,
            sky.bottom_m
        );
        assert!(
            step.passes(),
            "{name}: a LINE at the eye's level: the ground steps {:.1} levels across the level row \
             against {:.1} at most elsewhere",
            step.at_level,
            step.largest_elsewhere
        );
    }
}
