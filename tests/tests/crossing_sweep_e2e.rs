//! ★ G-SWEEP — THE SWEEP OF RANDOM FAULTS OVER THE REAL CROSSING PATH (S0, the tool of the closing gate; ruling PH57; the
//! physics track's step 1 plan §3.87 section 5, and §3.88 for its build).
//!
//! Each seed builds one of the matrix's two rigs ([`vd_tests::rigs`]) on the fabric of the transport's contract
//! ([`FaultFabric::with_lane_order`]). Its things move by their own sticks and by the law: in each rig a player that a
//! client's stick moves and a crate on a line through the seams; in the hull rig also a hull that its pilot flies by the
//! stick, and a second player. The seed draws a tape of faults, and the sweep checks HR2's laws:
//! - L1, ONE HOLDER (at each tick): at most one live shard simulates each thing. The one exception is G-FORMER-HOLDER's
//!   bound of two ticks.
//! - L2, NOTHING LOST (at each tick): a live shard holds a copy of each thing, or a hand-over names it, apart from the
//!   accounted losses.
//! - L3, EACH HAND-OVER ENDS: no hand-over is open at T + B_end.
//! - L4, NOTHING LEFT: at T + B_end + W + 16 the census of the hand-overs is nought, and nothing of an ended player is left.
//! - L5, THE STICK ANSWERS: at T + B_end each live stick moves its thing within six ticks.
//! - ★ L6, EACH THING STANDS IN THE REALM THAT HOLDS IT (H44), read with L4.
//! - ★ L7, EACH RECORD NAMES WHO HOLDS THE THING (H46), read with L4.
//!
//! T is the first tick at which the tape has ended and every thing is still after the motion. B_end is the sum of the
//! armed deadlines ([`b_end`]), computed from the shipped derivations and never tuned to pass.
//!
//! THE SEEDS: `VD_SWEEP_BASE` (the first seed) and `VD_SWEEP_N` (the count of seeds in each part), with fixed defaults.
//! `VD_SWEEP_SEED` runs one seed of each rig alone. `VD_SWEEP_CLASSES` names the classes of faults that are switched on
//! (`abcdef` by default: F-a to F-f; ★ F-f, a fault at a hand-over's step, ADDED by H16). A red seed replays bit for bit
//! from its seed. `VD_SWEEP_MINIMIZE=1` cuts the tape of each red seed to its smallest red form.
//! ★ H33 (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2; stated before its first run): F-g, A COMPUTER HANGS. The
//! parts "with hangs" run on seeds of their own, so the tapes of the older seeds stay as they were.
//! ★ H43 (F8-16c, ruling PH83; the step 1 plan's §3.125; stated before its first run): the parts "reaper" run with D-3's shipped
//! lease reaper ([`Net::WithTheReaper`]), on seeds of their own, each second one with hangs too.
//!
//! **Example.** Seed 7 of the hull rig cuts the link between System 7's shard and the orchestrator for 300 ticks while
//! the walker crosses into the galaxy. The sweep reads each shard's books at each tick: if two live shards simulate the
//! walker for three ticks in a row, L1 is red, and the seed's report names the tick, the shards and the tape.

use std::collections::{BTreeMap, BTreeSet};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::Ordering;

use vd_connection_plane::gateway::GatewaySessions;
use vd_core::built::Berth;
use vd_core::entity_kind::EntityKind;
use vd_core::fence::Fence;
use vd_core::geometry::{Boundary, RealmRegion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{AccountId, EntityId, NodeId, SessionId, TransferId};
use vd_core::pose::{FrameRef, LatticePos, RealmId, Tier, frame_for_realm};
use vd_harness::client::{ClientPhase, InputCmd, ScriptedClient};
use vd_harness::fabric::FaultFabric;
use vd_harness::topology::{SteppableNode, Topology};
use vd_sim::capability::NodeKind;
use vd_sim::io::Store;
use vd_sim::io::mem::MemStore;
use vd_sim::stub::StubConfig;
use vd_sim::stub::authored::{AuthoredMotion, MovingChildren};
use vd_sim::stub::built_store::{
    berth_key, berth_prefix, body_key, decode_berth, decode_body, encode_berth, encode_body,
};
use vd_tests::rigs::{
    BERTH_M, CLIENT, HULL_SHELL_M, PLANET, PLANET_AT_M, PLANET_SHELL_M, PLANET_SYSTEM_SHELL_M,
    SYSTEM, SYSTEM_8_CENTRE_M, SYSTEM_8_SHELL_M, Stick, TICK_S, applied_count, boot_hull_rig,
    boot_planet_rig, crossed_to, galaxy, held, hold_link, hull_body, live_region, metres, now_on,
    planet_in_system_forest_at, seed_loose, world_of,
};
use vd_tests::{
    DEST, GALAXY, GATEWAY, HULL_NODE, HandOverSets, ORCH, RIG_TICK_HZ, RigD3, SHARD, SPARE,
    armed_crossing_redrive_budget, armed_request_ttl_ticks, armed_rows_life_ticks,
    dest_unreachable_resolutions, hand_over_census, hand_over_sets, hull_crossing_cluster_d3,
    hull_entity, hull_realm, live_sagas, mesh_redial, mesh_redial_before_f8_15,
    mesh_redial_without_leases, p1_client, p2_cluster_planet_in_system_d3, plant_regions,
    rebuild_orchestrator_as_d3, saga_states, start_shard,
};
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

// ── The constants, each written before the first run ────────────────────────────────────────────────────────────────

/// The length of the motion, in ticks: the sticks and the crate move for this long from the motion's start.
const MOTION_TICKS: u64 = 1_200;

/// The longest wait for the things to be still after the motion and the tape.
const SETTLE_MAX_TICKS: u64 = 400;

/// ★ H31 (F8-14a; the step 1 plan's §3.115 item 7; found by hull seed 0x5eed00032 of run 45; its second form, stated before
/// run 47): the longest wait of L4's count for the last hand-over, in ticks after T + B_end: four times W + 16.
const CENSUS_WAIT_MAX_TICKS: u64 = 1_088;

/// G-FORMER-HOLDER's bound: two live shards may simulate one thing for at most this many ticks in a row (a late promote
/// and its order on two lanes). It is never widened.
const TWO_HOLDERS_MOST_TICKS: u64 = 2;

/// A copy (a Ghost) of a live player that stands farther than this from every seam is a stale copy (L4).
///
/// ★ H35, RESTATED by the law of F8-16a (found by hull seed 0x7eed00037; stated before the next run; 12 m before). The band's
/// line lies 2 m off its bound. The player stood at most the reach of the rigs' suit past it when the holder first watched
/// the copy, 8.906 m. And where the word of the take-over was stuck, the copy flew on beside the player for one window of
/// time at most, 57 ticks at 2 m/s.
const SEAM_COPY_REACH_M: f64 = 2.0 + 8.906 + 57.0 * 2.0 * TICK_S;

/// ★ H44 (stated before its first run): how far outside of its holder's shell, and how deep inside a child of its holder, a thing
/// may stand at the count: the rigs' band (2 m each way), the way that it flies in one second, and 5 cm.
fn l6_slack_m(speed_mps: f64) -> f64 {
    2.0 + speed_mps + 0.05
}

/// L5's window, in ticks, and the gain of speed along the stick that passes it, in metres a second.
const STICK_TICKS: u64 = 6;
/// ★ H19 (found by hull seed 0x5eed000e0 of the tenth run; stated before the eleventh run; §3.88): the ticks for which L5
/// lets every stick go before its check, so the pushes in flight from the motion land first (a push takes about 4 ticks
/// from the client to the thing's realm).
const STICK_SETTLE_TICKS: u64 = 8;
const STICK_GAIN_MPS: f64 = 0.1;

/// The spare takes the realm of a dead shard this many ticks after the death (as G-NEW-SHARD's other computer).
const SPARE_AFTER_TICKS: u64 = 60;

/// The hull's engine in the hull rig (as the matrix's `a_piloted_hull`), in metres a second squared, and the pilot's
/// keys: the dead band round its target speed, the longest push of one decision, and the wait to see a push's effect.
const HULL_PUSH_MPS2: f64 = 2.0;
const PILOT_DEAD_MPS: f64 = 0.06;
const PILOT_MOST_PULSE_TICKS: u64 = 10;
const PILOT_SEE_TICKS: u64 = 8;

/// The sweep learns the world direction of a walker's stick from its velocity only after the stick has held one value
/// for this many steps (longer than the input's delay from the client to the shard).
const LEARN_AFTER_TICKS: u64 = 8;

/// A walker walks from the login place to this far from its home realm's centre before the motion starts: 6 m inside
/// the home shell, clear of its 2 m band.
const START_INSIDE_M: f64 = 6.0;

/// The longest wait for a login, in ticks. A login that does not complete is a reading.
const LOGIN_MOST_TICKS: u64 = 300;

/// The second player of the hull rig: its client and its account.
const WALKER_CLIENT: NodeId = NodeId(101);
const WALKER_ACCOUNT: AccountId = AccountId(1001);

/// The first number of a client that logs in again, and the base of its own account.
const RELOG_CLIENTS_FROM: u64 = 110;
const RELOG_ACCOUNTS_FROM: u64 = 2_000;

/// System 7's shell in the hull rig (as M4's).
const SYSTEM_7_SHELL_M: f64 = 60.0;

/// A thing that the sweep stops at the settle (a crate, or a hull with nobody at its stick) stands at least this far from
/// every seam first, so the stop is never inside a band.
const STOP_CLEAR_M: f64 = 8.0;

/// The crate's wall: past this distance from the home realm's centre, an outward crate turns round, as a wall would turn
/// it (the matrix's G-RETIRED turns its crate the same way).
const CRATE_WALL_HULL_RIG_M: f64 = 115.0;
const CRATE_WALL_PLANET_RIG_M: f64 = 50.0;

/// The seeds' defaults.
const DEFAULT_BASE: u64 = 0x5_eed0_0000;
const DEFAULT_N: u64 = 4;

/// ★ S0's H21: the rigs' D-3 set — the shipped cloud set at the rigs' tick rate, the lease reaper off (§3.88; on in the parts of
/// H43, [`Net::d3`]).
fn rig_d3() -> RigD3 {
    RigD3::cloud_without_reaper(RIG_TICK_HZ)
}

/// ★ H32 (F8-15a; the step 1 plan's §3.118): the network of a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Net {
    /// The shipped link: a silent link lives 100 ticks, and one notice goes out for the peer. The sweep's seeds and the
    /// cells that aim their own fault run on it.
    Shipped,
    /// The network of a pinned tape's day: a cut is known at the first held message, with a notice for each lane.
    OfThePins,
    /// ★ H43 (F8-16c; ruling PH83; the step 1 plan's §3.125): the shipped link, and D-3's shipped set WITH ITS LEASE REAPER.
    ///
    /// The rigs left the reaper off from S0 on, because what follows it (a realm is launched again) is not in them. So no seed
    /// ever saw what the reaper does to a PLAYER: it marks each player of a silent computer as lost, and it takes the sessions of
    /// a silent gateway back.
    ///
    /// **Example.** The cable between System 7's computer and the orchestrator is out for twelve seconds. At seven the reaper
    /// takes each player of System 7 for lost, although nobody is: behind the heal each of them flies on into the galaxy.
    WithTheReaper,
}

impl Net {
    fn redial(self) -> vd_harness::fabric::Redial {
        match self {
            Net::Shipped | Net::WithTheReaper => mesh_redial(RIG_TICK_HZ),
            Net::OfThePins => mesh_redial_before_f8_15(RIG_TICK_HZ),
        }
    }

    /// The D-3 set of the run: with its reaper (H43), or the rigs' ([`rig_d3`]).
    fn d3(self) -> RigD3 {
        match self {
            Net::WithTheReaper => RigD3::cloud(RIG_TICK_HZ),
            Net::Shipped | Net::OfThePins => rig_d3(),
        }
    }
}

/// ★ S0's H21: the tick, after a dead node fell silent, of the notice that confirms its death: the n-th notice of the
/// re-dials after the link's end. At 20 ticks a second: 100 + 31 = 131 ticks (H32; 31 before F8-15a).
fn death_confirmed_after() -> u64 {
    let redial = mesh_redial(RIG_TICK_HZ);
    let n = usize::try_from(rig_d3().liveness.n_consecutive_unreachable).expect("n fits a usize");
    redial.link_lives + redial.fires[redial.first_notice - 1 + n - 1]
}

/// ★ F8-1 (§3.89): the tick, after a dead node fell silent, of its first notice — the mesh's `first_notice`-th re-dial
/// after the link's end. The latch of the death keeps this tick as its anchor, and D-3's reassign horizon counts from
/// it. At 20 ticks a second: 100 + 7 = 107 ticks (H32; 7 before F8-15a).
fn death_first_notice_after() -> u64 {
    let redial = mesh_redial(RIG_TICK_HZ);
    redial.link_lives + redial.fires[redial.first_notice - 1]
}

/// ★ B_end: the sum of the armed deadlines that bound a hand-over's end after the last fault — the later of the two
/// terms of a dead-shard rule, the request's lifetime over each re-drive, and the rows' life W. Computed from the shipped
/// derivations; nobody tunes it to pass (§3.87 section 5). ★ H21: the death's confirmation is the shipped one
/// ([`death_confirmed_after`], 131 ticks; before H21 the kill-only stand-in's window, 64 ticks). ★ F8-1 (§3.89): a rule
/// acts at the first deadline where both its terms hold — the horizon's (the first notice, D-3's reassign horizon, one
/// cadence of the deadlines: 107 + 140 + 8 = 255 ticks) and the budget's (the latch, one cadence, the abort budget:
/// 131 + 8 + 24 = 163 ticks). ★ H23, A CORRECTION OF THE TOOL: S0's sum left out the cadence between the latch and the
/// first deadline that sees it. ★ H32: the shipped link's life of 100 ticks comes before the first notice. So B_end is
/// 255 + 228 + 256 = 739 ticks (639 before F8-15a, 539 before F8-1).
fn b_end() -> u64 {
    let saga = vd_sim::saga::SagaTuning::default();
    let by_horizon = death_first_notice_after()
        + rig_d3().directory.reassign_horizon_ticks()
        + saga.redrive_deadline_ticks;
    let by_budget =
        death_confirmed_after() + saga.redrive_deadline_ticks + saga.abort_deadline_ticks;
    by_horizon.max(by_budget)
        + u64::from(armed_request_ttl_ticks()) * (u64::from(armed_crossing_redrive_budget()) + 1)
        + u64::from(armed_rows_life_ticks())
}

// ── The draws: one stream for each use, so a tape cut by the minimizer keeps the motion ─────────────────────────────

/// A seed's draws (splitmix64): the same seed replays the same draws on every machine.
#[derive(Clone, Debug)]
struct Draw(u64);

impl Draw {
    fn new(seed: u64, stream: u64) -> Draw {
        Draw(seed ^ stream.wrapping_mul(0xA24B_AED4_963E_E407))
    }

    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A whole number from `lo` to `hi`, both included.
    fn within(&mut self, lo: u64, hi: u64) -> u64 {
        lo + self.below(hi - lo + 1)
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    #[allow(clippy::cast_precision_loss)]
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn between(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.unit()
    }

    /// A direction drawn evenly on the sphere.
    fn direction(&mut self) -> DVec3 {
        loop {
            let v = DVec3::new(
                self.between(-1.0, 1.0),
                self.between(-1.0, 1.0),
                self.between(-1.0, 1.0),
            );
            let len = v.length();
            if (0.1..=1.0).contains(&len) {
                return v / len;
            }
        }
    }
}

/// The streams of a seed's draws.
const MOTION_STREAM: u64 = 1;
const TAPE_STREAM: u64 = 2;
const CRATE_STREAM: u64 = 3;
const RELOG_STREAM: u64 = 4;
/// ★ H16 (stated before its first run; §3.88): the stream of a seed's F-f faults, apart from the a-e tape's, so the a-e
/// faults of every older seed stay as they were.
const AT_STEP_STREAM: u64 = 5;
/// ★ H33: the stream of a seed's hangs.
const HANG_STREAM: u64 = 6;

/// ★ H33: the longest hang of a computer, five seconds: longer than the window of a hand-over (57 ticks), and shorter than
/// the 100 ticks behind which a silent link is given up.
const HANG_MOST_TICKS: u64 = 99;

/// ★ H16: the steps of a hand-over at which an F-f fault may start: the first word of each live state of the saga
/// machine (`vd_sim::saga::SagaState`), apart from the warp's provision, which no rig of the sweep runs. ★ H16b
/// (stated before the tenth run; §3.88): apart from the three states that end inside the tick that starts them, so the
/// sweep never sees them (`CommittingCas`, `BatchCommitting` and `ReHoming`: none fired in runs 8 and 9).
const AT_STEPS: [&str; 9] = [
    "Preparing",
    "Cutting",
    "Freezing",
    "BatchHandoff",
    "Swapping",
    "Demoting",
    "Promoting",
    "Releasing",
    "Aborting",
];

/// ★ H16: how long an F-f fault waits for a hand-over to enter its step. An F-f that finds none in this time does not
/// fire (a reading).
const AT_STEP_ARM_TICKS: u64 = 300;

// ── The tape ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/// One fault of a tape. Its ticks count from the motion's start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fault {
    /// F-a: the link between `a` and `b` is cut in both directions for `ticks`.
    Cut {
        a: NodeId,
        b: NodeId,
        at: u64,
        ticks: u64,
    },
    /// F-b: the shard `node` crashes, and a new process comes back under its number with its file after `ticks`.
    Crash { node: NodeId, at: u64, ticks: u64 },
    /// F-c: the shard `node` dies for good, and the spare takes its realm [`SPARE_AFTER_TICKS`] later.
    Death { node: NodeId, at: u64 },
    /// F-d: the orchestrator crashes, and a new process comes back from its store after `ticks`.
    OrchCrash { at: u64, ticks: u64 },
    /// F-e: the client of `slot` logs out, and a new player logs in after `ticks` (B145).
    Relog { slot: usize, at: u64, ticks: u64 },
    /// ★ F-f (H16, stated before its first run; §3.88): at the first tick at or after `after` at which a live hand-over
    /// enters `step`, the faults of `what` start on that hand-over's own parties. Example: `step` "Promoting" and `what`
    /// the destination cut from the orchestrator: the walker's hand-over into the galaxy enters Promoting at tick 512, and
    /// the galaxy's shard is cut from the orchestrator from tick 513, with the order to promote still on its lane.
    AtStep {
        step: &'static str,
        after: u64,
        what: AtStep,
    },
    /// ★ F-g (H33): the computer `node` hangs for `ticks`: it takes no step, what comes for it waits, and its next step is
    /// told how much time passed. Any computer of the rig: the orchestrator, the gateway or a shard.
    Hang { node: NodeId, at: u64, ticks: u64 },
}

/// ★ H16: a party of a hand-over, as the orchestrator holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Party {
    Source,
    Dest,
}

/// ★ H16: what an F-f fault does to the hand-over at whose step it starts. Each cut lasts `ticks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AtStep {
    /// The link between the party and the orchestrator is cut.
    CutFromOrch { party: Party, ticks: u64 },
    /// The link between the party and the gateway is cut.
    CutFromGateway { party: Party, ticks: u64 },
    /// The party is cut from the orchestrator, the gateway and the other party at once.
    Isolate { party: Party, ticks: u64 },
    /// The link between the source and the destination is cut.
    CutBetween { ticks: u64 },
    /// The party crashes and comes back with its file after `ticks`.
    Crash { party: Party, ticks: u64 },
    /// The party dies for good.
    Death { party: Party },
    /// The client of the hand-over's thing logs out, and a new player logs in after `ticks`.
    Relog { ticks: u64 },
    /// The orchestrator crashes and comes back from its store after `ticks`.
    OrchCrash { ticks: u64 },
}

impl AtStep {
    /// The most ticks from the start of its faults to their end.
    fn span(self) -> u64 {
        match self {
            AtStep::CutFromOrch { ticks, .. }
            | AtStep::CutFromGateway { ticks, .. }
            | AtStep::Isolate { ticks, .. }
            | AtStep::CutBetween { ticks }
            | AtStep::Crash { ticks, .. }
            | AtStep::Relog { ticks }
            | AtStep::OrchCrash { ticks } => ticks,
            AtStep::Death { .. } => SPARE_AFTER_TICKS,
        }
    }
}

impl Fault {
    fn at(&self) -> u64 {
        match *self {
            Fault::Cut { at, .. }
            | Fault::Crash { at, .. }
            | Fault::Death { at, .. }
            | Fault::OrchCrash { at, .. }
            | Fault::Hang { at, .. }
            | Fault::Relog { at, .. } => at,
            Fault::AtStep { after, .. } => after,
        }
    }

    /// The tick at which the fault's last part ends.
    fn end(&self) -> u64 {
        match *self {
            Fault::Cut { at, ticks, .. }
            | Fault::Crash { at, ticks, .. }
            | Fault::OrchCrash { at, ticks }
            | Fault::Hang { at, ticks, .. }
            | Fault::Relog { at, ticks, .. } => at + ticks,
            Fault::Death { at, .. } => at + SPARE_AFTER_TICKS,
            // ★ H16: the latest end of the faults that it may fire (the tick after its step, at the latest).
            Fault::AtStep { after, what, .. } => after + AT_STEP_ARM_TICKS + 1 + what.span(),
        }
    }

    fn class(&self) -> char {
        match self {
            Fault::Cut { .. } => 'a',
            Fault::Crash { .. } => 'b',
            Fault::Death { .. } => 'c',
            Fault::OrchCrash { .. } => 'd',
            Fault::Relog { .. } => 'e',
            Fault::AtStep { .. } => 'f',
            Fault::Hang { .. } => 'g',
        }
    }
}

/// Draw a tape: 0 to 6 faults of the classes a-e switched on, and ★ 0 to 4 of F-f where it is switched on (H16), and ★ 1 to
/// 4 of F-g (H33).
fn draw_tape(seed: u64, shards: &[NodeId], slots: usize, classes: &str) -> Vec<Fault> {
    let mut tape = draw_random_faults(seed, shards, slots, classes);
    if classes.contains('f') {
        tape.extend(draw_at_steps(seed));
    }
    if classes.contains('g') {
        tape.extend(draw_hangs(seed, shards));
    }
    tape.sort_by_key(Fault::at);
    tape
}

/// ★ H33: a seed's hangs, 1 to 4, from their own stream. A third of them are the orchestrator's, whose clock every other one
/// follows; the others are drawn alike among the gateway and the shards.
fn draw_hangs(seed: u64, shards: &[NodeId]) -> Vec<Fault> {
    let mut draw = Draw::new(seed, HANG_STREAM);
    let others: Vec<NodeId> = shards.iter().copied().chain([GATEWAY]).collect();
    let count = draw.within(1, 4);
    let hangs = (0..count).map(|_| {
        let at = draw.below(MOTION_TICKS);
        let which = usize::try_from(draw.below(others.len() as u64)).expect("a small index");
        let node = if draw.one_in(3) { ORCH } else { others[which] };
        let ticks = draw.within(2, HANG_MOST_TICKS);
        Fault::Hang { node, at, ticks }
    });
    hangs.collect()
}

/// ★ H16 (stated before its first run; §3.88): a seed's F-f faults, 0 to 4, from their own stream. Each draws its tick,
/// its step, and one of thirteen cells alike.
fn draw_at_steps(seed: u64) -> Vec<Fault> {
    let mut draw = Draw::new(seed, AT_STEP_STREAM);
    let count = draw.within(0, 4);
    let mut tape = Vec::new();
    for _ in 0..count {
        let after = draw.below(MOTION_TICKS);
        let step =
            AT_STEPS[usize::try_from(draw.below(AT_STEPS.len() as u64)).expect("a small index")];
        let cell = draw.below(13);
        let party = if cell.is_multiple_of(2) {
            Party::Source
        } else {
            Party::Dest
        };
        let what = match cell {
            0 | 1 => AtStep::CutFromOrch {
                party,
                ticks: draw.within(1, 400),
            },
            2 | 3 => AtStep::CutFromGateway {
                party,
                ticks: draw.within(1, 400),
            },
            4 | 5 => AtStep::Isolate {
                party,
                ticks: draw.within(1, 400),
            },
            6 => AtStep::CutBetween {
                ticks: draw.within(1, 400),
            },
            7 | 8 => AtStep::Crash {
                party: if cell == 7 {
                    Party::Source
                } else {
                    Party::Dest
                },
                ticks: draw.within(3, 60),
            },
            9 | 10 => AtStep::Death {
                party: if cell == 9 {
                    Party::Source
                } else {
                    Party::Dest
                },
            },
            11 => AtStep::Relog {
                ticks: draw.within(5, 40),
            },
            _ => AtStep::OrchCrash {
                ticks: draw.within(3, 60),
            },
        };
        tape.push(Fault::AtStep { step, after, what });
    }
    tape
}

/// The faults of the classes a-e: 0 to 6, from the tape's stream.
fn draw_random_faults(seed: u64, shards: &[NodeId], slots: usize, classes: &str) -> Vec<Fault> {
    let mut draw = Draw::new(seed, TAPE_STREAM);
    let on: Vec<char> = "abcde".chars().filter(|c| classes.contains(*c)).collect();
    if on.is_empty() {
        return Vec::new();
    }
    let count = draw.within(0, 6);
    let mut tape = Vec::new();
    let mut death = false;
    for _ in 0..count {
        let at = draw.below(MOTION_TICKS);
        let class = on[usize::try_from(draw.below(on.len() as u64)).expect("a small index")];
        let one = |draw: &mut Draw| {
            shards[usize::try_from(draw.below(shards.len() as u64)).expect("a small index")]
        };
        let fault = match class {
            'a' => {
                let (a, b) = match draw.below(4) {
                    0 => (one(&mut draw), ORCH),
                    1 => {
                        let a = one(&mut draw);
                        let mut b = one(&mut draw);
                        while b == a {
                            b = one(&mut draw);
                        }
                        (a, b)
                    }
                    2 => (GATEWAY, one(&mut draw)),
                    _ => (GATEWAY, ORCH),
                };
                Fault::Cut {
                    a,
                    b,
                    at,
                    ticks: draw.within(1, 400),
                }
            }
            'b' => Fault::Crash {
                node: one(&mut draw),
                at,
                ticks: draw.within(3, 60),
            },
            'c' if !death => {
                death = true;
                Fault::Death {
                    node: one(&mut draw),
                    at,
                }
            }
            'c' => Fault::Crash {
                node: one(&mut draw),
                at,
                ticks: draw.within(3, 60),
            },
            'd' => Fault::OrchCrash {
                at,
                ticks: draw.within(3, 60),
            },
            _ => Fault::Relog {
                slot: usize::try_from(draw.below(slots as u64)).expect("a small index"),
                at,
                ticks: draw.within(5, 40),
            },
        };
        tape.push(fault);
    }
    tape.sort_by_key(Fault::at);
    tape
}

// ── The rig ──────────────────────────────────────────────────────────────────────────────────────────────────────────

/// The rig of a seed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rig {
    /// Rig A: System 7, the galaxy, System 8, the hull's node, a spare; a pilot, a walker, a hull and a crate.
    Hull,
    /// Rig B: a planet in System 7 on two shards, a spare; a walker and a crate.
    Planet,
}

/// What a client does with its stick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// Its stick moves its own player.
    Walker,
    /// Its stick moves the hull that its player is aboard.
    Pilot,
}

/// What a thing is, for the reads of its holders. The laws read every kind by the same rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Player,
    Crate,
    Hull,
}

/// A running shard of the rig: the realm it holds, and what its boot gives a new process under its number.
#[derive(Clone)]
struct Shard {
    realm: RealmId,
    kind: NodeKind,
    config: StubConfig,
}

/// Why a node is down.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Down {
    /// It crashed and comes back with its file.
    Crashed,
    /// It died for good.
    Dead,
}

/// One client of the rig.
struct Client {
    node: NodeId,
    stick: Stick,
    axis: usize,
    role: Role,
    /// The slot of the tape's F-e that names it.
    slot: usize,
    /// The motion of its stick.
    motion: Motion,
    /// Its player, once its login has completed.
    player: Option<EntityId>,
    session: Option<SessionId>,
    /// The tick at which it started its login.
    login_at: u64,
    /// It logged out.
    out: bool,
    /// The stick's value as the last drive read it, and the step at which it took that value.
    held_value: i32,
    held_since: u64,
    /// ★ H10: the first input that carries the held value (the client's last sent input + 1 when the value changed),
    /// and ★ H45 for how many ticks THAT THE WALKER'S COMPUTER STEPPED the slot that drives its walker has had that input or a
    /// later one; `None` before it applied it.
    held_seq: u64,
    applied_for: Option<u64>,
    /// ★ H45: the walker's computer and its universe clock at the last look.
    clock_was: Option<(NodeId, u64)>,
    /// A pilot's pulse: its stick, the step at which it ends, and the step at which the pilot decides again.
    pulse_stick: i32,
    pulse_end: u64,
    look_at: u64,
}

/// A move of a stick: its end, whether it holds the stick still, its quick turn (the ticks after the thing's request) and
/// the pilot's cruise.
#[derive(Clone, Copy, Debug)]
struct Move {
    ends: u64,
    still: bool,
    quick: Option<u64>,
    cruise: f64,
}

/// The motion of one stick.
struct Motion {
    draw: Draw,
    now: Option<Move>,
    request_at: Option<u64>,
    turned: Option<f64>,
    /// The move's direction along the stick's axis, chosen at its first tick (toward the seam).
    dir: Option<f64>,
    /// The quick turns taken.
    turns: u64,
}

impl Motion {
    fn new(seed: u64, client: u64) -> Motion {
        Motion {
            draw: Draw::new(seed ^ (client << 40), MOTION_STREAM),
            now: None,
            request_at: None,
            turned: None,
            dir: None,
            turns: 0,
        }
    }

    /// The move at `t`, drawn when the move before it ends.
    fn at(&mut self, t: u64) -> Move {
        match self.now {
            Some(m) if t < m.ends => m,
            _ => {
                let len = self.draw.within(5, 200);
                let still = self.draw.one_in(8);
                let quick = self.draw.one_in(4);
                let k = self.draw.within(1, 3);
                let cruise = self.draw.between(1.0, 6.0);
                let m = Move {
                    ends: t + len,
                    still,
                    quick: quick.then_some(k),
                    cruise,
                };
                self.now = Some(m);
                self.request_at = None;
                self.turned = None;
                self.dir = None;
                m
            }
        }
    }

    /// ★ THE PUSH OF THE STICK at `t`, as a fraction of its rating along its axis. A move chooses its direction at its
    /// first tick, toward the seam (out of the home realm while the thing is in it, into it while it is not), and holds
    /// it, so that the thing crosses the seam and goes on past it at its speed until the move ends; the next move turns
    /// it back. A still move holds nought; a quick turn turns back the way it came for the rest of the move.
    fn push(&mut self, t: u64, in_home: bool, out: f64, requested: bool) -> f64 {
        let m = self.at(t);
        if m.still {
            return 0.0;
        }
        if let Some(turned) = self.turned {
            return turned;
        }
        let dir = *self.dir.get_or_insert(if in_home { out } else { -out });
        if let Some(k) = m.quick {
            if requested && self.request_at.is_none() {
                self.request_at = Some(t);
            }
            if self.request_at.is_some_and(|at| t >= at + k) {
                self.turned = Some(-dir);
                self.turns += 1;
                return -dir;
            }
        }
        dir
    }

    fn cruise(&mut self, t: u64) -> f64 {
        self.at(t).cruise
    }
}

/// One thing that the laws follow.
struct Thing {
    name: String,
    entity: EntityId,
    kind: Kind,
    /// The client whose stick moves it, if any.
    client: Option<usize>,
    /// It ended at this tick: a log-out (lawful) or an accounted loss.
    ended: Option<(u64, String)>,
    /// Its holder crashed with its file; L2 waits for the holder's return.
    waits_for: Option<NodeId>,
    /// L1: the current run of ticks with two simulating holders, the longest, and the first tick of the longest.
    two_run: u64,
    two_most: u64,
    two_first: Option<(u64, Vec<NodeId>)>,
    /// L2: the ticks with no holder, and the first.
    lost_ticks: u64,
    lost_first: Option<u64>,
    /// The live shard that simulated it last, and the changes of that shard (its crossings).
    holder: Option<NodeId>,
    crossings: u64,
    /// The world direction of its stick's push (+1), learned from its velocity.
    axis_dir: DVec3,
    /// The drawn step: the largest jump of the player's pose in its client's picture, and the tick of it. The last pose
    /// is kept in its own frame and in the home axes: two poses in one frame are compared in that frame (so a pilot's
    /// step aboard a moving hull does not take the hull's own motion), two poses in two frames in the home axes.
    drawn_last: Option<(FrameRef, DVec3, DVec3)>,
    drawn_most: (f64, u64),
    /// ★ L2's ACCOUNTED RESOLUTION of a loose thing (stated before the first run; §3.88): the orchestrator ended its
    /// open hand-over by a rule that drops the thing (D-7d's abandon at a down destination, (oooo); or the source's
    /// death before the adopt, R-6d3c's form of (cc)). Set when the orchestrator's count of that rule rises while the
    /// thing is not settled; cleared when a live shard holds the thing settled again.
    resolved: Option<String>,
    /// The node in whose memory its bytes were lost, when its end is an accounted loss of (cc).
    lost_at: Option<NodeId>,
    /// ★ H5 (stated before the third run; §3.88): its simulating holder went down while a hand-over named it (the
    /// holder, the tick and the fault). Cleared when a live shard simulates it again.
    /// ★ H41 and H42: with the copy that went down, so an older copy elsewhere is known.
    suspect: Option<(NodeId, u64, String, Hold)>,
    /// ★ N1 (stated before the third run; §3.88): another thing of the sweep landed with its id (a shard that started
    /// again minted it again). The sweep cannot tell the copies of the two apart, so their own laws are not read.
    n1: bool,
    /// ★ H12 (stated before the fifth run; §3.88): a player's owner at each fence (the shard that the directory's head
    /// names at that fence, or whose slot owned it there) and the tick at which the sweep first read it there.
    owners: BTreeMap<u64, (NodeId, u64)>,
    /// ★ H13 (stated before the sixth run; §3.88): a player's own session, from its landing.
    session: Option<SessionId>,
}

impl Thing {
    fn new(
        name: String,
        entity: EntityId,
        kind: Kind,
        client: Option<usize>,
        axis_dir: DVec3,
    ) -> Thing {
        Thing {
            name,
            entity,
            kind,
            client,
            ended: None,
            waits_for: None,
            two_run: 0,
            two_most: 0,
            two_first: None,
            lost_ticks: 0,
            lost_first: None,
            holder: None,
            crossings: 0,
            axis_dir,
            drawn_last: None,
            drawn_most: (0.0, 0),
            resolved: None,
            lost_at: None,
            suspect: None,
            n1: false,
            owners: BTreeMap::new(),
            session: None,
        }
    }
}

/// What one live shard holds of a thing.
#[derive(Clone, Copy, Debug, Default)]
struct Hold {
    copy: bool,
    simulates: bool,
    /// ★ H6 (stated before the fourth run; §3.88): the copy carries the thing — a player's copy that is owned or frozen
    /// (a frozen copy holds its state for the hand-over's flush), and any copy of a crate or a hull. A player's Ghost is a
    /// picture: it carries nothing, and no rule makes the thing again from it.
    carries: bool,
    /// ★ H8 (stated before the fifth run; §3.88): a crate's released copy (`Departing`), the source's twin of a player's
    /// retained Ghost. It is the hand-over's way back only until the destination promotes the crate: the source keeps
    /// it so that the promote can run again where the destination crashed before it. After the promote the destination
    /// holds the crate's newest state, and the released copy is an older picture that the hand-over's end removes.
    released: bool,
    /// ★ H37: the fence of a player's copy that carries the player.
    fence: Option<Fence>,
    /// ★ H39: the shard holds the thing as its own, whether it steps the thing or its realm is paused: a crate's copy that is
    /// held, a player's copy that is owned or paused.
    held: bool,
    /// ★ H42: the hand-over that brought a crate here (its stay).
    stay: Option<TransferId>,
    /// ★ H42: the hand-over by which a crate's copy is on its way out.
    leaves_by: Option<TransferId>,
}

impl Hold {
    /// Whether this copy is older than `newest`, a copy on another shard. A released crate is older (H8), a player at an
    /// older fence (H37), and ★ H42, A CORRECTION OF THE TOOL (F8-16c; found by hull seed 0x1aeed0030a; stated before the
    /// next run), a crate on its way out by the very hand-over that brought it to the other shard.
    ///
    /// **Example.** A crate flew from System 7 into the galaxy while System 7 was cut off, and the galaxy's computer died 22
    /// ticks after it took the crate. The crate is lost with it (P7, (cc)), although System 7 still held the crate as it had
    /// left.
    fn is_older_than(&self, newest: &Hold) -> bool {
        self.released
            | (self.fence < newest.fence)
            | (self.leaves_by.is_some() & (self.leaves_by == newest.stay))
    }
}

/// A thing where its simulating shard holds it: the shard, its offset from the home realm's centre and its velocity (in
/// metres and metres a second, in the home realm's axes), and whether that shard holds the home realm.
#[derive(Clone, Copy, Debug)]
struct Where {
    node: NodeId,
    offset: DVec3,
    vel: DVec3,
    in_home: bool,
}

/// A red of a law.
#[derive(Clone, Debug)]
struct Red {
    law: &'static str,
    text: String,
}

/// The outcome of one seed.
struct Outcome {
    rig: Rig,
    seed: u64,
    tape: Vec<Fault>,
    reds: Vec<Red>,
    accounted: Vec<String>,
    readings: Vec<String>,
}

/// One seed's rig, its things, its tape's state and its findings.
struct Sweep {
    rig: Rig,
    /// The network and the leases of the run (H32, H43).
    net: Net,
    seed: u64,
    fabric: FaultFabric,
    topo: Topology,
    store: MemStore,
    /// Each shard's own file: its realm's store.
    files: BTreeMap<NodeId, MemStore>,
    /// Each shard that runs or ran, with what its boot gives it.
    shards: BTreeMap<NodeId, Shard>,
    /// The nodes that are down now, and why.
    down: BTreeMap<NodeId, Down>,
    /// The cut links (the two nodes in order) and the count of cuts on each.
    cuts: BTreeMap<(NodeId, NodeId), u32>,
    /// The shards that the orchestrator's roster names (the rig's first shards) and its clock peers.
    roster: Vec<NodeId>,
    clock_peers: Vec<NodeId>,
    /// The node that holds the hull's own realm.
    hull_node: NodeId,
    clients: Vec<Client>,
    things: Vec<Thing>,
    /// The logins due: (the tick, the slot, the role).
    logins: Vec<(u64, usize, Role)>,
    next_client: u64,
    spare_used: bool,
    /// ★ H36: the shard that died for good and whose realm the launcher gives to the spare ([`Sweep::launcher`]).
    launches: Option<NodeId>,
    /// The motion's tick (0 at its start).
    t: u64,
    /// The last fault that started, for the readings.
    last_fault: Option<(u64, Fault)>,
    reds: Vec<Red>,
    accounted: Vec<String>,
    readings: Vec<String>,
    /// The tick of the last step of the whole run, for the reports.
    steps: u64,
    /// Print each tick's trace (`VD_SWEEP_TRACE=1`).
    trace: bool,
    /// `VD_SWEEP_TRACE=2`: the trace adds each thing's directory head, each live shard's hold, and the hand-overs.
    trace_more: bool,
    /// `VD_SWEEP_TRACE=2` only (a trace aid, never a law): each live shard's four counts of a loose item that a
    /// destination did not land (unplaceable, held here already, waited, a batch kept with no item), as last printed.
    trace_counts: BTreeMap<NodeId, [u64; 4]>,
    /// The drive lane's four refusal counters of each shard, as the trace last printed them (a trace aid).
    trace_drive: BTreeMap<NodeId, [u64; 4]>,
    /// `VD_SWEEP_TRACE=3` (a trace aid, never a law): the trace of level 2 adds each player's slots on each live shard —
    /// the session, the authority, and whether the slot is granted, takes the stick, adopts, and holds a body.
    trace_dots: bool,
    /// The hull's last place read, in the home axes (the berth before the first read).
    hull_last: DVec3,
    /// ★ H26 (F8-3; stated before the controls of the step 1 plan's §3.92 item 4): the place of each paused copy at its
    /// last read, by its shard and its thing. A paused copy whose place changed since that read counts as simulating,
    /// so the census reads the motion and not only the pause's own state (H25 alone trusts the state that it checks).
    paused_places: BTreeMap<(NodeId, EntityId), LatticePos>,
    /// The orchestrator's two counts of the loose rules that drop a thing, as last read: its abandons at a down
    /// destination (D-7d, (oooo)) and its losses at a source that died before the adopt (R-6d3c).
    orch_counts: (u64, u64),
    /// ★ H31: the last tick at which a hand-over was open.
    open_at: u64,
    /// ★ H18 (found by the eighth run's lost crate, planet seed 0x4eed00115; stated before the ninth run; §3.88): each
    /// live shard's own counts of the two loose rules' drops, as last read — the source's drop at D-7d's abandon
    /// (`transients_departure_cancelled`, (oooo)) and the destination's discard at R-6d3c
    /// (`transients_discarded_source_crash`, (cc)). An abandon or a discard can reach its shard late through a cut,
    /// after the orchestrator's own count rose while the thing was still settled there (its grant had not arrived), so
    /// the mark also follows the shard's own drop. A shard that goes down forgets its last read (a new process counts
    /// from nought).
    shard_counts: BTreeMap<NodeId, (u64, u64)>,
    /// The ticks at which each shard went down (a crash or a death), for L4's rule on a lapsed record (H2).
    went_down: BTreeMap<NodeId, Vec<u64>>,
    /// ★ H16: the faults that the tape's F-f faults fired, with their own ticks.
    fired: Vec<Fault>,
    /// ★ H16: each live hand-over's step at the last tick (its transfer, and the first word of its state).
    steps_seen: BTreeMap<String, String>,
    /// ★ H16: the places in the tape of the F-f faults that fired or that no step reached.
    at_step_done: BTreeSet<usize>,
    /// ★ H21 (a reading, never a law): the nodes that the orchestrator's liveness held latched dead at the last read.
    latched_dead: BTreeSet<NodeId>,
    /// ★ H21 (a reading): each live shard's count of its realm's self-fences, as last read (a new process counts from
    /// nought).
    realm_fences: BTreeMap<NodeId, u64>,
    /// ★ H21 (a reading): the gateway's count of its sessions' self-fences, as last read.
    session_fences: u64,
    /// ★ H25 (F8-3): each live shard's last count of its realm's resumes and releases (a reading).
    realm_pause_ends: BTreeMap<NodeId, (u64, u64)>,
    /// ★ H25 (F8-3): the gateway's last count of resumed and closed sessions (a reading).
    session_pause_ends: (u64, u64),
    /// ★ H43: the clients whose session the directory has named at least once.
    sessions_known: BTreeSet<usize>,
    /// ★ H43: the clients whose session the reaper took back, each with the tick.
    sessions_taken: BTreeMap<usize, u64>,
    /// ★ H46: the tick at which the sweep first read each record of a player or a ship, by its key and its fence.
    recorded: BTreeMap<(DirectoryKey, Fence), u64>,
}

/// ★ H43: whether `transfer`, a hand-over's number as the orchestrator shows it, is a mark's (`rehome_transfer_id`: its first byte
/// is 0x37, and no hand-over's number begins so).
fn is_mark(transfer: &str) -> bool {
    transfer.starts_with("xfer-37")
}

/// The frame of a realm.
fn frame_of(realm: RealmId) -> FrameRef {
    frame_for_realm(realm, None).expect("a seeded realm resolves a frame")
}

/// One client of the rig with its own number, account, stick and axis.
fn client_on(
    fabric: &FaultFabric,
    node: NodeId,
    account: AccountId,
    stick: &Stick,
    axis: usize,
) -> ScriptedClient {
    let held_stick = stick.clone();
    p1_client(fabric, node, account, move |_view| {
        let mut movement = [0.0_f32; 3];
        #[allow(clippy::cast_precision_loss)]
        let value = held_stick.0.load(Ordering::SeqCst) as f32;
        movement[axis] = value;
        Some(InputCmd {
            movement,
            look: [0.0, 0.0],
        })
    })
}

/// The scripted client at `node`.
fn client_at(topo: &mut Topology, node: NodeId) -> Option<&mut ScriptedClient> {
    topo.node_mut(node)?
        .as_any_mut()?
        .downcast_mut::<ScriptedClient>()
}

impl Sweep {
    // ── The boot of the two rigs ─────────────────────────────────────────────────────────────────────────────────────

    /// The hull rig with its pilot aboard the berthed hull, its walker live 6 m inside System 7's shell, and a file for
    /// each shard (the hull's berth row in System 7's, its body row in its own node's).
    fn boot_hull(seed: u64) -> Sweep {
        Sweep::boot_hull_on(Net::Shipped, seed)
    }

    /// [`boot_hull`](Self::boot_hull) on the network `net` (H32).
    fn boot_hull_on(net: Net, seed: u64) -> Sweep {
        let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, net.redial());
        let (cluster, store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(net.d3()));
        let pilot_stick = Stick::default();
        let (topo, _session, pilot) =
            boot_hull_rig(cluster, &fabric, &pilot_stick, SYSTEM_7_SHELL_M, true);
        let shard_nodes = [SHARD, GALAXY, DEST, HULL_NODE];
        let mut sweep = Sweep::new((Rig::Hull, net), seed, fabric, topo, store, &shard_nodes);
        sweep.hull_node = HULL_NODE;
        sweep.clock_peers = vec![GATEWAY, SHARD, GALAXY, DEST, HULL_NODE, SPARE];
        // The hull's engine is 2 m/s², so that the pilot can turn it (as the matrix's `a_piloted_hull`).
        let mut body = hull_body();
        #[allow(clippy::cast_possible_truncation)]
        let push_micro = (HULL_PUSH_MPS2 * 1.0e6) as i64;
        body.facts.max_push_micro_mps2 = push_micro;
        world_of(&mut sweep.topo, HULL_NODE)
            .insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
        sweep.give_files();
        {
            let file = sweep
                .files
                .get_mut(&HULL_NODE)
                .expect("the hull's node has a file");
            file.put(&body_key(), &vd_sim::io::bytes(encode_body(&body)));
            file.commit();
        }
        let fence = world_of(&mut sweep.topo, SHARD)
            .resource::<vd_sim::stub::ExteriorAuthority>()
            .0
            .get(&hull_realm())
            .copied()
            .unwrap_or(Fence::GENESIS);
        {
            let file = sweep.files.get_mut(&SHARD).expect("System 7 has a file");
            let berth = Berth {
                child: hull_realm(),
                offset_m: BERTH_M,
                facing: DQuat::IDENTITY,
                bound: Boundary::Shell { r: HULL_SHELL_M },
                look: Boundary::Shell { r: HULL_SHELL_M },
                fence,
            };
            file.put(
                &berth_key(hull_realm()),
                &vd_sim::io::bytes(encode_berth(&berth)),
            );
            file.commit();
        }
        // The pilot boards the hull by its stick, as in M4. Its client is the sweep's from the start, so that each step
        // resumes its input (the harness's client pauses at a crossing's marker; the shipped client never pauses).
        let session = client_at(&mut sweep.topo, CLIENT).and_then(|c| c.session());
        sweep.clients.push(Client {
            node: CLIENT,
            stick: pilot_stick.clone(),
            axis: 0,
            role: Role::Pilot,
            slot: 0,
            motion: Motion::new(seed, 0),
            player: Some(pilot),
            session,
            login_at: 0,
            out: false,
            held_value: 0,
            held_since: 0,
            held_seq: 0,
            applied_for: None,
            clock_was: None,
            pulse_stick: 0,
            pulse_end: 0,
            look_at: 0,
        });
        pilot_stick.set(1);
        let boarded = sweep.step_until(1_200, |s| {
            crossed_to(&mut s.topo, HULL_NODE, pilot) && live_sagas(&mut s.topo) == 0
        });
        assert!(boarded, "the fixture: the pilot boards the berthed hull");
        pilot_stick.set(0);
        let mut the_pilot = Thing::new(
            "the pilot".to_owned(),
            pilot,
            Kind::Player,
            Some(0),
            DVec3::NEG_Z,
        );
        the_pilot.session = session;
        sweep.things.push(the_pilot);
        sweep.things.push(Thing::new(
            "the hull".to_owned(),
            hull_entity(),
            Kind::Hull,
            Some(0),
            DVec3::NEG_Z,
        ));
        // The walker logs in 6 m inside System 7's shell on +X, and its stick holds the strafe axis.
        let walker_stick = Stick::default();
        sweep.topo.add_node(Box::new(client_on(
            &sweep.fabric,
            WALKER_CLIENT,
            WALKER_ACCOUNT,
            &walker_stick,
            1,
        )));
        sweep.clients.push(Client {
            node: WALKER_CLIENT,
            stick: walker_stick,
            axis: 1,
            role: Role::Walker,
            slot: 1,
            motion: Motion::new(seed, 1),
            player: None,
            session: None,
            login_at: 0,
            out: false,
            held_value: 0,
            held_since: 0,
            held_seq: 0,
            applied_for: None,
            clock_was: None,
            pulse_stick: 0,
            pulse_end: 0,
            look_at: 0,
        });
        let live = sweep.step_until(LOGIN_MOST_TICKS, |s| s.login_landed(1));
        assert!(
            live,
            "the fixture: the hull rig's walker logs in and is live"
        );
        sweep.walk_to_start(1);
        sweep
    }

    /// The planet rig with its walker live 6 m inside the planet's shell, and a file for each shard.
    fn boot_planet(seed: u64) -> Sweep {
        Sweep::boot_planet_on(Net::Shipped, seed)
    }

    /// [`boot_planet`](Self::boot_planet) on the network `net` (H32).
    fn boot_planet_on(net: Net, seed: u64) -> Sweep {
        let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, net.redial());
        let (cluster, store) = p2_cluster_planet_in_system_d3(&fabric, 8, &[SPARE], Some(net.d3()));
        let stick = Stick::default();
        let (topo, session, walker) = boot_planet_rig(cluster, &fabric, &stick, PLANET_AT_M);
        let shard_nodes = [SHARD, DEST];
        let mut sweep = Sweep::new((Rig::Planet, net), seed, fabric, topo, store, &shard_nodes);
        sweep.clock_peers = vec![GATEWAY, SHARD, DEST, SPARE];
        sweep.give_files();
        sweep.clients.push(Client {
            node: CLIENT,
            stick,
            axis: 0,
            role: Role::Walker,
            slot: 0,
            motion: Motion::new(seed, 0),
            player: Some(walker),
            session: Some(session),
            login_at: 0,
            out: false,
            held_value: 0,
            held_since: 0,
            held_seq: 0,
            applied_for: None,
            clock_was: None,
            pulse_stick: 0,
            pulse_end: 0,
            look_at: 0,
        });
        let mut the_walker = Thing::new(
            "the walker".to_owned(),
            walker,
            Kind::Player,
            Some(0),
            DVec3::NEG_Z,
        );
        the_walker.session = Some(session);
        sweep.things.push(the_walker);
        sweep.walk_to_start(0);
        sweep
    }

    /// ★ THE WALK TO THE START (a fixture): client `c`'s walker walks out by its own stick from the login place to
    /// [`START_INSIDE_M`] inside its home shell, and stops there by letting go (its suit holds it still).
    fn walk_to_start(&mut self, c: usize) {
        let (_, radius) = self.home();
        let i = self
            .driven_by(c)
            .expect("the fixture: the client's walker is live");
        self.clients[c].stick.set(1);
        let reached = self.step_until(1_000, |s| {
            s.where_is(i, DVec3::ZERO)
                .is_some_and(|w| w.offset.length() >= radius - START_INSIDE_M)
        });
        assert!(reached, "the fixture: the walker walks to its start place");
        self.clients[c].stick.set(0);
        let still = self.step_until(40, |s| {
            s.where_is(i, DVec3::ZERO)
                .is_some_and(|w| w.vel.length() < 0.05)
        });
        assert!(
            still,
            "the fixture: the walker stands still at its start place"
        );
    }

    fn new(
        (rig, net): (Rig, Net),
        seed: u64,
        fabric: FaultFabric,
        mut topo: Topology,
        store: MemStore,
        shard_nodes: &[NodeId],
    ) -> Sweep {
        let mut shards = BTreeMap::new();
        for node in shard_nodes {
            let world = world_of(&mut topo, *node);
            let config = world.resource::<StubConfig>().clone();
            shards.insert(
                *node,
                Shard {
                    realm: config.realm,
                    kind: world.resource::<vd_sim::runtime::NodeIdentity>().kind,
                    config,
                },
            );
        }
        Sweep {
            rig,
            net,
            seed,
            fabric,
            topo,
            store,
            files: BTreeMap::new(),
            shards,
            down: BTreeMap::new(),
            cuts: BTreeMap::new(),
            roster: shard_nodes.to_vec(),
            clock_peers: Vec::new(),
            hull_node: HULL_NODE,
            clients: Vec::new(),
            things: Vec::new(),
            logins: Vec::new(),
            next_client: RELOG_CLIENTS_FROM,
            spare_used: false,
            launches: None,
            t: 0,
            last_fault: None,
            reds: Vec::new(),
            accounted: Vec::new(),
            readings: Vec::new(),
            steps: 0,
            trace: std::env::var("VD_SWEEP_TRACE")
                .is_ok_and(|v| (v == "1") | (v == "2") | (v == "3")),
            trace_more: std::env::var("VD_SWEEP_TRACE").is_ok_and(|v| (v == "2") | (v == "3")),
            trace_counts: BTreeMap::new(),
            trace_drive: BTreeMap::new(),
            trace_dots: std::env::var("VD_SWEEP_TRACE").is_ok_and(|v| v == "3"),
            hull_last: BERTH_M,
            paused_places: BTreeMap::new(),
            orch_counts: (0, 0),
            open_at: 0,
            shard_counts: BTreeMap::new(),
            went_down: BTreeMap::new(),
            fired: Vec::new(),
            steps_seen: BTreeMap::new(),
            at_step_done: BTreeSet::new(),
            latched_dead: BTreeSet::new(),
            realm_fences: BTreeMap::new(),
            session_fences: 0,
            realm_pause_ends: BTreeMap::new(),
            session_pause_ends: (0, 0),
            sessions_known: BTreeSet::new(),
            sessions_taken: BTreeMap::new(),
            recorded: BTreeMap::new(),
        }
    }

    /// Give each shard its own file, as the shard program keeps its realm's store open.
    fn give_files(&mut self) {
        let nodes: Vec<NodeId> = self.shards.keys().copied().collect();
        for node in nodes {
            let file = MemStore::new();
            world_of(&mut self.topo, node).insert_resource(vd_sim::stub::exterior::RealmStore(
                Some(Box::new(file.clone())),
            ));
            self.files.insert(node, file);
        }
    }

    /// The home realm, and the radius of its shell.
    fn home(&self) -> (RealmId, f64) {
        match self.rig {
            Rig::Hull => (SYSTEM, SYSTEM_7_SHELL_M),
            Rig::Planet => (PLANET, PLANET_SHELL_M),
        }
    }

    // ── The steps ────────────────────────────────────────────────────────────────────────────────────────────────────

    /// One tick: every client's input resumes (the shipped client never pauses at a cut), and the cluster steps.
    fn step(&mut self) {
        let nodes: Vec<NodeId> = self.clients.iter().map(|c| c.node).collect();
        for node in nodes {
            if let Some(client) = client_at(&mut self.topo, node) {
                client.resume_input();
            }
        }
        self.topo.step();
        self.steps += 1;
    }

    /// ★ ONE TICK OF THE RUN: the tape's faults and logins at this tick, the sticks, the walls, the cluster's step, the logins
    /// that land, and the laws of the tick (L1, L2).
    fn tick(&mut self, tape: &[Fault], settling: bool) {
        self.apply(tape);
        self.launcher();
        self.drive(settling);
        self.walls(settling);
        self.step();
        self.watch_steps(tape);
        self.follow_logins();
        self.follow_sessions();
        self.check_tick();
        self.read_records();
        self.read_d3();
        if self.trace {
            self.trace_tick();
        }
        self.t += 1;
    }

    /// ★ S0's H21: THE READINGS OF THE SHIPPED D-3 (readings, never laws; §3.88), each with its tick:
    /// - A FALSE DEATH: the orchestrator's liveness latches a node dead while the sweep has it up. A latch that rose
    ///   while the node was down and stays after the node came back is not one (the node has sent nothing yet).
    /// - A REALM SELF-FENCE: a live shard's `realm_self_fenced_lapsed` rises.
    /// - A SESSION SELF-FENCE: the gateway's `sessions_self_fenced_lapsed` rises.
    ///
    /// **Example.** A cut hides the galaxy's shard from the orchestrator for 300 ticks. About 31 ticks after the
    /// orchestrator's first held message to it, the reading "a false death: the orchestrator latched NodeId(5) dead"
    /// comes; about 60 ticks after the galaxy's last confirmation, "a realm self-fence: NodeId(5)".
    fn read_d3(&mut self) {
        // The spare is probed from the start: the orchestrator latches it dead before it runs (a clock peer that holds
        // no process), so a probe that began at its start would read that old latch as a new death.
        let latched = self.latched_set();
        let t = self.t;
        for node in latched.difference(&self.latched_dead) {
            if self.shards.contains_key(node) & !self.down.contains_key(node) {
                self.readings.push(format!(
                    "H21 a false death: the orchestrator latched {node:?} dead at t {t} while it runs"
                ));
            }
        }
        self.latched_dead = latched;
        for node in self.live_shards() {
            let stats = world_of(&mut self.topo, node).resource::<vd_sim::stub::StubStats>();
            let (now, ends) = (
                stats.realm_self_fenced_lapsed,
                (stats.realm_resumed, stats.realm_released),
            );
            let last = self.realm_fences.insert(node, now).unwrap_or(0);
            if now > last {
                self.readings
                    .push(format!("H21 a realm self-fence: {node:?} at t {t}"));
            }
            // ★ H25 (F8-3): the realm's pause ends by the directory's word, a resume or a release.
            let last = self.realm_pause_ends.insert(node, ends).unwrap_or((0, 0));
            if ends.0 > last.0 {
                self.readings
                    .push(format!("H25 a realm resumed: {node:?} at t {t}"));
            }
            if ends.1 > last.1 {
                self.readings
                    .push(format!("H25 a realm released: {node:?} at t {t}"));
            }
        }
        let gateway = *world_of(&mut self.topo, GATEWAY)
            .resource::<vd_connection_plane::gateway::GatewayStats>();
        let sessions = gateway.sessions_self_fenced_lapsed;
        if sessions > self.session_fences {
            self.readings.push(format!(
                "H21 a session self-fence: {} sessions of the gateway at t {t}",
                sessions - self.session_fences
            ));
        }
        self.session_fences = sessions;
        let ends = (
            gateway.sessions_resumed,
            gateway.sessions_closed_after_fence,
        );
        if ends.0 > self.session_pause_ends.0 {
            self.readings.push(format!(
                "H25 a session resumed: {} sessions of the gateway at t {t}",
                ends.0 - self.session_pause_ends.0
            ));
        }
        if ends.1 > self.session_pause_ends.1 {
            self.readings.push(format!(
                "H25 a session closed after its fence: {} sessions of the gateway at t {t}",
                ends.1 - self.session_pause_ends.1
            ));
        }
        self.session_pause_ends = ends;
    }

    /// The nodes that the orchestrator holds latched dead, of the shards, the spare and the gateway.
    fn latched_set(&mut self) -> BTreeSet<NodeId> {
        let nodes: BTreeSet<NodeId> = self
            .shards
            .keys()
            .copied()
            .chain([SPARE, GATEWAY])
            .collect();
        let runtime =
            world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        nodes
            .into_iter()
            .filter(|node| runtime.is_node_latched_dead(*node))
            .collect()
    }

    /// The trace of one tick (`VD_SWEEP_TRACE=1`): each thing's simulating shard, its place and velocity in the home axes,
    /// whether that shard holds the home realm, and its stick.
    fn trace_tick(&mut self) {
        let hull_at = self.hull_at();
        let mut line = format!("[trace] t {}", self.t);
        for i in 0..self.things.len() {
            // Level 3 traces an ended thing too, so its leftover copies show.
            if self.things[i].ended.is_some() & !self.trace_dots {
                continue;
            }
            let stick = self.things[i]
                .client
                .map(|c| self.clients[c].stick.0.load(Ordering::SeqCst));
            let read = self.where_is(i, hull_at);
            let requested = self.requested(i);
            line.push_str(&format!(" | {}: ", self.things[i].name));
            match read {
                Some(w) => line.push_str(&format!(
                    "{:?} at ({:.2}, {:.2}, {:.2}) r {:.2} v ({:.2}, {:.2}, {:.2}) home {} stick {stick:?} req {requested}",
                    w.node,
                    w.offset.x,
                    w.offset.y,
                    w.offset.z,
                    w.offset.length(),
                    w.vel.x,
                    w.vel.y,
                    w.vel.z,
                    w.in_home,
                )),
                None => line.push_str(&format!("no simulating shard; stick {stick:?} req {requested}")),
            }
            if self.trace_more {
                let (kind, entity) = (self.things[i].kind, self.things[i].entity);
                let key = match kind {
                    Kind::Player => Some(DirectoryKey::Entity(entity)),
                    Kind::Hull => Some(DirectoryKey::Ship(entity)),
                    Kind::Crate => None,
                };
                let head = key.and_then(|k| vd_tests::rigs::head_of(&mut self.topo, k));
                let mut holds = Vec::new();
                for node in self.live_shards() {
                    let hold = self.hold_on(node, kind, entity);
                    if hold.copy {
                        holds.push((node.0, hold.simulates));
                    }
                }
                line.push_str(&format!(
                    " head {:?} holds {holds:?}",
                    head.map(|h| (h.authority.node().0, h.fence.0, h.in_transfer.is_some()))
                ));
                // ★ A trace aid (found by the eighth run's lost crate; never a law): a crate's status in each live
                // shard's book, so a trace shows which step moves it.
                if kind == Kind::Crate {
                    let mut statuses = Vec::new();
                    for node in self.live_shards() {
                        let owned = world_of(&mut self.topo, node)
                            .resource::<vd_sim::stub::OwnedTransients>();
                        if let Some(t) = owned.0.get(&entity) {
                            statuses.push((node.0, format!("{:?}", t.status)));
                        }
                        if owned.still().get(&entity).is_some() {
                            statuses.push((node.0, "at rest".to_owned()));
                        }
                    }
                    line.push_str(&format!(" statuses {statuses:?}"));
                    // The loose-thing counters of each live shard that are not nought, so a trace shows
                    // which step removes a crate (a trace aid, never a law).
                    let mut counters = Vec::new();
                    for node in self.live_shards() {
                        let world = world_of(&mut self.topo, node);
                        let realm = world.resource::<vd_sim::stub::RealmAuthority>().0.is_some();
                        let st = world.resource::<vd_sim::stub::StubStats>();
                        let row = [
                            ("drop", st.transients_dropped),
                            ("lapse", st.realm_self_fenced_lapsed),
                            ("cancel", st.transients_departure_cancelled),
                            ("disc", st.transients_discarded_source_crash),
                            ("hand", st.transients_handed_off),
                            ("prom", st.transients_promoted),
                            ("emit", st.transients_emitted),
                            ("adopt", st.transients_adopted),
                            ("late", st.transient_late_copies_discarded),
                            ("nolease", st.transient_grant_no_lease),
                        ];
                        let row: Vec<String> = row
                            .iter()
                            .filter(|(_, v)| *v > 0)
                            .map(|(k, v)| format!("{k}{v}"))
                            .collect();
                        counters.push(format!(
                            "{}:{}{}",
                            node.0,
                            if realm { "R " } else { "- " },
                            row.join(" ")
                        ));
                    }
                    line.push_str(&format!(" counters {counters:?}"));
                }
                // The orchestrator's reaps of a retired shard's keys and its re-home ends, so a trace shows what ends a
                // hull's hand-over (a trace aid, never a law; read in its last process's memory while it is down).
                if kind == Kind::Hull {
                    let world = world_of(&mut self.topo, ORCH);
                    let reaped = world
                        .resource::<vd_node::rlm_runtime::RlmReconcilerRes>()
                        .retired_heads_reaped;
                    let runtime = world.resource::<vd_node::saga_runtime::SagaRuntimeRes>();
                    line.push_str(&format!(
                        " reaped {reaped} dest-dead {} src-dead {}",
                        runtime.dest_unreachable_resolutions(),
                        runtime.source_unreachable_resolutions()
                    ));
                }
                if self.trace_dots && kind == Kind::Player {
                    let mut slots = Vec::new();
                    for node in self.live_shards() {
                        let world = world_of(&mut self.topo, node);
                        for (session, dot) in world.resource::<vd_sim::stub::Dots>().0.iter() {
                            if dot.entity == entity {
                                let auth = match dot.authority {
                                    vd_sim::authority::Authority::Owned { fence } => {
                                        format!("O{}", fence.0)
                                    }
                                    vd_sim::authority::Authority::Ghost {
                                        source_fence, ..
                                    } => {
                                        format!("G{}", source_fence.0)
                                    }
                                    vd_sim::authority::Authority::Frozen { fence, .. } => {
                                        format!("F{}", fence.0)
                                    }
                                    vd_sim::authority::Authority::Paused { fence } => {
                                        format!("P{}", fence.0)
                                    }
                                };
                                slots.push(format!(
                                    "{}:s{}:{auth}:g{}i{}a{}w{}:seq{:?}",
                                    node.0,
                                    session.0,
                                    u8::from(dot.granted),
                                    u8::from(dot.input_active),
                                    u8::from(dot.adopting),
                                    u8::from(dot.walker.is_some()),
                                    dot.last_applied_seq
                                ));
                            }
                        }
                    }
                    line.push_str(&format!(" slots {slots:?}"));
                }
            }
        }
        if self.trace_more {
            line.push_str(&format!(" || sagas {:?}", saga_states(&mut self.topo)));
            let latched = self.latched_set();
            line.push_str(&format!(
                " || latched {latched:?} notices {}",
                self.fabric.stats().redial_notices
            ));
        }
        println!("{line}");
        if self.trace_more {
            for node in self.live_shards() {
                let stats = vd_tests::rigs::stats(&mut self.topo, node);
                let counts = [
                    stats.transient_arrivals_unplaceable,
                    stats.transient_items_already_here,
                    stats.transient_items_waited,
                    stats.transient_batches_kept,
                ];
                if self.trace_counts.insert(node, counts) != Some(counts) && counts != [0; 4] {
                    println!(
                        "[trace] t {} counts on {node:?}: unplaceable {}, already here {}, waited {}, kept {}",
                        self.t, counts[0], counts[1], counts[2], counts[3]
                    );
                }
                let drive = [
                    stats.child_drive_misrouted,
                    stats.child_drive_unattested,
                    stats.child_drive_stale,
                    stats.child_drive_uncapable,
                ];
                if self.trace_drive.insert(node, drive) != Some(drive) && drive != [0; 4] {
                    println!(
                        "[trace] t {} drive refusals on {node:?}: misrouted {}, unattested {}, stale {}, uncapable {} \
                         (received {}, sent {})",
                        self.t,
                        drive[0],
                        drive[1],
                        drive[2],
                        drive[3],
                        stats.child_drive_received,
                        stats.child_drive_sent
                    );
                }
            }
        }
    }

    /// Step at most `max` ticks until `cond` holds.
    fn step_until(&mut self, max: u64, mut cond: impl FnMut(&mut Sweep) -> bool) -> bool {
        for _ in 0..max {
            self.step();
            if cond(self) {
                return true;
            }
        }
        false
    }

    /// The shards that run now (not down).
    fn live_shards(&self) -> Vec<NodeId> {
        self.shards
            .keys()
            .copied()
            .filter(|node| !self.down.contains_key(node))
            .collect()
    }

    // ── The reads ────────────────────────────────────────────────────────────────────────────────────────────────────

    /// What `node` holds of `thing`.
    fn hold_on(&mut self, node: NodeId, kind: Kind, entity: EntityId) -> Hold {
        let own = self.shards[&node].realm;
        let world = world_of(&mut self.topo, node);
        match kind {
            Kind::Player => {
                let mut hold = Hold::default();
                let mut paused = None;
                for dot in world.resource::<vd_sim::stub::Dots>().0.values() {
                    if dot.entity == entity {
                        hold.copy = true;
                        hold.simulates |= dot.authority.simulates();
                        hold.held |= dot.authority.simulates();
                        if !matches!(dot.authority, vd_sim::authority::Authority::Ghost { .. }) {
                            hold.carries = true;
                            hold.fence = hold.fence.max(Some(dot.authority.fence()));
                        }
                        if matches!(dot.authority, vd_sim::authority::Authority::Paused { .. }) {
                            paused = Some(dot.pose.pos);
                            hold.held = true;
                        }
                    }
                }
                hold.simulates |= self.paused_moved(node, entity, paused);
                hold
            }
            Kind::Crate => {
                // ★ H25 (F8-3; stated before run 18; the step 1 plan's §3.92 item 3 (g)): a paused realm holds its
                // loose things and steps none of them, so a crate there is held and not simulated.
                let paused = world
                    .resource::<vd_sim::stub::pause::RealmPause>()
                    .is_paused();
                let owned = world.resource::<vd_sim::stub::OwnedTransients>();
                let moving = owned.0.get(&entity).map(|t| t.status);
                let still = owned.still().get(&entity).map(|t| t.status);
                let place = owned
                    .0
                    .get(&entity)
                    .or_else(|| owned.still().get(&entity))
                    .map(|t| t.pose.pos)
                    .filter(|_| paused);
                let stay = owned
                    .0
                    .get(&entity)
                    .or_else(|| owned.still().get(&entity))
                    .map(|t| t.stay);
                let statuses = [moving, still];
                let copy = moving.is_some() | still.is_some();
                let held = statuses.iter().flatten().any(|status| status.is_held());
                Hold {
                    copy,
                    simulates: (held & !paused) | self.paused_moved(node, entity, place),
                    carries: copy,
                    released: statuses.iter().flatten().any(|status| {
                        matches!(status, vd_sim::stub::TransientStatus::Departing { .. })
                    }),
                    fence: None,
                    held,
                    stay,
                    leaves_by: statuses
                        .iter()
                        .flatten()
                        .filter_map(|status| status.hand_over())
                        .find(|(tier, _)| *tier != vd_sim::stub::HandOverTier::Arriving)
                        .map(|(_, batch)| batch),
                }
            }
            Kind::Hull => {
                let hull = RealmId::Ship(entity);
                let region = world
                    .resource::<vd_sim::stub::RealmRegions>()
                    .direct_child(own, hull)
                    .is_some();
                let children = world.resource::<MovingChildren>();
                let copy = region | children.motion_of(hull).is_some();
                let paused = children.is_paused(hull);
                // ★ H40, A CORRECTION OF THE TOOL (F8-16c; found by hull seed 0x18eed00596; stated before the next run): a
                // realm that holds no lease holds no ship either. Its new process reads the ships of its file at its boot,
                // and it says nothing about them until its lease comes; then each ship's own head decides. So such a ship is
                // read as one of a paused realm: it counts where its place moves. Example: System 7's computer starts again
                // while its cables are cut, and its file still names a ship that the galaxy took five ticks before.
                let leased = world.resource::<vd_sim::stub::RealmAuthority>().0.is_some();
                let place = children
                    .motion_of(hull)
                    .map(|m| m.place())
                    .filter(|_| paused | !leased);
                // ★ H25 (F8-3): a paused hull is held at its lease and not stepped. ★ H26: unless its place moves.
                let stepped = copy & !children.is_held(hull) & !paused;
                Hold {
                    copy,
                    simulates: (stepped & leased) | self.paused_moved(node, entity, place),
                    carries: copy,
                    released: false,
                    held: stepped | paused,
                    ..Hold::default()
                }
            }
        }
    }

    /// ★ H26 (F8-3; stated before the controls): whether a paused copy moved since its last read. `place` is the
    /// copy's place while it is paused, else `None` (the record then goes). **Example.** The galaxy pauses with a ship
    /// in it; if a defect stepped the ship anyway, its place changes between two reads, and the census counts it as
    /// simulating (a second holder where System 7 lands the ship again).
    fn paused_moved(&mut self, node: NodeId, entity: EntityId, place: Option<LatticePos>) -> bool {
        match place {
            Some(place) => self
                .paused_places
                .insert((node, entity), place)
                .is_some_and(|before| before != place),
            None => {
                self.paused_places.remove(&(node, entity));
                false
            }
        }
    }

    /// ★ H43: THE ORCHESTRATOR'S LIVE HAND-OVERS, each with its subject and its state, in two parts: the hand-overs that bring a
    /// thing from one shard to another, and THE MARKS: the standing re-homes of players that the reaper took for lost (their
    /// numbers begin with 0x37, `rehome_transfer_id`). A mark carries nothing: no thing's bytes are in it (P7).
    fn sagas(&mut self) -> [Vec<(DirectoryKey, String)>; 2] {
        let runtime =
            world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        // The two lists walk the same sagas in the same order (the orchestrator's map by transfer).
        let all = runtime.views().into_iter().zip(runtime.active_transfers());
        let (marks, open): (Vec<_>, Vec<_>) = all.partition(|(view, _)| is_mark(&view.transfer));
        [open, marks].map(|part| {
            let named = part
                .into_iter()
                .map(|(view, party)| (party.subject, view.state));
            named.collect()
        })
    }

    /// The states of the live hand-overs, with no mark (H43).
    fn open_states(&mut self) -> Vec<String> {
        let [open, _] = self.sagas();
        open.into_iter().map(|(_, state)| state).collect()
    }

    /// ★ H43, THE LAW OF A MARK, read at T + B_end and at the count: the orchestrator cannot tell a dead computer from one whose
    /// cable is out, so it marks the players of both. Behind the last fault a mark stands only for a player that is lost: no
    /// living thing of the sweep has it, and its record names a computer that went down.
    ///
    /// **Example.** System 7's computer burned, and the two players who stood there are lost (P7): their marks stand. The
    /// galaxy's cable was out for twelve seconds: no mark of a player of the galaxy stands.
    fn marks_stand_for_the_lost(&mut self, law: &'static str) {
        let t = self.t;
        let [_, marks] = self.sagas();
        for (subject, state) in marks {
            let record = vd_tests::rigs::head_of(&mut self.topo, subject);
            let went_down =
                record.is_some_and(|r| self.went_down.contains_key(&r.authority.node()));
            let living = self.things.iter().find(|thing| {
                thing.ended.is_none() & (DirectoryKey::Entity(thing.entity) == subject)
            });
            let living = living.map(|thing| thing.name.clone());
            if living.is_none() & went_down {
                self.accounted.push(format!(
                    "H43, the mark of a lost player at tick {t}: {subject:?}, whose record {record:?} names a computer that \
                     went down (P7, D-37's Slice 4)"
                ));
            } else {
                self.reds.push(Red {
                    law,
                    text: format!(
                        "a mark stands at tick {t} for a player that is not lost: {subject:?} ({living:?}), its record \
                         {record:?}: {state}"
                    ),
                });
            }
        }
    }

    /// The subjects that the orchestrator's live hand-overs name (★ H43: a mark names nothing here).
    fn hand_over_subjects(&mut self) -> BTreeSet<DirectoryKey> {
        let [open, _] = self.sagas();
        open.into_iter().map(|(subject, _)| subject).collect()
    }

    /// Whether a live hand-over names `thing`.
    fn named_by_hand_over(&mut self, i: usize) -> bool {
        let entity = self.things[i].entity;
        let keys = self.hand_over_subjects();
        let session = self.things[i]
            .client
            .and_then(|c| self.clients[c].session)
            .filter(|_| self.things[i].kind == Kind::Player);
        keys.contains(&DirectoryKey::Entity(entity))
            | keys.contains(&DirectoryKey::Ship(entity))
            | session.is_some_and(|s| keys.contains(&DirectoryKey::Session(s)))
    }

    /// The origin of `frame` in the home realm's centred axes (the rigs' frames do not turn against each other).
    fn origin_of(&self, frame: FrameRef, hull_at: DVec3) -> DVec3 {
        match self.rig {
            Rig::Hull => match frame {
                FrameRef::SystemSpace { system_seed: 8 } => SYSTEM_8_CENTRE_M,
                FrameRef::ShipLocal { .. } => hull_at,
                _ => DVec3::ZERO,
            },
            Rig::Planet => match frame {
                FrameRef::PlanetCentered { .. } => DVec3::ZERO,
                _ => -PLANET_AT_M,
            },
        }
    }

    /// Where the hull is now (its place in the home axes), for a crate aboard it; the berth where nobody holds it.
    /// ★ (aaa)'s Ghost (the seam that left): the copy of `entity` on `node` when it is a Ghost that adopts nothing,
    /// farther than the seam's reach from every seam, as its authority's text and its distance; `None` otherwise.
    fn aaa_ghost(
        &mut self,
        node: NodeId,
        entity: EntityId,
        simulates: bool,
        hull_at: DVec3,
        radius: f64,
    ) -> Option<String> {
        if simulates {
            return None;
        }
        let ghost = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .find(|d| d.entity == entity)
            .map(|d| (d.pose, d.adopting, format!("{:?}", d.authority)))?;
        let (pose, adopting, authority) = ghost;
        let at = self.origin_of(pose.frame, hull_at) + metres(&pose);
        let from_home = (at.length() - radius).abs();
        let from_hull = if self.rig == Rig::Hull {
            ((at - hull_at).length() - HULL_SHELL_M).abs()
        } else {
            f64::INFINITY
        };
        let from_seam = from_home.min(from_hull);
        (authority.starts_with("Ghost") & !adopting & (from_seam > SEAM_COPY_REACH_M))
            .then(|| format!("{authority}, {from_seam:.1} m from the seam"))
    }

    /// ★ H13, N1's second form (stated before the sixth run; §3.88): the slot on `node` of another session that holds the
    /// id of player `i`. A shard that started again minted the id again for a new login, and the directory's record of the
    /// older player holds the id, so the login is never granted: its slot stays with the older player's id. The text.
    fn foreign_slot(&mut self, i: usize, node: NodeId) -> Option<String> {
        let (entity, own) = (self.things[i].entity, self.things[i].session?);
        let world = world_of(&mut self.topo, node);
        world
            .resource::<vd_sim::stub::Dots>()
            .0
            .iter()
            .find(|(session, dot)| (dot.entity == entity) & (**session != own))
            .map(|(session, dot)| {
                format!(
                    "the slot of session {} holds its id: {:?}, granted {}",
                    session.0, dot.authority, dot.granted
                )
            })
    }

    /// ★ N2's signature (§3.88; WIDENED by H12 after the fourth run, stated before the fifth run): the copy of thing `i`
    /// on `node` is a Ghost that does not simulate and adopts nothing, and the shard that owned the thing at the Ghost's
    /// source fence went down after it owned the thing there. The registration of the Ghost lived in that shard's memory,
    /// so no band exit ends it any more: the thing lost by (cc), re-homed, or ended later. The Ghost's text.
    fn ghost_text(&mut self, i: usize, node: NodeId, simulates: bool) -> Option<String> {
        if simulates {
            return None;
        }
        let entity = self.things[i].entity;
        let world = world_of(&mut self.topo, node);
        let (held, adopting) = world
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .find(|d| d.entity == entity)
            .map(|d| (d.authority, d.adopting))?;
        let source = match held {
            vd_sim::authority::Authority::Ghost { source_fence, .. } => source_fence,
            _ => return None,
        };
        if adopting {
            return None;
        }
        // ★ H30 (F8-7; the step 1 plan's §3.107 item 3 (d); stated before run 34): a copy that a live shard which
        // simulates the thing registered at the copy's own fence is no stale picture. That shard's band ends it: the
        // registrar's new life took the thing again at the same fence and registered the copy again (N2's form 3).
        if self.registered_by_a_live_holder(entity, node, source) {
            return None;
        }
        let authority = format!("{held:?}");
        let (owner, since) = *self.things[i].owners.get(&source.0)?;
        let down = self
            .went_down
            .get(&owner)?
            .iter()
            .copied()
            .find(|t| *t >= since)?;
        Some(format!(
            "{authority}; its source {owner:?}, the owner at {source:?} from tick {since}, went down at tick {down}"
        ))
    }

    /// ★ H30 (F8-7; the step 1 plan's §3.107 item 3 (d)): whether a live shard that simulates `entity` holds the
    /// registration of its copy on `node` at `fence`, so that its band ends that copy. **Example.** System 7's shard
    /// crashes and comes back, takes the walker again at fence 9 and registers the galaxy's copy at fence 9 again; the
    /// galaxy's copy is the walker's lawful picture at the seam.
    fn registered_by_a_live_holder(
        &mut self,
        entity: EntityId,
        node: NodeId,
        fence: Fence,
    ) -> bool {
        self.live_shards().into_iter().any(|holder| {
            let world = world_of(&mut self.topo, holder);
            let simulates = world
                .resource::<vd_sim::stub::Dots>()
                .0
                .values()
                .any(|d| (d.entity == entity) & d.authority.simulates());
            let registered = world
                .resource::<vd_sim::stub::GhostColliderRegistration>()
                .get(entity, node)
                .is_some_and(|neighbor| neighbor.fence == fence);
            simulates & registered
        })
    }

    fn hull_at(&mut self) -> DVec3 {
        if self.rig != Rig::Hull {
            return DVec3::ZERO;
        }
        let i = self
            .things
            .iter()
            .position(|t| t.kind == Kind::Hull)
            .expect("the hull rig follows its hull");
        // While no shard simulates the hull (its hand-over's window), its last place read stands.
        if let Some(w) = self.where_is(i, DVec3::ZERO) {
            self.hull_last = w.offset;
        }
        self.hull_last
    }

    /// Where thing `i` is: read on the live shard that simulates it.
    fn where_is(&mut self, i: usize, hull_at: DVec3) -> Option<Where> {
        let (kind, entity) = (self.things[i].kind, self.things[i].entity);
        let (home, _) = self.home();
        for node in self.live_shards() {
            if !self.hold_on(node, kind, entity).simulates {
                continue;
            }
            let realm = self.shards[&node].realm;
            let world = world_of(&mut self.topo, node);
            let read = match kind {
                Kind::Player => world
                    .resource::<vd_sim::stub::Dots>()
                    .0
                    .values()
                    .find(|d| (d.entity == entity) & d.authority.simulates())
                    .map(|d| (d.pose.frame, metres(&d.pose), d.pose.vel)),
                Kind::Crate => {
                    let owned = world.resource::<vd_sim::stub::OwnedTransients>();
                    owned
                        .0
                        .get(&entity)
                        .or_else(|| owned.still().get(&entity))
                        .map(|t| (t.pose.frame, metres(&t.pose), t.pose.vel))
                }
                Kind::Hull => {
                    let hull = RealmId::Ship(entity);
                    let motion = world.resource::<MovingChildren>().motion_of(hull);
                    let frame = frame_of(realm);
                    motion
                        .map(|m| (frame, m.metres(), m.vel_mps()))
                        .or_else(|| {
                            world
                                .resource::<vd_sim::stub::RealmRegions>()
                                .direct_child(realm, hull)
                                .map(|r| {
                                    let place = r.center.in_parents_frame();
                                    (
                                        frame,
                                        place.delta_m(LatticePos::ORIGIN, frame.tier()),
                                        DVec3::ZERO,
                                    )
                                })
                        })
                }
            };
            if let Some((frame, at, vel)) = read {
                return Some(Where {
                    node,
                    offset: self.origin_of(frame, hull_at) + at,
                    vel,
                    in_home: realm == home,
                });
            }
        }
        None
    }

    /// Whether a live shard's crossing latch names thing `i` (its request is in flight).
    fn requested(&mut self, i: usize) -> bool {
        let entity = self.things[i].entity;
        self.live_shards().into_iter().any(|node| {
            world_of(&mut self.topo, node)
                .resource::<vd_sim::stub::RequestInFlight>()
                .0
                .contains_key(&entity)
        })
    }

    /// The thing that client `c`'s stick moves: its player, or the hull for a pilot.
    fn driven_by(&self, c: usize) -> Option<usize> {
        let kind = match self.clients[c].role {
            Role::Walker => Kind::Player,
            Role::Pilot => Kind::Hull,
        };
        self.things
            .iter()
            .position(|t| (t.client == Some(c)) & (t.kind == kind) & t.ended.is_none())
    }

    // ── The motion ───────────────────────────────────────────────────────────────────────────────────────────────────

    /// ★ EACH STICK FOR THIS TICK. A walker pushes by its move. A pilot holds its move's cruise along its hull's nose by
    /// the stick (full, nought or back), as a person at the keys holds a speed. In the settle a walker lets go, and a pilot
    /// brakes its hull to a stop by the stick.
    /// ★ H10: the newest input that the slot which simulates `entity` on `node` has applied.
    fn applied_seq(&mut self, node: NodeId, entity: EntityId) -> Option<u64> {
        let world = world_of(&mut self.topo, node);
        world
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .find(|dot| (dot.entity == entity) & dot.authority.simulates())
            .and_then(|dot| dot.last_applied_seq)
    }

    fn drive(&mut self, settling: bool) {
        let hull_at = self.hull_at();
        for c in 0..self.clients.len() {
            if self.clients[c].out || self.clients[c].player.is_none() {
                self.clients[c].stick.set(0);
                continue;
            }
            let Some(i) = self.driven_by(c) else {
                self.clients[c].stick.set(0);
                continue;
            };
            let Some(w) = self.where_is(i, hull_at) else {
                continue; // in a hand-over: the stick stays as it was, as a person's hand would
            };
            let requested = self.requested(i);
            // ★ THE STICK'S DIRECTION IN THE WORLD, learned from the walker's velocity once its stick has held one value
            // for longer than the input's delay (the velocity read now answers a stick of some ticks before).
            let value = self.clients[c].stick.0.load(Ordering::SeqCst);
            if value != self.clients[c].held_value {
                let node = self.clients[c].node;
                let sent = client_at(&mut self.topo, node)
                    .and_then(|client| client.inspect().sent_inputs.last().map(|(_, seq)| *seq))
                    .unwrap_or(0);
                self.clients[c].held_value = value;
                self.clients[c].held_since = self.steps;
                self.clients[c].held_seq = sent + 1;
                self.clients[c].applied_for = None;
            }
            // ★ H10: the velocity answers the held stick only once the slot that drives the walker has applied an input
            // that carries it: a cut between the gateway and the walker's shard holds the inputs, and the walker moves by
            // an older input meanwhile (planet seed 0x4eed00051 learned a reversed direction from it).
            // ★ H45 (found by hull seed 0x1ceed005c9; stated before the next run; F8-16c, ruling PH83): and only the ticks
            // that the walker's computer STEPPED count. A computer that hears no clock stands still: it applies each input, and
            // no step answers it, so the walker keeps its old velocity in its pose, and the tool learned a reversed direction.
            let entity = self.things[i].entity;
            let clock = (w.node, now_on(&mut self.topo, w.node).0);
            let clock_was = self.clients[c].clock_was.replace(clock);
            let has_stepped = clock_was.is_none_or(|was| (was.0 != clock.0) | (was.1 < clock.1));
            if self.clients[c].applied_for.is_some() {
                let stepped = u64::from(has_stepped);
                self.clients[c].applied_for = self.clients[c].applied_for.map(|n| n + stepped);
            } else if (self.clients[c].role == Role::Walker)
                && self.applied_seq(w.node, entity) >= Some(self.clients[c].held_seq)
            {
                self.clients[c].applied_for = Some(0);
            }
            if (self.clients[c].role == Role::Walker)
                & (value != 0)
                & self.clients[c]
                    .applied_for
                    .is_some_and(|ticks| ticks >= LEARN_AFTER_TICKS)
                & (w.vel.length() > 0.5)
            {
                self.things[i].axis_dir = w.vel.normalize() * f64::from(value.signum());
            }
            let f = self.things[i].axis_dir;
            let out = if w.offset.dot(f) < 0.0 { -1.0 } else { 1.0 };
            let t = self.t;
            match self.clients[c].role {
                Role::Walker => {
                    let push = if settling {
                        0.0
                    } else {
                        self.clients[c].motion.push(t, w.in_home, out, requested)
                    };
                    #[allow(clippy::cast_possible_truncation)]
                    self.clients[c].stick.set(push as i32);
                }
                Role::Pilot => {
                    let target = if settling {
                        0.0
                    } else {
                        let push = self.clients[c].motion.push(t, w.in_home, out, requested);
                        push * self.clients[c].motion.cruise(t)
                    };
                    let stick = self.pilot_stick(c, target - w.vel.dot(f));
                    self.clients[c].stick.set(stick);
                }
            }
        }
    }

    /// ★ THE PILOT AT THE KEYS: it pushes for as many ticks as the change of speed `error` needs at the hull's engine
    /// (its stated push × the tick), then lets go and waits to see the change before it decides again (the input's delay
    /// from its client to the hull's parent is some ticks). So the hull reaches each speed without swinging round it.
    fn pilot_stick(&mut self, c: usize, error: f64) -> i32 {
        let client = &mut self.clients[c];
        if self.steps < client.pulse_end {
            return client.pulse_stick;
        }
        if self.steps < client.look_at {
            return 0;
        }
        if error.abs() <= PILOT_DEAD_MPS {
            return 0;
        }
        let per_tick = HULL_PUSH_MPS2 * TICK_S;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ticks = ((error.abs() / per_tick).round() as u64).clamp(1, PILOT_MOST_PULSE_TICKS);
        client.pulse_stick = if error > 0.0 { 1 } else { -1 };
        client.pulse_end = self.steps + ticks;
        client.look_at = client.pulse_end + PILOT_SEE_TICKS;
        client.pulse_stick
    }

    // ── The crate and the walls ──────────────────────────────────────────────────────────────────────────────────────

    /// Seed the crate at the motion's start, on a line through the home realm's seam.
    fn seed_crate(&mut self) {
        let mut draw = Draw::new(self.seed, CRATE_STREAM);
        let (node, realm, frame, start, aim, speed) = match self.rig {
            Rig::Hull => {
                let start = draw.direction() * draw.between(70.0, 110.0);
                let aim = draw.direction() * draw.between(0.0, 40.0);
                (
                    GALAXY,
                    galaxy(),
                    frame_of(galaxy()),
                    start,
                    aim,
                    draw.between(3.0, 8.0),
                )
            }
            Rig::Planet => {
                let start = draw.direction() * draw.between(25.0, 45.0);
                let aim = draw.direction() * draw.between(0.0, 12.0);
                (
                    DEST,
                    SYSTEM,
                    frame_of(SYSTEM),
                    start,
                    aim,
                    draw.between(1.5, 6.0),
                )
            }
        };
        let entity = EntityId::pack(
            EntityKind::Debris,
            u32::try_from(node.0).expect("the node id fits"),
            0x5EE0,
            0,
        );
        let place = match self.rig {
            Rig::Hull => start,
            Rig::Planet => PLANET_AT_M + start,
        };
        let vel = (aim - start).normalize() * speed;
        seed_loose(&mut self.topo, node, realm, entity, frame, place, vel);
        self.things.push(Thing::new(
            "the crate".to_owned(),
            entity,
            Kind::Crate,
            None,
            DVec3::ZERO,
        ));
    }

    /// The thing `i`'s settled copy, if exactly one live shard holds it, it simulates it, and no hand-over holds it: the
    /// shard.
    fn settled_on(&mut self, i: usize) -> Option<NodeId> {
        let (kind, entity) = (self.things[i].kind, self.things[i].entity);
        let holders: Vec<(NodeId, Hold)> = self
            .live_shards()
            .into_iter()
            .map(|node| (node, self.hold_on(node, kind, entity)))
            .filter(|(_, h)| h.copy)
            .collect();
        if (holders.len() != 1) || !holders[0].1.simulates || self.named_by_hand_over(i) {
            return None;
        }
        let node = holders[0].0;
        let free = match kind {
            Kind::Crate => world_of(&mut self.topo, node)
                .resource::<vd_sim::stub::OwnedTransients>()
                .0
                .get(&entity)
                .is_some_and(|t| {
                    t.status == vd_sim::stub::TransientStatus::Held { outbound: None }
                }),
            Kind::Hull => !self.requested(i),
            Kind::Player => true,
        };
        free.then_some(node)
    }

    /// ★ THE WALLS (a fixture, as the matrix's G-RETIRED turns its crate): an outward crate past its wall turns round. In the
    /// settle the crate, and a hull with nobody at its stick, stop where they are clear of every seam.
    fn walls(&mut self, settling: bool) {
        let hull_at = self.hull_at();
        let (_, radius) = self.home();
        for i in 0..self.things.len() {
            if self.things[i].ended.is_some() {
                continue;
            }
            let kind = self.things[i].kind;
            let uncontrolled_hull = (kind == Kind::Hull)
                && self.things[i]
                    .client
                    .is_none_or(|c| self.clients[c].out || self.clients[c].role != Role::Pilot);
            if (kind != Kind::Crate) & !uncontrolled_hull {
                continue;
            }
            let Some(w) = self.where_is(i, hull_at) else {
                continue;
            };
            if w.vel.length() < 1.0e-9 {
                continue;
            }
            let clear = ((w.offset.length() - radius).abs() >= STOP_CLEAR_M)
                & ((self.rig != Rig::Hull)
                    || (kind == Kind::Hull)
                    || ((w.offset - hull_at).length() >= HULL_SHELL_M + STOP_CLEAR_M));
            let wall = match self.rig {
                Rig::Hull => CRATE_WALL_HULL_RIG_M,
                Rig::Planet => CRATE_WALL_PLANET_RIG_M,
            };
            let turn = (kind == Kind::Crate)
                & !settling
                & (w.offset.length() > wall)
                & (w.offset.dot(w.vel) > 0.0)
                & (w.node != self.hull_node);
            let stop = (settling | uncontrolled_hull) & clear;
            if !(turn | stop) {
                continue;
            }
            let Some(node) = self.settled_on(i) else {
                continue;
            };
            let entity = self.things[i].entity;
            match kind {
                Kind::Crate => {
                    let world = world_of(&mut self.topo, node);
                    let mut owned = world.resource_mut::<vd_sim::stub::OwnedTransients>();
                    if let Some(mut copy) = owned.0.remove(&entity) {
                        copy.pose.vel = if stop { DVec3::ZERO } else { -copy.pose.vel };
                        owned.0.insert(entity, copy);
                    }
                }
                Kind::Hull => {
                    let now = now_on(&mut self.topo, node);
                    let hull = RealmId::Ship(entity);
                    let world = world_of(&mut self.topo, node);
                    let mut children = world.resource_mut::<MovingChildren>();
                    if let Some(m) = children.motion_of(hull) {
                        let still = AuthoredMotion::new(
                            m.place(),
                            DVec3::ZERO,
                            m.orient(),
                            DVec3::ZERO,
                            m.tier(),
                        );
                        children.adopt(hull, still, now);
                    }
                }
                Kind::Player => {}
            }
        }
    }

    // ── The tape ─────────────────────────────────────────────────────────────────────────────────────────────────────

    /// Apply the faults of `tape` that start or end at this tick: the ends first.
    fn apply(&mut self, tape: &[Fault]) {
        let t = self.t;
        // ★ H16: an F-f fault starts nothing at its own tick; the faults that it fired start at theirs.
        let mut faults: Vec<Fault> = tape
            .iter()
            .copied()
            .filter(|fault| fault.class() != 'f')
            .collect();
        faults.extend(self.fired.iter().copied());
        for fault in &faults {
            if fault.end() == t {
                self.end_of(*fault);
            }
        }
        for fault in &faults {
            if fault.at() == t {
                self.last_fault = Some((t, *fault));
                self.start_of(*fault);
            }
        }
        let due: Vec<(u64, usize, Role)> = self
            .logins
            .iter()
            .copied()
            .filter(|(at, _, _)| *at == t)
            .collect();
        self.logins.retain(|(at, _, _)| *at != t);
        for (_, slot, role) in due {
            self.log_in(slot, role);
        }
    }

    fn start_of(&mut self, fault: Fault) {
        match fault {
            Fault::Cut { a, b, .. } => {
                let key = (a.min(b), a.max(b));
                let count = self.cuts.entry(key).or_insert(0);
                *count += 1;
                if *count == 1 {
                    hold_link(&self.fabric, a, b, true);
                    hold_link(&self.fabric, b, a, true);
                }
            }
            Fault::Crash { node, .. } => {
                if self.down.contains_key(&node) || !self.shards.contains_key(&node) {
                    self.readings
                        .push(format!("{fault:?} skipped: the shard is down or gone"));
                    return;
                }
                self.account(node, "F-b");
                self.fabric.crash(node);
                self.down.insert(node, Down::Crashed);
                self.went_down.entry(node).or_default().push(self.t);
                self.shard_counts.remove(&node);
            }
            Fault::Death { node, .. } => {
                if self.spare_used
                    || self.down.contains_key(&node)
                    || !self.shards.contains_key(&node)
                {
                    self.readings.push(format!(
                        "{fault:?} skipped: the spare is used, or the shard is down"
                    ));
                    return;
                }
                self.account(node, "F-c");
                self.fabric.kill(node);
                self.down.insert(node, Down::Dead);
                self.went_down.entry(node).or_default().push(self.t);
                self.shard_counts.remove(&node);
                self.spare_used = true;
            }
            Fault::OrchCrash { .. } => {
                if self.down.contains_key(&ORCH) {
                    return;
                }
                self.fabric.crash(ORCH);
                self.down.insert(ORCH, Down::Crashed);
            }
            Fault::Relog { slot, ticks, .. } => {
                let Some(c) = self.clients.iter().position(|c| (c.slot == slot) & !c.out) else {
                    self.readings
                        .push(format!("{fault:?} skipped: no client of the slot is in"));
                    return;
                };
                let role = self.log_out(c, "F-e: a log-out");
                let _ = role;
                self.logins.push((self.t + ticks, slot, Role::Walker));
            }
            // ★ H16: an F-f fault starts its faults from `watch_steps`, never here.
            Fault::AtStep { .. } => {}
            // ★ H33.
            Fault::Hang { node, ticks, .. } => {
                let is_there = (node == ORCH) | (node == GATEWAY) | self.shards.contains_key(&node);
                if self.down.contains_key(&node) | !is_there {
                    self.readings
                        .push(format!("{fault:?} skipped: the computer is down or gone"));
                    return;
                }
                self.topo
                    .hang(node, u32::try_from(ticks).expect("a short hang"));
            }
        }
    }

    fn end_of(&mut self, fault: Fault) {
        match fault {
            Fault::Cut { a, b, .. } => {
                let key = (a.min(b), a.max(b));
                if let Some(count) = self.cuts.get_mut(&key) {
                    *count -= 1;
                    if *count == 0 {
                        self.cuts.remove(&key);
                        hold_link(&self.fabric, a, b, false);
                        hold_link(&self.fabric, b, a, false);
                    }
                }
            }
            Fault::Crash { node, .. } => {
                if self.down.get(&node) == Some(&Down::Crashed) {
                    self.restart(node);
                }
            }
            Fault::Death { node, .. } => {
                if self.down.get(&node) == Some(&Down::Dead) && !self.shards.contains_key(&SPARE) {
                    self.launches = Some(node);
                }
            }
            Fault::OrchCrash { .. } => {
                if self.down.get(&ORCH) == Some(&Down::Crashed) {
                    rebuild_orchestrator_as_d3(
                        &mut self.topo,
                        &self.fabric,
                        self.store.clone(),
                        self.clock_peers.clone(),
                        &self.roster,
                        Some(self.net.d3()),
                    );
                    self.down.remove(&ORCH);
                    // A new process counts from nought.
                    self.orch_counts = self.resolutions();
                }
            }
            Fault::Relog { .. } | Fault::AtStep { .. } | Fault::Hang { .. } => {}
        }
    }

    /// ★ H16, THE FAULTS AT A HAND-OVER'S STEP (stated before its first run; §3.88): the steps that the orchestrator's live
    /// hand-overs entered in this tick's step, and the F-f faults of the tape that they fire. An F-f fires on the first
    /// hand-over that enters its step at or after its tick: its nodes are that hand-over's source and destination as the
    /// orchestrator holds them, and its client the one whose stick moves the thing that the hand-over names. Its faults
    /// start before the next step, so a message that this step sent is still on its lane. An F-f that no step reaches
    /// within [`AT_STEP_ARM_TICKS`] does not fire (a reading). The orchestrator's world is read in its last process's
    /// memory while it is down, where no step changes.
    fn watch_steps(&mut self, tape: &[Fault]) {
        let (views, parties) = {
            let runtime =
                world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
            (runtime.views(), runtime.active_transfers())
        };
        let mut seen = BTreeMap::new();
        let mut entered = Vec::new();
        // The two lists walk the same sagas in the same order (the orchestrator's map by transfer).
        let hand_overs = views.iter().zip(parties);
        // ★ H43: a mark is no hand-over, so no fault starts at it.
        for (view, party) in hand_overs.filter(|(view, _)| !is_mark(&view.transfer)) {
            let step: String = view
                .state
                .chars()
                .take_while(char::is_ascii_alphanumeric)
                .collect();
            if self.steps_seen.get(&view.transfer) != Some(&step) {
                entered.push((step.clone(), view.transfer.clone(), party));
            }
            seen.insert(view.transfer.clone(), step);
        }
        self.steps_seen = seen;
        for (k, fault) in tape.iter().enumerate() {
            let Fault::AtStep { step, after, what } = *fault else {
                continue;
            };
            if (self.t < after) | self.at_step_done.contains(&k) {
                continue;
            }
            if self.t >= after + AT_STEP_ARM_TICKS {
                self.at_step_done.insert(k);
                self.readings.push(format!(
                    "F-f did not fire: {fault:?}: no hand-over entered {step} within {AT_STEP_ARM_TICKS} ticks"
                ));
                continue;
            }
            let Some((_, transfer, party)) = entered.iter().find(|(s, _, _)| s.as_str() == step)
            else {
                continue;
            };
            let faults = self.at_step_faults(what, *party, self.t + 1);
            self.readings.push(format!(
                "F-f fired at tick {}: {fault:?} on the hand-over {transfer} of {:?} from {:?} to {:?}: {faults:?}",
                self.t, party.subject, party.source, party.dest
            ));
            self.fired.extend(faults);
            self.at_step_done.insert(k);
        }
    }

    /// ★ H16: the faults of the cell `what` on the hand-over whose parties are `party`, from the tick `at`.
    fn at_step_faults(
        &self,
        what: AtStep,
        party: vd_node::saga_runtime::ActiveTransfer,
        at: u64,
    ) -> Vec<Fault> {
        let node = |p: Party| match p {
            Party::Source => party.source,
            Party::Dest => party.dest,
        };
        let other = |p: Party| match p {
            Party::Source => party.dest,
            Party::Dest => party.source,
        };
        let cut = |a: NodeId, b: NodeId, ticks: u64| Fault::Cut { a, b, at, ticks };
        match what {
            AtStep::CutFromOrch { party: p, ticks } => vec![cut(node(p), ORCH, ticks)],
            AtStep::CutFromGateway { party: p, ticks } => vec![cut(node(p), GATEWAY, ticks)],
            AtStep::Isolate { party: p, ticks } => {
                let mut faults = vec![cut(node(p), ORCH, ticks), cut(node(p), GATEWAY, ticks)];
                if other(p) != node(p) {
                    faults.push(cut(node(p), other(p), ticks));
                }
                faults
            }
            AtStep::CutBetween { ticks } => {
                if party.source == party.dest {
                    Vec::new()
                } else {
                    vec![cut(party.source, party.dest, ticks)]
                }
            }
            AtStep::Crash { party: p, ticks } => vec![Fault::Crash {
                node: node(p),
                at,
                ticks,
            }],
            AtStep::Death { party: p } => vec![Fault::Death { node: node(p), at }],
            AtStep::Relog { ticks } => self
                .slot_of(party.subject)
                .map(|slot| Fault::Relog { slot, at, ticks })
                .into_iter()
                .collect(),
            AtStep::OrchCrash { ticks } => vec![Fault::OrchCrash { at, ticks }],
        }
    }

    /// ★ H16: the slot of the client whose stick moves the thing that `subject` names, while that client is in. A loose
    /// thing has no client, and a thing whose client logged out has none either.
    fn slot_of(&self, subject: DirectoryKey) -> Option<usize> {
        let entity = match subject {
            DirectoryKey::Entity(entity) | DirectoryKey::Ship(entity) => entity,
            _ => return None,
        };
        let thing = self
            .things
            .iter()
            .find(|thing| (thing.entity == entity) & thing.ended.is_none())?;
        let c = thing.client?;
        (!self.clients[c].out).then_some(self.clients[c].slot)
    }

    /// ★ THE ACCOUNTED LOSSES at the crash or death of `node` (decided before the fault applies): a thing whose copies are
    /// only at `node`, and that no hand-over names, had its bytes only in that process's memory (P7, (cc)), unless its row
    /// is in the node's file (a hull's berth row): then L2 waits for the node's return. A logged-out player's client logs in
    /// again as a new player (B145).
    fn account(&mut self, node: NodeId, why: &str) {
        for i in 0..self.things.len() {
            if self.things[i].ended.is_some() {
                continue;
            }
            let (kind, entity) = (self.things[i].kind, self.things[i].entity);
            // ★ H1, CORRECTED after the first run (the step 1 plan's §3.88; stated before the second run): only a
            // simulating copy carries a thing. A Ghost elsewhere (a source's retained copy, or (aaa)'s seam that left)
            // is a picture, and no rule brings a thing back from it; a copy in a hand-over is the hand-over's.
            // ★ H6, CORRECTED after the third run (stated before the fourth run): a copy that CARRIES the thing (`Hold`)
            // in place of a simulating one, so a frozen source's copy counts and a Ghost does not.
            // ★ H8 (stated before the fifth run): where the crashed shard simulates the thing (its promote took the
            // newest state), a released copy elsewhere is an older picture and carries nothing.
            // ★ H37, A CORRECTION OF THE TOOL (F8-16; found by planet seed 0x16eed002c0; stated before the next run): nor
            // does a player's copy at an older fence. A source that is cut off keeps its paused copy until the order to
            // demote comes. Example: a player flew from System 7 into the galaxy while System 7 was cut off, and the galaxy's
            // computer crashed 45 ticks later. The player is lost with it (P7, (cc)), although System 7 still held the
            // player as they had left.
            // ★ H39, A CORRECTION OF THE TOOL (F8-16c; found by planet seed 0x15eed0001b; stated before the next run): the
            // crashed shard has the newest state also where its realm is paused and nothing steps there. Example: a crate
            // flew into System 7, whose computer took it. The orchestrator hung for three seconds, so System 7 paused, and
            // then its computer died. The crate is lost with it (P7, (cc)), although the planet still held the crate as it
            // had left.
            let here = self.hold_on(node, kind, entity);
            let newest_here = here.simulates | here.held;
            let mut at_node = false;
            let mut elsewhere = false;
            for other in self.live_shards() {
                let hold = self.hold_on(other, kind, entity);
                if other == node {
                    at_node |= hold.carries;
                } else {
                    elsewhere |= hold.carries & !(hold.is_older_than(&here) & newest_here);
                }
            }
            if !at_node || elsewhere {
                continue;
            }
            // ★ H17 (found by hull seed 0x5eed00046; stated before the ninth run; §3.88): a hull whose berth row is in
            // the crashed holder's file waits for the holder's return, whether or not a hand-over names it (the file
            // brings it back, and F1b's settle at the head decides which copy stays).
            let in_file = (kind == Kind::Hull)
                & (why == "F-b")
                & self
                    .files
                    .get(&node)
                    .is_some_and(|f| f.get(&berth_key(RealmId::Ship(entity))).is_some());
            if in_file {
                self.things[i].waits_for = Some(node);
                continue;
            }
            if self.named_by_hand_over(i) {
                // ★ H5 (stated before the third run; §3.88): a hand-over names the thing, so its end decides; L2
                // accounts it as (cc) when the hand-over ends with no copy that carries it, and (a player's) its record
                // still names this holder. ★ H6 (stated before the fourth run): a crate too (a crash inside its batch's
                // hand-over; the new life answers with a batch with no item, E-1); a hull keeps its own rule (its file).
                if kind != Kind::Hull {
                    self.things[i].suspect = Some((node, self.t, why.to_owned(), here));
                }
                continue;
            }
            let text = format!(
                "{} at tick {}: its bytes were only in the memory of {node:?} at its {why} (P7, (cc))",
                self.things[i].name, self.t
            );
            self.accounted.push(text.clone());
            self.things[i].ended = Some((self.t, text));
            self.things[i].lost_at = Some(node);
            self.relog_after_loss(i);
        }
    }

    /// ★ H15 (a) (found in the sixth run's readings; stated before the seventh run; the step 1 plan's §3.88): a login
    /// that the gateway made active, whose new player no live shard holds after a shard went down since the login began,
    /// ended with that shard's memory as a landed player does ((cc), P7; the shard's reply can reach the gateway after
    /// the shard crashed). The gateway keeps the session with no body, so the sweep logs the slot in again (B145).
    fn login_lost(&mut self, c: usize) -> bool {
        let (client, since) = (self.clients[c].node, self.clients[c].login_at);
        let Some(session) = client_at(&mut self.topo, client).and_then(|cl| cl.session()) else {
            return false;
        };
        let active = world_of(&mut self.topo, GATEWAY)
            .resource::<GatewaySessions>()
            .entity_of(session)
            .is_some();
        let went: Vec<NodeId> = self
            .went_down
            .iter()
            .filter(|(_, ticks)| ticks.iter().any(|t| *t >= since))
            .map(|(node, _)| *node)
            .collect();
        if !active || went.is_empty() {
            return false;
        }
        let held = self
            .live_shards()
            .into_iter()
            .any(|shard| self.has_dot(shard, session));
        if held {
            return false;
        }
        self.accounted.push(format!(
            "a new login of client {client:?} from tick {since}: the gateway made it active, and at tick {} no live shard \
             holds its new player after {went:?} went down (P7, (cc), before its login landed)",
            self.t
        ));
        let slot = self.clients[c].slot;
        let _ = self.log_out(c, "the new login was an accounted loss");
        let mut draw = Draw::new(self.seed ^ self.t ^ (c as u64) << 20, RELOG_STREAM);
        self.logins
            .push((self.t + draw.within(5, 40), slot, Role::Walker));
        true
    }

    /// Whether `shard` holds a slot of `session` (any authority).
    fn has_dot(&mut self, shard: NodeId, session: SessionId) -> bool {
        world_of(&mut self.topo, shard)
            .resource::<vd_sim::stub::Dots>()
            .0
            .contains_key(&session)
    }

    /// A player that ended as an accounted loss: its client logs out, and its slot logs in again a little later.
    fn relog_after_loss(&mut self, i: usize) {
        if self.things[i].kind == Kind::Player
            && let Some(c) = self.things[i].client
            && !self.clients[c].out
        {
            let slot = self.clients[c].slot;
            let _ = self.log_out(c, "the player was an accounted loss");
            let mut draw = Draw::new(self.seed ^ self.t ^ (c as u64) << 20, RELOG_STREAM);
            self.logins
                .push((self.t + draw.within(5, 40), slot, Role::Walker));
        }
    }

    /// Client `c` logs out: its player ends lawfully, and a hull that it piloted has nobody at its stick.
    fn log_out(&mut self, c: usize, why: &str) -> Role {
        let node = self.clients[c].node;
        if let Some(client) = client_at(&mut self.topo, node) {
            client.send_bye();
        }
        self.ends(c, why)
    }

    /// ★ H43, THE REAPER TAKES A SESSION BACK: the gateway said nothing for D-3's horizon (its cable to the orchestrator is out),
    /// so the reaper revokes its sessions' records (D-3), and each session ends as a log-out ends it. Nobody says goodbye for such
    /// a client: the gateway must close it, and the shard must end its player (F8-3, F7-6). A new player logs in on the slot a
    /// little later (B145). A client is watched from the first tick on at which the directory names its session.
    ///
    /// **Example.** The gateway's cable to the orchestrator is out for twelve seconds. At seven the two players' sessions are
    /// taken back. At the heal the gateway tells both of them that their session is over, and they log in again.
    fn follow_sessions(&mut self) {
        if (self.net != Net::WithTheReaper) | self.down.contains_key(&ORCH) {
            return;
        }
        for c in 0..self.clients.len() {
            let node = self.clients[c].node;
            let session = client_at(&mut self.topo, node).and_then(|client| client.session());
            let Some(session) = session.filter(|_| !self.clients[c].out) else {
                continue;
            };
            let key = DirectoryKey::Session(session);
            if vd_tests::rigs::head_of(&mut self.topo, key).is_some() {
                self.sessions_known.insert(c);
            } else if self.sessions_known.contains(&c) {
                let t = self.t;
                self.sessions_taken.insert(c, t);
                self.readings.push(format!(
                    "H43 the reaper took the session of client {node:?} back at t {t}"
                ));
                let slot = self.clients[c].slot;
                let _ = self.ends(c, "the reaper took its session back");
                let mut draw = Draw::new(self.seed ^ t ^ (c as u64) << 20, RELOG_STREAM);
                self.logins
                    .push((t + draw.within(5, 40), slot, Role::Walker));
            }
        }
    }

    /// Client `c` is out: its player ends lawfully, and a hull that it piloted has nobody at its stick.
    fn ends(&mut self, c: usize, why: &str) -> Role {
        self.clients[c].out = true;
        self.clients[c].stick.set(0);
        let t = self.t;
        for thing in &mut self.things {
            if (thing.client == Some(c)) & (thing.kind == Kind::Player) & thing.ended.is_none() {
                thing.ended = Some((t, why.to_owned()));
            }
            if (thing.client == Some(c)) & (thing.kind == Kind::Hull) {
                thing.client = None;
            }
        }
        self.clients[c].role
    }

    /// A new player logs in on the slot's new client, with an account of its own (B145: a new player, at the login realm's
    /// start, the place the gateway offers). Its stick then moves it by the motion's rule, out toward the seam first.
    fn log_in(&mut self, slot: usize, role: Role) {
        let node = NodeId(self.next_client);
        self.next_client += 1;
        let account = AccountId(u128::from(RELOG_ACCOUNTS_FROM + self.next_client));
        let axis = match self.rig {
            Rig::Hull => 1,
            Rig::Planet => 0,
        };
        let stick = Stick::default();
        self.topo.add_node(Box::new(client_on(
            &self.fabric,
            node,
            account,
            &stick,
            axis,
        )));
        let c = self.clients.len();
        self.clients.push(Client {
            node,
            stick,
            axis,
            role,
            slot,
            motion: Motion::new(self.seed ^ self.t, (c as u64) + 1),
            player: None,
            session: None,
            login_at: self.t,
            out: false,
            held_value: 0,
            held_since: 0,
            held_seq: 0,
            applied_for: None,
            clock_was: None,
            pulse_stick: 0,
            pulse_end: 0,
            look_at: 0,
        });
    }

    /// Whether client `c`'s login has landed: the gateway names its player, a live shard simulates it with its records, and
    /// its input applies there. The player then becomes a thing of the laws.
    fn login_landed(&mut self, c: usize) -> bool {
        if self.clients[c].player.is_some() {
            return true;
        }
        let node = self.clients[c].node;
        let Some(session) = client_at(&mut self.topo, node).and_then(|client| client.session())
        else {
            return false;
        };
        let Some(entity) = world_of(&mut self.topo, GATEWAY)
            .resource::<GatewaySessions>()
            .entity_of(session)
        else {
            return false;
        };
        let live = self.live_shards().into_iter().any(|shard| {
            applied_count(&mut self.topo, shard, session) > 0
                && held(&mut self.topo, shard, entity)
                    .is_some_and(|h| h.simulates && h.records.is_some())
        });
        if !live {
            return false;
        }
        self.clients[c].session = Some(session);
        self.clients[c].player = Some(entity);
        let axis_dir = match (self.rig, self.clients[c].axis) {
            (Rig::Hull, 1) => DVec3::X,
            (Rig::Hull, _) => DVec3::NEG_Z,
            (Rig::Planet, _) => DVec3::NEG_Z,
        };
        let name = match self.rig {
            Rig::Hull if c == 1 => "the walker".to_owned(),
            _ => format!("the player of client {:?}", self.clients[c].node),
        };
        let mut thing = Thing::new(name, entity, Kind::Player, Some(c), axis_dir);
        thing.session = Some(session);
        // ★ N1, AN ID MINTED AGAIN (found by the first run; the check stated before the third run; §3.88): a shard
        // that starts again mints the ids of its first life again, so a new login can land with the id of an older
        // player (class 2, a double: two players, one directory record). One red of L1 at the landing; the sweep
        // cannot tell the copies of the two apart, so the own laws of both are not read after it.
        if let Some(j) = self.things.iter().position(|t| t.entity == entity) {
            let state = match &self.things[j].ended {
                Some((at, why)) => format!("ended at tick {at} ({why})"),
                None => "live".to_owned(),
            };
            self.reds.push(Red {
                law: "L1",
                text: format!(
                    "N1, an id minted again: {} landed at tick {} with the id of {}, {state}",
                    thing.name, self.t, self.things[j].name
                ),
            });
            self.things[j].n1 = true;
            thing.n1 = true;
        }
        self.things.push(thing);
        true
    }

    /// The logins that wait: each lands when its player is live, or becomes a reading after [`LOGIN_MOST_TICKS`].
    fn follow_logins(&mut self) {
        for c in 0..self.clients.len() {
            if self.clients[c].out || self.clients[c].player.is_some() {
                continue;
            }
            if self.login_landed(c) || self.login_lost(c) {
                continue;
            }
            if self.t == self.clients[c].login_at + LOGIN_MOST_TICKS {
                self.readings.push(format!(
                    "a login of client {:?} from tick {} did not complete in {LOGIN_MOST_TICKS} ticks (the gateway's login \
                     shard is {:?}; down: {:?})",
                    self.clients[c].node, self.clients[c].login_at, SHARD, self.down,
                ));
            }
        }
    }

    /// ★ A CRASHED SHARD COMES BACK under its own number with its file, as the shard program boots: its realm's forest,
    /// each berth row of its file as a parked child (`with_berthed_facings`), its store open, and its body row.
    fn restart(&mut self, node: NodeId) {
        let shard = self.shards[&node].clone();
        let config = self.boot_config(node);
        start_shard(&mut self.topo, &self.fabric, node, shard.kind, config);
        self.plant(node, true);
        self.down.remove(&node);
        for thing in &mut self.things {
            if thing.waits_for == Some(node) {
                thing.waits_for = None;
            }
        }
    }

    /// ★ H36, A CORRECTION OF THE TOOL (F8-16; found by hull seeds 0x15eed00017 and 0x17eed00353 and by planet seed
    /// 0x16eed0027e; stated before the next run; the step 1 plan's §3.124): THE LAUNCHER IS A PART OF THE ORCHESTRATOR. It
    /// starts the spare and frees the dead shard's leases only while the orchestrator runs, and it frees them at each tick
    /// until none is left, as the shipped reaper does (`reap_retired_heads`: a key that a live hand-over names, later).
    ///
    /// **Example.** System 7's computer dies, and the orchestrator crashes 41 ticks later for 25 ticks. Before, the spare took
    /// System 7 in that time: the freed lease went into the memory of the dead process, the rebuilt orchestrator still named
    /// the dead computer, and a ship on its way into System 7 waited for good.
    fn launcher(&mut self) {
        let Some(dead) = self.launches.filter(|_| !self.down.contains_key(&ORCH)) else {
            return;
        };
        world_of(&mut self.topo, ORCH).resource_scope(
            |world, mut directory: bevy_ecs::prelude::Mut<vd_node::orchestrator::DirectoryRes>| {
                let runtime = world.resource::<vd_node::saga_runtime::SagaRuntimeRes>();
                let _ = vd_node::rlm_runtime::revoke_holder_keys(
                    &mut directory.0,
                    &std::collections::BTreeSet::from([dead]),
                    &|key| runtime.owns(key),
                );
            },
        );
        if !self.shards.contains_key(&SPARE) {
            self.spare_takes(dead);
        }
    }

    /// ★ THE SPARE TAKES THE REALM OF A DEAD SHARD (as G-NEW-SHARD's other computer): the dead shard's leases are free
    /// ([`Sweep::launcher`]), and the spare boots with the realm's config and forest and an empty file (the dead
    /// machine's file is gone, P7).
    /// ★ F8-2 (ruling PH61; the step 1 plan's §3.91 item 6 part 5): the leases are freed by the launcher's own revoke
    /// (`revoke_holder_keys`), which leaves each key that a live hand-over of the orchestrator names.
    fn spare_takes(&mut self, dead: NodeId) {
        let shard = self.shards[&dead].clone();
        let config = self.boot_config(dead);
        start_shard(
            &mut self.topo,
            &self.fabric,
            SPARE,
            shard.kind,
            config.clone(),
        );
        self.shards.insert(SPARE, Shard { config, ..shard });
        let file = MemStore::new();
        world_of(&mut self.topo, SPARE).insert_resource(vd_sim::stub::exterior::RealmStore(Some(
            Box::new(file.clone()),
        )));
        self.files.insert(SPARE, file);
        self.plant(SPARE, false);
        if dead == self.hull_node {
            self.hull_node = SPARE;
        }
        self.readings.push(format!(
            "the spare took the realm of {dead:?} at tick {}",
            self.t
        ));
    }

    /// ★ H9 (the track's decision under PH30, stated before the fifth run; the step 1 plan's §3.88): the realm that holds
    /// the hull now — the realm of the shard that the directory's exterior head names. Each crossing's commit moves that
    /// head, and at the same commit the orchestrator rewrites the hull realm's launch record (the ruler switch's slice 4;
    /// since F8-14a `RlmReconcilerRes::settle_moves`). `None` with no head.
    fn hull_parent(&mut self) -> Option<RealmId> {
        let head = vd_tests::rigs::head_of(&mut self.topo, DirectoryKey::Ship(hull_entity()))?;
        self.shards
            .get(&head.authority.node())
            .map(|shard| shard.realm)
    }

    /// ★ H9: the config with which the shard of `node`'s realm boots again (a restart, or the spare). A hull realm boots
    /// under its current parent, as the process launcher's rewritten launch record gives it in production
    /// (`rlm_spawn.rs`'s `move_realms`): its own coord is its parent's coord and its own level. The rigs' shards were not
    /// started by a launcher, so before H9 a hull realm booted under System 7 for ever, and its crossings out
    /// went to a realm that did not hold it. Every other realm boots with its first config.
    fn boot_config(&mut self, node: NodeId) -> StubConfig {
        let mut config = self.shards[&node].config.clone();
        if config.realm == hull_realm()
            && let Some(parent) = self.hull_parent()
            && let Some(coord) = self
                .shards
                .values()
                .find(|shard| shard.realm == parent)
                .map(|shard| shard.config.own_coord.clone())
        {
            config.own_coord = coord.child(vd_core::worldgen::level_of(hull_realm()));
        }
        config
    }

    /// Plant a shard's forest as its boot gives it: the rig's static forest of its realm, and (from its file) a parked
    /// region for each berth row and its own body. ★ H9: a hull realm's own row names its current parent, as its boot
    /// under its rewritten launch record builds it (the live shard re-points the same row when its lineage is stated).
    fn plant(&mut self, node: NodeId, from_file: bool) {
        let realm = self.shards[&node].realm;
        let hull_parent = if realm == hull_realm() {
            self.hull_parent()
        } else {
            None
        };
        match self.rig {
            Rig::Planet => {
                plant_regions(
                    &mut self.topo,
                    node,
                    planet_in_system_forest_at(PLANET_AT_M),
                    BTreeMap::new(),
                );
            }
            Rig::Hull => {
                let mut regions = hull_rig_forest(realm);
                if let Some(parent) = hull_parent {
                    for region in regions.iter_mut().filter(|region| region.realm == realm) {
                        region.parent = Some(parent);
                    }
                }
                let mut facings = BTreeMap::new();
                let mut body = None;
                if from_file && let Some(file) = self.files.get(&node) {
                    let tier = frame_of(realm).tier();
                    for (_, row) in file.scan(&berth_prefix()) {
                        if let Ok(berth) = decode_berth(&row) {
                            let r = match berth.bound {
                                Boundary::Shell { r } => r,
                                _ => HULL_SHELL_M,
                            };
                            regions.push(live_region(
                                berth.child,
                                Some(realm),
                                berth.offset_m,
                                r,
                                tier,
                            ));
                            facings.insert(berth.child, berth.facing);
                        }
                    }
                    body = file.get(&body_key()).and_then(|row| decode_body(&row).ok());
                    world_of(&mut self.topo, node).insert_resource(
                        vd_sim::stub::exterior::RealmStore(Some(Box::new(file.clone()))),
                    );
                }
                let world = world_of(&mut self.topo, node);
                *world.resource_mut::<vd_sim::stub::RealmRegions>() =
                    vd_sim::stub::RealmRegions::new(regions)
                        .with_berthed_facings(facings)
                        .with_own_realm(realm);
                if let Some(body) = body {
                    world.insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
                }
            }
        }
        if from_file
            && self.rig == Rig::Planet
            && let Some(file) = self.files.get(&node)
        {
            world_of(&mut self.topo, node).insert_resource(vd_sim::stub::exterior::RealmStore(
                Some(Box::new(file.clone())),
            ));
        }
    }

    // ── The laws at each tick ────────────────────────────────────────────────────────────────────────────────────────

    /// ★ L1 AND L2 at this tick, for every thing that has not ended; and the readings of its crossings and its drawn step.
    fn check_tick(&mut self) {
        self.read_resolutions();
        if !self.open_states().is_empty() {
            self.open_at = self.t;
        }
        for i in 0..self.things.len() {
            if self.things[i].ended.is_some() | self.things[i].n1 {
                continue;
            }
            let (kind, entity) = (self.things[i].kind, self.things[i].entity);
            let mut simulating = Vec::new();
            let mut copies = 0;
            let mut unreleased = 0;
            // ★ H41, A CORRECTION OF THE TOOL (F8-16c; found by hull seed 0x1aeed002cf; stated before the next run): a player's
            // copy at an older fence than the one that went down does not clear the mark (H37's rule, inside a hand-over
            // too). Example: a player flew from the galaxy into System 7 while the galaxy was cut off. System 7's computer
            // died three ticks after it took the player. The galaxy's paused copy, as the player had left, goes at the heal.
            // ★ H42: a crate's copy too, on its way out by the hand-over that brought the crate to the shard that went down.
            let went_down = self.things[i].suspect.as_ref().map(|s| s.3);
            for node in self.live_shards() {
                let hold = self.hold_on(node, kind, entity);
                // ★ H6 (stated before the fourth run): L2 counts the copies that carry the thing.
                copies += usize::from(hold.carries);
                let is_older = went_down.is_some_and(|newest| hold.is_older_than(&newest));
                unreleased += usize::from(hold.carries & !hold.released & !is_older);
                if hold.simulates {
                    simulating.push(node);
                }
            }
            // ★ H8 (stated before the fifth run): a released copy never clears the mark; the hand-over's end removes it.
            if unreleased > 0 {
                self.things[i].suspect = None;
            }
            // ★ H12 (stated before the fifth run): the owner of a player at each fence, as the directory's head names it
            // (a destination that went down before its promote owned the fence without a slot) and as its slot states it.
            if kind == Kind::Player {
                if let Some(head) =
                    vd_tests::rigs::head_of(&mut self.topo, DirectoryKey::Entity(entity))
                {
                    self.things[i]
                        .owners
                        .entry(head.fence.0)
                        .or_insert((head.authority.node(), self.t));
                }
                for node in &simulating {
                    let world = world_of(&mut self.topo, *node);
                    let owned = world
                        .resource::<vd_sim::stub::Dots>()
                        .0
                        .values()
                        .find(|dot| dot.entity == entity)
                        .and_then(|dot| match dot.authority {
                            vd_sim::authority::Authority::Owned { fence } => Some(fence.0),
                            _ => None,
                        });
                    if let Some(fence) = owned {
                        self.things[i]
                            .owners
                            .entry(fence)
                            .or_insert((*node, self.t));
                    }
                }
            }
            // L1
            let thing = &mut self.things[i];
            if simulating.len() >= 2 {
                thing.two_run += 1;
                if thing.two_run > thing.two_most {
                    thing.two_most = thing.two_run;
                    if thing.two_run == TWO_HOLDERS_MOST_TICKS + 1 {
                        thing.two_first = Some((self.t, simulating.clone()));
                    }
                }
            } else {
                thing.two_run = 0;
            }
            if let [one] = simulating.as_slice() {
                if thing.holder.is_some_and(|h| h != *one) {
                    thing.crossings += 1;
                }
                thing.holder = Some(*one);
            }
            // L2
            let present = (copies > 0) | thing.waits_for.is_some();
            // The orchestrator's hand-overs are read in its last process's memory while it is down.
            if !present && !self.named_by_hand_over(i) {
                if let Some(rule) = self.things[i].resolved.clone() {
                    let text = format!("{} at tick {}: {rule}", self.things[i].name, self.t);
                    self.accounted.push(text.clone());
                    self.things[i].ended = Some((self.t, text));
                } else if let Some((node, at, why, _)) = self.things[i].suspect.clone()
                    && ((kind == Kind::Crate)
                        | vd_tests::rigs::head_of(&mut self.topo, DirectoryKey::Entity(entity))
                            .is_none_or(|head| head.authority.node() == node))
                {
                    // ★ H5 (stated before the third run; §3.88): a player whose simulating holder went down while a
                    // hand-over named it, whose hand-over then ended with no copy anywhere, and whose directory record
                    // still names that holder (or none): the hand-over never committed, so the player's bytes were
                    // only in that holder's memory, (cc). A record that names another node (a committed hand-over)
                    // stays a red of L2. ★ H8 (stated before the fifth run): a crate has no record, and its batch's
                    // hand-over may have promoted it at that holder (the newest state there, a released copy elsewhere).
                    // ★ H24 (2026-12-19, F7-1's run 16; a text only, the rule unchanged): the record also names the
                    // holder that went down when the hand-over committed to it and promoted the player there (hull seed
                    // 0x5eed000f1: committed at F9, promoted on NodeId(3), NodeId(3) crashed in the release step), so
                    // the text no longer says that the hand-over did not commit.
                    let inside = if kind == Kind::Crate {
                        "inside its batch's hand-over"
                    } else {
                        "inside a hand-over, its record naming that holder"
                    };
                    let text = format!(
                        "{} at tick {at}: its bytes were only in the memory of {node:?} at its {why}, {inside} (P7, \
                         (cc)); the hand-over ended at tick {}",
                        self.things[i].name, self.t
                    );
                    self.accounted.push(text.clone());
                    self.things[i].ended = Some((self.t, text));
                    self.things[i].lost_at = Some(node);
                    self.relog_after_loss(i);
                } else {
                    let thing = &mut self.things[i];
                    thing.lost_ticks += 1;
                    thing.lost_first.get_or_insert(self.t);
                }
            }
        }
        self.read_drawn_steps();
    }

    /// The orchestrator's two counts of the loose rules that drop a thing, read in its process's memory (its last
    /// process while it is down).
    fn resolutions(&mut self) -> (u64, u64) {
        let runtime =
            world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        (
            runtime.dest_unreachable_resolutions(),
            runtime.batch_lost_source_crash(),
        )
    }

    /// ★ L2's accounted resolutions (§3.88): a rise of either count marks each loose thing that is not settled now
    /// (the sweep holds one loose thing, so a rise is its own hand-over's); a thing that a live shard holds settled
    /// again clears its mark.
    fn read_resolutions(&mut self) {
        let now = self.resolutions();
        let mut abandon = now.0 > self.orch_counts.0;
        let mut source_lost = now.1 > self.orch_counts.1;
        self.orch_counts = now;
        // ★ H18 (stated before the ninth run; §3.88): a live shard's own drop at the abandon or the discard.
        for node in self.live_shards() {
            let stats = world_of(&mut self.topo, node).resource::<vd_sim::stub::StubStats>();
            let now = (
                stats.transients_departure_cancelled,
                stats.transients_discarded_source_crash,
            );
            let last = self.shard_counts.insert(node, now).unwrap_or((0, 0));
            abandon |= now.0 > last.0;
            source_lost |= now.1 > last.1;
        }
        for i in 0..self.things.len() {
            if (self.things[i].kind != Kind::Crate) | self.things[i].ended.is_some() {
                continue;
            }
            let entity = self.things[i].entity;
            if self.crate_settled(entity) {
                self.things[i].resolved = None;
            } else if abandon {
                self.things[i].resolved = Some(
                    "(oooo) D-7d's abandon: the orchestrator ended its hand-over at a down destination, and the \
                     source dropped its copy"
                        .to_owned(),
                );
            } else if source_lost {
                self.things[i].resolved = Some(
                    "(cc) R-6d3c: its source died before the destination adopted it; its bytes were only in that \
                     source's memory (P7)"
                        .to_owned(),
                );
            }
        }
    }

    /// Whether a live shard holds the crate settled: in its book's moving part with no hand-over (`Held { outbound:
    /// None }`), or at rest.
    fn crate_settled(&mut self, entity: EntityId) -> bool {
        for node in self.live_shards() {
            let owned = world_of(&mut self.topo, node).resource::<vd_sim::stub::OwnedTransients>();
            let moving = owned.0.get(&entity).is_some_and(|t| {
                t.status == vd_sim::stub::TransientStatus::Held { outbound: None }
            });
            if moving | owned.still().get(&entity).is_some() {
                return true;
            }
        }
        false
    }

    /// A reading: each player's largest drawn step in its own client's picture (in metres, in the home axes), with the
    /// fault before it.
    fn read_drawn_steps(&mut self) {
        let hull_at = self.hull_at();
        for i in 0..self.things.len() {
            if (self.things[i].kind != Kind::Player) | self.things[i].ended.is_some() {
                continue;
            }
            let Some(c) = self.things[i].client else {
                continue;
            };
            let entity = self.things[i].entity;
            let node = self.clients[c].node;
            let drawn = client_at(&mut self.topo, node)
                .and_then(|client| client.view.poses.get(&entity).copied());
            let Some(pose) = drawn else {
                continue;
            };
            let local = metres(&pose);
            let at = self.origin_of(pose.frame, hull_at) + local;
            let thing = &mut self.things[i];
            if let Some((frame, last_local, last_at)) = thing.drawn_last {
                let step = if frame == pose.frame {
                    (local - last_local).length()
                } else {
                    (at - last_at).length()
                };
                if step > thing.drawn_most.0 {
                    thing.drawn_most = (step, self.t);
                }
            }
            thing.drawn_last = Some((pose.frame, local, at));
        }
    }

    // ── The laws after the tape ──────────────────────────────────────────────────────────────────────────────────────

    /// Whether every thing is still: each walker, the hull and the crate under their bounds, each simulated by one live
    /// shard, and no login waits.
    fn quiet(&mut self) -> bool {
        if !self.logins.is_empty() {
            return false;
        }
        let hull_at = self.hull_at();
        for i in 0..self.things.len() {
            if self.things[i].ended.is_some() {
                continue;
            }
            let bound = match self.things[i].kind {
                Kind::Player => 0.05,
                Kind::Hull => 0.1,
                Kind::Crate => 0.01,
            };
            if self.things[i].kind == Kind::Player
                && self.things[i]
                    .client
                    .is_some_and(|c| self.clients[c].role == Role::Pilot)
            {
                continue; // the pilot sits in its hull: the hull's bound reads it
            }
            match self.where_is(i, hull_at) {
                Some(w) if w.vel.length() <= bound => {}
                _ => return false,
            }
        }
        true
    }

    /// ★ H34, A CORRECTION OF THE TOOL (F8-16; found by hull seed 0x5eed0007e; stated before the next run; the step 1 plan's
    /// §3.124): THE CRATE IN THE REALM OF A HULL THAT WAS LOST. The hull's place was only in the memory of a shard that died
    /// (an accounted loss, (cc)). So nobody knows where the hull's own realm stands, and no destination can place a thing
    /// that leaves it: the hull's shard keeps the crate, as F8-10 says, and asks again for good. That is accounted where the
    /// hull's shard holds the crate and the one hand-over that is open is such a try; anything else stays red.
    fn tries_out_of_a_lost_hull(&mut self) -> Option<String> {
        let named = |kind: Kind| {
            let things = self.things.iter();
            things.clone().find(move |thing| thing.kind == kind)
        };
        let (at, _) = named(Kind::Hull)?.ended.clone()?;
        let entity = named(Kind::Crate).filter(|t| t.ended.is_none())?.entity;
        let held = self.hold_on(self.hull_node, Kind::Crate, entity).simulates;
        let states = self.open_states();
        let phases = ["AwaitAdopt", "KeepAtSource"].map(|p| format!("BatchHandoff {{ phase: {p}"));
        let is_a_try = |state: &String| phases.iter().any(|phase| state.starts_with(phase));
        (held & (states.len() <= 1) & states.iter().all(is_a_try)).then(|| {
            format!(
                "H34, the crate in the realm of the hull that was lost at tick {at}: at tick {} nobody can place it, and its \
                 try to leave is open: {states:?}",
                self.t
            )
        })
    }

    /// ★ L3: no hand-over is open at T + B_end (★ H43: and no mark of a living player stands).
    fn l3(&mut self) {
        self.marks_stand_for_the_lost("L3");
        let live = self.live_shards();
        let tokens = hand_over_sets(&mut self.topo, &live).tokens;
        let states = self.open_states();
        if !states.is_empty() | (tokens > 0) {
            if let Some(tries) = self.tries_out_of_a_lost_hull() {
                self.accounted.push(tries);
                return;
            }
            self.reds.push(Red {
                law: "L3",
                text: format!(
                    "at T + B_end (tick {}) {} hand-overs and {tokens} go-tokens are open: {states:?}",
                    self.t,
                    states.len()
                ),
            });
        }
    }

    /// The shells of the rig's realms that hold thing `i`'s kind, each with its parent as the rig's forests name it and the depth
    /// of `at` inside it in metres (negative outside). The hull's own shell stands where the hull is, in the realm that holds the
    /// hull now; where nobody holds the hull, it is left out.
    fn shells(&mut self, i: usize, at: DVec3) -> Vec<(RealmId, RealmId, f64)> {
        let depth = |centre: DVec3, r: f64| r - (at - centre).length();
        if self.rig == Rig::Planet {
            return vec![(PLANET, SYSTEM, depth(DVec3::ZERO, PLANET_SHELL_M))];
        }
        let mut shells = vec![
            (SYSTEM, galaxy(), depth(DVec3::ZERO, SYSTEM_7_SHELL_M)),
            (
                RealmId::System(8),
                galaxy(),
                depth(SYSTEM_8_CENTRE_M, SYSTEM_8_SHELL_M),
            ),
        ];
        let hull = self
            .things
            .iter()
            .position(|thing| (thing.kind == Kind::Hull) & thing.ended.is_none());
        let other = hull.filter(|h| *h != i);
        if let Some(hull) = other.and_then(|h| self.where_is(h, DVec3::ZERO)) {
            let parent = self.shards[&hull.node].realm;
            shells.push((hull_realm(), parent, depth(hull.offset, HULL_SHELL_M)));
        }
        shells
    }

    /// ★ L6, EACH THING STANDS IN THE REALM THAT HOLDS IT (H44; F8-16c, ruling PH83; stated before its first run), read with L4:
    /// a living thing stands inside its holder's shell, and inside no child of its holder ([`l6_slack_m`]). The laws before it read
    /// who holds a thing, never where the thing is: a player whose crossings start no more flies on outside of their realm, and one
    /// shard holds them, no hand-over is open, and their stick answers.
    ///
    /// **Example.** The cable of System 7's computer was out for twelve seconds, and a pilot flew over System 7's edge in that
    /// time. At the count System 7 still steps the pilot, 40 m outside of its shell: L6 is red.
    fn l6(&mut self) {
        let hull_at = self.hull_at();
        for i in 0..self.things.len() {
            if self.things[i].ended.is_some() | self.things[i].n1 {
                continue;
            }
            let Some(w) = self.where_is(i, hull_at) else {
                continue; // nobody steps it: L4 reads it
            };
            let holder = self.shards[&w.node].realm;
            let slack = l6_slack_m(w.vel.length());
            let astray = self
                .shells(i, w.offset)
                .into_iter()
                .find(|(realm, parent, depth)| {
                    let outside = (*realm == holder) & (*depth < -slack);
                    let inside_a_child = (*parent == holder) & (*depth > slack);
                    outside | inside_a_child
                });
            let is_the_hull = self.things[i].kind == Kind::Hull;
            if let Some((realm, _, depth)) = astray {
                if is_the_hull && self.hull_lost_what_it_is(w.node) {
                    self.accounted.push(format!(
                        "(rig) H44, a ship that lost what it is: {} stands {depth:.1} m deep in {realm:?} at tick {}, and \
                         {holder:?} holds it on {:?}: its own computer died with its disk, so its realm has no body to say (P7), \
                         and nothing moves it",
                        self.things[i].name, self.t, w.node
                    ));
                    continue;
                }
                self.reds.push(Red {
                    law: "L6",
                    text: format!(
                        "{} stands in another realm than {holder:?}, which holds it on {:?} at tick {}: {depth:.1} m deep in \
                         {realm:?}, at {:.3} m/s",
                        self.things[i].name,
                        w.node,
                        self.t,
                        w.vel.length()
                    ),
                });
            }
        }
    }

    /// The directory's records of the players and the ships.
    fn records(&mut self) -> Vec<(DirectoryKey, OwnerRecord)> {
        world_of(&mut self.topo, ORCH)
            .resource::<vd_node::orchestrator::DirectoryRes>()
            .0
            .entries()
            .filter(|(key, _)| matches!(key, DirectoryKey::Entity(_) | DirectoryKey::Ship(_)))
            .map(|(key, record)| (*key, *record))
            .collect()
    }

    /// ★ H46: note the tick of each record that is new.
    fn read_records(&mut self) {
        if self.down.contains_key(&ORCH) {
            return;
        }
        for (key, record) in self.records() {
            self.recorded.entry((key, record.fence)).or_insert(self.t);
        }
    }

    /// ★ L7, EACH RECORD NAMES WHO HOLDS THE THING (H46; F8-16c, ruling PH83; stated before its first run; the reviewer's law),
    /// read with L4: at the count each record of a player or a ship names a living shard that holds a copy which carries the thing,
    /// or an open hand-over names the thing; and each living player and ship has a record. A thing that ended is L4's. A record of
    /// a thing that was lost with its computer stands until P7: it names a computer that went down after the record was made.
    ///
    /// The laws before it read the things that landed. A login that ended before its landing is none of them, so what it left at
    /// the directory was seen only where the lease reaper marked it (rule B-16, hull seed 0x19eed00092).
    ///
    /// **Example.** A client logged in and out while the line to System 7 was cut. At the count the directory still names System 7
    /// as the computer of a player whom System 7 never held: L7 is red.
    fn l7(&mut self) {
        let in_flight = self.hand_over_subjects();
        let live = self.live_shards();
        let t = self.t;
        for (key, record) in self.records() {
            let (kind, entity) = match key {
                DirectoryKey::Ship(entity) => (Kind::Hull, entity),
                DirectoryKey::Entity(entity) => (Kind::Player, entity),
                _ => continue,
            };
            let is_l4s = self
                .things
                .iter()
                .any(|thing| (thing.entity == entity) & (thing.ended.is_some() | thing.n1));
            let node = record.authority.node();
            let is_held = live.contains(&node) && self.hold_on(node, kind, entity).carries;
            if is_l4s | is_held | in_flight.contains(&key) {
                continue;
            }
            let since = self.recorded.get(&(key, record.fence)).copied();
            // ★ H47 (b), A CORRECTION OF THE TOOL (F8-16c; found by hull seed 0x24eed000f1; stated before the next run): so is
            // a record at a computer that is down for good, whenever it was made. Example: System 7's computer asks for the
            // record of a new player and dies; the orchestrator stands still meanwhile and grants the record 38 ticks later.
            let went_down = (self.down.get(&node) == Some(&Down::Dead))
                || self.went_down.get(&node).is_some_and(|ticks| {
                    ticks
                        .iter()
                        .any(|at| since.is_some_and(|since| *at >= since))
                });
            if went_down {
                self.accounted.push(format!(
                    "H46, the record of a thing that was lost with its computer: {key:?} at {node:?} since tick {since:?} (P7)"
                ));
            } else {
                self.reds.push(Red {
                    law: "L7",
                    text: format!(
                        "the directory names {node:?} at tick {t} as the holder of {key:?}, which nobody holds there: {record:?}, \
                         made at tick {since:?}"
                    ),
                });
            }
        }
        for i in 0..self.things.len() {
            let thing = &self.things[i];
            let key = match thing.kind {
                Kind::Player => DirectoryKey::Entity(thing.entity),
                Kind::Hull => DirectoryKey::Ship(thing.entity),
                Kind::Crate => continue,
            };
            if thing.ended.is_some() | thing.n1 {
                continue;
            }
            let name = thing.name.clone();
            if vd_tests::rigs::head_of(&mut self.topo, key).is_none() {
                self.reds.push(Red {
                    law: "L7",
                    text: format!(
                        "{name} lives at tick {t}, and the directory has no record of it"
                    ),
                });
            }
        }
    }

    /// ★ H44 (b) (a limit of the rig; found by hull seeds 0x5eed00052, 0x5eed000a4, 0x5eed000ef and five more of L6's first run;
    /// stated before the next run): THE HULL LOST WHAT IT IS. Its own computer died for good, so its realm runs from an empty file:
    /// it has no body, and it says nothing to its parent (until P7's checkpoints). Its parent's computer started again too, and
    /// stands the hull at the place where it landed. A child that said no facts is under no law, so nothing moves it, and no
    /// scan asks which realm it stands in. A hull with a body, or one whose holder knows its facts, stays red.
    fn hull_lost_what_it_is(&mut self, holder: NodeId) -> bool {
        let has_a_body = world_of(&mut self.topo, self.hull_node)
            .get_resource::<vd_sim::stub::drive::OwnBody>()
            .is_some_and(|body| body.0.is_some());
        let children = world_of(&mut self.topo, holder).resource::<MovingChildren>();
        let awake = children.integrator_book().0.get(&hull_realm());
        let is_known =
            children.rests(hull_realm()) | awake.is_some_and(|child| child.facts.is_some());
        !has_a_body & !is_known
    }

    /// ★ H11: the seat's interim that keeps the stick of client `c` from moving thing `i` (simulated on `node`), if any.
    fn seat_interim(&mut self, c: usize, i: usize, node: NodeId) -> Option<String> {
        if self.rig != Rig::Hull {
            return None;
        }
        let name = self.things[i].name.clone();
        match self.things[i].kind {
            Kind::Player => (node == self.hull_node).then(|| {
                format!("{name} stands in the hull's realm, whose shard steps no walker, so its stick moves nothing")
            }),
            Kind::Hull => {
                let player = self.clients[c].player?;
                let world = world_of(&mut self.topo, self.hull_node);
                let first = world
                    .resource::<vd_sim::stub::Dots>()
                    .0
                    .values()
                    .find(|dot| dot.last_stick.is_some())
                    .map(|dot| dot.entity)?;
                (first != player).then(|| {
                    format!(
                        "the hull's shard reads the stick of the first slot that holds one ({first:?}), not the slot of \
                         its pilot {player:?}, so the pilot's stick moves nothing"
                    )
                })
            }
            Kind::Crate => None,
        }
    }

    /// ★ L5: each live stick moves its thing within [`STICK_TICKS`] ticks, pushed deeper into the realm that holds the thing
    /// (so that it crosses no seam). Then the walker lets go, and the pilot brakes for as long as it pushed.
    fn l5(&mut self) {
        let hull_at = self.hull_at();
        let mut pushes = Vec::new();
        // ★ H15 (b) (found in the sixth run's readings; stated before the seventh run; §3.88): a live client whose login
        // has not landed at T + B_end has a stick that drives nothing, so L5 fails for it, as its text says ("each live
        // client's stick"). One form is the rig's: the rigs' gateway logs every player in at one fixed shard (P1's
        // `config.shard`, the seed injector inert), so once that shard died for good no login lands. The shipped gateway
        // resolves the login realm's head (RLM 5f-3c) and is not run here. That form is accounted, never red.
        for c in 0..self.clients.len() {
            if self.clients[c].out || self.clients[c].player.is_some() {
                continue;
            }
            let (client, at) = (self.clients[c].node, self.clients[c].login_at);
            if self.down.get(&SHARD) == Some(&Down::Dead) {
                self.accounted.push(format!(
                    "(rig) the fixed login shard: at T + B_end (tick {}) the login of client {client:?} from tick {at} has \
                     not landed, and the rig's login shard {SHARD:?} died for good",
                    self.t
                ));
                continue;
            }
            self.reds.push(Red {
                law: "L5",
                text: format!(
                    "the login of client {client:?} from tick {at} has not landed at T + B_end (tick {}), so its stick \
                     drives nothing (down: {:?})",
                    self.t, self.down
                ),
            });
        }
        // ★ H19 (stated before the eleventh run; §3.88): every stick goes first, and the pushes in flight land.
        for c in 0..self.clients.len() {
            if !self.clients[c].out {
                self.clients[c].stick.set(0);
            }
        }
        for _ in 0..STICK_SETTLE_TICKS {
            self.step();
            self.follow_logins();
            self.check_tick();
            if self.trace {
                self.trace_tick();
            }
            self.t += 1;
        }
        for c in 0..self.clients.len() {
            if self.clients[c].out || self.clients[c].player.is_none() {
                continue;
            }
            let Some(i) = self.driven_by(c) else {
                continue;
            };
            if self.things[i].n1 {
                continue;
            }
            let Some(w) = self.where_is(i, hull_at) else {
                self.reds.push(Red {
                    law: "L5",
                    text: format!(
                        "at T + B_end (tick {}) no live shard simulates {}, so its stick moves nothing",
                        self.t, self.things[i].name
                    ),
                });
                continue;
            };
            // ★ H11, THE SEAT'S INTERIM (stated before the fifth run; registered as (hhh) and D-MOVE-2, cured by later steps:
            // the seat, S1.7, and the inside of a hull, PH6 step 6): a ship's shard steps no walker, and its drive reads
            // the first slot that holds a stick (every occupant of a flying hull is at the controls). So the stick of a
            // player that the hull's realm holds moves nothing, and a pilot's stick moves nothing while the hull's shard
            // reads another player's slot. Its signature, read by the game's own rule: the thing's holder is the hull's
            // realm, or the first slot with a stick on the hull's shard is not the slot of this client's player.
            if let Some(why) = self.seat_interim(c, i, w.node) {
                self.accounted.push(format!(
                    "(hhh) the seat (S1.7) at T + B_end (tick {}): {why}",
                    self.t
                ));
                continue;
            }
            let f = self.things[i].axis_dir;
            let out = if w.offset.dot(f) < 0.0 { -1 } else { 1 };
            let deeper = if w.in_home { -out } else { out };
            self.clients[c].stick.set(deeper);
            #[allow(clippy::cast_precision_loss)]
            let dir = f * f64::from(deeper);
            pushes.push((c, i, dir, w.vel, None::<u64>));
        }
        for n in 1..=STICK_TICKS {
            self.step();
            self.follow_logins();
            self.check_tick();
            if self.trace {
                self.trace_tick();
            }
            self.t += 1;
            for push in &mut pushes {
                if push.4.is_some() {
                    continue;
                }
                // ★ H47 (a), A CORRECTION OF THE TOOL (F8-16c; found by hull seed 0x20eed002b9; stated before the next run): a
                // ship pushes where its nose is, and a second player who boarded it in flight with the side key held can have
                // turned it (the seat's interim, (hhh)). So a ship answers where its speed changes in any direction.
                if let Some(w) = self.where_is(push.1, hull_at)
                    && match self.things[push.1].kind {
                        Kind::Hull => (w.vel - push.3).length() > STICK_GAIN_MPS,
                        _ => (w.vel - push.3).dot(push.2) > STICK_GAIN_MPS,
                    }
                {
                    push.4 = Some(n);
                    self.clients[push.0].stick.set(0);
                }
            }
        }
        for (c, i, dir, _, answered) in &pushes {
            if answered.is_none() {
                self.reds.push(Red {
                    law: "L5",
                    text: format!(
                        "at T + B_end (tick {}) the stick of client {:?} did not move {} within {STICK_TICKS} ticks",
                        self.t,
                        self.clients[*c].node,
                        self.things[*i].name
                    ),
                });
                self.clients[*c].stick.set(0);
            }
            let _ = dir;
        }
        // The pilot brakes back to still by its stick; the walkers' suits hold them.
        for _ in 0..40 {
            self.drive(true);
            self.step();
            self.follow_logins();
            self.check_tick();
            self.t += 1;
        }
    }

    /// ★ L4: nothing is left at T + B_end + W + 16 (★ H31: W + 16 ticks after the last hand-over, where one opened later) —
    /// the census of the hand-overs is nought; no copy, record or session of an ended player; one settled holder of each
    /// live thing; and no copy of a live player far from every seam.
    fn l4(&mut self) {
        self.marks_stand_for_the_lost("L4");
        let live = self.live_shards();
        let mut census = hand_over_census(&mut self.topo, &live, &self.store);
        // ★ H43: a mark is on the orchestrator's disk too, and its law stands above.
        let [_, marks] = self.sagas();
        census.sets.live_sagas -= marks.len();
        census.saga_records -= marks.len();
        let nought = (census.sets == HandOverSets::nought(live.len()))
            & (census.saga_records == 0)
            & (census.token_records == 0);
        let tries = (!nought).then(|| self.tries_out_of_a_lost_hull()).flatten();
        self.accounted.extend(tries.clone());
        if !nought & tries.is_none() {
            self.reds.push(Red {
                law: "L4",
                text: format!(
                    "the census of the hand-overs is not nought at tick {} on {live:?}: {census:?}",
                    self.t
                ),
            });
        }
        // ★ HR2's QUIESCENT LAW OF A LOOSE THING (§3.88; per holder since S0's decision on (aaaa)): a held loose thing
        // is held once, anchored at the fence of its last hand-over (a go-token's), and its holder holds a live realm
        // lease at that fence or a newer one. A loose thing that never crossed has no go-token, so the law is read only
        // where each loose thing that is not ended crossed at least once (a reading otherwise).
        let loose: Vec<(String, u64)> = self
            .things
            .iter()
            .filter(|t| (t.kind == Kind::Crate) & t.ended.is_none())
            .map(|t| (t.name.clone(), t.crossings))
            .collect();
        if loose.iter().all(|(_, crossings)| *crossings > 0) {
            let dead = self.topo.dead_nodes();
            let reports = self.topo.inspect_all();
            if let Err(violation) =
                vd_harness::oracle::verify_transient_authority_held_excluding(&reports, &dead)
            {
                self.reds.push(Red {
                    law: "L4",
                    text: format!(
                        "HR2's quiescent law of a loose thing fails at tick {}: {violation}",
                        self.t
                    ),
                });
            }
        } else {
            self.readings.push(format!(
                "L4 at tick {}: a loose thing never crossed, so HR2's quiescent law of a loose thing is not read: \
                 {loose:?}",
                self.t
            ));
        }
        // ★ H43: a client whose session was taken back is told so: its gateway closed it.
        let taken = self.sessions_taken.clone();
        for (c, at) in taken {
            let node = self.clients[c].node;
            let phase = client_at(&mut self.topo, node).map(|client| client.phase());
            if phase != Some(ClientPhase::Closed) {
                self.reds.push(Red {
                    law: "L4",
                    text: format!(
                        "client {node:?}, whose session the reaper took back at tick {at}, was not told by tick {}: {phase:?}",
                        self.t
                    ),
                });
            }
        }
        let sessions: BTreeSet<SessionId> = world_of(&mut self.topo, GATEWAY)
            .resource::<GatewaySessions>()
            .sessions()
            .collect();
        let (_, radius) = self.home();
        let hull_at = self.hull_at();
        for i in 0..self.things.len() {
            if self.things[i].n1 {
                continue;
            }
            let (kind, entity) = (self.things[i].kind, self.things[i].entity);
            let name = self.things[i].name.clone();
            let mut copies = Vec::new();
            for node in &live {
                let hold = self.hold_on(*node, kind, entity);
                if hold.copy {
                    copies.push((*node, hold.simulates));
                }
            }
            if let Some((at, why)) = self.things[i].ended.clone() {
                if kind != Kind::Player {
                    continue;
                }
                let session = self.things[i].client.and_then(|c| self.clients[c].session);
                let mut record =
                    vd_tests::rigs::head_of(&mut self.topo, DirectoryKey::Entity(entity));
                // ★ H13, N1's SECOND FORM (found by the fifth run; stated before the sixth run; §3.88): a slot of another
                // session with this player's id is not its copy. It is a login whose id a shard minted again; the
                // older player's record holds the id, so the login is never granted. One red of its own (class 2).
                let mut own_copies = Vec::new();
                for (node, simulates) in &copies {
                    match self.foreign_slot(i, *node) {
                        Some(text) => self.reds.push(Red {
                            law: "L4",
                            text: format!(
                                "N1, an id minted again (a login that is never granted): {name}, ended at tick {at}, \
                                 has its id on {node:?} at tick {}: {text}",
                                self.t
                            ),
                        }),
                        None => own_copies.push((*node, *simulates)),
                    }
                }
                copies = own_copies;
                // ★ (aaa)'s COPY OF AN ENDED PILOT (stated before the second run): the pilot boarded the hull at the
                // rig's boot, so the shard where it boarded keeps (aaa)'s Ghost after the pilot's end too (the seam that
                // left). Its signature: the client's role is the pilot's, and the copy is a Ghost that adopts nothing,
                // farther than the seam's reach from every seam.
                let pilot = self.things[i]
                    .client
                    .is_some_and(|c| self.clients[c].role == Role::Pilot);
                if pilot {
                    let mut kept = Vec::new();
                    for (node, simulates) in &copies {
                        match self.aaa_ghost(*node, entity, *simulates, hull_at, radius) {
                            Some(text) => self.accounted.push(format!(
                                "(aaa) the seat (S1.7): {name}, ended at tick {at}, keeps a copy on {node:?} at tick {}: \
                                 {text}",
                                self.t
                            )),
                            None => kept.push((*node, *simulates)),
                        }
                    }
                    copies = kept;
                }
                // ★ H2, CORRECTED after the first run (§3.88; stated before the second run): the directory's record of
                // an ended player with no copy left, where it names a shard that went down at or after the player's end
                // (the shard in whose memory the bytes of a (cc) loss were lost, or one that crashed during a log-out's
                // two-phase release), stays until D-3's reaper revokes its lapsed lease, and the rigs arm no reaper. It
                // is accounted; a record that names a shard that stayed up stays a red. ★ H3, CORRECTED after the
                // second run (stated before the third run): it reads the copies after (aaa)'s rule above, and it
                // asks for no SIMULATING copy (a Ghost is a picture, as H1 reads it); a copy that stays is a red of
                // its own below.
                // ★ H7, CORRECTED after the third run (stated before the fourth run): a record that names the node in whose
                // memory a (cc) loss lost the player is that loss's lapsed record, whatever the tick of the end (H5 ends a
                // player when its hand-over ends, after the loss).
                // ★ H38, A CORRECTION OF THE TOOL (F8-16; found by planet seed 0x14eed003e7; stated before the next run): so
                // is a record that names a shard that died for good before the player's end. Example: a player logs out one
                // tick after System 7's computer died for good, and nobody is there to give the player's record back.
                if let Some(head) = record
                    && copies.iter().all(|(_, simulates)| !simulates)
                    && ((self.things[i].lost_at == Some(head.authority.node()))
                        | (self.down.get(&head.authority.node()) == Some(&Down::Dead))
                        | self
                            .went_down
                            .get(&head.authority.node())
                            .is_some_and(|ticks| ticks.iter().any(|t| *t >= at)))
                {
                    self.accounted.push(format!(
                        "H2, a lapsed record: {name}'s directory record names {:?}, the node of its (cc) loss or one \
                         that went down at or after its end at tick {at}; it stands until P7 (D-37's Slice 4)",
                        head.authority.node()
                    ));
                    record = None;
                }
                // ★ N2, A STALE PICTURE AFTER ITS OWNER WENT DOWN (found by the second run as a stale picture of a lost
                // thing; the check stated before the third run; WIDENED by H12 after the fourth run, stated before the
                // fifth run; §3.88): a Ghost that another shard held of the player (a seam's copy or a source's retained
                // copy) ends only when its owner's band says so, and the owner that registered it went down. One red of
                // its own for each such copy; the rest stay in the red below.
                let mut kept = Vec::new();
                for (node, simulates) in &copies {
                    match self.ghost_text(i, *node, *simulates) {
                        Some(text) => self.reds.push(Red {
                            law: "L4",
                            text: format!(
                                "N2, a stale picture after its owner went down: {name}, ended at tick {at} ({why}), \
                                 keeps a copy on {node:?} at tick {}: {text}",
                                self.t
                            ),
                        }),
                        None => kept.push((*node, *simulates)),
                    }
                }
                copies = kept;
                let gateway = session.is_some_and(|s| sessions.contains(&s));
                if !copies.is_empty() || record.is_some() || gateway {
                    self.reds.push(Red {
                        law: "L4",
                        text: format!(
                            "{name}, ended at tick {at} ({why}), is not gone at tick {}: copies {copies:?}, the directory's \
                             record {record:?}, the gateway's session {gateway}",
                            self.t
                        ),
                    });
                }
                continue;
            }
            let simulating = copies.iter().filter(|(_, s)| *s).count();
            if simulating != 1 {
                self.reds.push(Red {
                    law: "L4",
                    text: format!(
                        "{name} has {simulating} simulating holders at tick {}: {copies:?}",
                        self.t
                    ),
                });
            }
            if kind == Kind::Player {
                // ★ (aaa), THE SEAM THAT LEFT (registered; a condition on a later step, the seat, S1.7; §3.87 section 6):
                // a player aboard a hull is not stepped as a walker, so it states no reach, and the shard where it
                // boarded keeps its copy after the hull left. Its signature, stated before the run: the player is
                // simulated by the hull realm's own shard, and the copy is a Ghost that adopts nothing.
                let aboard = copies
                    .iter()
                    .any(|(node, simulates)| *simulates & (*node == self.hull_node))
                    & (self.rig == Rig::Hull);
                for (node, simulates) in &copies {
                    if *simulates {
                        continue;
                    }
                    // ★ H13 (stated before the sixth run): N1's second form, a never-granted login with this id.
                    if let Some(text) = self.foreign_slot(i, *node) {
                        self.reds.push(Red {
                            law: "L4",
                            text: format!(
                                "N1, an id minted again (a login that is never granted): {name} has its id on {node:?} \
                                 at tick {}: {text}",
                                self.t
                            ),
                        });
                        continue;
                    }
                    let world = world_of(&mut self.topo, *node);
                    let ghost = world
                        .resource::<vd_sim::stub::Dots>()
                        .0
                        .values()
                        .find(|d| d.entity == entity)
                        .map(|d| (d.pose, d.adopting, format!("{:?}", d.authority)));
                    if let Some((pose, adopting, authority)) = ghost {
                        let at = self.origin_of(pose.frame, hull_at) + metres(&pose);
                        let from_home = (at.length() - radius).abs();
                        let from_hull = if self.rig == Rig::Hull {
                            ((at - hull_at).length() - HULL_SHELL_M).abs()
                        } else {
                            f64::INFINITY
                        };
                        let from_seam = from_home.min(from_hull);
                        let ghost = authority.starts_with("Ghost");
                        if aboard & ghost & !adopting & (from_seam > SEAM_COPY_REACH_M) {
                            self.accounted.push(format!(
                                "(aaa) the seat (S1.7): {name}, aboard the hull, keeps a copy on {node:?} at tick {}: \
                                 {authority}, {from_seam:.1} m from the seam",
                                self.t
                            ));
                        } else if let Some(text) = self.ghost_text(i, *node, *simulates) {
                            // ★ N2 (H12, stated before the fifth run): a Ghost whose registering owner went down, after
                            // (aaa)'s signature and before the distance from the seam (a stale picture near the seam too).
                            self.reds.push(Red {
                                law: "L4",
                                text: format!(
                                    "N2, a stale picture after its owner went down: {name} keeps a copy on {node:?} at \
                                     tick {}: {text}, {from_seam:.1} m from the seam",
                                    self.t
                                ),
                            });
                        } else if adopting || from_seam > SEAM_COPY_REACH_M {
                            self.reds.push(Red {
                                law: "L4",
                                text: format!(
                                    "{name} keeps a copy on {node:?} at tick {}: {authority}, adopting {adopting}, {:.1} m \
                                     from the seam",
                                    self.t, from_seam
                                ),
                            });
                        }
                    }
                }
            } else if copies.len() != 1 {
                self.reds.push(Red {
                    law: "L4",
                    text: format!(
                        "{name} has {} copies at tick {}: {copies:?}",
                        copies.len(),
                        self.t
                    ),
                });
            }
        }
    }

    /// The reds of L1 and L2 that the ticks gathered.
    fn tick_reds(&mut self) {
        for thing in self.things.iter().filter(|t| !t.n1) {
            if thing.two_most > TWO_HOLDERS_MOST_TICKS {
                self.reds.push(Red {
                    law: "L1",
                    text: format!(
                        "{}: two live shards simulated it for {} ticks in a row (the bound {TWO_HOLDERS_MOST_TICKS}); the \
                         first such run from tick {:?}",
                        thing.name, thing.two_most, thing.two_first
                    ),
                });
            }
            if thing.lost_ticks > 0 {
                self.reds.push(Red {
                    law: "L2",
                    text: format!(
                        "{}: no live shard held a copy and no hand-over named it at {} ticks, the first at tick {:?}",
                        thing.name, thing.lost_ticks, thing.lost_first
                    ),
                });
            }
        }
    }
}

/// The hull rig's static forest of `realm`, as [`vd_tests::rigs::plant_hull_rig`] plants it (with no berth: a berth comes
/// from the file).
fn hull_rig_forest(realm: RealmId) -> Vec<RealmRegion> {
    let galaxy_root = live_region(galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy);
    let system_7 = live_region(
        SYSTEM,
        Some(galaxy()),
        DVec3::ZERO,
        SYSTEM_7_SHELL_M,
        Tier::Galaxy,
    );
    let system_8 = live_region(
        RealmId::System(8),
        Some(galaxy()),
        SYSTEM_8_CENTRE_M,
        SYSTEM_8_SHELL_M,
        Tier::Galaxy,
    );
    if realm == SYSTEM {
        vec![galaxy_root, system_7]
    } else if realm == galaxy() {
        vec![galaxy_root, system_7, system_8]
    } else if realm == RealmId::System(8) {
        vec![galaxy_root, system_8]
    } else {
        vec![
            live_region(SYSTEM, None, DVec3::ZERO, SYSTEM_7_SHELL_M, Tier::Galaxy),
            live_region(
                hull_realm(),
                Some(SYSTEM),
                BERTH_M,
                HULL_SHELL_M,
                Tier::Fine,
            ),
        ]
    }
}

// ── One seed ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/// The classes of faults that are switched on.
fn classes() -> String {
    std::env::var("VD_SWEEP_CLASSES").unwrap_or_else(|_| "abcdef".to_owned())
}

/// The shards that the tape of `rig` may name.
fn tape_shards(rig: Rig) -> Vec<NodeId> {
    match rig {
        Rig::Hull => vec![SHARD, GALAXY, DEST, HULL_NODE],
        Rig::Planet => vec![SHARD, DEST],
    }
}

/// Run one seed of `rig` with `tape` (the seed's own tape where `None`) on the network `net` (H32).
fn run_seed(net: Net, rig: Rig, seed: u64, tape: Option<Vec<Fault>>) -> Outcome {
    run_sweep(net, rig, seed, tape).0
}

/// ★ H28 (F8-5; the step 1 plan's §3.99 item 6): [`run_seed`], with the sweep after its run, so that a cell reads a
/// shard's own counters. The run is the same, step for step.
fn run_sweep(net: Net, rig: Rig, seed: u64, tape: Option<Vec<Fault>>) -> (Outcome, Sweep) {
    let slots = match rig {
        Rig::Hull => 2,
        Rig::Planet => 1,
    };
    let tape = tape.unwrap_or_else(|| draw_tape(seed, &tape_shards(rig), slots, &classes()));
    let mut sweep = match rig {
        Rig::Hull => Sweep::boot_hull_on(net, seed),
        Rig::Planet => Sweep::boot_planet_on(net, seed),
    };
    sweep.seed_crate();
    let tape_end = tape.iter().map(Fault::end).max().unwrap_or(0);
    // The motion and the tape.
    while sweep.t < MOTION_TICKS.max(tape_end + 1) {
        let settling = sweep.t >= MOTION_TICKS;
        sweep.tick(&tape, settling);
    }
    // The settle: every thing still.
    let mut quiet = false;
    for _ in 0..SETTLE_MAX_TICKS {
        sweep.tick(&tape, true);
        if sweep.quiet() {
            quiet = true;
            break;
        }
    }
    if !quiet {
        sweep.readings.push(format!(
            "the things were not all still {SETTLE_MAX_TICKS} ticks after the motion"
        ));
    }
    let big_t = sweep.t;
    let b_end = b_end();
    let w = u64::from(armed_rows_life_ticks());
    while sweep.t < big_t + b_end {
        sweep.tick(&tape, true);
    }
    sweep.l3();
    sweep.l5();
    // ★ H31, A CORRECTION OF THE TOOL: the count comes W + 16 ticks after the last tick at which a hand-over was OPEN, not
    // after T + B_end alone. A thing that the settle did not bring to rest coasts on, and it can cross in the last W ticks:
    // the rows of that hand-over are young and lawful. Where no hand-over opens after T + B_end, the count comes at the same
    // tick as before H31. At the bound the count is read all the same, so a hand-over that never ends stays red.
    let settled = big_t + b_end;
    while sweep.t < (settled.max(sweep.open_at) + w + 16).min(settled + CENSUS_WAIT_MAX_TICKS) {
        sweep.tick(&tape, true);
    }
    sweep.l4();
    sweep.l6();
    sweep.l7();
    sweep.tick_reds();
    for thing in &sweep.things {
        sweep.readings.push(format!(
            "{}: {} crossings; the largest drawn step {:.3} m at tick {}{}",
            thing.name,
            thing.crossings,
            thing.drawn_most.0,
            thing.drawn_most.1,
            thing
                .ended
                .as_ref()
                .map_or_else(String::new, |(at, why)| format!(
                    "; ended at tick {at}: {why}"
                )),
        ));
    }
    let turns: Vec<u64> = sweep.clients.iter().map(|c| c.motion.turns).collect();
    sweep.readings.push(format!(
        "T = {big_t}, B_end = {b_end}, W = {w}; quick turns by client {turns:?}; ticks {}",
        sweep.steps
    ));
    let outcome = Outcome {
        rig,
        seed,
        tape,
        reds: std::mem::take(&mut sweep.reds),
        accounted: std::mem::take(&mut sweep.accounted),
        readings: std::mem::take(&mut sweep.readings),
    };
    (outcome, sweep)
}

/// ★ H28 (F8-5; the step 1 plan's §3.99 item 6; the track's decision under PH30): THE TICK OF THE HULL'S RETURN. In a run
/// of `seed` with no fault, the first tick at which System 7's shard simulates the hull after the galaxy's shard did. A
/// run with a fault is the same run up to the fault's tick (the fabric draws each delivery from one seeded stream), so a
/// crash at the next tick meets the hull just after System 7 adopted it, whatever traffic a later change adds. `None`
/// where the hull does not come back within the motion.
fn hull_return_tick(seed: u64) -> Option<u64> {
    let mut sweep = Sweep::boot_hull(seed);
    sweep.seed_crate();
    let hull = sweep
        .things
        .iter()
        .position(|thing| thing.kind == Kind::Hull)?;
    let mut left = false;
    while sweep.t < MOTION_TICKS {
        let t = sweep.t;
        sweep.tick(&[], false);
        let at = sweep.hull_at();
        match sweep.where_is(hull, at).map(|w| w.node) {
            Some(GALAXY) => left = true,
            Some(SHARD) if left => return Some(t),
            _ => {}
        }
    }
    None
}

/// ★ N7's TAPE (H28): System 7's shard crashes at the tick after the hull's return, for 19 ticks.
fn n7_tape(seed: u64) -> Vec<Fault> {
    let back =
        hull_return_tick(seed).expect("the hull comes back to System 7 in the run with no fault");
    vec![Fault::Crash {
        node: SHARD,
        at: back + 1,
        ticks: 19,
    }]
}

/// ★ F7-7 (ruling PH72; the step 1 plan's §3.102 item 4, gate 5; the track's decision under PH30, as H28 aims N7's
/// crash): THE WALKER'S COMMIT INTO THE PLANET AND ITS PROMOTE. In a run of `seed` on the planet rig with no fault: (a)
/// the first tick at which the walker's record names the planet's shard after it named System 7's shard (the commit of a
/// crossing into the planet), and (b) the first tick after (a) at which the planet's shard simulates the walker (its
/// owned copy). A run with a fault is the same run up to the fault's tick, so a death at the next tick meets the walker
/// in that step of its hand-over. `None` where the walker does not come back into the planet within the motion.
fn walker_into_the_planet(seed: u64) -> Option<(u64, u64)> {
    let mut sweep = Sweep::boot_planet(seed);
    sweep.seed_crate();
    let walker = sweep
        .things
        .iter()
        .position(|thing| thing.kind == Kind::Player)?;
    let entity = sweep.things[walker].entity;
    let mut left = false;
    let mut commit = None;
    while sweep.t < MOTION_TICKS {
        let t = sweep.t;
        sweep.tick(&[], false);
        let holder = vd_tests::rigs::head_of(&mut sweep.topo, DirectoryKey::Entity(entity))
            .map(|record| record.authority.node());
        match (holder, commit) {
            (Some(SHARD), None) => left = true,
            (Some(DEST), None) if left => commit = Some(t),
            _ => {}
        }
        if let Some(at) = commit
            && sweep.hold_on(DEST, Kind::Player, entity).simulates
        {
            return Some((at, t));
        }
    }
    None
}

/// ★ F7-7 (gate 5): the first seed of the planet rig's default part 0 and on whose walker comes back into the planet
/// within the motion, with its two ticks ([`walker_into_the_planet`]).
fn dd_player_seed() -> (u64, (u64, u64)) {
    let first = DEFAULT_BASE ^ (1 << 32);
    (first..first + 16)
        .find_map(|seed| walker_into_the_planet(seed).map(|ticks| (seed, ticks)))
        .expect("a walker of the planet rig comes back into the planet within the motion")
}

/// ★ F7-7 (gate 5's reading (i), CORRECTED after its first run on `5db556c5`; the step 1 plan's §3.102 item 9): in a run
/// of `seed` with `tape` (the same run as [`run_sweep`]'s, tick for tick, through the motion and the tape), the first
/// tick at or after `death` at which the walker's record names the spare and the spare simulates the walker: the
/// re-home's landing. `None` where it does not come before the motion and the tape end.
fn walker_lands_at_the_spare(seed: u64, tape: &[Fault], death: u64) -> Option<u64> {
    let mut sweep = Sweep::boot_planet(seed);
    sweep.seed_crate();
    let walker = sweep
        .things
        .iter()
        .position(|thing| thing.kind == Kind::Player)?;
    let entity = sweep.things[walker].entity;
    let tape_end = tape.iter().map(Fault::end).max().unwrap_or(0);
    while sweep.t < MOTION_TICKS.max(tape_end + 1) {
        let t = sweep.t;
        let settling = t >= MOTION_TICKS;
        sweep.tick(tape, settling);
        if (t < death) | !sweep.shards.contains_key(&SPARE) {
            continue;
        }
        let record = vd_tests::rigs::head_of(&mut sweep.topo, DirectoryKey::Entity(entity))
            .map(|record| record.authority.node());
        if (record == Some(SPARE)) && sweep.hold_on(SPARE, Kind::Player, entity).simulates {
            return Some(t);
        }
    }
    None
}

/// ★ G-DD-PLAYER (F7-7; ruling PH72; the step 1 plan's §3.102 item 4, gate 5; written before its run): the planet's
/// shard dies for good at the tick after `aimed`, and the spare takes the planet 60 ticks after the death. Required: (i)
/// ★ CORRECTED after the first run (§3.102 item 9; the first form, "at the run's end the spare simulates the walker",
/// FAILED AS WRITTEN: the walker walks on after its re-home and crosses back into System 7): at a tick after the death
/// the walker's record names the spare and the spare simulates the walker (the re-home's landing,
/// [`walker_lands_at_the_spare`]); (ii) and (iii) every red is "N2" (no red of L1, L2, L3 or L5 names the walker, and
/// each other red is N2, the walker's stale picture, registered, P7).
fn g_dd_player(aimed: impl Fn((u64, u64)) -> u64, gate: &str) {
    let (seed, ticks) = dd_player_seed();
    let at = aimed(ticks) + 1;
    let tape = vec![Fault::Death { node: DEST, at }];
    let landed = walker_lands_at_the_spare(seed, &tape, at);
    let (outcome, _) = run_sweep(Net::Shipped, Rig::Planet, seed, Some(tape));
    println!("{}", report(&outcome));
    println!(
        "  reading [{gate}]: seed {seed:#x}, the commit and the promote at {ticks:?}, the death at {at}, the re-home's \
         landing at the spare at {landed:?}"
    );
    let items: Vec<String> = outcome.reds.iter().map(item_of).collect();
    let other: Vec<&String> = items.iter().filter(|item| item.as_str() != "N2").collect();
    assert_eq!(
        (landed.is_some(), other),
        (true, Vec::<&String>::new()),
        "[{gate}] seed {seed:#x}, the commit and the promote at {ticks:?}, the death at {at}: (i) the re-home lands the \
         walker at the spare (at tick {landed:?}); (ii, iii) every red is N2: items {items:?}"
    );
}

/// Run one seed and catch a panic of the harness or of a node as a red.
fn run_caught(net: Net, rig: Rig, seed: u64, tape: Option<Vec<Fault>>) -> Outcome {
    let tape_seen = tape.clone().unwrap_or_else(|| {
        draw_tape(
            seed,
            &tape_shards(rig),
            if rig == Rig::Hull { 2 } else { 1 },
            &classes(),
        )
    });
    match catch_unwind(AssertUnwindSafe(|| run_seed(net, rig, seed, tape))) {
        Ok(outcome) => outcome,
        Err(payload) => {
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_else(|| "a panic with no text".to_owned());
            Outcome {
                rig,
                seed,
                tape: tape_seen,
                reds: vec![Red {
                    law: "P0",
                    text: format!("the run panicked: {text}"),
                }],
                accounted: Vec::new(),
                readings: Vec::new(),
            }
        }
    }
}

/// ★ H14, THE ITEM OF A RED (stated before its first use; the step 1 plan's §3.88): the class that the run's classing
/// gives a red — "N1", "N2", "L2-hull", "L2-crate", "L2-player", "L4-far-ghost", "L4-holders", "L4-copies",
/// "L4-not-gone", "L1", "L3", "L5-none", "L5-stick", or the law with "-other".
fn item_of(red: &Red) -> String {
    let text = red.text.as_str();
    if text.starts_with("N1, an id minted again") {
        return "N1".to_owned();
    }
    if text.starts_with("N2, a stale picture") {
        return "N2".to_owned();
    }
    let item = match red.law {
        "L2" => match text.split(':').next() {
            Some("the hull") => "L2-hull",
            Some("the crate") => "L2-crate",
            _ => "L2-player",
        },
        "L4" if text.contains("keeps a copy on") & text.contains("from the seam") => "L4-far-ghost",
        "L4" if text.contains("simulating holders") => "L4-holders",
        "L4" if text.contains("copies at tick") => "L4-copies",
        "L4" if text.contains("is not gone") => "L4-not-gone",
        "L1" | "L3" | "L6" | "L7" => red.law,
        "L5" if text.contains("no live shard") => "L5-none",
        "L5" if text.starts_with("the login of client") => "L5-login",
        "L5" => "L5-stick",
        law => return format!("{law}-other"),
    };
    item.to_owned()
}

/// ★ THE MINIMIZER: drop each fault in turn while a red of the same item still comes (H14: the item and not only its
/// law, so that a pinned tape shows its own fault); the smallest red tape.
fn minimize(net: Net, rig: Rig, seed: u64, tape: Vec<Fault>, item: &str) -> Vec<Fault> {
    let mut tape = tape;
    let mut i = 0;
    while i < tape.len() {
        let mut shorter = tape.clone();
        shorter.remove(i);
        let outcome = run_caught(net, rig, seed, Some(shorter.clone()));
        if outcome.reds.iter().any(|red| item_of(red) == item) {
            tape = shorter;
        } else {
            i += 1;
        }
    }
    tape
}

/// The report of one seed.
fn report(outcome: &Outcome) -> String {
    let classes: String = outcome.tape.iter().map(Fault::class).collect();
    let mut text = format!(
        "[G-SWEEP] {:?} rig, seed {:#x}: tape [{classes}] {:?}",
        outcome.rig, outcome.seed, outcome.tape
    );
    for red in &outcome.reds {
        text.push_str(&format!("\n  RED {}: {}", red.law, red.text));
    }
    for loss in &outcome.accounted {
        text.push_str(&format!("\n  accounted: {loss}"));
    }
    for reading in &outcome.readings {
        text.push_str(&format!("\n  reading: {reading}"));
    }
    text
}

/// The seeds of one part of one rig.
fn seeds_of(rig: Rig, part: u64) -> Vec<u64> {
    if let Ok(one) = std::env::var("VD_SWEEP_SEED") {
        let seed = u64::from_str_radix(one.trim_start_matches("0x"), 16)
            .expect("VD_SWEEP_SEED is a hex number");
        return if part == 0 { vec![seed] } else { Vec::new() };
    }
    let base = std::env::var("VD_SWEEP_BASE")
        .ok()
        .and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok())
        .unwrap_or(DEFAULT_BASE);
    let n = std::env::var("VD_SWEEP_N")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(DEFAULT_N);
    let rig_base = match rig {
        Rig::Hull => base,
        Rig::Planet => base ^ (1 << 32),
    };
    (0..n).map(|i| rig_base + part * n + i).collect()
}

/// ★ G-SWEEP: run the seeds of one part of one rig; every red is printed with its seed and its tape, and the part fails
/// when any seed is red.
fn sweep(rig: Rig, part: u64) {
    sweep_over(Net::Shipped, rig, part, 0, |_| false);
}

/// ★ G-SWEEP-HANGS (H33; F8-16b, ruling PH83; the step 1 plan's §3.124 part A2 item 4): the same, and any computer of the rig
/// hangs, 1 to 4 times for up to five seconds. The seeds are its own. (`VD_SWEEP_CLASSES=abcdefg` with `VD_SWEEP_SEED` replays
/// one in the parts without hangs.)
///
/// **Example.** The orchestrator's computer reads a slow disk for four seconds, a crate is on its way into System 7, and one
/// second later the galaxy's computer does the same. Nobody holds the crate twice, and it is not lost.
fn sweep_with_hangs(rig: Rig, part: u64) {
    sweep_over(Net::Shipped, rig, part, 1 << 33, |_| true);
}

/// ★ G-SWEEP-REAPER (H43; F8-16c, ruling PH83; the step 1 plan's §3.125): the same with D-3's shipped lease reaper
/// ([`Net::WithTheReaper`]), and in each second seed any computer hangs too. The seeds are its own: a printed seed is replayed in
/// these parts by `VD_SWEEP_SEED` with its bit 34 turned.
///
/// **Example.** A pilot flies toward the galaxy while the cable of System 7's computer is out for twelve seconds. At seven the
/// reaper takes the pilot for lost. Behind the heal the pilot crosses into the galaxy, and no mark of them stands.
fn sweep_with_the_reaper(rig: Rig, part: u64) {
    sweep_over(Net::WithTheReaper, rig, part, 1 << 34, |seed| seed % 2 == 1);
}

/// The seeds of one part on the network `net`, each with `bits` turned, and with hangs where `hangs` says so.
fn sweep_over(net: Net, rig: Rig, part: u64, bits: u64, hangs: fn(u64) -> bool) {
    let minimize_reds = std::env::var("VD_SWEEP_MINIMIZE").is_ok_and(|v| v == "1");
    let mut red_seeds = Vec::new();
    let slots = if rig == Rig::Hull { 2 } else { 1 };
    for seed in seeds_of(rig, part) {
        let seed = seed ^ bits;
        let with_g = classes() + "g";
        let tape = hangs(seed).then(|| draw_tape(seed, &tape_shards(rig), slots, &with_g));
        let started = std::time::Instant::now();
        let outcome = run_caught(net, rig, seed, tape);
        println!(
            "{}\n  reading: the seed took {:.1} s",
            report(&outcome),
            started.elapsed().as_secs_f64()
        );
        if let Some(first) = outcome.reds.first() {
            if minimize_reds {
                // The item to keep: `VD_SWEEP_ITEM`, else the first red's.
                let item = std::env::var("VD_SWEEP_ITEM").unwrap_or_else(|_| item_of(first));
                let smallest = minimize(net, rig, seed, outcome.tape.clone(), &item);
                println!(
                    "[G-SWEEP] {rig:?} rig, seed {seed:#x}: the smallest tape for {item}: {smallest:?}"
                );
            }
            red_seeds.push((seed, outcome.reds.iter().map(|r| r.law).collect::<Vec<_>>()));
        }
    }
    assert!(
        red_seeds.is_empty(),
        "[G-SWEEP] {rig:?} rig, part {part}: red seeds {red_seeds:x?}",
    );
}

#[test]
fn g_sweep_the_hull_rig_part_1() {
    sweep(Rig::Hull, 0);
}

#[test]
fn g_sweep_the_hull_rig_part_2() {
    sweep(Rig::Hull, 1);
}

#[test]
fn g_sweep_the_hull_rig_part_3() {
    sweep(Rig::Hull, 2);
}

#[test]
fn g_sweep_the_planet_rig_part_1() {
    sweep(Rig::Planet, 0);
}

#[test]
fn g_sweep_the_planet_rig_part_2() {
    sweep(Rig::Planet, 1);
}

#[test]
fn g_sweep_the_planet_rig_part_3() {
    sweep(Rig::Planet, 2);
}

#[test]
fn g_sweep_hangs_the_hull_rig_part_1() {
    sweep_with_hangs(Rig::Hull, 0);
}

#[test]
fn g_sweep_hangs_the_hull_rig_part_2() {
    sweep_with_hangs(Rig::Hull, 1);
}

#[test]
fn g_sweep_hangs_the_hull_rig_part_3() {
    sweep_with_hangs(Rig::Hull, 2);
}

#[test]
fn g_sweep_hangs_the_planet_rig_part_1() {
    sweep_with_hangs(Rig::Planet, 0);
}

#[test]
fn g_sweep_hangs_the_planet_rig_part_2() {
    sweep_with_hangs(Rig::Planet, 1);
}

#[test]
fn g_sweep_hangs_the_planet_rig_part_3() {
    sweep_with_hangs(Rig::Planet, 2);
}

#[test]
fn g_sweep_reaper_the_hull_rig_part_1() {
    sweep_with_the_reaper(Rig::Hull, 0);
}

#[test]
fn g_sweep_reaper_the_hull_rig_part_2() {
    sweep_with_the_reaper(Rig::Hull, 1);
}

#[test]
fn g_sweep_reaper_the_hull_rig_part_3() {
    sweep_with_the_reaper(Rig::Hull, 2);
}

#[test]
fn g_sweep_reaper_the_planet_rig_part_1() {
    sweep_with_the_reaper(Rig::Planet, 0);
}

#[test]
fn g_sweep_reaper_the_planet_rig_part_2() {
    sweep_with_the_reaper(Rig::Planet, 1);
}

#[test]
fn g_sweep_reaper_the_planet_rig_part_3() {
    sweep_with_the_reaper(Rig::Planet, 2);
}

/// ★ S0's H20 and H21 (§3.88): THE RIGS' RE-DIALS AND D-3 SET ARE THE SHIPPED CLOUD'S AT 20 TICKS A SECOND, the reaper
/// off: the mesh's re-dials at 1, 3, 7, 15, 31, 63, 127 and 227 ticks, then every 100, the notices from the third; a
/// lease of 40 ticks renewed each 10 ticks, a re-check each 10, a self-fence after 60, a death confirmed by 3 notices
/// within 30 ticks; each validator of the shipped boot passes. ★ H32 (F8-15a, §3.118 item 3 (c) and (d)): one notice
/// for the peer, and a silent link lives 100 ticks (400 where no lease is renewed). ★ F8-1 (§3.89): so the first notice
/// comes 107 ticks after a node fell silent, D-3's reassign horizon is 140 ticks, and B_end 739 ticks (639 before
/// F8-15a, 539 before F8-1). The pins' network differs in the two things of H32 alone.
///
/// **Example.** A cut hides the galaxy's shard from the orchestrator. The galaxy pauses its realm 60 ticks after its
/// last confirmation, the orchestrator confirms the galaxy's death 131 ticks after the cut, and a hand-over toward the
/// galaxy waits until 247 ticks after the cut, then its rule acts at the next deadline.
#[test]
fn g_sweep_the_rigs_run_the_shipped_redials_and_d3() {
    let redial = mesh_redial(RIG_TICK_HZ);
    assert_eq!(
        (redial.fires.clone(), redial.then_every, redial.first_notice),
        (vec![1, 3, 7, 15, 31, 63, 127, 227], 100, 3)
    );
    assert_eq!(
        (redial.link_lives, redial.each_lane),
        (100, false),
        "the link's life, one notice for the peer"
    );
    assert_eq!(
        Net::OfThePins.redial(),
        vd_harness::fabric::Redial {
            link_lives: 0,
            each_lane: true,
            ..redial.clone()
        },
        "the network of the pinned tapes"
    );
    assert_eq!(
        mesh_redial_without_leases(RIG_TICK_HZ),
        vd_harness::fabric::Redial {
            link_lives: 400,
            ..redial
        },
        "the link's life where no lease is renewed"
    );
    let d3 = rig_d3();
    let directory = d3.directory;
    assert_eq!(
        (
            directory.lease_ttl_ticks,
            directory.lease_renew_interval_ticks,
            directory.self_fence_grace_ticks,
            directory.max_self_fence_grace_ticks,
            directory.reaper_interval_ticks,
            directory.recovery_grace_ticks,
        ),
        (40, 10, 60, 100, 0, 80)
    );
    assert_eq!(d3.liveness.n_consecutive_unreachable, 3);
    assert_eq!(
        (d3.renew_ticks, d3.recheck_ticks, d3.self_fence_grace_ticks),
        (10, 10, 60)
    );
    assert_eq!(directory.validate(), Ok(()), "the directory's orderings");
    assert_eq!(d3.liveness.validate(), Ok(()), "the liveness");
    assert_eq!(
        vd_sim::directory::validate_self_fence_cadence(d3.self_fence_grace_ticks, d3.recheck_ticks),
        Ok(()),
        "the self-fence's cadence"
    );
    assert!(
        (vd_tests::stub_config().tick_dt_s * f64::from(RIG_TICK_HZ) - 1.0).abs() < 1.0e-12,
        "the rigs' tick rate"
    );
    assert_eq!(
        (
            death_first_notice_after(),
            death_confirmed_after(),
            directory.reassign_horizon_ticks(),
            b_end()
        ),
        (107, 131, 140, 739)
    );
}

/// The unused constants of the rig, named so the build reads them (the planet rig's star system shell).
#[allow(dead_code)]
const _PLANET_SYSTEM_SHELL_M: f64 = PLANET_SYSTEM_SHELL_M;

/// ★ (aaaa), THE ANCHOR AFTER A NEW LIFE (§3.87 section 5: settled before the first run, with its red runs; the step 1
/// plan's §3.88). A crate arrives in the planet. The planet's shard stops after its acknowledgement and before its
/// promote, and starts again 10 ticks later (a new life). System 7's shard ships the crate again from its `Departing`
/// copy, and the new life lands it. At rest the harness's quiescent law of a loose thing
/// (`verify_transient_authority_held_excluding`, per holder since S0) is read, with the new life's lease, the crate's
/// anchor and the count of abandons.
///
/// PREDICTED before the run (today's directory): the crate is held once, by the new life of the planet's shard,
/// anchored at Fence(1); the new life holds the planet at Fence(1), the fence of the hand-over (a restart keeps its
/// record, so (aaaa)'s premise does not hold today); no abandon; the law holds. ADDED after the first run (a reading
/// of the path, its anti-vacuity): System 7's shard counts at least one re-ship.
///
/// **Example.** A crate of ore drifts from System 7 into the planet. The planet's computer stops while the crate is on
/// its way in and starts again. System 7 sends the crate again, and it lands on the planet.
#[test]
fn g_sweep_aaaa_the_anchor_after_a_new_life() {
    let mut sweep = Sweep::boot_planet(0x5eed_aaaa);
    sweep.seed_crate();
    let entity = sweep.things[sweep.things.len() - 1].entity;
    let arriving = sweep.step_until(1_200, |s| {
        world_of(&mut s.topo, SHARD)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&entity)
            .is_some_and(|t| matches!(t.status, vd_sim::stub::TransientStatus::Arriving { .. }))
    });
    assert!(arriving, "the fixture: the crate arrives in the planet");
    let crash = Fault::Crash {
        node: SHARD,
        at: 0,
        ticks: 10,
    };
    sweep.start_of(crash);
    for _ in 0..10 {
        sweep.step();
    }
    sweep.end_of(crash);
    let held = sweep.step_until(2_000, |s| {
        let live = s.live_shards();
        live.into_iter()
            .any(|node| s.hold_on(node, Kind::Crate, entity).simulates)
            && live_sagas(&mut s.topo) == 0
    });
    for _ in 0..u64::from(armed_rows_life_ticks()) + 16 {
        sweep.step();
    }
    let holders: Vec<NodeId> = sweep
        .live_shards()
        .into_iter()
        .filter(|node| sweep.hold_on(*node, Kind::Crate, entity).copy)
        .collect();
    let dead = sweep.topo.dead_nodes();
    let reports = sweep.topo.inspect_all();
    let lease: Vec<(RealmId, Fence)> = reports
        .iter()
        .filter(|(node, _)| *node == SHARD)
        .flat_map(|(_, report)| report.held_realms.clone())
        .collect();
    let anchor: Vec<(EntityId, Fence)> = reports
        .iter()
        .flat_map(|(_, report)| report.owned_transients.clone())
        .collect();
    let abandons = dest_unreachable_resolutions(&mut sweep.topo);
    let reshipped = vd_tests::rigs::stats(&mut sweep.topo, DEST).transient_re_solicits_reshipped;
    let law = vd_harness::oracle::verify_transient_authority_held_excluding(&reports, &dead);
    println!(
        "[G-SWEEP (aaaa)] held again {held}; holders {holders:?}; the planet's lease {lease:?}; the anchors {anchor:?}; \
         abandons {abandons}; System 7's re-ships {reshipped}; the law {law:?}; accounted {:?}",
        sweep.accounted
    );
    assert!(held, "the crate is held again");
    assert_eq!(holders, vec![SHARD], "one holder, the new life");
    assert_eq!(abandons, 0, "no abandon");
    assert!(
        reshipped >= 1,
        "the fixture: System 7 shipped the crate again"
    );
    law.expect("HR2's quiescent law of a loose thing holds after a new life");
}

// ── THE PINNED RED SEEDS (S0; the step 1 plan's §3.88) ──────────────────────────────────────────────────────────────
// Each is a seed of the sixth run with its smallest tape (the minimizer keeps the red's item, H14). Each is red today
// and passes when its item's cure lands (the close's (c)); vd-tests never deletes a scenario.

/// ★ A PINNED RED SEED: run `seed` of `rig` with its smallest `tape`, print the report, and pass only with no red. ★
/// H32: a tape shows its defect on the network of its day, so it runs there ([`Net::OfThePins`]).
fn pinned(rig: Rig, seed: u64, tape: Vec<Fault>) {
    pinned_on(Net::OfThePins, rig, seed, tape);
}

/// [`pinned`] on the network `net`: a pin since F8-16 runs on the shipped one.
fn pinned_on(net: Net, rig: Rig, seed: u64, tape: Vec<Fault>) {
    let outcome = run_caught(net, rig, seed, Some(tape));
    println!("{}", report(&outcome));
    let items: Vec<String> = outcome.reds.iter().map(item_of).collect();
    assert!(
        items.is_empty(),
        "[G-SWEEP pin] {rig:?} rig, seed {seed:#x}: red items {items:?}"
    );
}

/// ★ PINNED N1, AN ID MINTED AGAIN (class 2; its landing form). The planet's shard crashes and comes back with its file.
/// Its new life mints its players' ids from the same start as its first life, so a new player lands with the id of a
/// player that the first life made. **Example.** A player logs in on the home planet after its computer started again,
/// and the game gives that player the id of another player. Red until N1's cure (a life's mint starts from the life's
/// own draw).
#[test]
fn g_sweep_pin_n1_a_restarted_shard_gives_a_new_player_an_old_id() {
    pinned(
        Rig::Planet,
        0x4_eed0_0056,
        vec![Fault::Crash {
            node: SHARD,
            at: 1054,
            ticks: 54,
        }],
    );
}

/// ★ PINNED N1, ITS SECOND FORM (class 2; L5 reads the login that never lands, H15): System 7's shard crashes and comes
/// back. A new login there gets the id of the
/// pilot, whose directory record holds that id, so the login is never granted and its client never plays. **Example.**
/// A player logs in after System 7's computer started again and waits for ever on the loading screen. Red until N1's
/// cure.
#[test]
fn g_sweep_pin_n1_a_login_with_an_old_id_is_never_granted() {
    pinned(
        Rig::Hull,
        0x5_eed0_006d,
        vec![Fault::Crash {
            node: SHARD,
            at: 254,
            ticks: 52,
        }],
    );
}

/// ★ PINNED N2, A STALE PICTURE AFTER ITS OWNER WENT DOWN (class 4): the galaxy's shard crashes. A copy that shows a
/// player there (a Ghost) stays on another shard, because only the crashed owner knew to remove it. **Example.** After
/// the galaxy's computer starts again, System 7 still shows a frozen picture of a player at the seam. Red until N2's
/// cure (a Ghost retires when its source goes silent).
#[test]
fn g_sweep_pin_n2_a_stale_picture_after_its_owner_crashed() {
    pinned(
        Rig::Hull,
        0x5_eed0_0067,
        vec![Fault::Crash {
            node: GALAXY,
            at: 661,
            ticks: 40,
        }],
    );
}

/// ★ PINNED N2, THE SAME ON A DEATH (class 4): System 7's second shard of the planet rig dies for good, and the spare
/// takes its realm. A Ghost of a player stays on the planet's shard. Red until N2's cure.
#[test]
fn g_sweep_pin_n2_a_stale_picture_after_its_owner_died() {
    pinned(
        Rig::Planet,
        0x4_eed0_000e,
        vec![Fault::Death {
            node: DEST,
            at: 708,
        }],
    );
}

/// ★ PINNED N2 AT A RE-HOME (class 4; F8-7, the step 1 plan's §3.107 item 4, gate 7; N2's form 2): the walker's hand-over
/// from System 7 down into the planet's realm reaches its Swapping step after tick 1066, and then the planet's shard dies
/// for good. The spare shard takes the planet's realm, and a re-home lands the walker there at a newer fence; the spare
/// registers System 7's copy at that fence, which never meets the copy's own. **Example.** A player walks from System 7
/// down into the home planet's realm, and the planet's computer dies. The player lands on the planet's spare computer,
/// and System 7's computer keeps a frozen picture of the player at the planet's edge. Red until F8-7.
#[test]
fn g_sweep_pin_n2_at_a_re_home_at_a_newer_fence() {
    pinned(
        Rig::Planet,
        0x4_eed0_0105,
        vec![Fault::AtStep {
            step: "Swapping",
            after: 1066,
            what: AtStep::Death { party: Party::Dest },
        }],
    );
}

/// ★ PINNED, THE OWNER'S NEW LIFE KEEPS THE COPY (F8-7, the step 1 plan's §3.107 item 4, gate 8; N2's form 3): System 7's
/// shard crashes at tick 1160 for 38 ticks while the walker stands 3 m inside it; the galaxy keeps its copy of the walker
/// at the seam. System 7's new life takes the walker again at the same fence and registers the galaxy's copy again, so
/// the copy is lawful. **Example.** System 7's computer restarts while a player stands 3 m from the galaxy's edge; the
/// galaxy still shows the player at the edge, as it must. Red on `61235d27` by the sweep's check alone; green with H30.
#[test]
fn g_sweep_pin_n2_the_owners_new_life_keeps_the_copy() {
    pinned(
        Rig::Hull,
        0x5_eed0_00b3,
        vec![Fault::Crash {
            node: SHARD,
            at: 1160,
            ticks: 38,
        }],
    );
}

/// ★ PINNED N3, A HULL LOST AT ITS PROMOTE (class 1, a loss): the orchestrator crashes for 36 ticks one tick after the
/// hull's crossing from the galaxy into System 7 commits. The rebuilt orchestrator drives the hand-over again: the galaxy
/// demotes and lets the hull go, and System 7's shard, which never got the hull, acknowledges the hull's promote with no
/// hull. **Example.** A pilot flies a ship into System 7 while the orchestrator restarts, and the ship is gone. Red until
/// F7-1 (a promote is acknowledged only where the shard holds the thing). ★ RE-PINNED on the thirteenth run's build
/// (H22): the first tape (the hull's realm cut off, then System 7's crash; hull seed 0x5eed000e0) is green on the D-3
/// rigs (H21), because the hull realm's shard self-fences during its cut and the crossings that follow differ.
#[test]
fn g_sweep_pin_n3_a_hull_lost_at_its_promote() {
    pinned(
        Rig::Hull,
        0x5_eed0_0071,
        vec![Fault::OrchCrash { at: 66, ticks: 36 }],
    );
}

/// ★ PINNED N4, A FAR PICTURE AFTER A LATE CROSSING (class 4): the walker's hand-over out of the planet's realm into
/// System 7 waits while System 7's shard is cut from every link (from tick 696, for 355 ticks) and crashes (from tick
/// 704, for 44 ticks). The gateway's link to the planet's shard stays whole, so the walker's client still moves the
/// walker there, past the seam. When System 7 comes back, the walker crosses late, far past the seam, and the planet's
/// shard keeps its picture out of the seam's reach (19.4 m from the seam). **Example.** A player walks out of the home
/// planet's realm while System 7's computer cannot answer, and a picture of that player stays on the planet, 19 m past
/// the realm's edge. Red until its cure (the band's anchor at the seam).
///
/// ★ H29, RE-PINNED AT F8-6's BUILD (the step 1 plan's §3.100 item 9): the first tape (hull seed 0x5eed00005, the
/// gateway cut off from the orchestrator at tick 843 for 221 ticks) is green on F8-6's build. The gateway pauses its
/// sessions at tick 899 (F8-3), so the walker's input stops. Before F8-6 the walker walked on at its last stick (N12)
/// and left its picture 25.3 m from the seam; on F8-6's build it stands from tick 904, 7.8 m past the seam, and its
/// picture stays inside the seam's reach. The new tape is the smallest tape for N4 of planet seed 0x4eed0002c (red by
/// N4 in the sweep's runs 25 and 26). Its first fault cuts the planet's shard from the orchestrator during the walker's
/// earlier hand-over into the planet (from tick 329, for 304 ticks).
#[test]
fn g_sweep_pin_n4_a_far_picture_after_a_late_crossing() {
    pinned(
        Rig::Planet,
        0x4_eed0_002c,
        vec![
            Fault::AtStep {
                step: "Demoting",
                after: 214,
                what: AtStep::CutFromOrch {
                    party: Party::Dest,
                    ticks: 304,
                },
            },
            Fault::AtStep {
                step: "Cutting",
                after: 525,
                what: AtStep::Isolate {
                    party: Party::Dest,
                    ticks: 355,
                },
            },
            Fault::AtStep {
                step: "Promoting",
                after: 683,
                what: AtStep::Crash {
                    party: Party::Dest,
                    ticks: 44,
                },
            },
        ],
    );
}

/// ★ PINNED N5, A PLAYER LOST AT ITS PROMOTE BEHIND A CUT GATEWAY (class 1, a loss): a new walker crosses into the
/// galaxy while the gateway cannot reach the galaxy's shard. The galaxy acknowledges the promote with no live player,
/// and the hand-over releases the source. **Example.** A player flies into the galaxy during a network fault and is
/// gone. Red until F7-1 (a promote is acknowledged only where the thing is promoted; the frames count only after the
/// commit).
#[test]
fn g_sweep_pin_n5_a_player_lost_behind_a_cut_gateway() {
    pinned(
        Rig::Hull,
        0x5_eed0_007e,
        vec![
            Fault::Relog {
                slot: 0,
                at: 83,
                ticks: 40,
            },
            Fault::Cut {
                a: GATEWAY,
                b: GALAXY,
                at: 519,
                ticks: 393,
            },
        ],
    );
}

/// ★ PINNED N5, A PLAYER LOST WHEN THE GALAXY'S SHARD CRASHES AT ITS PROMOTE (class 1, a loss; (tttt) and (dd) RUN).
/// It shows N2 too (the crashed galaxy's picture stays on System 7). Red until F7-1 and N2's cure.
#[test]
fn g_sweep_pin_n5_a_player_lost_when_the_galaxy_crashes() {
    pinned(
        Rig::Hull,
        0x5_eed0_00d0,
        vec![
            Fault::Relog {
                slot: 0,
                at: 56,
                ticks: 28,
            },
            Fault::Crash {
                node: GALAXY,
                at: 730,
                ticks: 30,
            },
        ],
    );
}

/// ★ PINNED N5, A PLAYER LOST WHEN SYSTEM 7'S SHARD CRASHES AT ITS PROMOTE (class 1, a loss). It shows N1 too (System
/// 7's new life gives a new player the pilot's id). Red until F7-1 and N1's cure.
#[test]
fn g_sweep_pin_n5_a_player_lost_when_system_7_crashes() {
    pinned(
        Rig::Hull,
        0x5_eed0_009d,
        vec![
            Fault::Relog {
                slot: 0,
                at: 393,
                ticks: 19,
            },
            Fault::Crash {
                node: SHARD,
                at: 969,
                ticks: 44,
            },
        ],
    );
}

/// ★ PINNED (ssss), A HAND-OVER THAT NEVER ENDS (class 3): the gateway cannot reach the galaxy's shard for 306 ticks.
/// A promote's hand-over waits for ever. Red until (ssss)'s cure.
#[test]
fn g_sweep_pin_ssss_a_hand_over_that_never_ends() {
    pinned(
        Rig::Hull,
        0x5_eed0_00f1,
        vec![Fault::Cut {
            a: GATEWAY,
            b: GALAXY,
            at: 251,
            ticks: 306,
        }],
    );
}

/// ★ PINNED (tttt), A HAND-OVER THAT WAITS AFTER ITS DESTINATION CRASHED (class 3, F6-5): System 7's shard crashes
/// just after a crate's promote reached it, and comes back 20 ticks later. The hand-over waits for a promote reply that
/// never comes. **Example.** A crate floats from the home planet's realm into System 7 as System 7's computer starts
/// again, and the crate's hand-over never ends. Red until F6-5's cure.
#[test]
fn g_sweep_pin_tttt_a_hand_over_waits_after_its_destination_crashed() {
    pinned(
        Rig::Planet,
        0x4_eed0_0021,
        vec![Fault::Crash {
            node: DEST,
            at: 92,
            ticks: 20,
        }],
    );
}

/// ★ PINNED N6, A HULL LOST TO THE REAPER OF A DEAD SHARD (class 1, a loss): System 7's shard dies just after the
/// hull's crossing into System 7 committed. The reaper revokes every key that names the dead node, the hull's key with
/// them, while the hand-over still owns the hull. The re-home then finds no record, and the hull's bytes are lost.
/// **Example.** A pilot flies a ship into System 7 as System 7's computer dies, and the ship is gone. Red until N6's
/// cure (a reaper leaves a key that a live hand-over owns).
#[test]
fn g_sweep_pin_n6_a_hull_lost_to_the_reaper_of_a_dead_shard() {
    pinned(
        Rig::Hull,
        0x5_eed0_011a,
        vec![Fault::Death {
            node: SHARD,
            at: 827,
        }],
    );
}

/// ★ PINNED N7, A STICK STRANDED BY A NEW LIFE (class 3): System 7's shard adopts the hull and crashes in the next tick,
/// for 19 ticks. Its new life plants the hull again from its file, but it does not owe the hull its lineage any more,
/// so the hull's realm still names the galaxy as its parent. System 7 refuses each drive of the hull as misrouted, and
/// the pilot's stick never moves the hull again. **Example.** A pilot flies a ship into System 7 as System 7's computer
/// starts again, and the ship does not answer the pilot's stick any more. Red until N7's cure (a new life owes the
/// lineage of each child that it plants again from its file).
///
/// ★ H27, RE-AIMED AT F7-4's BUILD (the step 1 plan's §3.96 item 8): F7-4 changes the traffic of a run, and the fabric
/// draws each delivery from one seeded stream, so the hull now leaves System 7 at tick 612 and comes back at tick 684.
/// The crash moved from tick 614 to tick 685, the tick after that adoption.
///
/// ★ H28, THE PIN AIMS BY ITSELF (F8-5; the step 1 plan's §3.99 items 6 and 9): the crash comes at the tick after the
/// hull's first return that a run with no fault finds ([`n7_tape`]), so a later change of the traffic cannot move the
/// crash away from its form. On `1b5e51e4` the hull comes back to System 7 at ticks 67, 392 and 684, so the crash moved
/// from tick 685 to tick 68; the pin's red stayed its own item, L5-stick (N2 does not come: the walker is not in System 7
/// at tick 68).
#[test]
fn g_sweep_pin_n7_a_stick_stranded_by_a_new_life() {
    pinned(Rig::Hull, 0x5_eed0_00c5, n7_tape(0x5_eed0_00c5));
}

/// ★ G-N7-STICK (F8-5; the step 1 plan's §3.99 item 6): N7's form on the sweep's real path, aimed by H28 — System 7's
/// shard crashes at the tick after the hull's return, for 19 ticks, and its new life plants the hull again from its file.
/// Its claims: (i) THE FORM, the new life refuses at least one drive of the hull as misrouted (the hull did not hear the
/// old life's statement); (ii) THE CURE, the new life states the hull's lineage at least once; (iii) THE STICK, no
/// "L5-stick" red; (iv) NO LOSS AND NO DOUBLE, no "L1", "L2-…" or "L5-none" red; (v) any other red is "N2" (the
/// walker's (cc) loss, registered, P7). **Example.** A pilot flies a ship back into System 7 as System 7's computer
/// starts again; the new life tells the ship that it is in System 7, and the ship answers the stick again. Predicted on
/// `1b5e51e4`: FAILS at (ii) and (iii).
#[test]
fn g_n7_stick_a_new_life_tells_the_hull_where_it_is_and_the_stick_moves_it() {
    let seed = 0x5_eed0_00c5;
    let (outcome, mut sweep) = run_sweep(Net::Shipped, Rig::Hull, seed, Some(n7_tape(seed)));
    println!("{}", report(&outcome));
    let stats = world_of(&mut sweep.topo, SHARD)
        .resource::<vd_sim::stub::StubStats>()
        .clone();
    let items: Vec<String> = outcome.reds.iter().map(item_of).collect();
    let other: Vec<&String> = items.iter().filter(|item| item.as_str() != "N2").collect();
    assert_eq!(
        (
            stats.child_drive_misrouted >= 1,
            stats.lineage_stated >= 1,
            other
        ),
        (true, true, Vec::<&String>::new()),
        "[G-N7-STICK] the form (a misrouted drive at the new life: {}), the cure (its statements: {}) and no red but N2: \
         items {items:?}",
        stats.child_drive_misrouted,
        stats.lineage_stated,
    );
}

/// ★ G-DD-PLAYER (a) (F7-7; ruling PH72; the step 1 plan's §3.102 item 4, gate 5): the planet's shard dies at the tick
/// after the walker's commit into the planet (its record names the planet's shard, and the promote has not landed).
/// Required: as [`g_dd_player`]. PREDICTED on `5db556c5`: PASSES (D-37's cell 2, F7-1's frame, F8-1 and F8-2: the
/// re-home lands the walker at the spare, from the bytes and the place that System 7 flushed).
///
/// **Example.** A player walks from System 7 down into the home planet, and the planet's computer dies right after the
/// commit. Another computer takes the planet, and the player lands there.
#[test]
fn g_dd_player_a_the_planet_dies_after_the_commit_into_it() {
    g_dd_player(|(commit, _)| commit, "G-DD-PLAYER (a)");
}

/// ★ G-DD-PLAYER (b) (F7-7; ruling PH72; the step 1 plan's §3.102 item 4, gate 5): the planet's shard dies at the tick
/// after it first simulates the walker that crossed into it (its promote landed). Required: as [`g_dd_player`].
/// PREDICTED on `5db556c5`: PASSES.
///
/// **Example.** A player walks from System 7 down into the home planet, the planet takes the player up, and the
/// planet's computer dies in the next tick. Another computer takes the planet, and the player lands there.
#[test]
fn g_dd_player_b_the_planet_dies_after_the_promote() {
    g_dd_player(|(_, promote)| promote, "G-DD-PLAYER (b)");
}

/// ★ PINNED N9, A CRATE WAITS FOR A DEAD GALAXY (class 3; CURED by F8-1, the step 1 plan's §3.89): a crate's hand-over
/// from System 7 waits for the galaxy's adopt, and the galaxy's shard dies. Before F8-1 the dead-shard rule read the
/// pulse of the death, which ends 7 ticks after the latch, so the hand-over waited for ever (L3, L4). Since F8-1 the
/// rule reads the latch past D-3's reassign horizon: the hand-over ends by the abandon 152 ticks after the death, and
/// the crate is an accounted loss ((oooo), the owner's question Q1). **Example.** A crate floats from System 7 toward
/// the galaxy as the galaxy's computer dies. About 7.6 s later the orchestrator ends the hand-over, and System 7 drops
/// the crate.
#[test]
fn g_sweep_pin_n9_a_crate_waits_for_a_dead_galaxy() {
    pinned(
        Rig::Hull,
        0x5_eed0_0017,
        vec![Fault::AtStep {
            step: "BatchHandoff",
            after: 153,
            what: AtStep::Death { party: Party::Dest },
        }],
    );
}

/// ★ PINNED N9, A CRATE WAITS FOR A DEAD PLANET (class 3; CURED by F8-1, the step 1 plan's §3.89): the planet's shard
/// dies at the step where a crate's hand-over from System 7 into the planet waits for its adopt, as the galaxy's pin on
/// another pair of realms. Before F8-1 the hand-over waited for ever (L3, L4); since F8-1 it ends by the abandon 152
/// ticks after the death. Its tape is the first fault of the seed's tape: the minimizer's smallest tape for L3 (the
/// planet's death at tick 768) also shows N2's stale picture of the walker, so the pin takes the one fault that shows N9
/// alone. **Example.** A crate floats from System 7 down into the home planet's realm as the planet's computer dies.
/// About 7.6 s later the orchestrator ends the hand-over, and System 7 drops the crate.
#[test]
fn g_sweep_pin_n9_a_crate_waits_for_a_dead_planet() {
    pinned(
        Rig::Planet,
        0x4_eed0_0017,
        vec![Fault::AtStep {
            step: "BatchHandoff",
            after: 73,
            what: AtStep::Death { party: Party::Dest },
        }],
    );
}

/// ★ PINNED (ll), A SECOND HOLDER OF A SOURCE THAT IS CUT OFF (class 2): the orchestrator crashes for 10 ticks, and
/// later the galaxy's shard is cut off from the orchestrator for 398 ticks just after the hull's crossing into System 7
/// committed. The galaxy's order to demote waits on its lane. After its re-drive budget, the galaxy ends the crossing
/// by itself and frees its hold on the hull, so two shards simulate the hull for 20 ticks. **Example.** A pilot flies a
/// ship from the galaxy into System 7 while the galaxy's computer loses its link to the orchestrator, and the ship
/// flies on in both realms. Red until its cure in class 2 (F7-2, (ll)). ★ GREEN SINCE THE D-3 RIGS (H21; the thirteenth
/// run's build): with this tape the hull no longer crosses during the cut (it stays in the galaxy from tick 12), so the
/// form is not reached; no seed of the thirteenth run shows two holders of a hull, also 6 seeds whose F-f cut off a hull
/// hand-over's source at Demoting or Promoting. Kept as a scenario test; (ll) stays registered with F7-2 (the same
/// form as N10 for a hull).
#[test]
fn g_sweep_pin_ll_a_second_holder_of_a_source_that_is_cut_off() {
    pinned(
        Rig::Hull,
        0x5_eed0_005a,
        vec![
            Fault::OrchCrash { at: 108, ticks: 10 },
            Fault::Cut {
                a: GALAXY,
                b: ORCH,
                at: 480,
                ticks: 398,
            },
        ],
    );
}

/// ★ PINNED (ll), F7-2'S OWN EXAMPLE: A HULL WHOSE SOURCE IS CUT OFF WHILE IT FLIES OUT (class 2; F7-2, the step 1
/// plan's §3.94 item 4 (a); stated before its run): the source of a hand-over is isolated for 232 ticks from the step
/// "Demoting" (after tick 43). Predicted: the fault fires on the hull's crossing from System 7 into the galaxy; System
/// 7 pauses at its lapse and steps the hull no more, the orchestrator promotes the galaxy past the horizon, and at the
/// heal the hull's own head releases System 7's paused copy, so one shard simulates the hull at each tick. **Example.**
/// A pilot flies a ship out of System 7 into the galaxy while System 7's computer is cut off for 12 s. The ship flies
/// on in the galaxy alone, and System 7's copy stops and then goes.
#[test]
fn g_sweep_pin_ll_a_hull_whose_source_is_cut_off_while_it_flies_out() {
    pinned(
        Rig::Hull,
        0x5_eed0_0010,
        vec![Fault::AtStep {
            step: "Demoting",
            after: 43,
            what: AtStep::Isolate {
                party: Party::Source,
                ticks: 232,
            },
        }],
    );
}

/// ★ PINNED N8, A CRATE LOST WHEN THE GALAXY CANNOT CONFIRM ITS LEASE (class 1, a loss; F8-3, the step 1 plan's §3.92):
/// the galaxy's shard is cut from the orchestrator for 84 ticks at the step "Swapping" of the walker's hand-over from
/// System 7 into the galaxy. Past the grace (tick 139) the galaxy's realm fences itself and drops each loose thing that
/// it holds: the crate that floats in the galaxy. **Example.** A crate floats in the galaxy while the galaxy's computer
/// loses its link to the orchestrator for 4 s, and the crate is gone. Red until F8-3 (the lapse pauses the realm and
/// keeps its things).
#[test]
fn g_sweep_pin_n8_a_crate_lost_when_the_galaxy_cannot_confirm_its_lease() {
    pinned(
        Rig::Hull,
        0x5_eed0_0027,
        vec![Fault::AtStep {
            step: "Swapping",
            after: 57,
            what: AtStep::CutFromOrch {
                party: Party::Dest,
                ticks: 84,
            },
        }],
    );
}

/// ★ PINNED N8, A CRATE LOST WHEN SYSTEM 7 CANNOT CONFIRM ITS LEASE (class 1, a loss; F8-3): System 7's shard is cut
/// from the orchestrator for 163 ticks at the step "Demoting" of the walker's hand-over from the home planet's realm
/// into System 7. Past the grace (tick 150) System 7's realm drops the crate that floats in it, as the galaxy's pin on
/// another pair of realms. **Example.** A crate floats in System 7 while System 7's computer loses its link to the
/// orchestrator for 8 s, and the crate is gone. Red until F8-3.
#[test]
fn g_sweep_pin_n8_a_crate_lost_when_system_7_cannot_confirm_its_lease() {
    pinned(
        Rig::Planet,
        0x4_eed0_0001,
        vec![Fault::AtStep {
            step: "Demoting",
            after: 75,
            what: AtStep::CutFromOrch {
                party: Party::Dest,
                ticks: 163,
            },
        }],
    );
}

/// ★ PINNED N10, A HULL IN TWO REALMS AFTER A FALSE DEATH (class 2, a double; F8-3): the galaxy's shard is isolated for
/// 232 ticks at the step "Promoting" of the hull's crossing from System 7 into the galaxy. The orchestrator latches it
/// dead (tick 91), and the hull lands again at System 7 from its bytes (F7-1), while the galaxy's shard still steps the
/// hull. At its lapse (tick 129) the galaxy also drops the crate that floats in it (N8). **Example.** A pilot flies a
/// ship from System 7 into the galaxy while the galaxy's computer is cut off for 12 s, and the ship flies on in both
/// realms for 4 s. Red until F8-3 (the paused galaxy steps nothing, and at the heal the hull's head releases its copy).
#[test]
fn g_sweep_pin_n10_a_hull_in_two_realms_after_a_false_death() {
    pinned(
        Rig::Hull,
        0x5_eed0_0010,
        vec![Fault::AtStep {
            step: "Promoting",
            after: 43,
            what: AtStep::Isolate {
                party: Party::Dest,
                ticks: 232,
            },
        }],
    );
}

/// ★ PINNED N10, A WALKER IN TWO REALMS AFTER A FALSE DEATH (class 2, a double; F8-3): the home planet's shard is
/// isolated for 232 ticks at the step "Swapping" of the walker's crossing up into System 7. The orchestrator latches
/// the planet dead, and System 7 promotes the walker, while the planet's shard still steps it. **Example.** A player
/// walks from the home planet up into System 7 while the planet's computer is cut off for 12 s, and two copies of the
/// player move for 4 s. Red until F8-3 (the paused planet steps nothing, and at the heal the copy's head fences it).
#[test]
fn g_sweep_pin_n10_a_walker_in_two_realms_after_a_false_death() {
    pinned(
        Rig::Planet,
        0x4_eed0_0096,
        vec![Fault::AtStep {
            step: "Swapping",
            after: 27,
            what: AtStep::Isolate {
                party: Party::Source,
                ticks: 232,
            },
        }],
    );
}

/// ★ PINNED N11, A STICK THAT MOVES NOTHING AFTER A GATEWAY'S OUTAGE (class 3; F8-3): the gateway is cut from the
/// orchestrator for 307 ticks from tick 179. Past the grace the gateway fences each session for good, so after the heal
/// the walker's stick goes nowhere. **Example.** The orchestrator cannot reach the gateway for 15 s, and after that no
/// player can move. Red until F8-3 (the session's head resumes the paused session).
#[test]
fn g_sweep_pin_n11_a_stick_that_moves_nothing_after_a_gateway_outage() {
    pinned(
        Rig::Hull,
        0x5_eed0_0007,
        vec![Fault::Cut {
            a: GATEWAY,
            b: ORCH,
            at: 179,
            ticks: 307,
        }],
    );
}

/// ★ PINNED N11, A STICK THAT MOVES NOTHING AFTER A GATEWAY'S OUTAGE, ON THE PLANET (class 3; F8-3): the gateway is cut
/// from the orchestrator for 289 ticks from tick 872, on the planet's pair of realms. Past the grace (tick 930) the
/// gateway fences the session for good, and the stick goes nowhere after the heal. **Example.** The orchestrator cannot
/// reach the gateway for 14 s while a player walks on the home planet, and after that the player cannot move. Red until
/// F8-3. ★ ON F8-3's BUILD (the step 1 plan's §3.92 item 8): its N11 line is cured (the session resumes at tick 1163,
/// and the stick moves the walker), and the pin stays RED BY N4 (DEFERRED (aaaaaa), class 4): during the outage System
/// 7 holds the walker's last stick (N12, (jjjjjj)), so the walker walks on past the seam while its crossing waits for
/// the paused session, and the crossing commits at the heal 19.8 m past the seam; System 7 keeps the walker's Ghost
/// there. Red until F8-8 (the band's anchor at the seam), or until F8-6 (a held stick expires), which removes its path.
#[test]
fn g_sweep_pin_n11_a_stick_that_moves_nothing_on_the_planet_after_a_gateway_outage() {
    pinned(
        Rig::Planet,
        0x4_eed0_003f,
        vec![Fault::Cut {
            a: GATEWAY,
            b: ORCH,
            at: 872,
            ticks: 289,
        }],
    );
}

/// ★ PINNED, A DEATH THAT NOBODY NOTICED (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 1; class 3; found by the
/// wide run): the planet's shard of the planet rig dies for good, and the orchestrator hangs for 54 ticks between the first
/// and the third notice of its death. **Example.** A computer loses its power, and the orchestrator reads a slow disk in the
/// same moment. A crate that flies toward the dead computer stays with the star system. Red until G-SILENT's cure: nobody
/// noticed the death, and the crate's hand-over waited for good.
#[test]
fn g_sweep_pin_a_dead_shard_is_noticed_beside_a_hang_of_the_orchestrator() {
    pinned_on(
        Net::Shipped,
        Rig::Planet,
        0x16_eed0_028f,
        vec![
            Fault::Death {
                node: DEST,
                at: 350,
            },
            Fault::Hang {
                node: ORCH,
                at: 479,
                ticks: 54,
            },
        ],
    );
}

/// ★ PINNED, THE SAME BESIDE A SHORT HANG (class 3): System 7's shard dies for good, and the orchestrator hangs for 12 ticks,
/// 0.6 s, before the third notice. **Example.** A player walks into System 7 as its computer dies, and stands in System 7
/// again on its new computer. Red until G-SILENT's cure.
#[test]
fn g_sweep_pin_a_dead_shard_is_noticed_beside_a_short_hang() {
    pinned_on(
        Net::Shipped,
        Rig::Hull,
        0x17_eed0_05db,
        vec![
            Fault::Cut {
                a: GALAXY,
                b: ORCH,
                at: 192,
                ticks: 396,
            },
            Fault::Death {
                node: SHARD,
                at: 840,
            },
            Fault::Hang {
                node: ORCH,
                at: 966,
                ticks: 12,
            },
        ],
    );
}

/// ★ PINNED, A DELETE THAT COMES BEFORE THE ORDER TO DEMOTE (F8-16a, ruling PH83; the step 1 plan's §3.124 items 3 and 6;
/// class 4; found by the wide run): the walker's hand-over from the galaxy into System 7 commits, and in that moment the galaxy
/// is cut off for 293 ticks. System 7 takes the walker over and deletes the galaxy's copy, and behind the cut that delete
/// comes first. **Example.** G-EARLY-WORD's. Red until its cure: the galaxy kept the copy for good.
#[test]
fn g_sweep_pin_a_delete_before_the_order_to_demote() {
    pinned_on(
        Net::Shipped,
        Rig::Hull,
        0x17_eed0_000b,
        vec![
            Fault::AtStep {
                step: "Swapping",
                after: 459,
                what: AtStep::Isolate {
                    party: Party::Source,
                    ticks: 293,
                },
            },
            Fault::AtStep {
                step: "Preparing",
                after: 516,
                what: AtStep::CutFromGateway {
                    party: Party::Dest,
                    ticks: 138,
                },
            },
        ],
    );
}

// ── ★ F7-4 (ruling PH66; the step 1 plan's §3.96): D-3's net on the sweep's rig ──────────────────────────────────────

/// ★ F7-4: the ticks that G-NET-END watches after its edit (§3.96 item 5).
const NET_WATCH_TICKS: u64 = 100;

/// ★ F7-4: the most ticks from the edit to the end of the stale holder (§3.96 item 5): the renewal interval of the rig
/// (10 ticks at 20 Hz), a tick to the orchestrator, a tick back, and the tick of the edit.
const NET_END_MOST_TICKS: u64 = 13;

/// ★ F7-4: the orchestrator's directory in the sweep's rig, changed by `edit` at the orchestrator's clock: a white-box
/// edit that leaves the record as a crash window of the orchestrator leaves it, with no head and no order sent.
fn edit_directory(
    sweep: &mut Sweep,
    edit: impl FnOnce(&mut vd_sim::directory::DirectoryCore, vd_core::ids::UniverseTick),
) {
    let world = world_of(&mut sweep.topo, ORCH);
    let now = world
        .resource::<vd_sim::runtime::ClockSample>()
        .universe_tick;
    edit(
        &mut world
            .resource_mut::<vd_node::orchestrator::DirectoryRes>()
            .0,
        now,
    );
}

/// ★ F7-4: G-NET-END's watch of System 7's hold of `thing` for [`NET_WATCH_TICKS`] steps: the first step after which
/// `ends` holds (`None` where it never holds), and whether System 7 simulated the thing at any step after that one.
fn watch_end(
    sweep: &mut Sweep,
    kind: Kind,
    thing: EntityId,
    ends: impl Fn(Hold) -> bool,
) -> (Option<u64>, bool) {
    let (mut first, mut again) = (None, false);
    for step in 1..=NET_WATCH_TICKS {
        sweep.step();
        let hold = sweep.hold_on(SHARD, kind, thing);
        again |= first.is_some() & hold.simulates;
        first = first.or(ends(hold).then_some(step));
    }
    (first, again)
}

/// ★ F7-4: the hull rig with no fault, its walker live in System 7, and the record of `key` changed at the orchestrator
/// by `edit` (given the record's fence and the clock); then G-NET-END's watch of System 7's hold of `thing`.
fn net_end_case(
    key_of: impl Fn(EntityId) -> DirectoryKey,
    kind: Kind,
    edit: impl FnOnce(
        &mut vd_sim::directory::DirectoryCore,
        DirectoryKey,
        Fence,
        vd_core::ids::UniverseTick,
    ),
    ends: impl Fn(Hold) -> bool,
) -> (Option<u64>, bool) {
    let mut sweep = Sweep::boot_hull(DEFAULT_BASE);
    let thing = match kind {
        Kind::Hull => hull_entity(),
        _ => sweep.clients[1]
            .player
            .expect("the fixture: the walker is live"),
    };
    let key = key_of(thing);
    let fence = vd_tests::rigs::head_of(&mut sweep.topo, key)
        .expect("the fixture: the thing has a head")
        .fence;
    edit_directory(&mut sweep, |dir, now| edit(dir, key, fence, now));
    let reading = watch_end(&mut sweep, kind, thing, ends);
    // A reading: System 7's counts of the rules that can end the holder (F7-4's, F1b's and the release itself).
    let stats = vd_tests::rigs::stats(&mut sweep.topo, SHARD);
    println!(
        "[G-NET-END] {kind:?}: {reading:?}; System 7: stale copies fenced {}, stale hulls released {}, heads in flight \
         {}, F1b's stale releases {}, hulls released {}",
        stats.stale_copies_fenced,
        stats.stale_hulls_released,
        stats.stale_heads_in_flight,
        stats.exterior_stale_released,
        stats.exterior_released,
    );
    reading
}

/// ★ G-NET-END (F7-4, D-3's net and the stale holder's rule on the shipped path; ruling PH66; the step 1 plan's §3.96
/// item 5; written before its run): the hull rig at 20 Hz with D-3's cloud set (the renewal every 10 ticks), its lane
/// order and its re-dials, no fault; the orchestrator's record of a thing changed as a crash window leaves it (no head,
/// no order). Three cases:
/// - (a) NO RECORD ((sssss)): the walker's record revoked. Required: System 7 holds no copy of the walker within
///   [`NET_END_MOST_TICKS`] (F6-2's rule at the head that answers System 7's refused renewal).
/// - (b) ANOTHER HOLDER (window 2): the walker's record moved to the galaxy's shard at a newer fence. Required: System
///   7's copy stops simulating within [`NET_END_MOST_TICKS`] and never simulates again in the watch.
/// - (c) A HULL: the berthed hull's record moved to the galaxy's shard at a newer fence. Required: System 7 releases
///   the hull within [`NET_END_MOST_TICKS`].
///
/// **Example.** The orchestrator's machine dies in the tick in which it moves a walker's record to the galaxy; its
/// order to System 7 never goes. System 7's next renewal of the walker's lease is refused, the answer names the galaxy,
/// and System 7's copy stops.
///
/// Predicted on `e99c7fdc`: (a), (b) and (c) FAIL (a refused renewal gets no answer, so the copy and the hull stay for
/// the whole watch). The controls: (2), no answer: every case fails; (5), the rule off: (b) and (c) fail, (a) passes.
#[test]
fn g_net_end_a_holder_that_the_directory_moved_on_learns_it_at_its_next_renewal() {
    let galaxy = vd_wire::seams::directory::AuthorityRef::Shard(GALAXY);
    let a = net_end_case(
        DirectoryKey::Entity,
        Kind::Player,
        |dir, key, fence, _| {
            let _ = dir.revoke(key, fence);
        },
        |hold| !hold.copy,
    );
    let b = net_end_case(
        DirectoryKey::Entity,
        Kind::Player,
        |dir, key, fence, now| {
            let _ = dir.commit_cas(key, fence, galaxy, now);
        },
        |hold| !hold.simulates,
    );
    let c = net_end_case(
        DirectoryKey::Ship,
        Kind::Hull,
        |dir, key, fence, now| {
            let _ = dir.commit_cas(key, fence, galaxy, now);
        },
        |hold| !hold.copy,
    );
    let readings = [a, b, c];
    let verdicts =
        readings.map(|(first, again)| (first.is_some_and(|t| t <= NET_END_MOST_TICKS), again));
    assert_eq!(
        verdicts,
        [(true, false); 3],
        "(ended within {NET_END_MOST_TICKS} ticks, simulated again) for (a) no record, (b) another holder, (c) a hull; \
         the first ticks and the again marks read {readings:?}"
    );
}

/// ★ F7-4: one seed of the hull rig with no fault (its walker and its pilot move by their sticks, its crate floats):
/// the refused renewals that the orchestrator answered from the end of the boot to the end of the settle, and the
/// crossings of the things that hold a lease (the players and the hull).
fn net_quiet_run(seed: u64) -> (u64, u64) {
    let mut sweep = Sweep::boot_hull(seed);
    sweep.seed_crate();
    let answered = |sweep: &mut Sweep| {
        world_of(&mut sweep.topo, ORCH)
            .resource::<vd_node::orchestrator::OrchestratorStats>()
            .renewals_answered
    };
    let at_boot = answered(&mut sweep);
    while sweep.t < MOTION_TICKS {
        sweep.tick(&[], false);
    }
    for _ in 0..SETTLE_MAX_TICKS {
        sweep.tick(&[], true);
    }
    let crossings = sweep
        .things
        .iter()
        .filter(|thing| thing.kind != Kind::Crate)
        .map(|thing| thing.crossings)
        .sum();
    (answered(&mut sweep) - at_boot, crossings)
}

/// ★ G-NET-QUIET (F7-4, the net's cost; ruling PH66; the step 1 plan's §3.96 item 5; written before its run): in two
/// seeds of the hull rig with no fault, the orchestrator answers at most one refused renewal for each hand-over of a
/// thing that holds a lease (its source's renewal between the commit and the order). The number of answers is a
/// reading.
///
/// Predicted: PASS after the build; on `e99c7fdc` the orchestrator answers none (no answer exists). The control (4), no
/// exception for a ghost that knows a newer holder: the answers rise past the crossings (each retained ghost is
/// answered at each interval).
#[test]
fn g_net_quiet_a_run_with_no_fault_answers_at_most_one_renewal_for_each_hand_over() {
    let readings = [DEFAULT_BASE, DEFAULT_BASE + 1].map(net_quiet_run);
    println!("[G-NET-QUIET] (the answered renewals, the crossings) of each seed: {readings:?}");
    assert_eq!(
        readings.map(|(answered, crossings)| answered <= crossings),
        [true, true],
        "(the answered renewals, the crossings) of each seed read {readings:?}"
    );
}

// ── ★ F8-6 (ruling PH70; the step 1 plan's §3.100): N12, a held stick, on the sweep's real path ────────────────────────

/// ★ F8-6: the stick's life at the rig's 20 Hz (§3.100 item 4 (b)): two of the input lane's periods (one tick each, the
/// scripted client's own cadence) and one tick. The design's value, written: the cells test the readers against it, and
/// G-STICK-LIFE-SIZE (vd-sim) pins the shipped rule to it.
const N12_LIFE_TICKS: u64 = 3;

/// ★ F8-6: the ticks of the cut in G-N12's cells: long enough that a held stick shows (3 s).
const N12_CUT_TICKS: u64 = 60;

/// ★ F8-6: the most ticks from the cut's start to the tick in which a released stick has stopped its thing: the stick's
/// life, one tick for the age past it, one tick for the suit's stop (the rig's suit reaches its target in a tick), and
/// two ticks for the input that was already on its way when the cut began (7 ticks).
const N12_STOP_MOST_TICKS: u64 = N12_LIFE_TICKS + 4;

/// ★ F8-6: G-N12-WALKER's readings: the walker's node, its speed before the cut, its speed at each tick of the cut, and
/// the tick after the heal at which the stick moves it again.
#[derive(Debug)]
struct N12Walk {
    node: NodeId,
    before: f64,
    during: Vec<f64>,
    moves_again: Option<u64>,
}

/// ★ F8-6: one run of G-N12-WALKER on `rig`. The walker walks deeper into its home realm by its stick (−1: it starts 6 m
/// inside its shell); then the link between the gateway and the walker's shard is cut for [`N12_CUT_TICKS`] ticks, and
/// the client holds its stick all along.
fn n12_walk(rig: Rig) -> N12Walk {
    let (mut sweep, c) = match rig {
        Rig::Hull => (Sweep::boot_hull(DEFAULT_BASE), 1),
        Rig::Planet => (Sweep::boot_planet(DEFAULT_BASE ^ (1 << 32)), 0),
    };
    let i = sweep
        .driven_by(c)
        .expect("the fixture: the client's walker is live");
    sweep.clients[c].stick.set(-1);
    let walking = sweep.step_until(100, |s| {
        s.where_is(i, DVec3::ZERO)
            .is_some_and(|w| w.vel.length() > 0.5)
    });
    assert!(walking, "the fixture: the walker walks by its stick");
    for _ in 0..10 {
        sweep.step();
    }
    let w = sweep
        .where_is(i, DVec3::ZERO)
        .expect("the fixture: a shard simulates the walker");
    let cut = Fault::Cut {
        a: GATEWAY,
        b: w.node,
        at: sweep.t,
        ticks: N12_CUT_TICKS,
    };
    sweep.start_of(cut);
    let during = (0..N12_CUT_TICKS)
        .map(|_| {
            sweep.step();
            sweep
                .where_is(i, DVec3::ZERO)
                .map_or(f64::NAN, |w| w.vel.length())
        })
        .collect();
    sweep.end_of(cut);
    let moves_again = (1..=20).find(|_| {
        sweep.step();
        sweep
            .where_is(i, DVec3::ZERO)
            .is_some_and(|w| w.vel.length() > 0.5)
    });
    N12Walk {
        node: w.node,
        before: w.vel.length(),
        during,
        moves_again,
    }
}

/// ★ G-N12-WALKER (F8-6; the step 1 plan's §3.100 item 4, gate 4; HR4 on the two rigs: a star system's shard and a
/// planet's shard): a walker walks by its stick, and the link between the gateway and its shard is cut for 3 s while the
/// client holds the stick. Its claims: (i) THE WALK, the walker walks before the cut; (ii) THE LIFE, in the first two
/// ticks of the cut it still walks at its speed (the stick is held over its life); (iii) THE CURE, from the tick
/// [`N12_STOP_MOST_TICKS`] of the cut to its end the walker stands (under 0.05 m/s); (iv) after the heal the stick moves
/// the walker again within 20 ticks. **Example.** A player holds `W`, and the link from the gateway to the planet's
/// shard stops for 3 s: the player stops 0.2 s after the last input, and walks again when the link comes back.
/// Predicted on `66426685`: FAILS at (iii) on both rigs (the walker walks on at its speed for the whole cut).
#[test]
fn g_n12_walker_a_walker_whose_link_is_cut_stands_after_its_sticks_life() {
    let stands_from = usize::try_from(N12_STOP_MOST_TICKS).expect("a small count");
    let claims = [Rig::Hull, Rig::Planet].map(|rig| {
        let run = n12_walk(rig);
        let travel: f64 = run.during.iter().sum::<f64>() * TICK_S;
        println!(
            "[G-N12-WALKER] {rig:?}: the walker on {:?} at {:.3} m/s before the cut; {travel:.3} m in the cut; its \
             speeds {:?}; it moves again {:?} ticks after the heal",
            run.node, run.before, run.during, run.moves_again
        );
        (
            run.before > 0.5,
            run.during[..2]
                .iter()
                .all(|v| (v - run.before).abs() <= 0.01 * run.before),
            run.during[stands_from..].iter().all(|v| *v < 0.05),
            run.moves_again.is_some(),
        )
    });
    assert_eq!(
        claims,
        [(true, true, true, true); 2],
        "[G-N12-WALKER] the hull rig's and the planet rig's (it walks before the cut, it walks over the stick's life, it \
         stands from the tick {stands_from} of the cut, the stick moves it again after the heal)"
    );
}

/// ★ F8-6: G-N12-PILOT's readings: the hull's velocity in System 7's frame when the cut begins, and its node and velocity
/// at each tick of the cut (`None` where no shard simulates it).
#[derive(Debug)]
struct N12Flight {
    at_cut: DVec3,
    during: Vec<Option<(NodeId, DVec3)>>,
}

/// ★ F8-6: one run of G-N12-PILOT. The rig's hull drifts out of System 7 on its nose's axis after the pilot's boarding
/// (the boarding's own stick pushed it), so the pilot pushes it back toward System 7's centre by the stick (−1: its
/// berth's facing turns the stick's −Z into the realm's +Z). Once the hull moves inward at 0.3 m/s the link between the
/// gateway and the hull's shard is cut for [`N12_CUT_TICKS`] ticks, and the client holds its stick all along.
fn n12_pilot() -> N12Flight {
    let mut sweep = Sweep::boot_hull(DEFAULT_BASE);
    let i = sweep
        .driven_by(0)
        .expect("the fixture: the pilot flies the hull");
    sweep.clients[0].stick.set(-1);
    let inward = sweep.step_until(200, |s| {
        let at = s.hull_at();
        s.where_is(i, at)
            .is_some_and(|w| (w.node == SHARD) & (w.vel.z > 0.3))
    });
    assert!(
        inward,
        "the fixture: the pilot's stick pushes the hull toward System 7's centre"
    );
    let at = sweep.hull_at();
    let at_cut = sweep
        .where_is(i, at)
        .expect("the fixture: a shard simulates the hull")
        .vel;
    let cut = Fault::Cut {
        a: GATEWAY,
        b: HULL_NODE,
        at: sweep.t,
        ticks: N12_CUT_TICKS,
    };
    sweep.start_of(cut);
    let during = (0..N12_CUT_TICKS)
        .map(|_| {
            sweep.step();
            let at = sweep.hull_at();
            sweep.where_is(i, at).map(|w| (w.node, w.vel))
        })
        .collect();
    sweep.end_of(cut);
    N12Flight { at_cut, during }
}

/// ★ G-N12-PILOT (F8-6; the step 1 plan's §3.100 item 4, gate 5): a pilot pushes its hull by the stick toward System 7's
/// centre, and the link between the gateway and the hull's shard is cut for 3 s while the client holds the stick. Its
/// claims: (0) THE FIXTURE, System 7's shard simulates the hull at each tick of the cut; (i) THE CURE, over the whole cut
/// the hull's velocity changes by at most the push of [`N12_STOP_MOST_TICKS`] ticks and a tick for the parent's hop (the
/// hull's 2 m/s² for 8 ticks: 0.8 m/s); (ii) from that tick to the end of the cut the hull coasts (its velocity changes
/// by under 1 mm/s a tick). **Example.** A pilot holds full thrust and the gateway's link to the ship's shard stops for
/// 3 s: the ship pushes 0.2 s more and then coasts at its speed. Predicted on `66426685`: (0) PASSES, and it FAILS at
/// (i) and (ii) (the hull's velocity grows by about 6 m/s over the cut, 0.1 m/s at each tick).
#[test]
fn g_n12_pilot_a_hulls_push_ends_after_its_pilots_sticks_life() {
    let run = n12_pilot();
    #[allow(clippy::cast_precision_loss)]
    let most = (N12_STOP_MOST_TICKS + 1) as f64 * HULL_PUSH_MPS2 * TICK_S;
    let vels: Vec<DVec3> = run
        .during
        .iter()
        .map(|read| read.map_or(DVec3::NAN, |(_, vel)| vel))
        .collect();
    let grew = vels
        .last()
        .map_or(f64::NAN, |last| (*last - run.at_cut).length());
    let coasts_from = usize::try_from(N12_STOP_MOST_TICKS + 1).expect("a small count");
    println!(
        "[G-N12-PILOT] the hull at {:?} m/s when the cut began; its velocity changed by {grew:.3} m/s over the cut (at \
         most {most:.3}); its speeds along System 7's +Z {:?}",
        run.at_cut,
        vels.iter().map(|v| v.z).collect::<Vec<f64>>()
    );
    assert_eq!(
        (
            run.during
                .iter()
                .all(|read| read.is_some_and(|(node, _)| node == SHARD)),
            grew <= most,
            vels[coasts_from..]
                .windows(2)
                .all(|pair| (pair[1] - pair[0]).length() < 1.0e-3),
        ),
        (true, true, true),
        "[G-N12-PILOT] (System 7's shard simulates the hull at each tick of the cut, its velocity changes by at most \
         {most:.3} m/s over the cut: {grew:.3}, it coasts from the tick {coasts_from} of the cut)"
    );
}
