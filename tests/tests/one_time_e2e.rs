//! ★ F8-16b ON THE REAL PATH: ONE TIME (ruling PH83; the step 1 plan's §3.124 part A2).
//!
//! One picture is made of the words of several computers, and each word speaks of one tick of the universe. So the clocks
//! of the computers must agree, whatever happens to one of them. The rig: System 7, System 8, the galaxy and a hull, each on
//! its own computer, the gateway, the orchestrator and one player.
//!
//! **Example.** A player floats beside a planet that flies at 30 km/s. If the clock of one of the two computers jumps by a
//! tick, the planet jumps by 1 500 m beside the player.

use std::collections::BTreeMap;
use std::sync::Arc;

use vd_connection_plane::gateway::GatewayStats;
use vd_core::fence::Fence;
use vd_core::glam::DVec3;
use vd_core::ids::{EntityId, NodeId};
use vd_core::law::{Bodies, BodiesFn};
use vd_core::pose::LatticePos;
use vd_harness::fabric::{FaultFabric, LinkPolicy};
use vd_harness::topology::Topology;
use vd_sim::io::mem::MemStore;
use vd_sim::runtime::ClockSample;
use vd_sim::stub::drive::RealmBodies;
use vd_tests::rigs::{
    CLOCK_COMES_BACK, FLYING_SHELL_M, PLANET, SYSTEM_FRAME, Seen, Stick, boot_flying_planet,
    boot_hull_cell_with_store, floats_beside, flying_planet_at, hold_link, seen, simulates_on,
    stats, step_until, tick, with_client, world_of,
};
use vd_tests::{
    DEST, GALAXY, GATEWAY, HULL_NODE, ORCH, RIG_TICK_HZ, RigD3, SHARD, entity_head_node,
    mesh_redial, mesh_redial_without_leases, rebuild_orchestrator_as,
};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey};

/// The computers that follow the orchestrator's clock.
const FOLLOWERS: [NodeId; 5] = [GATEWAY, SHARD, DEST, GALAXY, HULL_NODE];
/// The longest gap that a thing goes over by its own law (ticks), as the game derives it at 20 ticks a second.
const WINDOW: i64 = 57;
/// How far a computer's clock goes past the orchestrator's newest word by itself (ticks): the window less one beat.
const REACH: i64 = 47;

/// The universe's tick by the clock of `node`.
fn clock_of(topo: &mut Topology, node: NodeId) -> i64 {
    let sample = world_of(topo, node).resource::<ClockSample>();
    i64::try_from(sample.universe_tick.0).expect("a rig's clock is small")
}

/// What the clocks of all computers did in one tick of the rig: the clock of the orchestrator, and of each follower the step
/// of its clock and how far it stands behind the orchestrator's.
#[derive(Clone, Copy, Debug)]
struct Beat {
    orchestrator: i64,
    steps: [i64; 5],
    behind: [i64; 5],
}

struct Rig {
    fabric: FaultFabric,
    topo: Topology,
    store: MemStore,
    clocks: [i64; 5],
}

impl Rig {
    fn new(seed: u64) -> Rig {
        let redial = mesh_redial_without_leases(RIG_TICK_HZ); // this rig renews no lease (H32)
        let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, redial);
        let (topo, store, ..) = boot_hull_cell_with_store(&fabric, &Stick::default(), 60.0, true);
        let clocks = [0; 5];
        let mut rig = Rig {
            fabric,
            topo,
            store,
            clocks,
        };
        rig.runs(20);
        rig
    }

    /// Run the rig for `ticks` ticks.
    fn runs(&mut self, ticks: u64) -> Vec<Beat> {
        let mut beats = Vec::new();
        for _ in 0..ticks {
            tick(&mut self.topo);
            let orchestrator = clock_of(&mut self.topo, ORCH);
            let now = FOLLOWERS.map(|node| clock_of(&mut self.topo, node));
            let mut steps = now;
            let mut behind = now;
            for (n, clock) in now.into_iter().enumerate() {
                steps[n] = clock - self.clocks[n];
                behind[n] = orchestrator - clock;
            }
            self.clocks = now;
            beats.push(Beat {
                orchestrator,
                steps,
                behind,
            });
        }
        beats
    }
}

/// The steps of the clocks that are no step of one tick, over `beats`: (the tick of the run, the follower, the step).
fn odd(beats: &[Beat]) -> Vec<(usize, NodeId, i64)> {
    let mut odd = Vec::new();
    for (at, beat) in beats.iter().enumerate() {
        for (node, step) in FOLLOWERS.into_iter().zip(beat.steps) {
            odd.extend((step != 1).then_some((at, node, step)));
        }
    }
    odd
}

/// ★ G-CLOCK-RESTART (F8-16b, rule 1): the orchestrator's program dies, and a new one goes on `dead` ticks later. Required:
/// (1) no clock of another computer goes back, and none goes ahead by more than the window in one tick; (2) the universe
/// goes on from where the others are: the new orchestrator's first tick is at most one window ahead of their clocks at its
/// death, and not behind them; (3) from ten ticks behind the restart on each clock goes on by one in each tick.
///
/// PREDICTED on the text before: FAILS at (1) and (2): the new orchestrator begins at the end of a reserve of 1 024 ticks (up
/// to 4 096 in the game), so each planet flies on by a minute or more in one tick.
///
/// **Example.** The orchestrator's computer is started again in 2.5 seconds. The planets stand for the last two ticks of
/// that time and go on; before, each one jumped on by one to three minutes of its way.
#[test]
fn g_clock_restart_a_new_orchestrator_goes_on_where_the_universe_is() {
    let mut faults = Vec::new();
    for dead in [0, 10, 50, 400] {
        let mut rig = Rig::new(0x0051_9760);
        let died = rig.runs(1)[0].orchestrator;
        rig.fabric.crash(ORCH);
        let alone = rig.runs(dead);
        let store = rig.store.clone();
        let peers = FOLLOWERS.to_vec();
        let shards = [SHARD, GALAXY, DEST, HULL_NODE];
        rebuild_orchestrator_as(&mut rig.topo, &rig.fabric, store, peers, &shards);
        let back = rig.runs(60);
        let begins = back[0].orchestrator;
        let steps = alone.iter().chain(&back).flat_map(|beat| beat.steps);
        let (least, most) = steps.fold((1, 1), |(least, most), step| {
            (least.min(step), most.max(step))
        });
        let late = odd(&back[10..]);
        println!(
            "reading: dead for {dead} ticks: the orchestrator died at {died} and begins at {begins}; the steps of the other \
             clocks {least} to {most}; odd steps from ten ticks behind the restart on: {late:?}; last {:?}",
            back.last()
        );
        let is_lawful = (least >= 0)
            & (most <= WINDOW)
            & (begins >= died + REACH.min(i64::try_from(dead).expect("few ticks")))
            & (begins <= died + WINDOW + 1)
            & late.is_empty();
        faults.extend((!is_lawful).then_some((dead, died, begins, least, most, late.len())));
    }
    assert_eq!(
        faults,
        vec![],
        "(dead for, its last tick, its first tick, the least and the greatest step of a clock, odd steps later)"
    );
}

/// ★ G-CLOCK-HANGS (F8-16b, rules 1 and 2): one computer hangs for a while. Required: (1) up to the reach the hang of one
/// computer moves no clock of another one: each goes on by one in each tick; (2) in its first tick behind the hang the
/// computer's own clock stands beside the others' again (★ RESTATED after the first run: where the orchestrator hung, from
/// its second tick on, because the others hear its first word one tick later; ★ and with F8-16c's rule C-5, where another
/// computer hung for longer than the reach, from its fourth tick on: [`CLOCK_COMES_BACK`]); (3) no clock goes back, and where the
/// orchestrator hung for longer than its reserve the others stand at most one reach past its last word and go on with it.
///
/// PREDICTED on the text before: FAILS where the orchestrator hangs for one tick: each other clock stands for a tick, and that
/// time is lost for good.
///
/// **Example.** The orchestrator's disk takes 250 ms for one write, at 20 ticks a second. Before, the whole universe stood
/// for five ticks. Now nobody sees it.
#[test]
fn g_clock_hangs_one_computer_that_hangs_moves_no_clock_of_another() {
    let mut faults = Vec::new();
    for hung in [ORCH, SHARD, GATEWAY] {
        for ticks in [1, 5, 40, 100] {
            let mut rig = Rig::new(0x0051_9761);
            let before = rig.runs(1)[0];
            rig.topo.hang(hung, ticks);
            let beats = rig.runs(u64::from(ticks) + 40);
            let is_short = i64::from(ticks) <= REACH;
            let comes_back = if is_short { 0 } else { CLOCK_COMES_BACK };
            let comes_back = if hung == ORCH { 1 } else { comes_back };
            let healed = beats[ticks as usize + comes_back..].to_vec();
            let others = odd(&beats)
                .into_iter()
                .filter(|(_, node, _)| *node != hung)
                .collect::<Vec<_>>();
            let least = beats.iter().flat_map(|beat| beat.steps).min().unwrap_or(0);
            let apart = healed.iter().flat_map(|beat| beat.behind);
            let (nearest, farthest) = apart.fold((i64::MAX, i64::MIN), |(near, far), behind| {
                (near.min(behind), far.max(behind))
            });
            println!(
                "reading: {hung} hangs for {ticks} ticks: before {:?}; odd steps of the others {:?}; the least step {least}; \
                 behind the hang the clocks stand {nearest} to {farthest} ticks behind the orchestrator's",
                before.behind,
                (others.len(), others.first(), others.last()),
            );
            let is_lawful = (least >= 0)
                & (others.is_empty() | (!is_short & (hung == ORCH)))
                & (nearest >= before.behind.into_iter().min().unwrap_or(0) - 1)
                & (farthest <= before.behind.into_iter().max().unwrap_or(0) + 1);
            faults.extend((!is_lawful).then_some((hung, ticks, least, nearest, farthest)));
        }
    }
    assert_eq!(
        faults,
        vec![],
        "(who hung, for how long, the least step of a clock, the clocks behind the orchestrator's at least and at most)"
    );
}

// ── A player beside a planet that flies ───────────────────────────────────────────────────────────────────────

/// Where the player floats, seen from the flying planet's centre, metres: 100 m over the edge of its realm.
const BESIDE_M: DVec3 = DVec3::new(500.0, 0.0, 0.0);

/// What goes wrong in one cell, and for how many ticks.
#[derive(Clone, Copy, Debug)]
enum Fault {
    Nothing,
    /// Each word of the orchestrator comes up to three ticks late, all the time.
    LateWords,
    /// The computer hangs: it takes no step, and nothing is lost.
    Hangs(NodeId),
    /// The cable between the orchestrator and the computer is cut.
    CutOff(NodeId),
    /// The orchestrator's program dies, and a new one goes on.
    Restarts,
}

/// A player who floats beside the flying planet in System 7.
struct Floater {
    fabric: FaultFabric,
    topo: Topology,
    store: MemStore,
    subject: EntityId,
}

impl Floater {
    fn new(seed: u64, d3: Option<RigD3>) -> Floater {
        let redial = d3.map_or_else(
            || mesh_redial_without_leases(RIG_TICK_HZ),
            |_| mesh_redial(RIG_TICK_HZ),
        );
        let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, redial);
        let (mut topo, store, session, subject) = boot_flying_planet(&fabric, d3);
        // The planet holds what floats beside it, as the masses of the home system say it of each planet there.
        let centre = |secs: f64| {
            let planet = flying_planet_at(secs);
            let centre = LatticePos::at(planet.origin_cell, planet.origin);
            centre.delta_m(LatticePos::ORIGIN, SYSTEM_FRAME.tier())
        };
        let bodies = move |secs: f64| Bodies::new(&[(PLANET, 4.0e14, centre(secs))]);
        let bodies = RealmBodies(Some(BodiesFn(Arc::new(bodies))));
        world_of(&mut topo, DEST).insert_resource(bodies);
        // The player floats out over the planet's edge, and then stands still beside the planet.
        let (who, along) = ((session, subject), |x: f64| DVec3::new(x, 0.0, 0.0));
        let leaves = (along(FLYING_SHELL_M - 3.0), along(6.0));
        floats_beside(&mut topo, SHARD, who, leaves);
        let out = step_until(&mut topo, 400, |t| {
            (entity_head_node(t, subject) == Some(DEST)) & simulates_on(t, DEST, subject)
        });
        assert!(out.is_some(), "the player is in System 7");
        for _ in 0..60 {
            tick(&mut topo);
        }
        floats_beside(&mut topo, DEST, who, (BESIDE_M, DVec3::ZERO));
        for _ in 0..40 {
            tick(&mut topo);
        }
        Floater {
            fabric,
            topo,
            store,
            subject,
        }
    }

    /// What the client draws at each tick while `fault` lasts for `ticks` ticks, and in the hundred ticks behind it.
    fn sees(&mut self, fault: Fault, ticks: u32) -> Vec<Option<Seen>> {
        let cut = |fabric: &FaultFabric, node: NodeId, is_cut: bool| {
            hold_link(fabric, ORCH, node, is_cut);
            hold_link(fabric, node, ORCH, is_cut);
        };
        match fault {
            Fault::Nothing => {}
            Fault::LateWords => {
                for node in [GATEWAY, SHARD, DEST] {
                    let late = LinkPolicy {
                        max_extra_delay_ticks: 3,
                        ..LinkPolicy::default()
                    };
                    self.fabric.set_policy(ORCH, node, late);
                }
            }
            Fault::Hangs(node) => self.topo.hang(node, ticks),
            Fault::CutOff(node) => cut(&self.fabric, node, true),
            Fault::Restarts => self.fabric.crash(ORCH),
        }
        let mut drawn = Vec::new();
        for n in 0..ticks + 100 {
            if n == ticks {
                match fault {
                    Fault::CutOff(node) => cut(&self.fabric, node, false),
                    Fault::Restarts => {
                        let (store, peers) = (self.store.clone(), vec![GATEWAY, SHARD, DEST]);
                        let (topo, fabric) = (&mut self.topo, &self.fabric);
                        rebuild_orchestrator_as(topo, fabric, store, peers, &[SHARD, DEST]);
                    }
                    Fault::Nothing | Fault::LateWords | Fault::Hangs(_) => {}
                }
            }
            tick(&mut self.topo);
            drawn.push(with_client(&mut self.topo, |client| seen(client)));
        }
        drawn
    }
}

/// What one cell's picture did.
#[derive(Debug, Default)]
struct Beheld {
    /// The ticks with no player in the picture, and the ones with a player and no planet.
    absent: usize,
    no_planet: usize,
    /// The farthest that the player is drawn from their place beside the planet, metres.
    off_m: f64,
    /// How far the drawn moment went back at most, ticks, and for how many ticks in a row it stood at most.
    back: f64,
    stands: usize,
}

fn behold(drawn: &[Option<Seen>]) -> Beheld {
    let mut beheld = Beheld::default();
    let (mut last, mut stood) = (None::<f64>, 0);
    for seen in drawn {
        let place = seen.and_then(|seen| seen.place);
        let is_there = seen.is_some_and(|seen| seen.is_there);
        beheld.absent += usize::from(!is_there);
        beheld.no_planet += usize::from(is_there & place.is_none());
        let off = place.map_or(0.0, |place| place.distance(BESIDE_M));
        beheld.off_m = beheld.off_m.max(off);
        let moment = seen.map(|seen| seen.moment);
        if let (Some(now), Some(before)) = (moment, last) {
            beheld.back = beheld.back.max(before - now);
            stood = if now > before { 0 } else { stood + 1 };
            beheld.stands = beheld.stands.max(stood);
        }
        last = moment.or(last);
    }
    beheld
}

/// ★ G-ONE-TIME (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, all rules together; its tolerances written before its
/// first run): A PLAYER FLOATS BESIDE A PLANET THAT FLIES AT 30 km/s, and one computer after the other hangs, is cut off from
/// the orchestrator, or starts again. The shipped client draws the player and the planet at each tick. Required in each cell:
/// (1) the player is in the picture at each tick. So is the planet, for as long as its own computer speaks and for 47 ticks
///     behind that: a realm that does not run is not drawn (SL3), and its neighbours keep its last look for that long. It is
///     there again when its clock is right ([`CLOCK_COMES_BACK`]);
/// (2) the player is drawn within 0.1 mm of their place beside the planet;
/// (3) the drawn moment never goes back, and it stands for no more ticks than the cell names. Nobody sees it stand where
///     another computer than the player's own one hangs, and where the clocks go on by themselves over the cut (47 ticks).
///     Where the player's own realm hangs it stands for that long. Where nobody can say how far the universe is, it stands for
///     the rest of the time, one buffer of the screen and the ticks in which the line comes back.
///
/// PREDICTED: PASSES. On the text before F8-16b (2) FAILS wherever System 7's clock stands or jumps: by 1 500 m a tick, and by
/// 150 km and more behind the restart of the orchestrator.
///
/// ★ ITS FIRST RUN FOUND A FAULT THAT NOBODY HAD PREDICTED: behind a hang of the gateway the player was drawn 2 600 m off (5
/// ticks) and 56 km off (40 ticks). The player's own figure and the planet come to the client on two feeds, and one went on
/// alone. The cure is [`vd_client::pictures`]' ONE FILM. (Its claim (1) asked for the planet at each tick, also where the
/// planet's own computer hangs for five seconds: CORRECTED.)
///
/// **Example.** A pilot in a suit floats 100 m over the third planet's sky, and the cable of System 7's computer to the
/// orchestrator is cut for five seconds. The pilot sees the planet stand still for two and a half of them, and then the
/// planet and the pilot fly on side by side.
#[test]
fn g_one_time_a_player_floats_beside_a_flying_planet_whatever_hangs() {
    let nobody_says = |ticks: usize| ticks - 47 + 12;
    let cells = [
        (Fault::Nothing, 0, 0, 0),
        (Fault::LateWords, 200, 0, 0),
        (Fault::Hangs(DEST), 1, 0, 0),
        (Fault::Hangs(DEST), 5, 5, 0),
        (Fault::Hangs(DEST), 40, 40, 0),
        (Fault::Hangs(DEST), 100, 100, 0),
        (Fault::Hangs(SHARD), 40, 0, 0),
        (Fault::Hangs(SHARD), 100, 0, 100 - 47 + CLOCK_COMES_BACK),
        (Fault::Hangs(GATEWAY), 5, 5, 0),
        (Fault::Hangs(GATEWAY), 40, 40, 0),
        (Fault::Hangs(ORCH), 5, 0, 0),
        (Fault::Hangs(ORCH), 40, 0, 0),
        (Fault::Hangs(ORCH), 100, nobody_says(100), 0),
        (Fault::CutOff(DEST), 10, 0, 0),
        (Fault::CutOff(DEST), 30, 0, 0),
        (Fault::CutOff(DEST), 100, nobody_says(100), 0),
        // (The planet's own clock goes on for 47 ticks by itself, and then its computer says nothing new.)
        (Fault::CutOff(SHARD), 100, 0, 100 - 47 - 47),
        (Fault::CutOff(GATEWAY), 100, 0, 0),
        (Fault::Restarts, 10, 0, 0),
        (Fault::Restarts, 50, nobody_says(50), 0),
        (Fault::Restarts, 400, nobody_says(400), 0),
    ];
    let mut wrong = Vec::new();
    for (fault, ticks, may_stand, may_lack) in cells {
        let mut floater = Floater::new(0x0051_9762, None);
        let drawn = floater.sees(fault, ticks);
        let beheld = behold(&drawn);
        println!("[G-ONE-TIME] reading, {fault:?} for {ticks} ticks: {beheld:?}");
        let claims = [
            (beheld.absent == 0) & (beheld.no_planet <= may_lack),
            beheld.off_m <= 1.0e-4,
            (beheld.back <= 0.0) & (beheld.stands <= may_stand),
        ];
        let failed: Vec<usize> = (1..).zip(claims).filter(|c| !c.1).map(|c| c.0).collect();
        wrong.extend((!failed.is_empty()).then(|| (format!("{fault:?}"), ticks, failed)));
    }
    assert_eq!(wrong, [], "the cells, and which of their claims fail");
}

/// ★ G-LEASE-AGES ON THE REAL PATH (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 8; written before its run): the
/// leases of the shipped cloud set run. One computer hangs for four and a half seconds: System 7's one, in which the player
/// floats, or the gateway's. That is longer than the three seconds for which a holder acts on a lease that nobody confirms, and
/// shorter than the five behind which its links are given up. Required:
/// (1) each key of the directory has the same holder at the same fence behind it;
/// (2) the computer that hung held nothing in its first tick, and got all of it back: System 7 paused once and the player with
///     it, or the gateway stopped the player's session once and took it up again;
/// (3) the player is drawn beside the planet at each tick, within 0.1 mm, the drawn moment never goes back, and it stands for no
///     longer than the hang and half a second.
///
/// PREDICTED on the text before: FAILS at (2) in both cells: neither computer notices that its leases are old.
///
/// **Example.** The gateway's computer writes a big file for four seconds, and each of its players sees the world stand. Then
/// it asks the orchestrator for all of its players at once, and two ticks later they play on.
#[test]
fn g_lease_ages_a_computer_that_hung_asks_before_it_goes_on() {
    let hung_for = 90;
    let mut wrong = Vec::new();
    for node in [DEST, GATEWAY] {
        let cloud = Some(RigD3::cloud(RIG_TICK_HZ));
        let mut floater = Floater::new(0x0051_9764, cloud);
        let before = holders(&mut floater.topo);
        let drawn = floater.sees(Fault::Hangs(node), hung_for);
        let after = holders(&mut floater.topo);
        let beheld = behold(&drawn);
        let system = stats(&mut floater.topo, DEST);
        let system = (
            system.realm_paused,
            system.copies_paused,
            system.paused_copies_resumed,
        );
        let gateway = world_of(&mut floater.topo, GATEWAY).resource::<GatewayStats>();
        let gateway = (
            gateway.sessions_self_fenced_lapsed,
            gateway.sessions_resumed,
        );
        println!(
            "[G-LEASE-AGES] reading, {node} hangs for {hung_for} ticks: {beheld:?}; System 7 {system:?}, the gateway {gateway:?}"
        );
        let should = if node == DEST {
            ((1, 1, 1), (0, 0))
        } else {
            ((0, 0, 0), (1, 1))
        };
        let claims = [
            before == after,
            (system, gateway) == should,
            (beheld.absent + beheld.no_planet == 0)
                & (beheld.off_m <= 1.0e-4)
                & (beheld.back <= 0.0)
                & (beheld.stands <= hung_for as usize + 10),
        ];
        let failed: Vec<usize> = (1..).zip(claims).filter(|c| !c.1).map(|c| c.0).collect();
        wrong.extend((!failed.is_empty()).then_some((node, failed)));
    }
    assert_eq!(wrong, [], "the computer that hung, and which claims fail");
}

/// Who holds each key of the directory, and at which fence.
fn holders(topo: &mut Topology) -> BTreeMap<DirectoryKey, (AuthorityRef, Fence)> {
    let world = world_of(topo, ORCH);
    let directory = world.resource::<vd_node::orchestrator::DirectoryRes>();
    let entries = directory.0.entries();
    entries
        .map(|(key, record)| (*key, (record.authority, record.fence)))
        .collect()
}

/// ★ G-ORCH-HANGS and G-PAUSE-BESIDE ON THE REAL PATH (F8-16b, rules 1 and 5; written before their run): the leases of the
/// shipped cloud set run, with their reaper. (a) The orchestrator hangs for eight seconds. (b) System 7's computer is cut off
/// from it for six. In both each realm that hears nothing pauses three seconds in, and goes on when its lease is there again.
/// Required:
/// (1) nobody loses anything: behind it each key of the directory has the same holder at the same fence, because an
///     orchestrator reads what waits for it before it judges anybody;
/// (2) System 7 paused and went on, and the player with it, once. In (b) the universe went on meanwhile, so the player went on
///     beside the planet. In (a) its clock stood, so there was nothing to make up for (CORRECTED behind the first run);
/// (3) the player is drawn beside the planet at each tick, within 0.1 mm, and the drawn moment never goes back.
///
/// PREDICTED: PASSES. On the text before F8-16b (3) FAILS: the player stands in System 7's frame for the time of the pause, and
/// the planet flies on, 1 500 m a tick. ★ ITS FIRST RUN: (3) FAILED, NOT PREDICTED, by 9 km and by 109 km for some ticks. Behind
/// the pause the planet's poses went on, and the player's own figure waited for its lease (ONE FILM cures it).
///
/// **Example.** The orchestrator's computer hangs for eight seconds while a player floats beside the third planet. The whole
/// universe stands meanwhile. Then the player floats there still, and every ship has its pilot.
#[test]
fn g_orch_hangs_nobody_loses_anything_and_each_thing_stays_beside_its_planet() {
    let mut wrong = Vec::new();
    for (fault, ticks) in [(Fault::Hangs(ORCH), 160), (Fault::CutOff(DEST), 120)] {
        let cloud = Some(RigD3::cloud(RIG_TICK_HZ));
        let mut floater = Floater::new(0x0051_9763, cloud);
        let before = holders(&mut floater.topo);
        let paused = |floater: &mut Floater| {
            let stats = stats(&mut floater.topo, DEST);
            let copies = (stats.copies_paused, stats.paused_copies_resumed);
            (stats.realm_paused, copies, stats.ticks_beside)
        };
        let healthy = paused(&mut floater);
        let drawn = floater.sees(fault, ticks);
        let after = holders(&mut floater.topo);
        let beheld = behold(&drawn);
        let paused = paused(&mut floater);
        println!(
            "[G-ORCH-HANGS] reading, {fault:?} for {ticks} ticks: {beheld:?}, {healthy:?} then {paused:?}"
        );
        let subject = floater.subject;
        let carried = u64::from(matches!(fault, Fault::CutOff(_)));
        let claims = [
            before == after,
            (healthy.0 == 0) & (paused.0 == 1) & (paused.1 == (1, 1)) & (paused.2 >= carried),
            (beheld.absent + beheld.no_planet == 0)
                & (beheld.off_m <= 1.0e-4)
                & (beheld.back <= 0.0),
            simulates_on(&mut floater.topo, DEST, subject),
        ];
        let failed: Vec<usize> = (1..).zip(claims).filter(|c| !c.1).map(|c| c.0).collect();
        wrong.extend((!failed.is_empty()).then(|| (format!("{fault:?}"), ticks, failed)));
    }
    assert_eq!(wrong, [], "the cells, and which of their claims fail");
}
