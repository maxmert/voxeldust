//! ★ S1.9 PART 1's GATES: THE GAP BY THE LAW (the physics track's step 1; the step 1 plan's §3.29, every gate and every
//! tolerance written before the build and the run; the owner's word "Proceed with 1.9", 2026-12-13).
//!
//! The rigs stand on the home planet's field, its told turn, its level and its plain ground, at the game's step (0.02 s).
//! A crossing is played through the real messages: the source takes the `FlushSource`; the destination takes the input
//! slot, the directory's head, the crossing and the promote. G-SEAM-GAP 1 (a hull, the book) is in `stub::drive`'s tests.

use super::*;
use crate::stub::stand::GroundComing;

/// The universe tick of the first tick of every rig here.
const T0: u64 = 100;
/// The tick of the record in the gates: sixty ticks after the first, so every case is at its steady state.
const N: u64 = T0 + 59;

/// A rig of `kind` on the home planet's field, its told turn, its level and its plain ground, at the game's step.
fn home_rig(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            login_suit: EVA_SUIT,
            tick_dt_s: GAME_DT,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    rig.world.insert_resource(RealmField(Some(home_field())));
    rig.world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
    rig.world
        .insert_resource(GroundSource(Some(Box::new(Round::PLAIN))));
    rig
}

/// One tick of `rig` at the universe tick `t`, its told row speaking at `t`, with `inbound`.
fn tick_at(rig: &mut Rig, t: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    {
        let mut clock = rig.world.resource_mut::<ClockSample>();
        clock.universe_tick = UniverseTick(t);
        clock.local_tick = TickId(t - 90);
    }
    rig.world.resource_mut::<ToldPlacement>().0 = Some(HeldRow {
        placement: FramePlacement {
            angular_velocity: home_turn(),
            ..FramePlacement::identity()
        },
        parent_fence: Fence(1),
        at: UniverseTick(t),
    });
    rig.tick(inbound)
}

/// A walker logs in at `start` on `rig`, facing the fixture's forward, and is granted.
fn log_in(rig: &mut Rig, start: DVec3) {
    let mut spawn = StampedPose::at_rest(config().frame, start, UniverseTick(T0));
    spawn.orient = kinematics::orient_in_frame(start.normalize(), 0.0, 0.0);
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(spawn));
    let _ = rig.confirm_entity_grant(SESSION);
}

/// The input of the tick `t` on a source or a reference rig (its sequence number counts from the first tick).
fn stick_at(t: u64, stick: [f32; 3]) -> Inbound {
    input_msg(t - T0 + 1, Fence(1), stick, [0.0, 0.0])
}

/// The walker on `rig` (the session's dot).
fn walker_on(rig: &Rig) -> Dot {
    rig.world.resource::<Dots>().0[&SESSION]
}

/// The walker on `rig` arrives at `record` (`Dot::adopt_pose`, as the crossing's arm does); its state after the arrival.
fn arrive_at(rig: &mut Rig, record: StampedPose) -> Dot {
    let mut dots = rig.world.resource_mut::<Dots>();
    let dot = dots.0.get_mut(&SESSION).expect("the walker");
    dot.adopt_pose(record);
    *dot
}

/// The reference of a catch-up: `dot` stepped `k` times by the hold at the instants of the ticks `n + 1` to `n + k`, in
/// the home planet's realm on its plain ground.
fn held_steps(dot: &mut Dot, n: u64, k: u64, coming: bool) {
    let ambient = home();
    for j in 1..=k {
        let realm = WalkerRealm {
            ambient: &ambient,
            ground: Some(&Round::PLAIN),
            coming,
            instants: (
                kinematics::secs_since_epoch(n + j - 1, 1.0 / GAME_DT),
                kinematics::secs_since_epoch(n + j, 1.0 / GAME_DT),
            ),
            dt_s: GAME_DT,
        };
        assert!(
            walker_step(dot, Intent::Hold, &realm).is_some(),
            "the reference steps"
        );
    }
}

/// Two walkers' states are equal, bit for bit: the place's cell and offset, the velocity, the facing, the up, whether the
/// suit fires, and its switch.
fn same_walker(a: &Dot, b: &Dot, label: &str) {
    assert_eq!(a.pose.pos.cell(), b.pose.pos.cell(), "{label}: the cell");
    assert_eq!(
        a.pose.pos.offset().to_array().map(f64::to_bits),
        b.pose.pos.offset().to_array().map(f64::to_bits),
        "{label}: the offset"
    );
    assert_eq!(
        a.pose.vel.to_array().map(f64::to_bits),
        b.pose.vel.to_array().map(f64::to_bits),
        "{label}: the velocity"
    );
    assert_eq!(
        a.pose.orient.to_array().map(f64::to_bits),
        b.pose.orient.to_array().map(f64::to_bits),
        "{label}: the facing"
    );
    assert_eq!(
        a.up.to_array().map(f64::to_bits),
        b.up.to_array().map(f64::to_bits),
        "{label}: the up"
    );
    assert_eq!(a.walker.fires, b.walker.fires, "{label}: the suit fires");
    assert_eq!(
        a.walker.suit.map(|s| s.engaged),
        b.walker.suit.map(|s| s.engaged),
        "{label}: the switch"
    );
}

/// The place on the plain under the fixture's start (the walker's feet on the floor).
fn on_the_floor() -> DVec3 {
    DVec3::X * floor_at(&Round::PLAIN, DVec3::X * HOME_LEVEL_M)
}

/// The cases of the catch-up's gates: a cruise in the air with the suit's switch on, and a walk on the floor with the
/// switch off (the suit's first step sets the switch: on in the air, off on a floor).
fn cases() -> [(&'static str, DVec3, [f32; 3]); 2] {
    [
        (
            "a cruise in the air, the switch on",
            on_the_floor() + DVec3::X * 10.0,
            [1.0, 0.0, 0.0],
        ),
        (
            "a walk on the floor, the switch off",
            on_the_floor(),
            [1.0, 0.0, 0.0],
        ),
    ]
}

/// A rig with a walker at `start` that moved by `stick` from the first tick to the tick `N`.
fn moved_to_n(start: DVec3, stick: [f32; 3]) -> Rig {
    let mut rig = home_rig(planet_kind());
    log_in(&mut rig, start);
    for t in T0..=N {
        let _ = tick_at(&mut rig, t, vec![stick_at(t, stick)]);
    }
    rig
}

/// ★ G-SEAM-GAP 2, A WALKER: THE CATCH-UP'S MECHANICS (§3.29). Through `step_walkers`: an arrival of tick N in a realm at
/// tick N + k takes k steps (k = 0, 3, 9), and its state equals, bit for bit, a reference walker stepped by the hold at the
/// same instants. Its stamp is N + k. `arrival_gap_ticks_max` reads k.
#[test]
fn g_seam_gap_2_an_arrival_takes_one_ordinary_step_for_each_tick_of_its_gap() {
    for (name, start, stick) in cases() {
        for k in [0_u64, 3, 9] {
            let mut rig = moved_to_n(start, stick);
            let record = walker_on(&rig).pose;
            assert_eq!(record.universe_tick, UniverseTick(N));
            let mut reference = arrive_at(&mut rig, record);
            held_steps(&mut reference, N, k, rig.world.resource::<GroundComing>().0);
            let _ = tick_at(&mut rig, N + k, vec![]);
            let after = walker_on(&rig);
            let label = format!("{name}, k {k}");
            same_walker(&after, &reference, &label);
            assert_eq!(
                after.pose.universe_tick,
                UniverseTick(N + k),
                "{label}: the stamp"
            );
            assert_eq!(
                rig.world.resource::<StubStats>().arrival_gap_ticks_max,
                k,
                "{label}: the gap"
            );
            assert!(
                after.walker.arrives & !after.walker.catches_up,
                "{label}: it holds until its first stick here, and it steps its gap once"
            );
        }
    }
}

/// ★ G-SEAM-GAP 3, THE FLUSH'S INSTANT (§3.29). The shipped pose is stamped N, and it equals, bit for bit, the walker's
/// state after its own step at N. The control: the walker's state before that step differs from the shipped place by the
/// step's own travel.
#[test]
fn g_seam_gap_3_the_source_ships_the_walkers_state_after_its_step_at_the_flushs_tick() {
    for (name, start, stick) in cases() {
        let mut rig = home_rig(planet_kind());
        log_in(&mut rig, start);
        for t in T0..N {
            let _ = tick_at(&mut rig, t, vec![stick_at(t, stick)]);
        }
        let before = walker_on(&rig);
        let sent = tick_at(
            &mut rig,
            N,
            vec![stick_at(N, stick), flush_msg(before.entity)],
        );
        let after = walker_on(&rig);
        assert_eq!(
            after.pose.universe_tick,
            UniverseTick(N),
            "{name}: stamped N"
        );
        assert!(
            to_orch(&sent).contains(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                transfer_id: TransferId(7),
                step_id: FLUSH_SOURCE_STEP,
                pose: after.pose,
                drained_seq: N - T0 + 1,
                state: vec![],
            })),
            "{name}: the source ships the walker's state after its step at N"
        );
        assert!(
            after.walker.hands_over,
            "{name}: the hand-over starts at the flush"
        );
        // The control: before the step, the walker stood one step's travel from the shipped place.
        let travel = after
            .pose
            .pos
            .delta_m(before.pose.pos, after.pose.frame.tier())
            .length();
        let model = after.pose.vel.length() * GAME_DT;
        eprintln!(
            "G-SEAM-GAP 3 CONTROL: {name}: the state before the step stands {travel:.6} m from the shipped place; one \
             step's travel {model:.6} m"
        );
        assert!(
            (travel / model - 1.0).abs() <= 0.01,
            "{name}: {travel} m against {model} m"
        );
    }
}

/// ★ G-SEAM-GAP 4, THE BOUND AND THE FUTURE (§3.29). An arrival whose record is older than the window takes one step,
/// and `arrival_gap_refused` reads 1. An arrival whose record is after the realm's tick takes no step, and
/// `arrival_ahead` reads 1. Both are exact.
#[test]
fn g_seam_gap_4_a_record_older_than_the_window_takes_one_step_and_one_ahead_takes_none() {
    let (_, start, stick) = cases()[0];
    // Older than the window: the one ordinary step of the tick, by the hold.
    let mut rig = moved_to_n(start, stick);
    let bound = u64::from(crate::stub::placement_window_ticks(
        rig.world.resource::<StubConfig>(),
    ));
    let record = walker_on(&rig).pose;
    let mut reference = arrive_at(&mut rig, record);
    let now = N + bound + 3;
    held_steps(
        &mut reference,
        now - 1,
        1,
        rig.world.resource::<GroundComing>().0,
    );
    let _ = tick_at(&mut rig, now, vec![]);
    same_walker(&walker_on(&rig), &reference, "older than the window");
    assert_eq!(walker_on(&rig).pose.universe_tick, UniverseTick(now));
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            stats.arrival_gap_refused,
            stats.arrival_ahead,
            stats.arrival_gap_ticks_max
        ),
        (1, 0, 0)
    );
    // Ahead of the realm's tick: no step.
    let mut rig = moved_to_n(start, stick);
    let record = StampedPose {
        universe_tick: UniverseTick(N + 5),
        ..walker_on(&rig).pose
    };
    let arrived = arrive_at(&mut rig, record);
    let _ = tick_at(&mut rig, N + 1, vec![]);
    same_walker(&walker_on(&rig), &arrived, "ahead");
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            stats.arrival_gap_refused,
            stats.arrival_ahead,
            stats.arrival_gap_ticks_max
        ),
        (0, 1, 0)
    );
}

/// The steps of one hand-over against the walker that never crossed: the worst speed's and place's step of the
/// destination from its promote on, of the destination at its promote, and of the source over the gap; the speed and the
/// radius of the walker at the record's tick; the source's last row before the promote and the destination's walker
/// at its promote (G-SEAM-PICTURE); and the rows of the hand-over, the source's from N to the promote and the
/// destination's from the promote on (the hand-over's G-IDENTICAL).
#[derive(Debug, Default)]
struct Seam {
    dest: (f64, f64),
    promote: (f64, f64),
    source: (f64, f64),
    speed: f64,
    radius: f64,
    last_source: Option<Dot>,
    at_promote: Option<Dot>,
    rows: Vec<Dot>,
}

/// The speed's and the place's step between two walkers.
fn step_between(a: &Dot, b: &Dot) -> (f64, f64) {
    (
        (a.pose.vel - b.pose.vel).length(),
        a.pose.pos.delta_m(b.pose.pos, a.pose.frame.tier()).length(),
    )
}

/// The larger of two steps, each part apart.
fn worst(a: (f64, f64), b: (f64, f64)) -> (f64, f64) {
    (a.0.max(b.0), a.1.max(b.1))
}

/// ★ ONE HAND-OVER THROUGH THE REAL FLOW (G-SEAM, §3.29). Walker A walks on by `script` with no crossing. Walker B is the
/// same walker on a source rig: its crossing is in flight from the tick N, it takes the real `FlushSource` at N and, with
/// its input frozen, holds over the gap. A destination rig with the same field, turn and ground takes the input slot at
/// N − 2, the directory's head at N − 1, the crossing with B's shipped record at N + 1, and the promote at N + k with the
/// script's stick (or, for the control, a still stick); then the script's stick, twenty ticks. Every rig is a planet's
/// shard ([`hand_over_on`] for another kind).
fn hand_over(
    start: DVec3,
    script: &dyn Fn(u64) -> [f32; 3],
    k: u64,
    still_at_promote: bool,
) -> Seam {
    hand_over_on(planet_kind(), start, script, k, still_at_promote)
}

/// [`hand_over`] with every rig a shard of `kind`.
fn hand_over_on(
    kind: NodeKind,
    start: DVec3,
    script: &dyn Fn(u64) -> [f32; 3],
    k: u64,
    still_at_promote: bool,
) -> Seam {
    let promote = N + k;
    let (mut a, mut b, mut d) = (home_rig(kind), home_rig(kind), home_rig(kind));
    log_in(&mut a, start);
    log_in(&mut b, start);
    let mut seam = Seam::default();
    let mut record = None;
    for t in T0..=promote + 20 {
        let _ = tick_at(&mut a, t, vec![stick_at(t, script(t))]);
        let walker = walker_on(&a);
        // The source: the script until the flush at N, then no input (the gateway froze it) while the crossing flies.
        if t < N {
            let _ = tick_at(&mut b, t, vec![stick_at(t, script(t))]);
        } else if t == N {
            let entity = walker_on(&b).entity;
            super::super::crossing::plant_crossing_in_flight(&mut b, entity);
            let sent = tick_at(&mut b, t, vec![stick_at(t, script(t)), flush_msg(entity)]);
            let shipped = walker_on(&b).pose;
            assert!(
                to_orch(&sent).contains(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                    transfer_id: TransferId(7),
                    step_id: FLUSH_SOURCE_STEP,
                    pose: shipped,
                    drained_seq: N - T0 + 1,
                    state: vec![],
                })),
                "the source ships its record at N"
            );
            assert_eq!(shipped, walker.pose, "the record is A's state at N");
            seam.rows.push(walker_on(&b));
            record = Some(shipped);
            seam.speed = walker.pose.vel.length();
            seam.radius = at_of(&walker).length();
        } else if t <= promote {
            let _ = tick_at(&mut b, t, vec![]);
            let source = walker_on(&b);
            assert!(source.walker.hands_over, "tick {t}: the source holds");
            seam.source = worst(seam.source, step_between(&source, &walker));
            seam.rows.push(source);
        }
        if t + 1 == promote {
            seam.last_source = Some(walker_on(&b));
        }
        // The destination.
        let inbound = if t == N - 2 {
            vec![open_input_slot(SESSION, GATEWAY, 5)]
        } else if t == N - 1 {
            vec![adopted_head(Fence(2))]
        } else if t == N + 1 {
            vec![crossing_msg(
                TransferId(7),
                Fence(2),
                record.expect("shipped at N"),
            )]
        } else if t == promote {
            let stick = [script(t), [0.0; 3]][usize::from(still_at_promote)];
            vec![
                promote_msg(Fence(2), NodeId(99)),
                input_msg(6, Fence(1), stick, [0.0, 0.0]),
            ]
        } else if t > promote {
            vec![input_msg(6 + t - promote, Fence(1), script(t), [0.0, 0.0])]
        } else {
            vec![]
        };
        let _ = tick_at(&mut d, t, inbound);
        if t >= promote {
            let dest = walker_on(&d);
            assert!(
                dest.authority.simulates(),
                "tick {t}: the destination owns it"
            );
            let step = step_between(&dest, &walker);
            seam.rows.push(dest);
            if t == promote {
                seam.promote = step;
                seam.at_promote = Some(dest);
                assert_eq!(
                    d.world.resource::<StubStats>().arrival_gap_ticks_max,
                    k,
                    "the catch-up steps the gap from N + 1 to N + k"
                );
            }
            seam.dest = worst(seam.dest, step);
        }
    }
    seam
}

/// G-SEAM's tolerances (§3.29): the speed's step and the place's step after a gap of `k` ticks; for a cruise, the level
/// frame's turn under a walker at `speed` m/s, `radius` m from the centre, is added.
fn seam_tolerance(k: u64, seam: &Seam, turns: bool) -> (f64, f64) {
    const UNIT_MPS2: f64 = 1.0e-6;
    let kt = k as f64 * GAME_DT;
    let turn = f64::from(u8::from(turns)) * seam.speed * seam.speed / seam.radius;
    (
        UNIT_MPS2 * kt + 2.0e-9 + turn * kt,
        0.5 * UNIT_MPS2 * kt * kt + 1.0e-6 + 0.5 * turn * kt * kt,
    )
}

/// The scripts of G-SEAM's cases: a walk on the floor (the switch off), a hover (the switch on, a still stick), and a
/// cruise at 15 m/s (the switch on); each from its steady state, and whether the level frame turns under it.
fn seam_cases() -> [(&'static str, DVec3, [f32; 3], bool); 3] {
    [
        (
            "a walk on the floor, the switch off",
            on_the_floor(),
            [1.0, 0.0, 0.0],
            false,
        ),
        (
            "a hover, the switch on",
            on_the_floor() + DVec3::X * 10.0,
            [0.0; 3],
            false,
        ),
        (
            "a cruise at 15 m/s, the switch on",
            on_the_floor() + DVec3::X * 10.0,
            [1.0, 0.0, 0.0],
            true,
        ),
    ]
}

/// ★ G-SEAM, THE HAND-OVER THROUGH THE REAL FLOW (§3.29; the tolerances written before the run). For each case and a gap
/// of k = 2, 4 and 10 ticks: the destination's speed's step against the walker that never crossed is at most
/// `k × 1 µm/s² × dt + 2 nm/s` and its place's step at most `½ × 1 µm/s² × (k × dt)² + 1 µm` (the cruise adds the level
/// frame's turn: `v²/r × k × dt` and `½ × v²/r × (k × dt)²`), at the promote and for twenty steps after it; the source's
/// own steps from N + 1 to N + k meet the same tolerance. The control: a still stick at the destination's promote fails
/// the walk and the cruise. ★ FAILED in its first run, in the cruise (§3.30: the stick's target turns with the walker's
/// facing, which twists about the up, and the tolerance counts the level's turn only; along the meridian it holds); the
/// owner's word on the options is owed (§3.30; the track recommends the twist's cure first, this tolerance as written).
/// CORRECTED after that run (its cases and tolerances unchanged): every row and the control are read before one
/// assertion each.
#[test]
fn g_seam_a_walker_crosses_with_no_step_in_its_speed_or_its_place() {
    let rows: Vec<(String, bool)> = seam_cases()
        .into_iter()
        .flat_map(|(name, start, stick, turns)| {
            [2_u64, 4, 10].map(move |k| {
                let seam = hand_over(start, &|_| stick, k, false);
                let tolerance = seam_tolerance(k, &seam, turns);
                let row = format!(
                    "{name}, k {k}: the destination {:.3e} m/s, {:.3e} m (at the promote {:.3e} m/s, {:.3e} m); the \
                     source {:.3e} m/s, {:.3e} m; the tolerance {:.3e} m/s, {:.3e} m; the speed {:.3} m/s",
                    seam.dest.0,
                    seam.dest.1,
                    seam.promote.0,
                    seam.promote.1,
                    seam.source.0,
                    seam.source.1,
                    tolerance.0,
                    tolerance.1,
                    seam.speed
                );
                eprintln!("G-SEAM READING: {row}");
                let within = (seam.dest.0 <= tolerance.0)
                    & (seam.dest.1 <= tolerance.1)
                    & (seam.source.0 <= tolerance.0)
                    & (seam.source.1 <= tolerance.1);
                (row, within)
            })
        })
        .collect();
    // The control: a still stick at the promote brakes the walk and the cruise.
    let controls: Vec<(String, bool)> = [seam_cases()[0], seam_cases()[2]]
        .into_iter()
        .map(|(name, start, stick, turns)| {
            let seam = hand_over(start, &|_| stick, 4, true);
            let tolerance = seam_tolerance(4, &seam, turns);
            let row = format!(
                "{name}, k 4, a still stick at the promote: {:.3e} m/s against {:.3e} m/s",
                seam.promote.0, tolerance.0
            );
            eprintln!("G-SEAM CONTROL: {row}");
            (row, seam.promote.0 > tolerance.0)
        })
        .collect();
    let unbraked: Vec<&String> = controls
        .iter()
        .filter(|(_, braked)| !braked)
        .map(|(row, _)| row)
        .collect();
    assert_eq!(
        unbraked,
        Vec::<&String>::new(),
        "the control: a still stick at the promote fails the tolerance"
    );
    let over: Vec<&String> = rows
        .iter()
        .filter(|(_, within)| !within)
        .map(|(row, _)| row)
        .collect();
    assert_eq!(
        over,
        Vec::<&String>::new(),
        "G-SEAM: the rows past the tolerance"
    );
}

/// ★ G-SEAM-PICTURE, THE HAND-OVER'S OWN JUMP (§3.30: a new exact gate, added after G-SEAM's first run; its tolerance
/// written before its run). For each of G-SEAM's cases and k = 2, 4 and 10: the destination's walker at its promote
/// equals, bit for bit, one ordinary stick step from the source's last row (the place's cell and offset, the velocity
/// and the up; the suit's fire and switch), so the player sees one lawful path. The facing is not compared: the adoption
/// derives the look's angles from the facing again (an older rule that part 1 does not change).
#[test]
fn g_seam_picture_the_destination_takes_up_the_sources_last_row_by_one_ordinary_step() {
    let ambient = home();
    for (name, start, stick, _) in seam_cases() {
        for k in [2_u64, 4, 10] {
            let seam = hand_over(start, &|_| stick, k, false);
            let mut one = seam.last_source.expect("the source's last row");
            let realm = WalkerRealm {
                ambient: &ambient,
                ground: Some(&Round::PLAIN),
                coming: false,
                instants: (
                    kinematics::secs_since_epoch(N + k - 1, 1.0 / GAME_DT),
                    kinematics::secs_since_epoch(N + k, 1.0 / GAME_DT),
                ),
                dt_s: GAME_DT,
            };
            assert!(
                walker_step(&mut one, Intent::Stick(stick), &realm).is_some(),
                "the reference steps"
            );
            let dest = seam.at_promote.expect("the destination at its promote");
            let label = format!("{name}, k {k}");
            assert_eq!(
                dest.pose.pos.cell(),
                one.pose.pos.cell(),
                "{label}: the cell"
            );
            assert_eq!(
                dest.pose.pos.offset().to_array().map(f64::to_bits),
                one.pose.pos.offset().to_array().map(f64::to_bits),
                "{label}: the offset"
            );
            assert_eq!(
                dest.pose.vel.to_array().map(f64::to_bits),
                one.pose.vel.to_array().map(f64::to_bits),
                "{label}: the velocity"
            );
            assert_eq!(
                dest.up.to_array().map(f64::to_bits),
                one.up.to_array().map(f64::to_bits),
                "{label}: the up"
            );
            assert_eq!(
                dest.walker.fires, one.walker.fires,
                "{label}: the suit fires"
            );
            assert_eq!(
                dest.walker.suit.map(|s| s.engaged),
                one.walker.suit.map(|s| s.engaged),
                "{label}: the switch"
            );
        }
    }
}

/// ★ G-IDENTICAL FOR THE HAND-OVER (HR4; S1.9 part 1; added after the review, its tolerance written before its run in the
/// step 1 plan's §3.30). G-SEAM's flow with every rig on a star system's shard equals, byte for byte, the same flow on
/// planets' shards, at every tick: the source's walker from N to the promote and the destination's walker from the
/// promote to twenty ticks after it (the place's cell and offset, the velocity, the facing, the up, the suit's fire and
/// switch). G-SEAM's three cases at k = 4.
#[test]
fn g_identical_a_hand_over_runs_by_the_same_bits_on_a_star_systems_shard_and_a_planets_shard() {
    for (name, start, stick, _) in seam_cases() {
        let system = hand_over_on(system_kind(), start, &|_| stick, 4, false);
        let planet = hand_over_on(planet_kind(), start, &|_| stick, 4, false);
        assert_eq!(system.rows.len(), planet.rows.len(), "{name}: the rows");
        assert_eq!(
            planet.rows.len(),
            1 + 4 + 21,
            "{name}: the source at N and over the gap, then the destination from the promote"
        );
        for (i, (a, b)) in system.rows.iter().zip(&planet.rows).enumerate() {
            same_walker(a, b, &format!("{name}, row {i}"));
        }
    }
}

/// ★ THE FALL THROUGH A CROSSING, A READING (§3.29; NOT A GATE in part 1). A walker with its switch off jumps and crosses
/// while it rises. The destination gives it the login suit, whose first step sets the switch on in the air. Part 2 (the
/// records cross, SL6) makes it a gate. ★ CORRECTED after the run (§3.30, the fall's cause): the model `g·k·dt` was wrong,
/// because it counted the hold only. The destination's last catch-up step reads the still stick that came with the
/// promote, and with the switch on a still stick holds still: the suit brakes at its full rating for one step. So the
/// step is the rating's step plus the pull's, less the pull over the gap: 1.0 + 0.198 − 4 × 0.198 = 0.406 m/s at
/// k = 4 (the pull 9.892 m/s² at the place). After the promote the walker hovers.
#[test]
fn reading_a_walker_falls_through_a_crossing_with_its_switch_off() {
    const JUMP: u64 = N - 5;
    let script = |t: u64| -> [f32; 3] { if t == JUMP { [0.0, 0.0, 1.0] } else { [0.0; 3] } };
    let k = 4;
    let seam = hand_over(on_the_floor(), &script, k, false);
    eprintln!(
        "THE FALL READING: k {k}: the destination's speed step at the promote {:.4} m/s, its place step {:.4} m",
        seam.promote.0, seam.promote.1
    );
}
