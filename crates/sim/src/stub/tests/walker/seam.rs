//! ★ S1.9 PART 1's GATES: THE GAP BY THE LAW (the physics track's step 1; the step 1 plan's §3.29, every gate and every
//! tolerance written before the build and the run; the owner's word "Proceed with 1.9", 2026-12-13).
//!
//! The rigs stand on the home planet's field, its told turn, its level and its plain ground, at the game's step (0.02 s).
//! A crossing is played through the real messages: the source takes the `FlushSource`; the destination takes the input
//! slot, the directory's head, the crossing and the promote. G-SEAM-GAP 1 (a hull, the book) is in `stub::drive`'s tests.

use super::super::long_gap::{flush_toward, the_record_in};
use super::*;
use crate::stub::stand::GroundComing;
use vd_core::entity_kind::EntityKind;
use vd_core::occupant::Records;
use vd_core::tlv::TlvWriter;

/// The universe tick of the first tick of every rig here.
pub(super) const T0: u64 = 100;
/// The tick of the record in the gates: sixty ticks after the first, so every case is at its steady state.
pub(super) const N: u64 = T0 + 59;

/// A rig of `kind` on the home planet's field, its told turn, its level and its plain ground, at the game's step.
pub(super) fn home_rig(kind: NodeKind) -> Rig {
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

/// ★ THE REALM AT THE SEAM OF THESE GATES (F8-16a; the step 1 plan's §3.124 item 2): a hull that stands in the planet's
/// realm, so the planet's realm is the one ROUND the seam, and the hold of a hand-over is the planet's own: it holds the
/// walker against the planet's turn and follows its level. The hull's axes and its centre are the planet's, so a record in
/// its frame has the same numbers in both.
///
/// **Example.** A player cruises over the plain into the door of a parked hull, or out of it.
fn the_hull() -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0))
}

/// The hull stands on `rig`, the planet's shard.
fn a_hull_stands_on(rig: &mut Rig) {
    let planet = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e8);
    let hull = region(the_hull(), Some(config().realm), DVec3::ZERO, 1.0e7);
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), planet, hull]).with_own_realm(config().realm);
}

/// One tick of `rig` at the universe tick `t`, its told row speaking at `t`, with `inbound`.
pub(super) fn tick_at(
    rig: &mut Rig,
    t: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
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
pub(super) fn log_in(rig: &mut Rig, start: DVec3) {
    let mut spawn = StampedPose::at_rest(config().frame, start, UniverseTick(T0));
    spawn.orient = kinematics::orient_in_frame(start.normalize(), 0.0, 0.0);
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(spawn));
    let _ = rig.confirm_entity_grant(SESSION);
}

/// The input of the tick `t` on a source or a reference rig (its sequence number counts from the first tick).
pub(super) fn stick_at(t: u64, stick: [f32; 3]) -> Inbound {
    input_msg(t - T0 + 1, Fence(1), stick, [0.0, 0.0])
}

/// The walker on `rig` (the session's dot).
pub(super) fn walker_on(rig: &Rig) -> Dot {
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
    steps_by(dot, Intent::Hold, (n, k), coming);
}

/// As [`held_steps`], `k` steps by `intent`.
fn steps_by(dot: &mut Dot, intent: Intent, (n, k): (u64, u64), coming: bool) {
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
            // The reference of a catch-up steps as one.
            catching_up: true,
            spin: DVec3::ZERO,
            at_the_seam: false,
        };
        assert!(
            walker_step(dot, intent, &realm).is_some(),
            "the reference steps"
        );
    }
}

/// Two walkers' states are equal, bit for bit: the place's cell and offset, the velocity, the facing, the up, whether the
/// suit fires, and its switch.
pub(super) fn same_walker(a: &Dot, b: &Dot, label: &str) {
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
    assert_eq!(
        a.walker().fires,
        b.walker().fires,
        "{label}: the suit fires"
    );
    assert_eq!(
        a.walker().suit.map(|s| s.engaged),
        b.walker().suit.map(|s| s.engaged),
        "{label}: the switch"
    );
}

/// The place on the plain under the fixture's start (the walker's feet on the floor).
pub(super) fn on_the_floor() -> DVec3 {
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
pub(super) fn moved_to_n(start: DVec3, stick: [f32; 3]) -> Rig {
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
                after.walker().arrives.is_some() & !after.walker().catches_up,
                "{label}: it holds until its first stick here, and it steps its gap once"
            );
        }
    }
}

/// One G-ARRIVAL-NO-GROUND run on a rig of `kind`: the walker moves by `stick` from `start` to the tick `N` on the plain,
/// then its realm's ground becomes `ground`, it arrives at its own record of `N`, and the realm ticks at `N + k`. The rig.
fn arrival_over(
    kind: NodeKind,
    start: DVec3,
    stick: [f32; 3],
    ground: Option<Box<dyn Ground>>,
    k: u64,
) -> Rig {
    let mut rig = home_rig(kind);
    log_in(&mut rig, start);
    for t in T0..=N {
        let _ = tick_at(&mut rig, t, vec![stick_at(t, stick)]);
    }
    let record = walker_on(&rig).pose;
    assert_eq!(record.universe_tick, UniverseTick(N));
    rig.world.insert_resource(GroundSource(ground));
    let _ = arrive_at(&mut rig, record);
    let _ = tick_at(&mut rig, N + k, vec![]);
    rig
}

/// A ground that answers nothing anywhere: the plain, not held.
fn unheld() -> Option<Box<dyn Ground>> {
    Some(Box::new(Round {
        held: false,
        ..Round::PLAIN
    }))
}

/// The largest gap `rig` stepped.
fn gap_of(rig: &Rig) -> u64 {
    rig.world.resource::<StubStats>().arrival_gap_ticks_max
}

/// The walker's distance from its realm's centre, metres.
fn radius_of(dot: &Dot) -> f64 {
    dot.pose
        .pos
        .delta_m(LatticePos::ORIGIN, dot.pose.frame.tier())
        .length()
}

/// ★ G-ARRIVAL-NO-GROUND (S1.8's rider (e); the step 1 plan §3.45 gate 9, written there before the run). A walker arrives
/// with a gap of 4 ticks in a realm that holds ground, but none under the walker (`floor_at` answers nothing). It steps its
/// whole gap with no floor (an arrival never waits, PH22): its state equals, bit for bit, the state of the same steps in
/// open space (a realm with no ground), its stamp is N + 4 and the gap reads 4. Both cases, on a star system's shard and on
/// a planet's shard, and the two kinds give the same bits (HR4).
///
/// ADDED after the run (the step 1 plan §3.47), for the two items the rider registers:
/// 1. After its gap, over ground that still answers nothing, the walker waits: at N + 5 its state is its state at N + 4,
///    bit for bit, and its stamp reads N + 5 (exact). CORRECTED at its first run: the clause first asked for the stamp
///    N + 4 and FAILED with N + 5. A player's continuity is `Frozen`, so the re-advance gives a walker that waits the
///    realm's tick and leaves its place.
/// 2. A reading: the walk's case on a planet's shard, its ground back after the gap. The floor puts the walker back onto
///    it in one step. The size of that step at a gap of 4 ticks and at the ledger's window (PH16 asks for the step's size).
///
/// **Example.** A player falls from a hull's ramp into the home planet's realm while the planet's shard has no tile under
/// the player yet. The player's first step there takes the four ticks of the gap and falls on; the player never stops in
/// the air.
#[test]
fn g_arrival_no_ground_an_arrival_steps_its_whole_gap_where_its_ground_answers_nothing() {
    for (name, start, stick) in cases() {
        let mut by_kind = Vec::new();
        for (shard, kind) in [
            ("a star system's shard", system_kind()),
            ("a planet's shard", planet_kind()),
        ] {
            let label = format!("{name}, {shard}");
            let mut over_none = arrival_over(kind, start, stick, unheld(), 4);
            let in_open_space = arrival_over(kind, start, stick, None, 4);
            let after_gap = walker_on(&over_none);
            same_walker(&after_gap, &walker_on(&in_open_space), &label);
            assert_eq!(
                after_gap.pose.universe_tick,
                UniverseTick(N + 4),
                "{label}: the stamp"
            );
            assert_eq!(gap_of(&over_none), 4, "{label}: the gap");
            assert_eq!(gap_of(&in_open_space), 4, "{label}: the gap in open space");
            // Item 1: after its gap it waits.
            let _ = tick_at(&mut over_none, N + 5, vec![]);
            let waited = walker_on(&over_none);
            same_walker(
                &waited,
                &after_gap,
                &format!("{label}: it waits after its gap"),
            );
            assert_eq!(
                waited.pose.universe_tick,
                UniverseTick(N + 5),
                "{label}: the stamp after its gap"
            );
            by_kind.push(after_gap);
        }
        same_walker(
            &by_kind[0],
            &by_kind[1],
            &format!("{name}: the two shard kinds"),
        );
    }
    // Item 2: the put-back, a reading.
    let (_, start, stick) = cases()[1];
    let window = {
        let rig = home_rig(planet_kind());
        u64::from(crate::stub::placement_window_ticks(
            rig.world.resource::<StubConfig>(),
        ))
    };
    let at_n = radius_of(&walker_on(&moved_to_n(start, stick)));
    for k in [4, window] {
        let mut rig = arrival_over(planet_kind(), start, stick, unheld(), k);
        assert_eq!(gap_of(&rig), k, "a gap of {k} ticks is stepped");
        let fell = walker_on(&rig);
        rig.world
            .insert_resource(GroundSource(Some(Box::new(Round::PLAIN))));
        let _ = tick_at(&mut rig, N + k + 1, vec![]);
        let back = walker_on(&rig);
        let put_back_m = radius_of(&back) - radius_of(&fell);
        println!(
            "G-ARRIVAL-NO-GROUND READING: a walk's arrival with a gap of {k} ticks fell to {:.4} m under its place at N; \
             its ground back, the floor put it {put_back_m:.4} m up in one step",
            at_n - radius_of(&fell)
        );
        assert!(
            put_back_m > 0.0,
            "gap {k}: the floor puts the walker back up"
        );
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
        // ★ CORRECTED by slice 2's part 2d (the step 1 plan's §3.68 item 12, named before the run): the walker's crossing
        // is in flight here, as it always is on the shipped path. Only the flush of that crossing starts the hold.
        super::super::crossing::plant_crossing_in_flight(&mut rig, before.entity);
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
                // ★ CORRECTED by S1.9 part 2 (§3.31 gate 8, named before the run): the walker's records, not no bytes.
                state: after.walker().records().blob(after.entity),
            })),
            "{name}: the source ships the walker's state after its step at N"
        );
        assert!(
            after.walker().hands_over.is_some(),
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
///
/// ★ CORRECTED by F8-16a (§3.124 items 4 and 5): the first case is the step's own defence now. A promote counts such a
/// record as one of the window's oldest tick (G-GAP-LONG, G-REHOME-RESTORE g), so this gate puts the older record there by
/// hand. ★ RESTATED with rule 4's last part (G-FIRST-STICK): its one step is the one of the take-over's own tick, and that
/// one holds, whatever stick came.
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
    let coming = rig.world.resource::<GroundComing>().0;
    held_steps(&mut reference, now - 1, 1, coming);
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
/// destination from its promote on, of the destination at its promote ★ and one tick behind it, where the first stick acts
/// (rule 4), and of the source over the gap; the speed and the radius of the walker at the record's tick; the source's last row before the promote and the destination's walker
/// at its promote (G-SEAM-PICTURE); and the rows of the hand-over, the source's from N to the promote and the
/// destination's from the promote on (the hand-over's G-IDENTICAL).
#[derive(Debug, Default)]
struct Seam {
    dest: (f64, f64),
    promote: (f64, f64),
    behind: (f64, f64),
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
/// script's stick (or, for the control, a still stick there and in the tick behind it); then the script's stick, twenty
/// ticks. Every rig is a planet's shard ([`hand_over_on`] for another kind).
///
/// ★ CORRECTED by F8-16a (named before the run): the record goes over the edge of a hull that stands on the planet
/// ([`the_hull`]), as every record in the game goes over the edge of a child. Before, it stood in the planet's own frame, as if
/// the walker left the planet itself 10 m over its plain; there the walker flies straight on, and is not carried round.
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
    a_hull_stands_on(&mut d);
    let mut seam = Seam::default();
    let mut record = None;
    let mut shipped_state = Vec::new();
    for t in T0..=promote + 20 {
        let _ = tick_at(&mut a, t, vec![stick_at(t, script(t))]);
        let walker = walker_on(&a);
        // The source: the script until the flush at N, then no input (the gateway froze it) while the crossing flies.
        if t < N {
            let _ = tick_at(&mut b, t, vec![stick_at(t, script(t))]);
        } else if t == N {
            let entity = walker_on(&b).entity;
            a_hull_stands_on(&mut b);
            super::super::crossing::plant_crossing_in_flight(&mut b, entity);
            let words = vec![stick_at(t, script(t)), flush_toward(entity, the_hull())];
            let sent = tick_at(&mut b, t, words);
            let source = walker_on(&b);
            // The record has the walker's own numbers in the hull's frame: the place, the speed and the tick bit for bit,
            // and the facing as the conversion writes it (made one long again).
            let (shipped, _) = the_record_in(&sent).expect("the source ships its record at N");
            assert_eq!(
                (
                    shipped.frame,
                    shipped.pos,
                    shipped.vel,
                    shipped.universe_tick
                ),
                (
                    frame_of(the_hull()),
                    source.pose.pos,
                    source.pose.vel,
                    UniverseTick(N)
                ),
                "the record is the walker's state at N, over the hull's edge"
            );
            assert!(shipped.orient.abs_diff_eq(source.pose.orient, 1.0e-15));
            // The source ships its record at N with the walker's records (★ CORRECTED by §3.31 gate 8, named before the
            // run: before cure 1 it shipped no bytes). The destination's crossing carries the bytes the source shipped.
            shipped_state = records_of(&source.walker()).blob(entity);
            assert!(
                to_orch(&sent).contains(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                    transfer_id: TransferId(7),
                    step_id: FLUSH_SOURCE_STEP,
                    pose: shipped,
                    drained_seq: N - T0 + 1,
                    state: shipped_state.clone(),
                },)),
                "the source ships its record at N with its records"
            );
            assert_eq!(source.pose, walker.pose, "the record is A's state at N");
            seam.rows.push(walker_on(&b));
            record = Some(shipped);
            seam.speed = walker.pose.vel.length();
            seam.radius = at_of(&walker).length();
        } else if t <= promote {
            let _ = tick_at(&mut b, t, vec![]);
            let source = walker_on(&b);
            assert!(
                source.walker().hands_over.is_some(),
                "tick {t}: the source holds"
            );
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
            vec![crossing_msg_with(
                TransferId(7),
                Fence(2),
                record.expect("shipped at N"),
                shipped_state.clone(),
            )]
        } else if t == promote {
            let stick = [script(t), [0.0; 3]][usize::from(still_at_promote)];
            vec![
                promote_msg(Fence(2), NodeId(99)),
                input_msg(6, Fence(1), stick, [0.0, 0.0]),
            ]
        } else if t > promote {
            let is_still = still_at_promote & (t == promote + 1);
            let stick = [script(t), [0.0; 3]][usize::from(is_still)];
            vec![input_msg(6 + t - promote, Fence(1), stick, [0.0, 0.0])]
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
            if t == promote + 1 {
                seam.behind = step;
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
/// the walk and the cruise, ★ one tick behind the promote since F8-16a (rule 4: the first stick acts there). ★ FAILED in
/// its first run, in the cruise (§3.30: the stick's target turns with the walker's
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
                seam.behind.0, tolerance.0
            );
            eprintln!("G-SEAM CONTROL: {row}");
            (row, seam.behind.0 > tolerance.0)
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

/// The rows of a seam gate: for each of G-SEAM's cases at k = 2, 4 and 10, the reading and whether it is within
/// `seam_tolerance` (the level's turn counted where the case turns and `count_turn` holds); and the controls (a still
/// stick at the promote, k = 4, the walk and the cruise), the reading and whether it fails that tolerance.
type SeamRows = (Vec<(String, bool)>, Vec<(String, bool)>);

fn seam_rows(gate: &str, count_turn: bool) -> SeamRows {
    let rows = seam_cases()
        .into_iter()
        .flat_map(|(name, start, stick, turns)| {
            [2_u64, 4, 10].map(move |k| {
                let seam = hand_over(start, &|_| stick, k, false);
                let tolerance = seam_tolerance(k, &seam, turns & count_turn);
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
                eprintln!("{gate} READING: {row}");
                let within = (seam.dest.0 <= tolerance.0)
                    & (seam.dest.1 <= tolerance.1)
                    & (seam.source.0 <= tolerance.0)
                    & (seam.source.1 <= tolerance.1);
                (row, within)
            })
        })
        .collect();
    let controls = [seam_cases()[0], seam_cases()[2]]
        .into_iter()
        .map(|(name, start, stick, turns)| {
            let seam = hand_over(start, &|_| stick, 4, true);
            let tolerance = seam_tolerance(4, &seam, turns & count_turn);
            let row = format!(
                "{name}, k 4, a still stick at the promote: {:.3e} m/s against {:.3e} m/s",
                seam.behind.0, tolerance.0
            );
            eprintln!("{gate} CONTROL: {row}");
            (row, seam.behind.0 > tolerance.0)
        })
        .collect();
    (rows, controls)
}

/// The rows of `rows` whose flag is false.
fn failing(rows: &[(String, bool)]) -> Vec<&String> {
    rows.iter()
        .filter(|(_, flag)| !flag)
        .map(|(row, _)| row)
        .collect()
}

/// ★ G-SEAM-LEVEL (§3.31 gate 4; cure 3; the tolerance written before the build and the run). G-SEAM's flow and cases at
/// k = 2, 4 and 10, against G-SEAM's tolerance WITHOUT the level's turn (`seam_tolerance(k, seam, false)`) in every case:
/// the source over the gap, and the destination at its promote and for twenty steps after it. The control: a still stick
/// at the promote fails the walk and the cruise. Every row and the control are read before one assertion each.
#[test]
fn g_seam_level_a_walker_crosses_with_no_step_and_no_turn_of_its_level() {
    let (rows, controls) = seam_rows("G-SEAM-LEVEL", false);
    assert_eq!(
        failing(&controls),
        Vec::<&String>::new(),
        "the control: a still stick at the promote fails the tolerance"
    );
    assert_eq!(
        failing(&rows),
        Vec::<&String>::new(),
        "G-SEAM-LEVEL: the rows past the tolerance"
    );
}

/// ★ G-SEAM-PICTURE, THE HAND-OVER'S OWN JUMP (§3.30: a new exact gate, added after G-SEAM's first run; its tolerance
/// written before its run). For each of G-SEAM's cases and k = 2, 4 and 10: the destination's walker at its promote
/// equals, bit for bit, one ordinary step of the hold from the source's last row (the place's cell and offset, the velocity
/// and the up; the suit's fire and switch), so the player sees one lawful path. (★ RESTATED by F8-16a, rule 4: it was a
/// step of the stick. The source's copy holds in that tick, so the two computers have the walker at one place in it.) The
/// facing is not compared: the adoption derives the look's angles from the facing again (an older rule that part 1 does
/// not change).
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
                catching_up: false,
                spin: DVec3::ZERO,
                at_the_seam: false,
            };
            assert!(
                walker_step(&mut one, Intent::Hold, &realm).is_some(),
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
                dest.walker().fires,
                one.walker().fires,
                "{label}: the suit fires"
            );
            assert_eq!(
                dest.walker().suit.map(|s| s.engaged),
                one.walker().suit.map(|s| s.engaged),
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
/// ★ §3.31 gate 7 adds G-SEAM-FALL's case at k = 4 as its fourth case.
#[test]
fn g_identical_a_hand_over_runs_by_the_same_bits_on_a_star_systems_shard_and_a_planets_shard() {
    for (name, start, stick, _) in seam_cases() {
        identical_hand_over(name, start, &|_| stick);
    }
    identical_hand_over(
        "a fall with the switch off (G-SEAM-FALL)",
        on_the_floor(),
        &fall_at_the_jump,
    );
}

/// One G-IDENTICAL case of the hand-over at k = 4: the rows on a star system's shard and on planets' shards, bit for bit.
fn identical_hand_over(name: &str, start: DVec3, script: &dyn Fn(u64) -> [f32; 3]) {
    let system = hand_over_on(system_kind(), start, script, 4, false);
    let planet = hand_over_on(planet_kind(), start, script, 4, false);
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

/// The tick of the jump in G-SEAM-FALL: five ticks before the record.
const JUMP: u64 = N - 5;

/// G-SEAM-FALL's script: a walk on the floor, `Space` at the jump only, then a still stick.
fn fall_at_the_jump(t: u64) -> [f32; 3] {
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0; 3]][usize::from(t >= JUMP) + usize::from(t > JUMP)]
}

/// A stick script: the stick at each tick.
type Script = fn(u64) -> [f32; 3];

/// G-SEAM-FALL's variant: a walk on the floor, then `Space` held from the jump on.
fn fall_with_space_held(t: u64) -> [f32; 3] {
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]][usize::from(t >= JUMP)]
}

/// ★ G-SEAM-FALL (§3.31 gate 5; cure 1; it replaces part 1's reading `reading_a_walker_falls_through_a_crossing_with_its_
/// switch_off`; the tolerances written before the build and the run). A walk on the floor with the switch off; `Space` at
/// N − 5 only (the jump); then a still stick. The source ships its records, and the destination's crossing carries the
/// shipped bytes. k = 2, 4 and 10; a variant holds `Space` from the jump on. THE TOLERANCES: G-SEAM's tolerance without
/// the level's turn, for the source and the destination (the speed and the place); at every row of the source and the
/// destination the switch reads off and the suit does not fire. Every row is read before one assertion.
#[test]
fn g_seam_fall_a_walker_with_its_switch_off_falls_on_through_a_crossing() {
    let scripts: [(&str, Script); 2] = [
        ("Space at the jump only", fall_at_the_jump),
        ("Space held from the jump", fall_with_space_held),
    ];
    let rows: Vec<(String, bool)> = scripts
        .into_iter()
        .flat_map(|(name, script)| {
            [2_u64, 4, 10].map(move |k| {
                let seam = hand_over(on_the_floor(), &script, k, false);
                let tolerance = seam_tolerance(k, &seam, false);
                let on = seam
                    .rows
                    .iter()
                    .filter(|d| (d.walker().suit.map(|s| s.engaged) != Some(Some(false))) | d.walker().fires)
                    .count();
                let row = format!(
                    "{name}, k {k}: the destination {:.3e} m/s, {:.3e} m (at the promote {:.3e} m/s, {:.3e} m); the \
                     source {:.3e} m/s, {:.3e} m; the tolerance {:.3e} m/s, {:.3e} m; rows with the switch on or the suit \
                     firing {on} of {}",
                    seam.dest.0,
                    seam.dest.1,
                    seam.promote.0,
                    seam.promote.1,
                    seam.source.0,
                    seam.source.1,
                    tolerance.0,
                    tolerance.1,
                    seam.rows.len()
                );
                eprintln!("G-SEAM-FALL READING: {row}");
                let within = (seam.dest.0 <= tolerance.0)
                    & (seam.dest.1 <= tolerance.1)
                    & (seam.source.0 <= tolerance.0)
                    & (seam.source.1 <= tolerance.1)
                    & (on == 0);
                (row, within)
            })
        })
        .collect();
    assert_eq!(
        failing(&rows),
        Vec::<&String>::new(),
        "G-SEAM-FALL: the rows past the tolerance"
    );
}

/// A source rig whose walker logged in on the plain and stood with a still stick from the first tick to N − 1, each input
/// carrying the switch bit `bits(t)`; `fit` changes its records first (a fixture: the characters' records are not built).
fn standing_source(bits: &dyn Fn(u64) -> u32, fit: &dyn Fn(&mut Dot)) -> Rig {
    let mut rig = home_rig(planet_kind());
    log_in(&mut rig, on_the_floor());
    fit(rig
        .world
        .resource_mut::<Dots>()
        .0
        .get_mut(&SESSION)
        .expect("the walker"));
    for t in T0..N {
        let _ = tick_at(
            &mut rig,
            t,
            vec![input_msg_bits(
                t - T0 + 1,
                Fence(1),
                [0.0; 3],
                [0.0, 0.0],
                bits(t),
            )],
        );
    }
    rig
}

/// The walker's records as the codec reads them.
pub(super) fn records_of(walker: &Walker) -> Records {
    Records {
        body: walker.body,
        suit: walker.suit,
        switch_seen: walker.switch_seen,
    }
}

/// ★ G-RECORDS, THE FLOW (§3.31 gate 6; cure 1; written before the build and the run). Through the real flow (the
/// source's flush at N, the shipped bytes, the destination's crossing at N + 1), three walkers: the switch off (born on
/// the floor, its first input read), the switch on (`X` pressed) and no suit. Each arrives with the source's body, suit,
/// switch and parity, and with the state that an arrival sets (no boost, no wait, no hand-over; it holds, steps its gap
/// and takes the realm's up; its suit's fire a reading not taken yet). THE SIZE: the shipped blobs are 104, 104 and 78
/// bytes exactly, each within the kind's cap.
#[test]
fn g_records_a_walker_arrives_with_the_records_its_source_shipped() {
    use vd_core::controls::{SUIT_SWITCH_INDEX, mask_of};
    let press = |t: u64| mask_of(SUIT_SWITCH_INDEX) * u32::from(t >= N - 10);
    let cases: [(&str, Rig, usize); 3] = [
        ("the switch off", standing_source(&|_| 0, &|_| {}), 104),
        ("the switch on", standing_source(&press, &|_| {}), 104),
        (
            "no suit",
            standing_source(&|_| 0, &|dot| dot.walker_mut().suit = None),
            78,
        ),
    ];
    for (name, mut b, size) in cases {
        let entity = walker_on(&b).entity;
        super::super::crossing::plant_crossing_in_flight(&mut b, entity);
        let bits = press(N) * u32::from(name == "the switch on");
        let sent = tick_at(
            &mut b,
            N,
            vec![
                input_msg_bits(N - T0 + 1, Fence(1), [0.0; 3], [0.0, 0.0], bits),
                flush_msg(entity),
            ],
        );
        let source = walker_on(&b);
        let blob = records_of(&source.walker()).blob(entity);
        let shipped =
            to_orch(&sent).contains(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                transfer_id: TransferId(7),
                step_id: FLUSH_SOURCE_STEP,
                pose: source.pose,
                drained_seq: N - T0 + 1,
                state: blob.clone(),
            }));
        eprintln!(
            "G-RECORDS READING: {name}: the records {:?}; the blob {} bytes (the forecast {size}); shipped {shipped}",
            records_of(&source.walker()),
            blob.len()
        );
        let mut d = home_rig(planet_kind());
        for t in T0..=N + 1 {
            let inbound = if t == N - 2 {
                vec![open_input_slot(SESSION, GATEWAY, 5)]
            } else if t == N - 1 {
                vec![adopted_head(Fence(2))]
            } else if t == N + 1 {
                vec![crossing_msg_with(
                    TransferId(7),
                    Fence(2),
                    source.pose,
                    blob.clone(),
                )]
            } else {
                vec![]
            };
            let _ = tick_at(&mut d, t, inbound);
        }
        let arrived = walker_on(&d).walker();
        let expected = Walker {
            fires: false,
            boost: false,
            waits: false,
            hands_over: None,
            arrives: Some(source.pose.universe_tick),
            catches_up: true,
            takes_up: true,
            // Its record stands in this realm's own frame: it came down, turns against the realm's own turn and flies
            // straight on beside the realm.
            went_on: super::super::kinds::CAME_DOWN,
            // The reach is not in the records (S1.9 part 3; §3.48 item 2): an arrival states none until its first step.
            window_travel_m: None,
            ..source.walker()
        };
        assert_eq!(
            (shipped, blob.len(), arrived),
            (true, size, expected),
            "{name}: the shipped records, their size, and the walker that arrives"
        );
        assert_eq!(d.world.resource::<StubStats>().crossings_applied, 1);
    }
}

/// ★ G-RECORDS, A SHARD GIVES NO SUIT (§3.31 item 4; PH32 item 1). ★ CORRECTED by PH33 (the step 1 plan's §3.33 item 2
/// and gate 3b, named before the run): part 2 read the human body with no suit in the destination's input slot and in a
/// re-home's orphan; since PH33 the slot holds no state at all until the crossing lands, and a re-home with a pose alone
/// builds no orphan.
#[test]
fn g_records_a_shard_gives_no_suit_to_an_input_slot_or_an_orphan() {
    let mut d = home_rig(planet_kind());
    let _ = tick_at(&mut d, T0, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let slot = walker_on(&d).walker;
    let mut orphan = Rig::new();
    orphan.grant_realm();
    let _ = orphan.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(7),
            universe_epoch: vd_core::EpochId(1),
            subject: DirectoryKey::Entity(SUBJECT),
            new_fence: Fence(2),
            step_id: RE_HOME_STEP,
            state: ReHomeState::PoseOnly(crossing_pose()),
            source: NodeId(99),
        }),
    )]);
    let minted = orphan
        .world
        .resource::<Dots>()
        .0
        .get(&SessionId(SUBJECT.0))
        .copied();
    assert_eq!(
        (slot, minted),
        (None, None),
        "the slot holds no state, and a pose alone builds no orphan"
    );
}

/// ★ G-RECORDS, THE REFUSALS (§3.31 gate 6; cure 1; written before the build and the run). On a destination whose input
/// slot holds the placeholder: an empty blob; the ship's schema; a blob without the suit's tag; a NaN in the legs' push; a
/// negative reach; a blob that requires a tag 4; a blob one byte over the kind's cap (an unknown optional tag fills it);
/// good records under an id of no kind (tag 99). THE TOLERANCE: each refusal counts one, acks nothing, applies nothing,
/// and leaves the placeholder. The controls: a crossing with the same transfer and good records then applies; on another
/// destination, an unknown optional tag under the cap is read and skipped. ★ CORRECTED by PH33 (the step 1 plan's §3.33
/// items 1 and 2 and gate 4, named before the run): the slot holds no state (the placeholder's place), and the id of no
/// kind finds no row on the table of kinds, so its refusal counts on `crossing_kind_refused` in place of
/// `crossing_records_refused`; each refusal still counts one, acks nothing and applies nothing.
#[test]
fn g_records_the_destination_refuses_a_crossing_whose_records_it_cannot_read() {
    let good = Records {
        body: HUMAN_BODY,
        suit: Some(Suit {
            rating: EVA_SUIT,
            engaged: Some(false),
        }),
        switch_seen: Some(false),
    };
    let writer = |records: &Records| {
        TlvWriter::new(vd_core::entity_kind::SchemaId(1))
            .required(1, &records.body)
            .expect("the body")
            .required(2, &records.suit)
            .expect("the suit")
            .required(3, &records.switch_seen)
            .expect("the parity")
    };
    let cap = usize::from(EntityKind::Player.def().max_state_bytes);
    let filled = |total: usize| {
        writer(&good)
            .optional(9, &vec![0u8; total - good.blob(SUBJECT).len() - 6 - 2])
            .expect("an unknown optional tag")
            .finish()
    };
    let no_kind = EntityId(99u128 << 120);
    let ship = EntityId::pack(EntityKind::Ship, 1, 2, 3);
    let mut nan = good;
    nan.body.legs.push_mps2 = f64::NAN;
    let mut reach = good;
    reach.body.reach_m = -1.8;
    let refusals: [(&str, EntityId, Vec<u8>); 8] = [
        ("an empty blob", SUBJECT, Vec::new()),
        ("the ship's schema", SUBJECT, good.blob(ship)),
        (
            "no suit's tag",
            SUBJECT,
            TlvWriter::new(vd_core::entity_kind::SchemaId(1))
                .required(1, &good.body)
                .expect("the body")
                .required(3, &good.switch_seen)
                .expect("the parity")
                .finish(),
        ),
        ("a NaN in the legs' push", SUBJECT, nan.blob(SUBJECT)),
        ("a negative reach", SUBJECT, reach.blob(SUBJECT)),
        (
            "a required tag 4",
            SUBJECT,
            writer(&good).required(4, &0u8).expect("tag 4").finish(),
        ),
        ("one byte over the cap", SUBJECT, filled(cap + 1)),
        (
            "good records under an id of no kind",
            no_kind,
            good.blob(SUBJECT),
        ),
    ];
    let mut d = home_rig(planet_kind());
    let _ = tick_at(&mut d, T0, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = tick_at(&mut d, T0 + 1, vec![adopted_head(Fence(2))]);
    let placeholder = walker_on(&d);
    let at = on_the_floor() + DVec3::X * 10.0;
    let mut rows = Vec::new();
    for (i, (name, entity, state)) in refusals.into_iter().enumerate() {
        let t = T0 + 2 + i as u64;
        let pose = StampedPose::at_rest(config().frame, at, UniverseTick(t - 1));
        let sent = tick_at(
            &mut d,
            t,
            vec![crossing_msg_of(
                entity,
                TransferId(7),
                Fence(2),
                pose,
                state,
            )],
        );
        let stats = d.world.resource::<StubStats>();
        let now = walker_on(&d);
        let row = (
            name,
            stats.crossing_records_refused + stats.crossing_kind_refused,
            stats.crossing_kind_refused,
            acked(&sent, TransferId(7)),
            stats.crossings_applied,
            stats.crossings_buffered,
            (now.walker == placeholder.walker) & (now.pose == placeholder.pose),
        );
        eprintln!("G-RECORDS REFUSAL READING: {row:?}");
        rows.push(row);
    }
    let expected: Vec<(&str, u64, u64, bool, u64, u64, bool)> = rows
        .iter()
        .enumerate()
        .map(|(i, row)| (row.0, i as u64 + 1, u64::from(i == 7), false, 0, 0, true))
        .collect();
    assert_eq!(
        rows, expected,
        "each refusal counts one, acks nothing, applies nothing"
    );
    // The control: the same transfer with good records then applies.
    let t = T0 + 10;
    let pose = StampedPose::at_rest(config().frame, at, UniverseTick(t - 1));
    let sent = tick_at(
        &mut d,
        t,
        vec![crossing_msg_with(
            TransferId(7),
            Fence(2),
            pose,
            good.blob(SUBJECT),
        )],
    );
    let arrived = walker_on(&d).walker();
    assert_eq!(
        (
            acked(&sent, TransferId(7)),
            d.world.resource::<StubStats>().crossings_applied,
            records_of(&arrived)
        ),
        (true, 1, good),
        "the control: good records apply"
    );
    // The control: an unknown optional tag under the cap is read and skipped.
    let mut other = home_rig(planet_kind());
    let _ = tick_at(&mut other, T0, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = tick_at(&mut other, T0 + 1, vec![adopted_head(Fence(2))]);
    let pose = StampedPose::at_rest(config().frame, at, UniverseTick(T0 + 1));
    let sent = tick_at(
        &mut other,
        T0 + 2,
        vec![crossing_msg_with(
            TransferId(7),
            Fence(2),
            pose,
            filled(cap),
        )],
    );
    assert_eq!(
        (
            filled(cap).len(),
            acked(&sent, TransferId(7)),
            records_of(&walker_on(&other).walker())
        ),
        (cap, true, good),
        "the control: an unknown optional tag under the cap is skipped"
    );
}

/// A target's walker of `entity`: a re-home's fresh walker sits under the entity's own session key.
fn walker_of(rig: &Rig, entity: EntityId) -> Dot {
    *rig.world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == entity)
        .expect("the walker")
}

/// One re-home against one crossing (PH33's rows f and g): the re-homed walker, the crossed walker, the walker that never
/// crossed, and each target's gap counters (`arrival_gap_ticks_max`, `arrival_gap_refused`), the re-home's target first.
struct ReHomed {
    re_homed: Dot,
    crossed: Dot,
    never: Dot,
    counters: [(u64, u64); 2],
}

/// ★ A RE-HOME AGAINST A CROSSING (PH33's rows f and g; the step 1 plan's §3.34). Walker A walks on by `stick` with no
/// crossing. Walker B is the same walker on a source rig: it ships its record and its bytes at N (the real flush). Target
/// R takes the re-home with them at `at`. Target C takes the input slot at N − 2, the head at N − 1, the crossing at
/// N + 1 and the promote at `at` (no stick). Every rig is a shard of `kind` on the home planet. ★ CORRECTED by slice 2's
/// part 2d (the step 1 plan's §3.65 item 7): the re-home brings the head that its commit sends.
fn re_home_against_crossing(kind: NodeKind, start: DVec3, stick: [f32; 3], at: u64) -> ReHomed {
    let (mut a, mut b) = (home_rig(kind), home_rig(kind));
    let (mut r, mut c) = (home_rig(kind), home_rig(kind));
    log_in(&mut a, start);
    log_in(&mut b, start);
    let mut shipped: Option<(StampedPose, Vec<u8>)> = None;
    for t in T0..=at {
        let _ = tick_at(&mut a, t, vec![stick_at(t, stick)]);
        if t < N {
            let _ = tick_at(&mut b, t, vec![stick_at(t, stick)]);
        } else if t == N {
            let entity = walker_on(&b).entity;
            super::super::crossing::plant_crossing_in_flight(&mut b, entity);
            let sent = tick_at(&mut b, t, vec![stick_at(t, stick), flush_msg(entity)]);
            let source = walker_on(&b);
            let bytes = records_of(&source.walker()).blob(entity);
            assert!(
                to_orch(&sent).contains(&InterShardFlow::TransferAck(TransferAck::SourceFlushed {
                    transfer_id: TransferId(7),
                    step_id: FLUSH_SOURCE_STEP,
                    pose: source.pose,
                    drained_seq: N - T0 + 1,
                    state: bytes.clone(),
                })),
                "the source ships its record and its bytes at N"
            );
            shipped = Some((source.pose, bytes));
        }
        let shipment = || shipped.clone().expect("shipped at N");
        let crossing = if t == N - 2 {
            vec![open_input_slot(SESSION, GATEWAY, 5)]
        } else if t == N - 1 {
            vec![adopted_head(Fence(2))]
        } else if t == N + 1 {
            let (pose, bytes) = shipment();
            vec![crossing_msg_with(TransferId(7), Fence(2), pose, bytes)]
        } else if t == at {
            vec![promote_msg(Fence(2), NodeId(99))]
        } else {
            vec![]
        };
        let _ = tick_at(&mut c, t, crossing);
        let re_home = if t == at {
            let (pose, state) = shipment();
            vec![
                wire_msg(
                    ORCH,
                    MsgClass::Saga,
                    &InterShardFlow::ReHome(ReHomeCmd {
                        transfer: TransferId(7),
                        universe_epoch: vd_core::EpochId(1),
                        subject: DirectoryKey::Entity(SUBJECT),
                        new_fence: Fence(2),
                        step_id: RE_HOME_STEP,
                        state: ReHomeState::PoseAndState { pose, state },
                        source: NodeId(99),
                    }),
                ),
                head(DirectoryKey::Entity(SUBJECT), SHARD, Fence(2)),
            ]
        } else {
            vec![]
        };
        let _ = tick_at(&mut r, t, re_home);
    }
    let counters = [&r, &c].map(|rig| {
        let stats = rig.world.resource::<StubStats>();
        (stats.arrival_gap_ticks_max, stats.arrival_gap_refused)
    });
    ReHomed {
        re_homed: walker_of(&r, SUBJECT),
        crossed: walker_on(&c),
        never: walker_on(&a),
        counters,
    }
}

/// ★ G-REHOME-RESTORE f and g (PH33; the step 1 plan's §3.34, the rows added after the first run, their tolerances written
/// before their run). For G-SEAM's three cases, a re-home to a fresh target with the shipped pose and bytes lands the
/// walker as a crossing and its promote do, bit for bit. (f) Within the ledger's window (k = 3 and 9) both step the gap
/// in the same tick. (g) Past the window (w + 3) both take one window of steps (★ CORRECTED by F8-16a, §3.124 item 4: both
/// refused the gap and took one step from now). Each tolerance is exact.
/// ★ On a star system's shard and on a planet's shard (HR4; added after the second review, its tolerance written before
/// its run): the two kinds' re-homed walkers are equal bit for bit (G-IDENTICAL).
/// The reading (not a gate): the re-homed walker against the walker that never crossed.
#[test]
fn g_rehome_restore_f_g_a_re_home_lands_and_steps_its_gap_as_a_crossing_does() {
    let window_of = |kind: NodeKind| {
        u64::from(crate::stub::placement_window_ticks(
            home_rig(kind).world.resource::<StubConfig>(),
        ))
    };
    for (name, start, stick, _) in seam_cases() {
        for row in 0..3 {
            let kinds = [
                (system_kind(), "a star system's shard"),
                (planet_kind(), "a planet's shard"),
            ];
            let runs = kinds.map(|(kind, shard)| {
                let window = window_of(kind);
                let k = [3, 9, window + 3][row];
                let at = N + k;
                let run = re_home_against_crossing(kind, start, stick, at);
                let label = format!("{name}, k {k}, {shard}");
                same_walker(&run.re_homed, &run.crossed, &label);
                assert_eq!(
                    (
                        run.re_homed.walker(),
                        [run.re_homed.yaw.to_bits(), run.re_homed.pitch.to_bits()],
                        run.re_homed.pose.universe_tick,
                        run.crossed.pose.universe_tick,
                        run.counters,
                        run.re_homed.walker().takes_up,
                    ),
                    (
                        run.crossed.walker(),
                        [run.crossed.yaw.to_bits(), run.crossed.pitch.to_bits()],
                        UniverseTick(at),
                        UniverseTick(at),
                        [(k.min(window), 0); 2],
                        false,
                    ),
                    "{label}: the re-home lands as the crossing does"
                );
                let (speed, place) = step_between(&run.re_homed, &run.never);
                eprintln!(
                    "G-REHOME-RESTORE {}: {label}: against the walker that never crossed {speed:.3e} m/s, {place:.3e} m",
                    ["f", "f", "g"][row]
                );
                (window, run)
            });
            // ★ G-IDENTICAL (HR4): the same row on two shard kinds gives the same walker, bit for bit.
            let [(window_s, system), (window_p, planet)] = &runs;
            let label =
                format!("{name}, row {row}: a star system's shard against a planet's shard");
            same_walker(&system.re_homed, &planet.re_homed, &label);
            assert_eq!(
                (
                    window_s,
                    system.re_homed.walker(),
                    [
                        system.re_homed.yaw.to_bits(),
                        system.re_homed.pitch.to_bits()
                    ],
                    system.re_homed.pose.universe_tick,
                    system.counters,
                ),
                (
                    window_p,
                    planet.re_homed.walker(),
                    [
                        planet.re_homed.yaw.to_bits(),
                        planet.re_homed.pitch.to_bits()
                    ],
                    planet.re_homed.pose.universe_tick,
                    planet.counters,
                ),
                "{label}: G-IDENTICAL"
            );
        }
    }
}
