//! ★ F8-8's GATES: THE COPY OF A THING THAT STANDS FAR PAST ITS LINE GOES AT ITS FIRST WATCH (N4, D-PHYS-1 (aaaaaa);
//! ruling PH78; the step 1 plan's §3.108 item 4, each prediction written before its run). ★ RESTATED by F8-16a: the place
//! of the first watch counts, and not the landing's (G-LATE-FLIGHT), so the registration keeps the seam and no number.
//!
//! The rig is the shard's own schedule at the rig's tick (0.05 s, no field, no ground), with one of the rig's forests:
//! the DOCK forest (System 7, a 100 km shell ⊃ Planet 42, a 1 000 m shell at System 7's origin), the BOX forest (the
//! same with Planet 42 a box of half 200 m), and the ESCAPE forest (System 77 ⊃ System 7, a 1 000 m shell). The bands
//! are 50 m in and 100 m out. A walker crosses in through the real messages (the input slot, the directory's head, the
//! crossing and the promote from `FIRST` at fence 2) and then holds still: an arrival holds until its first stick, and
//! the rig's walker states a reach of 8.906 m at its first step. ★ CORRECTED BY THE FIRST RUN (§3.108 item 9): the
//! rig's universe clock stands at tick 100, the crossing's stamp, so the arrival's gap at its promote is zero steps,
//! and its first step (its first stated reach, its copy's first watch) comes in the tick after its promote.

use super::*;
use crate::stub::walker::Walker;

/// The first crossing's source: the node that keeps the copy.
const FIRST: NodeId = DEST_OWNER;
/// The ticks after the promote that a gate watches.
const STILL: u64 = 100;
/// The crossing's stamp: the rig's clock at its first ticks.
const STAMP: UniverseTick = UniverseTick(100);
/// The tolerance of a measure: one millimetre.
const MM: f64 = 1.0e-3;

/// The forest that a gate plants before its first tick.
#[derive(Clone, Copy, Debug)]
enum Forest {
    /// No forest: the default rig.
    Bare,
    /// System 7 ⊃ Planet 42, a 1 000 m shell at System 7's origin.
    Dock,
    /// System 7 ⊃ Planet 42, a box of half 200 m at System 7's origin.
    Box,
    /// System 77 ⊃ System 7, a 1 000 m shell.
    Escape,
    /// The dock forest, with Planet 42's region under the frame of another planet.
    Mislabelled,
}

/// A rig of `kind` with the rig's config, its realm granted and `forest` planted.
fn rig_in(kind: NodeKind, forest: Forest) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let child = match forest {
        Forest::Bare => return rig,
        Forest::Escape => {
            plant_escape_regions(&mut rig);
            return rig;
        }
        Forest::Dock => child_region(),
        Forest::Box => child_region_aabb(),
        Forest::Mislabelled => RealmRegion {
            frame: FrameRef::PlanetCentered { planet_seed: 43 },
            ..child_region()
        },
    };
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region(), child]);
    rig
}

/// A still pose at `at` metres in `frame`, stamped at the rig's clock.
fn pose_in(frame: FrameRef, at: DVec3) -> StampedPose {
    StampedPose::at_rest(frame, at, STAMP)
}

/// A place on the x axis, `m` metres from a realm's centre.
fn on_x(m: f64) -> DVec3 {
    DVec3::new(m, 0.0, 0.0)
}

/// Planet 42's own frame: the frame that a pose from the planet arrives in (upward).
fn planet() -> FrameRef {
    frame_of(OTHER_REALM)
}

/// System 7's own frame: the frame that a pose from System 77 arrives in (downward).
fn system() -> FrameRef {
    frame_of(OWN_REALM)
}

/// Each measure as its bits, so that two shard kinds compare bit for bit.
fn bits_of(measures: &[Option<f64>]) -> Vec<Option<u64>> {
    measures.iter().map(|m| m.map(f64::to_bits)).collect()
}

/// Whether each measure is within `MM` of its wanted value, and `None` where `None` is wanted.
fn near_each(got: &[Option<f64>], want: &[Option<f64>]) -> Vec<bool> {
    got.iter()
        .zip(want)
        .map(|(g, w)| match (g, w) {
            (Some(g), Some(w)) => (g - w).abs() <= MM,
            (g, w) => g.is_none() & w.is_none(),
        })
        .collect()
}

// ── 1. G-LATE-LINE: the measure ─────────────────────────────────────────────────────────────────────────────────────

/// ★ ONE RUN OF G-LATE-LINE (§3.108 gate 1) on `kind`: the measure of each case, in the order (i) to (vii).
fn line_run(kind: NodeKind) -> Vec<Option<f64>> {
    let cases = [
        // (i) upward, out of Planet 42: 130 m past its shell, 30 m past the line; then 0.5 m past the line.
        (Forest::Dock, OWN_REALM, pose_in(planet(), on_x(1_130.0))),
        (Forest::Dock, OWN_REALM, pose_in(planet(), on_x(1_100.5))),
        // (ii) downward, into System 7: 80 m inside its shell, 30 m past the line; then 0.5 m past the line.
        (Forest::Escape, OWN_REALM, pose_in(system(), on_x(920.0))),
        (Forest::Escape, OWN_REALM, pose_in(system(), on_x(949.5))),
        // (iii) downward, 30 m outside System 7's shell: a landing before the line.
        (Forest::Escape, OWN_REALM, pose_in(system(), on_x(1_030.0))),
        // (iv) no forest.
        (Forest::Bare, OWN_REALM, pose_in(system(), on_x(920.0))),
        // (v) upward, out of a box at its corner, 0.5 m past the line on each axis.
        (
            Forest::Box,
            OWN_REALM,
            pose_in(planet(), DVec3::splat(300.5)),
        ),
        // (vi) the roster holds Planet 42 under another frame.
        (
            Forest::Mislabelled,
            OWN_REALM,
            pose_in(planet(), on_x(1_130.0)),
        ),
        // (vii) a crossing addressed to a realm that this shard does not hold.
        (
            Forest::Bare,
            RealmId::Planet(99),
            pose_in(system(), on_x(920.0)),
        ),
    ];
    cases
        .into_iter()
        .map(|(forest, to_realm, pose)| {
            let rig = rig_in(kind, forest);
            crate::stub::past_the_line_m(
                &pose,
                to_realm,
                &config(),
                rig.world.resource::<RealmRegions>(),
            )
        })
        .collect()
}

/// ★ G-LATE-LINE (§3.108 gate 1; its red run first): how far past its crossing line a pose stands. Up
/// out of a child, the band's distance from the child's bound less the band's outset; down into the realm, its distance
/// inside its own bound less the band's inset; at a box's corner, the band's own distance (the largest excess on one
/// axis); no region of the seam's frame, or no frame to place it in: `None`. The same bits on a star system's shard and
/// a planet's shard (HR4).
///
/// **Example.** A player's hand-over out of Planet 42 waits while System 7's shard is cut off, and the player walks on.
/// The crossing lands 1 130 m from the planet's centre, where the band's line stands 1 100 m out: 30 m past the line.
#[test]
fn g_late_line_a_pose_says_how_far_past_its_line_it_stands() {
    let run = line_run(system_kind());
    eprintln!("G-LATE-LINE READING: {run:?}");
    let want = [
        Some(30.0),
        Some(0.5),
        Some(30.0),
        Some(0.5),
        Some(-80.0),
        None,
        Some(0.5),
        None,
        None,
    ];
    assert_eq!(
        near_each(&run, &want),
        vec![true; want.len()],
        "each case within 1 mm of its line: {run:?} against {want:?}"
    );
    assert_eq!(
        bits_of(&line_run(planet_kind())),
        bits_of(&run),
        "a planet's shard measures the same bits (HR4)"
    );
}

// ── 2. and 3. G-LATE-UP and G-LATE-DOWN: a crossing's copy ─────────────────────────────────────────────────────────

/// What one landing run read.
#[derive(Debug, PartialEq)]
struct LandingRun {
    /// Each copy flow to `FIRST` and its tick (0 is the promote's tick).
    flows: Vec<(u64, InterShardFlow)>,
    /// The registration after the run: its seam, and its edge as bits.
    kept: Option<(Option<FrameRef>, Option<u64>)>,
    /// The reach that the walker states at the run's end, as bits.
    reach: Option<u64>,
    /// The counts: copies gone late, copies gone past their edge, watches of a copy whose dot stated no reach.
    counts: (u64, u64, u64),
}

/// Each copy flow (`InterShardFlow::Ghost`) of `sent` to `FIRST`, with the tick `n`.
fn copy_flows(sent: &[(NodeId, MsgClass, Vec<u8>)], n: u64) -> Vec<(u64, InterShardFlow)> {
    flows_to(sent, FIRST)
        .into_iter()
        .filter(|flow| matches!(flow, InterShardFlow::Ghost(_)))
        .map(|flow| (n, flow))
        .collect()
}

/// The proof that the registrar took the copy's thing over: the promote's take-over flow at fence 2.
fn take_over() -> InterShardFlow {
    InterShardFlow::Ghost(GhostFlow::SpawnV2 {
        entity: SUBJECT,
        source_fence: Fence(2),
    })
}

/// The delete of the copy at fence 2.
fn delete_at_2() -> InterShardFlow {
    InterShardFlow::Ghost(GhostFlow::Despawn {
        entity: SUBJECT,
        source_fence: Fence(2),
    })
}

/// What the rig reads after a run: the registration (its seam, and its edge as bits), the reach (as bits) and the counts
/// (copies gone late, copies gone past their edge, watches with no reach stated).
type AfterRun = (
    Option<(Option<FrameRef>, Option<u64>)>,
    Option<u64>,
    (u64, u64, u64),
);

/// What the rig reads after a run: the registration, the reach, the counts.
fn read_after(rig: &Rig) -> AfterRun {
    let kept = rig
        .world
        .resource::<GhostColliderRegistration>()
        .get(SUBJECT, FIRST)
        .map(|n| (n.seam, n.edge_m.map(f64::to_bits)));
    let reach = rig.world.resource::<Dots>().0[&SESSION]
        .walker()
        .window_travel_m
        .map(f64::to_bits);
    let stats = rig.world.resource::<StubStats>();
    (
        kept,
        reach,
        (
            stats.ghost_band_late,
            stats.ghost_band_exits,
            stats.ghost_band_unstated,
        ),
    )
}

/// ★ ONE LANDING on `kind` in `forest` at `place` (the crossing's pose, as its source ships it): the input slot, the
/// directory's head, the crossing and the promote from `FIRST` at fence 2; then `STILL` ticks with no stick.
fn landing_run(kind: NodeKind, forest: Forest, place: StampedPose) -> LandingRun {
    let mut rig = rig_in(kind, forest);
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), place)]);
    let sent = rig.tick(vec![promote_msg(Fence(2), FIRST)]);
    let mut flows = copy_flows(&sent, 0);
    for n in 1..=STILL {
        flows.extend(copy_flows(&rig.tick(vec![]), n));
    }
    let (kept, reach, counts) = read_after(&rig);
    LandingRun {
        flows,
        kept,
        reach,
        counts,
    }
}

/// The checks of a LATE landing (30 m past the line): the take-over proof goes to `FIRST` in the promote's tick, where the
/// dot states no reach yet (one watch counted unstated: a zero gap); at the first watch, in the next tick, one delete at
/// fence 2 goes to `FIRST`; then nothing; the registration ends; one copy gone late, none past its edge.
fn assert_late(run: &LandingRun, label: &str) {
    assert_eq!(
        run.flows,
        vec![(0, take_over()), (1, delete_at_2())],
        "{label}: one delete at the first watch, in the tick after the promote, and nothing after it"
    );
    assert_eq!(
        (run.kept, run.counts),
        (None, (1, 0, 1)),
        "{label}: the registration ends, counted as late, after one watch with no reach stated"
    );
}

/// The checks of an ON-TIME landing (0.5 m past the line) over the `seam`: only the take-over proof goes to `FIRST` in
/// `STILL` ticks; the registration keeps the seam, and its edge is the still walker's reach (a still walker stands at its
/// anchor); one watch counted unstated (the promote's tick), nothing else.
fn assert_on_time(run: &LandingRun, seam: FrameRef, label: &str) {
    assert_eq!(
        run.flows,
        vec![(0, take_over())],
        "{label}: no delete in {STILL} ticks of a still walker"
    );
    let edge = run.kept.and_then(|(_, edge)| edge).map(f64::from_bits);
    assert_eq!(
        (
            run.kept.and_then(|(seam, _)| seam),
            near_each(&[edge], &[run.reach.map(f64::from_bits)]),
            run.counts
        ),
        (Some(seam), vec![true], (0, 0, 1)),
        "{label}: the registration keeps the seam, and its edge is the still walker's reach: {run:?}"
    );
}

/// ★ G-LATE-UP (§3.108 gates 2 (a), (b) and (c); the red run first): a crossing up out of Planet 42 into System 7.
/// LATE, 30 m past the line: the copy goes at the first watch. ON TIME, 0.5 m past the line, at a shell and at a box's
/// corner: the copy stays by today's band. The same bits on a star system's shard and a planet's shard (HR4).
///
/// **Example.** A player's hand-over out of the planet waits while System 7's shard is cut off, and the player walks
/// on. The crossing lands 30 m past the line, farther than the player can go in the window (8.906 m), so System 7
/// deletes the planet's copy of the player at once: no player on the planet sees a frozen copy 30 m past the seam.
#[test]
fn g_late_up_a_copy_that_landed_far_past_its_line_goes_at_its_first_watch() {
    let up = |kind| {
        [
            landing_run(kind, Forest::Dock, pose_in(planet(), on_x(1_130.0))),
            landing_run(kind, Forest::Dock, pose_in(planet(), on_x(1_100.5))),
            landing_run(kind, Forest::Box, pose_in(planet(), DVec3::splat(300.5))),
        ]
    };
    let runs = up(system_kind());
    eprintln!(
        "G-LATE-UP READING: late {:?}; on time {:?}; at the corner {:?}",
        runs[0], runs[1], runs[2]
    );
    assert_late(&runs[0], "(a) late");
    assert_on_time(&runs[1], planet(), "(b) on time");
    assert_eq!(
        (runs[2].flows.clone(), runs[2].counts),
        (vec![(0, take_over())], (0, 0, 1)),
        "(c) on time at a box's corner: no delete in {STILL} ticks: {:?}",
        runs[2]
    );
    assert_eq!(
        up(planet_kind()),
        runs,
        "a planet's shard gives the same bits (HR4)"
    );
}

/// ★ G-LATE-DOWN (§3.108 gate 3; the red run first): a crossing down into System 7 from System 77. LATE, 30 m past the
/// line inside: the copy goes at the first watch. ON TIME, 0.5 m past the line: the copy stays. The same bits on two
/// shard kinds (HR4).
///
/// **Example.** A player's hand-over from the galaxy into a star system waits while the star system's shard is cut off,
/// and the player flies on by the galaxy's law. The crossing lands 30 m inside the line, so the star system deletes the
/// galaxy's copy of the player at once.
#[test]
fn g_late_down_a_copy_that_landed_far_inside_its_line_goes_at_its_first_watch() {
    let down = |kind| {
        [
            landing_run(kind, Forest::Escape, pose_in(system(), on_x(920.0))),
            landing_run(kind, Forest::Escape, pose_in(system(), on_x(949.5))),
        ]
    };
    let runs = down(system_kind());
    eprintln!(
        "G-LATE-DOWN READING: late {:?}; on time {:?}",
        runs[0], runs[1]
    );
    assert_late(&runs[0], "(a) late");
    assert_on_time(&runs[1], system(), "(b) on time");
    assert_eq!(
        down(planet_kind()),
        runs,
        "a planet's shard gives the same bits (HR4)"
    );
}

// ── 4. G-LATE-FLIGHT: a promote that waited, and the thing flew on ─────────────────────────────────────────────────

/// What a run of G-LATE-FLIGHT reads: each copy flow to `FIRST` with its tick (0 is the promote's tick), and the counts
/// (copies gone late, copies gone past their edge).
type Flight = (Vec<(u64, InterShardFlow)>, (u64, u64));

/// ★ ONE LANDING WHOSE PROMOTE WAITED 30 ticks behind its record (at `place` with its velocity), on `kind` in `forest`, read
/// after `STILL` ticks more. The universe goes on by one tick in each step. Where `leaves`, the realm at the seam leaves
/// this realm while the promote waits.
fn waits_run(kind: NodeKind, forest: Forest, place: StampedPose, leaves: bool) -> Flight {
    let waits = 30;
    let mut rig = rig_in(kind, forest);
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), place)]);
    let mut flows = Vec::new();
    let left = RealmRegions::new(vec![root_region(), own_region()]);
    let mut left = leaves.then_some(left);
    for n in 1..=waits + STILL {
        rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(STAMP.0 + n);
        if let Some(regions) = left.take() {
            *rig.world.resource_mut::<RealmRegions>() = regions;
        }
        let promote = (n == waits).then(|| promote_msg(Fence(2), FIRST));
        let sent = rig.tick(promote.into_iter().collect());
        flows.extend(copy_flows(&sent, n.saturating_sub(waits)));
    }
    let (_, _, (late, past_its_edge, _)) = read_after(&rig);
    (flows, (late, past_its_edge))
}

/// ★ G-LATE-FLIGHT (F8-16a; the step 1 plan's §3.124; N4 again, FOUND by the sweep of random faults: planet seeds 0x4eed00062
/// and 0x4eed00091): while the promote waits, the thing flies on for one window at most, at both computers. So its copy is
/// judged by where the thing STANDS at the first watch, and not by where its record stood. Up out of a planet and down into
/// a star system: a record 7.5 m past the line, inside the player's reach of 8.906 m, and a promote that comes 30 ticks
/// later: the player stands 9.7 m past the line, so the copy goes at the first watch. A record 2 m past the line and the
/// same wait: 4.2 m, and the copy stays. Where the planet left the star system meanwhile, nobody knows the line, and the copy
/// stays. The same bits on two shard kinds (HR4).
///
/// **Example.** The planet's computer dies while a player floats down into the planet, and the new one is cut off for six
/// seconds. The player flew on for 57 ticks and stands 11 m inside the seam. Before, the star system kept a copy of the player
/// there for as long as the player stayed near that place.
#[test]
fn g_late_flight_a_copy_whose_thing_flew_on_past_its_reach_goes_at_its_first_watch() {
    let flies = |frame: FrameRef, at: f64, by_mps: f64| StampedPose {
        vel: on_x(by_mps),
        ..pose_in(frame, on_x(at))
    };
    let runs = |kind| {
        [
            waits_run(kind, Forest::Dock, flies(planet(), 1_107.5, 2.0), false),
            waits_run(kind, Forest::Dock, flies(planet(), 1_102.0, 2.0), false),
            waits_run(kind, Forest::Escape, flies(system(), 942.5, -2.0), false),
            waits_run(kind, Forest::Escape, flies(system(), 948.0, -2.0), false),
            waits_run(kind, Forest::Dock, flies(planet(), 1_107.5, 2.0), true),
        ]
    };
    let here = runs(system_kind());
    eprintln!("G-LATE-FLIGHT READING: {here:?}");
    let goes = (vec![(0, take_over()), (0, delete_at_2())], (1, 0));
    let stays = (vec![(0, take_over())], (0, 0));
    assert_eq!(
        here,
        [goes.clone(), stays.clone(), goes, stays.clone(), stays]
    );
    assert_eq!(
        runs(planet_kind()),
        here,
        "a planet's shard gives the same bits (HR4)"
    );
}

/// ★ G-LATE-FLIGHT AT A PLANET THAT FLIES (F8-16a), on two shard kinds: the seam is read where it is at the first watch. The
/// planet of [`super::long_gap`] flies at 30 km/s and turns, and the promote comes 100 ticks behind the record: the planet
/// is 150 km farther. Required: at the promote and 10 ticks behind it, the player stands as far past the planet's line as
/// the planet's own frame says (within 1 mm), 9.7 m at the promote. The copy is not late: the player's reach there is
/// 30 km, because the player flies with the planet. It goes at its edge, within two seconds.
///
/// **Example.** A player floats out of the third planet, and the cable to the star system's computer is cut for five
/// seconds. Then the player stands 9.7 m past the planet's line, and not 150 km past it.
#[test]
fn g_late_flight_the_seam_is_read_where_it_is_now() {
    use super::long_gap::{
        F, PLANET_FRAME, PLANET_R_M, Thing, record_of, seen_from_the_planet, system_rig_with,
        tick_to,
    };
    let line_m = PLANET_R_M + band().outset();
    for kind in [system_kind(), planet_kind()] {
        let mut rig = system_rig_with(kind, config());
        let mut record = StampedPose::at_rest(PLANET_FRAME, on_x(line_m + 7.5), UniverseTick(F));
        record.vel = on_x(2.0);
        let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
        let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
        let _ = tick_to(
            &mut rig,
            F,
            vec![record_of(Thing::Player, OWN_REALM, record)],
        );
        let (mut flows, mut read) = (Vec::new(), Vec::new());
        for t in F + 1..=F + 140 {
            let promote = (t == F + 100).then(|| promote_msg(Fence(2), FIRST));
            let sent = tick_to(&mut rig, t, promote.into_iter().collect());
            flows.extend(copy_flows(&sent, t.saturating_sub(F + 100)));
            if (t == F + 100) | (t == F + 110) {
                let world = &rig.world;
                let pose = world.resource::<Dots>().0[&SESSION].pose;
                let stands = crate::stub::stands_past_its_line_m(
                    &pose,
                    PLANET_FRAME,
                    world.resource::<StubConfig>(),
                    world.resource::<RealmRegions>(),
                    &world.resource::<Placements>().0,
                );
                let truth = seen_from_the_planet(&pose, t).length() - line_m;
                read.push((stands.expect("the planet is here"), truth));
            }
        }
        eprintln!("G-LATE-FLIGHT, A PLANET THAT FLIES: {read:?}");
        let off = |(stands, truth): &(f64, f64)| (stands - truth).abs();
        assert!(read.iter().all(|read| off(read) < MM), "{kind:?}: {read:?}");
        assert!((read[0].0 - 9.7).abs() < 0.1, "{kind:?}: {read:?}");
        let (gone, counts) = (flows.last().cloned(), read_after(&rig).2);
        assert_eq!(
            (flows.len(), counts.0, counts.1),
            (2, 0, 1),
            "{kind:?}: {flows:?}"
        );
        assert_eq!(gone.map(|(_, flow)| flow), Some(delete_at_2()), "{kind:?}");
    }
}

// ── 5. G-LATE-REHOME: a re-home's copy ─────────────────────────────────────────────────────────────────────────────

/// A re-home of `SUBJECT` from `FIRST` at fence 2 to `place`, as the orchestrator sends it at its commit: the command
/// with the thing's bytes, then the directory's head, which names this shard.
fn re_home_to(place: StampedPose) -> Vec<Inbound> {
    let key = DirectoryKey::Entity(SUBJECT);
    let re_home = InterShardFlow::ReHome(ReHomeCmd {
        transfer: TransferId(7),
        universe_epoch: vd_core::EpochId(1),
        subject: key,
        new_fence: Fence(2),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseAndState {
            pose: place,
            state: Walker::login(&config()).records().blob(SUBJECT),
        },
        source: FIRST,
    });
    vec![
        wire_msg(ORCH, MsgClass::Saga, &re_home),
        head(key, SHARD, Fence(2)),
    ]
}

/// What one re-home run read: each copy flow to `FIRST` and its tick (0 is the re-home's tick), and the counts.
#[derive(Debug, PartialEq)]
struct ReHomeRun {
    flows: Vec<(u64, InterShardFlow)>,
    counts: (u64, u64),
}

/// ★ ONE RE-HOME on `kind` in the dock forest, 30 m past Planet 42's line; then the input slot joins the body, and
/// `STILL` ticks with no stick.
fn re_home_run(kind: NodeKind) -> ReHomeRun {
    let mut rig = rig_in(kind, Forest::Dock);
    let mut flows = copy_flows(&rig.tick(re_home_to(pose_in(planet(), on_x(1_130.0)))), 0);
    flows.extend(copy_flows(
        &rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]),
        1,
    ));
    for n in 2..=STILL {
        flows.extend(copy_flows(&rig.tick(vec![]), n));
    }
    let stats = rig.world.resource::<StubStats>();
    ReHomeRun {
        flows,
        counts: (stats.ghost_band_late, stats.ghost_band_exits),
    }
}

/// ★ G-LATE-REHOME (§3.108 gate 4; the red run first): a re-home measures its own pose, so a re-home that lands its
/// thing 30 m past the line deletes the source's copy at its first watch, once. The same bits on two shard kinds (HR4).
///
/// **Example.** System 7's shard dies while a player's hand-over out of the planet waits, and the orchestrator re-homes
/// the player to System 7's new shard at the player's flushed place, 30 m past the line. The new shard deletes the
/// planet's copy of the player at once.
#[test]
fn g_late_rehome_a_re_home_measures_its_own_pose() {
    let run = re_home_run(system_kind());
    eprintln!("G-LATE-REHOME READING: {run:?}");
    let deletes: Vec<u64> = run
        .flows
        .iter()
        .filter(|(_, flow)| *flow == delete_at_2())
        .map(|(n, _)| *n)
        .collect();
    assert_eq!(
        (deletes.len(), run.counts),
        (1, (1, 0)),
        "one delete at the first watch, counted as late: {run:?}"
    );
    assert_eq!(
        re_home_run(planet_kind()),
        run,
        "a planet's shard gives the same bits (HR4)"
    );
}
