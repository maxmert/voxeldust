//! ★ F8-16a's GATES: WHAT ENDS A HAND-OVER, AND WHAT THE THING TAKES UP AGAIN (rulings PH42, PH55 and PH83; the step 1
//! plan's §3.124 part A, every gate and every tolerance written before its run). The world is the one of
//! [`long_gap`](super::long_gap): System 7, and in it a planet that flies at 30 km/s and turns.
//!
//! Example: a pilot floats out of the planet's realm, and the hand-over to System 7 takes five seconds, or ends in an
//! abort, or comes back to the planet's shard because System 7's computer died. In each case the pilot is seen beside the
//! planet at each tick, with no jump.

use super::long_gap::{
    F, PLANET, PLANET_FRAME, PLANET_R_M, Thing, Words, flush_toward, holds_the_crate, in_system_7,
    in_the_planets_frame, leaves_at, moves_from, planet_at, planet_rig_with, record_of, secs,
    system_rig_with, the_crate, the_record_in, the_record_leaves, tick_to, window_of, words,
};
use super::*;

/// The two ways over the planet's edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// Out of the planet, into System 7.
    Up,
    /// From System 7 down into the planet.
    Down,
}

const WAYS: [Way; 2] = [Way::Up, Way::Down];

impl Way {
    /// The shard that the thing leaves, with the timers of `cfg`, and the realm that the thing goes to.
    fn source(self, kind: NodeKind, cfg: StubConfig) -> (Rig, RealmId) {
        match self {
            Way::Up => (planet_rig_with(kind, cfg), config().realm),
            Way::Down => (system_rig_with(kind, cfg), PLANET),
        }
    }

    /// The shard that the thing enters, and its realm.
    fn destination(self, kind: NodeKind) -> (Rig, RealmId) {
        match self {
            Way::Up => (system_rig_with(kind, config()), config().realm),
            Way::Down => (planet_rig_with(kind, config()), PLANET),
        }
    }

    /// The thing's place and motion at the tick F in the planet's own frame, past the line that it crosses (100 m out, 50 m
    /// in), so its flush finds the crossing true.
    fn at_f(self) -> StampedPose {
        match self {
            Way::Up => in_the_planets_frame(PLANET_R_M + 120.0, 6.0),
            Way::Down => in_the_planets_frame(PLANET_R_M - 70.0, -6.0),
        }
    }

    /// [`Way::at_f`] in the frame of the shard that the thing leaves.
    fn at_its_source(self) -> StampedPose {
        match self {
            Way::Up => self.at_f(),
            Way::Down => in_system_7(&self.at_f()),
        }
    }

    /// Where a thing is, and how it moves, seen from the planet, after `steps` ticks of flight at its source that began at
    /// the tick `from` with `record` (in the planet's frame). The planet's shard is told no turn, so the thing flies
    /// straight in the planet's frame there; System 7 flies it straight in its own frame.
    fn flies(self, record: &StampedPose, from: u64, steps: u64) -> (DVec3, DVec3) {
        let at = record.pos.delta_m(LatticePos::ORIGIN, record.frame.tier());
        match self {
            Way::Up => (
                at + record.vel * (steps as f64 * config().tick_dt_s),
                record.vel,
            ),
            Way::Down => moves_from(record, from, steps),
        }
    }

    /// The `pose` that the thing's source holds at the tick `t`, seen from the planet: its place and its velocity.
    fn seen(self, pose: &StampedPose, t: u64) -> (DVec3, DVec3) {
        if self == Way::Up {
            let at = pose.pos.delta_m(LatticePos::ORIGIN, PLANET_FRAME.tier());
            return (at, pose.vel);
        }
        let planet = planet_at(secs(t));
        let centre = LatticePos::at(planet.origin_cell, planet.origin);
        let arm = pose.pos.delta_m(centre, pose.frame.tier());
        let into = planet.orientation.inverse();
        let turns = planet.angular_velocity.cross(arm);
        (into * arm, into * (pose.vel - planet.velocity - turns))
    }
}

/// The two poses that G-GAP-ABORT gives its twin.
impl Way {
    /// Where the thing of [`Way::at_f`] stands at the tick `t`, past its window of `w` ticks, in its source's own frame, with
    /// the speed that it had when its window ended: the law's numbers, not the shard's.
    fn stands_with_its_own_speed(self, t: u64, w: u64) -> StampedPose {
        let (place, vel) = self.flies(&self.at_f(), F, w);
        let mut own = StampedPose::at_rest(PLANET_FRAME, place, UniverseTick(t));
        own.vel = vel;
        match self {
            Way::Up => own,
            Way::Down => in_system_7(&own),
        }
    }

    /// The thing's source, of `kind`, with a player that hands nothing over, at the tick of `pose` with that motion.
    fn a_player_at(self, kind: NodeKind, pose: StampedPose) -> Rig {
        let (mut rig, _) = self.source(kind, config());
        let _ = tick_to(&mut rig, pose.universe_tick.0, vec![]);
        let _ = rig.attach_request_with(SESSION, GATEWAY, Some(pose));
        let _ = rig.confirm_entity_grant(SESSION);
        let mut dots = rig.world.resource_mut::<Dots>();
        dots.0.get_mut(&SESSION).expect("the player").pose = pose;
        rig
    }
}

/// How far two motions are apart: metres, and m/s.
fn apart(one: (DVec3, DVec3), other: (DVec3, DVec3)) -> (f64, f64) {
    ((one.0 - other.0).length(), (one.1 - other.1).length())
}

/// The player on `rig`.
fn the_player(rig: &Rig) -> Dot {
    rig.world.resource::<Dots>().0[&SESSION]
}

/// The words that end a hand-over of `entity` at its source: the order to demote, its abort, and the word of the take-over.
fn aborted(entity: EntityId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::CrossingAborted(CrossingAborted {
            subject: DirectoryKey::Entity(entity),
            transfer: TransferId(7),
        }),
    )
}

/// The timers of the game in the rig's ticks: the hold of a hand-over armed, and the rows' life longer than it.
fn armed() -> StubConfig {
    StubConfig {
        handoff_hold_ttl_ticks: 21,
        rows_life_ticks: ROWS_LIFE,
        ..config()
    }
}

/// How long the rows of a hand-over live in the game, ticks.
const ROWS_LIFE: u32 = 256;

/// ★ G-GAP-HOLD-ENDS (§3.124 item 5), on two shard kinds, up and down: a player arrives, and no stick of it ever comes. It
/// keeps its speed until one window after the tick that its record counts as, and then its suit stops it, as it does for a
/// released key. The word that gives the player to the shard comes 4 ticks after the record, and 100 ticks after it.
/// Required: the first tick in which its speed changes by more than 1 m/s is `max(gap, window) + 1` after the record; in
/// the planet's own realm it is at rest (under 1 mm/s) 11 ticks later.
///
/// **Example.** A player floats out of a planet's realm at 6 m/s, and in that moment the gateway's line to the star system's
/// computer is cut for ten seconds. The player stops after 2.85 s, 17 m farther on.
///
/// PREDICTED before the build: FAILS in each case (it flies on for ever at 6 m/s).
#[test]
fn g_gap_hold_ends_an_arrival_with_no_stick_stops_one_window_after_its_record() {
    let mut rows = Vec::new();
    let mut required = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (way, gap) in WAYS.into_iter().flat_map(|way| [(way, 4), (way, 100)]) {
            let (mut rig, to) = way.destination(kind);
            let ends = gap.max(window_of(&rig)) + 1;
            let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
            let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
            let _ = tick_to(&mut rig, F, vec![record_of(Thing::Player, to, way.at_f())]);
            let mut speeds = Vec::new();
            for k in 1..=ends + 11 {
                let given = (k == gap).then(|| promote_msg(Fence(2), NodeId(99)));
                let _ = tick_to(&mut rig, F + k, given.into_iter().collect());
                speeds.extend((k >= gap).then(|| (k, the_player(&rig).pose.vel)));
            }
            let changes = |pair: &&[(u64, DVec3)]| (pair[1].1 - pair[0].1).length() > 1.0;
            let first = speeds.windows(2).find(changes).map(|pair| pair[1].0);
            // (In System 7 the planet's 30 km/s is the player's speed too, so its suit brakes for ten minutes there.)
            let stands = speeds.last().is_some_and(|(_, vel)| vel.length() < 1.0e-3);
            rows.push((way, gap, first, stands));
            required.push((way, gap, Some(ends), way == Way::Down));
        }
    }
    assert_eq!(
        rows, required,
        "(the way, the gap, the tick after the record in which the suit begins to stop it, at rest at the end)"
    );
}

/// ★ G-GAP-KEEPS (§3.124 item 6), on two shard kinds, up and down: THE SOURCE NEVER TAKES BACK A PLAYER WHOSE RECORD LEFT.
/// The shard says a request again every 10 ticks, once before F8-16a. No word of the hand-over comes for 100 ticks, and
/// the player holds the stick forward. Required: nothing given up; the request said again 7, 17, … 97 ticks after the
/// record; the player at the place and with the motion of a player with no stick at each tick, bit for bit.
///
/// **Example.** A player walks out of a hull, and the gateway's line to the orchestrator is cut for eight seconds. Before
/// this rule the hull's shard gave the player the stick back after 4.6 s; the player walked 20 m on, and then stood at the
/// door again. Now the player stands beside the door until the hand-over ends.
///
/// PREDICTED before the build: FAILS: one crossing given up after 17 ticks, and the stick moves the player from then on.
#[test]
fn g_gap_keeps_the_source_never_takes_back_a_player_whose_record_left() {
    let asks = StubConfig {
        request_ttl_ticks: 10,
        crossing_redrive_budget: 1,
        ..config()
    };
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let (mut rig, to) = way.source(kind, asks.clone());
            let (mut twin, _) = way.source(kind, config());
            let _ = the_record_leaves(&mut rig, to, way.at_its_source());
            let _ = the_record_leaves(&mut twin, to, way.at_its_source());
            let (mut asked, mut moved) = (Vec::new(), Vec::new());
            for k in 1..=100 {
                let stick = input_msg(k, Fence(1), [0.0, 0.0, 1.0], [0.0, 0.0]);
                let sent = tick_to(&mut rig, F + k, vec![stick]);
                let _ = tick_to(&mut twin, F + k, vec![]);
                asked.extend(crossing_requests(&sent).iter().map(|_| k));
                let motions = [&rig, &twin].map(|rig| {
                    let pose = the_player(rig).pose;
                    (pose.pos, pose.vel, pose.universe_tick)
                });
                moved.extend((motions[0] != motions[1]).then_some(k));
            }
            let gave_up = rig.world.resource::<StubStats>().crossings_exhausted;
            let each_tenth: Vec<u64> = (0..10).map(|n| 7 + 10 * n).collect();
            assert_eq!(
                (gave_up, asked, moved),
                (0, each_tenth, Vec::new()),
                "{kind:?}, {way:?}: (the crossings given up, the ticks of the requests, the ticks in which the stick \
                 moved the player)"
            );
        }
    }
}

/// ★ G-GAP-KEEPS, THE HEAD (§3.124 item 6), on two shard kinds, up and down: A HEAD OF THE PLAYER'S KEY THAT NAMES ANOTHER
/// HOLDER ENDS WHAT THE LOST ORDER CANNOT END. It comes 5 ticks after the record (the request was not said again yet), 16
/// ticks after it (said again once, as often as the budget allows), and 18 ticks after it (said again twice). Required:
/// the first two change nothing, because the order to demote can still be on its way; the third makes the copy a ghost
/// and ends the crossing here.
///
/// **Example.** The orchestrator commits a player's hand-over out of System 7, and dies before its order leaves. System 7
/// waits for the order for 11 s, and then the next head, which names the galaxy, ends System 7's copy.
///
/// PREDICTED before the build: the third head finds no crossing (the source gave it up one tick before), so it ends the copy
/// as before. The control (the count taken away): the third head changes nothing, for ever.
#[test]
fn g_gap_keeps_a_head_of_another_holder_ends_the_copy_past_the_budget() {
    let asks = StubConfig {
        request_ttl_ticks: 10,
        crossing_redrive_budget: 1,
        ..config()
    };
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let after = [5, 16, 18].map(|at| {
                let (mut rig, to) = way.source(kind, asks.clone());
                let (entity, ..) = the_record_leaves(&mut rig, to, way.at_its_source());
                for k in 1..=at + 1 {
                    let names_another = head(DirectoryKey::Entity(entity), DEST_NODE, Fence(9));
                    let inbound = (k == at).then_some(names_another);
                    let _ = tick_to(&mut rig, F + k, inbound.into_iter().collect());
                }
                let in_flight = &rig.world.resource::<RequestInFlight>().0;
                (
                    the_player(&rig).authority.simulates(),
                    in_flight.contains_key(&entity),
                )
            });
            assert_eq!(
                after,
                [(true, true), (true, true), (false, false)],
                "{kind:?}, {way:?}: (the shard simulates the player, its crossing in flight), a head after 5, 16 and 18 ticks"
            );
        }
    }
}

/// ★ G-REHOME-STANDS (§3.124 items 2 to 4; D-PHYS-1 (qqqqqq)), on two shard kinds, up and down: A THING THAT COMES BACK TO
/// THE SHARD THAT IT LEFT LANDS WHERE ITS COPY STOOD. The shard demotes its copy 2 ticks after the record; the re-home
/// brings the player back with that first record 13, W, W + 1 and 100 ticks after it. Required: the player at the place
/// where a twin, which no re-home reaches, shows its copy in that same tick (the tolerance 1 mm), owned at the re-home's
/// fence.
///
/// **Example.** A player walks out of the planet's realm, and System 7's computer dies in that moment. The player comes
/// back to the planet's shard after five seconds. The picture showed the player beside the planet's edge until then, and
/// the player goes on from there.
///
/// PREDICTED before the build: FAILS: the copy stood at the place of its demote (0.6 m on), the re-home lands it at the place
/// of its record and takes the gap's steps: 3.3 m apart after 13 ticks.
#[test]
fn g_rehome_stands_a_thing_that_comes_back_lands_where_its_copy_stood() {
    let mut rows = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let w = window_of(&way.source(kind, armed()).0);
            for gap in [13, w, w + 1, 100] {
                let (mut rig, to) = way.source(kind, armed());
                let (mut twin, _) = way.source(kind, armed());
                let (entity, pose, state) = the_record_leaves(&mut rig, to, way.at_its_source());
                let _ = the_record_leaves(&mut twin, to, way.at_its_source());
                for k in 1..gap {
                    let demoted = || (k == 2).then(|| demote_msg(entity, Fence(2)));
                    let _ = tick_to(&mut rig, F + k, demoted().into_iter().collect());
                    let _ = tick_to(&mut twin, F + k, demoted().into_iter().collect());
                }
                let subject = DirectoryKey::Entity(entity);
                let comes_back = InterShardFlow::ReHome(ReHomeCmd {
                    transfer: TransferId(7),
                    universe_epoch: vd_core::EpochId(1),
                    subject,
                    new_fence: Fence(3),
                    step_id: RE_HOME_STEP,
                    state: ReHomeState::PoseAndState { pose, state },
                    source: DEST_NODE,
                });
                let words = vec![
                    wire_msg(ORCH, MsgClass::Saga, &comes_back),
                    head(subject, SHARD, Fence(3)),
                ];
                let _ = tick_to(&mut rig, F + gap, words);
                let _ = tick_to(&mut twin, F + gap, vec![]);
                let (back, copy) = (the_player(&rig), the_player(&twin));
                assert_eq!(
                    (back.authority, copy.authority.simulates()),
                    (Authority::Owned { fence: Fence(3) }, false),
                    "{kind:?}, {way:?}, {gap}: the player came back, and the twin holds a copy"
                );
                let [here, stood] = [back, copy].map(|dot| way.seen(&dot.pose, F + gap));
                rows.push((way, gap, apart(here, stood).0));
            }
        }
    }
    println!("G-REHOME-STANDS, (the way, the gap, metres apart): {rows:?}");
    rows.retain(|(.., off)| *off > 1.0e-3);
    assert!(rows.is_empty(), "{rows:?}");
}

/// ★ G-GAP-ABORT (§3.124 item 2), on two shard kinds, up and down: AN ABORT GIVES A THING ITS OWN MOTION BACK, WHERE IT IS.
/// It comes 10 ticks after the record, inside the window, and 40 ticks after it, when the player stands beside the planet.
/// In that tick the player's key is released, so its suit brakes. Required: the place and the speed of a twin that
/// hands nothing over and takes the same step. Inside the window the twin has the player's own motion of the tick
/// before, and the two are equal bit for bit. Past it the twin stands where the player stands, with the speed that the
/// player had when its window ended (1 mm, 1 mm/s).
///
/// **Example.** A player cruises at 15 m/s out of the planet's realm, and the hand-over is aborted after four seconds. The
/// player stood beside the planet for the last second; now the suit cruises on at 15 m/s from there.
#[test]
fn g_gap_abort_the_thing_takes_up_its_own_motion_where_it_stands() {
    let mut far = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (way, at) in WAYS.into_iter().flat_map(|way| [(way, 10), (way, 40)]) {
            let (mut rig, to) = way.source(kind, config());
            let w = window_of(&rig);
            let (entity, ..) = the_record_leaves(&mut rig, to, way.at_its_source());
            for k in 1..at {
                let _ = tick_to(&mut rig, F + k, vec![]);
            }
            let own = if at <= w {
                the_player(&rig).pose
            } else {
                way.stands_with_its_own_speed(F + at - 1, w)
            };
            let mut twin = way.a_player_at(kind, own);
            let released = || input_msg(1, Fence(1), [0.0; 3], [0.0; 2]);
            let _ = tick_to(&mut rig, F + at, vec![aborted(entity), released()]);
            let _ = tick_to(&mut twin, F + at, vec![released()]);
            let [dot, free] = [&rig, &twin].map(the_player);
            assert_eq!(dot.walker().hands_over, None, "its hand-over ended");
            let braked = (free.pose.vel - own.vel).length();
            assert!(braked > 1.0, "its suit brakes: {braked} m/s in one tick");
            if at <= w {
                assert_eq!((dot.pose.pos, dot.pose.vel), (free.pose.pos, free.pose.vel));
                continue;
            }
            let [here, wanted] = [dot, free].map(|dot| way.seen(&dot.pose, F + at));
            let (off, off_speed) = apart(here, wanted);
            println!("G-GAP-ABORT, {way:?}: {off:.6} m, {off_speed:.6} m/s off");
            far.extend(((off > 1.0e-3) | (off_speed > 1.0e-3)).then_some((way, off, off_speed)));
        }
    }
    assert!(far.is_empty(), "{far:?}");
}

/// ★ G-LEVEL, THE BODY THAT STAYS (F8-16a; the step 1 plan's §3.124 item 3b, rule 18; written before its run), on two shard
/// kinds, up and down: A HAND-OVER THAT ENDS WHERE IT BEGAN LEAVES THE PLAYER'S UP AS IT WAS. A player looks 40° down while
/// the record leaves, and an abort comes 10 ticks or 40 ticks later; in the second case the player stood at the seam. Then
/// the player looks 10° to the side. Required: the up lies to the body as before the hand-over, and the look turned the
/// body about it, within 10⁻¹².
///
/// PREDICTED on the rule before: FAILS at 40 ticks on each way: the body stood in a new pose there, and its up was read off
/// the facing, so it leaned by the 40° of the look.
///
/// ★ The same for a player who floats 50° askew to the realm's own axes (WRITTEN after a control that had no red gate): they
/// stay so. Only an arrival takes the deck's up.
///
/// **Example.** A player looks down at the ramp while they float out of a ship, and the ship's computer hears after four
/// seconds that they stay. The deck is level under them, as it was.
#[test]
fn g_level_a_hand_over_that_ends_where_it_began_leaves_the_up_as_it_was() {
    const LOOK: f32 = 0.174_532_93;
    let mut askew = Vec::new();
    let pitch = -40.0_f64.to_radians();
    let askew_by = DQuat::from_rotation_z(50.0_f64.to_radians());
    for (kind, tilt) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| [DQuat::IDENTITY, askew_by].map(|tilt| (kind, tilt)))
    {
        for (way, at) in WAYS.into_iter().flat_map(|way| [(way, 10), (way, 40)]) {
            let level = way.at_its_source().orient * tilt * DVec3::Y;
            let looks = |yaw: f64| vd_core::kinematics::orient_in_frame(level, yaw, pitch);
            let stays = |look: f32| {
                let (mut rig, to) = way.source(kind, config());
                let leaves = StampedPose {
                    orient: looks(0.3),
                    ..way.at_its_source()
                };
                let (entity, ..) = the_record_leaves(&mut rig, to, leaves);
                let mut dots = rig.world.resource_mut::<Dots>();
                let dot = dots.0.get_mut(&SESSION).expect("the player");
                (dot.up, dot.yaw, dot.pitch) = (level, 0.3, pitch);
                for k in 1..at {
                    let _ = tick_to(&mut rig, F + k, vec![]);
                }
                let turns = input_msg(1, Fence(1), [0.0; 3], [look, 0.0]);
                let _ = tick_to(&mut rig, F + at, vec![aborted(entity), turns]);
                let dot = the_player(&rig);
                assert_eq!(dot.walker().hands_over, None, "its hand-over ended");
                dot
            };
            let (still, looked) = (stays(0.0), stays(LOOK));
            // How the ticks of the hand-over turned the body in its shard's frame.
            let lies = still.pose.orient * looks(0.3).inverse();
            let wants = lies * looks(0.3 + f64::from(LOOK));
            let off = [
                (looked.up - lies * level).length(),
                (looked.pitch - pitch).abs(),
                ((looked.pose.orient * DVec3::Y) - (wants * DVec3::Y)).length(),
            ];
            println!(
                "G-LEVEL, {way:?}, {at} ticks: the up, the pitch and the facing are off by {off:?}"
            );
            askew.extend(
                off.iter()
                    .any(|off| *off > 1.0e-12)
                    .then_some((way, at, off)),
            );
        }
    }
    assert!(askew.is_empty(), "{askew:?}");
}

/// The shard that a crate leaves over `way`, of `kind`: the crate's grant comes at the tick F + 1, and its batch leaves in
/// that tick with the record that this gives (in the planet's frame), and with the words of its hand-over.
fn the_crate_leaves(way: Way, kind: NodeKind) -> (Rig, StampedPose, Words) {
    let (mut rig, to) = way.source(kind, config());
    let from = [config().realm, PLANET][usize::from(way == Way::Up)];
    let words = words(from, to);
    holds_the_crate(&mut rig, way.at_its_source());
    let left = leaves_at(&mut rig, 1, vec![words.grant.clone()]).concat();
    assert_eq!(left.len(), 1, "the crate leaves");
    (rig, left[0].pose, words)
}

/// The crate's copy on `rig`.
fn the_crate_on(rig: &Rig) -> Transient {
    rig.world.resource::<OwnedTransients>().0[&the_crate()]
}

/// ★ G-GAP-LONG, THE SOURCE OF A CRATE (§3.124 item 4; FOUND by a reader), on two shard kinds, up and down: the crate's batch
/// leaves at the tick F + 1, and no word of its hand-over comes for 100 ticks. Required: it flies on for one window of
/// ticks from its record's tick, and then it stands in the planet's frame, as a player does; its place speaks at the tick
/// of now; to 1 mm.
///
/// PREDICTED on the text before: FAILS from the tick behind the window on, by 23.4 m after 100 ticks: nobody bounded its
/// steps, so the crate flew on.
///
/// **Example.** A crate floats out of the third planet at 6 m/s, and the cable between the planet's computer and System 7's
/// is cut for five seconds. System 7 takes one window of the crate's flight on, 6 m. Before, the planet's crate was 23 m
/// farther than that, so it jumped back in the moment in which System 7 took it over.
#[test]
fn g_gap_long_the_source_of_a_crate_carries_it_no_longer_than_one_window() {
    let mut far = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let (mut rig, record, _) = the_crate_leaves(way, kind);
            let w = window_of(&rig);
            for k in 1..=100 {
                let t = F + 1 + k;
                let _ = tick_to(&mut rig, t, vec![]);
                let pose = the_crate_on(&rig).pose;
                let (wanted, _) = way.flies(&record, F + 1, k.min(w));
                let off = (way.seen(&pose, t).0 - wanted).length();
                let is_now = pose.universe_tick == UniverseTick(t);
                far.extend(((off > 1.0e-3) | !is_now).then_some((way, k, off)));
            }
        }
    }
    let (first, last) = (far.first(), far.last());
    assert!(
        far.is_empty(),
        "{} ticks off: (the way, the ticks behind the record, metres) {first:?} to {last:?}",
        far.len()
    );
}

/// ★ G-GAP-ABORT, A CRATE (§3.124 item 2; F8-10), on two shard kinds, up and down: its destination refuses it, so the
/// orchestrator says that it stays: 10 ticks behind its record, inside the window, and 40 ticks behind it, when it stands
/// beside the planet. Required: the crate is free, and in that tick it takes one step of its own motion from where it was,
/// with the speed that it had when its window ended; to 1 mm and 1 mm/s.
///
/// PREDICTED on the text before: FAILS at 40 ticks: the crate flew on for the 17 ticks behind its window, 5 m.
///
/// **Example.** A crate floats out of a ship toward a star system that cannot place it. After five seconds the ship's
/// computer hears that the crate stays, and the crate floats on from where the picture showed it.
#[test]
fn g_gap_abort_a_crate_takes_up_its_own_motion_where_it_stands() {
    let mut far = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (way, at) in WAYS.into_iter().flat_map(|way| [(way, 10), (way, 40)]) {
            let (mut rig, record, words) = the_crate_leaves(way, kind);
            let w = window_of(&rig);
            for k in 1..at {
                let _ = tick_to(&mut rig, F + 1 + k, vec![]);
            }
            // Seen from the planet, in the tick before the word.
            let (place, vel) = way.flies(&record, F + 1, (at - 1).min(w));
            let mut stood = StampedPose::at_rest(PLANET_FRAME, place, UniverseTick(F + at));
            stood.vel = vel;
            let _ = tick_to(&mut rig, F + 1 + at, vec![words.stays]);
            let copy = the_crate_on(&rig);
            assert_eq!(copy.status, TransientStatus::Held { outbound: None });
            let wanted = way.flies(&stood, F + at, 1);
            let (off, off_speed) = apart(way.seen(&copy.pose, F + 1 + at), wanted);
            far.extend(
                ((off > 1.0e-3) | (off_speed > 1.0e-3)).then_some((way, at, off, off_speed)),
            );
        }
    }
    assert!(
        far.is_empty(),
        "(the way, the ticks behind the record, metres, m/s): {far:?}"
    );
}

/// ★ G-GAP-COPY, A HEAD OF A LATER OWNER (§3.124 item 3; FOUND by a reader), on two shard kinds, up and down: the player left
/// at fence 1, and no word of the shard that took the player over comes. The player's own head comes 18 ticks behind the
/// record and names another holder: at fence 2, the one that took the player from here; or at fence 3, the one behind it.
/// Required: at fence 2 the copy stays in the picture, because the word of that holder is on its way. At fence 3 it stays for
/// its last ticks alone, as behind that word: the player left the realm behind the edge too.
///
/// PREDICTED on the text before: FAILS at fence 3: the copy stays, for as long as the rows of a hand-over live, 256 ticks.
///
/// **Example.** System 7's computer is cut off for ten seconds. In that time a player flies through a planet's realm and on
/// into a ship. When the cable is back, the player's head names the ship's computer. Before, a friend in System 7 saw the
/// player stand at the planet's edge for 12.8 seconds more.
#[test]
fn g_gap_copy_a_head_of_a_later_owner_leaves_the_copy_its_last_ticks_alone() {
    let asks = StubConfig {
        request_ttl_ticks: 10,
        crossing_redrive_budget: 1,
        ..armed()
    };
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let shown = [Fence(2), Fence(3)].map(|fence| {
                let (mut rig, to) = way.source(kind, asks.clone());
                let (entity, ..) = the_record_leaves(&mut rig, to, way.at_its_source());
                let mut shown = 0;
                for k in 1..18 + 10 {
                    let names = head(DirectoryKey::Entity(entity), DEST_NODE, fence);
                    let inbound = (k == 18).then_some(names).into_iter().collect();
                    let sent = tick_to(&mut rig, F + k, inbound);
                    let is_shown = entity_rows_to_gateway(&sent).contains(&entity);
                    shown += u64::from((k >= 18) & is_shown);
                }
                assert!(!the_player(&rig).authority.simulates(), "a copy");
                shown
            });
            assert_eq!(
                shown,
                [10, COPY_TICKS],
                "{kind:?}, {way:?}: for how many of the next ten ticks the copy is in the picture"
            );
        }
    }
}

/// ★ G-GAP-AGAIN (§3.124 item 2), on two shard kinds, up and down: THE RECORD OF A HAND-OVER THAT IS ASKED FOR AGAIN. The
/// question comes again 5 ticks after the first record, and 40 ticks after it. Required:
/// 1. at 5 ticks the window keeps its first tick (the orchestrator took the first record): the player stands where one
///    window from the FIRST record ends;
/// 2. at 40 ticks (a new hand-over under the same id: the orchestrator lost the first one) the record that leaves speaks
///    at that tick with the place where the player stands and with its own speed, and the player takes one more window of
///    steps from there.
///
/// The tolerance 1 mm and 1 mm/s.
///
/// **Example.** The orchestrator starts again and has lost a player's hand-over. The player's shard says its request again,
/// and the new hand-over begins 6 s after the first one: the player leaves with its 6 m/s, and not as a thing that stands.
#[test]
fn g_gap_again_a_second_record_leaves_from_where_the_thing_stands() {
    let mut far = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (way, at) in WAYS.into_iter().flat_map(|way| [(way, 5), (way, 40)]) {
            let (mut rig, to) = way.source(kind, config());
            let w = window_of(&rig);
            let (entity, ..) = the_record_leaves(&mut rig, to, way.at_its_source());
            let mut again = None;
            for k in 1..=at {
                let asked = (k == at).then(|| flush_toward(entity, to));
                let sent = tick_to(&mut rig, F + k, asked.into_iter().collect());
                again = again.or(the_record_in(&sent));
            }
            let (record, _) = again.expect("the record left again");
            assert_eq!(
                record.universe_tick,
                UniverseTick(F + at),
                "it speaks at now"
            );
            let first = way.at_f();
            // The record speaks in the planet's frame, both ways.
            let left = (
                record.pos.delta_m(LatticePos::ORIGIN, PLANET_FRAME.tier()),
                record.vel,
            );
            let mut offs = vec![apart(left, way.flies(&first, F, at.min(w)))];
            for k in at + 1..=at + 60 {
                let _ = tick_to(&mut rig, F + k, vec![]);
                let (from, since) = if at <= w {
                    (&first, F)
                } else {
                    (&record, F + at)
                };
                let steps = (F + k - since).min(w);
                let (at_k, _) = way.seen(&the_player(&rig).pose, F + k);
                let (want, _) = way.flies(from, since, steps);
                offs.push(((at_k - want).length(), 0.0));
            }
            let worst = |read: fn(&(f64, f64)) -> f64| offs.iter().map(read).fold(0.0, f64::max);
            let (off, off_speed) = (worst(|o| o.0), worst(|o| o.1));
            println!("G-GAP-AGAIN, {kind:?}, {way:?}, {at}: {off:.6} m, {off_speed:.6} m/s off");
            far.extend(
                ((off > 1.0e-3) | (off_speed > 1.0e-3)).then_some((way, at, off, off_speed)),
            );
        }
    }
    assert!(far.is_empty(), "{far:?}");
}

/// ★ G-GAP-LOOK (§3.124 item 4), on two shard kinds, up and down: WHAT THE PLAYER LOOKED AT BEFORE A LATE PROMOTE STAYS. A
/// player's record of the tick F lands at once, the player turns the mouse, and the word that gives the player to this
/// shard comes 100 ticks after the record. The twin has a record of the window's oldest tick with the same numbers, which
/// lands two ticks before the word, and the same look one tick before it. Required: the two players stand at one place with
/// one facing, bit for bit.
#[test]
fn g_gap_look_a_look_before_a_late_promote_stays_with_the_player() {
    const GAP: u64 = 100;
    for kind in [system_kind(), planet_kind()] {
        for way in WAYS {
            let w = window_of(&way.destination(kind).0);
            let arrives = |stamp: u64, lands: u64, looks: u64| {
                let (mut rig, to) = way.destination(kind);
                let record = StampedPose {
                    universe_tick: UniverseTick(stamp),
                    ..way.at_f()
                };
                let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
                let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
                for t in F..=F + GAP {
                    let mut inbound = Vec::new();
                    inbound.extend((t == lands).then(|| record_of(Thing::Player, to, record)));
                    let look = || input_msg(6, Fence(5), [0.0; 3], [0.5, -0.2]);
                    inbound.extend((t == looks).then(look));
                    inbound.extend((t == F + GAP).then(|| promote_msg(Fence(2), NodeId(99))));
                    let _ = tick_to(&mut rig, t, inbound);
                }
                let dot = the_player(&rig);
                assert!(dot.authority.simulates(), "the player is here");
                (dot.pose, dot.yaw, dot.pitch, dot.up)
            };
            let late = arrives(F, F, F + 3);
            let in_time = arrives(F + GAP - w, F + GAP - 2, F + GAP - 1);
            assert_eq!(
                late, in_time,
                "{kind:?}, {way:?}: the player's place and look"
            );
            assert!(late.1.abs() > 0.1, "{kind:?}, {way:?}: the look turned it");
        }
    }
}

/// ★ G-GAP-COPY (§3.124 item 3), on two shard kinds, up and down: THE COPY GOES ON AFTER THE DEMOTE, and it is a picture and
/// no holder. The order to demote comes 2 ticks after the record, or 40 ticks after it. A twin gets no order. Required: at
/// each tick the copy at the place and with the motion of the twin's player, bit for bit, in the shard's picture, and
/// held by nobody here; until `COPY_TICKS` after the word of the take-over, which comes 60 ticks after the record, or, with
/// no such word, until the hand-over's rows end 256 ticks after the demote. From that tick on the picture holds no copy, and
/// each client hears once that it went.
///
/// **Example.** A player floats out of the planet, and the line to System 7's computer is cut for five seconds just after
/// the commit. The people on the planet see the player float on for 2.85 s and stand beside the planet until System 7 has
/// the player.
///
/// PREDICTED before the build: FAILS: from the demote on the copy stands (in System 7's frame, so the planet flies away
/// from it), and the picture drops it after the hold's own 21 ticks.
#[test]
fn g_gap_copy_the_copy_goes_on_after_the_demote_until_the_take_over() {
    for kind in [system_kind(), planet_kind()] {
        for (way, demoted, take_over) in WAYS
            .into_iter()
            .flat_map(|way| [(way, 2, true), (way, 40, true), (way, 2, false)])
        {
            let (mut rig, to) = way.source(kind, armed());
            let (mut twin, _) = way.source(kind, armed());
            let (entity, ..) = the_record_leaves(&mut rig, to, way.at_its_source());
            let _ = the_record_leaves(&mut twin, to, way.at_its_source());
            let taken = 60;
            let ends = if take_over {
                taken + COPY_TICKS
            } else {
                demoted + u64::from(ROWS_LIFE)
            };
            let (mut wrong, mut gone) = (Vec::new(), Vec::new());
            for k in 1..=ends + 10 {
                let mut inbound = Vec::new();
                inbound.extend((k == demoted).then(|| demote_msg(entity, Fence(2))));
                let proof = GhostFlow::SpawnV2 {
                    entity,
                    source_fence: Fence(2),
                };
                inbound.extend((take_over & (k == taken)).then(|| ghost_lifecycle(proof)));
                let sent = tick_to(&mut rig, F + k, inbound);
                let _ = tick_to(&mut twin, F + k, vec![]);
                let [copy, player] = [&rig, &twin].map(the_player);
                let motion = |dot: &Dot| (dot.pose.pos, dot.pose.vel, dot.pose.universe_tick);
                let as_the_twin = motion(&copy) == motion(&player);
                let shown = entity_rows_to_gateway(&sent).contains(&entity);
                let holds = copy.authority.simulates();
                let right = if k < ends {
                    as_the_twin & shown & (holds == (k < demoted))
                } else {
                    !shown & !holds
                };
                wrong.extend((!right).then_some((k, as_the_twin, shown, holds)));
                gone.extend(entity_removals(&sent).iter().map(|_| k));
            }
            assert_eq!(
                (wrong.first(), wrong.len(), gone),
                (None, 0, vec![ends]),
                "{kind:?}, {way:?}, demoted after {demoted}, the take-over {take_over}: (the first wrong tick: as the twin, \
                 shown, held), how many, the ticks in which a client hears that it went"
            );
        }
    }
}
