//! ★ F8-16b's GATES OF THE SCAN: A QUESTION ABOUT A REALM THAT MOVES IS ASKED BESIDE THAT REALM (rulings PH42, PH55 and PH83;
//! the step 1 plan's §3.124 part A2, rule 7; every gate and every tolerance written before its run).
//!
//! The scan asks which realm holds a thing. It reads the line from the place where it read the thing last to the place of
//! now, so a fast thing is seen in a realm that it flies through within one tick. And it leads a hull's place by the hull's
//! speed, because a hand-over takes some ticks. Both are ways BESIDE the realm that is asked: a planet that flies at 30 km/s
//! goes 1.5 km in a tick, and 85 km in the time by which the game leads a hull.
//!
//! **Example.** A pilot flies a hull out of a planet, on the side behind the planet's way. The hull goes away from the planet
//! at 10 m/s, whatever the planet's own speed is.

use super::containment::{flush_named, flush_of};
use super::long_gap::{
    F, PLANET, PLANET_FRAME, Thing, says_as_it_lands, system_rig_with, the_hull, tick_to,
};
use super::one_time::{BOUND_M, THINGS, asks, goes, rig};
use super::*;
use std::sync::Arc;

/// The three sides of the planet of these gates: beside its way, behind it, before it.
const SIDES: [(&str, DVec3); 3] = [
    ("beside", DVec3::X),
    ("behind", DVec3::NEG_Z),
    ("before", DVec3::Z),
];

/// For how many ticks these gates lead a hull: half a second at 20 Hz, in which the planet flies 15 km.
const LEAD: u32 = 10;

/// The record of a thing on the side `side` of the planet, `out_m` past the edge of its realm, which flies out at `mps`.
fn at_the_edge(side: DVec3, out_m: f64, mps: f64) -> StampedPose {
    let mut record = StampedPose::at_rest(PLANET_FRAME, side * (BOUND_M + out_m), UniverseTick(F));
    record.vel = side * mps;
    record
}

/// System 7's computer of [`rig`], which leads a hull by [`LEAD`] ticks.
fn leads(kind: NodeKind) -> Rig {
    let mut rig = rig(kind);
    rig.world.resource_mut::<StubConfig>().request_ttl_ticks = LEAD;
    rig
}

/// ★ G-NOT-ASKED-BACK (rule 7), two shard kinds: a thing left the flying planet, 300 m past the edge of its realm, and flies
/// on out at 10 m/s, on each side of the planet. System 7's computer goes on tick by tick; then its clock goes on by ten
/// ticks at once, and by a hundred, which is longer than its window. Required: no thing asks to go back into the planet.
///
/// PREDICTED on the text before: FAILS before the planet for the players and the crate, whose line is the planet's way of a
/// tick too, and behind the planet for the hull, whose led place is 15 km farther on the planet's way. PASSES beside it.
/// (★ FAILED AS WRITTEN for the first part: a line that begins inside the planet is a way out of it. Only a realm shorter
/// than the line can hold a thing so: G-NOSE-TO-TAIL.)
///
/// **Example.** A pilot flies a hull out of the third planet on its rear side. Before, System 7 took the hull and asked at
/// once to give it back, the planet took it and asked at once to give it up, and so on for 45 s, with a dead engine.
#[test]
fn g_not_asked_back_a_thing_that_left_a_flying_planet_flies_on() {
    let mut asked = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (side, thing) in SIDES
            .into_iter()
            .flat_map(|side| THINGS.map(|it| (side, it)))
        {
            let mut rig = leads(kind);
            let record = at_the_edge(side.1, 300.0, 10.0);
            let mut sent = says_as_it_lands(&mut rig, thing, config().realm, record, (F, F + 4));
            let mut now = F + 4;
            for by in [1, 1, 1, 1, 1, 1, 10, 1, 1, 1, 100, 1, 1, 1] {
                now += by;
                sent.extend(goes(&mut rig, by, now, vec![]));
            }
            let back = asks(&sent);
            asked.extend((!back.is_empty()).then_some((side.0, thing, back)));
        }
    }
    assert_eq!(
        asked,
        [],
        "(the side of the planet, the thing, what it asks for)"
    );
}

/// ★ G-LEAD (rule 7), two shard kinds: a hull flies toward the planet at 2 km/s and is 700 m before the edge of its realm. In
/// the ten ticks by which System 7 leads it, it goes 1 km. Required, on each side of the planet: System 7 asks for the planet
/// while the hull is still outside, and the flush of that hand-over ships the hull. A hull in the same place that flies out
/// asks for nothing, and a late flush toward the planet is refused. (★ Since F8-16c's rule B-10 the flush names the hand-over
/// that System 7 asked for; before, it named another one.)
///
/// PREDICTED on the text before: FAILS before the planet (the led place is 14 km out, so nothing is asked until the hull is
/// 14 km deep in the planet's realm) and, for the hull that flies out, behind it (it asks, and the flush ships it).
///
/// **Example.** A pilot comes down to the third planet from the front. The planet's computer has the hull when it reaches the
/// realm's edge, on each side of the planet alike.
#[test]
fn g_lead_a_hull_is_led_by_its_speed_beside_the_realm_that_is_asked() {
    let mut seen = Vec::new();
    let mut wanted = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (side, out) in SIDES {
            for (mps, answers) in [(-2_000.0, (vec![PLANET], 1, 0)), (2_000.0, (vec![], 0, 1))] {
                let mut rig = leads(kind);
                // (Four ticks at 100 m a tick from its record to System 7's first scan.)
                let record = at_the_edge(out, 700.0 - 400.0 * f64::signum(mps), mps);
                let ways = (F, F + 4);
                let sent = says_as_it_lands(&mut rig, Thing::Hull, config().realm, record, ways);
                let asked = asks(&sent);
                let hull = DirectoryKey::Ship(the_hull());
                let in_flight = &rig.world.resource::<RequestInFlight>().0;
                let flush = in_flight.get(&the_hull()).map_or_else(
                    || flush_of(hull, PLANET),
                    |asked_as| flush_named(*asked_as, hull, PLANET),
                );
                let answered = to_orch(&tick_to(&mut rig, F + 5, vec![flush]));
                let count =
                    |is: fn(&InterShardFlow) -> bool| answered.iter().filter(|it| is(it)).count();
                let shipped = count(|flow| {
                    matches!(
                        flow,
                        InterShardFlow::TransferAck(TransferAck::SourceFlushed { .. })
                    )
                });
                let refused = count(|flow| {
                    matches!(
                        flow,
                        InterShardFlow::TransferAck(TransferAck::Rejected { .. })
                    )
                });
                seen.push((side, mps, (asked, shipped, refused)));
                wanted.push((side, mps, answers));
            }
        }
    }
    assert_eq!(
        seen, wanted,
        "(the side, the speed out, (what it asks for, flushes shipped, flushes refused))"
    );
}

/// How fast the two ships of the gate below fly, m/s, and half of a ship's length on each axis, metres.
pub(super) const SHIPS_MPS: f64 = 7_500.0;
pub(super) const SHIP_HALF_M: f64 = 50.0;

/// ★ What moves the ships of these gates (F8-16c, rule B-13). The scan cannot tell the two apart (SL4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MovedBy {
    /// An orbit: System 7 asks it in each tick where the ship is.
    AnOrbit,
    /// System 7 itself, by the ship's own pushes. The ship came in 10 km from the place where it is at the tick F, and its row
    /// of the roster names that place still.
    ItsEngine,
}
pub(super) const MOVED_BY: [MovedBy; 2] = [MovedBy::AnOrbit, MovedBy::ItsEngine];

/// The ship in front and the ship behind it. The one behind has the lower name.
pub(super) fn two_ships() -> [RealmId; 2] {
    [2, 1].map(|n| RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, n)))
}

/// System 7's computer, with two ships of 100 m that fly nose to tail along Z: at the start of the universe the front one's
/// stern is 10 m before the middle between them, and the rear one's nose 10 m behind it.
fn nose_to_tail(kind: NodeKind, by: MovedBy) -> Rig {
    let [front, rear] = two_ships();
    ships_fly(kind, by, [(front, 60.0), (rear, -60.0)])
}

/// The region of a ship that reaches `half_m` metres from its centre on each axis, with a door's band; the roster names the place
/// `at` for it.
pub(super) fn a_ship(ship: RealmId, at: DVec3, half_m: f64) -> RealmRegion {
    let door = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    RealmRegion {
        band: door.expect("a door's band"),
        ..region_box(ship, Some(config().realm), at, DVec3::splat(half_m))
    }
}

/// System 7's computer at the tick F - 3, with `ships` of 100 m that fly along Z, moved by `by`; each one's centre stands so many
/// metres from the star at the start of the universe.
pub(super) fn ships_fly<const N: usize>(
    kind: NodeKind,
    by: MovedBy,
    ships: [(RealmId, f64); N],
) -> Rig {
    use super::long_gap::secs;
    use crate::stub::authored::{AuthoredMotion, MovingChildren};
    use vd_core::pose::Tier;
    /// The tick from which on the realm steps a ship with an engine.
    const FROM: u64 = F - 12;
    let mut rig = system_rig_with(kind, config());
    let at = |ahead_m: f64, at_s: f64| DVec3::Z * (SHIPS_MPS * at_s + ahead_m);
    let way = DVec3::Z * SHIPS_MPS;
    let orbits = ships.into_iter().filter(|_| by == MovedBy::AnOrbit);
    let orbits = orbits.map(|(ship, ahead_m)| {
        let moves = move |at_s| FramePlacement::moving(at(ahead_m, at_s), way);
        (ship, MotionFn(Arc::new(moves)))
    });
    let came_in = |ahead_m| at(ahead_m, secs(F)) - DVec3::Z * 10_000.0;
    let hulls = ships.map(|(ship, ahead_m)| match by {
        MovedBy::AnOrbit => a_ship(ship, DVec3::ZERO, SHIP_HALF_M),
        MovedBy::ItsEngine => a_ship(ship, came_in(ahead_m), SHIP_HALF_M),
    });
    let own = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new([root_region(), own].into_iter().chain(hulls).collect())
            .with_moving_children(orbits.collect())
            .with_own_realm(config().realm);
    let mut book = rig.world.resource_mut::<MovingChildren>();
    for (ship, ahead_m) in ships.into_iter().filter(|_| by == MovedBy::ItsEngine) {
        let place = LatticePos::from_metres(at(ahead_m, secs(FROM)), Tier::Fine);
        let (axes, still) = (glam::DQuat::IDENTITY, DVec3::ZERO);
        let motion = AuthoredMotion::new(place, way, axes, still, Tier::Fine);
        book.adopt(ship, motion, UniverseTick(FROM));
    }
    (FROM + 1..=F - 3).for_each(|t| drop(tick_to(&mut rig, t, vec![])));
    rig
}

/// ★ G-WOKEN-HERE (rule 7), two shard kinds: a crate lies on the home planet's ground and comes to rest. A ship of 100 m flies
/// over that place at 7.5 km/s, so low that the place is in the ship's realm for a moment. Four ticks later somebody digs the
/// ground away under the crate, and it falls. Required: the crate asks for nothing: nobody asks about a thing at rest, and
/// the line of a thing that wakes begins where and when it woke.
///
/// The fixture's own proof: a crate that is dug out two ticks before the ship comes is in the ship's realm for a moment, and
/// it asks for the ship.
///
/// PREDICTED: PASSES. (WRITTEN after a control that had no red gate: with the tick of its last scan the line of the crate
/// goes through the ship. ★ CORRECTED after that control had no red gate in it either: the ship had the rig's band of 50 m, as
/// wide as half of the ship, so it could hold nothing.)
///
/// **Example.** A freighter thunders over a crate on the plain. A moment later a player digs the crate out. It stays on the
/// planet, and nobody asks the freighter, which is a kilometre away.
#[test]
fn g_woken_here_a_thing_that_wakes_begins_its_line_where_it_woke() {
    use super::loose::{GRANT_TICK, LooseRig, debris};
    use super::rest::{Ball, GAME_DT, HOME_LEVEL_M};
    let over = GRANT_TICK + 70;
    let [ship, _] = two_ships();
    let up = DVec3::X;
    let past = move |at_s: f64| {
        let since_s = at_s - secs_since_epoch(over, 1.0 / GAME_DT);
        let way = DVec3::Z * SHIPS_MPS;
        FramePlacement::moving(up * (HOME_LEVEL_M + 10.0) + way * since_s, way)
    };
    let mut seen = Vec::new();
    let ways = [(over + 4, None), (over - 2, Some((over + 1, ship)))];
    for (kind, (digs, _)) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| ways.map(|way| (kind, way)))
    {
        let hull = a_ship(ship, DVec3::ZERO, SHIP_HALF_M);
        let own = region(
            config().realm,
            Some(ROOT_REALM),
            DVec3::ZERO,
            2.0 * HOME_LEVEL_M,
        );
        let regions = RealmRegions::new(vec![root_region(), own, hull])
            .with_moving_children([(ship, MotionFn(Arc::new(past)))].into())
            .with_own_realm(config().realm);
        let mut rig = LooseRig::home_with(kind, regions);
        rig.let_go(debris(1), up * HOME_LEVEL_M, GRANT_TICK);
        let (mut counts, mut asked) = (Vec::new(), Vec::new());
        for now in GRANT_TICK + 1..=over + 14 {
            if now == digs {
                rig.ball.drop_patch(Ball::patch(up), 2.0);
            }
            asked.extend(asks(&rig.tick(now)).into_iter().map(|to| (now, to)));
            let reads = (now + 1 == digs) | (now == digs);
            counts.extend(reads.then(|| rig.counts()));
        }
        seen.push((digs, counts, asked.first().copied()));
    }
    let wanted = ways.map(|(digs, asks)| (digs, vec![(0, 1), (1, 0)], asks));
    assert_eq!(
        seen,
        [wanted.clone(), wanted].concat(),
        "(the tick of the dig, (how many things move, how many rest) before it and in it, the first ask: when and for what)"
    );
}

/// ★ G-NOSE-TO-TAIL (rule 7), two shard kinds: two ships fly nose to tail at 7.5 km/s, and a player, a crate or a small hull
/// floats at 1.5 m/s from the rear one's nose to the front one's stern. System 7's computer goes on tick by tick, or its
/// clock goes on by five ticks at once on the way. Required: nothing is asked until the thing is in the front ship, half a
/// metre deep, and then the front ship.
///
/// ★ G-ABOARD-AGAIN (F8-16c, rule B-13): the same for two ships that their own engines move, 10 km from where they came in.
/// PREDICTED on the text before that rule: FAILS: nobody asks for a ship, because System 7 looked for it where it came in.
///
/// PREDICTED on the text before: FAILS: the rear ship is asked for in the first tick. The line behind the thing is 375 m
/// long there, the ships' way of a tick, so it goes through the rear ship; and the rear ship's name is the lower one.
///
/// **Example.** A player jumps from the nose of a cargo hull to the freighter in front of it. The freighter takes them.
/// Before, the cargo hull "held" the player as long as it flew behind them, and they could not board the freighter.
#[test]
fn g_nose_to_tail_a_player_boards_the_ship_in_front() {
    let [front, _] = two_ships();
    let mut seen = Vec::new();
    let mut wanted = Vec::new();
    for (kind, by) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| MOVED_BY.map(|by| (kind, by)))
    {
        for (thing, jump) in [Thing::Player, Thing::Crate, Thing::Hull]
            .into_iter()
            .flat_map(|it| [(it, 1), (it, 5)])
        {
            let mut rig = nose_to_tail(kind, by);
            let middle_m = SHIPS_MPS * super::long_gap::secs(F);
            let start = DVec3::Z * (middle_m + 9.5);
            let mut record = StampedPose::at_rest(config().frame, start, UniverseTick(F));
            record.vel = DVec3::Z * (SHIPS_MPS + 1.5);
            let ways = (F, F + 4);
            let sent = says_as_it_lands(&mut rig, thing, config().realm, record, ways);
            let mut asked: Vec<(u64, RealmId)> =
                asks(&sent).into_iter().map(|to| (4, to)).collect();
            let mut k = 4;
            for by in [1, 1, jump, 1, 1, 1, 1, 1, 1, 1, 1, 1] {
                k += by;
                let sent = goes(&mut rig, by, F + k, vec![]);
                asked.extend(asks(&sent).into_iter().map(|to| (k, to)));
            }
            // (0.5 m to the stern and 0.5 m into the ship at 0.075 m a tick: 13.3 ticks. A crate is read one tick behind.)
            let in_it = 14 + u64::from(thing == Thing::Crate);
            seen.push((by, thing, jump, asked.first().copied()));
            wanted.push((by, thing, jump, Some((in_it, front))));
        }
    }
    assert_eq!(
        seen, wanted,
        "(what moves the ships, the thing, the ticks of one jump of the clock, the first realm that it asks for, and when)"
    );
}

/// ★ G-FLIES-THROUGH (the owner's answer of 2026-08-27, "the test reads the LINE"; rule 7), two shard kinds: a player, a crate
/// or a small hull comes toward a ship of 100 m that flies at 7.5 km/s, and flies through it at 4 km/s, 200 m in a tick. At
/// the end of one tick it is 50 m before the ship's hull, at the end of the next one 50 m behind it. Or System 7's clock goes
/// on by five ticks at once there. Required: System 7 asks for the ship in the tick of that line, and for nothing else. A
/// thing that flies past 10 m beside the ship asks for nothing.
///
/// ★ G-ABOARD-AGAIN (F8-16c, rule B-13): the same for a ship that its own engine moves, 10 km from where it came in. PREDICTED on
/// the text before that rule: FAILS: nobody asks for the ship.
///
/// PREDICTED: PASSES. (WRITTEN after two controls that had no red gate: with no line at all each older gate of the scan was
/// green, because in each one the thing ends its tick inside the realm.)
///
/// **Example.** A crate that a pilot dropped flies through a freighter's deck within one tick. System 7 sees it in the
/// freighter, so nothing must fly slowly to be seen.
#[test]
fn g_flies_through_a_realm_that_a_thing_crosses_in_one_tick_is_asked_for() {
    let [ship, _] = two_ships();
    let mut seen = Vec::new();
    let mut wanted = Vec::new();
    for (kind, by) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| MOVED_BY.map(|by| (kind, by)))
    {
        for (thing, jump, beside_m) in [Thing::Player, Thing::Crate, Thing::Hull]
            .into_iter()
            .flat_map(|it| [(it, 1, 0.0), (it, 5, 0.0), (it, 1, SHIP_HALF_M + 10.0)])
        {
            let mut rig = ships_fly(kind, by, [(ship, 0.0)]);
            // (At the tick F + 7 it is 300 m before the ship's centre, at F + 8 100 m before it, at F + 9 100 m behind it.)
            let ahead_m = SHIPS_MPS * super::long_gap::secs(F) + 1_700.0;
            let start = DVec3::new(beside_m, 0.0, ahead_m);
            let mut record = StampedPose::at_rest(config().frame, start, UniverseTick(F));
            record.vel = DVec3::Z * (SHIPS_MPS - 4_000.0);
            let ways = (F, F + 4);
            let sent = says_as_it_lands(&mut rig, thing, config().realm, record, ways);
            let mut asked: Vec<(u64, RealmId)> =
                asks(&sent).into_iter().map(|to| (4, to)).collect();
            let mut k = 4;
            for by in [1, 1, 1, jump, 1, 1, 1, 1] {
                k += by;
                let sent = goes(&mut rig, by, F + k, vec![]);
                asked.extend(asks(&sent).into_iter().map(|to| (k, to)));
            }
            // (Tick by tick the line that goes through the ship ends at F + 9, with the jump at F + 12. A crate is read one
            // tick behind.)
            let through = if jump == 1 { 9 } else { 12 } + u64::from(thing == Thing::Crate);
            seen.push((by, thing, jump, beside_m, asked));
            wanted.push((
                by,
                thing,
                jump,
                beside_m,
                Vec::from_iter((beside_m == 0.0).then_some((through, ship))),
            ));
        }
    }
    assert_eq!(
        seen, wanted,
        "(what moves the ship, the thing, the ticks of one jump of the clock, metres beside the ship's middle, (when it asks, \
         for what))"
    );
}
