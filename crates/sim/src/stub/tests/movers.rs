//! ★ F8-16c's GATES OF THE CHILDREN THAT MOVE (rule B-13; rulings PH42, PH55 and PH83; the step 1 plan's §3.125; every gate and
//! every tolerance written before its run).
//!
//! A realm finds a child that stands where it authored the child, and a child that moves where it wrote the child in the
//! placements of the tick. It does not matter whether an orbit moves the child or its own engine.
//!
//! **Example.** A pilot flies a freighter 10 km through System 7 and stops. A player floats into its hangar, and the freighter
//! takes them. Before, System 7 looked for the freighter where it had come in, 10 km away, so nobody could ever board it.

use super::long_gap::{F, Thing, says_as_it_lands, secs, system_rig_with, the_hull, tick_to};
use super::loose::debris;
use super::one_time::{THINGS, asks, goes};
use super::scan_line::{MOVED_BY, MovedBy, SHIP_HALF_M, SHIPS_MPS, a_ship, ships_fly, two_ships};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::movers::Movers;
use vd_core::geometry::{Asked, Boundary, ContainmentBand};
use vd_core::placement::PlacementBook;
use vd_core::pose::Tier;
use vd_wire::intershard::GENESIS_STAY;

/// The motion of a ship that flies along Z with its centre `ahead_m` metres before the place of the ships of [`ships_fly`] at the
/// tick `at`.
fn flies(ahead_m: f64, at: u64) -> AuthoredMotion {
    AuthoredMotion::new(
        LatticePos::from_metres(DVec3::Z * (SHIPS_MPS * secs(at) + ahead_m), Tier::Fine),
        DVec3::Z * SHIPS_MPS,
        glam::DQuat::IDENTITY,
        DVec3::ZERO,
        Tier::Fine,
    )
}

/// The two counters of these gates: how often a ship's realm was asked about, and how many indexes of the moving children the
/// scan made.
fn counts(rig: &Rig) -> [u64; 2] {
    let stats = rig.world.resource::<StubStats>();
    [
        stats.containment_ship_asked,
        stats.containment_mover_indexes,
    ]
}

/// ★ G-READ-LONG-AGO (rule B-13 (a)), two shard kinds, a ship on an orbit and one that its engine moves: six crates fly through
/// one ship of 100 m at 4 km/s, and the scan read the first one 1 tick ago, the last one 6 ticks ago (they waited for their
/// ground, or a pin held them). Required: in one scan each of the six asks for the ship, and the scan made one index of the
/// moving children for each of the six ticks.
///
/// PREDICTED on the text before: FAILS for the ship that its engine moves (nobody asks), and at the count of the indexes.
///
/// **Example.** Six crates fall beside a freighter that lands, and the fine ground under each one comes at another moment. Each
/// one that is in the freighter's hangar goes with the freighter.
#[test]
fn g_read_long_ago_each_thing_is_asked_about_from_where_it_was_read_last() {
    const CRATES: u32 = 6;
    let [ship, _] = two_ships();
    let mut seen = Vec::new();
    for (kind, by) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| MOVED_BY.map(|by| (kind, by)))
    {
        let mut rig = ships_fly(kind, by, [(ship, 0.0)]);
        (F - 2..=F).for_each(|t| drop(tick_to(&mut rig, t, vec![])));
        // (Beside the ship each crate goes back by 200 m in a tick. At the tick F it is 100 m behind the ship's centre.)
        let behind = DVec3::Z * (SHIPS_MPS * secs(F) - 100.0);
        let mut pose = StampedPose::at_rest(config().frame, behind, UniverseTick(F));
        pose.vel = DVec3::Z * (SHIPS_MPS - 4_000.0);
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        for ago in 1..=CRATES {
            let was = pose.vel * -(f64::from(ago) * config().tick_dt_s);
            let crate_ = Transient {
                pose,
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: UniverseTick(F - u64::from(ago)),
                prev_offset: pose.pos.translated(was, Tier::Fine),
                stay: GENESIS_STAY,
            };
            let _ = owned.0.insert(debris(ago), crate_);
        }
        let [_, before] = counts(&rig);
        let asked = asks(&tick_to(&mut rig, F + 1, vec![]));
        let [_, after] = counts(&rig);
        seen.push((by, asked, after - before));
    }
    let wanted = MOVED_BY.map(|by| (by, vec![ship; CRATES as usize], u64::from(CRATES)));
    assert_eq!(
        seen,
        [wanted.clone(), wanted].concat(),
        "(who moves the ship, what the crates ask for in one scan, the indexes that the scan made)"
    );
}

/// ★ G-CAME-NOW (rule B-13 (a)), two shard kinds: a player, a crate or a small hull floats in System 7, and in one tick a ship of
/// 100 m comes in round it. The placements of the tick before do not name the ship. Required: the thing asks for the ship at the
/// first reading in which the placements name it (the crate one tick later: the scan reads it at its own stamp).
///
/// (The roster names a place 10 km from there, so the gate reads the moving children's index alone.)
///
/// PREDICTED on the text before: FAILS: nobody asks.
///
/// **Example.** A freighter comes out of the galaxy into System 7, right round a player who floats at the edge. The freighter
/// takes the player at once.
#[test]
fn g_came_now_a_ship_that_comes_in_round_a_thing_takes_it() {
    const COMES: u64 = 10;
    let [ship, _] = two_ships();
    let mut seen = Vec::new();
    let mut wanted = Vec::new();
    for (kind, thing) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| THINGS.map(|thing| (kind, thing)))
    {
        let mut rig = ships_fly(kind, MovedBy::ItsEngine, []);
        let start = DVec3::Z * (SHIPS_MPS * secs(F));
        let mut record = StampedPose::at_rest(config().frame, start, UniverseTick(F));
        record.vel = DVec3::Z * SHIPS_MPS;
        let sent = says_as_it_lands(&mut rig, thing, config().realm, record, (F, F + 4));
        let mut asked: Vec<(u64, RealmId)> = asks(&sent).into_iter().map(|to| (4, to)).collect();
        for k in 5..COMES + 5 {
            let sent = goes(&mut rig, 1, F + k, vec![]);
            asked.extend(asks(&sent).into_iter().map(|to| (k, to)));
            if k == COMES {
                let far = DVec3::Z * (SHIPS_MPS * secs(F) - 10_000.0);
                let mut regions = rig.world.resource_mut::<RealmRegions>();
                regions.adopt_child(a_ship(ship, far, SHIP_HALF_M));
                let mut book = rig.world.resource_mut::<MovingChildren>();
                book.adopt(ship, flies(0.0, F + k), UniverseTick(F + k));
            }
        }
        seen.push((thing, asked.first().copied()));
        let first = COMES + 1 + u64::from(thing == Thing::Crate);
        wanted.push((thing, Some((first, ship))));
    }
    assert_eq!(seen, wanted, "(the thing, (when it asks first, for what))");
}

/// ★ G-SWARM (rule B-13 (a); SL9), two shard kinds: 400 ships fly in a row, 1 km from each other, and a player flies with them,
/// 450 m from the nearest. Required: in ten ticks the scan asks about no ship for the player, and it makes one index a tick.
///
/// PREDICTED on the text before: FAILS at the count of the indexes alone. (It stands for the text to come: a scan that asks about
/// each ship for each player counts 4 000.)
///
/// **Example.** A thousand players fly beside a fleet of 400 ships. Each player asks about the one ship that they come near, and
/// not about 400.
#[test]
fn g_swarm_a_player_beside_a_fleet_is_asked_about_no_ship() {
    let fleet: [(RealmId, f64); 400] = std::array::from_fn(|n| {
        let ship = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 9, n as u32));
        (ship, (n as f64 - 200.0) * 1_000.0 + 500.0)
    });
    let mut seen = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let mut rig = ships_fly(kind, MovedBy::ItsEngine, fleet);
        let start = DVec3::Z * (SHIPS_MPS * secs(F));
        let mut record = StampedPose::at_rest(config().frame, start, UniverseTick(F));
        record.vel = DVec3::Z * SHIPS_MPS;
        let ways = (F, F + 4);
        let _ = says_as_it_lands(&mut rig, Thing::Player, config().realm, record, ways);
        let before = counts(&rig);
        (5..15).for_each(|k| drop(goes(&mut rig, 1, F + k, vec![])));
        let after = counts(&rig);
        seen.push([after[0] - before[0], after[1] - before[1]]);
    }
    assert_eq!(
        seen,
        [[0, 10]; 2],
        "(ships asked about in ten ticks, indexes made)"
    );
}

/// ★ G-FITS (rule B-13 (b)), two shard kinds: two ships meet in System 7. The first one flies at 75 m/s toward the second one,
/// which stands, and is 200 m from it. System 7 leads each of them by 2.85 s, so each one's centre is led into the other one's
/// realm. Both came in near that place, so the text before looks for them in the right place. Required: two ships of one size ask
/// for nothing; the smaller one of two asks to go into the bigger one, and the bigger one asks for nothing.
///
/// PREDICTED on the text before: FAILS in each case: each ship asks to go into the other one.
///
/// **Example.** Two freighters pass each other in System 7. Before, each one's realm was given to the other one: System 7 let go of
/// both, each freighter was a child of the other one, and nobody held either of them. Both crews were lost.
#[test]
fn g_fits_two_ships_that_meet_do_not_go_into_each_other() {
    let [first, second] = two_ships();
    let halves = [
        (50.0, 50.0, vec![]),
        (20.0, 50.0, vec![(first, second)]),
        (50.0, 20.0, vec![(second, first)]),
    ];
    let mut seen = Vec::new();
    let mut wanted = Vec::new();
    for (kind, (half_m, other_half_m, asks_for)) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| halves.clone().map(|half| (kind, half)))
    {
        let leads = StubConfig {
            request_ttl_ticks: 57,
            ..config()
        };
        let mut rig = system_rig_with(kind, leads);
        let own = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
        let ships = [
            a_ship(first, DVec3::Z * 10.0, half_m),
            a_ship(second, DVec3::ZERO, other_half_m),
        ];
        *rig.world.resource_mut::<RealmRegions>() =
            RealmRegions::new([root_region(), own].into_iter().chain(ships).collect())
                .with_own_realm(config().realm);
        for (ship, z_m, mps) in [(first, -200.0, 75.0), (second, 0.0, 0.0)] {
            let motion = AuthoredMotion::new(
                LatticePos::from_metres(DVec3::Z * z_m, Tier::Fine),
                DVec3::Z * mps,
                glam::DQuat::IDENTITY,
                DVec3::ZERO,
                Tier::Fine,
            );
            let mut book = rig.world.resource_mut::<MovingChildren>();
            book.adopt(ship, motion, UniverseTick(F - 1));
            let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
            let _ = leases.0.insert(ship, Fence(3));
        }
        let sent = tick_to(&mut rig, F, vec![]);
        let asked = to_orch(&sent).into_iter().filter_map(|flow| match flow {
            InterShardFlow::ExteriorCrossingRequest(asks) => Some((asks.subject, asks.to_realm)),
            _ => None,
        });
        seen.push((half_m, other_half_m, asked.collect::<Vec<_>>()));
        let key = |ship| DirectoryKey::exterior_of(ship).expect("a ship has its own key");
        let asks_for = asks_for.into_iter().map(|(ship, to)| (key(ship), to));
        wanted.push((half_m, other_half_m, asks_for.collect()));
    }
    assert_eq!(
        seen, wanted,
        "(half the first ship, half the second one, metres; (who asks, to go into what))"
    );
}

/// The kinds of case that [`g_movers_finds_whatever_a_moving_child_can_touch`] counts.
#[derive(Debug, Default, PartialEq, Eq)]
struct Cases {
    /// The two ways come within the child's ball, and the child was not found: must stay 0, as each count of this kind.
    missed_on_the_way: u64,
    missed_by_the_verdict: u64,
    missed_where_it_is_in_the_ball: u64,
    found_far_away: u64,
    /// How many draws each claim stood on.
    on_the_way: u64,
    held_beside_a_child_that_goes_straight: u64,
    in_the_ball_of_a_child_that_turns: u64,
    far_away: u64,
}

/// ★ G-MOVERS (rule B-13 (a); written before its run): 60 000 drawn children, each a ball or a box of 2 m to 200 m, that go up to 10 km
/// between two pages of placements one to five ticks apart, and turn at up to 1 rad/s or not at all; and one thing with each, that comes
/// near the child at some part of the way, at up to 10 km/s beside it; in half of the draws the thing also goes round with the child, as
/// a shuttle that keeps its place before a hangar's door does. The question leads both by nought or by 2.85 s. Required:
/// (1) where the two straight ways come within the child's ball the child is found; (2) beside a child that does not turn, whatever
/// the verdict holds, on the way or at its end, is found; (3) beside a child that turns, whatever the verdict holds now and is in the
/// child's ball now is found; (4) a thing that stays farther from the child's whole way than its ball and that way is not found. Each
/// claim leaves out 1 mm at its edge, for the rounding of the places.
///
/// PREDICTED: PASSES, with at least 1 000 draws for each claim.
///
/// **Example.** A shuttle passes a freighter at 10 km/s, 500 m in a tick, right through its hangar. The freighter flies at 7 km/s and
/// turns. System 7 asks about the freighter in that tick.
#[test]
fn g_movers_finds_whatever_a_moving_child_can_touch() {
    const EDGE_M: f64 = 1.0e-3;
    let child = OTHER_REALM;
    let own = config().frame;
    let mut rng = vd_core::rng::SplitMix64::new(0x0051_9b13);
    let mut unit = || (rng.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
    let mut cases = Cases::default();
    for _ in 0..60_000 {
        let mut signed = |most: f64| (unit() * 2.0 - 1.0) * most;
        let mut drawn = |most| DVec3::new(signed(most), signed(most), signed(most));
        // The child: where it is, its way, its turn; the thing: where it is beside the child at a part of the way, and how fast
        // beside it.
        let (at, way, spin, beside, fast) = (
            drawn(1.0e6),
            drawn(5_000.0),
            drawn(0.55),
            drawn(200.0),
            drawn(5_000.0),
        );
        let half = (drawn(99.0) + 101.0).abs();
        let facing = glam::DQuat::from_scaled_axis(drawn(1.8));
        let (part, ticks) = (unit(), 1 + (unit() * 5.0) as u64);
        let is_a_ball = unit() < 0.5;
        let spin = if unit() < 0.5 { DVec3::ZERO } else { spin };
        let lead_s = if unit() < 0.5 { 0.0 } else { 2.85 };
        let slow = if unit() < 0.5 { 1.0 } else { 0.002 };
        let far = if unit() < 0.2 { 40.0 } else { 1.0 };
        let way = if unit() < 0.5 { way } else { way * 0.01 };
        let goes_round = f64::from(u8::from(unit() < 0.5));

        let lasts_s = ticks as f64 * config().tick_dt_s;
        let vel = way / lasts_s;
        // The thing's speed beside the child's middle, in the realm's axes.
        let passes = fast * slow + spin.cross(beside * far) * goes_round;
        let goes = vel + passes;
        let pages = [(F, 0.0), (F + ticks, lasts_s)].map(|(tick, s)| {
            let row = FramePlacement {
                orientation: vd_core::kinematics::turned(facing, spin, s),
                angular_velocity: spin,
                ..FramePlacement::moving(at + vel * s, vel)
            };
            PlacementBook::new(own, UniverseTick(tick), vec![(frame_of(child), row)])
        });
        let poses = [(F, 0.0), (F + ticks, lasts_s)].map(|(tick, s)| {
            let place = at + vel * (part * lasts_s) + beside * far + goes * (s - part * lasts_s);
            let mut pose = StampedPose::at_rest(own, place, UniverseTick(tick));
            pose.vel = goes;
            pose
        });
        let shape = if is_a_ball {
            Boundary::Shell { r: half.x }
        } else {
            Boundary::Aabb { half }
        };
        let region = RealmRegion {
            shape,
            band: ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0)
                .expect("a door's band"),
            ..region(child, Some(OWN_REALM), DVec3::ZERO, half.x)
        };
        let regions = RealmRegions::new(vec![root_region(), own_region(), region])
            .with_moving_children(BTreeMap::from([(child, still_here())]))
            .with_own_realm(OWN_REALM);
        let driven = MovingChildren::default();
        let asked = Asked {
            now: (poses[1], &pages[1]),
            before: Some((poses[0], &pages[0])),
            lead_s,
        };
        let now = asked.now_in(own).expect("the realm's own frame").pos;
        let from = asked.before_in(own).map_or(now, |was| was.pos);
        let (mut found, mut stats) = (Vec::new(), StubStats::default());
        Movers::new(&regions, &driven).beside(
            &asked,
            (from, now),
            Tier::Fine,
            &mut found,
            &mut stats,
        );
        let is_found = found == [child];

        // The thing beside the child on their two straight ways, each led by its own speed.
        let ball = shape.circumscribed_extent() + region.band.outset();
        let first = poses[0].pos.delta_m(LatticePos::ORIGIN, Tier::Fine) - at + passes * lead_s;
        let along = passes * lasts_s;
        let nearest = (-first.dot(along) / along.length_squared()).clamp(0.0, 1.0);
        let least = (first + along * nearest).length();
        let holds = |asked: &Asked<'_>| {
            let verdict = vd_core::geometry::region_verdict(asked, &region, false);
            verdict.expect("both pages name the child").member
        };
        let turns = spin != DVec3::ZERO;
        let point = Asked {
            before: None,
            ..asked
        };
        let beside_now = poses[1].pos.delta_m(LatticePos::ORIGIN, Tier::Fine) - at - way;
        let on_the_way = least <= ball - EDGE_M;
        let straight = !turns & holds(&asked);
        let in_the_ball = turns & holds(&point) & (beside_now.length() <= ball - EDGE_M);
        let far_away = least > ball * (1.0 + spin.length() * lead_s) + 1.5 * way.length() + EDGE_M;
        cases.on_the_way += u64::from(on_the_way);
        cases.held_beside_a_child_that_goes_straight += u64::from(straight);
        cases.in_the_ball_of_a_child_that_turns += u64::from(in_the_ball);
        cases.far_away += u64::from(far_away);
        cases.missed_on_the_way += u64::from(on_the_way & !is_found);
        cases.missed_by_the_verdict += u64::from(straight & !is_found);
        cases.missed_where_it_is_in_the_ball += u64::from(in_the_ball & !is_found);
        cases.found_far_away += u64::from(far_away & is_found);
    }
    eprintln!("G-MOVERS READING: {cases:?}");
    let wrong = [
        cases.missed_on_the_way,
        cases.missed_by_the_verdict,
        cases.missed_where_it_is_in_the_ball,
        cases.found_far_away,
    ];
    let stood_on = [
        cases.on_the_way,
        cases.held_beside_a_child_that_goes_straight,
        cases.in_the_ball_of_a_child_that_turns,
        cases.far_away,
    ];
    let enough = stood_on.map(|draws| draws >= 1_000);
    assert_eq!((wrong, enough), ([0; 4], [true; 4]), "{cases:?}");
}

/// A motion that nobody runs: the roster needs a name for a child on an orbit, and the pages of the gate above are written by hand.
fn still_here() -> MotionFn {
    MotionFn(std::sync::Arc::new(|_| FramePlacement::identity()))
}

/// ★ G-DOOR-TURNS (rule B-13 (a); written after a control that had no red gate), two shard kinds, a carrier on an orbit and one that
/// its engine moves: a carrier of 400 m by 100 m by 100 m turns at 0.6 rad/s. A shuttle goes round with it, 10 m before the door in its
/// side and 150 m from its middle, and it flies toward the door at 5 m/s. In the carrier's axes the shuttle comes nearer to the door, and
/// 2.85 s ahead it is through it. In System 7's axes the shuttle goes at 97 m/s along a circle, so its straight way of 2.85 s ends 306 m
/// from the carrier's middle, and the carrier's farthest corner is 213 m from there. Required: the shuttle asks to go into the
/// carrier, and the carrier asks for nothing.
///
/// PREDICTED: PASSES. On the text before the rule it FAILS for the carrier that its engine moves. Where the ball of a child that turns
/// is no larger it FAILS for both.
///
/// **Example.** A big ship turns, because its pilot rests on the stick. A second pilot holds a shuttle still before the hangar's door,
/// so the shuttle goes round with the big ship, and then it flies in.
#[test]
fn g_door_turns_a_shuttle_goes_round_with_the_carrier_and_flies_in() {
    let [carrier, shuttle] = two_ships();
    let spin = DVec3::Y * 0.6;
    let beside = DVec3::new(150.0, 0.0, -60.0);
    let passes = spin.cross(beside) + DVec3::Z * 5.0;
    let mut seen = Vec::new();
    for (kind, by) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| MOVED_BY.map(|by| (kind, by)))
    {
        let leads = StubConfig {
            request_ttl_ticks: 57,
            ..config()
        };
        let mut rig = system_rig_with(kind, leads);
        // The carrier at so many seconds behind the tick F - 1.
        let turned =
            move |since_s: f64| vd_core::kinematics::turned(glam::DQuat::IDENTITY, spin, since_s);
        let way = DVec3::Z * SHIPS_MPS;
        let orbit = MotionFn(std::sync::Arc::new(move |at_s: f64| FramePlacement {
            orientation: turned(at_s - secs(F - 1)),
            angular_velocity: spin,
            ..FramePlacement::moving(way * at_s, way)
        }));
        let orbits = (by == MovedBy::AnOrbit).then_some((carrier, orbit));
        let came_in = way * secs(F) - DVec3::Z * 10_000.0;
        let big = RealmRegion {
            shape: Boundary::Aabb {
                half: DVec3::new(200.0, 50.0, 50.0),
            },
            ..a_ship(carrier, came_in, 200.0)
        };
        let own = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
        let small = a_ship(shuttle, came_in, 5.0);
        *rig.world.resource_mut::<RealmRegions>() =
            RealmRegions::new(vec![root_region(), own, big, small])
                .with_moving_children(orbits.into_iter().collect())
                .with_own_realm(config().realm);
        let hulls = [
            (carrier, DVec3::ZERO, DVec3::ZERO, spin),
            (shuttle, beside, passes, DVec3::ZERO),
        ];
        let steps_it = |ship| (ship == shuttle) | (by == MovedBy::ItsEngine);
        for (ship, beside, passes, spin) in hulls.into_iter().filter(|hull| steps_it(hull.0)) {
            let place = LatticePos::from_metres(way * secs(F - 1) + beside, Tier::Fine);
            let axes = glam::DQuat::IDENTITY;
            let motion = AuthoredMotion::new(place, way + passes, axes, spin, Tier::Fine);
            let mut book = rig.world.resource_mut::<MovingChildren>();
            book.adopt(ship, motion, UniverseTick(F - 1));
            let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
            let _ = leases.0.insert(ship, Fence(3));
        }
        let sent = tick_to(&mut rig, F, vec![]);
        let asked = to_orch(&sent).into_iter().filter_map(|flow| match flow {
            InterShardFlow::ExteriorCrossingRequest(asks) => Some((asks.subject, asks.to_realm)),
            _ => None,
        });
        seen.push((by, asked.collect::<Vec<_>>()));
    }
    let shuttles = DirectoryKey::exterior_of(shuttle).expect("a ship has its own key");
    let one = MOVED_BY.map(|by| (by, vec![(shuttles, carrier)]));
    assert_eq!(
        seen,
        [one.clone(), one].concat(),
        "(what moves the carrier, (who asks, to go into what))"
    );
}

/// ★ G-FITS 2 (rule B-13 (b); written after a control that had no red gate), two shard kinds: a ship of 100 m stands in a realm whose
/// shell is 30 m, so it does not fit in. Somebody built it there. Required: while it stands there nobody asks for it; when it flies out,
/// the realm asks for the realm round it, once.
///
/// PREDICTED: PASSES. Where the rule is read for a ship that is in already, it FAILS: the ship is asked out at once.
///
/// **Example.** A player builds a freighter in a hall that is too small for it, so its bow sticks out of the door. The freighter stays a
/// thing of the hall until it flies away.
#[test]
fn g_fits_2_a_ship_that_is_in_a_realm_that_is_too_small_for_it_stays_there() {
    let ship = RealmId::Ship(the_hull());
    let mut seen = Vec::new();
    for (kind, mps) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| [(kind, 0.0), (kind, 40.0)])
    {
        let mut rig = system_rig_with(kind, config());
        let hall = RealmRegion {
            shape: Boundary::Shell { r: 30.0 },
            ..a_ship(OWN_REALM, DVec3::ZERO, 30.0)
        };
        let hall = RealmRegion {
            parent: Some(ROOT_REALM),
            ..hall
        };
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
            root_region(),
            hall,
            a_ship(ship, DVec3::ZERO, SHIP_HALF_M),
        ])
        .with_own_realm(OWN_REALM);
        let motion = AuthoredMotion::new(
            LatticePos::ORIGIN,
            DVec3::Z * mps,
            glam::DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        );
        let mut book = rig.world.resource_mut::<MovingChildren>();
        book.adopt(ship, motion, UniverseTick(F - 1));
        let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
        let _ = leases.0.insert(ship, Fence(3));
        // 40 m/s for 20 ticks: 40 m, and the hall's edge stands at 31 m.
        let asked = (F..F + 20).flat_map(|t| asks(&tick_to(&mut rig, t, vec![])));
        seen.push((mps, asked.collect::<Vec<_>>()));
    }
    let one = [(0.0, vec![]), (40.0, vec![ROOT_REALM])];
    assert_eq!(
        seen,
        [one.clone(), one].concat(),
        "(the ship's speed, m/s; what the realm asks for)"
    );
}

/// ★ G-STARTS-AGAIN 4 (rule B-14 (1)), two shard kinds: a realm starts from its file with a ship that stands 500 m outside of it, as
/// a ship that came in at 175 m/s left its row. The realm holds its own lease and the ship's. Required: when the ship says what it is,
/// the realm asks for the realm round it to take the ship; while the ship says nothing, nobody asks (a stated limit: no pass reads a
/// ship that nobody is aboard).
///
/// PREDICTED: PASSES (it states what the realm that starts does with such a ship; the fence that stopped the start is not in this rig).
///
/// **Example.** System 7's computer starts again, and a ship of its file stands 500 m outside of its shell. Its pilot logs in, and
/// System 7 gives the ship to the galaxy.
#[test]
fn g_starts_again_4_a_ship_outside_of_its_realm_goes_to_the_realm_round_it() {
    let ship = RealmId::Ship(the_hull());
    let mut seen = Vec::new();
    for (kind, speaks) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| [(kind, false), (kind, true)])
    {
        let mut rig = Rig::with_config_and_kind(config(), kind);
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
            root_region(),
            region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1_000.0),
            region(ship, Some(OWN_REALM), DVec3::X * 1_500.0, 20.0),
        ])
        .with_own_realm(OWN_REALM);
        rig.grant_realm();
        let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
        let _ = leases.0.insert(ship, Fence(3));
        let mut says = rig
            .world
            .resource_mut::<crate::stub::realm_head::ChildRealmNodes>();
        let _ = says.0.insert(ship, NodeId(77));
        let words = super::child_says::facts_of(ship, NodeId(77));
        let mut asked = Vec::new();
        for t in 0..4_u64 {
            rig.set_local_tick(2 + t);
            let inbound = Vec::from_iter((speaks & (t == 1)).then(|| words.clone()));
            asked.extend(asks(&rig.tick(inbound)));
        }
        asked.dedup();
        seen.push((speaks, asked));
    }
    let one = [(false, vec![]), (true, vec![ROOT_REALM])];
    assert_eq!(
        seen,
        [one.clone(), one].concat(),
        "(the ship says what it is, what the realm asks for)"
    );
}
