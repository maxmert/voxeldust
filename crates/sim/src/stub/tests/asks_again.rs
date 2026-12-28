//! ★ G-ASKS-AGAIN (F8-16c, rule C-1; rulings PH55 and PH83; the step 1 plan's §3.126; D-PHYS-1 (uuuuuuuuuuuuu); the gate and its
//! prediction were written before its run): THE END OF A REQUEST WAKES A SHIP THAT RESTS.
//!
//! WHY. A shuttle lands in the hangar of a carrier that stands on a planet, and the carrier's computer is down. The planet's
//! computer asks for the hand-over some times, and then it gives the request up. The scan of the edges reads no ship at rest, so
//! nobody asked again: the carrier's computer came back, the carrier took off, and the shuttle stayed on the ground.
//!
//! THE RIG. The home planet's realm through the shard's own schedule (`loose::LooseRig`), with a carrier of 240 m that stands on the
//! plain and a shuttle of 6 m. Nobody answers any request.

use super::loose::{GRANT_TICK, LooseRig, parked_hull};
use super::rest::HOME_LEVEL_M;
use super::scan_line::a_ship;
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::containment::RequestInFlight;
use vd_core::pose::Tier;

/// How far the carrier and the shuttle reach from their middle on each axis, metres.
const CARRIER_HALF_M: f64 = 120.0;
const SHUTTLE_HALF_M: f64 = 3.0;

/// For how many ticks a request lives before it is said again, and how often it is said again before it is given up.
const LIFE: u32 = 40;
const BUDGET: u32 = 1;

fn carrier() -> RealmId {
    parked_hull(9)
}

fn shuttle() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 7, 77)
}

/// The middle of a ship that stands on the plain and reaches `half_m`, `x_m` beside the carrier's middle.
fn stands_at(x_m: f64, half_m: f64) -> DVec3 {
    let height_m = half_m + crate::stub::stand::STAND_CLEARANCE_M;
    DVec3::new(x_m, HOME_LEVEL_M, 0.0).normalize() * (HOME_LEVEL_M + height_m)
}

/// The home planet's realm on a shard of `kind`: the carrier stands on the plain, and the shuttle stands `x_m` beside the carrier's
/// middle, awake since the grant.
fn lands(kind: NodeKind, x_m: f64) -> LooseRig {
    let (small, big) = (RealmId::Ship(shuttle()), carrier());
    let there = stands_at(x_m, SHUTTLE_HALF_M);
    let regions = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 2.0 * HOME_LEVEL_M),
        a_ship(big, stands_at(0.0, CARRIER_HALF_M), CARRIER_HALF_M),
        a_ship(small, there, SHUTTLE_HALF_M),
    ]);
    let mut rig = LooseRig::home_with(kind, regions.with_own_realm(OWN_REALM));
    let world = &mut rig.rig.world;
    {
        let mut config = world.resource_mut::<StubConfig>();
        (config.request_ttl_ticks, config.crossing_redrive_budget) = (LIFE, BUDGET);
    }
    let mut leases = world.resource_mut::<crate::stub::realm_head::ExteriorAuthority>();
    leases.0.insert(small, Fence(1));
    let place = LatticePos::from_metres(there, Tier::Fine);
    let stands = AuthoredMotion::new(place, DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, Tier::Fine);
    let mut hulls = world.resource_mut::<MovingChildren>();
    hulls.adopt(small, stands, UniverseTick(GRANT_TICK));
    rig
}

/// What a run of `lands` shows: each request of the shuttle as (ticks behind the grant, its number), in how many of the ticks from
/// its first rest on the shuttle is awake, and how far it moved in them at most, metres.
#[derive(Debug, PartialEq)]
struct Shown {
    asks: Vec<(u64, u32)>,
    awake: u64,
    moved_m: f64,
}

/// The orchestrator's word that ends the shuttle's request, if one stands.
fn the_end(rig: &LooseRig) -> Option<Inbound> {
    let world = &rig.rig.world;
    let stands = world.resource::<RequestInFlight>().0.get(&shuttle());
    stands.map(|transfer| {
        let end = CrossingAborted {
            subject: DirectoryKey::Ship(shuttle()),
            transfer: *transfer,
        };
        wire_msg(ORCH, MsgClass::Saga, &InterShardFlow::CrossingAborted(end))
    })
}

/// `ticks` ticks of the realm with the shuttle `x_m` beside the carrier's middle. In the tick `ends` behind the grant the
/// orchestrator ends the request that stands.
fn runs(kind: NodeKind, x_m: f64, ends: Option<u64>, ticks: u64) -> Shown {
    let mut rig = lands(kind, x_m);
    let (mut asks, mut first_rest, mut awake, mut moved_m) = (Vec::new(), None, 0, 0.0_f64);
    for k in 1..=ticks {
        let end = the_end(&rig).filter(|_| ends == Some(k));
        let sent = rig.tick_with(GRANT_TICK + k, end.into_iter().collect());
        asks.extend(flows_to(&sent, ORCH).into_iter().filter_map(|flow| {
            let InterShardFlow::ExteriorCrossingRequest(asked) = flow else {
                return None;
            };
            assert_eq!(asked.to_realm, carrier());
            Some((k, asked.attempt))
        }));
        let hulls = rig.rig.world.resource::<MovingChildren>();
        let motion = hulls.motion_of(RealmId::Ship(shuttle()));
        let at = motion.expect("the realm holds the shuttle").metres();
        let rests = hulls.rests(RealmId::Ship(shuttle()));
        first_rest = first_rest.or(rests.then_some(at));
        awake += u64::from(first_rest.is_some() & !rests);
        moved_m = first_rest.map_or(0.0, |place| moved_m.max(at.distance(place)));
    }
    assert!(first_rest.is_some(), "the shuttle came to rest");
    Shown {
        asks,
        awake,
        moved_m,
    }
}

/// ★ G-ASKS-AGAIN, on two shard kinds. A shuttle stands inside a carrier whose computer is down, and it comes to rest there after
/// one second (50 ticks). A request lives 40 ticks, and it is said once more before it is given up.
/// 1. Behind the end of each request the shuttle asks again, under the next number, five ticks later (the dwell of a request that was
///    given up).
/// 2. The orchestrator ends the request while the shuttle rests: the shuttle asks again in that very tick.
/// 3. A shuttle that stands beside the carrier asks nothing and rests on.
/// 4. The shuttle stays within a micrometre of its place, awake and at rest.
///
/// **Example.** The pilot of a shuttle lands in the hangar and walks away. Twenty seconds later the carrier's computer is back, and
/// the shuttle is the carrier's before the carrier takes off.
///
/// PREDICTED before the build: FAILS at 1 (no request behind the first end) and at 2 (none behind the orchestrator's end).
#[test]
fn g_asks_again_a_ship_at_rest_in_another_one_asks_until_it_is_taken() {
    let ends = [system_kind(), planet_kind()].map(|kind| {
        let given_up = runs(kind, 20.0, None, 230);
        assert_eq!(
            given_up.asks,
            [(1, 0), (41, 0), (86, 1), (126, 1), (171, 2), (211, 2)],
            "{kind:?}: given up"
        );
        let ended = runs(kind, 20.0, Some(60), 110);
        assert_eq!(
            ended.asks,
            [(1, 0), (41, 0), (60, 1), (100, 1)],
            "{kind:?}: ended by the orchestrator"
        );
        let beside = runs(kind, 300.0, None, 230);
        assert_eq!(
            (&beside.asks, beside.awake),
            (&vec![], 0),
            "{kind:?}: beside the carrier"
        );
        for run in [&given_up, &ended, &beside] {
            assert!(run.moved_m <= 1.0e-6, "{kind:?}: {} m", run.moved_m);
        }
        [given_up, ended, beside]
    });
    assert_eq!(ends[0], ends[1], "G-IDENTICAL");
}

/// ★ G-ASKS-AGAIN 2, on two shard kinds. The shuttle rests in the carrier, and at tick 65 the ground under both is made again, 2 m
/// higher. While the ground carries the shuttle up, the orchestrator ends its request, at tick 70. Required: the shuttle goes up and
/// stands as in a run in which nothing ends its request, bit for bit, for 200 ticks: the end wakes nobody who is awake.
///
/// PREDICTED before the build: PASSES, and after it too (a guard).
#[test]
fn g_asks_again_2_the_end_of_a_request_does_not_stop_a_ship_that_its_ground_carries() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [(); 2].map(|()| lands(kind, 20.0));
        let mut highest_m = 0.0_f64;
        for k in 1..=265 {
            let places = [0, 1].map(|is_ended| {
                let rig = &mut rigs[is_ended];
                let patch = super::rest::Ball::patch(DVec3::Y);
                let rises = [patch].into_iter().filter(|_| k == 65);
                rises.for_each(|patch| rig.ball.drop_patch(patch, -2.0));
                let end = the_end(rig).filter(|_| (k == 70) & (is_ended == 1));
                assert_eq!(end.is_some(), (k == 70) & (is_ended == 1), "(the fixture)");
                let _ = rig.tick_with(GRANT_TICK + k, end.into_iter().collect());
                let hulls = rig.rig.world.resource::<MovingChildren>();
                let motion = hulls.written_motion(RealmId::Ship(shuttle()));
                motion.expect("the realm holds the shuttle")
            });
            assert_eq!(places[0], places[1], "{kind:?}: tick {k}");
            let up_m = places[0].metres().length() - stands_at(20.0, SHUTTLE_HALF_M).length();
            highest_m = highest_m.max(up_m);
        }
        assert!(
            (highest_m - 2.0).abs() < 1.0e-3,
            "{kind:?}: {highest_m} m up"
        );
    }
}
