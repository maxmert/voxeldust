//! ★ F8-16c's TIMING READINGS OF THE SCAN AND OF A RECORD THAT LEAVES (rules B-13 and B-15; the step 1 plan's §3.125): how they cost
//! beside many ships that fly, and in the galaxy with its 233 220 star systems. Readings and no gates: run them in release.
//!
//! **Example.** Six hundred ships fly through System 7, and a thousand players float between them. At each tick System 7 asks, for
//! each player and for each ship, which ship holds it.

use super::long_gap::{F, secs, system_rig_with, tick_to};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::containment::evaluate_realm_boundaries;
use bevy_ecs::schedule::Schedule;
use vd_core::geometry::ContainmentBand;
use vd_core::pose::Tier;

/// The speed of the ships of these readings, m/s.
const SHIPS_MPS: f64 = 7_500.0;

/// The n-th ship of these readings.
fn ship(n: u32) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, n))
}

/// The row of a ship of 100 m in the realm `own`, with a door's band; the roster names the place `at` for it.
fn a_ship(ship: RealmId, own: RealmId, at: DVec3) -> RealmRegion {
    let door = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    RealmRegion {
        band: door.expect("a door's band"),
        ..region_box(ship, Some(own), at, DVec3::splat(50.0))
    }
}

/// The lowest time of `rounds` runs of `run`, milliseconds.
#[allow(clippy::disallowed_methods)]
fn lowest_ms(rounds: u32, mut run: impl FnMut()) -> f64 {
    let mut lowest = f64::MAX;
    for _ in 0..rounds {
        let start = std::time::Instant::now();
        run();
        lowest = lowest.min(start.elapsed().as_secs_f64() * 1e3);
    }
    lowest
}

/// The realm of `config` at the tick F with the rows `rows` round it, `ships` ships that its engine book moves along Z, 1 km apart, and
/// `players` players who float 400 m beside that line. The scan alone, as it runs in the tick F, in milliseconds.
fn the_scan(rig: &mut Rig, tier: Tier, ships: u32, players: u32) -> f64 {
    let own = rig.world.resource::<StubConfig>().realm;
    let ahead_m = |n: u32| f64::from(n) * 1_000.0;
    let at = |n: u32, t: u64| DVec3::Z * (SHIPS_MPS * secs(t) + ahead_m(n));
    let mut book = rig.world.resource_mut::<MovingChildren>();
    for n in 0..ships {
        let place = LatticePos::from_metres(at(n, F - 5), tier);
        let motion = AuthoredMotion::new(
            place,
            DVec3::Z * SHIPS_MPS,
            glam::DQuat::IDENTITY,
            DVec3::ZERO,
            tier,
        );
        book.adopt(ship(n), motion, UniverseTick(F - 5));
    }
    let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
    leases.0.extend((0..ships).map(|n| (ship(n), Fence(1))));
    // (The rig grants System 7 alone, and a realm with no lease asks nothing.)
    rig.world.resource_mut::<RealmAuthority>().0 = Some(Fence(1));
    let frame = rig.world.resource::<StubConfig>().frame;
    for n in 0..players {
        let entity = EntityId::pack(EntityKind::Player, 10, 1, 1_000 + n);
        let session = SessionId(0x1_0000 + u128::from(n));
        insert_owned_dot(rig, session, entity, DVec3::ZERO);
        let mut dots = rig.world.resource_mut::<Dots>();
        let dot = dots.0.get_mut(&session).expect("the player");
        let beside = at(n, F) + DVec3::X * 400.0;
        dot.pose = StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(F - 5));
        dot.pose.pos = LatticePos::from_metres(beside, tier);
        (dot.prev_offset, dot.prev_at) = (dot.pose.pos, UniverseTick(F - 5));
    }
    (F - 4..=F - 1).for_each(|t| drop(tick_to(rig, t, vec![])));
    // (What the scan of the tick F reads as "before": the places of the tick F - 1.)
    let hulls = rig.world.resource::<ExteriorScan>().0.clone();
    let dots = rig.world.resource::<Dots>().0.iter();
    let was: Vec<_> = dots
        .map(|(session, dot)| (*session, dot.prev_offset, dot.prev_at))
        .collect();
    let _ = tick_to(rig, F, vec![]);
    let mut only = Schedule::default();
    only.add_systems(evaluate_realm_boundaries);
    only.run(&mut rig.world);
    let asks = rig.world.resource::<StubStats>().crossings_requested;
    let ms = lowest_ms(20, || {
        rig.world.resource_mut::<ExteriorScan>().0 = hulls.clone();
        let mut dots = rig.world.resource_mut::<Dots>();
        for (session, offset, at) in &was {
            let dot = dots.0.get_mut(session).expect("the player");
            (dot.prev_offset, dot.prev_at) = (*offset, *at);
        }
        only.run(&mut rig.world);
    });
    println!(
        "    {ships} ships and {players} players in {own:?}: the scan {ms:.3} ms (the places of the last tick put back in it: \
         a part of it); asks so far {asks}"
    );
    ms
}

/// ★ THE SCAN IN SYSTEM 7: 0, 10, 100, 600 and 2 400 ships fly, beside 1 000 players.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_scan_beside_flying_ships() {
    for ships in [0, 10, 100, 600, 2_400] {
        let mut rig = system_rig_with(system_kind(), config());
        let hulls = (0..ships).map(|n| {
            // (Each one came in 10 km from where it is now.)
            let came_in = DVec3::Z * (SHIPS_MPS * secs(F) + f64::from(n) * 1_000.0 - 10_000.0);
            a_ship(ship(n), config().realm, came_in)
        });
        let own = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
        *rig.world.resource_mut::<RealmRegions>() =
            RealmRegions::new([root_region(), own].into_iter().chain(hulls).collect())
                .with_own_realm(config().realm);
        let _ = the_scan(&mut rig, Tier::Fine, ships, 1_000);
    }
}

/// ★ THE GALAXY: 233 220 star systems, 100 ships that fly and 100 players who float. The scan, and the record of a player that
/// leaves: down into the last star system of the roster, and up out of the galaxy.
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_scan_and_a_record_that_leaves_in_the_galaxy() {
    const SYSTEMS: u32 = 233_220;
    let galaxy = RealmId::Galaxy(1);
    let frame = FrameRef::GalaxySpace { galaxy_seed: 1 };
    let cfg = StubConfig {
        realm: galaxy,
        frame,
        own_coord: child_coord_of(RealmId::Universe, galaxy),
        held_realms: StubConfig::single_realm(galaxy),
        ..config()
    };
    let mut rig = system_rig_with(system_kind(), cfg);
    let place = |at_m: DVec3| {
        vd_core::geometry::ParentCentre::authored(LatticePos::from_metres(at_m, Tier::Galaxy))
    };
    let system = |n: u32| {
        let at = [n % 62, n / 62 % 62, n / (62 * 62)].map(|k| f64::from(k + 1) * 4.7e16);
        RealmRegion {
            center: place(DVec3::from_array(at)),
            ..region(
                RealmId::System(u64::from(n) + 100),
                Some(galaxy),
                DVec3::ZERO,
                1.0e13,
            )
        }
    };
    let hulls = (0..100).map(|n| RealmRegion {
        center: place(DVec3::ZERO),
        ..a_ship(ship(n), galaxy, DVec3::ZERO)
    });
    let mut rows = vec![
        region(RealmId::Universe, None, DVec3::ZERO, 1.0e30),
        region(galaxy, Some(RealmId::Universe), DVec3::ZERO, 1.0e22),
    ];
    rows.extend((0..SYSTEMS).map(system).chain(hulls));
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(rows).with_own_realm(galaxy);
    let _ = the_scan(&mut rig, Tier::Galaxy, 100, 100);

    let last = RealmId::System(u64::from(SYSTEMS - 1) + 100);
    let regions = rig.world.resource::<RealmRegions>();
    let at = regions.region_of(last).expect("the last star system");
    let mut pose = StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(F));
    pose.pos = at.center.in_parents_frame();
    let mut out = pose;
    out.pos = LatticePos::from_metres(DVec3::X * 2.0e22, Tier::Galaxy);
    for (way, pose, to) in [("down", pose, last), ("up", out, RealmId::Universe)] {
        let mut stats = StubStats::default();
        let mut left = None;
        let ms = lowest_ms(20, || {
            left = flush_pose_for_dest(
                pose,
                to,
                rig.world.resource::<StubConfig>(),
                rig.world.resource::<RealmRegions>(),
                &rig.world.resource::<Placements>().0,
                UniverseTick(F),
                &mut stats,
            );
        });
        println!(
            "    a record that leaves the galaxy {way}: {:.3} ms ({})",
            ms,
            if left.is_some() { "it left" } else { "REFUSED" }
        );
    }
}
