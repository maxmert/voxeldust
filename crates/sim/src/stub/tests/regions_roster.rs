//! THE ROSTER'S EDGES (HR5, 2026-09-04): every arm of adopt, re-parent and release on the region
//! table, driven through the public API alone — a moving child, a live band, a root row, a row
//! that is not the last, a re-driven release. The six-shard crossing fixture flies the happy path;
//! these pin the edges the coverage gate found bare.

use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{DrivenChild, DrivenChildren};
use crate::stub::reach::StatedReach;
use crate::stub::realm_head::{ChildRealmNodes, ParentRealmNode};
use crate::stub::regions::ReachOutcome;
use glam::DQuat;
use vd_physics::motion::{Motion, motion_fn};

const MOVER: RealmId = RealmId::Planet(44);
const STATIC_FAR: RealmId = RealmId::Planet(45);
const STATIC_SAME: RealmId = RealmId::Planet(46);

/// A ballistic mover: one motion the table registers under `with_moving_children`.
fn a_motion() -> MotionFn {
    motion_fn(Motion::Integrated {
        placement: FramePlacement::moving(DVec3::new(2_000.0, 0.0, 0.0), DVec3::new(0.0, 1.0, 0.0)),
        acceleration: DVec3::ZERO,
    })
}

fn live(realm: RealmId, centre: DVec3, r: f64) -> RealmRegion {
    RealmRegion {
        aoi: aoi_band(2),
        ..region(realm, Some(OWN_REALM), centre, r)
    }
}

fn driven_at_rest() -> DrivenChild {
    DrivenChild {
        state: AuthoredMotion::new(
            LatticePos::ORIGIN,
            DVec3::ZERO,
            DQuat::IDENTITY,
            DVec3::ZERO,
            vd_core::pose::Tier::Fine,
        ),
        drive: ([0; 3], [0; 3]),
        drive_at: (Fence::GENESIS, UniverseTick(0)),
        facts: None,
        facts_at: (Fence::GENESIS, UniverseTick(0)),
        frozen: false,
        slow_steps: 0,
        carried: false,
        in_law: true,
        owed: Default::default(),
    }
}

/// ★ RESTATED with F8-16c (rule B-13): a child that moves is in no index that lasts, and it is no longer a row that every thing
/// asks about. The roster names it as one that moves now, and the scan finds it where this realm wrote it (`stub::movers`). So does a
/// child that this realm moves by its pushes; one that is not on the roster is named by nobody, nor is one where the forest names
/// no realm of its own.
#[test]
fn a_moving_child_adopted_at_runtime_is_in_no_lasting_index_and_moves_now() {
    let forest = || {
        RealmRegions::new(vec![root_region(), own_region()])
            .with_moving_children(BTreeMap::from([(MOVER, a_motion())]))
    };
    let mut regions = forest().with_own_realm(OWN_REALM);
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(STATIC_FAR, DVec3::new(9_000.0, 0.0, 0.0), 100.0));
    assert!(!regions.unindexed_rows().contains(&MOVER));
    assert!(!regions.child_index().answers_for(MOVER));
    // And it is one of the realm's moving children, driven or not.
    let mut driven = MovingChildren::default();
    assert!(
        regions
            .moving_children_of(OWN_REALM, &driven)
            .contains(&MOVER)
    );
    let named = |regions: &RealmRegions, driven: &MovingChildren| {
        let own = regions.own().into_iter();
        let moving = own.flat_map(|own| regions.moving_now(own, driven));
        moving.map(|r| r.realm).collect::<Vec<_>>()
    };
    let by_time_alone = named(&regions, &driven);
    let book = &mut driven.integrator_mut().0;
    let _ = book.insert(STATIC_FAR, driven_at_rest());
    let _ = book.insert(STATIC_SAME, driven_at_rest());
    let in_no_realm = named(&forest(), &driven);
    assert_eq!(
        [by_time_alone, named(&regions, &driven), in_no_realm],
        [vec![MOVER], vec![MOVER, STATIC_FAR], vec![]],
        "(moved by the time alone, with one that its realm pushes, in a forest that names no realm of its own)"
    );
}

/// ★ F8-16c, rule B-13: a parked child that its ground lifts is found where it stands, in the tick in which the lift moves it, and
/// so it stays when the lift folds into its centre. PREDICTED on the text before: FAILS while the lift stands: the child is found at
/// its berth, and not where it stands.
///
/// **Example.** The home planet's fine ground comes, and it carries a parked ship 420 m up. The pilot who stands beside the ship
/// opens the door and is aboard, also while the ground carries it.
#[test]
fn a_lifted_child_is_found_where_it_stands() {
    let (berth, lift) = (DVec3::X * 30_000.0, DVec3::Y * 2_000.0);
    let mut regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        region(STATIC_FAR, Some(OWN_REALM), berth, 100.0),
    ])
    .with_own_realm(OWN_REALM);
    let found = |regions: &RealmRegions| {
        [berth, berth + lift].map(|at| {
            let tier = vd_core::pose::Tier::Fine;
            let at = LatticePos::from_metres(at, tier);
            regions.child_index().candidates(at, tier) == [STATIC_FAR]
        })
    };
    let parked = found(&regions);
    regions.set_lift(STATIC_FAR, lift);
    let lifted = found(&regions);
    regions.fold_lift(STATIC_FAR);
    let folded = found(&regions);
    assert_eq!(
        [parked, lifted, folded],
        [[true, false], [false, true], [false, true]],
        "(found at its berth, found 2 km over it), parked, lifted, and with the lift folded"
    );
}

/// ★ F8-17b, stage S4t (found by G-SENDER): each writer of a still child's place names the child once, and the next book has the child where it was written. So a
/// realm that asks only the written ones how they stand tells every change. PREDICTED on the text before: FAILS for the planet at the turn: its row was written when
/// another child came or was lifted, and until then the book showed the old attitude.
///
/// **Example.** A station stands at a port of the home planet, and the planet turns it by a quarter. In the next tick each pilot who has it in range sees it turned.
#[test]
fn a_still_child_stands_where_it_was_written_last_and_its_writer_names_it() {
    let ship = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
    let quarter = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let tier = vd_core::pose::Tier::Fine;
    let at = |x_m: f64| LatticePos::from_metres(DVec3::X * x_m, tier);
    for child in [STATIC_FAR, ship] {
        let mut regions =
            RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
        let mut stands = |write: &dyn Fn(&mut RealmRegions)| {
            write(&mut regions);
            let named = [regions.placed().clone(), regions.take_placed()];
            assert_eq!(named, [BTreeSet::from([child]), BTreeSet::from([child])]);
            assert_eq!(regions.placed(), &BTreeSet::new(), "taken once");
            let driven = MovingChildren::default();
            let book = regions.author_book_driven(OWN_REALM, 20.0, UniverseTick(5), &driven);
            let row = regions.snap_for(OWN_REALM, &book, child);
            let origin = LatticePos::ORIGIN;
            row.map(|row| (row.pose.pos.delta_m(origin, tier), row.pose.orient))
        };
        let far = |x_m: f64| DVec3::X * x_m;
        let lifted = DVec3::new(500.0, 30.0, 0.0);
        assert_eq!(
            [
                stands(&|regions| regions.adopt_child(live(child, DVec3::X * 500.0, 100.0))),
                stands(&|regions| regions.set_facing(child, quarter)),
                stands(&|regions| regions.set_lift(child, DVec3::Y * 30.0)),
                stands(&|regions| regions.fold_lift(child)),
                stands(&|regions| regions.rest_at(child, at(700.0), DQuat::IDENTITY)),
                stands(&|regions| regions.arrived_at(child, at(900.0), quarter)),
                stands(&|regions| regions.release_child(child)),
            ],
            [
                Some((far(500.0), DQuat::IDENTITY)),
                Some((far(500.0), quarter)),
                Some((lifted, quarter)),
                Some((lifted, quarter)),
                Some((far(700.0), DQuat::IDENTITY)),
                Some((far(900.0), quarter)),
                None,
            ],
            "{child:?}"
        );
    }
}

/// ★ F8-16c, rule B-15 (written after a control that had no red gate): the roster knows a frame by the very frame of its realm's row.
/// An area's frame carries its planet's seed too, so the frame of an area of the same number on another planet names nothing here.
/// PREDICTED: PASSES; where the name alone decides, the other planet's area FAILS.
///
/// **Example.** The harbour on planet 42 is area 5. A pose that comes with "area 5 of planet 43" is not a place in that harbour.
#[test]
fn a_frame_is_known_by_its_realms_very_frame() {
    let harbour = RealmId::Area(5);
    let on = |planet_seed| FrameRef::AreaLocal {
        planet_seed,
        area_seed: 5,
    };
    let area = region_framed(harbour, Some(OTHER_REALM), DVec3::X * 40.0, 10.0, on(42));
    let planet = region(OTHER_REALM, Some(OWN_REALM), DVec3::ZERO, 100.0);
    let regions = RealmRegions::new(vec![root_region(), own_region(), planet, area])
        .with_own_realm(OWN_REALM);
    let known = [
        on(42),
        on(43),
        frame_of(OTHER_REALM),
        frame_of(RealmId::Planet(43)),
    ]
    .map(|frame| regions.realm_of_frame(frame));
    assert_eq!(known, [Some(harbour), None, Some(OTHER_REALM), None]);
}

/// ★ F8-16c, rule B-13 (c): how far a realm is seen counts a ship at the realm's edge, wherever the ship came in. PREDICTED on the
/// text before: FAILS: it counts the ship at the place where it came in.
///
/// **Example.** A ship came into System 7 near its star, and its pilot flew it to the star system's edge. A player who floats 5 km
/// outside of that edge sees the ship.
#[test]
fn a_realm_is_seen_as_far_as_a_ship_at_its_edge() {
    let ship = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
    let own = RealmRegion {
        look: None,
        ..own_region()
    };
    let seen = [40.0, 99_000.0].map(|came_in_m| {
        let hull = region(ship, Some(OWN_REALM), DVec3::X * came_in_m, 20.0);
        let regions = RealmRegions::new(vec![root_region(), own, hull]).with_own_realm(OWN_REALM);
        regions.own_reach(OWN_REALM, None).0
    });
    let theta = vd_core::geometry::VISIBILITY_THETA_MIN_RAD;
    let ship_is_seen_m = vd_core::geometry::visibility_reach_m(20.0, theta);
    let wanted = (own.shape.circumscribed_extent() + ship_is_seen_m).round() as u64;
    assert_eq!(seen, [wanted; 2], "metres");
}

#[test]
fn a_child_adopted_or_released_at_runtime_is_told_anew_and_joins_the_radial_list() {
    let mut regions =
        RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    // (F8-17b, rule (l): the interest reads its rows of them again.)
    let both = BTreeSet::from([STATIC_FAR, STATIC_SAME]);
    assert!(regions.is_retold(STATIC_FAR));
    assert_eq!(regions.take_retold(), both);
    assert!(!regions.is_retold(STATIC_FAR), "it is told once");
    // Two children at ONE radial distance share a slot; releasing one keeps the other's entry, and
    // releasing the second empties the slot. Neither is the last row when it goes, so the moved row's
    // tables are re-pointed.
    regions.release_child(STATIC_FAR);
    assert!(regions.direct_child(OWN_REALM, STATIC_SAME).is_some());
    regions.release_child(STATIC_SAME);
    assert_eq!(regions.take_retold(), both, "and so is one that left");
    assert_eq!(regions.direct_children(OWN_REALM).count(), 0);
}

/// ★ 2026-09-05 (the twenty-fourth flight): a static child that is RELEASED leaves its parent's
/// placement book the same tick, and one that is ADOPTED is in it — the static layer is rebuilt
/// for that parent. Before, a released hull's berth row stayed in its old parent's book, and the
/// first level after re-adoption placed the hull at the berth: the star jumped for one tick.
#[test]
fn a_released_static_child_leaves_its_parents_book_and_an_adopted_one_joins_it() {
    let mut regions =
        RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    let at = UniverseTick(7);
    let frame_of = |regions: &RealmRegions, realm: RealmId| {
        regions
            .direct_child(OWN_REALM, realm)
            .expect("rostered")
            .frame
    };
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    let far = frame_of(&regions, STATIC_FAR);
    assert!(
        regions.author_book(OWN_REALM, 50.0, at).of(far).is_some(),
        "adopted: in the book the same tick"
    );
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    let same = frame_of(&regions, STATIC_SAME);
    regions.release_child(STATIC_FAR);
    let book = regions.author_book(OWN_REALM, 50.0, at);
    assert!(
        book.of(far).is_none(),
        "released: gone from the book the same tick"
    );
    assert!(book.of(same).is_some(), "…and its sibling stays");
    regions.release_child(STATIC_SAME);
    assert!(regions.author_book(OWN_REALM, 50.0, at).of(same).is_none());
}

/// ★ 2026-09-05: A SHIP IS NEVER A STATIC ROW. Adopting or releasing a hull leaves the parent's
/// shared static vector untouched (the galaxy's 279,380 rows were copied once per hand-over — a
/// 60 ms tick), yet the hull is in the book through the overlay from the tick it arrives, at its
/// authored centre, and gone the tick it leaves. A planet's adoption still rebuilds the layer.
#[test]
fn a_ships_adoption_or_release_never_copies_the_parents_static_layer() {
    let mut regions =
        RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    let at = UniverseTick(7);
    let layer_before = regions.static_rows_of(OWN_REALM).expect("a layer").clone();
    let hull = RealmId::Ship(vd_core::EntityId::pack(
        vd_core::entity_kind::EntityKind::Ship,
        1,
        1,
        0,
    ));
    regions.adopt_child(live(hull, DVec3::new(0.0, 500.0, 0.0), 100.0));
    let rostered = regions.direct_child(OWN_REALM, hull).expect("rostered");
    let (frame, centre) = (rostered.frame, rostered.center.in_parents_frame());
    let book = regions.author_book(OWN_REALM, 50.0, at);
    let row = book
        .of(frame)
        .expect("the hull is in the book from the tick it arrives");
    assert_eq!(
        LatticePos::at(row.origin_cell, row.origin),
        centre,
        "at its authored centre"
    );
    assert!(
        std::sync::Arc::ptr_eq(
            &layer_before,
            regions.static_rows_of(OWN_REALM).expect("layer")
        ),
        "the static layer was not copied by a ship's adoption"
    );
    assert!(
        regions
            .moving_children_of(OWN_REALM, &MovingChildren::default())
            .contains(&hull),
        "a ship is a mover for the placement layer"
    );
    regions.release_child(hull);
    assert!(regions.author_book(OWN_REALM, 50.0, at).of(frame).is_none());
    assert!(
        std::sync::Arc::ptr_eq(
            &layer_before,
            regions.static_rows_of(OWN_REALM).expect("layer")
        ),
        "…nor by its release"
    );
    // A planet's adoption DOES rebuild the layer (it is a static row).
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    assert!(
        !std::sync::Arc::ptr_eq(
            &layer_before,
            regions.static_rows_of(OWN_REALM).expect("layer")
        ),
        "a static child's adoption rebuilds its parent's layer"
    );
}

#[test]
fn releasing_a_row_that_is_not_the_last_re_points_the_moved_row_and_its_movers() {
    // Three direct children: a static, a MOVER, a static. Releasing the first moves the last into
    // its slot; the mover's index list is re-pointed; releasing the mover (now last) drops it from
    // the mover list too.
    let mut regions = RealmRegions::new(vec![root_region(), own_region()])
        .with_moving_children(BTreeMap::from([(MOVER, a_motion())]))
        .with_own_realm(OWN_REALM);
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    let driven = MovingChildren::default();
    regions.release_child(STATIC_FAR);
    assert!(
        regions
            .moving_children_of(OWN_REALM, &driven)
            .contains(&MOVER)
    );
    assert!(regions.direct_child(OWN_REALM, STATIC_SAME).is_some());
    regions.release_child(MOVER);
    assert!(
        !regions
            .moving_children_of(OWN_REALM, &driven)
            .contains(&MOVER)
    );
    regions.release_child(STATIC_SAME);
    assert_eq!(regions.direct_children(OWN_REALM).count(), 0);
    // Releasing a mover that IS the last row also drops it from the mover list.
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    regions.release_child(MOVER);
    assert!(
        !regions
            .moving_children_of(OWN_REALM, &driven)
            .contains(&MOVER)
    );
    // And releasing a mover that is NOT the last row re-points the movers that sat at the end.
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    regions.release_child(STATIC_FAR);
    regions.release_child(MOVER);
    assert!(regions.direct_child(OWN_REALM, STATIC_SAME).is_some());
}

#[test]
fn a_root_row_can_be_released_and_a_moved_root_row_keeps_its_place() {
    // The root has no parent: its release touches no child list; when a later row is released the
    // root may be the row that moves, and a moved root has no parent list to re-point.
    let mut regions = RealmRegions::new(vec![
        own_region(),
        region(
            STATIC_FAR,
            Some(OWN_REALM),
            DVec3::new(30_000.0, 0.0, 0.0),
            100.0,
        ),
        root_region(),
    ])
    .with_own_realm(OWN_REALM);
    regions.release_child(STATIC_FAR);
    assert!(regions.direct_child(OWN_REALM, STATIC_FAR).is_none());
    assert!(regions.coord_of(OWN_REALM).is_some());
    regions.release_child(ROOT_REALM);
    assert!(regions.coord_of(ROOT_REALM).is_none());
}

#[test]
fn re_parenting_the_own_realm_covers_every_refusal_and_the_move() {
    // No own realm named: nothing to re-parent.
    let mut nameless = RealmRegions::new(vec![root_region(), own_region()]);
    nameless.reparent_own(RealmId::Galaxy(1));
    assert_eq!(nameless.parent_of(OWN_REALM), Some(ROOT_REALM));
    // Named but not on the roster: nothing to re-parent.
    let mut absent = RealmRegions::new(vec![root_region()]).with_own_realm(OWN_REALM);
    absent.reparent_own(RealmId::Galaxy(1));
    assert!(absent.coord_of(OWN_REALM).is_none());
    // The same parent again: a no-op.
    let mut same = RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    same.reparent_own(ROOT_REALM);
    assert_eq!(same.parent_of(OWN_REALM), Some(ROOT_REALM));
    // A real move from a rostered parent.
    same.reparent_own(RealmId::Galaxy(1));
    assert_eq!(same.parent_of(OWN_REALM), Some(RealmId::Galaxy(1)));
    // A move when the own realm was a ROOT (no old parent) and when the old parent is a stranger
    // this shard never rostered.
    let mut rooted = RealmRegions::new(vec![region(OWN_REALM, None, DVec3::ZERO, 100_000.0)])
        .with_own_realm(OWN_REALM);
    rooted.reparent_own(RealmId::Galaxy(1));
    assert_eq!(rooted.parent_of(OWN_REALM), Some(RealmId::Galaxy(1)));
    let mut orphan = RealmRegions::new(vec![region(
        OWN_REALM,
        Some(RealmId::Galaxy(9)),
        DVec3::ZERO,
        100_000.0,
    )])
    .with_own_realm(OWN_REALM);
    orphan.reparent_own(RealmId::Galaxy(1));
    assert_eq!(orphan.parent_of(OWN_REALM), Some(RealmId::Galaxy(1)));
}

#[test]
fn the_moving_set_and_the_book_overlay_ignore_strangers_and_other_parents_children() {
    let far_parent = RealmId::Planet(43);
    let mut regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        region(
            far_parent,
            Some(OWN_REALM),
            DVec3::new(-40_000.0, 0.0, 0.0),
            1_000.0,
        ),
        region(
            STATIC_FAR,
            Some(far_parent),
            DVec3::new(10.0, 0.0, 0.0),
            1.0,
        ),
    ])
    .with_moving_children(BTreeMap::from([(MOVER, a_motion())]))
    .with_own_realm(OWN_REALM);
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    let mut driven = DrivenChildren::default();
    driven.0.insert(RealmId::Planet(99), driven_at_rest()); // never rostered
    driven.0.insert(STATIC_FAR, driven_at_rest()); // another parent's child
    driven.0.insert(MOVER, driven_at_rest()); // moving AND driven: the mover list wins
    let driven = MovingChildren::from(driven);
    // The own realm's moving set: the mover once, no stranger, no grandchild.
    let set = regions.moving_children_of(OWN_REALM, &driven);
    assert_eq!(set, BTreeSet::from([MOVER]));
    // A realm with no movers of its own answers only its driven children.
    assert_eq!(
        regions.moving_children_of(far_parent, &driven),
        BTreeSet::from([STATIC_FAR])
    );
    // The book over the own realm carries the mover once; the stranger and the grandchild are absent.
    let book = regions.author_book_driven(OWN_REALM, 20.0, UniverseTick(5), &driven);
    assert!(book.of(frame_of(MOVER)).is_some());
    assert!(book.of(frame_of(STATIC_FAR)).is_none());
}

// ===================== the reach (owner ruling 2026-09-02 R3/R6; built 2026-09-04) =====================

const AU_M: f64 = 1.495_978_707e11;

/// A planet-like child: 6 400 km across, 30 million km out, with a live boot band.
fn planet(realm: RealmId, x_m: f64) -> RealmRegion {
    RealmRegion {
        aoi: vd_core::geometry::AoiConfig::for_velocity_safe(
            6.4e6,
            vd_core::geometry::visibility_factor(vd_core::geometry::VISIBILITY_THETA_MIN_RAD),
            vd_core::geometry::visibility_factor(vd_core::geometry::VISIBILITY_THETA_MIN_RAD),
            10.0,
            0.05,
            2,
            0.0,
        )
        .expect("live"),
        ..region(realm, Some(OWN_REALM), DVec3::new(x_m, 0.0, 0.0), 6.4e6)
    }
}

#[test]
fn a_childs_planted_light_widens_its_band_to_its_light_reach_unless_the_parent_lights_it() {
    // An Earth-like reflected light: about 50 AU of reach, far past the 490 000 km its size makes.
    let earth_luma = 0.3 * 6.4e6_f64.powi(2) / (4.0 * AU_M * AU_M);
    let luma = BTreeMap::from([(STATIC_FAR, (7_u8, earth_luma))]);
    let regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
    ])
    .with_child_light(&luma)
    .with_own_realm(OWN_REALM);
    let band = regions
        .direct_child(OWN_REALM, STATIC_FAR)
        .expect("rostered")
        .aoi;
    assert!(
        band.spin_up_r_m() > 45.0 * AU_M,
        "{}",
        band.spin_up_r_m() / AU_M
    );
    assert!(band.tear_down_r_m() > band.spin_up_r_m());
    // A parent that draws its children's light leaves the band at the size reach.
    let galaxy_like = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
    ])
    .with_child_light(&luma)
    .with_lights_children(true)
    .with_own_realm(OWN_REALM);
    let lit = galaxy_like
        .direct_child(OWN_REALM, STATIC_FAR)
        .expect("rostered")
        .aoi;
    assert!(
        (lit.spin_up_r_m() - 6.4e6 * 76.39).abs() < 1.0e6,
        "{}",
        lit.spin_up_r_m()
    );
    // Builder order cannot matter.
    let other_order = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
    ])
    .with_own_realm(OWN_REALM)
    .with_child_light(&luma);
    assert_eq!(
        other_order
            .direct_child(OWN_REALM, STATIC_FAR)
            .expect("rostered")
            .aoi,
        band
    );
}

/// ★ THE REACH INCLUDES THE SHELL (owner 2026-09-05): a child whose shell is wider than its
/// reach by look gets its shell as its reach — a realm you can enter is awake — while a child whose
/// look already reaches past its shell keeps the look reach; and a realm's OWN stated reach is
/// floored by its own shell the same way.
#[test]
fn a_reach_is_never_smaller_than_the_shell() {
    // A "star system": a tiny look (its star's disc, 1 000 m ⇒ 76 000 m by look) inside a wide
    // shell (1.0e9 m) — the shell wins. A "planet": look == shell (6.4e6 m ⇒ 4.9e8 m by look) — the
    // look wins, unchanged.
    let system = RealmRegion {
        look: Some(Boundary::Shell { r: 1_000.0 }),
        shape: Boundary::Shell { r: 1.0e9 },
        ..planet(STATIC_FAR, 3.0e10)
    };
    let regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        system,
        planet(STATIC_SAME, -5.0e10),
    ])
    .with_own_realm(OWN_REALM);
    let factor = vd_core::geometry::visibility_factor(vd_core::geometry::VISIBILITY_THETA_MIN_RAD);
    assert_eq!(
        regions
            .direct_child(OWN_REALM, STATIC_FAR)
            .expect("system")
            .aoi
            .spin_up_r_m(),
        1.0e9,
        "the system's band is its shell, not its 76 000 m look reach"
    );
    assert_eq!(
        regions
            .direct_child(OWN_REALM, STATIC_SAME)
            .expect("planet")
            .aoi
            .spin_up_r_m(),
        6.4e6 * factor,
        "the planet's look reach already passes its shell"
    );
    // The own reach folds the children with their shells: the system at 3.0e10 + 1.0e9.
    let (size, _) = regions.own_reach(OWN_REALM, None);
    assert_eq!(
        size,
        (5.0e10 + 6.4e6 * factor).round() as u64,
        "the farther planet still wins"
    );
    // A realm with a shell wider than its own look states its shell.
    let wide = RealmRegions::new(vec![
        root_region(),
        RealmRegion {
            look: Some(Boundary::Shell { r: 10.0 }),
            ..own_region()
        },
    ])
    .with_own_realm(OWN_REALM);
    let (own_size, _) = wide.own_reach(OWN_REALM, None);
    assert_eq!(
        own_size,
        own_region().shape.circumscribed_extent().round() as u64
    );
}

#[test]
fn a_realms_own_reach_folds_its_look_and_its_childrens_distance_plus_reach() {
    let regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
        planet(STATIC_SAME, -5.0e10),
    ])
    .with_own_realm(OWN_REALM);
    // No light anywhere: the reach by light is zero; by size it is the farther child's distance plus
    // that child's own size reach (own look 100 000 m reaches only 7.6 million m).
    let (size, light) = regions.own_reach(OWN_REALM, None);
    let child_size =
        6.4e6 * vd_core::geometry::visibility_factor(vd_core::geometry::VISIBILITY_THETA_MIN_RAD);
    assert_eq!(size, (5.0e10 + child_size).round() as u64);
    assert_eq!(light, 0);
    // The realm's own light adds its own reach by light.
    let (_, lit) = regions.own_reach(OWN_REALM, Some(1.0));
    assert!(lit as f64 > 6.0e17, "a Sun's glow: {lit}");
}

#[test]
fn a_child_stating_its_reach_re_bands_it_refolds_the_parent_and_refuses_stale_and_strangers() {
    let mut regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
        planet(STATIC_SAME, -5.0e10),
        region(MOVER, Some(STATIC_FAR), DVec3::new(1.0e8, 0.0, 0.0), 10.0), // a grandchild
    ])
    .with_own_realm(OWN_REALM);
    let (size0, _) = regions.own_reach(OWN_REALM, None);
    let at = |f: u64, t: u64| (Fence(f), UniverseTick(t));
    // The nearer child states a huge reach by light: its band widens, the parent's reach by light
    // moves (distance + reach), its reach by size does not.
    let out = regions.set_child_reach(STATIC_FAR, at(1, 10), 500_000_000, 8_000_000_000_000);
    assert_eq!(out, ReachOutcome::Applied { own_changed: true });
    let band = regions
        .direct_child(OWN_REALM, STATIC_FAR)
        .expect("rostered")
        .aoi;
    assert_eq!(band.spin_up_r_m(), 8.0e12);
    let (size1, light1) = regions.own_reach(OWN_REALM, None);
    assert_eq!(size1, size0);
    assert_eq!(light1, 3.0e10 as u64 + 8_000_000_000_000);
    // The same statement again, older: stale. A newer one that changes nothing at the top: applied,
    // own unchanged.
    assert_eq!(
        regions.set_child_reach(STATIC_FAR, at(1, 9), 1, 1),
        ReachOutcome::Stale
    );
    // A newer statement that restates the default exactly moves nothing at the top.
    let default_size = (6.4e6
        * vd_core::geometry::visibility_factor(vd_core::geometry::VISIBILITY_THETA_MIN_RAD))
    .round() as u64;
    assert_eq!(
        regions.set_child_reach(STATIC_SAME, at(1, 11), default_size, 0),
        ReachOutcome::Applied { own_changed: false }
    );
    // A grandchild and a stranger are not this realm's to re-band.
    assert_eq!(
        regions.set_child_reach(MOVER, at(1, 12), 1, 1),
        ReachOutcome::NotMine
    );
    assert_eq!(
        regions.set_child_reach(RealmId::Planet(99), at(1, 12), 1, 1),
        ReachOutcome::NotMine
    );
    // Releasing the bright child drops its term: the parent's reach by light falls back.
    regions.release_child(STATIC_FAR);
    let (_, light2) = regions.own_reach(OWN_REALM, None);
    assert!(light2 < light1);
    // A table with no own realm named refuses every statement.
    let mut nameless = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
    ]);
    assert_eq!(
        nameless.set_child_reach(STATIC_FAR, at(1, 1), 1, 1),
        ReachOutcome::NotMine
    );
}

/// Every flow `sent` carries toward `to`, decoded.
fn flows_to(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> Vec<InterShardFlow> {
    sent.iter()
        .filter(|(node, _, _)| *node == to)
        .filter_map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok())
        .collect()
}

/// The emitter and the consumer on one rig: the realm states its reach upward once, says nothing
/// while it holds, and restates when a child's statement moves its own fold; a child's statement
/// through the three guards.
#[test]
fn a_realm_states_its_reach_once_and_again_when_a_child_moves_it_and_guards_its_children() {
    const PARENT: NodeId = NodeId(40);
    const CHILD_NODE: NodeId = NodeId(41);
    let mut rig = Rig::new();
    rig.grant_realm();
    let earth_luma = 0.3 * 6.4e6_f64.powi(2) / (4.0 * AU_M * AU_M);
    let luma = BTreeMap::from([(OTHER_REALM, (7_u8, earth_luma))]);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(OTHER_REALM, 3.0e10),
    ])
    .with_child_light(&luma)
    .with_own_realm(OWN_REALM);
    rig.world.insert_resource(ParentRealmNode(Some(PARENT)));
    rig.world
        .resource_mut::<ChildRealmNodes>()
        .0
        .insert(OTHER_REALM, CHILD_NODE);
    // Tick one: the reach goes up, once, to the parent's node.
    let sent = rig.tick(vec![]);
    let stated: Vec<InterShardFlow> = flows_to(&sent, PARENT)
        .into_iter()
        .filter(|f| matches!(f, InterShardFlow::ReachStated(_)))
        .collect();
    assert_eq!(stated.len(), 1, "{stated:?}");
    let InterShardFlow::ReachStated(first) = &stated[0] else {
        unreachable!()
    };
    assert_eq!(first.child.lowered(), OWN_REALM);
    assert!(
        first.light_reach_m as f64 > 3.0e10 + 45.0 * AU_M,
        "{}",
        first.light_reach_m
    );
    assert_eq!(rig.world.resource::<StubStats>().reach_sent, 1);
    assert_eq!(
        rig.world.resource::<StatedReach>().0,
        Some((first.size_reach_m, first.light_reach_m))
    );
    // Tick two: nothing changed, nothing said.
    let sent = rig.tick(vec![]);
    assert!(
        flows_to(&sent, PARENT)
            .iter()
            .all(|f| !matches!(f, InterShardFlow::ReachStated(_)))
    );
    // The child states a far bigger reach by light: applied, and the realm restates upward.
    let coord = rig
        .world
        .resource::<RealmRegions>()
        .coord_of(OTHER_REALM)
        .expect("rostered");
    let statement = |fence: u64, at: u64, light: u64| {
        InterShardFlow::ReachStated(vd_wire::intershard::ReachStated {
            child: coord.clone(),
            child_fence: Fence(fence),
            at: UniverseTick(at),
            size_reach_m: 1,
            light_reach_m: light,
        })
    };
    let sent = rig.tick(vec![wire_msg(
        CHILD_NODE,
        MsgClass::Saga,
        &statement(1, 5, 9_000_000_000_000_000),
    )]);
    assert_eq!(rig.world.resource::<StubStats>().reach_received, 1);
    let restated: Vec<InterShardFlow> = flows_to(&sent, PARENT)
        .into_iter()
        .filter(|f| matches!(f, InterShardFlow::ReachStated(_)))
        .collect();
    assert_eq!(restated.len(), 1, "the parent hears the new fold");
    // Stale: older than the held statement. Unattested: from a node the directory does not place
    // there. Misrouted: a coord whose parent is not this realm.
    rig.tick(vec![wire_msg(
        CHILD_NODE,
        MsgClass::Saga,
        &statement(1, 4, 1),
    )]);
    rig.tick(vec![wire_msg(
        NodeId(99),
        MsgClass::Saga,
        &statement(1, 6, 1),
    )]);
    let stranger = InterShardFlow::ReachStated(vd_wire::intershard::ReachStated {
        child: StubConfig::root_coord(RealmId::Galaxy(1))
            .child(vd_core::worldgen::level_of(OTHER_REALM)),
        child_fence: Fence(1),
        at: UniverseTick(7),
        size_reach_m: 1,
        light_reach_m: 1,
    });
    rig.tick(vec![wire_msg(CHILD_NODE, MsgClass::Saga, &stranger)]);
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            stats.reach_stale,
            stats.reach_unattested,
            stats.reach_misrouted
        ),
        (1, 1, 1)
    );
    // ATTESTED AS MINE AND ADDRESSED TO ME, YET NOT ON MY ROSTER: the adopt has not landed here
    // yet. The statement is counted with the misroutes; the hull restates on its next lineage.
    let newcomer = RealmId::Planet(43);
    rig.world
        .resource_mut::<ChildRealmNodes>()
        .0
        .insert(newcomer, CHILD_NODE);
    let unrostered = InterShardFlow::ReachStated(vd_wire::intershard::ReachStated {
        child: StubConfig::root_coord(OWN_REALM).child(vd_core::worldgen::level_of(newcomer)),
        child_fence: Fence(1),
        at: UniverseTick(8),
        size_reach_m: 1,
        light_reach_m: 1,
    });
    rig.tick(vec![wire_msg(CHILD_NODE, MsgClass::Saga, &unrostered)]);
    assert_eq!(rig.world.resource::<StubStats>().reach_misrouted, 2);
}

#[test]
fn a_child_restating_the_reach_it_already_holds_leaves_its_band_exactly_as_it_is() {
    // A hull that states the same reach twice must not disturb its band: the second statement
    // computes the same radius, so the band is already the answer and nothing is re-indexed. The
    // re-statement is still APPLIED — it is not stale — it simply moves nothing.
    let mut regions = RealmRegions::new(vec![
        root_region(),
        own_region(),
        planet(STATIC_FAR, 3.0e10),
    ])
    .with_own_realm(OWN_REALM);
    let at = |f: u64, t: u64| (Fence(f), UniverseTick(t));
    assert_eq!(
        regions.set_child_reach(STATIC_FAR, at(1, 10), 4_000_000_000, 0),
        ReachOutcome::Applied { own_changed: true }
    );
    let band = regions
        .direct_child(OWN_REALM, STATIC_FAR)
        .expect("rostered")
        .aoi;
    assert_eq!(
        regions.set_child_reach(STATIC_FAR, at(1, 11), 4_000_000_000, 0),
        ReachOutcome::Applied { own_changed: false }
    );
    assert_eq!(
        regions
            .direct_child(OWN_REALM, STATIC_FAR)
            .expect("rostered")
            .aoi,
        band,
        "the same reach twice leaves the band alone"
    );
}

#[test]
fn a_moving_childs_band_follows_its_stated_reach_and_its_leaf_still_never_joins_the_index() {
    // A mover is ALWAYS asked, never looked up, so its band is a number the parent keeps and its
    // leaf stays out of the range index. Stating a reach must widen the band all the same — the
    // hull that flies is exactly the one whose reach changes.
    let mut regions = RealmRegions::new(vec![root_region(), own_region(), planet(MOVER, 3.0e10)])
        .with_moving_children(BTreeMap::from([(MOVER, a_motion())]))
        .with_own_realm(OWN_REALM);
    assert!(
        regions.child_moves(MOVER),
        "a mover, by the table's own word"
    );
    assert!(!regions.child_moves(STATIC_FAR));
    let out = regions.set_child_reach(MOVER, (Fence(1), UniverseTick(10)), 9_000_000_000, 0);
    assert_eq!(out, ReachOutcome::Applied { own_changed: true });
    assert_eq!(
        regions
            .direct_child(OWN_REALM, MOVER)
            .expect("rostered")
            .aoi
            .spin_up_r_m(),
        9.0e9,
        "the band followed the statement"
    );
    assert!(
        !regions.is_retold(MOVER),
        "and it is still asked at each tick, never looked up"
    );
}

#[test]
fn a_shard_that_names_no_realm_adopts_nobody() {
    // A shard with no realm of its own authors nobody, so a hull handed to it is refused in
    // silence — the same refusal the index makes.
    let mut nameless = RealmRegions::new(vec![root_region(), own_region()]);
    nameless.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    assert!(nameless.coord_of(STATIC_FAR).is_none());
    assert_eq!(nameless.direct_children(OWN_REALM).count(), 0);
}

#[test]
fn releasing_a_row_ahead_of_a_mover_re_points_the_movers_that_sat_at_the_end() {
    // The mover is the LAST row: releasing an earlier row swaps the mover into that slot, and the
    // mover list must follow it. If it did not, the book's per-tick overlay would author the wrong
    // child — a hull flying on a planet's row.
    let mut regions = RealmRegions::new(vec![root_region(), own_region()])
        .with_moving_children(BTreeMap::from([(MOVER, a_motion())]))
        .with_own_realm(OWN_REALM);
    regions.adopt_child(live(STATIC_FAR, DVec3::new(30_000.0, 0.0, 0.0), 100.0));
    regions.adopt_child(live(STATIC_SAME, DVec3::new(0.0, 30_000.0, 0.0), 100.0));
    regions.adopt_child(live(MOVER, DVec3::new(2_000.0, 0.0, 0.0), 100.0));
    regions.release_child(STATIC_FAR);
    let driven = MovingChildren::default();
    assert!(
        regions
            .moving_children_of(OWN_REALM, &driven)
            .contains(&MOVER)
    );
    let book = regions.author_book_driven(OWN_REALM, 20.0, UniverseTick(5), &driven);
    assert!(book.of(frame_of(MOVER)).is_some(), "the overlay found it");
    assert!(regions.direct_child(OWN_REALM, STATIC_SAME).is_some());
}

/// ★ S1.4 — WHERE A REALM STANDS A CHILD (`stood_place`, the one rule for a child's first state and for the stand): its
/// authored centre moved by its lift, in the realm's own tier; a child that is not on the roster stands at the frame's
/// origin moved by its lift, as the step read it before S1.4 (`Place::OPEN`). Example: a hull berthed 500 m up and lifted
/// 3 m stands 503 m up; a stranger's first drive opens it at the realm's centre.
#[test]
fn a_child_stands_at_its_centre_moved_by_its_lift_and_a_stranger_at_the_origin() {
    let hull = RealmId::Ship(vd_core::EntityId::pack(
        vd_core::entity_kind::EntityKind::Ship,
        1,
        1,
        0,
    ));
    let mut regions =
        RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    regions.adopt_child(live(hull, DVec3::new(0.0, 500.0, 0.0), 100.0));
    let tier = regions.own_frame(OWN_REALM).tier();
    let centre = regions
        .direct_child(OWN_REALM, hull)
        .expect("rostered")
        .center
        .in_parents_frame();
    assert_eq!(regions.stood_place(hull), (centre, tier));
    regions.set_lift(hull, DVec3::new(0.0, 3.0, 0.0));
    assert_eq!(
        regions.stood_place(hull),
        (centre.translated(DVec3::new(0.0, 3.0, 0.0), tier), tier)
    );
    assert_eq!(
        regions
            .stood_place(hull)
            .0
            .delta_m(LatticePos::ORIGIN, tier),
        DVec3::new(0.0, 503.0, 0.0)
    );
    let stranger = RealmId::Planet(98);
    assert_eq!(regions.stood_place(stranger), (LatticePos::ORIGIN, tier));
    // With no own realm named, the table's root frame gives the tier.
    let unnamed = RealmRegions::new(vec![root_region()]);
    assert_eq!(
        unnamed.stood_place(stranger),
        (LatticePos::ORIGIN, unnamed.root_frame().tier())
    );
}
