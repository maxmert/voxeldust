//! ★ F8-16c's GATES OF A SHIP THAT FLEW INTO ANOTHER REALM (rulings PH42, PH55 and PH83; the step 1 plan's §3.125, rule B-15;
//! D-PHYS-1 (cccccccccccccc); each gate and each number written before its run).
//!
//! A ship's computer gets the rows of the realms round the ship at its start. The ship flies on into a realm of which it has no row:
//! another star system, or a carrier. From then on the ship's own row names a parent that has no row. A realm that stands in
//! the ship is placed by the ship alone, so nothing that goes down into it may depend on a row above the ship.

use super::containment::{Asker, asker_rig, asks_of, flush_of};
use super::long_gap::{
    PLANET, PLANET_R_M, holds_the_crate, in_system_7, in_the_planets_frame, leaves_at,
    system_rig_with, the_record_in, words,
};
use super::*;
use vd_core::realm_coord::RealmCoord;
use vd_wire::intershard::LineageStated;

/// The name that the realm of these gates has in the galaxy: the realms round it, the root first, and itself.
fn in_the_galaxy() -> RealmCoord {
    let in_the_universe = child_coord_of(RealmId::Universe, RealmId::Galaxy(1));
    in_the_universe.child(level_of(config().realm))
}

/// The realm of `rig` hears that it stands in the galaxy now: the word of the galaxy's computer, as a ship hears it that flew there.
/// The realm has no row of the galaxy.
fn flies_into_the_galaxy(rig: &mut Rig) {
    rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    let word = InterShardFlow::LineageStated(LineageStated {
        child: in_the_galaxy(),
        parent_fence: Fence(3),
        at: UniverseTick(1),
    });
    let _ = rig.tick(vec![wire_msg(ANCESTOR, MsgClass::Saga, &word)]);
    let config = rig.world.resource::<StubConfig>();
    assert_eq!(
        config.own_coord,
        in_the_galaxy(),
        "the fixture: it heard it"
    );
    let roster = rig.world.resource::<RealmRegions>();
    let round_it = roster.parent_of(config.realm);
    assert_eq!(
        round_it.map(|parent| (parent, roster.region_of(parent).is_some())),
        Some((RealmId::Galaxy(1), false)),
        "the fixture: its row names a parent that has no row"
    );
}

/// The record of each thing that goes down into the child of a realm on a shard of `kind`: a player, a hull and a crate. With `flew`
/// the realm flew into the galaxy before.
fn goes_down(kind: NodeKind, flew: bool) -> [Option<StampedPose>; 3] {
    let durable = |thing: Asker| {
        let mut rig = asker_rig(kind, thing);
        if flew {
            flies_into_the_galaxy(&mut rig);
        }
        // (The child is a ball of 100 m, 500 m above the realm's centre.)
        thing.put(&mut rig, DVec3::new(0.0, 490.0, 0.0), DVec3::ZERO);
        rig.set_local_tick(2);
        let asks = asks_of(&rig.tick(vec![]));
        assert_eq!(asks, [(OTHER_REALM, 0)], "{thing:?}: it asks for the child");
        rig.set_local_tick(3);
        let sent = rig.tick(vec![flush_of(thing.key(), OTHER_REALM)]);
        the_record_in(&sent).map(|(record, _)| record)
    };
    let the_crate = {
        let mut rig = system_rig_with(kind, config());
        if flew {
            flies_into_the_galaxy(&mut rig);
        }
        let at_f = in_system_7(&in_the_planets_frame(PLANET_R_M - 70.0, -6.0));
        holds_the_crate(&mut rig, at_f);
        let grant = words(config().realm, PLANET).grant;
        let batches = leaves_at(&mut rig, 1, vec![grant]);
        batches.concat().first().map(|item| item.pose)
    };
    [durable(Asker::Player), durable(Asker::Hull), the_crate]
}

/// ★ G-CARRIER 1 (rule B-15), on two shard kinds: a player, a small ship and a crate go down into the realm that stands in a ship.
/// Required: the record of each one leaves, and it is bit for bit the record that leaves where the ship never flew into another
/// realm.
///
/// PREDICTED on the text before: FAILS: no record leaves, for each of the three.
///
/// **Example.** A freighter flies from System 7 into System 8. Its pilot goes to the hangar and steps aboard the shuttle there. (Before,
/// the freighter's computer refused each try, and the pilot walked right through the shuttle until the freighter's computer started
/// again.)
#[test]
fn g_carrier_1_each_thing_goes_down_into_what_stands_in_a_ship_that_flew_into_another_realm() {
    let mut seen = Vec::new();
    let mut required = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let at_home = goes_down(kind, false);
        assert!(
            at_home.iter().all(Option::is_some),
            "the fixture: each record leaves at home: {at_home:?}"
        );
        seen.push(goes_down(kind, true));
        required.push(at_home);
    }
    assert_eq!(seen, required);
}

/// ★ G-CARRIER 2 (rule B-15), on two shard kinds: a player goes down into the realm that stands in a ship, and nobody answers the
/// request. While the request stands the ship asks for that realm to stay awake. Required: it names the realm by the ship's own
/// lineage of now (the galaxy, the ship, the realm), and no demand is refused.
///
/// PREDICTED on the text before: FAILS: the demand is refused at each tick, because the rows name another lineage.
///
/// **Example.** The pilot steps into the shuttle, and nobody else is near. The shuttle's computer stays awake until the pilot is aboard.
#[test]
fn g_carrier_2_a_ship_names_what_stands_in_it_by_its_own_lineage() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = asker_rig(kind, Asker::Player);
        // (A root with a live interest arms the demands; no child of this realm has one, so this demand stands alone.)
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
            RealmRegion {
                aoi: aoi_band(1),
                ..root_region()
            },
            region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
            region(
                OTHER_REALM,
                Some(OWN_REALM),
                DVec3::new(0.0, 500.0, 0.0),
                100.0,
            ),
        ])
        .with_own_realm(OWN_REALM);
        flies_into_the_galaxy(&mut rig);
        Asker::Player.put(&mut rig, DVec3::new(0.0, 490.0, 0.0), DVec3::ZERO);
        rig.set_local_tick(2);
        let _ = rig.tick(vec![]);
        rig.set_local_tick(3);
        let demands = realm_demands(&rig.tick(vec![]));
        let named: Vec<(RealmCoord, DemandVerb)> =
            demands.into_iter().map(|d| (d.child, d.verb)).collect();
        let refused = rig.world.resource::<StubStats>();
        assert_eq!(
            (named, refused.demand_refused_not_own_or_child),
            (
                vec![(
                    in_the_galaxy().child(level_of(OTHER_REALM)),
                    DemandVerb::KeepAlive
                )],
                0
            ),
            "{kind:?}"
        );
    }
}
