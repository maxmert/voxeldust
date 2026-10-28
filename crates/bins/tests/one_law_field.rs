//! ★ B143's FIELDS AS THE COMPOSITION ROOT BUILDS THEM (the star system's physics, the design §3.3, §14 D): a star
//! system's field is its star's pull at its origin and each of its bodies' from the place its own motion puts it at the
//! instant; a body's own pull, read off its told charter, is its gravity word at its surface; a parent with no mass has
//! no field. Measured on THE world (SL5).

use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::pose::{LatticePos, RealmId, Tier};
use vd_core::worldgen::{GALAXY, HOME_PLANET, HOME_SYSTEM};
use vd_physics::worldgen::{
    FieldMasses, HOME_SEED, UniverseConfig, field_masses_of, shard_boot_world,
};

#[test]
fn a_star_systems_field_is_its_star_and_its_bodies_where_their_motions_put_them() {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let masses = field_masses_of(HOME_SEED, &config, &held, &lineage, HOME_SYSTEM);
    let (_, movers) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let movers: BTreeMap<RealmId, vd_physics::motion::Motion> = movers.into_iter().collect();
    let field = vd_bins::field_of_parent(&masses, &movers).expect("a star system has a field");
    let secs = 1234.5;
    let planet_at = movers[&HOME_PLANET]
        .state_at(secs)
        .anchor()
        .delta_m(LatticePos::ORIGIN, Tier::Fine);
    // 20 000 km off the home planet, sunward of it.
    let at = planet_at - planet_at.normalize() * 2.0e7;
    let star = masses.central_gm.expect("the star");
    let planet_gm = masses
        .children
        .iter()
        .find_map(|(r, gm)| (*r == HOME_PLANET).then_some(*gm))
        .expect("the home planet's mass");
    let by_hand = vd_core::law::point_mass_pull(star, at)
        + vd_core::law::point_mass_pull(planet_gm, at - planet_at);
    let read = field.at(at, secs);
    // The other bodies are far: the star and the home planet make the field here to a part in a thousand.
    assert!(
        (read - by_hand).length() < 1.0e-3 * read.length(),
        "{read} against {by_hand}"
    );
    // The planet's own pull there is a real part of it.
    assert!(
        vd_core::law::point_mass_pull(planet_gm, at - planet_at).length() > 0.1 * read.length()
    );
    // No mass, no field.
    assert!(vd_bins::field_of_parent(&FieldMasses::default(), &movers).is_none());
}

#[test]
fn a_bodys_own_pull_is_its_told_gravity_at_its_surface() {
    let radius = 6.4e6;
    let field = vd_bins::with_own_body(None, 9_818, radius);
    let at = DVec3::new(0.0, radius, 0.0);
    assert!((field.at(at, 0.0) - DVec3::new(0.0, -9.818, 0.0)).length() < 1.0e-9);
    // Over a field its children already make, the two add.
    let uniform = vd_core::law::FieldFn(std::sync::Arc::new(|_, _| DVec3::X));
    let both = vd_bins::with_own_body(Some(uniform), 9_818, radius);
    assert!((both.at(at, 0.0) - DVec3::new(1.0, -9.818, 0.0)).length() < 1.0e-9);
}
