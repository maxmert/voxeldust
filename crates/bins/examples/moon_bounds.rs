//! THE MOONS' NUMBERS (the star system's physics, rulings B137 Q2 and B138): every planet of the home system that holds
//! moons — the star system authors them as its own children, the planet their primary — with the planet's realm bound
//! (the smaller of its sphere of influence and the room inside its moons), its look, and each moon's orbit about it,
//! bound and look.
//!
//! The whole world's count (moons inside their planet, the planets' room) is the physics crate's diagnostic
//! `worldgen::tests::diag_moons_inside_their_planet`.
//!
//! ```text
//! cargo run --release -p vd-bins --example moon_bounds
//! ```

use std::collections::BTreeSet;
use vd_core::geometry::Boundary;
use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_SYSTEM};
use vd_physics::motion::Motion;
use vd_physics::worldgen::{HOME_SEED, UniverseConfig, shard_boot_world};

fn radius(b: Boundary) -> f64 {
    match b {
        Boundary::Shell { r } => r,
        other => panic!("not a shell: {other:?}"),
    }
}

fn main() {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let (rows, movers) = shard_boot_world(
        HOME_SEED,
        &config,
        &held,
        HOME_SYSTEM,
        &BTreeSet::from([GALAXY]),
    );
    let row = |realm: RealmId| rows.iter().find(|r| r.realm == realm).expect("a row");
    for (planet, motion) in &movers {
        if motion.kepler_elements().is_none() {
            continue;
        }
        let moons: Vec<(RealmId, vd_physics::celestial::OrbitalElements)> = movers
            .iter()
            .filter_map(|(moon, m)| match m.path() {
                Motion::Satellite { about, orbit, .. } if about == planet => Some((*moon, *orbit)),
                _ => None,
            })
            .collect();
        if moons.is_empty() {
            continue;
        }
        let own = row(*planet);
        let (bound, look) = (radius(own.shape), radius(own.look.expect("a look")));
        println!(
            "{planet:?}: bound {bound:.4e} m ({:.2} radii), look {look:.4e} m, under {:?}",
            bound / look,
            own.parent
        );
        for (moon, e) in moons {
            let m = row(moon);
            let (shell, mlook) = (radius(m.shape), radius(m.look.expect("a look")));
            println!(
                "  moon {moon:?} under {:?}: a {:.4e} m ({:.2} planet radii), e {:.4}, i {:.3} rad, periapsis {:.4e}, \
                 bound {shell:.4e}, look {mlook:.4e}",
                m.parent,
                e.sma,
                e.sma / look,
                e.ecc,
                e.inclination,
                e.sma * (1.0 - e.ecc)
            );
        }
    }
}
