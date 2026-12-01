//! A bench reading (not a gate): THE NEAREST SHALLOW SEA FROM A STAND, for the views from under the water (ruling B331's
//! V3). Reads the home planet's artifact from its realm store (an APFS clone while the cluster runs; never solved here) and,
//! from the stand `x,y,z` (the body frame, metres), searches every bearing for the nearest ground at least `depth_m` under the
//! sea where the star (`sun_x,sun_y,sun_z`, the stamp's `star.direction_body`) stands at least [`MIN_SUN_DEG`] up, on the
//! 8 km rows (`vd_bins::air_stand::nearest_floor`). Prints the floor's direction, its depth and the bearing back to the
//! stand, so a pose script places eyes under the water there and faces them toward the coast.
//!
//! ```text
//! VD_REALM_STORE=<clone of realm-planet-….redb> cargo run --release -p vd-bins --example under_stand -- \
//!     x,y,z sun_x,sun_y,sun_z depth_m
//! ```

#![allow(
    clippy::float_arithmetic,
    reason = "a bench reading searches the rows in floats; never the game's path"
)]

use vd_bins::air_stand::{FloorSearch, nearest_floor};
use vd_core::glam::DVec3;
use vd_core::pose::RealmId;
use vd_terrain::home::home_planet;

/// The least elevation of the star over the floor's horizon, degrees: a lit sea for the pictures.
const MIN_SUN_DEG: f64 = 25.0;

fn vec_of(arg: &str) -> DVec3 {
    let v: Vec<f64> = arg
        .split(',')
        .map(|c| c.trim().parse().expect("a number"))
        .collect();
    DVec3::new(v[0], v[1], v[2])
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    assert!(args.len() == 3, "x,y,z sun_x,sun_y,sun_z depth_m");
    let from = vec_of(&args[0]).normalize();
    let sun = vec_of(&args[1]).normalize();
    let depth_m: f64 = args[2].parse().expect("metres");

    let env = vd_bins::process_env();
    let store = vd_bins::open_realm_store(&env, RealmId::Planet(0))
        .expect("the store opens")
        .expect("VD_REALM_STORE names the home planet's file");
    let bare = home_planet();
    let lattice = bare.macro_lattice().expect("the home planet has a lattice");
    let artifact = vd_bins::artifact_store::read_artifact(
        &store,
        vd_terrain::artifact_world_tag(vd_bins::DEV.universe_seed),
        &lattice,
    )
    .expect("the stored artifact reads")
    .expect("the store holds an artifact");
    let digest = artifact.digest();
    println!(
        "the stored artifact's digest [{:#x}, {:#x}]",
        digest[0], digest[1]
    );
    let body = bare.with_sea_m(artifact.sea());
    let sea = body.sea_radius_m();
    let ground = |d: DVec3| -> f64 {
        vd_terrain::height::height_field_m(&body, &artifact, d.to_array(), 0).expect("covered")
    };
    // ★ THE SEA ONLY: a node the coast mask does not call the sea (land, a dry pocket under the sea's level, a lake) reads
    // as dry ground, so the search never stops in an inland pocket (ruling B7).
    let node_of = |d: DVec3| -> u32 {
        let dir = d.to_array();
        let face = vd_seed::bend::face_of(dir);
        let (t, s) = vd_seed::bend::face_coords(face, dir);
        lattice.index(
            face,
            vd_seed::ladder::index_of(vd_seed::bend::unbend(t), lattice.edge),
            vd_seed::ladder::index_of(vd_seed::bend::unbend(s), lattice.edge),
        )
    };
    let sea_ground = |d: DVec3| -> f64 {
        let node = node_of(d);
        let all_sea = std::iter::once(node)
            .chain(lattice.neighbours(node))
            .filter(|&m| m != vd_terrain::macro_lattice::NO_NODE)
            .all(|m| {
                vd_terrain::artifact::coast_side(&artifact.coast, m)
                    == Some(vd_terrain::artifact::Side::Sea)
            });
        if all_sea { ground(d) } else { sea + 1_000.0 }
    };
    println!(
        "the sea {:?} m over the datum (radius {sea:.1} m); the stand's ground {:.0} m over the sea, the star {:.1} deg up",
        artifact.sea(),
        ground(from) - sea,
        sun.dot(from).asin().to_degrees()
    );
    let search = FloorSearch {
        sphere_m: sea,
        depth_m,
        min_sun_deg: MIN_SUN_DEG,
        bearings: 144,
        step_m: 500.0,
        reach_m: 400_000.0,
    };
    // A point to read: `VD_UNDER_READ=x,y,z` prints the rows' ground there and stops.
    if let Ok(at) = std::env::var("VD_UNDER_READ") {
        for p in at.split(';') {
            let d = vec_of(p).normalize();
            println!(
                "READ {p}: the rows' ground {:.1} m over the sea, side {:?}",
                ground(d) - sea,
                vd_terrain::artifact::coast_side(&artifact.coast, node_of(d))
            );
        }
        return;
    }
    let Some(floor) = nearest_floor(&sea_ground, from, sun, &search) else {
        println!("NO FLOOR {depth_m} m under the sea within the reach, lit");
        return;
    };
    println!(
        "FLOOR dir {:?},{:?},{:?} back {:?},{:?},{:?} along_km {:.2} depth_m {:.1} sun_deg {:.1} sea_r {sea:?}",
        floor.dir.x,
        floor.dir.y,
        floor.dir.z,
        floor.back.x,
        floor.back.y,
        floor.back.z,
        floor.along_m / 1000.0,
        sea - floor.ground_m,
        sun.dot(floor.dir).asin().to_degrees()
    );
}
