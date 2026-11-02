//! ★ THE CANARIES OF OUR COPIES OF BEVY (the move to Bevy 0.20, UP3 item 13; R10; the migration design §4.12): our
//! Tier-A crates copy a few of Bevy's behaviours without linking Bevy, so a changed engine does not break their build —
//! they would read wrong numbers in silence. Each canary here reads Bevy's OWN answer beside the copy's and fails when the
//! two part. They run on Bevy 0.18 now, and again after the move. (The jitter's sign has its own canary in
//! `reconstruction.rs`; the screen dither's is a GPU test, owed with the window's move.)

use bevy::math::{Vec3, Vec4};
use bevy::prelude::{PerspectiveProjection, Transform};

/// The engine's Earth medium (Bevy 0.20's `ScatteringMedium::earth`, 0.18's `earthlike`) holds the terms our sky's copy was measured
/// from (`vd_client::sky`): Rayleigh 13.558e-6 m⁻¹ at 550 nm, and the haze's two words SWAPPED (ruling B25 law 4: the
/// engine absorbs 3.996e-6 and scatters 0.444e-6; our medium scatters 3.996e-6).
#[test]
fn the_engines_earth_medium_holds_the_terms_the_sky_copied() {
    let medium = bevy::light::atmosphere::ScatteringMedium::earth(16, 16);
    let rayleigh = &medium.terms[0];
    assert_eq!(rayleigh.scattering.y, 13.558e-6);
    assert_eq!(
        f64::from(rayleigh.scattering.y),
        f64::from(vd_client::sky::EARTH_RAYLEIGH_550_PER_M as f32)
    );
    let haze = &medium.terms[1];
    assert_eq!(
        f64::from(haze.absorption.x),
        f64::from(vd_client::sky::EARTH_MIE_SCATTERING_PER_M as f32)
    );
    assert_eq!(
        f64::from(haze.scattering.x),
        f64::from(vd_client::sky::EARTH_MIE_ABSORPTION_PER_M as f32)
    );
}

/// Our f64 `look_rotation` (`vd_client_harness::camera`, built because Bevy's f32 `looking_at` fails far from the origin)
/// turns every axis as Bevy's own `looking_to` does near the origin, where Bevy's is sound.
#[test]
fn our_look_rotation_turns_as_the_engines_looking_to() {
    let cases = [
        (Vec3::new(0.3, -0.2, -1.0), Vec3::Y),
        (Vec3::new(-1.0, 0.4, 0.2), Vec3::new(0.1, 1.0, 0.2)),
        (Vec3::new(0.0, -1.0, 0.05), Vec3::Z),
    ];
    for (direction, up) in cases {
        let engine = Transform::IDENTITY.looking_to(direction, up).rotation;
        let ours =
            vd_client_harness::camera::look_rotation(direction.as_dvec3(), up.as_dvec3()).as_quat();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            let (a, b) = (engine * axis, ours * axis);
            assert!(
                (a - b).length() < 1e-5,
                "{direction:?} {up:?} {axis:?}: {a:?} against {b:?}"
            );
        }
    }
}

/// The depth our camera's planes rest on (`vd_client_harness::camera::depth_planes`: "the depth code is `near/z`") — the
/// engine's reverse-Z infinite projection. ★ FOUND BY THIS CANARY (2026-11-02, registered in DEFERRED D-BEVY-020): on
/// Bevy 0.18 a `PerspectiveProjection` also carries a `near_clip_plane` (default the 0.1 m plane), and the clip matrix
/// followed THAT plane unless it matched `near` — our `derive_camera_planes` writes `near` alone, so the picture's depth
/// followed the 0.1 m plane (`0.1/z`), not the derived near. ★ THE MOVE SHOWED THE CHANGE (Bevy 0.20, MEASURED by this
/// canary going red): an axis-aligned near plane is now ignored at ANY distance, so the clip matrix follows `near` —
/// the depth is the derived near's `near/z`, the premise `depth_planes` always stated. The canary pins the 0.20 fact.
#[test]
fn the_engines_projection_writes_near_over_z() {
    let near = 0.25_f32;
    let stated = PerspectiveProjection {
        near,
        near_clip_plane: Vec4::new(0.0, 0.0, -1.0, -near),
        ..Default::default()
    };
    let near_alone = PerspectiveProjection {
        near,
        ..Default::default()
    };
    for z in [1.0_f32, 10.0, 1.0e4, 1.0e7] {
        for (projection, plane) in [(&stated, near), (&near_alone, near)] {
            let clip = bevy::camera::CameraProjection::get_clip_from_view(projection);
            let p = clip * Vec4::new(0.0, 0.0, -z, 1.0);
            let depth = p.z / p.w;
            assert!(
                (depth - plane / z).abs() <= 4.0 * f32::EPSILON * (plane / z),
                "at {z} m with the plane at {plane} m: {depth} against {}",
                plane / z
            );
        }
    }
}

/// ★ G-LAYOUT (UP3 item 14; R8): the points pass binds the air at the air's own numbers by hand (`points.rs`, its group-0
/// layout and bind group: 0, 1, 3, 4, 8, 12). The vendored atmosphere's shader must declare those names at those numbers;
/// the re-based atmosphere (WESL from 0.20) reads this canary's file path anew.
#[test]
fn the_points_pass_binds_the_air_at_the_airs_own_numbers() {
    const AIR: &str = include_str!("../../../vendor/bevy_pbr/src/atmosphere/bindings.wesl");
    let declared: Vec<(u32, String)> = AIR
        .lines()
        .filter_map(|line| {
            let rest = line.trim().strip_prefix("@group(0) @binding(")?;
            let (number, rest) = rest.split_once(')')?;
            let name = rest.split_whitespace().nth(1)?.trim_end_matches(':');
            Some((number.parse().ok()?, name.to_string()))
        })
        .collect();
    for (number, name) in [
        (0, "atmosphere"),
        (1, "settings"),
        (3, "view"),
        (4, "lights"),
        (8, "transmittance_lut"),
        (12, "atmosphere_lut_sampler"),
    ] {
        assert!(
            declared.contains(&(number, name.to_string())),
            "the air declares no `{name}` at binding {number}: {declared:?}"
        );
    }
}
