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

/// ★ THE STAR SYSTEM'S STAR (ruling PH16): its own realm, a child fixed at the place the star system authors for it — the
/// star system counts no mass of its own.
fn star_of(masses: &FieldMasses) -> (f64, DVec3) {
    assert_eq!(
        masses.own_gm, None,
        "a star system is no body: it counts its children only"
    );
    masses
        .children
        .iter()
        .find_map(|(r, gm, at)| {
            matches!(r, RealmId::Star(_)).then(|| (*gm, at.expect("the star is fixed")))
        })
        .expect("the star, a child of its star system")
}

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
    let (star, star_at) = star_of(&masses);
    let planet_gm = masses
        .children
        .iter()
        .find_map(|(r, gm, _)| (*r == HOME_PLANET).then_some(*gm))
        .expect("the home planet's mass");
    let by_hand = vd_core::law::point_mass_pull(star, at - star_at)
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

/// ★ F8-16b, rule 5 (ruling PH83): each body of the home system holds a thing near it, whatever body it is, and the star
/// holds a thing far above the planets' plane. A realm whose bodies stand still holds nothing.
///
/// **Example.** The home system's computer pauses for five seconds. A hull 200 km over the home planet goes on beside the
/// home planet, one near a moon beside that moon, and one far from all of them stays where it is beside the star.
#[test]
fn each_body_of_the_home_system_holds_the_things_near_it() {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let masses = field_masses_of(HOME_SEED, &config, &held, &lineage, HOME_SYSTEM);
    let (_, movers) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let movers: BTreeMap<RealmId, vd_physics::motion::Motion> = movers.into_iter().collect();
    let secs = 1.0e5;
    let sky = vd_bins::bodies_of_parent(&masses, &movers).expect("its planets move");
    let sky = sky.at(secs);
    let centre = |realm: &RealmId| {
        let stands = movers[realm].state_at(secs).anchor();
        stands.delta_m(LatticePos::ORIGIN, Tier::Fine)
    };
    let home = centre(&HOME_PLANET);
    let up = home.normalize().any_orthonormal_vector();
    assert_eq!(
        sky.holder(home + up * (HOME_LOOK + 2.0e5)),
        Some(HOME_PLANET)
    );
    // Where the body pulls a thing by 1 m/s² (√(G·M) metres from its centre).
    let near = |(realm, gm, _): &(RealmId, f64, Option<DVec3>)| {
        let at = centre(realm) + up * gm.sqrt();
        (sky.holder(at) != Some(*realm)).then_some(*realm)
    };
    let moving = masses.children.iter().filter(|(_, _, at)| at.is_none());
    let lost: Vec<RealmId> = moving.clone().filter_map(near).collect();
    assert!(moving.count() > 3, "the home system has planets and moons");
    assert_eq!(
        lost,
        vec![],
        "the bodies that do not hold a thing near them"
    );
    let above = up.cross(home.normalize()) * home.length() * 2.0;
    assert!(matches!(sky.holder(above), Some(RealmId::Star(_))));
    // Nothing moves: a galaxy's stars, a planet's own realm, a hull's inside.
    let still = FieldMasses {
        own_gm: None,
        children: vec![(RealmId::Star(1), 1.0e20, Some(DVec3::X))],
    };
    assert!(vd_bins::bodies_of_parent(&still, &movers).is_none());
}

/// ★ PH16: a fixed child pulls from the place its parent authors for it, never from the parent's centre; a realm that IS
/// a body told no charter (a star's) pulls from its own centre. Example: a star 1 AU off a hand-made realm's centre.
#[test]
fn a_fixed_child_pulls_from_its_authored_place_and_a_body_from_its_own_centre() {
    let movers = BTreeMap::new();
    let gm = 1.327_124_4e20;
    let offset = DVec3::new(1.495_978_707e11, 0.0, 0.0);
    let r = DVec3::new(0.0, 7.0e9, 0.0);
    let child = FieldMasses {
        own_gm: None,
        children: vec![(RealmId::Star(1), gm, Some(offset))],
    };
    let field = vd_bins::field_of_parent(&child, &movers).expect("a fixed child makes a field");
    let read = field.at(offset + r, 0.0);
    let law = vd_core::law::point_mass_pull(gm, r);
    assert!(
        (read - law).length() <= 1.0e-12 * law.length(),
        "{read} against {law}"
    );
    // Not from the realm's centre: there the pull would point at the origin.
    let wrong = vd_core::law::point_mass_pull(gm, offset + r);
    assert!(
        (read - wrong).length() > 0.5 * law.length(),
        "{read} against {wrong}"
    );
    let own = FieldMasses {
        own_gm: Some(gm),
        children: vec![],
    };
    let field = vd_bins::field_of_parent(&own, &movers).expect("a body's own pull");
    assert_eq!(field.at(r, 0.0), vd_core::law::point_mass_pull(gm, r));
}

/// ★ PH15: a body's own pull is its told `G·M` word over the distance squared — 9.818 m/s² at 6 400 km for the word
/// 9.818 × 6.4e6² = 402 145 280 000 000 m³/s².
#[test]
fn a_bodys_own_pull_is_its_told_gm_at_its_surface() {
    let radius = 6.4e6;
    let word = 402_145_280_000_000;
    let field = vd_bins::with_own_body(None, word);
    let at = DVec3::new(0.0, radius, 0.0);
    assert!((field.at(at, 0.0) - DVec3::new(0.0, -9.818, 0.0)).length() < 1.0e-9);
    // Over a field its children already make, the two add.
    let uniform = vd_core::law::FieldFn(std::sync::Arc::new(|_, _| DVec3::X));
    let both = vd_bins::with_own_body(Some(uniform), word);
    assert!((both.at(at, 0.0) - DVec3::new(1.0, -9.818, 0.0)).length() < 1.0e-9);
}

// ───────────── ★ THE PHYSICS TRACK, STEP 1, SLICE S1.2: THE LEVEL FIELD IN THE GAME (ruling PH-Q2) ─────────────
//
// The home planet's realm composed as its composition root composes it: its own pull from its told charter
// (`with_own_body`), its level from its body and its stated sea (`body_start::level_of`), and its told turn; read
// through the integrator's own `Ambient::pull_at`. The known answers come from the pinned words alone — the gravity
// word, the stated radius, the datum, the sea and the day — and never from `law::level_pull`
// (`docs/investigation/2026-12-12/physics_step1_plan.md` §3.1, §3.2, §3.6; each tolerance written before the run).

/// The home planet's stated radius, m (`home_body_pin`).
const HOME_LOOK: f64 = 6_370_747.312_696_504;
/// The home planet's datum (its ladder radius, `vd_core::grid::shell`'s pin) and its sea over it, m
/// (`vd_terrain::home::HOME_PLANET_SEA_M`).
const HOME_DATUM: f64 = 6_341_670.037;
const HOME_SEA: f64 = 3_660.0;
/// The home planet's `G·M` word, m³/s² (ruling PH15; `home_body_pin`), and its day, s.
const HOME_GM_WORD: u64 = 398_512_734_331_776;
const HOME_DAY: f64 = 259_597.0;

fn home_gm() -> f64 {
    vd_core::law::gm_of_word(HOME_GM_WORD)
}

fn home_level() -> f64 {
    HOME_DATUM + HOME_SEA
}

fn home_omega() -> f64 {
    std::f64::consts::TAU / HOME_DAY
}

/// The home planet's realm as its composition root builds it, and its told turn.
fn home_realm() -> (vd_sim::stub::drive::Ambient, DVec3) {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let charter = vd_physics::worldgen::body_charter_in_subtree(
        HOME_SEED,
        &config,
        &held,
        &lineage,
        HOME_PLANET,
    )
    .expect("the home planet's charter");
    assert_eq!(charter.gravity_mm_s2, 9_818, "the pinned gravity word");
    assert_eq!(charter.day_s, Some(259_597), "the pinned day");
    let sea = Some(vd_terrain::home::HOME_PLANET_SEA_M);
    let body = vd_terrain::BodyDefinition::from_seed(
        vd_core::worldgen::HOME_PLANET_SEED,
        HOME_LOOK,
        vd_bins::facts_of_charter(&charter),
    )
    .expect("the home body")
    .with_sea_m(sea);
    let level =
        vd_bins::body_start::level_of(&body, vd_bins::body_start::told_sea_mm(&charter, sea));
    let turn = DVec3::new(
        0.0,
        0.0,
        std::f64::consts::TAU / f64::from(charter.day_s.unwrap_or(1)),
    );
    let ambient = vd_sim::stub::drive::Ambient {
        field: Some(vd_bins::with_own_body(None, charter.gm_m3_s2)),
        turn: Some(turn),
        level_m: Some(level),
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    };
    (ambient, turn)
}

/// A point on the sphere of radius `r` at latitude `lat` and longitude `lon`.
fn on_sphere(r: f64, lat: f64, lon: f64) -> DVec3 {
    DVec3::new(lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()) * r
}

/// The potential of the realm's pull (the point mass and the level part), from the pinned words alone.
fn home_potential(r: DVec3) -> f64 {
    let (r0, d) = (home_level(), r.length());
    let s = r.z / d;
    let q = r0 / d;
    -home_gm() / d
        - home_omega() * home_omega() * r0 * r0 / 3.0 * q * q * q * 0.5 * (3.0 * s * s - 1.0)
}

#[test]
fn g_level_the_home_planets_own_field_holds_its_sea_level() {
    let (ambient, turn) = home_realm();
    // The realm's level is its stated sea over its datum.
    let level = ambient.level_m.expect("a body realm states its level");
    assert!(
        (level - home_level()).abs() <= 1.0e-3,
        "the level {level} m"
    );
    // On the sea's sphere the pull and the whole centrifugal term are radial: 10⁻¹² m/s².
    let mut worst = 0.0_f64;
    for lat_deg in (-90..=90).step_by(5) {
        for lon_deg in (0..360).step_by(30) {
            let r = on_sphere(
                level,
                f64::from(lat_deg).to_radians(),
                f64::from(lon_deg).to_radians(),
            );
            let a = ambient.pull_at(r) + vd_core::law::centrifugal(turn, r);
            let up = r.normalize();
            worst = worst.max((a - up * a.dot(up)).length());
        }
    }
    println!("G-LEVEL: the level {level:.3} m; the sideways rest on it {worst:.2e} m/s²");
    assert!(worst <= 1.0e-12, "the sideways rest {worst:e} m/s²");
    // The pull is the gradient of the pinned words' potential: 10⁻⁸ m/s² for a central difference of 10 m.
    let mut worst_gradient = 0.0_f64;
    for lat_deg in [-60.0_f64, -20.0, 0.0, 35.0, 80.0] {
        for height in [0.0, 1.0e4, 4.0e5] {
            let r = on_sphere(level + height, lat_deg.to_radians(), 0.7);
            let step = 10.0;
            let gradient = DVec3::new(
                home_potential(r + DVec3::X * step) - home_potential(r - DVec3::X * step),
                home_potential(r + DVec3::Y * step) - home_potential(r - DVec3::Y * step),
                home_potential(r + DVec3::Z * step) - home_potential(r - DVec3::Z * step),
            ) / (2.0 * step);
            worst_gradient = worst_gradient.max((ambient.pull_at(r) + gradient).length());
        }
    }
    println!("G-LEVEL: the pull against the pinned potential's gradient {worst_gradient:.2e} m/s²");
    assert!(
        worst_gradient <= 1.0e-8,
        "the gradient {worst_gradient:e} m/s²"
    );
    // A realm with no level surface (a turning station) adds no level part: the whole centrifugal term stays sideways.
    let station = vd_sim::stub::drive::Ambient {
        level_m: None,
        ..ambient.clone()
    };
    let r45 = on_sphere(level, std::f64::consts::FRAC_PI_4, 0.0);
    assert_eq!(
        station.pull_at(r45),
        ambient.field.as_ref().expect("the field").at(r45, 0.0)
    );
    let leaning = station.pull_at(r45) + vd_core::law::centrifugal(turn, r45);
    let up = r45.normalize();
    assert!(
        (leaning - up * leaning.dot(up)).length() > 1.0e-3,
        "a station's floor leans: {leaning}"
    );
}

/// G-FALL's fall of 100 m onto the sea's sphere from rest at `lat`, on the game's split step and record, through the
/// realm's own pull: the landing time and the eastward place (Hermite through the last tick's two ends).
fn home_fall(ambient: &vd_sim::stub::drive::Ambient, turn: DVec3, lat: f64, dt: f64) -> (f64, f64) {
    use vd_core::law::{LoneFacts, MotionRecord, split_step};
    let level = home_level();
    let accel_at = |r: DVec3, _: f64| ambient.pull_at(r);
    let facts = LoneFacts {
        accel_at: &accel_at,
        turn,
        drag_k: 0.0,
        wind: DVec3::ZERO,
    };
    let (mut p, mut v) = (on_sphere(level + 100.0, lat, 0.0), DVec3::ZERO);
    for tick in 1..=10_000_u64 {
        let (np, nv) = split_step(&facts, DVec3::ZERO, p, v, (tick - 1) as f64 * dt, dt);
        let rec = MotionRecord::write(
            LatticePos::from_metres(np, Tier::Fine),
            nv,
            vd_core::glam::DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
            tick,
        );
        let (np, nv) = (
            rec.place().delta_m(LatticePos::ORIGIN, Tier::Fine),
            rec.velocity(),
        );
        if np.length() <= level {
            let (r0, r1) = (p.length(), np.length());
            let (u0, u1) = (v.dot(p) / r0, nv.dot(np) / r1);
            let hermite = |f: f64, a0: f64, b0: f64, a1: f64, b1: f64| {
                let (f2, f3) = (f * f, f * f * f);
                (2.0 * f3 - 3.0 * f2 + 1.0) * a0
                    + (f3 - 2.0 * f2 + f) * dt * b0
                    + (-2.0 * f3 + 3.0 * f2) * a1
                    + (f3 - f2) * dt * b1
            };
            let (mut lo, mut hi) = (0.0, 1.0);
            for _ in 0..200 {
                let f = 0.5 * (lo + hi);
                if hermite(f, r0, u0, r1, u1) > level {
                    lo = f;
                } else {
                    hi = f;
                }
            }
            let f = 0.5 * (lo + hi);
            return (
                (tick - 1) as f64 * dt + f * dt,
                hermite(f, p.y, v.y, np.y, nv.y),
            );
        }
        (p, v) = (np, nv);
    }
    panic!("the fall never landed")
}

#[test]
fn g_fall_and_g_coriolis_on_the_home_planets_own_field() {
    let (ambient, turn) = home_realm();
    for lat_deg in [0.0_f64, 45.0] {
        let lat = lat_deg.to_radians();
        // The known answers from the pinned words: the effective pull on the level sphere is radial,
        // `g₀ = G·M/r₀² − Ω²·r₀·(3/2 − (5/2)·sin²φ)`, and the pull grows as the body falls (γ = 2·G·M/r₀³).
        let (r0, om, s) = (home_level(), home_omega(), lat.sin());
        let g0 = home_gm() / (r0 * r0) - om * om * r0 * (1.5 - 2.5 * s * s);
        let gamma = 2.0 * home_gm() / (r0 * r0 * r0);
        let secs = (1.0 / (1.0 - gamma * 100.0 / g0)).acosh() / gamma.sqrt();
        let east = 2.0 / 3.0 * om * lat.cos() * (2.0 * 100.0_f64.powi(3) / g0).sqrt();
        for dt in [0.02, 0.01] {
            let (t, e) = home_fall(&ambient, turn, lat, dt);
            println!(
                "G-FALL {lat_deg}° dt {dt}: {t:.7} s ({:+.2} µs from {secs:.7} s); G-CORIOLIS {:.4} mm ({:+.2} % of {:.4} mm)",
                (t - secs) * 1e6,
                e * 1e3,
                (e / east - 1.0) * 100.0,
                east * 1e3
            );
            assert!(
                (t - secs).abs() <= 1.0e-6,
                "G-FALL {lat_deg}° dt {dt}: {t} s against {secs} s"
            );
            assert!(
                (e - east).abs() <= 0.01 * east,
                "G-CORIOLIS {lat_deg}° dt {dt}: {e} m against {east} m"
            );
        }
    }
    // The control: the realm without its level part (the whole centrifugal term alone) misses G-FALL at the equator.
    let bare = vd_sim::stub::drive::Ambient {
        level_m: None,
        ..ambient
    };
    let (r0, om) = (home_level(), home_omega());
    let g0 = home_gm() / (r0 * r0) - 1.5 * om * om * r0;
    let gamma = 2.0 * home_gm() / (r0 * r0 * r0);
    let secs = (1.0 / (1.0 - gamma * 100.0 / g0)).acosh() / gamma.sqrt();
    let (t, _) = home_fall(&bare, turn, 0.0, 0.02);
    println!("G-FALL control, no level part: {:+.1} µs", (t - secs) * 1e6);
    assert!(
        (t - secs).abs() > 1.0e-6,
        "the control must fail: {t} s against {secs} s"
    );
}

/// The energy in the home planet's turning frame from the pinned words alone (the Jacobi integral of the realm's pull).
fn home_jacobi(turn: DVec3, r: DVec3, v: DVec3) -> f64 {
    0.5 * v.length_squared() + home_potential(r) - 0.5 * turn.cross(r).length_squared()
}

/// G-ORBIT's one day (perigee 400 km over the sea, eccentricity 0.1, 45°) through the realm's own pull, on the game's
/// split step and record: the largest relative change of the energy, and the node's and the perigee's turns in degrees.
fn home_orbit_day(ambient: &vd_sim::stub::drive::Ambient, turn: DVec3, dt: f64) -> (f64, f64, f64) {
    use vd_core::law::{LoneFacts, MotionRecord, split_step};
    let (gm, om) = (home_gm(), home_omega());
    let rp = home_level() + 400.0e3;
    let vp = (gm * 1.1 / rp).sqrt();
    let inc = 45.0_f64.to_radians();
    let mut p = DVec3::new(rp, 0.0, 0.0);
    let mut v = DVec3::new(0.0, vp * inc.cos(), vp * inc.sin()) - turn.cross(p);
    let accel_at = |r: DVec3, _: f64| ambient.pull_at(r);
    let facts = LoneFacts {
        accel_at: &accel_at,
        turn,
        drag_k: 0.0,
        wind: DVec3::ZERO,
    };
    let c0 = home_jacobi(turn, p, v);
    let every = (1.0 / dt).round() as u64;
    let ticks = (86_400.0 / dt).round() as u64;
    let mut worst = 0.0_f64;
    // The node's and the perigee's least-squares slopes, one sample a second, the angles unwrapped.
    let mut sums = [[0.0_f64; 5]; 2];
    let mut last = [None::<f64>; 2];
    let mut off = [0.0_f64; 2];
    for tick in 1..=ticks {
        let (np, nv) = split_step(&facts, DVec3::ZERO, p, v, (tick - 1) as f64 * dt, dt);
        let rec = MotionRecord::write(
            LatticePos::from_metres(np, Tier::Fine),
            nv,
            vd_core::glam::DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
            tick,
        );
        (p, v) = (
            rec.place().delta_m(LatticePos::ORIGIN, Tier::Fine),
            rec.velocity(),
        );
        if tick % every != 0 {
            continue;
        }
        let t = tick as f64 * dt;
        worst = worst.max(((home_jacobi(turn, p, v) - c0) / c0).abs());
        let to_inertial = vd_core::glam::DQuat::from_rotation_z(om * t);
        let (r, vel) = (to_inertial * p, to_inertial * (v + turn.cross(p)));
        let h = r.cross(vel);
        let n = DVec3::new(-h.y, h.x, 0.0);
        let e = ((vel.length_squared() - gm / r.length()) * r - r.dot(vel) * vel) / gm;
        let cw = (n.dot(e) / (n.length() * e.length())).clamp(-1.0, 1.0);
        let peri = if e.z < 0.0 {
            std::f64::consts::TAU - cw.acos()
        } else {
            cw.acos()
        };
        for (k, y) in [n.y.atan2(n.x), peri].into_iter().enumerate() {
            if let Some(prev) = last[k] {
                let d = y + off[k] - prev;
                if d > std::f64::consts::PI {
                    off[k] -= std::f64::consts::TAU;
                }
                if d < -std::f64::consts::PI {
                    off[k] += std::f64::consts::TAU;
                }
            }
            let y = y + off[k];
            last[k] = Some(y);
            let s = &mut sums[k];
            s[0] += 1.0;
            s[1] += t;
            s[2] += t * t;
            s[3] += y;
            s[4] += t * y;
        }
    }
    let slope = |s: [f64; 5]| (s[0] * s[4] - s[1] * s[3]) / (s[0] * s[2] - s[1] * s[1]);
    let per_day = 86_400.0_f64.to_degrees();
    (worst, slope(sums[0]) * per_day, slope(sums[1]) * per_day)
}

#[test]
#[ignore = "release reading: cargo test --release -p vd-bins --test one_law_field -- --ignored"]
fn g_orbit_on_the_home_planets_own_field() {
    let (ambient, turn) = home_realm();
    // The closed forms from the pinned words: `J₂ = −Ω²r₀³/(3·G·M)`; the plane turns at `−(3/2)·n·J₂·(r₀/p)²·cos i`,
    // the perigee at `(3/4)·n·J₂·(r₀/p)²·(5cos²i − 1)`.
    let (gm, om, r0) = (home_gm(), home_omega(), home_level());
    let j2 = -om * om * r0 * r0 * r0 / (3.0 * gm);
    let a = (r0 + 400.0e3) / 0.9;
    let p = a * (1.0 - 0.01);
    let n = (gm / (a * a * a)).sqrt();
    let ci = 45.0_f64.to_radians().cos();
    let k = n * j2 * (r0 / p) * (r0 / p) * 86_400.0_f64.to_degrees();
    let (node_known, peri_known) = (-1.5 * k * ci, 0.75 * k * (5.0 * ci * ci - 1.0));
    for dt in [0.02, 0.01] {
        let (worst, node, peri) = home_orbit_day(&ambient, turn, dt);
        println!(
            "G-ORBIT on the realm's field, dt {dt}: energy {worst:.3e}; node {node:+.5}° ({node_known:+.5}°), perigee {peri:+.5}° ({peri_known:+.5}°)"
        );
        assert!(worst <= 2.0e-9, "the energy: {worst:e}");
        assert!((node / node_known - 1.0).abs() <= 0.01, "the node: {node}°");
        assert!(
            (peri / peri_known - 1.0).abs() <= 0.01,
            "the perigee: {peri}°"
        );
    }
    // The control: the realm without its level part turns neither the plane nor the perigee by the closed forms.
    let bare = vd_sim::stub::drive::Ambient {
        level_m: None,
        ..ambient
    };
    let (_, node, peri) = home_orbit_day(&bare, turn, 0.02);
    println!("G-ORBIT control, no level part: node {node:+.5}°, perigee {peri:+.5}°");
    assert!(
        (node / node_known - 1.0).abs() > 0.01,
        "the control must fail: {node}°"
    );
    assert!(
        (peri / peri_known - 1.0).abs() > 0.01,
        "the control must fail: {peri}°"
    );
}

// ───────────── ★ RULING PH12: A GIANT PAST THE LADDER'S EDGE STANDS LEVEL AT ITS DRAWN RADIUS ─────────────
//
// A body the ladder refuses (a radius over about 42 700 km) has no body definition, so no datum and no sea; its realm
// states its own outline radius as its level (`body_start::realm_level`). Read on THE world (SL5): the first such body
// of the home system (`docs/investigation/2026-12-12/physics_step1_plan.md` §3.19; each tolerance written before the run).

/// The first body of the home system whose drawn radius the ladder refuses: its realm, its planet seed, its outline
/// radius and its told charter.
fn a_giant() -> (RealmId, u64, f64, vd_core::look::BodyCharter) {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let (regions, _) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let charters: BTreeMap<RealmId, vd_core::look::BodyCharter> =
        vd_physics::worldgen::charters_of_children(
            HOME_SEED,
            &config,
            &held,
            &lineage,
            HOME_SYSTEM,
        )
        .into_iter()
        .collect();
    regions
        .iter()
        .filter_map(|region| match (region.frame, region.look) {
            (
                vd_core::pose::FrameRef::PlanetCentered { planet_seed },
                Some(vd_core::geometry::Boundary::Shell { r }),
            ) => charters
                .get(&region.realm)
                .map(|charter| (region.realm, planet_seed, r, *charter)),
            _ => None,
        })
        .filter(|(_, seed, r, charter)| {
            charter.gravity_mm_s2 > 0
                && charter.bulk_density_kgm3 > 0
                && vd_terrain::BodyDefinition::from_seed(*seed, *r, vd_bins::facts_of_charter(charter))
                    .is_none()
        })
        .inspect(|(realm, _, r, charter)| {
            println!(
                "PH12: a body past the ladder's edge: {realm}, the drawn radius {r:.0} m, the gravity word {} mm/s², \
                 the density word {} kg/m³",
                charter.gravity_mm_s2, charter.bulk_density_kgm3
            );
        })
        .collect::<Vec<_>>()
        .first()
        .copied()
        .expect("the home system holds a body past the ladder's edge")
}

/// A shard world that holds the resources `start_body` writes for a body with no solid surface (it reads no store): the
/// realm's field, its level, its medium and its configuration.
fn body_world(realm: RealmId, frame: vd_core::pose::FrameRef) -> bevy_ecs::world::World {
    let mut world = bevy_ecs::world::World::new();
    world.insert_resource(vd_sim::stub::drive::RealmField::default());
    world.insert_resource(vd_sim::stub::drive::RealmLevel::default());
    // ★ The realm's medium (ruling B403; merged at PH54): `start_body` writes the body's air into it, as the shard's
    // registration inserts it.
    world.insert_resource(vd_sim::stub::drive::RealmMedium::default());
    // The boot's fact (the track's decision after PH22): a body's frame with an outline radius.
    world.insert_resource(vd_sim::stub::stand::GroundComing(true));
    world.insert_resource(vd_sim::stub::StubConfig {
        realm,
        held_realms: vd_sim::stub::StubConfig::single_realm(realm),
        frame,
        move_speed_mps: vd_bins::DEV.move_speed,
        login_suit: vd_core::occupant::EVA_SUIT,
        tick_dt_s: vd_bins::DEV.tick_dt,
        time_multiplier: 1.0,
        orchestrator: vd_core::ids::NodeId(1),
        mint_seed: 1,
        input_log_capacity: 0,
        realm_recheck_interval: 0,
        lease_renew_interval_ticks: 0,
        lease_ttl_ticks: 0,
        snapshot_datagram_budget: 1100,
        self_fence_grace_ticks: 0,
        max_self_fence_grace_ticks: 0,
        boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
        request_ttl_ticks: 0,
        crossing_redrive_budget: 0,
        rows_life_ticks: 0,
        dormant_after_ticks: 0,
        handoff_hold_ttl_ticks: 0,
        own_coord: vd_sim::stub::StubConfig::root_coord(realm),
        spawn_poses: BTreeMap::new(),
        surface: None,
        sea_mm: None,
        artifact: None,
        boot_ticks_p99: 0,
    });
    world
}

/// ★ G-HOVER, OPEN LOOP (S1.4; the plan §3.11 and §3.22): on the home planet's own field — its `G·M` word, its told
/// day and its level — a hull 100 m over the sea at 45° that pushes the reverse of the effective pull at its start, on
/// the drive grid, stays within 1.7 mm for 60 s through the game's step. The drive grid leaves a residual `a_res` of at
/// most `√3 × ½ × 10⁻⁶` m/s²; the hull's end velocity is that residual's, so the place gate cannot pass only because the
/// record's grid holds a slow body still.
///
/// **Example.** The tools' eye in its suit, held 100 m over the sea at 45° by a push alone: it moves about a millimetre
/// in a minute, the drive grid's own share.
#[test]
fn g_hover_a_push_equal_to_the_reverse_of_the_effective_pull_holds_a_hull_on_the_game_step() {
    use vd_sim::stub::authored::AuthoredMotion;
    use vd_sim::stub::drive::{Place, advance_driven_between};
    use vd_wire::intershard::DRIVE_UNITS_PER_MPS2;
    const TICKS: u32 = 3_000;
    let (ambient, turn) = home_realm();
    let dt = vd_bins::DEV.tick_dt;
    let start = AuthoredMotion::new(
        LatticePos::from_metres(
            on_sphere(home_level() + 100.0, 45.0_f64.to_radians(), 0.0),
            Tier::Fine,
        ),
        DVec3::ZERO,
        vd_core::glam::DQuat::IDENTITY,
        DVec3::ZERO,
        Tier::Fine,
    );
    let at = start.metres();
    let hold = -(ambient.pull_at(at) + vd_core::law::centrifugal(turn, at));
    let push = hold
        .to_array()
        .map(|c| (c * DRIVE_UNITS_PER_MPS2).round() as i64);
    let a_res = DVec3::from_array(push.map(|u| u as f64 / DRIVE_UNITS_PER_MPS2)) - hold;
    let (mut hull, mut still) = (start, 0_u32);
    for tick in 0..TICKS {
        let next = advance_driven_between(
            &hull,
            push,
            [0; 3],
            None,
            &ambient,
            &Place::OPEN,
            (f64::from(tick) * dt, f64::from(tick + 1) * dt),
            dt,
        );
        still += u32::from(next.place() == hull.place());
        hull = next;
    }
    let t = f64::from(TICKS) * dt;
    let moved = hull.metres() - at;
    let expected_v = a_res * t;
    eprintln!(
        "G-HOVER (open loop, the game's step): residual {a_res:?} m/s2 (|a| {:.3e}); moved {:.4} mm {moved:?}; \
         end velocity {:?} um/s against a_res*T {:?} um/s; the place still in {still} of {TICKS} ticks",
        a_res.length(),
        moved.length() * 1.0e3,
        hull.vel_mps() * 1.0e6,
        expected_v * 1.0e6
    );
    assert!(
        a_res.abs().max_element() <= 0.5e-6,
        "the drive grid's residual"
    );
    assert!(
        moved.length() < 1.7e-3,
        "held within 1.7 mm: {} mm",
        moved.length() * 1.0e3
    );
    let bound = 0.01 * a_res.length() * t + f64::from(TICKS) * 0.5e-9;
    for axis in 0..3 {
        assert!(
            (hull.vel_mps()[axis] - expected_v[axis]).abs() <= bound,
            "axis {axis}: {} against {} m/s (bound {bound:e})",
            hull.vel_mps()[axis],
            expected_v[axis]
        );
    }
}

#[test]
fn g_level_a_giant_past_the_ladders_edge_stands_level_at_its_drawn_radius() {
    let (realm, seed, look_r, charter) = a_giant();
    let day = f64::from(charter.day_s.expect("the giant's told day"));
    let omega = std::f64::consts::TAU / day;
    let turn = DVec3::new(0.0, 0.0, omega);
    // The body starts as the shard starts it the tick its told charter lands: no body definition, no solve, and the
    // realm's field and level written into its world.
    let frame = vd_core::pose::FrameRef::PlanetCentered { planet_seed: seed };
    let mut world = body_world(realm, frame);
    let started = vd_bins::body_start::start_body(
        &mut world,
        realm,
        frame,
        Some(look_r),
        HOME_SEED,
        &charter,
        vd_terrain::par::Cores(1),
        &mut None,
    )
    .expect("the giant starts");
    assert!(started.body.is_none(), "the ladder refuses the giant");
    assert!(
        started.boot.is_none(),
        "a giant has no solid surface to solve"
    );
    assert!(
        !world.resource::<vd_sim::stub::stand::GroundComing>().0,
        "G-FINAL 12: no ground comes for a giant past the ladder's edge"
    );
    let level = world.resource::<vd_sim::stub::drive::RealmLevel>().0;
    assert_eq!(level, Some(look_r), "the giant's level is its drawn radius");
    let field = world
        .resource::<vd_sim::stub::drive::RealmField>()
        .0
        .clone()
        .expect("the giant's own pull");
    let realm_of = |level_m: Option<f64>| vd_sim::stub::drive::Ambient {
        field: Some(field.clone()),
        turn: Some(turn),
        level_m,
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    };
    let sideways = |ambient: &vd_sim::stub::drive::Ambient, r: DVec3| {
        let a = ambient.pull_at(r) + vd_core::law::centrifugal(turn, r);
        let up = r.normalize();
        (a - up * a.dot(up)).length()
    };
    let giant = realm_of(level);
    // On the drawn sphere: no sideways part, 10⁻¹² m/s².
    let mut worst = 0.0_f64;
    for lat_deg in (-90..=90).step_by(5) {
        for lon_deg in (0..360).step_by(30) {
            let r = on_sphere(
                look_r,
                f64::from(lat_deg).to_radians(),
                f64::from(lon_deg).to_radians(),
            );
            worst = worst.max(sideways(&giant, r));
        }
    }
    // 1 000 km over it at 45°: the plumb line bends by the closed form, 10⁻⁹ relative.
    let (s, c) = (
        std::f64::consts::FRAC_1_SQRT_2,
        std::f64::consts::FRAC_1_SQRT_2,
    );
    let high = on_sphere(look_r + 1.0e6, std::f64::consts::FRAC_PI_4, 0.0);
    let d = high.length();
    let bend = omega * omega * s * c * (d - look_r.powi(5) / d.powi(4));
    let high_reading = sideways(&giant, high);
    // The control: no level (as before PH12) — the sphere leans by `Ω²R/2` at 45°, 10⁻⁹ relative.
    let bare = realm_of(None);
    let r45 = on_sphere(look_r, std::f64::consts::FRAC_PI_4, 0.0);
    let lean = omega * omega * look_r * s * c;
    let lean_reading = sideways(&bare, r45);
    println!(
        "PH12 G-LEVEL on {realm}: the drawn radius {look_r:.0} m, the day {day:.0} s, the gravity word {} mm/s², \
         the density word {} kg/m³, the flags {:#x}; the sideways rest on the sphere {worst:.2e} m/s²; 1 000 km over \
         it at 45° {high_reading:.6e} m/s² against {bend:.6e}; the control at 45° {lean_reading:.6e} m/s² against \
         {lean:.6e}",
        charter.gravity_mm_s2, charter.bulk_density_kgm3, charter.flags
    );
    assert!(worst <= 1.0e-12, "the sideways rest {worst:e} m/s²");
    assert!(
        (high_reading - bend).abs() <= 1.0e-9 * bend,
        "the bend 1 000 km up {high_reading:e} against {bend:e}"
    );
    assert!(
        (lean_reading - lean).abs() <= 1.0e-9 * lean,
        "the control's lean {lean_reading:e} against {lean:e}"
    );
}

// ───────────── ★ RULING PH13: EVERY BODY WITH NO SOLID SURFACE STANDS LEVEL AT ITS DRAWN RADIUS ─────────────
//
// A body whose told charter states no solid surface (a gas planet) stands level at its own outline radius, with or
// without a body definition; a body with a solid surface keeps its datum plus its stated sea (PH-Q2). Read on THE world
// (SL5): every body of the home system (`physics_step1_plan.md` §3.20; each tolerance written before the run).

/// Every body of the home system: its realm, its planet seed, its outline radius and its told charter.
fn home_system_bodies() -> Vec<(RealmId, u64, f64, vd_core::look::BodyCharter)> {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let (regions, _) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let charters: BTreeMap<RealmId, vd_core::look::BodyCharter> =
        vd_physics::worldgen::charters_of_children(
            HOME_SEED,
            &config,
            &held,
            &lineage,
            HOME_SYSTEM,
        )
        .into_iter()
        .collect();
    regions
        .iter()
        .filter_map(|region| match (region.frame, region.look) {
            (
                vd_core::pose::FrameRef::PlanetCentered { planet_seed },
                Some(vd_core::geometry::Boundary::Shell { r }),
            ) => charters
                .get(&region.realm)
                .map(|charter| (region.realm, planet_seed, r, *charter)),
            _ => None,
        })
        .collect()
}

#[test]
fn g_level_every_body_with_no_solid_surface_stands_level_at_its_drawn_radius() {
    let (mut past_edge, mut under_edge, mut solid) = (0_u32, 0_u32, 0_u32);
    for (realm, seed, look_r, charter) in home_system_bodies() {
        let body = vd_terrain::BodyDefinition::from_seed(
            seed,
            look_r,
            vd_bins::facts_of_charter(&charter),
        );
        if vd_bins::body_start::solid_surface(&charter) {
            // A solid surface keeps PH-Q2's level: the datum plus the stated sea (here the home planet's 3 660 m).
            solid += 1;
            let sea = Some(3_660_000);
            assert_eq!(
                vd_bins::body_start::realm_level(body.as_ref(), Some(look_r), true, sea),
                body.as_ref()
                    .map(|b| b.radius_m() + 3_660.0)
                    .or(Some(look_r)),
                "{realm}: a solid surface keeps its datum and sea"
            );
            continue;
        }
        // A gas planet starts as the shard starts it.
        let frame = vd_core::pose::FrameRef::PlanetCentered { planet_seed: seed };
        let mut world = body_world(realm, frame);
        let started = vd_bins::body_start::start_body(
            &mut world,
            realm,
            frame,
            Some(look_r),
            HOME_SEED,
            &charter,
            vd_terrain::par::Cores(1),
            &mut None,
        )
        .expect("a gas planet starts");
        assert!(started.boot.is_none(), "{realm}: no solid surface to solve");
        assert!(
            !world.resource::<vd_sim::stub::stand::GroundComing>().0,
            "G-FINAL 12, {realm}: no ground comes for a body with no solid surface"
        );
        let level = world.resource::<vd_sim::stub::drive::RealmLevel>().0;
        assert_eq!(
            level,
            Some(look_r),
            "{realm}: the level is the drawn radius"
        );
        let field = world
            .resource::<vd_sim::stub::drive::RealmField>()
            .0
            .clone()
            .expect("the body's own pull");
        // ★ THE CALL SITE READS THE TOLD WORD (PH15): the field `start_body` installs is the point pull of the charter's
        // `G·M` word, bit for bit (G-ONE-GM checks that word against the star system's).
        let at = DVec3::new(look_r, 0.0, 0.0);
        assert_eq!(
            field.at(at, 0.0),
            vd_core::law::point_mass_pull(vd_core::law::gm_of_word(charter.gm_m3_s2), at),
            "{realm}: the realm's own pull is its told G·M word"
        );
        let omega = std::f64::consts::TAU / f64::from(charter.day_s.expect("a told day"));
        let turn = DVec3::new(0.0, 0.0, omega);
        let realm_of = |level_m: Option<f64>| vd_sim::stub::drive::Ambient {
            field: Some(field.clone()),
            turn: Some(turn),
            level_m,
            density_kgpm3: 0.0,
            medium: None,
            now_s: 0.0,
        };
        let sideways = |ambient: &vd_sim::stub::drive::Ambient, r: DVec3| {
            let a = ambient.pull_at(r) + vd_core::law::centrifugal(turn, r);
            let up = r.normalize();
            (a - up * a.dot(up)).length()
        };
        let gas = realm_of(level);
        let mut worst = 0.0_f64;
        for lat_deg in (-90..=90).step_by(5) {
            for lon_deg in (0..360).step_by(30) {
                let r = on_sphere(
                    look_r,
                    f64::from(lat_deg).to_radians(),
                    f64::from(lon_deg).to_radians(),
                );
                worst = worst.max(sideways(&gas, r));
            }
        }
        assert!(
            worst <= 1.0e-12,
            "{realm}: the sideways rest {worst:e} m/s²"
        );
        // The control: PH12's rule (the datum) on a gas planet under the ladder's edge leans by the closed form.
        let control = body.as_ref().map(|b| {
            let r0 = b.radius_m();
            let r45 = on_sphere(look_r, std::f64::consts::FRAC_PI_4, 0.0);
            let lean = (omega * omega * 0.5 * (look_r - r0.powi(5) / look_r.powi(4))).abs();
            let reading = sideways(&realm_of(Some(r0)), r45);
            assert!(
                (reading - lean).abs() <= 1.0e-9 * lean,
                "{realm}: the datum's lean {reading:e} against {lean:e}"
            );
            (r0, reading)
        });
        match control {
            Some(_) => under_edge += 1,
            None => past_edge += 1,
        }
        println!(
            "PH13 G-LEVEL on {realm}: the drawn radius {look_r:.0} m, the gravity word {} mm/s², the density word {} \
             kg/m³; the sideways rest on the drawn sphere {worst:.2e} m/s²; the control (the datum, its lean at 45°) \
             {control:?}",
            charter.gravity_mm_s2, charter.bulk_density_kgm3
        );
    }
    println!(
        "PH13: {solid} solid bodies, {under_edge} gas planets under the ladder's edge, {past_edge} past it"
    );
    // The world holds both kinds of gas planet, so both paths ran.
    assert!(past_edge >= 1, "a gas planet past the ladder's edge");
    assert!(under_edge >= 1, "a gas planet under the ladder's edge");
    assert!(solid >= 1, "a body with a solid surface");
}

/// ★ G-ONE-GM (rulings PH-Q5, PH15; `physics_step1_plan.md` §3.8): for EVERY bodied child of the home system, the
/// child's own realm and the star system read the same `G·M`, bit for bit. Each side through its own boot path: the
/// child's `G·M` word from the charter the star system states to it, its own pull through `with_own_body` (what
/// `start_body` installs), its outline radius from its OWN forest (what its shard reads as `own_look_r`); the star
/// system's from `field_masses_of`. The pull at the child realm's bound is the same vector on both sides; the realm's
/// pull at its outline stays inside its gravity word's floor; each moon's closed form reads its planet within one
/// rounding of the planet's word.
#[test]
fn g_one_gm_every_child_and_the_star_system_read_one_gm() {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let system = field_masses_of(HOME_SEED, &config, &held, &lineage, HOME_SYSTEM);
    let told: BTreeMap<RealmId, vd_core::look::BodyCharter> =
        vd_physics::worldgen::charters_of_children(
            HOME_SEED,
            &config,
            &held,
            &lineage,
            HOME_SYSTEM,
        )
        .into_iter()
        .collect();
    assert_eq!(
        system.children.len(),
        24,
        "the home system's 23 bodies and its star (PH16)"
    );
    let _ = star_of(&system);
    let mut bodies = 0;
    for (realm, system_gm, _) in system
        .children
        .iter()
        .filter(|(r, ..)| told.contains_key(r))
    {
        bodies += 1;
        let own_held = BTreeSet::from([*realm]);
        let own_lineage = BTreeSet::from([GALAXY, HOME_SYSTEM]);
        let (own_regions, _) =
            shard_boot_world(HOME_SEED, &config, &own_held, *realm, &own_lineage);
        let look_r = own_regions
            .iter()
            .find(|r| r.realm == *realm)
            .and_then(|r| match r.look {
                Some(vd_core::geometry::Boundary::Shell { r }) => Some(r),
                _ => None,
            })
            .expect("a body's own outline");
        let charter = told.get(realm).expect("the star system states its charter");
        let own_gm = vd_core::law::gm_of_word(charter.gm_m3_s2);
        assert_eq!(
            own_gm.to_bits(),
            system_gm.to_bits(),
            "{realm:?}: the realm's G·M {own_gm:e} against the star system's {system_gm:e}"
        );
        // The pull 4.73 radii out (the home planet's bound over its radius): one vector on both sides.
        let at = DVec3::new(0.6, -0.48, 0.64) * (4.73 * look_r);
        let own = vd_bins::with_own_body(None, charter.gm_m3_s2).at(at, 0.0);
        let parent = vd_core::law::point_mass_pull(*system_gm, at);
        assert_eq!(own, parent, "{realm:?}: the pull at the bound");
        // ★ PH15's bound (§3.8, written before the run): the realm's pull at its outline radius lies at or above its
        // gravity word less one rounding of the `G·M` word, and under the word plus 1 mm/s² — the word's own floor.
        let surface_mm = vd_bins::with_own_body(None, charter.gm_m3_s2)
            .at(DVec3::new(0.0, 0.0, look_r), 0.0)
            .length()
            * 1_000.0;
        let word = f64::from(charter.gravity_mm_s2);
        println!(
            "{realm:?}: the gravity word {word} mm/s², the realm's pull at its outline {surface_mm:.4} mm/s² ({:+.3e})",
            (surface_mm - word) / word
        );
        assert!(
            surface_mm >= word - 1_000.0 / (look_r * look_r),
            "{realm:?}: {surface_mm} under the word {word}"
        );
        assert!(
            surface_mm < word + 1.0,
            "{realm:?}: {surface_mm} past the word {word}'s floor"
        );
    }
    assert_eq!(bodies, 23, "every body with a told charter");
    // ★ PH15: each moon's closed form reads `μ = G × its planet's mass`; the planet's told word lies within one rounding
    // under it, so a hull on a moon's orbit and the moon feel one planet.
    let (_, movers) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let mut moons = 0;
    for (moon, motion) in &movers {
        let (Some(host), Some(orbit)) = (primary_of(motion), satellite_orbit(motion)) else {
            continue;
        };
        let mu = vd_physics::celestial::G * orbit.central_mass;
        let word = vd_core::law::gm_of_word(told.get(&host).expect("the host's charter").gm_m3_s2);
        assert!(
            mu - word >= 0.0,
            "{moon:?} about {host:?}: μ {mu:e} against the word {word:e}"
        );
        assert!(
            mu - word < 1.0,
            "{moon:?} about {host:?}: μ {mu:e} against the word {word:e}"
        );
        moons += 1;
    }
    assert_eq!(moons, 14, "the home system's moons");
}

/// The primary a satellite's motion orbits, through a turning wrapper.
fn primary_of(motion: &vd_physics::motion::Motion) -> Option<RealmId> {
    match motion {
        vd_physics::motion::Motion::Satellite { about, .. } => Some(*about),
        vd_physics::motion::Motion::Turning { path, .. } => primary_of(path),
        _ => None,
    }
}

/// The orbit a satellite's motion runs about its primary, through a turning wrapper.
fn satellite_orbit(
    motion: &vd_physics::motion::Motion,
) -> Option<vd_physics::celestial::OrbitalElements> {
    match motion {
        vd_physics::motion::Motion::Satellite { orbit, .. } => Some(*orbit),
        vd_physics::motion::Motion::Turning { path, .. } => satellite_orbit(path),
        _ => None,
    }
}

/// ★ A READING FOR G-SEAM (`physics_step1_plan.md` §3.9 and §3.21; §6 question 2), not a gate: what a hull's
/// acceleration steps by when it crosses a body realm's bound, the two `G·M` now one (S1.3) — for EVERY bodied child of
/// the home system, the planets' bounds and the moons' own. A body's realm holds its own pull in a frame that moves by
/// its closed form: a planet's a Kepler orbit about the star, a moon's its planet's row plus a two-body orbit about the
/// planet's centre (`Motion::Satellite`, the barycentre's wobble left out). The star system holds the star, every planet
/// and every moon. So the step at a bound is exactly three parts: the star's tide across the bound, the other bodies'
/// tides across it, and what the frame's acceleration lacks of the field at the body's centre (a moon's closed form reads
/// `G × mass` for its planet, the field the planet's told word: one rounding apart since PH15, so a moon's frame lacks
/// almost only its sibling moons' pull). Read over each bound's sphere (400 directions plus the bound's points nearest
/// to and farthest from every other body), at instants over the moons' longest period
/// and over each moon period the body takes part in; each row beside its cause's closed form at the nearest approach.
#[test]
#[ignore = "a reading for the owner (G-SEAM at every bound), not a gate: cargo test -p vd-bins --test one_law_field -- --ignored g_seam_reading"]
#[allow(clippy::too_many_lines)]
fn g_seam_reading_the_step_at_every_bodys_bound() {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([HOME_SYSTEM]);
    let lineage = BTreeSet::from([GALAXY]);
    let masses = field_masses_of(HOME_SEED, &config, &held, &lineage, HOME_SYSTEM);
    let (regions, movers) = shard_boot_world(HOME_SEED, &config, &held, HOME_SYSTEM, &lineage);
    let movers: BTreeMap<RealmId, vd_physics::motion::Motion> = movers.into_iter().collect();
    let field = vd_bins::field_of_parent(&masses, &movers).expect("a star system has a field");
    let (star, star_at) = star_of(&masses);
    assert_eq!(
        star_at,
        DVec3::ZERO,
        "the star fixed at the system's centre"
    );
    let told: BTreeMap<RealmId, vd_core::look::BodyCharter> =
        vd_physics::worldgen::charters_of_children(
            HOME_SEED,
            &config,
            &held,
            &lineage,
            HOME_SYSTEM,
        )
        .into_iter()
        .collect();
    // The bodies that move (the star is fixed at the centre).
    let bodies: Vec<(RealmId, f64)> = masses
        .children
        .iter()
        .filter(|(_, _, at)| at.is_none())
        .map(|(r, gm, _)| (*r, *gm))
        .collect();
    let gm_of = |realm: RealmId| {
        bodies
            .iter()
            .find(|(r, _)| *r == realm)
            .map(|(_, gm)| *gm)
            .expect("a body's G·M")
    };
    let bound_of = |realm: RealmId| {
        regions
            .iter()
            .find(|r| r.realm == realm)
            .and_then(|r| match r.shape {
                vd_core::geometry::Boundary::Shell { r } => Some(r),
                _ => None,
            })
            .expect("a body's bound")
    };
    let centre = |realm: RealmId, secs: f64| {
        movers[&realm]
            .state_at(secs)
            .anchor()
            .delta_m(LatticePos::ORIGIN, Tier::Fine)
    };
    let moons_of = |host: RealmId| -> Vec<RealmId> {
        bodies
            .iter()
            .filter(|(m, _)| primary_of(&movers[m]) == Some(host))
            .map(|(m, _)| *m)
            .collect()
    };
    let longest = bodies
        .iter()
        .filter_map(|(m, _)| satellite_orbit(&movers[m]).map(|e| e.period()))
        .fold(0.0_f64, f64::max);
    let dirs: Vec<DVec3> = (0..400)
        .map(|i| {
            let z = 1.0 - (f64::from(i) + 0.5) / 200.0;
            let phi = f64::from(i) * core::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
            let s = (1.0 - z * z).sqrt();
            DVec3::new(s * phi.cos(), s * phi.sin(), z)
        })
        .collect();
    println!(
        "the moons' longest period {longest:.0} s; per body 64 instants over it and 64 over each moon period it takes part in"
    );
    let mut worst = (0.0_f64, HOME_PLANET);
    for (body, body_gm) in &bodies {
        let bound = bound_of(*body);
        let host = primary_of(&movers[body]);
        // The moon periods this body takes part in: its own moons', or its own as a moon.
        let periods: Vec<f64> = moons_of(*body)
            .iter()
            .chain(host.iter().map(|_| body))
            .filter_map(|m| satellite_orbit(&movers[m]).map(|e| e.period()))
            .collect();
        let times: Vec<f64> = core::iter::once(longest)
            .chain(periods.iter().copied())
            .flat_map(|span| (0..64).map(move |k| span * f64::from(k) / 64.0))
            .collect();
        // At the step's largest point: the step, and its three parts (the star's tide, the other bodies' tides and the
        // largest of them, what the frame lacks at the centre).
        let mut at_max = (0.0_f64, 0.0_f64, 0.0_f64, *body, 0.0_f64, 0.0_f64);
        // The largest step of the tides alone (what stays when the frame lacks nothing at the centre).
        let mut tides_alone = 0.0_f64;
        for secs in &times {
            let p0 = centre(*body, *secs);
            let others: Vec<(RealmId, f64, DVec3)> = bodies
                .iter()
                .filter(|(o, _)| o != body)
                .map(|(o, gm)| (*o, *gm, centre(*o, *secs)))
                .collect();
            let dt = 60.0;
            let frame = (movers[body].state_at(secs + dt).velocity
                - movers[body].state_at(secs - dt).velocity)
                / (2.0 * dt);
            let at_centre = others.iter().fold(
                vd_core::law::point_mass_pull(star, p0),
                |pull, (_, gm, c)| pull + vd_core::law::point_mass_pull(*gm, p0 - *c),
            );
            // The bound's points nearest every other body and farthest from it (on a moon, the far side from its
            // host is where the host's tide and the frame's lack point the same way).
            let toward: Vec<DVec3> = others
                .iter()
                .flat_map(|(_, _, c)| {
                    let d = (*c - p0).normalize();
                    [d, -d]
                })
                .collect();
            for d in dirs.iter().chain(toward.iter()) {
                let p = *d * bound;
                let x = p0 + p;
                let star_tide = vd_core::law::point_mass_pull(star, x)
                    - vd_core::law::point_mass_pull(star, p0);
                let tides: Vec<(RealmId, DVec3)> = others
                    .iter()
                    .map(|(o, gm, c)| {
                        (
                            *o,
                            vd_core::law::point_mass_pull(*gm, x - *c)
                                - vd_core::law::point_mass_pull(*gm, p0 - *c),
                        )
                    })
                    .collect();
                let tide_sum = tides.iter().fold(DVec3::ZERO, |s, (_, t)| s + *t);
                let lack = at_centre - frame;
                let step = star_tide + tide_sum + lack;
                tides_alone = tides_alone.max((star_tide + tide_sum).length());
                if step.length() > at_max.0 {
                    let (by, by_tide) = tides
                        .iter()
                        .map(|(o, t)| (*o, t.length()))
                        .fold((*body, 0.0_f64), |a, b| if b.1 > a.1 { b } else { a });
                    at_max = (
                        step.length(),
                        star_tide.length(),
                        tide_sum.length(),
                        by,
                        by_tide,
                        lack.length(),
                    );
                }
                // The parts sum to the star system's field less the realm's own (the field's own sum, checked).
                let sys = others.iter().fold(
                    vd_core::law::point_mass_pull(star, x)
                        + vd_core::law::point_mass_pull(*body_gm, p),
                    |pull, (_, gm, c)| pull + vd_core::law::point_mass_pull(*gm, x - *c),
                );
                let whole = sys - frame - vd_core::law::point_mass_pull(*body_gm, p);
                assert!(
                    // Relative, with a floor of a few roundings of the largest term (the own pull, ~1.3 m/s²).
                    (whole - step).length() <= 1.0e-9 * whole.length() + 1.0e-14,
                    "{body:?} at {secs} s: the parts {step:?} against the whole {whole:?}"
                );
            }
        }
        // The star system's real field agrees with the sum (one point, the first instant).
        let x = centre(*body, 0.0) + dirs[7] * bound;
        let real = field.at(x, 0.0);
        let sum = bodies
            .iter()
            .fold(vd_core::law::point_mass_pull(star, x), |pull, (o, gm)| {
                pull + vd_core::law::point_mass_pull(*gm, x - centre(*o, 0.0))
            });
        assert!((real - sum).length() <= 1.0e-12 * real.length(), "{body:?}");
        // THE CLOSED FORM of the largest cause at its nearest approach: a moon's whole pull at its host's bound
        // (`GM_m/(q − b)²`), the host's tide at a moon's bound (`GM_h/(q − b)² − GM_h/q²`), the star's tide at a
        // planet's bound at perihelion (`GM_☉/(d − b)² − GM_☉/d²`).
        let moon_pull = moons_of(*body)
            .iter()
            .map(|m| {
                let e = satellite_orbit(&movers[m]).expect("a moon's orbit");
                let q = e.sma * (1.0 - e.ecc);
                gm_of(*m) / ((q - bound) * (q - bound))
            })
            .fold(0.0_f64, f64::max);
        // The host's tide on the near side and on the far side of a moon's bound, at the moon's periapsis.
        let (host_near, host_far) = host.map_or((0.0, 0.0), |h| {
            let e = satellite_orbit(&movers[body]).expect("a moon's orbit");
            let q = e.sma * (1.0 - e.ecc);
            (
                gm_of(h) / ((q - bound) * (q - bound)) - gm_of(h) / (q * q),
                gm_of(h) / (q * q) - gm_of(h) / ((q + bound) * (q + bound)),
            )
        });
        let star_tide_closed = movers[&host.unwrap_or(*body)]
            .kepler_elements()
            .map_or(0.0, |e| {
                let d = e.sma * (1.0 - e.ecc);
                star / ((d - bound) * (d - bound)) - star / (d * d)
            });
        let (step, star_part, tides_part, by, by_tide, lack) = at_max;
        let own_at_bound = body_gm / (bound * bound);
        println!(
            "{body:?} word {} host {host:?} bound {:.0} km: STEP {step:.3e} m/s² ({:.2} % of its own pull there) = the star's \
             tide {star_part:.3e} + the other bodies' tides {tides_part:.3e} (the largest {by:?} {by_tide:.3e}) + the \
             frame's lack {lack:.3e}; THE TIDES ALONE at most {tides_alone:.3e} ({:.2} %); CLOSED FORMS at the nearest \
             approach: a moon's whole pull {moon_pull:.3e}, the host's tide near {host_near:.3e} and far {host_far:.3e}, \
             the star's tide {star_tide_closed:.3e}",
            told[body].gravity_mm_s2,
            bound / 1000.0,
            100.0 * step / own_at_bound,
            100.0 * tides_alone / own_at_bound,
        );
        if step > worst.0 {
            worst = (step, *body);
        }
    }
    for (moon, _) in bodies
        .iter()
        .filter(|(m, _)| primary_of(&movers[m]).is_some())
    {
        let e = satellite_orbit(&movers[moon]).expect("a moon's orbit");
        println!(
            "  moon {moon:?} about {:?}: periapsis {:.0} km, apoapsis {:.0} km, period {:.0} s",
            primary_of(&movers[moon]),
            e.sma * (1.0 - e.ecc) / 1000.0,
            e.sma * (1.0 + e.ecc) / 1000.0,
            e.period()
        );
    }
    println!(
        "THE WORST STEP: {:.3e} m/s² at {:?}'s bound",
        worst.0, worst.1
    );
    assert!(worst.0.is_finite() && worst.0 > 0.0);
}
