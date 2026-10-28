//! ★ B136's FENCE (the star system's physics, ruling B136; its design §3.7): a realm's shard evaluates the motion of its
//! DIRECT CHILDREN and nothing else — never its own orbit or spin, never an ancestor's. Only the star system sets where a
//! planet is and how it turns; the planet is told (SL1 clause 2) and never computes it (clause 3).
//!
//! Measured on THE world (SL5): the home planet's shard's mover roster is EMPTY — the star system authors its moon too
//! (ruling B137 Q2) — and every mover of a shard is a direct child of the realm it hosts; the OBSERVED-FAILING CONTROL is the same question asked of the star system's shard, whose roster does
//! hold the home planet's orbit — so the check can see a planet's own elements wherever they are.

use std::collections::BTreeSet;
use vd_core::pose::RealmId;
use vd_core::worldgen::{GALAXY, HOME_PLANET, HOME_SYSTEM};
use vd_physics::worldgen::{HOME_SEED, UniverseConfig, shard_boot_world};

/// The realms whose motion a shard hosting `hosted` evaluates, and the direct children its own region set names.
fn movers_and_children(
    hosted: RealmId,
    lineage: &BTreeSet<RealmId>,
) -> (BTreeSet<RealmId>, BTreeSet<RealmId>) {
    let config = UniverseConfig::world(vd_bins::DEV.move_speed, vd_bins::DEV.tick_dt);
    let held = BTreeSet::from([hosted]);
    let (rows, movers) = shard_boot_world(HOME_SEED, &config, &held, hosted, lineage);
    let children = rows
        .iter()
        .filter(|r| r.parent == Some(hosted))
        .map(|r| r.realm)
        .collect();
    (
        movers.into_iter().map(|(realm, _)| realm).collect(),
        children,
    )
}

#[test]
fn a_planets_shard_evaluates_its_childrens_motion_and_never_its_own() {
    let (movers, children) =
        movers_and_children(HOME_PLANET, &BTreeSet::from([GALAXY, HOME_SYSTEM]));
    // ★ THE STAR SYSTEM AUTHORS THE MOON (ruling B137 Q2), so the planet's shard evaluates no motion at all.
    assert!(
        movers.is_empty(),
        "the home planet authors no motion: {movers:?}"
    );
    assert!(
        movers.is_subset(&children),
        "every mover is a direct child: {movers:?} against {children:?}"
    );
    for own_or_ancestor in [HOME_PLANET, HOME_SYSTEM, GALAXY] {
        assert!(
            !movers.contains(&own_or_ancestor),
            "the planet's shard evaluates {own_or_ancestor:?}'s motion"
        );
    }
    // THE CONTROL: the star system's shard evaluates the home planet's orbit, so the question above can say yes.
    let (system_movers, system_children) =
        movers_and_children(HOME_SYSTEM, &BTreeSet::from([GALAXY]));
    assert!(
        system_movers.contains(&HOME_PLANET),
        "the star system authors its planet's motion"
    );
    assert!(
        system_movers.contains(&RealmId::Planet(vd_terrain::home::HOME_MOON_SEED)),
        "and its planet's moon's"
    );
    assert!(system_movers.is_subset(&system_children));
    assert!(!system_movers.contains(&HOME_SYSTEM));
}

/// ★ B140's SOURCE FENCE (the star system's physics, design §11.6): the serving code — the shard binary and the body start
/// it calls — names no call that derives a realm's OWN charter or evaluates an orbit; a realm's charter reaches it only as
/// its parent's told statement (`ToldCharter`), and the only charters the shard computes are its CHILDREN's
/// (`charters_of_children`). The scan's control: a planted line naming a forbidden call is caught.
#[test]
fn the_serving_code_derives_no_charter_and_evaluates_no_orbit_of_its_own() {
    const FORBIDDEN: &[&str] = &[
        "boot_charter",
        "body_charter_in_subtree",
        "orbital_state",
        "kepler_elements",
        "home_orbit",
        "home_system_world",
        "moving_children_for",
        "all_movers",
    ];
    let offenders = |source: &str| -> Vec<String> {
        source
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .flat_map(|line| {
                FORBIDDEN
                    .iter()
                    .filter(move |name| line.contains(*name))
                    .map(move |name| format!("{name}: {}", line.trim()))
            })
            .collect()
    };
    // THE CONTROL: a planted line is caught, so the scan below can fail.
    assert_eq!(
        offenders("    let charter = vd_bins::boot_charter(seed, &held, own, 1.0, 0.05, &lineage);"),
        vec![
            "boot_charter: let charter = vd_bins::boot_charter(seed, &held, own, 1.0, 0.05, &lineage);"
                .to_owned()
        ]
    );
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    for file in ["src/bin/shard.rs", "src/body_start.rs"] {
        let source =
            std::fs::read_to_string(root.join(file)).expect("the serving source is readable");
        assert!(
            source.lines().count() > 100,
            "{file}: the scan read almost nothing"
        );
        assert_eq!(
            offenders(&source),
            Vec::<String>::new(),
            "{file} derives a realm's own charter or evaluates an orbit — B140: a realm is TOLD what it is and how it \
             moves (its parent's `PlacementTold`), it never computes it"
        );
    }
}
