//! ★ G-CHARTER-WAITS (F8-16c, rule C-3; rulings PH55 and PH83; the step 1 plan's §3.126; D-PHYS-1 (iiiiiiiiiii) and (ss); each
//! gate and its prediction were written before its run): A PLANET THAT DID NOT HEAR ITS CHARTER STEPS NOBODY.
//!
//! WHY. A planet's computer knows what pulls in its realm, and its ground, from its charter alone, and the star system tells it.
//! Between the start of that computer and the charter each body in flight flew straight on, with no pull and no ground: some
//! ticks on a good line, and for as long as the cut lasts on a cut one. Now the ground of such a realm is on its way (rule W,
//! F8-15d): no body takes a step, and behind the charter each one takes the steps that it missed.
//!
//! THE RIG. The home planet's realm of the gates of rule W (`ground_waits`), and a second one that knows its charter all the time:
//! the path that each body must take.

use super::ground_waits::{DROP, FALL, both, one, places, records, three, two};
use super::long_gap::{Thing, record_of, the_crate, the_hull, word_that_gives};
use super::loose::{GRANT_TICK, LooseRig, home_regions};
use super::rest::{GAME_DT, HOME_LEVEL_M};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{RealmField, RealmLevel};
use crate::stub::stand::{Ground, GroundComing, GroundSource, ground_here};

/// What its charter gives a planet's realm: its pull, its level and its ground.
struct Charter {
    field: RealmField,
    level: RealmLevel,
    ground: GroundSource,
}

/// The realm is as at the start of its computer: it is a body's, and it did not hear its charter. What the charter will give it.
fn starts_again(rig: &mut LooseRig) -> Charter {
    let world = &mut rig.rig.world;
    world.insert_resource(GroundComing(true));
    Charter {
        field: std::mem::take(&mut *world.resource_mut::<RealmField>()),
        level: std::mem::take(&mut *world.resource_mut::<RealmLevel>()),
        ground: std::mem::take(&mut *world.resource_mut::<GroundSource>()),
    }
}

/// The star system told the charter. (A planet with no solid surface gets no ground, and none comes.)
fn hears(rig: &mut LooseRig, charter: Charter) {
    let world = &mut rig.rig.world;
    world.insert_resource(charter.field);
    world.insert_resource(charter.level);
    world.insert_resource(charter.ground);
    world.insert_resource(GroundComing(false));
}

/// ★ G-CHARTER-WAITS 1, on two shard kinds. A crate, a walker and a hull are over the home planet's plain for 30 ticks. Then the
/// planet's computer starts again, and its charter comes 1, 5 or 20 ticks later.
/// 1. Until then each of the three stays as it was, bit for bit, its stamp too.
/// 2. From the tick after, each is bit for bit where the same body is in a realm that knew the charter all the time, through its
///    fall, its touch and its rest, 400 ticks long.
/// 3. The statistic counts three waits a tick, and none in the other rig.
///
/// The same over a planet with no solid surface: the three fall through its cloud tops as in the other rig.
///
/// PREDICTED before the build: FAILS at item 1, at the first tick (each flies straight on).
#[test]
fn g_charter_waits_a_body_takes_no_step_before_its_planet_knows_what_pulls_there() {
    let tapes = [1, 5, 20]
        .into_iter()
        .flat_map(|late| [(late, FALL, true), (late, DROP, true), (late, DROP, false)]);
    for (late, over, is_solid) in tapes {
        let ends = [system_kind(), planet_kind()].map(|kind| {
            let mut rigs = two(kind, over);
            let from = GRANT_TICK + 30;
            for now in GRANT_TICK + 1..=from {
                both(&mut rigs, now);
            }
            for rig in rigs.iter_mut().filter(|_| !is_solid) {
                rig.rig.world.insert_resource(GroundSource::default());
            }
            let was = records(&rigs[0]);
            assert_eq!(was, records(&rigs[1]), "{kind:?}: before");
            let charter = starts_again(&mut rigs[0]);
            for now in from + 1..=from + late {
                both(&mut rigs, now);
                let is = records(&rigs[0]);
                assert_eq!(is, was, "{kind:?}, {late} ticks late, tick {now}: it waits");
            }
            hears(&mut rigs[0], charter);
            for now in from + late + 1..=from + late + 400 {
                both(&mut rigs, now);
                assert_eq!(
                    records(&rigs[0]),
                    records(&rigs[1]),
                    "{kind:?}, {late} ticks late, solid {is_solid}, tick {now}: the path of the other rig"
                );
            }
            assert_eq!(
                rigs.each_ref().map(|rig| rig.stats().ground_waits),
                [3 * late, 0]
            );
            records(&rigs[0])
        });
        assert_eq!(ends[0], ends[1], "G-IDENTICAL");
    }
}

/// Each thing of the second gate, where the realm holds it: the player with its up, the crate and the hull.
type Held = (
    Option<(StampedPose, DVec3)>,
    Option<StampedPose>,
    Option<AuthoredMotion>,
);

/// What the realm of `rig` holds of them.
fn held(rig: &LooseRig) -> Held {
    let world = &rig.rig.world;
    let player = world.resource::<Dots>().0.get(&SESSION);
    let hulls = world.resource::<MovingChildren>();
    (
        player.map(|dot| (dot.pose, dot.up)),
        rig.moving_pose(the_crate()).or(rig.still_pose(the_crate())),
        hulls.motion_of(RealmId::Ship(the_hull())),
    )
}

/// ★ G-CHARTER-WAITS 2, on two shard kinds. A planet's computer starts, and before it heard its charter a player whose suit holds
/// them, a player who falls, a crate and a hull come in, each in a run of its own, 60 m over the plain at 3.6 m/s. The charter
/// comes with the word that gives them to the planet's computer, or 1, 5 or 20 ticks behind it. Required: from the charter on each
/// one is bit for bit where it is in a realm that knew the charter all the time, for 150 ticks.
///
/// **Example.** A planet's computer crashed, and a new one starts. The orchestrator brings the player who stood there back to it
/// before the star system told it what the planet is. The player hangs for a quarter of a second, and then falls as they fell.
///
/// PREDICTED before the build: FAILS from the first tick behind the charter on (the thing flew straight on until then).
#[test]
fn g_charter_waits_whoever_comes_in_before_the_charter_falls_as_the_planet_pulls() {
    let things = [Thing::Player, Thing::Faller, Thing::Crate, Thing::Hull];
    let runs = things
        .into_iter()
        .flat_map(|thing| [0, 1, 5, 20].map(|late| (thing, late)));
    for (thing, late) in runs {
        let ends = [system_kind(), planet_kind()].map(|kind| {
            let regions = || home_regions().with_own_realm(OWN_REALM);
            let mut rigs = [(); 2].map(|()| LooseRig::home_with(kind, regions()));
            let charter = starts_again(&mut rigs[0]);
            let lands = GRANT_TICK + 10;
            let record = StampedPose {
                vel: DVec3::new(3.0, -2.0, 0.0),
                ..StampedPose::at_rest(
                    config().frame,
                    DVec3::Y * (HOME_LEVEL_M + 60.0),
                    UniverseTick(lands),
                )
            };
            let given = lands + 1;
            let mut late_rig_hears = Some(charter);
            for now in GRANT_TICK + 1..=given + late + 150 {
                if now == given + late {
                    late_rig_hears
                        .take()
                        .into_iter()
                        .for_each(|charter| hears(&mut rigs[0], charter));
                }
                for rig in &mut rigs {
                    let words = [
                        (now + 2 == lands).then(|| open_input_slot(SESSION, GATEWAY, 5)),
                        (now + 1 == lands).then(|| adopted_head(Fence(2))),
                        (now == lands).then(|| record_of(thing, OWN_REALM, record)),
                        (now == given).then(|| word_that_gives(&rig.rig, thing)),
                    ];
                    let _ = rig.tick_with(now, words.into_iter().flatten().collect());
                }
                let behind = now.saturating_sub(given + late);
                let same = (now < given + late) | (held(&rigs[0]) == held(&rigs[1]));
                assert!(
                    same,
                    "{kind:?}, {thing:?}, {late} ticks late, {behind} ticks behind the charter: {:?} for {:?}",
                    held(&rigs[0]),
                    held(&rigs[1])
                );
            }
            held(&rigs[0])
        });
        assert_eq!(ends[0], ends[1], "G-IDENTICAL");
        let landed = [
            ends[0].0.is_some(),
            ends[0].1.is_some(),
            ends[0].2.is_some(),
        ];
        assert!(
            landed.contains(&true),
            "{thing:?}: (the fixture) it came in"
        );
    }
}

/// ★ G-CHARTER-WAITS 4: which ground a realm's bodies are stepped over: the realm's own where it holds one; the one that is on its
/// way where a body's realm knows neither its ground nor what pulls there; else none (a first solve runs, or no ground comes).
/// The one on its way holds nothing: no radius, no patch, no grip, no news, and it is final nowhere.
#[test]
fn g_charter_waits_only_a_bodys_realm_that_knows_no_pull_has_a_ground_on_its_way() {
    let here = |is_here: bool, comes: bool, pulls: bool| {
        let ball = || Box::new(super::rest::Shared(std::sync::Arc::default())) as Box<dyn Ground>;
        let own = is_here.then(ball);
        let field = RealmField(pulls.then(super::rest::home_field));
        let source = GroundSource(own);
        let ground = ground_here(&source, &GroundComing(comes), &field);
        ground.map(|ground| {
            ground.keep(&[1], &[]);
            (
                (ground.radius_m(DVec3::Y), ground.read(DVec3::Y, 0.0)),
                (ground.patches(DVec3::Y).len(), ground.changed().len()),
                (ground.grip(DVec3::Y) > 0.0, ground.final_at(DVec3::Y)),
            )
        })
    };
    let level = Some(HOME_LEVEL_M);
    let own = Some(((level, (level, false)), (1, 0), (true, true)));
    let on_its_way = Some(((None, (None, true)), (0, 0), (false, false)));
    for (is_here, comes, pulls, want) in [
        (true, false, true, own),
        (true, true, false, own),
        (false, true, false, on_its_way),
        (false, true, true, None),
        (false, false, true, None),
        (false, false, false, None),
    ] {
        assert_eq!(
            here(is_here, comes, pulls),
            want,
            "{is_here} {comes} {pulls}"
        );
    }
}

/// ★ G-CHARTER-WAITS 3, on two shard kinds. The charter comes 40 ticks later than the ledger's window is long: the cable between the
/// star system's computer and the planet's is out. Each of the three stays where it was for all of that time. Then it goes on from
/// there with one ordinary step, and no missed tick is caught up, as behind each other wait for a ground (rule W).
///
/// PREDICTED before the build: FAILS at the first tick.
#[test]
fn g_charter_waits_behind_a_long_cut_a_body_goes_on_from_where_it_was() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = three(kind, DROP);
        let of_rig = rig.rig.world.resource::<StubConfig>();
        let late = u64::from(crate::stub::placement_window_ticks(of_rig)) + 40;
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            one(&mut rig, now);
        }
        let was = records(&rig);
        let charter = starts_again(&mut rig);
        for now in from + 1..=from + late {
            one(&mut rig, now);
            assert_eq!(records(&rig), was, "{kind:?}, tick {now}: it waits");
        }
        hears(&mut rig, charter);
        let back = from + late + 1;
        one(&mut rig, back);
        let is = records(&rig);
        let speeds = [was.crate_.vel, was.walker.vel, was.hull.vel_mps()].map(DVec3::length);
        for ((before, after), speed) in places(&was).into_iter().zip(places(&is)).zip(speeds) {
            let moved_m = before.distance(after);
            let step_m = speed * GAME_DT;
            assert!(
                (step_m - 1.0e-2..=step_m + 1.0e-2).contains(&moved_m) & (step_m > 0.05),
                "{kind:?}: {moved_m} m in one step at {speed} m/s"
            );
        }
        assert_eq!(rig.stats().ground_waits, 3 * late, "{kind:?}");
    }
}
