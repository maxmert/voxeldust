//! ★ G-CLEAR-STEP (F8-17a, rule (k); rulings PH55 and PH83; the step 1 plan's §3.127; each gate and its prediction were written before its run): A BODY
//! THAT IS CLEAR OF ITS FLOOR READS NONE, AND ITS MOTION IS THE SAME TO THE BIT.
//!
//! WHY. The law's step read a body's floor at its start and at its end, however high the body flew: 41 us for a ship over solved ground, and 141 in
//! orbit. A hundred ships in orbit took 14 ms of each tick of their planet's computer.
//!
//! THE RIG. The one of G-GROUND-WAITS: a crate, a walker and a hull over the home planet's ball, through the shard's own schedule. The ball of the one
//! rig says that it stands under a body, as exactly as a ground can say it, or not before the body is some metres over it. The ball of the other one
//! says nothing, so each floor is read: the path that each body must take.

use super::ground_waits::{DROP, FALL, FLY, both, floors, radii, records, two, walker};
use super::loose::{GRANT_TICK, LooseRig, debris};
use super::rest::{Ball, HOME_LEVEL_M, Shared};
use super::*;
use crate::stub::stand::{BodyFloor, PointFloor};
use std::cell::Cell;
use std::sync::Arc;
use vd_core::law::ContactFloor;

/// How far the lowest of the three stands over its floor, metres.
fn lowest_m(rig: &LooseRig) -> f64 {
    let is = records(rig);
    let [radii, floors] = [radii(&is), floors(&is)];
    let over = [0, 1, 2].map(|n| radii[n] - floors[n]);
    over.into_iter().fold(f64::INFINITY, f64::min)
}

/// ★ G-CLEAR-STEP 1, on two shard kinds. A crate falls from 30 m, a hull from 50 m; a walker walks, or falls 40 m with no suit, or flies at 40 m in
/// its suit. The one ball says that it is under a body as soon as it is, or from 6 m on. For 400 ticks, through each fall, touch and rest:
/// 1. Each of the three is bit for bit where it is over the ball that says nothing.
/// 2. In a tick in which all three are clear at its start and at its end the ball is asked for no floor. Over the other one each of them
///    reads two at least.
///
/// PREDICTED before its run: PASSES. On the text before: item 2 FAILS in the first such tick.
#[test]
fn g_clear_step_a_body_over_its_ground_reads_no_floor_and_moves_the_same() {
    let cases = [(FALL, false), (DROP, true), (FLY, true)];
    let cases = cases
        .into_iter()
        .flat_map(|case| [(case, 0.0), (case, 6.0)]);
    for ((over, flies), from_m) in cases {
        let ends = [system_kind(), planet_kind()].map(|kind| {
            let mut rigs = two(kind, over);
            rigs[0].ball.says_it_is_under(from_m);
            let mut clear = 0;
            for now in GRANT_TICK + 1..=GRANT_TICK + 400 {
                let was_m = lowest_m(&rigs[0]);
                let before = rigs.each_ref().map(|rig| rig.ball.floors_read());
                both(&mut rigs, now);
                let is = rigs.each_ref().map(records);
                assert_eq!(is[0], is[1], "{kind:?}, tick {now}");
                let read = [0, 1].map(|n| rigs[n].ball.floors_read() - before[n]);
                assert!(read[0] <= read[1], "{kind:?}, tick {now}: {read:?}");
                // (The hull stands at its berth until the realm's first look at its ground.)
                let is_clear = was_m.min(lowest_m(&rigs[0])) > from_m + 0.1;
                let is_clear = is_clear & (now > GRANT_TICK + 5);
                let asked = [read[0] == 0, read[1] >= 2 * (15 + 15 + 1)];
                assert_eq!(
                    asked.map(|is_so| is_so | !is_clear),
                    [true; 2],
                    "{now}: {read:?}"
                );
                clear += u32::from(is_clear);
            }
            assert_eq!(clear > 20, flies, "{kind:?}: {clear} ticks in the clear");
            records(&rigs[0])
        });
        assert_eq!(ends[0], ends[1], "G-IDENTICAL");
    }
}

/// ★ G-CLEAR-STEP 2, on two shard kinds: ONE STEP FROM THE CLEAR INTO THE GROUND LANDS. The crate and the walker of the first gate come down at 5 km/s:
/// at the start of a step they are clear, and at its end they would stand some 60 m under the plain. So the floor of the start, which nobody read,
/// is read behind the step, and each of them comes down on the plain, bit for bit as over the ball that says nothing, for 60 ticks.
///
/// PREDICTED before its run: PASSES. Where the start's floor is not read behind the step, they fly through the planet.
#[test]
fn g_clear_step_one_that_comes_out_of_the_clear_in_one_step_lands() {
    let ends = [system_kind(), planet_kind()].map(|kind| {
        let mut rigs = two(kind, DROP);
        rigs[0].ball.says_it_is_under(0.0);
        for now in GRANT_TICK + 1..=GRANT_TICK + 5 {
            both(&mut rigs, now);
        }
        let vel = DVec3::Y * -5_000.0;
        for rig in &mut rigs {
            let mut owned = rig.rig.world.resource_mut::<OwnedTransients>();
            let falls = *owned.0.get(&debris(1)).expect("the crate falls");
            let pose = StampedPose { vel, ..falls.pose };
            let _ = owned.0.insert(debris(1), Transient { pose, ..falls });
            walker(rig).pose.vel = vel;
        }
        for now in GRANT_TICK + 6..=GRANT_TICK + 65 {
            both(&mut rigs, now);
            let is = rigs.each_ref().map(records);
            assert_eq!(is[0], is[1], "{kind:?}, tick {now}");
        }
        let is = records(&rigs[0]);
        let [radii, floors] = [radii(&is), floors(&is)];
        let over_m = [0, 1].map(|n| radii[n] - floors[n]);
        assert!(
            over_m.iter().all(|over_m| over_m.abs() < 0.01),
            "{over_m:?}"
        );
        is
    });
    assert_eq!(ends[0], ends[1], "G-IDENTICAL");
}

/// ★ G-CLEAR-STEP 3, on two shard kinds: A CLEAR BODY WAITS FOR NO GROUND, AND ONE THAT IS NOT CLEAR WAITS AS BEFORE (rule W). The ground under the three
/// leaves the memory for two ticks while they fall. While it is on its way it does not say that it stands under anybody, so each of the three waits
/// and takes its steps behind it, bit for bit as over the ball that says nothing; and the statistic counts the same waits.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_clear_step_a_ground_that_is_on_its_way_says_nothing() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, DROP);
        rigs[0].ball.says_it_is_under(0.0);
        for now in GRANT_TICK + 1..=GRANT_TICK + 200 {
            if now == GRANT_TICK + 20 {
                rigs.iter().for_each(|rig| rig.ball.goes_to_disk(2, 2));
            }
            both(&mut rigs, now);
            let is = rigs.each_ref().map(records);
            assert_eq!(is[0], is[1], "{kind:?}, tick {now}");
        }
        let waits = rigs.each_ref().map(|rig| rig.stats().ground_waits);
        assert_eq!(waits, [6, 6], "{kind:?}");
    }
}

/// ★ G-CLEAR-STEP 4: WHERE A BODY AND A THING ARE CLEAR. Not where the ground says nothing; not within the contact's slop of the floor, where they
/// touch it; and not at the realm's very centre, where no direction points up.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_clear_step_what_touches_its_floor_is_not_clear() {
    let ball = Arc::new(Ball::default());
    let ground = Shared(Arc::clone(&ball));
    let of_body = BodyFloor {
        ground: &ground,
        shape: Boundary::Shell { r: 1.0 },
        facing: None,
        clearance_m: 0.0,
        friction: false,
        comes: Cell::default(),
    };
    let of_point = PointFloor {
        ground: &ground,
        comes: Cell::default(),
    };
    // (How high the lowest point of each stands: the body reaches a metre below its centre.)
    let clear = |over_m: f64| {
        let at = [1.0, 0.0].map(|reach_m| DVec3::Y * (HOME_LEVEL_M + reach_m + over_m));
        [of_body.is_clear(at[0]), of_point.is_clear(at[1])]
    };
    assert_eq!(clear(50.0), [false; 2], "the ball says nothing yet");
    ball.says_it_is_under(0.0);
    assert_eq!(clear(50.0), [true; 2]);
    let slop_m = vd_core::law::CONTACT_SLOP_M;
    assert_eq!(clear(1.5 * slop_m), [true; 2]);
    assert_eq!(clear(0.5 * slop_m), [false; 2], "it touches its floor");
    let centre = [
        of_body.is_clear(DVec3::ZERO),
        of_point.is_clear(DVec3::ZERO),
    ];
    assert_eq!(centre, [false; 2]);
    assert_eq!(ball.floors_read(), 0, "a question reads no floor");
}
