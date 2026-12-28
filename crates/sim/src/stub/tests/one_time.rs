//! ★ F8-16b's GATES AT A REALM'S COMPUTER: EACH THING TAKES THE UNIVERSE'S TICKS, AND A TIME THAT IT DID NOT LIVE IS A PAUSE
//! BESIDE THE BODY THAT HOLDS IT (rulings PH42, PH55 and PH83; the step 1 plan's §3.124 part A2, rules 3 and 5; every gate and
//! every tolerance written before its run).
//!
//! The rig is System 7 with its star, and a planet that goes round the star at 30 km/s. Beside the planet, 30 000 km from its
//! centre, fly a player whose suit is off, a player whose suit holds, a crate and a hull. The star pulls each of them twice as
//! hard as the planet does, and the planet holds them all the same: the star pulls the planet as hard.
//!
//! **Example.** The line between System 7's computer and the orchestrator is cut for some seconds. When System 7 goes on, each
//! of the four is where it was beside the planet.

use super::long_gap::{
    F, PLANET, PLANET_FRAME, PLANET_R_M, Thing, flies_from, holds_the_crate, in_system_7,
    in_the_planets_frame, lands, leaves_at, record_of, secs, seen_from_the_planet, system_rig_with,
    the_crate, the_hull, the_record_leaves, tick_to, window_of, word_that_gives, words,
};
use super::resume::window_opens;
use super::*;
use crate::stub::drive::{RealmBodies, RealmField};
use crate::stub::pause::RealmPause;
use std::sync::Arc;
use vd_core::law::{Bodies, BodiesFn, FieldFn, point_mass_pull};
use vd_core::placement::PlacementBook;

/// The planet's way round the star: how far from it (metres), and how fast (m/s).
const ORBIT_M: f64 = 1.0e9;
const ORBIT_MPS: f64 = 30_000.0;
/// The `G·M` of the planet, like the home planet's, and of the star, which keeps the planet on that circle (m³/s²).
const PLANET_GM: f64 = 9.818 * 6.4e6 * 6.4e6;
const STAR_GM: f64 = ORBIT_MPS * ORBIT_MPS * ORBIT_M;
/// How far the planet's realm reaches from its centre (metres).
pub(super) const BOUND_M: f64 = 3.0e7;
/// The things of these gates.
pub(super) const THINGS: [Thing; 4] = [Thing::Faller, Thing::Player, Thing::Crate, Thing::Hull];

/// The planet's place in System 7 at `at_s` seconds.
fn orbit(at_s: f64) -> FramePlacement {
    let (sin, cos) = (at_s * ORBIT_MPS / ORBIT_M).sin_cos();
    let centre =
        LatticePos::from_metres(DVec3::new(cos, 0.0, sin) * ORBIT_M, config().frame.tier());
    FramePlacement {
        origin_cell: centre.cell(),
        origin: centre.offset(),
        velocity: DVec3::new(-sin, 0.0, cos) * ORBIT_MPS,
        orientation: DQuat::IDENTITY,
        angular_velocity: DVec3::ZERO,
    }
}

/// The planet's centre at `at_s` seconds, metres from the star.
fn centre(at_s: f64) -> DVec3 {
    let here = orbit(at_s);
    LatticePos::at(here.origin_cell, here.origin).delta_m(LatticePos::ORIGIN, config().frame.tier())
}

/// System 7's computer, of `kind`: its realm granted, the star and the planet in its field, and the body that holds a thing
/// by the law itself.
pub(super) fn rig(kind: NodeKind) -> Rig {
    rig_ahead(kind, 0)
}

/// [`rig`] in which the planet is where it is `ahead` ticks later.
fn rig_ahead(kind: NodeKind, ahead: u64) -> Rig {
    rig_with(kind, ahead, None)
}

/// The station of the gates below.
const STATION: RealmId = RealmId::Station(9);

/// [`rig_ahead`] with a `station` that stands in System 7: its place, metres from the star, and how far its realm reaches from
/// there (metres).
fn rig_with(kind: NodeKind, ahead: u64, station: Option<(DVec3, f64)>) -> Rig {
    // (The beat goes into the rig's configuration, so the realm's book and its steps have one window.)
    let beat = StubConfig {
        realm_recheck_interval: 2,
        ..config()
    };
    let mut rig = system_rig_with(kind, beat);
    let ahead_s = secs(ahead);
    let own = region(config().realm, Some(ROOT_REALM), DVec3::ZERO, 1.0e12);
    let planet = region_framed(
        PLANET,
        Some(config().realm),
        DVec3::ZERO,
        BOUND_M,
        PLANET_FRAME,
    );
    let docks = FrameRef::StationLocal { station_seed: 9 };
    let station = station
        .map(|(at, reach_m)| region_framed(STATION, Some(config().realm), at, reach_m, docks));
    let realms = [root_region(), own, planet].into_iter().chain(station);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(realms.collect())
        .with_moving_children(
            [(
                PLANET,
                MotionFn(Arc::new(move |at_s| orbit(at_s + ahead_s))),
            )]
            .into(),
        )
        .with_own_realm(config().realm);
    let bodies = move |at_s: f64| {
        let planet = centre(at_s + ahead_s);
        [
            (RealmId::Star(7), STAR_GM, DVec3::ZERO),
            (PLANET, PLANET_GM, planet),
        ]
    };
    let pull = move |at: DVec3, at_s: f64| -> DVec3 {
        let pulls = bodies(at_s).map(|(_, gm, from)| point_mass_pull(gm, at - from));
        pulls.into_iter().sum()
    };
    let sky = move |at_s: f64| Bodies::new(&bodies(at_s));
    let world = &mut rig.world;
    world.insert_resource(RealmField(Some(FieldFn(Arc::new(pull)))));
    world.insert_resource(RealmBodies(Some(BodiesFn(Arc::new(sky)))));
    rig
}

/// The thing leaves the planet's realm at 6 m/s: its record of the tick F, in the planet's frame.
fn leaves() -> StampedPose {
    in_the_planets_frame(BOUND_M + 120.0, 6.0)
}

/// One tick of `rig` in which the universe goes on by `by` ticks, to the tick `to`.
pub(super) fn goes(
    rig: &mut Rig,
    by: u64,
    to: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    rig.world.resource_mut::<ClockSample>().elapsed = by;
    tick_to(rig, to, inbound)
}

/// Where the thing is in System 7, how fast, and the tick that its place speaks at.
fn stands(rig: &Rig, thing: Thing) -> (LatticePos, DVec3, u64) {
    let of = |pose: &StampedPose| (pose.pos, pose.vel, pose.universe_tick.0);
    match thing {
        Thing::Player | Thing::Faller => of(&rig.world.resource::<Dots>().0[&SESSION].pose),
        Thing::Crate => of(&rig.world.resource::<OwnedTransients>().0[&the_crate()].pose),
        Thing::Hull => {
            let hulls = rig
                .world
                .resource::<crate::stub::authored::MovingChildren>();
            let hull = hulls.motion_of(RealmId::Ship(the_hull()));
            let hull = hull.expect("System 7 moves the hull");
            let now = rig.world.resource::<ClockSample>().universe_tick;
            (hull.place(), hull.vel_mps(), now.0)
        }
    }
}

/// The same seen from the planet: metres from its centre, and m/s against it.
fn beside((place, vel, at): (LatticePos, DVec3, u64)) -> (DVec3, DVec3) {
    let here = orbit(secs(at));
    let centre = LatticePos::at(here.origin_cell, here.origin);
    (
        place.delta_m(centre, config().frame.tier()),
        vel - here.velocity,
    )
}

/// How far a row that speaks at the tick `at` stands from the place beside the planet to which the thing's own speed takes it
/// in `flown` ticks from its record on, metres.
fn off_its_way_m((place, vel, at): (LatticePos, DVec3, u64), flown: u64) -> f64 {
    let (leaves, flown_s) = (leaves(), secs(flown));
    let start = leaves.pos.delta_m(LatticePos::ORIGIN, leaves.frame.tier());
    let way = start + leaves.vel * flown_s;
    beside((place, vel, at)).0.distance(way)
}

/// ★ THE TRUTH of these gates: the same thing in a System 7 that never stood, `lived` ticks after its record, seen from the
/// planet at the tick `ends`. (It left the planet that much later, so its ticks are the last ones before `ends`.)
fn lived(kind: NodeKind, thing: Thing, (lived, ends): (u64, u64)) -> (DVec3, DVec3) {
    let ahead = ends - (F + lived);
    let mut rig = rig_ahead(kind, ahead);
    let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
    for t in F + 2..=F + lived {
        let _ = goes(&mut rig, 1, t, vec![]);
    }
    let (place, vel, at) = stands(&rig, thing);
    beside((place, vel, at + ahead))
}

/// ★ G-STEP-EACH-TICK (rule 3), two shard kinds: the clock of System 7's computer goes on by no tick, by one, two, three,
/// five and by a whole window in one tick of the computer. Required: each thing takes those ticks of the universe, so it is
/// where it is in a System 7 that ticks one by one, bit for bit, place and speed.
///
/// PREDICTED on the text before: FAILS for the two players: a player took one step in each tick of the computer, so over
/// these ticks a player is 25 steps behind the crate and the hull beside them.
///
/// **Example.** A player floats beside a cargo hull. System 7's computer reads a slow disk for 200 ms. Both go on by four
/// ticks at once. Before, the hull went on by four and the player by one: at 30 km/s round the star the hull was gone.
#[test]
fn g_step_each_tick_every_thing_takes_the_universes_ticks() {
    for kind in [system_kind(), planet_kind()] {
        let mut behind = Vec::new();
        for thing in THINGS {
            let runs = [true, false].map(|is_even| {
                let mut rig = rig(kind);
                let window = window_of(&rig);
                let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
                let mut now = F + 1;
                for by in [1, 0, 2, 3, 0, 0, 5, window, 1] {
                    let steps = if is_even {
                        vec![1; by as usize]
                    } else {
                        vec![by]
                    };
                    for step in steps {
                        now += step;
                        let _ = goes(&mut rig, step, now, vec![]);
                    }
                }
                stands(&rig, thing)
            });
            behind.extend((runs[0] != runs[1]).then_some((
                thing,
                beside(runs[0]),
                beside(runs[1]),
            )));
        }
        assert_eq!(
            behind,
            vec![],
            "{kind:?}: (the thing, tick by tick, and with the uneven clock)"
        );
    }
}

/// The page of System 7's book for the tick `t`.
fn page(rig: &Rig, t: u64) -> Option<PlacementBook> {
    let books = &rig.world.resource::<Placements>().0;
    let page = books.at(config().realm, UniverseTick(t));
    page.ok().cloned()
}

/// ★ G-PAGES (F8-16b, rule 3; FOUND by the long cuts on the real path; written before the cure), two shard kinds: A REALM'S
/// BOOK HAS A PAGE FOR EACH TICK OF ITS WINDOW. System 7's clock goes on by 1, 2, 5, 21 (one window), 22 and 100 ticks in one
/// tick of its computer, while System 7 lives and while it is paused. Required on the page of each of the last 21 ticks:
/// 1. the planet stands where it was at that tick, bit for bit;
/// 2. the hull that flies beside it stands where it stands on that page of a System 7 that ticks one by one, bit for bit, if
///    it lived the tick;
/// 3. and if it did not (System 7 is paused, or its computer hung for longer than a window), it stands beside the planet,
///    where it was in the last tick that it lived, to 1 mm.
///
/// PREDICTED on the text before: FAILS: the pages between are missing. (Of a paused System 7 that ticks one by one they are
/// there, and the hull stands still on them while the planet flies away: 1.5 km a tick.)
///
/// **Example.** System 7's computer reads a slow disk for a second, and in that second a player steps out of the planet's
/// realm. When the computer goes on, it knows where the planet was when the player left.
#[test]
fn g_pages_a_realm_has_a_page_for_each_tick_that_its_clock_went_over() {
    let hull = FrameRef::ShipLocal { ship: the_hull() };
    let seen = |page: &PlacementBook, t: u64| {
        let row = page.of(hull).expect("the hull is on the page");
        beside((LatticePos::at(row.origin_cell, row.origin), row.velocity, t)).0
    };
    for kind in [system_kind(), planet_kind()] {
        let mut wrong = Vec::new();
        let window = window_of(&rig(kind));
        let gaps = [1, 2, 5, window, window + 1, 100];
        for (paused, by) in [false, true]
            .into_iter()
            .flat_map(|paused| gaps.map(|by| (paused, by)))
        {
            let [mut rig, mut even] = [(), ()].map(|()| {
                let mut rig = rig(kind);
                let _ = lands(&mut rig, Thing::Hull, config().realm, leaves(), (F, F + 1));
                if paused {
                    lapses(&mut rig);
                    (0..12).for_each(|_| passes(&mut rig, 0, vec![]));
                }
                assert_eq!(rig.world.resource::<RealmPause>().is_paused(), paused);
                rig
            });
            let was = beside(stands(&rig, Thing::Hull)).0;
            let now = F + 1 + by;
            passes(&mut rig, by, vec![]);
            (0..by).for_each(|_| passes(&mut even, 1, vec![]));
            for t in (now - window).max(F + 2)..=now {
                let (Some(page), Some(by_one)) = (page(&rig, t), page(&even, t)) else {
                    wrong.push((paused, by, t, "no page", 0.0));
                    continue;
                };
                let planet = page.of(PLANET_FRAME);
                wrong.extend(
                    (planet != Some(orbit(secs(t)))).then_some((paused, by, t, "planet", 0.0)),
                );
                let lived = !paused & (by <= window);
                // (Behind a hang the hull takes the one step of now.)
                let steps = !paused & (by > window) & (t == now);
                let must = if steps {
                    self::lived(kind, Thing::Hull, (2, now)).0
                } else {
                    was
                };
                let off_m = seen(&page, t).distance(must);
                let is_right = if lived {
                    page.of(hull) == by_one.of(hull)
                } else {
                    off_m <= 1.0e-3
                };
                wrong.extend((!is_right).then_some((paused, by, t, "hull", off_m)));
            }
        }
        assert_eq!(
            wrong,
            vec![],
            "{kind:?}: (paused, ticks at once, the page, what is wrong, metres)"
        );
    }
}

/// ★ G-PAGES, THE COPY AT ITS SOURCE (F8-16b, rule 3 with rule 2 of part A; FOUND by the long cuts on the real path; written
/// before the cure), two shard kinds. A player floats down into the planet's realm out of System 7. The record leaves at the
/// tick F, and no word of the hand-over comes. System 7's clock stands at the tick F + 10 for some ticks and then goes on by
/// 22 ticks at once, so the window of the player's copy ends on the way, at F + 22. Required: from there on the copy stands
/// beside the planet where its window ended, to 1 mm.
///
/// PREDICTED on the text before: FAILS: 15 km off, the way of the planet from the end of the window to now.
///
/// **Example.** The line between System 7's computer and the orchestrator is cut for five seconds, and in that moment a player
/// steps down to the third planet. The player stands at the planet's edge and does not blink away into space.
#[test]
fn g_pages_a_copy_whose_window_ends_in_a_tick_that_the_clock_went_over_stands_at_the_seam() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = system_rig_with(kind, config());
        let comes = in_the_planets_frame(PLANET_R_M - 70.0, -6.0);
        let _ = the_record_leaves(&mut rig, PLANET, in_system_7(&comes));
        let mut off_m = Vec::new();
        let (mut now, window) = (F, window_of(&rig));
        for by in [[1; 10].as_slice(), &[0; 5], &[22], &[1; 5]].concat() {
            passes(&mut rig, by, vec![]);
            now += by;
            let pose = rig.world.resource::<Dots>().0[&SESSION].pose;
            let must = flies_from(&comes, F, (now - F).min(window));
            off_m.push(seen_from_the_planet(&pose, now).distance(must));
            assert_eq!(
                pose.universe_tick,
                UniverseTick(now),
                "{kind:?}: it speaks at now"
            );
        }
        assert!(
            off_m.iter().all(|off| *off <= 1.0e-3),
            "{kind:?}: metres off: {off_m:?}"
        );
    }
}

/// ★ G-PAGES, AN ARRIVAL WHOSE WORD COMES WITH THE JUMP (F8-16b, rule 3 with rule 4 of part A; FOUND by the long cuts on the
/// real path; written before the cure), two shard kinds. The record of a thing that left the planet lands in System 7 at the
/// tick F, and System 7's clock stands from there on. Then the clock goes on by 60 ticks at once, and in that same tick the
/// word comes that gives the thing to System 7. Required: the thing is where it is in a System 7 that ticks one by one: it
/// takes one window of steps, as its copy at the planet did; to 1 mm and 0.1 mm/s.
///
/// PREDICTED on the text before: FAILS for each thing: 6.3 m, the thing's own way of one window. (The oldest page that System
/// 7 had was the one of now, so the record counted as one of now, and the thing took no step.)
///
/// **Example.** A player floats out of the third planet at 6 m/s, and in that moment the line between System 7's computer and
/// the orchestrator is cut for five seconds. The sky changes behind the cut, and the player does not jump back 15 m.
#[test]
fn g_pages_an_arrival_whose_word_comes_with_the_jump_takes_its_window() {
    for kind in [system_kind(), planet_kind()] {
        let mut off = Vec::new();
        for thing in THINGS {
            let (mut rig, mut even) = (rig(kind), rig(kind));
            let realm = config().realm;
            let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
            let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
            let _ = tick_to(&mut rig, F, vec![record_of(thing, realm, leaves())]);
            (0..3).for_each(|_| passes(&mut rig, 0, vec![]));
            let word = word_that_gives(&rig, thing);
            passes(&mut rig, 60, vec![word]);
            let _ = lands(&mut even, thing, realm, leaves(), (F, F + 60));
            let [is, must] = [&rig, &even].map(|rig| beside(stands(rig, thing)));
            let (off_m, off_mps) = ((is.0 - must.0).length(), (is.1 - must.1).length());
            off.extend(((off_m > 1.0e-3) | (off_mps > 1.0e-4)).then_some((thing, off_m, off_mps)));
        }
        assert_eq!(off, vec![], "{kind:?}: (the thing, metres, m/s)");
    }
}

/// How far a thing stands off the truth: metres and m/s.
type Off = (Thing, u64, f64, f64);

/// A thing, for how long it stood, how it is seen from the planet, how many ticks it lived, and the tick of now.
type Seen = (Thing, u64, (DVec3, DVec3), (u64, u64));

/// The things that stand more than 1 mm, or go more than 0.1 mm/s, off the truth.
fn off_the_truth(kind: NodeKind, rows: Vec<Seen>) -> Vec<Off> {
    rows.into_iter()
        .filter_map(|(thing, stood, seen, ticks)| {
            let truth = lived(kind, thing, ticks);
            let (off_m, off_mps) = ((seen.0 - truth.0).length(), (seen.1 - truth.1).length());
            ((off_m > 1.0e-3) | (off_mps > 1.0e-4)).then_some((thing, stood, off_m, off_mps))
        })
        .collect()
}

/// ★ G-HANG-BESIDE (rules 3 and 5), two shard kinds: System 7's computer hangs for 23 ticks, one more than its window, and for
/// 100. Required: in the tick in which it goes on each thing is beside the planet where it was, plus the one step of that
/// tick, and it flies on from there; to 1 mm and 0.1 mm/s. (Over 100 ticks the planet flies 60 km, and its own speed turns by
/// 1.8 m/s.)
///
/// PREDICTED on the text before: FAILS for each thing: the players and the crate stand 60 km behind the planet at 100 ticks;
/// the hull took 101 steps in one tick, so it is 12 m farther from the planet than the others.
///
/// **Example.** System 7's computer stands for ten seconds while its disk is full. A player in a suit, a crate and a cargo
/// hull fly together over a planet. When the computer goes on they are together, over the planet.
#[test]
fn g_hang_beside_a_long_hang_leaves_each_thing_beside_its_planet() {
    for kind in [system_kind(), planet_kind()] {
        let mut rows = Vec::new();
        for (thing, stood) in THINGS
            .into_iter()
            .flat_map(|thing| [23, 100].map(|n| (thing, n)))
        {
            let mut rig = rig(kind);
            let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
            let now = F + 1 + stood + 1;
            let _ = goes(&mut rig, stood + 1, now, vec![]);
            let _ = goes(&mut rig, 1, now + 1, vec![]);
            let _ = goes(&mut rig, 1, now + 2, vec![]);
            rows.push((thing, stood, beside(stands(&rig, thing)), (1 + 3, now + 2)));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            off,
            vec![],
            "{kind:?}: (the thing, for how long, metres, m/s)"
        );
    }
}

/// System 7's computer, of `kind`, at the tick F - 9, with a ship of 200 m that flies past the planet at 1 km/s; and the
/// place and the motion at the tick F of a thing that flies 100 m from the ship's centre, as the ship does.
fn a_ship_flies_by(kind: NodeKind) -> (Rig, StampedPose) {
    let ship = RealmId::Ship(the_hull());
    let flies_by = StampedPose {
        vel: DVec3::new(1_000.0, 0.0, 0.0),
        universe_tick: UniverseTick(F - 10),
        ..leaves()
    };
    let state = vd_wire::intershard::ExteriorState {
        region: region(ship, None, DVec3::ZERO, 200.0),
        spin: DVec3::ZERO,
    };
    let envelope = InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: TransferId(3),
        universe_epoch: vd_core::EpochId(1),
        schema_version: vd_wire::intershard::TRANSFER_SCHEMA_VERSION,
        fence: Fence(2),
        step_id: STUB_CROSSING_STEP,
        class: DurabilityClass::Durable,
        payload: TransitionPayload::StubCrossing {
            entity: the_hull(),
            from_realm: PLANET,
            to_realm: config().realm,
            pose: flies_by,
            state: state.encode(),
        },
    });
    let with_the_ship = || {
        let mut rig = rig(kind);
        let _ = tick_to(
            &mut rig,
            F - 10,
            vec![wire_msg(ORCH, MsgClass::Saga, &envelope)],
        );
        let given = thing_is_mine(Thing::Hull).into_iter().collect();
        let _ = tick_to(&mut rig, F - 9, given);
        rig
    };
    let mut alone = with_the_ship();
    let _ = tick_to(&mut alone, F, vec![]);
    let (place, vel, _) = stands(&alone, Thing::Hull);
    let mut at_f = StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(F));
    (at_f.pos, at_f.vel) = (
        place.translated(DVec3::X * 100.0, config().frame.tier()),
        vel,
    );
    (with_the_ship(), at_f)
}

/// ★ G-HANG-BESIDE, THE COPY AT THE DOOR OF A SHIP (rules 3 and 5 with rule 2 of part A; FOUND by a control that no gate
/// caught; written before the cure), two shard kinds. A ship of 200 m flies past the planet at 1 km/s, and a player beside it
/// flies in through its door; ★ in a second story a crate. The record leaves, and one tick later System 7's computer hangs
/// for 100 ticks, longer than the window of the copy. Required: when System 7 goes on, and in the ticks behind, the copy
/// stands where it stood against the ship, to 1 mm.
///
/// PREDICTED on the text before: FAILS: the player's copy stands 50 m behind, one tick of the ship's own flight. (It went on
/// beside the planet up to now, and the ship took its step of now.) ★ For the crate it PASSES before b32 too: with no window
/// it takes the step of now as the ship does.
///
/// **Example.** A player boards a ship that flies over a planet, and System 7's computer reads a slow disk for five seconds.
/// The player stands in the door, and not 50 m behind the ship.
#[test]
fn g_hang_beside_a_copy_at_the_door_of_a_ship_stays_at_the_door() {
    let ship = RealmId::Ship(the_hull());
    for kind in [system_kind(), planet_kind()] {
        let mut off_m = Vec::new();
        for thing in [Thing::Player, Thing::Crate] {
            let (mut rig, at_f) = a_ship_flies_by(kind);
            let mut now = if thing == Thing::Player {
                let _ = the_record_leaves(&mut rig, ship, at_f);
                F
            } else {
                holds_the_crate(&mut rig, at_f);
                let grant = words(config().realm, ship).grant;
                assert_eq!(leaves_at(&mut rig, 1, vec![grant]).concat().len(), 1);
                F + 1
            };
            let in_the_door = [1, 101, 1, 1, 1].map(|by| {
                now += by;
                let _ = goes(&mut rig, by, now, vec![]);
                let (place, _, at) = stands(&rig, thing);
                assert_eq!(at, now, "{kind:?}, {thing:?}: it speaks at now");
                place.delta_m(stands(&rig, Thing::Hull).0, config().frame.tier())
            });
            off_m.push((thing, in_the_door.map(|at| at.distance(in_the_door[0]))));
        }
        let stays = |(_, off): &(Thing, [f64; 5])| off.iter().all(|off| *off <= 1.0e-3);
        assert!(
            off_m.iter().all(stays),
            "{kind:?}: metres from the door: {off_m:?}"
        );
    }
}

/// The realms that the things of one tick asked to go to.
pub(super) fn asks(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<RealmId> {
    let asked = to_orch(sent).into_iter().filter_map(|flow| match flow {
        InterShardFlow::CrossingRequest(asks) => Some(asks.to_realm),
        InterShardFlow::TransientCrossingRequest(asks) => Some(asks.to_realm),
        InterShardFlow::ExteriorCrossingRequest(asks) => Some(asks.to_realm),
        _ => None,
    });
    asked.collect()
}

/// Why a thing does not live a time, and for how many ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stood {
    /// System 7's computer hangs.
    Hangs(u64),
    /// System 7 pauses.
    Pauses(u64),
}

/// The times of the gate below. System 7's book has no page any more for the ticks before the long ones; for the ones before
/// the short pause it has.
const STOOD: [Stood; 3] = [Stood::Hangs(101), Stood::Pauses(100), Stood::Pauses(12)];

/// The thing flies beside the planet for ten ticks; then it does not live the time `stood`. Where the thing was in the last
/// tick that it lived, where it is when System 7 goes on, and what it asks for in the five ticks from there on.
fn carried(
    kind: NodeKind,
    thing: Thing,
    stood: Stood,
    station: Option<(DVec3, f64)>,
) -> ([DVec3; 2], Vec<RealmId>) {
    let (pauses, ticks) = match stood {
        Stood::Hangs(ticks) => (false, ticks),
        Stood::Pauses(ticks) => (true, ticks),
    };
    let mut rig = rig_with(kind, 0, station);
    let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
    (0..10).for_each(|_| passes(&mut rig, 1, vec![]));
    if pauses {
        lapses(&mut rig);
        passes(&mut rig, 1, vec![]);
        assert!(
            rig.world.resource::<RealmPause>().is_paused(),
            "System 7 pauses"
        );
    }
    let tier = config().frame.tier();
    let at = |rig: &Rig| stands(rig, thing).0.delta_m(LatticePos::ORIGIN, tier);
    let was = at(&rig);
    if pauses {
        (1..ticks).for_each(|_| passes(&mut rig, 1, vec![]));
    }
    let by = if pauses { 1 } else { ticks };
    let words = [Some(realm_is_mine()), thing_is_mine(thing)];
    let mut now = rig.world.resource::<ClockSample>().universe_tick.0 + by;
    let mut asked = asks(&goes(
        &mut rig,
        by,
        now,
        words.into_iter().flatten().collect(),
    ));
    let is = at(&rig);
    for _ in 0..4 {
        now += 1;
        asked.extend(asks(&goes(&mut rig, 1, now, vec![realm_is_mine()])));
    }
    ([was, is], asked)
}

/// ★ G-BESIDE-ASKS-NOTHING (rules 3 and 5; the gate of two controls that no gate caught), two shard kinds: a thing that did
/// not live a time, and that is beside its planet behind it, flew no way of its own in it. So the line of its next scan
/// begins where it is. System 7's computer hangs for 101 ticks, or System 7 pauses for 100, or for 12, and a station stands half
/// way between the places before and behind that time, 75 km from each, or 9 km. Required: no thing asks to go into the station.
/// The twin, in which the station stands where the thing is behind that time, asks for it.
///
/// PREDICTED: PASS. Without the rule each thing asks for the station that it never was in. ★ (The short pause was ADDED after a
/// control of the hull's line showed no red gate: behind the long times no page tells where the line begins, so a thing is asked
/// at its place alone, and the rule has nothing to do.)
///
/// **Example.** System 7's computer hangs for five seconds, and a cargo hull flies beside a planet at 30 km/s round the star.
/// A station stood on the planet's way. The hull does not dock at it.
#[test]
fn g_beside_a_thing_that_was_carried_asks_for_nothing_on_the_way() {
    for kind in [system_kind(), planet_kind()] {
        let mut seen = Vec::new();
        let cases = THINGS.into_iter().flat_map(|it| STOOD.map(|s| (it, s)));
        for (thing, stood) in cases.clone() {
            let ([was, is], none) = carried(kind, thing, stood, None);
            let (Stood::Hangs(ticks) | Stood::Pauses(ticks)) = stood;
            let (way_m, planet_m) = (was.distance(is), ORBIT_MPS * secs(ticks));
            assert!(
                (way_m / planet_m - 1.0).abs() < 0.05,
                "{thing:?}, {stood:?}: it went {way_m} m with the planet"
            );
            let reach_m = way_m / 7.5;
            let (_, between) = carried(kind, thing, stood, Some(((was + is) / 2.0, reach_m)));
            let (_, there) = carried(kind, thing, stood, Some((is, reach_m)));
            seen.push((thing, stood, none, between, there.contains(&STATION)));
        }
        let wanted = cases.map(|(thing, stood)| (thing, stood, vec![], vec![], true));
        assert_eq!(
            seen,
            wanted.collect::<Vec<_>>(),
            "{kind:?}: (the thing, why it stood, what it asks for: no station, one on the way, one at its place)"
        );
    }
}

/// ★ ONE WINDOW (rules 1 and 2): the universe's clock goes on, and is taken on, by as many ticks as a realm's book has pages.
/// So a thing never owes a step over a tick of which nobody knows where the bodies were. Both are read off the one number
/// that each program is told, for how many ticks a hand-over keeps a thing's place.
#[test]
fn g_one_window_the_clock_goes_as_far_as_a_realms_book() {
    let windows = [56, 76].map(|hold: u16| {
        let told = StubConfig {
            handoff_hold_ttl_ticks: hold.into(),
            ..config()
        };
        let clock = crate::rlm::ClockBounds::of_hold(hold.into(), 20);
        (
            clock.window_ticks,
            u64::from(crate::stub::placement_window_ticks(&told)),
        )
    });
    assert_eq!(
        windows,
        [(57, 57), (77, 77)],
        "(the clock's window, a book's pages)"
    );
}

/// The realm's lease lapses soon after its last confirmation.
fn lapses(rig: &mut Rig) {
    rig.world
        .resource_mut::<StubConfig>()
        .self_fence_grace_ticks = 5;
}

/// The words of the directory that give System 7's computer its realm back, and the thing itself.
fn realm_is_mine() -> Inbound {
    head(DirectoryKey::Realm(config().realm), SHARD, Fence(1))
}

/// The word of a directory that holds no record of System 7.
fn realm_has_no_record() -> Inbound {
    let head = DirectoryReply::Head {
        key: DirectoryKey::Realm(config().realm),
        record: None,
    };
    wire_msg(ORCH, MsgClass::Saga, &InterShardFlow::DirectoryReply(head))
}
fn thing_is_mine(thing: Thing) -> Option<Inbound> {
    let key = match thing {
        Thing::Player | Thing::Faller => DirectoryKey::Entity(SUBJECT),
        Thing::Hull => DirectoryKey::Ship(the_hull()),
        Thing::Crate => return None,
    };
    Some(head(key, SHARD, Fence(2)))
}

/// Whether System 7 pauses a second time, before the thing's own head came, and what begins that pause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Again {
    No,
    /// Its lease lapses once more, at the end of a tick.
    Lapses,
    /// Its own head comes with no record, two ticks behind the resume and before anything took its step.
    NoRecord,
}

/// One pause of System 7 with one thing in it: for how many ticks it stands (`stood`), how many ticks behind the resume the
/// thing's own head comes (`late`; a crate goes with its realm), and whether System 7 pauses a second time for as long.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pause {
    thing: Thing,
    stood: u64,
    late: u64,
    again: Again,
}

/// What a pause left: the thing seen from the planet, how many ticks it lived and the tick of now, and each row of the hull
/// that System 7 stated from the (last) resume on and that stood more than 1 m off the place to which the hull's own speed
/// takes it beside the planet: how many ticks behind the resume, and how far off (metres).
struct Left {
    seen: (DVec3, DVec3),
    ticks: (u64, u64),
    rows: Vec<(u64, f64)>,
}

/// The thing goes through the pause, and lives five more ticks behind its own head.
fn goes_through(kind: NodeKind, pause: Pause) -> Left {
    let Pause {
        thing,
        stood,
        late,
        again,
    } = pause;
    let mut rig = rig(kind);
    let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
    lapses(&mut rig);
    let window = window_of(&rig);
    let _ = goes(&mut rig, 1, F + 2, vec![]);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "{pause:?}: System 7 pauses"
    );
    assert_eq!(
        stands(&rig, thing).2,
        F + 2,
        "{pause:?}: it lived the tick of the pause"
    );
    let mut back = F + 2 + stood;
    for t in F + 3..back {
        let _ = goes(&mut rig, 1, t, vec![]);
    }
    if again != Again::No {
        let _ = goes(&mut rig, 1, back, vec![realm_is_mine()]);
        let mut silent = 0;
        while !rig.world.resource::<RealmPause>().is_paused() {
            silent += 1;
            let says = (again == Again::NoRecord) & (silent == 2);
            let said = says.then(realm_has_no_record).into_iter().collect();
            let _ = goes(&mut rig, 1, back + silent, said);
        }
        back += silent + stood;
        for t in back - stood + 1..back {
            let _ = goes(&mut rig, 1, t, vec![]);
        }
    }
    let mut far_rows = Vec::new();
    let ends = back + late + 5;
    for t in back..=ends {
        let mut words = vec![realm_is_mine()];
        words.extend((t == back).then(|| window_opens(WindowId(1))));
        words.extend((t == back + late).then(|| thing_is_mine(thing)).flatten());
        let sent = goes(&mut rig, 1, t, words);
        for (_, _, at, _, rows) in window_frames(&sent) {
            let hull = rows
                .iter()
                .find(|row| row.realm == RealmId::Ship(the_hull()));
            // It flew two ticks before the pause, and each tick since the resume: one window of them at most while it waits.
            // (RESTATED: the gate read its distance from the planet's centre alone, and a row one tick of the planet's way behind
            // the planet, 1.5 km, stands only 4 cm farther from it.)
            let flown = 2 + at.0.saturating_sub(back).min(window - 1);
            let far = hull.map(|row| off_its_way_m((row.pose.pos, row.pose.vel, at.0), flown));
            far_rows.extend(far.filter(|far| *far > 1.0).map(|far| (t - back, far)));
        }
    }
    // It lived the ticks since the resume, one window of them at most behind a late head: the tick of its head and the one
    // behind it close that window.
    let since = ends - back;
    let ticks = if thing == Thing::Crate {
        since
    } else {
        since.min(window + 4)
    };
    Left {
        seen: beside(stands(&rig, thing)),
        ticks: (2 + ticks, ends),
        rows: far_rows,
    }
}

/// ★ G-PAUSE-BESIDE (rule 5), two shard kinds: System 7 pauses for 10 ticks, and for 100, because its lease is not confirmed.
/// Its own head gives the realm back, and two ticks later the thing's own head gives the thing back (a crate goes with its
/// realm); in one case that head comes 20 ticks more than a window later. Required:
/// 1. The thing is beside the planet where it was when it lived its last tick. It lived the tick of the pause, and each tick
///    behind the resume, one window of them at most where its own head came later: whatever it is, so a crate, a hull and a
///    player that flew side by side fly side by side; to 1 mm and 0.1 mm/s.
/// 2. Each row of the hull that System 7 states from the resume on stands beside the planet too, where the hull's own speed
///    takes it, to 1 m. (Such a row knows no pull, and the star bends the planet's way by 0.5 m in one window. RESTATED: the
///    claim was 5 m and did not count the hull's own flight, 6 m/s, while a gateway's window lived for five ticks here. It
///    lives for one window more since the picture is one film.)
///
/// PREDICTED on the text before: FAILS for each thing: 6 km behind the planet at 10 ticks, 60 km at 100.
///
/// **Example.** The star system's computer loses the orchestrator for five seconds and pauses. A player who floats 200 km over
/// a planet floats 200 km over the planet when it goes on. Before, the planet was 150 km away.
#[test]
fn g_pause_beside_a_pause_leaves_each_thing_beside_its_planet() {
    for kind in [system_kind(), planet_kind()] {
        let (mut rows, mut shown) = (Vec::new(), Vec::new());
        let window = window_of(&rig(kind));
        let cases = [(10, 2), (100, 2), (10, window + 20)];
        for (thing, (stood, late)) in THINGS.into_iter().flat_map(|it| cases.map(|n| (it, n))) {
            let late = if thing == Thing::Crate { 2 } else { late };
            let left = goes_through(
                kind,
                Pause {
                    thing,
                    stood,
                    late,
                    again: Again::No,
                },
            );
            rows.push((thing, stood + late, left.seen, left.ticks));
            shown.extend(left.rows.into_iter().map(|row| (thing, stood, row)));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            (off, shown),
            (vec![], vec![]),
            "{kind:?}: (the thing, the ticks to its head, metres, m/s), and the hull's rows (…, (ticks behind the resume, m))"
        );
    }
}

/// ★ A REALM THAT PAUSES AGAIN BEFORE THE THING'S OWN HEAD CAME (rule 5), two shard kinds: System 7 pauses for 10 ticks, goes
/// on, and pauses again for 10: because its lease lapses once more, or because its own head comes with no record. Required:
/// the thing is beside the planet, and it lived none of the ticks between the two pauses (it waited for its lease in them);
/// a crate lived them. To 1 mm and 0.1 mm/s.
///
/// PREDICTED on the text before: FAILS for each thing, by 12 km and more. (The head with no record was ADDED after a control
/// showed no red gate: a copy that the first pause stopped lived the two ticks between the pauses in the second one's tick.)
///
/// **Example.** The line to the orchestrator comes back for half a second and goes again. The ship beside the planet is beside
/// the planet when the line is back for good.
#[test]
fn g_pause_beside_a_second_pause_before_its_lease_leaves_it_beside_its_planet() {
    for kind in [system_kind(), planet_kind()] {
        let mut rows = Vec::new();
        for (thing, (which, again)) in [Thing::Faller, Thing::Player, Thing::Hull]
            .into_iter()
            .flat_map(|it| [(0, Again::Lapses), (1, Again::NoRecord)].map(|how| (it, how)))
        {
            let pause = Pause {
                thing,
                stood: 10,
                late: 2,
                again,
            };
            let left = goes_through(kind, pause);
            rows.push((thing, which, left.seen, left.ticks));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            off,
            vec![],
            "{kind:?}: (the thing, 0 its lease lapses or 1 no record, metres, m/s)"
        );
    }
}

/// ★ A KEY IN THE TICK OF THE LEASE (rules 5 and 6; the gate of a control that no gate caught), two shard kinds: System 7 pauses for
/// ten ticks with a player who floats beside the planet. Its own head gives the realm back, and ten ticks later the player's own
/// head comes. In that tick the player presses `W`. Required: the player is at most one tick at the suit's cruise speed from where
/// the same player is who presses nothing. In the ticks before it this computer heard no key of theirs, so in them the player
/// floats.
///
/// PREDICTED: PASS. Without the rule the key acts in each of the eleven ticks, and the player is about 6 m farther.
///
/// **Example.** The line to the orchestrator comes back, and half a second later the word about the player. The player presses `W` in
/// that moment, and starts from where they float.
#[test]
fn g_pause_beside_a_key_in_the_tick_of_the_lease_acts_in_that_tick_alone() {
    for kind in [system_kind(), planet_kind()] {
        let mut cruise_mps = 0.0;
        let [rests, starts] = [false, true].map(|presses| {
            let mut rig = rig(kind);
            let _ = lands(
                &mut rig,
                Thing::Player,
                config().realm,
                leaves(),
                (F, F + 1),
            );
            lapses(&mut rig);
            (0..11).for_each(|_| passes(&mut rig, 1, vec![]));
            assert!(
                rig.world.resource::<RealmPause>().is_paused(),
                "System 7 pauses"
            );
            (0..10).for_each(|_| passes(&mut rig, 1, vec![realm_is_mine()]));
            let mut words = vec![realm_is_mine()];
            words.extend(thing_is_mine(Thing::Player));
            words.extend(presses.then(|| input_for(SESSION, 6, GATEWAY)));
            passes(&mut rig, 1, words);
            let dot = rig.world.resource::<Dots>().0[&SESSION];
            assert_eq!(dot.last_applied_seq, Some([5, 6][usize::from(presses)]));
            let suit = dot.walker().suit.expect("the player wears a suit");
            cruise_mps = suit.rating.cruise_mps;
            beside(stands(&rig, Thing::Player)).0
        });
        let (way_m, a_tick_m) = (rests.distance(starts), cruise_mps * config().tick_dt_s);
        assert!(
            (1e-3..=a_tick_m).contains(&way_m),
            "{kind:?}: the key took the player {way_m} m, and one tick is {a_tick_m} m"
        );
    }
}

/// One tick of System 7's computer in which the universe goes on by `by` ticks, by none where its clock stands.
fn passes(rig: &mut Rig, by: u64, inbound: Vec<Inbound>) {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    clock.elapsed = by;
    clock.universe_tick.0 += by;
    clock.local_tick.0 += 1;
    let _ = rig.tick(inbound);
}

/// ★ THE UNIVERSE'S CLOCK STANDS DURING THE PAUSE (rule 5; FOUND by G-ORCH-HANGS on the real path), two shard kinds: the
/// orchestrator hangs, so System 7's computer hears no tick and no word about its lease. System 7 pauses while its clock
/// stands, and its own head comes while the clock still stands. In the next tick the clock goes on by six ticks at once. The
/// thing's own head comes with the realm's, in the tick of those six, or two ticks behind them. Required: the pause took no
/// tick of the universe, so the thing lived each one, and it is beside the planet; to 1 mm and 0.1 mm/s.
///
/// PREDICTED on the text before: FAILS for the two players where their head comes last: each lacks the seven ticks before it,
/// 10.5 km. A player is left behind where its stamp is OLDER than the tick of the resume, and here the two are one tick. The
/// crate and the hull count their ticks by themselves, so they are right.
///
/// **Example.** The orchestrator reads a slow disk for eight seconds. The star system pauses, and the universe stands with it.
/// When the orchestrator goes on, the planet is beside the player. Before, it was 9 km ahead of them, for good.
#[test]
fn g_pause_beside_a_pause_in_which_the_clock_stands_leaves_each_thing_beside_its_planet() {
    for kind in [system_kind(), planet_kind()] {
        let mut rows = Vec::new();
        for (thing, late) in THINGS
            .into_iter()
            .flat_map(|thing| [0, 1, 3].map(|n| (thing, n)))
        {
            let mut rig = rig(kind);
            let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
            lapses(&mut rig);
            for _ in 0..12 {
                passes(&mut rig, 0, vec![]);
            }
            assert!(
                rig.world.resource::<RealmPause>().is_paused(),
                "System 7 pauses"
            );
            for (k, by) in [0, 6, 1, 1, 1, 1, 1, 1, 1].into_iter().enumerate() {
                let mut words = vec![realm_is_mine()];
                words.extend((k == late).then(|| thing_is_mine(thing)).flatten());
                passes(&mut rig, by, words);
            }
            let seen = stands(&rig, thing);
            assert_eq!(
                seen.2,
                F + 14,
                "{thing:?}: its place speaks at the tick of now"
            );
            rows.push((thing, late as u64, beside(seen), (14, F + 14)));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            off,
            vec![],
            "{kind:?}: (the thing, the ticks to its head, metres, m/s)"
        );
    }
}

/// ★ A REALM THAT PAUSES AT A WORD OF THE DIRECTORY (rule 5; FOUND by a reader), two shard kinds: System 7's own head comes
/// with no record, or it names another shard. Required: each thing took the step of that tick, the players as the crate and
/// the hull beside them; to 1 mm and 0.1 mm/s. (A realm that another shard holds lets its loose things go.)
///
/// PREDICTED on the text before: FAILS for the two players at each word, by 0.3 m, the step of that tick; and their places
/// speak one tick earlier. (Round the star the planet and the hull go 1.5 km in that tick.)
///
/// **Example.** The orchestrator lost its record of the star system, and says so. The star system stops in that tick, and a
/// player stops beside the ship that flies with them, and not one tick of its way behind it.
#[test]
fn g_pause_beside_a_realm_that_pauses_at_its_own_head_lives_that_tick() {
    let no_record = realm_has_no_record();
    let another = head(DirectoryKey::Realm(config().realm), DEST_NODE, Fence(2));
    let of_another = THINGS
        .into_iter()
        .filter(|thing| *thing != Thing::Crate)
        .map(|thing| (thing, 1, &another));
    let said = THINGS.into_iter().map(|thing| (thing, 0, &no_record));
    let said: Vec<_> = said.chain(of_another).collect();
    for kind in [system_kind(), planet_kind()] {
        let mut rows = Vec::new();
        for (thing, which, word) in said.clone() {
            let mut rig = rig(kind);
            let _ = lands(&mut rig, thing, config().realm, leaves(), (F, F + 1));
            let _ = goes(&mut rig, 1, F + 2, vec![word.clone()]);
            assert!(
                rig.world.resource::<RealmPause>().is_paused(),
                "System 7 pauses"
            );
            rows.push((thing, which, beside(stands(&rig, thing)), (2, F + 2)));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            off,
            vec![],
            "{kind:?}: (the thing, 0 no record or 1 another shard, metres, m/s)"
        );
    }
}

/// ★ THE COPY OF A PLAYER WHO LEFT BEFORE THE PAUSE (rule 5 with rule 2 of part A; FOUND by a reader), two shard kinds: a
/// player flies down into the planet. The record leaves at the tick F, and one tick later System 7 pauses for 100 ticks,
/// because its computer hears nobody. Then the realm's own head gives System 7 back, and the player's own head names the
/// planet's computer. Required: System 7's copy stands where it was beside the planet in its last tick, in the tick of that
/// head and in the four behind it; to 1 mm.
///
/// PREDICTED on the text before: FAILS, by about 118 km: the copy asked System 7's book where the planet was in the tick of the
/// pause, and the oldest page that the book still has speaks 79 ticks later.
///
/// **Example.** A player floats down to a planet, and in that moment the star system's computer is cut off from everybody for
/// five seconds. When the cable is back, a friend who floats there sees the player at the planet's edge until the planet's
/// own picture shows them. Before, the player was gone from there: 118 km away.
#[test]
fn g_pause_beside_the_copy_of_a_player_who_left_before_the_pause_stands_at_the_edge() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = rig(kind);
        let window = window_of(&rig);
        {
            let mut told = rig.world.resource_mut::<StubConfig>();
            (told.handoff_hold_ttl_ticks, told.rows_life_ticks) = (20, 256);
        }
        assert_eq!(window_of(&rig), window, "the hold is armed, one window");
        let planet = orbit(secs(F));
        let mut at_f = StampedPose::at_rest(config().frame, DVec3::ZERO, UniverseTick(F));
        at_f.pos = LatticePos::at(planet.origin_cell, planet.origin)
            .translated(DVec3::X * (BOUND_M - 70.0), config().frame.tier());
        at_f.vel = planet.velocity - DVec3::X * 6.0;
        let (entity, ..) = the_record_leaves(&mut rig, PLANET, at_f);
        lapses(&mut rig);
        let _ = goes(&mut rig, 1, F + 1, vec![]);
        assert!(
            rig.world.resource::<RealmPause>().is_paused(),
            "System 7 pauses"
        );
        let (was, _) = beside(stands(&rig, Thing::Player));
        for t in F + 2..=F + 100 {
            let _ = goes(&mut rig, 1, t, vec![]);
        }
        let off_m = [0, 1, 2, 3, 4].map(|k| {
            let taken = head(DirectoryKey::Entity(entity), DEST_NODE, Fence(2));
            let mut said = vec![realm_is_mine()];
            said.extend((k == 0).then_some(taken));
            let _ = goes(&mut rig, 1, F + 101 + k, said);
            let copy = rig.world.resource::<Dots>().0[&SESSION];
            assert!(!copy.authority.simulates(), "{kind:?}: a copy");
            let seen = stands(&rig, Thing::Player);
            assert_eq!(seen.2, F + 101 + k, "{kind:?}: it speaks at now");
            beside(seen).0.distance(was)
        });
        assert!(
            off_m.iter().all(|off| *off <= 1.0e-3),
            "{kind:?}: metres from where it was: {off_m:?}"
        );
    }
}

/// Whether System 7 says in `sent` that it took a crate over.
fn says_it_took_a_crate(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> bool {
    to_orch(sent).into_iter().any(|flow| {
        matches!(
            flow,
            InterShardFlow::TransferAck(TransferAck::PromoteProof {
                outcome: CopyOutcome::Promoted,
                ..
            })
        )
    })
}

/// ★ A CRATE THAT LANDS WHILE ITS NEW REALM IS PAUSED (rule 5; FOUND by a reader), two shard kinds. The record of a crate is
/// 100 ticks old when its batch lands, and System 7 is paused in that moment. System 7 goes on 10 ticks later, and 2 ticks
/// after that comes the word that gives the crate to System 7. In a second story that word comes 5 ticks before the resume
/// too. Required:
/// 1. The hand-over took one window of time from the crate, as it takes from each other thing (F8-16a), and the crate is
///    beside the planet; to 1 mm and 0.1 mm/s.
/// 2. A paused realm takes nothing over, a crate no more than a player: System 7 gives its answer behind the resume alone.
///
/// PREDICTED on the text before: FAILS. The crate took 10 ticks and not 29, one window and the eight behind the word, so it is
/// 5.7 m short: the resume read the time of its hand-over as time that it did not live. And System 7 answers in the pause.
///
/// **Example.** A player and a crate float side by side out of a planet's realm in the moment in which the star system's
/// computer loses the orchestrator. When the star system goes on, they are side by side.
#[test]
fn g_pause_beside_a_crate_that_lands_in_the_pause_is_beside_the_planet_that_it_left() {
    for kind in [system_kind(), planet_kind()] {
        let (mut rows, mut answered) = (Vec::new(), Vec::new());
        for given in [vec![112], vec![105, 112]] {
            let mut rig = rig(kind);
            lapses(&mut rig);
            let window = window_of(&rig);
            let _ = goes(&mut rig, 1, F, vec![]);
            assert!(
                rig.world.resource::<RealmPause>().is_paused(),
                "System 7 pauses"
            );
            let mut word = None;
            for k in 1..=120 {
                let mut said = Vec::new();
                let lands = || record_of(Thing::Crate, config().realm, leaves());
                said.extend((k == 100).then(lands));
                said.extend((k >= 110).then(realm_is_mine));
                said.extend(word.clone().filter(|_| given.contains(&k)));
                let sent = goes(&mut rig, 1, F + k, said);
                if k == 100 {
                    word = Some(word_that_gives(&rig, Thing::Crate));
                }
                answered.extend(says_it_took_a_crate(&sent).then_some(k));
            }
            let seen = beside(stands(&rig, Thing::Crate));
            rows.push((Thing::Crate, given[0], seen, (window + 8, F + 120)));
        }
        let off = off_the_truth(kind, rows);
        assert_eq!(
            (answered, off),
            (vec![112, 112], vec![]),
            "{kind:?}: (the ticks in which System 7 says that it took the crate over; the thing, its first word, metres, m/s)"
        );
    }
}

/// ★ A HULL THAT LANDS WHILE ITS NEW REALM IS PAUSED (rule 5; FOUND by a review), two shard kinds. The envelope of a hull is
/// 100 ticks old when it lands with the hull's head, and System 7 is paused in that moment. System 7 goes on 10 ticks later,
/// and the hull's own head comes 2 ticks after that. Required:
/// 1. The hand-over took one window of time from the hull, as it takes from each other thing (F8-16a), and the hull is beside
///    the planet; to 1 mm and 0.1 mm/s.
/// 2. (ADDED; FOUND by a reader.) On the page of each tick from the landing on the hull stands beside the planet too, where its
///    own speed takes it in the window of its hand-over, to 1 m. (A page knows no pull for a hull that waits, and the star
///    bends the planet's way by 0.5 m in one window.)
///
/// PREDICTED on the text before: 1. FAILS: the hull took no step of its gap, and stands 20 km behind the planet. And with 1.
/// cured, 2. FAILS on the twelve pages before the hull's own head: 33 km behind the planet, one window of its way.
///
/// **Example.** A pilot flies out of a planet's realm in the moment in which the star system's computer loses the
/// orchestrator. When the star system goes on, the planet is beside the ship. And whoever steps out of the ship in that
/// second is beside it, and not 33 km away.
#[test]
fn g_pause_beside_a_hull_that_lands_in_the_pause_is_beside_the_planet_that_it_left() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = rig(kind);
        lapses(&mut rig);
        let window = window_of(&rig);
        let _ = goes(&mut rig, 1, F, vec![]);
        assert!(
            rig.world.resource::<RealmPause>().is_paused(),
            "System 7 pauses"
        );
        let mut far_pages = Vec::new();
        for k in 1..=120 {
            let mut words = Vec::new();
            if k == 100 {
                words.push(record_of(Thing::Hull, config().realm, leaves()));
            }
            words.extend((k >= 110).then(realm_is_mine));
            let given = (k == 100) | (k == 112);
            words.extend(given.then(|| thing_is_mine(Thing::Hull)).flatten());
            let _ = goes(&mut rig, 1, F + k, words);
            if k <= 100 {
                continue; // it is not here yet
            }
            let ship = FrameRef::ShipLocal { ship: the_hull() };
            let row = page(&rig, F + k).and_then(|page| page.of(ship));
            let row = row.expect("the page holds the hull");
            let place = LatticePos::at(row.origin_cell, row.origin);
            let flown = window + k.saturating_sub(112);
            let off_m = off_its_way_m((place, row.velocity, F + k), flown);
            far_pages.extend((off_m > 1.0).then_some((k, off_m)));
        }
        let seen = beside(stands(&rig, Thing::Hull));
        let off = off_the_truth(kind, vec![(Thing::Hull, 12, seen, (window + 8, F + 120))]);
        assert_eq!(
            (off, far_pages),
            (vec![], vec![]),
            "{kind:?}: (the thing, for how long, metres, m/s), and the pages (ticks behind its record, metres off)"
        );
    }
}
