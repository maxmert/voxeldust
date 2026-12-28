//! ★ F8-16a ON THE REAL PATH: WHAT A PLAYER SEES IN A HAND-OVER THAT TAKES LONG (rulings PH42, PH44, PH55 and PH83; the
//! step 1 plan's §3.124 part A).
//!
//! The rig: a planet that flies at 30 km/s in System 7, each on its own computer, the orchestrator, the gateway and one
//! player with the shipped client's own pictures and clock. The player floats out of the planet, or into it, at 6 m/s. In
//! the tick in which the directory commits the crossing, one link between two computers is cut for some ticks; the mesh
//! brings its words after the cut. The gate reads where the client draws the player, SEEN FROM THE PLANET, at each tick
//! ([`g_edge_picture`]). ★ With F8-16b (one time) the cut link can be the orchestrator's to one of the two realms too.

use std::collections::BTreeMap;

use vd_core::glam::DVec3;
use vd_core::ids::{EntityId, NodeId};
use vd_core::pose::{LatticePos, RealmId, StampedPose};
use vd_harness::fabric::FaultFabric;
use vd_harness::topology::Topology;
use vd_tests::rigs::{
    CLOCK_COMES_BACK, FLYING_SHELL_M, PLANET, PLANET_FRAME, SYSTEM, SYSTEM_FRAME, Seen, Stick,
    TICK_S, boot_flying_planet, boot_hull_cell, crossed_to, floats_beside, flying_planet_at,
    head_of, held, hold_link, hull_body, hull_holders, seen, simulates_on, step_until, tick,
    with_client, world_of,
};
use vd_tests::{DEST, GALAXY, GATEWAY, HULL_NODE, ORCH, SHARD, entity_head_node};
use vd_wire::seams::directory::{AuthorityRef, DirectoryKey};

/// The speed at which the player floats past the planet's edge, m/s, seen from the planet.
const FLOATS_MPS: f64 = 6.0;

/// Where the player stood at each tick by the word of each computer that has the player or the player's copy, seen from the
/// planet.
type Told = BTreeMap<(u64, RealmId), DVec3>;

/// Reads what the two computers say of the player `subject` after a tick. (An input slot that waits for the player's record
/// says nothing.)
fn note(topo: &mut Topology, subject: EntityId, told: &mut Told) {
    for (node, realm, frame) in [(SHARD, PLANET, PLANET_FRAME), (DEST, SYSTEM, SYSTEM_FRAME)] {
        let held = held(topo, node, subject).filter(|held| held.records.is_some());
        if let Some(held) = held.filter(|held| held.pose.frame == frame) {
            let at = (held.pose.universe_tick.0, realm);
            told.entry(at).or_insert(truth(&held.pose));
        }
    }
}

/// The place of `pose`, seen from the planet at the pose's own tick, in System 7's axes, metres.
fn truth(pose: &StampedPose) -> DVec3 {
    if pose.frame == PLANET_FRAME {
        return pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
    }
    let hz = 1.0 / TICK_S;
    let planet = flying_planet_at(vd_core::kinematics::secs_since_epoch(
        pose.universe_tick.0,
        hz,
    ));
    let centre = LatticePos::at(planet.origin_cell, planet.origin);
    pose.pos.delta_m(centre, pose.frame.tier())
}

/// One flight: what the client drew at each tick from the commit on.
struct Flight {
    /// The ticks from the commit to the source's demote and to the destination's promote.
    demoted: Option<u64>,
    promoted: Option<u64>,
    /// What the client drew at each tick, and what the computers said.
    drawn: Vec<Option<Seen>>,
    told: Told,
}

/// The player floats over the planet's edge (`out`: up into System 7; else down into the planet). In the tick of the
/// commit the links `cut` are held for `ticks`.
fn flies_over_the_edge(seed: u64, out: bool, cut: &[(NodeId, NodeId)], ticks: u64) -> Flight {
    let fabric = FaultFabric::with_lane_order(seed, 2);
    let (mut topo, _, session, subject) = boot_flying_planet(&fabric, None);
    let (from, to) = if out { (SHARD, DEST) } else { (DEST, SHARD) };
    let put = |topo: &mut Topology, node: NodeId, x_m: f64, vx: f64| {
        let along = |x: f64| DVec3::new(x, 0.0, 0.0);
        floats_beside(topo, node, (session, subject), (along(x_m), along(vx)));
    };
    put(&mut topo, SHARD, FLYING_SHELL_M - 3.0, FLOATS_MPS);
    let crossed = |t: &mut Topology, node: NodeId| {
        entity_head_node(t, subject) == Some(node) && simulates_on(t, node, subject)
    };
    if !out {
        assert!(
            step_until(&mut topo, 400, |t| crossed(t, DEST)).is_some(),
            "out first"
        );
        for _ in 0..60 {
            tick(&mut topo);
        }
        put(&mut topo, DEST, FLYING_SHELL_M + 3.0, -FLOATS_MPS);
    }
    let mut told = Told::new();
    let committed = step_until(&mut topo, 400, |t| {
        note(t, subject, &mut told);
        entity_head_node(t, subject) == Some(to)
    });
    assert!(committed.is_some(), "the directory commits the crossing");
    for (a, b) in cut {
        hold_link(&fabric, *a, *b, true);
    }
    let mut flight = Flight {
        demoted: None,
        promoted: None,
        drawn: Vec::new(),
        told,
    };
    for n in 0..ticks + 80 {
        if n == ticks {
            for (a, b) in cut {
                hold_link(&fabric, *a, *b, false);
            }
        }
        flight
            .drawn
            .push(with_client(&mut topo, |client| seen(client)));
        let left = !simulates_on(&mut topo, from, subject);
        flight.demoted = flight.demoted.or(left.then_some(n));
        let here = simulates_on(&mut topo, to, subject);
        flight.promoted = flight.promoted.or(here.then_some(n));
        tick(&mut topo);
        note(&mut topo, subject, &mut flight.told);
    }
    flight
}

/// What one flight's picture did.
#[derive(Debug, Default)]
struct Reading {
    /// The largest step of the drawn player between two ticks, metres, and its tick; and the largest one between two ticks
    /// in which the drawn moment went on by one tick.
    step_m: f64,
    at: usize,
    even_step_m: f64,
    /// The ticks with no player in the picture, and the ticks with the player and no planet.
    absent: usize,
    bare: usize,
    /// How far the drawn moment went back at most, ticks.
    back: f64,
    /// For how many ticks in a row the drawn moment stood at most.
    stands: usize,
    /// The ticks in which the picture's realm changed.
    changes: Vec<usize>,
    /// The farthest that a drawn place is off the words of the computer in whose realm the picture stands, metres; and how
    /// many drawn places have no such word.
    off_m: f64,
    without_a_word: usize,
    /// The farthest that the two computers' words of one tick lie apart, metres.
    apart_m: f64,
}

fn read(flight: &Flight) -> Reading {
    let mut reading = Reading::default();
    let (mut place, mut last, mut stood) = (None::<DVec3>, None::<Seen>, 0);
    for (n, drawn) in flight.drawn.iter().enumerate() {
        let here = drawn.and_then(|seen| seen.place);
        let is_there = drawn.is_some_and(|seen| seen.is_there);
        reading.absent += usize::from(!is_there);
        reading.bare += usize::from(is_there & here.is_none());
        if let (Some(now), Some(before)) = (here, place) {
            let step = (now - before).length();
            if step > reading.step_m {
                (reading.step_m, reading.at) = (step, n);
            }
            let went = drawn
                .zip(last)
                .map(|(now, before)| now.moment - before.moment);
            if went.is_some_and(|went| went < 1.5) {
                reading.even_step_m = reading.even_step_m.max(step);
            }
        }
        if let (Some(now), Some(before)) = (drawn, last) {
            reading.back = reading.back.max(before.moment - now.moment);
            stood = if now.moment > before.moment {
                0
            } else {
                stood + 1
            };
            reading.stands = reading.stands.max(stood);
            if now.origin != before.origin {
                reading.changes.push(n);
            }
        }
        place = here.or(place);
        last = drawn.or(last);
        let Some(seen) = drawn.filter(|seen| seen.place.is_some()) else {
            continue;
        };
        let word = seen.origin.zip(seen.words).and_then(|(origin, words)| {
            let [first, next] = [words.0, words.1].map(|at| flight.told.get(&(at, origin)));
            #[allow(clippy::cast_precision_loss)]
            let share = (seen.moment - words.0 as f64) / (words.1 - words.0).max(1) as f64;
            Some(first?.lerp(*next?, share))
        });
        reading.without_a_word += usize::from(word.is_none());
        let off = word
            .zip(seen.place)
            .map(|(word, place)| word.distance(place));
        reading.off_m = reading.off_m.max(off.unwrap_or(0.0));
    }
    let both = flight.told.iter().filter_map(|((at, realm), by_one)| {
        let by_other = flight.told.get(&(*at, SYSTEM)).filter(|_| *realm == PLANET);
        by_other.map(|by_other| by_one.distance(*by_other))
    });
    reading.apart_m = both.fold(0.0, f64::max);
    reading
}

/// The links that a reading cuts, each by the computer that speaks and the one that hears.
type Cut = Vec<(NodeId, NodeId)>;

/// One cell of [`g_edge_picture`]: the link that is cut, for how many ticks, for how many ticks in a row the picture may
/// stand, and in how many ticks the planet may lack in it.
type Cell = (&'static str, Cut, u64, (usize, usize));

/// ★ G-EDGE-PICTURE, THE FLYING PLANET (F8-16a; ruling PH83; the step 1 plan's §3.124 item 4; written after two readings, its
/// tolerances before its first run): A PLAYER FLOATS OVER THE EDGE OF A PLANET THAT FLIES AT 30 km/s, and the shipped client
/// draws the player at each tick. In the tick of the commit one link of the gateway is cut for 10, 30 or 100 ticks, or none;
/// ★ or the orchestrator's link to one of the two realms (F8-16b).
/// Required in each cell:
/// (1) the picture changes once, and the player is in it at each tick, and so is the planet; ★ the planet's own look ends
///     where the planet's clock stood for some 50 ticks, so the planet lacks for two ticks at the end of the cut of 100
///     ticks between the orchestrator and the planet (a realm draws itself), and for the three ticks behind it until the
///     clock is right again ([`CLOCK_COMES_BACK`]);
/// (2) each drawn place is within 0.1 mm of the words of the computer in whose realm the picture stands, on the line between
///     the two words round the drawn moment. (The planet goes on by 1 500 m in a tick, so one tick of anything is seen.);
/// (3) where the hand-over takes no longer than one window, the words of the two computers of one tick are within 0.1 mm of
///     each other: the old picture and the new one show the same place;
/// (4) the drawn moment never goes back. It stands in no tick where the gateway hears the computer that has the player or the
///     player's copy; for 8 ticks at most where the line to the realm that the player leaves is cut, until the next realm's
///     picture is taken without it; and no longer than the cut where the player is in a realm that the gateway does not hear.
///     ★ Where the realm that the player leaves does not hear the orchestrator, its clock goes on by itself for 47 ticks and
///     then stands, and the picture stands with it: for 50 ticks of the cut of 100, and for the three ticks behind it.
///     (★ RESTATED with F8-16c's rule C-5: these two cells FAILED, NOT PREDICTED, by those three ticks.)
/// (5) ★ the player's drawn place goes on by no more than 0.5 m in a tick where the drawn moment goes on by one: the player
///     floats at 0.3 m a tick.
///
/// PREDICTED: PASSES in each cell. On the text of F8-15e (2) FAILS with no cut: the picture stands for 5 ticks and jumps by
/// 1.5 m, and with the cut of 100 ticks by 160 km. ★ On the text without F8-16b the orchestrator's cells FAIL at (2) and (5):
/// 11.7 km with the cut of 10 ticks on the way in, 147.9 km with the one of 100.
///
/// **Example.** A pilot steps off the third planet, and in that moment the cable between the gateway and the planet's computer
/// is cut for five seconds. The pilot sees the planet's edge under them stand for a third of a second, and then System 7,
/// with the planet beside them where it is.
fn g_edge_picture(out: bool, cells: &[Cell]) {
    let window = 57;
    let mut wrong = Vec::new();
    for (name, cut, ticks, (may_stand, may_lack)) in cells {
        let flight = flies_over_the_edge(7, out, cut, *ticks);
        let r = read(&flight);
        println!("[G-EDGE-PICTURE] reading, out {out}, {name}, {ticks} ticks: {r:?}");
        let is_quick = flight.promoted.is_some_and(|at| at < window);
        let claims = [
            (r.changes.len() == 1) & (r.absent == 0) & (r.bare <= *may_lack),
            (r.off_m <= 1.0e-4) & (r.without_a_word == 0),
            !is_quick | (r.apart_m <= 1.0e-4),
            (r.back <= 0.0) & (r.stands <= *may_stand),
            r.even_step_m <= 0.5,
        ];
        let failed: Vec<usize> = (1..).zip(claims).filter(|c| !c.1).map(|c| c.0).collect();
        wrong.extend((!failed.is_empty()).then_some((*name, *ticks, failed)));
    }
    assert_eq!(wrong, [], "the cells, and which of their claims fail");
}

/// Both ways of the link between two computers.
fn both(a: NodeId, b: NodeId) -> Cut {
    vec![(a, b), (b, a)]
}

/// The three cells of one link: cut for 10, 30 and 100 ticks, and for how many ticks the picture may stand in each.
fn link(
    name: &'static str,
    a: NodeId,
    b: NodeId,
    stands: [usize; 3],
) -> impl Iterator<Item = Cell> {
    let cells = [10, 30, 100].into_iter().zip(stands);
    cells.map(move |(ticks, stands)| (name, both(a, b), ticks, (stands, 0)))
}

#[test]
fn g_edge_picture_a_player_who_floats_out_of_a_flying_planet() {
    let mut cells: Vec<Cell> = vec![("no link", vec![], 0, (0, 0))];
    cells.extend(link("gateway - orchestrator", GATEWAY, ORCH, [0; 3]));
    cells.extend(link("gateway - planet", GATEWAY, SHARD, [8; 3]));
    cells.extend(link("gateway - System 7", GATEWAY, DEST, [0; 3]));
    let stands = [0, 0, 50 + CLOCK_COMES_BACK];
    cells.extend(link("orchestrator - planet", ORCH, SHARD, stands));
    cells.extend(link("orchestrator - System 7", ORCH, DEST, [0; 3]));
    g_edge_picture(true, &cells);
}

#[test]
fn g_edge_picture_a_player_who_floats_down_to_a_flying_planet() {
    let mut cells: Vec<Cell> = vec![("no link", vec![], 0, (0, 0))];
    cells.extend(link("gateway - orchestrator", GATEWAY, ORCH, [0; 3]));
    // (After 24 ticks with no answer the orchestrator gives the player to the planet's computer again, as a re-home, and the
    // gateway hears nothing of it.)
    cells.extend(link("gateway - planet", GATEWAY, SHARD, [0, 0, 100]));
    cells.extend(link("gateway - System 7", GATEWAY, DEST, [8; 3]));
    let planet = link("orchestrator - planet", ORCH, SHARD, [0; 3]);
    let looks = [0, 0, 2 + CLOCK_COMES_BACK].into_iter();
    cells.extend(
        planet
            .zip(looks)
            .map(|((name, cut, ticks, (stands, _)), lacks)| (name, cut, ticks, (stands, lacks))),
    );
    let stands = [0, 0, 50 + CLOCK_COMES_BACK];
    cells.extend(link("orchestrator - System 7", ORCH, DEST, stands));
    g_edge_picture(false, &cells);
}

/// A reading, run by hand: what the shipped client draws in a long hand-over, for each link and each length of the cut.
#[test]
#[ignore = "a reading of the picture in long hand-overs, run by hand"]
fn reading_the_picture_of_a_long_hand_over() {
    let links: [(&str, Cut); 6] = [
        ("none", vec![]),
        ("gateway - orchestrator", both(GATEWAY, ORCH)),
        ("orchestrator - planet", both(ORCH, SHARD)),
        ("orchestrator - System 7", both(ORCH, DEST)),
        ("gateway - planet", both(GATEWAY, SHARD)),
        ("gateway - System 7", both(GATEWAY, DEST)),
    ];
    for out in [true, false] {
        for (name, cut) in &links {
            for ticks in [10, 30, 100] {
                // `VD_CASE="in|gateway - planet|10"` runs that one alone.
                let case = format!("{}|{name}|{ticks}", if out { "out" } else { "in" });
                if std::env::var("VD_CASE").is_ok_and(|wanted| wanted != case) {
                    continue;
                }
                let flight = flies_over_the_edge(7, out, cut, ticks);
                let r = read(&flight);
                println!(
                    "reading: {} | {name} | {ticks} ticks | demote {:?} promote {:?} | largest step {:.4} m at {} | \
                     absent {} | back {:.2} | stands {} | the picture changes at {:?}",
                    if out { "out" } else { "in" },
                    flight.demoted,
                    flight.promoted,
                    r.step_m,
                    r.at,
                    r.absent,
                    r.back,
                    r.stands,
                    r.changes,
                );
                if std::env::var("VD_TRACE").is_ok() {
                    for (n, seen) in flight.drawn.iter().enumerate() {
                        println!("   {n}: {seen:?}");
                    }
                }
                if cut.is_empty() {
                    break;
                }
            }
        }
    }
}

/// What a pilot sees of System 7 while the pilot's hull flies out of it: at each tick the shards that hold the hull, the
/// newest tick of System 7's row at the client, and its drawn place in the hull's frame, metres.
type HullFlight = Vec<(Vec<NodeId>, Option<u64>, Option<DVec3>)>;

/// The player boards the berthed hull, and the hull flies out of System 7 into the galaxy with an engine of 2 m/s2. In
/// the tick in which the galaxy's shard first holds the hull, or System 7's shard holds it no more, the links `cut` are
/// held for `ticks`.
fn the_hull_flies_out(seed: u64, cut: &[(NodeId, NodeId)], ticks: u64) -> HullFlight {
    let fabric = FaultFabric::with_lane_order(seed, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    // The hull has no engine while its pilot boards.
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(None));
    stick.set(1);
    let aboard = step_until(&mut topo, 2_000, |t| crossed_to(t, HULL_NODE, subject));
    assert!(aboard.is_some(), "the player boards the hull");
    for _ in 0..60 {
        tick(&mut topo);
    }
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    let commits = step_until(&mut topo, 2_000, |t| {
        let key = DirectoryKey::Ship(vd_tests::hull_entity());
        head_of(t, key).is_some_and(|head| head.authority == AuthorityRef::Shard(GALAXY))
    });
    assert!(
        commits.is_some(),
        "the directory commits the hull's crossing"
    );
    for (a, b) in cut {
        hold_link(&fabric, *a, *b, true);
    }
    let mut flight = HullFlight::new();
    for n in 0..ticks + 80 {
        if n == ticks {
            for (a, b) in cut {
                hold_link(&fabric, *a, *b, false);
            }
        }
        let holders = hull_holders(&mut topo);
        let (newest, place) = with_client(&mut topo, |client| {
            let realms = client.pictures.newest().realms();
            let newest = realms.realm_newest_tick(SYSTEM).map(|t| t.0);
            let place = client.drawn().and_then(|drawn| {
                let pose = drawn.realms().realm_pose(SYSTEM, drawn.at())?;
                Some(LatticePos::at(pose.cell, pose.pos).delta_m(LatticePos::ORIGIN, pose.tier))
            });
            (newest, place)
        });
        flight.push((holders, newest, place));
        tick(&mut topo);
    }
    flight
}

/// A reading, run by hand: the sky of a pilot whose hull crosses a realm's edge, tick by tick.
#[test]
#[ignore = "a reading of a pilot's sky while the hull crosses, run by hand"]
fn reading_the_sky_while_the_pilots_hull_crosses() {
    let links: [(&str, Cut, u64); 4] = [
        ("none", vec![], 0),
        ("orchestrator - System 7", both(ORCH, SHARD), 30),
        ("orchestrator - galaxy", both(ORCH, GALAXY), 30),
        ("gateway - orchestrator", both(GATEWAY, ORCH), 30),
    ];
    for (name, cut, ticks) in links {
        let flight = the_hull_flies_out(7, &cut, ticks);
        println!("reading: the hull's sky | {name} | {ticks} ticks");
        let mut last = None::<DVec3>;
        for (n, (holders, newest, place)) in flight.iter().enumerate() {
            let step = place.zip(last).map(|(now, before)| (now - before).length());
            println!("   {n}: held by {holders:?} | newest row {newest:?} | step {step:?}");
            last = place.or(last);
        }
    }
}
