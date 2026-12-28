//! ★ S1.9 PART 3's REACH GATES (the physics track's step 1; the step 1 plan's §3.48 gates 2 and 3, each tolerance written
//! before the build and its run; ruling PH42): a walker states how far it can go in the next window, and it never goes
//! farther. The rig is G-LEGS's: the home planet's field, its told turn, its level and its plain ground, at the game's step
//! (0.02 s), so the window is 0.4 s.

use super::*;
use vd_core::geometry::MOTION_BAND_DESTROY_TRAVELS;
use vd_core::law;

/// The steps of the window the figure covers (`MOTION_BAND_DESTROY_TRAVELS`; §3.48 item 1).
const WINDOW_STEPS: u64 = 20;
/// The record's grid, metres: the tolerance of G-REACH-BOUND (§3.48 gate 2).
const GRID_M: f64 = 1.0e-6;

/// The sticks of the gates: each step takes the next one (the up included, so a walker on its floor jumps).
const STICKS: [[f32; 3]; 7] = [
    [1.0, 0.0, 0.0],
    [1.0, 0.0, 1.0],
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [-1.0, -1.0, 0.0],
    [0.0, 0.0, -1.0],
    [0.0, 0.0, 0.0],
];

/// The stick of step `k`.
fn stick_of(k: u64) -> [f32; 3] {
    STICKS[usize::try_from(k).expect("a step count") % STICKS.len()]
}

/// The suits of the starts: none, the login's EVA suit with its switch not set yet, off, and on.
const SUITS: [Option<Option<bool>>; 4] = [None, Some(None), Some(Some(false)), Some(Some(true))];

/// The login records, with the suit of `suit` (none, or the EVA suit with that switch).
fn wearing(suit: Option<Option<bool>>) -> Walker {
    Walker {
        suit: suit.map(|engaged| Suit {
            engaged,
            ..Suit::worn(EVA_SUIT)
        }),
        ..login()
    }
}

/// ★ G-REACH-BOUND (§3.48 gate 2): from 40 start states — speeds 0 to 30 m/s in five directions (along the plain, up,
/// down, slanted), no suit, the EVA suit with its switch not set, off and on, on the plain and 10 m over it, under the
/// home planet's field — the walker's first step states its figure. In the next 20 steps (the list's sticks, the boost on
/// at every third step) the length of its path is at most that figure plus the record's grid. Exact inequality.
///
/// **Example.** A player with no suit falls at 30 m/s toward the home planet's plain. Its step states 14.73 m for the next
/// 0.4 s; it lands and slides, and its path in that window is shorter.
#[test]
fn g_reach_bound_a_walker_goes_no_farther_in_a_window_than_the_figure_it_stated() {
    let ground = Round::PLAIN;
    let floor = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let directions = [
        DVec3::Y,
        DVec3::NEG_Z,
        DVec3::X,
        DVec3::NEG_X,
        DVec3::new(0.6, 0.8, 0.0),
    ];
    let ambient = home();
    let mut starts = 0_usize;
    let mut least = (f64::INFINITY, String::new());
    let mut most_path = 0.0_f64;
    let states = [0.0, 1.4, 6.0, 15.0, 30.0]
        .into_iter()
        .flat_map(|speed| SUITS.into_iter().map(move |suit| (speed, suit)))
        .flat_map(|start| [0.0, 10.0].into_iter().map(move |height| (start, height)));
    for (i, ((speed, suit), height)) in states.enumerate() {
        let mut dot = walker_at(floor + DVec3::X * height, wearing(suit));
        dot.pose.vel = directions[i % directions.len()] * speed;
        step(&mut dot, 1, stick_of(1), &ambient, Some(&ground));
        let stated = dot
            .walker()
            .window_travel_m
            .expect("a stepped walker states its figure");
        let tier = dot.pose.frame.tier();
        let mut last = dot.pose.pos;
        let mut path = 0.0_f64;
        for k in 2..=WINDOW_STEPS + 1 {
            dot.walker_mut().boost = k % 3 == 0;
            step(&mut dot, k, stick_of(k), &ambient, Some(&ground));
            path += dot.pose.pos.delta_m(last, tier).length();
            last = dot.pose.pos;
        }
        let label = format!(
            "start {i}: {speed} m/s along {:?}, suit {suit:?}, {height} m up",
            directions[i % directions.len()]
        );
        assert!(
            path <= stated + GRID_M,
            "{label}: the path {path} m is past the stated {stated} m"
        );
        if stated - path < least.0 {
            least = (stated - path, label);
        }
        most_path = most_path.max(path);
        starts += 1;
    }
    assert_eq!(starts, 40, "the gate's 40 starts");
    eprintln!(
        "G-REACH-BOUND READING: 40 starts, the longest path {most_path:.6} m; the least slack {:.6} m at {}",
        least.0, least.1
    );
}

/// ★ G-REACH-STATED, ABOARD A SHIP THAT TURNS (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
/// 18; written after a control showed that no gate held it): a ship pulls nothing, and its turn pushes whoever is aboard
/// outward. That push says no up to a body that floats, and the figure reads it all the same, because the suit holds against it.
///
/// **Example.** A pilot turns the ship by 50° a second. A passenger who floats 18 m from its middle lets go of the hold, and in
/// 0.4 s they can be 2.2 m farther out than in a ship that does not turn.
#[test]
fn g_reach_stated_the_figure_reads_the_push_of_a_ship_that_turns() {
    let turn = DVec3::Y * 50.0_f64.to_radians();
    let ship = Ambient {
        turn: Some(turn),
        ..vacuum()
    };
    let mut dot = walker_at(DVec3::new(18.0, 1.0, -3.0), login());
    step(&mut dot, 1, [0.0; 3], &ship, None).expect("the walker steps");
    let push = law::centrifugal(turn, at_of(&dot)).length();
    assert!(push > 13.0, "the fixture: {push} m/s²");
    let due = law::window_travel_m(
        &dot.walker().records().actuation(),
        dot.pose.vel.length(),
        push,
        MOTION_BAND_DESTROY_TRAVELS * GAME_DT,
    );
    let states = dot.walker().window_travel_m;
    assert_eq!(states.map(f64::to_bits), Some(due.to_bits()));
}

/// ★ G-REACH-STATED (§3.48 gate 3): a stepped walker states its figure at the end of each step, equal bit for bit to the
/// law's bound on that step's end state (its records, its speed, the effective pull at its place, the window of 20
/// steps). A login, a birth, a walker from its records and an arrival state none until their first step. The records do
/// not carry the figure: their bytes stay 104 with a suit and 78 without (PH35).
///
/// **Example.** A player walks on the home planet's plain: after each step its walker states 11.29 m or so for the next
/// 0.4 s. It crosses into another realm, and there it states nothing until that realm's law steps it.
#[test]
fn g_reach_stated_a_stepped_walker_states_the_laws_figure_and_nothing_else_states_one() {
    let cfg = config();
    assert_eq!(Walker::login(&cfg).window_travel_m, None, "a login");
    assert_eq!(Walker::born(&cfg).window_travel_m, None, "a birth");
    assert_eq!(
        Walker::from_records(Walker::login(&cfg).records()).window_travel_m,
        None,
        "a walker from its records"
    );
    let ground = Round::PLAIN;
    let floor = DVec3::X * floor_at(&ground, DVec3::X * HOME_LEVEL_M);
    let ambient = home();
    let window_s = MOTION_BAND_DESTROY_TRAVELS * GAME_DT;
    let starts = [
        (login(), 0.0),
        (login(), 10.0),
        (wearing(None), 0.0),
        (wearing(None), 10.0),
    ];
    for (n, (walker, height)) in starts.into_iter().enumerate() {
        let mut dot = walker_at(floor + DVec3::X * height, walker);
        for k in 1..=30_u64 {
            step(&mut dot, k, stick_of(k), &ambient, Some(&ground));
            let there = at_of(&dot);
            let t1 = kinematics::secs_since_epoch(100 + k, 1.0 / GAME_DT);
            let effective = ambient.pull_at_time(there, t1) + law::centrifugal(home_turn(), there);
            let due = law::window_travel_m(
                &dot.walker().records().actuation(),
                dot.pose.vel.length(),
                effective.length(),
                window_s,
            );
            assert_eq!(
                dot.walker().window_travel_m.map(f64::to_bits),
                Some(due.to_bits()),
                "start {n}, step {k}: the law's figure on the step's end state"
            );
        }
        // An arrival states none until its first step in the realm it arrives in.
        let pose = dot.pose;
        dot.adopt_pose(pose);
        assert_eq!(dot.walker().window_travel_m, None, "start {n}: an arrival");
        step(&mut dot, 31, stick_of(31), &ambient, Some(&ground));
        assert_ne!(
            dot.walker().window_travel_m,
            None,
            "start {n}: the arrival's first step states it"
        );
    }
    // The records do not carry the figure. ★ CORRECTED after the first run (FAILED as written: 103 bytes against 104): the
    // measured sizes are for records whose switch is set AND whose switch key's parity is read (§3.31, the size), and the
    // first form read no input. The walker here reads one input's bit after its step, as a player's first input does.
    let entity = EntityId::pack(EntityKind::Player, 1, 1, 1);
    let mut dot = walker_at(floor, login());
    step(&mut dot, 1, stick_of(1), &ambient, Some(&ground));
    dot.walker_mut().read_switch(false);
    let stepped = dot.walker();
    assert_ne!(stepped.window_travel_m, None, "the walker states a figure");
    let unstated = Walker {
        window_travel_m: None,
        ..stepped
    };
    assert_eq!(
        stepped.records().blob(entity),
        unstated.records().blob(entity),
        "the records' bytes do not depend on the figure"
    );
    assert_eq!(
        stepped.records().blob(entity).len(),
        104,
        "with a suit: 104 bytes"
    );
    assert_eq!(
        Walker {
            suit: None,
            ..stepped
        }
        .records()
        .blob(entity)
        .len(),
        78,
        "with no suit: 78 bytes"
    );
}
