//! The gates of one author's words ([`super`]).

use super::*;
use vd_core::glam::DQuat;
use vd_core::pose::{FrameRef, LatticePos, StampedPose};

/// A second has twenty ticks here, and a hold five.
const HZ: u32 = 20;
const HOLD: u64 = 5;
const SYSTEM: FrameRef = FrameRef::SystemSpace { system_seed: 7 };

fn ship(k: u64) -> RealmId {
    RealmId::Planet(k)
}

/// Where the ship `k` stands in System 7 at tick `at`, and how it faces: it flies at `k` metres a second and turns by ten
/// times `k` degrees a second.
fn stands(k: u64, at: u64) -> (DVec3, DQuat) {
    let secs = at as f64 / f64::from(HZ);
    let turned = DQuat::from_rotation_y((10.0 * k as f64).to_radians() * secs);
    (DVec3::X * k as f64 * secs, turned)
}

/// System 7's level of tick `at`, which names `ships`, as they stood at tick `stood`.
fn stood(at: u64, stood: u64, ships: &[u64]) -> WindowLevel {
    let row = |k: &u64| {
        let (place, orient) = stands(*k, stood);
        RealmSnap {
            realm: ship(*k),
            frame: FrameRef::PlanetCentered { planet_seed: *k },
            pose: StampedPose {
                vel: DVec3::X * *k as f64,
                orient,
                ..StampedPose::at_rest(SYSTEM, place, UniverseTick(at))
            },
        }
    };
    WindowLevel {
        at: UniverseTick(at),
        hop: None,
        rows: ships.iter().map(row).collect(),
    }
}

/// The ring of the levels `said`: each tick with the ships that its level names.
fn ring(said: &[(u64, &[u64])]) -> Words {
    let mut words = Words::default();
    let levels = said.iter().map(|(at, ships)| stood(*at, *at, ships));
    levels.for_each(|level| words.hear(level));
    words
}

/// Who left, as the ship, the tick of its last word and the tick of the word before that one.
fn read(left: impl Iterator<Item = Leaver>) -> Vec<(RealmId, u64, Option<u64>)> {
    let read = left.map(|gone| {
        let before = gone.before[0].map(|row| row.pose.universe_tick.0);
        assert_eq!(gone.last.pose.universe_tick, gone.at);
        (gone.last.realm, gone.at.0, before)
    });
    read.collect()
}

/// How far `row` stands and faces from where the ship `k` is at tick `at`, in metres and in radians.
fn off(row: &RealmSnap, k: u64, at: u64) -> [f64; 2] {
    let (place, facing) = stands(k, at);
    let pose = &row.pose;
    assert_eq!(pose.universe_tick, UniverseTick(at));
    let here = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
    let turn = facing.inverse() * pose.orient;
    [
        here.distance(place),
        2.0 * turn.xyz().length().min(1.0).asin(),
    ]
}

/// ★ G-LEAVERS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; written before its run): each level of
/// System 7 that names a ship no more has a note of it, with its last word and the one before. A ship that comes back leaves
/// a second time. A level that comes late moves the note to the word that is later. ★ The ring lets go of its oldest levels,
/// and the notes stay with their two words until they are let go themselves (RESTATED with G-LAST-WORD-STAYS). A level that
/// is older than all, where older ones went already, comes too late: it changes no note.
#[test]
fn g_leavers_each_level_knows_who_left_with_it() {
    let mut words = ring(&[
        (10, &[1, 2, 3]),
        (11, &[1, 2, 3]),
        (12, &[1, 3]),
        (13, &[1, 2, 3]),
        (14, &[1, 2]),
        (15, &[]),
    ]);
    let left = |words: &Words, until: u64| read(words.left_until(UniverseTick(until), Whom::Each));
    let (second, third) = ((ship(2), 11, Some(10)), (ship(3), 13, Some(12)));
    let last = [(ship(1), 14, Some(13)), (ship(2), 14, Some(13))];
    assert_eq!(left(&words, 11), []);
    assert_eq!(left(&words, 12), [second]);
    assert_eq!(left(&words, 14), [second, third]);
    assert_eq!(left(&words, 15), [&[second, third][..], &last[..]].concat());
    words.trim(UniverseTick(13));
    let ticks: Vec<u64> = words.ticks().map(|at| at.0).collect();
    assert_eq!(ticks, [12, 13, 14, 15]);
    assert_eq!(
        left(&words, 14),
        [second, third],
        "the words of tick 10 and 11 stay in the note"
    );
    words.keep(2);
    assert_eq!(words.first().map(|level| level.at.0), Some(14));
    assert_eq!(left(&words, 14), [second, third]);
    words.forget(UniverseTick(12));
    assert_eq!(left(&words, 14), [third]);
    words.hear(stood(13, 13, &[1, 2, 3, 4]));
    assert_eq!(words.first().map(|level| level.at.0), Some(14));
    assert_eq!(left(&words, 15), [&[third][..], &last[..]].concat());
    words.forget(UniverseTick(14));
    assert_eq!(left(&words, 15), last);
    // A level that comes late, between the last word and the leaving: the last word is the late one's.
    let mut late = ring(&[(20, &[1, 2]), (22, &[1])]);
    assert_eq!(left(&late, 22), [(ship(2), 20, None)]);
    late.hear(stood(21, 21, &[1, 2]));
    assert_eq!(left(&late, 22), [(ship(2), 21, Some(20))]);
    // The same tick anew, as a later statement of it names the ship: it did not leave.
    late.hear(stood(22, 22, &[1, 2]));
    assert_eq!(left(&late, 22), []);
    assert_eq!(left(&Words::default(), 99), []);
    // One that comes late before the last word: the word before that one is the late one's.
    let mut behind = ring(&[(20, &[1, 2]), (22, &[1, 2]), (23, &[1])]);
    assert_eq!(left(&behind, 23), [(ship(2), 22, Some(20))]);
    behind.hear(stood(21, 21, &[1, 2]));
    assert_eq!(left(&behind, 23), [(ship(2), 22, Some(21))]);
    // ★ And the note has the word before that one too (F8-16c; ADDED, written before its run): 20 and 18, and when the word of tick 19 comes
    // late, 20 and 19.
    let mut third = ring(&[(18, &[1, 2]), (20, &[1, 2]), (21, &[1, 2]), (22, &[1])]);
    let before = |words: &Words| {
        let mut left = words.left_until(UniverseTick(22), Whom::Each);
        let gone = left.next().expect("the second ship left");
        gone.before
            .map(|row| row.map(|row| row.pose.universe_tick.0))
    };
    assert_eq!(before(&third), [20, 18].map(Some));
    third.hear(stood(19, 19, &[1, 2]));
    assert_eq!(before(&third), [20, 19].map(Some));
    // ★ The word of the first tick that is held comes again (ADDED, written before its run): no level before it says who left,
    // so the note stays. A later part of it that names a ship takes that ship out of the note. PREDICTED on the text before:
    // FAILS (the note is gone).
    let mut first = ring(&[(20, &[1, 2, 3]), (21, &[1])]);
    first.keep(1);
    let gone = [(ship(2), 20, None), (ship(3), 20, None)];
    assert_eq!(left(&first, 21), gone);
    first.hear(stood(21, 21, &[1]));
    assert_eq!(left(&first, 21), gone);
    assert_eq!(first.merge(stood(21, 21, &[3])), None);
    assert_eq!(left(&first, 21), gone[..1]);
}

/// ★ G-PARTS (F8-16a, rule 17; written after the controls showed that no gate held it): a level that comes in parts is one
/// level. A ship that only the second part names did not leave with the first one, and it leaves with the next level. Of two
/// statements of a thing, or of the hull whose window it is, the later one speaks, and a part that says nothing of them
/// takes nothing away. A part of a tick that is not held comes back.
#[test]
fn g_parts_a_level_that_comes_in_parts_is_one_level() {
    let child = ship(9);
    let placement = |z: f64| FramePlacement::moving(DVec3::Z * z, DVec3::ZERO);
    let hops = |level: WindowLevel, z: f64| WindowLevel {
        hop: Some(HopRow {
            child,
            placement: placement(z),
        }),
        ..level
    };
    let mut words = ring(&[(20, &[1, 2]), (21, &[1]), (22, &[1])]);
    let left = |words: &Words| read(words.left_until(UniverseTick(22), Whom::Each));
    assert_eq!(left(&words), [(ship(2), 20, None)]);
    assert_eq!(words.merge(hops(stood(21, 21, &[2]), 1.0)), None);
    assert_eq!(left(&words), [(ship(2), 21, Some(20))]);
    assert_eq!(words.merge(hops(stood(21, 25, &[2, 4]), 2.0)), None);
    assert_eq!(words.merge(stood(21, 21, &[5])), None);
    let level = words.level_at(UniverseTick(21)).expect("it is held");
    let named: Vec<RealmId> = level.rows.iter().map(|row| row.realm).collect();
    assert_eq!(named, [1, 2, 4, 5].map(ship));
    assert_eq!(level.rows[1], stood(21, 25, &[2]).rows[0]);
    assert_eq!(level.hop, hops(stood(21, 21, &[]), 2.0).hop);
    let apart = stood(23, 23, &[1]);
    assert_eq!(words.merge(apart.clone()), Some(apart));
}

/// The word of an inside that is read for a tick is the newest one that is not after it, else the oldest one. (Which word of the author's own speaks for a
/// tick: G-NEAREST-WORD, `window/view.rs`.)
#[test]
fn the_word_of_an_inside_is_the_last_one_before_the_tick() {
    let mut said: Vec<(u64, &[u64])> = (96..=100).map(|at| (at, &[1][..])).collect();
    said.push((112, &[1]));
    let words = ring(&said);
    let ticks = [90, 96, 98, 100, 105, 106, 107, 109, 112, 120];
    let known = ticks.map(|at| words.at_or_before(UniverseTick(at)).map(|level| level.at.0));
    assert_eq!(
        known,
        [96, 96, 98, 100, 100, 100, 100, 100, 112, 112].map(Some)
    );
    assert_eq!(Words::default().at_or_before(UniverseTick(5)), None);
}

/// ★ G-NEAR-TURN (F8-16a, rule 16; FOUND by the story of the outages; written before its run): a level says no turn, so the
/// turn of a ship is read off its nearest word. System 7's computer pauses behind tick 100: its next word is of tick 112, and
/// each ship stands there as it stood at tick 101. The word of tick 100 goes on to tick 103 with the turn between tick 99
/// and 100. A ship that is named once does not turn, and one with two words alike beside it reads the author's own. (★ RESTATED by
/// F8-16c: a word on the other side of the pause tells no turn, so the second ship stands as its word says, three ticks off and not 2.75.)
///
/// PREDICTED on the text before (the turn read off the next word): the ship of tick 103 faces 2.75 ticks of its turn away.
#[test]
fn g_near_turn_a_turn_is_read_off_the_nearest_word() {
    let mut own = ring(&[(99, &[1, 3]), (100, &[1, 2, 3])]);
    own.hear(stood(112, 101, &[1, 2, 3]));
    let history = |relayed| History {
        own: &own,
        relayed,
        others: &[],
    };
    let (at, to) = (UniverseTick(100), UniverseTick(103));
    let level = own.level_at(at).expect("the ring holds the tick");
    let goes = |relayed, k: u64| {
        let gone = level.gone_on(history(relayed).beside(at), to, HOLD, HZ);
        assert_eq!((gone.at, gone.hop), (to, None));
        *row_in(&gone.rows, ship(k)).expect("the ship is there")
    };
    let is_right = |row: &RealmSnap, k: u64| off(row, k, 103).iter().all(|off| *off < 1.0e-12);
    assert!(is_right(&goes(None, 1), 1), "{:?}", goes(None, 1));
    assert!(is_right(&goes(None, 3), 3));
    // The second ship has no word of tick 99, so the one of tick 112 is all that there is.
    let ticks_off = |row: &RealmSnap, k: u64| {
        let turn_of_a_tick = (10.0 * k as f64).to_radians() / f64::from(HZ);
        off(row, k, 103)[1] / turn_of_a_tick
    };
    let stands = ticks_off(&goes(None, 2), 2);
    assert!((stands - 3.0).abs() < 1.0e-6, "{stands}");
    // The galaxy relays the word of tick 99 that the window's own ring does not have.
    let relayed = ring(&[(99, &[2])]);
    assert!(is_right(&goes(Some(&relayed), 2), 2));
    // Of two that are alike near the author's own speaks: the galaxy's says that the first ship did not turn.
    let mut other = Words::default();
    other.hear(stood(99, 100, &[1]));
    assert!(is_right(&goes(Some(&other), 1), 1));
    // Named once, it keeps its facing.
    let once = ring(&[(100, &[1])]);
    let words = History {
        own: &once,
        relayed: None,
        others: &[],
    };
    let gone = level.gone_on(words.beside(at), to, HOLD, HZ);
    assert!((ticks_off(&gone.rows[0], 1) - 3.0).abs() < 1.0e-6);
    // Back to a tick before it, and to its own.
    let back = level.gone_on(history(None).beside(at), UniverseTick(98), HOLD, HZ);
    assert!(off(&back.rows[0], 1, 98).iter().all(|off| *off < 1.0e-12));
    assert_eq!(
        level.gone_on(history(None).beside(at), at, HOLD, HZ),
        *level
    );
}

/// ★ G-NEAR-TURN, BEHIND A PAUSE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; FOUND by a wide run of the stories; written
/// before the cure): TWO WORDS THAT STAND MORE THAN ONE HOLD APART TELL NO TURN. System 7's computer pauses behind tick 100. Its next word
/// is of tick 112, and each ship stands there as it stood at tick 101.
/// - The word of tick 112 goes on to tick 114 with the turn between the ticks 99 and 100. RED on the text before, as predicted (the ships 1
///   and 3 turned a twelfth as fast, so they stood 1.833 ticks of their turn off).
/// - The ship 2 is named in the ticks 100 and 112 alone. Nobody knows how it turns, so it stands as its word says, two ticks off. RED, as
///   predicted (it turned a twelfth as fast: 1.833).
/// - All of them leave with tick 113, and the ring lets go of the words before the pause. The notes tell the same. RED, as predicted (alike).
/// - Two words that stand exactly one hold apart tell the turn, and where they stand one tick more apart they do not.
///
/// **Example.** A carrier rolls, and the orchestrator is out for a second. Behind it the carrier rolls on as it did, and the shuttle lies
/// still in its hangar. Before, both stood askew for a tick or two.
#[test]
fn g_near_turn_behind_a_pause_the_words_before_it_tell_the_turn() {
    let (at, to) = (UniverseTick(112), UniverseTick(114));
    // By how many ticks of its turn the ship `k` stands off in tick 103, where the word of tick 112 goes on by two.
    let off_by = |words: &Words, k: u64| {
        let relayed = None;
        let level = words.level_at(at).expect("the ring holds the tick");
        let beside = History {
            own: words,
            relayed,
            others: &[],
        }
        .beside(at);
        let gone = level.gone_on(beside, to, HOLD, HZ);
        let mut row = *row_in(&gone.rows, ship(k)).expect("the ship is there");
        row.pose.universe_tick = UniverseTick(103);
        let turn_of_a_tick = (10.0 * k as f64).to_radians() / f64::from(HZ);
        let [_, askew] = off(&row, k, 103);
        (askew / turn_of_a_tick * 1.0e3).round() / 1.0e3
    };
    let mut own = ring(&[(99, &[1, 3]), (100, &[1, 2, 3])]);
    own.hear(stood(112, 101, &[1, 2, 3]));
    let there = [1, 2, 3].map(|k| off_by(&own, k));
    own.hear(stood(113, 102, &[]));
    own.trim(UniverseTick(113));
    let ticks: Vec<u64> = own.ticks().map(|at| at.0).collect();
    assert_eq!(ticks, [112, 113]);
    let noted = [1, 2, 3].map(|k| off_by(&own, k));
    assert_eq!([there, noted], [[0.0, 2.0, 0.0]; 2]);
    // Nobody paused here: the word of tick 112 stands `apart` ticks behind the one before it, and so does the ship.
    let apart = [HOLD, HOLD + 1].map(|apart| {
        let mut words = Words::default();
        words.hear(stood(112 - apart, 101 - apart, &[1]));
        words.hear(stood(112, 101, &[1]));
        off_by(&words, 1)
    });
    assert_eq!(apart, [0.0, 2.0]);
}

/// ★ G-NEAR-TURN, THE NOTE (F8-16a, rule 16; FOUND by the wide run of the stories; written before its run). The second ship
/// leaves System 7 behind tick 100. The player's own computer hangs in that moment, so the picture stays old, while System
/// 7's ring goes on and lets go of tick 99. A picture of tick 101 still reads the level of tick 100 there: the ship goes on
/// with its turn, and the word that the turn is read off stands in the note alone. The same where the galaxy's ring has it.
///
/// PREDICTED on the text before: the ship stands askew by one tick of its turn of 20 degrees a second, 0.0175 radians.
#[test]
fn g_near_turn_the_note_keeps_the_word_that_the_ring_let_go() {
    let named: [(u64, &[u64]); 4] = [(99, &[1, 2]), (100, &[1, 2]), (101, &[1]), (102, &[1])];
    let mut ring = ring(&named);
    ring.trim(UniverseTick(101));
    assert_eq!(ring.first().map(|first| first.at.0), Some(100));
    let (nothing, at) = (Words::default(), UniverseTick(100));
    let level = ring.level_at(at).expect("the ring holds the tick");
    let histories = [(&ring, None), (&nothing, Some(&ring))];
    for (own, relayed) in histories {
        let history = History {
            own,
            relayed,
            others: &[],
        };
        let gone = level.gone_on(history.beside(at), UniverseTick(101), HOLD, HZ);
        let off = [1, 2].map(|k| off(&gone.rows[k as usize - 1], k, 101));
        assert!(
            off.as_flattened().iter().all(|off| *off < 1.0e-12),
            "{off:?}"
        );
    }
}

/// ★ G-HOP-GOES-ON (F8-16a, rule 16; written before its run): the hull whose window it is goes on through its star system by
/// the speed and the spin that the level states of it.
#[test]
fn g_hop_goes_on_with_the_hull() {
    let spin = DVec3::Y * 50.0_f64.to_radians();
    let placement = FramePlacement {
        orientation: DQuat::from_rotation_y(0.25),
        angular_velocity: spin,
        ..FramePlacement::moving(DVec3::Z * 9.0, DVec3::X * 7.0)
    };
    let child = ship(1);
    let level = WindowLevel {
        hop: Some(HopRow { child, placement }),
        ..stood(100, 100, &[])
    };
    let words = Words::default();
    let alone = History {
        own: &words,
        relayed: None,
        others: &[],
    };
    let gone = level.gone_on(alone.beside(level.at), UniverseTick(103), HOLD, HZ);
    let hop = gone.hop.expect("the hop goes on");
    let secs = 3.0 / f64::from(HZ);
    let faces = DQuat::from_rotation_y(0.25 + spin.y * secs);
    assert_eq!(
        (hop.child, hop.placement.velocity),
        (child, placement.velocity)
    );
    let here = LatticePos::at(hop.placement.origin_cell, hop.placement.origin);
    let here = here.delta_m(LatticePos::ORIGIN, SYSTEM.tier());
    assert!(
        here.distance(DVec3::new(7.0 * secs, 0.0, 9.0)) < 1.0e-12,
        "{here:?}"
    );
    assert!((faces.inverse() * hop.placement.orientation).xyz().length() < 1.0e-12);
}

/// ★ G-LAST-BY-NAME (F8-17b, stage S6, rule (q), ruling PH83; the step 1 plan's §3.128; written before its run): OF THOSE WHO ARE NAMED THE RINGS SAY WHAT THEY SAY OF ALL. System 7's own window
/// opened at tick 10 with the ships 1 to 4, which leave one by one, and one of them twice; the galaxy relayed System 7's ticks 7 and 8. For each choice of the ships 0 to 5, for each tick, with
/// the relayed ring and without it: the last words of the chosen ones, in the same order.
#[test]
fn g_last_by_name_of_those_who_are_named_the_rings_say_what_they_say_of_all() {
    let own = ring(&[
        (10, &[1, 2, 3, 4]),
        (11, &[1, 3, 4]),
        (12, &[1, 2]),
        (13, &[2]),
        (14, &[]),
    ]);
    let galaxy = ring(&[(7, &[1, 2, 3, 4, 5]), (8, &[1, 4, 5])]);
    let mut most = 0;
    for bits in 0..64_u64 {
        let named = (0..6).filter(|k| (bits >> k) & 1 == 1).map(ship);
        let named: Vec<RealmId> = named.collect();
        for (until, relayed) in (7..=15).flat_map(|at| [(at, None), (at, Some(&galaxy))]) {
            let history = History {
                own: &own,
                relayed,
                others: &[],
            };
            let [mut all, these] = [Whom::Each, Whom::These(&named)]
                .map(|whom| read(history.leavers(UniverseTick(until), whom)));
            all.retain(|(realm, ..)| named.contains(realm));
            assert_eq!(these, all, "of {named:?} up to tick {until}");
            most = most.max(these.len());
        }
    }
    assert_eq!(
        most,
        5 + 2 + 3,
        "the notes of both rings, and the relayed word"
    );
}

/// ★ G-ONE-HISTORY 2 (F8-17b, ruling PH86; the step 1 plan's §3.128; written before its run): THE WORDS OF THREE COMPUTERS ABOUT ONE HANGAR ARE ONE HISTORY. A carrier was in the galaxy up to
/// tick 8, in System 7 with the ticks 10 and 11, and over a planet from tick 14 on, and each of the three computers relayed who is in the hangar.
/// - The ship 2 left with tick 8: the galaxy's note says so.
/// - The ship 3 is in the galaxy's last word and in none behind it, so it left with tick 10, the next one that anybody has, and not with the planet's first one.
/// - The ships 1 and 4 are named by both older computers: each word says until when.
/// - The turn of a ship is read off the nearest word that anybody has.
/// - Where the carrier was in the galaxy again with tick 12, System 7's word of tick 10 is over with that one.
///
/// **Example.** A shuttle takes off from a carrier beside System 7, and the carrier dives into System 7 and down to a planet. A player on the planet sees the shuttle fly on.
#[test]
fn g_one_history_2_of_three_computers_each_word_counts() {
    let mut galaxy = ring(&[(7, &[1, 2, 3, 4]), (8, &[1, 3, 4])]);
    let own = ring(&[(14, &[1, 5])]);
    let left = |others: &[&Words]| {
        let history = History {
            own: &own,
            relayed: None,
            others,
        };
        let left = history.leavers(UniverseTick(14), Whom::Each);
        let left = left.map(|left| (left.last.realm, left.at.0, left.out.0));
        left.collect::<Vec<_>>()
    };
    let ends = |k: u64, at: u64, out: u64| (ship(k), at, out);
    let system = ring(&[(10, &[1, 4]), (11, &[1, 4, 5])]);
    let by_system = [1, 4, 5].map(|k| ends(k, 11, 14));
    let by_galaxy = [1, 3, 4].map(|k| ends(k, 8, 10));
    let told: Vec<_> = [ends(2, 7, 8)].into_iter().chain(by_system).collect();
    let told: Vec<_> = told.into_iter().chain(by_galaxy).collect();
    assert_eq!(left(&[&system, &galaxy]), told);
    let others = [&system, &galaxy];
    let history = History {
        own: &own,
        relayed: None,
        others: &others,
    };
    let read_off = [(14, 1), (11, 4), (10, 4), (8, 3), (14, 6)].map(|(at, k)| {
        let beside = history.beside(UniverseTick(at));
        let row = beside.of(ship(k));
        row.map(|row| row.pose.universe_tick.0)
    });
    assert_eq!(read_off, [Some(11), Some(10), Some(11), Some(7), None]);
    // The carrier cut through System 7.
    galaxy.hear(stood(12, 12, &[1]));
    let system = ring(&[(10, &[1, 4])]);
    let gone = [ends(2, 7, 8), ends(3, 8, 12), ends(4, 8, 12)];
    let there = [ends(1, 10, 12), ends(4, 10, 12), ends(1, 12, 14)];
    let told: Vec<_> = gone.into_iter().chain(there).collect();
    assert_eq!(left(&[&system, &galaxy]), told);
}

/// ★ G-ONE-HISTORY (F8-16a, rules 16 and 17; FOUND by the wide run of the stories; written before its run). A walker steps
/// out onto the third planet, and the window on System 7 round the planet opens at tick 10. The second ship leaves System 7
/// in that tick. The window's own ring knows nothing of it, and the galaxy relayed System 7's ticks 8 and 9: so the ship's
/// last word is there, and the word that its turn is read off. When the galaxy's word of tick 10 comes too, it has the note.
///
/// ★ A window that was open at the galaxy's word knows better who left since (FOUND by a wide run of the stories): where it
/// let go of the note, the ship is gone, and the galaxy's old word does not bring it back.
#[test]
fn g_one_history_a_new_window_knows_what_the_galaxy_relayed() {
    let own = ring(&[(10, &[1]), (11, &[1])]);
    let mut relayed = ring(&[(8, &[1, 2]), (9, &[1, 2])]);
    let left = |relayed: Option<&Words>, until: u64| {
        let history = History {
            own: &own,
            relayed,
            others: &[],
        };
        read(history.leavers(UniverseTick(until), Whom::Each))
    };
    assert_eq!(left(None, 11), [], "the window alone knows nobody who left");
    let named = [(ship(1), 9, None), (ship(2), 9, None)];
    assert_eq!(left(Some(&relayed), 10), named);
    let history = History {
        own: &own,
        relayed: Some(&relayed),
        others: &[],
    };
    let beside = history.beside(UniverseTick(9));
    let read_off = beside.of(ship(2)).map(|row| row.pose.universe_tick.0);
    assert_eq!(read_off, Some(8));
    assert_eq!(beside.of(ship(3)).copied(), None);
    // The galaxy's own word of the tick in which the ship left.
    relayed.hear(stood(10, 10, &[1]));
    assert_eq!(left(Some(&relayed), 10), [(ship(2), 9, Some(8))]);
    // A window that opens three ticks behind the galaxy's word names nobody before: rule 17's grace begins with its first
    // level. (Written after a control showed that no gate held it.)
    let late = ring(&[(12, &[1])]);
    let nine = ring(&[(9, &[1, 2])]);
    let history = History {
        own: &late,
        relayed: Some(&nine),
        others: &[],
    };
    let out = history.leavers(UniverseTick(12), Whom::Each);
    let out = out.map(|left| left.out.0);
    assert_eq!(out.collect::<Vec<_>>(), [12, 12]);
    // A window with no level yet knows as little: who is there is the galaxy's word alone.
    let nothing = Words::default();
    let history = History {
        own: &nothing,
        relayed: Some(&relayed),
        others: &[],
    };
    assert_eq!(read(history.leavers(UniverseTick(9), Whom::Each)), []);
    // The galaxy hangs since tick 9, and System 7's own window was open then. The second ship left with tick 10.
    let old = ring(&[(8, &[1, 2]), (9, &[1, 2])]);
    let mut open = ring(&[(9, &[1, 2]), (10, &[1]), (11, &[1]), (12, &[1]), (13, &[1])]);
    let left = |own: &Words| {
        let history = History {
            own,
            relayed: Some(&old),
            others: &[],
        };
        read(history.leavers(UniverseTick(13), Whom::Each))
    };
    open.trim(UniverseTick(12));
    assert_eq!(open.first().map(|level| level.at.0), Some(11));
    assert_eq!(left(&open), [(ship(2), 9, None)], "its note alone");
    open.forget(UniverseTick(10));
    assert_eq!(left(&open), []);
}

/// ★ G-NOBODY-SPOKE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; written before its run). One hold is
/// five ticks here. The gateway hears the ticks 10 to 12 and then 20. For a word of tick 12, and for one of tick 14 that a
/// neighbour relays, everybody was silent from there to tick 20 for longer than one hold; for one of tick 15 for four ticks
/// alone. A level of tick 14 that comes late cuts the silence: five ticks are left, which is no longer than one hold. And a
/// silence of one hold is none from the start.
#[test]
fn g_nobody_spoke_a_silence_of_everybody_is_longer_than_one_hold() {
    let at = UniverseTick;
    let hears = |ticks: &[u64]| {
        let mut spoken = Spoken::default();
        let tuning = WindowTuning::derive(2, 20);
        ticks
            .iter()
            .for_each(|tick| spoken.hear(at(*tick), &tuning));
        spoken
    };
    let since = |spoken: &Spoken, now: u64| {
        [8, 12, 13, 14, 15, 20].map(|word| spoken.nobody_spoke(at(word), at(now), 5))
    };
    let silent = hears(&[10, 11, 12, 20]);
    assert_eq!(since(&silent, 20), [true, true, true, false, false, false]);
    // ★ The world went on for the other ticks alone (F8-16c, F38; written before its run): of the seven in which nobody spoke none counts for a
    // word from before them, and all count for one that they do not leave a silence behind. A picture from before their end knows of none.
    let went_on = |at: u64| {
        [10, 12, 13, 14, 20, 21]
            .map(|word| silent.world_ticks(UniverseTick(word), UniverseTick(at), 5))
    };
    assert_eq!(went_on(20), [3, 1, 1, 6, 0, 0]);
    assert_eq!(went_on(19), [9, 7, 6, 5, 0, 0]);
    // What an older word says stands still from the last tick before the silence on, and what a word in it says from its own tick on.
    let stands = |word: u64| silent.stands_since(at(word), at(20), 5);
    let stands = [8, 12, 13, 14].map(stands);
    assert_eq!(
        stands,
        [Some(12), Some(12), Some(13), None].map(|tick| tick.map(at))
    );
    assert_eq!(since(&silent, 25), since(&silent, 20));
    assert_eq!(
        since(&silent, 19),
        [false; 6],
        "a picture from before its end"
    );
    // A level that comes late: the longer half stays where it is long enough.
    assert_eq!(since(&hears(&[10, 11, 12, 20, 14]), 20), [false; 6]);
    let halves = [&[10, 30, 13][..], &[10, 30, 27][..]];
    let silence = |spoken: Spoken| spoken.silence.map(|held| (held.from.0, held.to.0));
    let halves = halves.map(|ticks| silence(hears(ticks)));
    assert_eq!(halves, [Some((13, 30)), Some((10, 27))]);
    // One that comes late beside the silence changes nothing, and the same tick again neither.
    assert_eq!(hears(&[10, 12, 20, 11, 20]).silence, silent.silence);
    // One hold is no silence, nor is the time before the first word; and the newest silence is the one that counts.
    assert_eq!(since(&hears(&[10, 11, 12, 18]), 18), [false; 6]);
    assert_eq!(since(&hears(&[20]), 20), [false; 6]);
    let twice = silence(hears(&[10, 20, 21, 30]));
    assert_eq!(twice, Some((21, 30)));
    let then_short = silence(hears(&[10, 20, 21, 24, 30]));
    assert_eq!(then_short, Some((10, 20)), "a short one is none");
}

/// ★ G-NOBODY-SPOKE 2 (F8-17b, ruling PH86; the step 1 plan's §3.128; written with the cure that G-STANDS-OFF 2 asks for): in how many ticks nobody spoke, however short each silence was. The
/// gateway hears the ticks 10, 11, 14, 15 and 19, some of them from two computers and 14 late, so nobody spoke in the ticks 12, 13, 16, 17 and 18.
/// - Between two ticks these count alone. The ticks before the first word count as said, and the ones behind the last word as silent.
/// - Eleven ticks are remembered here, one more than a silence can have: a word from before the oldest one of them is as old as the clock says. An older tick that comes late then changes nothing.
#[test]
fn g_nobody_spoke_2_each_tick_in_which_nobody_spoke_counts() {
    let tuning = WindowTuning::derive(2, 20);
    let hears = |ticks: &[u64]| {
        let mut spoken = Spoken::default();
        let ticks = ticks.iter().map(|tick| UniverseTick(*tick));
        ticks.for_each(|tick| spoken.hear(tick, &tuning));
        spoken
    };
    let silent = |spoken: &Spoken, between: &[(u64, u64)]| {
        let silent = between
            .iter()
            .map(|(word, at)| spoken.silent_ticks(UniverseTick(*word), UniverseTick(*at)));
        silent.collect::<Vec<_>>()
    };
    let spoken = hears(&[10, 10, 11, 15, 14, 14, 15, 19]);
    let between = [(10, 19), (12, 19), (13, 17), (15, 15), (19, 15)];
    assert_eq!(silent(&spoken, &between), [5, 4, 2, 0, 0]);
    let outside = [(5, 11), (5, 19), (0, 9), (19, 25), (17, 25)];
    assert_eq!(silent(&spoken, &outside), [0, 5, 0, 6, 7]);
    assert_eq!(silent(&Spoken::default(), &[(5, 11)]), [0]);
    let busy: Vec<u64> = [8].into_iter().chain(13..=22).collect();
    assert_eq!(silent(&hears(&busy), &[(5, 22), (8, 22)]), [4, 4]);
    for more in [&[23][..], &[23, 9]] {
        let busy: Vec<u64> = busy.iter().chain(more).copied().collect();
        assert_eq!(silent(&hears(&busy), &[(5, 23), (13, 23)]), [0, 0]);
    }
}

/// ★ G-CLOCK-STANDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by a review), the table of a silence
/// in which the clock stands: each word comes in a tick of the gateway's own, and more than five of them between the word of
/// tick 12 and the next one are a silence, whatever the clock says.
/// - Tick 13 comes behind six of them: a silence for a word of tick 12 or an older one, and for no newer one.
/// - A second computer that says tick 12 again meanwhile says nothing new, so the silence goes on.
/// - The clock goes on at tick 15, and tick 14 comes late: it does not end the silence, which is before tick 14.
/// - Where tick 13 comes late in its place, the time in which the clock stood is before tick 13 too: a word of tick 13 is
///   from behind it. (Written after a control showed that no gate held it.)
/// - Five of them are none.
#[test]
fn g_clock_stands_the_gateway_counts_a_silence_by_its_own_ticks_too() {
    let hears = |said: &[(u64, u64)]| {
        let mut spoken = Spoken::default();
        for (now, tick) in said {
            spoken.is_now(*now);
            spoken.hear(UniverseTick(*tick), &WindowTuning::derive(2, 20));
        }
        spoken
    };
    let silent_for = |spoken: &Spoken, at: u64| {
        let word = |word: u64| spoken.nobody_spoke(UniverseTick(word), UniverseTick(at), 5);
        [11, 12, 13, 14].map(word)
    };
    let stood = hears(&[(1, 11), (2, 12), (9, 13)]);
    assert_eq!(silent_for(&stood, 13), [true, true, false, false]);
    assert_eq!(
        silent_for(&stood, 12),
        [false; 4],
        "a picture from before its end"
    );
    let again = hears(&[(1, 11), (2, 12), (6, 12), (9, 13), (10, 14)]);
    assert_eq!(silent_for(&again, 14), [true, true, false, false]);
    for comes_late in [14, 13] {
        let late = hears(&[(1, 11), (2, 12), (9, 15), (10, comes_late)]);
        assert_eq!(silent_for(&late, 15), [true, true, false, false]);
    }
    let short = hears(&[(1, 11), (2, 12), (8, 13)]);
    assert_eq!(silent_for(&short, 13), [false; 4]);
}

/// ★ G-FIRST-LIST, THE RING (F8-17b, rule (o); ruling PH83; the step 1 plan's §3.128; written before its run): the words of a ring begin with a tick.
/// 1. The ship 2 leaves with the level of tick 12, and the ship 3 with the one of tick 13. The words begin with tick 12: the older levels go, and nobody left with the
///    first one. That the ship 3 left with the next one is known still.
/// 2. ★ The first tick that was ever heard stays the first one where it is no older than the new beginning, also where the ring let go of its level since.
/// 3. Where no level is left, the ring is as one that heard nothing: the next level is its first one.
///
/// PREDICTED on the text before: FAILS at 1. (the note of tick 12 stays) and at 2. (the oldest level that is held is taken for the first one).
#[test]
fn g_first_list_the_words_of_a_ring_begin_with_a_tick() {
    let said: [(u64, &[u64]); 4] = [
        (10, &[1, 2, 3]),
        (11, &[1, 2, 3]),
        (12, &[1, 3]),
        (13, &[1]),
    ];
    let begins = |mut words: Words, from: u64| {
        words.begins_with(UniverseTick(from));
        let ticks: Vec<u64> = words.ticks().map(|at| at.0).collect();
        let left: Vec<RealmId> = words.left_lately().collect();
        (ticks, left, words.began().map(|at| at.0))
    };
    let first = begins(ring(&said), 12);
    let mut trimmed = ring(&said);
    trimmed.keep(2);
    let second = begins(trimmed, 0);
    let is_so = [
        (vec![12, 13], vec![ship(3)], Some(12)),
        (vec![12, 13], vec![ship(2), ship(3)], Some(10)),
    ];
    assert_eq!([first, second], is_so);
    // 3.
    let mut later = ring(&said);
    later.begins_with(UniverseTick(14));
    later.hear(stood(15, 15, &[1]));
    assert_eq!(later, ring(&[(15, &[1])]));
}
