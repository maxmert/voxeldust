//! ★ G-LEFT-OUT (F8-16c, rule B-1; ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (hhhhhhhhhh) and (ffffffffffff); written
//! before its code): a figure that five seconds of pictures leave out is not there.
//!
//! One picture that lacks a figure says nothing, because a datagram can be lost. But a computer names each figure in the
//! player's reach at each tick. So the client needs no word when a figure is gone.
//!
//! **Example.** A pilot flies past a festival, and five thousand people are too far away to be seen. Nobody tells the pilot's
//! client about each of them. Five seconds later the client holds none of them.

use super::*;

/// Five seconds of pictures at 20 ticks a second.
const LIFE: u64 = 100;

/// The player's own figure, and a friend.
const OWN: u64 = 1;
const FRIEND: u64 = 2;

/// The star system in which the player stands, and the next one.
const HERE: u64 = 7;
const NEXT: u64 = 8;

/// A client that knows its own figure and the rate.
fn a_view(hz: f64) -> DeliveredView {
    let mut view = DeliveredView::default();
    view.set_own_entity(ent(OWN));
    view.set_tick_hz(hz);
    view
}

/// One datagram of the picture of `system` at `tick`: each of `who` stands `tick` metres from the middle.
fn says(view: &mut DeliveredView, system: u64, tick: u64, who: &[u64]) {
    let sub = SubId(system as u32);
    let rows = who.iter().map(|figure| (ent(*figure), tick as f64));
    let mut snap = snap(sub, tick, tick, rows.collect());
    for row in &mut snap.entities {
        row.pose.frame = FrameRef::SystemSpace {
            system_seed: system,
        };
    }
    assert_eq!(view.on_snapshot(&s(sub), snap), SnapshotVerdict::Apply);
}

/// Who is drawn in the picture of `system` at the moment of `tick`, and where.
fn drawn(view: &DeliveredView, system: u64, tick: u64) -> Vec<(u64, f64)> {
    let rows = view.rendered_in(Some(RealmId::System(system)), tick as f64);
    let number = |entity: EntityId| (1..=60).find(|n| ent(*n) == entity);
    let mut rows: Vec<(u64, f64)> = rows
        .iter()
        .filter_map(|(entity, _, pose)| Some((number(*entity)?, rpw(pose).x)))
        .collect();
    rows.sort_by_key(|(figure, _)| *figure);
    rows
}

/// Who is drawn there, without the places.
fn who(view: &DeliveredView, system: u64, tick: u64) -> Vec<u64> {
    let rows = drawn(view, system, tick).into_iter();
    rows.map(|(figure, _)| figure).collect()
}

/// ★ (1), (2) A friend leaves the pictures: the friend stands at its last place for five seconds of pictures and then it is gone,
/// at each rate; and its next row brings it back.
///
/// PREDICTED on the text before: FAILS (the friend stands there for ever).
#[test]
fn g_left_out_a_figure_that_five_seconds_of_pictures_leave_out_is_gone() {
    for hz in [20.0, 50.0] {
        let life = (5.0 * hz) as u64;
        let mut view = a_view(hz);
        (1..=10).for_each(|tick| says(&mut view, HERE, tick, &[OWN, FRIEND]));
        let last = 10 + life;
        (11..=last).for_each(|tick| says(&mut view, HERE, tick, &[OWN]));
        let stands = vec![(OWN, last as f64), (FRIEND, 10.0)];
        assert_eq!(drawn(&view, HERE, last), stands, "{hz} Hz: at its place");
        says(&mut view, HERE, last + 1, &[OWN]);
        assert_eq!(who(&view, HERE, last + 1), [OWN], "{hz} Hz: gone");
        assert_eq!(view.subs_holding(ent(FRIEND)), []);
        says(&mut view, HERE, last + 2, &[OWN, FRIEND]);
        let back = (last + 2) as f64;
        let both = vec![(OWN, back), (FRIEND, back)];
        assert_eq!(drawn(&view, HERE, last + 2), both, "{hz} Hz: back");
    }
}

/// ★ (3) A BAD LINE LOSES NOBODY: eighteen figures come in six datagrams a tick, and three of ten datagrams are lost, for a
/// minute. PREDICTED: passes on both texts (it holds the rule back).
#[test]
fn g_left_out_a_line_that_loses_three_of_ten_datagrams_loses_nobody() {
    let mut view = a_view(20.0);
    let groups: Vec<Vec<u64>> = (0..6).map(|g| (3 * g + 1..=3 * g + 3).collect()).collect();
    let everybody: Vec<u64> = (1..=18).collect();
    let is_lost = |tick: u64, group: u64| {
        let drawn = (tick * 31 + group).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
        (tick > 1) & (drawn % 10 < 3)
    };
    let mut lost = 0;
    for tick in 1..=1_200 {
        for (nth, group) in (0..).zip(&groups) {
            let gone = is_lost(tick, nth);
            lost += u64::from(gone);
            (!gone).then(|| says(&mut view, HERE, tick, group));
        }
        assert_eq!(who(&view, HERE, tick), everybody, "tick {tick}");
    }
    assert!((1_900..2_500).contains(&lost), "{lost} of 7200 were lost");
}

/// ★ (3b) THE LOSS OF ONE CUBE: a full line can lose the same datagram of each tick. For four seconds the figures of that cube
/// stand still; for six seconds they are gone behind the fifth, and they come back with their first row.
///
/// PREDICTED on the text before: FAILS at the six seconds (the figures stand there).
#[test]
fn g_left_out_the_datagram_of_one_cube_is_lost_for_four_seconds_and_for_six() {
    for (lost_s, are_gone) in [(4, false), (6, true)] {
        let mut view = a_view(20.0);
        let ends = 10 + 20 * lost_s;
        for tick in 1..=ends {
            says(&mut view, HERE, tick, &[OWN, FRIEND]);
            (tick <= 10).then(|| says(&mut view, HERE, tick, &[3, 4]));
            let here = if are_gone & (tick > 10 + LIFE) {
                vec![OWN, FRIEND]
            } else {
                vec![OWN, FRIEND, 3, 4]
            };
            assert_eq!(who(&view, HERE, tick), here, "{lost_s} s, tick {tick}");
        }
        says(&mut view, HERE, ends + 1, &[OWN, FRIEND]);
        says(&mut view, HERE, ends + 1, &[3, 4]);
        assert_eq!(who(&view, HERE, ends + 1), [OWN, FRIEND, 3, 4]);
    }
}

/// ★ (4) A COMPUTER THAT SAYS NOTHING LOSES NOBODY: the star system's computer pauses for a minute, and its next pictures name the
/// friend one tick later than the player. PREDICTED: passes on both texts.
#[test]
fn g_left_out_a_silent_computer_loses_nobody() {
    let mut view = a_view(20.0);
    (1..=10).for_each(|tick| says(&mut view, HERE, tick, &[OWN, FRIEND]));
    says(&mut view, HERE, 1_211, &[OWN]);
    assert_eq!(who(&view, HERE, 1_211), [OWN, FRIEND]);
    says(&mut view, HERE, 1_212, &[OWN, FRIEND]);
    assert_eq!(who(&view, HERE, 1_212), [OWN, FRIEND]);
}

/// ★ (5) THE PLAYER'S OWN FIGURE STAYS: its datagrams are lost for ten seconds, and the friend's come. PREDICTED: passes on both
/// texts.
#[test]
fn g_left_out_the_players_own_figure_stays() {
    let mut view = a_view(20.0);
    (1..=10).for_each(|tick| says(&mut view, HERE, tick, &[OWN, FRIEND]));
    for tick in 11..=210 {
        says(&mut view, HERE, tick, &[FRIEND]);
        assert_eq!(who(&view, HERE, tick), [OWN, FRIEND], "tick {tick}");
    }
}

/// ★ (6) IT IS ONE REALM'S FACT: the friend stands in two pictures at a crossing. The last realm leaves the friend out, and the
/// next one names the friend at each tick: the friend goes there and stays here.
///
/// PREDICTED on the text before: FAILS (the friend stands in both for ever).
#[test]
fn g_left_out_a_friend_who_crossed_goes_in_the_last_realm_alone() {
    let mut view = a_view(20.0);
    (1..=10).for_each(|tick| says(&mut view, HERE, tick, &[OWN, FRIEND]));
    for tick in 11..=11 + LIFE {
        says(&mut view, HERE, tick, &[OWN]);
        says(&mut view, NEXT, tick, &[OWN, FRIEND]);
        assert_eq!(who(&view, NEXT, tick), [OWN, FRIEND], "tick {tick}");
        let here = if tick > 10 + LIFE {
            vec![OWN]
        } else {
            vec![OWN, FRIEND]
        };
        assert_eq!(who(&view, HERE, tick), here, "tick {tick}");
    }
}
