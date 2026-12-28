//! G-CLOCK-GOES-ON (the physics track's F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 2): a computer's clock
//! goes on by the time that passed, and not by the words that came.

use super::*;
use crate::universe_clock::GAME;
use vd_core::{EpochId, UniverseTick};

const ORCH: NodeId = NodeId(1);
/// How far past the newest word a clock goes at most: the window less one beat, as the game derives it at 20 Hz.
const REACH: u64 = 47;

/// One tick of the follower in which its own clock did not go on by one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Odd {
    tick: u64,
    step: i64,
}

fn word(tick: u64) -> Inbound {
    let flow = InterShardFlow::Directory(DirectoryOp::ClockSync {
        universe_tick: UniverseTick(tick),
        epoch: EpochId(7),
    });
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Membership,
        bytes: postcard::to_allocvec(&flow).expect("a word encodes").into(),
    }
}

/// Run a follower for `ticks` ticks. The orchestrator says the tick n at the time n, and `comes(n)` is the time at which the
/// follower hears it (none for a word that is lost). Each tick in which its clock did not go on by one, from the first word on.
fn odd_ticks(ticks: u64, comes: impl Fn(u64) -> Option<u64>) -> Vec<Odd> {
    let mut world = World::new();
    world.insert_resource(InboundBox::default());
    world.insert_resource(ClockSample::default());
    let mut schedule = vd_sim::schedule::tick_schedule();
    register_clock_follower(&mut world, &mut schedule, ORCH, GAME);
    let mut odd = Vec::new();
    let mut before = None;
    for tick in 1..=ticks {
        // (A follower whose own rate is slow hears the word of its own tick before that tick.)
        let words = (1..=tick + 20).filter(|said| comes(*said) == Some(tick));
        world.resource_mut::<InboundBox>().0 = words.map(word).collect();
        schedule.run(&mut world);
        let sample = world.resource::<ClockSample>();
        let now = sample.synced.then_some(sample.universe_tick.0 as i64);
        let step = now.zip(before).map(|(now, before)| now - before);
        odd.extend(
            step.filter(|step| *step != 1)
                .map(|step| Odd { tick, step }),
        );
        before = now;
    }
    odd
}

/// ★ G-CLOCK-GOES-ON: the line between the orchestrator and a planet's computer. Required: the clock goes on by one in each
/// tick, whatever the line does to one word; it goes [`REACH`] ticks past the newest word at most; it never goes back.
///
/// PREDICTED on the text before: FAILS at the first late word (the clock stands in that tick, and jumps two in the next one).
///
/// **Example.** The planet flies at 30 km/s. One word of the orchestrator is 50 ms late. Before, the planet stood for that
/// tick, and a player who floats beside it flew on: 1 500 m.
#[test]
fn g_clock_goes_on_by_the_time_that_passed() {
    let steady = |said: u64| Some(said + 1);
    let late = |said: u64| Some(said + 1 + u64::from(said == 50));
    let lost = |said: u64| (said != 50).then_some(said + 1);
    let cut_short = |said: u64| {
        Some(if (50..60).contains(&said) {
            61
        } else {
            said + 1
        })
    };
    // (Each third word a tick late, for four times ten beats: the clock leads these, and it leads the others by nothing.)
    let uneven = |said: u64| Some(said + 1 + u64::from(said.is_multiple_of(3)));
    let runs = [
        odd_ticks(100, steady),
        odd_ticks(100, late),
        odd_ticks(100, lost),
        odd_ticks(100, cut_short),
        odd_ticks(400, uneven),
    ];
    assert_eq!(runs, [vec![], vec![], vec![], vec![], vec![]]);
    // A cut that is longer than the reach: the clock stands there, and the first word behind the cut takes it on at once.
    let cut = odd_ticks(300, |said| {
        Some(if (50..150).contains(&said) {
            151
        } else {
            said + 1
        })
    });
    let stood = (50 + REACH + 1..151).map(|tick| Odd { tick, step: 0 });
    let jumps = 1 + (150 - (50 + REACH));
    let healed = Odd {
        tick: 151,
        step: jumps as i64,
    };
    assert_eq!(cut, stood.chain([healed]).collect::<Vec<Odd>>());
}

/// ★ G-CLOCK-GOES-ON, A COMPUTER THAT HUNG: a planet's computer hangs for five ticks while its line to the orchestrator is
/// cut. Required: in its next tick its clock goes on by six, and it says so (each thing of the planet takes six steps of its
/// law); then by one, as always. A hang that is longer than the reach brings the clock [`REACH`] ticks past the newest word.
/// The first word of all is no time that passed.
///
/// **Example.** The switch between two racks restarts, and the planet's computer hangs for 250 ms with it. A crate on the
/// planet falls on for six ticks in the next one, beside the players that other computers move.
#[test]
fn g_clock_goes_on_by_the_ticks_of_a_hang() {
    let mut world = World::new();
    world.insert_resource(InboundBox::default());
    world.insert_resource(ClockSample::default());
    let mut schedule = vd_sim::schedule::tick_schedule();
    register_clock_follower(&mut world, &mut schedule, ORCH, GAME);
    let ticks = [
        (1, vec![word(100)]),
        (6, vec![]),
        (1, vec![]),
        (100, vec![]),
    ];
    let seen = ticks.map(|(passed, words)| {
        world.resource_mut::<InboundBox>().0 = words;
        world.resource_mut::<ClockSample>().passed = passed;
        schedule.run(&mut world);
        let sample = world.resource::<ClockSample>();
        (sample.universe_tick.0, sample.elapsed)
    });
    assert_eq!(
        seen,
        [(100, 0), (106, 6), (107, 1), (100 + REACH, REACH - 7)]
    );
}

/// ★ G-CLOCK-GOES-ON, THE RATES: a line that gets three ticks slower for good, and a computer whose own clock runs one part
/// in 500 fast, and one that runs as much slow (a crystal's is one in 10 000). Required: the clock corrects it by one tick
/// at a time, 100 ticks apart at least, and does nothing else.
///
/// **Example.** The gateway's line to the orchestrator takes another way, and each word takes 150 ms longer. In the next 15
/// seconds each planet stands for one tick three times. Before, all of them stood for three ticks at once.
#[test]
fn g_clock_goes_on_and_corrects_a_rate_one_tick_at_a_time() {
    let slower_line = |said: u64| Some(said + 1 + 3 * u64::from(said >= 100));
    // The word n is said at the time n. The own tick k of a computer that is fast comes at the time k · 499 / 500.
    let fast = |said: u64| Some(((said + 1) * 500).div_ceil(499));
    let slow = |said: u64| Some(((said + 1) * 500).div_ceil(501));
    let runs = [
        odd_ticks(2_000, slower_line),
        odd_ticks(2_000, fast),
        odd_ticks(2_000, slow),
    ];
    let seen = runs.map(|odd| {
        let steps: Vec<i64> = odd.iter().map(|odd| odd.step).collect();
        let apart = odd.windows(2).map(|pair| pair[1].tick - pair[0].tick).min();
        (steps, apart.unwrap_or(0))
    });
    assert_eq!(seen[0], (vec![0; 3], 100));
    let is_right = |(steps, apart): &(Vec<i64>, u64), step: i64| {
        (3..=4).contains(&steps.len()) & steps.iter().all(|each| *each == step) & (*apart >= 400)
    };
    let rates = [is_right(&seen[1], 0), is_right(&seen[2], 2)];
    assert_eq!(
        rates,
        [true, true],
        "(the fast computer, the slow one): {seen:?}"
    );
}
