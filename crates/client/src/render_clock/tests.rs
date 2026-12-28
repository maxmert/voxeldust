use super::*;

/// A clock of 120 ms at 20 ticks a second: a buffer of 2.4 ticks.
fn clock() -> RenderClock {
    RenderClock::new(ClientInterpTuning::DEFAULT)
}

/// Everything came up to the tick `tick`, at the client's own second `now_s`.
fn says(clock: &mut RenderClock, tick: u64, now_s: f64) {
    clock.observe(UniverseTick(tick), UniverseTick(tick), now_s);
}

fn near(read: Option<f64>, wanted: f64) {
    let read = read.expect("a word came");
    assert!((read - wanted).abs() < 1.0e-9, "{read} against {wanted}");
}

#[test]
fn the_clock_states_its_tuning() {
    assert_eq!(clock().tuning(), ClientInterpTuning::DEFAULT);
}

#[test]
fn no_moment_before_the_first_tick() {
    let mut c = clock();
    assert_eq!((c.cursor(1.0), c.freshest_tick()), (None, None));
    // The rate is learned first, and nothing is drawn yet.
    c.set_tick_hz(50.0);
    assert_eq!(c.cursor(1.0), None);
}

#[test]
fn the_newest_tick_stays_where_an_older_word_comes() {
    let mut c = clock();
    says(&mut c, 100, 10.0);
    let was = c.cursor(10.0);
    says(&mut c, 90, 10.0);
    says(&mut c, 100, 10.0);
    assert_eq!((c.freshest_tick(), c.cursor(10.0)), (Some(100), was));
}

#[test]
fn the_moment_stands_one_buffer_behind_and_goes_to_the_newest_tick_at_most() {
    let mut c = clock();
    says(&mut c, 100, 10.0);
    near(c.cursor(10.0), 97.6);
    near(c.cursor(10.05), 98.6);
    // Half a second with no word: it stands at the newest tick.
    near(c.cursor(10.5), 100.0);
}

/// The player's figure of tick 103 is here, and the planets of the tick 100 are the last ones: the moment stands at 100. It goes
/// on evenly from there when the planets come, because it is less than one buffer behind.
#[test]
fn the_moment_goes_to_the_last_tick_of_which_everything_came() {
    let mut c = clock();
    says(&mut c, 100, 10.0);
    for (tick, now_s) in [(101, 10.05), (102, 10.10), (103, 10.15)] {
        c.observe(UniverseTick(tick), UniverseTick(100), now_s);
    }
    assert_eq!(c.freshest_tick(), Some(103));
    near(c.cursor(10.15), 100.0);
    near(c.cursor(10.17), 100.0);
    // The server's time is 103.4 now, so the moment is one tick behind: it goes on from 100, a twentieth faster.
    says(&mut c, 103, 10.17);
    near(c.cursor(10.17), 100.0);
    near(c.cursor(10.19), 100.42);
}

#[test]
fn a_rate_that_is_learned_late_changes_the_speed_and_not_the_moment() {
    let mut c = clock();
    says(&mut c, 100, 10.0);
    c.set_tick_hz(10.0);
    near(c.cursor(10.0), 97.6);
    near(c.cursor(10.1), 98.6);
}

/// The first word comes, and so does each later one, by this table: a word that is late moves nothing, and one that is less
/// late than the others takes the moment ahead by a twentieth of its speed at most.
#[test]
fn a_late_word_moves_nothing_and_a_less_late_one_only_slowly() {
    let mut c = clock();
    says(&mut c, 100, 10.0);
    // 40 ms late: the moment goes on evenly.
    says(&mut c, 101, 10.09);
    near(c.cursor(10.09), 99.4);
    near(c.cursor(10.10), 99.6);
    // 50 ms less late than the first one: the moment goes a twentieth faster until it is there.
    says(&mut c, 103, 10.10);
    near(c.cursor(10.10), 99.6);
    near(c.cursor(10.20), 99.6 + 2.0 * 1.05);
}

/// What one tape did to the moment that is drawn, at sixty frames a second.
#[derive(Debug, Default, PartialEq)]
struct Drawn {
    /// Frames in which it went back, and in which it was past the last tick of which everything had come.
    back: u32,
    past: u32,
    /// Frames in which it went slower or faster than a twentieth off its speed, and the moments (seconds, rounded) of a jump.
    uneven: u32,
    jumps: Vec<f64>,
}

/// A line of `hz` ticks a second for thirty seconds. Each word takes 30 ms and what `late_ms` says of its number more, or it
/// is lost. The server's clock stands for `stands_s` seconds behind the tenth one, and the line is cut for `cut_s` seconds
/// then. The other feed comes `other_ticks` ticks behind this one, and it is silent for `silent_s` seconds behind the tenth
/// one. The client reads twenty times a second. Whether the gate can say what is wrong with the moment: from the second
/// second on.
struct Tape<'a> {
    hz: f64,
    late_ms: &'a dyn Fn(u64) -> Option<f64>,
    stands_s: f64,
    cut_s: f64,
    other_ticks: f64,
    silent_s: f64,
}

impl Tape<'_> {
    /// A line of `hz` ticks a second with nothing wrong.
    fn even(hz: f64) -> Tape<'static> {
        Tape {
            hz,
            late_ms: &|_| Some(0.0),
            stands_s: 0.0,
            cut_s: 0.0,
            other_ticks: 0.0,
            silent_s: 0.0,
        }
    }

    /// When each word of a feed comes: `behind_s` later than this line says, and none in the `silent_s` seconds.
    fn words(&self, behind_s: f64, silent_s: f64) -> Vec<(f64, UniverseTick)> {
        let words = (0..(30.0 * self.hz) as u64).filter_map(|n| {
            let at_s = n as f64 / self.hz;
            let sent_s = at_s + if at_s >= 10.0 { self.stands_s } else { 0.0 };
            let is_cut = (sent_s >= 10.0) & (sent_s < 10.0 + self.cut_s.max(silent_s));
            let late_ms = (self.late_ms)(n).filter(|_| !is_cut)?;
            let comes_s = sent_s + 0.030 + late_ms / 1_000.0 + behind_s;
            Some((comes_s, UniverseTick(1_000 + n)))
        });
        let mut words: Vec<(f64, UniverseTick)> = words.collect();
        words.sort_by(|a, b| a.0.total_cmp(&b.0));
        words
    }
}

fn play(tape: &Tape<'_>) -> Drawn {
    let feeds = [(0.0, 0.0), (tape.other_ticks / tape.hz, tape.silent_s)];
    let feeds = feeds.map(|(behind_s, silent_s)| tape.words(behind_s, silent_s));
    let mut feeds = feeds.map(|words| words.into_iter().peekable());
    let mut clock = RenderClock::new(ClientInterpTuning {
        tick_hz: tape.hz,
        ..ClientInterpTuning::DEFAULT
    });
    let (mut drawn, mut last) = (Drawn::default(), None);
    let mut came = [None::<UniverseTick>; 2];
    // (The client's core reads in each third frame, which is twenty times a second.)
    for frame in 0..29 * 60_u32 {
        let now_s = f64::from(frame) / 60.0;
        if frame % 3 == 0 {
            for (feed, came) in feeds.iter_mut().zip(&mut came) {
                while let Some((_, tick)) = feed.next_if(|(comes_s, _)| *comes_s <= now_s) {
                    *came = (*came).max(Some(tick));
                }
            }
            let (newest, whole) = (came[0].max(came[1]), came[0].min(came[1]));
            if let Some((newest, whole)) = newest.zip(whole) {
                clock.observe(newest, whole, now_s);
            }
        }
        let now = clock.cursor(now_s);
        if let Some((now, last)) = now.zip(last).filter(|_| now_s > 2.0) {
            let whole = came[0].min(came[1]).map_or(0.0, tick_to_f64);
            let speed: f64 = (now - last) * 60.0 / tape.hz;
            drawn.back += u32::from(speed < -1.0e-9);
            drawn.past += u32::from(now > whole);
            drawn.uneven += u32::from((speed - 1.0).abs() > SLEW + 1.0e-6);
            let jump = (speed > 2.0).then(|| (now_s * 10.0).round() / 10.0);
            drawn.jumps.extend(jump);
        }
        last = now;
    }
    drawn
}

/// The number `n` of a run of draws, from nought to one.
fn draw(n: u64) -> f64 {
    let mut z = n.wrapping_add(1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
}

/// A line: its name, and by how much the word of a tick comes late, in milliseconds; `None` is a word that never comes.
type Line<'a> = (&'a str, &'a dyn Fn(u64) -> Option<f64>);

/// ★ G-SCREEN-CLOCK, AN ORDINARY LINE (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 4; written before its run).
/// Twenty and fifty ticks a second, and eight lines: even; each third word 40 ms late; each word up to 40 ms late; each
/// twentieth word lost; 40 ms slower for good from the tenth second on; slower and slower, by 240 ms in the end; and a
/// server whose clock goes one part in five hundred faster, or slower. Required, at sixty frames a second: the moment that is
/// drawn never goes back and never past the newest tick, and in each frame it goes at its speed to a twentieth.
///
/// PREDICTED on the text before: FAILS on each line but the even one of twenty ticks (the clock started anew at each word,
/// so the moment went back by as much as the word was late).
#[test]
fn g_screen_clock_an_ordinary_line_is_one_even_motion() {
    for hz in [20.0, 50.0] {
        let at_ms = |n: u64| n as f64 * 1_000.0 / hz;
        let lines: [Line; 8] = [
            ("even", &|_| Some(0.0)),
            ("each third word late", &|n| {
                Some(if n % 3 == 0 { 40.0 } else { 0.0 })
            }),
            ("each word a little late", &|n| Some(40.0 * draw(n))),
            ("each twentieth word lost", &|n| {
                (n % 20 != 7).then_some(0.0)
            }),
            ("slower for good", &|n| {
                Some(if at_ms(n) >= 1.0e4 { 40.0 } else { 0.0 })
            }),
            ("slower and slower", &|n| Some(0.008 * at_ms(n))),
            ("a fast server", &|n| Some(-0.002 * at_ms(n))),
            ("a slow server", &|n| Some(0.002 * at_ms(n))),
        ];
        for (name, late_ms) in lines {
            let tape = Tape {
                late_ms,
                ..Tape::even(hz)
            };
            assert_eq!(play(&tape), Drawn::default(), "{hz} ticks a second, {name}");
        }
    }
}

/// ★ G-SCREEN-CLOCK, THE SERVER'S CLOCK STANDS, OR THE LINE IS CUT (F8-16b, rule 4; written before its run), for 0.4, one and
/// five seconds behind the tenth one. Required: the moment never goes back and never past the newest tick.
/// - Where the server's clock stood, the picture stands for that time and for one buffer at most, and then it goes on
///   evenly: there is no jump, because the universe did not go on.
/// - Where the line was cut, the universe went on: the picture is there in one jump.
///
/// PREDICTED on the text before: FAILS (it ran past the newest tick, and came back).
///
/// **Example.** The orchestrator's program hangs for five seconds, and the whole universe stands. A player sees the sky stand
/// for five seconds and go on from there.
#[test]
fn g_screen_clock_a_picture_that_stood_goes_on_evenly() {
    for (hz, seconds) in [20.0, 50.0]
        .into_iter()
        .flat_map(|hz| [0.4, 1.0, 5.0].map(|s| (hz, s)))
    {
        let run = |stands_s: f64, cut_s: f64| {
            let tape = Tape {
                stands_s,
                cut_s,
                ..Tape::even(hz)
            };
            play(&tape)
        };
        let (stood, cut) = (run(seconds, 0.0), run(0.0, seconds));
        for drawn in [&stood, &cut] {
            assert_eq!(
                (drawn.back, drawn.past),
                (0, 0),
                "{hz}, {seconds} s: {drawn:?}"
            );
        }
        // The frames in which the picture stood: the time itself, less the buffer that was left, and one buffer more.
        let frames = (seconds * 60.0) as u32;
        assert!(stood.jumps.is_empty(), "{hz}, {seconds} s: {stood:?}");
        assert!(
            (frames - 1..=frames + 5).contains(&stood.uneven),
            "{hz}, {seconds} s: {stood:?}"
        );
        assert_eq!(cut.jumps.len(), 1, "{hz}, {seconds} s: {cut:?}");
    }
}

/// ★ G-SCREEN-CLOCK, TWO FEEDS (F8-16b, rule 4's second half; written before its run). The player's own figure comes on one
/// feed and the picture round it on the other.
/// - Where one feed comes a tick later than the other at twenty ticks a second, or two ticks later at fifty: one even
///   motion, with no delay for the player. (A word waits for the client's next read, which comes in 50 ms.)
/// - Where one feed is silent for 0.4, one and five seconds behind the tenth one: the moment stands at the last tick of which
///   both came. Then it is where the world is, in one jump. It never goes back.
#[test]
fn g_screen_clock_the_later_of_two_feeds_leads_and_costs_nothing() {
    for (hz, other_ticks) in [(20.0, 1.0), (50.0, 2.0)] {
        let tape = Tape {
            other_ticks,
            ..Tape::even(hz)
        };
        assert_eq!(
            play(&tape),
            Drawn::default(),
            "{hz}: a feed that comes later"
        );
        for silent_s in [0.4, 1.0, 5.0] {
            let drawn = play(&Tape {
                silent_s,
                ..Tape::even(hz)
            });
            let frames = (silent_s * 60.0) as u32;
            assert_eq!(
                (drawn.back, drawn.past),
                (0, 0),
                "{hz}, {silent_s} s: {drawn:?}"
            );
            assert_eq!(drawn.jumps.len(), 1, "{hz}, {silent_s} s: {drawn:?}");
            assert!(
                (frames - 9..=frames).contains(&drawn.uneven),
                "{hz}, {silent_s} s: {drawn:?}"
            );
        }
    }
}
