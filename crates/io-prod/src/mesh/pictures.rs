//! WHICH TICKS' PICTURES GO OVER A LINK (F8-17c, ruling PH86; the step 1 plan's §3.129; G-LINE 10 and 11).
//!
//! A picture is what a realm or a gateway says anew at each tick: where everybody is ([`MsgClass::is_a_picture`]). A tick's
//! pictures go together or not at all. So where a line cannot carry all of them, what comes is whole and young. The words and
//! the ground share the line with them, and neither one stops for the other.
//!
//! The task of the link asks about the line, once for each tick, and never the game. QUIC's own task holds the lock of the
//! connection while it sends a burst, and a game's thread that asked waited for it: 40 to 80 ms at one tick in a hundred (RUN).
//!
//! **Example.** A player with a line of 10 Mbit a second stands in a crowd of a thousand ships. The line needs 80 ms for one
//! picture, and the gateway makes one each 50 ms. Each second one goes, whole. Before, the line was given each one, and after
//! some seconds the player saw the crowd as it was three seconds ago.
//!
//! [`MsgClass::is_a_picture`]: vd_sim::io::MsgClass::is_a_picture

use std::time::Duration;

use tokio::time::Instant;

/// ★ HOW LONG A TICK'S PICTURES MAY WAIT BEHIND THOSE OF THE TICKS BEFORE: one tick of the game's fastest pace. Where they would
/// wait longer the line carries less than a tick says. They are left out, because the next tick says newer ones, and
/// meanwhile the words have the line. A line that is busy for a moment loses nothing.
const A_PICTURE_WAITS: Duration = Duration::from_millis(20);

/// ★ HOW LONG THE WAY OF A WORD OR A TILE TAKES AT MOST, over a line that carries all that it is given: so many round trips of the
/// line, and this time. One round trip brings the frame there and its acknowledgement back. Two more are for a packet that
/// was lost on the way. The time is for the two programs: two ticks of the game's slowest pace.
const A_WAYS_ROUND_TRIPS: u32 = 3;
const A_WAYS_TICKS: Duration = Duration::from_millis(100);

/// What the task of a link knows of its line before the pictures of a tick.
#[derive(Clone, Copy)]
pub(super) struct Line {
    pub(super) now: Instant,
    /// The datagrams that wait in QUIC's own queue, in bytes.
    pub(super) queued: usize,
    /// Since when the oldest word or tile waits that the peer did not take yet.
    pub(super) since: Option<Instant>,
    /// QUIC's congestion window in bytes, and the round trip. The line carries one window in each round trip.
    pub(super) window: u64,
    pub(super) round_trip: Duration,
}

impl Line {
    /// Whether what waits of the pictures before needs too long to go.
    fn is_late(&self) -> bool {
        let round_trips = self.queued as f64 / self.window as f64;
        round_trips * self.round_trip.as_secs_f64() > A_PICTURE_WAITS.as_secs_f64()
    }

    /// Whether a word or a tile waits for longer than its way takes.
    fn holds_something_up(&self) -> bool {
        let waits = self.since.map(|since| self.now.duration_since(since));
        waits.unwrap_or_default() > A_WAYS_TICKS + A_WAYS_ROUND_TRIPS * self.round_trip
    }
}

/// ★ WHILE A WORD OR A TILE WAITS FOR TOO LONG, HALF OF THE LINE IS THE PICTURES'. QUIC writes the datagrams before the data of
/// any stream. So a crowd's pictures could fill the line alone, and the words and the ground would get what is left. If the
/// pictures stopped for them, a player who comes into a port would see everything stand. With the half neither one stops for
/// the other: a fair queue gives two flows the same shares.
///
/// The count begins with the wait, and the first picture goes. What the pictures do not use of their half is kept for one
/// round trip only, so a quiet minute gives them no credit.
///
/// **Example.** The line carries 62 kB in a tick, and the list of a port comes, 1 MiB. The picture of a crowd has 100 kB: one
/// goes in about three ticks, and the list has the other half of the line. A player alone has a picture of 5 kB: it goes in
/// each tick.
#[derive(Clone, Copy)]
struct Half {
    /// How many bytes the pictures took beyond their half.
    owes: f64,
    /// Up to when the line's half was counted.
    at: Instant,
}

impl Half {
    fn begins(at: Instant) -> Half {
        Half { owes: 0.0, at }
    }

    /// The half as the line stands now.
    fn as_of(self, line: &Line) -> Half {
        let passed = line.now.duration_since(self.at).as_secs_f64();
        let round_trips = passed / line.round_trip.as_secs_f64();
        let half = line.window as f64 / 2.0; // of one round trip
        Half {
            owes: (self.owes - round_trips * half).max(-half),
            at: line.now,
        }
    }
}

/// Which ticks' pictures go over one link.
#[derive(Default)]
pub(super) struct Pictures {
    /// The tick that the line was asked about last, and whether its pictures go.
    asked: Option<(u64, bool)>,
    /// While a word or a tile waits for too long.
    half: Option<Half>,
}

impl Pictures {
    /// Whether this part of a picture, `bytes` long, goes. The line is asked at the first part of a tick, and the answer holds for
    /// the whole tick.
    pub(super) fn go(&mut self, tick: u64, bytes: usize, line: impl FnOnce() -> Line) -> bool {
        let told = self.asked.filter(|(of, _)| *of == tick);
        let goes = told.map_or_else(|| self.asks(&line()), |(_, goes)| goes);
        self.asked = Some((tick, goes));
        if let Some(half) = self.half.as_mut().filter(|_| goes) {
            half.owes += bytes as f64;
        }
        goes
    }

    fn asks(&mut self, line: &Line) -> bool {
        let half = self.half.take().unwrap_or_else(|| Half::begins(line.now));
        self.half = line.holds_something_up().then(|| half.as_of(line));
        let had_their_half = self.half.is_some_and(|half| half.owes > 0.0);
        !(line.is_late() | had_their_half)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TICK: Duration = Duration::from_millis(50);

    /// The slowest line, tick after tick: it carries 60 kB in a tick, and a tick is one round trip of it.
    struct Slowest {
        start: Instant,
        pictures: Pictures,
    }

    impl Slowest {
        fn new() -> Slowest {
            Slowest {
                start: Instant::now(),
                pictures: Pictures::default(),
            }
        }

        /// Whether the picture of this tick goes, in two parts of the same size, and how often the line was asked. So many bytes
        /// wait in QUIC's queue, and a word waits since this tick.
        fn goes(
            &mut self,
            tick: u32,
            bytes: usize,
            queued: usize,
            since: Option<u32>,
        ) -> [bool; 2] {
            let line = Line {
                now: self.start + tick * TICK,
                queued,
                since: since.map(|since| self.start + since * TICK),
                window: 60_000,
                round_trip: TICK,
            };
            let mut asked = 0;
            let parts = [(); 2].map(|()| {
                self.pictures.go(u64::from(tick), bytes / 2, || {
                    asked += 1;
                    line
                })
            });
            assert_eq!(asked, 1, "the line is asked once for each tick");
            parts
        }
    }

    /// ★ G-LINE 10 (F8-17c; written before its run): A TICK'S PICTURES GO WHOLE, OR NOT AT ALL WHERE THE LINE NEEDS TOO LONG FOR THOSE
    /// BEFORE. The line carries 60 kB in a tick. A crowd's picture has 100 kB: at the next tick 40 kB of it wait still, for
    /// two thirds of a tick, so the next one stays. Each second one goes. The picture of a smaller crowd has 80 kB. What
    /// waits of the first one needs a third of a tick, so the second one goes too, and the third one stays. In each tick all
    /// parts of a picture go or none.
    #[test]
    fn g_line_10_a_ticks_pictures_go_whole_or_not_at_all() {
        let goes = |picture: usize| {
            let (mut line, mut queued) = (Slowest::new(), 0);
            let went = (0..12).filter(|tick| {
                let [first, second] = line.goes(*tick, picture, queued, None);
                assert_eq!(first, second, "tick {tick}");
                queued = (queued + usize::from(first) * picture).saturating_sub(60_000);
                first
            });
            went.collect::<Vec<u32>>()
        };
        assert_eq!(goes(100_000), [0, 2, 4, 6, 8, 10]);
        assert_eq!(goes(80_000), [0, 1, 3, 4, 6, 7, 9, 10]);
        assert_eq!(goes(60_000), (0..12).collect::<Vec<u32>>());
    }

    /// ★ HALF OF THE LINE IS THE PICTURES' WHILE SOMETHING ELSE WAITS FOR TOO LONG. A word waits since long ago, and nothing waits in
    /// QUIC's queue. Three players look: one in a crowd whose picture has 100 kB, one in a smaller crowd, a little over the
    /// half, and one alone. In twenty-one ticks seven pictures of the crowd go, nearly each one of the smaller crowd, and each
    /// one of the player alone. And a quiet minute before gives no credit: seven of the crowd go then too.
    #[test]
    fn half_of_the_line_is_the_pictures_while_something_else_waits_for_too_long() {
        let goes = |picture: usize, quiet: u32| {
            let mut line = Slowest::new();
            if quiet > 0 {
                let _ = line.goes(6, 0, 0, Some(0)); // the word waits for too long already
            }
            let from = 6 + quiet;
            let went = (from..from + 21).filter(|tick| line.goes(*tick, picture, 0, Some(0))[0]);
            went.map(|tick| tick - from).collect::<Vec<u32>>()
        };
        assert_eq!(goes(100_000, 0), [0, 4, 7, 10, 14, 17, 20]);
        let nearly = [0].into_iter().chain(2..17).chain(18..21);
        assert_eq!(goes(32_000, 0), nearly.collect::<Vec<u32>>());
        assert_eq!(goes(5_000, 0), (0..21).collect::<Vec<u32>>());
        assert_eq!(goes(100_000, 1_200), [0, 3, 6, 9, 13, 16, 19]);
    }

    /// ★ HOW LONG A WORD MAY BE ON ITS WAY before the pictures share the line with it. Over this line, with a round trip of
    /// 50 ms, it is 250 ms: at 5 ticks a word is on its way still, and at 6 ticks it waits for too long. The first picture
    /// goes. The second one is over the half. When the peer has the word, the line is the pictures' again.
    #[test]
    fn a_word_may_wait_for_three_round_trips_and_two_ticks() {
        let mut line = Slowest::new();
        let mut goes = |tick, since| line.goes(tick, 100_000, 0, since)[0];
        let read = [
            goes(5, Some(0)),
            goes(6, Some(0)),
            goes(7, Some(0)),
            goes(8, Some(3)),
            goes(9, None),
        ];
        assert_eq!(read, [true, true, false, true, true]);
    }

    /// ★ A LINE THAT IS BUSY FOR A MOMENT LOSES NOTHING. System 7 says 504 kB of its pilots in each tick to a gateway in the same
    /// hall. The line carries 50 MB in a second, and at one tick a whole level of the tick before waits still. It goes in
    /// 10 ms, so the next one goes too. (Whatever waited made the next level stay in the first form of this rule: 33 of 200
    /// at 50 ticks a second.)
    #[test]
    fn a_line_that_is_busy_for_a_moment_loses_nothing() {
        let line = |queued| Line {
            now: Instant::now(),
            queued,
            since: None,
            window: 500_000,
            round_trip: Duration::from_millis(10),
        };
        let mut pictures = Pictures::default();
        let read = [504_000, 1_000_000, 1_000_001, 0].map(|queued| {
            let tick = queued as u64;
            pictures.go(tick, 1_000, || line(queued))
        });
        assert_eq!(read, [true, true, false, true]);
    }
}
