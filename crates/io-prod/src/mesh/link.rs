//! THE TWO RULES OF A LINK (F8-15a, ruling PH83; the step 1 plan's §3.118 item 3 (c)): when a program dials a peer
//! again, and when its game hears that the peer cannot be reached. Both read one series of steps. They are pure: they
//! know no socket and no task, and the caller tells them the time.
//!
//! **Example.** The computer of the planet loses its power. The orchestrator sends its clock at each tick, so it owes
//! the planet something from the first moment. Nobody answers its dials, so each one lasts for the longest step, and
//! they start after 0, 5 and 10 s. The notices do not wait for them: its game hears after 0.35 s, 0.75 s and 1.55 s
//! that the planet cannot be reached. A computer that answers and refuses, because it runs another world, is dialed
//! again after 0.05 s, 0.1 s, 0.2 s and so on, up to once in 5 s.

use std::time::Duration;

use tokio::time::Instant;

/// The series of the steps: `min`, twice that, four times that and so on, and never more than `max`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Series {
    pub(super) min: Duration,
    pub(super) max: Duration,
}

impl Series {
    /// The `n`-th step. There is no step before the first one.
    fn step(self, n: u32) -> Duration {
        let Some(doublings) = n.checked_sub(1) else {
            return Duration::ZERO;
        };
        let step = self.min.saturating_mul(2u32.saturating_pow(doublings));
        step.min(self.max)
    }

    /// The first `n` steps together.
    fn sum(self, n: u32) -> Duration {
        (1..=n).map(|k| self.step(k)).sum()
    }
}

/// WHEN THE NEXT DIAL MAY START. Each dial without a progress makes the next one wait longer, so a dead address costs
/// at most one dial in each `max`, and a refused client comes back ever less often.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Pace {
    series: Series,
    /// The dials since the last progress.
    dials: u32,
    /// When the last dial started.
    last: Option<Instant>,
}

impl Pace {
    pub(super) fn new(series: Series) -> Pace {
        Pace {
            series,
            dials: 0,
            last: None,
        }
    }

    /// The earliest start of the next dial.
    pub(super) fn next(&self, now: Instant) -> Instant {
        let step = self.series.step(self.dials);
        self.last.map_or(now, |last| (last + step).max(now))
    }

    /// A dial started.
    pub(super) fn dialed(&mut self, at: Instant) {
        self.dials = self.dials.saturating_add(1);
        self.last = Some(at);
    }

    /// The peer took something, or a link to it lived for longer than the longest step.
    pub(super) fn progressed(&mut self) {
        self.dials = 0;
    }
}

/// THE EVIDENCE THAT A PEER IS GONE: since when this program owes the peer something and has no link to it, and when
/// the game hears of it next. A link takes the evidence back.
#[derive(Clone, Copy, Debug)]
pub(super) struct Evidence {
    series: Series,
    /// The steps before the first notice.
    confirm: u32,
    /// The time of the next notice, and the step that comes after it.
    standing: Option<(Instant, u32)>,
}

impl Evidence {
    pub(super) fn new(series: Series, confirm: u32) -> Evidence {
        Evidence {
            series,
            confirm,
            standing: None,
        }
    }

    /// The peer is owed something and there is no link to it. The first such moment counts.
    pub(super) fn stand(&mut self, now: Instant) {
        let first = now + self.series.sum(self.confirm);
        let _ = self.standing.get_or_insert((first, self.confirm + 1));
    }

    /// When the game is told next.
    pub(super) fn due(&self) -> Option<Instant> {
        self.standing.map(|(due, _)| due)
    }

    /// The game was told. The next step counts from now, so a program that got no processor for a while says one notice
    /// and not a burst.
    pub(super) fn said(&mut self, now: Instant) {
        self.standing = self
            .standing
            .map(|(_, next)| (now + self.series.step(next), next.saturating_add(1)));
    }

    /// There is a link.
    pub(super) fn clear(&mut self) {
        self.standing = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_sim::saga::LivenessTuning;

    /// The steps that the mesh dials with.
    const SERIES: Series = Series {
        min: Duration::from_millis(50),
        max: Duration::from_secs(5),
    };

    fn ms(from: Instant, at: Instant) -> u128 {
        (at - from).as_millis()
    }

    /// The first `count` notices after the moment at which the evidence stands, in milliseconds.
    fn notices(confirm: u32, count: usize) -> Vec<u128> {
        let start = Instant::now();
        let mut evidence = Evidence::new(SERIES, confirm);
        evidence.stand(start);
        (0..count)
            .map(|_| {
                let due = evidence.due().expect("the evidence stands");
                evidence.said(due);
                ms(start, due)
            })
            .collect()
    }

    #[test]
    fn the_steps_double_up_to_the_longest_one() {
        let steps: Vec<u128> = (0..10).map(|n| SERIES.step(n).as_millis()).collect();
        assert_eq!(
            steps,
            [0, 50, 100, 200, 400, 800, 1_600, 3_200, 5_000, 5_000]
        );
        assert_eq!(SERIES.step(u32::MAX), SERIES.max);
        assert_eq!(SERIES.sum(4).as_millis(), 750);
    }

    #[test]
    fn a_peer_that_does_not_answer_is_dialed_ever_less_often() {
        let start = Instant::now();
        let mut pace = Pace::new(SERIES);
        let mut now = start;
        let mut dials = Vec::new();
        for _ in 0..11 {
            now = pace.next(now);
            pace.dialed(now);
            dials.push(ms(start, now));
        }
        assert_eq!(
            dials,
            [
                0, 50, 150, 350, 750, 1_550, 3_150, 6_350, 11_350, 16_350, 21_350
            ]
        );
    }

    #[test]
    fn a_dial_that_took_long_is_followed_at_once_and_a_progress_starts_the_steps_again() {
        let start = Instant::now();
        let mut pace = Pace::new(SERIES);
        (0..20).for_each(|_| pace.dialed(start));
        let after = |s: u64| start + Duration::from_secs(s);
        assert_eq!(pace.next(after(2)), after(5), "one dial in five seconds");
        assert_eq!(pace.next(after(9)), after(9), "the last dial took nine");
        pace.progressed();
        assert_eq!(pace.next(after(9)), after(9));
        pace.dialed(after(9));
        assert_eq!(ms(after(9), pace.next(after(9))), 50);
    }

    #[test]
    fn the_notices_come_at_the_times_of_a_refused_dial() {
        assert_eq!(notices(1, 4), [50, 150, 350, 750]);
        assert_eq!(
            notices(3, 7),
            [350, 750, 1_550, 3_150, 6_350, 11_350, 16_350]
        );
        assert_eq!(notices(5, 3), [1_550, 3_150, 6_350]);
    }

    #[test]
    fn the_first_moment_counts_and_a_link_takes_the_evidence_back() {
        let start = Instant::now();
        let mut evidence = Evidence::new(SERIES, 3);
        assert_eq!(evidence.due(), None);
        evidence.said(start);
        assert_eq!(evidence.due(), None, "nothing stands, so nothing was said");
        evidence.stand(start);
        evidence.stand(start + Duration::from_millis(300));
        assert_eq!(evidence.due().map(|due| ms(start, due)), Some(350));
        evidence.said(start + Duration::from_secs(9));
        assert_eq!(evidence.due().map(|due| ms(start, due)), Some(9_400));
        evidence.clear();
        assert_eq!(evidence.due(), None);
        evidence.stand(start);
        assert_eq!(evidence.due().map(|due| ms(start, due)), Some(350));
    }

    /// The orchestrator counts the notices inside a window of ticks, and it checks at its boot that the window is as
    /// long as the notices need. That check knows the series as numbers of its own: it must say yes for exactly the
    /// time that the notices really take, and no for one tick less.
    #[test]
    fn the_orchestrators_window_fits_the_notices_and_not_one_tick_less() {
        const HZ: u32 = 20;
        for (confirm, count) in [(1, 2), (3, 3), (3, 5), (5, 3)] {
            let said = notices(confirm, count as usize);
            let spread = said[count as usize - 1] - said[0];
            let ticks = (spread * u128::from(HZ)).div_ceil(1_000) as u64;
            let fits = |window_ticks: u64| {
                let tuning = LivenessTuning {
                    n_consecutive_unreachable: count,
                    unreachable_window_ticks: window_ticks,
                    ..LivenessTuning::default()
                };
                tuning.validate_against(confirm, SERIES.min, SERIES.max, HZ)
            };
            assert!(fits(ticks).is_ok(), "{confirm} {count}: {ticks} ticks");
            assert!(fits(ticks - 1).is_err(), "{confirm} {count}: {ticks} ticks");
        }
    }
}
