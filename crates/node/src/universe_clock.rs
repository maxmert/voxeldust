//! The DurableUniverseClock (`docs/design/identity_persistence.md` §7.2): universe
//! time NEVER rewinds — the structural fix for the old system's epoch reset that
//! desynced every orbital clock on orchestrator restart.
//!
//! Two roles, two types:
//! - [`CeilingClock`] (orchestrator): hands out ticks up to a durably
//!   write-ahead-reserved ceiling and never past it. A crash resumes AT the persisted ceiling — a
//!   FORWARD jump of one window at most, never a rewind. Reservations are emitted as actions the wrapper MUST persist
//!   before the clock crosses the previous ceiling — pure logic, no I/O here.
//! - [`FollowerClock`] (every other computer): goes on by the time that passed, and the orchestrator's words correct it. A
//!   newer word takes it ahead at once; it never goes back.
//!
//! ★ ONE TIME (the physics track's F8-16b, ruling PH83; the step 1 plan's §3.124 part A2). One picture is made of the words
//! of several computers, and each word speaks of one tick of the universe. Before, a computer's tick was the newest word of
//! the orchestrator: one late word, and the computer stood for a tick and then jumped by two; a cut, and it stood for all of
//! it. **Example.** A player floats beside a planet that flies at 30 km/s, and the planet's computer hears the orchestrator
//! 50 ms late. The planet stood for that tick and the player flew on: 1 500 m.

use serde::{Deserialize, Serialize};
use vd_core::{EpochId, UniverseTick};
use vd_sim::rlm::ClockBounds;

/// For how many beats a clock has to lead each word before it stands for one tick ([`FollowerClock::goes_on`]). So it corrects
/// one tick in five seconds, which is a thousand times what the clock of a computer runs wrong.
const LEADS_BEATS: u64 = 10;

/// Action the persistence wrapper must complete (fsync) before further `advance`
/// calls can cross the previous ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ClockAction {
    /// Durably record `ceiling` as the new write-ahead reservation.
    ReserveCeiling(UniverseTick),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum ClockError {
    #[error("ceiling exhausted: reservation not yet confirmed durable")]
    CeilingExhausted,
    #[error("ceiling confirmation must be monotonic: confirmed {confirmed}, held {held}")]
    NonMonotonicCeiling {
        confirmed: UniverseTick,
        held: UniverseTick,
    },
    #[error("a reserve of {window} ticks, renewed each {beat}, holds no time")]
    NoReserve { window: u64, beat: u64 },
}

/// Orchestrator-side: the single writer of universe time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct CeilingClock {
    epoch: EpochId,
    current: UniverseTick,
    /// Ticks up to this one are handed out, and none past it; durably persisted ahead of use.
    confirmed_ceiling: UniverseTick,
    /// A reservation the wrapper has been asked to persist but has not confirmed.
    pending_ceiling: Option<UniverseTick>,
    /// How far ahead each reservation reaches, and when it is renewed.
    bounds: ClockBounds,
    /// How many ticks passed that the reserve did not hold: the universe stood for them.
    lost: u64,
}

impl CeilingClock {
    /// Genesis: universe time starts at zero with an initial reservation the wrapper
    /// must persist before the first `advance`.
    pub fn genesis(
        epoch: EpochId,
        bounds: ClockBounds,
    ) -> Result<(CeilingClock, ClockAction), ClockError> {
        CeilingClock::recover(epoch, UniverseTick(0), bounds)
    }

    /// Crash recovery: resume AT the persisted ceiling — a forward jump of one window at most
    /// past real progress, NEVER behind it. Immediately reserves the next window.
    pub fn recover(
        epoch: EpochId,
        persisted_ceiling: UniverseTick,
        bounds: ClockBounds,
    ) -> Result<(CeilingClock, ClockAction), ClockError> {
        if (bounds.beat_ticks == 0) | (bounds.reach_ticks() == 0) {
            return Err(ClockError::NoReserve {
                window: bounds.window_ticks,
                beat: bounds.beat_ticks,
            });
        }
        let next_ceiling = UniverseTick(persisted_ceiling.0.saturating_add(bounds.window_ticks));
        Ok((
            CeilingClock {
                epoch,
                current: persisted_ceiling,
                confirmed_ceiling: persisted_ceiling,
                pending_ceiling: Some(next_ceiling),
                bounds,
                lost: 0,
            },
            ClockAction::ReserveCeiling(next_ceiling),
        ))
    }

    /// The wrapper confirms a reservation became durable. A confirmation AT OR ABOVE
    /// the pending request satisfies it (persisting extra headroom is legal); a
    /// partial confirmation below the request keeps the request outstanding so the
    /// wrapper retries — the pending slot can never wedge reservation emission.
    pub fn confirm_ceiling(&mut self, confirmed: UniverseTick) -> Result<(), ClockError> {
        if confirmed <= self.confirmed_ceiling {
            return Err(ClockError::NonMonotonicCeiling {
                confirmed,
                held: self.confirmed_ceiling,
            });
        }
        self.confirmed_ceiling = confirmed;
        if self
            .pending_ceiling
            .is_some_and(|pending| confirmed >= pending)
        {
            self.pending_ceiling = None;
        }
        Ok(())
    }

    /// ★ THE UNIVERSE GOES ON BY `passed` TICKS, the periods that passed since the last call (F8-16b, rule 1): one on
    /// schedule, and more where this computer hung. It never goes past its reserve; what is left over is lost, and counted.
    /// AT an unconfirmed ceiling the clock refuses (the wrapper persists, confirms, retries) — time never outruns durability.
    ///
    /// Where less than [`ClockBounds::reach_ticks`] of the reserve is left behind the new tick, a reservation one window ahead
    /// of it is emitted, once while it is pending. So whoever hears the tick knows that the disk holds that much.
    ///
    /// **Example.** The orchestrator's computer hangs for a second. Each other computer went on meanwhile, and the universe
    /// goes on by twenty ticks in one. Before, that second was lost: the clock of the universe ran slower than each computer.
    pub fn advance_by(
        &mut self,
        passed: u64,
    ) -> Result<(UniverseTick, Option<ClockAction>), ClockError> {
        let wanted = UniverseTick(self.current.0.saturating_add(passed));
        let next = wanted.min(self.confirmed_ceiling);
        if next == self.current {
            return Err(ClockError::CeilingExhausted);
        }
        self.lost += wanted.0 - next.0;
        self.current = next;
        let left = self.confirmed_ceiling.0 - next.0;
        let is_due = (left < self.bounds.reach_ticks()) & self.pending_ceiling.is_none();
        let ahead = UniverseTick(next.0.saturating_add(self.bounds.window_ticks));
        let reserved = is_due.then_some(ahead);
        self.pending_ceiling = self.pending_ceiling.or(reserved);
        Ok((next, reserved.map(ClockAction::ReserveCeiling)))
    }

    /// How many ticks passed that the reserve did not hold.
    #[must_use]
    pub fn lost(&self) -> u64 {
        self.lost
    }

    #[must_use]
    pub fn now(&self) -> UniverseTick {
        self.current
    }

    #[must_use]
    pub fn epoch(&self) -> EpochId {
        self.epoch
    }

    /// The durably-confirmed write-ahead ceiling (D-6): persisted each tick so an orchestrator restart
    /// can [`CeilingClock::recover`] AT it — a forward jump past real progress, never behind it (time
    /// never rewinds). `current <= confirmed_ceiling` always holds, so recovering to the ceiling is safe.
    #[must_use]
    pub fn confirmed_ceiling(&self) -> UniverseTick {
        self.confirmed_ceiling
    }
}

/// What a follower did with a word of the orchestrator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SyncOutcome {
    /// The word was ahead of the clock, and took it there.
    Advanced {
        from: UniverseTick,
        to: UniverseTick,
    },
    /// The newest word so far, and the clock is there already or `leads` it by some ticks: it goes its own way.
    Led { leads: u64 },
    /// An older word than one before it: the line brought the two in another order. It says nothing.
    RejectedBackward {
        held: UniverseTick,
        observed: UniverseTick,
    },
}

/// ★ THE CLOCK OF A COMPUTER THAT FOLLOWS THE ORCHESTRATOR (F8-16b, rule 2): it goes on by the time that passed
/// ([`FollowerClock::goes_on`]), and each word of the orchestrator corrects it ([`FollowerClock::observe`]). It never goes
/// back.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FollowerClock {
    epoch: EpochId,
    current: UniverseTick,
    bounds: ClockBounds,
    /// The newest word of the orchestrator.
    word: UniverseTick,
    /// By how many ticks the clock led each word of the last ticks at least, and for how many ticks that is counted. None
    /// before the first word of them.
    leads: Option<u64>,
    counted: u64,
}

impl FollowerClock {
    #[must_use]
    pub fn new(epoch: EpochId, initial: UniverseTick, bounds: ClockBounds) -> FollowerClock {
        FollowerClock {
            epoch,
            current: initial,
            bounds,
            word: initial,
            leads: Some(0),
            counted: 0,
        }
    }

    /// ★ `passed` periods of this computer passed, one on schedule: the clock goes on by them, and at most
    /// [`ClockBounds::reach_ticks`] past the newest word. Behind that the orchestrator is gone, or it lost that time.
    ///
    /// ★ Where the clock led each word of the last [`LEADS_BEATS`] beats by a tick or more, it stands for ONE tick: this
    /// computer's own rate is a little fast, or the line got slower for good. (Not for the whole lead: a line that gets
    /// slower says nothing about the time. Nobody sees one tick in five seconds.)
    pub fn goes_on(&mut self, passed: u64) {
        self.counted += passed;
        let is_counted = self.counted >= LEADS_BEATS * self.bounds.beat_ticks;
        let stands = is_counted & self.leads.is_some_and(|leads| leads > 0);
        if is_counted {
            (self.leads, self.counted) = (None, 0);
        }
        let most = self.word.0.saturating_add(self.bounds.reach_ticks());
        let next = self.current.0.saturating_add(passed) - u64::from(stands);
        self.current = self.current.max(UniverseTick(next.min(most)));
    }

    /// Hear a word of the orchestrator. A newer one than the clock takes it ahead at once. Backward slew is structurally
    /// impossible: the outcome is data that the wrapper counts on a metric.
    pub fn observe(&mut self, observed: UniverseTick) -> SyncOutcome {
        if observed < self.word {
            return SyncOutcome::RejectedBackward {
                held: self.word,
                observed,
            };
        }
        self.word = observed;
        let from = self.current;
        let leads = from.0.saturating_sub(observed.0);
        self.leads = Some(self.leads.map_or(leads, |least| least.min(leads)));
        self.current = from.max(observed);
        if observed > from {
            SyncOutcome::Advanced { from, to: observed }
        } else {
            SyncOutcome::Led { leads }
        }
    }

    #[must_use]
    pub fn now(&self) -> UniverseTick {
        self.current
    }

    #[must_use]
    pub fn epoch(&self) -> EpochId {
        self.epoch
    }
}

/// The bounds of the game at 20 ticks a second, for the rigs of this crate.
#[cfg(test)]
pub(crate) const GAME: ClockBounds = ClockBounds {
    window_ticks: 57,
    beat_ticks: 10,
};

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    const E: EpochId = EpochId(1);
    /// Ten ticks of reserve, renewed where less than seven are left.
    const TEN: ClockBounds = ClockBounds {
        window_ticks: 10,
        beat_ticks: 3,
    };

    /// A clock of the orchestrator whose first reserve is on the disk.
    fn reserved(at: u64) -> CeilingClock {
        let (mut clock, _) = CeilingClock::recover(E, UniverseTick(at), TEN).expect("a reserve");
        let ceiling = UniverseTick(at + 10);
        clock.confirm_ceiling(ceiling).expect("the first reserve");
        clock
    }

    #[test]
    fn genesis_reserves_before_first_tick() {
        let (mut clock, action) = CeilingClock::genesis(E, TEN).expect("genesis");
        assert_eq!(action, ClockAction::ReserveCeiling(UniverseTick(10)));
        assert_eq!((clock.now(), clock.epoch()), (UniverseTick(0), E));
        // Until the wrapper confirms the reservation durable, time cannot start.
        assert_eq!(clock.advance_by(1), Err(ClockError::CeilingExhausted));
        clock.confirm_ceiling(UniverseTick(10)).expect("confirm");
        assert_eq!(clock.advance_by(1), Ok((UniverseTick(1), None)));
    }

    /// The reserve is renewed one window ahead of the tick that leaves less than the reach, and asked for once.
    #[test]
    fn the_reserve_is_renewed_where_less_than_the_reach_is_left() {
        let mut clock = reserved(0);
        let steps: Vec<_> = (0..5).map(|_| clock.advance_by(1).expect("time")).collect();
        let renewed = Some(ClockAction::ReserveCeiling(UniverseTick(14)));
        let asked = steps.iter().map(|(_, action)| *action);
        assert_eq!(asked.collect::<Vec<_>>(), [None, None, None, renewed, None]);
        assert_eq!(clock.now(), UniverseTick(5));
    }

    #[test]
    fn unconfirmed_ceiling_stalls_time_then_confirmation_resumes_it() {
        let mut clock = reserved(0);
        assert_eq!(clock.advance_by(10).expect("time").0, UniverseTick(10));
        assert_eq!(clock.advance_by(1), Err(ClockError::CeilingExhausted));
        clock.confirm_ceiling(UniverseTick(20)).expect("confirm");
        assert_eq!(clock.advance_by(1).expect("time").0, UniverseTick(11));
    }

    /// ★ An orchestrator that hung goes on by the time that passed, and never past its reserve: what the reserve does not
    /// hold is lost, and counted. (Before, each hang was lost.)
    #[test]
    fn the_time_that_passed_counts_up_to_the_reserve() {
        let mut clock = reserved(0);
        let renewed = |at| Some(ClockAction::ReserveCeiling(UniverseTick(at)));
        assert_eq!(clock.advance_by(4), Ok((UniverseTick(4), renewed(14))));
        clock.confirm_ceiling(UniverseTick(14)).expect("confirm");
        assert_eq!(clock.advance_by(100), Ok((UniverseTick(14), renewed(24))));
        assert_eq!(clock.lost(), 90);
    }

    #[test]
    fn recovery_resumes_at_the_ceiling_never_behind() {
        // Crash with ceiling persisted at 100 while real progress was anywhere <= 100:
        // recovery jumps FORWARD to 100, one window at most. Nothing rewinds.
        let (clock, action) = CeilingClock::recover(E, UniverseTick(100), TEN).expect("recover");
        assert_eq!(clock.now(), UniverseTick(100));
        assert_eq!(action, ClockAction::ReserveCeiling(UniverseTick(110)));
    }

    #[test]
    fn ceiling_confirmations_are_monotonic() {
        let mut clock = reserved(0);
        let refused = |confirmed| {
            Err(ClockError::NonMonotonicCeiling {
                confirmed: UniverseTick(confirmed),
                held: UniverseTick(10),
            })
        };
        assert_eq!(clock.confirm_ceiling(UniverseTick(10)), refused(10));
        assert_eq!(clock.confirm_ceiling(UniverseTick(5)), refused(5));
    }

    /// Persisting more headroom than was asked for satisfies the request; less than that keeps it outstanding, and it is not
    /// asked for a second time.
    #[test]
    fn a_confirmation_of_another_height_never_wedges_the_reserve() {
        let (mut clock, _) = CeilingClock::genesis(E, TEN).expect("genesis");
        clock.confirm_ceiling(UniverseTick(15)).expect("more");
        let asked = (0..15).filter_map(|_| clock.advance_by(1).ok()?.1);
        assert_eq!(
            asked.collect::<Vec<_>>(),
            [ClockAction::ReserveCeiling(UniverseTick(19))]
        );
        clock.confirm_ceiling(UniverseTick(17)).expect("less");
        assert_eq!(clock.advance_by(1), Ok((UniverseTick(16), None)));
        clock.confirm_ceiling(UniverseTick(19)).expect("all of it");
        let again = Some(ClockAction::ReserveCeiling(UniverseTick(27)));
        assert_eq!(clock.advance_by(1), Ok((UniverseTick(17), again)));
    }

    #[test]
    fn a_reserve_that_holds_no_time_is_refused() {
        for (window, beat) in [(0, 0), (10, 0), (3, 3)] {
            let bounds = ClockBounds {
                window_ticks: window,
                beat_ticks: beat,
            };
            let refused = CeilingClock::genesis(E, bounds).map(|_| ());
            assert_eq!(refused, Err(ClockError::NoReserve { window, beat }));
        }
    }

    /// The words of a follower: a newer one takes it ahead, one that it leads says by how much, and an older one than one
    /// before it says nothing.
    #[test]
    fn a_word_takes_a_follower_ahead_and_never_back() {
        let mut follower = FollowerClock::new(E, UniverseTick(50), TEN);
        let ahead = SyncOutcome::Advanced {
            from: UniverseTick(50),
            to: UniverseTick(60),
        };
        assert_eq!(follower.observe(UniverseTick(60)), ahead);
        assert_eq!(
            follower.observe(UniverseTick(60)),
            SyncOutcome::Led { leads: 0 }
        );
        let old = SyncOutcome::RejectedBackward {
            held: UniverseTick(60),
            observed: UniverseTick(55),
        };
        assert_eq!(follower.observe(UniverseTick(55)), old);
        follower.goes_on(3);
        assert_eq!(
            follower.observe(UniverseTick(61)),
            SyncOutcome::Led { leads: 2 }
        );
        assert_eq!((follower.now(), follower.epoch()), (UniverseTick(63), E));
    }

    #[test]
    fn clock_errors_display() {
        let errors = [
            ClockError::CeilingExhausted,
            ClockError::NoReserve { window: 3, beat: 3 },
            ClockError::NonMonotonicCeiling {
                confirmed: UniverseTick(1),
                held: UniverseTick(2),
            },
        ];
        assert_eq!(
            errors.map(|error| error.to_string()),
            [
                "ceiling exhausted: reservation not yet confirmed durable",
                "a reserve of 3 ticks, renewed each 3, holds no time",
                "ceiling confirmation must be monotonic: confirmed ut-1, held ut-2",
            ]
        );
    }

    proptest! {
        /// THE invariant: under ANY interleaving of advances and confirmations, time
        /// never exceeds the durably confirmed ceiling and never moves backward.
        #[test]
        fn time_never_outruns_durability(
            window in 2u64..32,
            ops in proptest::collection::vec(0u64..6, 0..128),
        ) {
            let bounds = ClockBounds { window_ticks: window, beat_ticks: 1 };
            let (mut clock, ClockAction::ReserveCeiling(first)) =
                CeilingClock::genesis(E, bounds).expect("genesis");
            let mut pending: Vec<UniverseTick> = vec![first];
            let mut last = clock.now();
            for passed in ops {
                if passed == 0 {
                    if let Some(c) = pending.pop() {
                        let _ = clock.confirm_ceiling(c);
                    }
                } else if let Ok((now, action)) = clock.advance_by(passed) {
                    prop_assert!(now > last, "time moved backward");
                    last = now;
                    if let Some(ClockAction::ReserveCeiling(c)) = action {
                        pending.push(c);
                    }
                }
                prop_assert!(clock.now() <= clock.confirmed_ceiling,
                    "time outran the durable ceiling");
            }
        }

        /// A follower never goes back, and never farther past the newest word than its reach.
        #[test]
        fn a_follower_never_goes_back_nor_past_its_reach(
            words in proptest::collection::vec((0u64..1000, 0u64..5), 0..64),
        ) {
            let mut follower = FollowerClock::new(E, UniverseTick(0), TEN);
            let (mut last, mut word) = (follower.now(), 0);
            for (said, passed) in words {
                follower.goes_on(passed);
                prop_assert!(follower.now().0 <= word + TEN.reach_ticks());
                let _ = follower.observe(UniverseTick(said));
                word = word.max(said);
                prop_assert!(follower.now() >= last);
                prop_assert!(follower.now().0 >= word);
                last = follower.now();
            }
        }
    }
}
