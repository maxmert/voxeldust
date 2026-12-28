//! ★ THE SCREEN'S CLOCK: which moment of the universe the client draws at each frame, so that words that come twenty or fifty
//! times a second are one even motion (rewritten by F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 4; the track's
//! decisions under PH30, NOT A RULING).
//!
//! THE RULE. The moment stands one buffer behind the tick that the server says now, as the LEAST LATE word of the last two
//! seconds tells it. A word that comes late says nothing about the server's time, so it moves nothing. The moment
//! - never goes back, and never past the newest tick of which everything came, the player's own figure and the picture round
//!   it ([`crate::pictures::Pictures::whole_tick`]): this client draws what it was told and nothing else;
//! - takes up a small difference by going at most a twentieth faster or slower ([`SLEW`]), which nobody sees;
//! - is one jump ahead where it is more than one buffer behind;
//! - where it reached that tick and stood, it goes on when one buffer of time is there again.
//!
//! ★ THE SERVER'S TIME IS READ OFF THE WORD THAT COMES FIRST, whichever feed brings it. So a feed that comes later than the
//! other one by less than a buffer costs the player nothing, and one that stands for a second holds the picture and not the
//! time: the picture goes on where the world is.
//!
//! Owns: the moment and its speed. Does NOT own: what the client holds of that moment ([`crate::pictures`]), or the time of
//! the computer that it runs on: the caller hands the seconds in.
//!
//! **Example.** A player flies past a moon, and the line brings each third word 40 ms late. The moon goes by evenly. Before,
//! the clock started anew at each word, so a late one took the moon 40 ms of its way back.
//!
//! THE NUMBERS. A change of speed is seen from about 5 % on: Nakayama 1985 (Vision Research 25(5), p. 640, on McKee 1981 and
//! others: a Weber fraction of 5 %). Players of films do this with their buffer (Kalman, Steinbach and Girod 2004, IEEE Trans.
//! Circuits Syst. Video Technol. 14(6), p. 841): up to 25 % is often not noticed, and European television shows cinema films
//! 4.2 % too fast.

use vd_core::UniverseTick;

use crate::tick_to_f64;
use crate::tuning::ClientInterpTuning;

/// The largest part of its speed by which the moment goes faster or slower to take a difference up (see the module's head).
const SLEW: f64 = 0.05;

/// For how long a word says how little time the line takes, in slices of [`SLICE_S`] seconds.
const SLICES: usize = 8;
const SLICE_S: f64 = 0.25;

/// A tick that came, and the client's own second in which it came.
type Came = (UniverseTick, f64);

/// How far the server was ahead of the client's own clock when a word came, in ticks. The least late word has the largest.
fn lead(came: Came, hz: f64) -> f64 {
    tick_to_f64(came.0) - came.1 * hz
}

/// The moment that is drawn: it stands at `at` until the second `from_s`, and goes on from there by `rate` ticks a second.
#[derive(Clone, Copy, Debug)]
struct Moment {
    at: f64,
    from_s: f64,
    rate: f64,
    /// Whether it reached the last tick that is whole and stands until one buffer is there again.
    waits: bool,
}

impl Moment {
    fn at_s(&self, now_s: f64) -> f64 {
        self.at + (now_s - self.from_s).max(0.0) * self.rate
    }
}

/// Which moment is drawn (see the module's head).
#[derive(Clone, Copy, Debug)]
pub struct RenderClock {
    tuning: ClientInterpTuning,
    /// The newest tick that came, and the newest one of which everything came.
    newest: Option<Came>,
    whole: Option<UniverseTick>,
    /// The least late word of each slice of the last two seconds, and the number of the newest slice.
    line: [Option<Came>; SLICES],
    slice: u64,
    moment: Option<Moment>,
}

impl RenderClock {
    #[must_use]
    pub fn new(tuning: ClientInterpTuning) -> RenderClock {
        RenderClock {
            tuning,
            newest: None,
            whole: None,
            line: [None; SLICES],
            slice: 0,
            moment: None,
        }
    }

    /// The universe's rate, learned from the wire (`UniverseRate`): the moment that is drawn stays, and goes on by it.
    pub fn set_tick_hz(&mut self, hz: f64) {
        self.tuning.tick_hz = hz;
        if let Some(moment) = &mut self.moment {
            moment.rate = hz;
        }
    }

    /// Something came at the client's own second `now_s`: `tick` is the newest tick that came, and `whole` the newest one of
    /// which everything came. A tick that is no newer than the newest says nothing about the server's time.
    pub fn observe(&mut self, tick: UniverseTick, whole: UniverseTick, now_s: f64) {
        let was_whole = self.whole;
        self.whole = was_whole.max(Some(whole));
        let last = self.newest;
        let is_newer = last.is_none_or(|(newest, _)| tick > newest);
        if is_newer {
            self.forgets_the_line_behind_a_silence(now_s);
            self.hears((tick, now_s));
        }
        if is_newer | (self.whole > was_whole) {
            self.settles(was_whole, now_s);
        }
    }

    /// Nothing came for longer than one buffer: the line was cut, or the server's own clock stood. What the words before say
    /// of the server's time is over.
    fn forgets_the_line_behind_a_silence(&mut self, now_s: f64) {
        let buffer_s = self.tuning.interp_buffer_ms / 1000.0;
        if self
            .newest
            .is_some_and(|(_, came_s)| now_s - came_s > buffer_s)
        {
            self.line = [None; SLICES];
        }
    }

    /// The word is one of the line's last two seconds.
    fn hears(&mut self, came: Came) {
        let slice = (came.1.max(0.0) / SLICE_S) as u64;
        let over = slice.saturating_sub(self.slice).min(SLICES as u64);
        let place = |slice: u64| (slice % SLICES as u64) as usize;
        (1..=over).for_each(|n| self.line[place(self.slice + n)] = None);
        self.slice = self.slice.max(slice);
        let hz = self.tuning.tick_hz;
        let held = &mut self.line[place(self.slice)];
        let least_late = held.filter(|held| lead(*held, hz) >= lead(came, hz));
        *held = Some(least_late.unwrap_or(came));
        self.newest = Some(came);
    }

    /// The moment goes on from where it is, toward the one that stands one buffer behind the server's time. Up to the second
    /// `now_s` it could go to the tick `whole` at most.
    fn settles(&mut self, whole: Option<UniverseTick>, now_s: f64) {
        let (hz, buffer) = (self.tuning.tick_hz, self.tuning.buffer_ticks());
        let leads = self.line.iter().flatten().map(|came| lead(*came, hz));
        let server = leads.fold(f64::NEG_INFINITY, f64::max) + now_s * hz;
        let wanted = server - buffer;
        let was = self.moment.zip(whole).map(|(moment, whole)| {
            let (at, whole) = (moment.at_s(now_s), tick_to_f64(whole));
            (at.min(whole), moment.waits | (at >= whole))
        });
        let (at, stood) = was.unwrap_or((wanted, false));
        let behind = wanted - at;
        let jumps = behind > buffer;
        let waits = stood & (behind < 0.0);
        let slew = (behind / hz).clamp(-SLEW, SLEW) * f64::from(u8::from(!waits));
        self.moment = Some(Moment {
            at: if jumps { wanted } else { at },
            from_s: now_s + if waits { -behind / hz } else { 0.0 },
            rate: hz * (1.0 + if jumps { 0.0 } else { slew }),
            waits,
        });
    }

    /// The tuning this clock runs with.
    #[must_use]
    pub fn tuning(&self) -> ClientInterpTuning {
        self.tuning
    }

    /// The newest universe tick that came (`None` until the first one). The run-stable alignment quantity that a capture
    /// records in its manifest: it is sampled from the SAME snapshot that the pixels came from, so it names the captured world
    /// (a poll after the capture is some frames later).
    #[must_use]
    pub fn freshest_tick(&self) -> Option<u64> {
        self.newest.map(|(tick, _)| tick.0)
    }

    /// ★ THE MOMENT THAT IS DRAWN at the client's own second `now_s`, in ticks of the universe. `None` before the first word.
    /// [`crate::interp::EntityTrack::sample`] holds it into each track's own window, so what is not there yet stands still.
    #[must_use]
    pub fn cursor(&self, now_s: f64) -> Option<f64> {
        let (moment, whole) = self.moment.zip(self.whole)?;
        Some(moment.at_s(now_s).min(tick_to_f64(whole)))
    }
}

#[cfg(test)]
mod tests;
