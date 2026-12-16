//! ★ THE ONE CHECK OF A COAST ACROSS EVERY CROSSING (ruling PH44; the step 1 plan's §3.54).
//!
//! A thing that coasts (no push, no pull, no turn of its frame) moves on a straight line. The record's grid moves each
//! statement of it off that line by at most half a grid unit a write on each axis (ruling PH40). This module carries
//! the true line through each hop by a TRUTH BOOK (a placement book built from the rig's own numbers), counts the
//! writes, and reads each statement, the seam's own step and each carrier's row against that line.
//!
//! The check names no kind of thing and no kind of realm (HR4, PH1): a loose thing, a player and a hull are read by the
//! same code, in a star system's, a planet's, a galaxy's and a ship's realm. Each place is read as the separation of
//! two lattice places, never as metres from a realm's centre, so the check reads the same at any distance from that
//! centre.
//!
//! ★ ADDED after the third run (the step 1 plan's §3.55): T6 reads the holders themselves at each tick
//! ([`Trace::note_holders`], [`Trace::row_authors`]). A second holder that steps the thing on the same line passes
//! every clause of the coast.
//!
//! **Example.** A crate of ore coasts out of a hull's cargo bay into its star system and on into the galaxy. The check
//! starts the crate's true line at its seed, carries the line into the star system through the hull's true row, and on
//! into the galaxy through the star system's true row. Each statement of the three shards stands within half a
//! micrometre a write of that line, and at each hop the receiver's first statement stands within one write and the
//! gap's steps of the source's last one.

use std::collections::{BTreeMap, BTreeSet};

use vd_core::frame::{FramePlacement, transfer_motion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{NodeId, TickId, UniverseTick};
use vd_core::law::{record_drift_bound_m, record_velocity_bound_mps};
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, LatticePos, StampedPose};
use vd_harness::oracle::{verify_authority_unique, verify_transient_conservation_tick};
use vd_harness::topology::InspectReport;

/// The double's own rounding on a place (a hop's rotation, a row's travel held as one double): 1 nm (§3.54).
pub const ROUNDING_M: f64 = 1.0e-9;
/// The double's own rounding on a velocity: 1 pm/s (§3.54).
pub const ROUNDING_MPS: f64 = 1.0e-12;

/// ONE TRUE LINE of a coasting thing in one frame, with the count of writes that its statements carry.
#[derive(Clone, Copy, Debug)]
pub struct CoastLine {
    /// The truth at the line's start: the place (a lattice place, on no grid), the velocity, the frame and the tick.
    pub start: StampedPose,
    /// The seconds of one tick.
    pub tick_s: f64,
    /// The place's writes that a statement at the start carries.
    pub writes_at_start: u64,
    /// The velocity's writes so far: the seed's, and two at each hop.
    pub velocity_writes: u64,
    /// The tick of the first line's start: the velocity's error grows from it.
    pub since: UniverseTick,
    /// Whether a hop turned the axes: the check then reads the offset's length against √3 times the bound.
    pub turned: bool,
}

/// One statement read against its line.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    /// The statement's stamp.
    pub tick: u64,
    /// The statement less the line, on each axis, m.
    pub off_m: DVec3,
    /// The bound at that stamp (on each axis; the length's bound is √3 times it after a turned hop), m.
    pub bound_m: f64,
    /// The share of the bound the place uses (above 1 is a failure).
    pub share: f64,
    /// The statement's velocity less the line's, m/s.
    pub vel_off_mps: DVec3,
    /// The share of the velocity's bound it uses (above 1 is a failure).
    pub vel_share: f64,
}

/// The readings of one leg: its count of statements, the worst of each, and each statement past the bound.
#[derive(Clone, Debug)]
pub struct LegReading {
    /// The leg's name, for the cell's print.
    pub label: String,
    /// How many statements the leg read.
    pub samples: u64,
    /// The first and the last stamp read.
    pub stamps: Option<(u64, u64)>,
    /// The worst share of the place's bound, and its reading.
    pub worst: Option<Reading>,
    /// The worst share of the velocity's bound.
    pub worst_vel_share: f64,
    /// Whether each velocity equals the line's, bit for bit.
    pub velocity_exact: bool,
    /// Each statement past a bound (the place's or the velocity's).
    pub over: Vec<Reading>,
}

impl LegReading {
    /// One line for the cell's print.
    #[must_use]
    pub fn line(&self) -> String {
        let (share, off_um) = self.worst.map_or((0.0, 0.0), |w| {
            (w.share, w.off_m.abs().max_element() * 1.0e6)
        });
        format!(
            "{}: {} statements (stamps {:?}), the place at most {off_um:.4} µm off the line, {share:.3} of the bound; \
             the velocity {}; {} over",
            self.label,
            self.samples,
            self.stamps,
            if self.velocity_exact {
                "the line's, bit for bit".to_owned()
            } else {
                format!("at most {:.3} of its bound", self.worst_vel_share)
            },
            self.over.len(),
        )
    }

    /// Panics where a statement stands past a bound, or where the leg read no statement.
    pub fn assert_within(&self) {
        assert!(
            self.samples > 0,
            "{}: the leg read no statement",
            self.label
        );
        assert!(
            self.over.is_empty(),
            "{}: {} statements past the bound, the first {:?}",
            self.label,
            self.over.len(),
            self.over.first(),
        );
    }
}

impl CoastLine {
    /// A line that starts at a seeded place that no write made yet: the seed's write counts one, and so does the
    /// velocity's.
    #[must_use]
    pub fn seeded(seed: StampedPose, tick_s: f64) -> CoastLine {
        CoastLine {
            start: seed,
            tick_s,
            writes_at_start: 1,
            velocity_writes: 1,
            since: seed.universe_tick,
            turned: false,
        }
    }

    /// A line that starts at a statement that the law wrote: no write counts yet.
    #[must_use]
    pub fn from_statement(statement: StampedPose, tick_s: f64) -> CoastLine {
        CoastLine {
            start: statement,
            tick_s,
            writes_at_start: 0,
            velocity_writes: 0,
            since: statement.universe_tick,
            turned: false,
        }
    }

    /// The frame the line speaks in.
    #[must_use]
    pub fn frame(&self) -> FrameRef {
        self.start.frame
    }

    /// The ticks from the line's start to `tick` (nought before the start).
    #[must_use]
    pub fn steps(&self, tick: UniverseTick) -> u64 {
        tick.0.saturating_sub(self.start.universe_tick.0)
    }

    /// The place's writes that a statement at `tick` carries: one a step, none a step at nought speed (the step and
    /// the write leave the place as it is).
    #[must_use]
    pub fn writes(&self, tick: UniverseTick) -> u64 {
        let moves = u64::from(self.start.vel != DVec3::ZERO);
        self.writes_at_start + moves * self.steps(tick)
    }

    /// The true pose at `tick`: the start plus the velocity times the time.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn truth_at(&self, tick: UniverseTick) -> StampedPose {
        let t = self.steps(tick) as f64 * self.tick_s;
        StampedPose {
            pos: self
                .start
                .pos
                .translated(self.start.vel * t, self.start.frame.tier()),
            universe_tick: tick,
            ..self.start
        }
    }

    /// The bound on each axis of a statement at `tick` (§3.54): the place's writes, the velocity's writes over the
    /// time since the first start, and the double's own rounding.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn bound_m(&self, tick: UniverseTick) -> f64 {
        let since_s = tick.0.saturating_sub(self.since.0) as f64 * self.tick_s;
        record_drift_bound_m(self.writes(tick))
            + record_velocity_bound_mps(self.velocity_writes) * since_s
            + ROUNDING_M
    }

    /// The bound on each axis of a statement's velocity.
    #[must_use]
    pub fn velocity_bound_mps(&self) -> f64 {
        record_velocity_bound_mps(self.velocity_writes) + ROUNDING_MPS
    }

    /// ★ ONE STATEMENT AGAINST THE LINE (T1, T2). The statement must speak in the line's frame.
    ///
    /// # Panics
    /// Where the statement speaks in another frame: a leg's statements and its line share one frame.
    #[must_use]
    pub fn read(&self, statement: &StampedPose) -> Reading {
        assert_eq!(
            statement.frame,
            self.frame(),
            "a statement and its line speak in one frame",
        );
        let tick = statement.universe_tick;
        let tier = self.frame().tier();
        let off_m = statement
            .pos
            .separation(self.truth_at(tick).pos, tier)
            .metres();
        let vel_off_mps = statement.vel - self.start.vel;
        let bound_m = self.bound_m(tick);
        let vel_bound = self.velocity_bound_mps();
        let (share, vel_share) = if self.turned {
            let root3 = 3.0_f64.sqrt();
            (
                off_m.length() / (root3 * bound_m),
                vel_off_mps.length() / (root3 * vel_bound),
            )
        } else {
            (
                off_m.abs().max_element() / bound_m,
                vel_off_mps.abs().max_element() / vel_bound,
            )
        };
        Reading {
            tick: tick.0,
            off_m,
            bound_m,
            share,
            vel_off_mps,
            vel_share,
        }
    }

    /// Reads each statement of one leg (T1, T2) and keeps the worst and each one past a bound.
    #[must_use]
    pub fn check_all<'a>(
        &self,
        label: impl Into<String>,
        statements: impl IntoIterator<Item = &'a StampedPose>,
    ) -> LegReading {
        let mut leg = LegReading {
            label: label.into(),
            samples: 0,
            stamps: None,
            worst: None,
            worst_vel_share: 0.0,
            velocity_exact: true,
            over: Vec::new(),
        };
        for statement in statements {
            let reading = self.read(statement);
            leg.samples += 1;
            let tick = reading.tick;
            leg.stamps = Some(leg.stamps.map_or((tick, tick), |(a, _)| (a, tick)));
            if leg.worst.is_none_or(|w| reading.share > w.share) {
                leg.worst = Some(reading);
            }
            leg.worst_vel_share = leg.worst_vel_share.max(reading.vel_share);
            leg.velocity_exact &= statement.vel == self.start.vel;
            if (reading.share > 1.0) | (reading.vel_share > 1.0) {
                leg.over.push(reading);
            }
        }
        leg
    }

    /// ★ THE LINE CARRIED OVER ONE HOP at `at` into `to`, through a TRUTH BOOK (the parent's rows by the rig's own
    /// numbers, at `at`). The count gains the hop's write and the carrier's own writes (`carrier_writes`: 0 for a
    /// static row); the velocity's count gains two. A row that is not the parent's own axes turns the line.
    ///
    /// # Panics
    /// Where the truth book cannot carry the line (another instant, a frame it does not hold), or where one of the two
    /// rows turns (a turning frame is not a coast: §3.54 registers it NOT RUN).
    #[must_use]
    pub fn carried(
        &self,
        at: UniverseTick,
        to: FrameRef,
        truth_book: &PlacementBook,
        carrier_writes: u64,
    ) -> CoastLine {
        let from_row = truth_book
            .of(self.frame())
            .expect("the truth book holds the line's frame");
        let to_row = truth_book
            .of(to)
            .expect("the truth book holds the next frame");
        assert_eq!(
            (from_row.angular_velocity, to_row.angular_velocity),
            (DVec3::ZERO, DVec3::ZERO),
            "a coast's hop has no turning row",
        );
        let (pose, _) = transfer_motion(&self.truth_at(at), DVec3::ZERO, to, truth_book)
            .expect("the truth book carries the line");
        CoastLine {
            start: pose,
            tick_s: self.tick_s,
            writes_at_start: self.writes(at) + 1 + carrier_writes,
            velocity_writes: self.velocity_writes + 2,
            since: self.since,
            turned: self.turned
                | (from_row.orientation != DQuat::IDENTITY)
                | (to_row.orientation != DQuat::IDENTITY),
        }
    }
}

/// THE SEAM'S OWN STEP (T3) at one hop.
#[derive(Clone, Copy, Debug)]
pub struct SeamReading {
    /// The hop's instant `T` and the receiver's first stamp `t1`.
    pub at: u64,
    pub first: u64,
    /// The receiver's first statement less the source's statement at `T`, mapped and carried on, on each axis, m.
    pub off_m: DVec3,
    /// The bound on each axis, m.
    pub bound_m: f64,
    /// The share of the place's bound, and of the velocity's.
    pub share: f64,
    pub vel_share: f64,
}

impl SeamReading {
    /// One line for the cell's print.
    #[must_use]
    pub fn line(&self, label: &str) -> String {
        format!(
            "{label}: the seam's own step {:.4} µm at T = {} (the receiver's first stamp {}), {:.3} of the bound \
             {:.4} µm; the velocity {:.3} of its bound",
            self.off_m.abs().max_element() * 1.0e6,
            self.at,
            self.first,
            self.share,
            self.bound_m * 1.0e6,
            self.vel_share,
        )
    }

    /// Panics where the seam's step passes its bound.
    pub fn assert_within(&self, label: &str) {
        assert!(
            (self.share <= 1.0) & (self.vel_share <= 1.0),
            "{label}: the seam's own step passes its bound: {self:?}",
        );
    }
}

/// ★ THE SEAM'S OWN STEP (T3; §3.54): the source's statement at the hop's instant `T`, mapped through the PRODUCT'S
/// book at `T` into the receiver's frame and carried on by its velocity to the receiver's first stamp `t1`, against
/// the receiver's first statement. The bound: one write for the hop and one a step of the gap, the velocity's one
/// write over the gap, and the double's own rounding.
///
/// # Panics
/// Where the product's book cannot map the source's statement (another instant, a frame it does not hold), or where
/// the receiver's first statement is older than `T`.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn seam(
    source: &StampedPose,
    product_book: &PlacementBook,
    receiver: &StampedPose,
    tick_s: f64,
) -> SeamReading {
    let (mapped, _) = transfer_motion(source, DVec3::ZERO, receiver.frame, product_book)
        .expect("the product's book maps the source's statement");
    let at = mapped.universe_tick.0;
    let first = receiver.universe_tick.0;
    let gap = first
        .checked_sub(at)
        .expect("the receiver's first statement is not older than the hop");
    let tier = receiver.frame.tier();
    let gap_s = gap as f64 * tick_s;
    let expected = mapped.pos.translated(mapped.vel * gap_s, tier);
    let off_m = receiver.pos.separation(expected, tier).metres();
    let bound_m = record_drift_bound_m(1 + gap) + record_velocity_bound_mps(1) * gap_s + ROUNDING_M;
    let vel_bound = record_velocity_bound_mps(1) + ROUNDING_MPS;
    SeamReading {
        at,
        first,
        off_m,
        bound_m,
        share: off_m.abs().max_element() / bound_m,
        vel_share: (receiver.vel - mapped.vel).abs().max_element() / vel_bound,
    }
}

/// A row of a book read back as a stamped pose in the book's own frame, at the book's own instant: a carrier's
/// statement (the parent writes it; the carrier never states its own place, SL1).
#[must_use]
pub fn row_pose(book: &PlacementBook, frame: FrameRef) -> Option<StampedPose> {
    book.rows()
        .find(|(row_frame, _)| *row_frame == frame)
        .map(|(_, row)| StampedPose {
            frame: book.anchor(),
            pos: row.anchor(),
            vel: row.velocity,
            orient: row.orientation,
            universe_tick: book.at(),
        })
}

/// A truth row: a place by the rig's own numbers (a lattice place in the parent's tier), its velocity and its facing,
/// with no turn.
#[must_use]
pub fn truth_row(place: LatticePos, velocity: DVec3, orientation: DQuat) -> FramePlacement {
    FramePlacement {
        origin_cell: place.cell(),
        origin: place.offset(),
        velocity,
        orientation,
        angular_velocity: DVec3::ZERO,
    }
}

/// WHAT EACH HOLDER STATED, by the statement's stamp (the first statement at a stamp is kept), EACH AUTHOR'S HEAD
/// BOOK at each of its instants, and T6's reading of the holders at each tick. A cell notes them after each tick and
/// reads them after its run.
#[derive(Debug, Default)]
pub struct Trace {
    statements: BTreeMap<&'static str, BTreeMap<u64, StampedPose>>,
    books: BTreeMap<&'static str, BTreeMap<u64, PlacementBook>>,
    /// ★ T6 (ADDED after the run; the step 1 plan's §3.55): each clock tick at which the holders were read.
    holder_reads: BTreeSet<u64>,
    /// ★ T6: each read tick at which a thing had two holders, with the law's own words.
    doubled: BTreeMap<u64, String>,
}

impl Trace {
    /// Notes a holder's statement, if it holds one.
    pub fn note(&mut self, holder: &'static str, statement: Option<StampedPose>) {
        if let Some(pose) = statement {
            self.statements
                .entry(holder)
                .or_default()
                .entry(pose.universe_tick.0)
                .or_insert(pose);
        }
    }

    /// Notes an author's head book, if it holds one.
    pub fn note_book(&mut self, author: &'static str, book: Option<PlacementBook>) {
        if let Some(book) = book {
            self.books
                .entry(author)
                .or_default()
                .entry(book.at().0)
                .or_insert(book);
        }
    }

    /// A holder's statements with a stamp in `stamps`.
    pub fn statements(
        &self,
        holder: &'static str,
        stamps: impl std::ops::RangeBounds<u64>,
    ) -> impl Iterator<Item = &StampedPose> {
        self.statements
            .get(holder)
            .into_iter()
            .flat_map(move |by_stamp| {
                by_stamp.range((stamps.start_bound().cloned(), stamps.end_bound().cloned()))
            })
            .map(|(_, pose)| pose)
    }

    /// A holder's first statement at a stamp of `from` or later.
    #[must_use]
    pub fn first_from(&self, holder: &'static str, from: u64) -> Option<StampedPose> {
        self.statements(holder, from..).next().copied()
    }

    /// A holder's statement at exactly `stamp`.
    #[must_use]
    pub fn at(&self, holder: &'static str, stamp: u64) -> Option<StampedPose> {
        self.statements
            .get(holder)
            .and_then(|by_stamp| by_stamp.get(&stamp))
            .copied()
    }

    /// An author's head book at exactly `instant`.
    #[must_use]
    pub fn book(&self, author: &'static str, instant: u64) -> Option<&PlacementBook> {
        self.books
            .get(author)
            .and_then(|by_instant| by_instant.get(&instant))
    }

    /// An author's rows for `frame` at each of its instants, read back as poses ([`row_pose`]): a carrier's
    /// statements, in order.
    #[must_use]
    pub fn rows(&self, author: &'static str, frame: FrameRef) -> Vec<StampedPose> {
        self.books
            .get(author)
            .into_iter()
            .flat_map(|by_instant| by_instant.values())
            .filter_map(|book| row_pose(book, frame))
            .collect()
    }

    /// ★ T6 ONE HOLDER AT EACH TICK (ADDED after the run; the step 1 plan's §3.55). Reads HR2's two per-tick laws over
    /// every node's report at the clock's tick `at`:
    /// - no loose thing is counted-held by two shards (D-7b, [`verify_transient_conservation_tick`]);
    /// - each durable thing has exactly one holder, the transfer's own window excused (P1,
    ///   [`verify_authority_unique`]).
    ///
    /// Neither law names a kind of thing or of realm, and neither has a tolerance. A coast check reads each holder's
    /// statements; a second holder that steps the thing on the same line passes T1–T5, so T6 reads the holders
    /// themselves.
    ///
    /// **Example.** A crate of ore leaves System 7 for the galaxy. The galaxy holds the crate as an arrival only, and
    /// System 7 lets the crate go before the galaxy takes it up. A tick at which both shards hold the crate shows a
    /// second crate.
    pub fn note_holders(&mut self, at: UniverseTick, reports: &[(NodeId, InspectReport)]) {
        self.holder_reads.insert(at.0);
        let law = verify_transient_conservation_tick(reports, TickId(at.0))
            .map_err(|e| e.to_string())
            .and_then(|()| verify_authority_unique(reports).map_err(|e| e.to_string()));
        if let Err(words) = law {
            self.doubled.entry(at.0).or_insert(words);
        }
    }

    /// ★ T6 FOR A CARRIER (ADDED after the run; the step 1 plan's §3.55): at each instant, at most one of `authors`
    /// states a row for `frame` (SL1: the parent is the only writer of a child's placement). The reading counts each
    /// instant at which one of the authors' noted books holds that row; an instant with two such books is a second
    /// writer. The rule names no kind of thing or of realm.
    ///
    /// **Example.** A hull coasts out of System 7 into the galaxy. System 7's book states the hull's row until the
    /// hand-over, and the galaxy's book states it after. An instant at which both books state the row shows two
    /// parents of one hull.
    #[must_use]
    pub fn row_authors(&self, authors: &[&'static str], frame: FrameRef) -> HolderReading {
        let mut stating: BTreeMap<u64, Vec<&'static str>> = BTreeMap::new();
        for &author in authors {
            let books = self
                .books
                .get(author)
                .into_iter()
                .flat_map(BTreeMap::values);
            for book in books.filter(|book| row_pose(book, frame).is_some()) {
                stating.entry(book.at().0).or_default().push(author);
            }
        }
        HolderReading {
            reads: stating.len(),
            doubled: stating
                .into_iter()
                .filter(|(_, by)| by.len() > 1)
                .map(|(at, by)| (at, format!("the row is stated by {by:?}")))
                .collect(),
        }
    }

    /// T6's reading over the run: the ticks read, and each tick with two holders.
    #[must_use]
    pub fn holders(&self) -> HolderReading {
        HolderReading {
            reads: self.holder_reads.len(),
            doubled: self
                .doubled
                .iter()
                .map(|(at, words)| (*at, words.clone()))
                .collect(),
        }
    }
}

/// T6's reading over a cell's run (★ ADDED after the run; the step 1 plan's §3.55).
#[derive(Clone, Debug)]
pub struct HolderReading {
    /// The count of clock ticks at which the holders were read.
    pub reads: usize,
    /// Each read tick at which a thing had two holders, with the law's own words.
    pub doubled: Vec<(u64, String)>,
}

impl HolderReading {
    /// The reading as one printed line.
    #[must_use]
    pub fn line(&self, label: &str) -> String {
        match (self.doubled.first(), self.doubled.last()) {
            (Some((first, words)), Some((last, _))) => format!(
                "{label}: {} of {} ticks read with two, the first at tick {first} ({words}), the last at tick \
                 {last}",
                self.doubled.len(),
                self.reads,
            ),
            _ => format!("{label}: one at each of {} ticks read", self.reads),
        }
    }

    /// Panics where a read tick had two holders, or where no tick was read.
    pub fn assert_one(&self, label: &str) {
        assert!(self.reads > 0, "{label}: no tick read");
        assert!(self.doubled.is_empty(), "{}", self.line(label));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::pose::Tier;

    const TICK_S: f64 = 0.05;

    fn system() -> FrameRef {
        FrameRef::SystemSpace { system_seed: 7 }
    }

    fn planet() -> FrameRef {
        FrameRef::PlanetCentered { planet_seed: 7 }
    }

    fn seed() -> StampedPose {
        StampedPose {
            vel: DVec3::new(0.012_345_678_9, -0.006_543_2, -3.000_001_7),
            ..StampedPose::at_rest(
                system(),
                DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37),
                UniverseTick(100),
            )
        }
    }

    /// The line at a later tick, moved on one axis by `off` metres: a statement for the controls.
    fn moved(line: &CoastLine, tick: u64, off: DVec3) -> StampedPose {
        let truth = line.truth_at(UniverseTick(tick));
        StampedPose {
            pos: truth.pos.translated(off, truth.frame.tier()),
            ..truth
        }
    }

    /// ★ THE NEGATIVE CONTROL (§3.54): a statement at the bound passes; one write and 1 nm past it fails; the count
    /// is the seed's write plus one a step.
    #[test]
    fn a_statement_past_the_writes_bound_fails_and_one_at_it_passes() {
        let line = CoastLine::seeded(seed(), TICK_S);
        assert_eq!(line.writes(UniverseTick(100)), 1);
        assert_eq!(line.writes(UniverseTick(257)), 158);
        let bound = line.bound_m(UniverseTick(257));
        // 158 writes (79 µm), the velocity's one write over 7.85 s (3.925 nm), and 1 nm.
        assert!((bound - (79.0e-6 + 0.5e-9 * 157.0 * TICK_S + 1.0e-9)).abs() < 1.0e-15);
        let within = line.read(&moved(&line, 257, DVec3::new(0.0, 0.0, 0.999 * bound)));
        assert!(within.share <= 1.0, "{within:?}");
        let past = 0.999 * bound + record_drift_bound_m(1) + ROUNDING_M;
        let over = line.read(&moved(&line, 257, DVec3::new(-past, 0.0, 0.0)));
        assert!(over.share > 1.0, "{over:?}");
        let leg = line.check_all(
            "control",
            [
                moved(&line, 200, DVec3::ZERO),
                moved(&line, 257, DVec3::new(-past, 0.0, 0.0)),
            ]
            .iter(),
        );
        assert_eq!(leg.samples, 2);
        assert_eq!(leg.over.len(), 1);
        assert_eq!(leg.stamps, Some((200, 257)));
        assert!(leg.velocity_exact);
        assert!(leg.line().contains("1 over"));
        let result = std::panic::catch_unwind(|| leg.assert_within());
        assert!(
            result.is_err(),
            "a leg with a statement past the bound fails"
        );
        let empty = line.check_all("empty", std::iter::empty());
        assert!(std::panic::catch_unwind(|| empty.assert_within()).is_err());
        // A velocity past its bound fails too.
        let fast = StampedPose {
            vel: seed().vel + DVec3::new(0.0, 2.0 * line.velocity_bound_mps(), 0.0),
            ..moved(&line, 200, DVec3::ZERO)
        };
        let leg = line.check_all("fast", [fast].iter());
        assert!(!leg.velocity_exact);
        assert_eq!(leg.over.len(), 1);
        assert!(leg.line().contains("of its bound"));
        // At nought speed a step adds no write.
        let still = CoastLine::seeded(
            StampedPose::at_rest(system(), DVec3::ZERO, UniverseTick(5)),
            TICK_S,
        );
        assert_eq!(still.writes(UniverseTick(5_000)), 1);
        // A statement in another frame is not a statement of this line.
        let elsewhere = StampedPose::at_rest(planet(), DVec3::ZERO, UniverseTick(100));
        assert!(std::panic::catch_unwind(|| line.read(&elsewhere)).is_err());
    }

    /// The line carried down into a child through a static row off the grid, and up again: the same line, the count one
    /// write a hop more, the velocity two writes a hop more, and no turn.
    #[test]
    fn a_line_carried_down_and_up_through_a_static_row_is_the_same_line() {
        let line = CoastLine::seeded(seed(), TICK_S);
        let centre = LatticePos::from_metres(
            DVec3::new(2_000.000_123_4, -0.000_045_6, 0.000_078_9),
            Tier::Fine,
        );
        let book = |at: u64| {
            PlacementBook::new(
                system(),
                UniverseTick(at),
                vec![(planet(), truth_row(centre, DVec3::ZERO, DQuat::IDENTITY))],
            )
        };
        let down = line.carried(UniverseTick(130), planet(), &book(130), 0);
        assert_eq!(down.frame(), planet());
        assert_eq!(down.writes(UniverseTick(130)), 1 + 30 + 1);
        assert_eq!(down.velocity_writes, 3);
        assert!(!down.turned);
        let up = down.carried(UniverseTick(170), system(), &book(170), 0);
        assert_eq!(up.writes(UniverseTick(170)), 1 + 70 + 2);
        let off = up
            .truth_at(UniverseTick(200))
            .pos
            .separation(line.truth_at(UniverseTick(200)).pos, Tier::Fine)
            .metres();
        assert!(off.abs().max_element() < 1.0e-12, "{off:?}");
        assert_eq!(up.truth_at(UniverseTick(200)).vel, seed().vel);
    }

    /// A moving, turned carrier: the line is turned, the carrier's writes join the count, and the velocity is the
    /// carrier's plus the turned one.
    #[test]
    fn a_line_carried_out_of_a_moving_turned_carrier_is_turned_and_counts_the_carriers_writes() {
        let hull = FrameRef::ShipLocal {
            ship: crate::hull_entity(),
        };
        let facing =
            DQuat::from_axis_angle(DVec3::new(0.3, 1.0, 0.2).normalize(), 30_f64.to_radians());
        let hull_vel = DVec3::new(1.0, 0.5, -0.7);
        let inside = CoastLine::seeded(
            StampedPose {
                frame: hull,
                ..seed()
            },
            TICK_S,
        );
        let berth = LatticePos::from_metres(DVec3::new(0.0, 0.0, -30.0), Tier::Fine);
        let book = PlacementBook::new(
            system(),
            UniverseTick(150),
            vec![(
                hull,
                truth_row(
                    berth.translated(hull_vel * (50.0 * TICK_S), Tier::Fine),
                    hull_vel,
                    facing,
                ),
            )],
        );
        let out = inside.carried(UniverseTick(150), system(), &book, 51);
        assert!(out.turned);
        assert_eq!(out.writes(UniverseTick(150)), 51 + 1 + 51);
        let expected_vel = hull_vel + facing * seed().vel;
        assert!((out.start.vel - expected_vel).abs().max_element() < 1.0e-15);
        // The turned check reads the length against √3 times the bound.
        let at = UniverseTick(160);
        let bound = out.bound_m(at);
        let truth = out.truth_at(at);
        let corner = StampedPose {
            pos: truth.pos.translated(DVec3::splat(0.99 * bound), Tier::Fine),
            ..truth
        };
        assert!(out.read(&corner).share <= 1.0);
        let past = StampedPose {
            pos: truth.pos.translated(DVec3::splat(1.01 * bound), Tier::Fine),
            ..truth
        };
        assert!(out.read(&past).share > 1.0);
    }

    /// A turning row is not a coast: the carry refuses it.
    #[test]
    fn a_turning_row_is_refused() {
        let line = CoastLine::seeded(seed(), TICK_S);
        let mut row = truth_row(LatticePos::ORIGIN, DVec3::ZERO, DQuat::IDENTITY);
        row.angular_velocity = DVec3::new(0.0, 0.0, 1.0e-3);
        let book = PlacementBook::new(system(), UniverseTick(120), vec![(planet(), row)]);
        let result =
            std::panic::catch_unwind(|| line.carried(UniverseTick(120), planet(), &book, 0));
        assert!(result.is_err());
    }

    /// ★ THE SEAM'S STEP: a receiver's first statement mapped from the source's at `T` reads nought at `T`, and within
    /// one write a step of the gap later; a jump of one step at the hop fails.
    #[test]
    fn the_seams_step_reads_the_receivers_first_statement_against_the_sources() {
        let centre = LatticePos::from_metres(DVec3::new(2_000.0, 0.0, 0.0), Tier::Fine);
        let book = PlacementBook::new(
            system(),
            UniverseTick(130),
            vec![(planet(), truth_row(centre, DVec3::ZERO, DQuat::IDENTITY))],
        );
        let source = CoastLine::seeded(seed(), TICK_S).truth_at(UniverseTick(130));
        let (arriving, _) = transfer_motion(&source, DVec3::ZERO, planet(), &book).expect("maps");
        let same = seam(&source, &book, &arriving, TICK_S);
        assert_eq!((same.at, same.first), (130, 130));
        assert!(same.share < 1.0e-6, "{same:?}");
        same.assert_within("same");
        assert!(same.line("same").contains("T = 130"));
        let later = StampedPose {
            pos: arriving
                .pos
                .translated(arriving.vel * (4.0 * TICK_S), Tier::Fine),
            universe_tick: UniverseTick(134),
            ..arriving
        };
        let gap = seam(&source, &book, &later, TICK_S);
        assert_eq!(gap.first, 134);
        assert!(gap.share < 1.0e-6, "{gap:?}");
        let jumped = StampedPose {
            pos: later.pos.translated(arriving.vel * TICK_S, Tier::Fine),
            ..later
        };
        let jump = seam(&source, &book, &jumped, TICK_S);
        assert!(jump.share > 1.0, "{jump:?}");
        assert!(std::panic::catch_unwind(|| jump.assert_within("jump")).is_err());
    }

    /// The trace keeps the first statement at each stamp, reads ranges, and keeps each book by its instant; a row reads
    /// back as a pose in the book's frame at its instant.
    #[test]
    fn the_trace_keeps_statements_and_books_by_their_stamps() {
        let mut trace = Trace::default();
        let first = seed();
        trace.note("S7", Some(first));
        trace.note(
            "S7",
            Some(StampedPose {
                vel: DVec3::ZERO,
                ..first
            }),
        );
        trace.note("S7", None);
        trace.note(
            "S7",
            Some(StampedPose {
                universe_tick: UniverseTick(101),
                ..first
            }),
        );
        assert_eq!(trace.at("S7", 100).map(|p| p.vel), Some(first.vel));
        assert_eq!(trace.statements("S7", ..).count(), 2);
        assert_eq!(trace.statements("S7", 101..).count(), 1);
        assert_eq!(
            trace.first_from("S7", 101).map(|p| p.universe_tick),
            Some(UniverseTick(101))
        );
        assert!(trace.first_from("galaxy", 0).is_none());
        let centre = LatticePos::from_metres(DVec3::new(2_000.0, 0.0, 0.0), Tier::Fine);
        let book = PlacementBook::new(
            system(),
            UniverseTick(100),
            vec![(planet(), truth_row(centre, DVec3::X, DQuat::IDENTITY))],
        );
        trace.note_book("S7 book", Some(book.clone()));
        trace.note_book("S7 book", None);
        assert_eq!(trace.book("S7 book", 100), Some(&book));
        assert!(trace.book("S7 book", 101).is_none());
        let row = row_pose(&book, planet()).expect("the book holds the planet's row");
        assert_eq!(trace.rows("S7 book", planet()), vec![row]);
        assert!(trace.rows("S7 book", system()).is_empty());
        assert_eq!(row.frame, system());
        assert_eq!(row.universe_tick, UniverseTick(100));
        assert_eq!(row.vel, DVec3::X);
        assert_eq!(row.pos.separation(centre, Tier::Fine).metres(), DVec3::ZERO);
        assert!(row_pose(&book, system()).is_none());
    }

    /// ★ T6's NEGATIVE CONTROL (ADDED after the run; §3.55): one holder at a tick passes; a loose thing counted-held by
    /// two shards at a tick fails at that tick; a second read at the same tick counts once.
    #[test]
    fn a_second_holder_at_a_tick_fails_one_holder_passes() {
        use vd_core::entity_kind::EntityKind;
        use vd_core::fence::Fence;
        use vd_core::ids::EntityId;

        let crate_of_ore = EntityId::pack(EntityKind::Debris, 1, 1, 0);
        let system_7 = InspectReport {
            owned_transients: vec![(crate_of_ore, Fence(1))],
            ..InspectReport::default()
        };
        let galaxy = system_7.clone();
        let mut trace = Trace::default();
        assert_eq!(trace.holders().reads, 0);
        trace.note_holders(UniverseTick(398), &[(NodeId(1), system_7.clone())]);
        let one = trace.holders();
        assert_eq!(one.reads, 1);
        assert!(one.doubled.is_empty());
        assert_eq!(one.line("control"), "control: one at each of 1 ticks read");
        one.assert_one("control");
        let both = [(NodeId(1), system_7), (NodeId(2), galaxy)];
        trace.note_holders(UniverseTick(399), &both);
        trace.note_holders(UniverseTick(399), &both);
        let two = trace.holders();
        assert_eq!(two.reads, 2);
        assert_eq!(two.doubled.len(), 1);
        assert_eq!(two.doubled[0].0, 399);
        assert!(
            two.line("control")
                .starts_with("control: 1 of 2 ticks read with two, the first at tick 399 (")
        );
        let failed = std::panic::catch_unwind(|| two.assert_one("control"));
        assert!(failed.is_err());
        let unread = std::panic::catch_unwind(|| Trace::default().holders().assert_one("control"));
        assert!(unread.is_err());
    }

    /// ★ T6 FOR A CARRIER's NEGATIVE CONTROL (ADDED after the run; §3.55): one parent's row at an instant passes; two
    /// parents' rows at one instant fail at that instant; an author with no row at an instant is not read.
    #[test]
    fn two_parents_stating_one_row_at_an_instant_fail_one_parent_passes() {
        let hull = FrameRef::ShipLocal {
            ship: vd_core::ids::EntityId::pack(vd_core::entity_kind::EntityKind::Ship, 9, 1, 0),
        };
        let galaxy = FrameRef::GalaxySpace { galaxy_seed: 1 };
        let row = truth_row(
            LatticePos::from_metres(DVec3::new(0.0, 0.0, -60.0), Tier::Fine),
            DVec3::Z,
            DQuat::IDENTITY,
        );
        let book = |anchor: FrameRef, at: u64, rows: Vec<(FrameRef, FramePlacement)>| {
            Some(PlacementBook::new(anchor, UniverseTick(at), rows))
        };
        let mut trace = Trace::default();
        trace.note_book("S7 book", book(system(), 176, vec![(hull, row)]));
        trace.note_book("galaxy book", book(galaxy, 176, Vec::new()));
        trace.note_book("galaxy book", book(galaxy, 177, vec![(hull, row)]));
        let one = trace.row_authors(&["S7 book", "galaxy book"], hull);
        assert_eq!(one.reads, 2);
        assert!(one.doubled.is_empty());
        trace.note_book("S7 book", book(system(), 177, vec![(hull, row)]));
        let two = trace.row_authors(&["S7 book", "galaxy book"], hull);
        assert_eq!(two.reads, 2);
        assert_eq!(two.doubled.len(), 1);
        assert_eq!(two.doubled[0].0, 177);
        assert_eq!(
            two.doubled[0].1,
            "the row is stated by [\"S7 book\", \"galaxy book\"]"
        );
    }
}
