//! ★ WHO ASKS THE DISK FOR THE GROUND (F8-17a, ruling PH83; the step 1 plan's §3.127, rule (b)).
//!
//! WHY. A row that the machine does not hold in its memory costs the disk: one look whether a record stands 0.2 ms at the
//! median and 2 ms at the worst, a whole tile 1.2 ms (RUN). A planet's tick made up to 1 216 looks and read up to 4 MiB of
//! tiles. So a player who came over ground that nobody visited lately held up everybody on that planet, for up to a fifth of
//! a second. Now the tick asks, a thread reads the disk, and a later tick has the answer, mostly the next one.
//!
//! - TWO QUESTIONS. A LOOK asks whether a record stands. A WARMING reads all of its rows and drops them: the store's
//!   engine keeps each page that any thread read, so the tick reads the record then from the memory, as it always did.
//!   So what goes out is what the store has at that moment, and no copy from before.
//! - ★ ONE QUESTION FOR THE TWO RECORDS OF A TILE (rule (u)). A tile of the 128 m level can stand whole, or as its far copies alone, and most of a planet stands so.
//!   A view must know both. So the thread looks for the far copies in the same go, where the tile does not stand whole. (They were two questions, one behind the
//!   other. With more than 65 536 looks in the queue the first answer was forgotten before the second one came, and that ground never came: RUN by an
//!   independent reader.)
//! - THREE TURNS ([`Turn`]), the first one first. Now and then a later one is taken first, so none of them waits for ever.
//! - EACH QUESTION HAS A TICKET. The provider alone writes the ground's records. So an answer is true until it writes that
//!   very record or takes it back, and then the shelf waits for that ticket no more ([`super::shelf`]).
//!
//! **Example.** A pilot comes over a valley of the home planet that nobody saw for a week. The tick asks for the tiles of
//! the valley and goes on. A walker at the spaceport notices nothing, and the pilot has the first tile a tick later.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crossbeam_channel::{Receiver, Select, Sender, TryRecvError, unbounded};
use vd_io_prod::store::{Rows, StoreError, StoreReader};
use vd_sim::stub::built_store::{
    FineAt, FineForm, FineRecord, decode_fine_part, fine_part_key, fine_tile_prefix,
};
use vd_terrain::fine::tile::owes_runon_fold;

/// How many threads read. A disk of today serves so many reads at one time as fast as one, and a cold look is a wait and
/// no work.
const READERS: usize = 4;

/// ★ WHOSE TURN A QUESTION IS, the first one first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Turn {
    /// What goes out next, and what lies under a body.
    Next,
    /// What the views ask about, and the work for them.
    Views,
    /// The realm's idle work.
    Idle,
}

/// How many turns there are.
const TURNS: usize = Turn::Idle as usize + 1;

/// ★ Which turn the `n`-th question is taken from first: of each sixty-four seven are the views' and one is the idle
/// work's, however much goes out.
const fn first_of(n: u64) -> Turn {
    if n % 64 == 63 {
        Turn::Idle
    } else if n % 8 == 7 {
        Turn::Views
    } else {
        Turn::Next
    }
}

/// A question about a record: whether all of its rows are read, the ticket that the shelf waits for, and whether the far copies of its tile are looked for in the
/// same go ([`far_of`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Question {
    pub at: FineAt,
    pub ticket: u64,
    pub warms: bool,
    pub or_far: bool,
}

/// The far copies' place beside a finished tile's record.
pub(super) fn far_of(at: &FineAt) -> FineAt {
    FineAt {
        form: FineForm::Far,
        ..*at
    }
}

/// What the store has of a record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Found {
    /// Nothing.
    Gone,
    /// It stands: whether it owes the run-on fold ([`owes_runon_fold`]), how many rows it has, and how many bytes of them
    /// were read.
    Stands {
        owes: bool,
        parts: u32,
        bytes: usize,
    },
    /// It does not read, and why.
    Torn(String),
}

impl Found {
    /// What a record's first row says of it.
    pub(super) fn of(row: &[u8]) -> Found {
        match decode_fine_part(row) {
            Ok(part) => Found::Stands {
                owes: owes_runon_fold(&part.bytes),
                parts: part.parts,
                bytes: row.len(),
            },
            Err(reason) => Found::Torn(reason),
        }
    }
}

/// What the store has of a question's record, and what it has of the tile's far copies, where they were looked for.
pub(super) type Finds = (Found, Option<Found>);

/// An answer: the question, and what the store has, or why the disk did not read.
#[derive(Debug)]
pub(super) struct Answer {
    pub question: Question,
    pub found: Result<Finds, StoreError>,
}

/// The rows of a store at one moment, as an answer reads them.
pub(crate) trait Moment {
    /// The row at `key` handed to `look`, where there is one.
    fn row(&self, key: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError>;
    /// Each row whose key begins with `prefix` handed to `look`, in their order.
    fn rows(&self, prefix: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError>;
}

impl Moment for Rows {
    fn row(&self, key: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        Rows::row(self, key, look).map(|_| ())
    }

    fn rows(&self, prefix: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        self.scan(prefix, look)
    }
}

/// ★ THE ANSWER TO ONE QUESTION over one moment of the store. A warming reads the pages that the tick reads next: it scans
/// the record as [`vd_sim::stub::built_store::read_fine_record`] does. (Whether each of its rows stands the tick finds,
/// when it reads them.) ★ The far copies are looked for where the tile does not stand whole as it is made today: a view, and the advance, read those then.
pub(super) fn found_in(rows: &dyn Moment, question: &Question) -> Result<Finds, StoreError> {
    let found = one_found(rows, &question.at, question.warms)?;
    let is_whole = matches!(found, Found::Stands { owes: false, .. });
    let far = (question.or_far & !is_whole).then(|| far_of(&question.at));
    let far = far.map(|far| one_found(rows, &far, false)).transpose()?;
    Ok((found, far))
}

/// What the store has of one record.
fn one_found(rows: &dyn Moment, at: &FineAt, warms: bool) -> Result<Found, StoreError> {
    let mut found = Found::Gone;
    let mut look = |row: &[u8]| match &mut found {
        gone @ Found::Gone => *gone = Found::of(row),
        Found::Stands { bytes, .. } => *bytes += row.len(),
        Found::Torn(_) => {}
    };
    if warms {
        rows.rows(&fine_tile_prefix(at), &mut look)?;
    } else {
        rows.row(&fine_part_key(at, 0), &mut look)?;
    }
    Ok(found)
}

/// ★ A RECORD WHOLE over one moment of the store, as a loader of the bodies' ground takes it ([`crate::body_ground`], rule (s)): `None` where it does not
/// stand, or its rows are no record.
pub(crate) fn record_in(rows: &dyn Moment, at: &FineAt) -> Result<Option<Vec<u8>>, StoreError> {
    let mut record = FineRecord::default();
    let mut taken = Ok(());
    rows.rows(&fine_tile_prefix(at), &mut |row| {
        if taken.is_ok() {
            taken = record.takes(row);
        }
    })?;
    Ok(taken.and_then(|()| record.whole()).unwrap_or_else(|why| {
        tracing::warn!(?at, why, "the rows of a stored record are none");
        None
    }))
}

/// ★ THE SHELF'S SIDE: it asks, and it hears.
pub(super) struct Reader {
    asks: [Sender<Question>; TURNS],
    answers: Receiver<Answer>,
}

/// The threads' side: the questions that wait, each turn's own in the order that they were asked, how many were taken, and
/// where the answers go.
pub(super) struct Desk {
    waits: [Receiver<Question>; TURNS],
    taken: AtomicU64,
    done: Sender<Answer>,
}

impl Reader {
    /// Threads that read `rows`, until the reader goes or the store closes.
    pub(super) fn of(rows: &StoreReader) -> Reader {
        let (reader, desk) = Reader::sides();
        let desk = Arc::new(desk);
        for k in 0..READERS {
            let (desk, rows) = (Arc::clone(&desk), rows.clone());
            std::thread::Builder::new()
                .name(format!("ground-read-{k}"))
                .spawn(move || desk.works(&rows))
                .expect("a thread that reads the ground spawns");
        }
        reader
    }

    /// The two sides of a reader.
    pub(super) fn sides() -> (Reader, Desk) {
        let turns: [_; TURNS] = std::array::from_fn(|_| unbounded());
        let (done, answers) = unbounded();
        let asks = std::array::from_fn(|k| turns[k].0.clone());
        let waits = turns.map(|(_, waits)| waits);
        let taken = AtomicU64::new(0);
        (Reader { asks, answers }, Desk { waits, taken, done })
    }

    /// A question waits for its turn.
    pub(super) fn ask(&self, turn: Turn, question: Question) {
        // (Where nobody reads any more the store is closed, and the shard ends.)
        let _ = self.asks[turn as usize].send(question);
    }

    /// The answers since the last call.
    pub(super) fn answers(&self) -> Vec<Answer> {
        self.answers.try_iter().collect()
    }
}

impl Desk {
    /// ★ THE NEXT QUESTION, where one waits: of the turn that is first now, else of the first turn that has one.
    pub(super) fn take(&self) -> Option<Question> {
        let first = first_of(self.taken.load(Ordering::Relaxed));
        let mut turns = [first, Turn::Next, Turn::Views, Turn::Idle].into_iter();
        let question = turns.find_map(|turn| self.waits[turn as usize].try_recv().ok())?;
        self.taken.fetch_add(1, Ordering::Relaxed);
        Some(question)
    }

    /// Every question that waits, by its turn.
    #[cfg(test)]
    pub(super) fn queued(&self) -> [Vec<Question>; TURNS] {
        std::array::from_fn(|turn| self.waits[turn].try_iter().collect())
    }

    /// The next question, as soon as there is one; `None` where the shelf is gone.
    pub(super) fn waits(&self) -> Option<Question> {
        loop {
            if let Some(question) = self.take() {
                return Some(question);
            }
            let mut wakes = Select::new();
            for turn in &self.waits {
                wakes.recv(turn);
            }
            match self.waits[wakes.ready()].try_recv() {
                Ok(question) => return Some(question),
                // (Another thread took it.)
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => return None,
            }
        }
    }

    /// Hands an answer to the shelf. Whether somebody hears it.
    pub(super) fn answers(&self, question: Question, found: Result<Finds, StoreError>) -> bool {
        self.done.send(Answer { question, found }).is_ok()
    }

    /// ★ ONE THREAD: question after question, until the shelf goes or the store closes.
    fn works(&self, rows: &StoreReader) {
        while let Some(question) = self.waits() {
            let found = rows.read(|rows| found_in(rows, &question)).transpose();
            let Some(found) = found else {
                return;
            };
            if !self.answers(question, found) {
                return;
            }
        }
    }
}
