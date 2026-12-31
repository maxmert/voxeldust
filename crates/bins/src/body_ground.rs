//! ★ THE GROUND UNDER THE REALM'S OWN BODIES (F8-15d, ruling PH83; the step 1 plan's §3.122): the finished tiles that a
//! body stands on, walks on or falls toward, held for the bodies and not for who looks.
//!
//! WHY. The realm stepped its hulls, walkers and loose things on the tiles that the provider held for its viewers. So
//! the ground under a body hung on the last player who looked there: when that player flew away, the fine tile left the
//! memory, the ground said "changed", and the crates that rested on it moved to the coarser ground (READ in the code,
//! NOT RUN).
//!
//! WHICH TILES. Those of the finest level round a place where the realm reads a floor (`PlaceRules::tread`; the law's step says where, a walker's
//! wait too, and once a beat a parked child at rest that somebody is in), for three seconds after the last read; and the ones under a parked
//! child for as long as it waits for its ground, or its ground carries it ([`BodyGround::keep`]). What is at rest, a crate or a ship, holds nothing:
//! it reads no floor, and it knows the word of the ground that it rests on.
//!
//! ★ THE FINEST GROUND, AND A COARSER ONE WHERE THE FINER ONE IS NOT THERE (F8-17a, rule (z); the step 1 plan's §3.127). Where a tile that something
//! treads on lacks, or can never be made, the coarser tiles under it STAND IN for it: the book itself needs them, from the moment in which it
//! hears that, until the finer one is here. So one of three is true of each place that a body reads: its finest ground is here; it is on its way, and
//! the body waits (rule W); or the coarser ground is here or on its way. Nobody comes down on the rows meanwhile. (The book held both levels for
//! everybody, two kilometres round: four tiles for a walker, 5.5 MB.)
//!
//! HOW A TILE COMES (rule (s)), in two steps, each with its queue and its bound. The provider's tick LOOKS whether the realm has it: what the disk is
//! asked is asked again at each tick, until its answer is used. Then a LOADER takes it by its name ([`BodyGround::serve`]): one of two threads
//! of this book's own reads the record, decodes what a body stands on, the finest heights and the rivers, and the tile joins at a later tick. So a
//! tile that waits costs its name alone, nothing is read before somebody takes it, and nothing that was read is dropped. Neither do the tick
//! and a solve of a far valley wait for it. The ground that something treads on goes before the ground under the parked children. A tile that
//! the store lacks is work for the provider ([`BodyGround::lacking`]), with or without a viewer: the ground under a parked child before the far
//! copies that a view reads, the ground under a moving body after them.
//!
//! WHY THE LOADER READS. The tick asked for 64 whole records and took 8. What was read for it lay in a memory of 256 MiB, so past some 560 waiting
//! tiles each record was gone before its turn came, and was asked for again. No tile landed any more: with two hundred people on foot, each at a
//! place of their own, nobody ever took a step again (RUN; an independent reader found it).
//!
//! ★ WHICH GROUND IS ON ITS WAY (rule W). A tile that a body needs is here, or it is on its way (it is looked for, or it waits for a loader, or a
//! loader has it), or the store lacks it, or it can never be made. A body whose finest ground is on its way waits for it, two or three ticks as a
//! rule ([`vd_sim::stub::stand::Ground::read`]); nobody waits for a ground that must be made, so the question whether the realm has a tile
//! goes before every read.
//!
//! WHAT IS A CHANGE. A tile that came or was made again, with its word ([`word_of`]); and one that can never be made,
//! with the word nought: the coarser ground is the final one there, and who waits for a final ground hears it. A tile
//! that leaves the memory is none: the ground did not change. ★ A record that the realm takes back while no ground of its tile is here is news too,
//! with the word [`Patch::UNKNOWN`]: a ship at rest on it asks for its ground again, and so the tile is made again under it, whoever is near. Where
//! somebody still stands on the older ground, it is news when the last one lets it go (rule (x)).
//!
//! **Example.** A hundred crates rest on a landing field, and the last pilot leaves. Three seconds later the field's
//! tiles leave this book, and the crates rest on, each at its place. A walker lands there an hour later: the tiles are
//! read back, their words are the ones that the crates know, and no crate moves.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use vd_core::TickId;
use vd_core::ground_place::{PlaceId, Places};
use vd_io_prod::store::{StoreError, StoreReader};
use vd_sim::stub::built_store::FineAt;
use vd_sim::stub::fine_ship::GroundWork;
use vd_sim::stub::stand::Patch;
use vd_terrain::BodyDefinition;
use vd_terrain::fine::channel::ChannelTile;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_terrain::fine::points::Level;
use vd_terrain::fine::read::{FineBook, channels_of};
use vd_terrain::fine::river_list::ListLink;
use vd_terrain::fine::tile::{decode_ground, decode_river_list};
use vd_terrain::macro_lattice::MacroLattice;

use crate::fine_source::{LKey, Said, key_of, name_of, place_of, record_in};

mod held;

pub use held::Held;

/// ★ HOW MANY TILES THE DISK IS ASKED ABOUT AT ONE TIME. An answer is here after a tick or two, so a crowd that comes over two thousand new
/// tiles in one tick knows after some fifteen ticks which of them the realm has.
const LOOKS_AT_ONCE: usize = 256;

/// How many threads read and decode the bodies' records. One record is 2.4 ms of work, and 1.2 more where the machine does not hold its rows (RUN).
/// So two of them take some five hundred tiles a second, and a crowd of a thousand at a thousand places waits three seconds, once.
const LOADERS: usize = 2;

/// How many tiles may be with the loaders: what they do in a tick at twenty ticks a second. So no loader is idle while something waits, and a tile that
/// something treads on waits for few others.
const LOADS_AT_ONCE: usize = 32;

/// Of so many tiles that go on in a step one is a parked child's first, so neither the parked children nor what moves waits for ever.
const PARKED_TURN: u64 = 8;

/// How long a place is held after the last floor that was read in it, ticks of the realm's own steps (a pause does not
/// count): three seconds at 20 Hz, 1.2 at 50. Whoever stands or walks reads a floor at each tick, and a parked child that somebody is in says once a
/// beat where it stands: 25 ticks at 50 Hz.
const PLACE_KEPT_TICKS: u64 = 60;

/// In how many ticks each place is looked at once.
const SWEEP_TURNS: usize = 16;

/// ★ THE WORD OF A TILE'S GROUND: a digest of its finished record, so two grounds have one word only where they are the
/// same record. Never nought (a ground that is not held) and never the word of an unknown ground.
#[must_use]
pub fn word_of(record: &[u8]) -> u64 {
    vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, record).clamp(1, u64::MAX - 1)
}

/// What the book does for a wanted tile now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    /// Nothing: its ground is here.
    Rest,
    /// It waits for its look: whether the realm has its record.
    Seek,
    /// The disk is asked that, and it is asked again at each tick until the answer is here.
    Asked,
    /// The realm has its record: it waits for a loader.
    Load,
    /// It is with a loader, under this ticket: the newest record of a tile lands, an older one does not. `made`: the word of a record that the work made
    /// while the tile was needed.
    With { ticket: u64, made: Option<u64> },
    /// The store lacks it: it is work for the provider.
    Lacks,
    /// The work can never make it: the coarser ground is the final one there.
    Never,
    /// This run holds the solves (`VD_FINE_SOLVES=held`): the ground comes in another run, so nothing is final there
    /// (ruling PH24).
    NotNow,
}

/// The two steps that a tile waits for: its look, and a loader.
const LOOK: usize = 0;
const LOAD: usize = 1;

impl Ask {
    /// The step that it waits for, if any.
    fn step(self) -> Option<usize> {
        match self {
            Ask::Seek => Some(LOOK),
            Ask::Load => Some(LOAD),
            _ => None,
        }
    }
}

/// A tile that a body needs.
#[derive(Clone, Copy, Debug)]
struct Want {
    /// The word of its ground in the book, once it is here.
    here: Option<u64>,
    ask: Ask,
}

impl Want {
    /// ★ WHETHER ITS GROUND IS ON ITS WAY (rule W): it is not here, and it is looked for, waits for a loader, or is with one.
    fn comes(self) -> bool {
        let is_asked = matches!(
            self.ask,
            Ask::Seek | Ask::Asked | Ask::Load | Ask::With { .. }
        );
        self.here.is_none() & is_asked
    }

    /// Whether its ground can never be here.
    fn is_never(self) -> bool {
        self.here.is_none() & (self.ask == Ask::Never)
    }

    /// ★ Whether it is neither here nor on its way (rule (z)): a coarser one stands in for it.
    fn is_away(self) -> bool {
        self.here.is_none() & !self.comes()
    }

    /// ★ WHAT NOBODY WAS TOLD OF IT (rule (x)), where its last holder lets it go now: the word of the record that was made meanwhile; or, where the ground
    /// that was here is not the newest one, that it is not known.
    fn unsaid(self) -> Option<u64> {
        match self.ask {
            Ask::Rest => None,
            Ask::With { made, .. } if made.is_some() => made,
            _ => self.here.map(|_| Patch::UNKNOWN),
        }
    }
}

/// ★ WHERE A LOADER TAKES A RECORD.
#[derive(Clone, Debug)]
pub enum Source {
    /// Here it is: the store does not show it yet, or the realm has none.
    Here(Arc<[u8]>),
    /// The disk has it, at this place.
    OnDisk(FineAt),
}

/// ★ THE REALM'S RECORDS, as the book asks for them: the provider's tick answers.
pub trait Records {
    /// Whether the realm has a tile's finished record.
    fn stands(&mut self, key: LKey) -> Said<()>;
    /// ★ Where a loader takes the record of a tile that stands; `None` where the realm has it no more.
    fn source(&mut self, key: LKey) -> Option<Source>;
}

/// The two queues of a step: the tiles that something treads on, and those under the parked children.
const TRODDEN: usize = 0;
const PARKED: usize = 1;

/// The tiles that wait for one step, by [`TRODDEN`] and [`PARKED`], the first to serve first. A tile can stand here
/// twice, or have been let go: its want decides.
type Queues = [VecDeque<LKey>; 2];

/// A tile that goes to a loader, with its ticket, and where its record is.
type Load = (LKey, u64, Source);

/// ★ WHAT A LOADER SAYS OF A RECORD: its ground; `None` where it does not read, or does not decode; or that the disk is broken.
type Loaded = Result<Option<Ground>, StoreError>;

/// ★ THE GROUND AS A BODY STANDS ON IT, which a loader made of a record: the finest heights (quarter metres over the sea, row by row), the rivers and
/// their channels, how far those read a bank (metres), and the record's word.
#[derive(Debug, Default)]
pub(crate) struct Ground {
    pub(crate) heights: Vec<i32>,
    pub(crate) links: Vec<ListLink>,
    pub(crate) channels: Option<ChannelTile>,
    pub(crate) bank_m: i64,
    pub(crate) word: u64,
}

/// The numbers that a record is decoded by, each level's: its geometry and its points' rule.
pub(crate) type Levels = [(LevelGeom, Option<Level>); 2];

/// What makes the ground of a record: [`load`], or a test's own.
pub(crate) type Decode = fn(&Levels, LKey, &[u8]) -> Option<Ground>;

/// ★ WHAT READS AND DECODES THE RECORDS, the same on any thread.
struct Decoder {
    levels: Levels,
    decode: Decode,
    /// ★ The disk, once the provider has one ([`BodyGround::reads_by`]).
    rows: OnceLock<StoreReader>,
}

impl Decoder {
    /// ★ ONE LOAD. `None` where the store is closed: the shard ends.
    fn loads(&self, key: LKey, source: &Source) -> Option<Loaded> {
        let at = match source {
            Source::Here(record) => return Some(Ok(self.ground(key, record))),
            Source::OnDisk(at) => at,
        };
        let rows = self
            .rows
            .get()
            .expect("who asks for the disk has its handle");
        let record = rows.read(|rows| record_in(rows, at)).transpose()?;
        Some(record.map(|record| self.ground(key, &record?)))
    }

    /// ★ THE GROUND OF A RECORD, AND A DECODE THAT PANICS IS A RECORD THAT DOES NOT DECODE: the thread goes on, and the
    /// tile is made again. The thread died with such a record before, and no ground of the realm came back from its
    /// store any more.
    fn ground(&self, key: LKey, record: &[u8]) -> Option<Ground> {
        let read = std::panic::AssertUnwindSafe(|| (self.decode)(&self.levels, key, record));
        std::panic::catch_unwind(read).unwrap_or_else(|_| {
            tracing::error!(tile = ?key, "a record of the bodies' ground panicked in its decode: it is made again");
            None
        })
    }
}

/// Who loads: threads of the book's own, or the tick itself (a rig with no threads).
enum Loader {
    Threads {
        jobs: crossbeam_channel::Sender<Load>,
        done: crossbeam_channel::Receiver<(LKey, u64, Loaded)>,
    },
    Inline {
        done: Vec<(LKey, u64, Loaded)>,
    },
}

/// ★ A LOADER THAT A TEST PLAYS ([`BodyGround::plays_the_loader`]): each tile waits until the test loads it.
#[cfg(test)]
pub(crate) struct PlayedLoader {
    decoder: Arc<Decoder>,
    jobs: crossbeam_channel::Receiver<Load>,
    done: crossbeam_channel::Sender<(LKey, u64, Loaded)>,
}

#[cfg(test)]
impl PlayedLoader {
    /// How many tiles wait.
    pub(crate) fn waiting(&self) -> usize {
        self.jobs.len()
    }

    /// The tiles that wait longest are loaded, at most `most`; `disk` is what the store shows now. How many those were.
    pub(crate) fn loads(
        &self,
        most: usize,
        disk: Option<&dyn crate::fine_source::Moment>,
    ) -> usize {
        self.works(self.jobs.try_iter().take(most), disk)
    }

    /// Every tile that waits is loaded, the one that came last first. How many those were.
    pub(crate) fn loads_backwards(&self) -> usize {
        let mut jobs: Vec<Load> = self.jobs.try_iter().collect();
        jobs.reverse();
        self.works(jobs.into_iter(), None)
    }

    fn works(
        &self,
        jobs: impl Iterator<Item = Load>,
        disk: Option<&dyn crate::fine_source::Moment>,
    ) -> usize {
        jobs.map(|(key, ticket, source)| {
            let record = match source {
                Source::Here(record) => Some(record.to_vec()),
                Source::OnDisk(at) => {
                    let disk = disk.expect("a test that plays the disk");
                    record_in(disk, &at).expect("a played disk reads")
                }
            };
            let ground = record.and_then(|record| self.decoder.ground(key, &record));
            let sent = self.done.send((key, ticket, Ok(ground)));
            sent.expect("the book listens");
        })
        .count()
    }
}

struct State {
    loader: Loader,
    /// The last ticket of the loaders, and how many tiles are with them.
    ticket: u64,
    loading: usize,
    /// The bodies' own count of the ticks in which the realm stepped them.
    now: TickId,
    /// The places that a floor was read in lately.
    places: Places,
    /// The tiles under the parked children that wait for their ground, or that it carries.
    kept: BTreeSet<LKey>,
    /// The first tile that was ever kept in this life of the realm.
    first_kept: Option<LKey>,
    /// ★ Every tile that a body needs; changed by [`State::put`] alone, and what follows from it by [`State::settles`]: the fields below down to
    /// `lacks`, and the two sets of `held`.
    wants: BTreeMap<LKey, Want>,
    /// The tiles that the disk is asked about.
    asked: BTreeSet<LKey>,
    /// ★ The tiles that something treads on and that are away, and the coarser ones that stand in for them, each with those (rule (z)).
    away: BTreeSet<LKey>,
    stands_in: BTreeMap<LKey, BTreeSet<LKey>>,
    /// The tiles that the store lacks: those under the parked children, and the others.
    lacks: [BTreeSet<LKey>; 2],
    /// The tiles that wait for their look and for a loader, and how many went on in each of the two steps.
    queues: [Queues; 2],
    turns: [u64; 2],
    held: Held,
    /// Each tile that came or was made again since the realm last asked, with its word; and each one that can never be
    /// made, with nought.
    changed: BTreeMap<LKey, u64>,
}

/// ★ THE BODIES' GROUND (see the module's head): the realm's ground reads it, the provider's tick serves it.
pub struct BodyGround {
    rules: PlaceRules,
    decoder: Arc<Decoder>,
    state: Mutex<State>,
}

/// A book's slot in [`Held::books`].
fn slot(level: FineLevel) -> usize {
    match level {
        FineLevel::L1 => 0,
        FineLevel::L2 => 1,
    }
}

/// ★ A RECORD DECODED FOR THE BODIES, the same on any thread. (Its water, its mean levels and its run-on fold are passed over: no body reads
/// them. They were three fifths of the work.)
pub(crate) fn load(levels: &Levels, (level, tile): LKey, record: &[u8]) -> Option<Ground> {
    let (geom, points) = &levels[slot(level)];
    let (ts, heights) = decode_ground(record, level)?;
    let links = decode_river_list(record).filter(|_| ts == geom.ts)?;
    let channels = channels_of(points.as_ref(), *geom, tile, &links);
    let cell_m = 1 << level.rung();
    let bank_m = channels
        .as_ref()
        .map(|channels| channels.far_bank_m(cell_m));
    Some(Ground {
        heights,
        links,
        channels,
        bank_m: bank_m.unwrap_or(0),
        word: word_of(record),
    })
}

impl BodyGround {
    /// The ground of `body`'s bodies, held by `rules`; with threads of its own where `threaded` says so. `None` where
    /// the body's fine levels do not nest in its nodes.
    #[must_use]
    pub fn new(
        body: &BodyDefinition,
        lattice: &MacroLattice,
        sea_m: i16,
        rules: PlaceRules,
        threaded: bool,
    ) -> Option<BodyGround> {
        Self::decoding_by(load, body, lattice, sea_m, rules, threaded)
    }

    /// [`Self::new`], where `decode` makes the ground of a record.
    pub(crate) fn decoding_by(
        decode: Decode,
        body: &BodyDefinition,
        lattice: &MacroLattice,
        sea_m: i16,
        rules: PlaceRules,
        threaded: bool,
    ) -> Option<BodyGround> {
        let book = |level: FineLevel| {
            let mut book = FineBook::new(level, body, lattice, sea_m)?;
            book.set_points_seed(body.seed());
            Some(book)
        };
        let books = [book(FineLevel::L1)?, book(FineLevel::L2)?];
        let level = |level: FineLevel| {
            let geom = LevelGeom::of(level, body, lattice)?;
            Some((geom, books[slot(level)].points_level()))
        };
        let levels = [level(FineLevel::L1)?, level(FineLevel::L2)?];
        let rows = OnceLock::new();
        let decoder = Arc::new(Decoder {
            levels,
            decode,
            rows,
        });
        let loader = if threaded {
            let (jobs, job_rx) = crossbeam_channel::unbounded::<Load>();
            let (tx, done) = crossbeam_channel::unbounded();
            for k in 0..LOADERS {
                let (jobs, tx, decoder) = (job_rx.clone(), tx.clone(), Arc::clone(&decoder));
                std::thread::Builder::new()
                    .name(format!("body-ground-{k}"))
                    .spawn(move || {
                        // (The book dropped, the shard shut down, or its store closed: the thread ends.)
                        for (key, ticket, source) in jobs.iter() {
                            let Some(loaded) = decoder.loads(key, &source) else {
                                break;
                            };
                            if tx.send((key, ticket, loaded)).is_err() {
                                break;
                            }
                        }
                    })
                    .expect("a loader of the bodies' ground spawns");
            }
            Loader::Threads { jobs, done }
        } else {
            Loader::Inline { done: Vec::new() }
        };
        Some(BodyGround {
            rules,
            decoder,
            state: Mutex::new(State {
                loader,
                ticket: 0,
                loading: 0,
                now: TickId(0),
                places: Places::default(),
                kept: BTreeSet::new(),
                first_kept: None,
                wants: BTreeMap::new(),
                asked: BTreeSet::new(),
                away: BTreeSet::new(),
                stands_in: BTreeMap::new(),
                lacks: Default::default(),
                queues: Default::default(),
                turns: [0; 2],
                held: Held::of(books),
                changed: BTreeMap::new(),
            }),
        })
    }

    /// ★ From now on the loaders read the records of `rows` themselves (rule (s)).
    pub fn reads_by(&self, rows: &StoreReader) {
        let _ = self.decoder.rows.set(rows.clone());
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// ★ A FLOOR IS READ AT `at` (the realm's own frame, metres) for a body that reaches `own_m` from there: the ground
    /// round it is held from now on; ★ and where a river of that ground reads the bank of a wider one, the ground there too (rule (w)).
    pub fn tread(&self, at: [f64; 3], own_m: f64) {
        let radial_m = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
        let Some(name) = self.rules.tread(at, radial_m, own_m) else {
            return;
        };
        let mut state = self.lock();
        state.treads(&self.rules, name);
        let far_m = state.far_bank_m(PlaceId(name.id()));
        let wider = (far_m > 0.0).then(|| self.rules.tread(at, radial_m, own_m + far_m));
        if let Some(name) = wider.flatten() {
            state.treads(&self.rules, name);
        }
    }

    /// ★ THE GROUND UNDER THE PARKED CHILDREN THAT WAIT FOR IT, OR THAT IT CARRIES: from now on the tiles of `begins`
    /// are held, and those of `ends` are not held for them any more.
    pub fn keep(&self, begins: &[LKey], ends: &[LKey]) {
        let mut state = self.lock();
        state.first_kept = state.first_kept.or(begins.first().copied());
        for key in begins {
            state.kept.insert(*key);
            state.want(*key);
        }
        for key in ends {
            state.kept.remove(key);
            state.let_go(*key);
        }
    }

    /// ★ The tests' own form of [`Self::keep`]: `tiles` are all the ones that are kept from now on.
    #[cfg(test)]
    pub(crate) fn keeps_these(&self, tiles: BTreeSet<LKey>) {
        let before = self.lock().kept.clone();
        let begins: Vec<LKey> = tiles.difference(&before).copied().collect();
        let ends: Vec<LKey> = before.difference(&tiles).copied().collect();
        self.keep(&begins, &ends);
    }

    /// The ground as it stands now, and what is on its way (some pointers: no tile is copied).
    #[must_use]
    pub fn now(&self) -> Held {
        self.lock().held.clone()
    }

    /// The highest distance from the centre at which any ground of the body is drawn, metres: a body whose lowest point
    /// is over it touches no ground.
    #[must_use]
    pub fn top_m(&self) -> f64 {
        self.rules.top_m()
    }

    /// The word of the ground that the book holds of a tile.
    #[must_use]
    pub fn word(&self, key: LKey) -> Option<u64> {
        self.lock().wants.get(&key).and_then(|want| want.here)
    }

    /// Each tile that came, or was made again, since the last call, with its word; and each one that can never be made,
    /// with nought.
    #[must_use]
    pub fn take_changed(&self) -> Vec<(LKey, u64)> {
        std::mem::take(&mut self.lock().changed)
            .into_iter()
            .collect()
    }

    /// ★ ONE TICK, called by the provider's own: what the loaders made joins the books; what the disk was asked before is asked again, and then new tiles are
    /// looked for, as far as there is room ([`LOOKS_AT_ONCE`]); the tiles that the realm has go to the loaders ([`LOADS_AT_ONCE`]); and now and then the
    /// places that nobody trod on are let go. Returns the tiles whose record does not read, or does not decode.
    ///
    /// ★ EACH TILE GETS ITS ANSWER BEFORE ANY RECORD IS READ: a body waits for no ground that must be made, however
    /// many records of a crowd wait for the loaders. (One look and one read were one step in the first form of rule W:
    /// with three hundred bodies on new land in one tick the last one waited for 115 ticks. A review found it; RUN.)
    ///
    /// ★ IN A PAUSED REALM (`work.steps` is false) the count of the ticks stands still, so the ground under each body
    /// is held for as long as the pause lasts, and at the resume no body waits. **Example.** The home planet's shard
    /// loses its cable for a minute while a hull falls toward the plain. When the cable is back the hull falls on: its
    /// tiles never left.
    pub fn serve(&self, work: &GroundWork<'_>, records: &mut dyn Records) -> Vec<LKey> {
        let mut state = self.lock();
        let state = &mut *state;
        state.now = TickId(state.now.0 + u64::from(work.steps));
        let torn = state.land();
        for key in state.asked.clone() {
            state.looks(key, records);
        }
        for _ in state.asked.len()..LOOKS_AT_ONCE {
            let Some(key) = state.next_of(LOOK) else {
                break;
            };
            state.looks(key, records);
        }
        for _ in state.loading..LOADS_AT_ONCE {
            let Some(key) = state.next_of(LOAD) else {
                break;
            };
            match records.source(key) {
                Some(source) => state.load(&self.decoder, key, (source, None)),
                None => state.asks(key, Ask::Lacks),
            }
        }
        // The places that nobody trod on lately close, and with them the tiles that nobody needs any more. (Such a
        // place names a few tiles, so the look alone is shared out.)
        let mut names = usize::MAX;
        let share = (SWEEP_TURNS, &mut names);
        for tile in state.places.sweep(state.now, PLACE_KEPT_TICKS, share) {
            if let Some(key) = key_of(tile) {
                state.let_go(key);
            }
        }
        torn
    }

    /// The tiles that the store lacks and the work can make, at most `most`: the ones under the parked children
    /// (`kept`), or the ones that a moving body treads on.
    #[must_use]
    pub fn lacking(&self, kept: bool, most: usize) -> Vec<LKey> {
        let state = self.lock();
        let lacks = &state.lacks[usize::from(!kept)];
        lacks.iter().copied().take(most).collect()
    }

    /// Whether a body needs a tile: a parked child stands on it, or something moves near it.
    #[must_use]
    pub fn needs(&self, key: LKey) -> bool {
        self.lock().wants.contains_key(&key)
    }

    /// The store has a tile that it lacked before: its record is looked for again.
    pub fn found(&self, key: LKey) {
        self.lock().asks(key, Ask::Seek);
    }

    /// The first tile that was ever kept under a parked child, if any: where the realm's idle work begins when nobody
    /// looks. (★ Not the first one that is kept now: once all of them rest, none is.)
    #[must_use]
    pub fn first_kept(&self) -> Option<LKey> {
        self.lock().first_kept
    }

    /// ★ A TILE WAS MADE, or made again: a wanted one goes to a loader and takes the older one's place when it lands.
    /// One that nobody wants is news all the same: a crate can rest on the coarser ground there, and it wakes.
    pub fn made(&self, key: LKey, word: u64, record: &Arc<[u8]>) {
        let mut state = self.lock();
        if state.wants.contains_key(&key) {
            let source = Source::Here(Arc::clone(record));
            state.load(&self.decoder, key, (source, Some(word)));
        } else {
            state.changed.insert(key, word);
        }
    }

    /// The realm took a tile's record back: the bodies stand on the ground that they have until another one is made.
    /// ★ Where no ground of the tile is here it is news (see the module's head): a ship can be at rest there by its word alone.
    pub fn lost(&self, key: LKey) {
        let mut state = self.lock();
        let want = state.wants.get(&key).copied();
        if want.is_none_or(|want| want.here.is_none()) {
            state.changed.insert(key, Patch::UNKNOWN);
        }
        state.asks(key, Ask::Lacks);
    }

    /// ★ THE WORK CANNOT MAKE A TILE: never (`for_good`), and then the coarser ground is the final one there and the
    /// realm hears it, so a hull that waits at its berth is stood on it; or not in this run, which holds the solves,
    /// and then the hull waits for a run that makes it (ruling PH24).
    pub fn refused(&self, key: LKey, for_good: bool) {
        let mut state = self.lock();
        let ask = if for_good { Ask::Never } else { Ask::NotNow };
        state.asks(key, ask);
        if state.wants.get(&key).copied().is_some_and(Want::is_never) {
            state.changed.insert(key, 0);
        }
    }

    /// ★ From now on a test plays the loader of a book with no thread of its own.
    #[cfg(test)]
    pub(crate) fn plays_the_loader(&self) -> PlayedLoader {
        let (jobs, played_jobs) = crossbeam_channel::unbounded();
        let (played_done, done) = crossbeam_channel::unbounded();
        let loader = &mut self.lock().loader;
        let before = std::mem::replace(loader, Loader::Threads { jobs, done });
        let Loader::Inline { .. } = before else {
            panic!("a book with threads plays its own loaders");
        };
        PlayedLoader {
            decoder: Arc::clone(&self.decoder),
            jobs: played_jobs,
            done: played_done,
        }
    }

    /// ★ The tests' own check of the book ([`State::assert_exact`]).
    #[cfg(test)]
    pub(crate) fn checks(&self) {
        self.lock().assert_exact();
    }

    /// The coarser tiles that stand in for a tile where it is not there.
    #[cfg(test)]
    pub(crate) fn under(&self, key: LKey) -> Vec<LKey> {
        self.lock().bases(key)
    }

    /// How many tiles the book holds, and their bytes (a reading).
    #[must_use]
    pub fn held(&self) -> (usize, usize) {
        let now = self.now();
        let [base, finer] = now.books();
        let (base, finer) = (base.held(), finer.held());
        (base.0 + finer.0, base.1 + finer.1)
    }
}

impl State {
    /// ★ A TILE'S WANT CHANGES IN THIS ONE PLACE: a want that began, changed or (`None`) ended. One that waits for a step stands in a queue of that step.
    fn put(&mut self, key: LKey, want: Option<Want>) {
        match want {
            Some(want) => self.wants.insert(key, want),
            None => self.wants.remove(&key),
        };
        if let Some(step) = want.and_then(|want| want.ask.step()) {
            let queue = if self.is_trodden(key) {
                TRODDEN
            } else {
                PARKED
            };
            self.queues[step][queue].push_back(key);
        }
        self.settles(key);
    }

    /// ★ ALL THAT FOLLOWS FROM A TILE'S WANT AND FROM WHO NEEDS IT, worked out where one of the two changed: whether it is on its way, whether it never
    /// comes, whether the disk is asked about it, who makes it where the store lacks it, and whether coarser tiles stand in for it.
    fn settles(&mut self, key: LKey) {
        let want = self.wants.get(&key).copied();
        let is = |what: fn(Want) -> bool| want.is_some_and(what);
        self.held.comes(key, is(Want::comes));
        self.held.never_comes(key, is(Want::is_never));
        is_in(&mut self.asked, key, is(|want| want.ask == Ask::Asked));
        let lacks = is(|want| want.ask == Ask::Lacks);
        let is_kept = self.kept.contains(&key);
        for (set, of_kept) in self.lacks.iter_mut().zip([true, false]) {
            is_in(set, key, lacks & (is_kept == of_kept));
        }
        let is_away = is(Want::is_away) & self.is_trodden(key) & (key.0 == FineLevel::L2);
        if is_in(&mut self.away, key, is_away) {
            self.stand_ins(key, is_away);
        }
    }

    /// ★ THE COARSER TILES STAND IN FOR `finer`, OR NOT ANY MORE (rule (z)).
    fn stand_ins(&mut self, finer: LKey, stand: bool) {
        for base in self.bases(finer) {
            let over = self.stands_in.entry(base).or_default();
            is_in(over, finer, stand);
            if over.is_empty() {
                self.stands_in.remove(&base);
            }
            if stand {
                self.want(base);
            } else {
                self.let_go(base);
            }
        }
    }

    /// The tiles of the 128 m level that a floor reads where the 16 m tile is not there: the one over that tile, and where the two have an edge in common those
    /// on the other side of it. (A 16 m tile that has no edge of a 128 m one lies eight kilometres from it, and no ground of the 128 m level is read from there.)
    fn bases(&self, (level, tile): LKey) -> Vec<LKey> {
        let side = self.held.book(level).side() as i32;
        let first = (tile.tx * side, tile.ty * side);
        let base = self.held.book(FineLevel::L1);
        let tiles = base.tiles_of_cells(tile.face, level.rung(), first, side);
        tiles
            .into_iter()
            .map(|tile| (FineLevel::L1, tile))
            .collect()
    }

    /// Whether something treads on a tile: a place names it, or it stands in for one that a place names.
    fn is_trodden(&self, key: LKey) -> bool {
        self.places.naming(name_of(key)).next().is_some() | self.stands_in.contains_key(&key)
    }

    /// ★ SOMEBODY NEEDS A TILE from now on: a place that opened, a parked child, or a finer tile that is away.
    fn want(&mut self, key: LKey) {
        let (here, ask) = (None, Ask::Seek);
        let want = self.wants.get(&key).copied();
        self.put(key, Some(want.unwrap_or(Want { here, ask })));
    }

    /// What the book does for a wanted tile is another thing from now on.
    fn asks(&mut self, key: LKey, ask: Ask) {
        if let Some(want) = self.wants.get(&key).copied() {
            self.put(key, Some(Want { ask, ..want }));
        }
    }

    /// ★ WHO NEEDED A TILE DOES NOT ANY MORE: it leaves the memory where nobody else does, and what nobody was told of it is news then ([`Want::unsaid`]).
    fn let_go(&mut self, key: LKey) {
        if self.kept.contains(&key) | self.is_trodden(key) {
            self.settles(key);
            return;
        }
        let Some(want) = self.wants.get(&key).copied() else {
            return;
        };
        self.put(key, None);
        if want.here.is_some() {
            self.held.leaves(key);
        }
        if let Some(word) = want.unsaid() {
            self.changed.insert(key, word);
        }
    }

    /// A floor is read in the place of `name`: it is used now, and where it opens its tiles are wanted.
    fn treads(&mut self, rules: &PlaceRules, name: PlaceName) {
        if self.places.touch(PlaceId(name.id()), self.now) {
            return;
        }
        let place = Arc::new(place_of(rules, name));
        let keys: Vec<LKey> = place.tiles.iter().copied().filter_map(key_of).collect();
        self.places.open(place, self.now);
        for key in keys {
            self.want(key);
        }
    }

    /// ★ How far the rivers of the ground in an open place read a bank, metres: the tiles that it names, and the coarser ones that stand in for them
    /// (rule (w)); nought where none reads farther than each river may.
    fn far_bank_m(&self, id: PlaceId) -> f64 {
        if !self.held.has_far_banks() {
            return 0.0;
        }
        let place = self.places.get(id).into_iter();
        let named = place.flat_map(|place| place.tiles.iter().copied().filter_map(key_of));
        let far_m = named.map(|key| {
            let is_away = self.away.contains(&key);
            let under = is_away.then(|| self.bases(key));
            let tiles = under.into_iter().flatten().chain([key]);
            tiles
                .map(|key| self.held.far_bank_m(key))
                .max()
                .unwrap_or(0)
        });
        far_m.max().unwrap_or(0) as f64
    }

    /// The next tile that waits for a step ([`PARKED_TURN`]).
    fn next_of(&mut self, step: usize) -> Option<LKey> {
        let is_parked = self.turns[step] % PARKED_TURN == PARKED_TURN - 1;
        let first = if is_parked { PARKED } else { TRODDEN };
        for queue in [first, 1 - first] {
            while let Some(key) = self.queues[step][queue].pop_front() {
                let want = self.wants.get(&key);
                if want.is_some_and(|want| want.ask.step() == Some(step)) {
                    self.turns[step] += 1;
                    return Some(key);
                }
            }
        }
        None
    }

    /// ★ Whether the realm has a tile: then it waits for a loader, and else the work makes it; or the disk is asked, and the next tick asks again.
    fn looks(&mut self, key: LKey, records: &mut dyn Records) {
        let ask = match records.stands(key) {
            Said::Here(()) => Ask::Load,
            Said::Gone => Ask::Lacks,
            Said::Asked => Ask::Asked,
        };
        self.asks(key, ask);
    }

    /// A wanted tile goes to a loader: where its record is, and its word where the work made it now.
    fn load(&mut self, decoder: &Decoder, key: LKey, (source, made): (Source, Option<u64>)) {
        self.ticket += 1;
        self.loading += 1;
        let ticket = self.ticket;
        self.asks(key, Ask::With { ticket, made });
        match &mut self.loader {
            Loader::Threads { jobs, .. } => {
                let _ = jobs.send((key, ticket, source));
            }
            Loader::Inline { done } => {
                let loaded = decoder.loads(key, &source);
                done.extend(loaded.map(|loaded| (key, ticket, loaded)));
            }
        }
    }

    /// What the loaders made joins the books. Returns the tiles whose record does not read or does not decode: they lack.
    fn land(&mut self) -> Vec<LKey> {
        let done: Vec<(LKey, u64, Loaded)> = match &mut self.loader {
            Loader::Threads { done, .. } => done.try_iter().collect(),
            Loader::Inline { done } => std::mem::take(done),
        };
        let mut torn = Vec::new();
        self.loading -= done.len();
        for (key, given, loaded) in done {
            let ground = loaded.expect("the realm's store reads");
            // (Let go meanwhile, taken back, or made again: this ground is not asked for any more.)
            let want = self.wants.get(&key).copied();
            let is_newest =
                |want: &Want| matches!(want.ask, Ask::With { ticket, .. } if ticket == given);
            let Some(want) = want.filter(is_newest) else {
                continue;
            };
            let Some(ground) = ground else {
                torn.push(key);
                self.asks(key, Ask::Lacks);
                continue;
            };
            let word = ground.word;
            self.held.lands(key, ground);
            let (here, ask) = (Some(word), Ask::Rest);
            self.put(key, Some(Want { here, ask }));
            // (The same record again is no other ground.)
            if want.here != here {
                self.changed.insert(key, word);
            }
        }
        torn
    }

    /// ★ WHAT MUST HOLD BETWEEN TWO CALLS (the tests' own check), each worked out from nothing: a tile is wanted exactly where a place names it, a parked
    /// child keeps it, or it stands in for one that is away; what follows from the wants is what [`State::settles`] says; each tile that waits for a step
    /// stands in a queue of it, in the first one where something treads on it, so its wait has an end; each tile with a loader is counted; and a
    /// tile is here exactly where its book holds it.
    #[cfg(test)]
    fn assert_exact(&self) {
        let all = |is: &dyn Fn(Want) -> bool| -> BTreeSet<LKey> {
            let some = self.wants.iter().filter(|(_, want)| is(**want));
            some.map(|(key, _)| *key).collect()
        };
        let named = self.places.iter().flat_map(|place| &place.tiles);
        let named: BTreeSet<LKey> = named.copied().filter_map(key_of).collect();
        let away = all(&Want::is_away);
        let away = away.intersection(&named).copied();
        let away: BTreeSet<LKey> = away.filter(|(level, _)| *level == FineLevel::L2).collect();
        let mut stands_in = BTreeMap::<LKey, BTreeSet<LKey>>::new();
        for finer in &away {
            for base in self.bases(*finer) {
                stands_in.entry(base).or_default().insert(*finer);
            }
        }
        assert_eq!((&self.away, &self.stands_in), (&away, &stands_in));
        let trodden: BTreeSet<LKey> = stands_in.keys().chain(&named).copied().collect();
        let needed: BTreeSet<LKey> = trodden.union(&self.kept).copied().collect();
        assert_eq!(all(&|_| true), needed);
        assert_eq!(*self.held.coming(), all(&Want::comes));
        assert_eq!(*self.held.never(), all(&Want::is_never));
        assert_eq!(self.asked, all(&|want| want.ask == Ask::Asked));
        for (queues, step) in self.queues.iter().zip([LOOK, LOAD]) {
            for key in all(&|want| want.ask.step() == Some(step)) {
                let is_in = |queue: usize| queues[queue].contains(&key);
                let stands = is_in(TRODDEN) | (is_in(PARKED) & !trodden.contains(&key));
                assert!(stands, "{key:?} has a turn at step {step}");
            }
        }
        assert!(all(&|want| matches!(want.ask, Ask::With { .. })).len() <= self.loading);
        let lacks = all(&|want| want.ask == Ask::Lacks).into_iter();
        let (under, others) = lacks.partition(|key| self.kept.contains(key));
        assert_eq!(self.lacks, [under, others]);
        for (key, want) in &self.wants {
            let holds = self.held.book(key.0).holds(key.1);
            assert_eq!(want.here.is_some(), holds, "{key:?}");
        }
        let held = self.held.books().each_ref().map(|book| book.len());
        assert_eq!(held[0] + held[1], all(&|want| want.here.is_some()).len());
    }
}

/// A tile joins a set, or leaves it. Whether that is a change.
fn is_in(set: &mut BTreeSet<LKey>, key: LKey, is_in: bool) -> bool {
    if is_in {
        set.insert(key)
    } else {
        set.remove(&key)
    }
}
