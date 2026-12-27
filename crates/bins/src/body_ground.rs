//! ★ THE GROUND UNDER THE REALM'S OWN BODIES (F8-15d, ruling PH83; the step 1 plan's §3.122): the finished tiles that a
//! body stands on, walks on or falls toward, held for the bodies and not for who looks.
//!
//! WHY. The realm stepped its hulls, walkers and loose things on the tiles that the provider held for its viewers. So
//! the ground under a body hung on the last player who looked there: when that player flew away, the fine tile left the
//! memory, the ground said "changed", and the crates that rested on it moved to the coarser ground (READ in the code,
//! NOT RUN).
//!
//! WHICH TILES. The ones within 2 km of a place where the realm reads a floor (`PlaceRules::tread`; the law's step says
//! where, the stand and a walker's wait too), for some seconds after the last read; and the ones under a parked child,
//! as long as it is parked ([`BodyGround::keep`]). A crate at rest holds nothing: it reads no floor, and it knows the
//! word of the ground that it rests on.
//!
//! HOW A TILE COMES. The provider's tick asks for each wanted tile whether the realm has it, reads a few records from
//! the store ([`BodyGround::serve`]), a thread of this book's own decodes them, and the tile joins at a later tick; so
//! a walker's ground never waits for a solve of a far valley. The ground that something treads on goes before the
//! ground under the parked children. A tile that the store lacks is work for the provider ([`BodyGround::lacking`]),
//! with or without a viewer: the ground under a parked child before the far copies that a view reads, the ground under
//! a moving body after them. A tile keeps its heights and its rivers' channels alone, a third of what a finished tile
//! holds.
//!
//! ★ WHICH GROUND IS ON ITS WAY (rule W). A tile that a body needs is here, or it is on its way (it is looked for, or
//! its record waits for its turn, or it is with the thread), or the store lacks it, or it can never be made. A body
//! whose finest ground is on its way waits for it, two ticks as a rule ([`vd_sim::stub::stand::Ground::read`]); nobody
//! waits for a ground that must be made, so the question whether the realm has a tile goes before every read.
//!
//! WHAT IS A CHANGE. A tile that came or was made again, with its word ([`word_of`]); and one that can never be made,
//! with the word nought: the coarser ground is the final one there, and who waits for a final ground hears it. A tile
//! that leaves the memory is none: the ground did not change.
//!
//! **Example.** A hundred crates rest on a landing field, and the last pilot leaves. Some seconds later the field's
//! tiles leave this book, and the crates rest on, each at its place. A walker lands there an hour later: the tiles are
//! read back, their words are the ones that the crates know, and no crate moves.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use vd_core::TickId;
use vd_core::ground_place::{PlaceId, Places};
use vd_sim::stub::fine_ship::GroundWork;
use vd_terrain::BodyDefinition;
use vd_terrain::fine::channel::ChannelTile;
use vd_terrain::fine::level::{FineLevel, LevelGeom};
use vd_terrain::fine::place::PlaceRules;
use vd_terrain::fine::points::Level;
use vd_terrain::fine::read::{FineBook, channels_of};
use vd_terrain::fine::river_list::ListLink;
use vd_terrain::fine::tile::{decode_river_list, decode_water_levels};
use vd_terrain::macro_lattice::MacroLattice;

use crate::fine_source::LKey;

/// How many tiles a tick asks the realm for, whether it has them: about 0.2 ms at most (RUN: 3 us a look). So nine
/// hundred tiles that a crowd begins to need in one tick have their answers after some fifteen ticks.
const LOOKS_PER_TICK: usize = 64;

/// How many records a tick reads from the store for the bodies: about 3 ms at most (RUN: 0.35 ms a finished record
/// of 420 KB).
const READS_PER_TICK: usize = 8;

/// How many records may be with the thread that decodes: two ticks' reads, so the thread is never idle while there is
/// something to read, and a tile that something treads on waits for few others.
const LOADS_AT_ONCE: usize = 2 * READS_PER_TICK;

/// How long a place is held after the last floor that was read in it, ticks of the realm's own steps (a pause does not
/// count): ten seconds at 20 Hz, four at 50, so a walker who stops for a moment, or jumps, keeps the ground under it.
const PLACE_KEPT_TICKS: u64 = 200;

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
    /// Whether the realm has its record is asked at a coming tick.
    Seek,
    /// The realm has its record, which is read at a coming tick.
    Read,
    /// Its record is with the loader, under this ticket: the newest record of a tile lands, an older one does not.
    Load(u64),
    /// The store lacks it: it is work for the provider.
    Lacks,
    /// The work can never make it: the coarser ground is the final one there.
    Never,
    /// This run holds the solves (`VD_FINE_SOLVES=held`): the ground comes in another run, so nothing is final there
    /// (ruling PH24).
    NotNow,
}

/// A tile that a body needs.
#[derive(Clone, Copy, Debug)]
struct Want {
    /// The word of its ground in the book, once it is here.
    here: Option<u64>,
    ask: Ask,
}

impl Want {
    /// ★ WHETHER ITS GROUND IS ON ITS WAY (rule W): it is not here, and its record is looked for, waits for its turn,
    /// or is with the loader.
    fn comes(self) -> bool {
        self.here.is_none() & matches!(self.ask, Ask::Seek | Ask::Read | Ask::Load(_))
    }

    /// Whether its ground can never be here.
    fn is_never(self) -> bool {
        self.here.is_none() & (self.ask == Ask::Never)
    }
}

/// ★ THE REALM'S RECORDS, as the book asks for them: the provider's tick answers.
pub trait Records {
    /// Whether the realm has a tile's finished record.
    fn stands(&mut self, key: LKey) -> bool;
    /// The record, where it reads.
    fn whole(&mut self, key: LKey) -> Option<Arc<[u8]>>;
}

/// ★ THE BODIES' GROUND AT ONE INSTANT, as a floor reads it: nothing is copied, and what stands and what comes are read
/// together.
#[derive(Clone, Debug)]
pub struct Held {
    /// The 128 m book and the 16 m book.
    pub books: [Arc<FineBook>; 2],
    /// ★ The tiles that a body needs and that are on their way from the realm's own store.
    pub coming: Arc<BTreeSet<LKey>>,
    /// The tiles that a body needs and that can never be made.
    pub never: Arc<BTreeSet<LKey>>,
}

/// A tile joins a shared set, or leaves it. (The set is copied for a change alone, and only where somebody reads it at
/// that moment.)
fn sets_member(set: &mut Arc<BTreeSet<LKey>>, key: LKey, is_in: bool) {
    if set.contains(&key) == is_in {
        return;
    }
    let set = Arc::make_mut(set);
    if is_in {
        set.insert(key);
    } else {
        set.remove(&key);
    }
}

/// The two queues of a step: the tiles that something treads on, and those under the parked children.
const TRODDEN: usize = 0;
const PARKED: usize = 1;

/// The tiles that wait for one step, by [`TRODDEN`] and [`PARKED`], the first to serve first. A tile can stand here
/// twice, or have been let go: its want decides.
type Queues = [VecDeque<LKey>; 2];

/// Which queue the `n`-th step of `most` in a tick serves first: what something treads on goes first, but for the last
/// step, so neither waits for ever.
fn first_of(n: usize, most: usize) -> usize {
    if n < most { TRODDEN } else { PARKED }
}

/// A record that goes to the loader, with its ticket.
type Load = (LKey, u64, Arc<[u8]>);

/// What comes back from the loader.
type Loaded = (LKey, u64, Option<Ground>);

/// What the loader made of a record: the tile's heights by level, its rivers and their channels, and its word; `None`
/// where the record does not decode.
pub(crate) type Ground = (Vec<Vec<i32>>, Vec<ListLink>, Option<ChannelTile>, u64);

/// The numbers that a record is decoded by, each level's: its geometry and its points' rule.
pub(crate) type Levels = [(LevelGeom, Option<Level>); 2];

/// What makes the ground of a record: [`load`], or a test's own.
pub(crate) type Decode = fn(&Levels, LKey, &[u8]) -> Option<Ground>;

/// ★ WHAT DECODES THE RECORDS, the same on any thread.
struct Decoder {
    levels: Levels,
    decode: Decode,
}

impl Decoder {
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

/// Who decodes: a thread of the book's own, or the tick itself (a rig with no threads).
enum Loader {
    Thread {
        jobs: crossbeam_channel::Sender<Load>,
        done: crossbeam_channel::Receiver<Loaded>,
    },
    Inline {
        decoder: Box<Decoder>,
        done: Vec<Loaded>,
    },
}

/// ★ A LOADER THAT A TEST PLAYS ([`BodyGround::plays_the_loader`]): each record waits until the test decodes it.
#[cfg(test)]
pub(crate) struct PlayedLoader {
    decoder: Box<Decoder>,
    jobs: crossbeam_channel::Receiver<Load>,
    done: crossbeam_channel::Sender<Loaded>,
}

#[cfg(test)]
impl PlayedLoader {
    /// How many records wait.
    pub(crate) fn waiting(&self) -> usize {
        self.jobs.len()
    }

    /// The records that wait longest are decoded, at most `most`.
    pub(crate) fn decodes(&self, most: usize) {
        for (key, ticket, record) in self.jobs.try_iter().take(most) {
            let ground = self.decoder.ground(key, &record);
            let sent = self.done.send((key, ticket, ground));
            sent.expect("the book listens");
        }
    }
}

struct State {
    loader: Loader,
    /// The last ticket of the loader, and how many records are with it.
    ticket: u64,
    loading: usize,
    /// The bodies' own count of the ticks in which the realm stepped them.
    now: TickId,
    /// The places that a floor was read in lately.
    places: Places,
    /// The tiles under the parked children.
    kept: BTreeSet<LKey>,
    /// Every tile that a body needs; changed by [`State::put`] alone, and the two sets of `held` with it.
    wants: BTreeMap<LKey, Want>,
    /// The tiles to ask the realm for, and the ones that it has and that wait to be read.
    seek: Queues,
    read: Queues,
    /// The tiles that the store lacks: those under the parked children, and the others.
    lacks: [BTreeSet<LKey>; 2],
    held: Held,
    /// Each tile that came or was made again since the realm last asked, with its word; and each one that can never be
    /// made, with nought.
    changed: BTreeMap<LKey, u64>,
}

/// ★ THE BODIES' GROUND (see the module's head): the realm's ground reads it, the provider's tick serves it.
pub struct BodyGround {
    rules: PlaceRules,
    state: Mutex<State>,
}

/// A book's slot in [`State::books`].
fn slot(level: FineLevel) -> usize {
    match level {
        FineLevel::L1 => 0,
        FineLevel::L2 => 1,
    }
}

/// ★ A RECORD DECODED FOR THE BODIES, the same on any thread: its heights, its rivers with their channels, its word.
pub(crate) fn load(levels: &Levels, (level, tile): LKey, record: &[u8]) -> Option<Ground> {
    let (geom, points) = &levels[slot(level)];
    let (ts, water) = decode_water_levels(record, level)?;
    let links = decode_river_list(record).filter(|_| ts == geom.ts)?;
    let channels = channels_of(points.as_ref(), *geom, tile, &links);
    Some((water.heights, links, channels, word_of(record)))
}

impl BodyGround {
    /// The ground of `body`'s bodies, held by `rules`; with a thread of its own where `threaded` says so. `None` where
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
        let decoder = Box::new(Decoder { levels, decode });
        let loader = if threaded {
            let (jobs, job_rx) = crossbeam_channel::unbounded::<Load>();
            let (tx, done) = crossbeam_channel::unbounded();
            std::thread::Builder::new()
                .name("body-ground".to_owned())
                .spawn(move || {
                    // (The book dropped, the shard shut down: the channel closes and the thread ends.)
                    for (key, ticket, record) in job_rx.iter() {
                        let ground = decoder.ground(key, &record);
                        if tx.send((key, ticket, ground)).is_err() {
                            break;
                        }
                    }
                })
                .expect("the bodies' loader spawns");
            Loader::Thread { jobs, done }
        } else {
            Loader::Inline {
                decoder,
                done: Vec::new(),
            }
        };
        Some(BodyGround {
            rules,
            state: Mutex::new(State {
                loader,
                ticket: 0,
                loading: 0,
                now: TickId(0),
                places: Places::default(),
                kept: BTreeSet::new(),
                wants: BTreeMap::new(),
                seek: Default::default(),
                read: Default::default(),
                lacks: Default::default(),
                held: Held {
                    books: books.map(Arc::new),
                    coming: Arc::default(),
                    never: Arc::default(),
                },
                changed: BTreeMap::new(),
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// ★ A FLOOR IS READ AT `at` (the realm's own frame, metres) for a body that reaches `own_m` from there: the ground
    /// round it is held from now on.
    pub fn tread(&self, at: [f64; 3], own_m: f64) {
        let radial_m = (at[0] * at[0] + at[1] * at[1] + at[2] * at[2]).sqrt();
        let names = self.rules.tread(at, radial_m, own_m);
        if names.is_empty() {
            return;
        }
        let mut state = self.lock();
        let now = state.now;
        for name in names {
            let id = PlaceId(name.id());
            if state.places.touch(id, now) {
                continue;
            }
            let place = Arc::new(crate::fine_source::place_of(&self.rules, name));
            for key in place
                .tiles
                .iter()
                .copied()
                .filter_map(crate::fine_source::key_of)
            {
                state.want(key, TRODDEN);
            }
            state.places.open(place, now);
        }
    }

    /// ★ THE GROUND UNDER THE PARKED CHILDREN: `tiles` replace the ones that were kept before.
    pub fn keep(&self, tiles: BTreeSet<LKey>) {
        let mut state = self.lock();
        for key in &tiles {
            state.want(*key, PARKED);
        }
        let before = std::mem::replace(&mut state.kept, tiles);
        let changed: Vec<LKey> = before.symmetric_difference(&state.kept).copied().collect();
        for key in changed {
            let state = &mut *state;
            if state.lacks.iter_mut().any(|lacks| lacks.remove(&key)) {
                state.lack(key);
            }
            state.let_go(key);
        }
    }

    /// The ground as it stands now, and what is on its way (three pointers: no tile is copied).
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

    /// ★ ONE TICK, called by the provider's own: what the loader decoded joins the books, the wanted tiles are looked
    /// for, some records are read for the loader, and now and then the places that nobody trod on are let go. Returns
    /// the tiles whose record does not decode.
    ///
    /// ★ EACH TILE GETS ITS ANSWER BEFORE ANY RECORD IS READ: a body waits for no ground that must be made, however
    /// many records of a crowd wait for the loader. (One look and one read were one step in the first form of rule W:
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
        for n in 1..=LOOKS_PER_TICK {
            let first = first_of(n, LOOKS_PER_TICK);
            let Some(key) = next_of(&mut state.seek, &state.wants, first, Ask::Seek) else {
                break;
            };
            if records.stands(key) {
                state.waits_for(key, Ask::Read);
            } else {
                state.lack(key);
            }
        }
        for n in 1..=READS_PER_TICK {
            if state.loading >= LOADS_AT_ONCE {
                break;
            }
            let first = first_of(n, READS_PER_TICK);
            let Some(key) = next_of(&mut state.read, &state.wants, first, Ask::Read) else {
                break;
            };
            match records.whole(key) {
                Some(record) => state.load(key, record),
                None => state.lack(key),
            }
        }
        // The places that nobody trod on lately close, and with them the tiles that nobody needs any more. (Such a
        // place names a few tiles, so the look alone is shared out.)
        let mut names = usize::MAX;
        let share = (SWEEP_TURNS, &mut names);
        for tile in state.places.sweep(state.now, PLACE_KEPT_TICKS, share) {
            if let Some(key) = crate::fine_source::key_of(tile) {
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
        let mut state = self.lock();
        for lacks in &mut state.lacks {
            lacks.remove(&key);
        }
        state.waits_for(key, Ask::Seek);
    }

    /// The first tile under a parked child, if any: where the realm's idle work begins when nobody looks.
    #[must_use]
    pub fn first_kept(&self) -> Option<LKey> {
        self.lock().kept.first().copied()
    }

    /// ★ A TILE WAS MADE, or made again: a wanted one goes to the loader and takes the older one's place when it lands.
    /// One that nobody wants is news all the same: a crate can rest on the coarser ground there, and it wakes.
    pub fn made(&self, key: LKey, word: u64, record: &Arc<[u8]>) {
        let mut state = self.lock();
        if state.wants.contains_key(&key) {
            state.load(key, Arc::clone(record));
        } else {
            state.changed.insert(key, word);
        }
    }

    /// The realm took a tile's record back: the bodies stand on the ground that they have until another one is made.
    pub fn lost(&self, key: LKey) {
        let mut state = self.lock();
        if state.wants.contains_key(&key) {
            state.lack(key);
        }
    }

    /// ★ THE WORK CANNOT MAKE A TILE: never (`for_good`), and then the coarser ground is the final one there and the
    /// realm hears it, so a hull that waits at its berth is stood on it; or not in this run, which holds the solves,
    /// and then the hull waits for a run that makes it (ruling PH24).
    pub fn refused(&self, key: LKey, for_good: bool) {
        let mut state = self.lock();
        for lacks in &mut state.lacks {
            lacks.remove(&key);
        }
        if let Some(want) = state.wants.get(&key).copied() {
            let ask = if for_good { Ask::Never } else { Ask::NotNow };
            let want = Want { ask, ..want };
            state.put(key, Some(want));
            if want.is_never() {
                state.changed.insert(key, 0);
            }
        }
    }

    /// ★ From now on a test plays the loader of a book with no thread of its own.
    #[cfg(test)]
    pub(crate) fn plays_the_loader(&self) -> PlayedLoader {
        let (jobs, played_jobs) = crossbeam_channel::unbounded();
        let (played_done, done) = crossbeam_channel::unbounded();
        let mut state = self.lock();
        let before = std::mem::replace(&mut state.loader, Loader::Thread { jobs, done });
        let Loader::Inline { decoder, .. } = before else {
            panic!("a book with a thread plays its own loader");
        };
        PlayedLoader {
            decoder,
            jobs: played_jobs,
            done: played_done,
        }
    }

    /// ★ The tests' own check of the book ([`State::assert_exact`]).
    #[cfg(test)]
    pub(crate) fn checks(&self) {
        self.lock().assert_exact();
    }

    /// How many tiles the book holds, and their bytes (a reading).
    #[must_use]
    pub fn held(&self) -> (usize, usize) {
        let held = self.now().books.map(|book| book.held());
        (held[0].0 + held[1].0, held[0].1 + held[1].1)
    }
}

/// The next tile that waits for the step `ask`, from the queue `first`, else from the other one.
fn next_of(
    queues: &mut Queues,
    wants: &BTreeMap<LKey, Want>,
    first: usize,
    ask: Ask,
) -> Option<LKey> {
    for queue in [first, 1 - first] {
        while let Some(key) = queues[queue].pop_front() {
            if wants.get(&key).is_some_and(|want| want.ask == ask) {
                return Some(key);
            }
        }
    }
    None
}

impl State {
    /// ★ A TILE'S WANT CHANGES IN THIS ONE PLACE, and with it the tiles on their way and those that never come: a want
    /// that began, changed or (`None`) ended.
    fn put(&mut self, key: LKey, want: Option<Want>) {
        let (comes, never) = (
            want.is_some_and(Want::comes),
            want.is_some_and(Want::is_never),
        );
        sets_member(&mut self.held.coming, key, comes);
        sets_member(&mut self.held.never, key, never);
        match want {
            Some(want) => self.wants.insert(key, want),
            None => self.wants.remove(&key),
        };
    }

    /// A body needs a tile: it is looked for in `queue`, unless it is here or on its way there.
    fn want(&mut self, key: LKey, queue: usize) {
        let want = self.wants.get(&key).copied();
        if want.is_none() {
            let (here, ask) = (None, Ask::Seek);
            self.put(key, Some(Want { here, ask }));
        }
        // (One that waits in the other queue stands in this one too: the first look, or the first read, serves both.)
        match want.map_or(Ask::Seek, |want| want.ask) {
            Ask::Seek => self.seek[queue].push_back(key),
            Ask::Read => self.read[queue].push_back(key),
            Ask::Rest | Ask::Load(_) | Ask::Lacks | Ask::Never | Ask::NotNow => {}
        }
    }

    /// A wanted tile waits for its look, or for its read: with what something treads on where something treads on it,
    /// else with the ground under the parked children.
    fn waits_for(&mut self, key: LKey, ask: Ask) {
        let Some(want) = self.wants.get(&key).copied() else {
            return;
        };
        self.put(key, Some(Want { ask, ..want }));
        let queues = if ask == Ask::Read {
            &mut self.read
        } else {
            &mut self.seek
        };
        let name = crate::fine_source::name_of(key);
        let is_trodden = self.places.naming(name).next().is_some();
        let queue = if is_trodden { TRODDEN } else { PARKED };
        queues[queue].push_back(key);
    }

    /// A tile's record goes to the loader.
    fn load(&mut self, key: LKey, record: Arc<[u8]>) {
        let Some(want) = self.wants.get(&key).copied() else {
            return;
        };
        self.ticket += 1;
        self.loading += 1;
        let ask = Ask::Load(self.ticket);
        self.put(key, Some(Want { ask, ..want }));
        for lacks in &mut self.lacks {
            lacks.remove(&key);
        }
        match &mut self.loader {
            Loader::Thread { jobs, .. } => {
                let _ = jobs.send((key, self.ticket, record));
            }
            Loader::Inline { decoder, done } => {
                let ground = decoder.ground(key, &record);
                done.push((key, self.ticket, ground));
            }
        }
    }

    /// The store lacks a tile that a body needs.
    fn lack(&mut self, key: LKey) {
        if let Some(want) = self.wants.get(&key).copied() {
            let ask = Ask::Lacks;
            self.put(key, Some(Want { ask, ..want }));
            self.lacks[usize::from(!self.kept.contains(&key))].insert(key);
        }
    }

    /// What the loader decoded joins the books. Returns the tiles whose record does not decode: they lack.
    fn land(&mut self) -> Vec<LKey> {
        let done: Vec<Loaded> = match &mut self.loader {
            Loader::Thread { done, .. } => done.try_iter().collect(),
            Loader::Inline { done, .. } => std::mem::take(done),
        };
        let mut torn = Vec::new();
        self.loading -= done.len();
        for (key, ticket, ground) in done {
            // (Let go meanwhile, taken back, or made again: this ground is not asked for any more.)
            let want = self.wants.get(&key).copied();
            let Some(want) = want.filter(|want| want.ask == Ask::Load(ticket)) else {
                continue;
            };
            let Some((heights, links, channels, word)) = ground else {
                torn.push(key);
                self.lack(key);
                continue;
            };
            let (here, ask) = (Some(word), Ask::Rest);
            self.put(key, Some(Want { here, ask }));
            let (level, tile) = key;
            let book = Arc::make_mut(&mut self.held.books[slot(level)]);
            book.remove(tile);
            book.insert_from(tile, 0, heights);
            book.insert_rivers_built(tile, links, channels);
            // (The same record again is no other ground.)
            if want.here != here {
                self.changed.insert(key, word);
            }
        }
        torn
    }

    /// ★ WHAT MUST HOLD BETWEEN TWO CALLS (the tests' own check): the tiles on their way, and those that never come,
    /// are the ones that the wants say; each tile that waits for its look or for its read stands in a queue, so its
    /// wait has an end; each record with the loader is counted; what lacks is what the wants say; and a tile is here
    /// exactly where its book holds it.
    #[cfg(test)]
    fn assert_exact(&self) {
        let all = |is: &dyn Fn(Want) -> bool| -> BTreeSet<LKey> {
            let some = self.wants.iter().filter(|(_, want)| is(**want));
            some.map(|(key, _)| *key).collect()
        };
        assert_eq!(*self.held.coming, all(&Want::comes));
        assert_eq!(*self.held.never, all(&Want::is_never));
        for (queues, ask) in [(&self.seek, Ask::Seek), (&self.read, Ask::Read)] {
            let queued: BTreeSet<LKey> = queues.iter().flatten().copied().collect();
            let waits = all(&|want| want.ask == ask);
            assert_eq!(waits.difference(&queued).count(), 0, "{ask:?} has a turn");
        }
        assert!(all(&|want| matches!(want.ask, Ask::Load(_))).len() <= self.loading);
        let lacks: BTreeSet<LKey> = self.lacks.iter().flatten().copied().collect();
        assert_eq!(lacks, all(&|want| want.ask == Ask::Lacks));
        for (key, want) in &self.wants {
            let holds = self.held.books[slot(key.0)].holds(key.1);
            assert_eq!(want.here.is_some(), holds, "{key:?}");
        }
    }

    /// A tile leaves the memory where neither a parked child nor a place needs it.
    fn let_go(&mut self, key: LKey) {
        let name = crate::fine_source::name_of(key);
        if self.kept.contains(&key) | self.places.naming(name).next().is_some() {
            return;
        }
        self.put(key, None);
        for lacks in &mut self.lacks {
            lacks.remove(&key);
        }
        let (level, tile) = key;
        if self.held.books[slot(level)].holds(tile) {
            Arc::make_mut(&mut self.held.books[slot(level)]).remove(tile);
        }
    }
}
