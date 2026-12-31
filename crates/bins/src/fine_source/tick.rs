//! ★ THE PROVIDER'S TICK (F8-15d, ruling PH83; the step 1 plan's §3.122): what the workers made lands in the store, and
//! the next work begins; and the records of the places that the views read go out of the store.
//!
//! WHY IT WAS WRITTEN AGAIN. The provider was given every tile that every view reads, at each tick, and worked out its
//! reasons, its windows and what to keep from all of them: RUN 0.9 ms a tick for one player who stands still, 20.6 ms
//! for ten in ten places and 363 ms for a hundred (a tick is 50 ms); and it held each of those tiles in the memory. The
//! ship knows what lacks now (its census of the open places), so the provider is given a short window of it
//! ([`GroundWork`]) and holds the tiles that a solve reads, while it reads them.
//!
//! THE REASONS OF A TICK, in their order ([`Pass::reasons`]):
//! 1. the window's tiles that a view reads WHOLE;
//! 2. the ground under the parked children ([`crate::body_ground`]), with or without a viewer;
//! 3. the window's plants, each with the 16 m tiles two rings round it;
//! 4. and only where none of those waits (ruling B92): the coarse copies that a view reads, the ground under a moving
//!    body, the far lakes' tiles (B116) and the advance calculation (B215), the last three on a share of the threads
//!    while anybody looks.
//!
//! HOW A TILE IS MADE ([`Pass::make`]). Its record stands, or its nine raw tiles are asked for, and it is finished from
//! them. A raw tile is held, or read back, or solved: a 128 m one when the lakes of its domain have their levels
//! (B115), a 16 m one when the nine finished 128 m tiles that its water crosses are in the book ([`Pass::hold`]). What
//! a solve can never give is refused for the life of this provider, and so is everything that needs it.
//!
//! ★ THE BODY'S CLIMATE COMES FIRST ([`Ctx::climate`]). A new build can compute it again over a stored world (about
//! eight minutes on the home planet). Until it is known nothing is solved, no 128 m tile is finished (its far words are
//! made with it) and no plants are made; what lacks waits, and what the store holds goes out as ever.
//!
//! ★ WHAT THE SHELF DOES NOT KNOW IT ASKS FOR (F8-17a, §3.127, rule (b)): a thread reads the disk, and a later tick knows
//! ([`Said::Asked`]). What waits for such an answer begins no work, and the ship hears it as news. What goes out is taken from what is at hand ([`FineTiles::read`]), and
//! what goes out next is asked for ahead ([`FineTiles::ahead`]; rule (v)).
//!
//! ★ CORRECTED WITH IT:
//! - a 16 m tile at the edge of its 128 m tile reads the solves of the next one, whose own nine reach one tile further;
//!   the solve waited for the nine of the tile asked for alone, and could read a hole there;
//! - when a lake reopened, a record that only the store held kept the lake's old level for ever ([`Pass::reopen`]);
//! - a stored record that did not decode was refused for ever; it is made again now.
//!
//! **Example.** A thousand pilots stand round the spaceport's landing field, and all their ground is in the store: the
//! windows are empty, and a tick looks at nothing. One of them takes off for a valley that nobody ever saw: the window
//! holds the seven nearest tiles of the valley, the workers solve them, and each goes to its viewers in the tick that
//! it lands in.

use vd_core::ground_place::GroundTile;
use vd_sim::stub::fine_ship::{Cargo, GroundWork, Kind, Opened, RecordName, Stored, ViewPlaces};
use vd_wire::session_flow::ArtifactView;

use super::reader::Turn;
use super::shelf::{GroundCargo, How, PlantsCargo};
use super::*;
use crate::body_ground::Source;

/// How a tile that a tick asks for stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    /// It is here.
    Stands,
    /// It is on its way: a job runs, or a thread is waited for.
    Waits,
    /// No work can make it.
    Never,
}

/// Which record of a tile a reason asks for.
#[derive(Clone, Copy, Debug)]
struct Wants {
    /// The finest mean level that it is read at: from [`FAR_FIRST_LEVEL`] up a 128 m tile's far copies are enough.
    need: u8,
    /// Whether a record of an older form, which owes the run-on fold, is made again (the advance, ruling B377).
    anew: bool,
}

impl Wants {
    /// A tile read whole.
    const WHOLE: Wants = Wants {
        need: 0,
        anew: false,
    };

    /// What the advance keeps of a tile (B215 step 2).
    const COPIES_ANEW: Wants = Wants {
        need: FAR_FIRST_LEVEL as u8,
        anew: true,
    };
}

/// ★ ONE TICK OF THE WORK.
struct Pass<'a, 's> {
    work: &'a FineWork,
    state: &'a mut State,
    store: Option<&'a mut (dyn Store + 's)>,
    asked: &'a GroundWork<'a>,
    /// The finished tiles whose levels a solve or a plants record reads, each as it stands: they stay in the books.
    held: BTreeMap<LKey, Made>,
    /// The raw tiles that this tick's tiles are finished from, each as it stands: they stay in the memory.
    raws: BTreeMap<LKey, Made>,
    /// Whose turn the questions are that the reasons of now ask the disk.
    turn: Turn,
    /// A lake reopened: what stood before in this pass can be gone, so no job begins in the rest of it.
    ends: bool,
    /// The records of which something changed.
    news: BTreeSet<RecordName>,
    /// How many tiles the reasons asked for, and how many of them wait.
    asks: u64,
    waits: u64,
}

impl FineTiles for FineWork {
    /// ★ BY DISTANCE ALONE (rulings B86 item 3 and B87), over the TRUE ground under the view, which this realm holds:
    /// the tiles that the client's own ladder reads, and no more to solve. The gateway, which reads no ground, names
    /// its places by the head's band, and each of its places holds this one ([`vd_terrain::fine::place`]).
    fn places(&self, view: &ArtifactView) -> ViewPlaces {
        let own = self.own_ground_m(view);
        let names = self.rules.fine(view.dir, view.radial_m, Some(own));
        let ground = names.iter().map(|name| (PlaceId(name.id()), name.need));
        let plants = self.rules.plants(view.dir, view.radial_m, &names);
        let plants = plants.iter().filter(|_| !self.ctx.has_no_plants());
        ViewPlaces {
            ground: ground.collect(),
            plants: plants.map(|name| PlaceId(name.id())).collect(),
        }
    }

    fn place(&self, id: PlaceId) -> Place {
        place_of(&self.rules, PlaceName::of_id(id.0))
    }

    /// A tile's nine raw solves keep every thread busy, so one tile a thread is enough; and the ground that the
    /// window's tiles are solved from is held, so a longer window would hold more of it.
    fn window(&self) -> usize {
        self.threads.max(2)
    }

    fn tick(
        &self,
        store: Option<&mut dyn Store>,
        asked: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)> {
        let mut state = self.lock();
        let mut pass = Pass {
            work: self,
            state: &mut state,
            store,
            asked,
            held: BTreeMap::new(),
            raws: BTreeMap::new(),
            turn: Turn::Views,
            ends: false,
            news: BTreeSet::new(),
            asks: 0,
            waits: 0,
        };
        pass.state.shelf.turn(pass.store.as_deref_mut());
        let found = pass.state.shelf.hears();
        pass.news.extend(found.iter().filter_map(record_of));
        for answer in Self::answers(pass.state) {
            pass.land(answer);
        }
        pass.serve_bodies();
        pass.reasons();
        pass.raws_leave();
        pass.lets_go();
        pass.lakes_are_kept();
        pass.state.shelf.commit(pass.store.as_deref_mut());
        pass.reads_the_meter();
        // (What the disk is asked for again is news when it answers.)
        let news = std::mem::take(&mut pass.news).into_iter();
        news.filter_map(|record| Some((record, pass.stands_as(record)?)))
            .collect()
    }

    fn stored(&self, store: Option<&dyn Store>, record: RecordName) -> Option<Stored> {
        self.stored_in(&mut self.lock(), store, record)
    }

    fn read(
        &self,
        store: Option<&dyn Store>,
        (tile, kind): RecordName,
        held: u8,
        to: u8,
    ) -> Opened {
        let Some(key) = key_of(tile) else {
            return Opened::Lacks;
        };
        let state = &mut *self.lock();
        let read = match kind {
            Kind::Ground => {
                let read = self.levels_of(state, store, key, (to, held));
                read.map(|(levels, cost)| {
                    let cargo = GroundCargo::new(self.realm, tile, levels);
                    (Box::new(cargo) as Box<dyn Cargo>, cost)
                })
            }
            Kind::Plants => {
                let at = self.plants_at(key.1);
                let read = state.shelf.plants(store, &at);
                read.map(|(read, cost)| {
                    let cargo = PlantsCargo::new(self.realm, tile, read);
                    (Box::new(cargo) as Box<dyn Cargo>, cost)
                })
            }
        };
        match read {
            Said::Here((cargo, cost)) => Opened::Cargo(cargo, cost),
            Said::Gone => Opened::Lacks,
            Said::Asked => Opened::NotYet,
        }
    }

    fn room_ahead(&self) -> usize {
        self.lock().shelf.room_ahead()
    }

    /// (★ The records in the order in which [`FineWork::levels_of`] takes them: the far copies where they are enough. Whether a 128 m tile has far copies is asked with the tile
    /// itself, because the ship looks for both in the same tick, and the two are one question then.)
    fn ahead(
        &self,
        store: Option<&dyn Store>,
        (tile, kind): RecordName,
        held: u8,
        to: u8,
    ) -> (usize, usize) {
        let Some(key) = key_of(tile) else {
            return (0, 0);
        };
        let shelf = &mut self.lock().shelf;
        if kind == Kind::Plants {
            let reads = shelf.comes(store, &self.plants_at(key.1), How::OUT);
            return (reads, reads);
        }
        let levels = self.levels_asked(key, (to, held));
        let copies = self.copies_do(key, levels);
        let copies = copies.then(|| (self.far_at(key), FAR_FIRST_LEVEL, How::OUT));
        let both = How::OUT.or_far(key.0 == FineLevel::L1);
        for (at, first, how) in copies.into_iter().chain([(self.at(key, true), 0, both)]) {
            let reads = shelf.comes(store, &at, how);
            if reads > 0 {
                if Self::carries_words(key, levels) {
                    shelf.comes(store, &self.words_at(key), How::OUT);
                }
                return (share_of((reads, first), levels), reads);
            }
        }
        (0, 0)
    }

    fn forget(&self, tiles: &[GroundTile]) {
        let mut state = self.lock();
        for key in tiles.iter().copied().filter_map(key_of) {
            for at in self.records_of(key) {
                state.shelf.forget(&at);
            }
        }
    }

    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        self.lock().far_parts.clone()
    }
}

/// The record that a place in the store is one of, as the ship names it; `None` for what the work alone reads.
fn record_of(at: &FineAt) -> Option<RecordName> {
    let kind = match at.form {
        FineForm::Raw => return None,
        FineForm::Finished | FineForm::Far | FineForm::FarWords => Kind::Ground,
        FineForm::Plants => Kind::Plants,
    };
    Some(((at.level, at.face, at.tx, at.ty), kind))
}

/// About how many of a record's `bytes` its levels `lo` up to `hi` have, where `first` is the finest level in it: each
/// level has a quarter of the points of the finer one. (READ OFF the home planet's 16 m tiles, 354 KB: 77, 19 and 5 % for
/// the levels 0, 1 and the rest.)
fn share_of((bytes, first): (usize, u32), (lo, hi): (u32, u32)) -> usize {
    let coarser = |level: u32| bytes.checked_shr(2 * (level - first)).unwrap_or(0);
    (coarser(lo) - coarser(hi)).max(1)
}

impl FineWork {
    /// ★ THE LOWEST AND THE HIGHEST GROUND THAT CAN STAND UNDER A VIEW, metres from the centre (2026-10-18; the macro
    /// ring's own rule, `artifact_source`): the drawn 128 m and 16 m ground stands up to the level's law off the 8 km
    /// field, and the client reads its horizon and its height over it.
    fn own_ground_m(&self, view: &ArtifactView) -> (f64, f64) {
        let ctx = &self.ctx;
        let field_m = vd_terrain::height::height_field_m(&ctx.body, &*ctx.artifact, view.dir, 0);
        let field_m = field_m.unwrap_or(view.radial_m);
        let law_m = ctx.body.fine_law_m(ctx.artifact.sea_m);
        (field_m - law_m, field_m + law_m)
    }

    /// The records of a tile that go out to the gateways.
    fn records_of(&self, key: LKey) -> Vec<FineAt> {
        let more = match key.0 {
            FineLevel::L1 => [self.far_at(key), self.words_at(key)].to_vec(),
            FineLevel::L2 => vec![self.plants_at(key.1)],
        };
        std::iter::once(self.at(key, true)).chain(more).collect()
    }

    /// What the realm has of a record now, and whether the work can never make it; `None` while the disk is asked.
    fn stored_in(
        &self,
        state: &mut State,
        store: Option<&dyn Store>,
        (tile, kind): RecordName,
    ) -> Option<Stored> {
        let (whole, copies, never) = match key_of(tile) {
            None => (None, None, true),
            Some(key @ (level, tile)) => match kind {
                Kind::Ground => (
                    Some(self.at(key, true)),
                    (level == FineLevel::L1).then(|| self.far_at(key)),
                    state.refused.contains(&(key, true)),
                ),
                Kind::Plants => {
                    let never = self.ctx.has_no_plants()
                        | (level != FineLevel::L2)
                        | state.plants_refused.contains(&tile);
                    ((!never).then(|| self.plants_at(tile)), None, never)
                }
            },
        };
        let mut finest = NONE_HELD;
        let how = How::VIEW.or_far(copies.is_some());
        for (at, level) in [(whole, 0), (copies, FAR_FIRST_LEVEL as u8)] {
            let Some(at) = at else {
                continue;
            };
            match state.shelf.look(store, &at, how) {
                Said::Here(_) => {
                    finest = level;
                    break;
                }
                Said::Gone => {}
                Said::Asked => return None,
            }
        }
        Some(Stored { finest, never })
    }

    /// The levels of a tile from `to` up to (not including) `held`, as far as it has them.
    fn levels_asked(&self, key: LKey, (to, held): (u8, u8)) -> (u32, u32) {
        (u32::from(to), u32::from(held).min(key.0.mean_levels() + 1))
    }

    /// Whether a tile's far copies hold these levels.
    fn copies_do(&self, key: LKey, (lo, _): (u32, u32)) -> bool {
        (key.0 == FineLevel::L1) & (lo >= FAR_FIRST_LEVEL)
    }

    /// Whether some of these levels carry the tile's far words.
    fn carries_words(key: LKey, (_, hi): (u32, u32)) -> bool {
        let is_far = hi > vd_terrain::plants::far_words::WORDS_LO;
        (key.0 == FineLevel::L1) & is_far & far_words_served()
    }

    /// ★ THE LEVELS `lo` UP TO `hi` OF A TILE, ONE RECORD A LEVEL and the finest first (ruling B86 item 3: the levels
    /// that a gateway lacks), and how many bytes were read for them: the stored record once. From its far copies where
    /// they hold them (B215 step 2: the same bytes, a tenth of the read), else from its finished record; ★ with its FAR
    /// WORDS in place of the run-on fold where the store has them (ruling B399). ★ They are taken where they are at hand, and nobody is asked for them (rule (v)).
    fn levels_of(
        &self,
        state: &mut State,
        store: Option<&dyn Store>,
        key: LKey,
        (to, held): (u8, u8),
    ) -> Said<(Vec<Vec<u8>>, usize)> {
        let (lo, hi) = self.levels_asked(key, (to, held));
        let far = self.copies_do(key, (lo, hi)).then(|| self.far_at(key));
        let shelf = &mut state.shelf;
        let worded = Self::carries_words(key, (lo, hi));
        let row = worded.then(|| shelf.at_hand(store, &self.words_at(key)));
        let mut cut = |at: FineAt, cutter: fn(&[u8], u32, u32) -> Option<Vec<u8>>| {
            shelf.at_hand(store, &at).then(|record| {
                let levels = (lo..hi).map(|level| cutter(&record, level, level + 1));
                let levels: Option<Vec<Vec<u8>>> = levels.collect();
                if levels.is_none() {
                    shelf.spoil(&at, "its levels do not cut");
                }
                Said::of(levels.map(|levels| (levels, record.len())))
            })
        };
        let copies = far.map_or(Said::Gone, |at| cut(at, water_range_cut));
        let levels = match copies {
            Said::Gone => cut(self.at(key, true), water_range_record),
            other => other,
        };
        let row = match row {
            None | Some(Said::Gone) => return levels,
            Some(Said::Asked) => return levels.then(|_| Said::Asked),
            Some(Said::Here(row)) => row,
        };
        levels.map(|(mut levels, cost)| {
            let words_lo = vd_terrain::plants::far_words::WORDS_LO;
            let far = (lo..hi).zip(&mut levels);
            for (_, record) in far.filter(|(level, _)| *level >= words_lo) {
                if let Some(worded) = far_words_range(record, &row) {
                    *record = worded;
                }
            }
            (levels, cost + row.len())
        })
    }
}

/// The records.
impl Pass<'_, '_> {
    /// Whether a record stands, and then whether it owes the run-on fold.
    fn look(&mut self, at: &FineAt) -> Said<bool> {
        self.look_as(at, How::work(self.turn))
    }

    fn look_as(&mut self, at: &FineAt, how: How) -> Said<bool> {
        self.state.shelf.look(self.store.as_deref(), at, how)
    }

    /// A record whole, where it stands.
    fn whole(&mut self, at: &FineAt) -> Said<Arc<[u8]>> {
        let how = How::work(self.turn);
        self.state.shelf.whole(self.store.as_deref(), at, how)
    }

    /// Whether a record can stand: it does, or the disk is asked.
    fn can_stand(&mut self, at: &FineAt) -> bool {
        self.look(at) != Said::Gone
    }

    /// A record of a tile is written; in a shard with no store it is held, and only where an open place names its tile.
    fn put(&mut self, key: LKey, at: &FineAt, record: Arc<[u8]>) {
        if self.store.is_some() | (self.asked.finest)(name_of(key)).is_some() {
            self.state.shelf.put(self.store.as_deref_mut(), at, record);
        }
    }

    /// A record is taken back where it can stand.
    fn take_back(&mut self, at: &FineAt) {
        if self.can_stand(at) {
            self.state.shelf.take_back(self.store.as_deref_mut(), at);
        }
    }

    /// What the realm has of a record at the tick's end.
    fn stands_as(&mut self, record: RecordName) -> Option<Stored> {
        self.work
            .stored_in(self.state, self.store.as_deref(), record)
    }

    /// Whether a tile's record stands for what a reason reads of it.
    fn stands(&mut self, key: LKey, wants: Wants) -> Said<()> {
        let copies = (key.0 == FineLevel::L1) & (u32::from(wants.need) >= FAR_FIRST_LEVEL);
        let how = How::work(self.turn).or_far(copies);
        let copies = copies.then(|| self.work.far_at(key));
        for at in [Some(self.work.at(key, true)), copies]
            .into_iter()
            .flatten()
        {
            match self.look_as(&at, how) {
                Said::Here(owes) if !(owes & wants.anew) => return Said::Here(()),
                Said::Asked => return Said::Asked,
                Said::Here(_) | Said::Gone => {}
            }
        }
        Said::Gone
    }
}

/// What the workers made.
impl Pass<'_, '_> {
    fn land(&mut self, answer: Answer) {
        match answer {
            Answer::Raw(key, field, record, checked) => {
                self.land_raw(key, (field, record), checked);
            }
            Answer::Round(lake, level, tile, spill) => {
                self.state.round_flight.remove(&(lake, tile));
                let round = self.state.rounds.get_mut(&lake);
                if let Some(round) = round.filter(|round| round.level == level) {
                    round.got.insert(tile, spill);
                    FineWork::advance(self.state, lake);
                }
            }
            Answer::Plain(tile, raw, record, spills) => {
                self.land_plain(tile, raw.map(|raw| (raw, record)), spills);
            }
            Answer::Finished(key, finished) => self.land_finished(key, finished),
            Answer::Plants(key, record) => self.land_plants(key, record),
            Answer::LakeTiles(tiles) => FineWork::land_lake_tiles(self.state, tiles),
            Answer::AheadTiles(tiles) => FineWork::land_ahead_tiles(self.state, tiles),
        }
    }

    /// ★ A RAW TILE LANDS: written where it was solved, and held while a tile is finished from it. ★ THE LAKES TOGETHER
    /// (2026-10-19): a lake that passes under the level its final solve named drains there — the solve is not kept, the
    /// lake reopens, and the tile waits for its level again.
    fn land_raw(
        &mut self,
        key: LKey,
        (field, record): (Option<Arc<RawTile>>, Option<Vec<u8>>),
        checked: Option<Checked>,
    ) {
        let flight = self.state.in_flight.remove(&(key, false));
        let flight = flight.unwrap_or_default();
        if flight.void {
            return;
        }
        if let Some((levels, spills)) = checked {
            let lower = self.work.passes_under(&levels, &spills);
            if !lower.is_empty() {
                self.reopen(lower);
                return;
            }
        }
        let at = self.work.at(key, false);
        let Some(field) = field else {
            if flight.stored {
                self.state.shelf.spoil(&at, "it does not decode");
            } else {
                self.state.refused.insert((key, false));
            }
            return;
        };
        if let Some(record) = record.filter(|_| self.store.is_some()) {
            self.put(key, &at, record.into());
        }
        self.state.raw.insert(key, field);
    }

    /// ★ A PLAIN SOLVE LANDS (ruling B115): round 0 of every lake in the raster reads this one solve — where no other
    /// lake of the tile's domain stands lowered (else its round names them).
    fn land_plain(
        &mut self,
        tile: TileKey,
        raw: Option<(Arc<RawTile>, Option<Vec<u8>>)>,
        spills: Vec<(u32, i32)>,
    ) {
        self.state.plain_flight.remove(&tile);
        let state = &*self.state;
        let reads = |lake: &u32| {
            let tiles = state.lake_tiles.get(lake);
            tiles.is_some_and(|tiles| tiles.contains(&tile))
        };
        let first = state.rounds.iter().filter(|(_, round)| round.n == 0);
        let lakes: Vec<u32> = first.map(|(lake, _)| *lake).filter(reads).collect();
        for lake in lakes {
            if !self.work.others_of(self.state, tile, lake).is_empty() {
                continue;
            }
            let spill = spills.iter().find(|&&(l, _)| l == lake).map(|&(_, p)| p);
            if let Some(round) = self.state.rounds.get_mut(&lake) {
                round.got.insert(tile, spill);
            }
            FineWork::advance(self.state, lake);
        }
        self.state.plain.insert(tile, spills);
        if let Some(raw) = raw {
            self.state.plain_raw.insert(tile, raw);
        }
    }

    /// ★ A FINISHED TILE LANDS, made now or read back: its lake rows join the far list, and its levels a book where a
    /// solve or a plants record waits for them.
    fn land_finished(&mut self, key: LKey, finished: Option<Box<Finished>>) {
        let flight = self.state.in_flight.remove(&(key, true));
        let flight = flight.unwrap_or_default();
        if flight.void {
            return;
        }
        let Some(finished) = finished else {
            if flight.stored {
                let at = self.work.at(key, true);
                self.state.shelf.spoil(&at, "it does not decode");
            } else {
                self.state.refused.insert((key, true));
            }
            self.news.insert((name_of(key), Kind::Ground));
            return;
        };
        let Finished {
            record,
            levels,
            word,
            far,
            rivers,
            words,
        } = *finished;
        if !flight.stored {
            self.keep(key, &record, word);
            self.keep_words(key, words);
        }
        FineWork::far_fold(self.state, key, far);
        if self.state.hold.contains(&key) {
            // ★ R1: the book holds the tile's river list beside its levels (B341 step 2), its channels at their first
            // read (B360).
            let book = Arc::make_mut(&mut self.state.books[slot(key.0)]);
            book.remove(key.1);
            book.insert_water_from(key.1, 0, levels);
            if let Some(links) = rivers {
                book.insert_rivers(key.1, links);
            }
        }
    }

    /// ★ A TILE WAS MADE, and it is written: whole, or as its far copies alone where the advance made it and nobody
    /// reads it finer (B215 step 2). No record of an older making stays beside it (ruling B377).
    fn keep(&mut self, key: LKey, record: &Arc<[u8]>, word: u64) {
        let work = self.work;
        let name = name_of(key);
        let is_base = key.0 == FineLevel::L1;
        let is_ahead = is_base && self.state.ahead_all.contains(&key.1);
        let finest = (self.asked.finest)(name);
        let is_read = finest.is_some_and(|need| u32::from(need) < FAR_FIRST_LEVEL)
            || self.state.hold.contains(&key)
            || work.bodies.needs(key);
        let top = key.0.mean_levels() + 1;
        let copies = is_base.then(|| water_range_record(record, FAR_FIRST_LEVEL, top));
        let copies = copies.flatten();
        let copies_alone = is_ahead & !is_read & copies.is_some();
        let whole_at = work.at(key, true);
        if !copies_alone || self.can_stand(&whole_at) {
            self.put(key, &whole_at, Arc::clone(record));
            work.bodies.made(key, word, record);
        }
        let far_at = work.far_at(key);
        if let Some(copies) = copies
            && (copies_alone || self.can_stand(&far_at))
        {
            self.put(key, &far_at, copies.into());
        }
        if is_ahead {
            self.ahead_finish(key.1);
        }
        self.news.insert((name, Kind::Ground));
    }

    /// ★ A 128 m TILE'S FAR WORDS, made with it (ruling B399), stand beside it from this tick on, and its far copies
    /// carry them. Where they could not be made, no row of an older making stays beside the new ground.
    fn keep_words(&mut self, key: LKey, words: Option<Vec<u8>>) {
        if key.0 != FineLevel::L1 {
            return;
        }
        let at = self.work.words_at(key);
        match words {
            Some(words) => self.put(key, &at, words.into()),
            None => self.take_back(&at),
        }
    }

    /// ★ A PLANTS RECORD LANDS (B386–B391): written; one that the laws could not make is refused.
    fn land_plants(&mut self, key: TileKey, record: Option<Vec<u8>>) {
        if self.state.plants_flight.remove(&key) == Some(true) {
            return;
        }
        let tile = (FineLevel::L2, key);
        match record {
            Some(record) => self.put(tile, &self.work.plants_at(key), record.into()),
            None => {
                self.state.plants_refused.insert(key);
            }
        }
        self.news.insert((name_of(tile), Kind::Plants));
    }
}

/// How a tile is made.
impl Pass<'_, '_> {
    /// Whether no job may begin that has `limit` threads.
    fn is_full(&self, limit: usize) -> bool {
        self.ends | (FineWork::busy(self.state) >= limit)
    }

    /// A tile's job begins.
    fn begin(&mut self, key: LKey, is_finish: bool, stored: bool, job: Job) {
        let flight = Flight {
            stored,
            void: false,
        };
        self.state.in_flight.insert((key, is_finish), flight);
        self.submit(job);
    }

    fn submit(&mut self, job: Job) {
        FineWork::submit(self.state, &self.work.ctx, &self.work.meter, job);
    }

    /// ★ WHAT A TILE GETS WHOSE MAKING READS THE BODY'S CLIMATE, while the climate is not known: it waits while the
    /// climate is owed, and it never comes where the climate is lost ([`FineClimate::lose`]). `None`: the climate is
    /// known.
    fn before_climate(&self) -> Option<Made> {
        match self.work.ctx.climate.get() {
            None => Some(Made::Waits),
            Some(None) => Some(Made::Never),
            Some(Some(_)) => None,
        }
    }

    /// ★ A TILE'S RECORD: it stands, or its nine raw tiles are asked for and it is finished from them.
    fn make(&mut self, key: LKey, wants: Wants, limit: usize) -> Made {
        self.asks += 1;
        if self.state.refused.contains(&(key, true)) {
            return Made::Never;
        }
        let stands = self.stands(key, wants);
        if stands == Said::Here(()) {
            return Made::Stands;
        }
        self.waits += 1;
        if stands == Said::Asked {
            return Made::Waits;
        }
        // (A 128 m tile waits for the body's climate even where its raw tiles stand in the store: its far words are
        // made with it, by the plants' laws.)
        if key.0 == FineLevel::L1
            && let Some(made) = self.before_climate()
        {
            if made == Made::Never {
                self.state.refused.insert((key, true));
            }
            return made;
        }
        let block = self.work.block_of(key);
        let raws = block.map(|raw| raw.map(|raw| self.raw(raw, limit)));
        if self.state.in_flight.contains_key(&(key, true)) {
            return Made::Waits;
        }
        if raws.contains(&Some(Made::Never)) {
            self.state.refused.insert((key, true));
            return Made::Never;
        }
        let ready = raws.iter().flatten().all(|raw| *raw == Made::Stands);
        if ready & !self.is_full(limit) {
            let state = &*self.state;
            let held = |raw: LKey| Some((raw.1, Arc::clone(state.raw.get(&raw)?)));
            let slots = block.map(|raw| raw.and_then(held));
            self.begin(key, true, false, Job::Finish(key, Box::new(slots)));
            // (Whether it takes the place of an older one is asked meanwhile.)
            if (key.0 == FineLevel::L1) & self.state.shelf.has_reader() {
                for at in [self.work.far_at(key), self.work.words_at(key)] {
                    self.look(&at);
                }
            }
        }
        Made::Waits
    }

    /// ★ A RAW TILE IS HELD, for a tile that is finished from it: read back where the store has it, else solved.
    fn raw(&mut self, raw: LKey, limit: usize) -> Made {
        if let Some(made) = self.raws.get(&raw) {
            return *made;
        }
        let made = self.raw_now(raw, limit);
        self.raws.insert(raw, made);
        made
    }

    fn raw_now(&mut self, raw: LKey, limit: usize) -> Made {
        if self.state.raw.contains_key(&raw) {
            return Made::Stands;
        }
        if self.state.refused.contains(&(raw, false)) {
            return Made::Never;
        }
        if self.state.in_flight.contains_key(&(raw, false)) {
            return Made::Waits;
        }
        // (Where it stands all of it is read.)
        let at = self.work.at(raw, false);
        let how = How {
            warms: true,
            ..How::work(self.turn)
        };
        let shelf = &mut self.state.shelf;
        if shelf.look(self.store.as_deref(), &at, how) != Said::Gone {
            if !self.is_full(limit)
                && let Said::Here(record) = self.whole(&at)
            {
                self.begin(raw, false, true, Job::LoadRaw(raw, record));
            }
            return Made::Waits;
        }
        // (A run's control: what the store lacks is never made in this run. And while the body's climate is owed it
        // waits: a tile solved without the seasons' water would be stored for good, with other channels than its
        // neighbours.)
        let made = if self.work.solves_held {
            Made::Never
        } else if let Some(made) = self.before_climate() {
            made
        } else if raw.0 == FineLevel::L1 {
            self.solve_base(raw, limit)
        } else {
            self.solve_fine(raw, limit)
        };
        if made == Made::Never {
            self.state.refused.insert((raw, false));
        }
        made
    }

    /// ★ A 128 m RAW TILE IS SOLVED once every lake of its domain has its fine level (ruling B115); meanwhile those
    /// lakes' rounds take the free threads.
    fn solve_base(&mut self, raw: LKey, limit: usize) -> Made {
        let work = self.work;
        let how = How::work(self.turn);
        let levels = work.tile_levels(self.state, self.store.as_deref(), raw.1, how);
        let levels = match levels {
            Ok(levels) => levels,
            Err(waiting) => {
                let limit = if self.ends { 0 } else { limit };
                for lake in waiting {
                    work.round_work(self.state, lake, limit);
                }
                return Made::Waits;
            }
        };
        // ★ THE PLAIN SOLVE IS FINAL where no lake of the tile's domain stands lower than its 8 km word — and no
        // lake of its raster passes under its word there (the lakes together).
        if levels.is_empty() {
            let spills = self.state.plain.get(&raw.1);
            let lower = spills.map(|spills| work.passes_under(&levels, spills));
            if let Some(lower) = lower.filter(|lower| !lower.is_empty()) {
                self.reopen(lower);
                return Made::Waits;
            }
            if let Some((field, record)) = self.state.plain_raw.remove(&raw.1) {
                if let Some(record) = record.filter(|_| self.store.is_some()) {
                    self.put(raw, &work.at(raw, false), record.into());
                }
                self.state.raw.insert(raw, field);
                return Made::Stands;
            }
        }
        if !self.is_full(limit) {
            self.begin(raw, false, false, Job::Solve(raw, None, Arc::new(levels)));
        }
        Made::Waits
    }

    /// ★ A 16 m RAW TILE IS SOLVED once the book holds the finished 128 m tiles that its water crosses (ruling B95).
    fn solve_fine(&mut self, raw: LKey, limit: usize) -> Made {
        let reads = self.work.reads(raw).into_iter();
        let reads: Vec<Made> = reads.map(|read| self.hold(read, limit)).collect();
        if reads.contains(&Made::Never) {
            return Made::Never;
        }
        if !reads.contains(&Made::Waits) & !self.is_full(limit) {
            let book = Arc::clone(&self.state.books[slot(FineLevel::L1)]);
            self.begin(
                raw,
                false,
                false,
                Job::Solve(raw, Some(book), Arc::default()),
            );
        }
        Made::Waits
    }

    /// ★ A FINISHED TILE'S LEVELS STAND IN THE BOOK, for a solve or a plants record that reads them, as long as a tick
    /// asks for it.
    fn hold(&mut self, key: LKey, limit: usize) -> Made {
        if let Some(made) = self.held.get(&key) {
            return *made;
        }
        let made = if self.state.books[slot(key.0)].holds(key.1) {
            Made::Stands
        } else {
            self.read_back(key, limit)
        };
        self.held.insert(key, made);
        made
    }

    /// ★ A FINISHED TILE IS READ BACK, decoded: made first where the store lacks it.
    fn read_back(&mut self, key: LKey, limit: usize) -> Made {
        let made = self.make(key, Wants::WHOLE, limit);
        if made != Made::Stands {
            return made;
        }
        let at = self.work.at(key, true);
        if !self.state.in_flight.contains_key(&(key, true))
            && !self.is_full(limit)
            && let Said::Here(record) = self.whole(&at)
        {
            self.begin(key, true, true, Job::LoadFinished(key, record));
        }
        Made::Waits
    }
}

/// The finished records, as the bodies' ground asks for them.
struct FinishedRecords<'a> {
    work: &'a FineWork,
    shelf: &'a mut Shelf,
    store: Option<&'a dyn Store>,
}

impl crate::body_ground::Records for FinishedRecords<'_> {
    fn stands(&mut self, key: LKey) -> Said<()> {
        let at = self.work.at(key, true);
        let stands = self.shelf.look(self.store, &at, How::work(Turn::Next));
        stands.map(|_| ())
    }

    fn source(&mut self, key: LKey) -> Option<Source> {
        let at = self.work.at(key, true);
        self.shelf.source(self.store, &at)
    }
}

/// Why a tile is made.
impl Pass<'_, '_> {
    /// ★ THE REASONS OF THE TICK, in their order (see the module's head).
    fn reasons(&mut self) {
        let work = self.work;
        let all = work.threads;
        work.far_read(self.state, self.store.as_deref());
        let (whole, copies): (Vec<_>, Vec<_>) =
            self.asked.ground.iter().partition(|(_, need)| *need == 0);
        let mut waits = false;
        for asked in whole {
            waits |= self.ask(asked, all);
        }
        self.turn = Turn::Next;
        waits |= self.ask_for_bodies(true, all);
        self.turn = Turn::Views;
        for tile in self.asked.plants {
            waits |= self.ask_plants(*tile, all);
        }
        if waits {
            return;
        }
        for asked in copies {
            self.ask(asked, all);
        }
        self.turn = Turn::Idle;
        // Idle work fills only its share of the threads while a view reads tiles — ★ and EVERY thread while none does
        // (2026-11-22, ruling B268: the advance on all cores; at half the threads with nobody looking it ran ~5 days
        // for the home planet).
        let idle = if self.asked.viewed {
            all.div_ceil(IDLE_THREADS_DIVISOR)
        } else {
            all
        };
        self.ask_for_bodies(false, idle);
        // (Where the climate never comes idle work makes nothing. The list of the far lakes would be kept without the
        // lakes that it lacks.)
        if self.before_climate() == Some(Made::Never) {
            return;
        }
        if self.state.far_owed & !self.is_full(idle) {
            self.state.far_owed = false;
            let known = self.state.far_rows.keys().copied().collect();
            work.begin_walk(self.state, Job::LakeTiles(known));
        }
        let lakes = self.state.advance.iter().copied().take(work.window());
        for key in lakes.collect::<Vec<LKey>>() {
            if self.read_back(key, idle) == Made::Never {
                self.state.advance.remove(&key);
            }
        }
        let anchor = self.asked.anchor.and_then(key_of);
        work.ahead_begin(self.state, anchor.or_else(|| work.bodies.first_kept()));
        if !self.is_full(idle)
            && let Some(anchor) = self.state.ahead_owed.take()
        {
            work.begin_walk(self.state, Job::AheadTiles(anchor));
        }
        self.ahead_serve();
        for tile in self.state.ahead_window.clone() {
            self.make((FineLevel::L1, tile), Wants::COPIES_ANEW, idle);
        }
    }

    /// ★ A TILE OF THE SHIP'S WINDOW. What stands, and what can never be made, is news: it leaves the window. Whether
    /// it waits.
    fn ask(&mut self, (tile, need): (GroundTile, u8), limit: usize) -> bool {
        let wants = Wants { need, anew: false };
        let made = key_of(tile).map_or(Made::Never, |key| self.make(key, wants, limit));
        if made != Made::Waits {
            self.news.insert((tile, Kind::Ground));
        }
        made == Made::Waits
    }

    /// ★ THE GROUND UNDER THE REALM'S BODIES that the store lacks: under the parked children (`kept`), or under what
    /// moves. Whether some of it waits.
    fn ask_for_bodies(&mut self, kept: bool, limit: usize) -> bool {
        let bodies = &self.work.bodies;
        let mut waits = false;
        for key in bodies.lacking(kept, self.work.window()) {
            match self.make(key, Wants::WHOLE, limit) {
                Made::Stands => bodies.found(key),
                Made::Never => bodies.refused(key, !self.work.solves_held),
                Made::Waits => waits = true,
            }
        }
        waits
    }

    /// ★ A 16 m TILE'S PLANTS (rulings B386–B391): the 16 m tiles two rings round it are held first. ONE RECORD AT A
    /// TIME (B392, MEASURED: a record's blocks on ten threads peak at 5.8 GB, 3.0 GB on one; two at once beside the
    /// client swapped the machine) — its blocks on the pool's threads, so it is no slower. Whether its ground waits, or
    /// it waits for its turn: half of the threads free. ★ Before F8-15d's reviews a record that waited for them let the
    /// copies begin, which took each thread that got free, so the trees round a walker came after a whole mountain
    /// range.
    fn ask_plants(&mut self, tile: GroundTile, limit: usize) -> bool {
        let Some((FineLevel::L2, key)) = key_of(tile) else {
            return false;
        };
        let at = self.work.plants_at(key);
        let never = self.work.ctx.has_no_plants() | self.state.plants_refused.contains(&key);
        let stands = if never {
            Said::Here(false)
        } else {
            self.look(&at)
        };
        match stands {
            Said::Here(_) => {
                self.news.insert((tile, Kind::Plants));
                return false;
            }
            Said::Asked => return true,
            Said::Gone => {}
        }
        // (While the body's climate is owed the plants have no laws yet, and the 16 m tiles round here are not read
        // back for nothing.)
        if let Some(made) = self.before_climate() {
            if made == Made::Never {
                self.state.plants_refused.insert(key);
                self.news.insert((tile, Kind::Plants));
            }
            return false;
        }
        let rings = self.work.rings(key).into_iter();
        let rings: Vec<Made> = rings.map(|near| self.hold(near, limit)).collect();
        if rings.contains(&Made::Never) {
            self.state.plants_refused.insert(key);
            self.news.insert((tile, Kind::Plants));
            return false;
        }
        if rings.contains(&Made::Waits) {
            return true;
        }
        if !self.state.plants_flight.is_empty() {
            // (The next one waits for that record alone: the other threads go on.)
            return false;
        }
        if self.is_full(limit.div_ceil(IDLE_THREADS_DIVISOR)) {
            return true;
        }
        self.state.plants_flight.insert(key, false);
        let book = Arc::clone(&self.state.books[slot(FineLevel::L2)]);
        let threads = limit.min(PLANTS_RECORD_THREADS);
        self.submit(Job::Plants(key, book, threads));
        false
    }

    /// ★ THE GROUND UNDER THE BODIES IS SERVED: a few records from the store ([`BodyGround::serve`]).
    fn serve_bodies(&mut self) {
        let work = self.work;
        let mut records = FinishedRecords {
            work,
            shelf: &mut self.state.shelf,
            store: self.store.as_deref(),
        };
        for key in work.bodies.serve(self.asked, &mut records) {
            let at = work.at(key, true);
            self.state.shelf.spoil(&at, "it does not decode");
            self.news.insert((name_of(key), Kind::Ground));
        }
    }

    /// ★ THE ADVANCE'S WINDOW (B215 step 2): the tiles it serves now — the done and refused ones leave, and it refills
    /// to one a thread from the list; a tile whose record the store has is done without work, [`AHEAD_LOOKS_PER_TICK`]
    /// of them a tick.
    fn ahead_serve(&mut self) {
        let state = &mut *self.state;
        let (done, refused) = (&state.ahead_done, &state.refused);
        state.ahead_window.retain(|tile| {
            !done.contains(tile) & !refused.contains(&((FineLevel::L1, *tile), true))
        });
        if self.store.is_none() {
            return;
        }
        for _ in 0..AHEAD_LOOKS_PER_TICK {
            if self.state.ahead_window.len() >= self.work.threads {
                return;
            }
            let Some(tile) = self.state.ahead.last().copied() else {
                return;
            };
            let stands = self.stands((FineLevel::L1, tile), Wants::COPIES_ANEW);
            if stands == Said::Asked {
                break;
            }
            self.state.ahead.pop();
            if stands == Said::Here(()) {
                self.ahead_finish(tile);
            } else {
                self.state.ahead_window.push(tile);
            }
        }
        // ★ The next ones are asked for meanwhile (F8-17a), so each tick finds its answers: a tile has two records to look
        // for, one after the other.
        if self.state.shelf.has_reader() {
            let next = self.state.ahead.iter().rev();
            let next: Vec<TileKey> = next.take(AHEAD_ASKED).copied().collect();
            for tile in next {
                self.stands((FineLevel::L1, tile), Wants::COPIES_ANEW);
            }
        }
    }

    /// ★ AN ADVANCE TILE IS DONE (B215 step 2): marked, and every raw tile of its block whose nine finished tiles are
    /// all done (or outside the advance) leaves the store — the advance's disk is its far copies and a front of raws.
    fn ahead_finish(&mut self, tile: TileKey) {
        if !self.state.ahead_done.insert(tile) {
            return;
        }
        let done = self.state.ahead_done.len();
        if done.is_multiple_of(500) {
            tracing::info!(
                done,
                left = self.state.ahead.len() + self.state.ahead_window.len(),
                "the advance calculation (B215 step 2)"
            );
        }
        let block = self.work.block_of((FineLevel::L1, tile));
        self.state.raws_go.extend(block.into_iter().flatten());
    }

    /// ★ THE RAW TILES THAT THE ADVANCE NEEDS NO MORE LEAVE THE STORE, [`AHEAD_LOOKS_PER_TICK`] of them a tick at most: each
    /// once the shelf knows whether it stands (F8-17a). **Example.** The home planet's computer starts, with half of the
    /// advance done: each done tile asks for its nine raw ones, and nearly all of them are gone long since.
    fn raws_leave(&mut self) {
        let turn = std::mem::replace(&mut self.turn, Turn::Idle);
        let first = self.state.raws_go.iter().take(AHEAD_LOOKS_PER_TICK);
        for raw in first.copied().collect::<Vec<LKey>>() {
            let state = &*self.state;
            let mut around = self.work.block_of(raw).into_iter().flatten();
            let is_free = around.all(|(_, near)| {
                !state.ahead_all.contains(&near) | state.ahead_done.contains(&near)
            });
            let at = self.work.at(raw, false);
            let stands = if is_free { self.look(&at) } else { Said::Gone };
            if stands == Said::Asked {
                continue;
            }
            self.state.raws_go.remove(&raw);
            if stands != Said::Gone {
                self.take_back(&at);
            }
        }
        self.turn = turn;
    }
}

/// What a tick leaves behind.
impl Pass<'_, '_> {
    /// ★ WHAT THE TICK DID NOT ASK FOR LEAVES THE MEMORY; it stays in the store. A job that runs keeps what it was
    /// given.
    fn lets_go(&mut self) {
        let state = &mut *self.state;
        for level in FineLevel::ALL {
            let book = &mut state.books[slot(level)];
            let is_held = |key: &TileKey| self.held.contains_key(&(level, *key));
            let gone: Vec<TileKey> = book.keys().filter(|key| !is_held(key)).collect();
            for key in gone {
                Arc::make_mut(book).remove(key);
            }
        }
        state.raw.retain(|key, _| self.raws.contains_key(key));
        let raws = &self.raws;
        state
            .plain_raw
            .retain(|tile, _| raws.contains_key(&(FineLevel::L1, *tile)));
        state.hold = self.held.keys().copied().collect();
    }

    /// ★ THE LAKES' OWN RECORDS: the far list once its last lake tile is folded (ruling B116 part 2), coded, kept and
    /// offered where a row of it changed; and each settled level once (ruling B115), so a later tile beside a known
    /// lake reads it back.
    fn lakes_are_kept(&mut self) {
        let work = self.work;
        let state = &mut *self.state;
        let is_whole = state.far_walked & state.advance.is_empty();
        if is_whole & (state.far_new | state.far_parts.is_none()) {
            state.far_new = false;
            let record = state.far_record();
            if let Some(store) = self.store.as_deref_mut() {
                store.put(&far_lakes_key(work.inputs[0]), &record.clone().into());
                state.shelf.owes_commit();
            }
            tracing::info!(
                nodes = state.far_rows.len(),
                bytes = record.len(),
                "the far lakes are whole: kept and offered to the gateways (ruling B116)"
            );
            state.far_parts = Some(work.far_parts_of(&record));
        }
        let Some(store) = self.store.as_deref_mut() else {
            return;
        };
        for (lake, level) in std::mem::take(&mut state.settled) {
            // (By the shelf, as every record: the lake can drain again before the store shows this level.)
            let b = level.to_le_bytes();
            let record = [LAKE_LEVEL_FORM, b[0], b[1], b[2], b[3]];
            let at = work.lake_at(lake);
            state.shelf.put(Some(&mut *store), &at, record.into());
            state.lakes_unstored.remove(&lake);
        }
    }

    /// The meter's gauges (send-ahead's first step).
    fn reads_the_meter(&self) {
        let meter = &self.work.meter;
        meter.reasons.store(self.asks, Ordering::Relaxed);
        meter.backlog.store(self.waits, Ordering::Relaxed);
        let busy = FineWork::busy(self.state) as u64;
        meter.in_flight.store(busy, Ordering::Relaxed);
        let untaken = self.state.shelf.untaken();
        meter.untaken.store(untaken, Ordering::Relaxed);
    }
}

/// ★ WHAT READ A LAKE'S OLD LEVEL, by the raw 128 m tiles that named it: what a solve gives reaches the tiles round it,
/// so each step of the work reaches one ring further.
struct Stale<'a> {
    work: &'a FineWork,
    /// The raw 128 m tiles, and the finished ones round them.
    raws: BTreeSet<LKey>,
    finished: BTreeSet<LKey>,
    /// The 128 m tiles whose block holds one of the finished ones: the 16 m solves of their nodes read it.
    holders: BTreeSet<LKey>,
}

impl<'a> Stale<'a> {
    fn of(work: &'a FineWork, raws: BTreeSet<LKey>) -> Stale<'a> {
        let finished = Self::round(work, &raws);
        Stale {
            work,
            holders: Self::round(work, &finished),
            finished,
            raws,
        }
    }

    /// The tiles and every tile beside one of them.
    fn round(work: &FineWork, tiles: &BTreeSet<LKey>) -> BTreeSet<LKey> {
        let blocks = tiles.iter().flat_map(|tile| work.block_of(*tile));
        blocks.flatten().collect()
    }

    /// Whether a tile's raw solve read the level, or a tile that did.
    fn raw(&self, key: LKey) -> bool {
        match key.0 {
            FineLevel::L1 => self.raws.contains(&key),
            FineLevel::L2 => self.holders.contains(&self.work.holder(key)),
        }
    }

    /// Whether a finished tile was made from such a raw tile.
    fn finished(&self, key: LKey) -> bool {
        match key.0 {
            FineLevel::L1 => self.finished.contains(&key),
            FineLevel::L2 => {
                let mut block = self.work.block_of(key).into_iter().flatten();
                block.any(|raw| self.raw(raw))
            }
        }
    }

    /// Whether a 16 m tile's plants were made from such a finished tile.
    fn plants(&self, key: TileKey) -> bool {
        let mut rings = self.work.rings(key).into_iter();
        rings.any(|near| self.finished(near))
    }
}

/// A lake reopens.
impl Pass<'_, '_> {
    /// ★ LAKES REOPEN (the lakes together, 2026-10-19): a final raster shows each of them passing under the level that
    /// its solve named, so it drains to that pass. Everything that was made under the old level goes, from the memory
    /// and from the store, and is made again: the raw tiles that named it, the tiles finished from them, the 16 m tiles
    /// solved on those, and the plants on those. Levels only fall, so the lakes settle.
    ///
    /// WHAT GOES IS GEOMETRY, and not what the memory holds (F8-15d). Before, a record that only the store held kept
    /// the old level for ever: a wall of water at a tile's edge (READ in the code, NOT RUN).
    fn reopen(&mut self, lower: Vec<(u32, i32)>) {
        self.ends = true;
        let mut raws = BTreeSet::new();
        for (lake, pass) in lower {
            raws.extend(self.drain(lake, pass));
        }
        let stale = Stale::of(self.work, raws);
        self.voids(&stale);
        for raw in &stale.raws {
            self.take_back(&self.work.at(*raw, false));
        }
        for tile in &stale.finished {
            self.finished_goes(*tile);
            // (The advance makes it again, before what it did not come to yet.)
            if self.state.ahead_done.remove(&tile.1) {
                self.state.ahead.push(tile.1);
            }
        }
        self.fine_goes(&stale);
        self.far_list_goes(&stale.finished);
    }

    /// ★ A LAKE DRAINS TO `pass`: its rounds start again there, and its level leaves the settled ones and the store.
    /// Returns the raw 128 m tiles that named the level: those whose domain holds the lake.
    fn drain(&mut self, lake: u32, pass: i32) -> Vec<LKey> {
        let work = self.work;
        let none = BTreeMap::new();
        let waters = Waters::new(&work.ctx.lattice, &work.ctx.bed, &none);
        self.take_back(&work.lake_at(lake));
        let state = &mut *self.state;
        let was = state.lake_level.remove(&lake);
        tracing::info!(
            lake,
            was_q = ?was,
            pass_q = pass,
            "a lake passes under its level in a final solve: it drains to the pass (the lakes together, B115)"
        );
        state.lakes_unstored.insert(lake);
        state.settled.retain(|(settled, _)| *settled != lake);
        let round = Round {
            level: pass,
            n: 1,
            got: BTreeMap::new(),
        };
        state.rounds.insert(lake, round);
        let tiles = state.lake_tiles.entry(lake);
        let tiles = tiles.or_insert_with(|| Arc::new(waters.lake_tiles(lake)));
        let tiles = tiles.iter().map(|tile| (FineLevel::L1, *tile)).collect();
        let near = Stale::round(work, &tiles).into_iter();
        near.filter(|(_, tile)| {
            let lakes = state.tile_lakes.entry(*tile);
            let lakes = lakes.or_insert_with(|| Arc::new(waters.domain_lakes(*tile)));
            lakes.contains(&lake)
        })
        .collect()
    }

    /// What the memory holds of it goes, and what the workers make of it is thrown away when it lands.
    fn voids(&mut self, stale: &Stale<'_>) {
        let state = &mut *self.state;
        state.raw.retain(|key, _| !stale.raw(*key));
        state
            .plain_raw
            .retain(|tile, _| !stale.raw((FineLevel::L1, *tile)));
        for level in FineLevel::ALL {
            let book = &mut state.books[slot(level)];
            let is_stale = |key: &TileKey| stale.finished((level, *key));
            let gone: Vec<TileKey> = book.keys().filter(is_stale).collect();
            for key in gone {
                Arc::make_mut(book).remove(key);
            }
        }
        for ((key, is_finished), flight) in &mut state.in_flight {
            flight.void |= if *is_finished {
                stale.finished(*key)
            } else {
                stale.raw(*key)
            };
        }
        for (key, void) in &mut state.plants_flight {
            *void |= stale.plants(*key);
        }
    }

    /// A finished tile's records go; the bodies stand on the ground that they have until the tile is made again.
    fn finished_goes(&mut self, key: LKey) {
        let work = self.work;
        let forms = match key.0 {
            FineLevel::L1 => vec![work.at(key, true), work.far_at(key), work.words_at(key)],
            FineLevel::L2 => vec![work.at(key, true)],
        };
        for at in forms {
            self.take_back(&at);
        }
        work.bodies.lost(key);
        self.news.insert((name_of(key), Kind::Ground));
    }

    /// ★ THE 16 m RECORDS GO, found in the store itself: the columns of 16 m tiles under the 128 m tiles round the
    /// holders, which reach three 16 m tiles further than any of them can be (one for a tile's block, two for its
    /// plants' rings).
    fn fine_goes(&mut self, stale: &Stale<'_>) {
        let work = self.work;
        let side = 1i32 << FineLevel::L1.tile_nodes_shift();
        for (_, over) in Stale::round(work, &stale.holders) {
            let rows = (over.ty * side) as u32..((over.ty + 1) * side) as u32;
            for tx in over.tx * side..(over.tx + 1) * side {
                let first = TileKey {
                    tx,
                    ty: over.ty * side,
                    ..over
                };
                let raw = work.at((FineLevel::L2, first), false);
                let finished = work.at((FineLevel::L2, first), true);
                for form in [raw, finished, work.plants_at(first)] {
                    let store = self.store.as_deref();
                    let stands = self.state.shelf.standing(store, form, rows.clone());
                    for at in stands {
                        self.fine_record_goes(&at, stale);
                    }
                }
            }
        }
    }

    /// One 16 m record goes where it is stale.
    fn fine_record_goes(&mut self, at: &FineAt, stale: &Stale<'_>) {
        let Some(key) = key_of((at.level, at.face, at.tx, at.ty)) else {
            return;
        };
        match at.form {
            FineForm::Raw if stale.raw(key) => {
                self.take_back(at);
            }
            FineForm::Finished if stale.finished(key) => self.finished_goes(key),
            FineForm::Plants if stale.plants(key.1) => {
                self.take_back(at);
                self.news.insert((name_of(key), Kind::Plants));
            }
            _ => {}
        }
    }

    /// ★ THE ROWS OF THE FINISHED TILES THAT WENT LEAVE THE FAR LAKES' LIST (ruling B116 part 2), and those tiles alone
    /// are folded again. The gateways keep the older list until the new one is whole. The store has the list without
    /// the rows from this tick on, so a shard that dies meanwhile folds the same tiles in its next life ([`FineWork`]'s
    /// `far_read`).
    ///
    /// WHY (F8-15d's second review). A list that came from the store was thrown away whole. The home planet's list
    /// folds 6 687 tiles (an estimate: 1 to 2 hours of all threads), and no far lake was offered meanwhile.
    fn far_list_goes(&mut self, finished: &BTreeSet<LKey>) {
        let state = &mut *self.state;
        let mut is_other = false;
        for tile in finished {
            let mut is_lake = false;
            for node in self.work.nodes_of(*tile) {
                is_lake |= state.far_rows.remove(&node).is_some();
            }
            if is_lake {
                state.advance.insert(*tile);
            }
            is_other |= is_lake;
        }
        state.far_new |= is_other;
        // (Before the first list is whole the store has none.)
        if is_other & state.far_parts.is_some()
            && let Some(store) = self.store.as_deref_mut()
        {
            let record = state.far_record();
            store.put(&far_lakes_key(self.work.inputs[0]), &record.into());
            state.shelf.owes_commit();
        }
    }
}
