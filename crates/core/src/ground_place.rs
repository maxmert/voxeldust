//! ★ THE GROUND BY PLACES, THE BOOK THAT BOTH ENDS KEEP (F8-15d, 2026-12-22; ruling PH83: robust and scalable).
//!
//! The planet's shard sends its ground to a gateway's cache, and the gateway serves its players from that cache. Both
//! do one thing: they read a list of tiles in order, hand on what is there, and come back to what was not there yet.
//! Before, each end made that list again for each view at each beat and read it from the first name to the last. RUN
//! (release, a planet of the home planet's size): 1.1 s for a thousand players at the gateway; 363 ms of each tick for
//! a hundred at the shard, while nobody moved.
//!
//! A [`Place`] is a list that many views share (`vd_terrain::fine::place` makes the names and the lists; this crate
//! knows no ground, so it holds the name as one number). [`Places`] is the book of the open ones, with the NEWS of
//! each: the ranks of the tiles that landed since it opened. A [`Follow`] is one reader of one place: how far it read,
//! and which of the ranks behind it landed since. So a reader looks at a name once when it comes to it and once for
//! each landing, and a reader with nothing due costs two comparisons, however long the list is.
//!
//! **Example.** A thousand walkers stand round one landing field and follow the same eleven places. A far hill's tile
//! lands in the gateway's cache; its rank goes into the news of the one place that names it; each walker's follow hears
//! it at its next turn, and serves that one tile.

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;

use crate::TickId;
use crate::collections::DetHashMap;

/// A tile's name in the ground's delivery: its level's byte (nought the artifact's own tiles, else a fine level's
/// number), its face, its column and its row there.
pub type GroundTile = (u8, u8, u32, u32);

/// A place's name as one number (`vd_terrain::fine::place::PlaceName::id`): two places are one where their numbers are.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PlaceId(pub u128);

/// ★ A PLACE: its name, the finest mean level that a view reads its tiles at, and its tiles in the order they are
/// served.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Place {
    pub id: PlaceId,
    pub need: u8,
    pub tiles: Vec<GroundTile>,
}

impl Place {
    /// The place of a name (`vd_terrain::fine::place`): its number, the level byte and the need that it is read at, and
    /// its tiles by their face, column and row.
    #[must_use]
    pub fn of(id: u128, (level, need): (u8, u8), tiles: Vec<(u8, u32, u32)>) -> Place {
        let tiles = tiles.into_iter();
        Place {
            id: PlaceId(id),
            need,
            tiles: tiles.map(|(f, tx, ty)| (level, f, tx, ty)).collect(),
        }
    }
}

/// A place's news may hold this many ranks for each of its tiles, and [`NEWS_ROOM`] more, before it starts over: a tile
/// lands once for each mean level and each plants piece, so an ordinary place never reaches it.
const NEWS_PER_TILE: usize = 16;
/// The news' room beside its tiles' ([`NEWS_PER_TILE`]), for a place of few tiles.
const NEWS_ROOM: usize = 64;

/// One open place: its list, its news, and when it was last used.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Open {
    place: Arc<Place>,
    /// Which opening of the book this is, from one up: a place that closed and opened again is another one.
    opening: u64,
    /// The ranks that landed, the oldest first.
    news: Vec<u32>,
    /// How many ranks the news dropped before these: a reader that heard fewer reads the place from its first rank
    /// again.
    dropped: usize,
    used: TickId,
}

impl Open {
    /// How many ranks the news ever held.
    fn told(&self) -> usize {
        self.dropped + self.news.len()
    }

    /// One more rank for the news; the news starts over where it is full.
    fn tell(&mut self, rank: u32) {
        if self.news.len() >= NEWS_PER_TILE * self.place.tiles.len() + NEWS_ROOM {
            self.dropped = self.told();
            self.news.clear();
        }
        self.news.push(rank);
    }
}

/// ★ THE BOOK OF THE OPEN PLACES of one realm's ground, at one end of its delivery.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Places {
    open: BTreeMap<PlaceId, Open>,
    /// The open places that name each tile, each with the tile's rank there. (A hashed map: it is asked by the tile alone, for each name of
    /// each place.)
    ranks: DetHashMap<GroundTile, Vec<(PlaceId, u32)>>,
    /// How many places the book ever opened.
    openings: u64,
    /// The place that the look for old ones came to; the next look goes on after it.
    seen: Option<PlaceId>,
}

impl Places {
    /// ★ OPENS A PLACE, used at `now`. A place that is open already keeps its list and its news.
    pub fn open(&mut self, place: Arc<Place>, now: TickId) {
        if self.touch(place.id, now) {
            return;
        }
        for (rank, tile) in place.tiles.iter().enumerate() {
            let named = self.ranks.entry(*tile).or_default();
            named.push((place.id, rank as u32));
        }
        self.openings += 1;
        self.open.insert(
            place.id,
            Open {
                place,
                opening: self.openings,
                news: Vec::new(),
                dropped: 0,
                used: now,
            },
        );
    }

    /// Marks an open place used at `now`; `false` where no such place is open.
    pub fn touch(&mut self, id: PlaceId, now: TickId) -> bool {
        let open = self.open.get_mut(&id);
        open.map(|open| open.used = now).is_some()
    }

    /// The open place of that name.
    #[must_use]
    pub fn get(&self, id: PlaceId) -> Option<&Arc<Place>> {
        self.open.get(&id).map(|open| &open.place)
    }

    /// The open places, by their names.
    pub fn iter(&self) -> impl Iterator<Item = &Arc<Place>> {
        self.open.values().map(|open| &open.place)
    }

    /// How many places are open.
    #[must_use]
    pub fn len(&self) -> usize {
        self.open.len()
    }

    /// Whether no place is open.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.open.is_empty()
    }

    /// The open places that name a tile, each with the tile's rank there, the one that opened last at the end.
    pub fn naming(
        &self,
        tile: GroundTile,
    ) -> impl DoubleEndedIterator<Item = (PlaceId, u32)> + Clone {
        self.ranks.get(&tile).into_iter().flatten().copied()
    }

    /// ★ A TILE LANDED (or one more part of it that a reader can use): every open place that names it and `hears` of
    /// such a part tells its readers. `false` where there is no such place.
    ///
    /// **Example.** The trees of a tile land. The list of the tiles whose trees a walker sees hears it; the list of the
    /// far hills, which names the tile too, does not, because its readers take the ground alone.
    pub fn land(&mut self, tile: GroundTile, hears: &dyn Fn(PlaceId) -> bool) -> bool {
        let names = self.naming(tile).filter(|(id, _)| hears(*id));
        let names: Vec<(PlaceId, u32)> = names.collect();
        for (id, rank) in &names {
            // (A place in the ranks is open: both change together.)
            self.open
                .get_mut(id)
                .into_iter()
                .for_each(|open| open.tell(*rank));
        }
        !names.is_empty()
    }

    /// ★ CLOSES THE PLACES THAT NOBODY USED for more than `keep` ticks, a share of the look each time: a call looks at
    /// one place in `turns`, so each place is looked at once in so many calls, and it closes places while `names` last
    /// (what a closing costs is its tiles' names). Returns the tiles that no open place names any more.
    ///
    /// **Example.** The cable to a thousand players is cut. Their eleven thousand places close over the next seconds,
    /// some thousand names a tick, and the players who stay feel nothing.
    pub fn sweep(
        &mut self,
        now: TickId,
        keep: u64,
        (turns, names): (usize, &mut usize),
    ) -> Vec<GroundTile> {
        let share = self.open.len().div_ceil(turns.max(1));
        // (After the last one of the call before, and round to that one.)
        let last = self.seen;
        let after = (last.map_or(Unbounded, Excluded), Unbounded);
        let before = last.into_iter().flat_map(|last| self.open.range(..=last));
        let turn = self.open.range(after).chain(before).take(share);
        let turn: Vec<(PlaceId, TickId, usize)> = turn
            .map(|(id, open)| (*id, open.used, open.place.tiles.len()))
            .collect();
        self.seen = turn.last().map(|(id, ..)| *id);
        let old = turn
            .into_iter()
            .filter(|(_, used, _)| now.0.saturating_sub(used.0) > keep);
        let mut unnamed = Vec::new();
        for (id, _, tiles) in old {
            if *names > 0 {
                *names = names.saturating_sub(tiles);
                unnamed.extend(self.close(id));
            }
        }
        unnamed
    }

    /// ★ CLOSES ONE PLACE; returns the tiles that no open place names any more.
    pub fn close(&mut self, id: PlaceId) -> Vec<GroundTile> {
        let closed = self.open.remove(&id);
        let tiles = closed.iter().flat_map(|open| &open.place.tiles);
        let mut unnamed = Vec::new();
        for tile in tiles {
            let named = self.ranks.entry(*tile).or_default();
            named.retain(|(other, _)| *other != id);
            if named.is_empty() {
                self.ranks.remove(tile);
                unnamed.push(*tile);
            }
        }
        unnamed
    }
}

/// What a reader did with a name that was due.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Look {
    /// The name is done with: the tile went on, or it is not there and its landing will be news.
    Pass,
    /// ★ The name stays due, and the reader goes on to the next one: at its next turn it comes to this one again, in its order (F8-17a; the step 1 plan's §3.127, rule (v)).
    Stays,
    /// The reader stops at this name and comes back to it (its room ended).
    Stop,
}

/// ★ ONE READER OF ONE PLACE: the first rank it did not look at yet, the ranks behind it that landed since or stay due, and how
/// much of the place's news it heard.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Follow {
    id: PlaceId,
    /// The opening of the place that it reads; nought before the place opened.
    opening: u64,
    next: u32,
    again: BTreeSet<u32>,
    heard: usize,
}

impl Follow {
    /// A reader at the first rank of the place `id`, open or not: a place that is closed has nothing due.
    #[must_use]
    pub const fn new(id: PlaceId) -> Follow {
        Follow {
            id,
            opening: 0,
            next: 0,
            again: BTreeSet::new(),
            heard: 0,
        }
    }

    /// The place that it reads.
    #[must_use]
    pub const fn id(&self) -> PlaceId {
        self.id
    }

    /// ★ A MARK THAT GOES AHEAD OF A READER of the same place (F8-17a; the step 1 plan's §3.127, rule (v)): both hear the news, and the mark never stands behind the reader. What the reader handed on
    /// needs no other look. So the first name that is due for the mark is the one at which the reader stopped.
    pub fn goes_with(&mut self, reader: &mut Follow, places: &Places) {
        let _ = reader.hear(places, 0);
        let _ = self.hear(places, 0);
        if self.next < reader.next {
            self.clone_from(reader);
        }
        let comes = |rank: &u32| (*rank >= reader.next) | reader.again.contains(rank);
        self.again.retain(comes);
    }

    /// Whether anything is due, the news heard: a rank not looked at yet, or one that landed behind the reader.
    #[must_use]
    pub fn due(&mut self, places: &Places) -> bool {
        self.hear(places, 0).is_some()
    }

    /// ★ READS ON: hands `look` every name that is due, the lowest rank first, with the place's need, until it stops,
    /// `steps` names were looked at, or nothing is due. Returns how many names it looked at.
    pub fn read(
        &mut self,
        places: &Places,
        steps: usize,
        look: &mut dyn FnMut(GroundTile, u8) -> Look,
    ) -> usize {
        let (mut looked, mut from) = (0, 0);
        while looked < steps {
            let Some((rank, tile, need)) = self.hear(places, from) else {
                break;
            };
            looked += 1;
            let said = look(tile, need);
            if said == Look::Stop {
                break;
            }
            self.again.remove(&rank);
            self.again.extend((said == Look::Stays).then_some(rank));
            from = rank + 1;
            self.next = self.next.max(from);
        }
        looked
    }

    /// Hears the news and names what is due first from the rank `from` on: the lowest rank behind the reader that landed since or stays due, else the next
    /// rank.
    fn hear(&mut self, places: &Places, from: u32) -> Option<(u32, GroundTile, u8)> {
        let open = places.open.get(&self.id)?;
        if (self.opening != open.opening) | (self.heard < open.dropped) {
            // Another opening of the place, or its news started over since: read it from its first rank (what a reader
            // handed on already it passes at a glance).
            (self.opening, self.next, self.heard) = (open.opening, 0, open.told());
            self.again.clear();
        }
        for rank in &open.news[self.heard - open.dropped..] {
            // (A rank that the reader did not come to yet is looked at when it does.)
            if *rank < self.next {
                self.again.insert(*rank);
            }
        }
        self.heard = open.told();
        let again = self.again.range(from..).next();
        let rank = again.copied().unwrap_or(self.next);
        let tile = *open.place.tiles.get(rank as usize)?;
        Some((rank, tile, open.place.need))
    }
}

#[cfg(test)]
mod tests;
