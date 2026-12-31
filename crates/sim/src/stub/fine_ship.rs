//! ★ THE FINE SHIP — the shard's side (the fine ground's way in, B2; rulings B81 Q2–Q3, B85, B86 item 3 and ★ B87: the
//! fine ground reaches EVERY viewer by its distance, whatever realm the viewer stands in; SL3: a realm draws itself,
//! whoever looks). ★ BY PLACES SINCE F8-15d (ruling PH83; the step 1 plan's §3.122).
//!
//! The sim never names the generator: the composition root injects a [`FineTiles`] provider (the shape of
//! [`super::artifact_ship::TileSource`]) once the artifact is here and the fine level applies to the body.
//!
//! WHY BY PLACES. Before, the shard kept one list of tiles for each gateway, made it again from every view at every
//! beat, and walked it at every tick; and its provider held every tile that a view read, decoded, in memory. RUN
//! (release, a flat world of the home planet's size): 0.9 / 20.6 / 363 ms of each tick for 1 / 10 / 100 players who
//! stand still. READ OFF A RUNNING WORLD: 6.3 GB for two players on the home planet. And the first player's whole list
//! went before the second player's first tile. Now, at every tick:
//!
//! 1. **THE STANDS** — ONE PATH for every viewer (ruling B88, the owner: *"one way only — through gateway"*): each
//!    gateway states once a beat the VIEW every session behind it has of this realm (`GatewayToShard::ArtifactWant
//!    { view }`: a direction and a distance from the realm's centre, never a pose entering its simulation, SL2). The
//!    provider names the PLACES that the view reads ([`ViewPlaces`]; `vd_terrain::fine::place`): that is a stand. Equal
//!    views are one stand, and near ones share most of their places. A stand is served for the window keep-alive's
//!    lifetime after its last word (two beats and a tick). What its gateway holds is remembered as long as THE GATEWAY
//!    ITSELF says that it keeps it ([`CopyStatement`]).
//! 2. **THE WORK** — the shard looks the tiles of the open places up in the realm's own store ([`FineTiles::stored`]),
//!    some each tick, and keeps the nearest ones that LACK in a short window, the stands in turn. The provider makes
//!    them ([`FineTiles::tick`]) and writes them to the store. What the store holds is not work, and never stands in
//!    the provider's memory for a view.
//! 3. **THE ANSWER** — the stands of all gateways stand in one line ([`line_of`]), and each one has its turn; a stand's places in their order: every tile that the
//!    gateway's cache for this realm lacks goes there (`BulkAudience::Realm`), its coarsest level first, from the store
//!    to the wire. A tile that lacks is passed over, and its landing is news to every reader that passed it
//!    ([`Follow`]). A stand gets [`FINE_BYTES_PER_S`] a second; the realm, the lane and the store have their own
//!    bounds beside it. ★ A TICK WAITS FOR NO DISK (F8-17a, §3.127, rules (b), (c) and (v)): at a tile that the store's memory does not hold the stand
//!    waits for a later tick. Behind the answers the ones whose turn is next ask for what they send at it: two ticks of each one's pace, and all together as much as the
//!    provider holds for them. So a stand waits once and not at each tile, and nothing that was read has to go before somebody takes it.
//!
//! So a tick costs what is new: a view over another cell, a tile that landed, a part that goes. A player who stands
//! still costs its own statement, once a beat.
//!
//! Nothing crosses UPWARD and no pose leaves this realm (SL2).
//!
//! ★ NO HOLE, BY THE GATEWAY'S OWN WORD (F8-15d). Each tile goes to a gateway once, so the shard must know whether what
//! it sent is still there. After the views of a tick the gateway says of its own copy when it is, for how long it keeps
//! a ground after the last view that reads it, and which copy it speaks for. A view stands between two of these
//! statements, so it was said between their two ticks ([`Stand`]). Where the last word that named a place can be older
//! than the gateway keeps it, the place's reader begins anew, and a tile that no other reader surely holds counts as
//! not sent ([`FineGateway::holds`]). Where the gateway speaks for another copy, its whole record starts over. Neither
//! the shard's own clock nor its own settings enter that, and a word that is lost only makes the time longer: a tile
//! goes once more, and it never lacks. It stands on one thing: the lane between the two keeps the order of the words.
//!
//! **Example.** The cable between two computers is cut for a minute, and a pilot flies from the spaceport to the
//! mountains and back meanwhile. The words of that minute come all at once. Between the two that name the spaceport the
//! gateway's tick moved by a minute, so the spaceport's tiles go again.
//!
//! **Example.** A pilot aboard a hull 10 m over the home belt and a walker beside it are two views from one gateway,
//! and they read the same eleven places. The planet's shard makes the lists once, finds two tiles of the 16 m level
//! that its store lacks, has them made, and sends the gateway each other tile once.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;

use bevy_ecs::prelude::*;
use vd_core::collections::DetHashMap;
use vd_core::ground_place::{Follow, GroundTile, Look, Place, PlaceId, Places};
use vd_core::{NodeId, TickId};
use vd_wire::session_flow::{ArtifactView, BulkAudience, CopyStatement};

use super::artifact_ship::ArtifactWants;
use super::config::{a_tick, window_ttl_ticks};
use super::exterior::RealmStore;
use super::{RealmAuthority, StubConfig, StubStats};
use crate::io::{Bytes, Store};
use crate::runtime::{ClockSample, OutboundBox, bulk_weight};

/// ★ THE PACE OF A STAND: how many bytes of ground one view's places are answered in a second, of plants (B386–B391) as
/// many more, and a gateway of the realm's far record (ruling B116 part 2; B398's far ground) as many: 5 MiB, the pace of
/// one session (ruling B86 item 8), which is also what the gateway sends one client. In BYTES, not parts (ruling B88): a
/// far tile's coarse level is one small part, and a pace of eight parts a tick spent a whole tick on eight such parts. A
/// stated pace, never a cap: every part arrives. ★ A stand's and not a gateway's since F8-15d.
///
/// ★ A PACE IS SO MUCH A SECOND (F8-17a, §3.127, rule (e)). It was so much a tick, so a computer that ticks fifty times a
/// second sent two and a half times as much as one that ticks twenty times.
///
/// **Example.** A pilot at 1 km/s takes 0.93 MB of ground a second (RUN), however often the planet's computer ticks.
pub const FINE_BYTES_PER_S: usize = 5 << 20;

/// ★ THE REALM'S OWN PACE (F8-15d): how many bytes all gateways together are sent in a second: 160 MiB, 1.3 Gbit. RUN
/// (release, the whole shard on the owner's machine, F8-17a's acceptance reading): at this pace a tick of 50 ms takes 9 ms in the middle
/// and 13 for one tick in a hundred, a tick of 20 ms takes 4 and 8. So the ground takes a fifth of the ticks where it goes at its whole pace.
///
/// **Example.** A hundred and thirty pilots fly at 1 km/s, each over a valley of its own, with its plants (1.25 MB a second each).
pub const GROUND_BYTES_PER_S: usize = 160 << 20;

/// ★ How many bytes are read from the store for each one that goes: a tile is read whole for each group of its levels (RUN: that pilot takes 1.25 MB a second, and 2.8 MB are read).
pub const READ_FOR_SENT: usize = 3;

/// ★ How many bytes a second's answers read from the store.
pub const GROUND_READ_PER_S: usize = READ_FOR_SENT * GROUND_BYTES_PER_S;

/// ★ HOW FAR AHEAD OF A STAND ITS GROUND IS READ (F8-17a, rule (c)): what so many ticks of its pace send. The answers of a disk take a tick or two.
pub const TICKS_AHEAD: usize = 2;

/// How many names the mark ahead of a stand looks at in a tick, for its ground and for its plants: behind its stop a view can name two thousand tiles that
/// the gateway holds.
pub const NAMES_AHEAD: usize = 256;

/// ★ How many names the readers look at in a second, all together: a new place's list is walked by the letting go, by the reader and by the
/// mark ahead, over several ticks where it is long. A name costs 0.05 to 0.25 µs (RUN, release), so this is a tenth of the ticks at most.
///
/// **Example.** A hundred and sixty pilots at 1 km/s: each one's view names some six hundred tiles anew twice a second, so four hundred
/// and sixty thousand names a second in all. (With half of this budget, and the marks ahead in it, their ground came late.)
pub const STEPS_PER_S: usize = 20 * 32_768;

/// ★ How many names the marks ahead look at in a second, all together (rule (v)): as many as the readers, and a number of their own, so a crowd whose new lists take all of the
/// readers' steps asks for what goes out next all the same.
pub const MARKS_PER_S: usize = STEPS_PER_S;

/// ★ How many names the census looks at in a second (what the store lacks, for the work).
pub const CENSUS_STEPS_PER_S: usize = 20 * 4_096;

/// A look into the store counts as so many names: RUN 0.6 µs for a row that is not there, 3 µs for one that is.
const LOOK_STEPS: usize = 16;

/// How many plants records the window holds: the provider makes one at a time, and the next one's ground loads
/// meanwhile.
const PLANTS_WINDOW: usize = 2;

/// ★ How many names of places the realm forgets in a second, all gateways together: when a gateway with a thousand
/// players dies, their places close over some seconds. A stand that waits for it is not served, and a word that names
/// it again is dated all the same.
pub const FORGET_NAMES_PER_S: usize = 20 * 8_192;

/// The level a gateway holds nothing of a record from: past the coarsest.
pub const NONE_HELD: u8 = u8::MAX;

/// A fine tile's name on this side of the seam: its fine level's number (the record's `level` byte: 1 the 128 m level, 2
/// the 16 m level), its face and its index there (ruling B95: one machinery for every level).
pub type FineName = GroundTile;

/// ★ WHICH OF A TILE'S TWO RECORDS: its ground, or its plants (its plane, its standing trees and its rocks; B386–B391).
/// One machinery serves both.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Ground,
    Plants,
}

impl Kind {
    /// The level that a place read at `need` takes a record of this kind at: a tile's plants always come whole.
    const fn need(self, need: u8) -> u8 {
        match self {
            Kind::Ground => need,
            Kind::Plants => 0,
        }
    }
}

/// The two in the order in which a stand takes them.
const KINDS: [Kind; 2] = [Kind::Ground, Kind::Plants];

/// A record's name: its tile and which of the tile's two.
pub type RecordName = (GroundTile, Kind);

/// ★ WHAT A VIEW READS, by places (`vd_terrain::fine::place`): the ground's places in the order they are served, each
/// with the finest mean level that it is read at (nought: the tile read whole), and the places whose plants it takes. A
/// view too far away for any fine tile reads no place, and its gateway still gets the realm's far record.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct ViewPlaces {
    pub ground: Vec<(PlaceId, u8)>,
    pub plants: Vec<PlaceId>,
}

impl ViewPlaces {
    /// Its places in their order, each with the kind of record that it is read for.
    fn reads(&self) -> impl Iterator<Item = (PlaceId, Kind)> {
        let ground = self.ground.iter().map(|(id, _)| (*id, Kind::Ground));
        ground.chain(self.plants.iter().map(|id| (*id, Kind::Plants)))
    }

    /// Its places for one kind of record, in their order.
    fn of(&self, kind: Kind) -> Vec<PlaceId> {
        let mine = self.reads().filter(|(_, read)| *read == kind);
        mine.map(|(id, _)| id).collect()
    }

    /// Its places on one errand of the work, in their order, each with the level that it takes the records at.
    fn on(&self, errand: Errand) -> Vec<(PlaceId, u8)> {
        let all: Vec<(PlaceId, u8)> = match errand.kind() {
            Kind::Ground => self.ground.clone(),
            Kind::Plants => self.plants.iter().map(|id| (*id, 0)).collect(),
        };
        let mine = all.into_iter().filter(|(_, need)| errand.takes(*need));
        mine.collect()
    }
}

/// A stand's name: every reader and every round that holds it shares one list.
type Names = Arc<ViewPlaces>;

/// ★ WHAT THE REALM HAS OF A RECORD: the finest level that it can send now ([`NONE_HELD`] where it has nothing), and
/// whether the work can never make what lacks (its solve was refused).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stored {
    pub finest: u8,
    pub never: bool,
}

impl Stored {
    /// Nothing is here, and the work can make it.
    pub const NOTHING: Stored = Stored {
        finest: NONE_HELD,
        never: false,
    };

    /// Whether the work has to make the record for a view that reads it at `need`.
    const fn lacks(self, need: u8) -> bool {
        (self.finest > need) & !self.never
    }
}

/// ★ A STORED RECORD THAT DOES NOT READ. The provider makes it again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Unread;

/// ★ A RECORD ON ITS WAY to one gateway: the wire's messages of the levels that the gateway lacks, handed out one at a
/// time. ★ THE GROUND GOES AS ONE RECORD FOR EACH LEVEL, the coarsest level first, each record's parts in their order:
/// the gateway files a record under the one level that its label names, and gives a session the coarsest level that the
/// session lacks first.
pub trait Cargo: std::fmt::Debug + Send + Sync {
    /// The next message; `None` after the last one.
    ///
    /// # Errors
    /// The rest of the record does not read: it lacks from now on, and all of it goes again once it is made.
    fn next(&mut self, store: Option<&dyn Store>) -> Result<Option<Bytes>, Unread>;
}

/// ★ WHAT A RECORD GIVES THAT IS OPENED FOR A GATEWAY.
#[derive(Debug)]
pub enum Opened {
    /// The record on its way, and the bytes that the read took from the store.
    Cargo(Box<dyn Cargo>, usize),
    /// It is not at hand: a later tick has it (F8-17a).
    NotYet,
    /// It does not read: it lacks from now on.
    Lacks,
}

/// ★ THE WORK THAT THE VIEWS ASK FOR NOW: the window of what lacks, the first to make first.
pub struct GroundWork<'a> {
    /// The tiles whose ground lacks, each with the finest level that a served view reads it at: nought is the tile read
    /// whole. Either whole tiles alone, or, when none of them lacks, the coarser copies (ruling B92).
    pub ground: &'a [(GroundTile, u8)],
    /// The tiles whose plants lack.
    pub plants: &'a [GroundTile],
    /// The finest level that an open place's name states for a tile ([`Place::need`]; a place that is read for its
    /// plants alone states nought, because plants stand on the whole tile's ground), and `None` where no open place
    /// names it: for what the work makes of its own accord, and for what a shard with no store holds.
    pub finest: &'a dyn Fn(GroundTile) -> Option<u8>,
    /// Whether anybody reads a tile of the realm now.
    pub viewed: bool,
    /// The nearest tile of a view, once one is known: where the work's own idle round begins.
    pub anchor: Option<GroundTile>,
    /// ★ Whether the realm steps its bodies now: a paused realm does not (F8-3), and it lets go of none of their
    /// ground.
    pub steps: bool,
}

/// The provider of the fine tiles' bytes and their work, injected by the composition root; the sim reads bytes.
pub trait FineTiles: Send + Sync {
    /// ★ THE PLACES that a view reads (the realm's own frame): cheap, the lists come by [`Self::place`].
    fn places(&self, view: &ArtifactView) -> ViewPlaces;
    /// A place's list, by a name that [`Self::places`] gave.
    fn place(&self, id: PlaceId) -> Place;
    /// How many tiles that lack the work looks at at one time.
    fn window(&self) -> usize;
    /// ★ THE WORK, once a tick before the answers: what the workers made is written to `store` (this realm's own, when
    /// it has one) and the next work begins. Returns each record that the realm can send from now on, with what it has
    /// of it, each one that it can never make, and each one that it took back ([`Stored::NOTHING`]).
    fn tick(
        &self,
        store: Option<&mut dyn Store>,
        work: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)>;
    /// What the realm has of a record now: a look into its store, or into what it made and the store does not show yet.
    /// ★ `None` where the disk is asked: the answer is news of a later [`Self::tick`].
    fn stored(&self, store: Option<&dyn Store>, record: RecordName) -> Option<Stored>;
    /// ★ THE LEVELS `to` UP TO (not including) `held` of a record that the realm has, as a cargo; `held` is
    /// [`NONE_HELD`] for the levels to the coarsest. ★ The disk is not asked for a record that is not at hand (F8-17a, rule (v)): [`Self::ahead`] asks, in the
    /// order of the turns.
    fn read(&self, store: Option<&dyn Store>, record: RecordName, held: u8, to: u8) -> Opened;
    /// ★ How many bytes of records the provider holds for those who are served next, where others than the tick read the realm's store (F8-17a, rule (v)); nought
    /// where the tick reads it.
    fn room_ahead(&self) -> usize {
        0
    }
    /// ★ These levels of a record go out soon: they are read ahead. Returns about how many bytes of them go, and how many
    /// are read for them; nought where the realm has none.
    fn ahead(
        &self,
        _store: Option<&dyn Store>,
        _record: RecordName,
        _held: u8,
        _to: u8,
    ) -> (usize, usize) {
        (0, 0)
    }
    /// No open place names these tiles any more: what only the memory holds of them may go.
    fn forget(&self, tiles: &[GroundTile]);
    /// ★ THE FAR LAKES' PARTS (ruling B116 part 2): the realm's far lake list, each part encoded as the wire's
    /// `BulkMsg::ArtifactLakes`; `None` until the provider has folded every lake's tiles.
    fn far_lakes(&self) -> Option<Arc<[Bytes]>>;
}

/// The injected provider: `None` until the artifact is here and the fine level applies (a dry body, a body still
/// solving, a test rig).
#[derive(Resource, Default)]
pub struct FineSource(pub Option<Box<dyn FineTiles>>);

impl std::fmt::Debug for FineSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FineSource")
            .field("present", &self.0.is_some())
            .finish()
    }
}

/// One stand of a gateway: when the realm heard its last word, by the realm's own clock; and whether it is served now.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Stand {
    heard: TickId,
    /// The gateway said that word at `since` at the earliest and at `said` at the latest, by its own clock: the ticks
    /// of its statements before the word and after it. And it said it for this copy of the ground.
    since: TickId,
    said: TickId,
    copy: u64,
    awake: bool,
}

/// One reader of a gateway: the stands that read the place for one kind of record, and how far the reader is; `None`
/// until it begins the place's list (anew).
///
/// ★ And how far the place's names were looked at ahead of it (F8-17a, rule (v)). A name that did not go yet stays due for the mark. So the mark looks at each name once, and at each tick it asks again for
/// what did not go: what had to leave the provider's memory meanwhile is read once more. The first name that is due for it is the one at which the reader stops ([`Follow::goes_with`]), so nobody waits for a tile
/// that nobody asks for.
#[derive(Debug, Default)]
struct Reader {
    stands: BTreeSet<Names>,
    follow: Option<Follow>,
    mark: Option<Follow>,
}

/// ★ A STAND'S PLACE IN THE LINE of all that wait for their ground ([`line_of`]), how much of its turn it had (in bytes read, [`May::reads`]), and for how many ticks it has
/// had nothing ([`StubStats::fine_longest_wait`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Turn {
    place: u64,
    spent: usize,
    waits: u64,
}

/// ★ WHAT ONE GATEWAY'S LANE TAKES IN THIS TICK ([`OutboundBox::bulk_room`]), and how much may be read ahead for it: what it takes while a record that was read ahead
/// waits (F8-17a, rule (v)). So the players at the end of a slow line hold little of what the others wait for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Lane {
    room: usize,
    ahead: usize,
}

/// A record on its way, and the finest level that it brings.
#[derive(Debug)]
struct OnWay {
    cargo: Box<dyn Cargo>,
    to: u8,
}

/// ★ ONE GATEWAY'S FINE RECORD (ruling B87; by places since F8-15d): the views that its sessions stated since the last
/// tick, the stands that they made, one reader for each place of them, and what the gateway's cache holds.
#[derive(Debug, Default)]
pub struct FineGateway {
    /// The words that came since the last tick, in their order: the sessions' views, and the gateway's statements.
    pub views: Vec<ArtifactView>,
    /// ★ The gateway's newest statement of its own copy, and when it came, by the realm's own clock.
    stated: CopyStatement,
    heard: TickId,
    /// The views that came after it. The next statement says until when they were said.
    open: Vec<ArtifactView>,
    stands: BTreeMap<Names, Stand>,
    /// The stand that the look for old ones came to; the next tick goes on after it.
    seen: Option<Names>,
    /// ★ The stands that can have something due, each with its place in the line.
    due: BTreeMap<Names, Turn>,
    lane: Lane,
    readers: BTreeMap<(PlaceId, Kind), Reader>,
    /// The finest level of each record that went out whole. (A hashed map, as [`OpenGround::facts`]: it is asked by the record alone, for
    /// each name of each view.)
    pub sent: DetHashMap<RecordName, u8>,
    on_way: BTreeMap<RecordName, OnWay>,
    /// ★ How many of the realm's far record's parts went to this gateway (ruling B116 part 2; B398's far ground), and
    /// which record they are of.
    pub far_next: usize,
    far_sent: Option<Arc<[Bytes]>>,
}

#[cfg(test)]
thread_local! {
    /// How often it was asked whether a gateway holds a place (the gate of its cost, G-LET-GO-ONCE).
    pub(in crate::stub) static ASKED_HOLDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// How many names the marks ahead looked at (the gate of their cost, G-MARK-ONCE).
    pub(in crate::stub) static MARKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl FineGateway {
    /// One word of the gateway: a session's view, or its own statement.
    pub fn state(&mut self, view: ArtifactView) {
        self.views.push(view);
    }

    /// How many stands are served now, and how many are remembered.
    #[must_use]
    pub fn stands(&self) -> (usize, usize) {
        let awake = self.stands.values().filter(|stand| stand.awake);
        (awake.count(), self.stands.len())
    }

    /// Whether a reader of this gateway names the record's tile (the exact check of [`OpenGround`] alone asks).
    #[cfg(test)]
    fn reads(&self, places: &Places, (tile, kind): RecordName) -> bool {
        places
            .naming(tile)
            .any(|(id, _)| self.readers.contains_key(&(id, kind)))
    }

    /// ★ WHETHER THE GATEWAY SURELY KEPT A STAND'S GROUND until its newest statement: the stand's last word was said
    /// for the copy that the gateway speaks for, and not longer ago than the gateway keeps a ground, however late it
    /// was said.
    fn kept(&self, stand: &Stand) -> bool {
        let ago = self.stated.at.0.saturating_sub(stand.since.0);
        (stand.copy == self.stated.copy) & (ago <= self.stated.kept)
    }

    /// Whether somebody looks from a stand at the tick `now` of the realm: its last word is of the gateway's copy, and
    /// not older than a `hold` by either clock.
    fn looks_from(&self, stand: &Stand, (now, hold): (TickId, u64)) -> bool {
        let quiet = now.0.saturating_sub(stand.heard.0);
        let ago = self.stated.at.0.saturating_sub(stand.said.0);
        (stand.copy == self.stated.copy) & (quiet.max(ago) <= hold)
    }

    /// ★ WHETHER THE GATEWAY SURELY HOLDS what it was sent of a place for a kind of record: the reader began the
    /// place's list, and the gateway surely kept the ground of a stand that reads it.
    fn holds(&self, read: (PlaceId, Kind)) -> bool {
        #[cfg(test)]
        ASKED_HOLDS.with(|asked| asked.set(asked.get() + 1));
        let reader = self.readers.get(&read);
        let begun = reader.filter(|reader| reader.follow.is_some());
        let stands = begun.into_iter().flat_map(|reader| &reader.stands);
        let mut stands = stands.filter_map(|names| self.stands.get(names));
        stands.any(|stand| self.kept(stand))
    }

    /// ★ WHAT WAS SENT OF A PLACE'S TILES IS FORGOTTEN, but for the tiles that another place names which the gateway
    /// surely holds. How many names it went over. ★ The mark ahead begins the place's list anew with the reader (rule (v)): it passed over what the gateway held then, and some of that is forgotten now.
    ///
    /// ★ WHETHER THE GATEWAY HOLDS A PLACE IS ASKED ONCE for each place, and the one that kept the last tile is looked for first (F8-17a): the
    /// next cell of a flight has nearly the tiles of the one before. RUN (release, 160 pilots at 1 km/s, 20 ticks a second): this pass took
    /// 44 % of the planet's tick.
    fn let_go(&mut self, places: &Places, (id, kind): (PlaceId, Kind)) -> usize {
        // (A place that never opened sent nothing.)
        let place = places.get(id);
        let mut held: BTreeMap<PlaceId, bool> = BTreeMap::new();
        let mut last = None;
        for tile in place.iter().flat_map(|place| &place.tiles) {
            let record = (*tile, kind);
            if !self.sent.contains_key(&record) & !self.on_way.contains_key(&record) {
                continue;
            }
            let mut named = places.naming(*tile).map(|(other, _)| other).rev();
            let keeper = named.clone().find(|other| last == Some(*other));
            let keeper = keeper.or_else(|| {
                named.find(|other| {
                    let holds = || self.holds((*other, kind));
                    *held.entry(*other).or_insert_with(holds)
                })
            });
            last = keeper.or(last);
            if keeper.is_none() {
                self.sent.remove(&record);
                self.on_way.remove(&record);
            }
        }
        // (A stand that leaves takes its reader along.)
        if let Some(reader) = self.readers.get_mut(&(id, kind)) {
            reader.mark = None;
        }
        place.map_or(0, |place| place.tiles.len())
    }

    /// The served stands that read a place for a kind of record.
    fn awake_readers(&self, read: (PlaceId, Kind)) -> impl Iterator<Item = &Names> {
        let readers = self.readers.get(&read).into_iter().flat_map(|r| &r.stands);
        readers.filter(|names| self.stands.get(*names).is_some_and(|stand| stand.awake))
    }

    /// Each of them can have something due from now on.
    fn is_news_to(&mut self, read: (PlaceId, Kind), last: &mut u64) {
        let readers: Vec<Names> = self.awake_readers(read).cloned().collect();
        for names in readers {
            self.joins(names, last);
        }
    }

    /// A stand has something due: it stands behind the `last` one of the line, where it does not stand there already.
    fn joins(&mut self, names: Names, last: &mut u64) {
        self.due.entry(names).or_insert_with(|| {
            *last += 1;
            Turn {
                place: *last,
                ..Turn::default()
            }
        });
    }

    /// One tick more in which a stand of the line waits. For how many it has had nothing.
    fn waits(&mut self, names: &Names) -> u64 {
        let turn = self.due.entry(Arc::clone(names)).or_default();
        turn.waits += 1;
        turn.waits
    }
}

/// ★ THE CENSUS OF ONE PLACE for one kind of record, all gateways together: the first rank that it did not look at yet,
/// the ranks before it whose record the realm lacks, how many stands read the place, and how many of them are served
/// now.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Census {
    next: usize,
    lacking: BTreeSet<u32>,
    stands: usize,
    awake: usize,
}

/// ★ WHAT THE WORK IS SENT FOR, in this order: the tiles read whole, the coarser copies, the plants. The copies only
/// when no whole tile lacks (ruling B92: a copy's solve costs as much as a whole tile's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Errand {
    Whole,
    Copies,
    Plants,
}

impl Errand {
    const ALL: [Errand; 3] = [Errand::Whole, Errand::Copies, Errand::Plants];

    const fn kind(self) -> Kind {
        match self {
            Errand::Whole | Errand::Copies => Kind::Ground,
            Errand::Plants => Kind::Plants,
        }
    }

    /// Whether a place read at `need` is of this errand.
    const fn takes(self, need: u8) -> bool {
        match self {
            Errand::Whole | Errand::Plants => need == 0,
            Errand::Copies => need > 0,
        }
    }

    /// How many tiles its window holds.
    fn room(self, source: &dyn FineTiles) -> usize {
        match self {
            Errand::Whole | Errand::Copies => source.window(),
            Errand::Plants => PLANTS_WINDOW,
        }
    }
}

/// One stand of all: its gateway and its name.
type Who = (NodeId, Names);

/// ★ ONE ERRAND'S ROUND: the served stands that can lack a tile which the window does not hold, the one that was asked
/// last, and the window: the tiles that lack, the first to make first.
#[derive(Debug, Default)]
struct Round {
    seeking: BTreeSet<Who>,
    turn: Option<Who>,
    window: Vec<GroundTile>,
}

impl Round {
    /// The next stand in turn: the one after the last, the first where none is.
    fn next(&mut self) -> Option<Who> {
        let last = self.turn.take();
        let after = last.and_then(|last| {
            let mut after = self.seeking.range((Excluded(last), Unbounded));
            after.next().cloned()
        });
        self.turn = after.or_else(|| self.seeking.first().cloned());
        self.turn.clone()
    }
}

/// ★ THE REALM'S OPEN GROUND (F8-15d), one for all gateways: the places that their stands read, what the realm has of
/// the records there as far as it looked, and the rounds of the work.
#[derive(Resource, Debug, Default)]
pub struct OpenGround {
    places: Places,
    /// `None`: the disk is asked, and the answer is news.
    facts: DetHashMap<RecordName, Option<Stored>>,
    census: BTreeMap<(PlaceId, Kind), Census>,
    rounds: [Round; 3],
    /// Whether a window can hold a tile that no served view lacks any more.
    stale: bool,
    /// How many served stands read a place.
    viewed: usize,
    /// ★ The last place that was given in the line of the stands that have something due ([`line_of`]).
    last: u64,
}

/// What one tick's answers may still do, all gateways together.
struct Left {
    send: usize,
    read: usize,
    steps: usize,
    /// ★ What the marks ahead may do: how many names they look at, and how many bytes the records may have that the stands want next.
    marks: usize,
    ahead: usize,
}

impl OpenGround {
    /// How many places are open.
    #[must_use]
    pub fn open_places(&self) -> usize {
        self.places.len()
    }

    /// How many records the realm looked up for the open places.
    #[must_use]
    pub fn looked_up(&self) -> usize {
        self.facts.len()
    }

    /// ★ THE WORDS OF ONE GATEWAY BECOME STANDS, in their order. The views wait for the gateway's next statement, which
    /// says until when they were said; a view that names the places of a stand of today is that stand again.
    ///
    /// Three kinds of views become no stand. Those before a statement of ANOTHER COPY: they were said for a copy that
    /// is gone. Those of a CABLE CUT, whose words come all at once, where the gateway said them longer than a hold
    /// before its newest word: nobody stands there any more. And those that no statement follows for a hold. The
    /// gateway says each view again at its next beat, so none of them costs more than a beat.
    ///
    /// ★ A STAND THAT IS KNOWN TAKES THE DATE OF EACH WORD, however old: the gateway kept its ground from word to word.
    /// Before, a computer that hung for seven and a half seconds passed over all the words but the last ones, and sent
    /// the whole ground of a pilot who stood still once more (a review found it; RUN).
    fn stand(
        &mut self,
        (node, g): (NodeId, &mut FineGateway),
        source: &dyn FineTiles,
        (now, hold): (TickId, u64),
    ) {
        let words = std::mem::take(&mut g.views);
        let newest = words.iter().rev().find_map(ArtifactView::statement);
        let mut said = BTreeSet::new();
        for word in words {
            let Some(stated) = word.statement() else {
                g.open.push(word);
                continue;
            };
            let before = std::mem::replace(&mut g.stated, stated);
            g.heard = now;
            let views = std::mem::take(&mut g.open);
            if before.copy != stated.copy {
                self.start_over((node, g));
                continue;
            }
            let ago = newest.map_or(0, |newest| newest.at.0.saturating_sub(stated.at.0));
            for view in &views {
                let names = source.places(view);
                let known = g.stands.get_key_value(&names);
                if known.is_none() & (ago > hold) {
                    continue;
                }
                let names = known.map_or_else(|| Arc::new(names), |(names, _)| Arc::clone(names));
                self.hear(g, &names);
                let stand = g.stands.entry(Arc::clone(&names)).or_default();
                *stand = Stand {
                    heard: now,
                    since: before.at,
                    said: stated.at,
                    copy: stated.copy,
                    awake: stand.awake,
                };
                said.insert(names);
            }
        }
        for names in said {
            let stand = g.stands.get(&names).copied().unwrap_or_default();
            if !stand.awake & g.looks_from(&stand, (now, hold)) {
                self.wake((node, g), &names);
            }
        }
        if now.0.saturating_sub(g.heard.0) > hold {
            g.open.clear();
        }
    }

    /// ★ ANOTHER COPY OF THE GROUND at the gateway: what was sent went to the one before, so the record starts over,
    /// and nobody is served before the next views come. The stands of the copy before go with their time.
    fn start_over(&mut self, (node, g): (NodeId, &mut FineGateway)) {
        let awake = g.stands.iter().filter(|(_, stand)| stand.awake);
        let awake: Vec<Names> = awake.map(|(names, _)| Arc::clone(names)).collect();
        for names in awake {
            self.sleep((node, g), &names);
        }
        g.sent.clear();
        g.on_way.clear();
        g.far_next = 0;
    }

    /// ★ A WORD NAMES A STAND, new or known, before the word is dated. A new stand gets its readers and its place in
    /// each census. Where the gateway can have let a place go since its last word, its reader begins the list anew.
    fn hear(&mut self, g: &mut FineGateway, names: &Names) {
        let known = g.stands.get(names).copied();
        if known.is_some_and(|stand| g.kept(&stand)) {
            return;
        }
        for read in names.reads() {
            if !g.holds(read) {
                g.is_news_to(read, &mut self.last);
                let reader = g.readers.entry(read).or_default();
                *reader = Reader {
                    stands: std::mem::take(&mut reader.stands),
                    ..Reader::default()
                };
            }
            if known.is_none() {
                let reader = g.readers.entry(read).or_default();
                reader.stands.insert(Arc::clone(names));
                self.census.entry(read).or_default().stands += 1;
            }
        }
    }

    /// A stand is served from now on.
    fn wake(&mut self, (node, g): (NodeId, &mut FineGateway), names: &Names) {
        g.stands.entry(Arc::clone(names)).or_default().awake = true;
        g.joins(Arc::clone(names), &mut self.last);
        for round in &mut self.rounds {
            round.seeking.insert((node, Arc::clone(names)));
        }
        for read in names.reads() {
            self.census.entry(read).or_default().awake += 1;
        }
        self.viewed += usize::from(names.reads().next().is_some());
    }

    /// A stand is served no more: what it alone lacks leaves the windows.
    fn sleep(&mut self, (node, g): (NodeId, &mut FineGateway), names: &Names) {
        g.stands.entry(Arc::clone(names)).or_default().awake = false;
        g.due.remove(names);
        let who = (node, Arc::clone(names));
        for round in &mut self.rounds {
            round.seeking.remove(&who);
        }
        for read in names.reads() {
            self.census.entry(read).or_default().awake -= 1;
        }
        self.viewed -= usize::from(names.reads().next().is_some());
        self.stale = true;
    }

    /// ★ THE STANDS GROW OLD: each tick looks at a share of the gateway's stands, each one once a beat. One that nobody
    /// named for a hold is served no more. One whose ground the gateway can have let go is forgotten, and so is one of
    /// a gateway that says nothing for so long; as far as the tick's `names` last.
    fn age(
        &mut self,
        (node, g): (NodeId, &mut FineGateway),
        source: &dyn FineTiles,
        (now, hold): (TickId, u64),
        names_left: &mut usize,
    ) {
        let beat = hold.div_ceil(2) as usize;
        let share = g.stands.len().div_ceil(beat);
        let from = g.seen.take();
        let from = from.as_deref().map_or(Unbounded, Excluded);
        let turn = g
            .stands
            .range::<ViewPlaces, _>((from, Unbounded))
            .take(share);
        let turn: Vec<(Names, Stand)> = turn
            .map(|(names, stand)| (Arc::clone(names), *stand))
            .collect();
        // (Short of its share, the look came to the end: the next tick begins at the first stand again.)
        let last = turn.last().filter(|_| turn.len() == share);
        g.seen = last.map(|(names, _)| Arc::clone(names));
        for (names, stand) in turn {
            let quiet = now.0.saturating_sub(stand.heard.0);
            let leaves = (quiet > g.stated.kept) | !g.kept(&stand);
            if stand.awake & (leaves | !g.looks_from(&stand, (now, hold))) {
                self.sleep((node, g), &names);
            }
            if leaves & (*names_left > 0) {
                let forgot = self.leave(g, &names, source);
                *names_left = names_left.saturating_sub(forgot);
            }
        }
    }

    /// ★ A STAND LEAVES, and with it the readers that no other stand of its gateway shares. What the realm remembers of
    /// a tile that none of its readers names is forgotten, and a place that no gateway reads closes. How many names it
    /// went over.
    fn leave(&mut self, g: &mut FineGateway, names: &Names, source: &dyn FineTiles) -> usize {
        g.stands.remove(names);
        let mut forgot = 0;
        for read in names.reads() {
            let reader = g.readers.entry(read).or_default();
            reader.stands.remove(names);
            if reader.stands.is_empty() {
                g.readers.remove(&read);
                forgot += g.let_go(&self.places, read);
            }
            let census = self.census.entry(read).or_default();
            census.stands -= 1;
            if census.stands == 0 {
                self.census.remove(&read);
                self.close(read.0, source);
            }
        }
        forgot
    }

    /// A place closes where no stand reads it for any kind of record, and with it what the realm knew of the tiles that
    /// no open place names.
    fn close(&mut self, id: PlaceId, source: &dyn FineTiles) {
        let mut read = [Kind::Ground, Kind::Plants].into_iter();
        if read.any(|kind| self.census.contains_key(&(id, kind))) {
            return;
        }
        let gone = self.places.close(id);
        for tile in &gone {
            self.facts.remove(&(*tile, Kind::Ground));
            self.facts.remove(&(*tile, Kind::Plants));
        }
        source.forget(&gone);
    }

    /// ★ THE WINDOWS FILLED: what no served stand lacks any more leaves them, then each errand's stands in turn put in
    /// their nearest tile that lacks. The copies only where no whole tile lacks.
    ///
    /// **Example.** A pilot lands on ground that nobody saw before while a walker stands in a valley whose far hills
    /// lack: the window holds the tiles round the pilot, the nearest first; when they are made, the walker's hills
    /// come.
    fn seek(&mut self, from: (&dyn FineTiles, Option<&dyn Store>), now: TickId, mut steps: usize) {
        if std::mem::take(&mut self.stale) {
            for errand in Errand::ALL {
                let window = std::mem::take(&mut self.rounds[errand as usize].window);
                let stays = |tile: &GroundTile| self.lacks(errand, *tile).is_some();
                let window = window.into_iter().filter(stays).collect();
                self.rounds[errand as usize].window = window;
            }
        }
        self.fill(Errand::Whole, from, now, &mut steps);
        // (Out of steps, a whole tile can lack further on.)
        if self.rounds[Errand::Whole as usize].window.is_empty() & (steps > 0) {
            self.fill(Errand::Copies, from, now, &mut steps);
        }
        self.fill(Errand::Plants, from, now, &mut steps);
    }

    /// The stands in turn, each one its nearest lacking tile, while the window has room and `steps` last. A stand that
    /// has none leaves the round: it comes back when it wakes, or when a record of its places breaks.
    fn fill(
        &mut self,
        errand: Errand,
        from: (&dyn FineTiles, Option<&dyn Store>),
        now: TickId,
        steps: &mut usize,
    ) {
        let room = errand.room(from.0);
        while (self.rounds[errand as usize].window.len() < room) & (*steps > 0) {
            let Some(who) = self.rounds[errand as usize].next() else {
                return;
            };
            let found = self.next_lacking(errand, &who.1, from, now, steps);
            let round = &mut self.rounds[errand as usize];
            match found {
                Some(tile) => round.window.push(tile),
                // (It goes on there at a later tick.)
                None if *steps == 0 => {}
                None => {
                    round.seeking.remove(&who);
                }
            }
        }
    }

    /// ★ THE NEXT TILE THAT LACKS in a stand's places of one errand, in their order, and that the window does not hold:
    /// one that the census found before, else it walks on, as far as `steps` go.
    fn next_lacking(
        &mut self,
        errand: Errand,
        names: &ViewPlaces,
        (source, store): (&dyn FineTiles, Option<&dyn Store>),
        now: TickId,
        steps: &mut usize,
    ) -> Option<GroundTile> {
        let kind = errand.kind();
        let window = &self.rounds[errand as usize].window;
        for (id, need) in names.on(errand) {
            let (place, cost) = open(&mut self.places, id, source, now);
            *steps = steps.saturating_sub(cost);
            let census = self.census.entry((id, kind)).or_default();
            let ranks = census.lacking.iter();
            let lacking = ranks.filter_map(|rank| place.tiles.get(*rank as usize));
            if let Some(tile) = lacking.copied().find(|tile| !window.contains(tile)) {
                return Some(tile);
            }
            while let Some(tile) = place.tiles.get(census.next).filter(|_| *steps > 0) {
                let (stored, cost) = look_up(&mut self.facts, (*tile, kind), source, store);
                *steps = steps.saturating_sub(1 + cost);
                let rank = census.next as u32;
                census.next += 1;
                // (What the disk is asked for is counted when it answers.)
                if stored.is_some_and(|stored| stored.lacks(need)) {
                    census.lacking.insert(rank);
                    if !window.contains(tile) {
                        return Some(*tile);
                    }
                }
            }
        }
        None
    }

    /// The finest level that a served stand reads a tile at on an errand, where the realm lacks it there.
    fn lacks(&self, errand: Errand, tile: GroundTile) -> Option<u8> {
        let kind = errand.kind();
        let named = self.places.naming(tile).filter(|(id, _)| {
            let census = self.census.get(&(*id, kind));
            census.is_some_and(|census| census.awake > 0)
        });
        let needs = named.map(|(id, _)| self.need_of(id, kind));
        let need = needs.filter(|need| errand.takes(*need)).min()?;
        let lacks = match self.facts.get(&(tile, kind)) {
            Some(stored) => stored.is_some_and(|stored| stored.lacks(need)),
            None => true,
        };
        lacks.then_some(need)
    }

    /// An errand's window, each tile with the level that it is needed at.
    #[must_use]
    fn window(&self, errand: Errand) -> Vec<(GroundTile, u8)> {
        let window = self.rounds[errand as usize].window.iter();
        let needs = window.map(|tile| (*tile, self.lacks(errand, *tile)));
        needs
            .filter_map(|(tile, need)| Some((tile, need?)))
            .collect()
    }

    /// ★ THE GROUND THAT THE WORK MAKES NOW: the whole tiles that lack, else the coarser copies.
    #[must_use]
    pub fn ground_window(&self) -> Vec<(GroundTile, u8)> {
        let whole = self.window(Errand::Whole);
        if whole.is_empty() {
            return self.window(Errand::Copies);
        }
        whole
    }

    /// The tiles whose plants the work makes now.
    #[must_use]
    pub fn plants_window(&self) -> Vec<GroundTile> {
        let window = self.window(Errand::Plants).into_iter();
        window.map(|(tile, _)| tile).collect()
    }

    /// ★ WHAT LANDED IS NEWS to the places that are read for its kind of record: the realm has it from now on (or never
    /// will), the census lacks it no more, and every reader that passed its tile looks again. ★ Where only coarser
    /// copies are left than a place reads (the whole record does not decode any more), the tile lacks there again.
    fn land(
        &mut self,
        landed: Vec<(RecordName, Stored)>,
        gateways: &mut BTreeMap<NodeId, FineGateway>,
    ) {
        for ((tile, kind), stored) in landed {
            // ★ What the realm knew of the record is old now, also where no open place is read for its kind: the next
            // one would believe it (G-SHIP-AWAY).
            if let Some(fact) = self.facts.get_mut(&(tile, kind)) {
                *fact = Some(stored);
            }
            if stored == Stored::NOTHING {
                // ★ THE WORK TOOK IT BACK (a lake drains lower, so the tiles round it are made again): it lacks from
                // now on.
                self.broke((tile, kind), gateways);
                continue;
            }
            let census = &self.census;
            let hears = |id: PlaceId| census.contains_key(&(id, kind));
            if !self.places.land(tile, &hears) {
                continue;
            }
            self.facts.insert((tile, kind), Some(stored));
            self.stale = true;
            let named = self.places.naming(tile).filter(|(id, _)| hears(*id));
            let named: Vec<(PlaceId, u32)> = named.collect();
            for (id, rank) in named {
                if stored.lacks(self.need_of(id, kind)) {
                    self.lacks_at((id, kind), rank, gateways);
                } else if let Some(census) = self.census.get_mut(&(id, kind)) {
                    census.lacking.remove(&rank);
                }
                // (A place's news goes to all its readers, whatever they read it for.)
                for read in [(id, Kind::Ground), (id, Kind::Plants)] {
                    for g in gateways.values_mut() {
                        g.is_news_to(read, &mut self.last);
                    }
                }
            }
        }
    }

    /// A record could not be read, so it lacks: every served stand that reads its tile seeks again.
    fn broke(&mut self, (tile, kind): RecordName, gateways: &BTreeMap<NodeId, FineGateway>) {
        let named: Vec<(PlaceId, u32)> = self.places.naming(tile).collect();
        for (id, rank) in named {
            self.lacks_at((id, kind), rank, gateways);
        }
    }

    /// ★ A PLACE LACKS THE TILE AT `rank` FROM NOW ON: its census counts it, and every served stand that reads the
    /// place seeks again. (A later rank the census comes to by itself, and one that it counts already is sought.)
    fn lacks_at(
        &mut self,
        read: (PlaceId, Kind),
        rank: u32,
        gateways: &BTreeMap<NodeId, FineGateway>,
    ) {
        let census = self.census.get_mut(&read);
        let census = census.filter(|census| (rank as usize) < census.next);
        if !census.is_some_and(|census| census.lacking.insert(rank)) {
            return;
        }
        for (node, g) in gateways {
            for names in g.awake_readers(read) {
                for round in &mut self.rounds {
                    round.seeking.insert((*node, Arc::clone(names)));
                }
            }
        }
    }

    /// The finest level that an open place's name states for a tile, served or not ([`GroundWork::finest`]).
    fn finest(&self, tile: GroundTile) -> Option<u8> {
        let named = self.places.naming(tile);
        named.map(|(id, _)| self.need_of(id, Kind::Ground)).min()
    }

    /// The level that an open place takes a record of a kind at.
    fn need_of(&self, id: PlaceId, kind: Kind) -> u8 {
        let place = self.places.get(id);
        kind.need(place.map_or(NONE_HELD, |place| place.need))
    }

    /// The nearest tile of the first served stand whose first place is open.
    fn anchor(&self, gateways: &BTreeMap<NodeId, FineGateway>) -> Option<GroundTile> {
        let stands = gateways.values().flat_map(|g| &g.stands);
        let awake = stands.filter(|(_, stand)| stand.awake);
        let first = awake.filter_map(|(names, _)| self.places.get(names.ground.first()?.0));
        first
            .filter_map(|place| place.tiles.first())
            .next()
            .copied()
    }
}

/// The place `id`, opened where it is not: its list, and how many steps its making counts for.
fn open(
    places: &mut Places,
    id: PlaceId,
    source: &dyn FineTiles,
    now: TickId,
) -> (Arc<Place>, usize) {
    if let Some(place) = places.get(id) {
        return (Arc::clone(place), 0);
    }
    let place = Arc::new(source.place(id));
    places.open(Arc::clone(&place), now);
    let names = place.tiles.len();
    (place, names)
}

/// What the realm has of a record (`None` while the disk is asked), and how many steps the answer counts for: a look into
/// the store once, while an open place names its tile.
fn look_up(
    facts: &mut DetHashMap<RecordName, Option<Stored>>,
    record: RecordName,
    source: &dyn FineTiles,
    store: Option<&dyn Store>,
) -> (Option<Stored>, usize) {
    if let Some(stored) = facts.get(&record) {
        return (*stored, 0);
    }
    let stored = source.stored(store, record);
    facts.insert(record, stored);
    (stored, LOOK_STEPS)
}

/// ★ THE LINE (F8-17a, rule (v); ruling PH83; the step 1 plan's §3.127): the stands that have something due, of all gateways together, in the order in which they are served.
/// Who has something due from now on stands last. Who had a turn goes to the end. Whose turn is not over keeps the place and the rest of the turn: the tick ended, or the disk still reads.
///
/// **Example.** The planet's computer reads as much as it may, and forty pilots wait for their valleys. Each of them gets two tiles, one after the other, and then two more. Before,
/// each tick began with the same pilots: the others stopped where nothing more could be read, and the turn went on over them to where it had begun. So the last pilots got nothing for
/// as long as the first ones wanted something (RUN; an independent reader found it).
fn line_of(gateways: &BTreeMap<NodeId, FineGateway>) -> Vec<Who> {
    let due = gateways.iter().flat_map(|(node, g)| {
        let due = g.due.iter();
        due.map(|(names, turn)| (turn.place, (*node, Arc::clone(names))))
    });
    let mut line: Vec<(u64, Who)> = due.collect();
    line.sort_unstable_by_key(|(place, _)| *place);
    line.into_iter().map(|(_, who)| who).collect()
}

/// ★ WHAT THE ANSWERS OF ONE TICK SHARE, all gateways together: what the realm has, where the parts go, and what the paces leave.
struct Answers<'a> {
    source: &'a dyn FineTiles,
    store: Option<&'a dyn Store>,
    facts: &'a mut DetHashMap<RecordName, Option<Stored>>,
    /// The last place of the line ([`OpenGround::last`]).
    last: &'a mut u64,
    send: &'a mut dyn FnMut(NodeId, Bytes),
    now: TickId,
    /// One tick's share of the pace of a stand ([`FINE_BYTES_PER_S`]).
    pace: usize,
    left: Left,
    /// The records that could not be read.
    broken: Vec<RecordName>,
    /// How many records went whole.
    finished: u64,
}

impl<'a> Answers<'a> {
    /// The desk of the gateway `node`.
    fn desk<'d>(&'d mut self, node: NodeId, g: &'d mut FineGateway) -> Desk<'d, 'a> {
        Desk { all: self, node, g }
    }

    /// How many bytes one turn of a stand reads at most.
    fn turn(&self) -> usize {
        READ_FOR_SENT * self.pace
    }

    /// Whether the tick has nothing left for anybody.
    fn is_out(&self) -> bool {
        (self.left.send == 0) | (self.left.steps == 0)
    }
}

/// ★ WHAT ONE STAND MAY STILL TAKE: how many bytes may go to it, and how many may be read for it; a byte that goes counts there for as many as the realm reads for it
/// ([`READ_FOR_SENT`]).
struct May<'m> {
    goes: &'m mut usize,
    reads: &'m mut usize,
}

/// ★ THE DESK OF ONE GATEWAY'S ANSWERS: what the gateway was sent, and what its lane takes.
struct Desk<'d, 'a> {
    all: &'d mut Answers<'a>,
    node: NodeId,
    g: &'d mut FineGateway,
}

impl Desk<'_, '_> {
    /// Whether the tick has nothing left for this gateway: the lane's room, the realm's own pace or the steps ended.
    fn is_shut(&self) -> bool {
        (self.g.lane.room == 0) | self.all.is_out()
    }

    /// So many names were looked at.
    fn steps(&mut self, names: usize) {
        self.all.left.steps = self.all.left.steps.saturating_sub(names);
    }

    /// One message goes to the gateway.
    fn pay(&mut self, part: Bytes, may: &mut May<'_>) {
        let len = part.len();
        *may.goes = may.goes.saturating_sub(len);
        *may.reads = may.reads.saturating_sub(READ_FOR_SENT * len);
        self.g.lane.room = self.g.lane.room.saturating_sub(bulk_weight(len));
        self.all.left.send = self.all.left.send.saturating_sub(len);
        (self.all.send)(self.node, part);
    }

    /// ★ THE FAR RECORD (ruling B116 part 2; B398's far ground): the realm's record once to each gateway from the
    /// moment it exists, its parts in order, PACED by bytes, at least one a tick. MEASURED 2026-12-14: the far ground's
    /// 5.5 MB in one tick (172 parts) passed the transport's 4 MB retry buffer (B263's limit) and never reached a
    /// gateway — the list of 300 KB it replaced had always fitted.
    ///
    /// ★ ANOTHER RECORD GOES FROM ITS FIRST PART (F8-15d): the realm made it again (a lake's lower spill was found),
    /// and the gateway holds the last one, or a part of it.
    fn far(&mut self, far: Option<&Arc<[Bytes]>>) {
        let Some(parts) = far else {
            return;
        };
        let sent = self.g.far_sent.as_ref();
        if !sent.is_some_and(|sent| Arc::ptr_eq(sent, parts)) {
            (self.g.far_next, self.g.far_sent) = (0, Some(Arc::clone(parts)));
        }
        let (mut goes, mut reads) = (self.all.pace, usize::MAX);
        let mut may = May {
            goes: &mut goes,
            reads: &mut reads,
        };
        while let Some(part) = parts.get(self.g.far_next).filter(|_| !self.is_shut()) {
            if (part.len() > *may.goes) & (*may.goes < self.all.pace) {
                return;
            }
            self.pay(part.clone(), &mut may);
            self.g.far_next += 1;
        }
    }

    /// ★ ONE TURN OF A STAND: its ground's places in their order while its pace of this tick lasts, then its plants' the same way (`paces`, one for each of [`KINDS`]). Whether it comes
    /// again in this tick: its turn ended, and there is something left. THE NEAREST TILE WHOLE FIRST, never every tile's coarsest level first:
    /// MEASURED (the walker on the home belt, ruling B88's runs) the level-by-level order built 2 157 pieces of ground
    /// on the rough view and rebuilt them as the finer levels came, the frame at 93 ms and 3 305 pieces drawn at 90 s;
    /// the near pieces the client builds first need the near tiles' finest levels first.
    ///
    /// ★ A TURN HAS A BOUND (rule (v)): what the realm reads for one tick of a stand's pace. From high up a view takes the coarse levels of whole tiles: 18 KB of a tile go, and 354 KB are
    /// read. One such view would take all that the realm reads in a tick, and forty of them would wait two seconds for each other. Where nobody else waits the same stand has turn
    /// after turn. A turn that is not over goes on at the next tick, at the same place of the line. So the players behind a slow line have their turns too, and what the disk read for a
    /// stand is taken in the turn that it was read for.
    fn serve(&mut self, places: &mut Places, names: &Names, paces: &mut [usize; 2]) -> bool {
        if self.is_shut() {
            return false;
        }
        let turn = self.g.due.get(names).copied().unwrap_or_default();
        let mut reads = self.all.turn().saturating_sub(turn.spent);
        let (mut is_due, before) = (false, *paces);
        for kind in KINDS {
            let mut may = May {
                goes: &mut paces[kind as usize],
                reads: &mut reads,
            };
            for id in names.of(kind) {
                let read = (id, kind);
                let (_, cost) = open(places, id, self.all.source, self.all.now);
                self.steps(cost);
                let begun = self.g.readers.entry(read).or_default().follow.take();
                let mut follow = begun.unwrap_or_else(|| {
                    // ★ THE READER BEGINS: what the gateway was sent of these tiles counts where it surely holds it.
                    let cost = self.g.let_go(places, read);
                    self.steps(cost);
                    Follow::new(id)
                });
                follow.read(places, usize::MAX, &mut |tile, need| {
                    self.look((tile, kind), kind.need(need), &mut may)
                });
                let stops = follow.due(places);
                self.g.readers.entry(read).or_default().follow = Some(follow);
                if stops {
                    is_due = true;
                    break;
                }
            }
        }
        self.g.due.remove(names);
        if !is_due {
            return false;
        }
        if reads > 0 {
            let turn = Turn {
                spent: self.all.turn() - reads,
                waits: if *paces == before { turn.waits } else { 0 },
                ..turn
            };
            self.g.due.insert(Arc::clone(names), turn);
            return false;
        }
        self.g.joins(Arc::clone(names), self.all.last);
        !self.is_shut()
    }

    /// ★ WHAT GOES OUT NEXT IS READ AHEAD (F8-17a, §3.127, rules (c) and (v)): from where the stand stopped a second mark goes on
    /// over what is due there, and the provider has it read: as much as [`TICKS_AHEAD`] ticks of the stand's pace send, and no more than its `part`, which is counted as a turn is
    /// ([`Desk::serve`]). That is one turn where many wait, because the second one comes a whole round later; and where few wait, an equal part of what the provider holds
    /// ([`FineTiles::room_ahead`]). What it had of its turn counts there. The first of the line ask first. So what was read for a stand is taken before it has to go.
    ///
    /// ★ ALL THAT IS DUE IS LOOKED AT IN THE READER'S OWN ORDER, what waits and what landed. (The first form asked again for what waits before it looked at what had landed in front of it. Where the tiles are large,
    /// those that wait are all that a stand may ask for. So a tile that landed in front of them was never asked for, and the pilot who had come to it got nothing more: RUN; an outside reader found it.)
    ///
    /// **Example.** A pilot at 1 km/s over cold ground waits one tick for the first tile of a valley. The next tiles were
    /// asked for in that same tick, so from then on the ground flows at the stand's whole pace.
    fn ahead(&mut self, places: &mut Places, names: &Names, part: usize) {
        let turn = self.g.due.get(names).copied().unwrap_or_default();
        let mut reads = part.saturating_sub(turn.spent);
        for kind in KINDS {
            let mut goes = TICKS_AHEAD * self.all.pace;
            let mut may = May {
                goes: &mut goes,
                reads: &mut reads,
            };
            let mut left = NAMES_AHEAD;
            for id in names.of(kind) {
                if self.is_far_enough(&may) | (left == 0) {
                    break;
                }
                let (place, cost) = open(places, id, self.all.source, self.all.now);
                self.marks(cost);
                let need = kind.need(place.need);
                let reader = self.g.readers.entry((id, kind)).or_default();
                let mut mark = reader.mark.take().unwrap_or_else(|| Follow::new(id));
                reader
                    .follow
                    .iter_mut()
                    .for_each(|follow| mark.goes_with(follow, places));
                left -= mark.read(places, left, &mut |tile, _| {
                    if self.is_far_enough(&may) {
                        return Look::Stop;
                    }
                    self.asks((tile, kind), need, &mut may)
                });
                self.g.readers.entry((id, kind)).or_default().mark = Some(mark);
            }
        }
    }

    /// The marks looked at so many names.
    fn marks(&mut self, names: usize) {
        self.all.left.marks = self.all.left.marks.saturating_sub(names);
    }

    /// Whether the mark ahead of a stand stops: it asked for its part, or the tick has nothing left for it, or the lane takes no more.
    fn is_far_enough(&self, may: &May<'_>) -> bool {
        let left = &self.all.left;
        let is_out = (self.g.lane.ahead == 0) | (left.ahead == 0) | (left.marks == 0);
        is_out | (*may.goes == 0) | (*may.reads == 0)
    }

    /// ★ One name ahead of a stand: what the gateway lacks of the record is asked for, and it counts for what the stand may ask for at one time. A name that DID NOT GO YET stays due: the mark
    /// looks at it at each tick. It is done with where it went, or where the realm has none of it (then its landing is news). ★ A record that is on its way did not go: it can bring
    /// its coarse levels alone, for another view, and what lacks behind those is asked for now. (The first form took it for one that went. So a stand that came to such a tile waited for
    /// fine levels that nobody asked for, as long as it stood there: RUN, in a login of eighty pilots.)
    fn asks(&mut self, record: RecordName, need: u8, may: &mut May<'_>) -> Look {
        #[cfg(test)]
        MARKED.with(|marked| marked.set(marked.get() + 1));
        self.marks(1);
        let sent = self.g.sent.get(&record).copied().unwrap_or(NONE_HELD);
        let way = self.g.on_way.get(&record).map(|way| way.to);
        let held = way.unwrap_or(sent);
        let stays = |is_owed: bool| if is_owed { Look::Stays } else { Look::Pass };
        if held <= need {
            return stays(way.is_some());
        }
        let (source, store) = (self.all.source, self.all.store);
        // (Whether it stands is asked with it, where the realm does not know that yet.)
        let known = self.all.facts.get(&record).copied().flatten();
        let to = known.map_or(need, |stored| stored.finest.max(need));
        let asks = (to < held).then(|| source.ahead(store, record, held, to));
        let (goes, reads) = asks.unwrap_or_default();
        *may.goes = may.goes.saturating_sub(goes);
        *may.reads = may.reads.saturating_sub(reads + READ_FOR_SENT * goes);
        self.g.lane.ahead = self.g.lane.ahead.saturating_sub(goes);
        self.all.left.ahead = self.all.left.ahead.saturating_sub(reads);
        let (_, cost) = look_up(self.all.facts, record, source, store);
        self.marks(cost);
        stays(way.is_some() | (goes > 0))
    }

    /// ★ ONE NAME THAT IS DUE: what the gateway lacks of the record, as far as the realm has it and the view reads it,
    /// goes out while the paces last. A record that the realm lacks is passed over: its landing is news.
    fn look(&mut self, record: RecordName, need: u8, may: &mut May<'_>) -> Look {
        if self.all.left.steps == 0 {
            return Look::Stop;
        }
        self.steps(1);
        let (source, store) = (self.all.source, self.all.store);
        loop {
            let held = self.g.sent.get(&record).copied().unwrap_or(NONE_HELD);
            if held <= need {
                return Look::Pass;
            }
            let way = match self.g.on_way.remove(&record) {
                Some(way) => way,
                None => {
                    let (stored, cost) = look_up(self.all.facts, record, source, store);
                    self.steps(cost);
                    // ★ The disk is asked whether it stands: the stand waits for it, so its tiles keep their order.
                    let Some(stored) = stored else {
                        return Look::Stop;
                    };
                    let to = stored.finest.max(need);
                    if to >= held {
                        return Look::Pass;
                    }
                    if self.is_over(may) | (self.all.left.read == 0) {
                        return Look::Stop;
                    }
                    match source.read(store, record, held, to) {
                        Opened::Cargo(cargo, bytes) => {
                            self.all.left.read = self.all.left.read.saturating_sub(bytes);
                            *may.reads = may.reads.saturating_sub(bytes);
                            OnWay { cargo, to }
                        }
                        Opened::NotYet => return Look::Stop,
                        Opened::Lacks => {
                            self.unread(record);
                            return Look::Pass;
                        }
                    }
                }
            };
            if !self.load(record, way, may) {
                return Look::Stop;
            }
        }
    }

    /// Whether a stand takes nothing more now: its turn ended, or its pace of this tick, or the tick itself.
    fn is_over(&self, may: &May<'_>) -> bool {
        self.is_shut() | (*may.goes == 0) | (*may.reads == 0)
    }

    /// A record goes on, its messages in order while the paces last. Whether its way ended: it went whole, or the rest
    /// of it does not read.
    fn load(&mut self, record: RecordName, mut way: OnWay, may: &mut May<'_>) -> bool {
        while !self.is_over(may) {
            match way.cargo.next(self.all.store) {
                Ok(Some(part)) => self.pay(part, may),
                Ok(None) => {
                    self.g.sent.insert(record, way.to);
                    self.all.finished += 1;
                    return true;
                }
                Err(Unread) => {
                    self.unread(record);
                    return true;
                }
            }
        }
        self.g.on_way.insert(record, way);
        false
    }

    /// A record does not read: it lacks from now on, for the next reader of this tick too.
    fn unread(&mut self, record: RecordName) {
        self.all.facts.insert(record, Some(Stored::NOTHING));
        self.all.broken.push(record);
    }
}

/// ★ THE EMITTER, once a tick after the artifact's: the stands, the work, the answers.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_fine(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    source: Res<FineSource>,
    mut store: ResMut<RealmStore>,
    mut wants: ResMut<ArtifactWants>,
    mut ground: ResMut<OpenGround>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
    pause: Res<super::pause::RealmPause>,
) {
    let (ground, gateways) = (&mut *ground, &mut wants.2);
    let Some(source) = source.0.as_deref() else {
        // (No fine ground yet: what the gateways state now they state again at their next beat.)
        gateways.clear();
        *ground = OpenGround::default();
        return;
    };
    let (now, hold) = (clock.local_tick, window_ttl_ticks(&config));
    let share = |per_second: usize| a_tick(per_second, &config);
    let mut names_left = share(FORGET_NAMES_PER_S);
    for (node, g) in &mut *gateways {
        ground.stand((*node, g), source, (now, hold));
        ground.age((*node, g), source, (now, hold), &mut names_left);
    }
    // (A gateway that spoke lately is known without a stand too: its next views stand between two statements.)
    let spoke = |g: &FineGateway| now.0.saturating_sub(g.heard.0) <= g.stated.kept;
    gateways.retain(|_, g| !g.stands.is_empty() | spoke(g));
    let mut store = store.0.as_deref_mut().map(|s| s as &mut dyn Store);
    ground.seek((source, store.as_deref()), now, share(CENSUS_STEPS_PER_S));
    let (tiles, plants) = (ground.ground_window(), ground.plants_window());
    let landed = source.tick(
        store.as_deref_mut().map(|s| s as &mut dyn Store),
        &GroundWork {
            ground: &tiles,
            plants: &plants,
            finest: &|tile| ground.finest(tile),
            viewed: ground.viewed > 0,
            anchor: ground.anchor(gateways),
            steps: !pause.is_paused(),
        },
    );
    ground.land(landed, gateways);
    let Some(realm_fence) = authority.0 else {
        return;
    };
    // ★ THE ANSWERS: what finds no room stays due, and the next ticks go on.
    let (read, ahead) = (share(GROUND_READ_PER_S), source.room_ahead());
    for (node, g) in &mut *gateways {
        // (What was read ahead waits for as many ticks as the realm takes to read it.)
        let room = outbox.bulk_room(*node);
        g.lane = Lane {
            room,
            ahead: room * ahead.div_ceil(read),
        };
    }
    let mut send = |to: NodeId, part: Bytes| {
        let audience = BulkAudience::Realm(config.realm);
        super::artifact_ship::push_bulk(&mut outbox, to, realm_fence, audience, part);
        stats.fine_parts_sent += 1;
    };
    let mut all = Answers {
        source,
        store: store.as_deref(),
        facts: &mut ground.facts,
        last: &mut ground.last,
        send: &mut send,
        now,
        pace: share(FINE_BYTES_PER_S),
        left: Left {
            send: share(GROUND_BYTES_PER_S),
            read,
            steps: share(STEPS_PER_S),
            marks: share(MARKS_PER_S),
            ahead,
        },
        broken: Vec::new(),
        finished: 0,
    };
    let far = source.far_lakes();
    let mut order: Vec<(&NodeId, &mut FineGateway)> = gateways.iter_mut().collect();
    let first = now.0 % (order.len() as u64).max(1);
    order.rotate_left(first as usize);
    for (node, g) in order {
        all.desk(*node, g).far(far.as_ref());
    }
    let line = line_of(gateways).into_iter();
    let mut line: VecDeque<(Who, [usize; 2])> = line.map(|who| (who, [all.pace; 2])).collect();
    while let Some(((node, names), mut paces)) = line.pop_front().filter(|_| !all.is_out()) {
        let g = gateways.entry(node).or_default();
        if all
            .desk(node, g)
            .serve(&mut ground.places, &names, &mut paces)
        {
            line.push_back(((node, names), paces));
        }
    }
    // ★ …and then the first of the line ask for what they take at their next turns, each one for its part of what the provider holds.
    let line = line_of(gateways);
    let part = (ahead / line.len().max(1)).max(all.turn());
    let mut longest_wait = 0;
    for (node, names) in line {
        let g = gateways.entry(node).or_default();
        longest_wait = g.waits(&names).max(longest_wait);
        all.desk(node, g).ahead(&mut ground.places, &names, part);
    }
    let Answers {
        broken, finished, ..
    } = all;
    stats.fine_tiles_sent += finished;
    stats.fine_longest_wait = longest_wait;
    for record in broken {
        ground.broke(record, gateways);
    }
}

#[cfg(test)]
impl FineGateway {
    /// Whether the stand `names` has all of its ground, as far as this record knows: it is served, nothing is due, and
    /// the gateway surely kept what it was sent.
    pub(in crate::stub) fn is_done(&self, names: &ViewPlaces) -> bool {
        let stand = self.stands.get(names);
        let has_all = stand.is_some_and(|stand| stand.awake & self.kept(stand));
        has_all & !self.due.contains_key(names)
    }
}

#[cfg(test)]
impl OpenGround {
    /// ★ NOTHING IS FORGOTTEN (F8-15d; each tick of each test rig asserts it). The readers and the counts of each place
    /// are those of the stands. A served stand that is not due has no reader with something due. A served stand that
    /// left a round lacks no tile there that the window does not hold. What a gateway was sent is named by a reader of
    /// it. An open place has a stand, and what the realm knows of a record is of a tile that an open place names. ★ And where the gateway surely kept a stand's ground, no mark ahead passed over a
    /// name that the reader comes to and that is owed (F8-17a, rule (v)): the realm has more of it than the gateway.
    pub(in crate::stub) fn assert_exact(&self, gateways: &BTreeMap<NodeId, FineGateway>) {
        let mut census: BTreeMap<(PlaceId, Kind), (usize, usize)> = BTreeMap::new();
        let mut viewed = 0;
        for (node, g) in gateways {
            let mut readers: BTreeMap<(PlaceId, Kind), BTreeSet<Names>> = BTreeMap::new();
            for (names, stand) in &g.stands {
                for read in names.reads() {
                    readers.entry(read).or_default().insert(Arc::clone(names));
                    let count = census.entry(read).or_default();
                    count.0 += 1;
                    count.1 += usize::from(stand.awake);
                }
                viewed += usize::from(stand.awake & names.reads().next().is_some());
                let who = (*node, Arc::clone(names));
                let quiet = names.reads().all(|read| {
                    let follow = g.readers.get(&read).and_then(|r| r.follow.clone());
                    follow.is_some_and(|mut follow| !follow.due(&self.places))
                });
                assert!(
                    !stand.awake | quiet | g.due.contains_key(names),
                    "{node}: a served stand with something due is not due: {names:?}"
                );
                for errand in Errand::ALL {
                    let round = &self.rounds[errand as usize];
                    let sought = !stand.awake
                        | round.seeking.contains(&who)
                        | names
                            .on(errand)
                            .iter()
                            .all(|(id, _)| self.is_sought(errand, *id));
                    assert!(
                        sought,
                        "{node}: {errand:?} lacks a tile unsought: {names:?}"
                    );
                }
            }
            let mine = g.readers.iter().map(|(read, r)| (*read, r.stands.clone()));
            assert_eq!(
                mine.collect::<BTreeMap<_, _>>(),
                readers,
                "{node}: the readers"
            );
            for record in g.sent.keys().chain(g.on_way.keys()) {
                assert!(
                    g.reads(&self.places, *record),
                    "{node}: {record:?} is not read"
                );
            }
            for (read, reader) in &g.readers {
                let passed = self.passed_over(g, *read, reader);
                assert!(
                    passed.is_empty(),
                    "{node}: the mark ahead passed over names that are owed: {passed:?}"
                );
            }
        }
        let mine = self.census.iter();
        let mine = mine.map(|(read, census)| (*read, (census.stands, census.awake)));
        assert_eq!(mine.collect::<BTreeMap<_, _>>(), census, "the census");
        assert_eq!(self.viewed, viewed, "the stands that read a place");
        let line = gateways.values().flat_map(|g| g.due.values());
        let mut line: Vec<u64> = line.map(|turn| turn.place).collect();
        line.sort_unstable();
        let is_a_line = line.windows(2).all(|two| two[0] < two[1]);
        assert!(is_a_line, "two stands have one place in the line: {line:?}");
        for place in self.places.iter() {
            let kinds = [Kind::Ground, Kind::Plants];
            let read = kinds.map(|kind| self.census.contains_key(&(place.id, kind)));
            assert!(
                read.contains(&true),
                "nobody reads the open place {:?}",
                place.id
            );
        }
        for (tile, kind) in self.facts.keys() {
            let named = self.places.naming(*tile).next().is_some();
            assert!(named, "{tile:?} {kind:?}: no open place names it");
        }
    }

    /// The names that a reader comes to and that its mark ahead comes to no more, where the realm has more of the record than the gateway. (A reader of which the gateway can have let the ground go begins anew with the next word of
    /// its stand, and nobody else looks from there.)
    fn passed_over(
        &self,
        g: &FineGateway,
        (id, kind): (PlaceId, Kind),
        reader: &Reader,
    ) -> Vec<(RecordName, u8, Option<Stored>)> {
        let due = |mut reader: Follow| {
            let mut names = BTreeSet::new();
            reader.read(&self.places, usize::MAX, &mut |tile, _| {
                names.insert(tile);
                Look::Pass
            });
            names
        };
        let need = self.need_of(id, kind);
        let owed = |tile: GroundTile| {
            let record = (tile, kind);
            let held = g.sent.get(&record).copied().unwrap_or(NONE_HELD);
            let stored = self.facts.get(&record).copied().flatten();
            let is_owed = stored.is_some_and(|stored| stored.finest.max(need) < held);
            is_owed.then_some((record, held, stored))
        };
        let stands = reader.stands.iter().filter_map(|names| g.stands.get(names));
        let is_kept = stands.into_iter().any(|stand| g.kept(stand));
        let both = reader.follow.clone().zip(reader.mark.clone());
        let passed = both
            .filter(|_| is_kept)
            .map(|(follow, mark)| &due(follow) - &due(mark));
        passed.into_iter().flatten().filter_map(owed).collect()
    }

    /// Whether the census went over the whole place, and the window holds each tile that lacks there.
    fn is_sought(&self, errand: Errand, id: PlaceId) -> bool {
        let place = self.places.get(id);
        let census = self.census.get(&(id, errand.kind()));
        let window = &self.rounds[errand as usize].window;
        place.zip(census).is_some_and(|(place, census)| {
            let mut lacking = census
                .lacking
                .iter()
                .map(|rank| place.tiles[*rank as usize]);
            (census.next == place.tiles.len()) & lacking.all(|tile| window.contains(&tile))
        })
    }
}
