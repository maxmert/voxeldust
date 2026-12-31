//! ★ THE FINE SHIP ON THE SCHEDULE (the fine ground's way in, B2; rulings B86 item 3, B87 and B88; by places since
//! F8-15d, ruling PH83, the step 1 plan's §3.122): the provider's work runs every tick, with the realm's own store when
//! it has one; every viewer is answered by distance through its gateway's cache for the realm — ONE PATH (ruling B88):
//! the realm's own occupants are shipped nothing of their own. After each tick of each rig the open ground's book is
//! checked ([`crate::stub::fine_ship::OpenGround::assert_exact`]): no stand, no reader and no lacking tile is
//! forgotten.

use super::artifact_ship::{DIGEST, solved};
use super::*;
use crate::io::Bytes;
use crate::stub::artifact_ship::ArtifactWants;
use crate::stub::config::window_ttl_ticks;
use crate::stub::fine_ship::{
    ASKED_HOLDS, CENSUS_STEPS_PER_S, Cargo, FINE_BYTES_PER_S, FineGateway, FineSource, FineTiles,
    GROUND_BYTES_PER_S, GROUND_READ_PER_S, GroundWork, Kind, MARKED, NAMES_AHEAD, NONE_HELD,
    OpenGround, Opened, RecordName, STEPS_PER_S, Stored, TICKS_AHEAD, Unread, ViewPlaces,
};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};
use vd_core::ground_place::{GroundTile, Place, PlaceId};
use vd_wire::session_flow::{ArtifactView, BulkAudience, CopyStatement, ShardToGateway};

mod disk;
mod marks;
mod pace;
mod pilots;
mod story;
mod turns;

/// What one tick of these tests' computers may do of each pace: they tick twenty times a second.
const FINE_BYTES_PER_TICK: usize = FINE_BYTES_PER_S / 20;
const GROUND_BYTES_PER_TICK: usize = GROUND_BYTES_PER_S / 20;
const GROUND_READ_PER_TICK: usize = GROUND_READ_PER_S / 20;
const STEPS_PER_TICK: usize = STEPS_PER_S / 20;
const CENSUS_STEPS_PER_TICK: usize = CENSUS_STEPS_PER_S / 20;
/// A large part: a quarter of a stand's pace, so four fill a tick.
const LARGE: usize = FINE_BYTES_PER_TICK / 4;
/// The mean levels of a stated tile, the finest nought.
const LEVELS: u8 = 6;
/// How many large parts a heavy tile's finest level has.
const HEAVY_PARTS: u8 = 10;
/// The place kinds of the stated world, in a place's number: the near ground, the far ground, and one long list.
const NEAR: u128 = 1 << 64;
const FAR: u128 = 2 << 64;
const LONG: u128 = 3 << 64;
/// A view over the tile `LONG_FROM + x` reads one place alone: the [`World::long`] tiles from `x` on, each one at [`World::long_need`].
const LONG_FROM: u32 = 500_000;

/// The tile over the line's place `x`.
fn tile(x: u32) -> GroundTile {
    (1, 2, x, 0)
}

/// ★ A STATED WORLD ON A LINE: a view stands over the tile `x` and reads three tiles whole, their plants too, and
/// twelve tiles at the mean level 2 (the far place of its four neighbours). A tile's level is one small part, and a
/// heavy tile's finest one is ten large parts; a tile's plants are two small parts.
#[derive(Debug, Default)]
struct World {
    /// The finest level that the realm holds of a record.
    has: BTreeMap<RecordName, u8>,
    /// The tiles whose finest level is heavy; and how many bytes the finest level of the others has (0: a few).
    heavy: BTreeSet<u32>,
    light: usize,
    /// The records whose solve is refused, those whose stored bytes cannot be read, and those that read as far as their
    /// first part alone.
    refused: BTreeSet<RecordName>,
    unreadable: BTreeSet<RecordName>,
    torn: BTreeSet<RecordName>,
    /// How many tiles of the window the workers make in a tick, and how many of them the window holds.
    hands: usize,
    window: usize,
    /// What lands at the next tick beside the workers' own.
    lands: Vec<(RecordName, Stored)>,
    far: Option<Arc<[Bytes]>>,
    /// Who reads the realm's store beside the tick; `None`: nobody, so each question has its answer at once. And how many bytes of records may be read ahead then (0: two ticks'
    /// reads, [`TICKS_AHEAD`]).
    disk: Option<disk::Disk>,
    room: usize,
    /// Whether the realm has the coarse levels of each tile apart from the whole tile (its far copies): then a view that reads those alone has nothing else read from the disk.
    copies: bool,
    /// How many tiles a long list has, and the level that it is read at.
    long: u32,
    long_need: u8,
    log: Log,
}

/// The work of one tick: the ground of the window, each tile with its need, and the plants of the window.
type Work = (Vec<(GroundTile, u8)>, Vec<GroundTile>);

/// What the ship asked of the world.
#[derive(Debug, Default)]
struct Log {
    /// The work of each tick.
    work: Vec<Work>,
    with_store: usize,
    lists: Vec<PlaceId>,
    looks: usize,
    reads: Vec<(RecordName, u8, u8, usize)>,
    forgotten: Vec<GroundTile>,
    /// The last tick's words about the views: whether anybody looks, the nearest tile, and the finest need of tile 5.
    viewed: bool,
    anchor: Option<GroundTile>,
    finest: Option<u8>,
    /// Whether the realm steps its bodies, as each tick's work said it.
    steps: Vec<bool>,
    /// How many records the mark ahead named, how many bytes the disk was asked for there, and how often a record waited
    /// for the disk.
    named_ahead: usize,
    ahead: usize,
    waited: usize,
}

/// The world as the ship's provider, shared with its test.
#[derive(Clone, Debug, Default)]
struct Shared(Arc<Mutex<World>>);

impl Shared {
    fn world(&self) -> MutexGuard<'_, World> {
        self.0.lock().expect("the stated world")
    }

    /// A world whose realm holds the tiles `held` whole, with their plants.
    fn holding(held: std::ops::Range<u32>) -> Shared {
        let shared = Shared::default();
        {
            let mut world = shared.world();
            for x in held {
                world.has.insert((tile(x), Kind::Ground), 0);
                world.has.insert((tile(x), Kind::Plants), 0);
            }
            (world.hands, world.window) = (0, 4);
        }
        shared
    }

    /// The world in a rig that holds its realm.
    fn rig(&self, kind: NodeKind) -> Rig {
        self.rig_at(kind, 20)
    }

    /// The same on a computer that ticks `hz` times a second.
    fn rig_at(&self, kind: NodeKind, hz: u64) -> Rig {
        let config = StubConfig {
            tick_dt_s: 1.0 / hz as f64,
            ..solved()
        };
        let mut rig = Rig::with_config_and_kind(config, kind);
        rig.grant_realm();
        *rig.world.resource_mut::<FineSource>() = FineSource(Some(Box::new(self.clone())));
        rig
    }

    /// The log since the last call.
    fn take_log(&self) -> Log {
        std::mem::take(&mut self.world().log)
    }
}

impl World {
    /// The parts of one record's levels from `held` down to `to`: each one's number, its level and its size.
    fn parts(&self, ((_, _, x, _), kind): RecordName, held: u8, to: u8) -> Vec<(u8, u8, usize)> {
        if kind == Kind::Plants {
            return (0..2).map(|k| (k, 0, 5)).collect();
        }
        let levels = (to..held.min(LEVELS)).rev();
        let parts = levels.flat_map(|level| {
            let heavy = (level == 0) & self.heavy.contains(&x);
            let light = if level == 0 { self.light.max(5) } else { 5 };
            let (count, size) = if heavy {
                (HEAVY_PARTS, LARGE)
            } else {
                (1, light)
            };
            (0..count).map(move |k| (k, level, size))
        });
        parts.collect()
    }

    /// The messages of these parts: what the record is, its tile, the part and the level.
    fn messages(&self, record: RecordName, held: u8, to: u8) -> VecDeque<Bytes> {
        let ((_, _, x, _), kind) = record;
        let mark = [0xF0, 0xEE][usize::from(kind == Kind::Plants)];
        let parts = self.parts(record, held, to).into_iter();
        parts
            .map(|(k, level, size)| {
                let mut part = vec![mark, x as u8, (x >> 8) as u8, k, level];
                part.resize(size, 0);
                crate::io::bytes(part)
            })
            .collect()
    }

    /// The realm has a record from now on.
    fn makes(&mut self, record: RecordName, finest: u8) -> (RecordName, Stored) {
        self.has.insert(record, finest);
        self.unreadable.remove(&record);
        self.torn.remove(&record);
        if let Some(disk) = &mut self.disk {
            disk.makes(record);
        }
        (record, self.stands(record))
    }

    /// What the realm has of a record.
    fn stands(&self, record: RecordName) -> Stored {
        Stored {
            finest: self.has.get(&record).copied().unwrap_or(NONE_HELD),
            never: self.refused.contains(&record),
        }
    }

    /// What is read of a record where its levels down to `to` go: all of it, or its coarse copies alone, where the realm has them.
    fn copy_of(&self, record: RecordName, to: u8) -> disk::Copy {
        let is_coarse = self.copies & (record.1 == Kind::Ground) & (to >= 2);
        (record, is_coarse)
    }

    /// How many bytes that has.
    fn bytes_read(&self, (record, is_coarse): disk::Copy) -> usize {
        self.bytes_of(record, NONE_HELD, if is_coarse { 2 } else { 0 })
    }

    /// How many bytes these levels of a record have.
    fn bytes_of(&self, record: RecordName, held: u8, to: u8) -> usize {
        let parts = self.parts(record, held, to).into_iter();
        parts.map(|(.., size)| size).sum()
    }
}

/// A record on its way, and whether its parts read to the end.
#[derive(Debug)]
struct Crate(VecDeque<Bytes>, Result<(), Unread>);

impl Cargo for Crate {
    fn next(&mut self, _store: Option<&dyn crate::io::Store>) -> Result<Option<Bytes>, Unread> {
        match self.0.pop_front() {
            Some(part) => Ok(Some(part)),
            None => self.1.map(|()| None),
        }
    }
}

impl FineTiles for Shared {
    fn places(&self, view: &ArtifactView) -> ViewPlaces {
        // (A view from another star system reads no tile.)
        let Some(x) = (view.radial_m < 1.0e6).then(|| view.radial_m as u128 - 1_000) else {
            return ViewPlaces::default();
        };
        if let Some(at) = x.checked_sub(u128::from(LONG_FROM)) {
            return ViewPlaces {
                ground: vec![(PlaceId(LONG | at), self.world().long_need)],
                plants: Vec::new(),
            };
        }
        ViewPlaces {
            ground: vec![(PlaceId(NEAR | x), 0), (PlaceId(FAR | (x / 4)), 2)],
            plants: vec![PlaceId(NEAR | x)],
        }
    }
    fn place(&self, id: PlaceId) -> Place {
        self.world().log.lists.push(id);
        // A place's own tiles first, then those after them, then those before them.
        let at = id.0 as u32;
        let (need, own, before) = match id.0 & !u128::from(u32::MAX) {
            NEAR => (0, at..at + 2, 1),
            FAR => (2, 4 * at..4 * at + 8, 4),
            _ => {
                let world = self.world();
                (world.long_need, at..at + world.long, 0)
            }
        };
        let before = (1..=before).filter_map(|k| own.start.checked_sub(k));
        let tiles = own.clone().chain(before).map(tile).collect();
        Place { id, need, tiles }
    }
    fn window(&self) -> usize {
        self.world().window
    }
    fn tick(
        &self,
        store: Option<&mut dyn crate::io::Store>,
        work: &GroundWork<'_>,
    ) -> Vec<(RecordName, Stored)> {
        let mut world = self.world();
        world.log.with_store += usize::from(store.is_some());
        world
            .log
            .work
            .push((work.ground.to_vec(), work.plants.to_vec()));
        world.log.viewed = work.viewed;
        world.log.anchor = work.anchor;
        world.log.finest = (work.finest)(tile(5));
        world.log.steps.push(work.steps);
        let told = world.disk.as_mut().map_or_else(Vec::new, disk::Disk::tells);
        let told: Vec<_> = told
            .into_iter()
            .map(|record| (record, world.stands(record)))
            .collect();
        let mut landed = std::mem::take(&mut world.lands);
        let hands = world.hands;
        for (tile, need) in work.ground.iter().take(hands) {
            // (A tile that is read at its coarse levels alone is made as its far copies.)
            let finest = if *need < 2 { 0 } else { 2 };
            landed.push(world.makes((*tile, Kind::Ground), finest));
        }
        for tile in work.plants.iter().take(hands) {
            landed.push(world.makes((*tile, Kind::Plants), 0));
        }
        [told, landed].concat()
    }
    fn stored(&self, _store: Option<&dyn crate::io::Store>, record: RecordName) -> Option<Stored> {
        let mut world = self.world();
        world.log.looks += 1;
        let is_asked = world.disk.as_mut().is_some_and(|disk| !disk.knows(record));
        world.log.waited += usize::from(is_asked);
        (!is_asked).then(|| world.stands(record))
    }
    fn read(
        &self,
        _store: Option<&dyn crate::io::Store>,
        record: RecordName,
        held: u8,
        to: u8,
    ) -> Opened {
        let mut world = self.world();
        let copy = world.copy_of(record, to);
        // (It takes what is at hand, and nobody is asked for it.)
        if world.disk.as_ref().is_some_and(|disk| !disk.is_near(copy)) {
            world.log.waited += 1;
            return Opened::NotYet;
        }
        if world.unreadable.contains(&record) {
            world.has.remove(&record);
            return Opened::Lacks;
        }
        let bytes = world.bytes_read(copy);
        world.log.reads.push((record, held, to, bytes));
        let mut parts = world.messages(record, held, to);
        let torn = world.torn.contains(&record);
        if torn {
            parts.truncate(1);
            world.has.remove(&record);
        }
        let end = if torn { Err(Unread) } else { Ok(()) };
        Opened::Cargo(Box::new(Crate(parts, end)), bytes)
    }
    fn room_ahead(&self) -> usize {
        let world = self.world();
        match (&world.disk, world.room) {
            (None, _) => 0,
            (Some(_), 0) => TICKS_AHEAD * GROUND_READ_PER_TICK,
            (Some(_), room) => room,
        }
    }
    fn ahead(
        &self,
        _store: Option<&dyn crate::io::Store>,
        record: RecordName,
        held: u8,
        to: u8,
    ) -> (usize, usize) {
        let world = &mut *self.world();
        world.log.named_ahead += 1;
        let copy = world.copy_of(record, to);
        let disk = world.disk.as_mut().expect("a disk is asked");
        if disk.is_known(record) & !world.has.contains_key(&record) {
            return (0, 0);
        }
        let is_near = disk.nears(copy);
        let reads = world.bytes_read(copy);
        world.log.ahead += if is_near { 0 } else { reads };
        (world.bytes_of(record, held, to), reads)
    }
    fn forget(&self, tiles: &[GroundTile]) {
        self.world().log.forgotten.extend(tiles);
    }
    fn far_lakes(&self) -> Option<Arc<[Bytes]>> {
        self.world().far.clone()
    }
}

/// A second gateway, whose sessions read the realm too.
const OTHER_GATEWAY: NodeId = NodeId(21);

/// The bulk bytes that the shard sent to `to` this tick with the audience given, in order.
fn bulks_to(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
    to: NodeId,
    audience: &BulkAudience,
) -> Vec<Vec<u8>> {
    sent.iter()
        .filter(|(at, class, _)| *at == to && *class == MsgClass::Bulk)
        .filter_map(
            |(_, _, bytes)| match postcard::from_bytes::<ShardToGateway>(bytes) {
                Ok(ShardToGateway::BulkFor {
                    audience: a, bytes, ..
                }) if a == *audience => Some(bytes),
                _ => None,
            },
        )
        .collect()
}

/// What a message is: its mark (0xF0 the ground, 0xEE the plants, 0xFA the far record), its tile, its part and its
/// level.
type Told = (u8, u32, u8, u8);

/// The messages that the shard sent to a gateway's cache for the realm this tick, in order.
fn told(sent: &[(NodeId, MsgClass, Vec<u8>)], to: NodeId) -> Vec<Told> {
    let parts = bulks_to(sent, to, &BulkAudience::Realm(config().realm)).into_iter();
    parts
        .map(|p| (p[0], u32::from(p[1]) | u32::from(p[2]) << 8, p[3], p[4]))
        .collect()
}

/// One part of a tile's ground.
fn ground(x: u32, part: u8, level: u8) -> Told {
    (0xF0, x, part, level)
}

/// A tile's coarse levels from `from` down to `to`, one part each.
fn levels(x: u32, from: u8, to: u8) -> Vec<Told> {
    (to..=from).rev().map(|level| ground(x, 0, level)).collect()
}

/// A tile's plants.
fn plants(x: u32) -> Vec<Told> {
    (0..2).map(|part| (0xEE, x, part, 0)).collect()
}

/// The view over the tile `x`.
fn view_over(x: u32) -> ArtifactView {
    ArtifactView {
        dir: [0.0, 0.0, 1.0],
        radial_m: 1_000.0 + f64::from(x),
    }
}

/// A gateway's want for this realm: a view over the tile `x`, or the head (`None`).
fn want_from(gateway: NodeId, x: Option<u32>) -> Inbound {
    want_with(gateway, x.map(view_over))
}

/// For how many of its own ticks a gateway of these tests keeps a ground: six holds, as the game's gateway does.
fn kept() -> u64 {
    6 * window_ttl_ticks(&config())
}

/// What a gateway states of its own copy of the ground at its tick `at`.
fn copy_at((at, copy): (u64, u64)) -> CopyStatement {
    let (at, kept) = (TickId(at), kept());
    CopyStatement { at, kept, copy }
}

/// The gateway states its own copy of the ground (nobody's view).
fn states(gateway: NodeId, stated: CopyStatement) -> Inbound {
    want_with(gateway, Some(ArtifactView::nobody(stated)))
}

/// ★ A GATEWAY'S WORDS OF ONE TICK (F8-15d): its sessions look from over the tiles `over`, between two statements of
/// its own copy.
fn says_as(gateway: NodeId, stated: CopyStatement, over: &[u32]) -> Vec<Inbound> {
    let views = over.iter().map(|x| want_from(gateway, Some(*x)));
    let word = states(gateway, stated);
    let opens = [word.clone()].into_iter();
    opens.chain(views).chain([word]).collect()
}

/// The same, at the gateway's tick and for the copy that are given.
fn says(gateway: NodeId, at: (u64, u64), over: &[u32]) -> Vec<Inbound> {
    says_as(gateway, copy_at(at), over)
}

/// A gateway's want for this realm with the view given.
fn want_with(gateway: NodeId, view: Option<ArtifactView>) -> Inbound {
    wire_msg(
        gateway,
        MsgClass::Control,
        &GatewayToShard::ArtifactWant {
            realm: config().realm,
            digest: DIGEST,
            view,
        },
    )
}

/// The sessions of the rig's gateway look from over the tiles `over`, at the first tick of both clocks.
fn looks(over: &[u32]) -> Vec<Inbound> {
    says(GATEWAY, (1, 1), over)
}

/// One gateway's record at the shard.
fn record_of(rig: &Rig, gateway: NodeId) -> &FineGateway {
    &rig.world.resource::<ArtifactWants>().2[&gateway]
}

/// The messages of one tick.
type Sent = Vec<(NodeId, MsgClass, Vec<u8>)>;

/// Runs the rig from its local tick `at` on for `ticks` ticks and hands each tick's messages on; the gateway's clock
/// goes with the rig's. At each beat's first tick the gateway's sessions look from over the tiles `over`; where there
/// is no tile, the gateway says nothing at all.
fn run(rig: &mut Rig, clock: (u64, u64), over: &[u32], each: &mut dyn FnMut(u64, Sent)) {
    run_by(rig, clock, &[(GATEWAY, over.to_vec())], each);
}

/// The same with some gateways, each with the tiles that its own sessions look from.
fn run_by(
    rig: &mut Rig,
    (at, ticks): (u64, u64),
    over: &[(NodeId, Vec<u32>)],
    each: &mut dyn FnMut(u64, Sent),
) {
    let beat = (window_ttl_ticks(&config()) - 1) / 2;
    for t in at..at + ticks {
        rig.set_local_tick(t);
        let speaks =
            |(_, over): &&(NodeId, Vec<u32>)| (t - at).is_multiple_of(beat) & !over.is_empty();
        let words = over.iter().filter(speaks);
        let words = words.flat_map(|(gateway, over)| says(*gateway, (t, 1), over));
        each(t, rig.tick(words.collect()));
    }
}

/// `players` views behind four gateways, each view over a heavy tile of its own.
fn a_crowd(players: u32) -> (Shared, Vec<(NodeId, Vec<u32>)>) {
    let shared = Shared::holding(0..players * 40);
    let every = |k: u32| 40 * k + 8;
    shared.world().heavy.extend((0..players).map(every));
    let behind = |(g, gateway): (usize, &NodeId)| {
        let mine = (0..players).filter(|k| *k as usize % pace::GATEWAYS.len() == g);
        (*gateway, mine.map(every).collect())
    };
    (
        shared,
        pace::GATEWAYS.iter().enumerate().map(behind).collect(),
    )
}

/// What each gateway of a crowd got in a tick.
fn told_to_each(out: &Sent) -> Vec<(NodeId, Told)> {
    let to = |gateway: &NodeId| {
        let gateway = *gateway;
        let parts = told(out, gateway).into_iter();
        parts.map(move |part| (gateway, part))
    };
    pace::GATEWAYS.iter().flat_map(to).collect()
}

/// ★ ONE PATH (ruling B88): an occupant that stands over the tiles is shipped nothing of its own; its gateway's view of
/// it is answered by distance into the gateway's cache: the nearest tile whole first, its coarsest level first; then
/// the next ones, then the far ground's coarse levels alone; its plants beside them. A second gateway gets its own
/// copy. Nothing ships with no provider or no authority.
#[test]
fn a_view_is_answered_by_distance_the_nearest_tile_whole_first() {
    let mut rig = Rig::with_config(solved());
    rig.grant_realm();
    let _ = rig.attach();
    let realm = BulkAudience::Realm(config().realm);
    // No provider: nothing ships, and a view that comes then is not kept.
    assert!(bulks_to(&rig.tick(looks(&[5])), GATEWAY, &realm).is_empty());
    assert!(rig.world.resource::<ArtifactWants>().2.is_empty());
    let shared = Shared::holding(0..40);
    shared.world().heavy.insert(5);
    let source = FineSource(Some(Box::new(shared.clone())));
    assert_eq!(format!("{source:?}"), "FineSource { present: true }");
    // A shard without the realm's authority: the provider's work runs, and nothing ships.
    let mut lone = Rig::with_config(solved());
    *lone.world.resource_mut::<FineSource>() = FineSource(Some(Box::new(shared.clone())));
    assert!(told(&lone.tick(looks(&[5])), GATEWAY).is_empty());
    assert_eq!(shared.take_log().work.len(), 1);
    // The occupant stands over the tiles.
    *rig.world.resource_mut::<FineSource>() = source;
    let me = BulkAudience::Sessions(vec![SESSION]);
    let sent = rig.tick(looks(&[5]));
    assert!(bulks_to(&sent, GATEWAY, &me).is_empty());
    // The first tile's levels 5 to 1 and four of its ten large parts: the stand's pace. Its plants have a pace of their
    // own.
    let mut want = levels(5, 5, 1);
    want.extend((0..4).map(|k| ground(5, k, 0)));
    want.extend([5, 6, 4].into_iter().flat_map(plants));
    assert_eq!(told(&sent, GATEWAY), want);
    let sent = rig.tick(vec![]);
    let want: Vec<Told> = (4..8).map(|k| ground(5, k, 0)).collect();
    assert_eq!(told(&sent, GATEWAY), want);
    // The last two parts, then the near place's other tiles whole, then the far place at the levels 5 to 2, the tiles
    // that the gateway holds passed over.
    let sent = rig.tick(vec![]);
    let mut want: Vec<Told> = (8..10).map(|k| ground(5, k, 0)).collect();
    want.extend([6, 4].into_iter().flat_map(|x| levels(x, 5, 0)));
    let far = [7, 8, 9, 10, 11, 3, 2, 1, 0];
    want.extend(far.into_iter().flat_map(|x| levels(x, 5, 2)));
    assert_eq!(told(&sent, GATEWAY), want);
    assert!(told(&rig.tick(vec![]), GATEWAY).is_empty());
    {
        let stats = rig.world.resource::<StubStats>();
        let parts = (5 + 10) + 2 * 6 + 9 * 4 + 3 * 2;
        assert_eq!((stats.fine_parts_sent, stats.fine_tiles_sent), (parts, 15));
        let sent = &record_of(&rig, GATEWAY).sent;
        assert_eq!(sent[&(tile(5), Kind::Ground)], 0);
        assert_eq!(sent[&(tile(8), Kind::Ground)], 2);
        assert_eq!(sent[&(tile(5), Kind::Plants)], 0);
        assert_eq!(sent.len(), 15);
    }
    // A view of the ground beside reads four of these tiles finer: the levels 1 and 0 alone go.
    let sent = told(&rig.tick(looks(&[7])), GATEWAY);
    let mut want = levels(7, 1, 0);
    want.extend(levels(8, 1, 0));
    want.extend([7, 8].into_iter().flat_map(plants));
    assert_eq!(sent, want);
    // A second gateway holds nothing yet.
    let sent = told(&rig.tick(says(OTHER_GATEWAY, (1, 1), &[20])), OTHER_GATEWAY);
    assert_eq!(sent[..6], levels(20, 5, 0));
    // A view from another star system reads no tile, and its stand stays a stand.
    let mut far = Shared::holding(0..0).rig(system_kind());
    let sent = far.tick(looks(&[2_000_000]));
    assert!(told(&sent, GATEWAY).is_empty());
    assert_eq!(record_of(&far, GATEWAY).stands(), (1, 1));
}

/// ★ G-SHIP-TURN (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds (HR4): THE
/// PLAYERS OF ONE GATEWAY ARE SERVED IN TURN, each at the pace of a session (ruling B86 item 8).
///
/// Example: a pilot lands on the home planet's north, and in the same second a miner logs in on its south, both through
/// one gateway. Each of them gets five megabytes a second of its own ground from the first tick on.
///
/// PREDICTED on the text before F8-15d: FAILS at the first tick, where the miner gets nothing: a gateway had one list
/// and one pace, and the pilot's whole list stood first.
#[test]
fn g_ship_turn_each_player_gets_its_own_pace_from_the_first_tick() {
    let first_ticks = |kind: NodeKind| {
        let shared = Shared::holding(0..200);
        shared.world().heavy.extend([10, 100]);
        let mut rig = shared.rig(kind);
        let first = told(&rig.tick(looks(&[10, 100])), GATEWAY);
        let second = told(&rig.tick(vec![]), GATEWAY);
        (first, second)
    };
    let (first, second) = first_ticks(system_kind());
    let of = |told: &[Told], x: u32| told.iter().filter(|(_, at, ..)| *at == x).count();
    let start = 5 + 4 + 2;
    assert_eq!(
        [of(&first, 10), of(&first, 100)],
        [start, start],
        "[G-SHIP-TURN] the first tick"
    );
    assert_eq!([of(&second, 10), of(&second, 100)], [4, 4]);
    assert_eq!((first, second), first_ticks(planet_kind()), "G-IDENTICAL");
}

/// ★ G-SHIP-QUIET (F8-15d; written before its run): PLAYERS WHO STAND STILL COST THEIR OWN WORDS AND NOTHING MORE,
/// however many they are and however much ground they read: no list is made, no look goes into the store, nothing is
/// read, nothing is sent, and the work is asked for nothing.
///
/// Example: a hundred players stand round the spaceport's landing field and talk.
#[test]
fn g_ship_quiet_players_who_stand_still_cost_nothing() {
    for players in [1u32, 100] {
        let shared = Shared::holding(0..500);
        let mut rig = shared.rig(system_kind());
        let over: Vec<u32> = (0..players).map(|k| 4 * k).collect();
        run(&mut rig, (1, 60), &over, &mut |_, _| {});
        let _ = shared.take_log();
        let mut sent = 0;
        run(&mut rig, (61, 100), &over, &mut |_, out| {
            sent += told(&out, GATEWAY).len();
        });
        let log = shared.take_log();
        assert_eq!(
            (sent, log.lists.len(), log.looks, log.reads.len()),
            (0, 0, 0, 0),
            "[G-SHIP-QUIET] {players} players"
        );
        assert_eq!(log.work.len(), 100);
        assert!(log.work.iter().all(|(g, p)| g.is_empty() & p.is_empty()));
        assert!(log.viewed);
        let stands = record_of(&rig, GATEWAY).stands();
        assert_eq!(stands, (players as usize, players as usize));
    }
}

/// ★ G-SHIP-MISS (F8-15d; written before its run): WHAT LACKS IS PASSED OVER, MADE, AND SENT IN THE TICK THAT IT LANDS
/// IN, to each gateway that reads it. The work is asked for the whole tiles first, the players in turn; for the coarser
/// copies when no whole tile lacks (ruling B92); and for two plants records at one time.
///
/// Example: a pilot lands on ground that nobody saw before. Its nearest tiles are made first; then the far hills.
#[test]
fn g_ship_miss_what_lacks_is_made_and_goes_out_as_it_lands() {
    // The realm holds the tiles 0 to 99 but the near one of the first view and three far ones.
    let shared = Shared::holding(0..100);
    {
        let mut world = shared.world();
        for x in [20, 24, 25, 26] {
            world.has.remove(&(tile(x), Kind::Ground));
        }
        world.has.remove(&(tile(19), Kind::Plants));
        world.has.remove(&(tile(20), Kind::Plants));
        world.has.remove(&(tile(21), Kind::Plants));
        (world.hands, world.window) = (0, 2);
    }
    let mut rig = shared.rig(system_kind());
    let other = says(OTHER_GATEWAY, (1, 1), &[20]);
    let sent = rig.tick([looks(&[20, 60]), other].concat());
    // The near tiles that are there go; the one that lacks does not hold them up.
    let first = told(&sent, GATEWAY);
    assert_eq!(first[..6], levels(21, 5, 0));
    assert!(first.iter().all(|(_, x, ..)| ![20, 24, 25, 26].contains(x)));
    let other = told(&sent, OTHER_GATEWAY);
    assert_eq!(other, first[..other.len()]);
    let work = |shared: &Shared| shared.world().log.work.last().cloned().expect("a tick");
    assert_eq!(
        work(&shared),
        (vec![(tile(20), 0)], vec![tile(20), tile(21)])
    );
    assert_eq!(shared.world().log.anchor, Some(tile(20)));
    // The work makes one tile of each window.
    shared.world().hands = 1;
    let sent = rig.tick(vec![]);
    let mut landed = levels(20, 5, 0);
    landed.extend(plants(20));
    assert_eq!(
        told(&sent, GATEWAY),
        landed,
        "[G-SHIP-MISS] the tile that landed"
    );
    assert_eq!(told(&sent, OTHER_GATEWAY), landed);
    // No whole tile lacks now: the coarser copies, two at a time, and the next plants.
    let sent = rig.tick(vec![]);
    let copies = vec![(tile(24), 2), (tile(25), 2)];
    assert_eq!(work(&shared), (copies, vec![tile(21), tile(19)]));
    let mut landed = levels(24, 5, 2);
    landed.extend(plants(21));
    assert_eq!(told(&sent, GATEWAY), landed);
    let _ = rig.tick(vec![]);
    assert_eq!(
        work(&shared),
        (vec![(tile(25), 2), (tile(26), 2)], vec![tile(19)])
    );
    // What the advance makes of its own accord is news too, if a view reads it, and no word if none does.
    let landing = shared.world().makes((tile(26), Kind::Ground), 0);
    let nobody = shared.world().makes((tile(900), Kind::Ground), 0);
    shared.world().lands = vec![nobody, landing];
    shared.world().hands = 0;
    let sent = rig.tick(vec![]);
    assert_eq!(told(&sent, GATEWAY), levels(26, 5, 2));
    let _ = rig.tick(vec![]);
    assert_eq!(work(&shared), (Vec::new(), Vec::new()));
    // The finest need of an open place, for the work of its own accord: tile 5 is read by nobody, then as a far tile.
    assert_eq!(shared.world().log.finest, None);
    let _ = rig.tick(looks(&[8]));
    assert_eq!(shared.world().log.finest, Some(2));
}

/// A stand that sleeps asks for nothing: its tiles leave the window at its last hold, and what another player reads of
/// them stays, at that player's need. A stand that comes back asks again.
#[test]
fn the_window_holds_what_the_served_players_lack() {
    let shared = Shared::holding(0..0);
    shared.world().window = 40;
    let mut rig = shared.rig(system_kind());
    let hold = window_ttl_ticks(&config());
    let window = |shared: &Shared| {
        let world = shared.world();
        let (ground, plants) = world.log.work.last().expect("a tick");
        (ground.len(), plants.len())
    };
    // Tile 20 is read whole by the first player; the second one, over tile 24, reads it among its far ones.
    let _ = rig.tick(looks(&[20, 24]));
    assert_eq!(window(&shared), (6, 2));
    // The first player's words stay away; the second one stands still.
    run(&mut rig, (2, 3 * hold), &[24], &mut |_, _| {});
    assert_eq!(window(&shared), (3, 2));
    assert_eq!(record_of(&rig, GATEWAY).stands(), (1, 2));
    // The three near tiles are refused for good: the far copies come up, tile 20's among them at the second one's need.
    {
        let mut world = shared.world();
        for x in [23, 24, 25] {
            world.refused.insert((tile(x), Kind::Ground));
            let gone = world.makes((tile(x), Kind::Ground), NONE_HELD);
            world.lands.push(gone);
        }
    }
    let at = 2 + 3 * hold;
    run(&mut rig, (at, 3), &[24], &mut |_, _| {});
    {
        let world = shared.world();
        let (ground, _) = world.log.work.last().expect("a tick");
        assert!(ground.contains(&(tile(20), 2)), "{ground:?}");
        assert_eq!(ground.len(), 9, "{ground:?}");
    }
    // The first player is back: its near tiles stand before every copy again.
    run(&mut rig, (at + 3, 2), &[20], &mut |_, _| {});
    let world = shared.world();
    let (ground, _) = world.log.work.last().expect("a tick");
    assert_eq!(ground[..], [20, 21, 19].map(|x| (tile(x), 0)));
}

/// ★ G-SHIP-NEVER (F8-15d; written before its run): A TILE WHOSE SOLVE WAS REFUSED IS NOT ASKED FOR AGAIN; what the
/// realm has of it goes. G-SHIP-BROKEN: A STORED RECORD THAT CANNOT BE READ LACKS AGAIN; the work makes it, and it
/// goes.
#[test]
fn a_refused_tile_is_let_be_and_a_broken_record_is_made_again() {
    let shared = Shared::holding(0..40);
    {
        let mut world = shared.world();
        // Tile 5's whole solve was refused, and its far copies are there; tile 6's stored bytes are broken.
        world.has.insert((tile(5), Kind::Ground), 2);
        world.refused.insert((tile(5), Kind::Ground));
        world.unreadable.insert((tile(6), Kind::Ground));
    }
    let mut rig = shared.rig(planet_kind());
    let sent = told(&rig.tick(looks(&[5])), GATEWAY);
    assert_eq!(sent[..4], levels(5, 5, 2), "[G-SHIP-NEVER] the copies go");
    assert_eq!(sent[4..10], levels(4, 5, 0));
    assert!(sent.iter().all(|(mark, x, ..)| (*mark == 0xEE) | (*x != 6)));
    // The broken one is work from the next tick on, whole; the refused one is not.
    shared.world().hands = 1;
    let sent = told(&rig.tick(vec![]), GATEWAY);
    let work = shared.world().log.work.last().cloned();
    assert_eq!(work, Some((vec![(tile(6), 0)], Vec::new())));
    assert_eq!(sent, levels(6, 5, 0), "[G-SHIP-BROKEN]");
    let _ = rig.tick(vec![]);
    let work = shared.world().log.work.last().cloned();
    assert_eq!(work, Some((Vec::new(), Vec::new())));
}

/// ★ G-SHIP-TORN (F8-15d; written before its run): A RECORD THAT STOPS READING ON ITS WAY IS NOT TAKEN FOR SENT. The
/// gateway gets the parts that read, the work makes the record again, and then all of it goes.
///
/// Example: a sector of the disk under a forest's plants goes bad. The gateway gets half of the trees' record; the
/// planet's shard makes the record again, and the gateway gets it whole.
#[test]
fn g_ship_torn_a_record_that_stops_reading_on_its_way_goes_again_whole() {
    let shared = Shared::holding(0..40);
    for kind in [Kind::Ground, Kind::Plants] {
        shared.world().torn.insert((tile(5), kind));
    }
    let mut rig = shared.rig(system_kind());
    let count = |rig: &Rig| rig.world.resource::<StubStats>().fine_tiles_sent;
    let sent = told(&rig.tick(looks(&[5])), GATEWAY);
    let of_5: Vec<Told> = sent.into_iter().filter(|(_, x, ..)| *x == 5).collect();
    let first = [levels(5, 5, 0)[0], plants(5)[0]];
    assert_eq!(of_5, first, "[G-SHIP-TORN] the parts that read");
    let before = count(&rig);
    shared.world().hands = 1;
    let sent = told(&rig.tick(vec![]), GATEWAY);
    let work = shared.world().log.work.last().cloned();
    assert_eq!(work, Some((vec![(tile(5), 0)], vec![tile(5)])));
    let whole = [levels(5, 5, 0), plants(5)].concat();
    assert_eq!(sent, whole, "[G-SHIP-TORN] all of it goes again");
    assert_eq!(count(&rig), before + 2);
    let quiet = told(&rig.tick(vec![]), GATEWAY);
    assert_eq!(quiet, Vec::new());
}

/// ★ G-SHIP-BACK (F8-15d; written before its run), on two shard kinds: A RECORD THAT THE WORK TAKES BACK LACKS AGAIN.
/// The gateway that has it is sent nothing. The work's window holds the tile from the next tick on, whole; a second
/// gateway whose player looks there gets everything else, and the tile in the tick that it is made in. A record that no
/// open place names is taken back without a word.
///
/// Example: a lake drains to a lower pass, so the planet's shard makes the tiles round it again. A pilot who flies in
/// meanwhile gets the hills at once and the new shore when it is made.
#[test]
fn g_ship_back_a_record_that_the_work_takes_back_is_made_and_sent_again() {
    let back = |kind: NodeKind| {
        let shared = Shared::holding(0..40);
        let mut rig = shared.rig(kind);
        let first = told(&rig.tick(looks(&[5])), GATEWAY);
        let takes_back = |shared: &Shared, x: u32| {
            let mut world = shared.world();
            world.has.remove(&(tile(x), Kind::Ground));
            world.lands.push(((tile(x), Kind::Ground), Stored::NOTHING));
        };
        takes_back(&shared, 5);
        takes_back(&shared, 39);
        let quiet = told(&rig.tick(vec![]), GATEWAY);
        let _ = shared.take_log();
        let others = told(&rig.tick(says(OTHER_GATEWAY, (1, 1), &[5])), OTHER_GATEWAY);
        let work = shared.take_log().work;
        shared.world().hands = 1;
        let made = rig.tick(vec![]);
        let made = (told(&made, GATEWAY), told(&made, OTHER_GATEWAY));
        (first, quiet, others, work, made)
    };
    let run = back(system_kind());
    let (first, quiet, others, work, made) = run.clone();
    assert_eq!(quiet, Vec::new(), "[G-SHIP-BACK] the first gateway has it");
    assert_eq!(work, vec![(vec![(tile(5), 0)], Vec::new())]);
    let without: Vec<Told> = first
        .iter()
        .filter(|(mark, x, ..)| (*mark == 0xEE) | (*x != 5))
        .copied()
        .collect();
    assert_eq!(others, without, "[G-SHIP-BACK] all but the tile");
    assert_eq!(made, (Vec::new(), levels(5, 5, 0)), "[G-SHIP-BACK]");
    assert_eq!(back(planet_kind()), run, "G-IDENTICAL");
}

/// ★ G-SHIP-AWAY (F8-15d; found by the three hundred stories, seed 45; written before its run), on two shard kinds:
/// WHAT LANDS WHILE NOBODY READS IT IS HERE FOR THE NEXT READER. What the realm found out about a record stays while an
/// open place names its tile, also a place that reads another kind of record there. So a landing changes it in any
/// case.
///
/// Example: a player waits in a valley for its trees and goes on to the next hill, from where the valley's ground is
/// read still, and not its trees. The trees are made meanwhile. The player comes back, and they go out in that tick.
///
/// PREDICTED before the cure: FAILS. The realm believes that the trees lack, so they wait for the work, and here the
/// work makes nothing. (In the game they waited behind all the trees that the work had to make first.)
#[test]
fn g_ship_away_what_lands_while_nobody_reads_it_is_here_for_the_next_reader() {
    let comes_back = |kind: NodeKind| {
        let shared = Shared::holding(0..70);
        shared.world().has.remove(&(tile(52), Kind::Plants));
        let mut rig = shared.rig(kind);
        let mut before = Vec::new();
        let mut each = |_: u64, sent: Sent| before.extend(told(&sent, GATEWAY));
        run(&mut rig, (1, 10), &[51], &mut each);
        run(&mut rig, (11, 3 * kept()), &[56], &mut each);
        let trees = shared.world().makes((tile(52), Kind::Plants), 0);
        shared.world().lands.push(trees);
        let back = 12 + 3 * kept();
        run(&mut rig, (back - 1, 1), &[56], &mut each);
        let mut now = Vec::new();
        run(&mut rig, (back, 1), &[51], &mut |_, sent| {
            now.extend(told(&sent, GATEWAY));
        });
        (before, now)
    };
    let trees = |sent: &[Told]| -> Vec<Told> {
        let mine = sent
            .iter()
            .filter(|(mark, x, ..)| (*mark, *x) == (0xEE, 52));
        mine.copied().collect()
    };
    let (before, now) = comes_back(system_kind());
    assert_eq!(trees(&before), Vec::new(), "[G-SHIP-AWAY] not made yet");
    assert_eq!(trees(&now), plants(52), "[G-SHIP-AWAY]");
    assert_eq!(comes_back(planet_kind()), (before, now), "G-IDENTICAL");
}

/// ★ G-SHIP-COARSER (F8-15d, the second review's point B10; written before its run), on two shard kinds: A RECORD OF
/// WHICH THE COARSER COPIES ALONE ARE LEFT LACKS AGAIN for each place that reads it finer, and the work is asked for
/// it; for a place that reads the copies it lacks nothing. A second gateway gets the copies at once, and the finer
/// levels in the tick that they are made in.
///
/// Example: the whole record of a valley's tile does not decode any more, and its far copies stand; the planet's shard
/// finds that when a hull lands there. A pilot who flies in meanwhile gets the valley's far form, and then all of it.
///
/// PREDICTED before the cure: FAILS (nobody asks for the tile again).
#[test]
fn g_ship_coarser_a_record_whose_copies_alone_are_left_is_made_again() {
    let coarser = |kind: NodeKind| {
        let shared = Shared::holding(0..40);
        let mut rig = shared.rig(kind);
        let _ = rig.tick(looks(&[5]));
        // (Tile 5 is read whole, tile 8 at the mean level 2.)
        for x in [5, 8] {
            let mut world = shared.world();
            let news = world.makes((tile(x), Kind::Ground), 2);
            world.lands.push(news);
        }
        let quiet = told(&rig.tick(vec![]), GATEWAY);
        let _ = shared.take_log();
        let others = rig.tick(says(OTHER_GATEWAY, (1, 1), &[5]));
        let others = told(&others, OTHER_GATEWAY);
        let work = shared.take_log().work;
        shared.world().hands = 1;
        let made = rig.tick(vec![]);
        let made = (told(&made, GATEWAY), told(&made, OTHER_GATEWAY));
        (quiet, others, work, made)
    };
    let run = coarser(system_kind());
    let (quiet, others, work, made) = run.clone();
    assert_eq!(quiet, Vec::new(), "[G-SHIP-COARSER] the first one has it");
    assert_eq!(work, vec![(vec![(tile(5), 0)], Vec::new())]);
    assert_eq!(others[..4], levels(5, 5, 2), "[G-SHIP-COARSER] the copies");
    assert_eq!(made, (Vec::new(), levels(5, 1, 0)), "[G-SHIP-COARSER]");
    assert_eq!(coarser(planet_kind()), run, "G-IDENTICAL");
}

/// ★ G-SHIP-STALL (F8-15d; written before its run), on two shard kinds: A PLAYER WHOSE WORDS STAY AWAY FOR A WHILE GETS
/// NOTHING TWICE. A view that is not stated for a hold is served no more; what the gateway holds of its ground is
/// remembered for as long as the gateway says that it keeps it, so a view that comes again after three holds brings
/// only what landed meanwhile. After that the gateway's record is let go, and everything goes again.
///
/// Example: the cable between the gateway's computer and the planet's stands still for three seconds. Every player
/// round the spaceport still holds its ground, and the planet's computer sends none of it again.
#[test]
fn g_ship_stall_a_view_that_comes_again_brings_nothing_twice() {
    let stall = |kind: NodeKind| {
        let shared = Shared::holding(0..40);
        shared.world().has.remove(&(tile(6), Kind::Ground));
        let mut rig = shared.rig(kind);
        let hold = window_ttl_ticks(&config());
        let mut sent: Vec<(u64, Vec<Told>)> = Vec::new();
        let mut each = |t: u64, out: Vec<(NodeId, MsgClass, Vec<u8>)>| {
            let out = told(&out, GATEWAY);
            sent.extend((!out.is_empty()).then_some((t, out)));
        };
        run(&mut rig, (1, 1), &[5], &mut each);
        // Two holds with no word; the tile that lacked lands while nobody is served.
        run(&mut rig, (2, 2 * hold), &[], &mut each);
        assert_eq!(record_of(&rig, GATEWAY).stands(), (0, 1));
        let landing = shared.world().makes((tile(6), Kind::Ground), 0);
        shared.world().lands = vec![landing];
        let back = 1 + 3 * hold;
        run(&mut rig, (2 + 2 * hold, hold - 1), &[], &mut each);
        run(&mut rig, (back, 1), &[5], &mut each);
        // Nothing for so long that the record goes.
        let gone = kept() + hold.div_ceil(2) + 1;
        run(&mut rig, (back + 1, gone), &[], &mut each);
        assert!(rig.world.resource::<ArtifactWants>().2.is_empty());
        assert_eq!(rig.world.resource::<OpenGround>().open_places(), 0);
        assert_eq!(rig.world.resource::<OpenGround>().looked_up(), 0);
        let mut forgotten = shared.take_log().forgotten;
        forgotten.sort_unstable();
        assert_eq!(forgotten, (0..12).map(tile).collect::<Vec<_>>());
        let again = back + 1 + gone;
        run(&mut rig, (again, 1), &[5], &mut each);
        (sent, back, again)
    };
    let (sent, back, again) = stall(system_kind());
    let times: Vec<u64> = sent.iter().map(|(t, _)| *t).collect();
    assert_eq!(
        times,
        [1, back, again],
        "[G-SHIP-STALL] the ticks that sent"
    );
    assert_eq!(
        sent[1].1,
        levels(6, 5, 0),
        "[G-SHIP-STALL] what landed meanwhile"
    );
    assert_eq!(sent[2].1.len(), sent[0].1.len() + 6);
    assert_eq!(stall(planet_kind()), (sent, back, again), "G-IDENTICAL");
}

/// ★ G-SHIP-LATE (F8-15d; written before its run; ★ restated for the gateway's own word before its run), on two shard
/// kinds: THE GATEWAY'S OWN WORD SAYS WHAT IT CAN STILL HOLD, however late its words come. A player stands over one
/// valley, then for a long time over another; all the words of that time come in one tick, and the last ones name the
/// first valley again. To the tick: as long as the gateway keeps a ground nothing goes twice, and one tick later all of
/// it goes again.
///
/// Example: the cable between the gateway's computer and the planet's is cut for ten seconds while a pilot flies to the
/// mountains and back. The gateway let the spaceport's tiles go meanwhile. The planet's computer has not counted ten
/// seconds between the two words about the spaceport, but the gateway's clock says so, and the spaceport's tiles go
/// again.
///
/// The last flight is the control: a gateway that says that it keeps a ground for ever. The shard sends nothing again,
/// and the pilot stands over a hole.
#[test]
fn g_ship_late_words_that_come_all_at_once_leave_no_hole() {
    let flight = |kind: NodeKind, kept: u64, away: u64| {
        let mut rig = Shared::holding(0..60).rig(kind);
        let beat = (window_ttl_ticks(&config()) - 1) / 2;
        let words = |after: u64, x: u32| {
            let at = TickId(1_000 + after);
            says_as(GATEWAY, CopyStatement { at, kept, copy: 1 }, &[x])
        };
        let first = told(&rig.tick(words(0, 5)), GATEWAY);
        let beats = (1..).map(|k| k * beat).take_while(|after| *after < away);
        let late = beats.flat_map(|after| words(after, 40));
        let back = words(away, 5);
        let sent = told(&rig.tick(late.chain(back).collect()), GATEWAY);
        let again: Vec<Told> = sent.into_iter().filter(|(_, x, ..)| *x < 12).collect();
        (first, again)
    };
    let (first, again) = flight(system_kind(), kept(), 210);
    assert_eq!(again, first, "[G-SHIP-LATE] the first valley goes again");
    assert_eq!(
        flight(planet_kind(), kept(), 210),
        (first.clone(), again),
        "G-IDENTICAL"
    );
    let short = flight(system_kind(), kept(), kept());
    assert_eq!(short, (first.clone(), Vec::new()), "[G-SHIP-LATE] kept");
    let long = flight(system_kind(), kept(), kept() + 1);
    assert_eq!(long, (first.clone(), first.clone()), "[G-SHIP-LATE] gone");
    let control = flight(system_kind(), 1 << 40, 210);
    assert_eq!(control, (first, Vec::new()), "[G-SHIP-LATE] the control");
}

/// ★ G-SHIP-KEPT (F8-15d; written before its run): THE GATEWAY'S SETTING COUNTS, and not the realm's own. A gateway
/// whose beat is shorter than the planet's keeps a ground for a shorter time, and one with a longer beat for a longer
/// one; the shard forgets at the tick that each of them states.
///
/// PREDICTED on the text before: does not compile (a gateway stated no such number). There the shard counted four holds
/// of its own, 84 ticks: the first gateway's player stood over a hole.
#[test]
fn g_ship_kept_each_gateway_says_for_how_long_it_keeps_a_ground() {
    for kept in [33, 66, 126, 246] {
        let sends = |away: u64| {
            let mut rig = Shared::holding(0..40).rig(system_kind());
            let mut goes = |at: u64| {
                rig.set_local_tick(at);
                let at = TickId(at);
                let words = says_as(GATEWAY, CopyStatement { at, kept, copy: 1 }, &[5]);
                told(&rig.tick(words), GATEWAY).len()
            };
            (goes(1), goes(1 + away))
        };
        let (all, _) = sends(kept);
        assert_eq!(sends(kept), (all, 0), "[G-SHIP-KEPT] {kept}: kept");
        assert_eq!(sends(kept + 1), (all, all), "[G-SHIP-KEPT] {kept}: gone");
    }
}

/// ★ G-SHIP-OPEN (F8-15d; written before its run): A VIEW WAITS FOR THE GATEWAY'S NEXT STATEMENT, which says until when
/// it was said. The words of one tick of the gateway can come in two ticks of the realm; then the ground goes in the
/// second one. Where no statement follows for a hold, the view is dropped: the gateway says it again at its next beat.
#[test]
fn g_ship_open_a_view_waits_for_the_statement_after_it() {
    let hold = window_ttl_ticks(&config());
    for (closes, goes) in [(2, true), (hold + 2, true), (hold + 3, false)] {
        let mut rig = Shared::holding(0..40).rig(system_kind());
        let states = |at: u64| states(GATEWAY, copy_at((at, 1)));
        let opens = vec![states(1), want_from(GATEWAY, Some(5))];
        let mut words = Some(opens);
        for t in 1..closes {
            rig.set_local_tick(t);
            let sent = rig.tick(words.take().unwrap_or_default());
            assert!(told(&sent, GATEWAY).is_empty(), "[G-SHIP-OPEN] tick {t}");
        }
        rig.set_local_tick(closes);
        let sent = told(&rig.tick(vec![states(closes)]), GATEWAY);
        assert_eq!(!sent.is_empty(), goes, "[G-SHIP-OPEN] at tick {closes}");
    }
}

/// ★ G-SHIP-DATED (F8-15d; written before its run), on two shard kinds: A VIEW COUNTS FROM THE STATEMENT BEFORE IT. The
/// one after it can be a later one, because the statement that closed the view's own tick can be lost. To the tick: as
/// long as the gateway keeps the ground from that first statement on nothing goes twice, and one tick later all of it
/// goes again.
///
/// Example: a gateway says at its tick 100 that a pilot looks at the spaceport, and the word that closes that tick is
/// lost. The next one comes at tick 110. The gateway keeps the spaceport to the tick 226, and not to 236.
#[test]
fn g_ship_dated_a_view_counts_from_the_statement_before_it() {
    let goes_again = |kind: NodeKind, away: u64| {
        let mut rig = Shared::holding(0..40).rig(kind);
        let states = |at: u64| states(GATEWAY, copy_at((at, 1)));
        let opens = vec![states(100), want_from(GATEWAY, Some(5))];
        let back = says(GATEWAY, (100 + away, 1), &[5]);
        let ticks = [opens, vec![states(110)], back].into_iter().zip(1..);
        let sent = ticks.map(|(words, tick)| {
            rig.set_local_tick(tick);
            told(&rig.tick(words), GATEWAY)
        });
        sent.collect::<Vec<Vec<Told>>>()
    };
    let kept_whole = goes_again(system_kind(), kept());
    assert!(kept_whole[0].is_empty() & !kept_whole[1].is_empty());
    assert_eq!(kept_whole[2], [], "[G-SHIP-DATED] kept");
    let gone = goes_again(system_kind(), kept() + 1);
    assert_eq!(gone[2], gone[1], "[G-SHIP-DATED] gone");
    assert_eq!(goes_again(planet_kind(), kept() + 1), gone, "G-IDENTICAL");
}

/// ★ G-SHIP-CUT (F8-15d; written before its run): WHAT A CUT CABLE HELD UP COSTS NOTHING. The words of the time come
/// all at once; a view that the gateway said longer than a hold before its newest word becomes no stand, because nobody
/// stands there any more.
///
/// Example: a pilot flies along the coast for twenty seconds while the cable is cut. The planet's shard makes the lists
/// of the last second's ground, and not of the whole coast.
///
/// PREDICTED on the text before: FAILS (40 stands).
#[test]
fn g_ship_cut_the_words_of_a_cut_cable_cost_the_newest_ground_alone() {
    let shared = Shared::holding(0..200);
    let mut rig = shared.rig(system_kind());
    let hold = window_ttl_ticks(&config());
    let beat = (hold - 1) / 2;
    let words = (0..40).flat_map(|k| {
        let at = (1 + u64::from(k) * beat, 1);
        says(GATEWAY, at, &[4 * k])
    });
    let _ = rig.tick(words.collect());
    assert_eq!(record_of(&rig, GATEWAY).stands(), (3, 3), "[G-SHIP-CUT]");
    assert_eq!(shared.take_log().lists.len(), 6, "[G-SHIP-CUT] the lists");
}

/// ★ G-SHIP-HUNG (F8-15d, the second review's point A6; written before its run), on two shard kinds: A PLANET'S
/// COMPUTER THAT STANDS STILL FOR SOME SECONDS SENDS NOTHING TWICE. It reads nothing for longer than the gateway keeps
/// a ground, and then it reads all the words of that time in one tick.
/// 1. A pilot looks at one valley all the time. The gateway said so at each beat, so it kept the valley, and nothing
///    goes again. Another pilot looked at a second valley in the first of those words alone: nobody stands there any
///    more, and it becomes no stand.
/// 2. A pilot looks at the first valley for the first half of that time, and then at the second one. The second valley
///    goes. The first one is remembered, and a beat later nobody is served there any more: the gateway said its last
///    word about it too long ago, though this computer reads it only now.
///
/// Example: the home planet's computer hangs for seven and a half seconds while a pilot stands at the spaceport.
///
/// PREDICTED on the text before the cure: FAILS at item 1 (the whole valley goes again).
#[test]
fn g_ship_hung_a_computer_that_stood_still_sends_nothing_twice() {
    let story = |kind: NodeKind, over: &dyn Fn(u64) -> Vec<u32>| {
        let mut rig = Shared::holding(0..60).rig(kind);
        let beat = (window_ttl_ticks(&config()) - 1) / 2;
        let first = told(&rig.tick(says(GATEWAY, (1_000, 1), &over(0))), GATEWAY);
        let beats = (1..=15).map(|k| k * beat);
        let words = beats.flat_map(|after| says(GATEWAY, (1_000 + after, 1), &over(after)));
        let sent = told(&rig.tick(words.collect()), GATEWAY);
        for _ in 0..beat {
            let _ = rig.tick(vec![]);
        }
        let again = sent.iter().filter(|told| first.contains(told)).count();
        (sent.len(), again, record_of(&rig, GATEWAY).stands())
    };
    assert_eq!(
        15 * 10,
        kept() + 24,
        "longer than the gateway keeps a ground"
    );
    let stays = |after: u64| if after == 10 { vec![5, 40] } else { vec![5] };
    let system = story(system_kind(), &stays);
    assert_eq!(system, (0, 0, (1, 1)), "[G-SHIP-HUNG] who stands still");
    assert_eq!(story(planet_kind(), &stays), system, "G-IDENTICAL");
    let flies = |after: u64| vec![if after < 80 { 5 } else { 40 }];
    let system = story(system_kind(), &flies);
    assert!(system.0 > 0, "the second valley goes");
    assert_eq!((system.1, system.2), (0, (1, 2)), "[G-SHIP-HUNG] who flew");
    assert_eq!(story(planet_kind(), &flies), system, "G-IDENTICAL");
}

/// ★ G-SHIP-BOUND (F8-15d; written before its run): A CROWD THAT LANDS ALL OVER THE PLANET IN ONE TICK STAYS INSIDE THE
/// TICK'S BOUNDS, and everything arrives. Three hundred players behind four gateways, each over its own ground, a heavy
/// tile each: no tick sends more than the realm's pace and one part, reads more from the store than the reads' pace and
/// one record, or looks into the store more often than the steps of the readers and of the census allow. (★ Behind four
/// gateways since the realm sends 160 MiB a second, F8-17a: one lane takes less than that.)
#[test]
fn g_ship_bound_a_crowd_stays_inside_the_ticks_bounds() {
    const PLAYERS: u32 = 300;
    let (shared, over) = a_crowd(PLAYERS);
    let mut rig = shared.rig(system_kind());
    let heavy = usize::from(HEAVY_PARTS) * LARGE;
    let (mut last, mut got) = (0, BTreeSet::new());
    run_by(&mut rig, (1, 90), &over, &mut |t, out| {
        let bytes = pace::bytes_to(&out, &pace::GATEWAYS);
        let log = shared.take_log();
        let read: usize = log.reads.iter().map(|(.., bytes)| *bytes).sum();
        // (A look counts as sixteen names, the name itself as one more at the census.)
        let looks = STEPS_PER_TICK / 16 + CENSUS_STEPS_PER_TICK / 17 + 2;
        assert!(bytes <= GROUND_BYTES_PER_TICK + LARGE, "tick {t}: {bytes}");
        assert!(
            read <= GROUND_READ_PER_TICK + heavy + 100,
            "tick {t}: {read}"
        );
        assert!(log.looks <= looks, "tick {t}: {} looks", log.looks);
        let out = told_to_each(&out);
        last = if out.is_empty() { last } else { t };
        got.extend(out);
    });
    // Each player: ten heavy parts, five coarse ones, two more tiles whole, nine far ones, three plants records.
    let parts = 10 + 5 + 2 * 6 + 9 * 4 + 3 * 2;
    assert_eq!(
        got.len(),
        PLAYERS as usize * parts,
        "[G-SHIP-BOUND] everything arrives"
    );
    // 197 MB at eight megabytes a tick.
    let pace = PLAYERS as usize * heavy / GROUND_BYTES_PER_TICK;
    assert!(
        (pace..pace + 60).contains(&(last as usize)),
        "{last} of {pace}"
    );
}

/// ★ THE FAR RECORD IS PACED (ruling B116 part 2; B398's far ground; MEASURED 2026-12-14: 5.5 MB in one tick passed the
/// transport's 4 MB retry buffer and never arrived): a record of ten parts, each a third of the pace, goes to a viewing
/// gateway's cache for the realm three a tick, in order, every part once; a part larger than the pace still goes, alone
/// in its tick. A view from far away, which reads no tile, gets it too.
#[test]
fn the_far_record_goes_to_a_gateway_paced_in_order() {
    let part = |k: u8, size: usize| {
        let mut p = vec![0xFA, k, 0, 0, 0];
        p.resize(size, 0);
        crate::io::bytes(p)
    };
    let mut parts: Vec<Bytes> = (0..10).map(|k| part(k, FINE_BYTES_PER_TICK / 3)).collect();
    parts.push(part(10, 2 * FINE_BYTES_PER_TICK));
    let shared = Shared::holding(0..0);
    shared.world().far = Some(parts.into());
    let mut rig = shared.rig(system_kind());
    let (mut got, mut per_tick) = (Vec::new(), Vec::new());
    let mut words = looks(&[3_000_000]);
    for _ in 0..8 {
        let out = told(&rig.tick(std::mem::take(&mut words)), GATEWAY);
        per_tick.push(out.len());
        got.extend(out.iter().map(|(_, k, ..)| *k));
    }
    assert_eq!(
        got,
        (0..=10).collect::<Vec<u32>>(),
        "every part once, in order"
    );
    assert_eq!(per_tick, vec![3, 3, 3, 1, 1, 0, 0, 0]);
    assert_eq!(record_of(&rig, GATEWAY).far_next, 11);
    assert!(
        !shared.world().log.viewed,
        "a view that reads no tile asks for no work"
    );
    // ★ Where the gateway asks for the head of the ground again, none of it goes twice. For another copy the record
    // goes from its first part.
    assert!(told(&rig.tick(vec![want_from(GATEWAY, None)]), GATEWAY).is_empty());
    let other = says(GATEWAY, (2, 2), &[3_000_000]);
    assert_eq!(told(&rig.tick(other), GATEWAY).len(), 3);
    // A head want of a gateway that no view named is nothing here.
    let _ = rig.tick(vec![want_from(OTHER_GATEWAY, None)]);
    assert!(
        !rig.world
            .resource::<ArtifactWants>()
            .2
            .contains_key(&OTHER_GATEWAY)
    );
}

/// ★ G-FAR-AGAIN, the ship's half (F8-15d): ANOTHER FAR RECORD GOES FROM ITS FIRST PART. The planet's computer finds
/// the lower spill of a lake and makes its far record again: once while a gateway has got three of the first one's five
/// parts, and once after the second one went whole. While the realm has none, nothing goes.
///
/// PREDICTED on the text before: FAILS at the second record, which went on at its fourth part.
#[test]
fn g_far_again_another_far_record_goes_from_its_first_part() {
    let record = |from: u8, parts: u8| -> Option<Arc<[Bytes]>> {
        let part = |k: u8| {
            let mut bytes = vec![0xFA, k, 0, 0, 0];
            bytes.resize(FINE_BYTES_PER_TICK / 3, 0);
            crate::io::bytes(bytes)
        };
        Some((from..from + parts).map(part).collect())
    };
    let shared = Shared::holding(0..0);
    shared.world().far = record(0, 5);
    let mut rig = shared.rig(system_kind());
    let mut words = looks(&[3_000_000]);
    let mut goes = || -> Vec<u32> {
        let out = told(&rig.tick(std::mem::take(&mut words)), GATEWAY);
        out.iter().map(|(_, k, ..)| *k).collect()
    };
    assert_eq!(goes(), [0, 1, 2]);
    shared.world().far = record(10, 5);
    assert_eq!(goes(), [10, 11, 12]);
    assert_eq!(goes(), [13, 14]);
    assert!(goes().is_empty(), "the same record goes once");
    shared.world().far = None;
    assert!(goes().is_empty());
    shared.world().far = record(20, 2);
    assert_eq!(goes(), [20, 21]);
    assert!(goes().is_empty());
}

/// ★ G-SHIP-COPY (F8-15d, ruling PH83; the step 1 plan's §3.122; written before its run), on two shard kinds: ANOTHER
/// COPY OF THE GATEWAY'S GETS EVERYTHING AGAIN, the record on its way from its first level. The same copy gets nothing
/// twice, also where the gateway asks for the head of the ground again. What was said for the copy before is served no
/// more, and the realm forgets it within a beat; the gateway itself stays known while its last word is not older than
/// it keeps a ground.
///
/// Example: the last pilot over the home planet logs out, and the gateway lets its copy of the ground go. A miner logs
/// in there a minute later through the same gateway, and gets all of the ground.
///
/// PREDICTED on the text before: does not compile (a copy had no number). There a head want alone started the record
/// over, so a head want that was lost left a hole for good.
#[test]
fn g_ship_copy_another_copy_gets_the_whole_ground_again() {
    let story = |kind: NodeKind| {
        let shared = Shared::holding(0..60);
        shared.world().heavy.insert(5);
        let mut rig = shared.rig(kind);
        let head = || vec![want_from(GATEWAY, None)];
        let late = || vec![want_from(GATEWAY, Some(40))];
        let first = told(&rig.tick(says(GATEWAY, (700, 1), &[5])), GATEWAY);
        let same = [head(), says(GATEWAY, (701, 1), &[5])].concat();
        let same = told(&rig.tick(same), GATEWAY);
        // A view of the last copy whose closing word was lost; then a gateway that started again: its ticks begin anew.
        let other = [late(), says(GATEWAY, (1, 2), &[5])].concat();
        let other = told(&rig.tick(other), GATEWAY);
        let third = [late(), vec![states(GATEWAY, copy_at((2, 3)))]].concat();
        let third = told(&rig.tick(third), GATEWAY);
        for _ in 0..(window_ttl_ticks(&config()) - 1) / 2 {
            let _ = rig.tick(Vec::new());
        }
        let g = record_of(&rig, GATEWAY);
        let left = (g.stands(), g.sent.len());
        let open = rig.world.resource::<OpenGround>().open_places();
        let mut is_known = |tick: u64| {
            rig.set_local_tick(tick);
            let _ = rig.tick(Vec::new());
            let wants = rig.world.resource::<ArtifactWants>();
            wants.2.contains_key(&GATEWAY)
        };
        let known = [is_known(1 + kept()), is_known(2 + kept())];
        (first, same, other, third, left, open, known)
    };
    let run = story(system_kind());
    let (first, same, other, third, left, open, known) = run.clone();
    let goes_on: Vec<Told> = (4..8).map(|k| ground(5, k, 0)).collect();
    assert_eq!(same, goes_on, "[G-SHIP-COPY] the same copy");
    assert_eq!(other, first, "[G-SHIP-COPY] another copy");
    assert_eq!(third, Vec::new(), "[G-SHIP-COPY] a word for nobody");
    assert_eq!((left, open), (((0, 0), 0), 0), "[G-SHIP-COPY] what stays");
    assert_eq!(known, [true, false], "[G-SHIP-COPY] the gateway");
    assert_eq!(story(planet_kind()), run, "G-IDENTICAL");
}

/// One run of G-SHIP-ROOM's second half on a shard of the kind `kind`: the messages to the gateway in each of the ticks
/// whose lane has room for so many small messages as `rooms` says.
fn fine_room_run(kind: NodeKind, rooms: &[usize]) -> Vec<Vec<Told>> {
    use crate::runtime::{BULK_AHEAD_BYTES, BULK_FRAME_FLOOR_BYTES};
    let shared = Shared::default();
    {
        let mut world = shared.world();
        world.has.insert((tile(0), Kind::Ground), 0);
        world.has.insert((tile(0), Kind::Plants), 0);
        let far = (0..3).map(|k| crate::io::bytes(vec![0xFA, k, 0, 0, 0]));
        world.far = Some(far.collect());
    }
    let mut rig = shared.rig(kind);
    let mut asks = looks(&[0]);
    let mut run = Vec::new();
    for room in rooms {
        let waits = BULK_AHEAD_BYTES - room * BULK_FRAME_FLOOR_BYTES;
        let lanes = &mut rig.world.resource_mut::<OutboundBox>().2;
        let _ = lanes.insert(GATEWAY, waits);
        run.push(told(&rig.tick(std::mem::take(&mut asks)), GATEWAY));
    }
    run
}

/// ★ G-SHIP-ROOM, its second half (F8-15a, ruling PH83; the step 1 plan's §3.118 item 4; ★ its order restated by F8-15d
/// before its run), on two shard kinds (HR4): the far record, the ground and the plants share what the lane toward the
/// gateway takes, in this order, and each of them goes on where it stopped.
///
/// PREDICTED for a lane that always says that it has room: FAILS at the first tick, where all eleven parts go out.
#[test]
fn g_ship_room_the_far_record_the_ground_and_the_plants_share_the_lane() {
    let rooms = [0, 1, 4, 3, 2, 100, 100];
    let far = |k: u32| (0xFA, k, 0, 0);
    let want: Vec<Vec<Told>> = vec![
        Vec::new(),
        vec![far(0)],
        vec![far(1), far(2), ground(0, 0, 5), ground(0, 0, 4)],
        levels(0, 3, 1),
        vec![ground(0, 0, 0), plants(0)[0]],
        vec![plants(0)[1]],
        Vec::new(),
    ];
    let system = fine_room_run(system_kind(), &rooms);
    assert_eq!(system, want);
    assert_eq!(system, fine_room_run(planet_kind(), &rooms), "G-IDENTICAL");
}

/// ★ G-PAUSE-HOLDS, the ship's half (F8-15d; the step 1 plan's §3.122): the work of each tick hears whether the realm
/// steps its bodies, and a paused realm does not. On two shard kinds.
///
/// PREDICTED before the build: does not compile (the work has no such word).
#[test]
fn g_pause_holds_the_work_hears_that_the_realm_is_paused() {
    use crate::stub::pause::{PauseMark, RealmPause};
    for kind in [system_kind(), planet_kind()] {
        let shared = Shared::holding(0..4);
        let mut rig = shared.rig(kind);
        rig.tick(vec![]);
        rig.world.resource_mut::<RealmPause>().mark = Some(PauseMark {
            fence: Fence(1),
            since: TickId(1),
            released: false,
        });
        rig.tick(vec![]);
        rig.world.resource_mut::<RealmPause>().mark = None;
        rig.tick(vec![]);
        assert_eq!(shared.take_log().steps, [true, false, true], "{kind:?}");
    }
}

/// The work reads the realm's own store when the shard holds one.
#[test]
fn the_providers_work_reads_the_realms_own_store() {
    let shared = Shared::holding(0..0);
    let mut rig = shared.rig(system_kind());
    let _ = rig.tick(vec![]);
    assert_eq!(shared.world().log.with_store, 0);
    *rig.world
        .resource_mut::<crate::stub::exterior::RealmStore>() =
        crate::stub::exterior::RealmStore(Some(Box::new(crate::io::mem::MemStore::default())));
    let _ = rig.tick(vec![]);
    assert_eq!(shared.world().log.with_store, 1);
}
