//! ★ THE GROUND SERVED BY PLACES (F8-15d, ruling PH83; the step 1 plan's §3.122): the gateway's half of
//! [`vd_core::ground_place`]. [`super::artifact`] asks the realms' computers for their grounds and keeps what they
//! send, one copy for all sessions; this module says where each session looks and serves it from that copy.
//!
//! WHY BY PLACES. Before, each beat made the list of the tiles of every view of every session again, and read it from
//! the first name to the last. RUN (release, a planet of the home planet's size, 2 m over the ground): 2 634 names a
//! view, 1.1 s in one tick of 50 ms for a thousand players round one landing field, who all read the same ground. Now,
//! at every tick:
//!
//! 1. **THE TURN** — each session has its own tick in a beat. It names the PLACES that its views of the drawn realms
//!    read (`vd_terrain::fine::place`: its own view, the views ahead of it, the place where it lands), and says the
//!    views to the realm's computer, which names the same places. A place that many sessions read is one list, made
//!    once.
//! 2. **THE SERVE** — the session reads its places in their order. What the gateway has and the client lacks goes, as
//!    far as the client's line has room; what the gateway lacks is passed over, and its landing is news to every reader
//!    that passed it ([`Follow`]). A session that used its share of the tick's work goes on after the others.
//! 3. **THE SWEEP** — a place that nobody named for [`PLACE_KEPT_HOLDS`] holds closes, and the tiles that no open place
//!    names leave the memory.
//!
//! So a tick costs what is new: a view over another cell, a tile that landed, a message that goes. A player who stands
//! still costs some millionths of a second a beat.
//!
//! **Example.** A thousand walkers stand round one landing field and one pilot flies in. The walkers' fourteen places
//! are open, and each walker's turn finds nothing due. The pilot's turn opens some places ahead of the hull, and says
//! the views to the planet's computer; the tiles come, and each one goes to the pilot alone.

use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::Arc;

use vd_core::ground_place::{Follow, GroundTile, Look, Place, PlaceId, Places};
use vd_core::pose::RealmId;
use vd_core::{NodeId, TickId};
use vd_sim::io::Bytes;
use vd_sim::runtime::{ClockSample, OutboundBox, bulk_weight};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::place::PlaceName;
use vd_wire::session_flow::{ArtifactView, GatewayToShard};

use super::artifact::{GatewayArtifact, Piece, PlantsPiece, Statement, session_views};
use super::routing::push_passing;
use super::{FineLead, GatewayConfig, GatewaySessions, GatewayStats, Session, SessionPhase};
use crate::scene::Ground;

/// ★ HOW MANY HOLDS THE GATEWAY KEEPS A PLACE after the last word that named it (a hold being the window keep-alive's
/// lifetime, 21 ticks in the game): 126 ticks, about six seconds. The gateway states the number itself to the realm's
/// computer ([`GatewayArtifact::statement`]), so nobody else counts on another one.
///
/// It is a balance. A pilot who turns back within this time finds the ground still here, and nothing goes a second time
/// from the realm's computer. A longer time costs memory: a pilot at 8 km/s leaves about fifty kilometres of ground
/// behind in it.
pub(crate) const PLACE_KEPT_HOLDS: u64 = 6;

/// ★ HOW MUCH WORK A TICK DOES, all sessions together, in STEPS. A step is a look at a name that has nothing for the
/// client. RUN (release, beside other work): 24 ns in a crowd that stands round one place, and 130 to 250 ns where each
/// pilot has ground of its own, because the processor finds none of it in its cache. A full tick took 2 to 3 ms of its
/// 50 in such a crowd, and at most 25 ms while two hundred such pilots log in at one moment.
///
/// ★ EACH KIND OF WORK COUNTS FOR WHAT IT COSTS there ([`OPEN_STEPS`], [`SEND_STEPS`]). Before, a tick had a tenth of
/// these steps, and a look took as many of them as an opened name. **Example.** Two hundred pilots fly at 1 km/s over
/// ground of their own. Their looks took the steps of every tick, so each pilot was served late at every beat, for
/// ever, and the book of the places that they had left grew without end. Now they take a third of a tick's steps, or a
/// half where all of the ground is here.
pub(super) const STEPS_PER_TICK: usize = 163_840;

/// How many steps each name of a place that opens counts for: the list is made and its names are filed (RUN about 300
/// ns).
pub(super) const OPEN_STEPS: usize = 3;

/// How many steps a message that goes to a client counts for (RUN about 400 ns with those pilots, 70 ns in the crowd).
pub(super) const SEND_STEPS: usize = 3;

/// How many steps one session takes before the next one has its go.
pub(super) const STEPS_PER_GO: usize = 512;

/// ★ HOW MANY NAMES OF CLOSED PLACES A TICK FORGETS (RUN about 0.13 µs each): more than a tick can open, so the book
/// never grows for longer than its places are kept. When a crowd leaves, its places close over some seconds.
pub(super) const FORGET_NAMES_PER_TICK: usize = STEPS_PER_TICK / 2;

/// ★ HOW MANY FINE TILES A SESSION'S RECORD HOLDS before the ones that no open place names leave it. A pilot at 8 km/s
/// passes it in some minutes. A tile whose name went goes a second time where the pilot comes back; the client has it
/// and drops it.
pub(super) const TILES_REMEMBERED: usize = 32_768;

/// How many names of a full record a turn looks at.
const TILES_TRIMMED: usize = 1_024;

/// The mean levels that a finished tile of the fine level `level` carries, its raster among them: a client that has
/// nothing of a tile has it "from past the coarsest" (ruling B95: each fine level its own count).
fn fine_levels(level: u8) -> u8 {
    FineLevel::from_id(level).map_or(0, |level| level.mean_levels() as u8 + 1)
}

/// ★ WHAT A CLIENT GOT OF A THING THAT CAN CHANGE while the ground's digest stays: the one that goes to it, and how
/// many of its messages went. `None` where this gateway does not know what the client has.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Newest {
    of: Option<Arc<Vec<Bytes>>>,
    pub(crate) went: usize,
}

impl Newest {
    /// The client has all of this one.
    fn all_of(one: &Arc<Vec<Bytes>>) -> Newest {
        Newest {
            of: Some(Arc::clone(one)),
            went: one.len(),
        }
    }

    /// ★ THE NEWEST ONE GOES, from its first message on, where it is not the one that the client got. Where there is
    /// none, the client keeps what it has.
    fn follows(&mut self, newest: &Arc<Vec<Bytes>>, load: &mut Load<'_>) {
        if newest.is_empty() {
            return;
        }
        if self.of.as_ref() != Some(newest) {
            self.went = 0;
        }
        self.of = Some(Arc::clone(newest));
        load.sends(newest, &mut self.went);
    }
}

/// ★ WHAT A CLIENT GOT OF A PLANTS PIECE: how many messages, of which landing, and whether that is all of it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
struct PieceWent {
    of: (u64, u64),
    messages: usize,
    is_whole: bool,
}

impl PieceWent {
    /// ★ THE PIECE GOES ON where its last message stopped. ★ Where another one landed in its place since (F8-15d), the
    /// client has some messages of a piece that nobody has any more, so the new one goes from its first message on. A
    /// client that has the piece whole keeps it.
    ///
    /// **Example.** A pilot's slow line has the first of three messages of a forest's rocks when another computer takes
    /// the planet over and makes them anew, in two messages. The pilot gets both.
    fn follows(&mut self, piece: &Piece, load: &mut Load<'_>) -> Look {
        if self.is_whole {
            return Look::Pass;
        }
        if self.of != piece.landing {
            self.of = piece.landing;
            self.messages = 0;
        }
        let look = load.sends(&piece.messages, &mut self.messages);
        self.is_whole = look == Look::Pass;
        look
    }
}

/// ★ WHAT ONE SESSION'S CLIENT HAS OF ONE REALM'S GROUND, and how far its readers came. The record stands as long as
/// the client draws the realm: the client lets a ground go with its realm alone, so a tile goes to a client once.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct SessionGround {
    /// The digest that the client said it holds the realm's head and pyramid at, until another ground's head goes to
    /// it.
    pub(crate) held: Option<[u64; 2]>,
    /// The digest that the rest stands for. Where the realm states another one, the client starts its ground over.
    pub(crate) digest: Option<[u64; 2]>,
    /// ★ WHETHER THE CLIENT HELD ANOTHER WORLD'S GROUND OF THIS REALM BEFORE. Its words about those tiles can still be
    /// on their way, and they name no world ([`SessionGround::states`]).
    is_changed: bool,
    /// ★ THE STATEMENT THAT THE CLIENT IS SERVED, from its head to its end, while a newer one may stand already: the
    /// client takes the parts that the head announced, and another head would start its ground over.
    pass: Option<Arc<Statement>>,
    /// How many messages of it went: nought nothing, one the head.
    pub(crate) parts: usize,
    /// What the client got of each group that can change behind the pass ([`Statement::late`]).
    late: [Newest; 2],
    /// What the client got of the far record.
    pub(crate) far: Newest,
    /// Which copy of the gateway's ([`GatewayArtifact::life`]) the readers are of.
    life: u64,
    /// How many messages of each of the artifact's own tiles went: its rows, then its rock record's parts (ruling
    /// B263).
    tiles: BTreeMap<(u8, u32, u32), usize>,
    /// The finest level of each fine tile that went, or that the client said it holds.
    pub(crate) fine: BTreeMap<GroundTile, u8>,
    /// What went of each plants piece.
    plants: BTreeMap<PlantsPiece, PieceWent>,
    /// The readers of the places that the session's views name, in the order that they are served.
    readers: Readers,
    /// The fine tile that the look for old names came to.
    trimmed: Option<GroundTile>,
}

/// A session's readers over one realm: the artifact's own tiles, the fine ground, and the plants.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct Readers {
    tiles: Vec<Follow>,
    fine: Vec<Follow>,
    plants: Vec<Follow>,
}

/// ★ THE READERS OF THE PLACES THAT ARE NAMED NOW, each place once, where it was named first. A reader that stays goes
/// on where it was.
fn follow(readers: &mut Vec<Follow>, named: &[PlaceId]) {
    let mut before = std::mem::take(readers);
    for id in named {
        if readers.iter().any(|reader| reader.id() == *id) {
            continue;
        }
        let stays = before.iter().position(|reader| reader.id() == *id);
        readers.push(stays.map_or_else(|| Follow::new(*id), |at| before.swap_remove(at)));
    }
}

impl SessionGround {
    /// ★ THE RECORD MEETS THE GATEWAY'S COPY. Where the realm states another world, the client starts its ground over,
    /// and so does this record, but for what the client said it holds. Where only the copy is another one, everything
    /// that the client got stands, and only the readers begin again.
    ///
    /// **Example.** The home planet's computer dies and another one takes the planet over. The pilots over the planet
    /// keep the ground that they have, and none of it goes to them a second time.
    fn meets(&mut self, cache: &GatewayArtifact) {
        if self.digest != Some(cache.digest) {
            *self = SessionGround {
                held: self.held,
                digest: Some(cache.digest),
                is_changed: self.digest.is_some(),
                ..SessionGround::default()
            };
        }
        if self.life != cache.life {
            self.life = cache.life;
            self.readers = Readers::default();
        }
    }

    /// ★ THE CLIENT SAYS THAT IT HOLDS THE GROUND `digest`: its head and its pyramid.
    ///
    /// ★ AT ANOTHER GROUND'S HEAD A CLIENT LETS GO OF WHAT IT HAS (F8-15d), so its word counts only of the ground whose
    /// head went to it last. Before a head went no word counts: it can be about a ground that is gone, and the head
    /// that goes next brings the word again. **Example.** The home planet states an older ground for some seconds, and
    /// then the first one again. The pilot's client dropped the first one at the older one's head. Before, that ground
    /// still counted as held, and the pilot never got it again.
    pub(crate) fn holds(&mut self, digest: [u64; 2]) {
        if (self.parts > 0) & (self.digest == Some(digest)) {
            self.held = Some(digest);
        }
    }

    /// ★ THE CLIENT SAYS THAT IT HOLDS A FINE TILE from its level `held` up (rulings B81 Q3 and B86 item 7): those
    /// levels count as sent.
    ///
    /// ★ NOT WHILE IT MAY SPEAK OF ANOTHER WORLD (F8-15d). The word names a tile and no world. So where the realm's
    /// world changed under this client, its words count again once it said that it holds the new one: the client says
    /// everything in order. **Example.** A pilot stands on the home planet when its computer comes back with a ground
    /// that was solved again. The pilot's slow line still carries tiles of the older ground, and the client names them.
    /// Before, the new ground's tiles at those places never came.
    pub(crate) fn states(&mut self, tile: GroundTile, held: u8) {
        if self.is_changed & (self.held != self.digest) {
            return;
        }
        let sent = self.fine.entry(tile).or_insert(held);
        *sent = (*sent).min(held);
    }

    /// ★ THE COARSE GROUND, which every rung stands on: the realm's head; the artifact's own tiles that the views
    /// reach; then the pyramid, the coast and the wind.
    ///
    /// ★ TO A CLIENT THAT HOLDS THEM, WHAT CHANGED SINCE goes in their place: each group of the newest statement that
    /// is not the one that the client got, whole. Where the client held the ground before this gateway served it, the
    /// gateway knows no group, and both go once; the client drops the one that it has.
    ///
    /// **Example.** Forty pilots hold the home planet when its climate's record lands. Each of them gets the record's
    /// 44 parts and nothing else. A pilot who logs in after them is served the newest statement alone.
    fn coarse(&mut self, cache: &GatewayArtifact, newest: &Arc<Statement>, load: &mut Load<'_>) {
        let is_held = self.held == Some(cache.digest);
        let pass = self.pass.take().or_else(|| Some(Arc::clone(newest)));
        self.pass = pass.filter(|_| !is_held);
        if let Some(pass) = &self.pass {
            load.sends(&pass.stream[..1], &mut self.parts);
            self.held = self.held.filter(|_| self.parts == 0);
        }
        let went = &mut self.tiles;
        load.reads(
            &cache.places,
            &mut self.readers.tiles,
            &mut |load, tile, _| {
                let tile = (tile.1, tile.2, tile.3);
                let messages = cache.tile_messages(tile).unwrap_or_default();
                load.sends(&messages, went.entry(tile).or_default())
            },
        );
        let Some(pass) = &self.pass else {
            let groups = self.late.iter_mut().zip(&newest.late);
            groups.for_each(|(got, newest)| got.follows(newest, load));
            return;
        };
        if load.sends(&pass.stream, &mut self.parts) == Look::Pass {
            self.late = pass.late.each_ref().map(Newest::all_of);
        }
    }

    /// ★ THE FINE GROUND: the far record, once the client holds the realm's head and pyramid (ruling B116 part 2:
    /// MEASURED before, served after the fine levels it waited while the tiles took every beat's room, and until it
    /// came rung 13 and up drew no lake at all); then the fine levels by the session's own distance (ruling B87); then
    /// the plants (B386–B391).
    ///
    /// Of a tile the coarsest level goes first, and of a view the nearest tile, whole, as the realm's computer sends
    /// them. MEASURED against the far copies of every tile first (2026-10-21, the walker's stand, three logins): 5 300
    /// to 7 000 pieces built on the rough ground against 3 400 to 3 600, and the ground complete at 97 to 103 s
    /// against 75 to 85 s.
    fn fine(&mut self, cache: &GatewayArtifact, load: &mut Load<'_>) {
        if self.held == Some(cache.digest) {
            self.far.follows(&cache.far.whole, load);
        }
        let went = &mut self.fine;
        load.reads(
            &cache.places,
            &mut self.readers.fine,
            &mut |load, tile, need| {
                let held = went.get(&tile).copied();
                let mut held = held.unwrap_or_else(|| fine_levels(tile.0));
                while held > need {
                    // (A level that is not here holds every finer one of its tile back: its landing is news.)
                    let Some(record) = cache.ground_of(tile, held - 1) else {
                        return Look::Pass;
                    };
                    if load.is_over() {
                        return Look::Stop;
                    }
                    // (A record that starts inside the go goes whole.)
                    record.iter().for_each(|message| load.send(message));
                    held -= 1;
                    went.insert(tile, held);
                }
                Look::Pass
            },
        );
        let went = &mut self.plants;
        load.reads(
            &cache.places,
            &mut self.readers.plants,
            &mut |load, tile, _| {
                let (_, face, tx, ty) = tile;
                for (kind, piece) in cache.plants_of(tile) {
                    let got = went.entry((face, tx, ty, *kind)).or_default();
                    if got.follows(piece, load) == Look::Stop {
                        return Look::Stop;
                    }
                }
                Look::Pass
            },
        );
    }

    /// ★ THE RECORD OF A LONG FLIGHT STAYS SMALL: once it holds more than [`TILES_REMEMBERED`] fine tiles, each turn
    /// looks at some of them, and those that no open place names leave it, their plants too.
    fn trims(&mut self, places: &Places) {
        if self.fine.len() <= TILES_REMEMBERED {
            return;
        }
        let from = self.trimmed.map_or(Unbounded, Excluded);
        let turn = self.fine.range((from, Unbounded)).take(TILES_TRIMMED);
        let turn: Vec<GroundTile> = turn.map(|(tile, _)| *tile).collect();
        // (Short of its share, the look came to the end: the next one begins at the first tile again.)
        self.trimmed = turn.last().copied().filter(|_| turn.len() == TILES_TRIMMED);
        for tile in turn {
            if places.naming(tile).next().is_some() {
                continue;
            }
            self.fine.remove(&tile);
            // (The plants stand on the 16 m tiles alone: a coarser tile with the same numbers is another place.)
            let (level, face, tx, ty) = tile;
            if level == FineLevel::L2.id() {
                let pieces = (face, tx, ty, 0)..=(face, tx, ty, u8::MAX);
                let pieces = self.plants.range(pieces).map(|(piece, _)| *piece);
                let pieces: Vec<PlantsPiece> = pieces.collect();
                pieces.iter().for_each(|piece| {
                    self.plants.remove(piece);
                });
            }
        }
    }
}

/// ★ THE SESSION FORGETS A REALM'S GROUND (2026-09-27): what its client stated it holds and what it was sent, in the
/// same pass as the scene delta that tells the client the realm left. The client keeps the realm's ground for some
/// seconds more (F8-15a), and says so again at the head. Example: a far planet leaves a pilot's picture for one tick
/// and comes back; the pilot's next turn serves the planet's head, and what the client still holds goes no second time.
pub(crate) fn forget_for_session(session: &mut Session, realm: RealmId) {
    session.ground.remove(&realm);
}

/// ★ ONE SESSION'S TURN AT THE GROUND, while it stands in the tick's queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GroundTurn {
    /// What the client's line had room for when the turn came, less what went since.
    room: usize,
    /// Whether the views of this turn are named and said.
    named: bool,
}

/// What goes to one client in one go: as far as its line has room, and as far as the go's share of steps lasts.
struct Load<'a> {
    client: NodeId,
    room: usize,
    share: usize,
    used: usize,
    /// How many names were looked at, and how many messages went.
    looked: usize,
    served: u64,
    outbox: &'a mut OutboundBox,
}

impl Load<'_> {
    /// Whether the go is over: the line's room or the share ended.
    fn is_over(&self) -> bool {
        (self.room == 0) | (self.used >= self.share)
    }

    /// One message goes, whole also where the room ends inside it.
    fn send(&mut self, message: &Bytes) {
        self.outbox.push_bulk(self.client, Arc::clone(message));
        self.room = self.room.saturating_sub(bulk_weight(message.len()));
        self.used += SEND_STEPS;
        self.served += 1;
    }

    /// The messages from `next` on go, one by one while there is room: a deep basin's rock record is 3 MB, and what
    /// does not fit goes at the next turn. Whether they all went.
    fn sends(&mut self, messages: &[Bytes], next: &mut usize) -> Look {
        while let Some(message) = messages.get(*next) {
            if self.is_over() {
                return Look::Stop;
            }
            self.send(message);
            *next += 1;
        }
        Look::Pass
    }

    /// The places are read on in their order: `look` handles each name that is due.
    fn reads(
        &mut self,
        places: &Places,
        readers: &mut [Follow],
        look: &mut dyn FnMut(&mut Load<'_>, GroundTile, u8) -> Look,
    ) {
        for reader in readers {
            if self.is_over() {
                return;
            }
            let steps = self.share - self.used;
            let looked = reader.read(places, steps, &mut |tile, need| look(self, tile, need));
            self.used += looked;
            self.looked += looked;
        }
    }
}

/// What the tick's serve has at hand.
struct Desk<'a> {
    lead: FineLead,
    now: TickId,
    beat: u64,
    /// For how many ticks the gateway keeps a place after its last word ([`PLACE_KEPT_HOLDS`]).
    kept: u64,
    /// How many steps the tick has left.
    steps: usize,
    artifacts: &'a mut BTreeMap<RealmId, GatewayArtifact>,
    stats: &'a mut GatewayStats,
    outbox: &'a mut OutboundBox,
}

impl Desk<'_> {
    /// ★ ONE GO OF A SESSION: once a turn its views are named and said, also where its line is full; then its client is
    /// served. Whether nothing is left to do for it until its next turn.
    ///
    /// ★ ONE ROOM FOR THE WHOLE SESSION, over every realm that it draws: what its line had room for at its turn
    /// ([`OutboundBox::bulk_room`]; F8-15a, ruling PH83, the step 1 plan's §3.118 item 3 (n)). On a fast line that is
    /// the ruled pace, two and a half megabytes a beat (ruling B86 item 8). MEASURED (2026-10-21, the walker's stand
    /// 3.2 km over the home belt): a login is 121 MB of ground, and every tile landed at 44 s; at two megabytes a
    /// second it was 82 s. On a slower line each turn adds what the line carried since the last one, and the rest waits
    /// here, where it can still change its order.
    ///
    /// ★ COARSE FIRST, EVERY REALM, THEN THE FINE GROUND (rulings B86 item 3 and B88): the ground that every rung
    /// stands on, and a far planet's whole look, go before any realm's fine levels, which only refine that ground.
    /// MEASURED before (the walker on the home belt): the fine levels went first inside the home planet's turn and took
    /// the room for about 30 s, the pyramid waited, the client built 16 pieces of ground in those 30 s, and the far
    /// planets' heads waited 20 s.
    fn go(&mut self, session: &mut Session, turn: &mut GroundTurn) -> bool {
        let is_first = !std::mem::replace(&mut turn.named, true);
        if is_first {
            self.names(session);
        }
        let room = turn.room.min(self.outbox.bulk_room(session.client));
        if room == 0 {
            self.stats.artifact_serves_held += u64::from(is_first);
            return true;
        }
        let mut load = Load {
            client: session.client,
            room,
            share: self.steps.min(STEPS_PER_GO),
            used: 0,
            looked: 0,
            served: 0,
            outbox: self.outbox,
        };
        let grounds = session.scene.grounds();
        for ground in grounds {
            if let Some((cache, newest)) = whole_at(self.artifacts, ground) {
                let own = session.ground.entry(ground.realm).or_default();
                own.meets(cache);
                let is_held = own.held == Some(cache.digest);
                self.stats.artifact_parts_skipped += u64::from(is_first & is_held);
                own.coarse(cache, newest, &mut load);
            }
        }
        for ground in grounds {
            if let Some((cache, _)) = whole_at(self.artifacts, ground) {
                let own = session.ground.entry(ground.realm).or_default();
                own.fine(cache, &mut load);
            }
        }
        self.steps = self.steps.saturating_sub(load.used);
        self.stats.ground_names += load.looked as u64;
        self.stats.artifact_parts_served += load.served;
        turn.room = turn.room.saturating_sub(room - load.room);
        (load.room == 0) | (load.used < load.share)
    }

    /// ★ THE SESSION'S VIEWS, NAMED AND SAID: of each drawn realm whose ground the gateway keeps, the session's own
    /// view, the views ahead of it and the place where it lands ([`session_views`]).
    ///
    /// ★ NAMED HERE FIRST, THEN SAID. A view goes to the realm's computer only once its places are open here, so
    /// whatever that computer sends for the view finds somebody who reads it. Before the terrain's body is known no
    /// view is said: this gateway could not name what comes.
    fn names(&mut self, session: &mut Session) {
        for at in 0..session.scene.grounds().len() {
            let ground = session.scene.grounds()[at].clone();
            let cache = self.artifacts.get_mut(&ground.realm);
            let Some(cache) = cache.filter(|cache| cache.digest == ground.digest) else {
                continue;
            };
            if !cache.learns(&ground.look) {
                // (Another body under the same digest: its places are not the ones that were named, so the ground is
                // asked for anew at the next beat.)
                self.artifacts.remove(&ground.realm);
                continue;
            }
            let Some(rules) = &cache.rules else {
                continue;
            };
            let views = session_views(session, ground.realm, self.lead, rules);
            if views.is_empty() {
                continue;
            }
            let own = session.ground.entry(ground.realm).or_default();
            own.meets(cache);
            let opened = own.names(cache, &views, self.now);
            own.trims(&cache.places);
            self.steps = self.steps.saturating_sub(OPEN_STEPS * opened);
            self.stats.ground_names += opened as u64;
            self.says(&ground, &views);
        }
    }

    /// ★ THE VIEWS ARE SAID to the realm's computer. After the last view of the tick the gateway states its own copy
    /// ([`serve_grounds`]), so that computer knows between which two ticks each view was said. Where the last statement
    /// is more than a beat old, or this copy had none yet, one more goes before the first view.
    ///
    /// Both are passing words: a view that is lost comes again at the next beat, and a statement that is lost makes the
    /// time between two of them longer ([`vd_wire::session_flow::CopyStatement`]).
    fn says(&mut self, ground: &Ground, views: &[ArtifactView]) {
        let Some(cache) = self.artifacts.get_mut(&ground.realm) else {
            return;
        };
        let stated = cache.stated_at;
        let is_old = stated.is_none_or(|at| self.now.0.saturating_sub(at.0) > self.beat);
        let first = is_old.then(|| cache.statement(self.now, self.kept));
        cache.stated_at = first.map_or(stated, |_| Some(self.now));
        cache.views_said = true;
        for view in first.iter().chain(views) {
            say(cache, ground.realm, *view, (self.outbox, self.stats));
        }
    }
}

/// One word about a view of the ground goes to the computer that the gateway's copy came from.
fn say(
    cache: &GatewayArtifact,
    realm: RealmId,
    view: ArtifactView,
    (outbox, stats): (&mut OutboundBox, &mut GatewayStats),
) {
    let want = GatewayToShard::ArtifactWant {
        realm,
        digest: cache.digest,
        view: Some(view),
    };
    push_passing(outbox, cache.shard, &want);
    stats.artifact_wants_sent += 1;
}

impl SessionGround {
    /// ★ THE PLACES THAT THE VIEWS READ NOW, opened where they are not, and the session's readers of them: the
    /// session's own view's first, then each view ahead's, then the landing's. How many names were opened.
    fn names(&mut self, cache: &mut GatewayArtifact, views: &[ArtifactView], now: TickId) -> usize {
        let GatewayArtifact { rules, places, .. } = cache;
        let Some(rules) = rules else {
            return 0;
        };
        let mut opened = 0;
        let mut open = |name: PlaceName| {
            let id = PlaceId(name.id());
            if !places.touch(id, now) {
                let read = (name.level, name.read_at());
                let place = Place::of(name.id(), read, rules.tiles(name));
                opened += place.tiles.len();
                places.open(Arc::new(place), now);
            }
            id
        };
        let (mut tiles, mut fine, mut plants) = (Vec::new(), Vec::new(), Vec::new());
        for view in views {
            let (dir, radial_m) = (view.dir, view.radial_m);
            let read = rules.fine(dir, radial_m, None);
            tiles.extend(rules.base(dir, radial_m, None).map(&mut open));
            plants.extend(
                rules
                    .plants(dir, radial_m, &read)
                    .into_iter()
                    .map(&mut open),
            );
            fine.extend(read.into_iter().map(&mut open));
        }
        follow(&mut self.readers.tiles, &tiles);
        follow(&mut self.readers.fine, &fine);
        follow(&mut self.readers.plants, &plants);
        opened
    }
}

/// The gateway's copy of a ground that a client was told of, and its newest statement, once a whole one is here.
fn whole_at<'a>(
    artifacts: &'a BTreeMap<RealmId, GatewayArtifact>,
    ground: &Ground,
) -> Option<(&'a GatewayArtifact, &'a Arc<Statement>)> {
    let held = artifacts.get(&ground.realm);
    let held = held.filter(|cache| cache.digest == ground.digest)?;
    Some((held, held.newest.as_ref()?))
}

/// ★ THE GROUND'S TICK (see the module's head).
pub(crate) fn serve_grounds(
    config: &GatewayConfig,
    clock: &ClockSample,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    let (now, beat) = (clock.local_tick, super::window_keepalive_cadence(config));
    let GatewaySessions {
        by_session,
        artifacts,
        ground_queue,
        windows,
        realm_heads,
        ..
    } = sessions;
    let is_active = |session: &Session| matches!(session.phase, SessionPhase::Active { .. });
    for (id, session) in by_session.iter_mut() {
        if !is_active(session) | !super::session_turn(*id, clock, beat) {
            continue;
        }
        // ★ Whether somebody said since the last turn where the player is (F8-17b, `seek.rs`).
        super::seek::beat(session, (windows, realm_heads), config, stats, outbox);
        // ★ THE EYE IS READ AGAIN for the next turn (ruling B88), off the next frame that holds the avatar.
        session.eye.wanted = true;
        let turn = GroundTurn {
            room: outbox.bulk_room(session.client),
            named: false,
        };
        // (A session that still waits from its last turn keeps its place in the queue, and looks from where it is now.)
        if session.ground_turn.replace(turn).is_none() {
            ground_queue.push_back(*id);
        } else {
            stats.ground_turns_late += 1;
        }
    }
    let kept = PLACE_KEPT_HOLDS * super::window_tuning(config).hold_ttl_ticks;
    let mut desk = Desk {
        lead: config.fine_lead,
        now,
        beat,
        kept,
        steps: STEPS_PER_TICK,
        artifacts,
        stats,
        outbox,
    };
    while desk.steps > 0 {
        let Some(id) = ground_queue.pop_front() else {
            break;
        };
        // (A session that ended, or that stands still, leaves the queue.)
        let Some(session) = by_session.get_mut(&id) else {
            continue;
        };
        let turn = session.ground_turn.take();
        let Some(mut turn) = turn.filter(|_| is_active(session)) else {
            continue;
        };
        if !desk.go(session, &mut turn) {
            session.ground_turn = Some(turn);
            ground_queue.push_back(id);
        }
    }
    let mut names = FORGET_NAMES_PER_TICK;
    for (realm, cache) in artifacts {
        cache.let_go((now, kept), (beat as usize, &mut names));
        // ★ THE STATEMENT CLOSES THE TICK'S VIEWS.
        if std::mem::take(&mut cache.views_said) {
            cache.stated_at = Some(now);
            say(cache, *realm, cache.statement(now, kept), (outbox, stats));
        }
    }
}
