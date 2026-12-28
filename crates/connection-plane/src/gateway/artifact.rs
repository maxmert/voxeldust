//! ★ THE FAR-VIEW SHIP — the gateway's side (the landform arc, slice 8c; SL3: a realm draws itself,
//! whoever looks; SL2's clarification: the gateway composes every observer's picture and is not a
//! realm).
//!
//! A realm states the digest of the artifact its shard serves in its own look bag (`TAG_ARTIFACT`),
//! which reaches this gateway the way its surface does — through the realm's own window when a
//! session stands inside it, through its parent's window by relay when a session looks at it from
//! outside. Once a beat, for every session's composed picture, the gateway reads which drawn realms
//! state an artifact and:
//!
//! 1. ASKS the realm's shard once (`GatewayToShard::ArtifactWant`) for an artifact it does not hold
//!    at that digest, resolving the shard the way the window lane resolves a lineage ancestor (the
//!    directory's `Realm` head, polled on the same beat);
//! 2. CACHES what the shard answers with (`BulkFor { audience: Realm }`), opaque, ONE copy per realm
//!    however many sessions draw it — the way it holds the sky;
//! 3. FORGETS a realm's artifact when no session draws the realm any more.
//!
//! [`super::ground`] serves each session from that copy, and says to the realm's shard where the sessions look.
//!
//! ★ ONE GROUND CAN HAVE MORE THAN ONE STATEMENT (2026-12-22): the climate's record and the far shares can land after a
//! gateway took the ground, under the same digest, and the realm's shard answers again then. The cache keeps the newest
//! whole statement ([`Statement`]). A client that is being served an older one gets it to its end, and then the parts
//! that changed.
//!
//! The gateway never decodes a tile; a part is read only for its realm, its place and its count, so the cache knows
//! when a thing is whole. ★ Each part is kept as the message that every client gets (F8-15d), so a part that goes to a
//! thousand clients is encoded once and copied never.
//!
//! **Example.** A pilot in a hull in orbit sees the home planet. The planet's look bag, relayed by
//! the star system's window, names an artifact. Her gateway asks the planet's shard, holds the six
//! levels it answers with, and hands them to her as fast as her line takes them; a second pilot logging in behind
//! the same gateway gets them from the cache and the shard is not asked again.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::sync::Arc;

use vd_core::glam::DVec3;
use vd_core::ground_place::{GroundTile, Places};
use vd_core::pose::LatticePos;
use vd_core::pose::RealmId;
use vd_core::{EntityId, NodeId, TickId, UniverseTick};
use vd_sim::io::{Bytes, MsgClass};
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::place::{BASE_LEVEL, PlaceName, PlaceRules};
use vd_wire::channels::{BulkMsg, ServerControlMsg, SnapshotDatagram};
use vd_wire::session_flow::{ArtifactView, CopyStatement, GatewayToShard};

use super::routing::push_to_shard;
use super::{GatewayConfig, GatewaySessions, GatewayStats, Session};
use crate::look::Look;

/// One of the artifact's own tiles: its face and its place there.
pub(crate) type BaseTile = (u8, u32, u32);

/// A 16 m tile's plants piece (B386–B391): its face, its place there and the piece's kind (a plane level, or the
/// plants' `0xF0` and the rocks' `0xF1`).
pub(crate) type PlantsPiece = (u8, u32, u32, u8);

/// ★ THE MESSAGE THAT EVERY CLIENT GETS of a part, as the realm's shard sent it.
fn client_message(bytes: Vec<u8>) -> Bytes {
    let message = ServerControlMsg::ArtifactPart { bytes };
    let message = postcard::to_allocvec(&message).expect("closed wire enums serialize infallibly");
    vd_sim::io::bytes(message)
}

/// ★ THE PARTS OF ONE THING, by their places, until the last one is here.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Coming(Vec<Option<Bytes>>);

impl Coming {
    /// A part lands, inside its count. Its first part, or a part of another cut, starts the thing over.
    fn lands(&mut self, (part, parts): (u32, u32), message: Bytes) {
        if (self.0.len() != parts as usize) | (part == 0) {
            self.0 = vec![None; parts as usize];
        }
        self.0[part as usize] = Some(message);
    }

    /// Whether every part is here.
    fn is_whole(&self) -> bool {
        !self.0.is_empty() & self.0.iter().all(Option::is_some)
    }

    /// The parts that are here, in their order.
    fn parts(&self) -> impl Iterator<Item = &Bytes> {
        self.0.iter().flatten()
    }

    /// The whole thing, once the last part is here; it leaves then.
    fn takes(&mut self) -> Option<Vec<Bytes>> {
        let whole = self.is_whole().then(|| std::mem::take(&mut self.0));
        whole.map(|parts| parts.into_iter().flatten().collect())
    }
}

/// ★ ONE PIECE OF A TILE'S PLANTS, whole, as the clients' own messages in order. A piece can land again with other
/// bytes, so each one has a number that no other one ever has, in any copy of the ground.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Piece {
    pub(crate) landing: (u64, u64),
    pub(crate) messages: Vec<Bytes>,
}

/// ★ WHAT THE GATEWAY KEEPS OF ONE FINE TILE while an open place names it: the records of its ground, one a mean level,
/// and the pieces of its plants, each as the clients' own messages in order; and what is coming.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct KeptTile {
    ground: BTreeMap<u8, Vec<Bytes>>,
    plants: BTreeMap<u8, Piece>,
    /// The ground's record that is coming, and its mean level, which its first part states.
    coming: (Option<u8>, Coming),
    coming_plants: BTreeMap<u8, Coming>,
}

/// ★ THE FAR RECORD (ruling B116 part 2; B398's far ground), late and unannounced by the head: the newest one that came
/// whole. The realm's shard makes it again where one of its lakes drained lower, or where the shard starts again; the
/// same record again is no newer one.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct FarRecord {
    pub(crate) whole: Arc<Vec<Bytes>>,
    coming: Coming,
}

/// ★ A GROUP OF A STATEMENT'S PARTS, in the order that a client gets them: the pyramid's levels, the coarsest first;
/// the coast's (the mask, then the far shares); the sea's wind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum PartGroup {
    Level(Reverse<u32>),
    Coast,
    Wind,
}

/// ★ THE GROUPS THAT CAN CHANGE UNDER ONE DIGEST: the coast's, because the far shares are folded after the ground is
/// solved, and the sea's wind, because the climate's record is computed after it. A level comes from the solved ground
/// alone, so a client that holds the digest holds its levels.
const LATE_GROUPS: [PartGroup; 2] = [PartGroup::Coast, PartGroup::Wind];

/// ★ ONE WHOLE STATEMENT OF A GROUND, as the clients' own messages: what the realm's shard said of it in one answer.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Statement {
    /// Everything, in the order that a client gets it: the head, then each group's parts.
    pub(crate) stream: Vec<Bytes>,
    /// The parts of each of [`LATE_GROUPS`].
    pub(crate) late: [Arc<Vec<Bytes>>; 2],
}

/// ★ THE STATEMENT THAT ARRIVES, from its head until each part that the head announced is here.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Arriving {
    head: Bytes,
    levels: u32,
    /// How many parts of each of [`LATE_GROUPS`] the head announced: a client that got half of a coast would draw half
    /// of a shoreline (ruling W10).
    late: [u32; 2],
    /// Each level's count of parts, as its parts state it.
    level_parts: BTreeMap<u32, u32>,
    parts: BTreeMap<(PartGroup, u32), Bytes>,
    /// When the head or the last part came: an answer that stalls for a beat is asked for again.
    at: TickId,
}

impl Arriving {
    /// A statement of which only the head is here.
    fn opened(head: Bytes, levels: u32, late: [u32; 2], at: TickId) -> Arriving {
        Arriving {
            head,
            levels,
            late,
            level_parts: BTreeMap::new(),
            parts: BTreeMap::new(),
            at,
        }
    }

    /// The part `part` of `parts` of a group lands. It is a stray where the head announced no such part, and where it
    /// is here already.
    fn lands(
        &mut self,
        group: PartGroup,
        (part, parts): (u32, u32),
        (message, now): (Bytes, TickId),
    ) -> Landed {
        let level = match group {
            PartGroup::Level(Reverse(level)) => Some(level),
            PartGroup::Coast | PartGroup::Wind => None,
        };
        let announced = match group {
            PartGroup::Level(Reverse(level)) if (1..=self.levels).contains(&level) => {
                self.level_parts.get(&level).copied().unwrap_or(parts)
            }
            PartGroup::Level(_) => 0,
            PartGroup::Coast => self.late[0],
            PartGroup::Wind => self.late[1],
        };
        let is_here = self.parts.contains_key(&(group, part));
        if (part >= parts) | (parts != announced) | is_here {
            return Landed::Stray;
        }
        self.level_parts.extend(level.map(|level| (level, parts)));
        self.parts.insert((group, part), message);
        self.at = now;
        Landed::Kept
    }

    /// Whether each part that the head announced is here. A head that announces no part says nothing, and is never
    /// whole.
    ///
    /// ★ A GROUND OF NO LEVELS IS WHOLE WITH ITS COAST (F8-15d). A small moon can have a lattice with an odd count of
    /// nodes along a face's edge, and such a lattice has no coarser level. Before, its ground was never whole here, so
    /// no client ever got it. **Example.** A moon of 224 km has 43 nodes along a face's edge.
    fn is_whole(&self) -> bool {
        let levels = (1..=self.levels).map(|level| self.level_parts.get(&level).copied());
        let levels: Option<u64> = levels.map(|parts| parts.map(u64::from)).sum();
        let late: u64 = self.late.iter().copied().map(u64::from).sum();
        let announced = levels.map(|levels| levels + late);
        announced.is_some_and(|parts| (parts > 0) & (self.parts.len() as u64 == parts))
    }

    /// ★ THE WHOLE STATEMENT, behind the one `before` it. What it says as that one did is shared with it, so a client
    /// that has a group has it by the same pointer; and where it says everything as that one did, it is that one.
    fn settled(&self, before: Option<&Arc<Statement>>) -> Arc<Statement> {
        let mut late = LATE_GROUPS.map(|group| {
            let parts = self.parts.range((group, 0)..=(group, u32::MAX));
            Arc::new(parts.map(|(_, part)| Arc::clone(part)).collect())
        });
        for (now, was) in late.iter_mut().zip(before.iter().flat_map(|b| &b.late)) {
            if now == was {
                *now = Arc::clone(was);
            }
        }
        let parts = std::iter::once(&self.head).chain(self.parts.values());
        let stream = parts.cloned().collect();
        let whole = Arc::new(Statement { stream, late });
        before
            .filter(|before| **before == whole)
            .map_or(whole, Arc::clone)
    }
}

/// What became of a part that came.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Landed {
    Kept,
    /// Of a tile that no open place names any more: nobody reads it.
    Unread,
    /// Of another realm, of a shape that the head did not announce, or a head that this gateway did not ask for.
    Stray,
}

/// ★ THE WANT OF A GROUND'S HEAD that stands: when it went, to which shard, and at which digest. A head opens a copy
/// only where it answers the want ([`cache_artifact_part`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HeadWant {
    pub(crate) at: TickId,
    pub(crate) shard: NodeId,
    pub(crate) digest: [u64; 2],
}

/// ★ AN ARTIFACT THE GATEWAY HOLDS for the realms its sessions draw: the shard it came from, the digest, what the shard
/// stated of it, and the ground that the sessions read.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GatewayArtifact {
    pub(crate) shard: NodeId,
    pub(crate) digest: [u64; 2],
    /// ★ WHICH COPY OF THE GROUND THIS IS (F8-15d), by a number that never comes again, not in a later life of this
    /// gateway either ([`GatewaySessions::next_copy`]). A session's readers are of one copy
    /// ([`super::ground::SessionGround`]), and so is what the realm's shard remembers of this gateway
    /// ([`CopyStatement`]).
    pub(crate) life: u64,
    pub(crate) levels: u32,
    /// ★ THE NEWEST WHOLE STATEMENT, once there is one: what a client that comes now is served. An older one lives as
    /// long as some client is still served it.
    pub(crate) newest: Option<Arc<Statement>>,
    /// The statement that arrives behind it.
    arriving: Option<Arriving>,
    /// ★ THE TILES HELD (the one tile path): the shard's answers to the viewers' wants, by tile, shared by every
    /// session that draws the realm. They stay as long as the copy: the shard sends each once for one copy.
    pub(crate) tiles: BTreeMap<BaseTile, Bytes>,
    /// ★ WHETHER EACH TILE'S ROCK RECORD FOLLOWS IT (ruling B263, the head's word), and each tile's record parts: a
    /// tile is served only with its record whole.
    pub(crate) records: bool,
    record_parts: BTreeMap<BaseTile, Coming>,
    /// ★ THE HEAD'S THREE NUMBERS THAT THE PLACES ARE NAMED BY (ruling B87): the drawn ground's lowest and highest
    /// metres and the sea. The shard names its places by the same three.
    pub(crate) band: (i32, i32, i16),
    /// ★ THE LOOK THAT STATES THE TERRAIN'S BODY of this ground, the newest that any client was told
    /// ([`GatewayArtifact::learns`]).
    stated: Option<Arc<Look>>,
    /// ★ HOW A VIEW'S PLACES ARE NAMED (F8-15d), once the body is known; `None` for a body with no macro lattice too,
    /// which draws itself from its own recipe.
    pub(crate) rules: Option<PlaceRules>,
    /// ★ THE PLACES THAT THE SESSIONS READ, each kept some holds after the last word that named it
    /// ([`super::ground::PLACE_KEPT_HOLDS`]).
    pub(crate) places: Places,
    /// ★ When the gateway last stated this copy to the realm's shard ([`GatewayArtifact::statement`]), and whether it
    /// said a view there since.
    pub(crate) stated_at: Option<TickId>,
    pub(crate) views_said: bool,
    /// ★ THE FINE TILES HELD (rulings B87 and B386–B391), as long as an open place names them.
    kept: BTreeMap<GroundTile, KeptTile>,
    /// How many different plants pieces landed whole in this copy ([`Piece::landing`]).
    pieces_landed: u64,
    pub(crate) far: FarRecord,
}

impl GatewayArtifact {
    /// ★ THE TERRAIN'S BODY OF THIS GROUND, by the look that a client was told: the places are named by it. `false`
    /// where the look states another body than the one that is known.
    ///
    /// ★ THE BODY IS THE REALM'S AND NOT THE VIEWER'S (F8-15c's review), so the newest one that any client was told
    /// stands. A picture lacks the planet's charter for some ticks at a landing, because the star system states the
    /// charter and its window is a new one then. Before, that viewer's needs were not named in those beats, the other
    /// viewers' needs were, and the gateway dropped the tiles that only the landing one reads; the planet's shard
    /// counted them as sent, so they never came again. MEASURED: 334 to 2 904 of the tiles under a landing hull.
    pub(crate) fn learns(&mut self, look: &Arc<Look>) -> bool {
        let known = self.stated.as_ref();
        if known.is_some_and(|known| Arc::ptr_eq(known, look)) {
            return true;
        }
        let Some(body) = look.body() else {
            return true;
        };
        match known.and_then(|known| known.body()) {
            Some(known) if known != body => return false,
            Some(_) => {}
            None => {
                let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
                self.rules = PlaceRules::of(body, self.band, self.levels, pixel_rad);
            }
        }
        self.stated = Some(Arc::clone(look));
        true
    }

    /// ★ LET GO OF THE FINE TILES THAT NOBODY READS (ruling B87), with their plants (B386–B391): a place that no word
    /// named for `kept` ticks closes, and a tile that no open place names leaves. `share`: see [`Places::sweep`].
    pub(crate) fn let_go(
        &mut self,
        (now, kept): (TickId, u64),
        (turns, names): (usize, &mut usize),
    ) {
        for tile in self.places.sweep(now, kept, (turns, names)) {
            self.kept.remove(&tile);
        }
    }

    /// ★ WHAT THE GATEWAY SAYS OF THIS COPY to the realm's shard at `now`: how long it keeps a place's ground after the
    /// last word that named it, and which copy this is.
    pub(crate) fn statement(&self, now: TickId, kept: u64) -> ArtifactView {
        ArtifactView::nobody(CopyStatement {
            at: now,
            kept,
            copy: self.life,
        })
    }

    /// The record of a fine tile's ground at one mean level, where it is here.
    pub(crate) fn ground_of(&self, tile: GroundTile, level: u8) -> Option<&Vec<Bytes>> {
        self.kept.get(&tile)?.ground.get(&level)
    }

    /// The pieces of a fine tile's plants that are here, by their kind.
    pub(crate) fn plants_of(&self, tile: GroundTile) -> impl Iterator<Item = (&u8, &Piece)> {
        self.kept
            .get(&tile)
            .into_iter()
            .flat_map(|kept| &kept.plants)
    }

    /// ★ A TILE'S MESSAGES to serve, in order: its rows, then its rock record's parts where the head states them (ruling
    /// B263) — `None` until the rows are here and, for a world with the record, every part of it.
    #[must_use]
    pub(crate) fn tile_messages(&self, tile: BaseTile) -> Option<Vec<Bytes>> {
        let mut messages = vec![Arc::clone(self.tiles.get(&tile)?)];
        if self.records {
            let record = self.record_parts.get(&tile);
            let record = record.filter(|record| record.is_whole())?;
            messages.extend(record.parts().cloned());
        }
        Some(messages)
    }

    /// ★ ONE PART LANDS in the copy, as the message `message` for the clients: a part of the statement that arrives
    /// (the pyramid's; the coast's, ruling W10; the wind's, ruling B109); a tile, or its rock record's part; the far
    /// record's; a fine tile's; a plants piece's. What is whole is news to the places that name it.
    fn lands(&mut self, part: &BulkMsg, message: Bytes, now: TickId) -> Landed {
        match *part {
            BulkMsg::ArtifactPyramid {
                level, part, parts, ..
            } => {
                let group = PartGroup::Level(Reverse(level));
                self.states(group, (part, parts), (message, now))
            }
            BulkMsg::ArtifactCoast { part, parts, .. } => {
                self.states(PartGroup::Coast, (part, parts), (message, now))
            }
            BulkMsg::ArtifactWind { part, parts, .. } => {
                self.states(PartGroup::Wind, (part, parts), (message, now))
            }
            // ★ A FAR RECORD'S PART (ruling B116 part 2): late and unannounced by the head.
            BulkMsg::ArtifactLakes { part, parts, .. } if part < parts => {
                self.far.coming.lands((part, parts), message);
                let whole = self.far.coming.takes().map(Arc::new);
                if let Some(whole) = whole.filter(|whole| *whole != self.far.whole) {
                    self.far.whole = whole;
                }
                Landed::Kept
            }
            // ★ A TILE (the one tile path): the shard's answer to the viewers' views.
            BulkMsg::ArtifactTile { face, tx, ty, .. } => {
                self.tiles.insert((face, tx, ty), message);
                self.tells((face, tx, ty));
                Landed::Kept
            }
            // ★ A TILE'S ROCK RECORD PART (ruling B263), beside the tile's rows.
            BulkMsg::ArtifactRecordPart {
                face,
                tx,
                ty,
                part,
                parts,
                ..
            } if part < parts => {
                let record = self.record_parts.entry((face, tx, ty)).or_default();
                record.lands((part, parts), message);
                self.tells((face, tx, ty));
                Landed::Kept
            }
            // ★ A FINE RECORD'S PART (ruling B87), one mean level a record. The level is read off the record's own
            // label in its first part: never a height.
            BulkMsg::FineTilePart {
                level,
                face,
                tx,
                ty,
                part,
                parts,
                ref bytes,
                ..
            } if part < parts => {
                let tile = (level, face, tx, ty);
                let Some(kept) = keeps(&self.places, &mut self.kept, tile) else {
                    return Landed::Unread;
                };
                let (mean, coming) = &mut kept.coming;
                if part == 0 {
                    *mean = vd_terrain::fine::tile::range_label(bytes).map(|(lo, _)| lo);
                }
                coming.lands((part, parts), message);
                if let Some((mean, whole)) = mean.zip(coming.takes()) {
                    kept.ground.insert(mean, whole);
                    let hears = |name: PlaceName| name.reads(mean);
                    self.places.land(tile, &|id| hears(PlaceName::of_id(id.0)));
                }
                Landed::Kept
            }
            // ★ A PLANTS PIECE'S PART (B386–B391) of a 16 m tile.
            BulkMsg::PlantsPart {
                face,
                tx,
                ty,
                piece,
                part,
                parts,
                ..
            } if part < parts => {
                let tile = (FineLevel::L2.id(), face, tx, ty);
                let Some(kept) = keeps(&self.places, &mut self.kept, tile) else {
                    return Landed::Unread;
                };
                let coming = kept.coming_plants.entry(piece).or_default();
                coming.lands((part, parts), message);
                if let Some(messages) = coming.takes() {
                    kept.coming_plants.remove(&piece);
                    // ★ THE SAME PIECE ONCE MORE IS NO OTHER ONE: where the realm's computer cannot be sure that it is
                    // still here, it sends it again. A client that has half of it goes on.
                    let held = kept.plants.get(&piece);
                    if held.is_some_and(|held| held.messages == messages) {
                        return Landed::Kept;
                    }
                    self.pieces_landed += 1;
                    let landing = (self.life, self.pieces_landed);
                    kept.plants.insert(piece, Piece { landing, messages });
                    let hears = PlaceName::takes_plants;
                    self.places.land(tile, &|id| hears(PlaceName::of_id(id.0)));
                }
                Landed::Kept
            }
            _ => Landed::Stray,
        }
    }

    /// ★ A PART OF THE STATEMENT THAT ARRIVES. With its last part it is the newest one.
    fn states(&mut self, group: PartGroup, place: (u32, u32), came: (Bytes, TickId)) -> Landed {
        let Some(arriving) = &mut self.arriving else {
            return Landed::Stray;
        };
        let landed = arriving.lands(group, place, came);
        if let Some(arrived) = self.arriving.take_if(|arriving| arriving.is_whole()) {
            self.newest = Some(arrived.settled(self.newest.as_ref()));
        }
        landed
    }

    /// One of the artifact's own tiles is news to its readers, once its rows and each part of its rock record are here.
    fn tells(&mut self, tile: BaseTile) {
        if self.tile_messages(tile).is_some() {
            let (face, tx, ty) = tile;
            self.places.land((BASE_LEVEL, face, tx, ty), &|_| true);
        }
    }
}

/// What is kept of a fine tile, while an open place names it.
fn keeps<'a>(
    places: &Places,
    kept: &'a mut BTreeMap<GroundTile, KeptTile>,
    tile: GroundTile,
) -> Option<&'a mut KeptTile> {
    let named = places.naming(tile).next();
    named.map(|_| kept.entry(tile).or_default())
}

/// The realm that a part of a realm's own ground names; `None` for a shape that is no such part.
fn realm_of(part: &BulkMsg) -> Option<RealmId> {
    match part {
        BulkMsg::ArtifactHead { realm, .. }
        | BulkMsg::ArtifactPyramid { realm, .. }
        | BulkMsg::ArtifactCoast { realm, .. }
        | BulkMsg::ArtifactWind { realm, .. }
        | BulkMsg::ArtifactLakes { realm, .. }
        | BulkMsg::ArtifactTile { realm, .. }
        | BulkMsg::ArtifactRecordPart { realm, .. }
        | BulkMsg::FineTilePart { realm, .. }
        | BulkMsg::PlantsPart { realm, .. } => Some(*realm),
        BulkMsg::WeatherStatement(statement) => Some(statement.realm),
        _ => None,
    }
}

/// ★ WHETHER A HEAD ANSWERS THE WANT THAT STANDS (F8-15d), and so opens a copy: it is at the digest that was asked for,
/// from the shard that was asked, and the directory names no other shard for the realm now.
///
/// **Example.** The home planet's computer hangs for a minute, and another one takes the planet over. Its ground is
/// here when the last words of the first one come, a head among them. Before, that head replaced the whole ground with
/// an empty copy, and the gateway asked the dead computer for the rest.
fn is_asked(sessions: &GatewaySessions, realm: RealmId, from: NodeId, digest: [u64; 2]) -> bool {
    let want = sessions.artifact_wants.get(&realm);
    let holder = sessions.realm_heads.of(realm);
    want.is_some_and(|want| (want.digest == digest) & (want.shard == from))
        & holder.is_none_or(|holder| holder == from)
}

/// ★ ONE PART ARRIVES from a shard on the realm audience. A head begins a statement of the realm's ground: in the copy
/// that is held where that one is of the same digest and from the same shard, and else in a new copy, where the head is
/// the answer to the want that stands ([`is_asked`]). Any other part lands in the copy ([`GatewayArtifact::lands`]). A
/// part for a realm with no copy, from another node than the copy's, of another realm or of a shape the head did not
/// announce is a stray: counted and dropped. The realm's weather is kept apart from its ground (ruling B147 WA1;
/// `weather.rs`).
pub(crate) fn cache_artifact_part(
    from: NodeId,
    realm: RealmId,
    bytes: Vec<u8>,
    now: TickId,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let part = postcard::from_bytes::<BulkMsg>(&bytes).ok();
    let Some(part) = part.filter(|part| realm_of(part) == Some(realm)) else {
        stats.artifact_parts_stray += 1;
        return;
    };
    if let BulkMsg::WeatherStatement(statement) = &part {
        super::weather::cache_statement(from, statement, bytes, sessions, stats);
        return;
    }
    let message = client_message(bytes);
    let landed = if let BulkMsg::ArtifactHead {
        digest,
        levels,
        coast_parts,
        sea_m,
        low_m,
        high_m,
        wind_parts,
        records,
        ..
    } = part
    {
        let arriving = Arriving::opened(message, levels, [coast_parts, wind_parts], now);
        let held = sessions.artifacts.get_mut(&realm);
        let held = held.filter(|held| (held.digest == digest) & (held.shard == from));
        if let Some(held) = held {
            held.arriving = Some(arriving);
            Landed::Kept
        } else if is_asked(sessions, realm, from, digest) {
            tracing::info!(
                realm = %realm,
                from = from.0,
                levels,
                "the artifact's head is cached; the pyramid's parts follow"
            );
            // ★ THE SAME GROUND FROM ANOTHER COMPUTER: what was stated of it stands until the new one's statement is
            // whole, so a client that is being served goes on.
            let before = sessions.artifacts.remove(&realm);
            let before = before.filter(|before| before.digest == digest);
            let stated = before.map(|before| (before.newest, before.far.whole));
            let (newest, far) = stated.unwrap_or_default();
            let opened = GatewayArtifact {
                shard: from,
                digest,
                life: sessions.next_copy(),
                levels,
                newest,
                arriving: Some(arriving),
                tiles: BTreeMap::new(),
                records,
                record_parts: BTreeMap::new(),
                band: (low_m, high_m, sea_m),
                stated: None,
                rules: None,
                places: Places::default(),
                stated_at: None,
                views_said: false,
                kept: BTreeMap::new(),
                pieces_landed: 0,
                far: FarRecord {
                    whole: far,
                    coming: Coming::default(),
                },
            };
            sessions.artifacts.insert(realm, opened);
            Landed::Kept
        } else {
            Landed::Stray
        }
    } else {
        let held = sessions.artifacts.get_mut(&realm);
        let held = held.filter(|held| held.shard == from);
        held.map_or(Landed::Stray, |held| held.lands(&part, message, now))
    };
    match landed {
        Landed::Kept => stats.artifact_parts_cached += 1,
        Landed::Unread => stats.artifact_parts_unread += 1,
        Landed::Stray => stats.artifact_parts_stray += 1,
    }
}

/// ★ A SESSION'S VIEW OF A DRAWN REALM (the one tile path; ruling B88: ONE MACHINERY FOR EVERY REALM): the eye's
/// direction and distance from the realm's centre, in the realm's own frame, by one formula for every realm the session
/// draws — the realm it stands in among them. The eye is first placed in the frame of the realm the session stands in
/// (the picture's origin), then carried into the drawn realm by the placement the picture already holds for it: its
/// centre and facing in the origin's frame (for the origin itself, its own centre and no turn).
///
/// The eye in the origin's frame is the avatar's own position for the origin itself — the realm's own snapshot states
/// it ([`SessionEye`](super::session::SessionEye)), and the view goes back to that realm alone — and the origin's centre
/// for every other realm: a session inside a hull is placed by the hull (SL7: an occupied realm stands in for whoever
/// is inside it; SL2: no occupant pose enters another realm). The proxy's error is the origin's own size, and the
/// fine reach carries a parent group of each rung's chunks past its ask edge (`vd_terrain::artifact::fine_needs`: 0.8 km
/// at the 16 m level's finest rung, 8.7 km at the 128 m level's — a hull's few tens of metres well inside it; a realm
/// larger than that standing proxy is registered in DEFERRED). `None` until the avatar is read, for an eye at a
/// centre, and for a length that is not a number — a diverged shard may state a non-finite pose, and a NaN reach names
/// every tile.
///
/// **Example.** A pilot sits in a hull berthed on the home belt; her eye is the hull's centre carried into the planet's
/// frame. She walks out onto the belt: her eye is now her avatar's position, which the planet's snapshot states. Both
/// views go to the planet's shard the same way, and the same call names the same pieces from the same spot.
pub(crate) fn session_view(session: &Session, realm: RealmId) -> Option<ArtifactView> {
    let (eye, _) = session_eye(session, realm)?;
    let radial_m = eye.length();
    if !radial_m.is_finite() || radial_m <= 0.0 {
        return None;
    }
    let dir = eye / radial_m;
    Some(ArtifactView {
        dir: [dir.x, dir.y, dir.z],
        radial_m,
    })
}

/// ★ WHERE A SESSION'S EYE STANDS IN A DRAWN REALM'S OWN FRAME, metres from its centre, and how it moves there, metres a
/// second: in the realm that the session stands in, the avatar as that realm's snapshot states it; in every other one, the
/// centre of the session's realm, as the picture places the two ([`super::window::ShadowScene::eye_in`]). None where the
/// avatar was last read in another realm, in a crossing's first beat, and for a realm that the picture does not hold.
fn session_eye(session: &Session, realm: RealmId) -> Option<(DVec3, DVec3)> {
    if session.shadow.origin != Some(realm) {
        return session.shadow.eye_in(realm);
    }
    let read = session.eye.at.filter(|(stated_in, _)| *stated_in == realm);
    read.map(|(_, at)| (DVec3::from_array(at), DVec3::from_array(session.eye.vel)))
}

/// The avatar as one frame of its realm states it ([`avatar_at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AvatarSeen {
    /// The realm in whose frame it stands.
    pub(crate) realm: RealmId,
    /// Its metres from that realm's centre.
    pub(crate) at: [f64; 3],
    /// Its velocity there, metres a second.
    pub(crate) vel: [f64; 3],
    /// The tick that the row is of.
    pub(crate) tick: UniverseTick,
}

/// ★ THE AVATAR IN A FRAME'S BODY (ruling B88): the realm whose frame it stands in, its metres from that realm's centre
/// and ★ its velocity there (ruling B86 item 4; zero where the frame states none that is a number), read off the snapshot
/// body the realm's shard sent this gateway for the session's client. The body is decoded at most once per frame
/// (`decoded`), and only when a session behind it wants its eye; a body that does not decode, does not hold the avatar or
/// states a position that is not a number gives nothing.
pub(crate) fn avatar_at(
    decoded: &mut Option<Option<SnapshotDatagram>>,
    body: &[u8],
    entity: EntityId,
) -> Option<AvatarSeen> {
    let snapshot = decoded
        .get_or_insert_with(|| postcard::from_bytes::<SnapshotDatagram>(body).ok())
        .as_ref()?;
    let pose = &snapshot.entities.iter().find(|e| e.entity == entity)?.pose;
    let at = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
    let vel = if pose.vel.is_finite() {
        pose.vel
    } else {
        DVec3::ZERO
    };
    at.is_finite().then(|| AvatarSeen {
        realm: pose.frame.realm(),
        at: at.to_array(),
        vel: vel.to_array(),
        tick: pose.universe_tick,
    })
}

/// ★ THE EYE'S VELOCITY IN A DRAWN REALM'S FRAME (ruling B86 item 4; SL7: the parent authors its children's velocity,
/// so warming ahead needs nothing told to it), by the one formula of [`session_view`]: in the realm the session stands in,
/// the avatar's own as that realm's snapshot states it; in every other realm, the session's realm's centre as the realms
/// round it place the two ([`session_eye`]). Zero where nothing states it, and for a velocity that is not a number.
///
/// **Example.** A pilot's hull crosses the home belt at 8 km/s: the eye moves at 8 km/s over the planet, and its tiles are
/// asked ahead along that line, whether the hull turns or not.
pub(crate) fn session_motion(session: &Session, realm: RealmId) -> DVec3 {
    let eye = session_eye(session, realm);
    let vel = eye.map_or(DVec3::ZERO, |(_, vel)| vel);
    if vel.is_finite() { vel } else { DVec3::ZERO }
}

/// ★ THE VIEWS AHEAD (ruling B86 item 4, [`super::FineLead`]): where an eye at `view` moving at `vel` (metres a second, in
/// the realm's frame) will stand over the lead — one view every `step_m` along that line (the least reach of the view's
/// fine levels, so their reaches meet), at most `views_max`, spread evenly along the whole line when it needs more — the
/// nearest first. None for an eye that moves less than one step over the lead, a step that is not a length, and none at a
/// point at the realm's centre.
///
/// **Example.** A hull 3 km over the home belt at 8 km/s, a lead of 4 s, the 16 m level reaching 16 km: views 16 and 32 km
/// ahead.
pub(crate) fn lead_views(
    view: ArtifactView,
    vel: DVec3,
    lead: super::FineLead,
    step_m: f64,
) -> Vec<ArtifactView> {
    let eye = DVec3::from_array(view.dir) * view.radial_m;
    let ahead = vel * lead.lead_s;
    let length = ahead.length();
    let steps = length / step_m;
    if !steps.is_finite() || steps < 1.0 || step_m <= 0.0 || lead.views_max == 0 {
        return Vec::new();
    }
    let count = (steps.ceil() as usize).min(lead.views_max);
    (1..=count)
        .filter_map(|i| {
            let at = eye + ahead * (i as f64 / count as f64);
            let radial_m = at.length();
            (radial_m > 0.0).then(|| ArtifactView {
                dir: (at / radial_m).to_array(),
                radial_m,
            })
        })
        .collect()
}

/// ★ THE LANDING VIEW (rulings B386–B393; the plants' design §6 item 2): where the eye's straight line `view + vel·t` meets the
/// ground's sphere of radius `ground_r` within the lead's horizon, a view `landing_view_m` over that place — its tiles named whole
/// (their ground solved and their plants' records made by the realm's shard) minutes before the eye comes; none for an eye on or
/// under the ground, moving away from it, passing it by or reaching it past the horizon.
///
/// **Example.** An eye 400 km over a 2 670 km body falling at 2 km/s: the ground in ~200 s, a view 2 km over the place under it.
pub(crate) fn landing_view(
    view: ArtifactView,
    vel: DVec3,
    lead: super::FineLead,
    ground_r: f64,
) -> Option<ArtifactView> {
    let eye = DVec3::from_array(view.dir) * view.radial_m;
    let a = vel.length_squared();
    let b = 2.0 * eye.dot(vel);
    let c = eye.length_squared() - ground_r * ground_r;
    let disc = b * b - 4.0 * a * c;
    if a <= 0.0 || c <= 0.0 || disc < 0.0 {
        return None;
    }
    let t = (-b - disc.sqrt()) / (2.0 * a);
    if !(t > 0.0 && t <= lead.landing_horizon_s) {
        return None;
    }
    let at = eye + vel * t;
    let length = at.length();
    (length > 0.0).then(|| ArtifactView {
        dir: (at / length).to_array(),
        radial_m: ground_r + lead.landing_view_m,
    })
}

/// ★ THE VIEWS OF A SESSION OF A DRAWN REALM NOW: its own ([`session_view`]) first, then the views ahead with its speed
/// ([`lead_views`]), one least reach of the fine places apart so that they meet along the eye's line (none where no
/// fine level names a tile), then the landing view where its straight line meets the highest ground ([`landing_view`]);
/// none until its own view stands.
pub(crate) fn session_views(
    session: &Session,
    realm: RealmId,
    lead: super::FineLead,
    rules: &PlaceRules,
) -> Vec<ArtifactView> {
    session_view(session, realm).map_or_else(Vec::new, |view| {
        let vel = session_motion(session, realm);
        let step_m = rules.least_reach_m(view.radial_m);
        let ahead = step_m.map_or_else(Vec::new, |step_m| lead_views(view, vel, lead, step_m));
        let landing = landing_view(view, vel, lead, rules.highest_m());
        std::iter::once(view).chain(ahead).chain(landing).collect()
    })
}

/// ★ THE ARTIFACTS THE PICTURES NAME: for every Active session's picture, the digest that the look of each realm
/// states, as the client was told it. A realm that states none is not in the map: it is drawn from its look alone.
///
/// ★ A SESSION THAT PAUSES NAMES ITS GROUNDS TOO (F8-15e part (i), a second review's finding): its client keeps the picture
/// that it has, and goes on with it. **Example.** The cable to the orchestrator is out for five seconds, and all sessions
/// pause. Before, the first beat of the pause dropped the gateway's copy of each ground, and each planet's computer sent
/// its whole ground again.
///
/// Where two clients were told different digests of one realm, the last one stands: a ground's digest is fixed for the
/// life of its computer, so the two differ for the ticks alone in which a new life's look goes round.
///
/// ★ THE REALM THE OCCUPANT STANDS IN IS AMONG THEM. MEASURED on the far-view ship's first flights (2026-09-20): the
/// gateway asked for every planet in the sky except the one the pilot stood over, and the globe under the pilot
/// switched to its solved shape only when a boarded hull made the planet an ancestor. A realm draws itself whoever
/// looks (SL3), the occupant inside it included.
///
/// ★ READ OFF WHAT EACH CLIENT WAS TOLD (F8-15c): the scene keeps its grounds and reads them again only where a look
/// changed. Before, each tick searched every window for each realm that each session draws. MEASURED (release): 1 000
/// players and 20 planets, 13 to 38 ms of each tick of 50 ms.
pub(crate) fn drawn_artifacts(sessions: &GatewaySessions) -> BTreeMap<RealmId, [u64; 2]> {
    let mut out = BTreeMap::new();
    for session in sessions.by_session.values() {
        if !session.has_a_picture() {
            continue;
        }
        let grounds = session.scene.grounds().iter();
        out.extend(grounds.map(|ground| (ground.realm, ground.digest)));
    }
    out
}

/// ★ THE BEAT: forget what nobody draws, ask for what is not held.
pub(crate) fn ask_for_artifacts(
    config: &GatewayConfig,
    clock: &ClockSample,
    drawn: &BTreeMap<RealmId, [u64; 2]>,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
    outbox: &mut OutboundBox,
) {
    // Forget the artifacts and the wants of realms no picture names any more.
    let before = sessions.artifacts.len();
    sessions
        .artifacts
        .retain(|realm, _| drawn.contains_key(realm));
    stats.artifact_caches_evicted += (before - sessions.artifacts.len()) as u64;
    sessions
        .artifact_wants
        .retain(|realm, _| drawn.contains_key(realm));
    // The wants: a realm whose artifact is not held at the stated digest — or whose statement arrives with nothing
    // landing for a beat (a stalled answer), or that is held from another node than the one that the directory names
    // now (a shard that ended, and another one took its realm over) — is asked for, once a beat at most, from the shard
    // the directory names for it; a realm without a resolved head waits for the head poll on this same beat.
    let cadence = super::config::window_keepalive_cadence(config);
    let is_quiet = |at: TickId| clock.local_tick.0.saturating_sub(at.0) >= cadence;
    for (realm, digest) in drawn {
        let holder = sessions.realm_heads.of(*realm);
        let cache = sessions.artifacts.get(realm);
        let is_held = |cache: &GatewayArtifact| {
            let stalls = cache.arriving.as_ref().is_some_and(|a| is_quiet(a.at));
            (cache.digest == *digest) & holder.is_none_or(|holder| holder == cache.shard) & !stalls
        };
        if cache.is_some_and(is_held) {
            continue;
        }
        let asked = sessions.artifact_wants.get(realm);
        if asked.is_some_and(|want| !is_quiet(want.at)) {
            continue;
        }
        let Some(shard) = holder else {
            stats.artifact_wants_unresolved += 1;
            continue;
        };
        tracing::info!(
            realm = %realm,
            shard = shard.0,
            digest = ?digest,
            "the artifact of a drawn realm is wanted from its shard"
        );
        push_to_shard(
            outbox,
            shard,
            MsgClass::Control,
            &GatewayToShard::ArtifactWant {
                realm: *realm,
                digest: *digest,
                view: None,
            },
        );
        let want = HeadWant {
            at: clock.local_tick,
            shard,
            digest: *digest,
        };
        sessions.artifact_wants.insert(*realm, want);
        stats.artifact_wants_sent += 1;
    }
}
