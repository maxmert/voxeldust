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
//! 2. CACHES the head and the pyramid parts the shard answers with (`BulkFor { audience: Realm }`),
//!    opaque, ONE copy per realm however many sessions draw it — the way it holds the sky;
//! 3. SERVES them, paced, to each session that draws the realm and has not stated it holds them
//!    (`ClientControlMsg::ArtifactHeld`), the head first, each part once — the sky's own pacing;
//! 4. FORGETS a realm's artifact when no session draws the realm any more;
//! 5. ★ TAKES A NEWER STATEMENT (2026-12-22, [`Statement`]): the realm's climate record and its far shares may land after
//!    this gateway took the artifact, under the same digest. The shard then answers again; the newer statement is taken
//!    whole beside the one held, and each session gets the groups it changed ([`GatewayArtifact::serve_late`]).
//!
//! The gateway never decodes a tile; the head and the pyramid parts are read only for their realm,
//! digest and part indices, so the cache knows when it is whole.
//!
//! **Example.** A pilot in a hull in orbit sees the home planet. The planet's look bag, relayed by
//! the star system's window, names an artifact. Her gateway asks the planet's shard, holds the six
//! levels it answers with, and hands them to her a megabyte a beat; a second pilot logging in behind
//! the same gateway gets them from the cache and the shard is not asked again.

use std::collections::{BTreeMap, BTreeSet};

use vd_core::glam::{DQuat, DVec3};
use vd_core::pose::LatticePos;
use vd_core::pose::RealmId;
use vd_core::{EntityId, NodeId, TickId};
use vd_sim::io::MsgClass;
use vd_sim::runtime::{ClockSample, OutboundBox};
use vd_wire::channels::{BulkMsg, ServerControlMsg, SnapshotDatagram};
use vd_wire::session_flow::{ArtifactView, GatewayToShard};

use super::routing::{push_control, push_to_shard};
use super::{GatewayConfig, GatewaySessions, GatewayStats, Session, SessionPhase};

/// ★ The minor a session must have negotiated to read a fine record (the levels' record, minor 38; ruling B86 item 3).
pub(crate) const FINE_MINOR: u16 = 38;
/// ★ The minor from which a session is served the plants' pieces (rulings B386–B391; `BulkMsg::PlantsPart`, minor 48).
pub(crate) const PLANTS_MINOR: u16 = 48;
/// ★ The minor a session must have negotiated to read the far lake list (`BulkMsg::ArtifactLakes`, ruling B116 part 2).
pub(crate) const LAKES_MINOR: u16 = 41;
/// The levels a finished tile of the fine level `level` (its number) carries — its square and its mean levels: a session
/// that holds none of a tile holds "from past the coarsest" (ruling B95: each fine level its own count).
fn fine_levels(level: u8) -> u8 {
    vd_terrain::fine::level::FineLevel::from_id(level).map_or(0, |l| l.mean_levels() as u8 + 1)
}

/// How many artifact bytes one beat may carry to one client, over every realm it draws: two and a
/// half megabytes a beat (eighty parts of 32 KB), five a second at the half-second beat — ruling B86
/// item 8's stated pace, "~5 MiB/s a session", under the transport's four-megabyte retry buffer — a
/// pace, never a cap. A beat sends while any of it is left, so one part larger than what is left still
/// goes, and every beat with something due sends at least one part.
///
/// ★ ONE BUDGET PER CLIENT (2026-09-27, the solved-world walk): the budget was thirty-two parts for
/// EACH REALM, so a pilot who logged in while the gateway held five planets' whole artifacts was
/// sent about five megabytes in one half-second beat against the transport's four-megabyte retry
/// buffer; 452 sends were shed, and three far planets' pyramids were never whole for that pilot.
///
/// ★ TWO MEGABYTES, NOT ONE (2026-10-21, the speed work): the shard answers the gateway at its own
/// stated pace (`vd_sim::stub::fine_ship::FINE_BYTES_PER_TICK`, ruling B86 item 8's ~5 MiB a second
/// at twenty ticks), and a megabyte a beat handed a client two megabytes a second of it. MEASURED at
/// the walker's stand 3.2 km over the home belt: a login is 121 MB (99 MB of fine levels: 240 tiles of
/// the 128 m level, 59 MB, and 90 of the 16 m level, 40 MB), so the ground waited about a minute on
/// the beat alone, and every piece built before its tiles landed was built twice. MEASURED after (the
/// same stand, a warm planet, two logins each): every tile landed at 44 s against 82 s, the ground was
/// complete at 81–95 s against 97–105 s, 3 400–3 600 pieces were built on the rough ground against
/// 4 300–4 600, and the transport shed nothing.
///
/// ★ THE RULED FIVE, NOT FOUR (2026-10-21, the speed work): with the pieces built on the newest ground
/// the login waited on the tiles alone — every tile at 44 s, the ground complete 16–30 s after.
pub(crate) const ARTIFACT_BYTES_PER_BEAT: usize = 80 * 32 * 1024;

/// ★ ONE SESSION'S FINE LEVELS OF ONE REALM, THIS BEAT: the levels `needs` names that the session lacks (`sent`: each
/// tile's coarsest level not sent yet, by tile), from the realm's cache `fine` — the nearest tile first, each tile's levels
/// the coarsest first down to the finest it reads; a level not cached yet waits with every finer level of its tile, and
/// the session draws the coarser ones meanwhile. Each part goes to `send`; returns the budget left of `budget` (a part
/// that starts inside it still goes). The nearest tile whole first, as the shard answers them (`vd_sim::stub::fine_ship`):
/// most pieces are near and read the near tiles' finest levels. MEASURED against the far copies of every tile first (the
/// coarser rung first, the client's own build order; 2026-10-21, the walker's stand, three logins): 5 300–7 000 pieces
/// built on the rough ground against 3 400–3 600, and the ground complete at 97–103 s against 75–85 s.
///
/// **Example.** Two tiles of the 128 m level, the near one read whole and the far one down to its level 3, every level
/// cached: levels 5 to 0 of the near tile, then levels 5, 4 and 3 of the far one.
pub(crate) fn serve_fine(
    needs: &[(FineTile, u8)],
    sent: &mut BTreeMap<FineTile, u8>,
    fine: &BTreeMap<(FineTile, u8), Vec<Vec<u8>>>,
    mut budget: usize,
    send: &mut dyn FnMut(&[u8]),
) -> usize {
    for &(tile, need) in needs {
        let mut held = sent
            .get(&tile)
            .copied()
            .unwrap_or_else(|| fine_levels(tile.0));
        while (budget > 0) & (held > need) {
            let Some(record) = fine.get(&(tile, held - 1)) else {
                break;
            };
            for bytes in record {
                send(bytes);
                budget = budget.saturating_sub(bytes.len());
            }
            held -= 1;
            sent.insert(tile, held);
        }
        if budget == 0 {
            break;
        }
    }
    budget
}

/// ★ SEVERAL VIEWS' FINE NEEDS AS ONE LIST (ruling B86 item 4), as the realm's shard lists a gateway's views of one beat
/// (`vd_sim::stub::fine_ship`): each view's needs after the views before it — a tile again only where a later view reads
/// it at a finer level than the earlier ones named, so a view ahead never moves a need of the session's own view. The
/// serve takes the list in order, each tile's levels down to each entry's ([`serve_fine`]).
///
/// MEASURED (`chunk_bench --deliver-flight`, the gateway's beat and budget, every tile stored, a second of latency): with
/// each tile at its first place and its finest level, a view ahead that read a tile whole pulled the whole tile in front
/// of the session's own needs — at 8 km/s 299 urgent pieces lacked their 16 m tiles against 13 with no lead. Appended,
/// none at 8 km/s, 720 against 854 at 10 km/s; below 6 km/s nothing lacks either way.
///
/// **Example.** The session's own view reads a tile at level 3 and the view ahead reads it whole: the tile stands at level
/// 3 where the session's view put it, and again, whole, after the session's own needs.
pub(crate) fn merge_needs(needs: impl Iterator<Item = (FineTile, u8)>) -> Vec<(FineTile, u8)> {
    let mut order: Vec<(FineTile, u8)> = Vec::new();
    let mut finest: BTreeMap<FineTile, u8> = BTreeMap::new();
    for (tile, level) in needs {
        let finer = finest.get(&tile).is_none_or(|&was| level < was);
        if finer {
            finest.insert(tile, level);
            order.push((tile, level));
        }
    }
    order
}

/// ★ WHAT A SHED DOES TO A SESSION'S SERVE THIS BEAT ([`super::session::ArtifactRedrive`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Redrive {
    /// No shed is pending: the serve goes on.
    Idle,
    /// A shed came within the last beat: nothing goes to this client this beat, so its retry
    /// buffer drains.
    Hold,
    /// A shed came a beat or more ago: send again what the client may lack, then serve.
    Now,
}

/// The re-drive's state for a session whose newest shed toward its client came at `shed_at`.
#[must_use]
pub(crate) fn redrive_state(shed_at: Option<TickId>, now: TickId, cadence: u64) -> Redrive {
    match shed_at {
        None => Redrive::Idle,
        Some(at) if now.0.saturating_sub(at.0) < cadence => Redrive::Hold,
        Some(_) => Redrive::Now,
    }
}

/// ★ THE SESSION FORGETS A REALM'S ARTIFACT (2026-09-27): what its client stated it holds, how far
/// it was served, the tiles it was sent and every re-drive record of the realm — sent in the same
/// pass as the scene delta that tells the client the realm left, which makes the client forget
/// the same. Example: a far planet leaves a pilot's picture for one tick and comes back; the next
/// beat serves the pilot its head and pyramid again.
pub(crate) fn forget_for_session(session: &mut Session, realm: RealmId) {
    session.artifact_held.remove(&realm);
    session.artifact_parts_sent.remove(&realm);
    session.artifact_pass.remove(&realm);
    session.artifact_tiles_sent.remove(&realm);
    session.artifact_tile_parts.retain(|(r, _), _| *r != realm);
    session.fine_sent.remove(&realm);
    session.fine_acked.remove(&realm);
    session.plants_sent.remove(&realm);
    session.artifact_redrive.repass.remove(&realm);
    // The far lake list too (ruling B116 part 2): the client forgets it with the realm, so the realm's return serves it
    // again.
    session.lakes_sent.remove(&realm);
}

/// ★ A SEND TOWARD A NODE WAS SHED (2026-09-27): when the node is a client that holds a session,
/// that session's re-drive is armed at `now`; a shed toward any other node (a shard, a client with
/// no session) changes nothing here. Example: the transport sheds a pyramid part toward a pilot's
/// client, and the next beats hold, then serve that pilot again.
pub(crate) fn note_send_shed(
    to: NodeId,
    now: TickId,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let named = sessions.by_client.get(&to).copied();
    let Some(session) = named.and_then(|sid| sessions.by_session.get_mut(&sid)) else {
        return;
    };
    session.artifact_redrive.shed_at = Some(now);
    stats.client_sends_shed += 1;
}

/// One tile's rock record as the wire's own messages by part, `None` for a part not here (ruling B263).
pub(crate) type RecordParts = Vec<Option<Vec<u8>>>;

/// ★ A GROUP OF A STATEMENT'S PARTS, what a newer statement replaces whole, in the order the parts are served: the
/// pyramid's levels, the coarsest first; the coast's stream (the mask, then the far shares); the sea's wind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum PartGroup {
    Level(std::cmp::Reverse<u32>),
    Coast,
    Wind,
}

/// ★ THE GROUPS THAT MAY CHANGE UNDER ONE DIGEST: the coast's stream (the far shares are folded after the artifact is built)
/// and the sea's wind (the climate record is computed after it). A level derives from the artifact alone, so a client that
/// holds the digest holds its levels.
const LATE_GROUPS: [PartGroup; 2] = [PartGroup::Coast, PartGroup::Wind];

/// ★ ONE STATEMENT OF A REALM'S ARTIFACT: its head and the parts the head announces, as the wire's own messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Statement {
    /// The head's bytes: a statement exists only from its head on.
    head: Vec<u8>,
    levels: u32,
    /// ★ HOW MANY COAST PARTS THE HEAD ANNOUNCED (2026-09-22, ruling W10): the statement is whole only
    /// when every one of them is here, so a session is never served a shoreline with a hole in it.
    coast_parts: u32,
    /// ★ HOW MANY SEA-WIND PARTS THE HEAD ANNOUNCED (ruling B109): a client states its artifact held only with them, and the
    /// gateway stops serving parts the moment it does.
    wind_parts: u32,
    /// Each level's part count, as its parts state it.
    level_parts: BTreeMap<u32, u32>,
    /// The parts held, by group and index.
    parts: BTreeMap<(PartGroup, u32), Vec<u8>>,
}

impl Statement {
    /// A statement with its head alone.
    fn opened(head: Vec<u8>, levels: u32, coast_parts: u32, wind_parts: u32) -> Statement {
        Statement {
            head,
            levels,
            coast_parts,
            wind_parts,
            level_parts: BTreeMap::new(),
            parts: BTreeMap::new(),
        }
    }

    /// A part of `group`, the `part`-th of `parts`, taken: `false` for a shape the head did not announce and for a part
    /// already held.
    fn take(&mut self, group: PartGroup, part: u32, parts: u32, bytes: Vec<u8>) -> bool {
        let announced = match group {
            PartGroup::Level(std::cmp::Reverse(level)) => {
                if level == 0 || level > self.levels {
                    return false;
                }
                self.level_parts.get(&level).copied().unwrap_or(parts)
            }
            PartGroup::Coast => self.coast_parts,
            PartGroup::Wind => self.wind_parts,
        };
        if part >= parts || parts != announced || self.parts.contains_key(&(group, part)) {
            return false;
        }
        if let PartGroup::Level(std::cmp::Reverse(level)) = group {
            self.level_parts.insert(level, parts);
        }
        self.parts.insert((group, part), bytes);
        true
    }

    /// Whether the head, every part of every level, every coast part and every wind part are here.
    fn whole(&self) -> bool {
        let expected: u32 = (1..=self.levels)
            .map(|l| self.level_parts.get(&l).copied().unwrap_or(u32::MAX))
            .fold(0u32, u32::saturating_add)
            .saturating_add(self.coast_parts)
            .saturating_add(self.wind_parts);
        // A head of no levels announces nothing and is never whole.
        self.levels > 0 && expected != u32::MAX && self.parts.len() as u32 == expected
    }

    /// The messages a session is served, in order: the head, then each group's parts.
    fn messages(&self) -> impl Iterator<Item = &Vec<u8>> {
        std::iter::once(&self.head).chain(self.parts.values())
    }

    /// One group's parts, by index.
    fn group(&self, group: PartGroup) -> impl Iterator<Item = &Vec<u8>> {
        self.parts
            .range((group, 0)..=(group, u32::MAX))
            .map(|(_, bytes)| bytes)
    }
}

/// ★ A SESSION'S PLACE IN A REALM'S STATEMENTS: the number of the statement its pass serves — its client's own once it holds
/// it, nought for a client that held the artifact before this gateway served it any; for each of [`LATE_GROUPS`], the number
/// of the newer one it went out whole from behind that pass; and the number of the one going out now, with the next part of
/// the group being sent.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ArtifactPass {
    pub(crate) on: u32,
    went: [u32; LATE_GROUPS.len()],
    late: u32,
    late_next: usize,
}

/// ★ AN ARTIFACT THE GATEWAY HOLDS for the realms its sessions draw: the shard it came from, the
/// digest, its statements, and the tiles and records the shard answered over it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GatewayArtifact {
    pub(crate) shard: NodeId,
    pub(crate) digest: [u64; 2],
    pub(crate) levels: u32,
    /// ★ THE WHOLE STATEMENTS BY THEIR NUMBER, counted from one: the newest, and each older one a session is still being
    /// served ([`GatewayArtifact::prune`]) — a pass ends on the statement whose head opened it, so no client meets another
    /// head under the digest it holds.
    pub(crate) statements: BTreeMap<u32, Statement>,
    /// The statement arriving, from its head until it is whole.
    arriving: Option<Statement>,
    /// For each of [`LATE_GROUPS`], the number of the statement that last changed it; the first states both.
    changed: [u32; LATE_GROUPS.len()],
    /// When the last head or part landed: a transfer that stalls a beat is asked for again.
    pub(crate) last_part_at: TickId,
    /// ★ THE TILES HELD (the one tile path): the shard's answers to the viewers' wants, by tile,
    /// shared by every session that draws the realm.
    pub(crate) tiles: BTreeMap<(u8, u32, u32), Vec<u8>>,
    /// ★ WHETHER EACH TILE'S ROCK RECORD FOLLOWS IT (ruling B263, the head's word), and each tile's record parts as the
    /// wire's own messages by part, `None` for one not here: a tile is served only with its record whole.
    pub(crate) records: bool,
    pub(crate) record_parts: BTreeMap<(u8, u32, u32), RecordParts>,
    /// ★ THE HEAD'S THREE NUMBERS THE FINE REACH READS (ruling B87): the drawn ground's lowest and highest metres and
    /// the sea — the shard names its answers by the same three.
    pub(crate) band: (i32, i32, i16),
    /// ★ THE FINE LEVELS HELD (ruling B87): each tile's levels the shard answered, one record a level, as the wire's
    /// own part messages in order, shared by every session that draws the realm; and the record assembling now, by tile
    /// (its level, read off its first part, and its parts so far).
    pub(crate) fine: BTreeMap<(FineTile, u8), Vec<Vec<u8>>>,
    fine_assembling: BTreeMap<FineTile, FineAssembling>,
    /// ★ THE PLANTS' PIECES HELD (rulings B386–B391): each 16 m tile's pieces (`vd_terrain::plants::record`), as the wire's own
    /// part messages in order, shared by every session drawing the realm; and those assembling.
    pub(crate) plants: BTreeMap<PlantsPiece, Vec<Vec<u8>>>,
    plants_assembling: BTreeMap<PlantsPiece, Vec<Option<Vec<u8>>>>,
    /// ★ THE FAR LAKES (ruling B116 part 2): the realm's far lake list's parts as the wire's own messages, by index — late
    /// and unannounced by the head, so outside [`GatewayArtifact::whole`]; served once it is whole.
    pub(crate) lakes: Vec<Option<Vec<u8>>>,
}

/// A fine tile's name: its fine level's number (ruling B95), its face and its index there.
pub(crate) type FineTile = (u8, u8, u32, u32);

/// A 16 m tile's plants piece (B386–B391): its face, its index there and the piece's kind (a plane level, or the plants' `0xF0`).
pub(crate) type PlantsPiece = (u8, u32, u32, u8);

/// A set of 16 m tiles by their face and place (the standing trees' reach of a session's views).
pub(crate) type TileSet = BTreeSet<(u8, u32, u32)>;

/// One fine record assembling on the gateway: its level once its first part is here, and its parts so far.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct FineAssembling {
    level: Option<u8>,
    parts: Vec<Option<Vec<u8>>>,
}

impl GatewayArtifact {
    /// ★ A TILE'S MESSAGES to serve, in order: its rows, then its rock record's parts where the head states them (ruling
    /// B263) — `None` until the rows are here and, for a world with the record, every part of it.
    #[must_use]
    pub(crate) fn tile_messages(&self, tile: (u8, u32, u32)) -> Option<Vec<&Vec<u8>>> {
        let rows = self.tiles.get(&tile)?;
        let record: Vec<&Vec<u8>> = if self.records {
            self.record_parts
                .get(&tile)?
                .iter()
                .map(Option::as_ref)
                .collect::<Option<_>>()?
        } else {
            Vec::new()
        };
        Some(std::iter::once(rows).chain(record).collect())
    }

    /// ★ The far lake list's parts once every one is here (ruling B116 part 2).
    #[must_use]
    pub(crate) fn lakes_whole(&self) -> Option<Vec<&Vec<u8>>> {
        (!self.lakes.is_empty() && self.lakes.iter().all(Option::is_some))
            .then(|| self.lakes.iter().flatten().collect())
    }

    /// Whether a whole statement is held: what a session is served from.
    #[must_use]
    pub(crate) fn whole(&self) -> bool {
        !self.statements.is_empty()
    }

    /// The newest whole statement and its number.
    fn newest(&self) -> Option<(u32, &Statement)> {
        self.statements.last_key_value().map(|(n, s)| (*n, s))
    }

    /// ★ THE ARRIVING STATEMENT, ONCE WHOLE, IS THE NEWEST: it takes the next number, and the late groups it changed are
    /// marked with it. One equal to the newest — the same answer sent twice — is dropped. Returns the number taken.
    fn settle(&mut self) -> Option<u32> {
        let arrived = self.arriving.take_if(|s| s.whole())?;
        let before = self.statements.last_key_value();
        if before.is_some_and(|(_, held)| *held == arrived) {
            return None;
        }
        let number = before.map_or(0, |(n, _)| *n) + 1;
        for (group, changed) in LATE_GROUPS.into_iter().zip(&mut self.changed) {
            if before.is_none_or(|(_, held)| !held.group(group).eq(arrived.group(group))) {
                *changed = number;
            }
        }
        self.statements.insert(number, arrived);
        Some(number)
    }

    /// ★ WHAT NEWER STATEMENTS CHANGED, for a session whose client holds the artifact at its pass's statement: every late
    /// group a newer one than it changed, whole, off the newest ([`GatewayArtifact::newest`]), once, part by part in the
    /// beats' budget — nothing where none did. A statement newer still starts the group going out over, and a shed sends
    /// every one of them again ([`redrive`]): the client starts a group over at its first part, and drops one it holds.
    /// Returns the budget left.
    ///
    /// **Example.** Forty pilots hold the home planet when its climate record lands: each gets the record's 44 parts and
    /// nothing else; a pilot who logs in after them is served the newest statement alone.
    fn serve_late(
        &self,
        (number, newest): (u32, &Statement),
        pass: &mut ArtifactPass,
        mut budget: usize,
        send: &mut dyn FnMut(&Vec<u8>),
    ) -> usize {
        if pass.late != number {
            (pass.late, pass.late_next) = (number, 0);
        }
        let on = pass.on;
        for ((group, changed), went) in LATE_GROUPS
            .into_iter()
            .zip(self.changed)
            .zip(&mut pass.went)
        {
            if changed <= on.max(*went) {
                continue;
            }
            for bytes in newest.group(group).skip(pass.late_next) {
                if budget == 0 {
                    return 0;
                }
                send(bytes);
                budget = budget.saturating_sub(bytes.len());
                pass.late_next += 1;
            }
            (*went, pass.late_next) = (number, 0);
        }
        budget
    }

    /// ★ THE STATEMENTS KEPT: the newest, and each older one a session whose client has not stated the artifact held is
    /// still served from.
    fn prune(&mut self, realm: RealmId, sessions: &BTreeMap<vd_core::SessionId, Session>) {
        if self.statements.len() < 2 {
            return;
        }
        let digest = self.digest;
        let served: BTreeSet<u32> = sessions
            .values()
            .filter(|s| s.artifact_held.get(&realm) != Some(&digest))
            .filter_map(|s| s.artifact_pass.get(&realm).map(|p| p.on))
            .collect();
        let newest = self.newest().map(|(n, _)| n);
        self.statements
            .retain(|n, _| (Some(*n) == newest) | served.contains(n));
    }
}

/// ★ A STATEMENT'S PART LANDS in the one arriving: `place` its group, its index and its count. A part for a realm with no
/// cache, from a node that is not the cache's, with no statement arriving, or of a shape its head did not announce is a
/// stray. The last part makes the statement the newest.
fn land_part(
    from: NodeId,
    realm: RealmId,
    place: (PartGroup, u32, u32),
    bytes: Vec<u8>,
    now: TickId,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    let (group, part, parts) = place;
    let landed = sessions
        .artifacts
        .get_mut(&realm)
        .filter(|cache| cache.shard == from)
        .and_then(|cache| {
            let arriving = cache.arriving.as_mut()?;
            arriving
                .take(group, part, parts, bytes)
                .then(|| cache.last_part_at = now)?;
            Some(cache)
        });
    let Some(cache) = landed else {
        stats.artifact_parts_stray += 1;
        return;
    };
    stats.artifact_parts_cached += 1;
    if let Some(number) = cache.settle() {
        tracing::info!(
            realm = %realm,
            from = from.0,
            number,
            changed = ?cache.changed,
            "a statement of the realm's artifact is whole: it serves the sessions; what it changed goes to those that hold an older one"
        );
    }
}

/// ★ ONE PART ARRIVES from a shard on the realm audience: a head opens (or replaces, at a new
/// digest) the realm's cache; a pyramid part lands in it. A part for a realm with no head, from a
/// node that is not the head's sender, or of a shape the head did not announce is counted and
/// dropped. Nothing else in the bulk shapes is a realm's (a tile is an occupant's).
pub(crate) fn cache_artifact_part(
    from: NodeId,
    realm: RealmId,
    bytes: Vec<u8>,
    now: TickId,
    sessions: &mut GatewaySessions,
    stats: &mut GatewayStats,
) {
    match postcard::from_bytes::<BulkMsg>(&bytes) {
        Ok(BulkMsg::ArtifactHead {
            realm: named,
            digest,
            levels,
            coast_parts,
            sea_m,
            low_m,
            high_m,
            wind_parts,
            records,
            ..
        }) if named == realm => {
            match sessions.artifacts.get_mut(&realm) {
                // The artifact's head again: another answer, taken whole beside what is held.
                Some(cache) if cache.digest == digest && cache.shard == from => {
                    cache.arriving =
                        Some(Statement::opened(bytes, levels, coast_parts, wind_parts));
                    cache.last_part_at = now;
                }
                // A new artifact, or the same one from another node: a new transfer for every
                // session that draws the realm.
                _ => {
                    tracing::info!(
                        realm = %realm,
                        from = from.0,
                        levels,
                        "the artifact's head is cached; the pyramid's parts follow"
                    );
                    sessions.artifacts.insert(
                        realm,
                        GatewayArtifact {
                            shard: from,
                            digest,
                            levels,
                            statements: BTreeMap::new(),
                            arriving: Some(Statement::opened(
                                bytes,
                                levels,
                                coast_parts,
                                wind_parts,
                            )),
                            changed: [0; LATE_GROUPS.len()],
                            last_part_at: now,
                            tiles: BTreeMap::new(),
                            records,
                            record_parts: BTreeMap::new(),
                            band: (low_m, high_m, sea_m),
                            fine: BTreeMap::new(),
                            fine_assembling: BTreeMap::new(),
                            plants: BTreeMap::new(),
                            plants_assembling: BTreeMap::new(),
                            lakes: Vec::new(),
                        },
                    );
                    for session in sessions.by_session.values_mut() {
                        session.lakes_sent.remove(&realm);
                        session.artifact_parts_sent.remove(&realm);
                        session.artifact_pass.remove(&realm);
                        session.artifact_tiles_sent.remove(&realm);
                        session.artifact_tile_parts.retain(|(r, _), _| *r != realm);
                        session.fine_sent.remove(&realm);
                        session.fine_acked.remove(&realm);
                        session.plants_sent.remove(&realm);
                        session.artifact_redrive.repass.remove(&realm);
                    }
                }
            }
            stats.artifact_parts_cached += 1;
        }
        Ok(BulkMsg::ArtifactPyramid {
            realm: named,
            level,
            part,
            parts,
            ..
        }) if named == realm => {
            let place = (PartGroup::Level(std::cmp::Reverse(level)), part, parts);
            land_part(from, realm, place, bytes, now, sessions, stats);
        }
        // ★ A COAST PART (2026-09-22, ruling W10): the realm's sea bits, then its far shares, held with the head and
        // served to every session that draws the realm, like a pyramid part.
        Ok(BulkMsg::ArtifactCoast {
            realm: named,
            part,
            parts,
            ..
        }) if named == realm => {
            let place = (PartGroup::Coast, part, parts);
            land_part(from, realm, place, bytes, now, sessions, stats);
        }
        // ★ A SEA-WIND PART (ruling B109): held with the head and served to every session that draws the realm, like a
        // coast part.
        Ok(BulkMsg::ArtifactWind {
            realm: named,
            part,
            parts,
            ..
        }) if named == realm => {
            let place = (PartGroup::Wind, part, parts);
            land_part(from, realm, place, bytes, now, sessions, stats);
        }
        // ★ A FAR LAKES PART (ruling B116 part 2): late and unannounced by the head, held beside the realm's cache by its
        // index; a cut of another count starts the list over. A part for a realm with no head, from another node, or past
        // its count is a stray.
        Ok(BulkMsg::ArtifactLakes {
            realm: named,
            part,
            parts,
            ..
        }) if named == realm => {
            let Some(cache) = sessions.artifacts.get_mut(&realm) else {
                stats.artifact_parts_stray += 1;
                return;
            };
            if cache.shard != from || parts == 0 || part >= parts {
                stats.artifact_parts_stray += 1;
                return;
            }
            if cache.lakes.len() != parts as usize {
                cache.lakes = vec![None; parts as usize];
            }
            cache.lakes[part as usize] = Some(bytes);
            cache.last_part_at = now;
            stats.artifact_parts_cached += 1;
            if let Some(whole) = cache.lakes_whole() {
                tracing::info!(
                    realm = %realm,
                    from = from.0,
                    parts,
                    bytes = whole.iter().map(|b| b.len()).sum::<usize>(),
                    "the realm's far lake list is cached whole (ruling B116)"
                );
            }
        }
        // ★ A TILE (the one tile path): the shard's answer to a viewer's want, held with the
        // realm's cache for every session within reach of it; a tile for a realm with no head,
        // or from another node, is a stray.
        Ok(BulkMsg::ArtifactTile {
            realm: named,
            face,
            tx,
            ty,
            ..
        }) if named == realm => {
            let Some(cache) = sessions.artifacts.get_mut(&realm) else {
                stats.artifact_parts_stray += 1;
                return;
            };
            if cache.shard != from {
                stats.artifact_parts_stray += 1;
                return;
            }
            cache.tiles.insert((face, tx, ty), bytes);
            cache.last_part_at = now;
            stats.artifact_parts_cached += 1;
        }
        // ★ A TILE'S ROCK RECORD PART (ruling B263): held by its tile beside the tile's rows; another cut of the same tile
        // starts the record over. A part for a realm with no head, from another node, or past its count is a stray.
        Ok(BulkMsg::ArtifactRecordPart {
            realm: named,
            face,
            tx,
            ty,
            part,
            parts,
            ..
        }) if named == realm => {
            let Some(cache) = sessions.artifacts.get_mut(&realm) else {
                stats.artifact_parts_stray += 1;
                return;
            };
            if cache.shard != from || parts == 0 || part >= parts {
                stats.artifact_parts_stray += 1;
                return;
            }
            let slot = cache.record_parts.entry((face, tx, ty)).or_default();
            if slot.len() != parts as usize {
                *slot = vec![None; parts as usize];
            }
            slot[part as usize] = Some(bytes);
            cache.last_part_at = now;
            stats.artifact_parts_cached += 1;
        }
        // ★ A FINE RECORD'S PART (ruling B87): the shard's answer to the viewers' views, one level a record, held whole
        // in the realm's cache for every session whose distance reads it. The record's level is read off its first
        // part's own label (the levels' record's form and first level: never a height); a part out of order, past its
        // count, for a realm with no head, or from another node is a stray.
        Ok(BulkMsg::FineTilePart {
            realm: named,
            level: fine_level,
            face,
            tx,
            ty,
            part,
            parts,
            bytes: piece,
        }) if named == realm => {
            let Some(cache) = sessions.artifacts.get_mut(&realm) else {
                stats.artifact_parts_stray += 1;
                return;
            };
            if cache.shard != from || parts == 0 || part >= parts {
                stats.artifact_parts_stray += 1;
                return;
            }
            let tile = (fine_level, face, tx, ty);
            let assembling = cache.fine_assembling.entry(tile).or_default();
            if assembling.parts.len() != parts as usize || part == 0 {
                // A record's first part, or another cut: the record starts over.
                *assembling = FineAssembling {
                    level: None,
                    parts: vec![None; parts as usize],
                };
            }
            if part == 0 {
                assembling.level = vd_terrain::fine::tile::range_label(&piece).map(|(lo, _)| lo);
            }
            assembling.parts[part as usize] = Some(bytes);
            let whole = assembling.parts.iter().all(Option::is_some);
            if let (true, Some(level)) = (whole, assembling.level) {
                let done = std::mem::take(&mut assembling.parts);
                cache.fine_assembling.remove(&tile);
                cache
                    .fine
                    .insert((tile, level), done.into_iter().flatten().collect());
            }
            cache.last_part_at = now;
            stats.artifact_parts_cached += 1;
        }
        // ★ A PLANTS PIECE'S PART (B386–B391): joined by its tile and kind; a piece whole is held for every session.
        Ok(BulkMsg::PlantsPart {
            realm: named,
            face,
            tx,
            ty,
            piece,
            part,
            parts,
            ..
        }) if named == realm => {
            let Some(cache) = sessions.artifacts.get_mut(&realm) else {
                stats.artifact_parts_stray += 1;
                return;
            };
            if cache.shard != from || parts == 0 || part >= parts {
                stats.artifact_parts_stray += 1;
                return;
            }
            let key = (face, tx, ty, piece);
            let assembling = cache.plants_assembling.entry(key).or_default();
            if assembling.len() != parts as usize || part == 0 {
                *assembling = vec![None; parts as usize];
            }
            assembling[part as usize] = Some(bytes);
            if assembling.iter().all(Option::is_some) {
                let done = std::mem::take(assembling);
                cache.plants_assembling.remove(&key);
                cache
                    .plants
                    .insert(key, done.into_iter().flatten().collect());
                tracing::info!(?realm, piece = ?key, "a plants piece whole in the gateway's cache (B386–B391)");
            }
            cache.last_part_at = now;
            stats.artifact_parts_cached += 1;
        }
        // ★ THE WEATHER'S STATEMENT (ruling B147 WA1): kept apart from the artifact, newest per realm (`weather.rs`).
        Ok(BulkMsg::WeatherStatement(statement)) if statement.realm == realm => {
            super::weather::cache_statement(from, &statement, bytes, sessions, stats);
        }
        _ => stats.artifact_parts_stray += 1,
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
    let (eye_at_origin, centre, orient) = if session.shadow.origin == Some(realm) {
        let (stated_in, at) = session.eye.at?;
        if stated_in != realm {
            return None; // the avatar was last read in another realm: a crossing's first beat
        }
        (DVec3::from_array(at), DVec3::ZERO, DQuat::IDENTITY)
    } else {
        let row = session.shadow.drawn_rows().find(|r| r.realm == realm)?;
        let centre = row
            .pose
            .pos
            .delta_m(LatticePos::ORIGIN, row.pose.frame.tier());
        (DVec3::ZERO, centre, row.pose.orient)
    };
    let eye = orient.inverse() * (eye_at_origin - centre);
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

/// ★ THE AVATAR IN A FRAME'S BODY (ruling B88): the realm whose frame it stands in, its metres from that realm's centre
/// and ★ its velocity there (ruling B86 item 4; zero where the frame states none that is a number), read off the snapshot
/// body the realm's shard sent this gateway for the session's client. The body is decoded at most once per frame
/// (`decoded`), and only when a session behind it wants its eye; a body that does not decode, does not hold the avatar or
/// states a position that is not a number gives nothing.
pub(crate) fn avatar_at(
    decoded: &mut Option<Option<SnapshotDatagram>>,
    body: &[u8],
    entity: EntityId,
) -> Option<(RealmId, [f64; 3], [f64; 3])> {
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
    at.is_finite()
        .then(|| (pose.frame.realm(), at.to_array(), vel.to_array()))
}

/// ★ THE EYE'S VELOCITY IN A DRAWN REALM'S FRAME (ruling B86 item 4; SL7: the parent authors its children's velocity,
/// so warming ahead needs nothing told to it), by the one formula of [`session_view`]: in the realm the session stands in,
/// the avatar's own as that realm's snapshot states it; in every other realm, the session's realm's centre moving against
/// that realm's row — the row's velocity in the picture's frame, reversed and turned into the realm's. Zero where nothing
/// states it, and for a velocity that is not a number.
///
/// **Example.** A pilot's hull crosses the home belt at 8 km/s: the planet's row in the hull's picture moves at 8 km/s the
/// other way, so the eye moves at 8 km/s over the planet, and its tiles are asked ahead along that line.
pub(crate) fn session_motion(session: &Session, realm: RealmId) -> DVec3 {
    let vel = if session.shadow.origin == Some(realm) {
        match session.eye.at {
            Some((stated_in, _)) if stated_in == realm => DVec3::from_array(session.eye.vel),
            _ => DVec3::ZERO,
        }
    } else {
        session
            .shadow
            .drawn_rows()
            .find(|r| r.realm == realm)
            .map_or(DVec3::ZERO, |row| row.pose.orient.inverse() * -row.pose.vel)
    };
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

/// ★ THE VIEWS A SESSION STATES OF A DRAWN REALM THIS BEAT: its own ([`session_view`]) first, then the views ahead with its
/// speed ([`lead_views`]) one `step_m` apart where the realm's fine levels name tiles (`None`: no views ahead), then the landing
/// view where its straight line meets the ground (radius `ground_r`, [`landing_view`]); none until its own view stands.
pub(crate) fn session_views(
    session: &Session,
    realm: RealmId,
    lead: super::FineLead,
    (step_m, ground_r): (Option<f64>, Option<f64>),
) -> Vec<ArtifactView> {
    session_view(session, realm).map_or_else(Vec::new, |view| {
        let vel = session_motion(session, realm);
        let ahead = step_m.map_or_else(Vec::new, |step| lead_views(view, vel, lead, step));
        let landing = ground_r.and_then(|r| landing_view(view, vel, lead, r));
        std::iter::once(view).chain(ahead).chain(landing).collect()
    })
}

/// ★ EVERY SESSION'S VIEWS OF EVERY DRAWN REALM WHOSE ARTIFACT IS HELD AT ITS STATED DIGEST, THIS BEAT ([`session_views`]):
/// the views ahead one least fine reach apart, read off the realm's look and the head's band.
fn beat_views(
    config: &GatewayConfig,
    drawn: &BTreeMap<RealmId, [u64; 2]>,
    sessions: &GatewaySessions,
) -> BTreeMap<(vd_core::SessionId, RealmId), Vec<ArtifactView>> {
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let mut out = BTreeMap::new();
    for (sid, session) in &sessions.by_session {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        for (realm, digest) in drawn {
            let Some(cache) = sessions
                .artifacts
                .get(realm)
                .filter(|c| c.digest == *digest)
            else {
                continue;
            };
            let body = session_view(session, *realm)
                .and_then(|_| composed_look_in(&sessions.windows, *realm))
                .and_then(|bag| body_of_bag(&bag));
            let step_m = session_view(session, *realm).and_then(|view| {
                vd_terrain::artifact::fine_reach_least_of_head(
                    body.as_ref()?,
                    cache.band,
                    view.radial_m,
                    pixel_rad,
                )
            });
            // (The ground's highest: a straight line meets it first.)
            let ground_r = body.map(|b| b.radius_m() + f64::from(cache.band.1));
            let views = session_views(session, *realm, config.fine_lead, (step_m, ground_r));
            if !views.is_empty() {
                out.insert((*sid, *realm), views);
            }
        }
    }
    out
}

/// A realm's look as the gateway composes it over every window it holds — its own look with the charter its parent
/// stated about it spliced in (ruling B140; [`crate::window::composed_look`]).
pub(crate) fn composed_look_in(
    windows: &std::collections::BTreeMap<
        vd_wire::session_flow::WindowId,
        super::session::GatewayWindow,
    >,
    realm: RealmId,
) -> Option<Vec<u8>> {
    let ingests: Vec<&crate::window::WindowIngest> = windows.values().map(|w| &w.ingest).collect();
    crate::window::composed_look(realm, &ingests)
}

/// The body a realm's look bag states, for the tile reach: its seed off the surface's frame, its
/// radius off the look, its two charter words. `None` for a realm that states no surface, no
/// charter, or a surface that is not a PLANET's — a star states its surface in its own
/// star-centred frame — and such a realm draws no tiles.
fn body_of_bag(bag: &[u8]) -> Option<vd_terrain::BodyDefinition> {
    let surface = vd_core::look::surface_of(bag).ok().flatten()?;
    let charter = vd_core::look::charter_of_bag(bag).ok().flatten()?;
    let RealmId::Planet(seed) = surface.frame.realm() else {
        return None;
    };
    let radius_m = vd_core::look::look_of(bag).ok()?.finite_extent();
    vd_terrain::BodyDefinition::from_seed(
        seed,
        radius_m,
        vd_terrain::BodyFacts::new(charter.gravity_mm_s2, charter.bulk_density_kgm3),
    )
}

/// The tiles a view reaches on a body, by the terrain crate's own rule: THE WHOLE TILE RING
/// (`vd_terrain::artifact::tile_ring_m`), the finest tile-reading rung's ask ring with no horizon.
///
/// ★ THE WHOLE RING, NEVER THE HORIZON (2026-10-01): the client's ladder reads its horizon over the
/// SOLVED ground under the eye, and the gateway relays the tiles undecoded, so it cannot read that
/// ground. A horizon read over the radius stood short of the client's wherever the solved ground lay
/// far under it — MEASURED on the shard's own copy of the rule at the picture gate's seam stand: 6
/// tiles named, 8 more waited on. The whole ring holds every reach over any ground, so a session is
/// served every cached tile it can ask; the shard, which holds the ground, ships the exact set.
///
/// ★ `pub(crate)` FOR THE PEBBLE (2026-09-21). A body the bag's charter builds always HAS a macro
/// lattice, because the divisor rule and `BodyDefinition::from_seed` read the same cell count: the
/// only body without one is the pebble, which `from_seed` refuses. So the no-lattice arm cannot be
/// driven through a look bag, and the gateway's unit test calls this with a REAL body the terrain
/// crate strips the lattice off (`BodyDefinition::without_macro_lattice`, which that crate states
/// for exactly this). Example: a 5 km rock a pilot flies past states a surface and a charter, and
/// the gateway hands her no tiles for it — it draws from its own recipe.
pub(crate) fn tiles_in_reach(
    body: &vd_terrain::BodyDefinition,
    levels: u32,
    view: ArtifactView,
) -> Vec<(u8, u32, u32)> {
    let Some(lattice) = body.macro_lattice() else {
        return Vec::new();
    };
    // ★ THE SAME FLOOR THE CLIENT ASKS AT (ruling W17): the finest tile-reading rung's handover
    // step, octaves and field together.
    let rung = vd_terrain::artifact::tile_rung(&lattice, levels, body.ladder().rungs - 1);
    let step_m =
        body.step_bound_m(rung) + vd_terrain::artifact::field_step_m(body, &lattice, levels, rung);
    let ring_m = vd_terrain::artifact::tile_ring_m(
        &lattice,
        levels,
        body.ladder().rungs - 1,
        vd_core::geometry::drawable_theta_min_rad(),
        step_m,
    );
    vd_terrain::artifact::tiles_within(&lattice, view.dir, ring_m)
}

/// ★ THE ARTIFACTS THE PICTURES NAME: for every Active session's drawn realms, the digest the
/// realm's own look bag states (through any window this gateway holds). A realm that states none
/// is not in the map: it is drawn from its look alone.
pub(crate) fn drawn_artifacts(sessions: &GatewaySessions) -> BTreeMap<RealmId, [u64; 2]> {
    let mut out = BTreeMap::new();
    for session in sessions.by_session.values() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        for realm in drawn_realms(session) {
            // A realm two sessions draw is read twice and inserted once: the bag is the same.
            let stated = sessions
                .windows
                .values()
                .find_map(|w| w.ingest.look_of(realm))
                .and_then(|bag| vd_core::look::artifact_of_bag(bag).ok().flatten());
            if let Some(digest) = stated {
                out.insert(realm, digest);
            }
        }
    }
    out
}

/// ★ THE REALMS A SESSION DRAWS, for the artifact ship: the realm the occupant STANDS IN first,
/// then every composed row. The composed rows hold a body row for every ancestor and a row for
/// every child, and none for the origin — its row is synthesised for the client alone
/// (`scene_level_rows`). MEASURED on the far-view ship's first flights (2026-09-20): the gateway
/// asked for every planet in the sky except the one the pilot stood over, and the globe under
/// the pilot switched to its solved shape only when a boarded hull made the planet an ancestor.
/// A realm draws itself whoever looks (SL3), the occupant inside it included.
pub(crate) fn drawn_realms(session: &Session) -> impl Iterator<Item = RealmId> + '_ {
    let mut seen: BTreeSet<RealmId> = BTreeSet::new();
    session
        .shadow
        .origin
        .into_iter()
        .chain(session.shadow.drawn_rows().map(|r| r.realm))
        .filter(move |r| seen.insert(*r))
}

/// ★ THE FINE CACHE FOLLOWS THE SHARD'S RECORD (2026-10-13): a realm's cached fine records are trimmed to what this
/// beat's views read ONLY when this beat named fine needs for the realm — that is, when its views went to the realm's
/// shard. The shard keeps its record of what it answered this gateway until a new view arrives or the keep-alive lapses,
/// so a trim on a beat with no view dropped records the shard still counted as answered, and nobody sent them again.
/// MEASURED (headless, twice, the first login after a hull was re-planted at its berth): a beat with no view of the home
/// planet dropped all 471 cached records; the client held 622 of the 702 tiles the shard named, 715 pieces of ground
/// stood on the rough ground for ever and the loading screen never went.
///
/// **Example.** A pilot logs in aboard a hull the planet re-plants at its berth: for one beat the picture holds no row
/// of the planet, so no view of it goes out; the planet's tiles stay cached, and the next beat serves them.
pub(crate) fn trim_fine_cache(
    realm: RealmId,
    fine: &mut BTreeMap<(FineTile, u8), Vec<Vec<u8>>>,
    read: &BTreeSet<(RealmId, FineTile)>,
    viewed: &BTreeSet<RealmId>,
) {
    if viewed.contains(&realm) {
        fine.retain(|(tile, _), _| read.contains(&(realm, *tile)));
    }
}

/// ★ THE BEAT: ask for what is not held, forget what nobody draws, serve what is whole.
pub(crate) fn serve_artifacts(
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
    // The older statements nobody is served from any more go.
    for (realm, cache) in &mut sessions.artifacts {
        cache.prune(*realm, &sessions.by_session);
    }
    for session in sessions.by_session.values_mut() {
        session
            .artifact_parts_sent
            .retain(|realm, _| drawn.contains_key(realm));
        session
            .artifact_pass
            .retain(|realm, _| drawn.contains_key(realm));
        session
            .artifact_tiles_sent
            .retain(|realm, _| drawn.contains_key(realm));
        session
            .artifact_tile_parts
            .retain(|(realm, _), _| drawn.contains_key(realm));
        session
            .artifact_redrive
            .repass
            .retain(|realm| drawn.contains_key(realm));
        // ★ THE EYE IS READ AGAIN for the next beat (ruling B88), off the next frame that holds the avatar.
        if matches!(session.phase, SessionPhase::Active { .. }) {
            session.eye.wanted = true;
        }
    }
    // The wants: a realm whose artifact is not held at the stated digest — or whose statement is
    // arriving with nothing landing for a beat (a stalled answer) — is asked for, once a beat at
    // most, from the shard the directory names for it; a realm without a resolved head waits for the
    // head poll on this same beat.
    let cadence = super::config::window_keepalive_cadence(config);
    for (realm, digest) in drawn {
        let held = sessions.artifacts.get(realm).is_some_and(|a| {
            a.digest == *digest
                && (a.arriving.is_none()
                    || clock.local_tick.0.saturating_sub(a.last_part_at.0) < cadence)
        });
        if held {
            continue;
        }
        let asked_recently = sessions
            .artifact_wants
            .get(realm)
            .is_some_and(|at| clock.local_tick.0.saturating_sub(at.0) < cadence);
        if asked_recently {
            continue;
        }
        let Some(shard) = sessions.realm_heads.get(realm).copied() else {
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
        sessions
            .artifact_wants
            .insert(*realm, TickId(clock.local_tick.0));
        stats.artifact_wants_sent += 1;
    }
    // ★ THE VIEWERS' TILE WANTS (the one tile path): for every session and every drawn realm
    // whose head is cached, the session's view of the realm goes to the realm's shard once a
    // beat; the shard answers the tiles the view reaches, each once per gateway.
    // ★ SENT AHEAD WITH THE SPEED (ruling B86 item 4): each session's own view, then its views ahead ([`beat_views`]) — the
    // same views name what the shard answers, what this gateway keeps and what it serves the session.
    let seen_by = beat_views(config, drawn, sessions);
    let mut views: Vec<(NodeId, RealmId, [u64; 2], ArtifactView)> = Vec::new();
    for ((_, realm), seen) in &seen_by {
        let (Some(cache), Some(digest)) = (sessions.artifacts.get(realm), drawn.get(realm)) else {
            continue;
        };
        for view in seen {
            views.push((cache.shard, *realm, *digest, *view));
        }
    }
    for (shard, realm, digest, view) in views {
        push_to_shard(
            outbox,
            shard,
            MsgClass::Control,
            &GatewayToShard::ArtifactWant {
                realm,
                digest,
                view: Some(view),
            },
        );
        stats.artifact_wants_sent += 1;
    }
    // ★ THE FINE LEVELS EACH VIEW READS (ruling B87), by the one call the realm's shard names its answers by — for every
    // session and drawn realm whose view went to the shard this beat; a tile no view reads any more leaves the realm's
    // cache (the shard lets it go from its record by the same views).
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let mut fine_needs: BTreeMap<(vd_core::SessionId, RealmId), Vec<(FineTile, u8)>> =
        BTreeMap::new();
    // ★ The 16 m tiles each session's views stand within the standing trees' reach of (the plants' design §5), by the one call
    // the shard sends them by ([`vd_terrain::artifact::trees_within_of_head`]).
    let mut trees_near: BTreeMap<(vd_core::SessionId, RealmId), TileSet> = BTreeMap::new();
    for (sid, session) in &sessions.by_session {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        for (realm, digest) in drawn {
            let Some(cache) = sessions
                .artifacts
                .get(realm)
                .filter(|c| c.digest == *digest)
            else {
                continue;
            };
            if let Some(seen) = seen_by.get(&(*sid, *realm))
                && let Some(bag) = composed_look_in(&sessions.windows, *realm)
                && let Some(body) = body_of_bag(&bag)
            {
                // Each fine level by the one call, in the shard's own order (`vd_bins::fine_source`, ruling B95): the
                // 128 m tiles nearest first, then the 16 m tiles nearest first — the coarser level first (the way-in
                // design §4.1). ★ THE WHOLE 128 m RING BEFORE THE 16 m LEVEL (the speed work, 2026-10-21): the 128 m
                // tiles stand under every rung from 7 up, the mid and far ground, where a missing tile leaves the rough
                // 8 km ground and its steps; a missing 16 m tile leaves the 128 m ground under the near rungs. The
                // gateway sent the 16 m tiles between the nine nearest 128 m tiles and the rest of the ring: in a fast
                // flight the 16 m tiles a beat names (90 a stand, ~1.3 new a second for each km/s at 3 km up, 440 KB
                // each) outgrow the beat's budget from ~8 km/s, and the 128 m ring behind them never came.
                let of = |view: &ArtifactView,
                          level: vd_terrain::fine::level::FineLevel|
                 -> Vec<(FineTile, u8)> {
                    vd_terrain::artifact::fine_needs_of_head(
                        level,
                        &body,
                        cache.band,
                        view.dir,
                        view.radial_m,
                        pixel_rad,
                    )
                    .into_iter()
                    .map(|((f, tx, ty), k)| ((level.id(), f, tx, ty), k))
                    .collect()
                };
                // ★ THE VIEWS LISTED AS THE SHARD LISTS THEM (`vd_sim::stub::fine_ship`, [`merge_needs`]): the session's
                // own view first, then each view ahead's finer needs after it.
                let needs = merge_needs(seen.iter().flat_map(|view| {
                    of(view, vd_terrain::fine::level::FineLevel::L1)
                        .into_iter()
                        .chain(of(view, vd_terrain::fine::level::FineLevel::L2))
                }));
                let at: Vec<([f64; 3], f64)> = seen.iter().map(|v| (v.dir, v.radial_m)).collect();
                let near: BTreeSet<(u8, u32, u32)> = needs
                    .iter()
                    .filter(|((level, ..), _)| {
                        *level == vd_terrain::fine::level::FineLevel::L2.id()
                    })
                    .map(|((_, f, tx, ty), _)| (*f, *tx, *ty))
                    .filter(|&tile| {
                        vd_terrain::artifact::trees_within_of_head(&body, cache.band, tile, &at)
                    })
                    .collect();
                trees_near.insert((*sid, *realm), near);
                fine_needs.insert((*sid, *realm), needs);
            }
        }
    }
    let read: BTreeSet<(RealmId, FineTile)> = fine_needs
        .iter()
        .flat_map(|((_, realm), needs)| needs.iter().map(move |(t, _)| (*realm, *t)))
        .collect();
    // ★ THE FINE CACHE FOLLOWS THE SHARD'S RECORD: trimmed only for a realm this beat named fine needs for
    // ([`trim_fine_cache`]).
    let viewed: BTreeSet<RealmId> = fine_needs.keys().map(|(_, realm)| *realm).collect();
    for (realm, cache) in sessions.artifacts.iter_mut() {
        trim_fine_cache(*realm, &mut cache.fine, &read, &viewed);
        // ★ (B386–B391: a tile's plants pieces go with its fine records.)
        if viewed.contains(realm) {
            cache.plants.retain(|(face, tx, ty, _), _| {
                read.contains(&(
                    *realm,
                    (vd_terrain::fine::level::FineLevel::L2.id(), *face, *tx, *ty),
                ))
            });
        }
    }
    // The serve: each session that draws a realm whose artifact is whole here, and has not stated
    // it holds it, gets the head then the parts, paced, each once — within ONE budget a beat for the
    // whole session ([`ARTIFACT_BYTES_PER_BEAT`]), each drawn realm's tiles and parts in the picture's
    // order.
    let GatewaySessions {
        by_session,
        artifacts,
        windows,
        ..
    } = sessions;
    for (sid, session) in by_session.iter_mut() {
        if !matches!(session.phase, SessionPhase::Active { .. }) {
            continue;
        }
        match redrive_state(session.artifact_redrive.shed_at, clock.local_tick, cadence) {
            Redrive::Idle => {}
            Redrive::Hold => {
                stats.artifact_serves_held += 1;
                continue;
            }
            Redrive::Now => redrive(session, artifacts, stats),
        }
        let mut budget = ARTIFACT_BYTES_PER_BEAT;
        // ★ COARSE FIRST, EVERY REALM, THEN THE FINE LEVELS (rulings B86 item 3 and B88): every drawn realm's tiles and its
        // head and pyramid — the ground every rung stands on, and a far planet's whole look — go before any realm's fine
        // levels, which only refine that ground. MEASURED before (the walker on the home belt, the first run on one path):
        // the fine levels went first inside the home planet's turn and took the beat's megabyte for about 30 s, the
        // pyramid waited, the client built 16 pieces of ground in those 30 s, and the far planets' heads waited 20 s.
        let drawn_here: Vec<RealmId> = drawn_realms(session).collect();
        for &realm in &drawn_here {
            let Some((cache, newest)) = artifacts
                .get(&realm)
                .and_then(|cache| Some((cache, cache.newest()?)))
            else {
                continue;
            };
            // ★ THE TILES WITHIN THIS SESSION'S REACH (the one tile path), each once, in the
            // beat's budget beside the parts: the view the gateway composed for the session and
            // the terrain crate's own reach rule pick them out of the realm's cache. Example: a
            // pilot in orbit over the home planet reaches nine tiles; the gateway hands her as
            // many as the beat's megabyte holds, and the rest the next beat.
            if let Some(seen) = seen_by.get(&(*sid, realm))
                && let Some(bag) = composed_look_in(windows, realm)
                && let Some(body) = body_of_bag(&bag)
            {
                let sent = session.artifact_tiles_sent.entry(realm).or_default();
                // The session's own view first, then the views ahead (ruling B86 item 4), each tile once.
                let mut named: BTreeSet<(u8, u32, u32)> = BTreeSet::new();
                let due: Vec<_> = seen
                    .iter()
                    .flat_map(|view| tiles_in_reach(&body, cache.levels, *view))
                    .filter(|tile| named.insert(*tile))
                    .filter(|tile| !sent.contains(tile))
                    .filter_map(|tile| cache.tile_messages(tile).map(|messages| (tile, messages)))
                    .collect();
                for (tile, messages) in due {
                    if budget == 0 {
                        break;
                    }
                    // ★ The tile's rows, then its rock record's parts (ruling B263), PACED BY THE BEAT'S BUDGET message by
                    // message: a deep basin's record (1.84 MB on the home planet, 3.19 MB on the G1–G5 world) all in one
                    // beat overfilled the link's 4 MB retry buffer, every shed re-served the whole set, and two stands'
                    // views waited an hour on tiles that never landed (MEASURED 2026-11-20: ~1 750 re-serves a session).
                    let key = (realm, tile);
                    let mut next = session.artifact_tile_parts.get(&key).copied().unwrap_or(0);
                    while (next < messages.len()) & (budget > 0) {
                        push_control(
                            outbox,
                            session.client,
                            &ServerControlMsg::ArtifactPart {
                                bytes: messages[next].clone(),
                            },
                        );
                        stats.artifact_parts_served += 1;
                        budget = budget.saturating_sub(messages[next].len());
                        next += 1;
                    }
                    if next == messages.len() {
                        sent.insert(tile);
                        session.artifact_tile_parts.remove(&key);
                    } else {
                        session.artifact_tile_parts.insert(key, next);
                    }
                }
            }
            let client = session.client;
            let pass = session.artifact_pass.entry(realm);
            if session.artifact_held.get(&realm) == Some(&cache.digest) {
                session.artifact_redrive.repass.remove(&realm);
                stats.artifact_parts_skipped += 1;
                // ★ What a newer statement changed goes out behind the artifact held.
                budget = cache.serve_late(newest, pass.or_default(), budget, &mut |bytes| {
                    push_control(
                        outbox,
                        client,
                        &ServerControlMsg::ArtifactPart {
                            bytes: bytes.clone(),
                        },
                    );
                    stats.artifact_parts_served += 1;
                });
                continue;
            }
            // ★ A PASS SERVES ONE STATEMENT, the newest as it begins, to its end: the client takes the parts its head
            // announced, and what changed since goes out behind them.
            let on = pass
                .or_insert(ArtifactPass {
                    on: newest.0,
                    ..ArtifactPass::default()
                })
                .on;
            let messages: Vec<&Vec<u8>> = cache
                .statements
                .get(&on)
                .into_iter()
                .flat_map(Statement::messages)
                .collect();
            let total = messages.len() as u32;
            let mut next = session
                .artifact_parts_sent
                .get(&realm)
                .copied()
                .unwrap_or(0)
                .min(total);
            // ★ A PASS OWED BY A RE-DRIVE starts from the head once the pass in flight has ended,
            // so a pass always reaches its tail.
            if next == total && session.artifact_redrive.repass.remove(&realm) {
                next = 0;
            }
            if next == 0 && budget > 0 {
                tracing::info!(
                    realm = %realm,
                    client = ?session.client,
                    total,
                    statement = on,
                    "the artifact is served to a session that draws the realm"
                );
            }
            while next < total && budget > 0 {
                let bytes = messages[next as usize];
                push_control(
                    outbox,
                    session.client,
                    &ServerControlMsg::ArtifactPart {
                        bytes: bytes.clone(),
                    },
                );
                stats.artifact_parts_served += 1;
                budget = budget.saturating_sub(bytes.len());
                next += 1;
            }
            session.artifact_parts_sent.insert(realm, next);
        }
        for &realm in &drawn_here {
            let Some(cache) = artifacts.get(&realm).filter(|a| a.whole()) else {
                continue;
            };
            // ★ THE FAR LAKES FIRST (ruling B116 part 2, B86's far copies first): once the session holds the realm's
            // artifact, its far lake list goes out once — before any fine level, to a session that reads it. MEASURED
            // before (2026-10-19, the rung pictures): served after the fine levels, the list waited while the tiles took
            // every beat's budget, and until it came rung 13 and up drew no lake at all.
            // ★ PART BY PART IN THE BEAT'S BUDGET (2026-12-14, B398's far ground): the record's next part kept for the next beat —
            // MEASURED: the far ground's 5.5 MB in one beat passed the client link's 4 MB retry buffer (the plants' pieces' limit,
            // B396), as the 300 KB list it replaced never did.
            let next = match session.lakes_sent.get(&realm) {
                Some(&(digest, next)) if digest == cache.digest => next,
                _ => 0,
            };
            if session.negotiated_minor >= LAKES_MINOR
                && budget > 0
                && session.artifact_held.get(&realm) == Some(&cache.digest)
                && let Some(parts) = cache.lakes_whole()
                && next < parts.len()
            {
                let mut k = next;
                while k < parts.len() && budget > 0 {
                    let bytes = parts[k];
                    push_control(
                        outbox,
                        session.client,
                        &ServerControlMsg::ArtifactPart {
                            bytes: bytes.clone(),
                        },
                    );
                    stats.artifact_parts_served += 1;
                    budget = budget.saturating_sub(bytes.len());
                    k += 1;
                }
                session.lakes_sent.insert(realm, (cache.digest, k));
                if k == parts.len() {
                    tracing::info!(
                        realm = %realm,
                        client = ?session.client,
                        parts = parts.len(),
                        "the realm's far record is served to a session whole (ruling B116, B398)"
                    );
                }
            }
            // ★ THE FINE LEVELS BY THIS SESSION'S OWN DISTANCE (ruling B87), whatever realm it stands in: the nearest tile
            // first, each tile's levels the session lacks the coarsest first, from the realm's cache, in the beat's
            // budget ([`serve_fine`]). Only to a session that reads them.
            if session.negotiated_minor >= FINE_MINOR
                && let Some(needs) = fine_needs.get(&(*sid, realm))
            {
                let named: BTreeSet<FineTile> = needs.iter().map(|(t, _)| *t).collect();
                let sent = session.fine_sent.entry(realm).or_default();
                sent.retain(|tile, _| named.contains(tile));
                let client = session.client;
                budget = serve_fine(needs, sent, &cache.fine, budget, &mut |bytes| {
                    push_control(
                        outbox,
                        client,
                        &ServerControlMsg::ArtifactPart {
                            bytes: bytes.to_vec(),
                        },
                    );
                    stats.artifact_parts_served += 1;
                });
                // ★ THE PLANTS' PIECES (B386–B391): each 16 m tile's pieces its served level reads — the plane's levels from
                // it, the plants where it is served whole — from the realm's cache, after the ground's own in the beat.
                if session.negotiated_minor >= PLANTS_MINOR {
                    let held: Vec<(FineTile, u8)> = session
                        .fine_sent
                        .get(&realm)
                        .map(|m| m.iter().map(|(t, l)| (*t, *l)).collect())
                        .unwrap_or_default();
                    let sent = session.plants_sent.entry(realm).or_default();
                    sent.retain(|(f, x, y, _), _| {
                        held.iter()
                            .any(|((_, hf, hx, hy), _)| (hf, hx, hy) == (f, x, y))
                    });
                    let near = trees_near.get(&(*sid, realm)).cloned().unwrap_or_default();
                    budget =
                        serve_plants(&held, (sent, &near), &cache.plants, budget, &mut |bytes| {
                            push_control(
                                outbox,
                                client,
                                &ServerControlMsg::ArtifactPart {
                                    bytes: bytes.to_vec(),
                                },
                            );
                            stats.artifact_parts_served += 1;
                        });
                }
            }
        }
    }
}

/// ★ THE PLANTS' PIECES A SESSION TAKES (B386–B391): for each 16 m tile it holds at level `h` (its fine records served), every
/// cached piece of that tile it was not sent whole — a plane level `k ≥ h`, the plants where `h` is 0 or `near` holds it — PART BY PART in the
/// beat's budget, a piece's next part kept for the next beat (MEASURED 2026-12-12: a forested tile's plants piece, 4.4 MB sent in
/// one beat, passed the client link's 4 MB retry buffer — shed and served again every beat, never whole at the client).
pub(crate) fn serve_plants(
    held: &[(FineTile, u8)],
    (sent, near): (&mut BTreeMap<PlantsPiece, usize>, &TileSet),
    plants: &BTreeMap<PlantsPiece, Vec<Vec<u8>>>,
    mut budget: usize,
    send: &mut dyn FnMut(&[u8]),
) -> usize {
    for &((level, face, tx, ty), h) in held {
        if level != vd_terrain::fine::level::FineLevel::L2.id() {
            continue;
        }
        for (key, record) in plants.range((face, tx, ty, 0)..=(face, tx, ty, u8::MAX)) {
            let kind = key.3;
            let wanted = if kind == vd_terrain::plants::record::PLANTS_PIECE
                || kind == vd_terrain::plants::record::ROCKS_PIECE
            {
                // (Its standing trees where the tile is served whole, or a view stands within their reach of it.)
                h == 0 || near.contains(&(face, tx, ty))
            } else {
                kind >= h
            };
            let next = sent.entry(*key).or_insert(0);
            if !wanted || *next >= record.len() {
                continue;
            }
            while *next < record.len() {
                if budget == 0 {
                    return 0;
                }
                send(&record[*next]);
                budget = budget.saturating_sub(record[*next].len());
                *next += 1;
            }
            tracing::info!(piece = ?key, held = h, "a plants piece served to a session (B386–B391)");
        }
    }
    budget
}

/// ★ THE RE-DRIVE, ONCE (2026-09-27): a shed toward the session's client came a beat or more ago.
/// Every realm it was served and has not stated whole owes one more pass from the head, and every
/// tile served from a view goes out again (ruling B88: every tile comes from a realm's cache); the
/// client drops what it already holds.
fn redrive(
    session: &mut Session,
    artifacts: &BTreeMap<RealmId, GatewayArtifact>,
    stats: &mut GatewayStats,
) {
    // ★ The fine levels served go out again from the realms' caches (ruling B87) — only those the client has not
    // stated it holds (ruling B81 Q3): the levels it acknowledged stand.
    session.fine_sent = session.fine_acked.clone();
    // ★ (B386–B391: the plants' pieces go out again too; the client drops a piece it holds.)
    session.plants_sent.clear();
    // ★ (2026-12-22: what newer statements changed goes out again, each group from its first part.)
    for pass in session.artifact_pass.values_mut() {
        (pass.went, pass.late_next) = ([0; LATE_GROUPS.len()], 0);
    }
    let held = &session.artifact_held;
    let owed: Vec<RealmId> = session
        .artifact_parts_sent
        .keys()
        .filter(|realm| {
            artifacts
                .get(realm)
                .is_none_or(|cache| held.get(realm) != Some(&cache.digest))
        })
        .copied()
        .collect();
    let redrive = &mut session.artifact_redrive;
    redrive.shed_at = None;
    redrive.repass.extend(owed);
    session.artifact_tiles_sent.clear();
    session.artifact_tile_parts.clear();
    // ★ THE FAR LAKE LIST GOES AGAIN (ruling B116 part 2): it leaves in one beat, all its parts at once, and a shed part
    // leaves the client's list unfinished for good; the client keeps the parts it holds and counts a whole list's parts
    // as duplicates.
    session.lakes_sent.clear();
    stats.artifact_redrives += 1;
    tracing::info!(
        client = ?session.client,
        repass = redrive.repass.len(),
        "a send toward the client was shed: its artifacts are served again"
    );
}
