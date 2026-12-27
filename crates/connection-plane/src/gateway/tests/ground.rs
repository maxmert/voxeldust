//! ★ THE GROUND OF SEVERAL PLAYERS (F8-15c and F8-15d, ruling PH83; the step 1 plan's §3.120 item 4 and §3.122,
//! G-GROUND-LANDS).
//!
//! In the story of many computers ([`super::story`]) the computer of the third planet answers for its solved ground, by
//! the rules of a planet's shard ([`GroundComputer`]). So a tile that the gateway drops while the planet's computer
//! counts it as held never comes again, and these gates count what a player lacks in the end.
//!
//! **Example.** A pilot lands on the third planet while another player of the same gateway flies past far away. For
//! some ticks of the landing the pilot's picture does not hold the planet's charter. Before the cure, the other
//! player's view alone named the tiles that the gateway keeps in that beat, and the pilot's hills never came.

use super::story::{BEAT, GROUND_R_M, Line, Story, ship};
use super::*;
use crate::gateway::ground::PLACE_KEPT_HOLDS;
use vd_core::ground_place::GroundTile;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::place::{PlaceName, PlaceRules};
use vd_wire::channels::BulkMsg;
use vd_wire::session_flow::{ArtifactView, BulkAudience, CopyStatement};

const PLANET: RealmId = RealmId::Planet(3);
const SYSTEM: RealmId = RealmId::System(7);
/// The pilot, aboard the hull that lands.
const PILOT: NodeId = NodeId(100_002);
/// A player aboard another hull, far away in the same star system.
const OTHER: NodeId = NodeId(100_000);
/// How many fine records the planet's computer sends in one tick: so few that the ground still comes while the pilot
/// lands.
const RECORDS_A_TICK: usize = 200;

/// The fine levels that a view reads over ground at the head's band, by its own exact call: what a client's pieces
/// need, and not what a place names.
pub(super) fn reads(
    body: &vd_terrain::BodyDefinition,
    view: &ArtifactView,
) -> Vec<(GroundTile, u8)> {
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let levels = [FineLevel::L1, FineLevel::L2].into_iter();
    let named = levels.flat_map(|level| {
        let (dir, radial_m) = (view.dir, view.radial_m);
        let needs = vd_terrain::artifact::fine_needs_of_head(
            level,
            body,
            (0, 0, 0),
            dir,
            radial_m,
            pixel_rad,
        );
        let name = move |((f, tx, ty), need)| ((level.id(), f, tx, ty), need);
        needs.into_iter().map(name)
    });
    named.collect()
}

/// The places that one view names, by what is read of them.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Names {
    rows: Option<PlaceName>,
    ground: Vec<PlaceName>,
    plants: Vec<PlaceName>,
}

/// When the computer heard the last word of a view, and between which two ticks the gateway said it.
#[derive(Clone, Copy, Debug)]
struct Stand {
    heard: u64,
    since: u64,
    said: u64,
}

/// ★ THE COMPUTER OF A SOLVED PLANET, as it answers one gateway for its ground: by the rules of a planet's shard
/// (`vd_sim::stub::{artifact_ship, fine_ship}`).
///
/// - A want that states no view: the head and the pyramid go.
/// - The gateway states its own copy of the ground ([`CopyStatement`]): a view stands between two statements. Another
///   copy than before starts the record of the gateway over.
/// - A view names its places. It is served for one hold after its last word, by either clock, and each record that it
///   reads goes once.
/// - Where a word names a place that the gateway can have let go since the last word that named it, what was sent of
///   that place is forgotten, but for the tiles that another place names which the gateway surely kept.
#[derive(Debug)]
pub(super) struct GroundComputer {
    realm: RealmId,
    digest: [u64; 2],
    pub(super) body: vd_terrain::BodyDefinition,
    pub(super) rules: PlaceRules,
    /// One hold, in ticks.
    hold: u64,
    head_due: bool,
    /// The gateway's newest statement of its copy, and the views that came after it.
    stated: CopyStatement,
    open: Vec<Names>,
    stands: BTreeMap<Names, Stand>,
    /// The views of which everything went.
    done: BTreeSet<Names>,
    lists: BTreeMap<PlaceName, Arc<[GroundTile]>>,
    /// What went: the artifact's own tiles, the finest level of each fine tile, and the plants.
    rows: BTreeSet<GroundTile>,
    ground: BTreeMap<GroundTile, u8>,
    plants: BTreeSet<GroundTile>,
}

impl GroundComputer {
    /// The computer of `realm`, whose client's look is `bag`, for a gateway whose beat is `beat` ticks. The head's band
    /// is flat: nought metres, and the sea there.
    pub(super) fn new(realm: RealmId, digest: [u64; 2], bag: &[u8], beat: u64) -> GroundComputer {
        let body = crate::look::body_of_bag(bag).expect("a planet with a charter");
        let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
        let rules = PlaceRules::of(&body, (0, 0, 0), 1, pixel_rad);
        GroundComputer {
            realm,
            digest,
            body,
            rules: rules.expect("a body with a lattice"),
            hold: 2 * beat + 1,
            head_due: false,
            stated: CopyStatement::default(),
            open: Vec::new(),
            stands: BTreeMap::new(),
            done: BTreeSet::new(),
            lists: BTreeMap::new(),
            rows: BTreeSet::new(),
            ground: BTreeMap::new(),
            plants: BTreeSet::new(),
        }
    }

    /// It starts again, or starts over for another copy of the gateway's: it knows nothing of what went.
    pub(super) fn forgets_all(&mut self) {
        self.stated = CopyStatement::default();
        self.open.clear();
        self.stands.clear();
        self.done.clear();
        self.rows.clear();
        self.ground.clear();
        self.plants.clear();
    }

    /// It hears one word of the gateway in tick `at`.
    pub(super) fn hears(&mut self, at: u64, word: &GatewayToShard) {
        let GatewayToShard::ArtifactWant { view, .. } = word else {
            return;
        };
        let Some(view) = view else {
            self.head_due = true;
            return;
        };
        let Some(stated) = view.statement() else {
            let ground = self.rules.fine(view.dir, view.radial_m, None);
            self.open.push(Names {
                rows: self.rules.base(view.dir, view.radial_m, None),
                plants: self.rules.plants(view.dir, view.radial_m, &ground),
                ground,
            });
            return;
        };
        let (before, views) = (self.stated, std::mem::take(&mut self.open));
        if before.copy != stated.copy {
            self.forgets_all();
        }
        self.stated = stated;
        // (The views before a statement of another copy were said for the copy that is gone.)
        for names in views.into_iter().filter(|_| before.copy == stated.copy) {
            let stand = Stand {
                heard: at,
                since: before.at.0,
                said: stated.at.0,
            };
            self.stands_at(names, stand);
        }
    }

    /// Whether the gateway surely kept the ground of a stand until its newest statement.
    fn is_kept(&self, stand: &Stand) -> bool {
        self.stated.at.0.saturating_sub(stand.since) <= self.stated.kept
    }

    /// Somebody looks from these places. What the gateway can have let go of them goes again.
    fn stands_at(&mut self, names: Names, stand: Stand) {
        let kept = self.stands.iter().filter(|(_, stand)| self.is_kept(stand));
        let (mut ground_held, mut plants_held) = (BTreeSet::new(), BTreeSet::new());
        for (held, _) in kept {
            ground_held.extend(held.ground.iter().copied());
            plants_held.extend(held.plants.iter().copied());
        }
        let left = |names: &[PlaceName], held: &BTreeSet<PlaceName>| -> Vec<PlaceName> {
            let left = names.iter().filter(|name| !held.contains(name));
            left.copied().collect()
        };
        let ground_left = left(&names.ground, &ground_held);
        let plants_left = left(&names.plants, &plants_held);
        if !ground_left.is_empty() | !plants_left.is_empty() {
            for tile in self.only_in(&ground_left, &ground_held) {
                self.ground.remove(&tile);
            }
            for tile in self.only_in(&plants_left, &plants_held) {
                self.plants.remove(&tile);
            }
            self.done.clear();
        }
        self.stands.insert(names, stand);
    }

    /// The tiles of the places `left` that no place of `held` names.
    fn only_in(&mut self, left: &[PlaceName], held: &BTreeSet<PlaceName>) -> BTreeSet<GroundTile> {
        let mut only = BTreeSet::new();
        for name in left {
            only.extend(self.list(*name).iter().copied());
        }
        for name in held {
            for tile in self.list(*name).iter() {
                only.remove(tile);
            }
        }
        only
    }

    /// The tiles of a place.
    fn list(&mut self, name: PlaceName) -> Arc<[GroundTile]> {
        let rules = &self.rules;
        let list = self.lists.entry(name).or_insert_with(|| {
            let tiles = rules.tiles(name).into_iter();
            tiles.map(|(f, tx, ty)| (name.level, f, tx, ty)).collect()
        });
        Arc::clone(list)
    }

    /// What it says in tick `at`, at most `most` parts beside the head's.
    pub(super) fn says(&mut self, at: u64, most: usize) -> Vec<BulkMsg> {
        let realm = self.realm;
        let mut parts = Vec::new();
        if std::mem::take(&mut self.head_due) {
            parts.push(BulkMsg::ArtifactHead {
                realm,
                world_tag: 9,
                version: 2,
                edge: 16,
                digest: self.digest,
                tiles_per_edge: 1,
                levels: 1,
                sea_m: 0,
                coast_parts: 0,
                low_m: 0,
                high_m: 0,
                wind_parts: 0,
                records: false,
            });
            parts.push(BulkMsg::ArtifactPyramid {
                realm,
                level: 1,
                part: 0,
                parts: 1,
                z_m: vec![0; 4],
                water_m: vec![],
            });
        }
        let most = parts.len() + most;
        // A stand is old by either clock: its own, for how long it heard nothing of it, or the gateway's.
        let (stated, hold) = (self.stated, self.hold);
        let mut stands = std::mem::take(&mut self.stands);
        let is_quiet = |stand: &Stand, within: u64| at.saturating_sub(stand.heard) > within;
        stands.retain(|_, stand| self.is_kept(stand) & !is_quiet(stand, stated.kept));
        self.stands = stands;
        let looks = |stand: &Stand| {
            !is_quiet(stand, hold) & (stated.at.0.saturating_sub(stand.said) <= hold)
        };
        let live = self
            .stands
            .iter()
            .filter(|(names, stand)| looks(stand) & !self.done.contains(names));
        let live: Vec<Names> = live.map(|(names, _)| names.clone()).collect();
        for names in live {
            if let Some(name) = names.rows {
                for tile in self.list(name).iter() {
                    if (parts.len() < most) && self.rows.insert(*tile) {
                        parts.push(rows_part(realm, *tile));
                    }
                }
            }
            for name in &names.ground {
                for tile in self.list(*name).iter() {
                    let held = self.ground.get(tile).copied();
                    let held = held.unwrap_or(levels_of(tile.0));
                    for level in (name.need..held).rev().take(most - parts.len()) {
                        self.ground.insert(*tile, level);
                        parts.push(ground_part(realm, *tile, level));
                    }
                }
            }
            for name in &names.plants {
                for tile in self.list(*name).iter() {
                    if (parts.len() < most) && self.plants.insert(*tile) {
                        parts.push(plants_part(realm, *tile));
                    }
                }
            }
            if parts.len() >= most {
                break;
            }
            self.done.insert(names);
        }
        parts
    }
}

/// How many mean levels a tile of the fine level `level` has, its raster among them.
pub(super) fn levels_of(level: u8) -> u8 {
    FineLevel::from_id(level).map_or(0, |level| level.mean_levels() as u8 + 1)
}

/// One of the artifact's own tiles, in one part.
pub(super) fn rows_part(realm: RealmId, (_, face, tx, ty): GroundTile) -> BulkMsg {
    BulkMsg::ArtifactTile {
        realm,
        face,
        tx,
        ty,
        rows: vec![7],
    }
}

/// The record of one mean level of a fine tile, in one part.
pub(super) fn ground_part(realm: RealmId, (level, face, tx, ty): GroundTile, mean: u8) -> BulkMsg {
    BulkMsg::FineTilePart {
        realm,
        level,
        face,
        tx,
        ty,
        part: 0,
        parts: 1,
        bytes: vec![vd_terrain::fine::tile::RANGE_FORM, mean, 1, 0],
    }
}

/// The standing plants of a 16 m tile, in one part.
pub(super) fn plants_part(realm: RealmId, (_, face, tx, ty): GroundTile) -> BulkMsg {
    BulkMsg::PlantsPart {
        realm,
        face,
        tx,
        ty,
        piece: vd_terrain::plants::record::PLANTS_PIECE,
        part: 0,
        parts: 1,
        bytes: vec![1],
    }
}

/// The part as the planet's computer `node` says it to the gateway.
fn from_the_computer(node: NodeId, part: &BulkMsg) -> Inbound {
    let message = ShardToGateway::BulkFor {
        realm_fence: Fence(1),
        audience: BulkAudience::Realm(PLANET),
        bytes: postcard::to_allocvec(part).expect("a part encodes"),
    };
    wire(node, MsgClass::Bulk, &message)
}

/// What may happen beside the pilot, who flies 2 km over the third planet.
#[derive(Clone, Copy, Debug, Default)]
struct Flight {
    /// At this tick the pilot's hull becomes a child of the planet: it lands.
    lands: Option<u64>,
    /// How many ticks later than the planet's computer the star system's one is heard.
    late: u64,
    /// The star system's computer says nothing between these ticks.
    silent: Option<(u64, u64)>,
    /// The pilot's hull stands far away from the planet between these ticks.
    elsewhere: Option<(u64, u64)>,
    /// The planet's computer hears what was sent to it between these ticks at the second one, all at once.
    unheard: Option<(u64, u64)>,
    /// At this tick the other player comes beside the pilot, 200 m away.
    joined: Option<u64>,
    /// Whether the pilot has the gateway alone.
    alone: bool,
    ticks: u64,
}

impl Flight {
    /// A landing at the tick `at`: the star system's computer is heard one tick after the planet's.
    fn landing(at: u64) -> Flight {
        Flight {
            lands: Some(at),
            late: 1,
            ticks: at + 100,
            ..Flight::default()
        }
    }
}

/// Fly `flight` and count what the pilot and the other player lack at its end: of how many tiles that the pilot's view
/// reads, how many never came, and how many of the other player's never came once that player is there.
fn fly(flight: Flight) -> (usize, usize, usize) {
    let (mut story, mut rig) = Story::new(1, Line::Script);
    story.solves(PLANET);
    let node = story.node_of(PLANET);
    let own = planet_look_bag(3, GROUND_R_M, [3, 1]);
    let bag = crate::look::composed_bag(&own, Some(&planet_charter_bag()));
    let mut ground = GroundComputer::new(PLANET, [3, 1], &bag, BEAT);
    story.lags(SYSTEM, flight.late);
    let over = DVec3::new(GROUND_R_M + 2_000.0, 0.0, 0.0);
    let beside = over + DVec3::new(0.0, 200.0, 0.0);
    let (at_m, vel) = story.stands_at(PLANET, 0);
    story.puts(ship(2), 0, SYSTEM, at_m + over, vel);
    let mut sessions = rig.world.resource_mut::<GatewaySessions>();
    let keeps = |client: &NodeId| (*client == PILOT) | ((*client == OTHER) & !flight.alone);
    story.players.retain(|(client, _)| keeps(client));
    sessions.by_client.retain(|client, _| keeps(client));
    sessions
        .by_session
        .retain(|_, session| keeps(&session.client));
    for session in sessions.by_session.values_mut() {
        session.negotiated_minor = vd_wire::version::PROTO_MINOR;
    }
    sessions.announced_shards.insert(node);
    let mut got: BTreeMap<NodeId, BTreeMap<GroundTile, u8>> = BTreeMap::new();
    let mut waiting = Vec::new();
    for at in 1..=flight.ticks {
        if flight.lands == Some(at) {
            story.puts(ship(2), at, PLANET, over, DVec3::new(0.0, 1.0e-3, 0.0));
            story.stand(&mut rig, at, PILOT, ship(2));
        }
        if flight.joined == Some(at) {
            let (at_m, vel) = story.stands_at(PLANET, at);
            story.puts(ship(1), at, SYSTEM, at_m + beside, vel);
        }
        if let Some((from, to)) = flight.silent.filter(|(from, _)| *from == at) {
            assert!(from < to);
            story.stops(SYSTEM, to);
        }
        if let Some((from, to)) = flight.elsewhere.filter(|(a, b)| (*a == at) | (*b == at)) {
            let (at_m, vel) = story.stands_at(PLANET, at);
            let place = if from == at { over * 100.0 } else { over };
            assert!(from < to);
            story.puts(ship(2), at, SYSTEM, at_m + place, vel);
        }
        let said = ground.says(at, RECORDS_A_TICK);
        let said = said.iter().map(|part| from_the_computer(node, part));
        // The directory answers for each computer: the story plays none.
        story.names_the_computers(&mut rig);
        let sent = story.tick_with(&mut rig, at, said.collect());
        let to_it = sent.iter().filter(|(to, ..)| *to == node);
        waiting.extend(to_it.filter_map(|(_, _, bytes)| postcard::from_bytes(bytes).ok()));
        if flight
            .unheard
            .is_none_or(|(from, to)| !(from..to).contains(&at))
        {
            for word in std::mem::take(&mut waiting) {
                ground.hears(at, &word);
            }
        }
        for client in [PILOT, OTHER] {
            for control in decode_controls(&sent, client) {
                let ServerControlMsg::ArtifactPart { bytes } = control else {
                    continue;
                };
                let Ok(BulkMsg::FineTilePart {
                    level,
                    face,
                    tx,
                    ty,
                    bytes,
                    ..
                }) = postcard::from_bytes(&bytes)
                else {
                    continue;
                };
                let label = vd_terrain::fine::tile::range_label(&bytes);
                let (mean, levels) = label.expect("a record states its levels");
                assert_eq!(levels, 1, "a record brings one level");
                let own = got.entry(client).or_default();
                let held = own.entry((level, face, tx, ty)).or_insert(u8::MAX);
                *held = (*held).min(mean);
            }
        }
    }
    let lacks = |client: NodeId, stands_m: DVec3| {
        let radial_m = stands_m.length();
        let view = ArtifactView {
            dir: (stands_m / radial_m).to_array(),
            radial_m,
        };
        let none = BTreeMap::new();
        let own = got.get(&client).unwrap_or(&none);
        let named = reads(&ground.body, &view);
        let lacks = named
            .iter()
            .filter(|(tile, need)| own.get(tile).is_none_or(|held| held > need));
        (named.len(), lacks.count())
    };
    let (named, pilot) = lacks(PILOT, over);
    let other = flight.joined.map_or(0, |_| lacks(OTHER, beside).1);
    (named, pilot, other)
}

/// How many tiles the pilot and the other player lack at the end of each flight.
fn lacking<const N: usize>(flights: [Flight; N]) -> [(usize, usize); N] {
    flights.map(|flight| {
        let (named, pilot, other) = fly(flight);
        assert!(named > 1_000, "the view reads {named} tiles");
        (pilot, other)
    })
}

/// ★ G-GROUND-LANDS, THE LANDING: at each tick of a beat the pilot gets the whole ground under the hull, though the
/// star system's computer is heard one tick after the planet's and another player sees the planet from far away.
#[test]
fn g_ground_lands_a_landing_pilot_gets_the_whole_ground() {
    let flights = [30, 31, 32, 33, 34].map(Flight::landing);
    let lacking = lacking(flights);
    assert_eq!(lacking, [(0, 0); 5], "[G-GROUND-LANDS] never came");
}

/// ★ G-GROUND-LANDS, THE STAR SYSTEM IS SILENT: its computer says nothing for a second from just before the landing, so
/// the pilot's picture has no charter of the planet for some beats. The third flight is the control: nobody else is at
/// the gateway. In the last two flights it is silent for longer than the gateway keeps a tile that no view reads: the
/// pilot's view still reads the ground, by the charter that some client was told.
#[test]
fn g_ground_lands_while_the_star_system_is_silent() {
    let silent = |at: u64, ticks: u64, alone: bool| Flight {
        late: 0,
        silent: Some((at - 2, at - 2 + ticks)),
        alone,
        ticks: at + ticks + 100,
        ..Flight::landing(at)
    };
    let long = (PLACE_KEPT_HOLDS + 1) * (2 * BEAT + 1);
    let lacking = lacking([
        silent(30, 20, false),
        silent(33, 20, false),
        silent(33, 20, true),
        silent(30, long, false),
        silent(33, long, true),
    ]);
    assert_eq!(lacking, [(0, 0); 5], "[G-GROUND-LANDS] never came");
}

/// ★ G-GROUND-LANDS, THE VIEW IS ELSEWHERE FOR ONE BEAT, as where a hull is planted again at its berth: the pilot's
/// hull stands far away at the beat of tick 45 alone. In the second flight the planet's computer hears the words of
/// that beat and of the next one together, so it never counts the pilot's view as gone.
#[test]
fn g_ground_lands_a_view_that_is_elsewhere_for_one_beat_loses_no_ground() {
    let away = |unheard: Option<(u64, u64)>| Flight {
        elsewhere: Some((42, 47)),
        unheard,
        ticks: 150,
        ..Flight::default()
    };
    let lacking = lacking([away(None), away(Some((41, 51)))]);
    assert_eq!(lacking, [(0, 0); 2], "[G-GROUND-LANDS] never came");
}

/// ★ G-GROUND-LANDS, THE SECOND PLAYER: long after the landing another player comes beside the pilot and gets the same
/// ground, from what the gateway kept for the pilot.
#[test]
fn g_ground_lands_a_second_player_over_the_same_ground_gets_it() {
    let after = |at: u64| Flight {
        joined: Some(at + 25),
        ticks: at + 130,
        ..Flight::landing(at)
    };
    let lacking = lacking([after(100), after(101), after(102), after(103), after(104)]);
    assert_eq!(lacking, [(0, 0); 5], "[G-GROUND-LANDS] never came");
}
