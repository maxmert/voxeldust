//! ★ THE GROUND OF SEVERAL PLAYERS (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4, G-GROUND-LANDS).
//!
//! In the story of many computers ([`super::story`]) the computer of the third planet answers for its solved ground, by
//! the rules of a planet's shard (`vd_sim::stub::{artifact_ship, fine_ship}`): a want that states no view starts its
//! record of the gateway over, each view names its tiles by the terrain crate's own call, a tile goes once while a view
//! reads it, and a view counts for one hold after its last word. So a tile that the gateway drops while a view still
//! reads it never comes again, and these gates count what a player lacks in the end.
//!
//! **Example.** A pilot lands on the third planet while another player of the same gateway flies past far away. For
//! some ticks of the landing the pilot's picture does not hold the planet's charter. Before the cure, the other
//! player's view alone named the tiles that the gateway keeps in that beat, and the pilot's hills never came.

use super::story::{BEAT, GROUND_R_M, Line, Story, ship};
use super::*;
use crate::gateway::artifact::{FINE_KEPT_HOLDS, FineTile};
use vd_terrain::fine::level::FineLevel;
use vd_wire::channels::BulkMsg;
use vd_wire::session_flow::{ArtifactView, BulkAudience};

const PLANET: RealmId = RealmId::Planet(3);
const SYSTEM: RealmId = RealmId::System(7);
/// The pilot, aboard the hull that lands.
const PILOT: NodeId = NodeId(100_002);
/// A player aboard another hull, far away in the same star system.
const OTHER: NodeId = NodeId(100_000);
/// How many fine records the planet's computer sends in one tick: so few that the ground still comes while the pilot
/// lands.
const RECORDS_A_TICK: usize = 200;

/// The fine levels that a view reads, by the one call of the shard and the gateway.
fn reads(body: &vd_terrain::BodyDefinition, view: &ArtifactView) -> Vec<(FineTile, u8)> {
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

/// The computer of the third planet, as it answers for its ground.
struct GroundComputer {
    node: NodeId,
    digest: [u64; 2],
    body: vd_terrain::BodyDefinition,
    head_due: bool,
    /// The views of the last tick that brought any, and that tick.
    views: Vec<ArtifactView>,
    views_at: u64,
    named: Vec<(FineTile, u8)>,
    sent: BTreeMap<FineTile, u8>,
}

impl GroundComputer {
    fn new(story: &mut Story) -> GroundComputer {
        story.solves(PLANET);
        let node = story.node_of(PLANET);
        let digest = [3, 1];
        let own = planet_look_bag(3, GROUND_R_M, digest);
        let bag = crate::look::composed_bag(&own, Some(&planet_charter_bag()));
        GroundComputer {
            node,
            digest,
            body: crate::look::body_of_bag(&bag).expect("a planet with a charter"),
            head_due: false,
            views: Vec::new(),
            views_at: 0,
            named: Vec::new(),
            sent: BTreeMap::new(),
        }
    }

    /// Hear what the gateway sent in tick `at`.
    fn hear(&mut self, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        for (_, _, bytes) in sent.iter().filter(|(to, ..)| *to == self.node) {
            let Ok(GatewayToShard::ArtifactWant { view, .. }) = postcard::from_bytes(bytes) else {
                continue;
            };
            let Some(view) = view else {
                self.head_due = true;
                self.views.clear();
                self.named.clear();
                self.sent.clear();
                continue;
            };
            if self.views_at != at {
                self.views.clear();
                self.named.clear();
            }
            self.views_at = at;
            self.views.push(view);
        }
    }

    /// What the computer answers in tick `at`.
    fn say(&mut self, at: u64) -> Vec<Inbound> {
        let mut parts = Vec::new();
        if std::mem::take(&mut self.head_due) {
            parts.push(BulkMsg::ArtifactHead {
                realm: PLANET,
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
                realm: PLANET,
                level: 1,
                part: 0,
                parts: 1,
                z_m: vec![0; 4],
                water_m: vec![],
            });
        }
        if at > self.views_at + 2 * BEAT + 1 {
            // Nobody looks any more: the record goes.
            self.views.clear();
            self.named.clear();
            self.sent.clear();
        }
        if self.named.is_empty() {
            let mut finest: BTreeMap<FineTile, u8> = BTreeMap::new();
            let all = self.views.iter().flat_map(|view| reads(&self.body, view));
            self.named = super::super::artifact::merge_needs(all);
            finest.extend(self.named.iter().copied());
            self.sent.retain(|tile, _| finest.contains_key(tile));
        }
        for (tile, need) in &self.named {
            let level = FineLevel::from_id(tile.0).expect("a level of this build");
            let none = level.mean_levels() as u8 + 1;
            let held = self.sent.get(tile).copied().unwrap_or(none);
            for lo in (*need..held).rev() {
                if parts.len() >= RECORDS_A_TICK {
                    break;
                }
                self.sent.insert(*tile, lo);
                parts.push(BulkMsg::FineTilePart {
                    realm: PLANET,
                    level: tile.0,
                    face: tile.1,
                    tx: tile.2,
                    ty: tile.3,
                    part: 0,
                    parts: 1,
                    bytes: vec![vd_terrain::fine::tile::RANGE_FORM, lo, 1, 0],
                });
            }
        }
        let said = parts.iter().map(|part| {
            let message = ShardToGateway::BulkFor {
                realm_fence: Fence(1),
                audience: BulkAudience::Realm(PLANET),
                bytes: postcard::to_allocvec(part).expect("a part encodes"),
            };
            wire(self.node, MsgClass::Bulk, &message)
        });
        said.collect()
    }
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
    let mut ground = GroundComputer::new(&mut story);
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
    sessions.announced_shards.insert(ground.node);
    let mut got: BTreeMap<NodeId, BTreeMap<FineTile, u8>> = BTreeMap::new();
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
        let said = ground.say(at);
        // The directory answers for each computer: the story plays none.
        story.names_the_computers(&mut rig);
        let sent = story.tick_with(&mut rig, at, said);
        waiting.extend(sent.iter().cloned());
        if flight
            .unheard
            .is_none_or(|(from, to)| !(from..to).contains(&at))
        {
            ground.hear(at, &std::mem::take(&mut waiting));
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
                let own = got.entry(client).or_default();
                let held = own.entry((level, face, tx, ty)).or_insert(u8::MAX);
                *held = (*held).min(bytes[1]);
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
    let long = (FINE_KEPT_HOLDS + 1) * (2 * BEAT + 1);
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
