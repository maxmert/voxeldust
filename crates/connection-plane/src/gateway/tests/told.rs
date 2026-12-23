//! ★ G-TOLD (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): what a client is told is its picture.
//!
//! The gateway makes a picture's looks again only where something changed, shares each look and each encoded row
//! between the sessions, and says only what the client does not know. So a gate holds the client's side: a model client
//! applies each message of a story ([`super::story`]), and after each tick that tells it something it must hold two
//! things: the looks that the plain making gives, from nothing but what the gateway's windows hold at that moment
//! ([`made`]), and the places that the story's own world had at the picture's tick, which no code of the gateway takes
//! part in: each realm that the world asks for is there ([`due`]), and each realm that is there stands where the world
//! had it ([`stood_round`]).

use super::story::{Line, NEAR, Place, Story, THIRD};
use super::*;
use vd_core::pose::LatticePos;

/// One client's picture, as its messages make it.
#[derive(Debug, Default)]
struct Client {
    /// The realm that the client stands in, in whose frame each row of its picture stands.
    origin: Option<RealmId>,
    epoch: u64,
    looks: BTreeMap<RealmId, Vec<u8>>,
    /// The poses of the newest picture, in the order that they came in.
    poses: Vec<RealmSnap>,
    anchor: Option<StampedPose>,
    frame_id: u64,
}

impl Client {
    /// Apply what one tick sent and give the tick of the poses that came with it. Each message must be one that the
    /// client can use: a delta or a row of the picture's own epoch, and a delta that tells something new.
    fn hear(&mut self, controls: Vec<ServerControlMsg>, poses: Vec<RealmSnapshotDatagram>) -> bool {
        let spoken = !controls.is_empty() | !poses.is_empty();
        for control in controls {
            match control {
                ServerControlMsg::RealmRegistry {
                    origin,
                    origin_epoch,
                    rows,
                } => {
                    assert!(origin_epoch >= self.epoch, "an epoch never goes back");
                    (self.origin, self.epoch) = (Some(origin), origin_epoch);
                    self.looks = rows.into_iter().map(|row| (row.realm, row.bag)).collect();
                }
                ServerControlMsg::RealmSceneDelta {
                    origin_epoch,
                    added,
                    removed,
                    ..
                } => {
                    assert_eq!(
                        origin_epoch, self.epoch,
                        "a delta of the picture's own epoch"
                    );
                    for realm in removed {
                        let known = self.looks.remove(&realm);
                        assert!(known.is_some(), "{realm:?} leaves a picture that held it");
                    }
                    for row in added {
                        let before = self.looks.insert(row.realm, row.bag.clone());
                        assert_ne!(before, Some(row.bag), "a delta tells something new");
                    }
                }
                _ => {}
            }
        }
        for part in poses {
            assert_eq!(
                part.origin_epoch, self.epoch,
                "poses of the picture's epoch"
            );
            if part.frame_id != self.frame_id {
                assert_eq!(part.frame_id, self.frame_id + 1, "no frame is skipped");
                (self.frame_id, self.anchor) = (part.frame_id, part.sky_anchor);
                self.poses.clear();
            }
            assert_eq!(
                part.sky_anchor, self.anchor,
                "each part states the one anchor"
            );
            self.poses.extend(part.realms);
        }
        spoken
    }
}

/// The realms that one picture draws another way than the other one, each with the size of its two looks.
fn unlike(
    a: &BTreeMap<RealmId, Vec<u8>>,
    b: &BTreeMap<RealmId, Vec<u8>>,
) -> Vec<(RealmId, Option<usize>, Option<usize>)> {
    let all: BTreeSet<RealmId> = a.keys().chain(b.keys()).copied().collect();
    let other = all.into_iter().filter(|realm| a.get(realm) != b.get(realm));
    other
        .map(|realm| {
            (
                realm,
                a.get(&realm).map(Vec::len),
                b.get(&realm).map(Vec::len),
            )
        })
        .collect()
}

/// The world of one tick, as the story had it.
type World = BTreeMap<RealmId, Place>;

/// The way up from a player's realm, as the world had it at one tick: that realm and each one above it, up to the first
/// one whose level of that tick the gateway does not hold. Each with the place of the player's realm in its frame, in
/// metres, and the window that holds the level.
type Way<'a> = BTreeMap<RealmId, (DVec3, &'a GatewayWindow)>;

/// The way up from `origin` at tick `t`.
fn way_up<'a>(world: &World, rig: &'a Rig, origin: RealmId, t: u64) -> Way<'a> {
    let sessions = rig.world.resource::<GatewaySessions>();
    let up = std::iter::successors(Some(origin), |realm| world[realm].parent);
    let mut way = Way::new();
    let (mut own_m, mut scope) = (DVec3::ZERO, WindowScope::Occupants);
    for author in up {
        let held = sessions.windows.all().map(|(_, held)| held);
        let level = held
            .filter(|held| (held.author() == author) & (held.scope() == scope))
            .find(|held| held.ingest.level_at(UniverseTick(t)).is_some());
        let Some(window) = level else { break };
        way.insert(author, (own_m, window));
        (own_m, scope) = (own_m + world[&author].here(t), WindowScope::Child(author));
    }
    way
}

/// ★ WHAT THE WORLD ITSELF ASKS FOR in a picture of tick `t`: each realm that was at that tick a child of a realm of
/// `way`, with its place round the player's realm in metres. A child that stands still and that the verdict leaves out
/// is not asked for.
fn due(world: &World, way: &Way<'_>, origin: RealmId, t: u64) -> BTreeMap<RealmId, DVec3> {
    let mut asked = BTreeMap::new();
    for (author, (own_m, window)) in way {
        let named = window.ingest.members();
        let named = |realm: &RealmId| named.is_empty() | named.contains(realm);
        for (realm, place) in world.iter().filter(|(_, p)| p.parent == Some(*author)) {
            if place.moves | named(realm) {
                asked.insert(*realm, place.here(t) - *own_m);
            }
        }
    }
    asked.remove(&origin);
    asked
}

/// ★ WHERE `realm` STOOD round the player's realm at tick `t`, in metres, whoever told the gateway of it: up from
/// `realm` to the first realm of `way`. None for a realm under none of them: the gateway holds its last picture of it
/// while the way up is made again.
fn stood_round(world: &World, way: &Way<'_>, realm: RealmId, t: u64) -> Option<DVec3> {
    let mut at_m = DVec3::ZERO;
    for realm in std::iter::successors(Some(realm), |realm| world[realm].parent) {
        if let Some((own_m, _)) = way.get(&realm) {
            return Some(at_m - *own_m);
        }
        at_m += world[&realm].here(t);
    }
    None
}

/// The realms of `asked` that `drawn` lacks, or draws at another place: each with how far off it stands, in metres.
fn misplaced(asked: &BTreeMap<RealmId, DVec3>, drawn: &[RealmSnap]) -> Vec<(RealmId, Option<f64>)> {
    let off = asked.iter().map(|(realm, at_m)| {
        let row = drawn.iter().find(|row| row.realm == *realm);
        let here = row.map(|row| {
            let tier = row.pose.frame.tier();
            row.pose.pos.delta_m(LatticePos::ORIGIN, tier)
        });
        (
            *realm,
            here.map(|here| (here - *at_m).length()),
            at_m.length(),
        )
    });
    // A number of 64 bits keeps a place to some parts in 10^16 of its distance.
    let wrong =
        off.filter(|(_, off_m, far_m)| off_m.is_none_or(|off_m| off_m > 1.0e-3 + 1.0e-12 * far_m));
    wrong.map(|(realm, off_m, _)| (realm, off_m)).collect()
}

/// The naive shelf of one client: each realm's last look with the tick that it was seen at, and the newest tick of any
/// picture.
#[derive(Debug, Default)]
struct Shelf {
    looks: BTreeMap<RealmId, (Vec<u8>, u64)>,
    now: u64,
}

/// The picture of `client` made from nothing but what the windows hold now ([`window::scene_bag`]), with the looks that
/// no window states kept for one hold: the realm in whose frame it stands, its looks, its drawn rows and the anchor of
/// its sky.
fn made(
    rig: &Rig,
    client: NodeId,
    shelf: &mut Shelf,
) -> (
    RealmId,
    BTreeMap<RealmId, Vec<u8>>,
    Vec<RealmSnap>,
    Option<StampedPose>,
) {
    let hold = window_tuning(rig.world.resource::<GatewayConfig>()).hold_ttl_ticks;
    let sessions = rig.world.resource::<GatewaySessions>();
    let session = &sessions.by_session[&sessions.by_client[&client]];
    let scene = &session.shadow;
    let origin = scene.origin.expect("a client that hears a picture has one");
    let rows: Vec<window::CatalogRow> = sessions
        .windows
        .all()
        .map(|(id, held)| window::CatalogRow {
            window: id,
            scope: held.scope(),
            author: held.author(),
            confirmed: held.ingest.confirmed(),
        })
        .collect();
    let chain = window::derive_chain(origin, &window::Catalog::of(&rows));
    let authors: Vec<RealmId> = chain.hops.iter().map(|hop| hop.author).collect();
    let ingests: Vec<&window::WindowIngest> = chain
        .hops
        .iter()
        .map(|hop| &sessions.windows[&hop.window].ingest)
        .collect();
    // The first level of a login can come before the first fold; it holds the realm that the player stands in alone.
    shelf.now = shelf.now.max(scene.last_t.map_or(0, |t| t.0));
    let drawn: Vec<RealmSnap> = scene
        .drawn_rows()
        .map(|row| RealmSnap {
            realm: row.realm,
            frame: row.frame,
            pose: row.pose,
        })
        .collect();
    let realms = std::iter::once(origin).chain(drawn.iter().map(|row| row.realm));
    let mut looks = BTreeMap::new();
    for realm in realms {
        let mut bag = window::scene_bag(realm, &authors, &ingests);
        if bag.is_empty() {
            let kept = shelf.looks.get(&realm);
            let kept = kept.filter(|(_, seen)| seen + hold >= shelf.now);
            bag = kept.map_or_else(Vec::new, |(bag, _)| bag.clone());
        } else {
            shelf.looks.insert(realm, (bag.clone(), shelf.now));
        }
        looks.insert(realm, bag);
    }
    (origin, looks, drawn, scene.sky_anchor())
}

/// The clients of a story as their messages make them, and how much a gate held against the world with them.
#[derive(Default)]
struct Audience {
    models: BTreeMap<NodeId, (Client, Shelf)>,
    /// The places that the world asked for.
    places: usize,
    /// How many of them were places at a tick that the newest words of the story had left behind.
    older: usize,
    /// The places that the gateway drew without a level that names the realm: a relay told it.
    relayed: usize,
}

impl Audience {
    /// Hold each client of `story` against its picture after tick `at`, in which the gateway sent `sent`.
    fn hear(&mut self, story: &Story, rig: &Rig, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        for (client, _) in &story.players {
            let (model, shelf) = self.models.entry(*client).or_default();
            let poses = composed_datagrams(sent, *client);
            let t = poses.first().map(|part| part.universe_tick.0);
            if !model.hear(decode_controls(sent, *client), poses) {
                continue;
            }
            let (origin, looks, rows, anchor) = made(rig, *client, shelf);
            assert_eq!(
                model.origin,
                Some(origin),
                "[G-TOLD] tick {at}, {client:?}: the realm that the client stands in"
            );
            assert_eq!(
                unlike(&model.looks, &looks),
                [],
                "[G-TOLD] tick {at}, {client:?}: the client's looks and the made ones"
            );
            let Some(t) = t else { continue };
            let world = story.stood(t);
            let way = way_up(world, rig, origin, t);
            let asked = due(world, &way, origin, t);
            assert_eq!(
                misplaced(&asked, &model.poses),
                [],
                "[G-TOLD] tick {at}, {client:?}: what the world of tick {t} asks for and the picture"
            );
            let drawn = model.poses.iter().map(|row| row.realm);
            let drawn = drawn.filter_map(|r| Some((r, stood_round(world, &way, r, t)?)));
            let drawn: BTreeMap<RealmId, DVec3> = drawn.collect();
            assert_eq!(
                misplaced(&drawn, &model.poses),
                [],
                "[G-TOLD] tick {at}, {client:?}: the picture and the world of tick {t}"
            );
            self.places += asked.len();
            self.older += asked.len() * usize::from(t < at);
            let told_by_a_relay = drawn.keys().filter(|realm| !asked.contains_key(realm));
            self.relayed += told_by_a_relay.count();
            assert_eq!(
                model.poses, rows,
                "[G-TOLD] tick {at}, {client:?}: the poses"
            );
            assert_eq!(
                model.anchor, anchor,
                "[G-TOLD] tick {at}, {client:?}: the sky"
            );
        }
    }
}

/// What a run of [`hold_each_client`] read.
struct Held {
    stats: GatewayStats,
    /// How often a computer said its still rows.
    rosters: u64,
    audience: Audience,
}

/// Run a story of the draw `seed` on `line` and hold each client against its picture at each tick.
fn hold_each_client(seed: u64, line: Line) -> Held {
    let (mut story, mut rig) = Story::new(seed, line);
    let mut audience = Audience::default();
    for at in 1..=400 {
        let sent = story.tick(&mut rig, at);
        audience.hear(&story, &rig, at, &sent);
    }
    Held {
        stats: rig.stats(),
        rosters: story.rosters,
        audience,
    }
}

/// The draws of the stories.
const DRAWS: [u64; 3] = [
    0x9e37_79b9_7f4a_7c15,
    0x3c6e_f372_fe94_f82a,
    0xdaa6_6d2c_7ddf_743f,
];

/// ★ G-TOLD ON A LATE LINE (F8-15c's review): each computer is heard at its own delay, so a picture stands at a tick
/// that the newest words of some windows have left behind, and hulls park and fly off meanwhile. PREDICTED: PASSES; it
/// FAILS where a level of the past loses a child that its author took off the still rows since, or holds a still child
/// in its newest level alone.
#[test]
fn g_told_a_client_holds_its_picture_on_a_late_line() {
    let held = DRAWS.map(|draw| hold_each_client(draw, Line::Late));
    let all = |count: fn(&Audience) -> usize| -> usize {
        held.iter().map(|held| count(&held.audience)).sum()
    };
    let floors = [
        ("places", all(|heard| heard.places), 100_000),
        ("places of an older tick", all(|heard| heard.older), 20_000),
        ("relayed places", all(|heard| heard.relayed), 20_000),
    ];
    for (what, count, floor) in floors {
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let divergence: u64 = held.iter().map(|h| h.stats.window_fold_divergence).sum();
    assert_eq!(divergence, 0);
}

/// ★ G-TOLD ON A CALM LINE: looks, charters and verdicts change, hulls park, fly off and cross, a walker boards a hull.
/// The two players of one hull share each fold. PREDICTED: PASSES; it FAILS with a picture that is not made again at a
/// changed look or charter.
#[test]
fn g_told_a_client_holds_its_picture_on_a_calm_line() {
    let held = hold_each_client(DRAWS[0], Line::Calm);
    let (stats, rosters) = (held.stats, held.rosters);
    assert_eq!(stats.window_fold_divergence, 0);
    assert_eq!(
        held.audience.older, 0,
        "[G-TOLD] on a calm line a picture stands at the newest tick"
    );
    // The story is no empty one: each count is of a thing that the gate reads.
    let floors = [
        ("levels", stats.scene_levels_sent, 20),
        ("deltas", stats.scene_deltas_sent, 200),
        ("shared folds", stats.window_fold_hits, 300),
        ("relayed rows", stats.window_relay_rows_composed, 5_000),
        ("carried looks", stats.window_looks_carried, 50),
    ];
    for (what, count, floor) in floors {
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    // A keep-alive states the still rows that the gateway holds, so a computer says them again only where they changed.
    let bound = stats.window_open_sent + 400;
    assert!(
        rosters <= bound,
        "[G-TOLD] the still rows were said {rosters} times, {bound} at most"
    );
}

/// ★ G-TOLD, A NEWCOMER BESIDE A HELD PART (F8-15c's review): the star system's computer stops, so the walker on the
/// third planet keeps its last picture of the star system while the planet's own part moves on. Then a second player
/// logs in on that planet. Both read one fold, and the newcomer holds nothing beside it: each one is told its own rows.
/// PREDICTED: PASSES; it FAILS where the rows that one session encoded with its held part go to the other one.
#[test]
fn g_told_a_newcomer_beside_a_held_part_is_told_its_own_picture() {
    let (mut story, mut rig) = Story::new(DRAWS[0], Line::Script);
    let mut audience = Audience::default();
    let mut run = |story: &mut Story, rig: &mut Rig, ticks: std::ops::RangeInclusive<u64>| {
        let held = rig.stats().window_compose_hold_ticks;
        for at in ticks {
            let sent = story.tick(rig, at);
            audience.hear(story, rig, at, &sent);
        }
        rig.stats().window_compose_hold_ticks - held
    };
    assert_eq!(run(&mut story, &mut rig, 1..=29), 0);
    story.stops(NEAR, 70);
    // The picture stands at the star system's last tick as long as the planet's ring holds that tick; then the star
    // system's part is held for one hold.
    let ring = window_tuning(rig.world.resource::<GatewayConfig>()).ring_span_ticks;
    assert!(run(&mut story, &mut rig, 30..=31 + ring) > 0);
    story.logs_in(&mut rig, 32 + ring, NodeId(100_050), THIRD);
    assert!(run(&mut story, &mut rig, 32 + ring..=90) > 0);
}

/// ★ G-TOLD ON A BAD LINE: frames are lost, late and cut in two, computers stop, so a part of a picture is held while
/// the rest moves on. PREDICTED: PASSES.
#[test]
fn g_told_a_client_holds_its_picture_on_a_bad_line() {
    let held = DRAWS.map(|draw| hold_each_client(draw, Line::Bad).stats);
    let all = |count: fn(&GatewayStats) -> u64| -> u64 { held.iter().map(count).sum() };
    assert_eq!(all(|stats| stats.window_fold_divergence), 0);
    let floors = [
        (
            "held strata",
            all(|stats| stats.window_compose_hold_ticks),
            100,
        ),
        ("dead hops", all(|stats| stats.window_hop_dead), 3),
        (
            "carried looks",
            all(|stats| stats.window_looks_carried),
            600,
        ),
        ("pruned looks", all(|stats| stats.window_looks_pruned), 60),
        ("frames in parts", all(|stats| stats.window_parts_held), 300),
    ];
    for (what, count, floor) in floors {
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
}
