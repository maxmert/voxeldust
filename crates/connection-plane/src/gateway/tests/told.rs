//! ★ G-TOLD (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): what a client is told is its picture.
//!
//! The gateway makes a picture's looks again only where something changed, shares each look and each encoded row
//! between the sessions, and says only what the client does not know. So a gate holds the client's side: a model client
//! applies each message of a story ([`super::story`]), and after each tick that tells it something it must hold two
//! things: the looks that the plain making gives, from nothing but what the gateway's windows hold at that moment
//! ([`made`]), and the places that the story's own world had at the picture's tick, which no code of the gateway takes
//! part in: each realm that the world asks for is there ([`due`]), and each realm that is there stands where the world
//! had it, also in a part of the picture that is held ([`stood_round`]).

use super::story::{BEAT, Line, NEAR, OUTAGE, Place, STAR_SYSTEMS, Story, THIRD};
use super::*;
use vd_core::pose::LatticePos;

/// A realm as a client is told it: the realm that it stands in, and its look.
type Told = (Option<RealmId>, Vec<u8>);

/// One client's picture, as its messages make it.
#[derive(Debug, Default)]
struct Client {
    /// The realm that the client stands in, in whose frame each row of its picture stands.
    origin: Option<RealmId>,
    epoch: u64,
    told: BTreeMap<RealmId, Told>,
    /// ★ Each realm that the client keeps something of, its track and its ground: from its first word on, until a delta
    /// says that it left. With the picture since when the picture lacks it (F8-15e part (b)).
    kept: BTreeMap<RealmId, Option<u64>>,
    /// Whether the last tick that spoke told a whole level.
    levelled: bool,
    /// For how many ticks the client heard nothing.
    silent: u64,
    /// For how many ticks in a row whole levels came and named no realm that is to leave.
    owes: u64,
    /// Whether the picture held each star system once.
    is_whole: bool,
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
        self.levelled = false;
        for control in controls {
            match control {
                ServerControlMsg::RealmRegistry {
                    origin,
                    origin_epoch,
                    rows,
                } => {
                    assert!(origin_epoch >= self.epoch, "an epoch never goes back");
                    (self.origin, self.epoch) = (Some(origin), origin_epoch);
                    let told = rows.into_iter();
                    self.told = told.map(|row| (row.realm, (row.parent, row.bag))).collect();
                    self.levelled = true;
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
                        let kept = self.kept.remove(&realm);
                        assert!(kept.is_some(), "{realm:?} leaves a client that keeps it");
                        self.told.remove(&realm);
                    }
                    for row in added {
                        let told = (row.parent, row.bag);
                        let before = self.told.insert(row.realm, told.clone());
                        assert_ne!(before, Some(told), "a delta tells something new");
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
        let there = self.told.keys().map(|realm| (*realm, None));
        self.kept.extend(there);
        spoken
    }

    /// The realms that the client still keeps and that its picture, now the `now`-th one, lacks for longer than `hold`
    /// pictures.
    fn kept_too_long(&mut self, now: u64, hold: u64) -> Vec<RealmId> {
        let told = &self.told;
        let out = self
            .kept
            .iter_mut()
            .filter(|(realm, _)| !told.contains_key(realm));
        out.filter_map(|(realm, since)| {
            let since = *since.get_or_insert(now);
            (since + hold < now).then_some(*realm)
        })
        .collect()
    }
}

/// The realm that a told one stands in, and the size of its look.
type Shape = (Option<RealmId>, usize);

/// The realms that one picture tells another way than the other one, each with its two shapes.
fn unlike(
    a: &BTreeMap<RealmId, Told>,
    b: &BTreeMap<RealmId, Told>,
) -> Vec<(RealmId, [Option<Shape>; 2])> {
    let all: BTreeSet<RealmId> = a.keys().chain(b.keys()).copied().collect();
    let other = all.into_iter().filter(|realm| a.get(realm) != b.get(realm));
    let shape = |told: Option<&Told>| told.map(|(parent, bag)| (*parent, bag.len()));
    let both = other.map(|realm| (realm, [a.get(&realm), b.get(&realm)].map(shape)));
    both.collect()
}

/// The world of one tick, as the story had it.
type World = BTreeMap<RealmId, Place>;

/// The way up from a player's realm, as the world had it at one tick: that realm and each one above it, up to the first
/// one whose level of that tick the gateway does not hold, or whose still children it did not hear yet. Each with the
/// place of the player's realm in its frame, in metres, and the window that holds the level.
type Way = BTreeMap<RealmId, (DVec3, WindowId)>;

/// The way up from `origin` at tick `t`.
fn way_up(story: &Story, rig: &Rig, origin: RealmId, t: u64) -> Way {
    let (world, sessions) = (story.stood(t), rig.world.resource::<GatewaySessions>());
    let up = std::iter::successors(Some(origin), |realm| world[realm].parent);
    let mut way = Way::new();
    let (mut own_m, mut scope) = (DVec3::ZERO, WindowScope::Occupants);
    for author in up {
        let level = sessions
            .windows
            .all()
            .filter(|(id, _)| story.is_served(*id))
            .filter(|(_, held)| (held.author() == author) & (held.scope() == scope))
            .find(|(_, held)| held.ingest.level_at(UniverseTick(t)).is_some());
        let Some((window, _)) = level else { break };
        way.insert(author, (own_m, window));
        (own_m, scope) = (own_m + world[&author].here(t), WindowScope::Child(author));
    }
    way
}

/// ★ WHAT THE WORLD ITSELF ASKS FOR in a picture of tick `t`: each realm that was at that tick a child of a realm of
/// `way`, with its place round the player's realm in metres. A child that stands still and that the author's list leaves
/// out, as the gateway heard it, is not asked for.
fn due(story: &Story, way: &Way, origin: RealmId, t: u64) -> BTreeMap<RealmId, (DVec3, f64)> {
    let mut asked = BTreeMap::new();
    for (author, (own_m, window)) in way {
        let children = story.stood(t).iter();
        for (realm, place) in children.filter(|(_, p)| p.parent == Some(*author)) {
            if place.moves | story.names(*window, *realm) {
                asked.insert(*realm, (place.here(t) - *own_m, 0.0));
            }
        }
    }
    asked.remove(&origin);
    asked
}

/// ★ WHERE `realm` STOOD round the player's realm `origin` at tick `t`, in metres, whoever told the gateway of it, and how
/// exact that is: both are counted up to the first realm that holds the two.
///
/// ★ A PART THAT IS HELD STANDS THERE TOO (F8-15e part (i), the second reader's finding: such a part was held against
/// nothing): the gateway moves it on, and everything in a story flies straight on. None for a hull that parked or flew off
/// and that `way` does not tell: the gateway cannot know of it.
fn stood_round(
    world: &World,
    way: &Way,
    origin: RealmId,
    realm: RealmId,
    t: u64,
) -> Option<(DVec3, f64)> {
    let up = |from: RealmId| {
        let mut at_m = DVec3::ZERO;
        std::iter::successors(Some(from), |realm| world[realm].parent).map(move |realm| {
            let here = (realm, at_m);
            at_m += world[&realm].here(t);
            here
        })
    };
    let own: BTreeMap<RealmId, DVec3> = up(origin).collect();
    let mut told = false;
    for (round, at_m) in up(realm) {
        told |= way.contains_key(&round);
        if let Some(own_m) = own.get(&round) {
            let exact_m = 8.0 * f64::EPSILON * at_m.length().max(own_m.length());
            return (told | !world[&realm].turned).then_some((at_m - *own_m, exact_m));
        }
    }
    None
}

/// The realms of `asked` that `drawn` lacks, or draws at another place: each with how far off it stands, in metres.
fn misplaced(
    asked: &BTreeMap<RealmId, (DVec3, f64)>,
    drawn: &[RealmSnap],
) -> Vec<(RealmId, Option<f64>)> {
    let off = asked.iter().map(|(realm, (at_m, exact_m))| {
        let row = drawn.iter().find(|row| row.realm == *realm);
        let here = row.map(|row| {
            let tier = row.pose.frame.tier();
            row.pose.pos.delta_m(LatticePos::ORIGIN, tier)
        });
        // A number of 64 bits keeps a place to some parts in 10^16 of its distance.
        let within_m = 1.0e-3 + 1.0e-12 * at_m.length() + exact_m;
        (*realm, here.map(|here| (here - *at_m).length()), within_m)
    });
    let wrong = off.filter(|(_, off_m, within_m)| off_m.is_none_or(|off_m| off_m > *within_m));
    wrong.map(|(realm, off_m, _)| (realm, off_m)).collect()
}

/// The naive shelf of one client: each realm's last look with the picture that it was seen in, how many pictures there
/// were, and the tick of the last one. (★ CORRECTED by F8-15e part (i): it counted the ticks before.) And the charter that
/// was stated last of each realm that the client keeps: a window that opens anew says the looks before the charters.
#[derive(Debug, Default)]
struct Shelf {
    looks: BTreeMap<RealmId, (Vec<u8>, u64)>,
    charters: BTreeMap<RealmId, Vec<u8>>,
    now: u64,
    at: u64,
}

/// The picture of `client` made from nothing but what the windows hold now ([`window::scene_bag`]), with the looks that
/// no window states kept for one hold: the realm in whose frame it stands, each realm as it is told, its drawn rows and
/// the anchor of its sky.
fn made(
    rig: &Rig,
    client: NodeId,
    shelf: &mut Shelf,
) -> (
    RealmId,
    BTreeMap<RealmId, Told>,
    Vec<RealmSnap>,
    Option<StampedPose>,
) {
    let tuning = window_tuning(rig.world.resource::<GatewayConfig>());
    let hold = tuning.hold_ttl_ticks;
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
            confirmed: held.ingest.confirmed(&tuning),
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
    let at = scene.last_t.map_or(0, |t| t.0);
    (shelf.now, shelf.at) = (shelf.now + u64::from(shelf.at != at), at);
    let drawn: Vec<RealmSnap> = scene
        .drawn_rows()
        .map(|row| RealmSnap {
            realm: row.realm,
            frame: row.frame,
            pose: row.pose,
        })
        .collect();
    // (The realm round the player's own one comes from the scene, as its rows do: an old picture can wait for a new one.)
    let here = (origin, scene.chain_authors.get(1).copied());
    let rows = scene.drawn_rows().map(|row| (row.realm, row.parent));
    let mut told = BTreeMap::new();
    for (realm, parent) in std::iter::once(here).chain(rows) {
        if let Some(stated) = ingests.iter().find_map(|held| held.charter_of(realm)) {
            shelf.charters.insert(realm, stated.to_vec());
        }
        let mut bag = window::scene_bag(realm, &authors, &ingests);
        if bag.is_empty() {
            let kept = shelf.looks.get(&realm);
            let kept = kept.filter(|(_, seen)| seen + hold >= shelf.now);
            bag = kept.map_or_else(Vec::new, |(bag, _)| bag.clone());
        } else {
            let charter = shelf.charters.get(&realm).map(Vec::as_slice);
            bag = crate::look::composed_bag(&bag, charter);
            shelf.looks.insert(realm, (bag.clone(), shelf.now));
        }
        told.insert(realm, (parent, bag));
    }
    (origin, told, drawn, scene.sky_anchor())
}

/// The clients of a story as their messages make them, and how much a gate held against the world with them.
#[derive(Default)]
struct Audience {
    models: BTreeMap<NodeId, (Client, Shelf)>,
    /// The places that the world asked for.
    places: usize,
    /// How many of them were places at a tick that the newest words of the story had left behind.
    older: usize,
    /// The places that the gateway drew without a level that names the realm: a relay told it, or it is held.
    relayed: usize,
    /// The most ticks for which a client heard nothing.
    silence: u64,
    /// The most ticks in a row in which whole levels came and named no realm that was to leave.
    owed: u64,
}

impl Audience {
    /// Hold each client of `story` against its picture after tick `at`, in which the gateway sent `sent`.
    fn hear(&mut self, story: &Story, rig: &Rig, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        let hold = window_tuning(rig.world.resource::<GatewayConfig>()).hold_ttl_ticks;
        for (client, realm) in &story.players {
            let (model, shelf) = self.models.entry(*client).or_default();
            let poses = composed_datagrams(sent, *client);
            let t = poses.first().map(|part| part.universe_tick.0);
            let spoken = model.hear(decode_controls(sent, *client), poses);
            assert!(
                !(spoken & story.pauses(*client, at)),
                "[G-TOLD] tick {at}, {client:?}: a player whose session pauses is told nothing"
            );
            // ★ NO STAR SYSTEM GOES OUT (F8-15e part (h), a review's finding), whoever crosses and however late a word is,
            // and however long everybody paused (part (i)). Where a computer round the player hangs, its part of the picture
            // goes after a hold.
            let pauses = story.line() == Line::Pauses;
            let lacks = STAR_SYSTEMS.map(|system| !model.told.contains_key(&system));
            let lacks = lacks.into_iter().filter(|lacks| *lacks).count();
            let may_lack = !model.is_whole | (!pauses & story.hangs_round(*realm, at));
            assert!(
                may_lack | (lacks == 0),
                "[G-TOLD] tick {at}, {client:?}: the picture lacks {lacks} star systems"
            );
            // ★ NOR DOES ANY REALM GO DARK over a pause (part (i)): on that line everything is in range, and shows itself.
            let dark = model.told.iter().filter(|(_, (_, bag))| bag.is_empty());
            let dark: Vec<RealmId> = dark.map(|(realm, _)| *realm).collect();
            assert!(
                !(model.is_whole & pauses) | dark.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the picture shows no look of {dark:?}"
            );
            model.is_whole |= lacks == 0;
            model.silent = u64::from(!spoken) * (model.silent + 1);
            self.silence = self.silence.max(model.silent);
            if !spoken {
                continue;
            }
            shelf
                .charters
                .retain(|realm, _| model.kept.contains_key(realm));
            let (origin, told, rows, anchor) = made(rig, *client, shelf);
            assert_eq!(
                model.origin,
                Some(origin),
                "[G-TOLD] tick {at}, {client:?}: the realm that the client stands in"
            );
            assert_eq!(
                unlike(&model.told, &told),
                [],
                "[G-TOLD] tick {at}, {client:?}: what the client was told and the made picture"
            );
            // ★ WHAT LEFT THE PICTURE IS LET GO ONE HOLD LATER (F8-15e part (b)). A tick that tells a whole level names no
            // realm that left, so the next one does.
            let late = model.kept_too_long(shelf.now, hold);
            assert!(
                model.levelled | late.is_empty(),
                "[G-TOLD] tick {at}, {client:?}: the client still keeps {late:?}"
            );
            model.owes = u64::from(!late.is_empty()) * (model.owes + 1);
            self.owed = self.owed.max(model.owes);
            let Some(t) = t else { continue };
            let world = story.stood(t);
            let way = way_up(story, rig, origin, t);
            let asked = due(story, &way, origin, t);
            assert_eq!(
                misplaced(&asked, &model.poses),
                [],
                "[G-TOLD] tick {at}, {client:?}: what the world of tick {t} asks for and the picture"
            );
            let drawn = model.poses.iter().map(|row| row.realm);
            let drawn = drawn.filter_map(|r| Some((r, stood_round(world, &way, origin, r, t)?)));
            let drawn: BTreeMap<RealmId, (DVec3, f64)> = drawn.collect();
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
    /// How often the orchestrator was out, and how often a hull turned back at once.
    outages: u64,
    quick_turns: u64,
    audience: Audience,
}

/// The most ticks for which a client of a story on `line` hears nothing: the way of the first words of a window to the
/// gateway and back, how late a computer is heard, and how long one stops. On a bad line a frame can be lost too.
const fn quiet_ticks(line: Line) -> u64 {
    match line {
        Line::Calm | Line::Script => 2,
        Line::Late => 2 + 2,
        Line::Apart => 2 + 2 + 3,
        Line::Bad => 2 + 60 + 10,
        // The pause itself, and the next beat.
        Line::Pauses => OUTAGE + 3 * BEAT,
    }
}

/// Run a story of the draw `seed` on `line` and hold each client against its picture at each tick.
fn hold_each_client(seed: u64, line: Line) -> Held {
    let (mut story, mut rig) = Story::new(seed, line);
    let mut audience = Audience::default();
    for at in 1..=400 {
        let sent = story.tick(&mut rig, at);
        audience.hear(&story, &rig, at, &sent);
    }
    // ★ No client is left without a word (a review's finding: the gate passed one that heard nothing).
    println!(
        "[G-TOLD] reading: on the {line:?} line a client heard nothing for {} ticks at most, and whole levels owed a word \
         of who left for {} ticks",
        audience.silence, audience.owed
    );
    assert!(audience.silence <= quiet_ticks(line));
    assert!(audience.owed <= 3);
    Held {
        stats: rig.stats(),
        rosters: story.rosters,
        outages: story.outages,
        quick_turns: story.quick_turns,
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

/// ★ G-TOLD WHERE THE TWO LANES COME APART (a review's finding): each computer's words come up to three ticks behind its
/// levels. So a new window says a level before it says who is in range and who stands still. PREDICTED: PASSES; it FAILS
/// where a picture is made from a window that did not say its last word.
#[test]
fn g_told_a_client_holds_its_picture_where_the_two_lanes_come_apart() {
    let held = DRAWS.map(|draw| hold_each_client(draw, Line::Apart));
    let all = |count: fn(&Held) -> usize| -> usize { held.iter().map(count).sum() };
    let floors = [
        ("places", all(|held| held.audience.places), 60_000),
        (
            "places of an older tick",
            all(|held| held.audience.older),
            20_000,
        ),
        ("relayed places", all(|held| held.audience.relayed), 20_000),
        (
            "swaps that waited",
            all(|held| held.stats.window_origin_swap_deferred as usize),
            30,
        ),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the story holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let divergence: u64 = held.iter().map(|h| h.stats.window_fold_divergence).sum();
    assert_eq!(divergence, 0);
}

/// ★ G-TOLD OVER THE PAUSES (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123; written
/// before its run): the orchestrator is out for five ticks to a minute of them, again and again. Each session pauses, each
/// computer stops, and they go on one after the other, within two beats. No star system goes out and no realm goes dark,
/// no picture is taken before it is whole, and a hull that turns back at once changes nothing of that. PREDICTED on the
/// text before part (i): FAILS at the first outage of more than a hold.
///
/// **Example.** The orchestrator's computer starts again while two pilots fly through System 7. Both pictures stand still
/// for some seconds. Then the planets, the star and the ships go on in them, all in one tick.
#[test]
fn g_told_a_client_holds_its_picture_over_the_pauses() {
    let held = DRAWS.map(|draw| hold_each_client(draw, Line::Pauses));
    let all = |count: fn(&Held) -> u64| -> u64 { held.iter().map(count).sum() };
    let floors = [
        ("outages", all(|held| held.outages), 9),
        ("quick turns", all(|held| held.quick_turns), 5),
        ("places", all(|held| held.audience.places as u64), 40_000),
        (
            "pictures that waited",
            all(|held| held.stats.window_origin_swap_deferred),
            60,
        ),
    ];
    for (what, count, floor) in floors {
        println!("[G-TOLD] reading: the story holds {count} {what}");
        assert!(
            count >= floor,
            "[G-TOLD] the story holds {count} {what}, {floor} at least"
        );
    }
    let forced = all(|held| held.stats.window_origin_swap_forced);
    assert_eq!(
        forced, 0,
        "[G-TOLD] a picture was taken before it was whole"
    );
    let divergence = all(|held| held.stats.window_fold_divergence);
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
