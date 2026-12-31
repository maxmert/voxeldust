//! ★ G-TWO-PICTURES (F8-16a, rule 13; ruling PH83; the step 1 plan's §3.124; written before its run): THE OLD PICTURE IS
//! PLAYED TO ITS END, AND THE NEW ONE BEGINS IN THE SAME TICK.
//!
//! The shipped client gets what a gateway sends while its player crosses the edge of a planet, out to the star system and in
//! again. It steps twenty times a second and draws sixty frames a second. The planet goes its way at 30 km/s and turns. The
//! player floats beside it at 6 m/s.
//!
//! What every drawn frame must hold:
//! 1. THE EYE AND WHAT IT SEES STAND IN ONE INSTANT: the player is where it was beside the planet, and the star is where it
//!    was beside the player, at the one moment that the frame shows.
//! 2. The look goes on: from frame to frame it keeps its direction among the stars, but for what the planet turned. ★ And
//!    THE EYE AND THE BODY LOOK ONE WAY (found by a review): the look is the way that the server says the body faces. The
//!    body turns with a realm from the tick on in which that realm's computer took the player over.
//! 3. That moment never goes back, and it stands for no longer than what the line lost. On a line without a fault it never
//!    stands.
//! 4. The player is drawn.

use super::*;
use vd_core::glam::DQuat;
use vd_core::pose::RealmId;
use vd_seed::rng::SplitMix64;
use vd_wire::channels::{RealmSnap, RealmSnapshotDatagram, SceneRow, copy_ticks};

const SYSTEM: RealmId = RealmId::System(7);
const PLANET: RealmId = RealmId::Planet(1);
const STAR: RealmId = RealmId::Star(7);
/// The first tick that the client hears.
const START: u64 = 500;
/// The tick in which the first two pictures meet.
const MEET: u64 = 530;
/// The last tick.
const END: u64 = 580;
/// The copy in the last realm goes on for so many ticks behind the tick in which the pictures meet: the take-over is one tick before that one. (CORRECTED with the
/// overlap as a time, F8-17b: two ticks stood here for each rate.)
fn copy(hz: f64) -> u64 {
    copy_ticks(hz as u32) - 1
}

/// The way back that is long enough: the last realm's copy is over, and one tick more on either side ([`crate::pictures`]).
fn long_enough(hz: f64) -> u64 {
    copy_ticks(hz as u32) + 2
}

/// How far from its true place anything may be drawn. The player's way in the turning frame is an arc, and a track goes
/// along its chord: 0.15 mm at most here.
const TOLERANCE_M: f64 = 1.0e-3;

/// The world in closed form. A moment is stated in ticks, `hz` of them a second.
#[derive(Clone, Copy)]
struct World {
    hz: f64,
    /// How fast the realm that the player goes into or out of turns, in radians a second, and how far beside its centre the
    /// player floats at the moment 0, in metres.
    turns: f64,
    beside_m: f64,
}

impl World {
    /// A planet that turns by 1.1° a second.
    fn planet_at(hz: f64) -> World {
        World {
            hz,
            turns: 0.02,
            beside_m: 1_000.0,
        }
    }

    /// A ship that turns by 50° a second: its pilot let the key go, and nothing brakes a turn in space.
    fn ship_at(hz: f64) -> World {
        World {
            hz,
            turns: 50.0_f64.to_radians(),
            beside_m: 5.0,
        }
    }

    /// The angle that the planet turns by in one tick.
    fn turn(self) -> f64 {
        self.turns / self.hz
    }

    /// How far from its true place anything may be drawn: the player's way in the turning frame is an arc, and a track goes
    /// along its chord. At the planet's rate that is less than the tolerance.
    fn off_m(self) -> f64 {
        let far_m = self.player(END as f64).length();
        f64::max(TOLERANCE_M, 1.01 * far_m * self.turn().powi(2) / 8.0)
    }

    /// The axes of `origin` among the stars at the moment `at`.
    fn axes(self, origin: RealmId, at: f64) -> DQuat {
        match origin {
            SYSTEM => DQuat::IDENTITY,
            _ => self.planet(at).1,
        }
    }

    /// The planet in the star system's frame: its place and its facing.
    fn planet(self, at: f64) -> (DVec3, DQuat) {
        let place = DVec3::new(30_000.0 / self.hz * at, 2.0e6, 0.0);
        (place, DQuat::from_rotation_y(0.7 + self.turn() * at))
    }

    /// The player in the planet's frame.
    fn player(self, at: f64) -> DVec3 {
        DVec3::new(0.0, 0.0, self.beside_m + 6.0 / self.hz * at)
    }

    /// The way that the player's body faces in the realm of each leg, in that realm's axes. It stays so while the player is
    /// there. The realm of a leg takes the player over one tick before its picture begins, and the facing goes over in that
    /// tick.
    fn facings(self, legs: &[(RealmId, u64)]) -> Vec<DQuat> {
        let mut facings = vec![DQuat::from_rotation_arc(
            DVec3::NEG_Z,
            DVec3::new(0.3, -0.2, 0.9).normalize(),
        )];
        for (before, next) in legs.iter().zip(&legs[1..]) {
            let over = (next.1 - 1) as f64;
            let turn = self.axes(next.0, over).inverse() * self.axes(before.0, over);
            facings.push(turn * facings[facings.len() - 1]);
        }
        facings
    }

    /// The star in the planet's frame, seen from the player.
    fn star(self, at: f64) -> DVec3 {
        let (place, facing) = self.planet(at);
        facing.inverse() * -place - self.player(at)
    }

    /// A thing that stands at `(place, facing)` in the star system's frame, as `origin` states it at `tick`.
    fn stated(self, origin: RealmId, tick: u64, (place, facing): (DVec3, DQuat)) -> StampedPose {
        let (centre, turned) = match origin {
            SYSTEM => (DVec3::ZERO, DQuat::IDENTITY),
            _ => self.planet(tick as f64),
        };
        let back = turned.inverse();
        let frame = vd_core::pose::frame_for_realm(origin, None).expect("a seeded realm resolves");
        let mut pose = StampedPose::at_rest(frame, back * (place - centre), UniverseTick(tick));
        pose.orient = back * facing;
        pose
    }

    /// Every realm of the picture in `origin`'s frame: its parent, its pose, and whether it moves there.
    fn realms(
        self,
        origin: RealmId,
        tick: u64,
    ) -> Vec<(RealmId, Option<RealmId>, StampedPose, bool)> {
        let still = (DVec3::ZERO, DQuat::IDENTITY);
        let planet = self.planet(tick as f64);
        let all = [
            (origin, None),
            (SYSTEM, None),
            (PLANET, Some(SYSTEM)),
            (STAR, Some(SYSTEM)),
        ];
        let mut rows = Vec::new();
        for (nth, (realm, parent)) in all.into_iter().enumerate() {
            if nth > 0 && realm == origin {
                continue;
            }
            let place = if realm == PLANET { planet } else { still };
            let moves = realm != origin && (origin != SYSTEM || realm == PLANET);
            let parent = if realm == PLANET {
                Some(SYSTEM)
            } else {
                parent
            };
            rows.push((realm, parent, self.stated(origin, tick, place), moves));
        }
        rows
    }
}

/// What a message is, so that a line can lose this one or hold that one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum What {
    /// The player's figure on this subscription.
    Figure(u32),
    /// The poses of the picture with this epoch.
    Poses(u64),
    /// A subscription opens.
    Opens,
    /// The level of the picture with this epoch.
    Level(u64),
}

/// One message, in the tick in which the gateway sends it.
struct Sent {
    tick: u64,
    what: What,
    bytes: Vec<u8>,
}

/// The legs of a flight, and whether the gateway keeps each subscription open to the end of it.
type Flown<'a> = (&'a [(RealmId, u64)], bool);

/// ★ THE SUBSCRIPTION OF EACH LEG, named by the leg that opened it. A session has one for each computer (`GatewaySessions::open_sub`; and the word that the player is
/// there opens no second one): a player who is back in a realm while the copy of the stay before is there still has their figure on the same one. Behind that copy it is
/// closed some ticks later, so a stay can come before that and behind it. (FOUND by a reader: each leg had one of its own, and the first realm's copy went on
/// beside the new stay: two rows of the player in one tick, which no gateway sends.)
fn subscriptions(world: World, (legs, stay_open): Flown<'_>) -> Vec<usize> {
    let mut subs: Vec<usize> = Vec::new();
    for (nth, (origin, begins)) in legs.iter().enumerate() {
        let mut before = (0..nth).rev().filter(|k| legs[*k].0 == *origin);
        let last = before.next();
        let last = last.filter(|k| stay_open | (*begins <= legs[k + 1].1 + copy(world.hz) + 1));
        subs.push(last.map_or(nth, |k| subs[k]));
    }
    subs
}

/// What the gateway sends to a player who stands in the realm of each leg from that leg's tick on.
fn gateway(world: World, (legs, stay_open): Flown<'_>) -> Vec<Sent> {
    let facings = world.facings(legs);
    let subs = subscriptions(world, (legs, stay_open));
    let mut sent = Vec::new();
    for tick in START..=END {
        for (nth, (origin, begins)) in legs.iter().copied().enumerate() {
            let ends = legs.get(nth + 1).map_or(END, |next| next.1);
            let (epoch, sub) = (nth as u64 + 1, subs[nth] as u32);
            // (One row of the player for each computer and tick: from the tick before a new stay on it is that stay's.)
            let mut later = (nth + 1..legs.len()).filter(|k| subs[*k] == subs[nth]);
            let is_back = later.next().is_some_and(|k| tick + 1 >= legs[k].1);
            let mut say = |what: What, bytes: Vec<u8>| sent.push(Sent { tick, what, bytes });
            let encoded = |word: &ServerControlMsg| postcard::to_allocvec(word).expect("encodes");
            if tick + 1 >= begins && tick <= ends + copy(world.hz) && !is_back {
                let player = world.player(tick as f64);
                let (centre, turned) = world.planet(tick as f64);
                let place = (centre + turned * player, turned);
                let mut pose = world.stated(origin, tick, place);
                pose.orient = facings[nth];
                let figure = SnapshotDatagram {
                    sub: SubId(sub),
                    frame_id: tick,
                    source_tick: TickId(tick),
                    universe_tick: UniverseTick(tick),
                    entities: vec![EntitySnap {
                        entity: ent(),
                        pose,
                    }],
                };
                say(
                    What::Figure(sub),
                    postcard::to_allocvec(&figure).expect("encodes"),
                );
            }
            if (begins..=ends).contains(&tick) {
                let realms = world.realms(origin, tick).into_iter();
                let moving = realms.filter(|(.., moves)| *moves);
                let (centre, turned) = match origin {
                    SYSTEM => (DVec3::ZERO, DQuat::IDENTITY),
                    _ => world.planet(tick as f64),
                };
                let galaxy = FrameRef::GalaxySpace { galaxy_seed: 1 };
                let mut sky = StampedPose::at_rest(galaxy, centre, UniverseTick(tick));
                sky.orient = turned;
                let poses = RealmSnapshotDatagram {
                    sub: SubId(sub),
                    frame_id: tick,
                    source_tick: TickId(tick),
                    universe_tick: UniverseTick(tick),
                    origin_epoch: epoch,
                    sky_anchor: Some(sky),
                    realms: moving
                        .map(|(realm, _, pose, _)| RealmSnap {
                            realm,
                            frame: vd_core::pose::frame_for_realm(realm, None).expect("resolves"),
                            pose,
                        })
                        .collect(),
                };
                say(
                    What::Poses(epoch),
                    postcard::to_allocvec(&poses).expect("encodes"),
                );
            }
            if nth > 0 && subs[nth] == nth && tick + 2 == begins {
                let frame = vd_core::pose::frame_for_realm(origin, None).expect("resolves");
                let opened = ServerControlMsg::SubscriptionOpened {
                    sub: SubId(sub),
                    frame,
                };
                say(What::Opens, encoded(&opened));
            }
            if tick == begins {
                let look = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 10.0 });
                let rows = world.realms(origin, tick).into_iter();
                let rows = rows.map(|(realm, parent, pose, _)| SceneRow {
                    realm,
                    parent,
                    pose,
                    bag: look.clone(),
                });
                let level = ServerControlMsg::RealmRegistry {
                    origin,
                    origin_epoch: epoch,
                    rows: rows.collect(),
                };
                say(What::Level(epoch), encoded(&level));
            }
        }
    }
    sent
}

/// What the frames of one flight showed at their worst.
#[derive(Clone, Copy, Debug, Default)]
struct Flight {
    /// How far the player was drawn from its place beside the planet, and the star from its place beside the player.
    off_m: f64,
    star_off_m: f64,
    /// For how many ticks the picture stood at the longest: how far it was drawn behind the clock.
    stands: f64,
    /// How far the moment went back.
    back: f64,
    /// How far the look went from its direction among the stars, past what the planet turned.
    look_rad: f64,
    /// How far the look was from the way that the player's body faces.
    body_rad: f64,
    /// The frames without the player, and all frames.
    absent: u32,
    frames: u32,
    /// How many times the frame of the picture changed.
    turns: u32,
}

/// The camera's look as the renderer keeps it (`FollowCamera::follow` in the harness of the client): a direction in the axes
/// of the realm that the player's body stands in, and the body's way up to that realm. (No way before the first frame.)
struct Look {
    went: Option<crate::pictures::Went>,
    way: DVec3,
}

impl Look {
    /// The look in the axes of the picture that is drawn.
    fn seen(&mut self, drawn: &crate::pictures::Drawn<'_>) -> DVec3 {
        let body = drawn.body().expect("the player is drawn");
        let before = self.went.unwrap_or(body.went);
        let turn = body.went.since(before);
        self.way = turn.expect("a picture holds both realms") * self.way;
        self.went = Some(body.went);
        body.lies.map_or(self.way, |lies| lies * self.way)
    }
}

/// How far two directions lie apart, in radians.
fn apart(one: DVec3, other: DVec3) -> f64 {
    one.cross(other).length().atan2(one.dot(other))
}

/// Fly through what the gateway sent over this `line`: it says how many ticks late a message comes, or `None` where it is
/// lost. The words keep their order.
fn fly(
    world: World,
    legs: &[(RealmId, u64)],
    line: &mut dyn FnMut(&Sent) -> Option<u64>,
) -> Flight {
    fly_seen(world, (legs, false), line, &|_| true)
}

/// [`fly`], where the window draws no frame while the newest tick is one that `is_seen` refuses: a pipeline is compiled, or
/// something covers the window. The words go on to come.
fn fly_seen(
    world: World,
    (legs, stay_open): Flown<'_>,
    line: &mut dyn FnMut(&Sent) -> Option<u64>,
    is_seen: &dyn Fn(u64) -> bool,
) -> Flight {
    let mut arrivals: Vec<(u64, MsgClass, Vec<u8>)> = Vec::new();
    let mut last_word = 0;
    for sent in gateway(world, (legs, stay_open)) {
        let Some(late) = line(&sent) else { continue };
        let mut at = sent.tick + late;
        let class = match sent.what {
            What::Figure(_) => MsgClass::Snapshot,
            What::Poses(_) => MsgClass::RealmSnapshot,
            What::Opens | What::Level(_) => {
                at = at.max(last_word);
                last_word = at;
                MsgClass::Control
            }
        };
        arrivals.push((at, class, sent.bytes));
    }
    let mut c = core();
    activate(&mut c);
    let say = |c: &mut ClientCore<MockTransport>, word: ServerControlMsg| {
        let word = postcard::to_allocvec(&word).expect("encodes");
        c.transport.deliver(GATEWAY, MsgClass::Control, word);
    };
    say(
        &mut c,
        ServerControlMsg::UniverseRate {
            tick_hz: world.hz as u32,
        },
    );
    say(&mut c, ServerControlMsg::OwnEntity { entity: ent() });

    let mut flight = Flight::default();
    let facings = world.facings(legs);
    let mut look = Look {
        went: None,
        way: facings[0] * DVec3::NEG_Z,
    };
    let mut last: Option<(f64, RealmId, DVec3)> = None;
    // Twenty steps a second, each with every message that came since the one before.
    let ticks_a_step = world.hz / 20.0;
    let steps = ((END - START) as f64 / ticks_a_step) as u64;
    let mut heard = START;
    for step in 0..=steps {
        let now = step as f64 / 20.0;
        let until = START + (step as f64 * ticks_a_step) as u64;
        for tick in heard..=until {
            for (_, class, bytes) in arrivals.iter().filter(|(at, ..)| *at == tick) {
                c.transport.deliver(GATEWAY, *class, bytes.clone());
            }
        }
        heard = until + 1;
        c.step(now);
        assert_eq!(c.state().decode_errors, 0);
        let snap = c.state().render_snapshot();
        for frame in (0..3).filter(|_| is_seen(until)) {
            let now = now + 0.004 + f64::from(frame) / 60.0;
            let drawn = snap.drawn(now);
            let cursor = snap.cursor(now).expect("the clock is anchored");
            // The first picture begins at its first tick, and the client's clock some ticks before it.
            if cursor < START as f64 {
                continue;
            }
            let (at, origin) = (drawn.at(), drawn.origin().expect("a picture"));
            let scene = drawn.scene();
            let of = |realm: RealmId| {
                let shown = scene.get(realm).expect("the realm is drawn");
                (shown.draw_center(), DQuat::from_array(shown.facing))
            };
            let (planet, star) = (of(PLANET), of(STAR));
            let figures = drawn.figures();
            let player = figures.iter().find(|(entity, ..)| *entity == ent());
            let sky = drawn.sky_anchor().expect("the stars stand");
            if let Some((_, _, player)) = player {
                let player = rpw(player);
                let beside = planet.1.inverse() * (player - planet.0);
                let star = planet.1.inverse() * (star.0 - player);
                flight.off_m = flight.off_m.max(beside.distance(world.player(at)));
                flight.star_off_m = flight.star_off_m.max(star.distance(world.star(at)));
            }
            flight.absent += u32::from(player.is_none());
            flight.frames += 1;
            flight.stands = flight.stands.max(cursor - at);
            if let Some((last_at, from, _)) = last
                && from != origin
            {
                flight.turns += 1;
                flight.back = flight.back.max(last_at - at);
            }
            // The eye and the body: the realm that took the player over last by this moment turns the body.
            let seen = look.seen(&drawn);
            let stays = legs.iter().zip(&facings);
            let mut stays = stays.filter(|((_, begins), _)| (begins - 1) as f64 <= at);
            let ((stands_in, _), facing) = stays.next_back().expect("the first leg");
            let axes = world.axes(origin, at).inverse() * world.axes(*stands_in, at);
            let faces = axes * *facing * DVec3::NEG_Z;
            flight.body_rad = flight.body_rad.max(apart(seen, faces));
            let among_the_stars = sky.orient * seen;
            if let Some((last_at, _, before)) = last {
                flight.back = flight.back.max(last_at - at);
                let turned = apart(among_the_stars, before);
                let of_the_planet = world.turn() * (at - last_at).abs();
                flight.look_rad = flight.look_rad.max(turned - of_the_planet);
            }
            last = Some((at, origin, among_the_stars));
        }
    }
    flight
}

/// Both ways over the planet's edge.
const WAYS: [[(RealmId, u64); 2]; 2] = [
    [(PLANET, START), (SYSTEM, MEET)],
    [(SYSTEM, START), (PLANET, MEET)],
];

/// The same flight where the new picture's first statements of the stars are lost, for `ticks` ticks. The stars stand as
/// they come first, so the planet's turn in that time is missing. The level says where each realm stands in that tick, and
/// it says nothing about the stars.
fn but_for_the_stars(flight: Flight, world: World, ticks: f64) -> Flight {
    Flight {
        look_rad: flight.look_rad - ticks * world.turn(),
        ..flight
    }
}

/// The same flight where the first rows of the player in the new realm are lost, for `ticks` ticks, or the last ones of the
/// old picture. The client takes the look over in the first tick that it hears of, so the new realm's turn in that time is
/// missing.
fn but_for_the_body(flight: Flight, world: World, ticks: f64) -> Flight {
    Flight {
        body_rad: flight.body_rad - ticks * world.turn(),
        ..flight
    }
}

/// The claims, with the longest stand that the line's faults make.
fn holds(name: &str, world: World, flight: Flight, stands: f64, turns: u32) {
    println!("{name}: {flight:?}");
    assert!(
        flight.off_m < world.off_m(),
        "{name}: the player beside the planet: {flight:?}"
    );
    assert!(
        flight.star_off_m < world.off_m(),
        "{name}: the star beside the player: {flight:?}"
    );
    assert!(
        flight.body_rad < 1.0e-6,
        "{name}: the look and the body: {flight:?}"
    );
    assert!(
        flight.stands <= stands + 1.0e-6,
        "{name}: it stands: {flight:?}"
    );
    assert!(flight.back <= 1.0e-6, "{name}: it goes back: {flight:?}");
    assert!(flight.look_rad < 1.0e-6, "{name}: the look: {flight:?}");
    assert_eq!(
        (flight.absent, flight.turns),
        (0, turns),
        "{name}: {flight:?}"
    );
    assert!(flight.frames > 50, "{name}: {flight:?}");
}

/// A line without a fault: nothing stands, nothing is off its place.
#[test]
fn g_two_pictures_on_a_line_without_a_fault() {
    for hz in [20.0, 50.0] {
        for legs in WAYS {
            let world = World::planet_at(hz);
            let flight = fly(world, &legs, &mut |_| Some(0));
            holds("no fault", world, flight, 0.0, 1);
        }
    }
}

/// ★ G-LOOK-AND-BODY (F8-16a, rule 14; found by a review; the red run first): THE EYE AND THE BODY LOOK ONE WAY at the edge of a
/// ship that turns by 50° a second, in each frame.
///
/// RUN before the cure: the look was up to 3.3° beside the body at 20 ticks a second, and it stayed so. The server hears a
/// look only as a difference.
///
/// **Example.** A friend flies into the ship, looks at a station through the door, and takes the controls. `W` pushes the
/// ship toward the station.
#[test]
fn g_look_and_body_look_one_way_at_the_edge_of_a_ship_that_turns() {
    for hz in [20.0, 50.0] {
        let world = World::ship_at(hz);
        for legs in WAYS {
            let flight = fly(world, &legs, &mut |_| Some(0));
            holds("a ship that turns", world, flight, 0.0, 1);
        }
        for [(first, _), (second, _)] in WAYS {
            let back = MEET + long_enough(hz).max(8);
            let legs = [(first, START), (second, MEET), (first, back)];
            let flight = fly(world, &legs, &mut |_| Some(0));
            holds("in and out of a ship that turns", world, flight, 0.0, 2);
        }
    }
}

/// ★ G-LOOK-STOPS (F8-16a, rule 14; FOUND by a second review; the red run first): THE WINDOW STANDS STILL WHILE THE PLAYER GOES
/// OVER, and the words go on to come. The look goes over with the turn that the realms had in the tick in which the body did,
/// however late the next frame is: also where the old picture is gone by then, and where the player went in and out again
/// meanwhile.
///
/// PREDICTED on the text before: FAILS. The look goes over with the turn of the next frame's own moment, some 25° beside the
/// body, and it stays so. Behind an in and out it does not turn at all.
///
/// **Example.** A friend flies into a ship that turns by 50° a second, and the first look into it makes the window compile a
/// pipeline for half a second. `W` pushes the ship the way that the friend looks.
#[test]
fn g_look_and_body_look_one_way_behind_a_window_that_stood_still() {
    for (hz, stop) in [(20.0, 14), (50.0, 30)] {
        let world = World::ship_at(hz);
        let is_seen = |tick: u64| !(MEET - 2..MEET + stop).contains(&tick);
        for legs in WAYS {
            let flight = fly_seen(world, (&legs, false), &mut |_| Some(0), &is_seen);
            holds("a window that stood still", world, flight, 0.0, 1);
        }
        for [(first, _), (second, _)] in WAYS {
            let back = MEET + long_enough(hz).max(8);
            let legs = [(first, START), (second, MEET), (first, back)];
            let flight = fly_seen(world, (&legs, false), &mut |_| Some(0), &is_seen);
            holds("in and out in one stop", world, flight, 0.0, 0);
        }
    }
}

/// The level comes late: a word waits for a lost packet of its lane, and the poses go on. The client draws 2.4 ticks behind.
/// What is later than that is how long the picture stands.
#[test]
fn g_two_pictures_where_the_level_comes_late() {
    for (late, stands) in [(2, 0.0), (3, 0.6), (6, 3.6), (9, 6.6)] {
        for legs in WAYS {
            let mut line = |sent: &Sent| match sent.what {
                What::Level(2) => Some(late),
                _ => Some(0),
            };
            let world = World::planet_at(20.0);
            let flight = fly(world, &legs, &mut line);
            let name = format!("the level {late} ticks late");
            holds(&name, world, flight, stands, 1);
        }
    }
}

/// A line that loses some messages: its name, which ones it loses, and for how many ticks the picture may stand.
type Lossy<'a> = (&'a str, &'a [(What, u64)], f64);

/// One datagram is lost at the very tick in which the pictures meet, or two of them: the poses of the new picture, the
/// player's figure in the new realm, or the end of the old picture.
#[test]
fn g_two_pictures_where_the_meeting_ticks_datagrams_are_lost() {
    let lost: [Lossy; 4] = [
        ("the new poses", &[(What::Poses(2), MEET)], 0.0),
        ("the new figure", &[(What::Figure(1), MEET)], 1.0),
        ("the old poses", &[(What::Poses(1), MEET)], 1.0),
        (
            "the last two old poses",
            &[(What::Poses(1), MEET - 1), (What::Poses(1), MEET)],
            2.0,
        ),
    ];
    for (name, lost, stands) in lost {
        for legs in WAYS {
            let mut line = |sent: &Sent| (!lost.contains(&(sent.what, sent.tick))).then_some(0);
            let world = World::planet_at(20.0);
            let flight = fly(world, &legs, &mut line);
            let without_stars = f64::from(u8::from(name == "the new poses"));
            // (★ TIGHTER since a second review: where the old picture lacks the tick in which the body went over, its last word and
            // the first one of the new picture say how the realms lay between the two.)
            let flight = but_for_the_stars(flight, world, without_stars);
            holds(name, world, flight, stands, 1);
        }
    }
}

/// The last realm's computer dies at the hand-over: its copy of the player ends some ticks before the pictures meet, and the
/// gateway ends the old picture with it. The player's first row in the new realm comes some ticks later. The old picture
/// stands meanwhile.
#[test]
fn g_two_pictures_where_the_copy_ends_early_and_the_figure_comes_late() {
    for (before, after) in [(1, 0), (3, 5), (0, 4)] {
        for legs in WAYS {
            let mut line = |sent: &Sent| match sent.what {
                What::Figure(0) | What::Poses(1) if sent.tick + before > MEET => None,
                What::Figure(1) if sent.tick < MEET + after => None,
                _ => Some(0),
            };
            // (★ TIGHTER since a second review: the new picture never begins before the player stands there. So the client is off
            // by one tick at most, however late the figure comes.)
            for world in [World::planet_at(20.0), World::ship_at(20.0)] {
                let flight = fly(world, &legs, &mut line);
                let name = format!("the copy ends {before} before, the figure comes {after} after");
                let flight = but_for_the_body(flight, world, 1.0);
                holds(&name, world, flight, (before + after) as f64, 1);
            }
        }
    }
}

/// A quick way back: the player is in the third picture before the client drew the second one. At 50 ticks a second the
/// client draws six ticks behind. ★ And back again, with a fourth leg; and each flight with its first subscription still open behind the copy, and closed ([`subscriptions`]).
///
/// ★ A PICTURE'S STEP IS KNOWN WHEN THE PICTURE IS DRAWN (F8-17b). The client draws six ticks behind, and the copy of the first stay goes on for eight. RUN before the cure: back after three
/// ticks, the look went into the new picture with no turn at all, 51° beside the body, until that copy was over.
///
/// ★ A LIMIT, STATED (F8-17b, the overlap as a time: the copy lives for 150 ms, eight ticks at fifty a second): a hand-over back takes five ticks at least, and three stand here for the clock's sake. Where the player is back before the
/// copy of the first stay is over, its last rows hide where the new stay begins. So the look goes over with the turn of the new picture's first tick, one tick beside the body. The
/// camera asks for what is missing as soon as the mouse rests. **Example.** A pilot jumps out of the door of a ship that turns by 50° a second and is back inside a tenth of a second later. For
/// that moment `W` pushes them one degree beside the way that they look.
#[test]
fn g_two_pictures_on_a_quick_way_back() {
    for (hz, ticks) in [(20.0, 5), (50.0, 10), (50.0, 5), (50.0, 3)] {
        for way in WAYS {
            for world in [World::planet_at(hz), World::ship_at(hz)] {
                for (count, stay_open) in [(3, false), (3, true), (4, false), (4, true)] {
                    let legs = &there_and_back(way, ticks)[..count];
                    let line = &mut |_: &Sent| Some(0);
                    let flight = fly_seen(world, (legs, stay_open), line, &|_| true);
                    let hidden = f64::from(u8::from(ticks < long_enough(hz)));
                    let flight = but_for_the_body(flight, world, hidden);
                    let name = format!(
                        "back after {ticks} ticks at {hz}, {}° a tick, {count} legs, {stay_open}",
                        world.turn().to_degrees()
                    );
                    holds(&name, world, flight, 0.0, count as u32 - 1);
                }
            }
        }
    }
}

/// There, back, there and back again, each stay of so many ticks.
fn there_and_back(
    [(first, _), (second, _)]: [(RealmId, u64); 2],
    ticks: u64,
) -> [(RealmId, u64); 4] {
    [
        (first, START),
        (second, MEET),
        (first, MEET + ticks),
        (second, MEET + 2 * ticks),
    ]
}

/// What a bad line does by the draw `seed`: each lane of datagrams loses every fifth one, never two in a row, and a word can be six ticks late.
fn a_bad_line(seed: u64) -> impl FnMut(&Sent) -> Option<u64> {
    let mut draws = SplitMix64::new(seed);
    let mut lost_last: Vec<What> = Vec::new();
    move |sent: &Sent| {
        let draw = draws.next_u64();
        match sent.what {
            What::Level(1) => Some(0),
            What::Opens | What::Level(_) => {
                let is_late = draw.is_multiple_of(4);
                Some(if is_late { draw / 4 % 7 } else { 0 })
            }
            what => {
                let was_lost = lost_last.contains(&what);
                lost_last.retain(|lost| *lost != what);
                // The first datagrams of the flight come: the client has a picture to begin with.
                let is_drawn = draw.is_multiple_of(5);
                let is_lost = sent.tick > START + 3 && !was_lost && is_drawn;
                if is_lost {
                    lost_last.push(what);
                }
                (!is_lost).then_some(0)
            }
        }
    }
}

/// ★ A quick way back on a bad line (FOUND by a reader: this had no gate), at both rates of the game, with three legs and with four. Whatever is lost, nothing is drawn off its
/// place, and nothing goes back. Each hand-over whose first row is lost takes the look over one tick late, and each new picture whose first statement of the stars is lost shows
/// them one tick late. These ticks add up, so there are as many of them as hand-overs at most. (The camera asks for the look when the mouse rests.) A picture that is never the
/// newest one that is drawn makes no turn.
///
/// PREDICTED: PASSES (the reader flew 5 760 of them).
#[test]
fn g_two_pictures_on_a_quick_way_back_over_a_bad_line() {
    for (hz, ticks) in [(20.0, 5), (20.0, 8), (50.0, 5), (50.0, 12)] {
        for (seed, way) in (0..12).flat_map(|seed| WAYS.map(|way| (seed, way))) {
            for (count, stay_open) in [(3, false), (3, true), (4, false), (4, true)] {
                let legs = &there_and_back(way, ticks)[..count];
                let world = World::planet_at(hz);
                let flown = (legs, stay_open);
                let flight = fly_seen(world, flown, &mut a_bad_line(seed), &|_| true);
                let lost = count as f64 - 1.0;
                let flight = but_for_the_stars(flight, world, lost);
                let flight = but_for_the_body(flight, world, lost);
                let name = format!("seed {seed}, {ticks} ticks at {hz}, {count} legs, {stay_open}");
                assert!(flight.turns < count as u32, "{name}: {flight:?}");
                holds(&name, world, flight, 8.0, flight.turns);
            }
        }
    }
}

/// A bad line, sixty times: each lane of datagrams loses every fifth one, never two in a row, and a word can be six ticks
/// late. Whatever is lost, nothing is drawn off its place.
#[test]
fn g_two_pictures_on_a_bad_line() {
    for seed in 0..60 {
        for legs in WAYS {
            let world = World::planet_at(20.0);
            let flight = fly(world, &legs, &mut a_bad_line(seed));
            let flight = but_for_the_stars(flight, world, 1.0);
            let flight = but_for_the_body(flight, world, 1.0);
            holds(&format!("seed {seed}"), world, flight, 8.0, 1);
        }
    }
}
