//! The rules of the pictures, one by one. The gate of the whole is G-TWO-PICTURES (`net/tests/two_pictures.rs`).

use super::*;
use glam::DVec3;
use vd_core::TickId;
use vd_core::entity_kind::EntityKind;
use vd_core::geometry::Boundary;
use vd_core::look::look_bag;
use vd_core::pose::frame_for_realm;
use vd_wire::channels::{EntitySnap, RealmSnap};

const PLANET: RealmId = RealmId::Planet(1);
const SYSTEM: RealmId = RealmId::System(7);
const STAR: RealmId = RealmId::Star(7);
/// A moon is a planet's realm too: its shape and its laws are the same.
const MOON: RealmId = RealmId::Planet(3);

fn me() -> EntityId {
    EntityId::pack(EntityKind::Player, 1, 1, 1)
}

fn frame(realm: RealmId) -> FrameRef {
    frame_for_realm(realm, None).expect("a seeded realm resolves")
}

/// At rest in `realm`'s frame, `x` metres from its centre.
fn at(realm: RealmId, x: f64, tick: u64) -> StampedPose {
    StampedPose::at_rest(frame(realm), DVec3::new(x, 0.0, 0.0), UniverseTick(tick))
}

/// A whole level in `origin`'s frame at `tick`: its own row, then each realm at its place.
fn level(origin: RealmId, tick: u64, realms: &[(RealmId, f64)]) -> Vec<SceneRow> {
    let rows = once((origin, 0.0)).chain(realms.iter().copied());
    let rows = rows.map(|(realm, x)| SceneRow {
        realm,
        parent: (realm != origin).then_some(origin),
        pose: at(origin, x, tick),
        bag: look_bag(&Boundary::Shell { r: 10.0 }),
    });
    rows.collect()
}

/// The poses of one tick for the picture `epoch`, in `origin`'s frame.
fn poses(
    epoch: u64,
    origin: RealmId,
    tick: u64,
    realms: &[(RealmId, f64)],
) -> RealmSnapshotDatagram {
    let rows = realms.iter().map(|(realm, x)| RealmSnap {
        realm: *realm,
        frame: frame(*realm),
        pose: at(origin, *x, tick),
    });
    RealmSnapshotDatagram {
        sub: SubId(0),
        frame_id: tick,
        source_tick: TickId(tick),
        universe_tick: UniverseTick(tick),
        origin_epoch: epoch,
        sky_anchor: None,
        realms: rows.collect(),
    }
}

/// The player's own figure at `tick` in `realm`, on the subscription `sub`.
fn figure(sub: u32, realm: RealmId, tick: u64, x: f64) -> SnapshotDatagram {
    SnapshotDatagram {
        sub: SubId(sub),
        frame_id: tick,
        source_tick: TickId(tick),
        universe_tick: UniverseTick(tick),
        entities: vec![EntitySnap {
            entity: me(),
            pose: at(realm, x, tick),
        }],
    }
}

/// The subscriptions 0 to `newest`.
fn held(newest: u32) -> BTreeSet<SubId> {
    (0..=newest).map(SubId).collect()
}

/// The place of a pose on the x axis, in metres.
fn metres(pose: &RenderPose) -> f64 {
    let place = LatticePos::at(pose.cell, pose.pos);
    place.delta_m(LatticePos::ORIGIN, pose.tier).x
}

/// Where a picture shows a realm.
fn shows(drawn: &Drawn<'_>, realm: RealmId) -> Option<f64> {
    let scene = drawn.scene();
    scene.get(realm).map(|shown| shown.draw_center().x)
}

/// Where a picture shows the player.
fn me_in(drawn: &Drawn<'_>) -> Option<f64> {
    let figures = drawn.figures().into_iter();
    let mut own = figures.filter(|(entity, ..)| *entity == me());
    own.next().map(|(_, _, pose)| metres(&pose))
}

/// A player who stands on the planet from tick 10 to `last`. The star goes by at 100 m a tick, and the player walks at 1 m a
/// tick.
fn on_the_planet(last: u64) -> Pictures {
    let mut pictures = Pictures::default();
    pictures.set_own_entity(me());
    pictures.set_tick_hz(20.0);
    let first = level(PLANET, 10, &[(STAR, 1_000.0)]);
    assert_eq!(pictures.on_level(PLANET, 1, &first), Ok(true));
    for tick in 10..=last {
        let gone = (tick - 10) as f64;
        let star = [(STAR, 1_000.0 + 100.0 * gone)];
        assert_eq!(
            pictures.on_poses(poses(1, PLANET, tick, &star)),
            RealmVerdict::Apply
        );
        assert_eq!(
            pictures.on_figures(&held(0), figure(0, PLANET, tick, gone)),
            SnapshotVerdict::Apply
        );
    }
    pictures
}

/// Another player.
fn friend() -> EntityId {
    EntityId::pack(EntityKind::Player, 1, 1, 2)
}

/// The rows of the player and of the friend in one datagram.
fn both(sub: u32, realm: RealmId, tick: u64, mine: f64, theirs: f64) -> SnapshotDatagram {
    let mut snap = figure(sub, realm, tick, mine);
    snap.entities.push(EntitySnap {
        entity: friend(),
        pose: at(realm, theirs, tick),
    });
    snap
}

/// Where a picture shows the friend.
fn friend_in(drawn: &Drawn<'_>) -> Option<f64> {
    let figures = drawn.figures().into_iter();
    let mut theirs = figures.filter(|(entity, ..)| *entity == friend());
    theirs.next().map(|(_, _, pose)| metres(&pose))
}

/// ★ G-FRIEND-CROSSES (found by a review; the red run first): A FRIEND WHO CROSSES JUST BEFORE THE PLAYER STAYS BESIDE THE
/// PLAYER.
///
/// The planet flies at 30 km/s. The friend steps out of it at tick 20 and the player at tick 21, 2 m beside each other. The
/// star system's computer states both from tick 21 on. The planet's computer lets its copy of the friend go on for three
/// ticks, and at tick 24 it says that the friend left it. The player's subscription there is still open, so the gateway
/// passes the word on.
///
/// RUN before the cure: at tick 24 the friend was gone from the star system's picture, and from tick 25 on he stood 3 602 m
/// ahead of the player until the drawn moment came to tick 25.
#[test]
fn g_friend_crosses_just_before_the_player_and_stays_beside_the_player() {
    let planet = |tick: u64| 1_500.0 * tick as f64;
    let mut pictures = on_the_planet(20);
    let space = level(SYSTEM, 21, &[(PLANET, planet(21))]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    let hear = |pictures: &mut Pictures, tick: u64| {
        let place = planet(tick);
        pictures.on_poses(poses(2, SYSTEM, tick, &[(PLANET, place)]));
        let rows = both(1, SYSTEM, tick, place + 10.0, place + 12.0);
        pictures.on_figures(&held(1), rows);
    };
    for tick in 21..=24 {
        hear(&mut pictures, tick);
    }
    pictures.remove_entity(friend(), UniverseTick(24));
    let beside = |pictures: &Pictures, moment: f64| {
        let drawn = pictures.drawn_at(moment);
        assert_eq!(drawn.origin(), Some(SYSTEM));
        let both = friend_in(&drawn).zip(me_in(&drawn));
        both.map(|(friend, me)| (1.0e3 * (friend - me)).round())
    };
    assert_eq!(beside(&pictures, 21.6), Some(2_000.0), "in tick 24");
    hear(&mut pictures, 25);
    assert_eq!(beside(&pictures, 22.6), Some(2_000.0), "in tick 25");
}

/// ★ G-WAY-BACK-ON-AN-OPEN-SUBSCRIPTION (found by a review; the red run first): the player stands in the picture that is drawn.
///
/// Example: a hull flies over a floating player, who is in it for five ticks. The gateway opens no new subscription for the way
/// back, because the first one is still open. The hull's copy of the player goes on for three ticks. Then the star system's
/// computer hangs, and the sky goes on (rule 16). RUN before the cure: the whole picture stood at tick 40.
///
/// ★ And from the tick of the way back on the player's body stands in the realm where it is, also while the copy's rows come
/// (written after a control showed that no gate held it): else the view turns with the hull that the player left.
///
/// ★ At 20 and at 50 ticks a second (RESTATED with the physics track's F8-17b; the step 1 plan's §3.128): the copy goes on for 150 ms, which are three ticks or eight.
#[test]
fn g_way_back_on_the_subscription_that_is_still_open_the_sky_goes_on() {
    for tick_hz in [20.0, 50.0] {
        the_sky_goes_on_behind_a_quick_way_back(tick_hz);
    }
}

fn the_sky_goes_on_behind_a_quick_way_back(tick_hz: f64) {
    let mut pictures = on_the_planet(20);
    pictures.set_tick_hz(tick_hz);
    let the_copy_ends = 25 + copy_ticks(tick_hz as u32);
    let star = [(STAR, 2_000.0), (SYSTEM, -5_000.0)];
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    for tick in 20..=25 {
        pictures.on_poses(poses(2, SYSTEM, tick, &[(PLANET, 5_000.0)]));
        pictures.on_figures(&held(1), figure(1, SYSTEM, tick, 5_010.0));
    }
    let back = level(PLANET, 25, &star);
    assert_eq!(pictures.on_level(PLANET, 3, &back), Ok(true));
    let mut stands = Vec::new();
    for tick in 25..=40 {
        pictures.on_poses(poses(3, PLANET, tick, &star));
        pictures.on_figures(&held(1), figure(0, PLANET, tick, 15.0));
        if tick <= the_copy_ends {
            pictures.on_figures(&held(1), figure(1, SYSTEM, tick, 5_010.0));
        }
        let body = pictures.drawn_at(tick as f64).body();
        stands.extend(body.map(|body| (body.realm, body.lies)));
    }
    assert_eq!(
        stands,
        [(PLANET, None); 16],
        "where the body stands, tick by tick, at {tick_hz} ticks a second"
    );
    pictures.drop_sub(SubId(1));
    for tick in 41..=60 {
        pictures.on_poses(poses(3, PLANET, tick, &star));
    }
    let drawn = pictures.drawn_at(58.0);
    assert_eq!((drawn.origin(), drawn.at()), (Some(PLANET), 58.0));
    assert_eq!(
        pictures.now.since,
        Some(UniverseTick(25)),
        "the first tick of the stay"
    );
}

/// The player turns back before the next picture's level came, so no level says it. Example: a re-home brings the player back
/// while the first subscription is open. RUN before the cure: the whole picture stood at tick 40.
#[test]
fn a_way_back_before_the_next_level_came_is_a_way_back() {
    let mut pictures = on_the_planet(20);
    let star = [(STAR, 2_000.0)];
    for tick in 21..=23 {
        pictures.on_figures(&held(1), figure(1, SYSTEM, tick, 5_010.0));
    }
    for tick in 24..=40 {
        pictures.on_poses(poses(1, PLANET, tick, &star));
        pictures.on_figures(&held(1), figure(0, PLANET, tick, 14.0));
    }
    pictures.drop_sub(SubId(1));
    for tick in 41..=60 {
        pictures.on_poses(poses(1, PLANET, tick, &star));
    }
    assert_eq!(pictures.drawn_at(58.0).at(), 58.0);
}

/// A figure of a subscription that is closed comes late: it says nothing about where the player stands. Its number is above each
/// number that the client holds, but the subscription was open before. RUN before the cure: the whole picture stood at
/// tick 20. (★ RESTATED by F8-16b: the player stands still, so the sky goes on with no word of the player.)
#[test]
fn a_late_figure_of_a_closed_subscription_says_nothing() {
    let mut pictures = on_the_planet(20);
    pictures.on_figures(&held(0), figure(0, PLANET, 21, 10.0));
    pictures.on_held(&held(1));
    pictures.drop_sub(SubId(1));
    pictures.on_figures(&held(0), figure(1, SYSTEM, 20, 5_010.0));
    for tick in 21..=40 {
        pictures.on_poses(poses(1, PLANET, tick, &[(STAR, 2_000.0)]));
    }
    assert_eq!(pictures.drawn_at(38.0).at(), 38.0);
}

/// ★ G-FRIEND-LEFT (D-4's residual; found by a review; the red run first): A FRIEND WHO LEFT WHILE THE PLAYER WAS OUT FOR A MOMENT
/// IS NOT THERE AFTER THE WAY BACK.
///
/// The player is out of the planet's realm from tick 20 to 31. The friend logs out at tick 26. The player has no subscription
/// there then, so nobody says it to this client. RUN before the cure: nine seconds later the friend stood where he stood
/// at tick 20.
#[test]
fn g_friend_left_while_the_player_was_out_and_is_not_there_after_the_way_back() {
    let mut pictures = on_the_planet(19);
    pictures.on_poses(poses(1, PLANET, 20, &[(STAR, 2_000.0)]));
    pictures.on_figures(&held(0), both(0, PLANET, 20, 10.0, 3.0));
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    let out = BTreeSet::from([SubId(1)]);
    for tick in 20..=31 {
        pictures.on_poses(poses(2, SYSTEM, tick, &[(PLANET, 5_000.0)]));
        pictures.on_figures(&out, figure(1, SYSTEM, tick, 5_010.0));
    }
    let back = level(PLANET, 31, &[(STAR, 3_100.0)]);
    assert_eq!(pictures.on_level(PLANET, 3, &back), Ok(true));
    let home = BTreeSet::from([SubId(1), SubId(2)]);
    for tick in 31..=200 {
        pictures.on_poses(poses(3, PLANET, tick, &[(STAR, 3_100.0)]));
        pictures.on_figures(&home, figure(2, PLANET, tick, 21.0));
    }
    let drawn = pictures.drawn_at(198.0);
    assert_eq!((drawn.origin(), me_in(&drawn)), (Some(PLANET), Some(21.0)));
    assert_eq!(friend_in(&drawn), None);
}

/// The player's client from tick 20 to 60: the player steps out of the planet at tick 20, and `says` gives what else comes in a
/// tick. The result: the ticks in which the picture that is drawn holds the friend, by the realm of that picture.
fn sees_the_friend(
    mut pictures: Pictures,
    says: impl Fn(u64) -> Option<SnapshotDatagram>,
) -> (Pictures, [Vec<u64>; 2]) {
    let mut seen = [vec![], vec![]];
    for tick in 20..=60 {
        if tick == 20 {
            let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
            assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
        }
        if let Some(snap) = says(tick) {
            pictures.on_figures(&held(1), snap);
        }
        pictures.on_poses(poses(2, SYSTEM, tick, &[(PLANET, 5_000.0)]));
        pictures.on_figures(&held(1), figure(1, SYSTEM, tick, 5_010.0));
        let drawn = pictures.drawn_at(tick as f64 - 2.4);
        let at = usize::from(drawn.origin() == Some(SYSTEM));
        friend_in(&drawn)
            .into_iter()
            .for_each(|_| seen[at].push(tick));
    }
    (pictures, seen)
}

/// ★ G-LEFT-OUT (7) (F8-16c, rule B-1; asked by an outside review): A REALM THAT THE PLAYER LEFT GOES QUIET, AND ITS FIGURES GO WITH IT.
/// A picture counts a figure out only while pictures of that realm come, and the player's own row makes one at each tick where
/// the player is. In the realm that the player left nothing comes any more, and no word says who left there.
///
/// PREDICTED: passes (F8-16a's rule: a realm that no picture shows goes some ticks behind its last word).
///
/// **Example.** The player steps out of a planet's realm while a friend stands there. The planet's computer says the two for three
/// ticks more. The star system's picture never shows the friend, and half a second later the client holds the friend no more.
#[test]
fn g_left_out_7_the_figures_of_a_realm_that_the_player_left_go_with_it() {
    let mut pictures = on_the_planet(19);
    pictures.on_figures(&held(0), both(0, PLANET, 20, 10.0, 3.0));
    let copy = |tick: u64| (tick <= 23).then(|| both(0, PLANET, tick, 10.0, 3.0));
    let (pictures, [on_the_planet, in_space]) = sees_the_friend(pictures, copy);
    assert_eq!(on_the_planet, [20, 21, 22], "up to the last picture there");
    assert!(in_space.is_empty(), "in space in the ticks {in_space:?}");
    let holds = pictures.figures().rendered_in(Some(PLANET), 20.0);
    assert!(holds.is_empty(), "the client holds nobody of the planet");
}

/// ★ G-LEFT-OUT (8) (F8-16c, rule B-1; asked by an outside review): WHO LEFT THE NEXT REALM BEFORE THE PLAYER CAME IS NOT THERE. The client
/// hears the next realm some ticks before the player stands in it, and no word says who left the player's reach there.
///
/// PREDICTED: the friend is gone at the latest when the last realm's picture is played out (twelve ticks behind the change).
///
/// **Example.** A long cut holds a player's hand-over back for a minute. Meanwhile a friend in the star system flies out of the player's
/// reach. The player comes, and half a second later nobody stands at the friend's last place.
#[test]
fn g_left_out_8_who_left_the_next_realm_before_the_player_came_is_not_there() {
    let mut pictures = on_the_planet(13);
    for tick in 14..=19 {
        pictures.on_poses(poses(1, PLANET, tick, &[(STAR, 2_000.0)]));
        pictures.on_figures(&held(1), figure(0, PLANET, tick, 10.0));
        if tick <= 17 {
            let mut alone = both(1, SYSTEM, tick, 0.0, 5_012.0);
            alone.entities.remove(0);
            pictures.on_figures(&held(1), alone);
        }
    }
    let nobody = |_: u64| None;
    let (_, [on_the_planet, in_space]) = sees_the_friend(pictures, nobody);
    assert!(on_the_planet.is_empty(), "{on_the_planet:?}");
    let until = 20 + KEPT_TICKS;
    assert_eq!(
        in_space,
        (23..until).collect::<Vec<u64>>(),
        "at the friend's last place"
    );
}

/// A realm that one level lacked and a later one names again goes on from where the later one puts it. The level that names it
/// again is there one step before the datagram of the same tick. RUN before the cure: the star stood where it had stood a
/// hundred ticks before.
///
/// ★ And a word that comes late moves nothing back: a change of tick 100 names the star at its old place.
#[test]
fn a_realm_that_comes_back_with_a_level_is_drawn_where_the_level_puts_it() {
    let mut pictures = on_the_planet(20);
    let without = level(PLANET, 21, &[]);
    assert_eq!(pictures.on_level(PLANET, 2, &without), Ok(true));
    for tick in 21..=121 {
        pictures.on_figures(&held(0), figure(0, PLANET, tick, 10.0));
    }
    let again = level(PLANET, 121, &[(STAR, 90_000.0)]);
    assert_eq!(pictures.on_level(PLANET, 3, &again), Ok(true));
    let star_at = |pictures: &Pictures| shows(&pictures.drawn_at(121.0), STAR);
    assert_eq!(star_at(&pictures), Some(90_000.0));
    let late = level(PLANET, 100, &[(STAR, 2_000.0)]).split_off(1);
    assert_eq!(pictures.on_change(3, &late, &[]), Ok(true));
    assert_eq!(star_at(&pictures), Some(90_000.0));
}

/// THE OLD PICTURE IS PLAYED TO ITS END, AND THE NEW ONE BEGINS IN THE SAME TICK.
///
/// Example: the player steps off the planet at tick 20, and both pictures show that tick. At the moment 19.5 the planet's
/// picture is drawn, with the star half a tick before its place at tick 20. At the moment 20 the star system's is drawn.
#[test]
fn the_old_picture_is_drawn_up_to_the_first_tick_of_the_new_one() {
    let mut pictures = on_the_planet(20);
    assert_eq!(pictures.newest_tick(), Some(UniverseTick(20)));
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0), (STAR, 0.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    // The new picture's level is there, and the player's figure in it is not: the planet's picture goes on.
    let drawn = pictures.drawn_at(25.0);
    assert_eq!(
        (drawn.origin(), drawn.epoch(), drawn.at()),
        (Some(PLANET), 1, 20.0)
    );
    pictures.on_figures(&held(1), figure(1, SYSTEM, 20, 5_010.0));
    pictures.on_poses(poses(2, SYSTEM, 21, &[(PLANET, 6_500.0)]));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 21, 6_511.0));

    let old = pictures.drawn_at(19.5);
    assert_eq!((old.origin(), old.at()), (Some(PLANET), 19.5));
    assert_eq!((shows(&old, STAR), me_in(&old)), (Some(1_950.0), Some(9.5)));
    assert_eq!(old.own_frame(), Some(frame(PLANET)));
    let new = pictures.drawn_at(20.0);
    assert_eq!(
        (new.origin(), new.epoch(), new.at()),
        (Some(SYSTEM), 2, 20.0)
    );
    assert_eq!(
        (shows(&new, PLANET), me_in(&new)),
        (Some(5_000.0), Some(5_010.0))
    );
    let later = pictures.drawn_at(20.5);
    assert_eq!(
        (shows(&later, PLANET), me_in(&later)),
        (Some(5_750.0), Some(5_760.5))
    );
    // A moment before both of them is the old one's: the client's clock begins some ticks behind.
    assert_eq!(pictures.drawn_at(3.0).origin(), Some(PLANET));
    // What the newest picture holds, at its newest poses.
    assert_eq!(
        (pictures.newest().origin(), pictures.newest().epoch()),
        (Some(SYSTEM), 2)
    );
    assert_eq!(shows(&pictures.newest(), PLANET), Some(6_500.0));
    assert_eq!(pictures.newest().level().len(), 3);
    // Both pictures' poses count: eleven ticks on the planet and one in the star system.
    assert_eq!(pictures.counts().frames_applied, 12);

    // Twelve ticks after the turn the old picture is over. Its figures go in the tick after that, and its count stays.
    let mut goes_on = |tick: u64| {
        pictures.on_poses(poses(2, SYSTEM, tick, &[(PLANET, 6_500.0)]));
        pictures.on_figures(&held(1), figure(1, SYSTEM, tick, tick as f64));
        let of_the_planet = pictures.figures().rendered_in(Some(PLANET), 19.5);
        (pictures.drawn_at(19.5).origin(), of_the_planet.len())
    };
    assert_eq!(goes_on(31), (Some(PLANET), 1));
    assert_eq!(goes_on(32), (Some(SYSTEM), 1));
    assert_eq!(goes_on(33), (Some(SYSTEM), 0));
    assert_eq!(pictures.counts().frames_applied, 15);
}

/// ★ A PICTURE IS READ UP TO THE LAST TICK THAT IT HOLDS WHOLE, also one that the player left.
///
/// Example: the player steps off the planet at tick 20, and the word with the star system's level waits for a lost packet. The
/// planet's poses end at tick 20, and its copy of the player goes on to tick 22. The picture stands at tick 20, and the
/// ground is asked for at that eye too. The player's figure in the star system comes on the next subscription, and nothing
/// changes. (★ RESTATED by F8-16b: before, the figure went on alone until that one came.)
#[test]
fn a_picture_that_the_player_left_stands_at_its_last_whole_tick() {
    let mut pictures = on_the_planet(20);
    let stands = |pictures: &Pictures| {
        let drawn = pictures.drawn_at(25.0);
        let ahead = pictures.drawn_at(18.0).at_moment(20.4);
        assert_eq!((drawn.origin(), drawn.at()), (Some(PLANET), 20.0));
        assert_eq!((ahead.at(), me_in(&ahead)), (20.0, Some(10.0)));
        assert_eq!(
            (shows(&drawn, STAR), me_in(&drawn)),
            (Some(2_000.0), Some(10.0))
        );
    };
    for (tick, x) in [(21, 11.0), (22, 12.0)] {
        pictures.on_figures(&held(0), figure(0, PLANET, tick, x));
    }
    stands(&pictures);
    pictures.on_figures(&held(1), figure(1, SYSTEM, 22, 5_000.0));
    stands(&pictures);
    // In another picture the copy ends first. It stands still in the planet's realm, and the player is in the star system.
    let mut pictures = on_the_planet(20);
    pictures.on_figures(&held(0), figure(0, PLANET, 21, 10.0));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 21, 5_000.0));
    pictures.on_poses(poses(1, PLANET, 23, &[(STAR, 2_300.0)]));
    assert_eq!(
        pictures.drawn_at(25.0).at(),
        21.0,
        "a copy says nothing past its last row"
    );
}

/// ★ G-ONE-FILM (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 4; the red cells were run on the real path first):
/// THE EYE AND WHAT IT SEES STAND IN ONE INSTANT, WHICHEVER FEED IS SILENT.
///
/// The player walks at 1 m a tick, and the star goes by at 100 m a tick. From tick 20 on one of the two feeds is silent for ten
/// ticks. The picture stands at tick 20 in both cases. Where the silent feed comes again, the picture is whole up to its tick.
///
/// ★ A figure that rests holds nothing up. **Example.** A pilot sits at the controls, and the hull's computer hangs for ten
/// ticks. The pilot sits still, and the star goes on. Then the pilot stands up at tick 25, and this row comes late: the
/// picture does not go back.
#[test]
fn g_one_film_the_picture_stands_where_one_of_its_feeds_is_silent() {
    let seen = |pictures: &Pictures| {
        let drawn = pictures.drawn_at(40.0);
        (drawn.at(), me_in(&drawn), shows(&drawn, STAR))
    };
    let star = |tick: u64| [(STAR, 1_000.0 + 100.0 * (tick as f64 - 10.0))];
    let walks = |pictures: &mut Pictures, tick: u64| {
        pictures.on_figures(&held(0), figure(0, PLANET, tick, tick as f64 - 10.0));
    };
    let goes_by = |pictures: &mut Pictures, tick: u64| {
        pictures.on_poses(poses(1, PLANET, tick, &star(tick)));
    };
    let stands = (20.0, Some(10.0), Some(2_000.0));
    // The poses are silent.
    let mut pictures = on_the_planet(20);
    (21..=30).for_each(|tick| walks(&mut pictures, tick));
    assert_eq!(
        (seen(&pictures), pictures.whole_tick()),
        (stands, Some(UniverseTick(20)))
    );
    assert_eq!(pictures.newest_tick(), Some(UniverseTick(30)));
    goes_by(&mut pictures, 30);
    assert_eq!(seen(&pictures), (30.0, Some(20.0), Some(3_000.0)));
    // The player's own figure is silent.
    let mut pictures = on_the_planet(20);
    (21..=30).for_each(|tick| goes_by(&mut pictures, tick));
    assert_eq!(
        (seen(&pictures), pictures.whole_tick()),
        (stands, Some(UniverseTick(20)))
    );
    walks(&mut pictures, 30);
    assert_eq!(seen(&pictures), (30.0, Some(20.0), Some(3_000.0)));
    // It rests.
    let mut pictures = on_the_planet(20);
    pictures.on_figures(&held(0), figure(0, PLANET, 21, 10.0));
    (21..=30).for_each(|tick| goes_by(&mut pictures, tick));
    assert_eq!(seen(&pictures), (30.0, Some(10.0), Some(3_000.0)));
    pictures.on_figures(&held(0), figure(0, PLANET, 25, 11.0));
    assert_eq!(seen(&pictures), (30.0, Some(11.0), Some(3_000.0)));
}

/// A new picture is not whole before the player's own figure is in it, and a level makes the poses whole at its own tick.
///
/// Example: the player steps off the planet at tick 20. The star system's level and its poses are there up to tick 24, and the
/// player's own figure there comes last. The planet's picture stands at tick 20 until then.
#[test]
fn a_new_picture_is_whole_where_the_players_own_figure_is_there() {
    let mut pictures = on_the_planet(20);
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    pictures.on_poses(poses(2, SYSTEM, 24, &[(PLANET, 9_000.0)]));
    let read = |pictures: &Pictures| {
        let drawn = pictures.drawn_at(30.0);
        (pictures.whole_tick(), drawn.epoch(), drawn.at())
    };
    assert_eq!(read(&pictures), (Some(UniverseTick(20)), 1, 20.0));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 22, 7_010.0));
    assert_eq!(read(&pictures), (Some(UniverseTick(22)), 2, 22.0));
    // The poses are lost, and the level is said again at tick 26: everything in it stands at that tick.
    pictures.on_figures(&held(1), figure(1, SYSTEM, 26, 11_010.0));
    assert_eq!(read(&pictures), (Some(UniverseTick(24)), 2, 24.0));
    let again = level(SYSTEM, 26, &[(PLANET, 11_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &again), Ok(true));
    assert_eq!(read(&pictures), (Some(UniverseTick(26)), 2, 26.0));
}

/// The player is back in this realm on a later subscription than the one that took it away: it did not leave.
///
/// Example: the star system's computer dies right after the hand-over, and a re-home brings the player back to the planet.
#[test]
fn a_figure_that_comes_back_on_a_later_subscription_did_not_leave() {
    let mut pictures = on_the_planet(20);
    pictures.on_figures(&held(1), figure(1, SYSTEM, 20, 5_000.0));
    // (★ RESTATED by F8-16b: the figure rests in both realms, so the picture goes on past its last row where the player stays.)
    pictures.on_figures(&held(0), figure(0, PLANET, 21, 10.0));
    pictures.on_poses(poses(1, PLANET, 23, &[(STAR, 2_300.0)]));
    assert_eq!(
        pictures.drawn_at(30.0).at(),
        21.0,
        "the planet's copy is no return"
    );
    pictures.on_figures(&held(2), figure(2, PLANET, 24, 10.0));
    pictures.on_poses(poses(1, PLANET, 26, &[(STAR, 2_600.0)]));
    assert_eq!(pictures.drawn_at(30.0).at(), 26.0);
    // The late copy of the star system changes nothing now.
    pictures.on_figures(&held(2), figure(1, SYSTEM, 25, 5_000.0));
    pictures.on_poses(poses(1, PLANET, 28, &[(STAR, 2_800.0)]));
    assert_eq!(pictures.drawn_at(30.0).at(), 28.0);
}

/// ★ POSES THAT COME BEFORE THEIR LEVEL WAIT FOR IT, those of twelve ticks at most.
///
/// Example: the word with the star system's level is late. The poses of ticks 20 to 22 are there before it. They are taken when
/// it lands, and the poses of the picture after that one wait on.
#[test]
fn poses_that_come_before_their_level_wait_for_it() {
    let mut pictures = on_the_planet(20);
    for tick in 20..=22 {
        let planet = [(PLANET, 1_500.0 * tick as f64)];
        let verdict = pictures.on_poses(poses(3, SYSTEM, tick, &planet));
        assert_eq!(verdict, RealmVerdict::HeldNextEpoch);
    }
    assert_eq!(
        pictures.newest_tick(),
        Some(UniverseTick(22)),
        "the clock follows them"
    );
    assert_eq!(pictures.newest().origin(), Some(PLANET));
    pictures.on_poses(poses(2, MOON, 21, &[(PLANET, 7.0), (STAR, 8.0)]));
    pictures.on_poses(poses(4, PLANET, 22, &[(STAR, 9.0)]));
    let space = level(SYSTEM, 20, &[(PLANET, 30_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 3, &space), Ok(true));
    let newest = pictures.newest();
    assert_eq!(
        newest.realms().realm_newest_tick(PLANET),
        Some(UniverseTick(22))
    );
    assert_eq!(shows(&newest, PLANET), Some(33_000.0));
    // The two rows of a picture that never came are counted, and the ones of the next picture still wait.
    assert_eq!(pictures.counts().stale_epoch_rows, 2);
    assert_eq!(
        pictures.on_level(PLANET, 4, &level(PLANET, 22, &[(STAR, 9.0)])),
        Ok(true)
    );
    assert_eq!(
        pictures.newest().realms().newest_tick(),
        Some(UniverseTick(22))
    );

    // A bound: what is more than twelve ticks older than the newest is dropped.
    let mut pictures = on_the_planet(20);
    pictures.on_poses(poses(2, SYSTEM, 20, &[(PLANET, 1.0)]));
    pictures.on_poses(poses(2, SYSTEM, 21, &[(MOON, 2.0)]));
    pictures.on_poses(poses(2, SYSTEM, 33, &[(STAR, 3.0)]));
    assert_eq!(
        pictures.on_level(SYSTEM, 2, &level(SYSTEM, 20, &[])),
        Ok(true)
    );
    let held = pictures.newest().realms();
    assert_eq!(held.realm_newest_tick(PLANET), None);
    assert_eq!(held.realm_newest_tick(MOON), Some(UniverseTick(21)));
}

/// ★ A PICTURE SAYS BETWEEN WHICH TWO WORDS IT DRAWS A THING.
///
/// Example: the poses of ticks 21 and 22 were lost on the way to the player on the planet. At the moment 21.5 the star is drawn
/// between its places at the ticks 20 and 23; at 40 it stands at its newest one.
#[test]
fn a_picture_says_between_which_words_a_thing_is_drawn() {
    let mut pictures = on_the_planet(20);
    pictures.on_poses(poses(1, PLANET, 23, &[(STAR, 90.0)]));
    let words = |moment: f64, who: Option<RealmId>| {
        let words = pictures.newest().at_moment(moment).words_of(who);
        words.map(|(first, next)| (first.0, next.0))
    };
    assert_eq!(words(21.5, Some(STAR)), Some((20, 23)));
    assert_eq!(words(40.0, Some(STAR)), Some((23, 23)));
    assert_eq!(
        words(1.0, Some(STAR)),
        words(1.0, Some(STAR)).map(|(first, _)| (first, first))
    );
    assert_eq!(words(19.5, None), Some((19, 20)));
    assert_eq!(words(40.0, None), Some((20, 20)));
    assert_eq!(words(21.5, Some(MOON)), None);
    let nothing = Pictures::default();
    assert_eq!(nothing.newest().words_of(None), None);
}

/// ★ FIGURES THAT COME BEFORE THE WORD OF THEIR SUBSCRIPTION WAIT FOR IT, those of twelve ticks at most.
///
/// Example: the lane of the words stands for five ticks at the hand-over. The figures of the star system came on time. When
/// both words land, the new picture is drawn from tick 20, and not from the first figure after the words.
#[test]
fn figures_that_come_before_their_subscription_wait_for_it() {
    let mut pictures = on_the_planet(20);
    for tick in 20..=24 {
        let early = figure(1, SYSTEM, tick, 5_000.0);
        assert_eq!(
            pictures.on_figures(&held(0), early),
            SnapshotVerdict::DropForeignSub
        );
    }
    assert_eq!(
        pictures.newest_tick(),
        Some(UniverseTick(24)),
        "the clock follows them"
    );
    assert_eq!(
        pictures.figures().stale_frames_dropped(),
        0,
        "nothing is dropped"
    );
    let drawn = pictures.drawn_at(24.0);
    assert_eq!(
        (drawn.origin(), drawn.at()),
        (Some(PLANET), 20.0),
        "they say where the player is"
    );
    pictures.on_held(&held(1));
    assert_eq!(
        pictures.on_level(SYSTEM, 2, &level(SYSTEM, 20, &[])),
        Ok(true)
    );
    assert_eq!(pictures.drawn_at(20.0).origin(), Some(SYSTEM));

    // A bound, and a client with no subscription yet: at a login the figures can come before the first word.
    let mut pictures = Pictures::default();
    let none = BTreeSet::new();
    pictures.on_figures(&none, figure(0, PLANET, 10, 1.0));
    pictures.on_figures(&none, figure(0, PLANET, 23, 2.0));
    pictures.on_held(&held(0));
    let taken = pictures.figures().rendered_in(None, 0.0);
    assert_eq!(taken.len(), 1);
    assert_eq!(metres(&taken[0].2), 2.0, "the one of tick 10 is too old");
}

/// A frame on a subscription that is closed, and a late one, change nothing: they are counted and move no clock.
#[test]
fn a_late_or_a_foreign_figure_moves_nothing() {
    let mut pictures = Pictures::default();
    let only_the_second = BTreeSet::from([SubId(1)]);
    let foreign = pictures.on_figures(&only_the_second, figure(0, PLANET, 50, 1.0));
    assert_eq!(foreign, SnapshotVerdict::DropForeignSub);
    assert_eq!(
        (
            pictures.newest_tick(),
            pictures.figures().stale_frames_dropped()
        ),
        (None, 1)
    );
    pictures.on_figures(&only_the_second, figure(1, PLANET, 60, 1.0));
    let late = pictures.on_figures(&only_the_second, figure(1, PLANET, 59, 9.0));
    assert_eq!(late, SnapshotVerdict::DropStale);
    assert_eq!(pictures.newest_tick(), Some(UniverseTick(60)));
    pictures.drop_sub(SubId(1));
    let again = pictures.on_figures(&only_the_second, figure(1, PLANET, 59, 9.0));
    assert_eq!(
        again,
        SnapshotVerdict::Apply,
        "a subscription that closed begins anew"
    );
}

/// ★ A LEVEL WITH THE SAME ORIGIN GOES ON WITH THE MOTION (the owner, 2026-09-04: "still blinks and stops for a second on
/// transitions").
///
/// Example: the planet's star system gets another place in the chain, and the epoch goes from 1 to 2. Each pose is still one in
/// the planet's frame. The star, which the new level lacks for a tick, keeps its track. When a change says that the star left,
/// its track goes. The picture before is none: the same one goes on.
#[test]
fn a_level_with_the_same_origin_goes_on_with_the_motion() {
    let mut pictures = on_the_planet(20);
    let level_2 = level(PLANET, 20, &[(MOON, 300.0)]);
    assert_eq!(pictures.on_level(PLANET, 2, &level_2), Ok(true));
    let drawn = pictures.drawn_at(19.5);
    assert_eq!(
        (drawn.epoch(), drawn.at(), me_in(&drawn)),
        (2, 19.5, Some(9.5))
    );
    let star = drawn.realms().realm_pose(STAR, 19.5);
    assert_eq!(star.map(|pose| metres(&pose)), Some(1_950.0));
    // The feed goes on with its own count of frames: an older one is late.
    assert_eq!(
        pictures.on_poses(poses(2, PLANET, 19, &[(STAR, 0.0)])),
        RealmVerdict::DropStale
    );
    assert_eq!(
        pictures.on_change(1, &[], &[STAR]),
        Ok(false),
        "a change of epoch 1 is over"
    );
    assert!(pictures.newest().realms().realm_pose(STAR, 20.0).is_some());
    assert_eq!(pictures.on_change(2, &[], &[STAR]), Ok(true));
    assert_eq!(pictures.newest().realms().realm_pose(STAR, 20.0), None);
    // A row of epoch 1 comes late: that picture is over.
    let late = pictures.on_poses(poses(1, PLANET, 20, &[(STAR, 0.0), (MOON, 0.0)]));
    assert_eq!(late, RealmVerdict::DropStaleEpoch);
    assert_eq!(pictures.counts().stale_epoch_rows, 2);
}

/// Late poses of the picture before go into it while it is drawn. Three pictures can be held at once: the player steps out and
/// in again within the ticks that the client draws behind.
#[test]
fn a_quick_way_back_keeps_each_picture_until_it_is_played_out() {
    let mut pictures = on_the_planet(19);
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 20, 5_010.0));
    let late = pictures.on_poses(poses(1, PLANET, 20, &[(STAR, 2_000.0)]));
    assert_eq!(
        late,
        RealmVerdict::Apply,
        "the planet's last poses come after the level"
    );
    pictures.on_figures(&held(1), figure(0, PLANET, 20, 10.0));
    let back = level(PLANET, 24, &[(STAR, 2_400.0)]);
    assert_eq!(pictures.on_level(PLANET, 3, &back), Ok(true));
    pictures.on_figures(&held(2), figure(2, PLANET, 24, 14.0));
    let epochs = [19.0, 21.0, 24.0].map(|moment| pictures.drawn_at(moment).epoch());
    assert_eq!(epochs, [1, 2, 3]);
    assert_eq!(shows(&pictures.drawn_at(19.5), STAR), Some(1_950.0));
    // Twelve ticks behind the second turn both older pictures are over.
    pictures.on_figures(&held(2), figure(2, PLANET, 36, 14.0));
    pictures.on_poses(poses(3, PLANET, 36, &[(STAR, 3_600.0)]));
    assert_eq!(pictures.drawn_at(19.0).epoch(), 3);
}

/// A picture that the player never stood in was never drawn, so it does not push out the one that is.
///
/// Example: the star system's computer dies right after its level went out, and a re-home puts the player on the moon.
#[test]
fn a_picture_that_the_player_never_stood_in_is_passed_over() {
    let mut pictures = on_the_planet(20);
    assert_eq!(
        pictures.on_level(SYSTEM, 2, &level(SYSTEM, 20, &[])),
        Ok(true)
    );
    pictures.on_poses(poses(2, SYSTEM, 21, &[(STAR, 0.0)]));
    assert_eq!(pictures.on_level(MOON, 3, &level(MOON, 23, &[])), Ok(true));
    assert_eq!(pictures.drawn_at(23.0).origin(), Some(PLANET));
    pictures.on_figures(&held(2), figure(2, MOON, 23, 1.0));
    assert_eq!(pictures.drawn_at(23.0).origin(), Some(MOON));
    assert_eq!(pictures.drawn_at(22.0).origin(), Some(PLANET));
    assert_eq!(
        pictures.counts().frames_applied,
        12,
        "what the passed one counted stays"
    );
}

/// ★ THE LEVEL STATES THE FIRST POSE OF EACH TRACK. The level is a word, so it comes also where a datagram is lost.
///
/// Example: the first poses of the star system's picture are lost, and those of tick 21 come. At the moment 20.5 the planet is
/// half way between where the level put it and where the datagram put it.
#[test]
fn a_level_and_a_change_state_the_first_pose_of_each_track() {
    let mut pictures = on_the_planet(20);
    let space = level(SYSTEM, 20, &[(PLANET, 5_000.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 20, 5_010.0));
    let moon = level(SYSTEM, 20, &[(MOON, 100.0)]).split_off(1);
    assert_eq!(pictures.on_change(2, &moon, &[]), Ok(true));
    pictures.on_poses(poses(2, SYSTEM, 21, &[(PLANET, 6_500.0), (MOON, 200.0)]));
    pictures.on_figures(&held(1), figure(1, SYSTEM, 21, 5_010.0));
    let drawn = pictures.drawn_at(20.5);
    assert_eq!(
        (shows(&drawn, PLANET), shows(&drawn, MOON)),
        (Some(5_750.0), Some(150.0))
    );
    assert_eq!(drawn.realm_windows(), (2, 0, 0));
    assert_eq!(drawn.figure_windows(), (1, 0, 0));
    // A realm that leaves takes its place in the level with it.
    let star = level(SYSTEM, 21, &[(STAR, 7.0)]).split_off(1);
    assert_eq!(pictures.on_change(2, &star, &[]), Ok(true));
    assert_eq!(pictures.on_change(2, &[], &[STAR]), Ok(true));
    pictures.on_poses(poses(2, SYSTEM, 22, &[(STAR, 9.0)]));
    let star = pictures.newest().realms().realm_pose(STAR, 21.0);
    assert_eq!(star.map(|pose| metres(&pose)), Some(9.0));
}

/// ★ A LEVEL OLDER THAN THE NEWEST PICTURE IS REFUSED: the player does not go back to the realm that it left.
///
/// Example: the player stepped off the planet, and a link says the planet's level a second time. The star system's picture
/// stays, with its star. A first level is always taken, also one with the number 0.
#[test]
fn a_level_that_is_said_again_begins_no_picture() {
    let mut pictures = on_the_planet(20);
    let space = level(SYSTEM, 20, &[(STAR, 0.0)]);
    assert_eq!(pictures.on_level(SYSTEM, 2, &space), Ok(true));
    let again = level(PLANET, 10, &[(STAR, 1_000.0)]);
    assert_eq!(pictures.on_level(PLANET, 1, &again), Ok(false));
    let newest = pictures.newest();
    assert_eq!(
        (newest.origin(), newest.epoch(), newest.level().len()),
        (Some(SYSTEM), 2, 2)
    );
    let mut first = Pictures::default();
    assert_eq!(first.on_level(PLANET, 0, &again), Ok(true));
}

/// A malformed level or change is refused whole: the picture stays as it was.
///
/// Example: a level names the star twice. A change says that the star stands in the moon, and the moon in the star.
#[test]
fn a_malformed_level_or_change_leaves_the_picture() {
    let mut pictures = on_the_planet(20);
    let twice = level(SYSTEM, 20, &[(STAR, 0.0), (STAR, 1.0)]);
    let refused = pictures.on_level(SYSTEM, 2, &twice);
    assert_eq!(refused, Err(SceneError::DuplicateRealm));
    let mut round = level(PLANET, 20, &[(STAR, 0.0), (MOON, 1.0)]).split_off(1);
    round[0].parent = Some(MOON);
    round[1].parent = Some(STAR);
    let refused = pictures.on_change(1, &round, &[STAR]);
    assert_eq!(refused, Err(SceneError::CycleOrDepthExceeded));
    assert!(pictures.newest().realms().realm_pose(STAR, 20.0).is_some());
    let newest = pictures.newest();
    assert_eq!(
        (newest.origin(), newest.epoch(), newest.level().len()),
        (Some(PLANET), 1, 2)
    );
}

/// Before the first level there is a picture with no origin and nothing in it. A client with no figure of its own draws each new
/// picture from its level's tick: nobody has to arrive in it.
#[test]
fn a_client_with_no_figure_draws_a_picture_from_its_level_on() {
    let mut pictures = Pictures::default();
    let nothing = pictures.drawn_at(7.0);
    assert_eq!(
        (nothing.origin(), nothing.at(), nothing.level().len()),
        (None, 7.0, 0)
    );
    assert_eq!((nothing.own_frame(), nothing.sky_anchor()), (None, None));
    assert_eq!(nothing.turn_from(STAR), None);
    pictures.on_poses(poses(0, PLANET, 5, &[(STAR, 3.0)]));
    assert_eq!(pictures.drawn_at(9.0).at(), 5.0);
    assert_eq!(
        pictures.on_level(PLANET, 1, &level(PLANET, 10, &[(STAR, 3.0)])),
        Ok(true)
    );
    assert_eq!(
        pictures.on_level(SYSTEM, 2, &level(SYSTEM, 20, &[])),
        Ok(true)
    );
    let origins = [15.0, 20.0].map(|moment| pictures.drawn_at(moment).origin());
    assert_eq!(origins, [Some(PLANET), Some(SYSTEM)]);
    // A level whose own row is missing begins at once.
    assert_eq!(pictures.on_level(MOON, 3, &[]), Ok(true));
    assert_eq!(pictures.drawn_at(15.0).origin(), Some(MOON));
}

/// ★ THE STARS GO WITH THEIR PICTURE. The gateway says where the origin stands in the galaxy with each tick's poses, also where
/// no realm moves: a pilot alone in a hull. A late one says nothing.
#[test]
fn each_picture_has_its_own_stars() {
    let galaxy = FrameRef::GalaxySpace { galaxy_seed: 1 };
    let place = |x: f64, tick: u64| {
        StampedPose::at_rest(galaxy, DVec3::new(x, 0.0, 0.0), UniverseTick(tick))
    };
    let stars = |epoch: u64, tick: u64, x: f64| RealmSnapshotDatagram {
        sky_anchor: Some(place(x, tick)),
        ..poses(epoch, PLANET, tick, &[])
    };
    let mut pictures = Pictures::default();
    assert_eq!(
        pictures.on_level(PLANET, 1, &level(PLANET, 10, &[])),
        Ok(true)
    );
    assert_eq!(pictures.drawn_at(10.0).sky_anchor(), None);
    pictures.on_poses(stars(1, 10, 100.0));
    pictures.on_poses(stars(1, 12, 300.0));
    pictures.on_poses(stars(1, 11, 999.0));
    assert_eq!(pictures.newest_tick(), Some(UniverseTick(12)));
    let x_at = |pictures: &Pictures, moment: f64| {
        let anchor = pictures.drawn_at(moment).sky_anchor();
        anchor.map(|anchor| anchor.pos.delta_m(LatticePos::ORIGIN, galaxy.tier()).x)
    };
    assert_eq!(
        x_at(&pictures, 11.0),
        Some(200.0),
        "half way, as every body is"
    );
    assert_eq!(pictures.newest().sky_anchor(), Some(place(300.0, 12)));
    assert_eq!(
        pictures.on_level(SYSTEM, 2, &level(SYSTEM, 14, &[])),
        Ok(true)
    );
    assert_eq!(
        (x_at(&pictures, 13.0), x_at(&pictures, 14.0)),
        (Some(300.0), None)
    );
}

/// ★ WHERE THE PLAYER'S BODY STANDS, FROM THE TICK ON IN WHICH THE NEXT COMPUTER TOOK THE PLAYER OVER (rule 14).
///
/// Example: a moon turns by a tenth of a turn a tick, and the player steps down to it. The moon's computer takes the player over
/// at tick 21, and the picture becomes the moon's at tick 23. From tick 21 on the body stands on the moon, while the planet's
/// picture is drawn. The look goes over as the moon lay at tick 21, whenever the first frame behind that tick comes: also twelve
/// ticks later, when the planet's picture is gone. (★ CORRECTED: this test stated the turn of the later frame as the rule.)
/// ★ And the stay on the moon begins at tick 21 for good, also when the row of that tick is forgotten (ADDED after a control
/// showed no red gate: read again, the stay began with the picture, at tick 23).
#[test]
fn the_body_stands_in_the_next_realm_before_the_picture_does() {
    let turned = |tick: f64| DQuat::from_rotation_y(std::f64::consts::TAU * 0.1 * tick);
    let is = |read: Option<DQuat>, facing: DQuat| {
        let read = read.expect("the picture holds the realm");
        assert!(read.angle_between(facing) < 1.0e-6, "{read:?}, {facing:?}");
    };
    let round_the_planet = |tick: u64| {
        let mut told = poses(1, PLANET, tick, &[(MOON, 900.0)]);
        told.realms[0].pose.orient = turned(tick as f64);
        told
    };
    let round_the_moon = |tick: u64| {
        let mut told = poses(2, MOON, tick, &[(PLANET, 900.0)]);
        told.realms[0].pose.orient = turned(tick as f64).inverse();
        told
    };
    let mut pictures = on_the_planet(16);
    let body_at = |pictures: &Pictures, moment: f64| pictures.drawn_at(moment).body();
    let told = body_at(&pictures, 16.0).expect("the player stands there");
    assert_eq!((told.realm, told.lies), (PLANET, None));
    assert_eq!(told.facing, DQuat::IDENTITY);
    for tick in 17..=23 {
        pictures.on_poses(round_the_planet(tick));
        pictures.on_figures(&held(1), figure(0, PLANET, tick, 7.0));
    }
    let stands = |tick: u64| {
        let mut row = figure(1, MOON, tick, 3.0);
        row.entities[0].pose.orient = turned(-21.0);
        row
    };
    for tick in 21..=23 {
        pictures.on_figures(&held(1), stands(tick));
    }
    assert_eq!(
        pictures.on_level(MOON, 2, &level(MOON, 23, &[(PLANET, 900.0)])),
        Ok(true)
    );
    for tick in 23..=24 {
        pictures.on_poses(round_the_moon(tick));
        pictures.on_figures(&held(1), stands(tick));
    }
    let before = body_at(&pictures, 20.9).expect("the player stands there");
    assert_eq!((before.realm, before.lies), (PLANET, None));
    assert_eq!(before.went, told.went, "the body stands where it stood");
    for moment in [21.0, 21.6, 22.9, 23.0, 23.7] {
        let drawn = pictures.drawn_at(moment);
        let is_new = moment >= 23.0;
        assert_eq!(drawn.origin(), Some(if is_new { MOON } else { PLANET }));
        let body = drawn.body().expect("the player stands there");
        assert_eq!((body.realm, body.lies.is_none()), (MOON, is_new));
        is(Some(body.facing), turned(-21.0));
        is(body.went.since(before.went), turned(21.0).inverse());
        is(before.went.since(body.went), turned(21.0));
        if !is_new {
            is(body.lies, turned(moment));
        }
    }
    // The planet's picture is played out.
    for tick in 25..=35 {
        pictures.on_poses(round_the_moon(tick));
    }
    let body = body_at(&pictures, 33.0).expect("the player stands there");
    is(body.went.since(before.went), turned(21.0).inverse());
    for tick in 36..=50 {
        pictures.on_poses(round_the_moon(tick));
        pictures.on_figures(&held(1), stands(tick));
    }
    assert_eq!(pictures.now.since, Some(UniverseTick(21)));
    // A client that has no figure of its own has no body.
    assert_eq!(Pictures::default().drawn_at(3.0).body(), None);
}

/// ★ HOW THE BODY STEPPED OVER ([`stepped`]; F8-16a, rule 14; FOUND by a second review). The moon turns by a tenth of a turn a tick, and
/// the player steps down to it at tick 21. What says how the two lay in that tick:
/// 1. the planet's picture, where it goes up to that tick;
/// 2. the moon's picture, where it begins before that tick ends;
/// 3. where neither has a word of that tick, both together: the realms turned evenly between the two words;
/// 4. one of them alone, where the other one does not hold the realm: that is the best there is;
/// 5. nothing. Then the way begins anew, and a camera takes the facing that the server says.
///
/// The first three are kept, so nothing that comes later changes them, and nothing that is forgotten later either.
#[test]
fn a_step_is_read_off_the_words_round_its_tick() {
    let turned = |tick: f64| DQuat::from_rotation_y(std::f64::consts::TAU * 0.1 * tick);
    let off = |read: DQuat, facing: DQuat| {
        let turn = read.inverse() * facing;
        2.0 * DVec3::new(turn.x, turn.y, turn.z).length().asin()
    };
    // The planet's picture up to a tick, and the moon's from a tick on. The other realm of each one turns.
    let planets = |last: u64, holds: bool| {
        let mut picture = Picture {
            origin: Some(PLANET),
            newest: Some(UniverseTick(last)),
            ..Picture::default()
        };
        for tick in last - 3..=last {
            let mut told = poses(1, PLANET, tick, &[(if holds { MOON } else { STAR }, 900.0)]);
            told.realms[0].pose.orient = turned(tick as f64);
            assert_eq!(picture.fold(told, None), RealmVerdict::Apply);
        }
        picture
    };
    let moons = |first: u64, holds: bool| {
        let mut rows = level(MOON, first, &[(if holds { PLANET } else { STAR }, 900.0)]);
        rows[1].pose.orient = turned(first as f64).inverse();
        let mut picture = Picture {
            origin: Some(MOON),
            begins: UniverseTick(first),
            newest: Some(UniverseTick(first)),
            scene: Arc::new(RealmScene::from_scene_rows(&rows).expect("a level")),
            ..Picture::default()
        };
        picture.realms.state(&rows);
        picture
    };
    let over = (MOON, UniverseTick(21));
    let right = turned(21.0).inverse();
    let read = |last: &Picture, next: Option<&Picture>| {
        let (turn, is_kept) = stepped(last, over, next);
        (turn.map(|turn| off(turn, right)), is_kept)
    };
    let is_right = |(off, is_kept): (Option<f64>, bool)| {
        assert!(off.is_some_and(|off| off < 1.0e-7), "{off:?}");
        assert!(is_kept);
    };
    is_right(read(&planets(23, true), Some(&moons(23, true))));
    is_right(read(&planets(21, true), None));
    is_right(read(&planets(19, true), Some(&moons(21, true))));
    is_right(read(&planets(20, true), Some(&moons(23, true))));
    is_right(read(&planets(19, true), Some(&moons(22, true))));
    let a_tick = std::f64::consts::TAU * 0.1;
    let is_off = |(off, is_kept): (Option<f64>, bool), ticks: f64| {
        let off = off.expect("one of the two says it");
        assert!((off - ticks * a_tick).abs() < 1.0e-6, "{off}");
        assert!(!is_kept);
    };
    is_off(read(&planets(20, true), Some(&moons(23, false))), 1.0);
    is_off(read(&planets(20, true), None), 1.0);
    is_off(read(&planets(23, false), Some(&moons(22, true))), 1.0);
    assert_eq!(
        read(&planets(23, false), Some(&moons(23, false))),
        (None, false)
    );
    // The way of a body: two steps are their product, and behind one that nothing told the ways have nothing in common.
    let start = Went::default();
    let twice = start.over(Some(turned(1.0))).over(Some(turned(2.0)));
    assert!(off(twice.since(start).expect("told"), turned(3.0)) < 1.0e-12);
    let anew = twice.over(None);
    assert_eq!(
        (anew.since(twice), anew.since(anew)),
        (None, Some(DQuat::IDENTITY))
    );
}

/// ★ A STEP THAT WORDS ROUND ITS TICK SAID IS NOT READ AGAIN (F8-16a, rule 14; written behind the rule, for the control that
/// takes it away). The line from the planet's computer is cut two ticks before the player steps down to the moon, at tick 21.
/// The moon turns by a tenth of a turn a tick up to tick 22, the first one of its picture, and stands still from there on. So
/// the two words round tick 21 say how the moon lay then. Twelve ticks later the first word of the moon's picture is
/// forgotten. Required: the way of the body stays as it was read, bit for bit.
///
/// Read again, it is half a tick's turn beside it (18°), and the view goes with it.
#[test]
fn a_step_that_was_read_is_not_read_again() {
    let tenth = std::f64::consts::TAU * 0.1;
    let turned = |tick: u64| DQuat::from_rotation_y(tenth * tick.min(22) as f64);
    let mut pictures = on_the_planet(16);
    for tick in 17..=19 {
        let mut told = poses(1, PLANET, tick, &[(MOON, 900.0)]);
        told.realms[0].pose.orient = turned(tick);
        pictures.on_poses(told);
        pictures.on_figures(&held(0), figure(0, PLANET, tick, 7.0));
    }
    let before = pictures.drawn_at(19.0).body();
    let before = before.expect("the player stands there");
    let mut ways = Vec::new();
    pictures.on_figures(&held(1), figure(1, MOON, 21, 3.0));
    let mut rows = level(MOON, 22, &[(PLANET, 900.0)]);
    rows[1].pose.orient = turned(22).inverse();
    assert_eq!(pictures.on_level(MOON, 2, &rows), Ok(true));
    for tick in 22..=40 {
        let mut told = poses(2, MOON, tick, &[(PLANET, 900.0)]);
        told.realms[0].pose.orient = turned(tick).inverse();
        pictures.on_poses(told);
        pictures.on_figures(&held(1), figure(1, MOON, tick, 3.0));
        let body = pictures.drawn_at(tick as f64).body();
        let body = body.expect("the player stands there");
        ways.push(body.went.since(before.went));
    }
    let first = ways[0].expect("the words say it");
    let off = first.angle_between(DQuat::from_rotation_y(-tenth * 21.0));
    assert!(off < 1.0e-6, "{off}");
    assert_eq!(ways, vec![Some(first); 19]);
}

/// ★ A PICTURE THAT WAS NEVER DRAWN SAYS HOW THE BODY WENT THROUGH ITS REALM (F8-16a, rule 14; written behind the rule, for the
/// control that takes it away). The player steps down to the moon at tick 21 and is back on the planet at tick 26. The line
/// loses their figure's rows from tick 23 on, the first tick of the moon's picture, so that picture is never drawn. The body
/// turned with the moon for five ticks, by half a turn. Required: the way of the body says it.
///
/// Without that picture the way says that the body stood on the planet all the time.
#[test]
fn a_picture_that_was_never_drawn_says_how_the_body_went_through_its_realm() {
    let turned = |tick: u64| DQuat::from_rotation_y(std::f64::consts::TAU * 0.1 * tick as f64);
    let mut pictures = on_the_planet(16);
    let round_the_planet = |epoch: u64, tick: u64| {
        let mut told = poses(epoch, PLANET, tick, &[(MOON, 900.0)]);
        told.realms[0].pose.orient = turned(tick);
        told
    };
    for tick in 17..=22 {
        pictures.on_poses(round_the_planet(1, tick));
        pictures.on_figures(&held(0), figure(0, PLANET, tick, 7.0));
    }
    let before = pictures.drawn_at(20.0).body();
    let before = before.expect("the player stands there");
    for tick in 21..=22 {
        pictures.on_figures(&held(1), figure(1, MOON, tick, 3.0));
    }
    let mut rows = level(MOON, 23, &[(PLANET, 900.0)]);
    rows[1].pose.orient = turned(23).inverse();
    assert_eq!(pictures.on_level(MOON, 2, &rows), Ok(true));
    for tick in 23..=26 {
        let mut told = poses(2, MOON, tick, &[(PLANET, 900.0)]);
        told.realms[0].pose.orient = turned(tick).inverse();
        pictures.on_poses(told);
    }
    let mut rows = level(PLANET, 26, &[(MOON, 900.0)]);
    rows[1].pose.orient = turned(26);
    assert_eq!(pictures.on_level(PLANET, 3, &rows), Ok(true));
    for tick in 26..=30 {
        pictures.on_poses(round_the_planet(3, tick));
        pictures.on_figures(&held(2), figure(2, PLANET, tick, 7.0));
    }
    let drawn = pictures.drawn_at(28.0);
    assert_eq!(
        (drawn.epoch(), pictures.drawn_at(25.0).epoch()),
        (3, 1),
        "the moon's picture is never drawn"
    );
    let body = drawn.body().expect("the player stands there");
    let went = body.went.since(before.went).expect("the words say it");
    let off = went.angle_between(turned(5));
    assert!(off < 1.0e-6, "{off}: {went:?}");
}

/// ★ HOW THE AXES OF ANOTHER REALM LIE IN THE PICTURE.
///
/// Example: a hull is turned by a quarter in the star system. A pilot who looks ahead in the hull steps out. The hull's row in
/// the star system's picture says the quarter, and the look turned by it is the same direction among the stars.
#[test]
fn a_picture_says_how_another_realms_axes_lie_in_it() {
    let quarter = DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let galaxy = RealmId::Galaxy(1);
    let sky_frame = frame(galaxy);
    // The star system is turned by a quarter in the galaxy. A row in the galaxy's frame is turned by half a circle there.
    let mut sky = StampedPose::at_rest(sky_frame, DVec3::X, UniverseTick(10));
    sky.orient = quarter;
    let mut far = StampedPose::at_rest(sky_frame, DVec3::X, UniverseTick(10));
    far.orient = quarter * quarter;
    let mut first = poses(1, SYSTEM, 10, &[(PLANET, 5.0), (MOON, 6.0)]);
    first.realms[0].pose.orient = quarter;
    first.realms[1].pose = far;
    first.sky_anchor = Some(sky);
    let mut rows = level(SYSTEM, 10, &[(PLANET, 5.0), (MOON, 6.0), (STAR, 7.0)]);
    rows[3].pose.orient = quarter.inverse();
    let mut pictures = Pictures::default();
    assert_eq!(pictures.on_level(SYSTEM, 1, &rows), Ok(true));
    let turn = |pictures: &Pictures, realm: RealmId| pictures.drawn_at(10.0).turn_from(realm);
    // Before the first poses the level says it.
    assert_eq!(turn(&pictures, STAR), Some(quarter.inverse()));
    assert_eq!(turn(&pictures, galaxy), None);
    pictures.on_poses(first);
    let is = |realm: RealmId, facing: DQuat| {
        let said = turn(&pictures, realm).expect("the picture holds the realm");
        assert!(
            said.angle_between(facing) < 1.0e-6,
            "{realm:?}: {said:?}, {facing:?}"
        );
    };
    is(PLANET, quarter);
    is(STAR, quarter.inverse());
    is(SYSTEM, DQuat::IDENTITY);
    // A row in the galaxy's frame, and the galaxy itself, through the place of the star system.
    is(MOON, quarter);
    is(galaxy, quarter.inverse());
    assert_eq!(turn(&pictures, RealmId::Planet(99)), None);
}
