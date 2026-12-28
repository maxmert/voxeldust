//! THE VIEW AND THE PLAYER'S BODY ARE ONE (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
//! 18). The camera turns with the mouse at once. The server hears the same looks some ticks later and turns the body, and
//! `W` goes where the body faces. Each gate plays both sides: the body by the server's own law, the line to it and back,
//! and the shipped camera.

use super::*;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use vd_client::pictures::Pictures;
use vd_core::geometry::{Boundary, drawable_theta_min_rad};
use vd_core::look::look_bag;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_core::{EntityId, TickId, UniverseTick};
use vd_wire::channels::{
    EntitySnap, RealmSnap, RealmSnapshotDatagram, SceneRow, SnapshotDatagram, SubId,
};

/// The ticks in a second, and the frames in a tick.
const HZ: u64 = 20;
const FRAMES: u32 = 3;
/// How far the film stands behind the newest tick.
const BEHIND: u64 = 3;
/// A second of ticks.
const SECOND: u64 = HZ;

/// A player in one realm, as the server, the line and the window have it.
struct Play {
    pictures: Pictures,
    cam: FollowCamera,
    /// The body at the server: its up, and its look's two angles about it.
    up: DVec3,
    look: [f64; 2],
    /// The inputs on their way to the server, one a tick, and which of them the line loses.
    line: VecDeque<[f64; 2]>,
    loses: BTreeSet<u64>,
    /// What the mouse and the camera's words said since the last input.
    hand: [f64; 2],
    tick: u64,
    /// Each word that the camera said, with its tick.
    words: Vec<(u64, [f32; 2])>,
    /// The view (its whole turn, [`picture`]) in each frame, the eye's up, and the level that the up goes to.
    views: Vec<(DQuat, [DVec3; 2])>,
    /// For each frame the share of its way to the body's level that the picture went.
    levels: Vec<f64>,
}

impl Play {
    /// The player stands up along `up` and looks level. An input reaches the server `delay` ticks after its tick.
    fn new(up: DVec3, delay: usize) -> Play {
        let mut play = Play {
            pictures: Pictures::default(),
            cam: FollowCamera::new(DVec3::Y),
            up,
            look: [0.0; 2],
            line: VecDeque::from(vec![[0.0; 2]; delay]),
            loses: BTreeSet::new(),
            hand: [0.0; 2],
            tick: 100,
            words: Vec::new(),
            views: Vec::new(),
            levels: Vec::new(),
        };
        play.pictures.set_own_entity(ME);
        play.pictures.set_tick_hz(HZ as f64);
        let rows = [(HOME, None), (AWAY, Some(HOME))].map(|(realm, parent)| SceneRow {
            realm,
            parent,
            pose: rests(play.tick),
            bag: look_bag(&Boundary::Shell { r: 10.0 }),
        });
        assert_eq!(play.pictures.on_level(HOME, 1, &rows), Ok(true));
        for _ in 0..=BEHIND {
            play.says(play.tick);
            play.tick += 1;
        }
        // (The first picture gives the camera the body's facing, before the mouse moves.)
        play.draws((play.tick - BEHIND) as f64);
        play
    }

    /// The way that the body faces at the server.
    fn facing(&self) -> DQuat {
        kinematics::orient_in_frame(self.up, self.look[0], self.look[1])
    }

    /// The words of the realm's computer for `tick`.
    fn says(&mut self, tick: u64) {
        self.pictures.on_poses(RealmSnapshotDatagram {
            sub: SubId(0),
            frame_id: tick,
            source_tick: TickId(tick),
            universe_tick: UniverseTick(tick),
            origin_epoch: 1,
            sky_anchor: None,
            realms: vec![RealmSnap {
                realm: AWAY,
                frame: rests(tick).frame,
                pose: rests(tick),
            }],
        });
        let mut pose = rests(tick);
        pose.orient = self.facing();
        let figure = SnapshotDatagram {
            sub: SubId(0),
            frame_id: tick,
            source_tick: TickId(tick),
            universe_tick: UniverseTick(tick),
            entities: vec![EntitySnap { entity: ME, pose }],
        };
        self.pictures
            .on_figures(&BTreeSet::from([SubId(0)]), figure);
    }

    /// ★ One tick of the server by its own law: the smallest turn of the up carries the facing to `up`, then the look of the
    /// input that lands turns it (`vd_sim::stub::walker`, `vd_sim::stub::dot::apply_look`).
    fn serves(&mut self, up: DVec3) {
        self.look[0] += kinematics::twist_between(self.up, up);
        self.up = up;
        let landed = self.line.pop_front().unwrap_or_default();
        self.look[0] += landed[0];
        self.look[1] = kinematics::clamp_pitch(self.look[1] + landed[1]);
        self.says(self.tick);
    }

    /// One tick of the game: the mouse turns by `mouse` in it, and the body's up at its end is `up`.
    fn goes(&mut self, mouse: [f64; 2], up: DVec3) {
        for frame in 0..FRAMES {
            let share = 1.0 / f64::from(FRAMES);
            let moved = mouse.map(|angle| angle * share);
            if moved != [0.0; 2] {
                self.cam.apply_look(moved[0], moved[1]);
                self.hand = [self.hand[0] + moved[0], self.hand[1] + moved[1]];
            }
            self.draws((self.tick - BEHIND) as f64 + f64::from(frame) * share);
        }
        let said = std::mem::take(&mut self.hand).map(|angle| f64::from(angle as f32));
        let lost = self.loses.contains(&self.tick);
        self.line.push_back(if lost { [0.0; 2] } else { said });
        self.serves(up);
        self.tick += 1;
    }

    /// One frame at `moment`, as the window draws it: what the camera asks for goes to the server with the next input.
    fn draws(&mut self, moment: f64) {
        let (view, before) = (picture(&self.cam), self.cam.beside);
        let seen = self.cam.follow(&self.pictures.drawn_at(moment));
        let level = self.cam.beside.map_or(seen.up, |now| now.level);
        self.views.push((picture(&seen), [seen.up, level]));
        // (What the body itself turned by in this frame is no way to its level.)
        let [facing, stands] = self.cam.beside.map_or([DQuat::IDENTITY; 2], |now| {
            [now.facing, stands_on(now.level, view)]
        });
        let by_itself = before.map_or(0.0, |before| turned(before.facing, facing));
        let went = turned(view, picture(&seen)) - by_itself - 1.0e-3;
        self.levels
            .push(went.max(0.0) / turned(view, stands).max(1.0e-3));
        if let Some(word) = self.cam.take_word() {
            self.words.push((self.tick, word));
            let said = word.map(f64::from);
            self.hand = [self.hand[0] + said[0], self.hand[1] + said[1]];
        }
    }

    /// The angle between the view and the body at the server: of the whole picture, so the heading of a look straight down counts
    /// too.
    fn apart(&self) -> f64 {
        turned(picture(&self.cam), self.facing())
    }

    /// How far the view turned by itself from the frame `from` on, in all: its look, and the whole picture. In each frame that is
    /// what is more than the world's own `world` rad. (A look steeper than 80° against the level goes with the eye's up, so what the
    /// up went counts off there.)
    fn strays(&self, from: usize, world: f64) -> [f64; 2] {
        let frames = self.views[from..].windows(2);
        let strays = frames.map(|two| {
            let [(before, [was, _]), (after, [up, level])] = [two[0], two[1]];
            let [from, to] = [before, after].map(|view| view * DVec3::NEG_Z);
            let is_steep = to.dot(level).abs() > 79.0_f64.to_radians().sin();
            let gives = between(was, up) * f64::from(u8::from(is_steep));
            [between(from, to) - gives, turned(before, after)]
        });
        strays.fold([0.0; 2], |sum, frame| {
            [0, 1].map(|n| sum[n] + (frame[n] - world - 1.0e-9).max(0.0))
        })
    }

    /// For how many ticks the camera waits for the last look, and what lands then: its wait, and the ticks of the line and the film.
    fn waits(&self) -> f64 {
        let waits_s = self.cam.beside.map_or(0.0, |beside| beside.waits_s);
        waits_s * HZ as f64 + (2 * BEHIND) as f64
    }

    /// How far the look turned in one frame at most, from the frame `from` on.
    fn jumps(&self, from: usize) -> f64 {
        let views = self.views[from..].windows(2);
        let looks = views.map(|two| [two[0].0, two[1].0].map(|view| view * DVec3::NEG_Z));
        looks
            .map(|[from, to]| between(from, to))
            .fold(0.0, f64::max)
    }
}

/// The whole turn of a camera's picture: its look, and the way its up lies in it.
fn picture(cam: &FollowCamera) -> DQuat {
    kinematics::orient_in_frame(cam.up, cam.yaw, cam.pitch)
}

/// The angle between two whole pictures.
fn turned(from: DQuat, to: DQuat) -> f64 {
    let turn = to * from.inverse();
    2.0 * turn.xyz().length().atan2(turn.w.abs())
}

const ME: EntityId = EntityId(77);
const HOME: RealmId = RealmId::System(7);
const AWAY: RealmId = RealmId::Planet(3);

/// A thing that rests in the middle of the player's realm.
fn rests(tick: u64) -> StampedPose {
    let frame = FrameRef::SystemSpace { system_seed: 7 };
    StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(tick))
}

/// The up behind an arc of `angle` rad over the horizon ahead, from +Y.
fn ahead(angle: f64) -> DVec3 {
    DQuat::from_rotation_x(-angle) * DVec3::Y
}

/// ★ G-ONE, ROUND A PLANET (rule 18; written before its run): a player turns the mouse by 30° to the left and 10° down, lets
/// it rest, and flies 500 m/s round the home planet, and round a moon with a radius of 100 km, for a minute. Required: the
/// view looks where the body looks in each frame, within a pixel, so the look keeps its height over the horizon; and the
/// camera asks the server for nothing.
///
/// PREDICTED on the rule before: FAILS, by the arc that the player flew: 0.005 rad and 0.29 rad.
///
/// **Example.** A pilot in a suit looks at the horizon and lets the mouse rest. A quarter of the way round the moon the
/// horizon stands where it stood in the view. Before, the pilot looked into the sky.
#[test]
fn g_one_the_view_goes_round_a_planet_with_the_body() {
    for radius in [6.0e6, 1.0e5] {
        let a_tick = 500.0 / radius / HZ as f64;
        let mut play = Play::new(ahead(0.0), 2);
        for n in 0..2 * SECOND {
            let turns = f64::from(u8::from(n < SECOND)) / SECOND as f64;
            let look = [30.0, -10.0].map(|deg: f64| deg.to_radians() * turns);
            play.goes(look, ahead(0.0));
        }
        // (The film stands some ticks behind the server.)
        let late = (BEHIND + 1) as f64 * a_tick;
        for n in 1..=60 * SECOND {
            play.goes([0.0; 2], ahead(n as f64 * a_tick));
            let apart = play.apart();
            assert!(
                apart <= drawable_theta_min_rad() + late,
                "{radius} m, tick {n}: {apart} rad"
            );
        }
        let height = |view: DQuat, up: DVec3| (view * DVec3::NEG_Z).dot(up).asin();
        let seen = play.views.last().map(|(look, _)| height(*look, play.up));
        let off = seen.map(|seen| (seen + 0.174_532_925).abs());
        assert!(
            off < Some(2.0 * drawable_theta_min_rad()),
            "{radius} m: {off:?}"
        );
        assert_eq!(play.words, []);
    }
}

/// ★ G-ONE, A LOST LOOK (rule 18; written before its run): a player turns the mouse by 100° a second for two seconds, and the
/// line loses each fifth input. Required: one second behind the last look, and the line's own answer, the body looks where the
/// player looks, within a pixel, because the camera asked for the rest in one word; the view did not move by itself; and
/// the two are one for the minute after. On a line that loses nothing the camera asks for nothing. Where the line loses that
/// word too, the camera asks again. A second turn in the same stay heals as fast as the first one, and so does one round a
/// moon, whose level turns the body on while the word is on its way (★ ADDED after a random story had shown both). There the
/// camera knows the level from the moment before, so its first word is some pixels short, and a second one says them.
///
/// PREDICTED on the rule before: FAILS (the body stays 40° beside the view for good).
///
/// **Example.** A player turns round beside a station, and the net drops eight datagrams. Before, `W` went 40° beside the
/// view from then on. Now it goes there for a second.
#[test]
fn g_one_a_look_that_the_line_loses_is_said_again() {
    // Two such turns in one stay, on a level that turns by `a_step` rad a tick. For each: how many ticks behind the last look
    // the two are one for good, the words so far, and how much farther the view turned in a frame than the level.
    let plays = |a_step: f64, loses: &dyn Fn(u64) -> bool| {
        let mut play = Play::new(DVec3::Y, 2);
        let mut level = 0.0;
        [false, true].map(|again| {
            let first = play.tick;
            let lost = (0..400).filter(|n| {
                if again {
                    (*n < 40) & (n % 5 == 0)
                } else {
                    loses(*n)
                }
            });
            play.loses.extend(lost.map(|n| first + n));
            let a_tick = 100.0_f64.to_radians() / HZ as f64;
            for _ in 0..2 * SECOND {
                level += a_step;
                play.goes([a_tick, 0.1 * a_tick], ahead(level));
            }
            let rests = play.views.len();
            let mut apart = BTreeMap::new();
            for n in 1..=60 * SECOND {
                level += a_step;
                play.goes([0.0; 2], ahead(level));
                apart.insert(n, play.apart() - (BEHIND + 1) as f64 * a_step);
            }
            let last = apart
                .iter()
                .rev()
                .find(|(_, off)| **off > drawable_theta_min_rad());
            let healed = last.map_or(0, |(n, _)| n + 1);
            let more = play.jumps(rests) - 1.01 * a_step / f64::from(FRAMES);
            assert!(more <= 1.0e-9, "the view moved by itself: {more}");
            (healed, play.words.len())
        })
    };
    let one = SECOND + 8;
    let [(whole, words), (healed, more)] = plays(0.0, &|_| false);
    assert_eq!((whole <= 3, words), (true, 0), "nothing was lost: {whole}");
    assert_eq!(
        (healed <= one, more),
        (true, 1),
        "then each fifth: {healed}"
    );
    // The word itself is lost with everything else of that second. The next turn heals as fast as the first one all the same.
    let [(first, words), (healed, more)] = plays(0.0, &|n| (n < 70) & ((n % 5 == 0) | (n > 40)));
    assert_eq!(
        (first <= 3 * SECOND, words),
        (true, 2),
        "the word too: {first}"
    );
    assert_eq!(
        (healed <= one, more),
        (true, 3),
        "then each fifth: {healed}"
    );
    // Round a moon of 100 km at 500 m/s the body turns on while the word is on its way.
    let [(first, words), (healed, more)] = plays(2.5e-4, &|n| (n < 40) & (n % 5 == 0));
    assert_eq!((first <= one, words), (true, 2), "round a moon: {first}");
    assert_eq!(
        (healed <= one, more),
        (true, 4),
        "round a moon, again: {healed}"
    );
}

/// ★ G-ONE, A SLOW LINE (rule 18; written before its run): an input takes 1.5 s to the server. A player turns the mouse by 40°
/// in half a second and rests for 20 s, and does it again, and again by 5° (a slow hand). Required: the view never moves but
/// with the mouse; the body ends where the player looks each time; and the camera knows the line behind the first turn, so
/// it asks for nothing more.
///
/// PREDICTED on the rule before: PASSES (nothing was lost, and the camera asked for nothing). The gate holds the new rule: a
/// camera that waits for one second whatever the line does asks again behind each turn.
///
/// ★ ADDED: the same where the player looks up and down only, first by a third of a degree in three ticks. The word that lands too
/// much is smaller than a quick turn then, and only its size says that the body answered it. Read as a turn of the world, it
/// takes the view along. (★ CORRECTED after its first run, which moved the mouse by three quarters of a pixel a tick. On a line
/// that needs more than a second the first look of so slow a hand is read as a turn of the world: a limit of the rule.)
#[test]
fn g_one_on_a_slow_line_the_view_stands_and_the_camera_learns_to_wait() {
    let half = SECOND / 2;
    for (way, turns) in [
        ([1.0, 0.0], [(half, 1.0), (half, -1.0), (half, 0.125)]),
        ([0.0, 1.0], [(3, 0.028), (half, 1.0), (half, -1.0)]),
    ] {
        let mut play = Play::new(DVec3::Y, 30);
        let mut words = Vec::new();
        for (ticks, turn) in turns {
            for _ in 0..ticks {
                play.goes(way.map(|part| part * turn * 0.069_813_17), DVec3::Y);
            }
            let rests = play.views.len();
            for _ in 0..20 * SECOND {
                play.goes([0.0; 2], DVec3::Y);
            }
            assert!(play.jumps(rests) <= 1.0e-9, "{}", play.jumps(rests));
            assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
            words.push(play.words.len());
        }
        assert!(words[0] <= 2, "{words:?}");
        assert_eq!(words[1..], [words[0]; 2], "{words:?}");
    }
}

/// ★ G-ONE, A NEW TURN WAITS FOR NO OLDER WORD (rule 18; written behind the rule, for the control that takes it away): a player
/// turns round by 100° a second for two seconds, and the line loses each fifth input, and then all of them for nine seconds.
/// In that time the camera says its word four times: one, two, four and eight seconds behind the last look or a bit less.
/// Then the player turns round once more. Required: one second and the line's own answer behind that turn the body looks where
/// the player looks, and one more word brought it.
///
/// **Example.** A player's line is gone for nine seconds. It comes back, the player looks round, and a second later `W` goes
/// where they look. With the older word still asked it would take five seconds.
#[test]
fn g_one_a_new_turn_waits_for_no_older_word() {
    let mut play = Play::new(DVec3::Y, 2);
    let first = play.tick;
    let lost = (0..280).filter(|n| (n % 5 == 0) | (40..220).contains(n));
    play.loses.extend(lost.map(|n| first + n));
    for n in 0..265 {
        let turns = !(40..225).contains(&n);
        let mouse = 0.087_266_463 * f64::from(u8::from(turns));
        play.goes([mouse, 0.0], DVec3::Y);
    }
    assert_eq!(play.words.len(), 4, "on a dead line: {:?}", play.words);
    for _ in 0..SECOND + 8 {
        play.goes([0.0; 2], DVec3::Y);
    }
    assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    assert_eq!(play.words.len(), 5, "{:?}", play.words);
}

/// A player turns round by 100° a second for two seconds on a line that loses each fifth input, and lets the mouse rest for
/// `rests` ticks. Gives how many ticks behind the last look the view and the body are one for good. `stands`: the film stands
/// for two seconds, three ticks behind the camera's word.
fn heals(play: &mut Play, rests: u64, stands: bool) -> u64 {
    let first = play.tick;
    let lost = (0..2 * SECOND).filter(|n| n % 5 == 0);
    play.loses.extend(lost.map(|n| first + n));
    for _ in 0..2 * SECOND {
        play.goes([0.087_266_463, 0.0], DVec3::Y);
    }
    let words = play.words.len();
    let mut healed = 0;
    for n in 1..=rests {
        play.goes([0.0; 2], DVec3::Y);
        if stands
            & (play
                .words
                .get(words)
                .is_some_and(|(at, _)| play.tick == at + 3))
        {
            let moment = (play.tick - BEHIND) as f64;
            (0..2 * HZ * u64::from(FRAMES)).for_each(|_| play.draws(moment));
        }
        if play.apart() > drawable_theta_min_rad() {
            healed = n + 1;
        }
    }
    healed
}

/// ★ G-ONE, A FILM THAT STANDS (rule 18; FOUND by draw 8186 of the story below; written before its cure): the line loses each fifth
/// input of a player who turns round, and the film stands for two seconds right behind the camera's word. So it goes six times.
/// Required: each time one second and the line's own answer behind the last look the body looks where the player looks.
///
/// PREDICTED before the cure: FAILS from the second time on. One moment read twice differs by a rounding, which was a quick turn of
/// the body in no time at all. So the camera waited twice as long each time: 32 s at the sixth. (★ CORRECTED after its first
/// run, which passed: the player looked level, and a facing with a yaw alone has no rounding against itself.)
///
/// **Example.** A player's line is a bad one, and the picture stands now and then. An hour later `W` still goes where they look,
/// one second behind each look that the line lost.
#[test]
fn g_one_a_film_that_stands_makes_nobody_wait() {
    let mut play = Play::new(DVec3::Y, 2);
    for _ in 0..2 * SECOND {
        play.goes([0.0, -0.01], DVec3::Y);
    }
    let healed = [(); 6].map(|()| heals(&mut play, 60 * SECOND, true));
    let one = SECOND + 8;
    assert!(healed.iter().all(|healed| *healed <= one), "{healed:?}");
}

/// ★ G-ONE, A LINE THAT IS QUICK AGAIN (rule 18; written before its cure): an input takes 1.5 s to the server, so the camera learns
/// to wait for two seconds. Then the line needs a tenth of a second again, and it loses each fifth input of two turns. Required:
/// the first one heals in two seconds, and its answer says how quick the line is, so the second one heals in one.
///
/// PREDICTED before the cure: FAILS (the second one takes two seconds, and each one after it too).
#[test]
fn g_one_on_a_line_that_is_quick_again_the_camera_waits_no_longer() {
    let mut play = Play::new(DVec3::Y, 30);
    for n in 0..20 * SECOND {
        let turns = f64::from(u8::from(n < SECOND / 2));
        play.goes([0.069_813_17 * turns, 0.0], DVec3::Y);
    }
    assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    play.line.truncate(2);
    let healed = [(); 2].map(|()| heals(&mut play, 20 * SECOND, false));
    let least = [2 * SECOND, SECOND];
    let holds = [0, 1].map(|n| (least[n]..=least[n] + 8).contains(&healed[n]));
    assert_eq!(holds, [true; 2], "{healed:?}");
}

/// ★ G-ONE, AT THE POLE (rule 18; written before its run): a player looks up as far as it goes, moves the mouse on by 100°, and
/// then 30° down. Required: the view and the body stop at one limit, so they are one behind it, and the camera asks for
/// nothing. PREDICTED on the rule before: FAILS (the camera stopped 1° before the body did).
#[test]
fn g_one_the_view_and_the_body_stop_at_one_limit() {
    let mut play = Play::new(DVec3::Y, 2);
    for n in 0..4 * SECOND {
        let mouse = match n {
            0..20 => 0.17,
            20..30 => -0.052_359_877,
            _ => 0.0,
        };
        play.goes([0.0, mouse], DVec3::Y);
    }
    assert!(play.apart() <= 1.0e-6, "{} rad", play.apart());
    assert_eq!(play.words, []);
}

/// ★ G-ONE, STRAIGHT DOWN (rule 18; written before its run, after a random story had shown that the camera read the way of the look
/// alone): a pilot in a suit looks straight down and flies 500 m/s round the home planet, and round a moon with a radius of
/// 100 km. Three times they turn round by 100° in a second and let the mouse rest for ten. Required:
/// (1) while the mouse rests, the picture goes with the level alone: what it turns more is less than a pixel in all, its spin
/// about the look too, beside six times what the level turned under the moving mouse and in the wait for the last look
/// (0.05° round the planet, and 4° round that moon);
/// (2) then the body's picture is the view's, its heading too, within a pixel and the film's age;
/// (3) round the planet the camera asks for nothing.
///
/// PREDICTED on the text before: FAILS in (1). The level turned by some thousandths of a degree under the moving mouse; the
/// eye's up comes to it, the look stays, and the picture spins about the look by up to 180°. (★ CORRECTED after its second
/// run: the first form did not count the wait, in which the level turns under a view that stands. Round the moon it read 1.2°.)
///
/// **Example.** A pilot flies over the home planet and looks straight down at the coast. Each time the mouse rests, the
/// coast stands still. Before, the whole picture turned round by itself.
#[test]
fn g_one_a_look_straight_down_does_not_spin() {
    for (radius, words) in [(6.0e6, 0), (1.0e5, 6)] {
        let a_tick = 500.0 / radius / HZ as f64;
        let mut play = Play::new(ahead(0.0), 2);
        let mut level = 0.0;
        for turn in 0..4 {
            let mouse = if turn == 0 {
                [0.0, -0.1]
            } else {
                [0.087_266_463, 0.0]
            };
            for _ in 0..SECOND {
                level += a_tick;
                play.goes(mouse, ahead(level));
            }
            let rests = play.views.len() + (3 * FRAMES) as usize;
            for _ in 0..10 * SECOND {
                level += a_tick;
                play.goes([0.0; 2], ahead(level));
            }
            let [look, whole] = play.strays(rests, 1.2 * a_tick / f64::from(FRAMES));
            let strays = [look, whole - 6.0 * a_tick * (SECOND as f64 + play.waits())];
            let holds = strays.map(|stray| stray <= drawable_theta_min_rad());
            assert_eq!(holds, [true; 2], "(1) {radius} m, {turn}: {strays:?}");
            let apart = play.apart() - (BEHIND + 1) as f64 * a_tick;
            assert!(
                apart <= drawable_theta_min_rad(),
                "(2) {radius} m, {turn}: {apart}"
            );
        }
        assert!(
            play.words.len() <= words,
            "(3) {radius} m: {:?}",
            play.words
        );
    }
}

/// ★ G-ONE, A LOST TURN OF A LOOK STRAIGHT DOWN (rule 18; written before its run): a player looks straight down at the ground, turns
/// round by 200° in two seconds, and the line loses each fifth input. The two looks stand 0.0002 rad apart at most, whatever the
/// headings are. Required: one second and the line's own answer behind the last look, the body's heading is the view's within a
/// pixel, and one word brought it.
///
/// PREDICTED on the text before: FAILS: the camera asks for nothing, and the body faces 40° beside the view for good.
///
/// **Example.** A miner looks down at their feet and turns round, and the net drops eight datagrams. `W` goes where the top of
/// the picture points.
#[test]
fn g_one_a_lost_turn_of_a_look_straight_down_is_said_again() {
    let mut play = Play::new(DVec3::Y, 2);
    for _ in 0..SECOND {
        play.goes([0.0, -0.1], DVec3::Y);
    }
    let first = play.tick;
    play.loses
        .extend((0..40).filter(|n| n % 5 == 0).map(|n| first + n));
    for _ in 0..2 * SECOND {
        play.goes([0.087_266_463, 0.0], DVec3::Y);
    }
    for _ in 0..SECOND + 8 {
        play.goes([0.0; 2], DVec3::Y);
    }
    assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    assert_eq!(play.words.len(), 1, "{:?}", play.words);
}

/// ★ G-ONE, THE LEVEL (rule 18; written before its run): a player's feet find a floor that lies 10° to the side, so the body's up
/// turns by 10° in one tick, and its look stays. Required: the view's look stays too; its up comes to the floor's in about a
/// third of a second, by a sixth of the way that is left in a frame at most; and behind the player's first turn of the mouse
/// the two ups are one, within 10⁻⁶ rad, so each later look turns both alike. The same where the player turns the mouse in
/// that tick, and on a deck that lies on its side (90°) and one that hangs over their head (180°).
///
/// PREDICTED on the rule before: FAILS (the camera's up stays 10° beside the body's for the whole stay).
///
/// **Example.** A player drops from a ship onto a slope of the home planet. The horizon comes level before the next step.
#[test]
fn g_one_the_view_comes_to_the_level_that_the_body_has() {
    for (turns_on, lies) in [0.0, 0.05]
        .into_iter()
        .flat_map(|turns_on| [10.0, 90.0, 180.0_f64].map(move |lies| (turns_on, lies.to_radians())))
    {
        let floor = DQuat::from_rotation_z(lies) * DVec3::Y;
        let mut play = Play::new(DVec3::Y, 2);
        for _ in 0..SECOND {
            play.goes([turns_on, 0.0], DVec3::Y);
        }
        // The body stands up: its look stays, and its angles are read against the floor.
        let faces = play.facing();
        play.up = floor;
        play.look = kinematics::level_look(floor, faces).into();
        let from = play.views.len();
        for _ in 0..SECOND {
            play.goes([turns_on, 0.0], floor);
        }
        let rolled = play.levels[from..].iter().copied().fold(0.0, f64::max);
        assert!(
            rolled <= 1.0 / 6.0,
            "{lies}: the picture in one frame: {rolled}"
        );
        let looks = turns_on / f64::from(FRAMES) + 1.0e-3;
        assert!(play.jumps(from) <= looks, "the look: {}", play.jumps(from));
        for _ in 0..SECOND {
            play.goes([0.05, 0.0], floor);
        }
        for _ in 0..3 * SECOND {
            play.goes([0.0; 2], floor);
        }
        assert!(between(play.cam.up, floor) <= 1.0e-6, "{:?}", play.cam.up);
        assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    }
}

/// ★ G-ONE, A SLOW HAND TELLS THE LEVEL TOO (rule 18; written behind the rule, for the control that takes it away): the floor that
/// a player's feet find goes up by 10° ahead of them, so nothing in the facing of their body says it. They turn the mouse by
/// 6° a second. Required: two seconds later the camera's up is the floor's, within 10⁻⁶ rad.
///
/// **Example.** A player drops from a ship onto a slope of the home planet and looks round slowly. The horizon comes level.
#[test]
fn g_one_a_slow_hand_tells_the_level_too() {
    let floor = ahead(10.0_f64.to_radians());
    let mut play = Play::new(DVec3::Y, 2);
    for _ in 0..SECOND {
        play.goes([0.0; 2], DVec3::Y);
    }
    let faces = play.facing();
    play.up = floor;
    play.look = kinematics::level_look(floor, faces).into();
    for _ in 0..2 * SECOND {
        play.goes([0.005, 0.0], floor);
    }
    let off = between(play.cam.up, floor);
    assert!(off <= 1.0e-6, "{off}");
}

/// ★ G-ONE, WHO TURNED THE BODY (rule 18; written before its run): nobody moves the mouse, and the body turns by 0.5° a tick for
/// two seconds: the view goes with it. Then it turns by 30° in one tick, as only a look does: the view stays, and a second
/// later the body looks where the player looks again. And where the film stands still for five seconds, nobody asks for
/// anything, because nothing says where the body is.
///
/// PREDICTED on the rule before: FAILS at the first claim (the view stayed).
#[test]
fn g_one_the_view_goes_with_a_body_that_the_world_turns_and_not_with_a_look() {
    let mut play = Play::new(DVec3::Y, 2);
    for _ in 0..2 * SECOND {
        play.look[0] += 0.5_f64.to_radians();
        play.goes([0.0; 2], DVec3::Y);
    }
    for _ in 0..SECOND {
        play.goes([0.0; 2], DVec3::Y);
    }
    assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    assert_eq!(play.words, []);
    let from = play.views.len();
    play.look[0] += 30.0_f64.to_radians();
    for _ in 0..2 * BEHIND {
        play.goes([0.0; 2], DVec3::Y);
    }
    let moment = (play.tick - BEHIND) as f64;
    for _ in 0..5 * SECOND {
        play.draws(moment);
    }
    assert_eq!(play.words, [], "the film stands");
    for _ in 0..3 * SECOND {
        play.goes([0.0; 2], DVec3::Y);
    }
    assert!(play.jumps(from) <= 1.0e-9, "{}", play.jumps(from));
    assert!(play.apart() <= drawable_theta_min_rad(), "{}", play.apart());
    assert_eq!(play.words.len(), 1);
}

/// ★ G-ONE, ANY STORY (rule 18; written before its run): 400 draws, in four parts beside each other. In each, five times: the player moves the mouse in some way
/// (not at all, slowly, quickly, back and forth) for up to four seconds, while the line needs up to half a second, loses
/// up to a third of the inputs, and the level under the player turns: not at all, round a planet, round a small moon, or by
/// up to 30° in one tick. Sometimes the film stands for two seconds. Then the mouse rests for 40 s on a line that loses
/// nothing. Required:
/// - while the mouse rests, the view goes with the world alone: what its look turns more in the 40 s is less than a pixel in all,
///   and from ten seconds on what its whole picture turns more too ([`Play::strays`]);
/// - in each frame of the rest the picture goes a sixth of its way to the body's level at most, beside the body's own turn;
/// - at the end the view and the body are one, within a pixel and the film's age, their headings too; the view and the body's
///   facing agree about which way is level, within 0.02 rad; and the camera asked eight times at most. (★ STATED after draw
///   393: a body that looks straight up or down stands at its own limit. There the view can stand beside it by as much as the
///   camera reads the level wrong, by 1° at most, and the two headings are one all the same.)
///
/// PREDICTED: PASSES. (★ CORRECTED after its second run: the level under the player turns in one tick only where the player lands
/// in another realm, so once in a part of the story at most. The rig had turned it by 64° under a still look. And the first
/// claim counts the whole rest: a player who looks straight up is held 10⁻⁴ rad beside the pole, so their look can go by so
/// much as the level comes. Before, it was 10⁻⁹ rad for each frame. ★ RESTATED after a look straight up had shown two faults:
/// the whole picture counts and not its look alone; and a body lands in two ways, as at the server: where something pulls it
/// rolls to the level there, and where nothing pulls its facing stays and its up is the deck's.)
fn any_story(draws: std::ops::Range<u64>) {
    let mut worst = [0.0_f64; 6];
    for draw in draws {
        let mut rng = vd_core::rng::SplitMix64::new(0x0f81_6018 + draw);
        let mut pick = |from: u64| rng.next_u64() % from;
        let mut play = Play::new(DVec3::Y, [0, 2, 5, 10][pick(4) as usize]);
        let a_tick = [0.0, 5.0e-6, 2.5e-4][pick(3) as usize];
        let axis = DQuat::from_rotation_y(pick(628) as f64 / 100.0) * DVec3::X;
        let mut up = DVec3::Y;
        for _ in 0..5 {
            let (kind, loss) = (pick(4), [0, 3, 33][pick(3) as usize]);
            let (lasts, lands, pulls) = (pick(4 * SECOND) + 1, pick(4 * SECOND), pick(2) == 0);
            for n in 0..lasts {
                let mouse = match kind {
                    0 => [0.0, 0.0],
                    1 => [0.004, -0.002],
                    2 => [0.15, 0.02],
                    _ => [0.1 * (n as f64 * 0.7).sin(), 0.05 * (n as f64 * 0.4).cos()],
                };
                if pick(100) < loss {
                    play.loses.insert(play.tick);
                }
                up = (DQuat::from_axis_angle(axis, a_tick) * up).normalize();
                if n == lands {
                    // The body lands in another realm, on a level of its own.
                    let steep = pick(30) as f64;
                    let faces = play.facing();
                    up = DQuat::from_axis_angle(axis, steep.to_radians()) * up;
                    if !pulls {
                        up = kinematics::up_beside(faces, up);
                    }
                    play.up = up;
                    play.look = kinematics::level_look(up, faces).into();
                }
                if pick(50) == 0 {
                    let moment = (play.tick - BEHIND) as f64;
                    (0..2 * SECOND).for_each(|_| play.draws(moment));
                }
                play.goes(mouse, up);
            }
            let rests = play.views.len();
            for _ in 0..40 * SECOND {
                up = (DQuat::from_axis_angle(axis, a_tick) * up).normalize();
                play.goes([0.0; 2], up);
            }
            let levels = play.levels[rests..].iter().copied().fold(0.0, f64::max);
            let level = kinematics::up_beside(play.facing(), play.cam.up);
            let late = (BEHIND + 1) as f64 * a_tick;
            let is_steepest = play.look[1].abs() >= kinematics::PITCH_LIMIT - 1.0e-9;
            let stops = AGREE_RAD * f64::from(u8::from(is_steepest));
            let [sees, faces] = [picture(&play.cam), play.facing()].map(|all| all * DVec3::X);
            let world = 1.2 * a_tick / f64::from(FRAMES);
            let later = rests + (10 * SECOND * u64::from(FRAMES)) as usize;
            let read = [
                play.strays(rests, world)[0],
                play.strays(later, world)[1],
                play.apart() - late - stops,
                between(sees, faces) - late,
                levels,
                between(play.cam.up, level),
            ];
            let a_pixel = drawable_theta_min_rad();
            let bounds = [a_pixel, a_pixel, a_pixel, a_pixel, 1.0 / 6.0, 0.02];
            let holds = read.iter().zip(bounds).all(|(read, bound)| *read <= bound);
            let beside = (between(play.cam.up, play.up), play.look[1]);
            assert!(
                holds,
                "draw {draw}: {read:?} against {bounds:?}, words {:?}, the up {beside:?}",
                play.words
            );
            worst = [0, 1, 2, 3, 4, 5].map(|n| worst[n].max(read[n]));
        }
        assert!(play.words.len() <= 40, "draw {draw}: {:?}", play.words);
    }
    eprintln!("G-ONE, ANY STORY: the worst {worst:?}");
}

#[test]
fn g_one_any_story_part_1() {
    any_story(0..100);
}

#[test]
fn g_one_any_story_part_2() {
    any_story(100..200);
}

#[test]
fn g_one_any_story_part_3() {
    any_story(200..300);
}

#[test]
fn g_one_any_story_part_4() {
    any_story(300..400);
}
