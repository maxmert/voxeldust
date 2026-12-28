//! ★ F8-16a's GATES: THE TWO COMPUTERS OF A HAND-OVER HAVE THE THING AT ONE PLACE AT EACH TICK (rulings PH42, PH55 and PH83;
//! the step 1 plan's §3.124 part A, items 2 to 6; every gate and every tolerance written before its run).
//!
//! At each edge two computers step one thing for some ticks: the one that it leaves, for the old picture, and the one that
//! it enters, for the new one. The picture changes in one of those ticks. So a difference between the two is a step of the
//! player's view, and a tick with no figure is a blink.
//!
//! **Example.** A player floats into a ship that rolls. The star system's computer and the ship's computer both have the
//! player for three ticks. In the frame in which the picture becomes the ship's picture the player is where the player was.

use super::long_gap::{
    F, PLANET, PLANET_FRAME, PLANET_R_M, Thing, Told, in_the_planets_frame, lands, planet_rig_with,
    record_of, says_as_it_lands, secs, the_record_leaves, tick_to, window_of, word_that_gives,
};
use super::loose::{GRANT_TICK, LooseRig, debris, home_regions};
use super::rest::{Ball, HOME_LEVEL_M};
use super::*;
use crate::stub::COPY_TICKS;
use crate::stub::drive::{OwnBody, RealmField, RealmLevel};
use crate::stub::pause::RealmPause;
use std::sync::Arc;
use vd_core::law::point_mass_pull;
use vd_core::occupant::EVA_SUIT;

/// Timers with a short life of a request (its budget is spent 20 ticks after it) and an armed hold of the source.
fn armed_with_a_short_request() -> StubConfig {
    StubConfig {
        request_ttl_ticks: 10,
        crossing_redrive_budget: 1,
        handoff_hold_ttl_ticks: 21,
        rows_life_ticks: 256,
        ..config()
    }
}

/// The lease of the realm lapses at the next tick, and must be confirmed each 5 ticks from now on.
fn the_lease_lapses(rig: &mut Rig) {
    let mut timers = rig.world.resource_mut::<StubConfig>();
    timers.realm_recheck_interval = 2;
    timers.self_fence_grace_ticks = 5;
}

/// The player's copy on `rig`.
fn the_player(rig: &Rig) -> Dot {
    rig.world.resource::<Dots>().0[&SESSION]
}

/// ★ G-BOARDING (§3.124 item 4; FOUND by a review), on a ship's shard, with an engine and with none. A player flies at
/// 6 m/s into a ship, and the promote comes 8 ticks after the record, or 22, which is the whole window. The source's copy
/// flies on along the player's line, for one window at most, and the old picture can show it until `COPY_TICKS` + 1 ticks
/// after the promote. Required, to 1 mm:
/// 1. from the promote until then the ship's shard has the player on that line;
/// 2. behind it a ship with an engine holds its player at the controls: the player stands, at a speed of nought, states a
///    reach of nought, and goes nowhere. Before that tick the player states no reach there.
///
/// **Example.** A player flies at 15 m/s into a parked ship. The ship's computer takes the player over in tick 503, and the
/// picture changes in tick 505. In that tick the player is where the star system's picture has them. Before, the view went
/// back by 0.75 m for each tick between the two.
///
/// PREDICTED on the text before f48: FAILS with an engine at a gap of 8 ticks: from one tick after the promote on the
/// player stands 0.3 m behind the line for each tick, and states a reach from the promote's own tick on.
#[test]
fn g_boarding_a_player_at_the_controls_flies_on_as_long_as_the_old_picture_can_show_them() {
    let ship = NodeKind::Shard(crate::capability::profiles::ship().expect("ship profile"));
    let glide = COPY_TICKS + 1;
    let (mut off, mut held) = (Vec::new(), Vec::new());
    for (engine, gap) in [(false, 8_u64), (true, 8), (true, 22)] {
        let mut rig = planet_rig_with(ship, config());
        let w = window_of(&rig);
        rig.world
            .insert_resource(OwnBody(engine.then(super::pilot::a_built_hull)));
        let record = in_the_planets_frame(PLANET_R_M - 5.0, -6.0);
        let _ = lands(&mut rig, Thing::Player, PLANET, record, (F, F + gap));
        let stands_from = [u64::MAX, (gap + glide).min(w)][usize::from(engine)];
        for k in 0..=glide + 6 {
            let _ = (k > 0).then(|| tick_to(&mut rig, F + gap + k, vec![]));
            let dot = the_player(&rig);
            let steps = (gap + k).min(stands_from);
            let line = record.vel * (steps as f64 * config().tick_dt_s);
            let far = (dot.pose.pos.delta_m(record.pos, PLANET_FRAME.tier()) - line).length();
            off.extend((far > 1.0e-3).then_some((engine, gap, k, far)));
            let is_held = (
                dot.pose.vel == DVec3::ZERO,
                dot.walker().window_travel_m == Some(0.0),
            );
            let stands = gap + k >= stands_from;
            held.extend((is_held != (stands, stands)).then_some((engine, gap, k, is_held)));
        }
    }
    assert_eq!(
        (off, held),
        (Vec::new(), Vec::new()),
        "(an engine, the gap, the tick behind the promote, metres off the line), and (…, it has no speed, a reach of nought)"
    );
}

/// ★ G-BOARDING, WITH AN INPUT AT EACH TICK (F8-16a, rule 4; FOUND by a reader before the commit; written before the cure),
/// on a ship's shard with an engine. The gate above says no input, and a client says one at each step, also with no key
/// held. The words of a tick come in two orders: the input behind the promote, as the shipped line brings them, or before
/// it. Required, to 1 mm: from the promote on the ship's shard has the player on the line of the source's copy until
/// `COPY_TICKS` + 1 ticks after it, and there the player stands.
///
/// PREDICTED before the cure: FAILS: the first input ends the arrival, so the player stands in the promote's own tick: 0.3,
/// 0.6, 0.9 and 1.2 m behind the line, one tick more at each tick.
///
/// **Example.** A player flies at 15 m/s into a parked ship with the forward key held. Before, the view went back by 0.75
/// to 3 m at the door, at nearly each boarding.
#[test]
fn g_boarding_a_player_whose_client_says_an_input_a_tick_flies_on_too() {
    let ship = NodeKind::Shard(crate::capability::profiles::ship().expect("ship profile"));
    let (gap, glide) = (8_u64, COPY_TICKS + 1);
    let (mut off, mut stands) = (Vec::new(), Vec::new());
    for (input_last, forward) in [(true, 0.0), (true, 1.0), (false, 0.0), (false, 1.0)] {
        let mut rig = planet_rig_with(ship, config());
        rig.world
            .insert_resource(OwnBody(Some(super::pilot::a_built_hull())));
        let record = in_the_planets_frame(PLANET_R_M - 5.0, -6.0);
        let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
        let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
        for k in 0..=gap + glide + 3 {
            let mut words = Vec::new();
            words.extend((k == 0).then(|| record_of(Thing::Player, PLANET, record)));
            words.extend((k == gap).then(|| word_that_gives(&rig, Thing::Player)));
            let said = input_msg(6 + k, Fence(1), [forward, 0.0, 0.0], [0.0, 0.0]);
            words.insert([0, words.len()][usize::from(input_last)], said);
            let _ = tick_to(&mut rig, F + k, words);
            if k < gap {
                continue;
            }
            let dot = the_player(&rig);
            let steps = k.min(gap + glide);
            let line = record.vel * (steps as f64 * config().tick_dt_s);
            let far = (dot.pose.pos.delta_m(record.pos, PLANET_FRAME.tier()) - line).length();
            off.extend((far > 1.0e-3).then_some((input_last, forward, k - gap, far)));
            let is_still = dot.pose.vel == DVec3::ZERO;
            stands.extend((is_still != (k >= gap + glide)).then_some((
                input_last,
                forward,
                k - gap,
            )));
        }
    }
    assert_eq!(
        (off, stands),
        (vec![], vec![]),
        "(the input last, the stick, ticks behind the promote, metres off the line)"
    );
}

/// ★ G-FIRST-STICK (F8-16a, rule 4; FOUND by M32 on another order of the line's words; written before the cure), on two
/// shard kinds: a player flies into a realm where their own suit moves them, with the forward key held, and their client
/// says an input at each tick. The input of the promote's own tick comes before the promote, or behind it. Required, bit
/// for bit:
/// 1. in the promote's own tick the player is where the same record with no input is, so where the source's copy is;
/// 2. from then on the two orders have the player at one place, and the key moves them.
///
/// PREDICTED before the cure: FAILS: with the input behind the promote the suit pushes in the promote's own tick already,
/// so the player is 5 cm ahead of the copy there, and the two orders stay apart.
///
/// **Example.** A player flies out of a ship that turns, with the brake key held. The view does not step at the door,
/// whatever word comes first in that tick.
#[test]
fn g_first_stick_the_key_acts_from_the_tick_behind_the_take_over_on() {
    let gap = 6_u64;
    let tape = |kind: NodeKind, input_last: Option<bool>| -> Vec<StampedPose> {
        let mut rig = planet_rig_with(kind, config());
        let record = in_the_planets_frame(PLANET_R_M - 5.0, -6.0);
        let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
        let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
        let mut poses = Vec::new();
        for k in 0..=gap + 4 {
            let mut words = Vec::new();
            words.extend((k == 0).then(|| record_of(Thing::Player, PLANET, record)));
            words.extend((k == gap).then(|| word_that_gives(&rig, Thing::Player)));
            let said = input_msg(6 + k, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0]);
            let place = input_last.map(|is_last| [0, words.len()][usize::from(is_last)]);
            place
                .into_iter()
                .for_each(|at| words.insert(at, said.clone()));
            let _ = tick_to(&mut rig, F + k, words);
            poses.extend((k >= gap).then(|| the_player(&rig).pose));
        }
        poses
    };
    let mut wrong = Vec::new();
    let ship = NodeKind::Shard(crate::capability::profiles::ship().expect("ship profile"));
    for (kind, name) in [
        (planet_kind(), "a planet's shard"),
        (ship, "a ship's shard"),
    ] {
        let holds = tape(kind, None);
        let [first, last] = [false, true].map(|is_last| tape(kind, Some(is_last)));
        let moves = first[4].pos != holds[4].pos;
        let is_one = (
            first[0] == holds[0],
            last[0] == holds[0],
            first == last,
            moves,
        );
        if is_one != (true, true, true, true) {
            let ahead = last[0].pos.delta_m(holds[0].pos, PLANET_FRAME.tier());
            wrong.push((name, is_one, ahead));
        }
    }
    assert_eq!(
        wrong,
        [],
        "(the shard's kind, (the input first and the input last where the copy is, one place for both, the key moves), \
         how far ahead with the input last, metres)"
    );
}

/// ★ A REALM AT THE SEAM, a child of System 7: its bound, how fast it flies along Z and turns about Y there, and what its
/// body pulls (its `G·M` and the radius of its level; none for a realm that is no body).
#[derive(Clone, Copy)]
struct AtTheSeam {
    name: &'static str,
    bound_m: f64,
    flies_mps: f64,
    turns_radps: f64,
    gm: f64,
    level_m: Option<f64>,
}

/// A station that flies at 1 km/s and turns once a minute.
const STATION: AtTheSeam = AtTheSeam {
    name: "a station that turns",
    bound_m: 200.0,
    flies_mps: 1_000.0,
    turns_radps: 0.1,
    gm: 0.0,
    level_m: None,
};

/// A planet like the home planet: its realm reaches 30 000 km from its centre, it flies at 30 km/s and turns once in
/// three days.
const A_PLANET: AtTheSeam = AtTheSeam {
    name: "a planet that flies",
    bound_m: 3.0e7,
    flies_mps: 30_000.0,
    turns_radps: 2.42e-5,
    gm: 9.818 * 6.4e6 * 6.4e6,
    level_m: Some(6.4e6),
};

/// What stands off its place: the realm, the way, the computer, the thing, the ticks behind the record, how far, metres, and
/// for a player how far the body is turned from where it faced, radians.
type Off = (
    &'static str,
    &'static str,
    &'static str,
    Thing,
    u64,
    f64,
    f64,
);

impl AtTheSeam {
    /// Its place in System 7 at `at_s` seconds.
    fn at(self, at_s: f64) -> FramePlacement {
        let velocity = DVec3::Z * self.flies_mps;
        let centre = LatticePos::from_metres(
            DVec3::new(2.0e6, 0.0, 0.0) + velocity * at_s,
            config().frame.tier(),
        );
        FramePlacement {
            origin_cell: centre.cell(),
            origin: centre.offset(),
            velocity,
            orientation: DQuat::from_rotation_y(self.turns_radps * at_s),
            angular_velocity: DVec3::Y * self.turns_radps,
        }
    }

    /// Its region under System 7.
    fn region(self) -> RealmRegion {
        region_framed(
            PLANET,
            Some(config().realm),
            DVec3::ZERO,
            self.bound_m,
            PLANET_FRAME,
        )
    }

    /// System 7's computer, of `kind`: it authors this realm, and its field is the pull of the realm's body where the body
    /// is at the instant.
    fn outside(self, kind: NodeKind) -> Rig {
        let mut rig = super::long_gap::system_rig_with(kind, armed_with_a_short_request());
        let moves = MotionFn(Arc::new(move |at_s| self.at(at_s)));
        *rig.world.resource_mut::<RealmRegions>() =
            RealmRegions::new(vec![root_region(), own_region(), self.region()])
                .with_moving_children([(PLANET, moves)].into_iter().collect())
                .with_own_realm(config().realm);
        let field = move |at: DVec3, at_s: f64| {
            let here = self.at(at_s);
            let centre = LatticePos::at(here.origin_cell, here.origin)
                .delta_m(LatticePos::ORIGIN, config().frame.tier());
            point_mass_pull(self.gm, at - centre)
        };
        rig.world
            .insert_resource(RealmField(Some(vd_core::law::FieldFn(Arc::new(field)))));
        rig
    }

    /// This realm's own computer, of `kind`: System 7 tells it its row at each tick, and its field is its own body's pull.
    fn inside(self, kind: NodeKind) -> Rig {
        let mut rig = planet_rig_with(kind, armed_with_a_short_request());
        let round = region(config().realm, None, DVec3::ZERO, 1.0e12);
        *rig.world.resource_mut::<RealmRegions>() =
            RealmRegions::new(vec![round, self.region()]).with_own_realm(PLANET);
        let field = move |at: DVec3, _| point_mass_pull(self.gm, at);
        rig.world
            .insert_resource(RealmField(Some(vd_core::law::FieldFn(Arc::new(field)))));
        rig.world.insert_resource(RealmLevel(self.level_m));
        rig.world
            .insert_resource(Told(MotionFn(Arc::new(move |at_s| self.at(at_s)))));
        rig
    }

    /// Where `pose` stands at the tick `t`, seen from this realm's centre, in the axes of System 7.
    fn arm_of(self, pose: &StampedPose, t: u64) -> DVec3 {
        let here = self.at(secs(t));
        let tier = pose.frame.tier();
        if pose.frame == PLANET_FRAME {
            here.orientation * pose.pos.delta_m(LatticePos::ORIGIN, tier)
        } else {
            pose.pos
                .delta_m(LatticePos::at(here.origin_cell, here.origin), tier)
        }
    }

    /// The record of a thing that crosses this realm's edge at the tick F at 6 m/s. One that goes up went round with the
    /// realm until then, so it has that speed in the realm's own frame. One that comes down flew beside the realm at that
    /// speed in System 7, so in the realm's frame it goes against the realm's turn too. (★ CORRECTED after red_t90: the first
    /// draft let the second one go round with the planet at 726 m/s, 30 000 km out.)
    fn record(self, is_up: bool) -> StampedPose {
        let (x_m, vx, round) = [
            (self.bound_m - 70.0, -6.0, self.turns_radps),
            (self.bound_m + 120.0, 6.0, 0.0),
        ][usize::from(is_up)];
        let mut record = in_the_planets_frame(x_m, vx);
        record.vel -= (DVec3::Y * round).cross(DVec3::X * x_m);
        // (The body does not stand along the axis of the turn: the turn moves its own up too. ADDED after a control showed
        // that no gate held it.)
        record.orient = DQuat::from_rotation_x(0.5);
        record
    }

    /// `record` as System 7 has it.
    fn in_system_7(self, record: &StampedPose) -> StampedPose {
        let here = self.at(secs(F));
        let arm = self.arm_of(record, F);
        let mut pose = StampedPose::at_rest(config().frame, DVec3::ZERO, record.universe_tick);
        pose.pos =
            LatticePos::at(here.origin_cell, here.origin).translated(arm, config().frame.tier());
        pose.vel = here.velocity + here.angular_velocity.cross(arm) + here.orientation * record.vel;
        pose.orient = here.orientation * record.orient;
        pose
    }

    /// ★ THE TRUTH, computed here and not by a shard: where the thing of `record` stands `k` ticks later, seen from this
    /// realm's centre, in the axes of System 7. It flies straight on beside the realm; a thing that nothing holds falls by
    /// the body's pull too, which is one pull over a way of some metres.
    fn truth(self, record: &StampedPose, thing: Thing, k: u64) -> DVec3 {
        let here = self.at(secs(F));
        let arm = self.arm_of(record, F);
        let vel = here.orientation * record.vel + here.angular_velocity.cross(arm);
        let falls = f64::from(u8::from(thing != Thing::Player));
        let t = k as f64 * config().tick_dt_s;
        arm + vel * t + point_mass_pull(self.gm, arm) * (falls * 0.5 * t * t)
    }

    /// ★ HOW FAR A PLAYER'S BODY IS TURNED from the truth `k` ticks behind the record, radians. The body keeps its turn in
    /// space: one that came down stood still in System 7, and one that goes up turns on with the realm. The way that it
    /// looks is read everywhere, and its up where nothing pulls: there no law says another one than its own.
    fn turned_off(self, record: &StampedPose, pose: &StampedPose, is_up: bool, k: u64) -> f64 {
        let own = [DQuat::IDENTITY, self.at(secs(F + k)).orientation]
            [usize::from(pose.frame == PLANET_FRAME)];
        let turned = [self.at(secs(F)), self.at(secs(F + k))][usize::from(is_up)].orientation;
        let ups = [DVec3::Y, DVec3::NEG_Z][usize::from(self.gm > 0.0)];
        let between = |axis: DVec3| {
            let (is, was) = (own * pose.orient * axis, turned * record.orient * axis);
            is.cross(was).length().atan2(is.dot(was))
        };
        between(DVec3::NEG_Z).max(between(ups))
    }

    /// The computer that the thing leaves, over one window: a player whose suit holds, and one who falls. The order to
    /// demote comes two ticks behind the record, so most of these ticks are the copy's.
    fn at_its_source(self, kind: NodeKind, is_up: bool) -> Vec<Off> {
        let record = self.record(is_up);
        let mut off = Vec::new();
        for thing in [Thing::Player, Thing::Faller] {
            let (mut rig, to, at_f) = if is_up {
                (self.inside(kind), config().realm, record)
            } else {
                (self.outside(kind), PLANET, self.in_system_7(&record))
            };
            let (entity, ..) = the_record_leaves(&mut rig, to, at_f);
            let mut dots = rig.world.resource_mut::<Dots>();
            let dot = dots.0.get_mut(&SESSION).expect("the player");
            dot.walker_mut().suit = Some(vd_core::occupant::Suit {
                engaged: Some(thing == Thing::Player),
                ..vd_core::occupant::Suit::worn(EVA_SUIT)
            });
            for k in 1..=window_of(&rig) {
                let demote = (k == 2).then(|| demote_msg(entity, Fence(2)));
                let _ = tick_to(&mut rig, F + k, demote.into_iter().collect());
                let pose = the_player(&rig).pose;
                let far = (self.arm_of(&pose, F + k) - self.truth(&record, thing, k)).length();
                let turned = self.turned_off(&record, &pose, is_up, k);
                off.push((
                    self.name,
                    WAYS[usize::from(is_up)],
                    "the source",
                    thing,
                    k,
                    far,
                    turned,
                ));
            }
        }
        off
    }

    /// The computer that the thing enters, at the word that gives it the thing: a player whose suit holds, one who falls, a
    /// crate and a hull.
    fn at_its_destination(self, kind: NodeKind, is_up: bool) -> Vec<Off> {
        let record = self.record(is_up);
        let mut off = Vec::new();
        for thing in [Thing::Player, Thing::Faller, Thing::Crate, Thing::Hull] {
            for gap in [1, 4, 22] {
                let (mut rig, to) = if is_up {
                    (self.outside(kind), config().realm)
                } else {
                    (self.inside(kind), PLANET)
                };
                let frame = rig.world.resource::<StubConfig>().frame;
                let at = lands(&mut rig, thing, to, record, (F, F + gap));
                let mut pose = StampedPose::at_rest(frame, DVec3::ZERO, UniverseTick(F + gap));
                pose.pos = at;
                let far = (self.arm_of(&pose, F + gap) - self.truth(&record, thing, gap)).length();
                let body = rig.world.resource::<Dots>().0.get(&SESSION).copied();
                let body = body.filter(|_| [Thing::Player, Thing::Faller].contains(&thing));
                let turned =
                    body.map_or(0.0, |dot| self.turned_off(&record, &dot.pose, is_up, gap));
                off.push((
                    self.name,
                    WAYS[usize::from(is_up)],
                    "the destination",
                    thing,
                    gap,
                    far,
                    turned,
                ));
            }
        }
        off
    }
}

/// The orchestrator brings the player of `record` back to the realm of `rig` at the tick F + `gap`. The hand-over's source was
/// the computer `source`. The player's body then.
fn comes_back(rig: &mut Rig, record: StampedPose, source: NodeId, gap: u64) -> Dot {
    let subject = DirectoryKey::Entity(SUBJECT);
    let records = crate::stub::walker::Walker::login(&config()).records();
    let brings = InterShardFlow::ReHome(ReHomeCmd {
        transfer: TransferId(7),
        universe_epoch: vd_core::EpochId(1),
        subject,
        new_fence: Fence(3),
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseAndState {
            pose: record,
            state: records.blob(SUBJECT),
        },
        source,
    });
    let _ = tick_to(rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = tick_to(rig, F - 1, vec![adopted_head(Fence(2))]);
    for k in 0..gap {
        let _ = tick_to(rig, F + k, vec![]);
    }
    let words = vec![
        wire_msg(ORCH, MsgClass::Saga, &brings),
        head(subject, SHARD, Fence(3)),
    ];
    let _ = tick_to(rig, F + gap, words);
    the_player(rig)
}

/// The two ways over an edge, by whether the thing goes up.
const WAYS: [&str; 2] = ["down", "up"];

/// ★ G-REHOME-TURNS (§3.124 item 4; written after two controls showed that no gate held it), on two shard kinds: A BODY THAT THE
/// ORCHESTRATOR BRINGS BACK IS TURNED AS ONE THAT CROSSED. The station turns once a minute, and the re-home lands 1, 4 and
/// 22 ticks behind the record. Three ways:
/// - out of the station, at another computer than the one that the player left: the body turned on with the station;
/// - down into it, at another computer: the body kept its turn in space;
/// - back at the station's own computer, which the player had left: the body looks where it looked in the station.
///
/// Required in each: the player within 1 mm of the line on which they flew, and the body within 0.02 mrad of its turn.
///
/// **Example.** The galaxy's computer dies while a player floats out of a station that turns. The orchestrator brings the player
/// back into the station one second later, and the player still looks at the same window.
#[test]
fn g_rehome_turns_a_body_that_comes_back_is_turned_as_one_that_crossed() {
    let elsewhere = NodeId(99);
    let ways = [
        ("up, at another computer", true, elsewhere),
        ("down, at another computer", false, elsewhere),
        ("back at its own computer", true, SHARD),
    ];
    let mut off = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for ((name, is_up, source), gap) in ways
            .into_iter()
            .flat_map(|way| [1, 4, 22].map(|gap| (way, gap)))
        {
            let is_outside = is_up & (source == elsewhere);
            let mut rig = if is_outside {
                STATION.outside(kind)
            } else {
                STATION.inside(kind)
            };
            let record = STATION.record(is_up);
            let dot = comes_back(&mut rig, record, source, gap);
            assert_eq!(
                dot.authority,
                Authority::Owned { fence: Fence(3) },
                "{name}"
            );
            let far =
                STATION.arm_of(&dot.pose, F + gap) - STATION.truth(&record, Thing::Player, gap);
            let turned = STATION.turned_off(&record, &dot.pose, is_up, gap);
            let is_off = (far.length() > 1.0e-3) | (turned > 2.0e-5);
            off.extend(is_off.then_some((name, gap, far.length(), turned)));
        }
    }
    assert_eq!(off, [], "(the way, the gap, metres off, radians off)");
}

/// ★ G-STRAIGHT-ON (§3.124 items 2 and 4), on two shard kinds. A thing crosses the edge of a station that turns, or of a
/// planet that flies and turns, up and out of it or down into it. For one window behind the record both computers have it
/// on one line: straight on at its own speed in the frame ROUND the realm at the seam (System 7's). A player whose suit is
/// on is held against the pull alone; a player whose suit is off, a crate and a hull fall by it. And both have the
/// player's body turned one way: it keeps its turn in space. The tolerances 1 mm and 0.02 mrad.
///
/// **Example.** A player floats at 6 m/s into a station that turns once a minute. The star system's picture has the player
/// on a straight line. The station's computer steps the player in the station's own frame, which turns under them, and has
/// the player on that same line. Before, its suit held the player against the station's turn too: 9 cm beside the line after
/// four ticks, and 2.6 m after one window.
///
/// **Example.** A player with a suit flies beside a planet at 30 km/s, as the planet does, and floats down into its realm.
/// The star system's computer holds the player's speed. Before, it turned that speed as if the planet stood still while the
/// player flew round it: a push of 30 m/s² toward the planet, 0.7 m off after four ticks.
///
/// PREDICTED on the text before f49: FAILS. The station's own computer has a player whose suit holds 0.08 to 0.10 m off
/// after four ticks and 2.4 to 2.8 m after 22; System 7's computer has the one at the planet 0.6 to 0.75 m off after four
/// ticks and 17 to 19 m after 22. Every other row holds: the falling player, the crate and the hull, and the planet's own
/// computer.
///
/// **Example.** A pilot turns a ship slowly about its up axis, and a friend floats in through its door. Nothing pulls in the
/// ship, so the friend goes on upright. Before f50 the turn alone said what is up there: at the edge the friend lay down
/// with the head toward the axis, and the view rolled by 90°.
///
/// PREDICTED for the body on f49: FAILS at the station's own computer, up and down: 1.57 rad, from the first step on. (With
/// no told turn in the older rigs nobody saw it; since f40 an arrival takes these steps at the controls too.)
#[test]
fn g_straight_on_both_computers_of_an_edge_have_a_thing_on_one_line() {
    let mut off = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        for (realm, is_up) in [
            (STATION, true),
            (STATION, false),
            (A_PLANET, true),
            (A_PLANET, false),
        ] {
            off.extend(realm.at_its_source(kind, is_up));
            off.extend(realm.at_its_destination(kind, is_up));
        }
    }
    let most = |ticks: u64| {
        let of = off.iter().filter(|row| row.4 == ticks);
        of.map(|row| row.5).fold(0.0, f64::max)
    };
    println!(
        "G-STRAIGHT-ON: {} places, at most {:.6} m off after 4 ticks and {:.6} m after 22, at most {:.9} rad turned",
        off.len(),
        most(4),
        most(22),
        off.iter().map(|row| row.6).fold(0.0, f64::max)
    );
    off.retain(|row| (row.5 > 1.0e-3) | (row.6 > 2.0e-5));
    let shown: Vec<&Off> = off.iter().filter(|row| [4, 22].contains(&row.4)).collect();
    assert!(off.is_empty(), "{} places off: {shown:?}", off.len());
}

/// ★ G-ONE-ANSWER (§3.124 part A2, rule 7), on two shard kinds. Near the edge of a station that flies and turns, and of a
/// planet, the two computers of the edge are asked about one hull: System 7 whether the realm takes it in, the realm
/// whether it leaves. The hull stands or flies out or in or along the edge, beside the realm's way, behind it and before it.
/// Required: never both say yes. Where both do, each one gives the hull to the other for as long as it is there.
///
/// PREDICTED on the text before: FAILS for the planet behind its way, where System 7 led the hull 15 km into the planet, and
/// for the station, which flies 500 m in the time of the lead.
///
/// **Example.** A pilot stops a hull 60 m past the edge of a station's realm, behind it. The hull is System 7's from then on.
#[test]
fn g_one_answer_the_two_computers_of_an_edge_never_both_give_a_hull_away() {
    let mut both = Vec::new();
    let mut asks = Vec::new();
    for (kind, realm) in [system_kind(), planet_kind()]
        .into_iter()
        .flat_map(|kind| [STATION, A_PLANET].map(|realm| (kind, realm)))
    {
        let mut alone = [0; 2];
        // (The sides are System 7's: the station turned since the start of the universe.)
        let turned = realm.at(secs(F)).orientation.inverse();
        for side in [DVec3::X, DVec3::NEG_Z, DVec3::Z].map(|side| turned * side) {
            for out_m in [-120.0, -60.0, 0.0, 60.0, 120.0, 300.0] {
                for vel in [
                    DVec3::ZERO,
                    side * 100.0,
                    side * -100.0,
                    DVec3::Y * 100.0,
                    side * 600.0,
                ] {
                    let place = side * (realm.bound_m + out_m);
                    let mut record = StampedPose::at_rest(PLANET_FRAME, place, UniverseTick(F));
                    record.vel = vel;
                    let gives = |rig: &mut Rig, [from, to]: [RealmId; 2]| {
                        let ways = (F, F + 1);
                        let sent = says_as_it_lands(rig, Thing::Hull, from, record, ways);
                        super::one_time::asks(&sent).contains(&to)
                    };
                    let down = gives(&mut realm.outside(kind), [config().realm, PLANET]);
                    // (The source converts a record that goes down, so it comes in the realm's own frame.)
                    let up = gives(&mut realm.inside(kind), [PLANET, config().realm]);
                    both.extend((down & up).then_some((realm.name, side, out_m, vel)));
                    alone[0] += u32::from(down);
                    alone[1] += u32::from(up);
                }
            }
        }
        asks.push(alone);
    }
    println!("G-ONE-ANSWER: (asked for the realm, asked for System 7) of 90 hulls: {asks:?}");
    assert_eq!(
        both,
        [],
        "(the realm, the side, metres past its edge, the hull's speed beside it)"
    );
    assert!(
        asks.iter().flatten().all(|asks| *asks > 0),
        "each computer asks for some of the hulls: {asks:?}"
    );
}

/// ★ G-OWN-HEAD (§3.124 item 6; FOUND by a review), on two shard kinds. The source's realm pauses after the record left. At
/// its resume the player's own head names the new holder, and the order to demote comes one tick behind that head. Required:
/// the crossing is over at the source, nobody asks for it again, and the player's figure is in the old picture at each tick
/// until the take-over.
///
/// **Example.** A player floats out of the planet, and in that moment the planet's computer loses the directory for some
/// ticks. When it hears the directory again, the player is the star system's. The planet's computer keeps the player in the
/// old picture until the star system has them, and asks for no crossing.
#[test]
fn g_own_head_the_head_of_a_paused_copy_ends_its_crossing_here() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = planet_rig_with(kind, armed_with_a_short_request());
        let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
        let (entity, ..) = the_record_leaves(&mut rig, config().realm, leaves);
        the_lease_lapses(&mut rig);
        let _ = tick_to(&mut rig, F + 1, vec![]);
        assert!(
            rig.world.resource::<RealmPause>().is_paused(),
            "the fixture: the realm pauses"
        );
        let (mut asked, mut gone) = (Vec::new(), Vec::new());
        for k in 2..=200_u64 {
            let mut inbound = vec![head(DirectoryKey::Realm(PLANET), SHARD, Fence(1))];
            inbound
                .extend((k == 4).then(|| head(DirectoryKey::Entity(entity), DEST_NODE, Fence(2))));
            inbound.extend((k == 5).then(|| demote_msg(entity, Fence(2))));
            let proof = GhostFlow::SpawnV2 {
                entity,
                source_fence: Fence(2),
            };
            inbound.extend((k == 10).then(|| ghost_lifecycle(proof)));
            let sent = tick_to(&mut rig, F + k, inbound);
            asked.extend(((k > 5) & !crossing_requests(&sent).is_empty()).then_some(k));
            let shown = entity_rows_to_gateway(&sent).contains(&entity);
            gone.extend(((5..=10).contains(&k) & !shown).then_some(k));
        }
        let in_flight = rig
            .world
            .resource::<RequestInFlight>()
            .0
            .contains_key(&entity);
        assert_eq!(
            (in_flight, asked, gone),
            (false, Vec::<u64>::new(), Vec::<u64>::new()),
            "{kind:?}: (the crossing in flight, the ticks that ask again, the ticks before the take-over with no figure)"
        );
    }
}

/// What the old computer has of the player behind the new owner's words: whether its picture still shows the player past
/// the copy's last ticks, the ticks in which it tells its clients that the player left, whether a copy stays, and whether
/// it asks for the crossing again.
type Behind = (bool, Vec<u64>, bool, bool);

/// ★ G-EARLY-WORD (§3.124 items 3 and 6; FOUND by the sweep of random faults over 6 000 new seeds), on two shard kinds. The
/// old computer was cut off for so long that the new owner took the player over without its answer. The cut ends, and the
/// new owner's words come before the order to demote, because each lane keeps its own order alone: the take-over's word,
/// the delete of the copy, or both. The order comes 0, 1, 5 or 60 ticks behind them, or the player's own head comes in its
/// place. The old computer's realm paused in the cut, or it did not. Required:
/// 1. the player is out of the old picture `COPY_TICKS` behind the first of the two words, for good, and its clients hear
///    so in that tick;
/// 2. no copy stays: the delete ends it, whether it comes with that word or 100 ticks behind it;
/// 3. nobody asks for the crossing again, and the order gets its answer.
///
/// PREDICTED on the text before: FAILS in each case. The words find no hold and no ghost, and they are lost. The order
/// opens a hold that nobody ends, so the player stands in the old picture for the hold's whole life, 256 ticks; and where
/// the delete was lost, the copy stays for good.
///
/// **Example.** The galaxy's computer is cut off for 15 seconds, and in that moment a player floats down into System 7. System 7
/// takes the player over and deletes the galaxy's copy. When the cable is back, the delete comes first. Before, a friend
/// in the galaxy saw the player stand at System 7's edge for 13 seconds more, and the galaxy kept the copy for as long as
/// the player stayed in System 7.
#[test]
fn g_early_word_a_word_of_the_new_owner_before_the_order_ends_the_copy() {
    /// The tick of the first word, behind the record.
    const WORD: u64 = 20;
    let orders = [
        (false, 0),
        (false, 1),
        (false, 5),
        (false, 60),
        (true, 1),
        (true, 60),
    ];
    for kind in [system_kind(), planet_kind()] {
        let mut wrong: Vec<(&str, &str, bool, u64, Behind)> = Vec::new();
        for (words, is_taken, is_deleted) in [
            ("the take-over", true, false),
            ("the delete", false, true),
            ("both", true, true),
        ] {
            for (state, pauses) in [("alive", false), ("paused", true)] {
                for (by_head, late) in orders {
                    let mut rig = planet_rig_with(kind, armed_with_a_short_request());
                    let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
                    let (entity, ..) = the_record_leaves(&mut rig, config().realm, leaves);
                    if pauses {
                        the_lease_lapses(&mut rig);
                    }
                    let source_fence = Fence(2);
                    let deletes = || {
                        ghost_lifecycle(GhostFlow::Despawn {
                            entity,
                            source_fence,
                        })
                    };
                    let (mut shown, mut told, mut asks, mut answered) =
                        (false, Vec::new(), false, by_head);
                    for k in 1..=WORD + 130 {
                        let mut inbound = Vec::new();
                        let is_back = pauses & (k >= WORD);
                        inbound.extend(
                            is_back.then(|| head(DirectoryKey::Realm(PLANET), SHARD, Fence(1))),
                        );
                        if k == WORD {
                            assert_eq!(
                                rig.world.resource::<RealmPause>().is_paused(),
                                pauses,
                                "the fixture: the realm of the old computer"
                            );
                            let word = GhostFlow::SpawnV2 {
                                entity,
                                source_fence,
                            };
                            inbound.extend(is_taken.then(|| ghost_lifecycle(word)));
                            inbound.extend(is_deleted.then(deletes));
                        }
                        if k == WORD + late {
                            inbound.push(if by_head {
                                head(DirectoryKey::Entity(entity), DEST_NODE, source_fence)
                            } else {
                                demote_msg(entity, source_fence)
                            });
                        }
                        inbound.extend(((k == WORD + 100) & !is_deleted).then(deletes));
                        let sent = tick_to(&mut rig, F + k, inbound);
                        shown |= (k >= WORD + COPY_TICKS)
                            & entity_rows_to_gateway(&sent).contains(&entity);
                        told.extend(entity_removals(&sent).iter().map(|_| k));
                        asks |= (k > WORD) & !crossing_requests(&sent).is_empty();
                        let transfer = TransferId(7);
                        answered |=
                            saga_ack_to_orch(&sent, TransferControlAck::DemoteAck { transfer });
                    }
                    assert!(
                        answered,
                        "{kind:?}, {words}, {state}, {late}: the order gets its answer"
                    );
                    let stays = !rig.world.resource::<Dots>().0.is_empty();
                    let is = (shown, told, stays, asks);
                    if is != (false, vec![WORD + COPY_TICKS], false, false) {
                        wrong.push((words, state, by_head, late, is));
                    }
                }
            }
        }
        assert_eq!(
            wrong,
            vec![],
            "{kind:?}: (the words, the realm, the head in the order's place, its ticks behind the words, (still shown, told \
             in the ticks, a copy stays, asks again))"
        );
    }
}

/// ★ G-EARLY-WORD, A LATE WORD (the gate of a control that no gate caught), on two shard kinds. The player came back into the
/// planet's realm and leaves it again. The words of an older crossing were stuck in their lane, and they come now: the
/// take-over and the delete, at the fence at which the planet holds the player, and at an older one. Required: they change
/// nothing. The player's figure is in the picture at each tick until the take-over of this crossing, and the planet's copy
/// goes with the delete of this one.
///
/// PREDICTED: PASS. Where a word at any other fence ends the copy, the shard STOPS: it cannot step down to an older owner.
///
/// **Example.** A player floats out of the planet, back in, and out again within two seconds, and the line from the star
/// system's computer is slow. The delete of the first way out comes in the middle of the second one.
#[test]
fn g_early_word_a_late_word_of_an_older_crossing_changes_nothing() {
    const ORDER: u64 = 20;
    for kind in [system_kind(), planet_kind()] {
        for older in [Fence::GENESIS, Fence(1)] {
            let mut rig = planet_rig_with(kind, armed_with_a_short_request());
            let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
            let (entity, ..) = the_record_leaves(&mut rig, config().realm, leaves);
            let took = |source_fence| {
                ghost_lifecycle(GhostFlow::SpawnV2 {
                    entity,
                    source_fence,
                })
            };
            let deletes = |source_fence| {
                ghost_lifecycle(GhostFlow::Despawn {
                    entity,
                    source_fence,
                })
            };
            let (mut gone, mut told) = (Vec::new(), Vec::new());
            for k in 1..=ORDER + 20 {
                let inbound = match k {
                    5 => vec![took(older), deletes(older)],
                    ORDER => vec![demote_msg(entity, Fence(2))],
                    22 => vec![took(Fence(2)), deletes(Fence(2))],
                    _ => vec![],
                };
                let sent = tick_to(&mut rig, F + k, inbound);
                let shown = entity_rows_to_gateway(&sent).contains(&entity);
                gone.extend((!shown).then_some(k));
                told.extend(entity_removals(&sent).iter().map(|_| k));
            }
            let ends = 22 + COPY_TICKS;
            let stays = !rig.world.resource::<Dots>().0.is_empty();
            assert_eq!(
                (gone, told, stays),
                ((ends..=ORDER + 20).collect(), vec![ends], false),
                "{kind:?}, the words at {older:?}: (the ticks with no figure, the ticks that say it left, a copy stays)"
            );
        }
    }
}

/// ★ G-PAST-THE-BUDGET (§3.124 items 3 and 6; FOUND by a review), on two shard kinds. No word of the hand-over comes past
/// the budget of the request. Then the player's head names the new holder (the answer to a refused renewal), and the order
/// to demote comes 20 ticks behind it. Required: the player's figure is in the old picture at each tick.
///
/// **Example.** A player floats out of the planet, and the line between the planet's computer and the orchestrator is cut
/// for a second. The star system's computer takes the player over behind the cut. Until then the player stands in the
/// planet's picture, and does not blink out of it.
#[test]
fn g_past_the_budget_the_copy_stays_in_the_picture_until_the_take_over() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = planet_rig_with(kind, armed_with_a_short_request());
        let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
        let (entity, ..) = the_record_leaves(&mut rig, config().realm, leaves);
        let mut gone = Vec::new();
        for k in 1..=60_u64 {
            let mut inbound = Vec::new();
            inbound
                .extend((k == 30).then(|| head(DirectoryKey::Entity(entity), DEST_NODE, Fence(2))));
            inbound.extend((k == 50).then(|| demote_msg(entity, Fence(2))));
            let sent = tick_to(&mut rig, F + k, inbound);
            gone.extend((!entity_rows_to_gateway(&sent).contains(&entity)).then_some(k));
        }
        assert_eq!(
            gone,
            Vec::<u64>::new(),
            "{kind:?}: the ticks with no figure of the player"
        );
    }
}

/// ★ G-WAIT-ON-TOP (§3.124 item 4 with rule W of §3.122; FOUND by a review), on two shard kinds. A crate's batch and a
/// player's record come to the home planet's realm more than one window old, and their promote comes one tick later. In the
/// first of two rigs the ground under them is out of the memory, and the realm's store has it back one tick behind the
/// promote. In the second one the ground never left. Required: in the tick in which the ground is here the two rigs have the
/// crate at one place, and the player too, to 1 mm. So the wait for the ground comes on top of the gap of the hand-over, and
/// takes no step of that gap away.
///
/// **Example.** A crate falls into the planet's realm behind an outage of three seconds, over ground that the planet's
/// computer must read from its disk first. One tick later the ground is here, and the crate takes the steps of the whole
/// hand-over. Before, it took one, and hung 1.8 m behind its own fall.
#[test]
fn g_wait_on_top_a_late_arrival_that_waits_for_its_ground_takes_its_gap_too() {
    let at = |x: f64| DVec3::new(x, 1.0, 0.0).normalize() * (HOME_LEVEL_M + 30.0);
    let vel = DVec3::new(3.0, -2.0, 0.0);
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [
            LooseRig::home_with(kind, home_regions()),
            LooseRig::home_with(kind, home_regions()),
        ];
        rigs[0].ball.coarse_over(300.0);
        for x in [0.0, 1.5] {
            rigs[0].ball.goes_to_disk(Ball::patch(at(x).normalize()), 2);
        }
        let window = u64::from(crate::stub::placement_window_ticks(
            rigs[0].rig.world.resource::<StubConfig>(),
        ));
        let (lands, promote) = (GRANT_TICK + window + 10, GRANT_TICK + window + 11);
        let batch = TransferId(0xB2);
        let record = StampedPose {
            vel,
            ..StampedPose::at_rest(config().frame, at(0.0), UniverseTick(GRANT_TICK))
        };
        for rig in &mut rigs {
            for now in GRANT_TICK + 1..lands {
                let _ = rig.tick(now);
            }
            // The player's copy as its record and its promote leave it (`counts_as`: the window's oldest tick).
            let copy = |rig: &mut LooseRig, authority: Authority, now: u64, lands_now: bool| {
                let from = UniverseTick(now - window);
                let mut dots = rig.rig.world.resource_mut::<Dots>();
                let dot = dots.0.get_mut(&SESSION).expect("the player's copy");
                dot.authority = authority;
                dot.pose.universe_tick = from;
                if lands_now {
                    dot.walker_mut().arrive(from);
                } else {
                    dot.walker_mut().arrives = Some(from);
                }
            };
            insert_owned_dot(&mut rig.rig, SESSION, EntityId(77), at(1.5));
            {
                let mut dots = rig.rig.world.resource_mut::<Dots>();
                let dot = dots.0.get_mut(&SESSION).expect("the player's copy");
                dot.pose.vel = vel;
                dot.up = at(1.5).normalize();
                dot.pose.orient = vd_core::kinematics::orient_in_frame(dot.up, 0.0, 0.0);
            }
            let waits = Authority::Ghost {
                source_fence: Fence(1),
                since_tick: TickId(lands),
            };
            copy(rig, waits, lands, true);
            rig.deliver_batch(lands, batch, debris(1), record);
            copy(rig, Authority::Owned { fence: Fence(1) }, promote, false);
            rig.promote(promote, batch);
            let _ = rig.tick(promote + 1);
        }
        assert_eq!(
            (
                rigs[0].stats().ground_waits,
                rigs[1].stats().ground_waits,
                rigs[1].stats().arrival_gap_ticks_max
            ),
            (2, 0, window),
            "{kind:?}, the fixture: the two wait for one tick in the first rig, and take the whole window in the second"
        );
        let places = rigs.each_ref().map(|rig| {
            let crate_ = rig.moving_pose(debris(1)).expect("the crate flies").pos;
            [crate_, the_player(&rig.rig).pose.pos]
        });
        let behind_m = [0, 1].map(|thing| {
            places[0][thing]
                .delta_m(places[1][thing], config().frame.tier())
                .length()
        });
        assert!(
            behind_m.iter().all(|off| *off < 1.0e-3),
            "{kind:?}: (the crate, the player) stand {behind_m:?} m from the same two over a ground that never left"
        );
    }
}

/// ★ G-LATE-COPY (§3.124 item 3; FOUND by a review), on two shard kinds. The crossing landed farther past its line than
/// the thing's reach, so the destination's first watch deletes the source's copy in the tick of the take-over: the two
/// words come together (`ghost::watch_copy`, F8-8). Required: the figure stays in the old picture for its last ticks
/// too (`COPY_TICKS`), as behind any other take-over.
///
/// **Example.** A player floats out of the planet while the star system's computer is cut off for a moment, so the player
/// crosses 17 m late. A friend at the planet's edge sees the player until the star system's picture shows them.
#[test]
fn g_late_copy_a_copy_whose_crossing_landed_late_has_its_last_ticks_too() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = planet_rig_with(kind, armed_with_a_short_request());
        let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
        let (entity, ..) = the_record_leaves(&mut rig, config().realm, leaves);
        let mut shown = Vec::new();
        for k in 1..=10_u64 {
            let mut inbound = Vec::new();
            inbound.extend((k == 3).then(|| demote_msg(entity, Fence(2))));
            if k == 5 {
                let source_fence = Fence(2);
                inbound.push(ghost_lifecycle(GhostFlow::SpawnV2 {
                    entity,
                    source_fence,
                }));
                inbound.push(ghost_lifecycle(GhostFlow::Despawn {
                    entity,
                    source_fence,
                }));
            }
            let sent = tick_to(&mut rig, F + k, inbound);
            shown.extend(entity_rows_to_gateway(&sent).contains(&entity).then_some(k));
        }
        assert_eq!(
            shown,
            (1..=4 + COPY_TICKS).collect::<Vec<u64>>(),
            "{kind:?}: the ticks with the player's figure in the old picture"
        );
    }
}
