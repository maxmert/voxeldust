//! ★ F8-16a's GATES: A HAND-OVER THAT TAKES LONG (rulings PH42, PH55 and PH83; the step 1 plan's §3.124 part A, every gate
//! and every tolerance written before its run).
//!
//! The world of these gates: System 7, and in it a planet that flies at 30 km/s and turns. A thing goes out of the planet
//! into System 7, or from System 7 down into the planet. The record of the thing leaves at the tick F, and the promote
//! comes `gap` ticks later. The one rule: from F on the thing takes at most one window of steps, whoever steps it, and
//! past them it stands in the planet's frame. Example: a pilot flies a hull out of the planet, and the promote comes five
//! seconds late; the hull stands beside the planet that it left, and not 150 km behind it.

use super::*;
use std::sync::Arc;
use vd_core::occupant::EVA_SUIT;
use vd_wire::intershard::{
    GENESIS_STAY, RE_SOLICIT_STEP, TransientHandoff, TransientReSolicit, transient_batch_id,
};

/// The planet of these gates, a child of the realm of [`config`] (System 7).
pub(super) const PLANET: RealmId = RealmId::Planet(7);
/// The planet's own frame.
pub(super) const PLANET_FRAME: FrameRef = FrameRef::PlanetCentered { planet_seed: 7 };
/// The planet's radius as its region states it, metres.
pub(super) const PLANET_R_M: f64 = 400.0;
/// The planet's velocity in System 7's frame, m/s (the Earth's, round its star).
const PLANET_VEL: DVec3 = DVec3::new(0.0, 0.0, 30_000.0);
/// The planet's turn, rad/s, about its own Y axis.
const PLANET_TURN: f64 = 1.0e-2;
/// The tick of the thing's record.
pub(super) const F: u64 = 1_000;
/// The local tick lags the universe tick by this.
const LAG: u64 = 90;

/// The planet's place at `secs`: it flies on a straight line and turns.
pub(super) fn planet_at(secs: f64) -> FramePlacement {
    let centre = LatticePos::from_metres(
        DVec3::new(2.0e6, 0.0, 0.0) + PLANET_VEL * secs,
        config().frame.tier(),
    );
    FramePlacement {
        origin_cell: centre.cell(),
        origin: centre.offset(),
        velocity: PLANET_VEL,
        orientation: DQuat::from_rotation_y(PLANET_TURN * secs),
        angular_velocity: DVec3::Y * PLANET_TURN,
    }
}

/// The seconds of a tick on the rig's clock.
pub(super) fn secs(tick: u64) -> f64 {
    secs_since_epoch(tick, 1.0 / config().tick_dt_s)
}

/// System 7 with its planet, on a shard of `kind`; its realm granted; no field and no ground (open space).
fn system_rig(kind: NodeKind) -> Rig {
    system_rig_with(kind, config())
}

/// [`system_rig`] with the timers of `cfg`.
pub(super) fn system_rig_with(kind: NodeKind, cfg: StubConfig) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            login_suit: EVA_SUIT,
            ..cfg
        },
        kind,
    );
    let planet = region_framed(
        PLANET,
        Some(config().realm),
        DVec3::ZERO,
        PLANET_R_M,
        PLANET_FRAME,
    );
    let motions: BTreeMap<RealmId, MotionFn> = [(PLANET, MotionFn(Arc::new(planet_at)))]
        .into_iter()
        .collect();
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region(), planet])
            .with_moving_children(motions)
            .with_own_realm(config().realm);
    rig.grant_realm();
    rig
}

/// How the realm of a rig moves in the realm round it: [`tick_to`] tells the rig its row at each tick, as the computer of
/// the realm round it does. A rig without it is told nothing.
#[derive(bevy_ecs::prelude::Resource, Clone)]
pub(super) struct Told(pub(super) MotionFn);

/// One tick of `rig` at the universe tick `t` with `inbound`; what it sent.
pub(super) fn tick_to(
    rig: &mut Rig,
    t: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    {
        let mut clock = rig.world.resource_mut::<ClockSample>();
        clock.universe_tick = UniverseTick(t);
        clock.local_tick = TickId(t - LAG);
    }
    let told = rig.world.get_resource::<Told>().cloned();
    rig.world
        .resource_mut::<crate::stub::told::ToldPlacement>()
        .0 = told.map(|moves| crate::stub::told::HeldRow {
        placement: (moves.0.0)(secs(t)),
        parent_fence: Fence(1),
        at: UniverseTick(t),
    });
    rig.tick(inbound)
}

/// The window of the rig's ledger, ticks.
pub(super) fn window_of(rig: &Rig) -> u64 {
    u64::from(crate::stub::placement_window_ticks(
        rig.world.resource::<StubConfig>(),
    ))
}

/// A place of System 7's frame at the tick `t`, seen from the planet: metres in the planet's own frame.
pub(super) fn seen_from_the_planet(pose: &StampedPose, t: u64) -> DVec3 {
    let planet = planet_at(secs(t));
    let origin = LatticePos::at(planet.origin_cell, planet.origin);
    planet.orientation.inverse() * pose.pos.delta_m(origin, pose.frame.tier())
}

/// The record of a thing that leaves the planet at the tick F: its place and its velocity in the planet's own frame.
fn leaves_the_planet() -> StampedPose {
    let mut record = StampedPose::at_rest(
        PLANET_FRAME,
        DVec3::new(PLANET_R_M + 1.0, 0.0, 0.0),
        UniverseTick(F),
    );
    record.vel = DVec3::new(6.0, 0.0, 1.0);
    record
}

/// Where the thing of [`leaves_the_planet`] stands in the planet's frame after `steps` ticks of straight flight that began
/// at the tick `from`: the law of open space, computed here and not by the shard.
pub(super) fn flies_from(record: &StampedPose, from: u64, steps: u64) -> DVec3 {
    moves_from(record, from, steps).0
}

/// [`flies_from`] with the thing's velocity after those ticks: both in the planet's own frame.
pub(super) fn moves_from(record: &StampedPose, from: u64, steps: u64) -> (DVec3, DVec3) {
    let start = planet_at(secs(from));
    let at = record.pos.delta_m(LatticePos::ORIGIN, record.frame.tier());
    let arm = start.orientation * at;
    let vel = start.orientation * record.vel + start.angular_velocity.cross(arm);
    // In the axes of System 7 from the planet's centre, which flies on beside the thing.
    let after = arm + vel * (steps as f64 * config().tick_dt_s);
    let end = planet_at(secs(from + steps));
    let into = end.orientation.inverse();
    (
        into * after,
        into * (vel - end.angular_velocity.cross(after)),
    )
}

/// The gaps of the gates, ticks, for a window of `w`: none, a healthy one, the window, one more, and two outages.
fn gaps(w: u64) -> [u64; 6] {
    [1, 13, w, w + 1, 100, 1_000]
}

/// What crosses in these gates: a player with its session, whose suit holds, or one whose suit is off and who falls, a
/// crate in a batch, a hull with its exterior.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Thing {
    Player,
    Faller,
    Crate,
    Hull,
}

const THINGS: [Thing; 3] = [Thing::Player, Thing::Crate, Thing::Hull];

/// The crate of these gates.
pub(super) fn the_crate() -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 7, 1)
}

/// The hull of these gates.
pub(super) fn the_hull() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 1, 0)
}

/// The record of `thing` comes to the realm `to` with the pose `pose`.
pub(super) fn record_of(thing: Thing, to: RealmId, pose: StampedPose) -> Inbound {
    let player = crate::stub::walker::Walker::login(&config()).records();
    let falls = vd_core::occupant::Records {
        suit: player.suit.map(|suit| vd_core::occupant::Suit {
            engaged: Some(false),
            ..suit
        }),
        ..player
    };
    let hull = super::late::hull_bytes(RealmId::Ship(the_hull()));
    let (step_id, class, payload) = match thing {
        Thing::Player | Thing::Faller => (
            STUB_CROSSING_STEP,
            DurabilityClass::Durable,
            crosses(
                SUBJECT,
                to,
                pose,
                [player, falls][usize::from(thing == Thing::Faller)].blob(SUBJECT),
            ),
        ),
        Thing::Hull => (
            STUB_CROSSING_STEP,
            DurabilityClass::Durable,
            crosses(the_hull(), to, pose, hull),
        ),
        Thing::Crate => (
            TRANSIENT_BATCH_STEP,
            DurabilityClass::Transient,
            TransitionPayload::TransientBatch {
                from_realm: FROM_REALM,
                to_realm: to,
                src_realm_fence: Fence(1),
                dst_realm_fence: Fence(1),
                source_tick: TickId(F - LAG),
                items: vec![TransientItem {
                    entity: the_crate(),
                    pose,
                    state: Vec::new(),
                }],
            },
        ),
    };
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: TransferId(7),
            universe_epoch: vd_core::EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(2),
            step_id,
            class,
            payload,
        }),
    )
}

/// The payload of one durable thing.
fn crosses(
    entity: EntityId,
    to_realm: RealmId,
    pose: StampedPose,
    state: Vec<u8>,
) -> TransitionPayload {
    TransitionPayload::StubCrossing {
        entity,
        from_realm: FROM_REALM,
        to_realm,
        pose,
        state,
    }
}

/// The word that gives `thing` to the shard of `rig`: the promote of a player and of a crate, the head of a hull.
pub(super) fn word_that_gives(rig: &Rig, thing: Thing) -> Inbound {
    match thing {
        Thing::Player | Thing::Faller => promote_msg(Fence(2), NodeId(99)),
        Thing::Hull => head(DirectoryKey::Ship(the_hull()), SHARD, Fence(2)),
        Thing::Crate => wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientPromote(TransientCopy {
                transfer: TransferId(7),
                step_id: TRANSIENT_DROP_STEP,
                fence: Fence(1),
                adopt: waiting_id(rig.world.resource::<OwnedTransients>(), TransferId(7)),
            }),
        ),
    }
}

/// `thing` comes to the realm `to` on `rig`: its record `record` of the tick F lands at the tick `comes`, and the word that
/// gives it to this shard comes at the tick `given`. Where the shard has the thing at the end of that tick.
pub(super) fn lands(
    rig: &mut Rig,
    thing: Thing,
    to: RealmId,
    record: StampedPose,
    when: (u64, u64),
) -> LatticePos {
    let _ = says_as_it_lands(rig, thing, to, record, when);
    let owned = rig.world.resource::<OwnedTransients>();
    let hulls = rig
        .world
        .resource::<crate::stub::authored::MovingChildren>();
    match thing {
        Thing::Player | Thing::Faller => rig.world.resource::<Dots>().0[&SESSION].pose.pos,
        Thing::Crate => owned.0[&the_crate()].pose.pos,
        Thing::Hull => {
            let hull = hulls.motion_of(RealmId::Ship(the_hull()));
            hull.expect("the realm adopted the hull").place()
        }
    }
}

/// [`lands`], and what the shard says in the ticks from the record's on.
pub(super) fn says_as_it_lands(
    rig: &mut Rig,
    thing: Thing,
    to: RealmId,
    record: StampedPose,
    (comes, given): (u64, u64),
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let _ = tick_to(rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = tick_to(rig, F - 1, vec![adopted_head(Fence(2))]);
    let mut sent = Vec::new();
    for t in F..=given {
        let mut inbound = Vec::new();
        if t == comes {
            inbound.push(record_of(thing, to, record));
        }
        if t == given {
            inbound.push(word_that_gives(rig, thing));
        }
        sent.extend(tick_to(rig, t, inbound));
    }
    sent
}

/// The ticks at which a record comes to a hand-over that takes `gap` ticks: at once, and one tick before its end (its own
/// line was cut).
fn comes_at(gap: u64) -> [u64; 2] {
    [F, F + gap - 1]
}

/// ★ G-GAP-LONG, UP (§3.124 item 4): a thing flies out of the planet into System 7, and the word that gives it to System 7
/// comes `gap` ticks after the record. The place at that word, seen from the planet, is the place after `min(gap, window)`
/// ticks of free flight that end at the word. The tolerance 1 mm (the record's grid is half a micrometre a step).
///
/// **Example.** A pilot flies a hull out of the third planet, and the line to System 7's computer is cut for five seconds.
/// Then System 7 has the hull 17 m past the place where it left, beside the planet, which flew 150 km in that time.
#[test]
fn g_gap_long_up_a_thing_lands_beside_the_planet_that_it_left() {
    let mut rows = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let w = window_of(&system_rig(kind));
        for (thing, gap) in every(gaps(w)) {
            let steps = gap.min(w);
            let want = flies_from(&leaves_the_planet(), F + gap - steps, steps);
            for comes in comes_at(gap) {
                let mut rig = system_rig(kind);
                let record = leaves_the_planet();
                let given = F + gap;
                let mut pose = record;
                pose.frame = config().frame;
                pose.pos = lands(&mut rig, thing, config().realm, record, (comes, given));
                let off = seen_from_the_planet(&pose, given) - want;
                rows.push((thing, gap, comes - F, off.length()));
            }
        }
    }
    stand_at_their_places("up", &rows);
}

/// Each thing with each gap.
fn every(gaps: [u64; 6]) -> impl Iterator<Item = (Thing, u64)> {
    THINGS
        .into_iter()
        .flat_map(move |thing| gaps.map(move |gap| (thing, gap)))
}

/// The gate's tolerance: each row's last number, metres, is under 1 mm.
fn stand_at_their_places(way: &str, rows: &[(Thing, u64, u64, f64)]) {
    let most = rows.iter().fold(0.0, |most, row| row.3.max(most));
    println!(
        "G-GAP-LONG, {way}: {} things, at most {most:.6} m off",
        rows.len()
    );
    let far: Vec<_> = rows.iter().filter(|row| row.3 > 1.0e-3).collect();
    assert!(far.is_empty(), "{way}: {} things off: {far:?}", far.len());
}

/// The planet's own shard, of `kind`: it holds the planet alone, with no field and no ground (open space round it). It is
/// told no turn, so a thing flies straight in its frame.
fn planet_rig(kind: NodeKind) -> Rig {
    planet_rig_with(kind, config())
}

/// [`planet_rig`] with the timers of `cfg`.
pub(super) fn planet_rig_with(kind: NodeKind, cfg: StubConfig) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm: PLANET,
            held_realms: StubConfig::single_realm(PLANET),
            frame: PLANET_FRAME,
            own_coord: StubConfig::root_coord(PLANET),
            login_suit: EVA_SUIT,
            ..cfg
        },
        kind,
    );
    let round = region(config().realm, None, DVec3::ZERO, 1.0e9);
    let own = region_framed(
        PLANET,
        Some(config().realm),
        DVec3::ZERO,
        PLANET_R_M,
        PLANET_FRAME,
    );
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![round, own]).with_own_realm(PLANET);
    grant_realm_for(&mut rig, PLANET);
    rig
}

/// The orchestrator's order to ship the record of `entity`, which goes to the realm `to`.
pub(super) fn flush_toward(entity: EntityId, to: RealmId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::FlushSource(FlushSource {
            transfer: TransferId(7),
            subject: DirectoryKey::Entity(entity),
            step_id: FLUSH_SOURCE_STEP,
            to_realm: to,
            to_parent: None,
        }),
    )
}

/// A record in the planet's own frame, `x_m` from its centre, of a thing that moves at (`vx`, 0, 1) m/s.
pub(super) fn in_the_planets_frame(x_m: f64, vx: f64) -> StampedPose {
    let mut record = StampedPose::at_rest(PLANET_FRAME, DVec3::new(x_m, 0.0, 0.0), UniverseTick(F));
    record.vel = DVec3::new(vx, 0.0, 1.0);
    record
}

/// ★ G-GAP-LONG, DOWN (§3.124 item 4): a thing flies from System 7 into the planet, and the word that gives it to the
/// planet comes `gap` ticks after the record. The place at that word is the place after `min(gap, window)` ticks of
/// straight flight in the planet's frame. (This rig's planet hears no row of its own, so it knows no turn. With the row it
/// flies straight in the frame round the planet: G-STRAIGHT-ON.) The tolerance 1 mm.
#[test]
fn g_gap_long_down_a_thing_lands_after_one_window_of_flight() {
    let record = in_the_planets_frame(PLANET_R_M - 5.0, -6.0);
    let mut rows = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let w = window_of(&planet_rig(kind));
        for (thing, gap) in every(gaps(w)) {
            let flown = record.vel * (gap.min(w) as f64 * config().tick_dt_s);
            for comes in comes_at(gap) {
                let mut rig = planet_rig(kind);
                let at = lands(&mut rig, thing, PLANET, record, (comes, F + gap));
                let off = at.delta_m(record.pos, PLANET_FRAME.tier()) - flown;
                rows.push((thing, gap, comes - F, off.length()));
            }
        }
    }
    stand_at_their_places("down", &rows);
}

/// ★ G-GAP-LONG, THE GRANT AND THE RE-HOME (§3.124 item 4; written after the controls showed that no gate held them), on
/// two shard kinds, up and down. The record of a player comes to a shard whose grant for that player is not there yet, and
/// waits for it for two ticks.
/// - The promote comes 100 ticks after the record: the player lands as in G-GAP-LONG, one window of steps past the record.
/// - Or a re-home brings the player to this same shard instead, with the record that the orchestrator has: the player is
///   the shard's own, and the record that waited is gone.
///
/// **Example.** A pilot flies out of the third planet, and the directory's word to System 7's computer is late. The pilot
/// stands beside the planet all the same, and not 100 km behind it.
///
/// PREDICTED: PASSES; without the record that waited the player lands 72 km off.
#[test]
fn g_gap_long_a_record_that_waits_for_its_grant_counts_from_its_own_tick() {
    let (up, down) = (
        leaves_the_planet(),
        in_the_planets_frame(PLANET_R_M - 5.0, -6.0),
    );
    for kind in [system_kind(), planet_kind()] {
        let ways = [
            (system_rig(kind), config().realm, up),
            (planet_rig(kind), PLANET, down),
        ];
        for (mut rig, to, record) in ways {
            let (w, given) = (window_of(&rig), F + 100);
            let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
            let _ = tick_to(&mut rig, F, vec![record_of(Thing::Player, to, record)]);
            assert!(!rig.world.resource::<PendingCrossings>().is_empty());
            let _ = tick_to(&mut rig, F + 2, vec![adopted_head(Fence(2))]);
            assert!(rig.world.resource::<PendingCrossings>().is_empty());
            for t in F + 3..given {
                let _ = tick_to(&mut rig, t, vec![]);
            }
            let _ = tick_to(&mut rig, given, vec![promote_msg(Fence(2), NodeId(99))]);
            let mut dots = rig.world.resource_mut::<Dots>();
            let pose = dots.0[&SESSION].pose;
            let off = if to == PLANET {
                let flown = record.vel * (w as f64 * config().tick_dt_s);
                pose.pos.delta_m(record.pos, PLANET_FRAME.tier()) - flown
            } else {
                seen_from_the_planet(&pose, given) - flies_from(&record, given - w, w)
            };
            assert!(
                off.length() < 1.0e-3,
                "{kind:?}, into {to:?}: {off:?} m off"
            );
            assert_eq!(dots.0.take_record(&SESSION), None, "the promote took it");
        }
    }
}

/// [`g_gap_long_a_record_that_waits_for_its_grant_counts_from_its_own_tick`], the re-home.
#[test]
fn g_gap_long_a_re_home_ends_the_record_that_waited_for_the_promote() {
    let record = leaves_the_planet();
    for kind in [system_kind(), planet_kind()] {
        let mut rig = system_rig(kind);
        let _ = tick_to(&mut rig, F - 2, vec![open_input_slot(SESSION, GATEWAY, 5)]);
        let _ = tick_to(&mut rig, F - 1, vec![adopted_head(Fence(2))]);
        let lands = record_of(Thing::Player, config().realm, record);
        let _ = tick_to(&mut rig, F, vec![lands]);
        let subject = DirectoryKey::Entity(SUBJECT);
        let comes_back = InterShardFlow::ReHome(ReHomeCmd {
            transfer: TransferId(7),
            universe_epoch: vd_core::EpochId(1),
            subject,
            new_fence: Fence(3),
            step_id: RE_HOME_STEP,
            state: ReHomeState::PoseAndState {
                pose: record,
                state: crate::stub::walker::Walker::login(&config())
                    .records()
                    .blob(SUBJECT),
            },
            source: NodeId(99),
        });
        let words = vec![
            wire_msg(ORCH, MsgClass::Saga, &comes_back),
            head(subject, SHARD, Fence(3)),
        ];
        let _ = tick_to(&mut rig, F + 5, words);
        let mut dots = rig.world.resource_mut::<Dots>();
        let own = dots.0[&SESSION].authority;
        assert_eq!(own, Authority::Owned { fence: Fence(3) });
        assert_eq!(dots.0.take_record(&SESSION), None, "{kind:?}");
    }
}

/// A thing's place and motion inside the planet at its tick, `record` in the planet's own frame, as System 7 has them.
pub(super) fn in_system_7(record: &StampedPose) -> StampedPose {
    let planet = planet_at(secs(record.universe_tick.0));
    let arm = planet.orientation * record.pos.delta_m(LatticePos::ORIGIN, PLANET_FRAME.tier());
    let mut pose = StampedPose::at_rest(config().frame, DVec3::ZERO, record.universe_tick);
    pose.pos =
        LatticePos::at(planet.origin_cell, planet.origin).translated(arm, config().frame.tier());
    pose.vel =
        planet.velocity + planet.angular_velocity.cross(arm) + planet.orientation * record.vel;
    pose
}

/// The two ways of a crate out of its realm: the realm's shard, its realm, the realm that the crate goes to, and the
/// crate's pose at the tick F. Up out of the planet, and down into it from System 7 (each one past its line).
fn two_ways(kind: &NodeKind) -> [(Rig, RealmId, RealmId, StampedPose); 2] {
    let up = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
    let down = in_system_7(&in_the_planets_frame(PLANET_R_M - 70.0, -6.0));
    [
        (planet_rig(*kind), PLANET, config().realm, up),
        (system_rig(*kind), config().realm, PLANET, down),
    ]
}

/// The words of the crate's hand-over out of the realm `from` into the realm `to`: its grant, the question for its batch,
/// its release, and the orchestrator's word that the crate stays where it is, because its destination refused it.
pub(super) struct Words {
    pub(super) grant: Inbound,
    question: Inbound,
    release: Inbound,
    pub(super) stays: Inbound,
}

pub(super) fn words(from: RealmId, to: RealmId) -> Words {
    let subject = DirectoryKey::Entity(the_crate());
    let batch = transient_batch_id(subject, from, Fence(1), GENESIS_STAY);
    let dst_realm_fence = Fence(1);
    let said = |flow| wire_msg(ORCH, MsgClass::Saga, &flow);
    Words {
        grant: said(InterShardFlow::TransientCrossingGrant(
            TransientCrossingGrant {
                subject,
                dest: DEST_NODE,
                to_realm: to,
                dst_realm_fence,
                batch,
                to_parent: None,
            },
        )),
        question: said(InterShardFlow::TransientReSolicit(TransientReSolicit {
            transfer: batch,
            step_id: RE_SOLICIT_STEP,
            subject,
            dest: DEST_NODE,
            to_realm: to,
            dst_realm_fence,
        })),
        release: said(InterShardFlow::TransientRelease(TransientHandoff {
            transfer: batch,
            step_id: TRANSIENT_RELEASE_STEP,
            fence: Fence(1),
        })),
        stays: said(InterShardFlow::CrossingAborted(CrossingAborted {
            subject,
            transfer: batch,
        })),
    }
}

/// The things in each batch that left in one tick's outbound.
fn batches_in(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<Vec<TransientItem>> {
    let flows = sent
        .iter()
        .filter_map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok());
    flows
        .filter_map(|flow| match flow {
            InterShardFlow::Transfer(TransferEnvelope {
                payload: TransitionPayload::TransientBatch { items, .. },
                ..
            }) => Some(items),
            _ => None,
        })
        .collect()
}

/// The shard of `rig` holds the crate, free, with the pose `at_f` that it has at the tick F. The rig stands at the tick F.
pub(super) fn holds_the_crate(rig: &mut Rig, at_f: StampedPose) {
    let _ = tick_to(rig, F - 1, vec![]);
    let _ = tick_to(rig, F, vec![]);
    let crate_ = Transient {
        pose: at_f,
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_at: at_f.universe_tick,
        prev_offset: at_f.pos,
        stay: GENESIS_STAY,
    };
    let mut owned = rig.world.resource_mut::<OwnedTransients>();
    let _ = owned.0.insert(the_crate(), crate_);
}

/// What leaves the shard of `rig` at the tick `F + k` with the words `inbound`.
pub(super) fn leaves_at(rig: &mut Rig, k: u64, inbound: Vec<Inbound>) -> Vec<Vec<TransientItem>> {
    batches_in(&tick_to(rig, F + k, inbound))
}

/// ★ G-RESHIP-INSTANT (F8-16a; the step 1 plan's §3.124 item 9; D-PHYS-1 (wwwwwww)), on two shard kinds, up out of the
/// planet and down into it. A crate flies over the edge, its grant comes at the tick F + 1, and its batch leaves with its
/// record of that tick. The orchestrator asks for the batch again. Required, bit for bit:
/// 1. asked at the tick F + 6, while the source still holds the crate, the batch that leaves carries that same record;
/// 2. asked at the tick F + 20, after the release at F + 7, it carries that same record;
/// 3. asked in the tick of the grant itself, one batch leaves, and it carries the record of a shard that was not asked.
///
/// So the destination reads one record, however often it is asked for, and steps the crate from that tick (item 4).
///
/// **Example.** A crate floats out of the third planet at 6 m/s, and System 7's shard starts again before the crate's
/// promote. The planet's shard sends the crate's batch again one second later, with the record that it sent first. Before
/// this rule the batch carried the place of the release with the tick of the question, so the crate stood 6 m behind.
///
/// PREDICTED before the build: FAILS at each item: the second and the third record speak at the tick of the question, with
/// the place of an earlier tick; asked in the tick of the grant, the batch carries the place of the tick before.
#[test]
fn g_reship_instant_a_batch_that_is_asked_for_again_carries_its_first_record() {
    let mut wrong = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let twins = two_ways(&kind).into_iter().zip(two_ways(&kind));
        for ((mut rig, from, to, at_f), (mut twin, ..)) in twins {
            let words = words(from, to);
            holds_the_crate(&mut rig, at_f);
            holds_the_crate(&mut twin, at_f);
            let first = leaves_at(&mut rig, 1, vec![words.grant.clone()]);
            let both = vec![words.grant.clone(), words.question.clone()];
            let asked_at_once = leaves_at(&mut twin, 1, both);
            for k in 2..=5 {
                assert_eq!(leaves_at(&mut rig, k, vec![]), first[..0], "nothing leaves");
            }
            let held = leaves_at(&mut rig, 6, vec![words.question.clone()]);
            for k in 7..=19 {
                let release = (k == 7).then(|| words.release.clone());
                let _ = tick_to(&mut rig, F + k, release.into_iter().collect());
            }
            let released = leaves_at(&mut rig, 20, vec![words.question.clone()]);
            assert_eq!(first.concat().len(), 1, "{kind:?}: the crate leaves once");
            let asked = [
                ("held", held),
                ("released", released),
                ("at once", asked_at_once),
            ];
            for (when, batches) in asked {
                let of = |b: &[Vec<TransientItem>]| {
                    let records = b.concat();
                    let read = |i: &TransientItem| (i.pose.universe_tick.0 - F, i.pose.pos);
                    records.iter().map(read).collect::<Vec<_>>()
                };
                println!(
                    "G-RESHIP-INSTANT, {from:?} to {to:?}, {when}: {:?}, the first {:?}",
                    of(&batches),
                    of(&first)
                );
                if batches != first {
                    wrong.push((from, when));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "another record left: {wrong:?}");
}

/// A player on `rig` whose record leaves for the realm `to` at the tick F with the pose `at_f`: the player, and the record
/// and the bytes that left.
pub(super) fn the_record_leaves(
    rig: &mut Rig,
    to: RealmId,
    at_f: StampedPose,
) -> (EntityId, StampedPose, Vec<u8>) {
    let _ = tick_to(rig, F - 3, vec![]);
    let _ = rig.attach_request_with(SESSION, GATEWAY, Some(at_f));
    let _ = rig.confirm_entity_grant(SESSION);
    let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
    super::crossing::plant_crossing_in_flight(rig, entity);
    let sent = tick_to(rig, F, vec![flush_toward(entity, to)]);
    let mut dots = rig.world.resource_mut::<Dots>();
    let dot = dots.0.get_mut(&SESSION).expect("the player");
    assert!(dot.walker().hands_over.is_some(), "the hand-over began");
    dot.pose = at_f;
    let (record, bytes) = the_record_in(&sent).expect("the record left");
    (entity, record, bytes)
}

/// The record and the bytes that one tick's outbound ships to the orchestrator, if any.
pub(super) fn the_record_in(
    sent: &[(NodeId, MsgClass, Vec<u8>)],
) -> Option<(StampedPose, Vec<u8>)> {
    to_orch(sent).into_iter().find_map(|flow| match flow {
        InterShardFlow::TransferAck(TransferAck::SourceFlushed { pose, state, .. }) => {
            Some((pose, state))
        }
        _ => None,
    })
}

/// [`the_record_leaves`]; then `ticks` ticks in which no word of the hand-over comes. The player's pose after each of them.
fn the_source_holds(rig: &mut Rig, to: RealmId, at_f: StampedPose, ticks: u64) -> Vec<StampedPose> {
    let _ = the_record_leaves(rig, to, at_f);
    let after = (1..=ticks).map(|k| {
        let _ = tick_to(rig, F + k, vec![]);
        rig.world.resource::<Dots>().0[&SESSION].pose
    });
    after.collect()
}

/// ★ G-GAP-LONG, THE SOURCE OF A PLAYER (§3.124 item 4): the record left at the tick F, and no word of the hand-over comes
/// for 100 ticks. The player flies on for one window of ticks, and then stands in the planet's frame: on the way up the
/// source is the planet's own shard; on the way down it is System 7's, and it carries the player with the planet, which
/// flies at 30 km/s and turns. The tolerance 1 mm.
///
/// **Example.** A pilot floats toward the third planet, and the line to the planet's computer is cut for five seconds. The
/// pilot stops beside the planet's edge after one second and stays there, and the planet does not fly away from them.
#[test]
fn g_gap_long_the_source_of_a_player_carries_it_no_longer_than_one_window() {
    const TICKS: u64 = 100;
    let mut far = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let (mut up, mut down) = (planet_rig(kind), system_rig(kind));
        let w = window_of(&up);
        // (Each one past its line, 100 m out and 50 m in, so the flush finds the crossing true.)
        let leaves = in_the_planets_frame(PLANET_R_M + 120.0, 6.0);
        let after = the_source_holds(&mut up, config().realm, leaves, TICKS);
        for (k, pose) in (1..).zip(&after) {
            let flown = leaves.vel * (k.min(w) as f64 * config().tick_dt_s);
            let off = pose.pos.delta_m(leaves.pos, PLANET_FRAME.tier()) - flown;
            far.push((
                "up",
                k,
                off.length(),
                pose.universe_tick == UniverseTick(F + k),
            ));
        }
        // Down: the same place and motion, seen from the planet at the tick F, in System 7's frame.
        let comes = in_the_planets_frame(PLANET_R_M - 70.0, -6.0);
        let after = the_source_holds(&mut down, PLANET, in_system_7(&comes), TICKS);
        for (k, pose) in (1..).zip(&after) {
            let steps = k.min(w);
            let want = flies_from(&comes, F, steps);
            let off = seen_from_the_planet(pose, F + k) - want;
            far.push((
                "down",
                k,
                off.length(),
                pose.universe_tick == UniverseTick(F + k),
            ));
        }
    }
    let shown: Vec<_> = far
        .iter()
        .filter(|row| [1, 22, 23, 60, 100].contains(&row.1))
        .collect();
    println!("G-GAP-LONG, the source of a player: {shown:?}");
    far.retain(|(_, _, off, is_now)| (*off > 1.0e-3) | !is_now);
    assert!(far.is_empty(), "{} ticks off: {:?}", far.len(), far.first());
}
