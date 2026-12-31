//! ★ G-GROUND-WAITS (F8-15d, ruling PH83, rule W; the step 1 plan's §3.122; each gate and its prediction were written
//! before its run): A BODY'S STEP WAITS FOR THE GROUND THAT IS ON ITS WAY FROM THE REALM'S OWN STORE.
//!
//! WHY. The realm holds the fine ground under a body for some seconds after the last floor that was read there. A body
//! that is stepped again after that time found the coarser ground, some hundred metres off, and was thrown. Now its
//! step waits some ticks, until the fine ground is read back, and then takes the steps that it missed.
//!
//! THE RIG. The home planet's realm through the shard's own schedule (`loose::LooseRig`), its ground the ball of five
//! patches (`rest::Ball`), whose store brings a patch back some ticks after the first tread. The coarser ground
//! stands 300 m over the ball's own, so a body that is stepped on it is thrown. Beside it a second rig whose ground
//! never left: the path that each body must take.

use super::loose::{GRANT_TICK, LooseRig, debris, parked_hull};
use super::rest::{Ball, HOME_LEVEL_M, HULL_HALF, floor_along};
use super::*;
use crate::authority::AuthorityCmd;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::pause::{PauseSide, RealmPause, pause_realm, resume_realm};
use vd_core::glam::DMat3;
use vd_core::law::CONTACT_SLOP_M;
use vd_wire::intershard::transient_batch_id;

/// The walker of the gates.
const WALKER: EntityId = EntityId(77);

/// How far the coarser ground stands over the ball's own, metres.
const COARSE_OVER_M: f64 = 300.0;

/// Where the three bodies of a gate are let go: how far the lowest point of each stands over the plain, metres; and
/// what the walker does: the stick that it holds, and whether it wears its suit.
#[derive(Clone, Copy, Debug)]
pub(super) struct Over {
    crate_m: f64,
    walker_m: f64,
    hull_m: f64,
    stick: [f32; 3],
    suit: bool,
}

/// A crate that falls 30 m, a walker who walks on the plain, a hull that falls 50 m.
pub(super) const FALL: Over = Over {
    crate_m: 30.0,
    walker_m: 0.0,
    hull_m: 49.0,
    stick: [0.0, 1.0, 0.0],
    suit: true,
};

/// The same crate and the same hull, and a walker with no suit who falls 40 m.
pub(super) const DROP: Over = Over {
    walker_m: 40.0,
    stick: [0.0; 3],
    suit: false,
    ..FALL
};

/// The same crate and the same hull, and a walker who flies 40 m over the plain in the suit (F8-17a, rule (k)).
pub(super) const FLY: Over = Over {
    walker_m: 40.0,
    ..FALL
};

/// The three records, as their own books hold them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Records {
    pub(super) crate_: StampedPose,
    pub(super) walker: StampedPose,
    pub(super) hull: AuthoredMotion,
}

/// The home planet's realm with one hull of the size `half`, berthed at `centre` in the facing `facing`.
fn home_with_hull(kind: NodeKind, centre: DVec3, half: DVec3, facing: DQuat) -> LooseRig {
    home_to(2.0 * HOME_LEVEL_M, kind, centre, half, facing)
}

/// The same realm, whose edge stands `edge_m` from its centre.
fn home_to(edge_m: f64, kind: NodeKind, centre: DVec3, half: DVec3, facing: DQuat) -> LooseRig {
    let hull = parked_hull(0);
    let regions = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, edge_m),
        region_box(hull, Some(OWN_REALM), centre, half),
    ])
    .with_berthed_facings(BTreeMap::from([(hull, facing)]))
    .with_own_realm(OWN_REALM);
    let mut rig = LooseRig::home_with(kind, regions);
    let world = &mut rig.rig.world;
    let mut exterior = world.resource_mut::<crate::stub::realm_head::ExteriorAuthority>();
    exterior.0.insert(hull, Fence(1));
    rig.ball.coarse_over(COARSE_OVER_M);
    rig
}

/// A loose thing at `at` with the velocity `vel`, stamped at `stamp`, held and settled.
fn let_go(rig: &mut LooseRig, entity: EntityId, at: DVec3, vel: DVec3, stamp: u64) {
    let pose = StampedPose {
        vel,
        ..StampedPose::at_rest(config().frame, at, UniverseTick(stamp))
    };
    let thing = Transient {
        pose,
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_at: pose.universe_tick,
        prev_offset: pose.pos,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut owned = rig.rig.world.resource_mut::<OwnedTransients>();
    owned.0.insert(entity, thing);
}

/// The walker in the rig, standing up at `at`, with a still stick.
fn seat_walker(rig: &mut LooseRig, at: DVec3) {
    insert_owned_dot(&mut rig.rig, SESSION, WALKER, at);
    let dot = walker(rig);
    dot.up = at.normalize();
    dot.pose.orient = vd_core::kinematics::orient_in_frame(dot.up, 0.0, 0.0);
    dot.walk_stick = Some([0.0; 3]);
}

/// The walker's copy.
pub(super) fn walker(rig: &mut LooseRig) -> &mut Dot {
    let dots = rig.rig.world.resource_mut::<Dots>().into_inner();
    dots.0.get_mut(&SESSION).expect("the walker's copy")
}

/// The three bodies over the middle of the ball's patch 2, some hundred metres apart.
pub(super) fn three(kind: NodeKind, over: Over) -> LooseRig {
    three_in(2.0 * HOME_LEVEL_M, kind, over)
}

/// The same three in a realm whose edge stands `edge_m` from its centre.
fn three_in(edge_m: f64, kind: NodeKind, over: Over) -> LooseRig {
    let up = |x: f64, z: f64| DVec3::new(x, 1.0, z).normalize();
    let (crate_up, walker_up, hull_up) = (up(0.0, 0.0), up(5.0e-5, 0.0), up(0.0, 5.0e-5));
    let belly_m = floor_along(hull_up) - crate::stub::stand::STAND_CLEARANCE_M;
    let mut rig = home_to(
        edge_m,
        kind,
        hull_up * (belly_m + over.hull_m),
        HULL_HALF,
        DQuat::IDENTITY,
    );
    let at = crate_up * (HOME_LEVEL_M + over.crate_m);
    let_go(
        &mut rig,
        debris(1),
        at,
        DVec3::new(3.0, 0.0, 1.0),
        GRANT_TICK,
    );
    let reach_m = vd_core::occupant::HUMAN_BODY.reach_m;
    seat_walker(
        &mut rig,
        walker_up * (HOME_LEVEL_M + reach_m + over.walker_m),
    );
    let dot = walker(&mut rig);
    dot.walk_stick = Some(over.stick);
    let walks = dot.walker_mut();
    walks.suit = walks.suit.filter(|_| over.suit);
    for dir in [crate_up, walker_up, hull_up] {
        assert_eq!(Ball::patch(dir), 2);
    }
    rig
}

/// The three records.
pub(super) fn records(rig: &LooseRig) -> Records {
    let world = &rig.rig.world;
    let crate_ = rig.moving_pose(debris(1)).or(rig.still_pose(debris(1)));
    let hull = world.resource::<MovingChildren>().motion_of(parked_hull(0));
    Records {
        crate_: crate_.expect("the realm holds the crate"),
        walker: world.resource::<Dots>().0[&SESSION].pose,
        hull: hull.expect("the realm moves the hull"),
    }
}

/// Where each of the three stands in the realm's frame, metres: the crate, the walker's eye, the hull's centre.
pub(super) fn places(records: &Records) -> [DVec3; 3] {
    let of = |pos: LatticePos| pos.delta_m(LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
    [
        of(records.crate_.pos),
        of(records.walker.pos),
        records.hull.metres(),
    ]
}

/// How far each of the three stands from the realm's centre, metres.
pub(super) fn radii(records: &Records) -> [f64; 3] {
    places(records).map(DVec3::length)
}

/// The floors of the three on the ball's own ground, as [`radii`] reads them.
pub(super) fn floors(records: &Records) -> [f64; 3] {
    [
        HOME_LEVEL_M,
        HOME_LEVEL_M + vd_core::occupant::HUMAN_BODY.reach_m,
        floor_along(records.hull.metres().normalize()),
    ]
}

/// One tick of a rig whose walker's stick is stated afresh (a stick that nobody states again reads as released, F8-6).
pub(super) fn one(rig: &mut LooseRig, now: u64) {
    let _ = one_with(rig, now, vec![]);
}

/// The same tick with `inbound`; everything that the shard sent.
fn one_with(
    rig: &mut LooseRig,
    now: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut dots = rig.rig.world.resource_mut::<Dots>();
    for dot in dots.0.values_mut() {
        (dot.stick_at, dot.stick_said) = (TickId(now), UniverseTick(now));
    }
    rig.tick_with(now, inbound)
}

/// One tick of both rigs.
pub(super) fn both(rigs: &mut [LooseRig; 2], now: u64) {
    for rig in rigs {
        one(rig, now);
    }
}

/// The two rigs of a gate: the one whose ground leaves, and the one whose ground never does.
pub(super) fn two(kind: NodeKind, over: Over) -> [LooseRig; 2] {
    [three(kind, over), three(kind, over)]
}

/// ★ G-GROUND-WAITS 1, on two shard kinds. A crate falls from 30 m with some side speed, a walker walks (or it falls 40
/// m with no suit), a hull falls from 50 m, all over one patch. At a tick the patch leaves the memory; the realm's
/// store has it back 1, 2 or 7 ticks after somebody trod there.
/// 1. While it is out, each of the three stays as it was, bit for bit, its stamp too.
/// 2. From the tick after, each is bit for bit where the same body on a ground that never left is: through its fall,
///    its touch and its rest, 400 ticks long.
/// 3. The statistic counts three waits a tick, and none in the other rig.
///
/// PREDICTED before the build: FAILS at item 1 (each is thrown some 300 m up).
#[test]
fn g_ground_waits_a_body_waits_for_the_ground_that_is_read_back() {
    for (needs, over) in [1, 2, 7]
        .into_iter()
        .flat_map(|needs| [(needs, FALL), (needs, DROP)])
    {
        let ends = [system_kind(), planet_kind()].map(|kind| {
            let mut rigs = two(kind, over);
            let from = GRANT_TICK + 30;
            for now in GRANT_TICK + 1..=from {
                both(&mut rigs, now);
            }
            let was = records(&rigs[0]);
            assert_eq!(was, records(&rigs[1]), "{kind:?}: before");
            rigs[0].ball.goes_to_disk(2, needs);
            for now in from + 1..=from + needs {
                both(&mut rigs, now);
                let is = records(&rigs[0]);
                assert_eq!(is, was, "{kind:?}, needs {needs}, tick {now}: it waits");
            }
            for now in from + needs + 1..=from + needs + 400 {
                both(&mut rigs, now);
                assert_eq!(
                    records(&rigs[0]),
                    records(&rigs[1]),
                    "{kind:?}, needs {needs}, tick {now}: the path with the ground held"
                );
            }
            assert_eq!(
                rigs.each_ref().map(|rig| rig.stats().ground_waits),
                [3 * needs, 0]
            );
            assert_eq!(
                rigs[0].counts(),
                (0, 1),
                "{kind:?}: the crate fell and rests"
            );
            records(&rigs[0])
        });
        assert_eq!(ends[0], ends[1], "G-IDENTICAL");
    }
}

/// ★ G-GROUND-WAITS 2, on two shard kinds. A crate rests on the plain, and nobody treads there, so its ground is out of
/// the memory. The ground is made again at the same height, and its news wakes the crate. The store brings the ground
/// back three ticks after the crate's first tread.
/// 1. The crate never leaves its floor by more than the contact's slop.
/// 2. From the tick where its ground is here it is bit for bit where the same crate is on a ball that never let go, and
///    it comes to rest at the same tick with the new word.
///
/// PREDICTED before the build: FAILS at item 1.
#[test]
fn g_ground_waits_a_crate_whose_ground_is_made_again_while_nobody_holds_it_is_not_thrown() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, FALL);
        let mut now = GRANT_TICK;
        while rigs[0].still_pose(debris(1)).is_none() {
            now += 1;
            both(&mut rigs, now);
        }
        // (The walker and the hull leave: nobody else treads on the patch.)
        for rig in &mut rigs {
            let world = &mut rig.rig.world;
            world.resource_mut::<Dots>().0.remove(&SESSION);
            let mut moving = world.resource_mut::<MovingChildren>();
            assert!(moving.release(parked_hull(0)));
        }
        rigs[0].ball.goes_to_disk(2, 3);
        for _ in 0..50 {
            now += 1;
            both(&mut rigs, now);
        }
        let at_rest = rigs[0].still_pose(debris(1));
        assert_eq!(at_rest, rigs[1].still_pose(debris(1)), "{kind:?}");
        assert_eq!(rigs[0].stats().ground_waits, 0, "nobody trod there");
        for rig in &rigs {
            rig.ball.made_again(2);
        }
        let woke = now + 1;
        while now < woke + 200 {
            now += 1;
            both(&mut rigs, now);
            let poses = rigs.each_ref().map(|rig| {
                let pose = rig.moving_pose(debris(1)).or(rig.still_pose(debris(1)));
                pose.expect("the realm holds the crate")
            });
            let off_m = poses[0]
                .pos
                .delta_m(LatticePos::ORIGIN, vd_core::pose::Tier::Fine)
                .length()
                - HOME_LEVEL_M;
            assert!(
                off_m.abs() <= CONTACT_SLOP_M,
                "{kind:?}, tick {now}: {off_m} m"
            );
            if now >= woke + 3 {
                assert_eq!(poses[0], poses[1], "{kind:?}, tick {now}");
                assert_eq!(rigs[0].counts(), rigs[1].counts(), "{kind:?}, tick {now}");
            }
        }
        assert_eq!(rigs[0].stats().ground_waits, 3, "{kind:?}");
        let rests_on = rigs.each_ref().map(|rig| {
            let still = rig.rig.world.resource::<OwnedTransients>().still();
            still
                .patches_of(&debris(1))
                .map(<[crate::stub::stand::Patch]>::to_vec)
        });
        assert_eq!(rests_on[0], Some(vec![rigs[0].ball.stated(2)]), "{kind:?}");
        assert_eq!(rests_on[0], rests_on[1], "{kind:?}");
    }
}

/// The realm pauses after the tick `now` by its own rule ([`pause_realm`]).
fn pause(rig: &mut LooseRig, now: u64) {
    use crate::stub::realm_head::{CoHostedAuthority, ExteriorAuthority};
    let world = &mut rig.rig.world;
    let mut authority = world.remove_resource::<RealmAuthority>().expect("a realm");
    let mut mark = world.remove_resource::<RealmPause>().expect("a realm");
    let mut dots = world.remove_resource::<Dots>().expect("a realm");
    let mut driven = world.remove_resource::<MovingChildren>().expect("a realm");
    let mut exterior = world
        .remove_resource::<ExteriorAuthority>()
        .expect("a realm");
    let mut cohosted = world
        .remove_resource::<CoHostedAuthority>()
        .expect("a realm");
    let mut stats = std::mem::take(&mut *world.resource_mut::<StubStats>());
    pause_realm(
        TickId(now),
        &mut authority,
        &mut mark,
        PauseSide {
            dots: &mut dots.0,
            driven: &mut driven,
            exterior: &mut exterior,
            cohosted: &mut cohosted,
        },
        &mut stats,
    );
    *world.resource_mut::<StubStats>() = stats;
    world.insert_resource(authority);
    world.insert_resource(mark);
    world.insert_resource(dots);
    world.insert_resource(driven);
    world.insert_resource(exterior);
    world.insert_resource(cohosted);
}

/// The realm's own head comes back after the tick `now`: the realm resumes, and its paused copies and children wait
/// for their own heads.
fn realm_resumes(rig: &mut LooseRig, now: u64) {
    let world = &mut rig.rig.world;
    world.resource_mut::<RealmAuthority>().0 = Some(Fence(1));
    let mut stats = std::mem::take(&mut *world.resource_mut::<StubStats>());
    let mut mark = world.resource_mut::<RealmPause>();
    resume_realm(UniverseTick(now), TickId(now), 0, &mut mark, &mut stats);
    *world.resource_mut::<StubStats>() = stats;
}

/// The walker's own head and the hull's come back.
fn things_resume(rig: &mut LooseRig) {
    use crate::stub::realm_head::ExteriorAuthority;
    let (fence, hull) = (Fence(1), parked_hull(0));
    let dot = walker(rig);
    let owned = dot.authority.apply(AuthorityCmd::Resume { fence });
    dot.authority = owned.expect("a paused copy");
    let world = &mut rig.rig.world;
    let mut moving = world.resource_mut::<MovingChildren>();
    assert_eq!(moving.unpause(hull), Some(fence));
    world
        .resource_mut::<ExteriorAuthority>()
        .0
        .insert(hull, fence);
}

/// The three heads come back after the tick `now`.
fn resume(rig: &mut LooseRig, now: u64) {
    realm_resumes(rig, now);
    things_resume(rig);
}

/// ★ G-GROUND-WAITS 3, on two shard kinds. The realm is paused for 250 ticks in the middle of the crate's and the
/// hull's fall, and the ground under them leaves the memory in that time (nobody treads there). At the resume the store
/// brings it back two ticks after the first tread. Nobody is thrown, and nobody catches up the paused time: while they
/// wait each of the three stays where the pause stopped it, and from then on each is bit for bit where the same body is
/// in a realm that paused with its ground held.
///
/// PREDICTED before the build: FAILS (each is thrown at the first tick after the resume).
#[test]
fn g_ground_waits_after_a_pause_nobody_is_thrown_and_nobody_catches_up_the_pause() {
    for (kind, over) in [
        (system_kind(), FALL),
        (system_kind(), DROP),
        (planet_kind(), FALL),
        (planet_kind(), DROP),
    ] {
        let mut rigs = two(kind, over);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        let places = |rig: &LooseRig| {
            let r = records(rig);
            (r.crate_.pos, r.crate_.vel, r.walker.pos, r.hull)
        };
        let was = places(&rigs[0]);
        for rig in &mut rigs {
            pause(rig, from);
        }
        rigs[0].ball.goes_to_disk(2, 2);
        let resumed = from + 250;
        for now in from + 1..=resumed {
            both(&mut rigs, now);
            assert_eq!(places(&rigs[0]), was, "{kind:?}, tick {now}: paused");
        }
        for rig in &mut rigs {
            resume(rig, resumed);
        }
        for now in resumed + 1..=resumed + 400 {
            both(&mut rigs, now);
            if now <= resumed + 2 {
                assert_eq!(places(&rigs[0]), was, "{kind:?}, tick {now}: it waits");
                // (Its place speaks at the resume's tick, so no picture draws a slow glide over the pause.)
                let is = records(&rigs[0]);
                let stamps = [is.crate_.universe_tick, is.walker.universe_tick];
                assert_eq!(stamps, [UniverseTick(resumed); 2], "{kind:?}, tick {now}");
            } else {
                assert_eq!(records(&rigs[0]), records(&rigs[1]), "{kind:?}, tick {now}");
            }
        }
        assert_eq!(rigs[0].stats().ground_waits, 6, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 10, on two shard kinds: A PAUSE ENDS THE COUNT OF THE MISSED TICKS. The ground under the three
/// leaves the memory, and two ticks later the realm pauses for ten ticks, shorter than the ledger's window. The store
/// brings the ground back in the pause, or two ticks after the resume. From the tick where its ground is here each of
/// the three is bit for bit where the same body is in a realm that paused when the wait began.
///
/// PREDICTED before the build: FAILS.
#[test]
fn g_ground_waits_a_pause_ends_the_count_of_the_missed_ticks() {
    for (kind, needs, waits) in [
        (system_kind(), 5, 2),
        (system_kind(), 14, 4),
        (planet_kind(), 5, 2),
        (planet_kind(), 14, 4),
    ] {
        let mut rigs = two(kind, DROP);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        rigs[0].ball.goes_to_disk(2, needs);
        pause(&mut rigs[1], from);
        for now in from + 1..=from + 2 {
            both(&mut rigs, now);
        }
        pause(&mut rigs[0], from + 2);
        let resumed = from + 12;
        for now in from + 3..=resumed {
            both(&mut rigs, now);
        }
        for rig in &mut rigs {
            resume(rig, resumed);
        }
        for now in resumed + 1..=resumed + 400 {
            both(&mut rigs, now);
            if now > from + needs {
                assert_eq!(
                    records(&rigs[0]),
                    records(&rigs[1]),
                    "{kind:?}, needs {needs}, tick {now}"
                );
            }
        }
        assert_eq!(rigs[0].stats().ground_waits, 3 * waits, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 22 (F8-16b, rule 5; the gate of a control that no gate caught), on two shard kinds: A LEASE THAT COMES
/// LATE, AND THE GROUND IS ON ITS WAY THEN. The realm pauses for 20 ticks and resumes; the walker's own lease and the
/// hull's come five ticks behind it, and the ground under the three is back nine ticks behind it. Required: from that tick on
/// each of the three is bit for bit where the same body is in a realm whose ground never left. So it takes the ticks since
/// the resume, those of the lease and those of the ground.
///
/// PREDICTED: PASS. Without the rule the walker lost the ticks that it waited for its lease.
///
/// **Example.** A player falls toward a plain, and the planet's computer pauses. It goes on, and a quarter of a second later the
/// orchestrator says that the player is still its own. The player falls on beside the crate that fell beside them.
#[test]
fn g_ground_waits_behind_a_late_lease_a_body_takes_the_ticks_of_both() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, DROP);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        for rig in &mut rigs {
            pause(rig, from);
        }
        rigs[0].ball.goes_to_disk(2, 8);
        let resumed = from + 20;
        for now in from + 1..=resumed {
            both(&mut rigs, now);
        }
        for rig in &mut rigs {
            realm_resumes(rig, resumed);
        }
        for now in resumed + 1..=resumed + 400 {
            both(&mut rigs, now);
            if now == resumed + 4 {
                for rig in &mut rigs {
                    things_resume(rig);
                }
            }
            if now > resumed + 8 {
                assert_eq!(records(&rigs[0]), records(&rigs[1]), "{kind:?}, tick {now}");
            }
        }
        assert_eq!(rigs[0].stats().ground_waits, 8 + 2 * 4, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 18 (F8-16b, rule 5; the step 1 plan's §3.124 part A2; written before the cure), on two shard kinds: EACH OF
/// TWO WAITS HAS THE WHOLE WINDOW. The realm goes on behind a pause. The heads of the walker and of the hull come 40 ticks
/// later, and the ground under them is back 20 ticks after that. The ledger's window is 52 ticks: each wait is shorter, and
/// the two together are longer. In a second story the hull landed 10 ticks before the resume. Required: from then on the walker
/// and the hull are bit for bit where they are in a realm whose ground never left.
///
/// PREDICTED on the text before: FAILS for the hull in the first story: it counts the ticks of its lease as ticks of the
/// ground's wait, and takes one step for 61. The walker beside it takes them all.
///
/// **Example.** A player with no suit and a cargo hull fall side by side toward a plain, and the planet's computer pauses. They
/// fall on side by side, whatever comes back last.
#[test]
fn g_ground_waits_a_late_lease_and_a_late_ground_have_a_window_each() {
    use crate::stub::realm_head::ExteriorAuthority;
    let (hull, ship) = (parked_hull(0), DirectoryKey::Ship(EntityId(2_000)));
    let mut wrong = Vec::new();
    for (kind, lands) in [
        (system_kind(), false),
        (system_kind(), true),
        (planet_kind(), false),
        (planet_kind(), true),
    ] {
        let mut rigs = two(kind, DROP);
        assert_eq!(super::long_gap::window_of(&rigs[0].rig), 52);
        let from = GRANT_TICK + 30;
        let (resumed, leased) = (from + 20, from + 60);
        for now in GRANT_TICK + 1..=leased + 100 {
            if now == resumed - 9 {
                for rig in rigs.iter_mut().filter(|_| lands) {
                    let mut moving = rig.rig.world.resource_mut::<MovingChildren>();
                    let motion = moving.motion_of(hull).expect("the realm holds the hull");
                    let _ = moving.release(hull);
                    moving.adopt_arrival(hull, motion, UniverseTick(now - 4), UniverseTick(now));
                    moving.pause_child(hull, Fence(1));
                }
            }
            let mut words = Vec::new();
            if now == leased {
                words = vec![
                    head(DirectoryKey::Entity(WALKER), SHARD, Fence(1)),
                    head(ship, SHARD, Fence(1)),
                ];
            }
            for rig in &mut rigs {
                let _ = one_with(rig, now, words.clone());
            }
            if now == from {
                rigs[0].ball.goes_to_disk(2, 60);
                for rig in &mut rigs {
                    pause(rig, from);
                }
            }
            if now == resumed {
                for rig in &mut rigs {
                    realm_resumes(rig, resumed);
                }
            }
            if now > resumed + 60 {
                let [is, should] = rigs.each_ref().map(records);
                let same = [is.walker == should.walker, is.hull == should.hull];
                wrong.extend((same != [true; 2]).then_some((kind, lands, now, same)));
            }
        }
        for rig in &rigs {
            let leases = rig.rig.world.resource::<ExteriorAuthority>();
            assert!(leases.0.contains_key(&hull), "the hull's lease is back");
        }
        wrong.truncate(8);
    }
    assert_eq!(
        wrong,
        vec![],
        "(the shard, the hull landed in the pause, the tick, the walker and the hull are where they should be)"
    );
}

/// ★ G-GROUND-WAITS 4, on two shard kinds. The store needs eight ticks more than the ledger's window. Each of the three
/// stays where it was for all of them. Then it goes on from there with one ordinary step: no missed tick is caught up,
/// and nobody is thrown. The crate and the hull end their fall on the plain, and the walker walks on.
///
/// PREDICTED before the build: FAILS (thrown at the first tick).
#[test]
fn g_ground_waits_past_the_window_a_body_goes_on_from_where_it_was() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = three(kind, FALL);
        let of_rig = rig.rig.world.resource::<StubConfig>();
        let needs = u64::from(crate::stub::placement_window_ticks(of_rig)) + 8;
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            one(&mut rig, now);
        }
        let was = records(&rig);
        rig.ball.goes_to_disk(2, needs);
        for now in from + 1..=from + needs {
            one(&mut rig, now);
            assert_eq!(records(&rig), was, "{kind:?}, tick {now}: it waits");
        }
        let back = from + needs + 1;
        one(&mut rig, back);
        let is = records(&rig);
        // Each of them moved as far as its speed takes it in one step. (The crate and the hull fell for 0.6 s: 6 m/s,
        // so one step is 0.12 m, and the missed ones would be some metres. The walker walks along the plain, so its
        // height says nothing about the steps that it takes.)
        let speeds = [was.crate_.vel, was.walker.vel, was.hull.vel_mps()].map(DVec3::length);
        assert!(speeds[1] > 0.5, "{kind:?}: the walker walks");
        for ((before, after), speed) in places(&was).into_iter().zip(places(&is)).zip(speeds) {
            let most_m = (speed + 0.3) * super::rest::GAME_DT + 1.0e-3;
            let moved_m = before.distance(after);
            assert!(moved_m <= most_m, "{kind:?}: {moved_m} m in one step");
        }
        assert_eq!(is.crate_.universe_tick, UniverseTick(back), "{kind:?}");
        assert_eq!(is.walker.universe_tick, UniverseTick(back), "{kind:?}");
        for now in back + 1..=back + 470 {
            one(&mut rig, now);
        }
        let ends = records(&rig);
        for (r, floor) in radii(&ends).into_iter().zip(floors(&ends)) {
            assert!(
                (r - floor).abs() <= CONTACT_SLOP_M,
                "{kind:?}: {}",
                r - floor
            );
        }
        assert_eq!(rig.stats().ground_waits, 3 * needs, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 5, on two shard kinds: A GROUND THAT THE STORE LACKS IS WAITED FOR BY NOBODY (ruling PH22 stands:
/// it must be made first, and that can take minutes). The patch leaves the memory and the store does not have it: the
/// coarser ground, 5 m lower, is the ground, and each of the three takes the path that it takes on a ball that is 5 m
/// lower there, bit for bit.
///
/// PREDICTED before the build: PASSES, and after it too.
#[test]
fn g_ground_waits_for_no_ground_that_the_store_lacks() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, FALL);
        rigs[0].ball.coarse_over(-5.0);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        rigs[0].ball.leaves(2);
        rigs[1].ball.drop_patch(2, 5.0);
        for now in from + 1..=from + 300 {
            both(&mut rigs, now);
            assert_eq!(records(&rigs[0]), records(&rigs[1]), "{kind:?}, tick {now}");
        }
        assert_eq!(rigs[0].stats().ground_waits, 0, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 6, on two shard kinds: AN ARRIVAL'S GROUND IS ASKED FOR WHEN ITS RECORD LANDS. A crate's batch and
/// a walker's record land in the home planet's realm at one tick, each 30 m over a patch of its own that is out of the
/// memory, so neither one's tread brings the other one's ground; their promotes come five ticks later.
/// 1. The store needs three ticks: nobody waits, and from the promote each is bit for bit where the same arrival is
///    over a ground that never left.
/// 2. The store needs twelve ticks: each stays at its record for the seven ticks after its promote, and from the next
///    tick it is there too: it took its whole gap.
///
/// PREDICTED before the build: FAILS (both read the coarser ground at the promote and are thrown).
#[test]
fn g_ground_waits_an_arrivals_ground_is_asked_for_when_its_record_lands() {
    for (kind, needs, waits) in [
        (system_kind(), 3, 0),
        (system_kind(), 12, 7),
        (planet_kind(), 3, 0),
        (planet_kind(), 12, 7),
    ] {
        let mut rigs = [
            LooseRig::home_with(kind, super::loose::home_regions()),
            LooseRig::home_with(kind, super::loose::home_regions()),
        ];
        rigs[0].ball.coarse_over(COARSE_OVER_M);
        for patch in [1, 2] {
            rigs[0].ball.goes_to_disk(patch, needs);
        }
        let (lands, promote) = (GRANT_TICK + 1, GRANT_TICK + 6);
        let batch = TransferId(0xB1);
        let vel = DVec3::new(3.0, -2.0, 0.0);
        let at = |x: f64| DVec3::new(x, 1.0, 0.0).normalize() * (HOME_LEVEL_M + 30.0);
        let pose = StampedPose {
            vel,
            ..StampedPose::at_rest(config().frame, at(0.0), UniverseTick(GRANT_TICK))
        };
        let patches = [0.0, 1.5].map(|x| Ball::patch(at(x).normalize()));
        assert_eq!(patches, [2, 1], "the crate's and the walker's");
        for rig in &mut rigs {
            seat_walker(rig, at(1.5));
            let dot = walker(rig);
            dot.pose.vel = vel;
            dot.authority = Authority::Ghost {
                source_fence: Fence(1),
                since_tick: TickId(lands),
            };
            dot.walker_mut().arrive(UniverseTick(lands));
            rig.deliver_batch(lands, batch, debris(1), pose);
            for now in lands + 1..promote {
                let _ = rig.tick(now);
            }
            walker(rig).authority = Authority::Owned { fence: Fence(1) };
            rig.promote(promote, batch);
        }
        let seen = |rig: &LooseRig| {
            let crate_ = rig.moving_pose(debris(1)).or(rig.still_pose(debris(1)));
            (crate_, rig.rig.world.resource::<Dots>().0[&SESSION].pose)
        };
        let landed = seen(&rigs[0]);
        for now in promote..=promote + 300 {
            if now > promote {
                both(&mut rigs, now);
            }
            let must = if now < promote + waits {
                landed
            } else {
                seen(&rigs[1])
            };
            assert_eq!(seen(&rigs[0]), must, "{kind:?}, needs {needs}, tick {now}");
        }
        let stamp = seen(&rigs[0]).1.universe_tick;
        assert_eq!(stamp, UniverseTick(promote + 300), "the walker is stepped");
        let counted = rigs.each_ref().map(|rig| rig.stats().ground_waits);
        assert_eq!(counted, [2 * waits, 0], "{kind:?}, needs {needs}");
    }
}

/// ★ G-GROUND-WAITS 7, on two shard kinds: A FAST BODY ASKS FOR ITS GROUND A SECOND AHEAD. A crate flies 100 m over the
/// plain at 7.9 km/s toward a patch that is out of the memory, and the store needs 40 ticks (0.8 s). Two kilometres
/// round the crate are 0.25 s of its flight; a second ahead of it is enough. It never waits, and it flies on bit for
/// bit as over a ground that never left.
///
/// PREDICTED before the build: FAILS (at the edge it reads the coarser ground, 200 m over it, and is thrown).
#[test]
fn g_ground_waits_a_fast_body_asks_for_its_ground_a_second_ahead() {
    const SPEED: f64 = 7_925.0;
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [
            LooseRig::home_with(kind, super::loose::home_regions()),
            LooseRig::home_with(kind, super::loose::home_regions()),
        ];
        rigs[0].ball.coarse_over(COARSE_OVER_M);
        rigs[0].ball.goes_to_disk(2, 40);
        // (The edge of patch 1 stands where the direction's x is a half: at 60 degrees. The crate crosses it at its
        // 100th step.)
        let radius_m = HOME_LEVEL_M + 100.0;
        let angle = std::f64::consts::FRAC_PI_3 - 99.5 * SPEED * super::rest::GAME_DT / radius_m;
        let (sin, cos) = angle.sin_cos();
        let (at, ahead) = (DVec3::new(cos, sin, 0.0), DVec3::new(-sin, cos, 0.0));
        for rig in &mut rigs {
            let_go(rig, debris(1), at * radius_m, ahead * SPEED, GRANT_TICK);
        }
        let mut patches = Vec::new();
        for now in GRANT_TICK + 1..=GRANT_TICK + 200 {
            both(&mut rigs, now);
            let poses = rigs.each_ref().map(|rig| rig.moving_pose(debris(1)));
            assert_eq!(poses[0], poses[1], "{kind:?}, tick {now}");
            let pos = poses[0].expect("it flies").pos;
            let dir = pos.delta_m(LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
            patches.push(Ball::patch(dir.normalize()));
        }
        assert_eq!((patches[98], patches[100]), (1, 2), "it crossed the edge");
        assert_eq!(rigs[0].stats().ground_waits, 0, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 8, on two shard kinds: A LONG HULL WAITS FOR THE GROUND UNDER ITS FAR END. A station of five
/// kilometres comes down over the edge of two patches; the ground under its far end alone, 2.3 km from its centre,
/// leaves the memory. The station waits for it, two ticks long, and then goes on bit for bit as with its ground held.
///
/// PREDICTED before the build: FAILS (its floor stands on the coarser ground at its far end, and it is thrown).
#[test]
fn g_ground_waits_a_long_hull_waits_for_the_ground_under_its_far_end() {
    let z = 0.5 - 2_300.0 * 0.75_f64.sqrt() / HOME_LEVEL_M;
    let up = DVec3::new(-(1.0 - z * z).sqrt(), 0.0, z);
    let along = (DVec3::Z - up * up.z).normalize();
    let facing = DQuat::from_mat3(&DMat3::from_cols(up.cross(along), up, along));
    let half = DVec3::new(50.0, 20.0, 2_500.0);
    let centre = up * (HOME_LEVEL_M + half.y + 40.0);
    let end = (centre + along * half.z).normalize();
    assert_eq!((Ball::patch(up), Ball::patch(end)), (0, 3));
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [
            home_with_hull(kind, centre, half, facing),
            home_with_hull(kind, centre, half, facing),
        ];
        let motion = |rig: &LooseRig| {
            let moving = rig.rig.world.resource::<MovingChildren>();
            moving
                .motion_of(parked_hull(0))
                .expect("the realm moves it")
        };
        let from = GRANT_TICK + 10;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        let was = motion(&rigs[0]);
        assert!(was.vel_mps().length() > 1.0, "{kind:?}: it falls");
        rigs[0].ball.goes_to_disk(3, 2);
        for now in from + 1..=from + 400 {
            both(&mut rigs, now);
            let must = if now <= from + 2 {
                was
            } else {
                motion(&rigs[1])
            };
            assert_eq!(motion(&rigs[0]), must, "{kind:?}, tick {now}");
        }
        assert_eq!(rigs[0].stats().ground_waits, 2, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 9, on two shard kinds: A BODY OVER EVERY GROUND WAITS FOR NONE. The three stand with their lowest
/// points two metres over the highest ground of the realm, or two metres under its height, and the ground under them is
/// on its way. Over it none waits; under it each one does.
///
/// PREDICTED before the build: FAILS at the second half (nobody waits).
#[test]
fn g_ground_waits_a_body_over_every_ground_waits_for_none() {
    for kind in [system_kind(), planet_kind()] {
        for (over_m, waits) in [(COARSE_OVER_M + 2.0, 0), (COARSE_OVER_M - 2.0, 3)] {
            let over = Over {
                crate_m: over_m,
                walker_m: over_m,
                hull_m: over_m,
                ..DROP
            };
            let mut rig = three(kind, over);
            let _ = rig.tick(GRANT_TICK + 1);
            rig.ball.goes_to_disk(2, 5);
            let _ = rig.tick(GRANT_TICK + 2);
            assert_eq!(rig.stats().ground_waits, waits, "{kind:?}, {over_m} m");
        }
    }
}

/// The orchestrator's orders to hand each of the three over to the realm round this one: the flush of the walker's
/// first crossing, the flush of the hull's, and the grant of the crate's.
fn hand_over_orders() -> Vec<Inbound> {
    let hull = DirectoryKey::exterior_of(parked_hull(0)).expect("a hull has its key");
    let crate_ = DirectoryKey::Entity(debris(1));
    let flush = |subject: DirectoryKey| {
        InterShardFlow::FlushSource(FlushSource {
            transfer: crossing_transfer_id(subject, Fence(1), 0),
            subject,
            step_id: FLUSH_SOURCE_STEP,
            to_realm: ROOT_REALM,
            to_parent: None,
        })
    };
    let stay = vd_wire::intershard::GENESIS_STAY;
    let grant = InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
        subject: crate_,
        dest: DEST_NODE,
        to_realm: ROOT_REALM,
        dst_realm_fence: Fence(1),
        batch: transient_batch_id(crate_, OWN_REALM, Fence(1), stay),
        to_parent: None,
    });
    [flush(DirectoryKey::Entity(WALKER)), flush(hull), grant]
        .map(|flow| wire_msg(ORCH, MsgClass::Saga, &flow))
        .into()
}

/// The records that left the realm in one tick's outbound: a flushed thing's, or a batch's with its items.
fn handed_over(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<InterShardFlow> {
    let flows = sent
        .iter()
        .filter_map(|(_, _, bytes)| postcard::from_bytes::<InterShardFlow>(bytes).ok());
    flows
        .filter(|flow| match flow {
            InterShardFlow::TransferAck(TransferAck::SourceFlushed { .. }) => true,
            InterShardFlow::Transfer(sent) => sent.step_id == TRANSIENT_BATCH_STEP,
            _ => false,
        })
        .collect()
}

/// ★ G-GROUND-WAITS 11, on two shard kinds: A BODY THAT WAITS IS HANDED OVER WHEN IT HAS ITS STEPS (F8-15d's second
/// look, point 2). The three fall outside their realm's edge, and each asks for the realm round it. Their ground leaves
/// the memory for seven ticks. In the third of them the orchestrator's orders come: hand the walker, the hull and the
/// crate over.
/// 1. While they wait nothing leaves: each one's place speaks at a tick before the wait, and a record that is stamped
///    with the tick of now would leave the thing behind by the whole wait.
/// 2. In the tick in which their ground is here all three leave, and the records are, bit for bit, those of a realm
///    whose ground never left and whose orders come in that tick.
///
/// PREDICTED before the build: FAILS at item 1 (all three leave in the tick of the orders).
#[test]
fn g_ground_waits_a_body_that_waits_is_handed_over_when_it_has_its_steps() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [0, 1].map(|_| three_in(0.9 * HOME_LEVEL_M, kind, DROP));
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        assert_eq!(records(&rigs[0]), records(&rigs[1]), "{kind:?}: before");
        rigs[0].ball.goes_to_disk(2, 7);
        let back = from + 8;
        for now in from + 1..=back + 3 {
            let mut left = Vec::new();
            for (rig, ordered) in rigs.iter_mut().zip([from + 3, back]) {
                let orders = if now == ordered {
                    hand_over_orders()
                } else {
                    vec![]
                };
                left.push(handed_over(&one_with(rig, now, orders)));
            }
            assert_eq!(left[0], left[1], "{kind:?}, tick {now}: what leaves");
            let count = if now == back { 3 } else { 0 };
            assert_eq!(left[0].len(), count, "{kind:?}, tick {now}");
        }
        assert_eq!(rigs[0].stats().ground_waits, 21, "{kind:?}");
        assert_eq!(records(&rigs[0]), records(&rigs[1]), "{kind:?}: after");
    }
}

/// ★ G-GROUND-WAITS 16, on two shard kinds: A CRATE THAT WAITS IS NOT SHIPPED WHEN ITS BATCH IS ASKED FOR AGAIN
/// (F8-15d's second look, point 2). The crate falls outside its realm's edge, its ground leaves the memory for seven
/// ticks, and the grant of its hand-over comes in the second of them. The orchestrator hears nothing, and in the fourth
/// it asks for the batch again. While the crate waits nothing leaves. In the tick in which its ground is here the batch
/// leaves, once, and it is, bit for bit, the one of a realm whose ground never left and whose grant comes in that tick.
///
/// Example: a crate drifts out of the home planet's realm while its computer reads the hills below it back from the
/// disk. The batch that the star system gets says where the crate is now, and not where it was before the wait.
///
/// PREDICTED before its run: PASSES (the arm was written with the cure; its control: the question ships a waiting
/// crate).
#[test]
fn g_ground_waits_a_crate_that_waits_is_not_shipped_when_its_batch_is_asked_for_again() {
    use vd_wire::intershard::{RE_SOLICIT_STEP, TransientReSolicit};
    let subject = DirectoryKey::Entity(debris(1));
    let grant = || hand_over_orders()[2..].to_vec();
    let asks_again = || {
        let stay = vd_wire::intershard::GENESIS_STAY;
        let question = InterShardFlow::TransientReSolicit(TransientReSolicit {
            transfer: transient_batch_id(subject, OWN_REALM, Fence(1), stay),
            step_id: RE_SOLICIT_STEP,
            subject,
            dest: DEST_NODE,
            to_realm: ROOT_REALM,
            dst_realm_fence: Fence(1),
        });
        vec![wire_msg(ORCH, MsgClass::Saga, &question)]
    };
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [0, 1].map(|_| three_in(0.9 * HOME_LEVEL_M, kind, DROP));
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        rigs[0].ball.goes_to_disk(2, 7);
        let back = from + 8;
        for now in from + 1..=back + 3 {
            let mut left = Vec::new();
            for (rig, granted) in rigs.iter_mut().zip([from + 2, back]) {
                let orders = match now {
                    now if now == granted => grant(),
                    now if (now == from + 4) & (granted < back) => asks_again(),
                    _ => vec![],
                };
                left.push(handed_over(&one_with(rig, now, orders)));
            }
            assert_eq!(left[0], left[1], "{kind:?}, tick {now}: what leaves");
            let count = usize::from(now == back);
            assert_eq!(left[0].len(), count, "{kind:?}, tick {now}");
        }
        // (The emit waited in six ticks, and the answer to the question in one.)
        assert_eq!(rigs[0].stats().hand_overs_waited, 7, "{kind:?}");
    }
}

/// The input of a walker who holds the forward stick and the boost at the tick `now`, as the client says it.
fn presses(now: u64) -> Inbound {
    let boost = vd_core::controls::mask_of(vd_core::controls::BOOST_INDEX);
    input_msg_bits(now, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0], boost)
}

/// The hull's push and turn from now on.
fn takes_the_controls(rig: &mut LooseRig, now: u64) {
    let moving = &mut *rig.rig.world.resource_mut::<MovingChildren>();
    let held = moving.integrator_mut().0.get_mut(&parked_hull(0));
    let held = held.expect("the realm moves the hull");
    let push = crate::stub::drive::push_units(DVec3::new(0.0, 12.0, 3.0));
    held.drive = (push, [200, 0, 0]);
    held.drive_at = (Fence(1), UniverseTick(now));
}

/// ★ G-GROUND-WAITS 12, on two shard kinds: CONTROLS THAT CHANGE IN THE WAIT (F8-15d's second look, point 4). The walker's
/// stick is still, on the plain or in the air with its suit on, and nobody pushes the hull. Their ground leaves the memory
/// for seven ticks. In the fourth of them, or in the tick in which the ground is here, the player presses the stick with
/// the boost, and the hull's pilot pushes and turns. From the tick in which the ground is here on each is, bit for bit,
/// where the same body is over a ground that never left:
/// 1. the hull where its controls change in the tick in which the ground is here (the missed ticks take the controls that
///    stood when the wait began);
/// 2. ★ the walker where the player presses in the same tick (RESTATED by F8-16b, rule 6, before the cure: an input acts in
///    the step of its own tick; before, a press in the wait acted from the tick in which the ground is here).
///
/// PREDICTED before the build: FAILS (the missed ticks take the new controls: the walker and the hull jump ahead).
/// PREDICTED before rule 6: FAILS for the walker who presses in the fourth tick.
#[test]
fn g_ground_waits_the_missed_ticks_take_the_controls_of_their_own_ticks() {
    let on_the_plain = Over {
        stick: [0.0; 3],
        ..FALL
    };
    let in_the_air = Over {
        walker_m: 40.0,
        ..on_the_plain
    };
    for (kind, over, pressed) in [system_kind(), planet_kind()].into_iter().flat_map(|kind| {
        [(on_the_plain, 4), (in_the_air, 4), (in_the_air, 8)].map(|(over, at)| (kind, over, at))
    }) {
        let mut rigs = two(kind, over);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        rigs[0].ball.goes_to_disk(2, 7);
        let back = from + 8;
        for now in from + 1..=back + 200 {
            for (rig, at) in rigs.iter_mut().zip([from + pressed, back]) {
                if now >= at {
                    takes_the_controls(rig, now);
                }
                let says = (now >= from + pressed).then(|| presses(now));
                let _ = one_with(rig, now, says.into_iter().collect());
            }
            if now >= back {
                let is = rigs.each_ref().map(records);
                assert_eq!(is[0], is[1], "{kind:?}, pressed at {pressed}, tick {now}");
            }
        }
        assert_eq!(rigs[0].stats().ground_waits, 21, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 17 (F8-16b, rule 3; FOUND by reading before the commit; written before the cure), on two shard kinds: A
/// WAIT THAT BEGINS IN A LONG TICK KEEPS EACH TICK. The ground under the three leaves the memory, and in that moment the
/// planet's computer hangs for five ticks: it finds the ground gone in the tick in which it goes on. Three of its ticks
/// later the ground is back. Required: from there on each of the three is, bit for bit, where the same body is over a ground
/// that never left, on a computer that never hung. The second case hangs again in the wait itself.
///
/// PREDICTED before the cure: FAILS for the walker: it takes one tick of the five.
///
/// **Example.** The home planet's computer reads a slow disk, and with it the ground under a player who falls. The player
/// falls on by all the ticks that passed, beside the crate that they let go.
#[test]
fn g_ground_waits_a_wait_that_begins_in_a_long_tick_keeps_each_tick() {
    let clocks = [[5, 1, 1, 1, 1], [5, 1, 4, 1, 1]];
    for (kind, over, clock) in [system_kind(), planet_kind()].into_iter().flat_map(|kind| {
        [FALL, DROP]
            .into_iter()
            .flat_map(move |over| clocks.map(|clock| (kind, over, clock)))
    }) {
        let mut rigs = two(kind, over);
        let mut now = GRANT_TICK + 30;
        for t in GRANT_TICK + 1..=now {
            both(&mut rigs, t);
        }
        rigs[0].ball.goes_to_disk(2, 3);
        for by in clock {
            for t in now + 1..=now + by {
                one(&mut rigs[1], t);
            }
            now += by;
            rigs[0].rig.world.resource_mut::<ClockSample>().elapsed = by;
            one(&mut rigs[0], now);
        }
        for t in now + 1..=now + 60 {
            both(&mut rigs, t);
            let is = rigs.each_ref().map(records);
            assert_eq!(is[0], is[1], "{kind:?}, {over:?}, {clock:?}, tick {t}");
        }
    }
}

/// ★ G-GROUND-WAITS 15, on two shard kinds: A HAND-OVER THAT WAITS WHEN ITS REALM PAUSES IS ASKED FOR AGAIN (F8-15d's
/// second look, point 2; F8-3). The three fall outside their realm's edge, their ground leaves the memory, and the
/// orders to hand them over come while they wait. Two ticks later the realm pauses.
/// 1. Nothing leaves in the pause, though the ground comes back in it. The realm answers neither of the two flushes: it
///    ends them, counted.
/// 2. After the resume the crate leaves with its batch, which is the realm's own to send. The walker and the hull stay,
///    until the orchestrator asks for each again; then both leave, with their places of that tick.
///
/// PREDICTED before its run: PASSES (the arm was written with the cure; its control: the flushes stay due in a pause).
#[test]
fn g_ground_waits_a_flush_that_waits_when_its_realm_pauses_is_asked_for_again() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = three_in(0.9 * HOME_LEVEL_M, kind, DROP);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            one(&mut rig, now);
        }
        rig.ball.goes_to_disk(2, 6);
        let (ordered, paused, resumed) = (from + 2, from + 4, from + 12);
        let asked_again = resumed + 10;
        let mut left = BTreeMap::new();
        for now in from + 1..=asked_again + 5 {
            let orders = match now {
                now if now == ordered => hand_over_orders(),
                now if now == asked_again => hand_over_orders()[..2].to_vec(),
                _ => vec![],
            };
            let sent = handed_over(&one_with(&mut rig, now, orders));
            left.extend((!sent.is_empty()).then_some((now, sent.len())));
            if now == paused {
                pause(&mut rig, now);
            }
            if now == resumed {
                resume(&mut rig, now);
            }
        }
        let must = BTreeMap::from([(resumed + 1, 1), (asked_again, 2)]);
        assert_eq!(left, must, "{kind:?}: what leaves, by its tick");
        assert_eq!(rig.stats().flushes_paused, 2, "{kind:?}");
    }
}

/// ★ G-GROUND-WAITS 13, on two shard kinds: A COPY THAT RESUMES AFTER ITS REALM CATCHES UP NOTHING (F8-15d's second
/// look, point 6). The ground under the three leaves the memory, and two ticks later their realm pauses by its own
/// rule. The realm's own head comes ten ticks later, and the heads of the walker and of the hull ten ticks after that:
/// the walker and the hull stood paused in those ten ticks too. From the resume of each the three are, bit for bit,
/// where the same bodies are in a realm that paused when the wait began.
///
/// PREDICTED before the build: FAILS (the walker takes eleven steps in the first tick after its own resume).
#[test]
fn g_ground_waits_a_copy_that_resumes_after_its_realm_catches_up_nothing() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, DROP);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        rigs[0].ball.goes_to_disk(2, 3);
        pause(&mut rigs[1], from);
        for now in from + 1..=from + 2 {
            both(&mut rigs, now);
        }
        pause(&mut rigs[0], from + 2);
        let (realm_at, things_at) = (from + 12, from + 22);
        for now in from + 3..=things_at + 200 {
            both(&mut rigs, now);
            for rig in &mut rigs {
                if now == realm_at {
                    realm_resumes(rig, now);
                }
                if now == things_at {
                    things_resume(rig);
                }
            }
            let is = rigs.each_ref().map(records);
            assert_eq!(is[0].crate_.pos, is[1].crate_.pos, "{kind:?}, tick {now}");
            assert_eq!(is[0].walker.pos, is[1].walker.pos, "{kind:?}, tick {now}");
            assert_eq!(is[0].hull, is[1].hull, "{kind:?}, tick {now}");
        }
        assert_eq!(rigs[0].stats().ground_waits, 6, "{kind:?}");
    }
}

/// Where the realm's book of now writes the hull: its place, metres in the realm's frame, and its facing.
fn written(rig: &LooseRig) -> (DVec3, DQuat) {
    let ledger = &rig.rig.world.resource::<Placements>().0;
    let book = ledger.head(OWN_REALM).expect("a book");
    let row = book.of(frame_of(parked_hull(0))).expect("the hull's row");
    let cell = LatticePos::at(row.origin_cell, row.origin);
    let at = cell.delta_m(LatticePos::ORIGIN, vd_core::pose::Tier::Fine);
    (at, row.orientation)
}

/// ★ G-GROUND-WAITS 14, on two shard kinds: A HULL THAT WAITS IS WRITTEN WHERE ITS SPEED TAKES IT (F8-15d's second
/// look, point 3). A hull flies at 300 m/s, 200 m over the plain, and turns by 0.2 rad/s. Its ground leaves the memory.
/// 1. For seven ticks the hull waits. The book of each tick, which every viewer sees and every passenger who steps out
///    is placed by, writes it within 0.2 m of the hull whose ground never left (gravity bends the path by 0.1 m in that
///    time), and in the same facing. In the tick in which its ground is here the two rows are one, bit for bit.
/// 2. Its ground needs eight ticks more than the ledger's window. Past the window the missed ticks are not caught up,
///    so the book writes the hull where it goes on from.
///
/// PREDICTED before the build: FAILS at item 1 (the hull stands in the book, 6 m a tick behind).
#[test]
fn g_ground_waits_a_hull_that_waits_is_written_where_its_speed_takes_it() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = two(kind, FALL);
        let window = {
            let of_rig = rigs[0].rig.world.resource::<StubConfig>();
            u64::from(crate::stub::placement_window_ticks(of_rig))
        };
        let from = GRANT_TICK + 5;
        for now in GRANT_TICK + 1..=from {
            both(&mut rigs, now);
        }
        for rig in &mut rigs {
            let world = &mut rig.rig.world;
            world.resource_mut::<Dots>().0.remove(&SESSION);
            let mut moving = world.resource_mut::<MovingChildren>();
            let held = moving.integrator_mut().0.get_mut(&parked_hull(0));
            let held = held.expect("the realm moves the hull");
            let up = held.state.metres().normalize();
            let at = LatticePos::from_metres(up * (HOME_LEVEL_M + 200.0), held.state.tier());
            held.state = held
                .state
                .at_place(at)
                .with_velocity(up.any_orthonormal_vector() * 300.0);
            held.state = held.state.with_spin(DVec3::Y * 0.2);
        }
        for (needs, first) in [(7, from), (window + 8, from + 40)] {
            for now in first.max(from + 1)..=first + 3 {
                both(&mut rigs, now);
            }
            let was = written(&rigs[0]);
            assert_eq!(was, written(&rigs[1]), "{kind:?}, needs {needs}: before");
            rigs[0].ball.goes_to_disk(2, needs);
            for missed in 1..=needs {
                both(&mut rigs, first + 3 + missed);
                let (is, must) = (written(&rigs[0]), written(&rigs[1]));
                if missed < window {
                    let off_m = is.0.distance(must.0);
                    let most_m = 0.2_f64.max(6.0 * (missed as f64 * super::rest::GAME_DT).powi(2));
                    assert!(off_m <= most_m, "{kind:?}, {missed} missed: {off_m} m off");
                    let turned = is.1.dot(must.1).abs();
                    assert!(turned > 1.0 - 1.0e-9, "{kind:?}, {missed} missed: {turned}");
                }
                if missed > window {
                    assert_eq!(is, was, "{kind:?}, {missed} missed: it goes on from there");
                }
            }
            let back = first + 3 + needs + 1;
            both(&mut rigs, back);
            if needs < window {
                assert_eq!(written(&rigs[0]), written(&rigs[1]), "{kind:?}: caught up");
                for now in back + 1..first + 40 {
                    both(&mut rigs, now);
                }
            }
        }
    }
}

/// ★ G-GROUND-WAITS 21, on two shard kinds: A SECOND WAIT BEGINS ANEW (F8-16a, rule 4 with rule W; written after a control
/// showed that no gate held it). A crate and a walker with no suit fly over the edge of two patches at 30 m/s, 30 m over the
/// plain. The ground of both patches is out of the memory: the first one's is back 10 ticks behind the first tread there,
/// and the second one's 60 ticks. So each body waits, takes its steps up to the edge, and waits again. Required: when the
/// second ground is here each body is, bit for bit, where the same body over a ground that never left is. The ticks that it
/// is behind when its second wait begins are no ticks of that wait: the window (52 ticks here) bounds the wait alone.
///
/// PREDICTED: PASSES; where a second wait keeps what the first one said (the controls v40 and v46), it FAILS: the body takes
/// one step, and is 1.1 s of its flight behind for good.
///
/// **Example.** A crate falls out of a ship that crosses a planet, and the planet's computer reads the ground from a slow
/// disk, tile by tile. The crate falls on where it would be if the ground had been there.
#[test]
fn g_ground_waits_a_second_wait_begins_anew() {
    const SPEED: f64 = 30.0;
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [
            LooseRig::home_with(kind, super::loose::home_regions()),
            LooseRig::home_with(kind, super::loose::home_regions()),
        ];
        rigs[0].ball.coarse_over(COARSE_OVER_M);
        rigs[0].ball.goes_to_disk(2, 10);
        rigs[0].ball.goes_to_disk(1, 60);
        // (The edge of patch 1 stands at 60 degrees. Both bodies are three metres before it, and it is out of reach of
        // neither's footprint for longer than five steps.)
        let radius_m = HOME_LEVEL_M + 30.0;
        let (sin, cos) = (std::f64::consts::FRAC_PI_3 + 3.0 / radius_m).sin_cos();
        let (up, ahead) = (DVec3::new(cos, sin, 0.0), DVec3::new(sin, -cos, 0.0));
        for rig in &mut rigs {
            let_go(rig, debris(1), up * radius_m, ahead * SPEED, GRANT_TICK);
            seat_walker(rig, up * radius_m);
            let dot = walker(rig);
            dot.pose.vel = ahead * SPEED;
            dot.pose.universe_tick = UniverseTick(GRANT_TICK);
            dot.walker_mut().suit = None;
        }
        let both_of = |rig: &LooseRig| {
            let crate_ = rig.moving_pose(debris(1)).expect("the crate flies");
            [crate_, rig.rig.world.resource::<Dots>().0[&SESSION].pose]
        };
        for now in GRANT_TICK + 1..=GRANT_TICK + 60 {
            both(&mut rigs, now);
            let lived = both_of(&rigs[0]).map(|pose| pose.universe_tick.0 - GRANT_TICK);
            let up_to_the_edge = if now <= GRANT_TICK + 10 { 0..=0 } else { 2..=8 };
            let waits = lived.iter().all(|ticks| up_to_the_edge.contains(ticks));
            assert!(
                waits,
                "{kind:?}, tick {now}, the fixture: they lived {lived:?} ticks"
            );
        }
        for now in GRANT_TICK + 61..=GRANT_TICK + 80 {
            both(&mut rigs, now);
            let [is, must] = rigs.each_ref().map(both_of);
            assert_eq!(is, must, "{kind:?}, tick {now}: (the crate, the walker)");
        }
    }
}

/// ★ G-GROUND-WAITS 19 (F8-16b, rule 6; the gate of a control that no gate caught), on two shard kinds: THE NEWEST KEY IS THE
/// LAST ONE. A player stands on the plain, and the ground under them is on its way. They press the forward key in two ticks of
/// the wait, and the planet's computer loses its lease. Its own head and the player's come back in the next tick, and behind
/// them, in the same line, the word that the player let the key go. Required: the player stands where they stood.
///
/// The pause ended the wait, so without the rule that an input waits behind the ones that wait, the newest one acts at once and
/// the two older ones after it: the player runs for as long as nothing newer comes.
#[test]
fn g_ground_waits_an_input_waits_behind_the_ones_that_wait() {
    let on_the_plain = Over {
        stick: [0.0; 3],
        ..FALL
    };
    for kind in [system_kind(), planet_kind()] {
        let mut rig = three(kind, on_the_plain);
        let from = GRANT_TICK + 30;
        for now in GRANT_TICK + 1..=from {
            one(&mut rig, now);
        }
        let stood = records(&rig).walker;
        rig.ball.goes_to_disk(2, 5);
        for now in [from + 1, from + 2] {
            let _ = one_with(&mut rig, now, vec![presses(now)]);
        }
        pause(&mut rig, from + 2);
        resume(&mut rig, from + 2);
        let lets_go = input_msg_bits(from + 3, Fence(1), [0.0; 3], [0.0; 2], 0);
        let _ = one_with(&mut rig, from + 3, vec![lets_go]);
        for now in from + 4..=from + 60 {
            one(&mut rig, now);
        }
        assert_eq!(walker(&mut rig).walk_stick, Some([0.0; 3]), "{kind:?}");
        let is = records(&rig).walker;
        let moved_m = is
            .pos
            .delta_m(stood.pos, vd_core::pose::Tier::Fine)
            .length();
        assert!(moved_m < CONTACT_SLOP_M, "{kind:?}: {moved_m} m");
        assert_eq!(is.universe_tick, UniverseTick(from + 60), "it is stepped");
    }
}

/// ★ G-GROUND-WAITS 20 (F8-16b, rule 5; the gate of a control that no gate caught), on two shard kinds: A CRATE THAT LANDED
/// STILL LANDS WHILE ITS GROUND IS ON ITS WAY. A crate's batch lands in the home planet's realm, and the planet's computer loses
/// its lease for ten ticks. Behind its resume comes the word that gives the crate to the planet, and the ground under the crate
/// is back three ticks after that. Required: the crate waits at its record, and from the tick in which its ground is here it
/// is, bit for bit, where the same crate is over a ground that never left: it took all the ticks of its hand-over.
///
/// Without the rule the crate's second pass takes it for one that lived here before the pause, and the ticks before the resume
/// are lost to it: a crate that falls beside a player lands a quarter of a second behind them.
#[test]
fn g_ground_waits_a_crate_that_landed_in_a_pause_waits_and_takes_its_whole_way() {
    for kind in [system_kind(), planet_kind()] {
        let mut rigs = [(); 2].map(|()| LooseRig::home_with(kind, super::loose::home_regions()));
        rigs[0].ball.coarse_over(COARSE_OVER_M);
        let (lands, resumes, batch) = (GRANT_TICK + 1, GRANT_TICK + 12, TransferId(0xB1));
        let pose = StampedPose {
            vel: DVec3::new(3.0, -2.0, 0.0),
            ..StampedPose::at_rest(
                config().frame,
                DVec3::Y * (HOME_LEVEL_M + 30.0),
                UniverseTick(GRANT_TICK),
            )
        };
        for rig in &mut rigs {
            rig.deliver_batch(lands, batch, debris(1), pose);
            one(rig, lands + 1);
            pause(rig, lands + 1);
            for now in lands + 2..=resumes {
                one(rig, now);
            }
            realm_resumes(rig, resumes);
        }
        let seen = |rig: &LooseRig| rig.moving_pose(debris(1)).or(rig.still_pose(debris(1)));
        let landed = seen(&rigs[0]);
        rigs[0].ball.goes_to_disk(2, 3);
        for rig in &mut rigs {
            rig.promote(resumes + 1, batch);
        }
        for now in resumes + 1..=resumes + 300 {
            if now > resumes + 1 {
                both(&mut rigs, now);
            }
            let must = [landed, seen(&rigs[1])][usize::from(now > resumes + 3)];
            assert_eq!(seen(&rigs[0]), must, "{kind:?}, tick {now}");
        }
        let counted = rigs.each_ref().map(|rig| rig.stats().ground_waits);
        assert_eq!(counted, [3, 0], "{kind:?}");
    }
}

/// ★ G-CONTROLS, IN A SHIP WITH A GROUND OF ITS OWN (F8-16a, rule 4; ruling V4; ADDED after a control showed no red gate;
/// written before its run): A PILOT WHOSE FIRST STEP WAITS PUSHES NOTHING. A pilot who holds the stick ahead lands in a realm
/// with engines, 30 m over its own ground, and that ground is out of the memory for seven ticks.
/// 1. While the first step waits, and while the pilot flies on to their stand (as long as the old picture shows the copy at
///    the seam), the ship states no push.
/// 2. From the tick in which the pilot stands it states the full push, at each tick.
///
/// PREDICTED: PASSES.
///
/// **Example.** A pilot flies into a large ship with a garden on its deck. The garden's fine ground is read from the disk for
/// a moment. The ship starts when the pilot stands in it, and not while they hang at the door.
#[test]
fn g_controls_a_pilot_whose_first_step_waits_for_the_ships_own_ground_pushes_nothing() {
    use super::stick_life::{FULL_PUSH, pushed};
    let ship = crate::capability::profiles::ship().expect("a hull that pushes itself");
    let mut rig = LooseRig::home_with(NodeKind::Shard(ship), super::loose::home_regions());
    let engine = crate::stub::drive::OwnBody(Some(super::pilot::a_built_hull()));
    rig.rig.world.insert_resource(engine);
    rig.rig.world.resource_mut::<ParentRealmNode>().0 = Some(ANCESTOR);
    let (promote, needs) = (GRANT_TICK + 1, 7);
    rig.ball.coarse_over(COARSE_OVER_M);
    rig.ball.goes_to_disk(2, needs);
    let at = DVec3::Y * (HOME_LEVEL_M + 30.0);
    assert_eq!(Ball::patch(at.normalize()), 2);
    seat_walker(&mut rig, at);
    let dot = walker(&mut rig);
    dot.last_stick = Some((DVec3::NEG_Z, [0.0; 3]));
    dot.walker_mut().arrive(UniverseTick(promote));
    // (This rig runs at the game's fifty ticks a second.)
    let stands = needs + vd_wire::channels::copy_ticks(50) + 1;
    let is: Vec<_> = (0..stands + 5)
        .map(|k| pushed(&one_with(&mut rig, promote + k, vec![])))
        .collect();
    let must: Vec<_> = (0..stands + 5)
        .map(|k| (k >= stands).then_some(FULL_PUSH))
        .collect();
    assert_eq!((is, rig.stats().ground_waits), (must, needs));
}

/// ★ G-TREAD-SAYS, the copies that this shard does not step (F8-15d; rule W; written before its run). A walker who
/// arrived and waits for the promote names the ground under it at each tick; the copy of a walker who left names none.
///
/// PREDICTED before the build: FAILS at its first half.
#[test]
fn g_tread_says_an_arrival_names_its_ground_and_a_copy_that_left_names_none() {
    for arrives in [true, false] {
        let mut rig = LooseRig::home_with(system_kind(), super::loose::home_regions());
        let at = DVec3::Y * (HOME_LEVEL_M + 30.0);
        seat_walker(&mut rig, at);
        let dot = walker(&mut rig);
        dot.authority = Authority::Ghost {
            source_fence: Fence(1),
            since_tick: TickId(GRANT_TICK),
        };
        dot.walker_mut().catches_up = arrives;
        rig.ball.watch();
        for now in GRANT_TICK + 1..=GRANT_TICK + 5 {
            let _ = rig.tick(now);
            let trodden = rig.ball.take_trodden();
            assert_eq!(!trodden.is_empty(), arrives, "tick {now}");
            let far = trodden.iter().filter(|p| p.distance(at) > 1.0).count();
            assert_eq!(far, 0, "tick {now}");
        }
    }
}
