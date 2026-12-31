//! ★ LOOSE THINGS UNDER THE LAW (S1.8; ruling PH39; the step 1 plan's §3.45): the gates through the shard's own schedule
//! (the unit tests' `Rig`) at the game's tick, with the home planet's field, told turn, level and test ground planted (the
//! rest gates' fixtures, §3.23). Each fixture and each tolerance was written before the run.

use super::rest::{
    Ball, COARSE_BELOW_M, GAME_DT, HOME_DAY_S, HOME_LEVEL_M, HULL_HALF, Shared, floor_along,
    home_ambient, home_field, home_gm, home_turn, radial, spread,
};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{Place, RealmField, RealmLevel};
use crate::stub::loose::LooseLaw;
use crate::stub::stand::{Ground, GroundSource, Patch, PointFloor};
use crate::stub::told::{HeldRow, ToldPlacement};
use bevy_ecs::system::{Res, ResMut};
use std::sync::Arc;
use vd_core::law::CONTACT_SLOP_M;
use vd_core::pose::Tier;

/// The `n`-th piece of debris the gates let go.
pub(super) fn debris(n: u32) -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 7, n)
}

/// The universe tick of the rig's grant: the first books.
pub(super) const GRANT_TICK: u64 = 100;

/// The shard's own schedule on the home planet's realm: its field, its told turn (a fresh row each tick), its level and
/// the test ground of five patches at the level.
pub(super) struct LooseRig {
    pub(super) rig: Rig,
    pub(super) ball: Arc<Ball>,
    /// ★ PH52's G-DORMANT-COUNT (the step 1 plan's §3.83 item 11): a file whose rows each tick checks against the
    /// book's things at rest, at the end of the tick.
    pub(super) rows_of: Option<super::dormant::TestFile>,
}

/// The home planet's realm alone, in the root: the regions of [`LooseRig::home`].
pub(super) fn home_regions() -> RealmRegions {
    RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 2.0 * HOME_LEVEL_M),
    ])
}

/// ★ THE BOOT OF THE RIG'S REALM (ruling PH52; the step 1 plan's §3.83 item 11): the dwell T (0 disarmed), the realm's
/// own store (none: absent), the fence of its lease, the universe tick of the grant and whether the clock is synced at
/// the grant. Example: a planet's shard comes back at fence 2 at tick 176 on the file of the shard that died, and its
/// clock syncs one tick later.
pub(super) struct Boot {
    pub(super) dwell: u32,
    pub(super) store: Option<Box<dyn crate::io::Store + Send + Sync>>,
    pub(super) fence: Fence,
    pub(super) at: u64,
    pub(super) synced: bool,
}

impl Boot {
    /// The boot of every older loose gate: no dwell, no store, the lease at fence 1 at [`GRANT_TICK`], the clock
    /// synced.
    pub(super) fn plain() -> Boot {
        Boot {
            dwell: 0,
            store: None,
            fence: Fence(1),
            at: GRANT_TICK,
            synced: true,
        }
    }
}

impl LooseRig {
    fn home(kind: NodeKind) -> LooseRig {
        LooseRig::home_with(kind, home_regions())
    }

    /// The same realm with `regions` planted before its grant, so the stand's first statement reads them (F5's parked
    /// hulls: a hull planted after that statement waits at its berth for a change of its ground).
    pub(super) fn home_with(kind: NodeKind, regions: RealmRegions) -> LooseRig {
        LooseRig::booted(kind, regions, Boot::plain())
    }

    /// ★ The same realm booted by `boot` (PH52): its regions planted, its dwell, its store and its clock set before its
    /// grant. With [`Boot::plain`] it is the rig of every older loose gate, tick for tick.
    pub(super) fn booted(kind: NodeKind, regions: RealmRegions, boot: Boot) -> LooseRig {
        let mut rig = Rig::with_config_and_kind(
            StubConfig {
                tick_dt_s: GAME_DT,
                dormant_after_ticks: boot.dwell,
                ..config()
            },
            kind,
        );
        *rig.world.resource_mut::<RealmRegions>() = regions;
        let ball = Arc::new(Ball::default());
        rig.world.insert_resource(RealmField(Some(home_field())));
        rig.world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
        rig.world
            .insert_resource(GroundSource(Some(Box::new(Shared(Arc::clone(&ball))))));
        rig.world
            .insert_resource(crate::stub::exterior::RealmStore(boot.store));
        {
            let mut clock = rig.world.resource_mut::<ClockSample>();
            clock.universe_tick = UniverseTick(boot.at);
            clock.synced = boot.synced;
        }
        let mut loose = LooseRig {
            rig,
            ball,
            rows_of: None,
        };
        loose.tell(boot.at);
        grant_realm_for_at(&mut loose.rig, config().realm, boot.fence);
        loose
    }

    /// The parent's told row at `at`: the realm's own turn.
    fn tell(&mut self, at: u64) {
        self.rig.world.resource_mut::<ToldPlacement>().0 = Some(HeldRow {
            placement: FramePlacement {
                angular_velocity: home_turn(),
                ..FramePlacement::identity()
            },
            parent_fence: Fence(1),
            at: UniverseTick(at),
        });
    }

    /// One tick of the shard at universe tick `now`; everything it sent.
    pub(super) fn tick(&mut self, now: u64) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.tick_with(now, vec![])
    }

    /// A loose thing let go at rest at `at` (metres in the realm's own frame), stamped at `stamp`: held and settled.
    pub(super) fn let_go(&mut self, entity: EntityId, at: DVec3, stamp: u64) {
        let pose = StampedPose::at_rest(config().frame, at, UniverseTick(stamp));
        self.rig.world.resource_mut::<OwnedTransients>().0.insert(
            entity,
            Transient {
                pose,
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: pose.universe_tick,
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
    }

    /// The loose thing's pose in the book of moving things, if it is there.
    pub(super) fn moving_pose(&self, entity: EntityId) -> Option<StampedPose> {
        self.rig
            .world
            .resource::<OwnedTransients>()
            .0
            .get(&entity)
            .map(|t| t.pose)
    }

    /// The loose thing's pose in the book's second part (the things at rest), if it rests.
    pub(super) fn still_pose(&self, entity: EntityId) -> Option<StampedPose> {
        self.rig
            .world
            .resource::<OwnedTransients>()
            .still()
            .get(&entity)
            .map(|t| t.pose)
    }

    /// How many loose things move, and how many rest.
    pub(super) fn counts(&self) -> (usize, usize) {
        let owned = self.rig.world.resource::<OwnedTransients>();
        (owned.0.len(), owned.still().len())
    }

    /// The law's small book.
    fn law(&self) -> &LooseLaw {
        self.rig.world.resource::<LooseLaw>()
    }

    pub(super) fn stats(&self) -> &StubStats {
        self.rig.world.resource::<StubStats>()
    }

    /// The batch envelope that carries `pose` to this rig's realm, as a source shard's batch carries it (the envelope
    /// of `transient_batch_and_drop_flow_through_the_inbound_dispatch`).
    pub(super) fn deliver_batch(
        &mut self,
        now: u64,
        batch: TransferId,
        entity: EntityId,
        pose: StampedPose,
    ) {
        let env = TransferEnvelope {
            transfer_id: batch,
            universe_epoch: vd_core::EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(1),
            step_id: TRANSIENT_BATCH_STEP,
            class: DurabilityClass::Transient,
            payload: TransitionPayload::TransientBatch {
                from_realm: RealmId::System(8),
                to_realm: config().realm,
                src_realm_fence: Fence(1),
                dst_realm_fence: Fence(1),
                source_tick: vd_core::TickId(now - 1),
                items: vec![TransientItem {
                    entity,
                    pose,
                    state: vec![],
                }],
            },
        };
        let _ = self.tick_with(
            now,
            vec![wire_msg(
                NodeId(50),
                MsgClass::Saga,
                &InterShardFlow::Transfer(env),
            )],
        );
    }

    /// The orchestrator's promote at `now`: the batch's arrivals are promoted to held. ★ D10: the promote names the
    /// adopt id of the batch's waiting copies.
    pub(super) fn promote(&mut self, now: u64, batch: TransferId) {
        let promote = TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DROP_STEP,
            fence: Fence(1),
            adopt: waiting_id(self.rig.world.resource::<OwnedTransients>(), batch),
        };
        let _ = self.tick_with(
            now,
            vec![wire_msg(
                ORCH,
                MsgClass::Saga,
                &InterShardFlow::TransientPromote(promote),
            )],
        );
    }

    /// ★ D10: the orchestrator's promote at `now` that names the copy `adopt` of `batch` and the fence `fence` (a query
    /// names 0); what the tick sent to the orchestrator.
    fn promote_named(
        &mut self,
        now: u64,
        batch: TransferId,
        adopt: u64,
        fence: Fence,
    ) -> Vec<InterShardFlow> {
        let promote = TransientCopy {
            transfer: batch,
            step_id: TRANSIENT_DROP_STEP,
            fence,
            adopt,
        };
        let sent = self.tick_with(
            now,
            vec![wire_msg(
                ORCH,
                MsgClass::Saga,
                &InterShardFlow::TransientPromote(promote),
            )],
        );
        flows_to(&sent, ORCH)
    }

    /// ★ D10: the copy of `entity` from the part of the book that holds it: whether it rests, its tier, its stay and its
    /// anchor fence.
    fn copy_reading(&self, entity: EntityId) -> (bool, TransientStatus, TransferId, Fence) {
        let owned = self.rig.world.resource::<OwnedTransients>();
        let (at_rest, thing) = match owned.0.get(&entity) {
            Some(moving) => (false, moving),
            None => (true, owned.still().get(&entity).expect("the rig holds it")),
        };
        (at_rest, thing.status, thing.stay, thing.anchor_fence)
    }

    /// One tick of the shard at `now` with `inbound`; everything it sent. ★ With a file to check (PH52's
    /// G-DORMANT-COUNT), the file's rows are the book's things at rest at the end of the tick.
    pub(super) fn tick_with(
        &mut self,
        now: u64,
        inbound: Vec<Inbound>,
    ) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        {
            let mut clock = self.rig.world.resource_mut::<ClockSample>();
            clock.universe_tick = UniverseTick(now);
            clock.local_tick = TickId(now);
        }
        self.tell(now);
        let sent = self.rig.tick(inbound);
        self.ball.serve();
        if let Some(file) = &self.rows_of {
            super::dormant::assert_rows_are_the_book(file, &self.rig, now);
        }
        sent
    }
}

/// The motion of a pose, on the record's grids (a point body: no spin).
fn motion_of(pose: &StampedPose) -> AuthoredMotion {
    AuthoredMotion::new(pose.pos, pose.vel, pose.orient, DVec3::ZERO, Tier::Fine)
}

/// The known fall time from `h` metres over a floor of radius `r_f` at the latitude whose sine is `s`, from the pinned
/// words alone (§3.23's reading: the field's gradient over the fall, the turn's two terms and the level part).
fn known_fall_s(r_f: f64, h: f64, s: f64) -> f64 {
    let (gm, om, r0) = (home_gm(), std::f64::consts::TAU / HOME_DAY_S, HOME_LEVEL_M);
    let g0 = gm / (r_f * r_f) - om * om * r_f * (1.0 - s * s)
        + om * om * r0.powi(5) * 0.5 * (3.0 * s * s - 1.0) / r_f.powi(4);
    let gamma = 2.0 * gm / r_f.powi(3);
    (1.0 / (1.0 - gamma * h / g0)).acosh() / gamma.sqrt()
}

/// ★ THE LANDING TIME AS §3.1 READS IT: from the last state over the floor, one free step of the law with no contact, and
/// the crossing of `r_f` on the Hermite cubic, counted from the start of the thing's first step (the step that ends at
/// `first`).
fn landing_time_s(last_over: (u64, AuthoredMotion), r_f: f64, first: u64) -> f64 {
    let (last, m0) = last_over;
    let instants = (
        vd_core::kinematics::secs_since_epoch(last, 1.0 / GAME_DT),
        vd_core::kinematics::secs_since_epoch(last + 1, 1.0 / GAME_DT),
    );
    let m1 = crate::stub::drive::advance_driven_between(
        &m0,
        [0; 3],
        [0; 3],
        None,
        &home_ambient(),
        &Place::OPEN,
        instants,
        GAME_DT,
    );
    let ((ra, ua), (rb, ub)) = (radial(&m0), radial(&m1));
    assert!((ra > r_f) & (rb < r_f), "the free step crosses the floor");
    let hermite = |f: f64| {
        let (f2, f3) = (f * f, f * f * f);
        (2.0 * f3 - 3.0 * f2 + 1.0) * ra
            + (f3 - 2.0 * f2 + f) * GAME_DT * ua
            + (-2.0 * f3 + 3.0 * f2) * rb
            + (f3 - f2) * GAME_DT * ub
    };
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        let f = 0.5 * (lo + hi);
        if hermite(f) > r_f {
            lo = f;
        } else {
            hi = f;
        }
    }
    (last - (first - 1)) as f64 * GAME_DT + 0.5 * (lo + hi) * GAME_DT
}

/// ★ ONE FALL, through the shard's own schedule: a debris let go at rest `h_m` metres over the ground along `up`, stepped
/// until it touches its floor (or `limit` ticks). Returns the records of every tick (the tick, its record), the last state
/// over the floor and the landing tick.
struct Fall {
    records: Vec<(u64, vd_core::law::MotionRecord)>,
    last_over: Option<(u64, AuthoredMotion)>,
    landed: Option<u64>,
}

fn fall(rig: &mut LooseRig, entity: EntityId, up: DVec3, h_m: f64, limit: u64) -> Fall {
    let r_f = HOME_LEVEL_M;
    rig.let_go(entity, up * (r_f + h_m), GRANT_TICK);
    let mut out = Fall {
        records: Vec::new(),
        last_over: None,
        landed: None,
    };
    for now in GRANT_TICK + 1..=GRANT_TICK + limit {
        let _ = rig.tick(now);
        let pose = rig.moving_pose(entity).expect("it moves while it falls");
        let m = motion_of(&pose);
        out.records.push((now, m.motion_record(now)));
        if m.metres().length() <= r_f + CONTACT_SLOP_M {
            out.landed = Some(now);
            break;
        }
        out.last_over = Some((now, m));
    }
    out
}

/// ★ G-LOOSE-FALL (S1.8; the plan §3.45 gate 1, written before the run; the red run first) and its G-IDENTICAL (gate 6).
/// A debris at rest in the realm's own frame, 100 m over the level's sphere (the test ground there), at the equator and at
/// 45°; nothing pushes it. It falls by the law: the landing time read as §3.1 reads it lies within **1 µs** of the known
/// answer from the pinned words (4.496516 s and 4.495461 s; CORRECTED by §3.46: the plan's 4.496715 s and 4.495660 s
/// were the S1.1 spike's `G × mass`, before PH15). A star system's shard and a planet's shard give the same records, bit
/// for bit. Red: on today's code the debris does not fall (FAILED as expected, §3.46).
#[test]
fn g_loose_fall_a_debris_falls_by_the_known_answer_on_both_shard_kinds() {
    for lat_deg in [0.0_f64, 45.0] {
        let lat = lat_deg.to_radians();
        let up = DVec3::new(lat.cos(), 0.0, lat.sin());
        let mut runs = Vec::new();
        for kind in [system_kind(), planet_kind()] {
            let mut rig = LooseRig::home(kind);
            let entity = debris(1);
            let r_f = HOME_LEVEL_M;
            let start = motion_of(&StampedPose::at_rest(
                config().frame,
                up * (r_f + 100.0),
                UniverseTick(GRANT_TICK),
            ));
            let h = start.metres().length() - r_f;
            let known = known_fall_s(r_f, h, lat.sin());
            let run = fall(&mut rig, entity, up, 100.0, 2_000);
            let height = run
                .records
                .last()
                .map(|(_, r)| r.place().delta_m(LatticePos::ORIGIN, Tier::Fine).length() - r_f);
            println!(
                "G-LOOSE-FALL at {lat_deg}°: h {h:.6} m, the known answer {known:.9} s, after {} ticks {height:?} m over \
                 the floor",
                run.records.len()
            );
            let landed = run.landed.expect("the debris landed");
            let last_over = run.last_over.expect("a state over the floor");
            assert_eq!(landed, last_over.0 + 1);
            let fell = landing_time_s(last_over, r_f, GRANT_TICK + 1);
            let error_us = (fell - known) * 1.0e6;
            println!(
                "G-LOOSE-FALL at {lat_deg}°: the law {fell:.9} s, the known answer {known:.9} s, {error_us:+.4} µs"
            );
            assert!(error_us.abs() <= 1.0, "{error_us} µs at {lat_deg}°");
            runs.push(run.records);
        }
        assert_eq!(
            runs[0], runs[1],
            "the same records on both shard kinds at {lat_deg}°"
        );
    }
}

/// One tick of a run as the gates read it: the tick, whether the thing rests (the book's second part) and its record.
type Seen = (u64, bool, vd_core::law::MotionRecord);

/// ★ THE REST CLOCK READ TICK BY TICK (G-REST's own reading, §3.23): from the end of tick `from`, the thing's passing
/// steps in a row at each tick's end, until it rests (or `limit` ticks). The run of passing steps that rests it is found
/// off its count (a run that began at `from` is counted whole); each later count must be one more than the last, and it
/// must rest at the end of the N-th passing step in a row (N = 50 at 0.02 s). Returns the rest tick.
fn rest_by_clock(
    rig: &mut LooseRig,
    entity: EntityId,
    from: u64,
    limit: u64,
    seen: &mut Vec<Seen>,
) -> u64 {
    let need = u64::from(vd_core::law::rest_steps(GAME_DT));
    let mut first = rig
        .law()
        .slow_steps(&entity)
        .map(|count| from + 1 - u64::from(count));
    for now in from + 1..=from + limit {
        let _ = rig.tick(now);
        if let Some(pose) = rig.still_pose(entity) {
            seen.push((now, true, motion_of(&pose).motion_record(now)));
            let first = first.expect("it passed before it rested");
            assert_eq!(
                now - first + 1,
                need,
                "it rests at the end of its N-th passing step"
            );
            assert_eq!(rig.moving_pose(entity), None, "one thing, one place");
            return now;
        }
        let pose = rig.moving_pose(entity).expect("it moves until it rests");
        seen.push((now, false, motion_of(&pose).motion_record(now)));
        let count = rig.law().slow_steps(&entity).map_or(0, u64::from);
        first = match (first, count) {
            (_, 0) => None,
            (None, count) => {
                assert_eq!(count, 1, "tick {now}: a run of passing steps starts at one");
                Some(now)
            }
            (Some(first), count) => {
                assert_eq!(
                    count,
                    now - first + 1,
                    "tick {now}: the count rises by one a tick"
                );
                Some(first)
            }
        };
    }
    panic!("{entity} never rested")
}

/// The radius of a pose's place, m.
fn radius_of(pose: &StampedPose) -> f64 {
    pose.pos.delta_m(LatticePos::ORIGIN, Tier::Fine).length()
}

/// The `Empty` demands among everything a tick sent.
pub(super) fn empties(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> usize {
    demands(sent)
        .iter()
        .filter(|d| d.verb == DemandVerb::Empty)
        .count()
}

/// ★ ONE RUN OF G-LOOSE-REST (items 1, 2 and 5) on one shard kind: every tick's record, for G-IDENTICAL.
fn rest_run(kind: NodeKind) -> Vec<Seen> {
    let mut rig = LooseRig::home(kind);
    let entity = debris(1);
    let (up, r_f) = (DVec3::X, HOME_LEVEL_M);
    // ITEM 1: the fall from 200 m by the known answer, then the rest at the end of its 50th passing step.
    let start = motion_of(&StampedPose::at_rest(
        config().frame,
        up * (r_f + 200.0),
        UniverseTick(GRANT_TICK),
    ));
    let h = start.metres().length() - r_f;
    let known = known_fall_s(r_f, h, 0.0);
    let run = fall(&mut rig, entity, up, 200.0, 2_000);
    let landed = run.landed.expect("the debris landed");
    let last_over = run.last_over.expect("a state over the floor");
    assert_eq!(landed, last_over.0 + 1);
    let fell = landing_time_s(last_over, r_f, GRANT_TICK + 1);
    let error_us = (fell - known) * 1.0e6;
    println!(
        "G-LOOSE-REST item 1: from {h:.6} m the law {fell:.9} s, the known answer {known:.9} s, {error_us:+.4} µs"
    );
    assert!(error_us.abs() <= 1.0, "{error_us} µs");
    let mut seen: Vec<Seen> = run
        .records
        .iter()
        .map(|&(now, record)| (now, false, record))
        .collect();
    let rested = rest_by_clock(&mut rig, entity, landed, 500, &mut seen);
    let at_rest = rig.still_pose(entity).expect("it rests");
    println!(
        "G-LOOSE-REST item 1: landed at tick {landed}, rested at tick {rested}, {:+.6} mm off its floor",
        (radius_of(&at_rest) - r_f) * 1.0e3
    );
    assert_eq!(
        at_rest.vel,
        DVec3::ZERO,
        "its velocity on the record is nought"
    );
    assert_eq!(at_rest.universe_tick, UniverseTick(rested));
    assert!(
        (radius_of(&at_rest) - r_f).abs() <= CONTACT_SLOP_M,
        "on its floor"
    );
    // ITEM 2: 10 000 ticks more at rest.
    for now in rested + 1..=rested + 10_000 {
        let sent = rig.tick(now);
        assert_eq!(
            rig.still_pose(entity),
            Some(at_rest),
            "tick {now}: its record, bit for bit"
        );
        assert_eq!(
            rig.moving_pose(entity),
            None,
            "tick {now}: in the still part only"
        );
        assert_eq!(
            rig.law().stepped_last(),
            0,
            "tick {now}: the pass steps nothing"
        );
        assert_eq!(
            rig.stats().placement_book_miss,
            0,
            "tick {now}: no book miss"
        );
        assert_eq!(
            empties(&sent),
            0,
            "tick {now}: no Empty demand (it keeps its realm alive)"
        );
        seen.push((now, true, motion_of(&at_rest).motion_record(now)));
    }
    // ITEM 5: its patch drops 2 m at tick k: at the end of tick k it moves and the pass stepped it; it rests again.
    let k = rested + 10_001;
    assert_eq!(Ball::patch(up), 1);
    rig.ball.drop_patch(1, 2.0);
    let _ = rig.tick(k);
    assert_eq!(
        rig.still_pose(entity),
        None,
        "the wake took it out of the still part"
    );
    let woken = rig
        .moving_pose(entity)
        .expect("at the end of tick k it moves");
    assert_eq!(rig.law().stepped_last(), 1, "the pass stepped it at tick k");
    assert_eq!(woken.universe_tick, UniverseTick(k));
    seen.push((k, false, motion_of(&woken).motion_record(k)));
    let again = rest_by_clock(&mut rig, entity, k, 500, &mut seen);
    let at_rest = rig.still_pose(entity).expect("it rests again");
    let off_mm = (radius_of(&at_rest) - (r_f - 2.0)) * 1.0e3;
    println!(
        "G-LOOSE-REST item 5: woken at tick {k}, rested again at tick {again}, {off_mm:+.6} mm off its new floor"
    );
    assert_eq!(at_rest.vel, DVec3::ZERO);
    assert!(off_mm.abs() <= CONTACT_SLOP_M * 1.0e3, "on its new floor");
    // THE CONTROL (after the records): with the still part emptied by hand the realm reports itself empty within its
    // interest cadence, so item 2's check can see an `Empty`.
    rig.rig.world.resource_mut::<OwnedTransients>().1.clear();
    let reported = (again + 1..=again + 200).find(|&now| empties(&rig.tick(now)) > 0);
    println!("G-LOOSE-REST control: the emptied realm reports Empty at tick {reported:?}");
    assert_ne!(
        reported, None,
        "the control: an empty realm reports itself empty"
    );
    seen
}

/// ★ G-LOOSE-REST (S1.8; the plan §3.45 gate 2, G-REST items 1, 2 and 5; written before the run) and its G-IDENTICAL
/// (gate 6). A debris let go at rest 200 m over the equator's floor (patch 1), nothing pushing it.
/// 1. It lands by the known answer (**1 µs**) and rests at the end of its 50th passing step (exact); at rest its velocity
///    on the record is nought and it lies on its floor within the contact's slop (1 mm).
/// 2. 10 000 ticks more: its record is the same bit for bit, the pass steps 0 things, it is in the still part only, no
///    `placement_book_miss`, and no `Empty` demand (it keeps its realm alive). All exact. The control: the still part
///    emptied by hand, the realm reports `Empty`.
/// 3. Does not apply (nothing pushes a loose thing; recorded).
/// 5. Its patch drops 2 m at tick k: at the end of tick k it is in the moving map and the pass stepped it (exact); it
///    rests again after 50 passing steps (exact), within 1 mm of the new floor.
///
/// A star system's shard and a planet's shard give the same records, bit for bit (HR4).
#[test]
fn g_loose_rest_a_debris_lands_rests_is_not_stepped_at_rest_and_wakes_when_its_ground_drops() {
    let runs: Vec<Vec<Seen>> = [system_kind(), planet_kind()]
        .into_iter()
        .map(rest_run)
        .collect();
    assert_eq!(runs[0], runs[1], "the same records on both shard kinds");
}

/// ★ G-LOOSE-REST ITEM 4 (S1.8; the plan §3.45 gate 2; written before the run): the one rest test (`rests_at_end`, the
/// hull's and the loose thing's) on a loose thing on its floor, held: 976 562 nm/s along the ground passes and
/// 976 563 nm/s does not (exact); a frozen body never passes.
#[test]
fn g_loose_rest_item_4_the_shared_rest_test_reads_the_record_speed_exactly() {
    let ball = Arc::new(Ball::default());
    let ground = Shared(Arc::clone(&ball));
    let place = Place {
        floor: Some(Box::new(point_floor(&ground))),
        reach_m: 0.0,
    };
    let on_floor = |nm_s: f64| {
        AuthoredMotion::new(
            LatticePos::from_metres(DVec3::X * HOME_LEVEL_M, Tier::Fine),
            DVec3::Y * nm_s * 1.0e-9,
            DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        )
    };
    let t1 = vd_core::kinematics::secs_since_epoch(GRANT_TICK, 1.0 / GAME_DT);
    let rests = |state: &AuthoredMotion, frozen: bool| {
        crate::stub::drive::rests_at_end(state, None, frozen, &home_ambient(), &place, t1)
    };
    assert_eq!(
        on_floor(976_562.0).motion_record(0).velocity,
        [0, 976_562, 0]
    );
    assert_eq!(
        on_floor(976_563.0).motion_record(0).velocity,
        [0, 976_563, 0]
    );
    assert!(rests(&on_floor(976_562.0), false), "976 562 nm/s passes");
    assert!(!rests(&on_floor(976_563.0), false), "976 563 nm/s does not");
    assert!(!rests(&on_floor(0.0), true), "a frozen body never passes");
    assert!(
        rests(&on_floor(0.0), false),
        "the control: still and free, it passes"
    );
}

/// ★ G-LOOSE-SCALE, THE STRUCTURAL PART (S1.8; the plan §3.45 gate 3; written before the run). 600 and 2 400 debris let go
/// on the floor at spread places: at each tick the pass steps each moving thing once (its stepped count equals the count
/// of moving things); once they rest it steps 0 (exact).
#[test]
fn g_loose_scale_the_pass_steps_each_moving_thing_once_and_nothing_at_rest() {
    for n in [600_usize, 2_400] {
        let mut rig = LooseRig::home(system_kind());
        for (i, up) in spread(n).into_iter().enumerate() {
            rig.let_go(debris(i as u32), up * HOME_LEVEL_M, GRANT_TICK);
        }
        let mut now = GRANT_TICK;
        while rig.counts().0 > 0 {
            let moving = rig.counts().0;
            now += 1;
            let _ = rig.tick(now);
            assert_eq!(
                rig.law().stepped_last(),
                moving as u64,
                "{n} things, tick {now}"
            );
            assert!(now < GRANT_TICK + 200, "{n} things: every one rests");
        }
        println!("G-LOOSE-SCALE: {n} things rested at tick {now}");
        assert_eq!(rig.counts(), (0, n));
        for _ in 0..10 {
            now += 1;
            let _ = rig.tick(now);
            assert_eq!(
                rig.law().stepped_last(),
                0,
                "{n} things at rest, tick {now}"
            );
        }
    }
}

/// ★ TODAY'S CLOSED FORM (the deleted `readvance_transients`, as the last commit holds it): the timing's control.
fn closed_form_pass(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut owned: ResMut<OwnedTransients>,
) {
    let now = clock.universe_tick;
    for (entity, t) in owned.0.walk_motions() {
        if t.status.is_held() {
            let dt_s = now.0.saturating_sub(t.pose.universe_tick.0) as f64
                * config.tick_dt_s
                * config.time_multiplier;
            *t.pose = vd_core::kinematics::advance_continuity(
                vd_core::entity_kind::continuity_of(entity),
                *t.pose,
                DVec3::ZERO,
                dt_s,
                now,
            );
        }
    }
}

/// The median of a run's times, µs.
fn median_of(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// One timed run: 1 000 ticks from `from`, each tick's time over `run` alone (the outbox emptied outside the time).
fn timed(rig: &mut LooseRig, from: u64, run: impl FnMut(&mut Rig)) -> f64 {
    timed_for(rig, from, 1_000, run)
}

/// One timed run: `ticks` ticks from `from`, each tick's time over `run` alone (the outbox emptied outside the time).
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
pub(super) fn timed_for(
    rig: &mut LooseRig,
    from: u64,
    ticks: u64,
    mut run: impl FnMut(&mut Rig),
) -> f64 {
    let mut times = Vec::with_capacity(ticks as usize);
    for now in from..from + ticks {
        {
            let mut clock = rig.rig.world.resource_mut::<ClockSample>();
            clock.universe_tick = UniverseTick(now);
            clock.local_tick = TickId(now);
        }
        rig.tell(now);
        let start = std::time::Instant::now();
        run(&mut rig.rig);
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
        rig.rig.world.resource_mut::<OutboundBox>().0.clear();
    }
    median_of(times)
}

/// `n` debris let go at spread places `over_m` metres over the floor.
fn spread_rig(n: usize, over_m: f64) -> LooseRig {
    let mut rig = LooseRig::home(system_kind());
    for (i, up) in spread(n).into_iter().enumerate() {
        rig.let_go(debris(i as u32), up * (HOME_LEVEL_M + over_m), GRANT_TICK);
    }
    rig
}

/// ★ G-LOOSE-SCALE, THE TIMING PART (S1.8; the plan §3.45 gate 3: a reading for the owner, PH35; a release build on this
/// Mac). First five runs of 1 000 ticks of the shard's whole tick with no loose thing (the noise, stated first); then
/// 600 and 2 400 things at rest (the whole tick); then 600 and 2 400 falling things, 10 km up: the law's pass alone
/// against today's closed form on the same poses, per thing per tick.
///
/// CORRECTED after its first run (the step 1 plan §3.47): a thing at rest costs the LAW nothing, and the whole tick
/// still pays the interest fold, where each thing at rest is an observer at its place (an older walk). The first run read
/// 2 111 µs for 2 400 things at rest, an n² walk of the fold's memory; after that cure (ADDED) 252 µs. This rig holds no
/// child realm, and the fold visits each candidate child for each observer, so a realm with children pays more (NOT
/// MEASURED).
/// `cargo test --release -p vd-sim --lib g_loose_scale_timing -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_loose_scale_timing_the_whole_tick_with_things_at_rest_and_the_law_with_falling_things() {
    let whole = |rig: &mut Rig| rig.schedule.run(&mut rig.world);
    let mut medians = Vec::new();
    for _ in 0..5 {
        let mut rig = LooseRig::home(system_kind());
        medians.push(timed(&mut rig, GRANT_TICK + 1, whole));
    }
    let lo = medians.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = medians.iter().copied().fold(0.0_f64, f64::max);
    let (noise, base) = (hi - lo, median_of(medians.clone()));
    println!(
        "G-LOOSE-SCALE timing: no loose thing, the five medians {medians:.3?} µs; the noise {noise:.3} µs"
    );
    for n in [600_usize, 2_400] {
        let mut rig = spread_rig(n, 0.0);
        let mut now = GRANT_TICK;
        while rig.counts().0 > 0 {
            now += 1;
            let _ = rig.tick(now);
        }
        let at_rest = timed(&mut rig, now + 1, whole);
        println!(
            "G-LOOSE-SCALE timing: {n} things at rest, the whole tick {at_rest:.3} µs ({:+.3} µs over none; within the \
             noise: {})",
            at_rest - base,
            (at_rest - base).abs() <= noise
        );
    }
    for n in [600_usize, 2_400] {
        let mut readings = Vec::new();
        for pass in [true, false] {
            let mut rig = spread_rig(n, 10_000.0);
            let _ = rig.tick(GRANT_TICK + 1);
            let mut schedule = Schedule::default();
            if pass {
                schedule.add_systems(crate::stub::loose::step_loose_things);
            } else {
                schedule.add_systems(closed_form_pass);
            }
            readings.push(timed(&mut rig, GRANT_TICK + 2, |rig: &mut Rig| {
                schedule.run(&mut rig.world)
            }));
            assert_eq!(rig.counts(), (n, 0), "{n} things still fall");
        }
        println!(
            "G-LOOSE-SCALE timing: {n} falling things, the law's pass {:.3} µs ({:.4} µs a thing), today's closed form \
             {:.3} µs ({:.4} µs a thing)",
            readings[0],
            readings[0] / n as f64,
            readings[1],
            readings[1] / n as f64
        );
    }
}

/// ★ G-BURST c3 (D-PHYS-1 (pppp) and (qq); slice 2's part 2g; the step 1 plan's §3.75 item 6: a reading, not a gate):
/// the whole tick of the home planet's shard with no loose thing and with 10 000 at rest, and alone the two passes that
/// read each thing at rest: the containment's scan ((pppp)) and the fold of the areas of interest ((qq)). It times the
/// shard's own schedule, so the rig's check of the indexes is not in it. Three runs of 1 000 ticks each; the
/// median tick of each run, and the middle run is the reading. Predicted: about 1 ms more a tick, by S1.8's 0.105 µs a
/// thing.
///
/// ★ ADDED after the first reading, whose whole tick cost about 0.5 ms more than the two passes one by one: the two passes
/// in turn, as the tick runs them. A sum near the whole tick's says that no third pass reads the things at rest.
/// `cargo test --release -p vd-sim --lib g_burst_c -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_burst_c3_the_tick_with_ten_thousand_things_at_rest() {
    use bevy_ecs::schedule::IntoScheduleConfigs;
    let reading = |rig: &mut LooseRig, from: u64, schedule: Option<Schedule>| {
        let mut alone = schedule;
        let mut from = from;
        let mut runs: [f64; 3] = std::array::from_fn(|_| {
            let median = timed(rig, from, |rig: &mut Rig| match &mut alone {
                Some(pass) => pass.run(&mut rig.world),
                None => rig.schedule.run(&mut rig.world),
            });
            from += 1_000;
            median
        });
        runs.sort_by(f64::total_cmp);
        (runs[1], runs[2] - runs[0], from)
    };
    let mut none = LooseRig::home(system_kind());
    let (middle, spread, _) = reading(&mut none, GRANT_TICK + 1, None);
    println!(
        "G-BURST c3, no loose thing: the whole tick {middle:.2} µs (the spread {spread:.2} µs)"
    );
    let n = 10_000_usize;
    let mut rig = spread_rig(n, 0.0);
    let mut now = GRANT_TICK;
    while rig.counts().0 > 0 {
        now += 1;
        let _ = rig.tick(now);
    }
    assert_eq!(rig.counts(), (0, n), "each thing rests");
    let (mut scan, mut fold, mut both) = (
        Schedule::default(),
        Schedule::default(),
        Schedule::default(),
    );
    scan.add_systems(crate::stub::containment::evaluate_realm_boundaries);
    fold.add_systems(crate::stub::aoi::evaluate_realm_aoi);
    both.add_systems(
        (
            crate::stub::containment::evaluate_realm_boundaries,
            crate::stub::aoi::evaluate_realm_aoi,
        )
            .chain(),
    );
    let mut from = now + 1;
    for (part, schedule) in [
        ("the whole tick", None),
        ("the containment's scan alone", Some(scan)),
        ("the fold of the areas of interest alone", Some(fold)),
        ("the two passes in turn", Some(both)),
    ] {
        let (middle, spread, next) = reading(&mut rig, from, schedule);
        from = next;
        println!(
            "G-BURST c3, {n} things at rest: {part} {middle:.2} µs (the spread {spread:.2} µs)"
        );
    }
}

/// A parked hull of F5's gates: the rest gates' hull (12 m × 6 m × 40 m).
pub(super) fn parked_hull(k: usize) -> RealmId {
    RealmId::Ship(EntityId(2_000 + k as u128))
}

/// ★ THE HOME PLANET'S REALM WITH PARKED HULLS (F5; the step 1 plan's §3.81 item 8): `hulls` of the rest gates' hulls,
/// hull `k` berthed 5 m over its own floor 40 m beside the place `ups[k · n / hulls]`, and every hull at rest. The
/// realm indexes its own children, so each hull's band comes from its own size. The rig and the last tick it ran.
fn parked_hulls(ups: &[DVec3], hulls: usize, kind: NodeKind) -> (LooseRig, u64) {
    parked_hulls_booted(ups, hulls, kind, Boot::plain())
}

/// [`parked_hulls`] booted by `boot` (PH52's readings: a file and the dwell armed).
pub(super) fn parked_hulls_booted(
    ups: &[DVec3],
    hulls: usize,
    kind: NodeKind,
    boot: Boot,
) -> (LooseRig, u64) {
    let mut forest = vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 2.0 * HOME_LEVEL_M),
    ];
    for k in 0..hulls {
        let up = ups[k * ups.len() / hulls];
        let side = (up * HOME_LEVEL_M + up.cross(DVec3::Z).normalize() * 40.0).normalize();
        forest.push(region_box(
            parked_hull(k),
            Some(OWN_REALM),
            side * (floor_along(side) + 5.0),
            HULL_HALF,
        ));
    }
    // Each hull berthed in the realm's own axes, as the rest rig berths its hulls: the stand's first statement settles
    // the children with a berth's facing only (`parked_children`).
    let facings: BTreeMap<RealmId, DQuat> = (0..hulls)
        .map(|k| (parked_hull(k), DQuat::IDENTITY))
        .collect();
    let mut rig = LooseRig::booted(
        kind,
        RealmRegions::new(forest)
            .with_berthed_facings(facings)
            .with_own_realm(OWN_REALM),
        boot,
    );
    // Each hull's exterior lease, as the realm holds it for a hull it parks: the scan then keeps the hull's rows.
    for k in 0..hulls {
        rig.rig
            .world
            .resource_mut::<crate::stub::realm_head::ExteriorAuthority>()
            .0
            .insert(parked_hull(k), Fence(1));
    }
    let mut now = GRANT_TICK;
    loop {
        now += 1;
        let _ = rig.tick(now);
        let driven = rig.rig.world.resource::<MovingChildren>();
        if (driven.held().count() == hulls) & (0..hulls).all(|k| driven.rests(parked_hull(k))) {
            return (rig, now);
        }
        let first = parked_hull(0);
        let parked = rig
            .rig
            .world
            .resource::<RealmRegions>()
            .parked_at(first)
            .is_some();
        assert!(
            now < GRANT_TICK + 2_000,
            "every hull rests: {} held of {hulls}; the first one parked {parked}, in the law {}, moves {}, rests {}",
            driven.held().count(),
            driven.in_law(first),
            driven.moves(first),
            driven.rests(first)
        );
    }
}

/// F5's crates: one debris let go on the floor at each of `ups`, stamped at `last` (the rig's last tick), and ticks
/// until every one rests; the last tick run.
pub(super) fn rest_crates(rig: &mut LooseRig, ups: &[DVec3], last: u64) -> u64 {
    for (i, up) in ups.iter().enumerate() {
        rig.let_go(debris(i as u32), *up * HOME_LEVEL_M, last);
    }
    let mut now = last;
    while rig.counts().0 > 0 {
        now += 1;
        let _ = rig.tick(now);
        assert!(now < last + 500, "every crate rests");
    }
    assert_eq!(rig.counts(), (0, ups.len()), "each crate rests");
    now
}

/// Three timed runs of `ticks` ticks from `from` (the shard's whole schedule, or `alone`): the middle run's median, the
/// spread of the three medians, and the tick after the last run.
pub(super) fn three_runs(
    rig: &mut LooseRig,
    from: u64,
    ticks: u64,
    mut alone: Option<Schedule>,
) -> (f64, f64, u64) {
    let mut from = from;
    let mut runs: [f64; 3] = std::array::from_fn(|_| {
        let median = timed_for(rig, from, ticks, |rig: &mut Rig| match &mut alone {
            Some(pass) => pass.run(&mut rig.world),
            None => rig.schedule.run(&mut rig.world),
        });
        from += ticks;
        median
    });
    runs.sort_by(f64::total_cmp);
    (runs[1], runs[2] - runs[0], from)
}

/// ★ G-PARKED (F5; ruling PH51; the step 1 plan's §3.81 items 2 and 8: a reading, not a gate; its prediction written
/// there before the run). The home planet's shard with 10 000 crates at rest beside 0, 1, 10 and 100 parked hulls (the
/// rest gates' hull, each berthed 40 m beside a crate, its band from its own size); the hulls rest first, then the
/// crates. For each count: the whole tick, the containment's scan alone and the fold of the areas of interest alone;
/// three runs, the median tick of each, and the middle run is the reading; 1 000 ticks a run with 0 and 1 hull, 200
/// with 10 and 30 with 100. Asserted before the readings: the fold visits each hull at each tick. Predicted: a pair of
/// a hull and a thing at rest costs 0.1 to 0.6 µs, so 1 hull adds 1 to 6 ms to the tick, 10 hulls add 10 to 60 ms and
/// 100 hulls add 0.1 to 0.6 s; the scan alone does not change with the hulls. `cargo test --release -p vd-sim --lib
/// g_parked -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_parked_the_tick_with_ten_thousand_things_at_rest_beside_parked_hulls() {
    let n = 10_000_usize;
    let ups = spread(n);
    for (hulls, ticks) in [(0_usize, 1_000_u64), (1, 1_000), (10, 200), (100, 30)] {
        let (mut rig, last) = parked_hulls(&ups, hulls, system_kind());
        let now = rest_crates(&mut rig, &ups, last) + 1;
        let _ = rig.tick(now);
        let (visited, observers) = (
            rig.stats().aoi_candidates_visited,
            rig.stats().aoi_observers,
        );
        let band = rig
            .rig
            .world
            .resource::<RealmRegions>()
            .direct_child(OWN_REALM, parked_hull(0))
            .map(|r| (r.aoi.spin_up_r_m(), r.aoi.tear_down_r_m()));
        println!(
            "G-PARKED, {hulls} parked hulls: the fold visits {visited} children and reads {observers} observers; the \
             first hull's band (wake, release) {band:?} m"
        );
        assert_eq!(
            visited, hulls as u64,
            "the fold visits each parked hull at each tick"
        );
        let (mut scan, mut fold) = (Schedule::default(), Schedule::default());
        scan.add_systems(crate::stub::containment::evaluate_realm_boundaries);
        fold.add_systems(crate::stub::aoi::evaluate_realm_aoi);
        let mut from = now + 1;
        for (part, alone) in [
            ("the whole tick", None),
            ("the containment's scan alone", Some(scan)),
            ("the fold of the areas of interest alone", Some(fold)),
        ] {
            let (middle, spread, next) = three_runs(&mut rig, from, ticks, alone);
            from = next;
            println!(
                "G-PARKED, {n} things at rest and {hulls} parked hulls: {part} {middle:.2} µs (the spread {spread:.2} \
                 µs; {ticks} ticks a run)"
            );
        }
    }
}

/// The rows the containment holds for `entity`: its crossing state, its membership bits, its exterior scan.
pub(super) fn containment_rows(rig: &LooseRig, entity: EntityId) -> (bool, bool, bool) {
    let world = &rig.rig.world;
    (
        world
            .resource::<crate::stub::containment::CrossingProgress>()
            .0
            .contains_key(&entity),
        world
            .resource::<crate::stub::containment::ContainmentProgress>()
            .0
            .contains_key(&entity),
        world
            .resource::<crate::stub::containment::ExteriorScan>()
            .0
            .contains_key(&entity),
    )
}

/// ★ G-REST-ROWS (F5, Part A; ruling PH51; the step 1 plan's §3.81 items 3 and 7; written before its run), on both
/// shard kinds (HR4). One hull of the rest gates rests first; then crate A is let go on its floor, and crate B 2 km up.
/// While both move, the scan holds two rows of each (its crossing state and its membership bits). After the first scan
/// after crate A rests, and for 100 ticks more, it holds no row of crate A; crate B, which still falls, keeps both; the
/// hull keeps the rows that it had at its rest. Exact. Predicted: FAILS on today's code (crate A keeps its rows while
/// it rests), PASSES after Part A.
#[test]
fn g_rest_rows_a_thing_at_rest_keeps_no_row_of_the_containment() {
    for kind in [system_kind(), planet_kind()] {
        let (mut rig, mut now) = parked_hulls(&[DVec3::Y], 1, kind);
        let hull = EntityId(2_000);
        let hull_rows = containment_rows(&rig, hull);
        let (a, b) = (debris(1), debris(2));
        rig.let_go(a, DVec3::X * HOME_LEVEL_M, now);
        rig.let_go(
            b,
            DVec3::new(1.0, 1.0, 1.0).normalize() * (HOME_LEVEL_M + 2_000.0),
            now,
        );
        now += 1;
        let _ = rig.tick(now);
        assert_eq!(containment_rows(&rig, a), (true, true, false), "A moves");
        assert_eq!(containment_rows(&rig, b), (true, true, false), "B moves");
        while rig.still_pose(a).is_none() {
            now += 1;
            let _ = rig.tick(now);
            assert!(now < GRANT_TICK + 2_000, "A rests");
        }
        let rested = now;
        for _ in 0..=100 {
            now += 1;
            let _ = rig.tick(now);
            let rows = (
                containment_rows(&rig, a),
                containment_rows(&rig, b),
                containment_rows(&rig, hull),
            );
            println!(
                "G-REST-ROWS, {kind:?}: A rested at tick {rested}; at tick {now} the rows of A {:?}, of B {:?}, of the \
                 hull {:?} (at its rest {hull_rows:?})",
                rows.0, rows.1, rows.2
            );
            assert!(rig.moving_pose(b).is_some(), "B still falls");
            assert_eq!(rows.1, (true, true, false), "tick {now}: B keeps its rows");
            assert_eq!(rows.2, hull_rows, "tick {now}: the hull keeps its rows");
            assert_eq!(rows.0, (false, false, false), "tick {now}: no row of A");
        }
    }
}

/// The parent node of G-OCCUPIED's planet.
pub(super) const OCCUPIED_PARENT: NodeId = NodeId(55);

/// ★ G-OCCUPIED's rig: the up-lane fixture of [`parented_aoi_rig`] (a planet's shard under System 7's resolved head,
/// the cadence armed at 2 ticks) on the shard kind `kind`, holding nothing.
pub(super) fn parented_on(kind: NodeKind) -> Rig {
    let cfg = StubConfig {
        realm: OTHER_REALM,
        held_realms: StubConfig::single_realm(OTHER_REALM),
        frame: frame_of(OTHER_REALM),
        own_coord: child_coord_of(OWN_REALM, OTHER_REALM),
        realm_recheck_interval: 2,
        ..config()
    };
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    grant_realm_for(&mut rig, OTHER_REALM);
    plant_aoi(
        &mut rig,
        vec![
            region(ROOT_REALM, None, DVec3::ZERO, 1.0e9),
            region_framed(
                OTHER_REALM,
                Some(ROOT_REALM),
                DVec3::ZERO,
                100_000.0,
                frame_of(OTHER_REALM),
            ),
        ],
    );
    resolve_parent_head(
        &mut rig,
        StubConfig::root_coord(OWN_REALM).lowered(),
        OCCUPIED_PARENT,
    );
    rig
}

/// ★ G-OCCUPIED (F5, item 4; ruling PH51; the step 1 plan's §3.81 items 4 and 7; written before its run), on both shard
/// kinds (HR4). A planet's shard under its parent's resolved head holds one crate, and the crate rests (put to rest by
/// the book's own call: this rig has no ground). From local tick 1 to 40: no `Empty` report; the occupancy beat
/// (`ChildLive`) to the parent at tick 1 (the adopt edge) and at each tick of the cadence, and at no other tick; the
/// latch holds. Exact. Predicted: PASSES before and after item 4. Its control (the things at rest taken out of the
/// observers without item 4) must FAIL.
#[test]
fn g_occupied_a_realm_that_holds_only_things_at_rest_stays_occupied_and_beats() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = parented_on(kind);
        let cfg = rig.world.resource::<StubConfig>().clone();
        let crate_at_rest = debris(3);
        let pose = StampedPose::at_rest(cfg.frame, DVec3::new(500.0, 0.0, 0.0), UniverseTick(100));
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        owned.0.insert(
            crate_at_rest,
            Transient {
                pose,
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: pose.universe_tick,
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );
        owned.rest(crate_at_rest, first_ground([1]));
        let cadence = crate::stub::config::aoi_recheck_cadence(&cfg);
        for t in 1..=40_u64 {
            rig.set_local_tick(t);
            let sent = rig.tick(vec![]);
            let beats = child_live_bits(&sent)
                .iter()
                .filter(|(to, _)| *to == OCCUPIED_PARENT)
                .count();
            let due = (t == 1) | crate::directory::due_this_tick(cadence, t);
            assert_eq!(
                rig.world.resource::<OwnedTransients>().still().len(),
                1,
                "{kind:?}, tick {t}: the crate rests"
            );
            assert_eq!(empties(&sent), 0, "{kind:?}, tick {t}: no Empty report");
            assert_eq!(beats, usize::from(due), "{kind:?}, tick {t}: the beat");
            assert!(
                rig.world.resource::<crate::stub::aoi::WasOccupied>().0,
                "{kind:?}, tick {t}: the latch holds"
            );
        }
        println!(
            "G-OCCUPIED, {kind:?}: 40 ticks with one crate at rest, the beats at tick 1 and every {cadence} ticks"
        );
    }
}

/// ★ ONE RUN OF G-LOOSE-SEAM-GAP on one shard kind: run A (40 ticks in one realm) and run B (the record of tick 20 carried
/// by the batch, adopted at tick 21, promoted at tick 24, the gap stepped by the law); both records at tick 40.
fn seam_run(kind: NodeKind) -> (vd_core::law::MotionRecord, vd_core::law::MotionRecord) {
    let entity = debris(1);
    let up = DVec3::new(1.0, 1.0, 1.0).normalize();
    let (shipped, adopt, drop, end) = (
        GRANT_TICK + 20,
        GRANT_TICK + 21,
        GRANT_TICK + 24,
        GRANT_TICK + 40,
    );
    // Run A.
    let mut a = LooseRig::home(kind);
    a.let_go(entity, up * (HOME_LEVEL_M + 200.0), GRANT_TICK);
    for now in GRANT_TICK + 1..=end {
        let _ = a.tick(now);
    }
    let pose_a = a.moving_pose(entity).expect("it falls");
    assert_eq!(pose_a.universe_tick, UniverseTick(end));
    // Run B: the source.
    let mut source = LooseRig::home(kind);
    source.let_go(entity, up * (HOME_LEVEL_M + 200.0), GRANT_TICK);
    for now in GRANT_TICK + 1..=shipped {
        let _ = source.tick(now);
    }
    let carried = source.moving_pose(entity).expect("it falls");
    assert_eq!(carried.universe_tick, UniverseTick(shipped));
    // Run B: the destination adopts at tick 21 (an arrival: not stepped), promotes at tick 24 (the gap: 4 steps).
    let mut dest = LooseRig::home(kind);
    for now in GRANT_TICK + 1..adopt {
        let _ = dest.tick(now);
    }
    let batch = TransferId(0xB7);
    dest.deliver_batch(adopt, batch, entity, carried);
    assert_eq!(
        dest.moving_pose(entity),
        Some(carried),
        "an arrival is not stepped"
    );
    assert_eq!(dest.law().stepped_last(), 0);
    for now in adopt + 1..drop {
        let _ = dest.tick(now);
        assert_eq!(
            dest.moving_pose(entity),
            Some(carried),
            "tick {now}: an arrival waits"
        );
    }
    dest.promote(drop, batch);
    assert_eq!(
        dest.law().stepped_last(),
        drop - shipped,
        "the promote steps the whole gap"
    );
    assert_eq!(dest.stats().arrival_gap_ticks_max, drop - shipped);
    assert_eq!(dest.stats().arrival_gap_refused, 0);
    assert_eq!(dest.stats().arrival_ahead, 0);
    for now in drop + 1..=end {
        let _ = dest.tick(now);
    }
    let pose_b = dest.moving_pose(entity).expect("it falls");
    (
        motion_of(&pose_a).motion_record(end),
        motion_of(&pose_b).motion_record(end),
    )
}

/// ★ G-LOOSE-SEAM-GAP (S1.8; the plan §3.45 gate 4, PH-Q6 and PH16's G-SEAM; written before the run) and its G-IDENTICAL
/// (gate 6). A debris falls under the home planet's field. Run A steps it 40 ticks in one realm. Run B ships its record
/// of tick 20 as the batch carries it, adopts it at tick 21 (`Arriving`: not stepped), promotes it on the orchestrator's
/// drop at tick 24 and lets the law step the gap. At tick 40 the two records are equal, bit for bit (exact), on both
/// shard kinds, and equal across the kinds.
#[test]
fn g_loose_seam_gap_an_arrival_steps_its_whole_gap_by_the_law_with_no_seam() {
    let runs: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(seam_run)
        .collect();
    for (a, b) in &runs {
        assert_eq!(a, b, "the crossing adds no seam");
    }
    assert_eq!(runs[0], runs[1], "the same records on both shard kinds");
}

/// ★ G-LOOSE-SEAM-GAP, THE TWO EDGES (S1.8; the plan §3.45 gate 4; written before the run). A record older than the
/// ledger's window (52 ticks at 0.02 s) counts as one of the window's oldest tick: the promote takes 52 steps, and the
/// debris is, bit for bit, where a record of that tick brings it. (★ CORRECTED by F8-16a, §3.124 item 4: the gap was
/// refused and took one step, while the source had stepped the thing on.) A record stamped after the realm's tick takes no
/// step and counts `arrival_ahead` 1 (exact).
#[test]
fn g_loose_seam_gap_a_gap_past_the_window_takes_one_window_and_a_record_ahead_none() {
    let bound = u64::from(crate::stub::placement_window_ticks(&StubConfig {
        tick_dt_s: GAME_DT,
        ..config()
    }));
    assert_eq!(bound, 52);
    let entity = debris(1);
    let carried = StampedPose::at_rest(
        config().frame,
        DVec3::X * (HOME_LEVEL_M + 200.0),
        UniverseTick(GRANT_TICK),
    );
    // Past the window: the promote at the record's tick + 53, beside a record that is one tick younger.
    let batch = TransferId(0xB7);
    let drop = GRANT_TICK + bound + 1;
    let younger = StampedPose {
        universe_tick: UniverseTick(GRANT_TICK + 1),
        ..carried
    };
    let stepped = [(carried, 1), (younger, 0)].map(|(record, again)| {
        let mut rig = LooseRig::home(system_kind());
        rig.deliver_batch(GRANT_TICK + 1, batch, entity, record);
        rig.promote(drop, batch);
        assert_eq!(rig.stats().arrivals_placed_again, again);
        assert_eq!(rig.stats().arrival_gap_refused, 0);
        assert_eq!(rig.law().stepped_last(), bound, "one window of steps");
        rig.moving_pose(entity).expect("it moves")
    });
    assert_eq!(stepped[0].universe_tick, UniverseTick(drop));
    assert_eq!(
        stepped[0], stepped[1],
        "as a record of the window's oldest tick"
    );
    // Ahead: the record stamped one tick after the promote.
    let mut rig = LooseRig::home(system_kind());
    let drop = GRANT_TICK + 4;
    let ahead = StampedPose {
        universe_tick: UniverseTick(drop + 1),
        ..carried
    };
    rig.deliver_batch(GRANT_TICK + 1, batch, entity, ahead);
    rig.promote(drop, batch);
    assert_eq!(rig.stats().arrival_ahead, 1);
    assert_eq!(rig.law().stepped_last(), 0, "a record ahead takes no step");
    assert_eq!(rig.moving_pose(entity), Some(ahead));
    assert_eq!(rig.stats().arrival_gap_refused, 0);
}

/// One reading of G-STAY-STAMP: the tick, whether the crate rests (the book's second part), its stay and its record.
type StaySeen = (u64, bool, TransferId, vd_core::law::MotionRecord);

/// The crate's reading at `now`, from the part of the book that holds it.
fn stay_seen(rig: &LooseRig, entity: EntityId, now: u64) -> StaySeen {
    let owned = rig.rig.world.resource::<OwnedTransients>();
    let (at_rest, thing) = match owned.0.get(&entity) {
        Some(moving) => (false, moving),
        None => (true, owned.still().get(&entity).expect("the rig holds it")),
    };
    (
        now,
        at_rest,
        thing.stay,
        motion_of(&thing.pose).motion_record(now),
    )
}

/// ★ ONE RUN OF G-STAY-STAMP on one shard kind: a reading at each tick from the adopt to the second rest.
fn stay_stamp_run(kind: NodeKind) -> Vec<StaySeen> {
    use vd_wire::intershard::{GENESIS_STAY, transient_batch_id};
    let entity = debris(1);
    let up = DVec3::X;
    assert_eq!(Ball::patch(up), 1);
    let mut rig = LooseRig::home(kind);
    // The batch that brings the crate from System 8, its first hand-over there (the id a source mints from System 8,
    // its fence and the genesis stay).
    let batch = transient_batch_id(
        DirectoryKey::Entity(entity),
        RealmId::System(8),
        Fence(1),
        GENESIS_STAY,
    );
    let carried = StampedPose::at_rest(
        config().frame,
        up * (HOME_LEVEL_M + 2.0),
        UniverseTick(GRANT_TICK),
    );
    // ITEM 1: the adopt records the batch's id as the stay; the promote keeps it.
    rig.deliver_batch(GRANT_TICK + 1, batch, entity, carried);
    let arriving = rig.rig.world.resource::<OwnedTransients>().0[&entity];
    assert_eq!(
        arriving.status,
        TransientStatus::Arriving {
            batch,
            adopt: rig_adopt(1)
        }
    );
    assert_eq!(arriving.stay, batch, "the adopt records the batch's id");
    let mut seen = vec![stay_seen(&rig, entity, GRANT_TICK + 1)];
    rig.promote(GRANT_TICK + 2, batch);
    let held = rig.rig.world.resource::<OwnedTransients>().0[&entity];
    assert_eq!(held.status, TransientStatus::Held { outbound: None });
    assert_eq!(held.stay, batch, "the promote keeps the stay");
    seen.push(stay_seen(&rig, entity, GRANT_TICK + 2));
    // ITEM 2: it falls 2 m, lands and rests.
    let mut now = GRANT_TICK + 2;
    while !seen.last().expect("a reading").1 {
        now += 1;
        assert!(now < GRANT_TICK + 2_000, "it rests");
        let _ = rig.tick(now);
        seen.push(stay_seen(&rig, entity, now));
    }
    let rested = now;
    // ITEM 3: its patch drops 2 m: the wake moves it back to the moving map; it rests again.
    rig.ball.drop_patch(1, 2.0);
    now += 1;
    let _ = rig.tick(now);
    seen.push(stay_seen(&rig, entity, now));
    assert!(!seen.last().expect("a reading").1, "the wake moved it");
    while !seen.last().expect("a reading").1 {
        now += 1;
        assert!(now < rested + 2_000, "it rests again");
        let _ = rig.tick(now);
        seen.push(stay_seen(&rig, entity, now));
    }
    println!(
        "G-STAY-STAMP: adopted at tick {}, rested at tick {rested}, woken at tick {}, rested again at tick {now}; {} \
         readings",
        GRANT_TICK + 1,
        rested + 1,
        seen.len()
    );
    for (at, _, stay, _) in &seen {
        assert_eq!(*stay, batch, "tick {at}: the stay is the batch's id");
    }
    seen
}

/// ★ G-STAY-STAMP (D-PHYS-1 (jjj)'s cure; ruling PH46; the step 1 plan's §3.56, written before the run) and its
/// G-IDENTICAL. A crate crosses into the home planet's realm in batch B (the id System 8's first hand-over of it takes),
/// 2 m over the equator's floor (patch 1):
/// 1. Its arriving copy records B as its stay (the adopt), and its held copy after the promote keeps B.
/// 2. It falls, lands and rests: at rest (the book's second part) it keeps B.
/// 3. Its patch drops 2 m: the wake moves it back to the moving map with B; it rests again with B.
///
/// All exact. A star system's shard and a planet's shard give the same readings at each tick, bit for bit (HR4).
#[test]
fn g_stay_stamp_a_crossing_thing_keeps_its_stay_through_rest_and_wake_on_both_shard_kinds() {
    let runs: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(stay_stamp_run)
        .collect();
    assert_eq!(runs[0], runs[1], "the same readings on both shard kinds");
}

/// ★ THE RECORD'S GRIDS ON A COASTING BODY (ADDED at S1.8's run, after p3's FAILED reading; the step 1 plan §3.47).
/// The law's one step (`advance_driven_between`: a hull's step since S1.4, a loose thing's since S1.8) takes the record of
/// (4, 5, 6) m at (20, 0, −8) m/s in open space through 31 steps of 0.05 s. A hull's facts and a loose thing's (none)
/// give the same record, bit for bit: the cell (35 840, 5 120, −6 554) and the offset (0, 0, 397) µm. That is the line
/// written onto the record's grids at each step: 35 m and 5 m exactly (whole cells), and −6.399993625 m, 6.375 µm over
/// the true line's −6.4 m. So the drift is the grid's (ruling PH-Q4), older than S1.8.
#[test]
fn a_coasting_hull_and_a_loose_thing_drift_alike_on_the_records_grids() {
    use crate::stub::drive::{Ambient, BodyFacts, advance_driven_between};
    let open = Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    };
    let place = Place {
        floor: None,
        reach_m: 0.0,
    };
    let hull = BodyFacts {
        mass_kg: 1.2e5,
        cross_section_m2: 300.0,
        drag_coefficient: 0.8,
    };
    let start = AuthoredMotion::new(
        vd_core::pose::LatticePos::at(vd_core::glam::I64Vec3::ZERO, DVec3::new(4.0, 5.0, 6.0)),
        DVec3::new(20.0, 0.0, -8.0),
        vd_core::glam::DQuat::IDENTITY,
        DVec3::ZERO,
        Tier::Fine,
    );
    let coast = |facts: Option<&BodyFacts>| {
        (0..31_u32).fold(start, |m, i| {
            let t0 = f64::from(i) * 0.05;
            advance_driven_between(
                &m,
                [0; 3],
                [0; 3],
                facts,
                &open,
                &place,
                (t0, t0 + 0.05),
                0.05,
            )
        })
    };
    let (as_hull, as_debris) = (coast(Some(&hull)), coast(None));
    assert_eq!(as_hull.motion_record(31), as_debris.motion_record(31));
    let record = as_hull.motion_record(31);
    assert_eq!(record.cell, [35_840, 5_120, -6_554]);
    assert_eq!(record.offset, [0, 0, 397]);
    let off_line = as_hull.metres() - DVec3::new(35.0, 5.0, -6.4);
    println!(
        "the record's grids: a coasting hull and a loose thing {:.3} µm off the true line after 31 steps",
        off_line.length() * 1.0e6
    );
}

/// ★ ADDED (S1.8; HR5's arms): a loose thing in another frame this shard hosts moves in open space — no pull, no turn
/// and no floor (the walker's rule): a debris at (3, 0, 0) m with (10, 0, 0) m/s lies one tick later at the closed
/// form's (3.2, 0, 0) m on the record's grid, with its speed, exactly. CORRECTED at the first run (the step 1 plan's
/// §3.47): the test first asked for 3.2 m itself and FAILED with 3.19999975 m. A record's place is a cell of 2⁻¹⁰ m and
/// whole micrometres in it, so 3.2 m reads 3 276 cells and 781 µm (the 0.25 µm left over is rounded off).
#[test]
fn a_loose_thing_in_another_frame_moves_in_open_space() {
    let mut rig = LooseRig::home(system_kind());
    let entity = debris(1);
    let pose = StampedPose {
        vel: DVec3::new(10.0, 0.0, 0.0),
        ..StampedPose::at_rest(
            foreign_frame(),
            DVec3::new(3.0, 0.0, 0.0),
            UniverseTick(GRANT_TICK),
        )
    };
    rig.rig.world.resource_mut::<OwnedTransients>().0.insert(
        entity,
        Transient {
            pose,
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: pose.universe_tick,
            prev_offset: pose.pos,
            stay: vd_wire::intershard::GENESIS_STAY,
        },
    );
    let _ = rig.tick(GRANT_TICK + 1);
    let moved = rig.moving_pose(entity).expect("it moves");
    let closed = motion_of(&StampedPose::at_rest(
        foreign_frame(),
        DVec3::new(3.2, 0.0, 0.0),
        UniverseTick(0),
    ));
    assert_eq!(
        moved.pos,
        closed.place(),
        "the closed form on the record's grid"
    );
    assert_eq!(total_m(&moved.pos), DVec3::new(3.199_999_75, 0.0, 0.0));
    assert_eq!(moved.vel, DVec3::new(10.0, 0.0, 0.0));
    assert_eq!(moved.universe_tick, UniverseTick(GRANT_TICK + 1));
}

/// A point's floor on `ground`.
fn point_floor(ground: &dyn Ground) -> PointFloor<'_> {
    PointFloor {
        ground,
        comes: std::cell::Cell::default(),
    }
}

/// A ground that holds no tile anywhere yet: it answers no radius.
struct NoTile;

impl Ground for NoTile {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, _: DVec3) -> Option<f64> {
        None
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        Vec::new()
    }
    fn final_at(&self, _: DVec3) -> bool {
        false
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// ★ ADDED (S1.8; HR5's arms): the point floor answers the ground's radius and grip under a thing's centre, nothing at
/// the realm's very centre, and nothing where the ground holds no tile.
#[test]
fn the_point_floor_reads_the_ground_under_the_centre_once() {
    use vd_core::law::{ContactFloor, FloorAt};
    let ball = Shared(Arc::new(Ball::default()));
    let floor = point_floor(&ball);
    assert_eq!(
        floor.floor_at(DVec3::X * (HOME_LEVEL_M + 5.0)),
        Some(FloorAt {
            floor_m: HOME_LEVEL_M,
            ground_m: HOME_LEVEL_M,
            mu: vd_core::law::BYERLEE_FRICTION_LOW_STRESS,
        })
    );
    assert_eq!(floor.floor_at(DVec3::ZERO), None, "the realm's very centre");
    assert_eq!(
        point_floor(&NoTile).floor_at(DVec3::X * HOME_LEVEL_M),
        None,
        "no tile, no floor"
    );
}

/// ★ ADDED (S1.8; HR5's arms): the still part — a rest, a rest that replaces, a removal from a shared patch and from
/// the last, a wake over a patch with things and one without, and the self-fence's clear.
#[test]
fn the_still_part_keeps_its_patch_lookup_whole() {
    let thing = |x: f64| Transient {
        pose: StampedPose::at_rest(config().frame, DVec3::new(x, 0.0, 0.0), UniverseTick(1)),
        anchor_fence: Fence(1),
        status: TransientStatus::Held { outbound: None },
        prev_at: UniverseTick(0),
        prev_offset: LatticePos::ORIGIN,
        stay: vd_wire::intershard::GENESIS_STAY,
    };
    let mut still = StillThings::default();
    let second = |id: u64| Patch { id, word: 2 };
    assert_eq!((still.len(), still.is_empty()), (0, true));
    still.rest(debris(1), thing(1.0), first_ground([1, 2]));
    still.rest(debris(2), thing(2.0), first_ground([2]));
    still.rest(debris(1), thing(3.0), first_ground([1]));
    assert_eq!((still.len(), still.is_empty()), (2, false));
    assert_eq!(
        still.get(&debris(1)),
        Some(&thing(3.0)),
        "the second rest replaces the first"
    );
    assert_eq!(still.patches_of(&debris(1)), Some(&first_ground([1])[..]));
    assert_eq!(still.patches_of(&debris(3)), None);
    let order: Vec<EntityId> = still.walk_at_rest().map(|(e, _)| *e).collect();
    assert_eq!(order, vec![debris(1), debris(2)]);
    assert_eq!(
        still.wake_over(&[second(9)]).len(),
        0,
        "nothing rests over patch 9"
    );
    assert_eq!(
        still.wake_over(&first_ground([1, 2])).len(),
        0,
        "the ground that they rest on came back"
    );
    assert_eq!(still.remove(&debris(3)), None, "it never rested here");
    still.rest(debris(3), thing(4.0), first_ground([2, 2]));
    assert_eq!(
        still.remove(&debris(3)),
        Some(thing(4.0)),
        "out of a shared patch"
    );
    assert_eq!(still.patches_of(&debris(2)), Some(&first_ground([2])[..]));
    assert_eq!(
        still.wake_over(&[second(2), second(1), second(2)]),
        vec![(debris(1), thing(3.0)), (debris(2), thing(2.0))],
        "each once, in order"
    );
    assert_eq!(
        still.wake_over(&[second(1), second(2)]).len(),
        0,
        "the patches emptied with them"
    );
    still.rest(debris(4), thing(5.0), vec![]);
    still.clear();
    assert_eq!((still.len(), still.patches_of(&debris(4))), (0, None));
}

/// The story of one crate over a coarser ground `coarse_over_m` over the fine one: when it came to rest, how long it
/// needed after the ground was made again, and where it rested each time.
fn rests_through(
    kind: NodeKind,
    coarse_over_m: f64,
) -> (u64, u64, Option<StampedPose>, StampedPose) {
    let mut rig = LooseRig::home(kind);
    rig.ball.coarse_over(coarse_over_m);
    rig.let_go(debris(1), DVec3::X * (HOME_LEVEL_M + 0.5), GRANT_TICK);
    let rested = rest_from(&mut rig, debris(1), GRANT_TICK);
    let place = rig.still_pose(debris(1));
    let rests_on = |rig: &LooseRig, what: &str, now: u64| {
        assert_eq!(
            rig.still_pose(debris(1)),
            place,
            "{kind:?}, tick {now}: {what}"
        );
    };
    rig.ball.leaves(1);
    for now in rested + 1..=rested + 100 {
        let _ = rig.tick(now);
        rests_on(&rig, "its ground left the memory", now);
    }
    rig.ball.comes_back(1);
    for now in rested + 101..=rested + 200 {
        let _ = rig.tick(now);
        rests_on(&rig, "its ground came back", now);
    }
    rig.ball.drop_patch(1, 2.0);
    let _ = rig.tick(rested + 201);
    assert_eq!(rig.counts(), (1, 0), "{kind:?}: another ground wakes it");
    let again = rest_from(&mut rig, debris(1), rested + 201);
    let still = rig.rig.world.resource::<OwnedTransients>().still();
    let there = still.patches_of(&debris(1)).map(<[Patch]>::to_vec);
    assert_eq!(there, Some(vec![rig.ball.stated(1)]));
    let pose = rig.still_pose(debris(1)).expect("at rest");
    let (r, _) = radial(&motion_of(&pose));
    let floor = HOME_LEVEL_M - 2.0;
    assert!(
        (r - floor).abs() <= CONTACT_SLOP_M,
        "{kind:?}: {}",
        r - floor
    );
    (rested, again, place, pose)
}

/// ★ G-GROUND-LEAVES, the realm's half (F8-15d; ruling PH83; the step 1 plan's §3.122; written before its run), on both
/// shard kinds, with a coarser ground 5 m under the fine one and with one 300 m over it. A crate rests on the home
/// planet's plain.
///
/// 1. The plain's fine ground leaves the shard's memory: the coarser ground answers, and nobody says that a ground
///    changed. For 100 ticks the crate rests where it rested, bit for bit.
/// 2. The fine ground comes back with the word that it had. For 100 ticks more the crate rests there, bit for bit.
/// 3. The ground is made again 2 m lower. The crate wakes in that tick, falls, and comes to rest on the new plain with
///    the new word, 2 m lower within the contact's slop.
///
/// Example: the last walker flies away from a landing field with a hundred crates, and comes back an hour later. No
/// crate moves, and none is stepped.
#[test]
fn g_ground_leaves_a_crate_rests_while_its_ground_is_out_of_the_memory() {
    for coarse_over_m in [-COARSE_BELOW_M, 300.0] {
        let runs = [system_kind(), planet_kind()].map(|kind| rests_through(kind, coarse_over_m));
        assert_eq!(runs[0], runs[1], "G-IDENTICAL");
    }
    // (Each coarser ground stands farther from the plain than the contact would let pass.)
    const { assert!(COARSE_BELOW_M > 1_000.0 * CONTACT_SLOP_M) };
}

/// ★ G-TREAD-SAYS, a loose thing (F8-15d; written before its run): the law's step of a falling crate says where it
/// reads its floor, at each step within a metre of the crate, or of the place where the crate is one second later; the
/// pass of a tick with the crate at rest says nothing.
#[test]
fn g_tread_says_a_falling_crate_names_the_ground_under_it_and_one_at_rest_does_not() {
    let mut rig = LooseRig::home(system_kind());
    rig.ball.watch();
    rig.let_go(debris(1), DVec3::X * (HOME_LEVEL_M + 0.5), GRANT_TICK);
    let held = |rig: &LooseRig| {
        let at = rig.moving_pose(debris(1)).or(rig.still_pose(debris(1)));
        motion_of(&at.expect("the rig holds it"))
    };
    let mut was = held(&rig);
    let mut now = GRANT_TICK;
    while rig.still_pose(debris(1)).is_none() {
        now += 1;
        let _ = rig.tick(now);
        let is = held(&rig);
        let trodden = rig.ball.take_trodden();
        assert!(!trodden.is_empty(), "tick {now}");
        let far = super::rest::trodden_elsewhere(&trodden, &was, &is);
        assert_eq!(far, 0, "tick {now}");
        was = is;
    }
    let _ = rig.tick(now + 1);
    assert_eq!(rig.ball.take_trodden(), Vec::new(), "at rest");
}

/// ★ D10: ticks of the shard from `now` until `entity` rests (the book's second part holds it); the tick of its rest.
pub(super) fn rest_from(rig: &mut LooseRig, entity: EntityId, mut now: u64) -> u64 {
    let start = now;
    while rig.still_pose(entity).is_none() {
        now += 1;
        assert!(now < start + 2_000, "it rests");
        let _ = rig.tick(now);
    }
    now
}

/// One reading of G-EXIT-1 and G-EXIT-2 at the destination: the promote's id, whether the row of the promote's step was
/// kept, the crate's copy (whether it rests, its tier, its stay, its anchor fence) and what the tick sent to the
/// orchestrator.
type ExitSeen = (
    u64,
    bool,
    (bool, TransientStatus, TransferId, Fence),
    Vec<InterShardFlow>,
);

/// Four promotes of the hand-over `batch`, each at its own tick with the fence 7: the query (id 0) and the copy's id
/// `adopt`, each with the row of the promote's step and then without any row (the rows dropped just before).
fn four_promotes(
    rig: &mut LooseRig,
    now: &mut u64,
    entity: EntityId,
    batch: TransferId,
    adopt: u64,
) -> Vec<ExitSeen> {
    let mut seen = Vec::new();
    for (id, row) in [(0, true), (adopt, true), (0, false), (adopt, false)] {
        if !row {
            rig.rig.world.insert_resource(AppliedSteps::default());
        }
        *now += 1;
        let flows = rig.promote_named(*now, batch, id, Fence(7));
        seen.push((id, row, rig.copy_reading(entity), flows));
    }
    seen
}

/// ★ ONE RUN OF G-EXIT-1 AND G-EXIT-2 AT THE DESTINATION on one shard kind: the crate's hand-over B from System 8 into
/// the home planet's realm, 2 m over the equator's floor; the promote of (B, a) acts and its proof is lost (the run
/// drops it); then four promotes while the crate falls, and four again at rest.
fn exit_run(kind: NodeKind) -> (u64, TransferId, Vec<ExitSeen>) {
    use vd_wire::intershard::{GENESIS_STAY, transient_batch_id};
    let entity = debris(1);
    let mut rig = LooseRig::home(kind);
    let batch = transient_batch_id(
        DirectoryKey::Entity(entity),
        RealmId::System(8),
        Fence(1),
        GENESIS_STAY,
    );
    let carried = StampedPose::at_rest(
        config().frame,
        DVec3::X * (HOME_LEVEL_M + 2.0),
        UniverseTick(GRANT_TICK),
    );
    rig.deliver_batch(GRANT_TICK + 1, batch, entity, carried);
    let adopt = waiting_id(rig.rig.world.resource::<OwnedTransients>(), batch);
    let _ = rig.promote_named(GRANT_TICK + 2, batch, adopt, Fence(1));
    let mut now = GRANT_TICK + 2;
    let mut seen = four_promotes(&mut rig, &mut now, entity, batch, adopt);
    now = rest_from(&mut rig, entity, now);
    seen.extend(four_promotes(&mut rig, &mut now, entity, batch, adopt));
    (adopt, batch, seen)
}

/// ★ G-EXIT-1 AND G-EXIT-2, THE DESTINATION'S PART (D10's promote exit; ruling PH48; the step 1 plan's §3.62 item 12,
/// cases 1 and 2; written before the run), and their G-IDENTICAL. The home planet's realm promoted the crate from
/// System 8 in hand-over B (its copy's id a, its anchor fence 1), and the proof was lost. A promote comes again: the
/// query of an orchestrator built again (id 0, case 1) or the promote of a again (case 2), each while the crate falls
/// and again at rest, each with the row of the promote's step and without it, each with the fence 7. Required, all
/// exact: each proof is (its id, "promoted"), and the crate's copy does not change (held, its stay B, its anchor fence
/// 1); four readings while it falls and four at rest. A star system's shard and a planet's shard give the same readings,
/// bit for bit (HR4).
///
/// Predicted with the arms and today's rules: PASS (each promote proves "promoted", and no `Arriving` copy is there to
/// change). A gate that the rules must keep.
#[test]
fn g_exit_1_and_2_a_promote_that_comes_again_proves_the_held_copy_on_both_shard_kinds() {
    let runs: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(exit_run)
        .collect();
    let (adopt, batch, _) = runs[0].clone();
    let held = TransientStatus::Held { outbound: None };
    let required: Vec<ExitSeen> = [false, true]
        .into_iter()
        .flat_map(|at_rest| {
            [(0, true), (adopt, true), (0, false), (adopt, false)].map(|(id, row)| {
                (
                    id,
                    row,
                    (at_rest, held, batch, Fence(1)),
                    vec![InterShardFlow::TransferAck(TransferAck::PromoteProof {
                        transfer_id: batch,
                        step_id: TRANSIENT_DROP_STEP,
                        adopt: id,
                        outcome: CopyOutcome::Promoted,
                    })],
                )
            })
        })
        .collect();
    assert_eq!(runs[0].2, required, "the star system's shard");
    assert_eq!(runs[0], runs[1], "the same readings on both shard kinds");
}

/// ★ ONE RUN OF G-INDEX-DEST on one shard kind (the steps of the gate below).
fn index_run(kind: NodeKind) {
    index_run_on(&mut LooseRig::home(kind));
}

/// ★ The steps of G-INDEX-DEST on the rig `rig` (PH52's G-DORMANT-COUNT runs them on a rig with a store).
pub(super) fn index_run_on(rig: &mut LooseRig) {
    use vd_wire::intershard::{GENESIS_STAY, transient_batch_id};
    let from_system_8 = |n: u32| {
        transient_batch_id(
            DirectoryKey::Entity(debris(n)),
            RealmId::System(8),
            Fence(1),
            GENESIS_STAY,
        )
    };
    let over = |up: DVec3, stamp: u64| {
        StampedPose::at_rest(
            config().frame,
            up * (HOME_LEVEL_M + 2.0),
            UniverseTick(stamp),
        )
    };
    let check = |rig: &LooseRig, step: &str, stay: TransferId, holders: Vec<EntityId>| {
        let owned = rig.rig.world.resource::<OwnedTransients>();
        assert_eq!(
            (
                owned.indexes_are_exact(),
                owned.with_stay(stay).collect::<Vec<_>>()
            ),
            (true, holders),
            "{step}"
        );
    };
    // 1. Crate 1's adopt in hand-over B, 2 m over patch 1.
    let b = from_system_8(1);
    rig.deliver_batch(GRANT_TICK + 1, b, debris(1), over(DVec3::X, GRANT_TICK));
    check(rig, "the adopt", b, vec![debris(1)]);
    // 2. Its promote.
    rig.promote(GRANT_TICK + 2, b);
    check(rig, "the promote", b, vec![debris(1)]);
    // 3. Its rest.
    let mut now = rest_from(rig, debris(1), GRANT_TICK + 2);
    check(rig, "the rest", b, vec![debris(1)]);
    // 4. Its wake: its patch drops 2 m.
    rig.ball.drop_patch(1, 2.0);
    now += 1;
    let _ = rig.tick(now);
    assert_eq!(rig.still_pose(debris(1)), None, "the wake moved it");
    check(rig, "the wake", b, vec![debris(1)]);
    // 5. Its rest again.
    now = rest_from(rig, debris(1), now);
    check(rig, "the rest again", b, vec![debris(1)]);
    // 6. Rule E-2: its own grant at rest; it takes the grant's id B′.
    let b_prime = transient_batch_id(DirectoryKey::Entity(debris(1)), config().realm, Fence(1), b);
    let grant = TransientCrossingGrant {
        subject: DirectoryKey::Entity(debris(1)),
        dest: DEST_NODE,
        to_realm: RealmId::System(8),
        dst_realm_fence: Fence(2),
        batch: b_prime,
        to_parent: None,
    };
    now += 1;
    let _ = rig.tick_with(
        now,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientCrossingGrant(grant),
        )],
    );
    check(rig, "rule E-2, the old stay", b, vec![]);
    check(rig, "rule E-2, the new stay", b_prime, vec![debris(1)]);
    // 7. Its departure in B2: a wake, its release and its retire.
    rig.ball.drop_patch(1, 2.0);
    now += 1;
    let _ = rig.tick(now);
    let b2 = TransferId(0xB2);
    rig.rig
        .world
        .resource_mut::<OwnedTransients>()
        .0
        .set_status(debris(1), TransientStatus::Held { outbound: Some(b2) });
    let handoff = |step_id| TransientHandoff {
        transfer: b2,
        step_id,
        fence: Fence(1),
    };
    now += 1;
    let _ = rig.tick_with(
        now,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientRelease(handoff(TRANSIENT_RELEASE_STEP)),
        )],
    );
    check(rig, "the release", b_prime, vec![debris(1)]);
    now += 1;
    let _ = rig.tick_with(
        now,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::ReleaseComplete(handoff(TRANSIENT_COMPLETE_STEP)),
        )],
    );
    check(rig, "the retire", b_prime, vec![]);
    // 8. Crate 2's copy in B3, 2 m over patch 2, and the old discard of it.
    let b3 = from_system_8(2);
    now += 1;
    rig.deliver_batch(now, b3, debris(2), over(DVec3::Y, now - 1));
    check(rig, "crate 2's adopt", b3, vec![debris(2)]);
    let discard = TransientHandoff {
        transfer: b3,
        step_id: TRANSIENT_DISCARD_STEP,
        fence: Fence::GENESIS,
    };
    now += 1;
    let _ = rig.tick_with(
        now,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::TransientDiscard(discard),
        )],
    );
    check(rig, "the old discard", b3, vec![]);
    // 9. Crate 3's copy in B4, 2 m over patch 3, and the realm's self-fence. ★ CORRECTED by F8-3 (ruling PH62; the
    // step 1 plan's §3.92 item 3 (c)): the head names another holder, so the realm releases and drops every copy, as
    // the self-fence did before F8-3; a head with no record now pauses the realm and drops nothing.
    let b4 = from_system_8(3);
    now += 1;
    rig.deliver_batch(now, b4, debris(3), over(DVec3::Z, now - 1));
    check(rig, "crate 3's adopt", b4, vec![debris(3)]);
    now += 1;
    let _ = rig.tick_with(
        now,
        vec![head(
            DirectoryKey::Realm(config().realm),
            DEST_NODE,
            Fence(2),
        )],
    );
    check(rig, "the self-fence", b4, vec![]);
    assert_eq!(rig.counts(), (0, 0), "the self-fence dropped every copy");
}

/// ★ G-INDEX-DEST (a part of D8's G-INDEX; ruling PH48; the step 1 plan's §3.62 items 3 and 12; written before the
/// run). A gate of a new property, so it has no red run. On the home planet's realm, after each handler of one run,
/// the index by stay holds exactly the pairs (stay, thing) of the shard's copies, moving and at rest, and each lookup by
/// a stay names exactly the crates that hold it:
/// 1. crate 1's adopt in hand-over B (from System 8);
/// 2. its promote;
/// 3. its rest;
/// 4. its wake (its patch drops 2 m);
/// 5. its rest again;
/// 6. rule E-2: its own grant at rest gives it the grant's id B′ (B holds no crate after it);
/// 7. its departure in B2 (a wake, its release and its retire);
/// 8. crate 2's copy in B3 and the old discard of it;
/// 9. crate 3's copy in B4 and the realm's self-fence.
///
/// On both shard kinds. Predicted: PASS.
#[test]
fn g_index_dest_the_index_by_stay_holds_exactly_the_copies_after_each_handler() {
    for kind in [system_kind(), planet_kind()] {
        index_run(kind);
    }
}
