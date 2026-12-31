//! ★ F8-3, THE PAUSE AT ONE SHARD (ruling PH62; the step 1 plan's §3.92 item 4): G-PAUSE-KEEPS and G-PAUSE-RESUME on two
//! shard kinds (HR4), G-PAUSE-FREEZE, G-PAUSE-RELEASE, G-PAUSE-NONE, G-PAUSE-ZOMBIE, G-PAUSE-PROMOTE, G-PAUSE-LATE and the
//! reading G-PAUSE-COST; and G-PAUSE-PICTURE (item 8: the picture resumes with its copies), on two shard kinds for (a).
//!
//! Each gate drives one realm that holds its lease (a shell of 1 000 m in its parent) and lets its lease go unconfirmed
//! past the grace. Example: the orchestrator stops for 3 s while System 7 holds a walker, two crates and a ship.

use super::containment::drive_hull;
use super::late::{hull_bytes, hull_envelope, hull_pose};
use super::*;
use crate::stub::authored::MovingChildren;
use crate::stub::pause::{PauseMark, RealmPause};

/// The grace of the gates' realm: its lease lapses at the sixth tick after its last confirmation.
const GRACE: u64 = 5;
/// The recheck of the gates' realm: it reads its own head, and each paused copy its own, at each second tick.
pub(super) const RECHECK: u64 = 2;
/// The universe tick at the rig's local tick 0: the realm's clock moves one tick a local tick, unless a gate jumps it.
const UNIVERSE_AT_0: u64 = 100;
/// The local tick of the realm's grant: its last confirmation before the lapse.
pub(super) const GRANT_AT: u64 = 1;
/// The local tick of the lapse: the first past the grace.
pub(super) const LAPSE_AT: u64 = GRANT_AT + GRACE + 1;
/// The ticks that the realm stays paused in G-PAUSE-KEEPS.
const PAUSED_TICKS: u64 = 100;
/// The jump of the universe's clock in G-PAUSE-FREEZE.
const JUMP: u64 = 300;
/// The hull's berth in the realm's frame, and its velocity: it flies along x.
pub(super) const BERTH: DVec3 = DVec3::new(0.0, -500.0, 0.0);
pub(super) const HULL_VEL: DVec3 = DVec3::new(1.0, 0.0, 0.0);
/// The crate that floats along y, and its place.
const FLOATS_AT: DVec3 = DVec3::new(100.0, 0.0, 0.0);
const FLOAT_VEL: DVec3 = DVec3::new(0.0, 1.0, 0.0);
/// The crate at rest, and the walker.
const RESTS_AT: DVec3 = DVec3::new(-100.0, 0.0, 0.0);
const WALKS_AT: DVec3 = DVec3::new(0.0, 100.0, 0.0);
/// The walker's held stick.
const STICK: [f32; 3] = [1.0, 0.0, 0.0];
/// One micrometre: the grid of a place on the record, the tolerance of a step's length.
const MICROMETRE: f64 = 1.0e-6;

pub(super) fn walker() -> EntityId {
    EntityId::pack(EntityKind::Player, 10, 1, 62)
}

fn floating() -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 62, 1)
}

fn resting() -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 62, 2)
}

pub(super) fn ship() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 62, 0)
}

pub(super) fn hull() -> RealmId {
    RealmId::Ship(ship())
}

/// The rig's clocks at the local tick `t`: the universe tick is `UNIVERSE_AT_0 + t + jump`.
fn clocks(rig: &mut Rig, t: u64, jump: u64) {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    clock.local_tick = TickId(t);
    clock.universe_tick = UniverseTick(UNIVERSE_AT_0 + t + jump);
}

/// One tick of the rig at the local tick `t`, with the universe's clock `jump` ticks ahead.
fn tick_jumped(
    rig: &mut Rig,
    t: u64,
    jump: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    clocks(rig, t, jump);
    rig.tick(inbound)
}

/// One tick of the rig at the local tick `t`.
pub(super) fn tick_at(
    rig: &mut Rig,
    t: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    tick_jumped(rig, t, 0, inbound)
}

/// The ticks of the rig from the local tick `from` to the local tick `to`, both included, with no inbound.
pub(super) fn ticks(rig: &mut Rig, from: u64, to: u64) {
    for t in from..=to {
        let _ = tick_at(rig, t, vec![]);
    }
}

/// A gate's realm: a shard of the kind `kind` that holds [`OWN_REALM`] (a shell of 1 000 m in its parent) from its
/// grant at [`GRANT_AT`], with a recheck each [`RECHECK`] ticks and a grace of [`GRACE`] ticks.
pub(super) fn holding_rig(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm_recheck_interval: RECHECK,
            self_fence_grace_ticks: GRACE,
            ..config()
        },
        kind,
    );
    clocks(&mut rig, GRANT_AT, 0);
    rig.grant_realm();
    rig
}

/// ★ THE PAUSE'S REALM: [`holding_rig`] with a hull that flies from its berth on its lease at fence 1, a walker whose stick
/// is held from the tick after the grant, a crate that floats and a crate at rest.
fn pause_rig(kind: NodeKind) -> Rig {
    let mut rig = holding_rig(kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
        region(hull(), Some(OWN_REALM), BERTH, 20.0),
    ])
    .with_own_realm(OWN_REALM);
    rig.world
        .resource_mut::<ExteriorAuthority>()
        .0
        .insert(hull(), Fence(1));
    drive_hull(&mut rig, hull(), DVec3::ZERO, HULL_VEL);
    insert_owned_dot(&mut rig, SESSION, walker(), WALKS_AT);
    let_go(&mut rig, floating(), FLOATS_AT, FLOAT_VEL);
    let_go(&mut rig, resting(), RESTS_AT, DVec3::ZERO);
    rig.world
        .resource_mut::<OwnedTransients>()
        .rest(resting(), Vec::new());
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 1,
        vec![input_msg(1, Fence(1), STICK, [0.0, 0.0])],
    );
    rig
}

/// A loose thing let go at `at` with the velocity `vel`, stamped at the realm's tick and held at the realm's fence 1.
fn let_go(rig: &mut Rig, entity: EntityId, at: DVec3, vel: DVec3) {
    let now = rig.world.resource::<ClockSample>().universe_tick;
    let pose = StampedPose {
        vel,
        ..StampedPose::at_rest(config().frame, at, now)
    };
    rig.world.resource_mut::<OwnedTransients>().0.insert(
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

/// Where each of the four things of [`pause_rig`] is, as its own book holds it (bit for bit).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Places {
    walker: LatticePos,
    floating: LatticePos,
    resting: LatticePos,
    hull: LatticePos,
}

fn places(rig: &Rig) -> Places {
    let owned = rig.world.resource::<OwnedTransients>();
    Places {
        walker: rig.world.resource::<Dots>().0[&SESSION].pose.pos,
        floating: owned
            .0
            .get(&floating())
            .expect("the crate that floats is kept")
            .pose
            .pos,
        resting: owned
            .still()
            .get(&resting())
            .expect("the crate at rest is kept")
            .pose
            .pos,
        hull: rig
            .world
            .resource::<MovingChildren>()
            .motion_of(hull())
            .expect("the hull is kept")
            .place(),
    }
}

/// How far the walker, the crate that floats and the hull went between two readings, in metres.
fn went(from: Places, to: Places) -> [f64; 3] {
    [
        to.walker.delta_m(from.walker, Tier::Fine).length(),
        to.floating.delta_m(from.floating, Tier::Fine).length(),
        to.hull.delta_m(from.hull, Tier::Fine).length(),
    ]
}

/// Whether two lists of distances are equal within the place's grid.
fn same_steps(a: &[f64], b: &[f64]) -> bool {
    (a.len() == b.len()) & a.iter().zip(b).all(|(x, y)| (x - y).abs() < MICROMETRE)
}

/// The read of the realm's own head: the one message that a paused realm sends to the orchestrator at a tick. ★ F8-16c (ruling PH83;
/// the step 1 plan's §3.126, rule C-5): it hears nobody, so it renews nothing. Before, it asked for its lease.
fn realm_read() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Realm(OWN_REALM),
    })
}

/// The realm's own ask for its lease, where nobody has it.
fn realm_grant() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::LeaseGrant {
        key: DirectoryKey::Realm(OWN_REALM),
        owner: AuthorityRef::Shard(SHARD),
        fence: Fence::GENESIS.next(),
    })
}

/// The hull's own lease request, which a paused hull sends at once after the realm's resume, and then at its interval.
fn hull_grant() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::LeaseGrant {
        key: DirectoryKey::Ship(ship()),
        owner: AuthorityRef::Shard(SHARD),
        fence: Fence::GENESIS.next(),
    })
}

/// The read of the walker's own head.
fn walker_read() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Entity(walker()),
    })
}

/// The realm's head, with the record that names `node` at `fence`.
pub(super) fn realm_head(node: NodeId, fence: Fence) -> Inbound {
    head(DirectoryKey::Realm(OWN_REALM), node, fence)
}

/// A head of `key` with no record.
fn no_record(key: DirectoryKey) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head { key, record: None }),
    )
}

/// The Demote of the hand-over `transfer` that takes the hull out of [`OWN_REALM`] at `fence`.
fn ship_demote(transfer: TransferId, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Ship(ship()),
            new_owner_fence: fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The realm's pause, read.
fn pause_of(rig: &Rig) -> (Option<PauseMark>, BTreeSet<EntityId>) {
    let pause = rig.world.resource::<RealmPause>();
    (pause.mark, pause.copies.clone())
}

/// The walker's authority.
fn walker_authority(rig: &Rig) -> Authority {
    rig.world.resource::<Dots>().0[&SESSION].authority
}

/// The fence of the hull's paused lease, and the fence of its held lease.
fn hull_leases(rig: &Rig) -> (Option<Fence>, Option<Fence>) {
    (
        rig.world.resource::<MovingChildren>().paused_fence(hull()),
        rig.world
            .resource::<ExteriorAuthority>()
            .0
            .get(&hull())
            .copied(),
    )
}

/// How many loose things the realm's book holds: (moving, at rest).
fn book_len(rig: &Rig) -> (usize, usize) {
    let owned = rig.world.resource::<OwnedTransients>();
    (owned.0.len(), owned.still().len())
}

/// The walk from the tick after [`pause_rig`]'s stick to the lapse: the length of one step of the walker, the crate that
/// floats and the hull before the pause. ★ F8-6 (ruling PH70; the step 1 plan's §3.100 item 6): the client holds the
/// stick, so it states it again at each tick (seq = the tick), as a client states a held key at each of its steps; one
/// stick held with no word for 4 ticks would be past its life, and the walker would stand at the lapse.
fn walk_to_the_lapse(rig: &mut Rig, name: &str) -> [f64; 3] {
    let before = places(rig);
    let _ = tick_at(rig, GRANT_AT + 2, vec![]);
    let step = went(before, places(rig));
    assert!(
        step.iter().all(|m| *m > 0.0),
        "{name}: the walker, the crate and the hull move while the realm holds its lease: {step:?}"
    );
    for t in GRANT_AT + 3..LAPSE_AT {
        let _ = tick_at(rig, t, vec![input_msg(t, Fence(1), STICK, [0.0, 0.0])]);
    }
    assert_eq!(
        rig.world.resource::<RealmAuthority>().0,
        Some(Fence(1)),
        "{name}: the realm holds its lease to the end of the grace"
    );
    let _ = tick_at(rig, LAPSE_AT, vec![]);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "{name}: the lapse pauses the realm"
    );
    step
}

/// One run of G-PAUSE-KEEPS on a shard of the kind `kind`.
fn keeps_run(kind: NodeKind, name: &str) {
    let mut rig = pause_rig(kind);
    let _ = walk_to_the_lapse(&mut rig, name);
    let stopped = places(&rig);
    for t in LAPSE_AT + 1..=LAPSE_AT + PAUSED_TICKS {
        // At one tick the orchestrator orders the walker's flush, and the client turns the stick.
        let inbound = if t == LAPSE_AT + PAUSED_TICKS / 2 {
            vec![
                flush_msg(walker()),
                input_msg(t, Fence(1), [-1.0, 0.0, 0.0], [0.0, 0.0]),
            ]
        } else {
            vec![]
        };
        let sent = tick_at(&mut rig, t, inbound);
        assert_eq!(
            places(&rig),
            stopped,
            "{name} at tick {t}: each thing stays where the pause stopped it"
        );
        // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): the realm asks once in each retry interval, from
        // the tick after the lapse; before F8-13 it asked at each tick.
        let asks = usize::from((t - LAPSE_AT - 1).is_multiple_of(RECHECK));
        assert_eq!(
            to_orch(&sent),
            vec![realm_read(); asks],
            "{name} at tick {t}: the realm reads its own head at its interval, and asks nothing else"
        );
        assert!(
            sent.iter().all(|(to, ..)| *to != GATEWAY),
            "{name} at tick {t}: no frame and no answer go to the client's gateway"
        );
    }
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.transients_dropped,
            stats.realm_self_fenced_lapsed,
            stats.realm_paused,
            stats.copies_paused,
            stats.hulls_paused,
            stats.flushes_paused,
        ),
        (0, 1, 1, 1, 1, 1),
        "{name}: (loose things dropped, lapses, pauses, copies paused, hulls paused, flushes not answered)"
    );
    assert_eq!(
        (
            walker_authority(&rig),
            pause_of(&rig),
            hull_leases(&rig),
            rig.world.resource::<RealmAuthority>().0,
            book_len(&rig),
        ),
        (
            Authority::Paused { fence: Fence(1) },
            (
                Some(PauseMark {
                    fence: Fence(1),
                    since: TickId(LAPSE_AT),
                    released: false,
                }),
                BTreeSet::from([walker()]),
            ),
            (Some(Fence(1)), None),
            None,
            (1, 1),
        ),
        "{name}: (the walker's copy, the realm's pause, the hull's (paused, held) lease, the realm's authority, the \
         book's (moving, at rest) things)"
    );
}

/// ★ G-PAUSE-KEEPS (the step 1 plan's §3.92 item 4; HR4 on two shard kinds): a realm holds a walker, a crate that
/// floats, a crate at rest and a hull that flies, and its lease goes unconfirmed past the grace. Nothing is removed, the
/// walker's copy is `Paused`, the hull is in the paused set, each place stays bit for bit for 100 ticks, a flush and a
/// stick get no answer, and the realm sends only the read of its own head, once in each retry interval (★ F8-13: before it
/// one message at each tick, and this gate stated that; ★ RESTATED by F8-16c, rule C-5: the read, and no lease request).
/// Predicted on `6a90fd74`: FAILS (both crates dropped; the walker and the hull step on). Example: the orchestrator stops for 5 s, and System 7 keeps its walker, its
/// two crates and its ship where they stopped.
#[test]
fn g_pause_keeps_a_paused_realm_keeps_each_thing_where_it_stopped() {
    keeps_run(system_kind(), "a star system's shard");
    keeps_run(planet_kind(), "a planet's shard");
}

/// One tick of the rig at the local tick `t`, the first one behind a hang: `passed` periods passed since the last one, and
/// the universe went on by as many ticks.
fn behind_a_hang(
    rig: &mut Rig,
    t: u64,
    passed: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    (clock.passed, clock.elapsed) = (passed, passed);
    clock.hung += passed - 1;
    let sent = tick_jumped(rig, t, passed - 1, inbound);
    let mut clock = rig.world.resource_mut::<ClockSample>();
    (clock.passed, clock.elapsed) = (1, 1);
    sent
}

/// ★ G-LEASE-AGES (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 8; FOUND by a reader, an older gap), on two
/// shard kinds: A LEASE AGES BY THE TIME THAT PASSED, AND NOT BY THE TICKS THAT ITS HOLDER TOOK. The realm's lease was
/// confirmed at the shard's tick 1, and its holder acts on a lease that nobody confirms for five ticks. Its computer hangs,
/// and its first tick behind the hang is its tick 3. In some of the stories the directory's answer waited in the line through
/// the hang. Required:
/// 1. A hang after which the lease is five ticks old: the realm lives, and its players see it.
/// 2. A longer one: the realm pauses in that same tick, and says nothing to a player, so nobody sees it beside the next
///    holder of the realm.
/// 3. An answer that waited in the line is as old as the hang: nobody knows when it came.
/// 4. The realm reads its head in the hang's first tick or in the next one, and the answer gives it the realm back. (★ RESTATED by F8-16c,
///    rule C-5: a paused realm asked for its lease before. ★ And by F8-17b, rule (m): each of these hangs covers a beat of the computer's own
///    time, so the first tick reads the head.)
///
/// PREDICTED on the text before: FAILS at 2 and 3: the lease ages by one tick, so the realm lives on.
///
/// **Example.** The home planet's computer hangs for ten seconds because its disk is slow, and after seven the orchestrator
/// gave the planet to another computer. Before, the first one went on as the planet's holder for up to half a second, and
/// its players stood beside the new holder's.
#[test]
fn g_lease_ages_a_realm_whose_computer_hung_for_longer_than_its_grace_holds_nothing() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        let mut read = Vec::new();
        for (passed, answered) in [(4, false), (5, false), (6, true), (7, true), (200, true)] {
            let mut rig = pause_rig(kind);
            let t = GRANT_AT + 2;
            let waited = answered.then(|| realm_head(SHARD, Fence(1)));
            let sent = behind_a_hang(&mut rig, t, passed, waited.into_iter().collect());
            let says = sent.iter().any(|(to, ..)| *to == GATEWAY);
            let then = (rig.world.resource::<RealmPause>().is_paused(), says);
            let at_once = to_orch(&sent).contains(&realm_read());
            let sent = tick_jumped(&mut rig, t + 1, passed - 1, vec![]);
            let asks = at_once | to_orch(&sent).contains(&realm_read());
            let head = vec![realm_head(SHARD, Fence(1))];
            let _ = tick_jumped(&mut rig, t + 2, passed - 1, head);
            let is_back = !rig.world.resource::<RealmPause>().is_paused();
            read.push(((passed, answered), then, asks, is_back));
        }
        let lives = |story| (story, (false, true), true, true);
        let pauses = |story| (story, (true, false), true, true);
        assert_eq!(
            read,
            vec![
                lives((4, false)),
                pauses((5, false)),
                lives((6, true)),
                pauses((7, true)),
                pauses((200, true)),
            ],
            "{name}: ((the periods that passed, an answer waited), (it paused, it said a picture), it reads its head, it is back)"
        );
    }
}

/// One run of G-PAUSE-RESUME on a shard of the kind `kind`: the realm is paused for 20 ticks, and its head names the
/// shard again.
fn resume_run(kind: NodeKind, name: &str) {
    let mut rig = pause_rig(kind);
    let step = walk_to_the_lapse(&mut rig, name);
    ticks(&mut rig, LAPSE_AT + 1, LAPSE_AT + 20);
    let back = LAPSE_AT + 21;
    let stopped = places(&rig);

    // The tick of the resume: the realm holds its lease again, and the walker's copy asks for its own head at once.
    let sent = tick_at(&mut rig, back, vec![realm_head(SHARD, Fence(1))]);
    let resumed = rig.world.resource::<RealmPause>();
    assert_eq!(
        (
            resumed.is_paused(),
            resumed.resumed_at,
            rig.world.resource::<StubStats>().realm_resumed,
            rig.world.resource::<RealmAuthority>().0,
            places(&rig) == stopped,
            to_orch(&sent).contains(&walker_read()),
        ),
        (
            false,
            UniverseTick(UNIVERSE_AT_0 + back),
            1,
            Some(Fence(1)),
            true,
            true
        ),
        "{name}: (paused, the tick of the resume, resumes, the realm's authority, nothing moved, the walker's read)"
    );

    // The tick after: the crate takes one step, the hull asks for its own lease, and the walker's head names the shard:
    // the walker is owned again and takes one step. ★ F8-6 (ruling PH70; the step 1 plan's §3.100 item 6): the client
    // that holds the stick through the outage states it again at each of its steps, so its next input comes with the
    // head (after it: the inbound loop reads in order); a stick from before the pause is past its life.
    let at_resume = places(&rig);
    let sent = tick_at(
        &mut rig,
        back + 1,
        vec![
            head(DirectoryKey::Entity(walker()), SHARD, Fence(1)),
            input_msg(back + 1, Fence(1), STICK, [0.0, 0.0]),
        ],
    );
    let first = went(at_resume, places(&rig));
    assert_eq!(
        (
            walker_authority(&rig),
            pause_of(&rig).1.is_empty(),
            rig.world.resource::<StubStats>().paused_copies_resumed,
            to_orch(&sent).contains(&hull_grant()),
            hull_leases(&rig),
        ),
        (
            Authority::Owned { fence: Fence(1) },
            true,
            1,
            true,
            (Some(Fence(1)), None)
        ),
        "{name}: (the walker's copy, no paused copy, copies resumed, the hull asks for its lease, the hull's leases)"
    );
    assert!(
        same_steps(&first, &[step[0], step[1], 0.0]),
        "{name}: at the tick after the resume the walker and the crate take one step each and the paused hull none: \
         {first:?} against one step {step:?}"
    );

    // The hull's own head names the shard: the hull leaves the paused set and holds its lease again; it steps from the
    // next tick (the placement writer ran before the head in this tick). ★ RESTATED before the run on F8-16b: it owes the two
    // ticks since the realm's resume, in which it waited for its lease and the crate and the walker lived, so it takes three
    // steps in that tick. (Before, it took one, and a ship that flew beside a crate fell two ticks behind it for good.)
    let before_head = places(&rig);
    let _ = tick_at(
        &mut rig,
        back + 2,
        vec![head(DirectoryKey::Ship(ship()), SHARD, Fence(1))],
    );
    let at_head = places(&rig);
    let _ = tick_at(&mut rig, back + 3, vec![]);
    let after_head = places(&rig);
    assert_eq!(
        (
            hull_leases(&rig),
            rig.world.resource::<StubStats>().paused_hulls_resumed,
        ),
        ((None, Some(Fence(1))), 1),
        "{name}: (the hull's (paused, held) lease, hulls resumed)"
    );
    assert!(
        same_steps(
            &[went(before_head, at_head), went(at_head, after_head)].concat(),
            &[step[0], step[1], 0.0, step[0], step[1], 3.0 * step[2]],
        ),
        "{name}: the hull takes the three steps since the realm's resume at the tick after its own head: {:?} and {:?} \
         against one step {step:?}",
        went(before_head, at_head),
        went(at_head, after_head),
    );
}

/// ★ G-PAUSE-RESUME (the step 1 plan's §3.92 item 4; HR4 on two shard kinds): after 20 ticks of the pause the realm's head
/// names the shard. The realm resumes in that tick and nothing moves in it; the walker's copy asks for its own head at
/// once; at the next tick the crate takes one step and the hull asks for its lease; the walker's head makes its copy
/// `Owned`, and it steps again; the hull's own head gives it its lease back, and at the next tick it takes its step and the
/// two that it owes since the realm's resume (★ F8-16b: each thing lives the same ticks over a pause).
/// ★ CORRECTED before its run: item 4's text had the hull step at the tick after the realm's head; item 3 (d) has a paused
/// hull wait for its own head, and the gate follows item 3 (d). Example: the link of System 7's computer comes back;
/// System 7's crate goes on at once, and its walker and its ship each go on when their own heads answer.
#[test]
fn g_pause_resume_the_realm_resumes_and_each_thing_goes_on_one_step_a_tick() {
    resume_run(system_kind(), "a star system's shard");
    resume_run(planet_kind(), "a planet's shard");
}

/// One run of G-PAUSE-FREEZE: the realm is paused, the universe's clock jumps [`JUMP`] ticks at the local tick
/// `jump_at`, and the heads of the realm and of the hull name the shard at the local tick `back`. The distances that the
/// crate and the hull go at the tick of the resume and at the two ticks after it, and one step of each before the pause.
fn freeze_run(jump_at: u64, back: u64) -> ([[f64; 2]; 3], [f64; 2]) {
    let mut rig = pause_rig(system_kind());
    let step = walk_to_the_lapse(&mut rig, "G-PAUSE-FREEZE");
    let jump = |t: u64| if t >= jump_at { JUMP } else { 0 };
    for t in LAPSE_AT + 1..back {
        let _ = tick_jumped(&mut rig, t, jump(t), vec![]);
    }
    let mut readings = [[0.0; 2]; 3];
    for (i, t) in (back..back + 3).enumerate() {
        let inbound = if t == back {
            vec![
                realm_head(SHARD, Fence(1)),
                head(DirectoryKey::Ship(ship()), SHARD, Fence(1)),
            ]
        } else {
            vec![]
        };
        let before = places(&rig);
        let _ = tick_jumped(&mut rig, t, jump(t), inbound);
        let [_, crate_m, hull_m] = went(before, places(&rig));
        readings[i] = [crate_m, hull_m];
    }
    (readings, [step[1], step[2]])
}

/// ★ G-PAUSE-FREEZE (the step 1 plan's §3.92 item 4): the universe's clock jumps 300 ticks while the realm is paused, in
/// the tick before the resume and, in a second case, in the tick of the resume; the heads of the realm and of the hull
/// come in the tick of the resume. In both cases the crate and the hull take no step in the tick of the resume and one
/// step each in each of the two ticks after it, never 300. Example: the galaxy's computer is cut off for 15 s; at the
/// resume its ship goes on from where it stopped and does not jump 15 s along its path.
#[test]
fn g_pause_freeze_no_thing_catches_up_the_paused_time() {
    let back = LAPSE_AT + 20;
    let readings = [freeze_run(back - 1, back), freeze_run(back, back)];
    for (case, (steps, one)) in ["the jump before the resume", "the jump at the resume"]
        .iter()
        .zip(readings)
    {
        assert!(
            same_steps(&steps.concat(), &[0.0, 0.0, one[0], one[1], one[0], one[1]]),
            "{case}: (crate, hull) at the resume and the two ticks after it: {steps:?} against one step {one:?}"
        );
    }
}

/// The readings of G-PAUSE-RELEASE and G-PAUSE-NONE: (pauses, copies paused, hulls paused, releases, loose things
/// dropped), the walker's copy, the hull's (paused, held) lease, the book's (moving, at rest) things, whether the realm
/// is paused and whether it released its loose things.
type HeadReading = (
    [u64; 5],
    Authority,
    (Option<Fence>, Option<Fence>),
    (usize, usize),
    (bool, bool),
);

fn head_reading(rig: &Rig) -> HeadReading {
    let stats = rig.world.resource::<StubStats>();
    let mark = rig.world.resource::<RealmPause>().mark;
    (
        [
            stats.realm_paused,
            stats.copies_paused,
            stats.hulls_paused,
            stats.realm_released,
            stats.transients_dropped,
        ],
        walker_authority(rig),
        hull_leases(rig),
        book_len(rig),
        (mark.is_some(), mark.is_some_and(|m| m.released)),
    )
}

/// One run of G-PAUSE-RELEASE or G-PAUSE-NONE: the realm's head comes `twice` at a realm that `lapsed` (or that holds
/// its lease) with the record `record`. The reading after the heads, and the flows to the orchestrator in the two ticks
/// after the first head (one retry interval, [`RECHECK`]).
fn head_run(lapsed: bool, record: Option<(NodeId, Fence)>) -> (HeadReading, Vec<InterShardFlow>) {
    let mut rig = pause_rig(system_kind());
    let comes_at = if lapsed {
        let _ = walk_to_the_lapse(&mut rig, "the realm's head");
        ticks(&mut rig, LAPSE_AT + 1, LAPSE_AT + 2);
        LAPSE_AT + 3
    } else {
        ticks(&mut rig, GRANT_AT + 2, GRANT_AT + 2);
        GRANT_AT + 3
    };
    let answer = || match record {
        Some((node, fence)) => realm_head(node, fence),
        None => no_record(DirectoryKey::Realm(OWN_REALM)),
    };
    let _ = tick_at(&mut rig, comes_at, vec![answer()]);
    let mut sent = tick_at(&mut rig, comes_at + 1, vec![answer()]);
    sent.extend(tick_at(&mut rig, comes_at + 2, vec![]));
    sent.extend(tick_at(&mut rig, comes_at + 3, vec![]));
    (head_reading(&rig), to_orch(&sent))
}

/// ★ G-PAUSE-RELEASE (the step 1 plan's §3.92 item 4): the realm's head names another shard, twice, at a realm that lapsed
/// and at a realm that holds its lease. The realm pauses (if it held its lease), drops its two loose things once
/// (counted), keeps its walker `Paused` and its hull in the paused set, and stays paused. Example: the launcher gave System
/// 7 to the spare while System 7's own computer was cut off; when the link comes back, the cut-off computer drops its
/// crates and keeps its walker and its ship paused until their own heads answer.
#[test]
fn g_pause_release_another_holder_drops_the_loose_things_once_and_keeps_the_rest() {
    let other = Some((DEST_NODE, Fence(2)));
    let released = |pauses: u64| -> HeadReading {
        (
            [pauses, pauses, pauses, 1, 2],
            Authority::Paused { fence: Fence(1) },
            (Some(Fence(1)), None),
            (0, 0),
            (true, true),
        )
    };
    let (after_lapse, _) = head_run(true, other);
    let (when_held, _) = head_run(false, other);
    assert_eq!(
        [after_lapse, when_held],
        [released(1), released(1)],
        "(a) after the lapse and (b) at a realm that holds its lease: ((pauses, copies paused, hulls paused, releases, \
         loose things dropped), the walker, the hull's (paused, held) lease, the book, (paused, released))"
    );
}

/// ★ G-PAUSE-NONE (the step 1 plan's §3.92 item 4): the realm's head has no record, twice, at a realm that lapsed and
/// at a realm that holds its lease. The realm pauses (if it held its lease), drops nothing, stays paused, and asks for
/// its own lease in the tick behind the first answer and again one retry interval later, two ticks, for the second one; beside
/// that it reads its head at its own cadence (★ F8-13: before it the realm asked at each tick; ★ RESTATED by F8-16c, rule C-5:
/// each other ask of a paused realm is a read, and what the answers left to ask goes once in each retry interval). Example: the
/// orchestrator's record of System 7 was revoked during an outage; System 7 keeps everything and makes its record again with its
/// next grant.
#[test]
fn g_pause_none_no_record_keeps_everything_and_asks_for_the_lease() {
    let kept: HeadReading = (
        [1, 1, 1, 0, 0],
        Authority::Paused { fence: Fence(1) },
        (Some(Fence(1)), None),
        (1, 1),
        (true, false),
    );
    let readings = [head_run(true, None), head_run(false, None)];
    assert_eq!(
        readings,
        [
            (kept, vec![realm_grant(), realm_read(), realm_grant()]),
            (kept, vec![realm_grant(), realm_grant()])
        ],
        "(a) after the lapse and (b) at a realm that holds its lease: the reading, and the flows to the orchestrator \
         in the three ticks behind the first answer"
    );
}

/// The walker's authority and the hull's (paused, held) lease and place.
type ThingsReading = (
    Authority,
    (Option<Fence>, Option<Fence>),
    Option<LatticePos>,
);

fn things_reading(rig: &Rig) -> ThingsReading {
    (
        walker_authority(rig),
        hull_leases(rig),
        rig.world
            .resource::<MovingChildren>()
            .motion_of(hull())
            .map(|m| m.place()),
    )
}

/// The heads of the walker and of the hull that name `node` at `fence`.
fn things_heads(node: NodeId, fence: Fence) -> Vec<Inbound> {
    vec![
        head(DirectoryKey::Entity(walker()), node, fence),
        head(DirectoryKey::Ship(ship()), node, fence),
    ]
}

/// ★ G-PAUSE-ZOMBIE (the step 1 plan's §3.92 item 4): (a) while the realm is paused, heads that name another shard at a
/// newer fence change nothing (each thing asks after the resume); (b) after the resume, heads at the paused fence leave
/// both paused, and the walker's copy asks again at the next recheck; (c) heads at a newer fence make the walker's copy a
/// `Ghost` of that shard and release the hull. Example: the orchestrator took a walker and a ship from a cut-off System 7
/// into the spare at fence 2; when the link comes back, System 7's copies let them go, and only the spare moves them.
#[test]
fn g_pause_zombie_a_newer_holder_fences_the_paused_copy_and_releases_the_hull() {
    let mut rig = pause_rig(system_kind());
    let _ = walk_to_the_lapse(&mut rig, "G-PAUSE-ZOMBIE");
    let held = things_reading(&rig);

    let _ = tick_at(&mut rig, LAPSE_AT + 1, things_heads(DEST_NODE, Fence(2)));
    assert_eq!(
        things_reading(&rig),
        held,
        "(a) heads at a paused realm change nothing"
    );

    let _ = tick_at(&mut rig, LAPSE_AT + 2, vec![realm_head(SHARD, Fence(1))]);
    let _ = tick_at(&mut rig, LAPSE_AT + 3, things_heads(DEST_NODE, Fence(1)));
    let asked_again = (LAPSE_AT + 4..LAPSE_AT + 4 + RECHECK)
        .map(|t| to_orch(&tick_at(&mut rig, t, vec![])).contains(&walker_read()))
        .collect::<Vec<_>>();
    assert_eq!(
        (
            things_reading(&rig),
            rig.world.resource::<StubStats>().paused_copies_kept,
            asked_again.contains(&true),
        ),
        (held, 1, true),
        "(b) (the walker and the hull, copies kept, the walker asks again): heads at the paused fence keep both paused"
    );

    let t = LAPSE_AT + 4 + RECHECK;
    let _ = tick_at(&mut rig, t, things_heads(DEST_NODE, Fence(2)));
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            things_reading(&rig),
            pause_of(&rig).1.is_empty(),
            stats.paused_copies_fenced,
            stats.paused_hulls_released,
        ),
        (
            (
                Authority::Ghost {
                    source_fence: Fence(2),
                    since_tick: TickId(t),
                },
                (None, None),
                None,
            ),
            true,
            1,
            1,
        ),
        "(c) ((the walker, the hull's leases, the hull), no paused copy, copies fenced, hulls released): heads at a \
         newer fence let both go"
    );
}

// ── ★ F7-2 (ruling PH64; the step 1 plan's §3.94 item 4): each paused thing of a released realm reads its own head ──

/// The read of the hull's own head.
fn hull_read() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Ship(ship()),
    })
}

/// How many reads of the walker's head and of the hull's head `flows` hold.
fn thing_reads(flows: &[InterShardFlow]) -> (usize, usize) {
    (
        flows.iter().filter(|flow| **flow == walker_read()).count(),
        flows.iter().filter(|flow| **flow == hull_read()).count(),
    )
}

/// The flows to the orchestrator over the local ticks `from` to `to`, both included, with no inbound.
fn flows_over(rig: &mut Rig, from: u64, to: u64) -> Vec<InterShardFlow> {
    (from..=to)
        .flat_map(|t| to_orch(&tick_at(rig, t, vec![])))
        .collect()
}

/// The release's tick: the tick after the lapse, at which the realm's head names [`DEST_NODE`] at fence 2.
const RELEASE_AT: u64 = LAPSE_AT + 1;

/// [`pause_rig`] of the kind `kind`, walked to its lapse and released at [`RELEASE_AT`]; and the reads of the walker's
/// head and of the hull's head at the release's tick.
fn released_rig(kind: NodeKind, name: &str) -> (Rig, (usize, usize)) {
    let mut rig = pause_rig(kind);
    let _ = walk_to_the_lapse(&mut rig, name);
    let sent = tick_at(&mut rig, RELEASE_AT, vec![realm_head(DEST_NODE, Fence(2))]);
    assert_eq!(
        pause_of(&rig).0.map(|mark| mark.released),
        Some(true),
        "{name}: a head of the realm that names another shard releases the paused realm"
    );
    (rig, thing_reads(&to_orch(&sent)))
}

/// What G-RELEASE-HEADS reads: the reads at the release; the walker and the hull after their heads; (copies fenced,
/// hulls released); and the reads at the next two rechecks.
type ReleaseReading = ((usize, usize), ThingsReading, (u64, u64), (usize, usize));

/// One run of G-RELEASE-HEADS on a shard of the kind `kind`.
fn release_heads_run(kind: NodeKind, name: &str) -> ReleaseReading {
    let (mut rig, asked) = released_rig(kind, name);
    let _ = tick_at(&mut rig, RELEASE_AT + 1, things_heads(DEST_NODE, Fence(2)));
    let stats = rig.world.resource::<StubStats>().clone();
    let reading = things_reading(&rig);
    let later = flows_over(&mut rig, RELEASE_AT + 2, RELEASE_AT + 1 + 2 * RECHECK);
    (
        asked,
        reading,
        (stats.paused_copies_fenced, stats.paused_hulls_released),
        thing_reads(&later),
    )
}

/// ★ G-RELEASE-HEADS (the step 1 plan's §3.94 item 4 (b); stated before its run): the pause rig's realm lapses, and its
/// head names another shard at fence 2 (the release). At the release's tick the walker's copy and the hull each read
/// their own head once. At the next tick their heads name that shard at fence 2: the walker's copy becomes a ghost of
/// it, and the hull is released. No read goes at the next two rechecks. On two shard kinds (HR4). Example: the launcher
/// gave System 7 to the spare while System 7's computer was cut off, and the orchestrator moved the walker and the ship
/// to the spare; when the link comes back, the cut-off computer lets both go.
#[test]
fn g_release_heads_each_paused_thing_reads_its_own_head_and_a_newer_holder_ends_it() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            release_heads_run(kind, name),
            (
                (1, 1),
                (
                    Authority::Ghost {
                        source_fence: Fence(2),
                        since_tick: TickId(RELEASE_AT + 1),
                    },
                    (None, None),
                    None,
                ),
                (1, 1),
                (0, 0),
            ),
            "{name}: ((the reads of the two heads at the release), (the walker, the hull's (paused, held) lease, the \
             hull's place), (copies fenced, hulls released), (the reads at the next two rechecks))"
        );
    }
}

/// ★ G-RELEASE-KEEPS (the step 1 plan's §3.94 item 4 (c); stated before its run): as G-RELEASE-HEADS, but the walker's
/// head names this shard at fence 1 and the hull's head has no record. Both stay as they were, paused: the only copies
/// that the directory knows. No read goes at the next two rechecks, and at a resume (the realm's head names this shard
/// at fence 3) the walker reads its head again at once. Example: the launcher gave System 7 to the spare, but no reaper
/// moved the walker's key, and the ship's key was revoked; the cut-off computer keeps both paused. ★ ADDED after the
/// red run (§3.94 item 8; the counter is new): `release_heads_kept` 2.
#[test]
fn g_release_keeps_a_paused_thing_whose_head_names_no_other_holder_stays_paused() {
    let (mut rig, asked) = released_rig(system_kind(), "G-RELEASE-KEEPS");
    let held = things_reading(&rig);
    let _ = tick_at(
        &mut rig,
        RELEASE_AT + 1,
        vec![
            head(DirectoryKey::Entity(walker()), SHARD, Fence(1)),
            no_record(DirectoryKey::Ship(ship())),
        ],
    );
    let kept = things_reading(&rig) == held;
    let kept_count = rig.world.resource::<StubStats>().release_heads_kept;
    let later = thing_reads(&flows_over(
        &mut rig,
        RELEASE_AT + 2,
        RELEASE_AT + 1 + 2 * RECHECK,
    ));
    let back = RELEASE_AT + 2 + 2 * RECHECK;
    let resumed = thing_reads(&to_orch(&tick_at(
        &mut rig,
        back,
        vec![realm_head(SHARD, Fence(3))],
    )));
    assert_eq!(
        (asked, kept, kept_count, later, resumed.0),
        ((1, 1), true, 2, (0, 0), 1),
        "((the reads at the release), the walker and the hull as they were, heads kept, (the reads at the next two \
         rechecks), the walker's reads at the resume)"
    );
}

/// ★ G-RELEASE-ASKS-AGAIN (the step 1 plan's §3.94 item 4 (d); stated before its run): as G-RELEASE-HEADS, with no
/// answer. Each paused thing reads its head again at each of the next two rechecks. After the answers, no read goes at
/// the next two rechecks. Example: the orchestrator crashes just after the cut-off computer released System 7, so the
/// reads are lost; the walker and the ship ask again until the new orchestrator answers. ★ CORRECTED after the red run
/// and before the build's run (§3.94 item 8): the answers name another holder at the paused fence (they named this
/// shard), so the gate also reads the keep of a head that is not newer; the prediction stays. ★ ADDED after the build's
/// first run (§3.94 item 8; the counters are new): after the answers the walker and the hull are as they were, and the
/// counters read `release_heads_asked` 6 (two at the release, two at each of the two rechecks) and `release_heads_kept`
/// 2, so the gate tells a keep from a release (both send no read after the answers).
#[test]
fn g_release_asks_again_a_paused_thing_asks_again_until_its_answer_comes() {
    let (mut rig, asked) = released_rig(system_kind(), "G-RELEASE-ASKS-AGAIN");
    let again = thing_reads(&flows_over(
        &mut rig,
        RELEASE_AT + 1,
        RELEASE_AT + 2 * RECHECK,
    ));
    let held = things_reading(&rig);
    let answered_at = RELEASE_AT + 2 * RECHECK + 1;
    let _ = tick_at(&mut rig, answered_at, things_heads(DEST_NODE, Fence(1)));
    let kept = things_reading(&rig) == held;
    let after = thing_reads(&flows_over(
        &mut rig,
        answered_at + 1,
        answered_at + 2 * RECHECK,
    ));
    let stats = rig.world.resource::<StubStats>();
    let counts = (stats.release_heads_asked, stats.release_heads_kept);
    assert_eq!(
        (asked, again, kept, counts, after),
        ((1, 1), (2, 2), true, (6, 2), (0, 0)),
        "(the reads at the release, the reads at the next two rechecks with no answer, the walker and the hull as they \
         were after the answers, (heads asked, heads kept), the reads at the two rechecks after the answers)"
    );
}

/// ★ G-PAUSE-PROMOTE (the step 1 plan's §3.92 item 4): a copy that a hand-over adopted waits for its promote when the
/// realm pauses. A promote while the realm is paused gets no answer and flips nothing (counted, as before F8-3); its copy
/// after the resume flips the copy `Owned` and is acknowledged. Example: a walker crosses into System 7 as System 7's
/// computer loses its link; the walker goes on in System 7 when the link comes back and the promote comes again.
#[test]
fn g_pause_promote_a_promote_waits_for_the_resume() {
    let mut rig = holding_rig(system_kind());
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 1,
        vec![open_input_slot(SESSION, GATEWAY, 5)],
    );
    let _ = tick_at(&mut rig, GRANT_AT + 2, vec![adopted_head(Fence(2))]);
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 3,
        vec![crossing_msg(TransferId(7), Fence(2), crossing_pose())],
    );
    ticks(&mut rig, GRANT_AT + 4, LAPSE_AT);
    let paused = rig.world.resource::<RealmPause>().is_paused();
    let sent = tick_at(
        &mut rig,
        LAPSE_AT + 1,
        vec![promote_msg(Fence(2), NodeId(99))],
    );
    let promote_ack = InterShardFlow::SagaAck(TransferControlAck::PromoteAck {
        transfer: TransferId(7),
    });
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            paused,
            walker_authority(&rig).simulates(),
            to_orch(&sent).contains(&promote_ack),
            stats.promote_without_realm,
            stats.promotes_confirmed,
        ),
        (true, false, false, 1, 0),
        "(paused, the copy simulates, acknowledged, promotes with no realm, promotes confirmed): no answer while paused"
    );

    let _ = tick_at(&mut rig, LAPSE_AT + 2, vec![realm_head(SHARD, Fence(1))]);
    let sent = tick_at(
        &mut rig,
        LAPSE_AT + 3,
        vec![promote_msg(Fence(2), NodeId(99))],
    );
    assert_eq!(
        (
            walker_authority(&rig),
            to_orch(&sent).contains(&promote_ack),
            rig.world.resource::<StubStats>().promotes_confirmed,
        ),
        (Authority::Owned { fence: Fence(2) }, true, 1),
        "(the copy, acknowledged, promotes confirmed): the promote after the resume flips the copy"
    );
}

/// The hull's place, if the realm holds it.
fn hull_place(rig: &Rig) -> Option<LatticePos> {
    rig.world
        .resource::<MovingChildren>()
        .motion_of(hull())
        .map(|m| m.place())
}

/// ★ G-PAUSE-LATE (F8-3; found while the gates were written, the step 1 plan's §3.92 item 8): a hull comes into the realm
/// (fence 7), leaves it (fence 8) and comes back (fence 9), and the realm pauses with the hull's lease at fence 9. A late
/// Demote at fence 8 and a late copy of the first envelope at fence 7 come while the realm is paused, and a late re-home
/// at fence 9 comes after its resume, before the hull's own head. None of them releases the hull or places it again: a
/// paused hull is held at its paused fence as a held one is at its lease (slice 2's D1). A Demote of a newer hand-over at
/// fence 10 releases it. Predicted before the cure: FAILS at the late Demote (it released the paused hull, and no shard
/// held it). Example: a cargo ship flies from the galaxy into System 7, out and back in; System 7's computer is cut off,
/// and a copy of the old Demote comes when the link comes back; the ship stays in System 7.
#[test]
fn g_pause_late_a_late_step_leaves_a_paused_hull_where_it_is() {
    let mut rig = holding_rig(system_kind());
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    let named = |fence: Fence| head(DirectoryKey::Ship(ship()), SHARD, fence);
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 1,
        vec![
            hull_envelope(ship(), TransferId(51), Fence(7), 300.0),
            named(Fence(7)),
        ],
    );
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 2,
        vec![ship_demote(TransferId(52), Fence(8))],
    );
    let _ = tick_at(
        &mut rig,
        GRANT_AT + 3,
        vec![
            hull_envelope(ship(), TransferId(53), Fence(9), 500.0),
            named(Fence(9)),
        ],
    );
    ticks(&mut rig, GRANT_AT + 4, LAPSE_AT);
    let held = hull_place(&rig);
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.exterior_adopted,
            stats.exterior_released,
            hull_leases(&rig),
            held.is_some()
        ),
        (2, 1, (Some(Fence(9)), None), true),
        "precondition: the hull came, left and came back at fence 9, and the realm paused with it"
    );

    let sent = tick_at(
        &mut rig,
        LAPSE_AT + 1,
        vec![ship_demote(TransferId(52), Fence(8))],
    );
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.demotes_late,
            stats.exterior_released,
            hull_leases(&rig),
            hull_place(&rig) == held,
            to_orch(&sent).contains(&InterShardFlow::SagaAck(TransferControlAck::DemoteAck {
                transfer: TransferId(52)
            })),
        ),
        (1, 1, (Some(Fence(9)), None), true, true),
        "(a) (late Demotes, releases, the hull's leases, the hull at its place, acknowledged): the late Demote releases \
         nothing"
    );

    rig.world.insert_resource(AppliedSteps::default());
    let sent = tick_at(
        &mut rig,
        LAPSE_AT + 2,
        vec![hull_envelope(ship(), TransferId(51), Fence(7), 300.0)],
    );
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.exterior_envelopes_late,
            stats.exterior_adopted,
            hull_leases(&rig),
            hull_place(&rig) == held,
            acked(&sent, TransferId(51)),
        ),
        (1, 2, (Some(Fence(9)), None), true, true),
        "(b) (late envelopes, adopts, the hull's leases, the hull at its place, acknowledged): the late envelope adopts \
         nothing"
    );

    let _ = tick_at(&mut rig, LAPSE_AT + 3, vec![realm_head(SHARD, Fence(1))]);
    let _ = tick_at(
        &mut rig,
        LAPSE_AT + 4,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::ReHome(ReHomeCmd {
                transfer: TransferId(54),
                universe_epoch: vd_core::EpochId(1),
                subject: DirectoryKey::Ship(ship()),
                new_fence: Fence(9),
                step_id: RE_HOME_STEP,
                state: ReHomeState::PoseAndState {
                    pose: hull_pose(900.0),
                    state: hull_bytes(hull()),
                },
                source: NodeId(77),
            }),
        )],
    );
    let stats = rig.world.resource::<StubStats>().clone();
    assert_eq!(
        (
            stats.re_homes_late,
            stats.realm_resumed,
            hull_leases(&rig),
            hull_place(&rig) == held,
        ),
        (1, 1, (Some(Fence(9)), None), true),
        "(c) (late re-homes, resumes, the hull's leases, the hull at its place): the late re-home lands nothing"
    );

    let _ = tick_at(
        &mut rig,
        LAPSE_AT + 5,
        vec![ship_demote(TransferId(55), Fence(10))],
    );
    assert_eq!(
        (
            rig.world.resource::<StubStats>().exterior_released,
            hull_leases(&rig),
            hull_place(&rig),
        ),
        (2, (None, None), None),
        "(d) (releases, the hull's leases, the hull): the Demote of a newer hand-over releases the paused hull"
    );
}

/// The second walker of G-PAUSE-PICTURE, and its session.
fn other_walker() -> EntityId {
    EntityId::pack(EntityKind::Player, 10, 2, 62)
}

const OTHER: SessionId = SessionId(0xAB);

/// The local tick of the resume in G-PAUSE-PICTURE.
const RESUME_AT: u64 = LAPSE_AT + 10;

/// G-PAUSE-PICTURE's realm: [`holding_rig`] with two walkers 5 m apart, each the other's observer.
fn picture_rig(kind: NodeKind) -> Rig {
    let mut rig = holding_rig(kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    insert_owned_dot(&mut rig, SESSION, walker(), WALKS_AT);
    insert_owned_dot(
        &mut rig,
        OTHER,
        other_walker(),
        WALKS_AT + DVec3::new(5.0, 0.0, 0.0),
    );
    rig
}

/// What the shard told its gateway at one tick: the walkers that its frames carried, and the walkers that a notice said
/// left a session's interest (each list sorted, without repeats; ★ since F8-16c, rule B-2, no shard says such a notice).
fn picture_of(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> (Vec<EntityId>, Vec<EntityId>) {
    let mut rows = entity_rows_to_gateway(sent);
    rows.sort();
    rows.dedup();
    let mut left: Vec<EntityId> = sent
        .iter()
        .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control))
        .filter_map(
            |(_, _, bytes)| match postcard::from_bytes::<ShardToGateway>(bytes) {
                Ok(ShardToGateway::EntityOutOfInterest { entity, .. }) => Some(entity),
                _ => None,
            },
        )
        .collect();
    left.sort();
    left.dedup();
    (rows, left)
}

/// Both walkers, sorted.
fn both_walkers() -> Vec<EntityId> {
    let mut both = vec![walker(), other_walker()];
    both.sort();
    both
}

/// The read of the second walker's own head.
fn other_read() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Entity(other_walker()),
    })
}

/// G-PAUSE-PICTURE's realm from its grant to its resume at [`RESUME_AT`]: the frames carry both walkers while the realm
/// holds its lease, and none flows while it is paused. The messages of the resume's tick.
fn picture_to_the_resume(rig: &mut Rig, name: &str) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let sent = tick_at(rig, GRANT_AT + 1, vec![]);
    assert_eq!(
        picture_of(&sent),
        (both_walkers(), vec![]),
        "{name}: (rows, left) while the realm holds its lease"
    );
    ticks(rig, GRANT_AT + 2, LAPSE_AT);
    assert!(
        rig.world.resource::<RealmPause>().is_paused(),
        "{name}: the lapse pauses the realm"
    );
    for t in LAPSE_AT + 1..RESUME_AT {
        let sent = tick_at(rig, t, vec![]);
        assert_eq!(
            picture_of(&sent),
            (vec![], vec![]),
            "{name}: (rows, left) at the paused tick {t}"
        );
    }
    tick_at(rig, RESUME_AT, vec![realm_head(SHARD, Fence(1))])
}

/// One run of G-PAUSE-PICTURE (a) on a shard of the kind `kind`.
fn picture_run(kind: NodeKind, name: &str) {
    let mut rig = picture_rig(kind);
    let sent = picture_to_the_resume(&mut rig, name);
    let reads = to_orch(&sent);
    assert_eq!(
        (
            picture_of(&sent),
            reads.contains(&walker_read()),
            reads.contains(&other_read()),
        ),
        ((vec![], vec![]), true, true),
        "{name}: (a) ((rows, left), the reads of the two walkers' heads) at the resume's tick: the picture waits for the \
         copies' own answers, and each copy asks"
    );
    let sent = tick_at(
        &mut rig,
        RESUME_AT + 1,
        vec![
            head(DirectoryKey::Entity(walker()), SHARD, Fence(1)),
            head(DirectoryKey::Entity(other_walker()), SHARD, Fence(1)),
        ],
    );
    assert_eq!(
        (
            picture_of(&sent),
            rig.world.resource::<StubStats>().frames_held_for_copies,
        ),
        ((both_walkers(), vec![]), 1),
        "{name}: (a) ((rows, left), the ticks whose frames waited) at the answers' tick: one frame carries both walkers \
         again, and no notice says that one left"
    );
}

/// ★ G-PAUSE-PICTURE (a) (the step 1 plan's §3.92 item 8; written before its run): after the realm's resume no frame and
/// no notice leaves the shard until the paused copies' own heads answer; then one frame carries them again. Example: the
/// galaxy's computer comes back after an outage of 6 s; no client sees the galaxy's players vanish and come back.
#[test]
fn g_pause_picture_the_frames_wait_for_the_copies_own_answers_on_two_shard_kinds() {
    picture_run(system_kind(), "a star system's shard");
    picture_run(planet_kind(), "a planet's shard");
}

/// ★ G-PAUSE-PICTURE (b): the wait ends one cadence after the resume, and a copy that has no answer then leaves the
/// picture (it may be a zombie) until its answer comes.
#[test]
fn g_pause_picture_the_wait_ends_one_cadence_after_the_resume() {
    let mut rig = picture_rig(system_kind());
    let _ = picture_to_the_resume(&mut rig, "bound");
    let sent = tick_at(
        &mut rig,
        RESUME_AT + 1,
        vec![head(DirectoryKey::Entity(walker()), SHARD, Fence(1))],
    );
    assert_eq!(
        picture_of(&sent),
        (vec![], vec![]),
        "(b) (rows, left) at the first answer's tick: the second copy still waits"
    );
    let sent = tick_at(&mut rig, RESUME_AT + RECHECK, vec![]);
    let stats = rig.world.resource::<StubStats>();
    assert_eq!(
        (
            picture_of(&sent),
            stats.frames_held_for_copies,
            stats.picture_wait_ended_unanswered,
        ),
        ((vec![walker()], vec![]), 2, 1),
        "(b) ((rows, left), the ticks whose frames waited, the waits that ended unanswered) one cadence after the resume \
         (★ RESTATED by F8-16c, rule B-2: no notice says that a figure left one player's reach)"
    );
}

/// ★ G-PAUSE-PICTURE (c): a paused copy whose head answers with no record (its player logged out during the outage) goes,
/// and it leaves the paused list, so no recheck reads its head again.
#[test]
fn g_pause_picture_a_paused_copy_with_no_record_leaves_the_paused_list() {
    let mut rig = picture_rig(system_kind());
    let _ = picture_to_the_resume(&mut rig, "no record");
    let _ = tick_at(
        &mut rig,
        RESUME_AT + 1,
        vec![
            head(DirectoryKey::Entity(walker()), SHARD, Fence(1)),
            no_record(DirectoryKey::Entity(other_walker())),
        ],
    );
    let mut reads_again = false;
    for t in RESUME_AT + 2..=RESUME_AT + 2 * RECHECK {
        reads_again |= to_orch(&tick_at(&mut rig, t, vec![])).contains(&other_read());
    }
    assert_eq!(
        (
            pause_of(&rig).1,
            rig.world.resource::<Dots>().0.contains_key(&OTHER),
            reads_again,
        ),
        (BTreeSet::new(), false, false),
        "(c) (the paused list, whether the second copy stays, whether a recheck reads its head)"
    );
}

/// One case of G-TOMB-PAUSED on a shard of the kind `kind`: the walker's paused copy meets the head of another holder at a
/// newer fence after the resume, with the walker's own crossing in flight here at that head where `latched` (★ CORRECTED
/// by F8-16a: its record left here, as at every committed crossing), and required gone at that head. The realm's own head
/// confirms its lease at each tick after the resume, so the realm does not pause again (★ CORRECTED after the gate's first
/// run: the rig's lease lapsed again past its grace, and no pass of F7-9 runs in a pause, item 8a (ix)). Returns whether
/// the copy is in the book at the last tick of the rows' life W after the head, and at the tick after it.
fn tomb_paused_run(kind: NodeKind, latched: bool) -> (bool, bool) {
    let mut rig = pause_rig(kind);
    rig.world.resource_mut::<StubConfig>().rows_life_ticks = WAIT_TICKS;
    let _ = walk_to_the_lapse(&mut rig, "G-TOMB-PAUSED");
    let _ = tick_at(&mut rig, LAPSE_AT + 1, vec![realm_head(SHARD, Fence(1))]);
    if latched {
        let _ = rig
            .world
            .resource_mut::<RequestInFlight>()
            .0
            .insert(walker(), TransferId(9));
        let mut dots = rig.world.resource_mut::<Dots>();
        let dot = dots.0.get_mut(&SESSION).expect("the walker's copy");
        let record = dot.pose;
        assert!(crate::stub::kinds::hand_over(dot, &record).is_some());
    }
    let fenced_at = LAPSE_AT + 2;
    let _ = tick_at(
        &mut rig,
        fenced_at,
        vec![
            realm_head(SHARD, Fence(1)),
            head(DirectoryKey::Entity(walker()), DEST_NODE, Fence(2)),
        ],
    );
    assert_eq!(
        (
            walker_authority(&rig),
            rig.world.resource::<StubStats>().paused_copies_fenced,
        ),
        (
            Authority::Ghost {
                source_fence: Fence(2),
                since_tick: TickId(fenced_at),
            },
            1,
        ),
        "G-TOMB-PAUSED: the head of another holder at a newer fence fences the paused copy"
    );
    assert!(
        rig.world.resource::<RequestInFlight>().0.is_empty(),
        "G-TOMB-PAUSED: the head ends the crossing that was in flight here"
    );
    for t in fenced_at + 1..fenced_at + u64::from(WAIT_TICKS) {
        let _ = tick_at(&mut rig, t, vec![realm_head(SHARD, Fence(1))]);
    }
    let before = rig.world.resource::<Dots>().0.contains_key(&SESSION);
    let _ = tick_at(
        &mut rig,
        fenced_at + u64::from(WAIT_TICKS),
        vec![realm_head(SHARD, Fence(1))],
    );
    (
        before,
        rig.world.resource::<Dots>().0.contains_key(&SESSION),
    )
}

/// ★ F7-9's G-TOMB-PAUSED (the step 1 plan's §3.105 item 9, correction B; ADDED after the build's first runs, written
/// before its run): the rule at a paused copy's own head (fact (c1)) fences the walker's paused copy after the resume.
/// Two cases on a star system's and a planet's shard kind with equal readings (HR4), with the rows' life W: (a) no
/// crossing of the walker in flight here: the copy holds nothing of its thing, and it leaves W ticks after the head,
/// (true, false); (b) the walker's own crossing in flight here at the head: the copy is the seam copy of that crossing,
/// which the destination's band exit ends, and it does not leave by this rule, (true, true). Predicted on the build
/// before correction B: (a) PASSES, (b) FAILS ((true, false): the seam copy leaves at W). Example: the orchestrator took
/// a walker from a cut-off System 7 into the planet; System 7's paused copy leaves 256 ticks after its head names the
/// planet, unless the walker's own crossing from System 7 was in flight there.
#[test]
fn g_tomb_paused_a_fenced_paused_copy_leaves_unless_its_own_crossing_was_in_flight() {
    let readings = [system_kind(), planet_kind()]
        .map(|kind| [false, true].map(|latched| tomb_paused_run(kind, latched)));
    assert_eq!(
        readings,
        [[(true, false), (true, true)]; 2],
        "(a star system's shard kind, a planet's) x ((a) no crossing in flight, (b) its own crossing in flight) x (here \
         at the last tick of W, here after W)"
    );
}

/// When the input slot of a body with no client comes, beside the pause of its realm.
#[derive(Clone, Copy, Debug)]
enum Joins {
    BeforeThePause,
    WhileItIsPaused,
    BehindTheResume,
}

/// One story of G-PAUSE-JOIN on a shard of the kind `kind`: the copies of the player at its end, each by its session, with
/// its authority and the last input that it heard, and the players that the pause still names.
fn joins_beside_a_pause(
    kind: NodeKind,
    joins: Joins,
) -> (Vec<(SessionId, Authority, Option<u64>)>, usize) {
    let mut rig = holding_rig(kind);
    let key = DirectoryKey::Entity(SUBJECT);
    let landed = re_home_and_head(Fence(2), DEST_OWNER, key);
    let _ = tick_at(&mut rig, GRANT_AT + 1, landed);
    let comes_at = match joins {
        Joins::BeforeThePause => GRANT_AT + 3,
        Joins::WhileItIsPaused => LAPSE_AT + 3,
        Joins::BehindTheResume => RESUME_AT + 1,
    };
    for t in GRANT_AT + 2..=RESUME_AT + 5 {
        let slot = (t == comes_at).then(|| open_input_slot_f(SESSION, GATEWAY, 5, Fence(1)));
        let realm_lives = (t == RESUME_AT).then(|| realm_head(SHARD, Fence(1)));
        let is_ours = (t == RESUME_AT + 2).then(|| head(key, SHARD, Fence(2)));
        let stick = (t == RESUME_AT + 4).then(|| input_msg(6, Fence(1), STICK, [0.0, 0.0]));
        let words = [slot, realm_lives, is_ours, stick];
        let _ = tick_at(&mut rig, t, words.into_iter().flatten().collect());
        assert_eq!(
            rig.world.resource::<RealmPause>().is_paused(),
            (LAPSE_AT..RESUME_AT).contains(&t),
            "{joins:?}: the realm pauses from its lapse to its head's answer"
        );
    }
    let copies = rig.world.resource::<Dots>().0.copies_of(SUBJECT);
    let copies = copies.map(|(session, dot)| (session, dot.authority, dot.last_applied_seq));
    (copies.collect(), pause_of(&rig).1.len())
}

/// ★ G-PAUSE-JOIN (F8-16c, rule B-8; rulings PH30, PH42 and PH83; the step 1 plan's §3.125; D-PHYS-1 (mmmmmmmmmmmmm); FOUND by
/// the sweep of random faults with hangs, seed 0x15eed00496; written before its run): a re-home landed a player's body with
/// no client, and the realm pauses. The player's input slot comes and takes the body: before the pause, in it, or behind
/// the realm's resume, before the body's own head answers. That head names this shard. Required, each time: the player has
/// one copy here, under the player's session; it is owned at its fence; and its stick is heard.
///
/// PREDICTED on the text before: the slot before the pause PASSES; the other two FAIL (the copy stays paused for good, and
/// no stick moves it).
///
/// **Example.** A player walks from System 7 into the planet, and the planet's computer dies. The player comes back to
/// System 7 with no client yet. Then the cable of System 7 to the orchestrator is out for some seconds, and the gateway
/// brings the stick there in that time. The cable is whole again, and `W` moves the player. Before, the player stood still
/// until the log-out.
#[test]
fn g_pause_join_a_body_whose_slot_comes_in_a_pause_obeys_its_stick_behind_it() {
    let lives = vec![(SESSION, Authority::Owned { fence: Fence(2) }, Some(6))];
    let mut stand = Vec::new();
    for kind in [planet_kind(), system_kind()] {
        for joins in [
            Joins::BeforeThePause,
            Joins::WhileItIsPaused,
            Joins::BehindTheResume,
        ] {
            let (copies, named) = joins_beside_a_pause(kind, joins);
            println!("[G-PAUSE-JOIN] reading: {joins:?}: {copies:?}, still named {named}");
            stand.extend(((&copies, named) != (&lives, 0)).then_some(joins));
        }
    }
    assert!(stand.is_empty(), "the player stands for good: {stand:?}");
}

/// ★ G-PAUSE-COST (the step 1 plan's §3.92 item 4; a reading, `#[ignore]`, run alone in a release build): one realm with
/// 10 000 loose things (half at rest), 1 000 walkers and 100 hulls pauses and resumes. Predicted: the pause and the resume
/// each under 20 ms, once; a tick while paused under 0.1 ms. The tick before the lapse is printed beside them.
/// ★ CORRECTED BEFORE ITS SECOND RUN (§3.92 item 8; the first form FAILED AS WRITTEN, no bound widened): the timed
/// region is the shard's tick alone (the book's check after each tick is this test's own instrument: it rebuilt two
/// indexes over the 10 000 loose things, 0.121 of a paused tick's 0.122 ms); and the resume's claim reads its own
/// cost, the resume's tick at most the tick after it plus 20 ms (at this load a plain tick costs 148 to 198 ms by the
/// older interest fold).
#[test]
#[ignore = "a timing reading: cargo test --release -p vd-sim g_pause_cost -- --ignored --nocapture"]
#[allow(clippy::disallowed_methods)] // a timing reading: the wall clock is its instrument
fn g_pause_cost_the_pause_and_the_resume_of_a_crowded_realm() {
    let mut rig = holding_rig(system_kind());
    let mut regions = vec![
        root_region(),
        region(PARENT_REALM, Some(ROOT_REALM), DVec3::ZERO, 100_000.0),
        region(OWN_REALM, Some(PARENT_REALM), DVec3::ZERO, 50_000.0),
    ];
    let hulls: Vec<RealmId> = (0..100_u32)
        .map(|i| RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 6200 + u64::from(i), 0)))
        .collect();
    for (i, hull) in hulls.iter().enumerate() {
        let berth = DVec3::new(-20_000.0 + 400.0 * i as f64, -10_000.0, 0.0);
        regions.push(region(*hull, Some(OWN_REALM), berth, 20.0));
    }
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(regions).with_own_realm(OWN_REALM);
    for hull in &hulls {
        rig.world
            .resource_mut::<ExteriorAuthority>()
            .0
            .insert(*hull, Fence(1));
        drive_hull(&mut rig, *hull, DVec3::ZERO, HULL_VEL);
    }
    for i in 0..1_000_u32 {
        let at = DVec3::new(-20_000.0 + 40.0 * f64::from(i), 10_000.0, 0.0);
        insert_owned_dot(
            &mut rig,
            SessionId(10_000 + u128::from(i)),
            EntityId::pack(EntityKind::Player, 10, 6200 + u64::from(i), 1),
            at,
        );
    }
    for i in 0..10_000_u32 {
        let entity = EntityId::pack(EntityKind::Debris, 1, 62_000 + u64::from(i), 1);
        let at = DVec3::new(-20_000.0 + 4.0 * f64::from(i), 0.0, 1_000.0);
        let vel = if i % 2 == 0 { FLOAT_VEL } else { DVec3::ZERO };
        let_go(&mut rig, entity, at, vel);
        if i % 2 == 1 {
            rig.world
                .resource_mut::<OwnedTransients>()
                .rest(entity, Vec::new());
        }
    }
    let timed = |rig: &mut Rig, t: u64, inbound: Vec<Inbound>| -> f64 {
        clocks(rig, t, 0);
        let start = std::time::Instant::now();
        let _ = rig.tick_with_no_check(inbound);
        start.elapsed().as_secs_f64() * 1.0e3
    };
    let median = |mut ms: Vec<f64>| -> f64 {
        ms.sort_by(f64::total_cmp);
        ms[ms.len() / 2]
    };
    let held = median(
        (GRANT_AT + 1..LAPSE_AT)
            .map(|t| timed(&mut rig, t, vec![]))
            .collect(),
    );
    let lapse = timed(&mut rig, LAPSE_AT, vec![]);
    assert!(rig.world.resource::<RealmPause>().is_paused());
    let paused = median(
        (LAPSE_AT + 1..LAPSE_AT + 21)
            .map(|t| timed(&mut rig, t, vec![]))
            .collect(),
    );
    let resume = timed(&mut rig, LAPSE_AT + 21, vec![realm_head(SHARD, Fence(1))]);
    let after = median(
        (LAPSE_AT + 22..LAPSE_AT + 27)
            .map(|t| timed(&mut rig, t, vec![]))
            .collect(),
    );
    println!(
        "G-PAUSE-COST: a tick that holds the lease {held:.3} ms (median of 5), the lapse's tick {lapse:.3} ms, a \
         paused tick {paused:.4} ms (median of 20), the resume's tick {resume:.3} ms, a tick after the resume {after:.3} \
         ms (median of 5; 1 000 copies wait for their heads)"
    );
    assert!(lapse < 20.0, "the pause's tick under 20 ms: {lapse:.3} ms");
    assert!(
        resume < after + 20.0,
        "the resume's tick at most the tick after it plus 20 ms: {resume:.3} ms against {after:.3} ms"
    );
    assert!(paused < 0.1, "a paused tick under 0.1 ms: {paused:.4} ms");
}
