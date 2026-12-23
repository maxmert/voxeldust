//! ★ F8-7, A PICTURE COPY WHOSE REGISTRAR CAN END IT NO MORE, AT ONE SHARD (ruling PH77; the step 1 plan's §3.107 item 4,
//! gates 1 to 5 and the reading 10; D-PHYS-1 (yyyyy), N2). Each prediction was written before its run (§3.107 item 4).
//!
//! A source keeps its copy of a player after its own demote (a retained ghost, the player's return target). Only the
//! registrar ends it. Where the registrar can end it no more, the copy asks for its thing's head once in each period of
//! the max grace, and a head that shows a newer holder, or its own fence past its reassign deadline, makes it a tombstone,
//! which leaves after the rows' life. A crossing that lands on a tombstone ends its life.
//!
//! **Example.** The galaxy's shard crashes and loses a player that walked in from System 7. System 7's copy of the player
//! asks for the player's head every 5 s, and once the galaxy's record ran past its deadline the copy leaves.

use super::*;
use crate::stub::stale_picture::{asks_at_beat, is_due};

/// The rig's renewal beat (ticks): the gates arm D-3's renewals at this cadence.
const BEAT: u64 = 10;

/// The rig's max self-fence grace (ticks): a picture copy asks once in each period of it.
const MAX_GRACE: u64 = 100;

/// The universe tick at the local tick 0 (the rig's clocks keep the universe this far ahead of the local tick).
const UNIVERSE_AT_0: u64 = 100;

/// The local tick of the source's demote of the player (the start tick of its picture copy).
const DEMOTE_AT: u64 = 20;

/// The local tick at which a head of the player comes in gates 2 to 4.
const HEAD_AT: u64 = 30;

/// Another node: the one that holds the player after it left this shard.
const ELSEWHERE: NodeId = NodeId(77);

/// The rig's config: the renewals at [`BEAT`] where `renewals`, the max grace [`MAX_GRACE`], the rows' life W
/// ([`WAIT_TICKS`]) and the hold's life `hold` (0 is inert).
fn picture_config(renewals: bool, hold: u32) -> StubConfig {
    StubConfig {
        lease_renew_interval_ticks: if renewals { BEAT } else { 0 },
        max_self_fence_grace_ticks: MAX_GRACE,
        rows_life_ticks: WAIT_TICKS,
        handoff_hold_ttl_ticks: hold,
        ..config()
    }
}

/// One tick of `rig` at the local tick `t` (the universe tick [`UNIVERSE_AT_0`] `+ t`), with `inbound`.
fn at(rig: &mut Rig, t: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    {
        let mut clock = rig.world.resource_mut::<ClockSample>();
        clock.local_tick = TickId(t);
        clock.universe_tick = UniverseTick(UNIVERSE_AT_0 + t);
    }
    rig.tick(inbound)
}

/// The source's order to demote the player at `fence` (the hand-over 7).
fn demote(fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer: TransferId(7),
            subject: DirectoryKey::Entity(SUBJECT),
            new_owner_fence: fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// A shard of the kind `kind` with `cfg` that holds its realm and the player's owned copy at fence 1. Where `demoted`,
/// the player's crossing (the hand-over 7) is in flight here, and the source's order demotes the player at fence 2 at
/// the local tick [`DEMOTE_AT`], so the copy is a picture copy. ★ CORRECTED after the first red run (§3.107 item 9): the
/// rig latched no crossing, so F7-9's rule took the order as one to a former holder, and the copy was a tombstone.
fn picture_rig(cfg: StubConfig, kind: NodeKind, demoted: bool) -> Rig {
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    rig.grant_realm();
    insert_owned_dot(&mut rig, SESSION, SUBJECT, DVec3::new(3.0, 0.0, 0.0));
    if demoted {
        rig.world
            .resource_mut::<RequestInFlight>()
            .0
            .insert(SUBJECT, TransferId(7));
    }
    let order: Vec<Inbound> = demoted.then(|| demote(Fence(2))).into_iter().collect();
    let _ = at(&mut rig, DEMOTE_AT, order);
    rig
}

/// The head of the player as the orchestrator answers it: `node` holds it at `fence`, its lease runs to the universe tick
/// `lease_expires`, and `locked` names a hand-over in flight.
fn player_head(node: NodeId, fence: Fence, lease_expires: u64, locked: bool) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(SUBJECT),
            record: Some(vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(node),
                fence,
                lease_expires: UniverseTick(lease_expires),
                in_transfer: locked.then_some(TransferId(9)),
            }),
        }),
    )
}

/// Whether `sent` holds an ask for the player's head toward the orchestrator.
fn asks_for_the_player(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> bool {
    let ask = InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Entity(SUBJECT),
    });
    sent.iter().any(|(to, _, bytes)| {
        (*to == ORCH) & (postcard::from_bytes::<InterShardFlow>(bytes).ok().as_ref() == Some(&ask))
    })
}

/// The player's copy at the rig's shard, if any.
fn the_copy(rig: &Rig) -> Option<Authority> {
    rig.world
        .resource::<Dots>()
        .0
        .values()
        .find(|d| d.entity == SUBJECT)
        .map(|d| d.authority)
}

/// The ticks from `from` to `to` (both included) with no inbound; the local ticks at which the shard asked for the
/// player's head.
fn ticks_asking(rig: &mut Rig, from: u64, to: u64) -> Vec<u64> {
    (from..=to)
        .filter(|t| asks_for_the_player(&at(rig, *t, vec![])))
        .collect()
}

/// What gates 2 to 4 read after a head at [`HEAD_AT`] and W + 1 more ticks: (whether the player's copy is still here,
/// the count of `stale_pictures_newer`, the count of `stale_pictures_lapsed`).
type AfterHead = (bool, u64, u64);

/// One case of gates 2 to 4: the rig of `cfg` on the kind `kind` with the picture copy, `head` at [`HEAD_AT`], then the
/// ticks to `HEAD_AT + W + 1`.
fn after_head(cfg: StubConfig, kind: NodeKind, head: Inbound) -> AfterHead {
    let mut rig = picture_rig(cfg, kind, true);
    assert!(
        matches!(
            the_copy(&rig),
            Some(Authority::Ghost {
                source_fence: Fence(2),
                ..
            })
        ),
        "the source's demote leaves its picture copy at fence 2"
    );
    let _ = at(&mut rig, HEAD_AT, vec![head]);
    let end = HEAD_AT + u64::from(WAIT_TICKS) + 1;
    let _ = ticks_asking(&mut rig, HEAD_AT + 1, end);
    let stats = rig.world.resource::<StubStats>();
    (
        the_copy(&rig).is_some(),
        stats.stale_pictures_newer,
        stats.stale_pictures_lapsed,
    )
}

/// ★ G-PICTURE-ASK (§3.107 item 4, gate 1; written before its run): the asks of a picture copy at the renewal beat.
/// - (i) The copy demoted at the local tick 20 asks at the beats 120, 220 and 320 and at no other tick to 400, on a star
///   system's and a planet's shard kind (HR4).
/// - (ii) With the renewals off it asks nothing to the tick 400.
/// - (iii) With its hold open (a hold of 1 000 ticks) it asks nothing to the tick 400.
/// - (iv) A copy in a life as a tombstone asks nothing.
/// - (v) While the realm is paused it asks nothing.
///
/// PREDICTED on the scaffold: (i) FAILS (no ask), (ii) to (v) PASS. After the build: all PASS.
#[test]
fn g_picture_ask_a_picture_copy_asks_once_in_each_period_of_the_max_grace() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = picture_rig(picture_config(true, 0), kind, true);
        assert_eq!(
            ticks_asking(&mut rig, DEMOTE_AT + 1, 400),
            vec![120, 220, 320],
            "(i) one ask in each period of the max grace, from its first period"
        );
    }
    let mut off = picture_rig(picture_config(false, 0), system_kind(), true);
    assert_eq!(
        ticks_asking(&mut off, DEMOTE_AT + 1, 400),
        Vec::<u64>::new(),
        "(ii) no ask with the renewals off"
    );
    let mut drawn = picture_rig(picture_config(true, 1_000), system_kind(), true);
    assert_eq!(
        ticks_asking(&mut drawn, DEMOTE_AT + 1, 400),
        Vec::<u64>::new(),
        "(iii) no ask while the hold draws the copy"
    );
    let mut tomb = picture_rig(picture_config(true, 0), system_kind(), true);
    {
        let mut dots = tomb.world.resource_mut::<Dots>();
        let state = crate::stub::waiting::TombState::of(&dots.0[&SESSION]);
        dots.1.tombs.start(SESSION, state, DEMOTE_AT);
    }
    assert_eq!(
        ticks_asking(&mut tomb, DEMOTE_AT + 1, 200),
        Vec::<u64>::new(),
        "(iv) no ask from a tombstone"
    );
    // The pause is armed after the demote (a realm whose lease is not confirmed for 5 ticks pauses), so the copy is a
    // picture copy when the realm pauses at the local tick 21.
    let mut paused = picture_rig(picture_config(true, 0), system_kind(), true);
    {
        let mut cfg = paused.world.resource_mut::<StubConfig>();
        cfg.realm_recheck_interval = 2;
        cfg.self_fence_grace_ticks = 5;
    }
    let asked = ticks_asking(&mut paused, DEMOTE_AT + 1, 400);
    assert!(
        paused
            .world
            .resource::<crate::stub::pause::RealmPause>()
            .is_paused(),
        "(v) the realm is paused (its lease is not confirmed past the grace)"
    );
    assert_eq!(
        asked,
        Vec::<u64>::new(),
        "(v) no ask while the realm is paused"
    );
}

/// ★ G-PICTURE-NEWER (§3.107 item 4, gate 2; written before its run): a head of the player that names another node at
/// fence 3 with no lock comes at the local tick 30, and W + 1 ticks later the copy is gone, counted by
/// `stale_pictures_newer` once. The same head locked, and a head at the copy's own fence 2 with a live lease, leave the
/// copy. Each case on a star system's and a planet's shard kind with equal readings (HR4).
///
/// PREDICTED on the scaffold: the first case FAILS (the copy stays), the two others PASS. After the build: all PASS.
#[test]
fn g_picture_newer_a_head_of_a_newer_holder_makes_the_copy_a_tombstone() {
    let mut readings = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let newer = after_head(
            picture_config(true, 0),
            kind,
            player_head(ELSEWHERE, Fence(3), 10_000, false),
        );
        let locked = after_head(
            picture_config(true, 0),
            kind,
            player_head(ELSEWHERE, Fence(3), 10_000, true),
        );
        let same = after_head(
            picture_config(true, 0),
            kind,
            player_head(ELSEWHERE, Fence(2), 10_000, false),
        );
        assert_eq!(
            newer,
            (false, 1, 0),
            "a newer holder: the copy leaves after W"
        );
        assert_eq!(locked, (true, 0, 0), "a locked head changes nothing");
        assert_eq!(
            same,
            (true, 0, 0),
            "a live head at the copy's own fence changes nothing"
        );
        readings.push((newer, locked, same));
    }
    assert_eq!(
        readings[0], readings[1],
        "the same readings on both kinds (HR4)"
    );
}

/// ★ G-PICTURE-LAPSED (§3.107 item 4, gate 3; written before its run): a head at the copy's own fence 2 that names another
/// node, whose lease ended more than the max grace before the shard's universe tick, comes at the local tick 30, and W +
/// 1 ticks later the copy is gone, counted by `stale_pictures_lapsed` once. The same head with the renewals off, and a
/// lease within its deadline, leave the copy. Each case on both kinds with equal readings (HR4).
///
/// PREDICTED on the scaffold: the first case FAILS, the two others PASS. After the build: all PASS.
#[test]
fn g_picture_lapsed_a_head_past_its_deadline_makes_the_copy_a_tombstone() {
    // The universe tick at the head is 130; a lease that ended at 29 has its deadline at 129.
    let ended = UNIVERSE_AT_0 + HEAD_AT - MAX_GRACE - 1;
    let mut readings = Vec::new();
    for kind in [system_kind(), planet_kind()] {
        let lapsed = after_head(
            picture_config(true, 0),
            kind,
            player_head(ELSEWHERE, Fence(2), ended, false),
        );
        let off = after_head(
            picture_config(false, 0),
            kind,
            player_head(ELSEWHERE, Fence(2), ended, false),
        );
        let live = after_head(
            picture_config(true, 0),
            kind,
            player_head(ELSEWHERE, Fence(2), ended + 1, false),
        );
        assert_eq!(
            lapsed,
            (false, 0, 1),
            "a lapsed registrar: the copy leaves after W"
        );
        assert_eq!(
            off,
            (true, 0, 0),
            "with the renewals off a lease is no fact"
        );
        assert_eq!(
            live,
            (true, 0, 0),
            "a lease at its deadline changes nothing"
        );
        readings.push((lapsed, off, live));
    }
    assert_eq!(
        readings[0], readings[1],
        "the same readings on both kinds (HR4)"
    );
}

/// ★ G-PICTURE-HOLD (§3.107 item 4, gate 4; written before its run): with the hold open (1 000 ticks), a head of a newer
/// holder comes at the local tick 30; W + 1 ticks later the copy is still there. PREDICTED: PASS on the scaffold and after
/// the build (control (6) makes it fail).
#[test]
fn g_picture_hold_a_copy_that_its_hold_draws_stays() {
    let held = after_head(
        picture_config(true, 1_000),
        system_kind(),
        player_head(ELSEWHERE, Fence(3), 10_000, false),
    );
    assert_eq!(held, (true, 0, 0), "a drawn copy is no picture copy");
}

/// ★ G-CROSSING-ENDS-TOMB (§3.107 item 4, gate 5; written before its run): the player's owned copy at fence 1 meets a head
/// that names another node at fence 2 at the local tick 30, so F7-4's stale rule makes it a ghost and starts its life as
/// a tombstone. A return's crossing at fence 3 lands on it at W − 2 ticks later, and its promote at fence 3 comes at W +
/// 2. The copy is owned at fence 3 at the end. On a star system's and a planet's shard kind (HR4).
///
/// PREDICTED on `61235d27` (the scaffold): FAILS (the tombstone left at W, and the promote found no copy). After the
/// build: PASSES.
#[test]
fn g_crossing_ends_tomb_a_return_keeps_the_tombstone_that_it_lands_on() {
    for kind in [system_kind(), planet_kind()] {
        let mut rig = picture_rig(picture_config(true, 0), kind, false);
        let _ = at(
            &mut rig,
            HEAD_AT,
            vec![player_head(ELSEWHERE, Fence(2), 10_000, false)],
        );
        assert!(
            matches!(
                the_copy(&rig),
                Some(Authority::Ghost {
                    source_fence: Fence(2),
                    ..
                })
            ),
            "F7-4's stale rule made the copy a ghost of its new holder"
        );
        let w = u64::from(WAIT_TICKS);
        let _ = ticks_asking(&mut rig, HEAD_AT + 1, HEAD_AT + w - 3);
        let _ = at(
            &mut rig,
            HEAD_AT + w - 2,
            vec![crossing_msg(TransferId(7), Fence(3), crossing_pose())],
        );
        let _ = ticks_asking(&mut rig, HEAD_AT + w - 1, HEAD_AT + w + 1);
        let _ = at(
            &mut rig,
            HEAD_AT + w + 2,
            vec![promote_msg(Fence(3), ELSEWHERE)],
        );
        assert_eq!(
            the_copy(&rig),
            Some(Authority::Owned { fence: Fence(3) }),
            "the return's promote found the copy that its crossing landed on"
        );
        assert_eq!(
            rig.world
                .resource::<StubStats>()
                .tombstones_ended_by_crossing,
            1
        );
    }
}

/// The schedule of the asks alone (§3.107 item 3 (a)): one beat in each period of the grace, from the first period on; a
/// grace of 0 is never due; a beat before the first period is not due.
#[test]
fn g_picture_ask_the_schedule() {
    let since = TickId(DEMOTE_AT);
    let due: Vec<u64> = (0..=400)
        .step_by(BEAT as usize)
        .filter(|t| is_due(since, TickId(*t), MAX_GRACE, BEAT))
        .collect();
    assert_eq!(due, vec![120, 220, 320]);
    assert!(
        !is_due(since, TickId(120), 0, BEAT),
        "a grace of 0 is never due"
    );
    assert!(
        !is_due(TickId(500), TickId(120), MAX_GRACE, BEAT),
        "a start after the beat is not due"
    );
}

/// ★ G-PICTURE-COST (§3.107 item 4, the reading 10; written before its run): the ask's pass at one beat over a book of
/// 10 000 copies: (i) all owned, (ii) all picture copies not yet due, (iii) all picture copies due. The mean of 100
/// passes, a release build. PREDICTED: (i) and (ii) at most 10 ns a copy; (iii) at most 200 ns a copy. ★ F8-13 (ruling
/// PH83; the step 1 plan's §3.114 part (c)): the question is one copy's now, and the beat's one pass asks it; this
/// reading asks it alone over the book.
#[test]
#[ignore = "a reading: run it alone in a release build"]
#[allow(clippy::disallowed_methods)] // a reading of the wall clock in a test alone, never in the game's code
fn g_picture_cost_the_beat_s_pass() {
    const COPIES: u64 = 10_000;
    const PASSES: u32 = 100;
    let cfg = picture_config(true, 0);
    let holds = HandoffHolds::default();
    let tombs = crate::stub::waiting::Tombstones::default();
    let book_of = |authority: Authority| -> crate::stub::CopyBook {
        (0..COPIES)
            .map(|i| {
                (
                    SessionId(u128::from(i) + 1),
                    slice6_dot(EntityId(u128::from(i) + 1), config().frame, authority),
                )
            })
            .collect()
    };
    let ghost = Authority::Ghost {
        source_fence: Fence(2),
        since_tick: TickId(DEMOTE_AT),
    };
    for (name, book, now) in [
        (
            "(i) owned",
            book_of(Authority::Owned { fence: Fence(1) }),
            120,
        ),
        ("(ii) not due", book_of(ghost), 110),
        ("(iii) due", book_of(ghost), 120),
    ] {
        let start = std::time::Instant::now();
        let mut asks = 0;
        for _ in 0..PASSES {
            let things: BTreeSet<EntityId> = book
                .iter()
                .filter_map(|(session, dot)| {
                    asks_at_beat(*session, dot, &holds, &tombs, TickId(now), &cfg)
                })
                .collect();
            asks = things.len();
        }
        let ns = start.elapsed().as_nanos() as f64 / f64::from(PASSES) / COPIES as f64;
        println!("[G-PICTURE-COST] {name}: {ns:.2} ns a copy, {asks} asks a pass");
    }
}
