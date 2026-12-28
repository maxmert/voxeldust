//! ★ F7-6, (rrrrr)'s cure AT ONE SHARD (ruling PH71; the step 1 plan's §3.101 items 3 (a) and 4, gates 3 and 4): a copy
//! whose input stops asks for its session's head, and a head with no record ends it as a log-out ends it.
//!
//! The game's client states its stick at each of its steps, so a copy whose stick is past its life is a copy whose input
//! stopped: its gateway died, its gateway paused it, or a link between them is cut. At each renewal beat such a copy asks
//! the directory for its session's head; the answer with no record ends the copy, and an answer with a record holds the
//! next ask to the first beat past the row's own reassign deadline.
//!
//! **Example.** A player's gateway dies. The orchestrator latches the gateway, and its reaper revokes the player's
//! session row; the planet's shard asks for the head of the session, gets no record, and the player's body leaves the
//! planet as at a log-out.

use super::*;

/// The rig's renewal beat (ticks): the gates arm D-3's renewals at this cadence.
const BEAT: u64 = 10;

/// The rig's max self-fence grace (ticks): the shard's local copy of D-3's number.
const MAX_GRACE: u64 = 100;

/// The universe tick at the local tick 0: the rig's clocks keep the universe tick this far ahead of the local tick (the
/// rig's grant and attach run at the universe tick 100, so the timeline never goes back).
const UNIVERSE_AT_0: u64 = 100;

/// Gate 3's last local tick.
const END: u64 = 380;

/// The rig's config with D-3's renewals at [`BEAT`] and the max grace [`MAX_GRACE`].
fn silent_config() -> StubConfig {
    StubConfig {
        lease_renew_interval_ticks: BEAT,
        max_self_fence_grace_ticks: MAX_GRACE,
        ..config()
    }
}

/// A shard of the kind `kind` with `cfg` that holds its realm, with a player logged in.
fn silent_rig(cfg: StubConfig, kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    rig.hears_the_clock();
    rig.grant_realm();
    let _ = rig.attach();
    rig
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

/// The number of `HeadRead { Session(SESSION) }` in `sent` toward the orchestrator.
fn session_asks(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> usize {
    asks_of(sent, SESSION)
}

/// The number of `HeadRead { Session(session) }` in `sent` toward the orchestrator.
fn asks_of(sent: &[(NodeId, MsgClass, Vec<u8>)], session: SessionId) -> usize {
    let ask = InterShardFlow::Directory(DirectoryOp::HeadRead {
        key: DirectoryKey::Session(session),
    });
    sent.iter()
        .filter(|(to, _, bytes)| {
            (*to == ORCH)
                & (postcard::from_bytes::<InterShardFlow>(bytes).ok().as_ref() == Some(&ask))
        })
        .count()
}

/// The head of the rig's session as the orchestrator answers it: `lease_expires` a universe tick, or no record.
fn session_head(lease_expires: Option<u64>) -> Inbound {
    session_head_of(SESSION, lease_expires)
}

/// The head of `session` as the orchestrator answers it: `lease_expires` a universe tick, or no record.
fn session_head_of(session: SessionId, lease_expires: Option<u64>) -> Inbound {
    let record = lease_expires.map(|expires| vd_wire::seams::directory::OwnerRecord {
        authority: AuthorityRef::Gateway(GATEWAY),
        fence: Fence(1),
        lease_expires: UniverseTick(expires),
        in_transfer: None,
    });
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Session(session),
            record,
        }),
    )
}

/// ★ A BODY WITH NO CLIENT (F4): the rig's copy as a re-home lands a player that no gateway names yet — keyed by its own
/// number (`session::clientless_key`), with the orchestrator in its gateway's place. Its key.
fn make_clientless(rig: &mut Rig) -> SessionId {
    let mut dots = rig.world.resource_mut::<Dots>();
    let mut dot = dots.0.remove(&SESSION).expect("the copy");
    dot.gateway = ORCH;
    let key = crate::stub::session::clientless_key(dot.entity);
    let _ = dots.0.insert(key, dot);
    key
}

/// The player's input of the full forward stick with the seq `seq`.
fn stick(seq: u64) -> Inbound {
    input_msg(seq, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])
}

/// Gate 3's timeline at the local tick `t`: an input at each tick 10..=40 and at 100; the session's head with a record
/// at 76 (its lease runs 40 ticks on), at 111 (the same), at 261 (its lease ran out at the local tick 250, its deadline
/// at 351) and at 361 (the same lease, past its deadline).
fn timeline(t: u64, seq: &mut u64) -> Vec<Inbound> {
    let mut inbound = Vec::new();
    if (10..=40).contains(&t) | (t == 100) {
        *seq += 1;
        inbound.push(stick(*seq));
    }
    let expires = match t {
        76 | 111 => Some(UNIVERSE_AT_0 + t + 40),
        261 | 361 => Some(UNIVERSE_AT_0 + 250),
        _ => None,
    };
    if let Some(expires) = expires {
        inbound.push(session_head(Some(expires)));
    }
    inbound
}

/// One run of gate 3's timeline on a rig of the kind `kind` with `cfg`; `prepare` runs before each tick (a gate's own
/// condition). The local ticks at which the copy asked, the copy's schedule at the end, and the shard's count of asks.
fn ask_run(cfg: StubConfig, kind: NodeKind, prepare: &dyn Fn(&mut Rig)) -> (Vec<u64>, TickId, u64) {
    let mut rig = silent_rig(cfg, kind);
    let mut seq = 0;
    let mut asked = Vec::new();
    for t in 2..=END {
        prepare(&mut rig);
        let inbound = timeline(t, &mut seq);
        let sent = at(&mut rig, t, inbound);
        asked.extend(std::iter::repeat_n(t, session_asks(&sent)));
    }
    let ask_at = rig.world.resource::<Dots>().0[&SESSION].session_ask_at;
    (
        asked,
        ask_at,
        rig.world.resource::<StubStats>().session_heads_asked,
    )
}

/// ★ G-SILENT-ASKS (F7-6; §3.101 item 4, gate 3; HR4 on two shard kinds, bit for bit). The renewal beat is 10 ticks and
/// the max grace 100. The player's input comes at each tick 10..=40, then stops; the answers come as [`timeline`] states.
/// PREDICTED before the run: on `956bd85d` FAILS (no ask); after the build the copy asks at the beats 50, 60 and 70 (its
/// stick is past its life, and no answer came), not from 80 to 100 (the answer at 76 holds the next ask to 217), at 110
/// (the input at 100 reset the schedule, and the stick is past its life again), at 260 (the answer at 111 held it to
/// 252), at 360 (the answer at 261 held it to 351), and at 370 and 380 (the answer at 361 came past the deadline, so it
/// holds the next ask one tick). The schedule at the end is 381, the count is 8, and the two kinds give the same
/// readings. ★ FAILED AS WRITTEN on the build: the copy also asked at the beat 10 (count 9), because the beat runs
/// before that tick's inbound and the copy had had no input since its login (its stick's instant is 0: fact (g)). The
/// behaviour is the design's; the prediction missed the order. CORRECTED: the ask at 10 is in the expected list.
///
/// **Example.** A player's gateway is cut off from the planet's shard. The player's copy asks for the session's head; the
/// directory still holds the row, so the copy waits until the row's deadline and asks again.
#[test]
fn g_silent_asks_a_silent_copy_asks_at_the_beat_and_its_answer_sets_the_next_ask() {
    let runs = [system_kind(), planet_kind()]
        .map(|kind| ask_run(silent_config(), kind, &|_: &mut Rig| {}));
    assert_eq!(
        runs[0],
        (
            vec![10, 50, 60, 70, 110, 260, 360, 370, 380],
            TickId(381),
            9
        ),
        "(the ticks of the asks, the schedule at the end, the count)"
    );
    assert_eq!(runs[0], runs[1], "G-IDENTICAL: the two kinds, bit for bit");
}

/// ★ G-SILENT-ASKS (gate 3), THE COPIES THAT ASK NOTHING: a copy whose input comes at each tick; a ghost (the copy was
/// demoted to a retained ghost); a copy named in `RequestInFlight` (its crossing is in flight); a departing copy (its
/// log-out is under way); a copy of a paused realm (the realm's lease lapsed at the tick 32, F8-3). PREDICTED before the
/// run: on `956bd85d` PASSES (nothing asks); after the build the same: no ask on either kind. ★ ADDED after the red runs
/// and before the build (the design's correction, §3.101 item 3 (a)), predicted and run on the scaffold first: a body
/// with no client (`make_clientless`) asks nothing either; on `956bd85d` PASSES, after the build the same. ★ FAILED AS
/// WRITTEN on the build: the paused realm's copy asked once, at the beat 10, before its first input and before the
/// realm's pause at 32 (the cause of gate 3's correction). CORRECTED: the paused copy's expected asks are `[10]`, and
/// none after its pause.
///
/// **Example.** A player steps through System 7's edge into the galaxy, and the player's gateway dies at that tick: the
/// copy in System 7 does not ask, because its hand-over decides where the player is.
#[test]
fn g_silent_asks_a_live_a_ghost_a_crossing_a_departing_and_a_paused_copy_ask_nothing() {
    for kind in [system_kind(), planet_kind()] {
        let mut live = silent_rig(silent_config(), kind);
        let mut asks = 0;
        for t in 2..=END {
            let sent = at(&mut live, t, vec![stick(t)]);
            asks += session_asks(&sent);
        }
        let ghost = {
            let mut rig = Rig::with_config_and_kind(silent_config(), kind);
            let _ = make_retained_ghost(&mut rig, Fence(2));
            let mut asked = 0;
            for t in 2..=END {
                asked += session_asks(&at(&mut rig, t, vec![]));
            }
            asked
        };
        let crossing = ask_run(silent_config(), kind, &|rig: &mut Rig| {
            let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
            let _ = rig
                .world
                .resource_mut::<RequestInFlight>()
                .0
                .insert(entity, TransferId(0x7F));
        });
        let departing = ask_run(silent_config(), kind, &|rig: &mut Rig| {
            let mut dots = rig.world.resource_mut::<Dots>();
            dots.0.get_mut(&SESSION).expect("the copy").departing = true;
            // ★ F7-9 (the step 1 plan's §3.105 item 8a (vii)): a departing copy is in the index of the copies that wait,
            // as the log-out puts it there.
            dots.1.waiting.join(SESSION, 0);
        });
        let paused = ask_run(
            // ★ F8-16c (the step 1 plan's §3.126, rule C-5): the rig's heads end at the tick 1 000, and the directory heard the
            // realm's renewal at the universe's tick of the grant.
            StubConfig {
                realm_recheck_interval: 1_000,
                self_fence_grace_ticks: 30,
                lease_ttl_ticks: 1_000 - UNIVERSE_AT_0,
                ..silent_config()
            },
            kind,
            &|_: &mut Rig| {},
        );
        let clientless = {
            let mut rig = silent_rig(silent_config(), kind);
            let key = make_clientless(&mut rig);
            let mut asked = 0;
            for t in 2..=END {
                asked += asks_of(&at(&mut rig, t, vec![]), key);
            }
            asked
        };
        assert_eq!(
            (asks, ghost, crossing.0, departing.0, paused.0, clientless),
            (0, 0, Vec::new(), Vec::new(), vec![10], 0),
            "(a live copy, a ghost, a copy that crosses, a departing copy, a paused copy, a body with no client) on \
             {kind:?}"
        );
    }
}

/// The reading of gate 4 on a rig of the kind `kind`: the player's input at the tick 10 alone (or also at 19, where
/// `again`), `prepare` at the tick 19, the session's head (`lease_expires` or no record) at the tick 20, then one tick.
/// Whether the copy is departing after the head; the `LeaseRevoke { Entity }` of the next tick at the copy's fence; the
/// shard's count of copies that a head ended.
fn end_run(
    kind: NodeKind,
    again: bool,
    lease_expires: Option<u64>,
    prepare: &dyn Fn(&mut Rig),
) -> (bool, usize, u64) {
    let mut rig = silent_rig(silent_config(), kind);
    let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
    let _ = at(&mut rig, 10, vec![stick(1)]);
    for t in 11..=18 {
        let _ = at(&mut rig, t, vec![]);
    }
    let again_input = if again { vec![stick(2)] } else { vec![] };
    let _ = at(&mut rig, 19, again_input);
    prepare(&mut rig);
    let _ = at(&mut rig, 20, vec![session_head(lease_expires)]);
    let departing = rig.world.resource::<Dots>().0[&SESSION].departing;
    let next = at(&mut rig, 21, vec![]);
    let revoke = InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
        key: DirectoryKey::Entity(entity),
        fence: Fence(1),
    });
    let revokes = next
        .iter()
        .filter(|(to, _, bytes)| {
            (*to == ORCH)
                & (postcard::from_bytes::<InterShardFlow>(bytes).ok().as_ref() == Some(&revoke))
        })
        .count();
    (
        departing,
        revokes,
        rig.world.resource::<StubStats>().sessions_ended_at_head,
    )
}

/// ★ G-SESSION-HEAD-ENDS (F7-6; §3.101 item 4, gate 4; HR4 on two shard kinds). A silent owned copy (its input at the
/// tick 10 alone) gets its session's head with no record at the tick 20. PREDICTED before the run: on `956bd85d` FAILS
/// (nothing ends: the copy is not departing, no revoke, the count 0); after the build the copy is departing, the next
/// tick sends one `LeaseRevoke { Entity, Fence(1) }`, and the count reads 1, on both kinds.
///
/// **Example.** A player's gateway dies, and the reaper revokes the player's session. The planet's shard asks for the
/// session's head, gets no record, and ends the player's copy as at a log-out.
#[test]
fn g_session_head_ends_a_silent_copy_whose_session_has_no_record() {
    for kind in [system_kind(), planet_kind()] {
        assert_eq!(
            end_run(kind, false, None, &|_: &mut Rig| {}),
            (true, 1, 1),
            "(departing, revokes at the next tick, the count) on {kind:?}"
        );
    }
}

/// ★ G-SESSION-HEAD-ENDS (gate 4), THE HEADS THAT END NOTHING: a head with a record (the lease runs to the universe tick
/// 500); a head with no record for a copy whose input came back at the tick 19; for a ghost; for a copy named in
/// `RequestInFlight`. PREDICTED before the run: on `956bd85d` PASSES (nothing ends); after the build the same: no copy is
/// departing, no revoke goes, and the count reads 0, on both kinds. ★ ADDED after the red runs and before the build (the
/// design's correction, §3.101 item 3 (a)), predicted and run on the scaffold first: a head with no record for the key
/// of a body with no client (no session row names that key) keeps the body; on `956bd85d` PASSES, after the build the
/// same.
///
/// **Example.** A player's link to the planet's shard was cut for a moment, and the session's head with no record comes
/// late, after the player's input came back: the copy is not ended.
#[test]
fn g_session_head_ends_nothing_for_a_record_a_live_input_a_ghost_or_a_crossing() {
    for kind in [system_kind(), planet_kind()] {
        let with_record = end_run(kind, false, Some(500), &|_: &mut Rig| {});
        let came_back = end_run(kind, true, None, &|_: &mut Rig| {});
        let crossing = end_run(kind, false, None, &|rig: &mut Rig| {
            let entity = rig.world.resource::<Dots>().0[&SESSION].entity;
            let _ = rig
                .world
                .resource_mut::<RequestInFlight>()
                .0
                .insert(entity, TransferId(0x7F));
        });
        let ghost = {
            let mut rig = Rig::with_config_and_kind(silent_config(), kind);
            let _ = make_retained_ghost(&mut rig, Fence(2));
            for t in 2..=19 {
                let _ = at(&mut rig, t, vec![]);
            }
            let _ = at(&mut rig, 20, vec![session_head(None)]);
            (
                rig.world.resource::<Dots>().0[&SESSION].departing,
                rig.world.resource::<StubStats>().sessions_ended_at_head,
            )
        };
        let clientless = {
            let mut rig = silent_rig(silent_config(), kind);
            let key = make_clientless(&mut rig);
            for t in 2..=19 {
                let _ = at(&mut rig, t, vec![]);
            }
            let _ = at(&mut rig, 20, vec![session_head_of(key, None)]);
            (
                rig.world
                    .resource::<Dots>()
                    .0
                    .get(&key)
                    .map(|dot| dot.departing),
                rig.world.resource::<StubStats>().sessions_ended_at_head,
            )
        };
        assert_eq!(
            (with_record, came_back, crossing, ghost, clientless),
            (
                (false, 0, 0),
                (false, 0, 0),
                (false, 0, 0),
                (false, 0),
                (Some(false), 0)
            ),
            "(a record, an input that came back, a copy that crosses, a ghost, a body with no client) on {kind:?}"
        );
    }
}

/// The wall time of `run`, in milliseconds.
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ THE COST OF THE SILENT WALK, A READING (F7-6; §3.101 item 5 (a); NOT A GATE; a release build on this Mac; its
/// prediction written before its run): one renewal beat's question to each copy ([`ask_at_beat`]) over 10 000 copies,
/// the median of five runs, in nanoseconds a copy and milliseconds a beat. ★ F8-13 (ruling PH83; the step 1 plan's
/// §3.114 part (c)): the beat's one pass asks it now; this reading asks it alone over the book:
/// - EVERY INPUT LIVE (each stick held at the beat): no ask. PREDICTED: 2 to 20 ns a copy, so 0.02 to 0.2 ms a beat.
/// - EVERY COPY SILENT AND DUE (the first beat after a gateway's death): 10 000 asks. PREDICTED: 5 to 50 ns a copy, so
///   0.05 to 0.5 ms for that one beat.
///
/// **Example.** A planet's shard holds 10 000 players; the walk runs at each renewal beat (each 10 ticks at 20 Hz).
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_the_silent_walk -- --ignored --nocapture`
///
/// [`ask_at_beat`]: crate::stub::silent_copy::ask_at_beat
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::cast_precision_loss)]
fn reading_the_cost_of_the_silent_walk() {
    const COPIES: u64 = 10_000;
    const NOW: u64 = 1_000;
    let cfg = silent_config();
    let life = crate::stub::stick_life_ticks(&cfg);
    let rig = silent_rig(cfg.clone(), system_kind());
    let template = rig.world.resource::<Dots>().0[&SESSION];
    let copies = |stick_at: u64| -> crate::stub::CopyBook {
        (0..COPIES)
            .map(|i| {
                let dot = Dot {
                    entity: EntityId::pack(EntityKind::Player, 1, i + 1, 0),
                    stick_at: TickId(stick_at),
                    stick_said: vd_core::UniverseTick(0),
                    session_ask_at: TickId(0),
                    ..template
                };
                (SessionId(u128::from(i) + 1), dot)
            })
            .collect()
    };
    let in_flight = RequestInFlight::default();
    let median = |mut runs: Vec<f64>| {
        runs.sort_by(f64::total_cmp);
        runs[runs.len() / 2]
    };
    for (case, stick_at, asks) in [
        ("every input live", NOW, 0_usize),
        ("every copy silent and due", 0, 10_000),
    ] {
        let runs: Vec<f64> = (0..5)
            .map(|_| {
                let mut dots = copies(stick_at);
                let mut reads: Vec<DirectoryOp> = Vec::new();
                let took = wall_ms(|| {
                    reads = dots
                        .iter_mut()
                        .filter_map(|(session, dot)| {
                            crate::stub::silent_copy::ask_at_beat(
                                *session,
                                dot,
                                &in_flight,
                                TickId(NOW),
                                life,
                                cfg.orchestrator,
                            )
                        })
                        .collect();
                });
                assert_eq!(reads.len(), asks, "{case}: the asks");
                took
            })
            .collect();
        let ms = median(runs);
        println!(
            "SILENT WALK COST READING, {case}: {:.2} ns a copy, {ms:.4} ms a beat at 10 000 copies",
            ms * 1.0e6 / COPIES as f64
        );
    }
}
