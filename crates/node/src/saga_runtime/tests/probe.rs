//! ★ F7-6, (rrrrr)'s cure (ruling PH71; the step 1 plan's §3.101): THE DIRECTORY ASKS ABOUT A ROW THAT ITS HOLDER
//! STOPPED RENEWING. G-PROBE (§3.101 item 4, gate 1) was written before its run, with its prediction.

use super::*;
use vd_wire::seams::directory::{DirectoryReply, OwnerRecord};

/// The gateway that holds the session's row.
const GW: NodeId = NodeId(2);

/// The shard that holds a player's `Entity` row.
const SHARD: NodeId = NodeId(3);

/// The session's row.
fn session() -> DirectoryKey {
    DirectoryKey::Session(SessionId(0xAA))
}

/// Gate 1's directory: the lease lives 40 ticks, the max grace is 100 ticks, and the reaper sweeps each 4 ticks. So a
/// row granted at tick 0 has its reassign deadline at 140, and the reassign horizon is 140 ticks.
fn probe_directory() -> DirectoryCore {
    DirectoryCore::new(DirectoryTuning {
        lease_ttl_ticks: 40,
        max_self_fence_grace_ticks: 100,
        reaper_interval_ticks: 4,
        ..DirectoryTuning::default()
    })
}

/// Each head that went to `to` in `outbox`: its lane, its key and its record.
fn heads_to(
    outbox: &OutboundBox,
    to: NodeId,
) -> Vec<(MsgClass, DirectoryKey, Option<OwnerRecord>)> {
    outbox
        .0
        .iter()
        .filter(|(node, _, _, _)| *node == to)
        .filter_map(|(_, class, bytes, _)| {
            match postcard::from_bytes::<InterShardFlow>(bytes).ok()? {
                InterShardFlow::DirectoryReply(DirectoryReply::Head { key, record }) => {
                    Some((*class, key, record))
                }
                _ => None,
            }
        })
        .collect()
}

/// The reaper at each 4 ticks over 4..=600, as the orchestrator calls it: each tick at which a head went to `to`, with
/// its lane, its key and its record.
fn sweep(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
    retired: &dyn Fn(NodeId) -> bool,
    to: NodeId,
) -> Vec<(u64, MsgClass, DirectoryKey, Option<OwnerRecord>)> {
    let mut sent = Vec::new();
    for now in (4..=600).step_by(4) {
        let mut outbox = OutboundBox::default();
        reap_lapsed_leases(runtime, dir, UniverseTick(now), retired, &mut outbox);
        for (class, key, record) in heads_to(&outbox, to) {
            sent.push((now, class, key, record));
        }
    }
    sent
}

/// The ticks of `sent`.
fn ticks(sent: &[(u64, MsgClass, DirectoryKey, Option<OwnerRecord>)]) -> Vec<u64> {
    sent.iter().map(|(tick, _, _, _)| *tick).collect()
}

/// ★ G-PROBE (F7-6; §3.101 item 4, gate 1), A LIVE HOLDER. The gateway G holds a `Session` row granted at tick 0 at
/// fence 4, and never renews it; nothing says that G is dead. PREDICTED before the run: on `956bd85d` FAILS (no head
/// goes); after the build, the head of the row goes to G on the saga lane at the sweeps 144, 284, 424 and 564 (the first
/// sweep past the deadline 140, then once each horizon of 140 ticks), it names G at fence 4, the row stays, and the
/// counter reads 4.
///
/// **Example.** The gateway's process starts again under its number. The row of a player of its earlier life lapses,
/// and the new life acks the orchestrator, so the reaper never revokes the row; once each 7 s the directory sends the
/// row's head to the gateway, which can release it.
#[test]
fn g_probe_a_lapsed_session_row_of_a_live_holder_gets_its_head_once_each_horizon() {
    let mut dir = probe_directory();
    let _ = dir.grant(
        session(),
        AuthorityRef::Gateway(GW),
        Fence(4),
        UniverseTick(0),
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let sent = sweep(&mut runtime, &mut dir, &|_node| false, GW);
    assert_eq!(ticks(&sent), vec![144, 284, 424, 564]);
    for (_, class, key, record) in &sent {
        assert_eq!(*class, MsgClass::Saga);
        assert_eq!(*key, session());
        let record = record.expect("the head carries the row");
        assert_eq!(record.authority, AuthorityRef::Gateway(GW));
        assert_eq!(record.fence, Fence(4));
    }
    assert_eq!(
        dir.head(session()).map(|record| record.fence),
        Some(Fence(4))
    );
    assert_eq!(runtime.session_rows_probed(), 4);
}

/// ★ G-PROBE (gate 1), A DEAD HOLDER. The same row, but G is latched dead (one notice at tick 50; the default liveness
/// latches at one notice) or its launcher retired it. PREDICTED before the run: on `956bd85d` PASSES; after the build
/// the same: the first sweep past the deadline (144) revokes the row, no head goes, and the counter reads 0.
///
/// **Example.** The gateway's machine dies. The orchestrator's beats to it are held, the gateway is latched dead, and
/// the reaper revokes the rows of its players; the directory sends their heads to nobody.
#[test]
fn g_probe_a_dead_holder_loses_its_row_and_gets_no_head() {
    for latched in [true, false] {
        let mut dir = probe_directory();
        let _ = dir.grant(
            session(),
            AuthorityRef::Gateway(GW),
            Fence(4),
            UniverseTick(0),
        );
        let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
        if latched {
            runtime.liveness.record_unreachable(GW, UniverseTick(50));
        }
        let retired = move |node: NodeId| (!latched) & (node == GW);
        let mut revoked_at = None;
        let mut heads = 0_usize;
        for now in (4..=600).step_by(4) {
            let mut outbox = OutboundBox::default();
            reap_lapsed_leases(
                &mut runtime,
                &mut dir,
                UniverseTick(now),
                &retired,
                &mut outbox,
            );
            heads += heads_to(&outbox, GW).len();
            if revoked_at.is_none() & dir.head(session()).is_none() {
                revoked_at = Some(now);
            }
        }
        assert_eq!(revoked_at, Some(144), "latched {latched}");
        assert_eq!(heads, 0, "latched {latched}");
        assert_eq!(runtime.session_rows_probed(), 0, "latched {latched}");
    }
}

/// ★ G-PROBE (gate 1), THE QUIESCE. The same row of a live holder, after an orchestrator's boot that quiesces the
/// liveness rules to tick 300. PREDICTED before the run: on `956bd85d` FAILS (no head); after the build the heads go at
/// the sweeps 424 and 564 only (the sweep 284 is inside the quiesce), and the counter reads 2.
///
/// **Example.** The orchestrator starts again. For its quiesce it probes no row, as it reaps no row, because its view
/// of who is alive is still empty.
#[test]
fn g_probe_waits_for_the_quiesce() {
    let mut dir = probe_directory();
    let _ = dir.grant(
        session(),
        AuthorityRef::Gateway(GW),
        Fence(4),
        UniverseTick(0),
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    runtime.liveness_quiesced_until = UniverseTick(300);
    let sent = sweep(&mut runtime, &mut dir, &|_node| false, GW);
    assert_eq!(ticks(&sent), vec![424, 564]);
    assert_eq!(runtime.session_rows_probed(), 2);
}

/// ★ G-PROBE (gate 1), ONLY THE `Session` FAMILY. A shard that is alive holds a player's `Entity` row that it does not
/// renew, past its deadline. PREDICTED before the run: on `956bd85d` PASSES; after the build the same: no head goes to
/// the shard, no re-home is armed, the row stays, and the counter reads 0.
///
/// **Example.** A shard starts again under its number, and the rows of its earlier life's players lapse. Those players'
/// state was in the dead process's memory (N2, P7), so the directory does not probe their rows.
#[test]
fn g_probe_leaves_an_entity_row_of_a_live_holder() {
    let mut dir = probe_directory();
    let entity = DirectoryKey::Entity(subject_eid());
    let _ = dir.grant(
        entity,
        AuthorityRef::Shard(SHARD),
        Fence(3),
        UniverseTick(0),
    );
    let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
    let sent = sweep(&mut runtime, &mut dir, &|_node| false, SHARD);
    assert_eq!(ticks(&sent), Vec::<u64>::new());
    assert_eq!(runtime.pending_rehome, Vec::new());
    assert_eq!(dir.head(entity).map(|record| record.fence), Some(Fence(3)));
    assert_eq!(runtime.session_rows_probed(), 0);
}

/// The wall time of `run`, ms.
// A hand-run measurement of WALL time, which is the thing it measures; the orchestrator's own clock is what this lint
// protects, and no orchestrator logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ G-PROBE-COST (F7-6; §3.101 item 5 (b); a reading in a release build on this Mac, not a gate; its prediction written
/// before its run). One sweep of D-3's reaper over a directory of `n` rows (a row in two a `Session` row of the gateway
/// G, the rest `Entity` rows of the shard S; nothing latched and nothing retired), for n = 10 000 and 100 000, three
/// sweeps each:
/// - THE STEADY STATE: every lease lives at the sweep, so no row is past its deadline and no head goes. Beside it, the
///   probe's own test ([`probe_due`]) over the same rows alone, which bounds the share that the probe adds to each row.
///   PREDICTED: the sweep 10 to 50 ns a row (1 to 5 ms at 100 000 rows); the probe's test at most 10 ns a row.
/// - THE BURST: every row lapsed, and the sweep is the first one past the reassign deadline, so a head goes for each
///   `Session` row (the rows of a gateway's earlier life). PREDICTED: 0.1 to 1 µs a head, so 0.5 to 5 ms at 5 000 heads
///   and 5 to 50 ms at 50 000.
///
/// **Example.** A cluster holds 50 000 players, so its directory holds about 100 000 rows. The gateway that held 5 000 of
/// them starts again, and one sweep sends 5 000 heads, once.
/// `cargo test --release -p vd-node --lib g_probe_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::cast_precision_loss)]
fn g_probe_cost_one_sweep_over_many_rows() {
    for n in [10_000_u32, 100_000] {
        for (case, granted_at, now) in [
            ("the steady state", 1_000_u64, 1_000_u64),
            ("the burst", 0, 144),
        ] {
            let mut dir = probe_directory();
            for i in 1..=n {
                let (key, holder) = if i % 2 == 0 {
                    (
                        DirectoryKey::Session(SessionId(u128::from(i))),
                        AuthorityRef::Gateway(GW),
                    )
                } else {
                    (
                        DirectoryKey::Entity(EntityId::pack(
                            EntityKind::Player,
                            1,
                            u64::from(i),
                            0,
                        )),
                        AuthorityRef::Shard(SHARD),
                    )
                };
                let _ = dir.grant(key, holder, Fence(4), UniverseTick(granted_at));
            }
            let expected = if granted_at == 0 { n as usize / 2 } else { 0 };
            for pass in 1..=3 {
                let mut runtime = SagaRuntimeRes::with_tuning(SagaTuning::default());
                let mut outbox = OutboundBox::default();
                let took = wall_ms(|| {
                    reap_lapsed_leases(
                        &mut runtime,
                        &mut dir,
                        UniverseTick(now),
                        &|_node| false,
                        &mut outbox,
                    );
                });
                let mut due = 0_usize;
                let probe = wall_ms(|| {
                    for (key, record) in dir.entries() {
                        due += usize::from(probe_due(key, record, UniverseTick(now), 100, 140, 4));
                    }
                });
                assert_eq!(
                    (outbox.0.len(), due),
                    (expected, expected),
                    "{case}: (the heads, the rows due)"
                );
                println!(
                    "G-PROBE-COST, {n} rows, {case}, sweep {pass}: {took:.3} ms ({:.1} ns a row), the probe's test alone \
                     {probe:.3} ms ({:.1} ns a row), {expected} heads",
                    took * 1.0e6 / f64::from(n),
                    probe * 1.0e6 / f64::from(n)
                );
            }
        }
    }
}
