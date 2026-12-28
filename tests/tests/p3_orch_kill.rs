//! P3 D-6 S5 — the ORCHESTRATOR kill-9 recovery cells (PERMANENT gate; PLAN.md P3 + HR-durability).
//!
//! "kill -9 the orchestrator MID-handoff; the rebuilt process re-hydrates its durable WAL and drives the
//! in-flight transfer to completion — never wedge, never duplicate, never vanish." This is the durable
//! half of the P3 crash matrix the connection-plane/transfer designs demand: the saga producer dies and
//! comes back, and the at-least-once fabric + the persisted saga together close the gap. It completes the
//! orchestrator-crash ROW that `p3_crash_matrix.rs` deferred ("needs the durable saga WAL (D-6)").
//!
//! BOTH transfer classes, on the SAME `rebuild_orchestrator` machinery:
//! - TRANSIENT (the short FSM path — no client/cut/freeze): a live batch caught mid-`BatchHandoff`.
//! - DURABLE (the full saga — a player logs in, walks, crosses): caught mid-choreography. This is the
//!   class that carries PLAYERS, so the bar is zero loss + AUTHORITY-UNIQUE after the orchestrator's death.
//!
//! Each class has a true control pair: rebuilt against the RETAINED store → the saga re-hydrates and the
//! subject settles at DEST; rebuilt against a FRESH store → nothing recovers, proving the recovery is
//! genuinely persistence (not in-process World survival across the kill). The full durable C1–C9
//! crash-phase sweep + the cut-warmup cell ride this same machinery and are owed next (DEFERRED.md D-6).

use vd_tests::{
    DEST, EndState, SHARD, assert_end_state, assert_transient_end_state,
    run_orch_kill_after_an_empty_keep_ended, run_orch_kill_durable, run_orch_kill_empty_batch,
    run_orch_kill_transient,
};

// ---- TRANSIENT class -------------------------------------------------------------------------------

/// THE D-6 headline (transient): an orchestrator kill-9 mid-`BatchHandoff` recovers from the durable WAL
/// and the transient batch completes — the rebuilt process re-hydrates the in-flight saga, re-drives it on
/// the redelivered acks, and the debris settles SINGLY at the destination with zero loss.
#[test]
fn p3_orchestrator_kill_9_recovers_an_in_flight_transient_batch() {
    let mut out = run_orch_kill_transient(0xD6_5A6A, true);
    // RECOVERY EVIDENCE: the in-flight `BatchHandoff` saga came back from the retained WAL (NOT the
    // dropped World), captured the instant the rebuilt orchestrator booted, before it re-drove anything.
    assert!(
        out.recovered_states
            .iter()
            .any(|s| s.starts_with("BatchHandoff")),
        "the rebuilt orchestrator re-hydrated the in-flight transient saga from its durable store: {:?}",
        out.recovered_states,
    );
    // END STATE: the recovered handoff completed — the debris is held at DEST by exactly one live shard,
    // zero loss (a clean adopt-before-drop, re-driven across the orchestrator's death).
    assert_transient_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::BatchCommittedAt { node: DEST },
    );
}

/// ★ G-END-KILL (D-PHYS-1 (jjj)'s end; ruling PH46; the step 1 plan's §3.58, written before the code): a loose
/// thing's hand-over that moves no thing (its emit refused it, so its batch shipped with no item) ends after the
/// orchestrator's kill and rebuild, although the destination's one acknowledgement was dropped with the dead
/// orchestrator: the destination acknowledges the kept batch at each tick (E-3). The source holds the thing
/// alone, and no saga is live. PREDICTED on the tree before E-1 and E-3: FAILED (the saga stays live).
#[test]
fn g_end_kill_a_hand_over_that_moves_no_thing_ends_after_the_orchestrators_kill() {
    let (mut out, live, stale_exits) = run_orch_kill_empty_batch(0xD6_5E40);
    assert!(
        out.recovered_states
            .iter()
            .any(|s| s.starts_with("BatchHandoff")),
        "anti-vacuity: the rebuilt orchestrator re-hydrated the waiting saga: {:?}",
        out.recovered_states,
    );
    assert_eq!(
        stale_exits, 1,
        "anti-vacuity: the source's emit refused the thing once (a stale exit)"
    );
    assert_eq!(
        live, 0,
        "the hand-over that moved no thing ended after the rebuild"
    );
    assert_transient_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::BatchCommittedAt { node: SHARD },
    );
}

/// ★ G-END-AGAIN-KILL (limit (d)'s cure, E-3 again, end to end; a review of 2c; the track's decision under PH30; the
/// step 1 plan's §3.64; ★ ADDED, written before its run). A loose thing's hand-over moves no thing: the source's emit
/// refuses it as a stale exit, so the batch ships with no item (E-1). The destination keeps the batch, and the saga
/// runs to its promote, which ends the keep. The orchestrator is killed at once, so the proof "ended" is dropped. The
/// rebuilt orchestrator re-hydrates the saga in `AwaitPromote` with no id: its query finds no copy, it re-solicits the
/// source, the source ships the batch with no item again, and the destination keeps it again with a new id (E-3
/// again), which the saga promotes. Required, with the conservation check at each tick:
/// 1. Anti-vacuity: the saga waits in `AwaitPromote` at the kill, and the rebuilt orchestrator re-hydrates it there.
/// 2. No saga is live within 1 000 ticks of the rebuild.
/// 3. The destination kept the batch twice, and the source shipped a re-solicit's batch with no item at least once.
/// 4. The thing is held at the source alone.
///
/// Predicted: PASS. The control (E-3 again off: `keep_again` gives no id): FAILS at items 2 and 3 (the saga re-solicits
/// without end, so one saga stays live, and the destination keeps the batch once).
#[test]
fn g_end_again_kill_a_hand_over_that_moves_no_thing_ends_after_its_proof_is_lost_with_the_orchestrator()
 {
    let (mut out, live, (kept, re_solicits_empty)) =
        run_orch_kill_after_an_empty_keep_ended(0xD6_5E41);
    assert_eq!(
        out.recovered_states
            .iter()
            .filter(|s| s.contains("AwaitPromote"))
            .count(),
        2,
        "anti-vacuity: the saga waits for its proof at the kill and after the rebuild: {:?}",
        out.recovered_states,
    );
    assert_eq!(
        (live, kept, re_solicits_empty >= 1),
        (0, 2, true),
        "the hand-over ends: no live saga, two keeps, a re-solicit's batch with no item"
    );
    assert_transient_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::BatchCommittedAt { node: SHARD },
    );
}

/// ANTI-THEATER control (transient): the SAME kill-9, but the orchestrator is rebuilt against a FRESH
/// (empty) store. It re-hydrates NOTHING — proof the headline cell's recovery rode the RETAINED durable
/// WAL, not the in-process World surviving the kill.
#[test]
fn p3_orchestrator_kill_9_without_a_durable_store_recovers_nothing() {
    let out = run_orch_kill_transient(0xD6_5A6B, false);
    assert!(
        out.recovered_states.is_empty(),
        "a non-durable restart re-hydrates no saga (the retained store is load-bearing): {:?}",
        out.recovered_states,
    );
}

// ---- DURABLE class (the player-carrying headline) --------------------------------------------------

/// THE D-6 headline (durable PLAYER): a player is crossing a boundary when the operator kill-9s the
/// orchestrator POST-commit (`Demoting` — the directory CAS already moved authority to DEST). The rebuilt
/// orchestrator re-hydrates the in-flight saga and re-drives the demote/promote forward to `Done`: the
/// avatar settles at DEST, held by exactly one shard, with no vanish and no double-hold. This is the
/// zero-loss bar for the class that carries players.
#[test]
fn p3_orchestrator_kill_9_recovers_a_durable_player_post_commit() {
    let mut out = run_orch_kill_durable(0xD6_D002, "Demoting", true, 0);
    // RECOVERY EVIDENCE: the post-commit saga came back from the retained WAL, not the dropped World.
    assert!(
        out.recovered_states
            .iter()
            .any(|s| s.starts_with("Demoting")),
        "the rebuilt orchestrator re-hydrated the in-flight durable saga from its durable store: {:?}",
        out.recovered_states,
    );
    // END STATE: AUTHORITY-UNIQUE + settled + the avatar held once at DEST (the dead-aware oracle sees no
    // dead nodes — the orchestrator is alive again).
    assert_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::SettledAt(DEST),
    );
}

/// ANTI-THEATER control (durable): the SAME post-commit kill-9, but rebuilt against a FRESH (empty) store.
/// The rebuilt orchestrator re-hydrates NOTHING — proof the durable player recovery rode the RETAINED WAL.
#[test]
fn p3_orchestrator_kill_9_durable_without_a_store_recovers_nothing() {
    let out = run_orch_kill_durable(0xD6_D003, "Demoting", false, 0);
    assert!(
        out.recovered_states.is_empty(),
        "a non-durable restart re-hydrates no durable saga (the retained store is load-bearing): {:?}",
        out.recovered_states,
    );
}

/// The PRE-commit orchestrator kill-9 (the conservative-safe counterpart, now GREEN after the abort-path
/// fence-neutrality fix): a player crossing while the saga is still `Freezing` (authority NOT yet moved —
/// the directory CAS never ran). The rehydrated saga re-arms `since=0`, so the FIRST post-restart
/// `scan_deadlines` fires the (large) abort deadline → `abort_with_thaw` thaws the source → terminal
/// `Aborted`. The player stays ALIVE at SOURCE, authoritative, no loss. This is the documented operational
/// semantic: an orchestrator restart RE-DRIVES post-commit transfers forward to DEST but ABORTS in-flight
/// pre-commit transfers back to a live source (fail-safe — nothing was committed anywhere). The fence-
/// neutral `abort_clear` (this slice) is what makes the end state CLEAN: the surviving source's held fence
/// equals the directory's recorded fence (FENCE-9, asserted inside `AbortedToSource`), so the player is
/// neither stranded nor logout-wedged — the divergence that originally deferred this cell is fixed.
///
/// ★ RESTATED by F8-16b (ruling PH83; the step 1 plan's §3.124 part A2): the new process hears nobody in its first three
/// ticks, because its links are dialed anew. (With the source's word in its line at the first tick the hand-over goes on: the
/// next cell.)
#[test]
fn p3_orchestrator_kill_9_pre_commit_aborts_a_durable_player_back_to_the_live_source() {
    let mut out = run_orch_kill_durable(0xD6_D004, "Freezing", true, 3);
    // RECOVERY EVIDENCE: the pre-commit saga came back from the retained WAL (then the abort deadline fires).
    assert!(
        out.recovered_states
            .iter()
            .any(|s| s.starts_with("Freezing")),
        "the rebuilt orchestrator re-hydrated the pre-commit durable saga from its durable store: {:?}",
        out.recovered_states,
    );
    // END STATE: aborted to the LIVE source, no loss — and (the fix's proof) NO fence divergence: the
    // `AbortedToSource` asserter now also runs AUTHORITY-UNIQUE (FENCE-9), which would RED on a bumped fence.
    assert_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::AbortedToSource,
    );
}

/// ★ THE WORD THAT WAITED FOR THE NEW ORCHESTRATOR COUNTS (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2; found by the
/// run of the cell above on the text that reads the line before it judges: NOT PREDICTED). The same kill, and the word of
/// the source that the orchestrator waited for lies in the line of the new one at its first tick. The hand-over goes on
/// from where the store holds it, to its commit at the destination. Before, the scan came first: it called the flight off,
/// and the source asked for it once more.
#[test]
fn p3_orchestrator_kill_9_pre_commit_goes_on_where_the_sources_word_waited() {
    let mut out = run_orch_kill_durable(0xD6_D004, "Freezing", true, 0);
    assert!(
        out.recovered_states
            .iter()
            .any(|s| s.starts_with("Freezing")),
        "the fixture: the hand-over came back from the store before its commit: {:?}",
        out.recovered_states,
    );
    assert_end_state(
        &mut out.topo,
        out.subject,
        &out.dead,
        EndState::SettledAt(DEST),
    );
}
