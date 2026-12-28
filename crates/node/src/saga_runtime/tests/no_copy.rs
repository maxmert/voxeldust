//! ★ F7-1 (ruling PH60; the step 1 plan's §3.90): A RUN OF "NO COPY" ANSWERS BRINGS THE THING BACK. The gates through
//! the orchestrator's own tick (the saga runtime's rig). Each prediction was written before its run (§3.90 item 4), and
//! each gate used only the API of `2bb1529a`, so it ran on the build before the cure and after it. ★ The orchestrator's
//! new counters joined each gate with the build (§3.90 item 4: `promote_no_copy_answers`, `promote_no_copy_rehomes`,
//! beside `transient_other_proofs`); their predictions were written before their run.
//!
//! The rig: a hand-over waits in `Promoting` at fence 2 with no re-home; the thing's head names the destination (DEST)
//! at fence 2; the source (SOURCE) holds System 7's realm, the realm of the flushed place (its grant comes at the step of
//! t0 + 1, before the first deadline); the player's session stands; the flushed place is stored. The hand-over is stored
//! at the clock's tick t0, so its deadlines fall at t0 + 8k. Each tick of a reading is counted from t0.

use super::*;

/// The last step that a gate drives, counted from t0.
const LAST: u64 = 400;

/// The orchestrator's clock.
pub(super) fn clock(rig: &mut Rig) -> u64 {
    rig.orch
        .world_mut()
        .resource::<ClockSample>()
        .universe_tick
        .0
}

/// The answer "no copy" to the promote of the test's hand-over: the loose lane's proof at the promote's step, with no
/// adopt id.
pub(super) fn no_copy() -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::PromoteProof {
        transfer_id: XFER,
        step_id: PROMOTE_STEP,
        adopt: 0,
        outcome: CopyOutcome::NoCopy,
    })
}

/// ★ F8-11 (ruling PH80; the step 1 plan's §3.110 item 4 (9)): the acknowledgement of an order to demote for the test's
/// hand-over (`DemoteAck`): it names only the hand-over.
pub(super) fn demote_acked() -> InterShardFlow {
    InterShardFlow::SagaAck(TransferControlAck::DemoteAck { transfer: XFER })
}

/// The destination's acknowledgement of the promote of the test's hand-over.
fn acknowledged() -> InterShardFlow {
    InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer: XFER })
}

/// The source's grant of System 7's realm (the realm of the flushed place).
pub(super) fn realm_grant() -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::LeaseGrant {
        key: DirectoryKey::Realm(FROM_REALM),
        owner: AuthorityRef::Shard(SOURCE),
        fence: Fence(1),
    })
}

/// The thing of a gate: its key, its hand-over's context, the state in which its hand-over waits, the bytes that its
/// source flushed, and the re-home that brings it back to the source at fence 3 (the flushed place with those bytes).
pub(super) struct Thing {
    pub(super) key: DirectoryKey,
    pub(super) ctx: SagaCtx,
    waits: SagaState,
    pub(super) bytes: Vec<u8>,
    pub(super) rehome: InterShardFlow,
}

/// The re-home of `key` at fence 3 to the source, with `state`.
fn rehome_of(key: DirectoryKey, state: ReHomeState) -> InterShardFlow {
    InterShardFlow::ReHome(ReHomeCmd {
        transfer: XFER,
        universe_epoch: EpochId(1),
        subject: key,
        new_fence: Fence(3),
        step_id: RE_HOME_STEP,
        state,
        source: SOURCE,
    })
}

/// A player: its hand-over waits for the promote and for the delivery of its picture. The rig's flush ships no bytes,
/// so its re-home carries the flushed place alone.
pub(super) fn player() -> Thing {
    Thing {
        key: subject(),
        ctx: ctx(DurabilityClass::Durable, Fence(1)),
        waits: SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: false,
            rehome_target: None,
        },
        bytes: Vec::new(),
        rehome: rehome_of(subject(), ReHomeState::PoseOnly(flushed_pose())),
    }
}

/// The exterior bytes that the hull's source flushed (the orchestrator never reads them).
const HULL_BYTES: [u8; 12] = [0xE7; 12];

/// A hull's walk (a ship's realm): its key, no session, its delivery done at its commit, and its exterior bytes.
pub(super) fn hull() -> Thing {
    Thing {
        key: hull_key(),
        ctx: SagaCtx {
            subject: hull_key(),
            session: SessionId::NONE,
            exterior: true,
            ..ctx(DurabilityClass::Durable, Fence(1))
        },
        waits: SagaState::Promoting {
            new_fence: Fence(2),
            promote_acked: false,
            dest_delivered: true,
            rehome_target: None,
        },
        bytes: HULL_BYTES.to_vec(),
        rehome: rehome_of(
            hull_key(),
            ReHomeState::PoseAndState {
                pose: flushed_pose(),
                state: HULL_BYTES.to_vec(),
            },
        ),
    }
}

/// The rig of a gate: `thing`'s hand-over waits in `Promoting` at fence 2 with no re-home, its head names the
/// destination at fence 2, the session stands, and the flushed place and bytes are stored. Returns the rig and t0.
pub(super) fn waiting(thing: &Thing) -> (Rig, u64) {
    let mut rig = Rig::new();
    rig.dest_has_its_realm();
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.grant_key(thing.key, AuthorityRef::Shard(DEST), Fence(2));
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    let t0 = clock(&mut rig);
    let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
    inject_saga_ctx(&mut runtime, thing.ctx, thing.waits, UniverseTick(t0));
    stash_flush(&mut runtime, XFER, flushed_pose(), thing.bytes.clone());
    (rig, t0)
}

/// `flow` from the destination (`from_dest`) or from the source, sent with no step: the next step reads it.
pub(super) fn send(rig: &mut Rig, from_dest: bool, flow: &InterShardFlow) {
    let peer = if from_dest {
        &mut rig.dest
    } else {
        &mut rig.source
    };
    peer.send(
        ORCH,
        MsgClass::Saga,
        vd_sim::io::bytes(postcard::to_allocvec(flow).expect("encode")),
    )
    .expect("sent");
}

/// The first tick (from t0) of each reading of a run: a promote at the destination, the re-home at the source, the
/// order to the destination to demote at the re-home's fence. `None`: never in the run.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Firsts {
    pub(super) promote: Option<u64>,
    pub(super) rehome: Option<u64>,
    pub(super) demote: Option<u64>,
}

/// Drive the rig for [`LAST`] steps. At step `realm_at` (from 1) the source's grant of System 7's realm comes (0: never).
/// One step after the k-th promote (k from 0) reached the destination, `reply(k)` comes: (the destination sends it,
/// else the source; the flow), or nothing. ★ CORRECTED BY F8-11 (ruling PH80; the step 1 plan's §3.110 item 4 (9)): one
/// step after the first order to demote at fence 3 reached the destination, the destination acknowledges it, as a live
/// shard does (a re-home by a run of answers adopts only at that acknowledgement).
pub(super) fn drive(
    rig: &mut Rig,
    t0: u64,
    thing: &Thing,
    realm_at: u64,
    reply: impl Fn(usize) -> Option<(bool, InterShardFlow)>,
) -> Firsts {
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: thing.key,
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let demote = InterShardFlow::Demote(DemoteCmd {
        transfer: XFER,
        subject: thing.key,
        new_owner_fence: Fence(3),
        step_id: DEMOTE_STEP,
    });
    let mut firsts = Firsts {
        promote: None,
        rehome: None,
        demote: None,
    };
    let (mut promotes, mut pending, mut demote_answer) = (0, None, None);
    for step in 1..=LAST {
        if let Some((from_dest, flow)) = pending.take() {
            send(rig, from_dest, &flow);
        }
        if let Some(flow) = demote_answer.take() {
            send(rig, true, &flow);
        }
        if step == realm_at {
            send(rig, false, &realm_grant());
        }
        rig.settle();
        let now = clock(rig) - t0;
        let to_dest = decoded(&rig.drain_dest());
        let to_source = decoded(&rig.drain_source());
        let _ = rig.drain_gateway();
        if to_dest.contains(&promote) {
            let _ = firsts.promote.get_or_insert(now);
            pending = reply(promotes);
            promotes += 1;
        }
        if to_source.contains(&thing.rehome) {
            let _ = firsts.rehome.get_or_insert(now);
        }
        if to_dest.contains(&demote) & firsts.demote.is_none() {
            demote_answer = Some(demote_acked());
        }
        if to_dest.contains(&demote) {
            let _ = firsts.demote.get_or_insert(now);
        }
    }
    firsts
}

/// The thing's head after a run: (who holds it, at which fence).
pub(super) fn head_of(rig: &mut Rig, key: DirectoryKey) -> Option<(AuthorityRef, Fence)> {
    rig.orch
        .world_mut()
        .resource::<DirectoryRes>()
        .0
        .head(key)
        .map(|r| (r.authority, r.fence))
}

/// The orchestrator's counters after a run: (the answers "no copy" that armed a run, the hand-overs that a run
/// re-homed, the promote's other proofs).
pub(super) type Counts = (u64, u64, u64);

/// The orchestrator's [`Counts`].
pub(super) fn counts(rig: &mut Rig) -> Counts {
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    (
        runtime.promote_no_copy_answers(),
        runtime.promote_no_copy_rehomes(),
        runtime.transient_other_proofs,
    )
}

/// The readings of a gate: its [`Firsts`], the thing's head after the run (who holds it, at which fence), and the
/// orchestrator's [`Counts`].
type Readings = (Firsts, Option<(AuthorityRef, Fence)>, Counts);

/// The readings of a run that re-homes at `tick` after `answers` answers: the first promote at t0 + 8, the order to
/// demote at `tick` and the re-home (the adopt) one step later, at the destination's acknowledgement of that order (★
/// CORRECTED BY F8-11, ruling PH80, the step 1 plan's §3.110 item 4 (9): before F8-11 the adopt came at `tick`, with
/// the order), the head on the source at fence 3, and one re-home by the run.
fn rehomed_at(tick: u64, answers: u64) -> Readings {
    (
        Firsts {
            promote: Some(8),
            rehome: Some(tick + 1),
            demote: Some(tick),
        },
        Some((AuthorityRef::Shard(SOURCE), Fence(3))),
        (answers, 1, 0),
    )
}

/// The readings of a run that never re-homes: the first promote at t0 + 8, no re-home, no order to demote, the head on
/// the destination at fence 2, `answers` answers that armed the run and `other` other proofs.
fn kept(answers: u64, other: u64) -> Readings {
    (
        Firsts {
            promote: Some(8),
            rehome: None,
            demote: None,
        },
        Some((AuthorityRef::Shard(DEST), Fence(2))),
        (answers, 0, other),
    )
}

/// One run: `thing`'s hand-over waits, the realm's grant comes at step `realm_at`, and the peers answer by `reply`.
fn run(
    thing: &Thing,
    realm_at: u64,
    reply: impl Fn(usize) -> Option<(bool, InterShardFlow)>,
) -> Readings {
    let (mut rig, t0) = waiting(thing);
    let firsts = drive(&mut rig, t0, thing, realm_at, reply);
    (firsts, head_of(&mut rig, thing.key), counts(&mut rig))
}

/// ★ G-NO-COPY-REHOME (F7-1; §3.90 item 4). The destination answers "no copy" one step after each promote. PREDICTED
/// before the run: the first promote at t0 + 8 and its answer at t0 + 9; the re-home at t0 + 40 (the adopt at fence 3
/// to the source, the order to demote at fence 3 to the destination, the player's head on the source at fence 3), and
/// nothing of it before; on `2bb1529a` no re-home in 400 ticks (FAILS). ★ The counters, PREDICTED with the build: 4
/// answers (at t0 + 9, 17, 25 and 33), 1 re-home, no other proof.
///
/// **Example.** A player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut. The galaxy
/// answers "no copy" to each promote, and about 1.6 s after its first answer System 7 lands the player again from its
/// bytes at its flushed place.
#[test]
fn g_no_copy_rehome_a_run_of_no_copy_answers_re_homes_the_player() {
    assert_eq!(
        run(&player(), 1, |_| Some((true, no_copy()))),
        rehomed_at(40, 4),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-HULL (F7-1; §3.90 item 4): as G-NO-COPY-REHOME for a hull's walk (its key, its exterior bytes). PREDICTED
/// before the run: the re-home at t0 + 40 with the bytes; FAILS on `2bb1529a`. ★ The counters, PREDICTED with the
/// build: 4 answers, 1 re-home, no other proof.
///
/// **Example.** A cargo hull flies from System 7 into the galaxy, and the galaxy never gets the hull's envelope. The
/// galaxy answers "no copy" to each promote, and System 7 takes the hull back as its child from its bytes.
#[test]
fn g_no_copy_hull_a_run_of_no_copy_answers_re_homes_the_hull() {
    assert_eq!(
        run(&hull(), 1, |_| Some((true, no_copy()))),
        rehomed_at(40, 4),
        "(the first promote, re-home and order to demote; the hull's head; the counters)"
    );
}

/// ★ G-NO-COPY-ACK (F7-1; §3.90 item 4), THE GUARD: two answers, then the destination acknowledges the third promote and
/// answers nothing more. PREDICTED before the run: no re-home in 400 ticks; it passes on both builds. ★ The counters,
/// PREDICTED with the build: 2 answers, no re-home, no other proof.
///
/// **Example.** The galaxy grants its copy of a player late, so it answers "no copy" twice; then the copy flips, and the
/// galaxy acknowledges the promote. The player stays in the galaxy.
#[test]
fn g_no_copy_ack_an_acknowledgement_ends_the_run() {
    let reply = |k: usize| match k {
        0 | 1 => Some((true, no_copy())),
        2 => Some((true, acknowledged())),
        _ => None,
    };
    assert_eq!(
        run(&player(), 1, reply),
        kept(2, 0),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-SILENT (F7-1; §3.90 item 4), THE GUARD: three answers, then silence. PREDICTED before the run: no re-home
/// in 400 ticks (the silence ends the run); it passes on both builds. ★ The counters, PREDICTED with the build: 3
/// answers, no re-home, no other proof.
///
/// **Example.** The galaxy answers "no copy" three times, and then its link to the orchestrator is cut. The orchestrator
/// never reads the silence as a refusal: the galaxy can hold the player behind the cut.
#[test]
fn g_no_copy_silent_the_silence_ends_the_run() {
    assert_eq!(
        run(&player(), 1, |k| (k < 3).then(|| (true, no_copy()))),
        kept(3, 0),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-SILENT-AGAIN (F7-1; §3.90 item 8, ADDED after control C-b's run, its prediction written before its run):
/// three answers (to the promotes at t0 + 8, 16 and 24), no answer to the promote at t0 + 32, then an answer to each
/// promote again from t0 + 40. The deadline at t0 + 40 finds no answer since t0 + 32, so the run ends there, and the
/// answer at t0 + 41 starts a new run. PREDICTED: the re-home at t0 + 72, the first deadline 24 ticks after the new
/// run's first answer; 7 answers armed a run, 1 re-home, no other proof. With the run kept through the silence (C-b)
/// the old run's first answer (t0 + 9) stays, so the re-home comes at t0 + 48. G-NO-COPY-SILENT cannot see that: the
/// scan asks for a re-home's target only for a run with an answer since the deadline before, so a silence alone never
/// re-homes, with or without C-b.
///
/// **Example.** The galaxy answers "no copy" three times, its link to the orchestrator is cut for one deadline, and then
/// it answers "no copy" again. The galaxy gets the whole budget again (24 ticks, 1.2 s) to take its copy, because a
/// healed link can bring the player's copy soon.
#[test]
fn g_no_copy_silent_again_a_silence_starts_the_run_again() {
    assert_eq!(
        run(&player(), 1, |k| (k != 3).then(|| (true, no_copy()))),
        rehomed_at(72, 7),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-FOREIGN (F7-1; §3.90 item 4), THE GUARD: the answers come from the source, not from the destination.
/// PREDICTED before the run: no re-home in 400 ticks; it passes on both builds. ★ The counters, PREDICTED with the
/// build: no answer arms the run, no re-home, and 49 other proofs (the answers to the promotes at t0 + 8 to t0 + 392; the
/// answer to the promote at t0 + 400 comes after the run).
///
/// **Example.** System 7 sends a late "no copy" for a hand-over whose destination is the galaxy. Only the galaxy's
/// answers count.
#[test]
fn g_no_copy_foreign_only_the_destinations_answers_count() {
    assert_eq!(
        run(&player(), 1, |_| Some((false, no_copy()))),
        kept(0, 49),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-NO-TARGET (F7-1; §3.90 item 4): System 7's realm has no head until t0 + 100. PREDICTED before the run: no
/// re-home before t0 + 104, and the re-home at t0 + 104, the first deadline after the head came; FAILS on `2bb1529a`
/// (no re-home). ★ The counters, PREDICTED with the build: 12 answers (to the promotes at t0 + 8 to t0 + 96), 1
/// re-home, no other proof.
///
/// **Example.** System 7's shard is starting again when the galaxy answers "no copy". The hand-over waits with the
/// player's bytes and re-drives; the deadline after System 7's realm has its new holder brings the player back there.
#[test]
fn g_no_copy_no_target_the_re_home_waits_for_the_realms_holder() {
    assert_eq!(
        run(&player(), 100, |_| Some((true, no_copy()))),
        rehomed_at(104, 12),
        "(the first promote, re-home and order to demote; the player's head; the counters)"
    );
}

/// ★ G-NO-COPY-RESTART (F7-1; §3.90 item 4): a player's real hand-over (its steps through the rig) reaches `Promoting`;
/// after two answers the orchestrator is killed and rebuilt from its store. PREDICTED before the run: the run is lost
/// with the RAM; the rebuilt orchestrator's first step re-drives the promote; the re-home comes 32 ticks after that step,
/// never before; FAILS on `2bb1529a` (no re-home). ★ The rebuilt orchestrator's counters, PREDICTED with the build: 4
/// answers (1, 9, 17 and 25 ticks after its first step: the two answers before the kill went with the RAM), 1 re-home,
/// no other proof.
///
/// **Example.** The orchestrator crashes while the galaxy answers "no copy" for a player. The rebuilt orchestrator
/// counts the answers again from its first step, and about 1.6 s later System 7 lands the player again.
#[test]
fn g_no_copy_restart_the_run_starts_again_after_a_restart() {
    let thing = player();
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: subject(),
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.grant_key(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(SOURCE),
        Fence(1),
    );
    rig.grant_subject(Fence(1));
    rig.trigger(ctx(DurabilityClass::Durable, Fence(1)));
    rig.settle();
    rig.ack(TransferControlAck::Prepared {
        transfer: XFER,
        result: PrepareResult::Ready,
    });
    rig.ack(TransferControlAck::CutConfirmed {
        transfer: XFER,
        marker_seq: 42,
    });
    rig.ack(TransferControlAck::SourceFrozen {
        transfer: XFER,
        drained_seq: 42,
    });
    rig.flush();
    rig.ack(TransferControlAck::Committed { transfer: XFER });
    rig.ack(TransferControlAck::DemoteAck { transfer: XFER });
    assert_eq!(rig.saga_state(XFER), thing.waits, "the hand-over waits");
    assert!(
        decoded(&rig.drain_dest()).contains(&promote),
        "the demote's acknowledgement sends the promote"
    );
    // The first answer, then the second promote (the deadline) and its answer.
    send(&mut rig, true, &no_copy());
    rig.settle();
    let mut second = false;
    for _ in 0..16 {
        rig.settle();
        second = decoded(&rig.drain_dest()).contains(&promote);
        if second {
            break;
        }
    }
    assert!(second, "the deadline sends the promote again");
    send(&mut rig, true, &no_copy());
    rig.settle();
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    rig.rebuild();
    rig.settle();
    let r1 = clock(&mut rig);
    let first_step = decoded(&rig.drain_dest()).contains(&promote);
    let _ = (rig.drain_source(), rig.drain_gateway());
    send(&mut rig, true, &no_copy());
    let firsts = drive(&mut rig, r1, &thing, 0, |_| Some((true, no_copy())));
    assert_eq!(
        (
            first_step,
            firsts,
            head_of(&mut rig, subject()),
            counts(&mut rig)
        ),
        (
            true,
            // ★ CORRECTED BY F8-11 (§3.110 item 4 (9)): the adopt one step after the order, at its acknowledgement.
            Firsts {
                promote: Some(8),
                rehome: Some(33),
                demote: Some(32),
            },
            Some((AuthorityRef::Shard(SOURCE), Fence(3))),
            (4, 1, 0)
        ),
        "(the rebuilt orchestrator's first step sends the promote; the first later promote, re-home and order to \
         demote, counted from that step; the player's head; the rebuilt orchestrator's counters)"
    );
}

/// A run of a table's case: its first answer's tick and whether an answer came since the last deadline.
fn run_of(since: Option<u64>, fresh: bool) -> NoCopyRun {
    NoCopyRun {
        since: since.map(UniverseTick),
        fresh,
    }
}

/// `Promoting` at fence 2, its promote not acknowledged, with the re-home's target `rehome_target`.
fn promoting(rehome_target: Option<NodeId>) -> SagaState {
    SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: false,
        dest_delivered: false,
        rehome_target,
    }
}

/// ★ F7-1's TABLE OF THE DEADLINE RULE (§3.90 item 4): [`no_copy_event`] on each operand at tick 100 with the budget 24
/// — the run's age on both sides of the budget (23 and 24 ticks), an answer since the last deadline or none, a target
/// or none, F8-1's own event, a re-home's `Promoting`, a promote acknowledged, another state, and no run. PREDICTED
/// before the run: the event and the run after it as each row states; each deadline takes the answers as read.
///
/// **Example.** The galaxy's answers "no copy" started 24 ticks ago and the last one came after the deadline before, and
/// System 7's realm has a live holder: the deadline re-homes the player to System 7, and the run ends.
#[test]
fn no_copy_event_takes_each_operand() {
    const NOW: u64 = 100;
    const BUDGET: u64 = 24;
    let target = Some(SOURCE);
    let f81 = SagaEvent::ReHomeTo { target: NodeId(9) };
    // ★ CORRECTED BY F8-11 (ruling PH80; the step 1 plan's §3.110 item 4 (9)): the run's event is `ReHomeAfterDemote`
    // (before F8-11 `ReHomeTo`); F8-1's own death re-home stays `ReHomeTo`.
    let rehome = SagaEvent::ReHomeAfterDemote { target: SOURCE };
    let acked = SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: true,
        dest_delivered: false,
        rehome_target: None,
    };
    let releasing = SagaState::Releasing {
        new_fence: Fence(2),
    };
    let wait = promoting(None);
    let rows = [
        // (the row; the run before, the state, F8-1's event, the target; the event, the run after)
        (
            "silent",
            run_of(Some(70), false),
            wait,
            SagaEvent::Timeout,
            target,
            SagaEvent::Timeout,
            run_of(None, false),
        ),
        (
            "young",
            run_of(Some(77), true),
            wait,
            SagaEvent::Timeout,
            target,
            SagaEvent::Timeout,
            run_of(Some(77), false),
        ),
        (
            "ripe",
            run_of(Some(76), true),
            wait,
            SagaEvent::Timeout,
            target,
            rehome,
            run_of(None, false),
        ),
        (
            "no target",
            run_of(Some(76), true),
            wait,
            SagaEvent::Timeout,
            None,
            SagaEvent::Timeout,
            run_of(Some(76), false),
        ),
        (
            "F8-1's event",
            run_of(Some(76), true),
            wait,
            f81,
            target,
            f81,
            run_of(None, false),
        ),
        (
            "acknowledged",
            run_of(Some(76), true),
            acked,
            SagaEvent::Timeout,
            target,
            rehome,
            run_of(None, false),
        ),
        (
            "re-homed",
            run_of(Some(76), true),
            promoting(Some(SOURCE)),
            SagaEvent::Timeout,
            target,
            SagaEvent::Timeout,
            run_of(None, false),
        ),
        (
            "another state",
            run_of(Some(76), true),
            releasing,
            SagaEvent::Timeout,
            target,
            SagaEvent::Timeout,
            run_of(None, false),
        ),
        (
            "no run",
            run_of(None, true),
            wait,
            SagaEvent::Timeout,
            target,
            SagaEvent::Timeout,
            run_of(None, false),
        ),
    ];
    let readings = rows.map(|(row, mut run, state, event, target, _, _)| {
        let event = no_copy_event(&mut run, &state, event, UniverseTick(NOW), BUDGET, target);
        (row, event, run)
    });
    let required = rows.map(|(row, _, _, _, _, event, run)| (row, event, run));
    assert_eq!(readings, required, "(the row, the event, the run after it)");
}

/// One answer of the table of [`no_copy_arms`]: the hand-over waits in `state`, and the answer (`step`, `outcome`) comes
/// from `from` at tick 9. Returns (armed, the run after it, the answers counted).
fn arms(state: SagaState, from: NodeId, step: u32, outcome: CopyOutcome) -> (bool, NoCopyRun, u64) {
    let mut runtime = SagaRuntimeRes::default();
    inject_saga(&mut runtime, state, UniverseTick(0));
    let armed = no_copy_arms(&mut runtime, from, XFER, step, outcome, UniverseTick(9));
    (
        armed,
        runtime.sagas[&XFER].no_copy,
        runtime.promote_no_copy_answers(),
    )
}

/// ★ F7-1's TABLE OF THE ANSWER (§3.90 item 4): [`no_copy_arms`] on each condition — the outcome ("no copy",
/// "promoted", "ended"), the step (the durable promote's or the loose lane's), the state (waits for its promote, or
/// re-homed) and the sender (the destination or the source); then a second answer, and an answer for no live hand-over.
/// PREDICTED before the run: only the first row arms the run (its start at tick 9, fresh, one answer counted); a second
/// answer at tick 17 keeps the start; an answer for no live hand-over arms nothing.
///
/// **Example.** The galaxy answers "no copy" to a player's promote at tick 9: the run starts at tick 9. System 7's
/// answer, an answer after the re-home, and a loose crate's proof arm nothing.
#[test]
fn no_copy_arms_takes_each_condition() {
    let readings = [
        arms(promoting(None), DEST, PROMOTE_STEP, CopyOutcome::NoCopy),
        arms(promoting(None), DEST, PROMOTE_STEP, CopyOutcome::Promoted),
        arms(promoting(None), DEST, PROMOTE_STEP, CopyOutcome::Ended),
        arms(
            promoting(None),
            DEST,
            TRANSIENT_DROP_STEP,
            CopyOutcome::NoCopy,
        ),
        arms(
            promoting(Some(SOURCE)),
            DEST,
            PROMOTE_STEP,
            CopyOutcome::NoCopy,
        ),
        arms(promoting(None), SOURCE, PROMOTE_STEP, CopyOutcome::NoCopy),
    ];
    let none = (false, NoCopyRun::default(), 0);
    assert_eq!(
        readings,
        [
            (true, run_of(Some(9), true), 1),
            none,
            none,
            none,
            none,
            none
        ],
        "(the answer, \"promoted\", \"ended\", the loose lane's step, after the re-home, from the source) x (armed, the \
         run, the answers counted)"
    );
    let mut runtime = SagaRuntimeRes::default();
    inject_saga(&mut runtime, promoting(None), UniverseTick(0));
    let first = no_copy_arms(
        &mut runtime,
        DEST,
        XFER,
        PROMOTE_STEP,
        CopyOutcome::NoCopy,
        UniverseTick(9),
    );
    runtime.sagas.get_mut(&XFER).expect("live").no_copy.fresh = false;
    let second = no_copy_arms(
        &mut runtime,
        DEST,
        XFER,
        PROMOTE_STEP,
        CopyOutcome::NoCopy,
        UniverseTick(17),
    );
    let no_hand_over = no_copy_arms(
        &mut runtime,
        DEST,
        TransferId(8),
        PROMOTE_STEP,
        CopyOutcome::NoCopy,
        UniverseTick(17),
    );
    assert_eq!(
        (
            first,
            second,
            no_hand_over,
            runtime.sagas[&XFER].no_copy,
            runtime.promote_no_copy_answers()
        ),
        (true, true, false, run_of(Some(9), true), 2),
        "(the first answer, the second, an answer for no live hand-over; the run; the answers counted)"
    );
}

// ★ F7-1's PART (d), THE OVERTAKEN END (§3.90 item 3 (d); its gates in item 4, each prediction written before its run). A
// hand-over in `Promoting` whose promote was acknowledged ends at its next deadline where the directory's head of its
// thing names a fence newer than its own. The gates below read only the API of F7-1's build without (d), so they ran on
// it before the cure and after it.

/// What the player's head does at t0 + 20 in an overtaken gate.
#[derive(Clone, Copy)]
enum HeadAt20 {
    /// The head stays.
    Stays,
    /// A later commit: the head names `owner` at `fence` (the rig's grant).
    Moves(AuthorityRef, Fence),
    /// The head is revoked at `fence` (no record).
    Revoked(Fence),
}

/// The readings of an overtaken gate: the tick (from t0) at which the hand-over left the orchestrator's RAM (`None`:
/// never), whether its record stays in the store after the run, the last tick at which its re-drive reached its holder
/// (`None`: never), and ★ (joined with the build, its prediction written before its run) the overtaken ends counted.
#[derive(Debug, PartialEq, Eq)]
struct OvertakenReadings {
    end: Option<u64>,
    stored: bool,
    last_redrive: Option<u64>,
    overtaken: u64,
}

/// One overtaken run: the player's hand-over waits in `waits` from t0 with the flushed place stored and the session
/// standing; the player's head names `head` until t0 + 20, where `at_20` acts. `redrive` is the re-drive that reaches
/// the holder (to the source where `to_source`, else to the destination).
fn overtaken_run(
    waits: SagaState,
    head: (AuthorityRef, Fence),
    at_20: HeadAt20,
    redrive: &InterShardFlow,
    to_source: bool,
) -> OvertakenReadings {
    let mut rig = Rig::new();
    rig.grant_key(
        DirectoryKey::Session(SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(1),
    );
    rig.grant_key(subject(), head.0, head.1);
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    let t0 = clock(&mut rig);
    {
        let mut runtime = rig.orch.world_mut().resource_mut::<SagaRuntimeRes>();
        inject_saga(&mut runtime, waits, UniverseTick(t0));
        stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    }
    let mut readings = OvertakenReadings {
        end: None,
        stored: false,
        last_redrive: None,
        overtaken: 0,
    };
    for step in 1..=LAST {
        if step == 20 {
            match at_20 {
                HeadAt20::Stays => {}
                HeadAt20::Moves(owner, fence) => rig.grant_key(subject(), owner, fence),
                HeadAt20::Revoked(fence) => send(
                    &mut rig,
                    false,
                    &InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
                        key: subject(),
                        fence,
                    }),
                ),
            }
        }
        rig.settle();
        let now = clock(&mut rig) - t0;
        let (to_dest, to_src) = (decoded(&rig.drain_dest()), decoded(&rig.drain_source()));
        // ★ F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (b)): the overtaken end is a release, so the run answers
        // the release as the gateway does, and the hand-over ends in the same tick.
        let to_gateway = decoded(&rig.drain_gateway());
        let released = to_gateway.iter().any(|flow| {
            matches!(
                flow,
                InterShardFlow::Saga(TransferControl::ReleaseSubscribe { .. })
            )
        });
        if released {
            rig.ack(TransferControlAck::Released { transfer: XFER });
        }
        let reached = if to_source { to_src } else { to_dest };
        if reached.contains(redrive) {
            readings.last_redrive = Some(now);
        }
        let live = rig
            .orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .sagas
            .contains_key(&XFER);
        if !live {
            let _ = readings.end.get_or_insert(now);
        }
    }
    readings.stored = rig.store.get(&StoreKey::Saga(XFER).bytes()).is_some();
    readings.overtaken = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .hand_overs_overtaken();
    readings
}

/// `Promoting` after a re-home to the source at fence 3, its delivery not come; its promote acknowledged where `acked`.
fn rehomed(acked: bool) -> SagaState {
    SagaState::Promoting {
        new_fence: Fence(3),
        promote_acked: acked,
        dest_delivered: false,
        rehome_target: Some(SOURCE),
    }
}

/// The re-home's adopt at fence 3 that a re-homed hand-over re-drives to the source.
fn rehome_adopt() -> InterShardFlow {
    rehome_of(subject(), ReHomeState::PoseOnly(flushed_pose()))
}

/// The promote at fence 2 that a hand-over with no re-home re-drives to the destination.
fn promote_at_2() -> InterShardFlow {
    InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: subject(),
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    })
}

/// The readings of a hand-over that stays to the end: it re-drives at each deadline to t0 + 400, its record stays, and
/// no overtaken end is counted.
fn stays() -> OvertakenReadings {
    OvertakenReadings {
        end: None,
        stored: true,
        last_redrive: Some(LAST),
        overtaken: 0,
    }
}

/// The readings of an overtaken end at t0 + 24, the first deadline after the head moved at t0 + 20: the last re-drive
/// at t0 + 16, no record, and one overtaken end counted.
fn ends_at_24() -> OvertakenReadings {
    OvertakenReadings {
        end: Some(24),
        stored: false,
        last_redrive: Some(16),
        overtaken: 1,
    }
}

/// ★ G-OVERTAKEN-REHOMED (F7-1 part (d); §3.90 item 4). A player's hand-over waits in `Promoting` at fence 3 after a
/// re-home to the source, its promote acknowledged and its delivery not come; at t0 + 20 the player's head moves to the
/// destination at fence 4 (a later commit). PREDICTED before the run: without (d) the hand-over stays to t0 + 400, its
/// record stays, and the source gets the re-home's adopt at each deadline to t0 + 400 (FAILS); with (d) it ends at t0 +
/// 24, with no record, and the last adopt at t0 + 16. ★ The counter, PREDICTED with the build: one overtaken end.
///
/// **Example.** The galaxy's link to the gateway is cut, the player comes back to System 7 at fence 3, and System 7
/// acknowledges. The player crosses into the galaxy again at fence 4, so the older hand-over's delivery can never come,
/// and it ends at its next deadline.
#[test]
fn g_overtaken_rehomed_a_later_commit_ends_the_re_homed_hand_over() {
    assert_eq!(
        overtaken_run(
            rehomed(true),
            (AuthorityRef::Shard(SOURCE), Fence(3)),
            HeadAt20::Moves(AuthorityRef::Shard(DEST), Fence(4)),
            &rehome_adopt(),
            true,
        ),
        ends_at_24(),
        "(the end, the record, the last re-drive)"
    );
}

/// ★ G-OVERTAKEN-FIRST (F7-1 part (d), (ssss)'s form; §3.90 item 4). A player's hand-over waits in `Promoting` at fence 2
/// with no re-home, its promote acknowledged; at t0 + 20 the head moves from the destination at fence 2 to the source at
/// fence 3. PREDICTED before the run: without (d) it stays and re-drives the promote at each deadline to t0 + 400
/// (FAILS); with (d) it ends at t0 + 24, and the last promote at t0 + 16. ★ The counter, PREDICTED with the build: one
/// overtaken end.
///
/// **Example.** A player walks from System 7 into the galaxy and the galaxy acknowledges, and the player walks back
/// before its picture reaches the gateway. That later hand-over commits at fence 3, and the older one ends.
#[test]
fn g_overtaken_first_a_later_commit_ends_the_hand_over_that_waits_for_its_delivery() {
    assert_eq!(
        overtaken_run(
            SagaState::Promoting {
                new_fence: Fence(2),
                promote_acked: true,
                dest_delivered: false,
                rehome_target: None,
            },
            (AuthorityRef::Shard(DEST), Fence(2)),
            HeadAt20::Moves(AuthorityRef::Shard(SOURCE), Fence(3)),
            &promote_at_2(),
            false,
        ),
        ends_at_24(),
        "(the end, the record, the last re-drive)"
    );
}

/// ★ G-OVERTAKEN-NOT (F7-1 part (d), the guards; §3.90 item 4). (i) The promote not acknowledged, and at t0 + 20 the
/// head moved; (ii) the promote acknowledged, and the head never moved; (iii) the promote acknowledged, and at t0 + 20
/// the head revoked. PREDICTED before the run: each hand-over stays to t0 + 400 and re-drives at each deadline, on both
/// builds. ★ The counter, PREDICTED with the build: no overtaken end.
///
/// **Example.** The gateway's links to the galaxy and to System 7 are cut while the player waits at System 7 after its
/// re-home, and no later crossing commits: the hand-over waits for its picture, as before.
#[test]
fn g_overtaken_not_no_acknowledgement_no_newer_head_or_no_record_keeps_the_hand_over() {
    let head = (AuthorityRef::Shard(SOURCE), Fence(3));
    let moved = HeadAt20::Moves(AuthorityRef::Shard(DEST), Fence(4));
    assert_eq!(
        [
            overtaken_run(rehomed(false), head, moved, &rehome_adopt(), true),
            overtaken_run(rehomed(true), head, HeadAt20::Stays, &rehome_adopt(), true),
            overtaken_run(
                rehomed(true),
                head,
                HeadAt20::Revoked(Fence(3)),
                &rehome_adopt(),
                true
            ),
        ],
        [stays(), stays(), stays()],
        "(no acknowledgement; no newer head; no record)"
    );
}

/// ★ PART (d)'s TABLE (F7-1; §3.90 item 4; its prediction written before its run): [`overtaken_event`] on each operand —
/// the state (`Promoting` with its promote acknowledged, with a re-home or none; `Promoting` with no acknowledgement;
/// `Demoting`; `Releasing`), the head's fence (newer, equal, older, no record) and the event that the rules before gave
/// (a re-drive, a re-home of the run, the session's end). PREDICTED: `Overtaken` only for an acknowledged `Promoting`
/// under a newer head, whatever the event; else the event stands. ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's
/// §3.98 item 4 (b)): the session's end stands over the overtaken end.
///
/// **Example.** A player's hand-over waits for its picture after System 7 acknowledged the re-home at fence 3, and the
/// head names fence 4: the deadline ends it, even where the run or the session's end gave another event.
#[test]
fn overtaken_event_takes_each_operand() {
    let acked = |rehome_target| SagaState::Promoting {
        new_fence: Fence(3),
        promote_acked: true,
        dest_delivered: false,
        rehome_target,
    };
    let events = [
        SagaEvent::Timeout,
        SagaEvent::ReHomeTo { target: SOURCE },
        SagaEvent::SessionEnded,
    ];
    let rows = [
        (acked(None), Some(Fence(4)), true),
        (acked(Some(SOURCE)), Some(Fence(4)), true),
        (acked(None), Some(Fence(3)), false),
        (acked(None), Some(Fence(2)), false),
        (acked(None), None, false),
        (rehomed(false), Some(Fence(4)), false),
        (
            SagaState::Demoting {
                new_fence: Fence(3),
                dest_delivered: false,
            },
            Some(Fence(4)),
            false,
        ),
        (
            SagaState::Releasing {
                new_fence: Fence(3),
            },
            Some(Fence(4)),
            false,
        ),
    ];
    for (state, head, overtaken) in rows {
        for event in events {
            // ★ CORRECTED by F6-5 (ruling PH68; the step 1 plan's §3.98 item 4 (b)): the session's end stands.
            let required = if overtaken & (event != SagaEvent::SessionEnded) {
                SagaEvent::Overtaken
            } else {
                event
            };
            assert_eq!(
                overtaken_event(&state, head, event),
                required,
                "{state:?} under {head:?} with {event:?}"
            );
        }
    }
}

/// ★ G-NO-COPY-LATE (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2; an older fault, found by reading): three answers
/// "no copy", then a fourth one that was late on its line, and right behind it the destination's acknowledgement of the
/// newest promote. The delivery of the player's picture takes longer than one deadline. PREDICTED: on the text before the
/// cure the run of the answers before the acknowledgement goes on, so the deadline at t0 + 41 orders the destination to give
/// up the player that it holds, and lands them at the source again, at the place where they left; with the cure nothing.
///
/// **Example.** The galaxy takes the player at last and says so. An older word of it, "I hold no copy", came through a slow
/// cable one moment before. The player stays in the galaxy.
#[test]
fn g_no_copy_late_an_acknowledgement_ends_the_run_of_the_answers_before_it() {
    let (mut rig, _) = waiting(&player());
    let mut orders = 0;
    for step in 1..=LAST {
        if step == 1 {
            send(&mut rig, false, &realm_grant());
        }
        if [9, 17, 25, 33].contains(&step) {
            send(&mut rig, true, &no_copy());
        }
        if step == 33 {
            send(&mut rig, true, &acknowledged());
        }
        rig.settle();
        let to_dest = decoded(&rig.drain_dest());
        let is_order = |flow: &&InterShardFlow| matches!(flow, InterShardFlow::Demote(_));
        orders += to_dest.iter().filter(is_order).count();
    }
    assert_eq!(
        (orders, head_of(&mut rig, subject()), counts(&mut rig)),
        (0, Some((AuthorityRef::Shard(DEST), Fence(2))), (4, 0, 0)),
        "(the orders to the destination to demote, the player's head, the counters)"
    );
}
