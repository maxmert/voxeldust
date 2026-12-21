//! ★ F8-10's GATE AT THE ORCHESTRATOR, G-KEEP-RUNTIME (ruling PH79; the step 1 plan's §3.109 item 4 (4), each
//! prediction written before its run): the destination's refusal of a loose thing's batch, the keep that goes to the
//! source, and the end of the hand-over at the source's acknowledgement, through the orchestrator's own inbox and
//! deadline scan. Parts (v) and (vi), the dead parties, are in `n9.rs` beside the other dead-shard rules.
//!
//! **Example.** A crate floats out of a hull just after the hull flew from System 7 into the galaxy, and its hand-over
//! goes to System 7, which holds no row of the hull. System 7 refuses the batch; the orchestrator tells the ship's
//! shard to keep the crate, and the hand-over ends when the ship's shard says that it holds the crate again.

use super::*;
use vd_wire::intershard::{CrossingAborted, TRANSIENT_BATCH_STEP, TransferStepRejectReason};

/// A crate's loose hand-over from System 7 (SOURCE) to System 8 (DEST, its realm fence 4) that waits for its adopt,
/// with the peers' queues drained. Returns the hand-over's id.
fn loose_saga_awaiting_its_adopt(rig: &mut Rig) -> TransferId {
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(4),
    );
    let _ = rig.drain_source();
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle();
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    assert_eq!(
        rig.saga_state(batch),
        awaits(BatchHandoffPhase::AwaitAdopt),
        "the saga waits for the adopt"
    );
    let _ = rig.drain_source();
    let _ = rig.drain_dest();
    batch
}

/// The loose hand-over's state in `phase`, at the realm fence 4.
fn awaits(phase: BatchHandoffPhase) -> SagaState {
    SagaState::BatchHandoff {
        phase,
        new_fence: Fence(4),
    }
}

/// `flow` from the destination (`from_dest`) or from the source, then one settle.
fn send_from(rig: &mut Rig, from_dest: bool, flow: &InterShardFlow) {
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
    rig.settle();
}

/// The destination's refusal of `batch`.
fn refusal(batch: TransferId) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::Rejected {
        transfer_id: batch,
        step_id: TRANSIENT_BATCH_STEP,
        reason: TransferStepRejectReason::SpatialPrecondition,
    })
}

/// The keep of `batch`'s thing, as the orchestrator sends it to the source.
fn keep(batch: TransferId) -> CrossingAborted {
    CrossingAborted {
        subject: subject(),
        transfer: batch,
    }
}

/// The orchestrator's two refusal counters: (the refusals that moved a saga, the others).
fn refusals(rig: &mut Rig) -> (u64, u64) {
    let runtime = rig.orch.world_mut().resource::<SagaRuntimeRes>();
    (
        runtime.transient_refusals(),
        runtime.transient_refusals_foreign(),
    )
}

/// Settles of the orchestrator until the source gets `flow` (at most 64); whether it came.
fn settle_until_source_gets(rig: &mut Rig, flow: &InterShardFlow) -> bool {
    let wanted = flow_inbound(flow);
    for _ in 0..64 {
        rig.settle();
        if rig.drain_source().contains(&wanted) {
            return true;
        }
    }
    false
}

/// ★ G-KEEP-RUNTIME (i) to (iv) (§3.109 item 4 (4)). A loose saga B waits for its adopt. (ii) A `Rejected` at
/// `TRANSIENT_BATCH_STEP` from another node (the source): counted, no change, no keep. (i) The same from its
/// destination: the source gets `CrossingAborted { the thing's key, B }`, and the saga is in `KeepAtSource`. (iii) A
/// deadline in `KeepAtSource` sends the keep again. (iv) The source's `CrossingAbortedAck` of B: no live saga, no
/// go-token, and no saga or token record in the store. PREDICTED: does not build on the scaffold (the phase is new);
/// after the build, all as above: (AwaitAdopt, no keep, (0, 1)), (KeepAtSource, the keep, (1, 1)), the keep again,
/// and (0 sagas, no token, (0, 0) records).
#[test]
fn g_keep_runtime_a_refused_batch_keeps_its_thing_at_its_source_and_ends_at_the_acknowledgement() {
    let mut rig = Rig::new();
    let batch = loose_saga_awaiting_its_adopt(&mut rig);
    let keep_flow = InterShardFlow::CrossingAborted(keep(batch));
    send_from(&mut rig, false, &refusal(batch));
    let foreign = (
        rig.saga_state(batch),
        rig.drain_source().contains(&flow_inbound(&keep_flow)),
        refusals(&mut rig),
    );
    send_from(&mut rig, true, &refusal(batch));
    let refused = (
        rig.saga_state(batch),
        rig.drain_source().contains(&flow_inbound(&keep_flow)),
        refusals(&mut rig),
    );
    let again = settle_until_source_gets(&mut rig, &keep_flow);
    send_from(
        &mut rig,
        false,
        &InterShardFlow::CrossingAbortedAck(keep(batch)),
    );
    let (tokens, _, records) = token_books(&mut rig);
    assert_eq!(
        (foreign, refused, again, rig.live(), tokens, records),
        (
            (awaits(BatchHandoffPhase::AwaitAdopt), false, (0, 1)),
            (awaits(BatchHandoffPhase::KeepAtSource), true, (1, 1)),
            true,
            0,
            vec![],
            (0, 0)
        ),
        "(the foreign refusal, the destination's refusal, the keep again, live sagas, tokens, the store's records)"
    );
}
