//! ★ G-ASKED, THE ORCHESTRATOR'S PART (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10): A REQUEST WHOSE HAND-OVER
//! WAS ABORTED STARTS NOTHING UNTIL ITS SOURCE HEARD THE ABORT. A source knows one hand-over of each thing, by its id. The
//! abort of that hand-over and the source's repeated request can wait on one broken line and pass each other at the heal: the
//! source hears that its hand-over is over, and the orchestrator hears the request of the same hand-over once more.
//!
//! **Example.** A ship flies out of System 7 while the cable of System 7's computer is broken for 15 seconds. The
//! orchestrator gave the hand-over up long ago, and System 7 asked again before it heard so. The old request comes with the
//! heal. The ship's hand-over must not start from it: System 7 has given the pilot the engine back.

use super::*;

/// The thing that asks to leave System 7.
#[derive(Clone, Copy, Debug)]
enum Leaves {
    Player,
    Hull,
}

impl Leaves {
    fn key(self) -> DirectoryKey {
        match self {
            Leaves::Player => subject(),
            Leaves::Hull => hull_key(),
        }
    }

    /// The hand-over that System 7 asks for at fence 1, as its attempt `attempt`.
    fn hand_over(self, attempt: u32) -> TransferId {
        crossing_transfer_id(self.key(), Fence(1), attempt)
    }

    /// System 7's request at fence 1, its attempt `attempt`, comes to the orchestrator, which steps.
    fn asks(self, rig: &mut Rig, attempt: u32) {
        match self {
            Leaves::Player => rig.crossing_request(CrossingRequest {
                attempt,
                ..crossing_req(Fence(1))
            }),
            Leaves::Hull => {
                let request = vd_wire::intershard::ExteriorCrossingRequest {
                    attempt,
                    ..exterior_req(Fence(1))
                };
                rig.exterior_request(request, false);
            }
        }
        rig.settle();
    }

    /// The abort of the hand-over `transfer`, as the orchestrator says it and as the source gives it back.
    fn abort_of(self, transfer: TransferId) -> vd_wire::intershard::CrossingAborted {
        vd_wire::intershard::CrossingAborted {
            subject: self.key(),
            transfer,
        }
    }
}

/// System 7 asked for the hand-over of `thing`, and the orchestrator aborted it: System 7 refused its flush. The abort's
/// reply waits for System 7's acknowledgement. Every drain is empty.
fn aborted(thing: Leaves) -> Rig {
    let mut rig = Rig::new();
    rig.grant_key(thing.key(), AuthorityRef::Shard(SOURCE), Fence(1));
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        Fence(5),
    );
    rig.grant_key(
        DirectoryKey::Session(CROSSING_SESSION),
        AuthorityRef::Gateway(GATEWAY),
        Fence(3),
    );
    thing.asks(&mut rig, 0);
    let transfer = thing.hand_over(0);
    if matches!(thing, Leaves::Player) {
        rig.ack(TransferControlAck::Prepared {
            transfer,
            result: PrepareResult::Ready,
        });
        rig.ack(TransferControlAck::CutConfirmed {
            transfer,
            marker_seq: 42,
        });
    }
    shard_sends(&mut rig, false, &flush_refusal(transfer, FLUSH_SOURCE_STEP));
    if matches!(thing, Leaves::Player) {
        rig.ack(TransferControlAck::SourceThawed { transfer });
        rig.ack(TransferControlAck::Aborted { transfer });
    }
    let _ = (rig.drain_source(), rig.drain_dest(), rig.drain_gateway());
    rig
}

/// What the gate reads: the live hand-overs, the hand-overs that began since the orchestrator's start, the abort's replies
/// that wait for their acknowledgement, and the requests that were over.
fn reading(rig: &mut Rig) -> (usize, u64, usize, u64) {
    let replies = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .pending_abort_replies_len();
    (
        rig.live(),
        rig.count(SagaRuntimeRes::crossings_started)
            + rig.count(SagaRuntimeRes::exterior_crossings_started),
        replies,
        rig.count(SagaRuntimeRes::crossing_request_over),
    )
}

/// ★ G-ASKED 1 (written before its run). The orchestrator aborted the hand-over of a player, and of a hull, that System 7 asked
/// for at fence 1. Before System 7's acknowledgement the same request comes again, then once more behind a restart of the
/// orchestrator. Then the acknowledgement comes, and System 7's next request, its attempt 1.
///
/// Required, all exact: the old request starts nothing, before the restart and behind it, and it is counted; the next
/// request starts one hand-over, under its own id.
///
/// Example: the pilot's ship asks to leave System 7 again under a new number, once System 7 heard that the first hand-over is
/// over. That one goes through.
///
/// Predicted on the text before the rule: FAILS for both (the old request starts the aborted hand-over again).
#[test]
fn g_asked_1_a_request_whose_hand_over_was_aborted_starts_nothing() {
    for thing in [Leaves::Player, Leaves::Hull] {
        let mut rig = aborted(thing);
        let before = reading(&mut rig);
        thing.asks(&mut rig, 0);
        let again = reading(&mut rig);
        rig.rebuild();
        thing.asks(&mut rig, 0);
        let behind_a_restart = reading(&mut rig);
        let heard = thing.abort_of(thing.hand_over(0));
        shard_sends(&mut rig, false, &InterShardFlow::CrossingAbortedAck(heard));
        let acknowledged = reading(&mut rig);
        thing.asks(&mut rig, 1);
        let next = reading(&mut rig);
        let is_live = rig
            .orch
            .world_mut()
            .resource::<SagaRuntimeRes>()
            .sagas
            .contains_key(&thing.hand_over(1));
        assert_eq!(
            [before, again, behind_a_restart, acknowledged, next],
            [
                (0, 1, 1, 0),
                (0, 1, 1, 1),
                (0, 0, 1, 1),
                (0, 0, 0, 1),
                (1, 1, 0, 1),
            ],
            "{thing:?}: (hand-overs that live, that began, abort replies that wait, requests that were over) behind the \
             abort, the old request, a restart with the old request, the acknowledgement, the next request"
        );
        assert!(is_live, "{thing:?}: the next hand-over has its own id");
    }
}
