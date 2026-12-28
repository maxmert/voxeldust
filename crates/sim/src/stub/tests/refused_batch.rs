//! ★ F8-10's GATES AT ONE SHARD: A BATCH THAT ITS DESTINATION CANNOT PLACE (D-PHYS-1 (hhhhhhh); ruling PH79; the step 1
//! plan's §3.109 item 4, each prediction written before its run).
//!
//! The rig is the shard's own schedule at the rig's tick (0.05 s), its realm System 7 granted at fence 1. A batch comes
//! from the ship's shard with one crate whose pose stands in the frame of a hull's realm that this shard does not
//! author: the case of a hull's realm that still names its old parent. G-REFUSE-DEST (gate 1) and G-REFUSE-RULES (gate
//! 2) read the destination; G-KEEP-SOURCE (gate 5) reads the source. Each gate runs on two shard kinds (HR4).
//!
//! **Example.** A pilot flies a cargo hull out of System 7 into the galaxy, and a crate of ore floats out of the cargo
//! door before the hull's realm hears that the galaxy is its new parent. The crate's hand-over goes to System 7, which
//! holds no row of the hull any more.

use super::*;
use vd_wire::intershard::{GENESIS_STAY, TransferStepRejectReason};

/// The ship's shard: the sender of the batch.
const SHIP_NODE: NodeId = NodeId(9);
/// The hand-over that System 7 cannot place.
const B: TransferId = TransferId(0x00F8_10B1);
/// Another hand-over of the same crate.
const OTHER: TransferId = TransferId(0x00F8_10B2);

/// The hull whose realm the crate leaves: System 7 authors no row of it.
fn hull() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 1, 0)
}

/// The crate.
fn crate_() -> EntityId {
    EntityId::pack(EntityKind::Debris, 9, 1, 0)
}

/// The crate 22.5 m out on the hull's −Z, moving out at 1 m/s in the hull's frame.
fn in_the_hull() -> StampedPose {
    StampedPose {
        vel: DVec3::new(0.0, 0.0, -1.0),
        ..StampedPose::at_rest(
            FrameRef::ShipLocal { ship: hull() },
            DVec3::new(0.0, 0.0, -22.5),
            UniverseTick(1),
        )
    }
}

/// The hand-over `B` from the hull's realm with `items` copies of the crate in the hull's frame (0 or 1).
fn batch_b(items: usize) -> InterShardFlow {
    InterShardFlow::Transfer(TransferEnvelope {
        transfer_id: B,
        universe_epoch: vd_core::EpochId(1),
        schema_version: TRANSFER_SCHEMA_VERSION,
        fence: Fence(1),
        step_id: TRANSIENT_BATCH_STEP,
        class: DurabilityClass::Transient,
        payload: TransitionPayload::TransientBatch {
            from_realm: RealmId::Ship(hull()),
            to_realm: config().realm,
            src_realm_fence: Fence(1),
            dst_realm_fence: Fence(1),
            source_tick: TickId(1),
            items: (0..items)
                .map(|_| TransientItem {
                    entity: crate_(),
                    pose: in_the_hull(),
                    state: vec![],
                })
                .collect(),
        },
    })
}

/// The destination's refusal of `B`.
fn refusal() -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::Rejected {
        transfer_id: B,
        step_id: TRANSIENT_BATCH_STEP,
        reason: TransferStepRejectReason::SpatialPrecondition,
    })
}

/// What a shard holds of `B` and of the crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Holds {
    /// A copy of the crate, in any state.
    copy: bool,
    /// `B` kept in the book's third part (rule E-3).
    kept: bool,
    /// `B`'s row ([`AppliedSteps`]).
    row: bool,
}

fn holds(rig: &Rig) -> Holds {
    let owned = rig.world.resource::<OwnedTransients>();
    Holds {
        copy: owned.0.get(&crate_()).is_some(),
        kept: owned.2.kept_id(B).is_some(),
        row: rig
            .world
            .resource::<AppliedSteps>()
            .is_applied(B, TRANSIENT_BATCH_STEP),
    }
}

/// A rig of `kind`, its realm granted.
fn rig_of(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    rig
}

/// Two deliveries of `flow` from the ship's shard on a rig of `kind`: after each, the flows to the orchestrator and
/// what the rig holds.
fn deliver_twice(kind: NodeKind, flow: &InterShardFlow) -> Vec<(Vec<InterShardFlow>, Holds)> {
    let mut rig = rig_of(kind);
    (0..2)
        .map(|_| {
            let sent = rig.tick(vec![wire_msg(SHIP_NODE, MsgClass::Saga, flow)]);
            (flows_to(&sent, ORCH), holds(&rig))
        })
        .collect()
}

/// ★ G-REFUSE-DEST (gate 1; §3.109 item 4 (1)). A destination gets a batch whose one item stands in the frame of a
/// hull's realm that it does not author. (i) It sends `Rejected { B, TRANSIENT_BATCH_STEP, SpatialPrecondition }` and
/// no `CopyAdopted`. (ii) It keeps nothing and writes no row of `B`. (iii) A second delivery sends `Rejected` again.
/// (iv) The same bits on both shard kinds. PREDICTED ON THE SCAFFOLD: FAILS at (i) (a `CopyAdopted` of a kept batch).
#[test]
fn g_refuse_dest_a_batch_that_its_destination_cannot_place_is_refused_and_nothing_is_kept() {
    let nothing = Holds {
        copy: false,
        kept: false,
        row: false,
    };
    let on_system = deliver_twice(system_kind(), &batch_b(1));
    assert_eq!(
        on_system[0],
        (vec![refusal()], nothing),
        "(i)-(ii) the first delivery: the refusal, and nothing kept"
    );
    assert_eq!(
        on_system[1],
        (vec![refusal()], nothing),
        "(iii) the second delivery: the refusal again"
    );
    assert_eq!(
        deliver_twice(planet_kind(), &batch_b(1)),
        on_system,
        "(iv) the same bits on both shard kinds"
    );
}

/// ★ G-REFUSE-RULES (gate 2; §3.109 item 4 (2)). (a) A batch with no item is kept as today (rule E-3): its id
/// acknowledged, the batch kept, its row written. (b) A batch whose one item meets a copy of its thing that this shard
/// holds already is answered as today (D1): the item does not land, and the batch is kept. The same bits on both shard
/// kinds. PREDICTED: PASSES on the scaffold and after the build.
#[test]
fn g_refuse_rules_a_batch_with_no_item_and_a_batch_of_a_thing_held_here_keep_todays_rules() {
    let adopted = InterShardFlow::TransferAck(TransferAck::CopyAdopted {
        transfer_id: B,
        step_id: TRANSIENT_BATCH_STEP,
        adopt: rig_adopt(1),
    });
    let kept = Holds {
        copy: false,
        kept: true,
        row: true,
    };
    // (a) No item: the kept id at each delivery, and the re-drive of the kept batch in the same tick (the redelivery of
    // a kept batch acknowledges it again).
    let twice = vec![adopted.clone(), adopted.clone()];
    let on_system = deliver_twice(system_kind(), &batch_b(0));
    assert_eq!(
        on_system,
        vec![(twice.clone(), kept), (twice.clone(), kept)],
        "(a) a batch with no item is kept and acknowledged (E-3)"
    );
    assert_eq!(
        deliver_twice(planet_kind(), &batch_b(0)),
        on_system,
        "(a) the same bits on both shard kinds"
    );
    // (b) The crate is held here already, in the realm's own frame, as a thing of another stay; the batch's item comes
    // in the same frame, so it converts, and D1 refuses it.
    let here = |kind: NodeKind| {
        let mut rig = rig_of(kind);
        let pose = StampedPose::at_rest(config().frame, DVec3::new(5.0, 0.0, 0.0), UniverseTick(1));
        rig.world.resource_mut::<OwnedTransients>().0.insert(
            crate_(),
            Transient {
                pose,
                anchor_fence: Fence(1),
                status: TransientStatus::Held { outbound: None },
                prev_at: pose.universe_tick,
                prev_offset: pose.pos,
                stay: OTHER,
            },
        );
        let flow = match batch_b(1) {
            InterShardFlow::Transfer(mut env) => {
                if let TransitionPayload::TransientBatch { items, .. } = &mut env.payload {
                    items[0].pose = pose;
                }
                InterShardFlow::Transfer(env)
            }
            other => other,
        };
        let sent = rig.tick(vec![wire_msg(SHIP_NODE, MsgClass::Saga, &flow)]);
        let owned = rig.world.resource::<OwnedTransients>();
        (
            flows_to(&sent, ORCH),
            holds(&rig),
            owned.0[&crate_()].stay,
            rig.world
                .resource::<StubStats>()
                .transient_items_already_here,
        )
    };
    let on_system = here(system_kind());
    assert_eq!(
        on_system,
        (
            twice,
            Holds {
                copy: true,
                kept: true,
                row: true,
            },
            OTHER,
            1
        ),
        "(b) D1 refuses the item of a thing held here, and E-3 keeps the batch"
    );
    assert_eq!(
        here(planet_kind()),
        on_system,
        "(b) the same bits on both shard kinds"
    );
}

/// One case of G-KEEP-SOURCE: the crate held as `status` with stay `GENESIS_STAY`, then `aborts` keeps of `B` from the
/// orchestrator. After each: the flows to the orchestrator, the crate's status and stay, and `crossing_abort_stale`.
fn keep_case(
    kind: NodeKind,
    status: TransientStatus,
    aborts: usize,
) -> Vec<(Vec<InterShardFlow>, TransientStatus, TransferId, u64)> {
    let mut rig = rig_of(kind);
    let pose = StampedPose {
        vel: DVec3::new(0.0, 0.0, -1.0),
        ..StampedPose::at_rest(config().frame, DVec3::new(0.0, 0.0, -5.0), UniverseTick(1))
    };
    rig.world.resource_mut::<OwnedTransients>().0.insert(
        crate_(),
        Transient {
            pose,
            anchor_fence: Fence(1),
            status,
            prev_at: pose.universe_tick,
            prev_offset: pose.pos,
            stay: GENESIS_STAY,
        },
    );
    let keep = InterShardFlow::CrossingAborted(CrossingAborted {
        subject: DirectoryKey::Entity(crate_()),
        transfer: B,
    });
    (0..aborts)
        .map(|_| {
            let sent = rig.tick(vec![wire_msg(ORCH, MsgClass::Saga, &keep)]);
            let owned = rig.world.resource::<OwnedTransients>();
            let copy = owned.0[&crate_()];
            (
                flows_to(&sent, ORCH),
                copy.status,
                copy.stay,
                rig.world.resource::<StubStats>().crossing_abort_stale,
            )
        })
        .collect()
}

/// ★ G-KEEP-SOURCE (gate 5; §3.109 item 4 (5)). A source holds the crate as `Held` with `B` as its outbound, and the
/// orchestrator sends the keep (`CrossingAborted { Entity(crate), B }`): the copy is `Held` with no outbound and stay
/// `B`, and the acknowledgement goes. A second keep: no change, the acknowledgement, `crossing_abort_stale` (the copy
/// is free). A `Crossing` copy of `B`: as the first. A `Departing` copy of `B`: ★ RESTATED (F8-16c; ruling PH83; the step 1
/// plan's §3.125, rule B-9): as the first too, because the keep comes also where the destination lost its copy behind the
/// release (it did not change, and nobody stepped the crate any more). A copy in
/// another batch: no change, `crossing_abort_stale`. The same bits on both shard kinds. PREDICTED ON THE SCAFFOLD:
/// FAILS at the first case (the copy stays `Held` with `B` as its outbound, and `crossing_abort_stale` reads 1).
#[test]
fn g_keep_source_the_keep_gives_the_crate_back_to_its_realm_with_the_stay_of_the_refused_hand_over()
{
    let ack = InterShardFlow::CrossingAbortedAck(CrossingAborted {
        subject: DirectoryKey::Entity(crate_()),
        transfer: B,
    });
    let free = TransientStatus::Held { outbound: None };
    for kind in [system_kind(), planet_kind()] {
        // The first keep, then a second one: the copy is free then, so the second keep is stale.
        assert_eq!(
            keep_case(kind, TransientStatus::Held { outbound: Some(B) }, 2),
            vec![
                (vec![ack.clone()], free, B, 0),
                (vec![ack.clone()], free, B, 1)
            ],
            "a copy that left in B is kept, with B its stay; a second keep changes nothing ({kind:?})"
        );
        // A copy that waits to leave in B.
        let crossing = TransientStatus::Crossing {
            dest: NodeId(5),
            to_realm: RealmId::Galaxy(1),
            dst_realm_fence: Fence(1),
            batch: B,
            to_parent: None,
        };
        assert_eq!(
            keep_case(kind, crossing, 1),
            vec![(vec![ack.clone()], free, B, 0)],
            "a copy that waits to leave in B is kept, with B its stay ({kind:?})"
        );
        // A copy released by B, and a copy in another batch.
        let departing = TransientStatus::Departing { batch: B };
        assert_eq!(
            keep_case(kind, departing, 1),
            vec![(vec![ack.clone()], free, B, 0)],
            "a released copy is kept, with B its stay ({kind:?})"
        );
        let other = TransientStatus::Held {
            outbound: Some(OTHER),
        };
        assert_eq!(
            keep_case(kind, other, 1),
            vec![(vec![ack.clone()], other, GENESIS_STAY, 1)],
            "a copy in another batch does not change, and the keep is stale ({kind:?})"
        );
    }
}
