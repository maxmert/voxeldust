//! ★ G-CRATE-ENDS, THE SHARD'S PART (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-9; D-PHYS-1 (lllllllllllll)): A LOOSE
//! THING'S HAND-OVER ENDS ONLY WHERE ITS SOURCE HOLDS NO COPY OF IT. The two words of a shard that the rule changes: the
//! source's answer to "your copy is over", and the destination's answer to a batch that comes again for a thing that it
//! holds. (The third one, the keep of a released copy, is a case of G-KEEP-SOURCE in `refused_batch.rs`.) ★ And the keep of a
//! thing that never left: it spends the id of its hand-over. Each gate runs on two shard kinds (HR4), and each prediction was
//! written before its run.
//!
//! **Example.** A crate flies from System 7 into the galaxy, and in that moment the cable of System 7's computer breaks.
//! The galaxy takes the crate alone. Behind the heal System 7 hears one word about the crate, that its old copy is over,
//! and the old copy goes.

use super::*;
use vd_wire::intershard::GENESIS_STAY;

/// The hand-over.
const B: TransferId = TransferId(0x00F8_16B9);
/// Another hand-over of the same crate.
const OTHER: TransferId = TransferId(0x00F8_16BA);

/// The crate.
fn crate_() -> EntityId {
    EntityId::pack(EntityKind::Debris, 9, 1, 0)
}

/// A shard of `kind` with its realm granted, and the crate held there as `status` in the stay `stay`; at rest where
/// `at_rest` says so. Its pose is stamped at the rig's tick, so the law takes no step.
fn holds_the_crate(
    kind: NodeKind,
    status: TransientStatus,
    stay: TransferId,
    at_rest: bool,
) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let pose = StampedPose {
        universe_tick: UniverseTick(100),
        ..transient_pose()
    };
    let mut owned = rig.world.resource_mut::<OwnedTransients>();
    owned.0.insert(
        crate_(),
        Transient {
            pose,
            anchor_fence: Fence(1),
            status,
            prev_at: pose.universe_tick,
            prev_offset: pose.pos,
            stay,
        },
    );
    if at_rest {
        owned.rest(crate_(), vec![]);
    }
    rig
}

/// The crate at a shard: the state and the stay of its moving copy, and the stay of its copy at rest.
type Copy = (Option<(TransientStatus, TransferId)>, Option<TransferId>);

fn copy(rig: &Rig) -> Copy {
    let owned = rig.world.resource::<OwnedTransients>();
    (
        owned.0.get(&crate_()).map(|t| (t.status, t.stay)),
        owned.still().get(&crate_()).map(|t| t.stay),
    )
}

/// ★ "YOUR COPY IS OVER" TAKES EACH COPY OF THE HAND-OVER AND NO OTHER ONE. The orchestrator says it behind the
/// destination's proof, twice, as it does until the answer comes. Required, exact, for each state of the source's copy, as
/// (whether the copy is there, the crates counted as handed off) behind each word:
/// - released by this hand-over: it goes (its release counted it);
/// - it left in this hand-over and never heard its release: it goes, and it is counted as handed off, once;
/// - free, or in another hand-over: it stays.
///
/// The source answers each word with the one answer that ends the hand-over. PREDICTED on the text before the rule: FAILS
/// at the second case (the copy stays for good).
#[test]
fn g_crate_ends_the_word_that_a_copy_is_over_takes_each_copy_of_its_hand_over() {
    let is_over = InterShardFlow::ReleaseComplete(TransientHandoff {
        transfer: B,
        step_id: TRANSIENT_RELEASE_STEP,
        fence: Fence(5),
    });
    let answer = InterShardFlow::TransferAck(TransferAck::DropApplied {
        transfer_id: B,
        step_id: TRANSIENT_COMPLETE_STEP,
    });
    for kind in [system_kind(), planet_kind()] {
        let hears = |status: TransientStatus| {
            let mut rig = holds_the_crate(kind, status, GENESIS_STAY, false);
            [1, 2].map(|_| {
                let sent = rig.tick(vec![wire_msg(ORCH, MsgClass::Saga, &is_over)]);
                assert_eq!(flows_to(&sent, ORCH), vec![answer.clone()], "{status:?}");
                let handed_off = rig.world.resource::<StubStats>().transients_handed_off;
                (copy(&rig).0.is_some(), handed_off)
            })
        };
        let left_in = |batch| TransientStatus::Held {
            outbound: Some(batch),
        };
        let states = [
            TransientStatus::Departing { batch: B },
            left_in(B),
            TransientStatus::Held { outbound: None },
            left_in(OTHER),
            TransientStatus::Departing { batch: OTHER },
        ];
        assert_eq!(
            states.map(hears),
            [
                [(false, 0); 2],
                [(false, 1); 2],
                [(true, 0); 2],
                [(true, 0); 2],
                [(true, 0); 2]
            ],
            "[G-CRATE-ENDS, the retire] {kind:?}: (the copy is there, crates handed off) behind each of two words"
        );
    }
}

/// ★ THE KEEP OF A CRATE THAT NEVER LEFT SPENDS THE ID OF ITS HAND-OVER (found by the wide sweep of faults, seed
/// 0x18eed003a7). System 7's computer asked for a crate that flies out, and its cable broke in that moment, so the grant
/// waited on the line. The orchestrator gave the silent computer up and told it to keep the crate. At the heal the computer
/// hears the grant and the keep while its realm is paused, then its realm's head, and then the grants that answer its other
/// old requests. Required, exact, for a crate that moves and for one at rest, with the realm in its lease and with the realm
/// paused, as (the crate's copy, the grants of another stay, the batches that left):
/// - behind the first keep, and behind the second one, the crate is free here and its stay is the hand-over's id;
/// - the old grants move nothing, so no batch leaves with that id.
///
/// Two crates do not change: one whose stay is a later hand-over's id (the keep is late), and one that left in another
/// hand-over. Each keep is acknowledged.
///
/// PREDICTED on the text before the rule: FAILS at the first case (the stay does not change, and the old grant takes the crate
/// out by an id whose hand-over is over).
///
/// **Example.** Behind the heal the crate asks once more, by its new id, and goes over the edge as one crate. Before, the old
/// id began a second hand-over while System 7 kept the crate, so for a quarter of a second there were two crates.
#[test]
fn g_crate_ends_the_keep_of_a_crate_that_never_left_spends_the_id_of_its_hand_over() {
    use crate::stub::pause::{PauseMark, RealmPause};
    let subject = DirectoryKey::Entity(crate_());
    let over =
        vd_wire::intershard::transient_batch_id(subject, config().realm, Fence(1), GENESIS_STAY);
    let keep = CrossingAborted {
        subject,
        transfer: over,
    };
    let grant = InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
        subject,
        dest: DEST_NODE,
        to_realm: OTHER_REALM,
        dst_realm_fence: Fence(1),
        batch: over,
        to_parent: None,
    });
    let free = TransientStatus::Held { outbound: None };
    let left = TransientStatus::Held {
        outbound: Some(OTHER),
    };
    let to_us = |flow: &InterShardFlow| wire_msg(ORCH, MsgClass::Saga, flow);
    let own_head = || head(DirectoryKey::Realm(config().realm), SHARD, Fence(1));
    for kind in [system_kind(), planet_kind()] {
        // The copy behind each of two keeps, the copy behind the realm's head and two old grants, the grants of another stay,
        // and the batches that left.
        let hears = |status, stay, at_rest: bool, is_paused: bool| {
            let mut rig = holds_the_crate(kind, status, stay, at_rest);
            if is_paused {
                rig.world.resource_mut::<RealmAuthority>().0 = None;
                rig.world.resource_mut::<RealmPause>().mark = Some(PauseMark {
                    fence: Fence(1),
                    since: vd_core::TickId(1),
                    released: false,
                });
            }
            let behind_a_keep = [1, 2].map(|_| {
                let sent = rig.tick(vec![to_us(&InterShardFlow::CrossingAborted(keep))]);
                let answers = flows_to(&sent, ORCH);
                let is_acked = answers.contains(&InterShardFlow::CrossingAbortedAck(keep));
                (copy(&rig), is_acked)
            });
            let _ = rig.tick(vec![own_head(), to_us(&grant), to_us(&grant)]);
            let stats = rig.world.resource::<StubStats>();
            let counts = (stats.transient_grant_other_stay, stats.transients_emitted);
            (behind_a_keep, copy(&rig), counts)
        };
        let moving = |status, stay| (Some((status, stay)), None);
        for is_paused in [false, true] {
            assert_eq!(
                [false, true].map(|at_rest| hears(free, GENESIS_STAY, at_rest, is_paused)),
                [moving(free, over), (None, Some(over))].map(|kept| (
                    [(kept, true); 2],
                    kept,
                    (2, 0)
                )),
                "[G-CRATE-ENDS, the keep] {kind:?}, paused: {is_paused}: a crate that moves and one at rest, as ([(the copy, \
                 acknowledged)] behind each of two keeps, the copy behind two old grants, (grants of another stay, batches))"
            );
        }
        let later = moving(free, OTHER);
        assert_eq!(
            hears(free, OTHER, false, false),
            ([(later, true); 2], later, (2, 0)),
            "[G-CRATE-ENDS, the keep] {kind:?}: a late keep changes no later stay"
        );
        let away = moving(left, GENESIS_STAY);
        assert_eq!(
            hears(left, GENESIS_STAY, false, false),
            ([(away, true); 2], away, (0, 0)),
            "[G-CRATE-ENDS, the keep] {kind:?}: a crate in another hand-over does not change"
        );
    }
}

/// ★ A BATCH THAT COMES AGAIN FOR A THING THAT THIS SHARD HOLDS BY THAT VERY HAND-OVER IS PROVEN. A late request started an
/// ended hand-over a second time, so the source ships its batch again, or a batch with no item. Required, exact: the answer
/// is the promote's proof "promoted" with the id 0, nothing lands, and the crate does not change. So for a free crate, one
/// at rest, one that left again and one that was released again; with the batch's row and without it. Two answers are the
/// ordinary acknowledgement and not the proof:
/// - a first batch with no item (the row left): the source and the destination can be one shard there, so the batch is
///   kept, and its hand-over ends in the ordinary way (rule E-3);
/// - a crate that stays here by another hand-over: its item is refused, and the batch is kept (rule E-3).
///
/// PREDICTED on the text before the rule: FAILS (the first four cases get no answer at all).
///
/// **Example.** A crate came from System 8 into System 7 and lies there. An old request of System 8 comes a minute late,
/// and System 8's computer starts the crate's hand-over again. System 7 says that it holds the crate already, and the
/// hand-over ends.
#[test]
fn g_crate_ends_a_batch_that_comes_again_is_proven_where_its_thing_is() {
    let item = || {
        vec![TransientItem {
            entity: crate_(),
            pose: transient_pose(),
            state: vec![],
        }]
    };
    let batch = |items| {
        InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: B,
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
                source_tick: vd_core::TickId(1),
                items,
            },
        })
    };
    let proof = InterShardFlow::TransferAck(TransferAck::PromoteProof {
        transfer_id: B,
        step_id: TRANSIENT_DROP_STEP,
        adopt: 0,
        outcome: CopyOutcome::Promoted,
    });
    let free = TransientStatus::Held { outbound: None };
    let left_again = TransientStatus::Held {
        outbound: Some(OTHER),
    };
    let released_again = TransientStatus::Departing { batch: OTHER };
    for kind in [system_kind(), planet_kind()] {
        // Whether the shard proves the batch, whether nothing changed, and (proofs, adopts, batches kept).
        let comes = |status, stay, at_rest, has_row: bool, items: Vec<TransientItem>| {
            let mut rig = holds_the_crate(kind, status, stay, at_rest);
            if has_row {
                let mut rows = rig.world.resource_mut::<AppliedSteps>();
                let _ = rows.journal_step(B, TRANSIENT_BATCH_STEP);
            }
            let before = copy(&rig);
            let sent = rig.tick(vec![wire_msg(NodeId(50), MsgClass::Saga, &batch(items))]);
            let stats = rig.world.resource::<StubStats>();
            let counts = [
                stats.transient_batches_proven,
                stats.transients_adopted,
                stats.transient_batches_kept,
            ];
            let is_proven = flows_to(&sent, ORCH) == vec![proof.clone()];
            (is_proven, copy(&rig) == before, counts)
        };
        let proven = (true, true, [1, 0, 0]);
        let kept = (false, true, [0, 0, 1]);
        for (status, at_rest) in [
            (free, false),
            (free, true),
            (left_again, false),
            (released_again, false),
        ] {
            assert_eq!(
                [
                    comes(status, B, at_rest, false, item()),
                    comes(status, B, at_rest, true, item()),
                    comes(status, B, at_rest, true, vec![]),
                    comes(status, B, at_rest, false, vec![]),
                ],
                [proven, proven, proven, kept],
                "[G-CRATE-ENDS, the proof] {kind:?}, {status:?}, at rest: {at_rest}: (proven, unchanged, (proofs, adopts, \
                 batches kept)) with no row, with the row, with the row and no item, with neither"
            );
        }
        assert_eq!(
            comes(free, OTHER, false, false, item()),
            kept,
            "[G-CRATE-ENDS, the proof] {kind:?}: a crate that stays here by another hand-over"
        );
    }
}
