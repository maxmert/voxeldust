//! ★ G-ASKED, THE SHARD'S PART (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10): A HAND-OVER TAKES A THING ONLY FROM A
//! SOURCE THAT ASKS FOR IT NOW. A source knows one hand-over of each thing, the one in flight here. A flush of any other one
//! ships no place: it is answered at once, and the orchestrator ends that hand-over. So each place that leaves has its hold.
//!
//! **Example.** A ship flies out of System 7 behind a broken cable. The orchestrator gave its hand-over up, and System 7's old
//! request started it a second time. System 7 has given the pilot the engine back and asks under a new number. The flush of
//! the old hand-over must not take the ship: the galaxy would fly it from the record, and System 7 by the pilot's stick.

use super::containment::{
    Asker, FlushAnswer, OUTSIDE, asker_rig, asks_of, flush_answers, flush_of_attempt,
};
use super::*;

/// The abort of the thing's hand-over that its shard asked for as the attempt `attempt`.
fn abort_of(thing: Asker, attempt: u32) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::CrossingAborted(CrossingAborted {
            subject: thing.key(),
            transfer: crossing_transfer_id(thing.key(), Fence(1), attempt),
        }),
    )
}

/// What one tick of the gate reads: what the shard asked for, with the attempt; what it answered about a flush; and whether it
/// holds the thing for a hand-over.
type Heard = (Vec<(RealmId, u32)>, Vec<FlushAnswer>, bool);

/// A shard of the kind `kind` whose `thing` stands outside its realm. The words of each entry come in the tick that follows
/// the last one, from tick 2 on.
fn hears(kind: NodeKind, thing: Asker, words: Vec<Vec<Inbound>>) -> Vec<Heard> {
    let mut rig = asker_rig(kind, thing);
    (2..)
        .zip(words)
        .map(|(t, inbound)| {
            thing.put(&mut rig, OUTSIDE, DVec3::ZERO);
            rig.set_local_tick(t);
            let sent = rig.tick(inbound);
            (asks_of(&sent), flush_answers(&sent), thing.is_held(&rig))
        })
        .collect()
}

/// ★ G-ASKED 2 (written before its run). A player, and a hull, stands outside its realm.
/// 1. Tick 2: the shard asks for the first time (its attempt 0).
/// 2. Tick 3: the abort of that hand-over and its flush come in one tick, as at the heal of a cut.
/// 3. Tick 4: the same flush once more, while the shard asks as its attempt 1.
/// 4. Tick 5: the flush of the attempt 1.
/// 5. Tick 6: the flush of the attempt 0 a last time.
///
/// Required, exact, on two shard kinds (HR4): the flush of the attempt 0 is refused at once each time, and it never starts and
/// never ends a hold; the flush of the attempt 1 ships the place and holds the thing.
///
/// Predicted on the text before the rule: FAILS for both: each flush of the attempt 0 ships the thing's place, and nothing holds
/// the thing at the ticks 3 and 4.
#[test]
fn g_asked_2_a_flush_of_another_hand_over_ships_no_place() {
    for thing in [Asker::Player, Asker::Hull] {
        let flush = |attempt| flush_of_attempt(thing.key(), PARENT_REALM, attempt);
        let refused = |attempt| {
            FlushAnswer::Refused(
                crossing_transfer_id(thing.key(), Fence(1), attempt),
                FLUSH_SOURCE_STEP,
                vd_wire::intershard::TransferStepRejectReason::SpatialPrecondition,
            )
        };
        let shipped = FlushAnswer::Shipped(crossing_transfer_id(thing.key(), Fence(1), 1));
        let words = || {
            vec![
                vec![],
                vec![abort_of(thing, 0), flush(0)],
                vec![flush(0)],
                vec![flush(1)],
                vec![flush(0)],
            ]
        };
        let asks_once_more = vec![(PARENT_REALM, 1)];
        let required: Vec<Heard> = vec![
            (vec![(PARENT_REALM, 0)], vec![], false),
            (asks_once_more.clone(), vec![refused(0)], false),
            (vec![], vec![refused(0)], false),
            (vec![], vec![shipped], true),
            // (Its request of tick 3 is three ticks old, so it is said again.)
            (asks_once_more, vec![refused(0)], true),
        ];
        for kind in [system_kind(), planet_kind()] {
            assert_eq!(
                hears(kind, thing, words()),
                required,
                "{thing:?} on {kind:?}: at each tick (what it asks for, its answers about a flush, whether it is held)"
            );
        }
    }
}

/// ★ G-ASKED 2b (written before its run): A SOURCE THAT STARTS AGAIN. A new process of the shard holds the thing, outside its
/// realm, and it has asked for nothing yet. The flush of a hand-over that its earlier process asked for comes in its first
/// tick. Required, exact, on two shard kinds: the flush is refused at once and holds nothing, and the shard asks for the
/// thing's hand-over by itself in that tick.
///
/// Example: System 7's computer starts again while a ship leaves System 7. Its file gives the ship back at the last place that
/// it stored. The hand-over of before must not carry the ship to the galaxy from there.
///
/// Predicted on the text before the rule: FAILS for both (the place goes out).
#[test]
fn g_asked_2b_a_source_that_starts_again_ships_no_place_for_its_earlier_life() {
    for thing in [Asker::Player, Asker::Hull] {
        for kind in [system_kind(), planet_kind()] {
            let flush = flush_of_attempt(thing.key(), PARENT_REALM, 0);
            let refused = FlushAnswer::Refused(
                crossing_transfer_id(thing.key(), Fence(1), 0),
                FLUSH_SOURCE_STEP,
                vd_wire::intershard::TransferStepRejectReason::SpatialPrecondition,
            );
            assert_eq!(
                hears(kind, thing, vec![vec![flush]]),
                vec![(vec![(PARENT_REALM, 0)], vec![refused], false)],
                "{thing:?} on {kind:?}: (what it asks for, its answer about the flush, whether it is held)"
            );
        }
    }
}
