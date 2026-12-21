//! ★ F8-11, PART A (ruling PH80; the step 1 plan's §3.110 part A; D-PHYS-1 (nnnnnn)): THE TARGET ADOPTS ONLY WHEN THE
//! FIRST DESTINATION IS FENCED. The gate G-REHOME-FENCED through the orchestrator's own tick, on F7-1's rig
//! (`no_copy.rs`). Its prediction was written before its run (§3.110 item 4 (1)), and it uses only the API of
//! `95815390`, so it runs on the build before the cure and after it.
//!
//! The rig is F7-1's: a hand-over waits in `Promoting` at fence 2 with no re-home; the thing's head names the
//! destination (DEST) at fence 2; the source (SOURCE) holds System 7's realm, the realm of the flushed place (its grant
//! comes at the step of t0 + 1); the destination answers "no copy" one step after each promote, so the run ripens at
//! the deadline t0 + 40 and re-homes the thing to the source at fence 3. Each tick of a reading is counted from t0.

use super::no_copy::{
    Counts, Thing, clock, counts, demote_acked, head_of, hull, no_copy, player, realm_grant, send,
    waiting,
};
use super::*;

/// The last step that the gate drives, counted from t0.
const LAST: u64 = 200;

/// The readings of a re-home by a run: the first tick (from t0) of the order to the destination to demote at fence 3,
/// the first tick of the re-home (the adopt) at the source, and the thing's head at the step of that order.
#[derive(Debug, PartialEq, Eq)]
struct Fenced {
    order: Option<u64>,
    adopt: Option<u64>,
    head_at_order: Option<(AuthorityRef, Fence)>,
}

/// Drive the rig for [`LAST`] steps. The source's grant of System 7's realm comes at step 1. The destination answers
/// "no copy" one step after each promote. One step after the first order to the destination to demote, the SOURCE sends
/// a `DemoteAck` of the hand-over (a late or stray acknowledgement: the source holds no copy to fence), and three steps
/// after it the DESTINATION acknowledges the order.
fn drive_fenced(rig: &mut Rig, t0: u64, thing: &Thing) -> Fenced {
    let promote = InterShardFlow::Promote(PromoteCmd {
        transfer: XFER,
        subject: thing.key,
        new_fence: Fence(2),
        step_id: PROMOTE_STEP,
        source: SOURCE,
    });
    let order = InterShardFlow::Demote(DemoteCmd {
        transfer: XFER,
        subject: thing.key,
        new_owner_fence: Fence(3),
        step_id: DEMOTE_STEP,
    });
    let mut fenced = Fenced {
        order: None,
        adopt: None,
        head_at_order: None,
    };
    // Each flow that a peer sends at the start of a step: (the step, the destination sends it, the flow).
    let mut due: Vec<(u64, bool, InterShardFlow)> = Vec::new();
    for step in 1..=LAST {
        let (now_due, later): (Vec<_>, Vec<_>) = due.into_iter().partition(|(at, ..)| *at == step);
        due = later;
        for (_, from_dest, flow) in now_due {
            send(rig, from_dest, &flow);
        }
        if step == 1 {
            send(rig, false, &realm_grant());
        }
        rig.settle();
        let now = clock(rig) - t0;
        let to_dest = decoded(&rig.drain_dest());
        let to_source = decoded(&rig.drain_source());
        let _ = rig.drain_gateway();
        if to_dest.contains(&promote) {
            due.push((step + 1, true, no_copy()));
        }
        if to_source.contains(&thing.rehome) {
            let _ = fenced.adopt.get_or_insert(now);
        }
        if to_dest.contains(&order) && fenced.order.is_none() {
            fenced.order = Some(now);
            fenced.head_at_order = head_of(rig, thing.key);
            due.push((step + 1, false, demote_acked()));
            due.push((step + 3, true, demote_acked()));
        }
    }
    fenced
}

/// The readings of one gate: its [`Fenced`], the thing's head after the run, the orchestrator's [`Counts`], and (★ with
/// the build, its prediction written before its run) the `DemoteAck`s that moved nothing (`demote_acks_foreign`).
type Readings = (Fenced, Option<(AuthorityRef, Fence)>, Counts, u64);

/// One run of `thing`'s hand-over through [`drive_fenced`].
fn fenced_run(thing: &Thing) -> Readings {
    let (mut rig, t0) = waiting(thing);
    let fenced = drive_fenced(&mut rig, t0, thing);
    let foreign = rig
        .orch
        .world_mut()
        .resource::<SagaRuntimeRes>()
        .demote_acks_foreign();
    (
        fenced,
        head_of(&mut rig, thing.key),
        counts(&mut rig),
        foreign,
    )
}

/// The readings that §3.110 item 4 (1) predicts after the build: the order at t0 + 40 alone, with the head on the
/// source at fence 3 from that commit; the source's acknowledgement at t0 + 41 moves nothing; the adopt at t0 + 43 with
/// the destination's acknowledgement; the head on the source at fence 3 after the run; 4 answers armed the run, 1
/// re-home by the run, no other proof; ★ the counter, PREDICTED with the build before its run: 1 `DemoteAck` moved
/// nothing (the source's).
fn adopted_after_the_order() -> Readings {
    (
        Fenced {
            order: Some(40),
            adopt: Some(43),
            head_at_order: Some((AuthorityRef::Shard(SOURCE), Fence(3))),
        },
        Some((AuthorityRef::Shard(SOURCE), Fence(3))),
        (4, 1, 0),
        1,
    )
}

/// ★ G-REHOME-FENCED (F8-11 part A; §3.110 item 4 (1)), A PLAYER. PREDICTED before the run, on the scaffold
/// (`95815390` with the new tests only): FAILS — the adopt and the order at t0 + 40, at the same step, before any
/// acknowledgement. After the build: [`adopted_after_the_order`].
///
/// **Example.** A player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut, so the
/// galaxy answers "no copy" to each promote. When the run of answers ripens, the orchestrator orders the galaxy to
/// demote first, and System 7 lands the player again only at the galaxy's answer, so a late promote that flipped the
/// galaxy's copy never leaves two shards that hold the player.
#[test]
fn g_rehome_fenced_a_player_adopts_only_after_the_destinations_answer() {
    assert_eq!(
        fenced_run(&player()),
        adopted_after_the_order(),
        "(the order, the adopt and the head at the order; the player's head; the counters)"
    );
}

/// ★ G-REHOME-FENCED (F8-11 part A; §3.110 item 4 (1)), A HULL: as for a player, for a hull's walk (its key, its
/// exterior bytes). PREDICTED before the run, on the scaffold: FAILS (the adopt and the order at t0 + 40). After the
/// build: [`adopted_after_the_order`].
///
/// **Example.** A cargo hull flies from System 7 into the galaxy, and the galaxy answers "no copy" to each promote.
/// System 7 takes the hull back as its child only after the galaxy has fenced its own copy of the hull.
#[test]
fn g_rehome_fenced_a_hull_adopts_only_after_the_destinations_answer() {
    assert_eq!(
        fenced_run(&hull()),
        adopted_after_the_order(),
        "(the order, the adopt and the head at the order; the hull's head; the counters)"
    );
}
