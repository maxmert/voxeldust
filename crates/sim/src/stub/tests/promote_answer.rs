//! ★ F7-1 (ruling PH60; the step 1 plan's §3.90): A SHARD ACKNOWLEDGES A PROMOTE ONLY WHERE THE PROMOTE'S STEP IS DONE
//! THERE, AND IT ANSWERS EVERY OTHER PROMOTE "NO COPY". The gates at one shard, each on a star system's shard kind and a
//! planet's (HR4): G-PROMOTE-HELD, G-PROMOTE-NO-COPY, G-PROMOTE-THEN-HELD and G-ENVELOPE-REFUSED. Each prediction was
//! written before its run (§3.90 item 4). Each gate read only the messages and the counters of `2bb1529a`, so it ran on
//! the build before the cure and after it. ★ The shard's new counter (`promotes_no_copy`) joined each answer with the
//! build (§3.90 item 4): its prediction (one for each answer "no copy", none for an acknowledgement) was written before
//! its run.

use super::late::{hull_envelope, hull_pose};
use super::*;

/// What a shard sent back to one promote: (its acknowledgement, the answer "no copy", the answers "no copy" that it
/// counted in that tick).
type Answer = (bool, bool, u64);

/// The acknowledgement alone, and nothing counted.
const ACKED: Answer = (true, false, 0);

/// The answer "no copy" alone, counted once.
const NO_COPY: Answer = (false, true, 1);

/// The answer "no copy" to the promote of the hand-over `transfer`, as the shard sends it to the orchestrator: the
/// loose lane's proof at the promote's step, with no adopt id.
fn no_copy(transfer: TransferId) -> InterShardFlow {
    InterShardFlow::TransferAck(TransferAck::PromoteProof {
        transfer_id: transfer,
        step_id: PROMOTE_STEP,
        adopt: 0,
        outcome: CopyOutcome::NoCopy,
    })
}

/// What the shard sent back to the promote of the hand-over `transfer` in the tick that reads `msgs`.
fn answer(rig: &mut Rig, msgs: Vec<Inbound>, transfer: TransferId) -> Answer {
    let before = rig.world.resource::<StubStats>().promotes_no_copy;
    let sent = rig.tick(msgs);
    (
        saga_ack_to_orch(&sent, TransferControlAck::PromoteAck { transfer }),
        to_orch(&sent).contains(&no_copy(transfer)),
        rig.world.resource::<StubStats>().promotes_no_copy - before,
    )
}

/// The promote of `subject` at `fence` for the hand-over `transfer`, from a source on another node.
fn promote_cmd(transfer: TransferId, subject: DirectoryKey, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Promote(PromoteCmd {
            transfer,
            subject,
            new_fence: fence,
            step_id: PROMOTE_STEP,
            source: NodeId(99),
        }),
    )
}

/// A shard of the kind `kind` that holds its realm.
fn rig_of_kind(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    rig
}

/// A shard of the kind `kind` that holds its realm on [`OWN_REALM`]'s own forest, and the hull that the gates bring in.
fn hull_rig_of_kind(kind: NodeKind) -> (Rig, EntityId) {
    let mut rig = rig_of_kind(kind);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 1000.0),
    ])
    .with_own_realm(OWN_REALM);
    (rig, EntityId::pack(EntityKind::Ship, 1, 1, 0))
}

/// The hull lands as the realm's child at `fence` by the hand-over `transfer`: its envelope, and the head that its
/// commit sends right after it. Returns the fence at which the realm holds the hull after the tick.
fn hull_lands(
    rig: &mut Rig,
    entity: EntityId,
    transfer: TransferId,
    fence: Fence,
) -> Option<Fence> {
    let _ = rig.tick(vec![
        hull_envelope(entity, transfer, fence, 300.0),
        head(DirectoryKey::Ship(entity), SHARD, fence),
    ]);
    rig.world
        .resource::<ExteriorAuthority>()
        .0
        .get(&RealmId::Ship(entity))
        .copied()
}

/// A player's copy here, granted at fence 2: the input slot, then the head that grants it.
fn granted_copy(rig: &mut Rig) {
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
}

/// [`granted_copy`], and the bytes of its crossing (the hand-over 7) land.
fn landed_copy(rig: &mut Rig) {
    granted_copy(rig);
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), crossing_pose())]);
}

/// Case (i) of G-PROMOTE-HELD: a player's promote that flips.
fn held_flip(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    landed_copy(&mut rig);
    answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    )
}

/// Case (ii) of G-PROMOTE-HELD: the promote of (i) again (the journal holds its step).
fn held_again(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    landed_copy(&mut rig);
    let _ = rig.tick(vec![promote_msg(Fence(2), NodeId(99))]);
    answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    )
}

/// Case (iii) of G-PROMOTE-HELD: after the flip at fence 2, the late promote of an older hand-over (8) at fence 1.
fn held_late(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    landed_copy(&mut rig);
    let _ = rig.tick(vec![promote_msg(Fence(2), NodeId(99))]);
    answer(
        &mut rig,
        vec![promote_cmd(
            TransferId(8),
            DirectoryKey::Entity(SUBJECT),
            Fence(1),
        )],
        TransferId(8),
    )
}

/// Cases (iv) and (v) of G-PROMOTE-HELD: the hull lands at fence 7 by the hand-over 51, and the promote of the hand-over
/// `transfer` at `fence` comes (the same hand-over at fence 7, or an older one at fence 6). Returns the fence at which the
/// realm held the hull before the promote, and the answer.
fn held_hull(kind: NodeKind, transfer: TransferId, fence: Fence) -> (Option<Fence>, Answer) {
    let (mut rig, entity) = hull_rig_of_kind(kind);
    let held = hull_lands(&mut rig, entity, TransferId(51), Fence(7));
    let promoted = answer(
        &mut rig,
        vec![promote_cmd(transfer, DirectoryKey::Ship(entity), fence)],
        transfer,
    );
    (held, promoted)
}

/// ★ G-PROMOTE-HELD (F7-1; §3.90 item 4), THE GUARD: each promote whose step is done at the shard is acknowledged, and
/// none is answered "no copy": (i) a player's promote that flips; (ii) the same promote again (the journal); (iii) a
/// late promote (the player owned there at a newer fence); (iv) a hull that the realm holds as its child at the
/// promote's fence; (v) a hull held at a newer fence. PREDICTED before the run: each one `ACKED`, and the realm holds the
/// hull at fence 7 in (iv) and (v); it passes on both builds.
///
/// **Example.** A player walks from the galaxy into System 7, and System 7 promotes its copy: System 7 acknowledges the
/// promote, and the hand-over goes on.
#[test]
fn g_promote_held_a_promote_whose_step_is_done_here_is_acknowledged() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        (
            [held_flip(kind), held_again(kind), held_late(kind)],
            [
                held_hull(kind, TransferId(51), Fence(7)),
                held_hull(kind, TransferId(50), Fence(6)),
            ],
        )
    });
    let required = (
        [ACKED, ACKED, ACKED],
        [(Some(Fence(7)), ACKED), (Some(Fence(7)), ACKED)],
    );
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x ((i) the flip, (ii) the same promote again, (iii) a late \
         promote; (iv) a hull held at the promote's fence, (v) a hull held at a newer fence), each answer (acknowledged, \
         \"no copy\", counted)"
    );
}

/// Case (i) of G-PROMOTE-NO-COPY: a player with no copy here.
fn none_here(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    )
}

/// Case (ii) of G-PROMOTE-NO-COPY: a player's copy that waits for its grant.
fn none_granted(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    )
}

/// Case (iii) of G-PROMOTE-NO-COPY: a granted copy whose crossing's bytes did not land.
fn none_landed(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    granted_copy(&mut rig);
    answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    )
}

/// Case (iv) of G-PROMOTE-NO-COPY: the promote of a hull that the realm does not hold.
fn none_hull(kind: NodeKind) -> Answer {
    let (mut rig, entity) = hull_rig_of_kind(kind);
    answer(
        &mut rig,
        vec![promote_cmd(
            TransferId(51),
            DirectoryKey::Ship(entity),
            Fence(7),
        )],
        TransferId(51),
    )
}

/// Case (v) of G-PROMOTE-NO-COPY: the hull lands at fence 7 (the hand-over 51), and the promote of a newer hand-over (53)
/// at fence 9 comes, whose envelope never came. Returns the fence at which the realm held the hull, and the answer.
fn none_hull_older(kind: NodeKind) -> (Option<Fence>, Answer) {
    let (mut rig, entity) = hull_rig_of_kind(kind);
    let held = hull_lands(&mut rig, entity, TransferId(51), Fence(7));
    let promoted = answer(
        &mut rig,
        vec![promote_cmd(
            TransferId(53),
            DirectoryKey::Ship(entity),
            Fence(9),
        )],
        TransferId(53),
    );
    (held, promoted)
}

/// Case (vi) of G-PROMOTE-NO-COPY: the promote of a key that names no thing (a realm's key).
fn none_thing(kind: NodeKind) -> Answer {
    let mut rig = rig_of_kind(kind);
    answer(
        &mut rig,
        vec![promote_cmd(
            TransferId(8),
            DirectoryKey::Realm(RealmId::System(9)),
            Fence(2),
        )],
        TransferId(8),
    )
}

/// ★ G-PROMOTE-NO-COPY (F7-1; §3.90 item 4): each promote whose step is not done at the shard is answered "no copy" at
/// the promote's step with adopt 0, and it is not acknowledged: (i) a player with no copy there; (ii) a copy that waits
/// for its grant; (iii) a granted copy whose crossing's bytes did not land; (iv) a hull that the realm does not hold;
/// (v) a hull held at an older fence; (vi) a key with no thing (a realm's key). PREDICTED before the run: each one
/// `NO_COPY`, and the realm holds the hull at fence 7 in (v); on `2bb1529a` each one is acknowledged (FAILS).
///
/// **Example.** A player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut, so the galaxy
/// has no copy of the player. The galaxy answers the promote "no copy", and the hand-over does not end with no shard
/// that holds the player.
#[test]
fn g_promote_no_copy_a_promote_whose_step_is_not_done_here_is_answered_no_copy() {
    let readings = [system_kind(), planet_kind()].map(|kind| {
        (
            [
                none_here(kind),
                none_granted(kind),
                none_landed(kind),
                none_hull(kind),
                none_thing(kind),
            ],
            none_hull_older(kind),
        )
    });
    let required = ([NO_COPY; 5], (Some(Fence(7)), NO_COPY));
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x ((i) no copy, (ii) a copy that waits for its grant, (iii) \
         a copy whose bytes did not land, (iv) a hull not held, (vi) a realm's key; (v) a hull held at an older fence), \
         each answer (acknowledged, \"no copy\", counted)"
    );
}

/// One run of G-PROMOTE-THEN-HELD on `kind`: (the answer before the bytes, the answer after them, the copy simulates).
fn then_held(kind: NodeKind) -> (Answer, Answer, bool) {
    let mut rig = rig_of_kind(kind);
    granted_copy(&mut rig);
    let before = answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    );
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), crossing_pose())]);
    let after = answer(
        &mut rig,
        vec![promote_msg(Fence(2), NodeId(99))],
        TransferId(7),
    );
    let simulates = rig.world.resource::<Dots>().0[&SESSION]
        .authority
        .simulates();
    (before, after, simulates)
}

/// ★ G-PROMOTE-THEN-HELD (F7-1; §3.90 item 4): case (iii) of G-PROMOTE-NO-COPY, then the crossing's bytes land, then the
/// promote again. PREDICTED before the run: "no copy", then the flip and the acknowledgement (the answer flips nothing
/// and journals nothing, so the later promote still flips); on `2bb1529a` it FAILS at the first answer (acknowledged).
///
/// **Example.** The galaxy grants its copy of a player one tick before the crossing's bytes come. The first promote
/// finds no copy that it can flip, and the galaxy answers "no copy"; the bytes land, and the next promote flips the
/// copy, and the galaxy acknowledges it.
#[test]
fn g_promote_then_held_a_later_promote_still_flips_the_copy() {
    let readings = [system_kind(), planet_kind()].map(then_held);
    let required = (NO_COPY, ACKED, true);
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x (the answer before the bytes, the answer after them, the \
         copy simulates)"
    );
}

/// A hull's envelope into [`OWN_REALM`] at `fence` for the hand-over `transfer`, with bytes that do not decode (an empty
/// blob).
fn unreadable_envelope(entity: EntityId, transfer: TransferId, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: transfer,
            universe_epoch: vd_core::EpochId(1),
            schema_version: vd_wire::intershard::TRANSFER_SCHEMA_VERSION,
            fence,
            step_id: STUB_CROSSING_STEP,
            class: vd_core::entity_kind::DurabilityClass::Durable,
            payload: TransitionPayload::StubCrossing {
                entity,
                from_realm: PARENT_REALM,
                to_realm: OWN_REALM,
                pose: hull_pose(300.0),
                state: Vec::new(),
            },
        }),
    )
}

/// One run of G-ENVELOPE-REFUSED on `kind`: (the first copy acknowledged, the second copy acknowledged, the refusals
/// counted, the realm holds the hull, the promote's answer).
fn envelope_refused(kind: NodeKind) -> (bool, bool, u64, bool, Answer) {
    let (mut rig, entity) = hull_rig_of_kind(kind);
    let copy = || {
        vec![
            unreadable_envelope(entity, TransferId(51), Fence(7)),
            head(DirectoryKey::Ship(entity), SHARD, Fence(7)),
        ]
    };
    let first = acked(&rig.tick(copy()), TransferId(51));
    let second = acked(&rig.tick(copy()), TransferId(51));
    let refused = rig.world.resource::<StubStats>().exterior_arrival_refused;
    let holds = rig
        .world
        .resource::<ExteriorAuthority>()
        .0
        .contains_key(&RealmId::Ship(entity));
    let promote = answer(
        &mut rig,
        vec![promote_cmd(
            TransferId(51),
            DirectoryKey::Ship(entity),
            Fence(7),
        )],
        TransferId(51),
    );
    (first, second, refused, holds, promote)
}

/// ★ G-ENVELOPE-REFUSED (F7-1, (ff); §3.90 item 4): a hull's envelope with bytes that do not decode comes twice, each
/// copy decided by its head, and then the hull's promote. PREDICTED before the run: no `Accepted` for either copy, the
/// refusal counted twice, no hull held, and the promote answered "no copy"; on `2bb1529a` the second copy is acknowledged
/// from the journal, the refusal counted once, and the promote acknowledged (FAILS).
///
/// **Example.** A hull's crossing into System 7 carries bytes that System 7 cannot read. System 7 refuses each copy of the
/// envelope and answers the promote "no copy". Before F7-1 the second copy found the journal's row of the first, so
/// System 7 acknowledged an envelope that it never adopted, and the hand-over ended with no shard that held the hull.
#[test]
fn g_envelope_refused_a_refused_envelope_journals_nothing() {
    let readings = [system_kind(), planet_kind()].map(envelope_refused);
    let required = (false, false, 2, false, NO_COPY);
    assert_eq!(
        readings,
        [required, required],
        "(a star system's shard kind, a planet's shard kind) x (the first copy acknowledged, the second copy \
         acknowledged, the refusals counted, the realm holds the hull, the promote's answer)"
    );
}
