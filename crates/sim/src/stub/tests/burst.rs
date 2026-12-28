//! ★ SLICE 2's PART 2g, THE ACCEPTANCE AT ONE SHARD (rulings PH46 to PH48; the step 1 plan's §3.75): no step of a loose
//! thing's hand-over walks the moving things (G-INDEX), the book's indexes are exact after each change of a copy
//! (G-INDEX-EXACT), its messages stay the same (G-SAME-MESSAGES), and a burst leaves nothing behind (G-BURST a). The timing readings c1, c2 and c4 stand at the end (ignored; c3 is beside S1.8's timing,
//! `loose.rs`). Each prediction was written before its run.

use super::*;
use crate::stub::transient::{
    emit_transient_batch, on_release_complete, on_transient_promote, on_transient_release,
    redrive_pending_adoptions,
};
use vd_wire::intershard::{GENESIS_STAY, transient_batch_id};

/// Everything that one tick sent.
type Sent = Vec<(NodeId, MsgClass, Vec<u8>)>;

/// The `n`-th shell of a burst.
fn shell(n: u32) -> EntityId {
    EntityId::pack(EntityKind::Debris, 1, 7, n)
}

/// A copy of a shell in System 7's frame at `at` (metres), stamped at the rig's tick.
fn copy_at(at: DVec3, status: TransientStatus, stay: TransferId) -> Transient {
    let pose = StampedPose::at_rest(config().frame, at, UniverseTick(100));
    Transient {
        pose,
        anchor_fence: Fence(1),
        status,
        prev_at: pose.universe_tick,
        prev_offset: pose.pos,
        stay,
    }
}

/// A copy that waits for the emit: its grant names the destination's shard and the hand-over `batch`.
fn waits_to_leave(batch: TransferId, to_realm: RealmId) -> TransientStatus {
    TransientStatus::Crossing {
        dest: DEST_NODE,
        to_realm,
        dst_realm_fence: Fence(2),
        batch,
        to_parent: None,
    }
}

/// The orchestrator's grant of the hand-over `batch` to the shell `n`, toward `to_realm` at the destination's shard.
fn grant(n: u32, to_realm: RealmId, batch: TransferId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientCrossingGrant(TransientCrossingGrant {
            subject: DirectoryKey::Entity(shell(n)),
            dest: DEST_NODE,
            to_realm,
            dst_realm_fence: Fence(2),
            batch,
            to_parent: None,
        }),
    )
}

/// The orchestrator's question for the batch of the hand-over `batch` of the shell `n`, toward `to_realm`.
fn question(n: u32, to_realm: RealmId, batch: TransferId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::TransientReSolicit(vd_wire::intershard::TransientReSolicit {
            transfer: batch,
            step_id: RE_SOLICIT_STEP,
            subject: DirectoryKey::Entity(shell(n)),
            dest: DEST_NODE,
            to_realm,
            dst_realm_fence: Fence(2),
        }),
    )
}

/// The batch `batch` of the realm around System 7, with the shell `n` at `at` in it, as it comes to this shard.
fn batch_in(n: u32, batch: TransferId, at: DVec3) -> Inbound {
    let free = TransientStatus::Held { outbound: None };
    wire_msg(
        DEST_NODE,
        MsgClass::Saga,
        &InterShardFlow::Transfer(TransferEnvelope {
            transfer_id: batch,
            universe_epoch: vd_core::EpochId(1),
            schema_version: TRANSFER_SCHEMA_VERSION,
            fence: Fence(1),
            step_id: TRANSIENT_BATCH_STEP,
            class: DurabilityClass::Transient,
            payload: TransitionPayload::TransientBatch {
                from_realm: ROOT_REALM,
                to_realm: config().realm,
                src_realm_fence: Fence(1),
                dst_realm_fence: Fence(1),
                source_tick: vd_core::TickId(1),
                items: vec![TransientItem {
                    entity: shell(n),
                    pose: copy_at(at, free, GENESIS_STAY).pose,
                    state: vec![],
                }],
            },
        }),
    )
}

/// The directory's word that this shard no longer holds System 7: its self-fence. ★ CORRECTED by F8-3 (ruling PH62; the
/// step 1 plan's §3.92 item 3 (c)): the word names another holder at a newer fence, so the realm releases and drops its
/// loose things, as the self-fence did before F8-3; a head with no record now pauses the realm and drops nothing.
fn the_realm_is_gone() -> Inbound {
    head(DirectoryKey::Realm(config().realm), DEST_NODE, Fence(2))
}

/// A step of the orchestrator for the hand-over `transfer`, as it comes to this shard.
fn order(step: fn(TransientHandoff) -> InterShardFlow, transfer: TransferId, id: u32) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &step(TransientHandoff {
            transfer,
            step_id: id,
            fence: Fence(1),
        }),
    )
}

/// A step of the orchestrator for the one copy (`transfer`, `adopt`).
fn order_of_one(
    step: fn(TransientCopy) -> InterShardFlow,
    transfer: TransferId,
    adopt: u64,
    id: u32,
) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &step(TransientCopy {
            transfer,
            step_id: id,
            fence: Fence(1),
            adopt,
        }),
    )
}

// ── ★ G-INDEX ─────────────────────────────────────────────────────────────────────────────────────────────────────────

/// How many copies of the hand-over only the map knows.
const HIDDEN: u32 = 1_000;

/// The hand-over that each step of G-INDEX names.
const B: TransferId = TransferId(0xB0);

/// ONE STEP OF G-INDEX: the tier and the stay of the copies, the message that brings the step (none for a step of each
/// tick), and how many copies it acted on.
struct Step {
    name: &'static str,
    tier: fn(u32) -> TransientStatus,
    stay: TransferId,
    message: fn() -> Vec<Inbound>,
    acted: fn(&Rig, &Sent) -> u64,
}

/// The copies that left the map.
fn gone(rig: &Rig, _: &Sent) -> u64 {
    (1 + HIDDEN as usize - rig.world.resource::<OwnedTransients>().0.len()) as u64
}

/// One count of the shard.
fn count(rig: &Rig, of: fn(&StubStats) -> u64) -> u64 {
    of(rig.world.resource::<StubStats>())
}

/// The ten readings of G-INDEX.
const STEPS: [Step; 10] = [
    Step {
        name: "the emit",
        tier: |_| waits_to_leave(B, RealmId::System(8)),
        stay: GENESIS_STAY,
        message: Vec::new,
        acted: |_, sent| items_out(sent).len() as u64,
    },
    Step {
        name: "the re-drive",
        tier: |n| TransientStatus::Arriving {
            batch: B,
            adopt: 1 + u64::from(n),
        },
        stay: B,
        message: Vec::new,
        acted: |rig, _| count(rig, |s| s.batch_adopts_redriven),
    },
    Step {
        name: "the release",
        tier: |_| TransientStatus::Held { outbound: Some(B) },
        stay: GENESIS_STAY,
        message: || {
            vec![order(
                InterShardFlow::TransientRelease,
                B,
                TRANSIENT_RELEASE_STEP,
            )]
        },
        acted: |rig, _| count(rig, |s| s.transients_handed_off),
    },
    Step {
        name: "the retire",
        tier: |_| TransientStatus::Departing { batch: B },
        stay: GENESIS_STAY,
        message: || {
            vec![order(
                InterShardFlow::ReleaseComplete,
                B,
                TRANSIENT_COMPLETE_STEP,
            )]
        },
        acted: gone,
    },
    Step {
        name: "the abandon before the release",
        tier: |_| TransientStatus::Held { outbound: Some(B) },
        stay: GENESIS_STAY,
        message: || {
            vec![order(
                InterShardFlow::TransientAbandon,
                B,
                TRANSIENT_ABANDON_STEP,
            )]
        },
        acted: |rig, _| count(rig, |s| s.transients_departure_cancelled),
    },
    Step {
        name: "the abandon after the release",
        tier: |_| TransientStatus::Departing { batch: B },
        stay: GENESIS_STAY,
        message: || {
            vec![order(
                InterShardFlow::TransientAbandon,
                B,
                TRANSIENT_ABANDON_STEP,
            )]
        },
        acted: |rig, _| count(rig, |s| s.transients_departure_cancelled),
    },
    Step {
        name: "the old discard",
        tier: |n| TransientStatus::Arriving {
            batch: B,
            adopt: 1 + u64::from(n),
        },
        stay: B,
        message: || {
            vec![order(
                InterShardFlow::TransientDiscard,
                B,
                TRANSIENT_DISCARD_STEP,
            )]
        },
        acted: |rig, _| count(rig, |s| s.transients_discarded_source_crash),
    },
    Step {
        name: "the self-fence's count of its losses",
        tier: |_| TransientStatus::Departing { batch: B },
        stay: GENESIS_STAY,
        message: || vec![the_realm_is_gone()],
        acted: |rig, _| count(rig, |s| s.transients_lost_in_handover.values().sum()),
    },
    Step {
        name: "the promote",
        tier: |_| TransientStatus::Arriving { batch: B, adopt: 1 },
        stay: B,
        message: || {
            vec![order_of_one(
                InterShardFlow::TransientPromote,
                B,
                1,
                TRANSIENT_DROP_STEP,
            )]
        },
        acted: |rig, _| count(rig, |s| s.transients_promoted),
    },
    Step {
        name: "the discard of one copy",
        tier: |_| TransientStatus::Arriving { batch: B, adopt: 1 },
        stay: B,
        message: || {
            vec![order_of_one(
                InterShardFlow::TransientDiscardCopy,
                B,
                1,
                TRANSIENT_DISCARD_STEP,
            )]
        },
        acted: gone,
    },
];

/// The things of every batch that the tick sent to the destination's shard, in their order.
fn items_out(sent: &Sent) -> Vec<EntityId> {
    batches_out(sent)
        .into_iter()
        .flat_map(|(_, items)| items)
        .collect()
}

/// Every batch that the tick sent to the destination's shard, in the order of the sends: its hand-over and its things.
fn batches_out(sent: &Sent) -> Vec<(TransferId, Vec<EntityId>)> {
    flows_to(sent, DEST_NODE)
        .into_iter()
        .filter_map(|flow| match flow {
            InterShardFlow::Transfer(TransferEnvelope {
                transfer_id,
                payload: TransitionPayload::TransientBatch { items, .. },
                ..
            }) => Some((transfer_id, items.into_iter().map(|i| i.entity).collect())),
            _ => None,
        })
        .collect()
}

/// How many copies `step` acts on at a shard of the kind `kind` whose map holds one copy that the index knows and
/// [`HIDDEN`] copies that only the map knows, all of the hand-over [`B`] and in the step's tier.
fn acted_on(kind: NodeKind, step: &Step) -> u64 {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    {
        let moving = &mut rig.world.resource_mut::<OwnedTransients>().0;
        let copy = |n| copy_at(DVec3::ONE, (step.tier)(n), step.stay);
        let _ = moving.insert(shell(0), copy(0));
        for n in 1..=HIDDEN {
            moving.plant_behind_the_index(shell(n), copy(n));
        }
    }
    let sent = rig.tick_with_no_check((step.message)());
    (step.acted)(&rig, &sent)
}

/// ★ G-INDEX (D8; rulings PH47 and PH48; the step 1 plan's §3.75 item 5; written before its run): a step of a loose
/// thing's hand-over acts on the copies that the index names, and never walks the map. System 7's map holds one shell of
/// hand-over B that the index knows, and 1 000 more shells of B that only the map knows. Required, exact, on a star
/// system's and a planet's shard kind (HR4): each of the ten readings is 1.
///
/// Predicted on the code before the index: FAILS, 1 001 at each reading except the last two (the promote and the discard
/// of one copy read the index by stay since part 2c), which read 1: the instrument's own control.
#[test]
fn g_index_each_step_of_a_hand_over_acts_on_the_copies_that_the_index_names() {
    let on_both = |read: &dyn Fn(NodeKind, &Step) -> u64| -> Vec<(&str, [u64; 2])> {
        STEPS
            .iter()
            .map(|step| {
                (
                    step.name,
                    [system_kind(), planet_kind()].map(|kind| read(kind, step)),
                )
            })
            .collect()
    };
    assert_eq!(
        on_both(&acted_on),
        on_both(&|_, _| 1),
        "the copies that each step acts on, on both shard kinds"
    );
}

// ── ★ G-INDEX-EXACT ───────────────────────────────────────────────────────────────────────────────────────────────────

/// A point outside System 7's own region (a shell of 100 km), so a thing there leaves for the realm around it.
const OUTSIDE_M: DVec3 = DVec3::new(200_000.0, 0.0, 0.0);

/// A child of System 7, 5 km from its centre, whose region (500 m) holds no shell of these gates: the source's own check
/// refuses a batch toward it.
const PLANET_9: RealmId = RealmId::Planet(9);

/// A shard of the kind `kind` that holds System 7, with the realm around it and Planet 9 in it.
fn shard_with_a_planet(kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let at = DVec3::new(5_000.0, 0.0, 0.0);
    *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
        root_region(),
        own_region(),
        region(PLANET_9, Some(OWN_REALM), at, 500.0),
    ])
    .with_own_realm(OWN_REALM);
    rig
}

/// The tier and the stay of one shell's copy here, moving or at rest; `None` where no copy is.
type CopyNow = Option<(TransientStatus, TransferId)>;

/// ONE STEP OF G-INDEX-EXACT: its name, its messages, the shell that it changes, and that shell's copy after it.
type TierStep = (&'static str, Vec<Inbound>, u32, CopyNow);

/// THE STEPS OF G-INDEX-EXACT, in the order of the run: each change of a copy's place in a hand-over that a message can
/// bring. Shells 1 to 4 and 7 stand outside System 7 and move free, shell 5 is at rest, and shells 6 and 8 arrive. The
/// `n`-th batch that lands has the `n`-th adopt id of the rig's life.
fn tier_steps() -> Vec<TierStep> {
    use InterShardFlow as Flow;
    use TransientStatus::{Arriving, Departing, Held};
    let free = Held { outbound: None };
    let left = |batch| Held {
        outbound: Some(batch),
    };
    // The id of the next hand-over of the shell `n` out of System 7, from the stay that its copy has.
    let next = |n, stay| {
        transient_batch_id(
            DirectoryKey::Entity(shell(n)),
            config().realm,
            Fence(1),
            stay,
        )
    };
    let waits = |batch, nth| Arriving {
        batch,
        adopt: rig_adopt(nth),
    };
    let release = |batch| order(Flow::TransientRelease, batch, TRANSIENT_RELEASE_STEP);
    let abandon = |batch| order(Flow::TransientAbandon, batch, TRANSIENT_ABANDON_STEP);
    let (away, first) = (ROOT_REALM, GENESIS_STAY);
    let (in_1, in_6, in_8) = (TransferId(0xC1), TransferId(0xC6), TransferId(0xC8));
    let (a, b, c, d) = (
        next(1, first),
        next(1, in_1),
        next(2, first),
        next(3, first),
    );
    let (e, f, g) = (next(4, first), next(5, first), next(7, first));
    let (c2, e2, f2) = (next(2, c), next(4, e), next(5, f));
    let promote = order_of_one(
        Flow::TransientPromote,
        in_1,
        rig_adopt(1),
        TRANSIENT_DROP_STEP,
    );
    let discard_one = order_of_one(
        Flow::TransientDiscardCopy,
        d,
        rig_adopt(2),
        TRANSIENT_DISCARD_STEP,
    );
    let discard = order(Flow::TransientDiscard, in_6, TRANSIENT_DISCARD_STEP);
    let retire = order(Flow::ReleaseComplete, g, TRANSIENT_COMPLETE_STEP);
    vec![
        (
            "1: the grant and the emit",
            vec![grant(1, away, a)],
            1,
            Some((left(a), first)),
        ),
        (
            "1: the question of a copy that left",
            vec![question(1, away, a)],
            1,
            Some((left(a), first)),
        ),
        (
            "1: the release",
            vec![release(a)],
            1,
            Some((Departing { batch: a }, first)),
        ),
        (
            "1: the question of a released copy",
            vec![question(1, away, a)],
            1,
            Some((Departing { batch: a }, first)),
        ),
        (
            "1: the shell comes back before its retire",
            vec![batch_in(1, in_1, OUTSIDE_M)],
            1,
            Some((waits(in_1, 1), in_1)),
        ),
        ("1: the promote", vec![promote], 1, Some((free, in_1))),
        (
            "1: its next hand-over",
            vec![grant(1, away, b)],
            1,
            Some((left(b), in_1)),
        ),
        (
            "1: the abandon before the release",
            vec![abandon(b)],
            1,
            None,
        ),
        (
            "2: the refused emit (rule E-1)",
            vec![grant(2, PLANET_9, c)],
            2,
            Some((free, c)),
        ),
        (
            "2: its next hand-over",
            vec![grant(2, away, c2)],
            2,
            Some((left(c2), c)),
        ),
        (
            "2: the release",
            vec![release(c2)],
            2,
            Some((Departing { batch: c2 }, c)),
        ),
        (
            "2: the abandon after the release",
            vec![abandon(c2)],
            2,
            None,
        ),
        (
            "3: the question of a copy that waits to leave",
            vec![grant(3, away, d), question(3, away, d)],
            3,
            Some((left(d), first)),
        ),
        (
            "3: both realms of the hand-over on this shard",
            vec![batch_in(3, d, OUTSIDE_M)],
            3,
            Some((waits(d, 2), d)),
        ),
        ("3: the discard of one copy", vec![discard_one], 3, None),
        (
            "4: the refused question of a copy that waits to leave (rule E-1)",
            vec![grant(4, PLANET_9, e), question(4, PLANET_9, e)],
            4,
            Some((free, e)),
        ),
        (
            "4: the question of a free copy (rule R2)",
            vec![question(4, away, e2)],
            4,
            Some((free, e2)),
        ),
        (
            "5: the grant of a thing at rest (rule E-2)",
            vec![grant(5, away, f)],
            5,
            Some((free, f)),
        ),
        (
            "5: the question of a thing at rest (rule R2)",
            vec![question(5, away, f2)],
            5,
            Some((free, f2)),
        ),
        (
            "6: the adopt",
            vec![batch_in(6, in_6, OUTSIDE_M)],
            6,
            Some((waits(in_6, 3), in_6)),
        ),
        ("6: the old discard", vec![discard], 6, None),
        (
            "7: the grant and the emit",
            vec![grant(7, away, g)],
            7,
            Some((left(g), first)),
        ),
        (
            "7: the release",
            vec![release(g)],
            7,
            Some((Departing { batch: g }, first)),
        ),
        ("7: the retire", vec![retire], 7, None),
        (
            "8: the adopt",
            vec![batch_in(8, in_8, OUTSIDE_M)],
            8,
            Some((waits(in_8, 4), in_8)),
        ),
        ("8: the self-fence", vec![the_realm_is_gone()], 8, None),
    ]
}

/// G-INDEX-EXACT's run on the shard kind `kind`: after each step its name, whether the indexes are exact, and the copy of
/// the shell that the step changes.
fn tiers_of(kind: NodeKind) -> Vec<(&'static str, bool, CopyNow)> {
    let mut rig = shard_with_a_planet(kind);
    let free = TransientStatus::Held { outbound: None };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        for n in [1, 2, 3, 4, 7] {
            let _ = owned
                .0
                .insert(shell(n), copy_at(OUTSIDE_M, free, GENESIS_STAY));
        }
        owned.1.rest(
            shell(5),
            copy_at(DVec3::ONE, free, GENESIS_STAY),
            first_ground([1]),
        );
    }
    tier_steps()
        .into_iter()
        .zip(2..)
        .map(|((name, messages, n, _), tick)| {
            rig.set_local_tick(tick);
            let _ = rig.tick_with_no_check(messages);
            let owned = rig.world.resource::<OwnedTransients>();
            let copy = owned.0.get(&shell(n)).or(owned.still().get(&shell(n)));
            (
                name,
                owned.indexes_are_exact(),
                copy.map(|c| (c.status, c.stay)),
            )
        })
        .collect()
}

/// ★ G-INDEX-EXACT (slice 2's part 2g; rulings PH47 and PH48; the step 1 plan's §3.75 item 5; written before its run): after
/// each change of a copy's place in a hand-over, each index of the book holds exactly the entries of its copies. Eight
/// shells of System 7 pass, by the shipped messages, through each change that a message can bring: the grant, the emit
/// and its refusal (rule E-1), the orchestrator's question in each place (rules E-1 and R2), the release, the retire,
/// the abandon before and after the release, the adopt over a released copy and over the source's own copy, the promote,
/// both discards, the grant of a thing at rest (rule E-2), and the shard's loss of the realm. The rest and the wake are
/// G-INDEX-DEST's. Required after each step, exact, on a star system's and a planet's shard kind (HR4): the shell's tier
/// and stay as stated, and exact indexes.
///
/// A gate of a new property, so it has no red run; its control is the step 1 plan's §3.75 item 7. Predicted: PASS.
#[test]
fn g_index_exact_after_each_change_of_a_copys_place_in_a_hand_over() {
    let required: Vec<(&str, bool, CopyNow)> = tier_steps()
        .into_iter()
        .map(|(name, _, _, after)| (name, true, after))
        .collect();
    assert_eq!(tiers_of(system_kind()), required, "a star system's shard");
    assert_eq!(tiers_of(planet_kind()), required, "a planet's shard");
}

/// ★ THE CHECK'S OWN CONTROL (slice 2's part 2g): the exactness check sees an entry that is missing from the index by
/// hand-over, a pair that is missing from the index by stay, and an entry whose copy is free now.
///
/// Example: shell 1 left System 7 in hand-over B. A change of its tier that forgets the index leaves the entry (left, B,
/// shell 1) behind, and the check reads false.
#[test]
fn the_exactness_check_sees_a_missing_entry_and_an_entry_too_many() {
    let free = TransientStatus::Held { outbound: None };
    let left = TransientStatus::Held { outbound: Some(B) };
    let exact_with = |planted: Option<(u32, TransientStatus, TransferId)>| {
        let mut owned = OwnedTransients::default();
        let _ = owned
            .0
            .insert(shell(1), copy_at(DVec3::ONE, left, GENESIS_STAY));
        if let Some((n, status, stay)) = planted {
            owned
                .0
                .plant_behind_the_index(shell(n), copy_at(DVec3::ONE, status, stay));
        }
        owned.indexes_are_exact()
    };
    assert_eq!(
        [
            exact_with(None),
            exact_with(Some((2, left, GENESIS_STAY))),
            exact_with(Some((2, free, B))),
            exact_with(Some((1, free, GENESIS_STAY))),
        ],
        [true, false, false, false],
        "(nothing planted, no entry, no pair, an entry too many)"
    );
}

// ── ★ G-SAME-MESSAGES ─────────────────────────────────────────────────────────────────────────────────────────────────

/// What G-SAME-MESSAGES reads on one shard kind: the batches toward the destination's shard, the acknowledgements, and
/// each copy's tier and stay after the tick.
type Messages = (
    Vec<(TransferId, Vec<EntityId>)>,
    Vec<InterShardFlow>,
    Vec<(TransientStatus, TransferId)>,
);

/// G-SAME-MESSAGES' run on the shard kind `kind`.
fn messages_of(kind: NodeKind) -> Messages {
    let mut rig = shard_with_a_planet(kind);
    let out = |batch| waits_to_leave(TransferId(batch), ROOT_REALM);
    let waits = |batch, adopt| TransientStatus::Arriving {
        batch: TransferId(batch),
        adopt,
    };
    let copies = [
        (5, copy_at(OUTSIDE_M, out(0xA3), GENESIS_STAY)),
        (3, copy_at(OUTSIDE_M, out(0xA1), GENESIS_STAY)),
        (
            2,
            copy_at(
                DVec3::ONE,
                waits_to_leave(TransferId(0xA2), PLANET_9),
                GENESIS_STAY,
            ),
        ),
        (1, copy_at(OUTSIDE_M, out(0xA1), GENESIS_STAY)),
        (4, copy_at(OUTSIDE_M, out(0xA3), GENESIS_STAY)),
        (8, copy_at(DVec3::ONE, waits(0xA5, 4), TransferId(0xA5))),
        (7, copy_at(DVec3::ONE, waits(0xA4, 9), TransferId(0xA4))),
        (6, copy_at(DVec3::ONE, waits(0xA4, 9), TransferId(0xA4))),
    ];
    for (n, copy) in copies {
        let _ = rig
            .world
            .resource_mut::<OwnedTransients>()
            .0
            .insert(shell(n), copy);
    }
    let sent = rig.tick(vec![]);
    let acks = flows_to(&sent, ORCH)
        .into_iter()
        .filter(|flow| matches!(flow, InterShardFlow::TransferAck(_)))
        .collect();
    let owned = rig.world.resource::<OwnedTransients>();
    let after = (1..=8)
        .map(|n| {
            let copy = owned.0.get(&shell(n)).expect("the book holds it");
            (copy.status, copy.stay)
        })
        .collect();
    (batches_out(&sent), acks, after)
}

/// ★ G-SAME-MESSAGES (D8; ruling PH48; the step 1 plan's §3.75 item 5; written before its run): the index changes no
/// message. System 7 holds eight shells, put into its book in a mixed order: five wait to leave in three hand-overs (four
/// to the realm around System 7, and one toward Planet 9, which stands far from that planet, so the source's own check
/// refuses it), and three wait for their promote in two hand-overs. Required after one tick, exact, on a star system's
/// and a planet's shard kind (HR4):
/// - the batches in the order of their ids, each with its shells in the order of theirs, the refused one with no item;
/// - one acknowledgement for each (batch, adopt id), in their order;
/// - each shipped shell marked as sent, the refused one free with its batch as its stay, the three arrivals as they were.
///
/// Predicted: PASS on the code before the index and after it.
#[test]
fn g_same_messages_a_tick_ships_the_same_batches_and_acknowledgements() {
    let sent = |batch, stay| {
        (
            TransientStatus::Held {
                outbound: Some(TransferId(batch)),
            },
            stay,
        )
    };
    let waits = |batch, adopt| {
        (
            TransientStatus::Arriving {
                batch: TransferId(batch),
                adopt,
            },
            TransferId(batch),
        )
    };
    let ack = |batch, adopt| {
        InterShardFlow::TransferAck(TransferAck::CopyAdopted {
            transfer_id: TransferId(batch),
            step_id: TRANSIENT_BATCH_STEP,
            adopt,
        })
    };
    let required: Messages = (
        vec![
            (TransferId(0xA1), vec![shell(1), shell(3)]),
            (TransferId(0xA2), vec![]),
            (TransferId(0xA3), vec![shell(4), shell(5)]),
        ],
        vec![ack(0xA4, 9), ack(0xA5, 4)],
        vec![
            sent(0xA1, GENESIS_STAY),
            (TransientStatus::Held { outbound: None }, TransferId(0xA2)),
            sent(0xA1, GENESIS_STAY),
            sent(0xA3, GENESIS_STAY),
            sent(0xA3, GENESIS_STAY),
            waits(0xA4, 9),
            waits(0xA4, 9),
            waits(0xA5, 4),
        ],
    );
    assert_eq!(
        [messages_of(system_kind()), messages_of(planet_kind())],
        [required.clone(), required],
        "the messages and the book after one tick, on both shard kinds"
    );
}

// ── ★ G-BURST a ───────────────────────────────────────────────────────────────────────────────────────────────────────

/// The hand-overs each way at once.
const BURST: u32 = 100;
/// The moving shells that stay free in the burst, and the things at rest.
const FREE: u32 = 900;
const AT_REST: u32 = 10_000;
/// The rows' life in G-BURST a, in ticks: 32 in place of the game's 256, so that the gate ends soon.
const BURST_ROWS_LIFE: u32 = 32;

/// What the shard holds of its hand-overs after a tick: the copies that left and are not released, those released, those
/// that wait for their promote, the rows, and everything else (kept and waiting batches, pending crossings, placing steps).
type HandOverLoad = [usize; 5];

/// The load of the shard now.
fn load_of(rig: &Rig) -> HandOverLoad {
    let owned = rig.world.resource::<OwnedTransients>();
    let mut load = [0; 5];
    for copy in (0..2 * BURST + FREE).filter_map(|n| owned.0.get(&shell(n))) {
        match copy.status {
            TransientStatus::Held { outbound: Some(_) } => load[0] += 1,
            TransientStatus::Departing { .. } => load[1] += 1,
            TransientStatus::Arriving { .. } => load[2] += 1,
            TransientStatus::Held { outbound: None } | TransientStatus::Crossing { .. } => {}
        }
    }
    load[3] = rig.world.resource::<AppliedSteps>().len();
    load[4] = owned.2.kept()
        + owned.2.waiting()
        + rig.world.resource::<PendingCrossings>().len()
        + rig
            .world
            .resource::<crate::stub::placing::PlacingSteps>()
            .len();
    load
}

/// What G-BURST a reads on one shard kind: the peak of each part of the load, the load at the end, the moving shells at
/// the end, and whether the things at rest are the same bit for bit.
type BurstSeen = (HandOverLoad, HandOverLoad, usize, bool);

/// The things at rest, in order.
fn things_at_rest(rig: &Rig) -> Vec<(EntityId, Transient)> {
    let owned = rig.world.resource::<OwnedTransients>();
    owned
        .still()
        .walk_at_rest()
        .map(|(e, t)| (*e, *t))
        .collect()
}

/// G-BURST a's run on the shard kind `kind`.
fn burst_run(kind: NodeKind) -> BurstSeen {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            rows_life_ticks: BURST_ROWS_LIFE,
            ..config()
        },
        kind,
    );
    rig.grant_realm();
    *rig.world.resource_mut::<RealmRegions>() =
        RealmRegions::new(vec![root_region(), own_region()]).with_own_realm(OWN_REALM);
    let free = TransientStatus::Held { outbound: None };
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        for n in 0..BURST {
            let _ = owned
                .0
                .insert(shell(n), copy_at(OUTSIDE_M, free, GENESIS_STAY));
        }
        for n in 2 * BURST..2 * BURST + FREE {
            let _ = owned
                .0
                .insert(shell(n), copy_at(DVec3::ONE, free, GENESIS_STAY));
        }
        for n in 2 * BURST + FREE..2 * BURST + FREE + AT_REST {
            owned.1.rest(
                shell(n),
                copy_at(DVec3::ONE, free, GENESIS_STAY),
                first_ground([1]),
            );
        }
    }
    let rest_before = things_at_rest(&rig);
    let arriving: Vec<TransferId> = (BURST..2 * BURST)
        .map(|n| {
            transient_batch_id(
                DirectoryKey::Entity(shell(n)),
                ROOT_REALM,
                Fence(1),
                GENESIS_STAY,
            )
        })
        .collect();
    let mut peak = load_of(&rig);
    let mut tick = 1;
    let mut run = |rig: &mut Rig, inbound: Vec<Inbound>| {
        tick += 1;
        rig.set_local_tick(tick);
        let sent = rig.tick(inbound);
        for (most, now) in peak.iter_mut().zip(load_of(rig)) {
            *most = (*most).max(now);
        }
        sent
    };
    // 1. The leavers stand outside, so the shard asks for each of them.
    let asked = transient_crossing_requests(&run(&mut rig, vec![]));
    assert_eq!(
        asked.iter().map(|r| r.subject).collect::<Vec<_>>(),
        (0..BURST)
            .map(|n| DirectoryKey::Entity(shell(n)))
            .collect::<Vec<_>>(),
        "each leaver asks once, in the order of the shells"
    );
    // The orchestrator mints each hand-over's id from the request, as in the game.
    let leaving: Vec<TransferId> = asked
        .iter()
        .map(|r| transient_batch_id(r.subject, r.from_realm, r.src_realm_fence, r.stay))
        .collect();
    // 2. The grants of the leavers and the batches of the arrivals come at once.
    // (The shard asks in the order of its shells, so the `n`-th request is the `n`-th shell's.)
    let grants = (0..BURST)
        .zip(asked.iter().zip(&leaving))
        .map(|(n, (request, batch))| grant(n, request.to_realm, *batch));
    let batches = (BURST..2 * BURST)
        .zip(&arriving)
        .map(|(n, batch)| batch_in(n, *batch, DVec3::ONE));
    let sent = run(&mut rig, grants.chain(batches).collect());
    assert_eq!(
        batches_out(&sent).len(),
        BURST as usize,
        "each leaver ships in its own batch"
    );
    // 3. Every release and every promote come at once. The ids of the copies follow the order of their batches.
    let releases = leaving.iter().map(|batch| {
        order(
            InterShardFlow::TransientRelease,
            *batch,
            TRANSIENT_RELEASE_STEP,
        )
    });
    let promotes = arriving.iter().zip(1..).map(|(batch, nth)| {
        order_of_one(
            InterShardFlow::TransientPromote,
            *batch,
            rig_adopt(nth),
            TRANSIENT_DROP_STEP,
        )
    });
    let _ = run(&mut rig, releases.chain(promotes).collect());
    // 4. Every retire comes at once; then the rows live out their life.
    let retires = leaving.iter().map(|batch| {
        order(
            InterShardFlow::ReleaseComplete,
            *batch,
            TRANSIENT_COMPLETE_STEP,
        )
    });
    let _ = run(&mut rig, retires.collect());
    for _ in 0..=BURST_ROWS_LIFE {
        let _ = run(&mut rig, vec![]);
    }
    (
        peak,
        load_of(&rig),
        rig.world.resource::<OwnedTransients>().0.len(),
        things_at_rest(&rig) == rest_before,
    )
}

/// ★ G-BURST a (THE BURST AT ONE SHARD; rulings PH46 to PH48; the step 1 plan's §3.75 item 5; written before its run).
/// 10 000 things rest in System 7 and 1 000 shells move there. At once 100 of the moving shells leave for the realm around
/// System 7 and 100 others arrive from it, by the shard's own schedule. Required, exact, on a star system's and a
/// planet's shard kind (HR4):
/// - the peaks: 100 copies that left, 100 released, 100 that wait for their promote, and 300 rows (one for each release,
///   two for each arrival); nothing else of a hand-over;
/// - after the rows' life all of it is 0, and 1 000 shells move (900 that stayed and 100 that arrived);
/// - the 10 000 things at rest are the same, bit for bit.
///
/// Predicted: PASS on the code before the index and after it (the index changes the cost, not the result).
#[test]
fn g_burst_a_a_hundred_hand_overs_each_way_leave_nothing_behind() {
    let each = BURST as usize;
    let required: BurstSeen = (
        [each, each, each, 3 * each, 0],
        [0; 5],
        (FREE + BURST) as usize,
        true,
    );
    assert_eq!(
        [burst_run(system_kind()), burst_run(planet_kind())],
        [required; 2],
        "(the peaks, the end, the moving shells, the things at rest), on both shard kinds"
    );
}

// ── ★ THE TIMING READINGS c1, c2 AND c4 (release builds, on the owner's word; §3.75 item 6) ──────────────────────────────

/// The moving things beside the burst in the timing readings.
const BESIDE: u32 = 10_000;

/// The wall time of `run`, µs.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn wall_us(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e6
}

/// The middle of five readings and their spread.
fn middle_and_spread(mut runs: [f64; 5]) -> (f64, f64) {
    runs.sort_by(f64::total_cmp);
    (runs[2], runs[4] - runs[0])
}

/// A system's own schedule: the emit and the re-drive, as the shard's tick runs them.
fn emit_and_redrive() -> Schedule {
    let mut schedule = Schedule::default();
    schedule.add_systems((emit_transient_batch, redrive_pending_adoptions));
    schedule
}

/// A shard that holds [`BESIDE`] free moving things, and [`BURST`] copies in each of the four tiers of a hand-over where
/// `busy`: each copy of its own hand-over.
fn shard_beside_many(busy: bool) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), system_kind());
    rig.grant_realm();
    let mut owned = rig.world.resource_mut::<OwnedTransients>();
    let free = TransientStatus::Held { outbound: None };
    for n in 0..BESIDE {
        let _ = owned
            .0
            .insert(shell(1_000 + n), copy_at(DVec3::ONE, free, GENESIS_STAY));
    }
    for n in (0..BURST).filter(|_| busy) {
        let id = |part: u32| TransferId(u128::from(part * 1_000 + n));
        let tiers = [
            (1, waits_to_leave(id(1), RealmId::System(8)), GENESIS_STAY),
            (
                2,
                TransientStatus::Held {
                    outbound: Some(id(2)),
                },
                GENESIS_STAY,
            ),
            (3, TransientStatus::Departing { batch: id(3) }, GENESIS_STAY),
            (
                4,
                TransientStatus::Arriving {
                    batch: id(4),
                    adopt: 1,
                },
                id(4),
            ),
        ];
        for (part, status, stay) in tiers {
            let _ = owned.0.insert(
                shell(20_000 + part * 1_000 + n),
                copy_at(DVec3::ONE, status, stay),
            );
        }
    }
    rig
}

/// c1's one run: the wall time (µs) of the emit with the re-drive, of 100 releases, of 100 retires and of 100 promotes.
fn busy_steps_us() -> [f64; 4] {
    let mut rig = shard_beside_many(true);
    let mut systems = emit_and_redrive();
    systems
        .initialize(&mut rig.world)
        .expect("two systems of the shard");
    let tick = wall_us(|| systems.run(&mut rig.world));
    let cfg = config();
    let world = &mut rig.world;
    let (mut applied, mut stats, mut outbox) = (
        AppliedSteps::default(),
        StubStats::default(),
        OutboundBox::default(),
    );
    let mut owned = world.resource_mut::<OwnedTransients>();
    let handoff = |part: u32, n: u32, step_id| TransientHandoff {
        transfer: TransferId(u128::from(part * 1_000 + n)),
        step_id,
        fence: Fence(1),
    };
    let releases = wall_us(|| {
        for n in 0..BURST {
            on_transient_release(
                handoff(2, n, TRANSIENT_RELEASE_STEP),
                &mut owned,
                &mut applied,
                &mut stats,
                &cfg,
                &mut outbox,
            );
        }
    });
    let retires = wall_us(|| {
        for n in 0..BURST {
            on_release_complete(
                handoff(3, n, TRANSIENT_COMPLETE_STEP),
                &mut owned,
                &mut stats,
                &cfg,
                &mut outbox,
            );
        }
    });
    let promotes = wall_us(|| {
        for n in 0..BURST {
            on_transient_promote(
                TransientCopy {
                    transfer: TransferId(u128::from(4_000 + n)),
                    step_id: TRANSIENT_DROP_STEP,
                    fence: Fence(1),
                    adopt: 1,
                },
                &mut owned,
                &mut applied,
                &mut stats,
                &cfg,
                (&RealmRegions::default(), &PlacementLedger::default()),
                &mut outbox,
            );
        }
    });
    assert_eq!(
        (
            stats.transients_handed_off,
            stats.transients_promoted,
            owned.0.len()
        ),
        (
            u64::from(BURST),
            u64::from(BURST),
            (BESIDE + 3 * BURST) as usize
        ),
        "each step acted on its own copy"
    );
    [tick, releases, retires, promotes]
}

/// ★ G-BURST c1 AND c2 (THE COST OF A HAND-OVER'S STEPS; PH35 and PH48; the step 1 plan's §3.75 item 6: readings in a
/// release build on this Mac, written before their run). c1: the steps of one busy tick beside 10 000 moving things, 100
/// releases, 100 retires, 100 promotes, one emit of 100 copies and one re-drive of 100. c2: the emit and the re-drive of
/// a tick in which nothing crosses, beside the same 10 000. Five runs each; the middle one is the reading.
/// Tolerances after the index: c1 1 ms together, c2 1 µs. Predicted: c1 5 to 40 ms before and 0.1 to 0.3 ms after; c2 50
/// to 400 µs before and under 0.2 µs after.
/// `cargo test --release -p vd-sim --lib g_burst_c -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_burst_c1_c2_the_steps_of_a_hand_over_beside_ten_thousand_moving_things() {
    let runs: [[f64; 4]; 5] = std::array::from_fn(|_| busy_steps_us());
    let parts = [
        "the emit and the re-drive",
        "the releases",
        "the retires",
        "the promotes",
    ];
    for (at, part) in parts.into_iter().enumerate() {
        let (middle, spread) = middle_and_spread(runs.map(|run| run[at]));
        println!("G-BURST c1, {part}: {middle:.1} µs (the spread {spread:.1} µs)");
    }
    let (middle, spread) = middle_and_spread(runs.map(|run| run.iter().sum()));
    println!(
        "G-BURST c1, the busy tick's steps together: {middle:.1} µs (the spread {spread:.1} µs)"
    );
    let quiet: [f64; 5] = std::array::from_fn(|_| {
        let mut rig = shard_beside_many(false);
        let mut systems = emit_and_redrive();
        systems
            .initialize(&mut rig.world)
            .expect("two systems of the shard");
        wall_us(|| {
            for _ in 0..1_000 {
                systems.run(&mut rig.world);
            }
        }) / 1_000.0
    });
    let (middle, spread) = middle_and_spread(quiet);
    println!(
        "G-BURST c2, the emit and the re-drive with no hand-over: {middle:.3} µs a tick (the spread {spread:.3} µs)"
    );
}

/// c4's one run beside `players` players: the wall time (µs) of one demote, as the mean of 100 that come in one tick, less
/// the same shard's tick with no message.
fn demote_us(players: u32) -> f64 {
    let mut rig = Rig::with_config_and_kind(config(), system_kind());
    rig.grant_realm();
    let player = |n: u32| EntityId::pack(EntityKind::Player, 1, 7, n);
    for n in 0..players {
        insert_owned_dot(&mut rig, SessionId(u128::from(n)), player(n), DVec3::ONE);
    }
    let _ = rig.tick(vec![]);
    let quiet = wall_us(|| drop(rig.tick(vec![])));
    // The leavers stand evenly in the shard's list of players, so one search reads half of it in the mean.
    let demotes: Vec<Inbound> = (0..BURST)
        .map(|n| demote_msg(player(n * (players / BURST)), Fence(2)))
        .collect();
    let busy = wall_us(|| drop(rig.tick(demotes)));
    (busy - quiet) / f64::from(BURST)
}

/// ★ G-BURST c4 (D-PHYS-1 (qqqq); the step 1 plan's §3.75 item 6: a reading, not a gate): one demote of a player beside
/// 100 and beside 1 000 players. The handler searches the shard's players, because their book is keyed by session.
/// Predicted: under 20 µs beside 1 000 players.
/// `cargo test --release -p vd-sim --lib g_burst_c -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_burst_c4_one_demote_of_a_player_beside_a_thousand_players() {
    for players in [100, 1_000] {
        let runs: [f64; 5] = std::array::from_fn(|_| demote_us(players));
        let (middle, spread) = middle_and_spread(runs);
        println!(
            "G-BURST c4, one demote beside {players} players: {middle:.2} µs (the spread {spread:.2} µs)"
        );
    }
}

/// A shard of the star system's kind that holds `players` owned players, after one tick.
fn shard_with_players(players: u32) -> Rig {
    let mut rig = Rig::with_config_and_kind(config(), system_kind());
    rig.grant_realm();
    for n in 0..players {
        insert_owned_dot(&mut rig, SessionId(u128::from(n)), c4_player(n), DVec3::ONE);
    }
    let _ = rig.tick(vec![]);
    rig
}

/// The player of number `n` in the readings of F7-9b (c4's own form).
fn c4_player(n: u32) -> EntityId {
    EntityId::pack(EntityKind::Player, 1, 7, n)
}

/// ★ F7-9b's run of c4 at the drain alone (the step 1 plan's §3.106 item 4, gate 6): the wall time (µs) of one demote
/// beside `players` players, as the mean of 100 that come in one drain (`process_inbound` alone), less the same drain
/// with no message. The drain runs once with no message first, so neither reading holds the schedule's first run.
fn demote_drain_us(players: u32) -> f64 {
    let mut rig = shard_with_players(players);
    let mut drain = Schedule::default();
    drain.add_systems(crate::stub::register::process_inbound);
    drain.initialize(&mut rig.world).expect("the shard's drain");
    rig.world.resource_mut::<InboundBox>().0 = vec![];
    drain.run(&mut rig.world);
    let quiet = wall_us(|| drain.run(&mut rig.world));
    // The leavers stand evenly in the shard's list of players, so a pass over the book reads half of it in the mean.
    rig.world.resource_mut::<InboundBox>().0 = (0..BURST)
        .map(|n| demote_msg(c4_player(n * (players / BURST)), Fence(2)))
        .collect();
    let busy = wall_us(|| drain.run(&mut rig.world));
    assert_eq!(
        rig.world
            .resource::<Dots>()
            .0
            .values()
            .filter(|dot| !dot.authority.holds())
            .count(),
        BURST as usize,
        "each demote fenced its own owned copy"
    );
    (busy - quiet) / f64::from(BURST)
}

/// ★ GATE 6, G-DEMOTE-COST (F7-9b; ruling PH76; the step 1 plan's §3.106 item 4; a reading, written before its run; a
/// release build): one demote of a player beside 100, 1 000 and 10 000 players, at the drain alone; five runs, the
/// middle one the reading. PREDICTED: on the scaffold it grows with the players (0.5 to 3 µs beside 1 000, 5 to 30 µs
/// beside 10 000); after the build at most 2 µs at each size, and beside 10 000 at most twice the reading beside 100.
/// `cargo test --release -p vd-sim --lib g_demote_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_demote_cost_one_demote_beside_ten_thousand_players() {
    for players in [100, 1_000, 10_000] {
        let runs: [f64; 5] = std::array::from_fn(|_| demote_drain_us(players));
        let (middle, spread) = middle_and_spread(runs);
        println!(
            "G-DEMOTE-COST, one demote beside {players} players: {middle:.3} µs (the spread {spread:.3} µs)"
        );
    }
}

/// ★ GATE 8, G-QUIET-TICK (F7-9b; ruling PH76; the step 1 plan's §3.106 item 4; a reading, written before its run; a
/// release build): the shard's whole tick beside 10 000 players with no message (the shard's own schedule; the rig's
/// check of its books is not in it); five runs, the middle one the reading. PREDICTED: on the scaffold and after the
/// build, the same within the larger of their spreads.
/// `cargo test --release -p vd-sim --lib g_quiet_tick -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_quiet_tick_a_tick_with_no_change_of_the_book() {
    let runs: [f64; 5] = std::array::from_fn(|_| {
        let mut rig = shard_with_players(10_000);
        wall_us(|| drop(rig.tick_with_no_check(vec![])))
    });
    let (middle, spread) = middle_and_spread(runs);
    println!(
        "G-QUIET-TICK, a tick beside 10 000 players with no message: {middle:.1} µs (the spread {spread:.1} µs)"
    );
}
