//! ★ F8-11, PART B (ruling PH80; the step 1 plan's §3.110 part B; D-PHYS-1 (zzzzzz)): THE WORD OF A SESSION NAMES ITS
//! ACCOUNT. The gates G-ACCOUNT-ATTACH, G-ACCOUNT-SLOT, G-ACCOUNT-SAME and G-ACCOUNT-OLDER, each on both shard kinds
//! (HR4). Each prediction was written before its run (§3.110 item 4 (4) to (6); G-ACCOUNT-OLDER ADDED before its run,
//! for the word with an older fence of part B (f)), and each gate uses only the API of `95815390`, so it runs on the
//! build before the cure and after it.
//!
//! The rig: a shard that holds its realm and a copy of the session `SESSION` from the gateway `GATEWAY`. A gateway's
//! computer that starts again under its number can give a new login the session id of a player of its earlier life
//! (`gateway::session::SessionMint`: by chance, or by a defect). The copy of the earlier life's player then carries
//! another account than the new login's words.

use super::*;

/// The account of the earlier life's player.
const EARLIER: AccountId = AccountId(1000);

/// The account of the new life's login, whose session id came again.
const LATER: AccountId = AccountId(1001);

/// The player whose hand-over into this realm an input slot opens (a player of the new life).
const CROSSER: EntityId = EntityId(0xC0FFEE);

/// An attach of `SESSION` from `GATEWAY` of `account` at `fence`, with no spawn pose.
fn attach_of(account: AccountId, fence: Fence) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::AttachSession {
            session: SESSION,
            fence,
            account,
            spawn: None,
        },
    )
}

/// An input slot of `SESSION` from `GATEWAY` of `account` at `fence`, for the hand-over of `subject` into this realm.
fn slot_of(account: AccountId, fence: Fence, subject: EntityId) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::OpenInputSlot {
            session: SESSION,
            fence,
            account,
            resume_from_seq: 0,
            subject: DirectoryKey::Entity(subject),
        },
    )
}

/// The session replies of `sent` to the gateway (its control lane's words).
fn replies(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<ShardToGateway> {
    sent.iter()
        .filter(|(to, class, _)| (*to == GATEWAY) & (*class == MsgClass::Control))
        .filter_map(|(_, _, bytes)| postcard::from_bytes(bytes).ok())
        .collect()
}

/// The replies of `sent` that name `player` as the session's player: a `SessionAttached` or a `SubscriptionReady` with
/// that entity.
fn naming(sent: &[(NodeId, MsgClass, Vec<u8>)], player: EntityId) -> Vec<ShardToGateway> {
    replies(sent)
        .into_iter()
        .filter(|reply| match reply {
            ShardToGateway::SessionAttached { entity, .. }
            | ShardToGateway::SubscriptionReady { entity, .. } => *entity == player,
            _ => false,
        })
        .collect()
}

/// The flows of `sent` to the orchestrator.
fn to_orch(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<InterShardFlow> {
    sent.iter()
        .filter(|(to, _, _)| *to == ORCH)
        .filter_map(|(_, _, bytes)| postcard::from_bytes(bytes).ok())
        .collect()
}

/// A shard of `kind` that holds its realm and an owned copy of `SESSION` of `account`'s player at `fence`: a login that
/// the directory granted. Returns the rig and the copy's player.
fn holding(kind: NodeKind, account: AccountId, fence: Fence) -> (Rig, EntityId) {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    rig.grant_realm();
    let _ = rig.tick(vec![attach_of(account, fence)]);
    let _ = rig.confirm_entity_grant(SESSION);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(
        (dot.granted, dot.authority.simulates(), dot.account),
        (true, true, account),
        "the fixture: an owned copy of the session's player"
    );
    (rig, dot.entity)
}

/// The copy of `SESSION` in the book: (its player, its account, its session fence, it departs).
fn copy(rig: &Rig) -> Option<(EntityId, AccountId, Fence, bool)> {
    rig.world
        .resource::<Dots>()
        .0
        .get(&SESSION)
        .map(|dot| (dot.entity, dot.account, dot.session_fence, dot.departing))
}

/// The readings of G-ACCOUNT-ATTACH on one shard kind.
#[derive(Debug, PartialEq)]
struct AttachReadings {
    /// The replies that name the earlier player at the later attach's tick and at the tick after it.
    named_earlier: Vec<ShardToGateway>,
    /// The copy after those two ticks.
    copy: Option<(EntityId, AccountId, Fence, bool)>,
    /// Whether the revoke of the earlier player's lease went to the orchestrator at those two ticks.
    revoked: bool,
    /// The copy after the directory's head with no record of the earlier player.
    after_head: Option<(EntityId, AccountId, Fence, bool)>,
    /// The copy that the next attach of the later account made: (its account, it is not the earlier player).
    next: Option<(AccountId, bool)>,
    /// ★ With the build (its prediction written before its run): the words of the session that met a copy of another
    /// account (`session_words_other_account`).
    words: u64,
}

/// G-ACCOUNT-ATTACH's readings on `kind`.
fn attach_readings(kind: NodeKind) -> AttachReadings {
    let (mut rig, earlier) = holding(kind, EARLIER, Fence(1));
    let mut sent = rig.tick(vec![attach_of(LATER, Fence(1))]);
    sent.extend(rig.tick(vec![]));
    let named_earlier = naming(&sent, earlier);
    let copy_now = copy(&rig);
    let revoked = to_orch(&sent).contains(&InterShardFlow::Directory(DirectoryOp::LeaseRevoke {
        key: DirectoryKey::Entity(earlier),
        fence: Fence(1),
    }));
    let gone = DirectoryReply::Head {
        key: DirectoryKey::Entity(earlier),
        record: None,
    };
    let _ = rig.tick(vec![wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(gone),
    )]);
    let after_head = copy(&rig);
    let _ = rig.tick(vec![attach_of(LATER, Fence(1))]);
    let next = copy(&rig).map(|(entity, account, ..)| (account, entity != earlier));
    AttachReadings {
        named_earlier,
        copy: copy_now,
        revoked,
        after_head,
        next,
        words: rig
            .world
            .resource::<StubStats>()
            .session_words_other_account,
    }
}

/// ★ G-ACCOUNT-ATTACH (F8-11 part B; §3.110 item 4 (4)): a shard holds a granted, owned copy of session S of account
/// 1000, and an attach of S of account 1001 at the copy's fence comes. PREDICTED before the run, after the build: no
/// reply names the copy's player; the copy departs, and its revoke goes at the next tick; after the head with no record
/// the book holds no copy of S; the next attach of S of account 1001 makes a new copy of account 1001; the same
/// readings on both shard kinds. ON THE SCAFFOLD: FAILS at the first claim (a `SessionAttached` with the player of
/// account 1000).
///
/// ★ The counter `session_words_other_account`, PREDICTED with the build before its run: 1 (the later attach).
///
/// **Example.** The computer of a gateway stops and starts again under its number, and the first login of its new life
/// gets by chance the session id of a player of its earlier life. The planet's shard holds that player's body. The
/// attach of the new account ends that body as a log-out ends it, and the new account gets its own player one round
/// trip later, never the earlier player's body.
#[test]
fn g_account_attach_a_word_of_another_account_ends_the_earlier_lifes_copy() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let (_, earlier) = holding(kind, EARLIER, Fence(1));
        assert_eq!(
            attach_readings(kind),
            AttachReadings {
                named_earlier: Vec::new(),
                copy: Some((earlier, EARLIER, Fence(1), true)),
                revoked: true,
                after_head: None,
                next: Some((LATER, true)),
                words: 1,
            },
            "(the {name} shard: the replies that name the earlier player, the copy, the revoke, the copy after the \
             head, the next copy)"
        );
    }
}

/// The readings of G-ACCOUNT-SLOT on one shard kind.
#[derive(Debug, PartialEq)]
struct SlotReadings {
    /// The replies that name the earlier player at the slot's tick and at the tick after it.
    named_earlier: Vec<ShardToGateway>,
    /// The copy after those two ticks.
    copy: Option<(EntityId, AccountId, Fence, bool)>,
    /// The last discarded input after an input of the session.
    discard: Option<(SessionId, Option<u64>, DiscardReason)>,
    /// ★ With the build (its prediction written before its run): the words of the session that met a copy of another
    /// account (`session_words_other_account`).
    words: u64,
}

/// G-ACCOUNT-SLOT's readings on `kind`.
fn slot_readings(kind: NodeKind) -> SlotReadings {
    let (mut rig, earlier) = holding(kind, EARLIER, Fence(1));
    let mut sent = rig.tick(vec![slot_of(LATER, Fence(1), CROSSER)]);
    sent.extend(rig.tick(vec![]));
    let named_earlier = naming(&sent, earlier);
    let copy_now = copy(&rig);
    let _ = rig.tick(vec![input_msg(1, Fence(1), [1.0, 0.0, 0.0], [0.0, 0.0])]);
    let discard = rig.world.resource::<InputLog>().discarded().last().copied();
    SlotReadings {
        named_earlier,
        copy: copy_now,
        discard,
        words: rig
            .world
            .resource::<StubStats>()
            .session_words_other_account,
    }
}

/// ★ G-ACCOUNT-SLOT (F8-11 part B; §3.110 item 4 (5)): a shard holds an owned copy of session S of account 1000, whose
/// gateway is G. An input slot of S of account 1001 from G comes (another player's hand-over into this realm), then an
/// input of S. PREDICTED before the run, after the build: no reply names the copy's player; the copy departs; the input
/// moves nothing (discarded, `Departing`); the same readings on both shard kinds. ON THE SCAFFOLD: FAILS at the first
/// claim (a `SubscriptionReady` with the player of account 1000: "the player is here", F4).
///
/// ★ The counter `session_words_other_account`, PREDICTED with the build before its run: 1 (the slot; an input is no
/// word).
///
/// **Example.** The new life's player of a session id that came again walks from the galaxy into System 7, where the
/// earlier life's player of that id still stands. The slot never hands the earlier player's body to the new account:
/// the body ends as a log-out ends it, and the new player's hand-over brings it back by its own run of answers.
#[test]
fn g_account_slot_a_slot_of_another_account_ends_the_earlier_lifes_copy() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let (_, earlier) = holding(kind, EARLIER, Fence(1));
        assert_eq!(
            slot_readings(kind),
            SlotReadings {
                named_earlier: Vec::new(),
                copy: Some((earlier, EARLIER, Fence(1), true)),
                discard: Some((SESSION, None, DiscardReason::Departing)),
                words: 1,
            },
            "(the {name} shard: the replies that name the earlier player, the copy, the last discard)"
        );
    }
}

/// ★ G-ACCOUNT-SAME (F8-11 part B; §3.110 item 4 (6)): an attach and an input slot of the copy's own account behave as
/// today: the attach's reply names the copy's player, a slot of the player that lives here says "the player is here",
/// and the copy does not depart. PREDICTED before the run: PASSES on the scaffold and after the build, on both shard
/// kinds.
///
/// ★ The counter `session_words_other_account`, PREDICTED with the build before its run: 0.
///
/// **Example.** A player's gateway retries its attach, and later the same player's hand-over into this realm opens its
/// slot here. Each word names the player's own body, as before F8-11.
#[test]
fn g_account_same_a_word_of_the_copys_own_account_changes_nothing() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let (mut rig, earlier) = holding(kind, EARLIER, Fence(1));
        let attach = naming(&rig.tick(vec![attach_of(EARLIER, Fence(1))]), earlier);
        let slot = naming(
            &rig.tick(vec![slot_of(EARLIER, Fence(1), earlier)]),
            earlier,
        );
        let frame = config().frame;
        assert_eq!(
            (
                attach,
                slot,
                copy(&rig),
                rig.world
                    .resource::<StubStats>()
                    .session_words_other_account,
            ),
            (
                vec![ShardToGateway::SessionAttached {
                    session: SESSION,
                    entity: earlier,
                    frame,
                    realm_fence: Fence(1),
                }],
                vec![ShardToGateway::SubscriptionReady {
                    session: SESSION,
                    entity: earlier,
                    frame,
                    realm_fence: Fence(1),
                }],
                Some((earlier, EARLIER, Fence(1), false)),
                0,
            ),
            "(the {name} shard: the attach's reply, the slot's word, the copy, the words of another account)"
        );
    }
}

/// ★ G-ACCOUNT-OLDER (F8-11 part B (f); ADDED before its run): a shard holds an owned copy of session S of account 1001
/// at fence 2 (the new life's player), and an attach and an input slot of S of account 1000 at fence 1 come (late words
/// of the earlier life). PREDICTED before the run, after the build: no reply names the copy's player, and the copy
/// stays as it was (its account, its fence, not departing); the same readings on both shard kinds. ON THE SCAFFOLD:
/// FAILS at the first claim (the attach's `SessionAttached` names the copy's player; the slot is dropped by its stale
/// fence).
///
/// ★ The counter `session_words_other_account`, PREDICTED with the build before its run: 2 (the attach and the slot).
///
/// **Example.** A late attach of the earlier life's player comes to the planet's shard after the new life's player of
/// that session id logged in there. The late word is counted, answers nothing, and the new player keeps its body.
#[test]
fn g_account_older_a_late_word_of_another_account_changes_nothing() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let (mut rig, later) = holding(kind, LATER, Fence(2));
        let mut sent = rig.tick(vec![attach_of(EARLIER, Fence(1))]);
        sent.extend(rig.tick(vec![slot_of(EARLIER, Fence(1), CROSSER)]));
        sent.extend(rig.tick(vec![]));
        assert_eq!(
            (
                naming(&sent, later),
                copy(&rig),
                rig.world
                    .resource::<StubStats>()
                    .session_words_other_account,
            ),
            (Vec::new(), Some((later, LATER, Fence(2), false)), 2),
            "(the {name} shard: the replies that name the new player, the copy, the words of another account)"
        );
    }
}
