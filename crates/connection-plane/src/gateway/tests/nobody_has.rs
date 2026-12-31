//! ★ G-NO-BODY 1 TO 6, THE GATEWAY's HALF (the physics track's F8-17b, ruling PH86; the step 1 plan's §3.128; written before
//! their first run): a player whom no computer has is told so, and can log in again (`gateway/seek.rs`).
//!
//! The names: SHARD serves System 7, where Ann logs in. Her body is in the memory of that computer alone. A beat of the
//! gateway is 25 ticks here, half a second, and each session has its own turn in it.

use super::chains::{asked_heads, asked_keys};
use super::*;

const BEAT: u64 = 25;

/// In how many beats Ann must be left out: five seconds.
const LEFT_OUT: u64 = 10;

const SYSTEM_7: RealmId = RealmId::System(7);

/// In no tick.
const NEVER: [u64; 0] = [];

/// The first turn of `session` from the tick `from` on.
fn turn_from(session: SessionId, from: u64) -> u64 {
    let turn = session.0 % u128::from(BEAT);
    let turn = u64::try_from(turn).expect("less than a beat");
    let first = (from..).find(|tick| (tick + turn) % BEAT == 0);
    first.expect("each beat has one")
}

/// The computer `from` says its level of the tick `at`, on the window of those who stand in its realm: the gateway's `n`-th one.
fn level(from: NodeId, n: u64, at: u64) -> Inbound {
    let level = leaf_frame(WindowId(n), 1_000 + at);
    wire(from, MsgClass::RealmSnapshot, &level)
}

/// System 7 speaks, and nobody names Ann.
fn speaks(at: u64) -> Vec<Inbound> {
    vec![level(SHARD, 1, at)]
}

/// System 7 speaks, and it names Ann.
fn names_ann(at: u64) -> Vec<Inbound> {
    vec![level(SHARD, 1, at), login_frame()]
}

/// The ticks `from..=to` of the gateway, each with the words of `comes`: in which of them it asked who has Ann.
fn asks(rig: &mut Rig, (from, to): (u64, u64), comes: impl Fn(u64) -> Vec<Inbound>) -> Vec<u64> {
    let ann = DirectoryKey::Entity(LOGIN_PLAYER);
    let asks = (from..=to).filter(|tick| {
        set_tick(rig, *tick);
        asked_keys(&rig.tick(comes(*tick))).contains(&ann)
    });
    asks.collect()
}

/// Ann's gateway from its tick 2 on.
fn ann_is_in() -> (Rig, SessionId, u64) {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    (rig, session, turn_from(session, 2))
}

/// Ann is looked for: System 7 left her out in ten beats, and the gateway asked in the last tick.
fn ann_is_looked_for() -> (Rig, SessionId, u64) {
    let (mut rig, session, turn) = ann_is_in();
    let asked = turn + (LEFT_OUT - 1) * BEAT;
    assert_eq!(asks(&mut rig, (2, asked), speaks), [asked], "the fixture");
    (rig, session, asked)
}

/// The directory's record of Ann.
fn record(holder: NodeId, fence: u64, in_transfer: Option<TransferId>) -> OwnerRecord {
    OwnerRecord {
        authority: AuthorityRef::Shard(holder),
        fence: Fence(fence),
        lease_expires: UniverseTick(1_000),
        in_transfer,
    }
}

/// The answer `said` comes in the tick `at`: what the gateway sent, and whether Ann's session is there still.
fn hears(
    rig: &mut Rig,
    at: u64,
    said: Option<OwnerRecord>,
) -> (Vec<(NodeId, MsgClass, Vec<u8>)>, bool) {
    set_tick(rig, at);
    let sent = rig.tick(vec![head_of_player(LOGIN_PLAYER, said)]);
    let is_there = !rig.world.resource::<GatewaySessions>().is_empty();
    (sent, is_there)
}

/// The fences at which the gateway gave Ann's record back.
fn given_back(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<Fence> {
    let to_the_directory = sent.iter().filter(|(to, _, _)| *to == ORCH);
    let words = to_the_directory.map(|(_, _, bytes)| postcard::from_bytes(bytes).expect("decode"));
    let given = words.filter_map(|word: InterShardFlow| match word {
        InterShardFlow::Directory(DirectoryOp::LeaseRevoke { key, fence }) => {
            (key == DirectoryKey::Entity(LOGIN_PLAYER)).then_some(fence)
        }
        _ => None,
    });
    given.collect()
}

/// Ann's session ended in `sent`: her client reads why, her computer and the directory hear it, and her record goes back at
/// the fences `given`.
fn ends(rig: &Rig, sent: &[(NodeId, MsgClass, Vec<u8>)], session: SessionId, given: &[Fence]) {
    let reason = "the place where you stood has stopped; log in again to come back".to_owned();
    let told = decode_controls(sent, CLIENT);
    assert_eq!(told, [ServerControlMsg::Close { reason }]);
    assert!(detach_sent(sent, session), "her computer hears it");
    assert!(revoke_sent(sent, session), "the directory hears it");
    assert_eq!(given_back(sent), given, "her record");
    assert_eq!(players(rig), BTreeMap::new());
    assert_eq!(rig.stats().sessions_closed_no_body, 1);
}

/// ★ G-NO-BODY 1, WHEN THE GATEWAY LOOKS FOR A PLAYER:
/// - never, while somebody names Ann (30 seconds), and never while System 7 says nothing at all (a minute);
/// - in the tenth beat in which System 7 spoke and did not name her, and at each further beat;
/// - one row of Ann begins the count again;
/// - a silence of System 7 counts nothing, however long, and the count goes on behind it;
/// - while a hand-over of Ann is open nothing counts, and the count begins behind its end.
///
/// PREDICTED on the text before: FAILS at the third claim (the gateway never asks).
///
/// **Example.** System 7's computer crashes and starts again. It says where the ships are, and it knows no Ann.
#[test]
fn g_no_body_1_the_gateway_looks_for_a_player_whom_nobody_names() {
    let (mut rig, ..) = ann_is_in();
    assert_eq!(asks(&mut rig, (2, 1_500), names_ann), NEVER, "Ann is there");
    let (mut rig, ..) = ann_is_in();
    let nothing = |_| Vec::new();
    assert_eq!(asks(&mut rig, (2, 3_000), nothing), NEVER, "a silence");

    let (mut rig, _, turn) = ann_is_in();
    let tenth = turn + (LEFT_OUT - 1) * BEAT;
    let asked = asks(&mut rig, (2, tenth + 2 * BEAT), speaks);
    assert_eq!(asked, [tenth, tenth + BEAT, tenth + 2 * BEAT]);
    assert_eq!(rig.stats().players_sought, 3);

    // Nine beats without her, one row, and then ten beats without her.
    let (mut rig, _, turn) = ann_is_in();
    let row_at = turn + (LEFT_OUT - 2) * BEAT + 1;
    let once = |at: u64| match at == row_at {
        true => names_ann(at),
        false => speaks(at),
    };
    let asked = asks(&mut rig, (2, tenth + 11 * BEAT), once);
    assert_eq!(asked, [tenth + 10 * BEAT, tenth + 11 * BEAT], "a row");

    // Five beats without her, a silence of 40 beats, and then five more.
    let (mut rig, _, turn) = ann_is_in();
    let (stops, goes_on) = (turn + 4 * BEAT, turn + 44 * BEAT);
    let with_a_hang = |at: u64| match (at > stops) & (at <= goes_on) {
        true => Vec::new(),
        false => speaks(at),
    };
    let asked = asks(&mut rig, (2, goes_on + 5 * BEAT), with_a_hang);
    assert_eq!(asked, [goes_on + 5 * BEAT], "a silence counts nothing");

    // A hand-over is open for 16 seconds, and then it is given up.
    let (mut rig, session, _) = ann_is_in();
    let transfer = XFER;
    let abort = || saga_cmd(TransferControl::AbortTransfer { transfer, session });
    let handed_over = |at: u64| match at {
        2 => vec![level(SHARD, 1, at), prepare_named(session, XFER, DEST)],
        800 => vec![level(SHARD, 1, at), abort()],
        _ => speaks(at),
    };
    let tenth = turn_from(session, 800) + (LEFT_OUT - 1) * BEAT;
    assert_eq!(asks(&mut rig, (2, tenth), handed_over), [tenth]);
}

/// ★ G-NO-BODY 2, WHAT THE DIRECTORY'S ANSWER DOES, where Ann is looked for:
/// - it names another computer at a newer fence: the stick goes there, and the count begins again;
/// - a hand-over has her record: nothing, and the gateway asks again at the next beat. (Ann logged in and never crossed, so
///   the first record tells the gateway her fence. By the older rule the stick goes to that computer once more then, and the
///   count begins again.)
/// - it names System 7's computer, and nothing is on its way: nobody has Ann. Her session ends, she reads why, and her record
///   goes back to the directory;
/// - it has no record of her: the same, with nothing to give back.
///
/// And where nobody looks for her, the same answer ends nothing.
///
/// PREDICTED on the text before: FAILS in the fixture (the gateway never asks).
#[test]
fn g_no_body_2_the_directorys_answer_decides() {
    let (mut rig, session, at) = ann_is_looked_for();
    let (_, is_there) = hears(&mut rig, at + 1, Some(record(DYN_DEST, 3, None)));
    assert!(is_there, "another computer has her");
    assert_eq!(route_state(&rig, session).authority, DYN_DEST);
    let asked = asks(&mut rig, (at + 2, at + 20 * BEAT), speaks);
    assert_eq!(asked, NEVER, "that computer says nothing yet");

    let (mut rig, _, first) = ann_is_looked_for();
    let second = first + LEFT_OUT * BEAT;
    for (at, asks_at) in [(first, second), (second, second + BEAT)] {
        let on_its_way = record(SHARD, 1, Some(XFER));
        let (sent, is_there) = hears(&mut rig, at + 1, Some(on_its_way));
        assert!(is_there, "a hand-over has her record");
        assert_eq!(given_back(&sent), []);
        let asked = asks(&mut rig, (at + 2, asks_at), speaks);
        assert_eq!(asked, [asks_at]);
    }

    let (mut rig, session, at) = ann_is_looked_for();
    let (sent, is_there) = hears(&mut rig, at + 1, Some(record(SHARD, 1, None)));
    assert!(!is_there);
    ends(&rig, &sent, session, &[Fence(1)]);

    let (mut rig, session, at) = ann_is_looked_for();
    let (sent, is_there) = hears(&mut rig, at + 1, None);
    assert!(!is_there);
    ends(&rig, &sent, session, &[]);

    let (mut rig, _, turn) = ann_is_in();
    let _ = asks(&mut rig, (2, turn + 8 * BEAT), speaks);
    let (_, is_there) = hears(&mut rig, turn + 8 * BEAT + 1, None);
    assert!(is_there, "nobody looks for her after nine beats");
}

/// ★ G-NO-BODY 2, BEHIND A HAND-OVER: Ann went to DEST at the fence 2, and DEST says that she is there and names her no more.
/// An answer at that fence is known: nobody has her. An answer at a newer one says that she was brought back to that computer:
/// the stick goes there again, and her session goes on.
///
/// PREDICTED on the text before: FAILS (the gateway never asks).
#[test]
fn g_no_body_2_a_newer_fence_of_the_same_computer_is_news() {
    for (fence, is_news) in [(2, false), (5, true)] {
        let mut rig = Rig::new();
        let (session, _) = rig.login();
        let _ = cross_to(&mut rig, session, XFER, DEST);
        let _ = rig.tick(vec![subscription_ready(DEST, session)]);
        let _ = rig.tick(vec![release_of(session, SHARD)]);
        let turn = turn_from(session, 2);
        let tenth = turn + (LEFT_OUT - 1) * BEAT;
        // (The gateway's second window for those who stand in a realm is the one at DEST, System 8.)
        let asked = asks(&mut rig, (2, tenth), |at| vec![level(DEST, 2, at)]);
        assert_eq!(asked, [tenth], "{fence}");
        let (_, is_there) = hears(&mut rig, tenth + 1, Some(record(DEST, fence, None)));
        assert_eq!(is_there, is_news, "{fence}");
    }
}

/// ★ G-NO-BODY 3, THE LAUNCHER'S WORD: System 7's computer named Ann up to the tick in which the launcher says that it ended,
/// and nothing comes from it any more. The gateway asks at Ann's next turn, and at each further one. The directory names that
/// computer still, at whatever fence, and her session ends. A word about another computer changes nothing.
///
/// PREDICTED on the text before: FAILS at the first question.
///
/// **Example.** Nobody else is in System 7, so no other computer starts for it. Ann reads what happened about two seconds
/// behind the crash, and not never.
#[test]
fn g_no_body_3_the_launcher_says_that_the_players_computer_ended() {
    for fence in [1, 7] {
        let (mut rig, session, turn) = ann_is_in();
        assert_eq!(asks(&mut rig, (2, turn), names_ann), NEVER);
        let hears_an_end = |rig: &mut Rig, ended: Vec<NodeId>, at: u64| {
            rig.world.insert_resource(EndedPeers(ended));
            let asked = asks(rig, (at, at), names_ann);
            rig.world.insert_resource(EndedPeers::default());
            asked
        };
        assert_eq!(hears_an_end(&mut rig, vec![DEST], turn + 1), NEVER);
        let named = asks(&mut rig, (turn + 2, turn + 4 * BEAT), names_ann);
        assert_eq!(named, NEVER);
        let ends_at = turn + 4 * BEAT + 1;
        assert_eq!(hears_an_end(&mut rig, vec![DEST, SHARD], ends_at), NEVER);
        let (next, last) = (turn + 5 * BEAT, turn + 6 * BEAT);
        let nothing = |_| Vec::new();
        let asked = asks(&mut rig, (ends_at + 1, last), nothing);
        assert_eq!(asked, [next, last], "each turn");
        let (sent, is_there) = hears(&mut rig, last + 1, Some(record(SHARD, fence, None)));
        assert!(!is_there, "{fence}");
        ends(&rig, &sent, session, &[Fence(fence)]);
    }
}

/// ★ G-NO-BODY 3, OF A COMPUTER THAT ENDED NO FENCE IS NEWS (written when a control showed that no gate held it; before its
/// run): Ann went to DEST at the fence 2, and DEST ends. The directory names DEST still, at the fence that the gateway knows
/// or at a newer one. Her body went with that computer, so her session ends.
///
/// PREDICTED: PASSES; where a newer fence is news of each computer, it FAILS at the fence 5.
///
/// **Example.** A re-home brought Ann back to the computer that she had left, and that computer crashed a moment later.
#[test]
fn g_no_body_3_of_a_computer_that_ended_no_fence_is_news() {
    for fence in [2, 5] {
        let mut rig = Rig::new();
        let (session, _) = rig.login();
        let _ = cross_to(&mut rig, session, XFER, DEST);
        let _ = rig.tick(vec![subscription_ready(DEST, session)]);
        let _ = rig.tick(vec![release_of(session, SHARD)]);
        rig.world.insert_resource(EndedPeers(vec![DEST]));
        let nothing = |_| Vec::new();
        let asked = asks(&mut rig, (2, 2), nothing);
        rig.world.insert_resource(EndedPeers::default());
        let next = turn_from(session, 3);
        let later = asks(&mut rig, (3, next), nothing);
        assert_eq!([asked, later].concat().last(), Some(&next), "{fence}");
        let (sent, is_there) = hears(&mut rig, next + 1, Some(record(DEST, fence, None)));
        assert!(!is_there, "{fence}");
        assert_eq!(given_back(&sent), [Fence(fence)]);
    }
}

/// ★ G-NO-BODY 3, AN END FROM BEFORE THE ATTACH IS OVER (written when a control showed that no gate held it; before its run):
/// Ann logs in. While she waits, the launcher says that the computer of System 7 ended. It is there again, and it has her.
/// System 7 names her at each tick from then on. The gateway never asks who has her.
///
/// PREDICTED: PASSES; where the attach forgets nothing, it FAILS: asked at each turn.
///
/// **Example.** System 7's computer crashes in the second in which Ann logs in. The next one takes her in, and she plays.
#[test]
fn g_no_body_3_an_end_from_before_the_attach_is_over() {
    let mut rig = Rig::new();
    let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
    let session = rig.world.resource::<GatewaySessions>().sessions().next();
    let session = session.expect("a session that waits");
    rig.world.insert_resource(EndedPeers(vec![SHARD]));
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
    rig.world.insert_resource(EndedPeers::default());
    let attached = ShardToGateway::SessionAttached {
        session,
        entity: LOGIN_PLAYER,
        frame: FrameRef::SystemSpace { system_seed: 7 },
        realm_fence: Fence(1),
    };
    let _ = rig.tick(vec![wire(SHARD, MsgClass::Control, &attached)]);
    assert!(session_active(&rig, session), "the fixture");
    assert_eq!(asks(&mut rig, (2, 4 * BEAT), names_ann), NEVER);
}

/// ★ G-NO-BODY 4, ANOTHER COMPUTER TAKES THE REALM OVER: System 7's computer says nothing any more, and nobody says that it
/// ended. While nobody names Ann, the gateway asks at each beat who serves System 7 (for a player who is named it never asks:
/// her own computer says it). The directory names another computer. The gateway hears that one, and in the tenth beat in which
/// it does not name Ann, the gateway looks for her.
///
/// PREDICTED on the text before: FAILS at the question for System 7.
///
/// **Example.** The machine of System 7's computer burns. Thirteen seconds later another one runs System 7. Ann sees the ships
/// fly again, and five seconds later she reads that the place where she stood has stopped.
#[test]
fn g_no_body_4_another_computer_takes_the_players_realm_over() {
    let asks_who_serves = |rig: &mut Rig, at: u64, comes: Vec<Inbound>| {
        set_tick(rig, at);
        let sent = rig.tick(comes);
        asked_heads(&sent).any(|key| key == DirectoryKey::Realm(SYSTEM_7))
    };
    let (mut rig, session, _) = ann_is_in();
    let asked = (2..=100).filter(|at| asks_who_serves(&mut rig, *at, names_ann(*at)));
    assert_eq!(asked.collect::<Vec<_>>(), NEVER, "Ann is named");
    // (The beat of the gateway itself is each 25th tick.)
    let asked = (101..=160).filter(|at| asks_who_serves(&mut rig, *at, Vec::new()));
    let asked: Vec<u64> = asked.collect();
    assert_eq!(asked.last(), Some(&150), "{asked:?}");
    let serves = InterShardFlow::DirectoryReply(DirectoryReply::Head {
        key: DirectoryKey::Realm(SYSTEM_7),
        record: Some(record(DYN_DEST, 2, None)),
    });
    set_tick(&mut rig, 161);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &serves)]);
    let tenth = turn_from(session, 162) + (LEFT_OUT - 1) * BEAT;
    let other = |at| vec![level(DYN_DEST, 2, at)];
    assert_eq!(asks(&mut rig, (162, tenth), other), [tenth]);
    let (sent, is_there) = hears(&mut rig, tenth + 1, Some(record(SHARD, 1, None)));
    assert!(!is_there);
    ends(&rig, &sent, session, &[Fence(1)]);
}

/// ★ G-NO-BODY 5, WHILE THE PLAYER COMES TO ANOTHER COMPUTER, THAT ONE MUST HAVE THEM (written when a control showed that no
/// gate held it; before its run): Ann and Bob stand in System 7, and Ann is looked for. The directory says that DYN_DEST has
/// her, and the stick goes there. That computer says nothing yet. System 7's one speaks on, because Bob is there. The gateway
/// does not ask who has Ann.
///
/// PREDICTED: PASSES; where the computer of her old realm must have her still, it FAILS: asked ten beats later.
///
/// **Example.** A re-home brought Ann into the galaxy, whose computer is busy for some seconds. System 7 does not name her, and
/// it is right.
#[test]
fn g_no_body_5_the_computer_to_which_the_player_comes_must_have_them() {
    let (mut rig, session, at) = ann_is_looked_for();
    let _ = second_login(&mut rig, NodeId(101));
    let (_, is_there) = hears(&mut rig, at + 1, Some(record(DYN_DEST, 3, None)));
    assert!(is_there);
    assert_eq!(route_state(&rig, session).authority, DYN_DEST);
    let last = at + 20 * BEAT;
    assert_eq!(asks(&mut rig, (at + 2, last), speaks), NEVER);
    let windows = &rig.world.resource::<GatewaySessions>().windows;
    let newest = Some(UniverseTick(1_000 + last));
    assert_eq!(windows.newest_of(SHARD), newest, "the fixture: it speaks");
}

/// ★ G-NO-BODY 6, A SESSION THAT PAUSES IS NOT ENDED BY IT (written when a control showed that no gate held it; before its
/// run): the launcher says that System 7's computer ended, and then the gateway hears nothing from the orchestrator for
/// longer than the grace, so Ann's session pauses. An answer comes that has no record of Ann. Her session stays: its own head
/// says first whether it goes on. It does, and the next answer ends it.
///
/// PREDICTED: PASSES; where a session that pauses is ended too, it FAILS at the first answer.
#[test]
fn g_no_body_6_a_session_that_pauses_is_not_ended_by_it() {
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let (session, _) = rig.login();
    rig.world.insert_resource(EndedPeers(vec![SHARD]));
    set_tick(&mut rig, 2);
    let _ = rig.tick(Vec::new());
    rig.world.insert_resource(EndedPeers::default());
    set_tick(&mut rig, 7);
    let _ = rig.tick(Vec::new());
    assert!(!session_active(&rig, session), "it pauses");
    let (_, is_there) = hears(&mut rig, 8, None);
    assert!(is_there, "it stays");
    assert_eq!(rig.stats().sessions_closed_no_body, 0);
    set_tick(&mut rig, 9);
    let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
    assert!(session_active(&rig, session), "it goes on");
    let (_, is_there) = hears(&mut rig, 10, None);
    assert!(!is_there);
    assert_eq!(rig.stats().sessions_closed_no_body, 1);
}
