//! ★ G-FIRST-ROW (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 14; FOUND by M32 on the
//! real path, and written before the cure): the player's first row in the realm that takes the player over is not lost
//! where it comes before the word that opens the picture of that realm.
//!
//! The names: SHARD serves System 7, where the player logs in. DEST serves System 8 and takes the player over.
//!
//! **Example.** A player flies into their own ship, and the ship turns. In one tick the ship's computer says "the player is
//! here" (a reliable word) and the player's first row in the ship (a datagram), and the row comes first. The client takes
//! its look over with the ship's turn in the tick of the first row that it has. Where that one was lost, the look stood one
//! tick of the turn beside the body for the player's whole stay: 2.5° in a ship that turns at 50° a second.

use super::*;

const THERE: FrameRef = FrameRef::SystemSpace { system_seed: 8 };
/// The fence of DEST's realm, as its word says it.
const ITS_FENCE: Fence = Fence(5);
const PLAYER: EntityId = EntityId(77);
const OTHER: EntityId = EntityId(5);
/// A session that no gateway test logs in.
const STRANGER: SessionId = SessionId(999);

/// One body of DEST: the row of `figure` in its tick `at`, for everybody or for the sessions that it names.
fn row(figure: EntityId, fence: Fence, at: u64, named: Option<Vec<SessionId>>) -> Inbound {
    let tick = UniverseTick(at);
    let snapshot = SnapshotDatagram {
        sub: SubId(0),
        frame_id: at,
        source_tick: TickId(at),
        universe_tick: tick,
        entities: vec![EntitySnap {
            entity: figure,
            pose: StampedPose::at_rest(THERE, DVec3::ZERO, tick),
        }],
    };
    let snapshot_bytes = postcard::to_allocvec(&snapshot).expect("encode");
    let source_tick = TickId(at);
    let word = match named {
        None => ShardToGateway::Frame {
            realm_fence: fence,
            source_tick,
            snapshot_bytes,
        },
        Some(recipients) => ShardToGateway::FrameFor {
            realm_fence: fence,
            source_tick,
            recipients,
            snapshot_bytes,
        },
    };
    wire(DEST, MsgClass::Snapshot, &word)
}

/// The player's own row, for everybody.
fn own(at: u64) -> Inbound {
    row(PLAYER, ITS_FENCE, at, None)
}

/// The row of another figure, for everybody.
fn other(at: u64) -> Inbound {
    row(OTHER, ITS_FENCE, at, None)
}

/// The bodies that `client` got, in their order: on which picture, of which tick, whose row.
fn given_to(client: NodeId, sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<(SubId, u64, EntityId)> {
    let bodies = sent
        .iter()
        .filter(|(to, class, _)| (*to == client) & (*class == MsgClass::Snapshot));
    let bodies = bodies.map(|(_, _, bytes)| {
        let body: SnapshotDatagram = postcard::from_bytes(bytes).expect("decode");
        (body.sub, body.universe_tick.0, body.entities[0].entity)
    });
    bodies.collect()
}

/// A player whose hand-over into System 8 is committed; DEST did not say yet that the player is there.
fn on_the_way() -> (Rig, SessionId) {
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = cross_to(&mut rig, session, XFER, DEST);
    (rig, session)
}

/// How many bodies this gateway keeps of each computer.
fn kept(rig: &Rig) -> BTreeMap<NodeId, usize> {
    rig.world.resource::<GatewaySessions>().early.how_many()
}

/// The gate's first part. Each case says which rows of the player come in which tick of the gateway; the word comes last
/// in the last of these ticks. Required: the client hears the word that opens the picture and then each of the rows, in
/// the order of their ticks; the gateway reads the first of them as the player's arrival; and the row of the next tick
/// goes its ordinary way.
///
/// PREDICTED before the cure: FAILS on each case (the client got no row that came before the word). RUN: so.
#[test]
fn g_first_row_a_row_that_comes_before_its_word_reaches_the_client_behind_it() {
    let cases: [&[&[u64]]; 4] = [
        &[&[60]],
        &[&[60], &[]],
        &[&[60], &[61], &[62]],
        &[&[61], &[60, 62]],
    ];
    let mut wrong = Vec::new();
    for case in cases {
        let (mut rig, session) = on_the_way();
        let mut sent = Vec::new();
        for (at, rows) in case.iter().enumerate() {
            let mut words: Vec<Inbound> = rows.iter().map(|tick| own(*tick)).collect();
            let is_last = at + 1 == case.len();
            words.extend(is_last.then(|| subscription_ready(DEST, session)));
            sent = rig.tick(words);
        }
        let mut ticks = case.concat();
        ticks.sort_unstable();
        let all: Vec<_> = ticks.iter().map(|at| (SubId(1), *at, PLAYER)).collect();
        let player = &rig.world.resource::<GatewaySessions>().by_session[&session];
        let arrived = player.arrived;
        let opened = sent.iter().position(|(to, class, bytes)| {
            let is_control = (*to == CLIENT) & (*class == MsgClass::Control);
            is_control
                && matches!(
                    postcard::from_bytes(bytes),
                    Ok(ServerControlMsg::SubscriptionOpened { .. })
                )
        });
        let first = sent
            .iter()
            .position(|(to, class, _)| (*to == CLIENT) & (*class == MsgClass::Snapshot));
        let next = rig.tick(vec![own(63)]);
        let is_right = (given_to(CLIENT, &sent) == all)
            & (arrived == Some((RealmId::System(8), UniverseTick(60))))
            & (opened < first)
            & (given_to(CLIENT, &next) == [(SubId(1), 63, PLAYER)]);
        if !is_right {
            wrong.push((case, given_to(CLIENT, &sent), arrived, opened, first));
        }
    }
    assert_eq!(wrong, []);
}

/// The gate's second part: the client gets behind the word what it would have got if the word had come first, and nothing
/// else. Each case says what comes tick by tick before the word, and what the client gets.
#[test]
fn g_first_row_the_client_gets_what_is_for_it_and_nothing_older_than_its_player() {
    type Case = (&'static str, Vec<Vec<Inbound>>, Vec<(u64, EntityId)>);
    let hold = window_tuning(&config()).hold_ttl_ticks;
    let cases = |session: SessionId| -> Vec<Case> {
        let named = |at: u64, whom: SessionId| row(PLAYER, ITS_FENCE, at, Some(vec![whom]));
        let older_fence = row(PLAYER, Fence(4), 60, None);
        let others_first = vec![
            vec![other(58)],
            vec![other(59)],
            vec![other(60), own(60)],
            vec![other(61)],
        ];
        let from_there = vec![(60, OTHER), (60, PLAYER), (61, OTHER)];
        let (last, past) = (60 + hold - 1, 60 + hold);
        vec![
            (
                "it names the player",
                vec![vec![named(60, session)]],
                vec![(60, PLAYER)],
            ),
            (
                "it names another one",
                vec![vec![named(60, STRANGER)]],
                vec![],
            ),
            (
                "an older fence of the realm",
                vec![vec![older_fence]],
                vec![],
            ),
            ("others stand there before", others_first, from_there),
            ("no row of the player came", vec![vec![other(60)]], vec![]),
            (
                "inside one hold",
                vec![vec![own(60)], vec![own(last)]],
                vec![(60, PLAYER), (last, PLAYER)],
            ),
            (
                "behind one hold",
                vec![vec![own(60)], vec![own(past)]],
                vec![(past, PLAYER)],
            ),
        ]
    };
    let mut wrong = Vec::new();
    for n in 0..cases(STRANGER).len() {
        let (mut rig, session) = on_the_way();
        let (name, before, gets) = cases(session).swap_remove(n);
        for words in before {
            assert_eq!(
                given_to(CLIENT, &rig.tick(words)),
                [],
                "{name}: before the word"
            );
        }
        let sent = rig.tick(vec![subscription_ready(DEST, session)]);
        let gets: Vec<_> = gets.iter().map(|(at, who)| (SubId(1), *at, *who)).collect();
        if given_to(CLIENT, &sent) != gets {
            wrong.push((name, given_to(CLIENT, &sent), gets));
        }
    }
    assert_eq!(wrong, []);
}

/// The gate's third part: rows are kept only while somebody comes to their computer, and for one hold of its ticks. Two
/// players come: the word about the first one leaves the rows for the second.
#[test]
fn g_first_row_rows_are_kept_while_somebody_comes() {
    let mut rig = Rig::new();
    let (first, _) = rig.login();
    let second = second_login(&mut rig, NodeId(101));
    let _ = rig.tick(vec![own(58)]);
    assert_eq!(kept(&rig), BTreeMap::new(), "nobody comes there");
    let _ = cross_to(&mut rig, first, XFER, DEST);
    let _ = cross_to(&mut rig, second, XFER2, DEST);
    let their_own = row(EntityId(78), ITS_FENCE, 61, Some(vec![second]));
    let _ = rig.tick(vec![own(60), their_own]);
    assert_eq!(kept(&rig), BTreeMap::from([(DEST, 2)]));
    let sent = rig.tick(vec![subscription_ready(DEST, first)]);
    assert_eq!(given_to(CLIENT, &sent), [(SubId(1), 60, PLAYER)]);
    assert_eq!(
        kept(&rig),
        BTreeMap::from([(DEST, 2)]),
        "the second one comes"
    );
    let there = ShardToGateway::SubscriptionReady {
        session: second,
        entity: EntityId(78),
        frame: THERE,
        realm_fence: ITS_FENCE,
    };
    let sent = rig.tick(vec![wire(DEST, MsgClass::Control, &there)]);
    let theirs = given_to(NodeId(101), &sent);
    assert_eq!(theirs, [(SubId(1), 61, EntityId(78))]);
    assert_eq!(given_to(CLIENT, &sent), []);
    assert_eq!(kept(&rig), BTreeMap::new(), "both are there");
    // A hand-over that is taken back before its commit leaves nothing.
    let mut rig = Rig::new();
    let (session, _) = rig.login();
    let _ = rig.tick(vec![prepare_named(session, XFER, DEST)]);
    let _ = rig.tick(vec![other(60)]);
    assert_eq!(kept(&rig), BTreeMap::from([(DEST, 1)]));
    let transfer = XFER;
    let abort = TransferControl::AbortTransfer { transfer, session };
    let _ = rig.tick(vec![saga_cmd(abort)]);
    assert_eq!(kept(&rig), BTreeMap::new(), "the hand-over was taken back");
}

/// The gate's fourth part: a session that pauses gets no row, as in each tick of its pause; the picture that the word
/// opened is there when it plays again.
#[test]
fn g_first_row_a_session_that_pauses_gets_no_row() {
    let (mut rig, session) = on_the_way();
    let _ = rig.tick(vec![own(60)]);
    let is_now = |rig: &mut Rig, phase: SessionPhase| {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let held = sessions.by_session.get_mut(&session);
        held.expect("the session").phase = phase;
    };
    is_now(&mut rig, SessionPhase::SelfFenced { entity: PLAYER });
    let sent = rig.tick(vec![subscription_ready(DEST, session)]);
    assert_eq!(given_to(CLIENT, &sent), []);
    is_now(&mut rig, SessionPhase::Active { entity: PLAYER });
    let sent = rig.tick(vec![own(62)]);
    assert_eq!(given_to(CLIENT, &sent), [(SubId(1), 62, PLAYER)]);
}
