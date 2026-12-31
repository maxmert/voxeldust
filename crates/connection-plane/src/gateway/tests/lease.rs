//! ★ G-LEASE-AGES AT THE GATEWAY (the physics track's F8-16b, ruling PH83; the step 1 plan's §3.124 part A2, rule 8; FOUND by
//! a reader, and written before the cure): the lease of a player's session ages by the time that passed, and not by the
//! ticks that the gateway took.
//!
//! **Example.** The gateway's computer hangs for four seconds. Three seconds are the longest time for which it may act on a
//! lease that nobody confirmed. In its first tick behind the hang it asks the orchestrator for each of its players at once,
//! and a tenth of a second later all of them play on.

use super::*;

/// One tick of the gateway at its tick `at`, the first one behind a hang: `passed` periods passed since the last one.
fn behind_a_hang(
    rig: &mut Rig,
    at: u64,
    passed: u64,
    inbound: Vec<Inbound>,
) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let mut clock = rig.world.resource_mut::<ClockSample>();
    (clock.local_tick, clock.passed) = (TickId(at), passed);
    clock.hung += passed - 1;
    let sent = rig.tick(inbound);
    rig.world.resource_mut::<ClockSample>().passed = 1;
    sent
}

/// How many of the gateway's sessions play.
fn playing(rig: &Rig) -> usize {
    let sessions = rig.world.resource::<GatewaySessions>();
    let phases = sessions.by_session.values().map(|session| &session.phase);
    phases
        .filter(|phase| matches!(phase, SessionPhase::Active { .. }))
        .count()
}

/// ★ G-LEASE-AGES. Two players are logged in, their leases confirmed at the gateway's tick 1, and the gateway holds a lease
/// that nobody confirms for five ticks. Its computer hangs, and its first tick behind the hang is its tick 3. In some of the
/// stories the directory's answer for both waited in the line through the hang. Required:
/// 1. A hang after which the lease is five ticks old: both play on. (Both are asked for in that tick, because each of these hangs covers a beat
///    of the gateway's own time. ★ RESTATED by F8-17b, rule (m): a beat was a number of its ticks, and nobody was asked for.)
/// 2. A longer one: neither plays in that tick, and the gateway asks for both of them in that same tick (its line was not
///    cut, so it does not send one read as a probe).
/// 3. An answer that waited in the line is as old as the hang: nobody knows when it came.
/// 4. The next answers give both back, and the stick of the first one goes to the shard again.
///
/// PREDICTED on the text before: FAILS at 2 and 3: the lease ages by one tick, so both play on, and nobody is asked for.
/// (★ CORRECTED after a control showed no red gate: a recheck comes before the hang. It takes the note that the logins'
/// answers left behind, and with that note the gateway asks for everybody in any case.)
#[test]
fn g_lease_ages_a_gateway_that_hung_asks_for_each_of_its_players_at_once() {
    let mut read = Vec::new();
    for (passed, answered) in [(4, false), (5, false), (6, true), (7, true), (200, true)] {
        let mut rig = Rig::new();
        rig.world.insert_resource(self_fence_config());
        let (first, _) = rig.login();
        let second = attached_login(&mut rig, CLIENT2, EntityId(78));
        let heads = || [first, second].map(|sid| wire(ORCH, MsgClass::Saga, &granted_head(sid)));
        set_tick(&mut rig, 2);
        let _ = rig.tick(vec![]);
        let waited = answered.then(heads).into_iter().flatten().collect();
        let sent = behind_a_hang(&mut rig, 3, passed, waited);
        let (then, asked) = (playing(&rig), session_head_reads(&sent).len());
        let _ = rig.tick(heads().into());
        let sent = rig.tick(vec![client_input(1)]);
        let back = (playing(&rig), input_routed(&sent, first, 1));
        read.push(((passed, answered), then, asked, back));
    }
    let lives = |story| (story, 2, 2, (2, true));
    let asks = |story| (story, 0, 2, (2, true));
    assert_eq!(
        read,
        vec![
            lives((4, false)),
            asks((5, false)),
            lives((6, true)),
            asks((7, true)),
            asks((200, true)),
        ],
        "((the periods that passed, an answer waited), who plays then, the sessions asked for, (who plays behind the \
         answers, the stick goes on))"
    );
}

/// ★ G-LEASE-AGES, A LOGIN (ADDED after a control showed no red gate): a player logs in, and the word of the planet's computer
/// that it holds the player waits in the gateway's line through the hang. The login is as old as the hang. Required: behind
/// one of six periods the player plays; behind a longer one the gateway asks for the player in
/// that same tick, and the player plays at the answer. (★ RESTATED by F8-17b, rule (m): each of these hangs covers a beat of the gateway's own
/// time, so the player is asked for behind the short one too.)
///
/// PREDICTED: PASSES; with the login counted from the tick that reads its word: FAILS behind the longer ones.
///
/// **Example.** A player logs in while the gateway writes a big file for four seconds. The orchestrator may have given up on
/// this gateway in them, so the gateway asks once before it sends the player's stick to the planet.
#[test]
fn g_lease_ages_a_login_is_as_old_as_the_hang_that_its_answer_waited_through() {
    let read = [6, 7, 200].map(|passed| {
        let mut rig = Rig::new();
        rig.world.insert_resource(self_fence_config());
        let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
        let session = session_of(&rig, CLIENT);
        let head = wire(ORCH, MsgClass::Saga, &granted_head(session));
        let _ = rig.tick(vec![head.clone()]);
        let attached = ShardToGateway::SessionAttached {
            session,
            entity: EntityId(77),
            frame: FrameRef::SystemSpace { system_seed: 7 },
            realm_fence: Fence(1),
        };
        let said = vec![wire(SHARD, MsgClass::Control, &attached)];
        let sent = behind_a_hang(&mut rig, 3, passed, said);
        let (then, asked) = (playing(&rig), session_head_reads(&sent).len());
        let _ = rig.tick(vec![head]);
        (then, asked, playing(&rig))
    });
    assert_eq!(
        read,
        [(1, 1, 1), (0, 1, 1), (0, 1, 1)],
        "(who plays then, the sessions asked for, who plays behind the answer), by the length of the hang"
    );
}

/// ★ G-LEASE-AGES, A CUT LINE (F8-3's probe; ADDED after a control showed no red gate): two players are logged in, and then the
/// orchestrator answers nothing. Required: up to their lapse the gateway reads both heads at each recheck; from there on it
/// reads one of them at each recheck, and in the tick of the lapse itself, which is no recheck, none.
///
/// **Example.** The cable to the orchestrator is cut with 1 000 players logged in. The line that comes back carries some
/// reads, and not 1 000 more in the tick in which they all lapsed.
#[test]
fn g_lease_ages_behind_a_cut_line_the_gateway_asks_for_one_of_its_players() {
    let mut rig = Rig::new();
    rig.world.insert_resource(self_fence_config());
    let _ = rig.login();
    let _ = attached_login(&mut rig, CLIENT2, EntityId(78));
    let asked: Vec<_> = (2..=10)
        .map(|at| {
            set_tick(&mut rig, at);
            let sent = rig.tick(vec![]);
            (at, playing(&rig), session_head_reads(&sent).len())
        })
        .collect();
    let must = [
        (2, 2, 2),
        (3, 2, 0),
        (4, 2, 2),
        (5, 2, 0),
        (6, 2, 2),
        (7, 0, 0),
        (8, 0, 1),
        (9, 0, 0),
        (10, 0, 1),
    ];
    assert_eq!(asked, must, "(the tick, who plays, the heads read)");
}

/// The three waits of a login behind its welcome, each with the computer that it asked for its player.
type Waits = [(&'static str, fn() -> (Rig, SessionId), Option<NodeId>); 3];

/// A login that waits for its realm to start; for the answer of its realm's computer; for the answer of the one login shard of
/// a cluster with a static forest.
const WAITS: Waits = [
    (
        "its realm starts",
        || {
            let mut rig = dynamic_rig();
            let (session, _) = dynamic_login(&mut rig, CLIENT);
            (rig, session)
        },
        None,
    ),
    (
        "its realm's computer answers",
        || {
            let mut rig = dynamic_rig();
            let (session, _) = dynamic_login(&mut rig, CLIENT);
            let runs = realm_head(home_realm(), Some(HOME));
            let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &runs)]);
            (rig, session)
        },
        Some(HOME),
    ),
    (
        "the login shard answers",
        || {
            let mut rig = Rig::new();
            let _ = rig.tick(vec![wire(CLIENT, MsgClass::Control, &hello_msg())]);
            let session = session_of(&rig, CLIENT);
            let _ = rig.tick(vec![wire(ORCH, MsgClass::Saga, &granted_head(session))]);
            (rig, session)
        },
        Some(SHARD),
    ),
];

/// ★ G-WAITING-LOGIN (the physics track's F8-16c, rule B-12; ruling PH83; the step 1 plan's §3.125; found by the sweep of random
/// faults with D-3's lease reaper on, hull seeds 0x1eed0002a and 0x1eed000c0; written before its code): A LOGIN THAT WAITS LEARNS
/// THAT ITS SESSION IS OVER. The directory's word about the session of a login that waits comes, as the answer to a refused
/// renewal: no record, another gateway's record, or its own. Required, in each of the three waits:
/// 1. with no record the client is told that its session is over, the login is gone with its place in the wait for the realm, and
///    the computer that was asked for the player is told;
/// 2. with another gateway's record the same, and no computer is told (the session there is that gateway's);
/// 3. with its own record the login waits on.
///
/// PREDICTED on the text before: FAILS at 1 and 2 in each wait: the login goes on. The player got in, and was closed at the next
/// recheck, half a second later.
///
/// **Example.** A player logs in, and their planet's computer needs ten seconds to start. In that time the gateway's cable is out for
/// eight, and the orchestrator takes the session back. At the heal the player's client hears it and logs in again. Before, the
/// player stood on their planet for half a second, and then the game was closed.
#[test]
fn g_waiting_login_learns_that_its_session_is_over() {
    let no_record = |session| {
        InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Session(session),
            record: None,
        })
    };
    let words: [(&str, &dyn Fn(SessionId) -> InterShardFlow); 3] = [
        ("no record", &no_record),
        ("another gateway's", &foreign_head),
        ("its own", &granted_head),
    ];
    let over = ServerControlMsg::Close {
        reason: "the session's lease ended".to_owned(),
    };
    let mut read = Vec::new();
    for (wait, login, _) in WAITS {
        for (word, head) in words {
            let (mut rig, session) = login();
            let sent = rig.tick(vec![wire(ORCH, MsgClass::Saga, &head(session))]);
            let is_told = decode_controls(&sent, CLIENT).contains(&over);
            let asked = [HOME, SHARD].into_iter();
            let detached: Vec<_> = asked.filter(|n| saw_detach(&sent, *n, session)).collect();
            let sessions = rig.world.resource::<GatewaySessions>();
            let waits_on = sessions.by_session.contains_key(&session);
            let waits = sessions.home_bootstraps.len();
            read.push((wait, word, is_told, waits_on, detached, waits));
        }
    }
    let must: Vec<_> = WAITS
        .into_iter()
        .flat_map(|(wait, _, asked)| {
            let waits = usize::from(asked != Some(SHARD));
            let told = asked.into_iter().collect();
            [
                (wait, "no record", true, false, told, 0),
                (wait, "another gateway's", true, false, vec![], 0),
                (wait, "its own", false, true, vec![], waits),
            ]
        })
        .collect();
    assert_eq!(
        read, must,
        "(what it waits for, the word, the client is told, the login is there, who is told, the realms waited for)"
    );
}

/// ★ G-WAITING-LOGIN, THE RENEWALS (rule B-12 (a)): each login that was welcomed renews its session at the renewals' beat, whatever
/// it waits for; one that waits for its session says its grant again, which is a renewal too.
///
/// PREDICTED on the text before: FAILS for the login shard of a static cluster: its login renews nothing, so its lease ends two
/// seconds behind the grant.
#[test]
fn g_waiting_login_renews_its_session() {
    let mut read = Vec::new();
    for (wait, login, _) in WAITS {
        let (mut rig, session) = login();
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.lease_renew_interval_ticks = 4;
        set_tick(&mut rig, 4);
        let renewed = renewed_sessions(&rig.tick(vec![]));
        read.push((wait, renewed == [session]));
    }
    let must = WAITS.map(|(wait, ..)| (wait, true)).to_vec();
    assert_eq!(read, must, "(what it waits for, it renews its session)");
}
