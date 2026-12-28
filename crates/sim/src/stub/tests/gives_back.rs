//! ★ F8-16c, RULE B-16 (ruling PH83; the step 1 plan's §3.125; D-PHYS-1 (dddddddddddddd) and (eeeeeeeeeeeeee)): WHO LOGS OUT
//! GIVES THEIR RECORD BACK. G-LATE-GRANT 1 to 4, 12 and 13 (a login that ends before the directory's answer; 5 to 11 are cells of
//! the crossing matrix) and G-RELEASED-LEAVE 1 and 2 (a log-out in a realm that another computer took), at one shard on two shard
//! kinds (HR4), with the orchestrator's own book of records behind a line. Each prediction was written before its run.
//!
//! **Example.** A player logs in to the home planet, sees the wrong name on the screen and closes the window at once. The planet's
//! computer has asked the directory for the player's record, and the answer is on its way. The computer waits for that answer and
//! gives the record back. Before, it forgot the player at once, and the directory named the planet's computer as the player's for
//! good.

use super::*;
use crate::directory::{DirectoryCore, DirectoryTuning};
use std::collections::VecDeque;

/// Another computer.
const ELSEWHERE: NodeId = NodeId(77);
/// The retry interval of the gates' shard, and its recheck of its realm's head (ticks).
const RETRY: u64 = 10;
/// How long the gates' realm goes on with no word of its lease (ticks), where a gate arms it.
const GRACE: u64 = 15;
/// The fence of the first record that the directory makes in a gate: an earlier player logged out at the fence before it.
const FIRST: Fence = Fence(4);
/// The account of a login whose session id came again.
const LATER: AccountId = AccountId(6);
/// A player who stands in the realm all the time, so that a word that somebody's figure left has a gateway to go to.
const BYSTANDER: SessionId = SessionId(0xBB);

/// ★ THE ORCHESTRATOR'S BOOK OF RECORDS BEHIND A LINE that keeps the order of its words: an ask comes `way` ticks after it left,
/// and its answer takes as long back. Where the line is out, the words wait at both ends and come at the heal.
struct Desk {
    book: DirectoryCore,
    way: u64,
    is_out: bool,
    /// How many of the next asks for a player's record never come.
    loses: usize,
    asks: VecDeque<(u64, DirectoryOp)>,
    answers: VecDeque<(u64, DirectoryReply)>,
}

impl Desk {
    fn new(way: u64) -> Desk {
        let mut book = DirectoryCore::new(DirectoryTuning::default());
        let shard = AuthorityRef::Shard(SHARD);
        let start = UniverseTick(100);
        let _ = book.grant(DirectoryKey::Realm(OWN_REALM), shard, Fence(1), start);
        let earlier = (DirectoryKey::Entity(player(8)), Fence(FIRST.0 - 1));
        let _ = book.grant(earlier.0, shard, earlier.1, start);
        let _ = book.revoke(earlier.0, earlier.1);
        Desk {
            book,
            way,
            is_out: false,
            loses: 0,
            asks: VecDeque::new(),
            answers: VecDeque::new(),
        }
    }

    /// The shard's words of the tick `now`.
    fn hears(&mut self, now: u64, asks: impl Iterator<Item = DirectoryOp>) {
        for op in asks {
            let is_a_players = matches!(
                op,
                DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Entity(_),
                    ..
                }
            );
            if is_a_players & (self.loses > 0) {
                self.loses -= 1;
                continue;
            }
            self.asks.push_back((now + self.way, op));
        }
    }

    /// What comes to the shard in the tick `now`.
    fn says(&mut self, now: u64) -> Vec<Inbound> {
        if self.is_out {
            return Vec::new();
        }
        while let Some((_, op)) = self.asks.pop_front_if(|(at, _)| *at <= now) {
            let tick = UniverseTick(100 + now);
            let key = match op {
                DirectoryOp::LeaseGrant { key, owner, fence } => {
                    let _ = self.book.grant(key, owner, fence, tick);
                    key
                }
                DirectoryOp::LeaseRevoke { key, fence } => {
                    let _ = self.book.revoke(key, fence);
                    key
                }
                DirectoryOp::HeadRead { key } => key,
                _ => continue,
            };
            let record = self.book.head(key);
            self.answers
                .push_back((now + self.way, DirectoryReply::Head { key, record }));
        }
        let mut words = Vec::new();
        while let Some((_, reply)) = self.answers.pop_front_if(|(at, _)| *at <= now) {
            let flow = InterShardFlow::DirectoryReply(reply);
            words.push(wire_msg(ORCH, MsgClass::Saga, &flow));
        }
        words
    }
}

/// What is left of a player who logged out, and what the shard said of them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Left {
    /// The directory's record of the player.
    record: Option<Fence>,
    /// Whether the shard holds a copy of the player, and whether the session still waits for the directory there.
    here: (bool, bool),
    /// Whether the shard ever simulated the player.
    lived: bool,
    /// How many words to the gateway named the player as logged in, and how many said that the session is over.
    told: (usize, usize),
    /// How many words told somebody that the player's figure left.
    figure_left: usize,
}

/// Nothing is left of a player who never lived here.
const NOTHING: Left = Left {
    record: None,
    here: (false, false),
    lived: false,
    told: (0, 1),
    figure_left: 0,
};

/// A shard that holds its realm with one player in it, the directory behind its line, and all that the shard said.
struct Story {
    rig: Rig,
    desk: Desk,
    now: u64,
    lived: BTreeSet<EntityId>,
    asked: Vec<(u64, DirectoryOp)>,
    replies: Vec<(u64, ShardToGateway)>,
    figures_left: Vec<EntityId>,
}

impl Story {
    /// `grace`: how long the realm goes on with no word of its lease; 0 for ever.
    fn new(kind: NodeKind, way: u64, grace: u64) -> Story {
        let mut rig = Rig::with_config_and_kind(
            StubConfig {
                realm_recheck_interval: RETRY,
                self_fence_grace_ticks: grace,
                ..config()
            },
            kind,
        );
        rig.set_local_tick(0);
        rig.grant_realm();
        insert_owned_dot(&mut rig, BYSTANDER, player(9), DVec3::new(1.0, 0.0, 0.0));
        Story {
            rig,
            desk: Desk::new(way),
            now: 0,
            lived: BTreeSet::new(),
            asked: Vec::new(),
            replies: Vec::new(),
            figures_left: Vec::new(),
        }
    }

    /// The next tick, with the gateway's `words` behind the directory's.
    fn tick(&mut self, words: Vec<Inbound>) {
        self.now += 1;
        let now = self.now;
        let mut inbound = self.desk.says(now);
        inbound.extend(words);
        {
            let mut clock = self.rig.world.resource_mut::<ClockSample>();
            clock.local_tick = TickId(now);
            clock.universe_tick = UniverseTick(100 + now);
        }
        let sent = self.rig.tick(inbound);
        let asks: Vec<DirectoryOp> = to_orch(&sent)
            .into_iter()
            .filter_map(|flow| match flow {
                InterShardFlow::Directory(op) => Some(op),
                _ => None,
            })
            .collect();
        self.asked.extend(asks.iter().map(|op| (now, *op)));
        self.desk.hears(now, asks.into_iter());
        self.replies
            .extend(gw_replies(&sent).into_iter().map(|reply| (now, reply)));
        self.figures_left
            .extend(entity_removals(&sent).into_iter().map(|(_, who, _)| who));
        let dots = &self.rig.world.resource::<Dots>().0;
        self.lived.extend(
            dots.values()
                .filter(|dot| dot.authority.simulates())
                .map(|dot| dot.entity),
        );
    }

    /// Goes on to the tick `to`.
    fn goes_to(&mut self, to: u64) {
        while self.now < to {
            self.tick(Vec::new());
        }
    }

    /// The player for whom the shard asked first.
    fn the_player(&self) -> EntityId {
        self.asked
            .iter()
            .find_map(|(_, op)| match op {
                DirectoryOp::LeaseGrant {
                    key: DirectoryKey::Entity(who),
                    ..
                } => Some(*who),
                _ => None,
            })
            .expect("the login asked for its player's record")
    }

    /// The fences at which the shard gave the record of `who` back, each with its tick.
    fn given_back(&self, who: EntityId) -> Vec<(u64, Fence)> {
        self.asked
            .iter()
            .filter_map(|(at, op)| match op {
                DirectoryOp::LeaseRevoke { key, fence } => {
                    (*key == DirectoryKey::Entity(who)).then_some((*at, *fence))
                }
                _ => None,
            })
            .collect()
    }

    fn left_of(&self, who: EntityId) -> Left {
        let dots = self.rig.world.resource::<Dots>();
        let replies = || self.replies.iter().map(|(_, reply)| reply);
        Left {
            record: self
                .desk
                .book
                .head(DirectoryKey::Entity(who))
                .map(|record| record.fence),
            here: (
                dots.0.copies_of(who).next().is_some(),
                dots.is_in_wait_index(SESSION),
            ),
            lived: self.lived.contains(&who),
            told: (
                replies()
                    .filter(|reply| {
                        matches!(reply, ShardToGateway::SessionAttached { entity, .. } if *entity == who)
                    })
                    .count(),
                replies()
                    .filter(|reply| {
                        **reply == ShardToGateway::SessionDetached { session: SESSION }
                    })
                    .count(),
            ),
            figure_left: self.figures_left.iter().filter(|left| **left == who).count(),
        }
    }
}

/// The login of [`SESSION`] by `account`.
fn logs_in(account: AccountId) -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::AttachSession {
            session: SESSION,
            fence: Fence(1),
            account,
            spawn: None,
        },
    )
}

/// The log-out of [`SESSION`].
fn logs_out() -> Inbound {
    wire_msg(
        GATEWAY,
        MsgClass::Control,
        &GatewayToShard::DetachSession {
            session: SESSION,
            fence: Fence(1),
        },
    )
}

/// How a login ends before the directory's answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ends {
    /// The login and the log-out come in one tick, as behind a cut line from the gateway.
    InTheSameTick,
    /// The log-out comes one tick later.
    ATickLater,
    /// The session id comes again with another account one tick later (F8-11).
    ByAnotherAccount,
}

/// The line between the shard and the directory: (the ticks of one way, whether the login's first ask never comes).
const LINES: [(u64, bool); 3] = [(1, false), (15, false), (1, true)];

/// ★ G-LATE-GRANT 1 (written before its run): a login ends before the directory's answer comes ([`Ends`]), over a good line, over a
/// line with a round trip of 30 ticks, and where the login's first ask never came. Required, 100 ticks later: nothing is left of the
/// player ([`NOTHING`]): the directory keeps no record, the shard no copy and no entry of a session that waits; the player never
/// lived; nobody heard that they were there or that they left; the gateway heard once that the session is over. And each word that
/// gives the record back names its own fence ([`FIRST`]). Where another account took the session id, its next login gets a player of
/// its own.
///
/// PREDICTED on the text before: FAILS in each case, because no record is given back: it stands for good where the ask came. After
/// the rule: given back once over a good line (at tick 4, or at 14 where the first ask never came), and four times over the slow one
/// (at 32, 42, 52 and 62: the answer takes 30 ticks).
///
/// **Example.** A player clicks Play and closes the window in the same second. The orchestrator stands on another continent, so its
/// answer takes 1.5 s. The planet's computer keeps the player's name until then, gives the record back, and the directory is as
/// it was.
#[test]
fn g_late_grant_1_a_login_that_ended_before_its_answer_gives_the_record_back() {
    let mut left = Vec::new();
    let mut wrong = Vec::new();
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        for ends in [
            Ends::InTheSameTick,
            Ends::ATickLater,
            Ends::ByAnotherAccount,
        ] {
            for (way, loses) in LINES {
                let mut story = Story::new(kind, way, 0);
                story.desk.loses = usize::from(loses);
                let login = logs_in(AccountId(5));
                match ends {
                    Ends::InTheSameTick => story.tick(vec![login, logs_out()]),
                    Ends::ATickLater => {
                        story.tick(vec![login]);
                        story.tick(vec![logs_out()]);
                    }
                    Ends::ByAnotherAccount => {
                        story.tick(vec![login]);
                        story.tick(vec![logs_in(LATER)]);
                    }
                }
                story.goes_to(100);
                let who = story.the_player();
                let what = story.left_of(who);
                let back = story.given_back(who);
                println!(
                    "reading: {name}, {ends:?}, way {way}, loses {loses}: {what:?}, back {back:?}"
                );
                let expected: &[(u64, Fence)] = match (way, loses) {
                    (1, false) => &[(4, FIRST)],
                    (1, true) => &[(14, FIRST)],
                    _ => &[(32, FIRST), (42, FIRST), (52, FIRST), (62, FIRST)],
                };
                if (what != NOTHING) | (back != expected) {
                    wrong.push((name, ends, way, loses));
                }
                left.push(what);
                if ends == Ends::ByAnotherAccount {
                    story.tick(vec![logs_in(LATER)]);
                    story.goes_to(140);
                    let next = story.rig.world.resource::<Dots>().0[&SESSION];
                    assert_eq!(
                        (next.account, next.authority.simulates(), next.entity != who),
                        (LATER, true, true),
                        "({name}, way {way}, loses {loses}) the next login of the other account gets its own player"
                    );
                }
            }
        }
    }
    assert!(wrong.is_empty(), "something is left in {wrong:?}: {left:?}");
}

/// ★ G-LATE-GRANT 2 (a guard; written before its run): an input slot before its adopt goes in the tick of the log-out, with one word
/// to the gateway; the shard gives no record back, because the record belongs to the hand-over, and the orchestrator ends that one
/// (F6-2). PREDICTED: PASSES before the rule and after it.
///
/// **Example.** A player who walks from the galaxy into System 7 logs out in the middle of the hand-over. System 7's computer forgets
/// the slot, and the orchestrator ends the hand-over and the record.
#[test]
fn g_late_grant_2_an_input_slot_before_its_adopt_goes_with_its_session() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = Story::new(kind, 15, 0);
        let key = DirectoryKey::Entity(SUBJECT);
        let shard = AuthorityRef::Shard(SHARD);
        let _ = story
            .desk
            .book
            .grant(key, shard, Fence(5), UniverseTick(100));
        story.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
        story.tick(vec![logs_out()]);
        let at_once = story.left_of(SUBJECT);
        story.goes_to(100);
        assert_eq!(
            (
                at_once.here.0,
                story.left_of(SUBJECT),
                story.given_back(SUBJECT)
            ),
            (
                false,
                Left {
                    record: Some(Fence(5)),
                    ..NOTHING
                },
                vec![]
            ),
            "({name}) the slot goes at once, and the hand-over's record stays"
        );
    }
}

/// ★ G-LATE-GRANT 3 (written before its run): a login ends while the shard's line to the orchestrator is out. The directory made the
/// record, its answer waits at the line's end, and the realm pauses. The line heals, and the realm is this shard's still. Required 60
/// ticks behind the heal: nothing is left ([`NOTHING`]), and the record is given back once, at its own fence.
///
/// PREDICTED on the text before: FAILS (the record stands). After the rule: given back at tick 42 (the heal at 40, the realm's own
/// head at 41).
///
/// **Example.** The orchestrator's cable breaks just behind a login, and the player gives up. Two seconds later the cable is whole,
/// and the planet's computer gives the player's record back.
#[test]
fn g_late_grant_3_a_login_that_ended_in_a_pause_gives_the_record_back_behind_it() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = a_login_that_the_line_cut_off(kind);
        story.tick(vec![logs_out()]);
        story.goes_to(HEALS - 1);
        story.desk.is_out = false;
        story.goes_to(HEALS + 60);
        let who = story.the_player();
        println!("reading: {name}: {:?}", story.given_back(who));
        assert_eq!(
            (story.left_of(who), story.given_back(who)),
            (NOTHING, vec![(HEALS + 2, FIRST)]),
            "({name})"
        );
    }
}

/// The tick in which the line heals.
const HEALS: u64 = 40;

/// A login whose line breaks behind its ask: the directory made its record, and the answer waits at the line's end. The story stands
/// at tick 4, with the line out.
fn a_login_that_the_line_cut_off(kind: NodeKind) -> Story {
    let mut story = Story::new(kind, 1, GRACE);
    story.tick(vec![logs_in(AccountId(5))]);
    story.tick(Vec::new());
    story.desk.is_out = true;
    story.goes_to(4);
    let who = story.the_player();
    let record = story.desk.book.head(DirectoryKey::Entity(who));
    assert_eq!(
        record.map(|record| record.fence),
        Some(FIRST),
        "the fixture: the directory made the record"
    );
    story
}

/// ★ G-LATE-GRANT 4 (a guard; written before its run): the directory's answer to a login that ended names another computer. Then
/// nothing here is to be given back: the copy goes at that answer, the shard gives nothing back, and the other computer's record
/// stands. PREDICTED: PASSES before the rule (the copy went at the log-out) and after it.
///
/// **Example.** A saved player is given to the galaxy's computer while the planet's computer still asks for them. The planet's
/// computer hears whose the player is, and forgets the login.
#[test]
fn g_late_grant_4_an_answer_that_names_another_computer_ends_the_login() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = Story::new(kind, 15, 0);
        story.tick(vec![logs_in(AccountId(5))]);
        let who = story.the_player();
        let elsewhere = AuthorityRef::Shard(ELSEWHERE);
        let key = DirectoryKey::Entity(who);
        let _ = story
            .desk
            .book
            .grant(key, elsewhere, Fence(9), UniverseTick(100));
        story.tick(vec![logs_out()]);
        story.goes_to(31);
        let at_the_answer = story.left_of(who);
        story.goes_to(100);
        let expected = Left {
            record: Some(Fence(9)),
            ..NOTHING
        };
        assert_eq!(
            (
                at_the_answer.here.0,
                story.left_of(who),
                story.given_back(who)
            ),
            (false, expected, vec![]),
            "({name})"
        );
    }
}

/// ★ G-LATE-GRANT 12 (written before its run): the record moved on while the shard gave it back: the directory names this shard at a
/// newer fence, so it refuses the fence that the shard heard first. Required: the refusal tells the newer fence, the record goes at
/// that one, and nothing is left ([`NOTHING`]). PREDICTED: given back at tick 4 at the first fence and at tick 7 at the newer one.
///
/// **Example.** A player logs out of the home planet in the first moment of their login. The orchestrator gives the planet's
/// computer the player's record a second time, at a newer fence. The computer hears that and gives the newer record back too.
#[test]
fn g_late_grant_12_a_give_back_that_is_refused_hears_the_records_newer_fence() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = Story::new(kind, 1, 0);
        story.tick(vec![logs_in(AccountId(5))]);
        story.tick(vec![logs_out()]);
        story.goes_to(3);
        let who = story.the_player();
        let key = DirectoryKey::Entity(who);
        let newer = Fence(FIRST.0 + 2);
        let _ = story
            .desk
            .book
            .grant(key, AuthorityRef::Shard(SHARD), newer, UniverseTick(103));
        story.goes_to(60);
        assert_eq!(
            (story.left_of(who), story.given_back(who)),
            (NOTHING, vec![(4, FIRST), (7, newer)]),
            "({name})"
        );
    }
}

/// ★ G-LATE-GRANT 13 (a guard; written before its run): the log-out's word comes again in each of the next five ticks. The copy departs
/// once: over a line with a round trip of 30 ticks the record is given back at the retry interval, not once for each word. PREDICTED:
/// at the ticks 41, 51, 61 and 71, for a player who lived here from tick 31 on.
///
/// **Example.** The gateway says a login again until it is answered. The login of another account that got the same session id comes
/// five times while the first player's record is on its way back; the orchestrator hears one ask each half second.
#[test]
fn g_late_grant_13_a_log_out_that_is_said_again_gives_the_record_back_at_the_same_turns() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = Story::new(kind, 15, 0);
        story.tick(vec![logs_in(AccountId(5))]);
        story.goes_to(39);
        for _ in 0..6 {
            story.tick(vec![logs_out()]);
        }
        story.goes_to(120);
        let who = story.the_player();
        let expected = Left {
            lived: true,
            told: (1, 1),
            figure_left: 1,
            ..NOTHING
        };
        assert_eq!(
            (story.left_of(who), story.given_back(who)),
            (
                expected,
                vec![(41, FIRST), (51, FIRST), (61, FIRST), (71, FIRST)]
            ),
            "({name})"
        );
    }
}

/// Who logs out of a realm that another computer took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Leaves {
    /// A login that ended in the pause, before its answer.
    ALoginInThePause,
    /// A login that logs out behind the release; its answer came in the pause, and a realm with no lease does not read it.
    ALoginBehindIt,
    /// A player who lived in the realm.
    WhoLived,
}

/// ★ G-RELEASED-LEAVE 1 (written before its run; D-PHYS-1 (eeeeeeeeeeeeee)): the line of the shard is out, its realm pauses, and
/// another computer takes the realm. The line heals, and the shard reads that. Then somebody logs out ([`Leaves`]). Required: nothing
/// is left of them: no record, no copy, no session that waits, and the gateway heard once that the session is over; the record is given
/// back once, in the tick behind the first in which the shard can.
///
/// PREDICTED on the text before: FAILS in each case: a login's copy goes and its record stands; the copy of a player who lived stays,
/// and so does the record, because the shard asks the directory nothing for a player while its realm is paused.
///
/// **Example.** The spare computer took System 7 over while the old one was cut off. A player whose picture stands still closes the
/// window. The old computer gives the player's record back. Before, the directory named the old computer as the player's for as long
/// as it ran.
#[test]
fn g_released_leave_1_who_logs_out_of_a_realm_that_another_computer_took_is_gone() {
    let mut wrong = Vec::new();
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        for leaves in [
            Leaves::ALoginInThePause,
            Leaves::ALoginBehindIt,
            Leaves::WhoLived,
        ] {
            let mut story = match leaves {
                Leaves::WhoLived => {
                    let mut story = Story::new(kind, 1, GRACE);
                    story.tick(vec![logs_in(AccountId(5))]);
                    story.goes_to(4);
                    story.desk.is_out = true;
                    story
                }
                _ => a_login_that_the_line_cut_off(kind),
            };
            let who = story.the_player();
            if leaves == Leaves::ALoginInThePause {
                story.tick(vec![logs_out()]);
            }
            story.goes_to(HEALS - 1);
            another_computer_takes_the_realm(&mut story);
            story.goes_to(HEALS + 20);
            if leaves != Leaves::ALoginInThePause {
                story.tick(vec![logs_out()]);
            }
            story.goes_to(HEALS + 60);
            let what = story.left_of(who);
            let back = story.given_back(who);
            println!("reading: {name}, {leaves:?}: {what:?}, back {back:?}");
            let lived = leaves == Leaves::WhoLived;
            let expected = Left {
                lived,
                told: (usize::from(lived), 1),
                ..NOTHING
            };
            let at = match leaves {
                Leaves::ALoginInThePause => HEALS + 2,
                Leaves::WhoLived => HEALS + 22,
                // Its answer came while nobody here listened, so it asks at its next turn (tick 62) and hears again.
                Leaves::ALoginBehindIt => HEALS + 25,
            };
            if (what != expected) | (back != [(at, FIRST)]) {
                wrong.push((name, leaves, what, back));
            }
        }
    }
    assert!(wrong.is_empty(), "something is left: {wrong:#?}");
}

/// Another computer takes the realm at a newer fence, and the line heals.
fn another_computer_takes_the_realm(story: &mut Story) {
    let elsewhere = AuthorityRef::Shard(ELSEWHERE);
    let key = DirectoryKey::Realm(OWN_REALM);
    let _ = story
        .desk
        .book
        .grant(key, elsewhere, Fence(9), UniverseTick(100));
    story.desk.is_out = false;
}

/// ★ G-RELEASED-LEAVE 2 (a guard; written before its run): a login that did not end, in a realm that another computer took, asks the
/// directory for nothing, and it is still in the index of the sessions that wait. PREDICTED: PASSES before the rule and after it.
///
/// **Example.** The spare computer took System 7 over. A login that waits at the old computer does not ask for a player there:
/// the old computer has no realm to put them into.
#[test]
fn g_released_leave_2_a_login_that_goes_on_asks_nothing_in_a_realm_that_another_computer_took() {
    for (name, kind) in [("system", system_kind()), ("planet", planet_kind())] {
        let mut story = a_login_that_the_line_cut_off(kind);
        let who = story.the_player();
        story.goes_to(HEALS - 1);
        another_computer_takes_the_realm(&mut story);
        let before = story.asked.len();
        story.goes_to(HEALS + 60);
        let about = |op: &DirectoryOp| match op {
            DirectoryOp::LeaseGrant { key, .. }
            | DirectoryOp::LeaseRevoke { key, .. }
            | DirectoryOp::HeadRead { key } => *key == DirectoryKey::Entity(who),
            _ => false,
        };
        let asked = story.asked[before..]
            .iter()
            .filter(|(_, op)| about(op))
            .count();
        assert_eq!(
            (asked, story.left_of(who)),
            (
                0,
                Left {
                    record: Some(FIRST),
                    here: (true, true),
                    lived: false,
                    told: (0, 0),
                    figure_left: 0,
                }
            ),
            "({name})"
        );
    }
}
