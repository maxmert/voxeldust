//! ★ A LEASE IS AS OLD AS ITS RECORD SAYS, AT ONE SHARD (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5; D-PHYS-1
//! (mmmmmm)): G-LATE-ANSWER and G-BEAT-ORDER on two shard kinds (HR4). Each prediction was written before its run.
//!
//! The directory's record of a realm says when the directory last heard the realm's computer renew the lease. The computer counts
//! the age of its lease from there, and never from the moment at which an answer came: an answer can wait in a line for longer than
//! a lease lives. An answer that is too old changes nothing, and the computer renews the lease and reads it again. A realm that
//! paused renews nothing, and it asks by a read: it hears nobody, so nothing of it may keep its lease alive.
//!
//! **Example.** The planet's cable breaks, and thirteen seconds later another computer runs the planet. The line toward the old
//! computer heals first and brings an answer from before the cut: "the planet is yours". The old computer reads that this is
//! fourteen seconds old, stays still and asks again. Before, two computers ran the planet for three seconds.

use super::*;
use crate::stub::pause::RealmPause;
use crate::stub::realm_head::CoHostedAuthority;

/// A lease lives for 40 ticks behind a renewal, the shard renews and reads at each tenth tick, and it goes on for 60 ticks with no
/// confirmation: the shipped lease times at 20 ticks a second.
const LIVES: u64 = 40;
const BEAT: u64 = 10;
const GRACE: u64 = 60;

/// The shard's realm.
const REALM: DirectoryKey = DirectoryKey::Realm(OWN_REALM);

/// The fence at which the directory gave the realm to this shard.
const HELD: Fence = Fence(3);

/// The universe is at the tick `1 000 + t` where this shard's own time is `t`.
const UNIVERSE_AT_0: u64 = 1_000;

/// A shard with the shipped lease times. The universe's word of each tick comes in that tick, but where a gate holds the words back.
struct Keeper {
    rig: Rig,
    /// The shard's own time: its last tick.
    now: u64,
    /// For how many ticks more no word of the universe's clock comes.
    unheard: u64,
}

impl Keeper {
    /// A shard of the kind `kind`, which renews its leases where `renews` says so. It took no tick yet.
    fn new(kind: NodeKind, renews: bool) -> Keeper {
        Keeper::with_times(kind, if renews { BEAT } else { 0 }, GRACE)
    }

    /// A shard that renews its leases at each `renew`-th tick (0: never) and goes on for `grace` ticks with no confirmation (0: for
    /// good). It took no tick yet.
    fn with_times(kind: NodeKind, renew: u64, grace: u64) -> Keeper {
        let times = StubConfig {
            realm_recheck_interval: BEAT,
            lease_renew_interval_ticks: renew,
            lease_ttl_ticks: LIVES,
            self_fence_grace_ticks: grace,
            max_self_fence_grace_ticks: 100,
            ..config()
        };
        Keeper {
            rig: Rig::with_config_and_kind(times, kind),
            now: 0,
            unheard: 0,
        }
    }

    /// A shard whose realm was granted to it at the fence [`HELD`] in its own tick 1.
    fn holding(kind: NodeKind) -> Keeper {
        let mut keeper = Keeper::new(kind, true);
        let _ = keeper.tick(vec![]);
        let _ = keeper.tick(vec![own_head(1, HELD)]);
        assert!(keeper.holds(), "the fixture: the shard holds its realm");
        keeper
    }

    /// The next tick with the words `inbound`: what the shard says to the directory about its realm.
    fn tick(&mut self, inbound: Vec<Inbound>) -> Vec<DirectoryOp> {
        self.tick_about(REALM, inbound)
    }

    /// The next tick with the words `inbound`, and behind it the clock's own part, as the follower does it (`vd_node::follower`):
    /// what the shard says to the directory about `key`.
    fn tick_about(&mut self, key: DirectoryKey, inbound: Vec<Inbound>) -> Vec<DirectoryOp> {
        self.now += 1;
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.local_tick = TickId(self.now);
        let sent = self.rig.tick(inbound);
        let word = (self.unheard == 0).then_some(UniverseTick(UNIVERSE_AT_0 + self.now));
        self.unheard = self.unheard.saturating_sub(1);
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.universe_tick = word.unwrap_or(clock.universe_tick);
        let mut leases = self.rig.world.resource_mut::<LeaseClock>();
        let known = word.map(|word| LeaseClock::known(TickId(self.now), word));
        *leases = known.unwrap_or_else(|| leases.clone());
        let said = |flow: &InterShardFlow| about(key, flow);
        to_orch(&sent).iter().filter_map(said).collect()
    }

    /// The first tick behind a hang of `periods` periods: what the shard says to the directory about its realm.
    fn behind_a_hang(&mut self, periods: u64) -> Vec<DirectoryOp> {
        self.now += periods - 1;
        self.rig.world.resource_mut::<ClockSample>().passed = periods;
        let said = self.tick(vec![]);
        self.rig.world.resource_mut::<ClockSample>().passed = 1;
        said
    }

    /// The ticks up to `t`, with no word.
    fn until(&mut self, t: u64) {
        while self.now < t {
            let _ = self.tick(vec![]);
        }
    }

    /// Whether the shard holds its realm.
    fn holds(&self) -> bool {
        self.rig.world.resource::<RealmAuthority>().0.is_some()
    }

    /// The first tick, with no word from here on, in which the shard holds its realm no more.
    fn holds_until(mut self) -> u64 {
        while self.holds() & (self.now < 1_000) {
            let _ = self.tick(vec![]);
        }
        self.now
    }

    /// (Whether the shard holds its realm, whether another computer has it as far as this one heard, how many heads were too old.)
    fn state(&self) -> (bool, bool, u64) {
        let pause = self.rig.world.resource::<RealmPause>();
        let stats = self.rig.world.resource::<StubStats>();
        (self.holds(), pause.is_released(), stats.realm_heads_too_old)
    }
}

/// What a flow says about `key`.
fn about(key: DirectoryKey, flow: &InterShardFlow) -> Option<DirectoryOp> {
    let InterShardFlow::Directory(op) = flow else {
        return None;
    };
    let renews = |fence: Fence| DirectoryOp::LeaseRenew { key, fence };
    let reads = DirectoryOp::HeadRead { key };
    let known = [renews(HELD), renews(Fence(9)), reads, ask_for(key)];
    known.into_iter().find(|known| known == op)
}

/// The realm's renewal at `fence`, the read of its head, and the ask for a first lease.
fn renew(fence: Fence) -> DirectoryOp {
    DirectoryOp::LeaseRenew { key: REALM, fence }
}

fn read() -> DirectoryOp {
    DirectoryOp::HeadRead { key: REALM }
}

fn ask() -> DirectoryOp {
    ask_for(REALM)
}

/// The ask for a first lease of `key`.
fn ask_for(key: DirectoryKey) -> DirectoryOp {
    DirectoryOp::LeaseGrant {
        key,
        owner: AuthorityRef::Shard(SHARD),
        fence: Fence::GENESIS.next(),
    }
}

/// The realm's head with the record of `node` at `fence`, which was renewed at the universe's tick `renewed`.
fn head_of(node: NodeId, renewed: u64, fence: Fence) -> Inbound {
    head_about(REALM, node, renewed, fence)
}

/// The head of `key`, by the same facts.
fn head_about(key: DirectoryKey, node: NodeId, renewed: u64, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key,
            record: Some(vd_wire::seams::directory::OwnerRecord {
                authority: AuthorityRef::Shard(node),
                fence,
                lease_expires: UniverseTick(renewed + LIVES),
                in_transfer: None,
            }),
        }),
    )
}

/// The realm's head that names this shard, renewed in the shard's own tick `renewed`.
fn own_head(renewed: u64, fence: Fence) -> Inbound {
    head_of(SHARD, UNIVERSE_AT_0 + renewed, fence)
}

/// The two shard kinds of each gate.
fn kinds() -> [(&'static str, NodeKind); 2] {
    [
        ("a star system", system_kind()),
        ("a planet", planet_kind()),
    ]
}

/// ★ G-LATE-ANSWER 1, A PAUSED REALM AND AN OLD ANSWER. The shard's lease was renewed in its tick 1, and nothing comes for 200
/// ticks, so the realm is paused. In the tick 204 two answers from before the cut come at once. Required, exact, on two
/// shard kinds: the realm stays paused, and both answers are counted; the next tick renews the lease at its fence and reads it
/// again, once, and the tick behind it says nothing; the answer to that read wakes the realm, and the realm goes on for the grace
/// behind the renewal of which that answer speaks.
///
/// **Example.** The module's own.
///
/// PREDICTED before the rule: FAILS: the old answer wakes the realm, for 60 ticks more.
#[test]
fn g_late_answer_1_an_old_answer_wakes_no_realm() {
    for (name, kind) in kinds() {
        let mut keeper = Keeper::holding(kind);
        keeper.until(203);
        assert_eq!(
            keeper.state(),
            (false, false, 0),
            "[{name}] the fixture: paused"
        );
        let _ = keeper.tick(vec![own_head(1, HELD), own_head(1, HELD)]);
        assert_eq!(
            (keeper.state(), keeper.tick(vec![]), keeper.tick(vec![])),
            ((false, false, 2), vec![renew(HELD), read()], vec![]),
            "[{name}] behind the old answers: the realm, the words of the next tick, and of the tick behind it"
        );
        let _ = keeper.tick(vec![own_head(205, HELD)]);
        assert_eq!(
            keeper.state(),
            (true, false, 2),
            "[{name}] the fresh answer"
        );
        assert_eq!(
            keeper.holds_until(),
            205 + GRACE + 1,
            "[{name}] the realm pauses"
        );
    }
}

/// ★ G-LATE-ANSWER 2, A REALM THAT IS HELD AND AN OLDER ANSWER. In the tick 101 an answer speaks of the renewal of the tick 100,
/// and in the tick 105 one speaks of the tick 70 (the line brought them in another order). Required, exact: the realm goes on for
/// the grace behind the tick 100; the older answer takes nothing back, and nobody asks anything because of it.
///
/// PREDICTED before the rule: FAILS: the realm goes on for the grace behind the tick 105, when the older answer came.
#[test]
fn g_late_answer_2_an_older_answer_takes_nothing_back() {
    for (name, kind) in kinds() {
        let mut keeper = Keeper::holding(kind);
        keeper.until(50);
        let _ = keeper.tick(vec![own_head(50, HELD)]);
        keeper.until(100);
        let _ = keeper.tick(vec![own_head(100, HELD)]);
        keeper.until(104);
        let _ = keeper.tick(vec![own_head(70, HELD)]);
        assert_eq!(keeper.tick(vec![]), vec![], "[{name}] the words behind it");
        assert_eq!(keeper.state(), (true, false, 0), "[{name}]");
        assert_eq!(
            keeper.holds_until(),
            100 + GRACE + 1,
            "[{name}] the realm pauses"
        );
    }
}

/// ★ G-LATE-ANSWER 3, A COMPUTER THAT STARTS AGAIN UNDER ITS OLD NUMBER (RESTATED: the lease clock of the causes knows where the
/// universe is at its fifth word, and before that no answer counts). The realm's record names it at the fence 9, and nobody has renewed
/// it since long before the start. The ask for a first lease refreshes a record at the first fence alone, so each answer to it is old.
/// Here the clock knows from behind the tick 3 on. Required, exact:
/// - two answers to the computer's last life come in its first two ticks, and one of them looks fresh. Neither gives the realm, and the
///   computer asks nothing in its first three ticks, because no answer could count;
/// - in its tick 4 it renews the lease at the record's own fence and reads it again, and the answer to that gives the realm, at the
///   fence 9;
/// - a computer that heard no such answer asks for its first lease in its tick 4.
///
/// **Example.** The planet's computer loses its power for a minute. It starts again, and it hears an answer to its last life: "the planet
/// is yours". Nobody can say how old that is. A quarter of a second later it knows, it asks, and one round trip later the planet lives.
///
/// PREDICTED before the rule: FAILS at the first tick: the computer asks at once.
#[test]
fn g_late_answer_3_a_computer_that_starts_again_renews_its_own_record() {
    let old = Fence(9);
    for (name, kind) in kinds() {
        let start = || {
            let mut keeper = Keeper::new(kind, true);
            keeper.unheard = 2;
            keeper
        };
        let mut keeper = start();
        let first = keeper.tick(vec![head_of(SHARD, 500, old)]);
        let second = keeper.tick(vec![own_head(2, old)]);
        let third = keeper.tick(vec![]);
        let state = keeper.state();
        assert_eq!(
            ([first, second, third, keeper.tick(vec![])], state),
            (
                [vec![], vec![], vec![], vec![renew(old), read()]],
                (false, false, 2)
            ),
            "[{name}] the words of the first four ticks, and the realm behind the third one"
        );
        let _ = keeper.tick(vec![own_head(4, old)]);
        assert_eq!(
            (
                keeper.state(),
                keeper.rig.world.resource::<RealmAuthority>().0
            ),
            ((true, false, 2), Some(old)),
            "[{name}] the realm lives at its own fence"
        );
        let mut new = start();
        assert_eq!(
            [(); 4].map(|()| new.tick(vec![])),
            [vec![], vec![], vec![], vec![ask()]],
            "[{name}] the words of the first four ticks of a computer that heard no answer"
        );
    }
}

/// ★ G-LATE-ANSWER 4, AN OLD ANSWER BESIDE THE WORD THAT ANOTHER COMPUTER HAS THE REALM, in one tick and in both orders. Required,
/// exact: the realm is released in both; where the other computer's word is the last one, nobody asks again; where the old answer is
/// the last one it wakes nothing, and one question goes out.
///
/// PREDICTED before the rule: FAILS at the second order: the old answer wakes the realm that another computer has.
#[test]
fn g_late_answer_4_an_old_answer_beside_the_word_of_the_new_holder() {
    for (name, kind) in kinds() {
        let run = |first: Inbound, second: Inbound| {
            let mut keeper = Keeper::holding(kind);
            keeper.until(203);
            let _ = keeper.tick(vec![first, second]);
            (keeper.state(), keeper.tick(vec![]))
        };
        let new = || head_of(DEST_OWNER, UNIVERSE_AT_0 + 200, Fence(4));
        assert_eq!(
            [run(own_head(1, HELD), new()), run(new(), own_head(1, HELD))],
            [
                ((false, true, 1), vec![]),
                ((false, true, 1), vec![renew(HELD), read()]),
            ],
            "[{name}] the old answer first; the old answer last"
        );
    }
}

/// ★ G-LATE-ANSWER 5, NOBODY HAS THE REALM. The realm is paused, and the answer to its read says that the directory has no record of
/// it. Required, exact: the realm stays paused with its things; the next tick asks for the lease, once and with no read beside it;
/// the answer to that ask gives the realm at its new fence. A realm that is held pauses at such a word, and it asks the same way.
///
/// **Example.** The orchestrator took the planet from a computer that nobody heard, and the new computer did not start yet. The
/// cable is whole again: the old computer hears that nobody has the planet, takes it, and its players go on.
///
/// PREDICTED before the rule: PASSES for the words of the next tick, and FAILS at the count of the asks behind it. FAILED AS WRITTEN:
/// it FAILS at the next tick, because the paused realm asked at its own beat, up to half a second later.
#[test]
fn g_late_answer_5_a_realm_that_nobody_has_goes_to_the_computer_that_kept_it() {
    let nobody = || {
        let head = DirectoryReply::Head {
            key: REALM,
            record: None,
        };
        wire_msg(ORCH, MsgClass::Saga, &InterShardFlow::DirectoryReply(head))
    };
    for (name, kind) in kinds() {
        for silent_until in [203, 20] {
            let mut keeper = Keeper::holding(kind);
            keeper.until(silent_until);
            let _ = keeper.tick(vec![nobody()]);
            let paused = keeper.state();
            let next = keeper.tick(vec![]);
            let behind: Vec<DirectoryOp> = (0..BEAT).flat_map(|_| keeper.tick(vec![])).collect();
            assert_eq!(
                (paused, next, behind),
                ((false, false, 0), vec![ask()], vec![read()]),
                "[{name}, silent until {silent_until}] the realm; the words of the next tick; the words of the beat behind it"
            );
            let given = keeper.now;
            let _ = keeper.tick(vec![own_head(given, Fence(4))]);
            assert_eq!(
                (
                    keeper.state(),
                    keeper.rig.world.resource::<RealmAuthority>().0
                ),
                ((true, false, 0), Some(Fence(4))),
                "[{name}, silent until {silent_until}] the realm lives at its new fence"
            );
        }
    }
}

/// ★ G-LATE-ANSWER 6, THE WORDS OF THE UNIVERSE'S CLOCK WAIT in their own line for 30 ticks, so this computer's clock of the world
/// stands, and an answer comes. Required, exact:
/// - an answer that speaks of a renewal in that time is as old as it says;
/// - the orchestrator started again meanwhile, and its clock went ahead: an answer that speaks of a tick up to a beat ahead of this
///   computer's lease clock counts from its arrival; a later one says nothing, and the lease is renewed and read again.
///
/// PREDICTED before the rule: FAILS at the first one: each answer counts from its arrival.
#[test]
fn g_late_answer_6_the_words_of_the_clock_wait() {
    for (name, kind) in kinds() {
        let run = |renewed: u64| {
            let mut keeper = Keeper::holding(kind);
            keeper.until(19);
            keeper.unheard = 30;
            keeper.until(48);
            let _ = keeper.tick(vec![own_head(renewed, HELD)]);
            let old = keeper.state().2;
            let words = keeper.tick(vec![]);
            (old, words, keeper.holds_until())
        };
        let beat = vec![renew(HELD), read()];
        assert_eq!(
            [run(40), run(49 + BEAT), run(50 + BEAT)],
            [
                (0, beat.clone(), 40 + GRACE + 1),
                (0, beat.clone(), 49 + GRACE + 1),
                (1, [beat.clone(), beat].concat(), 1 + GRACE + 1),
            ],
            "[{name}] (heads too old, the words of the next tick, which is a beat, the tick in which the realm pauses)"
        );
    }
}

/// ★ G-LATE-ANSWER 8, A REALM THAT A SHARD HOLDS BESIDE ITS OWN ONE (co-hosting: System 7's computer also runs Planet 7). Its head is
/// read by the same rule. Required, exact, on two shard kinds:
/// - an own head from before this computer's program began does not give the planet; the next tick renews its lease at the record's
///   fence and reads it again, and the answer to that gives it;
/// - the planet is held, and an answer comes that speaks of a renewal of 66 ticks ago: the planet stays held, and the next tick asks
///   the same way.
///
/// PREDICTED before the rule: FAILS: the old head gives the planet at once.
#[test]
fn g_late_answer_8_a_realm_beside_the_shards_own_one_is_read_by_the_same_rule() {
    let planet = RealmId::Planet(7);
    let key = DirectoryKey::Realm(planet);
    let old = Fence(9);
    for (name, kind) in kinds() {
        let mut keeper = Keeper::new(kind, true);
        keeper.rig.world.resource_mut::<StubConfig>().held_realms =
            BTreeSet::from([OWN_REALM, planet]);
        let _ = keeper.tick(vec![]);
        let _ = keeper.tick(vec![own_head(1, HELD)]);
        let has = |keeper: &Keeper| {
            let beside = keeper.rig.world.resource::<CoHostedAuthority>();
            beside.0.get(&planet).copied()
        };
        let about = |renewed: u64| head_about(key, SHARD, renewed, old);
        let _ = keeper.tick(vec![about(500)]);
        let first = (has(&keeper), keeper.tick_about(key, vec![]));
        let _ = keeper.tick(vec![about(UNIVERSE_AT_0 + 5)]);
        let given = has(&keeper);
        keeper.until(50);
        let _ = keeper.tick(vec![own_head(50, HELD)]);
        keeper.until(71);
        let _ = keeper.tick(vec![about(UNIVERSE_AT_0 + 6)]);
        let later = (has(&keeper), keeper.tick_about(key, vec![]));
        let asks = vec![
            DirectoryOp::LeaseRenew { key, fence: old },
            DirectoryOp::HeadRead { key },
        ];
        assert_eq!(
            (first, given, later),
            ((None, asks.clone()), Some(old), (Some(old), asks)),
            "[{name}] behind the first old head; behind the fresh one; behind the second old head"
        );
    }
}

/// ★ G-LATE-ANSWER 10, BEHIND A HANG THE REALM RENEWS ITS LEASE AND READS IT (F8-16c; ruling PH83; the step 1 plan's §3.126, rule
/// C-5 (f); a reader's finding; written before its run). The lease was renewed in the shard's tick 30, and the shard hangs for 90
/// periods behind its tick 33. Its line was not cut, so its own words get through. Required, exact, on two shard kinds:
/// - the first tick behind the hang renews the lease at its fence and reads it, the renewal first, because nine beats of its own time lie
///   among its periods, and then the realm pauses (★ RESTATED by F8-17b, rule (m): a beat was ten ticks, so this tick said nothing, and the
///   next one said both words);
/// - the next one asks by a read alone, as each paused realm does;
/// - the answer to the first read speaks of that renewal, and it wakes the realm, for the grace behind it.
///
/// A realm whose line is cut asks by a read alone (G-BEAT-ORDER), because nothing of it may keep its lease alive.
///
/// **Example.** The planet's computer writes a big file for four and a half seconds. A tenth of a second later the planet lives again.
/// Before, the first answer spoke of the renewal before the file, and the second one came three ticks behind it.
#[test]
fn g_late_answer_10_behind_a_hang_the_realm_renews_and_reads() {
    for (name, kind) in kinds() {
        let mut keeper = Keeper::holding(kind);
        keeper.until(30);
        let _ = keeper.tick(vec![own_head(30, HELD)]);
        keeper.until(33);
        let behind = (keeper.behind_a_hang(90), keeper.state());
        let next = keeper.tick(vec![]);
        let _ = keeper.tick(vec![own_head(123, HELD)]);
        assert_eq!(
            (behind, next, keeper.state()),
            (
                (vec![renew(HELD), read()], (false, false, 0)),
                vec![read()],
                (true, false, 0)
            ),
            "[{name}] the first tick behind the hang; the words of the next one; the realm behind the answer"
        );
        assert_eq!(
            keeper.holds_until(),
            123 + GRACE + 1,
            "[{name}] the realm pauses"
        );
    }
}

/// ★ G-LATE-ANSWER 11, ANSWERS THAT STAY TOO OLD (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5 (g); a reader's finding;
/// written before its run). The realm is paused, and for a hundred ticks each read of its head is answered two ticks later, with a
/// record that is too old. Required, exact, on two shard kinds: from the second beat on, each beat says one read of the paused realm,
/// and one question that an old answer left: a renewal and a read. The answer to that question asks nothing more before the next beat.
///
/// **Example.** A computer has other lease times than the directory, by a mistake in its settings, so each answer looks too old to it.
/// The realm stays paused, loudly, and the computer asks twice in each half second. Before, each answer brought one more question three
/// ticks later, and one more row of them began at each beat.
///
/// PREDICTED before the rule: FAILS at the second beat: three questions.
#[test]
fn g_late_answer_11_one_question_about_a_key_in_each_beat() {
    for (name, kind) in kinds() {
        let mut keeper = Keeper::holding(kind);
        keeper.until(203);
        let mut answers = std::collections::VecDeque::from([false, false]);
        let beats: Vec<(usize, usize)> = (0..10)
            .map(|_| {
                let words: Vec<DirectoryOp> = (0..BEAT)
                    .flat_map(|_| {
                        let is_answered = answers.pop_front().unwrap_or_default();
                        let old = is_answered.then(|| own_head(1, HELD));
                        let words = keeper.tick(old.into_iter().collect());
                        answers.push_back(words.contains(&read()));
                        words
                    })
                    .collect();
                let count = |word: DirectoryOp| words.iter().filter(|said| **said == word).count();
                (count(renew(HELD)), count(read()))
            })
            .collect();
        assert_eq!(
            (beats[0], &beats[1..]),
            ((0, 1), &[(1, 2); 9][..]),
            "[{name}] (renewals, reads) of each beat"
        );
    }
}

/// ★ G-LATE-ANSWER 12, WHEN A COMPUTER ASKS FIRST (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5 (g); written before its
/// run, because two controls found no gate). A shard starts. It runs a planet beside its own realm, and its lease clock knows where
/// the universe is from behind its tick 3 on. Required, exact, on two shard kinds, for its own realm and for the planet:
/// - it asks for the first lease in its tick 4, because before that no answer could count;
/// - in a cluster that renews no lease, and in one in which no holder ever stops, an answer counts by itself, so it asks in its
///   first tick.
///
/// **Example.** The computer of System 7 starts and runs Planet 7 too. For its first three ticks it could not say how old "the planet
/// is yours" is, so it asks for neither of the two.
///
/// PREDICTED: PASSES; it FAILS where one of the two asks goes before the clock runs, and where a cluster with no holder that ever
/// stops waits for the clock.
#[test]
fn g_late_answer_12_a_computer_asks_once_an_answer_can_count() {
    let planet = RealmId::Planet(7);
    for (name, kind) in kinds() {
        let first_ask = |key: DirectoryKey, (renew, grace): (u64, u64)| {
            let mut keeper = Keeper::with_times(kind, renew, grace);
            keeper.unheard = 2;
            keeper.rig.world.resource_mut::<StubConfig>().held_realms =
                BTreeSet::from([OWN_REALM, planet]);
            (1..=BEAT).find(|_| keeper.tick_about(key, vec![]).contains(&ask_for(key)))
        };
        let times = [(BEAT, GRACE), (BEAT, 0), (0, GRACE), (0, 0)];
        let asks = times.map(|t| [REALM, DirectoryKey::Realm(planet)].map(|key| first_ask(key, t)));
        assert_eq!(
            asks,
            [
                [Some(4), Some(4)],
                [Some(1), Some(1)],
                [Some(1), Some(1)],
                [Some(1), Some(1)],
            ],
            "[{name}] the tick of the first ask, for its own realm and for the planet: (renewals and a grace; no holder ever stops; \
             nobody renews; neither)"
        );
    }
}

/// ★ G-BEAT-ORDER, THE WORDS OF A BEAT. Required, exact, on two shard kinds:
/// - a realm that is held says its renewal first and then reads its head, so the answer speaks of this beat's renewal;
/// - a paused one renews nothing and reads its head, once in each beat, whether anybody renews in this cluster or not;
/// - a released one asks for the lease alone, because another computer has the realm.
///
/// PREDICTED before the rule: FAILS at the first claim: the read stands before the renewal.
#[test]
fn g_beat_order_a_realm_renews_its_lease_before_it_reads_it() {
    let beat = |keeper: &mut Keeper| {
        let words: Vec<Vec<DirectoryOp>> = (0..BEAT).map(|_| keeper.tick(vec![])).collect();
        words.concat()
    };
    for (name, kind) in kinds() {
        let mut keeper = Keeper::holding(kind);
        let held = beat(&mut keeper);
        keeper.until(203);
        let paused = beat(&mut keeper);
        let _ = keeper.tick(vec![head_of(DEST_OWNER, UNIVERSE_AT_0 + 200, Fence(4))]);
        let released = beat(&mut keeper);
        let mut still = Keeper::new(kind, false);
        let _ = still.tick(vec![]);
        let _ = still.tick(vec![own_head(1, HELD)]);
        still.until(203);
        assert_eq!(
            still.state(),
            (false, false, 0),
            "[{name}] the fixture: paused"
        );
        assert_eq!(
            [held, paused, released, beat(&mut still)],
            [
                vec![renew(HELD), read()],
                vec![read()],
                vec![ask()],
                vec![read()],
            ],
            "[{name}] the words of one beat: held, paused, released, and paused where nobody renews"
        );
    }
}
