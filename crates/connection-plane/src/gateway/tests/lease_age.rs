//! ★ A LEASE IS AS OLD AS ITS RECORD SAYS, AT THE GATEWAY (the physics track's F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5;
//! D-PHYS-1 (mmmmmm)): G-LATE-ANSWER 7, written before the rule. The directory's record of a session says when the directory last
//! heard the gateway renew it, and the gateway counts the session's age from there, by the one function that a shard reads its realm
//! with ([`LeaseTerms::confirmed_at`](vd_sim::directory::LeaseTerms::confirmed_at)).
//!
//! **Example.** The gateway's cable is out for ten seconds with a player logged in. The way toward the gateway heals first, and it
//! brings the answer to a read from before the cut: "the session is yours". It speaks of a renewal ten seconds ago, so the player's
//! stick stays where it is until a fresh answer comes. Before, the player played on for three seconds on a session that the
//! directory had taken back.

use super::*;
use vd_sim::runtime::LeaseClock;

/// A lease lives for 40 ticks behind a renewal, the gateway renews and reads at each tenth tick, and a session goes on for 60 ticks
/// with no confirmation: the shipped lease times at 20 ticks a second.
const LIVES: u64 = 40;
const BEAT: u64 = 10;
const GRACE: u64 = 60;

/// The universe is at the tick `1 000 + t` where this gateway's own time is `t`.
const UNIVERSE_AT_0: u64 = 1_000;

/// A gateway with the shipped lease times and one player, logged in at its own tick 1. The universe's word of each tick comes in
/// that tick.
struct Keeper {
    rig: Rig,
    session: SessionId,
    now: u64,
}

impl Keeper {
    fn new() -> Keeper {
        let mut rig = Rig::new();
        rig.world.insert_resource(GatewayConfig {
            session_recheck_interval: BEAT,
            lease_renew_interval_ticks: BEAT,
            lease_ttl_ticks: LIVES,
            self_fence_grace_ticks: GRACE,
            ..config()
        });
        let (session, _) = rig.login();
        let mut keeper = Keeper {
            rig,
            session,
            now: 1,
        };
        keeper.goes_in_step();
        keeper
    }

    /// The clock's own part of a tick, as the follower does it (`vd_node::follower`).
    fn goes_in_step(&mut self) {
        let word = UniverseTick(UNIVERSE_AT_0 + self.now);
        self.rig.world.resource_mut::<ClockSample>().universe_tick = word;
        let known = LeaseClock::known(TickId(self.now), word);
        *self.rig.world.resource_mut::<LeaseClock>() = known;
    }

    /// The next tick with the words `inbound`: how many times the gateway renews and reads the session.
    fn tick(&mut self, inbound: Vec<Inbound>) -> (usize, usize) {
        self.now += 1;
        set_tick(&mut self.rig, self.now);
        let sent = self.rig.tick(inbound);
        self.goes_in_step();
        (
            renewed_sessions(&sent).len(),
            session_head_reads(&sent).len(),
        )
    }

    /// The first tick behind a hang of `periods` periods: how many times the gateway renews and reads the session in it.
    fn behind_a_hang(&mut self, periods: u64) -> (usize, usize) {
        self.now += periods - 1;
        self.rig.world.resource_mut::<ClockSample>().passed = periods;
        let words = self.tick(vec![]);
        self.rig.world.resource_mut::<ClockSample>().passed = 1;
        words
    }

    /// The ticks up to `t`, with no word.
    fn until(&mut self, t: u64) {
        while self.now < t {
            let _ = self.tick(vec![]);
        }
    }

    /// Whether the player plays.
    fn plays(&self) -> bool {
        let phase = phase_of(&self.rig, self.session);
        matches!(phase, SessionPhase::Active { .. })
    }

    /// The first tick, with no word from here on, in which the player plays no more.
    fn plays_until(mut self) -> u64 {
        while self.plays() & (self.now < 1_000) {
            let _ = self.tick(vec![]);
        }
        self.now
    }

    /// The session's head that names this gateway, renewed in the gateway's own tick `renewed`.
    fn own_head(&self, renewed: u64) -> Inbound {
        let ends = UniverseTick(UNIVERSE_AT_0 + renewed + LIVES);
        wire(
            ORCH,
            MsgClass::Saga,
            &granted_head_until(self.session, ends),
        )
    }

    /// How many heads were too old.
    fn too_old(&self) -> u64 {
        self.rig.stats().session_heads_too_old
    }
}

/// ★ G-LATE-ANSWER 7 (a), A PLAYER WHO WAITS, AND AN OLD ANSWER. The session was confirmed at the gateway's tick 1, and nothing comes
/// for 100 ticks, so the player waits. In the tick 105 two answers from before the cut come. Required, exact: the player waits on,
/// and both answers are counted; the gateway renews and reads the session at its next beat, as it does at each; the answer to that
/// read lets the player play again, for the grace behind the renewal of which it speaks.
///
/// PREDICTED before the rule: FAILS: the old answer lets the player play on.
#[test]
fn g_late_answer_7_an_old_answer_wakes_no_session() {
    let mut keeper = Keeper::new();
    keeper.until(104);
    assert!(
        !keeper.plays(),
        "[G-LATE-ANSWER 7 (a)] the fixture: the player waits"
    );
    let old = keeper.own_head(1);
    let _ = keeper.tick(vec![old.clone(), old]);
    let behind = (keeper.plays(), keeper.too_old());
    let words: Vec<(usize, usize)> = (0..BEAT).map(|_| keeper.tick(vec![])).collect();
    let beat = words
        .iter()
        .filter(|word| **word != (0, 0))
        .collect::<Vec<_>>();
    let fresh = keeper.own_head(110);
    let _ = keeper.tick(vec![fresh]);
    assert_eq!(
        (behind, beat, keeper.plays(), keeper.too_old()),
        ((false, 2), vec![&(1, 1)], true, 2),
        "[G-LATE-ANSWER 7 (a)] (who plays behind the old answers, the heads too old), the words of a beat, the fresh answer"
    );
    assert_eq!(
        keeper.plays_until(),
        110 + GRACE + 1,
        "[G-LATE-ANSWER 7 (a)] the player waits again"
    );
}

/// ★ G-LATE-ANSWER 7 (b), A PLAYER WHO PLAYS, AND AN OLDER ANSWER. In the tick 51 an answer speaks of the tick 50, and in the tick 55
/// one speaks of the tick 30. Required, exact: the player plays for the grace behind the tick 50, and nothing is counted.
///
/// PREDICTED before the rule: FAILS: the player plays for the grace behind the tick 55, when the older answer came.
#[test]
fn g_late_answer_7_an_older_answer_takes_nothing_back() {
    let mut keeper = Keeper::new();
    for (at, renewed) in [(50, 50), (54, 30)] {
        keeper.until(at);
        let head = keeper.own_head(renewed);
        let _ = keeper.tick(vec![head]);
    }
    assert_eq!(
        (keeper.plays(), keeper.too_old()),
        (true, 0),
        "[G-LATE-ANSWER 7 (b)]"
    );
    assert_eq!(
        keeper.plays_until(),
        50 + GRACE + 1,
        "[G-LATE-ANSWER 7 (b)] the player waits"
    );
}

/// ★ G-LATE-ANSWER 7 (c), A GATEWAY THAT HUNG RENEWS AND READS IN ITS FIRST TICK (F8-16c; ruling PH83; the step 1 plan's §3.126, rule
/// C-5 (e); a reader's finding; written before its run). The session was confirmed at the gateway's tick 40, and the gateway hangs for
/// 90 periods behind its tick 40, 41, … or 49, so its first tick behind the hang falls on each part of a beat once. Required, exact, in
/// each story: in that tick the player waits, and the gateway renews the session once and reads it once; the answer comes two ticks
/// later and speaks of that renewal, and the player plays.
///
/// **Example.** The gateway writes a big file for four and a half seconds with 1 000 players logged in. A tenth of a second behind it
/// all of them play on. Before, the first answers spoke of the renewal before the file, so the players waited for the next beat too, for
/// up to half a second more.
///
/// PREDICTED before the rule: FAILS in nine of the ten stories: the gateway renews nothing in that tick.
#[test]
fn g_late_answer_7_a_gateway_that_hung_renews_and_reads_at_once() {
    let stories: Vec<_> = (0..BEAT)
        .map(|part| {
            let mut keeper = Keeper::new();
            keeper.until(39);
            let head = keeper.own_head(40);
            let _ = keeper.tick(vec![head]);
            keeper.until(40 + part);
            let words = keeper.behind_a_hang(90);
            let (waits, renewed) = (!keeper.plays(), keeper.now);
            let _ = keeper.tick(vec![]);
            let head = keeper.own_head(renewed);
            let _ = keeper.tick(vec![head]);
            (part, words, waits, keeper.plays(), keeper.too_old())
        })
        .collect();
    let right: Vec<_> = (0..BEAT)
        .map(|part| (part, (1, 1), true, true, 0))
        .collect();
    assert_eq!(
        stories, right,
        "[G-LATE-ANSWER 7 (c)] (how far into the beat the hang began, (renewals, reads) in the first tick behind it, whether the \
         player waits there, whether the player plays two ticks later, the heads too old)"
    );
}
