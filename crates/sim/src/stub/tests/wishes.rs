//! ★ WHEN A REALM TELLS THE ORCHESTRATOR WHAT IT WANTS (F8-17b, rule (m); ruling PH83; the step 1 plan's §3.128): G-WISH 1, 2 and 4.
//!
//! - A realm asks for a child in the tick in which somebody has it in range first, and says the wish again once in each beat, at the child's own turn.
//! - It says that it is empty in the tick in which it becomes so and once in each beat behind that, and it says once that it is not empty any more.
//!
//! What the reconciler does with such words holds G-WISH 3 (`rlm/pace.rs`). G-WISH 4 joins the two, with a computer that is too slow.

use std::collections::VecDeque;

use super::*;
use crate::directory::{DirectoryCore, DirectoryTuning};
use crate::rlm::played::{Outside, carry_out};
use crate::rlm::{DemandLedger, LifecycleAction, RlmTuning};
use crate::stub::aoi::WorkInHand;
use crate::stub::pause::{PauseMark, RealmPause};

/// One beat: half a second at the rig's 20 ticks a second.
const BEAT: u64 = 10;
/// The ships beside the player: two or three of them have their turn in each tick of a beat.
const SHIPS: u64 = 25;
/// A ship far from all of them, and its place.
const FAR: RealmId = RealmId::Planet(900);
const FAR_M: DVec3 = DVec3::new(40_000.0, 0.0, 0.0);
const ANN: SessionId = SessionId(1);
const BEN: SessionId = SessionId(2);

/// A word about a realm: in which tick, about whom, and what.
type Said = (u64, RealmId, DemandVerb);

/// What the realm says to the orchestrator about realms in the tick `t`, in which `inbound` comes.
fn says(rig: &mut Rig, t: u64, inbound: Vec<Inbound>) -> Vec<Said> {
    rig.set_local_tick(t);
    let sent = rig.tick(inbound);
    let words = demands(&sent).into_iter();
    words.map(|d| (t, d.child.lowered(), d.verb)).collect()
}

/// The realm holds no lease any more: it pauses at the tick `since`.
fn pauses(rig: &mut Rig, since: u64) {
    rig.world.resource_mut::<RealmAuthority>().0 = None;
    rig.world.resource_mut::<RealmPause>().mark = Some(PauseMark {
        fence: Fence(1),
        since: vd_core::TickId(since),
        released: false,
    });
}

/// The word of the directory that ends the pause.
fn its_own_head() -> Inbound {
    head(DirectoryKey::Realm(config().realm), SHARD, Fence(1))
}

/// A realm of `kind` with `SHIPS` ships beside the middle and one far away.
fn a_realm(kind: NodeKind) -> Rig {
    a_realm_with(config(), kind)
}

/// [`a_realm`] with the settings `config`.
fn a_realm_with(config: StubConfig, kind: NodeKind) -> Rig {
    let mut rig = Rig::with_config_and_kind(config, kind);
    rig.grant_realm();
    let near = (0..SHIPS).map(|n| aoi_child(RealmId::Planet(100 + n), OWN_REALM, 100.0, 3));
    let far = RealmRegion {
        aoi: aoi_band(3),
        ..region(FAR, Some(OWN_REALM), FAR_M, 100.0)
    };
    let regions = [root_region(), own_region()].into_iter();
    plant_aoi(&mut rig, regions.chain(near).chain([far]).collect());
    rig
}

/// ★ G-WISH 1, on two shard kinds (HR4). Required:
/// - in the tick in which a player comes to 25 ships the realm asks for each of them;
/// - from the next tick on one word goes for each ship in each beat, always ten ticks behind its last one, and three at most in one tick;
/// - a ship that a second player comes to is asked for in that very tick, and its last word goes while the player's grace lasts;
/// - a paused realm says nothing, and in the tick in which its pause ends it says each wish that stands.
///
/// PREDICTED on the text before the rule: FAILS at the second point (25 words in each tick).
///
/// **Example.** A thousand pilots fly in System 7. Its computer sent the orchestrator 20 000 words a second about their ships, and sends 2 000 now.
#[test]
fn g_wish_1_a_realm_asks_for_a_child_at_once_and_then_once_in_a_beat() {
    let runs = [system_kind(), planet_kind()].map(|kind| {
        let mut rig = a_realm(kind);
        let mut words = Vec::new();
        insert_owned_dot(&mut rig, ANN, player(1), DVec3::X * 500.0);
        for t in 1..=100 {
            match t {
                32 => insert_owned_dot(&mut rig, BEN, player(2), FAR_M + DVec3::X * 500.0),
                45 => move_dot(&mut rig, BEN, FAR_M * 2.0),
                61 => pauses(&mut rig, t),
                _ => {}
            }
            let comes = (t == 81).then(its_own_head);
            words.extend(says(&mut rig, t, comes.into_iter().collect()));
        }
        words
    });
    assert_eq!(runs[0], runs[1], "G-IDENTICAL");
    let [words, _] = runs;
    let of = |ship: RealmId, verb: DemandVerb, ticks: std::ops::Range<u64>| -> Vec<u64> {
        let own = words.iter().filter(|w| (w.1 == ship) & (w.2 == verb));
        let ticks = own.map(|w| w.0).filter(|t| ticks.contains(t));
        ticks.collect()
    };
    let is_once_a_beat = |ticks: &[u64], from: u64, to: u64| {
        let steps: Vec<u64> = ticks.windows(2).map(|two| two[1] - two[0]).collect();
        assert!(steps.iter().all(|step| *step == BEAT), "{ticks:?}");
        assert!(ticks[0] - from <= BEAT, "{ticks:?} from {from}");
        assert!(to - ticks[ticks.len() - 1] < BEAT, "{ticks:?} to {to}");
    };
    for n in 0..SHIPS {
        let ship = RealmId::Planet(100 + n);
        assert_eq!(of(ship, DemandVerb::SpinUp, 0..101), [1]);
        let before = of(ship, DemandVerb::KeepAlive, 0..61);
        is_once_a_beat(&before, 1, 60);
        assert_eq!(of(ship, DemandVerb::KeepAlive, 61..82), [81], "{ship}");
        let behind = of(ship, DemandVerb::KeepAlive, 82..101);
        is_once_a_beat(&behind, 81, 100);
        assert_eq!(behind[0] % BEAT, before[0] % BEAT, "its turn stays");
    }
    let most = (2..61).map(|t| words.iter().filter(|w| w.0 == t).count());
    assert_eq!(most.max(), Some(3), "26 ships on ten turns");
    assert_eq!(of(FAR, DemandVerb::SpinUp, 0..101), [32]);
    is_once_a_beat(&of(FAR, DemandVerb::KeepAlive, 0..101), 32, 47);
}

/// ★ G-WISH 2, on two shard kinds (HR4): what a realm says of itself. Required, exact: "empty" in its first tick and at each beat; "not empty" in the tick
/// in which somebody comes, and nothing more while they are there; "empty" in the tick in which they are gone. A first solve that runs counts as
/// somebody. In the tick in which a pause ends it says that it is empty, or, where somebody came in the pause, that it is not.
///
/// PREDICTED on the text before the rule: FAILS (one word "empty" in each tick, and none that somebody came).
///
/// **Example.** A pilot lands on a moon that nobody is on. The moon's last word "empty" counts for a second at the orchestrator. In the tick in which
/// the moon has the ship it says that it is not empty any more, so nothing stops it.
#[test]
fn g_wish_2_a_realm_says_that_it_is_empty_once_a_beat_and_at_once_that_it_is_not() {
    use DemandVerb::{Empty, KeepAlive};
    for kind in [system_kind(), planet_kind()] {
        let mut rig = a_realm(kind);
        let mut own = Vec::new();
        for t in 1..=145 {
            match t {
                23 | 118 => insert_owned_dot(&mut rig, ANN, player(1), DVec3::Y * 9_000.0),
                53 => drop(rig.world.resource_mut::<Dots>().0.remove(&ANN)),
                71 => rig.world.resource_mut::<WorkInHand>().0 = true,
                85 => rig.world.resource_mut::<WorkInHand>().0 = false,
                91 | 111 => pauses(&mut rig, t),
                _ => {}
            }
            let comes = [105, 125].contains(&t).then(its_own_head);
            let words = says(&mut rig, t, comes.into_iter().collect());
            own.extend(
                words
                    .iter()
                    .filter(|w| w.1 == OWN_REALM)
                    .map(|w| (w.0, w.2)),
            );
        }
        let nobody_yet = [(1, Empty), (10, Empty), (20, Empty)];
        let ann = [(23, KeepAlive), (53, Empty), (60, Empty), (70, Empty)];
        let a_solve = [(71, KeepAlive), (85, Empty), (90, Empty)];
        let pauses = [(105, Empty), (110, Empty), (125, KeepAlive)];
        let required = [&nobody_yet[..], &ann, &a_solve, &pauses].concat();
        assert_eq!(own, required, "{kind:?}");
    }
}

/// How long a word is on its way to the orchestrator, in periods.
const WAY: u64 = 2;
/// The period in which the story of G-WISH 4 begins, and the one from which on nobody is in the realm any more.
const BEGINS: u64 = 100;
const LEAVES: u64 = 700;

/// ★ A REALM WHOSE COMPUTER IS TOO SLOW, AND THE REAL RECONCILER: one tick of the realm's computer covers `slow` periods, and so many ticks of
/// the universe. The orchestrator and the computers of the realm's ships keep their time. A player is beside the ships until [`LEAVES`], and nobody is
/// in any of them, so each ship says in each beat that it is empty. Each word of the realm is on its way for [`WAY`] periods.
struct Slow {
    rig: Rig,
    slow: u64,
    orchestrator: Outside,
    ledger: DemandLedger,
    on_their_way: VecDeque<(u64, InterShardFlow)>,
    ships: Vec<RealmCoord>,
}

impl Slow {
    fn new(kind: NodeKind, slow: u64, leases: DirectoryTuning) -> Slow {
        let renews = StubConfig {
            lease_renew_interval_ticks: leases.lease_renew_interval_ticks,
            ..config()
        };
        let mut rig = a_realm_with(renews, kind);
        insert_owned_dot(&mut rig, ANN, player(1), DVec3::X * 500.0);
        let tuning = RlmTuning {
            audit_paths_per_sweep: 0,
            ..RlmTuning::cloud(20)
        };
        let mut orchestrator = Outside::new(tuning, BEGINS);
        orchestrator.dir = DirectoryCore::new(leases);
        orchestrator.grant(OWN_REALM, SHARD.0);
        let ships = (0..SHIPS).map(|n| child_coord_of(OWN_REALM, RealmId::Planet(100 + n)));
        let ships: Vec<RealmCoord> = ships.collect();
        for (ship, node) in ships.iter().zip(1_000..) {
            orchestrator.grant(ship.lowered(), node);
        }
        Slow {
            rig,
            slow,
            orchestrator,
            ledger: DemandLedger::default(),
            on_their_way: VecDeque::new(),
            ships,
        }
    }

    /// The tick of the realm's computer that falls into the period `now`: its words go out.
    fn ticks(&mut self, now: u64) {
        let ticks = (now - BEGINS) / self.slow;
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        clock.local_tick = vd_core::TickId(1 + ticks);
        clock.universe_tick = UniverseTick(now);
        (clock.passed, clock.elapsed) = (self.slow, self.slow);
        clock.hung = ticks * (self.slow - 1);
        if now >= LEAVES {
            let _ = self.rig.world.resource_mut::<Dots>().0.remove(&ANN);
        }
        let said = to_orch(&self.rig.tick(vec![]));
        let said = said.into_iter().map(|word| (now + WAY, word));
        self.on_their_way.extend(said);
    }

    /// The period `now` at the orchestrator: the words that come in it, and its sweep. Which realms it stops.
    fn sweeps(&mut self, now: u64) -> Vec<RealmPath> {
        let at = UniverseTick(now);
        self.orchestrator.now = at;
        if now.is_multiple_of(BEAT) {
            for ship in &self.ships {
                let key = DirectoryKey::Realm(ship.lowered());
                let _ = self.orchestrator.dir.renew(key, Fence(1), at);
                let empty = DemandVerb::Empty;
                self.ledger.record_demand(ship, empty, at, Fence(1));
            }
        }
        while self.on_their_way.front().is_some_and(|w| w.0 <= now) {
            let (_, word) = self.on_their_way.pop_front().expect("a word that comes");
            match word {
                InterShardFlow::RealmDemand(said) => {
                    let (of, verb) = (&said.child, said.verb);
                    self.ledger
                        .record_demand(of, verb, said.universe_tick, said.parent_fence);
                }
                InterShardFlow::Directory(DirectoryOp::LeaseRenew { key, fence }) => {
                    let _ = self.orchestrator.dir.renew(key, fence, at);
                }
                _ => {}
            }
        }
        let (paced, specified) = self.orchestrator.sweep(&mut self.ledger);
        assert_eq!(
            paced, specified,
            "(period {now}: the specification's answer)"
        );
        let mut stopped = Vec::new();
        for action in &paced.0 {
            if let LifecycleAction::Kill { path, .. } = action {
                stopped.push(path.clone());
            }
            let _ = carry_out(&mut self.ledger, &mut self.orchestrator, action, 5_000);
        }
        stopped
    }

    /// The whole story: the periods in which a ship is stopped, and those in which the realm itself is.
    fn stops(mut self) -> (Vec<u64>, Vec<u64>) {
        let own = config().own_coord;
        let (mut ships, mut realm) = (Vec::new(), Vec::new());
        for now in BEGINS..LEAVES + 300 {
            for path in self.sweeps(now) {
                let of = if path == *own.path() {
                    &mut realm
                } else {
                    &mut ships
                };
                of.push(now);
            }
            if (now - BEGINS).is_multiple_of(self.slow) {
                self.ticks(now);
            }
        }
        (ships, realm)
    }
}

/// ★ G-WISH 4, A COMPUTER THAT IS TOO SLOW SAYS EACH WORD IN TIME (found by a review of rule (m); written before its run). On two shard kinds
/// (HR4), with the shipped leases and with none, and where one tick of the realm's computer covers 1, 3 and 10 periods. A player is beside 25 empty
/// ships for thirty seconds and leaves. Required, exact:
/// - (a) no ship is stopped while the player is there;
/// - (b) each ship is stopped once, 82 to 91 periods behind the last tick of the realm that had the player: the life of the last wish, which goes at
///   the ship's own turn of the beat, and the drain;
/// - (c) the realm, which says itself that it is empty, is stopped with the last one of its ships.
///
/// PREDICTED on the text before the cure, where a beat is ten ticks of the computer: with no leases (b) FAILS at 3 periods (a last wish is up to 30
/// periods old where the player leaves, so its ship is stopped too early) and (a) FAILS at 10 (a wish goes once in 100 periods, and it lives for 80);
/// with the leases (a) holds, because the orchestrator takes the realm's computer for silent, and (b) FAILS (too late).
///
/// **Example.** A thousand pilots fight in System 7, and each tick of its computer takes as long as ten. The empty planets beside them stay as they are,
/// because System 7 says each half second that it wants them, as always. Before, it said so each five seconds, and each planet was stopped in between.
#[test]
fn g_wish_4_a_computer_that_is_too_slow_says_each_word_in_time() {
    let leases = [
        ("no leases", DirectoryTuning::default()),
        ("the shipped leases", DirectoryTuning::cloud(20)),
    ];
    for (name, leases) in leases {
        for slow in [1, 3, 10] {
            let kinds = [system_kind(), planet_kind()];
            let runs = kinds.map(|kind| Slow::new(kind, slow, leases).stops());
            assert_eq!(runs[0], runs[1], "G-IDENTICAL");
            let [(ships, realm), _] = runs;
            let label = format!("[G-WISH 4] {name}, a tick covers {slow} periods");
            println!("{label}: the ships are stopped at {ships:?}, the realm at {realm:?}");
            let too_early: Vec<u64> = ships.iter().copied().filter(|at| *at < LEAVES).collect();
            assert_eq!(too_early, [0_u64; 0], "{label}: (a)");
            let last = LEAVES - slow;
            let in_time = last + 82..=last + 91;
            let wrong: Vec<&u64> = ships.iter().filter(|at| !in_time.contains(*at)).collect();
            assert_eq!(wrong, [&0_u64; 0], "{label}: (b) not in {in_time:?}");
            assert_eq!(ships.len() as u64, SHIPS, "{label}: (b) each one once");
            let last_ship: Vec<u64> = ships.iter().copied().max().into_iter().collect();
            assert_eq!(realm, last_ship, "{label}: (c)");
        }
    }
}
