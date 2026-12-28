//! ★ G-LEASE-READ, THE FOLLOWER'S PART (the physics track's F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5; written before
//! its run): THE FOLLOWER KEEPS THE LEASE CLOCK ([`LeaseClock`]), and that clock is never behind the universe.
//!
//! The directory says in each answer when it last heard the holder of a lease, as a tick of the universe. The holder reads the age of
//! its lease from there, so a clock that is behind the universe keeps a lease alive that another computer has.
//!
//! The stories here have both ends of the line as the game has them: the orchestrator's clock and its outbox ([`OutboundBox`]), which
//! says the clock's next word only where fewer than four of them wait, and the follower.
//!
//! **Example.** The cable of the planet's computer is out for ten seconds. Behind the heal an answer speaks of a renewal at the tick
//! 1 000. The universe is at 1 205 by the lease clock, so the planet is not this computer's any more.

use super::*;
use crate::universe_clock::{CeilingClock, ClockAction, GAME};
use vd_core::rng::SplitMix64;
use vd_core::{EpochId, TickId, UniverseTick};
use vd_sim::io::WAITING_FRAME_BYTES;
use vd_sim::runtime::OutboundBox;

const ORCH: NodeId = NodeId(1);
const FOLLOWER: NodeId = NodeId(3);
const EPOCH: EpochId = EpochId(7);

/// The orchestrator's word of the tick `tick`.
fn flow(tick: u64) -> InterShardFlow {
    InterShardFlow::Directory(DirectoryOp::ClockSync {
        universe_tick: UniverseTick(tick),
        epoch: EPOCH,
    })
}

/// The orchestrator's word of the tick `tick`, as it comes.
fn word(tick: u64) -> Inbound {
    let bytes = postcard::to_allocvec(&flow(tick)).expect("a word encodes");
    Inbound::Wire {
        from: ORCH,
        class: MsgClass::Membership,
        bytes: bytes.into(),
    }
}

/// A computer that follows the orchestrator's clock. It took no tick yet, and its own time is 0.
struct Follower {
    world: World,
    schedule: Schedule,
}

impl Follower {
    fn new() -> Follower {
        let mut world = World::new();
        world.insert_resource(InboundBox::default());
        world.insert_resource(ClockSample::default());
        let mut schedule = vd_sim::schedule::tick_schedule();
        register_clock_follower(&mut world, &mut schedule, ORCH, GAME);
        Follower { world, schedule }
    }

    /// Its next tick, `passed` periods behind the last one, with the words of the ticks `heard`: where the universe is by its lease
    /// clock, and where its clock of the world stands.
    fn tick(&mut self, passed: u64, heard: impl IntoIterator<Item = u64>) -> (Option<u64>, u64) {
        let mut clock = self.world.resource_mut::<ClockSample>();
        clock.local_tick = TickId(clock.local_tick.0 + 1);
        clock.passed = passed;
        clock.hung += passed - 1;
        self.world.resource_mut::<InboundBox>().0 = heard.into_iter().map(word).collect();
        self.schedule.run(&mut self.world);
        let clock = *self.world.resource::<ClockSample>();
        let leases = self.world.resource::<LeaseClock>().at(clock.own_time());
        (leases.map(|tick| tick.0), clock.universe_tick.0)
    }

    /// Its own time.
    fn own_time(&self) -> u64 {
        self.world.resource::<ClockSample>().own_time().0
    }
}

/// ★ G-LEASE-READ 3, A CUT. The universe is at `1 000 + k` in this computer's own tick `k`, and its word of each tick comes in that
/// tick. The line is out from the own tick 11 to 110, and the first four words of the cut wait in it. Behind it a line that repairs
/// itself brings its oldest word alone, in the tick 111, and the three others two ticks later. The next word is one of the tick 116.
/// Required, exact: the lease clock reads nothing in the first four ticks and `1 005 + k` in each tick `k` behind them: five ticks
/// ahead, one for each word that can wait and one for the tick in which a word came. The clock of the world goes on for 47 ticks in the
/// cut, stands at 1 057, and each old word lets it go on by one tick, in the tick behind it.
///
/// PREDICTED before the rule of the causes: FAILS: the lease clock reads `1 000 + k` from the first tick on.
#[test]
fn g_lease_read_3_the_lease_clock_goes_on_through_a_cut() {
    let mut follower = Follower::new();
    let ticks: Vec<(Option<u64>, u64)> = (1..=130_u64)
        .map(|own| {
            let heard = match own {
                11..=110 | 112 | 114 | 115 => 0..0,
                111 => 11..12,
                113 => 12..15,
                _ => own..own + 1,
            };
            follower.tick(1, heard.map(|own| 1_000 + own))
        })
        .collect();
    let leases: Vec<Option<u64>> = ticks.iter().map(|(leases, _)| *leases).collect();
    let exact: Vec<Option<u64>> = (1..=130)
        .map(|own| (own > 4).then_some(1_005 + own))
        .collect();
    assert_eq!(
        leases, exact,
        "[G-LEASE-READ 3] the lease clock in each tick"
    );
    assert_eq!(
        [57, 110, 111, 112, 113, 114, 115, 116].map(|own: usize| ticks[own - 1].1),
        [1_057, 1_057, 1_057, 1_058, 1_058, 1_059, 1_060, 1_116],
        "[G-LEASE-READ 3] the clock of the world, in the cut and behind it"
    );
}

/// ★ G-LEASE-READ 3 (b), SEVERAL WORDS IN ONE TICK, in each order. Required, exact:
/// - a computer whose first tick brings the words of the ticks 1 000, 1 001 and 1 002 knows where the universe is at its fifth newer
///   word, and not before: three of them are newer than each one before them in the first order, two in the second one (1 001, 1 002),
///   and one in the third (1 002);
/// - a hundred ticks later the orchestrator starts again, ahead by its reserve, and one tick brings its last old word and two new
///   ones: the lease clock reads up to five ticks more than the newest one, by how many of them were newer than each one before them.
///
/// **Example.** The planet's computer starts while its line is slow, and its first packet holds four words. The oldest one of them would
/// make each lease younger than it is.
///
/// PREDICTED before the rule of the causes: FAILS at the first reading: 1 002 in the first tick.
#[test]
fn g_lease_read_3_b_several_words_of_one_tick_in_each_order() {
    let mut reads = Vec::new();
    for turn in 0..3 {
        let turned = |mut words: [u64; 3]| {
            words.rotate_left(turn);
            words
        };
        let mut follower = Follower::new();
        let first = follower.tick(1, turned([1_000, 1_001, 1_002])).0;
        let known: Vec<u64> = (2..=100_u64)
            .filter(|own| follower.tick(1, [1_001 + own]).0.is_some())
            .collect();
        let ahead = follower.tick(1, turned([1_102, 1_159, 1_160])).0;
        reads.push((first, known.first().copied(), known.len(), ahead));
    }
    assert_eq!(
        reads,
        [
            (None, Some(3), 98, Some(1_163)),
            (None, Some(4), 97, Some(1_164)),
            (None, Some(5), 96, Some(1_165)),
        ],
        "[G-LEASE-READ 3 (b)] in each order: the first tick, from which tick on it knows, in how many ticks, and behind the new start"
    );
}

/// How long each story runs, in periods.
const RUNS: u64 = 3_000;

/// Behind the last trouble of a story the lease clock is right within so many periods: one word more than can wait, and each of them
/// takes one way there and one way back at most, on the longest line of the stories.
const CALM: u64 = 5 * 43;

/// How a line carries the words and their acknowledgements.
#[derive(Clone, Copy, Debug)]
struct Line {
    name: &'static str,
    /// The longest way of a word, and the longest way of its acknowledgement, in periods.
    way: u64,
    /// So many words at most in one packet, and a packet in each 1 to `gap` periods.
    packet: usize,
    gap: u64,
    /// Whether it brings the words in any order, and some of them twice.
    is_loose: bool,
    /// Whether it breaks and heals all the time.
    flaps: bool,
    /// By how many ticks the lease clock leads the universe at most where all is well: from the tick before the one in which a word was
    /// read to the one in which the fourth newer word was said. That is five ticks where the orchestrator says a word in each tick. Where
    /// four words wait it is a way back and three ticks: the acknowledgement counts in the next tick, and the word goes in the one behind
    /// it. On a loose line only one word of a round trip can be newer than each one before it, so it is four round trips and a tick.
    leads: i64,
}

/// The lines of the stories.
const LINES: [Line; 6] = [
    Line {
        name: "in step",
        way: 0,
        packet: usize::MAX,
        gap: 1,
        is_loose: false,
        flaps: false,
        leads: 5,
    },
    Line {
        name: "uneven ways",
        way: 3,
        packet: usize::MAX,
        gap: 1,
        is_loose: false,
        flaps: false,
        leads: 6,
    },
    Line {
        name: "a second there and a second back",
        way: 20,
        packet: usize::MAX,
        gap: 1,
        is_loose: false,
        flaps: false,
        leads: 23,
    },
    Line {
        name: "one word in a packet, and a packet in some periods",
        way: 1,
        packet: 1,
        gap: 7,
        is_loose: false,
        flaps: false,
        leads: 5,
    },
    Line {
        name: "in any order, and twice",
        way: 6,
        packet: usize::MAX,
        gap: 1,
        is_loose: true,
        flaps: false,
        leads: 4 * 15 + 1,
    },
    Line {
        name: "a cable that breaks and heals all the time",
        way: 2,
        packet: usize::MAX,
        gap: 1,
        is_loose: false,
        flaps: true,
        leads: i64::MAX,
    },
];

/// Some spans of a story in which something is out: (its first period, the first one behind it), in their order and apart.
fn spans(rng: &mut SplitMix64, count: u64, longest: u64) -> Vec<(u64, u64)> {
    let part = RUNS / count.max(1);
    (0..count)
        .map(|n| {
            let from = n * part + 20 + rng.next_u64() % (part / 4);
            (from, from + 2 + rng.next_u64() % longest)
        })
        .collect()
}

/// The span of `spans` in which `at` lies.
fn within(spans: &[(u64, u64)], at: u64) -> Option<(u64, u64)> {
    spans
        .iter()
        .copied()
        .find(|(from, to)| (*from..*to).contains(&at))
}

/// A word that the orchestrator sent and whose acknowledgement it did not hear yet.
#[derive(Clone, Copy, Debug)]
struct Sent {
    tick: u64,
    weight: usize,
    /// The period in which it comes; for a word that came: the one in which its acknowledgement is back.
    at: u64,
    came: bool,
}

/// ★ THE ORCHESTRATOR'S SIDE OF A LINE, as the game has it: its outbox with the ticks of the words in it, and what its transport holds
/// for the follower.
#[derive(Default)]
struct Sender {
    outbox: OutboundBox,
    said: Vec<u64>,
    sent: Vec<Sent>,
}

impl Sender {
    /// The schedule of the orchestrator's tick: it says the word of the tick `tick`, or it does not, as the outbox has it.
    fn says(&mut self, tick: u64) {
        let before = self.outbox.0.len();
        self.outbox
            .push_clock(&mut std::iter::once(FOLLOWER), &flow(tick));
        let is_said = self.outbox.0.len() > before;
        self.said.extend(is_said.then_some(tick));
    }

    /// The acknowledgements that are back at the period `now` count, whether the orchestrator takes a tick or not.
    fn hears(&mut self, now: u64) {
        self.sent.retain(|sent| !(sent.came & (sent.at <= now)));
    }

    /// The flush at the period `now`: each word of the outbox goes and comes at `comes`, and what waits is counted again.
    fn flushes(&mut self, now: u64, comes: &mut dyn FnMut() -> u64) {
        self.hears(now);
        let frames = std::mem::take(&mut self.outbox.0).into_iter();
        for (tick, (_, _, bytes, _)) in self.said.drain(..).zip(frames) {
            self.sent.push(Sent {
                tick,
                weight: bytes.len() + WAITING_FRAME_BYTES,
                at: comes(),
                came: false,
            });
        }
        let waits: usize = self.sent.iter().map(|sent| sent.weight).sum();
        self.outbox.count_clock(&|_| waits);
    }
}

/// What a story read: by how many ticks the lease clock was behind the universe at most, by how many it was behind and ahead of it at
/// most where all was well for [`CALM`] periods, in how many of those periods it read nothing, and in how many ticks it read anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Read {
    behind: i64,
    calm_behind: i64,
    calm_ahead: i64,
    calm_unknown: u64,
    ticks: u64,
}

/// ★ ONE RANDOM STORY of the orchestrator's clock, its outbox, the line, and a computer that follows it, all with the shipped bounds.
/// The line is out up to three times, for up to 200 periods, for the words and for their acknowledgements; `line` says how it brings
/// them. The follower hangs up to three times, for up to 90 periods, and starts again up to twice: a new program with no memory, to
/// which each word comes that its last life did not acknowledge. The orchestrator hangs up to twice, for up to 300 periods, so it loses
/// time where its reserve does not hold; in each second story its words wait for its disk and go out with its next tick. With
/// `restarts` it also dies once and starts again up to 40 periods later, ahead of the time that it lost by one reserve at most, and what
/// waited in its outbox and in its transport is gone.
fn story(seed: u64, line: Line, restarts: bool) -> Read {
    let mut rng = SplitMix64::new(seed);
    let mut out = |most: u64, longest: u64| {
        let count = rng.next_u64() % (most + 1);
        spans(&mut rng, count, longest)
    };
    let (cuts, hangs, stands) = (out(3, 200), out(3, 90), out(2, 300));
    let births = out(2, 1);
    let flaps = if line.flaps {
        spans(&mut rng, 60, 40)
    } else {
        vec![]
    };
    let dies = if restarts {
        spans(&mut rng, 1, 40)
    } else {
        vec![]
    };
    let parks = seed.is_multiple_of(2);
    let reserve = |start: u64| {
        let start = UniverseTick(start);
        let (mut clock, ClockAction::ReserveCeiling(next)) =
            CeilingClock::recover(EPOCH, start, GAME).expect("a reserve");
        clock.confirm_ceiling(next).expect("on the disk");
        clock
    };
    // When something that leaves at `at` comes: it waits for the end of each cut, and then for a way.
    let mut way = |at: u64| {
        let mut comes = at + rng.next_u64() % (line.way + 1);
        while let Some((_, heals)) = within(&cuts, comes).or(within(&flaps, comes)) {
            comes = heals + rng.next_u64() % 3;
        }
        comes
    };
    let mut chance = SplitMix64::new(seed ^ 0x5eed);
    let mut clock = reserve(1_000);
    let mut sender = Sender::default();
    let (mut spoke, mut ticked, mut last_way, mut troubled, mut packet) = (0, 0, 0, 0, 0);
    let mut follower = Follower::new();
    let mut read = Read {
        behind: i64::MIN,
        calm_behind: i64::MIN,
        calm_ahead: i64::MIN,
        calm_unknown: 0,
        ticks: 0,
    };
    for now in 1..=RUNS {
        // The orchestrator's tick: in each second story its last words go out first, when its disk has them.
        let died = dies.iter().any(|(from, _)| *from == now);
        if died {
            sender = Sender::default();
        }
        if within(&dies, now).is_none() & within(&stands, now).is_none() {
            let started = dies.iter().any(|(_, back)| *back == now);
            if started {
                clock = reserve(clock.confirmed_ceiling().0);
            }
            let mut comes = || {
                last_way = way(now).max(if line.is_loose { 0 } else { last_way });
                last_way
            };
            if parks {
                sender.flushes(now, &mut comes);
            }
            let passed = if started { 1 } else { now - spoke };
            let (at, action) = clock.advance_by(passed).expect("time is left");
            if let Some(ClockAction::ReserveCeiling(next)) = action {
                clock.confirm_ceiling(next).expect("on the disk");
            }
            spoke = now;
            sender.says(at.0);
            if !parks {
                sender.flushes(now, &mut comes);
            }
        }
        let is_out = [&cuts, &hangs, &stands, &dies, &births]
            .into_iter()
            .any(|spans| within(spans, now).is_some());
        troubled = if is_out { now } else { troubled };
        // The follower's tick.
        if within(&hangs, now).is_some() {
            continue;
        }
        if births.iter().any(|(from, _)| *from == now) {
            follower = Follower::new();
            sender.hears(now);
            // Its last life took these words, and nobody heard that it did.
            for sent in &mut sender.sent {
                sent.at = if sent.came { way(now) } else { sent.at };
                sent.came = false;
            }
            ticked = now - 1;
        }
        let room = if now >= packet { line.packet } else { 0 };
        let mut heard = Vec::new();
        let due = sender.sent.iter_mut();
        let due = due.filter(|sent| !sent.came & (sent.at <= now)).take(room);
        for sent in due {
            heard.push(sent.tick);
            (sent.came, sent.at) = (true, way(now + 1));
        }
        if !heard.is_empty() {
            packet = now + 1 + chance.next_u64() % line.gap;
        }
        if line.is_loose {
            // Any order, and each fifth word comes once more at the end of the tick.
            let turn = usize::try_from(chance.next_u64() % 4).expect("a turn");
            let long = heard.len().max(1);
            heard.rotate_left(turn % long);
            let again: Vec<u64> = heard
                .iter()
                .copied()
                .filter(|_| chance.next_u64().is_multiple_of(5))
                .collect();
            heard.extend(again);
        }
        let (leases, _) = follower.tick(now - ticked, heard);
        ticked = now;
        let is_calm = now > troubled + CALM;
        let behind = leases.map(|tick| clock.now().0 as i64 - tick as i64);
        let calm = behind.filter(|_| is_calm);
        read.behind = read.behind.max(behind.unwrap_or(i64::MIN));
        read.calm_behind = read.calm_behind.max(calm.unwrap_or(i64::MIN));
        read.calm_ahead = read.calm_ahead.max(calm.map_or(i64::MIN, |behind| -behind));
        read.calm_unknown += u64::from(is_calm & behind.is_none());
        read.ticks += u64::from(behind.is_some());
    }
    read
}

/// ★ G-LEASE-READ 4, THE LEASE CLOCK AND THE UNIVERSE, in 300 random stories ([`story`]) of six kinds of line ([`LINES`]). Required:
/// - the lease clock is never behind the universe, in no tick, however slowly a line brings its words, in whatever order, and whoever
///   starts again; where the orchestrator starts again within a story, it is behind by one reserve of its clock (57 ticks) at most,
///   because that clock goes ahead by up to that much in no time, and its word has a way to go;
/// - where all was well for [`CALM`] periods it is not behind there either, it knows where the universe is, and it is ahead of it by no
///   more than [`Line::leads`], whatever the orchestrator lost before.
///
/// D-3 leaves 79 ticks between the moment in which a holder stops and the one in which another computer can have its realm, and the
/// reserve stands under them.
///
/// PREDICTED before the rule of the causes: FAILS on each line: a computer that starts again takes its last life's words for new ones,
/// and a line with a backlog takes the clock back.
#[test]
fn g_lease_read_4_the_lease_clock_is_never_behind_the_universe() {
    let mut wrong = Vec::new();
    for line in LINES {
        for (restarts, most) in [(false, 0), (true, GAME.window_ticks as i64)] {
            let reads: Vec<(u64, Read)> = (0..25)
                .map(|seed| (seed, story(seed, line, restarts)))
                .collect();
            let is_wrong = |read: &Read| {
                (read.behind > most)
                    | (read.calm_behind > 0)
                    | (read.calm_ahead > line.leads)
                    | (read.calm_unknown > 0)
            };
            let bad = reads.iter().filter(|(_, read)| is_wrong(read));
            let bad: Vec<(u64, Read)> = bad.copied().collect();
            let ticks: u64 = reads.iter().map(|(_, read)| read.ticks).sum();
            let of = |part: fn(&Read) -> i64| reads.iter().map(|(_, read)| part(read)).max();
            println!(
                "[G-LEASE-READ 4] reading, {}, restarts {restarts}: behind {:?}, in a calm stretch {:?} behind and {:?} ahead, \
                 {ticks} ticks, {} stories wrong, the first ones {:?}",
                line.name,
                of(|read| read.behind),
                of(|read| read.calm_behind),
                of(|read| read.calm_ahead),
                bad.len(),
                &bad[..bad.len().min(2)],
            );
            wrong.extend((!bad.is_empty()).then_some((line.name, restarts, bad.len())));
            assert!(ticks > 45_000, "{} {ticks} ticks were read", line.name);
        }
    }
    assert_eq!(
        wrong,
        [],
        "[G-LEASE-READ 4] the lines, whether the orchestrator starts again, and how many of 25 stories are wrong"
    );
}

/// ★ G-LEASE-READ 5, A LINE THAT STAYS LATE. (It was the limit of the form before this one, pinned: such a line took the clock back by
/// all that waited in it.) The line is out from the own tick 11 to 110, and behind the heal it brings one word in each tick for good.
/// The orchestrator says its next word only where fewer than four of them wait, so four words wait in the cut and no more, and behind
/// the fourth one the words are new again: each of them was said two ticks before it comes, at the earliest. Required, exact: the lease
/// clock reads `1 005 + k` in each tick `k` from the fifth one to the tick 114, and `1 003 + k` from there on, three ticks ahead.
///
/// PREDICTED before the rule of the causes: FAILS: the orchestrator says a hundred words into the cut, and the twentieth late one takes
/// the clock back.
#[test]
fn g_lease_read_5_a_line_that_stays_late_takes_nothing_back() {
    let mut follower = Follower::new();
    let mut sender = Sender::default();
    let (mut leases, mut late) = (Vec::new(), 0);
    for own in 1..=240_u64 {
        sender.says(1_000 + own);
        sender.flushes(own, &mut || own);
        let is_out = (11..=110).contains(&own);
        let next = sender.sent.iter_mut().filter(|sent| !sent.came & !is_out);
        let heard: Option<&mut Sent> = next.take(1).next();
        let heard = heard.map(|sent| {
            (sent.came, sent.at) = (true, own + 1);
            sent.tick
        });
        let waited = heard.map_or(0, |tick| 1_000 + own - tick);
        late = if own > 114 { waited.max(late) } else { late };
        leases.push(follower.tick(1, heard).0);
    }
    let leads = |own: u64| if own > 114 { 3 } else { 5 };
    let exact: Vec<Option<u64>> = (1..=240)
        .map(|own| (own > 4).then_some(1_000 + own + leads(own)))
        .collect();
    assert_eq!(
        (leases, late),
        (exact, 2),
        "[G-LEASE-READ 5] the lease clock in each tick, and how old a word was at most behind the tick 114"
    );
}

/// ★ G-LEASE-READ 6, A COMPUTER THAT STARTS AGAIN UNDER ITS OLD NUMBER. Four words of its last life wait in the line, from the ticks
/// 1 001 to 1 004, and the universe is at `1 300 + k` in its new own tick `k`. The four come in its first tick, and the next word is one
/// of the tick 1 304, in its fourth tick. Required, exact: it does not know where the universe is before that word, and reads
/// `1 304 + k` from there on: four ticks ahead.
///
/// **Example.** The machine of the planet's computer loses its power, and another machine runs the planet. The first one comes back and
/// asks for the planet. The line still holds an answer to its last life: "the planet is yours". Four old words of the clock come with
/// it, and by them the answer would be fresh.
///
/// PREDICTED before the rule of the causes: FAILS: the first tick reads 1 004, 297 ticks behind the universe.
#[test]
fn g_lease_read_6_the_words_of_the_last_life_say_nothing() {
    let mut follower = Follower::new();
    let leases: Vec<Option<u64>> = (1..=10_u64)
        .map(|own| {
            let heard = match own {
                1 => 1_001..1_005,
                2 | 3 => 0..0,
                _ => 1_300 + own..1_301 + own,
            };
            follower.tick(1, heard).0
        })
        .collect();
    let exact: Vec<Option<u64>> = (1..=10)
        .map(|own| (own > 3).then_some(1_304 + own))
        .collect();
    assert_eq!(
        leases, exact,
        "[G-LEASE-READ 6] the lease clock in each tick of the new life"
    );
}

/// ★ G-LEASE-READ 7, A MACHINE THAT STANDS WITH ITS OWN CLOCK: it is suspended for 200 periods behind its own tick 20, and nobody tells
/// its next tick that time passed. The four words that waited come in that tick, and the next one three ticks later, 223 ticks of the
/// universe behind the last one before the stand. Required, exact:
/// - until then nothing says that time passed: its own time goes on by one in each tick;
/// - at that word its own time goes on by the stand less one reserve of the orchestrator's clock (143 periods), because an orchestrator
///   that starts again goes ahead by so much and no more. So each lease that it holds is that much older;
/// - the lease clock is ahead of the universe there, and five words later it leads it by five ticks again.
///
/// **Example.** The laptop that runs the planet's computer sleeps for ten seconds, and another machine takes the planet. The laptop
/// wakes. Three ticks later it knows that its lease is old, and it holds nothing until it has asked.
///
/// PREDICTED before the rule of the causes: FAILS: its own time goes on by one in each tick for good.
#[test]
fn g_lease_read_7_a_machine_that_stood_learns_it_from_a_word() {
    let mut follower = Follower::new();
    let ticks: Vec<(u64, Option<u64>)> = (1..=40_u64)
        .map(|own| {
            let heard = match own {
                ..=20 => 1_000 + own..1_001 + own,
                21 => 1_021..1_025,
                22 | 23 => 0..0,
                _ => 1_200 + own..1_201 + own,
            };
            let leases = follower.tick(1, heard).0;
            (follower.own_time(), leases)
        })
        .collect();
    let at = |own: usize| ticks[own - 1];
    // At the own tick 24 the universe is at 1 224, and the clock reads 1 029: 195 ticks less, 57 of which a new start can explain.
    let stood = 195 - 57;
    assert_eq!(
        [20, 23, 24, 28, 29, 40].map(at),
        [
            (20, Some(1_025)),
            (23, Some(1_028)),
            (24 + stood, Some(1_224 + 24 + stood - 20)),
            (28 + stood, Some(1_224 + 28 + stood - 20)),
            (29 + stood, Some(1_234)),
            (40 + stood, Some(1_245)),
        ],
        "[G-LEASE-READ 7] its own time and the lease clock, before the stand, behind it, at the word, and four, five and 16 ticks later"
    );
}
