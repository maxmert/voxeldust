//! ★ THE OLD PICTURE GOES ON UNTIL THE NEW ONE TAKES ITS PLACE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b):
//! the gates of what a player's client is told while the player is handed over from one computer to another.
//!
//! The story ([`super::story`]) plays the computers of the world. This file plays the hand-over beside them, word by word,
//! as the game does: the orchestrator's saga says each step when the answer to the one before has come, says it again
//! after 8 ticks without an answer, and takes a prepare back after 24; the new computer has the player some ticks behind
//! the commit, says the player's row from that tick on, and says "the player is here" as the last word of that tick; the
//! old computer's copy goes on for some ticks.
//!
//! **Example.** A player walks from System 7 into a hull that flies by. The client gets the star system's picture in each
//! tick up to the one in which the hull's computer said the player's first row, and in that same tick the hull's own
//! picture. Before, the client got no picture of anything for a quarter of a second, and all of the sky stood still.

use super::story::{
    BEAT, COPY_LASTS, COPY_TICKS, GALAXY, Line, NEAR, Said, Story, frame_in, player_of, said_to,
    ship,
};
use super::*;

/// The walker in System 7, and the pilot of the fourth hull, which flies there.
const WALKER: NodeId = NodeId(100_005);
const PILOT: NodeId = NodeId(100_006);

/// A hull that nobody stands in, so no picture of its inside is open at the gateway.
const EMPTY_HULL: u64 = 3;

/// A quiet beat before each hand-over, and the tick in which the hand-over's first word comes.
const QUIET: u64 = 30;
const PREPARES: u64 = 42;

/// After how many ticks the orchestrator says a word again, and after how many it takes a prepare back.
const AGAIN: u64 = 8;
const GIVES_UP: u64 = 24;

/// One hand-over of a player, as the orchestrator and the new computer say it to the gateway.
struct HandOver {
    client: NodeId,
    from: RealmId,
    to: RealmId,
    /// The next step of the saga and the tick in which its word goes out.
    step: usize,
    due: u64,
    /// How many ticks behind the commit the new computer has the player, and how many of the player's first rows the line
    /// loses.
    takes: u64,
    loses: u64,
    /// The ticks of what happened: the answer to the prepare, the commit, the arrival, the end of a prepare without one.
    is_ready: Option<u64>,
    commits: Option<u64>,
    arrives: Option<u64>,
    is_taken_back: Option<u64>,
    releases: Option<u64>,
}

impl HandOver {
    fn new(client: NodeId, (from, to): (RealmId, RealmId), takes: u64) -> HandOver {
        HandOver {
            client,
            from,
            to,
            step: 0,
            due: PREPARES,
            takes,
            loses: 0,
            is_ready: None,
            commits: None,
            arrives: None,
            is_taken_back: None,
            releases: None,
        }
    }

    fn session(&self) -> SessionId {
        SessionId(u128::from(self.client.0))
    }

    /// The word of the saga's next step.
    fn word(&self, story: &Story) -> TransferControl {
        let (transfer, session) = (XFER, self.session());
        let (dest, new_fence) = (story.node_of(self.to), Fence(2));
        let subject = DirectoryKey::Entity(player_of(self.client));
        match self.step {
            0 => TransferControl::PrepareSubscribe {
                transfer,
                session,
                dest,
            },
            1 => TransferControl::RequestCut { transfer, session },
            2 => TransferControl::FreezeSource {
                transfer,
                session,
                marker_seq: 0,
                dest,
            },
            _ => TransferControl::CommitAuthority {
                transfer,
                session,
                new_fence,
                subject,
            },
        }
    }

    /// What the gateway hears of the hand-over in tick `at`.
    fn says(&mut self, story: &mut Story, at: u64) -> Vec<Inbound> {
        let mut words = Vec::new();
        let (transfer, session) = (XFER, self.session());
        if (self.step == 0) & (at == PREPARES + GIVES_UP) {
            (self.is_taken_back, self.due) = (Some(at), u64::MAX);
            let back = TransferControl::AbortTransfer { transfer, session };
            words.push(saga_cmd(back));
        }
        if self.due == at {
            self.due = at + AGAIN;
            words.push(saga_cmd(self.word(story)));
        }
        if self.commits.is_some_and(|commit| commit + self.takes == at) {
            self.arrives = Some(at);
            story.carries(at, self.client, self.to);
            // (The row of this tick comes before "the player is here"; the gateway gives it behind that word, rule 14.)
            story.loses_rows(self.to, at..at + self.loses);
            let here = ShardToGateway::SubscriptionReady {
                session,
                entity: player_of(self.client),
                frame: frame_in(self.to),
                realm_fence: Fence(1),
            };
            words.push(wire(story.node_of(self.to), MsgClass::Control, &here));
        }
        if self.releases == Some(at) {
            let src = story.node_of(self.from);
            words.push(saga_cmd(TransferControl::ReleaseSubscribe {
                transfer,
                session,
                src,
            }));
        }
        words
    }

    /// The orchestrator hears the gateway's answers of tick `at`; its next word comes two ticks later, and the commit's
    /// two more, for the source's record and the directory's write.
    fn hears(&mut self, at: u64, answers: Vec<TransferControlAck>) {
        for answer in answers {
            let step = match answer {
                TransferControlAck::Prepared { .. } => 0,
                TransferControlAck::CutConfirmed { .. } => 1,
                TransferControlAck::SourceFrozen { .. } => 2,
                TransferControlAck::Committed { .. } => 3,
                TransferControlAck::DeliveredToObservers { .. } => {
                    self.releases.get_or_insert(at + 2);
                    continue;
                }
                _ => continue,
            };
            if step != self.step {
                continue;
            }
            self.step += 1;
            self.due = at + 2 + 2 * u64::from(step == 2);
            match step {
                0 => self.is_ready = Some(at),
                3 => (self.commits, self.due) = (Some(at), u64::MAX),
                _ => {}
            }
        }
    }
}

/// One word of a tick to the client, with the age of its tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Shown {
    /// The whole picture in a realm's frame, of an epoch.
    Level(RealmId, u64),
    /// What changed in the picture of an epoch.
    Change(u64),
    /// The poses of an epoch, so many ticks old.
    Poses(u64, u64),
    /// The player's own row in a realm's frame, so many ticks old.
    Own(RealmId, u64),
}

/// What the client of `player` is shown in tick `at`, in the order that it was said; the parts of one picture are one.
fn shown_in(at: u64, player: EntityId, words: Vec<Said>) -> Vec<Shown> {
    let shown = words.into_iter().filter_map(|word| match word {
        Said::Control(ServerControlMsg::RealmRegistry {
            origin,
            origin_epoch,
            ..
        }) => Some(Shown::Level(origin, origin_epoch)),
        Said::Control(ServerControlMsg::RealmSceneDelta { origin_epoch, .. }) => {
            Some(Shown::Change(origin_epoch))
        }
        Said::Control(_) => None,
        Said::Poses(part) => Some(Shown::Poses(part.origin_epoch, at - part.universe_tick.0)),
        Said::Figures(figures) => {
            let mut rows = figures.entities.iter();
            let own = rows.find(|row| row.entity == player)?.pose;
            Some(Shown::Own(own.frame.realm(), at - own.universe_tick.0))
        }
    });
    let mut shown: Vec<Shown> = shown.collect();
    shown.dedup();
    shown
}

/// What each tick of a run showed the player's client, and which windows the gateway opened and closed in it.
struct Run {
    shown: BTreeMap<u64, Vec<Shown>>,
    /// The realms of each whole picture, by the tick in which it was said.
    named: BTreeMap<u64, BTreeSet<RealmId>>,
    opens: Vec<(u64, NodeId)>,
    closes: Vec<(u64, NodeId)>,
}

/// Run `story` with the hand-over `flight` for `ticks`, and let `happens` move the world before each of them.
fn run(
    (mut story, mut rig): (Story, Rig),
    flight: &mut HandOver,
    ticks: u64,
    mut happens: impl FnMut(&mut Story, u64),
) -> (Run, Rig) {
    let mut run = Run {
        shown: BTreeMap::new(),
        named: BTreeMap::new(),
        opens: Vec::new(),
        closes: Vec::new(),
    };
    for at in 1..=ticks {
        happens(&mut story, at);
        let beside = flight.says(&mut story, at);
        let known: BTreeSet<WindowId> = windows_of(&rig).collect();
        let sent = story.tick_with(&mut rig, at, beside);
        for (node, _, bytes) in &sent {
            match postcard::from_bytes::<GatewayToShard>(bytes) {
                Ok(GatewayToShard::WindowOpen { window, .. }) if !known.contains(&window) => {
                    run.opens.push((at, *node));
                }
                Ok(GatewayToShard::WindowClose { .. }) => run.closes.push((at, *node)),
                _ => {}
            }
        }
        let words = said_to(&sent, flight.client);
        for word in &words {
            if let Said::Control(ServerControlMsg::RealmRegistry { rows, .. }) = word {
                let named = rows.iter().map(|row| row.realm).collect();
                run.named.insert(at, named);
            }
        }
        let shown = shown_in(at, player_of(flight.client), words);
        run.shown.insert(at, shown);
        flight.hears(at, acks_to_orch(&sent));
    }
    (run, rig)
}

fn windows_of(rig: &Rig) -> impl Iterator<Item = WindowId> + '_ {
    let sessions = rig.world.resource::<GatewaySessions>();
    sessions.windows.all().map(|(id, _)| id)
}

/// The ticks of `ticks` in which the client was not shown the same as in the quiet tick at the same place of its beat: one
/// picture of the tick itself, and at the beat the whole of it.
fn unquiet(run: &Run, ticks: std::ops::Range<u64>) -> Vec<(u64, Vec<Shown>)> {
    let quiet = |at: u64| &run.shown[&(QUIET + at % BEAT)];
    let other = ticks.filter(|at| run.shown[at] != *quiet(*at));
    other.map(|at| (at, run.shown[&at].clone())).collect()
}

/// The two ways of a hand-over: into a hull that flies by, whose inside nobody watches yet; and out of a hull into the
/// star system round it, which is in the pilot's picture already.
const WAYS: [(NodeId, bool); 2] = [(WALKER, true), (PILOT, false)];

fn way((client, is_in): (NodeId, bool)) -> (NodeId, (RealmId, RealmId)) {
    let realms = if is_in {
        (NEAR, ship(EMPTY_HULL))
    } else {
        (ship(4), NEAR)
    };
    (client, realms)
}

/// ★ G-PICTURE-GOES-ON (§3.124 item 3b, rule 10; written before the build): the new computer takes the player 100 ticks
/// behind the commit, because its line is cut. For all this time the client is shown the old picture as in any quiet tick:
/// the poses of each tick, the player's own row, and the whole picture again at each beat.
///
/// PREDICTED before the build: FAILS on both ways, in each of the 100 ticks: from the commit on the client gets no picture.
#[test]
fn g_picture_goes_on_until_the_new_computer_has_the_player() {
    for ways in WAYS {
        let (client, realms) = way(ways);
        let mut flight = HandOver::new(client, realms, 100);
        let (run, _) = run(Story::new(1, Line::Script), &mut flight, 180, |_, _| {});
        let commit = flight.commits.expect("the hand-over commits");
        let arrives = flight.arrives.expect("the player arrives");
        let other = unquiet(&run, commit..arrives);
        assert_eq!(
            (other.first(), other.len()),
            (None, 0),
            "[G-PICTURE-GOES-ON] {realms:?}: the first tick of {commit} to {arrives} with another picture than {:?}, how many",
            run.shown[&(QUIET + commit % BEAT)]
        );
    }
}

/// ★ G-PICTURE-STANDS (§3.124 item 3b, the end of rule 10; found by M27 and written before the build): the new computer has
/// the player in time, but its line is 10 ticks late from the commit on, less than the ring of levels that the gateway
/// keeps. (8 before F8-17b, when the copy ended after 4 ticks.) The old computer hears that the player was taken over, lets the copy go on for some ticks, says that the player
/// left, and judges from then on what the others there can see: a parked hull leaves its list. Required, on the way into
/// a hull and into a planet:
/// - up to the copy's end each tick shows the old picture, as in any quiet tick;
/// - from then on the old picture stands: no poses and no change of it come, and where the beat says the whole of it again
///   it names the same realms;
/// - the new picture comes in the tick in which the new computer is heard with the player's own row.
///
/// PREDICTED before the build: FAILS on the first way: the poses go on behind the copy's end, and the parked hull leaves
/// the picture.
#[test]
fn g_picture_stands_when_the_player_s_copy_ended_and_the_next_computer_is_not_heard() {
    const LATE: u64 = COPY_LASTS + 1;
    let parked = ship(10);
    for to in [ship(EMPTY_HULL), RealmId::Planet(1)] {
        let mut flight = HandOver::new(WALKER, (NEAR, to), 5);
        let (mut story, rig) = Story::new(1, Line::Script);
        story.one_sees(NEAR, parked);
        // (The commit comes ten ticks behind the prepare's answer.)
        let slows = PREPARES + 10;
        let (run, _) = run((story, rig), &mut flight, 120, |story, at| {
            if at == slows {
                story.lags(to, LATE);
            }
        });
        let arrives = flight.arrives.expect("the player arrives");
        assert!((flight.is_ready < Some(slows)) & (slows < arrives));
        let ends = arrives + COPY_LASTS;
        let is_new = |words: &&Vec<Shown>| {
            let mut words = words.iter();
            words.any(|word| matches!(word, Shown::Level(realm, _) if *realm == to))
        };
        let turns = (ends..120).find(|at| is_new(&&run.shown[at]));
        assert_eq!(turns, Some(arrives + LATE), "{to:?}: the change");
        assert_eq!(unquiet(&run, PREPARES..ends), [], "{to:?}: up to the end");
        let stands = ends..arrives + LATE;
        let news = stands
            .clone()
            .flat_map(|at| run.shown[&at].iter().map(move |word| (at, *word)));
        let news = news.filter(|(_, word)| !matches!(word, Shown::Level(..)));
        assert_eq!(
            news.collect::<Vec<_>>(),
            [],
            "{to:?}: what goes on, {stands:?}"
        );
        let before = run
            .named
            .range(..ends)
            .next_back()
            .expect("a whole picture")
            .1;
        assert!(before.contains(&parked), "{to:?}: {before:?}");
        for (at, named) in run.named.range(stands) {
            assert_eq!(named, before, "{to:?}: the whole picture of tick {at}");
        }
    }
}

/// ★ G-PICTURE-READY (§3.124 item 3b, rules 8, 10 and 11; written before the build): a healthy hand-over.
/// - THE NEW PICTURE OPENS AT THE PREPARE, and the gateway answers "ready" when it hears the new computer: in the tick of
///   the prepare where it hears it already, one tick later where the prepare opened the first window there.
/// - THE CHANGE comes in the tick of the player's first own row in the new realm, and that tick shows both pictures: the old
///   one's poses first, then the whole new picture, then its poses, all of the same tick.
/// - Each other tick is a quiet one, before the change and behind it.
///
/// PREDICTED before the build: FAILS on both ways: the way in is answered at once, before any window is open there, and the
/// old picture ends at the commit.
#[test]
fn g_picture_ready_the_new_picture_waits_for_the_player_and_the_two_meet() {
    for ways in WAYS {
        let (client, realms) = way(ways);
        let mut flight = HandOver::new(client, realms, 5);
        let mut nodes = [NodeId(0); 2];
        let (run, _) = run(Story::new(1, Line::Script), &mut flight, 100, |story, _| {
            nodes = [realms.0, realms.1].map(|realm| story.node_of(realm));
        });
        let opened = run.opens.iter().find(|(_, node)| *node == nodes[1]);
        let opened = opened.expect("a window on the new realm").0;
        let answers = if ways.1 { PREPARES + 1 } else { PREPARES };
        assert_eq!(
            (flight.is_ready, opened == PREPARES),
            (Some(answers), ways.1),
            "[G-PICTURE-READY] {realms:?}: the tick of the answer, and whether the window opened at the prepare ({opened})"
        );
        let turn = flight.arrives.expect("the player arrives");
        let (from, to) = realms;
        let quiet = (QUIET..QUIET + BEAT).flat_map(|at| &run.shown[&at]);
        let epoch = quiet.copied().find_map(|word| match word {
            Shown::Level(realm, epoch) if realm == from => Some(epoch),
            _ => None,
        });
        let epoch = epoch.expect("a quiet beat says the whole picture");
        let at_the_turn = [
            Shown::Poses(epoch, 0),
            Shown::Level(to, epoch + 1),
            Shown::Poses(epoch + 1, 0),
        ];
        // (The two computers say the player's row in any order.)
        let (own, pictures) = run.shown[&turn].split_at(2);
        assert_eq!(
            (
                pictures,
                own.contains(&Shown::Own(from, 0)),
                own.contains(&Shown::Own(to, 0))
            ),
            (&at_the_turn[..], true, true),
            "[G-PICTURE-READY] {realms:?}: tick {turn}"
        );
        let before = unquiet(&run, PREPARES..turn);
        assert_eq!(
            before,
            [],
            "[G-PICTURE-READY] {realms:?}: before the change"
        );
        // Behind the change each tick shows the new picture, of its own tick.
        for at in turn + 1..=100 {
            let poses: Vec<&Shown> = run.shown[&at]
                .iter()
                .filter(|word| matches!(word, Shown::Poses(..)))
                .collect();
            assert_eq!(
                poses,
                [&Shown::Poses(epoch + 1, 0)],
                "[G-PICTURE-READY] {realms:?}: tick {at}"
            );
        }
    }
}

/// ★ G-PREPARE-DEAF, THE WAY IN (§3.124 item 3a, rule 8, as amended; written before the build): the hull's computer does
/// not speak. The gateway gives no answer to the prepare, however often it is said, so the saga takes the hand-over back
/// before its commit: the player keeps the old realm's picture in each tick and the stick stays where it was. The gateway
/// claims the hull's computer once and lets go of it, and closes the window that the prepare opened.
///
/// PREDICTED before the build: FAILS: the prepare is answered in its own tick, and the hand-over commits toward a computer
/// that nobody hears.
#[test]
fn g_prepare_deaf_a_computer_that_nobody_hears_gets_no_player() {
    let realms = (NEAR, ship(EMPTY_HULL));
    let mut flight = HandOver::new(WALKER, realms, 5);
    let (mut story, rig) = Story::new(1, Line::Script);
    story.stops(realms.1, 1_000);
    let [old, new] = [realms.0, realms.1].map(|realm| story.node_of(realm));
    let (run, rig) = run((story, rig), &mut flight, 100, |_, _| {});
    let session = flight.session();
    assert_eq!(
        (flight.is_ready, flight.commits, flight.is_taken_back),
        (None, None, Some(PREPARES + GIVES_UP)),
        "[G-PREPARE-DEAF] the answer, the commit and the end"
    );
    assert_eq!(unquiet(&run, PREPARES..100), []);
    let own = |ticks: &[(u64, NodeId)]| -> Vec<u64> {
        let own = ticks.iter().filter(|(_, node)| *node == new);
        own.map(|(at, _)| *at).collect()
    };
    assert_eq!(
        (own(&run.opens), own(&run.closes)),
        (vec![PREPARES], vec![PREPARES + GIVES_UP]),
        "[G-PREPARE-DEAF] the window on the hull"
    );
    assert_eq!(roster(&rig).get(&new), None);
    assert_eq!(homed_on(&rig, session), Some(old));
    let sessions = rig.world.resource::<GatewaySessions>();
    assert!(sessions.unanswered.is_empty(), "nobody waits for it");
}

/// ★ G-PREPARE-DEAF, A COMPUTER THAT HANGS (rule 8; written before the build): the galaxy round System 7 is in the
/// player's picture, but its computer said nothing for 20 ticks when the prepare comes, longer than one hold. The gateway
/// answers in the tick in which it speaks again.
///
/// PREDICTED before the build: FAILS: the prepare is answered in its own tick.
#[test]
fn g_prepare_deaf_a_computer_that_hangs_is_ready_when_it_speaks_again() {
    let mut flight = HandOver::new(WALKER, (NEAR, GALAXY), 5);
    let wakes = PREPARES + 10;
    let story = Story::new(1, Line::Script);
    let _ = run(story, &mut flight, 100, |story, at| {
        if at == PREPARES - 20 {
            story.stops(GALAXY, wakes);
        }
    });
    assert_eq!(flight.is_ready, Some(wakes));
}

/// ★ G-PREPARE-DEAF, A SLOW LINE (rule 8; written after a control showed that no gate held it): the words of the galaxy's
/// computer come ten ticks late, so the orchestrator says the prepare again before its answer. Required: the gateway answers
/// in the tick in which the galaxy's word of the first prepare's own tick comes. PREDICTED: PASSES; where a prepare that is
/// said again waits from its own tick on (the control t6), it FAILS: the hand-over is taken back.
///
/// **Example.** The galaxy's computer stands on another continent, 200 ms away. A player who flies out of System 7 is let in
/// 200 ms behind the prepare. Without the rule the player bounces at the edge of System 7 for good.
#[test]
fn g_prepare_deaf_a_computer_on_a_slow_line_answers_the_first_prepare() {
    let mut flight = HandOver::new(WALKER, (NEAR, GALAXY), 5);
    let (mut story, rig) = Story::new(1, Line::Script);
    story.lags(GALAXY, 10);
    let _ = run((story, rig), &mut flight, 100, |_, _| {});
    assert_eq!(flight.is_ready, Some(PREPARES + 10));
}

/// What one hand-over of G-SWAP-MEETS read: the last tick that the old picture shows, the first one that the new picture
/// shows, the tick of the player's first own row in the new realm, and how many ticks behind that row's coming the picture
/// changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Meets {
    old: u64,
    new: u64,
    own: u64,
    waited: u64,
}

fn meets(run: &Run, to: RealmId) -> Meets {
    let of = |at: u64, age: u64| at - age;
    let mut read = Meets {
        old: 0,
        new: 0,
        own: 0,
        waited: 0,
    };
    let (mut epoch, mut own_came) = (None, 0);
    for (at, words) in &run.shown {
        for word in words {
            match *word {
                Shown::Own(realm, age) if (realm == to) & (read.own == 0) => {
                    (read.own, own_came) = (of(*at, age), *at);
                }
                Shown::Level(realm, next) if (realm == to) & epoch.is_none() => {
                    (epoch, read.waited) = (Some(next), *at - own_came);
                }
                Shown::Poses(_, age) if epoch.is_none() => read.old = of(*at, age),
                Shown::Poses(_, age) if read.new == 0 => read.new = of(*at, age),
                _ => {}
            }
        }
    }
    read
}

/// In the tick in which the picture turned to `to`: the ages of the newest poses that the client got of it, and of the
/// player's own newest row there.
fn ages_at_the_turn(run: &Run, to: RealmId) -> Option<(u64, u64)> {
    let turns = |words: &Vec<Shown>| {
        let mut levels = words.iter().filter_map(|word| match word {
            Shown::Level(realm, epoch) if *realm == to => Some(*epoch),
            _ => None,
        });
        levels.next()
    };
    let turned = run
        .shown
        .values()
        .find_map(|words| Some((turns(words)?, words)));
    let (epoch, words) = turned?;
    let poses = words.iter().filter_map(|word| match word {
        Shown::Poses(of, age) if *of == epoch => Some(*age),
        _ => None,
    });
    let own = words.iter().filter_map(|word| match word {
        Shown::Own(realm, age) if *realm == to => Some(*age),
        _ => None,
    });
    poses.min().zip(own.min())
}

/// ★ G-SWAP-MEETS (§3.124 item 3b, rule 12; written before the build): on each way the old and the new computer are heard
/// nought to two ticks late, the new computer's words come nought to two ticks behind its levels, and the line loses the
/// player's first rows of some ticks. Required each time: the old picture shows the first tick of the new one and
/// the tick of the player's first own row there, so the client can change between two pictures of one instant; and the
/// change comes at most two ticks behind that row.
///
/// ★ RESTATED with rule 14: the row of the arrival's own tick is not lost any more where it comes before the word, so the
/// line loses it here as the first one. The gate's cases are those that the rules promise: the player's first own row is
/// heard at most so many ticks behind the arrival as the copy goes on behind it ([`COPY_TICKS`]). Where it comes later,
/// the old picture stands first (G-PICTURE-STANDS); RUN with a lag of two and two lost rows: the two pictures were one
/// tick apart in 3 of 18 hand-overs.
///
/// PREDICTED before the build: FAILS in each case: the old picture ends at the commit, some ticks before the new one
/// begins.
#[test]
fn g_swap_meets_the_old_picture_and_the_new_one_show_one_tick() {
    let mut wrong = Vec::new();
    let mut cases = 0;
    for ways in WAYS {
        for case in 0..(9 * 3 * (COPY_TICKS + 1)) {
            let [old_lag, new_lag, apart, lost] = [case % 3, case / 3 % 3, case / 9 % 3, case / 27];
            if new_lag + lost > COPY_TICKS {
                continue;
            }
            cases += 1;
            let (client, realms) = way(ways);
            let mut flight = HandOver::new(client, realms, 5);
            flight.loses = lost;
            let (mut story, mut rig) = Story::new(1, Line::Script);
            story.keeps(&mut rig, &[client]);
            story.lags(realms.0, old_lag);
            story.lags(realms.1, new_lag);
            story.comes_apart(realms.1, apart);
            let (run, _) = run((story, rig), &mut flight, 75, |_, _| {});
            let read = meets(&run, realms.1);
            let meets = (read.new > 0) & (read.old >= read.new.max(read.own));
            if !(meets & (read.waited <= 2)) {
                wrong.push(((ways.1, old_lag, new_lag, apart, lost), read));
            }
        }
    }
    assert_eq!(
        (wrong.first(), wrong.len(), cases),
        (None, 0, 432),
        "[G-SWAP-MEETS] the first wrong hand-over, how many, of how many"
    );
}

/// ★ G-SWAP-DEAD (rule 12; the end of the wait): the old realm's computer dies two ticks behind the commit, so its picture
/// never shows the tick of the player's first own row in the new realm. The change comes at most so many ticks behind that
/// row as two pictures may overlap, and one.
///
/// ★ THE NEW PICTURE IS AS NEW AS THE PLAYER IN IT (found on the real path, `long_hand_over_e2e`): out of the hull, where the
/// new chain does not hold the dead computer, the poses that come with the change reach the tick of the player's own
/// newest row. Example: a player floats off a planet at 30 km/s whose computer is not heard any more. With poses three
/// ticks older than the player's row, the client draws the planet 2 400 m beside the player for a frame.
///
/// PREDICTED before the build: PASSES, because the change waited for nothing. (FAILED AS WRITTEN: into the hull it waited
/// for one whole hold, because the dead computer is a part of the new chain too.) It FAILS where the new picture waits for
/// a tick that the old one never shows. The second claim PREDICTED red before its cure: the poses are some three ticks
/// older than the row.
#[test]
fn g_swap_dead_a_picture_that_stopped_holds_the_new_one_back_for_some_ticks() {
    for ways in WAYS {
        let (client, realms) = way(ways);
        let mut flight = HandOver::new(client, realms, 5);
        // (The commit comes ten ticks behind the prepare's answer.)
        let dies = PREPARES + 13;
        let (run, _) = run(
            Story::new(1, Line::Script),
            &mut flight,
            110,
            |story, at| {
                if at == dies {
                    story.stops(realms.0, 1_000);
                }
            },
        );
        let commit = flight.commits.expect("the hand-over commits");
        assert!(dies > commit, "[G-SWAP-DEAD] {commit}");
        let read = meets(&run, realms.1);
        assert!(
            (read.new > 0) & (read.waited <= COPY_TICKS + 1),
            "[G-SWAP-DEAD] {realms:?}: {read:?}"
        );
        let ages = ages_at_the_turn(&run, realms.1);
        let is_out = !ways.1;
        assert!(
            ages.is_some_and(|(poses, own)| (poses == own) | !is_out),
            "[G-SWAP-DEAD] {realms:?}: the ages of the poses and of the player's row at the change: {ages:?}"
        );
    }
}

/// ★ G-TAKEN-OVER (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b; FOUND by a review of the gateway's part; written
/// before the cure). System 7's computer dies, and another one takes the star system over. A pilot flies out of a hull into
/// System 7, and the picture turns there as fast as where nobody else stands in System 7; also where a walker is there,
/// whose figure went with the dead computer and whose session goes on.
///
/// RED on the text before: with the walker the pilot's picture never turned (the walker's session named the dead computer at
/// each tick, over the directory's own answer).
#[test]
fn g_taken_over_a_picture_turns_to_a_realm_that_another_computer_serves() {
    let turns = [vec![PILOT], vec![WALKER, PILOT]].map(|stay| {
        let mut flight = HandOver::new(PILOT, (ship(4), NEAR), 5);
        let (mut story, mut rig) = Story::new(1, Line::Script);
        story.keeps(&mut rig, &stay);
        let (mut own, mut turn): (Option<u64>, Option<u64>) = (None, None);
        for at in 1..=120 {
            if at == 10 {
                story.stops(NEAR, 20);
            }
            if at == 15 {
                story.is_taken_over(&mut rig, NEAR, NodeId(1_902));
            }
            let beside = flight.says(&mut story, at);
            let sent = story.tick_with(&mut rig, at, beside);
            let shown = shown_in(at, player_of(PILOT), said_to(&sent, PILOT));
            let is_own = |word: &Shown| matches!(word, Shown::Own(realm, _) if *realm == NEAR);
            let is_new = |word: &Shown| matches!(word, Shown::Level(realm, _) if *realm == NEAR);
            own = own.or(shown.iter().any(is_own).then_some(at));
            turn = turn.or(shown.iter().any(is_new).then_some(at));
            flight.hears(at, acks_to_orch(&sent));
        }
        own.zip(turn).map(|(own, turn)| turn - own)
    });
    assert_eq!(turns, [Some(0); 2]);
}

/// ★ G-TAKEN-OVER, WHO IS THERE ALREADY AND WHO LOGS IN: a pilot who flies in System 7 when its computer dies, and a player
/// who logs in there later, have each part of their sky, whether or not a walker of the dead computer still has a session.
///
/// RED on the text before: with the walker each of the two had one part of the sky alone, their own realm.
#[test]
fn g_taken_over_who_stays_at_a_dead_computer_takes_nobody_s_sky() {
    const NEWCOMER: NodeId = NodeId(100_050);
    let parts_of = |rig: &Rig, client: NodeId| {
        let sessions = rig.world.resource::<GatewaySessions>();
        let session = &sessions.by_session[&sessions.by_client[&client]];
        session.shadow.fold.as_ref().map(|fold| fold.fresh_levels)
    };
    let parts = [vec![PILOT], vec![WALKER, PILOT]].map(|stay| {
        let (mut story, mut rig) = Story::new(1, Line::Script);
        story.keeps(&mut rig, &stay);
        let mut pilot = None;
        for at in 1..=140 {
            if at == 30 {
                story.stops(NEAR, 70);
            }
            if at == 60 {
                story.is_taken_over(&mut rig, NEAR, NodeId(1_902));
            }
            if at == 90 {
                pilot = parts_of(&rig, PILOT);
                story.logs_in(&mut rig, at, NEWCOMER, NEAR);
            }
            let _ = story.tick(&mut rig, at);
        }
        [pilot, parts_of(&rig, NEWCOMER)]
    });
    assert_eq!(parts, [[Some(4), Some(3)]; 2]);
}

/// ★ G-LONG-OUT (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12; FOUND by a review; written before the
/// cure). The galaxy's computer is out for so long that no picture has its part any more, and a player steps into a hull.
/// The picture turns in the tick in which it turns with the galaxy: what the old picture lacks too is not waited for.
///
/// RED on the text before: the turn waited for a whole hold, 10 ticks here and 1 s in the game, and the player's view stood
/// still for that time, at each change of the realm while the galaxy was out.
#[test]
fn g_long_out_a_computer_that_both_pictures_lack_keeps_no_turn_waiting() {
    let realms = (NEAR, ship(EMPTY_HULL));
    let waited = [None, Some(PREPARES - 30)].map(|stops| {
        let mut flight = HandOver::new(WALKER, realms, 5);
        let story = Story::new(1, Line::Script);
        let (run, _) = run(story, &mut flight, 140, |story, at| {
            // (Out of the old picture 22 levels later, before the prepare.)
            if Some(at) == stops {
                story.stops(GALAXY, 1_000);
            }
        });
        let read = meets(&run, realms.1);
        (read.new > 0, read.waited)
    });
    assert_eq!(waited, [(true, 0); 2]);
}

/// ★ G-PREPARE-DEAF, THE THIRD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3a, rule 8; FOUND by a review; written
/// before the cure): the destination's computer fell silent a few ticks before the prepare. Nobody is sent there: the gateway
/// says "ready" when it hears that computer at the prepare's own tick or later.
///
/// RED on the text before, for each silence that is shorter than one hold: "ready" in the prepare's own tick, and then the
/// commit. The player's stick was dead until the re-home.
#[test]
fn g_prepare_deaf_a_computer_that_fell_silent_before_the_prepare_gets_no_player() {
    for silent in [1, 5, 10] {
        let mut flight = HandOver::new(WALKER, (NEAR, GALAXY), 5);
        let story = Story::new(1, Line::Script);
        let _ = run(story, &mut flight, 120, |story, at| {
            if at == PREPARES - silent {
                story.stops(GALAXY, 1_000);
            }
        });
        let ends = (flight.is_ready, flight.commits);
        assert_eq!(ends, (None, None), "silent since {silent} ticks");
    }
}
