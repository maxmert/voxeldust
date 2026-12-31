//! ★ A STORY OF MANY COMPUTERS AGAINST ONE GATEWAY (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): the rig of
//! the gates that read what each client was told.
//!
//! The story plays the computers of a small world: a galaxy of two star systems, planets, a moon, parked and flying
//! hulls. It answers each window that the gateway opens and states each realm's frame at each tick. A fixed draw lets
//! things happen: a look or a charter changes; a hull crosses between the two star systems with its pilot aboard; a
//! walker boards a hull and comes back; ★ a carrier flies out of a star system and back, with two shuttles in its hangar
//! ([`hangars`], F8-16c); ★ a parked hull flies off, or it lands (on each line since F8-17b, stage S5). On a calm line
//! ([`Line::Calm`]) a verdict also names a child or lets go of it. On a late line ([`Line::Late`]) the same happens, and
//! each computer is heard some
//! ticks late, so a picture stands at a tick that some windows have left behind. On a line that comes apart
//! ([`Line::Apart`]) each computer's words come some ticks behind its levels too: they are two lanes. On a bad line
//! ([`Line::Bad`]) a frame is lost, comes late or comes in parts, and a computer stops for a while. ★ On a line that is cut
//! ([`Line::Cut`]) nothing of what a computer says is heard for a while, and that computer works on. On a line with pauses
//! ([`Line::Pauses`]) the orchestrator is out from time to time: each session pauses and each computer stops, and they go
//! on one after the other; and a hull that crossed often turns back at once. In a script ([`Line::Script`]) nothing
//! happens but what the test does.
//!
//! ★ THERE ARE TWO CASTS ([`Cast`], F8-16c, rule C-6). In the second one players stand aboard the carrier, in its hangar and in the
//! galaxy, the carrier flies into either star system, a shuttle docks at any tick, and ships end and are built.
//!
//! ★ A COMPUTER SPEAKS AS A SHARD DOES (F8-15e; ★ RESTATED by F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)): ONCE TO EVERYBODY at this gateway, and
//! to those who look out of one realm what they need beside that ([`Story::says_on`]). On one lane goes its level, and to the lookers in each child the place of
//! that child. ★ THE LEVEL NAMES WHO MOVES of the children that one of the lists below names, and whoever moved until the gateway says a list that has the last
//! word about that one's row (stage S5; [`Open::level`]). On the other lane goes to each window of lookers the list of the realms in range; then to everybody the realm's own look, and of the children that
//! one of these lists names the charters, what each of them says of itself, and who stands still; and last to a window of lookers whose whole list came
//! the end of it. ★ A LIST COMES WHOLE AT THE OPEN, AND THEN WHAT CHANGES IN IT ALONE (stage S4t): who is in range, and who stands still. A whole one comes in
//! small parts, with its beginning and its end, and once in a while it comes again though nothing was lost. At a keep-alive the computer says the looks, the
//! charters and what its children say again, and ★ IT HOLDS THE NUMBER THAT THE GATEWAY SAYS AGAINST THE LIST THAT IT TOLD ([`Open::number_at`]).
//! ★ And at each tick it says the rows of the players who stand in its realm (F8-16a), and for some ticks
//! more those of a player who just left it ([`COPY_TICKS`]). ★ Where a hull crosses, the orchestrator says so to the gateway
//! in the same tick, and the computer of the realm that it left says nothing more to the lookers in it.
//!
//! The story remembers the world of the last ticks ([`Story::stood`]), so a gate can hold a picture against the world
//! itself and not against what the gateway made of it.
//!
//! **Example.** Two players fly aboard one hull: they share each fold, and one of them is told the same picture as the
//! other. Beside them a walker on the third planet boards a hull, and the walker's picture turns to the hull's frame.

use super::*;
use std::collections::VecDeque;
use std::ops::Range;
use vd_core::frame::FramePlacement;
use vd_core::glam::DQuat;
use vd_wire::held::{ListDigest, ListEntry};
use vd_wire::session_flow::{HopRow, seal_relay_statements};

/// The number that the environment of the build says, else `or`.
const fn number_of_the_build(said: Option<&str>, or: u64) -> u64 {
    let Some(said) = said else {
        return or;
    };
    let (digits, mut number, mut i) = (said.as_bytes(), 0, 0);
    while i < digits.len() {
        number = 10 * number + (digits[i] - b'0') as u64;
        i += 1;
    }
    number
}

/// ★ HOW MANY TICKS A SECOND A STORY HAS (F8-17b, ruling PH86; FOUND by a reader). A gateway of the game has 20 ticks a second with a beat of ten of them, or 50 with a beat of
/// 25. A story has 50 with a [`BEAT`] of ten, which no gateway of the game has: two pictures overlap there for eight ticks of a hold of 21, so it asks more of the rules than
/// both, and it holds more beats. A build with `VD_STORY_HZ=20`, or with `VD_STORY_BEAT=25`, tells the stories at the game's own numbers.
pub(super) const HZ: u32 = number_of_the_build(option_env!("VD_STORY_HZ"), 50) as u32;

/// For how many ticks of a story both realms show a thing past the word of the take-over.
pub(super) const COPY_TICKS: u64 = vd_wire::channels::copy_ticks(HZ);

/// The keep-alive beat of a story, in ticks: short, so a story of some hundred ticks holds many beats. ★ And longer than two pictures overlap ([`COPY_TICKS`]), as in the game, whose times stand in
/// one order (G-ORDER-OF-THE-BOUNDS; RESTATED with the overlap as a time, F8-17b: a beat of five ticks was shorter than that, so some rules were asked for what no gateway of the game can be asked).
pub(super) const BEAT: u64 = number_of_the_build(option_env!("VD_STORY_BEAT"), 10);

/// ★ A LINE'S LAG IS A TIME (F8-17b, ruling PH86; FOUND by a reader): so many ticks as `at_50` are at 50 ticks a second, and one at least. **Example.** Two computers whose words are
/// both late by five ticks of 50 in a second are a tenth of a second late, and at 20 ticks a second that is two ticks. Five there would be a quarter of a second: longer than two
/// pictures overlap, so no picture could turn.
pub(super) const fn lag_ticks(at_50: u64) -> u64 {
    let ticks = at_50 * HZ as u64 / 50;
    if ticks > 1 { ticks } else { 1 }
}

/// One hold of a story's gateway and a tick: a hull crosses once in this time at most, so the parts of a picture that one
/// crossing holds are not there any more when the next one comes. (On a line with pauses it can turn back at once.)
pub(super) const HOLD: u64 = 2 * BEAT + 2;

/// ★ The span of a ring of the gateway's words in ticks ([`WindowTuning::ring_span_ticks`]), and for how many ticks it knows who
/// left them ([`WindowTuning::silent_ttl_ticks`]).
pub(super) const RING: u64 = 2 * BEAT + 1;
const NOTED: u64 = 2 * RING;

/// For how many levels a look lives, and what a computer said of the inside of one of its children
/// ([`crate::window::WindowTuning::look_ttl_ticks`]).
const LOOK: u64 = 3 * BEAT + 1;

/// ★ How many names, or rows, one word of a list holds: few, so a list comes in several words. And in one keep-alive of so many the computer says a whole
/// list again, though nothing was lost (F8-17b, stage S4t).
const A_WORD: usize = 3;
const WHOLE_AGAIN: u64 = 16;

/// ★ For how many ticks a computer knows the number that a list had before ([`vd_sim::stub`]'s window life): one hold and two beats.
const LIFE: u64 = HOLD + 2 * BEAT + 1;

/// ★ For how many ticks a line is cut ([`Line::Cut`]): with the beat before it, less than a computer keeps a window of which it hears nothing.
pub(super) const CUTS: Range<u64> = 2..LIFE - BEAT;

/// How long an outage of the orchestrator can last on a line with pauses, in ticks.
pub(super) const OUTAGE: u64 = 60;

/// ★ A computer that says nothing for longer than so many ticks HANGS ([`Story::hangs_round`]): where a player's hull
/// crosses in that time, the gateway can come to the end of its hold before the new computer speaks.
const HANGS: u64 = 5;

/// For how many ticks a hull that came to a stop still counts as one that moves, at no speed (F8-16a): it rests behind that.
const SETTLES: u64 = 2;

/// ★ For how many ticks a computer can run round an outage while nobody tells the gateway (F8-16a): the computer that relays
/// its words stops within a beat and goes on within two, and the first words are on their way for two ticks.
const UNHEARD: i64 = 3 * BEAT as i64 + 2;

const UNIVERSE: RealmId = RealmId::Universe;
pub(super) const GALAXY: RealmId = RealmId::Galaxy(1);
pub(super) const NEAR: RealmId = RealmId::System(7);
const FAR: RealmId = RealmId::System(8);
pub(super) const THIRD: RealmId = RealmId::Planet(3);

/// The star systems of the story: they stand still in the galaxy, and each list names them.
pub(super) const STAR_SYSTEMS: [RealmId; 2] = [NEAR, FAR];

/// What the messages of a story go through, and with it what may happen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Line {
    /// Each frame comes whole and in its tick; the verdicts and the parked hulls change.
    Calm,
    /// As the calm line, with each computer heard nought to two ticks late, each one always by the same number.
    Late,
    /// As the late line, and each computer's words come up to three ticks behind its levels, always by the same number.
    Apart,
    /// As the late line, and each computer's levels come up to three ticks behind its words, always by the same number (F8-17b, stage S5).
    Behind,
    /// Frames are lost, late or cut in two; computers stop; the verdicts stand.
    Bad,
    /// ★ As the late line, and from time to time the line of one computer is cut, both ways ([`Story::is_cut_off`], [`CUTS`]). That computer works on: ships land, take
    /// off, and come into range in that time (F8-17b, stage S5).
    Cut,
    /// Each computer is heard up to one tick late, and its words up to one tick behind its levels. From time to time the
    /// orchestrator is out: everybody stands still, and goes on in a tick of their own.
    Pauses,
    /// Nothing happens by itself: the test moves the world.
    Script,
}

/// The radius of a planet with a solved ground, in metres: 1 216 nodes of 8 192 m along a cube's face. The terrain cuts
/// a stated radius to whole nodes, so an eye over a round one stands some ten kilometres higher than the test says.
pub(super) const GROUND_R_M: f64 = 1_216.0 * 8_192.0 * 2.0 / std::f64::consts::PI;

/// ★ How a pilot's push speeds a ship up and brakes it (F8-16a): it swings about its steady flight, so many metres to each side,
/// with so many radians a second. So its push is 50 m/s² at most, five times the home planet's pull, and a word that goes on
/// for five ticks stands up to 25 cm off.
const SWINGS_M: f64 = 200.0;
const SWINGS_RADPS: f64 = 0.5;

/// How many ticks of the world a story remembers: the longest outage and eight beats, and what a word can be older than its
/// picture ([`Story::ways_of`]). Behind an outage a picture goes on from the last ticks before it (F8-16a, rule 16).
const REMEMBERED: u64 = OUTAGE + 8 * BEAT + 2 * HOLD;

pub(super) fn ship(k: u64) -> RealmId {
    RealmId::Ship(EntityId(u128::from(1_000_000 + k)))
}

/// ★ Who is in a story.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Cast {
    /// The carrier flies between System 7 and the galaxy with nobody aboard, and a shuttle docks and takes off where the carrier is
    /// settled. No ship ends.
    First,
    /// ★ What the first cast never does (F8-16c, rule C-6; FOUND by an outside reader). The carrier has a higher number than its shuttles.
    /// It flies into either star system. One player is aboard, one stands in a shuttle in its hangar, and one drifts in the galaxy. A
    /// shuttle can dock right before the carrier flies off, and right behind that ([`DOCKS_LATE`]). It can end wherever it is, and then
    /// the next one is built in the hangar ([`BUILT`]). And three more ships end ([`ENDS`]).
    Second,
    /// ★ The first cast IN A BUSY WORLD (F8-17b, stages S5 and S6, ruling PH86; FOUND by an outside reader: only ships with nobody in them landed, no ship flew onto a planet, and people used
    /// one door). Each ship that somebody steers lands, rests and takes off again with whoever is aboard, and so does the carrier with its shuttles ([`Story::can_rest`]). The carrier flies
    /// onto the third planet too, and back. And players go through doors: into a ship beside, and out into the realm round the own one ([`Story::goes_through_a_door`]). (Nobody turns: no word
    /// tells a turn that begins or ends behind it, and the two other casts hold the turns.)
    Third,
    /// ★ The second cast in such a world.
    Fourth,
}

impl Cast {
    /// ★ The number of the carrier: the ship that flies out of System 7 with two shuttles in its hangar.
    const fn carrier(self) -> u64 {
        if self.is_second() { 40 } else { 6 }
    }

    /// The star systems that the carrier flies into.
    const fn systems(self) -> &'static [RealmId] {
        if self.is_second() {
            &STAR_SYSTEMS
        } else {
            &[NEAR]
        }
    }

    /// Whether somebody is aboard the carrier, and ships end and are built.
    const fn is_second(self) -> bool {
        matches!(self, Cast::Second | Cast::Fourth)
    }

    /// Whether everybody lands, rests and goes through doors.
    pub(super) const fn is_busy(self) -> bool {
        matches!(self, Cast::Third | Cast::Fourth)
    }
}

/// ★ The ships of the second cast that end, each with the realm that it flies in; and the shuttles that are built in its carrier's
/// hangar, each one behind the end of the one before.
const ENDS: [(u64, RealmId); 3] = [(18, NEAR), (19, FAR), (20, GALAXY)];
const BUILT: Range<u64> = 21..30;

/// ★ For how many ticks behind the carrier's crossing a shuttle can still dock in the second cast: the computer of the realm that the
/// carrier left asked for that docking while the carrier was there.
const DOCKS_LATE: u64 = 3;

/// ★ How fast the carrier turns, in degrees a second, and how fast a shuttle floats through its hangar, in metres a second: two
/// millimetres a tick, which a gate tells apart.
const CARRIER_TURNS_DPS: f64 = -40.0;
const FLOATS_MPS: f64 = 0.1;

/// ★ For how many ticks at least a ship with shuttles in it stays in a realm: a crossing holds the next one back for five.
const STAYS: u64 = 6;

/// ★ How many ticks behind a ship its next computer says at most what stands in it: that computer must hear first whose child
/// the ship is, and then what the ship's own computer says.
const INSIDE_LATEST: u64 = 6;

/// ★ The shuttle that is parked in the carrier's hangar; and the first one that floats through it, and takes off and docks again
/// ([`Story::docks`]).
const IN_THE_HANGAR: u64 = 7;
const FLOATS: u64 = 8;

/// The ships that stand still somewhere and fly off from time to time ([`Story::parks`]).
const PARKED: Range<u64> = 10..18;

/// ★ For how many ticks behind a crossing a picture can have the thing where it was: the orchestrator's note comes up to three ticks
/// late, and the tick of the crossing itself is one.
const NOTED_LATEST: u64 = 4;

/// ★ For how many ticks a picture stands at most where a player goes aboard a ship in the moment in which it flies over an edge (F8-17b). The computer behind the edge speaks to the new windows in the tick behind
/// the orchestrator's note at the latest, and the old picture goes on up to the crossing at least: a crossing that comes behind the end of the player's copy in the old realm finds the new picture there already,
/// made by the computer that the ship leaves.
pub(super) const STANDS_FOR: u64 = NOTED_LATEST + 1;

/// The place of the floating shuttle in the hangar when the story begins, or when it is built, and how it floats.
const FLOATS_FROM_M: f64 = 45.0;
const FLOATS_ALONG: DVec3 = DVec3::new(0.0, FLOATS_MPS, FLOATS_MPS / 4.0);

/// Whether `realm` is a ship that is on its way or stands in another ship: each one but those that park outside ([`PARKED`]).
pub(super) fn flies(realm: RealmId) -> bool {
    matches!(realm, RealmId::Ship(_)) & !lands(realm)
}

/// Whether `realm` is a ship that stands still somewhere and flies off from time to time.
pub(super) fn lands(realm: RealmId) -> bool {
    PARKED.map(ship).any(|parked| parked == realm)
}

/// The frame of a realm of the story.
pub(super) fn frame_in(realm: RealmId) -> FrameRef {
    match realm {
        RealmId::System(system_seed) => FrameRef::SystemSpace { system_seed },
        RealmId::Galaxy(galaxy_seed) => FrameRef::GalaxySpace { galaxy_seed },
        RealmId::Planet(planet_seed) => FrameRef::PlanetCentered { planet_seed },
        RealmId::Star(star_seed) => FrameRef::StarCentered { star_seed },
        RealmId::Ship(ship) => FrameRef::ShipLocal { ship },
        _ => FrameRef::UniverseSpace,
    }
}

/// The world of one tick, as the story had it.
pub(super) type World = BTreeMap<RealmId, Place>;

/// One realm of the story: where its parent holds it, and what it says about itself.
#[derive(Clone, Debug)]
pub(super) struct Place {
    pub(super) node: NodeId,
    pub(super) parent: Option<RealmId>,
    at_m: DVec3,
    pub(super) vel: DVec3,
    /// ★ How fast it turns about its own up axis, in radians a second (F8-16a): a pilot who holds the turn key. And how far it was
    /// turned when it began to move: a shuttle leaves a carrier that turns as it faces there, and turns on.
    turn_rps: f64,
    turned_rad: f64,
    /// ★ How far its pilot's push swings it about its steady flight, in metres ([`SWINGS_M`]); nought where nobody pushes. And how far it will, where it rests now.
    pub(super) swing_m: f64,
    pushes_m: f64,
    /// ★ Since which tick it moves as it does: when it took off, came to a stop or docked last.
    pub(super) since: u64,
    /// Whether its parent states it at each tick, or once.
    pub(super) moves: bool,
    /// ★ The first tick whose level names it (F8-16a; FOUND by a review): the next computer takes a hull up in one tick, and
    /// says it from the next one on. Between two computers nobody names a hull.
    named_from: u64,
    /// ★ The first tick in which its parent says what stands in it and how it looks ([`INSIDE_LATEST`]).
    relayed_from: u64,
    /// The number of its look: another number is another look.
    look: u64,
    /// The number of the charter that its parent states; none for a realm with no charter.
    charter: Option<u64>,
    /// The ticks in which its computer says nothing.
    sleeps: Range<u64>,
    /// ★ The ticks in which the line between its computer and the gateway is cut ([`Story::is_cut_off`]).
    cut: Range<u64>,
    /// How many ticks late its computer is heard.
    lag: u64,
    /// How many ticks its words come behind its levels, or its levels behind its words.
    apart: u64,
    waits: u64,
    /// The number of its solved ground; none for a realm with no ground.
    pub(super) ground: Option<u64>,
    /// ★ For how many ticks it stood still, because the computer of its parent paused, and for how many ticks its own
    /// computer paused so far ([`Story::stands_still`]).
    stood: u64,
    paused: u64,
}

impl Place {
    /// For how many seconds it moved at tick `at`, where `ahead` ticks more count than those in which it did.
    fn moved_s(&self, at: u64, ahead: i64) -> f64 {
        (at as f64 - self.stood as f64 + ahead as f64) / f64::from(HZ)
    }

    /// Where it stands in its parent's frame at tick `at`.
    pub(super) fn here(&self, at: u64) -> DVec3 {
        self.here_ahead(at, 0)
    }

    /// Where it would stand at tick `at` if it had moved for `ahead` ticks more ([`Story::instants_about`]).
    pub(super) fn here_ahead(&self, at: u64, ahead: i64) -> DVec3 {
        let moved_s = self.moved_s(at, ahead);
        self.at_m + self.vel * moved_s + self.swung(moved_s).0
    }

    /// How far the push swung it, and how fast it does.
    fn swung(&self, moved_s: f64) -> (DVec3, DVec3) {
        let (sin, cos) = (SWINGS_RADPS * moved_s).sin_cos();
        let along = DVec3::Y * self.swing_m;
        (along * sin, along * (SWINGS_RADPS * cos))
    }

    /// How fast it moves in its parent's frame at tick `at`.
    fn speed(&self, at: u64) -> DVec3 {
        self.vel + self.swung(self.moved_s(at, 0)).1
    }

    /// ★ Where its parent's word of the tick `said` has it at tick `at`: a word states no push, so it goes on, or back, with the
    /// speed that it says (F8-16a, rule 16).
    pub(super) fn goes_on(&self, said: u64, at: u64) -> DVec3 {
        self.here(said) + self.speed(said) * ((at as f64 - said as f64) / f64::from(HZ))
    }

    /// How it is turned in its parent's frame at tick `at`, if it had moved for `ahead` ticks more.
    pub(super) fn facing(&self, at: u64, ahead: i64) -> DQuat {
        DQuat::from_rotation_y(self.turned_rad + self.turn_rps * self.moved_s(at, ahead))
    }

    /// How far it turns in so many ticks, in radians.
    pub(super) fn turns_in(&self, ticks: u64) -> f64 {
        self.turn_rps.abs() * (ticks as f64 / f64::from(HZ))
    }

    /// The tick in which the gateway hears a word that its computer says in tick `at`. Where the line is cut, the word waits until it is back.
    fn word_comes(&self, at: u64) -> u64 {
        let leaves = if self.cut.contains(&at) {
            self.cut.end
        } else {
            at
        };
        leaves + self.lag + self.apart
    }

    /// It stands at `here` at tick `at` and moves with `vel` from there.
    fn goes_from(&mut self, at: u64, here: DVec3, vel: DVec3) {
        let moved_s = self.moved_s(at, 0);
        (self.at_m, self.vel) = (here - vel * moved_s - self.swung(moved_s).0, vel);
        self.since = at;
    }
}

/// One window as the computer behind it holds it, with what was said there last: its list, and on the one for everybody the realm's words too.
#[derive(Clone, Debug)]
struct Open {
    node: NodeId,
    scope: WindowScope,
    /// ★ ITS LIST AS IT WAS TOLD LAST (F8-17b, stage S4t): on the window for everybody who stands still, and where; on one of lookers whom they have in range.
    told: BTreeMap<RealmId, ListEntry>,
    /// The numbers that the list had, each with the tick in which the gateway hears the words that made it.
    numbers: VecDeque<(u64, u64)>,
    /// ★ The numbers that the list had before, each with the tick in which it got another one (stage S5). On the window for everybody: who moved in the last
    /// level; who moved while the gateway did not say yet that it knows the last word about its row, each one with the tick of that word; and whose row went while
    /// it stood ([`Open::level`]).
    had: VecDeque<(u64, u64)>,
    moved: BTreeSet<RealmId>,
    unproven: BTreeMap<RealmId, Option<u64>>,
    gone: BTreeMap<RealmId, u64>,
    /// Whether the whole list comes: at the open, and once in a while again.
    is_due: bool,
    bodies: BTreeMap<RealmId, u64>,
    relays: BTreeMap<RealmId, u64>,
    /// The children that the verdict of these lookers leaves out.
    unseen: BTreeSet<RealmId>,
}

/// What the computer says of a list in one tick: who comes into it, or stands elsewhere, and who goes; and whether that is the whole list.
struct ListSays {
    is_whole: bool,
    comes: Vec<RealmId>,
    goes: Vec<RealmId>,
}

/// The number of a list ([`vd_wire::held`]).
fn number_of(list: &BTreeMap<RealmId, ListEntry>) -> u64 {
    let digest: ListDigest = list.values().copied().collect();
    digest.number()
}

impl Open {
    /// The list is `now` from the tick `at` on: what the computer says of that, in words that the gateway hears in tick `heard_at`. None where nothing changed.
    fn follow(
        &mut self,
        now: BTreeMap<RealmId, ListEntry>,
        (at, heard_at): (u64, u64),
    ) -> Option<ListSays> {
        let is_whole = std::mem::take(&mut self.is_due);
        let is_told = |realm: &RealmId, entry: &ListEntry| self.told.get(realm) == Some(entry);
        let news = now.iter().filter(|(realm, entry)| !is_told(realm, entry));
        let news: BTreeSet<RealmId> = news.map(|(realm, _)| *realm).collect();
        let comes = now.keys().filter(|realm| is_whole | news.contains(realm));
        let comes: Vec<RealmId> = comes.copied().collect();
        let goes = self.told.keys().filter(|realm| !now.contains_key(realm));
        let goes: Vec<RealmId> = goes.copied().collect();
        if !is_whole & comes.is_empty() & goes.is_empty() {
            return None;
        }
        let (before, number) = (number_of(&self.told), number_of(&now));
        self.told = now;
        self.had.extend((before != number).then_some((before, at)));
        self.numbers.push_back((heard_at, number));
        for realm in news.iter().chain(&goes) {
            if let Some(said) = self.unproven.get_mut(realm) {
                *said = Some(at);
            } else if goes.contains(realm) {
                self.gone.insert(*realm, at);
            }
        }
        Some(ListSays {
            is_whole,
            comes,
            goes,
        })
    }

    /// The number of the list that the gateway holds in tick `at`: none before the first whole one came.
    fn number_at(&mut self, at: u64) -> Option<u64> {
        let is_heard = |told: &&(u64, u64)| told.0 <= at;
        while self.numbers.get(1).filter(is_heard).is_some() {
            self.numbers.pop_front();
        }
        self.numbers.front().filter(is_heard).map(|told| told.1)
    }

    /// ★ WHO IS IN THE LEVEL OF THE TICK `at` (F8-17b, stage S5): of the children `here` each one that `moves` and that is among the `named`, which this gateway hears
    /// of; and whoever moved while the gateway can hold another word about its row than the last one, until it says otherwise ([`Open::is_held`]). That one moved in
    /// the last level and stands now, or it flew off from where its row was told.
    ///
    /// **Example.** A freighter lands on the third planet beside the walker. The planet's computer says the freighter's row once, and names it in the levels for some
    /// ticks more. So whichever of the two comes first, the walker's picture never lacks the freighter.
    fn level(
        &mut self,
        at: u64,
        (named, here): (&BTreeSet<RealmId>, &BTreeSet<RealmId>),
        moves: impl Fn(&RealmId) -> bool,
    ) -> BTreeSet<RealmId> {
        let (moving, stand): (BTreeSet<RealmId>, BTreeSet<RealmId>) =
            here.iter().copied().partition(moves);
        for realm in &moving {
            let goes = self.told.contains_key(realm).then_some(at);
            let said = self.gone.remove(realm).max(goes);
            self.unproven.extend(said.map(|said| (*realm, Some(said))));
        }
        let heard = &moving & named;
        for realm in std::mem::replace(&mut self.moved, heard.clone()) {
            if stand.contains(&realm) {
                self.unproven.entry(realm).or_default();
            }
        }
        let waits = &stand & named;
        self.unproven
            .retain(|realm, said| said.is_some() | waits.contains(realm));
        let unproven: BTreeSet<RealmId> = self.unproven.keys().copied().collect();
        &heard | &(&unproven & here)
    }

    /// The gateway says in tick `at` that it holds the list of the number `held`: each word that it has is proven. Of two equal numbers the older one counts.
    fn is_held(&mut self, held: Option<u64>, at: u64) {
        self.had.retain(|(_, until)| until + LIFE >= at);
        let now = (number_of(&self.told), u64::MAX);
        let mut had = self.had.iter().copied().chain([now]);
        let until = had.find(|(number, _)| Some(*number) == held);
        let until = until.map_or(0, |(_, until)| until);
        self.unproven
            .retain(|_, said| said.is_none_or(|said| said >= until));
        self.gone.retain(|_, said| *said >= until);
    }
}

/// One word to a client, in the order in which the gateway said it.
#[derive(Clone, Debug, PartialEq)]
pub(super) enum Said {
    Control(ServerControlMsg),
    /// One part of a picture's tick.
    Poses(RealmSnapshotDatagram),
    /// One frame of the players in a realm.
    Figures(SnapshotDatagram),
}

/// What `sent` says to `client`, in the order in which the gateway said it.
pub(super) fn said_to(sent: &[(NodeId, MsgClass, Vec<u8>)], client: NodeId) -> Vec<Said> {
    let own = sent.iter().filter(|(to, ..)| *to == client);
    let read = own.filter_map(|(_, class, bytes)| match class {
        MsgClass::Control => Some(Said::Control(decoded(bytes))),
        MsgClass::RealmSnapshot => Some(Said::Poses(decoded(bytes))),
        MsgClass::Snapshot => Some(Said::Figures(decoded(bytes))),
        _ => None,
    });
    read.collect()
}

fn decoded<T: serde::de::DeserializeOwned>(bytes: &[u8]) -> T {
    postcard::from_bytes(bytes).expect("the gateway says words that a client reads")
}

/// The player behind `client`.
pub(super) fn player_of(client: NodeId) -> EntityId {
    EntityId(u128::from(client.0))
}

/// A message on its way to the gateway.
struct Word {
    /// The tick in which the gateway hears it.
    at: u64,
    message: Inbound,
    /// The window that it is for, and what it says of that window's opening.
    window: WindowId,
    tells: Tells,
    /// Where it is a level: who moves in it.
    movers: Option<Movers>,
}

/// Who moves in one level; in a level of an inside, who stands still there too.
#[derive(Clone)]
struct Movers {
    /// The child whose inside the level is; none for the author's own level.
    inside: Option<RealmId>,
    names: Vec<RealmId>,
    /// The tick of the level, and for how many ticks its author's computer had paused then.
    at: u64,
    paused: u64,
}

/// What a message says of its window.
enum Tells {
    /// By the list of a tick: who is in range now, and who is it no more.
    Range(u64, Vec<RealmId>, Vec<RealmId>),
    /// Where the lookers' realm stands at a tick.
    Stands(u64),
    /// From a tick on: who stands still no more, and who does since then, or elsewhere.
    Still(u64, Vec<RealmId>, Vec<RealmId>),
    /// The lookers' whole list of a tick is over, and with the first one their opening: all that it asks for was said. Whom the list let go of with that.
    Ends(u64, Vec<RealmId>),
    /// The orchestrator's note of a tick: in which realm a hull is.
    Where(u64, RealmId, RealmId),
    Other,
}

/// What the gateway heard on one window, by the messages as they came. ★ A window of lookers has the first four of these, and the one for everybody the others
/// (F8-17b, rule (n)); [`Looks`] reads the two as one.
#[derive(Default)]
struct Heard {
    in_range: BTreeSet<RealmId>,
    /// ★ The tick of the list that named each of them first; nought for whom the first list names ([`Story::is_listed_at`]).
    listed: BTreeMap<RealmId, u64>,
    /// ★ Whom the list let go of, with the newest tick of the window then; none before the first one ([`Looks::shows`]).
    let_go: BTreeMap<RealmId, Option<u64>>,
    /// ★ The tick from which on the window counts: the one of its first whole list. Nought where it said one hold of its ticks before.
    opened_at: Option<u64>,
    /// The last ticks of the window: those of which the place of the lookers' realm came. For those who stand in the realm itself, each tick that the realm said.
    ticks: BTreeSet<u64>,
    /// How each child was said to stand still, the newest statement last ([`Rests`]).
    still: BTreeMap<RealmId, Vec<Rests>>,
    /// The words of those who move, in each inside and among the author's own children.
    words: BTreeMap<Option<RealmId>, Moved>,
    /// ★ The last word of an inside whose child nobody named here yet ([`Heard::hears`]).
    waits: BTreeMap<RealmId, Movers>,
}

/// ★ How a child was said to stand still (RESTATED with stage S6 of F8-17b; before, no statement said since when): the first tick for which it does, nought where nobody knows that it ever moved; and
/// the tick from which on it does no more, if one was said.
#[derive(Clone, Copy)]
struct Rests {
    from: u64,
    until: Option<u64>,
}

impl Rests {
    /// Whether it stands there in the tick `at`.
    fn stands(&self, at: u64) -> bool {
        (self.from <= at) & self.until.is_none_or(|until| at < until)
    }
}

/// What a window heard of the movers of one realm.
#[derive(Default)]
struct Moved {
    /// The tick of the newest level, and for how many ticks its computer had paused then.
    at: u64,
    paused: u64,
    words: BTreeMap<RealmId, LastWord>,
    /// The tick of the newest word of each mover that had another one beside it: from there its turn is known.
    knew: BTreeMap<RealmId, u64>,
    /// ★ The levels of the last ticks, each with whom it names ([`Story::words_for`]): more of them than the gateway holds
    /// ([`Moved::ring`]). And the first tick of all.
    levels: BTreeMap<u64, Vec<RealmId>>,
    began: Option<u64>,
}

/// The last word that a window heard of one mover.
#[derive(Clone, Copy)]
struct LastWord {
    /// The tick of it.
    said: u64,
    /// Whether another word of the mover stands beside it, in the next level or in the one before, and no more than one hold off
    /// ([`crate::words::Beside::spin_of`]).
    is_beside: bool,
    /// The tick of the first level behind it that names the mover no more.
    out: Option<u64>,
    /// The tick in which the mover came, and the one word of the stay before, where it stood alone. (★ ADDED: a hull that
    /// turned back at once was in one word, out of two, and in the next one again. FOUND by the wide run.) And so it is with one word before
    /// a silence of more than one hold, and the first word behind it: the two tell no turn. (★ ADDED, FOUND by a wide run: a ship flew into a
    /// star system whose computer named it once and then hung.)
    came: u64,
    alone: Option<u64>,
}

impl LastWord {
    /// The first word of a mover who comes, or who comes back after the word `before`.
    fn first(said: u64, before: Option<&LastWord>) -> LastWord {
        let alone = before.filter(|before| !before.is_beside);
        LastWord {
            said,
            is_beside: false,
            out: None,
            came: said,
            alone: alone.map(|before| before.said),
        }
    }
}

impl Heard {
    /// The list lets go of `goes`, with the newest tick of the window now.
    fn lets_go_of(&mut self, goes: Vec<RealmId>) {
        let newest = self.ticks.last().copied();
        let goes = goes.into_iter().filter(|realm| self.in_range.remove(realm));
        self.let_go.extend(goes.map(|realm| (realm, newest)));
        let in_range = &self.in_range;
        self.listed.retain(|realm, _| in_range.contains(realm));
    }

    /// The list of the tick `at` names `comes`.
    fn names_in_range(&mut self, comes: Vec<RealmId>, at: u64) {
        let since = self.opened_at.map_or(0, |_| at);
        for realm in comes {
            self.in_range.insert(realm);
            self.listed.entry(realm).or_insert(since);
        }
    }

    /// ★ AN INSIDE THAT NOBODY RELAYED FOR LONGER THAN A LOOK LIVES left the picture, with all of its words: so many levels of
    /// the window came since ([`LOOK`]). It begins anew when it comes back. The ticks before the window's first level count as levels
    /// (★ CORRECTED; FOUND by a wide run: a hull flew off behind the first tick of a window).
    fn lets_go(&mut self) {
        let oldest = self.levels_ago(LOOK);
        self.words
            .retain(|inside, moved| inside.is_none() | (moved.at >= oldest));
    }

    /// The tick of the author's level that came `levels` levels before its newest one ([`window::WindowIngest::levels_ago`]). The ticks before
    /// the window's first level count as levels.
    fn levels_ago(&self, levels: u64) -> u64 {
        let own = self.words.get(&None);
        let newest = own.and_then(|own| own.levels.keys().next_back());
        newest.map_or(0, |newest| self.levels_before(*newest, levels))
    }

    /// The same before the last level up to the tick `at` (F8-17b, rule (q)).
    fn levels_before(&self, at: u64, levels: u64) -> u64 {
        let own = self.words.get(&None).into_iter();
        let ticks = own.flat_map(|own| own.levels.range(..=at).rev());
        let ticks: Vec<u64> = ticks.take(levels as usize + 1).map(|(at, _)| *at).collect();
        let before_the_first = levels + 1 - ticks.len() as u64;
        let first = ticks.last().map_or(at + 1, |first| *first);
        first.saturating_sub(before_the_first)
    }

    /// Whether the author names `child` now, as one that moves or as one that stands still. (★ One that stands still no more counts until the level of that tick is
    /// here, which says where it is: CORRECTED with stage S5 of F8-17b.)
    fn names(&self, child: RealmId) -> bool {
        let own = self.words.get(&None);
        let newest = own.and_then(|own| own.levels.iter().next_back());
        let at = newest.map(|(at, _)| *at);
        let moves = newest.is_some_and(|(_, names)| names.contains(&child));
        let stands = self.still.get(&child).and_then(|all| all.last());
        moves | stands.is_some_and(|rests| rests.until.is_none() | (rests.until > at))
    }

    /// The first tick in which the author named `child` no more, when it left last up to the tick `until`: of the levels that lack it, the first one behind the last one that names it; or the tick
    /// from which on it stood there no more.
    fn last_out(&self, child: RealmId, until: u64) -> Option<u64> {
        let left = self.words.get(&None).and_then(|own| {
            let mut out = None;
            for (at, names) in own.levels.range(..=until).rev() {
                let is_named = names.contains(&child);
                if is_named & out.is_some() {
                    return out;
                }
                out = (!is_named).then_some(*at);
            }
            None
        });
        let ended = self.still.get(&child).into_iter().flatten();
        let ended = ended.filter_map(|rests| rests.until);
        left.max(ended.filter(|out| *out <= until).max())
    }

    /// Whether `child` was said to stand still in the tick `at`.
    fn rested(&self, child: RealmId, at: u64) -> bool {
        let mut all = self.still.get(&child).into_iter().flatten();
        all.any(|rests| rests.stands(at))
    }

    /// Hear that `child` stands still, by a statement of the tick `at`. `stayed` says whether it moved since the statement before said that it stands there no more. ★ One that the levels knew as one that
    /// moves stands there from the statement on ([`crate::still::StillChildren::hear`]).
    fn rests(&mut self, child: RealmId, at: u64, stayed: bool) {
        // (The gateway knows who left for one silence before the level that came as many levels ago.)
        let known = self.levels_ago(NOTED).saturating_sub(NOTED);
        let moved = self.words.get(&None).is_some_and(|own| {
            let names = |names: &Vec<RealmId>| names.contains(&child);
            let left = own.levels.iter().rfind(|(_, level)| names(level));
            let out = left.map(|(last, _)| own.levels.range(last + 1..).next());
            out.is_some_and(|out| out.is_none_or(|(out, _)| *out > known))
        });
        let all = self.still.entry(child).or_default();
        match all.last_mut() {
            Some(last) if stayed | last.until.is_none() => last.until = None,
            last => {
                let from = if moved | last.is_some() { at } else { 0 };
                all.push(Rests { from, until: None });
            }
        }
        let old = all.len().saturating_sub(3);
        all.drain(..old);
    }

    /// ★ A whole list of these lookers is over, which their computer made in the tick `at`. With the first one the window counts, and no tick from before it is one of
    /// the window's any more (F8-17b, stage S5), but where the window said one hold of them ([`window::View::confirmed`]).
    fn opens(&mut self, at: u64) {
        if self.opened_at.is_none() {
            let counts = self.ticks.len() as u64 >= HOLD;
            let from = if counts { 0 } else { at };
            self.opened_at = Some(from);
            self.ticks.retain(|tick| *tick >= from);
        }
    }

    /// The window has the tick `at`.
    fn passes(&mut self, at: u64) {
        if Some(at) < self.opened_at {
            return;
        }
        self.ticks.insert(at);
        let newest = self.ticks.last().copied().unwrap_or(at);
        self.ticks.retain(|tick| tick + REMEMBERED >= newest);
    }

    /// Hear the level `level`. ★ What a child said of its inside waits until the author names the child, and of what waits the last word
    /// stays (F8-15a). One whom the author named a moment ago needs no more, and a word from before the window's first level neither
    /// (F8-16c, rule C-6).
    fn hears(&mut self, level: Movers) {
        if let Some(child) = level.inside {
            self.waits.insert(child, level);
        } else {
            self.words.entry(None).or_default().hear(level);
        }
        self.takes_who_waits();
    }

    fn takes_who_waits(&mut self) {
        for (child, level) in std::mem::take(&mut self.waits) {
            let own = self.words.get(&None);
            // (The gateway knows who left for one silence before the level that came as many levels ago.)
            let known = self.levels_ago(NOTED).saturating_sub(NOTED);
            let left = own.and_then(|own| own.last_of(child, own.at, None));
            let lately = left.is_some_and(|left| {
                let out = own.and_then(|own| own.levels.range(left + 1..).next());
                out.is_some_and(|(out, _)| *out > known)
            });
            let is_early = own.is_some_and(|own| Some(level.at) < own.began);
            if self.names(child) | lately | is_early {
                self.words.entry(Some(child)).or_default().hear(level);
            } else {
                self.waits.insert(child, level);
            }
        }
    }
}

/// ★ A REALM AS THE LOOKERS OF ONE WINDOW READ IT (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n); [`window::View`]): by what came on their own window, and by
/// what the realm said to everybody.
#[derive(Clone, Copy)]
struct Looks<'a> {
    own: &'a Heard,
    said: &'a Heard,
    /// Whose window it is: the realm in which the lookers stand.
    scope: WindowScope,
    /// The realms in which the pictures before had somebody, and the ones that they had at all ([`Story::full`], [`Story::had`]).
    full: &'a BTreeSet<RealmId>,
    had: &'a BTreeSet<RealmId>,
}

impl<'a> Looks<'a> {
    /// What the realm said of its children that move, level by level.
    fn levels(self) -> Option<&'a Moved> {
        self.said.words.get(&None)
    }

    /// What the realm relayed of the inside of `child`.
    fn inside_of(self, child: RealmId) -> Option<&'a Moved> {
        self.said.words.get(&Some(child))
    }

    /// ★ What the realm says of `child` as one that stands still, by the level that speaks for the tick `t`: that it stands there (`Some(None)`), or since when it does no
    /// more. Nothing of one that never stood still there. ★ A statement that it stands there no more counts with the level of its tick, which says where it is now (ADDED
    /// with stage S5 of F8-17b, FOUND by a story whose line is cut).
    fn stands(self, child: RealmId, t: u64) -> Option<Option<u64>> {
        let read = self.nearest(t).map_or(t, |read| read.min(t));
        let rests = self.rests_by(child, t)?;
        Some(rests.until.filter(|out| *out <= read))
    }

    /// The last statement that `child` stands still, of those that speak for the tick `t`. (A new one needs no level: it says the whole.)
    fn rests_by(self, child: RealmId, t: u64) -> Option<Rests> {
        let mut all = self.said.still.get(&child)?.iter();
        all.rfind(|rests| rests.from <= t).copied()
    }

    /// The tick of the level that speaks for the tick `t`: of those of which the gateway holds both halves, the newest one that is not after
    /// it, or the next one where that is nearer. (★ It holds what the realm says to everybody for as long as it knows who left: CORRECTED with the rule by stage S5 of F8-17b.
    /// These lookers' own half it holds for one span.)
    fn nearest(self, t: u64) -> Option<u64> {
        let (said, own) = (&self.levels()?.levels, &self.own.ticks);
        let known = self.said.levels_ago(NOTED).saturating_sub(NOTED);
        let span = own.last().map_or(0, |newest| newest.saturating_sub(RING));
        let oldest = oldest_held(said.keys(), known).max(oldest_held(own.iter(), span));
        let both = said.range(oldest..).map(|(at, _)| *at);
        let both = both.filter(|at| own.contains(at));
        let (before, after): (Vec<u64>, Vec<u64>) = both.partition(|at| *at <= t);
        let (before, after) = (before.last().copied(), after.first().copied());
        let is_near = |at: &u64| before.is_none_or(|b| (at - t < t - b) & (at - t <= RING));
        after.filter(is_near).or(before)
    }

    /// Whether the realm has `child` as of its level of the tick `at`: that level names it, or it stands still there.
    fn has(self, child: RealmId, at: u64) -> bool {
        let level = self.levels().and_then(|levels| levels.levels.get(&at));
        level.is_some_and(|names| names.contains(&child)) | self.said.rested(child, at)
    }

    /// Whether `child` was not with the realm in some tick from `said` up to the level that speaks for the tick `t`: no level names it, and it did not stand still there.
    fn lacked_since(self, child: RealmId, said: u64, t: u64) -> bool {
        let until = self.nearest(t).unwrap_or(t).max(said);
        let levels = self.levels().into_iter();
        let mut levels = levels.flat_map(|moved| moved.levels.range(said..=until));
        levels.any(|(at, names)| !names.contains(&child) & !self.said.rested(child, *at))
    }

    /// Whether the list of these lookers let go of `child` in one of the last levels up to the tick `at`, or behind it. (What it let go of before the window's first tick counts from the one before
    /// that on.)
    fn is_at_the_rim(self, child: RealmId, at: u64) -> bool {
        let began = self.own.ticks.first().copied();
        let before = began.map_or(0, |began| began.saturating_sub(1));
        let let_go = self.own.let_go.get(&child);
        let_go
            .is_some_and(|since| since.unwrap_or(before) >= self.said.levels_before(at, COPY_TICKS))
    }

    /// Whether `child` flew into the realm with one of the last levels up to the tick `at`, and behind these lookers' first tick: such a level names it, the one before that one does not, and it did not stand
    /// still there. (★ RESTATED with stage S6 of F8-17b: one level of the past was asked. FOUND by a random story: a planet was in no player's range for five ticks, and the level before those named it.)
    fn came_lately(self, child: RealmId, at: u64) -> bool {
        let Some(moved) = self.levels() else {
            return false;
        };
        let began = self.own.ticks.first().copied().unwrap_or(0);
        let lately = self.said.levels_before(at, COPY_TICKS).max(began);
        let names = moved.levels.range(..=at);
        let names = names.map(|(at, names)| (*at, names.contains(&child)));
        let mut both = names.clone().zip(names.skip(1));
        both.any(|((_, was), (came, is))| {
            (came > lately) & !was & is & !self.said.rested(child, came - 1)
        })
    }

    /// ★ WHETHER A PICTURE OF THESE LOOKERS HAS `child` WHERE THE LEVEL OF THE TICK `at` NAMES IT (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); [`window::Roster::rows`]):
    /// their own list names it, or no list came yet; or that list let go of it some levels before that one, or since then; or the realm names it only since some levels before that one, and a picture
    /// before had it; or it is the realm in which they stand. A level names whom any player of the gateway has in range.
    ///
    /// **Example.** Two pilots of one gateway fly in System 7, a light-second apart. A freighter passes the first one, so System 7's level names it. The second pilot's
    /// picture does not have it.
    fn has_row(self, child: RealmId, at: u64) -> bool {
        let is_named = self.own.in_range.contains(&child) | self.own.opened_at.is_none();
        let is_back = self.had.contains(&child) && self.came_lately(child, at);
        let is_own = self.scope == WindowScope::Child(child);
        is_named | is_back | is_own | self.is_at_the_rim(child, at)
    }

    /// ★ Whether these lookers see who is in `child` in a picture of the tick `t` (F8-16c, rule C-6; [`window::View::shows_who_is_in`]): the child is in
    /// range, or it was some levels ago, or when it left, and the gateway holds a word of its inside; or the author names it only since some
    /// levels, and the picture before had somebody in it; or it left before the first tick of these lookers' window, and what is held of its inside is from
    /// before that too.
    ///
    /// ★ NARROWED with stage S5 of F8-17b: a level names a ship from the tick on in which the first player of the gateway has it in range. So "the author names it
    /// only since some levels" says of no other player that the ship came. **Example.** A carrier flies past one pilot of the gateway. Another pilot is a
    /// light-second away. The shuttles in the carrier's hangar do not flash up in the second pilot's picture.
    ///
    /// ★ RESTATED by F8-17b, rule (n): how many levels came and whom they name says the realm, and it can have said so before these lookers came. Whom they have in
    /// range, and since when they look, says their own window.
    ///
    /// ★ CORRECTED with stage S5 of F8-17b, FOUND by a wide run: one that left in range is shown by what it said in that stay, and not by the first word of its next
    /// one, which can be here before the level that names it again. (A ship that stands did not leave. FOUND by the gate of the two ways: a ship landed in the moment in which the list
    /// let go of it. So the levels named it no more, and it stood there, out of range.)
    ///
    /// ★ RESTATED with stage S6 (rule (q)): each of these is asked as of the level that speaks for the picture, and of a child that left up to that one as of its last tick there.
    fn shows(self, child: RealmId, t: u64) -> bool {
        let is_in_range = self.own.in_range.contains(&child);
        if is_in_range | self.levels().is_none() {
            return is_in_range;
        }
        let level = self.nearest(t).unwrap_or(t);
        let (inside, has) = (self.inside_of(child), self.has(child, level));
        let out = self.said.last_out(child, level);
        let is_of_that_stay = inside.is_some_and(|inside| inside.began <= out);
        let there = out.filter(|_| is_of_that_stay & !has);
        let at = there.map_or(level, |out| out - 1);
        let is_back = self.full.contains(&child) && self.came_lately(child, at);
        let began = self.own.ticks.first().copied();
        let is_older = inside.is_some_and(|inside| Some(inside.at) < began);
        let left_before = is_older & !has & (out <= began);
        self.is_at_the_rim(child, at) | is_back | left_before
    }
}

/// The oldest tick that the gateway holds in a ring of these `ticks`: two that are not after the start `from` of its span
/// ([`crate::words::Words::trim`]).
fn oldest_held<'a>(ticks: impl DoubleEndedIterator<Item = &'a u64> + Clone, from: u64) -> u64 {
    let mut old = ticks.clone().rev().filter(|at| **at <= from);
    let kept = old.nth(1).or(ticks.clone().next());
    kept.copied().unwrap_or(0)
}

impl Moved {
    /// Hear `level`. A pause of its computer ends all words from before: nothing turned in that time, and nobody says so.
    /// The last word of one that is named no more counts for the time in which it goes on: for as long as the gateway knows that the mover left
    /// ([`NOTED`]; ★ CORRECTED, FOUND by a wide run: the computer of a star system named a ship once, said nothing for half a second, and
    /// named it no more). It is held for as long once more, because a picture is of an older tick than the newest level ([`Story::heard_once`]).
    fn hear(&mut self, level: Movers) {
        if level.paused != self.paused {
            self.words.clear();
            self.knew.clear();
        }
        self.words.retain(|realm, word| {
            let lacks_it = (level.at > word.said) & !level.names.contains(realm);
            word.out = word
                .out
                .into_iter()
                .chain(lacks_it.then_some(level.at))
                .min();
            let goes_on = |out: u64| !word.is_beside & (level.at < out + 2 * NOTED);
            word.out.is_none_or(goes_on)
        });
        self.levels.insert(level.at, level.names.clone());
        self.began = Some(self.began.unwrap_or(level.at).min(level.at));
        let newest = level.at.max(self.at);
        self.levels.retain(|at, _| at + REMEMBERED >= newest);
        for realm in level.names {
            let new = LastWord::first(level.at, None);
            let word = self.words.entry(realm).or_insert(new);
            if word.out.is_some() {
                *word = LastWord::first(level.at, Some(word));
            }
            let apart = word.said.abs_diff(level.at);
            if !word.is_beside & (apart >= HOLD) {
                word.alone = Some(word.said.min(level.at));
                word.came = word.said.max(level.at);
            }
            word.is_beside |= (0 < apart) & (apart < HOLD);
            word.said = level.at.max(word.said);
            if word.is_beside {
                self.knew.insert(realm, word.said);
            }
        }
        (self.at, self.paused) = (level.at.max(self.at), level.paused);
    }

    /// The tick of the newest level that is not after the tick `t`, else of the oldest one.
    fn at_or_before(&self, t: u64) -> Option<u64> {
        let before = self.levels.range(..=t).next_back();
        before.or(self.levels.iter().next()).map(|(at, _)| *at)
    }

    /// ★ The tick of the last word of `realm`, where a level up to the tick `t` names it no more. (How old it may be, [`Story::passed`] says:
    /// the gateway knows of each one that is younger. ★ CORRECTED with the rule by F8-16c.) `opened` is the first tick of the author's own
    /// window, where these are the words that another computer relays of it: what such a word names is a last word too, where it is from before
    /// that.
    ///
    /// (★ CORRECTED, FOUND by a random story: the newest of these levels alone was asked whether it names the realm no more. A ship flew back into System 7, whose level of the picture's own tick named
    /// it again, and the half of that level that is the player's alone was lost on the way. So the picture stood on the level before, and the ship flew on there by its last word.)
    fn last_of(&self, realm: RealmId, t: u64, opened: Option<u64>) -> Option<u64> {
        let levels = self.levels.range(..=t).rev();
        let mut levels = levels.map(|(at, names)| (*at, names.contains(&realm)));
        let (mut behind, mut is_newest) = (None, true);
        levels.find_map(|(at, is_named)| {
            let is_out = behind.replace(is_named) == Some(false);
            let is_before = is_newest && opened.is_some_and(|opened| at < opened);
            is_newest &= !is_named;
            (is_named & (is_out | is_before)).then_some(at)
        })
    }
}

/// How many ticks behind a player's arrival the copy in the realm that it left ends: the word that the player was taken
/// over is one tick on its way.
pub(super) const COPY_LASTS: u64 = 1 + COPY_TICKS;

/// ★ How many ticks behind its tick a word of a computer is heard at most: a lag of two, and three more behind the levels. A
/// walker who left a realm comes back when the word of that is there: in the game the two words come over one lane, in
/// their order. (★ CORRECTED by F8-16a: a walker came back in the next tick, and then the older word took their picture.)
const LATEST: u64 = 5;

/// ★ How many ticks behind a crossing the first word of who is in a ship there is heard at the latest: the next computer takes the ship up
/// four ticks behind it, tells of its inside [`INSIDE_LATEST`] ticks later, at a window that opens with that, and the word is on its way.
pub(super) const TOLD_BY: u64 = 4 + INSIDE_LATEST + 1 + LATEST;

/// ★ How a picture had a ship: the realm in which it stood there, and the tick of the word that it stood by.
pub(super) type Stood = (Option<RealmId>, u64);

/// Whether a word of a ship, the realm whose computer said it and its tick, is no older than the one by which the picture before had the ship, for a
/// picture of tick `t`: it is a word of the same computer, or a newer one. ★ A word of a later tick than `t` is no newer one there (F45; FOUND by a
/// story of the second cast): a new picture is of an earlier tick than the one before where a player comes to a computer that is later. ★ And
/// `outs` are the first words of that computer behind it that name the ship no more: where the picture before had the ship by a word of the same
/// computer from behind one of them, the ship came back since (F48; FOUND by a wide run).
fn is_no_older((by, said): (RealmId, u64), outs: &[u64], (parent, stood): Stood, t: u64) -> bool {
    if Some(by) == parent {
        outs.iter().all(|out| stood < *out)
    } else {
        (said > stood) | (stood > t)
    }
}

/// The next number of the draw `draw`, under `n`.
fn next_of(draw: &mut u64, n: u64) -> u64 {
    *draw ^= *draw << 13;
    *draw ^= *draw >> 7;
    *draw ^= *draw << 17;
    *draw % n
}

/// A time in which nobody spoke, as the gateway can know it ([`crate::words::Spoken`]).
///
/// ★ CORRECTED (F8-17b, ruling PH86; FOUND by a random story at 20 ticks a second): it was the ticks that nobody said, alone. The last word before an
/// outage came in time, and the first one behind it a tick late. So 21 ticks were not said, which is one hold and no more, and the gateway heard nobody
/// for 22 of its own.
struct Silence {
    /// The ticks that nobody said.
    ticks: Range<u64>,
    /// Whether the gateway heard nothing new for more than one hold of its own ticks.
    is_long: bool,
}

impl Silence {
    /// A word of the tick `at` comes late. Where that tick is one of these, the longer part of the two that are left stays.
    fn is_cut(&mut self, at: u64) {
        let Range { start, end } = self.ticks;
        if (start <= at) & (at < end) {
            let is_first = self.is_long | (at - start > end - (at + 1));
            self.ticks = if is_first { start..at } else { at + 1..end };
            self.is_long &= is_first;
        }
    }
}

/// The world, its players and what is still on its way.
pub(super) struct Story {
    draw: u64,
    line: Line,
    /// ★ Who is in the story: the carrier; the shuttle that floats through its hangar or beside it now; and what stands in a ship at
    /// some time, each with the ship (F8-16c, rule C-6). That is the one that is parked in the carrier, each one that floats, and the one
    /// that is parked in the hull that crosses between the star systems.
    cast: Cast,
    pub(super) carrier: RealmId,
    floats: RealmId,
    pub(super) hangars: Vec<(RealmId, RealmId)>,
    /// ★ In the second cast: which ships are to end, each with the first tick for it; when the next shuttle is built at the earliest, and
    /// its number; and when the carrier flew off last, and from where.
    ends: Vec<(u64, RealmId)>,
    built_at: Option<u64>,
    next_built: u64,
    carrier_left: (u64, RealmId),
    /// How many ships ended.
    pub(super) ended: u64,
    places: BTreeMap<RealmId, Place>,
    open: BTreeMap<WindowId, Open>,
    /// The window on which each computer speaks to everybody.
    to_all: BTreeMap<NodeId, WindowId>,
    /// The messages on their way, in the order that they were said.
    on_the_way: Vec<Word>,
    /// ★ What the gateway said to the computers, each word with the tick in which its computer hears it ([`Story::is_cut_off`]).
    to_hear: Vec<(u64, NodeId, GatewayToShard)>,
    /// What the gateway heard so far, for each window.
    heard: BTreeMap<WindowId, Heard>,
    /// ★ The newest tick that a level said, the gateway's own tick in which it came first, and the last silence of more than one hold.
    newest: u64,
    came: u64,
    silence: Option<Silence>,
    /// The players: each one's client and the realm that it stands in.
    pub(super) players: Vec<(NodeId, RealmId)>,
    /// The copies of the players who left a realm: that realm's computer says their rows before the tick stated.
    copies: Vec<(u64, NodeId, RealmId)>,
    /// The draw of what happens to the players' rows on a bad line, and the one of what happens to the levels, beside the story's own one.
    rows_draw: u64,
    levels_draw: u64,
    /// ★ The draw of the keep-alives at which a computer says a whole list again ([`WHOLE_AGAIN`]), and the one of the parked hulls that fly off or land on the
    /// lines on which none did before stage S5. With the number of those that landed.
    wholes_draw: u64,
    parks_draw: u64,
    pub(super) landed: u64,
    /// ★ The draw of the lists that change on the lines on which none did before ([`Story::draws`]).
    lists_draw: u64,
    /// ★ The draw of the lines that are cut, beside the story's own one, and how many were.
    cuts_draw: u64,
    pub(super) cuts: u64,
    /// ★ The draws of a busy world ([`Cast::Third`]): who lands, and who goes through a door. When each ship took off last, and from when on each player can use the next door. And how often a ship
    /// that somebody steers came to rest, the carrier flew onto the planet, and somebody used a door.
    rests_draw: u64,
    doors_draw: u64,
    took_off: BTreeMap<RealmId, u64>,
    doors_again: BTreeMap<NodeId, u64>,
    pub(super) rested: u64,
    pub(super) flew_down: u64,
    pub(super) doors: u64,
    /// The ticks whose rows of the players in a realm are lost on the way.
    lost_rows: BTreeMap<RealmId, Range<u64>>,
    /// ★ What each realm's own window names for one player alone ([`Story::one_sees`]).
    seen_by_one: BTreeMap<RealmId, RealmId>,
    /// The hulls that came to a stop, each with the tick from which it stands still.
    settles: Vec<(u64, RealmId)>,
    /// The first tick at which the second hull may cross again, the one at which the walker may, and the one at which the
    /// carrier may.
    crosses_again: u64,
    walks_again: u64,
    carrier_again: u64,
    /// ★ The first tick at which the floating shuttle may take off or dock again.
    docks_again: u64,
    /// How many ticks late the orchestrator's note about the hull that crosses comes.
    note_lag: u64,
    /// The subscriptions that a crossing leaves behind, each with the tick at which it ends.
    leaving: Vec<(u64, NodeId, NodeId)>,
    /// ★ How often the gateway said the number of a list, and each time it was the number of the list that it was told.
    pub(super) numbers: u64,
    /// The world of the last ticks, by tick ([`Story::stood`]).
    past: BTreeMap<u64, BTreeMap<RealmId, Place>>,
    /// The ticks in which a client's session pauses.
    pauses: BTreeMap<NodeId, Range<u64>>,
    /// The tick in which the orchestrator is back from its last outage, and the first one in which it may go out again.
    back_at: u64,
    out_again: u64,
    /// The tick in which the second hull turns back, and the last one in which anybody crossed.
    turns_back: Option<u64>,
    crossed_at: u64,
    /// ★ What the orchestrator's notes that came say of each hull: the tick of the newest one, and its stays, the oldest first, each with
    /// the tick of the first note that said so.
    noted: BTreeMap<RealmId, (u64, Vec<(u64, RealmId)>)>,
    /// When the computer of each realm spoke last, and when it hung last ([`HANGS`]).
    spoke: BTreeMap<RealmId, u64>,
    hung: BTreeMap<RealmId, u64>,
    /// How many outages there were, how many quick turns, and how often the carrier flew over the edge.
    pub(super) outages: u64,
    pub(super) quick_turns: u64,
    pub(super) carried: u64,
    /// ★ How often the floating shuttle took off or docked.
    pub(super) docked: u64,
    /// ★ The realms in which the pictures had somebody from which the picture goes on that a gate asks about now: each ship with somebody in it, and each realm of
    /// the way up ([`Looks::shows`]). The gate says it for each picture. ★ And the realms that these pictures had at all, with those of the way up ([`Looks::has_row`]).
    pub(super) full: BTreeSet<RealmId>,
    pub(super) had: BTreeSet<RealmId>,
    /// ★ The realms of the picture that a gate asks about now, with those of the way up; none before a gate says it. A PICTURE HAS WHO IS IN A SHIP ONLY WHERE IT HAS THE SHIP (ADDED with stage S6 of
    /// F8-17b, FOUND by eighteen random stories: before, each ship that a level names was in the picture). Whether the picture has the ship is judged by itself.
    pub(super) drawn: Option<BTreeSet<RealmId>>,
}

impl Story {
    /// A story of the first cast ([`Story::of`]).
    pub(super) fn new(seed: u64, line: Line) -> (Story, Rig) {
        Story::of(Cast::First, seed, line)
    }

    /// A story of the draw `seed` with the cast `cast`, and its rig with every player in the game.
    pub(super) fn of(cast: Cast, seed: u64, line: Line) -> (Story, Rig) {
        let carrier = ship(cast.carrier());
        let mut places = BTreeMap::new();
        let mut place = |realm: RealmId, node: u64, parent, x_m: f64, speed: f64| {
            let place = Place {
                node: NodeId(node),
                parent,
                at_m: DVec3::new(x_m, x_m / 8.0, 0.0),
                vel: DVec3::new(0.0, speed, speed / 4.0),
                turn_rps: 0.0,
                turned_rad: 0.0,
                swing_m: 0.0,
                pushes_m: 0.0,
                since: 0,
                moves: speed != 0.0,
                named_from: 0,
                relayed_from: 0,
                look: 1,
                charter: matches!(realm, RealmId::Planet(_)).then_some(1),
                sleeps: 0..0,
                cut: 0..0,
                lag: 0,
                apart: 0,
                waits: 0,
                ground: None,
                stood: 0,
                paused: 0,
            };
            places.insert(realm, place);
        };
        place(UNIVERSE, 1_000, None, 0.0, 0.0);
        place(GALAXY, 1_001, Some(UNIVERSE), 0.0, 0.0);
        // Both star systems stand so near to the galaxy's centre that a hull counts the way there in its own step: a
        // picture leaves out a row that it cannot state.
        place(NEAR, 1_002, Some(GALAXY), 3.0e15, 0.0);
        place(FAR, 1_003, Some(GALAXY), 4.0e15, 0.0);
        place(RealmId::Star(7), 1_004, Some(NEAR), 0.0, 0.0);
        for p in 1..=4 {
            place(
                RealmId::Planet(p),
                1_010 + p,
                Some(NEAR),
                4.0e10 * p as f64,
                3.0e4,
            );
        }
        for p in 5..=6 {
            place(
                RealmId::Planet(p),
                1_010 + p,
                Some(FAR),
                5.0e10 * p as f64,
                2.0e4,
            );
        }
        place(RealmId::Planet(31), 1_031, Some(THIRD), 4.0e8, 1.0e3);
        for k in 1..=4 {
            place(
                ship(k),
                20_000 + k,
                Some(NEAR),
                9.0e9 + 1.0e4 * k as f64,
                200.0,
            );
        }
        place(ship(5), 20_005, Some(FAR), 9.0e9, 300.0);
        for k in 10..16 {
            place(
                ship(k),
                20_000 + k,
                Some(NEAR),
                9.1e9 + 1.0e4 * k as f64,
                0.0,
            );
        }
        // Two hulls stand parked on the third planet, beside the walker.
        for k in 16..18 {
            place(
                ship(k),
                20_000 + k,
                Some(THIRD),
                GROUND_R_M + 1.0e2 * k as f64,
                0.0,
            );
        }
        // ★ The carrier with its two shuttles, and the one in the hull that crosses ([`Story::hangars`]).
        let node = 20_000 + cast.carrier();
        place(carrier, node, Some(NEAR), 9.0e9 + 6.0e4, 200.0);
        let (parked, floats) = (ship(IN_THE_HANGAR), ship(FLOATS));
        place(parked, 20_007, Some(carrier), 30.0, 0.0);
        place(floats, 20_008, Some(carrier), FLOATS_FROM_M, FLOATS_MPS);
        place(ship(9), 20_009, Some(ship(2)), 30.0, 0.0);
        // ★ The ships of the second cast that end, and the shuttles that nobody built yet.
        let is_second = cast.is_second();
        for (k, realm) in ENDS.into_iter().filter(|_| is_second) {
            let x_m = 9.0e9 + 1.0e4 * k as f64;
            place(ship(k), 20_000 + k, Some(realm), x_m, 250.0);
        }
        for k in BUILT.filter(|_| is_second) {
            place(ship(k), 20_000 + k, None, FLOATS_FROM_M, FLOATS_MPS);
        }
        // ★ Three hulls with players aboard turn (F8-16a): the one of two passengers, the one that crosses, and the one in
        // System 8. And the carrier does.
        let turns = [
            (1, 50.0_f64),
            (2, -30.0),
            (5, 20.0),
            (cast.carrier(), CARRIER_TURNS_DPS),
        ];
        for (k, degrees) in turns.into_iter().filter(|_| !cast.is_busy()) {
            places.get_mut(&ship(k)).expect("a hull").turn_rps = degrees.to_radians();
        }
        // ★ And the pilots of the first five hulls push (F8-16a). (Over a pause the gate judges each computer's part by an
        // instant of its own, and a script moves the world by itself.)
        if !matches!(line, Line::Pauses | Line::Script) {
            for k in 1..=5 {
                places.get_mut(&ship(k)).expect("a hull").swing_m = SWINGS_M;
            }
        }
        // (The third player flies the hull that crosses, and the fourth one is the walker on the third planet.)
        let stands = if is_second {
            [ship(1), carrier, ship(2), THIRD, ship(5), GALAXY, parked]
        } else {
            [ship(1), ship(1), ship(2), THIRD, ship(5), NEAR, ship(4)]
        };
        let clients = (0u64..).map(|k| NodeId(100_000 + k));
        let mut story = Story {
            draw: seed,
            line,
            cast,
            carrier,
            floats,
            hangars: vec![(carrier, parked), (carrier, floats), (ship(2), ship(9))],
            ends: Vec::new(),
            built_at: None,
            next_built: BUILT.start,
            carrier_left: (0, GALAXY),
            ended: 0,
            places,
            open: BTreeMap::new(),
            to_all: BTreeMap::new(),
            on_the_way: Vec::new(),
            to_hear: Vec::new(),
            heard: BTreeMap::new(),
            newest: 0,
            came: 0,
            silence: None,
            players: clients.zip(stands).collect(),
            copies: Vec::new(),
            rows_draw: seed ^ 0x5bd1_e995,
            levels_draw: seed ^ 0x2545_f491_4f6c_dd1d,
            wholes_draw: seed ^ 0x6a09_e667_f3bc_c908,
            parks_draw: seed ^ 0xbb67_ae85_84ca_a73b,
            landed: 0,
            lists_draw: seed ^ 0xa54f_f53a_5f1d_36f1,
            cuts_draw: seed ^ 0x3c6e_f372_a54f_f53a,
            cuts: 0,
            rests_draw: seed ^ 0x510e_527f_ade6_82d1,
            doors_draw: seed ^ 0x9b05_688c_2b3e_6c1f,
            took_off: BTreeMap::new(),
            doors_again: BTreeMap::new(),
            rested: 0,
            flew_down: 0,
            doors: 0,
            lost_rows: BTreeMap::new(),
            seen_by_one: BTreeMap::new(),
            settles: Vec::new(),
            crosses_again: 0,
            walks_again: 0,
            carrier_again: 0,
            docks_again: 0,
            note_lag: 0,
            leaving: Vec::new(),
            numbers: 0,
            past: BTreeMap::new(),
            pauses: BTreeMap::new(),
            back_at: 0,
            out_again: 3 * BEAT,
            turns_back: None,
            crossed_at: 0,
            noted: BTreeMap::new(),
            spoke: BTreeMap::new(),
            hung: BTreeMap::new(),
            outages: 0,
            quick_turns: 0,
            carried: 0,
            docked: 0,
            full: BTreeSet::new(),
            had: BTreeSet::new(),
            drawn: None,
        };
        let realms: Vec<RealmId> = story.places.keys().copied().collect();
        for realm in &realms {
            if matches!(line, Line::Late | Line::Apart | Line::Behind | Line::Cut) {
                let lag = story.roll(1 + lag_ticks(2));
                story.lags(*realm, lag);
            }
            if line == Line::Apart {
                let apart = story.roll(1 + lag_ticks(3));
                story.places.get_mut(realm).expect("a realm").apart = apart;
            }
            if line == Line::Behind {
                let waits = story.roll(1 + lag_ticks(3));
                story.levels_wait(*realm, waits);
            }
            if line == Line::Pauses {
                let (lag, apart) = (story.roll(2), story.roll(2));
                let place = story.places.get_mut(realm).expect("a realm");
                (place.lag, place.apart) = (lag, apart);
            }
        }
        for (k, _) in ENDS.into_iter().filter(|_| is_second) {
            let ends = 30 + story.roll(300);
            story.ends.push((ends, ship(k)));
        }
        let mut rig = Rig::new();
        (rig.says_whole, rig.ends_openings) = (false, false);
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        (config.session_recheck_interval, config.tick_hz) = (BEAT, HZ);
        config.sky_frame = Some(frame_in(GALAXY));
        story.names_the_computers(&mut rig);
        for (client, realm) in std::mem::take(&mut story.players) {
            story.logs_in(&mut rig, 0, client, realm);
        }
        (story, rig)
    }

    /// A new player behind `client` comes into the game at tick `at`, in `realm`.
    pub(super) fn logs_in(&mut self, rig: &mut Rig, at: u64, client: NodeId, realm: RealmId) {
        let sid = SessionId(u128::from(client.0));
        let mut session = active_session();
        session.client = client;
        session.phase = SessionPhase::Active {
            entity: player_of(client),
        };
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        sessions.by_client.insert(client, sid);
        sessions.by_entity.insert(player_of(client), sid);
        sessions.by_session.insert(sid, session);
        self.players.push((client, realm));
        self.stand(rig, at, client, realm);
    }

    /// Only these players stay; the others were never there.
    pub(super) fn keeps(&mut self, rig: &mut Rig, clients: &[NodeId]) {
        self.players.retain(|(client, _)| clients.contains(client));
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let sessions = &mut *sessions;
        sessions
            .by_client
            .retain(|client, _| clients.contains(client));
        let stays: BTreeSet<SessionId> = sessions.by_client.values().copied().collect();
        sessions.by_session.retain(|sid, _| stays.contains(sid));
        for watch in sessions.subscribed_shards.values_mut() {
            watch.retain(|sid| stays.contains(sid));
        }
    }

    /// The next number of the draw, under `n`.
    fn roll(&mut self, n: u64) -> u64 {
        next_of(&mut self.draw, n)
    }

    /// The world as it stood at tick `at`, one of the last ticks.
    pub(super) fn stood(&self, at: u64) -> &BTreeMap<RealmId, Place> {
        &self.past[&at]
    }

    /// The worlds of the ticks whose words can stand in a picture of tick `at`: a computer that is silent is heard for two
    /// holds more, and a word that comes behind the tick speaks for one hold before it (F8-16a, rule 16).
    fn worlds_about(&self, at: u64) -> impl DoubleEndedIterator<Item = &BTreeMap<RealmId, Place>> {
        let ticks = at.saturating_sub(2 * HOLD)..=at + HOLD;
        self.past.range(ticks).map(|(_, world)| world)
    }

    /// ★ Each way in which `realm` moved in these ticks, once, that of tick `at` first: a hull that parked or flew off is
    /// drawn by the last word that came, as it moved then; and one that crossed by the word of the computer that it left.
    /// Each way stood still for the ticks in which its parent's computer paused.
    ///
    /// ★ And the way that it moved at each of `words`, the ticks of the words that the picture has it by ([`Story::words_for`]):
    /// where the player's own computer hung, such a word can be older than these ticks.
    ///
    /// ★ Of two ways that are alike the newer one counts (CORRECTED; FOUND by a wide run of the busy casts): a drone that docks and takes off again flies on as it did before.
    pub(super) fn ways_of(&self, realm: RealmId, at: u64, words: &[u64]) -> Vec<Place> {
        let now = self.stood(at);
        let paused =
            |world: &World, parent: Option<RealmId>| parent.map_or(0, |p| world[&p].paused);
        let mut ways: Vec<Place> = vec![now[&realm].clone()];
        let said = words.iter().filter_map(|said| self.past.get(said));
        for world in self.worlds_about(at).chain(said) {
            let mut way = world[&realm].clone();
            way.stood = way.stood + paused(now, way.parent) - paused(world, way.parent);
            let is_way = |known: &Place| {
                (known.parent, known.at_m, known.vel) == (way.parent, way.at_m, way.vel)
            };
            match ways.iter_mut().find(|known| is_way(known)) {
                Some(known) => known.since = known.since.max(way.since),
                None => ways.push(way),
            }
        }
        ways
    }

    /// ★ By how many ticks the part of the computer of `realm` can stand ahead of its world in a picture of tick `at`, or
    /// behind it (F8-16a). By none, but for the ticks near an outage of the orchestrator:
    /// - ahead by some of the ticks in which the computer paused: its last word before the pause goes on while the others
    ///   still speak, and the gateway cannot know that nothing moves there any more;
    /// - behind by some of the ticks in which it ran, and of which nobody told the gateway ([`UNHEARD`]).
    ///
    /// (★ CORRECTED: the ticks in which the player's own realm paused make no word older, so a word can be as old as the
    /// longest outage and two holds. FOUND by the wide run: a pause that began one tick before the two holds.)
    pub(super) fn instants_about(&self, realm: RealmId, at: u64) -> std::ops::RangeInclusive<i64> {
        let ticks = at.saturating_sub(2 * HOLD + OUTAGE)..=at + HOLD;
        let mut worlds = self.past.range(ticks).map(|(_, world)| world);
        let first = worlds.next().expect("the story remembers the tick");
        let last = worlds.next_back().unwrap_or(first);
        let all = |world: &BTreeMap<RealmId, Place>| -> u64 {
            world.values().map(|place| place.paused).sum()
        };
        if all(first) == all(last) {
            return 0..=0;
        }
        let count = |world: &BTreeMap<RealmId, Place>| world[&realm].paused as i64;
        -UNHEARD..=count(self.stood(at)) - count(first)
    }

    /// What the messages of this story go through.
    pub(super) fn line(&self) -> Line {
        self.line
    }

    /// ★ The realm of the window `window` as the lookers of that window read it, while it is open.
    fn looks(&self, window: WindowId) -> Option<Looks<'_>> {
        let open = self.open.get(&window)?;
        let to_all = self.to_all.get(&open.node)?;
        Some(Looks {
            own: self.heard.get(&window)?,
            said: self.heard.get(to_all)?,
            scope: open.scope,
            full: &self.full,
            had: &self.had,
        })
    }

    /// Whether the picture that a gate asks about has `realm` ([`Story::drawn`]).
    fn is_drawn(&self, realm: RealmId) -> bool {
        self.drawn
            .as_ref()
            .is_none_or(|drawn| drawn.contains(&realm))
    }

    /// Whether the gateway holds the tick `t` at `window`: the place of the lookers' realm of that tick came, and the level of it.
    pub(super) fn holds(&self, window: WindowId, t: u64) -> bool {
        self.looks(window)
            .is_some_and(|looks| looks.nearest(t) == Some(t))
    }

    /// Whether the gateway heard all that the opening of `window` says, by the messages as they came.
    pub(super) fn is_served(&self, window: WindowId) -> bool {
        let heard = self.heard.get(&window);
        heard.is_some_and(|heard| heard.opened_at.is_some())
    }

    /// Whether the gateway heard at `window` that `realm` is in range and stood still at the tick `at`: by the newest
    /// statement, or by one that a later one ended behind that tick. (★ CORRECTED by F8-16a: a ship can come into range in the
    /// tick in which it flies off, and then nobody ever says where it stood.)
    pub(super) fn stands_there(&self, window: WindowId, realm: RealmId, at: u64) -> bool {
        self.looks(window)
            .is_some_and(|looks| looks.said.rested(realm, at) & looks.own.in_range.contains(&realm))
    }

    /// ★ Whether the lookers of `window` have `realm` in range by a list of the tick `at` or of an older one, or by their first list, and the realm flew there at
    /// that tick (F8-17b, stage S5): the level of the tick names it for them.
    ///
    /// ★ And no list of that tick or of an older one that let go of it is on its way to the gateway. (FOUND by the gate of the two ways: a ship stopped in the moment in
    /// which it left everybody's range. The levels named it no more, so its last word went on for three of them, as it does for each one that leaves.)
    pub(super) fn is_listed_at(&self, window: WindowId, realm: RealmId, at: u64) -> bool {
        let place = &self.stood(at)[&realm];
        let lets_go = |word: &Word| match &word.tells {
            Tells::Range(of, _, goes) | Tells::Ends(of, goes) => {
                (word.window == window) & (*of <= at) & goes.contains(&realm)
            }
            _ => false,
        };
        let is_over = self.on_the_way.iter().any(lets_go);
        let is_there = place.moves & (place.named_from <= at) & !is_over;
        self.looks(window).is_some_and(|looks| {
            let since = looks.own.listed.get(&realm);
            is_there & since.is_some_and(|since| *since <= at)
        })
    }

    /// Whether the computer behind `window` named `realm` in its level of the tick `at`, as the gateway heard it, and whether the lookers of the window have the
    /// row of it then ([`Looks::has_row`]; RESTATED by stage S6 of F8-17b: before, a picture had each one that the level names).
    pub(super) fn names_at(&self, window: WindowId, realm: RealmId, at: u64) -> [bool; 2] {
        let looks = self.looks(window);
        let levels = looks.and_then(Looks::levels);
        let level = levels.and_then(|levels| levels.levels.get(&at));
        let is_named = level.is_some_and(|names| names.contains(&realm));
        [
            is_named,
            is_named & looks.is_some_and(|looks| looks.has_row(realm, at)),
        ]
    }

    /// ★ The realms of which a window of the gateway heard one word alone, since they came there or since a pause of the
    /// computer that says them, each with the ticks of the oldest and of the newest such word (F8-16a): a row states no turn,
    /// so nobody can tell from one word how a hull turns. (★ CORRECTED: the oldest one alone was asked for, and the galaxy's
    /// word was of a later tick than the star system's own.) In a picture of tick `t`, which can be from before a hull came
    /// back. ★ The word of one that is named no more counts for as long as it goes on in that picture ([`NOTED`]). (CORRECTED, FOUND by the second
    /// cast: the newest level said it, and the picture was of the tick before.) ★ AND A PICTURE CAN READ AN OLDER WORD THAN THE NEWEST ONE (★ CORRECTED by
    /// F8-17b, rule (n); FOUND by the second cast): `way` are the windows that it is made of, and a word counts there where the place of the lookers' realm of
    /// that tick came too ([`Looks::nearest`]). Of an inside the tick of the picture speaks.
    pub(super) fn heard_once(
        &self,
        way: &[(WindowId, RealmId)],
        t: u64,
    ) -> BTreeMap<RealmId, [u64; 2]> {
        let reads = way.iter().filter_map(|(window, _)| {
            let to_all = self.to_all.get(&self.open.get(window)?.node)?;
            Some((*to_all, self.looks(*window)?.nearest(t)?))
        });
        let reads: BTreeMap<WindowId, u64> = reads.collect();
        let open = self
            .heard
            .iter()
            .filter(|(id, _)| self.open.contains_key(id));
        let words = open.flat_map(|(id, heard)| {
            let read = reads.get(id).map_or(t, |read| t.min(*read));
            let of = move |(inside, moved)| (if Option::is_none(inside) { read } else { t }, moved);
            heard.words.iter().map(of)
        });
        let words = words.flat_map(|(read, moved): (u64, &Moved)| {
            let words = moved.words.iter();
            words.map(move |(realm, word)| (read, realm, word))
        });
        let words = words.flat_map(|(read, realm, word)| {
            let goes_on = word.out.is_none_or(|out| t < out + NOTED);
            let now = (goes_on & !word.is_beside).then_some(word.said);
            let before = word.alone.filter(|_| read < word.came);
            [now, before]
                .into_iter()
                .flatten()
                .map(|said| (*realm, said))
        });
        let mut once = BTreeMap::new();
        for (realm, said) in words {
            let [oldest, newest] = once.entry(realm).or_insert([said; 2]);
            *oldest = said.min(*oldest);
            *newest = said.max(*newest);
        }
        once
    }

    /// ★ THE WORDS BY WHICH A PICTURE OF TICK `t` HAS `realm` (F8-16a, rules 16 and 17), each with the computer that says it and
    /// its tick: `way` are the windows that the picture is made of, leaf first, each with its author. Of the computers that name
    /// the realm in their level for the tick the nearest word speaks, and where none of them does, the last word of all.
    /// (★ CORRECTED with G-NEWEST-WORD: a word that is older than the last one is of an older stay there, and does not speak.)
    /// ★ No word of a realm whose inside the window does not show counts, and no last word that is older than a silence can be
    /// (F8-16c, rule C-6; [`Story::passed`]). Of all windows that relay one inside the one with the nearest word speaks; of two that are as
    /// near the one whose computer has that realm by the nearer word, and then the one that is not ahead of the picture (F47). What another one said of it before
    /// that one began is a last word (★ CORRECTED; FOUND by a wide run: a carrier flew off with a shuttle, and the next computer tells of its
    /// hangar from the tick on in which the shuttle left). ★ And who is in it is known where ONE of them shows it, by the words of all of them (F46;
    /// FOUND by the second cast: a shuttle ended in the hangar of a carrier, which was out of range a moment later. An older word had it there).
    ///
    /// ★ Of one computer the newer word speaks, by whichever lane it came (F8-17b, ruling PH86; ADDED with the rule, FOUND by a reader): what a realm says comes on its own window and
    /// by the window above it. So a level that names the ship says nothing where a newer word of the same computer, up to the tick, names it no more.
    ///
    /// ★ And where no level of these windows names the ship for the tick, nobody relays its inside any more, so what that inside says of a thing is a
    /// last word where the orchestrator's note has the thing elsewhere since (rule C-6, F31; ★ CORRECTED, FOUND by the second cast: a shuttle was
    /// built in the hangar, took off two ticks later and the carrier left in the next one. What the hangar said of the shuttle came behind all
    /// that, so no picture ever had it there). ★ So is what it said before the ship left those levels, where the ship is back in them (ADDED with the rule by F8-17b, ruling PH86; FOUND by a wide run:
    /// a carrier let a shuttle go in the galaxy and came back into System 7, and the shuttle was in the hangar again by System 7's older word).
    ///
    /// ★ Of each realm of the way up the realm right above it says where it is, whatever another computer relays of it, because the whole picture comes down that way. (CORRECTED with ruling
    /// PH86; FOUND by the first wide run at 20 ticks a second: that was asked of the player's own realm alone. A ship flew into System 7 with the player in its hangar. Two ticks later
    /// the picture went up by System 8 still, and the galaxy relayed System 7's first word of the ship.)
    pub(super) fn words_for(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
    ) -> Vec<(RealmId, u64)> {
        let [mut words, last] = self.words_of(way, realm, t);
        words.extend(last);
        words
    }

    /// ★ THE WORD BY WHICH A PICTURE OF TICK `t` MADE OF THE WINDOWS `way` HAS `realm` WHERE IT STANDS STILL, as [`Story::words_for`] says it of one that moves (ADDED
    /// with stage S5 of F8-17b; FOUND by two wide runs: a level names a parked ship no more). The realm round it said once where it stands, and that holds for
    /// the level that the picture reads. **Example.** System 7's computer hangs behind tick 77, and a parked ship flies off with tick 78. In the picture of tick
    /// 102 it stands at its berth still, 25 ticks later: nobody told the gateway.
    pub(super) fn stands_by(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
    ) -> Vec<(RealmId, u64)> {
        let words = way.iter().filter_map(|(window, author)| {
            let looks = self.looks(*window)?;
            let rests = looks.rests_by(realm, t)?;
            let read = looks.nearest(t)?;
            let stands = rests.until.map_or(read, |out| read.min(out - 1));
            Some((*author, stands))
        });
        words.collect()
    }

    /// ★ Whether a picture of tick `t` made of the windows `way` must have `realm` WHERE IT STANDS STILL (ADDED with stage S5 of F8-17b, FOUND by a story whose line is
    /// cut): the level that speaks for the tick has it so ([`Looks::stands`]), and the lookers there have it in range.
    pub(super) fn must_show(&self, way: &[(WindowId, RealmId)], realm: RealmId, t: u64) -> bool {
        let mut looks = way.iter().filter_map(|(window, _)| self.looks(*window));
        looks.any(|looks| {
            let stands = looks.stands(realm, t) == Some(None);
            let out = looks.rests_by(realm, t).and_then(|rests| rests.until);
            // (It can have come to rest behind the picture's tick.)
            let then = out.map_or(t, |out| t.min(out - 1));
            stands && looks.own.in_range.contains(&realm) && !self.stood(then)[&realm].moves
        })
    }

    /// Whether a picture of tick `t` made of the windows `way` reads what `window` relays of the inside of `child`: of a realm of the way what the window right above it relays, beside the
    /// realm's own window; and of each other realm what any window relays.
    ///
    /// ★ And of a realm of the way what each further window of the way relays, where the realm's own window is younger than a last word can be ([`NOTED`]; [`window::Folding::told_elsewhere`]; CORRECTED with
    /// ruling PH86, FOUND by a random story). A player steps into a carrier from which a shuttle took off a moment ago, and the carrier dives into System 8. The galaxy alone knows that the shuttle
    /// left the hangar.
    fn reads(&self, way: &[(WindowId, RealmId)], window: WindowId, child: RealmId, t: u64) -> bool {
        let Some(at) = way.iter().position(|(_, author)| *author == child) else {
            return true;
        };
        let own = self.looks(way[at].0);
        let began = own.and_then(|own| own.levels()?.began);
        let is_young = began.is_none_or(|began| self.passed(began, t) <= NOTED);
        let mut above = way.iter().skip(at + 1).enumerate();
        above.any(|(k, (above, _))| (*above == window) & ((k == 0) | is_young))
    }

    /// These words apart: the ones of the computers that name the realm in their level for the tick, and the last ones, of which one list
    /// alone holds words.
    fn words_of(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
    ) -> [Vec<(RealmId, u64)>; 2] {
        let (mut there, mut last) = (Vec::new(), Vec::new());
        // The first word of each computer that names the realm no more.
        let mut outs: Vec<(RealmId, u64)> = Vec::new();
        // The first tick that the computer of `author` said to everybody here, where the picture has its window.
        let opened = |author: RealmId| {
            let window = way.iter().find(|(_, chained)| *chained == author);
            let looks = window.and_then(|(window, _)| self.looks(*window));
            looks.and_then(|looks| looks.levels()?.began)
        };
        let on_the_way = way.iter().position(|(_, chained)| *chained == realm);
        let is_of_the_way = on_the_way.is_some();
        let windows = on_the_way.map_or(way, |at| way.get(at + 1..at + 2).unwrap_or(&[]));
        let is_shown = |child: RealmId| {
            let looks = windows.iter();
            let mut looks = looks.filter_map(|(window, _)| self.looks(*window));
            self.is_drawn(child)
                && looks.any(|looks| looks.inside_of(child).is_some() && looks.shows(child, t))
        };
        let speaks_for = |child: RealmId| {
            let relays = windows.iter().filter_map(|(window, _)| {
                let looks = self.looks(*window)?;
                let (moved, levels) = (looks.inside_of(child)?, looks.levels());
                let own = looks.nearest(t);
                let said = moved.at_or_before(own.map_or(t, |said| said.max(t)))?;
                let level = levels.and_then(|levels| levels.levels.get(&own?));
                let is_named = level.is_some_and(|names| names.contains(&child));
                let named_off = own.filter(|_| is_named).map(|own| own.abs_diff(t));
                let off = (said.abs_diff(t), named_off.unwrap_or(u64::MAX));
                Some(((off, said > t), *window))
            });
            let nearest = relays.min_by_key(|(off, _)| *off);
            let nearest = nearest.filter(|_| is_shown(child));
            nearest.map(|(_, window)| window)
        };
        // Whether a computer tells now who is in `child`: a window that holds its words names it for the tick, and one of all shows who is in it.
        // (★ CORRECTED, FOUND by the second cast: one window had to do both. A carrier flew from the galaxy into a star system, where it was out of
        // the player's range, and the galaxy's window had shown who is in it. A shuttle was built in it right then, and it took off.)
        let is_relayed = |child: RealmId| {
            let tells = windows.iter().any(|(window, _)| {
                let looks = self.looks(*window);
                let holds = looks.filter(|looks| looks.inside_of(child).is_some());
                let level = holds.and_then(|looks| looks.levels()?.levels.get(&looks.nearest(t)?));
                // (A star system stands still, and its author says so once.)
                let is_still = holds.and_then(|looks| looks.stands(child, t)) == Some(None);
                is_still | level.is_some_and(|names| names.contains(&child))
            });
            tells & is_shown(child)
        };
        let went = self.noted_at(realm, t);
        let is_over = |looks: Looks<'_>, child: RealmId, said: u64| {
            let went = went.is_some_and(|(since, into)| (since > said) & (into != child));
            went && (!is_relayed(child) || looks.lacked_since(child, said, t))
        };
        for (window, author) in windows {
            let Some(looks) = self.looks(*window) else {
                continue;
            };
            let own = looks.nearest(t);
            let said_for = |own: Option<u64>| own.map_or(t, |said| said.max(t));
            for (inside, moved) in &looks.said.words {
                // (Who left a realm of the way is read up to the word that its own window has for the tick. FOUND by the second cast: that window
                // opened seven ticks behind the picture's tick, so its first level speaks, and a shuttle left between the two.)
                let chained = way.iter().find(|(_, chained)| Some(*chained) == *inside);
                let is_chained = chained.is_some();
                let its_own = chained.and_then(|(window, _)| self.looks(*window));
                let its_own = its_own.and_then(|looks| looks.nearest(t));
                let until = said_for(if is_chained { its_own } else { own });
                let said = inside.map_or(own, |_| moved.at_or_before(until));
                let by = inside.unwrap_or(*author);
                let is_folded = inside.is_none_or(&is_shown);
                // (★ Of the realm's own level the lookers have the rows of those in range alone: stage S6 of F8-17b, rule (q).)
                let has_it = |said: u64| inside.is_some() || looks.has_row(realm, said);
                let names = |said: &u64| moved.levels[said].contains(&realm) && has_it(*said);
                let speaks = is_folded & !is_chained & !(is_of_the_way & inside.is_some());
                let said = said.filter(|_| speaks).filter(names);
                let said =
                    said.filter(|_| inside.is_none_or(|child| speaks_for(child) == Some(*window)));
                let is_last = said
                    .is_some_and(|said| inside.is_some_and(|child| is_over(looks, child, said)));
                let word = said.map(|said| (by, said));
                there.extend(word.filter(|_| !is_last));
                last.extend(word.filter(|(_, said)| is_last & (self.passed(*said, t) <= NOTED)));
                let begins = |child: RealmId| {
                    let speaks = speaks_for(child).filter(|speaks| speaks != window)?;
                    self.looks(speaks)?.inside_of(child)?.began
                };
                let opened = inside.and_then(|child| opened(child).or_else(|| begins(child)));
                let left = moved.last_of(realm, until, opened);
                let left = left.filter(|said| self.passed(*said, t) <= NOTED);
                // ★ The player's own ship stands by its hop, and that is of the level that speaks: of it both halves are here. (CORRECTED, FOUND by a reader: a frame was lost in each of
                // two ticks, once with the hop and once with the shared level. The gateway's word of the ship was of the tick before both, and the judge's was one tick newer.)
                let is_by_hop = is_of_the_way & inside.is_none();
                let left = left.filter(|said| !is_by_hop | own.is_none_or(|own| *said <= own));
                // ★ One that the realm has by the level that speaks, in flight or at rest, did not leave, in the player's range or not ([`window::View::has_since`]). (CORRECTED, FOUND by two random
                // stories: a ship out of the player's range came to rest at a port and took off again two ticks later, and the moment of its rest was taken for a leaving.)
                let is_here =
                    |said: &u64| own.is_some_and(|own| (*said < own) && looks.has(realm, own));
                let left = left.filter(|said| inside.is_some() || !is_here(said));
                let is_read = inside.is_none_or(|child| self.reads(way, *window, child, t));
                let left = left.filter(|_| (is_folded | is_chained) & is_read);
                last.extend(left.map(|said| (by, said)));
                let next = left.map(|said| moved.levels.range(said + 1..=until).next());
                let next = next.and_then(|next| next.map(|(out, _)| *out).or(opened));
                outs.extend(next.map(|out| (by, out)));
            }
        }
        let is_over = |(by, said): &(RealmId, u64)| {
            let mut outs = outs.iter();
            outs.any(|(other, out)| (other == by) & (said < out))
        };
        there.retain(|word| !is_over(word));
        let off = |(_, said): &(RealmId, u64)| said.abs_diff(t);
        let (nearest, newest) = (
            there.iter().map(off).min(),
            last.iter().map(|word| word.1).max(),
        );
        there.retain(|word| (Some(off(word)) == nearest) & (Some(word.1) >= newest));
        last.retain(|word| there.is_empty() & (Some(word.1) == newest));
        [there, last]
    }

    /// ★ Whether the gateway knows at the tick `t` where `realm` is, by the windows `way` of a picture (F8-16a, rule 17): a
    /// computer names it; or nobody does, between two computers, and its last word goes on still. ★ That word must be of the
    /// stay before this one. (CORRECTED; FOUND by a wide run: the galaxy's computer hung, a ship went from System 8 into System
    /// 7, which nobody of the picture shows, and it came back into System 8. It is known when System 8's computer names it.)
    ///
    /// ★ And the picture of the tick before had it, `was_there`, or a level of the picture's own windows names it (CORRECTED by F8-16c, rule
    /// C-6: no old word brings anybody back. FOUND by a wide run: the computer of the star system round a player hung for a second, and a
    /// ship flew into it meanwhile. The picture that came back with its first word has the ship when that computer names it, one tick later.
    /// And by a wider one: a player's ship flew into System 7, whose new window named a shuttle there, and the picture of that tick was
    /// still made of the old way up.)
    pub(super) fn is_known(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
        was_there: bool,
    ) -> bool {
        let came = self.stay_before(realm, t);
        let [there, last] = self.words_of(way, realm, t);
        let mut said = there.iter().chain(&last).map(|(_, said)| *said);
        let is_said = said.any(|said| (said + NOTED >= t) & (said >= came));
        let is_named = self.stood(t)[&realm].named_from <= t;
        (is_named | is_said) & (was_there | !there.is_empty())
    }

    /// ★ For how many ticks the world went on behind the word `said`, up to the tick `t`: in a silence of everybody it stands still
    /// ([`crate::words::Spoken::world_ticks`]). The gateway hears no last word that is older than a silence can be. (★ CORRECTED with the rule by
    /// F8-16c: it was in how many of these ticks the computer of the player's own realm spoke.)
    fn passed(&self, said: u64, t: u64) -> u64 {
        let still = self.silence_behind(said, t);
        t.saturating_sub(said) - still.map_or(0, |still| still.end - still.start)
    }

    /// The last silence of everybody behind the word `said` and before the tick `t`, where it is longer than one hold.
    fn silence_behind(&self, said: u64, t: u64) -> Option<Range<u64>> {
        let silence = self
            .silence
            .as_ref()
            .filter(|silence| silence.ticks.end <= t)?;
        let Range { start, end } = silence.ticks;
        let still = start.max(said + 1)..end;
        let is_long = silence.is_long & (said < start);
        (is_long | (end.saturating_sub(still.start) >= HOLD)).then_some(still)
    }

    /// ★ BY HOW MANY TICKS THE LAST WORD OF `realm` STANDS AHEAD OF ITS WORLD in a picture of tick `t` made of the windows `way`; none, where a level still names it to these players
    /// (ADDED with the lists that change over the pauses; FOUND by three wide runs). The computer of the realm round it paused behind that word, and with its first level behind the pause
    /// nobody of these players has the realm in range any more. So no word says for how long it stood. The word goes on to the picture's tick, or to the silence of everybody.
    ///
    /// **Example.** System 8's computer pauses for 32 ticks, and the galaxy's goes on. A planet of System 8 is out of a pilot's range from the first tick behind that. For a moment more
    /// it stands in the pilot's sky where it would be without the pause, 32 ticks ahead of its world.
    pub(super) fn went_ahead(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
    ) -> Vec<i64> {
        let (now, [_, last]) = (self.stood(t), self.words_of(way, realm, t));
        let last = last
            .into_iter()
            .filter(|(by, _)| now[&realm].parent == Some(*by));
        let ahead = last.filter_map(|(by, said)| {
            let stood = now[&by].paused - self.past.get(&said)?[&by].paused;
            let still = self.silence_behind(said, t);
            let until = still.map_or(t, |still| still.start - 1);
            Some(until as i64 - t as i64 + stood as i64)
        });
        ahead.collect()
    }

    /// The first tick of the stay of `realm` before the one that it is in at the tick `t`, as far as the story remembers.
    fn stay_before(&self, realm: RealmId, t: u64) -> u64 {
        let past = self.past.range(..=t).rev();
        let stays = past.map(|(at, world)| (*at, world[&realm].parent));
        let now = self.stood(t)[&realm].parent;
        let mut before = stays.skip_while(|(_, parent)| *parent == now).peekable();
        let stay = before.peek().map(|(_, parent)| *parent);
        let ticks = before.take_while(|(_, parent)| Some(*parent) == stay);
        ticks.last().map_or(0, |(at, _)| at)
    }

    /// Whether the word of the inside of the ship `holder` speaks for `inside` in a picture of tick `t` made of the windows `way`, and names it
    /// (F8-16c, rule C-6).
    pub(super) fn is_named_in(
        &self,
        way: &[(WindowId, RealmId)],
        (holder, inside): (RealmId, RealmId),
        t: u64,
    ) -> bool {
        let [there, _] = self.words_of(way, inside, t);
        there.iter().any(|(by, _)| *by == holder)
    }

    /// Whether a computer of the ways up `way` tells who is in the ship `holder` in a picture of tick `t`: the ship is round the player; or it
    /// stands in one of these realms, and a window shows who is in it and holds a word of that. (Nobody tells who is in a ship in another realm.)
    pub(super) fn tells_who_is_in(
        &self,
        way: &[(WindowId, RealmId)],
        holder: RealmId,
        t: u64,
    ) -> bool {
        let is_own = |realm: RealmId| way.iter().any(|(_, author)| *author == realm);
        let mut looks = way.iter().filter_map(|(window, _)| self.looks(*window));
        let relays = |looks: Looks<'_>| looks.inside_of(holder).is_some() && looks.shows(holder, t);
        let is_here = self.stood(t)[&holder].parent.is_some_and(is_own);
        is_own(holder) | (is_here & self.is_drawn(holder) && looks.any(relays))
    }

    /// Each ship that stood in another ship, or on the third planet, in a tick behind `seen` and up to `t`, or in the tick `t`, while no computer of the ways up `way` told who is in that; with the last such
    /// tick. (On a planet too: CORRECTED, FOUND by a reader. A carrier that lands on the third planet is out for a player in another star system until the next computer tells of it.)
    ///
    /// (★ CORRECTED, FOUND by a random story: the tick `t` alone was asked, and `seen` is the tick of the picture before. The line of the computer of the player's own ship was cut for half a second, so
    /// there was no picture. In that time a shuttle docked into a carrier that is out of the player's range, and it took off again.)
    pub(super) fn untold_since(
        &self,
        way: &[(WindowId, RealmId)],
        seen: u64,
        t: u64,
    ) -> BTreeMap<RealmId, u64> {
        let ticks = self.past.range((seen + 1).min(t)..=t);
        let untold = ticks.flat_map(|(then, world)| {
            let ships = world.iter().filter(|(realm, _)| flies(**realm));
            let untold = ships.filter(move |(_, place)| {
                let is_inside =
                    |holder: &RealmId| matches!(holder, RealmId::Ship(_)) | (*holder == THIRD);
                let holder = place.parent.filter(is_inside);
                holder.is_some_and(|holder| !self.tells_who_is_in(way, holder, *then))
            });
            untold.map(move |(realm, _)| (*realm, *then))
        });
        untold.collect()
    }

    /// Whether a thing whose last word of the computer of `by` is of the tick `said` goes on by that word in a picture of tick `t` in any
    /// case (F8-16a, rule 17): for as many ticks behind the first level without it as a new picture waits for an old one.
    fn is_young(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        word: (RealmId, u64),
        t: u64,
    ) -> bool {
        let outs = self.outs_behind(way, realm, word, t);
        outs.iter().all(|out| t < out + COPY_TICKS)
    }

    /// ★ WHO IS IN THE PICTURE STAYS IN IT (F8-16a and F8-16c, rule 17): whether a picture of tick `t` made of the windows `way` must have `realm`,
    /// which the picture before had as `had` says. Nobody names it, and its last word is not older than the one that it stood by. It left the
    /// words of that computer a moment ago; or it is on its way ([`Story::goes_into`]). Then the realm whose computer said it last. (A new
    /// picture can be of an earlier tick than the one before: [`is_no_older`].)
    ///
    /// (★ RESTATED by F8-16c, F39 and F40: this was asked of the hull that crosses and of what stands in a ship. And whether the picture hears who is
    /// in a realm was asked of then, and not of now.)
    pub(super) fn stays(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
        had: Stood,
    ) -> Option<RealmId> {
        let [there, last] = self.words_of(way, realm, t);
        let goes_on = |word: &(RealmId, u64)| {
            let is_young = self.is_young(way, realm, *word, t);
            is_young | self.goes_into(way, realm, *word, t, true).is_some()
        };
        let mut last = last.into_iter().filter(|_| there.is_empty());
        let is_no_older = |word: &(RealmId, u64)| {
            let outs = self.outs_behind(way, realm, *word, t);
            is_no_older(*word, &outs, had, t)
        };
        let stays = last.find(|word| is_no_older(word) && goes_on(word));
        stays.map(|(by, _)| by)
    }

    /// ★ Whether a picture of tick `t` made of the windows `way` can have the ship `realm` (F8-16c, rules C-6 and 17). It is round the
    /// player's own realm, or a level that speaks for the tick names it, or somebody says that it stands still. Or the picture had it before,
    /// `was_there`, and it left its last computer's words a moment ago (so many levels of the player's own realm came since the one that names
    /// it no more), or it is on its way ([`Story::goes_into`]): nobody comes back by an old word.
    ///
    /// (★ CORRECTED, FOUND by an outside reader: the gate let what stands in a ship stay for as long as any computer was late, as the rule
    /// itself did then, and it asked this of no other ship. So it saw no ghost. ★ And before, FOUND by a wide run: the levels were counted
    /// from the last word. Behind an outage of everybody these two are far apart.)
    pub(super) fn may_have(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
        was_there: bool,
    ) -> bool {
        let [there, last] = self.words_of(way, realm, t);
        let own = way.first().and_then(|(own, _)| self.looks(*own));
        let own = own.and_then(Looks::levels);
        let left_lately = |word: &(RealmId, u64)| {
            let outs = self.outs_behind(way, realm, *word, t);
            let out = outs.into_iter().max().unwrap_or(word.1 + 1);
            let since = own.into_iter().flat_map(|own| own.levels.range(out..));
            since.take_while(|(at, _)| **at <= t).count() as u64 <= COPY_TICKS + 1
        };
        let goes_on = |word: &(RealmId, u64)| {
            left_lately(word) || self.goes_into(way, realm, *word, t, false).is_some()
        };
        // (One that stood still, up to a statement that names it no more, left its author's words with that one.)
        let still = way
            .iter()
            .filter_map(|(window, author)| Some((*author, self.looks(*window)?.stands(realm, t)?)));
        let mut still = still.map(|(author, left)| {
            let levels = |out: u64| {
                own.into_iter()
                    .flat_map(move |own| own.levels.range(out..=t))
            };
            let lately = |out: &u64| levels(*out).count() as u64 <= COPY_TICKS + 1;
            let goes_on = |out: u64| self.goes_into(way, realm, (author, out - 1), t, false);
            left.is_none_or(|out| was_there && (lately(&out) || goes_on(out).is_some()))
        });
        let is_still = still.any(|stays| stays);
        let is_round = way.iter().any(|(_, author)| *author == realm);
        is_round | !there.is_empty() | is_still | (was_there && last.iter().any(goes_on))
    }

    /// ★ Whether `realm` was so in a tick behind `seen`, the tick of the picture before, and up to `t`, or in the tick `t` ([`Story::is_out_of_range`]; CORRECTED, FOUND by a random story at 20 ticks a
    /// second: the tick `t` alone was asked). The line of the computer of the player's own ship was cut for a second, so there was no picture. In that time a carrier flew out of System 7 into the
    /// galaxy, where it is out of the player's range, and it flew back in the very tick in which that line was back.
    pub(super) fn was_out_of_range(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        seen: u64,
        t: u64,
    ) -> bool {
        let mut ticks = (seen + 1).min(t)..=t;
        ticks.any(|then| self.past.contains_key(&then) && self.is_out_of_range(way, realm, then))
    }

    /// Whether a window of `way` holds a word by which a picture of tick `t` can have `realm`, which the picture before had as `stood` says: a level
    /// or an inside names it for that tick; or did so before, and that word is not older than the one that it stood by; or the author says that
    /// it stands still, in range ([`Story::stands_there`]). (★ CORRECTED twice, FOUND by the two casts: one of which the author said so before counted
    /// too, and for one tick one that the list had let go of. A shuttle that was parked in the player's own ship went out of range, and it was
    /// back in range a fifth of a second later.)
    pub(super) fn is_heard_of(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
        had: Stood,
    ) -> bool {
        let [there, last] = self.words_of(way, realm, t);
        let mut windows = way.iter();
        let is_still = windows.any(|(window, _)| self.stands_there(*window, realm, t));
        let is_no_older = |word: &(RealmId, u64)| {
            let outs = self.outs_behind(way, realm, *word, t);
            is_no_older(*word, &outs, had, t)
        };
        is_still | !there.is_empty() | last.iter().any(is_no_older)
    }

    /// ★ Whether `realm` IS OUT OF RANGE for the lookers in one of the realms of `way` (F8-17b, stages S5 and S6): it flies there at the tick `t`, the computer has it as its
    /// own, and the level of that tick does not name it, because each list of the gateway let go of it; or it does, and the list of these lookers let go of it. ★ Or it stands in a ship of which that
    /// holds, so the picture does not have the ship.
    pub(super) fn is_out_of_range(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        t: u64,
    ) -> bool {
        let place = &self.stood(t)[&realm];
        let round = way.iter().find(|(_, author)| place.parent == Some(*author));
        let looks = round.and_then(|(window, _)| self.looks(*window));
        // (★ Asked of the level that speaks for the picture. FOUND by a wide run at 20 ticks a second: the player's own ship was heard again behind a cut line, one tick ahead of
        // System 7. A shuttle had left the carrier's hangar meanwhile and flew beside it, out of range, and System 7's level of the tick before said so.)
        let speaks = looks.and_then(|looks| {
            let at = looks.nearest(t)?;
            let names = looks.levels()?.levels.get(&at)?;
            Some((at, !names.contains(&realm) | !looks.has_row(realm, at)))
        });
        let is_out = speaks.is_some_and(|(at, is_far)| is_far & (place.named_from <= at));
        let is_out = is_out & place.moves;
        // (★ One that somebody steers can rest there: then the list alone says who has it in range.)
        let is_let_go = looks.is_some_and(|looks| !looks.own.in_range.contains(&realm));
        let is_out = is_out | (self.can_rest(realm) & !place.moves & is_let_go);
        let is_way = |realm: &RealmId| way.iter().any(|(_, author)| author == realm);
        let holder = place
            .parent
            .filter(|holder| flies(*holder) & !is_way(holder));
        is_out | holder.is_some_and(|holder| !self.is_drawn(holder))
    }

    /// Whether a computer of the windows `way` names `realm` for the tick `t`, by a level or by what it says of the inside of a ship.
    pub(super) fn is_named(&self, way: &[(WindowId, RealmId)], realm: RealmId, t: u64) -> bool {
        let [there, _] = self.words_of(way, realm, t);
        !there.is_empty()
    }

    /// Whether one of `realms` changes its parent at most `ticks` ticks before or behind the tick `t`.
    pub(super) fn crosses_about(&self, realms: &[RealmId], t: u64, ticks: u64) -> bool {
        self.crosses_in(realms, t.saturating_sub(ticks)..=t + ticks)
    }

    /// ★ Whether `realm`, or one of the realms round it, flew over an edge so shortly before the tick `t` that the computer behind the edge can have spoken to the windows of `realm` no earlier (F8-17b): the
    /// orchestrator's note of it comes up to [`NOTED_LATEST`] ticks late, the word that opens a window is one tick on its way, and a word of a computer comes up to [`LATEST`] ticks late.
    pub(super) fn crossed_lately(&self, realm: RealmId, t: u64) -> bool {
        let world = self.stood(t);
        let up = std::iter::successors(Some(realm), |realm| world.get(realm)?.parent);
        let up: Vec<RealmId> = up.collect();
        let ticks = NOTED_LATEST + 1 + LATEST;
        self.crosses_in(&up, t.saturating_sub(ticks)..=t)
    }

    /// Whether one of `realms` changes its parent in the ticks `about`.
    fn crosses_in(&self, realms: &[RealmId], about: std::ops::RangeInclusive<u64>) -> bool {
        let about = self.past.range(about);
        let worlds: Vec<&World> = about.map(|(_, world)| world).collect();
        let parent = |world: &World, realm: &RealmId| world.get(realm).map(|place| place.parent);
        let mut both = worlds.windows(2);
        both.any(|both| {
            let mut realms = realms.iter();
            realms.any(|realm| parent(both[0], realm) != parent(both[1], realm))
        })
    }

    /// Where the orchestrator's notes that came have `realm` at the tick `t`: the tick of the first note of that stay, and the realm.
    fn noted_at(&self, realm: RealmId, t: u64) -> Option<(u64, RealmId)> {
        let (_, stays) = self.noted.get(&realm)?;
        stays.iter().rfind(|(since, _)| *since <= t).copied()
    }

    /// ★ The realm that `realm` is on its way into in a picture of tick `t` made of the windows `way`, where the computer of `by` said it last,
    /// with the tick `said` (F8-16c, rule 17). The newest of the orchestrator's notes that came says so: into another realm, or into the same
    /// one since then. And the picture hears now who is in that realm: it is one of the way up; or it stands in one of them, and a window of the way
    /// shows who is in it.
    ///
    /// Where that realm stands, the gateway hears some ticks late. So `surely` asks for a realm of the way in the world of each of the last
    /// ticks and in its newest note, and without it one of them is enough.
    ///
    /// ★ One that arrived is on its way no more, in range or not (CORRECTED with G-ROWS-IN-RANGE 5): the computer of that realm, where it is one of the way up, has it by a word that
    /// is newer than the last one of `by`. (A story showed such a ship for one second, and the judge let it stay.)
    fn goes_into(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        (by, said): (RealmId, u64),
        t: u64,
        surely: bool,
    ) -> Option<RealmId> {
        let (since, into) = self.noted_at(realm, t)?;
        let outs = self.outs_behind(way, realm, (by, said), t);
        let is_since = outs.iter().all(|out| since > *out);
        let is_own = |realm: RealmId| way.iter().any(|(_, author)| *author == realm);
        let mut looks = way.iter().filter_map(|(window, _)| self.looks(*window));
        let is_shown = self.is_drawn(into) && looks.any(|looks| looks.shows(into, t));
        let lately = self.past.range(t.saturating_sub(NOTED_LATEST)..=t);
        let round = lately.map(|(_, world)| world[&into].parent);
        let noted = self.noted_at(into, t).map(|(_, round)| Some(round));
        let mut round = round.chain(noted).map(|round| round.is_some_and(is_own));
        let is_here = if surely {
            round.all(|is_own| is_own)
        } else {
            round.any(|is_own| is_own)
        };
        let is_heard = is_own(into) | (is_shown & is_here);
        let own = way.iter().filter(|(_, author)| *author == into);
        let mut own = own.filter_map(|(window, _)| self.looks(*window));
        let has_it = |looks: Looks<'_>| {
            let level = looks.nearest(t).filter(|level| *level > said);
            level.is_some_and(|level| looks.has(realm, level))
        };
        let is_there = own.any(has_it);
        (((into != by) | is_since) & is_heard & !is_there).then_some(into)
    }

    /// The first level of the computer of `by` behind its word of the tick `said` about `realm` that names it no more, as each ring of that
    /// computer's words in the windows `way` has it: its own window, and what another one relays of it. A ring that began behind the word
    /// says so with its first level. (★ CORRECTED, FOUND by the second cast: one ring spoke for all. The levels of the first one were lost on the way
    /// for half a second, and the other one named the ship no more all that time.) Where no ring heard that it left, the orchestrator's note of the
    /// tick `t` says it, if there is one.
    fn outs_behind(
        &self,
        way: &[(WindowId, RealmId)],
        realm: RealmId,
        (by, said): (RealmId, u64),
        t: u64,
    ) -> Vec<u64> {
        let rings = way.iter().flat_map(|(window, author)| {
            let words = self.looks(*window).map(|looks| &looks.said.words);
            let own = words.filter(|_| *author == by);
            let own = own.and_then(|words| words.get(&None));
            let words = words.filter(|_| self.reads(way, *window, by, t));
            own.into_iter()
                .chain(words.and_then(|words| words.get(&Some(by))))
        });
        let outs = rings.filter_map(|moved| {
            let mut levels = moved.levels.range(said + 1..);
            let began = moved.began.filter(|began| *began > said);
            let lacks = levels.find(|(_, names)| !names.contains(&realm));
            let lacks = lacks.map(|(at, _)| *at);
            if moved.levels.contains_key(&said) {
                lacks
            } else {
                began
            }
        });
        let outs: Vec<u64> = outs.collect();
        let went = self.noted_at(realm, t).filter(|_| outs.is_empty());
        let went = went.filter(|(since, into)| (*since > said) & (*into != by));
        outs.into_iter()
            .chain(went.map(|(since, _)| since))
            .collect()
    }

    /// The first tick of the stay that `realm` is in at the tick `t`; none where the story does not remember it.
    pub(super) fn came_at(&self, realm: RealmId, t: u64) -> Option<u64> {
        let now = self.stood(t)[&realm].parent;
        let mut before = self.past.range(..=t).rev();
        let last = before.find(|(_, world)| world[&realm].parent != now);
        last.map(|(at, _)| at + 1)
    }

    /// Whether one of `windows` knew at the tick `t` how `realm` turns: it heard two words of it beside each other, and that is
    /// less than a beat ago. (The gateway keeps what it heard for two beats.) The words are of the computer of `by`, whose word
    /// the picture shows, or they are not of a later tick. (★ CORRECTED; FOUND by a wide run: a hull crossed in the first ticks
    /// behind a login. The picture had it by its one word on this side of the edge, and the two on the other side came later.)
    /// ★ And they are of the stay that the realm is in, or they go up to its beginning. (CORRECTED, FOUND by a reader with a beat of 25 ticks: a carrier flew into System 8 with a
    /// shuttle in its hangar, and from then on nobody told the player in System 7 of the hangar. Eighteen ticks later the shuttle took off. System 8's first word of it says how it
    /// stands, and nobody saw it before.)
    pub(super) fn knew_its_turn(
        &self,
        windows: &[WindowId],
        (realm, by): (RealmId, Option<RealmId>),
        t: u64,
    ) -> bool {
        let author_of = |node: NodeId| {
            let mut places = self.places.iter();
            let found = places.find(|(_, place)| place.node == node);
            found.map(|(author, _)| *author)
        };
        let heard = windows.iter().filter_map(|window| {
            let author = author_of(self.open.get(window)?.node);
            Some((author, self.looks(*window)?.said))
        });
        let mut words = heard.flat_map(|(author, heard)| {
            let words = heard.words.iter();
            words.map(move |(inside, moved)| (inside.or(author), moved))
        });
        let came = self.came_at(realm, t);
        let is_of_the_stay = |said: u64| came.is_none_or(|came| said + 1 >= came);
        words.any(|(computer, moved)| {
            let knew = moved.knew.get(&realm).copied();
            let knew = knew.filter(|said| (t < said + BEAT) & is_of_the_stay(*said));
            knew.is_some_and(|said| (said <= t) | (computer == by))
        })
    }

    /// The computer of `realm` is heard `lag` ticks late from now on.
    pub(super) fn lags(&mut self, realm: RealmId, lag: u64) {
        self.places.get_mut(&realm).expect("a realm").lag = lag;
    }

    /// The words of `realm`'s computer come `apart` ticks behind its levels from now on.
    pub(super) fn comes_apart(&mut self, realm: RealmId, apart: u64) {
        self.places.get_mut(&realm).expect("a realm").apart = apart;
    }

    /// The levels of `realm`'s computer come `waits` ticks behind its words from now on.
    pub(super) fn levels_wait(&mut self, realm: RealmId, waits: u64) {
        self.places.get_mut(&realm).expect("a realm").waits = waits;
    }

    /// Nobody who looks now has `child` in range any more. Who looks later has.
    pub(super) fn nobody_sees(&mut self, child: RealmId) {
        let node = self.places[&child].parent.map(|round| self.node_of(round));
        let open = self.open.values_mut();
        let open = open.filter(|open| Some(open.node) == node);
        open.for_each(|open| {
            open.unseen.insert(child);
        });
    }

    /// What `realm`'s computer says of the players in it is lost in these ticks.
    pub(super) fn loses_rows(&mut self, realm: RealmId, ticks: Range<u64>) {
        self.lost_rows.insert(realm, ticks);
    }

    /// ★ One player alone sees `child` from `realm` (F8-16a): it leaves the list of who is in range there when the copy of a
    /// player who was handed over ends.
    pub(super) fn one_sees(&mut self, realm: RealmId, child: RealmId) {
        self.seen_by_one.insert(realm, child);
    }

    /// The computer of `realm` says nothing before tick `until`.
    pub(super) fn stops(&mut self, realm: RealmId, until: u64) {
        self.places.get_mut(&realm).expect("a realm").sleeps = 0..until;
    }

    /// ★ The line between the computer of `realm` and the gateway is cut in these ticks (F8-17b, stage S5). That computer works on: the ships in its realm fly, land and
    /// take off, and it says so. Its levels of these ticks are lost, its words wait until the line is back, and so do the gateway's words to it.
    pub(super) fn is_cut_off(&mut self, realm: RealmId, ticks: Range<u64>) {
        self.places.get_mut(&realm).expect("a realm").cut = ticks;
    }

    /// Whether the session of `client` pauses in tick `at`.
    pub(super) fn pauses(&self, client: NodeId, at: u64) -> bool {
        let pause = self.pauses.get(&client);
        pause.is_some_and(|pause| pause.contains(&at))
    }

    /// ★ Whether a computer round the one of `realm` hung a moment before the tick `at` of a picture ([`HANGS`]). After its
    /// first word a picture is whole again some ticks later, as late as a frame comes. (★ CORRECTED by F8-16a: the gate asked
    /// for the tick that it ran, and on a bad line a picture stands some ticks behind it.)
    pub(super) fn hangs_round(&self, realm: RealmId, at: u64) -> bool {
        // (Whoever was round it in these ticks: a hull can fly out of the star system whose computer hung.)
        let lately = self.past.range(at.saturating_sub(HANGS)..=at);
        let mut round = lately.flat_map(|(_, world)| {
            let above = |realm: &RealmId| world[realm].parent;
            std::iter::successors(above(&realm), above)
        });
        round.any(|other| self.hung.get(&other).is_some_and(|hung| hung + HANGS >= at))
    }

    /// ★ THE ORCHESTRATOR GOES OUT in tick `at` (the pause of F8-3). Each session and each computer stands still from a tick
    /// of its own on, within a beat, as its last word from the directory grows old. When the orchestrator is back, each
    /// session goes on within a beat, at the answer to its own head; a computer waits one beat more at most, for the heads
    /// of its children.
    fn goes_out(&mut self, at: u64) {
        let back = at + BEAT + self.roll(OUTAGE);
        let realms: Vec<RealmId> = self.places.keys().copied().collect();
        for realm in realms {
            let sleeps = at + self.roll(BEAT)..back + self.roll(2 * BEAT);
            self.places.get_mut(&realm).expect("a realm").sleeps = sleeps;
        }
        let clients: Vec<NodeId> = self.players.iter().map(|(client, _)| *client).collect();
        for client in clients {
            let pause = at + self.roll(BEAT)..back + self.roll(BEAT);
            self.pauses.insert(client, pause);
        }
        (self.back_at, self.out_again) = (back, back + 4 * BEAT + self.roll(8 * BEAT));
        self.outages += 1;
    }

    /// `realm` stands at `at_m` in `parent`'s frame at tick `at` and moves with `vel` from there.
    pub(super) fn puts(
        &mut self,
        realm: RealmId,
        at: u64,
        parent: RealmId,
        at_m: DVec3,
        vel: DVec3,
    ) {
        let place = self.places.get_mut(&realm).expect("a realm");
        (place.parent, place.moves) = (Some(parent), vel != DVec3::ZERO);
        place.goes_from(at, at_m, vel);
    }

    /// Where `realm` stands in its parent's frame at tick `at`, and how it moves there.
    pub(super) fn stands_at(&self, realm: RealmId, at: u64) -> (DVec3, DVec3) {
        let place = &self.places[&realm];
        (place.here(at), place.speed(at))
    }

    /// The computer of `realm`.
    pub(super) fn node_of(&self, realm: RealmId) -> NodeId {
        self.places[&realm].node
    }

    /// ★ The computer of `realm` died, and `node` takes the realm over: the gateway is told so, and it opens its windows
    /// there (F8-16a).
    pub(super) fn is_taken_over(&mut self, rig: &mut Rig, realm: RealmId, node: NodeId) {
        let place = self.places.get_mut(&realm).expect("a realm");
        let dead = std::mem::replace(&mut place.node, node);
        self.open.retain(|_, open| open.node != dead);
        self.to_all.remove(&dead);
        self.names_the_computers(rig);
    }

    /// ★ The hull `realm` flies off in tick `at` from where it stands, or it comes to a stop there. For some ticks more it
    /// counts as one that moves, at no speed; then it stands still. (★ CORRECTED by F8-16a: it stopped in full
    /// flight, and it jumped to another place. No thing of the game does so.)
    pub(super) fn parks(&mut self, realm: RealmId, at: u64) {
        if self.settles.iter().any(|(_, hull)| *hull == realm) {
            return;
        }
        let is_steered = self.can_rest(realm);
        let place = self.places.get_mut(&realm).expect("a hull");
        let (here, stops) = (place.here(at), place.moves);
        // (Nobody pushes a ship that rests, and its pilot pushes again when it flies.)
        if is_steered {
            std::mem::swap(&mut place.swing_m, &mut place.pushes_m);
        }
        place.goes_from(at, here, DVec3::Y * 150.0 * f64::from(u8::from(!stops)));
        place.moves = true;
        self.settles.extend(stops.then_some((at + SETTLES, realm)));
        self.took_off.extend((!stops).then_some((realm, at)));
        self.landed += u64::from(stops);
        self.rested += u64::from(stops & is_steered);
    }

    /// ★ Whether `realm` is a ship that somebody steers and that lands now and then: in a busy world alone ([`Cast::Third`]).
    pub(super) fn can_rest(&self, realm: RealmId) -> bool {
        self.cast.is_busy() & self.steered().contains(&realm)
    }

    /// The ships that somebody steers. (The carrier stands there twice, so it lands more often.)
    fn steered(&self) -> [RealmId; 6] {
        let [one, two, four, five] = [1, 2, 4, 5].map(ship);
        [self.carrier, one, self.carrier, two, four, five]
    }

    /// Whether the ship `realm` flies in tick `at`, and did not take off in this very one.
    fn flies_on(&self, realm: RealmId, at: u64) -> bool {
        let took_off = self.took_off.get(&realm);
        let is_settling = self.settles.iter().any(|(_, hull)| *hull == realm);
        self.places[&realm].moves & !is_settling & took_off.is_none_or(|since| at > *since)
    }

    /// Whether nobody crosses at one of `sides` in tick `at` ([`Story::draws`]).
    fn waits_at(&self, sides: &[RealmId], at: u64) -> bool {
        let is_out = (self.line == Line::Pauses) & (at < self.back_at + BEAT);
        let works = |side: &RealmId| {
            let mut lately = at.saturating_sub(BEAT)..=at;
            lately.all(|at| self.is_heard(*side, at))
        };
        is_out | !sides.iter().all(works)
    }

    /// ★ WHAT HAPPENS IN A BUSY WORLD BESIDE ([`Cast::Third`]), in tick `at`: one time in twelve ticks a ship that somebody steers comes to rest where it is, or takes off; and one time in
    /// twelve somebody goes through a door. Each by a draw of its own. (Near an outage nobody does, as with the parked hulls: [`Story::draws`].)
    fn is_busy_in(&mut self, rig: &mut Rig, at: u64) {
        let mut draw = self.rests_draw;
        let [rests, k] = [12, 6].map(|n| next_of(&mut draw, n));
        self.rests_draw = draw;
        let is_far = (at >= self.back_at + 2 * HOLD) & (at + HOLD <= self.out_again);
        let is_near_an_outage = (self.line == Line::Pauses) & !is_far;
        let ship = self.steered()[k as usize];
        let place = &self.places[&ship];
        let is_settled = place.named_from.max(place.relayed_from) + SETTLES <= at;
        let is_free = is_settled & self.turns_back.is_none_or(|back| back < at);
        let round = place.parent.expect("a ship that somebody steers flies");
        if (rests == 0) & is_free & !is_near_an_outage & !self.waits_at(&[round], at) {
            self.parks(ship, at);
        }
        if let Some((client, next)) = self.goes_through_a_door(at).filter(|_| !is_near_an_outage) {
            self.crossed_at = at;
            self.doors_again.insert(client, at + COPY_LASTS + LATEST);
            self.doors += 1;
            self.stand(rig, at, client, next);
        }
    }

    /// Who goes through a door in tick `at`, and into which realm: into a ship in the same realm, or out of the own ship. Not the pilot of the ship that crosses, nor the walker, whose door
    /// has a draw since F8-15e. (No door of a ship that ends, or that its realm's computer does not say yet.)
    fn goes_through_a_door(&mut self, at: u64) -> Option<(NodeId, RealmId)> {
        let mut draw = self.doors_draw;
        let [goes, who, which] = [12, 5, 64].map(|n| next_of(&mut draw, n) as usize);
        self.doors_draw = draw;
        let (client, realm) = *self
            .players
            .get([0, 1, 4, 5, 6][who])
            .filter(|_| goes == 0)?;
        let ends = ENDS.into_iter().map(|(k, _)| k);
        let ends: BTreeSet<RealmId> = ends.chain(BUILT).chain([FLOATS]).map(ship).collect();
        let has_a_door = |ship: &RealmId| {
            let place = &self.places[ship];
            let is_said = place.named_from.max(place.relayed_from) <= at;
            matches!(ship, RealmId::Ship(_)) & is_said & !ends.contains(ship)
        };
        let ships = self.places.iter();
        let ships = ships.filter(|(ship, place)| (place.parent == Some(realm)) & has_a_door(ship));
        let out = self.places[&realm].parent.filter(|_| has_a_door(&realm));
        let doors: Vec<RealmId> = out
            .into_iter()
            .chain(ships.map(|(ship, _)| *ship))
            .collect();
        let next = *doors.get(which % doors.len().max(1))?;
        let again = self.doors_again.get(&client);
        let can = again.is_none_or(|again| *again <= at) & !self.waits_at(&[realm, next], at);
        can.then_some((client, next))
    }

    /// The hulls that came to a stop some ticks ago stand still from the tick `at` on ([`SETTLES`]).
    fn settle(&mut self, at: u64) {
        for (_, hull) in self.settles.iter().filter(|(end, _)| *end == at) {
            self.places.get_mut(hull).expect("a hull").moves = false;
        }
        self.settles.retain(|(end, _)| *end > at);
    }

    /// ★ From the beginning the shuttle `inside` is parked in the hull `holder`, and in no other one.
    pub(super) fn is_a_hangar(&mut self, holder: RealmId, inside: RealmId) {
        self.hangars.retain(|(_, other)| *other != inside);
        self.hangars.push((holder, inside));
        self.puts(inside, 0, holder, DVec3::new(30.0, 3.75, 0.0), DVec3::ZERO);
    }

    /// Whether the level of the tick `at` that the gateway has of the realm round `child` names it.
    pub(super) fn is_in_its_level(&self, child: RealmId, at: u64) -> bool {
        let round = self.places[&child].parent.expect("a ship is in a realm");
        let window = self.to_all[&self.node_of(round)];
        let own = self
            .heard
            .get(&window)
            .and_then(|heard| heard.words.get(&None));
        let level = own.and_then(|own| own.levels.get(&at));
        level.is_some_and(|names| names.contains(&child))
    }

    /// The gateway knows the computer of each realm, as the directory tells it.
    pub(super) fn names_the_computers(&self, rig: &mut Rig) {
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        for (realm, place) in &self.places {
            sessions.realm_heads.is_given(*realm, place.node);
        }
    }

    /// `realm` has a solved ground from now on, or another one.
    pub(super) fn solves(&mut self, realm: RealmId) {
        let place = self.places.get_mut(&realm).expect("a realm");
        (place.ground, place.look) = (Some(place.ground.unwrap_or(0) + 1), place.look + 1);
    }

    /// The realms from the root down to `realm`.
    fn lineage(&self, realm: RealmId) -> Vec<RealmId> {
        let up = std::iter::successors(Some(realm), |r| self.places[r].parent);
        let mut chain: Vec<RealmId> = up.collect();
        chain.reverse();
        chain
    }

    /// The player behind `client` stands in `realm` from tick `at` on; the realm that it left is heard for some ticks
    /// more.
    ///
    /// ★ By the gateway's own functions (F8-16a), so the player's rows find their way to the client. Where the player stood
    /// there already, its hull crossed with it: the orchestrator's note says so, and only the realms round it are others.
    pub(super) fn stand(&mut self, rig: &mut Rig, at: u64, client: NodeId, realm: RealmId) {
        let (node, lineage) = (self.places[&realm].node, self.lineage(realm));
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        let sid = sessions.by_client[&client];
        let left = sessions.by_session[&sid].realm;
        let is_a_door = |left: &RealmId| {
            let is_in = |one: &RealmId, other: &RealmId| self.places[one].parent == Some(*other);
            self.cast.is_busy() & (is_in(&realm, left) | is_in(left, &realm))
        };
        if left == Some(realm) {
            self.says_where(realm, at);
        } else if let Some(left) = left.filter(is_a_door) {
            // (As the gateway learns it behind the prepare. What it knew of the ways up before stays.)
            sessions.parents.came(realm, left, TickId(at));
        } else {
            sessions.parents.stand(&lineage);
        }
        sessions.parents.is_served(realm, node, TickId(at));
        let session = sessions.by_session.get_mut(&sid).expect("a player");
        let left = session.subs.keys().filter(|old| **old != node);
        let end = at + 2 * BEAT;
        self.leaving.extend(left.map(|old| (end, client, *old)));
        self.leaving
            .retain(|(_, who, old)| (*who != client) | (*old != node));
        let open = session.subs.get(&node).map(|record| record.sub);
        if open.is_some() & (session.realm == Some(realm)) {
            return;
        }
        let mut words = OutboundBox::default();
        let sub = open.or_else(|| {
            let frame = frame_in(realm);
            sessions.open_sub(sid, node, frame, Fence(1), &mut words)
        });
        let session = sessions.by_session.get_mut(&sid).expect("a player");
        session.home_shard = Some(node);
        let sub = sub.expect("the player's picture is open");
        avatar_stands_in(session, player_of(client), sub, realm, &mut words);
        self.carries(at, client, realm);
    }

    /// The orchestrator's note of tick `at`, which goes to each gateway: in which realm the hull `hull` is now.
    fn says_where(&mut self, hull: RealmId, at: u64) {
        let lineage = self.lineage(hull);
        let round = lineage[lineage.len() - 2];
        self.on_the_way.push(Word {
            at: at + self.note_lag,
            message: super::chains::note(&lineage, self.places[&round].node, at),
            window: WindowId(0),
            tells: Tells::Where(at, hull, round),
            movers: None,
        });
    }

    /// The figure of the player behind `client` stands in `realm` from tick `at` on. The computer of the realm that it left
    /// hears so one tick later, and says the copy's rows for some ticks more.
    pub(super) fn carries(&mut self, at: u64, client: NodeId, realm: RealmId) {
        let player = self.players.iter_mut().find(|(who, _)| *who == client);
        let left = std::mem::replace(&mut player.expect("a player").1, realm);
        self.copies.push((at + COPY_LASTS, client, left));
        self.copies
            .retain(|(end, who, of)| (*end > at) & ((*who, *of) != (client, realm)));
    }

    /// One of the known realms, by the draw.
    fn any_realm(&mut self) -> RealmId {
        let k = self.roll(self.places.len() as u64) as usize;
        *self.places.keys().nth(k).expect("a realm")
    }

    /// ★ A COMPUTER THAT PAUSES MOVES NOTHING (F8-3): each thing in its realm stands still in tick `at`, and nothing catches
    /// that time up. (★ CORRECTED by F8-16a: the story's world flew on over each outage.)
    fn stands_still(&mut self, at: u64) {
        let pauses = self
            .places
            .iter()
            .filter(|(_, place)| place.sleeps.contains(&at));
        let pauses: BTreeSet<RealmId> = pauses.map(|(realm, _)| *realm).collect();
        for (realm, place) in &mut self.places {
            place.paused += u64::from(pauses.contains(realm));
            let is_still = place.parent.is_some_and(|parent| pauses.contains(&parent));
            place.stood += u64::from(is_still);
        }
    }

    /// What happens in the world in tick `at`.
    fn live(&mut self, rig: &mut Rig, at: u64) {
        self.settle(at);
        if self.line != Line::Script {
            self.draws(rig, at);
        }
        if self.line == Line::Pauses {
            self.stands_still(at);
        }
        // A computer that hangs takes a hull up in the first tick behind that.
        let sleeps: BTreeMap<RealmId, Range<u64>> = self
            .places
            .iter()
            .map(|(realm, place)| (*realm, place.sleeps.clone()))
            .collect();
        let comes = self.places.values_mut();
        for place in comes.filter(|place| place.named_from > at) {
            let sleeps = &sleeps[&place.parent.expect("a hull is in a realm")];
            let is_late = sleeps.contains(&(place.named_from - 1));
            place.named_from = place.named_from.max(u64::from(is_late) * (sleeps.end + 1));
        }
        for (realm, place) in &self.places {
            let spoke = self.spoke.entry(*realm).or_insert(at);
            if !place.sleeps.contains(&at) & !place.cut.contains(&at) {
                *spoke = at;
            } else if at > *spoke + HANGS {
                self.hung.insert(*realm, at);
            }
        }
        let mut sessions = rig.world.resource_mut::<GatewaySessions>();
        for client in self.pauses.keys() {
            let sid = sessions.by_client[client];
            let session = sessions.by_session.get_mut(&sid).expect("a player");
            let entity = player_of(*client);
            session.phase = if self.pauses(*client, at) {
                SessionPhase::SelfFenced { entity }
            } else {
                SessionPhase::Active { entity }
            };
        }
        for (_, client, node) in self.leaving.iter().filter(|(end, ..)| *end <= at) {
            let sid = sessions.by_client[client];
            let session = sessions.by_session.get_mut(&sid).expect("a player");
            session.subs.remove(node);
            publish_subs(&session.hot, &session.subs);
            let watch = sessions.subscribed_shards.get_mut(node);
            watch.expect("the picture was open").remove(&sid);
        }
        self.leaving.retain(|(end, ..)| *end > at);
    }

    /// What the draw lets happen in tick `at`.
    fn draws(&mut self, rig: &mut Rig, at: u64) {
        if self.roll(8) == 0 {
            let realm = self.any_realm();
            self.places.get_mut(&realm).expect("a realm").look += 1;
        }
        if self.roll(16) == 0 {
            let realm = self.any_realm();
            let place = self.places.get_mut(&realm).expect("a realm");
            place.charter = place.charter.map(|said| said + 1);
        }
        let mut parks_draw = self.parks_draw;
        let (hull_crosses, walker_crosses) = (self.roll(40) == 0, self.roll(40) == 0);
        let (carrier_crosses, shuttle_docks) = (self.roll(30) == 0, self.roll(30) == 0);
        // Nobody crosses while the orchestrator is out, and until each session goes on. And nobody crosses where the computer
        // on one of the two sides is silent, or was some ticks ago: a crossing is the work of both, for some ticks. (★
        // CORRECTED by F8-16a. ★ AND THEN: a hull leaves by the work of the computer that it leaves alone, and the next one can
        // hang. FOUND by a review, which read faults there that no story could show.)
        let waits = |sides: &[RealmId]| self.waits_at(sides, at);
        let from = self.places[&ship(2)].parent.expect("a star system");
        let pauses = self.line == Line::Pauses;
        let sides = if pauses { &[NEAR, FAR][..] } else { &[from] };
        let (hull_waits, walker_waits) = (waits(sides), waits(&[THIRD, ship(4)]));
        let carrier_from = self.places[&self.carrier].parent.expect("a carrier flies");
        let carrier_waits = if pauses {
            let planet: &[RealmId] = if self.cast.is_busy() { &[THIRD] } else { &[] };
            waits(self.cast.systems()) | waits(&[GALAXY]) | waits(planet)
        } else {
            waits(&[carrier_from])
        };
        // (A shuttle docks where the carrier is with it, and the next computer has the carrier as its own by then. ★ In the second cast it
        // docks as soon as that computer names the carrier, and for some ticks also where the carrier is no more.)
        let [carrier, shuttle] = [self.carrier, self.floats].map(|realm| &self.places[&realm]);
        let is_beside = shuttle.parent == carrier.parent;
        let is_aboard = shuttle.parent == Some(self.carrier);
        let is_named = carrier.named_from <= at;
        let is_settled = is_named & (carrier.relayed_from <= at);
        let (left_at, left) = self.carrier_left;
        let is_left = (at <= left_at + DOCKS_LATE) & (shuttle.parent == Some(left));
        let can_dock = if self.cast.is_second() {
            (is_settled & is_aboard) | (is_named & is_beside) | is_left
        } else {
            is_settled & (is_beside | is_aboard)
        };
        let from_side = shuttle.parent.unwrap_or(carrier_from);
        let docks_wait = waits(&[carrier_from, self.carrier, from_side]) | !can_dock;
        // ★ A parked hull flies off or lands on the lines on which none did before (stage S5), where the computer round it works. The draw is its own, so
        // each draw tells the rest of its story as before. (Near an outage the gate reads each computer's part at an instant of its own, and a hull that
        // starts or stops there moved otherwise at that instant. So on that line it is a few hulls, and often, far from an outage.)
        let (one_in, hulls) = if pauses {
            (3, 3)
        } else {
            (16, PARKED.end - PARKED.start)
        };
        let parks_now = next_of(&mut parks_draw, one_in) == 0;
        let hull = ship(PARKED.end - 1 - next_of(&mut parks_draw, hulls));
        let is_new = matches!(
            self.line,
            Line::Apart | Line::Behind | Line::Bad | Line::Pauses
        );
        let is_far = (at >= self.back_at + 2 * HOLD) & (at + HOLD <= self.out_again);
        let round = self.places[&hull].parent;
        let round = round.filter(|_| parks_now & is_new & (is_far | !pauses));
        let hull = round.filter(|round| !waits(&[*round])).map(|_| hull);
        let turns_back = self.turns_back == Some(at);
        // (A ship that rests crosses nothing.)
        let hull_crosses = hull_crosses & self.flies_on(ship(2), at);
        let carrier_crosses = carrier_crosses & self.flies_on(self.carrier, at);
        if (hull_crosses & (at >= self.crosses_again) & !hull_waits) | turns_back {
            // The second hull crosses to the other star system, with its pilot aboard, and flies on without a jump. The
            // orchestrator's words to the next computer and to the gateway come over two lines.
            let to = if from == NEAR { FAR } else { NEAR };
            self.goes_over(ship(2), (from, to), at);
            self.crosses_again = at + HOLD;
            let (client, realm) = self.players[2];
            self.stand(rig, at, client, realm);
            self.crossed_at = at;
            self.quick_turns += u64::from(turns_back);
            if (self.line == Line::Pauses) & !turns_back {
                self.turns_back = (self.roll(3) > 0).then(|| at + 1 + self.roll(4));
            }
        }
        if walker_crosses & !walker_waits & (at >= self.walks_again) {
            self.crossed_at = at;
            self.walks_again = at + COPY_LASTS + LATEST;
            // The walker boards the fourth hull, or steps out on the third planet.
            let (client, realm) = self.players[3];
            let next = if realm == THIRD { ship(4) } else { THIRD };
            self.stand(rig, at, client, next);
        }
        if carrier_crosses & !carrier_waits & (at >= self.carrier_again) {
            // ★ The carrier flies out of a star system, or into one. (Whoever is aboard, or in its hangar, stays in the same realm: the
            // orchestrator's note of the carrier tells the gateway what is round that one now.)
            let systems = self.cast.systems();
            let is_down = self.cast.is_busy() && next_of(&mut self.rests_draw, 2) == 0;
            let to = match (carrier_from, systems) {
                (GALAXY, [system]) => *system,
                (GALAXY, _) => systems[self.roll(systems.len() as u64) as usize],
                (THIRD, _) => NEAR,
                (NEAR, _) if is_down => THIRD,
                _ => GALAXY,
            };
            self.flew_down += u64::from(to == THIRD);
            self.goes_over(self.carrier, (carrier_from, to), at);
            self.says_where(self.carrier, at);
            self.carrier_left = (at, carrier_from);
            self.carrier_again = at + STAYS + self.roll(HOLD);
            self.crossed_at = at;
            self.carried += 1;
        } else if shuttle_docks & !docks_wait & (at >= self.docks_again) {
            self.docks(is_aboard, at);
            self.says_where(self.floats, at);
            self.docks_again = at + STAYS + self.roll(HOLD);
            self.crossed_at = at;
            self.docked += 1;
        }
        // What only some kinds of line know.
        let (names, parks, stops) = (self.roll(6) == 0, self.roll(16) == 0, self.roll(32) == 0);
        let calm = !matches!(self.line, Line::Bad | Line::Pauses) & !self.open.is_empty();
        if names & calm {
            let lookers = self.open.values_mut();
            let lookers = lookers.filter(|open| child_of(open.scope).is_some());
            let count = lookers.count() as u64;
            let (realm, k) = (self.any_realm(), self.roll(count) as usize);
            self.a_list_changes(k, realm);
        }
        // ★ And on the two other lines by a draw of its own, so each draw tells the rest of its story as before. (FOUND by a reader: a picture asks the lists who is in range, and no
        // story changed one where a frame is lost, or a computer hangs or pauses.)
        let mut draw = self.lists_draw;
        let [another, k, one] = [6, 1 << 16, 1 << 16].map(|n| next_of(&mut draw, n) as usize);
        self.lists_draw = draw;
        let lookers = self.open.values();
        let lookers = lookers.filter(|open| child_of(open.scope).is_some());
        let count = lookers.count();
        if (another == 0) & !calm & (count > 0) {
            let realm = self.places.keys().nth(one % self.places.len());
            let realm = *realm.expect("a realm");
            self.a_list_changes(k % count, realm);
        }
        if parks & calm & !matches!(self.line, Line::Apart | Line::Behind) {
            let realm = ship(PARKED.start + self.roll(PARKED.end - PARKED.start));
            self.parks(realm, at);
        }
        self.parks_draw = parks_draw;
        if let Some(hull) = hull {
            self.parks(hull, at);
        }
        if stops & (self.line == Line::Bad) {
            // (One hang at a time: a computer that hung works for a beat before it can hang again.)
            let (realm, wakes) = (self.any_realm(), at + 10 + self.roll(50));
            let mut lately = at.saturating_sub(BEAT)..=at;
            if lately.all(|at| self.speaks(realm, at)) {
                self.stops(realm, wakes);
            }
        }
        if self.line == Line::Cut {
            self.cuts_a_line(at);
        }
        if self.cast.is_second() {
            self.ends_and_builds(at);
        }
        if self.cast.is_busy() {
            self.is_busy_in(rig, at);
        }
        // A pause begins when the orchestrator was not heard for seconds, so nobody crossed in the last ones.
        let settled = at >= self.crossed_at + HOLD;
        if (self.line == Line::Pauses) & (at >= self.out_again) & settled {
            self.goes_out(at);
        }
    }

    /// The players of the window of lookers number `k` have `realm` in range no more, or again. (The star systems are always in range: no picture may lack one
    /// ([`STAR_SYSTEMS`]).)
    fn a_list_changes(&mut self, k: usize, realm: RealmId) {
        let lookers = self.open.values_mut();
        let mut lookers = lookers.filter(|open| child_of(open.scope).is_some());
        let window = lookers.nth(k).expect("an open window");
        if !window.unseen.remove(&realm) & !STAR_SYSTEMS.contains(&realm) {
            window.unseen.insert(realm);
        }
    }

    /// ★ One time in sixteen ticks the line of a computer that the gateway listens to is cut, where it was whole for a beat ([`CUTS`]).
    fn cuts_a_line(&mut self, at: u64) {
        let mut draw = self.cuts_draw;
        let (cuts, count) = (next_of(&mut draw, 16) == 0, self.to_all.len() as u64);
        let k = next_of(&mut draw, count.max(1)) as usize;
        let ends = at + CUTS.start + next_of(&mut draw, CUTS.end - CUTS.start);
        self.cuts_draw = draw;
        let node = self.to_all.keys().nth(k).filter(|_| cuts).copied();
        let realm = node.map(|node| self.author_on(node));
        let was_whole = |realm: &RealmId| {
            let mut lately = at.saturating_sub(BEAT)..=at;
            lately.all(|at| self.is_heard(*realm, at))
        };
        if let Some(realm) = realm.filter(was_whole) {
            self.is_cut_off(realm, at..ends);
            self.cuts += 1;
        }
    }

    /// The hull `hull` goes over from one realm into another one in tick `at`, and flies on without a jump. On a line that is
    /// late the next computer takes it up some ticks later, and so the orchestrator's note comes. What stands in the hull the next
    /// computer says from a tick behind that on.
    fn goes_over(&mut self, hull: RealmId, (from, to): (RealmId, RealmId), at: u64) {
        let (between_m, faster) = self.between(from, to, at);
        let place = self.places.get_mut(&hull).expect("a hull");
        (place.parent, place.at_m) = (Some(to), place.at_m + between_m);
        if faster != DVec3::ZERO {
            // (Beside a planet that flies it has another speed, and it flies on without a jump all the same.)
            let (here, vel, since) = (place.here(at), place.vel + faster, place.since);
            place.goes_from(at, here, vel);
            place.since = since;
        }
        self.is_taken_up(hull, at);
    }

    /// Where the realm `from` stands in the frame of `to` at tick `at`, and how fast it moves there: one of the two holds the other one, or one realm holds both.
    fn between(&self, from: RealmId, to: RealmId, at: u64) -> (DVec3, DVec3) {
        let [one, other] = [from, to].map(|realm| &self.places[&realm]);
        if from == to {
            (DVec3::ZERO, DVec3::ZERO)
        } else if one.parent == Some(to) {
            (one.here(at), one.speed(at))
        } else if other.parent == Some(from) {
            (-other.here(at), -other.speed(at))
        } else {
            (
                one.here(at) - other.here(at),
                one.speed(at) - other.speed(at),
            )
        }
    }

    /// ★ The hull `hull` flies over an edge into the realm `to` in tick `at`, and the orchestrator's note says so.
    pub(super) fn crosses_into(&mut self, hull: RealmId, to: RealmId, at: u64) {
        let from = self.places[&hull].parent.expect("a hull is in a realm");
        self.goes_over(hull, (from, to), at);
        self.says_where(hull, at);
    }

    /// The next computer takes up the hull `hull`, which went into its realm in tick `at`.
    fn is_taken_up(&mut self, hull: RealmId, at: u64) {
        let is_late = u64::from(!matches!(self.line, Line::Calm | Line::Pauses));
        let (taken, quiet) = (is_late * self.roll(4), self.roll(INSIDE_LATEST));
        self.note_lag = is_late * self.roll(4);
        let place = self.places.get_mut(&hull).expect("a hull");
        place.named_from = at + 1 + taken;
        place.relayed_from = place.named_from + quiet;
    }

    /// ★ The floating shuttle takes off out of the carrier in tick `at`, where it `is_aboard`, and flies beside it from there; or it
    /// docks, and floats on in the hangar from where it is (F8-16c, rule C-6). Its place and its facing go on without a jump, and it
    /// turns on: the carrier turns, and what stands in it turns with it. (The carrier can have flown into another realm a moment ago.)
    fn docks(&mut self, is_aboard: bool, at: u64) {
        let carrier = &self.places[&self.carrier];
        let (round_m, speed, facing) = (carrier.here(at), carrier.speed(at), carrier.facing(at, 0));
        let (parent, turns, turned) = (carrier.parent, carrier.turn_rps, carrier.turned_rad);
        let turned_s = turns * carrier.moved_s(at, 0);
        let [side, round] = [self.places[&self.floats].parent, parent];
        let side = side.filter(|_| !is_aboard).zip(round);
        let beside_m = side.map_or(DVec3::ZERO, |(side, round)| self.between(side, round, at).0);
        let shuttle = self.places.get_mut(&self.floats).expect("a shuttle");
        let (here, moved_s) = (shuttle.here(at), shuttle.moved_s(at, 0));
        // (The two count their time each from a start of its own, where a computer paused.)
        let faces = shuttle.turned_rad + shuttle.turn_rps * moved_s;
        if is_aboard {
            shuttle.parent = parent;
            shuttle.goes_from(at, round_m + facing * here, speed + facing * shuttle.vel);
            shuttle.turn_rps += turns;
            shuttle.turned_rad = faces + turned + turned_s - shuttle.turn_rps * moved_s;
        } else {
            let here = here + beside_m;
            shuttle.parent = Some(self.carrier);
            shuttle.goes_from(at, facing.inverse() * (here - round_m), FLOATS_ALONG);
            shuttle.turn_rps -= turns;
            shuttle.turned_rad = faces - turned - turned_s - shuttle.turn_rps * moved_s;
        }
        self.is_taken_up(self.floats, at);
    }

    /// ★ What ends in tick `at` and what is built, in the second cast (F8-16c, rule C-6): the floating shuttle ends now and then, wherever
    /// it is, and the next one comes into the carrier's hangar some ticks later; and each ship of [`ENDS`] ends once. The realm that holds
    /// a ship ends it, so nothing ends while that computer hangs or the orchestrator is out. No note says so.
    fn ends_and_builds(&mut self, at: u64) {
        let (is_the_end, waits) = (self.roll(60) == 0, 1 + self.roll(30));
        let is_to_end = self.ends.iter().any(|(_, ship)| *ship == self.floats);
        let is_there = self.places[&self.floats].parent.is_some();
        let next = (is_the_end & is_there & !is_to_end).then_some((at, self.floats));
        self.ends.extend(next);
        let is_out = (self.line == Line::Pauses) & (at < self.back_at + BEAT);
        let works = |side: RealmId| {
            let mut lately = at.saturating_sub(BEAT)..=at;
            !is_out & lately.all(|at| self.speaks(side, at))
        };
        let due = self.ends.iter().filter(|(first, _)| *first <= at);
        let due = due.filter(|(_, ship)| self.places[ship].parent.is_some_and(works));
        let ended: Vec<RealmId> = due.map(|(_, ship)| *ship).collect();
        let is_built = self.built_at.is_some_and(|first| first <= at) & works(self.carrier);
        self.ends.retain(|(_, ship)| !ended.contains(ship));
        for ship in &ended {
            let place = self.places.get_mut(ship).expect("a ship");
            (place.parent, place.named_from) = (None, 0);
            self.ended += 1;
        }
        if ended.contains(&self.floats) & BUILT.contains(&self.next_built) {
            self.built_at = Some(at + waits);
        }
        if is_built {
            (self.floats, self.built_at) = (ship(self.next_built), None);
            self.next_built += 1;
            self.hangars.push((self.carrier, self.floats));
            let place = self.places.get_mut(&self.floats).expect("a shuttle");
            place.parent = Some(self.carrier);
            let from = DVec3::new(FLOATS_FROM_M, FLOATS_FROM_M / 8.0, 0.0);
            place.goes_from(at, from, FLOATS_ALONG);
            self.is_taken_up(self.floats, at);
        }
    }

    /// The row of `child` as its parent states it for tick `at`.
    fn row(&self, child: RealmId, at: u64) -> RealmSnap {
        let place = &self.places[&child];
        let parent = place.parent.expect("a child has a parent");
        RealmSnap {
            realm: child,
            frame: frame_in(child),
            pose: StampedPose {
                vel: place.speed(at),
                orient: place.facing(at, 0),
                ..StampedPose::at_rest(frame_in(parent), place.here(at), UniverseTick(at))
            },
        }
    }

    /// The hop of a window that asks about `child`.
    fn hop(&self, child: RealmId, at: u64) -> Box<HopRow> {
        let pose = self.row(child, at).pose;
        let placement = FramePlacement {
            origin_cell: pose.pos.cell(),
            origin: pose.pos.offset(),
            velocity: pose.vel,
            orientation: pose.orient,
            angular_velocity: DVec3::Y * self.places[&child].turn_rps,
        };
        Box::new(HopRow { child, placement })
    }

    /// The realms that the computer of `of` names as its children at tick `at`.
    fn children(&self, of: RealmId, at: u64) -> Vec<RealmId> {
        let own = self.places.iter().filter(|(_, p)| p.parent == Some(of));
        let own = own.filter(|(_, place)| place.named_from <= at);
        own.map(|(realm, _)| *realm).collect()
    }

    /// The look of `realm`: its number is its size. A planet with a solved ground states the ground's digest.
    fn look(&self, realm: RealmId) -> BodyStmt {
        let place = &self.places[&realm];
        if let (Some(ground), RealmId::Planet(seed)) = (place.ground, realm) {
            return BodyStmt::SelfLook {
                bag: planet_look_bag(seed, GROUND_R_M, [seed, ground]),
            };
        }
        let r = 1.0e3 + place.look as f64;
        BodyStmt::SelfLook {
            bag: vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r }),
        }
    }

    /// The charter of the number `said`.
    fn charter(said: u64) -> BodyStmt {
        let read = vd_core::look::charter_of_bag(&planet_charter_bag());
        let mut charter = read.expect("a charter's own bag").expect("a charter");
        charter.t_eq_mk += said as u32;
        BodyStmt::Charter {
            bag: vd_core::look::charter_bag(&charter),
        }
    }

    /// Whether the computer of `realm` runs at tick `at`.
    fn speaks(&self, realm: RealmId, at: u64) -> bool {
        !self.places[&realm].sleeps.contains(&at)
    }

    /// Whether the computer of `realm` runs at tick `at`, and its line to the gateway is whole.
    fn is_heard(&self, realm: RealmId, at: u64) -> bool {
        self.speaks(realm, at) & !self.places[&realm].cut.contains(&at)
    }

    /// What `child`'s computer says about itself and its own children, sealed, as its parent forwards it, with the
    /// stamp `stamp` on each statement.
    fn relayed(
        &self,
        window: WindowId,
        child: RealmId,
        at: u64,
        stamp: UniverseTick,
    ) -> ShardToGateway {
        let own = self.children(child, at);
        let rows = own.iter().map(|c| self.row(*c, at));
        let level = RelayedStatement::Level {
            at: stamp,
            rows: rows
                .map(|mut row| {
                    row.pose.universe_tick = stamp;
                    row
                })
                .collect(),
        };
        let body = |subject: RealmId, stmt: BodyStmt| RelayedStatement::Body {
            subject,
            stmt,
            authored_at: stamp,
        };
        let charters = own.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some(body(*c, Story::charter(said)))
        });
        let said = [level, body(child, self.look(child))];
        let statements: Vec<RelayedStatement> = said.into_iter().chain(charters).collect();
        let running = own.iter().filter(|c| self.speaks(**c, at));
        let interior = running.map(|c| InteriorRelay {
            child: *c,
            child_fence: Fence(1),
            own: seal_relay_statements(&[body(*c, self.look(*c))]),
        });
        ShardToGateway::WindowRelayed {
            realm_fence: Fence(1),
            window,
            child,
            child_fence: Fence(1),
            statements: seal_relay_statements(&statements),
            interior: interior.collect(),
        }
    }

    /// Hear what the gateway sent in tick `at`: the windows that it opened, asserted again and closed.
    ///
    /// ★ THE NUMBER THAT IT SAYS OF A LIST IS THE NUMBER OF THE LIST THAT IT WAS TOLD (F8-17b, stage S4t), by the newest words that came to it: at each keep-alive of
    /// each story. With another number the computer would say the whole list again.
    fn hear(&mut self, at: u64, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        for (node, _, bytes) in sent {
            let computers = self.places.values().filter(|place| place.node == *node);
            let hears = computers.map(|place| match place.cut.contains(&at) {
                true => place.cut.end,
                false => at,
            });
            let word = postcard::from_bytes::<GatewayToShard>(bytes).ok();
            let Some((hears, word)) = hears.max().zip(word) else {
                continue;
            };
            if let GatewayToShard::WindowOpen {
                window,
                scope,
                static_held,
            } = &word
            {
                let open = self.open.get_mut(window);
                let told = open.and_then(|open| open.number_at(at));
                assert_eq!(
                    *static_held, told,
                    "tick {at}: the number of the list of {window:?}, {scope:?}"
                );
                self.numbers += u64::from(told.is_some());
            }
            self.to_hear.push((hears, *node, word));
        }
        let to_hear = std::mem::take(&mut self.to_hear);
        let (now, later): (Vec<_>, Vec<_>) = to_hear.into_iter().partition(|word| word.0 <= at);
        self.to_hear = later;
        for (_, node, word) in now {
            match word {
                GatewayToShard::WindowOpen {
                    window,
                    scope,
                    static_held,
                } => {
                    let fresh = Open {
                        node,
                        scope,
                        told: BTreeMap::new(),
                        numbers: VecDeque::new(),
                        had: VecDeque::new(),
                        moved: BTreeSet::new(),
                        unproven: BTreeMap::new(),
                        gone: BTreeMap::new(),
                        is_due: true,
                        bodies: BTreeMap::new(),
                        relays: BTreeMap::new(),
                        unseen: BTreeSet::new(),
                    };
                    let open = self.open.entry(window).or_insert(fresh);
                    open.is_held(static_held, at);
                    // A keep-alive serves the bodies again. (And each child says itself again once a beat what is relayed of it: that stands for this
                    // here.) Once in a while the whole list comes too.
                    open.is_due |= next_of(&mut self.wholes_draw, WHOLE_AGAIN) == 0;
                    open.bodies.clear();
                    open.relays.clear();
                    self.heard.entry(window).or_default();
                    let is_to_all = scope == WindowScope::Occupants;
                    self.to_all.extend(is_to_all.then_some((node, window)));
                }
                GatewayToShard::WindowClose { window } => {
                    self.open.remove(&window);
                    self.to_all.retain(|_, held| *held != window);
                }
                _ => {}
            }
        }
    }

    /// Everything that the gateway hears in tick `at`, with what the computers say in it.
    fn say(&mut self, at: u64) -> Vec<Inbound> {
        self.say_who_left(at);
        let late = self.fates(at);
        for (node, to_all) in self.to_all.clone() {
            let author = self.author_on(node);
            if self.speaks(author, at) {
                self.says_on(author, to_all, at, &late);
            }
        }
        self.say_the_players(at);
        let on_the_way = std::mem::take(&mut self.on_the_way);
        let (due, later): (Vec<Word>, Vec<Word>) =
            on_the_way.into_iter().partition(|word| word.at <= at);
        self.on_the_way = later;
        let come = due.into_iter().map(|word| self.comes(word, at)).collect();
        self.heard.values_mut().for_each(Heard::lets_go);
        come
    }

    /// ★ The copies that end in tick `at` (F8-16a): each one's computer says that the player left, and judges from now on
    /// what the others there can see.
    fn say_who_left(&mut self, at: u64) {
        let ended = self.copies.iter().filter(|(end, ..)| *end == at);
        let ended = ended.filter(|(_, _, realm)| self.speaks(*realm, at));
        let ended: Vec<(NodeId, RealmId)> = ended.map(|(_, who, realm)| (*who, *realm)).collect();
        for (client, realm) in ended {
            let place = &self.places[&realm];
            let left = ShardToGateway::EntityRemoved {
                realm_fence: Fence(1),
                entity: player_of(client),
                at: UniverseTick(at),
            };
            self.on_the_way.push(Word {
                at: place.word_comes(at),
                message: wire(place.node, MsgClass::Control, &left),
                window: WindowId(0),
                tells: Tells::Other,
                movers: None,
            });
            let (node, seen) = (place.node, self.seen_by_one.get(&realm).copied());
            let there = WindowScope::Child(realm);
            let own = self.open.values_mut();
            let own = own.filter(|open| (open.node == node) & (open.scope == there));
            own.for_each(|open| open.unseen.extend(seen));
        }
    }

    /// Each computer says where the players in its realm stand in tick `at`: each one at the realm's centre. On a bad line
    /// a row is lost or late as a level is.
    fn say_the_players(&mut self, at: u64) {
        let copies = self.copies.iter().filter(|(end, ..)| *end > at);
        let copies = copies.map(|(_, client, realm)| (*client, *realm));
        let mut there: BTreeMap<RealmId, Vec<EntitySnap>> = BTreeMap::new();
        for (client, realm) in self.players.iter().copied().chain(copies) {
            there.entry(realm).or_default().push(EntitySnap {
                entity: player_of(client),
                pose: StampedPose::at_rest(frame_in(realm), DVec3::ZERO, UniverseTick(at)),
            });
        }
        let is_lost = |realm: &RealmId| self.lost_rows.get(realm).is_some_and(|t| t.contains(&at));
        let is_cut = |realm: &RealmId| self.places[realm].cut.contains(&at);
        there.retain(|realm, _| self.speaks(*realm, at) & !is_lost(realm) & !is_cut(realm));
        for (realm, entities) in there {
            let figures = SnapshotDatagram {
                sub: SubId(0),
                frame_id: at,
                source_tick: TickId(at),
                universe_tick: UniverseTick(at),
                entities,
            };
            let frame = ShardToGateway::Frame {
                realm_fence: Fence(1),
                source_tick: TickId(at),
                snapshot_bytes: postcard::to_allocvec(&figures).expect("the rows encode"),
            };
            self.rows_draw = self.rows_draw.wrapping_mul(0x5851_f42d_4c95_7f2d) + 1;
            let is_bad = self.line == Line::Bad;
            let (fate, wait) = ((self.rows_draw >> 33) % 12, 1 + (self.rows_draw >> 40) % 3);
            let place = &self.places[&realm];
            let late = u64::from((fate == 1) & is_bad) * wait;
            if (fate != 0) | !is_bad {
                self.on_the_way.push(Word {
                    at: at + place.lag + place.waits + late,
                    message: wire(place.node, MsgClass::Snapshot, &frame),
                    window: WindowId(0),
                    tells: Tells::Other,
                    movers: None,
                });
            }
        }
    }

    /// The gateway hears `word` in its own tick `now`.
    fn comes(&mut self, word: Word, now: u64) -> Inbound {
        // Who of those that stand still now did not move since the statement before said that they stand there no more.
        let stands = match &word.tells {
            Tells::Still(_, _, stands) => stands.as_slice(),
            _ => &[],
        };
        let before = self.heard.get(&word.window);
        let stayed = stands.iter().filter(|realm| {
            let rests = before.and_then(|heard| heard.still.get(realm)?.last());
            let until = rests.and_then(|rests| rests.until);
            until.is_some_and(|until| {
                let mut since = self.past.range(until..);
                since.all(|(_, world)| !world[realm].moves)
            })
        });
        let stayed: BTreeSet<RealmId> = stayed.copied().collect();
        let heard = self.heard.entry(word.window).or_default();
        match word.tells {
            Tells::Range(at, added, removed) => {
                heard.names_in_range(added, at);
                heard.lets_go_of(removed);
            }
            Tells::Stands(at) => {
                heard.passes(at);
                self.somebody_speaks(at, now);
            }
            Tells::Where(at, hull, round) => {
                let (newest, stays) = self.noted.entry(hull).or_default();
                let is_there = stays.last().is_some_and(|(_, held)| *held == round);
                let is_new = *newest <= at;
                stays.extend((is_new & !is_there).then_some((at, round)));
                *newest = at.max(*newest);
            }
            Tells::Still(at, goes, stands) => {
                for realm in goes {
                    let rests = heard.still.get_mut(&realm).and_then(|all| all.last_mut());
                    let rests = rests.expect("a computer lets go of whom it named");
                    let _ = rests.until.get_or_insert(at);
                }
                for realm in stands {
                    heard.rests(realm, at, stayed.contains(&realm));
                }
                heard.takes_who_waits();
            }
            Tells::Ends(at, goes) => {
                heard.lets_go_of(goes);
                heard.opens(at);
            }
            Tells::Other => {}
        }
        if let Some(level) = word.movers {
            if level.inside.is_none() {
                self.somebody_speaks(level.at, now);
                // ★ Each tick that the realm says is a tick of those who stand in it: nobody tells them where they stand ([`WindowBook::passes_inside`]).
                let inside = self.those_inside(word.window);
                let inside = inside.and_then(|inside| self.heard.get_mut(&inside));
                inside.into_iter().for_each(|heard| heard.passes(level.at));
            }
            let heard = self.heard.get_mut(&word.window);
            heard.expect("asked for above").hears(level);
        }
        word.message
    }

    /// A computer said the tick `at`, and the gateway hears it in its own tick `now`.
    fn somebody_speaks(&mut self, at: u64, now: u64) {
        if at > self.newest {
            let silence = Silence {
                ticks: self.newest + 1..at,
                is_long: now - self.came > HOLD,
            };
            let is_one = silence.is_long | (at - silence.ticks.start >= HOLD);
            self.silence = is_one.then_some(silence).or(self.silence.take());
            (self.newest, self.came) = (at, now);
        } else if let Some(silence) = &mut self.silence {
            silence.is_cut(at);
        }
    }

    /// The window of those who stand in the realm that speaks to everybody at `to_all`, while both are open.
    fn those_inside(&self, to_all: WindowId) -> Option<WindowId> {
        let node = self.open.get(&to_all)?.node;
        let inside = (node, WindowScope::Child(self.author_on(node)));
        let mut open = self.open.iter();
        let found = open.find(|(_, open)| (open.node, open.scope) == inside);
        found.map(|(id, _)| *id)
    }

    /// The realm of the computer `node`.
    fn author_on(&self, node: NodeId) -> RealmId {
        let author = self.places.iter().find(|(_, place)| place.node == node);
        *author.expect("a computer of the story").0
    }

    /// ★ How many ticks late the place of each lookers' realm comes that is said in tick `at`. One that is lost on the way is not in here ([`Line::Bad`]); nor is
    /// one whose computer says nothing, or where the lookers' realm is no child any more.
    ///
    /// ★ THE DRAW GOES ON AS IT DID when each of these windows had a whole level of its own, some of them in two parts. So a draw tells the same story as before
    /// F8-17b, and what a draw found once it goes on to watch. What happens to the levels themselves is drawn apart ([`Story::frame`]).
    fn fates(&mut self, at: u64) -> BTreeMap<WindowId, u64> {
        let is_bad = self.line == Line::Bad;
        let lookers = self.open.iter();
        let lookers =
            lookers.filter_map(|(id, open)| Some((*id, open.node, child_of(open.scope)?)));
        let lookers: Vec<(WindowId, NodeId, RealmId)> = lookers.collect();
        let mut late = BTreeMap::new();
        for (id, node, child) in lookers {
            let author = self.author_on(node);
            let is_here = (child == author) || self.children(author, at).contains(&child);
            if !(is_here && self.speaks(author, at)) {
                continue;
            }
            let parts = 1 + u64::from((self.roll(4) == 0) & is_bad);
            let fates: Vec<[u64; 2]> = (0..parts)
                .map(|_| [self.roll(12), 1 + self.roll(3)])
                .collect();
            let [fate, wait] = fates[0];
            let is_lost = (fate == 0) & is_bad;
            late.extend((!is_lost).then_some((id, u64::from((fate == 1) & is_bad) * wait)));
        }
        late
    }

    /// ★ WHAT THE COMPUTER OF `author` SAYS TO THIS GATEWAY IN TICK `at`, in the order of a shard's tick (F8-17b, rule (n); the module's head says it). It speaks to
    /// everybody at the window `to_all`, and `late` says how late each place of a lookers' realm comes ([`Story::fates`]).
    ///
    /// A window whose lookers' realm is not here, because it left or did not come yet, hears nothing and keeps its last list. What that list names is told to
    /// everybody still.
    fn says_on(
        &mut self,
        author: RealmId,
        to_all: WindowId,
        at: u64,
        late: &BTreeMap<WindowId, u64>,
    ) {
        let children = self.children(author, at);
        let all: BTreeSet<RealmId> = children.iter().copied().collect();
        let place = &self.places[&author];
        let (node, paused, is_cut) = (place.node, place.paused, place.cut.contains(&at));
        let (level_comes, comes) = (at + place.lag + place.waits, place.word_comes(at));
        let lookers = self.open.iter().filter(|(_, open)| open.node == node);
        let lookers = lookers.filter_map(|(id, open)| Some((*id, child_of(open.scope)?)));
        let lookers: Vec<(WindowId, RealmId)> = lookers.collect();
        // To each window of lookers its list. The end of a whole one comes behind the words to everybody.
        let mut words: Vec<(WindowId, ShardToGateway, Tells, Option<Movers>)> = Vec::new();
        let mut ends: Vec<(WindowId, Vec<RealmId>)> = Vec::new();
        let names = |window: WindowId, added: &[RealmId], removed: &[RealmId]| {
            ShardToGateway::WindowMembership {
                window,
                added: added.to_vec(),
                removed: removed.to_vec(),
            }
        };
        let is_here = |(_, child): &&(WindowId, RealmId)| (*child == author) | all.contains(child);
        for (id, _) in lookers.iter().filter(is_here) {
            let open = self.open.get_mut(id).expect("an open window");
            let seen = all.difference(&open.unseen);
            let seen = seen.map(|realm| (*realm, ListEntry::name(*realm)));
            let Some(says) = open.follow(seen.collect(), (at, comes)) else {
                continue;
            };
            if says.is_whole {
                words.push((*id, names(*id, &[], &[]), Tells::Other, None));
                let parts = says.comes.chunks(A_WORD).map(|part| {
                    let tells = Tells::Range(at, part.to_vec(), Vec::new());
                    (*id, names(*id, part, &[]), tells, None)
                });
                words.extend(parts);
                ends.push((*id, says.goes));
            } else {
                let word = names(*id, &says.comes, &says.goes);
                words.push((*id, word, Tells::Range(at, says.comes, says.goes), None));
            }
        }
        // ★ WHOM THE WORDS TO EVERYBODY NAME: each child that one of these lists names, and each one that its lookers look out of.
        let named = lookers.iter().flat_map(|(id, child)| {
            let listed = self.open[id].told.keys();
            listed.chain([child])
        });
        let named: BTreeSet<RealmId> = named.filter(|child| all.contains(child)).copied().collect();
        let mut open = self.open.remove(&to_all).expect("an open window");
        // On their own lane, before all of these words: the level, and to the lookers in each child the place of that child.
        let level = open.level(at, (&named, &all), |child| self.places[child].moves);
        let level = children.iter().filter(|child| level.contains(child));
        let rows: Vec<RealmSnap> = level.map(|child| self.row(*child, at)).collect();
        let own_movers = Movers {
            inside: None,
            names: rows.iter().map(|row| row.realm).collect(),
            at,
            paused,
        };
        if !is_cut {
            self.frame(level_comes, own_movers, to_all, node, rows);
        }
        let places = lookers.iter().filter(|(_, child)| *child != author);
        for (id, child) in places.filter(|_| !is_cut) {
            let place = late.get(id).map(|late| Word {
                at: level_comes + late,
                message: self.place_of(*id, *child, node, at),
                window: *id,
                tells: Tells::Stands(at),
                movers: None,
            });
            self.on_the_way.extend(place);
        }
        let charters = named.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some((*c, said, Story::charter(said)))
        });
        let own_look = (author, self.places[&author].look, self.look(author));
        open.bodies
            .retain(|subject, _| (*subject == author) | named.contains(subject));
        for (subject, said, stmt) in std::iter::once(own_look).chain(charters) {
            if open.bodies.insert(subject, said) != Some(said) {
                let look = ShardToGateway::WindowBody {
                    realm_fence: Fence(1),
                    window: to_all,
                    subject,
                    stmt,
                    authored_at: UniverseTick(at),
                };
                words.push((to_all, look, Tells::Other, None));
            }
        }
        open.relays.retain(|child, _| named.contains(child));
        let is_relayed = |c: &&RealmId| self.speaks(**c, at) & (self.places[*c].relayed_from <= at);
        for child in named.iter().filter(is_relayed) {
            // A statement is compared without its tick: a child that nothing changes says it again at the beat alone.
            let said = self.relayed(to_all, *child, at, UniverseTick(0));
            let said = postcard::to_allocvec(&said).expect("a relay encodes");
            let said = vd_sim::stub::relay::statement_digest(&said);
            if open.relays.insert(*child, said) != Some(said) {
                let word = self.relayed(to_all, *child, at, UniverseTick(at));
                let movers = Movers {
                    inside: Some(*child),
                    names: self.children(*child, at),
                    at,
                    paused: self.places[child].paused,
                };
                words.push((to_all, word, Tells::Other, Some(movers)));
            }
        }
        // Who stands still of those that are named, and where. (In no order that the gateway keeps.)
        let stand = named.iter().filter(|child| !self.places[child].moves);
        let stand = stand.map(|child| (*child, ListEntry::row(&self.row(*child, at))));
        let stands = |window: WindowId, who: &[RealmId]| ShardToGateway::WindowStaticRows {
            realm_fence: Fence(1),
            window,
            authored_at: UniverseTick(at),
            rows: who.iter().map(|child| self.row(*child, at)).collect(),
        };
        if let Some(mut says) = open.follow(stand.collect(), (at, comes)) {
            says.comes.reverse();
            let first: &[RealmId] = if says.is_whole { &[] } else { &says.goes };
            if says.is_whole | !first.is_empty() {
                words.push((to_all, names(to_all, &[], first), Tells::Other, None));
            }
            let mut parts: Vec<&[RealmId]> = says.comes.chunks(A_WORD).collect();
            if says.is_whole | parts.is_empty() {
                parts.push(&[]);
            }
            let last = parts.len() - 1;
            for (i, part) in parts.into_iter().enumerate() {
                let goes = says.goes.iter().filter(|_| i == last).copied().collect();
                let tells = Tells::Still(at, goes, part.to_vec());
                words.push((to_all, stands(to_all, part), tells, None));
            }
        }
        // And last to each window of lookers whose whole list came: all that they need for a first picture was said.
        let ends = ends
            .into_iter()
            .map(|(id, goes)| (id, stands(id, &[]), Tells::Ends(at, goes), None));
        words.extend(ends);
        self.open.insert(to_all, open);
        let words = words
            .into_iter()
            .map(|(window, message, tells, movers)| Word {
                at: comes,
                message: wire(node, MsgClass::Control, &message),
                window,
                tells,
                movers,
            });
        self.on_the_way.extend(words);
    }

    /// Where `child` stands at tick `at`, as the computer `node` says it at the window `id` of the lookers in it.
    fn place_of(&self, id: WindowId, child: RealmId, node: NodeId, at: u64) -> Inbound {
        let place = ShardToGateway::WindowFramePart {
            realm_fence: Fence(1),
            window: id,
            at: UniverseTick(at),
            part: 0,
            parts: 1,
            hop: Some(self.hop(child, at)),
            rows: Vec::new(),
        };
        wire(node, MsgClass::RealmSnapshot, &place)
    }

    /// Send the level of the tick of `movers` to everybody as the line carries it: whole in the tick `comes`, or on a bad line lost, late
    /// or in two parts.
    fn frame(
        &mut self,
        comes: u64,
        movers: Movers,
        window: WindowId,
        node: NodeId,
        rows: Vec<RealmSnap>,
    ) {
        let bad = self.line == Line::Bad;
        let draw = &mut self.levels_draw;
        let parts = 1 + u32::from((next_of(draw, 4) == 0) & bad);
        let share = rows.len().div_ceil(parts as usize);
        let mut comes_in = Vec::new();
        for part in 0..parts {
            let own = rows.iter().skip(part as usize * share).take(share);
            let message = ShardToGateway::WindowFramePart {
                realm_fence: Fence(1),
                window,
                at: UniverseTick(movers.at),
                part,
                parts,
                hop: None,
                rows: own.copied().collect(),
            };
            let message = wire(node, MsgClass::RealmSnapshot, &message);
            let (fate, wait) = (next_of(draw, 12), 1 + next_of(draw, 3));
            let late = u64::from((fate == 1) & bad) * wait;
            if (fate != 0) | !bad {
                comes_in.push(Word {
                    at: comes + late,
                    message,
                    window,
                    tells: Tells::Other,
                    movers: None,
                });
            }
        }
        // (A tick in two parts is whole with the last one that comes, and never where one is lost.)
        let is_whole = comes_in.len() == parts as usize;
        let last = comes_in.iter_mut().filter(|_| is_whole);
        let last = last.max_by_key(|word| word.at);
        last.into_iter()
            .for_each(|word| word.movers = Some(movers.clone()));
        self.on_the_way.extend(comes_in);
    }

    /// Run tick `at` and give what the gateway sent.
    pub(super) fn tick(&mut self, rig: &mut Rig, at: u64) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.tick_with(rig, at, Vec::new())
    }

    /// Run tick `at` with what somebody beside the story says in it, and give what the gateway sent.
    pub(super) fn tick_with(
        &mut self,
        rig: &mut Rig,
        at: u64,
        beside: Vec<Inbound>,
    ) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        self.live(rig, at);
        self.past.insert(at, self.places.clone());
        self.past.remove(&at.wrapping_sub(REMEMBERED));
        let mut inbound = self.say(at);
        inbound.extend(beside);
        let mut clock = rig.world.resource_mut::<ClockSample>();
        (clock.local_tick, clock.universe_tick) = (TickId(at), UniverseTick(at));
        let sent = rig.tick(inbound);
        self.hear(at, &sent);
        sent
    }
}
