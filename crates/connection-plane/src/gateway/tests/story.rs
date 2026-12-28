//! ★ A STORY OF MANY COMPUTERS AGAINST ONE GATEWAY (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): the rig of
//! the gates that read what each client was told.
//!
//! The story plays the computers of a small world: a galaxy of two star systems, planets, a moon, parked and flying
//! hulls. It answers each window that the gateway opens and states each realm's frame at each tick. A fixed draw lets
//! things happen: a look or a charter changes; a hull crosses between the two star systems with its pilot aboard; a
//! walker boards a hull and comes back; ★ a carrier flies out of a star system and back, with two shuttles in its hangar
//! ([`hangars`], F8-16c). On a calm line ([`Line::Calm`]) a verdict also names a child or lets go of it,
//! and a hull parks or flies off. On a late line ([`Line::Late`]) the same happens, and each computer is heard some
//! ticks late, so a picture stands at a tick that some windows have left behind. On a line that comes apart
//! ([`Line::Apart`]) each computer's words come some ticks behind its levels too: they are two lanes. On a bad line
//! ([`Line::Bad`]) a frame is lost, comes late or comes in parts, and a computer stops for a while. On a line with pauses
//! ([`Line::Pauses`]) the orchestrator is out from time to time: each session pauses and each computer stops, and they go
//! on one after the other; and a hull that crossed often turns back at once. In a script ([`Line::Script`]) nothing
//! happens but what the test does.
//!
//! ★ THERE ARE TWO CASTS ([`Cast`], F8-16c, rule C-6). In the second one players stand aboard the carrier, in its hangar and in the
//! galaxy, the carrier flies into either star system, a shuttle docks at any tick, and ships end and are built.
//!
//! ★ A COMPUTER SPEAKS AS A SHARD DOES (F8-15e): its level goes on one lane; on the other one it says what its children
//! say of themselves, the list of the realms in range, the looks and the charters, and last its still children in range,
//! also where nobody stands still. At a keep-alive it says each of them again; the still children only where the gateway
//! holds others. ★ And at each tick it says the rows of the players who stand in its realm (F8-16a), and for some ticks
//! more those of a player who just left it ([`COPY_TICKS`]). ★ Where a hull crosses, the orchestrator says so to the gateway
//! in the same tick, and the computer of the realm that it left says nothing more at the window round it.
//!
//! The story remembers the world of the last ticks ([`Story::stood`]), so a gate can hold a picture against the world
//! itself and not against what the gateway made of it.
//!
//! **Example.** Two players fly aboard one hull: they share each fold, and one of them is told the same picture as the
//! other. Beside them a walker on the third planet boards a hull, and the walker's picture turns to the hull's frame.

use super::*;
use std::ops::Range;
use vd_core::frame::FramePlacement;
use vd_core::glam::DQuat;
use vd_sim::stub::COPY_TICKS;
use vd_wire::session_flow::{HopRow, seal_relay_statements};

/// The keep-alive beat of a story, in ticks: short, so a story of some hundred ticks holds many beats.
pub(super) const BEAT: u64 = 5;

/// One hold of a story's gateway and a tick: a hull crosses once in this time at most, so the parts of a picture that one
/// crossing holds are not there any more when the next one comes. (On a line with pauses it can turn back at once.)
pub(super) const HOLD: u64 = 2 * BEAT + 2;

/// ★ The span of a ring of the gateway's words in ticks ([`WindowTuning::ring_span_ticks`]), and for how many ticks it knows who
/// left them ([`WindowTuning::silent_ttl_ticks`]).
const RING: u64 = 2 * BEAT + 1;
const NOTED: u64 = 2 * RING;

/// For how many levels a look lives, and what a computer said of the inside of one of its children
/// ([`crate::window::WindowTuning::look_ttl_ticks`]).
const LOOK: u64 = 3 * BEAT + 1;

/// How long an outage of the orchestrator can last on a line with pauses, in ticks.
pub(super) const OUTAGE: u64 = 60;

/// ★ A computer that says nothing for longer than so many ticks HANGS ([`Story::hangs_round`]): where a player's hull
/// crosses in that time, the gateway can come to the end of its hold before the new computer speaks.
const HANGS: u64 = 5;

/// For how many ticks the parent of a hull that came to a stop still says it with the movers, at no speed (F8-16a).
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
    /// No hull parks: a shard never says that a ship stands still.
    Apart,
    /// Frames are lost, late or cut in two; computers stop; the verdicts and the parked hulls stand.
    Bad,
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
}

impl Cast {
    /// ★ The number of the carrier: the ship that flies out of System 7 with two shuttles in its hangar.
    const fn carrier(self) -> u64 {
        match self {
            Cast::First => 6,
            Cast::Second => 40,
        }
    }

    /// The star systems that the carrier flies into.
    const fn systems(self) -> &'static [RealmId] {
        match self {
            Cast::First => &[NEAR],
            Cast::Second => &STAR_SYSTEMS,
        }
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

/// The place of the floating shuttle in the hangar when the story begins, or when it is built, and how it floats.
const FLOATS_FROM_M: f64 = 45.0;
const FLOATS_ALONG: DVec3 = DVec3::new(0.0, FLOATS_MPS, FLOATS_MPS / 4.0);

/// Whether `realm` is a ship that is on its way or stands in another ship: each one but those that park outside ([`PARKED`]).
pub(super) fn flies(realm: RealmId) -> bool {
    let is_parked = PARKED.map(ship).any(|parked| parked == realm);
    matches!(realm, RealmId::Ship(_)) & !is_parked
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
    /// ★ How far its pilot's push swings it about its steady flight, in metres ([`SWINGS_M`]); nought where nobody pushes.
    pub(super) swing_m: f64,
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
    /// How many ticks late its computer is heard.
    lag: u64,
    /// How many ticks its words come behind its levels.
    apart: u64,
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
        (at as f64 - self.stood as f64 + ahead as f64) / 50.0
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
        self.here(said) + self.speed(said) * ((at as f64 - said as f64) / 50.0)
    }

    /// How it is turned in its parent's frame at tick `at`, if it had moved for `ahead` ticks more.
    pub(super) fn facing(&self, at: u64, ahead: i64) -> DQuat {
        DQuat::from_rotation_y(self.turned_rad + self.turn_rps * self.moved_s(at, ahead))
    }

    /// How far it turns in so many ticks, in radians.
    pub(super) fn turns_in(&self, ticks: u64) -> f64 {
        self.turn_rps.abs() * (ticks as f64 / 50.0)
    }

    /// It stands at `here` at tick `at` and moves with `vel` from there.
    fn goes_from(&mut self, at: u64, here: DVec3, vel: DVec3) {
        let moved_s = self.moved_s(at, 0);
        (self.at_m, self.vel) = (here - vel * moved_s - self.swung(moved_s).0, vel);
    }
}

/// One window as the computer behind it holds it, with what was said there last.
#[derive(Clone, Debug)]
struct Open {
    node: NodeId,
    scope: WindowScope,
    /// The digest of the still rows that the gateway holds: none before the first ones, and none where it says that it
    /// holds none; and the tick that these rows carry. The next ones are compared at that tick, as a shard does it.
    holds: Option<u64>,
    still_at: u64,
    /// The children that this window's verdict leaves out.
    unseen: BTreeSet<RealmId>,
    /// Whether the whole list is due, also where it names nobody: at the open and at each keep-alive.
    is_due: bool,
    members: BTreeSet<RealmId>,
    bodies: BTreeMap<RealmId, u64>,
    relays: BTreeMap<RealmId, u64>,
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

/// What a message says of the opening of a window.
enum Tells {
    /// Who is in range now, and who is it no more.
    Range(Vec<RealmId>, Vec<RealmId>),
    /// Who stands still at a tick: the last word of the opening.
    Still(u64, Vec<RealmId>),
    /// The orchestrator's note of a tick: in which realm a hull is.
    Where(u64, RealmId, RealmId),
    Other,
}

/// What the gateway heard of the opening of one window, by the messages as they came.
#[derive(Default)]
struct Heard {
    in_range: BTreeSet<RealmId>,
    /// ★ Whom the list let go of, with the newest level then ([`Heard::shows`]).
    let_go: BTreeMap<RealmId, u64>,
    is_served: bool,
    /// Who was said to stand still, and the tick of the statement that named the child no more. None for the newest one.
    still: BTreeMap<RealmId, Option<u64>>,
    /// The words of those who move, in each inside and among the author's own children.
    words: BTreeMap<Option<RealmId>, Moved>,
    /// ★ The last word of an inside whose child nobody named here yet ([`Heard::hears`]).
    waits: BTreeMap<RealmId, Movers>,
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
        let own = self.words.get(&None).into_iter();
        let ticks = own.flat_map(|own| own.levels.keys().rev());
        let ticks: Vec<u64> = ticks.take(levels as usize + 1).copied().collect();
        let before_the_first = levels + 1 - ticks.len() as u64;
        let first = ticks.last();
        first.map_or(0, |first| first.saturating_sub(before_the_first))
    }

    /// Whether the author names `child` now, as one that moves or as one that stands still.
    fn names(&self, child: RealmId) -> bool {
        let own = self.words.get(&None);
        let newest = own.and_then(|own| own.levels.values().next_back());
        newest.is_some_and(|names| names.contains(&child)) | (self.still.get(&child) == Some(&None))
    }

    /// ★ Whether the window shows who is in `child` (F8-16c, rule C-6; [`window::WindowIngest::shows_who_is_in`]): the child is in
    /// range, or it was some levels ago, or when it left, and the window holds a word of its inside; or the author names it only since some
    /// levels; or it left before the window's first level.
    fn shows(&self, child: RealmId) -> bool {
        let is_held = self.words.contains_key(&Some(child));
        let own = self.words.get(&None);
        let since = own.zip(self.let_go.get(&child));
        let was_in_range = since.is_some_and(|(own, since)| {
            let mut later = own.levels.range(since + 1..).skip(COPY_TICKS as usize);
            later.all(|(_, names)| is_held & !names.contains(&child))
        });
        let before = own.and_then(|own| own.levels.values().nth_back(COPY_TICKS as usize));
        let moves_in = before.is_some_and(|names| !names.contains(&child));
        let came_lately = moves_in & !self.still.contains_key(&child) & self.names(child);
        let inside = own.zip(self.words.get(&Some(child)));
        let left_before = inside.is_some_and(|(own, inside)| Some(inside.at) < own.began);
        self.in_range.contains(&child) | was_in_range | came_lately | left_before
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

    /// The oldest level that the gateway holds in its ring of these words: two that are not after the start of its span
    /// ([`crate::words::Words::trim`]).
    fn ring(&self) -> u64 {
        let from = self.at.saturating_sub(RING);
        let mut old = self.levels.range(..=from).rev();
        let kept = old.nth(1).or(self.levels.iter().next());
        kept.map_or(0, |(at, _)| *at)
    }

    /// The tick of the level that speaks for the tick `t`: of those that the gateway holds, the newest one that is not after
    /// it, or the next one where that is nearer.
    fn nearest(&self, t: u64) -> Option<u64> {
        let held = self.levels.range(self.ring()..).map(|(at, _)| *at);
        let (before, after): (Vec<u64>, Vec<u64>) = held.partition(|at| *at <= t);
        let (before, after) = (before.last().copied(), after.first().copied());
        let is_near = |at: &u64| before.is_none_or(|b| (at - t < t - b) & (at - t <= RING));
        after.filter(is_near).or(before)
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
    fn last_of(&self, realm: RealmId, t: u64, opened: Option<u64>) -> Option<u64> {
        let mut said = self.levels.range(..=t);
        let last = said.rfind(|(_, names)| names.contains(&realm));
        let last = last.map(|(at, _)| *at)?;
        let next = self.levels.range(last..=t).nth(1);
        let is_before = opened.is_some_and(|opened| last < opened);
        (next.is_some() | is_before).then_some(last)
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
    /// The messages on their way, in the order that they were said.
    on_the_way: Vec<Word>,
    /// What the gateway heard so far, for each window.
    heard: BTreeMap<WindowId, Heard>,
    /// ★ The newest tick that a level said, and the last ticks in which none did, where these are more than one hold.
    newest: u64,
    silence: Option<Range<u64>>,
    /// The players: each one's client and the realm that it stands in.
    pub(super) players: Vec<(NodeId, RealmId)>,
    /// The copies of the players who left a realm: that realm's computer says their rows before the tick stated.
    copies: Vec<(u64, NodeId, RealmId)>,
    /// The draw of what happens to the players' rows on a bad line, beside the story's own one.
    rows_draw: u64,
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
    /// How often a computer named somebody who stands still.
    pub(super) rosters: u64,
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
                moves: speed != 0.0,
                named_from: 0,
                relayed_from: 0,
                look: 1,
                charter: matches!(realm, RealmId::Planet(_)).then_some(1),
                sleeps: 0..0,
                lag: 0,
                apart: 0,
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
        let is_second = cast == Cast::Second;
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
        for (k, degrees) in turns {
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
        let stands = match cast {
            Cast::First => [ship(1), ship(1), ship(2), THIRD, ship(5), NEAR, ship(4)],
            Cast::Second => [ship(1), carrier, ship(2), THIRD, ship(5), GALAXY, parked],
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
            on_the_way: Vec::new(),
            heard: BTreeMap::new(),
            newest: 0,
            silence: None,
            players: clients.zip(stands).collect(),
            copies: Vec::new(),
            rows_draw: seed ^ 0x5bd1_e995,
            lost_rows: BTreeMap::new(),
            seen_by_one: BTreeMap::new(),
            settles: Vec::new(),
            crosses_again: 0,
            walks_again: 0,
            carrier_again: 0,
            docks_again: 0,
            note_lag: 0,
            leaving: Vec::new(),
            rosters: 0,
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
        };
        let realms: Vec<RealmId> = story.places.keys().copied().collect();
        for realm in &realms {
            if matches!(line, Line::Late | Line::Apart) {
                let lag = story.roll(3);
                story.lags(*realm, lag);
            }
            if line == Line::Apart {
                let apart = story.roll(4);
                story.places.get_mut(realm).expect("a realm").apart = apart;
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
        rig.ends_openings = false;
        let mut config = rig.world.resource_mut::<GatewayConfig>();
        config.session_recheck_interval = BEAT;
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
        self.draw ^= self.draw << 13;
        self.draw ^= self.draw >> 7;
        self.draw ^= self.draw << 17;
        self.draw % n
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
            if !ways.iter().any(is_way) {
                ways.push(way);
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

    /// Whether the gateway heard all that the opening of `window` says, by the messages as they came.
    pub(super) fn is_served(&self, window: WindowId) -> bool {
        self.heard.get(&window).is_some_and(|heard| heard.is_served)
    }

    /// Whether the gateway heard at `window` that `realm` is in range and stood still at the tick `at`: by the newest
    /// statement, or by one that a later one ended behind that tick. (★ CORRECTED by F8-16a: a ship can come into range in the
    /// tick in which it flies off, and then nobody ever says where it stood.)
    pub(super) fn stands_there(&self, window: WindowId, realm: RealmId, at: u64) -> bool {
        self.heard.get(&window).is_some_and(|heard| {
            let until = heard.still.get(&realm);
            let stood = until.is_some_and(|until| until.is_none_or(|until| at < until));
            stood & heard.in_range.contains(&realm)
        })
    }

    /// ★ The realms of which a window of the gateway heard one word alone, since they came there or since a pause of the
    /// computer that says them, each with the ticks of the oldest and of the newest such word (F8-16a): a row states no turn,
    /// so nobody can tell from one word how a hull turns. (★ CORRECTED: the oldest one alone was asked for, and the galaxy's
    /// word was of a later tick than the star system's own.) In a picture of tick `t`, which can be from before a hull came
    /// back. ★ The word of one that is named no more counts for as long as it goes on in that picture ([`NOTED`]). (CORRECTED, FOUND by the second
    /// cast: the newest level said it, and the picture was of the tick before.)
    pub(super) fn heard_once(&self, t: u64) -> BTreeMap<RealmId, [u64; 2]> {
        let open = self
            .heard
            .iter()
            .filter(|(id, _)| self.open.contains_key(id));
        let words = open.flat_map(|(_, heard)| heard.words.values());
        let words = words.flat_map(|moved| &moved.words);
        let words = words.flat_map(|(realm, word)| {
            let goes_on = word.out.is_none_or(|out| t < out + NOTED);
            let now = (goes_on & !word.is_beside).then_some(word.said);
            let before = word.alone.filter(|_| t < word.came);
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
    /// ★ And where no level of these windows names the ship for the tick, nobody relays its inside any more, so what that inside says of a thing is a
    /// last word where the orchestrator's note has the thing elsewhere since (rule C-6, F31; ★ CORRECTED, FOUND by the second cast: a shuttle was
    /// built in the hangar, took off two ticks later and the carrier left in the next one. What the hangar said of the shuttle came behind all
    /// that, so no picture ever had it there).
    ///
    /// The realm round the player's own one says where that one is, whatever another computer relays of it.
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

    /// Whether a picture made of the windows `way` reads what `window` relays of the inside of `child`: of a realm of the way only what the window
    /// right above it relays, beside the realm's own window; and of each other realm what any window relays. (FOUND by the second cast: a
    /// carrier with the player's shuttle in it had flown on, and the window two levels above it held a word that the picture did not read.)
    fn reads(way: &[(WindowId, RealmId)], window: WindowId, child: RealmId) -> bool {
        let at = way.iter().position(|(_, author)| *author == child);
        at.is_none_or(|at| way.get(at + 1).is_some_and(|(above, _)| *above == window))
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
        // The first tick that the window of the picture on the computer of `author` heard.
        let opened = |author: RealmId| {
            let window = way.iter().find(|(_, chained)| *chained == author);
            let heard = window.and_then(|(window, _)| self.heard.get(window));
            heard.and_then(|heard| heard.words.get(&None)?.began)
        };
        let is_own = way.first().is_some_and(|(_, own)| *own == realm);
        let windows = if is_own {
            way.get(1..2).unwrap_or(&[])
        } else {
            way
        };
        let is_shown = |child: RealmId| {
            let mut heard = windows
                .iter()
                .filter_map(|(window, _)| self.heard.get(window));
            heard.any(|heard| heard.shows(child) & heard.words.contains_key(&Some(child)))
        };
        let speaks_for = |child: RealmId| {
            let relays = windows.iter().filter_map(|(window, _)| {
                let heard = self.heard.get(window)?;
                let moved = heard.words.get(&Some(child))?;
                let levels = heard.words.get(&None);
                let own = levels.and_then(|own| own.nearest(t));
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
                let heard = self.heard.get(window);
                let holds = heard.filter(|heard| heard.words.contains_key(&Some(child)));
                let own = holds.and_then(|heard| heard.words.get(&None));
                let level = own.and_then(|own| own.levels.get(&own.nearest(t)?));
                // (A star system stands still, and its author says so once.)
                let still = holds.and_then(|heard| heard.still.get(&child));
                let is_still = still.is_some_and(|out| out.is_none_or(|out| out > t));
                is_still | level.is_some_and(|names| names.contains(&child))
            });
            tells & is_shown(child)
        };
        let went = self.noted_at(realm, t);
        let is_over = |child: RealmId, said: u64| {
            let went = went.is_some_and(|(since, into)| (since > said) & (into != child));
            went && !is_relayed(child)
        };
        for (window, author) in windows {
            let Some(heard) = self.heard.get(window) else {
                continue;
            };
            let own = heard.words.get(&None).and_then(|own| own.nearest(t));
            let said_for = |own: Option<u64>| own.map_or(t, |said| said.max(t));
            for (inside, moved) in &heard.words {
                // (Who left a realm of the way is read up to the word that its own window has for the tick. FOUND by the second cast: that window
                // opened seven ticks behind the picture's tick, so its first level speaks, and a shuttle left between the two.)
                let chained = way.iter().find(|(_, chained)| Some(*chained) == *inside);
                let is_chained = chained.is_some();
                let its_own = chained.and_then(|(window, _)| self.heard.get(window));
                let its_own = its_own.and_then(|heard| heard.words.get(&None)?.nearest(t));
                let until = said_for(if is_chained { its_own } else { own });
                let said = inside.map_or(own, |_| moved.at_or_before(until));
                let by = inside.unwrap_or(*author);
                let is_folded = inside.is_none_or(&is_shown);
                let names = |said: &u64| moved.levels[said].contains(&realm);
                let speaks = is_folded & !is_chained & !(is_own & inside.is_some());
                let said = said.filter(|_| speaks).filter(names);
                let said =
                    said.filter(|_| inside.is_none_or(|child| speaks_for(child) == Some(*window)));
                let is_last =
                    said.is_some_and(|said| inside.is_some_and(|child| is_over(child, said)));
                let word = said.map(|said| (by, said));
                there.extend(word.filter(|_| !is_last));
                last.extend(word.filter(|(_, said)| is_last & (self.passed(*said, t) <= NOTED)));
                let begins = |child: RealmId| {
                    let speaks = speaks_for(child).filter(|speaks| speaks != window)?;
                    self.heard.get(&speaks)?.words.get(&Some(child))?.began
                };
                let opened = inside.and_then(|child| opened(child).or_else(|| begins(child)));
                let left = moved.last_of(realm, until, opened);
                let left = left.filter(|said| self.passed(*said, t) <= NOTED);
                let is_read = inside.is_none_or(|child| Story::reads(way, *window, child));
                last.extend(
                    left.filter(|_| (is_folded | is_chained) & is_read)
                        .map(|said| (by, said)),
                );
            }
        }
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
        let silence = self.silence.as_ref().filter(|silence| silence.end <= t);
        let still = silence.map_or(0, |silence| {
            silence.end.saturating_sub(silence.start.max(said + 1))
        });
        let is_long = still >= HOLD;
        t.saturating_sub(said) - u64::from(is_long) * still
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
        let mut heard = way.iter().filter_map(|(window, _)| self.heard.get(window));
        let relays = |heard: &Heard| heard.shows(holder) & heard.words.contains_key(&Some(holder));
        let is_here = self.stood(t)[&holder].parent.is_some_and(is_own);
        is_own(holder) | (is_here & heard.any(relays))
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
        let own = way.first().and_then(|(own, _)| self.heard.get(own));
        let own = own.and_then(|own| own.words.get(&None));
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
        let still = way.iter().filter_map(|(window, author)| {
            let out = self.heard.get(window)?.still.get(&realm)?;
            Some((*author, *out))
        });
        let mut still = still.map(|(author, out)| {
            let left = out.filter(|out| *out <= t);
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

    /// Whether a computer of the windows `way` names `realm` for the tick `t`, by a level or by what it says of the inside of a ship.
    pub(super) fn is_named(&self, way: &[(WindowId, RealmId)], realm: RealmId, t: u64) -> bool {
        let [there, _] = self.words_of(way, realm, t);
        !there.is_empty()
    }

    /// Whether one of `realms` changes its parent at most `ticks` ticks before or behind the tick `t`.
    pub(super) fn crosses_about(&self, realms: &[RealmId], t: u64, ticks: u64) -> bool {
        let about = self.past.range(t.saturating_sub(ticks)..=t + ticks);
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
        let mut heard = way.iter().filter_map(|(window, _)| self.heard.get(window));
        let is_shown = heard.any(|heard| heard.shows(into));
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
        (((into != by) | is_since) & is_heard).then_some(into)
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
            let words = self.heard.get(window).map(|heard| &heard.words);
            let own = words.filter(|_| *author == by);
            let own = own.and_then(|words| words.get(&None));
            let words = words.filter(|_| Story::reads(way, *window, by));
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
            Some((author, self.heard.get(window)?))
        });
        let mut words = heard.flat_map(|(author, heard)| {
            let words = heard.words.iter();
            words.map(move |(inside, moved)| (inside.or(author), moved))
        });
        words.any(|(computer, moved)| {
            let knew = moved.knew.get(&realm);
            knew.is_some_and(|said| (t < said + BEAT) & ((*said <= t) | (computer == by)))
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
        (self.back_at, self.out_again) = (back, back + 4 * BEAT + self.roll(40));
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
        self.names_the_computers(rig);
    }

    /// ★ The hull `realm` flies off in tick `at` from where it stands, or it comes to a stop there. For some ticks more its
    /// parent says it with the movers, at no speed; then it stands still. (★ CORRECTED by F8-16a: it stopped in full
    /// flight, and it jumped to another place. No thing of the game does so.)
    fn parks(&mut self, realm: RealmId, at: u64) {
        if self.settles.iter().any(|(_, hull)| *hull == realm) {
            return;
        }
        let place = self.places.get_mut(&realm).expect("a hull");
        let (here, stops) = (place.here(at), place.moves);
        place.goes_from(at, here, DVec3::Y * 150.0 * f64::from(u8::from(!stops)));
        place.moves = true;
        self.settles.extend(stops.then_some((at + SETTLES, realm)));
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
        if sessions.by_session[&sid].realm == Some(realm) {
            self.says_where(realm, at);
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
            if !place.sleeps.contains(&at) {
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
        for (_, hull) in self.settles.iter().filter(|(end, _)| *end == at) {
            self.places.get_mut(hull).expect("a hull").moves = false;
        }
        self.settles.retain(|(end, _)| *end > at);
        if self.roll(8) == 0 {
            let realm = self.any_realm();
            self.places.get_mut(&realm).expect("a realm").look += 1;
        }
        if self.roll(16) == 0 {
            let realm = self.any_realm();
            let place = self.places.get_mut(&realm).expect("a realm");
            place.charter = place.charter.map(|said| said + 1);
        }
        let (hull_crosses, walker_crosses) = (self.roll(40) == 0, self.roll(40) == 0);
        let (carrier_crosses, shuttle_docks) = (self.roll(30) == 0, self.roll(30) == 0);
        // Nobody crosses while the orchestrator is out, and until each session goes on. And nobody crosses where the computer
        // on one of the two sides is silent, or was some ticks ago: a crossing is the work of both, for some ticks. (★
        // CORRECTED by F8-16a. ★ AND THEN: a hull leaves by the work of the computer that it leaves alone, and the next one can
        // hang. FOUND by a review, which read faults there that no story could show.)
        let is_out = (self.line == Line::Pauses) & (at < self.back_at + BEAT);
        let works = |side: &RealmId| {
            let mut lately = at.saturating_sub(BEAT)..=at;
            lately.all(|at| self.speaks(*side, at))
        };
        let waits = |sides: &[RealmId]| is_out | !sides.iter().all(works);
        let from = self.places[&ship(2)].parent.expect("a star system");
        let pauses = self.line == Line::Pauses;
        let sides = if pauses { &[NEAR, FAR][..] } else { &[from] };
        let (hull_waits, walker_waits) = (waits(sides), waits(&[THIRD, ship(4)]));
        let carrier_from = self.places[&self.carrier].parent.expect("a carrier flies");
        let carrier_waits = if pauses {
            waits(self.cast.systems()) | waits(&[GALAXY])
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
        let can_dock = match self.cast {
            Cast::First => is_settled & (is_beside | is_aboard),
            Cast::Second => (is_settled & is_aboard) | (is_named & is_beside) | is_left,
        };
        let from_side = shuttle.parent.unwrap_or(carrier_from);
        let docks_wait = waits(&[carrier_from, self.carrier, from_side]) | !can_dock;
        let turns_back = self.turns_back == Some(at);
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
            let to = match (carrier_from, systems) {
                (GALAXY, [system]) => *system,
                (GALAXY, _) => systems[self.roll(systems.len() as u64) as usize],
                _ => GALAXY,
            };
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
            let (realm, k) = (self.any_realm(), self.roll(self.open.len() as u64) as usize);
            let window = self.open.values_mut().nth(k).expect("an open window");
            // The star systems are always in range: no picture may lack one ([`STAR_SYSTEMS`]).
            if !window.unseen.remove(&realm) & !STAR_SYSTEMS.contains(&realm) {
                window.unseen.insert(realm);
            }
        }
        if parks & calm & (self.line != Line::Apart) {
            let realm = ship(PARKED.start + self.roll(PARKED.end - PARKED.start));
            self.parks(realm, at);
        }
        if stops & (self.line == Line::Bad) {
            // (One hang at a time: a computer that hung works for a beat before it can hang again.)
            let (realm, wakes) = (self.any_realm(), at + 10 + self.roll(50));
            let mut lately = at.saturating_sub(BEAT)..=at;
            if lately.all(|at| self.speaks(realm, at)) {
                self.stops(realm, wakes);
            }
        }
        if self.cast == Cast::Second {
            self.ends_and_builds(at);
        }
        // A pause begins when the orchestrator was not heard for seconds, so nobody crossed in the last ones.
        let settled = at >= self.crossed_at + HOLD;
        if (self.line == Line::Pauses) & (at >= self.out_again) & settled {
            self.goes_out(at);
        }
    }

    /// The hull `hull` goes over from one realm into another one in tick `at`, and flies on without a jump. On a line that is
    /// late the next computer takes it up some ticks later, and so the orchestrator's note comes. What stands in the hull the next
    /// computer says from a tick behind that on.
    fn goes_over(&mut self, hull: RealmId, (from, to): (RealmId, RealmId), at: u64) {
        let between = self.places[&from].here(at) - self.places[&to].here(at);
        let place = self.places.get_mut(&hull).expect("a hull");
        (place.parent, place.at_m) = (Some(to), place.at_m + between);
        self.is_taken_up(hull, at);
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
        let sides = [self.places[&self.floats].parent, parent];
        let [from, to] = sides.map(|side| self.places[&side.expect("a shuttle docks")].here(at));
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
            let here = here + (from - to);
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

    /// Hear what the gateway sent in the tick before: the windows that it opened, asserted again and closed.
    fn hear(&mut self, sent: &[(NodeId, MsgClass, Vec<u8>)]) {
        let computers: BTreeSet<NodeId> = self.places.values().map(|p| p.node).collect();
        for (node, _, bytes) in sent.iter().filter(|(node, ..)| computers.contains(node)) {
            match postcard::from_bytes::<GatewayToShard>(bytes) {
                Ok(GatewayToShard::WindowOpen {
                    window,
                    scope,
                    static_held,
                }) => {
                    let fresh = Open {
                        node: *node,
                        scope,
                        holds: None,
                        still_at: 0,
                        unseen: BTreeSet::new(),
                        is_due: true,
                        members: BTreeSet::new(),
                        bodies: BTreeMap::new(),
                        relays: BTreeMap::new(),
                    };
                    let open = self.open.entry(window).or_insert(fresh);
                    // A keep-alive serves the bodies, the list and the relays again, and the still rows where the gateway
                    // holds others.
                    open.holds = static_held;
                    open.is_due = true;
                    open.bodies.clear();
                    open.relays.clear();
                }
                Ok(GatewayToShard::WindowClose { window }) => {
                    self.open.remove(&window);
                }
                _ => {}
            }
        }
    }

    /// Everything that the gateway hears in tick `at`, with what the computers say in it.
    fn say(&mut self, at: u64) -> Vec<Inbound> {
        self.say_who_left(at);
        let windows: Vec<WindowId> = self.open.keys().copied().collect();
        for id in windows {
            let node = self.open[&id].node;
            let author = self.places.iter().find(|(_, place)| place.node == node);
            let author = *author.expect("a computer of the story").0;
            if self.speaks(author, at) {
                self.say_at(id, author, at);
            }
        }
        self.say_the_players(at);
        let on_the_way = std::mem::take(&mut self.on_the_way);
        let (due, later): (Vec<Word>, Vec<Word>) =
            on_the_way.into_iter().partition(|word| word.at <= at);
        self.on_the_way = later;
        let come = due.into_iter().map(|word| self.comes(word)).collect();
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
                at: at + place.lag + place.apart,
                message: wire(place.node, MsgClass::Control, &left),
                window: WindowId(0),
                tells: Tells::Other,
                movers: None,
            });
            let (node, seen) = (place.node, self.seen_by_one.get(&realm).copied());
            let own = self.open.values_mut();
            let own =
                own.filter(|open| (open.node == node) & (open.scope == WindowScope::Occupants));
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
        there.retain(|realm, _| self.speaks(*realm, at) & !is_lost(realm));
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
                    at: at + place.lag + late,
                    message: wire(place.node, MsgClass::Snapshot, &frame),
                    window: WindowId(0),
                    tells: Tells::Other,
                    movers: None,
                });
            }
        }
    }

    /// The gateway hears `word` now.
    fn comes(&mut self, word: Word) -> Inbound {
        let heard = self.heard.entry(word.window).or_default();
        match word.tells {
            Tells::Range(added, removed) => {
                heard.in_range.extend(added);
                let newest = heard.words.get(&None).map_or(0, |own| own.at);
                let goes = removed
                    .iter()
                    .filter(|realm| heard.in_range.contains(realm));
                heard.let_go.extend(goes.map(|realm| (*realm, newest)));
                heard.in_range.retain(|realm| !removed.contains(realm));
            }
            Tells::Where(at, hull, round) => {
                let (newest, stays) = self.noted.entry(hull).or_default();
                let is_there = stays.last().is_some_and(|(_, held)| *held == round);
                let is_new = *newest <= at;
                stays.extend((is_new & !is_there).then_some((at, round)));
                *newest = at.max(*newest);
            }
            Tells::Still(at, still) => {
                heard.is_served = true;
                for until in heard.still.values_mut() {
                    let _ = until.get_or_insert(at);
                }
                heard
                    .still
                    .extend(still.into_iter().map(|realm| (realm, None)));
                heard.takes_who_waits();
            }
            Tells::Other => {}
        }
        if let Some(level) = word.movers {
            if level.inside.is_none() & (level.at > self.newest) {
                let since = self.newest + 1;
                let is_long = level.at - since >= HOLD;
                self.silence = is_long.then_some(since..level.at).or(self.silence.take());
                self.newest = level.at;
            }
            heard.hears(level);
        }
        word.message
    }

    /// What `author` says at the window `id` in tick `at`, in the order of a shard's tick: its level on one lane; on the
    /// other one what its children say, who is in range, the looks and the charters, and last who stands still.
    fn say_at(&mut self, id: WindowId, author: RealmId, at: u64) {
        let mut open = self.open.remove(&id).expect("an open window");
        let children = self.children(author, at);
        let place = &self.places[&author];
        let (own_look, comes) = (place.look, at + place.lag + place.apart);
        let (level_comes, node) = (at + place.lag, open.node);
        let all: BTreeSet<RealmId> = children.iter().copied().collect();
        let asked = child_of(open.scope);
        // A hull that crossed is no child of this author any more: the author says nothing at the window round it.
        if asked.is_some_and(|child| !all.contains(&child)) {
            self.open.insert(id, open);
            return;
        }
        let hop = asked.map(|child| self.hop(child, at));
        let moves = |child: &&RealmId| self.places[*child].moves;
        let (moving, still): (Vec<&RealmId>, Vec<&RealmId>) = children.iter().partition(moves);
        let rows: Vec<RealmSnap> = moving.iter().map(|c| self.row(**c, at)).collect();
        let movers_in = |child: RealmId| {
            Some(Movers {
                inside: Some(child),
                names: self.children(child, at),
                at,
                paused: self.places[&child].paused,
            })
        };
        let own_movers = Movers {
            inside: None,
            names: rows.iter().map(|row| row.realm).collect(),
            at,
            paused: place.paused,
        };
        let mut words: Vec<(ShardToGateway, Tells, Option<Movers>)> = Vec::new();
        let is_relayed = |c: &&RealmId| self.speaks(**c, at) & (self.places[*c].relayed_from <= at);
        for child in children.iter().filter(is_relayed) {
            // A statement is compared without its tick: a child that nothing changes says it again at the beat alone.
            let said = self.relayed(id, *child, at, UniverseTick(0));
            let said = postcard::to_allocvec(&said).expect("a relay encodes");
            let said = vd_sim::stub::relay::statement_digest(&said);
            if open.relays.insert(*child, said) != Some(said) {
                let word = self.relayed(id, *child, at, UniverseTick(at));
                words.push((word, Tells::Other, movers_in(*child)));
            }
        }
        let seen: BTreeSet<RealmId> = all.difference(&open.unseen).copied().collect();
        let is_due = std::mem::replace(&mut open.is_due, false);
        if is_due | (seen != open.members) {
            let known = |realm: &&RealmId| !is_due & open.members.contains(*realm);
            let added: Vec<RealmId> = seen.iter().filter(|r| !known(r)).copied().collect();
            let removed: Vec<RealmId> = open.members.difference(&seen).copied().collect();
            let list = ShardToGateway::WindowMembership {
                window: id,
                added: added.clone(),
                removed: removed.clone(),
            };
            words.push((list, Tells::Range(added, removed), None));
            open.members = seen;
        }
        let charters = children.iter().filter_map(|c| {
            let said = self.places[c].charter?;
            Some((*c, said, Story::charter(said)))
        });
        let own_look = (author, own_look, self.look(author));
        for (subject, said, stmt) in std::iter::once(own_look).chain(charters) {
            if open.bodies.insert(subject, said) != Some(said) {
                let look = ShardToGateway::WindowBody {
                    realm_fence: Fence(1),
                    window: id,
                    subject,
                    stmt,
                    authored_at: UniverseTick(at),
                };
                words.push((look, Tells::Other, None));
            }
        }
        // Who stands still in range, and the child that the window is for. In no order that the gateway keeps: the digest
        // is of the rows as they are said.
        let is_told =
            |child: &&&RealmId| open.members.contains(**child) | (asked == Some(***child));
        let still = still.iter().rev().filter(is_told);
        let still: Vec<RealmId> = still.map(|child| **child).collect();
        let stated = |at: u64| -> (Vec<RealmSnap>, Option<u64>) {
            let rows: Vec<RealmSnap> = still.iter().map(|child| self.row(*child, at)).collect();
            let encoded = postcard::to_allocvec(&rows).expect("rows encode");
            (rows, Some(vd_sim::stub::relay::statement_digest(&encoded)))
        };
        if stated(open.still_at).1 != open.holds {
            let (rows, digest) = stated(at);
            (open.holds, open.still_at) = (digest, at);
            self.rosters += u64::from(!rows.is_empty());
            let rows = ShardToGateway::WindowStaticRows {
                realm_fence: Fence(1),
                window: id,
                authored_at: UniverseTick(at),
                rows,
            };
            words.push((rows, Tells::Still(at, still), None));
        }
        self.frame(level_comes, own_movers, id, node, hop, rows);
        let words = words.into_iter().map(|(message, tells, movers)| Word {
            at: comes,
            message: wire(node, MsgClass::Control, &message),
            window: id,
            tells,
            movers,
        });
        self.on_the_way.extend(words);
        self.open.insert(id, open);
    }

    /// Send the frame of the tick of `movers` as the line carries it: whole in the tick `comes`, or on a bad line lost, late
    /// or in two parts.
    fn frame(
        &mut self,
        comes: u64,
        movers: Movers,
        window: WindowId,
        node: NodeId,
        hop: Option<Box<HopRow>>,
        rows: Vec<RealmSnap>,
    ) {
        let bad = self.line == Line::Bad;
        let parts = 1 + u32::from((self.roll(4) == 0) & bad);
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
                hop: hop.clone(),
                rows: own.copied().collect(),
            };
            let message = wire(node, MsgClass::RealmSnapshot, &message);
            let (fate, wait) = (self.roll(12), 1 + self.roll(3));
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
        self.hear(&sent);
        sent
    }
}
