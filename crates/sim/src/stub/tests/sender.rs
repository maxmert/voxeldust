//! ★ WHAT A GATEWAY HEARS OF A REALM (F8-17b, rule (n); ruling PH83; the step 1 plan's §3.128): G-SENDER.
//!
//! A realm says its words once to each gateway, and to each window of lookers whom they have in range, where they are and that the opening
//! ended. A small reader stands in the place of each gateway: it knows nothing but the messages, and it reads them in the order in which they come. The
//! star systems are the random ones of `range_spec`, in which ships come and go, fly, rest and dock, players walk about, and windows open and close; on top
//! of that the children speak of themselves, the charters of some are written anew, the stations are carried and turned by their ground and leave the realm for a
//! while, and the realm's own look changes.
//!
//! What must hold behind each tick, for each window of lookers whose opening ended:
//! - the level of the tick holds every child that moves and that some window of that gateway names, where it is, and nobody else (stage S5: but for the ones that
//!   settle, and for a gateway that came with a list of its own: see below);
//! - each child of the window's list that stands still has its row, and the row is true;
//! - the realm's own look, the charter of each child of the list and the newest word that the realm holds of it are known, and are true;
//! - where the lookers are in a child that has a place, this tick says where.
//!
//! And of the messages: no word is about a child that no window of that gateway names; no word comes twice without a cause; and the opening of a window
//! ends in the tick in which its list is there and the realm speaks to everybody of that gateway, once.
//!
//! ★ EACH WORD OF A LIST IS SAID ONCE (stage S4t). The reader holds the lists of [`super::held_lists`]: whom the lookers of a window have in range, and who stands
//! still of all whom its gateway hears of. Behind each tick each of them is the realm's own list. A whole list comes where the plain rule says so ([`WholeDue`]), and
//! nowhere else: at an open with no list, and where the reader says a number that the list had not in the last life of a window. One of five keep-alives says a wrong
//! one: none, a number that never was, or the one before the last change. And now and then the realm had let go of a window, and the reader opens it anew with its
//! list. Then it keeps what it held until the next whole list.
//!
//! ★ WHO SETTLES (stage S5). A child that was in the last level and stands now stays in the levels until the reader says a number that the list had behind the word with the
//! child's row. The reader's own plain rule says who that is. And a gateway one of whose windows of lookers came with a list, and said no number since that the realm
//! knows, has everybody in its levels who moves.
//!
//! **Example.** Bob's freighter comes into Ann's range. In that tick Ann's gateway hears "the freighter is in range", then what the freighter says of itself.
//! Ann's friend at the same gateway had the freighter in range before: then the gateway hears the first word alone, because it holds the second one.

use super::held_lists::{HeldList, WholeDue};
use super::range_spec::{Skies, Told, WIDE_M, a_place};
use super::*;
use crate::stub::authored::MovingChildren;
use crate::stub::is_still_as_told;
use crate::stub::ranges::{Lookers, Ranges};
use crate::stub::window::ChildCharters;
use bevy_ecs::schedule::Schedule;
use vd_core::geometry::AoiConfig;
use vd_core::glam::DQuat;
use vd_wire::held::{ListDigest, ListEntry};
use vd_wire::session_flow::HopRow;

/// The gateways of the random star systems ([`Skies`]).
const GATEWAYS: [NodeId; 3] = [NodeId(20_000), NodeId(20_001), NodeId(20_002)];

/// The windows of lookers of all gateways, with what each of them was told and holds.
type Windows = BTreeMap<(NodeId, WindowId), Told>;

/// What was said on the window for everybody, since it opened.
#[derive(Debug)]
struct ToAll {
    window: WindowId,
    /// The rows of this tick's level, and how many of its parts came of how many.
    level: Vec<RealmSnap>,
    parts: (u32, u32),
    /// Who stands still, by the words; when the realm owes the whole list; and whether the reader holds nobody whom the realm does not know of.
    still: HeldList,
    due: WholeDue,
    is_exact: bool,
    /// Who moved in the last level. Who moved while the last word about its row was not proven, with the tick of that word; and whose row went while it stood, with
    /// the tick of that. And how each child stood behind the tick before.
    moved: BTreeSet<RealmId>,
    unproven: BTreeMap<RealmId, Option<u64>>,
    gone: BTreeMap<RealmId, u64>,
    stood: BTreeMap<RealmId, ListEntry>,
    look: Option<BodyStmt>,
    charters: BTreeMap<RealmId, Vec<u8>>,
    words: BTreeMap<RealmId, Vec<u8>>,
    /// It opened in this tick, or the gateway said it again in this tick. And how many whole lists began in this tick.
    is_new: bool,
    is_said_again: bool,
    began: u64,
}

impl ToAll {
    fn opened(window: WindowId, (now, life): (TickId, u64)) -> ToAll {
        ToAll {
            window,
            level: Vec::new(),
            parts: (0, 0),
            still: HeldList::of(WindowScope::Occupants),
            due: WholeDue::opened(None, now, life),
            is_exact: true,
            moved: BTreeSet::new(),
            unproven: BTreeMap::new(),
            gone: BTreeMap::new(),
            stood: BTreeMap::new(),
            look: None,
            charters: BTreeMap::new(),
            words: BTreeMap::new(),
            is_new: true,
            is_said_again: false,
            began: 0,
        }
    }

    /// The next tick begins.
    fn goes_on(&mut self) {
        (self.is_new, self.is_said_again, self.began) = (false, false, 0);
        (self.level, self.parts) = (Vec::new(), (0, 0));
    }

    /// The gateway says the window again with this number, in the tick `now`. `is_new`: the realm had let go of it.
    fn is_kept(&mut self, says: Option<u64>, is_new: bool, (now, life): (TickId, u64)) {
        if is_new {
            self.due = WholeDue::opened(says, now, life);
            (self.is_new, self.is_exact) = (true, false);
            self.moved.clear();
            self.unproven.clear();
            self.gone.clear();
            self.stood.clear();
        } else {
            self.due.hears(says, now);
            // Each word that the gateway's list has was said before that list got another number.
            let until = self.due.had_until(says, now).unwrap_or(0);
            self.unproven
                .retain(|_, said| said.is_none_or(|said| said >= until));
            self.gone.retain(|_, said| *said >= until);
        }
        self.is_said_again = true;
    }

    /// Whom the level of the tick `now` has to name: who `moves` and is heard of; and whoever moved while the gateway can hold another word about its row than the
    /// last one: it flew off from its row, or it moved in the last level and stands now.
    fn level_of(
        &mut self,
        (moves, now): (&BTreeSet<RealmId>, TickId),
        is_heard_of: impl Fn(&RealmId) -> bool,
        is_here: impl Fn(&RealmId) -> bool,
    ) -> BTreeSet<RealmId> {
        let heard: BTreeSet<RealmId> = moves.iter().copied().filter(&is_heard_of).collect();
        for child in moves {
            let goes = self.stood.contains_key(child).then_some(now.0);
            let said = self.gone.remove(child).max(goes);
            self.unproven.extend(said.map(|said| (*child, Some(said))));
        }
        let moved = std::mem::replace(&mut self.moved, heard.clone());
        for child in moved.difference(moves) {
            self.unproven.entry(*child).or_default();
        }
        // (One that stands and has no word: its row comes with this tick, or this computer does not know whom the gateway's list names.)
        self.unproven.retain(|child, said| {
            let waits = !moves.contains(child) & is_heard_of(child) & is_here(child);
            said.is_some() | waits
        });
        let unproven = self.unproven.keys().copied();
        &heard | &unproven.filter(is_here).collect()
    }

    /// Whom the realm says to stand still, and how, behind the tick `now`.
    fn stand_so(&mut self, still: &BTreeMap<RealmId, ListEntry>, now: TickId) {
        let children: BTreeSet<RealmId> = self.stood.keys().chain(still.keys()).copied().collect();
        for child in children {
            if self.stood.get(&child) == still.get(&child) {
                continue;
            }
            if let Some(said) = self.unproven.get_mut(&child) {
                *said = Some(now.0);
            } else if !still.contains_key(&child) {
                self.gone.insert(child, now.0);
            }
        }
        self.stood = still.clone();
    }
}

/// What came in one tick on a window of lookers.
#[derive(Debug, Default)]
struct Round {
    /// How many words about its list, and how many whole lists that began.
    words: u64,
    began: u64,
    /// Where the lookers' realm is.
    hop: Option<HopRow>,
}

/// One gateway, by the messages alone. (Its lists of who is in range stand in [`Windows`].)
#[derive(Debug, Default)]
struct Hears {
    to_all: Option<ToAll>,
    rounds: BTreeMap<WindowId, Round>,
    /// Whom the realm's lists for its windows named behind the tick before.
    named_before: BTreeSet<RealmId>,
}

/// Whom the windows of `gateway` name, by what the reader holds.
fn named_by(windows: &Windows, gateway: NodeId) -> BTreeSet<RealmId> {
    let own = windows.iter().filter(|((of, _), _)| *of == gateway);
    let named = own.flat_map(|(_, told)| told.held.names().into_iter().chain([told.inside]));
    named.collect()
}

impl Hears {
    /// One message for `gateway`, in its order. `spoke`: the children that spoke in this tick.
    fn hear(
        &mut self,
        (gateway, word): (NodeId, ShardToGateway),
        windows: &mut Windows,
        spoke: &BTreeSet<RealmId>,
        counts: &mut Counts,
    ) {
        let named = named_by(windows, gateway);
        let is_new_here = |child: RealmId| !self.named_before.contains(&child);
        match word {
            ShardToGateway::WindowFramePart {
                window,
                part,
                parts,
                hop,
                rows,
                ..
            } => {
                if let Some(round) = self.rounds.get_mut(&window) {
                    let hop = hop.expect("a level round a child names the child");
                    assert_eq!((part, parts, rows.len()), (0, 1, 0), "the hop alone");
                    assert_eq!(hop.child, windows[&(gateway, window)].inside);
                    round.hop = Some(*hop);
                    counts.hops += 1;
                } else {
                    let to_all = self.to_all.as_mut().expect("an open window");
                    assert_eq!((window, hop), (to_all.window, None));
                    assert_eq!(part, to_all.parts.0, "each part once, in its order");
                    to_all.parts = (part + 1, parts);
                    to_all.level.extend(rows);
                    counts.levels += 1;
                }
            }
            ShardToGateway::WindowMembership {
                window,
                added,
                removed,
            } => {
                let begins = u64::from(added.is_empty() & removed.is_empty());
                if let Some(round) = self.rounds.get_mut(&window) {
                    let told = windows.get_mut(&(gateway, window)).expect("it is open");
                    let may_repeat = told.held.is_coming() | !told.is_exact;
                    let is_news = told.held.hear_names(&added, &removed);
                    assert!(is_news | may_repeat, "+{added:?} -{removed:?}: twice");
                    round.words += 1;
                    round.began += begins;
                    counts.lists += 1;
                } else {
                    let to_all = self.to_all.as_mut().expect("an open window");
                    assert_eq!(window, to_all.window);
                    let is_news = to_all.still.hear_names(&added, &removed);
                    assert!(is_news, "-{removed:?}: the gateway holds no such row");
                    to_all.began += begins;
                    counts.gone += 1 - begins;
                }
            }
            ShardToGateway::WindowBody {
                window,
                subject,
                stmt,
                ..
            } => {
                let is_new_here = is_new_here(subject);
                let to_all = self.to_all.as_mut().expect("an open window");
                assert_eq!(window, to_all.window);
                let may_repeat = to_all.is_new | to_all.is_said_again;
                match stmt {
                    BodyStmt::Charter { bag } => {
                        assert!(named.contains(&subject), "{subject:?} is not named");
                        let held = to_all.charters.insert(subject, bag.clone());
                        assert!(may_repeat | is_new_here | (held != Some(bag)), "twice");
                        counts.charters += 1;
                    }
                    look => {
                        assert_eq!(subject, OWN_REALM, "a realm draws itself");
                        assert!(may_repeat | (to_all.look.as_ref() != Some(&look)), "twice");
                        to_all.look = Some(look);
                        counts.looks += 1;
                    }
                }
            }
            ShardToGateway::WindowRelayed {
                window,
                child,
                statements,
                ..
            } => {
                assert!(named.contains(&child), "{child:?} is not named");
                let is_new_here = is_new_here(child);
                let to_all = self.to_all.as_mut().expect("an open window");
                assert_eq!(window, to_all.window);
                // (★ The gateway says a window again, and asks for no word of a child by it.)
                assert!(
                    to_all.is_new | is_new_here | spoke.contains(&child),
                    "{child:?} said nothing, and the gateway holds its word"
                );
                to_all.words.insert(child, statements);
                counts.words += 1;
            }
            ShardToGateway::WindowStaticRows { window, rows, .. } => {
                if self.rounds.contains_key(&window) {
                    assert_eq!(rows, vec![], "the end of a list of lookers names nobody");
                    let told = windows.get_mut(&(gateway, window)).expect("it is open");
                    assert!(told.held.is_coming(), "an end behind its beginning, once");
                    told.held.hear_rows(&rows);
                    counts.ends += 1;
                } else {
                    let to_all = self.to_all.as_mut().expect("an open window");
                    assert_eq!(window, to_all.window);
                    assert!(rows.iter().all(|row| named.contains(&row.realm)));
                    let was_coming = to_all.still.is_coming();
                    let (is_the_end, is_news) = to_all.still.hear_rows(&rows);
                    assert!(is_news | was_coming | !to_all.is_exact, "a row twice");
                    assert!(was_coming | !is_the_end, "an end with no beginning");
                    counts.still += u64::from(!rows.is_empty());
                }
            }
            other => panic!("no word of the window lane: {other:?}"),
        }
    }
}

/// How many messages of each kind came, how many children were read in a list whose opening ended, how many whole lists were said again, how many rows of a level
/// were about one that settles, how many about one that moves and that no window of the gateway names, and how many levels went to a gateway that came with a list.
#[derive(Debug, Default)]
struct Counts {
    levels: u64,
    hops: u64,
    lists: u64,
    looks: u64,
    charters: u64,
    words: u64,
    still: u64,
    gone: u64,
    ends: u64,
    read: u64,
    lists_again: u64,
    settling: u64,
    unnamed: u64,
    strangers: u64,
}

/// A random star system, its gateways, and what the realm holds beside the places.
struct Story {
    skies: Skies,
    hears: BTreeMap<NodeId, Hears>,
    /// The number of the last window for everybody.
    last: u64,
    /// The stations that left the realm for a while.
    away: BTreeMap<RealmId, RealmRegion>,
    says: Schedule,
    counts: Counts,
}

impl Story {
    fn new(mut skies: Skies) -> Story {
        let mut says = Schedule::default();
        says.add_systems(crate::stub::register::a_realm_speaks());
        // Each station has a charter. (The bytes of one: nobody here opens it.)
        let charters = (0..8).map(|n| (RealmId::Station(n), vec![1, n as u8]));
        let mut held = skies.rig.world.resource_mut::<ChildCharters>();
        held.0.extend(charters);
        // Half of the stations are seen from all over the star system, so that somebody hears what they do.
        let seen = AoiConfig::for_velocity_safe(4.0 * WIDE_M, 1.0, 2.0, 0.0, 0.05, 3, 0.0);
        let seen = seen.expect("a live band");
        let mut regions = skies.rig.world.resource_mut::<RealmRegions>();
        for station in [1, 3, 5, 7].map(RealmId::Station) {
            let region = regions.region_of(station).copied();
            let region = region.expect("one of the eight stations");
            regions.adopt_child(RealmRegion {
                aoi: seen,
                ..region
            });
        }
        Story {
            skies,
            hears: GATEWAYS.map(|gateway| (gateway, Hears::default())).into(),
            last: 1_000_000,
            away: BTreeMap::new(),
            says,
            counts: Counts::default(),
        }
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.skies.dice.range_u64(0, n) == 0
    }

    /// The local tick, and the life of a window.
    fn now_and_life(&self) -> (TickId, u64) {
        let world = &self.skies.rig.world;
        let life = window_life_ticks(world.resource::<StubConfig>());
        (world.resource::<ClockSample>().local_tick, life)
    }

    /// The windows for everybody open, close and are said again. A gateway that says one again says the number of the list that it holds, or in
    /// one case of five a wrong one. In one case of sixteen the realm had let go of the window.
    fn everybodys_windows_do(&mut self) {
        let t = self.skies.t;
        let clock = self.now_and_life();
        for gateway in GATEWAYS {
            let (opens, closes) = (self.one_in(12), self.one_in(60));
            let (is_said_again, is_astray) = (self.one_in(10), self.one_in(5));
            let mut windows = self.skies.rig.world.resource_mut::<OpenWindows>();
            let hears = self.hears.get_mut(&gateway).expect("one of three");
            let is_open = hears.to_all.is_some();
            if let Some(held) = hears.to_all.as_mut().filter(|_| closes) {
                assert!(windows.close((gateway, held.window)));
                hears.to_all = None;
            } else if let Some(held) = hears.to_all.as_mut().filter(|_| is_said_again) {
                let number = held.still.number();
                let wrong = [None, number.map(|number| number ^ 1), held.due.older()];
                let says = if is_astray {
                    wrong[(t % 3) as usize]
                } else {
                    number
                };
                let place = (gateway, held.window);
                let is_let_go = ((t + gateway.0) % 16 == 5) && windows.close(place);
                let is_new = windows.open(place, WindowScope::Occupants, says, clock);
                assert_eq!(is_new, is_let_go);
                held.is_kept(says, is_new, clock);
            }
            if opens & !is_open {
                self.last += 1;
                let window = WindowId(self.last);
                assert!(windows.open((gateway, window), WindowScope::Occupants, None, clock));
                hears.to_all = Some(ToAll::opened(window, clock));
            }
        }
    }

    /// The stations are lifted and turned by their ground, and now and then one of them leaves the realm and comes back.
    fn stations_do(&mut self) {
        let dice = &mut self.skies.dice;
        let station = RealmId::Station(dice.range_u64(0, 8));
        let (lift, facing) = (a_place(dice, 900.0), a_place(dice, 1.0));
        let does = dice.range_u64(0, 12);
        let mut regions = self.skies.rig.world.resource_mut::<RealmRegions>();
        let here = regions.region_of(station).copied();
        match (does, here) {
            (0 | 1, Some(_)) => regions.set_lift(station, lift),
            (2 | 3, Some(_)) => regions.set_facing(station, DQuat::from_scaled_axis(facing)),
            (4, Some(region)) => {
                regions.release_child(station);
                self.away.insert(station, region);
            }
            (5..=8, None) => {
                let region = self.away.remove(&station).expect("it left");
                regions.adopt_child(region);
            }
            _ => {}
        }
    }

    /// Some children say something of themselves, a charter is written anew in each second tick, and the realm looks otherwise. The children that spoke.
    fn children_speak(&mut self) -> BTreeSet<RealmId> {
        let t = self.skies.t;
        let now = self.skies.rig.world.resource::<ClockSample>().local_tick;
        let regions = self.skies.rig.world.resource::<RealmRegions>();
        let here: Vec<RealmId> = regions
            .direct_children(OWN_REALM)
            .map(|r| r.realm)
            .collect();
        // (Each fourth station never speaks: it sleeps.)
        let sleeps = |child: &RealmId| matches!(child, RealmId::Station(n) if n % 4 == 0);
        let mut spoke = BTreeSet::new();
        for child in here.iter().copied().filter(|child| !sleeps(child)) {
            if self.one_in(8) {
                let mut held = self.skies.rig.world.resource_mut::<RelayHeld>();
                let word = RelayHeldEntry {
                    seen: now,
                    fence: Fence(1),
                    own: format!("{child:?} at {t}").into_bytes(),
                    interior: Vec::new(),
                };
                held.hear(child, word);
                spoke.insert(child);
            }
        }
        let child = here[self.skies.dice.range_u64(0, here.len() as u64) as usize];
        if t.is_multiple_of(2) {
            let mut charters = self.skies.rig.world.resource_mut::<ChildCharters>();
            charters.0.insert(child, t.to_le_bytes().to_vec());
        }
        if self.one_in(40) {
            let light = self.skies.dice.range_u64(1, 9) as f64;
            let mut luma = self.skies.rig.world.resource_mut::<ChildLuma>();
            luma.0.insert(OWN_REALM, (6, light));
        }
        spoke
    }

    /// One tick: the world goes on, the realm speaks, each gateway hears it.
    fn tick(&mut self) {
        self.skies.next_tick();
        self.skies.ships_do();
        self.skies.lookers_do();
        self.stations_do();
        self.everybodys_windows_do_in_a_new_tick();
        let spoke = self.children_speak();
        self.skies.stands();
        self.skies.the_messages_do();
        // (No window runs out here: a dead gateway's windows have a test of their own.)
        let (now, _) = self.now_and_life();
        let mut windows = self.skies.rig.world.resource_mut::<OpenWindows>();
        windows.stay(now);
        self.skies.rig.world.resource_mut::<OutboundBox>().0.clear();
        self.says.run(&mut self.skies.rig.world);
        for (to, _, bytes, _) in self.skies.rig.take_sent() {
            if let Some(hears) = self.hears.get_mut(&to) {
                let word = postcard::from_bytes::<ShardToGateway>(&bytes).expect("a word");
                let windows = &mut self.skies.spec.windows;
                hears.hear((to, word), windows, &spoke, &mut self.counts);
            }
        }
        self.lists_are_true();
        self.words_are_true();
        let world = &self.skies.rig.world;
        assert!(
            is_still_as_told(
                world.resource(),
                world.resource(),
                world.resource(),
                world.resource(),
                OWN_REALM
            ),
            "tick {}: a still child is told otherwise than it stands",
            self.skies.t
        );
    }

    /// Each gateway begins a new tick with the windows of lookers that stand open now, and the windows for everybody do what they do.
    fn everybodys_windows_do_in_a_new_tick(&mut self) {
        for (gateway, hears) in &mut self.hears {
            let windows = self.skies.spec.windows.keys();
            let own = windows.filter(|(of, _)| of == gateway);
            hears.rounds = own.map(|(_, w)| (*w, Round::default())).collect();
            hears.to_all.iter_mut().for_each(ToAll::goes_on);
        }
        self.everybodys_windows_do();
    }

    /// Each list of a window of lookers that a gateway holds is the realm's own, and a whole one came where it was due, and nowhere else.
    fn lists_are_true(&mut self) {
        let (now, _) = self.now_and_life();
        let ranges = self.skies.rig.world.resource::<Ranges>();
        for ((gateway, window), told) in &mut self.skies.spec.windows {
            let at = format!(
                "tick {}, {gateway:?}, {window:?} round {:?}",
                self.skies.t, told.inside
            );
            let hears = &self.hears[gateway];
            let round = &hears.rounds[window];
            let lookers = Lookers::of(told.inside, OWN_REALM, *gateway);
            let is_judged = ranges.news_for(lookers).is_some();
            let is_whole = is_judged && told.says(ranges.list_for(lookers), now);
            assert_eq!(round.began, u64::from(is_whole), "{at}: a whole list");
            assert!(is_judged | (round.words == 0), "{at}: nobody looked");
            let is_coming = told.held.is_coming();
            // (Its end waits for a window for everybody. Where the realm let go of the window meanwhile, no end comes: the gateway keeps whom it holds until the
            // next whole list.)
            let waits = hears.to_all.is_none() | !told.is_exact;
            assert!(!is_coming | waits, "{at}: it ends at once");
            let names = told.held.names();
            assert!(
                names.is_superset(&told.list),
                "{at}: {names:?}, {:?}",
                told.list
            );
            if told.is_exact & !is_coming {
                assert_eq!(names, told.list, "{at}");
            }
        }
    }

    /// What each gateway holds is what the realm knows.
    fn words_are_true(&mut self) {
        let t = self.skies.t;
        let (now, _) = self.now_and_life();
        let world = &self.skies.rig.world;
        let regions = world.resource::<RealmRegions>();
        let book = world.resource::<Placements>().0.head(OWN_REALM);
        let book = book.expect("the places of this tick");
        let moves = regions.moving_now(OWN_REALM, world.resource::<MovingChildren>());
        let moves: BTreeSet<RealmId> = moves.map(|child| child.realm).collect();
        let row = |child: &RealmId| regions.snap_for(OWN_REALM, book, *child);
        let is_here = |child: &RealmId| regions.direct_child(OWN_REALM, *child).is_some();
        let shape = regions.own_look(OWN_REALM).expect("the realm has a look");
        let luma = world.resource::<ChildLuma>().0.get(&OWN_REALM).copied();
        let bag = vd_core::look::self_look_bag(&shape, luma);
        let look = Some(BodyStmt::SelfLook { bag });
        let charters = &world.resource::<ChildCharters>().0;
        let held = world.resource::<RelayHeld>();
        for (gateway, hears) in &mut self.hears {
            let windows = self.skies.spec.windows.iter();
            let own: Vec<_> = windows.filter(|((of, _), _)| of == gateway).collect();
            let names = own
                .iter()
                .flat_map(|(_, told)| told.list.iter().chain([&told.inside]));
            let named: BTreeSet<RealmId> = names.copied().collect();
            if let Some(to_all) = &mut hears.to_all {
                let at = format!("tick {t}, {gateway:?}");
                assert_eq!(to_all.look, look, "{at}: the realm's look");
                assert_eq!(to_all.parts.0, to_all.parts.1, "each part of the level");
                let is_strange = own.iter().any(|(_, told)| told.due.is_a_stranger(now));
                let is_heard_of = |child: &RealmId| is_strange | named.contains(child);
                let names = to_all.level_of((&moves, now), is_heard_of, is_here);
                let settle = names.difference(&moves).count();
                let unnamed = names
                    .iter()
                    .filter(|child| moves.contains(*child) & !is_heard_of(child));
                self.counts.settling += settle as u64;
                self.counts.unnamed += unnamed.count() as u64;
                let names = names.iter();
                let stands = names.filter_map(|child| Some((*child, row(child)?.pose)));
                let stands: BTreeMap<RealmId, StampedPose> = stands.collect();
                let level = to_all.level.iter().map(|row| (row.realm, row.pose));
                assert_eq!(level.collect::<BTreeMap<_, _>>(), stands, "{at}");
                assert_eq!(to_all.level.len(), stands.len(), "nobody twice");
                self.counts.strangers += u64::from(is_strange);
                // Who stands still, of all whom this gateway hears of.
                let still = named.iter().filter(|child| !moves.contains(*child));
                let still = still
                    .filter_map(row)
                    .map(|row| (row.realm, ListEntry::row(&row)));
                let still: BTreeMap<RealmId, ListEntry> = still.collect();
                to_all.stand_so(&still, now);
                let number = still.values().copied().collect::<ListDigest>().number();
                let is_whole = to_all.due.says(number, now);
                assert_eq!(to_all.began, u64::from(is_whole), "{at}: a whole list");
                assert!(!to_all.still.is_coming(), "{at}: it ends at once");
                to_all.is_exact |= is_whole;
                let rows = to_all.still.rows().into_iter();
                let rows = rows.map(|(child, row)| (child, ListEntry::row(&row)));
                let rows: BTreeMap<RealmId, ListEntry> = rows.collect();
                let is_there = |(child, row): (&RealmId, &ListEntry)| rows.get(child) == Some(row);
                assert!(still.iter().all(is_there), "{at}: {still:?} of {rows:?}");
                if to_all.is_exact {
                    assert_eq!(rows, still, "{at}");
                }
            }
            for ((_, window), told) in own {
                let at = format!("tick {t}, {gateway:?}, {window:?} round {:?}", told.inside);
                let place = regions.direct_child(OWN_REALM, told.inside);
                let place = place.and_then(|region| book.of(region.frame));
                let hop = hears.rounds[window].hop.as_ref().map(|hop| hop.placement);
                assert_eq!(hop, place, "{at}: where the lookers are");
                let is_ended = told.held.wholes > 0;
                let Some(to_all) = hears.to_all.as_ref().filter(|_| is_ended) else {
                    continue;
                };
                for child in &told.list {
                    let charter = to_all.charters.get(child);
                    let stated = charters.get(child);
                    assert!(stated.is_none() | (charter == stated), "{at}: {child:?}");
                    let said = held.word_of(*child).map(|word| &word.own);
                    let heard = to_all.words.get(child);
                    assert!(said.is_none() | (heard == said), "{at}: {child:?}");
                    self.counts.read += 1;
                }
            }
            hears.named_before = named;
        }
    }
}

/// The random star systems of `seeds`, each one as `makes` makes it, for `ticks` ticks.
fn tells_the_truth(
    seeds: std::ops::Range<u64>,
    ticks: u64,
    makes: impl Fn(u64) -> Skies,
) -> Counts {
    let mut all = Counts::default();
    for seed in seeds {
        let mut story = Story::new(makes(seed));
        std::mem::swap(&mut story.counts, &mut all);
        for _ in 0..ticks {
            story.tick();
            story.skies.is_sound();
        }
        let windows = story.skies.rig.world.resource::<OpenWindows>();
        story.counts.lists_again += windows.put_right().lists_again;
        std::mem::swap(&mut story.counts, &mut all);
    }
    all
}

/// ★ G-SENDER (the module's head), on two shard kinds (HR4). (The stories hold what they are for: hundreds of messages of each kind, and whole lists that are said
/// again. ★ The stories last 250 ticks since stage S4t, because a whole list is said again a window's life behind the last one at the earliest.)
#[test]
fn g_sender_a_gateway_holds_what_its_lookers_need_and_hears_each_word_once() {
    twelve_stories(system_kind());
}

/// The same at a planet's shard.
#[test]
fn g_sender_a_gateway_hears_each_word_once_from_a_planet_too() {
    twelve_stories(planet_kind());
}

fn twelve_stories(kind: NodeKind) {
    let counts = tells_the_truth(0..12, 250, |seed| Skies::new(seed, kind));
    println!("[G-SENDER] {counts:?}");
    let Counts {
        levels,
        hops,
        lists,
        looks,
        charters,
        words,
        still,
        gone,
        ends,
        read,
        lists_again,
        settling,
        unnamed,
        strangers,
    } = counts;
    let each = [
        levels, hops, lists, looks, charters, words, still, gone, ends, read, settling, strangers,
    ];
    assert!(each.iter().all(|n| *n > 100), "{each:?}");
    assert!(
        unnamed >= 10,
        "{unnamed} rows of ships that nobody has in range"
    );
    assert!(lists_again >= 10, "{lists_again} whole lists again");
}

/// ★ G-SENDER 2: the same in crowded star systems, where a level goes out in many parts.
#[test]
fn g_sender_2_in_a_crowded_star_system_too() {
    for kind in [system_kind(), planet_kind()] {
        let counts = tells_the_truth(0..2, 120, |seed| Skies::crowded(seed, kind));
        println!("[G-SENDER 2] {counts:?}");
        assert!(counts.read > 1_000, "{counts:?}");
    }
}

/// The same over many more star systems, by hand and in a release build: `VD_SEEDS=<first>-<last>`, each tenth one crowded.
#[test]
#[ignore = "a wide run: thousands of star systems, in a release build"]
fn g_sender_wide() {
    let seeds = std::env::var("VD_SEEDS").unwrap_or("100-1099".to_owned());
    let (first, last) = seeds.split_once('-').expect("two numbers");
    let [first, last] = [first, last].map(|n| n.parse::<u64>().expect("a number"));
    let half = first.midpoint(last + 1);
    let one = |seed: u64, kind: NodeKind| match seed % 10 {
        0 => Skies::crowded(seed, kind),
        _ => Skies::new(seed, kind),
    };
    let first = tells_the_truth(first..half, 400, |seed| one(seed, system_kind()));
    let second = tells_the_truth(half..last + 1, 400, |seed| one(seed, planet_kind()));
    println!("{first:?}\n{second:?}");
}
