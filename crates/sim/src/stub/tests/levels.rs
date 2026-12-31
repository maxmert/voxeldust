//! ★ WHO IS IN A LEVEL (F8-17b, stage S5, rules (n) and (o); ruling PH83; the step 1 plan's §3.128), at the shard: G-STANDS-ONCE, G-SETTLES, G-LEVEL-IN-RANGE,
//! G-OPENS-WHOLE and G-STRANGER 1 to 3.
//!
//! A realm says at each tick, on the lane that can lose a word, where the ships are that move and that somebody of the gateway has in range. A ship that stands it says
//! once, on the lane that loses nothing. The two lanes have different speeds, so a ship that comes to rest is in the levels until the gateway says that it holds the
//! ship's row. The gateway of these tests is the plain reader of [`super::held_lists`], at the other end of a slow line. Each prediction was written before its run.
//!
//! **Example.** Ann's freighter lands beside Bob, and the line to Bob's gateway is a second behind with the words about who stands. For that second the levels go on to
//! say where the freighter is. Before, it was in no word for a second, and gone from Bob's picture.

use super::held_lists::{BEAT, HeldLists, LIFE, a_realm, has_children, seen_from_a_kilometre};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::ranges::Ranges;
use std::collections::VecDeque;
use std::ops::Range;
use vd_wire::held::ListEntry;
use vd_wire::session_flow::{RelayedStatement, open_relay_statements};

/// The gateway of the second player.
const BOBS: NodeId = NodeId(21);
/// The computer of the realm round this one.
const UP: NodeId = NodeId(40);
/// The windows of each gateway here: for everybody, and for its players in this realm.
const WINDOWS: [u64; 2] = [1, 2];

type Sent = (NodeId, MsgClass, Vec<u8>);

fn ship(n: u32) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 7, n))
}

/// The number of a ship.
fn number(realm: RealmId) -> u32 {
    let ships = (1..100).find(|n| ship(*n) == realm);
    ships.expect("a ship of this realm")
}

/// A realm in which ships fly and stand, its players, and their gateways at the other end of a line.
struct Port {
    rig: Rig,
    own: RealmId,
    frame: FrameRef,
    /// Each player here, with the gateway.
    players: Vec<NodeId>,
    held: HeldLists,
    /// For how many ticks a word is on its way that is not lost, down to the gateways and up to the realm; and the words on their way, each with the tick in
    /// which it comes. (The levels come at once.)
    late: u64,
    down: VecDeque<(u64, Sent)>,
    up: VecDeque<(u64, Inbound)>,
    /// What the realm says in these ticks about its lists is lost.
    cut: Range<u64>,
    /// The levels of the last tick, by gateway.
    levels: BTreeMap<NodeId, BTreeMap<RealmId, RealmSnap>>,
}

/// The first of the words on their way that comes in the tick `t` or before.
fn next_of<T>(line: &mut VecDeque<(u64, T)>, t: u64) -> Option<T> {
    let is_here = line.front().is_some_and(|(at, _)| *at <= t);
    let next = is_here.then(|| line.pop_front()).flatten();
    next.map(|(_, word)| word)
}

impl Port {
    /// The ships 1, 2, … stand at `places`, metres.
    fn new(is_planet: bool, places: &[f64], late: u64) -> Port {
        let (mut rig, own, frame) = a_realm(is_planet);
        let ships = places.iter().zip(1..).map(|(x_m, n)| {
            let half = DVec3::splat(20.0);
            let region = region_box(ship(n), Some(own), DVec3::X * *x_m, half);
            seen_from_a_kilometre(region)
        });
        let ships: Vec<RealmRegion> = ships.collect();
        let names: Vec<RealmId> = ships.iter().map(|ship| ship.realm).collect();
        has_children(&mut rig, (own, frame), ships);
        for (name, x_m) in names.into_iter().zip(places) {
            let mut leases = rig.world.resource_mut::<ExteriorAuthority>();
            leases.0.insert(name, Fence(1));
            let place = LatticePos::from_metres(DVec3::X * *x_m, Tier::Fine);
            let stands =
                AuthoredMotion::new(place, DVec3::ZERO, DQuat::IDENTITY, DVec3::ZERO, Tier::Fine);
            let mut book = rig.world.resource_mut::<MovingChildren>();
            book.adopt(name, stands, UniverseTick(100));
            book.integrator_mut().rest(name);
        }
        Port {
            rig,
            own,
            frame,
            players: Vec::new(),
            held: HeldLists::default(),
            late,
            down: VecDeque::new(),
            up: VecDeque::new(),
            cut: 0..0,
            levels: BTreeMap::new(),
        }
    }

    /// A player of `gateway` comes in at `x_m`.
    fn comes(&mut self, gateway: NodeId, x_m: f64) {
        self.players.push(gateway);
        let n = self.players.len() as u32;
        let session = SessionId(u128::from(n));
        insert_owned_dot_framed(
            &mut self.rig,
            session,
            player(n),
            self.frame,
            DVec3::X * x_m,
        );
        let mut dots = self.rig.world.resource_mut::<Dots>();
        dots.0.get_mut(&session).expect("it is here").gateway = gateway;
    }

    /// The player `n` is at `x_m` from now on.
    fn jumps(&mut self, n: u32, x_m: f64) {
        let mut dots = self.rig.world.resource_mut::<Dots>();
        let dot = dots.0.get_mut(&SessionId(u128::from(n)));
        let dot = dot.expect("it is here");
        let at = LatticePos::from_metres(DVec3::X * x_m, Tier::Fine);
        (dot.pose.pos, dot.prev_offset) = (at, at);
    }

    /// The ship `n` flies on by `vel`, metres a second, from where it is; with none it comes to rest there.
    fn flies(&mut self, n: u32, vel: DVec3) {
        let at = self.rig.world.resource::<ClockSample>().universe_tick;
        let mut book = self.rig.world.resource_mut::<MovingChildren>();
        let motion = book.written_motion(ship(n)).expect("it is here");
        assert!(book.release(ship(n)));
        book.adopt(ship(n), motion.with_velocity(vel), at);
        if vel == DVec3::ZERO {
            book.integrator_mut().rest(ship(n));
        }
    }

    /// Each gateway says its two windows, where it is time for that.
    fn keep_alive(&mut self, t: u64) {
        if (t != 1) & !t.is_multiple_of(BEAT) {
            return;
        }
        let gateways: BTreeSet<NodeId> =
            [GATEWAY].into_iter().chain(self.players.clone()).collect();
        for gateway in gateways {
            let scopes = [WindowScope::Occupants, WindowScope::Child(self.own)];
            for (window, scope) in WINDOWS.into_iter().zip(scopes) {
                let word = self.held.says(gateway, window, scope);
                self.up.push_back((t + self.late, word));
            }
        }
    }

    /// One tick: the gateways say their windows, the realm speaks, and the gateways hear what comes. What the realm said.
    fn tick(&mut self, t: u64) -> Vec<Sent> {
        self.keep_alive(t);
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        (clock.local_tick, clock.universe_tick) = (TickId(t), UniverseTick(100 + t));
        let inbound = std::iter::from_fn(|| next_of(&mut self.up, t)).collect();
        let sent = self.rig.tick(inbound);
        self.levels.clear();
        for (to, window, at, hop, rows) in window_frames(&sent) {
            assert_eq!((window, at), (WindowId(WINDOWS[0]), UniverseTick(100 + t)));
            assert_eq!(hop, None, "nobody tells the players of a realm where it is");
            let level = self.levels.entry(to).or_default();
            level.extend(rows.into_iter().map(|row| (row.realm, row)));
        }
        let is_heard = !self.cut.contains(&t);
        let words = sent.iter().filter(|_| is_heard).cloned();
        self.down.extend(words.map(|word| (t + self.late, word)));
        while let Some((to, _, bytes)) = next_of(&mut self.down, t) {
            self.held.hear(to, &bytes);
        }
        sent
    }

    /// Whom the last level names to `gateway`.
    fn level(&self, gateway: NodeId) -> Vec<u32> {
        let level = self.levels[&gateway].keys();
        level.map(|realm| number(*realm)).collect()
    }

    /// Where `gateway` has the ship `n` now: by the last level where that names it, else by the row that it holds.
    fn shown(&self, gateway: NodeId, n: u32) -> Option<ListEntry> {
        let row = self.levels[&gateway].get(&ship(n)).copied();
        let still = || self.held.list(gateway, WINDOWS[0]).rows();
        let row = row.or_else(|| still().get(&ship(n)).copied());
        row.as_ref().map(ListEntry::row)
    }

    /// Where the ship `n` is by the realm's own book of the last tick.
    fn is_at(&self, n: u32) -> Option<ListEntry> {
        let world = &self.rig.world;
        let book = world.resource::<Placements>().0.head(self.own);
        let book = book.expect("the places of this tick");
        let regions = world.resource::<RealmRegions>();
        let row = regions.snap_for(self.own, book, ship(n));
        row.as_ref().map(ListEntry::row)
    }

    /// The ships of the last level for `gateway` that move no more.
    fn stand_in_the_level(&self, gateway: NodeId) -> u64 {
        let book = self.rig.world.resource::<MovingChildren>();
        let named = self.levels[&gateway].keys();
        named.filter(|child| !book.moves(**child)).count() as u64
    }

    /// Whether the player has the ship `n` in range.
    fn has_in_range(&self, player: u32, n: u32) -> bool {
        let ranges = self.rig.world.resource::<Ranges>();
        let looker = ObserverId::Dot(SessionId(u128::from(player)));
        ranges.list_of(looker).contains(&ship(n))
    }

    /// The ships that move now and that a player of `gateway` has in range.
    fn moves_in_range(&self, gateway: NodeId) -> Vec<u32> {
        let world = &self.rig.world;
        let (ranges, book) = (
            world.resource::<Ranges>(),
            world.resource::<MovingChildren>(),
        );
        let here = self.players.iter().zip(1..);
        let here = here.filter(|(of, _)| **of == gateway);
        let named = here.flat_map(|(_, n)| ranges.list_of(ObserverId::Dot(SessionId(n))));
        let named: BTreeSet<RealmId> = named.filter(|child| book.moves(*child)).collect();
        named.into_iter().map(number).collect()
    }
}

/// One line of a story: from the tick `0` on it was so.
type Since<T> = Vec<(u64, T)>;

/// `now` is so in the tick `t`: it is a line of the story where it is another one than before.
fn note<T: PartialEq>(story: &mut Since<T>, t: u64, now: T) {
    let is_another = story.last().is_none_or(|(_, last)| *last != now);
    story.extend(is_another.then_some((t, now)));
}

/// Who stands still since now, and who does no more, by the words of one tick for everybody of `gateway`.
fn stands_and_goes(sent: &[Sent], gateway: NodeId) -> [Vec<u32>; 2] {
    let everybodys = WindowId(WINDOWS[0]);
    let rows = window_static_rows(sent).into_iter();
    let rows = rows.filter(|(to, window, _)| (*to, *window) == (gateway, everybodys));
    let rows = rows.flat_map(|(_, _, rows)| rows.into_iter().map(|row| number(row.realm)));
    let gone = window_memberships(sent).into_iter();
    let gone = gone.filter(|(to, window, ..)| (*to, *window) == (gateway, everybodys));
    let gone = gone.flat_map(|(_, _, _, gone)| gone.into_iter().map(number));
    [rows.collect(), gone.collect()]
}

/// What the realm tells the realm round it in one tick of the ships that are here: where each one is. None where it tells nothing.
fn told_up(sent: &[Sent]) -> Option<BTreeMap<RealmId, ListEntry>> {
    let (_, relay) = window_relays(sent).pop()?;
    let words = open_relay_statements(&relay.own).expect("a sealed batch opens");
    let rows = words.into_iter().filter_map(|word| match word {
        RelayedStatement::Level { rows, .. } => Some(rows),
        _ => None,
    });
    let rows = rows.flatten();
    Some(rows.map(|row| (row.realm, ListEntry::row(&row))).collect())
}

/// ★ G-HANGAR (stage S5; FOUND by a control that no gate caught; written before its run), on two shard kinds (HR4). Two ships are parked in the realm, and a third one flies
/// there. A player has the first ship alone in range, or nobody is in the realm at all. Each time the realm tells the realm round it at each tick where all three are.
///
/// PREDICTED: PASSES. Without the ships that rest in that word it FAILS.
///
/// **Example.** A shuttle is parked in the hangar of a freighter. Its pilot, the last one aboard, walks out of the freighter's door, and sees the shuttle in the hangar
/// behind them.
#[test]
fn g_hangar_the_realm_round_this_one_hears_of_the_ships_that_stand_here() {
    for (is_planet, has_a_player) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut port = Port::new(is_planet, &[200.0, 5_000.0, 7_000.0], 0);
        port.rig.world.insert_resource(ParentRealmNode(Some(UP)));
        if has_a_player {
            port.comes(GATEWAY, 100.0);
        }
        port.flies(3, DVec3::Y * 40.0);
        for t in 1..=2 * BEAT {
            let sent = port.tick(t);
            let are = (1..=3).map(|n| (ship(n), port.is_at(n).expect("it is here")));
            let told = told_up(&sent);
            assert_eq!(
                told,
                Some(are.collect()),
                "{is_planet}, {has_a_player}, {t}"
            );
        }
    }
}

/// ★ G-STANDS-ONCE (stage S5; written before its run), on two shard kinds (HR4). Three ships are parked at a port beside Ann. The second one takes off in the tick 21 and
/// lands in the tick 34. The three rows are said once, with the opening. The levels name nobody, then the ship that flies, and from the landing on for the six ticks
/// until Ann's gateway says that it holds the row (its beat is each tenth tick).
///
/// PREDICTED on the text of step (b): FAILS at the landing (the level of the tick 34 names nobody).
///
/// **Example.** A thousand ships are parked at a port of the home planet. For its computer the port costs nothing while nobody takes off. Before, it said where the
/// thousand ships stand at each tick, 158 KB to each gateway.
#[test]
fn g_stands_once_a_parked_ship_is_said_once_and_is_in_no_level() {
    for is_planet in [false, true] {
        let mut port = Port::new(is_planet, &[200.0, 400.0, 600.0], 0);
        port.comes(GATEWAY, 100.0);
        let (mut levels, mut stands, mut goes) = (Vec::new(), Vec::new(), Vec::new());
        for t in 1..=60 {
            match t {
                21 => port.flies(2, DVec3::Y * 40.0),
                34 => port.flies(2, DVec3::ZERO),
                _ => {}
            }
            let sent = port.tick(t);
            note(&mut levels, t, port.level(GATEWAY));
            let [rows, gone] = stands_and_goes(&sent, GATEWAY);
            stands.extend((!rows.is_empty()).then_some((t, rows)));
            goes.extend((!gone.is_empty()).then_some((t, gone)));
        }
        assert_eq!(stands, [(1, vec![1, 2, 3]), (34, vec![2])], "{is_planet}");
        assert_eq!(goes, [(21, vec![2])], "{is_planet}");
        let named = [(1, vec![]), (21, vec![2]), (40, vec![])];
        assert_eq!(levels, named, "{is_planet}");
    }
}

/// The story of G-SETTLES, ticks behind its beginning: the ship 1 flies, rests for 26 ticks, flies on, rests for one tick, and hops once more.
const FLIES: [u64; 3] = [0, 33, 37];
const LANDS: [u64; 3] = [7, 36, 38];

/// What the ship does in the tick `t` of the story that begins in the tick `from`.
fn hops(port: &mut Port, from: u64, t: u64) {
    let since = t.wrapping_sub(from);
    if FLIES.contains(&since) {
        port.flies(1, DVec3::new(20.0, 40.0, 0.0));
    } else if LANDS.contains(&since) {
        port.flies(1, DVec3::ZERO);
    }
}

/// When the levels name the ship in this story, and when nobody. `lets_go` says in which tick they let go of a ship that lands in the tick of the story, where the
/// ship does not fly on before.
fn levels_of_the_story(from: u64, lets_go: impl Fn(u64) -> u64) -> Since<Vec<u32>> {
    let mut levels = Vec::new();
    let next = FLIES.into_iter().skip(1).chain([u64::MAX - from]);
    for ((flies, lands), next) in FLIES.into_iter().zip(LANDS).zip(next) {
        note(&mut levels, from + flies, vec![1]);
        let lets_go = lets_go(lands);
        levels.extend((lets_go < from + next).then_some((lets_go, vec![])));
    }
    levels
}

/// ★ G-SETTLES (stage S5; written before its run), on two shard kinds (HR4): Ann's gateway hears the words about who stands `late` ticks late, and the realm hears the
/// gateway's words as late. In each tick the gateway has the ship where the ship is: by the level, or by the row that it holds. And the levels let go of the ship
/// with the first number of the gateway that has the row in it. (Where the line is fast, that is so in the first rest of the ship too.)
///
/// PREDICTED on the text of step (b): FAILS with `late` = 1 in the tick in which the ship lands first (it is in no word); with `late` = 0 at the end of the story
/// (the levels let go of the ship six ticks too early).
///
/// **Example.** The line to the gateway carries the ground of a planet first, and the row of a freighter that just landed comes four seconds later. The freighter
/// stands in the picture all that time.
#[test]
fn g_settles_a_ship_that_lands_is_in_the_levels_until_its_row_is_there() {
    for is_planet in [false, true] {
        for late in [0, 1, 2, 7, 25, 90] {
            let mut port = Port::new(is_planet, &[300.0, 500.0], late);
            port.comes(GATEWAY, 100.0);
            let from = 2 * late + 41;
            let mut levels = Vec::new();
            for t in 1..from + LANDS[2] + 2 * late + 3 * BEAT {
                hops(&mut port, from, t);
                port.tick(t);
                if t >= from {
                    let at = format!("{is_planet}, {late} ticks late, tick {t} of {from}");
                    assert_eq!(port.shown(GATEWAY, 1), port.is_at(1), "{at}");
                    assert_eq!(port.shown(GATEWAY, 2), port.is_at(2), "{at}");
                    note(&mut levels, t, port.level(GATEWAY));
                    // (The realm counts the ships that are in the levels for that alone.)
                    let settling = port.rig.world.resource::<StubStats>().window_rows_settling;
                    assert_eq!(settling, port.stand_in_the_level(GATEWAY), "{at}");
                }
            }
            // The gateway says a number in each tenth tick, before it hears the words of that tick.
            let named = levels_of_the_story(from, |lands| {
                let hears = from + lands + late;
                (hears / BEAT + 1) * BEAT + late
            });
            assert_eq!(levels, named, "{is_planet}, {late} ticks late");
            let is_fast = late < 13;
            assert_eq!(levels.len(), if is_fast { 4 } else { 2 });
            let stats = port.rig.world.resource::<StubStats>();
            assert_eq!(stats.window_rows_settling, 0, "nobody settles for good");
        }
    }
}

/// ★ G-SETTLES 2 (written before its run): the word with the row of the ship that landed last is lost for good. The levels name the ship until the realm said the whole list
/// again, and the gateway the number of it.
///
/// PREDICTED on the text of step (b): FAILS in the tick in which the ship lands for the last time.
#[test]
fn g_settles_2_a_lost_row_keeps_the_ship_in_the_levels_until_the_list_comes_again() {
    for is_planet in [false, true] {
        let mut port = Port::new(is_planet, &[300.0, 500.0], 0);
        port.comes(GATEWAY, 100.0);
        let from = 41;
        let lands = from + LANDS[2];
        port.cut = lands..lands + 1;
        let mut levels = Vec::new();
        for t in 1..lands + LIFE + 4 * BEAT {
            hops(&mut port, from, t);
            port.tick(t);
            if t >= from {
                assert_eq!(port.shown(GATEWAY, 1), port.is_at(1), "{is_planet}, {t}");
                note(&mut levels, t, port.level(GATEWAY));
            }
        }
        // The number that the list had before the landing is a told one for a window's life more. Then the whole list comes, and one beat later its number.
        let again = ((lands + LIFE) / BEAT + 1) * BEAT;
        let named = levels_of_the_story(from, |landed| {
            let next = ((from + landed) / BEAT + 1) * BEAT;
            if landed == LANDS[2] {
                again + BEAT
            } else {
                next
            }
        });
        assert_eq!(levels, named, "{is_planet}");
        let stats = port.rig.world.resource::<StubStats>();
        assert_eq!(stats.window_lists_again, 1, "{is_planet}");
    }
}

/// ★ G-TAKES-OFF (stage S5; written before its run, FOUND by the wide stories at the gateway), on two shard kinds (HR4): a ship that is parked near the edge of Ann's range
/// flies off and is out of that range a moment later. Ann's gateway hears the words `late` ticks late. In each tick where the gateway has the ship, it has it where the
/// ship is. And the levels name the ship from the take-off on until nobody has it in range and the gateway says the number of a list without its row.
///
/// PREDICTED on the text of before: FAILS with `late` = 7, in the tick in which the range lets go of the ship: the gateway has it at its berth.
///
/// **Example.** A freighter takes off from a port that is nearly too far away to be seen, and the line to Bob's gateway is a second behind. Before, Bob saw the
/// freighter at its berth again for a second when it was gone out of his range.
#[test]
fn g_takes_off_a_ship_that_leaves_the_range_is_never_at_its_old_berth() {
    for is_planet in [false, true] {
        for late in [7, 25, 0, 1] {
            let mut port = Port::new(is_planet, &[900.0, 500.0], late);
            port.comes(GATEWAY, 0.0);
            let from = 2 * late + 41;
            let (mut levels, mut is_out) = (Vec::new(), None);
            for t in 1..from + 2 * late + 3 * BEAT {
                if t == from {
                    port.flies(1, DVec3::X * 8_000.0);
                }
                port.tick(t);
                if t >= from {
                    let at = format!("{is_planet}, {late} ticks late, tick {t} of {from}");
                    let shown = port.shown(GATEWAY, 1);
                    let is_true = shown.is_none() | (shown == port.is_at(1));
                    assert!(is_true, "{at}: at its berth, and it flies");
                    assert_eq!(port.shown(GATEWAY, 2), port.is_at(2), "{at}");
                    let is_in_range = port.moves_in_range(GATEWAY) == [1];
                    is_out = is_out.or((!is_in_range).then_some(t));
                    note(&mut levels, t, port.level(GATEWAY));
                }
            }
            // The gateway says a number in each tenth tick, before it hears the words of that tick.
            let proves = ((from + late) / BEAT + 1) * BEAT + late;
            let is_out = is_out.expect("it leaves the range");
            assert!((from + 3..from + 9).contains(&is_out), "{is_out}");
            let named = [(from, vec![1]), (proves.max(is_out), vec![])];
            assert_eq!(levels, named, "{is_planet}, {late} ticks late");
            let stats = port.rig.world.resource::<StubStats>();
            assert_eq!(stats.window_rows_settling, 0, "nobody settles for good");
        }
    }
}

/// ★ G-TAKES-OFF 2 (stage S5; FOUND by a control that no gate caught; written before its run), on two shard kinds (HR4): a ship takes off beside Ann, who flies far away, and it
/// lands in the very tick in which her range lets go of it. Ann's gateway can hold the row of its berth still. So the levels name the ship, at rest where it landed, until the
/// gateway says the number of a list without that row. In each tick where the gateway has the ship, it has it where the ship is.
///
/// PREDICTED: PASSES. Where the realm forgets with the landing that the row of the berth went, it FAILS with `late` = 7: the gateway has the ship at its berth.
///
/// **Example.** A shuttle hops from one pad of a port to another. Ann, the only one who looks on, flies off to the far side of the port in that moment. The shuttle is
/// never on its first pad again in her picture.
#[test]
fn g_takes_off_2_a_ship_that_lands_out_of_range_is_never_at_its_old_berth() {
    for is_planet in [false, true] {
        for late in [7, 25, 0, 1] {
            let mut port = Port::new(is_planet, &[300.0, 500.0], late);
            port.comes(GATEWAY, 0.0);
            // Nobody stands in Ann's range in the end, and nobody did before her gateway heard its first list. The two lists have one number, and of two
            // equal numbers the older one counts. So the ship takes off when that first list is forgotten.
            let from = LIFE + 2 * late + 43;
            let mut levels = Vec::new();
            for t in 1..from + 2 * late + 3 * BEAT {
                if t == from {
                    port.flies(1, DVec3::Y * 40.0);
                } else if t == from + 1 {
                    port.jumps(1, 9_000.0);
                } else if t == from + 4 {
                    port.flies(1, DVec3::ZERO);
                }
                port.tick(t);
                if t >= from {
                    // A range lets go of a ship in the fourth tick in which that is too far away ([`seen_from_a_kilometre`]).
                    assert_eq!(port.has_in_range(1, 1), t < from + 4, "{is_planet}, {t}");
                    let shown = port.shown(GATEWAY, 1);
                    let is_true = shown.is_none() | (shown == port.is_at(1));
                    assert!(
                        is_true,
                        "{is_planet}, {late} ticks late, tick {t} of {from}"
                    );
                    note(&mut levels, t, port.level(GATEWAY));
                }
            }
            // The gateway says a number in each tenth tick, before it hears the words of that tick.
            let proves = ((from + late) / BEAT + 1) * BEAT + late;
            let named = [(from, vec![1]), (proves, vec![])];
            assert_eq!(levels, named, "{is_planet}, {late} ticks late");
        }
    }
}

/// ★ G-LEVEL-IN-RANGE (stage S5; written before its run), on two shard kinds (HR4): Ann and Bob stand six kilometres apart, each with a gateway of their own. One ship flies
/// past the two at 100 m a tick, one flies about beside Bob, and one is parked beside Ann. In each tick the level to each gateway names the ships that move and that its
/// player has in range, and nobody else.
///
/// PREDICTED on the text of step (b): FAILS in the first tick (the level to Ann names the ship beside Bob).
///
/// **Example.** Ten thousand ships fly between the stars of the galaxy. A gateway hears of the ones that its players see. Before, it heard of all of them at each
/// tick, 31 MB a second.
#[test]
fn g_level_in_range_a_gateway_hears_of_the_ships_that_its_players_have_in_range() {
    for is_planet in [false, true] {
        let mut port = Port::new(is_planet, &[-3_000.0, 6_200.0, 100.0], 0);
        port.comes(GATEWAY, 0.0);
        port.comes(BOBS, 6_000.0);
        port.flies(1, DVec3::X * 2_000.0);
        port.flies(2, DVec3::Y * 5.0);
        let mut heard: BTreeMap<NodeId, Since<Vec<u32>>> = BTreeMap::new();
        for t in 1..=130 {
            port.tick(t);
            for gateway in [GATEWAY, BOBS] {
                let level = port.level(gateway);
                let in_range = port.moves_in_range(gateway);
                assert_eq!(level, in_range, "{is_planet}, {gateway:?}, tick {t}");
                note(heard.entry(gateway).or_default(), t, level);
            }
        }
        let names = |gateway: NodeId| {
            let story = heard[&gateway].iter();
            story.map(|(_, names)| names.clone()).collect::<Vec<_>>()
        };
        assert_eq!(names(GATEWAY), [vec![], vec![1], vec![]], "{is_planet}");
        assert_eq!(names(BOBS), [vec![2], vec![1, 2], vec![2]], "{is_planet}");
    }
}

/// ★ G-OPENS-WHOLE (stage S5; written before its run), on two shard kinds (HR4): Ann's gateway opens its windows in the tick 1, with one ship that flies beside Ann, one that is
/// parked there, and one that flies far away. All that belongs to the opening is of that one tick: the level with the first ship, the list with the first two, the row of the
/// second one, and the word that ends the opening, which says the tick.
///
/// PREDICTED on the text of step (b): FAILS (the level names the ship that is far away).
#[test]
fn g_opens_whole_the_first_words_of_a_window_are_of_one_tick() {
    for is_planet in [false, true] {
        let mut port = Port::new(is_planet, &[300.0, 500.0, 9_000.0], 0);
        port.comes(GATEWAY, 100.0);
        port.flies(1, DVec3::Y * 40.0);
        port.flies(3, DVec3::Y * 40.0);
        let sent = port.tick(1);
        assert_eq!(port.level(GATEWAY), [1], "{is_planet}");
        assert_eq!(stands_and_goes(&sent, GATEWAY)[0], [2], "{is_planet}");
        let list = port.held.list(GATEWAY, WINDOWS[1]);
        assert_eq!(list.names(), [1, 2].map(ship).into(), "{is_planet}");
        let ends = sent.iter().filter_map(|(_, _, bytes)| {
            match postcard::from_bytes::<ShardToGateway>(bytes) {
                Ok(ShardToGateway::WindowStaticRows {
                    window,
                    authored_at,
                    ..
                }) => Some((window.0, authored_at)),
                _ => None,
            }
        });
        let ends: Vec<(u64, UniverseTick)> = ends.collect();
        assert_eq!(
            ends.last(),
            Some(&(WINDOWS[1], UniverseTick(101))),
            "{is_planet}"
        );
    }
}

/// ★ G-STRANGER (stage S5; written before its run), on two shard kinds (HR4): the computer of the realm starts again. Ann's gateway comes with the lists that the one before told
/// it, and Ann's body is back twelve ticks later. A ship flies beside Ann, one far away, and one is parked beside her.
///
/// - (i) Ann is back where she was. The levels name both ships that fly, until the gateway says the number of a list that this computer told: then the near one alone. In
///   each tick the gateway has the two ships that Ann sees.
/// - (ii) Ann is back somewhere else, where nobody is in range. A window's life behind the start the realm says her whole list, which names nobody, and the levels name
///   nobody from that tick on.
///
/// PREDICTED on the text of step (b): FAILS at (i) in the end (the levels name both ships for good).
///
/// **Example.** The computer of System 7 starts again while a pilot floats beside their ship. The pilot's body is back some seconds later, and the ships that fly past
/// stay in the pilot's sky meanwhile. (With the list of this computer alone nobody was in range in these seconds, and each of them would leave the picture.)
#[test]
fn g_stranger_a_gateway_that_comes_with_a_list_hears_of_everybody_who_moves() {
    let places = [300.0, 9_000.0, 500.0];
    let flies = |port: &mut Port| {
        port.flies(1, DVec3::Y * 40.0);
        port.flies(2, DVec3::Y * 40.0);
    };
    for is_planet in [false, true] {
        let mut before = Port::new(is_planet, &places, 0);
        before.comes(GATEWAY, 100.0);
        flies(&mut before);
        (1..=25).for_each(|t| drop(before.tick(t)));
        assert!(before.held.list(GATEWAY, WINDOWS[1]).number().is_some());
        let (near, far) = (100.0, 50_000.0);
        // (Ann is judged in the tick 12. At the beat behind it the gateway says the number of her list. And the whole list comes at the first beat that is more than
        // a window's life behind the start.)
        let told = [(1, vec![1, 2]), (20, vec![1])];
        let whole = [(1, vec![1, 2]), (80, vec![])];
        for (x_m, expected) in [(near, told), (far, whole)] {
            let mut port = Port::new(is_planet, &places, 0);
            port.held = before.held.clone();
            flies(&mut port);
            let mut levels = Vec::new();
            for t in 1..=100 {
                if t == 12 {
                    port.comes(GATEWAY, x_m);
                }
                port.tick(t);
                note(&mut levels, t, port.level(GATEWAY));
                if x_m == near {
                    assert_eq!(port.shown(GATEWAY, 1), port.is_at(1), "{is_planet}, {t}");
                    assert_eq!(port.shown(GATEWAY, 3), port.is_at(3), "{is_planet}, {t}");
                }
            }
            assert_eq!(levels, expected, "{is_planet}, Ann at {x_m} m");
        }
    }
}

/// ★ G-STRANGER 2 (FOUND by a reader; written before its run), on two shard kinds (HR4): the computer of the realm starts again, and Ann's body is lost with it. Her
/// gateway comes with her lists as before, and goes on to say them. A ship flies beside the place where she was, one far away, and one is parked beside it.
///
/// - The levels name both ships that fly for a window's life, and nobody from then on: whoever is not back by then does not come back.
/// - At that time the realm says to her gateway who stands still, whole: nobody. Until then the gateway has the parked ship as before.
///
/// PREDICTED on the text before: FAILS at the levels (they name both ships for good).
///
/// **Example.** The galaxy's computer starts again while Ann floats between the stars, and ten thousand ships fly there. Before, each level told her gateway of all of
/// them, 31 MB a second, until she logged out.
#[test]
fn g_stranger_2_nobody_waits_for_good_for_a_player_who_does_not_come_back() {
    for is_planet in [false, true] {
        let places = [300.0, 9_000.0, 500.0];
        let flies = |port: &mut Port| {
            port.flies(1, DVec3::Y * 40.0);
            port.flies(2, DVec3::Y * 40.0);
        };
        let mut before = Port::new(is_planet, &places, 0);
        before.comes(GATEWAY, 100.0);
        flies(&mut before);
        (1..=25).for_each(|t| drop(before.tick(t)));
        let mut port = Port::new(is_planet, &places, 0);
        port.held = before.held.clone();
        flies(&mut port);
        let (mut levels, mut parked) = (Vec::new(), Vec::new());
        for t in 1..=200 {
            port.tick(t);
            note(&mut levels, t, port.level(GATEWAY));
            let rows = port.held.list(GATEWAY, WINDOWS[0]).rows();
            let rows: Vec<u32> = rows.into_keys().map(number).collect();
            note(&mut parked, t, rows);
        }
        let ends = 1 + LIFE + 1;
        assert_eq!(levels, [(1, vec![1, 2]), (ends, vec![])], "{is_planet}");
        assert_eq!(parked, [(1, vec![3]), (ends, vec![])], "{is_planet}");
    }
}

/// ★ G-STRANGER 3 (FOUND by the wide run of G-SENDER; written before its run), on two shard kinds (HR4): the computer of the realm starts again, and Ann's gateway comes with
/// her lists. It hears of everybody who moves until this computer knows her list. A ship far away from her lands meanwhile, so the levels name it, and it has no row yet. Then
/// Ann is beside that ship, in one of the ticks 16 to 40. Her gateway hears the words `late` ticks late.
///
/// - Where the gateway had the ship a tick ago and Ann has it in range, the gateway has it, and it has it where the ship is.
/// - One of these ticks is the one in which this computer knows Ann's list again: from then on the levels do not name a ship that flies far away.
///
/// PREDICTED on the text before: FAILS with `late` = 7 where Ann is there in just that tick: the levels let go of the ship, and its row is on its way.
///
/// **Example.** The computer of System 7 starts again while Ann flies there. A freighter lands on a moon far ahead of her. In the tick in which System 7 knows her list again she
/// comes near enough to see it. The freighter stays in her sky. Before, it was gone for as long as the line is late.
#[test]
fn g_stranger_3_a_ship_that_landed_meanwhile_stays_until_its_row_is_there() {
    let places = [300.0, 9_000.0, 500.0, 30_000.0];
    let flies = |port: &mut Port| [1, 2, 4].map(|n| port.flies(n, DVec3::Y * 40.0));
    // (Her list is known again with the first word of her gateway behind the tick 12, in which she is judged: the one of the tick 20, or that of the tick 10 on the slow
    // line, because her list is the one that the gateway has.)
    let cases = [(0, 20), (7, 17)];
    let cases = [false, true].map(|is_planet| cases.map(|(late, ends)| (is_planet, late, ends)));
    for (is_planet, late, ends) in cases.into_iter().flatten() {
        let mut before = Port::new(is_planet, &places, 0);
        before.comes(GATEWAY, 100.0);
        flies(&mut before);
        (1..=25).for_each(|t| drop(before.tick(t)));
        for is_near_at in 16..=40 {
            let mut port = Port::new(is_planet, &places, late);
            port.held = before.held.clone();
            flies(&mut port);
            let (mut was_there, mut far) = (false, Vec::new());
            for t in 1..=80 {
                match t {
                    12 => port.comes(GATEWAY, 100.0),
                    15 => port.flies(2, DVec3::ZERO),
                    _ => {}
                }
                if t == is_near_at {
                    port.jumps(1, 8_900.0);
                }
                port.tick(t);
                if t <= late {
                    continue;
                }
                note(&mut far, t, port.level(GATEWAY).contains(&4));
                let at = format!("{is_planet}, {late}, {is_near_at}: {t}");
                let shown = port.shown(GATEWAY, 2);
                let goes_on = was_there & (t > 15) & port.has_in_range(1, 2);
                let is_there = port.is_at(2).filter(|_| goes_on);
                assert_eq!(shown.filter(|_| goes_on), is_there, "{at}");
                was_there = shown.is_some();
            }
            let expected = [(1 + late, true), (ends, false)];
            assert_eq!(far, expected, "{is_planet}, {late}");
        }
    }
}

/// ★ G-BETWEEN-WORDS 2 (FOUND by a reader; written before its run), on two shard kinds (HR4): the names of who is in range too. Ann flies to a port where more ships
/// are parked than one word can name, and all of them come into range in one tick. That is two words of names. Her gateway says the number of its list behind each of
/// them, a long time behind the last whole list. Each of these numbers is one that the realm told, so nothing is said again.
///
/// PREDICTED on the text before: FAILS (the number behind the first word brings the whole list: [0, 1, 1]).
#[test]
fn g_between_words_2_the_number_between_two_words_of_names_was_told() {
    const SHIPS: usize = vd_wire::framing::NAMES_A_WORD + 100;
    let places: Vec<f64> = (0..SHIPS).map(|n| 200.0 + 0.05 * n as f64).collect();
    for is_planet in [false, true] {
        let mut port = Port::new(is_planet, &places, 0);
        port.comes(GATEWAY, 50_000.0);
        let again = 1 + LIFE + BEAT;
        (1..again).for_each(|t| drop(port.tick(t)));
        port.jumps(1, 100.0);
        let mut held = port.held.clone();
        let mut numbers = vec![held.list(GATEWAY, WINDOWS[1]).number()];
        for (to, _, bytes) in port.tick(again) {
            held.hear(to, &bytes);
            numbers.push(held.list(GATEWAY, WINDOWS[1]).number());
        }
        numbers.dedup();
        assert_eq!(
            numbers.len(),
            3,
            "{is_planet}: before, between, and behind them"
        );
        let names = held.list(GATEWAY, WINDOWS[1]).names();
        assert_eq!(names.len(), SHIPS, "{is_planet}");
        let window = (GATEWAY, WindowId(WINDOWS[1]));
        let mut windows = port.rig.world.resource_mut::<OpenWindows>();
        let said = numbers.into_iter().map(|number| {
            let now = (TickId(again + 1), LIFE);
            windows.open(window, WindowScope::Child(port.own), number, now);
            windows.put_right().lists_again
        });
        assert_eq!(said.collect::<Vec<_>>(), [0; 3], "{is_planet}");
    }
}

/// ★ G-FIRST-WORDS (FOUND by a reader; written before its run), on two shard kinds (HR4): a ship is parked at a berth between two micrometres, and it has no motion of its
/// own in this realm yet. Then its computer says what the ship weighs, or that it pushes with nothing. So it has one from now on, and that has its places on whole
/// micrometres.
/// - In each tick the gateway has the ship where the realm's own book has it. And no change of a list told nobody: the rig checks that behind each tick.
///
/// PREDICTED on the text before: FAILS on the planet in the tick 21, at the rig's check. (In the star system the ship is under the law at once, so the levels name it.)
///
/// **Example.** A planet's computer starts, and its fine ground comes a minute later. In that minute the computer of each parked ship says what the ship weighs.
#[test]
fn g_first_words_of_a_parked_ship_tell_its_place_anew() {
    const SHIPS_NODE: NodeId = NodeId(77);
    for (is_planet, pushes) in [(false, false), (false, true), (true, false), (true, true)] {
        let mut port = Port::new(is_planet, &[300.000_000_3], 0);
        let mut book = port.rig.world.resource_mut::<MovingChildren>();
        assert!(
            book.release(ship(1)),
            "it is parked, and it said nothing yet"
        );
        let ground = crate::stub::stand::GroundComing(is_planet);
        port.rig.world.insert_resource(ground);
        port.comes(GATEWAY, 100.0);
        let own = port.rig.world.resource::<StubConfig>().own_coord.clone();
        let child = own.child(level_of(ship(1)));
        let (child_fence, at) = (Fence(1), UniverseTick(120));
        let says = if pushes {
            let (push, turn) = ([0; 3], [0; 3]);
            let drive = vd_wire::intershard::ChildDrive {
                child,
                child_fence,
                at,
                push,
                turn,
            };
            (MsgClass::SignalDelta, InterShardFlow::ChildDrive(drive))
        } else {
            let facts = vd_wire::intershard::ChildFacts {
                child,
                child_fence,
                at,
                mass_g: 50_000_000,
                cross_section_mm2: 12_000_000,
                drag_micro: 820_000,
                declared: vd_wire::intershard::DeclaredStates::default(),
            };
            (MsgClass::Saga, InterShardFlow::ChildFacts(facts))
        };
        let head = head(DirectoryKey::Realm(ship(1)), SHIPS_NODE, Fence(2));
        let says = wire_msg(SHIPS_NODE, says.0, &says.1);
        let mut words = Some([(20, head), (20, says)]);
        let mut places = Vec::new();
        for t in 1..=60 {
            let comes = (t == 20).then(|| words.take()).flatten();
            port.up.extend(comes.into_iter().flatten());
            port.tick(t);
            let case = format!("{is_planet}, {pushes}, tick {t}");
            assert_eq!(port.shown(GATEWAY, 1), port.is_at(1), "{case}");
            note(&mut places, t, port.is_at(1));
        }
        let stats = port.rig.world.resource::<StubStats>();
        let came = (stats.child_drive_received, stats.child_facts_received);
        assert_eq!(came, (u64::from(pushes), u64::from(!pushes)));
        let since: Vec<u64> = places.iter().map(|(t, _)| *t).collect();
        assert_eq!(since, [1, 21], "{is_planet}, {pushes}: it stands elsewhere");
        let moves = port.rig.world.resource::<MovingChildren>().moves(ship(1));
        assert_eq!(moves, !is_planet, "on the planet it waits for its ground");
    }
}
