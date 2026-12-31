//! ★ EACH WORD OF A LIST IS SAID ONCE, AT THE SHARD (F8-17b, stage S4t; ruling PH83; the step 1 plan's §3.128): G-SAID-ONCE, G-WHOLE, G-TRUTH-READ-AGAIN and
//! G-WORD-FITS. A realm says to a gateway whom its player has in range and who stands still there. The gateway of these tests is the plain reader of
//! [`super::held_lists`], and it says twice a second which lists it holds. Each prediction was written before its run.
//!
//! The story: three cities stand on a line, five kilometres apart, and a player goes from one to the next. A city is in range within a kilometre, and it is held for
//! three ticks behind two. Then the second city is carried up by its ground, and the third one leaves the realm and comes back at another place.

use super::held_lists::{BEAT, HeldLists, LIFE, a_realm, has_children, seen_from_a_kilometre};
use super::*;
use crate::stub::is_still_as_told;
use crate::stub::ranges::Ranges;
use vd_wire::framing::{LIST_WORD_BYTES, NAMES_A_WORD, ROWS_A_WORD};
use vd_wire::held::ListEntry;

/// The last tick in which something happens in the story.
const LAST: u64 = 56;
/// The longest time until a lost word is put right, ticks: the life of a window, and the beat in which the gateway says its number behind that.
const HEALED: u64 = LIFE + BEAT;
/// The end of the story with nothing lost.
const END: u64 = LAST + 2 * HEALED;

/// A realm with cities, its player, and the gateway that reads its words.
struct Cities {
    rig: Rig,
    own: RealmId,
    held: HeldLists,
    /// The numbers of the gateway's two windows: for everybody, and for the players here.
    windows: [u64; 2],
}

impl Cities {
    /// `places` holds the place of each city, metres.
    fn new(is_planet: bool, places: &[DVec3]) -> Cities {
        let (rig, own, frame) = a_realm(is_planet);
        let mut cities = Cities {
            rig,
            own,
            held: HeldLists::default(),
            windows: [1, 2],
        };
        let all = places.iter().zip(0..);
        let all = all.map(|(place, n)| cities.region(n, *place)).collect();
        has_children(&mut cities.rig, (own, frame), all);
        insert_owned_dot_framed(&mut cities.rig, SESSION, player(7), frame, DVec3::X * 100.0);
        cities
    }

    /// The three cities of the story.
    fn three(is_planet: bool) -> Cities {
        Cities::new(
            is_planet,
            &[0.0, 5_000.0, 10_000.0].map(|x_m| DVec3::X * x_m),
        )
    }

    /// The name of the city `n`: a planet of the star system, or an area of the planet.
    fn city(&self, n: u64) -> RealmId {
        if self.own == OWN_REALM {
            RealmId::Planet(100_000 + n)
        } else {
            RealmId::Area(n)
        }
    }

    fn region(&self, n: u64, place: DVec3) -> RealmRegion {
        let frame = match self.city(n) {
            RealmId::Planet(planet_seed) => FrameRef::PlanetCentered { planet_seed },
            _ => FrameRef::AreaLocal {
                planet_seed: 42,
                area_seed: n,
            },
        };
        seen_from_a_kilometre(region_framed(
            self.city(n),
            Some(self.own),
            place,
            0.1,
            frame,
        ))
    }

    /// What happens before the tick `t`.
    fn happens(&mut self, t: u64) {
        let [second, third] = [1, 2].map(|n| self.city(n));
        let back = self.region(2, DVec3::X * 10_050.0);
        let mut regions = self.rig.world.resource_mut::<RealmRegions>();
        match t {
            12 => move_dot(&mut self.rig, SESSION, DVec3::X * 5_100.0),
            23 => regions.set_lift(second, DVec3::Y * 30.0),
            34 => move_dot(&mut self.rig, SESSION, DVec3::X * 10_100.0),
            45 => regions.release_child(third),
            LAST => regions.adopt_child(back),
            _ => {}
        }
    }

    /// One tick of the shard with the gateway's `inbound`: what it says of its lists, in its order.
    fn tick(&mut self, t: u64, inbound: Vec<Inbound>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
        let mut clock = self.rig.world.resource_mut::<ClockSample>();
        (clock.local_tick, clock.universe_tick) = (TickId(t), UniverseTick(100 + t));
        let sent = self.rig.tick(inbound);
        sent.into_iter().filter(is_of_a_list).collect()
    }

    /// The gateway says its two windows, where it is time for that.
    fn keep_alive(&mut self, t: u64) -> Vec<Inbound> {
        let [everybody, inside] = self.windows;
        if (t != 1) & !t.is_multiple_of(BEAT) {
            return Vec::new();
        }
        let here = WindowScope::Child(self.own);
        vec![
            self.held.says(GATEWAY, everybody, WindowScope::Occupants),
            self.held.says(GATEWAY, inside, here),
        ]
    }

    /// Whether the gateway holds the two lists as they are.
    fn is_true(&self) -> bool {
        let world = &self.rig.world;
        let list = world.resource::<Ranges>().list_of(ObserverId::Dot(SESSION));
        let regions = world.resource::<RealmRegions>();
        let book = world.resource::<Placements>().0.head(self.own);
        let book = book.expect("the places of this tick");
        let rows = list
            .iter()
            .filter_map(|city| regions.snap_for(self.own, book, *city));
        let rows: BTreeMap<_, _> = rows.map(|row| (row.realm, ListEntry::row(&row))).collect();
        let [everybody, inside] = self.windows.map(|window| self.held.list(GATEWAY, window));
        let still = everybody.rows().into_iter();
        let still = still.map(|(city, row)| (city, ListEntry::row(&row)));
        (still.collect::<BTreeMap<_, _>>() == rows) & (inside.names() == list)
    }

    fn lists_again(&self) -> u64 {
        let stats = self.rig.world.resource::<StubStats>();
        assert_eq!(stats.window_changes_untold, 0);
        // (The window of the players here names this realm, and the realm does not look for itself among its children.)
        assert_eq!(stats.window_child_unrostered, 0);
        stats.window_lists_again
    }

    /// One tick of the shard without the harness's check: what it says of its lists, and how many changes told nobody so far.
    fn tick_unchecked(&mut self, t: u64) -> (Vec<String>, u64) {
        self.rig.set_local_tick(t);
        let sent = self.rig.tick_with_no_check(vec![]);
        let words = sent.iter().filter(|word| is_of_a_list(word)).map(says);
        let words = words.collect();
        let stats = self.rig.world.resource::<StubStats>();
        (words, stats.window_changes_untold)
    }
}

/// Whether a message is a word of a list.
fn is_of_a_list((to, _, bytes): &(NodeId, MsgClass, Vec<u8>)) -> bool {
    let word = postcard::from_bytes::<ShardToGateway>(bytes);
    let is_one = matches!(
        word,
        Ok(ShardToGateway::WindowMembership { .. } | ShardToGateway::WindowStaticRows { .. })
    );
    is_one & (*to == GATEWAY)
}

/// What a word of a list says, with the cities by their numbers.
fn says((_, _, bytes): &(NodeId, MsgClass, Vec<u8>)) -> String {
    let number = |realm: &RealmId| match realm {
        RealmId::Planet(n) => n - 100_000,
        RealmId::Area(n) => *n,
        other => panic!("no city: {other:?}"),
    };
    let numbers = |realms: &[RealmId]| realms.iter().map(number).collect::<Vec<_>>();
    match postcard::from_bytes::<ShardToGateway>(bytes) {
        Ok(ShardToGateway::WindowMembership {
            window,
            added,
            removed,
        }) => {
            let (came, left) = (numbers(&added), numbers(&removed));
            format!("{}: came {came:?}, left {left:?}", window.0)
        }
        Ok(ShardToGateway::WindowStaticRows { window, rows, .. }) => {
            let rows: Vec<RealmId> = rows.iter().map(|row| row.realm).collect();
            format!("{}: stand {:?}", window.0, numbers(&rows))
        }
        other => panic!("no word of a list: {other:?}"),
    }
}

/// ★ G-SAID-ONCE (stage S4t; written before its run), on two shard kinds (HR4): the words of the whole story. At the open each list comes whole, with a beginning and
/// an end, and then each change once. The gateway says 23 times more which lists it holds, and hears nothing by that.
///
/// PREDICTED on the text before S4t: FAILS (each beat brought the names again, and each change all rows).
///
/// **Example.** A pilot flies from one port to the next. The gateway hears the name and the place of the new port, once each, and three ticks behind the old
/// port's edge that the old one is out of range and stands there no more.
#[test]
fn g_said_once_the_words_of_a_whole_story() {
    for is_planet in [false, true] {
        let mut cities = Cities::three(is_planet);
        let mut words = Vec::new();
        for t in 1..=END {
            cities.happens(t);
            let inbound = cities.keep_alive(t);
            let sent = cities.tick(t, inbound);
            words.extend(sent.iter().map(|word| format!("{t}, {}", says(word))));
            cities.held.hear_all(&sent);
            assert!(cities.is_true(), "tick {t}, a planet: {is_planet}");
        }
        let expected = [
            // The whole list of the players here, the whole list of who stands still, and the end of the first one.
            "1, 2: came [], left []",
            "1, 2: came [0], left []",
            "1, 1: came [], left []",
            "1, 1: stand [0]",
            "1, 1: stand []",
            "1, 2: stand []",
            // To the second city, and three ticks later the first one is out of range.
            "12, 2: came [1], left []",
            "12, 1: stand [1]",
            "15, 2: came [], left [0]",
            "15, 1: came [], left [0]",
            "15, 1: stand []",
            // The ground carries the second city up.
            "23, 1: stand [1]",
            // To the third city.
            "34, 2: came [2], left []",
            "34, 1: stand [2]",
            "37, 2: came [], left [1]",
            "37, 1: came [], left [1]",
            "37, 1: stand []",
            // The third city leaves the realm, and it comes back.
            "45, 2: came [], left [2]",
            "45, 1: came [], left [2]",
            "45, 1: stand []",
            "56, 2: came [2], left []",
            "56, 1: stand [2]",
        ];
        assert_eq!(words, expected, "a planet: {is_planet}");
        assert_eq!(cities.lists_again(), 0);
    }
}

/// What is lost of a run.
#[derive(Clone, Copy, Debug)]
enum Lost {
    /// The n-th word that the shard says of its lists.
    Word(usize),
    /// All that the gateway says in this tick.
    KeepAlive(u64),
    /// All words both ways, from one tick to another one.
    Cut(u64, u64),
    /// The shard's book of the windows, before this tick: its computer started again.
    Book(u64),
}

impl Lost {
    /// The gateway said its windows again since the loss, and the story is at its end.
    fn is_over_at(self) -> u64 {
        let heard = match self {
            Lost::Word(_) => LAST,
            Lost::KeepAlive(at) | Lost::Book(at) | Lost::Cut(_, at) => at + BEAT,
        };
        heard.max(LAST)
    }
}

/// The story with one loss: the ticks behind which the gateway's lists were not true, how many whole lists were said again, how many words the shard said, and
/// whether the last life of a window was quiet.
fn story_without(is_planet: bool, lost: Lost) -> (Vec<u64>, u64, usize, bool) {
    let mut cities = Cities::three(is_planet);
    let (mut wrong, mut said, mut last) = (Vec::new(), 0, 0);
    let end = lost.is_over_at() + HEALED + LIFE + 1;
    for t in 1..=end {
        cities.happens(t);
        if matches!(lost, Lost::Book(at) if at == t) {
            cities.rig.world.insert_resource(OpenWindows::default());
        }
        let is_cut = matches!(lost, Lost::Cut(from, to) if (from..to).contains(&t));
        let is_unsaid = is_cut | matches!(lost, Lost::KeepAlive(at) if at == t);
        let mut inbound = cities.keep_alive(t);
        inbound.retain(|_| !is_unsaid);
        for (to, _, word) in cities.tick(t, inbound) {
            let is_lost = is_cut | matches!(lost, Lost::Word(n) if n == said);
            if !is_lost {
                cities.held.hear(to, &word);
            }
            (said, last) = (said + 1, t);
        }
        wrong.extend((!cities.is_true()).then_some(t));
    }
    (wrong, cities.lists_again(), said, last + LIFE < end)
}

/// ★ G-WHOLE (stage S4t; written before its run), on two shard kinds (HR4): the story with each of its words lost in a run of its own, with each keep-alive lost, with
/// the line cut both ways for a while, and with a shard that starts again. The gateway's lists are true again one life of a window and one beat later at the
/// latest (88 ticks), by one whole list for each of the two windows at most, and for one more life of a window nothing is said.
///
/// (Behind a cut or a new life of the shard the gateway keeps what it held, and hears what comes in at once. Whoever left meanwhile goes at the end of the whole
/// list, and that one comes a life of a window behind the first keep-alive.)
///
/// PREDICTED with the control "the number is not compared": FAILS with the first lost change.
///
/// **Example.** The line between a planet's computer and a gateway is cut for five seconds while a pilot flies from one port to the next. The new port stands in
/// the pilot's picture half a second behind the cut at the latest. The old one is out of the list four and a half seconds later.
#[test]
fn g_whole_each_lost_word_is_put_right_in_a_star_system() {
    each_loss_is_put_right(false);
}

/// The same at a planet's shard.
#[test]
fn g_whole_each_lost_word_is_put_right_on_a_planet() {
    each_loss_is_put_right(true);
}

fn each_loss_is_put_right(is_planet: bool) {
    let (wrong, again, words, is_quiet) = story_without(is_planet, Lost::KeepAlive(0));
    assert_eq!((wrong, again, words, is_quiet), (vec![], 0, 22, true));
    let each_word = (0..words).map(Lost::Word);
    let each_beat = (1..=LAST / BEAT + 2).map(|n| Lost::KeepAlive(n * BEAT));
    let cuts = [(5, 60), (10, 140), (30, 41), (40, 160)];
    let cuts = cuts.map(|(from, to)| Lost::Cut(from, to));
    let lives = [2, 14, 36, 50].map(Lost::Book);
    for lost in each_word.chain(each_beat).chain(cuts).chain(lives) {
        let (wrong, again, _, is_quiet) = story_without(is_planet, lost);
        // (A lost word is wrong from its own tick on. A lost keep-alive makes nothing wrong.)
        let since = match lost {
            Lost::Word(_) => *wrong.first().unwrap_or(&0),
            Lost::KeepAlive(_) => 0,
            Lost::Cut(..) | Lost::Book(_) => lost.is_over_at(),
        };
        let until = wrong.last().map_or(0, |last| last - since.min(*last));
        let at = format!("{lost:?}: wrong at {wrong:?}");
        assert!(until <= HEALED, "{at}");
        assert!(again <= 2, "{at}: {again} whole lists again");
        assert!(is_quiet, "{at}");
        let is_nothing = matches!(lost, Lost::KeepAlive(_));
        assert!(wrong.is_empty() | !is_nothing, "{at}");
    }
}

/// ★ G-WHOLE, A LIST IS SAID AGAIN IN THE TICK IN WHICH ITS LAST CHILD LEAVES (stage S4t; written before its run; the control "a whole list says who goes" had no red
/// gate before it), on two shard kinds (HR4). The ground lifts the city at tick 12, and that word is lost. So at tick 100, the first beat behind a window's life, the
/// gateway's number is one that the realm did not tell. In that tick the city leaves the realm. The whole list then has a beginning and an end and nothing between
/// them: a name before the end would make the end the tick of that name.
///
/// **Example.** The last ship leaves a port in the moment in which the port's computer says again who is parked there. The gateway hears that nobody is, and that this
/// was the whole list.
#[test]
fn g_whole_a_list_that_is_said_again_names_nobody_who_left() {
    for is_planet in [false, true] {
        let mut cities = Cities::new(is_planet, &[DVec3::ZERO]);
        let city = cities.city(0);
        let mut words: Vec<String> = Vec::new();
        for t in 1..=100 {
            let mut regions = cities.rig.world.resource_mut::<RealmRegions>();
            match t {
                12 => regions.set_lift(city, DVec3::Y * 30.0),
                100 => regions.release_child(city),
                _ => {}
            }
            let inbound = cities.keep_alive(t);
            let sent = cities.tick(t, inbound);
            words = sent.iter().map(says).collect();
            if t != 12 {
                cities.held.hear_all(&sent);
            }
        }
        let expected = ["2: came [], left [0]", "1: came [], left []", "1: stand []"];
        assert_eq!(words, expected, "a planet: {is_planet}");
        assert!(cities.is_true());
        assert_eq!(cities.lists_again(), 1);
    }
}

/// ★ G-WHOLE, a gateway that starts again (stage S4t; written before its run), on two shard kinds (HR4): it knows of no list and gives its windows new numbers. In the
/// tick of the open it has both lists whole. The older two windows run out by themselves.
#[test]
fn g_whole_a_gateway_that_starts_again_hears_both_lists_at_once() {
    for is_planet in [false, true] {
        let mut cities = Cities::three(is_planet);
        for t in 1..=120 {
            cities.happens(t);
            let mut inbound = cities.keep_alive(t);
            if t == 40 {
                cities.held = HeldLists::default();
                cities.windows = [3, 4];
                inbound = cities.keep_alive(t);
            }
            let sent = cities.tick(t, inbound);
            cities.held.hear_all(&sent);
            assert!(cities.is_true(), "tick {t}, a planet: {is_planet}");
        }
        assert_eq!(cities.lists_again(), 0);
        assert_eq!(cities.rig.world.resource::<OpenWindows>().len(), 2);
    }
}

/// ★ G-TRUTH-READ-AGAIN AT THE SHARD (stage S4t; written before its run), on two shard kinds (HR4): the shard's book forgets that it told the gateway of a city, first
/// of its row and then of its name. The harness's check finds it, the second reading says it again in the next tick, and it is counted.
#[test]
fn g_truth_read_again_the_shard_says_what_it_does_not_know_it_told() {
    for is_planet in [false, true] {
        let mut cities = Cities::three(is_planet);
        let inbound = cities.keep_alive(1);
        cities.tick(1, inbound);
        let city = cities.city(0);
        let is_as_told = |cities: &Cities| {
            let world = &cities.rig.world;
            is_still_as_told(
                world.resource(),
                world.resource(),
                world.resource(),
                world.resource(),
                cities.own,
            )
        };
        assert!(is_as_told(&cities));
        let mut windows = cities.rig.world.resource_mut::<OpenWindows>();
        windows.forgets_the_row_of(city);
        assert!(!is_as_told(&cities));
        let (words, untold) = cities.tick_unchecked(2);
        assert_eq!((words, untold), (vec!["1: stand [0]".to_owned()], 1));
        assert!(is_as_told(&cities));
        let mut windows = cities.rig.world.resource_mut::<OpenWindows>();
        windows.forgets_the_name_of(city);
        let (words, untold) = cities.tick_unchecked(3);
        assert_eq!(words[0], "2: came [0], left []");
        assert_eq!(untold, 2);
        let world = &cities.rig.world;
        let wrong = world
            .resource::<OpenWindows>()
            .is_wrong(world.resource(), cities.own);
        assert_eq!(wrong, Some("a change of a list told nobody"));
    }
}

/// ★ G-TRUTH-READ-AGAIN, WHOSE TURN IT IS (stage S4t; written before its run), on two shard kinds (HR4): the lists are read again one after the other, and a long one takes
/// the ticks of its length: 64 names a tick. Two windows have the same two hundred cities in range, and the shard's book forgets one of them in both. The first window had
/// its turn in the tick of its open, with nobody in its list, and the second one in the next tick, for four ticks. So the first one is put right at tick 6, and the
/// second one at tick 10.
///
/// **Example.** A thousand pilots of one star system have a thousand ships in range each. The star system reads one of these lists again in some sixteen ticks, and
/// not a million names in one tick.
#[test]
fn g_truth_read_again_the_lists_take_turns_and_a_long_one_takes_its_time() {
    let places: Vec<DVec3> = (0..200).map(|n| DVec3::X * f64::from(n)).collect();
    for is_planet in [false, true] {
        let mut cities = Cities::new(is_planet, &places);
        let mut inbound = cities.keep_alive(1);
        let here = WindowScope::Child(cities.own);
        inbound.push(cities.held.says(GATEWAY, 3, here));
        cities.tick(1, inbound);
        cities.tick(2, vec![]);
        let city = cities.city(0);
        let mut windows = cities.rig.world.resource_mut::<OpenWindows>();
        windows.forgets_the_name_of(city);
        let mut names = Vec::new();
        for t in 3..=14 {
            let (words, _) = cities.tick_unchecked(t);
            let of_names = words.iter().filter(|word| !word.starts_with("1:"));
            names.extend(of_names.map(|word| format!("{t}, {word}")));
        }
        let expected = ["6, 2: came [0], left []", "10, 3: came [0], left []"];
        assert_eq!(names, expected, "a planet: {is_planet}");
    }
}

/// ★ G-NOBODY-LOOKS (stage S4t; written before its run), on two shard kinds (HR4): a realm on which no gateway has a window keeps no names for one: none of the children
/// whose place was written, and none of those that a gateway heard of before it closed its windows.
///
/// **Example.** A thousand ships a day fly through a star system that nobody looks at. Its computer does not remember their names for a gateway that never asks.
#[test]
fn g_nobody_looks_a_realm_that_nobody_looks_at_keeps_no_names() {
    for is_planet in [false, true] {
        let mut cities = Cities::three(is_planet);
        let inbound = cities.keep_alive(1);
        cities.tick(1, inbound);
        assert_eq!(cities.rig.world.resource::<OpenWindows>().gateways(), 1);
        let closes = cities.windows.map(|window| {
            let window = WindowId(window);
            let close = GatewayToShard::WindowClose { window };
            wire_msg(GATEWAY, MsgClass::Control, &close)
        });
        cities.tick(2, closes.into());
        for t in 3..=LAST {
            cities.happens(t);
            assert_eq!(cities.tick(t, vec![]), []);
        }
        let world = &cities.rig.world;
        let written = world.resource::<RealmRegions>().placed();
        let heard_of = world.resource::<OpenWindows>().gateways();
        assert_eq!((written.len(), heard_of), (0, 0));
    }
}

/// ★ G-WORD-FITS (stage S4t; written before its run), on two shard kinds (HR4): twenty thousand children stand still in range of one player. No word of a list is longer
/// than a quarter of the longest frame, so each of them leaves the computer; the gateway holds both lists whole; the next beats are quiet; and when all of them
/// leave the range in one tick, the names go in parts too.
///
/// PREDICTED with the control "one word for all rows": FAILS (about 1.9 MB, and a stream's frame holds 1 MiB).
///
/// **Example.** Twenty thousand ships are parked at one port of the home planet. A pilot lands there, and all of them stand in the pilot's picture. Before, their
/// rows went in one word, the line refused it, and the port was empty.
#[test]
fn g_word_fits_twenty_thousand_still_children_come_whole_and_in_parts() {
    const MANY: usize = 20_000;
    for is_planet in [false, true] {
        let place = |n: usize| [n % 28, n / 28 % 28, n / 784].map(|m| m as f64);
        let places: Vec<DVec3> = (0..MANY).map(|n| DVec3::from(place(n))).collect();
        let mut cities = Cities::new(is_planet, &places);
        let hears = |cities: &mut Cities, t: u64| -> [usize; 2] {
            let inbound = cities.keep_alive(t);
            let sent = cities.tick(t, inbound);
            let longest = sent.iter().map(|(_, _, word)| word.len()).max();
            assert!(longest.unwrap_or(0) <= LIST_WORD_BYTES, "{longest:?} bytes");
            cities.held.hear_all(&sent);
            assert!(cities.is_true(), "tick {t}, a planet: {is_planet}");
            let bytes = sent.iter().map(|(_, _, word)| word.len()).sum();
            [sent.len(), bytes]
        };
        let [words, bytes] = hears(&mut cities, 1);
        let (names, rows) = (MANY.div_ceil(NAMES_A_WORD), MANY.div_ceil(ROWS_A_WORD));
        assert_eq!((names, rows), (3, 20));
        // (Each list has a beginning and an end beside its parts.)
        assert_eq!(words, names + 2 + rows + 2);
        println!("[G-WORD-FITS] {bytes} bytes for {MANY} children, a planet: {is_planet}");
        assert_eq!(cities.held.list(GATEWAY, 2).names().len(), MANY);
        for t in 2..=2 * BEAT {
            assert_eq!(hears(&mut cities, t), [0, 0], "tick {t}");
        }
        move_dot(&mut cities.rig, SESSION, DVec3::X * 50_000.0);
        let quiet = [21, 22, 23].map(|t| hears(&mut cities, t)[0]);
        assert_eq!(quiet, [0, 0, 0], "held for their grace");
        // (The names of the players' list, the names of who stands still no more, and the rows of nobody behind them.)
        assert_eq!(hears(&mut cities, 24)[0], names + names + 1);
        assert_eq!(cities.held.list(GATEWAY, 1).rows().len(), 0);
        assert_eq!(cities.lists_again(), 0);
    }
}
