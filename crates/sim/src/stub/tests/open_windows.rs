//! ★ THE BOOK OF THE WINDOWS (F8-17b, rule (n) and stage S4t; ruling PH83; the step 1 plan's §3.128; [`crate::stub::OpenWindows`]): how a window opens, is said
//! again, closes and runs out, whom a gateway hears of by it, when a whole list is said and when it ends, and whom the realm asks in a tick how a child stands.
//! What the realm says of all this holds G-SENDER (`sender`).

use super::held_lists::HeldList;
use super::*;
use crate::stub::open_windows::{Named, StillWord};
use crate::stub::ranges::Ranges;
use vd_wire::held::{ListDigest, ListEntry};

const FIRST: NodeId = NodeId(20);
const SECOND: NodeId = NodeId(21);
const CITY: RealmId = RealmId::Planet(42);
/// The life of a window in these tests, ticks.
const LIFE: u64 = 10;
/// The table of the realm's children.
const TABLE: u64 = 7;

fn round(child: RealmId) -> WindowScope {
    WindowScope::Child(child)
}

/// The tick `t`, with the life of a window.
fn at(t: u64) -> (TickId, u64) {
    (TickId(t), LIFE)
}

/// Whom each window for everybody hears of now.
fn named(windows: &mut OpenWindows) -> Vec<(NodeId, Vec<RealmId>)> {
    let each = windows.speaks_on();
    each.map(|((gateway, _), _, named)| (gateway, named.all().collect()))
        .collect()
}

/// A window opens once, is said again under the same scope, and is another window under another scope: whom the older one named is named no more. A close
/// takes it away, and a second close finds nothing.
///
/// **Example.** A gateway starts again and gives its numbers anew: its first window was round a freighter, and now it is round a shuttle. From then on
/// nothing is said to it of the freighter.
#[test]
fn a_window_opens_is_said_again_changes_its_scope_and_closes() {
    let mut windows = OpenWindows::default();
    let everybody = (FIRST, WindowId(1));
    assert!(windows.is_empty());
    assert!(windows.open(everybody, WindowScope::Occupants, None, at(1)));
    assert!(!windows.open(everybody, WindowScope::Occupants, None, at(1)));
    let place = (FIRST, WindowId(2));
    assert!(windows.open(place, round(CITY), None, at(1)), "a new one");
    assert!(!windows.open(place, round(CITY), None, at(1)), "said again");
    assert_eq!(named(&mut windows), [(FIRST, vec![CITY])]);
    assert!(
        windows.open(place, round(OWN_REALM), None, at(1)),
        "another"
    );
    assert_eq!(named(&mut windows), [(FIRST, vec![OWN_REALM])]);
    assert_eq!(windows.lookers().collect::<Vec<_>>(), [(place, OWN_REALM)]);
    // The number of the window for everybody comes round a realm, and back.
    assert!(windows.open(everybody, round(CITY), None, at(1)));
    assert_eq!(windows.everybodys().count(), 0);
    assert!(windows.open(everybody, WindowScope::Occupants, None, at(1)));
    assert_eq!(named(&mut windows), [(FIRST, vec![OWN_REALM])]);
    assert_eq!(windows.len(), 2);
    assert!(windows.close(place));
    assert!(!windows.close(place), "it is gone");
    assert_eq!(named(&mut windows), [(FIRST, vec![])]);
    assert!(windows.close(everybody));
    assert!(windows.is_empty());
}

/// Two windows of one gateway name one child: the gateway hears of it until both are closed. The windows of another gateway change nothing in it.
#[test]
fn a_child_is_named_as_long_as_one_window_of_that_gateway_names_it() {
    let mut windows = OpenWindows::default();
    for gateway in [FIRST, SECOND] {
        windows.open((gateway, WindowId(1)), WindowScope::Occupants, None, at(1));
    }
    for (gateway, window) in [(FIRST, 2), (FIRST, 3), (SECOND, 2)] {
        assert!(windows.open((gateway, WindowId(window)), round(CITY), None, at(1)));
    }
    let both = [(FIRST, vec![CITY]), (SECOND, vec![CITY])];
    assert_eq!(named(&mut windows), both);
    assert!(windows.close((FIRST, WindowId(2))));
    assert_eq!(named(&mut windows), both, "one window is left");
    assert!(windows.close((FIRST, WindowId(3))));
    assert_eq!(named(&mut windows), [(FIRST, vec![]), (SECOND, vec![CITY])]);
}

/// The windows that no gateway said again run out, each kind of them, and nobody is named by them any more.
#[test]
fn a_window_that_nobody_says_again_runs_out() {
    let mut windows = OpenWindows::default();
    let everybody = (FIRST, WindowId(1));
    windows.open(everybody, WindowScope::Occupants, None, at(1));
    windows.open((FIRST, WindowId(2)), round(CITY), None, at(1));
    windows.open((FIRST, WindowId(3)), round(OWN_REALM), None, at(1));
    windows.open((FIRST, WindowId(3)), round(OWN_REALM), None, at(4));
    assert_eq!(windows.prune(TickId(11), LIFE), 0, "each within its time");
    assert_eq!(windows.prune(TickId(12), LIFE), 2);
    assert_eq!(
        windows.lookers().map(|(_, r)| r).collect::<Vec<_>>(),
        [OWN_REALM]
    );
    windows.open(everybody, WindowScope::Occupants, None, at(12));
    assert_eq!(named(&mut windows), [(FIRST, vec![OWN_REALM])]);
    windows.stay(TickId(30));
    assert_eq!(
        windows.prune(TickId(40), LIFE),
        0,
        "the gateway said them again"
    );
}

/// ★ G-OPENING-ENDS AT THE BOOK: an opening ends where the window has its list AND the realm spoke to everybody of that gateway, and once. Where the realm
/// judges no range, no list is waited for. ★ And a window that comes with a list of its own ends when the realm said the whole one, never before (stage S4t).
///
/// **Example.** A gateway's window round Bob's ship opens one tick before its window for everybody, because the two words came in two packets. The
/// opening ends behind what the realm says to everybody, so Bob's picture has the city in it from its first tick on.
#[test]
fn g_opening_ends_behind_the_list_and_behind_the_words_to_everybody() {
    let mut windows = OpenWindows::default();
    let speaks = |windows: &mut OpenWindows| {
        // (What the realm's emitter does with a window for everybody in a tick.)
        windows
            .speaks_on()
            .for_each(|(_, held, _)| held.is_new = false);
        windows.spoke();
    };
    let place = (FIRST, WindowId(2));
    windows.open(place, round(CITY), None, at(1));
    assert_eq!(windows.lists_end(false), [], "no window for everybody");
    // The one of another gateway counts for nothing here.
    windows.open((SECOND, WindowId(1)), WindowScope::Occupants, None, at(1));
    speaks(&mut windows);
    assert_eq!(windows.lists_end(false), []);
    windows.open((FIRST, WindowId(1)), WindowScope::Occupants, None, at(1));
    assert_eq!(windows.lists_end(false), [], "nothing was said on it yet");
    speaks(&mut windows);
    assert_eq!(windows.lists_end(true), [], "it waits for its list");
    assert_eq!(windows.lists_end(false), [place]);
    assert_eq!(windows.lists_end(false), [], "once");
    // The lists of a realm in which nobody looks: nothing is told, and the end still waits.
    let place = (FIRST, WindowId(3));
    windows.open(place, round(OWN_REALM), None, at(1));
    let words = windows.follow(&Ranges::default(), OWN_REALM, TickId(1));
    assert_eq!(words, []);
    assert_eq!(windows.lists_end(true), []);
    // One that comes with a list waits for no end.
    windows.close(place);
    windows.open(place, round(OWN_REALM), Some(5), at(1));
    assert_eq!(windows.lists_end(false), []);
}

/// Whom the gateway's window for everybody has now that the realm's last words had not.
fn came(windows: &mut OpenWindows) -> Vec<RealmId> {
    let each = windows
        .speaks_on()
        .map(|(_, _, named)| named.came().clone());
    each.flatten().collect()
}

/// Whoever is named since the realm spoke last is new to that gateway, until the realm spoke or the name is gone.
#[test]
fn whoever_is_named_now_is_new_to_the_gateway_until_the_realm_spoke() {
    let mut windows = OpenWindows::default();
    windows.open((FIRST, WindowId(1)), WindowScope::Occupants, None, at(1));
    windows.open((FIRST, WindowId(2)), round(CITY), None, at(1));
    assert_eq!(came(&mut windows), [CITY]);
    windows.spoke();
    assert_eq!(came(&mut windows), []);
    // A second window names the city too: the gateway holds its words.
    windows.open((FIRST, WindowId(3)), round(CITY), None, at(1));
    assert_eq!(came(&mut windows), []);
    // Named, and gone before the realm spoke.
    windows.open((FIRST, WindowId(4)), round(OWN_REALM), None, at(1));
    assert_eq!(came(&mut windows), [OWN_REALM]);
    windows.close((FIRST, WindowId(4)));
    assert_eq!(came(&mut windows), []);
    // ★ And named once more: the gateway never heard of it, so it is new (the control "one that came and left in one tick is said to go" had no red gate before).
    windows.open((FIRST, WindowId(6)), round(OWN_REALM), None, at(1));
    assert_eq!(came(&mut windows), [OWN_REALM]);
    windows.close((FIRST, WindowId(6)));
    // Gone, and named again before the realm spoke: it was never away.
    windows.close((FIRST, WindowId(2)));
    windows.close((FIRST, WindowId(3)));
    windows.open((FIRST, WindowId(5)), round(CITY), None, at(1));
    assert_eq!(came(&mut windows), []);
}

// ---- Stage S4t: each word of a list once, and the number of the list --------------------------------------------------------------------------------

/// The realm of these tests with one gateway, which reads the words of the window for everybody alone.
struct Port {
    windows: OpenWindows,
    /// Where each of the realm's children stands, metres along X. None: it moves.
    stands: BTreeMap<RealmId, Option<f64>>,
    held: HeldList,
    /// The last tick in which the realm said something, and whom its level names.
    t: u64,
    level: Vec<RealmId>,
}

const EVERYBODY: (NodeId, WindowId) = (FIRST, WindowId(1));

fn ship(n: u64) -> RealmId {
    RealmId::Station(n)
}

fn parked(child: RealmId, x_m: f64) -> RealmSnap {
    RealmSnap {
        realm: child,
        frame: frame_of(OTHER_REALM),
        pose: StampedPose::at_rest(frame_of(OWN_REALM), DVec3::X * x_m, UniverseTick(100)),
    }
}

impl Port {
    /// `ships` ships are parked, and the gateway has a window round each of them. In the tick 1 it hears of all of them.
    fn new(ships: u64) -> Port {
        let mut port = Port {
            windows: OpenWindows::default(),
            stands: (0..ships).map(|n| (ship(n), Some(n as f64))).collect(),
            held: HeldList::of(WindowScope::Occupants),
            t: 1,
            level: Vec::new(),
        };
        let windows = &mut port.windows;
        windows.open(EVERYBODY, WindowScope::Occupants, None, at(1));
        for n in 0..ships {
            windows.open((FIRST, WindowId(n + 2)), round(ship(n)), None, at(1));
        }
        assert!(port.says(1, &[]).is_some_and(|word| word.is_whole));
        assert_eq!(port.held.rows().len() as u64, ships);
        port
    }

    fn row(&self, child: RealmId) -> Option<RealmSnap> {
        let stands = self.stands.get(&child).copied().flatten();
        stands.map(|x_m| parked(child, x_m))
    }

    /// Whom the level of the tick `t` names, where these children move.
    fn levels_of(&mut self, t: u64, movers: BTreeSet<RealmId>) -> Vec<RealmId> {
        let is_here = |child: RealmId| self.stands.contains_key(&child);
        let levels = self.windows.levels(movers, None, at(t), &is_here);
        let level = levels.into_iter().find(|(place, _)| *place == EVERYBODY);
        let (_, names) = level.expect("the window");
        names.into_iter().collect()
    }

    /// Whom the realm asks in a tick for this window, where the places of `written` were written anew.
    fn asks(&mut self, written: &[RealmId]) -> BTreeSet<RealmId> {
        let moving = self.stands.iter().filter(|(_, stands)| stands.is_none());
        let movers: BTreeSet<RealmId> = moving.map(|(child, _)| *child).collect();
        let written = written.iter().copied().collect();
        self.level = self.levels_of(self.t, movers);
        let news = self.windows.news_of_places(TABLE, written);
        let mut windows = self.windows.speaks_on();
        let (_, held, named) = windows.next().expect("the window");
        held.asks_for(named, news.as_ref())
    }

    /// The realm says in the tick `t` what the gateway does not know of who stands still, and the gateway hears it.
    fn says(&mut self, t: u64, written: &[RealmId]) -> Option<StillWord> {
        self.t = t;
        let asked = self.asks(written);
        self.tells(t, asked)
    }

    /// The realm says how the children `asked` stand, and the gateway hears it.
    fn tells(&mut self, t: u64, asked: BTreeSet<RealmId>) -> Option<StillWord> {
        let word = self.stand(t, asked);
        if let Some(word) = &word {
            self.hear(word);
        }
        word
    }

    /// The realm says it, and the word is lost.
    fn stand(&mut self, t: u64, asked: BTreeSet<RealmId>) -> Option<StillWord> {
        let rows: BTreeMap<RealmId, Option<RealmSnap>> = asked
            .into_iter()
            .map(|child| (child, self.row(child)))
            .collect();
        let word = {
            let mut windows = self.windows.speaks_on();
            let (_, held, named) = windows.next().expect("the window");
            let rows = rows.into_iter();
            let rows = rows.map(|(child, row)| (child, row.filter(|_| named.names(child))));
            // (What the realm's emitter does with a window for everybody in a tick.)
            held.is_new = false;
            held.stand(rows.collect(), TickId(t))
        };
        self.windows.spoke();
        word
    }

    fn hear(&mut self, word: &StillWord) {
        if word.is_whole {
            self.held.hear_names(&[], &[]);
        }
        if !word.goes.is_empty() {
            self.held.hear_names(&[], &word.goes);
        }
        if !word.rows.is_empty() | !word.goes.is_empty() {
            self.held.hear_rows(&word.rows);
        }
        if word.is_whole {
            self.held.hear_rows(&[]);
        }
    }

    /// The gateway says its window for everybody again in the tick `t`, and that it holds the list `held`.
    fn is_kept(&mut self, t: u64, held: Option<u64>) {
        let is_new = self
            .windows
            .open(EVERYBODY, WindowScope::Occupants, held, at(t));
        assert!(!is_new);
    }

    /// Whether the gateway holds the list as it is.
    fn is_true(&self) -> bool {
        let named = self.stands.keys().filter_map(|child| self.row(*child));
        let rows = named.map(|row| (row.realm, row));
        rows.collect::<BTreeMap<_, _>>() == self.held.rows()
    }

    fn lists_again(&self) -> u64 {
        self.windows.put_right().lists_again
    }
}

/// ★ G-ASKS-FEW (stage S4t; written before its run): whom the realm asks in a tick how a child stands. In a quiet tick nobody, with a hundred parked ships. A
/// child whose place was written anew is asked in that tick and in the next one, because the book of a tick is older than what is written in the tick; one that
/// begins to move or stops, one that a window names since now or no more, once each. A child that no window of the gateway names and that it was not told of, never.
/// Where the realm has another table, everybody.
///
/// **Example.** A hundred ships are parked at a port, and one of them takes off. The planet's computer asks for one ship in that tick, not for a hundred.
#[test]
fn g_asks_few_a_quiet_tick_asks_nobody_and_a_change_asks_for_its_own_child() {
    let mut port = Port::new(100);
    let nobody = BTreeSet::new();
    assert_eq!(port.asks(&[]), nobody);
    // Written anew.
    port.stands.insert(ship(3), Some(3_000.0));
    let word = port.says(2, &[ship(3), ship(500)]).expect("a word");
    assert_eq!(word.rows, [parked(ship(3), 3_000.0)]);
    assert_eq!((word.is_whole, word.goes), (false, vec![]));
    assert_eq!(port.asks(&[]), [ship(3)].into(), "and once more");
    assert_eq!(port.asks(&[]), nobody);
    // It begins to move, and it stops.
    port.stands.insert(ship(4), None);
    let word = port.says(5, &[]).expect("a word");
    assert_eq!((word.goes, word.rows), (vec![ship(4)], vec![]));
    assert_eq!(port.asks(&[]), nobody);
    port.stands.insert(ship(4), Some(8.0));
    let word = port.says(7, &[]).expect("a word");
    assert_eq!((word.goes, word.rows), (vec![], vec![parked(ship(4), 8.0)]));
    assert!(port.is_true());
    // Named no more, and named again.
    let place = (FIRST, WindowId(7));
    port.windows.close(place);
    assert_eq!(port.asks(&[]), [ship(5)].into());
    port.windows.open(place, round(ship(5)), None, at(8));
    assert_eq!(port.asks(&[]), nobody, "it was never away");
    port.windows.close(place);
    let word = port.says(9, &[]).expect("a word");
    assert_eq!((word.goes, word.rows), (vec![ship(5)], vec![]));
    port.windows.open(place, round(ship(5)), None, at(10));
    let word = port.says(10, &[]).expect("a word");
    assert_eq!((word.goes, word.rows), (vec![], vec![parked(ship(5), 5.0)]));
    // Another table: everybody can stand otherwise, and nobody does.
    let news = port.windows.news_of_places(TABLE + 1, BTreeSet::new());
    assert_eq!(news, None);
    let everybody: BTreeSet<RealmId> = (0..100).map(ship).collect();
    let asked = {
        let mut windows = port.windows.speaks_on();
        let (_, held, named) = windows.next().expect("the window");
        held.asks_for(named, None)
    };
    assert_eq!(asked, everybody);
    assert_eq!(port.tells(11, asked), None);
    assert_eq!(port.windows.is_wrong(&Ranges::default(), OWN_REALM), None);
}

/// ★ G-BETWEEN-WORDS (FOUND by a reader; written before its run): a change that is longer than one word gives the list a number between two of its words, and the
/// gateway can say that one. Three thousand ships are parked. In one tick two of them fly off, and each other one stands half a metre farther. That is one word of names
/// and three words of rows. The gateway says its number behind each of them, a long time behind the last whole list.
/// - Each of these numbers is one that the realm told, so nothing is said again.
/// - Whoever goes does so with the first word of rows. So the number behind the names is the one from before.
///
/// PREDICTED on the text before: FAILS (the number behind the first word of rows, and the one behind the second, bring the whole list: [0, 0, 1, 1, 1]).
///
/// **Example.** A pilot flies up to a port with three thousand parked ships. On a line that carries 10 Mbit a second their rows need half a second. In that time the
/// gateway says its number once, and then all rows came once more.
#[test]
fn g_between_words_the_number_in_the_middle_of_a_long_change_was_told() {
    const SHIPS: u64 = 3_000;
    let mut port = Port::new(SHIPS);
    for n in 0..SHIPS {
        let stands = (n > 1).then_some(n as f64 + 0.5);
        port.stands.insert(ship(n), stands);
    }
    port.t = 30;
    let written: Vec<RealmId> = (0..SHIPS).map(ship).collect();
    let asked = port.asks(&written);
    let word = port.stand(30, asked).expect("a change");
    assert_eq!((word.goes.len(), word.rows.len()), (2, 2_998));
    let mut numbers = vec![port.held.number()];
    port.held.hear_names(&[], &word.goes);
    numbers.push(port.held.number());
    for rows in word.rows.chunks(vd_wire::framing::ROWS_A_WORD) {
        port.held.hear_rows(rows);
        numbers.push(port.held.number());
    }
    assert!(port.is_true());
    assert_eq!(
        numbers.len(),
        5,
        "before, behind the names, and behind three words of rows"
    );
    assert_eq!(numbers[0], numbers[1]);
    let apart: BTreeSet<_> = numbers.iter().collect();
    assert_eq!(apart.len(), 4, "each word of rows is a step");
    let again = numbers.into_iter().map(|number| {
        port.is_kept(31, number);
        port.lists_again()
    });
    assert_eq!(again.collect::<Vec<_>>(), [0; 5]);
}

/// ★ G-WHOLE AT THE BOOK (stage S4t; written before its run): when a whole list is due. The gateway says a number that the list has, or had within the last ten
/// ticks (the life of a window here): nothing is due. It says another one, or none: the whole list is due, once in that life at most.
///
/// - The list has the number of three ships from tick 1 on, and of two from tick 5 on, because the ship 2 flew off then.
/// - The number of the three is one that the realm told until tick 15. At tick 16 it is a lost word.
/// - A number that the realm never told is a lost word at each tick, and the whole list waits until tick 12, because the last whole one was said at tick 1.
/// - A gateway that says no number is served the same way.
///
/// **Example.** The gateway's keep-alive and the word that a ship took off cross on the line. The keep-alive says the number of the list with the ship. The
/// realm had that number a tenth of a second ago, so it says nothing again.
#[test]
fn g_whole_a_list_is_said_whole_again_where_the_gateway_holds_one_that_was_never_told() {
    let three = || {
        let mut port = Port::new(3);
        let number = port.held.number();
        port.stands.insert(ship(2), None);
        assert!(port.says(5, &[]).is_some_and(|word| !word.is_whole));
        assert_ne!(port.held.number(), number);
        (port, number)
    };
    // (What the gateway says it holds, the tick, and whether the whole list comes by it.)
    let (port, older) = three();
    let newer = port.held.number();
    let never = older.map(|number| number ^ 1);
    let cases = [
        (newer, 6, false),
        (newer, 40, false),
        (older, 6, false),
        (older, 15, false),
        (older, 16, true),
        (never, 6, false),
        (never, 11, false),
        (never, 12, true),
        (None, 11, false),
        (None, 12, true),
    ];
    for (held, tick, is_due) in cases {
        let (mut port, _) = three();
        port.is_kept(tick, held);
        assert_eq!(port.lists_again(), u64::from(is_due), "{held:?} at {tick}");
        port.is_kept(tick, held);
        assert_eq!(port.lists_again(), u64::from(is_due), "due once");
        let word = port.says(tick, &[]);
        let both = [parked(ship(0), 0.0), parked(ship(1), 1.0)];
        let whole = StillWord {
            is_whole: true,
            goes: vec![],
            rows: both.to_vec(),
        };
        assert_eq!(word, is_due.then_some(whole), "{held:?} at {tick}");
        assert!(port.is_true());
        assert_eq!(port.says(tick + 1, &[]), None, "said once");
        // Ten ticks later each of them had one whole list more, and none had two.
        port.is_kept(tick + LIFE, never);
        assert_eq!(port.lists_again(), 1, "{held:?} at {tick}");
    }
}

/// ★ G-WHOLE AT THE BOOK, a gateway that comes with a list (stage S4t; written before its run): this computer started again, or let go of the window behind a long
/// silence. It says who stands still as news, so nobody leaves the gateway's list by it, and the whole list one life of a window later at the earliest.
///
/// **Example.** A planet's computer starts again. A gateway holds the rows of a port of three ships, and one of the ships took off meanwhile. The new life of the
/// computer says the two rows that it knows. Four seconds later the gateway still says the number of three, and then the whole list takes the third ship out.
#[test]
fn g_whole_a_gateway_that_comes_with_a_list_keeps_it_until_the_whole_one_is_said() {
    let older = Port::new(3);
    let number = older.held.number();
    let mut port = Port {
        windows: OpenWindows::default(),
        stands: [(ship(0), Some(0.0)), (ship(1), Some(1.0))].into(),
        held: older.held,
        t: 50,
        level: Vec::new(),
    };
    let windows = &mut port.windows;
    windows.open(EVERYBODY, WindowScope::Occupants, number, at(50));
    windows.open((FIRST, WindowId(2)), round(ship(0)), None, at(50));
    let word = port.says(50, &[]).expect("a word");
    assert_eq!(
        (word.is_whole, word.rows),
        (false, vec![parked(ship(0), 0.0)])
    );
    // The second one is named three ticks later.
    let place = (FIRST, WindowId(3));
    port.windows.open(place, round(ship(1)), None, at(53));
    assert!(port.says(53, &[]).is_some_and(|word| !word.is_whole));
    assert_eq!(port.held.names().len(), 3, "nobody is out");
    for tick in [55, 60] {
        port.is_kept(tick, port.held.number());
        assert_eq!(port.says(tick, &[]), None);
    }
    port.is_kept(61, port.held.number());
    assert!(port.says(61, &[]).is_some_and(|word| word.is_whole));
    assert!(port.is_true());
    port.is_kept(80, port.held.number());
    assert_eq!((port.says(80, &[]), port.lists_again()), (None, 1));
}

/// ★ THE SAME WHERE THE WINDOW FOR EVERYBODY ALONE IS NEW HERE (stage S4t; found by G-SENDER and the harness's check): the gateway's windows of lookers stand open
/// from before, so nobody is new to the gateway by them. All who stand still are said as news in the tick of the open. PREDICTED on the text before: FAILS: nobody
/// was asked, and the second reading found each of them later as a change that told nobody.
///
/// **Example.** A gateway's words about its window for everybody are late, and the planet's computer lets go of that window alone. The gateway says it again half a
/// second later with its list of three parked ships. The computer says the three rows once more, and one life of a window later the whole list.
#[test]
fn g_whole_a_window_for_everybody_that_alone_comes_back_hears_all_who_stand_still() {
    let mut port = Port::new(3);
    let number = port.held.number();
    assert!(port.windows.close(EVERYBODY));
    let windows = &mut port.windows;
    assert!(windows.open(EVERYBODY, WindowScope::Occupants, number, at(5)));
    let word = port.says(5, &[]).expect("a word");
    let rows: Vec<RealmSnap> = (0..3).map(|n| parked(ship(n), n as f64)).collect();
    assert_eq!((word.is_whole, word.goes, word.rows), (false, vec![], rows));
    assert_eq!(port.says(6, &[]), None, "said once");
    let nobody = BTreeSet::new();
    let row = |child: RealmId| port.row(child);
    let asked_next = (TABLE, &nobody, &nobody);
    assert_eq!(port.windows.told_otherwise(None, asked_next, &row), None);
    assert_eq!(port.held.number(), number, "the gateway holds it as before");
}

/// ★ G-WHOLE AT THE BOOK, each word lost (stage S4t; written before its run): ten ships take off and land, one change in each second tick, and the gateway says its
/// number in each fifth one. Each of these words is lost once, in a run of its own: 15 ticks later at the latest the gateway holds the true list, by one whole list
/// more, and from then on it says its number and hears nothing again.
///
/// (A loss at tick t: the number that the gateway holds is one that the realm had until t, so it counts as told until t + 10, and the next keep-alive behind that
/// comes at t + 15 at the latest. A loss at tick 2 waits for tick 12 in any case, because the first whole list was said at tick 1.)
#[test]
fn g_whole_each_lost_word_is_put_right_by_the_number() {
    let changes = 2..42_u64;
    for lost in changes.clone().filter(|t| t.is_multiple_of(2)) {
        let mut port = Port::new(10);
        let mut wrong_until = 0;
        for t in 2..100 {
            let child = ship(t / 2 % 10);
            let is_change = changes.contains(&t) & t.is_multiple_of(2);
            if is_change {
                let stands = port.stands[&child].is_none().then_some(t as f64);
                port.stands.insert(child, stands);
            }
            if t.is_multiple_of(5) {
                port.is_kept(t, port.held.number());
            }
            if t == lost {
                let asked = port.asks(&[]);
                assert!(port.stand(t, asked).is_some());
            } else {
                port.says(t, &[]);
            }
            wrong_until = if port.is_true() { wrong_until } else { t };
        }
        assert!(
            (lost..lost + 15).contains(&wrong_until),
            "{lost}: {wrong_until}"
        );
        assert_eq!(port.lists_again(), 1, "{lost}");
    }
}

/// ★ G-TRUTH-READ-AGAIN AT THE BOOK (stage S4t; written before its run): a change that told nobody is found by the second reading, which goes round 64 children in a
/// tick, window by window, and it is counted. With 100 ships in one window and none in another one the truth comes in the third tick at the latest.
///
/// **Example.** A programmer adds a way to move a parked ship and forgets to say so. In the game the pilots see the ship at its new place a moment later. In a test
/// the harness stops at that tick, because the change told nobody.
#[test]
fn g_truth_read_again_a_change_that_told_nobody_is_found_in_its_turn() {
    for n in [0, 63, 64, 99] {
        let mut port = Port::new(100);
        let other = (SECOND, WindowId(1));
        port.windows
            .open(other, WindowScope::Occupants, None, at(1));
        port.stands.insert(ship(n), Some(7_000.0));
        assert_eq!(port.says(2, &[]), None, "nobody was asked");
        assert!(!port.is_true());
        let mut found = None;
        let mut turns = Vec::new();
        for t in 3..7 {
            let (place, turn) = port.windows.whose_turn().expect("a window's turn");
            turns.push((place, turn.len()));
            if place == EVERYBODY {
                let word = port.tells(t, turn);
                port.windows.was_untold(u64::from(word.is_some()));
                found = found.or(word.map(|word| (t, word.rows.len())));
            }
        }
        let round = [
            (EVERYBODY, 64),
            (EVERYBODY, 36),
            (other, 0),
            (EVERYBODY, 64),
        ];
        assert_eq!(turns, round);
        let tick = if n < 64 { 3 } else { 4 };
        assert_eq!(found, Some((tick, 1)), "the ship {n}");
        assert!(port.is_true());
        assert_eq!(port.windows.put_right().untold, 1);
        let wrong = port.windows.is_wrong(&Ranges::default(), OWN_REALM);
        assert_eq!(wrong, Some("a change of a list told nobody"));
    }
    // With no window for everybody it is nobody's turn.
    assert_eq!(OpenWindows::default().whose_turn(), None);
}

/// ★ G-SETTLES AT THE BOOK (stage S5; written before its run): who came to rest is in the levels until the gateway says a number that proves its row.
///
/// The ship 1 is parked, takes off in the tick 5, and is back at the same berth in the tick 7. So the list has the number A, then B without the ship, then A again. The
/// gateway says A in the tick 8. That can be the list of before the tick 5: then the word that the ship stands there no more comes later, and the row behind it. So the
/// ship stays in the level. A window's life behind the tick 5 the older A counts no more: the next A is the list of now, and the ship leaves the level. (Where the
/// gateway says B, the row is on its way.)
///
/// - One that never moved is in no level, and one that began to move before the window was here does not settle in it.
/// - One that flies again settles no more; it is in the level as one that moves.
/// - One whom the gateway hears of no more stays until the gateway says that it let go of the row too. (★ RESTATED with G-SETTLES 4: it was out at once, and the gateway
///   could still hold the row from before the hop.)
/// - One that left the realm is in no level.
///
/// **Example.** A freighter hops at its berth. With the first A taken for the second one the freighter is in no level, and then its row leaves the gateway's list
/// too: for the time between two words it is gone from the picture.
#[test]
fn g_settles_3_of_two_equal_numbers_the_older_one_counts() {
    let hops = || {
        let mut port = Port::new(3);
        let number = port.held.number();
        port.says(4, &[]);
        assert_eq!(port.level, [], "nobody moves");
        port.stands.insert(ship(1), None);
        port.says(5, &[]);
        assert_eq!(port.level, [ship(1)]);
        let without = port.held.number();
        port.stands.insert(ship(1), Some(1.0));
        port.says(7, &[]);
        assert_eq!(port.level, [ship(1)], "it settles");
        assert_eq!((port.held.number(), without == number), (number, false));
        (port, number, without)
    };
    // (What the gateway says in which tick, and whether the ship is in the level behind it.)
    let (_, number, without) = hops();
    let never = number.map(|number| number ^ 1);
    let cases = [
        (number, 8, true),
        (number, 15, true),
        (number, 16, false),
        (without, 8, true),
        (without, 16, true),
        (never, 8, true),
        (None, 8, true),
    ];
    for (held, tick, is_there) in cases {
        let (mut port, ..) = hops();
        port.is_kept(tick, held);
        port.says(tick, &[]);
        let level = if is_there { vec![ship(1)] } else { vec![] };
        assert_eq!(port.level, level, "{held:?} at {tick}");
        assert_eq!(port.windows.settling(), level.len() as u64);
    }
    // It flies again, and lands somewhere else.
    let (mut port, ..) = hops();
    port.stands.insert(ship(1), None);
    port.says(9, &[]);
    assert_eq!((port.windows.settling(), &port.level), (0, &vec![ship(1)]));
    port.stands.insert(ship(1), Some(70.0));
    port.says(10, &[]);
    assert_eq!((port.windows.settling(), &port.level), (1, &vec![ship(1)]));
    port.is_kept(11, port.held.number());
    port.says(11, &[]);
    assert_eq!((port.windows.settling(), &port.level), (0, &vec![]));
    // Nobody of the gateway looks at it any more. (The list without it has the number of the list of the hop, which ended in the tick 7.)
    let (mut port, ..) = hops();
    port.windows.close((FIRST, WindowId(3)));
    for (tick, settling) in [(8, 1), (17, 1), (18, 0)] {
        port.is_kept(tick, port.held.number());
        port.says(tick, &[]);
        let level = vec![ship(1); settling];
        assert_eq!(port.windows.settling(), settling as u64, "{tick}");
        assert_eq!(port.level, level, "{tick}");
    }
    // It left the realm: it is in no level, and it is forgotten with the same number. (Whoever leaves is asked for.)
    let (mut port, ..) = hops();
    port.stands.remove(&ship(1));
    for (tick, settling) in [(8, 1), (17, 1), (18, 0)] {
        port.is_kept(tick, port.held.number());
        port.says(tick, &[ship(1)]);
        let now = (port.windows.settling(), &port.level);
        assert_eq!(now, (settling, &vec![]), "{tick}");
    }
    // A window that is new here, in the tick in which the ship lands: the ship is a row of the opening alone.
    let (mut port, ..) = hops();
    port.stands.insert(ship(1), None);
    port.says(9, &[]);
    port.windows.close(EVERYBODY);
    let windows = &mut port.windows;
    windows.open(EVERYBODY, WindowScope::Occupants, None, at(10));
    port.stands.insert(ship(1), Some(1.0));
    assert!(port.says(10, &[]).is_some_and(|word| word.is_whole));
    assert_eq!((port.windows.settling(), &port.level), (0, &vec![]));
}

/// ★ G-SETTLES 4, WHO FLIES OFF, AT THE BOOK (stage S5; written before its run, FOUND by the wide stories at the gateway): a ship that was parked and flies off is in the levels
/// until the gateway says a number that proves that it let go of the ship's row, also where no window of the gateway names the ship any more.
///
/// - (i) In the tick 5 the ship 1 flies off, and its window closes. So the list has the number A until the tick 5, and then B without the ship. The gateway says A in
///   the tick 7: the word is on its way to it still. It says B in the tick 9.
/// - (ii) The window closes in the tick 5, and the ship flies off in the tick 7. Until then its row is true, and no level names it.
/// - (iii) The gateway says B in the tick 6, and the ship flies off in the tick 7: the gateway has no row of it any more.
/// - (iv) As (i), and the ship lands somewhere else in the tick 6. It stands where the old row does not say.
///
/// PREDICTED on the text of before: FAILS at (i) in the tick 5.
///
/// **Example.** A pilot flies away from a port, and a freighter takes off there in the moment in which it leaves the pilot's range. The words about that are a second
/// late. Before, the freighter stood at its berth for that second, with its engines at work.
#[test]
fn g_settles_4_who_flies_off_is_in_the_levels_until_the_gateway_lets_go_of_its_row() {
    let nobody: [RealmId; 0] = [];
    let begins = || {
        let port = Port::new(3);
        let number = port.held.number();
        (port, number)
    };
    let closes = |port: &mut Port| assert!(port.windows.close((FIRST, WindowId(3))));
    let stands = |port: &mut Port, at: Option<f64>| port.stands.extend([(ship(1), at)]);
    // (i) It flies off in the tick in which nobody has it in range any more.
    let (mut port, number) = begins();
    closes(&mut port);
    stands(&mut port, None);
    port.says(5, &[]);
    assert_eq!(
        port.level,
        [ship(1)],
        "its row goes with the words of this tick"
    );
    port.is_kept(7, number);
    port.says(7, &[]);
    assert_eq!(port.level, [ship(1)], "the gateway holds the row still");
    port.is_kept(9, port.held.number());
    port.says(9, &[]);
    assert_eq!(port.level, nobody, "the gateway let go of the row");
    // (ii) It flies off a moment later.
    let (mut port, number) = begins();
    closes(&mut port);
    port.says(5, &[]);
    assert_eq!(port.level, nobody, "it stands where its row says");
    stands(&mut port, None);
    port.is_kept(7, number);
    port.says(7, &[]);
    assert_eq!(port.level, [ship(1)]);
    port.is_kept(8, port.held.number());
    port.says(8, &[]);
    assert_eq!(port.level, nobody);
    // (iii) The gateway let go of the row before that.
    let (mut port, _) = begins();
    closes(&mut port);
    port.says(5, &[]);
    port.is_kept(6, port.held.number());
    stands(&mut port, None);
    port.says(7, &[]);
    assert_eq!(port.level, nobody);
    // (iv) It lands somewhere else, out of everybody's range.
    let (mut port, _) = begins();
    closes(&mut port);
    stands(&mut port, None);
    port.says(5, &[]);
    stands(&mut port, Some(70.0));
    port.says(6, &[]);
    assert_eq!((port.windows.settling(), &port.level), (1, &vec![ship(1)]));
    port.is_kept(9, port.held.number());
    port.says(9, &[]);
    assert_eq!((port.windows.settling(), &port.level), (0, &vec![]));
}

/// ★ The harness's check ([`OpenWindows::told_otherwise`]; stage S4t): it names the first child that a gateway was told of at another place, one that stands still and
/// was not told, and one that was told and is named no more. It leaves out whom the next words ask in any case.
#[test]
fn the_check_finds_a_child_that_a_gateway_was_told_of_at_another_place() {
    let mut port = Port::new(3);
    let nobody = BTreeSet::new();
    let finds = |port: &Port, table: u64, written: &[RealmId], movers: &[RealmId]| {
        let row = |child: RealmId| port.row(child);
        let sets = [written, movers].map(|names| names.iter().copied().collect());
        let [written, movers]: [BTreeSet<RealmId>; 2] = sets;
        let asked_next = (table, &written, &movers);
        port.windows.told_otherwise(None, asked_next, &row)
    };
    assert_eq!(finds(&port, TABLE, &[], &[]), None);
    port.stands.insert(ship(1), Some(50.0));
    assert_eq!(finds(&port, TABLE, &[], &[]), Some((EVERYBODY, ship(1))));
    assert_eq!(finds(&port, TABLE, &[ship(1)], &[]), None, "asked next");
    assert_eq!(finds(&port, TABLE + 1, &[], &[]), None, "all are asked");
    port.stands.insert(ship(1), None);
    assert_eq!(finds(&port, TABLE, &[], &[ship(1)]), None, "it moves now");
    port.says(2, &[]);
    port.stands.insert(ship(1), Some(50.0));
    let untold = finds(&port, TABLE, &[], &[ship(1)]);
    assert_eq!(untold, Some((EVERYBODY, ship(1))), "it has a row, untold");
    // Named by no window any more: asked next, and wrong where nobody asked.
    port.stands.insert(ship(1), Some(50.0));
    port.says(3, &[]);
    port.windows.close((FIRST, WindowId(2)));
    assert_eq!(finds(&port, TABLE, &[], &[]), None);
    port.windows.spoke();
    assert_eq!(finds(&port, TABLE, &[], &[]), Some((EVERYBODY, ship(0))));
    // A window whose whole list is due is left out.
    port.is_kept(40, None);
    assert_eq!(finds(&port, TABLE, &[], &[]), None);
    // So is one that opened since the realm spoke last. And where the realm judges no range, everybody counts.
    let everybody = Named::everybody((0..3).map(ship));
    let second = (SECOND, WindowId(1));
    port.windows
        .open(second, WindowScope::Occupants, Some(0), at(1));
    let found = |port: &Port| {
        let row = |child: RealmId| port.row(child);
        let asked_next = (TABLE, &nobody, &nobody);
        let windows = &port.windows;
        windows.told_otherwise(Some(&everybody), asked_next, &row)
    };
    assert_eq!(found(&port), None);
    let windows = port.windows.speaks_on();
    let own = windows.filter(|(place, _, _)| *place == second);
    own.for_each(|(_, held, _)| assert_eq!(held.stand(vec![], TickId(41)), None));
    assert_eq!(found(&port), Some((second, ship(0))));
}

/// The number of a list is the one that the wire gives it, at both ends.
#[test]
fn a_list_of_rows_has_the_number_of_its_rows() {
    let port = Port::new(4);
    let rows = port.held.rows();
    let number: ListDigest = rows.values().map(ListEntry::row).collect();
    assert_eq!(port.held.number(), Some(number.number()));
}
