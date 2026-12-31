//! ★ THE GATEWAY'S OPEN WINDOWS (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3 (a)): the map
//! of the windows by their id, and one index of the places that they look at.
//!
//! ★ A REALM SPEAKS ONCE TO EACH GATEWAY (F8-17b, ruling PH83; the step 1 plan's §3.128, rule (n)), and the scope of a window says which part of it the window
//! carries:
//! - `Occupants`: ALL THAT THE REALM SAYS TO EVERYBODY. At each tick the children that move; the ones that stand still, the looks, the charters, and what
//!   each child says of who is in it. This gateway holds one such window on each realm that is on the way up of one of its players, also where none of them
//!   stands there.
//! - `Child(x)`: WHAT THE LOOKERS IN `x` NEED BESIDE IT. Where `x` stands at each tick, whom they have in range, and the end of the window's opening. Where `x`
//!   is the realm of that computer itself, the lookers are this gateway's players who stand in it, and nobody tells them where they stand.
//!
//! So a picture reads each realm by two windows ([`WindowBook::view`]). **Example.** A thousand pilots fly in System 7, all at one gateway. System 7's
//! computer says once in each tick where the thousand hulls are, and to each pilot beside that a small word: where that pilot's own hull is. Before, it said
//! the thousand places to each of the thousand pilots.
//!
//! THE PLACE of a window is the shard that it was opened on and the realm whose lookers it is for, or none where it is for everybody.
//! The derivation asks "is this place open?" for each place that a session
//! wants, and the dispatch asks "do I hold a window on this node?" for each message that comes. Before, each of those
//! questions searched all the windows.
//!
//! **Example.** 1 000 pilots fly in 1 000 hulls of System 7: about 2 000 windows stand open. Each pilot's input asks
//! whether its sender is a shard: a look at one place of the index, and no walk over 2 000 windows, 20 times a second
//! for each pilot.
//!
//! Only [`WindowBook::open`] and [`WindowBook::close`] change which windows stand here, and each of them keeps the
//! index. A window's place is fixed when it opens. The few passes over every window go through
//! [`WindowBook::all`] and [`WindowBook::all_mut`], so each one has a name to find it by.
//!
//! ★ A WINDOW CAN OPEN BEFORE ANYBODY KNOWS WHOSE IT IS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 11):
//! the prepare of a hand-over names a computer and no realm. Such a window is a part of no picture until it has its name:
//! the realm's own look says it, or anybody who knows the realm of that computer ([`WindowBook::names`]).

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId, UniverseTick};
use vd_wire::intershard::InteriorRelay;
use vd_wire::session_flow::{BodyStmt, WindowId, WindowScope};

use crate::window::{self, WindowTuning};
use crate::words::Spoken;

/// ONE open window as the gateway holds it: where it points (the shard node the gateway
/// resolved as the stating realm's head when it derived the window), what it asks for, which
/// realm is its lawful AUTHOR — the attestation context every inbound row for this window is
/// checked against ([`super::on_window_row`]) — and, since Slice B, the composer's ingest state (the
/// level ring, the latest bodies, the membership verdict). Closing the window drops the ingest
/// whole: zero windows structurally means zero composer state (§2.6.1 guard 4).
#[derive(Debug, PartialEq)]
pub(crate) struct GatewayWindow {
    shard: NodeId,
    scope: WindowScope,
    author: Option<RealmId>,
    /// Slice B: every attested row this window admitted, decoded once (`docs/design/
    /// window_lane.md` §2.6.2) — the ONLY write path is [`super::on_window_row`] AFTER attestation
    /// (§2.6.1 guard 2: the composer consumes only admitted rows).
    pub(crate) ingest: window::WindowIngest,
    /// Statements that came before the roster that names their child (Slice C1 — load-bearing since the flag day made
    /// bodies pixels): such a statement about a child (a charter, a marker, or a relayed batch) is PARKED and
    /// re-admitted through the SAME predicates when a roster names the child. A send-on-change lane says it again at
    /// the next keep-alive only, so a fail-closed drop here costs the body one beat; parking keeps the drop fail-closed
    /// (nothing is served un-attested) without that cost.
    pub(crate) waiting: BTreeMap<RealmId, Waiting>,
}

/// A relayed batch about a child, as it came.
#[derive(Debug, PartialEq)]
pub(crate) struct Relayed {
    /// The fence of the child's computer.
    pub(crate) fence: Fence,
    /// The tick of the newest level in the batch.
    pub(crate) said: Option<UniverseTick>,
    /// The sealed statements, and the sealed interior.
    pub(crate) statements: Vec<u8>,
    pub(crate) interior: Vec<InteriorRelay>,
}

/// ★ WHAT WAITS FOR THE ROSTER THAT NAMES ITS CHILD: for one child the newest statement of each kind, so a charter and a
/// marker wait side by side (the physics track's F8-15a; the step 1 plan's §3.118, G-CHARTER-FIRST), and the newest
/// relayed batch.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Waiting {
    /// Each statement with the tick that its author made it at.
    pub(crate) bodies: Vec<(BodyStmt, UniverseTick)>,
    pub(crate) relay: Option<Relayed>,
    /// The window's newest tick when the last of them came; none where the window had heard no level yet.
    since: Option<UniverseTick>,
}

impl GatewayWindow {
    /// A window that heard nothing yet, with the realm that its computer serves where somebody said so.
    pub(crate) fn new(
        shard: NodeId,
        scope: WindowScope,
        author: impl Into<Option<RealmId>>,
    ) -> GatewayWindow {
        GatewayWindow {
            shard,
            scope,
            author: author.into(),
            ingest: window::WindowIngest::of(scope),
            waiting: BTreeMap::new(),
        }
    }

    /// Keep a statement about `child` until a roster names the child: the last one of each kind.
    pub(crate) fn keep_body(&mut self, child: RealmId, stmt: BodyStmt, authored_at: UniverseTick) {
        let kind = std::mem::discriminant(&stmt);
        let waiting = self.waits_for(child);
        waiting
            .bodies
            .retain(|(held, _)| std::mem::discriminant(held) != kind);
        waiting.bodies.push((stmt, authored_at));
    }

    /// Keep a relayed batch about `child` until a roster names the child: the one of the newest fence, and of one fence
    /// the last.
    pub(crate) fn keep_relay(&mut self, child: RealmId, relay: Relayed) {
        let waiting = self.waits_for(child);
        let held = waiting.relay.as_ref();
        if held.is_none_or(|held| !relay.fence.is_stale_against(held.fence)) {
            waiting.relay = Some(relay);
        }
    }

    /// ★ The batches that wait and need no name any more ([`window::WindowIngest::opened_behind`]), each with its child: the window's
    /// first level is here, and it is of a later tick. They wait no more.
    pub(crate) fn takes_the_early(&mut self) -> Vec<(RealmId, Relayed)> {
        let ingest = &self.ingest;
        let is_early = |relay: &mut Relayed| ingest.opened_behind(relay.said);
        let early = self.waiting.iter_mut();
        let early = early.filter_map(|(child, waiting)| {
            let relay = waiting.relay.take_if(is_early);
            relay.map(|relay| (*child, relay))
        });
        let early = early.collect();
        self.waiting
            .retain(|_, waiting| waiting.relay.is_some() | !waiting.bodies.is_empty());
        early
    }

    /// What waits about `child`, to which one more statement comes now.
    fn waits_for(&mut self, child: RealmId) -> &mut Waiting {
        let waiting = self.waiting.entry(child).or_default();
        waiting.since = self.ingest.newest();
        waiting
    }

    /// ★ A STATEMENT WAITS NO LONGER THAN A LOOK LIVES (F8-15e part (g)), by the window's own clock
    /// ([`window::WindowIngest::levels_ago`]): its author says it again at each beat for as long as it holds, so what is
    /// older than `ttl` levels is about a child that nobody will name. What came before the first level has its age from
    /// that level on. How many children it was about.
    ///
    /// **Example.** A ship flies out of a star system in the tick in which a pilot's window on that star system opens.
    /// What the star system said of the ship waits for one and a half seconds, and not for the pilot's whole evening.
    pub(crate) fn end_the_waits(&mut self, ttl: u64) -> u64 {
        let clock = self.ingest.newest().zip(self.ingest.levels_ago(ttl));
        let Some((newest, oldest)) = clock else {
            return 0;
        };
        let before = self.waiting.len();
        self.waiting
            .retain(|_, waiting| *waiting.since.get_or_insert(newest) >= oldest);
        (before - self.waiting.len()) as u64
    }

    /// The shard node this window was opened on — the head the gateway's OWN routing state named
    /// for the author realm (a directory-head answer: `home_shard`/the session's subs/the
    /// window-lane `Realm` head poll). A row from any other sender is forged or stale and is
    /// dropped + counted (fail-closed).
    pub(crate) fn shard(&self) -> NodeId {
        self.shard
    }

    /// What the window asks its shard for.
    pub(crate) fn scope(&self) -> WindowScope {
        self.scope
    }

    /// The realm whose statements this window carries: the one that the window's computer serves. For [`WindowScope::Child`] it is that child's PARENT
    /// (the hop author), or the child itself, where the window is for those who stand in the realm of that computer. None while nobody said which
    /// realm the window's computer serves (F8-16a, the module's head).
    pub(crate) fn author(&self) -> Option<RealmId> {
        self.author
    }
}

/// The realm whose lookers a scope is for; none for what a realm says to everybody.
pub(crate) fn child_of(scope: WindowScope) -> Option<RealmId> {
    match scope {
        WindowScope::Occupants => None,
        WindowScope::Child(child) => Some(child),
    }
}

/// Every window that this gateway holds open.
#[derive(Debug, Default)]
pub(crate) struct WindowBook {
    held: BTreeMap<WindowId, GatewayWindow>,
    /// One row for each window: its shard, the realm whose lookers it is for ([`child_of`]), its id.
    at: BTreeSet<(NodeId, Option<RealmId>, WindowId)>,
    /// The windows with no author yet, by their shard: a window for the lookers of a realm has its author from the first, so there is one
    /// at most for each shard. Empty but for the ticks round the prepare of a hand-over.
    nameless: BTreeMap<NodeId, WindowId>,
    /// When nobody spoke, of all computers that a window stands open on (F8-16a, rule 16).
    pub(crate) spoken: Spoken,
}

impl WindowBook {
    /// Hold `window` under `id`. The gateway mints each id once.
    pub(crate) fn open(&mut self, id: WindowId, window: GatewayWindow) {
        self.close(id);
        self.at.insert((window.shard, child_of(window.scope), id));
        if window.author.is_none() {
            self.nameless.insert(window.shard, id);
        }
        self.held.insert(id, window);
    }

    /// Let go of the window `id` with all that it heard.
    pub(crate) fn close(&mut self, id: WindowId) -> Option<GatewayWindow> {
        let window = self.held.remove(&id)?;
        self.at.remove(&(window.shard, child_of(window.scope), id));
        self.nameless.retain(|_, nameless| *nameless != id);
        Some(window)
    }

    /// ★ THE COMPUTER `shard` SERVES `realm` (F8-16a): its window that had no name yet has one from now on. A window that has
    /// its name keeps it.
    ///
    /// **Example.** The prepare of a hand-over opens a window on the computer of a hull that nobody at this gateway watches.
    /// The hull's own look comes with the first words of the window, and from that tick on the window is the hull's.
    pub(crate) fn names(&mut self, shard: NodeId, realm: RealmId) {
        let nameless = self.nameless.remove(&shard);
        let window = nameless.and_then(|id| self.held.get_mut(&id));
        window
            .into_iter()
            .for_each(|window| window.author = Some(realm));
    }

    /// The window that stands open on `shard` for the lookers of `child`, or for everybody; of two the one that opened first.
    fn open_at(&self, shard: NodeId, child: Option<RealmId>) -> Option<WindowId> {
        let place = (shard, child, WindowId(0))..=(shard, child, WindowId(u64::MAX));
        self.at.range(place).next().map(|(.., id)| *id)
    }

    /// The realm that the computer `shard` serves, where the window on which it speaks to everybody is open and has its name.
    pub(crate) fn realm_on(&self, shard: NodeId) -> Option<RealmId> {
        let said = self.open_at(shard, None)?;
        self.held[&said].author
    }

    /// ★ THE NEWEST TICK THAT THIS GATEWAY HEARD OF THE COMPUTER `shard` (F8-16a, rule 8), as its realm said it to everybody.
    pub(crate) fn newest_of(&self, shard: NodeId) -> Option<UniverseTick> {
        let said = self.open_at(shard, None)?;
        self.held[&said].ingest.newest()
    }

    /// What `shard` shows round `child`, where a window for it stands open.
    pub(crate) fn round(&self, shard: NodeId, child: RealmId) -> Option<window::View<'_>> {
        let id = self.open_at(shard, Some(child))?;
        Some(self.view(id))
    }

    /// ★ THE REALM OF THE WINDOW `id` AS THE LOOKERS OF THAT WINDOW READ IT (F8-17b, rule (n); [`window::View`]): by that window, and by the one on which the
    /// realm speaks to everybody. The plan wants the second one wherever it wants the first one, so it stands here for as long.
    pub(crate) fn view(&self, id: WindowId) -> window::View<'_> {
        let own = &self.held[&id];
        let said = self.open_at(own.shard, None);
        let said = said.expect("the realm speaks to everybody wherever one looks at it");
        window::View::new(&own.ingest, &self.held[&said].ingest)
    }

    /// ★ WHO STANDS IN THE REALM ITSELF HAS NO PLACE TO BE TOLD (F8-17b, rule (n)). So each tick that the realm said whole on the window `said` is a tick of
    /// the window of those who stand in it too, with no word of its own. So the beginning, the ticks and the settling of that window mean the same as those of a
    /// window round a child. Nothing happens where `said` is a looker's window itself.
    ///
    /// **Example.** A player stands on the home planet. The planet's computer says at tick 100 where its ships are, to everybody. The window of those who stand on
    /// the planet has tick 100 with that.
    pub(crate) fn passes_inside(
        &mut self,
        said: WindowId,
        at: UniverseTick,
        tuning: &WindowTuning,
    ) {
        let said = &self.held[&said];
        let realm = said.author.filter(|_| child_of(said.scope).is_none());
        let inside = realm.and_then(|realm| self.open_at(said.shard, Some(realm)));
        let inside = inside.and_then(|id| self.held.get_mut(&id));
        inside
            .into_iter()
            .for_each(|own| own.ingest.passes(at, tuning));
    }

    pub(crate) fn get_mut(&mut self, id: WindowId) -> Option<&mut GatewayWindow> {
        self.held.get_mut(&id)
    }

    /// Whether a window stands open on `shard` with this scope.
    pub(crate) fn holds(&self, shard: NodeId, scope: WindowScope) -> bool {
        self.open_at(shard, child_of(scope)).is_some()
    }

    /// Whether any window stands open on `node`: then the gateway itself asked it to speak.
    pub(crate) fn speaks(&self, node: NodeId) -> bool {
        let first = self.at.range((node, None, WindowId(0))..).next();
        first.is_some_and(|(shard, ..)| *shard == node)
    }

    /// ★ A PASS OVER EVERY WINDOW, in the order that they opened.
    pub(crate) fn all(&self) -> impl Iterator<Item = (WindowId, &GatewayWindow)> {
        crate::tally::made("a walk over the windows");
        self.held.iter().map(|(id, window)| (*id, window))
    }

    /// ★ A PASS OVER EVERY WINDOW, to change what they heard.
    pub(crate) fn all_mut(&mut self) -> impl Iterator<Item = &mut GatewayWindow> {
        crate::tally::made("a walk over the windows");
        self.held.values_mut()
    }

    pub(crate) fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether the index names each window once, at its own place, and nothing else.
    #[cfg(test)]
    pub(crate) fn index_is_exact(&self) -> bool {
        let made = self.held.iter();
        let made = made.map(|(id, w)| (w.shard, child_of(w.scope), *id));
        self.at == made.collect()
    }
}

/// A window that is known to stand here.
impl std::ops::Index<&WindowId> for WindowBook {
    type Output = GatewayWindow;

    fn index(&self, id: &WindowId) -> &GatewayWindow {
        &self.held[id]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SYSTEM: RealmId = RealmId::System(7);
    const HULL: RealmId = RealmId::Planet(1);

    #[test]
    fn the_index_follows_each_open_and_each_close() {
        let (a, b) = (NodeId(10), NodeId(20));
        let round = WindowScope::Child(HULL);
        let mut book = WindowBook::default();
        assert_eq!(book.len(), 0);
        assert!(!book.speaks(a));
        book.open(
            WindowId(1),
            GatewayWindow::new(b, WindowScope::Occupants, SYSTEM),
        );
        book.open(WindowId(2), GatewayWindow::new(b, round, SYSTEM));
        assert!(!book.speaks(a), "the next window stands on another node");
        assert!(book.speaks(b));
        assert!(!book.speaks(NodeId(21)));
        assert!(book.holds(b, WindowScope::Occupants));
        assert!(book.holds(b, round));
        assert!(!book.holds(a, round));
        assert!(!book.holds(b, WindowScope::Child(SYSTEM)));
        assert!(book.index_is_exact());
        // A second window at one place: the place stays open until both are closed.
        book.open(WindowId(3), GatewayWindow::new(b, round, SYSTEM));
        assert_eq!(
            book.close(WindowId(2)),
            Some(GatewayWindow::new(b, round, SYSTEM))
        );
        assert!(book.holds(b, round));
        assert_eq!(book.close(WindowId(2)), None);
        // The same id again takes the place of the older window.
        book.open(WindowId(3), GatewayWindow::new(a, round, SYSTEM));
        assert!(!book.holds(b, round));
        assert!(book.holds(a, round));
        assert!(book.index_is_exact());
        let ids: Vec<WindowId> = book.all().map(|(id, _)| id).collect();
        assert_eq!(ids, [WindowId(1), WindowId(3)]);
        assert_eq!(book.all_mut().count(), 2);
        assert_eq!(book[&WindowId(3)].author(), Some(SYSTEM));
        assert_eq!(book[&WindowId(3)].shard(), a);
        assert_eq!(book[&WindowId(3)].scope(), round);
        assert!(book.get_mut(WindowId(9)).is_none());
    }

    /// ★ G-NAMELESS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 11): a window on a computer whose realm nobody
    /// knows takes its name once, and only such a window does. A computer is heard by any window on it, from a tick on.
    #[test]
    fn a_window_that_opened_with_no_name_takes_one_once() {
        let (a, b) = (NodeId(10), NodeId(20));
        let own = WindowScope::Occupants;
        let mut book = WindowBook::default();
        book.open(WindowId(1), GatewayWindow::new(a, own, None));
        book.open(WindowId(2), GatewayWindow::new(b, own, SYSTEM));
        assert_eq!((book.realm_on(a), book.realm_on(b)), (None, Some(SYSTEM)));
        assert_eq!(book.realm_on(NodeId(15)), None);
        book.names(b, HULL);
        book.names(NodeId(15), HULL);
        assert_eq!((book.realm_on(a), book.realm_on(b)), (None, Some(SYSTEM)));
        book.names(a, HULL);
        book.names(a, SYSTEM);
        assert_eq!(book.realm_on(a), Some(HULL), "the first name stays");
        // A window that closes with no name leaves nothing behind.
        book.close(WindowId(1));
        book.open(WindowId(3), GatewayWindow::new(a, own, None));
        book.close(WindowId(3));
        assert!(book.nameless.is_empty());
        assert_eq!(book.realm_on(a), None);
        // Heard: by what the realm says to everybody, up to its newest level. (★ RESTATED by F8-17b: before, by any window on the computer.)
        let round = GatewayWindow::new(b, WindowScope::Child(HULL), SYSTEM);
        book.open(WindowId(4), round);
        assert_eq!(book.newest_of(b), None, "no level came yet");
        let level = window::WindowLevel {
            at: UniverseTick(100),
            hop: None,
            rows: Vec::new(),
        };
        let tuning = window::WindowTuning::derive(5, 20);
        let mut hears = |id: u64| {
            let held = book.get_mut(WindowId(id)).expect("it is open");
            let _ = held.ingest.ingest_part(level.clone(), 0, 1, &tuning);
            [b, a, NodeId(30)].map(|node| book.newest_of(node))
        };
        assert_eq!(hears(4), [None; 3], "a word for the lookers in the hull");
        assert_eq!(hears(2), [Some(UniverseTick(100)), None, None]);
    }

    /// ★ G-PASSES (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128; written behind the control that found no gate): a tick that the realm said to
    /// everybody is a tick of the window of those who stand in it. A word for the lookers in a hull is none, and it passes nowhere else.
    ///
    /// **Example.** A player floats in System 7 beside the hull of a friend. A word of System 7 about where the hull is says nothing of the player's own
    /// window: that one has the ticks in which System 7 said where everybody is.
    #[test]
    fn g_passes_only_what_the_realm_said_to_everybody_is_a_tick_of_those_inside() {
        let shard = NodeId(20);
        let scopes = [
            WindowScope::Occupants,
            WindowScope::Child(SYSTEM),
            WindowScope::Child(HULL),
        ];
        let tuning = window::WindowTuning::derive(5, 20);
        let passes = |said: u64| {
            let mut book = WindowBook::default();
            for (id, scope) in (1..).zip(scopes) {
                book.open(WindowId(id), GatewayWindow::new(shard, scope, SYSTEM));
            }
            book.passes_inside(WindowId(said), UniverseTick(100), &tuning);
            [1, 2, 3].map(|id| book[&WindowId(id)].ingest.newest())
        };
        assert_eq!(passes(1), [None, Some(UniverseTick(100)), None]);
        assert_eq!([2, 3].map(passes), [[None; 3]; 2]);
        // Where nobody stands in the realm, there is no such window, and nothing happens.
        let mut book = WindowBook::default();
        let said = GatewayWindow::new(shard, WindowScope::Occupants, SYSTEM);
        book.open(WindowId(1), said);
        book.passes_inside(WindowId(1), UniverseTick(100), &tuning);
        assert_eq!(book[&WindowId(1)].ingest.newest(), None);
    }

    /// ★ G-WINDOW-WALKS (F8-15c, ruling PH83; the step 1 plan's §3.120 item 4): FOUR PLACES PASS OVER EVERY WINDOW, all
    /// of them once a tick or once a beat in the window lane: the windows that nobody wants any more, the keep-alives,
    /// the prune and the catalog of the picture pass. A pass that a session or a message starts would cost the sessions
    /// times the windows again: a new one makes this gate fail, and its place belongs into the index.
    #[test]
    fn g_window_walks_four_places_pass_over_every_window() {
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut walks: BTreeMap<String, usize> = BTreeMap::new();
        for folder in [src.clone(), src.join("gateway")] {
            let entries = std::fs::read_dir(folder).expect("the crate's sources");
            let paths = entries.map(|entry| entry.expect("a source file").path());
            for path in paths.filter(|path| path.extension().is_some_and(|kind| kind == "rs")) {
                let text = std::fs::read_to_string(&path).expect("a source file is text");
                let production = text.split("#[cfg(test)]").next().unwrap_or_default();
                let code = production
                    .lines()
                    .filter_map(|line| line.split("//").next());
                let walk = |line: &str| line.contains(".all()") | line.contains(".all_mut()");
                let count = code.filter(|line| walk(line)).count();
                let name = path.file_name().expect("a file has a name");
                walks.insert(name.to_string_lossy().into_owned(), count);
            }
        }
        // The unit tests of the gateway stand in a file of their own, whose module is declared under the test
        // configuration.
        let tests = walks.remove("tests.rs");
        assert!(
            tests.is_some_and(|walks| walks > 0),
            "the scan reads the sources"
        );
        walks.retain(|_, walks| *walks > 0);
        let lane = BTreeMap::from([("window_lane.rs".to_owned(), 4)]);
        assert_eq!(walks, lane, "[G-WINDOW-WALKS] the passes over every window");
    }
}
