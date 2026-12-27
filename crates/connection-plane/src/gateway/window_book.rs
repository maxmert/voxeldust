//! ★ THE GATEWAY'S OPEN WINDOWS (the physics track's F8-15c, ruling PH83; the step 1 plan's §3.120 item 3 (a)): the map
//! of the windows by their id, and one index of the places that they look at.
//!
//! THE PLACE of a window is the shard that it was opened on and what it asks for: all that the shard's realm shows its
//! occupants, or what it shows round one child. The derivation asks "is this place open?" for each place that a session
//! wants, and the dispatch asks "do I hold a window on this node?" for each message that comes. Before, each of those
//! questions searched all the windows.
//!
//! **Example.** 1 000 pilots fly in 1 000 hulls of System 7: about 2 000 windows stand open. Each pilot's input asks
//! whether its sender is a shard: a look at one place of the index, and no walk over 2 000 windows, 20 times a second
//! for each pilot.
//!
//! Only [`WindowBook::open`] and [`WindowBook::close`] change which windows stand here, and each of them keeps the
//! index. A window's place and author are fixed when it opens. The few passes over every window go through
//! [`WindowBook::all`] and [`WindowBook::all_mut`], so each one has a name to find it by.

use std::collections::{BTreeMap, BTreeSet};

use vd_core::pose::RealmId;
use vd_core::{Fence, NodeId, UniverseTick};
use vd_wire::intershard::InteriorRelay;
use vd_wire::session_flow::{BodyStmt, WindowId, WindowScope};

use crate::window;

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
    author: RealmId,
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

/// The newest relayed batch about a child, as it came: the fence of the child's computer, the sealed statements and the
/// sealed interior.
pub(crate) type Relayed = (Fence, Vec<u8>, Vec<InteriorRelay>);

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
    /// A window that heard nothing yet.
    pub(crate) fn new(shard: NodeId, scope: WindowScope, author: RealmId) -> GatewayWindow {
        GatewayWindow {
            shard,
            scope,
            author,
            ingest: window::WindowIngest::default(),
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
        if held.is_none_or(|(fence, ..)| !relay.0.is_stale_against(*fence)) {
            waiting.relay = Some(relay);
        }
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

    /// The realm whose statements this window carries — [`WindowScope::Occupants`] ⇒ the realm
    /// the sessions stand in; [`WindowScope::Child`] ⇒ that child's PARENT (the hop author).
    pub(crate) fn author(&self) -> RealmId {
        self.author
    }
}

/// The child that a scope asks round; none for the realm's own occupants.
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
    /// One row for each window: its shard, the child that it asks round, its id.
    at: BTreeSet<(NodeId, Option<RealmId>, WindowId)>,
}

impl WindowBook {
    /// Hold `window` under `id`. The gateway mints each id once.
    pub(crate) fn open(&mut self, id: WindowId, window: GatewayWindow) {
        self.close(id);
        self.at.insert((window.shard, child_of(window.scope), id));
        self.held.insert(id, window);
    }

    /// Let go of the window `id` with all that it heard.
    pub(crate) fn close(&mut self, id: WindowId) -> Option<GatewayWindow> {
        let window = self.held.remove(&id)?;
        self.at.remove(&(window.shard, child_of(window.scope), id));
        Some(window)
    }

    pub(crate) fn get_mut(&mut self, id: WindowId) -> Option<&mut GatewayWindow> {
        self.held.get_mut(&id)
    }

    /// Whether a window stands open on `shard` with this scope.
    pub(crate) fn holds(&self, shard: NodeId, scope: WindowScope) -> bool {
        let child = child_of(scope);
        let place = (shard, child, WindowId(0))..=(shard, child, WindowId(u64::MAX));
        self.at.range(place).next().is_some()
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
        assert_eq!(book[&WindowId(3)].author(), SYSTEM);
        assert_eq!(book[&WindowId(3)].shard(), a);
        assert_eq!(book[&WindowId(3)].scope(), round);
        assert!(book.get_mut(WindowId(9)).is_none());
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
