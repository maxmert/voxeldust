//! THE WINDOW LANE's composition engine (`docs/design/window_lane.md` §2.6; owner-approved
//! 2026-08-15/16, five-topic walk §4.5). The gateway stacks each observer's chain of attested
//! window statements at ONE universe tick and produces the composed picture.
//!
//! It landed in Slice B measured against the old inter-realm lanes and shipped to nobody; the
//! Slice-C1 flag day made its output the client's scene feed; Slice C2 deleted the lanes it was
//! measured against, and the shadow-parity comparator retired with them (its measurement ran and
//! is recorded in D-WINDOW-1). This is now the ONLY place a picture is composed.
//!
//! STRUCTURAL GUARDS (§2.6.1), where each lives:
//! 1. Dependency gate — this crate carries NO normal `vd-physics` edge (pinned by
//!    `tests/tests/crate_isolation.rs::the_window_composer_cannot_name_a_motion`): the composer
//!    is structurally unable to evaluate a placement or generate a world. Everything it folds is
//!    an attested statement from the statement's lawful author.
//! 2. Provenance gate — the composer consumes ONLY rows the Slice-A ingest admitted
//!    (`on_window_row`: known window, roster-head sender, admissible body). No other write path
//!    into [`WindowIngest`] exists.
//! 3. No shard-bound sender — every function here takes rows and returns composed values; no
//!    outbox, no `InterShardFlow`, no handle that could produce one.
//! 4. Zero-state — all state lives on the gateway's windows ([`WindowIngest`] per open window)
//!    and sessions ([`ShadowScene`] per session); zero sessions close every window and drop every
//!    scene, so nothing global ever accumulates (the teardown test asserts it).
//! 5. AoI separation — the demand/AoI fold has no data path in here: membership arrives as the
//!    PARENT's shipped verdict ([`WindowIngest::members`]) and is never re-derived.
//!
//! THE SHEAR LAW (§2.6.3) is enforced by the type system this workspace already proves: every
//! fold runs through `vd_core::frame::transfer_frame` with per-hop [`PlacementBook`]s built at
//! exactly the common tick, so a mixed-tick fold is refused by `FrameError::InstantMismatch` —
//! never silently blended. The G-SHEAR unit half below includes the DELIBERATE mixed-tick compose
//! that MUST fail (anti-vacuity).

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use vd_core::Fence;
use vd_core::frame::{FrameError, FramePlacement, transfer_frame};
use vd_core::ids::UniverseTick;
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::RealmSnap;
use vd_wire::session_flow::{BodyStmt, HopRow, WindowId, WindowScope};

use crate::in_range::InRange;
use crate::look::{Look, LookTable, composed_bag};
use crate::still::StillChildren;

/// The ONE config home for every derived bound the composer uses (§2.6.7: "One `WindowTuning`
/// struct holds every derived bound — no magic numbers"). Every bound is the owner-law 3(a)
/// derivation — at least two cadence beats plus one tick, never a free literal — off the SAME
/// keep-alive beat the gateway already re-asserts windows on (`window_keepalive_cadence`), so the
/// subscriber, the holder's TTL and the composer's retention all breathe on one rhythm.
///
/// ★ AN AGE COUNTS WHAT CAME, NEVER A SILENCE (the physics track's F8-15e part (i), a second review's finding; ruling
/// PH83; the step 1 plan's §3.123). While every computer speaks, one level comes and one picture is made in each tick, and
/// the bounds are ticks. A computer that says nothing takes nothing back. So the age of a word counts the LEVELS of its
/// window that came since ([`WindowIngest::levels_ago`]), and the age of an old part of a picture counts the PICTURES that
/// were made since ([`HeldStratum::held_for`], [`PictureClock`]).
///
/// **Example.** The computer of the home planet hangs for two seconds under a player. Its next level comes at once, and
/// its looks some ticks later. Before, that level made the old looks two seconds old, so the planet went dark for those
/// ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowTuning {
    /// How many ticks behind its newest stamp a window's level ring retains (ring K = two
    /// beats + one): wide enough that one whole lost keep-alive of cross-shard arrival skew
    /// still leaves a common tick to fold at.
    pub ring_span_ticks: u64,
    /// How long a held stratum may hold before the dead-hop exit removes it (§2.6.4): the same
    /// 2-beats-+-1 confirmation window after which the shard side would have TTL-expired the fan. (In pictures.)
    pub hold_ttl_ticks: u64,
    /// THE ROSTER-LOSS CONFIRMATION WINDOW (§2.8's departure mirror): how long a SELF-LOOK — or a
    /// relayed interior level — may sit un-re-asserted before it is pruned and the realm is drawn
    /// no more. (In levels of its window.) Off the same beat, and sound because the
    /// keep-alive re-assert is what makes a statement arrive again: a shard re-served its whole
    /// body/relay set on every keep-alive `WindowOpen` (`vd_sim` `on_window_open`), so a statement
    /// missing for whole beats means the realm behind it stopped speaking — it tore down, or
    /// its relay holder TTL-expired.
    ///
    /// ★ THREE BEATS AND ONE TICK (the physics track's F8-13, ADDED after the review of its code; the step 1 plan's
    /// §3.114 item 9 (d)): a realm whose picture is at rest states it once in each beat, so when its shard stops, up to
    /// one beat is over already; the other two beats are for the stop itself, as when a picture came at each tick.
    ///
    /// Markers and charters are no part of it: each is the PARENT's word about a child, and the parent speaks.
    pub look_ttl_ticks: u64,
    /// The universe tick rate — seconds per tick for the closed-form advance of a HELD row
    /// (2026-09-05): time is seconds, the rate is a knob passed in, never a global constant.
    pub tick_hz: u32,
}

impl WindowTuning {
    /// Derive every bound from the one keep-alive beat (ticks). `beat` is already itself derived
    /// (`session_recheck_interval`, else tick-rate/2) — this only applies the 2-beats-+-1 law, and one beat more for
    /// the looks.
    #[must_use]
    pub fn derive(beat_ticks: u64, tick_hz: u32) -> WindowTuning {
        let two_beats_one = 2 * beat_ticks + 1;
        WindowTuning {
            ring_span_ticks: two_beats_one,
            hold_ttl_ticks: two_beats_one,
            look_ttl_ticks: two_beats_one + beat_ticks,
            tick_hz,
        }
    }
}

/// ONE per-tick unit of one window level, decoded once (§2.6.2 `WindowLevel`): the stamp, the
/// pre-inverted hop (Child-scope windows only) and the author's typed child rows.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowLevel {
    /// The one universe-tick stamp for everything inside (intra-level same-tickness is by
    /// construction — one message, one `at`).
    pub at: UniverseTick,
    /// "The author's own frame expressed in the hop child's frame at `at`" — pre-inverted BY the
    /// author (SL1's conversion-in-the-parent, hop by hop). `None` on an own-level window.
    pub hop: Option<HopRow>,
    /// The author's direct children that move, at `at`, in the author's own frame. In a window's ring each one stands
    /// once, in the order of the realms; with the children that do not move they are the whole roster ([`Roster`]).
    pub rows: Vec<RealmSnap>,
}

/// ★ THE WHOLE ROSTER OF ONE LEVEL (S10; ★ KEPT APART by F8-15c, ruling PH83, the step 1 plan's §3.120 item 3 (e)): the
/// children that move, as the author's frame of the tick states them, then the children that did not move at that tick
/// ([`StillChildren`]). The two stand apart in the memory and are read as one.
///
/// Before, each level of each window took a copy of every child that does not move, and each copy searched all the rows
/// before it. MEASURED (release): 10 players beside 10 000 parked ships, 0.7 to 0.8 s for the frames of one tick.
///
/// A REALM THE LEVEL STATES WINS: a live row from the per-tick lane must never be shadowed by a stale static one.
///
/// **Example.** A player flies past 1 000 parked ships over a planet. The planet's frame of the tick names the player's
/// ship alone; the 1 000 rows stand once in the window, and each tick reads them there.
#[derive(Clone, Copy, Debug)]
pub struct Roster<'a> {
    level: &'a WindowLevel,
    still: &'a StillChildren,
}

impl<'a> Roster<'a> {
    /// The hop of the level.
    #[must_use]
    pub fn hop(&self) -> Option<&'a HopRow> {
        self.level.hop.as_ref()
    }

    /// Each row once: the movers, then each still child that is not among them. Both lists stand in the order of the
    /// realms, so one step through each of them finds every still child that also moves; the few that a later statement
    /// ended are looked up.
    pub fn rows(&self) -> impl Iterator<Item = RealmSnap> + 'a {
        let WindowLevel { at, rows, .. } = self.level;
        let mut movers = rows.iter().peekable();
        let still = self.still.standing(*at).filter(move |s| {
            while movers.next_if(|m| m.realm < s.realm).is_some() {}
            movers.peek().is_none_or(|m| m.realm != s.realm)
        });
        let stood = self.still.stood(*at);
        let stood = stood.filter(|s| row_in(rows, s.realm).is_none());
        rows.iter().copied().chain(still).chain(stood)
    }

    /// The row of `realm`, if the author's roster names it.
    #[must_use]
    pub fn row_of(&self, realm: RealmId) -> Option<RealmSnap> {
        row_in(&self.level.rows, realm)
            .copied()
            .or_else(|| self.still.row_of(realm, self.level.at))
    }

    /// The author's own frame, as any of its rows states it: `None` where no row of the author is held.
    #[must_use]
    pub fn frame(&self) -> Option<FrameRef> {
        let mover = self.level.rows.first().map(|r| r.pose.frame);
        mover.or_else(|| self.still.frame())
    }
}

/// The row of `realm` in a list that stands in the order of the realms.
fn row_in(rows: &[RealmSnap], realm: RealmId) -> Option<&RealmSnap> {
    let found = rows.binary_search_by_key(&realm, |r| r.realm).ok();
    found.map(|i| &rows[i])
}

/// Why an ingested statement was refused (returned to the caller so every refusal is COUNTED,
/// never silent — the failure-mode table of §2.6.6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ingested {
    /// Stored (a level newer than, equal to — latest-wins re-delivery — or inside the ring): the
    /// tick's last missing part landed, or a part of a tick that is already whole.
    Applied,
    /// A part of a tick whose other parts are not all here yet (minor 35): held apart, never
    /// composed, until the tick is whole (`window_parts_held`).
    Partial,
    /// A frame stamped further behind the ring head than the derived span: refused
    /// (`window_level_refused`) — composing that far back would fold a past nobody else retains.
    BehindRing,
    /// A part numbered at or past its count, or whose count disagrees with an earlier part of the
    /// same tick: dropped (`window_parts_malformed`) — no count can make that tick whole.
    MalformedPart,
}

/// ONE TICK'S FRAME WHILE ITS PARTS ARRIVE (minor 35, owner-approved 2026-09-27 under SL6 — the far
/// planets that blink): the count every part of the tick states, the part numbers held so far, the
/// hop, and the parts' rows keyed by realm. Nothing composes it: it enters the ring only when it
/// holds every number below the count.
///
/// The rows are a LOOKUP by realm (SL9): a tick of many movers comes in many parts, and a list
/// searched for every arriving row costs the square of the movers every tick. MEASURED 2026-09-27
/// (release, one window, parts of ten rows): 16 000 movers assemble in 3.3 ms against 98.9 ms for
/// the list the older chunk merge searched, 4 000 in 1.2 ms against 9.4 ms. Latest-wins per realm,
/// as everywhere on this lane; the whole level lists them in realm order, the order the shard sends
/// them in.
#[derive(Clone, Debug, PartialEq)]
struct Assembly {
    parts: u32,
    held: BTreeSet<u32>,
    hop: Option<HopRow>,
    rows: BTreeMap<RealmId, RealmSnap>,
}

/// Merge a later statement of one stamp into the level held for it: a row already held is replaced
/// by its newer statement (latest-wins per realm — the re-delivery rule, per row), a row not yet
/// held is added at its place in the order of the realms, and the hop is taken from whichever statement carries it.
fn merge_into(held: &mut WindowLevel, level: WindowLevel) {
    if level.hop.is_some() {
        held.hop = level.hop;
    }
    for row in level.rows {
        match held.rows.binary_search_by_key(&row.realm, |r| r.realm) {
            Ok(i) => held.rows[i] = row,
            Err(i) => held.rows.insert(i, row),
        }
    }
}

/// Per-window ingest state (§2.6.2 `WindowState`'s data half): the level ring, the latest bodies
/// per subject, and the parent's shipped membership verdict. Held INSIDE the gateway's per-window
/// record, so closing the window drops it — zero windows, zero composer state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindowIngest {
    /// The level ring, ascending by stamp; retention = [`WindowTuning::ring_span_ticks`] behind
    /// the newest (K = 2 beats + 1, derived). ONLY WHOLE TICKS: a tick sent in parts enters it
    /// when its last part lands (minor 35).
    levels: VecDeque<WindowLevel>,
    /// ★ The ticks of the newest whole levels, ascending: what an age is counted in here ([`WindowIngest::levels_ago`]).
    /// One more than the longest age that is asked for ([`WindowTuning::look_ttl_ticks`]).
    heard: VecDeque<UniverseTick>,
    /// The ticks whose parts are still arriving (minor 35), by stamp — held apart from the ring,
    /// so nothing composes a tick that is missing a part. Retained on the ring's own span; a tick
    /// that never becomes whole is dropped by [`WindowIngest::expire_parts`].
    assembling: BTreeMap<UniverseTick, Assembly>,
    /// Latest `SelfLook` per subject (newest `authored_at` wins; only ever self-shipped — the
    /// Slice-A admission already refused everything else). ★ Each bag stands once in the gateway ([`LookTable`]).
    look_of: BTreeMap<RealmId, (UniverseTick, Arc<Look>)>,
    /// Latest `Marker` per direct child (same newest-wins).
    marker_of: BTreeMap<RealmId, (UniverseTick, Arc<Look>)>,
    /// ★ Latest `Charter` per direct child (ruling B140; same newest-wins): the charter the PARENT states about a child,
    /// spliced into the child's own look when a row is composed ([`composed_bag`]). Never pruned, as a marker: a static
    /// fact of the child, re-served on every keep-alive.
    charter_of: BTreeMap<RealmId, (UniverseTick, Arc<Look>)>,
    /// The realms in range as the author says them (SL7), ids only: it gates the looks and the relayed interiors, and
    /// the rows of the children that stand still. The rows of the movers are deliberately NOT filtered by it.
    range: InRange,
    /// The Q2 relay's per-child holdings on the PARENT's window (mesh minor 17; owner-approved
    /// 2026-08-16 — owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a
    /// per-child RING of relayed interior LEVELS (look_horizon.md §3.5 C4 — the child's own
    /// authored rows in its OWN frame; the newest is also the attested roster its relayed markers
    /// are vouched against), ascending by stamp, for each tick that the window's own ring holds
    /// ([`WindowIngest::ingest_relay_level`]). The ring is what lets the fold
    /// resolve a relay AT THE TICK THE CHAIN COMPOSED AT instead of demanding exact tick equality
    /// between two follower clocks (the D-WINDOW-6(2) root cause). The relayed BODY statements
    /// land in `look_of`/`marker_of` like every other admitted body (the §2.8 marker⇒look
    /// handover needs nothing new downstream).
    relay_levels: BTreeMap<RealmId, VecDeque<(UniverseTick, Vec<RealmSnap>)>>,
    /// The newest CHILD fence seen per relayed child — the zombie guard (a deposed incarnation's
    /// relay is refused; carried, never authorizing). Since look horizon slice 3 it also orders
    /// GRANDCHILD incarnations (the interior forward's fences land in the same per-realm map —
    /// it generalises unchanged, §3.5 C7).
    relay_fence: BTreeMap<RealmId, Fence>,
    /// Look horizon slice 3 (§3.4.5) — subjects whose OWN picture arrived through the sealed
    /// interior forward, stamped with the newest admitting `authored_at`: the third disjunct of
    /// [`scene_bag`]'s member test. The forward gate at the middle realm WAS the membership
    /// decision, so arrival is the verdict — no verdict ever crosses upward. Pruned on the same
    /// head-anchored TTL as the looks ([`WindowIngest::prune_stale`]), so a subject whose
    /// forwards stop goes together with its picture.
    interior_admitted: BTreeMap<RealmId, (UniverseTick, ())>,
    /// THE STATIC ROSTER (slice S10) — the author's direct children that DO NOT MOVE, stated ONCE on
    /// the reliable lane instead of riding every tick's frame (285 MB/s per subscriber at the target
    /// census, for bytes that never change).
    ///
    /// ★ EACH ONE ONCE, AND NEVER COPIED INTO A LEVEL (F8-15c, the step 1 plan's §3.120 item 3 (e); D-FO-7): a reader
    /// of a level asks for its [`Roster`], the one place that re-unites the two lanes.
    still: StillChildren,
    /// ★ WHAT THE LOOKS WERE LAST CHANGED AT (F8-15c, the step 1 plan's §3.120 item 3 (c)): one more with each change
    /// of what a picture reads here beside the poses — a look, a charter, the realms in range, a subject admitted
    /// through the interior forward. A session whose picture was made at this number, of the same realms, needs no
    /// second one ([`crate::scene::SentScene`]).
    looks_rev: u64,
    /// Nothing that [`WindowIngest::prune_stale`] can drop is older than this tick, so no pass runs before its cutoff
    /// passes it (F8-15c): a look is stated again at each keep-alive, and one pass in each of its lives is enough.
    oldest: UniverseTick,
}

impl WindowIngest {
    /// Ingest one attested WHOLE level — the older `WindowFrame` arm, which the gateway reads as a
    /// whole one-part frame: [`WindowIngest::ingest_part`] with part 0 of 1.
    pub fn ingest_frame(&mut self, level: WindowLevel, tuning: &WindowTuning) -> Ingested {
        self.ingest_part(level, 0, 1, tuning)
    }

    /// Ingest one attested part of one tick's frame (minor 35). ★ A TICK ENTERS THE RING ONLY WHOLE
    /// (owner-approved 2026-09-27 under SL6): a frame over the datagram budget arrives in parts,
    /// and before the parts named their place the gateway put the first part to land in the ring,
    /// so the composer built that tick's picture without the rows of a late or lost part — the far
    /// planets that blink. Now a part waits apart ([`Ingested::Partial`]) until the tick holds every
    /// number below its count, and the composer meanwhile folds the newest WHOLE tick.
    ///
    /// Example: the home star system's tick 900 comes in two parts, and the second one (the three
    /// largest planets) is late. Tick 900 waits apart; the picture stays on tick 899, with all nine
    /// planets, until the second part lands.
    ///
    /// A part of a tick already whole merges into it, latest-wins per row (the re-delivery rule). An
    /// out-of-order tick still inside the ring is inserted in stamp order (the common-tick fold wants
    /// it); a tick behind the ring is refused; a part whose number or count cannot make its tick
    /// whole is refused.
    pub fn ingest_part(
        &mut self,
        level: WindowLevel,
        part: u32,
        parts: u32,
        tuning: &WindowTuning,
    ) -> Ingested {
        if part >= parts {
            return Ingested::MalformedPart;
        }
        if let Ok(i) = self.levels.binary_search_by_key(&level.at, |l| l.at) {
            merge_into(&mut self.levels[i], level);
            return Ingested::Applied;
        }
        if self
            .head()
            .is_some_and(|head| level.at.0 + tuning.ring_span_ticks < head.0)
        {
            return Ingested::BehindRing;
        }
        let at = level.at;
        let slot = self.assembling.entry(at).or_insert_with(|| Assembly {
            parts,
            held: BTreeSet::new(),
            hop: None,
            rows: BTreeMap::new(),
        });
        if slot.parts != parts {
            return Ingested::MalformedPart;
        }
        slot.held.insert(part);
        if level.hop.is_some() {
            slot.hop = level.hop;
        }
        slot.rows
            .extend(level.rows.into_iter().map(|row| (row.realm, row)));
        // Every number below the count is held (each is < parts, so the count of numbers is the test).
        if slot.held.len() < parts as usize {
            return Ingested::Partial;
        }
        let whole = self
            .assembling
            .remove(&at)
            .expect("the tick's assembly was just filled");
        self.store_whole(
            WindowLevel {
                at,
                hop: whole.hop,
                rows: whole.rows.into_values().collect(),
            },
            tuning,
        );
        Ingested::Applied
    }

    /// Put one whole tick in the ring, in stamp order, and trim the ring to its span.
    fn store_whole(&mut self, level: WindowLevel, tuning: &WindowTuning) {
        let i = self.heard.partition_point(|heard| *heard < level.at);
        self.heard.insert(i, level.at);
        if self.heard.len() as u64 > tuning.look_ttl_ticks + 1 {
            self.heard.pop_front();
        }
        let i = self.levels.partition_point(|l| l.at < level.at);
        self.levels.insert(i, level);
        let new_head = self.levels.back().expect("a level was just stored").at.0;
        while self
            .levels
            .front()
            .is_some_and(|l| l.at.0 + tuning.ring_span_ticks < new_head)
        {
            self.levels.pop_front();
        }
        let oldest = new_head.saturating_sub(tuning.ring_span_ticks);
        self.still.trim(UniverseTick(oldest));
    }

    /// ★ THE TICK OF THE LEVEL THAT CAME `levels` LEVELS BEFORE THE NEWEST ONE (F8-15e part (i)): what was said before it
    /// is more than `levels` levels old. The ticks before the first level count as levels. None before the first level.
    ///
    /// **Example.** The computer of a planet says a level in each tick up to tick 100, hangs, and says the next one at tick
    /// 200. Three levels before that one comes tick 98, so a look of tick 99 is not older than three levels.
    #[must_use]
    pub fn levels_ago(&self, levels: u64) -> Option<UniverseTick> {
        let newest = self.heard.len().checked_sub(1)?;
        let held = newest.min(levels as usize);
        let before_the_first = levels - held as u64;
        let at = self.heard[newest - held].0;
        Some(UniverseTick(at.saturating_sub(before_the_first)))
    }

    /// How many of the newest levels were said between the ticks `after` and `before`, those two left out (F8-15e part
    /// (i)).
    #[must_use]
    pub fn levels_between(&self, after: Option<UniverseTick>, before: Option<UniverseTick>) -> u64 {
        let first = self.heard.partition_point(|at| Some(*at) <= after);
        let end = self.heard.partition_point(|at| Some(*at) < before);
        end.saturating_sub(first) as u64
    }

    /// The newest stamp this window heard, whole or in parts — the head both the ring and the
    /// ticks still assembling are retained against.
    fn head(&self) -> Option<UniverseTick> {
        let whole = self.levels.back().map(|l| l.at);
        let parted = self.assembling.keys().next_back().copied();
        whole.max(parted)
    }

    /// Drop every tick that is still missing a part and stands further behind the head than the
    /// ring's span: a tick that did not become whole in time never will be composed. Returns how many
    /// were dropped (`window_part_ticks_expired`) — each one is a tick whose picture the gateway
    /// withheld rather than draw a picture with realms missing.
    pub fn expire_parts(&mut self, tuning: &WindowTuning) -> u64 {
        let Some(head) = self.head() else {
            return 0;
        };
        let before = self.assembling.len();
        self.assembling
            .retain(|at, _| at.0 + tuning.ring_span_ticks >= head.0);
        (before - self.assembling.len()) as u64
    }

    /// THE DIGEST OF THE ROSTER THIS SUBSCRIBER HOLDS (S11), or `None` while it holds none.
    ///
    /// Stated back to the shard on every `WindowOpen`, so the shard compares a counter instead of
    /// guessing what was lost. **Folded by the SAME function the shard folds with**
    /// ([`vd_sim::stub::relay::statement_digest`]) over the SAME bytes — two spellings of one digest
    /// would make every keep-alive re-send the whole roster, which is the exact cost this removes.
    #[must_use]
    pub fn static_digest(&self) -> Option<u64> {
        self.still.digest()
    }

    /// Ingest the author's STATIC roster (slice S10) — stated once on the reliable lane, at the tick `authored_at`. It
    /// joins the roster of each level from that tick on, held or still to come, so a roster that arrives after a frame
    /// is not invisible until the next one; the levels before it keep the children that stood still then
    /// ([`StillChildren::hear`]).
    pub fn ingest_static_rows(&mut self, rows: Vec<RealmSnap>, authored_at: UniverseTick) {
        self.still.hear(rows, authored_at, &self.range);
    }

    /// The whole roster of `level`, one of this window's.
    #[must_use]
    pub fn roster_of<'a>(&'a self, level: &'a WindowLevel) -> Roster<'a> {
        Roster {
            level,
            still: &self.still,
        }
    }

    /// The whole roster at the tick `at`, if the ring retains it.
    #[must_use]
    pub fn roster_at(&self, at: UniverseTick) -> Option<Roster<'_>> {
        self.level_at(at).map(|level| self.roster_of(level))
    }

    /// What a picture reads here beside the poses was last changed at this number ([`crate::scene::SentScene`]).
    #[must_use]
    pub fn looks_rev(&self) -> u64 {
        self.looks_rev
    }

    /// [`WindowIngest::ingest_look`] for a test that asks for no sharing.
    #[cfg(test)]
    pub fn ingest_body(
        &mut self,
        subject: RealmId,
        stmt: &BodyStmt,
        authored_at: UniverseTick,
    ) -> bool {
        self.ingest_look(&mut LookTable::default(), subject, stmt, authored_at)
    }

    /// Ingest one attested `WindowBody`, its bag held once in `looks`. Newest `authored_at` wins; an older statement is
    /// refused (returned `false` so the caller counts `window_body_stale`).
    pub fn ingest_look(
        &mut self,
        looks: &mut LookTable,
        subject: RealmId,
        stmt: &BodyStmt,
        authored_at: UniverseTick,
    ) -> bool {
        let slot = match stmt {
            BodyStmt::SelfLook { .. } => &mut self.look_of,
            BodyStmt::Marker { .. } => &mut self.marker_of,
            BodyStmt::Charter { .. } => &mut self.charter_of,
        };
        if slot.get(&subject).is_some_and(|(at, _)| *at > authored_at) {
            return false;
        }
        let bag = match stmt {
            BodyStmt::SelfLook { bag } | BodyStmt::Charter { bag } => bag,
            BodyStmt::Marker { luma } => luma,
        };
        // The same words again (each keep-alive serves them again) change no picture.
        let look = looks.share(subject, bag);
        let said_before = slot
            .get(&subject)
            .is_some_and(|(_, held)| Arc::ptr_eq(held, &look));
        slot.insert(subject, (authored_at, look));
        self.looks_rev += u64::from(!said_before);
        self.oldest = self.oldest.min(authored_at);
        true
    }

    /// THE ROSTER-DRIVEN LOOK PRUNE (`docs/design/window_lane.md` §2.8's departure mirror, Slice D)
    /// — the handover run backwards. A realm that tore down stops stating its own look: the child
    /// stops relaying, the parent's holder TTL-expires it, and nothing re-serves it on the next
    /// keep-alive re-assert. Three whole beats later (+1 tick) its stored look is dropped here, and the realm is
    /// drawn no more ([`scene_bag`]). Relayed interior LEVELS age out on the same window for the same reason
    /// (a child ring whose NEWEST stamp lapsed is dropped whole).
    ///
    /// THE PRUNE CLOCK IS THE WINDOW'S OWN LEVELS (look_horizon.md §3.5 C6; ★ F8-15e part (i): their count, and not the
    /// ticks between them): staleness is the number of levels that came since ([`WindowIngest::levels_ago`]), never the
    /// gateway's own clock, so a gateway a few ticks adrift can never evict a stamp the ring itself would still retain,
    /// and a computer that hangs takes nothing back. A window with no level yet prunes nothing (nothing has been stated,
    /// so nothing can be stale).
    ///
    /// This is what keeps THE DRAW LAW honest across a round trip: without it, a realm's last look
    /// would sit in this store forever and the NEXT approach would draw the realm before its shard
    /// was running again — a body with no author, and a vacuous wake handover.
    ///
    /// Markers and charters are never pruned ([`WindowTuning::look_ttl_ticks`]). Returns
    /// `(looks pruned, relayed levels pruned)` for the two counters.
    pub fn prune_stale(&mut self, tuning: &WindowTuning) -> (u64, u64) {
        let Some(UniverseTick(cutoff)) = self.levels_ago(tuning.look_ttl_ticks) else {
            return (0, 0);
        };
        debug_assert!(self.oldest <= self.oldest_held(), "each door kept the age");
        if cutoff <= self.oldest.0 {
            return (0, 0);
        }
        let looks = prune_older_than(&mut self.look_of, cutoff);
        // Look horizon slice 3: the interior-admitted set ages out on the SAME window as the
        // looks — a subject whose forwards stopped loses its member disjunct together with its
        // picture.
        let admitted = prune_older_than(&mut self.interior_admitted, cutoff);
        self.looks_rev += looks + admitted;
        let before = self.relay_levels.len();
        self.relay_levels
            .retain(|_, ring| ring.back().is_some_and(|(at, _)| at.0 >= cutoff));
        let relays = (before - self.relay_levels.len()) as u64;
        self.oldest = self.oldest_held();
        (looks, relays)
    }

    /// The age of the oldest thing that [`WindowIngest::prune_stale`] can drop; the end of time where nothing is held.
    fn oldest_held(&self) -> UniverseTick {
        let stated = self.look_of.values().map(|(at, _)| *at);
        let admitted = self.interior_admitted.values().map(|(at, ())| *at);
        let relayed = self.relay_levels.values().flat_map(|ring| ring.back());
        let relayed = relayed.map(|(at, _)| *at);
        let all = stated.chain(admitted).chain(relayed);
        all.min().unwrap_or(UniverseTick(u64::MAX))
    }

    /// Hear one attested `WindowMembership`: who came into the range and who left it. The same list again, as each
    /// keep-alive brings it, changes nothing here, so no picture is made again for it.
    pub fn ingest_membership(&mut self, added: &[RealmId], removed: &[RealmId]) {
        if self.range.hear(added, removed) {
            self.still.judge(&self.range);
            self.looks_rev += 1;
        }
    }

    /// The level stamped exactly `at`, if the ring retains it.
    #[must_use]
    pub fn level_at(&self, at: UniverseTick) -> Option<&WindowLevel> {
        self.levels
            .binary_search_by_key(&at, |l| l.at)
            .ok()
            .and_then(|i| self.levels.get(i))
    }

    /// The newest retained stamp (`None` before the first frame).
    #[must_use]
    pub fn newest(&self) -> Option<UniverseTick> {
        self.levels.back().map(|l| l.at)
    }

    /// Is the newest tick this window heard still missing a part (minor 35)? Then the composer
    /// folds an older whole tick this pass; before minor 35 it folded the part, and the missing
    /// part's realms left the picture (`window_pictures_awaiting_parts`).
    #[must_use]
    pub fn awaiting_part(&self) -> bool {
        self.assembling.keys().next_back().copied() > self.newest()
    }

    /// ★ Whether a picture may be made of this window: it holds a level, and it said all that it says at its opening
    /// (F8-15e part (h), a review's finding). (A `Child(c)` window with a level IS the author's attested claim `author =
    /// parent(c)` — the chain extends only through confirmed hops, §2.6.2.)
    ///
    /// The author's levels come at each tick on one lane. What the children say of themselves, the list of the realms in
    /// range, the looks and last the still children come on another one, so the two come apart on their way. Before, a
    /// level alone was enough. A window that said one hold of levels and nothing of its still children counts too: nobody
    /// waits for good.
    ///
    /// **Example.** A pilot flies out of System 7 into the galaxy, and the gateway opens the galaxy's window. Its first
    /// level names no realm, because no star system moves. System 7 and System 8 come one tick later, with the still
    /// children. The pilot keeps the picture that they have for that tick.
    #[must_use]
    pub fn confirmed(&self, tuning: &WindowTuning) -> bool {
        let levels = self.heard.len() as u64;
        (levels > 0) & (self.still.is_heard() | (levels > tuning.hold_ttl_ticks))
    }

    /// Does the author's newest roster name `realm` as a direct child? THE stream-only child-set
    /// source for the marker admission (§2.6.2 deletes the seed-forest second source): the
    /// author's own attested full-roster rows, nothing else.
    #[must_use]
    pub fn rosters(&self, realm: RealmId) -> bool {
        let newest = self.levels.back().and_then(|l| row_in(&l.rows, realm));
        newest.is_some() || self.still.names(realm)
    }

    /// Each direct child that the author's newest roster names — THE stream-only child list every admission of a
    /// statement about a child reads (empty before the first roster: fail-closed). A child that stands on both doors
    /// comes twice.
    ///
    /// S10: the roster has two doors. A static child is vouched by the reliable roster even before any level lands; a
    /// mover by the newest level, as always. Consulting only the level would refuse a static child's statement as
    /// unvouched — silently, and only at real scale: a membership verdict that does not name the child keeps its row
    /// out of each later level (the physics track's F8-15a: the admission read the level alone, the park gate read
    /// both).
    pub fn rostered(&self) -> impl Iterator<Item = RealmId> + '_ {
        let newest = self.levels.back().into_iter().flat_map(|l| &l.rows);
        newest.map(|r| r.realm).chain(self.still.realms())
    }

    /// The realms in range, as the author says them.
    #[must_use]
    pub fn range(&self) -> &InRange {
        &self.range
    }

    /// Admit one relayed child fence (the Q2 zombie guard): `true` iff `fence` is not stale
    /// against the newest seen for `child` (records the new high-water on admit). A refusal is
    /// counted by the caller (`window_relay_stale`), never patched.
    pub fn admit_relay_fence(&mut self, child: RealmId, fence: Fence) -> bool {
        if self
            .relay_fence
            .get(&child)
            .is_some_and(|held| fence.is_stale_against(*held))
        {
            return false;
        }
        self.relay_fence.insert(child, fence);
        true
    }

    /// Store one relayed interior level for `child` into its RING (look_horizon.md §3.5 C4): a
    /// re-delivered stamp replaces (latest-wins per tick, as [`WindowIngest::ingest_frame`]), an
    /// out-of-order stamp is inserted in stamp order (the at-or-before resolution wants it), and a
    /// stamp older than a look may be is refused (`false`, counted by the caller).
    ///
    /// ★ THE RING HOLDS WHAT A FOLD CAN ASK FOR (the physics track's F8-13, CORRECTED after the second review of its
    /// code; the step 1 plan's §3.114 item 9 (g)): the newest level at or before the oldest tick that this window still
    /// holds, and each level after it, none more than [`WindowTuning::look_ttl_ticks`] behind the newest. A realm at rest
    /// sends its picture once in each beat, so the last picture before a stop can be older than the ring's span and
    /// still be the picture of each tick up to the next one. Before, each level more than the span behind the newest
    /// went, so the first new picture after a stop took the old one away.
    ///
    /// **Example.** The pictures of a parked ship come at ticks 100 and 125. The galaxy's own frame of tick 125 is still
    /// on its way, so the gateway composes tick 124 and draws the ship from its picture of tick 100.
    pub fn ingest_relay_level(
        &mut self,
        child: RealmId,
        at: UniverseTick,
        rows: Vec<RealmSnap>,
        tuning: &WindowTuning,
    ) -> bool {
        let window_head = self.levels.back().map(|level| level.at.0);
        self.oldest = self.oldest.min(at);
        let ring = self.relay_levels.entry(child).or_default();
        let Some((head, _)) = ring.back() else {
            ring.push_back((at, rows));
            return true;
        };
        if at.0 + tuning.look_ttl_ticks < head.0 {
            return false;
        }
        match ring.binary_search_by_key(&at, |(t, _)| *t) {
            Ok(i) => ring[i] = (at, rows),
            Err(i) => ring.insert(i, (at, rows)),
        }
        let new_head = ring.back().expect("a level was just stored").0.0;
        // The oldest tick that a fold of this window can ask for: the start of the window's own ring.
        let oldest_fold = window_head
            .map_or(new_head, |head| head.min(new_head))
            .saturating_sub(tuning.ring_span_ticks);
        while ring
            .front()
            .is_some_and(|(t, _)| t.0 + tuning.look_ttl_ticks < new_head)
            | ring.get(1).is_some_and(|(t, _)| t.0 <= oldest_fold)
        {
            ring.pop_front();
        }
        true
    }

    /// Every relayed live child this window currently holds a ring for (§2.6.5 step 4's raw
    /// material; the compose gates each by the membership verdict, never here).
    pub fn relayed_children(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.relay_levels.keys().copied()
    }

    /// C4's RESOLUTION: the relayed level for `child` stamped exactly `t`, else the NEWEST one
    /// stamped at-or-before `t`, else the OLDEST one that is held (`None` for a child with no relay).
    /// The at-or-before fallback costs ZERO positional error structurally (§3.7): the relay's
    /// ship trigger fingerprints the row VALUES, so an older stamp resolves only when the rows
    /// are byte-identical to the newest — different rows would have shipped.
    ///
    /// ★ A TICK BEFORE EACH LEVEL (F8-15e, a review's finding): the window heard of the child's inside only after that
    /// tick, and the inside stood there all the same. The fold moves each of its rows back by its own velocity, over a
    /// ring's span at most.
    ///
    /// **Example.** A player of this gateway came to the galaxy three ticks ago, and the galaxy's word of System 7's
    /// inside came one tick after its first frame. A pilot flies out of System 7 now, and the pilot's new picture stands
    /// at the tick of the old one, the first of the three. The ships of System 7 are in it, where they were then.
    #[must_use]
    pub fn relay_level_at(
        &self,
        child: RealmId,
        t: UniverseTick,
    ) -> Option<(UniverseTick, &[RealmSnap])> {
        let ring = self.relay_levels.get(&child)?;
        let known = ring.partition_point(|(at, _)| *at <= t);
        let level = ring.get(known.saturating_sub(1));
        level.map(|(at, rows)| (*at, rows.as_slice()))
    }

    /// Each relayed child with the level that speaks for the tick `t` ([`WindowIngest::relay_level_at`]).
    pub fn relayed_at(
        &self,
        t: UniverseTick,
    ) -> impl Iterator<Item = (RealmId, UniverseTick, &[RealmSnap])> + '_ {
        self.relayed_children().filter_map(move |child| {
            let level = self.relay_level_at(child, t);
            level.map(|(at, rows)| (child, at, rows))
        })
    }

    /// The relayed child's own attested roster (from its newest relayed level) — what its
    /// relayed MARKER statements are vouched against (empty before the first level: fail-closed,
    /// exactly like [`WindowIngest::rostered`]).
    #[must_use]
    pub fn relay_child_roster(&self, child: RealmId) -> BTreeSet<RealmId> {
        self.relay_levels
            .get(&child)
            .and_then(|ring| ring.back())
            .map(|(_, rows)| rows.iter().map(|r| r.realm).collect())
            .unwrap_or_default()
    }

    /// Record one subject admitted through the sealed interior forward (look horizon slice 3,
    /// §3.4.5): newest `authored_at` wins — the stamp is what the head-anchored prune ages out.
    pub fn admit_interior(&mut self, subject: RealmId, authored_at: UniverseTick) {
        let before = self.interior_admitted.len();
        let slot = self
            .interior_admitted
            .entry(subject)
            .or_insert((authored_at, ()));
        slot.0 = slot.0.max(authored_at);
        self.oldest = self.oldest.min(authored_at);
        self.looks_rev += (self.interior_admitted.len() - before) as u64;
    }

    /// Is `subject` currently admitted through the interior forward? — the third disjunct of
    /// [`scene_bag`]'s member test (§3.4.5: arrival through the membership-gated forward IS the
    /// middle realm's verdict; derived from bytes this gateway already opened, nothing crossed).
    #[must_use]
    pub fn interior_admitted(&self, subject: RealmId) -> bool {
        self.interior_admitted.contains_key(&subject)
    }

    /// The newest look bag stated about `subject`, if any (presence IS the draw law's gate).
    #[must_use]
    pub fn look_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.look_of.get(&subject).map(|(_, look)| look.bag())
    }

    /// The newest marker bag stated about `subject`, if any.
    #[must_use]
    pub fn marker_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.marker_of.get(&subject).map(|(_, look)| look.bag())
    }

    /// The newest charter bag `subject`'s parent stated about it (ruling B140), if any.
    #[must_use]
    pub fn charter_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.charter_of.get(&subject).map(|(_, look)| look.bag())
    }

    /// Every tick the ring currently retains, ascending (the common-tick fold's raw material).
    pub fn ticks(&self) -> impl Iterator<Item = UniverseTick> + '_ {
        self.levels.iter().map(|l| l.at)
    }
}

/// One row of the window catalog the chain derivation reads: a held window as (id, scope,
/// author, confirmed). Built by the gateway from its live window map — session/stream state
/// only, no world model (§2.6.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogRow {
    pub window: WindowId,
    pub scope: WindowScope,
    pub author: RealmId,
    /// Whether a picture may be made of the window ([`WindowIngest::confirmed`]) — a `Child(c)` window's levels ARE
    /// the author's attested parenthood claim; an unconfirmed hop never extends a chain.
    pub confirmed: bool,
}

/// ★ THE WINDOWS OF THE GATEWAY AS THE CHAINS READ THEM, found by realm (F8-15c, ruling PH83; the step 1 plan's §3.120
/// item 3 (a)). It is made once at each pass, and each chain asks it one question for each hop. Before, each hop of
/// each session's chain searched all the windows.
///
/// Where two windows would answer, the one that opened first does, as the search answered: an `Occupants` window by its
/// author; the first CONFIRMED `Child` window by its child.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Catalog {
    /// An author's own window.
    own: BTreeMap<RealmId, WindowId>,
    /// The hop above a child.
    hops: BTreeMap<RealmId, ChainHop>,
    /// The children whose hop is asked for and not confirmed yet.
    waiting: BTreeSet<RealmId>,
}

impl Catalog {
    /// The catalog of `rows`, which stand in the order of their windows.
    #[must_use]
    pub fn of(rows: &[CatalogRow]) -> Catalog {
        crate::tally::made("a catalog");
        let mut catalog = Catalog::default();
        for row in rows {
            let hop = ChainHop {
                window: row.window,
                author: row.author,
            };
            match row.scope {
                WindowScope::Occupants => {
                    catalog.own.entry(row.author).or_insert(row.window);
                }
                WindowScope::Child(child) if row.confirmed => {
                    catalog.hops.entry(child).or_insert(hop);
                }
                WindowScope::Child(child) => {
                    catalog.waiting.insert(child);
                }
            }
        }
        catalog
    }
}

/// One hop of a derived chain, leaf-first: `hops[0]` is the observer's own-level window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChainHop {
    pub window: WindowId,
    pub author: RealmId,
}

/// ★ THE WALK-ABOARD BLANK's guard (2026-09-04): is the FIRST lineage hop the chain does not
/// cover an OPEN, UNCONFIRMED window? The lineage runs root→leaf, the chain's hops leaf→root, so
/// `chain_hops` hops cover the lineage's last `chain_hops` realms; the next realm up is the
/// child whose `Child(child)` window must confirm before the chain can grow. `true` means that
/// window is in the catalog and not confirmed yet — the round trip is in flight and the swap is
/// worth deferring. `false` when the chain covers the lineage, when no such window exists (no
/// head resolved, a refused window) or when it is already confirmed (the chain grows this tick).
#[must_use]
pub fn hop_pending(lineage: &[RealmId], chain_hops: usize, catalog: &Catalog) -> bool {
    // Zero hops: the origin's OWN window is unconfirmed — the lane withholds before any swap, so
    // there is no hop to wait for here. Hops ≥ the lineage: covered (or longer) — nothing above.
    if (chain_hops == 0) | (chain_hops >= lineage.len()) {
        return false;
    }
    // `chain_hops` hops cover the lineage's last `chain_hops` realms; the highest covered realm
    // is the child whose `Child` window (authored by the realm above it) must confirm next.
    let next_child = lineage[lineage.len() - chain_hops];
    catalog.waiting.contains(&next_child)
}

/// A session's derived chain (§2.6.2): leaf→root, cycle-safe.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Chain {
    pub hops: Vec<ChainHop>,
    /// A cycle was met and the chain truncated there, fail-closed (`window_chain_cycle`).
    pub cycled: bool,
}

/// Derive one session's chain from SESSION LINEAGE + ATTESTED HOP ROWS ONLY: the leaf realm is
/// the session's own (its live sub names it), the own-level window is the `Occupants` window
/// authored by that realm, and each upward hop is a CONFIRMED `Child(current)` window — whose
/// received levels are the author's attested claim `author = parent(current)`. No seed table, no
/// world model. Cycle-safe: a repeated author truncates the chain and flags it.
#[must_use]
pub fn derive_chain(leaf: RealmId, catalog: &Catalog) -> Chain {
    crate::tally::made("a chain");
    let mut chain = Chain::default();
    let Some(own) = catalog.own.get(&leaf) else {
        return chain;
    };
    chain.hops.push(ChainHop {
        window: *own,
        author: leaf,
    });
    let mut visited: BTreeSet<RealmId> = BTreeSet::new();
    visited.insert(leaf);
    let mut current = leaf;
    while let Some(hop) = catalog.hops.get(&current) {
        if !visited.insert(hop.author) {
            chain.cycled = true;
            return chain;
        }
        chain.hops.push(*hop);
        current = hop.author;
    }
    chain
}

/// The fresh prefix of a chain and the tick it can fold at (§2.6.3/§2.6.4): the LONGEST leaf-first
/// prefix whose windows share a retained stamp, at the NEWEST such stamp. A window that cannot
/// serve any common tick starts the held strata (everything from its level upward holds).
#[must_use]
pub fn fresh_prefix(levels: &[&WindowIngest]) -> (usize, Option<UniverseTick>) {
    let Some(first) = levels.first() else {
        return (0, None);
    };
    let mut common: Vec<UniverseTick> = first.ticks().collect();
    if common.is_empty() {
        return (0, None);
    }
    let mut best = *common.last().expect("non-empty checked above");
    let mut prefix = 1;
    for ingest in &levels[1..] {
        let theirs: BTreeSet<UniverseTick> = ingest.ticks().collect();
        let next: Vec<UniverseTick> = common
            .iter()
            .copied()
            .filter(|t| theirs.contains(t))
            .collect();
        let Some(newest) = next.last().copied() else {
            return (prefix, Some(best));
        };
        best = newest;
        common = next;
        prefix += 1;
    }
    (prefix, Some(best))
}

/// One composed row: a realm's pose re-expressed in the ORIGIN frame at the fold's tick.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedRow {
    pub realm: RealmId,
    /// The row's HEAD — the realm's own frame (carried through from the authored row).
    pub frame: FrameRef,
    /// The TAIL — the origin frame; stamp explicit per row (§2.4 `SceneRow.pose`).
    pub pose: StampedPose,
    /// Which chain level authored this row (leaf = 0) — the per-stratum hold's partition key.
    pub stratum: usize,
    /// The HIERARCHY PARENT, carried explicitly from the fold that knows it (look_horizon.md
    /// §3.5 C1 — G-PARENT-TRUE): a child row's parent is its stratum's author; a chain BODY
    /// row's is one level up (`None` at the root); a RELAYED interior row's is the relayed
    /// child that authored it — which the retired chain-index derivation (`scene_parent`) got
    /// wrong, shipping the GRANDparent on every relayed row.
    pub parent: Option<RealmId>,
}

/// One fold's outcome: the composed rows plus every counted refusal the failure-mode table
/// (§2.6.6) names on the compose path. All counters are returned, never globally accumulated —
/// the CALLER owns the stats surface (guard 3: no handle out of the composer).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Composed {
    pub at: UniverseTick,
    /// Each composed realm once, in the order of the realms.
    pub rows: Vec<ComposedRow>,
    /// Rows refused by `FrameError::InstantMismatch` — the shear law firing (asserted 0 in the
    /// parity gate; deliberately driven nonzero by the G-SHEAR anti-vacuity unit).
    pub instant_refused: u64,
    /// Rows refused by `FrameError::RotationBeyondExactReach` (a rotated frame past the
    /// millimetre rotation reach — R2, the P10 trigger; real-scale addendum §A4.6).
    pub rotated_refused: u64,
    /// ★ FAR ROWS (owner 2026-09-04, "proceed with all"): rows the descent could not turn exactly
    /// into the origin's frame ([`FrameError::RotationBeyondExactReach`]) and whose author's frame
    /// is the SKY's — shipped in that frame instead, to be placed by the client from the sky anchor
    /// exactly as the star cloud is. Counted here, never refused.
    pub far_rows: u64,
    /// Rows refused by `FrameError::CrossTierCrossing` — a fold that could not re-state a distance in
    /// the unit it had to move to.
    ///
    /// ★ WHAT THIS COUNTS CHANGED AT S9, and it now counts something much rarer. It used to count
    /// EVERY fold between two frames that counted differently, because none of them worked. S9 makes
    /// them work, so what is left is the one case that cannot: a distance too wide to have a count in
    /// the finer unit at all — a galaxy-width separation asked for in millimetres. That is P10's
    /// trigger, and this is the row that would say it had arrived.
    ///
    /// ITS OWN ROW, not a share of another, under this file's own rule. Still 0 on every shipped path.
    pub cross_tier_refused: u64,
    /// Rows whose stated tail frame is not their level's frame (or an unknown-frame refusal from
    /// the fold) — alien, dropped, counted.
    pub alien_rows: u64,
    /// A level whose hop was absent/mismatched (or whose roster was empty, leaving its frame
    /// unstatable): the chain's fresh prefix was capped there.
    pub hop_invalid: u64,
    /// The §2.12 agreement measurement: how many chain-realm rows disagreed AT ALL (bit-level,
    /// position) with the hop-derived body pose for the same realm.
    pub dedup_disagree: u64,
    /// The measured bound of that agreement, in nanometres (max over the fold) — printed by the
    /// parity gate as the §2.12 "measured bound", never argued.
    pub dedup_max_dev_cells: u64,
    /// How many chain levels actually folded fresh (≤ the requested prefix — an invalid hop caps
    /// it). The exact-cadence pin reads folds where this equals the full chain length.
    pub fresh_levels: usize,
    /// §2.6.5 step 4 (Q2 = PARENT RELAY): relayed live-child interior rows COMPOSED into this
    /// fold — each mapped through `X_k ∘ placement(c)` at the fold's own tick (C4).
    pub relay_rows: u64,
    /// C5's split of the old `relay_unplaceable` aggregate (one bucket hid a structurally dead
    /// arm, which is why the D-WINDOW-6(2) question was unanswerable): the chain DESCENT below a
    /// relaying stratum could not be rebuilt at the fold's tick (a ring without the stamp / an
    /// invalid hop there) — dropped, counted, healed by the next fold.
    pub relay_descent_refused: u64,
    /// C5: a relayed child whose ring holds NO level at-or-before the fold's tick (only future
    /// stamps) — the oldest one stood in, moved back ([`WindowIngest::relay_level_at`]; before F8-15e the child's inside
    /// was not drawn at that tick). Since slice 4's
    /// churn measured it (2026-08-17): this is a FIRST-SERVICE transient — a ring that served a
    /// stamp keeps the newest level at or before each tick that its window holds
    /// ([`WindowIngest::ingest_relay_level`]; ★ CORRECTED by the physics track's F8-13, which
    /// made a quiet child's levels one beat apart), so it goes future-only again only after a
    /// silence longer than a look's life (`look_ttl_ticks`), when the child has left the picture
    /// already. The process gate bounds it by the windows opened (a re-served reliable relay can
    /// outrun one lost level datagram at a fresh window — §3.6's bounded, counted transient),
    /// never by a bare zero.
    pub relay_stamp_missing: u64,
    /// C5: a member child whose relay resolved but whose PLACEMENT row is missing from the
    /// stratum author's own level at the fold's tick (a roster race) — dropped, counted, healed
    /// by the author's next level.
    pub relay_unrostered: u64,
    /// C5 GAUGE (max): how many ticks away from the fold's tick a resolved relay's stamp sat (the
    /// fallback's declared skew — 0 when every relay resolves at T exactly).
    /// G-RELAY-STAMP bounds it by one beat.
    pub relay_stamp_skew_ticks: u64,
    /// The widest at-or-before skew a MOVING relayed row (velocity ≠ 0) was advanced over
    /// (2026-09-05): the measurement behind the ballistic advance — a static row's skew costs
    /// nothing, a mover's costs velocity × skew unless advanced.
    pub relay_moving_skew_ticks: u64,
    /// C5 GAUGE (max): the deepest relayed subject composed, in levels below the forwarding
    /// author (2 = a relayed child's own interior — the carrier's whole arity; anything greater
    /// is an implementation climb bug, §3.3.4's world-independent tripwire).
    pub relay_depth_max: u64,
    /// The fresh chain's frames, `[0]` the origin's, one per folded hop (owner ruling 2026-09-02
    /// R1): what [`place_sky_anchor`] lifts the origin's zero through.
    pub chain_frames: Vec<FrameRef>,
    /// The fresh chain's per-hop books, `[k]` anchored at `chain_frames[k + 1]` and stating where
    /// `chain_frames[k]` sits in it — the authored placements, as the hops carried them.
    pub chain_books: Vec<PlacementBook>,
    /// ★ THE SKY ANCHOR: the origin's own zero lifted into the sky's frame (the galaxy's), or
    /// `None` while the fresh chain does not reach that frame. Set by [`place_sky_anchor`].
    pub sky_anchor: Option<StampedPose>,
}

/// The position gap between two composed poses, in integer CELLS (per-axis Chebyshev max),
/// EXACT AT EVERY MAGNITUDE — re-expressed from nanometres at the cell activation (real-scale
/// addendum §A4.8 row 14): at a 2.25e15 m galaxy-radius magnitude a nanometre count is ~2.25e24 and
/// SATURATES `u64`, so the old gauge would have read a constant and the parity assertion on it
/// would have gone vacuous. The integer subtraction cannot saturate for sanitized poses; a
/// sub-cell (residual-only) disagreement reads 0 here and is caught bit-level by
/// `dedup_disagree` beside it — the pair of counters together keep "agreement is exactly zero"
/// a real measurement.
fn pos_dev_cells(a: &StampedPose, b: &StampedPose) -> u64 {
    let sep = a.pos.separation(b.pos, a.frame.tier());
    sep.cells_chebyshev().unsigned_abs()
}

/// THE FOLD (§2.6.5): compose the fresh prefix of one chain at exactly `t`, walking leaf→root
/// and mapping every level's rows (and every ancestor's own body) into the ORIGIN frame through
/// per-hop [`PlacementBook`]s built from the levels' own hop rows at `t`. Every step is
/// `transfer_frame` — the gateway inverts nothing, subtracts nothing, evaluates no motion; every
/// minus already happened in the lawful parent. Mixed-tick input is REFUSED row-by-row by
/// `InstantMismatch` (counted, dropped, never blended).
///
/// `levels[k]` must be the level stamped `t` of chain hop `k`; `prefix` bounds how far up the
/// walk goes (the caller's fresh prefix — everything above holds, §2.6.4).
#[cfg(test)]
#[must_use]
pub fn compose(
    origin: RealmId,
    origin_frame: FrameRef,
    t: UniverseTick,
    authors: &[RealmId],
    levels: &[&WindowLevel],
    prefix: usize,
    ingests: &[&WindowIngest],
) -> Composed {
    compose_in(
        origin,
        origin_frame,
        t,
        authors,
        &tests::rosters(levels, ingests),
        prefix,
        ingests,
        None,
        tests::TEST_TICK_HZ,
    )
}

/// [`compose`] with the SKY's frame named: a row the descent cannot turn exactly, authored in that
/// frame, rides as a FAR ROW in that frame ([`Composed::far_rows`]) instead of being refused.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compose_in(
    origin: RealmId,
    origin_frame: FrameRef,
    t: UniverseTick,
    authors: &[RealmId],
    rosters: &[Roster<'_>],
    prefix: usize,
    ingests: &[&WindowIngest],
    sky_frame: Option<FrameRef>,
    tick_hz: u32,
) -> Composed {
    let mut out = Composed {
        at: t,
        ..Composed::default()
    };
    let mut rows: BTreeMap<RealmId, ComposedRow> = BTreeMap::new();
    // The per-hop step books, index k mapping frame F_k -> F_{k-1}; frames[k] = level k's own
    // frame (F_0 = the origin's).
    let mut frames: Vec<FrameRef> = vec![origin_frame];
    let mut books: Vec<PlacementBook> = Vec::new();
    for (k, roster) in rosters.iter().enumerate().take(prefix) {
        if k > 0 {
            // The hop must exist, name the chain child below, and the level must state its own
            // frame (≥1 row — a Child-window author always rosters at least the hop child).
            let (Some(hop), Some(frame)) = (roster.hop(), roster.frame()) else {
                out.hop_invalid += 1;
                break;
            };
            if hop.child != authors[k - 1] {
                out.hop_invalid += 1;
                break;
            }
            // THE BOOK IS ANCHORED AT THE AUTHOR (owner ruling 2026-09-02 R1): it states where the
            // chain child sits in the author's frame, at the author's own step — the placement the
            // author authored (SL1 clause 1). Mapping DOWN through it is the one inversion, and it
            // happens in `transfer_frame` at the author's step, where a galaxy-scale distance still
            // has a lattice count. The pre-inverted book this replaced was anchored at the CHILD,
            // and a galaxy's origin in a star system's millimetre step has none.
            books.push(PlacementBook::new(
                frame,
                t,
                vec![(frames[k - 1], hop.placement)],
            ));
            frames.push(frame);
        }
        // The ancestor's own body rides the SAME mapping path as the child rows (one code path,
        // one set of refusal arms — HR5): a synthetic first row at the author's frame origin
        // (INV-BODY-AT-ORIGIN). Level 0 has no body row — the origin never ships one (§2.4).
        let body_row = (k > 0).then(|| RealmSnap {
            realm: authors[k],
            frame: frames[k],
            pose: StampedPose::at_rest(frames[k], vd_core::glam::DVec3::ZERO, t),
        });
        for row in body_row.into_iter().chain(roster.rows()) {
            if row.pose.frame != frames[k] {
                out.alien_rows += 1;
                continue;
            }
            let pose = match map_down(&row.pose, &frames, &books, k) {
                Ok(pose) => pose,
                // ★ THE FAR ROW: too far to turn exactly, and stated in the sky's own frame — it
                // rides as stated, and the client places it from the sky anchor like a star.
                // Example: a neighbouring star system two light-years out, seen from a hull
                // turned thirty degrees off; its dot is exact in the galaxy's step, and the turn
                // happens where the star field's already does.
                Err(FrameError::RotationBeyondExactReach) if Some(frames[k]) == sky_frame => {
                    out.far_rows += 1;
                    row.pose
                }
                // ★ THE FAR ROW IN ANY OTHER FRAME (the star system's physics, ruling B136): turned through f64 for the
                // picture alone (`transfer_frame_for_picture`, about a millimetre at 30 AU) — a turning planet's
                // picture keeps its star system's outer planets, which the exact crossing refuses past 29.4 AU.
                Err(FrameError::RotationBeyondExactReach) => {
                    match map_down_for_picture(&row.pose, &frames, &books, k) {
                        Ok(pose) => {
                            out.far_rows += 1;
                            pose
                        }
                        Err(e) => {
                            count_refusal(&mut out, e);
                            continue;
                        }
                    }
                }
                Err(e) => {
                    count_refusal(&mut out, e);
                    continue;
                }
            };
            if row.realm == origin {
                // The origin never ships a row (§2.4) — but the row IS the agreement
                // measurement: the parent's placement for the origin, folded through the
                // pre-inverted hop, must land at the origin's own zero.
                let zero = StampedPose::at_rest(origin_frame, vd_core::glam::DVec3::ZERO, t);
                measure_agreement(&mut out, &pose, &zero);
                continue;
            }
            let stratum = k;
            // C1: the parent is carried EXPLICITLY from the fold that knows it — a child row
            // parents on its stratum's author; the author's own body row parents one level up
            // (a roster row can never name its own author: a realm is never its own child).
            let parent = if row.realm == authors[k] {
                authors.get(k + 1).copied()
            } else {
                Some(authors[k])
            };
            let composed = ComposedRow {
                realm: row.realm,
                frame: row.frame,
                pose,
                stratum,
                parent,
            };
            if let Some(existing) = rows.get(&row.realm) {
                // A chain author stated by BOTH its own hop-derived body and its parent's child
                // row: measure the §2.12 agreement, keep the parent's authored placement row.
                measure_agreement(&mut out, &existing.pose, &composed.pose);
            }
            rows.insert(row.realm, composed);
        }
        out.fresh_levels = k + 1;
    }
    out.chain_frames = frames;
    out.chain_books = books;
    // §2.6.5 STEP 4 (Q1 = YES-generic, Q2 = PARENT RELAY — §5 RULINGS, owner 2026-08-16): each
    // fresh stratum's RELAYED live-child interiors join the fold. A relayed row is the child's
    // OWN authored statement in its OWN frame (verbatim, sealed — the parent never re-stated
    // it). THE RESOLUTION IS AT THE FOLD'S OWN TICK (look_horizon.md §3.5 C4 / §3.7 — the
    // D-WINDOW-6(2) cure): the relay resolves at `t` with an at-or-before fallback (zero
    // positional error structurally — the ship trigger fingerprints row VALUES, so a stale
    // stamp implies byte-identical rows; the residual in-flight loss is bounded by the redrive
    // and DECLARED by the skew gauge), the stratum author's own level AT `t` supplies
    // `placement(c)` — exact, the level being composed — and the descent below runs at `t`,
    // where every fresh ring retains a stamp by construction. Rows carrying their level's own
    // stamp are re-stamped to `t` (that zero-error identity); an intra-level OFF-stamp row is
    // left as authored and refused by `InstantMismatch` (the shear law still has teeth). STEP 5
    // gates the interior by membership: a child beyond the stratum's shipped SL7 verdict draws
    // nothing (the flag day closed the beyond-visibility interiors fan for good).
    for k in 0..out.fresh_levels {
        // `.get`, not an index: the pure-fold units drive `compose` with bare levels and no
        // ingest state (relays then simply don't exist); the live caller always aligns the two.
        let Some(ingest) = ingests.get(k) else {
            continue;
        };
        // The way down from this stratum, made once for all its relayed children (F8-15c).
        let mut descent = None;
        for (child, r_at, crows) in ingest.relayed_at(t) {
            if authors.contains(&child) {
                continue; // a chain member's interior rides its own window, never a relay
            }
            if !ingest.range().names(child) {
                continue; // step 5: beyond visibility ⇒ tracked nowhere (lawful, uncounted)
            }
            out.relay_stamp_missing += u64::from(r_at > t);
            let descent =
                descent.get_or_insert_with(|| descent_at(origin_frame, authors, ingests, k, t));
            let Some((rframes, rbooks)) = descent.as_ref() else {
                out.relay_descent_refused += 1;
                continue;
            };
            // §3.7: the middle realm's placement comes from the stratum author's own level at
            // `t` — the very level this fold is composing. Exact, unaffected by the fallback.
            let Some(placement) = rosters[k].row_of(child) else {
                out.relay_unrostered += 1;
                continue;
            };
            let skew = t.0.abs_diff(r_at.0);
            out.relay_stamp_skew_ticks = out.relay_stamp_skew_ticks.max(skew);
            let c_frame = placement.frame;
            // The parent-authored placement of the relayed child, as the one hop book entry —
            // orientation/velocity carried from the authored row; angular velocity is not on the
            // level wire (`StampedPose` has no field for it), so a turning child's interior rows
            // lose `ω×r` in their velocity — registered (D-SPIN-1), positions and attitude exact.
            let hop_book = PlacementBook::new(
                rframes[k],
                t,
                vec![(
                    c_frame,
                    FramePlacement {
                        origin_cell: placement.pose.pos.cell(),
                        origin: placement.pose.pos.offset(),
                        velocity: placement.pose.vel,
                        orientation: placement.pose.orient,
                        angular_velocity: vd_core::glam::DVec3::ZERO,
                    },
                )],
            );
            for row in crows {
                if row.realm == origin {
                    // The origin never ships a row (§2.4) — a relayed statement naming it is
                    // dropped like the chain's own origin roster row (uncounted, lawful).
                    continue;
                }
                if row.pose.frame != c_frame {
                    out.alien_rows += 1;
                    continue;
                }
                // The at-or-before identity: a row stamped AT its level's own stamp is the same
                // row the child would state at `t` (fingerprint law, §3.7) and folds at `t`; a
                // row stamped OFF its level keeps its stamp and refuses below (anti-vacuity).
                // ★ A MOVING ROW IS ADVANCED OVER THE SKEW (2026-09-05, item 3): the fingerprint
                // identity holds for a row at rest, but a moon in orbit relayed one tick behind
                // the fold would draw velocity × skew behind its true place if it were only
                // re-stamped. The closed-form ballistic advance (Category A — the one lawful
                // cross-host re-advance) moves it by its own stated velocity over the skew; for a
                // row at rest, or a zero skew, it is the re-stamp exactly. The widest skew any
                // mover was advanced over is measured on `relay_moving_skew_ticks`. (A level newer than the fold moves
                // its rows back the same way, F8-15e.)
                if row.pose.vel != vd_core::glam::DVec3::ZERO {
                    out.relay_moving_skew_ticks = out.relay_moving_skew_ticks.max(skew);
                }
                let pose_in = if row.pose.universe_tick == r_at {
                    let dt_s = (t.0 as f64 - r_at.0 as f64) / f64::from(tick_hz);
                    row.pose
                        .advanced_ballistic(vd_core::glam::DVec3::ZERO, dt_s, t)
                } else {
                    row.pose
                };
                // ONE fallible pipeline, ONE refusal arm (HR5): the hop transfer feeds the chain
                // descent through `and_then`, so a refusal at either stage lands on the same
                // counted arm (a descent through a turned frame past the exact rotation reach is
                // refused there and rides as a far row, below).
                // The hop transfer lifts the relayed row into the relaying author's frame (exact
                // at the author's step); the chain descent then turns it down to the origin. A
                // descent refused for rotation from the SKY's frame rides as a far row in that
                // frame, like a direct row (2026-09-04).
                let lifted = match transfer_frame(&pose_in, rframes[k], &hop_book) {
                    Ok(p) => p,
                    Err(e) => {
                        count_refusal(&mut out, e);
                        continue;
                    }
                };
                let pose = match map_down(&lifted, rframes, rbooks, k) {
                    Ok(pose) => pose,
                    Err(FrameError::RotationBeyondExactReach) if Some(rframes[k]) == sky_frame => {
                        out.far_rows += 1;
                        lifted
                    }
                    Err(FrameError::RotationBeyondExactReach) => {
                        match map_down_for_picture(&lifted, rframes, rbooks, k) {
                            Ok(pose) => {
                                out.far_rows += 1;
                                pose
                            }
                            Err(e) => {
                                count_refusal(&mut out, e);
                                continue;
                            }
                        }
                    }
                    Err(e) => {
                        count_refusal(&mut out, e);
                        continue;
                    }
                };
                let composed = ComposedRow {
                    realm: row.realm,
                    frame: row.frame,
                    pose,
                    stratum: k,
                    // C1 (G-PARENT-TRUE): a relayed interior row's parent is the relayed CHILD
                    // that authored it — never the stratum's chain author.
                    parent: Some(child),
                };
                if let Some(existing) = rows.get(&row.realm) {
                    // A realm the chain already states (its parent's own child row) keeps the
                    // chain's placement; the relayed copy is the §2.12 agreement measurement.
                    measure_agreement(&mut out, &existing.pose, &composed.pose);
                    continue;
                }
                out.relay_rows += 1;
                // Depth below the forwarding author: a relayed child's interior sits at 2 — the
                // carrier's whole arity, by the type (`InteriorRelay`-shaped data has no deeper
                // field); the gauge is the world-independent climb tripwire (§3.3.4).
                out.relay_depth_max = out.relay_depth_max.max(2);
                rows.insert(row.realm, composed);
            }
        }
    }
    out.rows = rows.into_values().collect();
    out
}

/// ★ PLACE THE SKY (owner ruling 2026-09-02 R1): lift the origin's own zero UP the fresh chain,
/// hop by hop through the authored books, until the frame the star catalogue is stated in — the
/// galaxy's — and record the result on the fold as [`Composed::sky_anchor`]. The client places its
/// ONE star cloud by it and never rebuilds the cloud; parallax is the anchor moving.
///
/// Going up never runs out of lattice: each hop converts INTO the author's coarser step, and a
/// coarser step always has room. The lift is therefore infallible on the books the fold itself
/// built — every book speaks at the fold's tick, every frame in it is one the chain named, and the
/// origin's zero has no separation to rotate — so the frame core's refusal arms cannot fire here,
/// and an `expect` states that rather than a counter nobody could ever read.
///
/// `None` when the chain does not reach `sky_frame` (a hop unconfirmed, or the sky stated in a
/// frame this chain never climbs to): nothing is drawn rather than a wrong sky.
pub fn place_sky_anchor(out: &mut Composed, origin_frame: FrameRef, sky_frame: FrameRef) {
    let mut up = StampedPose::at_rest(origin_frame, vd_core::glam::DVec3::ZERO, out.at);
    out.sky_anchor = None;
    for (book, frame) in out.chain_books.iter().zip(out.chain_frames.iter().skip(1)) {
        up = transfer_frame(&up, *frame, book)
            .expect("a lift through the fold's own books, at the fold's own tick, only coarsens");
        if *frame == sky_frame {
            out.sky_anchor = Some(up);
            return;
        }
    }
}

/// The descent frames+books for strata `0..=k`, rebuilt AT `at` (a relayed interior's own
/// stamp): the identical walk [`compose`]'s main loop runs at T, refusing (`None`) when any
/// ring no longer retains `at` or a hop is invalid there — the caller counts one
/// `relay_descent_refused` and the child's next relay self-heals.
fn descent_at(
    origin_frame: FrameRef,
    authors: &[RealmId],
    ingests: &[&WindowIngest],
    k: usize,
    at: UniverseTick,
) -> Option<(Vec<FrameRef>, Vec<PlacementBook>)> {
    let mut frames = vec![origin_frame];
    let mut books = Vec::new();
    for j in 1..=k {
        let roster = ingests.get(j)?.roster_at(at)?;
        let hop = roster.hop()?;
        if hop.child != authors[j - 1] {
            return None;
        }
        let frame = roster.frame()?;
        books.push(PlacementBook::new(
            frame,
            at,
            vec![(frames[j - 1], hop.placement)],
        ));
        frames.push(frame);
    }
    Some((frames, books))
}

/// Map one pose from level `k`'s frame down to the origin frame, one `transfer_frame` per hop —
/// the pure composition of parent-authored, parent-inverted transforms via the frame core.
fn map_down(
    pose: &StampedPose,
    frames: &[FrameRef],
    books: &[PlacementBook],
    k: usize,
) -> Result<StampedPose, FrameError> {
    let mut pose = *pose;
    for j in (1..=k).rev() {
        pose = transfer_frame(&pose, frames[j - 1], &books[j - 1])?;
    }
    Ok(pose)
}

/// [`map_down`] for a picture's row past the exact rotation reach: every hop folded through f64
/// (`vd_core::frame::transfer_frame_for_picture`), never a crossing.
fn map_down_for_picture(
    pose: &StampedPose,
    frames: &[FrameRef],
    books: &[PlacementBook],
    k: usize,
) -> Result<StampedPose, FrameError> {
    let mut pose = *pose;
    for j in (1..=k).rev() {
        pose = vd_core::frame::transfer_frame_for_picture(&pose, frames[j - 1], &books[j - 1])?;
    }
    Ok(pose)
}

/// Drop every stamped entry older than `cutoff`, returning how many went. Generic over the stored
/// payload (a look is a TLV bag, a relayed level is typed rows) and deliberately BRANCHLESS per
/// HR5's generic-code discipline: the retain predicate is ONE comparison expression, so there is
/// no arm inside a generic body to leave uncovered in some monomorphization.
fn prune_older_than<T>(store: &mut BTreeMap<RealmId, (UniverseTick, T)>, cutoff: u64) -> u64 {
    let before = store.len();
    store.retain(|_, (at, _)| at.0 >= cutoff);
    (before - store.len()) as u64
}

/// Route one fold refusal onto its named counter (§2.6.6 — every class its own row, never a
/// shared bucket).
fn count_refusal(out: &mut Composed, e: FrameError) {
    match e {
        FrameError::InstantMismatch { .. } => out.instant_refused += 1,
        FrameError::RotationBeyondExactReach => out.rotated_refused += 1,
        FrameError::CrossTierCrossing(_) => out.cross_tier_refused += 1,
        FrameError::UnknownSourceFrame | FrameError::UnknownDestFrame => out.alien_rows += 1,
    }
}

/// Fold one agreement measurement (bit-level position) into the fold's counters.
fn measure_agreement(out: &mut Composed, a: &StampedPose, b: &StampedPose) {
    let dev = pos_dev_cells(a, b);
    out.dedup_max_dev_cells = out.dedup_max_dev_cells.max(dev);
    if a.pos != b.pos {
        out.dedup_disagree += 1;
    }
}

/// The two bags that a realm's look is made from: its own look and the charter that its parent stated about it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LookSources {
    pub own: Arc<Look>,
    pub charter: Option<Arc<Look>>,
}

/// Whether the picture draws `realm`: an author of the chain, a member that a window's verdict names, or a subject
/// whose own picture came through the interior forward ([`scene_bag`] says why).
fn is_drawn(realm: RealmId, authors: &[RealmId], ingests: &[&WindowIngest]) -> bool {
    authors.contains(&realm)
        || ingests.iter().any(|i| i.range().names(realm))
        || ingests.iter().any(|i| i.interior_admitted(realm))
}

/// The bags of the look that the picture shows of `realm`, from any window of the chain. `None` for a realm that the
/// picture does not draw: it is no member, or no window holds its look.
#[must_use]
pub fn look_sources(
    realm: RealmId,
    authors: &[RealmId],
    ingests: &[&WindowIngest],
) -> Option<LookSources> {
    if !is_drawn(realm, authors, ingests) {
        return None;
    }
    let own = ingests.iter().find_map(|i| i.look_of.get(&realm));
    let charter = ingests.iter().find_map(|i| i.charter_of.get(&realm));
    own.map(|(_, own)| LookSources {
        own: Arc::clone(own),
        charter: charter.map(|(_, charter)| Arc::clone(charter)),
    })
}

/// THE BAG SELECTION (§2.6.5 steps 5–6, LIVE since Slice C1): the TLV bag a composed row ships
/// with. A SELF-LOOK attaches iff one was received (only the realm itself can have shipped one —
/// admission) AND the realm passes the membership gate (`members` ∪ the chain authors ∪ the
/// interior-admitted subjects — §2.2: membership gates BODIES; the origin and its ancestors are
/// always drawn; look horizon slice 3's third disjunct is §3.4.5: a subject whose own picture
/// arrived through the membership-gated interior forward carries its middle realm's verdict in
/// the arrival itself). Else EMPTY: the realm is tracked but not drawn (a missing statement
/// means the thing is not drawn — THE DRAW LAW by absence of data).
#[must_use]
pub fn scene_bag(realm: RealmId, authors: &[RealmId], ingests: &[&WindowIngest]) -> Vec<u8> {
    let member = is_drawn(realm, authors, ingests);
    if member && let Some(look) = composed_look(realm, ingests) {
        return look;
    }
    // ★ No marker fallback (step 5, 2026-09-04): a realm that states no look is not drawn. A
    // marker a shard still stated is stored, admitted and never read — the store is a tombstone
    // that leaves with the wire arm's reservation.
    Vec::new()
}

/// ★ A REALM'S LOOK AS A CLIENT READS IT (ruling B140): its own look from any chain window, with the charter its PARENT
/// stated about it — from any chain window — spliced in ([`composed_bag`]). `None` when no window holds the realm's
/// look.
///
/// ★ THE SPECIFICATION of a picture's looks (F8-15c): [`crate::scene::SentScene`] keeps the looks that it made, and
/// each debug build compares them with this.
#[must_use]
pub fn composed_look(realm: RealmId, ingests: &[&WindowIngest]) -> Option<Vec<u8>> {
    let look = ingests.iter().find_map(|i| i.look_of(realm))?;
    let charter = ingests.iter().find_map(|i| i.charter_of(realm));
    Some(composed_bag(look, charter))
}

/// ★ HOW MANY PICTURES PASSED (F8-15e part (i)): one more with each picture of another tick. A computer that hangs makes
/// no picture, however often its last level is read, so nothing that is counted here grows old by its silence.
///
/// **Example.** The home planet's computer hangs, and a pilot steps down from a ship onto the planet. The gateway reads
/// the planet's last level twenty times a second, and it is one picture for all that time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PictureClock {
    passed: u64,
    /// The tick of the last picture.
    at: Option<UniverseTick>,
}

impl PictureClock {
    /// A picture of the tick `at` passes.
    pub fn passes(&mut self, at: UniverseTick) {
        self.passed += u64::from(self.at != Some(at));
        self.at = Some(at);
    }

    /// How many pictures passed.
    #[must_use]
    pub fn passed(&self) -> u64 {
        self.passed
    }
}

/// One stratum held at its last composed poses (§2.6.4): sky above the fault holds; each row
/// keeps its OLD stamp explicitly; a stratum dead past the derived TTL exits cleanly.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldStratum {
    pub author: RealmId,
    pub rows: Vec<ComposedRow>,
    /// The dead-hop clock: how many pictures were made since the stratum was put here. A time in which none was made is no
    /// part of its age (F8-15e part (i)).
    pub held_for: u64,
}

/// What one [`ShadowScene::advance`] did — every count returned to the caller's stats surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdvanceReport {
    pub epoch_bumped: bool,
    /// Strata that HELD this tick (counted per stratum per advance — `compose_hold_ticks`).
    pub holds: u64,
    /// Held strata removed by the dead-hop exit (`window_hop_dead`).
    pub dead_hops: u64,
    /// A would-be T rewind froze emission (`window_t_monotone_stalled`).
    pub stalled: bool,
    /// An origin swap DEFERRED this tick because the new chain does not cover the lineage yet
    /// (`window_origin_swap_deferred`) — the old picture stays. So waits a picture that stood still.
    pub swap_deferred: bool,
    /// An origin swap FORCED after a whole hold of deferral (`window_origin_swap_forced`).
    pub swap_forced: bool,
}

/// Per-session shadow scene: the chain identity, the origin marker (§2.7's epoch mechanics —
/// the crossing swap itself is Slice C1's client work), the held strata and the newest fresh fold.
/// Dropped with its session — zero sessions, zero scenes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShadowScene {
    /// The chain's author list, leaf→root — the chain identity whose change bumps the epoch.
    pub chain_authors: Vec<RealmId>,
    /// The origin marker: the realm the picture is composed in, and its epoch (bumps on every
    /// chain/origin change — §2.7).
    pub origin: Option<RealmId>,
    pub origin_epoch: u64,
    /// The monotone-T guard (§2.6.3): a would-be rewind freezes, counted, never re-emitted.
    pub last_t: Option<UniverseTick>,
    /// Strata above the fresh boundary, held at their last composed poses (old stamps explicit).
    pub held: Vec<HeldStratum>,
    /// ★ THE NEWEST FRESH FOLD, shared by every session that stands in the same realm (F8-15c, ruling PH83; the step 1
    /// plan's §3.120 item 3 (d)). A session kept each fold of one ring span, its own copy of each: 21 pictures, of
    /// which only the newest had a reader since the parity comparator went. **Example.** 1 000 players stand on the
    /// home planet: one fold a tick, and each player's session points at it.
    pub fold: Option<Arc<Composed>>,
    /// Did the chain cover the session's whole lineage when last derived? (Diagnostic: a chain
    /// that does not yet reach the root is composing a partial sky, and the composer says so.)
    pub chain_covers_lineage: bool,
    /// ★ THE WALK-ABOARD BLANK (2026-09-04, the eighteenth flight): the realm in which the next picture is to stand while
    /// the old one waits for it, and how many pictures of that realm were not taken because the new chain does not cover
    /// the lineage yet. Bounded, then the swap is forced ([`ShadowScene::advance_covering`]). (A tick with no new level of
    /// that realm does not count, F8-15e.) ★ The count belongs to that realm (F8-15e part (i), a second review's finding):
    /// the wait for another one is a new one.
    pub swap_waits: Option<(RealmId, PictureClock)>,
    /// ★ How many levels the player's own realm said between the last picture and the one that the pass brings, as the
    /// pass reads it off that realm's window ([`WindowIngest::levels_between`]): whether the realm was silent
    /// ([`ShadowScene::advance_covering`], F8-15e part (i)).
    pub own_levels: u64,
}

/// ★ A DEPARTED AUTHOR'S WHOLE SUBTREE (2026-09-04, the nineteenth flight: 12 → 9 → 12 boxes
/// inside one second at a hand-over). The rows an author drew at its stratum are its own body,
/// its direct children (their parent is the author), and — through a relayed interior — the
/// grandchildren whose parent is one of those children. The hold used to keep the first two and
/// drop the third, so a moon relayed through its planet blinked while the planets stayed. This
/// admits rows whose parent chain, inside the stratum, leads to the author (or that state no
/// parent — the root's own body), to a fixpoint bounded by the relay depth. Example: the hull
/// leaves System 7 for the galaxy; the system's stratum holds the star, the planets AND the moons.
#[must_use]
pub fn author_subtree(rows: &[ComposedRow], stratum: usize, author: RealmId) -> Vec<ComposedRow> {
    let mut admitted: BTreeSet<RealmId> = BTreeSet::from([author]);
    loop {
        let mut grew = false;
        for r in rows.iter().filter(|r| r.stratum == stratum) {
            let parent_admitted = r.parent.is_none_or(|p| admitted.contains(&p));
            if parent_admitted && admitted.insert(r.realm) {
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
    rows.iter()
        .filter(|r| (r.stratum == stratum) & admitted.contains(&r.realm))
        .cloned()
        .collect()
}

impl ShadowScene {
    /// Advance the scene by one gateway tick: bump the epoch on a chain/origin change, apply the
    /// monotone-T guard, roll holds/dead-hops, and take the fresh fold (if any).
    pub fn advance(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Composed>,
        tuning: &WindowTuning,
    ) -> AdvanceReport {
        self.advance_covering(origin, authors, fold.map(Arc::new), tuning, true, false)
    }

    /// [`advance`](Self::advance) told whether the chain COVERS the session's lineage. ★ THE
    /// HAND-OVER'S GAP (2026-09-04, pinned by the gateway's
    /// `a_hand_over_holds_the_departed_strata_until_the_new_hops_first_level_lands`): at a splice
    /// the new hop's window is unconfirmed, so the chain shrinks to the hops below it and every
    /// stratum the departed author drew was DROPPED — the planets vanished for the new window's
    /// round trip. While the chain does not cover the lineage, a departed author's stratum stays
    /// HELD at its last composed poses (the hold TTL still bounds it); the tick the chain is whole
    /// again it leaves. Example: the hull is handed from System 7 to the galaxy; System 7's planets
    /// keep drawing where they were until the galaxy's first level lands, then the galaxy's relay
    /// of System 7's interior takes over.
    ///
    /// ★ THE CHAIN IS WHOLE WHEN ITS PICTURE IS (F8-15e part (h), a review's finding): each window of it shares a tick with
    /// the others. Before, the part of a departed author went as soon as the new hop spoke. Example: the galaxy's words
    /// come three ticks before the hull's; for three ticks no picture can be made of the two, and System 7's planets went
    /// out for so long.
    ///
    /// ★ A PICTURE THAT STOOD STILL GOES ON WHOLE (F8-15e part (i), a second review's finding; ruling PH83). The player's
    /// own realm was silent for longer than one hold, or the session paused, and so no picture was made. The computers
    /// speak again one after the other, so the first new picture can hold the player's own realm alone. The old one stays
    /// as it was until the new one is whole, for as long as a look lives at most ([`WindowTuning::look_ttl_ticks`]: a
    /// computer that paused waits for its own head and then for the heads of its children, one beat for each). Then the
    /// new one is taken as it is, as at a swap. (Where ANOTHER computer of the chain hangs, the player's own realm goes on,
    /// and the part of the other one is held.)
    ///
    /// **Example.** The orchestrator is out for five seconds, and everything pauses. A pilot is in a hull over the home
    /// planet, and the planet's computer goes on half a second after the hull's. For that half second the pilot sees the
    /// planet, the star and the galaxy where they stood, and then all of them where they are. Before, they went and came
    /// back.
    pub fn advance_covering(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Arc<Composed>>,
        tuning: &WindowTuning,
        covers_lineage: bool,
        hop_pending: bool,
    ) -> AdvanceReport {
        let mut report = AdvanceReport::default();
        // The picture waits for this realm or for none: the wait for another one is over.
        self.swap_waits = self.swap_waits.filter(|(to, _)| *to == origin);
        let is_another = self.origin != Some(origin);
        let was_silent = |fold: &Arc<Composed>| {
            let still = |last: UniverseTick| fold.at.0.saturating_sub(last.0);
            let silent = |last| still(last).saturating_sub(self.own_levels);
            self.last_t
                .is_some_and(|last| silent(last) > tuning.hold_ttl_ticks)
        };
        if is_another | fold.as_ref().is_some_and(was_silent) {
            // ★ THE WALK-ABOARD BLANK (2026-09-04, the eighteenth flight, measured at the client:
            // 12 boxes → 1 → 12 across one 0.17 s sample the second the pilot stepped aboard the
            // hull). A player's crossing changes the ORIGIN, and the new chain's windows open only
            // now; the origin's own window lands first and the parent hop a few ticks later. A
            // swap onto that partial chain ships a level with the hull alone, the client forgets
            // every track of the old origin (they are positions in another frame), and the star,
            // the planets and the galaxy blank until the hop lands. So while an OLD picture exists
            // and the new chain does not cover the lineage, the swap is DEFERRED: the old scene
            // stays on the screen at its last composed poses, exactly as a held stratum does, for
            // at most one hold (the same 2-beats-+-1 window); then the swap is forced, counted.
            // The login has no old picture and swaps at once. Example: the pilot stands in
            // System 7 and walks through the hull's door; the star stays drawn while the hull's
            // window on System 7 confirms; the tick the chain is whole the picture swaps to the
            // hull's frame at the same universe tick (§2.7's same-T swap), and nothing blinks.
            // Only while the missing hop's window is OPEN AND UNCONFIRMED (`hop_pending`): a
            // lineage the windows can never cover (no head resolved, a refused window) swaps at
            // once, as before — nothing is coming that would be worth a wait.
            //
            // ★ THE PARTIAL SWAP LEVEL (2026-09-14, the boarding measurement). The chain may
            // COVER the lineage and the swap still ship a picture of ONE row. At a boarding the
            // origin's own window and the new hop's window are both newborn; their rings share
            // no stamp with the levels above them for a beat or two, so the fold's fresh prefix
            // stops at the leaf. The swap CLEARS the last fold and the hold, and the hold-filling
            // loop below reads `self.fold` — empty — so nothing stands in for the strata
            // the fold did not reach. The level then carries the hull alone, the client forgets
            // every other realm's ladder, and a pilot who walks aboard rebuilds a whole band of
            // ground from nothing. So a swap onto a fold that does not cover the chain is
            // deferred by the SAME rule and the SAME hold: the old picture stays until the fold
            // is whole, then the swap lands with every row in it. A fold that never becomes
            // whole is forced after one hold, exactly as a chain that never covers is.
            //
            // ★ ONLY A PICTURE TAKES THE PLACE OF A PICTURE (the physics track's F8-15e part (g), ruling PH83): with no
            // fold there is nothing to show but the realm's own name, at no tick. So a player who steps into a realm
            // whose computer says no level keeps the picture that they have, for as long as that takes. A login has no
            // picture, and is told its realm at once. Example: a hull's computer stops in the tick in which a pilot walks
            // aboard. The pilot sees the star system where it stood; before, after one hold, the hull alone in the dark.
            // THE HOLD COUNTS THE PICTURES (a review's finding): what a silent computer takes is no part of it, and its last
            // level is one picture, however often it is read ([`PictureClock`]). Example: that hull speaks again after ten
            // seconds, and the galaxy's window confirms three ticks later. The pilot's picture waits for the galaxy, and
            // does not show the hull alone for those ticks.
            let is_whole = |f: &Arc<Composed>| f.fresh_levels >= authors.len();
            let waits = (!covers_lineage & hop_pending) | !fold.as_ref().is_some_and(is_whole);
            let is_login = self.origin.is_none();
            let most = if is_another {
                tuning.hold_ttl_ticks
            } else {
                tuning.look_ttl_ticks
            };
            let none_yet = (origin, PictureClock::default());
            let (_, mut waited) = self.swap_waits.unwrap_or(none_yet);
            fold.iter().for_each(|fold| waited.passes(fold.at));
            if !is_login & waits & (waited.passed() <= most) {
                self.swap_waits = Some((origin, waited));
                report.swap_deferred = true;
                return report;
            }
            report.swap_forced = !is_login & waits;
            // A CROSSING: the picture's frame changed, so nothing previously composed is
            // expressible any more — reset whole (§2.7: the epoch bump is the client's
            // atomic-swap signal). A picture that stood still starts anew in the same frame.
            self.origin = Some(origin);
            self.chain_authors = authors.to_vec();
            self.origin_epoch += 1;
            self.fold = None;
            self.held.clear();
            self.last_t = None;
            report.epoch_bumped = true;
        } else if (self.chain_authors != authors) & (fold.is_some() | self.fold.is_none()) {
            // The chain changed under the SAME origin (a hop confirmed, or a dead level left):
            // the epoch still bumps (§2.7 — the composed level's shape changed), but every
            // already-composed row is still expressed in the SAME origin frame, so the last fold
            // stays.
            // ★ EACH AUTHOR OF THE OLD CHAIN KEEPS ITS PART until the new picture has it afresh, or is whole (see above).
            // The part is read by the author's place in the OLD chain: an author that stays can stand at another place in
            // the new one. Example: the galaxy was the third in the chain of a hull in System 7, and is the second one now.
            // (While there is a picture and no new one, the change waits: the client has nothing to learn from it.)
            if let Some(prev) = &self.fold {
                let old = self.chain_authors.iter().enumerate();
                let new_parts = old.filter(|(_, old)| !self.held.iter().any(|h| h.author == **old));
                let new_parts = new_parts.map(|(i, old)| HeldStratum {
                    author: *old,
                    rows: author_subtree(&prev.rows, i, *old),
                    held_for: 0,
                });
                let new_parts: Vec<HeldStratum> = new_parts.collect();
                self.held.extend(new_parts);
            }
            self.chain_authors = authors.to_vec();
            self.origin_epoch += 1;
            report.epoch_bumped = true;
        }
        let Some(fold) = fold else {
            // No common tick anywhere: the whole scene holds at its last composed picture —
            // counted per chain level, but ONLY once something was ever composed (a pre-first-
            // fold boot tick has nothing to hold; counting it would be noise, not a stall).
            if self.fold.is_some() {
                report.holds += authors.len() as u64;
            }
            return report;
        };
        if self.last_t.is_some_and(|last| fold.at < last) {
            report.stalled = true;
            return report;
        }
        if self.last_t == Some(fold.at) {
            // The same tick re-folded (no newer common stamp yet): nothing new to emit, not a
            // rewind — the scene holds it already.
            return report;
        }
        self.last_t = Some(fold.at);
        self.swap_waits = None;
        // Roll the held strata: freshly composed levels leave the hold; levels beyond the fresh
        // prefix (that were fresh before) enter it at their LAST composed rows.
        for h in &mut self.held {
            h.held_for += 1;
        }
        let fresh = fold.fresh_levels;
        let is_whole = covers_lineage & (fresh >= authors.len());
        self.held.retain(|h| {
            let place = authors.iter().position(|a| *a == h.author);
            place.map_or(!is_whole, |i| i >= fresh)
        });
        if let Some(prev) = &self.fold {
            for (i, author) in authors.iter().enumerate().skip(fresh) {
                if self.held.iter().any(|h| h.author == *author) {
                    continue;
                }
                // The author's OWN rows from the last fold: its body, its children and, through
                // a relay, their children (`author_subtree`). Never another author's rows that
                // happened to sit at this stratum before a splice re-numbered the chain.
                let rows: Vec<ComposedRow> = author_subtree(&prev.rows, i, *author);
                self.held.push(HeldStratum {
                    author: *author,
                    rows,
                    held_for: 0,
                });
            }
        }
        report.holds += (authors.len().saturating_sub(fresh)) as u64;
        // The dead-hop exit (§2.6.4): a stratum held past the derived TTL is removed cleanly.
        let ttl = tuning.hold_ttl_ticks;
        let before = self.held.len();
        self.held.retain(|h| h.held_for <= ttl);
        report.dead_hops += (before - self.held.len()) as u64;
        // ★ TWO OLD PARTS CAN NAME ONE REALM (F8-15e part (i), a second review's finding), and the first one's row is drawn
        // ([`ShadowScene::drawn_rows`]): so the parts of the chain's own authors come first, then the youngest. Example: a
        // hull flies out of System 7 with a shuttle behind it. The galaxy tells the shuttle, and its next level is late:
        // the shuttle stays where the galaxy told it, and not where System 7 did.
        self.held
            .sort_by_key(|h| (!authors.contains(&h.author), h.held_for));
        // ★ A HELD ROW KEEPS MOVING (2026-09-05, the twenty-first flight: *"when I approached the
        // Star, and then flew away a bit from it, it jumped to another position for a sec and
        // then turned back"*). A held row is a pose RELATIVE TO THE ORIGIN, and the origin — the
        // pilot's hull — keeps flying through the hold; a row frozen at its old relative pose rides
        // WITH the hull, and the client freezes a track at its newest sample (never coasts), so the
        // star moved with the ship for the hop's round trip and snapped back when the fresh row
        // landed. The composed row carries its relative velocity (the hop composed it), so the
        // hold advances every held row by that velocity to the fold's tick — the closed-form
        // ballistic advance, zero acceleration: Category A, the one lawful re-advance. A row at
        // rest relative to the origin is unchanged but for its stamp. The error is bounded by the
        // relative acceleration over the hold (a turn, a thrust change), never by the speed.
        for h in &mut self.held {
            for r in &mut h.rows {
                let dt_s = fold.at.0.saturating_sub(r.pose.universe_tick.0) as f64
                    / f64::from(tuning.tick_hz);
                r.pose = r
                    .pose
                    .advanced_ballistic(vd_core::glam::DVec3::ZERO, dt_s, fold.at);
            }
        }
        self.fold = Some(fold);
        report
    }

    /// THE DRAWN SET (LIVE since Slice C1): the newest fresh fold's rows plus every held
    /// stratum's rows — exactly what the composed level and the per-tick datagram carry (held
    /// rows keep their OLD stamps explicitly, §2.6.4: stale-by-declaration, never silently mixed).
    ///
    /// ★ EACH REALM ONCE (2026-09-04, the sixteenth flight: the owner's picture froze at warp). A
    /// departed author's held stratum carries that author's OWN body row, and the new hop's level
    /// rosters the same realm as a child row; a level naming one realm twice is malformed, the
    /// client refuses it and keeps its old epoch, and every later datagram is held — the picture
    /// stops. So the fresh fold's rows come first and a held row of a realm already listed is
    /// skipped: fresh beats held, a chain author's hold beats a departed author's.
    ///
    /// ★ A picture with no held stratum costs its rows alone (F8-15c): the fold names each realm once, in the order of
    /// the realms, so a held row looks itself up there, and only the held rows are counted in a set.
    pub fn drawn_rows(&self) -> impl Iterator<Item = &ComposedRow> + '_ {
        let fresh = self.fresh_rows();
        let mut seen: BTreeSet<RealmId> = BTreeSet::new();
        let held = self
            .held
            .iter()
            .flat_map(|h| h.rows.iter())
            .filter(move |r| composed_in(fresh, r.realm).is_none() && seen.insert(r.realm));
        fresh.iter().chain(held)
    }

    /// The drawn row of `realm`, as [`ShadowScene::drawn_rows`] holds it.
    #[must_use]
    pub fn drawn_row(&self, realm: RealmId) -> Option<&ComposedRow> {
        let mut held = self.held.iter().flat_map(|h| h.rows.iter());
        composed_in(self.fresh_rows(), realm).or_else(|| held.find(|r| r.realm == realm))
    }

    /// The rows of the newest fold.
    fn fresh_rows(&self) -> &[ComposedRow] {
        self.fold.as_deref().map_or(&[], |fold| &fold.rows)
    }

    /// Whether the picture is `fold` and nothing beside it: then every session that holds the same fold is told the
    /// same rows ([`vd_wire::channels::realm_datagram_tails`]).
    #[must_use]
    pub fn draws_only(&self, fold: &Arc<Composed>) -> bool {
        let same = self.fold.as_ref().is_some_and(|own| Arc::ptr_eq(own, fold));
        same & self.held.is_empty()
    }

    /// The newest fold's sky anchor (the origin in the sky's frame at that fold's tick), if the
    /// chain reached the sky's frame — what the per-tick datagram states to the client.
    #[must_use]
    pub fn sky_anchor(&self) -> Option<StampedPose> {
        self.fold.as_ref().and_then(|c| c.sky_anchor)
    }

    /// The newest fresh tick (`None` before the first fold).
    #[must_use]
    pub fn newest(&self) -> Option<UniverseTick> {
        self.fold.as_ref().map(|c| c.at)
    }
}

/// The row of `realm` in the rows of a fold, which stand in the order of the realms.
fn composed_in(rows: &[ComposedRow], realm: RealmId) -> Option<&ComposedRow> {
    let found = rows.binary_search_by_key(&realm, |r| r.realm).ok();
    found.map(|i| &rows[i])
}

#[cfg(test)]
mod tests {
    /// Flatten a composed pose to world metres (normalized lattice since the cell activation:
    /// `.offset()` raw is a sub-cell residual, never a position).
    fn pm(p: &StampedPose) -> DVec3 {
        p.pos
            .delta_m(vd_core::pose::LatticePos::default(), p.frame.tier())
    }

    use super::*;
    use vd_core::glam::{DQuat, DVec3};

    const T: UniverseTick = UniverseTick(100);

    fn sys() -> FrameRef {
        FrameRef::SystemSpace { system_seed: 7 }
    }
    fn planet() -> FrameRef {
        FrameRef::PlanetCentered { planet_seed: 7 }
    }
    /// The galaxy PARENT of the fixture chain — the galaxy shard hosts a System realm
    /// (`RealmId::System(GALAXY_SEED)`; `vd-bins` `world_roster`), so the fixture mirrors that.
    const GALAXY: RealmId = RealmId::System(0);
    fn galaxy() -> FrameRef {
        FrameRef::SystemSpace { system_seed: 0 }
    }
    fn tuning() -> WindowTuning {
        WindowTuning::derive(2, TEST_TICK_HZ) // beats of 2 ticks ⇒ span/ttl 5, cap 5×64
    }

    fn row(
        realm: RealmId,
        frame: FrameRef,
        tail: FrameRef,
        pos: DVec3,
        at: UniverseTick,
    ) -> RealmSnap {
        RealmSnap {
            realm,
            frame,
            pose: StampedPose::at_rest(tail, pos, at),
        }
    }

    fn level(at: UniverseTick, hop: Option<HopRow>, rows: Vec<RealmSnap>) -> WindowLevel {
        WindowLevel { at, hop, rows }
    }

    /// ★ THE TWO LANES RE-UNITE AT THE GATEWAY (slice S10; owner-approved 2026-08-27).
    ///
    /// The shard stopped putting a static child's row on the per-tick frame — at the target census that
    /// repetition costs 285 MB/s per subscriber for bytes that never change, and the 14.2 MB message
    /// does not fit a datagram at all. The roster now arrives ONCE on the reliable lane.
    ///
    /// Everything downstream — the compose fold, the marker admission's roster vouch, the confirmed
    /// gate — reads a level's rows and expects the FULL roster there. So the two are re-united HERE, and
    /// this pins all three consequences, each of which fails differently:
    #[test]
    fn a_static_roster_re_unites_with_every_level_and_a_mover_wins() {
        let mut ing = WindowIngest::default();
        let stat = row(
            RealmId::Planet(43),
            planet(),
            sys(),
            DVec3::new(9.0, 0.0, 0.0),
            T,
        );

        // (1) THE ROSTER VOUCH WORKS BEFORE ANY LEVEL LANDS. Without this a realm whose children are
        // all static would refuse every one of their markers as unvouched — silently, and only at real
        // scale, because today's fixtures have a mover in them.
        assert!(!ing.confirmed(&tuning()), "nothing stated yet");
        assert!(!ing.rosters(RealmId::Planet(43)));
        // ★ AN EMPTY INGEST STATES NOTHING HELD (S11). "I hold no roster" and "I hold a roster that
        // happens to be empty" must not be the same answer: the first has to be served, and a digest
        // over nothing would tell the shard this subscriber is already up to date, starving it for
        // ever.
        assert_eq!(
            ing.static_digest(),
            None,
            "nothing held is not a digest over nothing"
        );
        ing.ingest_static_rows(vec![stat], T);
        // ...and once a roster is held, the digest is Some, so the two cases really are distinct.
        let held = ing.static_digest().expect("a held roster has a digest");
        // It is the SAME fold the shard uses, over the SAME bytes. Two spellings of one digest would
        // make every keep-alive re-send the whole roster, which is the cost this removes.
        assert_eq!(
            held,
            vd_sim::stub::relay::statement_digest(
                &postcard::to_allocvec(&vec![stat]).expect("encodes")
            ),
        );
        assert!(
            !ing.confirmed(&tuning()),
            "a static roster alone is no picture"
        );
        assert!(
            ing.rosters(RealmId::Planet(43)),
            "vouched by the static lane"
        );

        // (2) A LEVEL ARRIVING AFTERWARDS CARRIES BOTH. The frame states only the mover; the composed
        // level must still hold the full roster, or a static child vanishes from the picture.
        let mover = row(
            RealmId::Planet(42),
            planet(),
            sys(),
            DVec3::new(1.0, 0.0, 0.0),
            T,
        );
        assert_eq!(
            ing.ingest_frame(level(T, None, vec![mover]), &tuning()),
            Ingested::Applied
        );
        let names: Vec<RealmId> = ing
            .roster_at(T)
            .expect("stored")
            .rows()
            .map(|r| r.realm)
            .collect();
        assert_eq!(names, vec![RealmId::Planet(42), RealmId::Planet(43)]);

        // (3) A MOVER WINS OVER A STALE STATIC ROW OF THE SAME REALM — the only way the two sets can
        // overlap, and the one that would freeze a moving child at an old position if it went the other
        // way. Drives the merge's "already stated" branch.
        let mut ing2 = WindowIngest::default();
        let stale = row(
            RealmId::Planet(42),
            planet(),
            sys(),
            DVec3::new(999.0, 0.0, 0.0),
            T,
        );
        ing2.ingest_static_rows(vec![stale], T);
        let live = row(
            RealmId::Planet(42),
            planet(),
            sys(),
            DVec3::new(1.0, 0.0, 0.0),
            T,
        );
        assert_eq!(
            ing2.ingest_frame(level(T, None, vec![live]), &tuning()),
            Ingested::Applied
        );
        let stored = ing2.roster_at(T).expect("stored");
        let stored: Vec<RealmSnap> = stored.rows().collect();
        assert_eq!(stored.len(), 1, "no duplicate row for one realm");
        assert_eq!(
            pm(&stored[0].pose),
            DVec3::new(1.0, 0.0, 0.0),
            "the LIVE row won"
        );

        // (4) A ROSTER ARRIVING AFTER A LEVEL reaches the levels already retained — otherwise a static
        // child would be invisible until the next frame, which on a static world is every frame.
        let mut ing3 = WindowIngest::default();
        let live = row(
            RealmId::Planet(42),
            planet(),
            sys(),
            DVec3::new(1.0, 0.0, 0.0),
            T,
        );
        assert_eq!(
            ing3.ingest_frame(level(T, None, vec![live]), &tuning()),
            Ingested::Applied
        );
        assert_eq!(ing3.roster_at(T).expect("stored").rows().count(), 1);
        ing3.ingest_static_rows(vec![stat], T);
        assert_eq!(
            ing3.roster_at(T).expect("stored").rows().count(),
            2,
            "a late roster back-fills the levels already held"
        );
    }

    /// ★ ONE STAMP, MANY STATEMENTS (2026-09-02). A later statement of a tick the ring already holds
    /// WHOLE — the older `WindowFrame` arm is read as a whole one-part frame, so a second one at the
    /// same tick is such a statement — folds into that one level: a realm the later statement
    /// re-states replaces the earlier one, a realm only the later statement names is added, and the
    /// hop is taken from whichever statement carries it. (Since minor 35 the PARTS of one tick
    /// assemble apart first: `a_tick_in_parts_enters_the_ring_only_whole`.)
    ///
    /// The pilot's hull holds two hundred stations, and a later statement of tick 12 carries where
    /// the hull sits in its parent. Lose that hop and the whole level refuses to fold, so the pilot
    /// sees nothing.
    #[test]
    fn many_chunks_at_one_stamp_fold_into_one_level_and_the_hop_is_taken_from_whichever_carries_it()
    {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        // Chunk one: no hop, one station.
        assert_eq!(
            ingest.ingest_frame(
                level(
                    T,
                    None,
                    vec![row(RealmId::Planet(7), planet(), sys(), DVec3::X, T)]
                ),
                &t
            ),
            Ingested::Applied
        );
        assert!(
            ingest.level_at(T).expect("the level is held").hop.is_none(),
            "the first chunk carried no hop"
        );
        // Chunk two: the hop, a newer statement of the same realm, and a realm not yet held.
        let carried = hop(RealmId::System(7), DVec3::new(4.0, 0.0, 0.0), DVec3::ZERO);
        assert_eq!(
            ingest.ingest_frame(
                level(
                    T,
                    Some(carried),
                    vec![
                        row(RealmId::Planet(7), planet(), sys(), DVec3::Y, T),
                        row(RealmId::Planet(9), planet(), sys(), DVec3::Z, T),
                    ]
                ),
                &t
            ),
            Ingested::Applied
        );
        let held = ingest.level_at(T).expect("the level is held");
        assert_eq!(
            held.hop.as_ref().map(|h| h.child),
            Some(RealmId::System(7)),
            "the hop is taken from the chunk that carried it"
        );
        assert_eq!(held.rows.len(), 2, "one replaced, one added");
        assert_eq!(
            held.rows
                .iter()
                .find(|r| r.realm == RealmId::Planet(7))
                .expect("the re-stated realm")
                .pose,
            row(RealmId::Planet(7), planet(), sys(), DVec3::Y, T).pose,
            "the later chunk's statement wins for a realm both name"
        );
        assert!(
            held.rows.iter().any(|r| r.realm == RealmId::Planet(9)),
            "and a realm only the later chunk names is added"
        );
        // ★ Chunk three names a realm that stands before the two held ones: the rows stay in the order of the realms,
        // so each search by a realm finds its row (F8-15c). A row at the end of the level would hide the rows beside
        // it.
        let first = row(RealmId::Planet(3), planet(), sys(), DVec3::X, T);
        assert_eq!(
            ingest.ingest_frame(level(T, None, vec![first]), &t),
            Ingested::Applied
        );
        let children = [3, 7, 9].map(RealmId::Planet);
        assert_eq!(ingest.rostered().collect::<Vec<_>>(), children);
        assert_eq!(children.map(|child| ingest.rosters(child)), [true; 3]);
    }

    /// ★ A TICK IN PARTS ENTERS THE RING ONLY WHOLE (minor 35, owner-approved 2026-09-27 under SL6 —
    /// the far planets that blink). The home star system sends tick 10 in two parts; until the
    /// second lands, nothing of tick 10 is composed and the window has no newest tick; when it
    /// lands, one level holds both parts' rows and the hop.
    #[test]
    fn a_tick_in_parts_enters_the_ring_only_whole() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        let at = UniverseTick(10);
        let carried = hop(RealmId::System(7), DVec3::new(4.0, 0.0, 0.0), DVec3::ZERO);
        assert_eq!(
            ingest.ingest_part(
                level(
                    at,
                    Some(carried),
                    vec![row(RealmId::Planet(7), planet(), sys(), DVec3::X, at)]
                ),
                0,
                2,
                &t
            ),
            Ingested::Partial
        );
        assert_eq!(ingest.newest(), None, "part of a tick is never a tick");
        assert_eq!(ingest.level_at(at), None);
        assert_eq!(ingest.ticks().count(), 0);
        assert!(!ingest.confirmed(&tuning()), "a part confirms nothing");
        assert!(!ingest.rosters(RealmId::Planet(7)), "nor vouches a child");
        assert!(ingest.awaiting_part());
        // The second part: the other planets. The tick is whole now.
        assert_eq!(
            ingest.ingest_part(
                level(
                    at,
                    Some(carried),
                    vec![
                        row(RealmId::Planet(8), planet(), sys(), DVec3::Y, at),
                        row(RealmId::Planet(9), planet(), sys(), DVec3::Z, at),
                    ]
                ),
                1,
                2,
                &t
            ),
            Ingested::Applied
        );
        assert_eq!(ingest.newest(), Some(at));
        assert!(!ingest.awaiting_part());
        let whole = ingest.level_at(at).expect("the whole tick");
        assert_eq!(
            whole.rows.iter().map(|r| r.realm).collect::<Vec<_>>(),
            vec![RealmId::Planet(7), RealmId::Planet(8), RealmId::Planet(9)]
        );
        assert_eq!(whole.hop.map(|h| h.child), Some(RealmId::System(7)));
        // The parts may land in any order: tick 11's second part first.
        let late = UniverseTick(11);
        assert_eq!(
            ingest.ingest_part(
                level(
                    late,
                    None,
                    vec![row(RealmId::Planet(9), planet(), sys(), DVec3::Z, late)]
                ),
                1,
                2,
                &t
            ),
            Ingested::Partial
        );
        assert_eq!(
            ingest.ingest_part(
                level(
                    late,
                    None,
                    vec![row(RealmId::Planet(7), planet(), sys(), DVec3::X, late)]
                ),
                0,
                2,
                &t
            ),
            Ingested::Applied
        );
        assert_eq!(
            ingest.level_at(late).map(|l| l.rows.len()),
            Some(2),
            "both parts, whatever the order"
        );
    }

    /// ★ THE BLINK, PINNED (the far planets that blink, 2026-09-27). The star system's tick 900
    /// comes in two parts, and the second one — the three planets with the largest seeds — is late.
    /// Before minor 35 the ring took the first part as tick 900, and the picture built from it had
    /// six planets; the next tick brought the three back. Now the newest WHOLE tick stays 899, with
    /// all nine, until the late part lands.
    #[test]
    fn a_late_part_leaves_the_picture_on_the_last_whole_tick() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        let planets = |at: UniverseTick, seeds: std::ops::Range<u64>| -> Vec<RealmSnap> {
            seeds
                .map(|s| row(RealmId::Planet(s), planet(), sys(), DVec3::X * s as f64, at))
                .collect()
        };
        let before = UniverseTick(899);
        let now = UniverseTick(900);
        for (part, seeds) in [(0u32, 1..7), (1, 7..10)] {
            let _ = ingest.ingest_part(level(before, None, planets(before, seeds)), part, 2, &t);
        }
        assert_eq!(
            ingest.ingest_part(level(now, None, planets(now, 1..7)), 0, 2, &t),
            Ingested::Partial
        );
        // What the composer reads this pass: the newest whole tick, with all nine planets.
        assert_eq!(ingest.newest(), Some(before));
        assert_eq!(
            ingest.level_at(before).map(|l| l.rows.len()),
            Some(9),
            "no planet leaves the picture"
        );
        assert!(
            ingest.awaiting_part(),
            "the pass is counted as one that waits"
        );
        assert!(
            ingest.rosters(RealmId::Planet(9)),
            "the late planets stay rostered"
        );
        // The late part lands: tick 900 is whole with all nine.
        assert_eq!(
            ingest.ingest_part(level(now, None, planets(now, 7..10)), 1, 2, &t),
            Ingested::Applied
        );
        assert_eq!(ingest.newest(), Some(now));
        assert_eq!(ingest.level_at(now).map(|l| l.rows.len()), Some(9));
    }

    /// A part that cannot make its tick whole is refused, and the tick keeps waiting for the parts
    /// that can: a number at or past its count, a count of zero, and a count that disagrees with an
    /// earlier part of the same tick.
    #[test]
    fn a_part_that_cannot_make_its_tick_whole_is_refused() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        let at = UniverseTick(10);
        let empty = || level(at, None, vec![]);
        assert_eq!(
            ingest.ingest_part(empty(), 2, 2, &t),
            Ingested::MalformedPart
        );
        assert_eq!(
            ingest.ingest_part(empty(), 0, 0, &t),
            Ingested::MalformedPart
        );
        assert!(
            !ingest.awaiting_part(),
            "a refused part leaves nothing waiting"
        );
        assert_eq!(ingest.ingest_part(empty(), 0, 2, &t), Ingested::Partial);
        assert_eq!(
            ingest.ingest_part(empty(), 1, 3, &t),
            Ingested::MalformedPart,
            "tick 10 is two parts, not three"
        );
        assert_eq!(ingest.newest(), None);
        assert_eq!(ingest.ingest_part(empty(), 1, 2, &t), Ingested::Applied);
        assert_eq!(ingest.newest(), Some(at));
    }

    /// A tick that never becomes whole expires on the ring's own span and is never composed; the
    /// head the span is read from is the newest stamp heard, whole or in parts; a part behind that
    /// head's span is refused like a level behind the ring.
    #[test]
    fn a_tick_missing_a_part_expires_on_the_ring_span() {
        let mut ingest = WindowIngest::default();
        let t = tuning(); // span 5
        assert_eq!(ingest.expire_parts(&t), 0, "nothing heard, nothing expires");
        let part0 = |at: u64| level(UniverseTick(at), None, vec![]);
        // Tick 10 loses its second part for good.
        assert_eq!(ingest.ingest_part(part0(10), 0, 2, &t), Ingested::Partial);
        assert_eq!(
            ingest.expire_parts(&t),
            0,
            "inside the span it may still land"
        );
        // Whole ticks carry the head to 15: tick 10 is still inside the span (10 + 5 >= 15).
        for at in 11..=15 {
            assert_eq!(ingest.ingest_part(part0(at), 0, 1, &t), Ingested::Applied);
        }
        assert_eq!(ingest.expire_parts(&t), 0);
        assert!(!ingest.awaiting_part(), "the newest tick heard is whole");
        // Head 16: tick 10 falls out of the span and is dropped undrawn.
        assert_eq!(ingest.ingest_part(part0(16), 0, 1, &t), Ingested::Applied);
        assert_eq!(ingest.expire_parts(&t), 1);
        assert_eq!(ingest.expire_parts(&t), 0, "once");
        assert_eq!(ingest.level_at(UniverseTick(10)), None);
        // Its late part is now behind the ring.
        assert_eq!(
            ingest.ingest_part(part0(10), 1, 2, &t),
            Ingested::BehindRing
        );
        // A tick still in parts moves the head too: a part at 30 puts tick 20 behind the ring.
        assert_eq!(ingest.ingest_part(part0(30), 0, 2, &t), Ingested::Partial);
        assert_eq!(
            ingest.ingest_part(part0(20), 0, 2, &t),
            Ingested::BehindRing
        );
        assert!(ingest.awaiting_part());
    }

    /// A static roster folds into a tick assembled from parts exactly once, when the tick is whole —
    /// and a mover a part states wins over the static row of the same realm.
    #[test]
    fn a_tick_assembled_from_parts_folds_the_static_roster_when_whole() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        let stat = row(
            RealmId::Planet(43),
            planet(),
            sys(),
            DVec3::new(9.0, 0.0, 0.0),
            T,
        );
        let moved = row(RealmId::Planet(44), planet(), sys(), DVec3::X, T);
        let older = row(RealmId::Planet(44), planet(), sys(), DVec3::Z, T);
        ingest.ingest_static_rows(vec![stat, older], T);
        let at = UniverseTick(T.0 + 3);
        assert_eq!(
            ingest.ingest_part(level(at, None, vec![]), 0, 2, &t),
            Ingested::Partial
        );
        assert_eq!(
            ingest.ingest_part(
                level(
                    at,
                    None,
                    vec![RealmSnap {
                        pose: StampedPose {
                            universe_tick: at,
                            ..moved.pose
                        },
                        ..moved
                    }]
                ),
                1,
                2,
                &t
            ),
            Ingested::Applied
        );
        let whole = ingest.roster_at(at).expect("the whole tick");
        let whole: Vec<RealmSnap> = whole.rows().collect();
        assert_eq!(whole.len(), 2, "the mover once, the static row once");
        let mover = whole
            .iter()
            .find(|r| r.realm == RealmId::Planet(44))
            .expect("the mover");
        assert_eq!(pm(&mover.pose), DVec3::X, "the part's live row wins");
        let folded = whole
            .iter()
            .find(|r| r.realm == RealmId::Planet(43))
            .expect("the static row");
        assert_eq!(folded.pose.universe_tick, at, "re-stamped at the tick");
    }

    /// The hop for a child sitting at `child_pos` in the author's frame, moving at `child_vel`:
    /// the authored placement itself (owner ruling 2026-09-02 R1 — nothing is pre-inverted).
    fn hop(child: RealmId, child_pos: DVec3, child_vel: DVec3) -> HopRow {
        HopRow {
            child,
            placement: vd_core::frame::FramePlacement::moving(child_pos, child_vel),
        }
    }

    /// ★ THE SKY ANCHOR IS THE ORIGIN LIFTED INTO THE GALAXY'S FRAME (owner decision 2, 2026-09-02).
    /// A star system a trillion galaxy cells from the galaxy's centre, at the real galaxy step: the
    /// lift places the origin's zero exactly at the hop's cell, a descent that would overflow the
    /// millimetre lattice is counted and does not stop the fold, and a chain that stops short of
    /// the galaxy states no anchor.
    #[test]
    fn the_sky_anchor_is_the_origin_lifted_to_the_galaxys_frame() {
        let galaxy_frame = FrameRef::GalaxySpace { galaxy_seed: 1 };
        let system_at = vd_core::frame::FramePlacement {
            origin_cell: vd_core::glam::I64Vec3::new(1_000_000_000_000, -7, 3),
            origin: DVec3::new(0.5, 0.0, 0.0),
            velocity: DVec3::ZERO,
            orientation: DQuat::IDENTITY,
            angular_velocity: DVec3::ZERO,
        };
        let parent_level = level(
            T,
            Some(HopRow {
                child: RealmId::System(7),
                placement: system_at,
            }),
            vec![row(RealmId::System(7), sys(), galaxy_frame, DVec3::ZERO, T)],
        );
        let fresh_leaf = level(T, None, vec![]);
        let mut out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &[&fresh_leaf, &parent_level],
            2,
            &[],
        );
        assert_eq!(out.fresh_levels, 2, "both levels folded");
        assert_eq!(out.chain_frames, vec![sys(), galaxy_frame]);
        assert_eq!(out.chain_books.len(), 1);
        place_sky_anchor(&mut out, sys(), galaxy_frame);
        let anchor = out.sky_anchor.expect("the chain reaches the galaxy");
        assert_eq!(anchor.frame, galaxy_frame);
        assert_eq!(
            anchor.pos.cell(),
            system_at.origin_cell,
            "the origin's zero IS the hop's cell"
        );
        assert_eq!(
            anchor.pos.offset(),
            system_at.origin,
            "residual carried exactly"
        );
        assert_eq!(anchor.universe_tick, T);
        // The sky stated in a frame this chain never climbs to: no anchor, nothing drawn.
        place_sky_anchor(&mut out, sys(), FrameRef::UniverseSpace);
        assert_eq!(out.sky_anchor, None);
    }

    #[test]
    fn the_tuning_is_the_two_beats_plus_one_law_and_one_beat_more_for_the_looks() {
        let t = WindowTuning::derive(10, TEST_TICK_HZ);
        assert_eq!(t.ring_span_ticks, 21);
        assert_eq!(t.hold_ttl_ticks, 21);
        // ★ CORRECTED (F8-13; the step 1 plan's §3.114 item 9 (d)): 21 before.
        assert_eq!(t.look_ttl_ticks, 31);
    }

    /// ★ G-RELAY-HITCH (the physics track's F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9
    /// (d), written before its run): the gateway's half. A realm at rest states its look and its inside once in each
    /// beat. Its shard stops for one second just before a beat: the gateway keeps the look, the inside and the inside's
    /// admission for one beat and one second and one tick more, and then lets all three go. That is 31 ticks at 20 Hz
    /// with a beat of 10 ticks, and 76 ticks at 50 Hz with a beat of 25. The level ring and the held stratum keep their
    /// own limit of two beats and one tick. Predicted before the cure: FAILS (21 and 51 ticks).
    ///
    /// **Example.** A player floats in the galaxy and looks at a cargo ship that is parked in System 7. System 7's
    /// computer stops for one second. The ship stays in the player's picture.
    #[test]
    fn g_relay_hitch_the_gateway_keeps_a_quiet_look_for_one_beat_and_one_second() {
        let (realm, child) = (RealmId::System(7), RealmId::Planet(7));
        let kept_for = |beat: u64, tick_hz: u32| {
            let t = WindowTuning::derive(beat, tick_hz);
            let mut ingest = WindowIngest::default();
            assert!(ingest.ingest_body(realm, &BodyStmt::SelfLook { bag: vec![1] }, T));
            ingest.admit_interior(realm, T);
            assert!(ingest.ingest_relay_level(child, T, Vec::new(), &t));
            let holds: Vec<[bool; 3]> = (0..=200)
                .map(|after| {
                    let head = UniverseTick(T.0 + after);
                    let _ = ingest.ingest_frame(level(head, None, Vec::new()), &t);
                    let _ = ingest.prune_stale(&t);
                    [
                        ingest.look_of(realm).is_some(),
                        ingest.interior_admitted(realm),
                        ingest.relayed_children().count() == 1,
                    ]
                })
                .collect();
            let last = |i: usize| holds.iter().rposition(|held| held[i]);
            (
                [last(0), last(1), last(2)],
                t.ring_span_ticks,
                t.hold_ttl_ticks,
            )
        };
        assert_eq!(
            [kept_for(10, 20), kept_for(25, 50)],
            [([Some(31); 3], 21, 21), ([Some(76); 3], 51, 51)],
            "(the last tick after its statement at which the gateway holds (the look, the admission, the inside), the \
             ring's span, the hold's limit), at 20 Hz and at 50 Hz"
        );
    }

    /// ★ G-RELAY-GAP (the physics track's F8-13, ADDED after the second review of its code; the step 1 plan's §3.114 item
    /// 9 (g), written before its run): the first new picture after a stop leaves no tick with no picture. A child's
    /// relayed level comes at tick 100, and the window's own frame at each tick after it. The next relayed level comes
    /// `gap` ticks later, for each gap up to a look's life (31 ticks at 20 Hz, 76 at 50 Hz). Then each tick that the
    /// window still holds has a relayed level at or before it, so a fold at any of them draws the child. A child that
    /// sends a level at each tick still costs one level for each tick of the window, and no more. Predicted before the
    /// cure: FAILS from a gap of 22 ticks at 20 Hz (21 ticks with no level) and of 52 ticks at 50 Hz (51 ticks).
    ///
    /// **Example.** A player floats in the galaxy and looks at a cargo ship that is parked in System 7. System 7's
    /// computer stops for 1.2 s. The first new picture comes one tick ahead of the galaxy's own frame, and the ship stays
    /// in the player's picture.
    #[test]
    fn g_relay_gap_the_first_new_picture_after_a_stop_leaves_no_tick_without_one() {
        let child = RealmId::Planet(7);
        let frames = |ingest: &mut WindowIngest, t: &WindowTuning, from: u64, to: u64| {
            for tick in from..=to {
                let _ = ingest.ingest_frame(level(UniverseTick(tick), None, Vec::new()), t);
                let _ = ingest.prune_stale(t);
            }
        };
        let bare = |ingest: &WindowIngest| {
            ingest
                .levels
                .iter()
                .filter(|l| {
                    let relayed = ingest.relay_level_at(child, l.at);
                    relayed.is_none_or(|(at, _)| at > l.at)
                })
                .count()
        };
        let read = |beat: u64, tick_hz: u32| {
            let t = WindowTuning::derive(beat, tick_hz);
            let gaps: Vec<(u64, usize)> = (1..=t.look_ttl_ticks)
                .map(|gap| {
                    let mut ingest = WindowIngest::default();
                    assert!(ingest.ingest_relay_level(child, T, Vec::new(), &t));
                    frames(&mut ingest, &t, T.0, T.0 + gap);
                    assert!(ingest.ingest_relay_level(
                        child,
                        UniverseTick(T.0 + gap),
                        Vec::new(),
                        &t
                    ));
                    (gap, bare(&ingest))
                })
                .filter(|(_, bare)| *bare > 0)
                .collect();
            let mut moving = WindowIngest::default();
            for tick in T.0..=T.0 + 200 {
                frames(&mut moving, &t, tick, tick);
                assert!(moving.ingest_relay_level(child, UniverseTick(tick), Vec::new(), &t));
            }
            (
                gaps.first().copied(),
                gaps.last().copied(),
                moving.relay_levels[&child].len(),
            )
        };
        assert_eq!(
            [read(10, 20), read(25, 50)],
            [(None, None, 22), (None, None, 52)],
            "(the first gap with a tick that has no picture and how many ticks, the last such gap, the levels held for a \
             child that sends one at each tick) at 20 Hz and at 50 Hz"
        );
    }

    #[test]
    fn a_look_that_stops_being_re_asserted_prunes_and_the_marker_stays() {
        // THE DEPARTURE MIRROR (§2.8), as a measurement. A live realm re-asserts its look on every
        // keep-alive beat; one that tore down stops. Past the derived roster-loss window its look
        // is dropped, and the realm is drawn no more.
        let t = tuning(); // look ttl 7 (★ CORRECTED by F8-13, §3.114 item 9 (d): 5 before)
        let subject = RealmId::System(7);
        let child = RealmId::Planet(7);
        let mut ingest = WindowIngest::default();
        // A window with NO level yet prunes nothing — there is no head to measure against (C6).
        assert_eq!(ingest.prune_stale(&t), (0, 0));
        assert!(ingest.ingest_body(
            subject,
            &BodyStmt::SelfLook {
                bag: vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell { r: 150.0 }),
            },
            UniverseTick(100),
        ));
        assert!(ingest.ingest_body(
            subject,
            &BodyStmt::Marker { luma: vec![9] },
            UniverseTick(100)
        ));
        assert!(ingest.ingest_relay_level(child, UniverseTick(100), Vec::new(), &t));
        // INSIDE the window (the ring's head at exactly look age + TTL): everything survives — a
        // live realm re-asserting one beat late is not a dead one. C6: the prune clock IS the
        // level ring's own head, never the gateway's clock.
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(107), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.prune_stale(&t), (0, 0));
        assert!(ingest.look_of(subject).is_some());
        assert_eq!(ingest.relayed_children().count(), 1);
        // ONE TICK PAST IT: the look and the relayed ring go; the marker stays, the parent's own word.
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(108), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.prune_stale(&t), (1, 1));
        assert_eq!(ingest.look_of(subject), None);
        assert_eq!(ingest.relayed_children().count(), 0);
        assert_eq!(ingest.marker_of(subject), Some(&[9u8][..]));
        // The stored marker is never read (step 5, 2026-09-04): the realm is tracked, not drawn.
        assert_eq!(scene_bag(subject, &[subject], &[&ingest]), Vec::<u8>::new());
    }

    /// A window that holds the look of System 7, its word by the interior forward and the inside of its planet, each said
    /// at the tick `at`.
    fn says_all(window: &mut WindowIngest, at: u64) {
        let (realm, at) = (RealmId::System(7), UniverseTick(at));
        let look = BodyStmt::SelfLook { bag: vec![1] };
        assert!(window.ingest_body(realm, &look, at));
        window.admit_interior(realm, at);
        assert!(window.ingest_relay_level(RealmId::Planet(7), at, Vec::new(), &tuning()));
    }

    /// The window hears the level of the tick `at`: whether it still holds the look, the word and the inside.
    fn holds_at(window: &mut WindowIngest, at: u64) -> [bool; 3] {
        let head = level(UniverseTick(at), None, vec![]);
        assert_eq!(window.ingest_frame(head, &tuning()), Ingested::Applied);
        let _ = window.prune_stale(&tuning());
        let realm = RealmId::System(7);
        [
            window.look_of(realm).is_some(),
            window.interior_admitted(realm),
            window.relayed_children().count() == 1,
        ]
    }

    /// ★ G-AGE, A COMPUTER THAT HANGS (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123;
    /// written before its run): what a computer said does not grow old while it says nothing. Its age counts the levels
    /// that came since. PREDICTED on the text before: FAILS at the first level after the silence (all three went).
    ///
    /// **Example.** The computer of the third planet hangs for two seconds. Its first level comes at once, and its looks
    /// come with its next beat, up to half a second later. The planet under the player stays drawn meanwhile.
    #[test]
    fn g_age_what_a_silent_computer_said_does_not_grow_old() {
        let life = tuning().look_ttl_ticks;
        let mut window = WindowIngest::default();
        says_all(&mut window, 100);
        // Three levels, ten lives of silence, and the levels that fill the life.
        let back = 102 + 10 * life;
        for at in (100..=102).chain(back..back + life - 2) {
            assert_eq!(holds_at(&mut window, at), [true; 3], "tick {at}");
        }
        assert_eq!(holds_at(&mut window, back + life - 2), [false; 3]);
    }

    /// ★ G-AGE, A COMPUTER THAT IS SLOW (F8-15e part (i); written before its run): each of its ticks takes as long as
    /// eight, and it says each word again at each of its own beats of two ticks. None of its words ever goes. PREDICTED on
    /// the text before: FAILS at the first level behind a beat.
    ///
    /// **Example.** Three hundred ships fight over the third planet, and its computer needs 0.4 s for a tick. The planet
    /// and all that stands on it stay drawn, and move at each of its ticks.
    #[test]
    fn g_age_the_words_of_a_slow_computer_stay() {
        let mut window = WindowIngest::default();
        for beat in 0..20 {
            let at = 100 + 16 * beat;
            says_all(&mut window, at);
            let held = [at, at + 8].map(|at| holds_at(&mut window, at));
            assert_eq!(held, [[true; 3]; 2], "beat {beat}");
        }
    }

    /// ★ G-AGE, A NEW WINDOW (F8-15e part (i); written before its run): a window whose computer never says who stands
    /// still counts after one hold OF LEVELS. PREDICTED on the text before: FAILS at the second level.
    ///
    /// **Example.** A pilot flies out into the galaxy, whose computer says one level and hangs for ten seconds. Its next
    /// level brings no picture without the star systems: their words come with it.
    #[test]
    fn g_age_a_window_counts_after_one_hold_of_levels() {
        let hold = tuning().hold_ttl_ticks;
        let mut window = WindowIngest::default();
        let mut counts = |at: u64| {
            let _ = holds_at(&mut window, at);
            window.confirmed(&tuning())
        };
        assert!(!counts(100));
        let back = 100 + 10 * hold;
        for at in back..back + hold - 1 {
            assert!(!counts(at), "tick {at}");
        }
        assert!(counts(back + hold - 1));
    }

    /// ★ WHAT COMES AFTER A PASS GROWS OLD TOO (F8-15c, the step 1 plan's §3.120 item 3 (a)). The window keeps the age
    /// of the oldest thing that its last pass left, and no pass runs before the cutoff is past that age. So each door
    /// that lets a new thing in lowers the age: here the first pass leaves nothing, then one thing comes through each
    /// door and a newer one through the first door, the author of the older one stops, and the next pass drops it.
    ///
    /// **Example.** Nothing runs near a player in the galaxy for a minute. Then a star system starts, states its look
    /// once, and its computer dies: one hold later its look is gone.
    #[test]
    fn what_comes_after_a_pass_that_left_nothing_grows_old_too() {
        let t = tuning();
        let realm = RealmId::System(7);
        let doors: [fn(&mut WindowIngest, RealmId, &WindowTuning); 3] = [
            |ingest, realm, _| {
                let look = BodyStmt::SelfLook { bag: vec![1] };
                assert!(ingest.ingest_body(realm, &look, T));
            },
            |ingest, realm, _| ingest.admit_interior(realm, T),
            |ingest, realm, t| assert!(ingest.ingest_relay_level(realm, T, Vec::new(), t)),
        ];
        let left = doors.map(|door| {
            let mut ingest = WindowIngest::default();
            let head = level(T, None, vec![]);
            assert_eq!(ingest.ingest_frame(head, &t), Ingested::Applied);
            assert_eq!(ingest.prune_stale(&t), (0, 0));
            door(&mut ingest, realm, &t);
            let (newer, look) = (UniverseTick(T.0 + 3), BodyStmt::SelfLook { bag: vec![2] });
            assert!(ingest.ingest_body(RealmId::System(8), &look, newer));
            // ★ CORRECTED by F8-15e part (i): an age is the number of the levels that came since (one level of a later tick
            // stood for all of them before).
            for tick in 1..=t.look_ttl_ticks + 1 {
                let next = level(UniverseTick(T.0 + tick), None, vec![]);
                assert_eq!(ingest.ingest_frame(next, &t), Ingested::Applied);
            }
            let (looks, relays) = ingest.prune_stale(&t);
            (looks, relays, ingest.interior_admitted(realm))
        });
        assert_eq!(left, [(1, 0, false), (0, 0, false), (0, 1, false)]);
    }

    /// ★ G-OPENING, THE WINDOW (F8-15e part (h), a review's finding): a picture is made of a window once it holds a level and
    /// heard who stands still, in either order, also where nobody does. Without that last word one hold of levels is
    /// enough, counted from the first one. PREDICTED on the text before: FAILS (a level alone was enough).
    #[test]
    fn g_opening_a_window_counts_with_its_last_word_or_after_one_hold() {
        let tuning = tuning();
        let hold = tuning.hold_ttl_ticks;
        let says = |window: &mut WindowIngest, at: u64| {
            let _ = window.ingest_frame(level(UniverseTick(at), None, vec![]), &tuning);
            window.confirmed(&tuning)
        };
        let everybody = |window: &mut WindowIngest| {
            window.ingest_static_rows(Vec::new(), UniverseTick(100));
            window.confirmed(&tuning)
        };
        let mut level_first = WindowIngest::default();
        assert!(!says(&mut level_first, 100));
        assert!(everybody(&mut level_first));
        let mut word_first = WindowIngest::default();
        assert!(!everybody(&mut word_first));
        assert!(says(&mut word_first, 100));
        // A frame of each second tick is lost: the ring's oldest level is younger than the first one. ★ CORRECTED by F8-15e
        // part (i): one hold OF LEVELS is enough (the test counted the ticks before).
        let mut silent = WindowIngest::default();
        for heard in 0..hold {
            assert!(!says(&mut silent, 100 + 2 * heard), "level {heard}");
        }
        assert!(says(&mut silent, 100 + 2 * hold));
        assert!(says(&mut silent, 101 + 5 * hold));
    }

    #[test]
    fn the_ring_applies_replaces_reorders_and_refuses_behind_the_span() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        assert_eq!(ingest.newest(), None);
        assert!(!ingest.confirmed(&t));
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(10), None, vec![]), &t),
            Ingested::Applied
        );
        assert!(!ingest.confirmed(&t), "the still children are on their way");
        // Newer appends; the head advances.
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(12), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.newest(), Some(UniverseTick(12)));
        // A re-delivered stamp REPLACES (latest-wins per tick).
        let replacement = level(
            UniverseTick(12),
            None,
            vec![row(
                RealmId::Planet(7),
                planet(),
                sys(),
                DVec3::X,
                UniverseTick(12),
            )],
        );
        assert_eq!(ingest.ingest_frame(replacement, &t), Ingested::Applied);
        assert!(ingest.rosters(RealmId::Planet(7)));
        assert!(!ingest.rosters(RealmId::Planet(9)));
        // An out-of-order tick inside the span is inserted in stamp order.
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(11), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(
            ingest.level_at(UniverseTick(11)).map(|l| l.at),
            Some(UniverseTick(11))
        );
        // Behind the span (head 12, span 5 ⇒ floor 7): refused.
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(6), None, vec![]), &t),
            Ingested::BehindRing
        );
        // Advancing the head trims the tail out of the span (head 18, span 5 ⇒ floor 13).
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(18), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.level_at(UniverseTick(10)), None);
        assert_eq!(ingest.level_at(UniverseTick(12)), None);
        assert_eq!(
            ingest.level_at(UniverseTick(18)).map(|l| l.at),
            Some(UniverseTick(18))
        );
    }

    #[test]
    fn bodies_are_newest_wins_and_membership_is_a_diff() {
        let mut ingest = WindowIngest::default();
        let subject = RealmId::System(7);
        assert!(ingest.ingest_body(
            subject,
            &BodyStmt::SelfLook { bag: vec![1] },
            UniverseTick(5)
        ));
        // Older refused (counted by the caller), newest kept.
        assert!(!ingest.ingest_body(
            subject,
            &BodyStmt::SelfLook { bag: vec![9] },
            UniverseTick(4)
        ));
        assert_eq!(ingest.look_of(subject), Some(&[1u8][..]));
        // Same-stamp replaces (a re-driven statement is idempotent).
        assert!(ingest.ingest_body(
            subject,
            &BodyStmt::SelfLook { bag: vec![2] },
            UniverseTick(5)
        ));
        assert_eq!(ingest.look_of(subject), Some(&[2u8][..]));
        let child = RealmId::Planet(7);
        assert!(ingest.ingest_body(child, &BodyStmt::Marker { luma: vec![3] }, UniverseTick(5)));
        assert_eq!(ingest.marker_of(child), Some(&[3u8][..]));
        assert_eq!(ingest.look_of(child), None);
        assert_eq!(ingest.marker_of(subject), None);

        assert!(ingest.range().is_open());
        ingest.ingest_membership(&[child], &[]);
        assert!(ingest.range().names(child));
        ingest.ingest_membership(&[], &[child]);
        assert!(!ingest.range().is_open() & !ingest.range().names(child));
    }

    fn catalog() -> Vec<CatalogRow> {
        vec![
            CatalogRow {
                window: WindowId(1),
                scope: WindowScope::Occupants,
                author: RealmId::System(7),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(2),
                scope: WindowScope::Child(RealmId::System(7)),
                author: GALAXY,
                confirmed: true,
            },
        ]
    }

    #[test]
    fn the_chain_derives_leaf_first_from_confirmed_hops_only() {
        let chain = derive_chain(RealmId::System(7), &Catalog::of(&catalog()));
        assert_eq!(
            chain,
            Chain {
                hops: vec![
                    ChainHop {
                        window: WindowId(1),
                        author: RealmId::System(7)
                    },
                    ChainHop {
                        window: WindowId(2),
                        author: GALAXY
                    },
                ],
                cycled: false,
            }
        );
        // An UNCONFIRMED hop never extends the chain (no attested claim yet).
        let mut rows = catalog();
        rows[1].confirmed = false;
        assert_eq!(
            derive_chain(RealmId::System(7), &Catalog::of(&rows))
                .hops
                .len(),
            1
        );
        // No own-level window ⇒ empty chain (the login race withholds the composed feed).
        assert_eq!(
            derive_chain(RealmId::Planet(9), &Catalog::of(&rows)),
            Chain::default()
        );
    }

    /// ★ WHERE TWO WINDOWS ANSWER, THE ONE THAT OPENED FIRST DOES (F8-15c, the step 1 plan's §3.120 item 3 (a)). For
    /// some ticks a realm's next computer is open beside the one before it. The older window answers until it closes,
    /// so no picture jumps between the two; a hop that is not confirmed answers for nobody.
    #[test]
    fn where_two_windows_answer_the_one_that_opened_first_does() {
        let chain_of = |rows: &[CatalogRow]| -> Vec<WindowId> {
            let chain = derive_chain(RealmId::System(7), &Catalog::of(rows));
            chain.hops.iter().map(|hop| hop.window).collect()
        };
        let mut rows = catalog();
        rows.extend(catalog());
        (rows[2].window, rows[3].window) = (WindowId(3), WindowId(4));
        assert_eq!(chain_of(&rows), [WindowId(1), WindowId(2)]);
        rows[1].confirmed = false;
        assert_eq!(chain_of(&rows), [WindowId(1), WindowId(4)]);
        assert_eq!(chain_of(&rows[1..]), [WindowId(3), WindowId(4)]);
    }

    #[test]
    fn a_chain_cycle_truncates_fail_closed_and_is_flagged() {
        // Two windows each claiming to parent the other's author: A ⊃ B and B ⊃ A.
        let rows = vec![
            CatalogRow {
                window: WindowId(1),
                scope: WindowScope::Occupants,
                author: RealmId::System(1),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(2),
                scope: WindowScope::Child(RealmId::System(1)),
                author: RealmId::System(2),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(3),
                scope: WindowScope::Child(RealmId::System(2)),
                author: RealmId::System(1),
                confirmed: true,
            },
        ];
        let chain = derive_chain(RealmId::System(1), &Catalog::of(&rows));
        assert!(chain.cycled);
        assert_eq!(chain.hops.len(), 2, "truncated AT the repeated author");
    }

    #[test]
    fn the_fresh_prefix_is_the_longest_leaf_first_common_tick_run() {
        let t = tuning();
        let mut leaf = WindowIngest::default();
        let mut parent = WindowIngest::default();
        let mut grand = WindowIngest::default();
        for tick in [10, 11, 12] {
            let _ = leaf.ingest_frame(level(UniverseTick(tick), None, vec![]), &t);
        }
        for tick in [10, 11] {
            let _ = parent.ingest_frame(level(UniverseTick(tick), None, vec![]), &t);
        }
        let _ = grand.ingest_frame(level(UniverseTick(9), None, vec![]), &t);
        // All three: the grandparent shares no tick ⇒ prefix 2 at the newest leaf∩parent stamp.
        assert_eq!(
            fresh_prefix(&[&leaf, &parent, &grand]),
            (2, Some(UniverseTick(11)))
        );
        // Leaf alone: its own newest.
        assert_eq!(fresh_prefix(&[&leaf]), (1, Some(UniverseTick(12))));
        // Full agreement: the shared newest.
        assert_eq!(fresh_prefix(&[&leaf, &parent]), (2, Some(UniverseTick(11))));
        // An empty leaf (or an empty slice): nothing to fold.
        assert_eq!(fresh_prefix(&[]), (0, None));
        assert_eq!(fresh_prefix(&[&WindowIngest::default()]), (0, None));
    }

    /// THE two-level fixture: an observer in System(7) under Galaxy(0). The system sits at
    /// (1000, 0, 0) in the galaxy, moving +Y at 5; its planet orbits at (30, 0, 0); the galaxy
    /// rosters a sibling system at (1300, 0, 0).
    fn two_level_fixture() -> (Vec<RealmId>, WindowLevel, WindowLevel) {
        let leaf_level = level(
            T,
            None,
            vec![row(
                RealmId::Planet(7),
                planet(),
                sys(),
                DVec3::new(30.0, 0.0, 0.0),
                T,
            )],
        );
        let parent_level = level(
            T,
            Some(hop(
                RealmId::System(7),
                DVec3::new(1000.0, 0.0, 0.0),
                DVec3::new(0.0, 5.0, 0.0),
            )),
            vec![
                row(
                    RealmId::System(7),
                    sys(),
                    galaxy(),
                    DVec3::new(1000.0, 0.0, 0.0),
                    T,
                ),
                row(
                    RealmId::System(9),
                    FrameRef::SystemSpace { system_seed: 9 },
                    galaxy(),
                    DVec3::new(1300.0, 0.0, 0.0),
                    T,
                ),
            ],
        );
        (vec![RealmId::System(7), GALAXY], leaf_level, parent_level)
    }

    #[test]
    fn the_fold_stacks_two_levels_at_one_tick_into_the_origin_frame() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let ingests: Vec<&WindowIngest> = vec![];
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests,
        );
        assert_eq!(out.fresh_levels, 2);
        assert_eq!(out.instant_refused, 0);
        assert_eq!(out.alien_rows, 0);
        assert_eq!(out.hop_invalid, 0);
        // Three rows: the planet (own level), the galaxy's body (chain), the sibling system.
        // The origin's own row (System 7 in the galaxy's roster) is dropped — and measured.
        assert_eq!(out.rows.len(), 3);
        let by_realm = |r: RealmId| out.rows.iter().find(|row| row.realm == r).expect("row");
        let planet_row = by_realm(RealmId::Planet(7));
        assert_eq!(pm(&planet_row.pose), DVec3::new(30.0, 0.0, 0.0));
        assert_eq!(planet_row.stratum, 0);
        assert_eq!(planet_row.pose.universe_tick, T);
        // The sibling system: (1300 − 1000) in the origin frame, moving −Y 5 relative.
        let sibling = by_realm(RealmId::System(9));
        assert_eq!(pm(&sibling.pose), DVec3::new(300.0, 0.0, 0.0));
        assert_eq!(sibling.pose.vel, DVec3::new(0.0, -5.0, 0.0));
        assert_eq!(sibling.stratum, 1);
        // The galaxy's own body: at −(system placement) — the hop origin (INV-BODY-AT-ORIGIN).
        let galaxy_body = by_realm(GALAXY);
        assert_eq!(pm(&galaxy_body.pose), DVec3::new(-1000.0, 0.0, 0.0));
        // The §2.12 agreement: the origin's own roster row folded to EXACT zero (identity
        // orientations cancel bit-for-bit) — measured, not argued.
        assert_eq!(out.dedup_disagree, 0);
        assert_eq!(out.dedup_max_dev_cells, 0);
    }

    /// §2.6.5 STEP 4 (Q2 = PARENT RELAY, Slice C1): a live sibling's relayed interior joins the
    /// fold — mapped through the galaxy's placement of the sibling AT THE RELAY'S OWN STAMP and
    /// down the chain into the origin frame — while the step-5 membership gate, the placement
    /// gate and the alien-frame arm each refuse their own class, counted.
    #[test]
    fn a_relayed_sibling_interior_composes_through_the_parents_placement_at_its_own_stamp() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        // Stratum 0 (the origin's own window): no relays.
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        // Stratum 1 (the galaxy window): membership admits the live sibling System 9, whose
        // relayed level states its planet at (40, 0, 0) in ITS OWN frame — self-authored,
        // verbatim, never re-stated by the galaxy.
        let sibling = RealmId::System(9);
        let sibling_frame = FrameRef::SystemSpace { system_seed: 9 };
        let mut parent = WindowIngest::default();
        assert_eq!(
            parent.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent.ingest_membership(&[sibling], &[]);
        assert!(parent.ingest_relay_level(
            sibling,
            T,
            vec![
                row(
                    RealmId::Planet(9),
                    FrameRef::PlanetCentered { planet_seed: 9 },
                    sibling_frame,
                    DVec3::new(40.0, 0.0, 0.0),
                    T,
                ),
                // An alien row (stated off the sibling's own frame): dropped + counted.
                row(
                    RealmId::Planet(10),
                    FrameRef::PlanetCentered { planet_seed: 10 },
                    galaxy(),
                    DVec3::new(1.0, 0.0, 0.0),
                    T,
                ),
            ],
            &t,
        ));
        let ingests: Vec<&WindowIngest> = vec![&leaf, &parent];
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests,
        );
        // The sibling's planet: (1300 + 40) − 1000 = 340 in the origin frame, stamped at the
        // fold's own tick (an exact-stamp resolution — zero declared skew), stratum = the
        // galaxy's, PARENT = the sibling that authored it (C1/G-PARENT-TRUE).
        let planet9 = out
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(9))
            .expect("the relayed interior row composes");
        assert_eq!(pm(&planet9.pose), DVec3::new(340.0, 0.0, 0.0));
        assert_eq!(planet9.pose.universe_tick, T);
        assert_eq!(planet9.stratum, 1);
        assert_eq!(planet9.parent, Some(sibling));
        assert_eq!(out.relay_rows, 1);
        assert_eq!(out.alien_rows, 1);
        assert_eq!(out.relay_stamp_skew_ticks, 0);
        assert_eq!(out.relay_depth_max, 2);
        assert_eq!(out.relay_descent_refused, 0);
        assert_eq!(out.relay_stamp_missing, 0);
        assert_eq!(out.relay_unrostered, 0);
    }

    /// Every remaining relay-fold arm, driven one by one (HR5 region+branch): the chain-author
    /// skip, the relayed-origin drop, the already-composed dedup (agreement measured, chain
    /// wins), and the off-stamp row's `InstantMismatch` refusal.
    #[test]
    fn the_relay_folds_edge_arms_each_refuse_their_own_class() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        let sibling = RealmId::System(9);
        let sibling_frame = FrameRef::SystemSpace { system_seed: 9 };
        let mut parent = WindowIngest::default();
        assert_eq!(
            parent.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent.ingest_membership(&[sibling, RealmId::System(7)], &[]);
        // (a) A relay keyed by a CHAIN AUTHOR: skipped whole (its own window composes it).
        assert!(parent.ingest_relay_level(
            RealmId::System(7),
            T,
            vec![row(
                RealmId::Planet(7),
                planet(),
                sys(),
                DVec3::new(99.0, 0.0, 0.0),
                T,
            )],
            &t,
        ));
        // (b) The member sibling's relay carries FOUR rows: the ORIGIN (dropped uncounted), a
        // row the chain ALREADY states (Planet 7 — agreement measured, the chain's pose wins),
        // an OFF-STAMP row (InstantMismatch, counted), and one lawful new interior row.
        assert!(parent.ingest_relay_level(
            sibling,
            T,
            vec![
                row(
                    RealmId::System(7),
                    sys(),
                    sibling_frame,
                    DVec3::new(1.0, 0.0, 0.0),
                    T,
                ),
                row(
                    RealmId::Planet(7),
                    planet(),
                    sibling_frame,
                    DVec3::new(2.0, 0.0, 0.0),
                    T,
                ),
                row(
                    RealmId::Planet(11),
                    FrameRef::PlanetCentered { planet_seed: 11 },
                    sibling_frame,
                    DVec3::new(3.0, 0.0, 0.0),
                    UniverseTick(T.0 + 1),
                ),
                row(
                    RealmId::Planet(9),
                    FrameRef::PlanetCentered { planet_seed: 9 },
                    sibling_frame,
                    DVec3::new(40.0, 0.0, 0.0),
                    T,
                ),
            ],
            &t,
        ));
        let ingests: Vec<&WindowIngest> = vec![&leaf, &parent];
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests,
        );
        // Only the lawful interior row composed as a RELAY row.
        assert_eq!(out.relay_rows, 1);
        assert_eq!(out.instant_refused, 1);
        // The chain's Planet 7 pose won (its own level's 30 m, not the relay's re-statement) —
        // and the disagreement was MEASURED, never silently overwritten.
        let planet7 = out
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(7))
            .expect("the chain's own planet row");
        assert_eq!(pm(&planet7.pose), DVec3::new(30.0, 0.0, 0.0));
        assert!(out.dedup_disagree >= 1);
        // The chain author's relayed copy composed NOTHING beyond the chain's own statement:
        // Planet 7 stayed the chain's, and no 99 m ghost row exists anywhere.
        assert!(
            !out.rows
                .iter()
                .any(|r| pm(&r.pose) == DVec3::new(99.0, 0.0, 0.0)),
            "a chain author's relay must never compose"
        );
        // No row for the origin, ever (§2.4).
        assert!(!out.rows.iter().any(|r| r.realm == RealmId::System(7)));
    }

    /// [`descent_at`]'s refusal arms, each driven directly (HR5): a chain window missing at the
    /// stamp, an own-level window where a hop is required, a hop naming the wrong child, and an
    /// empty roster leaving the frame unstatable.
    #[test]
    fn the_relayed_descent_refuses_missing_levels_hops_and_frames() {
        let (authors, _leaf_level, parent_level) = two_level_fixture();
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        let sysf = sys();
        // (a) ingests shorter than the walk: refused.
        assert!(descent_at(sysf, &authors, &[], 1, T).is_none());
        // (b) a window with NO level at the stamp: refused.
        let empty = WindowIngest::default();
        let leaf = WindowIngest::default();
        assert!(descent_at(sysf, &authors, &[&leaf, &empty], 1, T).is_none());
        // (c) an own-level window (no hop) where the walk needs one: refused.
        let mut hopless = WindowIngest::default();
        assert_eq!(
            hopless.ingest_frame(level(T, None, parent_level.rows.clone()), &t),
            Ingested::Applied
        );
        assert!(descent_at(sysf, &authors, &[&leaf, &hopless], 1, T).is_none());
        // (d) a hop naming the WRONG child: refused.
        let mut wrong_child = WindowIngest::default();
        assert_eq!(
            wrong_child.ingest_frame(
                level(
                    T,
                    Some(hop(RealmId::System(9), DVec3::ZERO, DVec3::ZERO)),
                    parent_level.rows.clone(),
                ),
                &t
            ),
            Ingested::Applied
        );
        assert!(descent_at(sysf, &authors, &[&leaf, &wrong_child], 1, T).is_none());
        // (e) a valid hop over an EMPTY roster (frame unstatable): refused.
        let mut bare = WindowIngest::default();
        assert_eq!(
            bare.ingest_frame(
                level(
                    T,
                    Some(hop(RealmId::System(7), DVec3::ZERO, DVec3::ZERO)),
                    vec![],
                ),
                &t
            ),
            Ingested::Applied
        );
        assert!(descent_at(sysf, &authors, &[&leaf, &bare], 1, T).is_none());
        // (f) the happy walk — the same fixture the compose tests fold — succeeds.
        let mut parent = WindowIngest::default();
        assert_eq!(parent.ingest_frame(parent_level, &t), Ingested::Applied);
        let (frames, books) =
            descent_at(sysf, &authors, &[&leaf, &parent], 1, T).expect("the happy walk succeeds");
        assert_eq!(frames.len(), 2);
        assert_eq!(books.len(), 1);
    }

    /// The relay fold's refusal arms after the C5 split, each driven separately: a NON-MEMBER
    /// sibling draws nothing (step 5 — lawful, uncounted); a member whose ring holds only a
    /// FUTURE stamp counts `relay_stamp_missing`; a member relayed BEHIND the fold's tick
    /// resolves through the at-or-before fallback (the C4 cure — composed, skew DECLARED, never
    /// refused); and a member missing from the stratum author's own level at the fold's tick
    /// counts `relay_unrostered`.
    #[test]
    fn a_relayed_interior_is_membership_gated_and_each_refusal_class_counts_apart() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        let sibling = RealmId::System(9);
        let sibling_frame = FrameRef::SystemSpace { system_seed: 9 };
        let interior_at = |at: UniverseTick| {
            vec![
                row(
                    RealmId::Planet(9),
                    FrameRef::PlanetCentered { planet_seed: 9 },
                    sibling_frame,
                    DVec3::new(40.0, 0.0, 0.0),
                    at,
                ),
                // A MOVING sibling planet (2026-09-05): 10 m/s along +x.
                RealmSnap {
                    realm: RealmId::Planet(11),
                    frame: FrameRef::PlanetCentered { planet_seed: 11 },
                    pose: StampedPose {
                        vel: DVec3::new(10.0, 0.0, 0.0),
                        ..StampedPose::at_rest(sibling_frame, DVec3::new(50.0, 0.0, 0.0), at)
                    },
                },
            ]
        };
        // (a) NOT a member: the interior is skipped entirely — no row, no refusal count.
        let mut parent = WindowIngest::default();
        assert_eq!(
            parent.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        assert!(parent.ingest_relay_level(sibling, T, interior_at(T), &t));
        let ingests: Vec<&WindowIngest> = vec![&leaf, &parent];
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests,
        );
        assert_eq!(out.relay_rows, 0);
        assert_eq!(out.relay_stamp_missing, 0);
        assert!(!out.rows.iter().any(|r| r.realm == RealmId::Planet(9)));
        // (b) A member whose ring holds ONLY a stamp NEWER than the fold's tick: the oldest level stands in, moved back
        // over the one tick, and `relay_stamp_missing` counts it. (★ CORRECTED by F8-15e, a review's finding; before,
        // nothing was drawn and the next fold healed it: a tick with no ship in a star system.)
        let mut parent2 = WindowIngest::default();
        assert_eq!(
            parent2.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent2.ingest_membership(&[sibling], &[]);
        assert!(parent2.ingest_relay_level(
            sibling,
            UniverseTick(T.0 + 1),
            interior_at(UniverseTick(T.0 + 1)),
            &t
        ));
        let ingests2: Vec<&WindowIngest> = vec![&leaf, &parent2];
        let out2 = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests2,
        );
        assert_eq!(out2.relay_rows, 2);
        assert_eq!(out2.relay_stamp_missing, 1);
        assert_eq!(
            (out2.relay_stamp_skew_ticks, out2.relay_moving_skew_ticks),
            (1, 1)
        );
        let placed = [9, 11].map(|planet| {
            let mut rows = out2.rows.iter();
            let row = rows.find(|row| row.realm == RealmId::Planet(planet));
            row.map(|row| (row.pose.universe_tick, pm(&row.pose).x))
        });
        assert_eq!(placed, [Some((T, 340.0)), Some((T, 349.5))]);
        // (c) THE C4 CURE, measured: a member relayed one tick BEHIND the fold's tick RESOLVES
        // through the at-or-before fallback — the placement comes from the stratum author's own
        // level at T (exact), the interior rows re-stamp to T (the §3.7 zero-error identity),
        // and the skew is DECLARED on the gauge instead of a whole beat of refusals. This exact
        // shape was a `relay_unplaceable` refusal before the ring (D-WINDOW-6(2)).
        let t_old = UniverseTick(T.0 - 1);
        let mut parent3 = WindowIngest::default();
        assert_eq!(
            parent3.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent3.ingest_membership(&[sibling], &[]);
        assert!(parent3.ingest_relay_level(sibling, t_old, interior_at(t_old), &t));
        let ingests3: Vec<&WindowIngest> = vec![&leaf, &parent3];
        let out3 = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests3,
        );
        assert_eq!(out3.relay_rows, 2, "the fallback composes, never refuses");
        assert_eq!(out3.relay_stamp_missing, 0);
        assert_eq!(out3.relay_stamp_skew_ticks, 1, "one stamp of DECLARED skew");
        // ★ THE MOVER IS ADVANCED OVER THE SKEW (2026-09-05): one tick at TEST_TICK_HZ (20 Hz)
        // is 0.05 s; 10 m/s along +x moves it 0.5 m past its relayed place — and the gauge
        // records the skew it was advanced over.
        assert_eq!(out3.relay_moving_skew_ticks, 1);
        let planet11 = out3
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(11))
            .expect("the moving interior row composes");
        assert_eq!(pm(&planet11.pose), DVec3::new(350.5, 0.0, 0.0));
        assert_eq!(planet11.pose.universe_tick, T);
        let planet9 = out3
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(9))
            .expect("the fallback-resolved interior row composes");
        assert_eq!(pm(&planet9.pose), DVec3::new(340.0, 0.0, 0.0));
        assert_eq!(
            planet9.pose.universe_tick, T,
            "the re-stamped row folds at the chain's own tick"
        );
        // (d) A member the stratum author's OWN level at T does not roster: `relay_unrostered`
        // (a roster race), healed by the author's next level. The author's level keeps a valid
        // hop and its own child row, so the stratum is fresh — only the sibling's row is gone.
        let rosterless = level(
            T,
            Some(hop(
                RealmId::System(7),
                DVec3::new(1000.0, 0.0, 0.0),
                DVec3::new(0.0, 5.0, 0.0),
            )),
            vec![row(
                RealmId::System(7),
                sys(),
                galaxy(),
                DVec3::new(1000.0, 0.0, 0.0),
                T,
            )],
        );
        let mut parent4 = WindowIngest::default();
        assert_eq!(
            parent4.ingest_frame(rosterless.clone(), &t),
            Ingested::Applied
        );
        parent4.ingest_membership(&[sibling], &[]);
        assert!(parent4.ingest_relay_level(sibling, T, interior_at(T), &t));
        let ingests4: Vec<&WindowIngest> = vec![&leaf, &parent4];
        let out4 = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &rosterless],
            2,
            &ingests4,
        );
        assert_eq!(out4.relay_rows, 0);
        assert_eq!(out4.relay_unrostered, 1);
        assert_eq!(out4.relay_stamp_missing, 0);
        assert_eq!(out4.relay_descent_refused, 0);
    }

    /// G-RELAY-STAMP's named unit for the OTHER split arm, at chain index ≥ 1 (look_horizon.md
    /// slice 0 — "so neither arm is dead"): the fold composes level 1 from a level the caller
    /// hands it, but the stratum's INGEST ring does not retain the fold's tick, so the descent
    /// below the relay cannot be rebuilt there — `relay_descent_refused`, apart from every
    /// other class.
    #[test]
    fn g_relay_stamp_the_descent_refusal_arm_counts_apart_at_chain_index_one() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        let sibling = RealmId::System(9);
        let sibling_frame = FrameRef::SystemSpace { system_seed: 9 };
        // The stratum-1 ingest holds its level at T+1 ONLY — the fold at T (driven with the
        // caller's own T-stamped level) finds no T in the ring when rebuilding the descent.
        let mut parent = WindowIngest::default();
        let shifted = level(
            UniverseTick(T.0 + 1),
            parent_level.hop,
            parent_level.rows.clone(),
        );
        assert_eq!(parent.ingest_frame(shifted, &t), Ingested::Applied);
        parent.ingest_membership(&[sibling], &[]);
        assert!(parent.ingest_relay_level(
            sibling,
            T,
            vec![row(
                RealmId::Planet(9),
                FrameRef::PlanetCentered { planet_seed: 9 },
                sibling_frame,
                DVec3::new(40.0, 0.0, 0.0),
                T,
            )],
            &t
        ));
        let ingests: Vec<&WindowIngest> = vec![&leaf, &parent];
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &ingests,
        );
        assert_eq!(out.relay_descent_refused, 1, "the descent arm, apart");
        assert_eq!(out.relay_stamp_missing, 0);
        assert_eq!(out.relay_unrostered, 0);
        assert_eq!(out.relay_rows, 0);
    }

    #[test]
    fn g_shear_the_deliberate_mixed_tick_compose_must_fail() {
        // ANTI-VACUITY (§2.6.3): a level whose rows are stamped OFF the fold tick is refused by
        // `InstantMismatch` — the row is dropped and counted, never blended. This drives the
        // refusal arm on purpose, proving the shear gate CAN fail.
        let stale = UniverseTick(99);
        let leaf_level = level(
            T,
            None,
            vec![row(RealmId::Planet(7), planet(), sys(), DVec3::X, stale)],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7)],
            &[&leaf_level],
            1,
            &[],
        );
        assert_eq!(
            out.instant_refused, 0,
            "level 0 needs no book — same-frame rows pass"
        );
        // Level 0 rows ride untransformed... so drive the SAME stale row through a HOP level,
        // where the book at T MUST refuse the tick-99 pose.
        let parent_level = level(
            T,
            Some(hop(
                RealmId::System(7),
                DVec3::new(1000.0, 0.0, 0.0),
                DVec3::ZERO,
            )),
            vec![row(
                RealmId::System(9),
                FrameRef::SystemSpace { system_seed: 9 },
                galaxy(),
                DVec3::X,
                stale,
            )],
        );
        let fresh_leaf = level(T, None, vec![]);
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &[&fresh_leaf, &parent_level],
            2,
            &[],
        );
        assert_eq!(out.instant_refused, 1, "the mixed-tick fold WAS refused");
        assert!(
            !out.rows.iter().any(|r| r.realm == RealmId::System(9)),
            "the refused row never composed"
        );
    }

    /// ★ THE FAR ROW (2026-09-04): a sibling system beyond the FINE rotation reach, seen through a
    /// turned hop, is REFUSED by the exact descent — and rides in the sky's frame when that frame
    /// is named, as stated, counted as a far row, never refused.
    #[test]
    fn a_row_beyond_the_rotation_reach_rides_in_the_skys_frame_when_it_is_named() {
        let galaxy_frame = FrameRef::GalaxySpace { galaxy_seed: 1 };
        let spun = vd_core::frame::FramePlacement {
            origin_cell: vd_core::glam::I64Vec3::new(1_000_000_000_000, 0, 0),
            origin: DVec3::ZERO,
            velocity: DVec3::ZERO,
            orientation: DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0),
            angular_velocity: DVec3::ZERO,
        };
        // The sibling sits 5e15 galaxy cells (1e16 m) out: a lever no millimetre step can turn.
        let far_row = RealmSnap {
            realm: RealmId::System(9),
            frame: FrameRef::SystemSpace { system_seed: 9 },
            pose: StampedPose {
                frame: galaxy_frame,
                pos: vd_core::pose::LatticePos::at(
                    vd_core::glam::I64Vec3::new(5_000_000_000_000_000, 0, 0),
                    DVec3::ZERO,
                ),
                vel: DVec3::ZERO,
                orient: DQuat::IDENTITY,
                universe_tick: T,
            },
        };
        let parent_level = level(
            T,
            Some(HopRow {
                child: RealmId::System(7),
                placement: spun,
            }),
            vec![far_row],
        );
        let fresh_leaf = level(T, None, vec![]);
        let exact = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &[&fresh_leaf, &parent_level],
            2,
            &[],
        );
        // No sky named: the picture's fold turns it (B136), and the millimetre step then refuses a galaxy's distance.
        assert_eq!(
            (
                exact.rotated_refused,
                exact.cross_tier_refused,
                exact.far_rows
            ),
            (0, 1, 0)
        );
        assert!(exact.rows.iter().all(|r| r.realm != RealmId::System(9)));
        let with_sky = compose_in(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &rosters(&[&fresh_leaf, &parent_level], &[]),
            2,
            &[],
            Some(galaxy_frame),
            TEST_TICK_HZ,
        );
        assert_eq!((with_sky.rotated_refused, with_sky.far_rows), (0, 1));
        let far = with_sky
            .rows
            .iter()
            .find(|r| r.realm == RealmId::System(9))
            .expect("the far row rides");
        assert_eq!(far.pose.frame, galaxy_frame, "stated in the sky's frame");
        assert_eq!(far.pose.pos, far_row.pose.pos, "as the galaxy stated it");
        // A different sky frame does not admit it: the row's author is not the sky.
        let other_sky = compose_in(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &rosters(&[&fresh_leaf, &parent_level], &[]),
            2,
            &[],
            Some(FrameRef::GalaxySpace { galaxy_seed: 2 }),
            TEST_TICK_HZ,
        );
        assert_eq!(
            (
                other_sky.rotated_refused,
                other_sky.cross_tier_refused,
                other_sky.far_rows
            ),
            (0, 1, 0)
        );
    }

    /// ★ THE SAME FAR-ROW LAW ON THE RELAY LANE (2026-09-04). A neighbour system's own interior
    /// reaches the gateway as a relayed statement. Lifted into the galaxy's frame it sits far past
    /// the reach of an exact turn, so the descent into the hull's frame refuses.
    ///
    /// Three answers, one per arm. With no sky named the row is refused and counted rotated. With
    /// the GALAXY named as the sky, the row rides in the galaxy's frame as a far row — the client
    /// places it from the sky anchor, like a star. With ANOTHER galaxy named as the sky the guard
    /// does not hold, and the row is refused again.
    #[test]
    fn a_relayed_row_beyond_the_rotation_reach_rides_in_the_skys_frame_when_it_is_named() {
        let galaxy_frame = FrameRef::GalaxySpace { galaxy_seed: 1 };
        let sibling = RealmId::System(9);
        let sibling_frame = FrameRef::SystemSpace { system_seed: 9 };
        let t = WindowTuning::derive(2, TEST_TICK_HZ);
        let authors = vec![RealmId::System(7), GALAXY];
        // The hull's own realm is turned half a circle a trillion galaxy cells out: a lever no
        // millimetre step can turn exactly.
        let spun = vd_core::frame::FramePlacement {
            origin_cell: vd_core::glam::I64Vec3::new(1_000_000_000_000, 0, 0),
            origin: DVec3::ZERO,
            velocity: DVec3::ZERO,
            orientation: DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0),
            angular_velocity: DVec3::ZERO,
        };
        // The neighbour system sits 5e15 galaxy cells out, as the galaxy authored it.
        let sibling_row = RealmSnap {
            realm: sibling,
            frame: sibling_frame,
            pose: StampedPose {
                frame: galaxy_frame,
                pos: vd_core::pose::LatticePos::at(
                    vd_core::glam::I64Vec3::new(5_000_000_000_000_000, 0, 0),
                    DVec3::ZERO,
                ),
                vel: DVec3::ZERO,
                orient: DQuat::IDENTITY,
                universe_tick: T,
            },
        };
        let parent_level = level(
            T,
            Some(HopRow {
                child: RealmId::System(7),
                placement: spun,
            }),
            vec![sibling_row],
        );
        let leaf_level = level(T, None, vec![]);
        // The neighbour's OWN interior, relayed verbatim in the neighbour's own frame.
        let interior = vec![row(
            RealmId::Planet(9),
            FrameRef::PlanetCentered { planet_seed: 9 },
            sibling_frame,
            DVec3::new(40.0, 0.0, 0.0),
            T,
        )];
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        let mut parent = WindowIngest::default();
        assert_eq!(
            parent.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent.ingest_membership(&[sibling], &[]);
        assert!(parent.ingest_relay_level(sibling, T, interior, &t));
        let ingests: Vec<&WindowIngest> = vec![&leaf, &parent];
        let fold = |sky: Option<FrameRef>| {
            compose_in(
                RealmId::System(7),
                sys(),
                T,
                &authors,
                &rosters(&[&leaf_level, &parent_level], &ingests),
                2,
                &ingests,
                sky,
                TEST_TICK_HZ,
            )
        };

        // (a) No sky named: the relayed row is refused, and nothing of the neighbour is drawn.
        let exact = fold(None);
        assert_eq!(exact.relay_rows, 0, "the refused relay never composed");
        assert!(
            exact.rows.iter().all(|r| r.realm != RealmId::Planet(9)),
            "and its realm is absent from the picture"
        );

        // (b) The galaxy IS the sky: the relayed row rides in the galaxy's frame, counted far.
        let with_sky = fold(Some(galaxy_frame));
        assert_eq!(with_sky.relay_rows, 1, "the far relayed row rides");
        let far = with_sky
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(9))
            .expect("the far relayed row rides");
        assert_eq!(far.pose.frame, galaxy_frame, "stated in the sky's frame");
        assert_eq!(
            far.parent,
            Some(sibling),
            "its parent is the relaying child"
        );
        // Two rows refuse without a sky — the neighbour's own placement and its relayed interior;
        // both ride as far rows once the galaxy is named.
        assert_eq!(
            (
                exact.rotated_refused,
                exact.cross_tier_refused,
                exact.far_rows
            ),
            (0, 2, 0),
            "no sky: both refuse (the picture's fold turns them, the millimetre step refuses the galaxy's distance)"
        );
        assert_eq!(
            (with_sky.rotated_refused, with_sky.far_rows),
            (0, 2),
            "the galaxy named: both ride"
        );

        // (c) ANOTHER galaxy named as the sky: the guard does not hold, so the row is refused.
        let other_sky = fold(Some(FrameRef::GalaxySpace { galaxy_seed: 2 }));
        assert_eq!(other_sky.relay_rows, 0, "a foreign sky admits nothing");
        assert_eq!(
            (
                other_sky.rotated_refused,
                other_sky.cross_tier_refused,
                other_sky.far_rows
            ),
            (0, 2, 0),
            "it refuses exactly what the plain fold refuses"
        );
    }

    /// ★ A TURNING PLANET'S PICTURE KEEPS ITS STAR SYSTEM'S OUTER PLANETS (the star system's physics, ruling B136,
    /// design §3.7). The planet's hop is turned; a sibling planet 40 AU off in the system's frame lies past the exact
    /// rotation reach (29.4 AU), so the exact descent refuses it — and the picture's fold places it in the planet's own
    /// frame, counted far, within a few millimetres of the true turn. Its relayed interior (a moon 40 m off it) rides the
    /// same way.
    #[test]
    fn a_turning_planets_picture_keeps_a_planet_past_the_exact_reach() {
        let au = 1.495_978_707e11;
        let turn = DQuat::from_rotation_z(0.7);
        let t = tuning();
        let sibling = RealmId::Planet(9);
        let sibling_frame = FrameRef::PlanetCentered { planet_seed: 9 };
        let far = DVec3::new(40.0 * au, 3.0 * au, -au);
        let parent_level = level(
            T,
            Some(HopRow {
                child: RealmId::Planet(7),
                placement: vd_core::frame::FramePlacement {
                    origin_cell: vd_core::glam::I64Vec3::ZERO,
                    origin: DVec3::ZERO,
                    velocity: DVec3::ZERO,
                    orientation: turn,
                    angular_velocity: DVec3::new(0.0, 0.0, 2.4e-5),
                },
            }),
            vec![row(sibling, sibling_frame, sys(), far, T)],
        );
        let leaf_level = level(T, None, vec![]);
        let interior = vec![row(
            RealmId::Planet(10),
            FrameRef::PlanetCentered { planet_seed: 10 },
            sibling_frame,
            DVec3::new(40.0, 0.0, 0.0),
            T,
        )];
        let mut leaf = WindowIngest::default();
        assert_eq!(leaf.ingest_frame(leaf_level.clone(), &t), Ingested::Applied);
        let mut parent = WindowIngest::default();
        assert_eq!(
            parent.ingest_frame(parent_level.clone(), &t),
            Ingested::Applied
        );
        parent.ingest_membership(&[sibling], &[]);
        assert!(parent.ingest_relay_level(sibling, T, interior, &t));
        let out = compose_in(
            RealmId::Planet(7),
            planet(),
            T,
            &[RealmId::Planet(7), RealmId::System(7)],
            &rosters(&[&leaf_level, &parent_level], &[&leaf, &parent]),
            2,
            &[&leaf, &parent],
            None,
            TEST_TICK_HZ,
        );
        assert_eq!(
            (out.rotated_refused, out.far_rows, out.relay_rows),
            (0, 2, 1)
        );
        let truth = turn.inverse() * far;
        let seen = out
            .rows
            .iter()
            .find(|r| r.realm == sibling)
            .expect("the far planet rides");
        assert_eq!(
            seen.pose.frame,
            planet(),
            "in the turning planet's own frame"
        );
        let at = seen
            .pose
            .pos
            .delta_m(vd_core::pose::LatticePos::ORIGIN, planet().tier());
        assert!((at - truth).length() < 0.01, "{:?}", at - truth);
        let moon = out
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(10))
            .expect("its relayed moon rides");
        let at = moon
            .pose
            .pos
            .delta_m(vd_core::pose::LatticePos::ORIGIN, planet().tier());
        assert!(
            (at - turn.inverse() * (far + DVec3::new(40.0, 0.0, 0.0))).length() < 0.01,
            "{at:?}"
        );
    }

    #[test]
    fn a_rotated_cross_rung_hop_folds_the_sibling_through_the_authors_own_step() {
        // THE GALAXY LEVEL, as the galaxy shard states it since the hop became the authored
        // placement (owner ruling 2026-09-02 R1): System(7) sits a trillion galaxy cells out along
        // +x and is turned half a circle; a sibling system sits one metre from the galaxy's centre.
        // The book is anchored at the GALAXY, so the whole descent counts in the galaxy's two-metre
        // step, where a trillion-cell lever has an exact integer count and an exact half-turn
        // (the quaternion (0,0,1,0), bit-exact) rotates it without a rounding term. The old form
        // of this test anchored the book at the CHILD and could only fold because the identity
        // anchor happened to be on the destination side; this one folds the way every real hop
        // in the world now folds.
        let spun = vd_core::frame::FramePlacement {
            origin_cell: vd_core::glam::I64Vec3::new(1_000_000_000_000, 0, 0),
            origin: DVec3::ZERO,
            velocity: DVec3::ZERO,
            orientation: DQuat::from_xyzw(0.0, 0.0, 1.0, 0.0),
            angular_velocity: DVec3::ZERO,
        };
        let parent_level = level(
            T,
            Some(HopRow {
                child: RealmId::System(7),
                placement: spun,
            }),
            vec![row(
                RealmId::System(9),
                FrameRef::SystemSpace { system_seed: 9 },
                // THE REAL GALAXY STEP, deliberately — this is the one cross-rung fold in the file.
                FrameRef::GalaxySpace { galaxy_seed: 1 },
                DVec3::X,
                T,
            )],
        );
        let fresh_leaf = level(T, None, vec![]);
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), GALAXY],
            &[&fresh_leaf, &parent_level],
            2,
            &[],
        );
        assert_eq!(out.rotated_refused, 0);
        assert_eq!(
            out.cross_tier_refused, 0,
            "a two-trillion-metre lever still has a fine count"
        );
        assert_eq!(
            out.rows.len(),
            2,
            "the galaxy body + the sibling row both folded"
        );
        let sibling = out
            .rows
            .iter()
            .find(|r| r.realm == RealmId::System(9))
            .expect("sibling row");
        // In System(7)'s frame: the sibling is (1 − 2e12) m along the galaxy's +x, and a half-turn
        // maps that to +(2e12 − 1) m along System(7)'s own +x. Refined into millimetre cells
        // (2048 per galaxy cell) with the one-metre residual folded into the integer half: exact.
        assert_eq!(
            sibling.pose.pos.cell(),
            vd_core::glam::I64Vec3::new(2_047_999_999_998_976, 0, 0),
            "the hop's integer anchor rides through the fold in the integer half, exactly"
        );
        assert_eq!(
            pm(&sibling.pose),
            DVec3::new(2_000_000_000_000.0 - 1.0, 0.0, 0.0),
            "the half-turned lever, exact"
        );

        // The gateway-side counter arms stay real code with a pinned contract regardless:
        // every `FrameError` variant lands on its named counter (§2.6.6), driven directly.
        let mut out = Composed::default();
        count_refusal(
            &mut out,
            FrameError::InstantMismatch {
                book_at: T,
                pose_at: UniverseTick(1),
            },
        );
        count_refusal(&mut out, FrameError::RotationBeyondExactReach);
        count_refusal(&mut out, FrameError::UnknownSourceFrame);
        count_refusal(&mut out, FrameError::UnknownDestFrame);
        // The ladder's own refusal, on its own row. ★ S9: this is no longer "these two levels count
        // differently" — that works now — but "this distance has no count in the finer unit". It shares
        // no counter with the others, because that and "I do not know that frame" are different
        // failures and a shared bucket would hide which.
        count_refusal(
            &mut out,
            FrameError::CrossTierCrossing(vd_core::pose::TierConversionError::BeyondReach {
                from: vd_core::pose::Tier::Galaxy,
                to: vd_core::pose::Tier::Fine,
                widest_cells: 1,
                max_cells: 0,
            }),
        );
        assert_eq!(
            (
                out.instant_refused,
                out.rotated_refused,
                out.alien_rows,
                out.cross_tier_refused
            ),
            (1, 1, 2, 1)
        );
    }

    #[test]
    fn alien_rows_and_invalid_hops_cap_the_fold_fail_closed() {
        // A row stating a tail frame other than its level's: alien, dropped, counted.
        let leaf_level = level(
            T,
            None,
            vec![row(RealmId::Planet(7), planet(), galaxy(), DVec3::X, T)],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7)],
            &[&leaf_level],
            1,
            &[],
        );
        assert_eq!(out.alien_rows, 1);
        assert_eq!(out.rows.len(), 0);

        // A hop naming the WRONG child: the prefix caps there (nothing above folds).
        let (authors, fresh_leaf, _) = two_level_fixture();
        let wrong_hop = level(
            T,
            Some(hop(RealmId::System(99), DVec3::X, DVec3::ZERO)),
            vec![row(
                RealmId::System(9),
                FrameRef::SystemSpace { system_seed: 9 },
                galaxy(),
                DVec3::X,
                T,
            )],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&fresh_leaf, &wrong_hop],
            2,
            &[],
        );
        assert_eq!(out.hop_invalid, 1);
        assert_eq!(out.fresh_levels, 1, "capped below the invalid hop");

        // A hop level with NO rows cannot state its own frame: same cap, same counter.
        let rowless = level(
            T,
            Some(hop(RealmId::System(7), DVec3::X, DVec3::ZERO)),
            vec![],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&fresh_leaf, &rowless],
            2,
            &[],
        );
        assert_eq!(out.hop_invalid, 1);

        // A hop level with rows but NO hop at all: the same fail-closed cap.
        let hopless = level(
            T,
            None,
            vec![row(
                RealmId::System(9),
                FrameRef::SystemSpace { system_seed: 9 },
                galaxy(),
                DVec3::X,
                T,
            )],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&fresh_leaf, &hopless],
            2,
            &[],
        );
        assert_eq!(out.hop_invalid, 1);
    }

    #[test]
    fn a_three_level_chain_dedups_the_mid_author_measuring_the_agreement() {
        // §2.6.5 step 7's dedup arm proper: a realm that is BOTH a chain author (its hop-derived
        // body entered at level 1) and a child row (its parent's roster at level 2) resolves to
        // ONE entry — the parent's authored placement row — with the two sources' f64 agreement
        // MEASURED (exact zero under identity orientations, the §2.12 bound).
        let mid = GALAXY; // the mid author: leaf System(7) ⊂ System(0) ⊂ System(42)
        let grand = RealmId::System(42);
        let grand_frame = FrameRef::SystemSpace { system_seed: 42 };
        let leaf_level = level(T, None, vec![]);
        // System(0) sits at 1000 in System(42); System(7) sits at 100 in System(0).
        let mid_level = level(
            T,
            Some(hop(
                RealmId::System(7),
                DVec3::new(100.0, 0.0, 0.0),
                DVec3::ZERO,
            )),
            vec![row(
                RealmId::System(7),
                sys(),
                galaxy(),
                DVec3::new(100.0, 0.0, 0.0),
                T,
            )],
        );
        let grand_level = level(
            T,
            Some(hop(mid, DVec3::new(1000.0, 0.0, 0.0), DVec3::ZERO)),
            vec![row(
                mid,
                galaxy(),
                grand_frame,
                DVec3::new(1000.0, 0.0, 0.0),
                T,
            )],
        );
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &[RealmId::System(7), mid, grand],
            &[&leaf_level, &mid_level, &grand_level],
            3,
            &[],
        );
        assert_eq!(out.fresh_levels, 3);
        // ONE entry for the mid author (hop body replaced by the grand's child row), plus the
        // grandparent's own body. Both at −100 / −1100 in the leaf frame.
        assert_eq!(out.rows.len(), 2);
        let mid_row = out.rows.iter().find(|r| r.realm == mid).expect("mid row");
        assert_eq!(pm(&mid_row.pose), DVec3::new(-100.0, 0.0, 0.0));
        assert_eq!(
            mid_row.stratum, 2,
            "the surviving entry is the parent's child row"
        );
        assert_eq!(
            mid_row.parent,
            Some(grand),
            "a mid chain author parents one level up — stated identically by its body row \
             (C1 fill) and the grand's child row, so the dedup cannot change it"
        );
        let grand_row = out
            .rows
            .iter()
            .find(|r| r.realm == grand)
            .expect("grand body");
        assert_eq!(pm(&grand_row.pose), DVec3::new(-1100.0, 0.0, 0.0));
        // The agreement was measured on BOTH overlaps (origin row + mid dedup): exact.
        assert_eq!(out.dedup_disagree, 0);
        assert_eq!(out.dedup_max_dev_cells, 0);
        // An empty ingest rosters nothing (the pre-first-level shape the admission refuses on).
        assert_eq!(WindowIngest::default().rostered().count(), 0);
    }

    /// ★ A STATIC ROW LEAVES WITH ITS CHILD (2026-09-04, the eighth flight): once a membership
    /// verdict is held, a static roster row of a realm it does not name is not folded into a level.
    /// Does a STATIC roster row, stamped at the tick its roster was sent, compose through a hop at a
    /// LATER tick — or is it refused for its instant? (The ninth flight's `window_instant_mismatch`
    /// rose ~10/s from the first hand-over; this pins which side the static rows are on.)
    #[test]
    fn a_static_row_composes_through_a_hop_at_a_later_tick() {
        let t = tuning();
        let mut parent = WindowIngest::default();
        let t0 = UniverseTick(90);
        let parked = row(RealmId::Planet(43), planet(), sys(), DVec3::X, t0);
        parent.ingest_static_rows(vec![parked], t0);
        let hop = HopRow {
            child: RealmId::System(7),
            placement: vd_core::frame::FramePlacement::moving(
                DVec3::new(1.0, 0.0, 0.0),
                DVec3::ZERO,
            ),
        };
        assert_eq!(
            parent.ingest_frame(level(T, Some(hop), vec![]), &t),
            Ingested::Applied
        );
        let leaf = WindowIngest::default();
        let mut leaf_ring = leaf;
        assert_eq!(
            leaf_ring.ingest_frame(level(T, None, vec![]), &t),
            Ingested::Applied
        );
        let levels = [
            leaf_ring.level_at(T).expect("leaf"),
            parent.level_at(T).expect("parent"),
        ];
        let out = compose(
            RealmId::System(7),
            planet(),
            T,
            &[RealmId::System(7), RealmId::System(0)],
            &levels,
            2,
            &[&leaf_ring, &parent],
        );
        assert_eq!(
            (
                out.instant_refused,
                out.rows
                    .iter()
                    .filter(|r| r.realm == RealmId::Planet(43))
                    .count()
            ),
            (0, 1),
            "a static row is time-invariant: it composes at every later tick, never refused"
        );
    }

    /// The older code's own merge, as it stood before F8-15c: each level took a copy of each still child that the
    /// verdict names and that the level does not state itself. (Without a verdict: each one.)
    fn merge_static(
        level: &WindowLevel,
        statics: &[RealmSnap],
        members: Option<&[RealmId]>,
    ) -> Vec<RealmSnap> {
        let mut rows = level.rows.clone();
        for s in statics {
            let named = members.is_none_or(|members| members.contains(&s.realm));
            if named & !rows.iter().any(|r| r.realm == s.realm) {
                let mut row = *s;
                row.pose.universe_tick = level.at;
                rows.push(row);
            }
        }
        rows
    }

    /// ★ G-ROSTER (F8-15c): the still children that stand apart make the same roster as the older merge, for each way
    /// that a mover, a still child and the verdict can meet: a child that moves alone, that stands still alone, that is
    /// stated on both lanes, that the verdict does not name, and a roster whose author names it out of order or twice.
    #[test]
    fn g_roster_the_still_children_apart_make_the_older_merge() {
        let t = tuning();
        let at = UniverseTick(T.0 + 4);
        let moving = |seed: u64| row(RealmId::Planet(seed), planet(), sys(), DVec3::X, at);
        let still = |seed: u64| row(RealmId::Planet(seed), planet(), sys(), DVec3::Y, T);
        let mut cases = 0u32;
        for word in 0u32..256 {
            let said = |shift: u32| (0u32..4).filter(move |k| (word >> (shift + k)) & 1 == 1);
            let movers: Vec<RealmSnap> = said(0).map(|k| moving(k.into())).collect();
            // The author states its still children from the last to the first, and one of them a second time,
            // elsewhere.
            let mut statics: Vec<RealmSnap> = said(4).map(|k| still(k.into())).collect();
            statics.reverse();
            let again = statics.first().map(|s| RealmSnap {
                pose: StampedPose::at_rest(sys(), DVec3::Z, T),
                ..*s
            });
            statics.extend(again);
            for members in [
                None,
                Some(vec![]),
                Some(vec![0, 2]),
                Some(vec![0, 1, 2, 3]),
                Some(vec![7]),
            ] {
                let named = |seeds: Vec<u64>| seeds.into_iter().map(RealmId::Planet).collect();
                let members: Option<Vec<RealmId>> = members.map(named);
                let mut window = WindowIngest::default();
                window.ingest_static_rows(statics.clone(), T);
                if let Some(members) = &members {
                    window.ingest_membership(members, &[]);
                }
                let stated = level(at, None, movers.clone());
                assert_eq!(window.ingest_frame(stated.clone(), &t), Ingested::Applied);
                let mut older = merge_static(&stated, &statics, members.as_deref());
                let roster = window.roster_at(at).expect("held");
                let mut now: Vec<RealmSnap> = roster.rows().collect();
                for row in &older {
                    assert_eq!(roster.row_of(row.realm), Some(*row));
                }
                let absent = (0..10).map(RealmId::Planet);
                let absent = absent.filter(|r| older.iter().all(|row| row.realm != *r));
                assert_eq!(absent.filter_map(|r| roster.row_of(r)).count(), 0);
                older.sort_by_key(|r| r.realm);
                now.sort_by_key(|r| r.realm);
                assert_eq!(now, older, "{word:#010b} {members:?}");
                cases += 1;
            }
        }
        assert_eq!(cases, 1_280);
    }

    #[test]
    fn a_static_row_of_a_realm_the_membership_does_not_name_is_not_folded() {
        let t = tuning();
        let mut ing = WindowIngest::default();
        let named = row(
            RealmId::Planet(43),
            planet(),
            sys(),
            DVec3::new(9.0, 0.0, 0.0),
            T,
        );
        let gone = row(
            RealmId::Planet(44),
            planet(),
            sys(),
            DVec3::new(7.0, 0.0, 0.0),
            T,
        );
        ing.ingest_static_rows(vec![named, gone], T);
        // No verdict yet: both fold.
        assert_eq!(
            ing.ingest_frame(level(T, None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ing.roster_at(T).expect("held").rows().count(), 2);
        // The verdict names only the first: the held level and a later one carry only that one, and so they do when the
        // roster is stated again.
        ing.ingest_membership(&[RealmId::Planet(43)], &[]);
        assert_eq!(ing.roster_at(T).expect("held").rows().count(), 1);
        let later = UniverseTick(T.0 + 1);
        assert_eq!(
            ing.ingest_frame(level(later, None, vec![]), &t),
            Ingested::Applied
        );
        let rows: Vec<RealmId> = ing
            .roster_at(later)
            .expect("held")
            .rows()
            .map(|r| r.realm)
            .collect();
        assert_eq!(rows, vec![RealmId::Planet(43)]);
        ing.ingest_static_rows(vec![named, gone], later);
        assert_eq!(ing.roster_at(later).expect("held").rows().count(), 1);
    }

    /// ★ G-VERDICT-NOBODY (F8-15e part (d), ruling PH83; the step 1 plan's §3.123): "no list came yet" and "a list that
    /// names nobody" are two things. Two hulls stand parked in System 7. Before the first list the picture holds both;
    /// the first list names nobody, and it holds none. Then a list names one of them, and that one leaves again.
    /// PREDICTED on the text before: FAILS (an empty list was read as no list, so each parked hull stood in the
    /// picture).
    #[test]
    fn g_verdict_nobody_a_list_that_names_nobody_is_a_list() {
        let at_m = DVec3::new(9.0, 0.0, 0.0);
        let parked = |seed: u64| row(RealmId::Planet(seed), planet(), sys(), at_m, T);
        let mut window = WindowIngest::default();
        window.ingest_static_rows(vec![parked(43), parked(44)], T);
        let whole = level(T, None, vec![]);
        assert_eq!(window.ingest_frame(whole, &tuning()), Ingested::Applied);
        let stands = |window: &WindowIngest| -> Vec<RealmId> {
            let roster = window.roster_at(T).expect("held");
            roster.rows().map(|row| row.realm).collect()
        };
        let (near, far) = (RealmId::Planet(43), RealmId::Planet(44));
        assert_eq!(stands(&window), [near, far]);
        window.ingest_membership(&[], &[]);
        assert_eq!(stands(&window), []);
        window.ingest_membership(&[near], &[]);
        assert_eq!(stands(&window), [near]);
        window.ingest_membership(&[], &[near]);
        assert_eq!(stands(&window), []);
        window.ingest_static_rows(vec![parked(43), parked(44)], T);
        assert_eq!(stands(&window), []);
    }

    /// ★ G-VERDICT-HEALS (F8-15e part (d)): nobody said that a ship left. The star system's computer started again under
    /// its own number in that moment, and its new life does not know what the older one had said. Each keep-alive brings
    /// the whole list; three of them in a row do not name the ship, so it leaves the picture. PREDICTED on the text
    /// before: FAILS (the ship stood in the list for good).
    #[test]
    fn g_verdict_heals_a_realm_that_three_lists_in_a_row_leave_out_has_left() {
        let (ship, third) = (RealmId::Ship(vd_core::EntityId(5)), RealmId::Planet(3));
        let second = RealmId::Planet(2);
        let named = |window: &WindowIngest| {
            [ship, third, second].map(|realm| is_drawn(realm, &[], &[window]))
        };
        let mut window = WindowIngest::default();
        window.ingest_membership(&[ship, third], &[]);
        for _ in 1..=2 {
            window.ingest_membership(&[third], &[]);
            assert_eq!(named(&window), [true, true, false]);
        }
        // A word that says only who came in is no list: it makes nobody older.
        window.ingest_membership(&[second], &[]);
        assert_eq!(named(&window), [true, true, true]);
        window.ingest_membership(&[second, third], &[]);
        assert_eq!(named(&window), [false, true, true]);
        // The ship is named again: it has three lists again.
        window.ingest_membership(&[ship], &[]);
        for _ in 1..=2 {
            window.ingest_membership(&[second, third], &[]);
            assert_eq!(named(&window), [true, true, true]);
        }
        window.ingest_membership(&[second, third], &[]);
        assert_eq!(named(&window), [false, true, true]);
        // Lists that name nobody are lists too.
        for names_them in [true, true, false] {
            window.ingest_membership(&[], &[]);
            assert_eq!(named(&window), [false, names_them, names_them]);
        }
    }

    /// ★ G-VERDICT-QUIET (F8-15e part (d)): each keep-alive brings the same list again, and no picture is made again
    /// for it. PREDICTED on the text before: FAILS (each session's looks were made again twice a second).
    #[test]
    fn g_verdict_quiet_the_same_list_again_changes_no_look() {
        let (third, second) = (RealmId::Planet(3), RealmId::Planet(2));
        let mut window = WindowIngest::default();
        window.ingest_membership(&[third, second], &[]);
        let looks = window.looks_rev();
        for _ in 0..10 {
            window.ingest_membership(&[third, second], &[]);
        }
        assert_eq!(window.looks_rev(), looks);
        window.ingest_membership(&[], &[second]);
        assert_eq!(window.looks_rev(), looks + 1);
    }

    /// The two bags that a picture makes a look from are the ones that the selection of the bag reads ([`scene_bag`]):
    /// both of them for a realm that is drawn, and none for a marker alone, for a realm that nobody states and for a
    /// realm that is not drawn.
    #[test]
    fn the_sources_of_a_look_are_the_bags_that_the_selection_reads() {
        let (drawn, dark, unsaid) = (RealmId::Planet(7), RealmId::Planet(8), RealmId::Planet(9));
        let mut own = WindowIngest::default();
        let mut parent = WindowIngest::default();
        for realm in [drawn, dark] {
            assert!(own.ingest_body(realm, &BodyStmt::SelfLook { bag: vec![1] }, T));
        }
        assert!(own.ingest_body(unsaid, &BodyStmt::Marker { luma: vec![2] }, T));
        parent.ingest_membership(&[drawn, unsaid], &[]);
        let sources = |parent: &WindowIngest, realm| look_sources(realm, &[], &[&own, parent]);
        let bare = sources(&parent, drawn).expect("a member that states a look");
        assert_eq!(bare.own.bag(), [1]);
        assert_eq!(bare.charter, None);
        assert_eq!(sources(&parent, dark), None, "no window's verdict names it");
        assert_eq!(sources(&parent, unsaid), None, "a marker is no look");
        assert!(parent.ingest_body(drawn, &BodyStmt::Charter { bag: vec![9] }, T));
        let told = sources(&parent, drawn).and_then(|s| s.charter);
        assert_eq!(told.as_ref().map(|c| c.bag()), Some([9].as_slice()));
        for realm in [drawn, dark, unsaid] {
            let made = scene_bag(realm, &[], &[&own, &parent]);
            assert_eq!(made.is_empty(), sources(&parent, realm).is_none());
        }
    }

    /// ★ EACH CHANGE OF A LOOK MOVES THE NUMBER OF THE LOOKS (F8-15c, ruling PH83; asked for by the review of its
    /// code): a picture that was made at the same number is not made again, so a change that leaves the number alone
    /// never reaches a client. PREDICTED: PASSES; it FAILS for a door, a verdict or a prune that changes what a look is
    /// made from and says nothing.
    ///
    /// **Example.** A moon's look comes through its planet's forwarded picture. The planet's computer stops, and one
    /// hold later the moon goes dark: the number moves at that tick, so the client is told.
    #[test]
    fn each_change_of_a_look_moves_the_number_of_the_looks() {
        const MOON: RealmId = RealmId::Planet(31);
        fn says(window: &mut WindowIngest, bag: u8, at: u64) {
            let look = BodyStmt::SelfLook { bag: vec![bag] };
            assert!(window.ingest_body(MOON, &look, UniverseTick(at)));
        }
        fn states(window: &mut WindowIngest, bag: u8) {
            let charter = BodyStmt::Charter { bag: vec![bag] };
            assert!(window.ingest_body(MOON, &charter, UniverseTick(100)));
        }
        // The window hears each level up to tick `at`, and what is older than a look may be goes. (★ CORRECTED by F8-15e
        // part (i): an age counts the levels, and the test jumped over them.)
        fn runs_to(window: &mut WindowIngest, at: u64) {
            let from = window.newest().map_or(at, |newest| newest.0 + 1);
            for at in from..=at {
                let head = level(UniverseTick(at), None, vec![]);
                assert_eq!(window.ingest_frame(head, &tuning()), Ingested::Applied);
            }
            window.prune_stale(&tuning());
        }
        type Step = (&'static str, fn(&mut WindowIngest), bool);
        let steps: [Step; 14] = [
            ("the first level", |w| runs_to(w, 100), false),
            ("a look that no verdict names", |w| says(w, 1, 100), false),
            (
                "the verdict names it",
                |w| w.ingest_membership(&[MOON], &[]),
                true,
            ),
            ("the same look again", |w| says(w, 1, 101), false),
            ("another look", |w| says(w, 2, 102), true),
            ("a charter", |w| states(w, 1), true),
            ("the same charter again", |w| states(w, 1), false),
            ("another charter", |w| states(w, 2), true),
            (
                "the verdict lets go of it",
                |w| w.ingest_membership(&[], &[MOON]),
                true,
            ),
            (
                "it is forwarded",
                |w| w.admit_interior(MOON, UniverseTick(100)),
                true,
            ),
            (
                "it is forwarded again",
                |w| w.admit_interior(MOON, UniverseTick(101)),
                false,
            ),
            // A look lives 7 ticks here: at tick 109 what stands at tick 101 is gone, and the look of tick 102 stands.
            ("the forwarding ends", |w| runs_to(w, 109), true),
            (
                "the verdict names it again",
                |w| w.ingest_membership(&[MOON], &[]),
                true,
            ),
            ("its look ends", |w| runs_to(w, 110), true),
        ];
        let mut window = WindowIngest::default();
        for (what, step, changes) in steps {
            let before = (look_sources(MOON, &[], &[&window]), window.looks_rev());
            step(&mut window);
            let after = (look_sources(MOON, &[], &[&window]), window.looks_rev());
            assert_eq!(before.0 != after.0, changes, "{what}: the look");
            assert!((before.1 < after.1) | !changes, "{what}: the number stands");
        }
    }

    /// The roster of each level as the folds of these tests read it: a level with its window's still children, and a
    /// bare level where no window stands beside it.
    pub(super) fn rosters<'a>(
        levels: &[&'a WindowLevel],
        ingests: &[&'a WindowIngest],
    ) -> Vec<Roster<'a>> {
        let windows = ingests.iter().copied().map(Some);
        let windows = windows.chain(std::iter::repeat(None));
        levels
            .iter()
            .copied()
            .zip(windows)
            .map(|(level, window)| {
                let still = window.map_or(&crate::still::NOBODY, |w| &w.still);
                Roster { level, still }
            })
            .collect()
    }

    fn folded(t: UniverseTick, fresh_levels: usize, rows: Vec<ComposedRow>) -> Composed {
        Composed {
            at: t,
            rows,
            fresh_levels,
            ..Composed::default()
        }
    }

    /// The fixtures' tick rate (a fixture value: seconds per tick for the relay advance).
    pub(super) const TEST_TICK_HZ: u32 = 20;

    fn one_row(realm: RealmId, stratum: usize, t: UniverseTick) -> ComposedRow {
        ComposedRow {
            parent: None,
            realm,
            frame: sys(),
            pose: StampedPose::at_rest(sys(), DVec3::X, t),
            stratum,
        }
    }

    #[test]
    fn the_scene_bumps_its_epoch_on_chain_change_and_holds_monotone_t() {
        let t = tuning();
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7), GALAXY];
        // First derivation: origin set, epoch 0 → 1.
        let r = scene.advance(RealmId::System(7), &authors, Some(folded(T, 2, vec![])), &t);
        assert!(r.epoch_bumped);
        assert_eq!(scene.origin_epoch, 1);
        assert_eq!(scene.newest(), Some(T));
        // Same chain, newer fold: no bump.
        let r = scene.advance(
            RealmId::System(7),
            &authors,
            Some(folded(UniverseTick(101), 2, vec![])),
            &t,
        );
        assert!(!r.epoch_bumped);
        // The SAME tick re-folded: a quiet no-op, never a stall.
        let r = scene.advance(
            RealmId::System(7),
            &authors,
            Some(folded(UniverseTick(101), 2, vec![])),
            &t,
        );
        assert!(!r.stalled);
        // A would-be REWIND freezes, counted (§2.6.3 monotone-T).
        let r = scene.advance(
            RealmId::System(7),
            &authors,
            Some(folded(UniverseTick(90), 2, vec![])),
            &t,
        );
        assert!(r.stalled);
        assert_eq!(
            scene.newest(),
            Some(UniverseTick(101)),
            "the rewind never landed"
        );
        // No common tick at all: the whole scene holds, one count per chain level.
        let r = scene.advance(RealmId::System(7), &authors, None, &t);
        assert_eq!(r.holds, 2);
        // A chain EXTENSION under the same origin: the epoch bumps but the ring (same origin
        // frame — still comparable) is KEPT and only departed authors leave the hold.
        let wider = vec![RealmId::System(7), GALAXY, RealmId::System(3)];
        let r = scene.advance(
            RealmId::System(7),
            &wider,
            Some(folded(UniverseTick(102), 3, vec![])),
            &t,
        );
        assert!(r.epoch_bumped);
        assert_eq!(scene.origin_epoch, 2);
        assert_eq!(scene.newest(), Some(UniverseTick(102)), "the ring survived");
        // A crossing (new origin) with NO fold at all: there is no picture to swap TO, so the
        // swap WAITS (2026-09-14, the boarding measurement — a swap onto a fold that does not
        // cover the chain ships a level of one row), for as long as that takes (the physics
        // track's F8-15e part (g)). The first fold swaps: the epoch bumps and the ring resets
        // whole, so an older tick of the new realm lands.
        let hull = RealmId::Planet(7);
        for _ in 0..3 * t.hold_ttl_ticks {
            let r = scene.advance(hull, &[hull], None, &t);
            assert_eq!((r.swap_deferred, r.epoch_bumped), (true, false));
        }
        assert_eq!(scene.origin_epoch, 2);
        assert_eq!(scene.newest(), Some(UniverseTick(102)));
        let first = folded(UniverseTick(90), 1, vec![]);
        let r = scene.advance(hull, &[hull], Some(first), &t);
        assert!(r.epoch_bumped & !r.swap_deferred & !r.swap_forced);
        assert_eq!(scene.origin_epoch, 3);
        assert_eq!(scene.newest(), Some(UniverseTick(90)));
    }

    #[test]
    fn a_stale_stratum_holds_at_its_last_composed_poses_then_exits_by_the_derived_ttl() {
        let t = tuning(); // hold ttl 5
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7), GALAXY];
        // Tick 100: both strata fresh; the galaxy stratum's rows are in the ring.
        let full = folded(
            T,
            2,
            vec![
                one_row(RealmId::Planet(7), 0, T),
                one_row(RealmId::System(9), 1, T),
            ],
        );
        let _ = scene.advance(RealmId::System(7), &authors, Some(full), &t);
        assert!(scene.held.is_empty());
        // Tick 101: the galaxy hop lags — stratum 1 HOLDS at its last composed rows, advanced to
        // the fold's tick by their relative velocity (at rest here: the pose stands, the stamp
        // moves — 2026-09-05).
        let partial = folded(
            UniverseTick(101),
            1,
            vec![one_row(RealmId::Planet(7), 0, UniverseTick(101))],
        );
        let r = scene.advance(RealmId::System(7), &authors, Some(partial), &t);
        assert_eq!(r.holds, 1);
        assert_eq!(scene.held.len(), 1);
        assert_eq!(scene.held[0].author, GALAXY);
        assert_eq!(
            scene.held[0].rows,
            vec![one_row(RealmId::System(9), 1, UniverseTick(101))]
        );
        assert_eq!(scene.held[0].held_for, 0);
        // ★ CORRECTED by F8-15e part (i): its age is the number of the pictures that were made since. The test read it off
        // the ticks before, and jumped over four of them. (No picture is made at tick 102.) Inside the TTL it stays.
        let late = |at: u64| {
            let at = UniverseTick(at);
            Some(folded(at, 1, vec![one_row(RealmId::Planet(7), 0, at)]))
        };
        for age in 1..=t.hold_ttl_ticks {
            let r = scene.advance(RealmId::System(7), &authors, late(102 + age), &t);
            assert_eq!((r.holds, r.dead_hops), (1, 0));
            assert_eq!(scene.held[0].held_for, age);
        }
        // One picture past the derived TTL: the DEAD-HOP EXIT removes the stratum cleanly.
        let past = 103 + t.hold_ttl_ticks;
        let r = scene.advance(RealmId::System(7), &authors, late(past), &t);
        assert_eq!(r.dead_hops, 1);
        assert!(scene.held.is_empty());
        // HEAL: the hop resumes fresh — no stratum held any more.
        let healed = UniverseTick(past + 1);
        let full = folded(
            healed,
            2,
            vec![
                one_row(RealmId::Planet(7), 0, healed),
                one_row(RealmId::System(9), 1, healed),
            ],
        );
        let r = scene.advance(RealmId::System(7), &authors, Some(full), &t);
        assert_eq!(r.holds, 0);
        assert!(scene.held.is_empty());
    }

    /// ★ A PICTURE KEEPS ITS NEWEST FOLD ALONE, AND POINTS AT IT (F8-15c): the sessions of one realm share one fold. A
    /// session that holds a stratum beside it draws more than the fold, so nobody may take the fold's rows for its
    /// picture.
    #[test]
    fn a_picture_points_at_the_newest_fold_and_says_when_it_draws_more() {
        let t = tuning();
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7), GALAXY];
        let planet_at = |t| one_row(RealmId::Planet(7), 0, t);
        let far_at = |t| one_row(RealmId::System(9), 1, t);
        let mut show = |fold: &Arc<Composed>| {
            let fold = Some(Arc::clone(fold));
            let _ = scene.advance_covering(RealmId::System(7), &authors, fold, &t, true, false);
            scene.clone()
        };
        let first = Arc::new(folded(T, 2, vec![planet_at(T), far_at(T)]));
        let shown = show(&first);
        assert!(shown.draws_only(&first));
        assert_eq!(shown.drawn_row(RealmId::System(9)), Some(&far_at(T)));
        assert_eq!(shown.drawn_row(RealmId::System(3)), None);
        // The galaxy's level is late: its stratum is held beside the newer fold, which is another fold than the first.
        let t1 = UniverseTick(T.0 + 1);
        let late = Arc::new(folded(t1, 1, vec![planet_at(t1)]));
        let shown = show(&late);
        assert_eq!(shown.newest(), Some(t1));
        assert!(!shown.draws_only(&first), "the older fold left");
        assert!(
            !shown.draws_only(&late),
            "a held row stands beside the fold"
        );
        let drawn: Vec<ComposedRow> = shown.drawn_rows().cloned().collect();
        assert_eq!(drawn, [planet_at(t1), far_at(t1)]);
        assert_eq!(shown.drawn_row(RealmId::System(9)), Some(&far_at(t1)));
        // Two strata that are held can name one realm: the first one's row stands, and it stands once.
        let mut twice = shown;
        twice.held.push(HeldStratum {
            author: RealmId::System(5),
            rows: vec![one_row(RealmId::System(9), 3, t1)],
            held_for: 0,
        });
        let drawn: Vec<ComposedRow> = twice.drawn_rows().cloned().collect();
        assert_eq!(drawn, [planet_at(t1), far_at(t1)]);
        // It is whole again: the picture is the fold and nothing else.
        let t2 = UniverseTick(T.0 + 2);
        let whole = Arc::new(folded(t2, 2, vec![planet_at(t2), far_at(t2)]));
        assert!(show(&whole).draws_only(&whole));
    }

    #[test]
    fn the_deviation_metric_is_exact_at_zero_and_at_any_magnitude() {
        let a = StampedPose::at_rest(sys(), DVec3::new(1.0, 2.0, 3.0), T);
        assert_eq!(pos_dev_cells(&a, &a), 0);
        // 0.5 m = 512 fine cells, exactly.
        let b = StampedPose::at_rest(sys(), DVec3::new(1.0, 2.0, 3.5), T);
        assert_eq!(pos_dev_cells(&a, &b), 512);
        // The re-expression's whole point: at a galaxy-radius magnitude (2.25e15 m ≈ 2.3e18 cells) the
        // nanometre gauge saturated u64 and read a constant; the cell gauge is exact.
        let far = StampedPose {
            pos: vd_core::pose::LatticePos::at(
                vd_core::glam::I64Vec3::new(2_302_454_276_514_729_984, 0, 0),
                DVec3::ZERO,
            ),
            ..a
        };
        assert_eq!(pos_dev_cells(&a, &far), 2_302_454_276_514_729_984 - 1024);
        // A NaN residual cannot poison the integer gauge (0 cells); the bit-level
        // `dedup_disagree` counter beside it is what catches residual-only garbage.
        let nan = StampedPose {
            pos: vd_core::pose::LatticePos::at(a.pos.cell(), DVec3::new(f64::NAN, 0.0, 0.0)),
            ..a
        };
        assert_eq!(pos_dev_cells(&a, &nan), 0);
        assert_ne!(a.pos, nan.pos, "dedup_disagree still fires on the residual");
    }

    #[test]
    fn zero_windows_and_zero_sessions_mean_zero_composer_state() {
        // The structural teardown truth at the module level: a default ingest and a default
        // scene hold NOTHING — every byte of composer state lives inside a window record or a
        // session record, both of which the gateway drops at close (asserted end-to-end by the
        // gateway's teardown test).
        let ingest = WindowIngest::default();
        assert_eq!(ingest, WindowIngest::default());
        assert!(!ingest.confirmed(&tuning()));
        let scene = ShadowScene::default();
        assert_eq!(scene.origin, None);
        assert_eq!(scene.origin_epoch, 0);
        assert!(scene.fold.is_none() & scene.held.is_empty());
    }

    // ===== Slice C1 — the LIVE emissions' helpers (§2.4/§2.6.5 steps 5–8) ====================

    /// ★ B140: the composed look carries the charter the realm's PARENT stated about it, from whichever chain window
    /// holds it — the bag a client reads exactly as a realm stating its own charter used to produce; the look alone where
    /// no charter is held or the charter's bag is unreadable; nothing where no look is held. Newest charter wins.
    #[test]
    fn a_realms_composed_look_carries_its_parents_charter() {
        let realm = RealmId::Planet(7);
        let outline = vd_core::geometry::Boundary::Shell { r: 6.37e6 };
        let surface = vd_core::look::SurfaceStmt {
            frame: FrameRef::PlanetCentered { planet_seed: 7 },
            generator: 0x2298,
        };
        let charter = |g: u32| vd_core::look::BodyCharter {
            gravity_mm_s2: g,
            bulk_density_kgm3: 5_513,
            escape_velocity_mps: 11_185,
            insolation_q12: 3_065,
            t_eq_mk: 236_785,
            t_surface_mk: None,
            bond_albedo_q12: 1_228,
            mu_q8: None,
            scale_height_m: None,
            p_surf_pa: None,
            tau_vis_q12: None,
            tau_ir_q12: None,
            day_s: Some(259_597),
            obliquity_cos_q1024: Some(586),
            water_km3: None,
            sea_offset_mm: None,
            elastic_thickness_m: None,
            ecc_q16: 1_130,
            year_s: 34_766_100,
            flags: vd_core::look::CHARTER_FLAG_SOLID_SURFACE,
            gm_m3_s2: 398_600_441_800_000,
        };
        let own =
            vd_core::look::surface_look_bag_told(&outline, None, &surface, Some([1, 2]), None);
        let mut child_window = WindowIngest::default();
        let mut parent_window = WindowIngest::default();
        // No look held: nothing composes.
        assert_eq!(composed_look(realm, &[&child_window, &parent_window]), None);
        assert!(child_window.ingest_body(realm, &BodyStmt::SelfLook { bag: own.clone() }, T));
        // The look alone, before the parent's statement lands.
        assert_eq!(
            composed_look(realm, &[&child_window, &parent_window]),
            Some(own.clone())
        );
        // The parent's charter, on the PARENT's window: composed in.
        assert!(parent_window.ingest_body(
            realm,
            &BodyStmt::Charter {
                bag: vd_core::look::charter_bag(&charter(9_818))
            },
            T
        ));
        assert_eq!(
            parent_window.charter_of(realm),
            Some(vd_core::look::charter_bag(&charter(9_818)).as_slice())
        );
        let composed = composed_look(realm, &[&child_window, &parent_window]).expect("composes");
        assert_eq!(
            composed,
            vd_core::look::surface_look_bag_with(
                &outline,
                None,
                &surface,
                Some(&charter(9_818)),
                Some([1, 2])
            )
        );
        // The bag selection serves the composed look to a member.
        child_window.ingest_membership(&[realm], &[]);
        assert_eq!(
            scene_bag(realm, &[], &[&child_window, &parent_window]),
            composed
        );
        // An older charter is refused; a newer one wins.
        assert!(!parent_window.ingest_body(
            realm,
            &BodyStmt::Charter {
                bag: vd_core::look::charter_bag(&charter(1))
            },
            UniverseTick(T.0 - 1)
        ));
        // An unreadable charter bag never costs the look: the look alone composes.
        assert!(parent_window.ingest_body(realm, &BodyStmt::Charter { bag: vec![9] }, T));
        assert_eq!(
            composed_look(realm, &[&child_window, &parent_window]),
            Some(own.clone())
        );
        // ★ SL1 clause 3: a charter the realm states about ITSELF never reaches a client — taken out where the parent
        // states none, replaced by the parent's where it does.
        let self_stated = vd_core::look::surface_look_bag_with(
            &outline,
            None,
            &surface,
            Some(&charter(1_234)),
            Some([1, 2]),
        );
        assert!(child_window.ingest_body(
            realm,
            &BodyStmt::SelfLook {
                bag: self_stated.clone()
            },
            UniverseTick(T.0 + 1)
        ));
        assert_eq!(
            composed_look(realm, &[&child_window, &parent_window])
                .map(|bag| { vd_core::look::charter_of_bag(&bag).expect("a window body") }),
            Some(None)
        );
        assert!(parent_window.ingest_body(
            realm,
            &BodyStmt::Charter {
                bag: vd_core::look::charter_bag(&charter(9_818))
            },
            UniverseTick(T.0 + 1)
        ));
        assert_eq!(
            composed_look(realm, &[&child_window, &parent_window])
                .map(|bag| { vd_core::look::charter_of_bag(&bag).expect("a window body") }),
            Some(Some(charter(9_818)))
        );
    }

    /// The bag selection is THE DRAW LAW by data presence + the membership gate: a member's (or a
    /// chain author's) self-look wins; a non-member's look is WITHHELD, and it means an EMPTY bag
    /// (tracked, not drawn), as where no look is stated.
    #[test]
    fn scene_bag_is_the_membership_gated_presence_selection() {
        let realm = RealmId::Planet(7);
        let mut ingest = WindowIngest::default();
        // Neither statement: empty — the realm is tracked, never drawn.
        assert_eq!(scene_bag(realm, &[], &[&ingest]), Vec::<u8>::new());
        // A marker alone is stored and never read (step 5, 2026-09-04): still empty.
        assert!(ingest.ingest_body(realm, &BodyStmt::Marker { luma: vec![2] }, T));
        assert_eq!(scene_bag(realm, &[], &[&ingest]), Vec::<u8>::new());
        // A look exists but the realm is NO member and NO chain author: the look is withheld and
        // nothing serves in its place (§2.6.5 step 5: membership gates BODIES).
        assert!(ingest.ingest_body(realm, &BodyStmt::SelfLook { bag: vec![1] }, T));
        assert_eq!(scene_bag(realm, &[], &[&ingest]), Vec::<u8>::new());
        // Membership admits the look…
        ingest.ingest_membership(&[realm], &[]);
        assert_eq!(scene_bag(realm, &[], &[&ingest]), vec![1]);
        // …and a CHAIN AUTHOR's look is always admitted (the origin and its ancestors are drawn).
        ingest.ingest_membership(&[], &[realm]);
        assert_eq!(scene_bag(realm, &[realm], &[&ingest]), vec![1]);
        // THE THIRD DISJUNCT (look horizon slice 3, §3.4.5): a subject admitted through the
        // sealed interior forward is a member by ARRIVAL — its middle realm's verdict gated the
        // forward, so no verdict ever needed to cross.
        assert_eq!(
            scene_bag(realm, &[], &[&ingest]),
            Vec::<u8>::new(),
            "no member, no author, no interior admission: nothing (step 5: no marker floor)"
        );
        ingest.admit_interior(realm, T);
        assert_eq!(
            scene_bag(realm, &[], &[&ingest]),
            vec![1],
            "interior-admitted: the subject's own picture draws"
        );
    }

    /// ★ A CROSSING THAT IS TAKEN BACK (the physics track's F8-15c, ruling PH83; found by the review of its code): the
    /// old picture moved on meanwhile, so the next crossing waits for its own whole hold.
    ///
    /// **Example.** A pilot steps to the hull's door and back while the hull's window is on its way. A minute later the
    /// pilot walks aboard: the star stays drawn until the hull's window is heard, and does not blink after one tick.
    #[test]
    fn a_crossing_that_is_taken_back_leaves_the_next_one_its_whole_hold() {
        let tuning = tuning();
        let (home, hull) = (RealmId::System(7), RealmId::Planet(7));
        let mut scene = ShadowScene::default();
        // A window on the way: a fold of the realm alone, and a hop that is not confirmed.
        let mut at = T;
        let mut step = |to: RealmId| {
            at.0 += 1;
            let alone = Composed {
                at,
                fresh_levels: 1,
                ..Composed::default()
            };
            let fold = Some(Arc::new(alone));
            let report = scene.advance_covering(to, &[to], fold, &tuning, false, true);
            (report.swap_deferred, report.swap_forced)
        };
        assert_eq!(step(home), (false, false), "a login waits for nothing");
        for _ in 1..tuning.hold_ttl_ticks {
            assert_eq!(step(hull), (true, false));
        }
        assert_eq!(step(home), (false, false), "the pilot steps back");
        for tick in 1..=tuning.hold_ttl_ticks {
            assert_eq!(step(hull), (true, false), "tick {tick} of the next wait");
        }
        assert_eq!(step(hull), (false, true), "one hold is the bound");
    }

    /// ★ G-SILENT-REALM (the physics track's F8-15e part (g), ruling PH83; the step 1 plan's §3.123): only a picture takes
    /// the place of a picture. A login has none and is told its realm at once. A player who steps into a realm whose
    /// computer says no level keeps the picture that they have, however long that takes. PREDICTED on the text before:
    /// FAILS (after one hold a level of the tick 0 that held the player's own realm alone).
    ///
    /// ★ THE HOLD BEGINS WITH THE FIRST LEVEL (a review's finding): the new realm speaks, and the galaxy round it does not
    /// yet. That picture waits for its own whole hold. PREDICTED on the text before: FAILS (the wait for the silent
    /// computer had spent the hold, so the player saw the hull alone in the dark).
    #[test]
    fn g_silent_realm_only_a_picture_takes_the_place_of_a_picture() {
        let tuning = tuning();
        let (home, hull, round) = (RealmId::System(7), RealmId::Planet(7), RealmId::Galaxy(1));
        let mut scene = ShadowScene::default();
        let fold = |at: u64, fresh_levels: usize| {
            Some(Arc::new(Composed {
                at: UniverseTick(at),
                fresh_levels,
                ..Composed::default()
            }))
        };
        let login = AdvanceReport {
            epoch_bumped: true,
            ..AdvanceReport::default()
        };
        let report = scene.advance_covering(home, &[home], None, &tuning, true, false);
        assert_eq!(report, login);
        assert_eq!((scene.origin, scene.last_t), (Some(home), None));
        let report = scene.advance_covering(home, &[home], fold(100, 1), &tuning, true, false);
        assert_eq!(report, AdvanceReport::default());
        assert_eq!((scene.origin, scene.last_t), (Some(home), Some(T)));
        for tick in 1..=10 * tuning.hold_ttl_ticks {
            let report = scene.advance_covering(hull, &[hull], None, &tuning, true, false);
            assert!(report.swap_deferred & !report.swap_forced & !report.epoch_bumped);
            assert_eq!(
                (scene.origin, scene.last_t),
                (Some(home), Some(T)),
                "{tick}"
            );
        }
        let round = [hull, round];
        let mut hears = |at: u64, fresh_levels: usize| {
            let fold = fold(at, fresh_levels);
            let report = scene.advance_covering(hull, &round, fold, &tuning, false, true);
            (
                report.swap_deferred,
                report.epoch_bumped,
                report.swap_forced,
            )
        };
        let hold = tuning.hold_ttl_ticks;
        for tick in 1..=hold {
            assert_eq!(hears(105 + tick, 1), (true, false, false), "{tick}");
        }
        assert_eq!(hears(106 + hold, 1), (false, true, true));
        assert_eq!(
            (scene.origin, scene.last_t, scene.swap_waits),
            (Some(hull), Some(UniverseTick(106 + hold)), None)
        );
    }

    /// ★ G-SILENT-REALM, ONE LEVEL IS ONE PICTURE (F8-15e part (i); found by the story on a bad line, at its first run with
    /// the rule that no star system goes out; written before its run): a computer that hangs makes no picture, however often
    /// its last level is read. A player steps into its realm, and the old picture stays until that computer speaks, for as
    /// long as that takes. PREDICTED on the text before: FAILS after one hold (the planet alone, at its old tick).
    ///
    /// **Example.** The home planet's computer hangs for some seconds, and the gateway holds its last level for somebody who
    /// stands there. In that time a pilot steps down from a ship. The pilot sees the ship, the star and the planets where
    /// they stood, and then all of them where they are. Before, after one hold, the planet alone in the dark.
    #[test]
    fn g_silent_realm_one_level_is_one_picture() {
        let tuning = tuning();
        let hold = tuning.hold_ttl_ticks;
        let (ship, planet, near) = (RealmId::Station(1), RealmId::Planet(7), RealmId::System(7));
        let mut scene = ShadowScene::default();
        let mut sees = |to: RealmId, at: u64, fresh: usize| {
            let fold = Some(Arc::new(folded(UniverseTick(at), fresh, vec![])));
            let report = scene.advance_covering(to, &[to, near], fold, &tuning, true, false);
            (scene.origin, report.swap_deferred, report.swap_forced)
        };
        assert_eq!(sees(ship, 100, 2), (Some(ship), false, false));
        for pass in 1..=10 * hold {
            let stays = (Some(ship), true, false);
            assert_eq!(sees(planet, 91, 1), stays, "pass {pass}");
        }
        let back = 101 + 10 * hold;
        assert_eq!(sees(planet, back, 2), (Some(planet), false, false));
    }

    /// ★ THE WALK-ABOARD BLANK (2026-09-04): an origin change whose new chain does not cover the
    /// lineage keeps the OLD picture (no epoch bump, ring and held intact, counted deferred) for
    /// at most one hold, then swaps forced; the tick the chain covers the lineage it swaps at
    /// once; the login (no old picture) never waits.
    #[test]
    fn an_origin_swap_waits_for_the_chain_to_cover_the_lineage_for_at_most_one_hold() {
        let tuning = tuning(); // hold TTL 21
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let fold = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &[],
        );
        // The login: no old picture, a partial chain with its hop in flight — swaps at once.
        let mut scene = ShadowScene::default();
        let report = scene.advance_covering(
            RealmId::System(7),
            &authors,
            Some(Arc::new(fold)),
            &tuning,
            false,
            true,
        );
        assert!(report.epoch_bumped & !report.swap_deferred & !report.swap_forced);
        let epoch = scene.origin_epoch;
        let drawn: Vec<RealmId> = scene.drawn_rows().map(|r| r.realm).collect();
        assert_eq!(
            drawn.len(),
            3,
            "the old picture: the planet, the galaxy, the sibling"
        );
        // The pilot lands on Planet 7: the planet's own window is fresh, its hop is not — DEFER.
        let landing = RealmId::Planet(7);
        let planet_fold = |t: UniverseTick| {
            let own = level(t, None, Vec::new());
            compose(landing, planet(), t, &[landing], &[&own], 1, &[])
        };
        for i in 1..=tuning.hold_ttl_ticks {
            let t = UniverseTick(T.0 + i);
            let report = scene.advance_covering(
                landing,
                &[landing],
                Some(Arc::new(planet_fold(t))),
                &tuning,
                false,
                true,
            );
            assert!(report.swap_deferred & !report.epoch_bumped & !report.swap_forced);
            assert_eq!(
                scene.origin,
                Some(RealmId::System(7)),
                "the old origin stays"
            );
            assert_eq!(scene.origin_epoch, epoch);
            let waited = scene.swap_waits.map(|(to, clock)| (to, clock.passed()));
            assert_eq!(waited, Some((landing, i)));
            assert_eq!(
                scene.drawn_rows().map(|r| r.realm).collect::<Vec<_>>(),
                drawn,
                "the old picture stays drawn at its last poses"
            );
        }
        // The chain covers the lineage: the swap lands, the deferral resets.
        let t = UniverseTick(T.0 + tuning.hold_ttl_ticks + 1);
        let report = scene.advance_covering(
            landing,
            &[landing],
            Some(Arc::new(planet_fold(t))),
            &tuning,
            true,
            false,
        );
        assert!(report.epoch_bumped & !report.swap_deferred & !report.swap_forced);
        assert_eq!(scene.origin, Some(landing));
        assert_eq!(scene.origin_epoch, epoch + 1);
        assert_eq!(scene.swap_waits, None);
        // The forced path: back to System 7 with a chain that never covers — one hold of
        // deferral, then the swap is FORCED and counted.
        let mut forced = None;
        for i in 1..=(tuning.hold_ttl_ticks + 1) {
            let t = UniverseTick(t.0 + i);
            let own = level(t, None, Vec::new());
            let fold = compose(
                RealmId::System(7),
                sys(),
                t,
                &[RealmId::System(7)],
                &[&own],
                1,
                &[],
            );
            let report = scene.advance_covering(
                RealmId::System(7),
                &[RealmId::System(7)],
                Some(Arc::new(fold)),
                &tuning,
                false,
                true,
            );
            if report.swap_forced {
                forced = Some(i);
                assert!(report.epoch_bumped & !report.swap_deferred);
                break;
            }
            assert!(report.swap_deferred & !report.epoch_bumped);
        }
        assert_eq!(
            forced,
            Some(tuning.hold_ttl_ticks + 1),
            "forced after exactly one hold"
        );
        assert_eq!(scene.origin, Some(RealmId::System(7)));
        assert_eq!(scene.origin_epoch, epoch + 2);
        assert_eq!(scene.swap_waits, None);
        // No hop in flight (nothing is coming): a partial chain swaps at once, as before.
        let t = UniverseTick(t.0 + 40);
        let report = scene.advance_covering(
            landing,
            &[landing],
            Some(Arc::new(planet_fold(t))),
            &tuning,
            false,
            false,
        );
        assert!(report.epoch_bumped & !report.swap_deferred & !report.swap_forced);
        assert_eq!(scene.origin, Some(landing));
    }

    /// ★ THE PARTIAL SWAP LEVEL (2026-09-14, the boarding measurement): a swap whose FOLD does
    /// not cover the chain ships a picture of one row, because the swap clears the ring and the
    /// hold and nothing then stands in for the strata the fold did not reach. The chain may
    /// COVER the lineage and the fold still stop at the leaf — the two newborn windows share no
    /// stamp with the levels above them yet. So the swap waits for a whole fold, for at most one
    /// hold, and is forced after it. Example: the pilot walks aboard a berthed hull; the hull's
    /// own window and the planet's `Child(hull)` window are both one tick old, the fold reaches
    /// the hull alone, and the old picture stays until the planet's stratum folds with it.
    #[test]
    fn an_origin_swap_waits_for_a_fold_that_covers_the_chain() {
        let tuning = tuning(); // hold TTL 21
        let (authors, leaf_level, parent_level) = two_level_fixture();
        // The old picture: the pilot stands in System 7, the whole chain folded.
        let mut scene = ShadowScene::default();
        let report = scene.advance_covering(
            RealmId::System(7),
            &authors,
            Some(Arc::new(compose(
                RealmId::System(7),
                sys(),
                T,
                &authors,
                &[&leaf_level, &parent_level],
                2,
                &[],
            ))),
            &tuning,
            true,
            false,
        );
        assert!(report.epoch_bumped);
        let epoch = scene.origin_epoch;
        let drawn: Vec<RealmId> = scene.drawn_rows().map(|r| r.realm).collect();
        assert_eq!(drawn.len(), 3, "the planet, the galaxy and the sibling");
        // The pilot lands on Planet 7. The chain COVERS the lineage (both windows confirmed) and
        // no hop is pending — but only the leaf level folds fresh, so the fold reaches one of
        // the chain's two authors.
        let landing = RealmId::Planet(7);
        let landing_authors = [landing, RealmId::System(7)];
        let partial = |t: UniverseTick| {
            let own = level(t, None, Vec::new());
            let fold = compose(landing, planet(), t, &landing_authors, &[&own], 1, &[]);
            assert_eq!(fold.fresh_levels, 1, "the leaf alone folded");
            fold
        };
        for i in 1..=tuning.hold_ttl_ticks {
            let t = UniverseTick(T.0 + i);
            let report = scene.advance_covering(
                landing,
                &landing_authors,
                Some(Arc::new(partial(t))),
                &tuning,
                true,
                false,
            );
            assert_eq!(
                (
                    report.swap_deferred,
                    report.epoch_bumped,
                    report.swap_forced
                ),
                (true, false, false),
                "a fold short of the chain defers the swap"
            );
            assert_eq!(
                scene.origin,
                Some(RealmId::System(7)),
                "the old origin stays"
            );
            assert_eq!(scene.origin_epoch, epoch);
            assert_eq!(
                scene.drawn_rows().map(|r| r.realm).collect::<Vec<_>>(),
                drawn,
                "the old picture stays drawn — no realm loses its row"
            );
        }
        // A WHOLE fold lands: the swap takes it, and the level carries both strata.
        let t = UniverseTick(T.0 + tuning.hold_ttl_ticks + 1);
        let leaf = level(t, None, Vec::new());
        let parent = level(
            t,
            Some(hop(landing, DVec3::new(30.0, 0.0, 0.0), DVec3::ZERO)),
            vec![
                row(
                    RealmId::Planet(7),
                    planet(),
                    sys(),
                    DVec3::new(30.0, 0.0, 0.0),
                    t,
                ),
                row(
                    RealmId::Planet(9),
                    planet(),
                    sys(),
                    DVec3::new(90.0, 0.0, 0.0),
                    t,
                ),
            ],
        );
        let whole = compose(
            landing,
            planet(),
            t,
            &landing_authors,
            &[&leaf, &parent],
            2,
            &[],
        );
        assert_eq!(whole.fresh_levels, 2, "both levels folded");
        let report = scene.advance_covering(
            landing,
            &landing_authors,
            Some(Arc::new(whole)),
            &tuning,
            true,
            false,
        );
        assert_eq!(
            (
                report.swap_deferred,
                report.epoch_bumped,
                report.swap_forced
            ),
            (false, true, false)
        );
        assert_eq!(scene.origin, Some(landing));
        assert_eq!(scene.swap_waits, None);
        assert_eq!(
            scene.drawn_rows().map(|r| r.realm).collect::<Vec<_>>(),
            vec![RealmId::Planet(9), RealmId::System(7)],
            "the swap level carries the whole chain, not the hull alone"
        );
        // A fold that NEVER becomes whole is forced after one hold, exactly as a chain that
        // never covers the lineage is — the swap is bounded, never withheld for ever.
        let base = t.0;
        let mut forced = None;
        for i in 1..=(tuning.hold_ttl_ticks + 1) {
            let t = UniverseTick(base + i);
            let own = level(t, None, Vec::new());
            let two = [RealmId::System(7), GALAXY];
            let fold = compose(RealmId::System(7), sys(), t, &two, &[&own], 1, &[]);
            let report = scene.advance_covering(
                RealmId::System(7),
                &two,
                Some(Arc::new(fold)),
                &tuning,
                true,
                false,
            );
            if report.swap_forced {
                forced = Some(i);
                assert_eq!((report.epoch_bumped, report.swap_deferred), (true, false));
                break;
            }
            assert_eq!((report.swap_deferred, report.epoch_bumped), (true, false));
        }
        assert_eq!(
            forced,
            Some(tuning.hold_ttl_ticks + 1),
            "forced after exactly one hold"
        );
        // AND THE FOLD THAT IS ABSENT ALTOGETHER: no common tick anywhere at a swap is the same
        // partial picture, and it defers too (the login, with no old picture, still swaps).
        let mut fresh = ShadowScene::default();
        let report = fresh.advance_covering(landing, &landing_authors, None, &tuning, true, false);
        assert_eq!(
            (
                report.swap_deferred,
                report.epoch_bumped,
                report.swap_forced
            ),
            (false, true, false),
            "a login with no old picture never waits"
        );
    }

    /// ★ ONLY A PICTURE TAKES THE PLACE OF A PICTURE, ALSO AFTER A WHOLE HOLD (F8-15e part (g); a control found this rule
    /// with no gate). The new realm's computer speaks for one whole hold while its parent says nothing, and then it goes
    /// silent itself: nothing can be made for the new realm, so the old picture stays for as long as that takes. The first
    /// level after that ends the wait at once, because the hold is spent. **Example.** A pilot walks aboard a hull whose
    /// computer says where the hull is for one second and stops then. The pilot sees the star system where it stood, and
    /// not the dark. PREDICTED: PASSES; it FAILS where a swap is forced with no new picture.
    #[test]
    fn only_a_picture_takes_the_place_of_a_picture_after_a_whole_hold_too() {
        let tuning = tuning();
        let (old, landing) = (RealmId::System(7), RealmId::Planet(7));
        let picture = |realm: RealmId, at: u64| Composed {
            at: UniverseTick(at),
            rows: vec![one_row(realm, 0, UniverseTick(at))],
            fresh_levels: 1,
            ..Composed::default()
        };
        let mut scene = ShadowScene::default();
        let _ = scene.advance(old, &[old], Some(picture(RealmId::Planet(9), T.0)), &tuning);
        let hold = tuning.hold_ttl_ticks;
        let mut pass = |fold: Option<Composed>| {
            let report = scene.advance(landing, &[landing, old], fold, &tuning);
            let drawn: Vec<RealmId> = scene.drawn_rows().map(|row| row.realm).collect();
            (report.swap_deferred, report.swap_forced, drawn)
        };
        // One level of the chain's two for a whole hold, then no level at all for two holds more.
        let partial = (1..=hold).map(|i| Some(picture(RealmId::Planet(8), T.0 + i)));
        let silent = (0..2 * hold).map(|_| None);
        let passes: Vec<_> = partial.chain(silent).map(&mut pass).collect();
        let waits = (true, false, vec![RealmId::Planet(9)]);
        assert_eq!(passes, vec![waits; 3 * hold as usize]);
        let next = pass(Some(picture(RealmId::Planet(8), T.0 + 3 * hold + 1)));
        assert_eq!(
            next,
            (false, true, vec![RealmId::Planet(8)]),
            "the hold is spent"
        );
    }

    /// The guard's arithmetic: the lineage root→leaf, the chain leaf→root; the first uncovered
    /// realm's `Child` window decides, and only an open UNCONFIRMED one is pending.
    #[test]
    fn hop_pending_reads_the_first_uncovered_lineage_hops_window() {
        let lineage = [GALAXY, RealmId::System(7), RealmId::Planet(7)];
        let row = |scope: WindowScope, confirmed: bool| CatalogRow {
            window: WindowId(1),
            scope,
            author: GALAXY,
            confirmed,
        };
        // One hop covered (the planet's own window): the next window up is Child(Planet 7),
        // authored by System 7.
        let up = WindowScope::Child(RealmId::Planet(7));
        assert!(hop_pending(&lineage, 1, &Catalog::of(&[row(up, false)])));
        assert!(
            !hop_pending(&lineage, 1, &Catalog::of(&[row(up, true)])),
            "confirmed: the chain grows now"
        );
        assert!(
            !hop_pending(&lineage, 1, &Catalog::default()),
            "no window: nothing is coming"
        );
        assert!(
            !hop_pending(
                &lineage,
                1,
                &Catalog::of(&[row(WindowScope::Child(RealmId::System(7)), false)])
            ),
            "the hop above the next one is not this hop"
        );
        // Two hops covered (planet + system): the next window up is Child(System 7) on the galaxy.
        let top = WindowScope::Child(RealmId::System(7));
        assert!(hop_pending(&lineage, 2, &Catalog::of(&[row(top, false)])));
        // Zero hops: the origin's own window is what is missing — never a hop wait.
        assert!(!hop_pending(&lineage, 0, &Catalog::of(&[row(up, false)])));
        // The chain covers the lineage (or is longer): never pending.
        assert!(!hop_pending(&lineage, 3, &Catalog::of(&[row(top, false)])));
        assert!(!hop_pending(&lineage, 4, &Catalog::of(&[row(top, false)])));
    }

    /// ★ A DEPARTED AUTHOR'S SUBTREE (2026-09-04): the hold admits the author's body, its direct
    /// children, a relayed grandchild (parent = a child) and a parentless row of the stratum; it
    /// refuses a row with a foreign parent and every row of another stratum.
    #[test]
    fn a_held_stratum_keeps_the_authors_whole_subtree_and_nothing_foreign() {
        let author = RealmId::System(7);
        let with_parent = |realm: RealmId, parent: Option<RealmId>, stratum: usize| ComposedRow {
            parent,
            ..one_row(realm, stratum, T)
        };
        let rows = vec![
            with_parent(author, Some(GALAXY), 1), // the author's own body
            with_parent(RealmId::Planet(7), Some(author), 1), // a direct child
            with_parent(RealmId::Station(7), Some(RealmId::Planet(7)), 1), // a relayed grandchild (a station in the planet's orbit)
            with_parent(RealmId::Universe, None, 1),                       // parentless: the root
            with_parent(RealmId::Planet(9), Some(RealmId::System(9)), 1),  // a foreign parent
            with_parent(RealmId::Planet(8), Some(author), 0),              // another stratum
        ];
        let held: Vec<RealmId> = author_subtree(&rows, 1, author)
            .into_iter()
            .map(|r| r.realm)
            .collect();
        assert_eq!(
            held,
            vec![
                author,
                RealmId::Planet(7),
                RealmId::Station(7),
                RealmId::Universe
            ],
            "body, child, grandchild and the root; never a foreign parent's row or another stratum"
        );
        assert!(
            author_subtree(&rows, 2, author).is_empty(),
            "an empty stratum holds nothing"
        );
    }

    /// ★ G-OPENING, AN AUTHOR THAT STAYS AND TAKES ANOTHER PLACE (F8-15e part (h); a control found this rule with no gate):
    /// the chain of a hull in System 7 is the hull, System 7 and the galaxy, and in the galaxy it is the hull and the
    /// galaxy. The part of each old author is read by its place in the OLD chain, so System 8 and System 7's planet stay
    /// until the new picture is whole. A new window makes the chain shrink to the hull first, so only a session that saw
    /// none of that takes this step. **Example.** A pilot's session is paused while the hull flies out, and a second pilot
    /// of the same hull has the new windows open when it comes back. PREDICTED: PASSES; it FAILS where the part is read by
    /// the place in the new chain (System 8 went).
    #[test]
    fn g_opening_an_author_that_stays_keeps_its_own_part() {
        let tuning = tuning();
        let hull = RealmId::Ship(vd_core::EntityId(5));
        let (near, far, planet) = (RealmId::System(7), RealmId::System(8), RealmId::Planet(7));
        let row = |realm: RealmId, stratum: usize, round: RealmId| ComposedRow {
            parent: Some(round),
            ..one_row(realm, stratum, T)
        };
        let round = |strata: [usize; 3], at: u64, fresh_levels: usize| Composed {
            at: UniverseTick(at),
            rows: vec![
                row(planet, strata[0], near),
                row(near, strata[1], GALAXY),
                row(far, strata[2], GALAXY),
            ],
            fresh_levels,
            ..Composed::default()
        };
        let mut scene = ShadowScene::default();
        // (★ CORRECTED by F8-15e part (i): the realms as a set, because nobody reads the order of the old parts' rows.)
        let mut pass = |authors: &[RealmId], fold: Composed| -> (BTreeSet<RealmId>, usize) {
            let _ = scene.advance(hull, authors, Some(fold), &tuning);
            let drawn = scene.drawn_rows().map(|row| row.realm).collect();
            (drawn, scene.held.len())
        };
        let whole = BTreeSet::from([planet, near, far]);
        let first = pass(&[hull, near, GALAXY], round([1, 1, 2], 100, 3));
        assert_eq!(first, (whole.clone(), 0));
        // The new windows share no tick yet: the hull alone is heard afresh.
        let alone = Composed {
            at: UniverseTick(101),
            fresh_levels: 1,
            ..Composed::default()
        };
        assert_eq!(pass(&[hull, GALAXY], alone), (whole.clone(), 2));
        let next = pass(&[hull, GALAXY], round([1, 1, 1], 102, 2));
        assert_eq!(next, (whole, 0), "nothing of the old chain is held");
    }

    /// A pilot in a hull, as the composer's folds tell it (F8-15e part (i)): System 7 with a planet that drifts past the
    /// hull at 100 m/s, and System 8. The pilot saw the three of them at tick 100, in the chain of the hull, System 7 and
    /// the galaxy.
    #[derive(Clone)]
    struct Drifter {
        scene: ShadowScene,
    }

    impl Drifter {
        const HULL: RealmId = RealmId::Station(42);
        const NEAR: RealmId = RealmId::System(7);
        const PLANET: RealmId = RealmId::Planet(7);
        /// The planet and the two star systems.
        const ALL: [RealmId; 3] = [Self::PLANET, Self::NEAR, RealmId::System(8)];
        /// The chain of the hull while it flies in System 7, and in the galaxy.
        const INSIDE: [RealmId; 3] = [Self::HULL, Self::NEAR, GALAXY];
        const OUTSIDE: [RealmId; 2] = [Self::HULL, GALAXY];

        fn new() -> Drifter {
            let mut drifter = Drifter {
                scene: ShadowScene::default(),
            };
            let whole = drifter.sees(&Self::INSIDE, 100, 3);
            assert_eq!(whole, (false, vec![], Self::planet_m(100)));
            drifter
        }

        /// How far from the hull the planet stands at the tick `at`, in metres.
        fn planet_m(at: u64) -> Option<f64> {
            Some(1_000.0 + 5.0 * (at - 100) as f64)
        }

        /// A pass at the tick `at` in the chain `authors`, whose first `fresh` realms are heard: whether the new picture
        /// waits, who of the three the drawn one lacks, and how far from the hull it draws the planet.
        fn sees(
            &mut self,
            authors: &[RealmId],
            at: u64,
            fresh: usize,
        ) -> (bool, Vec<RealmId>, Option<f64>) {
            let tick = UniverseTick(at);
            let row = |realm: RealmId, round: RealmId, stratum: usize| ComposedRow {
                parent: Some(round),
                ..one_row(realm, stratum, tick)
            };
            let planet_m = DVec3::X * Self::planet_m(at).expect("a place");
            let planet = ComposedRow {
                pose: StampedPose {
                    vel: DVec3::X * 100.0,
                    ..StampedPose::at_rest(sys(), planet_m, tick)
                },
                ..row(Self::PLANET, Self::NEAR, 1)
            };
            let [_, near, far] = Self::ALL;
            let rows = [
                planet,
                row(near, GALAXY, 1),
                row(far, GALAXY, authors.len() - 1),
            ];
            let heard = rows.into_iter().filter(|row| row.stratum < fresh);
            let fold = folded(tick, fresh, heard.collect());
            let report = self
                .scene
                .advance(Self::HULL, authors, Some(fold), &tuning());
            let lacks = Self::ALL
                .into_iter()
                .filter(|realm| self.scene.drawn_row(*realm).is_none());
            let planet = self.scene.drawn_row(Self::PLANET);
            let planet_m = planet.map(|row| pm(&row.pose).x);
            (report.swap_deferred, lacks.collect(), planet_m)
        }
    }

    /// ★ G-AGE, AN OLD PART (F8-15e part (i), the second reader's finding; ruling PH83; the step 1 plan's §3.123; written
    /// before its run): it is held for one hold OF PICTURES. A time in which no picture was made is no part of its age.
    /// PREDICTED on the text before: FAILS at the first picture after the silence (the planet and both star systems went).
    ///
    /// **Example.** A hull flies out of System 7, and one tenth of a second later its computer hangs for one second. The
    /// galaxy's words for the hull are on their way. When the hull speaks again, its pilot still sees both star systems.
    #[test]
    fn g_age_an_old_part_is_held_for_one_hold_of_pictures() {
        let hold = tuning().hold_ttl_ticks;
        let mut drifter = Drifter::new();
        // Two pictures of the hull alone, one hold of silence, and the pictures that fill the hold.
        let back = 102 + hold;
        for at in [101, 102].into_iter().chain(back..back + hold - 2) {
            let there = (false, vec![], Drifter::planet_m(at));
            assert_eq!(drifter.sees(&Drifter::OUTSIDE, at, 1), there, "tick {at}");
        }
        let gone = (false, Drifter::ALL.to_vec(), None);
        let after = drifter.sees(&Drifter::OUTSIDE, back + hold - 2, 1);
        assert_eq!(after, gone);
    }

    /// ★ G-STILL, THE COUNT (F8-15e part (i); written after a control showed that no gate held it): the levels between two
    /// pictures are the ones behind the first and before the second, those two left out. So a realm that spoke at each tick
    /// was silent for one tick, and one that hung for a hold and a tick was silent for longer than a hold. PREDICTED:
    /// PASSES; where the second picture's own level counts, it FAILS in the first pair.
    ///
    /// **Example.** The third planet's computer says the ticks 100, 101, 104 and 108. Between the pictures of 100 and of
    /// 108 it said two levels, so it was silent for six of those eight ticks.
    #[test]
    fn g_still_the_levels_between_two_pictures_leave_those_two_out() {
        let mut window = WindowIngest::default();
        for at in [100, 101, 104, 108] {
            let _ = holds_at(&mut window, at);
        }
        let between = |after: u64, before: u64| {
            window.levels_between(Some(UniverseTick(after)), Some(UniverseTick(before)))
        };
        let pairs = [(100, 108), (100, 101), (102, 107), (99, 109), (108, 100)];
        assert_eq!(pairs.map(|(a, b)| between(a, b)), [2, 0, 1, 4, 0]);
        let ends = [
            (None, Some(UniverseTick(104))),
            (Some(UniverseTick(100)), None),
        ];
        assert_eq!(ends.map(|(a, b)| window.levels_between(a, b)), [2, 0]);
    }

    /// ★ G-STILL (F8-15e part (i); the second reader's finding; written before its run): A PICTURE THAT STOOD STILL FOR
    /// LONGER THAN ONE HOLD GOES ON WHOLE. It stays as it was until each computer of its chain is heard in one tick, for as
    /// long as a look lives at most; then it goes on with what is heard. After one hold and no tick more it goes on at once,
    /// with its old parts moved on. PREDICTED on the text before: FAILS at the first picture after the silence (in System 7
    /// the planet was moved on by the silence; in the galaxy all three were gone).
    ///
    /// **Example.** The orchestrator is out for five seconds, so the pilot's picture stands still. The hull's computer
    /// speaks first, and the galaxy's half a second later. The pilot sees the old picture for that half second, and then
    /// the new one with all in it.
    #[test]
    fn g_still_a_picture_that_stood_still_goes_on_whole() {
        let (hold, wait) = (tuning().hold_ttl_ticks, tuning().look_ttl_ticks);
        let first = 101 + hold;
        for chain in [&Drifter::INSIDE[..], &Drifter::OUTSIDE[..]] {
            let mut drifter = Drifter::new();
            let as_it_was = (true, vec![], Drifter::planet_m(100));
            for at in first..first + wait {
                assert_eq!(drifter.sees(chain, at, 1), as_it_was, "tick {at}");
            }
            let (at, mut alone) = (first + wait, drifter.clone());
            let whole = (false, vec![], Drifter::planet_m(at));
            assert_eq!(drifter.sees(chain, at, chain.len()), whole);
            let hull_alone = (false, Drifter::ALL.to_vec(), None);
            assert_eq!(alone.sees(chain, at, 1), hull_alone);
        }
        let at = 100 + hold;
        let goes_on = (false, vec![], Drifter::planet_m(at));
        assert_eq!(Drifter::new().sees(&Drifter::OUTSIDE, at, 1), goes_on);
    }

    /// ★ G-CHAIN-WAIT (F8-15e part (i); written after a control showed that no gate held this rule): while there is a
    /// picture and no new one is made, a change of the chain waits: the epoch and the chain stay, and the next picture
    /// brings both. Before the first picture there is nothing to keep, and the change is taken at once. PREDICTED: PASSES;
    /// without the rule the epoch goes up three times, and each time the client gets the same old picture as a new one.
    ///
    /// **Example.** A hull flies out of System 7 in the second in which the gateway hears nobody. The pilot's picture stays
    /// the one in System 7, and the first level of the galaxy's computer turns it into the one in the galaxy.
    #[test]
    fn g_chain_wait_a_change_of_the_chain_waits_for_a_picture() {
        let mut drifter = Drifter::new();
        let stands = |scene: &ShadowScene| (scene.origin_epoch, scene.chain_authors.clone());
        let hears_nobody = |scene: &mut ShadowScene, chain: &[RealmId]| {
            let report = scene.advance(Drifter::HULL, chain, None, &tuning());
            (report.epoch_bumped, stands(scene))
        };
        let inside = stands(&drifter.scene);
        for _ in 0..3 {
            let now = hears_nobody(&mut drifter.scene, &Drifter::OUTSIDE);
            assert_eq!(now, (false, inside.clone()));
        }
        assert_eq!(drifter.sees(&Drifter::OUTSIDE, 101, 2).1, [], "whole");
        let outside = (inside.0 + 1, Drifter::OUTSIDE.to_vec());
        assert_eq!(stands(&drifter.scene), outside);
        let mut login = ShadowScene::default();
        let first = hears_nobody(&mut login, &Drifter::INSIDE[..1]);
        assert_eq!(first, (true, (1, vec![Drifter::HULL])));
        let next = hears_nobody(&mut login, &Drifter::OUTSIDE);
        assert_eq!(next, (true, (2, Drifter::OUTSIDE.to_vec())));
    }

    /// ★ G-SWAP-WAIT (F8-15e part (i), the second reader's finding; written before its run): each realm that a player steps
    /// into has its own whole hold. PREDICTED on the text before: FAILS (the second realm had two ticks of its hold left).
    ///
    /// **Example.** A player steps from the third planet aboard a carrier, and half a second later into a shuttle in its
    /// hangar. The words of the carrier round the shuttle need five ticks. The player sees the planet for those ticks; before,
    /// the shuttle and the carrier alone in the dark.
    #[test]
    fn g_swap_wait_each_realm_that_a_player_steps_into_has_its_own_whole_hold() {
        let tuning = tuning();
        let hold = tuning.hold_ttl_ticks;
        let (planet, carrier, shuttle) =
            (RealmId::Planet(7), RealmId::Station(1), RealmId::Station(2));
        let mut scene = ShadowScene::default();
        let mut at = T.0;
        let mut step = |to: RealmId| {
            at += 1;
            let alone = Some(Arc::new(folded(UniverseTick(at), 1, vec![])));
            let report = scene.advance_covering(to, &[to], alone, &tuning, false, true);
            (report.swap_deferred, report.swap_forced)
        };
        assert_eq!(step(planet), (false, false), "a login waits for nothing");
        for _ in 1..hold {
            assert_eq!(step(carrier), (true, false));
        }
        for tick in 1..=hold {
            assert_eq!(step(shuttle), (true, false), "tick {tick} of its own wait");
        }
        assert_eq!(step(shuttle), (false, true), "one hold is the bound");
    }

    /// ★ G-OLD-PARTS (F8-15e part (i), the second reader's finding; written before its run): where two old parts name one
    /// realm, the part of an author that stands in the chain wins, and a realm is drawn once. PREDICTED on the text before:
    /// FAILS in the last pass (the shuttle stood 1 km from the hull, where System 7 had told it last).
    ///
    /// **Example.** A hull flies out of System 7, and a shuttle flies out behind it. The galaxy tells the shuttle 5 km from
    /// the hull, and its next level is late. The shuttle stays 5 km away.
    #[test]
    fn g_old_parts_the_part_of_the_chains_own_author_beats_a_departed_ones() {
        let (tuning, shuttle) = (tuning(), RealmId::Station(5));
        let mut scene = ShadowScene::default();
        let mut pass =
            |authors: &[RealmId], at: u64, fresh: usize, told: Option<(RealmId, f64)>| {
                let row = told.map(|(round, x_m)| ComposedRow {
                    parent: Some(round),
                    pose: StampedPose::at_rest(sys(), DVec3::X * x_m, UniverseTick(at)),
                    ..one_row(shuttle, 1, UniverseTick(at))
                });
                let fold = folded(UniverseTick(at), fresh, row.into_iter().collect());
                // The realm round the galaxy is not heard yet, so no picture of this chain is whole.
                let fold = Some(Arc::new(fold));
                let _ = scene.advance_covering(Drifter::HULL, authors, fold, &tuning, false, true);
                let named = scene.drawn_row(shuttle).map(|row| pm(&row.pose).x);
                let drawn: Vec<f64> = scene.drawn_rows().map(|row| pm(&row.pose).x).collect();
                assert_eq!(drawn, Vec::from_iter(named), "the shuttle is drawn once");
                named
            };
        let (inside, outside) = (&Drifter::INSIDE, &Drifter::OUTSIDE);
        let in_near = Some((Drifter::NEAR, 1_000.0));
        assert_eq!(pass(inside, 100, 3, in_near), Some(1_000.0));
        assert_eq!(pass(outside, 101, 1, None), Some(1_000.0));
        assert_eq!(
            pass(outside, 102, 2, Some((GALAXY, 5_000.0))),
            Some(5_000.0)
        );
        assert_eq!(pass(outside, 103, 1, None), Some(5_000.0));
    }

    /// ★ A HELD ROW KEEPS MOVING (2026-09-05): a departed stratum's row with a relative velocity is
    /// advanced by that velocity to every later fold's tick while it is held — the star does not
    /// ride with the hull through the hop's round trip. At TEST_TICK_HZ (20 Hz) a row at 100 m/s
    /// moves 5 m per tick; over three held ticks, 15 m.
    #[test]
    fn a_held_row_advances_by_its_relative_velocity_while_it_is_held() {
        let tuning = tuning();
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7), GALAXY];
        let moving = ComposedRow {
            parent: Some(GALAXY),
            pose: StampedPose {
                vel: DVec3::new(100.0, 0.0, 0.0),
                ..StampedPose::at_rest(sys(), DVec3::new(1000.0, 0.0, 0.0), T)
            },
            ..one_row(RealmId::System(9), 1, T)
        };
        let fold = Composed {
            at: T,
            rows: vec![one_row(RealmId::Planet(7), 0, T), moving],
            ..Composed::default()
        };
        let r = scene.advance(RealmId::System(7), &authors, Some(fold), &tuning);
        assert!(r.epoch_bumped);
        // The galaxy's stratum stops being fresh: fold only the leaf for three ticks.
        for i in 1..=3u64 {
            let t = UniverseTick(T.0 + i);
            let leaf_only = Composed {
                at: t,
                rows: vec![one_row(RealmId::Planet(7), 0, t)],
                fresh_levels: 1,
                ..Composed::default()
            };
            let _ = scene.advance(RealmId::System(7), &authors, Some(leaf_only), &tuning);
            let held = scene
                .drawn_rows()
                .find(|r| r.realm == RealmId::System(9))
                .expect("the sibling system is held");
            assert_eq!(
                held.pose.universe_tick, t,
                "the held row is stamped at the fold's tick"
            );
            assert_eq!(
                pm(&held.pose),
                DVec3::new(1000.0 + 5.0 * i as f64, 0.0, 0.0),
                "…and advanced by its relative velocity"
            );
            assert_eq!(held.pose.vel, DVec3::new(100.0, 0.0, 0.0));
        }
    }

    /// A chain change under the same origin BEFORE ANY FOLD (the login's chain grows as hops
    /// confirm, ahead of the first common tick): nothing composed means nothing to hold — the
    /// epoch still bumps, the held set stays empty (the coverage gate's last uncovered arm,
    /// 2026-09-05).
    #[test]
    fn a_chain_change_before_the_first_fold_holds_nothing_and_still_bumps_the_epoch() {
        let tuning = tuning();
        let mut scene = ShadowScene::default();
        let first = scene.advance_covering(
            RealmId::System(7),
            &[RealmId::System(7)],
            None,
            &tuning,
            false,
            false,
        );
        assert!(first.epoch_bumped & scene.fold.is_none());
        let grown = scene.advance_covering(
            RealmId::System(7),
            &[RealmId::System(7), GALAXY],
            None,
            &tuning,
            false,
            false,
        );
        assert!(grown.epoch_bumped, "the chain's shape changed");
        assert!(
            scene.held.is_empty(),
            "no fold ever composed: nothing to hold"
        );
        assert_eq!(grown.holds, 0, "a pre-first-fold tick is not a stall");
        assert_eq!(scene.chain_authors, vec![RealmId::System(7), GALAXY]);
    }

    /// Look horizon slice 3 — the interior-admitted set's lifecycle: newest stamp wins (an older
    /// re-admission never regresses the prune clock), and the head-anchored prune ages it out on
    /// the SAME window as the looks, so a subject whose forwards stop goes together with its picture.
    #[test]
    fn the_interior_admitted_set_keeps_the_newest_stamp_and_prunes_with_the_looks() {
        let realm = RealmId::Area(5);
        let tuning = tuning();
        let mut ingest = WindowIngest::default();
        assert!(!ingest.interior_admitted(realm));
        assert!(ingest.ingest_body(realm, &BodyStmt::SelfLook { bag: vec![1] }, T));
        ingest.admit_interior(realm, T);
        ingest.admit_interior(realm, UniverseTick(T.0 - 1)); // older: kept at the newest stamp
        assert!(ingest.interior_admitted(realm));
        // Anchor the prune clock: a level far ahead makes T stale past the look TTL.
        let head = UniverseTick(T.0 + tuning.look_ttl_ticks + 1);
        assert_eq!(
            ingest.ingest_frame(level(head, None, Vec::new()), &tuning),
            Ingested::Applied
        );
        let (looks, _) = ingest.prune_stale(&tuning);
        assert_eq!(looks, 1, "the look aged out");
        assert!(
            !ingest.interior_admitted(realm),
            "…and the member disjunct aged out WITH it"
        );
    }

    /// ★ AN ADMISSION CHANGES THE PICTURE, ALSO WHERE ITS LOOK IS NOT NEW (F8-15c, the step 1 plan's §3.120 item 3
    /// (c)). A ship that flew in the star system docks in a carrier: the system's verdict names it no more, so the
    /// picture drops it. Then the carrier's forward states the look that this window holds already. The picture draws
    /// the ship again, and the admission alone says that it must be made again.
    #[test]
    fn a_ship_that_docks_in_a_carrier_is_drawn_again_by_the_carriers_forward() {
        let ship = RealmId::Ship(vd_core::EntityId(5));
        let look = BodyStmt::SelfLook { bag: vec![1] };
        let mut looks = LookTable::default();
        let mut ingest = WindowIngest::default();
        ingest.ingest_membership(&[ship], &[]);
        assert!(ingest.ingest_look(&mut looks, ship, &look, T));
        ingest.ingest_membership(&[], &[ship]);
        assert!(!is_drawn(ship, &[], &[&ingest]));
        let docked = ingest.looks_rev();
        let next = UniverseTick(T.0 + 1);
        assert!(ingest.ingest_look(&mut looks, ship, &look, next));
        assert_eq!(ingest.looks_rev(), docked, "the same words change nothing");
        ingest.admit_interior(ship, next);
        assert!(is_drawn(ship, &[], &[&ingest]));
        assert_eq!(ingest.looks_rev(), docked + 1, "the admission does");
        ingest.admit_interior(ship, UniverseTick(T.0 + 2));
        assert_eq!(ingest.looks_rev(), docked + 1, "said again it does not");
    }

    /// The hierarchy parent of a composed row, CARRIED EXPLICITLY by the fold (C1 — the
    /// chain-index derivation is deleted): a child row parents on its stratum's author; a chain
    /// BODY row parents one level up; the root's body has none. Asserted on the fold's OWN
    /// output rather than a detached derivation — there is no second parent source left.
    #[test]
    fn composed_rows_carry_identity_only_hierarchy_parents() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let out = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &[],
        );
        let by_realm = |r: RealmId| out.rows.iter().find(|row| row.realm == r).expect("row");
        assert_eq!(
            by_realm(RealmId::Planet(7)).parent,
            Some(RealmId::System(7)),
            "a child row parents on its stratum's author"
        );
        assert_eq!(
            by_realm(RealmId::System(9)).parent,
            Some(GALAXY),
            "the sibling system is the galaxy's child row"
        );
        assert_eq!(by_realm(GALAXY).parent, None, "the root's body has none");
    }

    /// The rows of the level that a session with this picture is told first ([`crate::scene::SentScene`]).
    fn scene_level_rows(
        origin: RealmId,
        frame: FrameRef,
        t: UniverseTick,
        authors: &[RealmId],
        ingests: &[&WindowIngest],
        shadow: &ShadowScene,
    ) -> Vec<vd_wire::channels::SceneRow> {
        let windows: Vec<WindowId> = (0u64..).map(WindowId).take(ingests.len()).collect();
        let picture = crate::scene::Picture {
            origin,
            authors,
            windows: &windows,
            ingests,
            shadow,
        };
        let mut sent = crate::scene::SentScene::default();
        let hold = tuning().hold_ttl_ticks;
        let change = sent.follow(&picture, t, hold, &mut LookTable::default());
        assert!(!change.is_empty(), "a first picture is told");
        sent.rows(&picture, frame, t, None)
    }

    /// The composed level's rows: the ORIGIN row FIRST (pose ZERO in its own frame, its bag
    /// through the same selection), then every fresh and held drawn row with its parent + bag —
    /// and the drawn set is the newest fold plus the held strata (old stamps kept, §2.6.4).
    #[test]
    fn scene_level_rows_lead_with_the_origin_and_carry_the_drawn_set() {
        let (authors, leaf_level, parent_level) = two_level_fixture();
        let fold = compose(
            RealmId::System(7),
            sys(),
            T,
            &authors,
            &[&leaf_level, &parent_level],
            2,
            &[],
        );
        let mut scene = ShadowScene::default();
        let tuning = tuning();
        let report = scene.advance(RealmId::System(7), &authors, Some(fold), &tuning);
        assert!(report.epoch_bumped);
        // Give the origin a look so the origin row's bag arm is non-empty.
        let mut ingest = WindowIngest::default();
        assert!(ingest.ingest_body(RealmId::System(7), &BodyStmt::SelfLook { bag: vec![7] }, T));
        let rows = scene_level_rows(RealmId::System(7), sys(), T, &authors, &[&ingest], &scene);
        assert_eq!(rows[0].realm, RealmId::System(7), "the origin row leads");
        assert_eq!(rows[0].parent, Some(GALAXY));
        assert_eq!(pm(&rows[0].pose), DVec3::ZERO);
        assert_eq!(rows[0].bag, vec![7], "the origin's look, membership-free");
        let drawn: Vec<RealmId> = rows.iter().skip(1).map(|r| r.realm).collect();
        assert_eq!(
            drawn,
            vec![RealmId::Planet(7), GALAXY, RealmId::System(9)],
            "the newest fold's rows ride behind the origin (BTreeMap fold order — RealmId Ord)"
        );
        // drawn_rows unions the newest fold with HELD strata: hold the top stratum and re-read.
        let empty_leaf = level(UniverseTick(101), None, vec![]);
        let fold2 = compose(
            RealmId::System(7),
            sys(),
            UniverseTick(101),
            &authors,
            &[&empty_leaf],
            1,
            &[],
        );
        let _ = scene.advance(RealmId::System(7), &authors, Some(fold2), &tuning);
        let rows = scene_level_rows(
            RealmId::System(7),
            sys(),
            UniverseTick(101),
            &authors,
            &[&ingest],
            &scene,
        );
        let held: Vec<(RealmId, UniverseTick)> = rows
            .iter()
            .skip(1)
            .map(|r| (r.realm, r.pose.universe_tick))
            .collect();
        assert_eq!(
            held,
            vec![
                (GALAXY, UniverseTick(101)),
                (RealmId::System(9), UniverseTick(101))
            ],
            "the held stratum's rows ADVANCE to the fold's tick by their own relative velocity \
             (2026-09-05; at rest here, so only the stamp moves)"
        );
    }

    /// G-PARENT-TRUE (look_horizon.md §3.5 C1, slice 0 — DECLARED RED BEFORE THE SLICE): a
    /// relayed interior row's hierarchy parent is the RELAYED CHILD that authored the interior
    /// (the star system), never the stratum's chain author (the galaxy). The departure shape:
    /// the observer stands in the galaxy, the star system is a live member child relaying its
    /// planets — every planet row's parent must be the star system.
    #[test]
    fn g_parent_true_a_relayed_interiors_parent_is_the_relayed_child_not_the_stratum_author() {
        let t = tuning();
        let system = RealmId::System(7);
        let galaxy_level = level(
            T,
            None,
            vec![row(
                system,
                sys(),
                galaxy(),
                DVec3::new(1000.0, 0.0, 0.0),
                T,
            )],
        );
        let mut ingest = WindowIngest::default();
        assert_eq!(
            ingest.ingest_frame(galaxy_level.clone(), &t),
            Ingested::Applied
        );
        ingest.ingest_membership(&[system], &[]);
        assert!(ingest.ingest_relay_level(
            system,
            T,
            vec![row(
                RealmId::Planet(7),
                planet(),
                sys(),
                DVec3::new(30.0, 0.0, 0.0),
                T,
            )],
            &t,
        ));
        let authors = vec![GALAXY];
        let ingests: Vec<&WindowIngest> = vec![&ingest];
        let fold = compose(GALAXY, galaxy(), T, &authors, &[&galaxy_level], 1, &ingests);
        assert_eq!(fold.relay_rows, 1, "the planet composed through the relay");
        let mut scene = ShadowScene::default();
        let _ = scene.advance(GALAXY, &authors, Some(fold), &t);
        let rows = scene_level_rows(GALAXY, galaxy(), T, &authors, &ingests, &scene);
        let planet_row = rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(7))
            .expect("the relayed planet row is in the composed level");
        assert_eq!(
            planet_row.parent,
            Some(system),
            "G-PARENT-TRUE: a planet row's parent is the star system that authored it, \
             never the galaxy (the stratum's chain author)",
        );
        // And the SYSTEM's own row (the galaxy's direct child) parents on the galaxy.
        let system_row = rows
            .iter()
            .find(|r| r.realm == system)
            .expect("the system's placement row is in the composed level");
        assert_eq!(system_row.parent, Some(GALAXY));
    }

    /// The Q2 relay's ingest storage after C4's ring: the fence guard orders incarnations; a
    /// relayed level joins its child's RING (an older stamp INSIDE the span is retained apart —
    /// the at-or-before resolution's raw material; a stamp behind the span refuses; a
    /// re-delivered stamp replaces); the relayed roster vouches the child's OWN markers off the
    /// NEWEST level (empty before the first level — fail-closed).
    #[test]
    fn relay_storage_orders_fences_and_rings_levels_and_vouches_rosters() {
        let t = tuning(); // span 5, a look's life 7
        let mut ingest = WindowIngest::default();
        let child = RealmId::Planet(7);
        // Fence order: first admit records; an older fence refuses; same-or-newer admits.
        assert!(ingest.admit_relay_fence(child, vd_core::Fence(3)));
        assert!(!ingest.admit_relay_fence(child, vd_core::Fence(2)));
        assert!(ingest.admit_relay_fence(child, vd_core::Fence(3)));
        assert!(ingest.admit_relay_fence(child, vd_core::Fence(4)));
        // Roster before any level: EMPTY (fail-closed — a marker about anything refuses).
        assert_eq!(ingest.relay_child_roster(child), BTreeSet::new());
        // A level stores; its rows are the child's attested roster.
        let rows = vec![row(
            RealmId::Area(3),
            FrameRef::AreaLocal {
                planet_seed: 7,
                area_seed: 3,
            },
            planet(),
            DVec3::X,
            T,
        )];
        assert!(ingest.ingest_relay_level(child, T, rows.clone(), &t));
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::from([RealmId::Area(3)])
        );
        // An OLDER level inside a look's life (head 100, life 7 ⇒ floor 93) joins the ring APART —
        // the roster still reads the newest; the at-or-before resolution can now serve both.
        assert!(ingest.ingest_relay_level(child, UniverseTick(99), Vec::new(), &t));
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::from([RealmId::Area(3)]),
            "the roster reads the NEWEST ring level"
        );
        assert_eq!(
            ingest.relay_level_at(child, UniverseTick(99)),
            Some((UniverseTick(99), &[][..])),
            "the older stamp resolves exactly"
        );
        // OLDER than a look may be (head 100, life 7 ⇒ 92 refuses): fail-closed, counted by the caller.
        // ★ CORRECTED (the physics track's F8-13; the step 1 plan's §3.114 item 9 (g)): behind the span before.
        assert!(!ingest.ingest_relay_level(child, UniverseTick(92), Vec::new(), &t));
        // A tick before each held level: the oldest one stands in (★ CORRECTED by F8-15e; `None` before).
        assert_eq!(
            ingest.relay_level_at(child, UniverseTick(98)),
            Some((UniverseTick(99), &[][..]))
        );
        assert_eq!(
            ingest.relay_level_at(RealmId::Planet(9), T),
            None,
            "an unknown child resolves nothing"
        );
        // A re-delivered stamp REPLACES (latest-wins per tick), and the ring trims what no fold
        // can ask for: with the head at 106 the oldest tick of a fold is 101, and the level of 100
        // is its picture, so the level of 99 goes and the level of 100 stays.
        assert!(ingest.ingest_relay_level(child, UniverseTick(99), rows.clone(), &t));
        assert_eq!(
            ingest
                .relay_level_at(child, UniverseTick(99))
                .map(|(_, r)| r.len()),
            Some(1),
            "the re-delivered stamp replaced its slot"
        );
        assert!(ingest.ingest_relay_level(child, UniverseTick(106), Vec::new(), &t));
        let stamp = |ingest: &WindowIngest, tick: u64| {
            ingest
                .relay_level_at(child, UniverseTick(tick))
                .map(|(at, _)| at.0)
        };
        assert_eq!(
            [99, 101, 105, 106].map(|tick| stamp(&ingest, tick)),
            [Some(100), Some(100), Some(100), Some(106)],
            "the picture of each tick at (99, 101, 105, 106): the ring keeps what a fold can ask for"
        );
        // One tick past a look's life behind the newest (100 + 7 < 108), the old level goes.
        assert!(ingest.ingest_relay_level(child, UniverseTick(108), Vec::new(), &t));
        assert_eq!(
            [105, 106].map(|tick| stamp(&ingest, tick)),
            [Some(106), Some(106)],
            "no level older than a look may be stays"
        );
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::new(),
            "the newest level (empty rows) is the roster now"
        );
    }
}
