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
//!    PARENT's shipped verdict ([`View::has_in_range`]) and is never re-derived.
//!
//! THE SHEAR LAW (§2.6.3) is enforced by the type system this workspace already proves: every
//! fold runs through `vd_core::frame::transfer_frame` with per-hop [`PlacementBook`]s built at
//! exactly the common tick, so a mixed-tick fold is refused by `FrameError::InstantMismatch` —
//! never silently blended. The G-SHEAR unit half below includes the DELIBERATE mixed-tick compose
//! that MUST fail (anti-vacuity). ★ A computer that is late has no word for that tick: then its last word goes on to it, by
//! the speeds and the turns that it states itself ([`View::level_for`]; the physics track's F8-16a, ruling PH83; the
//! step 1 plan's §3.124 item 3b, rule 16).

use std::cmp::Reverse;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;

use vd_core::Fence;
use vd_core::frame::{FrameError, FramePlacement, transfer_frame};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::UniverseTick;
use vd_core::kinematics;
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose};
use vd_wire::channels::{INTERP_BUFFER_MS, RealmSnap, copy_ticks};
use vd_wire::held::ListDigest;
use vd_wire::session_flow::{BodyStmt, HopRow, WindowId, WindowScope};

use crate::in_range::InRange;
use crate::joined::{Listed, in_both};
use crate::look::{Look, LookTable, composed_bag};
use crate::still::{AsOf, StillChildren};
pub use crate::words::WindowLevel;
use crate::words::{
    Beside, Beyond, History, Last, Leaver, Spoken, Stay, Went, Whom, Words, gone_on, row_in,
    secs_between,
};

mod view;
pub use view::{Inside, Level, Roster, View};

/// The ONE config home for every derived bound the composer uses (§2.6.7: "One `WindowTuning`
/// struct holds every derived bound — no magic numbers"). Every bound is the owner-law 3(a)
/// derivation — at least two cadence beats plus one tick, never a free literal — off the SAME
/// keep-alive beat the gateway already re-asserts windows on (`window_keepalive_cadence`), so the
/// subscriber, the holder's TTL and the composer's retention all breathe on one rhythm.
///
/// ★ AN AGE COUNTS WHAT CAME, NEVER A SILENCE (the physics track's F8-15e part (i), a second review's finding; ruling
/// PH83; the step 1 plan's §3.123). While every computer speaks, one level comes and one picture is made in each tick, and
/// the bounds are ticks. A computer that says nothing takes nothing back. So the age of a word counts the LEVELS of its
/// window that came since ([`WindowIngest::levels_ago`]), and the age of a look that no window says any more counts the PICTURES that
/// were made since ([`PictureClock`]).
///
/// **Example.** The computer of the home planet hangs for two seconds under a player. Its next level comes at once, and
/// its looks some ticks later. Before, that level made the old looks two seconds old, so the planet went dark for those
/// ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowTuning {
    /// How many ticks behind its newest stamp a window's level ring retains (ring K = two
    /// beats + one): wide enough that one whole lost keep-alive of cross-shard arrival skew
    /// still leaves a common tick to fold at. (★ What a realm says to everybody is held longer: [`WindowIngest::store_whole`].)
    pub ring_span_ticks: u64,
    /// ONE HOLD: the same 2-beats-+-1 confirmation window after which the shard side would have TTL-expired the fan. For so
    /// many pictures a look is kept that no window says any more ([`crate::scene::LookShelf`]), for so many levels a turn
    /// waits for a missing part ([`ShadowScene::turns_now`]), and over a silence of everybody that is longer nothing goes on
    /// ([`Spoken`]).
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
    /// ★ FOR HOW MANY TICKS A NEW PICTURE THAT IS READY WAITS FOR THE OLD ONE (the physics track's F8-16a, ruling PH83; the
    /// step 1 plan's §3.124 item 3b): the client changes from one to the other at a tick that both show. It is as long as
    /// the realm that the player left goes on to say the player's copy behind the take-over ([`copy_ticks`]).
    pub overlap_ticks: u64,
    /// ★ BY HOW MANY TICKS A PICTURE MAY STAND BEHIND THE PLAYER'S OWN REALM (F8-16a, ruling PH83; the step 1 plan's §3.124
    /// item 3b, rule 16). The client draws the world [`INTERP_BUFFER_MS`] behind its newest word, and the next word comes one
    /// tick later. So a word that is late by no more than this is on the screen in time, and for one that is later no picture
    /// waits ([`meeting_tick`]).
    ///
    /// **Example.** At 20 ticks a second the client draws 2.4 ticks behind, so one tick may be missing. At 50 ticks a second
    /// it draws 6 ticks behind, and five may be missing.
    pub late_ticks: u64,
    /// ★ FOR HOW MANY LEVELS OF THE PLAYER'S OWN REALM THE PART OF A SILENT COMPUTER GOES ON (F8-16a, rule 16): the span of a
    /// ring and one hold, as long as such a part stayed before. Then it leaves the picture: a realm that does not run is not
    /// drawn (SL3). For so many ticks a window knows who left its author's words ([`Words::forget`]).
    pub silent_ttl_ticks: u64,
    /// The universe tick rate — seconds per tick for the closed-form advance of a row whose computer is late: time is
    /// seconds, the rate is a knob passed in, never a global constant.
    pub tick_hz: u32,
}

impl WindowTuning {
    /// Derive every bound from the one keep-alive beat (ticks). `beat` is already itself derived
    /// (`session_recheck_interval`, else tick-rate/2) — this only applies the 2-beats-+-1 law, and one beat more for
    /// the looks.
    #[must_use]
    pub fn derive(beat_ticks: u64, tick_hz: u32) -> WindowTuning {
        let two_beats_one = 2 * beat_ticks + 1;
        let drawn_behind = INTERP_BUFFER_MS * f64::from(tick_hz) / 1000.0;
        WindowTuning {
            ring_span_ticks: two_beats_one,
            hold_ttl_ticks: two_beats_one,
            look_ttl_ticks: two_beats_one + beat_ticks,
            overlap_ticks: copy_ticks(tick_hz),
            late_ticks: (drawn_behind as u64).saturating_sub(1),
            silent_ttl_ticks: 2 * two_beats_one,
            tick_hz,
        }
    }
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
    /// (`window_level_refused`) — composing that far back would fold a past nobody else retains. ★ And one of a tick from before the
    /// window counts ([`WindowIngest::opens`]).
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

/// Per-window ingest state (§2.6.2 `WindowState`'s data half): the level ring, the latest bodies
/// per subject, and the parent's shipped membership verdict. Held INSIDE the gateway's per-window
/// record, so closing the window drops it — zero windows, zero composer state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WindowIngest {
    /// ★ Whether the realm speaks here to everybody (F8-17b, rule (n)), and not to the lookers in one place alone.
    speaks_to_all: bool,
    /// The level ring ([`Words`]), ascending by stamp; retention = [`WindowTuning::ring_span_ticks`] behind
    /// the newest (K = 2 beats + 1, derived), and the last two levels before them, so a silence has a word on each side
    /// ([`Words::trim`]). ★ What the realm says to everybody is held longer ([`WindowIngest::store_whole`]).
    /// ONLY WHOLE TICKS: a tick sent in parts enters it when its last part lands (minor 35).
    words: Words,
    /// ★ The ticks of the newest whole levels, ascending: what an age is counted in here ([`WindowIngest::levels_ago`]).
    /// One more than the longest age that is asked for ([`WindowTuning::silent_ttl_ticks`]).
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
    /// ★ The realms that the list let go of, each with the newest level that was here then, where one was ([`View::shows_who_is_in`]). For as long as the
    /// words know who left them.
    let_go: BTreeMap<RealmId, Option<UniverseTick>>,
    /// The Q2 relay's per-child holdings on the PARENT's window (mesh minor 17; owner-approved
    /// 2026-08-16 — owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a
    /// per-child RING of relayed interior LEVELS (look_horizon.md §3.5 C4 — the child's own
    /// authored rows in its OWN frame; the newest is also the attested roster its relayed markers
    /// are vouched against), ascending by stamp, for each tick of a look's life
    /// ([`WindowIngest::ingest_relay_level`]). The ring is what lets the fold
    /// resolve a relay AT THE TICK THE CHAIN COMPOSED AT instead of demanding exact tick equality
    /// between two follower clocks (the D-WINDOW-6(2) root cause). The relayed BODY statements
    /// land in `look_of`/`marker_of` like every other admitted body (the §2.8 marker⇒look
    /// handover needs nothing new downstream). No ring is empty.
    ///
    /// ★ Also of the child that the chain goes through: it is the other half of that author's words ([`History`], F8-16a).
    insides: BTreeMap<RealmId, Words>,
    /// The newest CHILD fence seen per relayed child — the zombie guard (a deposed incarnation's
    /// relay is refused; carried, never authorizing). Since look horizon slice 3 it also orders
    /// GRANDCHILD incarnations (the interior forward's fences land in the same per-realm map —
    /// it generalises unchanged, §3.5 C7). ★ A fence goes with the last word that is held of its realm (F8-17b; [`WindowIngest::prune_stale`]).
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
    /// ★ THE TICK FROM WHICH ON THE WINDOW COUNTS (F8-17b, rule (o)): the one of its first whole list, whose end the author said (F8-15e part (h);
    /// [`View::confirmed`]). None before that. Nought for a window that counted by its levels alone when that end came ([`WindowIngest::opens`]).
    opened_at: Option<UniverseTick>,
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
    /// A window of the scope `scope` that heard nothing yet.
    #[must_use]
    pub fn of(scope: WindowScope) -> WindowIngest {
        WindowIngest {
            speaks_to_all: scope == WindowScope::Occupants,
            ..WindowIngest::default()
        }
    }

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
        if Some(level.at) < self.opened_at {
            return Ingested::BehindRing;
        }
        let Some(level) = self.words.merge(level) else {
            return Ingested::Applied;
        };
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

    /// ★ THE TICK `at` PASSES in a window that has no word for it (F8-17b, rule (n); [`crate::gateway`]'s book of the windows says for whom).
    pub fn passes(&mut self, at: UniverseTick, tuning: &WindowTuning) {
        let nothing = WindowLevel {
            at,
            hop: None,
            rows: Vec::new(),
        };
        let _ = self.ingest_frame(nothing, tuning);
    }

    /// Put one whole tick in the ring, in stamp order, and trim the ring to its span.
    ///
    /// ★ WHAT THE REALM SAYS TO EVERYBODY IS HELD FOR AS LONG AS A PICTURE CAN STAND ON IT (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128; FOUND by the gate of the ships
    /// that come to rest behind a broken way): as long as who left it is known ([`WindowIngest::forgotten`]). A looker's half can end while the realm's half goes on. The looker's
    /// ship flew away, and no computer says yet where it is, so each picture stands on the last tick that both halves have ([`View`]), for two holds at most
    /// ([`View::stands_off`]). A looker's own half needs one span alone: its ring stands still where the looker's words end.
    ///
    /// **Example.** A carrier flies out of System 7 with a player, and the galaxy's line is cut for a second and a half. System 7's planets and ships stay in the player's picture.
    /// Before, all of them were gone after one second, until the galaxy's line was back.
    fn store_whole(&mut self, level: WindowLevel, tuning: &WindowTuning) {
        let i = self.heard.partition_point(|heard| *heard < level.at);
        self.heard.insert(i, level.at);
        if self.heard.len() as u64 > tuning.silent_ttl_ticks + 1 {
            self.heard.pop_front();
        }
        self.still.hears_a_level(&level);
        self.words.hear(level);
        let newest = self.newest().map_or(0, |newest| newest.0);
        let span = UniverseTick(newest.saturating_sub(tuning.ring_span_ticks));
        let forgotten = self.forgotten(tuning);
        let from = if self.speaks_to_all { forgotten } else { span };
        self.words.trim(from);
        self.words.forget(forgotten);
        self.still.trim(forgotten);
        let is_known = |since: &Option<UniverseTick>| since.is_none_or(|since| since > forgotten);
        self.let_go.retain(|_, since| is_known(since));
    }

    /// The first tick in which the author named `realm` no more when it left last, up to the tick `until`, as far as this window knows it still.
    fn last_out(&self, realm: RealmId, until: UniverseTick) -> Option<UniverseTick> {
        let flew = self.words.last_out(realm, until);
        flew.max(self.still.last_out(realm, until))
    }

    /// ★ The tick up to which no picture asks for a last word here (F8-16c, F38), nor for a level of what the realm says to everybody (F8-17b): one silence before the level that came as many levels ago
    /// ([`WindowTuning::silent_ttl_ticks`]). A picture can be so far behind the newest level, where the player's own computer hangs, or where
    /// this one is the first that speaks again behind a silence of everybody; and it asks for last words of so many ticks.
    fn forgotten(&self, tuning: &WindowTuning) -> UniverseTick {
        let first = self.heard.front().map_or(0, |first| first.0);
        UniverseTick(first.saturating_sub(tuning.silent_ttl_ticks))
    }

    /// How many of the newest levels were said after the tick `at`.
    fn levels_after(&self, at: UniverseTick) -> u64 {
        (self.heard.len() - self.heard.partition_point(|heard| *heard <= at)) as u64
    }

    /// ★ THE TICK OF THE LEVEL THAT CAME `levels` LEVELS BEFORE THE NEWEST ONE (F8-15e part (i)): what was said before it
    /// is more than `levels` levels old. The ticks before the first level count as levels. None before the first level.
    ///
    /// **Example.** The computer of a planet says a level in each tick up to tick 100, hangs, and says the next one at tick
    /// 200. Three levels before that one comes tick 98, so a look of tick 99 is not older than three levels.
    #[must_use]
    pub fn levels_ago(&self, levels: u64) -> Option<UniverseTick> {
        let newest = self.heard.back();
        newest.map(|newest| self.levels_before(*newest, levels))
    }

    /// ★ THE SAME AS OF THE TICK `at` (F8-17b, rule (q)): the tick of the level that came `levels` levels before the last one up to it. So what a picture that stands on an older level calls
    /// "a moment ago" is a moment before that level. The ticks before the first level that is remembered count as levels.
    fn levels_before(&self, at: UniverseTick, levels: u64) -> UniverseTick {
        let up_to = self.heard.partition_point(|heard| *heard <= at);
        let Some(last) = up_to.checked_sub(1) else {
            return UniverseTick(at.0.saturating_sub(levels));
        };
        let held = last.min(levels as usize);
        let before_the_first = levels - held as u64;
        let first = self.heard[last - held].0;
        UniverseTick(first.saturating_sub(before_the_first))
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
        let whole = self.newest();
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

    /// ★ THE NUMBER OF THE LIST THAT THIS WINDOW HOLDS (S11; F8-17b, stage S4t), or `None` before a whole one came: the still children on a window for
    /// everybody, and whom they have in range on one of lookers.
    ///
    /// Stated back to the shard on every `WindowOpen`, so the shard compares a counter instead of guessing what was lost. **Made by the
    /// SAME code as the shard's** ([`vd_wire::held`]) — two spellings of one number would make every keep-alive re-send the whole
    /// list, which is the exact cost this removes.
    #[must_use]
    pub fn list_digest(&self, scope: WindowScope) -> Option<u64> {
        let digest = match scope {
            WindowScope::Occupants => self.still.digest(),
            WindowScope::Child(_) => self.range.digest(),
        };
        digest.map(ListDigest::number)
    }

    /// Ingest who stands still of the author's children (slice S10) — stated once on the reliable lane, at the tick `authored_at`. A child
    /// joins the roster of each level from that tick on, held or still to come, so a roster that arrives after a frame
    /// is not invisible until the next one; the levels before it keep the children that stood still then
    /// ([`StillChildren::hear`]).
    ///
    /// ★ With no rows it can be the end of a whole list, on either kind of window, and of an opening (F8-17b, stage S4t).
    pub fn ingest_static_rows(
        &mut self,
        rows: Vec<RealmSnap>,
        authored_at: UniverseTick,
        tuning: &WindowTuning,
    ) {
        let words = &self.words;
        let last = |realm: RealmId| words.last_word_of(realm);
        if self.still.hear(rows, authored_at, &last) {
            let since = self.newest();
            let left = self.range.ends();
            self.looks_rev += u64::from(!left.is_empty());
            self.let_go
                .extend(left.into_iter().map(|realm| (realm, since)));
            let counts = self.counts_by_its_levels(tuning);
            self.opens(if counts { UniverseTick(0) } else { authored_at });
        }
    }

    /// Whether the window said one hold of levels: then a picture may be made of it before the end of its opening comes ([`View::confirmed`]).
    fn counts_by_its_levels(&self, tuning: &WindowTuning) -> bool {
        self.heard.len() as u64 > tuning.hold_ttl_ticks
    }

    /// ★ THE FIRST WHOLE LIST IS HERE, and it is of the tick `from`: no level of an older tick counts (F8-17b, rule (o), ruling PH83; the step 1 plan's §3.128).
    /// The author's levels name whom one of its lists names, and it had none for these lookers before. The next whole lists change nothing here.
    ///
    /// **Example.** A player steps out of a ship into the galaxy, beside a freighter that nobody else at this gateway has in range. The galaxy's levels name the
    /// freighter from the tick of that player's first list on. Before, the first picture could be of an older level, and the freighter came some ticks later.
    fn opens(&mut self, from: UniverseTick) {
        if self.opened_at.is_none() {
            self.opened_at = Some(from);
            self.words.begins_with(from);
            self.heard.retain(|at| *at >= from);
            self.assembling.retain(|at, _| *at >= from);
        }
    }

    /// Ingest who of the author's children stands still no more, on a window for everybody ([`StillChildren::hear_gone`]).
    pub fn ingest_gone(&mut self, gone: &[RealmId]) {
        self.still.hear_gone(gone);
    }

    /// A whole list of the still children, as the older gates say it: the end of the opening is in it, and the window counts from its first level on.
    #[cfg(test)]
    pub(crate) fn ingest_whole_roster(&mut self, rows: Vec<RealmSnap>, authored_at: UniverseTick) {
        self.opens(UniverseTick(0));
        self.ingest_gone(&[]);
        let parts = [rows, Vec::new()].into_iter();
        let from = parts.len() - 1;
        for (i, part) in parts.enumerate() {
            if (i == from) | !part.is_empty() {
                self.ingest_static_rows(part, authored_at, &tests::tuning());
            }
        }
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
        let before = self.insides.len();
        let is_fresh = |words: &Words| words.newest().is_some_and(|level| level.at.0 >= cutoff);
        self.insides.retain(|_, words| is_fresh(words));
        let relays = (before - self.insides.len()) as u64;
        // ★ THE FENCE OF A REALM GOES WITH THE LAST OF ITS WORDS (F8-17b, ruling PH86; FOUND by a reader): a window for everybody stands for as long as the gateway has
        // a player there, and each ship that anybody ever had in range left its fence in it. **Example.** A million ships fly past the galaxy's players in a month.
        let (looks_of, insides) = (&self.look_of, &self.insides);
        let is_held = |realm: &RealmId| looks_of.contains_key(realm) | insides.contains_key(realm);
        self.relay_fence.retain(|realm, _| is_held(realm));
        self.oldest = self.oldest_held();
        (looks, relays)
    }

    /// The age of the oldest thing that [`WindowIngest::prune_stale`] can drop; the end of time where nothing is held.
    fn oldest_held(&self) -> UniverseTick {
        let stated = self.look_of.values().map(|(at, _)| *at);
        let admitted = self.interior_admitted.values().map(|(at, ())| *at);
        let relayed = self.insides.values().filter_map(Words::newest);
        let relayed = relayed.map(|level| level.at);
        let all = stated.chain(admitted).chain(relayed);
        all.min().unwrap_or(UniverseTick(u64::MAX))
    }

    /// Hear one attested `WindowMembership` of a looker's window: who came into the range and who left it. The same names again change nothing
    /// here, so no picture is made again for them.
    pub fn ingest_membership(&mut self, added: &[RealmId], removed: &[RealmId]) {
        let since = self.newest();
        let goes = removed.iter().filter(|realm| self.range.names(**realm));
        self.let_go.extend(goes.map(|realm| (*realm, since)));
        self.looks_rev += u64::from(self.range.hear(added, removed));
    }

    /// The newest retained stamp (`None` before the first frame).
    #[must_use]
    pub fn newest(&self) -> Option<UniverseTick> {
        self.words.newest().map(|level| level.at)
    }

    /// Is the newest tick this window heard still missing a part (minor 35)? Then the composer
    /// folds an older whole tick this pass; before minor 35 it folded the part, and the missing
    /// part's realms left the picture (`window_pictures_awaiting_parts`).
    #[must_use]
    pub fn awaiting_part(&self) -> bool {
        self.assembling.keys().next_back().copied() > self.newest()
    }

    /// Does the author's newest roster name `realm` as a direct child? THE stream-only child-set
    /// source for the marker admission (§2.6.2 deletes the seed-forest second source): the
    /// author's own attested full-roster rows, nothing else.
    ///
    /// ★ One that stands still no more counts until a level of that tick is here (F8-17b, stage S5; [`StillChildren::names`]). So what a freighter that takes off says of
    /// its hold does not wait for that level.
    #[must_use]
    pub fn rosters(&self, realm: RealmId) -> bool {
        let newest = self.words.newest();
        let moves = newest.and_then(|level| row_in(&level.rows, realm));
        moves.is_some() || self.still.names(realm, self.newest())
    }

    /// ★ Whether the author named `realm` as a direct child now or a moment ago (F8-16c, ruling PH83; the step 1 plan's §3.126, rule
    /// C-6): its newest roster does, or its words know still that the realm left them. The levels go on one lane and what the
    /// children say on another one, so the last word that a ship said of what stands in it can come behind the level that names the
    /// ship no more. The author's own words vouch for it.
    ///
    /// **Example.** A walker steps out of a ship onto the third planet, and in the next tick a carrier flies out of System 7. What
    /// the carrier said of its hangar comes three ticks behind that, and the shuttle goes with the carrier.
    #[must_use]
    pub fn named_lately(&self, realm: RealmId) -> bool {
        self.rosters(realm) || self.words.know_who_left(realm)
    }

    /// ★ WHETHER THE WINDOW OPENED BEHIND THE TICK `said` (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a wide run of
    /// the stories): then nobody can know here whom the author named at that tick. The author's own computer forwards what a child
    /// said of that tick, and it forwards nobody else's words. So such a word needs no name.
    ///
    /// **Example.** A pilot flies into System 7 with tick 101, and in that tick a carrier flies out of it. The first level of the
    /// pilot's new window does not name the carrier. What the carrier said of its hangar at tick 100 comes with it, and the shuttle in
    /// the hangar is in the pilot's first picture. Before, that word waited for a name, and nobody ever read it.
    #[must_use]
    pub fn opened_behind(&self, said: Option<UniverseTick>) -> bool {
        self.words.began_behind(said)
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
        let newest = self.words.newest().into_iter().flat_map(|l| &l.rows);
        let still = self.still.named(self.newest());
        newest.map(|r| r.realm).chain(still)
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
    /// code; the step 1 plan's §3.114 item 9 (g)): the newest level at or before the first level that this window's own
    /// ring holds, and each level after it. A realm at rest sends its picture once in each beat, so the last picture before
    /// a stop can be older than the ring's span and still be the picture of each tick up to the next one. Before, each
    /// level more than the span behind the newest went, so the first new picture after a stop took the old one away.
    ///
    /// **Example.** The pictures of a parked ship come at ticks 100 and 125. The galaxy's own frame of tick 125 is still
    /// on its way, so the gateway composes tick 124 and draws the ship from its picture of tick 100.
    ///
    /// ★ AND A SILENCE TAKES NOTHING FROM IT (F8-16a, rule 16; [`Words::trim`] keeps one level more, for the turn of a thing):
    /// the number of its levels is what has a bound, one for each
    /// tick of a look's life ([`WindowTuning::look_ttl_ticks`]), and not their age. **Example.** The galaxy's computer hangs
    /// between the ticks 373 and 400, and its word of the inside of System 8 comes before its own frame of tick 400. The
    /// pilot's hull is late, so the picture is of tick 381, and it shows System 8's ships by their word of tick 373. Before,
    /// that word was too old for the ring, and a ship that turned stood askew by 19 ticks of its turn.
    pub fn ingest_relay_level(
        &mut self,
        child: RealmId,
        at: UniverseTick,
        mut rows: Vec<RealmSnap>,
        tuning: &WindowTuning,
    ) -> bool {
        rows.sort_by_key(|row| row.realm);
        let first_held = self.words.first().map(|level| level.at);
        let forgotten = self.forgotten(tuning);
        self.oldest = self.oldest.min(at);
        let words = self.insides.entry(child).or_default();
        let head = words.newest().map_or(at, |newest| newest.at);
        if at.0 + tuning.look_ttl_ticks < head.0 {
            return false;
        }
        let head = head.max(at);
        words.hear(WindowLevel {
            at,
            hop: None,
            rows,
        });
        // The oldest tick that a fold of this window can ask for: the start of the window's own ring.
        let from = UniverseTick(head.0.saturating_sub(tuning.ring_span_ticks));
        words.trim(first_held.unwrap_or(from));
        words.keep(tuning.look_ttl_ticks + 1);
        words.forget(forgotten);
        true
    }

    /// The relayed child's own attested roster (from its newest relayed level) — what its
    /// relayed MARKER statements are vouched against (empty before the first level: fail-closed,
    /// exactly like [`WindowIngest::rostered`]).
    #[must_use]
    pub fn relay_child_roster(&self, child: RealmId) -> BTreeSet<RealmId> {
        let newest = self.insides.get(&child).and_then(Words::newest);
        let rows = newest.into_iter().flat_map(|level| &level.rows);
        rows.map(|row| row.realm).collect()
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
}

/// ★ WHAT A PICTURE READS OF THE INSIDE OF ONE REALM (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6): the inside as the
/// window `by` of the chain relays it, and the words of the same inside that each other window relays, where there are some. All of
/// them are the words of ONE author, the realm's own computer, whichever way they came ([`History`]).
#[derive(Clone, Debug)]
struct Ring<'a> {
    by: usize,
    inside: Inside<'a>,
    others: Vec<&'a Words>,
    /// ★ How many ticks from the picture's one the level stands off by which a computer that relays the inside names the realm. None: no
    /// such computer does. Where one does, the next words of the inside come this way.
    named_off: Option<u64>,
}

impl<'a> Ring<'a> {
    /// The inside as the window `by` relays it, and the realm's row in that window's level `named`, which is `off` ticks from the picture's.
    fn read(
        by: usize,
        inside: Inside<'a>,
        named: &Roster<'_>,
        off: u64,
    ) -> (Option<RealmSnap>, Ring<'a>) {
        let row = named.row_of(inside.child);
        let ring = Ring {
            by,
            inside,
            others: Vec::new(),
            named_off: row.as_ref().map(|_| off),
        };
        (row, ring)
    }

    /// ★ ONE INSIDE, ONE RING THAT SPEAKS: of `rings` the one whose level is nearest to the tick `t`. Of two that are as near
    /// the one of the computer that has the realm by the nearer word speaks. Where that says nothing, the earlier one speaks: a picture shows
    /// nothing that comes later (F47). ★ Each other one stays beside it (F8-17b, ruling PH86; the step 1 plan's §3.128; FOUND by a wide run of the stories: before, one of them did): it tells how
    /// a thing turns that the first new word alone names, and who left between the words.
    ///
    /// **Example.** A carrier flies out of System 7 and comes back half a second later. Until System 7's computer speaks of the
    /// hangar again, the galaxy's last word of it speaks, and not the one that System 7's computer said before the carrier left.
    fn joined(mut rings: Vec<Ring<'a>>, t: UniverseTick) -> Option<Ring<'a>> {
        rings.sort_by_key(|ring| {
            let at = ring.inside.level.at;
            let named_off = ring.named_off.unwrap_or(u64::MAX);
            (at.0.abs_diff(t.0), named_off, at)
        });
        let named_off = rings.iter().filter_map(|ring| ring.named_off).min();
        let others = rings.iter().skip(1);
        let others = others.map(|ring| ring.inside.words).collect();
        let speaks = rings.into_iter().next();
        speaks.map(|speaks| Ring {
            others,
            named_off,
            ..speaks
        })
    }

    /// All words of the inside that the picture reads.
    fn words(&self) -> History<'_> {
        History {
            own: self.inside.words,
            relayed: None,
            others: &self.others,
        }
    }

    /// By which of these words the picture has `realm`: as [`View::says_of`] says it of a realm's own words.
    fn says_of(&self, realm: RealmId) -> (UniverseTick, Option<ItsWord<'_>>) {
        let level = self.inside.level;
        let word = row_in(&level.rows, realm);
        let beside = |word| (word, self.words().beside(level.at));
        (level.at, word.map(beside))
    }

    /// Who left the inside, of those that `whom` names, up to the tick that the picture reads it as of.
    fn leavers<'b>(&'b self, whom: Whom<'b>) -> impl Iterator<Item = Leaver> + 'b {
        self.words().leavers(self.inside.said, whom)
    }

    /// Each realm that these words name, and each one of `whom` that they named last.
    fn names<'b>(&'b self, whom: Whom<'b>) -> impl Iterator<Item = RealmId> + 'b {
        let rows = self.inside.level.rows.iter().map(|row| row.realm);
        rows.chain(self.leavers(whom).map(|leaver| leaver.last.realm))
    }

    /// Whether no realm stands in the inside, and none of `whom` left it a moment ago. It is so in nearly each ship.
    fn is_empty(&self, whom: Whom<'_>) -> bool {
        self.names(whom).next().is_none()
    }

    /// The tick of these words where something moves in the inside. (One in which nothing moves is said again at its beat only,
    /// F8-13. Its word is quiet, and not late.)
    fn late(&self) -> Option<UniverseTick> {
        let level = self.inside.level;
        let moves = level.rows.iter().any(|row| row.pose.vel != DVec3::ZERO);
        moves.then_some(level.at)
    }
}

/// One row of the window catalog the chain derivation reads: the window of the lookers in one realm as (id, that realm,
/// author, confirmed). Built by the gateway from its live window map — session/stream state
/// only, no world model (§2.6.2). ★ The windows on which the realms speak to everybody are no step of a way (F8-17b, rule (n)): each view reads its own one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CatalogRow {
    pub window: WindowId,
    /// The realm in which the lookers of the window are: a child of `author`, or `author` itself.
    pub child: RealmId,
    pub author: RealmId,
    /// Whether a picture may be made of the window ([`View::confirmed`]) — a `Child(c)` window's levels ARE
    /// the author's attested parenthood claim; an unconfirmed hop never extends a chain.
    pub confirmed: bool,
}

/// ★ THE WINDOWS OF THE GATEWAY AS THE CHAINS READ THEM, found by realm (F8-15c, ruling PH83; the step 1 plan's §3.120
/// item 3 (a)). It is made once at each pass, and each chain asks it one question for each hop. Before, each hop of
/// each session's chain searched all the windows.
///
/// Where two windows of those who stand in one realm would answer for it, the one that opened first does. ★ Two realms can answer for
/// one child: a hull that crossed has a window on the realm that it left beside the one on its new realm (F8-16a, rule 15).
/// Each CONFIRMED one is a way up, and [`derive_chain`] takes one of them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Catalog {
    /// An author's own window.
    own: BTreeMap<RealmId, WindowId>,
    /// The hops above a child, in the order that their windows opened.
    hops: BTreeMap<RealmId, Vec<ChainHop>>,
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
            if row.child == row.author {
                catalog.own.entry(row.author).or_insert(row.window);
            } else if row.confirmed {
                catalog.hops.entry(row.child).or_default().push(hop);
            } else {
                catalog.waiting.insert(row.child);
            }
        }
        catalog
    }

    /// The window that shows `realm` to those who stand in it.
    #[must_use]
    pub fn own_of(&self, realm: RealmId) -> Option<WindowId> {
        self.own.get(&realm).copied()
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
    /// Whether a way up came to one realm twice. It ended there, and that is counted (`window_chain_cycle`).
    pub cycled: bool,
}

/// Derive one session's chain from SESSION LINEAGE + ATTESTED HOP ROWS ONLY: the leaf realm is
/// the session's own (its live sub names it), the own-level window is the one of those who stand in it
/// (`Child(leaf)`, authored by the leaf itself; F8-17b), and each upward hop is a CONFIRMED `Child(current)` window — whose
/// received levels are the author's attested claim `author = parent(current)`. No seed table, no
/// world model. Cycle-safe: a repeated author truncates the chain and flags it.
///
/// ★ WHERE TWO REALMS ANSWER FOR ONE CHILD, `rank` SAYS WHICH WAY UP THE PICTURE TAKES (F8-16a, ruling PH83; the step 1
/// plan's §3.124 item 3b, rule 15): it judges each whole way from the child up, and the highest one is taken. Only a child
/// that crosses has two for some ticks. ★ Each way that is judged has a realm in it: one that comes back at once to a realm below shows
/// nothing, so it is no way (a remark of the last review: with such a way the gateway's own judge would have ended the program).
#[must_use]
pub fn derive_chain<R: Ord>(
    leaf: RealmId,
    catalog: &Catalog,
    rank: &dyn Fn(RealmId, &[ChainHop]) -> R,
) -> Chain {
    crate::tally::made("a chain");
    let Some(window) = catalog.own_of(leaf) else {
        return Chain::default();
    };
    let own = ChainHop {
        window,
        author: leaf,
    };
    let mut above = way_up(leaf, catalog, rank, &mut vec![leaf]);
    above.hops.insert(0, own);
    above
}

/// The way up from `child` that `rank` puts highest. `below` are the realms that the way came through, `child` the last.
fn way_up<R: Ord>(
    child: RealmId,
    catalog: &Catalog,
    rank: &dyn Fn(RealmId, &[ChainHop]) -> R,
    below: &mut Vec<RealmId>,
) -> Chain {
    let hops = catalog.hops.get(&child).into_iter().flatten();
    let ways = hops.map(|hop| {
        if below.contains(&hop.author) {
            return Chain {
                hops: Vec::new(),
                cycled: true,
            };
        }
        below.push(hop.author);
        let mut way = way_up(hop.author, catalog, rank, below);
        below.pop();
        way.hops.insert(0, *hop);
        way
    });
    let ways: Vec<Chain> = ways.collect();
    let cycled = ways.iter().any(|way| way.cycled);
    let shown = ways.into_iter().filter(|way| !way.hops.is_empty());
    let mut ways: Vec<Chain> = shown.collect();
    // (One way is the only one: nothing is judged in the steady state.)
    if ways.len() > 1 {
        ways.sort_by_key(|way| rank(child, &way.hops));
    }
    let hops = ways.pop().unwrap_or_default().hops;
    Chain { hops, cycled }
}

/// ★ HOW MANY WINDOWS OF A CHAIN, leaf first, MAKE THE PICTURE, AND ITS TICK (§2.6.3/§2.6.4; ★ rule 16 since F8-16a): each
/// window that is a part of a picture beside the player's own realm ([`View::stands_off`]), up to the first one that
/// is none, and the tick of [`meeting_tick`]. A window that is late is a part of it, and its last word goes on.
#[must_use]
pub fn fresh_prefix(
    levels: &[View<'_>],
    spoken: &Spoken,
    tuning: &WindowTuning,
) -> (usize, Option<UniverseTick>) {
    let Some(own) = levels.first().copied() else {
        return (0, None);
    };
    let parts = levels.iter();
    let parts = parts.take_while(|window| window.stands_off(own, spoken, tuning).is_some());
    let prefix = parts.count();
    (prefix, meeting_tick(&levels[..prefix], None, tuning))
}

/// ★ THE TICK OF A PICTURE that the windows of `levels`, the player's own realm first, make together (F8-16a, ruling PH83;
/// the step 1 plan's §3.124 item 3b, rules 12 and 16): of the ticks that the player's own realm said, up to
/// [`WindowTuning::late_ticks`] behind its newest one, the one that the words of the others stand nearest to, and of two the
/// newer one. So it is the newest tick that each of them heard. The last word of one that is later than that goes on to it
/// ([`View::level_for`]).
///
/// With a `limit`, the tick at which a new picture MEETS the old one: the same, as if the player's own realm had said
/// nothing after the limit; where that realm's window opened after it, the first tick behind it that the others' words stand
/// nearest to. None where a window holds no level.
///
/// So one computer that is late never holds the picture, and no word of the picture comes to the client too late. Before,
/// the picture stood at the newest tick that all of them had heard, for up to a second, and then it jumped.
///
/// ★ A COMPUTER THAT IS SILENT HAS NO VOICE HERE: its last word is older than each of these ticks, so it stands equally far
/// from all of them. (Before, it pulled the picture to the oldest one for as long as it was silent.)
///
/// **Example.** A pilot's hull says tick 1 009 and System 7 tick 1 008, and the galaxy's computer hangs since tick 1 000. The
/// picture is of tick 1 008, with the galaxy's word of tick 1 000 gone on by eight ticks.
///
/// **Example.** A player's first row in the hull is of tick 1 007, and the windows of the hull and of the star system round
/// it share the ticks 1 004 to 1 009. The hull's picture begins at 1 007, which the star system's own picture shows too.
#[must_use]
pub fn meeting_tick(
    levels: &[View<'_>],
    limit: Option<UniverseTick>,
    tuning: &WindowTuning,
) -> Option<UniverseTick> {
    let (own, others) = levels.split_first()?;
    let newest = own.newest()?;
    let until = limit.map_or(newest, |limit| limit.min(newest));
    let soon = UniverseTick(until.0.saturating_sub(tuning.late_ticks));
    // How far the words of the others stand from the tick, all together, then how far the tick stands from the limit. (A word
    // from before these ticks counts from the last one of them, whatever the tick is.)
    let stands = |at: UniverseTick| {
        let words = others.iter().map(|other| other.word_for(at, tuning));
        let off = words.map(|word| {
            word.map(|word| {
                let from = if word < soon { until } else { at };
                word.0.abs_diff(from.0)
            })
        });
        let off = off.sum::<Option<u64>>();
        off.map(|off| (off, until.0.abs_diff(at.0), at))
    };
    let in_time = own.ticks().skip_while(|at| *at > until);
    let in_time = in_time.take_while(|at| *at >= soon);
    let nearest = in_time.filter_map(stands).min();
    let later = own.ticks().take_while(|at| *at > until);
    let nearest = nearest.or_else(|| later.filter_map(stands).min());
    nearest.map(|(.., at)| at)
}

/// One composed row: a realm's pose re-expressed in the ORIGIN frame at the fold's tick.
#[derive(Clone, Debug, PartialEq)]
pub struct ComposedRow {
    pub realm: RealmId,
    /// The row's HEAD — the realm's own frame (carried through from the authored row).
    pub frame: FrameRef,
    /// The TAIL — the origin frame; stamp explicit per row (§2.4 `SceneRow.pose`).
    pub pose: StampedPose,
    /// Which chain level authored this row (leaf = 0): the eye goes up to it ([`Composed::eye_in`]).
    pub stratum: usize,
    /// The HIERARCHY PARENT, carried explicitly from the fold that knows it (look_horizon.md
    /// §3.5 C1 — G-PARENT-TRUE): a child row's parent is its stratum's author; a chain BODY
    /// row's is one level up (`None` at the root); a RELAYED interior row's is the relayed
    /// child that authored it — which the retired chain-index derivation (`scene_parent`) got
    /// wrong, shipping the GRANDparent on every relayed row.
    pub parent: Option<RealmId>,
    /// ★ The tick of the word that the row stands by (F8-16a): an older one than the picture's where the computer that said
    /// it is silent since, or names the realm no more. The realm's look ages by it ([`crate::scene::LookShelf`]).
    pub said: UniverseTick,
}

/// One fold's outcome: the composed rows plus every counted refusal the failure-mode table
/// (§2.6.6) names on the compose path. All counters are returned, never globally accumulated —
/// the CALLER owns the stats surface (guard 3: no handle out of the composer).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Composed {
    pub at: UniverseTick,
    /// Each composed realm once, in the order of the realms.
    pub rows: Vec<ComposedRow>,
    /// ★ Each realm beside the way up in which somebody stands, once, in the order of the realms ([`Composed::has_somebody_in`]).
    pub holders: Vec<RealmId>,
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
    /// arm, which is why the D-WINDOW-6(2) question was unanswerable): a relayed child whose ring holds NO level
    /// at-or-before the fold's tick (only future stamps) — the oldest one stood in, moved back ([`WindowIngest::relay_level_at`]; before F8-15e the child's inside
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
    /// C5: a member child whose relay resolved but whom NO level of the picture places at the fold's tick, by no row and by no
    /// last word (a roster race) — dropped, counted, healed by the author's next level. (★ F8-16c, rule C-6: before, one that the
    /// relaying window's own level did not name was dropped, also where another level had it.)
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
    /// ★ How many windows had no level of this tick, so that their last one went on (F8-16a, rule 16), and the most ticks
    /// that one of them went on.
    pub levels_gone_on: u64,
    pub gone_on_ticks: u64,
    /// ★ The rows of children that left one computer's words and are in no other one's yet (F8-16a, rule 17).
    pub rows_kept: u64,
    /// The fresh chain's frames, `[0]` the origin's, one per folded hop (owner ruling 2026-09-02
    /// R1): what [`place_sky_anchor`] lifts the origin's zero through.
    pub chain_frames: Vec<FrameRef>,
    /// The fresh chain's per-hop books, `[k]` anchored at `chain_frames[k + 1]` and stating where
    /// `chain_frames[k]` sits in it — the authored placements, as the hops carried them.
    pub chain_books: Vec<PlacementBook>,
    /// ★ The origin's own centre in each of these frames, with its motion there ([`Composed::eye_in`], F8-16a).
    pub chain_eyes: Vec<StampedPose>,
    /// ★ The tick of the word that each level of the chain is made of (F8-16a, rule 16), `[0]` the origin's.
    pub chain_said: Vec<UniverseTick>,
    /// ★ THE SKY ANCHOR: the origin's own zero lifted into the sky's frame (the galaxy's), or
    /// `None` while the fresh chain does not reach that frame. Set by [`place_sky_anchor`].
    pub sky_anchor: Option<StampedPose>,
}

/// `pose` one level of a chain up, from the frame `below` into the frame that `book` is of. A pose in another frame stays as
/// it is: a far row stands in the sky's.
fn lifted(
    pose: &StampedPose,
    below: FrameRef,
    (book, frame): (&PlacementBook, FrameRef),
) -> StampedPose {
    if pose.frame != below {
        return *pose;
    }
    vd_core::frame::transfer_frame_for_picture(pose, frame, book)
        .expect("a lift through the fold's own books, at the fold's own tick, only coarsens")
}

impl Composed {
    /// ★ THE EYE IN A DRAWN REALM'S OWN FRAME (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3c):
    /// where the centre of the player's realm stands there, in metres from that realm's centre, and how it moves, in metres a
    /// second. For a realm that is round the player, the chain's own books say both. For another one, its row goes back up
    /// the chain to the realm that places it, and there the two are compared. None for a realm that this fold does not hold.
    ///
    /// ★ A TURN IS NO WAY. A row in the frame of a hull that turns also moves by the turn, by as much as it is far away.
    /// Before, the ground's views read the eye's speed off that row.
    ///
    /// **Example.** A pilot hovers 2 km over the home planet and turns the hull by 50° a second. The planet's centre, 6 400 km
    /// off, goes round the hull at 5 600 km/s in the hull's axes, and the eye stands still over the ground. Before, the
    /// gateway asked the planet's computer for the ground some thousand kilometres ahead, each half second in another
    /// direction, and the ground under the hull came late or never.
    #[must_use]
    pub fn eye_in(&self, realm: RealmId) -> Option<(DVec3, DVec3)> {
        let round = self
            .chain_frames
            .iter()
            .position(|frame| frame.realm() == realm);
        if let Some(k) = round {
            let eye = self.chain_eyes[k];
            let at = eye.pos.delta_m(LatticePos::ORIGIN, eye.frame.tier());
            return Some((at, eye.vel));
        }
        let row = composed_in(&self.rows, realm)?;
        let up = self.chain_frames.windows(2).zip(&self.chain_books);
        let up = up.take(row.stratum);
        let placed = up.fold(row.pose, |pose, (frames, book)| {
            lifted(&pose, frames[0], (book, frames[1]))
        });
        let eye = self.chain_eyes.get(row.stratum)?;
        let apart = eye.pos.delta_m(placed.pos, placed.frame.tier());
        let own = placed.orient.inverse();
        Some((own * apart, own * (eye.vel - placed.vel)))
    }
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
/// `transfer_frame`: the gateway inverts nothing and subtracts nothing. ★ It knows no law of motion either (F8-16a, rule
/// 16): where the newest word of a computer is of another tick than `t`, each of its things goes on by the speed and the
/// turn that this computer said. A row that then still speaks at another tick is REFUSED by `InstantMismatch` (counted,
/// dropped, never blended).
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
    tests::both_ways(ingests, |views| {
        compose_in(
            origin,
            origin_frame,
            t,
            authors,
            &tests::rosters(levels, ingests),
            prefix,
            views,
            None,
            tests::nothing_beyond(&Spoken::default()),
            &tests::tuning(),
        )
    })
}

/// ★ A FOLD WHILE IT IS MADE ([`compose_in`]): the picture so far, and the way down to the player's own frame.
struct Folding<'a> {
    out: Composed,
    /// Each composed realm once, by its name. Where more than one word is about a realm, the row of the first one, until the realm settles
    /// ([`Folding::settles`]).
    rows: BTreeMap<RealmId, ComposedRow>,
    t: UniverseTick,
    origin: RealmId,
    /// The frame of each level of the chain, the origin's first, and the book of each hop from one of them to the next.
    frames: Vec<FrameRef>,
    books: Vec<PlacementBook>,
    sky_frame: Option<FrameRef>,
    /// The chain's authors, the origin first, and the window on each of them. (No window in the pure-fold units.)
    authors: &'a [RealmId],
    windows: &'a [View<'a>],
    beyond: Beyond<'a>,
    tuning: &'a WindowTuning,
    /// The tick of the word that each level of the chain is made of, the origin's first.
    said: Vec<UniverseTick>,
    /// ★ The rows that other computers' words make of a realm that has a row already (rule 16), and the last words of each realm that left a
    /// computer's words (rule 17). Both are empty but for some ticks where a realm crosses.
    others: BTreeMap<RealmId, Vec<ComposedRow>>,
    gone: BTreeMap<RealmId, Vec<LastWord>>,
    /// ★ What the picture reads of each inside that somebody stands in, or left a moment ago (rule C-6).
    insides: BTreeMap<RealmId, Ring<'a>>,
    /// ★ The realms about which the picture asks who left (stage S6, rule (q); [`Whom`]), in their order: each one with a row, each one that stands in an inside that the picture reads, and each
    /// one that a picture before had. None where no pictures before are named.
    whom: Option<Vec<RealmId>>,
    /// ★ How each realm that settled turns in the one round it, in the origin's axes: the level that names it does not tell that where one word
    /// alone names it, or where it goes on by its last word (rules 16 and 17).
    turned: BTreeMap<RealmId, DVec3>,
}

/// The word of a thing by which a picture has it, with those beside it ([`Beside::spin_of`]).
type ItsWord<'a> = (&'a RealmSnap, Beside<'a>);

/// ★ HOW A THING TURNS BY THE WORDS OF ONE COMPUTER (F8-16a, rule 16): its turn, and how it faces in the picture's tick by these
/// words, both in the axes of that computer's realm.
#[derive(Clone, Copy, Debug)]
struct Turning {
    facing: DQuat,
    spin: DVec3,
}

impl Turning {
    /// Of a thing that stands still.
    const NONE: Turning = Turning {
        facing: DQuat::IDENTITY,
        spin: DVec3::ZERO,
    };

    /// The turn in the axes of the origin's frame, where the same thing stands at `stood` by these words: the way down into that
    /// frame turned their axes with the facing.
    fn under(self, stood: &StampedPose) -> DVec3 {
        stood.orient * self.facing.inverse() * self.spin
    }
}

/// What the computer that says a row of the picture knows of its realm.
#[derive(Clone, Copy, Debug)]
struct Known {
    /// The tick of its word.
    said: UniverseTick,
    /// How the realm turns by its words. None where that word ALONE names the realm: a row states no turn.
    turning: Option<Turning>,
}

/// The last word of a thing that left a computer's words, in the tick of the picture.
struct LastWord {
    by: Known,
    /// The tick of the first level that names it no more ([`Leaver::out`]).
    out: UniverseTick,
    /// For how many ticks the computer's words name it no more: those of them in which the player's own realm spoke, or in which that computer
    /// did, whichever are more.
    lacked: u64,
    /// The thing's own frame, and where it is in the frame of the level `stratum` of the chain.
    frame: FrameRef,
    pose: StampedPose,
    stratum: usize,
    /// The realm whose computer said it.
    parent: RealmId,
}

impl<'a> Folding<'a> {
    /// ★ ONE ROW OF THE LEVEL `k` IN THE ORIGIN'S FRAME, by the way down that the fold made. A row that cannot come down is
    /// counted by its class, and is no part of the picture.
    ///
    /// ★ THE FAR ROW: too far to turn exactly, and stated in the sky's own frame — it rides as stated, and the client places
    /// it from the sky anchor like a star. Example: a neighbouring star system two light-years out, seen from a hull turned
    /// thirty degrees off; its dot is exact in the galaxy's step, and the turn happens where the star field's already does.
    ///
    /// ★ THE FAR ROW IN ANY OTHER FRAME (the star system's physics, ruling B136): turned through f64 for the picture alone
    /// (`transfer_frame_for_picture`, about a millimetre at 30 AU) — a turning planet's picture keeps its star system's outer
    /// planets, which the exact crossing refuses past 29.4 AU.
    fn comes_down(&mut self, pose: &StampedPose, k: usize) -> Option<StampedPose> {
        let (frames, books) = (self.frames.as_slice(), self.books.as_slice());
        let exact = map_down(pose, frames, books, k);
        let is_far = matches!(exact, Err(FrameError::RotationBeyondExactReach));
        let placed = match exact {
            Err(_) if is_far & (Some(frames[k]) == self.sky_frame) => Ok(*pose),
            Err(_) if is_far => map_down_for_picture(pose, frames, books, k),
            exact => exact,
        };
        self.out.far_rows += u64::from(is_far & placed.is_ok());
        placed.map_err(|e| count_refusal(&mut self.out, e)).ok()
    }

    /// `pose` in the frame of the level `k`: up through `hop` where it stands in the frame of a relayed child, exact at the
    /// author's step. A refusal is counted by its class.
    fn lifted(
        &mut self,
        pose: StampedPose,
        k: usize,
        hop: Option<&PlacementBook>,
    ) -> Option<StampedPose> {
        let lifted = hop.map_or(Ok(pose), |hop| transfer_frame(&pose, self.frames[k], hop));
        lifted.map_err(|e| count_refusal(&mut self.out, e)).ok()
    }

    /// In how many of the ticks behind the tick `since`, up to the picture's one, the computer of the level `k` of the chain spoke. The level
    /// 0 is the player's own realm.
    fn passed_since(&self, since: UniverseTick, k: usize) -> u64 {
        let window = self.windows.get(k);
        let spoken = self.beyond.spoken;
        let silent = window.map_or(0, |window| window.silent_ticks(since, self.t, spoken));
        self.t.0.saturating_sub(since.0).saturating_sub(silent)
    }

    /// What the computer that says `row` knows of its realm in the picture's tick: by the words that the picture reads of the inside in which
    /// the realm stands ([`Folding::insides`], rule C-6), or by its level of the chain ([`View::says_of`]).
    fn known(&self, row: &ComposedRow) -> Known {
        crate::tally::made("a look for what a computer knows of a realm");
        let inside = row.parent.and_then(|parent| self.insides.get(&parent));
        let by_level = || {
            let above = self.windows.get(row.stratum + 1);
            let relayed = above.and_then(|above| above.inside_of(self.authors[row.stratum]));
            let window = self.windows.get(row.stratum);
            window.map_or((self.t, None), |window| {
                window.says_of(row.realm, self.t, relayed, self.tuning)
            })
        };
        let (said, word) = inside.map_or_else(by_level, |ring| ring.says_of(row.realm));
        // (One that stands still is in no level, and it does not turn.)
        let turning = word.map_or(Some(Turning::NONE), |word| self.turning(word));
        Known { said, turning }
    }

    /// How a thing turns by its word and those beside it, where they tell it.
    fn turning(&self, (word, beside): ItsWord<'_>) -> Option<Turning> {
        let spin = self.spin_of(word, beside);
        spin.map(|spin| Turning {
            facing: self
                .carried(word, Some(spin), word.pose.universe_tick)
                .orient,
            spin,
        })
    }

    /// How a thing turns by its word `word` and those `beside` it ([`Beside::spin_of`]).
    fn spin_of(&self, word: &RealmSnap, beside: Beside<'_>) -> Option<DVec3> {
        beside.spin_of(word, self.tuning.hold_ttl_ticks, self.tuning.tick_hz)
    }

    /// ★ HOW THE REALM OF `row` TURNS IN THE ONE ROUND IT where the word that speaks for it STANDS ALONE (F8-16a, rule 16; FOUND by M30): a row
    /// states no turn, so the other words about it tell it: `told`, those that name it, and `left`, its last words. Of the ones that tell a turn
    /// the nearest to the picture's tick does (F8-16c). In the origin's axes. None where nobody's words tell it.
    ///
    /// ★ The lone word says how the thing FACES, and the other ones say its turn alone (FOUND by a wide run of the stories).
    /// **Example.** The orchestrator is out for a moment, and a ship that rolls flies out of System 8 behind it. System 8's last
    /// word is from before the outage. System 7's first word says how the ship stands, and it rolls on from there. Before, it took
    /// the facing that System 8's word would have now, and stood askew by the time that System 8 paused.
    ///
    /// ★ A LAST WORD CAN STAND ALONE TOO (F8-16c, ruling PH83; the step 1 plan's §3.126; FOUND by a wide run of the stories). **Example.** A
    /// ship that rolls cuts the corner of a star system, whose computer names it once. The galaxy's older words tell how it rolls, until the
    /// galaxy's computer names it again. Before, it stopped its roll for that time.
    ///
    /// ★ A LIMIT: a last word that is older than a silence can be is no word ([`Folding::hears_the_last`]), and then nobody tells the turn. So
    /// behind two seconds in which a computer said nothing, a ship that its first word alone names stands as that word says until the next one.
    /// So does one that is named once before a longer silence and once behind it ([`Beside::spin_of`]). (A row that states its own turn would
    /// end that: registered, (ssssssssssss).)
    ///
    /// ★ A TURN GOES OVER AN EDGE IN AXES THAT DO NOT TURN (F8-16c, ruling PH83; the step 1 plan's §3.126; FOUND by a story with a
    /// shuttle that docks). Each computer says how a thing turns in its own realm, and that realm can turn itself. So the turn of the
    /// old realm comes in, and the turn of the new one goes out. **Example.** A carrier rolls slowly, and a shuttle that rolls with
    /// it lands in its hangar, where it lies still. Before, it rolled on in the hangar as it had rolled under the sky, for each tick
    /// that the carrier's computer was late.
    fn told_turn(
        &self,
        row: &ComposedRow,
        told: &[(Known, ComposedRow)],
        left: &[LastWord],
    ) -> Option<DVec3> {
        let told = told.iter().map(|(by, row)| (by, row.parent, &row.pose, 0));
        let left = left.iter();
        let left = left.map(|word| (&word.by, Some(word.parent), &word.pose, word.stratum));
        let tells = told.chain(left).filter(|(by, ..)| by.turning.is_some());
        let nearest = tells.min_by_key(|(by, ..)| by.said.0.abs_diff(self.t.0));
        nearest.and_then(|(by, from, pose, k)| {
            // (A row that rides in the sky's own frame is past 29 AU, and nobody sees there how a thing is turned.)
            let stood = map_down(pose, &self.frames, &self.books, k).ok();
            let stood = stood.filter(|stood| stood.frame == row.pose.frame);
            let turning = by.turning.zip(stood);
            let turning = turning.map(|(turning, stood)| turning.under(&stood));
            turning.map(|turning| turning + self.turns(from) - self.turns(row.parent))
        })
    }

    /// ★ HOW `realm` TURNS BESIDE THE HIGHEST REALM OF THE PICTURE, in the origin's axes: its own turn, and the turn of each realm
    /// round it up to there. So the difference of two of these is the turn of one realm as the other one sees it.
    fn turns(&self, realm: Option<RealmId>) -> DVec3 {
        let own = |realm: &RealmId| self.authors.contains(realm);
        let (mut turns, mut round) = (DVec3::ZERO, realm);
        // (A way up has no more realms than the picture.)
        for _ in 0..self.rows.len() {
            let row = round.filter(|realm| !own(realm));
            let Some(row) = row.and_then(|realm| self.rows.get(&realm)) else {
                break;
            };
            turns += self.turn_in_its_realm(row);
            round = row.parent;
        }
        turns + self.chain_turns(round)
    }

    /// How the realm of `row`, which is none of the chain, turns in the one round it, in the origin's axes. None is nought.
    fn turn_in_its_realm(&self, row: &ComposedRow) -> DVec3 {
        let settled = self.turned.get(&row.realm).copied();
        settled.unwrap_or_else(|| {
            let turning = self.known(row).turning.unwrap_or(Turning::NONE);
            turning.under(&row.pose)
        })
    }

    /// How the realm `own` of the chain turns beside the chain's highest one: the turn that each parent states with the way up, from
    /// there on. Nought for a realm that is none of the chain.
    fn chain_turns(&self, own: Option<RealmId>) -> DVec3 {
        let at = self.authors.iter().position(|author| Some(*author) == own);
        let at = at.unwrap_or(self.books.len());
        let (mut turns, mut down) = (DVec3::ZERO, DQuat::IDENTITY);
        for (k, (book, below)) in self.books.iter().zip(&self.frames).enumerate() {
            let hop = book.of(*below).unwrap_or(FramePlacement::identity());
            // The axes of the level above this hop, in the origin's ones.
            down *= hop.orientation.inverse();
            turns += down * hop.angular_velocity * f64::from(u8::from(k >= at));
        }
        turns
    }

    /// ★ The tick up to which a word of the tick `said` goes on: the picture's own one. But over a silence of everybody that is longer than
    /// one hold nothing goes on ([`Folding::carried`]): it goes on to the last tick before that.
    fn goes_to(&self, said: UniverseTick) -> UniverseTick {
        let (spoken, hold) = (self.beyond.spoken, self.tuning.hold_ttl_ticks);
        spoken.stands_since(said, self.t, hold).unwrap_or(self.t)
    }

    /// `row`, by a word of the tick `said`, turned on to the picture's tick.
    fn turned_on(&self, row: &mut ComposedRow, said: UniverseTick, turns: Option<DVec3>) {
        let on_s = secs_between(said, self.goes_to(said), self.tuning.tick_hz);
        let turns = turns.unwrap_or(DVec3::ZERO);
        row.pose.orient = kinematics::turned(row.pose.orient, turns, on_s);
    }

    /// Whether a picture before had `realm`, by no newer word than `word`, its last one (F8-16c, rule 17; [`Last::had`]).
    fn was_there(&self, realm: RealmId, word: &LastWord) -> bool {
        let stay = Stay {
            parent: word.parent,
            said: word.by.said,
            out: word.out,
        };
        self.beyond.last.had(realm, stay, self.t)
    }

    /// ★ WHETHER A THING IS ON ITS WAY to a computer that the picture hears, by the orchestrator's note (rule 17). `word` is its last word. The
    /// newest note has it in another realm, or in the same one since a later crossing.
    ///
    /// **Example.** A shuttle docks into a carrier and takes off again, and the carrier's computer is late, so nobody names it in that time.
    /// System 7's computer said it last, and the note says that it is in System 7 again. It flies on until System 7's computer names it.
    ///
    /// ★ ONE THAT ARRIVED IS ON ITS WAY NO MORE, IN RANGE OR NOT (F8-17b, stage S6, rule (q), ruling PH86; the step 1 plan's §3.128; FOUND by a wide run of the stories
    /// [`Folding::has_arrived`]).
    fn is_on_its_way(&self, realm: RealmId, word: &LastWord) -> bool {
        let went = (self.beyond.went)(realm, self.t);
        let went = went.filter(|went| (went.into != word.parent) | (went.since > word.out));
        went.is_some_and(|went| {
            self.hears_who_is_in(went.into) && !self.has_arrived(went.into, realm, word.by.said)
        })
    }

    /// ★ WHETHER THE COMPUTER OF `into`, where that is a realm of the way up, HAS `realm` BY ITS OWN WORD, one that is newer than the tick `said`. A row of the picture does not say so: a player
    /// who has the thing out of range has none, and the level names it all the same, for the other players of the gateway. (Who is in a ship has no such list. So where `into` is none
    /// of the way up, each thing that its computer names has its row.)
    ///
    /// **Example.** Ann flies in System 7, and a freighter flies out of System 8 into System 7, far away from Ann. Bob flies beside the freighter, so System 7's levels name it. It is out of
    /// Ann's picture. A second later Cid steps out of the freighter. Before, the freighter was in Ann's picture from then on, for one second, and it flew on there by System 8's last word.
    fn has_arrived(&self, into: RealmId, realm: RealmId, said: UniverseTick) -> bool {
        let mut own = self.authors.iter().zip(self.fresh_windows());
        let own = own.find(|(author, _)| **author == into);
        own.is_some_and(|(_, own)| own.has_since(realm, said, self.t, self.tuning))
    }

    /// ★ WHETHER THE PICTURE HEARS WHO IS IN `realm` NOW (rule 17): it is a realm of the way up; or it stands in one of them, and a window of the
    /// way shows who is in it ([`View::shows_who_is_in`]). Nobody tells who is in a ship in another realm.
    ///
    /// Where the realm stands says the newer one of its row and the orchestrator's note. The note of a crossing comes some ticks before
    /// the first level that names the realm on the other side, and until then the row is the last word of the computer that it left.
    /// **Example.** A shuttle docks into a carrier beside the player, and in the next tick the carrier flies into System 9. The shuttle is out
    /// from the fourth tick on, until a computer that the picture hears names it. Before, it flew on alone for one second and a half (FOUND by an
    /// outside reader).
    ///
    /// ★ It does not ask whether a window relays the inside of that realm yet (F8-16c; FOUND by a story on a calm line). **Example.** A carrier
    /// flies out of System 9 beside a player, and a shuttle docks into it a moment later. The carrier's computer tells the galaxy who is in the
    /// hangar some ticks behind the crossing. The shuttle flies on until then. Before, it was out for these ticks.
    fn hears_who_is_in(&self, realm: RealmId) -> bool {
        let round = self.rows.get(&realm).and_then(|row| {
            let went = (self.beyond.went)(realm, self.t);
            let newer = went.filter(|went| went.since > row.said);
            newer.map(|went| went.into).or(row.parent)
        });
        let mut own = self.fresh_windows().iter().zip(&self.said);
        let is_shown = own.any(|(window, level)| self.is_shown_by(window, *level, realm));
        let is_round_it = round.is_some_and(|round| self.is_of_the_way_up(round));
        self.is_of_the_way_up(realm) | (is_shown & is_round_it)
    }

    /// ★ WHO IS IN A REALM IS ASKED OF THE REALMS THAT THE PICTURE HAS A WORD OF (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q)): of each one that has a row, of each
    /// one that left a computer's words a moment ago and that the pictures before had, and of each one that these lookers' lists name; and then of whoever stands in one of them. The inside of
    /// any other realm has no place in the picture. So no picture makes a step for a ship that other players of the gateway see alone ([`Folding::places_no_other_inside`]).
    ///
    /// Gives what the picture reads of each inside, with the realm's row in the level of the window that relays it; and the realms that were asked. (Whoever left an inside and is none of `whom`
    /// has no place in the picture either, but where another inside names it.)
    ///
    /// **Example.** A thousand pilots fly in System 7 in wings of twenty, all at one gateway, and each ship's computer says who is aboard. The picture of one pilot asks for the insides of the
    /// twenty ships of the wing. Before, it asked for all thousand, and so did the picture of each other pilot.
    fn who_is_in_them(
        &self,
        rosters: &[Roster<'_>],
        whom: Whom<'_>,
    ) -> (Vec<(Option<RealmSnap>, Ring<'a>)>, BTreeSet<RealmId>) {
        let was_there = |(realm, words): (&RealmId, &Vec<LastWord>)| {
            let mut words = words.iter();
            let was_there = words.any(|word| self.was_there(*realm, word));
            was_there.then_some(*realm)
        };
        let left = self.gone.iter().filter_map(was_there);
        let listed = self.fresh_windows().iter().flat_map(|own| own.in_range());
        let named = self.rows.keys().copied().chain(left).chain(listed);
        let (mut asks, mut asked) = (named.collect::<BTreeSet<RealmId>>(), BTreeSet::new());
        let mut rings = Vec::new();
        while !asks.is_empty() {
            let read = self.insides_of(&asks, rosters);
            asked.append(&mut asks);
            let within = read.iter().flat_map(|(_, ring)| ring.names(whom));
            asks = within.filter(|realm| !asked.contains(realm)).collect();
            rings.extend(read);
        }
        (rings, asked)
    }

    /// What the windows of the way relay of the insides of `asks`: of each window those that it shows ([`View::shows_who_is_in`]). (The inside of a realm of the way rides that realm's own window. What
    /// stands in a realm out of range is tracked nowhere: lawful, uncounted.)
    ///
    /// ★ OF AN INSIDE THAT ONE WINDOW SHOWS THE WORDS OF ALL WINDOWS ARE READ (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6, F46; FOUND by two random stories). They are the words of ONE
    /// author, the realm's own computer, so the nearest of them speaks ([`Ring::joined`]). Only a realm that changed its computer a moment ago has words in more than one window.
    ///
    /// **Example.** A carrier flies out of the galaxy into System 7, whose computer tells that a shuttle ended in the hangar. A moment later the
    /// carrier is out of the player's range there. The galaxy's window shows the hangar still, for as long as a look lives. The shuttle is not in
    /// it. Before, it was there again, by the galaxy's word from before the crossing.
    fn insides_of(
        &self,
        asks: &BTreeSet<RealmId>,
        rosters: &[Roster<'_>],
    ) -> Vec<(Option<RealmSnap>, Ring<'a>)> {
        let (mut shown, mut hidden) = (Vec::new(), Vec::new());
        for (k, (own, level)) in self.fresh_windows().iter().zip(&self.said).enumerate() {
            let said = (*level).max(self.t);
            let theirs = asks.iter().filter(|realm| !self.authors.contains(realm));
            for inside in theirs.filter_map(|realm| own.relayed_of(*realm, said)) {
                let held = if self.is_shown_by(own, *level, inside.child) {
                    &mut shown
                } else {
                    &mut hidden
                };
                held.push((k, inside));
            }
        }
        let all = shown.iter().filter(|_| !hidden.is_empty());
        let all: BTreeSet<RealmId> = all.map(|(_, inside)| inside.child).collect();
        let hidden = hidden.into_iter();
        let hidden = hidden.filter(|(_, inside)| all.contains(&inside.child));
        let read = shown.iter().copied().chain(hidden);
        let read = read.map(|(k, inside)| {
            let off = self.said[k].0.abs_diff(self.t.0);
            Ring::read(k, inside, &rosters[k], off)
        });
        read.collect()
    }

    /// ★ Whether no realm of the picture has an inside that a window shows and that nobody asked for, where `asked` were ([`Folding::who_is_in_them`]): what each debug build checks.
    fn places_no_other_inside(&self, asked: &BTreeSet<RealmId>) -> bool {
        let is_other = |realm: &RealmId| {
            self.rows.contains_key(realm) & !asked.contains(realm) & !self.authors.contains(realm)
        };
        let own = self.fresh_windows().iter().zip(&self.said);
        let mut others = own.flat_map(|(own, level)| {
            let theirs = own.relayed_children().filter(is_other);
            theirs.filter(|realm| self.is_shown_by(own, *level, *realm))
        });
        others.next().is_none()
    }

    /// Whether the window `own` of the way, for which the level of the tick `level` speaks, shows who is in `realm`.
    fn is_shown_by(&self, own: &View<'_>, level: UniverseTick, realm: RealmId) -> bool {
        let of = AsOf { at: self.t, level };
        own.shows_who_is_in(realm, of, self.beyond.last, self.tuning)
    }

    /// The windows of the levels that the picture has. (None in the pure-fold units.)
    fn fresh_windows(&self) -> &'a [View<'a>] {
        let fresh = self.out.fresh_levels.min(self.windows.len());
        &self.windows[..fresh]
    }

    /// Whether `realm` is one of the way up that the picture has: the player's own one, or one round it.
    fn is_of_the_way_up(&self, realm: RealmId) -> bool {
        let mut own = self.authors.iter().take(self.out.fresh_levels);
        own.any(|own| *own == realm)
    }

    /// ★ `new` IS A WORD THAT NAMES ITS REALM, AND EACH REALM HAS ONE ROW. Where the picture has one already:
    /// - The same parent says both: an author of the chain, as its own hop and as its parent's child. That is one statement, made
    ///   twice, and the realm stands as the hop has it. It is so in each picture for each author but the last one, and its own window tells
    ///   no turn of it, so nothing is looked up here. (The inside of a realm is read once, whoever relays it: [`Ring`].) ★ The two are the same
    ///   but where that parent's computer is late (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16, F35; FOUND by the stories): a hop says
    ///   how its child turns, and one row alone does not. **Example.** A carrier that rolls flies into the next realm. Whoever sits in a
    ///   shuttle in its hangar stays level with it. Before, the hangar jumped by one degree and a half.
    /// - Another computer says it: then both words wait until each word about the realm is here ([`Folding::settles`]).
    fn takes(&mut self, new: ComposedRow) {
        match self.rows.entry(new.realm) {
            Entry::Vacant(place) => {
                place.insert(new);
            }
            Entry::Occupied(mut held) if held.get().parent == new.parent => {
                let by_the_hop = held.get().pose;
                measure_agreement(&mut self.out, &by_the_hop, &new.pose);
                held.insert(ComposedRow {
                    pose: by_the_hop,
                    ..new
                });
            }
            Entry::Occupied(_) => self.others.entry(new.realm).or_default().push(new),
        }
    }

    /// ★ `row`, a word of the tick `said`, in the picture's tick: gone on or back to it ([`gone_on`]).
    ///
    /// A moon in orbit that is relayed one tick behind the picture would draw its speed times that tick behind its true place
    /// if it were only stamped anew (2026-09-05, item 3). A row at rest is the same row. ★ It turns on too (F8-16a, rule 16):
    /// a ship that turns inside System 7 is seen from the galaxy one tick behind.
    ///
    /// ★ NOTHING GOES ON OVER A SILENCE OF EVERYBODY that is longer than one hold ([`Spoken`]). Nothing that paused
    /// catches up the time (F8-3), so the thing stands where it was in the last tick before the silence, until its own computer speaks
    /// again. **Example.** The orchestrator is out for five seconds. A pilot's hull and System 7 go on first, and the third planet's
    /// computer half a second later. For that time a ship over the planet stands where it stood before, and then it flies on
    /// from there.
    ///
    /// ★ The word goes on to that tick first (F8-16c, ruling PH83; the step 1 plan's §3.126; FOUND by a wide run of the stories): the ticks
    /// before the silence did pass. **Example.** The third planet's computer was four ticks late when the orchestrator went out. Before,
    /// a ship that flies over the planet at 1 km/s jumped back by 80 m (at 50 ticks a second) when the others spoke again.
    ///
    /// A row stamped OFF its own level keeps its stamp, and the shear law refuses it.
    fn carried(&self, row: &RealmSnap, spin: Option<DVec3>, said: UniverseTick) -> StampedPose {
        if row.pose.universe_tick != said {
            return row.pose;
        }
        let until = self.goes_to(said);
        let gone = gone_on(row, spin, until, self.tuning.tick_hz).pose;
        let vel = if until == self.t {
            gone.vel
        } else {
            DVec3::ZERO
        };
        StampedPose {
            universe_tick: self.t,
            vel,
            ..gone
        }
    }

    /// ★ WHERE THE PICTURE HAS `realm` (F8-16c, rule C-6): the level by which it stands there, and its row in that level's own frame.
    /// It is the picture's own row, so it also has the turn that another computer's words tell, and of a realm that nobody names
    /// yet the place by its last word (rules 16 and 17).
    fn place_of(&self, realm: RealmId) -> Option<(usize, RealmSnap)> {
        self.rows.get(&realm).map(|row| {
            let up = self.frames.windows(2).zip(&self.books);
            let up = up.take(row.stratum);
            let pose = up.fold(row.pose, |pose, (frames, book)| {
                lifted(&pose, frames[0], (book, frames[1]))
            });
            let frame = row.frame;
            (row.stratum, RealmSnap { realm, frame, pose })
        })
    }

    /// ★ A REALM FINDS ITS PLACE FIRST, AND THEN WHAT STANDS IN IT IS PLACED (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// FOUND by the stories of a shuttle that docks and takes off). The levels alone do not say where some realms are: a realm that left
    /// a computer's words, and one of which a late level tells. `waits` are the insides of such realms. They come one by one, each realm
    /// behind those whose words name it, or named it last. So all words about a realm are read when its turn comes, and its inside stands
    /// where the picture has the realm in the end. Each other realm that more than one word is about settles behind them.
    ///
    /// **Example.** A shuttle docks into a carrier, and a moment later the carrier flies out of System 7. For some ticks nobody names
    /// the carrier, and it goes on by its last word. Then its hangar has its place, and the shuttle stands in it by the hangar's word.
    /// Before, the shuttle's own last word from before the docking was read first, and it hung in the sky beside the carrier.
    fn finds_the_places(&mut self, mut waits: BTreeMap<RealmId, Ring<'a>>) {
        let whom = Whom::of(self.whom.as_deref());
        let named = waits
            .iter()
            .flat_map(|(holder, ring)| ring.names(whom).map(move |named| (*holder, named)));
        let named = named.filter(|(_, named)| waits.contains_key(named));
        let named: Vec<(RealmId, RealmId)> = named.collect();
        let order = in_their_order(waits.keys().copied().collect(), &named);
        let rings = order.iter().filter_map(|realm| waits.remove_entry(realm));
        for (realm, ring) in rings {
            self.settles(realm);
            match self.place_of(realm) {
                Some((k, row)) => self.takes_inside(k, &row, ring),
                None => {
                    let is_in_range = self.windows[ring.by].has_in_range(realm);
                    self.out.relay_unrostered += u64::from(is_in_range);
                }
            }
        }
        while let Some(realm) = self.others.keys().chain(self.gone.keys()).next().copied() {
            self.settles(realm);
        }
    }

    /// ★ THE INSIDE OF A CHILD OF THE LEVEL `k`: the child's own words, as a computer of the chain relays them, and who left
    /// them. `placement` is the child's row in the level, exact for the picture's tick whatever the inside's tick is (§3.7).
    ///
    /// ★ THE INSIDE OF A REALM STANDS IN THAT REALM WHERE THE PICTURE HAS IT, BY THE NEAREST WORDS OF IT THAT ANYBODY RELAYS (F8-16c,
    /// ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a condition of the fold that no gate held). A ship that crosses
    /// has another computer round it from one tick to the next. That one relays what is in the ship some ticks later, when the ship's
    /// own computer heard where it is now. Until then the words that the old one relayed speak, and the ship's place is the new one.
    /// They live as long as a look does ([`WindowIngest::prune_stale`]).
    ///
    /// **Example.** A carrier with a shuttle in its open hangar flies out of System 7. A player beside the edge sees the shuttle go
    /// with it. Before, the shuttle vanished for a fifth of a second and came back. And where the galaxy's computer hung while the
    /// carrier came in, its old word went on: the shuttle stood where the carrier would have been by now.
    ///
    /// ★ An inside that nobody relays any more is no word of a late computer, so the gauges of a late relay do not read it
    /// ([`Ring::named_off`]). ★ AND ITS WORD IS A LAST WORD ABOUT EACH THING THAT THE ORCHESTRATOR'S NOTE HAS ELSEWHERE SINCE (F8-16c, ruling
    /// PH83; the step 1 plan's §3.126, rule C-6; FOUND by an outside reader): no next word of it will say who left. It lives for so many LEVELS of
    /// its window, and what the other words know of who left lives for so many TICKS ([`Words::forget`]). So it can outlive them. **Example.**
    /// A carrier with a shuttle in its hangar is in a far star system. The shuttle takes off there and lands on a planet, and the galaxy's
    /// computer hangs for a second. Before, the shuttle was in the hangar again behind that second.
    ///
    /// ★ SO IS ITS WORD FROM BEFORE THE REALM LEFT THE COMPUTER THAT RELAYS IT, WHERE THE REALM IS BACK (F8-17b, ruling PH86; the step 1 plan's §3.128, rule (q); FOUND by a wide run of the
    /// stories; [`View::lacked_since`]): the next word is of another stay. **Example.** A carrier flies out of System 7 and lets a shuttle go in the galaxy. Half a second later the carrier is
    /// back in System 7, whose computer tells some ticks later who is in the hangar. Before, a pilot who had the shuttle out of range saw it in the hangar again for these ticks.
    fn takes_inside(&mut self, k: usize, placement: &RealmSnap, ring: Ring<'a>) {
        let Inside { child, level, .. } = ring.inside;
        let is_named = u64::from(ring.named_off.is_some());
        self.out.relay_stamp_missing += is_named * u64::from(level.at > self.t);
        let skew = is_named * self.t.0.abs_diff(level.at.0);
        self.out.relay_stamp_skew_ticks = self.out.relay_stamp_skew_ticks.max(skew);
        let left = ring.leavers(Whom::of(self.whom.as_deref()));
        let left: Vec<Leaver> = left.collect();
        if level.rows.is_empty() & left.is_empty() {
            return;
        }
        crate::tally::made("an inside with somebody in it");
        self.insides.insert(child, ring.clone());
        let is_over = self.windows[ring.by].lacked_since(child, level.at, self.said[ring.by]);
        let is_told = ring.named_off.is_some() & !is_over;
        // (A quiet word is as new as the one of the realm itself. Where nobody relays the inside any more, nobody says it again.)
        let quiet = if is_told { self.said[k] } else { level.at };
        let said = ring.late().unwrap_or(quiet);
        let c_frame = placement.frame;
        // The parent-authored placement of the relayed child, as the one hop book entry —
        // orientation/velocity carried from the authored row; angular velocity is not on the
        // level wire (`StampedPose` has no field for it), so a turning child's interior rows
        // lose `ω×r` in their velocity — registered (D-SPIN-1), positions and attitude exact.
        let hop = FramePlacement {
            origin_cell: placement.pose.pos.cell(),
            origin: placement.pose.pos.offset(),
            velocity: placement.pose.vel,
            orientation: placement.pose.orient,
            angular_velocity: DVec3::ZERO,
        };
        let hop = PlacementBook::new(self.frames[k], self.t, vec![(c_frame, hop)]);
        let history = ring.words();
        let beside = history.beside(level.at);
        for row in &level.rows {
            if row.realm == self.origin {
                // The origin never ships a row (§2.4) — a relayed statement naming it is
                // dropped like the chain's own origin roster row (uncounted, lawful).
                continue;
            }
            if row.pose.frame != c_frame {
                self.out.alien_rows += 1;
                continue;
            }
            let went = (!is_told).then(|| (self.beyond.went)(row.realm, self.t));
            let went = went.flatten();
            let went = went.filter(|went| (went.into != child) & (went.since > level.at));
            if let Some(Went { since, .. }) = went {
                let left = Leaver {
                    last: *row,
                    at: level.at,
                    out: since,
                    before: [None; 2],
                };
                self.hears_the_last(k, child, &left, history, Some(&hop));
                continue;
            }
            // The widest skew that any mover was advanced over.
            if row.pose.vel != DVec3::ZERO {
                let widest = self.out.relay_moving_skew_ticks.max(skew);
                self.out.relay_moving_skew_ticks = widest;
            }
            // ONE fallible pipeline, ONE refusal arm (HR5): the lift into the relaying author's frame feeds the way down.
            let pose = self.carried(row, self.spin_of(row, beside), level.at);
            let lifted = self.lifted(pose, k, Some(&hop));
            let Some(pose) = lifted.and_then(|lifted| self.comes_down(&lifted, k)) else {
                continue;
            };
            self.takes(ComposedRow {
                realm: row.realm,
                frame: row.frame,
                pose,
                stratum: k,
                // C1 (G-PARENT-TRUE): a relayed interior row's parent is the relayed CHILD
                // that authored it — never the stratum's chain author.
                parent: Some(child),
                said,
            });
        }
        for leaver in left
            .iter()
            .filter(|leaver| leaver.last.pose.frame == c_frame)
        {
            self.hears_the_last(k, child, leaver, history, Some(&hop));
        }
    }

    /// ★ THE REALMS THAT THE PICTURE KNOWS WHEN ITS LEVELS ARE READ (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); [`Whom`]), in their order: each one with a row, and each
    /// one that a picture before had. None where no pictures before are named: then each realm was there.
    fn knows_by_now(&self) -> Option<Vec<RealmId>> {
        let before = self.beyond.last.realms()?;
        let named = self.rows.keys().copied().chain(before);
        Some(in_order(named))
    }

    /// ★ WHAT FURTHER WINDOWS OF THE WAY THAN THE NEXT ONE HOLD of the inside of its realm `k` ([`History`]; F8-17b, ruling PH86; the step 1 plan's §3.128, rule 17). They are asked only where
    /// the realm's own window is younger than a last word can be ([`Folding::hears_the_last`]): an older one knows itself of each thing that left. So in the steady state nobody is asked.
    fn told_elsewhere(&self, k: usize) -> Vec<&'a Words> {
        let fresh = self.fresh_windows();
        let began = fresh[k].history(None, &[]).own.began();
        let (spoken, hold) = (self.beyond.spoken, self.tuning.hold_ttl_ticks);
        let age = spoken.world_ticks(began.unwrap_or(self.t), self.t, hold);
        if age > self.tuning.silent_ttl_ticks {
            return Vec::new();
        }
        let above = fresh.iter().skip(k + 2);
        let told = above.filter_map(|above| {
            crate::tally::made("a look into a further window of a way");
            above.inside_of(self.authors[k])
        });
        told.collect()
    }

    /// ★ Hear of those of `whom` that left the words of the chain's own computers: each one's window, and what the windows above it relay of the same
    /// computer (F8-16a, rule 17).
    fn hears_who_left(&mut self, whom: Whom<'_>) {
        let fresh = self.fresh_windows();
        for (k, own) in fresh.iter().enumerate() {
            let author = self.authors[k];
            let above = fresh.get(k + 1);
            let relayed = above.and_then(|above| above.inside_of(author));
            let others = self.told_elsewhere(k);
            let history = own.history(relayed, &others);
            for leaver in own.who_left(self.t, history, self.tuning, whom) {
                if leaver.last.pose.frame == self.frames[k] {
                    self.hears_the_last(k, author, &leaver, history, None);
                }
            }
        }
    }

    /// Hear of a thing that left the words of `parent`'s computer, which stand in the frame of the level `k`, or in the
    /// frame of a relayed child whose hop is `hop`.
    ///
    /// ★ A LAST WORD THAT IS OLDER THAN A SILENCE CAN BE IS NO WORD ([`WindowTuning::silent_ttl_ticks`]; FOUND by a wide run
    /// of the stories). **Example.** The galaxy's computer hangs for three seconds, and in that time a ship leaves System 8. The
    /// galaxy's first word behind the silence names it no more. Before, the ship came back into the picture for some ticks,
    /// three seconds ahead on its old way. ★ That age is in ticks in which the world went on ([`Spoken::world_ticks`]), so it is one measure
    /// for the words of all windows (F8-16c, F38; it was in ticks in which the player's own computer spoke). **Example.** A shuttle takes off
    /// from a carrier and ends, and in that moment the computer of the player's ship hangs for three seconds. The shuttle stays out.
    fn hears_the_last(
        &mut self,
        k: usize,
        parent: RealmId,
        leaver: &Leaver,
        words: History<'_>,
        hop: Option<&PlacementBook>,
    ) {
        let realm = leaver.last.realm;
        // (Of a new window everybody comes here whom the relayed word before it names, and most of them are there: that window names them since. ★ An older word of the same
        // computer does not say so: [`Folding::settles`].)
        let told = self.rows.get(&realm);
        let told = told.filter(|told| told.parent == Some(parent));
        let is_here = told.is_some_and(|told| told.said >= leaver.out);
        let (spoken, hold) = (self.beyond.spoken, self.tuning.hold_ttl_ticks);
        let age = spoken.world_ticks(leaver.at, self.t, hold);
        let is_young = age <= self.tuning.silent_ttl_ticks;
        if (is_here & (leaver.before == [None; 2])) | !is_young {
            return;
        }
        crate::tally::made("a last word");
        let turning = self.turning((&leaver.last, words.beside(leaver.at)));
        // (The last tick in which it can have been there still.)
        let there = UniverseTick(leaver.out.0.saturating_sub(1));
        let lacked = self.passed_since(there, 0).max(self.passed_since(there, k));
        let spin = turning.map(|turning| turning.spin);
        let here = self.carried(&leaver.last, spin, leaver.at);
        let word = self.lifted(here, k, hop).map(|pose| LastWord {
            by: Known {
                said: leaver.at,
                turning,
            },
            out: leaver.out,
            lacked,
            frame: leaver.last.frame,
            pose,
            stratum: k,
            parent,
        });
        self.gone.entry(realm).or_default().extend(word);
    }

    /// ★ NOBODY LEAVES THE PICTURE BY THE WORD OF ONE COMPUTER WHILE ANOTHER ONE'S WORD IS OLDER (F8-16a, ruling PH83; the
    /// step 1 plan's §3.124 item 3b, rule 17). A ship that goes from one realm into another is in the old author's level up
    /// to one tick and in the new one's some ticks later, and these two words come over two lines. So a thing that
    /// left an author's words, and that nobody names in a newer one, goes on by its last word there:
    /// - for as many ticks as a new picture waits for an old one ([`WindowTuning::overlap_ticks`]): the inside of a planet
    ///   comes one hop later than its star system's own level. ★ These ticks begin with the word that names the thing no more
    ///   ([`Leaver::out`]; FOUND by a wide run of the stories): behind a silence it can have left in the last tick of it. ★ A tick counts where
    ///   the player's own realm spoke in it; and where that one hangs and the computer that names the thing no more speaks on, its ticks count
    ///   (F8-16c; FOUND by a wide run of the stories): the newer word had its time to come;
    /// - ★ AND WHERE THE ORCHESTRATOR'S NOTE SAYS THAT THE THING WENT INTO A REALM WHOSE INSIDE THE PICTURE SHOWS, until the computer of
    ///   that realm names it ([`Beyond::went`], [`Folding::is_on_its_way`]; FOUND by a review). A thing that ended has no such note.
    ///
    /// It ends when somebody names the thing in a newer word, and after [`WindowTuning::silent_ttl_ticks`] ticks at the latest.
    ///
    /// ★ A LAST WORD KEEPS WHOM THE PICTURE HAS, AND IT BRINGS NOBODY IN (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F39 and F40;
    /// FOUND by the stories): a thing goes on only where the picture before had it ([`Last::had`], [`Folding::was_there`]). So one that is
    /// out stays out until somebody names it, and nothing that comes later brings it back: no note, no list, no first word of a realm's inside.
    /// Before, the rule read off the words of now what the picture knew at each tick since the thing left. Each of its conditions was found by one
    /// more story, and each one erred where a word came late or where a window was new. **Example.** A shuttle docks into a carrier in System 7,
    /// and nobody tells a player in the galaxy who is in a ship there. So it leaves the player's picture. Half a second later the carrier is
    /// in the galaxy, and the shuttle takes off beside the player. The note says so in that tick, and the galaxy's computer three ticks later.
    /// The shuttle is back with the galaxy's word. Before, it flew meanwhile where System 7 had it last, half a second further on that way.
    ///
    /// ★ A COMPUTER THAT IS LATE KEEPS NOBODY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by an outside reader). The rule had
    /// one line more: a thing went on for as long as a computer of the picture was late with a word that is not newer, because the thing could
    /// be with that one. That was a guess, and the note says it exactly. It leaves the orchestrator in one flush with the word that takes the
    /// thing out of its old realm. **Example.** A carrier with a drone in its hangar was in a star system for half a second. When it was out
    /// again, the hangar's old word was the one of a late computer. Before, everybody who had landed there or ended meanwhile was in the
    /// picture again, until the hangar's next word.
    ///
    /// **Example.** A ship flies out of System 7 at tick 365. A player in System 7 has System 7's level of that tick, which
    /// names the ship no more, and the galaxy's word is three ticks late. The ship flies on in that player's picture until
    /// the galaxy's word of tick 366 names it. Before, it was out for three ticks.
    ///
    /// **Example.** The galaxy's computer took a ship up in tick 101 and hangs behind that tick for a second. Its level of tick
    /// 101 was made before the ship came in and does not name it. The note says that the ship is in the galaxy, so it flies on.
    /// Before, it was out for that second, because the galaxy's word was newer than the ship's last one.
    fn goes_on(&mut self, realm: RealmId, word: &LastWord) -> Option<(Known, ComposedRow)> {
        let waits = word.lacked <= self.tuning.overlap_ticks || self.is_on_its_way(realm, word);
        let goes_on = waits && self.was_there(realm, word);
        let pose = goes_on.then_some(word.pose);
        let pose = pose.and_then(|pose| self.comes_down(&pose, word.stratum));
        pose.map(|pose| {
            self.out.rows_kept += 1;
            let kept = ComposedRow {
                realm,
                frame: word.frame,
                pose,
                stratum: word.stratum,
                parent: Some(word.parent),
                said: word.by.said,
            };
            (word.by, kept)
        })
    }

    /// ★ EACH REALM HAS ITS ROW WHERE ALL WORDS ABOUT IT ARE READ (F8-16a, rules 16 and 17; in this one place since F8-16c, ruling PH83; the
    /// step 1 plan's §3.126): the words that name it, each one of another computer, and its last words in those that name it no more.
    ///
    /// ★ OF TWO COMPUTERS THE ONE WHOSE WORD IS NEARER TO THE PICTURE'S TICK SPEAKS (rule 16; FOUND by a wide run of the stories); of two that
    /// are equally near the first one. A thing is in one realm at each tick, so one of two words is a guess. **Example.** A ship lands beside a
    /// player on the third planet, and in that moment System 7's computer hangs for two seconds. Its last word has the ship in the sky, on its
    /// way down. The planet's computer says at each tick where the ship stands, and there it is. Before, System 7's old word went on in the
    /// picture, up to 40 m off.
    ///
    /// ★ A WORD THAT IS OLDER THAN THE REALM'S LAST ONE IS OF AN OLDER STAY, so it says nothing, also where the realm does not go on (F8-16c;
    /// FOUND by a wide run of the stories). (The word of the picture's own tick is no guess, whatever came later.) **Example.** A carrier flies
    /// into System 9, and its hangar stands in the picture by its last word. The shuttle in it takes off there and docks again. Before, it stood
    /// at its old berth for some ticks, by the word from before it took off.
    ///
    /// ★ AND OF ONE COMPUTER THE NEWER WORD SPEAKS, BY WHICHEVER LANE IT CAME (F8-17b, ruling PH86; the step 1 plan's §3.128; FOUND by an outside reader): what a realm says comes
    /// on its own window, and one hop later by the window above it, and one of the two lanes can be late. So a word that names the thing says nothing where a newer one of the same
    /// computer names it no more. **Example.** A ship ends in System 7 with tick 167. The galaxy relays that in time, and System 7's own levels come five ticks late. A pilot in
    /// System 7 has the ship for three ticks more, and then it is out. Before, it was there again in the picture of tick 171, by System 7's own word of tick 166.
    ///
    /// ★ WHERE NOBODY NAMES IT, IT GOES ON BY ITS LAST WORD, for as long as rule 17 says ([`Folding::goes_on`]), and of all computers that it
    /// left the one that named it last speaks. **Example.** A ship flew out of System 7 at tick 64 and out of System 8 at tick 79. Both of them
    /// name it no more, and the picture of tick 80 has it where System 8 said it.
    ///
    /// ★ AND IT TURNS ON AS IT DID ([`Folding::told_turn`]). **Example.** A hull that rolls flies into System 7, and a player in the galaxy
    /// looks on. What is inside System 7 comes one hop later than the galaxy's own word, so the first word of System 7 goes on by one tick. The
    /// hull rolls on evenly. Before, it stood askew for that tick.
    ///
    /// ★ A REALM ROUND THE PLAYER STANDS AS THE WAY UP HAS IT, whatever another computer says of it (F8-16c, ruling PH83; the step 1 plan's
    /// §3.126, rule 16, F36; FOUND by the stories): the player's own place is stated in that realm, and it is exact there. **Example.** A
    /// shuttle is parked in the hangar of a carrier that brakes. The carrier flies into System 7, whose word is two ticks ahead of the picture,
    /// and the galaxy's computer names it for one tick more. Whoever sits in the shuttle has the hangar round them where it is. Before, it
    /// moved about them by some centimetres in that tick.
    ///
    /// ★ THE REALMS THAT ITS ROW IS JUDGED BY SETTLE FIRST (F8-16c): those in which the words have it, because its turn goes over their edges; and
    /// the one into which the orchestrator's note has it, because one that is on its way asks where that one stands ([`Folding::is_on_its_way`]; F33,
    /// FOUND by a second reading of the rule). **Example.** A shuttle docks right before its carrier flies out of System 7, and for two ticks nobody
    /// names the carrier. Before, the shuttle was out in these ticks where its number was the lower one of the two.
    fn settles(&mut self, realm: RealmId) {
        let left = self.gone.remove(&realm).unwrap_or_default();
        let others = self.others.remove(&realm).unwrap_or_default();
        let is_told_once = left.is_empty() & others.is_empty();
        if is_told_once | self.is_of_the_way_up(realm) {
            return;
        }
        let told = self.rows.remove(&realm).into_iter().chain(others);
        let told: Vec<ComposedRow> = told.collect();
        let round = told.iter().filter_map(|row| row.parent);
        let round = round.chain(left.iter().map(|word| word.parent));
        let into = (self.beyond.went)(realm, self.t).map(|went| went.into);
        let round: Vec<RealmId> = round.chain(into).collect();
        round.into_iter().for_each(|round| self.settles(round));
        let told = told.into_iter().map(|row| (self.known(&row), row));
        let told: Vec<(Known, ComposedRow)> = told.collect();
        let t = self.t;
        // (Two computers that both say the picture's own tick are no guess: that must never be.)
        let mut now = told.iter().filter(|(by, _)| by.said == t);
        let first = now.next();
        for ((_, first), (_, other)) in first.into_iter().cycle().zip(now) {
            measure_agreement(&mut self.out, &first.pose, &other.pose);
        }
        let last = last_of(&left);
        let since = last.map(|last| last.by.said.min(t));
        let is_over = |by: &Known, row: &ComposedRow| {
            let mut left = left.iter();
            left.any(|last| (row.parent == Some(last.parent)) & (by.said < last.out))
        };
        let named = told.iter().filter(|(by, _)| Some(by.said) >= since);
        let named = named.filter(|(by, row)| !is_over(by, row));
        let speaks = named.min_by_key(|(by, _)| by.said.0.abs_diff(t.0)).cloned();
        let speaks = speaks.or_else(|| last.and_then(|last| self.goes_on(realm, last)));
        let Some((by, mut row)) = speaks else {
            return;
        };
        let is_alone = by.turning.is_none();
        let turns = is_alone.then(|| self.told_turn(&row, &told, &left));
        let turns = turns.flatten();
        self.turned_on(&mut row, by.said, turns);
        let turns = turns.or(by.turning.map(|turning| turning.under(&row.pose)));
        self.turned.extend(turns.map(|turns| (realm, turns)));
        self.rows.insert(realm, row);
    }
}

/// `realms` once each, in their order. (They come as a few lists that stand in order, and those are joined.)
fn in_order(realms: impl Iterator<Item = RealmId>) -> Vec<RealmId> {
    let mut realms: Vec<RealmId> = realms.collect();
    realms.sort();
    realms.dedup();
    realms
}

/// Of the last words of a thing the one of the computer that named it last.
fn last_of(words: &[LastWord]) -> Option<&LastWord> {
    words.iter().min_by_key(|word| Reverse(word.by.said))
}

/// ★ EACH REALM OF `open` ONCE, IN AN ORDER IN WHICH IT COMES BEHIND THOSE THAT IT WAITS FOR (F8-16c, ruling PH83; the step 1 plan's
/// §3.126, rule C-6): each of `pairs` says who comes first, and who comes behind that one; both are open. Where the pairs close a
/// ring, the least realm that is left goes first.
fn in_their_order(mut open: BTreeSet<RealmId>, pairs: &[(RealmId, RealmId)]) -> Vec<RealmId> {
    let mut behind: BTreeMap<RealmId, Vec<RealmId>> = BTreeMap::new();
    let mut waits: BTreeMap<RealmId, usize> = BTreeMap::new();
    for (first, next) in pairs {
        behind.entry(*first).or_default().push(*next);
        *waits.entry(*next).or_default() += 1;
    }
    let free = open.iter().rev().filter(|realm| !waits.contains_key(realm));
    let mut free: Vec<RealmId> = free.copied().collect();
    let mut order = Vec::with_capacity(open.len());
    while let Some(realm) = free.pop().or_else(|| open.first().copied()) {
        // (One of a ring can be free behind its turn.)
        if open.remove(&realm) {
            order.push(realm);
            for next in behind.remove(&realm).into_iter().flatten() {
                let left = waits.entry(next).or_default();
                *left -= 1;
                free.extend((*left == 0).then_some(next));
            }
        }
    }
    order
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
    views: &[View<'_>],
    sky_frame: Option<FrameRef>,
    beyond: Beyond<'_>,
    tuning: &WindowTuning,
) -> Composed {
    let mut fold = Folding {
        out: Composed {
            at: t,
            ..Composed::default()
        },
        rows: BTreeMap::new(),
        t,
        origin,
        // The per-hop step books, index k mapping frame F_k -> F_{k-1}; frames[k] = level k's own
        // frame (F_0 = the origin's).
        frames: vec![origin_frame],
        books: Vec::new(),
        sky_frame,
        authors,
        windows: views,
        beyond,
        tuning,
        said: Vec::new(),
        others: BTreeMap::new(),
        gone: BTreeMap::new(),
        insides: BTreeMap::new(),
        whom: None,
        turned: BTreeMap::new(),
    };
    let mut eyes: Vec<StampedPose> = vec![StampedPose::at_rest(origin_frame, DVec3::ZERO, t)];
    for (k, roster) in rosters.iter().enumerate().take(prefix) {
        if k > 0 {
            // The hop must exist, name the chain child below, and the level must state its own
            // frame (≥1 row — a Child-window author always rosters at least the hop child).
            let (Some(hop), Some(frame)) = (roster.hop(), roster.frame()) else {
                fold.out.hop_invalid += 1;
                break;
            };
            if hop.child != authors[k - 1] {
                fold.out.hop_invalid += 1;
                break;
            }
            // THE BOOK IS ANCHORED AT THE AUTHOR (owner ruling 2026-09-02 R1): it states where the
            // chain child sits in the author's frame, at the author's own step — the placement the
            // author authored (SL1 clause 1). Mapping DOWN through it is the one inversion, and it
            // happens in `transfer_frame` at the author's step, where a galaxy-scale distance still
            // has a lattice count. The pre-inverted book this replaced was anchored at the CHILD,
            // and a galaxy's origin in a star system's millimetre step has none.
            let below = fold.frames[k - 1];
            let book = PlacementBook::new(frame, t, vec![(below, hop.placement)]);
            eyes.push(lifted(&eyes[k - 1], below, (&book, frame)));
            fold.books.push(book);
            fold.frames.push(frame);
        }
        let frame = fold.frames[k];
        // ★ The word that the level is made of: another one than the picture's where a computer is late (rule 16).
        let word = views.get(k).and_then(|own| own.word_for(t, tuning));
        let said = word.unwrap_or(t);
        fold.said.push(said);
        // The ancestor's own body rides the SAME mapping path as the child rows (one code path,
        // one set of refusal arms — HR5): a synthetic first row at the author's frame origin
        // (INV-BODY-AT-ORIGIN). Level 0 has no body row — the origin never ships one (§2.4).
        let body_row = (k > 0).then(|| RealmSnap {
            realm: authors[k],
            frame,
            pose: StampedPose::at_rest(frame, vd_core::glam::DVec3::ZERO, t),
        });
        let back = views.get(k);
        let back = back.map(|own| own.who_is_back(roster, beyond.last, tuning));
        let shown = roster.rows().chain(back.into_iter().flatten());
        for row in body_row.into_iter().chain(shown) {
            if row.pose.frame != frame {
                fold.out.alien_rows += 1;
                continue;
            }
            let Some(pose) = fold.comes_down(&row.pose, k) else {
                continue;
            };
            if row.realm == origin {
                // The origin never ships a row (§2.4) — but the row IS the agreement
                // measurement: the parent's placement for the origin, folded down through the
                // hop that the parent stated beside it, must land at the origin's own zero.
                let zero = StampedPose::at_rest(origin_frame, vd_core::glam::DVec3::ZERO, t);
                measure_agreement(&mut fold.out, &pose, &zero);
                continue;
            }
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
                stratum: k,
                parent,
                said,
            };
            fold.takes(composed);
        }
        fold.out.fresh_levels = k + 1;
    }
    // (The pure-fold units drive `compose` with bare levels and no
    // ingest state: relays and leavers then simply don't exist; the live caller always aligns the two.)
    for word in &fold.said {
        let off = word.0.abs_diff(t.0);
        fold.out.levels_gone_on += u64::from(off > 0);
        fold.out.gone_on_ticks = fold.out.gone_on_ticks.max(off);
    }
    // §2.6.5 STEP 4 (Q1 = YES-generic, Q2 = PARENT RELAY — §5 RULINGS, owner 2026-08-16): each
    // fresh stratum's RELAYED live-child interiors join the fold. A relayed row is the child's
    // OWN authored statement in its OWN frame (verbatim, sealed — the parent never re-stated
    // it). THE RESOLUTION IS AT THE FOLD'S OWN TICK (look_horizon.md §3.5 C4 / §3.7 — the
    // D-WINDOW-6(2) cure): the relay resolves at `t` with an at-or-before fallback, and the stratum author's own level AT `t`
    // supplies `placement(c)` — exact, the level being composed — and the descent is the fold's own
    // way down at `t`. STEP 5 gates the interior by membership: a child beyond the stratum's shipped SL7 verdict draws
    // nothing (the flag day closed the beyond-visibility interiors fan for good).
    // ★ WHO LEFT is asked about the realms alone that the picture has or that a picture before had (F8-17b, stage S6, rule (q)); and, when it is known who stands in the insides that the picture
    // reads, about those too: the last word of a shuttle that docked says how it turns. One that left and is none of these has no row and no place.
    let mine = fold.knows_by_now();
    let whom = Whom::of(mine.as_deref());
    fold.hears_who_left(whom);
    let (rings, asked) = fold.who_is_in_them(rosters, whom);
    let within = rings.iter().flat_map(|(_, ring)| &ring.inside.level.rows);
    let within = within.map(|row| row.realm);
    let within = in_order(within.filter(|realm| !whom.names(*realm)));
    fold.hears_who_left(Whom::These(&within));
    fold.whom = mine.map(|mine| in_order(mine.into_iter().chain(within)));
    let whom = Whom::of(fold.whom.as_deref());
    // ★ An inside whose place is sure is placed at once: the level that relays it says the picture's own tick and names the realm. (One in
    // which nobody stands has nothing to place.) The others wait until their realm has its place (F8-16c, rule C-6).
    let (mut sure, mut waits) = (Vec::new(), BTreeMap::<RealmId, Vec<Ring<'_>>>::new());
    for (row, ring) in rings {
        let is_sure = (fold.said[ring.by] == t) | ring.is_empty(whom);
        match row.filter(|_| is_sure) {
            Some(row) => sure.push((row, ring)),
            None => waits.entry(ring.inside.child).or_default().push(ring),
        }
    }
    // (An inside that more computers than one relay is one: [`Ring::joined`].)
    for (row, ring) in sure {
        match waits.get_mut(&row.realm) {
            Some(held) => held.insert(0, ring),
            None => fold.takes_inside(ring.by, &row, ring),
        }
    }
    let waits = waits.into_iter().filter_map(|(realm, rings)| {
        let joined = Ring::joined(rings, t);
        joined.map(|ring| (realm, ring))
    });
    fold.finds_the_places(waits.collect());
    debug_assert!(
        fold.places_no_other_inside(&asked),
        "a picture asks for each inside that has a place in it"
    );
    let Folding {
        mut out,
        rows,
        frames,
        books,
        said,
        ..
    } = fold;
    out.chain_frames = frames;
    out.chain_books = books;
    out.chain_eyes = eyes;
    out.chain_said = said;
    out.rows = rows.into_values().collect();
    let holders = out.rows.iter().filter_map(|row| row.parent);
    out.holders
        .extend(holders.filter(|parent| !authors.contains(parent)));
    out.relay_rows = out.holders.len() as u64;
    out.holders.sort_unstable();
    out.holders.dedup();
    // Depth below the forwarding author: a relayed child's interior sits at 2 — the
    // carrier's whole arity, by the type (`InteriorRelay`-shaped data has no deeper
    // field); the gauge is the world-independent climb tripwire (§3.3.4).
    out.relay_depth_max = 2 * u64::from(out.relay_rows > 0);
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

/// Map one pose from level `k`'s frame down to the origin frame, one `transfer_frame` per hop:
/// the placements that the parents authored, each one inverted here, at its author's own step.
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

/// One statement about a realm: the tick that it was said at, and its bag.
pub type Statement = (UniverseTick, Arc<Look>);

/// Whether the picture draws `realm`: an author of the chain, a member that a window's verdict names, or a subject
/// whose own picture came through the interior forward ([`scene_bag`] says why).
fn is_drawn(realm: RealmId, authors: &[RealmId], views: &[View<'_>]) -> bool {
    authors.contains(&realm) || views.iter().any(|view| view.draws(realm))
}

/// ★ OF THE WORDS THAT THE WINDOWS OF A CHAIN HOLD ABOUT ONE THING THE NEWEST ONE SPEAKS; of two of one tick the nearer window's (F8-17b, ruling PH83;
/// the step 1 plan's §3.128, F49). A realm that flew out of one computer's words is held in that computer's window for a look's life still, and the
/// window can stand before the one whose computer speaks of the realm now. Before, the first window that held a look gave it.
///
/// **Example.** A carrier flies out of System 7 into the galaxy, and there it opens its hangar, so it looks another way. A pilot in System 7 sees the
/// open hangar at once. Before, it was shut in that picture for a second and a half.
#[must_use]
pub fn newest_word<'a>(words: impl Iterator<Item = &'a Statement>) -> Option<&'a Statement> {
    words.reduce(newer)
}

/// The newer one of two statements, the first one where they are alike.
fn newer<'a>(held: &'a Statement, next: &'a Statement) -> &'a Statement {
    if next.0 > held.0 { next } else { held }
}

/// What the parent of `realm` says that it is, as the newest word in the windows of the chain has it: also where the realm
/// says nothing of itself.
#[must_use]
pub fn stated_charter<'a>(realm: RealmId, views: &[View<'a>]) -> Option<&'a Statement> {
    newest_word(views.iter().filter_map(|view| view.charter_of(realm)))
}

/// What `realm` says of itself, as the newest word in the windows of the chain has it. `None` for a realm that the picture does not draw: it is
/// no member, or no window holds its look.
#[must_use]
pub fn stated_look<'a>(
    realm: RealmId,
    authors: &[RealmId],
    views: &[View<'a>],
) -> Option<&'a Statement> {
    let own = newest_word(views.iter().filter_map(|view| view.look_of(realm)));
    own.filter(|_| is_drawn(realm, authors, views))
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
pub fn scene_bag(realm: RealmId, authors: &[RealmId], views: &[View<'_>]) -> Vec<u8> {
    let member = is_drawn(realm, authors, views);
    if member && let Some(look) = composed_look(realm, views) {
        return look;
    }
    // ★ No marker fallback (step 5, 2026-09-04): a realm that states no look is not drawn. A
    // marker a shard still stated is stored, admitted and never read — the store is a tombstone
    // that leaves with the wire arm's reservation.
    Vec::new()
}

/// ★ A REALM'S LOOK AS A CLIENT READS IT (ruling B140): the newest look of its own that a chain window holds, with the newest charter
/// that its PARENT stated about it spliced in ([`composed_bag`]). `None` when no window holds the realm's look.
///
/// ★ THE SPECIFICATION of a picture's looks (F8-15c): [`crate::scene::SentScene`] keeps the looks that it made, and
/// each debug build compares them with this.
#[must_use]
pub fn composed_look(realm: RealmId, views: &[View<'_>]) -> Option<Vec<u8>> {
    let (_, look) = newest_word(views.iter().filter_map(|view| view.look_of(realm)))?;
    let charter = stated_charter(realm, views);
    let charter = charter.map(|(_, charter)| charter.bag());
    Some(composed_bag(look.bag(), charter))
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

/// ★ HOW FAR THE NEXT REALM'S PICTURE IS (F8-16a): what [`ShadowScene::turns_now`] judges by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Coming {
    /// The newest tick that the next realm's own window heard. None before its first level.
    pub newest: Option<UniverseTick>,
    /// The first tick from which the client can be shown the next realm: its picture is whole then, and the player's own
    /// row stands in it. None while a part of the picture or that row is missing.
    pub from: Option<UniverseTick>,
}

/// ★ WHAT A NEW PICTURE LACKS of the realms round the player (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule
/// 12), as the gateway knows it: what it can wait for.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lacks {
    /// The realms whose computer says nothing that the picture can show: each one from the first such window on, and those
    /// round a realm whose next window is asked for. (Those that nobody asks for are not here: nobody waits for them.)
    pub parts: Vec<RealmId>,
    /// Whether something stands round the outermost realm of the picture, and the word that names it is on its way.
    pub is_open: bool,
}

/// Whether a session's picture turns to the next realm in this pass ([`ShadowScene::turns_now`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// The old picture stays and goes on.
    Waits,
    /// The new picture takes the place of the old one.
    Comes,
    /// It does so, and what it waited for did not come.
    IsForced,
}

/// What one step of a [`ShadowScene`] did — every count returned to the caller's stats surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdvanceReport {
    pub epoch_bumped: bool,
    /// Parts of the chain that the picture of this tick does not hold (counted per part per advance —
    /// `compose_hold_ticks`).
    pub holds: u64,
    /// The parts that left the picture for good: an author's whose computer said nothing for
    /// [`WindowTuning::silent_ttl_ticks`] levels (`window_hop_dead`).
    pub dead_hops: u64,
    /// A would-be T rewind froze emission (`window_t_monotone_stalled`).
    pub stalled: bool,
    /// A picture that stood still did not go on this tick, because a part of the new one is missing yet
    /// (`window_origin_swap_deferred`, where the wait of a turn to another realm is counted too).
    pub swap_deferred: bool,
    /// It went on without that part, because the wait for it is spent (`window_origin_swap_forced`, likewise).
    pub swap_forced: bool,
}

/// Per-session shadow scene: the chain identity, the origin marker (§2.7's epoch mechanics —
/// the crossing swap itself is Slice C1's client work) and the newest fresh fold.
///
/// ★ THE PICTURE IS THAT FOLD AND NOTHING BESIDE IT (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b). Before, the part
/// of an author that left the chain was held at its last poses until the new chain was whole. Now the old way up stays open
/// until the new one shows the realm (rule 15, [`crate::gateway`]'s book of parents), a late computer's last word goes on
/// (rule 16), and who left a computer's words does too (rule 17). So nothing is left to hold, and a held part did not turn
/// with a hull that turns.
/// Dropped with its session — zero sessions, zero scenes.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShadowScene {
    /// The chain's author list, leaf→root — the chain identity whose change bumps the epoch.
    pub chain_authors: Vec<RealmId>,
    /// The origin marker: the realm the picture is composed in, and its epoch (bumps on every
    /// chain/origin change — §2.7).
    pub origin: Option<RealmId>,
    pub origin_epoch: u64,
    /// ★ The frame of that realm (F8-16a): the picture is made in it also after the player's subscription moved on.
    pub frame: Option<FrameRef>,
    /// The monotone-T guard (§2.6.3): a would-be rewind freezes, counted, never re-emitted.
    pub last_t: Option<UniverseTick>,
    /// ★ THE NEWEST FRESH FOLD, shared by every session that stands in the same realm (F8-15c, ruling PH83; the step 1
    /// plan's §3.120 item 3 (d)). A session kept each fold of one ring span, its own copy of each: 21 pictures, of
    /// which only the newest had a reader since the parity comparator went. **Example.** 1 000 players stand on the
    /// home planet: one fold a tick, and each player's session points at it.
    pub fold: Option<Arc<Composed>>,
    /// Did the chain cover the session's whole lineage when last derived? (Diagnostic: a chain
    /// that does not yet reach the root is composing a partial sky, and the composer says so.)
    pub chain_covers_lineage: bool,
    /// ★ THE WAIT FOR THE NEXT REALM'S PICTURE ([`ShadowScene::turns_now`]): that realm, and how many levels of it passed
    /// since the wait began. ★ The count belongs to that realm (F8-15e part (i), a second review's finding): the wait for
    /// another one is a new one.
    pub swap_waits: Option<(RealmId, PictureClock)>,
    /// ★ THE WAIT OF A PICTURE THAT STOOD STILL (F8-15e part (i); a field of its own since F8-16a, because the old picture
    /// can wait for its parts while the next realm's one is on its way): how many pictures were not taken, because a part of
    /// each was missing ([`ShadowScene::go_on`]).
    pub still_waits: Option<PictureClock>,
    /// ★ How many levels the player's own realm said between the last picture and the one that the pass brings, as the
    /// pass reads it off that realm's window ([`View::levels_between`]): whether the realm was silent
    /// ([`ShadowScene::go_on`], F8-15e part (i)).
    pub own_levels: u64,
    /// ★ Whether that realm is silent now ([`Spoken::is_ahead_of`], F8-16c), as the pass reads it.
    pub own_is_silent: bool,
    /// ★ THE PLAYER LEFT THE REALM OF THIS PICTURE FOR GOOD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, the
    /// end of rule 10): the copy that went on there after the hand-over ended. The client's eye stands from then on, so
    /// the picture stands too, until it turns to the next realm or the player comes back. And that realm's computer judges
    /// from then on what the others there can see, which is not this player's picture any more.
    ///
    /// **Example.** Two friends are in the galaxy, one at the edge of System 7 and one 60 km out. The near one flies in, and
    /// the line from System 7's computer stops for half a second. The galaxy's copy of the near one ends, and the galaxy
    /// says that System 7 is in nobody's range. The near one keeps the picture of the copy's last moment, with System 7 and
    /// its ships in it, until System 7 is heard.
    pub is_left: bool,
}

impl ShadowScene {
    /// ★ THE PICTURE GOES ON IN THE REALM THAT IT SHOWS (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124
    /// item 3b, rule 10): one pass, in which `fold` is what the windows of its chain show together. The epoch goes up where
    /// the chain is another one, the parts that say nothing are held, and no picture is older than the one before it.
    ///
    /// A hand-over moves the player's stick some ticks before the new computer has the player. The picture does not follow
    /// the stick: it goes on in its own realm until [`ShadowScene::turns_now`] takes the next one. **Example.** A player
    /// walks from System 7 into a hull, and the hull's computer has the player five ticks later. In each of these ticks the
    /// planets, the star and the player's own figure move on. Before, all of the sky stood still, and then it jumped.
    ///
    /// ★ THE HAND-OVER'S GAP (2026-09-04, pinned by the gateway's
    /// `a_hand_over_keeps_the_old_way_up_until_the_new_hops_first_level_lands`): where the player's hull crosses, the chain above
    /// it changes, and the new hop's window says nothing for a round trip. The chain that comes here is the old way until the
    /// new one shows the hull (F8-16a, rule 15), so the planets never leave the picture for that time.
    ///
    /// ★ A PICTURE THAT STOOD STILL GOES ON WHOLE (F8-15e part (i), a second review's finding; ruling PH83). The player's
    /// own realm was silent for longer than one hold, or the session paused, and so no picture was made. The computers
    /// speak again one after the other, so the first new picture can hold the player's own realm alone. The old one stays
    /// as it was until the new one is whole, for as long as a look lives at most ([`WindowTuning::look_ttl_ticks`]: a
    /// computer that paused waits for its own head and then for the heads of its children, one beat for each). Then the
    /// new one is taken as it is, as at a turn. ★ The clock can have stood in that time ([`Spoken`], F8-16a), so the ticks
    /// alone do not tell it. (Where ANOTHER computer of the chain hangs, the player's own realm goes on,
    /// and the last word of the other one goes on with it. ★ And what the old picture lacked already is not waited for:
    /// [`ShadowScene::shows_more_than`], F8-16a.)
    ///
    /// **Example.** The orchestrator is out for five seconds, and everything pauses. A pilot is in a hull over the home
    /// planet, and the planet's computer goes on half a second after the hull's. For that half second the pilot sees the
    /// planet, the star and the galaxy where they stood, and then all of them where they are. Before, they went and came
    /// back.
    ///
    /// ★ NOTHING LEAVES A PICTURE WHILE ITS OWN REALM IS SILENT (F8-16c, rule C-6; FOUND by a random story). The picture stands
    /// then, and the next one can only be of another of the realm's last ticks. Where that one lacks a part that the drawn one
    /// shows, the drawn one stays. The wait counts pictures too, so a realm that is late for good keeps nobody waiting.
    ///
    /// **Example.** A pilot flies out of System 8, and the program of the pilot's ship hangs right behind the crossing. System 7
    /// names the ship one second later, so the gateway lets go of the old way up, and no picture of the ship's last word can be
    /// made of the new one. The stars and the planets stay where they are until the ship speaks again. Before, they went out.
    pub fn go_on(
        &mut self,
        authors: &[RealmId],
        fold: Option<Arc<Composed>>,
        tuning: &WindowTuning,
        lacks: &Lacks,
        spoken: &Spoken,
    ) -> AdvanceReport {
        let mut report = AdvanceReport::default();
        let hold = tuning.hold_ttl_ticks;
        let was_silent = |fold: &&Arc<Composed>| {
            let still = |last: UniverseTick| fold.at.0.saturating_sub(last.0);
            let silent = |last| still(last).saturating_sub(self.own_levels);
            self.last_t.is_some_and(|last| {
                (silent(last) > hold) | spoken.nobody_spoke(last, fold.at, hold)
            })
        };
        let waits = self.shows_more_than(lacks);
        let stood = |fold: &&Arc<Composed>| (waits & self.own_is_silent) | was_silent(fold);
        if let Some(first) = fold.as_ref().filter(stood) {
            let mut waited = self.still_waits.unwrap_or_default();
            waited.passes(first.at);
            if waits & (waited.passed() <= tuning.look_ttl_ticks) {
                self.still_waits = Some(waited);
                report.swap_deferred = true;
                return report;
            }
            report.swap_forced = waits;
            self.begins(authors);
            report.epoch_bumped = true;
        } else if (self.chain_authors != authors) & (fold.is_some() | self.fold.is_none()) {
            // The chain changed under the SAME origin (a hop confirmed, or a dead level left):
            // the epoch still bumps (§2.7 — the composed level's shape changed), but every
            // already-composed row is still expressed in the SAME origin frame, so the last fold
            // stays. (While there is a picture and no new one, the change waits: the client has nothing to learn from it.)
            self.chain_authors = authors.to_vec();
            self.origin_epoch += 1;
            report.epoch_bumped = true;
        }
        self.takes(authors.len(), fold, report)
    }

    /// ★ WHETHER THE PICTURE THAT IS DRAWN SHOWS A PART THAT A NEW ONE LACKS (F8-16a, rule 12; FOUND by a review): then
    /// the new one waits. What both of them lack leaves nobody's screen, so nobody waits for it.
    ///
    /// **Example.** The galaxy's computer is out for a minute. Two seconds into it the galaxy left each picture, and a player
    /// steps from one hull into another. The new hull's picture comes in the tick in which it comes on any other day. Before,
    /// it waited for the galaxy for one second, and the player's view stood still, at each door.
    #[must_use]
    pub fn shows_more_than(&self, lacks: &Lacks) -> bool {
        let parts = self.fold.as_ref().map_or(0, |fold| fold.fresh_levels);
        let mut shown = self.chain_authors.iter().take(parts);
        (lacks.is_open & (parts > 0)) | shown.any(|author| lacks.parts.contains(author))
    }

    /// ★ WHETHER THE PICTURE TURNS TO THE REALM `to` NOW (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12).
    /// The client changes from the old picture to the new one at one instant that both of them show, so the new one waits:
    /// - FOR EACH PART THAT THE OLD ONE SHOWS ([`ShadowScene::shows_more_than`]). ★ THE WALK-ABOARD BLANK (2026-09-04, the
    ///   eighteenth flight, measured at the client: 12 boxes
    ///   → 1 → 12 across one 0.17 s sample, in the second in which the pilot stepped aboard the hull). The hull's own window
    ///   speaks first and the star system's hop above it some ticks later. A level of the hull alone makes the client forget
    ///   each track of the old picture, so the star, the planets and the galaxy went out until the hop spoke. ★ THE PARTIAL
    ///   SWAP LEVEL (2026-09-14, the boarding measurement): the same picture of one row comes from two windows that both
    ///   speak and share no tick yet. (A part that nobody asks for is not waited for.)
    /// - FOR THE PLAYER: the first row of the player's own figure in that realm, because the client's eye stands in it.
    /// - FOR THE OLD PICTURE, until it shows that tick too. (Not where it stands, [`ShadowScene::is_left`]: it never will.)
    ///
    /// Each wait has an end, and it counts the levels of the new realm, never a silence (F8-15e part (i)):
    /// - where a part or the player's row does not come, one hold of levels ([`WindowTuning::hold_ttl_ticks`]);
    /// - where the old picture does not come so far, because its computer stopped, [`WindowTuning::overlap_ticks`] levels.
    ///
    /// ★ ONLY A PICTURE TAKES THE PLACE OF A PICTURE (F8-15e part (g), ruling PH83): while the new realm's computer says no
    /// level, the player keeps the picture that they have, for as long as that takes. A login has no picture, and is told its
    /// realm at once. **Example.** A hull's computer stops in the tick in which a pilot walks aboard. The pilot sees the star
    /// system, and not the hull alone in the dark. The hull speaks again after ten seconds, and the galaxy's window three
    /// ticks later: the pilot's picture waits for the galaxy too.
    pub fn turns_now(&mut self, to: RealmId, coming: Coming, tuning: &WindowTuning) -> Turn {
        if self.origin.is_none() {
            return Turn::Comes;
        }
        let held = self.swap_waits.filter(|(realm, _)| *realm == to);
        let (_, mut waited) = held.unwrap_or((to, PictureClock::default()));
        coming.newest.iter().for_each(|at| waited.passes(*at));
        let is_there = |from| self.is_left | self.last_t.is_none_or(|last| last >= from);
        let is_ready = coming.from.is_some_and(is_there);
        let is_late = coming.newest.is_some_and(|newest| match coming.from {
            Some(from) => newest.0 > from.0 + tuning.overlap_ticks,
            None => waited.passed() > tuning.hold_ttl_ticks,
        });
        if !(is_ready | is_late) {
            self.swap_waits = Some((to, waited));
            return Turn::Waits;
        }
        self.swap_waits = None;
        if is_ready {
            Turn::Comes
        } else {
            Turn::IsForced
        }
    }

    /// ★ THE PICTURE TURNS TO ANOTHER REALM (F8-16a): from now on it stands in the frame `frame`, and `fold` is its first
    /// one. (With none, a login is told the realm alone, at no tick.)
    pub fn turn(
        &mut self,
        frame: FrameRef,
        authors: &[RealmId],
        fold: Option<Arc<Composed>>,
    ) -> AdvanceReport {
        self.begins(authors);
        self.origin = Some(frame.realm());
        self.frame = Some(frame);
        self.is_left = false;
        let report = AdvanceReport {
            epoch_bumped: true,
            ..AdvanceReport::default()
        };
        self.takes(authors.len(), fold, report)
    }

    /// Nothing that was composed before is a part of what comes now, so the picture starts anew (§2.7: the epoch is the
    /// client's signal to change the whole picture in one step).
    fn begins(&mut self, authors: &[RealmId]) {
        self.chain_authors = authors.to_vec();
        self.origin_epoch += 1;
        self.fold = None;
        self.last_t = None;
    }

    /// Take `fold` as the newest picture of a chain of `hops` windows, and never an older one than the last.
    fn takes(
        &mut self,
        hops: usize,
        fold: Option<Arc<Composed>>,
        mut report: AdvanceReport,
    ) -> AdvanceReport {
        let Some(fold) = fold else {
            // No common tick anywhere: the whole scene holds at its last composed picture —
            // counted per chain level, but ONLY once something was ever composed (a pre-first-
            // fold boot tick has nothing to hold; counting it would be noise, not a stall).
            if self.fold.is_some() {
                report.holds += hops as u64;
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
        self.still_waits = None;
        let fresh = fold.fresh_levels;
        report.holds += hops.saturating_sub(fresh) as u64;
        // ★ A PART THAT THE FOLD MADE AND MAKES NO MORE, UNDER THE SAME CHAIN, IS GONE (F8-16a, rule 16): its computer said
        // nothing for so long ([`View::stands_off`]).
        let before = self.fold.as_ref().filter(|_| !report.epoch_bumped);
        let before = before.map_or(0, |prev| prev.fresh_levels);
        report.dead_hops += before.saturating_sub(fresh) as u64;
        self.fold = Some(fold);
        report
    }

    /// THE DRAWN SET (LIVE since Slice C1): the newest fold's rows — exactly what the composed level and the per-tick datagram
    /// carry. Each realm stands there once, in the order of the realms: a level naming one realm twice is malformed, the
    /// client refuses it, and the picture stops (2026-09-04, the sixteenth flight).
    pub fn drawn_rows(&self) -> impl Iterator<Item = &ComposedRow> + '_ {
        self.fold.iter().flat_map(|fold| &fold.rows)
    }

    /// The drawn row of `realm`.
    #[must_use]
    pub fn drawn_row(&self, realm: RealmId) -> Option<&ComposedRow> {
        let fold = self.fold.as_ref();
        fold.and_then(|fold| composed_in(&fold.rows, realm))
    }

    /// ★ The eye in a drawn realm's own frame ([`Composed::eye_in`], F8-16a).
    #[must_use]
    pub fn eye_in(&self, realm: RealmId) -> Option<(DVec3, DVec3)> {
        self.fold.as_ref().and_then(|fold| fold.eye_in(realm))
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

/// ★ ONE STEP OF A SCENE FOR THE UNIT TESTS, as the gateway's pass takes it for a player whose own row is there: the
/// picture goes on where it stands in `origin` already, else it turns to it when it may.
#[cfg(test)]
impl ShadowScene {
    pub fn advance(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Composed>,
        tuning: &WindowTuning,
    ) -> AdvanceReport {
        self.advance_with(origin, authors, fold.map(Arc::new), tuning, &[])
    }

    /// Likewise, where the realms of `round` stand round the outermost one of `authors` and the gateway asks for them.
    pub fn advance_with(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Arc<Composed>>,
        tuning: &WindowTuning,
        round: &[RealmId],
    ) -> AdvanceReport {
        let parts = fold.as_ref().map_or(0, |fold| fold.fresh_levels);
        let lacks = Lacks {
            parts: authors.iter().skip(parts).chain(round).copied().collect(),
            is_open: false,
        };
        if self.origin == Some(origin) {
            self.swap_waits = None;
            return self.go_on(authors, fold, tuning, &lacks, &Spoken::default());
        }
        let whole = fold.as_ref().filter(|_| !self.shows_more_than(&lacks));
        let coming = Coming {
            newest: fold.as_ref().map(|fold| fold.at),
            from: whole.map(|fold| self.last_t.map_or(fold.at, |last| last.min(fold.at))),
        };
        let turn = self.turns_now(origin, coming, tuning);
        if turn == Turn::Waits {
            return AdvanceReport {
                swap_deferred: true,
                ..AdvanceReport::default()
            };
        }
        let frame = vd_core::pose::frame_for_realm(origin, None).expect("a realm with a frame");
        let mut report = self.turn(frame, authors, fold);
        report.swap_forced = turn == Turn::IsForced;
        report
    }
}

impl Composed {
    /// ★ WHETHER THIS PICTURE HAS `realm`, BY NO NEWER WORD than the last one of `stay` (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17). Of
    /// the same computer each other word of that stay is older, because that one is its last. (What nobody says again counts as new all the time,
    /// so the ticks alone do not tell it.)
    ///
    /// **Example.** A shuttle lands in a carrier, whose computer names it in the hangar and then hangs for good. After a second and a half the
    /// hangar's word is let go of. The shuttle is out with the hangar, and it does not fly beside the carrier by the word from before it landed.
    ///
    /// ★ FOR A NEXT PICTURE OF TICK `at`, A WORD OF A LATER TICK IS NO NEWER ONE (F45; FOUND by a story of the second cast): the next picture is of an
    /// earlier tick than this one where a player comes to a computer that is later. The realm was there in that later tick, so in this one it
    /// was on its way. **Example.** A freighter flies out of System 7, and a player in the galaxy has it in the picture of tick 107, by the galaxy's
    /// word. The player flies into System 7, whose computer says tick 106 yet. The freighter is in that picture, where System 7 said it last.
    /// Before, it was out for one picture.
    ///
    /// ★ A WORD OF THE SAME COMPUTER FROM BEHIND THE STAY IS OF A LATER ONE (F48; FOUND by a wide run of the stories): the thing came back since, and
    /// where it was at the end of that stay says nothing of where it is now. It is out until the window hears where it is. (A client keeps what one
    /// picture lacks, and draws it on between the pictures round that one.) **Example.** A shuttle docks into a carrier and takes off again. In that
    /// moment a player lands on a planet, whose window lost the first word about the shuttle. Before, the shuttle stood for one picture where it would
    /// have been without the carrier.
    #[must_use]
    pub fn had(&self, realm: RealmId, stay: Stay, at: UniverseTick) -> bool {
        let Stay { parent, said, out } = stay;
        let row = composed_in(&self.rows, realm);
        row.is_some_and(|row| {
            if row.parent == Some(parent) {
                row.said < out
            } else {
                (said > row.said) | (row.said > at)
            }
        })
    }
}

impl Composed {
    /// Each realm that this picture has: those with a row of their own in their order, and then those of the way up.
    pub(crate) fn realms(&self) -> impl Iterator<Item = RealmId> + '_ {
        let rows = self.rows.iter().map(|row| row.realm);
        rows.chain(self.chain_frames.iter().map(|frame| frame.realm()))
    }

    /// ★ Those of `realms`, which stand in their order, that this picture has (F8-17b, rule (q)): each with a row of its own, or as one of the way up, so a player is in it.
    #[must_use]
    pub fn those_of(&self, realms: &[RealmId]) -> Vec<RealmId> {
        let (of_rows, of_realms) = (|i: usize| self.rows[i].realm, |i: usize| realms[i]);
        let rows = Listed {
            count: self.rows.len(),
            at: &of_rows,
        };
        let named = Listed {
            count: realms.len(),
            at: &of_realms,
        };
        let mut both = in_both(rows, named);
        let up = self.chain_frames.iter().map(|frame| frame.realm());
        both.extend(up.filter(|realm| realms.binary_search(realm).is_ok()));
        both
    }

    /// ★ WHETHER THIS PICTURE HAS SOMEBODY IN `realm` (F8-17b, rule (o), ruling PH83; the step 1 plan's §3.128): one of its rows stands there, or the realm is
    /// one of the way up, so a player is in it.
    ///
    /// **Example.** A pilot steps out of a carrier into the galaxy, right after the carrier came there. The pilot's last picture was drawn in the carrier,
    /// with a shuttle beside the pilot. The next one goes on from it, and the shuttle is in it.
    #[must_use]
    pub fn has_somebody_in(&self, realm: RealmId) -> bool {
        let is_of_the_way = self.chain_frames.iter().any(|frame| frame.realm() == realm);
        self.holders.binary_search(&realm).is_ok() | is_of_the_way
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
    use vd_wire::held::ListEntry;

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
    pub(super) fn tuning() -> WindowTuning {
        WindowTuning::derive(2, TEST_TICK_HZ) // beats of 2 ticks ⇒ span/ttl 5, one tick late, ten levels silent
    }

    /// No note says where a realm went.
    fn nowhere(_: RealmId, _: UniverseTick) -> Option<Went> {
        None
    }

    /// What a gateway knows beside the words where the orchestrator said nothing. The picture before had each realm, and somebody in it.
    pub(super) fn nothing_beyond(spoken: &Spoken) -> Beyond<'_> {
        Beyond {
            spoken,
            went: &nowhere,
            last: Last(None),
        }
    }

    /// Of two ways up, the one whose window opened first.
    fn by_opening(_: RealmId, way: &[ChainHop]) -> std::cmp::Reverse<WindowId> {
        std::cmp::Reverse(way[0].window)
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
            ing.list_digest(WindowScope::Occupants),
            None,
            "nothing held is not a digest over nothing"
        );
        ing.ingest_whole_roster(vec![stat], T);
        // ...and once a roster is held, the digest is Some, so the two cases really are distinct.
        let held = ing.list_digest(WindowScope::Occupants);
        // It is the SAME number the shard makes. Two spellings of one number would
        // make every keep-alive re-send the whole roster, which is the cost this removes.
        let of_one: ListDigest = [ListEntry::row(&stat)].into_iter().collect();
        assert_eq!(held, Some(of_one.number()), "a held roster has a digest");
        // (A looker's window holds a list of its own, and none came.)
        let own = WindowScope::Child(RealmId::Planet(43));
        assert_eq!(ing.list_digest(own), None);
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
        ing2.ingest_whole_roster(vec![stale], T);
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
        ing3.ingest_whole_roster(vec![stat], T);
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
        ingest.ingest_whole_roster(vec![stat, older], T);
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
        // F8-16a, rule 16: the client draws 2.4 ticks behind at 20 Hz and 6 at 50 Hz, and the next word comes one tick later.
        assert_eq!((t.late_ticks, t.silent_ttl_ticks), (1, 42));
        assert_eq!(WindowTuning::derive(25, 50).late_ticks, 5);
        assert_eq!(WindowTuning::derive(5, 5).late_ticks, 0);
        let overlaps = [(10, 20), (25, 50), (30, 60)];
        let overlaps = overlaps.map(|(beat, hz)| WindowTuning::derive(beat, hz).overlap_ticks);
        assert_eq!(overlaps, [3, 8, 9]);
    }

    /// ★ G-ORDER-OF-THE-BOUNDS (F8-17b, the overlap of two computers as a time, ruling PH83; the step 1 plan's §3.128): AT EACH RATE THE BOUNDS STAND IN ONE ORDER, with the
    /// game's beat of half a second. The rules lean on it:
    /// - two pictures overlap for longer than a picture waits for a late computer, so the client finds a tick that both show;
    /// - an overlap is no longer than a beat, a beat than a hold, a hold than a look's life, and that one than a silence;
    /// - ★ and a realm remembers its levels for a beat longer than an inside lives. So where somebody left it, the levels before that are there for as long as anybody asks whether a
    ///   list let go of that one a moment before ([`View::shows_who_is_in`]).
    ///
    /// PREDICTED: PASSES. (FOUND by the stories, whose beat was a tenth of a second then: shorter than the overlap at fifty ticks a second.)
    #[test]
    fn g_order_of_the_bounds_at_each_rate() {
        let wrong = (1..=60).filter(|hz: &u32| {
            let beat = u64::from(hz / 2).max(1);
            let t = WindowTuning::derive(beat, *hz);
            let order = [
                t.overlap_ticks,
                beat,
                t.hold_ttl_ticks,
                t.look_ttl_ticks,
                t.silent_ttl_ticks,
            ];
            let remembers = t.silent_ttl_ticks - t.look_ttl_ticks > t.overlap_ticks;
            !(order.is_sorted() & (t.late_ticks < t.overlap_ticks) & remembers)
        });
        assert_eq!(wrong.collect::<Vec<_>>(), Vec::<u32>::new());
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
    /// cure: FAILS from a gap of 22 ticks at 20 Hz (21 ticks with no level) and of 52 ticks at 50 Hz (51 ticks). (★ RESTATED
    /// by F8-16a: a ring holds two levels before its span, and the inside one more before the window's first one.)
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
            let is_bare = |tick: &UniverseTick| {
                let relayed = ingest.relay_level_at(child, *tick);
                relayed.is_none_or(|(at, _)| at > *tick)
            };
            ingest.ticks().filter(is_bare).count()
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
                moving.insides[&child].ticks().count(),
            )
        };
        assert_eq!(
            [read(10, 20), read(25, 50)],
            [(None, None, 24), (None, None, 54)],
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

    /// ★ G-AGE, WHO LEFT LONG AGO IS FORGOTTEN (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F38; written after a control showed that no
    /// gate held the second half; a guard, PREDICTED to pass). In each tick another ship is in System 7, and the one of the tick before left.
    /// System 7's own window, and the ring of what the galaxy relays of its inside, know who left with the last twenty ticks, and nobody
    /// of before that.
    ///
    /// **Example.** Ten thousand ships fly through System 7 in one hour. The gateway holds the last words of those that left in the last four
    /// seconds.
    #[test]
    fn g_age_who_left_long_ago_is_forgotten() {
        let mut skies = Skies::default();
        for at in 100..=160 {
            skies.near_says(at, &[at]);
            skies.galaxy_says(at, &[]);
            skies.galaxy_relays(Skies::NEAR, at, &[at]);
        }
        let relayed = skies.round.inside_of(Skies::NEAR);
        let relayed = relayed.expect("the galaxy relays System 7's inside");
        let left = |words: &Words| {
            let left = words.left_until(UniverseTick(u64::MAX), Whom::Each);
            left.count() as u64
        };
        let known = [left(&skies.near.words), left(relayed)];
        assert_eq!(known, [2 * tuning().silent_ttl_ticks; 2]);
    }

    /// ★ G-FENCE-GOES (F8-17b, ruling PH86; FOUND by a reader; written before its run): the galaxy's window hears in each tick of another ship, by the ship's own words:
    /// of what stands in it, or of its look. No ship says a second word.
    /// - While a word of a ship is held, a word of an older computer of that ship is refused.
    /// - The window holds the fences of the ships whose words it holds, and no other one: as many as a look has levels, and one more.
    ///
    /// PREDICTED on the text before: FAILS (it holds the fences of all sixty).
    ///
    /// **Example.** A gateway stands for a month, and always one of its players floats between the stars. A million ships fly past in that time.
    #[test]
    fn g_fence_goes_with_the_last_word_of_its_realm() {
        let t = tuning();
        let life = t.look_ttl_ticks;
        let mut ingest = WindowIngest::default();
        let held = |ingest: &WindowIngest| ingest.relay_fence.keys().copied().collect::<Vec<_>>();
        let ship = RealmId::Area;
        for at in 100..160 {
            let (new, now) = (ship(at), UniverseTick(at));
            assert_eq!(
                ingest.ingest_frame(level(now, None, vec![]), &t),
                Ingested::Applied
            );
            assert!(ingest.admit_relay_fence(new, vd_core::Fence(4)));
            if at % 2 == 0 {
                assert!(ingest.ingest_relay_level(new, now, Vec::new(), &t));
            } else {
                let look = BodyStmt::SelfLook { bag: vec![1] };
                assert!(ingest.ingest_body(new, &look, now));
            }
            let _ = ingest.prune_stale(&t);
            let speak: Vec<RealmId> = (100.max(at - life)..=at).map(ship).collect();
            for heard in &speak {
                let is_older = !ingest.admit_relay_fence(*heard, vd_core::Fence(3));
                assert!(is_older, "tick {at}: {heard:?} has a newer computer");
            }
            assert_eq!(held(&ingest), speak, "tick {at}");
        }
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
            window.ingest_whole_roster(Vec::new(), UniverseTick(100));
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

    /// ★ G-SETTLED (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 15; written after a control showed that no gate
    /// held it): a new way up speaks for itself once its window said who stands still, and four levels (an old picture is
    /// waited for three ticks here). Of the levels only those behind the old way's last word count.
    ///
    /// **Example.** A hull flies out of System 7 with its pilot. The galaxy's window round the hull says four levels, and its
    /// list of the star systems is still on its way. System 7's window stays the pilot's way up until the list came.
    #[test]
    fn g_settled_a_window_speaks_for_itself_after_its_opening_and_some_levels() {
        let tuning = tuning();
        let mut window = WindowIngest::default();
        for at in 100..=103 {
            let says = level(UniverseTick(at), None, vec![]);
            assert_eq!(window.ingest_frame(says, &tuning), Ingested::Applied);
        }
        assert!(!window.is_settled(None, &tuning), "who stands still?");
        window.ingest_whole_roster(Vec::new(), UniverseTick(100));
        assert!(window.is_settled(None, &tuning));
        let since = [99, 100].map(|at| window.is_settled(Some(UniverseTick(at)), &tuning));
        assert_eq!(since, [true, false]);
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
        // Advancing the head trims the tail out of the span (head 18, span 5 ⇒ floor 13), ★ but for the last two levels
        // before it (CORRECTED by F8-16a, rule 16: a silence has a word on each side, and a thing that is gone behind it a
        // turn; before, the ticks 11 and 12 went too).
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(18), None, vec![]), &t),
            Ingested::Applied
        );
        let held = |ingest: &WindowIngest| ingest.ticks().map(|at| at.0).collect::<Vec<u64>>();
        assert_eq!(held(&ingest), [11, 12, 18]);
        for at in 19..=23 {
            let _ = ingest.ingest_frame(level(UniverseTick(at), None, vec![]), &t);
        }
        assert_eq!(held(&ingest), [12, 18, 19, 20, 21, 22, 23]);
    }

    /// ★ G-SILENCE, A SILENCE HAS A WORD ON EACH SIDE (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124
    /// item 3b, rule 16; FOUND by the story whose hulls turn; written before its run). A star system says the ticks 96 to
    /// 100 and then 112. In it a ship flies at 2 m/s and turns by 30° a second, and a planet stood still up to tick 101,
    /// as a statement of tick 102 says. (★ RESTATED: it was tick 104. The notes of who left live ten ticks here, so the tick
    /// 102 is the last one that they forget at tick 112: the word of tick 100 still knows the planet, because it is held.) A
    /// hull stands in it too, and the word of the hull's inside of tick 112 comes before
    /// the star system's own. For each tick the gate reads which word speaks for the star system and which for the inside,
    /// whether the planet is there, and where the ship stands and how it faces:
    /// - the word of tick 100 up to tick 106: the next one is more than one hold off (five ticks here);
    /// - the word of tick 112 from tick 107 on: it is nearer;
    /// - before tick 96 the first one;
    /// - the planet stands for as long as the word of tick 100 speaks. (★ RESTATED by F8-17b, stage S5, ruling PH83: it was out from tick 102 on. No level before the one of
    ///   tick 112 says where it is now, so nobody knows it: [`crate::still`].)
    ///
    /// The ship stands and faces as in the world, to the last bits. PREDICTED on the text before: FAILS at the first read
    /// behind the silence (tick 112 spoke for the inside at once, and for the star system from its own word on).
    ///
    /// **Example.** The galaxy's computer hangs for half a second, and the line of a pilot's own hull is late. A ship that
    /// turns in System 8 faces the same way before and behind that half second as if nothing had hung.
    #[test]
    fn g_silence_a_silence_has_a_word_on_each_side() {
        let t = tuning();
        let (ship, planet_7, inside_of) =
            (RealmId::Area(3), RealmId::Planet(7), RealmId::Station(4));
        let area = FrameRef::AreaLocal {
            planet_seed: 7,
            area_seed: 3,
        };
        let (goes, turns) = (DVec3::X * 2.0, DVec3::Y * 30.0_f64.to_radians());
        let stands = |at: u64| {
            let secs = (at as f64 - 100.0) / f64::from(TEST_TICK_HZ);
            let place = DVec3::Z * 40.0 + goes * secs;
            (place, kinematics::turned(DQuat::IDENTITY, turns, secs))
        };
        let says = |at: u64| {
            let (place, orient) = stands(at);
            let mut row = row(ship, area, sys(), place, UniverseTick(at));
            row.pose.vel = goes;
            row.pose.orient = orient;
            level(UniverseTick(at), None, vec![row])
        };
        let mut window = WindowIngest::default();
        let still = row(planet_7, planet(), sys(), DVec3::X * 5.0, UniverseTick(90));
        window.ingest_whole_roster(vec![still], UniverseTick(90));
        for at in 96..=100 {
            let _ = window.ingest_frame(says(at), &t);
            assert!(window.ingest_relay_level(inside_of, UniverseTick(at), Vec::new(), &t));
        }
        window.ingest_whole_roster(Vec::new(), UniverseTick(102));
        // (The tick, the star system's word for it, the inside's, whether the planet is there.)
        let reads = |window: &WindowIngest, ticks: std::ops::RangeInclusive<u64>| {
            let read = ticks.map(|at| {
                let tick = UniverseTick(at);
                let level = window.level_for(tick, None, &t);
                let level = level.expect("the window holds levels");
                let roster = window.roster_of(&level, &t);
                let (place, facing) = stands(at);
                let pose = roster.row_of(ship).expect("the ship is there").pose;
                let askew = (facing.inverse() * pose.orient).xyz().length() * 2.0;
                assert!(pm(&pose).distance(place) < 1.0e-12, "tick {at}: {pose:?}");
                assert!(askew < 1.0e-12, "tick {at}: askew by {askew}");
                let word = window.word_for(tick, &t).expect("the window holds levels");
                let inside = window.relayed_of(inside_of, tick, &t);
                let inside = inside.expect("the inside is there").level.at;
                (at, word.0, inside.0, roster.row_of(planet_7).is_some())
            });
            read.collect::<Vec<(u64, u64, u64, bool)>>()
        };
        let first = [93, 94, 95, 96].map(|at| (at, 96, 96, true));
        assert_eq!(reads(&window, 93..=96), first);
        let gone_on = |to: u64| (100..=to).map(|at| (at, 100, 100, true));
        // The inside's word behind the silence is there, and the star system's own is not.
        assert!(window.ingest_relay_level(inside_of, UniverseTick(112), Vec::new(), &t));
        assert_eq!(reads(&window, 100..=111), gone_on(111).collect::<Vec<_>>());
        let _ = window.ingest_frame(says(112), &t);
        let behind = (107..=113).map(|at| (at, 112, 112, false));
        let both: Vec<_> = gone_on(106).chain(behind).collect();
        assert_eq!(reads(&window, 100..=113), both);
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
                child: RealmId::System(7),
                author: RealmId::System(7),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(2),
                child: RealmId::System(7),
                author: GALAXY,
                confirmed: true,
            },
        ]
    }

    #[test]
    fn the_chain_derives_leaf_first_from_confirmed_hops_only() {
        let chain = derive_chain(RealmId::System(7), &Catalog::of(&catalog()), &by_opening);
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
            derive_chain(RealmId::System(7), &Catalog::of(&rows), &by_opening)
                .hops
                .len(),
            1
        );
        // No own-level window ⇒ empty chain (the login race withholds the composed feed).
        assert_eq!(
            derive_chain(RealmId::Planet(9), &Catalog::of(&rows), &by_opening),
            Chain::default()
        );
    }

    /// ★ WHERE TWO WINDOWS ANSWER, THE ONE THAT OPENED FIRST DOES (F8-15c, the step 1 plan's §3.120 item 3 (a)). For
    /// some ticks a realm's next computer is open beside the one before it. The older window answers until it closes,
    /// so no picture jumps between the two; a hop that is not confirmed answers for nobody.
    #[test]
    fn where_two_windows_answer_the_one_that_opened_first_does() {
        let chain_of = |rows: &[CatalogRow]| -> Vec<WindowId> {
            let chain = derive_chain(RealmId::System(7), &Catalog::of(rows), &by_opening);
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
                child: RealmId::System(1),
                author: RealmId::System(1),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(2),
                child: RealmId::System(1),
                author: RealmId::System(2),
                confirmed: true,
            },
            CatalogRow {
                window: WindowId(3),
                child: RealmId::System(2),
                author: RealmId::System(1),
                confirmed: true,
            },
        ];
        let chain = derive_chain(RealmId::System(1), &Catalog::of(&rows), &by_opening);
        assert!(chain.cycled);
        assert_eq!(chain.hops.len(), 2, "truncated AT the repeated author");
    }

    /// ★ G-RING-IS-NO-WAY (F8-16a, rule 15; a remark of the last review; the red run first): two realms each say that they hold the other
    /// one, and a third realm holds one of them too. The ring is no way up: the chain goes on through the third realm, whichever of the
    /// two windows opened first. Where each way is a ring, the chain ends there. Both are counted. RUN before the cure: the judge got a
    /// way with no realm in it and read its first one, so the test ended with "index out of bounds". In the game that ends the gateway's
    /// program, with all of its players.
    ///
    /// **Example.** Two ships each say that the other one stands in their hangar, and System 7 has one of them. Nobody knows an order of
    /// words that brings this, because a ship goes only into a realm that it fits in. The pilot of the other ship still sees System 7.
    #[test]
    fn g_ring_is_no_way_up_and_no_judge_hears_of_it() {
        let [here, there, space] = [1, 2, 7].map(RealmId::System);
        let chain_of = |ways: &[(u64, RealmId)]| {
            let above = ways
                .iter()
                .map(|(window, author)| (*window, there, *author));
            let below = [(1, here, here), (2, here, there)];
            let rows = below.into_iter().chain(above);
            let rows = rows.map(|(window, child, author)| CatalogRow {
                window: WindowId(window),
                child,
                author,
                confirmed: true,
            });
            let catalog = Catalog::of(&rows.collect::<Vec<_>>());
            let chain = derive_chain(here, &catalog, &by_opening);
            let hops = chain.hops.iter().map(|hop| hop.window.0);
            (hops.collect::<Vec<_>>(), chain.cycled)
        };
        assert_eq!(chain_of(&[(3, space)]), (vec![1, 2, 3], false));
        assert_eq!(chain_of(&[(3, here), (4, space)]), (vec![1, 2, 4], true));
        assert_eq!(chain_of(&[(3, space), (4, here)]), (vec![1, 2, 3], true));
        assert_eq!(chain_of(&[(3, here), (4, here)]), (vec![1, 2], true));
    }

    /// ★ REWRITTEN by F8-16a (rule 16): a window that is late is a part of the picture, by its last word. The run stops at
    /// the first window that says nothing yet, or that was silent for too long.
    #[test]
    fn the_fresh_prefix_is_the_longest_leaf_first_run_of_windows_that_speak() {
        let t = tuning();
        let says = |ticks: &[u64]| {
            let mut ingest = WindowIngest::default();
            for tick in ticks {
                let _ = ingest.ingest_frame(level(UniverseTick(*tick), None, vec![]), &t);
            }
            ingest
        };
        let (leaf, parent, grand) = (says(&[10, 11, 12]), says(&[10, 11]), says(&[9]));
        // All three: the grandparent's last word is of tick 9, and it goes on to the newest leaf∩parent stamp.
        assert_eq!(
            fresh_prefix(&[&leaf, &parent, &grand], &Spoken::default(), &t),
            (3, Some(UniverseTick(11)))
        );
        // One whose first level is some ticks ahead goes back to the leaf's newest one.
        let ahead = says(&[12 + t.hold_ttl_ticks]);
        assert_eq!(
            fresh_prefix(&[&leaf, &ahead], &Spoken::default(), &t),
            (2, Some(UniverseTick(12)))
        );
        // One that is farther ahead, or that says no level, ends the run.
        for other in [says(&[13 + t.hold_ttl_ticks]), says(&[])] {
            assert_eq!(
                fresh_prefix(&[&leaf, &other, &grand], &Spoken::default(), &t),
                (1, Some(UniverseTick(12)))
            );
        }
        // Leaf alone: its own newest.
        let prefix = |levels: &[&WindowIngest]| fresh_prefix(levels, &Spoken::default(), &t);
        assert_eq!(prefix(&[&leaf]), (1, Some(UniverseTick(12))));
        // Full agreement: the shared newest.
        assert_eq!(prefix(&[&leaf, &parent]), (2, Some(UniverseTick(11))));
        // An empty leaf (or an empty slice): nothing to fold.
        assert_eq!(prefix(&[]), (0, None));
        assert_eq!(prefix(&[&WindowIngest::default()]), (0, None));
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
            nothing_beyond(&Spoken::default()),
            &tuning(),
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
            nothing_beyond(&Spoken::default()),
            &tuning(),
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
                nothing_beyond(&Spoken::default()),
                &t,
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
            nothing_beyond(&Spoken::default()),
            &tuning(),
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
        parent.ingest_whole_roster(vec![parked], t0);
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
    /// verdict names and that the level does not state itself. (Without a verdict: each one.) ★ And of those that the level states itself the ones that the verdict
    /// names (RESTATED by stage S6 of F8-17b, rule (q): before, all of them).
    fn merge_static(
        level: &WindowLevel,
        statics: &[RealmSnap],
        members: Option<&[RealmId]>,
    ) -> Vec<RealmSnap> {
        let is_named = |realm: RealmId| members.is_none_or(|members| members.contains(&realm));
        let movers = level.rows.iter().filter(|row| is_named(row.realm));
        let mut rows: Vec<RealmSnap> = movers.copied().collect();
        for s in statics {
            let mut stated = level.rows.iter().chain(&rows);
            if is_named(s.realm) & !stated.any(|r| r.realm == s.realm) {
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
                window.ingest_whole_roster(statics.clone(), T);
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
                // (One that moves out of range is in no picture, and its row says where its inside would stand.)
                let absent = (0..10).map(RealmId::Planet);
                let absent = absent.filter(|r| older.iter().all(|row| row.realm != *r));
                let absent = absent.filter(|r| movers.iter().all(|row| row.realm != *r));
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
        ing.ingest_whole_roster(vec![named, gone], T);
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
        ing.ingest_whole_roster(vec![named, gone], later);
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
        window.ingest_whole_roster(vec![parked(43), parked(44)], T);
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
        window.ingest_whole_roster(vec![parked(43), parked(44)], T);
        assert_eq!(stands(&window), []);
    }

    /// ★ G-VERDICT-HEALS (F8-15e part (d); RESTATED by F8-17b, stage S4t: before, a realm left that three lists in a row did not name): nobody said that a ship
    /// left. The star system's computer started again under its own number in that moment, and its new life does not know what the older one had
    /// said. It says the whole list, and at the end of it the ship leaves the picture; its moment of leaving counts as with any other one. Nobody else is
    /// out for a moment.
    #[test]
    fn g_verdict_heals_a_realm_that_a_whole_list_leaves_out_has_left() {
        let (ship, third) = (RealmId::Ship(vd_core::EntityId(5)), RealmId::Planet(3));
        let second = RealmId::Planet(2);
        let named = |window: &WindowIngest| {
            [ship, third, second].map(|realm| is_drawn(realm, &[], &[window]))
        };
        let lookers = WindowScope::Child(RealmId::Planet(1));
        let ends = |window: &mut WindowIngest| window.ingest_static_rows(Vec::new(), T, &tuning());
        let mut window = WindowIngest::default();
        window.ingest_membership(&[], &[]);
        window.ingest_membership(&[ship, third], &[]);
        assert_eq!(window.list_digest(lookers), None);
        ends(&mut window);
        let of = |realms: &[RealmId]| -> ListDigest {
            realms.iter().map(|realm| ListEntry::name(*realm)).collect()
        };
        let number = |realms: &[RealmId]| Some(of(realms).number());
        assert_eq!(window.list_digest(lookers), number(&[third, ship]));
        let looks = window.looks_rev();
        window.ingest_membership(&[], &[]);
        assert_eq!(named(&window), [true, true, false]);
        window.ingest_membership(&[third, second], &[]);
        assert_eq!(named(&window), [true, true, true]);
        assert_eq!(window.let_go.len(), 0);
        ends(&mut window);
        assert_eq!(named(&window), [false, true, true]);
        assert_eq!(window.let_go.keys().collect::<Vec<_>>(), [&ship]);
        assert_eq!(window.looks_rev(), looks + 2);
        assert_eq!(window.list_digest(lookers), number(&[second, third]));
        // A whole list can name nobody.
        window.ingest_membership(&[], &[]);
        ends(&mut window);
        assert_eq!(named(&window), [false; 3]);
        assert_eq!(window.list_digest(lookers), Some(0));
        ends(&mut window);
        assert_eq!(window.looks_rev(), looks + 3, "an end with no beginning");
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
            .map(|(level, window)| Roster {
                at: level.at,
                said: level.at,
                hop: level.hop.as_ref(),
                rows: &level.rows,
                on: None,
                still: window.map_or(&crate::still::NOBODY, |w| &w.still),
                range: window.map_or(&crate::in_range::OPEN, |w| &w.range),
                rim: view::Rim::of_nobody(),
            })
            .collect()
    }

    /// The view of each window, where each one holds both halves.
    fn views<'a>(windows: &[&'a WindowIngest]) -> Vec<View<'a>> {
        windows.iter().map(|window| window.view()).collect()
    }

    /// ★ G-TWO-HALVES (F8-17b, rule (n), ruling PH83; the step 1 plan's §3.128): what `asks` says of the views of these windows, where each window holds
    /// both halves; AND IT SAYS THE SAME where each half stands in a window of its own ([`WindowIngest::halves`]). So each fold and each question of
    /// these tests is asked twice. It FAILS where a question asks the wrong half.
    ///
    /// **Example.** The list of who is in range is the looker's. A picture that read it of the realm's half would show each ship that is parked
    /// round the home planet to a pilot who has three of them in range.
    pub(super) fn both_ways<T: PartialEq + std::fmt::Debug>(
        windows: &[&WindowIngest],
        asks: impl Fn(&[View<'_>]) -> T,
    ) -> T {
        let halves: Vec<[WindowIngest; 2]> = windows.iter().map(|w| w.halves()).collect();
        let parted = halves.iter().map(|[own, said]| View::new(own, said));
        let parted: Vec<View<'_>> = parted.collect();
        let whole = asks(&views(windows));
        let halves = crate::tally::uncounted(|| asks(&parted));
        assert_eq!(halves, whole, "[G-TWO-HALVES]");
        whole
    }

    // ★ These tests speak of windows that hold both halves. So each step of the fold that takes views stands here once more under its own name, for
    // windows.

    #[allow(clippy::too_many_arguments)]
    fn compose_in(
        origin: RealmId,
        origin_frame: FrameRef,
        t: UniverseTick,
        authors: &[RealmId],
        rosters: &[Roster<'_>],
        prefix: usize,
        windows: &[&WindowIngest],
        sky_frame: Option<FrameRef>,
        beyond: Beyond<'_>,
        tuning: &WindowTuning,
    ) -> Composed {
        both_ways(windows, |views| {
            super::compose_in(
                origin,
                origin_frame,
                t,
                authors,
                rosters,
                prefix,
                views,
                sky_frame,
                beyond,
                tuning,
            )
        })
    }

    fn fresh_prefix(
        windows: &[&WindowIngest],
        spoken: &Spoken,
        tuning: &WindowTuning,
    ) -> (usize, Option<UniverseTick>) {
        both_ways(windows, |views| super::fresh_prefix(views, spoken, tuning))
    }

    fn meeting_tick(
        windows: &[&WindowIngest],
        limit: Option<UniverseTick>,
        tuning: &WindowTuning,
    ) -> Option<UniverseTick> {
        both_ways(windows, |views| super::meeting_tick(views, limit, tuning))
    }

    /// The two bags that a picture makes the look of a realm from: its own one, and the charter that its parent stated about it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    struct LookSources {
        own: Arc<Look>,
        charter: Option<Arc<Look>>,
    }

    fn look_sources(
        realm: RealmId,
        authors: &[RealmId],
        windows: &[&WindowIngest],
    ) -> Option<LookSources> {
        both_ways(windows, |views| {
            let own = super::stated_look(realm, authors, views);
            let charter = super::stated_charter(realm, views);
            own.map(|(_, own)| LookSources {
                own: Arc::clone(own),
                charter: charter.map(|(_, charter)| Arc::clone(charter)),
            })
        })
    }

    fn scene_bag(realm: RealmId, authors: &[RealmId], windows: &[&WindowIngest]) -> Vec<u8> {
        both_ways(windows, |views| super::scene_bag(realm, authors, views))
    }

    fn composed_look(realm: RealmId, windows: &[&WindowIngest]) -> Option<Vec<u8>> {
        both_ways(windows, |views| super::composed_look(realm, views))
    }

    fn is_drawn(realm: RealmId, authors: &[RealmId], windows: &[&WindowIngest]) -> bool {
        both_ways(windows, |views| super::is_drawn(realm, authors, views))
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

    pub(super) fn one_row(realm: RealmId, stratum: usize, t: UniverseTick) -> ComposedRow {
        ComposedRow {
            parent: None,
            realm,
            frame: sys(),
            pose: StampedPose::at_rest(sys(), DVec3::X, t),
            stratum,
            said: t,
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
        // A chain EXTENSION under the same origin: the epoch bumps, and the tick goes on (the same origin
        // frame — still comparable).
        let wider = vec![RealmId::System(7), GALAXY, RealmId::System(3)];
        let r = scene.advance(
            RealmId::System(7),
            &wider,
            Some(folded(UniverseTick(102), 3, vec![])),
            &t,
        );
        assert!(r.epoch_bumped);
        assert_eq!(scene.origin_epoch, 2);
        assert_eq!(scene.newest(), Some(UniverseTick(102)));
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

    /// ★ A PICTURE IS ITS NEWEST FOLD AND NOTHING BESIDE IT (F8-15c: the sessions of one realm share one fold; REWRITTEN by
    /// F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b). The chain loses the galaxy, and with it the part that the
    /// galaxy says leaves the picture in the same step, under another epoch: no part is held. (It never comes to that while
    /// the galaxy is needed: rules 15 to 17.) Under one chain, a computer that is silent for too long takes its part along,
    /// and that is counted. A picture that comes back whole points at its new fold.
    #[test]
    fn a_picture_is_its_newest_fold_and_nothing_beside_it() {
        let t = tuning();
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7), GALAXY];
        let planet_at = |t| one_row(RealmId::Planet(7), 0, t);
        let far_at = |t| one_row(RealmId::System(9), 1, t);
        let mut show = |chain: &[RealmId], at: u64, whole: bool| {
            let at = UniverseTick(at);
            let far = whole.then(|| far_at(at));
            let rows = std::iter::once(planet_at(at)).chain(far).collect();
            let fold = Arc::new(folded(at, 1 + usize::from(whole), rows));
            let shown = Some(Arc::clone(&fold));
            let report = scene.advance_with(RealmId::System(7), chain, shown, &t, &[]);
            assert!(
                scene
                    .fold
                    .as_ref()
                    .is_some_and(|own| Arc::ptr_eq(own, &fold))
            );
            let drawn: Vec<ComposedRow> = scene.drawn_rows().cloned().collect();
            assert_eq!(drawn, fold.rows);
            let far = scene.drawn_row(RealmId::System(9)).cloned();
            assert_eq!(far, whole.then(|| far_at(at)));
            assert_eq!(scene.drawn_row(RealmId::System(3)), None);
            (report.epoch_bumped, report.holds, report.dead_hops)
        };
        assert_eq!(show(&authors, 100, true), (true, 0, 0));
        assert_eq!(show(&authors[..1], 101, false), (true, 0, 0));
        assert_eq!(show(&authors, 102, true), (true, 0, 0));
        assert_eq!(show(&authors, 103, false), (false, 1, 1));
        assert_eq!(show(&authors, 104, false), (false, 1, 0));
        assert_eq!(show(&authors, 105, true), (false, 0, 0));
        assert_eq!(ShadowScene::default().drawn_row(RealmId::System(9)), None);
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
        assert!(scene.fold.is_none());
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
        let charter = a_charter;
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

    /// A planet's charter with the gravity `g`.
    fn a_charter(g: u32) -> vd_core::look::BodyCharter {
        vd_core::look::BodyCharter {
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
        }
    }

    /// ★ G-NEWEST-LOOK (F8-17b, ruling PH83; the step 1 plan's §3.128, F49; written before the cure; FOUND by the comparison of the two gateways'
    /// pictures): OF TWO WINDOWS THAT HOLD A LOOK OF ONE REALM THE NEWEST STATEMENT SPEAKS, in whatever order the windows stand. The same for
    /// what the parent states of it. PREDICTED on the text before: FAILS where the nearer window holds the older one.
    ///
    /// **Example.** A carrier flies out of System 7 into the galaxy, and there it opens its hangar, so it looks another way. A pilot in
    /// System 7 sees it still. System 7's words stand first in the pilot's way up, and they hold how the carrier looked at tick 60, for a
    /// second and a half. Before, the hangar was shut in the pilot's picture for that long, and open for a pilot who had just come.
    #[test]
    fn g_newest_look_of_two_windows_the_newest_statement_speaks() {
        let realm = RealmId::Planet(7);
        let charter = |t_eq_mk: u32| {
            let charter = vd_core::look::BodyCharter {
                t_eq_mk,
                ..a_charter(9_818)
            };
            vd_core::look::charter_bag(&charter)
        };
        let window = |at: u64, look: u8, t_eq_mk: u32| {
            let mut window = WindowIngest::default();
            let bag = vd_core::look::look_bag(&vd_core::geometry::Boundary::Shell {
                r: 1.0e3 + f64::from(look),
            });
            let stated = [
                BodyStmt::SelfLook { bag },
                BodyStmt::Charter {
                    bag: charter(t_eq_mk),
                },
            ];
            for stmt in stated {
                assert!(window.ingest_body(realm, &stmt, UniverseTick(at)));
            }
            window.ingest_membership(&[realm], &[]);
            window
        };
        let (older, newer) = (window(60, 1, 255_001), window(70, 2, 255_002));
        let looks = |windows: &[&WindowIngest]| {
            let bag = scene_bag(realm, &[], windows);
            let size = vd_core::look::look_of(&bag).map(|look| look.finite_extent());
            let warm = vd_core::look::charter_of_bag(&bag).map(|own| own.map(|own| own.t_eq_mk));
            let from = look_sources(realm, &[], windows).expect("a look");
            assert_eq!(composed_look(realm, windows), Some(bag));
            let warm_from = from.charter.map(|look| look.bag().to_vec());
            assert_eq!(
                warm_from,
                warm.as_ref().ok().and_then(|warm| warm.map(charter))
            );
            (size, warm)
        };
        let is_new = (Ok(1_002.0), Ok(Some(255_002)));
        let is_old = (Ok(1_001.0), Ok(Some(255_001)));
        assert_eq!(looks(&[&older]), is_old);
        assert_eq!(looks(&[&newer, &older]), is_new);
        assert_eq!(
            looks(&[&older, &newer]),
            is_new,
            "the nearer window holds the older one"
        );
        // Of two statements of one tick the nearer window's one speaks.
        let same = window(60, 3, 255_003);
        assert_eq!(looks(&[&older, &same]), is_old);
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
            let report = scene.advance_with(to, &[to], fold, &tuning, &[home]);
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
        let report = scene.advance_with(home, &[home, round], None, &tuning, &[]);
        assert_eq!(report, login);
        assert_eq!((scene.origin, scene.last_t), (Some(home), None));
        let report = scene.advance_with(home, &[home, round], fold(100, 2), &tuning, &[]);
        assert_eq!(report, AdvanceReport::default());
        assert_eq!((scene.origin, scene.last_t), (Some(home), Some(T)));
        for tick in 1..=10 * tuning.hold_ttl_ticks {
            let report = scene.advance_with(hull, &[hull], None, &tuning, &[]);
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
            let report = scene.advance_with(hull, &round, fold, &tuning, &[]);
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
            let report = scene.advance_with(to, &[to, near], fold, &tuning, &[]);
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

    /// ★ G-MEETING-TICK (the physics track's F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12): two computers
    /// say the levels of a new picture, and share the ticks 5, 6, 7 and 9. The picture begins at the newest of them that is
    /// not after the player's first row; where the player is there before all of them, at the oldest.
    #[test]
    fn g_meeting_tick_is_the_newest_shared_one_up_to_the_limit_else_the_oldest_after_it() {
        let says = |ticks: &[u64]| {
            let mut window = WindowIngest::default();
            for at in ticks {
                let level = level(UniverseTick(*at), None, Vec::new());
                assert_eq!(window.ingest_frame(level, &tuning()), Ingested::Applied);
            }
            window
        };
        let (hull, near) = (says(&[4, 5, 6, 7, 9]), says(&[5, 6, 7, 8, 9]));
        let meets = |limit: Option<u64>| {
            let met = meeting_tick(&[&hull, &near], limit.map(UniverseTick), &tuning());
            met.expect("the two share a tick").0
        };
        let limits = [None, Some(3), Some(5), Some(8), Some(20)];
        assert_eq!(limits.map(meets), [9, 5, 5, 7, 9]);
        // A window that was heard last at tick 2 goes on. One whose first level is ahead goes back, to the hull's newest tick.
        // One with no level says no tick.
        let met = |other: &[u64]| {
            let met = meeting_tick(&[&hull, &says(other)], None, &tuning());
            met.map(|at| at.0)
        };
        assert_eq!(
            [met(&[1, 2]), met(&[11]), met(&[])],
            [Some(9), Some(9), None]
        );
        // ★ One that was heard last at tick 2 is silent and not late, so it has no voice: the picture is of the hull's newest
        // tick, and not of the oldest one that a client can still take (tick 8).
        let longer = says(&[7, 8, 9]);
        let late = |last: u64| meeting_tick(&[&longer, &says(&[last])], None, &tuning());
        assert_eq!(
            [2, 7, 8, 9].map(late),
            [9, 9, 8, 9].map(|at| Some(UniverseTick(at)))
        );
        let none = meeting_tick(&[], None, &tuning());
        assert_eq!(none, None, "a realm with no window");
    }

    /// ★ G-LEVELS-BEFORE (F8-17b, rule (q); written before its run): how long ago a thing was is counted in the levels up to the one that speaks. A window heard the ticks 90 to 95 and 100 to
    /// 103, and between them its computer hung. PREDICTED: PASSES; it FAILS where the count begins at the newest level.
    #[test]
    fn g_levels_before_the_count_begins_at_the_level_that_speaks() {
        let mut window = WindowIngest::default();
        assert_eq!(window.levels_ago(3), None);
        for at in (90..=95).chain(100..=103) {
            window.passes(UniverseTick(at), &tuning());
        }
        let before = |at: u64, levels: u64| window.levels_before(UniverseTick(at), levels).0;
        assert_eq!(
            [100, 101, 102, 103].map(|at| before(at, 3)),
            [93, 94, 95, 100]
        );
        // A tick with no level is as old as the last one before it.
        assert_eq!([95, 97, 99].map(|at| before(at, 3)), [92; 3]);
        // The ticks before the first level count as levels.
        assert_eq!([89, 90, 91, 93].map(|at| before(at, 3)), [86, 87, 88, 90]);
        assert_eq!((before(1, 3), before(95, 0)), (0, 95));
        assert_eq!(window.levels_ago(3), Some(UniverseTick(100)));
    }

    /// What a gateway hears of two star systems, for the gates of rules 16 and 17: System 7's own window, where the player
    /// stands in the middle; the galaxy's window round it; and the inside of System 9, 50 m beside it, as the galaxy relays
    /// it. The ship `k` flies at 2 m/s along its star system's first axis and stood `10 k` metres out at tick 100. Each ship
    /// turns by half a radian a second. `went` is what the orchestrator's notes said: the stays of each realm, the oldest one first. `before` is
    /// the player's last picture. Before the first one of a test each realm was in it.
    #[derive(Default)]
    struct Skies {
        near: WindowIngest,
        round: WindowIngest,
        spoken: Spoken,
        went: BTreeMap<RealmId, Vec<(UniverseTick, RealmId)>>,
        before: std::cell::RefCell<Option<(RealmId, Composed)>>,
    }

    impl Skies {
        const NEAR: RealmId = RealmId::System(7);
        const FAR: RealmId = RealmId::System(9);
        const TURN_RPS: f64 = 0.5;

        fn frame_of(realm: RealmId) -> FrameRef {
            vd_core::pose::frame_for_realm(realm, None).expect("a realm with a frame")
        }

        fn ship(k: u64) -> RealmId {
            RealmId::Planet(k)
        }

        /// The rows of `ships` at tick `at`, stated in the frame `tail`.
        fn ships(at: u64, tail: FrameRef, ships: &[u64]) -> Vec<RealmSnap> {
            let secs = (at as f64 - 100.0) / f64::from(TEST_TICK_HZ);
            let row = |k: &u64| {
                let frame = FrameRef::PlanetCentered { planet_seed: *k };
                let place = DVec3::X * (10.0 * *k as f64 + 2.0 * secs);
                let mut row = row(Skies::ship(*k), frame, tail, place, UniverseTick(at));
                row.pose.vel = DVec3::X * 2.0;
                row.pose.orient = DQuat::from_rotation_y(Skies::TURN_RPS * secs);
                row
            };
            ships.iter().map(row).collect()
        }

        /// How far the ship `k` turned since tick 100 in the picture of tick `at`, in ticks of its turn.
        fn turned(&self, at: u64, k: u64) -> f64 {
            let picture = self.picture(at);
            let row = picture.rows.iter().find(|row| row.realm == Skies::ship(k));
            let faces = row.expect("the ship is in the picture").pose.orient;
            let ticks = faces.to_scaled_axis().y / Skies::TURN_RPS * f64::from(TEST_TICK_HZ);
            (ticks * 1.0e6).round() / 1.0e6
        }

        /// ★ Each running ship says its inside, also where nobody stands in it, and the computer of the realm round it relays that. (F8-16c:
        /// this world had the insides that a story speaks of alone, so no gate saw that such a ship waits for its place too, F33.) The
        /// carrier's one, and any that a story relays itself, that story says.
        fn each_says_its_inside(to: &mut WindowIngest, at: u64, ships: &[u64]) {
            let at = UniverseTick(at);
            for k in ships.iter().filter(|k| **k != Skies::CARRIER) {
                let ship = Skies::ship(*k);
                let held = to.inside_of(ship).and_then(|words| words.level_at(at));
                let is_told = held.is_some() || to.ingest_relay_level(ship, at, vec![], &tuning());
                assert!(is_told);
            }
        }

        /// ★ WHO IS IN RANGE, by the list of the window `of` (F8-17b, rule (q); before, a picture had each ship that a level names, so this rig said the ranges of the
        /// carrier alone): each ship that comes with the level of `ships` is, and each one that leaves with it is not. The carrier's range a test says itself, and so it
        /// can of any other ship behind this ([`Skies::has`]).
        fn lists(of: &mut WindowIngest, ships: &[u64]) {
            let is_said_here =
                |ship: &RealmId| matches!(ship, RealmId::Planet(k) if *k != Skies::CARRIER);
            let held = of.newest().and_then(|newest| of.level_at(newest));
            let held = held.into_iter().flat_map(|level| &level.rows);
            let held: BTreeSet<RealmId> = held.map(|row| row.realm).filter(is_said_here).collect();
            let named = ships.iter().map(|k| Skies::ship(*k)).filter(is_said_here);
            let named: BTreeSet<RealmId> = named.collect();
            let came: Vec<RealmId> = named.difference(&held).copied().collect();
            let left: Vec<RealmId> = held.difference(&named).copied().collect();
            if !came.is_empty() | !left.is_empty() {
                of.ingest_membership(&came, &left);
            }
        }

        /// System 7's computer says tick `at` and names `ships`. (Before a test says a range there, everybody is in range.)
        fn near_says(&mut self, at: u64, ships: &[u64]) {
            if !self.near.range().is_open() {
                Skies::lists(&mut self.near, ships);
            }
            let rows = Skies::ships(at, sys(), ships);
            let says = level(UniverseTick(at), None, rows);
            assert_eq!(self.near.ingest_frame(says, &tuning()), Ingested::Applied);
            Skies::each_says_its_inside(&mut self.near, at, ships);
            self.spoken.hear(UniverseTick(at), &tuning());
        }

        /// The galaxy's computer says tick `at`, with the two star systems and `ships`.
        fn galaxy_says(&mut self, at: u64, ships: &[u64]) {
            let stands = |realm, z: f64| {
                let place = DVec3::Z * z;
                row(
                    realm,
                    Skies::frame_of(realm),
                    galaxy(),
                    place,
                    UniverseTick(at),
                )
            };
            let systems = [stands(Skies::NEAR, 0.0), stands(Skies::FAR, 50.0)];
            let rows = systems.into_iter();
            let rows = rows.chain(Skies::ships(at, galaxy(), ships)).collect();
            let hop = Some(hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO));
            let says = level(UniverseTick(at), hop, rows);
            Skies::lists(&mut self.round, ships);
            assert_eq!(self.round.ingest_frame(says, &tuning()), Ingested::Applied);
            Skies::each_says_its_inside(&mut self.round, at, ships);
            self.round.ingest_membership(&[Skies::FAR], &[]);
            self.spoken.hear(UniverseTick(at), &tuning());
        }

        /// The galaxy's computer relays the inside of `of` of tick `at`, which names `ships`.
        fn galaxy_relays(&mut self, of: RealmId, at: u64, ships: &[u64]) {
            let rows = Skies::ships(at, Skies::frame_of(of), ships);
            let relay = |to: &mut WindowIngest| {
                to.ingest_relay_level(of, UniverseTick(at), rows, &tuning())
            };
            assert!(relay(&mut self.round));
        }

        /// The orchestrator's note: `realm` is in `into` since tick `since`.
        fn goes(&mut self, realm: RealmId, into: RealmId, since: u64) {
            let stays = self.went.entry(realm).or_default();
            stays.push((UniverseTick(since), into));
        }

        /// Where `realm` was at the tick `at` by these notes, as the gateway's book of parents says it.
        fn noted(&self, realm: RealmId, at: UniverseTick) -> Option<Went> {
            let stays = self.went.get(&realm)?;
            let stay = stays.iter().rfind(|(since, _)| *since <= at);
            stay.map(|(since, into)| Went {
                into: *into,
                since: *since,
            })
        }

        /// The player comes in with a picture that had nobody of this world.
        fn comes_in_from_elsewhere(&mut self) {
            self.comes_in(None);
        }

        /// The player comes in with a picture that had nobody of this world, or that was drawn in the realm `out_of`.
        fn comes_in(&mut self, out_of: Option<RealmId>) {
            let before = Composed {
                chain_frames: out_of.map(Skies::frame_of).into_iter().collect(),
                ..Composed::default()
            };
            self.before = Some((Skies::NEAR, before)).into();
        }

        /// Who is in the picture of tick `at`, and in which realm: the number of each ship, and the realm.
        fn stand(&self, at: u64) -> Vec<(u64, Option<RealmId>)> {
            let ships = self.holds(at, &[]).into_iter();
            ships.map(|(k, round, _)| (k, round)).collect()
        }

        /// The picture of tick `at` as the gateway makes it, behind the one that was made last.
        fn picture(&self, at: u64) -> Composed {
            self.picture_by(at, &[(Skies::NEAR, &self.near), (GALAXY, &self.round)])
        }

        /// The picture of tick `at` by the way up `way`: each realm of it with the window on it, the player's own one first. It goes on from the picture that was made last, whichever realm
        /// that one was drawn in.
        fn picture_by(&self, at: u64, way: &[(RealmId, &WindowIngest)]) -> Composed {
            let (t, tuning) = (UniverseTick(at), tuning());
            let levels = way.iter().enumerate().map(|(k, (realm, window))| {
                let above = way.get(k + 1);
                let relayed = above.and_then(|(_, above)| above.inside_of(*realm));
                let level = window.level_for(t, relayed, &tuning);
                level.expect("each of them spoke")
            });
            let levels: Vec<Level<'_>> = levels.collect();
            let rosters = way.iter().zip(&levels);
            let rosters = rosters.map(|((_, window), level)| window.roster_of(level, &tuning));
            let rosters: Vec<Roster<'_>> = rosters.collect();
            let (realms, windows): (Vec<RealmId>, Vec<&WindowIngest>) = way.iter().copied().unzip();
            let went = |realm: RealmId, at: UniverseTick| self.noted(realm, at);
            let last = self.before.take();
            let last = last.map(|(drawn_in, last)| [(drawn_in, Arc::new(last))]);
            let beyond = Beyond {
                spoken: &self.spoken,
                went: &went,
                last: Last(last.as_ref().map(|last| &last[..])),
            };
            let picture = compose_in(
                realms[0],
                Skies::frame_of(realms[0]),
                t,
                &realms,
                &rosters,
                way.len(),
                &windows,
                None,
                beyond,
                &tuning,
            );
            self.before.replace(Some((realms[0], picture.clone())));
            picture
        }

        /// The computer of `realm` says tick `at` (System 9's by the galaxy's relay): the ship 2 stands where it was in the tick
        /// `since`.
        fn stands_since(&mut self, realm: RealmId, at: u64, since: u64) {
            let mut rows = Skies::ships(since, Skies::frame_of(realm), &[2]);
            rows[0].pose.vel = DVec3::ZERO;
            rows[0].pose.universe_tick = UniverseTick(at);
            let at = UniverseTick(at);
            if realm == Skies::FAR {
                assert!(self.round.ingest_relay_level(realm, at, rows, &tuning()));
            } else {
                let says = level(at, None, rows);
                assert_eq!(self.near.ingest_frame(says, &tuning()), Ingested::Applied);
                self.spoken.hear(at, &tuning());
            }
        }

        /// The carrier of the gates of rule C-6, and the ship that is parked in its hangar.
        const CARRIER: u64 = 5;
        const PARKED: u64 = 3;

        /// What the carrier's computer says of its hangar for tick `at`, with `ships` in it: the ship 3 is parked 30 m from the
        /// carrier's centre, and each other one flies and turns there as ever.
        fn hangar(at: u64, ships: &[u64]) -> Vec<RealmSnap> {
            let carrier = Skies::frame_of(Skies::ship(Skies::CARRIER));
            let mut rows = Skies::ships(at, carrier, ships);
            let parked = Skies::ship(Skies::PARKED);
            for row in rows.iter_mut().filter(|row| row.realm == parked) {
                row.pose = StampedPose::at_rest(carrier, DVec3::X * 30.0, UniverseTick(at));
            }
            rows
        }

        /// The computer that `to` is a window on relays `rows`, what the carrier's computer says of tick `at`.
        fn relays_the_hangar(to: &mut WindowIngest, at: u64, rows: Vec<RealmSnap>) {
            let carrier = Skies::ship(Skies::CARRIER);
            assert!(to.ingest_relay_level(carrier, UniverseTick(at), rows, &tuning()));
        }

        /// Whether the carrier is in the range of the window `of` from now on.
        fn has_the_carrier(of: &mut WindowIngest, is_there: bool) {
            Skies::has(of, Skies::CARRIER, is_there);
        }

        /// Whether the ship `k` is in the range of the window `of` from now on. Where no list came before, each other ship but the carrier that its computer names is
        /// in range too.
        fn has(of: &mut WindowIngest, k: u64, is_there: bool) {
            if of.range().is_open() {
                let named = of.newest().and_then(|newest| of.level_at(newest));
                let named = named.into_iter().flat_map(|level| &level.rows);
                let named: Vec<RealmId> = named.map(|row| row.realm).collect();
                let own = [k, Skies::CARRIER].map(Skies::ship);
                let named: Vec<RealmId> = named
                    .into_iter()
                    .filter(|realm| !own.contains(realm))
                    .collect();
                of.ingest_membership(&named, &[]);
            }
            let ship = [Skies::ship(k)];
            let (comes, goes) = if is_there {
                (&ship[..], &[][..])
            } else {
                (&[][..], &ship[..])
            };
            of.ingest_membership(comes, goes);
        }

        /// Who is in the picture of tick `at`: the number of each ship, the realm that it stands in, and whether it stands and faces
        /// there as it does in truth, to a millimetre and a millionth of a radian. One in a ship does so as `inside` says.
        fn holds(&self, at: u64, inside: &[RealmSnap]) -> Vec<(u64, Option<RealmId>, bool)> {
            let picture = self.picture(at);
            let ships = picture.rows.iter().filter_map(|row| match row.realm {
                RealmId::Planet(k) => Some((k, row)),
                _ => None,
            });
            let holds = ships.map(|(k, row)| {
                let (place, faces) = Skies::truth(at, &picture, inside, row.realm);
                let off_m = pm(&row.pose).distance(place);
                let askew = row.pose.orient.angle_between(faces);
                (k, row.parent, (off_m < 1.0e-3) & (askew < 1.0e-6))
            });
            holds.collect()
        }

        /// Where the ship `realm` is at tick `at` in truth, and how it faces, if it is in the realm in which `picture` tells it: as
        /// `inside` says it there, where the ship round it is in truth; and each other one in its steady flight.
        fn truth(
            at: u64,
            picture: &Composed,
            inside: &[RealmSnap],
            realm: RealmId,
        ) -> (DVec3, DQuat) {
            let told = composed_in(&picture.rows, realm).and_then(|row| row.parent);
            let said = inside.iter().filter(|said| said.realm == realm);
            let mut said = said.map(|said| (said.pose.frame.realm(), said.pose));
            if let Some((round, pose)) = said.find(|(round, _)| Some(*round) == told) {
                let (round_m, faces) = Skies::truth(at, picture, inside, round);
                return (round_m + faces * pm(&pose), faces * pose.orient);
            }
            let k = (1..=5).find(|k| Skies::ship(*k) == realm);
            let own = Skies::ships(at, sys(), &[k.expect("a ship of the rig")])[0].pose;
            (pm(&own), own.orient)
        }

        /// The row of the ship `k` at tick `at` in the realm of `tail`, where it turns `times` as fast as the ships of the rig do.
        fn turner(at: u64, tail: FrameRef, (k, times): (u64, f64)) -> RealmSnap {
            let mut row = Skies::ships(at, tail, &[k])[0];
            let secs = (at as f64 - 100.0) / f64::from(TEST_TICK_HZ);
            row.pose.orient = DQuat::from_rotation_y(times * Skies::TURN_RPS * secs);
            row
        }

        /// The tick of the word that the row of `realm` stands by in the picture of tick `at`.
        fn said(&self, at: u64, realm: RealmId) -> Option<u64> {
            let picture = self.picture(at);
            let row = picture.rows.iter().find(|row| row.realm == realm);
            row.map(|row| row.said.0)
        }

        /// The ships in the picture of tick `at`: the number of each one, the realm that it stands in, how far it went since
        /// tick 100 in millimetres, and whether it moves.
        fn sees(&self, at: u64) -> Vec<(u64, Option<RealmId>, i64, bool)> {
            let picture = self.picture(at);
            let ships = picture.rows.iter().filter_map(|row| match row.realm {
                RealmId::Planet(k) => Some((k, row)),
                _ => None,
            });
            let sees = ships.map(|(k, row)| {
                let far = row.parent == Some(Skies::FAR);
                let from = DVec3::new(10.0 * k as f64, 0.0, 50.0 * f64::from(u8::from(far)));
                let went = pm(&row.pose) - from;
                assert_eq!((went.y, went.z), (0.0, 0.0), "{row:?}");
                let went_mm = (went.x * 1_000.0).round() as i64;
                (k, row.parent, went_mm, row.pose.vel != DVec3::ZERO)
            });
            sees.collect()
        }
    }

    /// ★ G-NEWER-WORD (F8-17b, ruling PH86; the step 1 plan's §3.128; FOUND by an outside reader; written before the cure): OF ONE COMPUTER THE NEWER WORD SPEAKS, BY WHICHEVER LANE
    /// IT CAME. A pilot sits in a ship in System 7, and the ship's own computer speaks at each tick. System 7's own levels come five ticks late, and the galaxy relays what System 7
    /// says in time. The ship 3 ends in System 7 with tick 107, and its last word is of tick 106. So the pilot has it for three ticks more (rule 17), and never again:
    /// 1. where the galaxy relays System 7's words for a long time;
    /// 2. where the first word that it relays is the last one that names the ship: then nobody knows what was said of it before.
    ///
    /// PREDICTED before the cure: FAILS in both: at 1 the ship is in the picture of tick 111 again, because System 7's own word of tick 106 speaks there; at 2 it stays up to that
    /// tick, because an own word named it, however old.
    ///
    /// **Example.** A ship is shot down beside a pilot. Before, it was there again for one picture, a tenth of a second behind its end.
    #[test]
    fn g_newer_word_a_ship_that_ended_is_not_back_by_an_older_word_of_its_computer() {
        let pilot = Skies::ship(8);
        for relays_since in [96, 106] {
            let mut skies = Skies::default();
            let mut hull = WindowIngest::default();
            let near_says = |skies: &mut Skies, at: u64| {
                let ships: &[u64] = if at < 107 { &[2, 3] } else { &[2] };
                let rows = Skies::ships(at, sys(), ships);
                let hop = hop(pilot, DVec3::Y * 20.0, DVec3::ZERO);
                let says = level(UniverseTick(at), Some(hop), rows);
                assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
            };
            (86..=90).for_each(|at| near_says(&mut skies, at));
            let (mut has, mut before) = (Vec::new(), None);
            for at in 96..=120 {
                let t = UniverseTick(at);
                skies.galaxy_says(at, &[]);
                if at >= relays_since {
                    let ships: &[u64] = if at < 107 { &[2, 3] } else { &[2] };
                    skies.galaxy_relays(Skies::NEAR, at, ships);
                }
                near_says(&mut skies, at - 5);
                let says = level(t, None, vec![]);
                assert_eq!(hull.ingest_frame(says, &tuning()), Ingested::Applied);
                let (tuning, relayed) = (tuning(), skies.round.inside_of(Skies::NEAR));
                let own = hull.level_for(t, None, &tuning).expect("the ship speaks");
                let near = skies.near.level_for(t, relayed, &tuning);
                let round = skies.round.level_for(t, None, &tuning);
                let (near, round) = near.zip(round).expect("both of them spoke");
                let went = |realm: RealmId, at: UniverseTick| skies.noted(realm, at);
                let last = before.take().map(|last| [(pilot, Arc::new(last))]);
                let beyond = Beyond {
                    spoken: &skies.spoken,
                    went: &went,
                    last: Last(last.as_ref().map(|last| &last[..])),
                };
                let picture = compose_in(
                    pilot,
                    Skies::frame_of(pilot),
                    t,
                    &[pilot, Skies::NEAR, GALAXY],
                    &[
                        hull.roster_of(&own, &tuning),
                        skies.near.roster_of(&near, &tuning),
                        skies.round.roster_of(&round, &tuning),
                    ],
                    3,
                    &[&hull, &skies.near, &skies.round],
                    None,
                    beyond,
                    &tuning,
                );
                assert_eq!(picture.fresh_levels, 3, "the fixture: a whole way up");
                assert!(composed_in(&picture.rows, Skies::ship(2)).is_some());
                has.extend(composed_in(&picture.rows, Skies::ship(3)).map(|_| at));
                before = Some(picture);
            }
            let wanted: Vec<u64> = (96..=109).collect();
            assert_eq!(has, wanted, "the galaxy relays since tick {relays_since}");
        }
    }

    /// ★ G-FLIES-OFF 2 (F8-17b, stage S5, ruling PH86; the step 1 plan's §3.128; FOUND by an outside reader; written before the cure): A SHIP THAT TAKES OFF AT THE DOOR DOES NOT
    /// JUMP BACK TO ITS BERTH. A player floats in System 7, and the ship 3 is parked beside the edge. It takes off with tick 119, and with tick 120 it is in the galaxy, whose
    /// computer names it from tick 122 on. System 7's levels come in time, and its word that the ship rests no more comes behind the picture of tick 122. Required: the ship is
    /// at its berth up to tick 118, and from then on it flies, in each picture, by the word of System 7 and then by the galaxy's.
    ///
    /// PREDICTED before the cure: FAILS: at its berth in the picture of tick 120, and in none of tick 121.
    ///
    /// **Example.** The reliable line from a star system's computer is a tenth of a second slower than the other one, and a ship leaves the pad at the edge.
    #[test]
    fn g_flies_off_2_a_ship_that_takes_off_at_the_door_does_not_jump_back() {
        let mut skies = Skies::default();
        let ship = Skies::ship(3);
        let mut berth = Skies::ships(118, sys(), &[3]);
        berth[0].pose.vel = DVec3::ZERO;
        let mut seen = Vec::new();
        for at in 112..=126 {
            skies.near_says(at, if at == 119 { &[3] } else { &[] });
            if at == 112 {
                let rests = std::mem::take(&mut berth);
                skies.near.ingest_whole_roster(rests, UniverseTick(at));
            }
            if at == 123 {
                skies.near.ingest_gone(&[ship]);
                let gone = UniverseTick(119);
                skies.near.ingest_static_rows(Vec::new(), gone, &tuning());
            }
            if at == 120 {
                skies.goes(ship, GALAXY, 120);
            }
            skies.galaxy_says(at, if at < 122 { &[] } else { &[3] });
            seen.push((at, skies.sees(at)));
        }
        for (at, sees) in seen {
            let (round, went, flies) = match at {
                ..119 => (Skies::NEAR, 118, false),
                119..122 => (Skies::NEAR, at, true),
                _ => (GALAXY, at, true),
            };
            let went_mm = 100 * (went as i64 - 100);
            assert_eq!(
                sees,
                [(3, Some(round), went_mm, flies)],
                "the picture of tick {at}"
            );
        }
    }

    /// ★ G-FLIES-OFF 3 (F8-17b, stage S5, ruling PH86; the step 1 plan's §3.128; FOUND by a wide run of the stories; written before the cure): WHO TOOK OFF DID NOT LEAVE, SO NO
    /// LAST WORD OF THE BERTH SPEAKS. The ship 3 is parked in System 7, and the player has it in the picture. With tick 119 the player steps into another ship of System 7, whose
    /// lookers never had the ship 3 in range. Required: the ship 3 is at its berth up to tick 118, and in no picture from then on, as each thing that is out of range at such a
    /// step.
    /// 1. In that tick the ship 3 takes off. Another player of the gateway has it in range, so System 7's levels name it.
    /// 2. In that tick System 7 says it at another berth.
    ///
    /// PREDICTED before the cure: FAILS in both: at its old berth in the pictures of the ticks 119 to 121 too.
    ///
    /// **Example.** A player steps from the third planet into a freighter in the moment in which a ship far away takes off.
    #[test]
    fn g_flies_off_3_who_takes_off_out_of_range_is_not_held_at_the_berth() {
        let mut held = Vec::new();
        for is_moved in [false, true] {
            let mut skies = Skies::default();
            let stands = |at: u64| {
                let mut row = Skies::ships(at, sys(), &[3]);
                row[0].pose.vel = DVec3::ZERO;
                row
            };
            let mut there = Vec::new();
            for at in 112..=126 {
                let flies = (at >= 119) & !is_moved;
                skies.near_says(at, if flies { &[3] } else { &[] });
                if at == 112 {
                    let roster = (stands(118), UniverseTick(at));
                    skies.near.ingest_whole_roster(roster.0, roster.1);
                }
                if at == 119 {
                    let moved = is_moved.then(|| stands(110)).into_iter();
                    moved.for_each(|rows| {
                        skies
                            .near
                            .ingest_static_rows(rows, UniverseTick(at), &tuning());
                    });
                    Skies::has(&mut skies.near, 3, false);
                    // (The lookers of the other ship never had it, so their list let go of nobody.)
                    skies.near.let_go.clear();
                }
                skies.galaxy_says(at, &[]);
                there.extend(skies.sees(at).into_iter().map(|sees| (at, sees)));
            }
            held.push(there);
        }
        let berth = (3, Some(Skies::NEAR), 1_800, false);
        let wanted: Vec<_> = (112..119).map(|at| (at, berth)).collect();
        assert_eq!(held, [wanted.clone(), wanted]);
    }

    /// ★ G-ROWS-IN-RANGE 5, ONE THAT ARRIVED OUT OF RANGE IS ON ITS WAY NO MORE (F8-17b, stage S6, rule (q), ruling PH86; the step 1 plan's §3.128; FOUND by a wide run of the stories at the dev
    /// cluster's own numbers; written before the cure). The ship 2 flies out of System 9 into System 7 with tick 101, and the orchestrator's note says so. Another player of the gateway has
    /// it in range there, so System 7's levels name it from tick 102 on. The player's own list never does. With tick 107 a second player steps into System 7, and the
    /// computer of the ship from which they come was late: their old picture is the one of tick 100, and the ship 2 is in it. The next picture goes on from both.
    /// 1. The ship flies in System 7. Required: it is in the pictures up to tick 104, for the three ticks in which one that came a moment ago waits for the list, and in none from then on.
    ///    The same where it flies out into the galaxy.
    /// 2. It comes to rest there with tick 105, so no level names it. Required: the same.
    /// 3. System 7's computer hangs behind tick 98, and its level of that tick names the ship 2 from an earlier stay. So nobody says yet that the ship arrived. Required: the ship flies on by
    ///    System 9's word of tick 100 for as long as a last word lives, up to tick 110.
    ///
    /// PREDICTED before the cure: FAILS in 1 and 2: the ship is there again in the pictures of the ticks 107 to 110, by System 9's word of tick 100. 3 PASSES.
    ///
    /// **Example.** A freighter flies into System 7 far away from a pilot, and a moment later somebody comes there from a computer that is late. Before, the freighter stood in the sky again,
    /// where it would be without the last second.
    #[test]
    fn g_rows_in_range_5_one_that_arrived_out_of_range_is_not_back_by_an_old_word() {
        let ship = Skies::ship(2);
        let pictures = |into: RealmId, is_named: &dyn Fn(u64) -> bool, rests, hangs: bool| {
            let mut skies = Skies::default();
            skies.goes(ship, Skies::FAR, 97);
            skies.goes(ship, into, 101);
            Skies::has(&mut skies.near, 2, false);
            Skies::has(&mut skies.round, 2, false);
            let says = |realm: RealmId, at: u64| -> &[u64] {
                let is_there = (realm == into) & is_named(at);
                if is_there { &[2] } else { &[] }
            };
            let (mut seen, mut late) = (Vec::new(), None);
            for at in 94..=114 {
                if !hangs | (at <= 98) {
                    skies.near_says(at, says(Skies::NEAR, at));
                }
                if rests == Some(at) {
                    let mut stands = Skies::ships(at, sys(), &[2]);
                    stands[0].pose.vel = DVec3::ZERO;
                    skies.near.ingest_whole_roster(stands, UniverseTick(at));
                }
                skies.galaxy_says(at, says(GALAXY, at));
                // (The lists of the player never had the ship, so they let go of nobody.)
                for window in [&mut skies.near, &mut skies.round] {
                    Skies::has(window, 2, false);
                    window.let_go.clear();
                }
                let far: &[u64] = if (97..=100).contains(&at) { &[2] } else { &[] };
                skies.galaxy_relays(Skies::FAR, at, far);
                if at == 107 {
                    skies.before = late.take().into();
                }
                let stands = skies.stand(at);
                seen.extend(stands.into_iter().map(|(_, round)| (at, round)));
                if at == 100 {
                    late = skies.before.borrow().clone();
                }
            }
            seen
        };
        let far = |ticks: std::ops::RangeInclusive<u64>| ticks.map(|at| (at, Some(Skies::FAR)));
        let wanted = |into: RealmId| -> Vec<_> {
            let there = (102..=104).map(|at| (at, Some(into)));
            far(97..=101).chain(there).collect()
        };
        for into in [Skies::NEAR, GALAXY] {
            let flies = pictures(into, &|at| at >= 102, None, false);
            assert_eq!(flies, wanted(into), "it flies in {into:?}");
        }
        let lands = pictures(
            Skies::NEAR,
            &|at| (102..105).contains(&at),
            Some(105),
            false,
        );
        assert_eq!(lands, wanted(Skies::NEAR), "it lands");
        let hung = pictures(Skies::NEAR, &|at| at <= 98, None, true);
        let hung: Vec<_> = hung.into_iter().filter(|(at, _)| *at >= 99).collect();
        assert_eq!(hung, far(99..=110).collect::<Vec<_>>(), "nobody says so");
    }

    /// ★ G-INSIDES-ASKED 1 (F8-17b, stage S6, rule (q), ruling PH83; the step 1 plan's §3.128; written before the cure): A PICTURE ASKS WHO IS IN THE SHIPS THAT IT HAS. Ten ships fly in System 7
    /// in the player's range, and ten or five hundred more that another player of the gateway sees. Each one's computer says who is aboard. The picture has the ten ships, and it asks for the
    /// insides of those ten. PREDICTED on the text before: FAILS, with 20 and 510 questions a picture.
    ///
    /// **Example.** A thousand pilots fly in System 7 in wings of twenty, all at one gateway. The picture of one pilot asks who is in the twenty ships of the wing.
    #[test]
    fn g_insides_asked_a_picture_asks_who_is_in_the_ships_that_it_has() {
        let asks = |others: u64| {
            let mut skies = Skies::default();
            let ships: Vec<u64> = (11..=20 + others).collect();
            for at in 95..=105 {
                skies.near_says(at, &ships);
                skies.galaxy_says(at, &[]);
                if at == 95 {
                    let far = 21..=20 + others;
                    far.for_each(|k| Skies::has(&mut skies.near, k, false));
                }
            }
            crate::tally::take();
            let picture = skies.picture(105);
            let made = crate::tally::take();
            let ships = picture.rows.iter().filter_map(|row| match row.realm {
                RealmId::Planet(k) => Some(k),
                _ => None,
            });
            let there: Vec<u64> = ships.collect();
            (there, made.get("a question who is in a realm").copied())
        };
        let near: Vec<u64> = (11..=20).collect();
        for others in [10, 500] {
            assert_eq!(asks(others), (near.clone(), Some(10)), "{others} others");
        }
    }

    /// ★ G-INSIDES-ASKED 2 (written before its run): AND WHO IS IN WHOEVER STANDS IN ONE OF THEM. A shuttle with a drone in its hold docks into the carrier, and in that moment the player comes into
    /// System 7. So no level of the player's window ever names the shuttle. What the shuttle said of its hold came with the opening, and the carrier says who is in its hangar. The drone is in the
    /// shuttle, and the shuttle is in the carrier. PREDICTED: PASSES on both texts; it FAILS where the picture asks of its own rows alone.
    #[test]
    fn g_insides_asked_and_who_is_in_a_ship_in_a_ship() {
        let mut skies = Skies::default();
        let shuttle = Skies::ship(Skies::PARKED);
        let hold = Skies::ships(98, Skies::frame_of(shuttle), &[1]);
        let near = &mut skies.near;
        assert!(near.ingest_relay_level(shuttle, UniverseTick(98), hold, &tuning()));
        for at in 100..=102 {
            skies.near_says(at, &[Skies::CARRIER]);
            skies.galaxy_says(at, &[]);
            let hangar = Skies::hangar(at, &[Skies::PARKED]);
            Skies::relays_the_hangar(&mut skies.near, at, hangar);
            Skies::has_the_carrier(&mut skies.near, true);
            let carrier = Skies::ship(Skies::CARRIER);
            let stand = [
                (1, shuttle),
                (Skies::PARKED, carrier),
                (Skies::CARRIER, Skies::NEAR),
            ];
            let stand = stand.map(|(k, round)| (k, Some(round)));
            assert_eq!(skies.stand(at), stand, "tick {at}");
        }
    }

    /// ★ G-INSIDES-ASKED 3 (ADDED when a control stayed green; written before its run): THE REALM ROUND THE PLAYER IS TOLD BY ITS OWN WINDOW ALONE. System 7's computer tells the galaxy where each
    /// ship flies there, and the galaxy relays that to this gateway. The ship 2 is in the player's range in System 7, and the ship 4 is not. The galaxy's list names System 7, as each list
    /// names the realm in which its looker is.
    /// - The ship 2 is in each picture, and the ship 4 in none. PREDICTED: PASSES; it FAILS where the picture asks the galaxy too who is in System 7.
    ///
    /// **Example.** A thousand pilots fly in System 7, and one of them has twenty ships in range. The galaxy's word of System 7's inside names all thousand.
    #[test]
    fn g_insides_asked_the_realm_round_the_player_is_told_by_its_own_window_alone() {
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=105 {
            skies.near_says(at, &[2, 4]);
            skies.galaxy_says(at, &[]);
            if at == 93 {
                Skies::has(&mut skies.near, 4, false);
                skies.round.ingest_membership(&[Skies::NEAR], &[]);
            }
            skies.galaxy_relays(Skies::NEAR, at, &[2, 4]);
            seen.push(skies.stand(at));
        }
        let of_the_last = seen.split_off(7);
        assert_eq!(of_the_last, vec![vec![(2, Some(Skies::NEAR))]; 6]);
    }

    /// ★ G-LAST-BY-NAME 1 (F8-17b, stage S6, rule (q), ruling PH83; the step 1 plan's §3.128; written before its run): A PICTURE LOOKS AT THE LAST WORDS OF THE REALMS ALONE THAT IT HAS. Ten ships
    /// fly in System 7 in the player's range, and ten or five hundred more that another player of the gateway sees. All of them but two of the ten fly out of System 7 with tick 104.
    /// - The pictures of the ticks 104 to 106 have the ten ships still (rule 17), and those behind them have two. Up to the picture of tick 107 each one looks at the last words of eight ships, and
    ///   then at none. PREDICTED on the text before: FAILS, with 18 and 508 last words in each picture from tick 104 on.
    ///
    /// **Example.** Five hundred ships leave a battle at one end of System 7 in one moment. The picture of a pilot at the other end costs what it cost before.
    #[test]
    fn g_last_by_name_a_picture_looks_at_the_last_words_of_the_realms_that_it_has() {
        let looks = |others: u64| {
            let mut skies = Skies::default();
            let ships: Vec<u64> = (11..=20 + others).collect();
            let mut looks = Vec::new();
            for at in 95..=108 {
                let there = if at < 104 { &ships[..] } else { &ships[..2] };
                skies.near_says(at, there);
                skies.galaxy_says(at, &[]);
                if at == 95 {
                    let far = 21..=20 + others;
                    far.for_each(|k| Skies::has(&mut skies.near, k, false));
                }
                crate::tally::take();
                let picture = skies.picture(at);
                let made = crate::tally::take();
                let is_ship = |row: &&ComposedRow| matches!(row.realm, RealmId::Planet(_));
                let there = picture.rows.iter().filter(is_ship).count();
                looks.push((there, made.get("a last word").copied().unwrap_or(0)));
            }
            looks.split_off(8)
        };
        for others in [10, 500] {
            let pictures = [(10, 0), (10, 8), (10, 8), (10, 8), (2, 8), (2, 0)];
            assert_eq!(looks(others), pictures, "{others} others");
        }
    }

    /// ★ G-LAST-BY-NAME 2 (written before its run): AND OF THOSE THAT STAND IN AN INSIDE THAT IT READS. The ship 1 turns three times as fast as the carrier in System 7, and it docks into the carrier
    /// with tick 100, where it turns on. A player comes in with tick 101, and no picture before had anybody. The hangar's word of tick 100 is the one word that names the ship there, and a row states
    /// no turn. System 7's last words about the ship tell it.
    /// - In the picture of tick 101 the ship is turned by three ticks of the carrier's turn. PREDICTED: PASSES on both texts; it FAILS (by one tick) where the picture asks about its own rows and those
    ///   of the pictures before alone.
    #[test]
    fn g_last_by_name_a_ship_that_the_hangar_alone_names_turns_as_it_did() {
        let mut skies = Skies::default();
        skies.comes_in_from_elsewhere();
        let carrier = Skies::ship(Skies::CARRIER);
        for at in 95..=101 {
            let flies = (at < 100).then(|| Skies::turner(at, sys(), (1, 3.0)));
            let carriers = Skies::ships(at, sys(), &[Skies::CARRIER]);
            let rows = flies.into_iter().chain(carriers).collect();
            let says = level(UniverseTick(at), None, rows);
            assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
            let docked = (at >= 100).then(|| Skies::turner(at, Skies::frame_of(carrier), (1, 2.0)));
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.near, at, docked.into_iter().collect());
            }
            skies.galaxy_says(at, &[]);
        }
        Skies::has_the_carrier(&mut skies.near, true);
        assert_eq!(skies.turned(101, 1), 3.0);
    }

    /// ★ G-GOES-ON-BY-NAME (F8-17b, stage S6, rule (q), ruling PH83; the step 1 plan's §3.128; found by reading, and by a reader; written before its run): WHERE A COMPUTER IS LATE A PICTURE MOVES
    /// THE ROWS ON THAT IT HAS. Ten ships fly in System 7 in the player's range, and ten or five hundred more that another player of the gateway sees. System 7's computer says nothing behind tick 100.
    /// - The pictures of the ticks 101 to 103 have the ten ships, each one where it flies in truth. Each picture moves ten rows on, and the same ten once more where it asks who is aboard. PREDICTED
    ///   on the text before: FAILS where five hundred others fly there, with 510 rows.
    ///
    /// **Example.** System 7's computer hangs for half a second while a thousand pilots fly there, and in that time each of the thousand pictures of a tick costs what it cost before.
    #[test]
    fn g_goes_on_by_name_a_late_computers_rows_go_on_where_a_picture_has_them() {
        let goes_on = |others: u64| {
            let mut skies = Skies::default();
            let ships: Vec<u64> = (11..=20 + others).collect();
            let mut pictures = Vec::new();
            for at in 95..=103 {
                if at <= 100 {
                    skies.near_says(at, &ships);
                }
                skies.galaxy_says(at, &[]);
                if at == 95 {
                    let far = 21..=20 + others;
                    far.for_each(|k| Skies::has(&mut skies.near, k, false));
                }
                crate::tally::take();
                let picture = skies.picture(at);
                let made = crate::tally::take();
                for there in Skies::ships(at, sys(), &ships[..10]) {
                    let row = composed_in(&picture.rows, there.realm).expect("a ship in range");
                    let off_m = pm(&row.pose).distance(pm(&there.pose));
                    let askew = row.pose.orient.angle_between(there.pose.orient);
                    let stands = (off_m < 1.0e-3) & (askew < 1.0e-6);
                    assert!(stands, "tick {at}: {off_m} m and {askew} rad off");
                }
                let is_ship = |row: &&ComposedRow| matches!(row.realm, RealmId::Planet(_));
                let count = picture.rows.iter().filter(is_ship).count();
                pictures.push((count, made.get("a row that goes on").copied().unwrap_or(0)));
            }
            pictures.split_off(5)
        };
        for others in [10, 500] {
            let pictures = [(10, 0), (10, 20), (10, 20), (10, 20)];
            assert_eq!(goes_on(others), pictures, "{others} others");
        }
    }

    /// ★ G-LAST-WORD-STAYS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; FOUND by a wide run of the stories
    /// with ships that speed up; written before its run). The ship 2 speeds up in System 7, from 0 m/s at tick 99 to 2 m/s at
    /// tick 100, and leaves it with tick 101. The galaxy's computer hangs since tick 99. Its word of System 7's inside is of that
    /// tick too, or the gateway let go of it. The orchestrator's note says that the ship is in the galaxy (ADDED by F8-16c).
    /// - The ship flies on by its LAST word, the one of tick 100, for as long as the galaxy's part goes on (ten ticks here),
    ///   although System 7's ring lets go of that level after seven. PREDICTED on the text before: FAILS from tick 108 on (the
    ///   galaxy's word of tick 99 speaks for the ship, and it stands still).
    /// - And it turns on as it did (ADDED when the stories showed a ship askew). PREDICTED on the first text of the cure:
    ///   FAILS from tick 108 on, where nobody relays System 7's inside (the note was looked for at the next level that the ring
    ///   holds).
    /// - Then it is gone, and the galaxy's old word does not bring it back.
    #[test]
    fn g_last_word_stays_no_older_word_takes_its_place() {
        let speeds_up = |at: u64| {
            let secs = (at as f64 - 100.0) / f64::from(TEST_TICK_HZ);
            let mut rows = Skies::ships(at, sys(), &[2]);
            let place = DVec3::X * (20.0 + 2.0 * secs + 20.0 * secs * secs);
            rows[0].pose = StampedPose {
                vel: DVec3::X * (2.0 + 40.0 * secs),
                orient: rows[0].pose.orient,
                ..StampedPose::at_rest(sys(), place, UniverseTick(at))
            };
            rows
        };
        let runs = |relayed: &[u64]| {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), GALAXY, 101);
            for at in 95..=99 {
                skies.galaxy_says(at, &[]);
            }
            for at in relayed {
                let (tick, rows) = (UniverseTick(*at), speeds_up(*at));
                let inside = Skies::NEAR;
                assert!(
                    skies
                        .round
                        .ingest_relay_level(inside, tick, rows, &tuning())
                );
            }
            let (mut seen, mut turned) = (Vec::new(), Vec::new());
            for at in 95..=112 {
                let rows = speeds_up(at).into_iter().filter(|_| at <= 100);
                let says = level(UniverseTick(at), None, rows.collect());
                assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
                seen.push(skies.sees(at));
                turned.extend((101..=110).contains(&at).then(|| skies.turned(at, 2)));
            }
            (seen, turned)
        };
        let goes_on = |at: i64| vec![(2, Some(Skies::NEAR), 100 * (at - 100), true)];
        let flies: Vec<_> = (101..=110).map(goes_on).collect();
        for relayed in [&[95, 96, 97, 98, 99][..], &[]] {
            let (seen, turned) = runs(relayed);
            assert_eq!(seen[6..16], flies);
            assert_eq!(turned, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]);
            assert_eq!(seen[16..], [vec![], vec![]]);
        }
    }

    /// ★ G-LAST-WORD-ENDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; FOUND by a wide run of the stories;
    /// written before its run). The galaxy's computer hangs after tick 100, and meanwhile the ship 1 leaves System 9. The
    /// galaxy's first word behind the silence names the ship no more, and what it relays of the inside of the ship 5, where
    /// something moves, is still the word of tick 100: the ship 1 could be there.
    /// - Ten ticks behind its last word the ship 1 flies on by that word. (So long the part of a silent computer goes on.)
    /// - After eleven ticks it is gone. PREDICTED on the text before: FAILS (the ship comes back into the picture, 1.1 m on its
    ///   old way).
    #[test]
    fn g_last_word_ends_when_it_is_older_than_a_silence_can_be() {
        let sees = |speaks: u64| {
            let mut skies = Skies::default();
            for at in 95..=speaks {
                skies.near_says(at, &[]);
                if (at <= 100) | (at == speaks) {
                    skies.galaxy_says(at, &[5]);
                    let named: &[u64] = if at <= 100 { &[1] } else { &[] };
                    skies.galaxy_relays(Skies::FAR, at, named);
                }
                if at == 100 {
                    let (ship, tick) = (Skies::ship(5), UniverseTick(at));
                    let frame = FrameRef::StationLocal { station_seed: 1 };
                    let inside = Skies::frame_of(ship);
                    let mut moves = row(RealmId::Station(1), frame, inside, DVec3::X, tick);
                    moves.pose.vel = DVec3::X;
                    let relays = skies
                        .round
                        .ingest_relay_level(ship, tick, vec![moves], &tuning());
                    assert!(relays);
                }
            }
            // (The rig's galaxy names System 9 alone as in range.)
            skies.round.ingest_membership(&[Skies::ship(5)], &[]);
            let seen = skies.sees(speaks).into_iter();
            let seen = seen.filter(|(ship, ..)| *ship == 1);
            seen.collect::<Vec<_>>()
        };
        assert_eq!(sees(110), [(1, Some(Skies::FAR), 1_000, true)]);
        assert_eq!(sees(111), []);
    }

    /// ★ G-LAST-WORD, OF TWO STAYS THE OLDER ONE ENDS FIRST (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide run of the
    /// stories, which took a rule of this slice back; written before that): NO LAST WORD OUTLIVES A NEWER ONE OF ANOTHER COMPUTER. The ship 2
    /// was in one realm up to tick 90 and in the next one up to tick 101, and it went on into System 11, which nobody shows. On a bad line each
    /// third word of the first realm's window comes, and each one of the next realm's.
    /// - The ship flies on for the three ticks of a crossing, and from tick 105 on it is out of each picture. PREDICTED on the text before:
    ///   FAILS from tick 112 on (a note lived for ten LEVELS of its own window, so the newer one was let go of first, and the ship came back by
    ///   the word of tick 90).
    /// - The first realm is the player's own, System 7, and then the galaxy; or it is System 9, whose inside the galaxy relays at each tick
    ///   while the galaxy's own levels are lost, and then System 7.
    /// - Or it is System 9 again, and of System 7's words each third one comes too. Then the ship flies on for three WORDS of System 7, but for no
    ///   longer than ten ticks behind its last one: up to tick 109. (ADDED behind a control that no gate caught: a note of what is relayed lived
    ///   for ten levels of the window. PREDICTED with that one: FAILS from tick 114 on. RESTATED with F38: up to tick 110, because that age was
    ///   counted in the ticks in which System 7 spoke.)
    ///
    /// **Example.** A freighter flies out of System 7, and a second later into a far star system. A player whose line loses words saw it come
    /// back beside System 7 for some ticks.
    #[test]
    fn g_last_word_of_two_stays_the_older_one_ends_first() {
        let named = |is_there: bool| if is_there { &[2][..] } else { &[] };
        let near_is_slow = (Skies::FAR, Skies::NEAR, 3, 109);
        let quick = [
            (Skies::NEAR, GALAXY, 1, 104),
            (Skies::FAR, Skies::NEAR, 1, 104),
        ];
        for (first, next, each, last) in quick.into_iter().chain([near_is_slow]) {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), next, 91);
            skies.goes(Skies::ship(2), RealmId::System(11), 102);
            let mut seen = Vec::new();
            for at in 87..=117 {
                let (was_first, was_next) = (named(at <= 90), named((91..=101).contains(&at)));
                let comes = (at <= 90) | (at % 3 == 0);
                if first == Skies::NEAR {
                    skies.galaxy_says(at, was_next);
                    if comes {
                        skies.near_says(at, was_first);
                    }
                } else {
                    if at % each == 0 {
                        skies.near_says(at, was_next);
                    }
                    if comes {
                        skies.galaxy_says(at, &[]);
                    }
                    skies.galaxy_relays(Skies::FAR, at, was_first);
                }
                seen.extend((at >= 103).then(|| skies.sees(at)));
            }
            let flies = (103..=last).map(|at| vec![(2, Some(next), 100 * (at - 100), true)]);
            let out = (last..117).map(|_| vec![]);
            let flies: Vec<_> = flies.chain(out).collect();
            assert_eq!(seen, flies, "{first:?}, each {each}");
        }
    }

    /// ★ G-LAST-WORD, THE PLAYER'S OWN COMPUTER HANGS (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide run of the
    /// stories; written before the cure): THE WAIT FOR A NEWER WORD ENDS WHERE THE COMPUTER THAT NAMES THE SHIP NO MORE SPOKE ON FOR LONGER
    /// THAN THAT, also where the player's own realm said nothing. The ship 2 leaves System 9 with tick 101, and nobody names it since.
    /// - System 7's computer hangs between the ticks 100 and 108, and the galaxy's one speaks on: the picture of tick 108 is without the ship.
    ///   PREDICTED on the text before: FAILS (the ship is there, 0.8 m on its old way, because System 7 spoke in one tick alone since).
    /// - System 7's line is five ticks slower than the galaxy's: the ship goes on for the three ticks as ever. A word that is ahead of the picture
    ///   ends no wait.
    ///
    /// **Example.** The computer of a pilot's ship hangs for one second. In that second a shuttle in the star system docks into a carrier,
    /// whose computer is late too. Before, the shuttle came back beside the carrier for three pictures, one second ahead on its old way.
    #[test]
    fn g_last_word_is_over_where_the_computer_that_left_it_out_spoke_on() {
        let leaves = |near: &[u64]| {
            let mut skies = Skies::default();
            near.iter().for_each(|at| skies.near_says(*at, &[]));
            for at in 99..=108 {
                skies.galaxy_says(at, &[]);
                let named: &[u64] = if at <= 100 { &[2] } else { &[] };
                skies.galaxy_relays(Skies::FAR, at, named);
            }
            skies
        };
        let hung = leaves(&[99, 100, 108]);
        assert_eq!(hung.sees(108), []);
        let slow = leaves(&[99, 100, 101, 102, 103, 104]);
        let goes_on = |at: i64| vec![(2, Some(Skies::FAR), 100 * (at - 100), true)];
        let seen = [102, 103, 104].map(|at| slow.sees(at));
        assert_eq!(seen, [goes_on(102), goes_on(103), vec![]]);
    }

    /// ★ G-LAST-WORD, ONE COMPUTER SPEAKS FIRST BEHIND A SILENCE OF EVERYBODY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F38;
    /// FOUND by the stories, when they asked of each ship whether an old word brought it back; written before the cure): A WINDOW KNOWS WHO LEFT
    /// FOR AS LONG AS A PICTURE CAN ASK FOR IT. The ship 2 flies out of System 7 into System 9 with tick 101, and the orchestrator's note says
    /// so. It ends there: System 9 names it up to tick 103. Everybody is silent behind tick 107. The galaxy's computer is the first one that
    /// speaks again, with tick 140, and it relays what System 9 says of that tick. The picture is of tick 107 still, until System 7 speaks.
    /// - The ship is out from tick 107 on, and it stays so. PREDICTED on the text before: FAILS in the last picture (the galaxy's window forgot
    ///   with tick 140 that the ship left System 9 too, and the note has it there: it flies on by System 7's word of tick 100).
    ///
    /// **Example.** A shuttle takes off from a carrier and lands on a planet, and it ends there. A moment later the orchestrator is out for one
    /// second. When the first computer spoke again, the shuttle was in the sky for a moment, where it had taken off.
    #[test]
    fn g_last_word_nobody_comes_back_behind_a_silence_of_everybody() {
        let mut skies = Skies::default();
        skies.goes(Skies::ship(2), Skies::FAR, 101);
        let mut seen = Vec::new();
        for at in (93..=107).chain([140]) {
            if at <= 107 {
                skies.near_says(at, if at <= 100 { &[2] } else { &[] });
            }
            skies.galaxy_says(at, &[]);
            let far: &[u64] = if (101..=103).contains(&at) { &[2] } else { &[] };
            skies.galaxy_relays(Skies::FAR, at, far);
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at.min(107)));
        }
        let is_seen = |at: u64| match at {
            ..=100 => vec![(2, Some(Skies::NEAR))],
            101..=106 => vec![(2, Some(Skies::FAR))],
            _ => vec![],
        };
        let flies: Vec<_> = (93..=107).chain([140]).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-LAST-WORD, NOR BEHIND A HANG OF THE PLAYER'S OWN COMPUTER (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F38; written when
    /// a story showed that no gate held it). The ship 2 flies out of System 9 into System 7 with tick 95, and it ends there: System 7's word of
    /// tick 99 names it no more. System 7's computer, the player's own one, hangs behind tick 100. The galaxy's one speaks on up to tick 110,
    /// and then it hangs too.
    /// - System 7 speaks again with tick 140. The ship stays out: its last words are of the ticks 94 and 98. (A GUARD. PREDICTED on the text
    ///   before: PASSES. PREDICTED where a word's age counts the ticks in which System 7 spoke: FAILS, the ship is there, 4 m on its old way.)
    /// - Where System 7's computer hangs for four ticks alone, the ship flies on in the first picture behind that, for the third tick of its
    ///   three.
    #[test]
    fn g_last_word_nobody_comes_back_behind_a_hang_of_the_players_computer() {
        let sees = |speaks: u64| {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), Skies::NEAR, 95);
            for at in 90..=110 {
                if (at <= 100) | (at == speaks) {
                    skies.near_says(at, if (95..=98).contains(&at) { &[2] } else { &[] });
                }
                skies.galaxy_says(at, &[]);
                skies.galaxy_relays(Skies::FAR, at, if at <= 94 { &[2] } else { &[] });
            }
            if speaks > 110 {
                skies.near_says(speaks, &[]);
            }
            skies.stand(speaks)
        };
        assert_eq!(sees(140), []);
        assert_eq!(sees(105), [(2, Some(Skies::NEAR))]);
    }

    /// ★ G-GRACE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; FOUND by a wide run of the stories; written
    /// before its run): THE TICKS FOR WHICH A SHIP THAT LEFT GOES ON BEGIN WITH THE WORD THAT NAMES IT NO MORE. The galaxy's
    /// computer hangs behind tick 100, and the ship 1 was in System 9 then. The galaxy's next word is of tick 106, and its
    /// relay of System 9 names the ship no more. No note came, and no other computer names the ship yet.
    /// - The ship flies on by its last word up to tick 108: in the silence, also where the word of tick 106 is the nearer one
    ///   already, and for three ticks from that word on. PREDICTED on the text before: FAILS (the three ticks were counted from
    ///   the last word, so the ship was out from the galaxy's next word on, and before it too).
    /// - From tick 109 on it is gone.
    ///
    /// **Example.** A pilot in System 7 sees a ship fly toward System 8's edge, and the galaxy's computer hangs for a third of a
    /// second. In that time the ship crosses the edge. The galaxy speaks again one tick before System 8 names the ship. The
    /// ship flies on evenly. Before, it was out for that tick.
    #[test]
    fn g_grace_a_ship_goes_on_from_the_word_that_names_it_no_more() {
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=110 {
            skies.near_says(at, &[]);
            if (at <= 100) | (at >= 106) {
                skies.galaxy_says(at, &[]);
                let named: &[u64] = if at <= 100 { &[1] } else { &[] };
                skies.galaxy_relays(Skies::FAR, at, named);
            }
            seen.push(skies.sees(at));
            // (A picture of a tick from before, by the words of now: a player whose own computer is late has it.)
            if at == 106 {
                assert_eq!(skies.sees(104), [(1, Some(Skies::FAR), 400, true)]);
            }
        }
        let flies = (95..=108).map(|at: i64| vec![(1, Some(Skies::FAR), 100 * (at - 100), true)]);
        let flies: Vec<_> = flies.chain([vec![], vec![]]).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-PAUSE-STANDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by the wide run of the
    /// stories; written before its run). The ship 1 is in System 9 and the ship 2 leaves System 7: the last word of both is of
    /// tick 100. A tick is 100 mm of their way.
    /// - Everybody speaks: both go on. (The orchestrator's note says that the one that left is in System 9, whose word of it is late. RESTATED
    ///   by F8-16c: it can be there, and that alone kept it.)
    /// - Nobody speaks between the ticks 100 and 120: everybody can have paused, so both stand where they stood.
    /// - System 7's computer alone is silent up to tick 110: it hung, and it catches the time up. Both go on. PREDICTED on the
    ///   text before: FAILS (both stood at their old place). (RESTATED by F8-16c, F38: up to tick 120. With one tick more the last word of the
    ///   ship 2 is older than a silence can be, and the ship is out.)
    /// - System 7's window opens behind the silence of everybody: both stand all the same. PREDICTED on the text before:
    ///   FAILS (the ship 1 was two metres of its way ahead).
    /// - A silence of one hold is none.
    #[test]
    fn g_pause_stands_only_a_silence_of_everybody_stops_the_world() {
        let one = |went: i64, moves: bool| (1, Some(Skies::FAR), went, moves);
        let two = |went: i64, moves: bool| (2, Some(Skies::NEAR), went, moves);
        // (The ticks that System 7's computer says, those that the galaxy's does, and the tick of the picture, their last one.)
        let sees = |near: &[u64], round: &[u64], at: u64| {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), Skies::FAR, 101);
            for tick in 99..=at {
                let named = (tick <= 100).then_some(2);
                let near = near.iter().filter(|said| **said == tick);
                near.for_each(|at| skies.near_says(*at, named.as_slice()));
                let round = round.iter().filter(|said| **said == tick);
                round.for_each(|at| skies.galaxy_says(*at, &[]));
            }
            skies.galaxy_relays(Skies::FAR, 100, &[1]);
            skies.sees(at)
        };
        let all: Vec<u64> = (99..=120).collect();
        assert_eq!(sees(&all, &all, 103), [one(300, true), two(300, true)]);
        assert_eq!(sees(&all, &all, 104), [one(400, true), two(400, true)]);
        assert_eq!(
            sees(&[99, 100, 120], &[100, 120], 120),
            [one(0, false), two(0, false)]
        );
        assert_eq!(
            sees(&[99, 100, 110], &all, 110),
            [one(1_000, true), two(1_000, true)]
        );
        assert_eq!(sees(&[99, 100, 111], &all, 111), [one(1_100, true)]);
        assert_eq!(sees(&[120], &[100, 120], 120), [one(0, false)]);
        assert_eq!(
            sees(&[99, 100, 106], &[100, 106], 106),
            [one(600, true), two(600, true)]
        );
    }

    /// ★ G-PAUSE-STANDS 2, A WORD THAT WAS OLD WHEN EVERYBODY FELL SILENT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; FOUND by a
    /// wide run of the stories; written before its run). The orchestrator is out: behind tick 104 nobody speaks until tick 120. A thing stands
    /// where the picture had it in the last tick before that, and it faces so, also where its word is older. The ship 1 is in System 9 and
    /// the ship 2 in System 7. The last word of both is of tick 100, and System 7's first one behind the silence names the ship 2 no more. A
    /// tick is 100 mm of their way. PREDICTED on the text before: FAILS (both jump back to where they were at tick 100).
    #[test]
    fn g_pause_stands_an_old_word_goes_on_to_the_last_tick_before_the_silence() {
        let faces = |skies: &Skies, at: u64| [1, 2].map(|k| skies.turned(at, k));
        let there = |k: u64, parent: RealmId, moves: bool| (k, Some(parent), 400, moves);
        let mut late = Skies::default();
        (99..=100).for_each(|at| late.near_says(at, &[2]));
        (99..=104).for_each(|at| late.galaxy_says(at, &[]));
        (99..=100).for_each(|at| late.galaxy_relays(Skies::FAR, at, &[1]));
        let both = |moves: bool| [there(1, Skies::FAR, moves), there(2, Skies::NEAR, moves)];
        let sees = |skies: &Skies, at: u64| (skies.sees(at), faces(skies, at));
        assert_eq!(sees(&late, 104), (both(true).to_vec(), [4.0; 2]));
        late.near_says(120, &[]);
        late.galaxy_says(120, &[]);
        assert_eq!(sees(&late, 120), (both(false).to_vec(), [4.0; 2]));
    }

    /// ★ G-PAUSE-STANDS 3, SO DOES THE TURN THAT ANOTHER COMPUTER'S WORDS TELL (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; written
    /// before its run). The ship 4 leaves System 7 with tick 102, and one word alone has it in System 9, the one of that tick: how it turns,
    /// System 7's last two words say. Behind tick 103 nobody speaks until tick 110. The ship stands as it did at tick 103, three ticks of its
    /// way and of its turn from tick 100. PREDICTED on the text before: FAILS (it is back at its place of tick 102, and it turned for ten
    /// ticks).
    #[test]
    fn g_pause_stands_a_lone_word_turns_on_to_the_last_tick_before_the_silence() {
        let mut skies = Skies::default();
        for at in 99..=103 {
            skies.near_says(at, if at > 101 { &[] } else { &[4] });
            skies.galaxy_says(at, &[]);
        }
        skies.galaxy_relays(Skies::FAR, 101, &[]);
        skies.galaxy_relays(Skies::FAR, 102, &[4]);
        let sees = |skies: &Skies, at: u64| (skies.sees(at), skies.turned(at, 4));
        let stands = |moves: bool| (vec![(4, Some(Skies::FAR), 300, moves)], 3.0);
        assert_eq!(sees(&skies, 103), stands(true));
        skies.near_says(110, &[]);
        skies.galaxy_says(110, &[]);
        assert_eq!(sees(&skies, 110), stands(false));
    }

    /// ★ G-SAID (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; written before its run): each row names the
    /// tick of the word that it stands by, whatever the picture's tick is; a look ages by it. System 7 says each tick, and the
    /// galaxy's computer hangs behind its word of tick 102. The ship 3 flies in System 9, whose inside comes one hop later;
    /// then nothing moves there, and its computer says no word more. A quiet inside is as new as the galaxy's own word.
    /// PREDICTED: PASSES.
    #[test]
    fn g_said_each_row_names_the_tick_of_its_word() {
        let mut skies = Skies::default();
        (100..=104).for_each(|at| skies.near_says(at, &[2]));
        (100..=102).for_each(|at| skies.galaxy_says(at, &[]));
        (100..=101).for_each(|at| skies.galaxy_relays(Skies::FAR, at, &[3]));
        let said = |skies: &Skies, at: u64| {
            let of = [Skies::ship(2), Skies::ship(3), Skies::FAR, GALAXY];
            of.map(|realm| skies.said(at, realm))
        };
        assert_eq!(said(&skies, 101), [Some(101); 4]);
        let late = [Some(104), Some(101), Some(102), Some(102)];
        assert_eq!(said(&skies, 104), late);
        let own = skies.picture(104).chain_said;
        assert_eq!(own, [104, 102].map(UniverseTick));
        let mut quiet = Skies::default();
        (100..=104).for_each(|at| quiet.near_says(at, &[]));
        (100..=102).for_each(|at| quiet.galaxy_says(at, &[]));
        quiet.stands_since(Skies::FAR, 100, 100);
        let stands = |at: u64| quiet.said(at, Skies::ship(2));
        assert_eq!([101, 104].map(stands), [101, 102].map(Some));
    }

    /// ★ G-SAID, AN INSIDE THAT NOBODY RELAYS ANY MORE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a wide run
    /// of the stories; written before the cure). A carrier with a parked ship in its hangar flies out of System 7 with tick 101, and
    /// the galaxy's computer relays the hangar three ticks later. Nothing moves in the hangar, so its word is a quiet one: it is said
    /// at a beat, and it is as new as the word of the carrier itself. Where nobody relays it, nobody says it again. The parked ship
    /// stands by the last word then, and its look lives for as long as the ship is in the picture.
    ///
    /// RED on the text before: the ship stood by the galaxy's word of each tick. So its look grew old, and it went dark before it left.
    #[test]
    fn g_said_an_inside_that_nobody_relays_any_more_is_not_quiet() {
        let mut skies = Skies::default();
        let mut said = Vec::new();
        for at in 98..=106 {
            let is_there = at <= 100;
            skies.near_says(at, if is_there { &[5] } else { &[] });
            skies.galaxy_says(at, if is_there { &[] } else { &[5] });
            Skies::has_the_carrier(&mut skies.near, is_there);
            Skies::has_the_carrier(&mut skies.round, !is_there);
            let hangar = Skies::hangar(at, &[Skies::PARKED]);
            if at == 98 {
                Skies::relays_the_hangar(&mut skies.near, at, hangar);
            } else if at == 104 {
                Skies::relays_the_hangar(&mut skies.round, at, hangar);
            }
            said.push(skies.said(at, Skies::ship(Skies::PARKED)));
        }
        let by = [98, 99, 100, 98, 98, 98, 104, 105, 106];
        assert_eq!(said, by.map(Some));
    }

    /// ★ G-LAST-WORD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; written before its run), the table of a
    /// ship that a computer names no more:
    /// - it goes on for three ticks in which the player's own realm speaks, a lost level not counted;
    /// - and until somebody names it where the orchestrator's note says that it went to a computer that the picture hears. (RESTATED by F8-16c,
    ///   F30: for as long as another word of the picture is not newer than its last one. That kept a ship that ended too.);
    /// - where another computer names it, it is there once, by that one's word;
    /// - where two of them named it last, the later word speaks, and of two of one tick the one that knows its turn;
    /// - the realm that the player stands in is no leaver, and a row in a frame that is not the author's is no word.
    #[test]
    fn g_last_word_a_ship_that_left_goes_on_until_somebody_names_it() {
        let near = |went: i64| (2, Some(Skies::NEAR), went, true);
        let leaves = |near: &[u64], round: &[u64]| {
            let mut skies = Skies::default();
            skies.near_says(99, &[2]);
            skies.near_says(100, &[2]);
            near.iter().for_each(|at| skies.near_says(*at, &[]));
            round.iter().for_each(|at| skies.galaxy_says(*at, &[]));
            skies
        };
        let on_time = || leaves(&[101, 102, 103, 104], &[99, 100, 101, 102, 103, 104]);
        let skies = on_time();
        let seen = [100, 101, 103, 104].map(|at| skies.sees(at));
        assert_eq!(
            seen,
            [vec![near(0)], vec![near(100)], vec![near(300)], vec![]]
        );
        let skies = on_time();
        assert_eq!([101, 104].map(|at| skies.picture(at).rows_kept), [1, 0]);
        let skies = on_time();
        let said = [100, 101, 103, 104].map(|at| skies.said(at, Skies::ship(2)));
        assert_eq!(said, [Some(100), Some(100), Some(100), None]);
        let lossy = leaves(&[101, 103, 105], &[100, 101, 102, 103, 104, 105]);
        assert_eq!(lossy.sees(105), [near(500)]);
        // The ship 3 was parked in System 7 and flew off at tick 102: the statement of that tick names it no more, and the
        // galaxy's word of it is late. It stands where it was parked until then, for as long as one that moved goes on.
        let mut parked = leaves(&[101, 102, 103, 104, 105], &[99, 100, 101, 102, 103, 104]);
        let stands = |at: u64| {
            let mut row = Skies::ships(at, sys(), &[3]);
            row[0].pose.vel = DVec3::ZERO;
            row
        };
        parked
            .near
            .ingest_whole_roster(stands(100), UniverseTick(100));
        parked
            .near
            .ingest_whole_roster(Vec::new(), UniverseTick(102));
        let there = |at: u64| parked.sees(at).iter().any(|(k, ..)| *k == 3);
        assert_eq!(
            [100, 101, 102, 104, 105].map(there),
            [true, true, true, true, false]
        );
        // The galaxy's word is still the one of the tick in which the ship was named last. That says nothing of the ship, and the note does. ★ A
        // note that comes when the ship is out does not bring it back (RESTATED with F39).
        for noted_from in [101, 104, 105] {
            let mut late = leaves(&[101, 102, 103, 104, 105], &[99, 100]);
            let seen = [103, 104, 105].map(|at| {
                if at >= noted_from {
                    late.goes(Skies::ship(2), GALAXY, 101);
                }
                late.sees(at)
            });
            let there = |went: i64| Vec::from_iter((noted_from <= 104).then(|| near(went)));
            assert_eq!(
                seen,
                [vec![near(300)], there(400), there(500)],
                "{noted_from}"
            );
        }
        // The galaxy names it from tick 102 on.
        let mut named = leaves(&[101, 102], &[100, 101]);
        assert_eq!(named.sees(101), [near(100)]);
        named.galaxy_says(102, &[2]);
        assert_eq!(named.sees(102), [(2, Some(GALAXY), 200, true)]);
        assert_eq!(named.picture(102).rows_kept, 0);
        // It was in System 9 for two ticks more, and left that one too.
        let mut twice = leaves(&[101, 102, 103], &[100, 101, 102, 103]);
        for (at, ships) in [(100, &[][..]), (101, &[2]), (102, &[2]), (103, &[])] {
            twice.galaxy_relays(Skies::FAR, at, ships);
        }
        assert_eq!(twice.sees(103), [(2, Some(Skies::FAR), 300, true)]);
        // Both named it in tick 100 last, and only System 9 in tick 99 too: so System 9's words tell how it turns (RESTATED by F8-16c: the
        // one that tells the turn spoke, and now any of them can tell it).
        let mut alike = Skies::default();
        alike.near_says(100, &[2]);
        alike.near_says(101, &[]);
        alike.galaxy_says(101, &[]);
        for (at, ships) in [(99, &[2][..]), (100, &[2]), (101, &[])] {
            alike.galaxy_relays(Skies::FAR, at, ships);
        }
        assert_eq!(alike.turned(101, 2), 1.0);
        // The galaxy names System 7 no more, where the player stands. And a row of System 7's that is stated in the galaxy's
        // frame is none, nor one of System 9's.
        let mut odd = Skies::default();
        let alien = Skies::ships(100, galaxy(), &[3]);
        let says = level(UniverseTick(100), None, alien.clone());
        assert_eq!(odd.near.ingest_frame(says, &tuning()), Ingested::Applied);
        odd.near_says(101, &[]);
        odd.galaxy_says(100, &[]);
        let relays = odd
            .round
            .ingest_relay_level(Skies::FAR, UniverseTick(100), alien, &tuning());
        assert!(relays);
        odd.galaxy_relays(Skies::FAR, 101, &[]);
        let away = level(
            UniverseTick(101),
            Some(hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO)),
            Skies::ships(101, galaxy(), &[4]),
        );
        assert_eq!(odd.round.ingest_frame(away, &tuning()), Ingested::Applied);
        let drawn: Vec<RealmId> = odd.picture(101).rows.iter().map(|row| row.realm).collect();
        assert_eq!(drawn, [Skies::ship(4), GALAXY, Skies::FAR]);
    }

    /// ★ THE TURN THAT ANOTHER COMPUTER'S WORDS TELL STANDS IN THE PICTURE'S AXES (F8-16a, rule 16; written after a control
    /// showed that no gate held it): a ship turns about the second axis of a realm that lies a quarter turn about the first
    /// one against this one, so here it turns about the third.
    ///
    /// **Example.** A ship that rolls flies out of a planet's realm, which turns with the planet's day, into the star system.
    /// It rolls on about its own axis, however the planet lies.
    #[test]
    fn the_turn_that_other_words_tell_is_read_in_the_axes_of_the_picture() {
        let faces = DQuat::from_rotation_z(0.3);
        let told = Turning {
            facing: faces,
            spin: DVec3::Y * 0.5,
        };
        let lies = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let there = StampedPose {
            orient: lies * faces,
            ..StampedPose::at_rest(sys(), DVec3::X, UniverseTick(100))
        };
        let off = told.under(&there).distance(DVec3::Z * 0.5);
        assert!(off < 1.0e-12, "{off}");
    }

    /// A row that rides in the sky's own frame is past 29 AU, so nobody sees there how the thing is turned: it keeps the facing of
    /// its word. The words that would turn it speak in the axes of another frame.
    #[test]
    fn a_far_row_keeps_the_facing_of_its_word() {
        let told = Turning {
            facing: DQuat::IDENTITY,
            spin: DVec3::Y * 0.5,
        };
        let (at, tuning, spoken) = (UniverseTick(100), tuning(), Spoken::default());
        let fold = Folding {
            out: Composed::default(),
            rows: BTreeMap::new(),
            t: at,
            origin: Skies::NEAR,
            frames: vec![sys()],
            books: Vec::new(),
            sky_frame: Some(galaxy()),
            authors: &[Skies::NEAR],
            windows: &[],
            beyond: nothing_beyond(&spoken),
            tuning: &tuning,
            said: vec![at],
            others: BTreeMap::new(),
            gone: BTreeMap::new(),
            insides: BTreeMap::new(),
            whom: None,
            turned: BTreeMap::new(),
        };
        let left = LastWord {
            by: Known {
                said: at,
                turning: Some(told),
            },
            out: at,
            lacked: 0,
            frame: Skies::frame_of(Skies::ship(2)),
            pose: StampedPose::at_rest(sys(), DVec3::X, at),
            stratum: 0,
            parent: Skies::NEAR,
        };
        let turns = [sys(), galaxy()].map(|frame| {
            let row = ComposedRow {
                realm: Skies::ship(2),
                frame: Skies::frame_of(Skies::ship(2)),
                pose: StampedPose::at_rest(frame, DVec3::X, at),
                stratum: 0,
                parent: Some(Skies::NEAR),
                said: at,
            };
            fold.told_turn(&row, &[], std::slice::from_ref(&left))
        });
        assert_eq!(turns, [Some(DVec3::Y * 0.5), None]);
    }

    /// ★ THE ORDER IN WHICH REALMS FIND THEIR PLACE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6): each one behind those that
    /// it waits for, and one after the other by their number where nobody waits. A ring of realms that wait for each other opens at the
    /// least one that is left, and each realm comes once.
    #[test]
    fn realms_find_their_places_behind_those_whose_words_name_them() {
        let order = |open: &[u64], pairs: &[(u64, u64)]| -> Vec<RealmId> {
            let pairs = pairs.iter();
            let pairs: Vec<_> = pairs
                .map(|(first, next)| (Skies::ship(*first), Skies::ship(*next)))
                .collect();
            in_their_order(open.iter().copied().map(Skies::ship).collect(), &pairs)
        };
        let ships = |ships: &[u64]| ships.iter().copied().map(Skies::ship).collect::<Vec<_>>();
        assert_eq!(order(&[], &[]), []);
        assert_eq!(order(&[3, 1, 2], &[]), ships(&[1, 2, 3]));
        // The ship 1 stands in the ship 3, and that one in the ship 5, which left two computers' words.
        let nested = [(5, 3), (3, 1), (5, 3)];
        assert_eq!(order(&[1, 2, 3, 5], &nested), ships(&[2, 5, 3, 1]));
        // The ships 2 and 3 wait for each other, and the ship 1 for both.
        let ring = [(2, 3), (3, 2), (2, 1), (3, 1)];
        assert_eq!(order(&[1, 2, 3], &ring), ships(&[1, 2, 3]));
        let ring = [(2, 3), (3, 2), (3, 4)];
        assert_eq!(order(&[2, 3, 4], &ring), ships(&[2, 3, 4]));
    }

    /// ★ G-TURN-ELSEWHERE, THE NEW COMPUTER'S WORD SPEAKS (F8-16a, rule 16; written after a control showed that no gate held it):
    /// the ship 2 turned in System 7 up to tick 100. The galaxy's computer says at tick 101 alone where it is now, and then it
    /// is two ticks late. System 7's last words stand in the picture as the ones of who left. The ship turns on from the
    /// galaxy's word.
    ///
    /// **Example.** A ship that rolls flies out of System 7 beside a player, and the galaxy's computer is late for two ticks
    /// behind its first word of the ship. The ship rolls on evenly.
    #[test]
    fn g_turn_elsewhere_the_word_that_comes_turns_on_as_the_older_ones_tell() {
        let mut skies = Skies::default();
        for at in 98..=103 {
            skies.near_says(at, if at <= 100 { &[2] } else { &[] });
            if at <= 101 {
                skies.galaxy_says(at, if at == 101 { &[2] } else { &[] });
            }
        }
        let seen = [101, 102, 103].map(|at| skies.turned(at, 2));
        assert_eq!(seen, [1.0, 2.0, 3.0]);
        // Both words stand beside the picture's tick, and each one alone in its realm's words: the nearer one speaks, and the
        // other one tells no turn.
        let mut alone = Skies::default();
        alone.galaxy_says(99, &[]);
        alone.galaxy_relays(Skies::FAR, 99, &[2]);
        alone.near_says(101, &[2]);
        alone.galaxy_says(101, &[]);
        assert_eq!(alone.turned(101, 2), 1.0);
    }

    /// ★ G-TURN-ELSEWHERE, A SHIP THAT PARKS (F8-16a, rule 16; written after a control showed that no gate held it): the ship 2
    /// turned in System 9 up to tick 100, and System 7 states at tick 101 that it stands still there. Then System 7's computer
    /// is two ticks late. The ship faces as the statement says, whatever the words of System 9 tell of its turn.
    ///
    /// **Example.** A ship rolls into a hangar's realm and is moored there at once. It lies still, also where the hangar's
    /// computer is late for some ticks.
    #[test]
    fn g_turn_elsewhere_a_ship_that_parks_turns_no_more() {
        let mut skies = Skies::default();
        for at in 98..=103 {
            let named: &[u64] = if at <= 100 { &[2] } else { &[] };
            skies.galaxy_says(at, &[]);
            skies.galaxy_relays(Skies::FAR, at, named);
            if at <= 101 {
                skies.near_says(at, &[]);
            }
        }
        let mut parked = Skies::ships(101, sys(), &[2]);
        parked[0].pose.vel = DVec3::ZERO;
        skies.near.ingest_whole_roster(parked, UniverseTick(101));
        let seen = [101, 102, 103].map(|at| (skies.sees(at), skies.turned(at, 2)));
        let lies = (vec![(2, Some(Skies::NEAR), 100, false)], 1.0);
        assert_eq!(seen, [lies.clone(), lies.clone(), lies]);
    }

    /// ★ G-TURN-ELSEWHERE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by M30 on the real path;
    /// written before its run): A SHIP TURNS ON AS IT DID IN THE REALM THAT IT LEFT. A row states no turn, and of a ship that
    /// came one tick ago the new realm's computer said one word alone. Four ways, each one with that word late: out of System
    /// 7, into System 9, out of System 9, and out of System 7 as the galaxy's ring alone still knows it. Then the ends of it:
    /// two words of the new computer tell the turn themselves; nobody knows it where the old one said one word too; and a
    /// word from before a silence of everybody tells none.
    ///
    /// PREDICTED on the text before: in each of the four ways the ship stands as it stood in that one word, 1 or 2 ticks of
    /// its turn behind.
    ///
    /// **Example.** A player floats in the galaxy beside System 9, and a hull that rolls flies in. What is inside System 9
    /// reaches the player one hop later than the galaxy's own word. The hull rolls on evenly over the edge. Before, it stood
    /// still for one tick there, and then it jumped.
    #[test]
    fn g_turn_elsewhere_a_ship_turns_on_as_it_did_where_it_left() {
        type Said<'a> = &'a [(u64, &'a [u64])];
        // (What System 7's computer says, what the galaxy's does, and what it relays of System 9.)
        let hears = |near: Said, round: Said, far: Said| {
            let mut skies = Skies::default();
            near.iter()
                .for_each(|(at, ships)| skies.near_says(*at, ships));
            round
                .iter()
                .for_each(|(at, ships)| skies.galaxy_says(*at, ships));
            let relays = |(at, ships): &(u64, &[u64])| skies.galaxy_relays(Skies::FAR, *at, ships);
            far.iter().for_each(relays);
            skies
        };
        let nobody: &[u64] = &[];
        let (named, left) = (&[2][..], [(101, nobody), (102, nobody), (103, nobody)]);
        let then = [(99, named), (100, named)];
        let gone = [&then[..], &left[..]].concat();
        let quiet = [(99, nobody), (100, nobody), left[0], left[1], left[2]];
        let once = [(101, named)];
        // Out of System 7: the galaxy's newest word is of tick 101.
        let out = hears(&gone, &[(100, nobody), (101, named)], &[]);
        assert_eq!([101, 102, 103].map(|at| out.turned(at, 2)), [1.0, 2.0, 3.0]);
        assert_eq!(out.sees(103), [(2, Some(GALAXY), 300, true)]);
        // Into System 9: its first word of the ship is one tick behind the galaxy's level.
        let into = hears(&quiet, &gone[..4], &[(100, nobody), once[0]]);
        assert_eq!(into.sees(102), [(2, Some(Skies::FAR), 200, true)]);
        assert_eq!(into.turned(102, 2), 2.0);
        // Out of System 9.
        let back = hears(&quiet, &[(100, nobody), (101, named)], &gone[..3]);
        assert_eq!(back.turned(103, 2), 3.0);
        // Out of System 7, whose window opened in that tick: the galaxy relayed its inside of the two ticks before.
        let mut opened = hears(&left, &[(100, nobody), (101, named)], &[]);
        for (at, ships) in then {
            opened.galaxy_relays(Skies::NEAR, at, ships);
        }
        assert_eq!(opened.turned(103, 2), 3.0);
        // The galaxy's second word: it knows the turn itself, whatever System 7 said last.
        let known = hears(&gone, &[(100, nobody), (101, named), (102, named)], &[]);
        assert_eq!(known.turned(103, 2), 3.0);
        // Out of System 9, whose computer hangs behind tick 100: no word of it says that the ship left (FOUND by a review).
        let hangs = hears(&quiet, &[(100, nobody), (101, named)], &then);
        assert_eq!(
            [101, 102, 103].map(|at| hangs.turned(at, 2)),
            [1.0, 2.0, 3.0]
        );
        // Nobody knows the turn: the ship keeps its facing.
        let new = hears(&gone[1..], &[(100, nobody), (101, named)], &[]);
        assert_eq!(new.turned(103, 2), 1.0);
        // Everybody was silent behind the last word, and can have paused. The new word says how the ship stands now, and it
        // turns on from there as it did before (RESTATED: the facing was taken from the old word, so no turn was. PREDICTED on
        // the text before: FAILS, 20 ticks in place of 21).
        let near = [then[0], then[1], (120, nobody), (121, nobody)];
        let paused = hears(&near, &[(100, nobody), (120, named)], &[]);
        assert_eq!(paused.turned(121, 2), 21.0);
        // A word of the picture's own tick is no guess: the ship stood still in the tick of the edge. ★ And one tick later the
        // new word says how it stands, and the old ones say its turn alone (CORRECTED; FOUND by a wide run of the stories: the
        // facing was carried on from the old word, over a pause. PREDICTED on the text before: FAILS, 2 ticks in place of 1).
        let mut stops = hears(&gone, &[(100, nobody), (101, nobody)], &[]);
        let mut rows = Skies::ships(100, galaxy(), named);
        rows[0].pose.universe_tick = UniverseTick(101);
        let hop = Some(hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO));
        let says = level(UniverseTick(101), hop, rows);
        assert_eq!(stops.round.ingest_frame(says, &tuning()), Ingested::Applied);
        assert_eq!([101, 102].map(|at| stops.turned(at, 2)), [0.0, 1.0]);
    }

    /// ★ G-TURN-ELSEWHERE, ONE THAT CAME AND WENT (F8-16c, ruling PH83; the step 1 plan's §3.126, rules 16 and 17; FOUND by a wide run of
    /// the stories; written before the cure): A LAST WORD THAT STANDS ALONE TELLS NO TURN, SO THE OLDER LAST WORDS TELL IT. The ship 2 rolls
    /// in the galaxy up to tick 100. It flies into System 9, whose computer names it in tick 101 alone, and with tick 102 it flies out
    /// again. The galaxy's computer names it from tick 106 on.
    /// - The ship rolls on evenly in each picture. PREDICTED on the text before: FAILS (from tick 102 on it stands as it stood at tick 101,
    ///   until the galaxy's computer names it).
    ///
    /// **Example.** A ship that rolls cuts the corner of a star system. Behind that the galaxy's computer is late for half a second. Before,
    /// the ship stopped its roll in the picture of each player who looked on, and then it jumped round.
    #[test]
    fn g_turn_elsewhere_a_ship_that_came_and_went_turns_on() {
        let (rolls, nobody) = (&[2][..], &[][..]);
        let mut skies = Skies::default();
        skies.goes(Skies::ship(2), Skies::FAR, 101);
        skies.goes(Skies::ship(2), GALAXY, 102);
        let mut turned = Vec::new();
        for at in 98..=106 {
            let is_out = (at <= 100) | (at >= 106);
            skies.near_says(at, nobody);
            skies.galaxy_says(at, if is_out { rolls } else { nobody });
            skies.galaxy_relays(Skies::FAR, at, if at == 101 { rolls } else { nobody });
            turned.extend((at >= 101).then(|| skies.turned(at, 2)));
        }
        assert_eq!(turned, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    }

    /// ★ G-TURN-ELSEWHERE, OF TWO COMPUTERS THAT TELL THE TURN THE NEARER ONE DOES (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16;
    /// found by a condition of the fold that no gate held; written before the cure). System 7's computer hangs since tick 91, and the ship 2
    /// turned there three times as fast. System 9's computer says up to tick 100 how the ship turns since. The galaxy's computer names it in
    /// tick 101 alone, and that word speaks.
    /// - In the picture of tick 102 the ship turned on by one tick of its turn in System 9. PREDICTED on the text before: FAILS (by three
    ///   ticks: the words of System 7 were read first, and they are ten ticks older).
    #[test]
    fn g_turn_elsewhere_of_two_computers_that_tell_it_the_nearer_one_does() {
        let mut skies = Skies::default();
        for at in [90, 91] {
            let rolls = Skies::turner(at, sys(), (2, 3.0));
            let says = level(UniverseTick(at), None, vec![rolls]);
            assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
        }
        for at in 90..=101 {
            skies.galaxy_says(at, if at == 101 { &[2] } else { &[] });
        }
        for at in [99, 100] {
            skies.galaxy_relays(Skies::FAR, at, &[2]);
        }
        assert_eq!(skies.turned(102, 2), 2.0);
    }

    /// ★ G-TURN-ENDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by a review): WHAT ENDED ITS TURN
    /// STANDS FROM THE SECOND WORD ON THAT SAYS SO. The ship 1 turns on the spot in System 9 up to tick 100, and the galaxy
    /// relays System 9's inside. An inside in which nothing moves is relayed once in a beat, so the picture of tick 104 reads
    /// the last word. With the words of the ticks 98 to 100 alone the ship turns on by four ticks of its turn, because no word
    /// tells the end. System 9's computer says the last facing once more in tick 101 (G-RELAY-TURN-ENDS): the ship stands.
    ///
    /// **Example.** A pilot turns a parked ship on its pad and lets it stand. A player who floats beside System 7 sees it stop.
    #[test]
    fn g_turn_ends_a_ship_that_ended_its_turn_stands_in_a_quiet_inside() {
        let turned = |relays: std::ops::RangeInclusive<u64>| {
            let mut skies = Skies::default();
            for at in 98..=104 {
                skies.near_says(at, &[]);
                skies.galaxy_says(at, &[]);
            }
            for at in relays {
                let faces_as = Skies::ships(at.min(100), Skies::frame_of(Skies::FAR), &[1]);
                let mut rows = faces_as;
                rows[0].pose.universe_tick = UniverseTick(at);
                rows[0].pose.vel = DVec3::ZERO;
                let (far, at) = (Skies::FAR, UniverseTick(at));
                assert!(skies.round.ingest_relay_level(far, at, rows, &tuning()));
            }
            skies.turned(104, 1)
        };
        assert_eq!([turned(98..=100), turned(98..=101)], [4.0, 0.0]);
    }

    /// ★ G-INSIDE-GOES-ALONG 1, OUT OF THE PLAYER'S REALM (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND by a
    /// condition of the fold that no gate held; written before the rule). The carrier flies out of System 7 with tick 101, with a
    /// ship that flies in its hangar and one that is parked there. The galaxy's computer relays the hangar 1, 2 or 5 ticks later,
    /// because the carrier's own computer says it to the galaxy only when it heard where the carrier is now. Each relay comes in its
    /// tick, or one hop later. The galaxy says three ticks behind the crossing that the carrier is in range. (★ RESTATED by stage S6 of F8-17b, rule (q): it was six
    /// ticks. A level names whom any player has in range, so a carrier that no list of this player names for longer than that is out of range here.)
    /// - Both ships are in each picture, at their places in the carrier, and the one that flies turns evenly. PREDICTED on the text
    ///   before: FAILS (both are out for 1, 2 and 5 pictures, and where the relay comes later than the list, longer).
    /// - Nobody counts such a hangar as one with no place, and no gauge of a late relay reads it.
    ///
    /// **Example.** A carrier with a shuttle in its open hangar flies out of System 7. A player beside the edge sees the shuttle go
    /// with it. Before, the shuttle vanished for a fifth of a second and came back.
    #[test]
    fn g_inside_goes_along_out_of_the_players_realm() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        for (later, hop) in [(1, 0), (2, 0), (5, 0), (1, 1), (2, 1), (5, 1)] {
            let mut skies = Skies::default();
            let (mut seen, mut gauges) = (Vec::new(), Vec::new());
            // (Two ticks before the first picture: a thing that one word alone names does not turn.)
            for at in 93..=112 {
                let is_there = at <= 100;
                skies.near_says(at, if is_there { &[5] } else { &[] });
                skies.galaxy_says(at, if is_there { &[] } else { &[5] });
                let said: u64 = at - hop;
                let hangar = Skies::hangar(said, &[2, 3]);
                if said <= 100 {
                    Skies::relays_the_hangar(&mut skies.near, said, hangar);
                } else if said >= 100 + later {
                    Skies::relays_the_hangar(&mut skies.round, said, hangar);
                }
                Skies::has_the_carrier(&mut skies.near, is_there);
                Skies::has_the_carrier(&mut skies.round, at >= 104);
                if at < 95 {
                    continue;
                }
                seen.push(skies.holds(at, &Skies::hangar(at, &[2, 3])));
                let picture = skies.picture(at);
                gauges.push((
                    picture.relay_unrostered,
                    picture.relay_stamp_missing,
                    picture
                        .relay_stamp_skew_ticks
                        .max(picture.relay_moving_skew_ticks)
                        <= hop,
                    picture.dedup_disagree,
                ));
            }
            let all = |round| vec![(2, carrier, true), (3, carrier, true), (5, round, true)];
            let before = std::iter::repeat_n(all(Some(Skies::NEAR)), 6);
            let behind = std::iter::repeat_n(all(Some(GALAXY)), 12);
            let flies: Vec<_> = before.chain(behind).collect();
            assert_eq!(
                seen, flies,
                "the next relay {later} ticks later, {hop} hops"
            );
            assert_eq!(gauges, [(0, 0, true, 0); 18]);
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 2, WHERE THE OLD COMPUTER HANGS (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; written
    /// before the rule). The galaxy's computer hangs behind tick 97. The carrier flies into System 7 with tick 99 and turns off its old
    /// way there, by 3 m a tick. A ship in its hangar stopped at tick 98, and System 7's computer relays the hangar from tick 101 on.
    /// - In each picture the ship stands in the carrier where the carrier IS, and behind tick 101 where it stopped. PREDICTED on the
    ///   text before: FAILS (the galaxy's word of tick 97 speaks for the hangar in each picture: the ship flies on, in the
    ///   carrier's old place).
    #[test]
    fn g_inside_goes_along_where_the_old_computer_hangs() {
        let carrier = Skies::ship(Skies::CARRIER);
        let mut skies = Skies::default();
        Skies::has_the_carrier(&mut skies.round, true);
        let mut stood = Vec::new();
        for at in 95..=108 {
            if at <= 97 {
                skies.galaxy_says(at, &[5]);
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[2]));
            }
            let named: &[u64] = if at >= 99 { &[5] } else { &[] };
            let mut rows = Skies::ships(at, sys(), named);
            let aside = DVec3::Z * (3.0 * (at as f64 - 98.0));
            for row in &mut rows {
                let there = StampedPose::at_rest(sys(), pm(&row.pose) + aside, UniverseTick(at));
                row.pose.pos = there.pos;
            }
            let is_at = rows.first().map(|row| row.pose);
            let says = level(UniverseTick(at), None, rows);
            assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
            skies.spoken.hear(UniverseTick(at), &tuning());
            if at == 99 {
                Skies::has_the_carrier(&mut skies.near, true);
            }
            if at >= 101 {
                let mut stopped = Skies::hangar(98, &[2]);
                stopped[0].pose.vel = DVec3::ZERO;
                stopped[0].pose.universe_tick = UniverseTick(at);
                Skies::relays_the_hangar(&mut skies.near, at, stopped);
            }
            let Some(is_at) = is_at else {
                continue;
            };
            let picture = skies.picture(at);
            let ship = composed_in(&picture.rows, Skies::ship(2)).expect("the ship in the hangar");
            assert_eq!(ship.parent, Some(carrier));
            let there = is_at.orient.inverse() * (pm(&ship.pose) - pm(&is_at));
            assert!(there.with_x(0.0).length() < 1.0e-3, "tick {at}: {there}");
            stood.push((there.x * 1_000.0).round() as i64);
        }
        let stopped = std::iter::repeat_n(19_800, 8);
        let stands: Vec<i64> = [19_900, 20_000].into_iter().chain(stopped).collect();
        assert_eq!(stood, stands);
    }

    /// ★ G-INSIDE-GOES-ALONG 3, IN A CARRIER THAT NOBODY NAMES YET (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; written
    /// before the rule). The carrier flies out of System 7 with tick 101, and each word of the galaxy's computer comes three ticks late.
    /// So for three pictures the carrier goes on by its last word (rule 17). One ship flies in its hangar, and the parked one ended at
    /// tick 99.
    /// - The one that flies is in each picture. PREDICTED on the text before: FAILS (it is out from tick 101 on).
    /// - The one that ended goes on for three ticks as anywhere (rule 17), also in the picture of tick 101, and then it is gone.
    #[test]
    fn g_inside_goes_along_in_a_carrier_that_nobody_names_yet() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let mut skies = Skies::default();
        Skies::has_the_carrier(&mut skies.near, true);
        let mut seen = Vec::new();
        for at in 95..=112 {
            skies.near_says(at, if at <= 100 { &[5] } else { &[] });
            let late: u64 = at - 3;
            skies.galaxy_says(late, if late <= 100 { &[] } else { &[5] });
            let ships = |said: u64| if said <= 98 { &[2, 3][..] } else { &[2] };
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, ships(at)));
            }
            if late >= 102 {
                Skies::relays_the_hangar(&mut skies.round, late, Skies::hangar(late, ships(late)));
            }
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            Skies::has_the_carrier(&mut skies.round, late >= 101);
            seen.push(skies.holds(at, &Skies::hangar(at, &[2, 3])));
        }
        let is_seen = |at: u64| {
            let round = if at <= 103 { Skies::NEAR } else { GALAXY };
            let parked = (at <= 101).then_some((3, carrier, true));
            let first = [(2, carrier, true)].into_iter().chain(parked);
            first.chain([(5, Some(round), true)]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 4, WHO LEAVES THE HANGAR BEHIND THE CROSSING (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// written before the rule). The carrier flies out of System 7 with tick 101, and the galaxy's computer relays its hangar from tick
    /// 105 on.
    /// - The ship 2 flies out of the hangar into the galaxy with tick 102: it is in each picture once, from then on where the galaxy
    ///   says it. No two words of one tick are compared for it: the hangar's last word is of tick 100.
    /// - The parked ship ended at tick 102. The first word that lacks it is the one of tick 105, so it goes with tick 108.
    ///
    /// PREDICTED on the text before: FAILS (both are out in the picture of tick 101, and the parked one for good).
    #[test]
    fn g_inside_goes_along_who_leaves_the_hangar_is_no_ghost() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let mut skies = Skies::default();
        let (mut seen, mut twice) = (Vec::new(), 0);
        for at in 95..=112 {
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            Skies::has_the_carrier(&mut skies.round, at >= 101);
            skies.near_says(at, if at <= 100 { &[5] } else { &[] });
            let named: &[u64] = match at {
                ..=100 => &[],
                101 => &[5],
                _ => &[2, 5],
            };
            skies.galaxy_says(at, named);
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
            }
            if at >= 105 {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[]));
            }
            seen.push(skies.holds(at, &Skies::hangar(at, &[2, 3])));
            twice += skies.picture(at).dedup_disagree;
        }
        let is_seen = |at: u64| {
            let round = if at <= 100 { Skies::NEAR } else { GALAXY };
            let flies = if at <= 101 { carrier } else { Some(GALAXY) };
            let parked = (at <= 107).then_some((3, carrier, true));
            let first = [(2, flies, true)].into_iter().chain(parked);
            first.chain([(5, Some(round), true)]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
        assert_eq!(twice, 0, "two words of one tick for one ship");
    }

    /// ★ G-INSIDE-GOES-ALONG 5, AWAY AND BACK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; written before the rule).
    /// The carrier flies out of System 7 with tick 101 and comes back with tick 106. System 7's computer relays the hangar up to tick
    /// 100 and again from tick 108 on, and the galaxy's one from tick 102 to 104. The ship 2 stops in the hangar at tick 103, and the
    /// parked one ends there with that tick.
    /// - Of the two computers the one whose word of the hangar is the nearest speaks, wherever the carrier is: from tick 103 on the ship
    ///   2 stands where it stopped. PREDICTED on the text before: FAILS (at tick 101 both are out, and behind the return the ship 2
    ///   flies on by System 7's word of tick 100).
    /// - The parked one goes on for three ticks, and no older word brings it back, not behind the return and not where System 7's
    ///   computer speaks of the hangar again.
    #[test]
    fn g_inside_goes_along_away_and_back() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let hangar = |at: u64| {
            let ships: &[u64] = if at <= 102 { &[2, 3] } else { &[2] };
            let mut rows = Skies::hangar(at.min(103), ships);
            if at >= 103 {
                rows[0].pose.vel = DVec3::ZERO;
            }
            for row in &mut rows {
                row.pose.universe_tick = UniverseTick(at);
            }
            rows
        };
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=112 {
            let is_away = (101..=105).contains(&at);
            skies.near_says(at, if is_away { &[] } else { &[5] });
            skies.galaxy_says(at, if is_away { &[5] } else { &[] });
            if (at <= 100) | (at >= 108) {
                Skies::relays_the_hangar(&mut skies.near, at, hangar(at));
            }
            if (102..=104).contains(&at) {
                Skies::relays_the_hangar(&mut skies.round, at, hangar(at));
            }
            Skies::has_the_carrier(&mut skies.near, !is_away);
            Skies::has_the_carrier(&mut skies.round, is_away);
            // (The parked one stands where it was parked for as long as it goes on.)
            let mut truth = hangar(at);
            truth.extend((at > 102).then(|| Skies::hangar(at, &[3])[0]));
            seen.push(skies.holds(at, &truth));
        }
        let is_seen = |at: u64| {
            let is_away = (101..=105).contains(&at);
            let round = if is_away { GALAXY } else { Skies::NEAR };
            let parked = (at <= 105).then_some((3, carrier, true));
            let first = [(2, carrier, true)].into_iter().chain(parked);
            first.chain([(5, Some(round), true)]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 6, A HANGAR THAT NOBODY RELAYS ANY MORE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// written before the rule). The carrier flies out of System 7 with tick 101 and is in range in the galaxy, whose computer never says what is in it.
    /// - The ship in its hangar goes on for as long as a look lives, seven levels behind the last word, and then it is gone. PREDICTED
    ///   on the text before: FAILS (it is out from tick 101 on).
    /// - ★ Such a hangar is no late computer: the ship 1, which ended in System 7 with tick 102, goes on for three ticks and no longer.
    ///   PREDICTED on the text before: PASSES (a guard: a first form of the rule keeps the ship 1 up to tick 107).
    #[test]
    fn g_inside_goes_along_for_as_long_as_a_look_lives() {
        let mut skies = Skies::default();
        Skies::has_the_carrier(&mut skies.near, true);
        let mut seen = Vec::new();
        for at in 95..=112 {
            let named: &[u64] = match at {
                ..=100 => &[1, 5],
                101 => &[1],
                _ => &[],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at <= 100 { &[] } else { &[5] });
            Skies::has_the_carrier(&mut skies.round, at > 100);
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2]));
            }
            skies.near.prune_stale(&tuning());
            let ships = skies.holds(at, &Skies::hangar(at, &[2])).into_iter();
            seen.push(ships.map(|(ship, ..)| ship).collect::<Vec<_>>());
        }
        let is_seen = |at: u64| {
            let ended = (at <= 104).then_some(1);
            let inside = (at <= 107).then_some(2);
            let ships = ended.into_iter().chain(inside);
            ships.chain([5]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 7, WHO DOCKED A MOMENT AGO STAYS DOCKED (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; FOUND
    /// by a story with a shuttle that docks; written before the cure). The ship 3, with the ship 1 in it, docks into the carrier with
    /// tick 101, and the carrier flies out of System 7 with tick 105. The galaxy's list of who is in range names it from then on. The
    /// levels come on another lane: they name it from tick 108 on, and the galaxy relays its hangar from tick 110 on.
    /// - The ship 3 stands in the hangar from tick 101 on. PREDICTED on the text before: FAILS in the pictures of the ticks 105 to 107
    ///   (the carrier goes on by its last word there, and the ship 3 stands beside it, by the older last word that System 7 said of
    ///   it).
    /// - ★ The ship 1 stands in the ship 3 where the picture has that one, for as long as a look lives behind the last word that somebody
    ///   relayed of it. PREDICTED on the text before: FAILS in the same three pictures.
    ///
    /// **Example.** A shuttle lands in the open hangar of a carrier, and a fifth of a second later the carrier flies out of System 7.
    /// A player beside the edge sees the shuttle in the hangar all along. Before, it hung in the sky behind the carrier for some ticks.
    #[test]
    fn g_inside_goes_along_who_docked_a_moment_ago_stays_docked() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 101);
        let mut seen = Vec::new();
        for at in 93..=112 {
            let named: &[u64] = match at {
                ..=100 => &[3, 5],
                101..=104 => &[5],
                _ => &[],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at >= 108 { &[5] } else { &[] });
            let aboard = Skies::hangar(at, if at <= 100 { &[2] } else { &[2, 3] });
            let in_it = Skies::ships(at, Skies::frame_of(docks), &[1]);
            match at {
                ..=104 => Skies::relays_the_hangar(&mut skies.near, at, aboard),
                110.. => Skies::relays_the_hangar(&mut skies.round, at, aboard),
                _ => {}
            }
            if at <= 100 {
                let (near, at, rows) = (&mut skies.near, UniverseTick(at), in_it.clone());
                assert!(near.ingest_relay_level(docks, at, rows, &tuning()));
            }
            Skies::has(&mut skies.near, 3, at <= 100);
            Skies::has_the_carrier(&mut skies.near, at <= 104);
            Skies::has_the_carrier(&mut skies.round, at >= 105);
            skies.near.prune_stale(&tuning());
            let inside = [Skies::hangar(at, &[2, 3]), in_it].concat();
            seen.push(skies.holds(at, &inside));
        }
        let is_seen = |at: u64| {
            let round = if at <= 107 { Skies::NEAR } else { GALAXY };
            let stands = if at <= 100 { Skies::NEAR } else { carrier };
            let drone = (at <= 107).then_some((1, Some(docks), true));
            let ships = [
                (2, Some(carrier), true),
                (3, Some(stands), true),
                (5, Some(round), true),
            ];
            drone.into_iter().chain(ships).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (93..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 8, WHO DOCKS RIGHT BEFORE THE CROSSING FLIES ON (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6
    /// and 17; FOUND by a wide run of the stories; written before the cure). The ship 3 docks into the carrier with tick 104, and the
    /// carrier flies out of System 7 with tick 105. The last word of the hangar on this side is of tick 103, so it does not name the
    /// ship. The galaxy's computer relays the hangar from tick 110 on, and says two ticks behind the first level that names the carrier that it is in range. The
    /// orchestrator's notes say that the ship went into the carrier, and the carrier into the galaxy.
    /// - The picture has the hangar all along, so the ship flies on by its last word until somebody whom the picture reads names it
    ///   there. PREDICTED on the text before: FAILS (it is out in the pictures of the ticks 107 to 110: the rule asked for the list of
    ///   who is in range alone).
    /// - ★ The same where the galaxy's levels name the carrier from tick 109 on. Until then nobody names it, and it goes on by its last word.
    ///   The ship waits until the carrier has its place, although its number is the lower one (F33; FOUND by a second reading of the
    ///   rule). PREDICTED on the text before: FAILS in the pictures of the ticks 107 and 108 (the ship is out). (★ RESTATED with F34: that
    ///   carrier came a moment ago, so the picture reads what is in it before the list names it, and the ship is in the hangar from tick
    ///   110 on. ★ RESTATED with F46, for the first case too: System 7's window shows the hangar still, so the picture reads all words of it,
    ///   also those of the galaxy's window, whose list names the carrier one tick later.)
    /// - ★ The ends of it (guards, PREDICTED to pass on the text before). Where the carrier ended with tick 105, nobody has it, and the
    ///   ship is out with it. And a carrier that System 7's computer has out of its range tells the picture nothing of its hangar, so
    ///   a ship that docks there is out after three ticks. (★ RESTATED by stage S6 of F8-17b, rule (q): that carrier itself is in no picture.)
    #[test]
    fn g_inside_goes_along_who_docks_right_before_the_crossing_flies_on() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        for named_from in [105, 109] {
            let mut skies = Skies::default();
            skies.goes(docks, carrier, 104);
            let mut seen = Vec::new();
            for at in 93..=112 {
                let named: &[u64] = match at {
                    ..=103 => &[3, 5],
                    104 => &[5],
                    _ => &[],
                };
                if at == 105 {
                    skies.goes(carrier, GALAXY, at);
                }
                skies.near_says(at, named);
                skies.galaxy_says(at, if at >= named_from { &[5] } else { &[] });
                match at {
                    ..=103 => {
                        Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2]));
                    }
                    110.. => {
                        Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[2, 3]));
                    }
                    _ => {}
                }
                Skies::has_the_carrier(&mut skies.near, at <= 104);
                Skies::has_the_carrier(&mut skies.round, at >= named_from + 2);
                seen.push(skies.holds(at, &Skies::hangar(at, &[2, 3])));
            }
            let is_seen = |at: u64| {
                let round = if at < named_from { Skies::NEAR } else { GALAXY };
                let stands = if at >= 110 { carrier } else { Skies::NEAR };
                vec![
                    (2, Some(carrier), true),
                    (3, Some(stands), true),
                    (5, Some(round), true),
                ]
            };
            let flies: Vec<_> = (93..=112).map(is_seen).collect();
            assert_eq!(
                seen, flies,
                "the galaxy names the carrier from tick {named_from} on"
            );
        }
        let ends = |is_over: bool| {
            let mut skies = Skies::default();
            skies.goes(docks, carrier, 104);
            let mut seen = Vec::new();
            for at in 93..=112 {
                let named: &[u64] = match at {
                    ..=103 => &[3, 5],
                    104 => &[5],
                    _ if is_over => &[],
                    _ => &[5],
                };
                skies.near_says(at, named);
                skies.galaxy_says(at, &[]);
                Skies::relays_the_hangar(
                    &mut skies.near,
                    at.min(103),
                    Skies::hangar(at.min(103), &[]),
                );
                Skies::has_the_carrier(&mut skies.near, is_over & (at <= 104));
                // (Nobody has the carrier in range, so its hangar with no place is no fault of the levels.)
                assert_eq!(skies.picture(at).relay_unrostered, 0, "tick {at}");
                let ships = skies.stand(at).into_iter();
                seen.push(ships.map(|(k, _)| k).collect::<Vec<_>>());
            }
            seen
        };
        let until = |last: [u64; 2]| {
            let is_there = move |at: u64| {
                let ships = [3, 5].into_iter().zip(last);
                ships.filter_map(move |(k, last)| (at <= last).then_some(k))
            };
            let there = (93..=112).map(|at| is_there(at).collect::<Vec<_>>());
            there.collect::<Vec<_>>()
        };
        assert_eq!(ends(true), until([107, 107]));
        assert_eq!(ends(false), until([106, 0]));
    }

    /// ★ G-INSIDE-GOES-ALONG 9, NO OLD WORD BRINGS ANYBODY BACK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide
    /// run of the stories; written before the cure). The ship 1 docks into the carrier in System 9 with tick 101. The galaxy relays the
    /// inside of System 9 and nothing of what is in a ship there, so the ship leaves the picture. With tick 108 the carrier flies out of
    /// System 9 into the galaxy, whose list names it from tick 109 on. The galaxy relays its hangar from tick 112 on.
    /// - The ship 1 flies on for three ticks, and it is back when the galaxy tells of the hangar. PREDICTED on the text before: FAILS (it
    ///   is back in the pictures of the ticks 109 and 110, by its word of tick 100: the note says that it is in the carrier, and the
    ///   carrier is in range).
    ///
    /// **Example.** A shuttle lands in a carrier's hangar far off in System 9. Half a second later the carrier flies out beside a player,
    /// and turns. The hangar is told of some ticks later, and the shuttle is in it. Before, a second shuttle flew beside the carrier in
    /// these ticks, on the way that it had half a second ago.
    #[test]
    fn g_inside_goes_along_no_old_word_brings_anybody_back() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 101);
        skies.goes(carrier, GALAXY, 108);
        let mut seen = Vec::new();
        for at in 93..=114 {
            let named: &[u64] = match at {
                ..=100 => &[1, 5],
                101..=107 => &[5],
                _ => &[],
            };
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if at >= 109 { &[5] } else { &[] });
            skies.galaxy_relays(Skies::FAR, at, named);
            if at >= 112 {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[1]));
            }
            Skies::has_the_carrier(&mut skies.round, at >= 109);
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let stands = if at <= 103 { Skies::FAR } else { carrier };
            let ship = ((at <= 103) | (at >= 112)).then_some((1, Some(stands)));
            let round = if at <= 108 { Skies::FAR } else { GALAXY };
            let ships = ship.into_iter().chain([(5, Some(round))]);
            ships.collect::<Vec<_>>()
        };
        let flies: Vec<_> = (93..=114).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 10, WHO IS IN RANGE NOW SAYS NOTHING OF WHO LEFT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// FOUND by a wide run of the stories; written before the cure). The carrier flies out of System 7 with tick 101. System 7's computer
    /// says so in time, and its list of who is in range names the carrier no more. The galaxy's computer is one tick late, so the
    /// picture is of tick 100, in which the carrier was in System 7.
    /// - The two ships in its hangar are in that picture. PREDICTED on the text before: FAILS (both are out: the level of tick 100 names
    ///   the carrier, and the list of now does not).
    #[test]
    fn g_inside_goes_along_who_left_is_judged_by_no_list_of_now() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let mut skies = Skies::default();
        for at in 93..=101 {
            skies.near_says(at, if at <= 100 { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            if at <= 100 {
                skies.galaxy_says(at, &[]);
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
            }
        }
        let seen = skies.holds(100, &Skies::hangar(100, &[2, 3]));
        let round = Some(Skies::NEAR);
        assert_eq!(
            seen,
            [(2, carrier, true), (3, carrier, true), (5, round, true)]
        );
    }

    /// ★ G-INSIDE-GOES-ALONG 11, WHERE THE LEVELS ARE LATE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6; found by reading;
    /// written before the cure). The levels of System 7's computer come two ticks late, and what it relays comes in time: these are two
    /// lanes. The ship 3, with the ship 1 in it, docks into the carrier with tick 101. So for two pictures System 7's late level has the
    /// ship 3 in the star system, and the carrier's own word has it in the hangar, and that one is the nearer word.
    /// - The ship 1 stands in the ship 3 where the picture has that one. PREDICTED on the text before: FAILS in the pictures of the ticks
    ///   101 and 102. Where the list of who is in range comes in time, the ship 1 is out. Where it comes as late as the levels, it stands
    ///   where the ship 3 would be outside.
    #[test]
    fn g_inside_goes_along_where_the_levels_are_late() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        for in_range_until in [100, 102] {
            let mut skies = Skies::default();
            skies.goes(docks, carrier, 101);
            let mut seen = Vec::new();
            for at in 93..=106 {
                let late: u64 = at - 2;
                skies.near_says(late, if late <= 100 { &[3, 5] } else { &[5] });
                skies.galaxy_says(at, &[]);
                let aboard: &[u64] = if at <= 100 { &[2] } else { &[2, 3] };
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
                let in_it = Skies::ships(at, Skies::frame_of(docks), &[1]);
                if at <= 100 {
                    let (near, at, rows) = (&mut skies.near, UniverseTick(at), in_it.clone());
                    assert!(near.ingest_relay_level(docks, at, rows, &tuning()));
                }
                Skies::has(&mut skies.near, 3, at <= in_range_until);
                Skies::has_the_carrier(&mut skies.near, true);
                let inside = [Skies::hangar(at, &[2, 3]), in_it].concat();
                // (A level that stands alone tells of no turn, so the first pictures are not read.)
                seen.extend((at >= 96).then(|| skies.holds(at, &inside)));
            }
            let is_seen = |at: u64| {
                let stands = if at <= 100 { Skies::NEAR } else { carrier };
                vec![
                    (1, Some(docks), true),
                    (2, Some(carrier), true),
                    (3, Some(stands), true),
                    (5, Some(Skies::NEAR), true),
                ]
            };
            let flies: Vec<_> = (96..=106).map(is_seen).collect();
            assert_eq!(seen, flies, "in range until tick {in_range_until}");
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 12, NO WORD OF AN OLDER STAY SPEAKS (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide
    /// run of the stories; written before the cure). The ship 3 stands in the carrier's hangar in the galaxy. With tick 101 the carrier
    /// flies into System 9, and nobody tells who is in a ship there, so the hangar goes on by its last word, of tick 100. The ship 3 takes
    /// off there with tick 101, and with tick 102 it docks again.
    /// - The ship flies on for three ticks by System 9's word of tick 101, and then it is out. PREDICTED on the text before: FAILS in the
    ///   pictures of the ticks 105 to 107 (the hangar's word of tick 100 speaks for the ship again, and it is of the stay before).
    ///
    /// **Example.** A shuttle takes off from a carrier's hangar, flies half around the carrier and docks on the other side. In the picture
    /// of a player far off the shuttle does not jump back to its old berth.
    #[test]
    fn g_inside_goes_along_no_word_of_an_older_stay_speaks() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=110 {
            let is_away = at >= 101;
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if is_away { &[] } else { &[5] });
            let named: &[u64] = match at {
                ..=100 => &[],
                101 => &[3, 5],
                _ => &[5],
            };
            skies.galaxy_relays(Skies::FAR, at, named);
            if at == 102 {
                skies.goes(docks, carrier, at);
            }
            if !is_away {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3]));
            }
            Skies::has_the_carrier(&mut skies.round, !is_away);
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| match at {
            ..=100 => vec![(3, Some(carrier)), (5, Some(GALAXY))],
            101..=104 => vec![(3, Some(Skies::FAR)), (5, Some(Skies::FAR))],
            _ => vec![(5, Some(Skies::FAR))],
        };
        let flies: Vec<_> = (95..=110).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 13, NOBODY COMES INTO A NEW PICTURE BY A LAST WORD (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND
    /// by a wide run of the stories; written before the cure). The ship 3 docks into the carrier in System 7 with tick 101, and the carrier
    /// flies out into the galaxy with tick 104. A player comes into System 7 behind the docking, and the gateway opens its window there. The
    /// galaxy's computer relayed the inside of System 7 all along. ★ (RESTATED with F40: the player's old picture did not have the ship. One that
    /// had it keeps it: gate 29. The rule asked when the window opened, and not whom the player had.)
    /// - The window opens with tick 106, and the galaxy relays the hangar from tick 112 on: until then the ship 3 is in none of the player's
    ///   pictures. PREDICTED on the text before: FAILS in the pictures of the ticks 106 to 110 (System 7's computer names the carrier no more,
    ///   so it was taken for one that shows who is in it, and it never named the carrier in this window).
    /// - It opens with tick 103. System 7's computer says then what the carrier said last of its hangar, the word of tick 100, and the galaxy
    ///   relays the hangar from tick 107 on: the ship flies on until then, as for a player who was there at the docking. PREDICTED on the
    ///   text before: PASSES.
    /// - The window opens with tick 106, the carrier is there still, and its computer hangs since tick 101. System 7's computer says what the
    ///   carrier said last of its hangar, the word of tick 100: the ship 3 is out. PREDICTED on the text before: FAILS in the pictures of the
    ///   ticks 106 to 110 (that word is of before the docking, and the window heard it since tick 106 only).
    /// - (The window on the realm that a thing went into tells who is in it, however new it is: G-NOTE-NEW-WINDOW.)
    ///
    /// **Example.** A shuttle lands in a carrier's hangar in System 7, and the carrier flies off. A moment later a player flies into System 7.
    /// Before, the shuttle flew there for a third of a second, on the way that it had before it landed.
    #[test]
    fn g_inside_goes_along_a_window_that_opened_since_brings_nobody_back() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let comes = |opens: u64, told: u64| {
            let mut skies = Skies::default();
            skies.goes(docks, carrier, 101);
            if opens == 106 {
                skies.comes_in_from_elsewhere();
            }
            let mut seen = Vec::new();
            for at in 95..=114 {
                let named: &[u64] = match at {
                    ..=100 => &[3, 5],
                    101..=103 => &[5],
                    _ => &[],
                };
                skies.galaxy_says(at, if at >= 104 { &[5] } else { &[] });
                skies.galaxy_relays(Skies::NEAR, at, named);
                if at >= told {
                    Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3]));
                }
                Skies::has_the_carrier(&mut skies.round, at >= 104);
                if at >= opens {
                    skies.near_says(at, named);
                    Skies::has_the_carrier(&mut skies.near, at <= 103);
                    if (at == opens) & (at <= 103) {
                        let empty = Skies::hangar(100, &[]);
                        Skies::relays_the_hangar(&mut skies.near, 100, empty);
                    }
                    seen.push(skies.stand(at));
                }
            }
            seen
        };
        let hangar = vec![(3, Some(carrier)), (5, Some(GALAXY))];
        let is_seen = |at: u64| match at {
            ..=111 => vec![(5, Some(GALAXY))],
            _ => hangar.clone(),
        };
        let flies: Vec<_> = (106..=114).map(is_seen).collect();
        assert_eq!(comes(106, 112), flies);
        let is_seen = |at: u64| match at {
            103 => vec![(3, Some(Skies::NEAR)), (5, Some(Skies::NEAR))],
            ..=106 => vec![(3, Some(Skies::NEAR)), (5, Some(GALAXY))],
            _ => hangar.clone(),
        };
        let flies: Vec<_> = (103..=114).map(is_seen).collect();
        assert_eq!(comes(103, 107), flies);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 101);
        skies.comes_in_from_elsewhere();
        for at in 95..=112 {
            skies.galaxy_says(at, &[]);
            skies.galaxy_relays(Skies::NEAR, at, if at <= 100 { &[3, 5] } else { &[5] });
            if at >= 106 {
                skies.near_says(at, &[5]);
                Skies::has_the_carrier(&mut skies.near, true);
                Skies::relays_the_hangar(&mut skies.near, 100, Skies::hangar(100, &[]));
                assert_eq!(skies.stand(at), [(5, Some(Skies::NEAR))], "tick {at}");
            }
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 14, THE WORD FROM OUTSIDE DOES NOT OUTLIVE THE HANGAR'S ONE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule
    /// 17; FOUND by a wide run of the stories; written before the cure). The ship 3 docks into the carrier in System 7 with tick 101. The
    /// carrier's computer names it in its hangar in that tick, and then it hangs. The hangar's word lives as long as a look does, seven
    /// levels of System 7.
    /// - The ship is in the hangar for that time, and then it is out. PREDICTED on the text before: FAILS in the pictures of the ticks 109
    ///   and 110 (the ship is back in the sky by System 7's word of tick 100, which is older than the hangar's one that ended).
    ///
    /// **Example.** A shuttle lands in a carrier, whose computer hangs for good a moment later. After a second and a half the hangar is
    /// empty. Before, the shuttle flew beside the carrier then, for half a second, on the way that it had before it landed.
    #[test]
    fn g_inside_goes_along_an_older_word_does_not_outlive_the_hangars_one() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 101);
        let mut seen = Vec::new();
        for at in 95..=112 {
            skies.near_says(at, if at <= 100 { &[3, 5] } else { &[5] });
            skies.galaxy_says(at, &[]);
            Skies::has_the_carrier(&mut skies.near, true);
            if at <= 101 {
                let aboard: &[u64] = if at <= 100 { &[] } else { &[3] };
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
            }
            skies.near.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let stands = if at <= 100 { Skies::NEAR } else { carrier };
            let ship = (at <= 108).then_some((3, Some(stands)));
            let ships = ship.into_iter().chain([(5, Some(Skies::NEAR))]);
            ships.collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 15, THE NOTE OF A LATER CROSSING BRINGS NOBODY BACK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17;
    /// FOUND by a wide run of the stories; written before the cure). The ship 1 docks into the carrier in System 9 with tick 101, and nobody
    /// tells who is in a ship there. The carrier flies out into the galaxy with tick 105, and the ship takes off there with tick 107. The
    /// orchestrator's note says so in that tick, and the galaxy's levels name the ship from tick 109 on.
    /// - The ship 1 is out from tick 104 on, and it is back where the galaxy names it. PREDICTED on the text before: FAILS in the pictures of
    ///   the ticks 107 and 108 (the note names a realm whose computer the picture hears, and so the ship goes on by System 9's word of tick
    ///   100).
    ///
    /// **Example.** A shuttle lands in a carrier far off in System 9. The carrier comes out into the galaxy, and the shuttle takes off beside a
    /// player. Before, it flew for a tenth of a second where it had been before it landed, a third of a second further on that way.
    #[test]
    fn g_inside_goes_along_the_note_of_a_later_crossing_brings_nobody_back() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=112 {
            let there: &[u64] = match at {
                ..=100 => &[1, 5],
                101..=104 => &[5],
                _ => &[],
            };
            let here: &[u64] = match at {
                ..=104 => &[],
                105..=108 => &[5],
                _ => &[1, 5],
            };
            match at {
                101 => skies.goes(docks, carrier, at),
                107 => skies.goes(docks, GALAXY, at),
                _ => {}
            }
            skies.near_says(at, &[]);
            skies.galaxy_says(at, here);
            skies.galaxy_relays(Skies::FAR, at, there);
            Skies::has_the_carrier(&mut skies.round, at >= 105);
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let round = if at <= 104 { Skies::FAR } else { GALAXY };
            let ship = ((at <= 103) | (at >= 109)).then_some((1, Some(round)));
            let ships = ship.into_iter().chain([(5, Some(round))]);
            ships.collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 16, WHO DOCKED WHILE THE CARRIER WAS AWAY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; found by
    /// reading; a guard, PREDICTED to pass on the text before). The carrier flies out of the galaxy into System 9 with tick 101, where nobody
    /// tells who is in a ship. The ship 1 docks into it there with tick 102, and with tick 106 the carrier is back. What the galaxy relayed of
    /// its hangar up to tick 100 lives for seven levels, and the hangar is told anew from tick 110 on.
    /// - The ship 1 is out from tick 105 on, until the hangar is told anew. A form of the rule that asks only whether the galaxy relays the
    ///   hangar brings the ship back in the pictures of the ticks 106 and 107.
    #[test]
    fn g_inside_goes_along_who_docked_while_the_carrier_was_away() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=112 {
            let is_away = (101..=105).contains(&at);
            let there: &[u64] = match at {
                ..=100 => &[1],
                101 => &[1, 5],
                102..=105 => &[5],
                _ => &[],
            };
            match at {
                101 => skies.goes(carrier, Skies::FAR, at),
                102 => skies.goes(docks, carrier, at),
                106 => skies.goes(carrier, GALAXY, at),
                _ => {}
            }
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if is_away { &[] } else { &[5] });
            skies.galaxy_relays(Skies::FAR, at, there);
            Skies::has_the_carrier(&mut skies.round, !is_away);
            match at {
                ..=100 => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[])),
                110.. => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[1])),
                _ => {}
            }
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let is_away = (101..=105).contains(&at);
            let round = if is_away { Skies::FAR } else { GALAXY };
            let stands = if at <= 104 { Skies::FAR } else { carrier };
            let ship = ((at <= 104) | (at >= 110)).then_some((1, Some(stands)));
            let ships = ship.into_iter().chain([(5, Some(round))]);
            ships.collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 17, WHO DOCKS RIGHT BEHIND THE CROSSING (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; found by
    /// reading; written before the cure). The carrier comes into System 7 with tick 100, and the ship 3 docks into it with tick 102. System
    /// 7's computer relays the hangar from tick 107 on, and the hangar names the ship from tick 109 on.
    /// - The carrier came out of the galaxy, whose computer relayed the hangar up to tick 99. So the hangar stands in the picture all along,
    ///   and the ship 3 flies on until the hangar names it. PREDICTED on the text before: FAILS in the pictures of the ticks 105 to 108 (System
    ///   7's own window had to relay the hangar since the docking).
    /// - ★ The carrier came out of a realm that the picture does not hear, and System 7's list names it at once. The same. (RESTATED, FOUND by a
    ///   story on a calm line: nobody tells who is in it up to tick 106, and the ship was out from tick 105 on, until the hangar named it.
    ///   PREDICTED on the text before: FAILS in the pictures of the ticks 105 to 108.)
    #[test]
    fn g_inside_goes_along_who_docks_right_behind_the_crossing() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let comes = |out_of_the_galaxy: bool| {
            let mut skies = Skies::default();
            skies.goes(carrier, Skies::NEAR, 100);
            skies.goes(docks, carrier, 102);
            let mut seen = Vec::new();
            for at in 93..=112 {
                let named: &[u64] = match at {
                    ..=99 => &[3],
                    100 | 101 => &[3, 5],
                    _ => &[5],
                };
                skies.near_says(at, named);
                let is_there = out_of_the_galaxy & (at <= 99);
                skies.galaxy_says(at, if is_there { &[5] } else { &[] });
                if is_there {
                    Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[]));
                }
                if at >= 107 {
                    let aboard: &[u64] = if at >= 109 { &[3] } else { &[] };
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
                }
                Skies::has_the_carrier(&mut skies.near, at >= 100);
                Skies::has_the_carrier(&mut skies.round, is_there);
                let ships = skies.stand(at).into_iter();
                let ship = ships.filter(|(k, _)| *k == 3).map(|(_, round)| round);
                seen.push(ship.collect::<Vec<_>>());
            }
            seen
        };
        let is_seen = |last: u64| {
            let there = (93..=112).map(|at| {
                let round = if at >= 109 { carrier } else { Skies::NEAR };
                let is_there = (at <= last) | (at >= 109);
                Vec::from_iter(is_there.then_some(Some(round)))
            });
            there.collect::<Vec<_>>()
        };
        for out_of_the_galaxy in [true, false] {
            let seen = comes(out_of_the_galaxy);
            assert_eq!(seen, is_seen(108), "out of the galaxy: {out_of_the_galaxy}");
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 18, OF TWO WORDS OF ONE INSIDE THAT ARE AS NEAR THE COMPUTER THAT HAS THE SHIP SPEAKS (F8-16c, ruling PH83; the
    /// step 1 plan's §3.126, rule C-6; a wide run of the stories FOUND that the rule left it open; written before the cure). The ship 3 docks
    /// into the carrier with tick 100, the ship 2 is in its hangar already, and the carrier flies out of System 7 into the galaxy with tick
    /// 101. System 7's computer relayed the hangar last with tick 99, and the galaxy's one relays it from tick 103 on, over a line that is
    /// ahead of its levels.
    /// - The picture of tick 101 stands two ticks from both words. The galaxy names the carrier in it, so its word speaks: the ship 3 is in
    ///   the hangar. PREDICTED on the text before: FAILS (it is in System 7, by its last word there).
    /// - The same with the two computers the other way round, into System 7. (A guard: the order of the chain said so too.)
    /// - ★ The computer that the carrier left hangs since tick 100, so its last level names the carrier still. The next one's level of the
    ///   picture's own tick names it too, and so its word of the hangar speaks: it is the one that has the carrier now. PREDICTED on the first
    ///   form of this rule: FAILS where the carrier flew out of System 7.
    /// - ★ Both computers are late. The picture is of tick 102, System 7's last level of tick 100 and the galaxy's one of tick 101. Both name
    ///   the carrier, and the galaxy's word of it is the nearer one, so its word of the hangar speaks. (A guard.)
    ///
    /// **Example.** A shuttle lands in a carrier that flies out of the star system right then. In the first picture in which the galaxy's
    /// computer names the carrier the shuttle stands in the hangar.
    #[test]
    fn g_inside_goes_along_of_two_words_as_near_the_computer_that_has_the_ship_speaks() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let crosses = |goes_out: bool, hangs: bool| {
            let mut skies = Skies::default();
            for at in 95..=101 {
                let speaks = [
                    at <= 100 || !(goes_out & hangs),
                    at <= 100 || goes_out | !hangs,
                ];
                let last: &[u64] = match at {
                    ..=99 => &[3, 5],
                    100 => &[5],
                    _ => &[],
                };
                let next: &[u64] = if at == 101 { &[5] } else { &[] };
                let (near, round) = if goes_out { (last, next) } else { (next, last) };
                if speaks[0] {
                    skies.near_says(at, near);
                }
                if speaks[1] {
                    skies.galaxy_says(at, round);
                }
            }
            let to = if goes_out { GALAXY } else { Skies::NEAR };
            skies.goes(docks, carrier, 100);
            skies.goes(carrier, to, 101);
            let (last, next) = if goes_out {
                (&mut skies.near, &mut skies.round)
            } else {
                (&mut skies.round, &mut skies.near)
            };
            for at in 95..=99 {
                Skies::relays_the_hangar(last, at, Skies::hangar(at, &[2]));
            }
            Skies::relays_the_hangar(next, 103, Skies::hangar(103, &[2, 3]));
            Skies::has_the_carrier(last, hangs);
            Skies::has_the_carrier(next, true);
            (skies.stand(101), to)
        };
        for (goes_out, hangs) in [(true, false), (false, false), (true, true), (false, true)] {
            let (ships, to) = crosses(goes_out, hangs);
            let aboard = [(2, Some(carrier)), (3, Some(carrier)), (5, Some(to))];
            assert_eq!(ships, aboard, "out {goes_out}, hangs {hangs}");
        }
        let mut late = Skies::default();
        for at in 95..=100 {
            late.near_says(at, if at <= 99 { &[3, 5] } else { &[5] });
            Skies::relays_the_hangar(&mut late.near, at, Skies::hangar(at, &[2]));
        }
        for at in 95..=101 {
            late.galaxy_says(at, if at == 101 { &[5] } else { &[] });
        }
        Skies::relays_the_hangar(&mut late.round, 104, Skies::hangar(104, &[2, 3]));
        late.goes(docks, carrier, 100);
        late.goes(carrier, GALAXY, 101);
        Skies::has_the_carrier(&mut late.near, true);
        Skies::has_the_carrier(&mut late.round, true);
        let aboard = [2, 3].map(|k| (k, Some(carrier)));
        assert_eq!(late.stand(102), [aboard[0], aboard[1], (5, Some(GALAXY))]);
    }

    /// ★ G-INSIDE-GOES-ALONG 19, WHERE THE NOTE OF THE CROSSING COMES LATE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by
    /// a wide run of the stories; written before the cure). The ship 2 docks into the carrier in System 9 with tick 101, and with tick 102
    /// the carrier flies out into the galaxy. The galaxy's levels name it from tick 103 on. The galaxy relays its hangar from tick 104 on, and
    /// the hangar names the ship from tick 108 on. The orchestrator's note of the carrier's crossing comes with tick 107. Until then an older
    /// note says System 9.
    /// - The ship flies on until the hangar names it. PREDICTED on the text before: FAILS (it is out in the pictures of the ticks 104 to 106,
    ///   and with the note its old word brings it back).
    ///
    /// **Example.** A shuttle lands in a carrier that flies out of System 9 a tenth of a second later, beside a player. The shuttle is in the
    /// player's picture all along. Before, it was out for a sixth of a second.
    #[test]
    fn g_inside_goes_along_where_the_note_of_the_crossing_comes_late() {
        let [docks, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=112 {
            let there: &[u64] = match at {
                ..=100 => &[2, 5],
                101 => &[5],
                _ => &[],
            };
            match at {
                101 => {
                    skies.goes(docks, carrier, 101);
                    skies.goes(carrier, Skies::FAR, 101);
                }
                107 => skies.goes(carrier, GALAXY, 102),
                _ => {}
            }
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if at >= 103 { &[5] } else { &[] });
            skies.galaxy_relays(Skies::FAR, at, there);
            if at >= 104 {
                let aboard: &[u64] = if at >= 108 { &[2, 3] } else { &[3] };
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, aboard));
            }
            Skies::has_the_carrier(&mut skies.round, at >= 103);
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let round = if at <= 102 { Skies::FAR } else { GALAXY };
            let stands = if at <= 107 { Skies::FAR } else { carrier };
            let parked = (at >= 104).then_some((3, Some(carrier)));
            let ships = [(2, Some(stands))].into_iter().chain(parked);
            ships.chain([(5, Some(round))]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 21, WHERE THE LEVELS NAME THE CARRIER A TICK BEHIND ITS CROSSING (F8-16c, ruling PH83; the step 1 plan's §3.126,
    /// rule 17; FOUND by older stories on a simpler form of the rule; written before the cure): THE NOTE AND THE LEVEL BOTH SAY WHERE A CARRIER
    /// WAS. It was in the galaxy up to tick 96, whose computer relayed its hangar, and flew into System 9 then. The ship 2 docks there with tick
    /// 101. With tick 104 the carrier flies out again. The orchestrator's note says so in that tick, and the galaxy's levels name it from tick
    /// 105 on. The hangar names the ship 2 from tick 108 on.
    /// - The ship 2 flies on until the hangar names it. PREDICTED on the simpler form: FAILS (it is out in the pictures of the ticks 104 to 107).
    ///
    /// **Example.** A carrier flies into a star system and turns back. A shuttle docks in it three ticks before it is out again. The
    /// shuttle is in the picture of a player in the galaxy all along.
    #[test]
    fn g_inside_goes_along_where_the_levels_name_the_carrier_late() {
        let [docks, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(carrier, GALAXY, 90);
        skies.goes(carrier, Skies::FAR, 97);
        let mut seen = Vec::new();
        for at in 90..=112 {
            let is_out = (at <= 96) | (at >= 105);
            let there: &[u64] = match at {
                ..=96 => &[2],
                97..=100 => &[2, 5],
                101..=103 => &[5],
                _ => &[],
            };
            match at {
                101 => skies.goes(docks, carrier, 101),
                104 => skies.goes(carrier, GALAXY, 104),
                _ => {}
            }
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if is_out { &[5] } else { &[] });
            skies.galaxy_relays(Skies::FAR, at, there);
            if (at <= 96) | (at >= 108) {
                let aboard: &[u64] = if at >= 108 { &[2, 3] } else { &[3] };
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, aboard));
            }
            Skies::has_the_carrier(&mut skies.round, is_out);
            let ship = skies.stand(at).into_iter().find(|(k, _)| *k == 2);
            seen.push((at, ship.and_then(|(_, round)| round)));
        }
        let flies = |at: u64| {
            let stands = if at <= 107 { Skies::FAR } else { carrier };
            (at, Some(stands))
        };
        assert_eq!(seen, (90..=112).map(flies).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 22, WHERE THE LIST COMES BEFORE THE WINDOW'S FIRST LEVEL (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// FOUND by a wide run of the stories; written before the cure). The gateway's window on System 7 is new, and the carrier is in System 7
    /// up to tick 100. System 7's list says that the carrier is in range, and then that it is not. Both come before the first level, the one of
    /// tick 100: the list and the levels come on two lanes.
    /// - The carrier flew out, and the galaxy's computer names it in tick 101. The two ships in its hangar are in the picture of that tick.
    ///   PREDICTED on the text before: FAILS (both are out: the window knew no tick when the list let go of the carrier, and that counted as
    ///   an age that is over).
    /// - The carrier stays in System 7, out of range. Its hangar is in the pictures of the first three levels and in no later one, as in a window
    ///   that is not new. PREDICTED on the text before: FAILS in these three. (★ And so is the carrier: stage S6 of F8-17b, rule (q).)
    ///
    /// **Example.** A player steps out of a hull onto the third planet while a carrier flies out of the star system. Before, the shuttles in
    /// its hangar were out for some ticks.
    #[test]
    fn g_inside_goes_along_where_the_list_comes_before_the_first_level() {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let sees = |flies_out: bool| {
            let mut skies = Skies::default();
            for at in [99, 100] {
                skies.galaxy_says(at, &[]);
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
            }
            Skies::has_the_carrier(&mut skies.near, true);
            Skies::has_the_carrier(&mut skies.near, false);
            skies.near_says(100, &[5]);
            let mut seen = Vec::new();
            for at in 100..=104 {
                if at > 100 {
                    skies.galaxy_says(at, if flies_out { &[5] } else { &[] });
                }
                if (at > 100) & !flies_out {
                    skies.near_says(at, &[5]);
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
                }
                seen.push(skies.holds(at, &Skies::hangar(at, &[2, 3])));
            }
            seen
        };
        let has = |round: RealmId, is_shown: bool| {
            let all = [
                (2, carrier, true),
                (3, carrier, true),
                (5, Some(round), true),
            ];
            all.into_iter().filter(|_| is_shown).collect::<Vec<_>>()
        };
        assert_eq!(sees(true)[1], has(GALAXY, true));
        let stays = (100..=104).map(|at| has(Skies::NEAR, at <= 102));
        assert_eq!(sees(false), stays.collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 20, WHO DOCKS WHERE THE HANGAR IS TOLD LATE (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6 and 17;
    /// written after a control showed that no gate held it). The carrier flies in the galaxy, and the ship 1 flies about in its hangar. The
    /// galaxy's levels come one tick late, and what it relays of the hangar comes five ticks late. The ship 3 docks into the carrier with
    /// tick 101.
    /// - The orchestrator's note says so: the ship 3 flies on until the hangar's word of tick 101 is here. (A guard.)
    /// - ★ No note says so: it is out after three ticks, and back with that word (RESTATED, F30: it flew on, because it could be with a computer
    ///   whose word is not newer than its own last one. A ship that ended has no note either. PREDICTED on the text before: FAILS in the
    ///   pictures of the ticks 104 and 105).
    #[test]
    fn g_inside_goes_along_who_docks_where_the_hangar_is_told_late() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        for is_noted in [true, false] {
            let mut skies = Skies::default();
            if is_noted {
                skies.goes(docks, carrier, 101);
            }
            let mut seen = Vec::new();
            for at in 95..=112 {
                let (late, told): (u64, u64) = (at - 1, at - 5);
                skies.near_says(at, &[]);
                skies.galaxy_says(late, if late <= 100 { &[3, 5] } else { &[5] });
                let aboard: &[u64] = if told <= 100 { &[1] } else { &[1, 3] };
                Skies::relays_the_hangar(&mut skies.round, told, Skies::hangar(told, aboard));
                Skies::has_the_carrier(&mut skies.round, true);
                // (A level that stands alone tells of no turn, so the first pictures are not read.)
                let inside = Skies::hangar(at, &[1, 3]);
                seen.extend((at >= 97).then(|| skies.holds(at, &inside)));
            }
            let is_seen = |at: u64| {
                let stands = if at <= 105 { GALAXY } else { carrier };
                let is_there = is_noted | (at <= 103) | (at >= 106);
                let ship = is_there.then_some((3, Some(stands), true));
                let drone = [(1, Some(carrier), true)].into_iter();
                let ships = drone.chain(ship).chain([(5, Some(GALAXY), true)]);
                ships.collect::<Vec<_>>()
            };
            let flies: Vec<_> = (97..=112).map(is_seen).collect();
            assert_eq!(seen, flies, "the note says so: {is_noted}");
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 23, WHO LEFT WHILE THE CARRIER WAS AWAY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F30; FOUND by an
    /// outside reader; written before the cure). The carrier flies out of the galaxy into System 9 with tick 101, with a drone that flies in
    /// its hangar, and with tick 106 it is back. Meanwhile the ship 1 docks into it there with tick 102, and the ship 4 ends there in the same
    /// tick. The galaxy relays the hangar anew from tick 110 on.
    /// - Both ships go on for three ticks, and the ship 1 is back where the hangar names it. PREDICTED on the text before: FAILS in the pictures
    ///   of the ticks 106 and 107: both are back, on the ways that they had. (Something moves in the hangar, so its old word counted as the
    ///   one of a late computer, and everybody whose last word is not older could be with that one.)
    ///
    /// **Example.** A carrier with a drone in its hangar cuts through a star system. Meanwhile a freighter lands on a planet there. When the
    /// carrier is out again, the freighter does not fly beside the star system once more.
    #[test]
    fn g_inside_goes_along_who_left_while_the_carrier_was_away() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=112 {
            let is_away = (101..=105).contains(&at);
            let there: &[u64] = match at {
                ..=100 => &[1, 4],
                101 => &[1, 4, 5],
                102..=105 => &[5],
                _ => &[],
            };
            match at {
                101 => skies.goes(carrier, Skies::FAR, at),
                102 => skies.goes(docks, carrier, at),
                106 => skies.goes(carrier, GALAXY, at),
                _ => {}
            }
            skies.near_says(at, &[]);
            skies.galaxy_says(at, if is_away { &[] } else { &[5] });
            skies.galaxy_relays(Skies::FAR, at, there);
            Skies::has_the_carrier(&mut skies.round, !is_away);
            match at {
                ..=100 => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[2])),
                110.. => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[1, 2])),
                _ => {}
            }
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let is_away = (101..=105).contains(&at);
            let round = if is_away { Skies::FAR } else { GALAXY };
            let stands = if at <= 104 { Skies::FAR } else { carrier };
            let ship = ((at <= 104) | (at >= 110)).then_some((1, Some(stands)));
            // (A look lives for seven levels behind the hangar's last word.)
            let drone = ((at <= 107) | (at >= 110)).then_some((2, Some(carrier)));
            let ended = (at <= 104).then_some((4, Some(Skies::FAR)));
            let ships = ship.into_iter().chain(drone).chain(ended);
            ships.chain([(5, Some(round))]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (93..=112).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 41, WHO FLEW OFF WHILE THE CARRIER WAS AWAY IS NOT IN ITS HANGAR AGAIN (F8-17b, ruling PH86; the step 1 plan's §3.128, rules C-6 and (q); FOUND by a wide run
    /// of the stories; written before the cure). The carrier flies out of System 7 into the galaxy with tick 101, with the ship 2 in its hangar and a parked one. The ship 2 takes off
    /// there with tick 102, and with that tick it is out of the player's range. Another player of the gateway has it in range, so the galaxy's levels name it. The carrier is back in System 7
    /// with tick 104. System 7's computer relays the hangar up to tick 100, and again from tick 108 on.
    /// - The ship 2 leaves the picture three levels behind the list, with tick 106, and it is not back. PREDICTED on the text before: FAILS in the pictures of the ticks 106 and 107: it is in
    ///   the hangar again, by System 7's word of tick 100. (System 7's levels name the carrier again, so that word counted as the one of a computer that is late.) NOT PREDICTED: it stayed there
    ///   up to tick 110, for three ticks behind the hangar's next word, because the picture had it (rule 17).
    /// - The parked one is in the hangar in each picture (a guard).
    ///
    /// **Example.** A carrier flies out of System 7 and lets a shuttle go in the galaxy. Half a second later the carrier is back in System 7, and a pilot flies in beside it. Before, the
    /// shuttle lay in the carrier's hangar again for a fifth of a second.
    #[test]
    fn g_inside_goes_along_who_flew_off_while_the_carrier_was_away_is_not_back() {
        let [leaves, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=111 {
            let is_away = (101..=103).contains(&at);
            match at {
                101 => skies.goes(carrier, GALAXY, at),
                102 => skies.goes(leaves, GALAXY, at),
                104 => skies.goes(carrier, Skies::NEAR, at),
                _ => {}
            }
            let in_the_galaxy: &[u64] = match at {
                ..=100 => &[],
                101 => &[5],
                102 | 103 => &[2, 5],
                _ => &[2],
            };
            skies.near_says(at, if is_away { &[] } else { &[5] });
            skies.galaxy_says(at, in_the_galaxy);
            if at == 102 {
                Skies::has(&mut skies.round, 2, false);
            }
            Skies::has_the_carrier(&mut skies.near, !is_away);
            Skies::has_the_carrier(&mut skies.round, is_away);
            match at {
                ..=100 => {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
                }
                108.. => Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[3])),
                _ => {}
            }
            skies.near.prune_stale(&tuning());
            skies.round.prune_stale(&tuning());
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let is_away = (101..=103).contains(&at);
            let round = if is_away { GALAXY } else { Skies::NEAR };
            let stands = if at <= 101 { carrier } else { GALAXY };
            let ship = (at <= 105).then_some((2, Some(stands)));
            let parked = [(3, Some(carrier)), (5, Some(round))];
            (at, ship.into_iter().chain(parked).collect::<Vec<_>>())
        };
        assert_eq!(seen, (93..=111).map(is_seen).collect::<Vec<_>>());
    }

    /// The way up of a player for the gates of a carrier that crossed two edges: who is in the picture of each tick from 101 to 109, and in which realm. The player stands on the ninth planet
    /// of System 7, and where `steps_aboard`, the player steps from there into the carrier with tick 105, whose own window opens with that tick.
    ///
    /// The carrier is in the galaxy up to tick 101, in System 7 with the ticks 102 and 103, and over the planet from tick 104 on. Its computer says who is in the hangar, and each of the three
    /// computers relays that one tick later: the galaxy's up to tick 101, System 7's of tick 103, the planet's from tick 105 on. The ship 3 is parked there. The ship 2 takes off into the
    /// galaxy with tick 101, and in that tick the galaxy's computer hangs until tick 107.
    fn seen_behind_two_edges(steps_aboard: bool) -> Vec<(u64, [Option<RealmId>; 2])> {
        let here = RealmId::Planet(9);
        let [leaves, parked, carrier] = [2, Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let [mut aboard, mut over, mut here_says] = [(); 3].map(|()| WindowIngest::default());
        skies.goes(leaves, GALAXY, 101);
        skies.goes(carrier, Skies::NEAR, 102);
        skies.goes(carrier, here, 104);
        let mut seen = Vec::new();
        for at in 93..=109 {
            let t = UniverseTick(at);
            let round = match at {
                ..=101 => GALAXY,
                102 | 103 => Skies::NEAR,
                _ => here,
            };
            let hangar = Skies::hangar(at, if at <= 100 { &[2, 3] } else { &[3] });
            let flies = |realm: RealmId| {
                let carrier: &[u64] = if realm == round {
                    &[Skies::CARRIER]
                } else {
                    &[]
                };
                Skies::ships(at, Skies::frame_of(realm), carrier)
            };
            let place = flies(round)[0].pose;
            let still = |child: RealmId| Some(hop(child, DVec3::ZERO, DVec3::ZERO));
            let planet = row(here, Skies::frame_of(here), sys(), DVec3::ZERO, t);
            let near = flies(Skies::NEAR).into_iter().chain([planet]).collect();
            let mut hears = vec![
                (&mut here_says, level(t, None, flies(here))),
                (
                    &mut over,
                    level(t, Some(hop(carrier, pm(&place), place.vel)), flies(here)),
                ),
                (&mut skies.near, level(t, still(here), near)),
            ];
            if at >= 105 {
                hears.push((&mut aboard, level(t, None, hangar.clone())));
            }
            for (window, says) in hears {
                assert_eq!(window.ingest_frame(says, &tuning()), Ingested::Applied);
            }
            skies.spoken.hear(t, &tuning());
            if (at <= 101) | (at >= 107) {
                let there: &[u64] = if at <= 101 { &[5] } else { &[2] };
                skies.galaxy_says(at, there);
            }
            Skies::has_the_carrier(&mut skies.round, round == GALAXY);
            Skies::has_the_carrier(&mut skies.near, round == Skies::NEAR);
            Skies::has_the_carrier(&mut here_says, round == here);
            Skies::has_the_carrier(&mut over, round == here);
            match at {
                ..=101 => Skies::relays_the_hangar(&mut skies.round, at, hangar),
                103 => Skies::relays_the_hangar(&mut skies.near, at, hangar),
                105.. => {
                    Skies::relays_the_hangar(&mut here_says, at, hangar.clone());
                    Skies::relays_the_hangar(&mut over, at, hangar);
                }
                _ => {}
            }
            let windows = [&mut skies.round, &mut skies.near, &mut here_says, &mut over];
            for window in windows {
                window.prune_stale(&tuning());
            }
            let above = [(Skies::NEAR, &skies.near), (GALAXY, &skies.round)];
            let own = if steps_aboard & (at >= 105) {
                vec![(carrier, &aboard), (here, &over)]
            } else {
                vec![(here, &here_says)]
            };
            let way: Vec<(RealmId, &WindowIngest)> = own.into_iter().chain(above).collect();
            let picture = skies.picture_by(at, &way);
            let stands = |ship| composed_in(&picture.rows, ship).and_then(|row| row.parent);
            seen.push((at, [leaves, parked].map(stands)));
        }
        seen.split_off(8)
    }

    /// Who is in these pictures in truth: the ship 2 by the hangar's last word until the galaxy's computer names it, and the parked one in the hangar.
    fn who_is_seen_behind_two_edges() -> Vec<(u64, [Option<RealmId>; 2])> {
        let carrier = Some(Skies::ship(Skies::CARRIER));
        let flies = |at: u64| if at <= 106 { carrier } else { Some(GALAXY) };
        (101..=109).map(|at| (at, [flies(at), carrier])).collect()
    }

    /// ★ G-INSIDE-GOES-ALONG 42, ALL WORDS OF AN INSIDE ARE READ, THROUGH HOWEVER MANY REALMS IT WENT (F8-17b, ruling PH86; the step 1 plan's §3.128, rule C-6; FOUND by a wide run of the
    /// stories; written before the cure). A carrier crosses two edges within three ticks, so three computers told who is in its hangar ([`seen_behind_two_edges`]). A ship took off from it before
    /// the first one, and the computer of the realm into which it flew is late.
    /// - The ship flies on in each picture by the hangar's last word about it, until the galaxy's computer names it. PREDICTED on the text before: FAILS in the pictures of the ticks 105 and
    ///   106: with the planet's first word of the hangar the picture read that one and System 7's, and the galaxy's word, which alone knows that the ship left, no more.
    /// - The parked ship is in the hangar in each picture (a guard).
    ///
    /// **Example.** A shuttle takes off from a carrier beside System 7. The carrier dives into System 7 and down to a planet, and the galaxy's computer is late for a moment. A player on the
    /// planet sees the shuttle fly on. Before, it was out when the carrier came over the planet, and it came back a moment later.
    #[test]
    fn g_inside_goes_along_who_left_two_realms_ago_flies_on() {
        let seen = seen_behind_two_edges(false);
        assert_eq!(seen, who_is_seen_behind_two_edges());
    }

    /// ★ G-INSIDE-GOES-ALONG 43, SO ARE ALL WORDS OF THE REALM IN WHICH THE PLAYER IS (F8-17b, ruling PH86; the step 1 plan's §3.128, rule 17; written before the cure). The same carrier, and
    /// the player steps from the planet into it with tick 105. Its own window opens with that tick, and the planet's window relays its hangar since that tick, so neither knows of the ship
    /// that took off before.
    /// - The ship flies on in each picture. PREDICTED on the text before: FAILS in the pictures of the ticks 105 and 106.
    ///
    /// **Example.** The same player steps into the carrier right behind its landing, and the shuttle that took off beside System 7 flies on in the picture from the hangar.
    #[test]
    fn g_inside_goes_along_who_left_the_carrier_flies_on_for_one_who_steps_into_it() {
        let seen = seen_behind_two_edges(true);
        assert_eq!(seen, who_is_seen_behind_two_edges());
    }

    /// ★ G-INSIDE-GOES-ALONG 44, A CARRIER THAT COMES TO REST OR TAKES OFF DID NOT LEAVE ITS REALM (F8-17b, ruling PH86; the step 1 plan's §3.128, rule (q); [`View::lacked_since`]; ADDED behind
    /// the rule, because a control that took this clause out turned no gate red). A carrier is in System 7 all the time, with the ship 2 and a parked one in its hangar. The word of tick 100 is the
    /// last one of its computer for some ticks. With tick 103 the ship 2 takes off, and the orchestrator's note says so at once. With tick 104 a player comes in from elsewhere.
    /// 1. The carrier flies on. 2. It comes to rest with tick 101. 3. It was parked, and it takes off with tick 101.
    /// - In each of the three the player has the same pictures: both ships are in the hangar. That is the newest word of the carrier's computer, and a word that is late is read as it is. (Where
    ///   the carrier was away since that word, it is of an older stay, and the note judges who is in the hangar still: gate 41.)
    ///
    /// **Example.** A freighter lands on a pad in System 7, and in that moment a pilot steps out of another ship beside it. What stands in the freighter's open hangar is there from the first picture
    /// on, as it is where the freighter flies on.
    #[test]
    fn g_inside_goes_along_a_carrier_that_lands_or_takes_off_did_not_leave() {
        let [leaves, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let seen_beside = |flies: &dyn Fn(u64) -> bool| {
            let mut skies = Skies::default();
            let mut seen = Vec::new();
            for at in 93..=106 {
                let is_in_flight = flies(at);
                skies.near_says(at, if is_in_flight { &[5] } else { &[] });
                if is_in_flight & (at > 93) & !flies(at - 1) {
                    skies.near.ingest_gone(&[carrier]);
                }
                if !is_in_flight & ((at == 93) | flies(at - 1)) {
                    let mut stands = Skies::ships(at, sys(), &[5]);
                    stands[0].pose.vel = DVec3::ZERO;
                    skies.near.ingest_whole_roster(stands, UniverseTick(at));
                }
                skies.galaxy_says(at, &[]);
                Skies::has_the_carrier(&mut skies.near, true);
                if at <= 100 {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
                }
                match at {
                    103 => skies.goes(leaves, Skies::NEAR, at),
                    104 => skies.comes_in_from_elsewhere(),
                    _ => {}
                }
                skies.near.prune_stale(&tuning());
                skies.round.prune_stale(&tuning());
                let is_here = at >= 104;
                seen.extend(is_here.then(|| (at, skies.stand(at))));
            }
            seen
        };
        let seen = [
            seen_beside(&|_| true),
            seen_beside(&|at| at <= 100),
            seen_beside(&|at| at >= 101),
        ];
        let ships = [
            (2, Some(carrier)),
            (3, Some(carrier)),
            (5, Some(Skies::NEAR)),
        ];
        let wanted: Vec<_> = (104..=106).map(|at| (at, ships.to_vec())).collect();
        assert_eq!(seen, [wanted.clone(), wanted.clone(), wanted]);
    }

    /// ★ G-INSIDE-GOES-ALONG 45, A CARRIER THAT RESTS NO MORE IS NOT AWAY UNTIL A LEVEL SAYS SO (F8-17b, ruling PH86; the step 1 plan's §3.128, rule (q); [`View::lacked_since`]; FOUND by a random
    /// story whose levels come behind the words; written before the cure). A carrier is parked in System 7, with the ship 2 and a parked one in its hangar. With tick 101 it rests there no more:
    /// System 7's statement of that is here at once, and so is what the carrier's computer says of its hangar in that tick. With tick 102 the ship 2 takes off, and the orchestrator's note says so
    /// at once. In that tick a player comes in from elsewhere.
    /// 1. The carrier took off, and System 7's levels from tick 101 on are late. 2. The same, and the level of tick 101 is lost: the one of tick 102 has the carrier in flight. 3. The level of
    ///    tick 101 is lost, and the next ones do not name the carrier: it flew over the edge. It is back with tick 104, and the player comes in with that tick. 4. The levels of the ticks 101 to 104
    ///    are lost, and the one of tick 105 does not name the carrier. The galaxy's computer is late, so the picture is of tick 102: the level of tick 100 is the nearest one, and by that one the
    ///    carrier stands at its berth.
    /// - In 1, 2 and 4 both ships are in the hangar, by the newest word of the carrier's computer, as in gate 44. PREDICTED on the text before: FAILS in each, the ship 2 is nowhere.
    /// - In 3 that word is of the older stay, so the note judges who is in the hangar: the parked ship alone (a guard).
    ///
    /// **Example.** A parked carrier takes off in the moment in which a pilot flies into its star system, and System 7's levels are three ticks late. The shuttle that takes off from it a moment later
    /// is there in the pilot's first picture. Before, it came three ticks behind the carrier.
    #[test]
    fn g_inside_goes_along_a_carrier_that_rests_no_more_is_not_away_until_a_level_says_so() {
        let [leaves, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let seen_in = |pictures: &[u64], levels: &[(u64, &[u64])]| {
            let mut skies = Skies::default();
            for at in 93..=100 {
                skies.near_says(at, &[]);
                if at == 93 {
                    let mut stands = Skies::ships(at, sys(), &[5]);
                    stands[0].pose.vel = DVec3::ZERO;
                    skies.near.ingest_whole_roster(stands, UniverseTick(at));
                }
                skies.galaxy_says(at, &[]);
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[2, 3]));
            }
            Skies::has_the_carrier(&mut skies.near, true);
            skies.near.ingest_gone(&[carrier]);
            let no_rows = vec![];
            skies
                .near
                .ingest_static_rows(no_rows, UniverseTick(101), &tuning());
            Skies::relays_the_hangar(&mut skies.near, 101, Skies::hangar(101, &[2, 3]));
            levels
                .iter()
                .for_each(|(at, ships)| skies.near_says(*at, ships));
            (101..=pictures[pictures.len() - 1]).for_each(|at| skies.galaxy_says(at, &[]));
            skies.goes(leaves, Skies::NEAR, 102);
            skies.comes_in_from_elsewhere();
            let seen = pictures.iter().map(|at| skies.stand(*at));
            seen.collect::<Vec<_>>()
        };
        let seen = [
            seen_in(&[102, 103], &[]),
            seen_in(&[102, 103], &[(102, &[5]), (103, &[5])]),
            seen_in(
                &[104, 105],
                &[(102, &[]), (103, &[]), (104, &[5]), (105, &[5])],
            ),
            seen_in(&[102], &[(105, &[])]),
        ];
        let [parked, stands] = [(3, Some(carrier)), (5, Some(Skies::NEAR))];
        let both = vec![(2, Some(carrier)), parked, stands];
        let wanted = [
            vec![both.clone(); 2],
            vec![both.clone(); 2],
            vec![vec![parked, stands]; 2],
            vec![both],
        ];
        assert_eq!(seen, wanted);
    }

    /// ★ G-INSIDE-GOES-ALONG 26, THE LIST COMES BEHIND THE LEVEL (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6, F34; FOUND by the
    /// stories, when they asked of each ship whether an old word brought it back; written before the cure). The carrier flies out of the
    /// galaxy into System 9 with tick 101, with a ship parked in its hangar, and is back with tick 105. The galaxy's levels name it from that
    /// tick on. Its list of who is in range comes up to three ticks behind them, over the other lane, and with it what the carrier says of its
    /// hangar.
    /// - The parked ship is in each picture. PREDICTED on the text before: FAILS from tick 105 on up to the list: the carrier is there and its
    ///   hangar is empty.
    /// - Where the list never names the carrier, the window shows who is in it for three levels from its first name on, and then no more; and a
    ///   window that is new shows nobody whom its list does not name. (★ The three levels only where the picture before had somebody in the carrier: F8-17b,
    ///   rule (o), [`g_inside_goes_along_a_carrier_that_another_player_sees_shows_nobody_here`].)
    ///
    /// **Example.** A carrier cuts through System 9 and is back in the galaxy after 80 milliseconds. Before, the shuttle in its hangar went out
    /// for some ticks when the carrier was back.
    #[test]
    fn g_inside_goes_along_the_list_comes_behind_the_level() {
        let carrier = Skies::ship(Skies::CARRIER);
        let parked = (Skies::PARKED, Some(carrier));
        for listed in 105..=108 {
            let mut skies = Skies::default();
            let mut seen = Vec::new();
            for at in 93..=112 {
                let is_away = (101..=104).contains(&at);
                match at {
                    101 => skies.goes(carrier, Skies::FAR, at),
                    105 => skies.goes(carrier, GALAXY, at),
                    _ => {}
                }
                skies.near_says(at, &[]);
                skies.galaxy_says(at, if is_away { &[] } else { &[5] });
                skies.galaxy_relays(Skies::FAR, at, if is_away { &[5] } else { &[] });
                let is_listed = (at <= 100) | (at >= listed);
                Skies::has_the_carrier(&mut skies.round, is_listed);
                if is_listed {
                    let hangar = Skies::hangar(at, &[Skies::PARKED]);
                    Skies::relays_the_hangar(&mut skies.round, at, hangar);
                }
                skies.round.prune_stale(&tuning());
                seen.push(skies.stand(at));
            }
            let round = |at: u64| {
                if (101..=104).contains(&at) {
                    Skies::FAR
                } else {
                    GALAXY
                }
            };
            let is_seen = |at: u64| vec![parked, (Skies::CARRIER, Some(round(at)))];
            let flies: Vec<_> = (93..=112).map(is_seen).collect();
            assert_eq!(seen, flies, "the list comes with tick {listed}");
        }
        let shows = |opens: u64, had_somebody: bool| {
            let mut skies = Skies::default();
            let holders = had_somebody.then_some(carrier).into_iter().collect();
            let last = Composed {
                holders,
                ..Composed::default()
            };
            let last = [(Skies::NEAR, Arc::new(last))];
            let shows = (opens..=112).map(|at| {
                skies.galaxy_says(at, if at < 105 { &[] } else { &[5] });
                let last = Last(Some(&last));
                let of = AsOf::tick(UniverseTick(at));
                let shows = |view: View<'_>| view.shows_who_is_in(carrier, of, last, &tuning());
                skies.round.both_ways(shows)
            });
            shows.collect::<Vec<bool>>()
        };
        let while_new: Vec<bool> = (93..=112).map(|at| (105..108).contains(&at)).collect();
        assert_eq!(shows(93, true), while_new, "a carrier that no list names");
        assert_eq!(shows(93, false), [false; 20], "nobody was in it before");
        assert_eq!(shows(105, true), [false; 8], "and in a window that is new");
    }

    /// Who counts as somebody in a realm for the next picture ([`Composed::has_somebody_in`]): each row that stands in it, and a player whose way up goes through it.
    #[test]
    fn a_picture_has_somebody_in_a_ship_where_a_row_stands_there_or_the_player_does() {
        let mut skies = Skies::default();
        skies.near_says(100, &[1]);
        skies.galaxy_says(100, &[5]);
        Skies::has_the_carrier(&mut skies.round, true);
        let hangar = Skies::hangar(100, &[2, Skies::PARKED]);
        Skies::relays_the_hangar(&mut skies.round, 100, hangar);
        let picture = skies.picture(100);
        assert_eq!(picture.holders, [Skies::ship(Skies::CARRIER)]);
        assert_eq!(picture.relay_rows, 2);
        let has = |realm: RealmId| picture.has_somebody_in(realm);
        let carrier = [Skies::ship(Skies::CARRIER), Skies::ship(1)].map(has);
        assert_eq!(carrier, [true, false]);
        let way_up = [Skies::NEAR, GALAXY, Skies::FAR].map(has);
        assert_eq!(way_up, [true, true, false]);
    }

    /// ★ G-INSIDE-GOES-ALONG 27, A HANGAR THAT NOBODY SAW COMES INTO NO PICTURE WHEN THE CARRIER LEAVES (F8-16c, ruling PH83; the step 1 plan's
    /// §3.126, rule C-6, F37; FOUND by the stories, when they asked of each ship whether an old word brought it back; written before the cure).
    /// A carrier with a ship parked in its hangar flies in the galaxy out of the player's range: the galaxy's list does not name it. It flies
    /// into System 9 with tick 101.
    /// - ★ The carrier is in no picture as long as it is in the galaxy (stage S6 of F8-17b, rule (q)), and it is in those of System 9, which says who is in it.
    /// - The parked ship is in no picture. PREDICTED on the text before: FAILS from the picture of tick 100 on that is made when the level of
    ///   tick 101 is here, up to the one of tick 107: the list says nothing of one that left, so the window showed who is in it.
    /// - Where the list named the carrier up to its crossing, the parked ship is in each of these pictures.
    ///
    /// **Example.** A carrier is so far away that a player sees no more than its light. When it flies into the next star system, its shuttles
    /// were in the picture for a moment.
    #[test]
    fn g_inside_goes_along_a_hangar_out_of_range_stays_out() {
        let carrier = Skies::ship(Skies::CARRIER);
        let parked = (Skies::PARKED, Some(carrier));
        let sees = |is_in_range: bool| {
            let mut skies = Skies::default();
            let mut seen = Vec::new();
            for at in 93..=107 {
                let is_there = at <= 100;
                if at == 101 {
                    skies.goes(carrier, Skies::FAR, at);
                }
                skies.near_says(at, &[]);
                skies.galaxy_says(at, if is_there { &[5] } else { &[] });
                skies.galaxy_relays(Skies::FAR, at, if is_there { &[] } else { &[5] });
                Skies::has_the_carrier(&mut skies.round, is_in_range & is_there);
                if is_there {
                    let hangar = Skies::hangar(at, &[Skies::PARKED]);
                    Skies::relays_the_hangar(&mut skies.round, at, hangar);
                }
                skies.round.prune_stale(&tuning());
                let before = (at > 93).then(|| skies.stand(at - 1));
                seen.push([before.unwrap_or_default(), skies.stand(at)]);
            }
            seen
        };
        let is_seen = |at: u64, is_in_range: bool| {
            let round = if at <= 100 { GALAXY } else { Skies::FAR };
            let own = is_in_range.then_some(parked).into_iter();
            let is_shown = is_in_range | (at > 100);
            own.chain(is_shown.then_some((Skies::CARRIER, Some(round))))
                .collect::<Vec<_>>()
        };
        for is_in_range in [true, false] {
            let flies = (93..=107).map(|at| {
                let before = (at > 93).then(|| is_seen(at - 1, is_in_range));
                [before.unwrap_or_default(), is_seen(at, is_in_range)]
            });
            assert_eq!(
                sees(is_in_range),
                flies.collect::<Vec<_>>(),
                "the carrier is in range: {is_in_range}"
            );
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 39, A CARRIER THAT COMES INTO THE RANGE OF ANOTHER PLAYER (F8-17b, rule (o), ruling PH83; the step 1 plan's §3.128; FOUND by the
    /// stories; written before the cure). A carrier flies in the galaxy far away from this player all the time, with a ship parked in its hangar. Another
    /// player of the same gateway has it in range from tick 101 on. From then on the galaxy's levels name it for all players of the gateway, and its computer
    /// tells who is in the hangar.
    /// - The parked ship is in no picture of this player. PREDICTED on the text before: FAILS in the pictures of the ticks 101 to 103, because the levels name the
    ///   carrier since a moment ago.
    /// - ★ Nor is the carrier (stage S6, rule (q); before, each picture had each mover that the level names).
    /// - Where the carrier comes into the range of this player too, some ticks later, the two are in each picture from that list on.
    ///
    /// **Example.** Two pilots fly in the galaxy. A carrier comes near the first one. The second one is far away from it and sees none of it. Before, the
    /// shuttle in its hangar stood in the second one's picture for three ticks, with its look, and then it was gone.
    #[test]
    fn g_inside_goes_along_a_carrier_that_another_player_sees_shows_nobody_here() {
        let carrier = (Skies::CARRIER, Some(GALAXY));
        let parked = (Skies::PARKED, Some(Skies::ship(Skies::CARRIER)));
        for listed in [102, 103, 104, 107, 200] {
            let mut skies = Skies::default();
            for at in 93..=112 {
                let is_named = at >= 101;
                skies.near_says(at, &[]);
                skies.galaxy_says(at, if is_named { &[5] } else { &[] });
                Skies::has_the_carrier(&mut skies.round, at >= listed);
                if is_named {
                    let hangar = Skies::hangar(at, &[Skies::PARKED]);
                    Skies::relays_the_hangar(&mut skies.round, at, hangar);
                }
                let seen = [parked, carrier].into_iter().filter(|_| at >= listed);
                let stands = skies.stand(at);
                let seen: Vec<_> = seen.collect();
                assert_eq!(stands, seen, "tick {at}, in range since {listed}");
            }
        }
    }

    /// ★ G-ROWS-IN-RANGE 2, WHO COMES INTO THE GALAXY BEFORE THE GALAXY'S LIST NAMES THEM (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); written before
    /// its run). The carrier flies out of System 7 with tick 101, and the galaxy's level of that tick names it. The galaxy's list for the player in System 7 names it with that
    /// tick, up to three ticks later, or never: then another player of the gateway has it in range, and this one has not.
    /// - The carrier is in each picture. Where no list names it, it is in those of three levels, and then it is out. PREDICTED: PASSES but for the last, where the text before
    ///   has it in all of them. Without the rule for one that came a moment ago, it is out from tick 101 up to the list.
    /// - A player who comes in from elsewhere with tick 101, and whose picture did not have it, sees it with the list and not before. PREDICTED on the text before: FAILS.
    /// - ★ A player who steps out of the carrier with tick 101 sees it at once: the picture before was drawn in it, and a picture has no row of the realm in which it is drawn. (ADDED when a control
    ///   stayed green; written before its run. PREDICTED: PASSES; it FAILS where the picture before is asked for its rows alone.)
    ///
    /// **Example.** A pilot flies beside a carrier over the edge of System 7. The galaxy's computer says each ship's place at each tick, and who is in range on another lane.
    /// The carrier does not blink.
    #[test]
    fn g_rows_in_range_one_that_came_a_moment_ago_waits_for_the_list() {
        let never = 200;
        // Who came to the player's place with tick 101: nobody, the player from elsewhere, or the player out of the carrier.
        let (was_here, elsewhere) = (None, Some(None));
        let carrier = Skies::ship(Skies::CARRIER);
        let steps_out = Some(Some(carrier));
        for (listed, comes) in [
            (101, was_here),
            (102, was_here),
            (103, was_here),
            (104, was_here),
            (never, was_here),
            (101, elsewhere),
            (103, elsewhere),
            (never, elsewhere),
            (101, steps_out),
            (103, steps_out),
            (never, steps_out),
        ] {
            let mut skies = Skies::default();
            let mut seen = Vec::new();
            for at in 95..=108 {
                let is_here = at <= 100;
                skies.near_says(at, if is_here { &[5] } else { &[] });
                skies.galaxy_says(at, if is_here { &[] } else { &[5] });
                Skies::has_the_carrier(&mut skies.round, at >= listed);
                if let Some(out_of) = comes.filter(|_| at == 101) {
                    skies.comes_in(out_of);
                }
                seen.push((at, skies.stand(at)));
            }
            let is_seen = |at: u64| {
                let is_new = (comes != elsewhere) & (101..=103).contains(&at);
                let is_there = (at <= 100) | is_new | (at >= listed);
                let round = if at <= 100 { Skies::NEAR } else { GALAXY };
                let own = is_there.then_some((Skies::CARRIER, Some(round)));
                (at, own.into_iter().collect::<Vec<_>>())
            };
            let flies: Vec<_> = (95..=108).map(is_seen).collect();
            assert_eq!(seen, flies, "in range since {listed}, comes: {comes:?}");
        }
    }

    /// ★ G-ROWS-IN-RANGE 4, WHERE THE PLAYER'S OWN COMPUTER HANGS (F8-17b, stage S6, ruling PH83; the step 1 plan's §3.128, rule (q); FOUND by thinking the random stories' fault to its end;
    /// written before the cure). System 7's computer hangs behind tick 100, so the player's picture stands on that tick. The galaxy's computer goes on. A carrier with a ship parked in its
    /// hangar flies in the galaxy beside the edge, and with tick 102 it flies on into System 9, or it flies out of the player's range.
    /// - The carrier and the parked ship are in each picture, as they were at tick 100, up to eight ticks later: what the carrier said of its hangar lives for seven levels. PREDICTED on the text before: FAILS in the picture that is made when the
    ///   galaxy's tick 106 is here.
    ///
    /// **Example.** A player walks in a ship, and the ship's computer hangs for half a second. The sky stands still. Before, each ship that flew out of the galaxy's list in that time
    /// vanished out of it, one after the other.
    #[test]
    fn g_rows_in_range_where_the_players_own_computer_hangs() {
        let carrier = Skies::ship(Skies::CARRIER);
        let stands = vec![
            (Skies::PARKED, Some(carrier)),
            (Skies::CARRIER, Some(GALAXY)),
        ];
        for flies_on in [true, false] {
            let mut skies = Skies {
                // (What the galaxy says to everybody is held for as long as a picture can stand on it.)
                round: WindowIngest::of(WindowScope::Occupants),
                ..Skies::default()
            };
            let mut seen = Vec::new();
            for at in 93..=108 {
                let is_away = flies_on & (at >= 102);
                if at <= 100 {
                    skies.near_says(at, &[]);
                }
                if is_away & (at == 102) {
                    skies.goes(carrier, Skies::FAR, at);
                }
                skies.galaxy_says(at, if is_away { &[] } else { &[5] });
                skies.galaxy_relays(Skies::FAR, at, if is_away { &[5] } else { &[] });
                Skies::has_the_carrier(&mut skies.round, at < 102);
                if !is_away {
                    let hangar = Skies::hangar(at, &[Skies::PARKED]);
                    Skies::relays_the_hangar(&mut skies.round, at, hangar);
                }
                skies.round.prune_stale(&tuning());
                seen.push((at, skies.stand(at.min(100))));
            }
            let all: Vec<_> = (93..=108).map(|at| (at, stands.clone())).collect();
            assert_eq!(seen, all, "the carrier flies on: {flies_on}");
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 40, THE WORD OF A HANGAR IS HERE BEFORE THE LEVEL THAT NAMES THE CARRIER (F8-17b, rule (o), ruling PH83; the step 1 plan's §3.128;
    /// FOUND by a random story whose levels come behind the words; written before the cure). A carrier with a ship parked in its hangar flies out of the galaxy
    /// into System 9 with tick 101, in the player's range. It is back in the galaxy with tick 115, far away: another player of the gateway has it in range there.
    /// What it says of its hangar comes up to three ticks before the galaxy's level of that tick.
    /// - The parked ship is in the pictures for as long as the hangar's last word lives, and then no more. PREDICTED on the text before: FAILS where that word
    ///   comes first, from it on up to the third level that names the carrier: the window took it for a word of the stay that ended in range.
    /// - ★ The carrier is there for three levels more, because the picture before had it in System 9. No list names it in that time, so it is out then (stage S6, rule (q);
    ///   before, it stood there for as long as the other player has it in range).
    /// - Where the clock of the carrier's computer is up to two ticks ahead, the hangar's last word is of a later tick than the level that names the carrier no
    ///   more. It is of that stay all the same, and the parked ship goes with the carrier. (A guard.)
    ///
    /// **Example.** A carrier dips into System 9 beside a pilot, and it comes out at the far side, a light-minute away. Before, the two shuttles in its hangar
    /// stood in the pilot's sky for a tenth of a second then.
    #[test]
    fn g_inside_goes_along_a_carrier_that_comes_back_far_away_shows_nobody() {
        let carrier = Skies::ship(Skies::CARRIER);
        let parked = (Skies::PARKED, Some(carrier));
        for (early, ahead) in [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2)] {
            let mut skies = Skies::default();
            for at in 93..=121 {
                let is_away = (101..115).contains(&at);
                match at {
                    101 => skies.goes(carrier, Skies::FAR, at),
                    115 => skies.goes(carrier, GALAXY, at),
                    _ => {}
                }
                skies.near_says(at, &[]);
                skies.galaxy_says(at, if is_away { &[] } else { &[5] });
                skies.galaxy_relays(Skies::FAR, at, if is_away { &[5] } else { &[] });
                Skies::has_the_carrier(&mut skies.round, at <= 100);
                let says = if at <= 100 { at + ahead } else { at + early };
                if (at <= 100) | (says >= 115) {
                    let hangar = Skies::hangar(says, &[Skies::PARKED]);
                    Skies::relays_the_hangar(&mut skies.round, says, hangar);
                }
                skies.round.prune_stale(&tuning());
                let round = if is_away { Skies::FAR } else { GALAXY };
                // (A look lives for seven levels behind the hangar's last word.)
                let seen = (at <= 107 + ahead).then_some(parked).into_iter();
                let own = (at < 118).then_some((Skies::CARRIER, Some(round)));
                let seen: Vec<_> = seen.chain(own).collect();
                let stands = skies.stand(at);
                assert_eq!(stands, seen, "tick {at}, {early} early, {ahead} ahead");
            }
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 24, WHO DOCKS BEFORE THE CARRIER FLIES INTO ANOTHER STAR SYSTEM (F8-16c, ruling PH83; the step 1 plan's §3.126,
    /// rule 17, F29; FOUND by an outside reader; written before the cure). The ship 1 docks into the carrier in the galaxy with tick 101, and
    /// the carrier's computer did not say so yet when the carrier flies into System 9 with tick 103. Nobody tells there who is in a ship. The
    /// galaxy's window still holds what was said of the hangar up to tick 102.
    /// - The ship 1 goes on for three ticks, and then it is out. PREDICTED on the text before: FAILS in the pictures of the ticks 104 to 109: it
    ///   flies on alone for as long as the hangar's last word lives.
    /// - The same where the orchestrator's note of the carrier's crossing comes five ticks late: System 9's computer names the carrier.
    /// - ★ The carrier is back with tick 107, and its hangar is told anew from tick 111 on. The ship 1 is back with that word and not before,
    ///   whether the note of the return comes in time or three ticks late. PREDICTED on the text before: FAILS in the same pictures.
    ///
    /// **Example.** A shuttle lands in a carrier's hangar, and the carrier flies into the next star system at once. A player who stays outside
    /// saw the shuttle fly on alone for one second and a half, on the way that it had before it landed.
    #[test]
    fn g_inside_goes_along_who_docks_before_the_carrier_flies_into_another_star_system() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let never = 200;
        let told = |went: u64, back: u64, came: u64| {
            let mut skies = Skies::default();
            skies.goes(docks, carrier, 101);
            let mut seen = Vec::new();
            for at in 93..=114 {
                let is_away = (103..back).contains(&at);
                if at == went {
                    skies.goes(carrier, Skies::FAR, 103);
                }
                if at == came {
                    skies.goes(carrier, GALAXY, back);
                }
                let here: &[u64] = match at {
                    ..=100 => &[1, 5],
                    _ if is_away => &[],
                    _ => &[5],
                };
                skies.near_says(at, &[]);
                skies.galaxy_says(at, here);
                skies.galaxy_relays(Skies::FAR, at, if is_away { &[5] } else { &[] });
                Skies::has_the_carrier(&mut skies.round, !is_away);
                let aboard: &[u64] = if at >= 111 { &[1, 2] } else { &[2] };
                if (at <= 102) | (at >= back + 4) {
                    Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, aboard));
                }
                skies.round.prune_stale(&tuning());
                let ship = skies.stand(at).into_iter().find(|(k, _)| *k == 1);
                seen.push((at, ship.and_then(|(_, round)| round)));
            }
            seen
        };
        let is_seen = |back: u64| {
            let there = (93..=114).map(|at| {
                let is_told = (back < never) & (at >= 111);
                let flies = (at <= 103).then_some(GALAXY);
                (at, flies.or(is_told.then_some(carrier)))
            });
            there.collect::<Vec<_>>()
        };
        for (went, back, came) in [
            (103, never, never),
            (108, never, never),
            (103, 107, 107),
            (103, 107, 110),
        ] {
            let seen = told(went, back, came);
            assert_eq!(
                seen,
                is_seen(back),
                "the notes come with tick {went} and {came}"
            );
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 28, WHAT COMES LATER BRINGS NOBODY BACK (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F39; FOUND by
    /// three random stories; written before the cure). The carrier flies out of System 9 into System 7 with tick 96, and the ship 1 docks into
    /// it with tick 101. The orchestrator's note says so. The hangar names the ship from tick 110 on.
    /// - System 7's computer says that the carrier is in range, and what it relays first of the hangar is of tick 103 and comes with tick 107.
    ///   The ship 1 flies on until the hangar names it. PREDICTED on the text before: FAILS (it is out in the pictures of the ticks 104 to 106,
    ///   and the hangar's first word brings it back, by its own word of tick 100).
    /// - System 7's list names the carrier late, with tick 107. So nobody tells who is in it up to then, and the ship 1 is out from tick 104 on.
    ///   The list does not bring it back. PREDICTED on the text before: FAILS in the pictures of the ticks 107 to 109.
    ///
    /// **Example.** A carrier flies into the star system, and a shuttle docks into it a tenth of a second later. The shuttle is in each
    /// player's picture all along. Before, it was out for a moment, and then it flew on beside the carrier for some ticks more.
    #[test]
    fn g_inside_goes_along_what_comes_later_brings_nobody_back() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let comes = |listed: u64, told: u64| {
            let mut skies = Skies::default();
            skies.goes(carrier, Skies::NEAR, 96);
            skies.goes(docks, carrier, 101);
            let mut seen = Vec::new();
            for at in 93..=112 {
                let named: &[u64] = match at {
                    ..=95 => &[1],
                    96..=100 => &[1, 5],
                    _ => &[5],
                };
                skies.near_says(at, named);
                skies.galaxy_says(at, &[]);
                if (at >= told) & (at < 110) {
                    let of = at - (told - told.min(103));
                    Skies::relays_the_hangar(&mut skies.near, of, Skies::hangar(of, &[3]));
                }
                if at >= 110 {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[1, 3]));
                }
                Skies::has_the_carrier(&mut skies.near, at >= listed);
                let ship = skies.stand(at).into_iter().find(|(k, _)| *k == 1);
                seen.push((at, ship.and_then(|(_, round)| round)));
            }
            seen
        };
        let is_seen = |last: u64| {
            let there = (93..=112).map(|at| {
                let flies = (at <= last).then_some(Skies::NEAR);
                (at, flies.or((at >= 110).then_some(carrier)))
            });
            there.collect::<Vec<_>>()
        };
        assert_eq!(comes(96, 107), is_seen(109));
        assert_eq!(comes(107, 98), is_seen(103));
    }

    /// ★ G-INSIDE-GOES-ALONG 29, WHO COMES IN LATER KEEPS WHAT THE OLD PICTURE HAD (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F40;
    /// FOUND by a random story; written before the cure). The carrier is in System 7, and the ship 1 docks into it there with tick 101. A
    /// player in the galaxy flies into System 7 behind that, and the gateway's window there opens with tick 106. The player's old picture has the
    /// ship still. The hangar names it from tick 110 on.
    /// - The ship 1 flies on until then. PREDICTED on the text before: FAILS in the pictures of the ticks 106 to 109 (the window opened behind the
    ///   docking, so the rule took it that nobody had heard who was in the carrier).
    ///
    /// **Example.** A pilot flies into a star system behind a carrier, and a shuttle lands in the carrier in that moment. The shuttle stays in
    /// the pilot's picture.
    #[test]
    fn g_inside_goes_along_who_comes_in_later_keeps_whom_the_picture_had() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 101);
        let mut seen = Vec::new();
        for at in 95..=112 {
            let named: &[u64] = if at <= 100 { &[1, 5] } else { &[5] };
            skies.galaxy_says(at, &[]);
            skies.galaxy_relays(Skies::NEAR, at, named);
            if at >= 106 {
                skies.near_says(at, named);
                Skies::has_the_carrier(&mut skies.near, true);
                let aboard: &[u64] = if at >= 110 { &[1, 3] } else { &[3] };
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
                let ship = skies.stand(at).into_iter().find(|(k, _)| *k == 1);
                seen.push((at, ship.and_then(|(_, round)| round)));
            }
        }
        let is_seen = |at: u64| (at, Some(if at >= 110 { carrier } else { Skies::NEAR }));
        assert_eq!(seen, (106..=112).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 30, WHO DOCKED LAST GOES WITH THE HANGAR (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6 and 17, F43; FOUND
    /// by some thirty random stories; written before the cure). The carrier flies out of the galaxy into System 7 with tick 101, with a ship
    /// parked in its hangar. It is out of the player's range there, so System 7's window does not show who is in it. The ship 1 docks into it with
    /// tick 104, and the orchestrator's note says so.
    /// - The parked ship stands in the hangar by the galaxy's last word, for as long as a look lives, up to tick 107. The ship 1 flies on for as
    ///   long. PREDICTED on the text before: FAILS in the picture of tick 108: the ship 1 is there alone. (The window knew for one level more
    ///   that the carrier had been in range than it held the word of the hangar.)
    ///
    /// **Example.** A carrier flies into System 7, far away from a player there, and a shuttle docks into it. A second and a half later the
    /// hangar leaves the player's picture, with everybody in it. Before, the shuttle was in the sky alone for one picture more.
    #[test]
    fn g_inside_goes_along_who_docked_last_goes_with_the_hangar() {
        let [docks, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 95..=110 {
            match at {
                101 => skies.goes(carrier, Skies::NEAR, at),
                104 => skies.goes(docks, carrier, at),
                _ => {}
            }
            let named: &[u64] = match at {
                ..=100 => &[1],
                101..=103 => &[1, 5],
                _ => &[5],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at <= 100 { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.round, at <= 100);
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3]));
            }
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let is_told = at <= 107;
            let ship = is_told.then_some((1, Some(Skies::NEAR)));
            let parked = is_told.then_some((3, Some(carrier)));
            let round = if at <= 100 { GALAXY } else { Skies::NEAR };
            let ships = ship.into_iter().chain(parked);
            ships.chain([(5, Some(round))]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (95..=110).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-INSIDE-GOES-ALONG 31, WHERE THE NEWEST WORDS OF A HANGAR ARE SHOWN NO MORE, NO OLDER ONES TAKE THEIR PLACE (F8-16c, ruling PH83; the step
    /// 1 plan's §3.126, rule C-6, F46; FOUND by two random stories; written before the cure). The carrier flies out of the galaxy into System 7
    /// with tick 101, with the ship 1 and a parked one in its hangar. System 7's computer tells of the hangar in the ticks 101 and 102, and the
    /// ship 1 ended with tick 102. Then the carrier is out of the player's range, so System 7's window shows who is in it for three levels more.
    /// - The ship 1 goes on for three ticks, and it is not back. PREDICTED on the text before: FAILS in the pictures of the ticks 106 and 107: the
    ///   galaxy's window holds the hangar still as it was before the crossing, and it spoke when System 7's one was silent.
    /// - ★ The parked ship and the carrier are there for the same three levels more, up to tick 105 (RESTATED by stage S6 of F8-17b, rule (q)). The galaxy's window shows who is
    ///   in the carrier for two ticks more. But the carrier is in no picture then, so nobody stands in it. PREDICTED on the text before: FAILS in the ticks 106 and 107.
    ///
    /// **Example.** A carrier flies into System 7, and one of its shuttles ends in the hangar. A moment later the carrier is too far away for a
    /// player to see who is in it. Before, the shuttle was in the hangar again for up to a second and a half.
    #[test]
    fn g_inside_goes_along_where_the_newest_words_are_shown_no_more() {
        let carrier = Skies::ship(Skies::CARRIER);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=109 {
            let is_out = at <= 100;
            if at == 101 {
                skies.goes(carrier, Skies::NEAR, at);
            }
            skies.near_says(at, if is_out { &[] } else { &[5] });
            skies.galaxy_says(at, if is_out { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.round, is_out);
            Skies::has_the_carrier(&mut skies.near, at == 101);
            let aboard: &[u64] = if at <= 101 { &[1, 3] } else { &[3] };
            match at {
                ..=100 => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, aboard)),
                101 | 102 => {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
                }
                _ => {}
            }
            skies.near.prune_stale(&tuning());
            skies.round.prune_stale(&tuning());
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let ship = (at <= 104).then_some((1, Some(carrier)));
            let round = if at <= 100 { GALAXY } else { Skies::NEAR };
            let others = [(3, Some(carrier)), (5, Some(round))].into_iter();
            let others = others.filter(|_| at <= 105);
            (at, ship.into_iter().chain(others).collect::<Vec<_>>())
        };
        assert_eq!(seen, (93..=109).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 32, OF TWO WORDS THAT ARE AS NEAR THE EARLIER ONE SPEAKS WHERE NOBODY NAMES THE SHIP (F8-16c, ruling PH83; the step 1
    /// plan's §3.126, rule C-6, F47; FOUND by two random stories; written before the cure). The carrier flies in System 7, out of the player's
    /// range, so nobody sees its hangar, in which the ships 1 and 3 are. It flies out into the galaxy, where it is in range. The ship 1 takes off with
    /// tick 102, and the galaxy's words come one tick ahead of the picture.
    /// - The carrier crosses with tick 101, and the galaxy names it from tick 102 on. In the picture of tick 101 System 7's word of the hangar is a
    ///   tick old and the galaxy's one is a tick ahead, and no level names the carrier. The earlier word speaks: the ship 1 is in the hangar, as it
    ///   was in truth. Then it goes on for three ticks. PREDICTED on the text before: FAILS (the later word spoke, so the ship 1 was not seen to
    ///   take off at all).
    /// - It crosses with tick 102, and System 7's level of that tick is not here yet. So nothing says that the carrier left. System 7's word of the
    ///   picture's own tick speaks. (A guard.)
    ///
    /// **Example.** A carrier comes into range right when it flies out of a star system, and a shuttle takes off from it in that moment. The player
    /// sees the shuttle leave the hangar.
    #[test]
    fn g_inside_goes_along_of_two_words_as_near_the_earlier_one_speaks() {
        let carrier = Skies::ship(Skies::CARRIER);
        for crosses in [101, 102] {
            let mut skies = Skies::default();
            skies.galaxy_says(95, &[]);
            let mut seen = Vec::new();
            for at in 95..=106 {
                if at == crosses {
                    skies.goes(carrier, GALAXY, at);
                }
                let is_here = at < crosses;
                skies.near_says(at, if is_here { &[5] } else { &[] });
                if is_here {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[1, 3]));
                }
                let ahead = at + 1;
                let is_there = ahead >= 102;
                skies.galaxy_says(ahead, if is_there { &[5] } else { &[] });
                Skies::has_the_carrier(&mut skies.round, is_there);
                if is_there {
                    Skies::relays_the_hangar(&mut skies.round, ahead, Skies::hangar(ahead, &[3]));
                }
                seen.push((at, skies.stand(at)));
            }
            let is_seen = |at: u64| {
                let ship = (101..=104).contains(&at).then_some((1, Some(carrier)));
                let parked = (at >= 101).then_some((3, Some(carrier)));
                let round = if at <= 101 { Skies::NEAR } else { GALAXY };
                let ships = ship.into_iter().chain(parked);
                (at, ships.chain([(5, Some(round))]).collect::<Vec<_>>())
            };
            let flies: Vec<_> = (95..=106).map(is_seen).collect();
            assert_eq!(seen, flies, "the carrier crosses with tick {crosses}");
        }
    }

    /// ★ G-INSIDE-GOES-ALONG 33, WHO ENDED WHILE THE CARRIER WAS AWAY IS NOT BACK WITH IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6,
    /// F46; found by reading the cure; a guard, PREDICTED to pass on it). The carrier flies out of the galaxy into System 7 with tick 101, where it
    /// is out of the player's range, and back out with tick 103. The ship 1 ended in its hangar with tick 101, and System 7's computer said so. The
    /// galaxy's computer tells of the hangar again from tick 106 on. Until then the galaxy's window holds the hangar as it was before all that.
    /// - The ship 1 goes on for three ticks and is not back, although the galaxy names the carrier and shows who is in it. PREDICTED on the text
    ///   before F46: FAILS up to tick 105.
    ///
    /// **Example.** A carrier dips into a star system for a moment, and a shuttle ends in its hangar right then. When the carrier is out again, the
    /// shuttle is not in the hangar.
    #[test]
    fn g_inside_goes_along_who_ended_while_the_carrier_was_away_is_not_back() {
        let carrier = Skies::ship(Skies::CARRIER);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=108 {
            let is_away = (101..=102).contains(&at);
            match at {
                101 => skies.goes(carrier, Skies::NEAR, at),
                103 => skies.goes(carrier, GALAXY, at),
                _ => {}
            }
            skies.near_says(at, if is_away { &[5] } else { &[] });
            skies.galaxy_says(at, if is_away { &[] } else { &[5] });
            Skies::has_the_carrier(&mut skies.round, !is_away);
            match at {
                ..=100 => {
                    Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[1, 3]));
                }
                101 | 102 => {
                    Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[3]));
                }
                106.. => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3])),
                _ => {}
            }
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let ship = (at <= 103).then_some((1, Some(carrier)));
            let is_away = (101..=102).contains(&at);
            let round = if is_away { Skies::NEAR } else { GALAXY };
            let ships = ship.into_iter().chain([(3, Some(carrier))]);
            (at, ships.chain([(5, Some(round))]).collect::<Vec<_>>())
        };
        assert_eq!(seen, (93..=108).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 34, THE HANGAR ROUND A PLAYER IS TOLD BY ITS OWN COMPUTER (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6,
    /// F46; written after a control showed that no gate held it; a guard, PREDICTED to pass). A player sits in the ship 3, which is moored in the
    /// carrier's hangar. The carrier flies out of the galaxy into System 7 with tick 99, and the ship 2 ends in the hangar with that tick. Another
    /// player is in System 7, so the galaxy's window round System 7 is open since before. The carrier was out of its range, and it holds the hangar
    /// all the same, by the word of tick 98, for as long as a look lives, up to tick 105: a computer relays the inside of each child that runs.
    /// - The ship 2 goes on for three ticks and is not back.
    ///
    /// **Example.** A shuttle ends in the hangar of a carrier right when the carrier flies into System 7. Whoever sits in another shuttle in that hangar
    /// does not see it there again.
    #[test]
    fn g_inside_goes_along_the_hangar_round_a_player_is_told_by_its_own_computer() {
        let [own, ends, carrier] = [Skies::PARKED, 2, Skies::CARRIER].map(Skies::ship);
        let mut spoken = Spoken::default();
        let mut windows = [(); 4].map(|()| WindowIngest::default());
        let mut seen = Vec::new();
        for at in 93..=107 {
            let t = UniverseTick(at);
            let is_in_near = at >= 99;
            let inside = Skies::hangar(at, if is_in_near { &[3] } else { &[2, 3] });
            let flies = |frame: FrameRef, is_there: bool| {
                let carrier: &[u64] = if is_there { &[Skies::CARRIER] } else { &[] };
                Skies::ships(at, frame, carrier)
            };
            let place = flies(sys(), true)[0].pose;
            let near = Skies::frame_of(Skies::NEAR);
            let near = row(Skies::NEAR, near, galaxy(), DVec3::ZERO, t);
            let round = [near].into_iter().chain(flies(galaxy(), !is_in_near));
            let moored = hop(own, DVec3::X * 30.0, DVec3::ZERO);
            let says = [
                level(t, None, Vec::new()),
                level(t, Some(moored), inside.clone()),
                level(
                    t,
                    Some(hop(carrier, pm(&place), place.vel)),
                    flies(sys(), is_in_near),
                ),
                level(
                    t,
                    Some(hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO)),
                    round.collect(),
                ),
            ];
            for (window, says) in windows.iter_mut().zip(says) {
                assert_eq!(window.ingest_frame(says, &tuning()), Ingested::Applied);
            }
            spoken.hear(t, &tuning());
            Skies::has_the_carrier(&mut windows[2], is_in_near);
            Skies::has_the_carrier(&mut windows[3], false);
            let teller = if is_in_near { 2 } else { 3 };
            Skies::relays_the_hangar(&mut windows[teller], at, inside);
            windows[3].prune_stale(&tuning());
            if !is_in_near {
                continue;
            }
            let levels = windows.each_ref().map(|window| {
                let level = window.level_for(t, None, &tuning());
                level.expect("each of them spoke")
            });
            let picture = compose_in(
                own,
                Skies::frame_of(own),
                t,
                &[own, carrier, Skies::NEAR, GALAXY],
                &[0, 1, 2, 3].map(|k| windows[k].roster_of(&levels[k], &tuning())),
                4,
                &windows.each_ref(),
                None,
                nothing_beyond(&spoken),
                &tuning(),
            );
            let aboard = picture
                .rows
                .iter()
                .filter(|row| row.parent == Some(carrier));
            seen.push((at, aboard.map(|row| row.realm).collect::<Vec<_>>()));
        }
        let goes_on = |at: u64| (at, (at <= 101).then_some(ends).into_iter().collect());
        assert_eq!(seen, (99..=107).map(goes_on).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 35, THE NOTE OF A DOCKING COMES LATE (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6 and 17, F31; written after
    /// a control showed that no gate held it; a guard, PREDICTED to pass). The ship 3 is in System 7 since tick 50, and the orchestrator's note says
    /// so. It docks into the carrier with tick 100, and the carrier flies out into the galaxy with tick 102. The galaxy's computer names the
    /// carrier from tick 104 on, and it relays the hangar from tick 107 on. The note of the docking comes with tick 104.
    /// - The ship is in the hangar from tick 100 on. The note that is here meanwhile is older than the hangar's last word, so it says nothing
    ///   of who left the hangar.
    ///
    /// **Example.** A shuttle lands in a carrier that flies over an edge a moment later. The carrier's own computer says that the shuttle is aboard
    /// before the orchestrator's note of the landing comes.
    #[test]
    fn g_inside_goes_along_where_the_note_of_the_docking_comes_late() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, Skies::NEAR, 50);
        let mut seen = Vec::new();
        for at in 93..=110 {
            match at {
                102 => skies.goes(carrier, GALAXY, at),
                104 => skies.goes(docks, carrier, 100),
                _ => {}
            }
            let named: &[u64] = match at {
                ..=99 => &[3, 5],
                100 | 101 => &[5],
                _ => &[],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at >= 104 { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.near, at <= 101);
            Skies::has_the_carrier(&mut skies.round, at >= 104);
            let hangar = Skies::hangar(at, if at >= 100 { &[3] } else { &[] });
            match at {
                ..=101 => Skies::relays_the_hangar(&mut skies.near, at, hangar),
                107.. => Skies::relays_the_hangar(&mut skies.round, at, hangar),
                _ => {}
            }
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let docks = if at <= 99 { Skies::NEAR } else { carrier };
            let round = if at <= 103 { Skies::NEAR } else { GALAXY };
            (at, vec![(3, Some(docks)), (5, Some(round))])
        };
        assert_eq!(seen, (93..=110).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 36, A NOTE CAN SAY WHERE A SHIP IS, AND NOT THAT IT MOVED (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6
    /// and 17, F31; written after a control showed that no gate held it; a guard, PREDICTED to pass). The ship 3 is parked in the carrier's hangar for
    /// long, and the gateway knows no note of that. The carrier flies out of System 7 with tick 101. The galaxy's computer names it from tick
    /// 103 on, and it relays the hangar from tick 108 on. In tick 102 the gateway asks where the ship 3 stands, and the orchestrator's answer is dated
    /// with that tick.
    /// - The ship is in the hangar in each picture: a note that has it where the hangar's word has it takes nothing from that word.
    ///
    /// **Example.** A player logs in aboard a shuttle in a hangar, in the moment in which the carrier flies over an edge. The shuttle stays where it is for
    /// everybody who looks on.
    #[test]
    fn g_inside_goes_along_a_note_that_says_where_a_ship_is_takes_it_from_nowhere() {
        let [parked, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=110 {
            match at {
                101 => skies.goes(carrier, GALAXY, at),
                102 => skies.goes(parked, carrier, at),
                _ => {}
            }
            skies.near_says(at, if at <= 100 { &[5] } else { &[] });
            skies.galaxy_says(at, if at >= 103 { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            Skies::has_the_carrier(&mut skies.round, at >= 103);
            let hangar = Skies::hangar(at, &[3]);
            match at {
                ..=100 => Skies::relays_the_hangar(&mut skies.near, at, hangar),
                108.. => Skies::relays_the_hangar(&mut skies.round, at, hangar),
                _ => {}
            }
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let round = if at <= 102 { Skies::NEAR } else { GALAXY };
            (at, vec![(3, Some(carrier)), (5, Some(round))])
        };
        assert_eq!(seen, (93..=110).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 37, WHO FLIES IN WHILE A CARRIER FLIES OUT SEES ITS HANGAR (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-6;
    /// FOUND by a wide run of the stories; this gate written after a control showed that no gate held it; a guard, PREDICTED to pass). A player
    /// flies into System 7 with tick 101, and with that tick the carrier flies out of it. System 7's window for the player opens with the level of tick
    /// 101, which does not name the carrier, and what the carrier said of its hangar at tick 100 comes with it. The galaxy's computer names the
    /// carrier from tick 101 on, and it relays the hangar from tick 106 on.
    /// - The parked ship is in the player's first picture and in each one behind it.
    ///
    /// **Example.** A pilot flies into a star system past a carrier that flies out. The shuttle in its open hangar is there from the first moment on.
    #[test]
    fn g_inside_goes_along_who_flies_in_while_the_carrier_flies_out_sees_its_hangar() {
        let carrier = Skies::ship(Skies::CARRIER);
        let mut skies = Skies::default();
        skies.goes(carrier, GALAXY, 101);
        skies.comes_in_from_elsewhere();
        let mut seen = Vec::new();
        for at in 95..=109 {
            skies.galaxy_says(at, if at >= 101 { &[5] } else { &[] });
            Skies::has_the_carrier(&mut skies.round, at >= 101);
            if at >= 106 {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3]));
            }
            if at >= 101 {
                skies.near_says(at, &[]);
                if at == 101 {
                    Skies::relays_the_hangar(&mut skies.near, 100, Skies::hangar(100, &[3]));
                }
                seen.push((at, skies.stand(at)));
            }
        }
        let is_seen = |at: u64| (at, vec![(3, Some(carrier)), (5, Some(GALAXY))]);
        assert_eq!(seen, (101..=109).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 38, WHERE A SHIP IS ON ITS WAY TO IS SETTLED FIRST (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F33; FOUND by a
    /// second reading of the rule; this gate written after a control showed that no gate held it; a guard, PREDICTED to pass). The ship 3 docks into
    /// the carrier in System 7 with tick 99, and the carrier flies out into the galaxy with tick 101. The carrier's computer is late: its last
    /// word of the hangar is of tick 98, and the next one comes with tick 108, by the galaxy. The galaxy's computer is late too: it names the
    /// carrier from tick 105 on. Both ships are in the player's range, so the picture asks for the inside of each of them.
    /// - The ship 3 flies on by System 7's word of tick 98 until the hangar's word has it. In the ticks 102 to 104 nobody names the carrier, and the
    ///   ship asks where the carrier stands: by the carrier's own last word.
    ///
    /// **Example.** A shuttle lands in a carrier that flies over an edge a tenth of a second later. It stays in the picture, whichever of the two has the
    /// lower number.
    #[test]
    fn g_inside_goes_along_who_docks_into_a_carrier_that_nobody_names_for_some_ticks() {
        let [docks, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=111 {
            match at {
                99 => skies.goes(docks, carrier, at),
                101 => skies.goes(carrier, GALAXY, at),
                _ => {}
            }
            let named: &[u64] = match at {
                ..=98 => &[3, 5],
                99 | 100 => &[5],
                _ => &[],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at >= 105 { &[5] } else { &[] });
            Skies::has(&mut skies.near, Skies::PARKED, at <= 98);
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            Skies::has_the_carrier(&mut skies.round, at >= 105);
            match at {
                ..=98 => Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, &[])),
                108.. => Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[3])),
                _ => {}
            }
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let docks = if at <= 107 { Skies::NEAR } else { carrier };
            let round = if at <= 104 { Skies::NEAR } else { GALAXY };
            (at, vec![(3, Some(docks)), (5, Some(round))])
        };
        assert_eq!(seen, (93..=111).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-INSIDE-GOES-ALONG 25, A HANGAR THAT NOBODY RELAYS BRINGS NOBODY BACK WHO LEFT IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rules
    /// C-6 and 17, F31; FOUND by an outside reader; written before the cure). The carrier flies into System 9 with tick 101, with the ship 1 in
    /// its hangar and a parked one. Nobody tells there who is in a ship, so the hangar lives by its last word, for seven LEVELS of the
    /// galaxy's window. The ship 1 takes off with tick 102 and ends with tick 103. Behind that tick the galaxy's computer hangs until tick 113.
    /// - The parked ship stands in the hangar for as long as the hangar lives, up to tick 116. The ship 1 goes on for three ticks and is not
    ///   back. PREDICTED on the text before: FAILS in the pictures of the ticks 113 to 116: it is in the hangar again. (What said that it left
    ///   System 9 lives for ten TICKS.)
    ///
    /// **Example.** A carrier with a shuttle in its hangar is in a far star system. The shuttle takes off there and lands on a planet. The
    /// galaxy's computer hangs for a second. Before, the shuttle was in the hangar again behind that second.
    #[test]
    fn g_inside_goes_along_a_hangar_that_nobody_relays_brings_nobody_back() {
        let [leaves, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        let mut seen = Vec::new();
        for at in 93..=118 {
            match at {
                101 => skies.goes(carrier, Skies::FAR, at),
                102 => skies.goes(leaves, Skies::FAR, at),
                _ => {}
            }
            let there: &[u64] = match at {
                ..=100 => &[],
                102 => &[1, 5],
                _ => &[5],
            };
            skies.near_says(at, &[]);
            if (at <= 103) | (at >= 113) {
                skies.galaxy_says(at, if at <= 100 { &[5] } else { &[] });
                skies.galaxy_relays(Skies::FAR, at, there);
                Skies::has_the_carrier(&mut skies.round, at <= 100);
            }
            if at <= 100 {
                Skies::relays_the_hangar(&mut skies.round, at, Skies::hangar(at, &[1, 3]));
            }
            skies.round.prune_stale(&tuning());
            seen.push(skies.stand(at));
        }
        let is_seen = |at: u64| {
            let round = if at <= 100 { GALAXY } else { Skies::FAR };
            let stands = if at <= 101 { carrier } else { Skies::FAR };
            let ship = (at <= 105).then_some((1, Some(stands)));
            let parked = (at <= 116).then_some((3, Some(carrier)));
            let ships = ship.into_iter().chain(parked);
            ships.chain([(5, Some(round))]).collect::<Vec<_>>()
        };
        let flies: Vec<_> = (93..=118).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ WHERE NOTHING HAPPENS NOTHING IS LOOKED FOR, IN ONE FOLD (F8-16c, ruling PH83; the step 1 plan's §3.126 item 6; written after two
    /// controls showed that no gate held it; a guard): an empty hangar costs a fold nothing, and so does a ship that is there.
    /// - A carrier with nobody in its hangar, and one with two ships in it.
    /// - A player flies into System 7 with tick 101. The galaxy relayed System 7's inside up to tick 100, with two ships, and System 7's own
    ///   first level names both. So nobody left, and no last word is read.
    /// - ★ A player who is on the ninth planet of System 7 since more than ten ticks: no further window is asked who left the planet ([`Folding::told_elsewhere`], F8-17b). With a window that is
    ///   one tick younger the galaxy's is, twice.
    ///
    /// **Example.** A thousand hulls fly in System 7, and nobody parked a shuttle in one of them. Each picture asks each hull once whether it
    /// is empty.
    #[test]
    fn g_quiet_fold_nobody_aboard_and_nobody_gone_cost_nothing() {
        let made = |makes: &dyn Fn() -> Composed| {
            crate::tally::take();
            let _picture = makes();
            let made = crate::tally::take();
            let count = |what: &str| made.get(what).copied().unwrap_or_default();
            let asks = count("a look into a further window of a way");
            let what = ["an inside with somebody in it", "a last word"].map(count);
            (what, asks)
        };
        let counts = |skies: &Skies, at: u64| made(&|| skies.picture(at)).0;
        let hangar = |aboard: &[u64]| {
            let mut skies = Skies::default();
            skies.near_says(100, &[5]);
            skies.galaxy_says(100, &[]);
            Skies::relays_the_hangar(&mut skies.near, 100, Skies::hangar(100, aboard));
            Skies::has_the_carrier(&mut skies.near, true);
            counts(&skies, 100)
        };
        assert_eq!([hangar(&[]), hangar(&[2, 3])], [[0, 0], [1, 0]]);
        let mut comes = Skies::default();
        for at in 99..=101 {
            comes.galaxy_says(at, &[]);
        }
        for at in [99, 100] {
            comes.galaxy_relays(Skies::NEAR, at, &[1, 2]);
        }
        comes.near_says(101, &[1, 2]);
        assert_eq!(counts(&comes, 101), [0, 0]);
        let stays = |since: u64| {
            let here = RealmId::Planet(9);
            let (mut skies, mut own) = (Skies::default(), WindowIngest::default());
            for at in since..=101 {
                let t = UniverseTick(at);
                let planet = row(here, Skies::frame_of(here), sys(), DVec3::ZERO, t);
                let hop = hop(here, DVec3::ZERO, DVec3::ZERO);
                let says = [level(t, None, vec![]), level(t, Some(hop), vec![planet])];
                for (window, says) in [&mut own, &mut skies.near].into_iter().zip(says) {
                    assert_eq!(window.ingest_frame(says, &tuning()), Ingested::Applied);
                }
                skies.galaxy_says(at, &[]);
            }
            let way = [
                (here, &own),
                (Skies::NEAR, &skies.near),
                (GALAXY, &skies.round),
            ];
            made(&|| skies.picture_by(101, &way))
        };
        assert_eq!([90, 91].map(stays), [([0, 0], 0), ([0, 0], 2)]);
    }

    /// ★ G-TURN-OVER-AN-EDGE 1, INTO A SHIP THAT TURNS AND OUT OF IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; FOUND by a
    /// story with a shuttle that docks; written before the cure): A TURN GOES OVER AN EDGE IN AXES THAT DO NOT TURN. The carrier turns,
    /// the ship 3 turns as fast, and the ship 2 twice as fast. So in the hangar the ship 3 lies still, and the ship 2 turns as fast as
    /// the carrier does outside. Both dock with tick 101, and the carrier's computer says so in that tick alone; or both take off with
    /// tick 101, and System 7's computer says so in that tick alone.
    /// - Both turn on evenly. PREDICTED on the text before: FAILS in the pictures of the ticks 102 and 103. A ship that docked turns on by
    ///   its turn under the sky, and the carrier's turn is in its place already: 5 and 8 ticks of the carrier's turn in place of 4 and 6
    ///   for the ship 2, and 3 and 5 in place of 2 and 3 for the ship 3. One that took off turns on by its turn in the hangar alone: 3
    ///   and 4, and 1 and 1.
    /// - ★ Also where the carrier itself leaves System 7 with tick 102: nobody names it yet, or the galaxy's computer says one word of it.
    ///   Then no word of the picture's tick tells how the carrier turns, and its older words do.
    ///
    /// **Example.** A carrier rolls slowly, and a shuttle lands in its hangar. The carrier's computer is late for one tick right then.
    /// The shuttle rolls with the carrier. Before, it stood askew in the hangar for that tick.
    #[test]
    fn g_turn_over_an_edge_into_a_ship_that_turns_and_out_of_it() {
        let hangar = Skies::frame_of(Skies::ship(Skies::CARRIER));
        let cases = [
            (true, None),
            (false, None),
            (true, Some(0)),
            (true, Some(1)),
        ];
        let turned = cases.map(|(docks, carrier_leaves)| {
            let mut skies = Skies::default();
            Skies::has_the_carrier(&mut skies.near, true);
            let mut turned = Vec::new();
            for at in 97..=103 {
                let is_aboard = (at >= 101) == docks;
                // (With tick 102 the carrier leaves too, and the galaxy's computer says so many words of it.)
                let away = carrier_leaves.filter(|_| at >= 102);
                let told = away.is_some_and(|words| at < 102 + words);
                if away.is_none() | told {
                    skies.galaxy_says(at, if told { &[Skies::CARRIER] } else { &[] });
                }
                // (The computer of the realm that they went into says one word of them.)
                if (at <= 101) | docks {
                    let beside = [(2, 2.0), (3, 1.0)].map(|ship| Skies::turner(at, sys(), ship));
                    let rows = beside.into_iter().filter(|_| !is_aboard);
                    let carrier = Skies::ships(at, sys(), &[Skies::CARRIER]);
                    let rows = rows.chain(carrier.into_iter().filter(|_| away.is_none()));
                    let says = level(UniverseTick(at), None, rows.collect());
                    assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
                    skies.spoken.hear(UniverseTick(at), &tuning());
                }
                if (at <= 101) | !docks {
                    let aboard = [(2, 1.0), (3, 0.0)].map(|ship| Skies::turner(at, hangar, ship));
                    let rows = aboard.into_iter().filter(|_| is_aboard);
                    Skies::relays_the_hangar(&mut skies.near, at, rows.collect());
                }
                let ships = [2, 3, Skies::CARRIER];
                turned.extend((at >= 101).then(|| ships.map(|k| skies.turned(at, k))));
            }
            turned
        });
        let evenly = [[2.0, 1.0, 1.0], [4.0, 2.0, 2.0], [6.0, 3.0, 3.0]];
        assert_eq!(turned, [evenly; 4], "cases {cases:?}");
    }

    /// ★ G-TURN-OVER-AN-EDGE 2, AS THOSE ABOARD SEE IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; written before the cure).
    /// A player sits in the ship 3, which is moored in the hangar, a quarter turn on its side. The carrier turns, and the ship 2 turns
    /// twice as fast. It takes off with tick 101, and System 7's computer says so in that tick alone; or it docks with tick 101, and the
    /// carrier's computer says so in that tick alone. Both the carrier and System 7 are realms round the player's own one, so the
    /// carrier's turn is the one that System 7's computer states with the way up.
    /// - The ship 2 turns on evenly in the player's picture, about the axis of the carrier. PREDICTED on the text before: FAILS (askew by
    ///   one and two ticks of the carrier's turn).
    #[test]
    fn g_turn_over_an_edge_as_those_aboard_see_it() {
        let [own, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let [own_frame, hangar] = [own, carrier].map(Skies::frame_of);
        let lies = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let askew = [false, true].map(|docks| {
            let mut windows = [(); 3].map(|()| WindowIngest::default());
            let mut askew = Vec::new();
            for at in 97..=103 {
                let is_aboard = (at >= 101) == docks;
                let says = |hop: Option<HopRow>, rows| level(UniverseTick(at), hop, rows);
                let hop_of = |row: &RealmSnap, spin: DVec3| HopRow {
                    child: row.realm,
                    placement: FramePlacement {
                        origin: pm(&row.pose),
                        orientation: row.pose.orient,
                        angular_velocity: spin,
                        ..FramePlacement::identity()
                    },
                };
                let mut moored = Skies::hangar(at, &[Skies::PARKED]);
                moored[0].pose.orient = lies;
                let rolls = Skies::ships(at, sys(), &[Skies::CARRIER]);
                let aboard = is_aboard.then(|| Skies::turner(at, hangar, (2, 1.0)));
                let beside = (!is_aboard).then(|| Skies::turner(at, sys(), (2, 2.0)));
                let inside = moored.iter().copied().chain(aboard).collect();
                let round = rolls.iter().copied().chain(beside).collect();
                let levels = [
                    (true, says(None, Vec::new())),
                    (
                        (at <= 101) | !docks,
                        says(Some(hop_of(&moored[0], DVec3::ZERO)), inside),
                    ),
                    (
                        (at <= 101) | docks,
                        says(Some(hop_of(&rolls[0], DVec3::Y * Skies::TURN_RPS)), round),
                    ),
                ];
                for (window, (is_said, says)) in windows.iter_mut().zip(levels) {
                    let heard = is_said.then(|| window.ingest_frame(says, &tuning()));
                    assert!(heard.is_none_or(|heard| heard == Ingested::Applied));
                }
                if at < 101 {
                    continue;
                }
                let (t, spoken) = (UniverseTick(at), Spoken::default());
                let levels = windows.each_ref().map(|window| {
                    let level = window.level_for(t, None, &tuning());
                    level.expect("each of them spoke")
                });
                let picture = compose_in(
                    own,
                    own_frame,
                    t,
                    &[own, carrier, Skies::NEAR],
                    &[0, 1, 2].map(|k| windows[k].roster_of(&levels[k], &tuning())),
                    3,
                    &windows.each_ref(),
                    None,
                    nothing_beyond(&spoken),
                    &tuning(),
                );
                let ship = composed_in(&picture.rows, Skies::ship(2)).expect("the ship");
                let in_the_hangar = Skies::turner(at, hangar, (2, 1.0)).pose.orient;
                askew.push(
                    ship.pose
                        .orient
                        .angle_between(lies.inverse() * in_the_hangar),
                );
            }
            askew
        });
        assert!(
            askew.iter().flatten().all(|askew| *askew < 1.0e-6),
            "the take-off, the docking: askew by {askew:?}"
        );
    }

    /// ★ G-TURN-OVER-AN-EDGE 6, THE CARRIER ROUND A PLAYER (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16, F35; FOUND by the stories,
    /// when a player stood in a carrier's hangar in them; written before the cure). A player sits in the ship 3, which is moored in the hangar of
    /// a carrier that turns, a quarter turn on its side. The carrier flew out of the galaxy into System 7. The window round it there has one
    /// word, two ticks behind the picture's tick or two ticks ahead of it. The galaxy's computer is heard too.
    /// - (1) The galaxy's computer never named the carrier. It stands round the player as it is, in each picture. PREDICTED on the text before:
    ///   FAILS (askew by two ticks of the carrier's turn: one row alone tells no turn, and the hop beside it tells it).
    /// - (2) The galaxy's computer named it before, and tells how it turned. It stands round the player as it is. PREDICTED on the first text of
    ///   the cure: FAILS (askew the other way round: the hop has the carrier in the picture's tick, and it was turned on once more).
    /// - (3) The galaxy's computer names it in the picture's own tick still, a hand's breadth beside the place that System 7's word gives for
    ///   that tick: the carrier brakes, and no word states that. It stands round the player as it is, in System 7. PREDICTED on that text:
    ///   FAILS (it stands in the galaxy, 0.2 m off: the hangar moves about the player).
    ///
    /// **Example.** A shuttle is parked in the hangar of a carrier that rolls at 40 degrees a second. The carrier flies out of System 7. Before,
    /// whoever sat in the shuttle saw the hangar round them jump by one degree and a half for a moment.
    #[test]
    fn g_turn_over_an_edge_the_carrier_round_a_player_stands_as_it_is() {
        let [own, carrier] = [Skies::PARKED, Skies::CARRIER].map(Skies::ship);
        let [own_frame, hangar] = [own, carrier].map(Skies::frame_of);
        let lies = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
        let t = UniverseTick(101);
        let hop_of = |row: &RealmSnap, spin: DVec3| HopRow {
            child: row.realm,
            placement: FramePlacement {
                origin: pm(&row.pose),
                orientation: row.pose.orient,
                angular_velocity: spin,
                ..FramePlacement::identity()
            },
        };
        let cases = [
            (99, None),
            (103, None),
            (99, Some(98)),
            (103, Some(100)),
            (103, Some(101)),
        ];
        let stands = cases.map(|(said, last)| {
            let mut moored = Skies::hangar(t.0, &[Skies::PARKED]);
            moored[0].pose.orient = lies;
            let rolls = |at: u64, frame: FrameRef| {
                let mut rolls = Skies::ships(at, frame, &[Skies::CARRIER]);
                rolls[0].pose.vel = DVec3::ZERO;
                rolls
            };
            let round = rolls(said, sys());
            let hops = hop_of(&round[0], DVec3::Y * Skies::TURN_RPS);
            let own_levels = [
                level(t, None, Vec::new()),
                level(t, Some(hop_of(&moored[0], DVec3::ZERO)), moored),
                level(UniverseTick(said), Some(hops), round),
            ];
            let mut windows = [(); 4].map(|()| WindowIngest::default());
            for (window, says) in windows.iter_mut().zip(own_levels) {
                assert_eq!(window.ingest_frame(says, &tuning()), Ingested::Applied);
            }
            for at in 95..=t.0 {
                let frame = Skies::frame_of(Skies::NEAR);
                let near = row(Skies::NEAR, frame, galaxy(), DVec3::ZERO, UniverseTick(at));
                let named = last.filter(|last| at <= *last);
                let named = named.into_iter().flat_map(|_| rolls(at, galaxy()));
                let rows = std::iter::once(near).chain(named).collect();
                let hop = Some(hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO));
                let says = level(UniverseTick(at), hop, rows);
                assert_eq!(windows[3].ingest_frame(says, &tuning()), Ingested::Applied);
            }
            let levels = windows.each_ref().map(|window| {
                let level = window.level_for(t, None, &tuning());
                level.expect("each of them spoke")
            });
            let spoken = Spoken::default();
            let picture = compose_in(
                own,
                own_frame,
                t,
                &[own, carrier, Skies::NEAR, GALAXY],
                &[0, 1, 2, 3].map(|k| windows[k].roster_of(&levels[k], &tuning())),
                4,
                &windows.each_ref(),
                None,
                nothing_beyond(&spoken),
                &tuning(),
            );
            let row = composed_in(&picture.rows, carrier).expect("the carrier");
            let off_m = pm(&row.pose).distance(lies.inverse() * (DVec3::X * -30.0));
            let askew = row.pose.orient.angle_between(lies.inverse());
            assert_eq!((row.pose.frame, row.frame), (own_frame, hangar));
            (row.parent, row.said.0, off_m < 1.0e-3, askew < 1.0e-6)
        });
        let as_it_is = cases.map(|(said, _)| (Some(Skies::NEAR), said, true, true));
        assert_eq!(stands, as_it_is, "cases {cases:?}");
    }

    /// ★ G-TURN-OVER-AN-EDGE 3, TWO COMPUTERS RELAY ONE HANGAR (F8-16c, ruling PH83; the step 1 plan's §3.126, rules C-6 and 16; written after
    /// a control showed that no gate held it; a guard, PREDICTED to pass on the text before). The ship 2 docks into the carrier with tick 98,
    /// and the carrier flies out of System 7 with tick 101. The galaxy's computer relays the hangar from tick 103 on, one hop late. So in the
    /// picture of tick 104 one word of the galaxy's names the ship, and the words that System 7 relayed before tell how it turns there.
    /// - Both ships in the hangar stand and turn there as they do in truth, in each picture.
    #[test]
    fn g_turn_over_an_edge_where_two_computers_relay_one_hangar() {
        let [docks, carrier] = [2, Skies::CARRIER].map(Skies::ship);
        let mut skies = Skies::default();
        skies.goes(docks, carrier, 98);
        skies.goes(carrier, GALAXY, 101);
        let mut seen = Vec::new();
        for at in 93..=107 {
            let named: &[u64] = match at {
                ..=97 => &[2, 5],
                98..=100 => &[5],
                _ => &[],
            };
            skies.near_says(at, named);
            skies.galaxy_says(at, if at >= 101 { &[5] } else { &[] });
            let late: u64 = at - 1;
            if at <= 100 {
                let aboard: &[u64] = if at <= 97 { &[3] } else { &[2, 3] };
                Skies::relays_the_hangar(&mut skies.near, at, Skies::hangar(at, aboard));
            } else if late >= 103 {
                Skies::relays_the_hangar(&mut skies.round, late, Skies::hangar(late, &[2, 3]));
            }
            Skies::has_the_carrier(&mut skies.near, at <= 100);
            Skies::has_the_carrier(&mut skies.round, at >= 101);
            let inside = Skies::hangar(at, &[2, 3]);
            seen.extend((at >= 95).then(|| skies.holds(at, &inside)));
        }
        let is_seen = |at: u64| {
            let stands = if at <= 97 { Skies::NEAR } else { carrier };
            let round = if at <= 100 { Skies::NEAR } else { GALAXY };
            vec![
                (2, Some(stands), true),
                (3, Some(carrier), true),
                (5, Some(round), true),
            ]
        };
        let flies: Vec<_> = (95..=107).map(is_seen).collect();
        assert_eq!(seen, flies);
    }

    /// ★ G-TURN-OVER-AN-EDGE 4, A SHIP AND THE ONE IN IT COME WITH ONE WORD EACH (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16;
    /// written after a control showed that no gate held it; a guard, PREDICTED to pass on the text before). In System 9 the carrier turns, and
    /// the ship 2 turns twice as fast. The ship docks with tick 101, and the carrier flies out into the galaxy with tick 102. The galaxy's
    /// level of tick 102 is lost, so the one of tick 103 is its first word of the carrier. What it relays of the hangar is one hop late, so the
    /// word of tick 102 is the first one there.
    /// - Both turn on evenly in the picture of tick 103. The last words of the carrier in System 9 tell how the carrier turns, and only with
    ///   that the ship's own ones tell how it turns in the hangar.
    #[test]
    fn g_turn_over_an_edge_where_both_come_with_one_word_each() {
        let [far, hangar] = [Skies::FAR, Skies::ship(Skies::CARRIER)].map(Skies::frame_of);
        let mut skies = Skies::default();
        for at in 97..=103 {
            skies.near_says(at, &[]);
            if at != 102 {
                skies.galaxy_says(at, if at == 103 { &[5] } else { &[] });
            }
            let ship = (at <= 100).then(|| Skies::turner(at, far, (2, 2.0)));
            let carrier = (at <= 101).then(|| Skies::ships(at, far, &[5])[0]);
            let (at, rows) = (UniverseTick(at), ship.into_iter().chain(carrier));
            let round = &mut skies.round;
            assert!(round.ingest_relay_level(Skies::FAR, at, rows.collect(), &tuning()));
        }
        let aboard = vec![Skies::turner(102, hangar, (2, 1.0))];
        Skies::relays_the_hangar(&mut skies.round, 102, aboard);
        Skies::has_the_carrier(&mut skies.round, true);
        assert_eq!([2, 5].map(|k| skies.turned(103, k)), [6.0, 3.0]);
    }

    /// ★ G-TURN-OVER-AN-EDGE 5, BEHIND A SILENCE OF EVERYBODY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 16; FOUND by a wide run of
    /// the stories; written before the cure). The carrier turns in System 7. The ship 3 turns as fast, and the ship 2 twice as fast. Both dock
    /// with tick 101, and the carrier's computer says so in that tick alone. Behind tick 102 everybody pauses for 6 ticks. System 7's
    /// computer speaks first, and in its word of tick 109 the carrier stands as in tick 103.
    /// - The ship 3 lies still in the hangar, and the ship 2 stands there as it did in the last tick before the silence. RED on the text
    ///   before, as predicted (the carrier's turn was read off its words on the two sides of the silence, a seventh of what it is. So each
    ///   ship turned in the hangar for one tick by nearly the whole turn of the carrier: 0.857 ticks askew).
    ///
    /// (★ RESTATED before the cure: with a silence of 12 ticks nobody knew any more that the two ships had left System 7, and so nobody told
    /// a turn.)
    ///
    /// **Example.** The orchestrator is out for a second right behind the tick in which a shuttle landed in a carrier that rolls. When the
    /// sky moves again, the shuttle lies in the hangar as it landed. Before, it stood askew there for some pictures.
    #[test]
    fn g_turn_over_an_edge_behind_a_silence_of_everybody() {
        let hangar = Skies::frame_of(Skies::ship(Skies::CARRIER));
        let mut skies = Skies::default();
        Skies::has_the_carrier(&mut skies.near, true);
        for at in (97..=102).chain([109]) {
            // (For 6 ticks nothing moved.)
            let stood = at - if at > 102 { 6 } else { 0 };
            skies.galaxy_says(at, &[]);
            let ships = [(2, 2.0), (3, 1.0), (Skies::CARRIER, 1.0)];
            let ships = ships
                .into_iter()
                .filter(|(k, _)| (at <= 100) | (*k == Skies::CARRIER));
            let rows = ships.map(|ship| {
                let mut row = Skies::turner(stood, sys(), ship);
                row.pose.universe_tick = UniverseTick(at);
                row
            });
            let says = level(UniverseTick(at), None, rows.collect());
            assert_eq!(skies.near.ingest_frame(says, &tuning()), Ingested::Applied);
            skies.spoken.hear(UniverseTick(at), &tuning());
            let aboard = [(2, 1.0), (3, 0.0)].map(|ship| Skies::turner(at, hangar, ship));
            let rows = aboard.into_iter().filter(|_| at == 101);
            if at <= 101 {
                Skies::relays_the_hangar(&mut skies.near, at, rows.collect());
            }
        }
        let turned = [2, 3, Skies::CARRIER].map(|k| skies.turned(109, k));
        assert_eq!(turned, [5.0, 3.0, 3.0]);
    }

    /// ★ G-TWO-COMPUTERS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; FOUND by a wide run of the stories,
    /// and then by reading; written before its run): OF TWO COMPUTERS THAT NAME ONE SHIP THE ONE WHOSE WORD IS NEARER TO THE
    /// PICTURE'S TICK SPEAKS.
    /// - The galaxy's computer hangs at tick 100, and the ship 1 flew into System 7 and stopped there. System 7 says at each
    ///   tick where it stands. PREDICTED on the text before: FAILS (the galaxy's last word goes on, half a metre ahead).
    /// - System 7's window opens with tick 101, and the picture is of tick 100, in which the ship 2 stood in System 9 still.
    ///   PREDICTED: FAILS (System 7's word goes back, and tells no turn).
    /// - The same with the galaxy's window that opens.
    /// - Both words stand one tick off: the first word of System 7 behind the picture, and the last one of System 9 before it.
    ///   System 9 knows how the ship turns.
    /// - System 7's computer hangs, and the galaxy's one word of the ship is two ticks newer.
    ///
    /// **Example.** A ship lands beside a player on the third planet, and in that moment System 7's computer hangs for two
    /// seconds. Its last word has the ship in the sky, on its way down. The ship stands on the ground, where the planet's
    /// computer says it.
    #[test]
    fn g_two_computers_of_two_that_name_one_ship_the_nearer_word_speaks() {
        let mut lands = Skies::default();
        for at in 99..=105 {
            let named = (at <= 100).then_some(1);
            named.iter().for_each(|k| lands.galaxy_says(at, &[*k]));
            let mut rows = Skies::ships(100, sys(), &[1]);
            rows[0].pose.universe_tick = UniverseTick(at);
            rows[0].pose.vel = DVec3::ZERO;
            rows.truncate(usize::from(at > 100));
            let says = level(UniverseTick(at), None, rows);
            assert_eq!(lands.near.ingest_frame(says, &tuning()), Ingested::Applied);
            lands.spoken.hear(UniverseTick(at), &tuning());
        }
        let stands = [(1, Some(Skies::NEAR), 0, false)];
        assert_eq!([101, 103, 105].map(|at| lands.sees(at)), [stands; 3]);

        let mut opens = Skies::default();
        opens.near_says(101, &[2]);
        for at in [99, 100] {
            opens.galaxy_says(at, &[]);
            opens.galaxy_relays(Skies::FAR, at, &[2]);
        }
        assert_eq!(opens.sees(100), [(2, Some(Skies::FAR), 0, true)]);
        assert_eq!(opens.turned(100, 2), 0.0);

        let mut out = Skies::default();
        out.near_says(99, &[2]);
        out.near_says(100, &[2]);
        out.galaxy_says(101, &[2]);
        assert_eq!(out.sees(100), [(2, Some(Skies::NEAR), 0, true)]);
        assert_eq!(out.turned(100, 2), 0.0);

        let mut between = Skies::default();
        between.near_says(102, &[2]);
        for at in [99, 100] {
            between.galaxy_says(at, &[]);
            between.galaxy_relays(Skies::FAR, at, &[2]);
        }
        assert_eq!(between.sees(101), [(2, Some(Skies::NEAR), 100, true)]);
        assert_eq!(between.turned(101, 2), 1.0);

        // ★ The nearer word says how the ship faces, and the other one its turn alone. The ship stood still for one tick on the
        // way, so at tick 102 it faces as at tick 101 (FOUND by a wide run of the stories: everybody paused for a little less
        // than one hold. PREDICTED on the text before: FAILS, 3 ticks in place of 2).
        let mut paused = Skies::default();
        for at in [99, 100] {
            paused.galaxy_says(at, &[]);
            paused.galaxy_relays(Skies::FAR, at, &[2]);
        }
        let mut rows = Skies::ships(101, sys(), &[2]);
        rows[0].pose.universe_tick = UniverseTick(102);
        let says = level(UniverseTick(102), None, rows);
        assert_eq!(paused.near.ingest_frame(says, &tuning()), Ingested::Applied);
        assert_eq!([102, 103].map(|at| paused.turned(at, 2)), [1.0, 2.0]);

        // ★ The word that comes later in the picture's order is the nearer one, and it stands alone: System 7's computer hangs
        // since tick 100, the ship flew out of System 7, and the galaxy said it once, at tick 102. It turns on from there as
        // System 7's words tell (ADDED after a control showed that no gate held it).
        let mut hangs = Skies::default();
        hangs.near_says(99, &[2]);
        hangs.near_says(100, &[2]);
        hangs.galaxy_says(102, &[2]);
        assert_eq!(hangs.sees(103), [(2, Some(GALAXY), 300, true)]);
        assert_eq!(hangs.turned(103, 2), 3.0);
    }

    /// ★ G-NEWEST-WORD (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rules 16 and 17; FOUND by a review): THE NEWEST
    /// WORD ABOUT A SHIP SPEAKS, whoever says it. The ship 2 flew in the galaxy up to tick 100, and then the galaxy's computer
    /// is silent.
    /// - The ship came into System 7 at tick 101 and stopped there. System 7 says at each tick where it stands.
    /// - It came into System 9 so, and the galaxy's levels are lost while what it relays of System 9 comes.
    /// - It stopped in System 7 for three ticks and left it at tick 104. System 7's last word is newer than the galaxy's old one,
    ///   which is of the ship's stay before. RED on the text before: the ship stood 0.4 m on, by the galaxy's word.
    #[test]
    fn g_newest_word_no_word_of_an_older_stay_speaks_for_a_ship() {
        let flew = || {
            let mut skies = Skies::default();
            for at in 99..=100 {
                skies.near_says(at, &[]);
                skies.galaxy_says(at, &[2]);
            }
            skies
        };
        let (mut lands, mut into, mut stops) = (flew(), flew(), flew());
        for at in 101..=108 {
            lands.stands_since(Skies::NEAR, at, 101);
            assert_eq!(lands.sees(at), [(2, Some(Skies::NEAR), 100, false)]);
        }
        for at in 101..=105 {
            into.near_says(at, &[]);
            into.stands_since(Skies::FAR, at, 101);
            assert_eq!(into.sees(at), [(2, Some(Skies::FAR), 100, false)]);
        }
        (101..=103).for_each(|at| stops.stands_since(Skies::NEAR, at, 101));
        for at in 104..=105 {
            stops.near_says(at, &[]);
            assert_eq!(stops.sees(at), [(2, Some(Skies::NEAR), 100, false)]);
        }
    }

    /// ★ G-NEWEST-WORD, THE WORD OF THE PICTURE'S OWN TICK IS NO GUESS (F8-16c, ruling PH83; the step 1 plan's §3.126, rules 16 and 17; found
    /// by a condition of the fold that no gate held; written before the cure). The computer of a player's own ship hangs since tick 102, so the
    /// player's picture stands at that tick. The carrier is in the galaxy then, with the ship 3 in its hangar. With tick 103 it flies into
    /// System 7, and with tick 106 out again. The player's ship is in System 7 now, and the gateway opens its window there with tick 106. The
    /// galaxy relayed the inside of System 7 up to tick 105.
    /// - In the picture of tick 102 the carrier is in the galaxy, and the ship 3 in its hangar. PREDICTED on the text before: FAILS (the carrier
    ///   is in System 7, because System 7's last word of it is the newer one).
    #[test]
    fn g_newest_word_the_word_of_the_pictures_own_tick_is_no_guess() {
        let [own, carrier] = [1, Skies::CARRIER].map(Skies::ship);
        let mut windows = [(); 3].map(|()| WindowIngest::default());
        let [hull, near, round] = &mut windows;
        for at in 98..=106 {
            let t = UniverseTick(at);
            let is_out = at <= 102;
            let stands = hop(own, DVec3::X * 10.0, DVec3::ZERO);
            let beside = hop(Skies::NEAR, DVec3::ZERO, DVec3::ZERO);
            let system = row(Skies::NEAR, sys(), galaxy(), DVec3::ZERO, t);
            let flies = Skies::ships(at, galaxy(), if is_out { &[5] } else { &[] });
            let rows = flies.into_iter().chain([system]).collect();
            let mut heard = vec![round.ingest_frame(level(t, Some(beside), rows), &tuning())];
            if is_out {
                Skies::relays_the_hangar(round, at, Skies::hangar(at, &[3]));
                heard.push(hull.ingest_frame(level(t, None, Vec::new()), &tuning()));
            }
            if at == 106 {
                let rows = Skies::ships(at, sys(), &[1]);
                heard.push(near.ingest_frame(level(t, Some(stands), rows), &tuning()));
            } else if !is_out {
                let rows = Skies::ships(at, sys(), &[1, 5]);
                assert!(round.ingest_relay_level(Skies::NEAR, t, rows, &tuning()));
            }
            assert!(heard.iter().all(|heard| *heard == Ingested::Applied));
        }
        Skies::has_the_carrier(round, true);
        let (t, spoken) = (UniverseTick(102), Spoken::default());
        let relayed = windows[2].inside_of(Skies::NEAR);
        let levels = [None, relayed, None].into_iter().zip(&windows);
        let levels = levels.map(|(relayed, window)| {
            let level = window.level_for(t, relayed, &tuning());
            level.expect("each of them spoke")
        });
        let levels: Vec<_> = levels.collect();
        let picture = compose_in(
            own,
            Skies::frame_of(own),
            t,
            &[own, Skies::NEAR, GALAXY],
            &[0, 1, 2].map(|k| windows[k].roster_of(&levels[k], &tuning())),
            3,
            &windows.each_ref(),
            None,
            nothing_beyond(&spoken),
            &tuning(),
        );
        let stands = [Skies::PARKED, Skies::CARRIER].map(|k| {
            let row = composed_in(&picture.rows, Skies::ship(k));
            row.expect("both are in the picture").parent
        });
        assert_eq!(stands, [Some(carrier), Some(GALAXY)]);
    }

    /// ★ G-WHO-STAYS 3, A WORD FROM AN EARLIER STAY KEEPS NOBODY (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17, F48; FOUND by a wide run of
    /// the stories; written before the cure). System 7's computer names the ship 1 up to tick 97. The ship docks into a carrier that nobody tells of
    /// with tick 98, takes off again with tick 101, and is named again from tick 105 on. A player comes to a place in System 7 whose window did not
    /// hear the level of tick 105, with a last picture that another window made.
    /// - (1) The last picture is of tick 104 and has the ship by the word of tick 97. The ship is in the picture of tick 105 by that word, as those
    ///   have it who were there before.
    /// - (2) It is of tick 105 and has the ship by the word of that tick. The next picture is of tick 105 too, and the ship is not in it: the only
    ///   word that this window has is from before the ship docked. PREDICTED on the text before: FAILS (the ship flies on from tick 97).
    /// - In both the ship is in the picture of tick 106, where System 7's computer says.
    ///
    /// **Example.** A shuttle takes off from a carrier that braked, and in that moment a player steps out of a ship onto a planet. The shuttle is out
    /// for one picture, and the client draws it on from the one before to the one behind. Before, it was tens of metres off in that picture.
    #[test]
    fn g_who_stays_a_word_from_an_earlier_stay_keeps_nobody() {
        let ship = Skies::ship(1);
        let comes_with = |last: u64| {
            let mut places = [(); 2].map(|()| Skies::default());
            for (k, skies) in places.iter_mut().enumerate() {
                skies.goes(ship, Skies::ship(Skies::CARRIER), 98);
                skies.goes(ship, Skies::NEAR, 101);
                for at in 93..=106 {
                    let is_named = !(98..=104).contains(&at);
                    skies.galaxy_says(at, &[]);
                    if (k == 0) | (at != 105) {
                        skies.near_says(at, if is_named { &[1] } else { &[] });
                    }
                }
            }
            let [before, mut now] = places;
            now.before = Some((Skies::NEAR, before.picture(last))).into();
            [105, 106].map(|at| now.stand(at))
        };
        let there = vec![(1, Some(Skies::NEAR))];
        assert_eq!(comes_with(104), [there.clone(), there.clone()], "(1)");
        assert_eq!(comes_with(105), [Vec::new(), there], "(2)");
    }

    /// ★ G-WHO-STAYS 4, A SHIP THAT CUTS THE CORNER OF A STAR SYSTEM WHOSE COMPUTER IS LATE (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17;
    /// written after a control showed that no gate held it; a guard, PREDICTED to pass). The ship 1 flies out of System 7 into System 9 with tick 101,
    /// and out of System 9 into the galaxy with tick 102. What System 9's computer says of tick 101 comes one tick late, together with its word of
    /// tick 102, which names the ship no more. The galaxy's computer names the ship from tick 104 on.
    /// - The ship is in each picture. The one of tick 101 has it by System 7's word of tick 100. In the next one the last word of all is System
    ///   9's of tick 101: that is a later word of another computer, so the picture before had the ship by an older one.
    ///
    /// **Example.** A freighter cuts through a star system in a twentieth of a second. It does not blink.
    #[test]
    fn g_who_stays_a_ship_that_cuts_a_corner_stays() {
        let ship = Skies::ship(1);
        let mut skies = Skies::default();
        skies.goes(ship, Skies::FAR, 101);
        skies.goes(ship, GALAXY, 102);
        let mut seen = Vec::new();
        for at in 93..=107 {
            skies.near_says(at, if at <= 100 { &[1] } else { &[] });
            skies.galaxy_says(at, if at >= 104 { &[1] } else { &[] });
            let comes = match at {
                101 => 0..0,
                102 => 101..103,
                _ => at..at + 1,
            };
            for said in comes {
                skies.galaxy_relays(Skies::FAR, said, if said == 101 { &[1] } else { &[] });
            }
            seen.push((at, skies.stand(at)));
        }
        let is_seen = |at: u64| {
            let round = match at {
                ..=101 => Skies::NEAR,
                102 | 103 => Skies::FAR,
                _ => GALAXY,
            };
            (at, vec![(1, Some(round))])
        };
        assert_eq!(seen, (93..=107).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-NOTE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; FOUND by a review): THE ORCHESTRATOR'S NOTE KEEPS
    /// A SHIP IN THE PICTURE UNTIL ITS NEW COMPUTER NAMES IT. A ship is taken up in one tick, and the first level that names it
    /// is of the next one. RED on the text before in each of the four ways: the ship was out of the picture for some ticks.
    /// - The ship flies out of the galaxy into System 9, whose computer hangs right behind the tick of the take-over.
    /// - It flies out of System 7 while the galaxy's computer hangs. The first word behind the hang does not name it yet.
    /// - It flies out of the galaxy into System 9, and the galaxy's line is two ticks late.
    /// - System 7 lets go of it at tick 101, and the word that gives it to the galaxy is four ticks late.
    /// - ★ ADDED by F8-16c (the step 1 plan's §3.126): it is so fast that it goes from System 7 right into System 9, and the word of that is
    ///   four ticks late.
    ///
    /// Then the ends of it: a ship that ended has no note, so it is out after three ticks; one whose note names the realm
    /// that named it last likewise, and one that went into a realm whose inside nobody shows.
    ///
    /// **Example.** A freighter flies out of System 7. The galaxy's computer takes it up and hangs in that moment. A player in
    /// System 7 sees it fly on for two seconds. Before, it was out of the sky after a sixth of a second.
    #[test]
    fn g_note_a_ship_stays_until_its_new_computer_names_it() {
        let flies = |skies: &Skies, at: u64| {
            let sees = skies.sees(at);
            let went: Vec<i64> = sees.iter().map(|(_, _, went, _)| *went).collect();
            assert_eq!(went, [100 * (at as i64 - 100)], "tick {at}: {sees:?}");
        };
        let named = |is_named: bool| if is_named { &[2][..] } else { &[] };
        let noted = |into: RealmId| {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), into, 101);
            skies
        };
        let mut hangs = noted(Skies::FAR);
        for at in 99..=110 {
            hangs.near_says(at, &[]);
            hangs.galaxy_says(at, named(at <= 100));
            if at <= 102 {
                hangs.galaxy_relays(Skies::FAR, at - 1, &[]);
            }
            flies(&hangs, at);
        }
        let mut behind = noted(GALAXY);
        for at in 99..=107 {
            behind.near_says(at, named(at <= 100));
            if !(101..=104).contains(&at) {
                behind.galaxy_says(at, named(at >= 106));
            }
            flies(&behind, at);
        }
        let mut late = noted(Skies::FAR);
        for at in 96..=107 {
            late.near_says(at, &[]);
            late.galaxy_says(at - 2, named(at - 2 <= 100));
            late.galaxy_relays(Skies::FAR, at - 3, named(at - 3 >= 102));
            flies(&late, at);
        }
        let mut waits = noted(GALAXY);
        for at in 99..=106 {
            waits.near_says(at, named(at <= 100));
            waits.galaxy_says(at, named(at >= 106));
            let by = if at < 106 { Skies::NEAR } else { GALAXY };
            let went = 100 * (at as i64 - 100);
            assert_eq!(waits.sees(at), [(2, Some(by), went, true)], "tick {at}");
        }
        let mut beside = noted(Skies::FAR);
        for at in 99..=107 {
            beside.near_says(at, named(at <= 100));
            beside.galaxy_says(at, &[]);
            beside.galaxy_relays(Skies::FAR, at, named(at >= 106));
            flies(&beside, at);
        }
        let far = RealmId::System(11);
        for ended in [Skies::default(), noted(Skies::NEAR), noted(far)] {
            let mut ended = ended;
            for at in 99..=105 {
                ended.near_says(at, named(at <= 100));
                ended.galaxy_says(at, &[]);
                assert_eq!(ended.sees(at).len(), usize::from(at <= 103), "tick {at}");
            }
        }
    }

    /// ★ G-NOTE-THEN (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide run of the stories; written before the cure): A
    /// PICTURE OF A TICK BEFORE ASKS FOR THE NOTE OF THEN. The computer of the player's own realm hangs behind tick 105, so the picture stands
    /// at that tick while the others go on. The ship 2 flies out of the galaxy into System 9 with tick 101, whose computer never takes it
    /// up, and back into the galaxy with tick 108. In each picture of tick 105 it flies on, five ticks behind its last word. PREDICTED on
    /// the text before: FAILS from the second note on (the ship is out: the note of now says that it is in the galaxy, whose level of tick 105
    /// does not name it).
    ///
    /// The same where nobody hangs: the pictures go on, and the galaxy's computer names the ship again from tick 111 on. The ship is in each
    /// of them. PREDICTED on the text before: FAILS in the pictures of the ticks 108 to 110.
    ///
    /// **Example.** The computer of a player's own hull hangs for a second. Meanwhile a freighter flies into System 7 and turns back. The
    /// player's picture stands still, and the freighter stays in it.
    #[test]
    fn g_note_a_picture_of_a_tick_before_asks_for_the_note_of_then() {
        // (The word of one who left lives for ten ticks: `silent_ttl_ticks`.)
        for (last, until) in [(105, 110), (113, 113)] {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(2), Skies::FAR, 101);
            let mut seen = Vec::new();
            for at in 99..=until {
                if at <= last {
                    skies.near_says(at, &[]);
                }
                let is_named = (at <= 100) | (at >= 111);
                skies.galaxy_says(at, if is_named { &[2] } else { &[] });
                skies.galaxy_relays(Skies::FAR, at, &[]);
                if at == 108 {
                    skies.goes(Skies::ship(2), GALAXY, at);
                }
                seen.push(skies.sees(at.min(last)));
            }
            let mm = |at: u64| 100 * (at.min(last) as i64 - 100);
            let flies = |at: u64| vec![(2, Some(GALAXY), mm(at), true)];
            assert_eq!(seen, (99..=until).map(flies).collect::<Vec<_>>(), "{last}");
        }
    }

    /// ★ G-NOTE-NEW-WINDOW (F8-16c, ruling PH83; the step 1 plan's §3.126, rule 17; FOUND by a wide run of the stories; written before the
    /// cure): WHO CHANGES THE REALM WHILE A SHIP CROSSES KEEPS THE SHIP. The ship 1 flies out of System 9 into System 7 with tick 101. The
    /// player comes into System 7 too, so the gateway's window there is new: its first level is of tick 108, and it does not name the
    /// ship yet.
    /// - The ship flies on by its last word, as it did in the player's old picture, until System 7 names it with tick 109. PREDICTED on the
    ///   text before: FAILS (it is out of the picture of tick 108).
    /// - It went on into System 11 with tick 105. So the new window tells nothing of the time in which it was in System 7, and it is
    ///   out. (A guard.)
    /// - ★ A window that opens later has it from its first level on. (RESTATED: gate 13 of rule C-6 asked for the opposite, FOUND at the
    ///   build of this one. Who is in a realm its own computer says, and the note says that the thing is there.) The ship 2 flies out of
    ///   System 7 into the galaxy with tick 101. The galaxy's computer started again, and the window there opens with tick 106. The ship
    ///   flies on by its last word from then on, and the galaxy names it with tick 109.
    ///
    /// **Example.** A player steps out of a hull onto the third planet while a ship flies into the star system, whose computer hangs in that
    /// moment. The ship stays in the sky. Before, it was out for the tick in which the star system spoke again.
    #[test]
    fn g_note_a_window_that_is_new_keeps_who_came_in_just_before() {
        let comes = |goes_on: bool| {
            let mut skies = Skies::default();
            skies.goes(Skies::ship(1), Skies::NEAR, 101);
            if goes_on {
                skies.goes(Skies::ship(1), RealmId::System(11), 105);
            }
            let mut seen = Vec::new();
            for at in 99..=109 {
                skies.galaxy_says(at, &[]);
                skies.galaxy_relays(Skies::FAR, at, if at <= 100 { &[1] } else { &[] });
                if at >= 108 {
                    let is_named = !goes_on & (at == 109);
                    skies.near_says(at, if is_named { &[1] } else { &[] });
                    seen.push(skies.sees(at));
                }
            }
            seen
        };
        let flies = |k: u64, by: RealmId, at: i64| vec![(k, Some(by), 100 * (at - 100), true)];
        assert_eq!(comes(true), [vec![], vec![]]);
        let stays = [flies(1, Skies::FAR, 108), flies(1, Skies::NEAR, 109)];
        assert_eq!(comes(false), stays);
        let mut skies = Skies::default();
        skies.goes(Skies::ship(2), GALAXY, 101);
        let mut seen = Vec::new();
        for at in 99..=110 {
            skies.near_says(at, if at <= 100 { &[2] } else { &[] });
            if at >= 106 {
                skies.galaxy_says(at, if at >= 109 { &[2] } else { &[] });
                seen.push(skies.sees(at));
            }
        }
        let by = |at: i64| if at <= 108 { Skies::NEAR } else { GALAXY };
        let is_seen = |at: i64| flies(2, by(at), at);
        assert_eq!(seen, (106..=110).map(is_seen).collect::<Vec<_>>());
    }

    /// ★ G-QUIET-INSIDE (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 17; FOUND by a review): AN INSIDE IN WHICH
    /// NOTHING MOVES IS QUIET AND NOT LATE. Its computer says it again at its beat alone (F8-13). The ship 2 ends in System 7
    /// at tick 101, and System 9's last word is of tick 97.
    /// - A ship is parked in System 9, or nobody is there: the ship that ended is out after three ticks. RED on the text before:
    ///   it flew on for up to a beat.
    /// - ★ A ship flies in System 9, so its computer would say each tick, and it is late. That says nothing of the ship 2, and no note does:
    ///   it is out after three ticks too (RESTATED by F8-16c, F30: "the ship 2 can be there". PREDICTED on the text before: FAILS, it flies on).
    #[test]
    fn g_quiet_inside_a_ship_that_ended_does_not_wait_for_a_beat() {
        let out_at = |inside: Vec<RealmSnap>| {
            let mut skies = Skies::default();
            for at in 95..=108 {
                skies.near_says(at, if at <= 100 { &[2] } else { &[] });
                skies.galaxy_says(at, &[]);
                if at == 98 {
                    let (tick, rows) = (UniverseTick(97), inside.clone());
                    let far = Skies::FAR;
                    let relays = skies.round.ingest_relay_level(far, tick, rows, &tuning());
                    assert!(relays);
                }
            }
            let is_there = |at: &u64| skies.sees(*at).iter().any(|(k, ..)| *k == 2);
            (101..=108).find(|at| !is_there(at))
        };
        let flies = Skies::ships(97, Skies::frame_of(Skies::FAR), &[1]);
        let mut parks = flies.clone();
        parks[0].pose.vel = DVec3::ZERO;
        assert_eq!([Vec::new(), parks, flies].map(out_at), [Some(104); 3]);
    }

    /// ★ G-CLOCK-STANDS (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rules 16 and 17; FOUND by a review): A SILENCE IN
    /// WHICH THE CLOCK STANDS IS A SILENCE TOO. The orchestrator's program hangs. The clock is its word, so it stands at tick
    /// 100 for everybody, and each realm pauses. Then the clock goes on. System 7 speaks from tick 101 on, and the galaxy's
    /// computer still waits for the heads of its ships. The ship 1 is in System 9 and the ship 2 leaves System 7: the last
    /// word of both is of tick 100, and they stand meanwhile where they stood.
    /// - The gateway counted more than one hold of its own ticks: both stand. RED on the text before: they flew on, and they
    ///   jumped back with the next word.
    /// - One hold alone is no silence: the computers are late, and both fly on.
    #[test]
    fn g_clock_stands_a_silence_in_which_no_tick_passes_is_one_too() {
        let hold = tuning().hold_ttl_ticks;
        let sees = |silent: u64| {
            let mut skies = Skies::default();
            for at in 99..=102 {
                let is_behind = at > 100;
                skies.spoken.is_now(at + if is_behind { silent } else { 0 });
                skies.near_says(at, if is_behind { &[] } else { &[2] });
                skies.galaxy_says(at, &[]);
            }
            skies.galaxy_relays(Skies::FAR, 100, &[1]);
            skies.sees(102)
        };
        let both = |went: i64, moves: bool| {
            let one = |k: u64, parent: RealmId| (k, Some(parent), went, moves);
            [one(1, Skies::FAR), one(2, Skies::NEAR)]
        };
        assert_eq!(sees(hold + 1), both(0, false));
        assert_eq!(sees(hold), both(200, true));
    }

    /// ★ G-STANDS-OFF (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 16; written before its run), the table of a
    /// computer that is late, silent or ahead, beside the player's own realm. A silent one is a part of the picture for ten
    /// levels of the own realm (a hold is five ticks here):
    /// - the levels of the own realm count and never its silence, where others spoke meanwhile;
    /// - where nobody spoke for longer than one hold, it is none;
    /// - ★ A NEW WINDOW MAKES NO WORD YOUNGER: the ticks before the first level of the own realm's window count (FOUND by the
    ///   wide run of the stories; PREDICTED on the text before: FAILS, a word from 34 ticks before was a part);
    /// - one that is ahead goes back for one hold at most.
    #[test]
    fn g_stands_off_how_long_a_silent_computer_is_a_part_of_the_picture() {
        let says = |ticks: &[u64]| {
            let mut window = WindowIngest::default();
            for at in ticks {
                let level = level(UniverseTick(*at), None, Vec::new());
                assert_eq!(window.ingest_frame(level, &tuning()), Ingested::Applied);
            }
            window
        };
        let heard = |ticks: &[u64]| {
            let mut spoken = Spoken::default();
            ticks
                .iter()
                .for_each(|at| spoken.hear(UniverseTick(*at), &tuning()));
            spoken
        };
        let (own, all): (Vec<u64>, Vec<u64>) = ((85..=100).collect(), (80..=125).collect());
        let off = |own: &[u64], other: &[u64], spoken: &[u64]| {
            says(other).stands_off(&says(own), &heard(spoken), &tuning())
        };
        let last = [100, 97, 90, 89].map(|last| off(&own, &[last], &all));
        assert_eq!(last, [Some(0), Some(3), Some(10), None]);
        // The own realm hung for 29 ticks, alone, or everybody was silent.
        let hung: Vec<u64> = (85..=90).chain(120..=125).collect();
        assert_eq!(off(&hung, &[88], &all), Some(37));
        assert_eq!(off(&hung, &[88], &hung), None);
        // Its window is three ticks old.
        let opened = [120, 121, 122];
        assert_eq!(
            [88, 115].map(|last| off(&opened, &[last], &all)),
            [None, Some(7)]
        );
        let ahead = [103, 105, 106].map(|first| off(&own, &[first], &all));
        assert_eq!(ahead, [Some(3), Some(5), None]);
        assert_eq!([off(&own, &[], &all), off(&[], &[100], &all)], [None; 2]);
    }

    /// ★ G-STANDS-OFF 2, A NEW WINDOW MAKES NO WORD OLDER EITHER (F8-17b, ruling PH86; the step 1 plan's §3.128; [`View::silent_ticks`]; FOUND by a random story with the dev cluster's numbers;
    /// written before the cure). The orchestrator is out for a moment, and each computer pauses. The galaxy's last word is of tick 88. Nobody speaks for five ticks (one hold, so the picture
    /// does not stand), and with tick 94 the first computers go on, the planet's one with them. The galaxy's one still waits. With tick 98 a player steps into a hull from which nobody looked
    /// before, so its window opens in that tick.
    /// 1. From the planet the galaxy is a part of the picture up to tick 103: ten of the planet's levels behind that word. From the hull too, because the hull cannot have spoken in the ticks in
    ///    which nobody spoke. PREDICTED on the text before: FAILS, from the hull it is none from tick 99 on.
    /// 2. Where somebody spoke in each of these ticks, the hull can have spoken too: the galaxy is a part up to tick 98, as before (rule 16; a guard).
    ///
    /// **Example.** The orchestrator is out for a moment, and the galaxy's computer is the last one that goes on. A player on the third planet steps into a freighter in that moment. The stars
    /// stay in the sky. Before, each of them went out for some ticks, until the galaxy's computer spoke.
    #[test]
    fn g_stands_off_2_a_new_window_makes_no_word_older_than_it_is() {
        let says = |ticks: &[u64]| {
            let mut window = WindowIngest::default();
            for at in ticks {
                let level = level(UniverseTick(*at), None, Vec::new());
                assert_eq!(window.ingest_frame(level, &tuning()), Ingested::Applied);
            }
            window
        };
        let read = |own_from: u64, silent: std::ops::Range<u64>| -> Vec<u64> {
            let off = |now: u64| {
                let spoke = |at: &u64| !silent.contains(at);
                let mut spoken = Spoken::default();
                for at in (80..=now).filter(spoke) {
                    spoken.hear(UniverseTick(at), &tuning());
                }
                let own: Vec<u64> = (own_from..=now).filter(spoke).collect();
                let off = says(&[88]).stands_off(&says(&own), &spoken, &tuning());
                off.unwrap_or_default()
            };
            (98..=104).map(off).collect()
        };
        let part_up_to_103 = vec![10, 11, 12, 13, 14, 15, 0];
        assert_eq!(read(80, 89..94), part_up_to_103, "from the planet");
        assert_eq!(read(98, 89..94), part_up_to_103, "from the hull");
        assert_eq!(read(98, 0..0), vec![10, 0, 0, 0, 0, 0, 0], "somebody spoke");
    }

    /// ★ G-STANDS-OFF 3, AND NOBODY IS OUT FOR LONGER THAN THEY ARE (the same find; rule 17; [`Folding::passed_since`]). The ship 2 leaves System 7 with tick 101, and the computer that has it
    /// next is late, so its last word goes on for three ticks in which System 7 speaks. Nobody speaks from tick 102 to tick 106, and with tick 107 the computers go on. A player's window on
    /// System 7 opens in that tick, and the player had the ship in the picture before. The ship is there at the ticks 107 and 108, as for a player whose window is older, and out with tick 109.
    /// PREDICTED on the text before: FAILS, with the new window the ship is out at once.
    ///
    /// **Example.** Behind a moment's pause a player steps out of a freighter. A ship that flew over the edge right before that pause is in the sky until its new computer names it.
    #[test]
    fn g_stands_off_3_a_new_window_lets_nobody_go_sooner() {
        let seen_with = |opens: u64| {
            let mut skies = Skies::default();
            let mut seen = Vec::new();
            for at in (96..=101).chain(107..=110) {
                let ships: &[u64] = if at < 101 { &[2] } else { &[] };
                if at >= opens {
                    skies.near_says(at, ships);
                }
                skies.galaxy_says(at, &[]);
                if at <= 101 {
                    skies.galaxy_relays(Skies::NEAR, at, ships);
                }
                seen.extend((at >= 107).then(|| skies.stand(at)));
            }
            seen
        };
        let there = vec![(2, Some(Skies::NEAR))];
        let seen = vec![there.clone(), there, vec![], vec![]];
        assert_eq!([seen_with(96), seen_with(107)], [seen.clone(), seen]);
    }

    /// ★ G-TURNS-NOW (F8-16a, ruling PH83; the step 1 plan's §3.124 item 3b, rule 12), the table of the waits of a player
    /// who changes from System 7 into a hull: at once where the hull's picture is whole, the player's row is in it and
    /// System 7's picture came to its tick; else each wait has its own end, counted in levels of the hull.
    #[test]
    fn g_turns_now_each_wait_for_the_next_realm_has_its_end() {
        let (near, hull, moon) = (RealmId::System(7), RealmId::Station(1), RealmId::Planet(31));
        let tuning = tuning();
        let (hold, overlap) = (tuning.hold_ttl_ticks, tuning.overlap_ticks);
        let comes = |newest: u64, from: Option<u64>| Coming {
            newest: Some(UniverseTick(newest)),
            from: from.map(UniverseTick),
        };
        let shows = |last: Option<u64>| ShadowScene {
            origin: Some(near),
            last_t: last.map(UniverseTick),
            ..ShadowScene::default()
        };
        let silent = Coming::default();
        // A login has no picture, so it waits for nothing, also where the realm's computer says nothing.
        let login = ShadowScene::default().turns_now(hull, silent, &tuning);
        assert_eq!(login, Turn::Comes);
        // System 7's picture is at the tick or past it; and a System 7 that never said a level has none.
        for last in [Some(100), Some(103), None] {
            let turn = shows(last).turns_now(hull, comes(103, Some(100)), &tuning);
            assert_eq!(turn, Turn::Comes, "{last:?}");
        }
        // System 7's computer stopped one tick before it: the hull waits for some levels, and then it is forced.
        let mut scene = shows(Some(99));
        for newest in 100..=100 + overlap {
            let turn = scene.turns_now(hull, comes(newest, Some(100)), &tuning);
            assert_eq!(turn, Turn::Waits, "level {newest}");
        }
        let turn = scene.turns_now(hull, comes(101 + overlap, Some(100)), &tuning);
        assert_eq!((turn, scene.swap_waits), (Turn::IsForced, None));
        // The player left System 7 for good, so its picture stands and comes no farther: nothing waits for it. The hull's
        // picture is another one, and it does not stand.
        let mut scene = ShadowScene {
            is_left: true,
            ..shows(Some(99))
        };
        let turn = scene.turns_now(hull, comes(100, Some(100)), &tuning);
        assert_eq!(turn, Turn::Comes);
        let frame = FrameRef::StationLocal { station_seed: 1 };
        let _ = scene.turn(frame, &[hull], None);
        assert_eq!((scene.origin, scene.is_left), (Some(hull), false));
        // A part of the hull's picture is missing, or the player's row: one hold of levels. A level that is read again is no
        // level more, and the wait for another realm is another one.
        let mut scene = shows(Some(99));
        for to in [hull, moon] {
            for newest in 100..100 + hold {
                for _ in 0..3 {
                    let turn = scene.turns_now(to, comes(newest, None), &tuning);
                    assert_eq!(turn, Turn::Waits, "{to:?}, level {newest}");
                }
            }
        }
        let turn = scene.turns_now(moon, comes(100 + hold, None), &tuning);
        assert_eq!((turn, scene.swap_waits), (Turn::IsForced, None));
        // The hull's computer says nothing: only a picture takes the place of a picture.
        let mut scene = shows(Some(99));
        for pass in 0..10 * hold {
            let turn = scene.turns_now(hull, silent, &tuning);
            assert_eq!(turn, Turn::Waits, "pass {pass}");
        }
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
        let report = scene.advance_with(
            RealmId::System(7),
            &authors,
            Some(Arc::new(fold)),
            &tuning,
            &[RealmId::Universe],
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
            let report = scene.advance_with(
                landing,
                &[landing],
                Some(Arc::new(planet_fold(t))),
                &tuning,
                &[RealmId::System(7), GALAXY],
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
        let whole = Composed {
            fresh_levels: 3,
            ..planet_fold(t)
        };
        let report = scene.advance_with(
            landing,
            &[landing, RealmId::System(7), GALAXY],
            Some(Arc::new(whole)),
            &tuning,
            &[],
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
            let report = scene.advance_with(
                RealmId::System(7),
                &[RealmId::System(7)],
                Some(Arc::new(fold)),
                &tuning,
                &[GALAXY],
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
        let report = scene.advance_with(
            landing,
            &[landing],
            Some(Arc::new(planet_fold(t))),
            &tuning,
            &[],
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
        let report = scene.advance_with(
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
            &[],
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
            let report = scene.advance_with(
                landing,
                &landing_authors,
                Some(Arc::new(partial(t))),
                &tuning,
                &[],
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
        let report = scene.advance_with(
            landing,
            &landing_authors,
            Some(Arc::new(whole)),
            &tuning,
            &[],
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
        // never covers the lineage is — the swap is bounded, never withheld for ever. (The picture shows the galaxy too by
        // now: what it does not show is not waited for, F8-16a.)
        let base = t.0 + 1;
        let round = [landing, RealmId::System(7), GALAXY];
        let whole = folded(UniverseTick(base), 3, vec![]);
        let _ = scene.advance(landing, &round, Some(whole), &tuning);
        let mut forced = None;
        for i in 1..=(tuning.hold_ttl_ticks + 1) {
            let t = UniverseTick(base + i);
            let own = level(t, None, Vec::new());
            let two = [RealmId::System(7), GALAXY];
            let fold = compose(RealmId::System(7), sys(), t, &two, &[&own], 1, &[]);
            let report =
                scene.advance_with(RealmId::System(7), &two, Some(Arc::new(fold)), &tuning, &[]);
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
        let report = fresh.advance_with(landing, &landing_authors, None, &tuning, &[]);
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
        let row = |child: RealmId, confirmed: bool| CatalogRow {
            window: WindowId(1),
            child,
            author: GALAXY,
            confirmed,
        };
        // One hop covered (the planet's own window): the next window up is Child(Planet 7),
        // authored by System 7.
        let up = RealmId::Planet(7);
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
            !hop_pending(&lineage, 1, &Catalog::of(&[row(RealmId::System(7), false)])),
            "the hop above the next one is not this hop"
        );
        // Two hops covered (planet + system): the next window up is Child(System 7) on the galaxy.
        let top = RealmId::System(7);
        assert!(hop_pending(&lineage, 2, &Catalog::of(&[row(top, false)])));
        // Zero hops: the origin's own window is what is missing — never a hop wait.
        assert!(!hop_pending(&lineage, 0, &Catalog::of(&[row(up, false)])));
        // The chain covers the lineage (or is longer): never pending.
        assert!(!hop_pending(&lineage, 3, &Catalog::of(&[row(top, false)])));
        assert!(!hop_pending(&lineage, 4, &Catalog::of(&[row(top, false)])));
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
    /// long as a look lives at most; then it goes on with what is heard. After one hold and no tick more it goes on at once.
    /// PREDICTED on the text before: FAILS at the first picture after the silence (in System 7
    /// the planet was moved on by the silence; in the galaxy all three were gone). (★ RESTATED by F8-16a: no old part stays
    /// beside a picture that goes on.)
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
                // (The hull's level is read again in each pass until its next one comes, and it is one level.)
                for _ in 0..3 {
                    assert_eq!(drifter.sees(chain, at, 1), as_it_was, "tick {at}");
                }
            }
            let (at, mut alone) = (first + wait, drifter.clone());
            let whole = (false, vec![], Drifter::planet_m(at));
            assert_eq!(drifter.sees(chain, at, chain.len()), whole);
            let hull_alone = (false, Drifter::ALL.to_vec(), None);
            assert_eq!(alone.sees(chain, at, 1), hull_alone);
        }
        let at = 100 + hold;
        let goes_on = (false, Drifter::ALL.to_vec(), None);
        assert_eq!(Drifter::new().sees(&Drifter::OUTSIDE, at, 1), goes_on);
    }

    /// ★ G-STILL, A SECOND OUTAGE HAS A WHOLE WAIT OF ITS OWN (F8-17b, ruling PH86; the step 1 plan's §3.128; an outside reader found that one random story alone held it; written before
    /// its run): behind each of two outages the hull's computer speaks first, and the old picture stands until the others speak too, for as long as a look lives at most. PREDICTED: PASSES;
    /// where the wait of the first outage counts on, it FAILS in the second picture of the second one: the planet and both star systems are out.
    ///
    /// **Example.** The orchestrator is out for three seconds, and a minute later for three seconds again. The pilot has the whole sky all the time.
    #[test]
    fn g_still_a_second_outage_has_a_whole_wait_of_its_own() {
        let (hold, wait) = (tuning().hold_ttl_ticks, tuning().look_ttl_ticks);
        let mut drifter = Drifter::new();
        let mut last = 100;
        for outage in 1..=2 {
            let first = last + hold + 1;
            let back = first + wait - 1;
            let as_it_was = (true, vec![], Drifter::planet_m(last));
            for at in first..back {
                let sees = drifter.sees(&Drifter::INSIDE, at, 1);
                assert_eq!(sees, as_it_was, "outage {outage}, tick {at}");
            }
            let whole = (false, vec![], Drifter::planet_m(back));
            assert_eq!(drifter.sees(&Drifter::INSIDE, back, 3), whole);
            last = back;
        }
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
            let report = scene.advance_with(to, &[to], alone, &tuning, &[carrier, planet]);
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

    /// A chain change under the same origin BEFORE ANY FOLD (the login's chain grows as hops
    /// confirm, ahead of the first common tick): nothing composed means nothing to hold — the
    /// epoch still bumps (the coverage gate's last uncovered arm, 2026-09-05).
    #[test]
    fn a_chain_change_before_the_first_fold_holds_nothing_and_still_bumps_the_epoch() {
        let tuning = tuning();
        let mut scene = ShadowScene::default();
        let first = scene.advance_with(
            RealmId::System(7),
            &[RealmId::System(7)],
            None,
            &tuning,
            &[],
        );
        assert!(first.epoch_bumped & scene.fold.is_none());
        let grown = scene.advance_with(
            RealmId::System(7),
            &[RealmId::System(7), GALAXY],
            None,
            &tuning,
            &[],
        );
        assert!(grown.epoch_bumped, "the chain's shape changed");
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
            views: &views(ingests),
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
        // ★ A picture is its newest fold and nothing beside it (F8-16a; it held the rows of the galaxy, which left the chain):
        // the next one shows the leaf alone, with nobody in it.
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
        let (realm, alone, fold2) = (RealmId::System(7), &authors[..1], Some(Arc::new(fold2)));
        let _ = scene.advance_with(realm, alone, fold2, &tuning, &[GALAXY]);
        let rows = scene_level_rows(realm, sys(), UniverseTick(101), alone, &[&ingest], &scene);
        let told = rows.iter().map(|r| (r.realm, r.pose.universe_tick));
        let told: Vec<(RealmId, UniverseTick)> = told.collect();
        assert_eq!(told, [(realm, UniverseTick(101))]);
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
        // is its picture. ★ The level of 99 stays beside it (F8-16a): the turn of a thing is read off the two.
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
            [Some(99), Some(100), Some(100), Some(106)],
            "the picture of each tick at (99, 101, 105, 106): the ring keeps what a fold can ask for"
        );
        // ★ CORRECTED by F8-16a (rule 16): a level older than a look may be stays too, for as long as a fold can ask for it.
        // (Before, the level of tick 100 went here, one tick past a look's life behind the newest.)
        assert!(ingest.ingest_relay_level(child, UniverseTick(108), Vec::new(), &t));
        assert_eq!(
            [105, 106].map(|tick| stamp(&ingest, tick)),
            [Some(100), Some(106)],
            "a silence takes nothing from the ring"
        );
        // What has a bound is their number: the frames of the author are lost from tick 100 on, and the reliable lane goes
        // on. The ring holds one level for each tick of a look's life, and one more.
        let mut bare = WindowIngest::default();
        let _ = bare.ingest_frame(level(T, None, Vec::new()), &t);
        for at in 100..=130 {
            assert!(bare.ingest_relay_level(child, UniverseTick(at), Vec::new(), &t));
        }
        assert_eq!(bare.insides[&child].ticks().count(), 8);
        assert_eq!(stamp(&bare, 100), Some(123));
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::new(),
            "the newest level (empty rows) is the roster now"
        );
    }
}
