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

use vd_core::Fence;
use vd_core::frame::{FrameError, FramePlacement, transfer_frame};
use vd_core::ids::UniverseTick;
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, RealmId, StampedPose};
use vd_wire::channels::{RealmSnap, SceneRow};
use vd_wire::session_flow::{BodyStmt, HopRow, WindowId, WindowScope};

/// The ONE config home for every derived bound the composer uses (§2.6.7: "One `WindowTuning`
/// struct holds every derived bound — no magic numbers"). Both bounds are the owner-law 3(a)
/// derivation — at least two cadence beats plus one tick, never a free literal — off the SAME
/// keep-alive beat the gateway already re-asserts windows on (`window_keepalive_cadence`), so the
/// subscriber, the holder's TTL and the composer's retention all breathe on one rhythm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WindowTuning {
    /// How many ticks behind its newest stamp a window's level ring retains (ring K = two
    /// beats + one): wide enough that one whole lost keep-alive of cross-shard arrival skew
    /// still leaves a common tick to fold at.
    pub ring_span_ticks: u64,
    /// How long a held stratum may hold before the dead-hop exit removes it (§2.6.4): the same
    /// 2-beats-+-1 confirmation window after which the shard side would have TTL-expired the fan.
    pub hold_ttl_ticks: u64,
    /// THE ROSTER-LOSS CONFIRMATION WINDOW (§2.8's departure mirror): how long a SELF-LOOK — or a
    /// relayed interior level — may sit un-re-asserted before it is pruned and the parent's
    /// ever-present marker resumes. Same 2-beats-+-1 law, off the same beat, and sound because the
    /// keep-alive re-assert is what makes a statement arrive again: a shard re-served its whole
    /// body/relay set on every keep-alive `WindowOpen` (`vd_sim` `on_window_open`), so a statement
    /// missing for two whole beats means the realm behind it stopped speaking — it tore down, or
    /// its relay holder TTL-expired.
    ///
    /// MARKERS ARE DELIBERATELY EXEMPT. A marker is the presence gate's FLOOR ("never zero"): it
    /// is the parent's own datum about a sleeping child, and expiring it would blank a star rather
    /// than shrink a system to a dot.
    pub look_ttl_ticks: u64,
    /// The universe tick rate — seconds per tick for the closed-form advance of a HELD row
    /// (2026-09-05): time is seconds, the rate is a knob passed in, never a global constant.
    pub tick_hz: u32,
}

impl WindowTuning {
    /// Derive every bound from the one keep-alive beat (ticks). `beat` is already itself derived
    /// (`session_recheck_interval`, else tick-rate/2) — this only applies the 2-beats-+-1 law.
    #[must_use]
    pub fn derive(beat_ticks: u64, tick_hz: u32) -> WindowTuning {
        let two_beats_one = 2 * beat_ticks + 1;
        WindowTuning {
            ring_span_ticks: two_beats_one,
            hold_ttl_ticks: two_beats_one,
            look_ttl_ticks: two_beats_one,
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
    /// The author's FULL direct-child roster at `at`, in the author's own frame.
    pub rows: Vec<RealmSnap>,
}

/// Fold the static roster into a level's rows. A realm the level already states WINS: a live row from
/// the per-tick lane must never be shadowed by a stale static one. ★ A static row of a realm the
/// shipped membership no longer names is NOT folded (2026-09-04, the eighth flight): the roster is
/// send-on-change and lags the verdict by a beat, so a child that just left the range kept riding
/// every level with its old stamp, and the composer refused it for its instant ~12 times a second.
/// With no verdict shipped yet, every static row folds as before.
///
/// ★ A STATIC PLACEMENT IS TIME-INVARIANT (2026-09-04, the ninth flight, pinned by
/// `a_static_row_composes_through_a_hop_at_a_later_tick`): the row is re-stamped at the LEVEL's
/// tick. It used to keep the tick its roster was sent at, and a hop at any later tick refused it
/// for its instant — so from inside a hull, a parent's static children (the star, a station) were
/// composed only on the roster's own tick and the star was a point with no body over it.
fn merge_static(
    rows: &mut Vec<RealmSnap>,
    statics: &[RealmSnap],
    members: &BTreeSet<RealmId>,
    at: UniverseTick,
) {
    for s in statics {
        let named = members.is_empty() | members.contains(&s.realm);
        if named && !rows.iter().any(|r| r.realm == s.realm) {
            rows.push(RealmSnap {
                pose: StampedPose {
                    universe_tick: at,
                    ..s.pose
                },
                ..*s
            });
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
/// held is added, and the hop is taken from whichever statement carries it.
fn merge_into(held: &mut WindowLevel, level: WindowLevel) {
    if level.hop.is_some() {
        held.hop = level.hop;
    }
    for row in level.rows {
        match held.rows.iter_mut().find(|r| r.realm == row.realm) {
            Some(slot) => *slot = row,
            None => held.rows.push(row),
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
    /// The ticks whose parts are still arriving (minor 35), by stamp — held apart from the ring,
    /// so nothing composes a tick that is missing a part. Retained on the ring's own span; a tick
    /// that never becomes whole is dropped by [`WindowIngest::expire_parts`].
    assembling: BTreeMap<UniverseTick, Assembly>,
    /// Latest `SelfLook` per subject (newest `authored_at` wins; only ever self-shipped — the
    /// Slice-A admission already refused everything else).
    look_of: BTreeMap<RealmId, (UniverseTick, Vec<u8>)>,
    /// Latest `Marker` per direct child (same newest-wins).
    marker_of: BTreeMap<RealmId, (UniverseTick, Vec<u8>)>,
    /// ★ Latest `Charter` per direct child (ruling B140; same newest-wins): the charter the PARENT states about a child,
    /// spliced into the child's own look when a row is composed ([`composed_look`]). Never pruned, as a marker: a static
    /// fact of the child, re-served on every keep-alive.
    charter_of: BTreeMap<RealmId, (UniverseTick, Vec<u8>)>,
    /// The parent's SL7 membership verdict, ids only (gates BODIES/interiors in the client cut —
    /// stored now, read by Slice C1; the composed placement rows are deliberately NOT filtered
    /// by it: markers/placements always ship the full roster, §2.2).
    members: BTreeSet<RealmId>,
    /// The Q2 relay's per-child holdings on the PARENT's window (mesh minor 17; owner-approved
    /// 2026-08-16 — owner_decisions_2026-08-15.md addendum + window_lane.md §5 RULINGS): a
    /// per-child RING of relayed interior LEVELS at the existing span (look_horizon.md §3.5 C4 —
    /// the child's own authored rows in its OWN frame; the newest is also the attested roster its
    /// relayed markers are vouched against), ascending by stamp. The ring is what lets the fold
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
    /// forwards stop falls back to its parent's marker together with its picture.
    interior_admitted: BTreeMap<RealmId, (UniverseTick, ())>,
    /// THE STATIC ROSTER (slice S10) — the author's direct children that DO NOT MOVE, stated ONCE on
    /// the reliable lane instead of riding every tick's frame (285 MB/s per subscriber at the target
    /// census, for bytes that never change).
    ///
    /// ★ IT IS MERGED BACK INTO EVERY LEVEL AT INGEST, on purpose. Everything downstream — the compose
    /// fold, the marker admission's roster vouch, the confirmed gate — reads a level's `rows` and
    /// expects the FULL roster there. Teaching each of them about a second source would be three
    /// chances to get it wrong; re-uniting the two here means the saving is on the WIRE, where the
    /// problem was, and nothing downstream can tell the difference.
    ///
    /// ⚠ The ring therefore still holds one merged copy per retained tick. That is MEMORY, not
    /// bandwidth, and it is a separate owed item — see D-FO-7.
    static_rows: Vec<RealmSnap>,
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
    fn store_whole(&mut self, mut level: WindowLevel, tuning: &WindowTuning) {
        // S10: re-unite the two lanes. A realm the frame already states WINS — a mover's live row must
        // never be shadowed by a stale static one, which is the only way the two sets can overlap.
        merge_static(&mut level.rows, &self.static_rows, &self.members, level.at);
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

    /// Ingest the author's STATIC roster (slice S10) — stated once on the reliable lane. Stored for
    /// every level still to come, and merged into the levels already retained, so a roster that arrives
    /// after a frame is not invisible until the next one.
    /// THE DIGEST OF THE ROSTER THIS SUBSCRIBER HOLDS (S11), or `None` while it holds none.
    ///
    /// Stated back to the shard on every `WindowOpen`, so the shard compares a counter instead of
    /// guessing what was lost. **Folded by the SAME function the shard folds with**
    /// ([`vd_sim::stub::relay::statement_digest`]) over the SAME bytes — two spellings of one digest
    /// would make every keep-alive re-send the whole roster, which is the exact cost this removes.
    #[must_use]
    pub fn static_digest(&self) -> Option<u64> {
        if self.static_rows.is_empty() {
            return None; // nothing held is not the same as a digest over nothing
        }
        let encoded = postcard::to_allocvec(&self.static_rows).ok()?;
        Some(vd_sim::stub::relay::statement_digest(&encoded))
    }

    pub fn ingest_static_rows(&mut self, rows: Vec<RealmSnap>) {
        self.static_rows = rows;
        for level in &mut self.levels {
            let at = level.at;
            merge_static(&mut level.rows, &self.static_rows, &self.members, at);
        }
    }

    /// Ingest one attested `WindowBody`. Newest `authored_at` wins; an older statement is
    /// refused (returned `false` so the caller counts `window_body_stale`).
    pub fn ingest_body(
        &mut self,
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
            BodyStmt::SelfLook { bag } | BodyStmt::Charter { bag } => bag.clone(),
            BodyStmt::Marker { luma } => luma.clone(),
        };
        slot.insert(subject, (authored_at, bag));
        true
    }

    /// THE ROSTER-DRIVEN LOOK PRUNE (`docs/design/window_lane.md` §2.8's departure mirror, Slice D)
    /// — the handover run backwards. A realm that tore down stops stating its own look: the child
    /// stops relaying, the parent's holder TTL-expires it, and nothing re-serves it on the next
    /// keep-alive re-assert. Two whole beats later (+1 tick) its stored look is dropped here, the
    /// presence gate falls through to its parent's ever-present marker, and the system it drew
    /// shrinks to a dot. Relayed interior LEVELS age out on the same window for the same reason
    /// (a child ring whose NEWEST stamp lapsed is dropped whole).
    ///
    /// THE PRUNE CLOCK IS THE RING'S OWN HEAD (look_horizon.md §3.5 C6): staleness is measured
    /// against the newest stamp this window's level ring holds — the same head the ring trims on —
    /// never against the gateway's own clock, so a gateway a few ticks adrift can never evict a
    /// stamp the ring itself would still retain. A window with no level yet prunes nothing
    /// (nothing has been stated, so nothing can be stale).
    ///
    /// This is what keeps THE DRAW LAW honest across a round trip: without it, a realm's last look
    /// would sit in this store forever and the NEXT approach would draw the realm before its shard
    /// was running again — a body with no author, and a vacuous wake handover.
    ///
    /// Markers are never pruned (the floor — see [`WindowTuning::look_ttl_ticks`]). Returns
    /// `(looks pruned, relayed levels pruned)` for the two counters.
    pub fn prune_stale(&mut self, tuning: &WindowTuning) -> (u64, u64) {
        let Some(head) = self.newest() else {
            return (0, 0);
        };
        let cutoff = head.0.saturating_sub(tuning.look_ttl_ticks);
        let looks = prune_older_than(&mut self.look_of, cutoff);
        // Look horizon slice 3: the interior-admitted set ages out on the SAME window as the
        // looks — a subject whose forwards stopped loses its member disjunct together with its
        // picture, and the ever-present parent marker resumes (body → marker, never → nothing).
        prune_older_than(&mut self.interior_admitted, cutoff);
        let before = self.relay_levels.len();
        self.relay_levels
            .retain(|_, ring| ring.back().is_some_and(|(at, _)| at.0 >= cutoff));
        let relays = (before - self.relay_levels.len()) as u64;
        (looks, relays)
    }

    /// Apply one attested `WindowMembership` diff onto the held verdict.
    pub fn ingest_membership(&mut self, added: &[RealmId], removed: &[RealmId]) {
        for r in removed {
            self.members.remove(r);
        }
        for r in added {
            self.members.insert(*r);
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

    /// Has this window received at least one attested level? (A `Child(c)` window with a level
    /// IS the author's attested claim `author = parent(c)` — the chain extends only through
    /// confirmed hops, §2.6.2.)
    #[must_use]
    pub fn confirmed(&self) -> bool {
        // S10: a static world states its roster on the reliable lane and may carry NO rows on any
        // frame. Without this arm a marker about a static child would park forever waiting for a
        // roster that already arrived by another door.
        !self.levels.is_empty() | !self.static_rows.is_empty()
    }

    /// Does the author's newest roster name `realm` as a direct child? THE stream-only child-set
    /// source for the marker admission (§2.6.2 deletes the seed-forest second source): the
    /// author's own attested full-roster rows, nothing else.
    #[must_use]
    pub fn rosters(&self, realm: RealmId) -> bool {
        // S10: the roster has two doors. A static child is vouched by the reliable roster even before
        // any level lands; a mover by the newest level, as always. Consulting only the level would
        // refuse every static child's marker as unvouched — silently, and only at real scale.
        self.levels
            .back()
            .is_some_and(|l| l.rows.iter().any(|r| r.realm == realm))
            | self.static_rows.iter().any(|r| r.realm == realm)
    }

    /// The author's newest attested direct-child roster as a set — THE stream-only child list
    /// the marker admission vouches against (empty before the first level: fail-closed).
    #[must_use]
    pub fn roster_set(&self) -> BTreeSet<RealmId> {
        self.levels
            .back()
            .map(|l| l.rows.iter().map(|r| r.realm).collect())
            .unwrap_or_default()
    }

    /// The parent-shipped SL7 verdict (ids only; bodies/interiors gate — Slice C1's read).
    #[must_use]
    pub fn members(&self) -> &BTreeSet<RealmId> {
        &self.members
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

    /// Store one relayed interior level for `child` into its RING (look_horizon.md §3.5 C4):
    /// the same semantics as [`WindowIngest::ingest_frame`] — a re-delivered stamp replaces
    /// (latest-wins per tick), an out-of-order stamp inside the span is inserted in stamp order
    /// (the at-or-before resolution wants it), a stamp behind the span is refused (`false`,
    /// counted by the caller), and the tail trims one span behind the newest.
    pub fn ingest_relay_level(
        &mut self,
        child: RealmId,
        at: UniverseTick,
        rows: Vec<RealmSnap>,
        tuning: &WindowTuning,
    ) -> bool {
        let ring = self.relay_levels.entry(child).or_default();
        let Some((head, _)) = ring.back() else {
            ring.push_back((at, rows));
            return true;
        };
        if at.0 + tuning.ring_span_ticks < head.0 {
            return false;
        }
        match ring.binary_search_by_key(&at, |(t, _)| *t) {
            Ok(i) => ring[i] = (at, rows),
            Err(i) => ring.insert(i, (at, rows)),
        }
        let new_head = ring.back().expect("a level was just stored").0.0;
        while ring
            .front()
            .is_some_and(|(t, _)| t.0 + tuning.ring_span_ticks < new_head)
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
    /// stamped at-or-before `t` (`None` when the ring holds only future stamps, or nothing).
    /// The at-or-before fallback costs ZERO positional error structurally (§3.7): the relay's
    /// ship trigger fingerprints the row VALUES, so an older stamp resolves only when the rows
    /// are byte-identical to the newest — different rows would have shipped.
    #[must_use]
    pub fn relay_level_at_or_before(
        &self,
        child: RealmId,
        t: UniverseTick,
    ) -> Option<(UniverseTick, &[RealmSnap])> {
        let ring = self.relay_levels.get(&child)?;
        let idx = match ring.binary_search_by_key(&t, |(at, _)| *at) {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        ring.get(idx).map(|(at, rows)| (*at, rows.as_slice()))
    }

    /// The relayed child's own attested roster (from its newest relayed level) — what its
    /// relayed MARKER statements are vouched against (empty before the first level: fail-closed,
    /// exactly like [`WindowIngest::roster_set`]).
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
        let slot = self
            .interior_admitted
            .entry(subject)
            .or_insert((authored_at, ()));
        slot.0 = slot.0.max(authored_at);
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
        self.look_of.get(&subject).map(|(_, bag)| bag.as_slice())
    }

    /// The newest marker bag stated about `subject`, if any.
    #[must_use]
    pub fn marker_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.marker_of.get(&subject).map(|(_, bag)| bag.as_slice())
    }

    /// The newest charter bag `subject`'s parent stated about it (ruling B140), if any.
    #[must_use]
    pub fn charter_of(&self, subject: RealmId) -> Option<&[u8]> {
        self.charter_of.get(&subject).map(|(_, bag)| bag.as_slice())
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
    /// `true` once the window has ingested ≥1 attested level — a `Child(c)` window's levels ARE
    /// the author's attested parenthood claim; an unconfirmed hop never extends a chain.
    pub confirmed: bool,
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
pub fn hop_pending(lineage: &[RealmId], chain_hops: usize, catalog: &[CatalogRow]) -> bool {
    // Zero hops: the origin's OWN window is unconfirmed — the lane withholds before any swap, so
    // there is no hop to wait for here. Hops ≥ the lineage: covered (or longer) — nothing above.
    if (chain_hops == 0) | (chain_hops >= lineage.len()) {
        return false;
    }
    // `chain_hops` hops cover the lineage's last `chain_hops` realms; the highest covered realm
    // is the child whose `Child` window (authored by the realm above it) must confirm next.
    let next_child = lineage[lineage.len() - chain_hops];
    catalog
        .iter()
        .any(|c| (c.scope == WindowScope::Child(next_child)) & !c.confirmed)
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
pub fn derive_chain(leaf: RealmId, catalog: &[CatalogRow]) -> Chain {
    let mut chain = Chain::default();
    let Some(own) = catalog
        .iter()
        .find(|c| (c.scope == WindowScope::Occupants) & (c.author == leaf))
    else {
        return chain;
    };
    chain.hops.push(ChainHop {
        window: own.window,
        author: own.author,
    });
    let mut visited: BTreeSet<RealmId> = BTreeSet::new();
    visited.insert(leaf);
    let mut current = leaf;
    while let Some(hop) = catalog
        .iter()
        .find(|c| (c.scope == WindowScope::Child(current)) & c.confirmed)
    {
        if !visited.insert(hop.author) {
            chain.cycled = true;
            return chain;
        }
        chain.hops.push(ChainHop {
            window: hop.window,
            author: hop.author,
        });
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

/// What a composed row's look payload would come from — the presence gate of §2.6.5 step 6
/// (self-look if one was received, else the parent's marker; a third source is unrepresentable
/// in the wire types). Diagnostic in shadow mode; Slice C1 attaches the bags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyTag {
    Look,
    Placement,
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
    pub body: BodyTag,
}

/// One fold's outcome: the composed rows plus every counted refusal the failure-mode table
/// (§2.6.6) names on the compose path. All counters are returned, never globally accumulated —
/// the CALLER owns the stats surface (guard 3: no handle out of the composer).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Composed {
    pub at: UniverseTick,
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
    /// stamps) — the relay cannot be resolved yet; healed by the next fold. Since slice 4's
    /// churn measured it (2026-08-17): this is structurally a FIRST-SERVICE transient only —
    /// once a ring has served any stamp, the C6 head-anchored prune never drops a stamp its own
    /// head still retains, so an established ring cannot go future-only again. The process gate
    /// bounds it by the windows opened (a re-served reliable relay can outrun one lost level
    /// datagram at a fresh window — §3.6's bounded, counted transient), never by a bare zero.
    pub relay_stamp_missing: u64,
    /// C5: a member child whose relay resolved but whose PLACEMENT row is missing from the
    /// stratum author's own level at the fold's tick (a roster race) — dropped, counted, healed
    /// by the author's next level.
    pub relay_unrostered: u64,
    /// C5 GAUGE (max): how many ticks behind the fold's tick a resolved relay's stamp sat (the
    /// at-or-before fallback's declared skew — 0 when every relay resolves at T exactly).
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
        levels,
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
    levels: &[&WindowLevel],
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
    for (k, level) in levels.iter().enumerate().take(prefix) {
        if k > 0 {
            // The hop must exist, name the chain child below, and the level must state its own
            // frame (≥1 row — a Child-window author always rosters at least the hop child).
            let hop_ok = level.hop.as_ref().map(|h| h.child);
            let stated_frame = level.rows.first().map(|r| r.pose.frame);
            let (Some(hop), Some(frame)) = (level.hop.as_ref(), stated_frame) else {
                out.hop_invalid += 1;
                break;
            };
            if hop_ok != Some(authors[k - 1]) {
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
        for row in body_row.iter().chain(level.rows.iter()) {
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
                body: body_tag(row.realm, ingests),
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
        for child in ingest.relayed_children() {
            if authors.contains(&child) {
                continue; // a chain member's interior rides its own window, never a relay
            }
            if !ingest.members().contains(&child) {
                continue; // step 5: beyond visibility ⇒ tracked nowhere (lawful, uncounted)
            }
            let Some((r_at, crows)) = ingest.relay_level_at_or_before(child, t) else {
                out.relay_stamp_missing += 1;
                continue;
            };
            let Some((rframes, rbooks)) = descent_at(origin_frame, authors, ingests, k, t) else {
                out.relay_descent_refused += 1;
                continue;
            };
            // §3.7: the middle realm's placement comes from the stratum author's own level at
            // `t` — the very level this fold is composing. Exact, unaffected by the fallback.
            let Some(placement) = levels[k].rows.iter().find(|r| r.realm == child) else {
                out.relay_unrostered += 1;
                continue;
            };
            out.relay_stamp_skew_ticks = out.relay_stamp_skew_ticks.max(t.0 - r_at.0);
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
                // mover was advanced over is measured on `relay_moving_skew_ticks`.
                if row.pose.vel != vd_core::glam::DVec3::ZERO {
                    out.relay_moving_skew_ticks = out.relay_moving_skew_ticks.max(t.0 - r_at.0);
                }
                let pose_in = if row.pose.universe_tick == r_at {
                    let dt_s = (t.0 - r_at.0) as f64 / f64::from(tick_hz);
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
                let pose = match map_down(&lifted, &rframes, &rbooks, k) {
                    Ok(pose) => pose,
                    Err(FrameError::RotationBeyondExactReach) if Some(rframes[k]) == sky_frame => {
                        out.far_rows += 1;
                        lifted
                    }
                    Err(FrameError::RotationBeyondExactReach) => {
                        match map_down_for_picture(&lifted, &rframes, &rbooks, k) {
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
                    body: body_tag(row.realm, ingests),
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

/// The descent frames+books for strata `0..=k`, rebuilt AT `at` (a relayed interior's own
/// stamp): the identical walk [`compose`]'s main loop runs at T, refusing (`None`) when any
/// ring no longer retains `at` or a hop is invalid there — the caller counts one
/// `relay_unplaceable` and the child's next relay self-heals.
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
        let level = ingests.get(j)?.level_at(at)?;
        let hop = level.hop.as_ref()?;
        if hop.child != authors[j - 1] {
            return None;
        }
        let frame = level.rows.first().map(|r| r.pose.frame)?;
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

/// The presence gate (§2.6.5 step 6): a self-look from ANY chain window (only the realm itself
/// can have shipped one — admission), else the bare placement. ★ The parent's marker is no longer
/// read (owner ruling 2026-09-02 R2, step 5, 2026-09-04): a realm nobody's look describes is
/// tracked and not drawn.
fn body_tag(realm: RealmId, ingests: &[&WindowIngest]) -> BodyTag {
    if ingests.iter().any(|i| i.look_of(realm).is_some()) {
        return BodyTag::Look;
    }
    BodyTag::Placement
}

/// THE BAG SELECTION (§2.6.5 steps 5–6, LIVE since Slice C1): the TLV bag a composed row ships
/// with. A SELF-LOOK attaches iff one was received (only the realm itself can have shipped one —
/// admission) AND the realm passes the membership gate (`members` ∪ the chain authors ∪ the
/// interior-admitted subjects — §2.2: membership gates BODIES; the origin and its ancestors are
/// always drawn; look horizon slice 3's third disjunct is §3.4.5: a subject whose own picture
/// arrived through the membership-gated interior forward carries its middle realm's verdict in
/// the arrival itself). Else the parent's MARKER (never membership-filtered — stars stay in the
/// sky by construction). Else EMPTY: the realm is tracked but not drawn (a missing statement
/// means the thing is not drawn — THE DRAW LAW by absence of data; a third pixel source is
/// unrepresentable in the wire types).
#[must_use]
pub fn scene_bag(realm: RealmId, authors: &[RealmId], ingests: &[&WindowIngest]) -> Vec<u8> {
    let member = authors.contains(&realm)
        || ingests.iter().any(|i| i.members().contains(&realm))
        || ingests.iter().any(|i| i.interior_admitted(realm));
    if member && let Some(look) = composed_look(realm, ingests) {
        return look;
    }
    // ★ No marker fallback (step 5, 2026-09-04): a realm that states no look is not drawn. A
    // marker a shard still stated is stored, admitted and never read — the store is a tombstone
    // that leaves with the wire arm's reservation.
    Vec::new()
}

/// ★ A REALM'S LOOK AS A CLIENT READS IT (ruling B140): its own look from any chain window, with the charter its PARENT
/// stated about it — from any chain window — spliced in (`vd_core::look::with_parents_charter`); the look alone where no
/// charter is held (a hull, a star, a body whose parent's statement has not landed) or where the splice is refused (a
/// malformed bag: the look is never lost to a bad charter). `None` when no window holds the realm's look. Example: the
/// home planet's own bag (outline, surface, artifact) and the home system's charter make the one bag the client draws the
/// planet's ground from.
#[must_use]
pub fn composed_look(realm: RealmId, ingests: &[&WindowIngest]) -> Option<Vec<u8>> {
    let look = ingests.iter().find_map(|i| i.look_of(realm))?;
    // ★ SL1 clause 3: a charter the realm states about ITSELF is refused — only its parent's reaches a client. A bag that
    // does not parse passes as it came (no reader can find a charter in it).
    let own = vd_core::look::without_own_charter(look).unwrap_or_else(|_| look.to_vec());
    Some(
        ingests
            .iter()
            .find_map(|i| i.charter_of(realm))
            .and_then(|charter| vd_core::look::with_parents_charter(&own, charter).ok())
            .unwrap_or(own),
    )
}

/// THE LOOK SHELF (2026-09-04, the seventeenth flight — the star blinked at every hand-over).
///
/// A look is a statement about a realm with an instant; it is NOT a property of the window that
/// carried it. Yet the ingests are per window, and a hand-over closes the departed hop's window
/// and opens the new hop's — so at the splice every look the old window held is gone and the
/// new windows hold none until the shards re-serve their bodies. `scene_bag` then answers EMPTY
/// for a row that is still drawn (the held strata keep it), the delta ships the empty bag, and
/// the client stops drawing the star for the ticks the churn lasts: a blink, measured as one
/// sample at 21:17:38 (boxes 12 → 1 → 12).
///
/// The shelf keeps, per session, the last look emitted for each realm together with the level
/// tick it was live at. A drawn row whose chain windows state no look reads its shelved look
/// while the shelf entry is younger than the hold TTL — the SAME 2-beats-+-1 window the held
/// strata live on, because it is the same phenomenon: the picture survives the churn exactly as
/// long as the poses do. A row that left the drawn set is not filled (it is not in `rows`), and
/// a shelved look older than the TTL is pruned, so a realm that truly stopped stating its look
/// goes dark on the shard's own clock, one hold later, never sooner.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LookShelf {
    held: BTreeMap<RealmId, (Vec<u8>, UniverseTick)>,
}

impl LookShelf {
    /// Refresh the shelf from every row that carries a live look at `t`, fill the empty bag of
    /// every other row from a shelved look no older than `ttl` ticks, and prune the rest.
    /// Returns how many rows were filled from the shelf.
    pub fn carry(&mut self, rows: &mut [SceneRow], t: UniverseTick, ttl: u64) -> u64 {
        let cutoff = t.0.saturating_sub(ttl);
        self.held.retain(|_, (_, seen)| seen.0 >= cutoff);
        let mut carried = 0u64;
        for row in rows.iter_mut() {
            if row.bag.is_empty() {
                if let Some((bag, _)) = self.held.get(&row.realm) {
                    row.bag.clone_from(bag);
                    carried += 1;
                }
            } else {
                // Refresh the stamp; copy the bytes only when the look CHANGED (per tick, per
                // row — the one per-tick cost this shelf has, kept to a compare).
                match self.held.get_mut(&row.realm) {
                    Some((bag, seen)) if *bag == row.bag => *seen = t,
                    _ => {
                        self.held.insert(row.realm, (row.bag.clone(), t));
                    }
                }
            }
        }
        carried
    }

    /// How many looks the shelf holds (the admin's gauge material).
    #[must_use]
    pub fn len(&self) -> usize {
        self.held.len()
    }

    /// Whether the shelf is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.held.is_empty()
    }
}

/// THE COMPOSED LEVEL'S ROWS (§2.4/§2.6.5 step 8, LIVE since Slice C1): the ORIGIN's own row
/// first — pose ZERO in its own frame at `t`, its self-look attached (the observer stands inside
/// it and sees its shell around them; "it draws from its look at the origin marker") — then every
/// fresh and held composed row, each with its hierarchy parent and its bag. The origin never
/// rides the per-tick DATAGRAM (a `RealmSnap` whose head equals its tail is banned); it rides the
/// LEVEL alone, where a [`SceneRow`] states exactly one frame.
#[must_use]
pub fn scene_level_rows(
    origin: RealmId,
    origin_frame: FrameRef,
    t: UniverseTick,
    authors: &[RealmId],
    ingests: &[&WindowIngest],
    scene: &ShadowScene,
) -> Vec<SceneRow> {
    let mut rows = vec![SceneRow {
        realm: origin,
        parent: authors.get(1).copied(),
        pose: StampedPose::at_rest(origin_frame, vd_core::glam::DVec3::ZERO, t),
        bag: scene_bag(origin, authors, ingests),
    }];
    rows.extend(scene.drawn_rows().map(|row| SceneRow {
        // C1 (G-PARENT-TRUE): the parent rides the composed row explicitly, filled by the fold
        // that knows it — the chain-index derivation (`scene_parent`) is DELETED; it shipped
        // the GRANDparent on every relayed interior row.
        parent: row.parent,
        realm: row.realm,
        pose: row.pose,
        bag: scene_bag(row.realm, authors, ingests),
    }));
    rows
}

/// One stratum held at its last composed poses (§2.6.4): sky above the fault holds; each row
/// keeps its OLD stamp explicitly; a stratum dead past the derived TTL exits cleanly.
#[derive(Clone, Debug, PartialEq)]
pub struct HeldStratum {
    pub author: RealmId,
    pub rows: Vec<ComposedRow>,
    /// The fresh tick at which this stratum STOPPED being fresh (the dead-hop clock's anchor).
    pub held_since: UniverseTick,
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
    /// (`window_origin_swap_deferred`) — the old picture stays.
    pub swap_deferred: bool,
    /// An origin swap FORCED after a whole hold of deferral (`window_origin_swap_forced`).
    pub swap_forced: bool,
}

/// Per-session shadow scene: the chain identity, the origin marker (§2.7's epoch mechanics —
/// the crossing swap itself is Slice C1's client work), the held strata, the fresh-fold ring the
/// parity comparator reads, and the comparator's pending queue. Dropped with its session —
/// zero sessions, zero scenes.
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
    /// The fresh folds, ascending by tick, retained one ring span.
    pub ring: VecDeque<Composed>,
    /// Did the chain cover the session's whole lineage when last derived? (Diagnostic: a chain
    /// that does not yet reach the root is composing a partial sky, and the composer says so.)
    pub chain_covers_lineage: bool,
    /// ★ THE WALK-ABOARD BLANK (2026-09-04, the eighteenth flight): how many ticks an origin swap
    /// has been deferred because the new chain does not cover the lineage yet. Bounded by the hold
    /// TTL, then the swap is forced; reset at every swap.
    pub swap_deferred_ticks: u64,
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
    /// monotone-T guard, roll holds/dead-hops, and push the fresh fold (if any) onto the ring.
    pub fn advance(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Composed>,
        tuning: &WindowTuning,
    ) -> AdvanceReport {
        self.advance_covering(origin, authors, fold, tuning, true, false)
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
    pub fn advance_covering(
        &mut self,
        origin: RealmId,
        authors: &[RealmId],
        fold: Option<Composed>,
        tuning: &WindowTuning,
        covers_lineage: bool,
        hop_pending: bool,
    ) -> AdvanceReport {
        let mut report = AdvanceReport::default();
        if self.origin != Some(origin) {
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
            // stops at the leaf. The swap CLEARS the ring and the hold, and the hold-filling
            // loop below reads `self.ring.back()` — empty — so nothing stands in for the strata
            // the fold did not reach. The level then carries the hull alone, the client forgets
            // every other realm's ladder, and a pilot who walks aboard rebuilds a whole band of
            // ground from nothing. So a swap onto a fold that does not cover the chain is
            // deferred by the SAME rule and the SAME hold: the old picture stays until the fold
            // is whole, then the swap lands with every row in it. A fold that never becomes
            // whole is forced after one hold, exactly as a chain that never covers is.
            let fold_partial = fold.as_ref().is_none_or(|f| f.fresh_levels < authors.len());
            if self.origin.is_some() & ((!covers_lineage & hop_pending) | fold_partial) {
                if self.swap_deferred_ticks < tuning.hold_ttl_ticks {
                    self.swap_deferred_ticks += 1;
                    report.swap_deferred = true;
                    return report;
                }
                report.swap_forced = true;
            }
            self.swap_deferred_ticks = 0;
            // A CROSSING: the picture's frame changed, so nothing previously composed is
            // expressible any more — reset whole (§2.7: the epoch bump is the client's
            // atomic-swap signal).
            self.origin = Some(origin);
            self.chain_authors = authors.to_vec();
            self.origin_epoch += 1;
            self.ring.clear();
            self.held.clear();
            self.last_t = None;
            report.epoch_bumped = true;
        } else if self.chain_authors != authors {
            // The chain changed under the SAME origin (a hop confirmed, or a dead level left):
            // the epoch still bumps (§2.7 — the composed level's shape changed), but every
            // already-composed row is still expressed in the SAME origin frame, so the ring
            // stays; only strata of departed authors leave the hold.
            // A departed author's stratum leaves only when the chain is whole (see above); while
            // it is not, the departed author's rows from the last fold become a held stratum.
            if covers_lineage {
                self.held.retain(|h| authors.contains(&h.author));
            } else if let Some(prev) = self.ring.back() {
                let departed: Vec<HeldStratum> = self
                    .chain_authors
                    .iter()
                    .enumerate()
                    .filter(|(_, old)| {
                        !authors.contains(old) && !self.held.iter().any(|h| h.author == **old)
                    })
                    .map(|(i, old)| HeldStratum {
                        author: *old,
                        rows: author_subtree(&prev.rows, i, *old),
                        held_since: prev.at,
                    })
                    .collect();
                self.held.extend(departed);
            }
            self.chain_authors = authors.to_vec();
            self.origin_epoch += 1;
            report.epoch_bumped = true;
        }
        let Some(fold) = fold else {
            // No common tick anywhere: the whole scene holds at its last composed picture —
            // counted per chain level, but ONLY once something was ever composed (a pre-first-
            // fold boot tick has nothing to hold; counting it would be noise, not a stall).
            if !self.ring.is_empty() {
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
            // rewind — the ring already holds it.
            return report;
        }
        self.last_t = Some(fold.at);
        // Roll the held strata: freshly composed levels leave the hold; levels beyond the fresh
        // prefix (that were fresh before) enter it at their LAST composed rows.
        let fresh = fold.fresh_levels;
        self.held.retain(|h| {
            authors
                .iter()
                .position(|a| *a == h.author)
                .map_or(!covers_lineage, |i| i >= fresh)
        });
        if let Some(prev) = self.ring.back() {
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
                    held_since: fold.at,
                });
            }
        }
        report.holds += (authors.len().saturating_sub(fresh)) as u64;
        // The dead-hop exit (§2.6.4): a stratum held past the derived TTL is removed cleanly.
        let ttl = tuning.hold_ttl_ticks;
        let before = self.held.len();
        self.held.retain(|h| fold.at.0 - h.held_since.0 <= ttl);
        report.dead_hops += (before - self.held.len()) as u64;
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
        self.ring.push_back(fold);
        let newest = self.ring.back().expect("a fold was just pushed").at.0;
        while self
            .ring
            .front()
            .is_some_and(|c| c.at.0 + tuning.ring_span_ticks < newest)
        {
            self.ring.pop_front();
        }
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
    pub fn drawn_rows(&self) -> impl Iterator<Item = &ComposedRow> + '_ {
        let mut seen: BTreeSet<RealmId> = BTreeSet::new();
        self.ring
            .back()
            .into_iter()
            .flat_map(|c| c.rows.iter())
            .chain(self.held.iter().flat_map(|h| h.rows.iter()))
            .filter(move |r| seen.insert(r.realm))
    }

    /// The fresh fold at exactly `t`, if the ring retains it.
    /// The newest fold's sky anchor (the origin in the sky's frame at that fold's tick), if the
    /// chain reached the sky's frame — what the per-tick datagram states to the client.
    #[must_use]
    pub fn sky_anchor(&self) -> Option<StampedPose> {
        self.ring.back().and_then(|c| c.sky_anchor)
    }

    #[must_use]
    pub fn fold_at(&self, t: UniverseTick) -> Option<&Composed> {
        self.ring
            .binary_search_by_key(&t, |c| c.at)
            .ok()
            .and_then(|i| self.ring.get(i))
    }

    /// The newest fresh tick (`None` before the first fold).
    #[must_use]
    pub fn newest(&self) -> Option<UniverseTick> {
        self.ring.back().map(|c| c.at)
    }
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
        assert!(!ing.confirmed(), "nothing stated yet");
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
        ing.ingest_static_rows(vec![stat]);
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
        assert!(ing.confirmed(), "a static roster confirms the author");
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
            .level_at(T)
            .expect("stored")
            .rows
            .iter()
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
        ing2.ingest_static_rows(vec![stale]);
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
        let stored = ing2.level_at(T).expect("stored");
        assert_eq!(stored.rows.len(), 1, "no duplicate row for one realm");
        assert_eq!(
            pm(&stored.rows[0].pose),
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
        assert_eq!(ing3.level_at(T).expect("stored").rows.len(), 1);
        ing3.ingest_static_rows(vec![stat]);
        assert_eq!(
            ing3.level_at(T).expect("stored").rows.len(),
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
        assert!(!ingest.confirmed(), "a part confirms nothing");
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
        ingest.ingest_static_rows(vec![
            stat,
            row(RealmId::Planet(44), planet(), sys(), DVec3::Z, T),
        ]);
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
        let whole = ingest.level_at(at).expect("the whole tick");
        assert_eq!(whole.rows.len(), 2, "the mover once, the static row once");
        let mover = whole
            .rows
            .iter()
            .find(|r| r.realm == RealmId::Planet(44))
            .expect("the mover");
        assert_eq!(pm(&mover.pose), DVec3::X, "the part's live row wins");
        let folded = whole
            .rows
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
    fn the_tuning_is_the_two_beats_plus_one_law() {
        let t = WindowTuning::derive(10, TEST_TICK_HZ);
        assert_eq!(t.ring_span_ticks, 21);
        assert_eq!(t.hold_ttl_ticks, 21);
        assert_eq!(t.look_ttl_ticks, 21);
    }

    #[test]
    fn a_look_that_stops_being_re_asserted_prunes_and_the_marker_is_the_floor() {
        // THE DEPARTURE MIRROR (§2.8), as a measurement. A live realm re-asserts its look on every
        // keep-alive beat; one that tore down stops. Past the derived roster-loss window its look
        // is dropped, the presence gate falls through to the parent's marker, and the body it drew
        // shrinks to a point of light.
        let t = tuning(); // look ttl 5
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
            ingest.ingest_frame(level(UniverseTick(105), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.prune_stale(&t), (0, 0));
        assert!(ingest.look_of(subject).is_some());
        assert_eq!(ingest.relayed_children().count(), 1);
        // ONE TICK PAST IT: the look and the relayed ring go; the MARKER stays (the floor — the
        // presence law is "never zero", so a departed system becomes a dot, not a hole).
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(106), None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ingest.prune_stale(&t), (1, 1));
        assert_eq!(ingest.look_of(subject), None);
        assert_eq!(ingest.relayed_children().count(), 0);
        assert_eq!(ingest.marker_of(subject), Some(&[9u8][..]));
        // The stored marker is never read (step 5, 2026-09-04): the realm is tracked, not drawn.
        assert_eq!(scene_bag(subject, &[subject], &[&ingest]), Vec::<u8>::new());
    }

    #[test]
    fn the_ring_applies_replaces_reorders_and_refuses_behind_the_span() {
        let mut ingest = WindowIngest::default();
        let t = tuning();
        assert_eq!(ingest.newest(), None);
        assert!(!ingest.confirmed());
        assert_eq!(
            ingest.ingest_frame(level(UniverseTick(10), None, vec![]), &t),
            Ingested::Applied
        );
        assert!(ingest.confirmed());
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

        ingest.ingest_membership(&[child], &[]);
        assert_eq!(ingest.members().len(), 1);
        ingest.ingest_membership(&[], &[child]);
        assert!(ingest.members().is_empty());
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
        let chain = derive_chain(RealmId::System(7), &catalog());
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
        assert_eq!(derive_chain(RealmId::System(7), &rows).hops.len(), 1);
        // No own-level window ⇒ empty chain (the login race withholds the composed feed).
        assert_eq!(derive_chain(RealmId::Planet(9), &rows), Chain::default());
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
        let chain = derive_chain(RealmId::System(1), &rows);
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
        // (b) A member whose ring holds ONLY a stamp NEWER than the fold's tick: nothing is
        // resolvable at-or-before T — `relay_stamp_missing`, healed by the next fold.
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
        assert_eq!(out2.relay_rows, 0);
        assert_eq!(out2.relay_stamp_missing, 1);
        assert_eq!(out2.relay_stamp_skew_ticks, 0, "nothing resolved, no skew");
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
            &[&fresh_leaf, &parent_level],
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
            &[&fresh_leaf, &parent_level],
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
                &[&leaf_level, &parent_level],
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
            &[&leaf_level, &parent_level],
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
        assert!(WindowIngest::default().roster_set().is_empty());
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
        parent.ingest_static_rows(vec![row(
            RealmId::Planet(43),
            planet(),
            sys(),
            DVec3::new(9.0, 0.0, 0.0),
            t0,
        )]);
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
            &[],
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
        ing.ingest_static_rows(vec![named, gone]);
        // No verdict yet: both fold.
        assert_eq!(
            ing.ingest_frame(level(T, None, vec![]), &t),
            Ingested::Applied
        );
        assert_eq!(ing.level_at(T).expect("held").rows.len(), 2);
        // The verdict names only the first: a later level carries only that one, and re-ingesting
        // the roster re-folds the held level the same way.
        ing.ingest_membership(&[RealmId::Planet(43)], &[]);
        let later = UniverseTick(T.0 + 1);
        assert_eq!(
            ing.ingest_frame(level(later, None, vec![]), &t),
            Ingested::Applied
        );
        let rows: Vec<RealmId> = ing
            .level_at(later)
            .expect("held")
            .rows
            .iter()
            .map(|r| r.realm)
            .collect();
        assert_eq!(rows, vec![RealmId::Planet(43)]);
        ing.ingest_static_rows(vec![named, gone]);
        assert_eq!(ing.level_at(later).expect("held").rows.len(), 1);
    }

    #[test]
    fn the_body_tag_is_a_presence_gate_never_a_flag() {
        let mut own = WindowIngest::default();
        assert!(own.ingest_body(RealmId::System(7), &BodyStmt::SelfLook { bag: vec![1] }, T));
        assert!(own.ingest_body(RealmId::Planet(7), &BodyStmt::Marker { luma: vec![2] }, T));
        let ingests: Vec<&WindowIngest> = vec![&own];
        assert_eq!(body_tag(RealmId::System(7), &ingests), BodyTag::Look);
        // A marker is stored and never read (step 5): the child is a bare placement.
        assert_eq!(body_tag(RealmId::Planet(7), &ingests), BodyTag::Placement);
        assert_eq!(body_tag(RealmId::Planet(9), &ingests), BodyTag::Placement);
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
            body: BodyTag::Placement,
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
        // cover the chain ships a level of one row), bounded by one hold; then it is forced, the
        // epoch bumps and the ring resets whole.
        let mut forced = None;
        for i in 1..=(t.hold_ttl_ticks + 1) {
            let r = scene.advance(RealmId::Planet(7), &[RealmId::Planet(7)], None, &t);
            if r.swap_forced {
                forced = Some(i);
                assert!(r.epoch_bumped);
                break;
            }
            assert_eq!((r.swap_deferred, r.epoch_bumped), (true, false));
        }
        assert_eq!(forced, Some(t.hold_ttl_ticks + 1));
        assert_eq!(scene.origin_epoch, 3);
        assert_eq!(scene.newest(), None);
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
        assert_eq!(scene.held[0].held_since, UniverseTick(101));
        // Still held two ticks later (inside the TTL) — held_since anchored, not re-stamped.
        let partial = folded(
            UniverseTick(103),
            1,
            vec![one_row(RealmId::Planet(7), 0, UniverseTick(103))],
        );
        let r = scene.advance(RealmId::System(7), &authors, Some(partial), &t);
        assert_eq!(r.holds, 1);
        assert_eq!(r.dead_hops, 0);
        assert_eq!(scene.held[0].held_since, UniverseTick(101));
        // Past the derived TTL (101 + 5 < 107): the DEAD-HOP EXIT removes the stratum cleanly.
        let partial = folded(
            UniverseTick(107),
            1,
            vec![one_row(RealmId::Planet(7), 0, UniverseTick(107))],
        );
        let r = scene.advance(RealmId::System(7), &authors, Some(partial), &t);
        assert_eq!(r.dead_hops, 1);
        assert!(scene.held.is_empty());
        // HEAL: the hop resumes fresh — no stratum held any more.
        let full = folded(
            UniverseTick(108),
            2,
            vec![
                one_row(RealmId::Planet(7), 0, UniverseTick(108)),
                one_row(RealmId::System(9), 1, UniverseTick(108)),
            ],
        );
        let r = scene.advance(RealmId::System(7), &authors, Some(full), &t);
        assert_eq!(r.holds, 0);
        assert!(scene.held.is_empty());
    }

    #[test]
    fn the_ring_retains_one_span() {
        let t = tuning(); // span 5
        let mut scene = ShadowScene::default();
        let authors = vec![RealmId::System(7)];
        for tick in 100..=110 {
            let _ = scene.advance(
                RealmId::System(7),
                &authors,
                Some(folded(UniverseTick(tick), 1, vec![])),
                &t,
            );
        }
        assert_eq!(
            scene.fold_at(UniverseTick(104)),
            None,
            "aged out of the span"
        );
        assert!(scene.fold_at(UniverseTick(105)).is_some());
        assert!(scene.fold_at(UniverseTick(110)).is_some());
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
        assert!(!ingest.confirmed());
        let scene = ShadowScene::default();
        assert_eq!(scene.origin, None);
        assert_eq!(scene.origin_epoch, 0);
        assert!(scene.ring.is_empty() & scene.held.is_empty());
    }

    // ===== Slice C1 — the LIVE emissions' helpers (§2.4/§2.6.5 steps 5–8) ====================

    /// The bag selection is THE DRAW LAW by data presence + the membership gate: a member's (or a
    /// chain author's) self-look wins; a non-member's look is WITHHELD and falls to its marker
    /// (markers are never membership-filtered — stars stay in the sky); neither statement means
    /// an EMPTY bag (tracked, not drawn).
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
            Some(fold),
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
                Some(planet_fold(t)),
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
            assert_eq!(scene.swap_deferred_ticks, i);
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
            Some(planet_fold(t)),
            &tuning,
            true,
            false,
        );
        assert!(report.epoch_bumped & !report.swap_deferred & !report.swap_forced);
        assert_eq!(scene.origin, Some(landing));
        assert_eq!(scene.origin_epoch, epoch + 1);
        assert_eq!(scene.swap_deferred_ticks, 0);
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
                Some(fold),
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
        assert_eq!(scene.swap_deferred_ticks, 0);
        // No hop in flight (nothing is coming): a partial chain swaps at once, as before.
        let t = UniverseTick(t.0 + 40);
        let report = scene.advance_covering(
            landing,
            &[landing],
            Some(planet_fold(t)),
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
            Some(compose(
                RealmId::System(7),
                sys(),
                T,
                &authors,
                &[&leaf_level, &parent_level],
                2,
                &[],
            )),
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
                Some(partial(t)),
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
        let report =
            scene.advance_covering(landing, &landing_authors, Some(whole), &tuning, true, false);
        assert_eq!(
            (
                report.swap_deferred,
                report.epoch_bumped,
                report.swap_forced
            ),
            (false, true, false)
        );
        assert_eq!(scene.origin, Some(landing));
        assert_eq!(scene.swap_deferred_ticks, 0);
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
            let report =
                scene.advance_covering(RealmId::System(7), &two, Some(fold), &tuning, true, false);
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
        assert!(hop_pending(&lineage, 1, &[row(up, false)]));
        assert!(
            !hop_pending(&lineage, 1, &[row(up, true)]),
            "confirmed: the chain grows now"
        );
        assert!(
            !hop_pending(&lineage, 1, &[]),
            "no window: nothing is coming"
        );
        assert!(
            !hop_pending(
                &lineage,
                1,
                &[row(WindowScope::Child(RealmId::System(7)), false)]
            ),
            "the hop above the next one is not this hop"
        );
        // Two hops covered (planet + system): the next window up is Child(System 7) on the galaxy.
        let top = WindowScope::Child(RealmId::System(7));
        assert!(hop_pending(&lineage, 2, &[row(top, false)]));
        // Zero hops: the origin's own window is what is missing — never a hop wait.
        assert!(!hop_pending(&lineage, 0, &[row(up, false)]));
        // The chain covers the lineage (or is longer): never pending.
        assert!(!hop_pending(&lineage, 3, &[row(top, false)]));
        assert!(!hop_pending(&lineage, 4, &[row(top, false)]));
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
        assert!(first.epoch_bumped & scene.ring.is_empty());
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

    /// THE LOOK SHELF (2026-09-04): a look emitted at T is carried into a later level whose
    /// windows state none (the hand-over churn), for exactly the hold TTL; a row that left the
    /// drawn set is never filled; a live look refreshes the shelf; past the TTL the look is gone.
    #[test]
    fn the_look_shelf_carries_a_look_through_a_window_churn_for_one_hold() {
        let star = RealmId::Star(7);
        let planet = RealmId::Planet(7);
        let row = |realm: RealmId, bag: Vec<u8>, t: UniverseTick| SceneRow {
            realm,
            parent: None,
            pose: StampedPose::at_rest(sys(), DVec3::ZERO, t),
            bag,
        };
        let mut shelf = LookShelf::default();
        assert!(shelf.is_empty());
        // Live looks at T: nothing to carry, both shelved.
        let mut rows = vec![row(star, vec![1], T), row(planet, vec![2], T)];
        assert_eq!(shelf.carry(&mut rows, T, 21), 0);
        assert_eq!(shelf.len(), 2);
        // The churn at T+5: the star's windows state no look — the shelf fills it; the planet
        // still speaks (a NEW look), which refreshes its shelf entry.
        let t5 = UniverseTick(T.0 + 5);
        let mut rows = vec![row(star, Vec::new(), t5), row(planet, vec![3], t5)];
        assert_eq!(shelf.carry(&mut rows, t5, 21), 1);
        assert_eq!(
            rows[0].bag,
            vec![1],
            "the star keeps its last look through the churn"
        );
        assert_eq!(rows[1].bag, vec![3]);
        // A row that left the drawn set is not in `rows`: never filled, only aged.
        let mut rows = vec![row(planet, Vec::new(), t5)];
        assert_eq!(shelf.carry(&mut rows, t5, 21), 1);
        assert_eq!(rows[0].bag, vec![3]);
        // At T+21 the star's look (seen at T) is exactly at the cutoff: still carried…
        let t21 = UniverseTick(T.0 + 21);
        let mut rows = vec![row(star, Vec::new(), t21)];
        assert_eq!(shelf.carry(&mut rows, t21, 21), 1);
        // …at T+22 it is pruned: the star goes dark on the shard's own clock, one hold later.
        let t22 = UniverseTick(T.0 + 22);
        let mut rows = vec![row(star, Vec::new(), t22)];
        assert_eq!(shelf.carry(&mut rows, t22, 21), 0);
        assert_eq!(rows[0].bag, Vec::<u8>::new());
        assert_eq!(
            shelf.len(),
            1,
            "the planet's look (seen at T+5) survives, the star's is gone"
        );
        // A shelf near tick zero never underflows the cutoff.
        let mut shelf0 = LookShelf::default();
        let mut rows = vec![row(star, vec![9], UniverseTick(1))];
        assert_eq!(shelf0.carry(&mut rows, UniverseTick(1), 21), 0);
        assert_eq!(shelf0.len(), 1);
    }

    /// Look horizon slice 3 — the interior-admitted set's lifecycle: newest stamp wins (an older
    /// re-admission never regresses the prune clock), and the head-anchored prune ages it out on
    /// the SAME window as the looks, so a subject whose forwards stop falls back to its parent's
    /// marker together with its picture (body → marker, never → nothing).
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
            "…and the member disjunct aged out WITH it — the marker resumes"
        );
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
        let t = tuning(); // span 5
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
        // An OLDER level INSIDE the span (head 100, span 5 ⇒ floor 95) joins the ring APART —
        // the roster still reads the newest; the at-or-before resolution can now serve both.
        assert!(ingest.ingest_relay_level(child, UniverseTick(99), Vec::new(), &t));
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::from([RealmId::Area(3)]),
            "the roster reads the NEWEST ring level"
        );
        assert_eq!(
            ingest.relay_level_at_or_before(child, UniverseTick(99)),
            Some((UniverseTick(99), &[][..])),
            "the older stamp resolves exactly"
        );
        // BEHIND the span (head 100, span 5 ⇒ 94 refuses): fail-closed, counted by the caller.
        assert!(!ingest.ingest_relay_level(child, UniverseTick(94), Vec::new(), &t));
        // Before anything is resolvable (a child with only FUTURE stamps): None.
        assert_eq!(
            ingest.relay_level_at_or_before(child, UniverseTick(98)),
            None
        );
        assert_eq!(
            ingest.relay_level_at_or_before(RealmId::Planet(9), T),
            None,
            "an unknown child resolves nothing"
        );
        // A re-delivered stamp REPLACES (latest-wins per tick), and the ring trims one span
        // behind an advancing head.
        assert!(ingest.ingest_relay_level(child, UniverseTick(99), rows.clone(), &t));
        assert_eq!(
            ingest
                .relay_level_at_or_before(child, UniverseTick(99))
                .map(|(_, r)| r.len()),
            Some(1),
            "the re-delivered stamp replaced its slot"
        );
        assert!(ingest.ingest_relay_level(child, UniverseTick(106), Vec::new(), &t));
        assert_eq!(
            ingest.relay_level_at_or_before(child, UniverseTick(100)),
            None,
            "the advancing head trimmed the tail out of the span"
        );
        assert_eq!(
            ingest.relay_child_roster(child),
            BTreeSet::new(),
            "the newest level (empty rows) is the roster now"
        );
    }
}
