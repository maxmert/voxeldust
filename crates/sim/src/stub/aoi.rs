//! AREA OF INTEREST: which of MY direct children must stay alive, decided by ME, about THEM.
//!
//! Owns: the observer set this realm folds (the occupants it holds, plus each OCCUPIED CHILD
//! treated at the placement this realm authored for it), the per-`(observer, child)` hysteresis and
//! grace, the demand emitted from it, and the one occupancy bit a child reports upward.
//!
//! Does NOT own: any statement about ITSELF. A realm never reaches upward and has zero control over
//! its parent; liveness is decided by looking only at itself and one level down, and area of
//! interest is decided by the PARENT, never by the realm about itself (SL7). Exactly one bit
//! crosses — occupancy, upward. No occupant pose, no entity set, no depth or hop count, anywhere.

use super::{
    ChildRealmNodes, Dots, HandoffHolds, InBandVerdict, InterestEmitLatch, InterestHeld,
    OpenWindows, OwnedTransients, ParentRealmNode, Placements, RealmAuthority, RealmRegions,
    StubConfig, StubStats, aoi_recheck_cadence, emit_realm_interest, emit_window_membership,
    head_reads_due, parent_headread_due, region_level, retain_live, retain_ttl_ticks, speaks_for,
    ttl_alive,
};
use crate::io::MsgClass;
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::placement::PlacementBook;
use vd_core::pose::{LatticePos, RealmId, Tier};
use vd_core::realm_coord::RealmCoord;
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, TickId, UniverseTick};
use vd_wire::intershard::{DemandVerb, InterShardFlow, RealmDemand};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};

/// One direct child's SL7 occupancy bit as this PARENT holds it (Step 5 slice A) — written by the
/// `ChildLive` receive arm, pruned on the ONE retain TTL (`retain_ttl_ticks`). Presence within the
/// TTL IS the bit; `fence`+`at` are the last-wins ordering key (a deposed incarnation's heartbeat
/// is rejected); `home` is the sender `NodeId` — the HR1-preserving return address for everything
/// shipped back down (a re-homed child re-targets its parent's down-lanes with its first heartbeat).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChildLiveEntry {
    pub home: NodeId,
    pub fence: Fence,
    pub at: UniverseTick,
    pub last_seen: TickId,
}

/// The parent-side store of its direct children's occupancy bits (Step 5 slice A), keyed by the
/// child's lowered realm. Replaced the pose-derived activity the deleted retained-occupant lane
/// carried (slice D) — a child is LIVE here iff its bit is fresh, which is all SL7 lets a parent
/// know.
#[derive(Resource, Debug, Default)]
pub struct ChildLiveness(pub BTreeMap<RealmId, ChildLiveEntry>);

/// Step 5 lane cure (finding 41) — HAS THE PARENT BEEN TOLD this realm is occupied, since it last went
/// empty? The SL7 bit beats on the AoI cadence (its contract's stated rate), and this latch is what
/// derives the ADOPT EDGE with no hook in any adopt path: `aoi_decide` flips it false at the Empty
/// self-report and true when a bit actually ships, so the first occupied tick the parent is resolved
/// emits immediately — the occupancy transition itself, which is what the bit MEANS — and every later
/// tick waits for the cadence. Deliberately "told", not "was occupied": a realm whose parent is still
/// unresolved keeps the edge armed, so the first resolve ships the bit at once rather than waiting out
/// a cadence. PURE emit bookkeeping — no fence, never persisted. Never flips at walk/static (no parent
/// ever resolves, no bit ever ships) ⇒ byte-identical.
#[derive(Resource, Debug, Default)]
pub struct WasOccupied(pub bool);

/// ★ WORK IN HAND (ruling B91, 2026-10-12 — SL7's liveness AMENDED): does this realm hold a FIRST SOLVE THAT HAS NOT
/// LANDED? The host writes it every tick (the shard program, from its own solve); `false` on every other host. A realm
/// with work in hand does NOT report itself empty — the third reason SL7 keeps a realm alive, beside its occupants and
/// a live child — so the reconciler's "live and not empty" arm keeps it, and through the ancestor closure its parents,
/// until the solve lands or ends with nothing; then the Empty report resumes and the realm leaves on the usual
/// cooldown. No new data crosses: the realm only stays silent about an emptiness that would end its work. It is NOT
/// the occupancy bit and never beats it (a solve is no occupant). WHEN a solve starts is not decided here: the advance
/// calculation (B86 item 6) states its own solves through this same word.
///
/// **Example.** A player sees the desert world for three minutes and logs out. The desert world's shard keeps its first
/// solve, reports no emptiness and stays up the half hour the solve needs; the rows land in its store, the next pass
/// reports Empty, and the realm is torn down. The next login reads the rows in a second and starts no solve.
#[derive(Resource, Debug, Default, PartialEq, Eq)]
pub struct WorkInHand(pub bool);

/// What the realm says about itself, its inputs bundled into ONE `SystemParam` (bevy's 16-param ceiling): the "parent
/// has been told" latch, the work in hand that withholds the Empty report, and (★ F8-13) the pause, whose end is a beat.
type SelfReport<'w> = (
    ResMut<'w, WasOccupied>,
    Res<'w, WorkInHand>,
    Res<'w, crate::stub::pause::RealmPause>,
);

/// Identity of ONE AoI observer — the key that gives each occupant its OWN per-child hysteresis latch
/// (VU S0: the cull is now PER-OBSERVER, not a global scalar-min over all occupants). The observers this
/// shard evaluates are the occupants it SIMULATES — a durable dot (keyed by its `SessionId`) or a held
/// transient (keyed by its `EntityId`) — plus its occupied direct CHILDREN (the third arm below). The
/// per-occupant PROXY arm an earlier slice put here was the SL2 breach; it died with its lane (Step 5
/// slice D), and a deep observer's siblings are culled by its ancestor treating each occupied child AS
/// the observer instead.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ObserverId {
    Dot(SessionId),
    Transient(EntityId),
    /// Step 5 slice B — an OCCUPIED DIRECT CHILD (a fresh SL7 bit), standing at the placement this
    /// shard authors for it and reaching as far as its own extent (SL7's occupied-child proxy: the
    /// child stands in for whoever is inside it, at exactly the resolution this shard's decision is
    /// meaningful at). Runs the AoI/latch math like any observer but never enters an `Occupants`
    /// verdict (the parent hosts no client for it — gated on `render_routes`); its in-range set is
    /// the verdict a [`WindowScope::Child`] window is served instead.
    Child(RealmId),
    /// Look horizon slice 4 (§3.4.3, THE DOWN-PROXY — SL7 read in the other direction): the ONE
    /// synthetic observer a realm holding a live interest byte inserts, at its own centre, with
    /// reach equal to its own extent — an interested realm is its outside observers' proxy, at
    /// its own scale, with the error bounded by its own extent (SL7's own bound, same reason).
    /// Runs the existing fold unchanged; INTEREST-derived at construction, so it never produces
    /// interest for the next level down (the structural cascade cap) and never counts as
    /// occupancy (no Empty suppression, no `ChildLive` bit — a byte from outside must never
    /// manufacture an occupancy fact).
    Interest,
}

/// WHERE an AoI observer entry CAME FROM (look horizon §3.4.3 — the flag set at construction
/// that IS the structural cascade cap): occupancy-derived (a real dot, a held transient, an
/// occupied-child proxy) or interest-derived (the one synthetic down-proxy). ONLY
/// occupancy-derived observers produce interest for the next level down, count at the Empty
/// gate, or beat the `ChildLive` bit — so an observer's realm wakes its children's interiors
/// and STOPS: live realms below the observer, exactly two, with no depth number and no hop
/// count crossing any boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ObserverOrigin {
    Occupancy,
    Interest,
}

/// One entry of the observer list [`aoi_decide`] folds — the tuple grew a name when the origin
/// flag landed (look horizon slice 4). `reach` is the observer's own physical extent, a GENERIC
/// parameter (no observer-type branch): a point occupant reaches 0 m; an occupied child (and
/// the interest down-proxy) reaches to its own surface, so warming errs early, never late.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct AoiObserver {
    pub(crate) id: ObserverId,
    pub(crate) pos: LatticePos,
    pub(crate) vel: DVec3,
    pub(crate) reach: f64,
    /// SET ONLY FOR THE INTEREST PROXY (S10): how far the outside looker is from THIS realm's centre.
    /// `Some` flips the distance rule below from "how far is the child from me" to "how near could the
    /// looker be to that child" — see the proxy's construction for why the direction is absent by law.
    pub(crate) outside_from_m: Option<f64>,
    pub(crate) origin: ObserverOrigin,
    /// ★ THE OBSERVER'S OWN TRAVEL PAD (S1.9 part 3; the physics track's step 1 plan §3.48 item 6): `K_SAFETY` travels
    /// of one step of the law at its own speed ([`vd_core::geometry::travel_pad_m`]), read once when the entry is made.
    /// It widens the release side of each child's band for this observer (`AoiConfig::in_range_padded`).
    pub(crate) pad_m: f64,
}

/// Per-`(observer, child)` AoI hysteresis + grace (RLM Step 2 → VU S0 per-observer). Keyed by the
/// OBSERVER plus the child's own `RealmId`, so each
/// occupant carries its own acquire/grace latch and the child-level demand is the UNION over observers
/// ([`union_verb`]). Twin of [`ContainmentProgress`]. `BTreeMap` (no default-hasher HashMap in sim —
/// determinism). Default empty; lazily evicted each tick to the current (observer × direct-child) roster
/// (`retain_live`).
#[derive(Resource, Debug, Default)]
/// ★ KEYED BY IDENTITY, NOT BY LINEAGE (slice S10). This was keyed by the child's full `RealmPath` — a
/// heap-allocated list of levels, CLONED TWICE PER (observer, child) PAIR every tick and compared level by
/// level on every lookup. At the target census of 150,000 children that is 300,000 list allocations per
/// tick for a question about identity. A direct child's `RealmId` answers the same question: this map is
/// SHARD-LOCAL and only ever holds one shard's own direct children, so no two keys can collide, and the
/// path is a pure function of the id for the one or two children that actually get a message.
///
/// It also makes the map contiguous per observer, which is the primitive the S12 fold inversion needs
/// (D-MOVE-1 / M8): "which children does THIS observer hold a latch for" becomes a range read.
pub struct AoiMembership(pub BTreeMap<(ObserverId, RealmId), AoiState>);

/// ★ THE FOLD'S MEMORY (owner, 2026-09-03: *"why do we need to look into all systems every tick?"*).
/// What the index answered for an observer, with the question it answered: where the observer stood,
/// how far its lead and its reach went, and which roster it was asked about. The answer stands until
/// the observer moved farther than the lead the question already looked ahead, its reach changed, or
/// the roster changed. A star system that never moves in the galaxy asks once and never again; a hull
/// at warp re-asks when it has flown its own lead. Deterministic: no clock, only positions.
#[derive(Resource, Debug, Default)]
pub struct AoiQueryMemo(pub(crate) BTreeMap<ObserverId, QueryMemo>);

/// One remembered index answer (see [`AoiQueryMemo`]): the LINE that was asked (its start and its
/// direction and length, in metres of the parent's frame) and what the index answered along it. The
/// line asked is longer than the line needed — twice the lead ahead — so an accelerating hull re-uses
/// the answer while the line it needs stays inside the line it asked.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct QueryMemo {
    pub(crate) from: LatticePos,
    pub(crate) span_m: DVec3,
    pub(crate) reach_m: f64,
    pub(crate) generation: u64,
    pub(crate) found: Vec<RealmId>,
}

impl QueryMemo {
    /// Does the asked line still cover the line needed now (`from` to `from + span`)? Both ends of the
    /// needed line must lie ON the asked line, within its length: no lateral drift beyond
    /// floating-point noise (a turn is a new question) and no end past the asked end.
    fn covers(&self, from: LatticePos, span_m: DVec3, tier: Tier) -> bool {
        let len2 = self.span_m.length_squared();
        let start = from.delta_m(self.from, tier);
        let end = start + span_m;
        if len2 <= 0.0 {
            return start.length() == 0.0 && span_m.length() == 0.0;
        }
        let noise = self.span_m.length() * f64::EPSILON.sqrt();
        [start, end].iter().all(|p| {
            let t = p.dot(self.span_m) / len2;
            (0.0..=1.0).contains(&t) && (*p - self.span_m * t).length() <= noise
        })
    }
}

/// One direct child's AoI state: `was_in` (acquired — for the hysteresis) + `grace_remaining` (ticks a
/// would-be release is held after the last in-range observation).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AoiState {
    pub(crate) was_in: bool,
    pub(crate) grace_remaining: u32,
}

impl AoiState {
    /// Is this (observer, child) pair inside the band right now — the latched verdict the SL7
    /// membership emit ships and the demand union reads? A READ-ONLY diagnosis accessor: the
    /// latch itself is written only by `aoi_transition`, so there is exactly one author.
    #[must_use]
    pub fn in_band(&self) -> bool {
        self.was_in
    }
}

/// The SL7/window stores bundled into ONE tuple `SystemParam` (bevy's 16-param ceiling; a mechanical
/// arity fix, destructured right back inside [`evaluate_realm_aoi`]): the children's occupancy bits
/// (pruned + folded as observers), the window registry whose membership baselines the AoI pass
/// diffs against, and (look horizon slice 3) the realm-side shared in-band verdict the up-relay's
/// interior forward gates on (§3.4.5 — written HERE, by the one fold, never derived twice). The
/// three scene stores that used to ride here — the per-live-child reflect cache, the from-above
/// holding and the observed interior outlines — died with their lanes (window lane Slice C2,
/// minor 19).
type Sl7Stores<'w> = (
    ResMut<'w, ChildLiveness>,
    ResMut<'w, OpenWindows>,
    ResMut<'w, InBandVerdict>,
    // Look horizon slice 4 — the interest byte's two ends, both consulted by the ONE fold: the
    // CHILD-side holder (TTL-pruned here; a live `1` powers the down-proxy observer) and the
    // PARENT-side per-child emission latch (the interior-band hysteresis).
    ResMut<'w, InterestHeld>,
    ResMut<'w, InterestEmitLatch>,
    // The fold's memory of its index answers (owner, 2026-09-03).
    ResMut<'w, AoiQueryMemo>,
);

/// RLM Step 2 — the demand-driven realm-lifecycle detector (the SIBLING of [`evaluate_realm_boundaries`]):
/// per tick, this shard computes which of its DIRECT children an occupant's Area-of-Interest reaches and
/// emits a [`RealmDemand`] toward the orchestrator so those child realms spin up (and self-reports its own
/// realm's emptiness so it can be torn down). This realizes the decentralized RLM policy: EVERY realm's
/// shard is the AoI authority for ITS children — no central AoI scan (HR2/HR3 generic; one loop, no
/// match-on-realm-kind). A BRANCHLESS system shim: only the two guard `else`s (both mirroring the covered
/// detector), then delegate — ALL hysteresis/predictive/emit branching lives in the monomorphic
/// [`aoi_decide`]/[`aoi_transition`]/[`aoi_min_dist`] helpers (HR5 per-monomorphization discipline).
///
/// Gated `.run_if(has_synced)` + on `RealmAuthority` + on a non-empty region set, so it is INERT (emits
/// nothing) at walk/canonical scale where the seed AoI bands are [`AoiConfig::inert`] — byte-identical.
/// Step 2 NEVER emits a parent `TearDown` (REVISION 1 R2 supersedes the §2.2 pseudocode): a child leaving
/// AoI simply STOPS being demanded (its key drops after grace); the Step-3 reconciler closure is the sole
/// kill authority.
#[allow(clippy::too_many_arguments)]
pub(crate) fn evaluate_realm_aoi(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    authority: Res<RealmAuthority>,
    regions: Res<RealmRegions>,
    ledger: Res<Placements>,
    dots: Res<Dots>,
    owned_transients: Res<OwnedTransients>,
    // The hand-offs this shard is still party to — read-only here; `process_inbound` owns the writes.
    holds: Res<HandoffHolds>,
    mut membership: ResMut<AoiMembership>,
    mut outbox: ResMut<OutboundBox>,
    // The resolved parent node (from the cadence HeadRead) — the up-lanes' relay target. `None` at a
    // root shard / before the first parent Head reply ⇒ nothing upward fires this tick.
    parent: Res<ParentRealmNode>,
    // Step 5 — the SL7/scene stores bundled into ONE tuple `SystemParam` (bevy's 16-param ceiling; a
    // mechanical arity fix, destructured right back below): the children's occupancy bits (pruned +
    // folded as observers), the per-live-child send-on-change cache, the from-above holding (folded
    // into every occupant's scene + restated onward), and the observed interior outlines (READ-ONLY —
    // `emit_realm_frames` owns their writes/prune, and it runs earlier on the same schedule).
    sl7: Sl7Stores,
    // Lane cure (finding 41) — the bit's "parent has been told" latch (the adopt-edge derivation); and the work in hand
    // that withholds the Empty self-report (ruling B91).
    self_report: SelfReport,
    // Look horizon slice 4 — the interest emission's route: the directory-attested child head
    // map the admission reads already maintain (READ-ONLY here; `process_inbound` owns the
    // writes). The byte goes direct to the child's head on the route the parent already
    // resolves — never further, never sideways, never through the orchestrator (§2 ASK B).
    child_nodes: Res<ChildRealmNodes>,
    // The driven children: their rows change every tick, so they are always visited (R8 item 1).
    driven: Res<crate::stub::authored::MovingChildren>,
    // The chain's emit-side observability: read nowhere in the sim — a counter, never a control input.
    mut stats: ResMut<StubStats>,
) {
    let (
        mut child_liveness,
        mut open_windows,
        mut verdict,
        mut interest_held,
        mut interest_latch,
        mut query_memo,
    ) = sl7;
    let (mut was_occupied, work_in_hand, pause) = self_report;
    // Authority gate (verbatim `evaluate_realm_boundaries`): a shard without its realm lease demands
    // nothing — the `realm_fence` is the emitter's authority proof carried on every demand.
    let Some(realm_fence) = authority.0 else {
        return;
    };
    // Inert until regions are planted (production through canonical scale): no children to evaluate.
    if regions.is_empty() {
        return;
    }
    // L3: `aoi_decide` names the PRIMARY realm's (`config.realm`) direct children via ONE `own_coord`.
    // For node-per-realm (the base) that is complete; a co-hosting shard's co-hosted realms' children are
    // simply not evaluated here (D-44 dormant — see `register_stub_shard`). No panic: dormant co-hosting
    // tests legitimately run this with `held_realms.len() > 1` and inert bands, emitting nothing.
    // The HEAD book — the writer ran first on this same gated schedule, so the invariant is stated.
    let head = ledger
        .0
        .head(config.realm)
        .expect("the writer authors every held anchor before the AoI pass runs");
    aoi_decide(
        &config,
        &clock,
        &regions,
        head,
        &dots,
        &owned_transients,
        &holds,
        realm_fence,
        &mut membership.0,
        &mut outbox,
        parent.0,
        &mut was_occupied.0,
        work_in_hand.0,
        pause.resumes_at(clock.local_tick),
        &mut child_liveness.0,
        &mut open_windows,
        &mut verdict.0,
        &mut interest_held,
        &mut interest_latch.0,
        &child_nodes,
        &driven,
        &mut query_memo,
        &mut stats,
    );
}

/// The monomorphic AoI decision (ALL branching HERE, HR5). PER-OBSERVER (VU S0): each occupant carries its
/// OWN acquire/grace latch keyed `(observer, child.path())`, and the child-level demand is the UNION over
/// observers ([`union_verb`]) — SpinUp the tick a child FIRST becomes demanded by anyone, KeepAlive while
/// sustained. With ZERO occupants the shard self-reports `Empty{own_coord}` (the sole occupancy authority a
/// sealed parent cannot see — Step-3 EDGE 1). Deterministic: at most ONE demand per child, emitted AFTER
/// the observer fold (occupant iteration order cannot leak into the demand set, H-2); children fold in the
/// stable seed-derived `child_placements` order.
#[allow(clippy::too_many_arguments)]
fn aoi_decide(
    config: &StubConfig,
    clock: &ClockSample,
    regions: &RealmRegions,
    book: &PlacementBook,
    dots: &Dots,
    owned: &OwnedTransients,
    // The hand-offs this shard is still party to — the subjects it has let go of but not yet seen taken
    // over. They count as present here exactly as an owned dot does (`speaks_for`). EMPTY at a disarmed
    // budget ⇒ every filter below reduces to the old ownership test.
    holds: &HandoffHolds,
    realm_fence: Fence,
    membership: &mut BTreeMap<(ObserverId, RealmId), AoiState>,
    outbox: &mut OutboundBox,
    parent_node: Option<NodeId>,
    // Lane cure (finding 41) — the "parent has been told" latch that derives the bit's adopt edge;
    // false again at every Empty self-report.
    was_occupied: &mut bool,
    // ★ Ruling B91 — a first solve that has not landed: the Empty self-report is withheld while it runs.
    work_in_hand: bool,
    // ★ F8-13 (the step 1 plan's §3.114 item 9 (f)): whether the realm's pause ended at this tick, which is a beat.
    resumes: bool,
    // Step 5 slice B — the direct children's SL7 occupancy bits: pruned here on the derived TTL,
    // then folded as one synthetic observer per FRESH bit (SL7's occupied-child proxy).
    child_liveness: &mut BTreeMap<RealmId, ChildLiveEntry>,
    // THE WINDOW LANE (§2.9 step 5): the open windows whose SL7 membership verdicts
    // this SAME fold ships — never a second AoI derivation (HR3).
    windows: &mut OpenWindows,
    // Look horizon slice 3 (§3.4.5) — the realm-side SHARED in-band verdict: the union over
    // every observer of its in-band direct children, written by THIS fold (the one AoI
    // derivation) for the up-relay's interior forward gate to read. Cleared at the
    // zero-observer return (a vacated realm forwards no interior).
    shared_verdict: &mut BTreeSet<RealmId>,
    // Look horizon slice 4 — the interest byte's two ends: the CHILD-side holder (TTL-pruned
    // here; a live `1` powers the ONE down-proxy observer) and the PARENT-side per-child
    // emission latch (the interior-band hysteresis); plus the attested child-head routes the
    // emission sends on.
    interest: &mut InterestHeld,
    interest_latch: &mut BTreeSet<RealmId>,
    child_nodes: &ChildRealmNodes,
    driven: &crate::stub::authored::MovingChildren,
    query_memo: &mut AoiQueryMemo,
    stats: &mut StubStats,
) {
    let own_coord = &config.own_coord;
    let tick = clock.universe_tick;
    let horizon_s = f64::from(config.boot_ticks_p99) * config.tick_dt_s; // F7 predictive horizon
    // The hand-off budget, read once — every `speaks_for` below asks the same question of the same clock.
    let hold_ttl = crate::stub::source_hold_ticks(config);
    let local = clock.local_tick;
    // The cell size the AoI arithmetic subtracts in. Observers and child placements are BOTH measured in
    // this shard's own ambient frame (H-1), so one tier serves every distance below.
    let own_tier = config.frame.tier();

    // Step 5 slice B — EXPIRE stale child bits on the ONE derived TTL: a child that stopped
    // heartbeating stops counting as an occupied-child observer and stops being named in any
    // verdict — all from this one prune. The TTL window bridges a lost `Unreliable` heartbeat so a
    // single missed datagram never blinks a warmed neighbourhood. Inert at walk/static (the store
    // is empty — no bit is ever received — so the prune is a no-op ⇒ byte-identical).
    let retain_ttl = retain_ttl_ticks(config);
    child_liveness.retain(|_, e| ttl_alive(e.last_seen, clock.local_tick, retain_ttl));
    // Look horizon slice 4 — the interest byte DECAYS on the same derived TTL: silence means
    // "nobody is watching" (the safe direction; §3.6 — two lost beats expire it, then the
    // teardown cooldown and grace still apply downstream).
    if interest
        .0
        .is_some_and(|e| !ttl_alive(e.seen, clock.local_tick, retain_ttl))
    {
        interest.0 = None;
    }

    // THE LANE CADENCE, resolved once per pass (lane cure, findings 41 + 0/43): the SL7 bit beats on
    // it (`bit_due`, plus the adopt edge — the same expression the shape ship uses, HR3), and the
    // admission head-reads ride it behind the same `aoi_live` gate the parent resolve uses
    // (`heads_due` — one fold, `head_reads_due`).
    let bit_due =
        crate::directory::due_this_tick(aoi_recheck_cadence(config), clock.local_tick.0) | resumes;
    let heads_due = head_reads_due(config, regions, clock);

    // VU AoI S2a-2b-i — resolve THIS realm's PARENT node. Periodically HeadRead the parent's directory
    // record so its authoritative node lands in `ParentRealmNode` (written from the reply in
    // `on_directory_reply`) — the relay target of BOTH occupant up-lanes and the up-observation lanes
    // (rows + outlines). Reuses the SAME directory HeadRead/cadence the own-realm recheck uses (HR3),
    // keyed on the parent `RealmCoord` (`lowered()`, like the directory — the boot guard rules out a
    // self-aliasing parent). Inert at walk/static: `aoi_live()` is false ⇒ `parent_headread_due`
    // returns `None` ⇒ nothing emitted.
    //
    // DELIBERATELY ABOVE THE EMPTY RETURN, and that placement is a measured fix, not a tidy-up. An
    // armed realm that holds NOBODY still authors its interior and still owes its parent the
    // observation of it — that is what lets an approaching traveller see a neighbour realm's contents
    // before ever crossing in (SL3: visibility is the spin-up trigger). This block used to sit below
    // the zero-occupant return, so a realm nobody had ever entered could not resolve its parent and
    // its whole up-observation lane stayed mute: flown 2026-08-13 as "approaching another star
    // system, its planets were not loading" — the exited system kept working only because its parent
    // node had been resolved WHILE it was occupied and stayed cached.
    // The ruler switch, slice 0: a realm with an exterior key reads THAT key (whoever authors my
    // placement is my parent); every other realm reads its lineage parent's realm key, as before.
    if let Some(key) = parent_headread_due(config, regions, clock) {
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::Directory(DirectoryOp::HeadRead { key }),
        );
    }

    // The UNIFIED direct-child placements — the HEAD book's rows joined back onto the child regions,
    // stable seed-derived Vec order — the SAME authored table the observer feed reads (H-1/H-2, no
    // reorder). Resolved BEFORE the observer fold: the SL7 child observers below stand AT these rows.
    // ★ THE PROXIES' OWN ROWS FIRST (owner ruling 2026-09-02 R8 item 1; SL9): the occupied and the
    // watched children are a small named set, and their placements are each one lookup. The full
    // candidate set is decided BELOW, from the observers this builds — the roster is never walked.
    let watched: std::collections::BTreeSet<RealmId> = windows
        .0
        .values()
        .filter_map(|held| match held.scope {
            vd_wire::session_flow::WindowScope::Child(child) => Some(child),
            vd_wire::session_flow::WindowScope::Occupants => None,
        })
        .collect();

    let proxy_rows = regions.child_rows_for(
        config.realm,
        book,
        child_liveness
            .keys()
            .copied()
            .chain(watched.iter().copied()),
    );

    // Step 5 slice B — THE SL7 OCCUPIED-CHILD PROXY, verbatim: for each of MY direct children with a
    // FRESH occupancy bit, one synthetic observer at the placement AND velocity I already author for
    // it, reaching as far as the child's own extent. Zero new data crosses: the placement and the
    // extent are mine, the bit already arrived. The child stands in for whoever is inside it; the
    // error is bounded by the child's size, which is the resolution my decision is meaningful at.
    // EMPTY at walk/static (no bit ever arrives) ⇒ byte-identical.
    // ★ AN OPEN WINDOW IS ITSELF THE DEMAND (owner ruling 2026-09-01, V1/V5). A `Child(c)` window
    // says, in the gateway's own words, "serve your picture for whoever is inside your child c".
    // Nobody opens one unless somebody is looking from inside c, and the gateway is the party that
    // actually knows — it holds the sessions. So the window is a DIRECT statement of demand, where
    // the occupancy bit is a weaker rumour of the same fact travelling by another road.
    //
    // MEASURED, and it is why this exists (2026-09-01): a player stood inside a player-built hull and
    // saw a black sky. The star system held the window, held the hull's placement, and could have
    // answered the question by geometry alone — but it never asked, because the hull's bit had not
    // arrived. 96 000 drawings reached the gateway and parked behind the empty verdict.
    //
    // BOUNDED BY OPEN WINDOWS, never by the child count (SL9): a realm with six hundred children and
    // one window builds one stand-in observer.

    // Step 5 slice B — THE SL7 OCCUPIED-CHILD PROXY: for each of MY direct children that is either
    // KNOWN OCCUPIED (a fresh bit) or WATCHED (an open window names it), one synthetic observer at the
    // placement AND velocity I already author for it, reaching as far as the child's own extent. Zero
    // new data crosses: the placement and the extent are mine, and both the bit and the window already
    // arrive. The child stands in for whoever is inside it; the error is bounded by the child's own
    // size, which is the resolution my decision is meaningful at.
    //
    // ★ THE ORIGIN SPLITS ON WHICH SIGNAL IT WAS, and that is a law, not a convenience. A byte from
    // OUTSIDE must never manufacture an occupancy fact (the bit means occupancy and nothing else), so a
    // window-derived observer is `Interest`: it drives demand and the render verdict — which is exactly
    // what a looker needs — and it never reaches the Empty self-report or the bit. A bit-derived
    // observer stays `Occupancy`, so SL7's "a live child keeps its parent alive" is untouched.
    // ONE observer per child either way: a child that is both occupied and watched is not counted twice.
    //
    // EMPTY at walk/static (no bit ever arrives, no window is ever opened) ⇒ byte-identical.
    // ★ THE LAW'S STEP (S1.9 part 3; §3.48 item 6): each observer's own travel pad is `K_SAFETY` travels of it.
    let law_step_s = config.tick_dt_s * config.time_multiplier;
    let child_observers = proxy_rows.iter().filter_map(|(region, pose)| {
        let occupied_child = child_liveness.contains_key(&region.realm);
        let watched_child = watched.contains(&region.realm);
        (occupied_child | watched_child).then(|| AoiObserver {
            id: ObserverId::Child(region.realm),
            pos: pose.pos,
            vel: pose.vel,
            reach: region.shape.circumscribed_extent(),
            outside_from_m: None,
            origin: child_observer_origin(occupied_child),
            pad_m: vd_core::geometry::travel_pad_m(pose.vel.length(), law_step_s),
        })
    });

    // Observers = durable dots this shard SPEAKS FOR — owned, or mid-hand-off — ∪ held transients (mirror
    // `evaluate_realm_boundaries`) ∪ the OCCUPIED direct children (SL7, slice B), each TAGGED with its
    // `ObserverId` + reduced to frame-local `(pos, vel, reach)` — the SAME own frame the child placements
    // use (H-1) — so the AoI distance and the observer feed measure one geometry. `reach` is the
    // observer's own physical extent, a GENERIC parameter (no observer-type branch): a point occupant
    // reaches 0 m; an occupied child reaches to its own surface, so warming errs early, never late.
    //
    // A dot mid-hand-off is counted HERE, which is what stops a realm calling itself empty while somebody is
    // still leaving it (the emptiness gate a few lines down reads this very list). It also holds the children
    // that occupant could see warm across the window, so a crossing that aborts finds its neighbourhood
    // exactly as it left it instead of re-spinning it. And an OCCUPIED CHILD is counted here too, which
    // is SL7's liveness rule made structural: no occupants AND no live child is exactly
    // `observers.is_empty()`.
    // Look horizon slice 4 (§3.4.3, THE DOWN-PROXY): a realm holding a live interest signal inserts
    // ONE synthetic observer at its OWN centre (the origin of its own frame — the one position a realm
    // lawfully has) and runs this very fold unchanged. INTEREST-derived at construction — the
    // structural cascade cap: it drives demand and the shared verdict, but never the Empty report,
    // never the bit, and never an interest emission of its own.
    //
    // ★ IT NO LONGER WAKES EVERY CHILD (slice S10, owner-approved under SL6 2026-08-26). It used to
    // carry `reach = my own extent`, so every child's distance clamped to ZERO and every band admitted
    // it — 150,000 realms woken every tick at the target census, by construction rather than by
    // accident, and unfixable by any change of loop shape.
    //
    // The signal now carries HOW FAR the looker is (`from_m`). The looker's DIRECTION is unknown by
    // law (SL2 forbids a pose crossing), so the honest distance to one of my children is the NEAREST
    // the looker could possibly be: its distance to me, less the child's distance from my centre. That
    // is computed in the pair loop below.
    //
    // The visibility test itself is the child's OWN existing band — which worldgen already derives
    // from angular size — so nothing new decides what is worth waking, and no threshold constant had
    // to cross into this crate.
    // The `own_shape` precondition is KEPT (S10) even though the reach no longer comes from it: a realm
    // that cannot state its own boundary has no business reasoning about what is inside it, and dropping
    // the guard with the reach would have been a silent behaviour change in the degenerate boot.
    let interest_proxy = interest
        .0
        .and_then(|e| e.from_m)
        .filter(|_| regions.own_shape(config.realm).is_some())
        .map(|from_m| AoiObserver {
            id: ObserverId::Interest,
            pos: LatticePos::ORIGIN,
            vel: DVec3::ZERO,
            reach: 0.0,
            outside_from_m: Some(from_m),
            origin: ObserverOrigin::Interest,
            pad_m: 0.0,
        });
    let observers: Vec<AoiObserver> = dots
        .0
        .iter()
        .filter(|(_, d)| speaks_for(holds, d, local, hold_ttl))
        .map(|(s, d)| AoiObserver {
            id: ObserverId::Dot(*s),
            pos: d.pose.pos,
            vel: d.pose.vel,
            reach: 0.0,
            outside_from_m: None,
            origin: ObserverOrigin::Occupancy,
            pad_m: vd_core::geometry::travel_pad_m(d.pose.vel.length(), law_step_s),
        })
        .chain(
            owned
                .0
                .walk()
                .filter(|(_, t)| t.status.is_held())
                .map(|(e, t)| AoiObserver {
                    id: ObserverId::Transient(*e),
                    pos: t.pose.pos,
                    vel: t.pose.vel,
                    reach: 0.0,
                    outside_from_m: None,
                    origin: ObserverOrigin::Occupancy,
                    pad_m: vd_core::geometry::travel_pad_m(t.pose.vel.length(), law_step_s),
                }),
        )
        // ★ A LOOSE THING AT REST (S1.8; the step 1 plan's §3.45 item 5) is held too: an observer at its place, and it
        // keeps its realm alive, as a moving one does. ★ WHILE IT IS AWAKE ONLY (form 2 on the owner's conditions,
        // ruling PH52; the step 1 plan's §3.83 item 2): after its dwell, with its row proven on the disk, it is dormant
        // and looks at nothing. Example: a crate beside a parked hull keeps the hull's demand for 60 s after its rest.
        .chain(owned.still().walk_awake().map(|(e, t)| AoiObserver {
            id: ObserverId::Transient(*e),
            pos: t.pose.pos,
            vel: t.pose.vel,
            reach: 0.0,
            outside_from_m: None,
            origin: ObserverOrigin::Occupancy,
            pad_m: vd_core::geometry::travel_pad_m(t.pose.vel.length(), law_step_s),
        }))
        .chain(child_observers)
        .chain(interest_proxy)
        .collect();

    // THE OCCUPANCY TRUTH (look horizon slice 4 splits it from mere list-emptiness): does this
    // realm hold occupants or a live child — the ONLY facts the Empty self-report and the SL7
    // bit may ever state? (The report is also WITHHELD while a first solve is in hand — ruling B91 —
    // which states nothing: the bit stays occupancy alone.) The interest down-proxy deliberately does NOT count: a byte from
    // outside must never manufacture an occupancy fact (SL7's bit means occupancy, nothing
    // else), so an interest-held vacated realm keeps reporting Empty — truthfully — while its
    // parent's own demand (the observer stands well inside the AoI band whenever it stands
    // inside the interior band) is what keeps it alive to serve pictures.
    //
    // ★ THE BOOK'S THINGS AT REST OCCUPY THE REALM (F5, item 4; ruling PH51; the step 1 plan's §3.81 item 4): the truth
    // reads the book too, so it does not depend on whether a thing at rest is an observer. ★ THE AWAKE ONES ONLY
    // (ruling PH52; the step 1 plan's §3.83 item 2): a realm whose things at rest are all dormant is not occupied by
    // them, and their rows bring them back when it starts again; a player is counted as before (`speaks_for`). Bitwise
    // `|` (HR5).
    let occupied = observers
        .iter()
        .any(|o| o.origin == ObserverOrigin::Occupancy)
        | owned.still().any_awake();
    // Zero-occupant self-report: this CHILD shard tells the orchestrator its OWN realm holds nobody
    // (`child == own_coord`). Fence = this shard's own realm authority over its emptiness.
    if !occupied {
        // Lane cure (finding 41): going empty re-arms the adopt edge — the NEXT occupant's first tick
        // ships the bit immediately, off-cadence, because that transition is what the bit means.
        *was_occupied = false;
        // ★ WORK IN HAND WITHHOLDS THE REPORT (ruling B91, SL7 amended): a realm whose first solve has not landed
        // stays alive by saying nothing — the reconciler keeps a live realm that is not confirmed empty.
        if !work_in_hand {
            push_demand(
                outbox,
                config.orchestrator,
                own_coord,
                own_coord.clone(),
                realm_fence,
                DemandVerb::Empty,
                tick,
                stats,
            );
        }
    }
    // Step 5 slice A — THE SL7 OCCUPANCY BIT, upward: this realm is LIVE and says so to its parent — one heartbeat,
    // presence is the bit. ★ IT STANDS ABOVE THE RETURN FOR AN EMPTY LIST OF OBSERVERS (F5, item 4; the step 1 plan's
    // §3.81 item 4): it reads the occupancy truth alone, so a realm whose only things rest beats too, whatever the
    // fold's observers are. ON THE AoI CADENCE, plus immediately at the occupancy transition (lane cure,
    // finding 41 — the rate its own contract states): `was_occupied` latches "the parent has been
    // told", so the first tick somebody is inside (an adopted crosser, a login) ships the bit at once
    // — the transition itself, derived here with no hook in any adopt path — and every later tick
    // waits for the cadence beat. The receiver's TTL is sized in cadences (`retain_ttl_ticks`), so a
    // lost datagram still only costs staleness, never a blink; the reconciler's `ancestor_close`
    // backstops liveness centrally. A shard whose parent is unresolved (the root; a lease race at
    // boot) emits nothing and keeps the edge armed — the first resolve ships the bit immediately.
    // Bitwise `|` (both operands pure, HR5).
    // Gated on the OCCUPANCY truth, not list non-emptiness (look horizon slice 4): the interest
    // down-proxy alone must never beat the bit — that would tell the parent "occupied" about a
    // realm holding nobody, and the parent's occupied-child proxy would cascade on a fiction.
    if occupied && let Some(parent) = parent_node {
        let adopt_edge = !*was_occupied;
        if bit_due | adopt_edge {
            let bit = InterShardFlow::ChildLive(vd_wire::intershard::ChildLive {
                child: own_coord.clone(),
                fence: realm_fence,
                at: tick,
            });
            outbox.push_flow(parent, MsgClass::SignalDelta, &bit);
            *was_occupied = true;
        }
    }
    if observers.is_empty() {
        // The shared verdict clears (look horizon slice 3): a vacated realm forwards no interior.
        // ★ THE WINDOWS KEEP THEIR LISTS (F8-15e part (d)): nobody looks, so nobody is judged for them
        // (`window_verdict`), and the gateway closes a window that no player needs. Before, each list was emptied here,
        // while a player who had just walked out was still drawn from it.
        shared_verdict.clear();
        return;
    }

    // VU AoI S1b — the RENDER route for each DOT observer (a player with a client): its DURABLE id + the
    // gateway to reach it. Only dots receive render deltas; held transients keep realms warm (lifecycle) but
    // have no client to draw. Each dot's LEVEL set is accumulated below and diffed into one delta per dot.
    // ★ F8-13 (the step 1 plan's §3.114 part (b)): a paused copy keeps its route, as it keeps its place among the
    // observers (`speaks_for`), so a resume takes no realm out of its window. ★ SO DOES A COPY THAT GOES ON (F8-16a, ruling
    // PH83; the step 1 plan's §3.124 item 3a, rule 3): the client draws this realm until the next computer's picture takes
    // its place, so what is in the player's range stays in range until the copy's end. Example: two friends are in the
    // galaxy, one at the edge of System 7 and one 60 km out. The first one flies in. Before, the galaxy judged the far one
    // alone from then on, and System 7 with its ships left the first one's picture for some ticks.
    let render_routes: BTreeMap<ObserverId, (AccountId, NodeId)> = dots
        .0
        .iter()
        .filter(|(_, d)| speaks_for(holds, d, local, hold_ttl))
        .map(|(s, d)| (ObserverId::Dot(*s), (d.account, d.gateway)))
        .collect();
    // THE WINDOW LANE (§2.9 step 5) — the per-observer `next_in` transitions, accumulated as IDS
    // ONLY: per DOT observer its in-band DIRECT children (the `Occupants`-window fold), per
    // OCCUPIED-CHILD observer its in-band siblings (the SL7 proxy fold — the occupied child stands
    // in for whoever is inside it). This IS the whole render output of the fold since Slice C2:
    // the verdict says WHICH realms an observer's band admits, and each realm states its own look
    // on its own window (SL3). The two OUTLINE accumulators that used to sit here — the per-dot
    // `RealmSceneDelta` push and the per-live-child `ChildSceneSet` reflect — are deleted with
    // their lanes; a parent has no business authoring what its children look like.
    // ★ THE CANDIDATES, BY LOOKUP (owner ruling 2026-09-02 R8 item 1; SL9): the children this fold
    // visits are the ones that could be in range of SOME looker, plus the ones already latched —
    // never the roster. For a looker inside, the range index is walked along the looker's lead
    // (its live position to its predicted one), dilated by the looker's own reach; for the outside
    // looker known only by distance, the radial list answers with the shell it can reach. The
    // movers and the driven are always visited (their rows change every tick); a child with a live
    // latch, a live bit, an open window or an interest latch is always visited so it can release.
    // MEASURED before this existed: the galaxy visited 279,380 children per tick, 1.9 s of a 20 ms
    // budget, for one occupant who could reach one of them.
    let mut candidates: BTreeSet<RealmId> = regions.moving_children_of(config.realm, driven);
    candidates.extend(membership.keys().map(|(_, child)| *child));
    candidates.extend(child_liveness.keys().copied());
    candidates.extend(watched.iter().copied());
    candidates.extend(interest_latch.iter().copied());
    let mut found: Vec<RealmId> = Vec::new();
    let generation = regions.roster_generation();
    // ★ ONE LOOKUP A MEMORY (S1.8's timing reading, the step 1 plan §3.47; the track's decision under PH30): the
    // memory keeps the observers of this tick. A walk of every observer for each memory cost n² a tick: 2 400 loose
    // things at rest added 2.1 ms to the star system's tick. The set gives the same memories in n·log n.
    let ids: BTreeSet<ObserverId> = observers.iter().map(|o| o.id).collect();
    query_memo.0.retain(|id, _| ids.contains(id));
    for o in &observers {
        match o.outside_from_m {
            Some(d_out) => candidates.extend(regions.children_reachable_from_outside(d_out)),
            None => {
                // The lead the distance rule reads: live position to the predicted one, and the
                // looker's own reach on both ends (a proxy stands for occupants out to its surface).
                let lead = o.vel * horizon_s;
                let lead_m = lead.length();
                let reach = if lead_m > 0.0 {
                    lead.normalize() * o.reach
                } else {
                    DVec3::ZERO
                };
                // The line NEEDED now: the looker's own reach behind, the lead and the reach ahead.
                let need_from = o.pos.translated(-reach, own_tier);
                let need_span = lead + reach * 2.0;
                // THE MEMORY: the last answer stands while the line it asked still covers the line
                // needed, with the same reach, on the same roster.
                let remembered = query_memo.0.get(&o.id).filter(|m| {
                    (m.generation == generation)
                        & (m.reach_m == o.reach)
                        & m.covers(need_from, need_span, own_tier)
                });
                if let Some(m) = remembered {
                    stats.aoi_queries_reused += 1;
                    candidates.extend(m.found.iter().copied());
                    continue;
                }
                // Ask for TWICE the lead ahead, so the answer outlives the acceleration: the hull
                // re-asks once it has flown its lead, or when it turns.
                let ask_span = lead * 2.0 + reach * 2.0;
                found.clear();
                regions.aoi_index().candidates_segment(
                    need_from,
                    need_from.translated(ask_span, own_tier),
                    own_tier,
                    &mut found,
                );
                stats.aoi_queries_run += 1;
                candidates.extend(found.iter().copied());
                query_memo.0.insert(
                    o.id,
                    QueryMemo {
                        from: need_from,
                        span_m: ask_span,
                        reach_m: o.reach,
                        generation,
                        found: found.clone(),
                    },
                );
            }
        }
    }
    // A store that never named this realm has no index (a fixture, or a boot that forgot): the
    // fold walks the roster as it always did, and COUNTS it, so a full walk in production is a
    // number on the diagnosis surface and never a silence.
    let placements = if regions.indexes_children_of(config.realm) {
        regions.child_rows_for(config.realm, book, candidates.iter().copied())
    } else {
        stats.aoi_full_walks += 1;
        regions.child_rows(config.realm, book)
    };
    stats.aoi_candidates_visited = placements.len() as u64;
    stats.aoi_membership_rows = membership.len() as u64;
    stats.aoi_liveness_rows = child_liveness.len() as u64;
    stats.aoi_latch_rows = interest_latch.len() as u64;
    stats.aoi_windows_open = windows.0.len() as u64;
    stats.aoi_observers = observers.len() as u64;

    let mut in_band: BTreeMap<ObserverId, BTreeSet<RealmId>> = BTreeMap::new();
    // Look horizon slice 3 (§3.4.5) — the SHARED verdict accumulator: the union over EVERY
    // observer (a dot, a held transient, an occupied child) of its in-band children this tick.
    // Same transitions, same bands, same grace as the demand — read, never re-derived.
    let mut fold_verdict: BTreeSet<RealmId> = BTreeSet::new();

    let mut live_keys = BTreeSet::<(ObserverId, RealmId)>::new();
    // Look horizon slice 4 — the children seen this pass (the interest latch's evict set).
    let mut live_realms = BTreeSet::<RealmId>::new();
    for (region, pose) in &placements {
        // ★ A SHIP IS NO LONGER SKIPPED HERE (2026-09-01). This lane excluded a ship child and counted
        // it, because a ship had no lineage to demand or draw by. It has one now, so the skip became
        // unreachable and is deleted — a ship takes part in the interest fold exactly like a planet,
        // which is what has to be true before anybody can see one.
        let level = region_level(region);
        let child_coord = own_coord.child(level);
        live_realms.insert(region.realm);
        let child_pos = pose.pos; // own frame (== the placements' frame), carried WHOLE

        // Was the child kept-alive by ANY observer at tick START (its acquire latch held)? — the input to
        // the SpinUp-vs-KeepAlive union split, read BEFORE this tick's latch updates.
        let was_demanded = observers.iter().any(|o| {
            membership
                .get(&(o.id, region.realm))
                .is_some_and(|s| s.was_in)
        });
        // Fold each observer's own hysteresis machine; a child is demanded THIS tick iff ANY observer's
        // machine keeps it live (SpinUp | KeepAlive).
        let mut now_demanded = false;
        // Look horizon slice 4 — the interest emission's input: the LEAST distance from any
        // OCCUPANCY-derived observer to this child (the cascade cap at the source: the
        // interest-derived down-proxy never produces interest for the next level down) —
        // EXCLUDING the child's OWN occupied-child proxy. The byte exists to make "something
        // OUTSIDE may be looking in" representable (Q1's exact sentence); a child's own proxy
        // stands FOR its occupants, who are INSIDE — the child already holds them and already
        // wakes its own interior for them. Without this exclusion the chain is measured
        // unlawful (flown as the warp gate's red, 2026-08-17): the universe flags its occupied
        // galaxy, the galaxy's down-proxy reaches its own full 12.5 km extent, and EVERY star
        // system wakes — the exact "wake every interior" alternative §2 ASK B priced and
        // rejected. Occupants, transients and OTHER children's proxies still produce interest
        // (SL7's sibling-warming stays). Bitwise `&` (both operands pure, HR5).
        let mut interest_min_dist = f64::INFINITY;
        // ★ ONE RADIUS, TWO JOBS (owner ruling 2026-08-29). Did ANY looker put this child inside the
        // child's OWN band? That single verdict now decides BOTH whether to wake the child and
        // whether to tell it a looker is near. There is no second band to derive and no second
        // threshold to keep in step.
        let mut any_in_band = false;
        for o in &observers {
            let key = (o.id, region.realm);
            live_keys.insert(key);
            // The observer's own extent SHORTENS the distance (never below zero): an occupied child
            // reaches to its own surface, so it warms a sibling as soon as any of its occupants
            // could be that close — the SL7 error bound made operational (warm early, never late).
            let raw = occupant_child_dist(o.pos, o.vel, child_pos, own_tier, horizon_s);
            let dist = match o.outside_from_m {
                // THE LOOKER IS OUTSIDE THIS REALM, and its direction is unknown by law. `raw` is how
                // far this child sits from my centre; `d_out` is how far the looker sits from my
                // centre. The nearest the two could be is the difference — the conservative reading,
                // which over-wakes and never under-wakes.
                Some(d_out) => (d_out - raw).max(0.0),
                None => (raw - o.reach).max(0.0),
            };
            // ★ NO DEPTH CAP (owner ruling 2026-08-29; SL7 — "no depth or hop count anywhere").
            // This also required `origin == Occupancy`, which stopped the distance after ONE hop: a
            // realm woken by a message could never pass the message on. A city could wake its
            // districts and a district could then wake nothing, so the reach was a fixed two levels
            // — a hop count, written as a predicate.
            //
            // Depth now limits ITSELF, because each level tests the child's own radius and radii
            // shrink inward. A player in orbit reaches a city; the room inside a building is out of
            // range on its own merits, not because something counted hops.
            //
            // THE ONE EXCLUSION THAT STAYS is the child's OWN occupied-child proxy. That one was
            // MEASURED (the warp gate's red, 2026-08-17): without it the universe flags its occupied
            // galaxy, the galaxy's own proxy reaches its full extent, and EVERY star system wakes.
            // A child's own proxy stands for occupants who are INSIDE it — it already wakes itself
            // for them, and the message exists to say "something OUTSIDE may be looking in".
            if o.id != ObserverId::Child(region.realm) {
                interest_min_dist = interest_min_dist.min(dist);
            }
            let state = membership.get(&key).copied().unwrap_or_default();
            // ★ EACH OBSERVER'S OWN TRAVEL WIDENS THE RELEASE SIDE (S1.9 part 3; the physics track's step 1 plan §3.48
            // item 6): a player, a loose thing, an occupied child at the velocity this realm authors for it, in place of
            // the server's one speed. The world's baked pad stays the floor, so no child is released earlier than before.
            let now_in = region.aoi.in_range_padded(state.was_in, dist, o.pad_m);
            let (verb, next) = aoi_transition(state, now_in, region.aoi.grace_ticks());
            if matches!(verb, Some(DemandVerb::SpinUp | DemandVerb::KeepAlive)) {
                now_demanded = true;
            }
            // THE VERDICT rides the SAME per-observer band membership as the demand (no new AoI
            // math, HR3): a child is ADMITTED for this observer iff it is in-AoI this tick
            // (`next_in` — the grace latch holds it true across a passed realm's whole grace
            // window, so no flicker). Render and demand read the SAME transition on the SAME
            // band. Only a DOT observer (a client this shard hosts) has a window to be told; a
            // PROXY occupant (or held transient) runs the AoI/latch math above but names nobody
            // here — it warms the sibling (demand) without a mis-routed verdict. Bitwise `&` (not
            // `&&`): both operands are pure bools, and a short-circuit would leave the RHS a
            // region HR5 can never cover from the false-LHS side (the discipline
            // `AoiConfig::in_range` and every AoI fold here use).
            let next_in = next.is_some_and(|s| s.was_in);
            // Look horizon slice 3 (§3.4.5): ANY observer's in-band child joins the shared
            // verdict — the up-relay's interior forward gate.
            if next_in {
                fold_verdict.insert(region.realm);
                any_in_band = true;
            }
            if render_routes.contains_key(&o.id) & next_in {
                in_band.entry(o.id).or_default().insert(region.realm);
            }
            // The OCCUPIED CHILD's own in-range set (SL7: the child stands in for its occupants,
            // at the placement this shard authored for it) — the `Child`-scope window's verdict,
            // shared by every observer under that child.
            if let ObserverId::Child(_) = o.id
                && next_in
            {
                in_band.entry(o.id).or_default().insert(region.realm);
            }
            match next {
                Some(s) => {
                    membership.insert(key, s);
                }
                None => {
                    membership.remove(&key);
                }
            }
        }
        // ONE demand per child = the observer union (deterministic — independent of observer order).
        let verb = union_verb(was_demanded, now_demanded);
        if let Some(v) = verb {
            debug_assert!(
                v != DemandVerb::TearDown,
                "Step 2 never emits parent TearDown — the Step-3 closure is the sole kill authority (M-1)"
            );
            push_demand(
                outbox,
                config.orchestrator,
                own_coord,
                child_coord.clone(),
                realm_fence,
                v,
                tick,
                stats,
            );
        }
        // Lane cure (findings 0/43, up half) — EAGER admission pre-resolve: on the same cadence as the
        // parent head-read (one `head_reads_due`, HR3), read the directory head of every child this
        // shard is currently DEMANDING or holds a LIVE BIT for. Eager-for-demanded is what makes
        // fail-closed free: the head resolves DURING the spin-up boot window, so it is in hand before
        // the child's first bit arrives — zero added spin-up-to-visible latency — and the read count is
        // bounded by in-band children, never roster size. The lazy re-read armed by an unattested bit
        // (`retain_child_live`) is the re-home backstop (D-RLM-6 mechanism C). Bitwise `|`/`&` (HR5).
        if heads_due & (verb.is_some() | child_liveness.contains_key(&region.realm)) {
            outbox.push_flow(
                config.orchestrator,
                MsgClass::Saga,
                &InterShardFlow::Directory(DirectoryOp::HeadRead {
                    key: DirectoryKey::Realm(region.realm),
                }),
            );
        }
        // Look horizon slice 4 — THE INTEREST EMISSION (§2 ASK B / §3.4.2 coarse): is this
        // direct child's interior worth waking, judged from the placement this realm authors
        // and the child's boot-derived interior band? One byte, to the child's attested head,
        // on the AoI beat (plus the rising edge), an explicit 0 on the falling edge.
        emit_realm_interest(
            any_in_band,
            region.realm,
            &child_coord,
            child_nodes.0.get(&region.realm),
            interest_min_dist,
            bit_due,
            interest_latch,
            realm_fence,
            tick,
            outbox,
            stats,
        );
    }
    // Evict interest latches for children no longer on the roster (mirrors `retain_live`).
    interest_latch.retain(|r| live_realms.contains(r));
    // THE WINDOW LANE (§2.9 step 5): ship each open window its SL7 membership verdict — the fold
    // above, diffed per window against what THAT window was already told (ids only; the receiver
    // never re-derives AoI). Hysteresis, bands, grace and the demand path are untouched: this
    // reads the verdict, it never makes one.
    //
    // THIS IS THE WHOLE OF WHAT A PARENT SAYS ABOUT ITS CHILDREN'S VISIBILITY, and it is a list of
    // names. Two lanes used to leave from here as well — a per-dot push of the OUTLINES in band,
    // and a per-live-child reflect of the surroundings DOWN into that child's process. Both are
    // deleted (window lane Slice C2, minor 19). The first made a parent the author of its
    // children's look, which is SL3's own violation; the second was the one message that could
    // tell a realm about itself, and its SL1 self-placement filter retires WITH it by the owner's
    // Q3 amendment (2026-08-16, docs/design/window_lane.md §5 RULINGS) — no realm-inbound message
    // type carries a placement at all now, which is strictly stronger than filtering one lane.
    // Look horizon slice 3 (§3.4.5): publish this tick's shared verdict for the up-relay's
    // interior forward gate (the emitter reads it next tick — one tick of staleness the band's
    // own hysteresis absorbs).
    *shared_verdict = fold_verdict;
    emit_window_membership(windows, &ids, &render_routes, &in_band, outbox, stats);
    // THE OCCUPANT UP-RELAY IS GONE (Step 5 slice D), and what replaced it is already above: the ONE
    // occupancy bit (SL7 verbatim — emitted at this function's non-empty gate) is everything a parent
    // may know about who is inside, and the occupied-child observer fold is how it warms a
    // traveller's next neighbourhood without a single pose ever crossing a realm boundary again (SL2
    // restored on this lane). A dot mid-hand-off keeps its parent's interest through `speaks_for` —
    // it counts at the Empty gate, so the bit keeps beating while somebody is still leaving.
    //
    // Evict any (observer, child) pair no longer live (an observer that left OR a child dropped from
    // the roster) — the DRY primitive, keyed by `(ObserverId, RealmId)`.
    retain_live(membership, &live_keys);
}

/// The effective AoI distance from ONE occupant to `child_pos`: the LESSER of the live distance and the F7
/// predictive distance (`occ_pos + occ_vel·horizon_s`) — so a fast occupant demands spin-up BEFORE it
/// arrives (boot latency masked). A STATIC occupant has `vel == 0` ⇒ `pred == live` ⇒ no predictive term.
/// Straight-line (monomorphic, HR5); the cross-observer UNION now lives in [`aoi_decide`]/[`union_verb`].
///
/// BOTH ENDPOINTS ARE POSITIONS, and the ONE way to turn two positions into metres is `delta_m` — the
/// exact-integer subtraction, the same rule the containment decision was corrected to in a35c294. They
/// used to arrive here as bare metre triples, which silently discarded each one's whole-number part: from
/// a player's first input the integrator folds their position into that part, so every occupant measured
/// as standing at their realm's origin and the entire demand loop stopped depending on where anyone was.
/// Which signal built this child's stand-in observer, and therefore what it is allowed to state.
///
/// A FRESH OCCUPANCY BIT is a fact the child itself reported about its own people, so it counts as
/// occupancy: it keeps this realm alive and it feeds the Empty self-report. AN OPEN WINDOW is a byte
/// from outside asking to look in — it drives demand and the render verdict, and it must NEVER make
/// this realm claim somebody is inside it (owner ruling 2026-09-01 V5; the same reason the interest
/// down-proxy has never counted).
fn child_observer_origin(occupied_child: bool) -> ObserverOrigin {
    if occupied_child {
        ObserverOrigin::Occupancy
    } else {
        ObserverOrigin::Interest
    }
}

pub(crate) fn occupant_child_dist(
    occ_pos: LatticePos,
    occ_vel: DVec3,
    child_pos: LatticePos,
    tier: Tier,
    horizon_s: f64,
) -> f64 {
    let to_child = child_pos.delta_m(occ_pos, tier);
    let live = to_child.length();
    let pred = (to_child - occ_vel * horizon_s).length();
    live.min(pred)
}

/// The child-level demand verb = the UNION over observers of the per-observer hysteresis machines.
/// `was` = any observer kept the child demanded at tick start; `now` = any observer keeps it demanded this
/// tick. SpinUp the tick a child FIRST becomes demanded by anyone, KeepAlive while sustained, nothing when
/// no observer wants it. The Step-3 reconciler folds SpinUp and KeepAlive IDENTICALLY (`refresh_demand`);
/// the split preserves the single-observer byte-shape (one occupant ⇒ exactly today's SpinUp→KeepAlive).
/// Monomorphic, every arm a covered region (HR5).
pub(crate) fn union_verb(was: bool, now: bool) -> Option<DemandVerb> {
    match (was, now) {
        (false, true) => Some(DemandVerb::SpinUp),
        (true, true) => Some(DemandVerb::KeepAlive),
        (_, false) => None,
    }
}

/// The per-child hysteresis + grace state machine (ALL of it monomorphic — each arm a covered region,
/// HR5). Returns `(verb_to_emit, next_state)`. Step 2 NEVER returns `TearDown`: a child leaving range
/// holds for `grace_ticks` (emitting `KeepAlive`), then drops its key and emits NOTHING — the Step-3
/// reconciler closure tears it down (M-1, REVISION 1 R2 supersedes the §2.2 pseudocode).
pub(crate) fn aoi_transition(
    state: AoiState,
    now_in: bool,
    grace_ticks: u32,
) -> (Option<DemandVerb>, Option<AoiState>) {
    match (state.was_in, now_in) {
        (false, true) => (
            Some(DemandVerb::SpinUp),
            Some(AoiState {
                was_in: true,
                grace_remaining: grace_ticks,
            }),
        ),
        (true, true) => (
            Some(DemandVerb::KeepAlive),
            Some(AoiState {
                was_in: true,
                grace_remaining: grace_ticks,
            }),
        ),
        (true, false) => {
            if state.grace_remaining > 0 {
                (
                    Some(DemandVerb::KeepAlive),
                    Some(AoiState {
                        was_in: true,
                        grace_remaining: state.grace_remaining - 1,
                    }),
                )
            } else {
                (None, None) // drop the key; NO TearDown
            }
        }
        (false, false) => (None, None),
    }
}

/// Emit ONE [`RealmDemand`] toward the orchestrator (the RLM emit seam). Rides `MsgClass::Saga` (Reliable)
/// so the side-effecting-flow guard passes; `push_flow` defaults `Ephemeral`, which is CORRECT — a
/// `RealmDemand` is `ReDriven` (self-heals on the next re-assertion), NOT producer-less-reliable, so the
/// durability guard passes.
///
/// THE ONE STRUCTURAL GATE ON WHAT A DEMAND MAY NAME (lane cure, finding 37 — L-3: a realm speaks about
/// itself or a direct child, never upward). SL7 allows a shard exactly two demand shapes: its OWN realm
/// (the Empty self-report) and a DIRECT CHILD (the AoI union). Anything else — above all a crossing
/// dest that is this shard's PARENT on an outward hand-off — is refused HERE, counted, one place (HR3).
/// The parent needs no upward demand to stay alive: while the hand-off latch stands the source still
/// speaks for the departing occupant (`speaks_for`), so it never reports `Empty`, arm B of
/// `desired_alive` holds it, and `ancestor_close` pulls its whole chain — measured by the return-
/// crossing gate, not argued. Monomorphic; bitwise `|` (both shape tests are pure and covered, HR5).
///
/// The wire field is named `parent_fence` but carries the EMITTER's authority fence: the PARENT's realm
/// fence for SpinUp/KeepAlive (proving authority over the child), the CHILD-shard's own realm fence for
/// Empty (its authority over its own emptiness). Step 3 keys the Empty idempotency on `parent_fence`
/// accordingly (`IdempotencyKey::FencedKey`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn push_demand(
    outbox: &mut OutboundBox,
    orch: NodeId,
    own: &RealmCoord,
    child: RealmCoord,
    fence: Fence,
    verb: DemandVerb,
    tick: UniverseTick,
    stats: &mut StubStats,
) {
    let names_self = child == *own;
    let names_direct_child = child.parent().as_ref() == Some(own);
    if !(names_self | names_direct_child) {
        stats.demand_refused_not_own_or_child += 1;
        tracing::warn!(
            named = %child.lowered(),
            own = %own.lowered(),
            ?verb,
            "demand refused: a shard demands only itself or a direct child (SL7)",
        );
        return;
    }
    // ★ SAY WHO IS WOKEN (2026-09-02). A spin-up is the rare edge of the fold — once per child per
    // acquisition, never per tick — and it is the one line that separates "the parent never asked
    // for this child" from "the orchestrator never launched it". A hull forty metres from a player
    // was not launched on the first run of the world-from-inside gate, and nothing on either side
    // said which of the two it was. The keep-alive stays silent: it beats twice a second per child.
    if verb == DemandVerb::SpinUp {
        tracing::info!(child = %child.lowered(), "demanding a child into existence — SpinUp");
    }
    outbox.push_flow(
        orch,
        MsgClass::Saga,
        &InterShardFlow::RealmDemand(RealmDemand {
            child,
            parent_fence: fence,
            verb,
            universe_tick: tick,
        }),
    );
}

/// Step 5 slice A — upsert a direct child's SL7 occupancy bit. Mis-routes drop by the same
/// `lowered()` compare every up-lane uses (the child's PARENT link must be this realm); an UNATTESTED
/// sender drops fail-closed (findings 0/43: the directory head is the admission authority — the stored
/// `home` route is believed only once attested) and arms a lazy head re-read (D-RLM-6 mechanism C, the
/// re-home backstop; the eager cadence read normally resolves during the spin-up boot window); a stale
/// `(fence, at)` never regresses a fresher entry (a deposed incarnation's heartbeat is rejected);
/// `last_seen` is the local-tick TTL base every retained store in this file prunes on. This is what
/// bounds the ZOMBIE window deterministically: a deposed child still beating fails the head compare, its
/// `home` is never refreshed, and the entry TTLs out independent of the child.
#[allow(clippy::too_many_arguments)]
pub(crate) fn retain_child_live(
    store: &mut ChildLiveness,
    config: &StubConfig,
    cl: vd_wire::intershard::ChildLive,
    now: TickId,
    home: NodeId,
    (child_nodes, owed): (&ChildRealmNodes, &mut crate::stub::lineage::LineageOwed),
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let child = cl.child.lowered();
    let parent_ok = cl.child.parent().map(|p| p.lowered()) == Some(config.realm);
    if !parent_ok {
        stats.child_live_misrouted += 1;
        // ★ F8-5, PART (c) (ruling PH69; the step 1 plan's §3.99 item 4): a misrouted bit of a child that this realm
        // owes its lineage reads the child's realm head, and the reply states the lineage again.
        crate::stub::lineage::read_if_owed(child, config, owed, stats, outbox);
        return;
    }
    if child_nodes.0.get(&child) != Some(&home) {
        stats.child_live_unattested += 1;
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::Directory(DirectoryOp::HeadRead {
                key: DirectoryKey::Realm(child),
            }),
        );
        return;
    }
    let fresh = store
        .0
        .get(&child)
        .is_none_or(|held| (cl.fence, cl.at) >= (held.fence, held.at));
    if !fresh {
        stats.child_live_stale += 1;
        return;
    }
    stats.child_live_received += 1;
    store.0.insert(
        child,
        ChildLiveEntry {
            home,
            fence: cl.fence,
            at: cl.at,
            last_seen: now,
        },
    );
}

#[cfg(test)]
mod tests {
    use super::QueryMemo;
    use vd_core::glam::DVec3;
    use vd_core::pose::{LatticePos, Tier};

    /// The remembered question, asked from the origin, one hundred metres along X.
    fn memo(span_m: DVec3) -> QueryMemo {
        QueryMemo {
            from: LatticePos::ORIGIN,
            span_m,
            reach_m: 0.0,
            generation: 0,
            found: Vec::new(),
        }
    }

    /// A hull flying straight ahead re-uses the answer while the line it needs stays inside the line
    /// it asked about.
    ///
    /// Example: the star system asked its index which children lie along the hull's next hundred
    /// metres. One tick later the hull needs only the next fifty, from the same spot and in the same
    /// direction. That line lies on the asked line and stops short of its end, so the memory stands
    /// and the index is not asked again.
    #[test]
    fn a_shorter_line_along_the_asked_line_is_still_covered() {
        let m = memo(DVec3::new(100.0, 0.0, 0.0));
        assert!(m.covers(LatticePos::ORIGIN, DVec3::new(50.0, 0.0, 0.0), Tier::Fine));
        // Starting part way along the asked line, and ending exactly at its end, is covered too.
        assert!(m.covers(
            LatticePos::from_metres(DVec3::new(25.0, 0.0, 0.0), Tier::Fine),
            DVec3::new(75.0, 0.0, 0.0),
            Tier::Fine,
        ));
    }

    /// A hull that has flown past the end of the asked line must ask again.
    ///
    /// Example: the star system asked about the next hundred metres. The hull now needs two hundred,
    /// so its far end lies beyond the asked end and the index has never been asked about that stretch.
    /// The memory is refused and the question is put again.
    #[test]
    fn a_line_reaching_past_the_asked_end_is_not_covered() {
        let m = memo(DVec3::new(100.0, 0.0, 0.0));
        assert!(!m.covers(LatticePos::ORIGIN, DVec3::new(200.0, 0.0, 0.0), Tier::Fine));
    }

    /// A hull that turned must ask again, even when the new line is short.
    ///
    /// Example: the star system asked along X. The pilot turns and the hull now needs a line along Y.
    /// Every point of that line is off the asked line, so nothing about it was ever answered and the
    /// memory is refused. A turn is a new question.
    #[test]
    fn a_line_that_drifts_sideways_off_the_asked_line_is_not_covered() {
        let m = memo(DVec3::new(100.0, 0.0, 0.0));
        assert!(!m.covers(LatticePos::ORIGIN, DVec3::new(0.0, 50.0, 0.0), Tier::Fine));
    }

    /// A standing observer asked about a point, and stays covered only while it does not move.
    ///
    /// Example: a star system that never moves in the galaxy asks once, with no lead and no reach, and
    /// never asks again. The moment it needs any span at all, or stands anywhere else, the memory
    /// stops covering the question.
    #[test]
    fn a_question_with_no_length_covers_only_the_very_same_point() {
        let m = memo(DVec3::ZERO);
        assert!(m.covers(LatticePos::ORIGIN, DVec3::ZERO, Tier::Fine));
        assert!(!m.covers(LatticePos::ORIGIN, DVec3::new(1.0, 0.0, 0.0), Tier::Fine));
        assert!(!m.covers(
            LatticePos::from_metres(DVec3::new(1.0, 0.0, 0.0), Tier::Fine),
            DVec3::ZERO,
            Tier::Fine,
        ));
    }
}
