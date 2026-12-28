//! THE RETAINED GHOST: a dot this shard no longer owns but still draws, and the band that ends it.
//!
//! Owns: the destination-side registry of who retains a ghost of an entity we own, the source-side
//! lifecycle arms that spawn and despawn one, and the band-exit sweep that tears the pairing down
//! once the subject has travelled clear of the boundary it crossed.
//!
//! Does NOT own: the ghost's pose. Since the fed-ghost lane died there is exactly one pose truth —
//! the dot itself — and this module holds distances read live from it, never a copy. The overlap
//! band is also the retained skeleton the cross-boundary collision seam will hang off; it carries no
//! collision behaviour today and states so rather than pretending.
//!
//! ★ THE COPY FOLLOWS THE THING'S OWN MOTION (the physics track's S1.9 part 3; the step 1 plan's §3.48 items 3–5): the
//! copy's edge is the thing's distance from the place it crossed when its realm's law first states its reach, plus that
//! reach — never one speed for the whole server. The owner that leaves ends its copy. A delete removes only the copy of
//! its own crossing, and never a copy that a return crossing landed on.
//!
//! **Example.** A player with the login suit walks at 1.4 m/s out of an area on the home planet into the planet's realm.
//! The planet's law states that the player can go 11.3 m in the next 20 steps, so the area's node keeps its copy of the
//! player until the player is 11.3 m past the place it crossed. A player that logs out there ends its copy at once.

use super::stale::{SourceHolds, ends_at_the_new_owners_word};
use super::{
    Dot, Dots, HoldRole, Placements, RealmRegions, RequestInFlight, StubConfig, StubStats,
    note_delete, note_take_over, push_entity_removed, stands_past_its_line_m,
};
use crate::authority::Authority;
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, OutboundBox};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::BTreeMap;
use vd_core::pose::{FrameRef, LatticePos, StampedPose};
use vd_core::{EntityId, Fence, NodeId, SessionId};
use vd_wire::intershard::{GhostFlow, InterShardFlow};

/// One ghost-neighbor this shard registered at promote (1d.5b.3b → slice F): the node that RETAINS
/// a ghost dot of an entity we OWN. Since slice F no pose is ever fed to it — the entry exists only
/// to drive the band-exit `Despawn` (and it is the P5 cross-boundary collision seam's retained
/// skeleton). Holds NO pose/authority — distances are read LIVE from the owned `Dot` (FG-2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GhostNeighbor {
    /// The node hosting the ghost (the transfer SOURCE in 1d.5b.3b; any band-neighbor at P-band).
    pub source: NodeId,
    /// The boundary ANCHOR (1d.5b.3c): the fixed pose POSITION at which the entity crossed into this
    /// realm, captured once at promote. The dest measures the owned entity's distance from here each
    /// tick; when it exits the overlap band the dest Despawns the ghost (band-exit). IMMUTABLE
    /// bookkeeping — a reference point, NEVER a live pose (FG-2: the live pose is read from the `Dot`).
    /// Interim: a local-boundary approximation (the stub has no realm-center/SOI geometry); the real
    /// SOI band anchors at the realm center (`for_planet_soi`/`for_system_soi`, P4/P5).
    ///
    /// A POSITION, kept whole. It was a bare metre triple, and the distance from it was taken against
    /// another bare triple — so once the integrator began folding a position's whole-number part out, both
    /// terms were sub-millimetre remainders, the walk from here measured ~0 forever, and the ghost this
    /// anchor exists to retire could never be retired.
    pub anchor: LatticePos,
    /// ★ THE SESSION OF THE DOT THAT THE COPY MIRRORS (S1.9 part 3; the step 1 plan's §3.48 item 3): the sweep finds the
    /// dot by it, one lookup, never a walk over all the dots.
    pub session: SessionId,
    /// ★ THE PROMOTE'S FENCE (§3.48 items 3 and 4): the delete carries it, so it removes the copy of this crossing only.
    pub fence: Fence,
    /// ★ THE COPY'S EDGE, metres from the anchor (§3.48 item 3): fixed once, at the first sweep where the dot states its
    /// reach — its distance from the anchor then (the gap's catch-up) plus that reach. `None` until then.
    pub edge_m: Option<f64>,
    /// ★ THE SEAM THAT THE THING CROSSED (F8-8, N4; ruling PH78; the step 1 plan's §3.108 item 3 (b)): the frame that its
    /// record came in. The first watch reads there how far past the line the thing stands, and ends the copy where that
    /// passes the reach that the thing states ([`watch_copy`]). `None` where no record came.
    pub seam: Option<FrameRef>,
}

/// DEST-side ghost FEED registry (1d.5b.3b): for each entity this shard OWNS, the ghost-host
/// neighbor(s) to feed `GhostFlow::Delta`. Populated by the relocated promote (`on_saga_promote`)
/// in 1d.5b.3b — the dest, on becoming owner, registers the transfer source as a ghost-host. The
/// SAME machinery serves the future band-driven multi-neighbor ghost (the owner fans `Delta` to
/// every overlap neighbor — the registration generalizes to a neighbor SET, an additive extension).
/// Torn down on band-exit `Despawn` (1d.5b.3c).
///
/// ★ ONE ENTRY FOR EACH COPY (F7-5; the step 1 plan's §3.97 item 3): the key is the thing and the node that keeps the
/// copy. A promote or a re-home from another node adds its entry beside the older ones, and each entry ends its own
/// copy by its own edge and fence. A node keeps at most one dot of a thing, so a promote or a re-home from the same
/// node replaces that node's entry (its copy is the same dot at a newer fence). Read and write the book by its calls
/// ([`Self::register`], [`Self::get`], [`Self::of`], [`Self::of_mut`]), so the key's rule stays in one place.
///
/// **Example.** A player walks out of a berthed hull's realm into System 7, steps out into the galaxy and comes back
/// into System 7 at once. System 7 keeps two entries of the player: the hull's copy and the galaxy's copy. Each one
/// ends at its own edge, or when the player logs out.
#[derive(Resource, Debug, Default)]
pub struct GhostColliderRegistration(pub BTreeMap<(EntityId, NodeId), GhostNeighbor>);

impl GhostColliderRegistration {
    /// ★ F7-5: adds the entry of the copy that `neighbor.source` keeps of `entity`. It replaces only the entry of the
    /// same node: that node's copy is the same dot at a newer fence.
    pub fn register(&mut self, entity: EntityId, neighbor: GhostNeighbor) {
        self.0.insert((entity, neighbor.source), neighbor);
    }

    /// ★ F7-5: the entry of the copy that `source` keeps of `entity`, if any.
    #[must_use]
    pub fn get(&self, entity: EntityId, source: NodeId) -> Option<&GhostNeighbor> {
        self.0.get(&(entity, source))
    }

    /// ★ F7-5: each entry of `entity`, in the order of their nodes: one range of the book, no walk over other things.
    pub fn of(&self, entity: EntityId) -> impl Iterator<Item = &GhostNeighbor> {
        self.0
            .range(Self::span(entity))
            .map(|(_, neighbor)| neighbor)
    }

    /// ★ F7-5: each entry of `entity`, to change (the join moves their session): one range, as [`Self::of`].
    pub fn of_mut(&mut self, entity: EntityId) -> impl Iterator<Item = &mut GhostNeighbor> {
        self.0
            .range_mut(Self::span(entity))
            .map(|(_, neighbor)| neighbor)
    }

    /// The keys of one thing: each node, from the least to the greatest.
    fn span(entity: EntityId) -> std::ops::RangeInclusive<(EntityId, NodeId)> {
        (entity, NodeId(u64::MIN))..=(entity, NodeId(u64::MAX))
    }
}

/// SOURCE-side ghost lifecycle consumer (1d.5b.3b → slice F): the dest (new owner) drives
/// `GhostFlow` to this shard (the ghost-host) — `SpawnV2` is the pose-free take-over proof (the hold
/// ends [`crate::stub::COPY_TICKS`] later, at the prune, which stops the retained ghost's emit and evicts the
/// bystanders' figures: F8-16a) and `Despawn` ends the lifecycle (1d.5b.3c band-exit tears the retained DOT
/// out). NOTHING here ever writes a pose:
/// `refresh_source_ghost` — the §4u corruption's LAST writer, the fn that painted a foreign-frame
/// pose into a promotable dot — died with the feed (the tombstoned `Spawn`/`Delta` arms are counted
/// no-ops). A malformed body is counted + dropped, never mis-applied. Monomorphic.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_ghost_flow(
    bytes: &[u8],
    clock: &ClockSample,
    realm_fence: Option<Fence>,
    dots: &mut Dots,
    in_flight: &mut RequestInFlight,
    (holds, hold_ticks): SourceHolds<'_>,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let flow = match postcard::from_bytes::<InterShardFlow>(bytes) {
        Ok(InterShardFlow::Ghost(flow)) => flow,
        // Any other arm misrouted onto a Ghost carrier, or a decode failure: counted + dropped.
        _ => {
            stats.undecodable += 1;
            return;
        }
    };
    match flow {
        // ★TOMBSTONED arms (slice F): the old pose-carrying proof and the 20 Hz pose feed. Their
        // frames still decode (reserved discriminants) and land here as counted no-ops — the pose
        // they carry is exactly the foreign-frame write this slice deleted, so nothing may apply it.
        GhostFlow::Spawn { .. } | GhostFlow::Delta { .. } => {
            stats.undecodable += 1;
        }
        // THE TAKE-OVER PROOF, pose-free (slice F). The destination owns the entity at
        // `source_fence`, so our part in the hand-off is positively done. A FENCE COMPARE, not a
        // flag: a replayed proof from a SUPERSEDED crossing cannot end a newer hold. ★ F8-16a: the
        // copy still goes on for some ticks behind this word, so the pictures of both realms show the
        // thing at one place and at one tick; the prune ends the hold and says the remove message
        // (`handoff::note_take_over`). The retained DOT stays: it is the return-crossing target until
        // band-exit tears it down. ★ Where the order to demote did not come yet, the word does what the order does
        // (`stale::ends_at_the_new_owners_word`), so it finds the hold that it ends.
        GhostFlow::SpawnV2 {
            entity,
            source_fence,
            ..
        } => {
            let at = (source_fence, clock.local_tick);
            let source = (&mut *holds, hold_ticks);
            ends_at_the_new_owners_word(entity, at, in_flight, source, dots, stats);
            let key = (entity, HoldRole::Source);
            let _ = note_take_over(holds, key, source_fence, clock.local_tick);
        }
        GhostFlow::Despawn {
            entity,
            source_fence,
        } => {
            // Band-exit TEARDOWN (1d.5b.3c → slice F): the ghost lifecycle ENDS — remove the
            // retained ghost DOT (it stopped EMITTING at hold closure; this removes the
            // return-crossing target too). IDEMPOTENT: a reliable redelivery, or a stale Despawn
            // for an entity the source has since RE-OWNED (the `Owned` dot is structurally refused
            // by `remove_retained_ghost`), tears down nothing — a counted no-op
            // (`ghost_despawn_no_host`), never a panic. ★ S1.9 part 3 (§3.48 item 5): only the copy of
            // the delete's own crossing goes, and a copy that a return crossing landed on is refused
            // (`ghost_despawn_refused_landed`): the return's promote finds it. ★ F8-16a: while the source's hold is
            // open the copy still stands in this realm's picture, and it goes with the hold (`handoff::note_delete`).
            // ★ A delete that comes before the order to demote opens that hold itself, as the take-over's word does.
            let at = (source_fence, clock.local_tick);
            let source = (&mut *holds, hold_ticks);
            ends_at_the_new_owners_word(entity, at, in_flight, source, dots, stats);
            if note_delete(holds, entity, source_fence, clock.local_tick) {
                return;
            }
            let removed_dot = delete_copy(dots, entity, source_fence, stats);
            // THE REMOVE MESSAGE (D-4(a)): the retained ghost was the LAST emitter of this entity
            // here — the band-exit teardown is the moment a bystander's drawn figure would freeze
            // forever, so their clients are told to evict it now. Gated on the dot actually
            // removed (a stale Despawn tore down nothing ⇒ nothing changed for any client) and on
            // a held lease (an unowned shard is silent, never speculative — its subscribers are
            // being torn down by the sub machinery instead).
            match (removed_dot, realm_fence) {
                (true, Some(fence)) => {
                    push_entity_removed(dots, fence, entity, clock.universe_tick, outbox);
                }
                // The stop happened but this shard holds no lease (self-fenced mid-teardown):
                // the removal is withheld (an unowned shard is silent) but COUNTED — see the
                // stat's doc for what a bystander may see until the sub machinery catches up.
                (true, None) => {
                    stats.entity_removals_suppressed_no_lease += 1;
                    tracing::warn!(%entity, "entity removal suppressed: no realm lease");
                }
                (false, _) => {}
            }
        }
    }
}

/// ★ The new owner's delete of the copy that its crossing at `fence` left here, counted. Whether the copy went.
pub(crate) fn delete_copy(
    dots: &mut Dots,
    entity: EntityId,
    fence: Fence,
    stats: &mut StubStats,
) -> bool {
    let removal = remove_retained_ghost(dots, entity, fence);
    let count = match removal {
        Removal::Removed => &mut stats.ghost_despawns,
        Removal::NoCopy => &mut stats.ghost_despawn_no_host,
        Removal::Landed => &mut stats.ghost_despawn_refused_landed,
    };
    *count += 1;
    removal == Removal::Removed
}

/// What a delete did to the copy of its crossing (S1.9 part 3; the step 1 plan's §3.48 item 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Removal {
    /// The copy of the delete's crossing went.
    Removed,
    /// No copy of that crossing is held here: a redelivery, a newer copy, or a dot this shard owns again.
    NoCopy,
    /// ★ A return crossing landed on the copy and waits for its promote: the delete is older than that crossing, so the
    /// copy stays.
    Landed,
}

/// Remove the RETAINED source ghost dot for `entity` (1d.5b.3c band-exit teardown), if one is hosted
/// here. Removes ONLY a dot whose authority is a `Ghost` (a retained source ghost); a dot the source
/// has RE-OWNED (`Owned` — a re-acquisition transfer brought the entity back) is structurally REFUSED,
/// so a stale Despawn from an earlier transfer can never tear out a live owner. This Ghost-only guard
/// is the shard-LOCAL stand-in for the orchestrator's in-transfer refusal (a `vd-sim` shard cannot see
/// the orchestrator live-saga set — `DEFERRED.md` D-2). Monomorphic (the find + the `matches!` false arm
/// — a non-Ghost dot — are covered here, not in the decode arm).
///
/// ★ THE LATE DELETE (S1.9 part 3; the step 1 plan's §3.48 item 5, as the build CORRECTS it): only the copy of the
/// delete's own crossing goes (its `Ghost` source fence is the delete's fence), and a copy that a return crossing landed
/// on stays. The landing records the return's fence on the dot (`apply_crossing`), so a delete older than that fence is
/// refused: the dot carries the mark, and no book has to end it.
///
/// **Example.** A player walks out of Planet 7 into System 7 and turns back. System 7's delete of the copy is late on the
/// link: the player's return lands on the copy first. The delete arrives with the first crossing's fence, older than the
/// return's, so the copy stays and the return's promote finds it.
#[must_use]
fn remove_retained_ghost(dots: &mut Dots, entity: EntityId, fence: Fence) -> Removal {
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let Some((session, landed)) = dots
        .0
        .copies_of(entity)
        .find(|(_, d)| (d.entity == entity) & copy_of_crossing(d, fence))
        .map(|(s, d)| (s, fence.is_stale_against(d.entity_fence)))
    else {
        return Removal::NoCopy;
    };
    if landed {
        return Removal::Landed;
    }
    dots.0.remove(&session);
    Removal::Removed
}

/// Whether a dot is the copy that the crossing at `fence` left here: a `Ghost` whose source fence is `fence`.
#[must_use]
fn copy_of_crossing(d: &Dot, fence: Fence) -> bool {
    matches!(d.authority, Authority::Ghost { source_fence, .. } if source_fence == fence)
}

/// DEST-side ghost band-exit SWEEP (1d.5b.3b → slice F): for each registered ghost-neighbor, watch
/// the OWNED entity's distance from its crossing anchor and DESPAWN the neighbour's retained ghost
/// when it passes the copy's edge. NO pose ever streams (slice F deleted `GhostFlow::Delta` — every
/// fed pose was a foreign-frame write into a promotable dot, the §4u corruption); the registration
/// is also the P5 cross-boundary collision seam's retained skeleton.
///
/// ★ THE COPY FOLLOWS THE THING'S OWN MOTION (S1.9 part 3; the step 1 plan's §3.48 items 3 and 4): each registration
/// finds its dot by its session (one lookup) and [`watch_copy`] decides. The delete goes on the RELIABLE carrier (a lost
/// delete would leak the copy) with the registration's own fence, and the registration ends; the source tears the copy
/// down on receipt (`on_ghost_flow`), and its clients were already told to evict it at the hold's end (some ticks behind
/// the `SpawnV2` proof).
/// The sweep reads no server speed. ★ Each entry is one copy (F7-5): the delete goes to the entry's own node with the
/// entry's own fence, and only that entry ends.
pub(crate) fn feed_source_ghosts(
    dots: Res<Dots>,
    (config, regions, placements): (Res<StubConfig>, Res<RealmRegions>, Res<Placements>),
    mut registration: ResMut<GhostColliderRegistration>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    let past_its_line = |pose: &StampedPose, seam: FrameRef| {
        stands_past_its_line_m(pose, seam, &config, &regions, &placements.0)
    };
    let mut ended: Vec<(EntityId, NodeId)> = Vec::new();
    for (&(entity, source), neighbor) in registration.0.iter_mut() {
        let dot = dots.0.get(&neighbor.session).filter(|d| d.entity == entity);
        if watch_copy(neighbor, dot, &past_its_line, &mut stats) {
            outbox.push_flow_durable(
                source,
                MsgClass::GhostReliable,
                &InterShardFlow::Ghost(GhostFlow::Despawn {
                    entity,
                    source_fence: neighbor.fence,
                }),
                Durability::Retained,
            );
            ended.push((entity, source));
        }
    }
    // End the registrations whose copy goes (the sweep stops; the source teardown is driven by the delete).
    for key in ended {
        registration.0.remove(&key);
    }
}

/// ★ ONE COPY'S WATCH (S1.9 part 3; the step 1 plan's §3.48 items 3 and 4): whether the sweep deletes the copy now, each
/// outcome counted.
/// - **The owner left** (no dot of the entity at the registration's session: a logout, or the next destination deleted its
///   copy here): delete (`ghost_owner_left`).
/// - **A dot that departs or is a copy itself** keeps its registration (`ghost_feed_skipped`): a delete at that time can
///   reach a return's target in flight.
/// - **The edge**, fixed once at the first watch where the dot states its reach (by its row of the table of kinds): its
///   distance from the anchor then plus that reach. A dot that states no reach keeps its copy (`ghost_band_unstated`).
///   Past the edge: delete (`ghost_band_exits`).
/// - ★ **A late landing** (F8-8, N4; ruling PH78; the step 1 plan's §3.108 item 3 (c)): at the first watch, the copy of a
///   thing that stands farther past the line that it crossed than the reach that it states there goes now
///   (`ghost_band_late`): the thing cannot come back over the seam within the window, so the copy is no return target and no
///   picture at the seam. ★ The place of NOW counts, behind the steps of the hand-over (F8-16a). Example: a player's
///   hand-over out of the planet waited while System 7's shard was cut off, and the player walked on; the player stands
///   17.15 m past the line, farther than the 8.906 m of the reach, so System 7 deletes the planet's copy at its first watch.
///
/// **Example.** A chain: a player walks from Planet 7 into System 7 and on into the galaxy. The galaxy's sweep deletes
/// System 7's copy past its edge; then System 7's watch finds the player's dot gone and deletes Planet 7's copy.
fn watch_copy(
    neighbor: &mut GhostNeighbor,
    dot: Option<&Dot>,
    past_its_line: &dyn Fn(&StampedPose, FrameRef) -> Option<f64>,
    stats: &mut StubStats,
) -> bool {
    let Some(dot) = dot else {
        stats.ghost_owner_left += 1;
        return true;
    };
    if !dot.authority.simulates() | dot.departing {
        stats.ghost_feed_skipped += 1;
        return false;
    }
    let from_anchor = dot
        .pose
        .pos
        .delta_m(neighbor.anchor, dot.pose.frame.tier())
        .length();
    if neighbor.edge_m.is_none()
        && let Some(reach) = super::kinds::stated_reach_m(dot)
    {
        let past = neighbor
            .seam
            .and_then(|seam| past_its_line(&dot.pose, seam));
        if past.is_some_and(|past| past > reach) {
            stats.ghost_band_late += 1;
            return true;
        }
        neighbor.edge_m = Some(from_anchor + reach);
    }
    match neighbor.edge_m {
        None => {
            stats.ghost_band_unstated += 1;
            false
        }
        Some(edge) if from_anchor > edge => {
            stats.ghost_band_exits += 1;
            true
        }
        Some(_) => false,
    }
}

/// Whether a dot is a RETAINED source ghost (1d.5b.3b): a granted, non-departing `Ghost` whose
/// `source_fence` is POST-GENESIS — it holds its OWN-frame demote pose (slice F: nothing ever
/// refreshes it; the pose feed is dead). The `source_fence != GENESIS` term EXCLUDES the
/// pre-promote DEST-adopt Ghost (which holds `GENESIS` and has no real pose — it must stay silent
/// until `on_saga_promote` flips it Owned); `granted & !departing` excludes a pre-grant provisional
/// Ghost. Monomorphic (the state destructure + guard live here, not in the filter closure).
#[must_use]
pub(crate) fn is_retained_ghost(d: &Dot) -> bool {
    let retained_source = matches!(
        d.authority,
        Authority::Ghost { source_fence, .. } if source_fence != Fence::GENESIS
    );
    retained_source & d.granted & !d.departing
}
