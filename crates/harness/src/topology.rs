//! The in-process `Topology`: N nodes + the fabric, advanced tick-by-tick with
//! deterministic ordering, scheduled crashes (three `CrashWhen` phases), per-node
//! stagger, and a serializable logical trace (`docs/design/test_harness.md` §2).
//!
//! One `step()` = one topology tick: 12,000 of them run in milliseconds with zero
//! real sleeping. The trace is the byte-comparable artifact behind the chaos
//! reproducibility gate.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{EntityId, Fence, NodeId, SessionId, TickId};
use vd_node::TickReport;
use vd_sim::stub::DiscardReason;
use vd_wire::seams::directory::{DirectoryKey, OwnerRecord};

use crate::fabric::{CrashWhen, FaultFabric};

/// The hand-off hold budget the SHIPPED launchers derive (`static_handoff_hold_env` — the demand
/// arrival-shield duration at this rig's 20 Hz). The fixtures run the armed posture the boot fence
/// enforces, never a disarmed variant.
#[cfg(test)]
fn armed_hold_ticks() -> u32 {
    let rlm = vd_node::rlm_runtime::resolve_rlm_tuning(true, 20, 0, 0);
    let saga = vd_sim::saga::SagaTuning::default();
    u32::try_from(vd_sim::rlm::derive_arrival_shield_ticks(&rlm, &saga)).unwrap_or(u32::MAX)
}

/// The bounds of the universe's clock as the shipped programs derive them at this rig's 20 Hz (F8-16b).
#[cfg(test)]
fn armed_clock() -> vd_sim::rlm::ClockBounds {
    vd_sim::rlm::ClockBounds::of_hold(u64::from(armed_hold_ticks()), 20)
}

/// The armed crossing-request ttl + re-drive budget the SHIPPED launchers derive (D-WORLD-2 cure —
/// `crossing_redrive_env`): the fixtures run the armed posture, never the disarmed strand-prone `0`.
#[cfg(test)]
fn armed_crossing_redrive() -> (u32, u32) {
    let saga = vd_sim::saga::SagaTuning::default();
    (
        vd_sim::saga::derive_request_ttl_ticks(&saga),
        vd_sim::saga::derive_crossing_redrive_budget(&saga),
    )
}

/// ★ The rows' life W that the SHIPPED launchers derive (slice 2's part 2d; `crossing_redrive_env`): the fixtures run
/// the armed posture.
#[cfg(test)]
fn armed_rows_life_ticks() -> u32 {
    vd_sim::saga::derive_rows_life_ticks(&vd_sim::saga::SagaTuning::default())
}

/// What one node EXPOSES to the oracles, on request: the orchestrator's directory
/// view, a shard's held-set + input logs, a client's sent log. Ground truth for
/// AUTHORITY-UNIQUE / INPUT-CONSERVATION — nodes report, oracles audit.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InspectReport {
    /// Directory records (only the orchestrator fills this).
    pub directory: Vec<(DirectoryKey, OwnerRecord)>,
    /// Entities this node holds authoritatively, with the directory-recorded fence
    /// it holds them at (shards fill this; FENCE-9 asserts the fence matches).
    pub held_entities: Vec<(EntityId, Fence)>,
    /// The held entities' POSES (shards fill this; 1d.1). The cross-shard crossing gate asserts a
    /// transferred entity's dest pose equals its sanitized source pose (and is non-origin) — proof
    /// the entity STATE crossed, not just authority. Aligned 1:1 with `held_entities` by entity.
    pub held_poses: Vec<(EntityId, StampedPose)>,
    /// Realms this node holds authoritatively, with their fence (shards fill this;
    /// extends AUTHORITY-UNIQUE to realm keys — FENCE-3).
    pub held_realms: Vec<(RealmId, Fence)>,
    /// Realms this node has REQUESTED but not yet confirmed (the legal
    /// commit-to-knowledge window — excuses a recorded realm not yet held).
    pub pending_realms: Vec<RealmId>,
    /// Entities this node has REQUESTED authority for but not yet seen the
    /// directory confirm (the legal commit-to-knowledge window; a pending entry
    /// excuses a directory record with no holder — an orphan does not).
    pub pending_entities: Vec<EntityId>,
    /// Entities this node is RELEASING (revoke in flight): still held, possibly
    /// already cleared from the directory — the legal release window.
    pub departing_entities: Vec<EntityId>,
    /// Entities this node hosts a NON-SIMULATING dot for — a retained cross-shard collider GHOST
    /// (`Authority::Ghost`, a source ghost fed by the new owner; or a transient Frozen). NOT held
    /// authoritatively (excluded from `held_entities`). Band-exit teardown (1d.5b.3c) REMOVES the
    /// dot, so a torn-down ghost drops out of this list — the oracle ground truth for the ghost
    /// lifecycle END.
    pub ghost_dots: Vec<EntityId>,
    /// LIVE (in-flight) transfers this node knows of — ORCHESTRATOR-ONLY (from `SagaRuntimeRes`);
    /// empty on shards/clients and once every saga tombstones. The mid-flight AUTHORITY-UNIQUE oracle
    /// (1d.5b.3d) keys its W1 transfer-window excuse on this: it excuses the post-CAS, pre-demote
    /// window (source still `Owned` while the directory records the dest) ONLY for a listed subject of
    /// the matching (source→dest) shape — so the per-tick gate never masks a real split-brain.
    pub active_transfers: Vec<vd_node::saga_runtime::ActiveTransfer>,
    /// TRANSIENTS this shard holds AUTHORITATIVELY (D-7), with the realm-lease fence each is anchored
    /// to — the `is_held()` subset of `OwnedTransients` (the uncounted `Arriving` mid-flight tier is
    /// EXCLUDED, the transient twin of `ghost_dots` exclusion). The `TRANSIENT-AUTHORITY-HELD` oracle
    /// ground truth: every live transient in exactly ONE shard's set, anchored at the fence of the
    /// hand-over that placed it, backed by a committed go-token (`committed_goes`), and its shard holds
    /// a realm lease at that fence or a newer one (★ CORRECTED by S0, (aaaa)). NEVER a directory
    /// `OwnerRecord`.
    pub owned_transients: Vec<(EntityId, Fence)>,
    /// The held transients' POSES (D-7b — the transient twin of `held_poses`): the `is_held()` subset's
    /// re-advanced poses, the render-continuity ground truth for a MOVING debris. The uncounted
    /// `Arriving`/`Departing` tiers are EXCLUDED (not rendered). Feeds the moving-Debris POSE-CONTINUITY
    /// gate (no teleport across the cut). Aligned by entity with `owned_transients`.
    pub held_transient_poses: Vec<(EntityId, StampedPose)>,
    /// The batched-transient go-tokens (D-7) that STAND now — ORCHESTRATOR-ONLY (from `SagaRuntimeRes`); empty
    /// on shards/clients. `(BatchId, commit_fence)`. ★ CORRECTED (slice 2's part 2e; D4; the step 1 plan's §3.71): a
    /// token leaves with its hand-over, so at rest none stands. The `TRANSIENT-AUTHORITY-HELD` oracle reads
    /// `committed_goes`.
    pub batch_goes: Vec<(vd_core::BatchId, Fence)>,
    /// ★ ADDED (D4): each go-token that the [`Topology`] saw at this node after one of its steps, in the order of the
    /// ids. The topology fills it and it never shrinks: the go-decisions of the whole run. The
    /// `TRANSIENT-AUTHORITY-HELD` oracle cross-checks each held transient's anchor against a go-token here (a
    /// transient has no directory row to check). Its limit: it also holds a token that only the RAM of a killed
    /// orchestrator held, so it does not prove that the token was stored (vd-node's G-LATE-6 and G-TOKEN-RESTART do).
    pub committed_goes: Vec<(vd_core::BatchId, Fence)>,
    /// The MONOTONIC go-token WRITE count (D-7c G-TIER) — ORCHESTRATOR-ONLY. `committed_goes.len()` is
    /// false-green for the write-rate claim (idempotent `or_insert` collapses same-key writes); the
    /// gate sums THIS and asserts it equals the distinct-batch count, NOT the burst item count.
    pub batch_go_writes: u64,
    /// HANDOVER-attributable transient LOSS per kind (D-7b.3), from `StubStats.transients_lost_in_handover`
    /// — `(EntityKind, lost)` in kind order. The `verify_transient_loss_budget` gate sums this per kind
    /// across shards and compares to the kind's `LossBudget` (NOT the gross `transients_dropped`).
    pub transient_loss: Vec<(vd_core::entity_kind::EntityKind, u64)>,
    /// Inputs this node APPLIED, in order (shards fill this).
    pub applied_inputs: Vec<(SessionId, u64)>,
    /// Inputs this node DISCARDED, with the typed reason (shards fill this).
    pub discarded_inputs: Vec<(SessionId, Option<u64>, DiscardReason)>,
    /// Inputs this node SENT (scripted clients fill this).
    pub sent_inputs: Vec<(SessionId, u64)>,
    /// The `resume_from_seq` the gateway EMITTED in the most recent `OpenInputSlot` this shard
    /// honored — the transfer-dest's resume watermark (`None` on nodes/runs with no cut). The
    /// cross-cut conservation gate asserts it equals the client's own CUT_MARKER seq, threaded
    /// through the real saga (D-28). Read from `StubStats.last_input_slot_resume`, NOT the dot,
    /// so it is immune to the provisional dot's watermark advancing or its grant flipping.
    pub dest_resume_seq: Option<u64>,
    /// `InputLog.window_evictions` — inputs the bounded log silently aged out of its window.
    /// MUST be 0 for a conservation assertion to be trustworthy (a non-zero value means the
    /// oracle did not see the whole run).
    pub input_window_evictions: u64,
    /// Slice 3g — DURABLE geometric crossings REQUESTED by this shard's `evaluate_realm_boundaries`
    /// (from `StubStats.crossings_requested`; `0`/None-arm on the orchestrator/client). The Leg-1
    /// observable of the crossing-e2e: a triggered durable crossing emitted a `CrossingRequest`.
    pub crossings_requested: u64,
    /// DEST-side crossings whose STATE was APPLIED (from `StubStats.crossings_applied`, incremented in
    /// `apply_crossing`): the dot's pose was overwritten with the crossed pose, not merely authority
    /// committed. The INPUT-INVARIANT dropped-vs-landed discriminator for the entity-STATE-crossed gate —
    /// a dropped crossing leaves this `0` while the dest still adopts the entity at its origin default.
    /// Unlike the pose (which the dest's own input drift moves) or the frame (now the dest realm's frame
    /// either way, post frame-rebinding), this counter only advances on a genuinely landed crossing.
    pub crossings_applied: u64,
    /// Slice 3g — DURABLE crossing SAGAS STARTED on the orchestrator (from `SagaRuntimeRes.crossings_started`;
    /// `0`/None-arm on shards/clients). THE composition proof of the crossing-e2e: a source's
    /// `CrossingRequest` resolved its three heads and BECAME a saga — the geometric trigger drove the
    /// transfer saga end-to-end (never hand-fed via `trigger_transfer`).
    pub crossings_started: u64,
    /// Poses that ARRIVED at this shard in a frame it cannot measure — neither its own nor one of its
    /// DIRECT CHILDREN — so the crossing / re-home was REFUSED and the entity was NOT placed (from
    /// `StubStats.arrivals_unplaceable`). The ground truth for the sibling-hand-off gate: a mis-routed
    /// pose used to land silently, relabelled into the receiver's frame with its number untouched, which
    /// moved the occupant by the whole distance between the two realms. `0` on every healthy run.
    pub arrivals_unplaceable: u64,
    /// Slice 3g — TRANSIENT geometric crossings REQUESTED by this shard (from
    /// `StubStats.transient_crossings_requested`). The transient (HR2 second-class) Leg-1 observable.
    pub transient_crossings_requested: u64,
    /// Slice 3g — TRANSIENT crossings GRANTED on the orchestrator (from
    /// `SagaRuntimeRes.transient_crossings_granted`). The transient auto-grant composition proof.
    pub transient_crossings_granted: u64,
    /// Slice 3g — `RequestInFlight` durable-crossing latches CLEARED by a saga terminal at the SOURCE
    /// (from `StubStats.crossing_latches_cleared`). Proves the POSITIVE latch clear on a committed
    /// crossing — the latch lifecycle END.
    pub crossing_latches_cleared: u64,
    /// Placement arc S0 — the WIDEST latch→flush staleness this shard observed, in ticks (from
    /// `StubStats.flush_stamp_gap_ticks_max`): how far the world's moving placements swept under the
    /// flush's departure/entry re-validations. The crossing e2e pins it to 0 (the B-1 tripwire).
    pub flush_stamp_gap_ticks_max: u64,
    /// Placement arc S2 — ledger selections that MISSED their instant (from
    /// `StubStats.placement_book_miss`). 0 in any healthy run; every miss is a loud lane degrade.
    pub placement_book_miss: u64,
    /// THE WINDOW LANE (Slice A) — the shard's windows-open GAUGE (from `StubStats.windows_open`,
    /// post-TTL-prune). 0 at zero subscribers — the structural teardown truth.
    pub windows_open: u64,
    /// THE WINDOW LANE (Slice A) — the shard's window egress meters (from `StubStats`):
    /// `WindowFramePart` messages (one per part), the authored rows inside them, `WindowBody` statements, and
    /// `WindowMembership` verdicts shipped (the §4.5 Topic-1 per-realm egress metering).
    pub window_frames_sent: u64,
    /// See [`Self::window_frames_sent`].
    pub window_frame_rows_sent: u64,
    /// See [`Self::window_frames_sent`].
    pub window_bodies_sent: u64,
    /// See [`Self::window_frames_sent`].
    pub window_memberships_sent: u64,
    /// Slice 3g — the entities currently latched in this shard's `RequestInFlight` (the standing
    /// durable-crossing latches; `RequestInFlight.0.keys()`, sorted). Empty once a crossing's terminal
    /// clears the latch — the abort/commit-leg "latch empty" ground truth.
    pub in_flight_latches: Vec<EntityId>,
    /// Slice 3g abort/crash-leg — durable crossing-abort replies STAGED on the orchestrator awaiting a source
    /// `CrossingAbortedAck` (from `SagaRuntimeRes.pending_abort_replies_len`; `0`/None-arm on shards/clients).
    /// The Mechanism-Y observable: `>= 1` mid-flight proves the crossing-origin pre-CAS abort staged its
    /// persisted latch-clear obligation (a non-crossing abort stages NOTHING); `== 0` after proves the source
    /// ack reaped it; `>= 1` immediately after an orchestrator rebuild proves the entry rode the WAL.
    pub pending_abort_replies: usize,
}

/// ★ WHAT AN ORCHESTRATOR SAYS OF ITS GO-TOKENS after one of its steps (slice 2's part 2e; D4; the step 1 plan's
/// §3.71). The topology reads it after each step of each node; a node that is no orchestrator holds none.
///
/// Example: a crate is between System 7 and the galaxy, so one token stands and one hand-over is past its go. When the
/// galaxy holds the crate and System 7 retired its copy, both lists are empty.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GoTokens {
    /// The tokens that stand, each with the fence of its commit, in the order of the ids.
    pub standing: Vec<(vd_core::BatchId, Fence)>,
    /// The live loose hand-overs past their go-decision, each as the token that it must have, in the same order.
    pub decided: Vec<(vd_core::BatchId, Fence)>,
}

/// Anything the topology can drive. `ShardNode<FabricTransport>` is the canonical
/// implementation; scripted clients implement it too.
pub trait SteppableNode {
    fn node_id(&self) -> NodeId;
    fn step(&mut self) -> TickReport;
    /// ★ The next step comes `passed` periods behind the last one (F8-16b; [`Topology::hang`]). A node with no clock of its
    /// own does nothing with it.
    fn periods_passed(&mut self, _passed: u32) {}
    /// ★ The node's go-tokens and the hand-overs that they must match (default: no orchestrator, none of either).
    fn go_tokens(&mut self) -> GoTokens {
        GoTokens::default()
    }
    /// ★ Whether each index of the node's book of loose things holds exactly the entries of its copies (default: the node
    /// keeps no such book).
    fn loose_book_is_exact(&mut self) -> bool {
        true
    }
    /// ★ Whether the node's index of its live hand-overs by their thing holds exactly one entry for each live hand-over
    /// (F8-2; ruling PH61; the step 1 plan's §3.91 item 3 (a)) (default: the node is no orchestrator).
    fn hand_overs_are_indexed(&mut self) -> bool {
        true
    }
    /// ★ Whether each copy of the node's book of players that waits for the directory is in the index of the copies that
    /// wait (F7-9; ruling PH75; the step 1 plan's §3.105 item 3 (a)) (default: the node keeps no such book).
    fn waiting_copies_are_indexed(&mut self) -> bool {
        true
    }
    /// ★ Whether the node's book of players holds exactly one pair of its index by the thing for each copy (F7-9b; ruling
    /// PH76; the step 1 plan's §3.106 item 3 (c)) (default: the node keeps no such book).
    fn copies_are_indexed_by_thing(&mut self) -> bool {
        true
    }
    /// ★ Whether the node's index of its directory by holder is exactly the index of its records (F8-9; ruling PH82;
    /// the step 1 plan's §3.112 item 3 (a)) (default: the node keeps no directory).
    fn holders_are_indexed(&mut self) -> bool {
        true
    }
    /// ★ Whether each built child whose lease the node's realm does not hold waits in the node's index of the leases,
    /// or is named for its next pass (F8-13; ruling PH83; the step 1 plan's §3.114 part (a)) (default: the node hosts
    /// no realm).
    fn child_leases_are_asked_for(&mut self) -> bool {
        true
    }
    /// ★ Whether each berth row that the node's realm last wrote for a child states the fence of the lease that the
    /// realm holds for that child (F8-13; ruling PH83; the step 1 plan's §3.114 part (d)) (default: the node hosts no
    /// realm).
    fn berth_rows_follow_leases(&mut self) -> bool {
        true
    }
    /// ★ What is wrong in the lists of who has whom in range of the node's realm (F8-17b; ruling PH83; the step 1 plan's
    /// §3.128, rule (l)) (default: nothing; the node hosts no realm).
    fn what_is_wrong_in_range(&mut self) -> Option<&'static str> {
        None
    }
    /// ★ How many decisions of the node's realm manager only its audit changed (F8-9b; ruling PH83; the step 1 plan's
    /// §3.113 item 3 (d)): each one shows an event that did not reach the realm manager (default: the node has none).
    fn realm_corrections(&mut self) -> u64 {
        0
    }
    /// ★ Whether each realm of the node's realm manager has one row, at the place that the directory gives, or waits for
    /// its place (F8-14a; ruling PH83; the step 1 plan's §3.115 item 3 (g)) (default: the node has no realm manager).
    fn realms_have_one_row(&mut self) -> bool {
        true
    }
    /// Expose oracle ground truth (default: nothing to report).
    fn inspect(&mut self) -> InspectReport {
        InspectReport::default()
    }
    /// Opt-in downcast hook for scenario code that drives a concrete node type
    /// (scripted clients override this; infrastructure nodes need not).
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        None
    }
}

impl<T: vd_sim::io::Transport + 'static> SteppableNode for vd_node::ShardNode<T> {
    fn node_id(&self) -> NodeId {
        vd_node::ShardNode::node_id(self)
    }
    fn step(&mut self) -> TickReport {
        self.step_tick()
    }
    fn periods_passed(&mut self, passed: u32) {
        vd_node::ShardNode::periods_passed(self, passed);
    }
    fn go_tokens(&mut self) -> GoTokens {
        go_tokens_of(self.world_mut())
    }
    fn loose_book_is_exact(&mut self) -> bool {
        loose_book_of_is_exact(self.world_mut())
    }
    fn hand_overs_are_indexed(&mut self) -> bool {
        hand_overs_of_are_indexed(self.world_mut())
    }
    fn waiting_copies_are_indexed(&mut self) -> bool {
        waiting_copies_of_are_indexed(self.world_mut())
    }
    fn copies_are_indexed_by_thing(&mut self) -> bool {
        copies_of_are_indexed_by_thing(self.world_mut())
    }
    fn holders_are_indexed(&mut self) -> bool {
        holders_of_are_indexed(self.world_mut())
    }
    fn child_leases_are_asked_for(&mut self) -> bool {
        child_leases_of_are_asked_for(self.world_mut())
    }
    fn berth_rows_follow_leases(&mut self) -> bool {
        berth_rows_of_follow_leases(self.world_mut())
    }
    fn what_is_wrong_in_range(&mut self) -> Option<&'static str> {
        what_is_wrong_in_range_of(self.world_mut())
    }
    fn realm_corrections(&mut self) -> u64 {
        realm_corrections_of(self.world_mut())
    }
    fn realms_have_one_row(&mut self) -> bool {
        realms_of_have_one_row(self.world_mut())
    }
    fn inspect(&mut self) -> InspectReport {
        inspect_world(self.world_mut())
    }
    /// Scenario code that DRIVES a transfer (e.g. the orchestrator's `SagaRuntimeRes`) needs
    /// the concrete node; opt in (the default returns `None`).
    fn as_any_mut(&mut self) -> Option<&mut dyn std::any::Any> {
        Some(self)
    }
}

/// ★ The go-tokens of one world: an orchestrator's, or none (a shard and a gateway hold no saga book).
fn go_tokens_of(world: &bevy_ecs::prelude::World) -> GoTokens {
    world
        .get_resource::<vd_node::saga_runtime::SagaRuntimeRes>()
        .map_or_else(GoTokens::default, |rt| GoTokens {
            standing: rt.batch_goes(),
            decided: rt.decided_batches(),
        })
}

/// ★ Whether one world's book of loose things is exact ([`vd_sim::stub::OwnedTransients::indexes_are_exact`]); so is a
/// world with no such book (the orchestrator, a gateway).
fn loose_book_of_is_exact(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_sim::stub::OwnedTransients>()
        .is_none_or(vd_sim::stub::OwnedTransients::indexes_are_exact)
}

/// ★ Whether one world's index of its live hand-overs by their thing is exact
/// ([`vd_node::saga_runtime::SagaRuntimeRes::hand_overs_are_indexed`]); so is a world with no hand-overs (a shard, a
/// gateway).
fn hand_overs_of_are_indexed(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_node::saga_runtime::SagaRuntimeRes>()
        .is_none_or(vd_node::saga_runtime::SagaRuntimeRes::hand_overs_are_indexed)
}

/// ★ Whether each waiting copy of one world's book of players is in its index ([`vd_sim::stub::Dots::waiting_copies_are_indexed`],
/// F7-9); so is a world with no such book (the orchestrator, a gateway).
fn waiting_copies_of_are_indexed(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_sim::stub::Dots>()
        .is_none_or(vd_sim::stub::Dots::waiting_copies_are_indexed)
}

/// ★ Whether one world's book of players holds exactly one pair of its index by the thing for each copy
/// ([`vd_sim::stub::CopyBook::copies_are_indexed_by_thing`], F7-9b); so is a world with no such book (the orchestrator, a
/// gateway).
fn copies_of_are_indexed_by_thing(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_sim::stub::Dots>()
        .is_none_or(|dots| dots.0.copies_are_indexed_by_thing())
}

/// ★ Whether each built child whose lease one world's realm does not hold is asked for
/// ([`vd_sim::stub::lease_asks::children_are_asked_for`], F8-13); so is a world that hosts no realm (the orchestrator,
/// a gateway).
fn child_leases_of_are_asked_for(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_sim::stub::ExteriorAuthority>()
        .is_none_or(|exterior| {
            vd_sim::stub::lease_asks::children_are_asked_for(
                world.resource::<vd_sim::stub::StubConfig>(),
                world.resource::<vd_sim::stub::RealmRegions>(),
                exterior,
            )
        })
}

/// ★ Whether each child that came into one world's realm, or whose berth row that realm wrote, has its row at the fence of
/// the lease that the realm holds for it ([`vd_sim::stub::exterior::rows_follow_leases`], F8-13), with a store or with
/// none; so is a world that hosts no realm (the orchestrator, a gateway).
fn berth_rows_of_follow_leases(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_sim::stub::ExteriorAuthority>()
        .is_none_or(vd_sim::stub::exterior::rows_follow_leases)
}

/// ★ What is wrong in the lists of who has whom in range in one world's realm ([`vd_sim::stub::ranges::Ranges::is_wrong`], F8-17b), or in the
/// book of the windows that are told them ([`vd_sim::stub::OpenWindows::is_wrong`]), or in what each gateway was told of who stands still
/// ([`vd_sim::stub::is_still_as_told`], stage S4t); nothing in a world that hosts no realm (the orchestrator, a gateway).
fn what_is_wrong_in_range_of(world: &bevy_ecs::prelude::World) -> Option<&'static str> {
    world
        .get_resource::<vd_sim::stub::ranges::Ranges>()
        .and_then(|ranges| {
            let own = world.resource::<vd_sim::stub::StubConfig>().realm;
            let windows = world.resource::<vd_sim::stub::OpenWindows>();
            let regions = world.resource::<vd_sim::stub::RealmRegions>();
            let lists = ranges.is_wrong(own, regions);
            let placements = world.resource::<vd_sim::stub::Placements>();
            let driven = world.resource::<vd_sim::stub::authored::MovingChildren>();
            let is_told =
                || vd_sim::stub::is_still_as_told(windows, regions, placements, driven, own);
            lists.or_else(|| windows.is_wrong(ranges, own)).or_else(|| {
                (!is_told()).then_some("a gateway was told another place of a still child")
            })
        })
}

/// ★ Whether one world's index of its directory by holder is exact
/// ([`vd_sim::directory::DirectoryCore::holder_index_is_exact`], F8-9); so is a world with no directory (a shard, a
/// gateway).
fn holders_of_are_indexed(world: &bevy_ecs::prelude::World) -> bool {
    world
        .get_resource::<vd_node::orchestrator::DirectoryRes>()
        .is_none_or(|dir| dir.0.holder_index_is_exact())
}

/// ★ How many decisions of one world's realm manager only its audit changed
/// ([`vd_sim::rlm::PaceCounts::corrections`], F8-9b); nought in a world with no realm manager (a shard, a gateway).
fn realm_corrections_of(world: &bevy_ecs::prelude::World) -> u64 {
    world
        .get_resource::<vd_node::rlm_runtime::RlmReconcilerRes>()
        .map_or(0, |rlm| rlm.ledger().pace_counts().corrections)
}

/// ★ Whether each realm of one world's realm manager has one row, at the place that the directory gives
/// ([`vd_node::rlm_runtime::RlmReconcilerRes::one_row_each`], F8-14a); so is a world with no realm manager (a shard, a
/// gateway).
fn realms_of_have_one_row(world: &bevy_ecs::prelude::World) -> bool {
    let rlm = world.get_resource::<vd_node::rlm_runtime::RlmReconcilerRes>();
    let dir = world.get_resource::<vd_node::orchestrator::DirectoryRes>();
    rlm.zip(dir)
        .is_none_or(|(rlm, dir)| rlm.one_row_each(&dir.0))
}

/// Monomorphic resource scrape: every node kind reports whatever oracle-relevant
/// resources its registered systems maintain.
fn inspect_world(world: &mut bevy_ecs::prelude::World) -> InspectReport {
    let mut report = InspectReport::default();
    if let Some(dir) = world.get_resource::<vd_node::orchestrator::DirectoryRes>() {
        report.directory = dir.0.entries().map(|(k, r)| (*k, *r)).collect();
    }
    if let Some(rt) = world.get_resource::<vd_node::saga_runtime::SagaRuntimeRes>() {
        // Orchestrator-only: the live-saga set the mid-flight AUTHORITY-UNIQUE oracle excuses against,
        // and the go-tokens that stand now (the topology adds its own list of all that it saw, `committed_goes`).
        report.active_transfers = rt.active_transfers();
        report.batch_goes = rt.batch_goes();
        report.batch_go_writes = rt.batch_go_writes(); // D-7c G-TIER write-rate observable
        // Slice 3g: the crossing-e2e composition proofs — a source `CrossingRequest` that BECAME a saga
        // (durable) and a `TransientCrossingRequest` that was auto-GRANTED (transient). Orchestrator-only.
        report.crossings_started = rt.crossings_started();
        report.transient_crossings_granted = rt.transient_crossings_granted();
        // Slice 3g abort/crash-leg: the staged durable crossing-abort replies (Mechanism-Y), the
        // pre-CAS abort's persisted latch-clear obligation. Orchestrator-only (shards/clients: 0).
        report.pending_abort_replies = rt.pending_abort_replies_len();
    }
    if let Some(dots) = world.get_resource::<vd_sim::stub::Dots>() {
        // A dot is HELD only while it HOLDS the thing (`Authority::Owned`, 1d.4b; ★ F8-3, ruling PH62, the step 1
        // plan's §3.92 item 3 (g): or `Paused`, held at its fence while its realm cannot confirm its lease — it does not
        // simulate): a Ghost (a retained self-fenced source, or a pre-promote dest) is EXCLUDED so a mid-flight retained
        // Ghost cannot false-trip `verify_authority_unique` (WrongHolderCount). `granted` (the directory
        // predicate) still drives pending/departing below — they are NOT the authority truth.
        report.held_entities = dots
            .0
            .values()
            .filter(|d| d.authority.holds())
            .map(|d| (d.entity, d.entity_fence))
            .collect();
        report.held_poses = dots
            .0
            .values()
            .filter(|d| d.authority.holds())
            .map(|d| (d.entity, d.pose))
            .collect();
        report.pending_entities = dots
            .0
            .values()
            .filter(|d| !d.granted)
            .map(|d| d.entity)
            .collect();
        report.departing_entities = dots
            .0
            .values()
            .filter(|d| d.granted & d.departing)
            .map(|d| d.entity)
            .collect();
        // Retained cross-shard collider ghosts (1d.5b.3c): a dot present but NOT simulating. Band-exit
        // teardown removes the dot, so it drops out here — the ghost-lifecycle-END ground truth.
        // ★ F8-3: a paused copy holds the thing, so it is no ghost.
        report.ghost_dots = dots
            .0
            .values()
            .filter(|d| !d.authority.holds())
            .map(|d| d.entity)
            .collect();
    }
    if let Some(owned) = world.get_resource::<vd_sim::stub::OwnedTransients>() {
        // D-7: the held-set-anchored transients. Only the `is_held()` subset is authoritative — the
        // uncounted mid-flight `Arriving` tier is EXCLUDED (the transient twin of the ghost exclusion
        // above) so a mid-flight adopt can never false-trip TRANSIENT-AUTHORITY-HELD (DoubleHeld).
        // ★ S1.8: a thing AT REST (the book's second part) is held too, so both parts report.
        report.owned_transients = owned
            .0
            .walk()
            .filter(|(_, t)| t.status.is_held())
            .chain(owned.still().walk_at_rest())
            .map(|(entity, t)| (*entity, t.anchor_fence))
            .collect();
        // D-7b: the same is_held() subset's POSES — the moving-Debris render-continuity ground truth.
        report.held_transient_poses = owned
            .0
            .walk()
            .filter(|(_, t)| t.status.is_held())
            .chain(owned.still().walk_at_rest())
            .map(|(entity, t)| (*entity, t.pose))
            .collect();
    }
    if let (Some(config), Some(authority)) = (
        world.get_resource::<vd_sim::stub::StubConfig>(),
        world.get_resource::<vd_sim::stub::RealmAuthority>(),
    ) {
        // A shard reports its realm authority (and fence) only while it holds the
        // lease — a self-fenced shard reports nothing (FENCE-3).
        match authority.0 {
            Some(fence) => report.held_realms = vec![(config.realm, fence)],
            None => report.pending_realms = vec![config.realm],
        }
        // Co-hosting: a multi-realm shard ALSO reports each co-hosted CHILD realm it currently holds
        // (append to `held_realms`) and each it does not yet (`pending_realms`). EMPTY on a single-realm
        // shard (`CoHostedAuthority` is never populated and `cohosted_realms()` is empty) — byte-identical.
        if let Some(cohosted) = world.get_resource::<vd_sim::stub::CoHostedAuthority>() {
            for child in config.cohosted_realms() {
                match cohosted.0.get(&child) {
                    Some(fence) => report.held_realms.push((child, *fence)),
                    None => report.pending_realms.push(child),
                }
            }
        }
    }
    if let Some(log) = world.get_resource::<vd_sim::stub::InputLog>() {
        report.applied_inputs = log.applied();
        report.discarded_inputs = log.discarded();
        report.input_window_evictions = log.window_evictions;
    }
    if let Some(stats) = world.get_resource::<vd_sim::stub::StubStats>() {
        report.dest_resume_seq = stats.last_input_slot_resume;
        // D-7b.3: the handover-attributable per-kind loss, in deterministic kind order (the
        // DetHashMap iteration is fixed-seed-deterministic, but sort so the Vec is replay-stable
        // regardless of insertion order — the byte-identical-trace gate).
        let mut loss: Vec<(vd_core::entity_kind::EntityKind, u64)> = stats
            .transients_lost_in_handover
            .iter()
            .map(|(k, n)| (*k, *n))
            .collect();
        loss.sort_by_key(|(k, _)| *k as u8);
        report.transient_loss = loss;
        // Slice 3g: the shard-side crossing counters — Leg-1 (a `CrossingRequest`/`TransientCrossingRequest`
        // emitted) and the POSITIVE latch clear on a committed durable crossing.
        report.crossings_requested = stats.crossings_requested;
        report.crossings_applied = stats.crossings_applied;
        report.transient_crossings_requested = stats.transient_crossings_requested;
        // The fail-loud pose ingress: an arrival this shard could not measure and therefore refused.
        report.arrivals_unplaceable = stats.arrivals_unplaceable;
        report.crossing_latches_cleared = stats.crossing_latches_cleared;
        // Placement arc S0: the latch→flush staleness measurement (the B-1 tripwire's ground truth).
        report.flush_stamp_gap_ticks_max = stats.flush_stamp_gap_ticks_max;
        // Placement arc S2: the ledger-miss gate's ground truth.
        report.placement_book_miss = stats.placement_book_miss;
        // THE WINDOW LANE (Slice A): the diagnosis surface — the open-window gauge + the four
        // egress meters, surfaced the way every sibling StubStats counter is.
        report.windows_open = stats.windows_open;
        report.window_frames_sent = stats.window_frames_sent;
        report.window_frame_rows_sent = stats.window_frame_rows_sent;
        report.window_bodies_sent = stats.window_bodies_sent;
        report.window_memberships_sent = stats.window_memberships_sent;
    }
    if let Some(in_flight) = world.get_resource::<vd_sim::stub::RequestInFlight>() {
        // Slice 3g: the standing durable-crossing latches (the abort/commit-leg "latch empty" ground
        // truth). BTreeMap keys are already sorted — the trace is replay-stable.
        report.in_flight_latches = in_flight.0.keys().copied().collect();
    }
    report
}

/// Per-node tick offset: node N fires only on topology ticks > its offset, so its
/// local tick permanently lags — deliberate tick-skew in the fast tier (there is NO
/// globally synchronized sim tick in production; the harness must exercise that).
#[derive(Clone, Debug, Default)]
pub struct StaggerPlan {
    offsets: BTreeMap<NodeId, u64>,
}

impl StaggerPlan {
    #[must_use]
    pub fn lockstep() -> StaggerPlan {
        StaggerPlan::default()
    }

    #[must_use]
    pub fn with_offset(mut self, node: NodeId, offset: u64) -> StaggerPlan {
        self.offsets.insert(node, offset);
        self
    }

    /// Does `node` fire its local tick on topology tick `t`?
    #[must_use]
    pub fn fires(&self, node: NodeId, t: TickId) -> bool {
        t.0 > self.offsets.get(&node).copied().unwrap_or(0)
    }
}

/// One serializable trace entry. The chaos gate compares postcard bytes of the whole
/// log across two separate processes — byte-identical or the run is nondeterministic.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TraceEvent {
    Stepped {
        tick: TickId,
        node: NodeId,
        drained: u64,
        sent: u64,
        backpressured: u64,
        /// Each frame that the staging of this node threw away this tick, because too much waited for one peer.
        shed: u64,
        /// The RELIABLE subset of `shed` — a lost
        /// transfer/control/membership frame (vs benign latest-wins snapshot shedding).
        /// MUST stay 0 on a healthy run; [`Topology::verify_no_reliable_shed`] gates it.
        reliable_shed: u64,
        unreachable: u64,
    },
    Skipped {
        tick: TickId,
        node: NodeId,
    },
    Crashed {
        tick: TickId,
        node: NodeId,
        when: u8,
    },
    Resurrected {
        tick: TickId,
        node: NodeId,
    },
    Released {
        tick: TickId,
        deliveries: u64,
    },
}

/// A node's claims diverged from what the fabric actually delivered.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "wire-truth violation at {node}: delivered {delivered} != claimed {claimed} \
     + crash-cleared {cleared_by_crash} + pending {pending}"
)]
pub struct WireTruthViolation {
    pub node: NodeId,
    pub delivered: u64,
    pub claimed: u64,
    pub cleared_by_crash: u64,
    pub pending: u64,
}

/// A node shed a RELIABLE outbound frame at its staging cap — a lost transfer/control/
/// membership frame (e.g. a post-commit `OpenInputSlot` or resume `SessionInput` that
/// strands a transferred player's input), never a benign latest-wins snapshot drop.
/// Must be 0 on any healthy/zero-fault run; nonzero is a distinct overload ALERT, not
/// indistinguishable from a dropped snapshot (the observability hole the audit caught).
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error(
    "reliable-shed violation at {node}: {reliable_shed} reliable frame(s) shed at the staging cap"
)]
pub struct ReliableShedViolation {
    pub node: NodeId,
    pub reliable_shed: u64,
}

/// ★ The report of the node `id`, with the go-tokens that the topology saw at it (`committed`; D4).
fn report_of(
    committed: &BTreeSet<(NodeId, vd_core::BatchId, Fence)>,
    id: NodeId,
    node: &mut dyn SteppableNode,
) -> InspectReport {
    InspectReport {
        committed_goes: committed
            .iter()
            .filter(|(seen_at, _, _)| *seen_at == id)
            .map(|(_, batch, fence)| (*batch, *fence))
            .collect(),
        ..node.inspect()
    }
}

/// The deterministic multi-node driver.
pub struct Topology {
    nodes: BTreeMap<NodeId, Box<dyn SteppableNode>>,
    fabric: FaultFabric,
    stagger: StaggerPlan,
    /// ★ The computers that hang ([`Topology::hang`]): each one's last tick with no step, and how many periods pass until its
    /// next one.
    hangs: BTreeMap<NodeId, (TickId, u32)>,
    /// Crashes keyed by the exact phase they fire in: a phase scan ranges precisely
    /// its own `(tick, phase, *)` slice — every entry found fires, no guards.
    crashes: BTreeSet<(TickId, CrashWhen, NodeId)>,
    /// Resurrections fire once, at the start of a tick (before any phase).
    resurrects: BTreeSet<(TickId, NodeId)>,
    tick: TickId,
    trace: Vec<TraceEvent>,
    /// ★ Each go-token that stood at a node after one of its steps (D4): the oracle's ground truth of the go-decisions.
    /// It never shrinks; the game's own list does ([`InspectReport::committed_goes`]).
    committed_goes: BTreeSet<(NodeId, vd_core::BatchId, Fence)>,
}

impl Topology {
    #[must_use]
    pub fn new(fabric: FaultFabric, stagger: StaggerPlan) -> Topology {
        Topology {
            nodes: BTreeMap::new(),
            fabric,
            stagger,
            hangs: BTreeMap::new(),
            crashes: BTreeSet::new(),
            resurrects: BTreeSet::new(),
            tick: TickId(0),
            trace: Vec::new(),
            committed_goes: BTreeSet::new(),
        }
    }

    /// Add a node (its transport must already be registered on this fabric).
    pub fn add_node(&mut self, node: Box<dyn SteppableNode>) {
        let id = node.node_id();
        let previous = self.nodes.insert(id, node);
        assert!(previous.is_none(), "duplicate topology node: {id}");
    }

    /// REPLACE an existing node with a freshly-rebuilt one — the D-6 kill-9 REBUILD (the durable-recovery
    /// crash cells): the old node's World is DROPPED here (its in-memory state is gone, modeling the lost
    /// process RAM), and the caller has already built `node` afresh — re-attached via
    /// `FaultFabric::reregister` and RE-HYDRATED from the node's retained `Store`. The id MUST be present
    /// (a rebuild reclaims a live identity, unlike `add_node`).
    ///
    /// # Panics
    /// If `id` is not already present — a rebuild reclaims an existing node.
    pub fn replace_node(&mut self, node: Box<dyn SteppableNode>) {
        let id = node.node_id();
        self.hangs.remove(&id);
        let previous = self.nodes.insert(id, node);
        assert!(
            previous.is_some(),
            "replace_node reclaims an existing node: {id}"
        );
    }

    /// ★ THE COMPUTER OF `node` HANGS (F8-16b, ruling PH83; the step 1 plan's §3.124 part A2): it takes no step in the next
    /// `ticks` ticks. What comes for it waits in its line. Its next step is `ticks + 1` periods behind its last one, and it is
    /// told so, as the game's pacer tells each program. Where the node hangs already, it hangs until the later end of the two.
    /// A new process under its number ([`Topology::replace_node`]) does not hang.
    ///
    /// **Example.** A planet's computer reads a slow disk for two seconds, at 20 ticks a second: `topo.hang(planet, 40)`.
    pub fn hang(&mut self, node: NodeId, ticks: u32) {
        let held = self.hangs.get(&node).copied();
        let (until, passed) = held.unwrap_or((self.tick, 1));
        let longer = (self.tick.0 + u64::from(ticks)).saturating_sub(until.0);
        let more = u32::try_from(longer).expect("a hang of a test is short");
        let until = TickId(until.0 + longer);
        self.hangs.insert(node, (until, passed + more));
    }

    /// ★ THE MACHINE OF `node` STANDS, AND ITS OWN CLOCK WITH IT (F8-16c, ruling PH83; the step 1 plan's §3.126, rule C-5): it takes
    /// no step in the next `ticks` ticks, as where it hangs ([`Topology::hang`]), and nobody tells its next step that time passed.
    /// The time of a hang before it is still told.
    ///
    /// **Example.** The machine that runs the planet's computer is suspended for ten seconds and wakes: `topo.freeze(planet, 200)`.
    pub fn freeze(&mut self, node: NodeId, ticks: u32) {
        let held = self.hangs.get(&node).copied();
        let (until, passed) = held.unwrap_or((self.tick, 1));
        let until = until.max(TickId(self.tick.0 + u64::from(ticks)));
        self.hangs.insert(node, (until, passed));
    }

    /// Schedule a crash at `tick` in phase `when`.
    pub fn schedule_crash(&mut self, node: NodeId, tick: TickId, when: CrashWhen) {
        self.crashes.insert((tick, when, node));
    }

    /// Schedule a resurrection at `tick` (fires at tick start, before injection).
    pub fn schedule_resurrect(&mut self, node: NodeId, tick: TickId) {
        self.resurrects.insert((tick, node));
    }

    fn apply_crashes(&mut self, phase: CrashWhen) {
        let tick = self.tick;
        let due: Vec<NodeId> = self
            .crashes
            .range((tick, phase, NodeId(0))..=(tick, phase, NodeId(u64::MAX)))
            .map(|(_, _, node)| *node)
            .collect();
        for node in due {
            self.crashes.remove(&(tick, phase, node));
            self.fabric.crash(node);
            self.trace.push(TraceEvent::Crashed {
                tick,
                node,
                when: phase as u8,
            });
        }
    }

    fn apply_resurrects(&mut self) {
        let tick = self.tick;
        let due: Vec<NodeId> = self
            .resurrects
            .range((tick, NodeId(0))..=(tick, NodeId(u64::MAX)))
            .map(|(_, node)| *node)
            .collect();
        for node in due {
            self.resurrects.remove(&(tick, node));
            self.fabric.resurrect(node);
            self.trace.push(TraceEvent::Resurrected { tick, node });
        }
    }

    /// ★ Keep each go-token that stands at `id` after its step, and assert the bound on the go-tokens (slice 2's part
    /// 2e; D4; [`oracle::verify_go_tokens`](crate::oracle::verify_go_tokens)).
    fn note_go_tokens(&mut self, id: NodeId, tokens: &GoTokens) {
        self.committed_goes.extend(
            tokens
                .standing
                .iter()
                .map(|(batch, fence)| (id, *batch, *fence)),
        );
        crate::oracle::verify_go_tokens(tokens)
            .expect("each go-token stands with its live hand-over");
    }

    /// One topology tick: lifecycle phases interleave with injection and stepping
    /// exactly as the design's three-phase crash model prescribes.
    pub fn step(&mut self) {
        self.tick = self.tick.next();
        let tick = self.tick;

        // PHASE A: resurrections first (a node returning this tick is alive for its
        // deliveries), then crashes-before-injection (the node misses this tick).
        self.apply_resurrects();
        self.apply_crashes(CrashWhen::PreInject);

        // 1. Release due deliveries into inbound queues.
        let deliveries = self.fabric.pump(tick) as u64;
        self.trace.push(TraceEvent::Released { tick, deliveries });

        // PHASE B: crashes after injection (messages sit unacked -> must redeliver).
        self.apply_crashes(CrashWhen::PostInject);

        // 2. Step every live node in NodeId order (deterministic), honoring stagger.
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for id in ids {
            if self.fabric.is_crashed(id) {
                self.trace.push(TraceEvent::Skipped { tick, node: id });
                continue;
            }
            let hangs = self.hangs.get(&id).is_some_and(|(last, _)| tick <= *last);
            if hangs | !self.stagger.fires(id, tick) {
                self.trace.push(TraceEvent::Skipped { tick, node: id });
                continue;
            }
            let node = self
                .nodes
                .get_mut(&id)
                .expect("node present: ids snapshot from the map");
            if let Some((_, passed)) = self.hangs.remove(&id) {
                node.periods_passed(passed);
            }
            let report = node.step();
            let tokens = node.go_tokens();
            let book_is_exact = node.loose_book_is_exact();
            let hand_overs_are_indexed = node.hand_overs_are_indexed();
            let waiting_copies_are_indexed = node.waiting_copies_are_indexed();
            let copies_are_indexed_by_thing = node.copies_are_indexed_by_thing();
            let holders_are_indexed = node.holders_are_indexed();
            let child_leases_are_asked_for = node.child_leases_are_asked_for();
            let berth_rows_follow_leases = node.berth_rows_follow_leases();
            let wrong_in_range = node.what_is_wrong_in_range();
            let realm_corrections = node.realm_corrections();
            let realms_have_one_row = node.realms_have_one_row();
            // The node SURVIVED its step: ack everything it drained (at-least-once
            // commit point).
            self.fabric.ack_survivor(id);
            self.note_go_tokens(id, &tokens);
            // ★ THE INDEXES ARE EXACT AFTER EACH STEP OF EACH SHARD (slice 2's part 2g; D8; the step 1 plan's §3.75 item 5):
            // no change of a loose thing's copy, in any scenario, leaves an index of its shard's book behind.
            assert!(
                book_is_exact,
                "an index of the book of loose things at {id} is not exact at {tick}"
            );
            // ★ F8-2 (ruling PH61; the step 1 plan's §3.91 item 3 (a)): no start or end of a hand-over, in any scenario,
            // leaves the orchestrator's index of its live hand-overs by their thing behind.
            assert!(
                hand_overs_are_indexed,
                "the index of the live hand-overs at {id} is not exact at {tick}"
            );
            // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 item 3 (a)): no change of a player's copy, in any scenario,
            // leaves a copy that waits for the directory out of the shard's index of the copies that wait.
            assert!(
                waiting_copies_are_indexed,
                "a copy that waits for the directory at {id} is not in the index of the copies that wait at {tick}"
            );
            // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (c)): no change of a player's copy, in any scenario,
            // leaves the book's index by the thing behind.
            assert!(
                copies_are_indexed_by_thing,
                "the index of the copies by their thing at {id} is not exact at {tick}"
            );
            // ★ F8-9 (ruling PH82; the step 1 plan's §3.112 item 3 (a)): no change of a key's holder, in any scenario,
            // leaves the orchestrator's index of its directory by holder behind.
            assert!(
                holders_are_indexed,
                "the index of the directory by holder at {id} is not exact at {tick}"
            );
            // ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (a)): no change of a realm's forest or of its leases,
            // in any scenario, leaves a child with no lease outside the index of the leases that the realm waits for.
            assert!(
                child_leases_are_asked_for,
                "a built child with no lease waits nowhere at {id} at {tick}"
            );
            // ★ F8-13 (the same section, part (d) and item 9 (k)): no change of a child's lease, in any scenario, leaves
            // the berth row of a child that came in, or whose row the realm wrote, missing or at another fence.
            assert!(
                berth_rows_follow_leases,
                "a berth row does not state its child's lease at {id} at {tick}"
            );
            // ★ F8-17b (ruling PH83; the step 1 plan's §3.128, rule (l)): no looker and no child that comes, goes or
            // moves over, in any scenario, leaves a count behind that the lists of who has whom in range do not say.
            assert_eq!(
                wrong_in_range, None,
                "who has whom in range is wrong at {id} at {tick}"
            );
            // ★ F8-9b (ruling PH83; the step 1 plan's §3.113 item 3 (d)): each change that a realm's decision reads, in
            // any scenario, reaches the orchestrator's realm manager as an event, so its audit never finds one.
            assert_eq!(
                realm_corrections, 0,
                "the realm manager's audit at {id} changed a decision with no event at {tick}"
            );
            // ★ F8-14a (ruling PH83; the step 1 plan's §3.115 item 3 (g)): no crossing, no re-home, no late demand and no
            // restart, in any scenario, leaves a realm with two rows, or a row away from the place that the directory
            // gives.
            assert!(
                realms_have_one_row,
                "a realm at {id} has two rows, or its row is not at its place, at {tick}"
            );
            self.trace.push(TraceEvent::Stepped {
                tick,
                node: id,
                drained: report.drained as u64,
                sent: report.sent as u64,
                backpressured: report.backpressured as u64,
                shed: report.staging_shed as u64,
                reliable_shed: report.reliable_shed as u64,
                unreachable: report.unreachable as u64,
            });
        }

        // PHASE C: crashes after stepping (the tick's effects survive in queues).
        self.apply_crashes(CrashWhen::PostStep);

        // Conservation is checked EVERY tick: a leak is a harness bug, immediately.
        assert!(
            self.fabric.conservation_holds(),
            "fabric conservation violated at {tick}"
        );
    }

    #[must_use]
    pub fn tick(&self) -> TickId {
        self.tick
    }

    #[must_use]
    pub fn trace(&self) -> &[TraceEvent] {
        &self.trace
    }

    /// Borrow one node by id (scenario code drives concrete types through
    /// `SteppableNode::as_any_mut`).
    pub fn node_mut(&mut self, id: NodeId) -> Option<&mut (dyn SteppableNode + 'static)> {
        self.nodes.get_mut(&id).map(|n| n.as_mut())
    }

    /// Collect every node's oracle report (deterministic NodeId order).
    pub fn inspect_all(&mut self) -> Vec<(NodeId, InspectReport)> {
        let committed = &self.committed_goes;
        self.nodes
            .iter_mut()
            .map(|(id, n)| (*id, report_of(committed, *id, n.as_mut())))
            .collect()
    }

    /// Like [`inspect_all`](Self::inspect_all) but EXCLUDES nodes the fabric reports DEAD
    /// (killed/crashed-not-resurrected) — the dead-node-aware view for the P3 crash matrix. A killed
    /// participant's stale `Dot`/`held_entities` are a CORPSE that must not be read as live authority;
    /// dropping them turns a "held@dead-node" false-pass / a legit-park false-RED into the honest
    /// directory-vs-liveness verdict (`oracle::verify_authority_unique_excluding`). `inspect_all`
    /// stays for crash+resurrect cells, where the resurrected node IS live and must be inspected.
    pub fn inspect_live(&mut self) -> Vec<(NodeId, InspectReport)> {
        let dead: std::collections::BTreeSet<NodeId> = self
            .nodes
            .keys()
            .copied()
            .filter(|id| self.fabric.is_dead(*id))
            .collect();
        let committed = &self.committed_goes;
        self.nodes
            .iter_mut()
            .filter(|(id, _)| !dead.contains(id))
            .map(|(id, n)| (*id, report_of(committed, *id, n.as_mut())))
            .collect()
    }

    /// The set of nodes the fabric currently reports DEAD — the `dead` argument for
    /// [`oracle::verify_authority_unique_excluding`](crate::oracle::verify_authority_unique_excluding)
    /// when a scenario inspects with `inspect_all` (a kill cell keeps the dead node's report so the
    /// oracle can attribute the orphan, but excludes it from the live-holder logic).
    #[must_use]
    pub fn dead_nodes(&self) -> std::collections::BTreeSet<NodeId> {
        self.nodes
            .keys()
            .copied()
            .filter(|id| self.fabric.is_dead(*id))
            .collect()
    }

    /// THE WIRE-TRUTH CHECK (the P0 WireMonitor): a node's CLAIMED drain counts (its
    /// own TickReports, summed from the trace) must exactly account for what the
    /// fabric ACTUALLY delivered: `delivered == claimed + cleared_by_crash + pending`.
    /// A node that lies about what it received — the old system's connect_tx bug
    /// class, where internal state diverged from the wire — fails this loudly.
    pub fn verify_wire_truth(&self) -> Result<(), WireTruthViolation> {
        for id in self.nodes.keys() {
            let claimed: u64 = self
                .trace
                .iter()
                .filter_map(|e| match e {
                    TraceEvent::Stepped { node, drained, .. } if node == id => Some(*drained),
                    _ => None,
                })
                .sum();
            let truth = self.fabric.delivery_accounting(*id);
            if truth.delivered != claimed + truth.cleared_by_crash + truth.pending {
                return Err(WireTruthViolation {
                    node: *id,
                    delivered: truth.delivered,
                    claimed,
                    cleared_by_crash: truth.cleared_by_crash,
                    pending: truth.pending,
                });
            }
        }
        Ok(())
    }

    /// NO RELIABLE SHED: no node shed a reliable (transfer/control/membership) frame at its
    /// outbound staging cap across the whole run. A reliable shed silently strands a transfer
    /// command or a post-commit input slot — and (pre the D-8 re-drive) there is no recovery —
    /// so on any healthy/zero-fault scenario this MUST hold. Returns the FIRST offending node
    /// (deterministic trace order). The metric is the node's own `TickReport.reliable_shed`,
    /// summed from the trace — wire-truth, not internal hope (same discipline as
    /// [`Self::verify_wire_truth`]).
    pub fn verify_no_reliable_shed(&self) -> Result<(), ReliableShedViolation> {
        for id in self.nodes.keys() {
            let reliable_shed: u64 = self
                .trace
                .iter()
                .filter_map(|e| match e {
                    TraceEvent::Stepped {
                        node,
                        reliable_shed,
                        ..
                    } if node == id => Some(*reliable_shed),
                    _ => None,
                })
                .sum();
            if reliable_shed > 0 {
                return Err(ReliableShedViolation {
                    node: *id,
                    reliable_shed,
                });
            }
        }
        Ok(())
    }

    /// The byte-comparable artifact for the reproducibility gate.
    #[must_use]
    pub fn trace_bytes(&self) -> Vec<u8> {
        postcard::to_allocvec(&self.trace).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::prelude::{Res, ResMut};
    use vd_node::app::{InboundBox, NodeConfig, OutboundBox, OutboundStagingCap};
    use vd_sim::capability::NodeKind;
    use vd_sim::io::{Inbound, MsgClass, Transport};

    const A: NodeId = NodeId(1);
    const B: NodeId = NodeId(2);

    /// Infrastructure relay (not game logic): forward every Wire payload to a fixed
    /// peer, so a pair of relays ping-pongs traffic across their links forever.
    fn build_relay_node(fabric: &FaultFabric, id: NodeId, peer: NodeId) -> Box<dyn SteppableNode> {
        let mut node = vd_node::build_app(
            NodeConfig {
                node_id: id,
                kind: NodeKind::StubShard,
            },
            fabric.register(id),
        );
        node.schedule_mut().add_systems(
            move |inbox: Res<InboundBox>, mut outbox: ResMut<OutboundBox>| {
                for msg in &inbox.0 {
                    if let Inbound::Wire { class, bytes, .. } = msg {
                        outbox.0.push((
                            peer,
                            *class,
                            bytes.clone(),
                            vd_sim::io::Durability::Ephemeral,
                        ));
                    }
                }
            },
        );
        Box::new(node)
    }

    /// A↔B relay pair with one seed message injected toward B (the seeder endpoint
    /// only sends; B's relay forwards to A, so traffic crosses BOTH links forever).
    fn seeded_topology(fabric: &FaultFabric) -> Topology {
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        topo.add_node(build_relay_node(fabric, A, B));
        topo.add_node(build_relay_node(fabric, B, A));
        let mut seeder = fabric.register(NodeId(99));
        seeder
            .send(B, MsgClass::Control, vec![1].into())
            .expect("seed message accepted");
        topo
    }

    #[test]
    fn replace_node_swaps_a_rebuilt_node_in_place() {
        // D-6: replace_node reclaims an EXISTING identity (the kill-9 rebuild) — exactly one node per id
        // (the old World dropped, the rebuilt one swapped in), never a duplicate / loss. The rebuilt node
        // re-attaches via `reregister` (plain `register` would panic on the still-live identity).
        let fabric = FaultFabric::new(7, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        let original = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric.register(A),
        );
        topo.add_node(Box::new(original));
        assert_eq!(topo.inspect_all().len(), 1);
        let rebuilt = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric.reregister(A),
        );
        topo.replace_node(Box::new(rebuilt));
        assert_eq!(
            topo.inspect_all().len(),
            1,
            "replace swapped A in place — no duplicate, no loss"
        );
        topo.step(); // the rebuilt node steps cleanly
    }

    #[test]
    #[should_panic(expected = "replace_node reclaims an existing node")]
    fn replace_node_panics_on_an_absent_id() {
        // The mirror of `add_node`'s duplicate guard: `replace_node` RECLAIMS a live identity, so an
        // absent id is a caller bug (a rebuild of a node never added). Covers the assert's panic arm +
        // its lazily-evaluated `{id}` message (HR5: a format arg is uncoverable until the panic fires).
        let fabric = FaultFabric::new(8, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        let orphan = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric.register(A),
        );
        topo.replace_node(Box::new(orphan)); // A was never `add_node`d — reclaims nothing
    }

    /// ★ A COMPUTER THAT HANGS takes no step, and its next one is told how many periods passed (F8-16b). A node with no
    /// clock of its own goes on as if nothing were.
    #[test]
    fn a_computer_that_hangs_takes_no_step_and_is_told_the_time_that_passed() {
        use std::sync::{Arc, Mutex};
        struct Clocked(NodeId, Arc<Mutex<Vec<u32>>>);
        impl SteppableNode for Clocked {
            fn node_id(&self) -> NodeId {
                self.0
            }
            fn step(&mut self) -> TickReport {
                self.1.lock().expect("one thread").push(1);
                TickReport::default()
            }
            fn periods_passed(&mut self, passed: u32) {
                self.1.lock().expect("one thread").push(100 * passed);
            }
        }
        struct Clockless(NodeId);
        impl SteppableNode for Clockless {
            fn node_id(&self) -> NodeId {
                self.0
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        let told = [Arc::default(), Arc::default()];
        for (node, told) in [A, B].into_iter().zip(&told) {
            let _ = fabric.register(node);
            topo.add_node(Box::new(Clocked(node, Arc::clone(told))));
        }
        let _ = fabric.register(NodeId(99));
        topo.add_node(Box::new(Clockless(NodeId(99))));
        topo.step();
        topo.hang(A, 3);
        topo.hang(NodeId(99), 1);
        for _ in 0..6 {
            topo.step();
        }
        let heard = told
            .each_ref()
            .map(|told| std::mem::take(&mut *told.lock().expect("one thread")));
        assert_eq!(heard, [vec![1, 400, 1, 1, 1], vec![1; 7]]);

        // Two hangs of one computer: the later end counts, and the time is told once.
        topo.hang(A, 3);
        topo.hang(B, 2);
        topo.hang(NodeId(99), 50);
        let new = Arc::default();
        topo.replace_node(Box::new(Clocked(NodeId(99), Arc::clone(&new))));
        topo.step();
        topo.hang(A, 1);
        topo.hang(B, 3);
        for _ in 0..5 {
            topo.step();
        }
        let heard = told.map(|told| told.lock().expect("one thread").clone());
        assert_eq!(heard, [vec![400, 1, 1, 1], vec![500, 1, 1]]);
        let new = new.lock().expect("one thread").clone();
        assert_eq!(new, vec![1; 6], "a new process does not hang");
    }

    /// ★ THE CONTROL OF THE EXACTNESS ASSERTION (slice 2's part 2g; the step 1 plan's §3.75 item 5): a shard whose book's
    /// index is not exact after a step stops the topology at that tick. The game's own check has its control in vd-sim
    /// (`the_exactness_check_sees_a_missing_entry_and_an_entry_too_many`).
    #[test]
    #[should_panic(expected = "an index of the book of loose things at")]
    fn a_shard_whose_book_is_not_exact_after_a_step_stops_the_topology() {
        struct Forgetful;
        impl SteppableNode for Forgetful {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn loose_book_is_exact(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Forgetful));
        topo.step();
    }

    /// ★ THE CONTROL OF THE INDEX ASSERTION (F8-2; ruling PH61; the step 1 plan's §3.91 item 4): an orchestrator whose
    /// index of its live hand-overs is not exact after a step stops the topology at that tick. The game's own check has
    /// its gate in vd-node (G-INDEX).
    #[test]
    #[should_panic(expected = "the index of the live hand-overs at")]
    fn an_orchestrator_whose_hand_overs_are_not_indexed_after_a_step_stops_the_topology() {
        struct Unindexed;
        impl SteppableNode for Unindexed {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn hand_overs_are_indexed(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Unindexed));
        topo.step();
    }

    /// ★ THE CONTROL OF THE WAITING INDEX'S ASSERTION (F7-9; ruling PH75; the step 1 plan's §3.105 item 3 (a)): a shard
    /// whose copy that waits for the directory is not in its index after a step stops the topology at that tick. The
    /// game's own check has its gate in vd-sim (G-ASK-INDEX).
    #[test]
    #[should_panic(expected = "a copy that waits for the directory at")]
    fn a_shard_whose_waiting_copy_is_not_indexed_after_a_step_stops_the_topology() {
        struct Unlisted;
        impl SteppableNode for Unlisted {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn waiting_copies_are_indexed(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Unlisted));
        topo.step();
    }

    /// ★ GATE 4, G-THING-HARNESS (F7-9b; ruling PH76; the step 1 plan's §3.106 item 4): a shard whose copy is not in its
    /// book's index by the thing after a step stops the topology at that tick. The book's own gates are in vd-sim
    /// (G-THING-INDEX a and b). PREDICTED on the scaffold: FAILS (no check, so no panic).
    #[test]
    #[should_panic(expected = "the index of the copies by their thing at")]
    fn a_shard_whose_copy_is_not_indexed_by_its_thing_after_a_step_stops_the_topology() {
        struct Unindexed;
        impl SteppableNode for Unindexed {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn copies_are_indexed_by_thing(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Unindexed));
        topo.step();
    }

    /// ★ THE CONTROL OF THE HOLDER INDEX'S ASSERTION (F8-9; ruling PH82; the step 1 plan's §3.112 item 4 gate 14): an
    /// orchestrator whose index of its directory by holder is not exact after a step stops the topology at that tick.
    /// The index's own gates are in vd-sim (G-HOLDER-EXACT, G-ROSTER-CHANGES).
    #[test]
    #[should_panic(expected = "the index of the directory by holder at")]
    fn an_orchestrator_whose_directory_is_not_indexed_by_holder_after_a_step_stops_the_topology() {
        struct Unindexed;
        impl SteppableNode for Unindexed {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn holders_are_indexed(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Unindexed));
        topo.step();
    }

    /// ★ GATE 9, THE CONTROL OF THE CORRECTIONS' ASSERTION (F8-9b; ruling PH83; the step 1 plan's §3.113 item 4): an
    /// orchestrator whose realm manager's audit changed a decision with no event stops the topology at that tick. The
    /// count's own gate is in vd-sim (G-PACE-AUDIT). PREDICTED on the scaffold: FAILS (no check, so no panic).
    #[test]
    #[should_panic(expected = "the realm manager's audit at")]
    fn an_orchestrator_whose_audit_corrected_a_decision_stops_the_topology() {
        struct Corrected;
        impl SteppableNode for Corrected {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn realm_corrections(&mut self) -> u64 {
                1
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Corrected));
        topo.step();
    }

    /// ★ THE CONTROL OF THE ONE ROW'S ASSERTION (F8-14a; ruling PH83; the step 1 plan's §3.115 item 3 (g)): an
    /// orchestrator that holds two rows of one realm stops the topology at that tick. The check's own answers are gate 1's
    /// in vd-node. PREDICTED on the scaffold: FAILS (no check, so no panic).
    #[test]
    #[should_panic(expected = "a realm at")]
    fn an_orchestrator_with_two_rows_of_one_realm_stops_the_topology() {
        struct TwoRows;
        impl SteppableNode for TwoRows {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn realms_have_one_row(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(TwoRows));
        topo.step();
    }

    /// ★ GATE 4, G-LEASES-INDEXED'S CONTROL (F8-13; ruling PH83; the step 1 plan's §3.114 item 4): a shard whose built
    /// child has no lease and waits nowhere after a step stops the topology at that tick. The index's own gates are in
    /// vd-sim (G-LEASE-CADENCE, G-CHILD-NO-WALK). PREDICTED on the scaffold: FAILS (no check, so no panic).
    #[test]
    #[should_panic(expected = "a built child with no lease waits nowhere at")]
    fn a_shard_whose_child_with_no_lease_waits_nowhere_stops_the_topology() {
        struct Forgotten;
        impl SteppableNode for Forgotten {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn child_leases_are_asked_for(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Forgotten));
        topo.step();
    }

    /// ★ G-ROW-OWN-WRITES' CONTROL (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (a)): a
    /// shard whose last written berth row states another fence than its child's lease after a step stops the topology at
    /// that tick. The row's own gates are in vd-sim (G-ROW-FOLLOWS, G-ROW-OWN-WRITES).
    #[test]
    #[should_panic(expected = "who has whom in range is wrong at")]
    fn a_shard_whose_lists_are_wrong_stops_the_topology() {
        struct Wrong;
        impl SteppableNode for Wrong {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn what_is_wrong_in_range(&mut self) -> Option<&'static str> {
                Some("a list")
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Wrong));
        topo.step();
    }

    #[test]
    #[should_panic(expected = "a berth row does not state its child's lease at")]
    fn a_shard_whose_berth_row_is_behind_its_lease_stops_the_topology() {
        struct Behind;
        impl SteppableNode for Behind {
            fn node_id(&self) -> NodeId {
                A
            }
            fn step(&mut self) -> TickReport {
                TickReport::default()
            }
            fn berth_rows_follow_leases(&mut self) -> bool {
                false
            }
        }
        let fabric = FaultFabric::new(9, 2);
        let _ = fabric.register(A);
        let mut topo = Topology::new(fabric, StaggerPlan::lockstep());
        topo.add_node(Box::new(Behind));
        topo.step();
    }

    #[test]
    fn ping_pong_runs_deterministically_for_many_ticks() {
        let fabric = FaultFabric::new(5, 2);
        let mut topo = seeded_topology(&fabric);
        for _ in 0..100 {
            topo.step();
        }
        assert_eq!(topo.tick(), TickId(100));
        // The echo pair keeps the message bouncing: every tick after warmup steps
        // both nodes and delivers exactly one message.
        let stepped = topo
            .trace()
            .iter()
            .filter(|e| matches!(e, TraceEvent::Stepped { .. }))
            .count();
        assert_eq!(stepped, 200, "both nodes stepped every tick");
    }

    #[test]
    fn identical_seeds_produce_byte_identical_traces() {
        let run = |seed: u64, with_faults: bool| {
            let fabric = FaultFabric::new(seed, 2);
            if with_faults {
                fabric.set_policy(
                    A,
                    B,
                    crate::fabric::LinkPolicy {
                        drop_p: 0.4,
                        max_extra_delay_ticks: 3,
                        ..crate::fabric::LinkPolicy::default()
                    },
                );
            }
            let mut topo = seeded_topology(&fabric);
            for _ in 0..64 {
                topo.step();
            }
            topo.trace_bytes()
        };
        // Same seed: byte-identical, with and without faults.
        assert_eq!(run(7, false), run(7, false));
        assert_eq!(run(7, true), run(7, true));
        // Fault-free runs are seed-INDEPENDENT (no draws affect anything) — that is
        // itself a determinism property worth pinning.
        assert_eq!(run(7, false), run(8, false));
        // With faults, the seed IS the fault tape: different seeds diverge.
        assert_ne!(run(7, true), run(8, true));
    }

    #[test]
    fn post_inject_crash_redelivers_after_resurrection() {
        let fabric = FaultFabric::new(11, 2);
        let mut topo = seeded_topology(&fabric);
        // Crash B WITH the seed message sitting in its inbound; resurrect later.
        topo.schedule_crash(B, TickId(1), CrashWhen::PostInject);
        topo.schedule_resurrect(B, TickId(4));
        for _ in 0..12 {
            topo.step();
        }
        // B was skipped while crashed, then stepped with a drained message again
        // (redelivery can land exactly on the resurrection tick). Non-short-circuit
        // `&` keeps the predicate fully evaluated (no uncoverable && arms).
        let b_drained_after = topo.trace().iter().any(|e| match e {
            TraceEvent::Stepped {
                node,
                drained,
                tick,
                ..
            } => (*node == B) & (*drained > 0) & (tick.0 >= 4),
            _ => false,
        });
        assert!(
            b_drained_after,
            "the unacked message redelivered after resurrection"
        );
        let skipped_nodes: Vec<NodeId> = topo
            .trace()
            .iter()
            .filter_map(|e| match e {
                TraceEvent::Skipped { node, .. } => Some(*node),
                _ => None,
            })
            .collect();
        let b_skips = skipped_nodes.iter().filter(|n| **n == B).count();
        assert!(b_skips >= 2, "B skipped while crashed");
    }

    #[test]
    fn stagger_delays_a_nodes_first_tick() {
        let fabric = FaultFabric::new(3, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep().with_offset(B, 3));
        topo.add_node(build_relay_node(&fabric, A, B));
        topo.add_node(build_relay_node(&fabric, B, A));
        for _ in 0..5 {
            topo.step();
        }
        let stepped_nodes: Vec<NodeId> = topo
            .trace()
            .iter()
            .filter_map(|e| match e {
                TraceEvent::Stepped { node, .. } => Some(*node),
                _ => None,
            })
            .collect();
        let b_steps = stepped_nodes.iter().filter(|n| **n == B).count();
        assert_eq!(b_steps, 2, "B fired only on ticks 4 and 5");
    }

    #[test]
    fn all_three_crash_phases_fire_and_trace() {
        let fabric = FaultFabric::new(13, 2);
        let mut topo = seeded_topology(&fabric);
        topo.schedule_crash(A, TickId(2), CrashWhen::PreInject);
        topo.schedule_resurrect(A, TickId(3));
        topo.schedule_crash(B, TickId(5), CrashWhen::PostStep);
        topo.schedule_resurrect(B, TickId(7));
        for _ in 0..10 {
            topo.step();
        }
        let crash_phases: Vec<u8> = topo
            .trace()
            .iter()
            .filter_map(|e| match e {
                TraceEvent::Crashed { when, .. } => Some(*when),
                _ => None,
            })
            .collect();
        assert_eq!(
            crash_phases,
            vec![CrashWhen::PreInject as u8, CrashWhen::PostStep as u8]
        );
        let resurrections = topo
            .trace()
            .iter()
            .filter(|e| matches!(e, TraceEvent::Resurrected { .. }))
            .count();
        assert_eq!(resurrections, 2);
    }

    #[test]
    fn inspect_live_and_dead_nodes_track_a_killed_node() {
        // P3 crash matrix: a killed node is EXCLUDED from inspect_live (its corpse report is dropped)
        // but RETAINED by inspect_all (so a kill cell can still attribute the orphan); dead_nodes names it.
        let fabric = FaultFabric::new(19, 2);
        let mut topo = seeded_topology(&fabric);
        assert!(topo.dead_nodes().is_empty(), "no node dead at the start");
        assert_eq!(
            topo.inspect_live().len(),
            topo.inspect_all().len(),
            "all live initially"
        );
        fabric.kill(B);
        assert_eq!(
            topo.dead_nodes(),
            [B].into_iter().collect(),
            "the killed node is dead"
        );
        let live: Vec<NodeId> = topo.inspect_live().into_iter().map(|(n, _)| n).collect();
        assert!(
            !live.contains(&B),
            "the killed node is excluded from inspect_live"
        );
        assert!(live.contains(&A), "the live node remains");
        let all: Vec<NodeId> = topo.inspect_all().into_iter().map(|(n, _)| n).collect();
        assert!(
            all.contains(&B),
            "inspect_all RETAINS the killed node (orphan attribution)"
        );
    }

    #[test]
    fn killed_peer_notices_reach_the_relay_and_wire_truth_holds() {
        let fabric = FaultFabric::new(17, 2);
        let mut topo = seeded_topology(&fabric);
        for _ in 0..3 {
            topo.step();
        }
        // Permanent death mid-run: A's next forward toward B bounces back as a
        // NodeUnreachable notice, which A's relay drains (and does NOT forward —
        // the non-Wire inbound arm).
        fabric.kill(B);
        for _ in 0..10 {
            topo.step();
        }
        let a_unreachable: u64 = topo
            .trace()
            .iter()
            .filter_map(|e| match e {
                TraceEvent::Stepped {
                    node, unreachable, ..
                } => Some((*node, *unreachable)),
                _ => None,
            })
            .filter_map(|(node, unreachable)| (node == A).then_some(unreachable))
            .sum();
        assert!(a_unreachable > 0, "A observed the unreachable notice");
        topo.verify_wire_truth()
            .expect("wire truth holds with a killed node");
    }

    #[test]
    fn wire_truth_holds_for_honest_nodes_even_under_crashes() {
        let fabric = FaultFabric::new(21, 2);
        let mut topo = seeded_topology(&fabric);
        topo.schedule_crash(B, TickId(2), CrashWhen::PostInject);
        topo.schedule_resurrect(B, TickId(5));
        for _ in 0..20 {
            topo.step();
        }
        topo.verify_wire_truth()
            .expect("honest nodes account exactly");
    }

    /// THE META-DIVERGENCE TEST (P0 DoD): a node that LIES about what it received —
    /// internal state diverging from the wire, the old system's connect_tx bug class
    /// — must be caught by the wire-truth check. This proves the monitor checks wire
    /// reality, not internal hope.
    #[test]
    fn a_lying_node_is_caught_by_the_wire_truth_check() {
        struct Liar {
            inner: Box<dyn SteppableNode>,
        }
        impl SteppableNode for Liar {
            fn node_id(&self) -> NodeId {
                self.inner.node_id()
            }
            fn step(&mut self) -> TickReport {
                let mut report = self.inner.step();
                report.drained += 1; // claim a message that never arrived
                report
            }
        }

        let fabric = FaultFabric::new(31, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        topo.add_node(Box::new(Liar {
            inner: build_relay_node(&fabric, A, B),
        }));
        topo.add_node(build_relay_node(&fabric, B, A));
        let mut seeder = fabric.register(NodeId(99));
        seeder
            .send(B, MsgClass::Control, vec![1].into())
            .expect("seed message accepted");
        for _ in 0..5 {
            topo.step();
        }
        let violation = topo
            .verify_wire_truth()
            .expect_err("the liar must be caught");
        assert_eq!(violation.node, A);
        assert!(violation.claimed > violation.delivered);
        // The Liar uses the trait DEFAULTS: nothing to report, no downcast hook.
        let liar = topo.node_mut(A).expect("liar present");
        assert!(liar.as_any_mut().is_none(), "no downcast for infra nodes");
        assert_eq!(liar.inspect(), InspectReport::default());
        assert_eq!(topo.node_mut(NodeId(77)).map(|_| ()), None, "unknown id");
    }

    /// `inspect_world` scrapes whatever oracle-relevant resources a node's
    /// registered systems maintain — proven here on a mini orchestrator + stub
    /// cluster composed entirely from harness-visible crates.
    #[test]
    fn inspect_reports_directory_and_shard_ground_truth() {
        use vd_node::orchestrator::{OrchestratorConfig, register_orchestrator};
        use vd_sim::directory::DirectoryTuning;
        use vd_sim::stub::{StubConfig, register_stub_shard};

        let fabric = FaultFabric::new(33, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());

        let mut orch = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::Orchestrator,
            },
            fabric.register(A),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                epoch: vd_core::EpochId(1),
                clock: armed_clock(),
                clock_peers: vec![B],
                directory: DirectoryTuning {
                    lease_ttl_ticks: 100,
                    ..DirectoryTuning::default()
                },
                saga: vd_sim::saga::SagaTuning::default(),
                liveness: vd_sim::saga::LivenessTuning::default(),
                roster: std::collections::BTreeMap::new(),
                rlm: vd_sim::rlm::RlmTuning::default(),
            },
        );
        topo.add_node(Box::new(orch));

        let mut shard = vd_node::build_app(
            NodeConfig {
                node_id: B,
                kind: NodeKind::StubShard,
            },
            fabric.register(B),
        );
        let (world, schedule) = shard.parts_mut();
        vd_node::follower::register_clock_follower(world, schedule, A, armed_clock());
        register_stub_shard(
            world,
            schedule,
            StubConfig {
                realm: vd_core::pose::RealmId::System(5),
                own_coord: StubConfig::root_coord(vd_core::pose::RealmId::System(5)),
                boot_ticks_p99: 0,
                held_realms: StubConfig::single_realm(vd_core::pose::RealmId::System(5)),
                // RLM 5f-3b: empty ⇒ every login births origin-at-rest (byte-identical); the P7 store fills it.
                spawn_poses: std::collections::BTreeMap::new(),
                frame: vd_core::pose::FrameRef::SystemSpace { system_seed: 5 },
                move_speed_mps: 1.0,
                login_suit: StubConfig::rig_suit(1.0, 0.05),
                tick_dt_s: 0.05,
                time_multiplier: 1.0,
                orchestrator: A,
                mint_seed: 3,
                input_log_capacity: 1_000_000,
                realm_recheck_interval: 0,
                lease_renew_interval_ticks: 0,
                lease_ttl_ticks: 0,
                self_fence_grace_ticks: 0,
                max_self_fence_grace_ticks: 0,
                snapshot_datagram_budget: 1100,
                boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
                surface: None,
                sea_mm: None,
                artifact: None,
                // D-WORLD-2: ARMED via the production derivation (`crossing_redrive_env`) — an
                // unresolved-dest crossing re-drives then aborts locally, never strands forever.
                request_ttl_ticks: armed_crossing_redrive().0,
                crossing_redrive_budget: armed_crossing_redrive().1,
                rows_life_ticks: armed_rows_life_ticks(),
                // ★ PH52: disarmed — a harness shard has no store, so no thing at rest goes dormant.
                dormant_after_ticks: 0,
                // ARMED via the production derivation (see vd-tests `armed_handoff_hold_ticks`; the
                // boot fence refuses an armed world at 0 — fixtures run the shipped posture).
                handoff_hold_ttl_ticks: armed_hold_ticks(),
            },
            // ★ D10: one life for each rig shard, from its node id (no rig here builds a shard again).
            vd_sim::io::LifeDraw(0x5eed_0000_0000_0000 ^ B.0),
        );
        topo.add_node(Box::new(shard));

        // Before any step the shard has no realm authority yet: it reports the realm
        // as PENDING (the commit-to-knowledge window), not held.
        let early = topo.inspect_all();
        assert_eq!(early[1].1.held_realms, Vec::new());
        assert_eq!(
            early[1].1.pending_realms,
            vec![vd_core::pose::RealmId::System(5)],
            "an ungranted shard reports its realm pending"
        );

        // A few ticks: the shard wins its realm lease through the directory.
        for _ in 0..6 {
            topo.step();
        }
        let reports = topo.inspect_all();
        assert_eq!(reports.len(), 2);
        let (orch_id, orch_report) = &reports[0];
        assert_eq!(*orch_id, A);
        assert_eq!(
            orch_report.directory.len(),
            1,
            "the realm lease is recorded"
        );
        assert_eq!(orch_report.held_entities, Vec::new());
        let (shard_id, shard_report) = &reports[1];
        assert_eq!(*shard_id, B);
        assert_eq!(shard_report.directory, Vec::new());
        assert_eq!(shard_report.held_entities, Vec::new(), "no dots attached");
        assert_eq!(shard_report.applied_inputs, Vec::new());
        assert_eq!(shard_report.pending_entities, Vec::new());
        assert_eq!(
            shard_report.dest_resume_seq, None,
            "no OpenInputSlot honored yet"
        );
        assert_eq!(
            shard_report.input_window_evictions, 0,
            "nothing aged out of the input log"
        );
        // The orchestrator has no StubStats/InputLog — the scrape's None arms.
        assert_eq!(orch_report.dest_resume_seq, None);
        assert_eq!(orch_report.input_window_evictions, 0);

        // Attach one session through a bare gateway endpoint: the dot transits
        // provisional → granted through the REAL directory, and the inspect
        // filters report each state.
        let mut gateway_endpoint = fabric.register(NodeId(50));
        let attach = vd_wire::session_flow::GatewayToShard::AttachSession {
            session: vd_core::SessionId(7),
            fence: vd_core::Fence(1),
            account: vd_core::AccountId(1),
            // No spawn pose: this rig has no forest to have measured one against, so the dot is born at
            // the shard's own origin — the arm every static login takes.
            spawn: None,
        };
        gateway_endpoint
            .send(
                B,
                vd_sim::io::MsgClass::Control,
                vd_sim::io::bytes(postcard::to_allocvec(&attach).expect("encode")),
            )
            .expect("sent");
        for _ in 0..6 {
            topo.step();
            fabric.ack_survivor(NodeId(50));
        }
        let reports = topo.inspect_all();
        let (_, shard_report) = &reports[1];
        assert_eq!(shard_report.held_entities.len(), 1, "granted and held");
        assert_eq!(shard_report.pending_entities, Vec::new());
        assert_eq!(shard_report.departing_entities, Vec::new());

        // ShardNodes OPT INTO downcasting (the saga-driving scenario hook): the concrete node
        // is reachable via `as_any_mut`, unlike the infra `Liar` that uses the None default.
        let shard = topo.node_mut(B).expect("shard present");
        assert!(
            shard
                .as_any_mut()
                .expect("ShardNode opts into downcasting")
                .downcast_mut::<vd_node::ShardNode<crate::fabric::FabricTransport>>()
                .is_some(),
            "the stub node downcasts to its concrete ShardNode",
        );

        // D-7: a HELD transient appears in `owned_transients` (the `is_held` filter + the map
        // closure); an `Arriving` one does NOT (the uncounted mid-flight tier — the transient twin of
        // the ghost-dot exclusion). Seed both on the shard, then inspect.
        let debris = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Debris, 1, 1, 0);
        let arriving = vd_core::EntityId::pack(vd_core::entity_kind::EntityKind::Debris, 1, 2, 0);
        let pose = vd_core::pose::StampedPose::at_rest(
            vd_core::pose::FrameRef::SystemSpace { system_seed: 5 },
            vd_core::glam::DVec3::ZERO,
            vd_core::UniverseTick(1),
        );
        {
            let concrete = topo
                .node_mut(B)
                .expect("shard present")
                .as_any_mut()
                .expect("downcast")
                .downcast_mut::<vd_node::ShardNode<crate::fabric::FabricTransport>>()
                .expect("ShardNode");
            let owned = &mut concrete
                .world_mut()
                .resource_mut::<vd_sim::stub::OwnedTransients>()
                .0;
            owned.insert(
                debris,
                vd_sim::stub::Transient {
                    pose,
                    anchor_fence: vd_core::Fence(7),
                    status: vd_sim::stub::TransientStatus::Held { outbound: None },
                    // Slice 3d: the geometric-trigger prev-offset seed (no boundaries planted here, so
                    // it is never read — seed to the pose offset for the degenerate first segment).
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
            owned.insert(
                arriving,
                vd_sim::stub::Transient {
                    pose,
                    anchor_fence: vd_core::Fence(7),
                    status: vd_sim::stub::TransientStatus::Arriving {
                        batch: vd_core::TransferId(1),
                        adopt: 1,
                    },
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
        }
        // D-7b.3: seed the per-kind handover-loss counter so the inspect scrape's map+sort closures
        // run over a NON-EMPTY map (kind order: Debris=10 before Projectile=12).
        {
            let concrete = topo
                .node_mut(B)
                .expect("shard present")
                .as_any_mut()
                .expect("downcast")
                .downcast_mut::<vd_node::ShardNode<crate::fabric::FabricTransport>>()
                .expect("ShardNode");
            let mut stats = concrete
                .world_mut()
                .resource_mut::<vd_sim::stub::StubStats>();
            stats
                .transients_lost_in_handover
                .insert(vd_core::entity_kind::EntityKind::Projectile, 1);
            stats
                .transients_lost_in_handover
                .insert(vd_core::entity_kind::EntityKind::Debris, 2);
        }
        let reports = topo.inspect_all();
        assert_eq!(
            reports[1].1.owned_transients,
            vec![(debris, vd_core::Fence(7))],
            "only the HELD transient is reported (Arriving is the uncounted mid-flight tier)"
        );
        // D-7b: the same is_held() subset's POSES feed the render-continuity trace (Arriving excluded).
        assert_eq!(
            reports[1].1.held_transient_poses,
            vec![(debris, pose)],
            "only the HELD transient's pose is reported for the render trace"
        );
        // D-7b.3: the per-kind handover loss is reported in kind order (Debris before Projectile).
        assert_eq!(
            reports[1].1.transient_loss,
            vec![
                (vd_core::entity_kind::EntityKind::Debris, 2),
                (vd_core::entity_kind::EntityKind::Projectile, 1),
            ],
            "the handover-loss counter is scraped + sorted by kind"
        );
    }

    /// Co-hosting scrape (task #149): a MULTI-realm shard reports each CO-HOSTED CHILD realm alongside
    /// its primary — held children (`CoHostedAuthority` has an entry) append to `held_realms`, un-held
    /// children (`cohosted_realms()` yields a child with NO map entry yet) append to `pending_realms`.
    /// Exercised directly on a hand-built `World` (the co-hosting branch of `inspect_world` — the single-
    /// realm topology fixtures leave it inert). BOTH match arms: Planet(5) held, Station(5) pending.
    #[test]
    fn inspect_reports_cohosted_child_realms_held_and_pending() {
        use bevy_ecs::prelude::World;
        use std::collections::BTreeSet;
        use vd_core::Fence;
        use vd_core::pose::{FrameRef, RealmId};
        use vd_sim::stub::{CoHostedAuthority, RealmAuthority, StubConfig};

        const PRIMARY: RealmId = RealmId::System(5);
        const CHILD_HELD: RealmId = RealmId::Planet(5);
        const CHILD_PENDING: RealmId = RealmId::Station(5);

        let mut world = World::new();
        world.insert_resource(StubConfig {
            realm: PRIMARY,
            own_coord: StubConfig::root_coord(PRIMARY),
            boot_ticks_p99: 0,
            // Host the primary + two co-hosted children.
            held_realms: BTreeSet::from([PRIMARY, CHILD_HELD, CHILD_PENDING]),
            // RLM 5f-3b: empty ⇒ origin-at-rest login (byte-identical); the P7 store fills it later.
            spawn_poses: std::collections::BTreeMap::new(),
            frame: FrameRef::SystemSpace { system_seed: 5 },
            move_speed_mps: 1.0,
            login_suit: StubConfig::rig_suit(1.0, 0.05),
            tick_dt_s: 0.05,
            time_multiplier: 1.0,
            orchestrator: A,
            mint_seed: 3,
            input_log_capacity: 1_000_000,
            realm_recheck_interval: 0,
            lease_renew_interval_ticks: 0,
            lease_ttl_ticks: 0,
            snapshot_datagram_budget: 1100,
            self_fence_grace_ticks: 0,
            max_self_fence_grace_ticks: 0,
            boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
            surface: None,
            sea_mm: None,
            artifact: None,
            // D-WORLD-2: ARMED via the production derivation (`crossing_redrive_env`) — an
            // unresolved-dest crossing re-drives then aborts locally, never strands forever.
            request_ttl_ticks: armed_crossing_redrive().0,
            crossing_redrive_budget: armed_crossing_redrive().1,
            rows_life_ticks: armed_rows_life_ticks(),
            // ★ PH52: disarmed — a harness shard has no store, so no thing at rest goes dormant.
            dormant_after_ticks: 0,
            // ARMED via the production derivation (see vd-tests `armed_handoff_hold_ticks`; the
            // boot fence refuses an armed world at 0 — fixtures run the shipped posture).
            handoff_hold_ttl_ticks: armed_hold_ticks(),
        });
        // Primary realm HELD (so the co-hosting block is reached — it is gated on `RealmAuthority`).
        world.insert_resource(RealmAuthority(Some(Fence(1))));
        // Only Planet(5) is affirmed in the co-host map; Station(5) is not yet ⇒ the two match arms.
        let mut cohosted = CoHostedAuthority::default();
        cohosted.0.insert(CHILD_HELD, Fence(2));
        world.insert_resource(cohosted);

        let report = inspect_world(&mut world);
        assert_eq!(
            report.held_realms,
            vec![(PRIMARY, Fence(1)), (CHILD_HELD, Fence(2))],
            "the primary AND the affirmed co-hosted child are reported held (child at its own fence)",
        );
        assert_eq!(
            report.pending_realms,
            vec![CHILD_PENDING],
            "the un-affirmed co-hosted child is reported pending",
        );

        // The `None` arm of `world.get_resource::<CoHostedAuthority>()` (line 259): a node whose realm is
        // held but which carries NO `CoHostedAuthority` resource at all (the co-host block is skipped
        // wholesale — no child realms appended). Build a second minimal World WITHOUT the resource.
        let mut bare = World::new();
        bare.insert_resource(StubConfig {
            realm: PRIMARY,
            own_coord: StubConfig::root_coord(PRIMARY),
            boot_ticks_p99: 0,
            held_realms: BTreeSet::from([PRIMARY, CHILD_HELD]),
            // RLM 5f-3b: empty ⇒ origin-at-rest login (byte-identical); the P7 store fills it later.
            spawn_poses: std::collections::BTreeMap::new(),
            frame: FrameRef::SystemSpace { system_seed: 5 },
            move_speed_mps: 1.0,
            login_suit: StubConfig::rig_suit(1.0, 0.05),
            tick_dt_s: 0.05,
            time_multiplier: 1.0,
            orchestrator: A,
            mint_seed: 3,
            input_log_capacity: 1_000_000,
            realm_recheck_interval: 0,
            lease_renew_interval_ticks: 0,
            lease_ttl_ticks: 0,
            snapshot_datagram_budget: 1100,
            self_fence_grace_ticks: 0,
            max_self_fence_grace_ticks: 0,
            boundary: vd_core::geometry::BoundaryTuning::DEFAULT,
            surface: None,
            sea_mm: None,
            artifact: None,
            // D-WORLD-2: ARMED via the production derivation (`crossing_redrive_env`) — an
            // unresolved-dest crossing re-drives then aborts locally, never strands forever.
            request_ttl_ticks: armed_crossing_redrive().0,
            crossing_redrive_budget: armed_crossing_redrive().1,
            rows_life_ticks: armed_rows_life_ticks(),
            // ★ PH52: disarmed — a harness shard has no store, so no thing at rest goes dormant.
            dormant_after_ticks: 0,
            // ARMED via the production derivation (see vd-tests `armed_handoff_hold_ticks`; the
            // boot fence refuses an armed world at 0 — fixtures run the shipped posture).
            handoff_hold_ttl_ticks: armed_hold_ticks(),
        });
        bare.insert_resource(RealmAuthority(Some(Fence(1))));
        // NO CoHostedAuthority inserted ⇒ the `if let Some(cohosted)` guard takes its skip path.
        let bare_report = inspect_world(&mut bare);
        assert_eq!(
            bare_report.held_realms,
            vec![(PRIMARY, Fence(1))],
            "with no CoHostedAuthority resource, only the primary realm is reported held",
        );
        assert!(
            bare_report.pending_realms.is_empty(),
            "no co-hosted children are appended when the resource is absent",
        );
    }

    /// D-43 #9 (the REQUIRED composition regression): a crossing-triggered TRANSIENT completes its
    /// handoff end-to-end across a REAL 3-node cluster (orch A + source shard B realm FROM + dest shard C
    /// realm TO). Before the fix, `handle_transient_crossing_request` granted the dest but never STARTED a
    /// `BatchHandoff` saga, so the dest's `BatchAdopted` hit `deliver`'s silent None early-return — the
    /// item was stuck `Arriving`, no go-token was written (the orchestrator's ledger stayed empty,
    /// `dest.owned_transients == []`). This proves the silent-early-return is CURED with a REAL dest
    /// reacting to a REAL envelope: the go-token lands, the dest promotes `Arriving→Held`, and the
    /// single-transient-holder oracle passes. The `saga_runtime` rig SIMULATES the dest ack; only a
    /// topology-level run proves the whole choreography self-drives.
    ///
    /// ★ D10 (ruling PH48): the dest now acknowledges its copy with `CopyAdopted` and its adopt id; the
    /// orchestrator gives the saga `BatchAdopted` from it while the saga waits in `AwaitAdopt`.
    ///
    /// ★ CORRECTED by D4 (slice 2's part 2e; the step 1 plan's §3.71; written before its run): at rest the go-token is
    /// gone with its hand-over, so the test reads the topology's own list. Required, exact: that list holds the one
    /// hand-over's id at the fence of C's realm, the orchestrator wrote one token, and none stands. Predicted before
    /// the build: `Topology::step` stops at the tick at which the hand-over ends (the token stands without it).
    #[test]
    fn a_transient_crossing_composes_end_to_end_dest_owns_and_go_token_recorded() {
        use vd_core::entity_kind::EntityKind;
        use vd_core::geometry::{Boundary, BoundaryTuning, ContainmentBand, RealmRegion};
        use vd_core::glam::DVec3;
        use vd_core::pose::{FrameRef, LatticePos, frame_for_realm};
        use vd_node::orchestrator::{OrchestratorConfig, register_orchestrator};
        use vd_sim::directory::DirectoryTuning;
        use vd_sim::stub::{
            OwnedTransients, RealmRegions, StubConfig, Transient, TransientStatus,
            register_stub_shard,
        };

        // The two realms the transient crosses: FROM (source shard B's realm) → TO (dest shard C's realm).
        const C: NodeId = NodeId(3);
        let from_realm = RealmId::System(5);
        let to_realm = RealmId::Planet(42);

        let fabric = FaultFabric::new(4343, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());

        // Orchestrator (A) — owns the directory (both shards' realm leases) + the saga runtime.
        let mut orch = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::Orchestrator,
            },
            fabric.register(A),
        );
        let (world, schedule) = orch.parts_mut();
        register_orchestrator(
            world,
            schedule,
            &OrchestratorConfig {
                epoch: vd_core::EpochId(1),
                clock: armed_clock(),
                clock_peers: vec![B, C],
                directory: DirectoryTuning {
                    lease_ttl_ticks: 100,
                    ..DirectoryTuning::default()
                },
                saga: vd_sim::saga::SagaTuning::default(),
                liveness: vd_sim::saga::LivenessTuning::default(),
                roster: std::collections::BTreeMap::new(),
                rlm: vd_sim::rlm::RlmTuning::default(),
            },
        );
        topo.add_node(Box::new(orch));

        // A stub shard builder (both B and C are the ONE `shard` binary — HR3 — differing only by realm).
        let build_shard = |id: NodeId, realm: RealmId, system_seed: u64| {
            let mut shard = vd_node::build_app(
                NodeConfig {
                    node_id: id,
                    kind: NodeKind::StubShard,
                },
                fabric.register(id),
            );
            let (world, schedule) = shard.parts_mut();
            vd_node::follower::register_clock_follower(world, schedule, A, armed_clock());
            register_stub_shard(
                world,
                schedule,
                StubConfig {
                    realm,
                    own_coord: StubConfig::root_coord(realm),
                    boot_ticks_p99: 0,
                    held_realms: StubConfig::single_realm(realm),
                    // RLM 5f-3b: empty ⇒ origin-at-rest login (byte-identical); the P7 store fills it later.
                    spawn_poses: std::collections::BTreeMap::new(),
                    frame: FrameRef::SystemSpace { system_seed },
                    move_speed_mps: 1.0,
                    login_suit: StubConfig::rig_suit(1.0, 0.05),
                    tick_dt_s: 0.05,
                    time_multiplier: 1.0,
                    orchestrator: A,
                    mint_seed: system_seed,
                    input_log_capacity: 1_000_000,
                    realm_recheck_interval: 0,
                    lease_renew_interval_ticks: 0,
                    lease_ttl_ticks: 0,
                    self_fence_grace_ticks: 0,
                    max_self_fence_grace_ticks: 0,
                    snapshot_datagram_budget: 1100,
                    boundary: BoundaryTuning::DEFAULT,
                    surface: None,
                    sea_mm: None,
                    artifact: None,
                    // D-WORLD-2: ARMED via the production derivation (`crossing_redrive_env`) — an
                    // unresolved-dest crossing re-drives then aborts locally, never strands forever.
                    request_ttl_ticks: armed_crossing_redrive().0,
                    crossing_redrive_budget: armed_crossing_redrive().1,
                    rows_life_ticks: armed_rows_life_ticks(),
                    // ★ PH52: disarmed — a harness shard has no store, so no thing at rest goes dormant.
                    dormant_after_ticks: 0,
                    // ARMED via the production derivation (see vd-tests `armed_handoff_hold_ticks`; the
                    // boot fence refuses an armed world at 0 — fixtures run the shipped posture).
                    handoff_hold_ttl_ticks: armed_hold_ticks(),
                },
                // ★ D10: one life for each rig shard, from its node id (no rig here builds a shard again).
                vd_sim::io::LifeDraw(0x5eed_0000_0000_0000 ^ id.0),
            );
            shard
        };
        topo.add_node(Box::new(build_shard(B, from_realm, 5)));
        topo.add_node(Box::new(build_shard(C, to_realm, 42)));

        // Let both shards win their realm leases through the REAL directory (the authority gate on the
        // crossing trigger + `emit_transient_batch` requires B to hold FROM and C to hold TO).
        for _ in 0..8 {
            topo.step();
        }
        {
            let reports = topo.inspect_all();
            let b = &reports.iter().find(|(id, _)| *id == B).expect("B").1;
            let c = &reports.iter().find(|(id, _)| *id == C).expect("C").1;
            assert_eq!(
                b.held_realms,
                vec![(from_realm, Fence(1))],
                "source shard B holds its FROM realm lease"
            );
            assert_eq!(
                c.held_realms,
                vec![(to_realm, Fence(1))],
                "dest shard C holds its TO realm lease"
            );
        }

        // Seed a Debris transient inside the B→C region on the SOURCE shard: plant a CONTAINMENT forest on
        // B — root(System(0)) ⊃ own(FROM = B's realm) ⊃ dest(TO = C's realm, a deeper child region) — all
        // origin-coincident, and a held Debris a few hundred metres out (deep inside the dest child shell).
        // Its deepest container is the TO realm ≠ B's own FROM realm, so the containment trigger re-homes it
        // B→C. Mirror the shard-level `a_transient_crossing_emits_a_transient_crossing_request` seed.
        let debris = EntityId::pack(EntityKind::Debris, 5, 1, 3);
        {
            let shard = topo
                .node_mut(B)
                .expect("B present")
                .as_any_mut()
                .expect("downcast")
                .downcast_mut::<vd_node::ShardNode<crate::fabric::FabricTransport>>()
                .expect("ShardNode");
            let world = shard.world_mut();
            let band = ContainmentBand::for_containment_velocity_safe(50.0, 100.0, 1.0, 0.05, 1.0)
                .expect("valid containment band");
            let make = |realm: RealmId, parent: Option<RealmId>, r: f64| RealmRegion {
                realm,
                center: vd_core::geometry::ParentCentre::authored(LatticePos::ORIGIN),
                frame: frame_for_realm(realm, None).expect("System/Planet realm resolves a frame"),
                shape: Boundary::Shell { r },
                look: Some(Boundary::Shell { r }),
                band,
                aoi: vd_core::geometry::AoiConfig::inert(),
                parent,
            };
            let root = RealmId::System(0);
            *world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
                make(root, None, 1.0e9),
                make(from_realm, Some(root), 100_000.0),
                make(to_realm, Some(from_realm), 1000.0),
            ]);
            let pose = StampedPose::at_rest(
                FrameRef::SystemSpace { system_seed: 5 },
                DVec3::new(100.0, 0.0, 0.0),
                vd_core::UniverseTick(1),
            );
            world.resource_mut::<OwnedTransients>().0.insert(
                debris,
                Transient {
                    pose,
                    anchor_fence: Fence(1),
                    status: TransientStatus::Held { outbound: None },
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: vd_wire::intershard::GENESIS_STAY,
                },
            );
        }

        // Step long enough for the FULL choreography: rising-edge → TransientCrossingRequest → grant +
        // saga-start (THE fix) → source flips + ships the batch envelope → dest adopts (★ D10: its
        // `CopyAdopted` acknowledgement, which the saga takes as `BatchAdopted`) →
        // AwaitRelease/Promote/Complete round-trips → dest promotes Arriving→Held → source retires.
        for _ in 0..40 {
            topo.step();
        }

        let reports = topo.inspect_all();
        let orch = &reports.iter().find(|(id, _)| *id == A).expect("A").1;
        let dest = &reports.iter().find(|(id, _)| *id == C).expect("C").1;

        // THE D-43 #9 symptom, before-vs-after: the go-token was written (was `[]` before the fix). ★ D4: it left with
        // its hand-over, so the topology's list holds it and the orchestrator holds none.
        let batch = vd_wire::intershard::transient_batch_id(
            DirectoryKey::Entity(debris),
            from_realm,
            Fence(1),
            vd_wire::intershard::GENESIS_STAY,
        );
        assert_eq!(
            (
                orch.committed_goes.clone(),
                orch.batch_go_writes,
                orch.batch_goes.clone()
            ),
            (vec![(vd_core::BatchId(batch), Fence(1))], 1, vec![]),
            "(the go-tokens that the run committed, the token writes, the tokens that stand at rest)"
        );
        // The dest OWNS the transient authoritatively (was stuck Arriving, so `owned_transients == []`).
        assert_eq!(
            dest.owned_transients,
            vec![(debris, Fence(1))],
            "dest C promoted the transient Arriving→Held at its realm-lease fence (was [] before the fix)"
        );
        // The single-transient-holder oracle passes: held by exactly ONE shard, anchored to a live realm
        // fence AND a committed go-token fence (no {source,dest} both-held window).
        crate::oracle::verify_transient_authority_held(&reports)
            .expect("TRANSIENT-AUTHORITY-HELD holds after the composed crossing");
    }

    #[test]
    #[should_panic(expected = "duplicate topology node")]
    fn duplicate_nodes_panic() {
        let fabric = FaultFabric::new(1, 2);
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        topo.add_node(build_relay_node(&fabric, A, B));
        let mut second = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric.register(NodeId(50)),
        );
        // Force the same reported id by wrapping (node_id comes from the transport,
        // so build a node whose transport id collides).
        let _ = &mut second;
        let fabric2 = FaultFabric::new(2, 2);
        let dup = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric2.register(A),
        );
        topo.add_node(Box::new(dup));
    }

    #[test]
    fn verify_no_reliable_shed_passes_clean_and_catches_a_reliable_staging_shed() {
        // OK arm: a healthy relay pair sends everything — nothing is ever shed.
        let fabric = FaultFabric::new(5, 2);
        let mut clean = seeded_topology(&fabric);
        for _ in 0..20 {
            clean.step();
        }
        clean
            .verify_no_reliable_shed()
            .expect("a healthy run sheds no reliable frame");

        // ERR arm: a node flooding RELIABLE (Saga) frames toward a send-REJECTING peer over a
        // tight staging cap sheds reliable frames every tick — the catastrophic class the audit
        // flagged. The oracle reads the node's own `TickReport.reliable_shed` from the trace
        // (wire-truth) and catches it, naming the offending node.
        let fabric = FaultFabric::new(9, 2);
        fabric.set_policy(
            A,
            B,
            crate::fabric::LinkPolicy {
                send_reject_p: 1.0, // every send to B refuses synchronously ⇒ frames stage
                ..crate::fabric::LinkPolicy::default()
            },
        );
        let mut topo = Topology::new(fabric.clone(), StaggerPlan::lockstep());
        let mut flood = vd_node::build_app(
            NodeConfig {
                node_id: A,
                kind: NodeKind::StubShard,
            },
            fabric.register(A),
        );
        flood
            .world_mut()
            .insert_resource(OutboundStagingCap { bytes: 1 }); // each frame that stays is shed
        flood
            .schedule_mut()
            .add_systems(move |mut outbox: ResMut<OutboundBox>| {
                for n in 0..4u8 {
                    outbox.0.push((
                        B,
                        MsgClass::Saga,
                        vec![n].into(),
                        vd_sim::io::Durability::Ephemeral,
                    ));
                }
            });
        topo.add_node(Box::new(flood));
        topo.add_node(build_relay_node(&fabric, B, A)); // a sink (receives nothing under the reject)
        for _ in 0..3 {
            topo.step();
        }
        let violation = topo
            .verify_no_reliable_shed()
            .expect_err("the reliable staging shed must be caught");
        assert_eq!(violation.node, A);
        assert!(
            violation.reliable_shed > 0,
            "a reliable frame was shed and surfaced distinctly: {violation:?}",
        );
    }
}
