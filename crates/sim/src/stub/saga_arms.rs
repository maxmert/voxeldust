//! THE SAGA'S SHARD-SIDE ARMS: demote, promote, re-home, flush.
//!
//! Owns: this shard's half of an orchestrated hand-off — the fence-enforced `Owned→Frozen→Ghost`
//! demote at the source, the `Ghost→Owned` promote at the destination, the forward re-home adopt,
//! and the authoritative pose flush the orchestrator carries between them. Every arm is
//! fence-guarded and idempotent, because at-least-once delivery means every one of them will be
//! re-delivered.
//!
//! Does NOT own: the ORDER. The saga decides the sequence and the commit point; these arms only
//! apply what they are ordered to, and refuse what arrives stale. Nor do they contain the pose
//! arithmetic (`conversion`) or the trigger that started it all (`containment`).

use super::{
    AppliedSteps, Dot, Dots, GhostColliderRegistration, GhostNeighbor, HandoffHolds, HoldRole,
    RealmRegions, RequestInFlight, StubConfig, StubStats, WentOn, clientless_key, crossing_target,
    flush_pose_for_dest, open_hold, say_the_player_is_here,
};
use crate::authority::{Authority, AuthorityCmd};
use crate::io::{Durability, MsgClass};
use crate::runtime::{ClockSample, OutboundBox};
use crate::stub::StepOutcome;
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::BTreeMap;
use vd_core::kinematics::{self};
use vd_core::placement::PlacementLedger;
use vd_core::pose::{RealmId, StampedPose};
use vd_core::{AccountId, EntityId, Fence, NodeId, SessionId, TickId, TransferId, UniverseTick};
use vd_wire::intershard::{
    CopyOutcome, DemoteCmd, FlushSource, GhostFlow, InterShardFlow, PROMOTE_STEP, PromoteCmd,
    RE_HOME_STEP, ReHomeCmd, ReHomeState, STUB_CROSSING_STEP, TransferAck,
    TransferStepRejectReason,
};
use vd_wire::seams::directory::DirectoryKey;
use vd_wire::seams::transfer_control::TransferControlAck;

/// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4, the third correction): what an order to demote met at this
/// shard, so that only the hand-over's own source ends its request and holds its copy. Example: the galaxy's shard, cut
/// off, meets a re-home's order at fence 3; its copy never simulated (`AsIs`), or it simulated only by the hand-over's
/// own late promote (`Flipped`, with the promote's row here), and the galaxy opens no hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DemoteMet {
    /// No copy of the thing is here.
    NoCopy,
    /// The order came late, or it only fenced a copy that never simulated here.
    AsIs,
    /// A ghost at the order's own fence: the order came again.
    Again,
    /// The copy simulated here, and the order made it a ghost.
    Flipped,
}

/// The SOURCE self-fence machinery (1c.8/1d.4b): DEMOTE the local granted, non-departing holder of
/// `entity` to a RETAINED Ghost (`Owned→Frozen→Ghost`) at `new_owner_fence` (the post-CAS owner
/// fence, strictly newer than the source's own grant fence — the directory CAS is fence-monotone),
/// NO directory write (the record is the dest's now), `granted` KEPT. 1d.4b RETAINS the dot (the
/// first ghost) instead of `dots.remove`-ing it, so it stops emitting (`simulates()==false`) but
/// survives for the 1d.5b ghost-as-collider. Idempotent WITHOUT IllegalTransition-as-control-flow:
/// an already-Ghost redelivery is a counted no-op via the `simulates()` guard; a no-match (the
/// entity is not held here) is a clean no-op. Monomorphic.
///
/// 1d.5b.2 — the saga-pushed ordered `Demote` ([`on_saga_demote`]) is now the SOLE driver of this
/// transition; the 1c.8 cooperative granted-key poll (which DISCOVERED a foreign takeover from a
/// directory head) is TORN OUT, so `transfer` is always the real `Demote` transfer (no inert
/// fallback). 1d.5b.3b RELOCATED the dest's autonomous `apply_crossing` promote into `on_saga_promote`
/// (strict demote-before-promote), so the source demotes to a retained Ghost BEFORE the dest is Owned:
/// there is NO two-holder window (a brief ZERO-Owned handoff gap instead, excused mid-flight by the
/// 1d.5b.3d per-tick oracle). The retained source Ghost is a live collider fed by the dest (the
/// `GhostFlow` feed, 1d.5b.3b) and torn down on band-exit (1d.5b.3c).
///
/// ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): a Demote keeps no row, so a
/// copy of it can come after the thing came back to this shard at the Demote's fence or a newer one, or after it left
/// again at a newer one ([`Authority::step_is_late`]). Such a Demote is a counted no-op (`demotes_late`): no demote and
/// no panic. Returns what the order met ([`DemoteMet`]; ★ CORRECTED by F6-1's third cure, it returned whether the
/// Demote came late), so the caller leaves the crossing latch and the hold as they are where it came late.
/// Example: a player leaves System 7 at fence 2 and comes back at fence 3; a copy of the first Demote at fence 2 comes
/// after that, and the player stays owned in System 7.
///
/// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4, corrected after the build's second run): it also returns
/// `AsIs` where the Demote only fenced a copy that never simulated here (the guard below). That copy was never the source of
/// this hand-over, so it opens no hold: a hold makes a ghost emit and makes the realm speak for the thing. Example: the
/// galaxy's arrival of a player takes fence 3 before its late grant; without a hold the galaxy draws no ghost of the
/// player at the galaxy's centre, where the arrival was made.
fn self_fence_foreign_entity(
    dots: &mut crate::stub::CopyBook,
    entity: EntityId,
    new_owner_fence: Fence,
    transfer: TransferId,
    at_tick: TickId,
    stats: &mut StubStats,
) -> (DemoteMet, Option<TransferId>, Option<SessionId>) {
    // ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4, corrected after the build's first run): where no granted copy
    // is here, an arrival that waits for its grant is the copy that the guard below fences.
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let Some(session) = dots
        .copies_of(entity)
        .find(|(_, d)| foreign_takeover_target(d, entity))
        .or_else(|| {
            dots.copies_of(entity)
                .find(|(_, d)| arrival_before_grant(d, entity))
        })
        .map(|(session, _)| session)
    else {
        return (DemoteMet::NoCopy, None, None); // no matching dot: never held here — a clean no-op
    };
    let dot = dots
        .get_mut(&session)
        .expect("a finder above just matched this session");
    // ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 3 (a)): the hand-over that placed the met copy here, if any.
    let placed_by = dot.placed_by;
    if dot.authority.step_is_late(new_owner_fence) {
        stats.demotes_late += 1;
        return (DemoteMet::AsIs, placed_by, None);
    }
    // Idempotency WITHOUT relying on IllegalTransition as control flow: only an Owned source
    // demotes; an already-Ghost redelivery is a COUNTED no-op (the covered guard arm). ★ F8-3 (ruling PH62; the step 1
    // plan's §3.92 item 3 (d)): a PAUSED copy holds the thing as an owned one does, so a demote fences it the same way
    // (Paused -> Frozen -> Ghost), never by a ghost's refresh.
    if !dot.authority.holds() {
        stats.self_fence_skipped += 1;
        // ★ F6-1, THE SHARD'S GUARD (ruling PH55; the step 1 plan's §3.86 item 4, corrected after its red run): a copy
        // that does not simulate here takes the Demote's fence, never a lower one, so a Promote or a crossing of an older
        // fence that comes after the Demote is late ([`Authority::step_is_late`]). Two held messages on one lane can
        // come in either order through a cut, so the guard needs no order. Example: the galaxy holds a player's arrival
        // as a ghost that it never promoted; a re-home brought the player back to System 7 at fence 3, and the order to
        // demote at fence 3 comes before the held Promote at fence 2. The ghost takes fence 3, and the Promote is late.
        // ★ CORRECTED after the build's first run: the copy can also be an arrival that waits for its grant
        // ([`arrival_before_grant`]); its late grant leaves the fence as it is, so its late Promote is late too.
        // ★ CORRECTED after the build's second run: a copy that the guard fences was never this hand-over's source, so
        // the caller leaves the latch and the hold as they are (`AsIs`). ★ CORRECTED by the third cure: a copy at the
        // Demote's own fence is the order that came again (`Again`): at the source its hold is open already, and at a
        // copy that the guard fenced no hold may open.
        let fenced = dot.authority.fence() < new_owner_fence;
        if fenced {
            dot.authority = dot
                .authority
                .apply(AuthorityCmd::GhostRefresh {
                    source_fence: new_owner_fence,
                })
                .expect(
                    "a copy that does not simulate is a ghost, and a ghost takes a newer fence",
                );
            stats.ghosts_fenced_by_demote += 1;
            // ★ The thing went elsewhere, so what the player looked at meanwhile is no part of a later record (F8-16a, rule 18).
            dot.closes_its_slot();
            return (DemoteMet::AsIs, placed_by, None);
        }
        return (DemoteMet::Again, placed_by, None);
    }
    // Owned → Frozen (always legal) → Ghost (the foreign CAS fence is strictly newer than the
    // source's own grant fence — the directory CAS is fence-monotone). An Err here is a real
    // invariant break, so panic; the refusal arms are proptested in `authority.rs`.
    dot.authority = dot
        .authority
        .apply(AuthorityCmd::Freeze { transfer })
        .and_then(|frozen| {
            frozen.apply(AuthorityCmd::Demote {
                new_owner_fence,
                at_tick,
            })
        })
        .expect("an Owned or Paused source freezes infallibly and demotes at the strictly-newer CAS fence");
    tracing::warn!(
        "entity {entity} now held at fence {new_owner_fence} — source self-demoted to a retained Ghost"
    );
    // KEEP the dot (no remove) and KEEP `granted` == true — it survives as the retained Ghost, holding
    // the pose it last had under this shard's authority. That dot IS the subject's pose truth across the
    // hand-off (FG-2), which is why the hand-off hold stores no pose of its own. ★ F7-9 (§3.105 item 3 (b)): with the
    // session of the copy that it fenced, for the caller's rule of a tombstone.
    (DemoteMet::Flipped, placed_by, Some(session))
}

/// SOURCE consumer of the saga-pushed ordered `Demote` (1d.5b.1, D-2): the binding fence-enforced
/// `Owned→Frozen→Ghost` demote, the FIRST half of demote-before-promote, and (since 1d.5b.2) the
/// SOLE driver of the source self-fence. It REUSES [`self_fence_foreign_entity`]'s machinery (Freeze
/// at the real `cmd.transfer`, then Demote at `cmd.new_owner_fence` — the post-CAS owner fence). An
/// already-Ghost dot (a redelivery) is the `!simulates()` counted no-op (`self_fence_skipped`); an
/// unheld entity is a clean no-match no-op. The `DemoteAck` is sent UNCONDITIONALLY (outside the flip
/// guard): even on those no-op paths the saga MUST still get its ack or it would wedge in `Demoting`.
/// Monomorphic. (A non-Entity subject has no local Entity dot here — counted + skipped, still acked.)
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_saga_demote(
    cmd: DemoteCmd,
    config: &StubConfig,
    clock: &ClockSample,
    dots: &mut Dots,
    // ★ F6-1's third cure (ruling PH55): the journal tells a former destination from the hand-over's source.
    applied: &AppliedSteps,
    in_flight: &mut RequestInFlight,
    holds: &mut HandoffHolds,
    release: crate::stub::exterior::ReleaseSide<'_>,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // The ruler switch, slice 2: a `Ship` subject is a driven child's EXTERIOR — released, latch cleared.
    // ★ D1 (slice 2; the step 1 plan's §3.61): a Demote whose hull this realm holds at the Demote's fence or a newer one
    // (the hull came back) is late: it releases nothing and clears no latch. ★ F8-3 (the step 1 plan's §3.92 item 8): so
    // is a Demote whose hull this realm holds paused at such a fence (G-PAUSE-LATE).
    if let DirectoryKey::Ship(entity) = cmd.subject {
        if release.exterior.holds_or_paused_at_or_past(
            release.driven,
            RealmId::Ship(entity),
            cmd.new_owner_fence,
        ) {
            stats.demotes_late += 1;
        } else {
            crate::stub::exterior::release_exterior(entity, config, release, stats);
            if in_flight.0.remove(&entity).is_some() {
                stats.crossing_latches_cleared += 1;
            }
        }
        outbox.push_flow(
            config.orchestrator,
            MsgClass::Saga,
            &InterShardFlow::SagaAck(TransferControlAck::DemoteAck {
                transfer: cmd.transfer,
            }),
        );
        return;
    }
    match cmd.subject.transfer_subject_entity() {
        Some(entity) => {
            // ★ F7-9 (ruling PH75; the step 1 plan's §3.105 items 3 (b) and 8a (vi)): whether a crossing of the thing is in
            // flight here, read before the order clears the source's own latch.
            let latched = in_flight.0.contains_key(&entity);
            let (met, placed_by, flipped) = self_fence_foreign_entity(
                &mut dots.0,
                entity,
                cmd.new_owner_fence,
                cmd.transfer,
                clock.local_tick,
                stats,
            );
            // ★ F7-9, FACT (c1): an order that fenced an owned copy here with no crossing of its thing in flight here (F6-1's
            // order to a former holder) leaves a copy that holds nothing of its thing, and its life as a tombstone starts.
            // The source's own order (its crossing in flight here) leaves the seam copy, which the destination's band exit
            // ends. Example: the galaxy promoted a player late, and a re-home's order fences the galaxy's copy; it leaves
            // after the rows' life.
            if let Some(session) = flipped.filter(|_| !latched) {
                let state = crate::stub::waiting::TombState::of(&dots.0[&session]);
                dots.1.tombs.start(session, state, clock.local_tick.0);
            }
            // ★ F6-1's THIRD CURE (ruling PH55; the step 1 plan's §3.86 item 4, the third correction): a copy that this
            // hand-over placed here, by its promote or by its re-home, is a former destination, never the source. A source
            // never promotes and never re-homes in its own hand-over, and its own order comes before any re-home.
            // ★ F7-4, WINDOW 1 (ruling PH66; the step 1 plan's §3.96 item 3 (a)): the copy also knows the hand-over
            // that placed it, so an order that comes after the hand-over's rows left this shard (W ticks) still meets a
            // former destination. The journal stays for a promote that this shard took and whose copy it no longer
            // holds.
            let placed_here = applied.is_applied(cmd.transfer, PROMOTE_STEP)
                | applied.is_applied(cmd.transfer, RE_HOME_STEP)
                | (placed_by == Some(cmd.transfer));
            let at_source = !placed_here;
            // ★ D1 (slice 2): a late order leaves the latch of the thing's newer crossing and its hold as they are.
            // ★ F6-1 (ruling PH55): so do an order that only fenced a copy that never simulated here, a repeated order and
            // an order at a former destination. Slice 3e: the durable COMMIT terminal at the source — POSITIVELY clear the
            // crossing latch (the triggered durable crossing committed; the entity may trigger again). A latch
            // present-and-removed increments the cleared counter; an absent latch is a clean no-op.
            let ends_request =
                ((met == DemoteMet::Flipped) | (met == DemoteMet::NoCopy)) & at_source;
            if ends_request && in_flight.0.remove(&entity).is_some() {
                stats.crossing_latches_cleared += 1;
            }
            // THIS TICK is where the shard used to go silent: the demote it just applied is what stops it relaying the
            // occupant to its parent and what empties its own occupant set. Open a hold so it keeps doing both until the
            // take-over lands (`GhostFlow::Spawn`) or the budget runs out. ★ F6-1 (ruling PH55): only where the order
            // stopped the source's own simulation of the thing. A hold of no copy has nothing to draw, and a hold of a
            // copy that was not the source makes its ghost emit and makes the realm speak for the thing. Example: the
            // galaxy's shard, cut off, promoted a player late at fence 2, and a re-home's order at fence 3 comes right
            // behind it; the galaxy opens no hold, so it draws no frozen ghost of the player at the seam.
            if (met == DemoteMet::Flipped) & at_source {
                open_hold(
                    holds,
                    (entity, HoldRole::Source),
                    cmd.new_owner_fence,
                    clock.local_tick,
                    crate::stub::source_hold_ticks(config),
                );
            }
        }
        None => stats.saga_demote_no_entity += 1,
    }
    // Ack DemoteAck UNCONDITIONALLY — the saga's demote-before-promote ordering gates the dest
    // Promote on THIS ack; a missing ack on a no-op path (already-Ghost / unheld) would wedge it.
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::SagaAck(TransferControlAck::DemoteAck {
            transfer: cmd.transfer,
        }),
    );
}

/// DEST consumer of the saga-pushed ordered `Promote` (1d.5b.3b, D-2): the SECOND half of
/// demote-before-promote and — since 1d.5b.3b — the REAL `Ghost→Owned` promoter (the flip RELOCATED
/// here out of `apply_crossing`, so the ordering is STRICT: the dest becomes Owned only on this
/// command, after the source has demoted). On the FIRST delivery it: flips the dest dot Ghost→Owned
/// at `cmd.new_fence` (gated pose-before-promote on the crossing having landed), announces the dest
/// read-sub to the gateway (`SubscriptionReady` — RELOCATED here from the adopt flip, so the
/// client's render authority moves to the dest only NOW, ~promote-time), registers the transfer
/// `source` as a ghost-neighbor, and SPAWNS the source ghost (`GhostFlow::Spawn` → the dest drives
/// the collider feed). Journal-gate here; the branchy flip lives in the monomorphic [`promote_apply`] (HR5).
/// `realm_fence` is the dest's realm authority (held by the invariant that the orchestrator only routes a Promote to
/// the realm's owner).
///
/// ★ F7-1, THE ANSWER (ruling PH60; the step 1 plan's §3.90 item 3 (b)): THE SHARD ACKNOWLEDGES A PROMOTE ONLY WHERE THE
/// PROMOTE'S STEP IS DONE HERE ([`answer_promote`]): a player's promote that flips, a copy of a promote that flipped here
/// (the journal), a late promote (D1), a hull that this realm holds as its child at the promote's fence or a newer one,
/// and a copy of a promote that was acknowledged for a hull here (the journal). It answers every other promote "no
/// copy". Before, it acknowledged every promote ("never wedge the saga in Promoting"), so a hand-over ended with no shard
/// that held the thing (D-PHYS-1 (zzzzz), (bbbbbb)). The answer flips nothing and journals nothing, so a later copy of
/// the promote still flips; where a destination never takes the thing, the orchestrator's run of answers
/// (`saga_runtime::deadlines::no_copy_event`) lands it from its bytes at the live owner of the realm of its flushed
/// place (the source when the thing goes up into the parent, the destination when it goes down into a child).
///
/// **Example.** A player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut, so the
/// galaxy holds no copy of the player. The galaxy answers each promote "no copy", and the player goes back to System 7.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_saga_promote(
    cmd: PromoteCmd,
    config: &StubConfig,
    self_node: NodeId,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    registration: &mut GhostColliderRegistration,
    exterior: &super::realm_head::ExteriorAuthority,
    realm_fence: Fence,
    // ★ F8-16a: what places an arrival once more, where its promote comes late.
    (regions, placements): (&RealmRegions, &PlacementLedger),
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // The ruler switch, slice 2: an exterior was adopted at its envelope; the promote is its acknowledgement where this
    // realm holds the hull.
    let done = if let DirectoryKey::Ship(entity) = cmd.subject {
        hull_promote_done(&cmd, RealmId::Ship(entity), exterior, applied, stats)
    } else {
        occupant_promote_done(
            cmd,
            config,
            self_node,
            dots,
            applied,
            registration,
            realm_fence,
            (regions, placements),
            stats,
            outbox,
        )
    };
    answer_promote(cmd.transfer, done, config, stats, outbox);
}

/// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (b)): whether a hull's promote is done here — this realm holds the
/// hull `child` as its child at the promote's fence or a newer one, or the journal holds the promote's step (a copy of a
/// promote that was acknowledged here). Where the realm holds the hull, the promote's step is journaled, and its first
/// apply is counted (`exterior_promotes`). Monomorphic (HR5).
///
/// **Example.** A cargo hull's envelope landed in System 7 at fence 7, and the promote at fence 7 comes: done. The
/// envelope never came, or it landed at fence 7 and the promote of a newer hand-over at fence 9 comes: not done.
fn hull_promote_done(
    cmd: &PromoteCmd,
    child: RealmId,
    exterior: &super::realm_head::ExteriorAuthority,
    applied: &mut AppliedSteps,
    stats: &mut StubStats,
) -> bool {
    let held = exterior.holds_at_or_past(child, cmd.new_fence);
    if held {
        let first = applied.journal_step(cmd.transfer, PROMOTE_STEP) == StepOutcome::FirstApply;
        stats.exterior_promotes += u64::from(first);
    }
    held | applied.is_applied(cmd.transfer, PROMOTE_STEP)
}

/// ★ F7-1: whether an occupant's promote is done here — a copy of a promote that flipped here (the journal; counted
/// `promotes_redelivered`), else the outcome of [`promote_apply`] ([`PromoteOutcome::done_here`]). Journal `PROMOTE_STEP`
/// only when the flip ACTUALLY lands. A promote that arrives before its precondition — the crossing pose journaled AND a
/// granted crossing-target dot — cannot flip yet; journaling it anyway (the old unconditional `journal_step` here)
/// marked it done FOREVER, so the standing Promoting-timeout re-emit hit `AlreadyApplied` and never re-ran the flip even
/// after the crossing landed, leaving the entity a silent non-emitting Ghost (the return-crossing total-freeze).
/// Withholding the journal on a non-flip keeps the promote RE-DRIVABLE: the next timeout window re-runs
/// `promote_apply` and completes the flip once the fresh-adopt is granted and its buffered crossing has drained. A
/// redelivery AFTER a real flip is the no-op `AlreadyApplied` (protects the strict no-re-flip-on-redelivery invariant).
#[allow(clippy::too_many_arguments)]
fn occupant_promote_done(
    cmd: PromoteCmd,
    config: &StubConfig,
    self_node: NodeId,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    registration: &mut GhostColliderRegistration,
    realm_fence: Fence,
    places: (&RealmRegions, &PlacementLedger),
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    if applied.is_applied(cmd.transfer, PROMOTE_STEP) {
        stats.promotes_redelivered += 1;
        return true;
    }
    let outcome = promote_apply(
        cmd,
        config,
        self_node,
        dots,
        applied,
        registration,
        realm_fence,
        places,
        stats,
        outbox,
    );
    if outcome == PromoteOutcome::Flipped {
        // The flip landed — mark PROMOTE_STEP applied so a later redelivery is the no-op above.
        let _ = applied.journal_step(cmd.transfer, PROMOTE_STEP);
    }
    outcome.done_here()
}

/// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (b)): THE SHARD'S ANSWER TO A PROMOTE — its acknowledgement
/// (`PromoteAck`) where the promote's step is done here (`done`), else "no copy": the loose lane's proof at the
/// promote's step with no adopt id (`TransferAck::PromoteProof`, outcome `NoCopy`, adopt 0; wire minor 54, no new data),
/// counted (`promotes_no_copy`). The answer goes from this shard to the orchestrator, which is no realm. Monomorphic
/// (HR5).
fn answer_promote(
    transfer: TransferId,
    done: bool,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let answer = if done {
        InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer })
    } else {
        stats.promotes_no_copy += 1;
        tracing::warn!(
            transfer = ?transfer,
            "PROMOTE ANSWERED \"NO COPY\": its step is not done here (no copy, a copy that waits, or a hull not held)"
        );
        InterShardFlow::TransferAck(TransferAck::PromoteProof {
            transfer_id: transfer,
            step_id: PROMOTE_STEP,
            adopt: 0,
            outcome: CopyOutcome::NoCopy,
        })
    };
    outbox.push_flow(config.orchestrator, MsgClass::Saga, &answer);
}

/// The outcome of a DEST [`promote_apply`] attempt — whether the `Ghost→Owned` flip actually LANDED. The
/// caller journals `PROMOTE_STEP` ONLY on `Flipped`, so a promote that arrives before its precondition is met
/// (a fresh-adopt still un-granted, or the crossing pose not yet journaled — the case on a RETURN to a shard
/// that despawned the entity's retained ghost and must re-adopt) stays RE-DRIVABLE by the standing Promoting
/// timeout, instead of being journaled-as-done with the entity left a silent non-emitting Ghost FOREVER (the
/// return-crossing total-freeze: no feed, input dropped as `PendingAuthority`, no `SubscriptionReady`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PromoteOutcome {
    /// The dot flipped to `Owned` — the caller journals `PROMOTE_STEP` applied.
    Flipped,
    /// The crossing pose has not landed (`STUB_CROSSING_STEP` unjournaled) — NOT journaled; re-drivable.
    Deferred,
    /// No granted crossing-target dot for the subject yet — NOT journaled; re-drivable (the adopt may still land).
    NoDot,
    /// ★ D1 (slice 2; the step 1 plan's §3.61): the Promote comes late — its dot is owned at its fence or a newer one,
    /// or held at a newer fence ([`Authority::step_is_late`]). NOT journaled (no new row); acknowledged only.
    Late,
}

impl PromoteOutcome {
    /// ★ F7-1 (ruling PH60; the step 1 plan's §3.90 item 3 (b)): whether the promote's step is done here, so the shard
    /// acknowledges it: the flip landed, or the promote is late (its hand-over ended here). A promote with no granted
    /// copy, or before its crossing's bytes, is answered "no copy".
    fn done_here(self) -> bool {
        match self {
            PromoteOutcome::Flipped | PromoteOutcome::Late => true,
            PromoteOutcome::Deferred | PromoteOutcome::NoDot => false,
        }
    }
}

/// The DEST promote effect (1d.5b.3b), monomorphic so every branch is covered ONCE here, not in a
/// generic body (HR5). Find the dest Ghost dot for the subject entity; if the crossing pose has not
/// yet landed (`STUB_CROSSING_STEP` not journaled) DEFER (count, no flip — pose-before-promote);
/// else flip Ghost→Owned at `cmd.new_fence` (infallible: the dest Ghost's GENESIS `source_fence` is
/// strictly below the post-CAS fence; ★ a body that this shard owns at an older fence takes the new one), announce
/// the dest sub, register the ghost-neighbor, and spawn the source ghost. A non-Entity subject or a missing dot is a
/// counted no-op (`promote_no_dot`). ★ F8-16a (§3.124 item 4): a copy whose record is older than the realm's window is
/// placed once more before it flips ([`super::placed_again`]).
#[allow(clippy::too_many_arguments)]
fn promote_apply(
    cmd: PromoteCmd,
    config: &StubConfig,
    self_node: NodeId,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    registration: &mut GhostColliderRegistration,
    realm_fence: Fence,
    (regions, placements): (&RealmRegions, &PlacementLedger),
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> PromoteOutcome {
    let Some(entity) = cmd.subject.transfer_subject_entity() else {
        stats.promote_no_dot += 1;
        return PromoteOutcome::NoDot;
    };
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let found = dots
        .0
        .copies_of(entity)
        .find(|(_, d)| crossing_target(d, entity))
        .map(|(session, d)| (session, d.authority.step_is_late(cmd.new_fence)));
    let Some((session, late)) = found else {
        stats.promote_no_dot += 1;
        tracing::warn!(
            %entity,
            transfer = ?cmd.transfer,
            "Promote found NO granted crossing-target dot — the dest adopt never established (the saga re-drives)"
        );
        return PromoteOutcome::NoDot;
    };
    // ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): a Promote with no row here
    // that meets its dot owned at the Promote's fence or a newer one, or held at a newer fence, never flips and never
    // stops the shard. Example: a player promoted in the galaxy; a copy of the Promote comes after the galaxy's row
    // left; the galaxy only acknowledges it.
    if late {
        stats.promotes_late += 1;
        return PromoteOutcome::Late;
    }
    if !applied.is_applied(cmd.transfer, STUB_CROSSING_STEP) {
        // The crossing pose has not landed yet — flipping now would emit a poseless origin frame. DEFER.
        // ⚠️ RECOVERY (DEFERRED.md D-6 #1, the durable entity-STATE crossing as a producer-less phase):
        // re-driving the PROMOTE does NOT cure a crossing that the at-most-once mesh LOST — Promote only
        // re-acks + re-defers here. The lost-crossing case needs the CROSSING re-driven (a Demoting/Promoting
        // Timeout that also re-emits `EmitCrossing`, idempotent via this `STUB_CROSSING_STEP` journal dedup —
        // the proven D-37-2d template) OR the owed redelivering transport. Under the harness at-least-once
        // FaultFabric the crossing always redelivers, so this DEFER is reached only as the transient
        // promote-before-crossing race, never a permanent wedge; the permanent case is a deploy precondition.
        stats.promote_before_crossing += 1;
        tracing::warn!(
            %entity,
            transfer = ?cmd.transfer,
            "Promote DEFERRED — the crossing pose has not landed yet (the saga re-drives the Promote)"
        );
        return PromoteOutcome::Deferred;
    }
    let came = dots.0.take_record(&session);
    // ★ F8-8 (ruling PH78; the step 1 plan's §3.108 item 3 (b)): the seam that the thing crossed, for the copy's watch.
    let seam = came.map(|came| came.pose.frame);
    let dot = dots
        .0
        .get_mut(&session)
        .expect("the granted copy was just found");
    // ★ THE PROMOTE CAME LATE (F8-16a; §3.124 item 4): the record is placed with the seam's place of the window's oldest
    // tick, so the thing takes one window of steps from there, as its source did. Inside the window nothing changes.
    let placed_at = dot.pose.universe_tick;
    let again = came.and_then(|came| {
        let again = super::placed_again(&came, placed_at, config, regions, placements, stats);
        again.map(|(pose, spin)| (pose, came.went_on_in(pose.frame, spin)))
    });
    if let Some((pose, went_on)) = again {
        dot.arrives_again(pose.sanitized(), went_on);
    }
    // ★ THE COPY IS THE OWNER AT THE COMMIT'S FENCE, whatever it was (CORRECTED by F8-16a: two cases of it went through
    // the authority machine before, and a third one could stop the shard). The directory's commit named this shard at
    // `cmd.new_fence`, the thing's record landed here, and the guard above refused each late order. So the copy takes that
    // fence:
    // - a fresh arrival, which is a ghost of nobody;
    // - a thing that comes back, whose copy is a ghost of its holder at an older fence;
    // - a hand-over whose source is its own destination (task #149): its own order to demote fenced the copy at this fence;
    // - a body of an earlier stay, which its landing stopped at this fence ([`super::crossing_receive`]). Example: the
    //   galaxy's computer is cut off when a player arrives at fence 2, so the player goes back to System 7 at fence 3.
    //   The held promote at fence 2 comes later, and the galaxy owns a body that the directory does not name. Then the
    //   player flies into the galaxy again at fence 4, and that body becomes the player's one body there.
    dot.authority = Authority::Owned {
        fence: cmd.new_fence,
    };
    // ★ F7-4 (ruling PH66; the step 1 plan's §3.96 item 3 (a)): this hand-over placed the copy here.
    dot.placed_by = Some(cmd.transfer);
    dot.closes_its_slot(); // the owner takes the inputs from here on (F8-16a, rule 18)
    let pose = dot.pose;
    stats.promotes_confirmed += 1;
    // RELOCATED here from the adopt flip (1d.5b.3b): a crossing announces the dest read-sub ONLY now, at
    // promote — so the client's render authority moves to the dest only after it is genuinely Owned.
    say_the_player_is_here(session, dot, config, realm_fence, outbox);
    // The dest (owner) registers the source as a ghost-neighbor + spawns the source ghost; the ANCHOR is
    // THIS promote pose (= the crossed pose, the boundary the entity entered through), from which the dest
    // measures band membership + Despawns the ghost on band-exit (1d.5b.3c). Shared tail — see the fn doc.
    // `self_node` guards the source==dest same-node re-home (no self-ghost feed loop).
    register_and_spawn_source_ghost(
        entity,
        session,
        cmd.source,
        self_node,
        pose,
        cmd.new_fence,
        seam,
        registration,
        outbox,
    );
    PromoteOutcome::Flipped
}

/// Register the transfer/re-home SOURCE as a ghost-neighbor + SPAWN the source ghost so this shard (the new
/// owner) DRIVES the `GhostFlow` collider feed to the source (owner → ghost-host) — keeping the retained
/// source ghost a live collider + the render seamless (`feed_source_ghosts` streams Delta after). The ANCHOR
/// is the applied (crossed / re-homed) pose. Shared by [`promote_apply`] (a `Ghost→Owned` flip) and
/// [`re_home_apply`] (a fresh Owned build): the two DIVERGE above this tail, which was byte-identical (the
/// old ⚠️ DRY-PIN, now extracted so a [[D-39]].6 ghost-blob / band-driven multi-neighbor edit touches ONE
/// place). A Spawn to a possibly-dead source is harmless FireAndForget (HR1: the shard cannot see the
/// liveness set — never special-case it).
///
/// SOURCE==DEST GUARD (task #149): a same-node re-home (a co-hosted-child crossing whose `head(Realm(dest))`
/// resolves to THIS node) drives the SAME orchestrator saga, so it reaches promote with `source == self_node`.
/// Registering `self` as a ghost-neighbor of itself + Spawning a ghost to itself would create a self-ghost
/// feed loop (the owner would `GhostFlow::Delta` its own retained copy). Skip BOTH here — the dot is already
/// Owned+rendered on this node; there is no foreign owner to feed. A cross-node source (`source != self_node`)
/// takes the register+Spawn path exactly as before. Monomorphic, both arms covered.
///
/// ★ S1.9 part 3 (the step 1 plan's §3.48 items 3 and 4): the registration keeps the dot's `session` (the sweep finds the
/// dot by it), the promote's fence (the delete carries it) and no edge yet (the sweep fixes it at the first reach the dot
/// states). ★ The entry is the copy's own (F7-5; §3.97 item 3): a promote or a re-home from another node keeps the
/// entries of the older copies, and each one ends its own copy.
#[allow(clippy::too_many_arguments)]
fn register_and_spawn_source_ghost(
    entity: EntityId,
    session: SessionId,
    source: NodeId,
    self_node: NodeId,
    pose: StampedPose,
    source_fence: Fence,
    seam: Option<vd_core::pose::FrameRef>,
    registration: &mut GhostColliderRegistration,
    outbox: &mut OutboundBox,
) {
    if source == self_node {
        // Same-node re-home: no foreign owner to feed. Skip the self-ghost register + Spawn (else a
        // self-feed loop). The dot is already Owned + rendered here — nothing else is owed.
        return;
    }
    registration.register(
        entity,
        GhostNeighbor {
            source,
            anchor: pose.pos,
            session,
            fence: source_fence,
            edge_m: None,
            seam,
        },
    );
    // The pose-free proof (slice F), RETAINED: a promote redelivery re-acks without re-spawning,
    // so nothing re-sends this — a crash between the emit and the send would otherwise leave the
    // source's hold to its TTL and delay every bystander's leaver-vanish.
    outbox.push_flow_durable(
        source,
        MsgClass::GhostReliable,
        &InterShardFlow::Ghost(GhostFlow::SpawnV2 {
            entity,
            source_fence,
        }),
        Durability::Retained,
    );
}

/// D-37 forward re-home ADOPT (the journal gate + the ack, modelled on `on_saga_promote`). The fresh
/// target RECEIVES a `ReHome` after the orchestrator re-homed a permanently-killed owner's committed
/// entity here; ★ it RESTORES the entity as an Owned dot from the carried pose and the thing's own
/// bytes (PH33; wire minor 51) — no pre-existing ghost to flip, unlike `Promote`'s `Ghost→Owned`, and
/// no thing built from a pose alone.
///
/// THE ACK IS THE CLAIM "IT LANDED", so it is pushed only where that is true: a FIRST apply that
/// succeeded, or a REDELIVERY of a step that already succeeded (the saga's `Promoting` release gate needs
/// the ack again on a redelivery, else it wedges). A REFUSED adopt — a pose this shard cannot place, a
/// non-Entity subject, bytes that do not restore the thing, a pose with no bytes for a thing this
/// target does not hold whole — acks NOTHING and journals NOTHING, so the saga times out and aborts and the
/// source keeps the entity.
///
/// Both used to sit OUTSIDE the match, unconditionally. That is strictly worse than a misplacement: the
/// orchestrator was told the entity had landed here, committed it, and the source let go — of an entity
/// that this shard had refused and that therefore existed nowhere at all. Journaling was worse still,
/// because it made the refusal STICK: the redelivery read `AlreadyApplied` and acked a second time.
///
/// ★ A RE-HOME WITH NO ROW AND NO STATE GUARD WAITS FOR ITS HEAD (slice 2's part 2d; ruling PH49; the step 1 plan's
/// §3.65 item 2): it goes into the book of waiting steps (`stub::placing`) under its subject's key, with no row and no
/// acknowledgement, and the head that the orchestrator sends right after it decides it. The head that names this shard
/// at the re-home's fence brings it back here with `waits.decided` set, and it applies. Example: a re-home lands a
/// player in System 7 at fence 4, and the player then crosses into the galaxy at fence 5; a copy of that re-home after
/// a restart of System 7's shard meets the head at fence 5 on the galaxy's shard and is refused, so the player exists
/// in the galaxy only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_re_home(
    cmd: ReHomeCmd,
    config: &StubConfig,
    regions: &mut RealmRegions,
    placements: &PlacementLedger,
    self_node: NodeId,
    realm_fence: Fence,
    clock: &ClockSample,
    dots: &mut Dots,
    adopt: super::exterior::AdoptSide<'_>,
    applied: &mut AppliedSteps,
    registration: &mut GhostColliderRegistration,
    waits: super::placing::WaitSide<'_>,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // §3.3 epoch fail-safe, UNIFORM with the crossing ingress (`on_transfer_envelope`): a re-home adopt
    // carrying a `universe_epoch` that does not match this shard's current epoch is REFUSED — never
    // journaled, adopted, or acked — so no entity is reconstructed at a stale celestial position. The
    // re-home is the SECOND pose-placing ingress; guarding it here makes §3.3 cover BOTH. A cross-epoch
    // re-home is a defunct OLD-epoch saga (only reachable across a re-genesis / a delayed redelivery): NOT
    // acking is correct — the current-epoch orchestrator is not waiting on it (same rationale as the
    // crossing arm's no-ack-on-mismatch).
    if cmd.universe_epoch != clock.epoch {
        stats.re_home_epoch_mismatch += 1;
        return;
    }
    let transfer = cmd.transfer; // `ReHomeCmd` is Clone-not-Copy (the pose payload) — capture before the move
    // CONSULT (read-only) before the effect and RECORD after it — the same discipline the crossing
    // ingress follows. `journal_step` records as it answers, which is why it cannot be the gate here: it
    // would journal an adopt that then refused.
    if applied.is_applied(transfer, RE_HOME_STEP) {
        stats.re_home_redelivered += 1;
    } else if re_home_is_late(
        cmd.subject,
        cmd.new_fence,
        dots,
        adopt.exterior,
        adopt.driven,
    ) {
        stats.re_homes_late += 1;
    } else if !waits.decided {
        waits.book.park(
            cmd.subject,
            super::placing::PlacingStep::ReHome(Box::new(cmd)),
            waits.now,
            stats,
        );
        return;
    } else if re_home_apply(
        cmd,
        config,
        regions,
        placements,
        self_node,
        realm_fence,
        clock.universe_tick,
        dots,
        adopt,
        registration,
        stats,
        outbox,
    ) {
        applied.journal_step(transfer, RE_HOME_STEP);
    } else {
        return; // refused: nothing landed here, so nothing is acked and nothing is journaled
    }
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::SagaAck(TransferControlAck::PromoteAck { transfer }),
    );
}

/// ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): whether a re-home with no
/// row here comes late — this shard holds its thing at the re-home's fence or a newer one, as a dot
/// ([`Authority::step_is_late`]) or as a child's exterior lease (`ExteriorAuthority::holds_at_or_past`), ★ or (F8-3, the
/// step 1 plan's §3.92 item 8) as a child's paused lease (`ExteriorAuthority::holds_or_paused_at_or_past`). The caller
/// then acknowledges it only (`re_homes_late`), with no new row. A subject that names no thing is never late.
/// Monomorphic (HR5). Example: the galaxy re-homed a player to System 7 at fence 4; a copy of the re-home comes after
/// System 7's row left; the player, owned there at fence 4, is not placed again.
fn re_home_is_late(
    subject: DirectoryKey,
    fence: Fence,
    dots: &Dots,
    exterior: &super::realm_head::ExteriorAuthority,
    driven: &crate::stub::authored::MovingChildren,
) -> bool {
    match subject {
        // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone.
        DirectoryKey::Entity(entity) => dots
            .0
            .copies_of(entity)
            .any(|(_, d)| (d.entity == entity) & d.authority.step_is_late(fence)),
        DirectoryKey::Ship(entity) => {
            exterior.holds_or_paused_at_or_past(driven, RealmId::Ship(entity), fence)
        }
        DirectoryKey::Session(_) | DirectoryKey::Realm(_) => false,
    }
}

/// The D-37 re-home effect (monomorphic so every branch is covered ONCE here — HR5). DIVERGES from
/// `promote_apply` by taking the pose (and, since PH33, the thing's own bytes) from the PAYLOAD rather
/// than a crossing journal, and it has TWO landing shapes: the target usually holds NOTHING for the
/// subject (the killed dest was elsewhere) and a fresh Owned dot is RESTORED from the bytes; but when
/// the flushed pose's frame realm resolved the re-home right
/// back to the SOURCE shard (an upward hand-off ships the pose verbatim in the source's own frame),
/// the target still holds the subject's RETAINED GHOST — and that dot is FLIPPED in place, never
/// doubled (the batch-review MAJOR: a second dot for one EntityId left an orphan ghost whose expiring
/// hold broadcast `EntityRemoved` for a live entity). A subject that names no thing (a session or a realm key) is a
/// counted no-op (`re_home_no_entity`); ★ a child realm's exterior key lands the child from its bytes by the table of
/// kinds (F1, `kinds::re_home_child`). ★ THE THING COMES FROM ITS BYTES (PH33; the step 1 plan's §3.33 item 3): the
/// flip takes the bytes' state where they came (the saga's record, as the pose is) and keeps its own
/// where only the pose came; a pose alone for a thing this target does not hold whole is refused
/// (`re_home_without_state`), and bytes that do not restore it are refused (`re_home_state_refused`).
/// A FRESH-restored dot has no client yet ([`Dot::has_client`]): `AccountId(0)`, with the orchestrator in the
/// gateway's place, `granted` so it simulates + emits frames, born `Owned` at `cmd.new_fence`; ★ the player's
/// input slot joins it (F4, `session::adopt_input_slot`). A FLIPPED dot keeps the client linkage it retained,
/// ★ and the shard says to that client's gateway that the player is here (F4, [`say_the_player_is_here`]).
///
/// Returns whether the entity is ACTUALLY HERE NOW. `false` means this shard refused the adopt and holds
/// nothing — the caller must not journal it and must not ack it (see [`on_re_home`]). ★ A refusal strands the thing: the
/// saga re-drives the adopt at each timeout and never aborts (D-37 Slice 2d; registered, the step 1 plan's §3.34).
#[allow(clippy::too_many_arguments)]
fn re_home_apply(
    cmd: ReHomeCmd,
    config: &StubConfig,
    regions: &mut RealmRegions,
    placements: &PlacementLedger,
    self_node: NodeId,
    realm_fence: Fence,
    tick: UniverseTick,
    dots: &mut Dots,
    adopt: super::exterior::AdoptSide<'_>,
    registration: &mut GhostColliderRegistration,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    // ★ THE KEY'S FORM SAYS HOW THE THING LANDS (F1; the step 1 plan's §3.37 item 3), the directory's own key space as the
    // crossing's envelope reads it: an entity key commits the thing's own authority (an occupant lands), an exterior
    // (`Ship`) key commits a child realm's exterior (the child lands as this realm's child). Each landing reads the
    // thing's row on the table of kinds and refuses a thing whose row is not its own.
    match cmd.subject {
        DirectoryKey::Entity(entity) => re_home_occupant(
            entity,
            cmd,
            config,
            regions,
            placements,
            self_node,
            realm_fence,
            dots,
            registration,
            stats,
            outbox,
        ),
        DirectoryKey::Ship(entity) => {
            let (pose, bytes) = re_home_payload(cmd.state);
            let landed = super::kinds::re_home_child(
                super::kinds::ChildReHome {
                    entity,
                    fence: cmd.new_fence,
                    pose,
                    bytes,
                },
                super::kinds::ChildLanding {
                    config,
                    regions,
                    placements,
                    adopt,
                    tick,
                    stats: &mut *stats,
                    outbox,
                },
            );
            stats.re_home_adopted += u64::from(landed);
            landed
        }
        DirectoryKey::Session(_) | DirectoryKey::Realm(_) => {
            stats.re_home_no_entity += 1;
            false
        }
    }
}

/// The re-home's pose, with the thing's bytes where the saga held them (PH33; wire minor 51).
fn re_home_payload(state: ReHomeState) -> (StampedPose, Option<Vec<u8>>) {
    match state {
        ReHomeState::PoseOnly(raw) => (raw, None),
        ReHomeState::PoseAndState { pose, state } => (pose, Some(state)),
    }
}

/// ★ AN OCCUPANT RE-HOMED UNDER ITS ENTITY KEY (D-37; PH33): restored from its bytes by its row, placed, then flipped onto
/// the held thing or minted — the code of `re_home_apply` before F1, unchanged.
#[allow(clippy::too_many_arguments)]
fn re_home_occupant(
    entity: EntityId,
    cmd: ReHomeCmd,
    config: &StubConfig,
    regions: &RealmRegions,
    placements: &PlacementLedger,
    self_node: NodeId,
    realm_fence: Fence,
    dots: &mut Dots,
    registration: &mut GhostColliderRegistration,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    // ★ THE THING'S OWN BYTES, WHERE THE SAGA HELD THEM (PH33; the step 1 plan's §3.33 item 3; wire minor 51), read whole
    // by the thing's row of the table of kinds before anything lands: bytes that do not restore it refuse the re-home
    // (HR2: never a default). A saga that held no bytes ships the pose alone.
    let (raw, bytes) = re_home_payload(cmd.state);
    let restored = match bytes
        .map(|state| super::kinds::restore(entity, &state))
        .transpose()
    {
        Ok(restored) => restored,
        Err(err) => {
            stats.re_home_state_refused += 1;
            tracing::error!(
                %err,
                %entity,
                "refusing a re-home whose bytes this shard cannot restore — the entity is NOT reconstructed"
            );
            return false;
        }
    };
    // Never trust the network: sanitize the carried pose to finite at this ingress.
    // THE RECEIVER'S CONVERSION — the SAME helper the crossing ingress uses, because there is ONE rule
    // and this is the second place a pose enters a shard (see `place_arriving_pose`). A pose this shard
    // cannot measure means NO dot is created: reconstructing an entity at an unplaceable position is the
    // failure this ingress exists to prevent.
    // The D-37 forward re-home names no destination realm of its own: the target IS the shard receiving
    // the command, so the realm it re-homes into is that shard's own. (The durable crossing ingress reads
    // its destination off the envelope, because a crossing can name a co-hosted child.)
    let sanitized = raw.sanitized();
    // ★ F8-8 (ruling PH78; the step 1 plan's §3.108 item 3 (b)): the seam that the thing crossed, as a crossing's record
    // names it, for the copy's watch.
    let seam = Some(sanitized.frame);
    let placed = super::place_arriving_motion(
        sanitized,
        vd_core::glam::DVec3::ZERO,
        config.realm,
        config,
        regions,
        placements,
        stats,
    );
    let (pose, spin) = match placed {
        Ok(placed) => placed,
        Err(err) => {
            stats.arrivals_unplaceable += 1;
            tracing::error!(
                %err,
                arriving = ?sanitized.frame,
                own = ?config.realm,
                %entity,
                "refusing a re-home this shard cannot place — the entity is NOT reconstructed"
            );
            return false;
        }
    };
    // ★ HOW ITS BODY WENT ON SINCE ITS RECORD (F8-16a; the step 1 plan's §3.124 item 4), as at a crossing's landing: out
    // of a child it turned with the child; one that came down turns against this realm's own turn. One that comes back to
    // the computer that it left kept its facing in this realm. Example: the galaxy's computer dies while a player flies out
    // of a turning ship's hull, and the player is back in the hull, looking where they looked. ★ Its place is another
    // matter: a record in this realm's own frame says that this realm is the one at the seam, also for one that comes back,
    // so the body flew straight on beside it, as the copy here did.
    let at_the_seam = sanitized.frame == pose.frame;
    let comes_back = cmd.source == self_node;
    let went_on = WentOn {
        turns: (!at_the_seam | comes_back).then_some(spin),
        at_the_seam,
    };
    // SAME-ENTITY GUARD (batch review, MAJOR): the target may ALREADY hold a dot for this entity —
    // the retained Ghost its own outward demote left behind, found here whenever the forward
    // re-home's target resolution (the flushed pose's frame realm) lands the entity back on its
    // SOURCE shard. Inserting under the synthetic key would mint a SECOND dot for one EntityId: the
    // orphan Ghost's hand-off hold then runs to TTL and the expiry fan broadcasts `EntityRemoved`
    // for an entity this shard now OWNS and emits, and a later stale band-exit `Despawn` tears out
    // whichever ghost-shaped dot it finds. So the held dot is FLIPPED in place — same session key,
    // keeping the client linkage it retained — and AUTHORITY-UNIQUE stays ≤ 1 dot per entity.
    // ★ A HELD THING FLIPS WHERE IT CAN STAND WHOLE (PH33): with the bytes' state, or with its own where it holds one; a held
    // slot with no state and no bytes cannot, and falls to the refusal below.
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the first copy of the thing, from the book's index.
    let held = dots.0.copies_of(entity).next().map(|(s, _)| s);
    let session = match (held, restored) {
        (Some(session), restored) if restored.is_some() | dots.0[&session].landed() => {
            // The re-home's own record places the thing, so a crossing's record that waited here goes (F8-16a).
            let _ = dots.0.take_record(&session);
            let dot = dots
                .0
                .get_mut(&session)
                .expect("the same-entity dot was just found");
            // The directory CAS committed THIS shard as the owner at `cmd.new_fence`, so re-own the held
            // dot at that exact fence — the same direct re-own the source==dest Promote arm performs
            // (a strict-newer FSM Promote would `StaleFence` against the demote that landed this fence).
            dot.authority = Authority::Owned {
                fence: cmd.new_fence,
            };
            dot.entity_fence = cmd.new_fence;
            dot.granted = true;
            dot.departing = false;
            dot.adopting = false;
            // ★ F7-4 (§3.96 item 3 (a)): this hand-over's re-home placed the copy here.
            dot.placed_by = Some(cmd.transfer);
            // The whole arriving pose (2026-09-14): position, the facing the conversion computed, and
            // the swept prior — ONE write, the same the crossing ingress uses. The held dot this flips
            // may carry the angle pair of the realm it LEFT, and the look rebuilds the orientation from
            // that pair every tick; deriving the pair here is what the fresh-mint arm below already
            // does for the orphan case (★THE RE-HOME FACING). ★ The bytes' state lands first (PH33): the saga's record, as
            // the pose is; with the pose alone the held thing keeps its own.
            if let Some(restored) = restored {
                restored.land_on(dot);
            }
            dot.adopt_motion(pose, went_on);
            dot.closes_its_slot(); // the owner takes the inputs from here on (F8-16a, rule 18)
            stats.re_home_flipped += 1;
            session
        }
        (None, Some(restored)) => {
            // Deterministic clientless session key (entity id ↦ session) so seed-replay stays byte-identical and
            // the oracle held-set sees exactly one Owned dot for this entity. ★ The player's input slot finds it by this
            // key and gives it the session, the gateway and the account (F4).
            let session = clientless_key(entity);
            let mut dot = Dot {
                last_stick: None,
                walk_stick: None,
                stick_at: TickId(0),
                stick_said: UniverseTick(0),
                session_ask_at: TickId(0),
                // ★ NO THING BUILT (PH32 item 1, PH33): the slot holds no state; the bytes land on it below.
                walker: None,
                entity,
                account: AccountId(0), // no client yet: the player's input slot brings the account (F4)
                session_fence: Fence::GENESIS,
                gateway: config.orchestrator, // no client yet (`Dot::has_client`): no word goes to a gateway
                granted: true,
                input_active: false,
                adopting: false,
                authority: Authority::Owned {
                    fence: cmd.new_fence,
                },
                departing: false,
                entity_fence: cmd.new_fence,
                pose,
                // ★THE RE-HOME FACING (measured by the owner flying, 2026-08-21: "when I'm re-homed
                // the direction I look and the direction W moves me are not aligned").
                //
                // A crossing CONVERTS the pose's orientation into the destination frame — correctly.
                // But the input integrator does not read that orientation; it REBUILDS it each tick
                // from the yaw/pitch pair. Handing the arriving dot a converted pose and a zeroed
                // pair therefore threw the player's facing away on the first input tick after every
                // re-home: the body snapped to the new frame's default heading while the client's
                // own camera kept the heading it had, so looking and moving came apart.
                //
                // The angles are now DERIVED from the converted orientation, so the rebuild
                // reproduces exactly the facing the crossing computed.
                yaw: kinematics::yaw_pitch_in_frame(
                    pose.orient * vd_core::glam::DVec3::Y,
                    pose.orient,
                )
                .0,
                pitch: kinematics::yaw_pitch_in_frame(
                    pose.orient * vd_core::glam::DVec3::Y,
                    pose.orient,
                )
                .1,
                // The converted pose's own up crosses with it (ruling V11).
                up: pose.orient * vd_core::glam::DVec3::Y,
                last_applied_seq: None,
                // Seed to the re-homed pose offset: this tick's swept segment is degenerate.
                look_extent_m: vd_core::look::OCCUPANT_FIGURE_EXTENT_M,
                prev_offset: pose.pos,
                prev_at: pose.universe_tick,
                before_bytes: None,
                // ★ F7-4 (§3.96 item 3 (a)): this hand-over's re-home placed the copy here.
                placed_by: Some(cmd.transfer),
            };
            // ★ THE THING LANDS FROM ITS BYTES, THEN AS AN ARRIVAL (PH33; the track's decision under PH30): the one landing of
            // the crossing and the flip — its own state from the bytes, then the whole arriving pose through the one write,
            // which steps the gap from the record's tick by this realm's law and takes this realm's up (S1.9, §3.29, §3.31).
            restored.land_on(&mut dot);
            dot.adopt_motion(pose, went_on);
            dots.0.insert(session, dot);
            session
        }
        _ => {
            // ★ A POSE ALONE BUILDS NOTHING (PH33; §3.33 item 3): no bytes came (a saga that held none), and this target
            // holds no landed state for the thing. Nothing lands, nothing is journaled or acked. The saga never aborts a
            // re-homed promote (D-37 Slice 2d): it re-drives the adopt at each timeout, and the thing is held nowhere
            // whole (registered, the step 1 plan's §3.34).
            stats.re_home_without_state += 1;
            tracing::error!(
                %entity,
                "refusing a re-home with a pose and no bytes for a thing this shard does not hold whole — nothing is built"
            );
            return false;
        }
    };
    stats.re_home_adopted += 1;
    // Register the (re-home) source as a ghost-neighbor + spawn its ghost — the target (owner) now drives
    // the collider feed to it, exactly as `promote_apply` does. Shared tail — see the fn doc. `self_node`
    // guards the source==dest same-node re-home (no self-ghost feed loop).
    register_and_spawn_source_ghost(
        entity,
        session,
        cmd.source,
        self_node,
        pose,
        cmd.new_fence,
        seam,
        registration,
        outbox,
    );
    // ★ THE WORD OF THE LANDING (F4; the step 1 plan's §3.77 item 6): the client of a kept body, or of a body that the slot
    // made before this landing, sees the player here. A body with no client says nothing: its slot says it.
    let landed = &dots.0[&session];
    if landed.has_client(config.orchestrator) {
        say_the_player_is_here(session, landed, config, realm_fence, outbox);
    }
    true
}

/// Whether a dot is the local granted, non-departing holder of `entity` (the self-fence target).
/// Monomorphic predicate so the chained `&&`s are covered in one helper, not the reply arm.
///
/// ⚠️ INTENTIONALLY identical-bodied to [`crossing_target`] AND [`flush_target`] — a TRIPLET, DO NOT
/// merge them (the `twin-D1` reconciliation; unrelated to DEFERRED `D-1`). The NAMES carry distinct
/// intents at disjoint call sites/shards: this finds the SOURCE's held dot to DEMOTE on the saga
/// `Demote`; `crossing_target` finds the DEST dot to APPLY a crossing; `flush_target` finds the
/// SOURCE's held dot to SHIP its pose. AUTHORITY-UNIQUE bounds each to ≤1 dot — see [`crossing_target`].
#[must_use]
fn foreign_takeover_target(dot: &Dot, entity: EntityId) -> bool {
    (dot.entity == entity) & dot.granted & !dot.departing
}

/// ★ F6-1 (ruling PH55; the step 1 plan's §3.86 item 4, corrected after the build's first run): whether `dot` is an arrival
/// of `entity` that waits for its grant — a crossing's envelope landed it (`adopting`), the directory's answer that grants
/// it has not come, and it does not depart. A login's copy is not an arrival: its grant promotes it at its own fence.
/// Example: the galaxy's copy of a player waits for its grant; the answer and the promote at fence 2 are held on a cut
/// link, and the order to demote at fence 3 comes first. The guard fences this copy, so the late promote is refused.
fn arrival_before_grant(dot: &Dot, entity: EntityId) -> bool {
    (dot.entity == entity) & dot.adopting & !dot.granted & !dot.departing
}

/// SOURCE side of the 1d.1 pose flush: ship the authoritative pose of the held subject dot back to
/// the orchestrator (`TransferAck::SourceFlushed`), so the saga can stamp the crossing. Read-only —
/// authority is unchanged (the abort-path `ThawSource` is the only stateful source undo). Three
/// total paths, all covered: a non-Entity subject → no-op; the subject not held here → counted
/// no-op (a stale/misrouted flush); held → ship. Monomorphic (the finder + ship are hoisted out of
/// the decode arm — HR5 branchless shim).
///
/// ★ THE DUE FLUSHES (S1.9 part 1; the step 1 plan's §3.29 item 1): each flush that this tick's inbound took, by its
/// hand-over and its step, so one that comes again takes its own place. [`ship_due_flushes`] ships it right after this
/// tick's walker step, so the record speaks at this tick (before S1.9 it shipped the walker one tick old: 10 m behind
/// at the suit's boost). ★ A hull's flush goes the same way since F8-15d (the step 1 plan's §3.122).
///
/// ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): NO REFUSED FLUSH IS KEPT. The kept flushes of
/// D-TERRAIN-5 item 15 (2026-09-12), each tried again at every tick while its crossing stayed in flight, are gone with
/// their three counters: a flush whose crossing is not true any more is answered at once ([`answer_not_true`]), and the
/// orchestrator aborts the hand-over. The retry made no refused crossing true while the freeze held the stick; it only
/// kept the stick dead until the freeze's deadline.
///
/// ★ ONE FLUSH WAITS (F8-15d, rule W; the step 1 plan's §3.122): the flush of a thing that waits for its ground stays
/// here until the thing has its steps. The thing's own record speaks at an older tick, and a record that is stamped
/// with the tick of now would leave the thing behind by the whole wait.
#[derive(Resource, Debug, Default)]
pub struct PendingFlushes(pub BTreeMap<(TransferId, u32), FlushSource>);

impl PendingFlushes {
    /// The flush `flush` ships after this tick's steps.
    pub(crate) fn due(&mut self, flush: FlushSource) {
        self.0.insert((flush.transfer, flush.step_id), flush);
    }
}

/// ★ F6-3, THE FLUSH THAT IS NOT TRUE (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): the source's answer to a
/// flush whose crossing the scan's own question does not make any more — the thing's place (a hull's place led over the
/// request's life) is still held by this realm, or is not held by the realm that it was to enter. `Rejected` at the
/// flush's step goes to the orchestrator at once, and it cancels the hand-over that waits for this flush; nothing is kept
/// here, and nothing holds the thing. One rule for every thing that crosses: a loose thing answers each refusal at once
/// since E-1.
///
/// Example: a player flies out of System 7 and turns back in the tick after its shard asked for the hand-over. At the
/// flush it is inside again: System 7 answers, and the hand-over aborts within about 3 ticks, not at the freeze's
/// deadline 24 ticks later.
///
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.125, rule B-10): so is a flush of a hand-over that is not the one in flight here
/// ([`ship_due_flushes`]). The orchestrator drops an answer about a hand-over that is over.
pub(crate) fn answer_not_true(
    flush_transfer: TransferId,
    step_id: u32,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    stats.flush_not_true_answered += 1;
    tracing::info!(
        transfer = ?flush_transfer,
        "FLUSH ANSWERED: the crossing is not true any more — the orchestrator cancels the hand-over; nothing is kept"
    );
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::Rejected {
            transfer_id: flush_transfer,
            step_id,
            reason: TransferStepRejectReason::SpatialPrecondition,
        }),
    );
}

/// One attempt to ship the held subject's pose for `flush` (the occupant's path of [`ship_due_flushes`]). Monomorphic;
/// every arm is a test's. ★ A shipped flush starts the thing's hand-over (S1.9 part 1, the hold rule; the step 1 plan's
/// §3.29 item 2): while its crossing stays in flight, its own push holds its speed, as the destination's does over the
/// gap. ★ The bytes come from the table of kinds (`stub::kinds::hand_over`, PH33); an occupant whose own state has not
/// landed hands over nothing, and nothing ships. ★ Only the flush of the crossing in flight here comes here (slice 2's part
/// 2d, the step 1 plan's §3.68 item 12; F8-16c, rule B-10: before it the place of any other flush went out with no hold).
/// ★ F8-16a (§3.124 item 4): a thing that stands at the seam, because its first record
/// left more than one window ago, leaves again with its own motion, and its window starts again. ★ F6-3: a flush whose
/// crossing is not true any more is answered at once
/// ([`answer_not_true`]); a fault (no place for the destination, a missing book) sends nothing, and the saga's deadline
/// aborts it with the source still holding the thing.
#[allow(clippy::too_many_arguments)]
fn ship_occupant_flush(
    flush: &FlushSource,
    entity: EntityId,
    config: &StubConfig,
    regions: &RealmRegions,
    placements: &PlacementLedger,
    tick: UniverseTick,
    dots: &mut Dots,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let found = dots
        .0
        .copies_of(entity)
        .find(|(_, d)| flush_target(d, entity))
        .map(|(session, _)| session);
    let Some(dot) = found.and_then(|session| dots.0.get_mut(&session)) else {
        // (Its player logged out in this very tick: its crossing is in flight until the next scan.)
        tracing::warn!(%entity, "FlushSource for an entity this shard does not hold — no pose to ship");
        return;
    };
    dot.takes_up_its_motion(placements);
    let stale_before = stats.flush_stale_exit + stats.flush_stale_entry;
    let Some(pose) = flush_pose_for_dest(
        dot.pose,
        flush.to_realm,
        config,
        regions,
        placements,
        tick,
        stats,
    ) else {
        // Counted + logged inside the helper. ★ F6-3: a refusal that moved a stale counter is a crossing that is not true
        // any more, answered at once; a real fault ships nothing, so the saga times out and aborts, and the source keeps
        // authority — the entity stays somewhere real rather than being handed over with a position nobody can vouch for.
        let stale_now = stats.flush_stale_exit + stats.flush_stale_entry;
        // One closure and no branch (HR5): a fault's refusal sends nothing and has no region of its own.
        let _answered = (stale_now > stale_before)
            .then(|| answer_not_true(flush.transfer, flush.step_id, config, stats, outbox));
        return;
    };
    // ★ THE THING'S OWN BYTES (PH33; §3.33 item 2), with the start of its hold.
    // No state, nothing to hand over: nothing ships, and the saga times out and aborts with the source still holding the
    // thing.
    let Some(state) = super::kinds::hand_over(dot, &pose) else {
        stats.flush_without_state += 1;
        tracing::error!(
            %entity,
            transfer = ?flush.transfer,
            "a flush for an occupant whose own state has not landed — nothing to hand over, nothing shipped"
        );
        return;
    };
    // THE B-1 MEASUREMENT (placement arc S0→S2): the instant the shipped pose SPEAKS AT against this
    // shard's clock at the flush. Before the fix the pose shipped at its frozen latch stamp and this
    // measured 1 tick in the in-process cluster; the flush now re-reads the world at the head book's
    // instant, so any gap here is a re-opened frozen-instant defect (the crossing e2e pins it to 0).
    stats.flush_stamp_gap_ticks_max = stats
        .flush_stamp_gap_ticks_max
        .max(tick.0.saturating_sub(pose.universe_tick.0));
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::SourceFlushed {
            transfer_id: flush.transfer,
            step_id: flush.step_id,
            pose,
            // The newest input that this record holds. ★ The gateway's cut goes back to it (F8-16a, rule 18;
            // `vd_sim::saga`), so the inputs behind it count at the destination.
            drained_seq: dot.last_applied_seq.unwrap_or(0),
            // ★ THE THING'S OWN BYTES CROSS WITH IT (S1.9 part 2; §3.31 item 4; PH32 item 1; PH33): for a player its
            // body, its suit with the switch, and the switch key's parity, by the kind's schema (104 bytes with a suit,
            // 78 without).
            state,
        }),
    );
}

/// ★ THE DUE FLUSHES SHIPPED (S1.9 part 1, ruling PH-Q6; the step 1 plan's §3.29 item 1), right after this tick's
/// walker step: each flush that this tick's inbound took ships the thing's record after its step of this tick, so the
/// record speaks at this tick and the destination steps the gap from it. ★ F6-3: a flush whose crossing is not true any
/// more is answered at once and kept nowhere; a fault is left to the saga's timeout.
///
/// ★ A THING THAT WAITS FOR ITS GROUND IS HANDED OVER WHEN IT HAS ITS STEPS (F8-15d, rule W; the step 1 plan's §3.122):
/// its flush stays due, counted at each tick (`hand_overs_waited`), and ships in the tick in which its ground is here.
/// A realm that pauses answers none of the flushes that waited (F8-3): the orchestrator asks again.
///
/// ★ A HAND-OVER TAKES A THING ONLY FROM A SOURCE THAT ASKS FOR IT NOW (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10;
/// before it the place of such a flush went out and nothing held the thing). The first question, for each kind of thing: is
/// this flush the one of the crossing in flight here ([`RequestInFlight::names`])? Where it is not, no place leaves: the flush
/// is answered at once ([`answer_not_true`]) and counted (`flushes_late`), and the orchestrator ends the hand-over that
/// waits for it. So each place that leaves a shard has its hold. Such a flush comes where this shard gave its request up or
/// took it back and the request arrived late, where the shard started again, and as a late copy.
///
/// **Example.** A player cruises out of a hull's realm at the suit's boost, 500 m/s. The flush comes in tick N's inbound;
/// the walker step takes the player 10 m on; this system ships that place, stamped N, and the player's hold starts. If
/// the player waits two ticks for the ground of a planet, the place of tick N + 2 ships, stamped N + 2. A flush of the
/// player's earlier crossing, which ended a minute ago, ships nothing, and the player walks on by its key.
#[allow(clippy::too_many_arguments)]
pub(crate) fn ship_due_flushes(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    regions: Res<RealmRegions>,
    placements: Res<crate::stub::placement::Placements>,
    pause: Res<crate::stub::pause::RealmPause>,
    mut dots: ResMut<Dots>,
    mut driven: ResMut<crate::stub::authored::MovingChildren>,
    exterior: Res<crate::stub::realm_head::ExteriorAuthority>,
    // ★ The crossing in flight of each thing: the flush of any other hand-over takes nothing (rule B-10).
    in_flight: Res<RequestInFlight>,
    mut pending: ResMut<PendingFlushes>,
    mut stats: ResMut<StubStats>,
    mut outbox: ResMut<OutboundBox>,
) {
    if pending.0.is_empty() {
        return;
    }
    let due = std::mem::take(&mut pending.0);
    if pause.is_paused() {
        stats.flushes_paused += due.len() as u64;
        return;
    }
    for flush in due.into_values() {
        // ★ Before all others, so a flush of another hand-over never waits for a ground here.
        let thing = super::containment::crossing_thing(flush.subject);
        let Some(entity) = thing.filter(|thing| in_flight.names(*thing, flush.transfer)) else {
            stats.flushes_late += 1;
            answer_not_true(
                flush.transfer,
                flush.step_id,
                &config,
                &mut stats,
                &mut outbox,
            );
            continue;
        };
        if waits_for_ground(flush.subject, &dots, &driven) {
            stats.hand_overs_waited += 1;
            pending.due(flush);
            continue;
        }
        // The ruler switch, slice 2: a `Ship` subject is a driven child's EXTERIOR, flushed by its parent.
        if flush.subject == DirectoryKey::Ship(entity) {
            crate::stub::exterior::flush_exterior(
                flush.transfer,
                flush.step_id,
                entity,
                flush.to_realm,
                &config,
                &regions,
                &placements.0,
                clock.universe_tick,
                &mut driven,
                &exterior,
                &mut stats,
                &mut outbox,
            );
            continue;
        }
        ship_occupant_flush(
            &flush,
            entity,
            &config,
            &regions,
            &placements.0,
            clock.universe_tick,
            &mut dots,
            &mut stats,
            &mut outbox,
        );
    }
}

/// ★ WHETHER THE THING OF A FLUSH WAITS FOR ITS GROUND HERE (F8-15d, rule W): a hull that this realm moves and that
/// owes steps, or the held copy of an occupant that took no step at the last pass.
fn waits_for_ground(
    subject: DirectoryKey,
    dots: &Dots,
    driven: &crate::stub::authored::MovingChildren,
) -> bool {
    if let DirectoryKey::Ship(entity) = subject {
        return driven.waits_for_ground(RealmId::Ship(entity));
    }
    subject.transfer_subject_entity().is_some_and(|entity| {
        let mut copies = dots.0.copies_of(entity);
        copies.any(|(_, dot)| flush_target(dot, entity) & dot.waits_for_ground())
    })
}

/// Whether a dot is the local held holder of `entity` whose pose the source flushes. Monomorphic
/// (the `&`s are covered once here, not the decode arm). The THIRD member of the identical-bodied
/// `twin-D1` triplet ([`foreign_takeover_target`], [`crossing_target`]) — DO NOT merge (distinct
/// intent: this SHIPS a pose; disjoint call site; AUTHORITY-UNIQUE bounds it to ≤1 dot).
#[must_use]
fn flush_target(dot: &Dot, entity: EntityId) -> bool {
    (dot.entity == entity) & dot.granted & !dot.departing
}
