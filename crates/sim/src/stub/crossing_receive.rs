//! THE DESTINATION'S ADOPT: the crossed entity STATE, journaled exactly once.
//!
//! Owns: the idempotency journal keyed on `(transfer, step)` — the same key the gateway's RAM
//! journal and the durable table use, one machinery at three altitudes — the buffer that holds a
//! crossing which raced ahead of its dot's grant flip, and the apply that lands the pose and the
//! occupant's own state on the adopted dot.
//!
//! ★ A THING LANDS FROM ITS OWN BYTES (S1.9 part 2; PH32 item 1; PH33): what a thing IS rides the
//! crossing's `state` bytes. This receiver does not know what kind of thing it carries: the table of
//! kinds (`stub::kinds`) reads the bytes by the thing's row and lands the thing. Bytes that this shard
//! cannot read refuse the crossing whole — never read as a default (HR2) — and no shard builds a
//! thing in their place.
//!
//! **Example.** A player with the suit's switch off steps off a hull's deck into the home planet's
//! realm. The hull's shard ships the player's own bytes with the pose; the planet's shard lands the
//! player from them, the switch still off, so the player falls on.
//!
//! Does NOT own: the decision to accept. A crossing below the dot's recorded authority fence is a
//! stale replay and is refused here on the same rule every other receiver uses. Nor does it own
//! the conversion of the pose it applies — it receives a value already measured in this realm's
//! frame.

use super::kinds::{Arrival, Landing, Restored};
use super::lives::{InWait, Lives, is_over, step_in_wait};
use super::{
    Dot, Dots, Handed, OwnedTransients, RealmRegions, StubConfig, StubStats, WentOn,
    adopt_transient_batch, place_arriving_motion,
};
use crate::authority::AuthorityCmd;
use crate::io::MsgClass;
use crate::runtime::OutboundBox;
use bevy_ecs::prelude::Resource;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::placement::PlacementLedger;
use vd_core::pose::StampedPose;
use vd_core::{EntityId, EpochId, Fence, SessionId, TickId, TransferId};
use vd_wire::intershard::{InterShardFlow, TransferAck, TransferEnvelope, TransitionPayload};

/// The outcome of journaling one transferred-entity-state step (1d.0).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepOutcome {
    /// This `(transfer, step_id)` was not yet applied — the caller MUST apply the effect.
    FirstApply,
    /// A redelivery of an already-applied step — the caller MUST NOT re-apply (re-ack only).
    AlreadyApplied,
}

/// The dest shard's idempotency journal for transferred-entity-STATE steps (1d.0): the IN-MEMORY
/// backing of the frozen `IdempotencyKey::TransferStep{transfer, step_id}` dedup. It keys on the
/// `(TransferId, step_id)` tuple — the SAME key the gateway's per-session RAM journal uses
/// (`gateway.rs` `recorded`/`journal`) and the durable redb `applied_steps` table will use at P3
/// (HR3 ONE machinery, many stores; the store differs per altitude, the KEY and the
/// consult-before-effect / record-after-effect discipline do not — DEFERRED D-22). It is NEVER a
/// dest-local key.
///
/// The receiver consults it BEFORE it applies a step and records AFTER it. (An in-mem backing cannot crash mid-step —
/// the durable crash window is a P3 concern, D-22.)
///
/// ★ THE ROWS HAVE A LIFE (D3; slice 2's part 2d; rulings PH48 and PH49; the step 1 plan's §3.68 item 1; it closes the
/// retention bound that this journal owed, D-22): all rows of one hand-over at this shard leave together, W ticks
/// (`StubConfig::rows_life_ticks`) after the last step that made a NEW row here. A redelivery and a probe change
/// nothing, so a live saga that sends its step again in each period never keeps a row for ever. A life starts at the
/// end of the drain that wrote the row ([`Self::end_of_drain`]), so no row leaves too early. A step that comes after
/// its row left meets the thing's own state (D1, the adopt's state rule, the head of a placing step), so it gives the
/// same result with its row and without it.
///
/// Example: the galaxy's shard takes a crate from System 7. It writes the batch's row at tick 10 and the promote's row
/// at tick 14, and both rows leave together at tick 270 (W = 256 ticks, 5.12 s at 50 Hz).
#[derive(Resource, Debug, Default)]
pub struct AppliedSteps {
    rows: BTreeSet<(TransferId, u32)>,
    /// The hand-overs that got a new row in this drain: their lives start at its end.
    fresh: BTreeSet<TransferId>,
    lives: Lives<TransferId>,
}

impl AppliedSteps {
    /// Journal one transfer step by its `IdempotencyKey::TransferStep` components (passed as the
    /// canonical `(transfer, step_id)`, never a dest-local id). Idempotent: the FIRST call records
    /// and returns [`StepOutcome::FirstApply`]; every redelivery of the same key returns
    /// [`StepOutcome::AlreadyApplied`] WITHOUT re-effect. A distinct `step_id` or `transfer` is
    /// independent.
    pub fn journal_step(&mut self, transfer: TransferId, step_id: u32) -> StepOutcome {
        if self.rows.insert((transfer, step_id)) {
            self.fresh.insert(transfer);
            StepOutcome::FirstApply
        } else {
            StepOutcome::AlreadyApplied
        }
    }

    /// Non-mutating probe: has `(transfer, step_id)` been journaled? Used by the relocated dest
    /// promote (1d.5b.3b) to gate the `Ghost→Owned` flip on the crossing pose having LANDED
    /// (`STUB_CROSSING_STEP` applied) — pose-before-promote, so a `Promote` racing ahead of its
    /// crossing never flips a poseless dot. Read-only (unlike `journal_step`, which records).
    #[must_use]
    pub fn is_applied(&self, transfer: TransferId, step_id: u32) -> bool {
        self.rows.contains(&(transfer, step_id))
    }

    /// ★ THE END OF THE DRAIN at the local tick `now` (D3; the step 1 plan's §3.68 items 1 and 7): the life of each
    /// hand-over that got a new row in this drain starts now, and each hand-over whose life of `life` ticks is over
    /// leaves with all its rows. `life` 0 is disarmed (unit rigs only). It reads the new and the due hand-overs only,
    /// never the whole journal.
    pub(crate) fn end_of_drain(&mut self, now: u64, life: u32) {
        for transfer in std::mem::take(&mut self.fresh) {
            self.lives.start(transfer, now);
        }
        while let Some((_, transfer)) = self
            .lives
            .first()
            .filter(|(since, _)| is_over(*since, now, life))
        {
            self.lives.end(transfer);
            let rows: Vec<(TransferId, u32)> = self
                .rows
                .range((transfer, 0)..=(transfer, u32::MAX))
                .copied()
                .collect();
            for row in rows {
                self.rows.remove(&row);
            }
        }
    }

    /// ★ How many rows the journal holds (slice 2's census, G-COUNT; the step 1 plan's §3.59). Example: after a
    /// crate's round trip out of System 7 and back, System 7 holds the rows of its release and of the return's
    /// batch and promote, until W ticks after the last one of each hand-over.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rows.len()
    }

    /// ★ Whether the journal holds no row (slice 2's census).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }
}

/// One entity-state crossing held until its dot is adopted (1d.1). The `StubCrossing`, emitted by
/// the saga at the CAS, races AHEAD of the dest's adopt (which is gated behind
/// `OpenInputSlot`→`HeadRead`→grant-flip under the 1c.8 promote-before-demote model), so a
/// crossing that arrives before the grant flips is BUFFERED here and drained at the flip — the
/// arrival/adopt ordering is decoupled within a SINGLE delivery (no re-emit needed).
#[derive(Debug, Clone, Copy, PartialEq)]
struct PendingCrossing {
    transfer: TransferId,
    step_id: u32,
    fence: Fence,
    pose: StampedPose,
    /// ★ How the body went on since its record (F8-16a; [`Handed::went_on_in`]).
    went_on: WentOn,
    /// ★ The record as it came, for a promote that comes late (F8-16a; the step 1 plan's §3.124 item 4).
    came: Handed,
    /// ★ The occupant's own state, read whole from the crossing's bytes before it was buffered (§3.31 item 4; PH33).
    restored: Restored,
}

/// Crossings buffered awaiting their dot's adopt grant-flip, keyed by the subject entity (1d.1).
/// Drained by `drain_pending_crossing` on the flip. In normal operation it holds ≤(concurrent
/// inbound transfers) entries transiently — the adopt lands within a few ticks.
///
/// ★ A WAIT HAS A LIFE, AND THE NEWEST FENCE WAITS (slice 2's part 2d; ruling PH49; the step 1 plan's §3.68 item 4; it
/// closes the cleanup that this buffer owed, D-22), by the one rule that the placing steps have too
/// ([`step_in_wait`]):
/// - the same crossing again (the same hand-over at the same fence) keeps its wait and its start;
/// - an older crossing never takes the place of the one that waits: refused, counted (`crossings_stale`);
/// - another crossing at an equal or newer fence takes the place, and its wait starts (`crossings_buffered`); the one
///   that gives its place is counted as refused (`crossings_stale`);
/// - a crossing that waits W ticks (`StubConfig::rows_life_ticks`) leaves, counted (`crossings_waited_out`). A live
///   saga sends its crossing again at the next timeout of its `Promoting` state, so the player lands then.
///
/// Example: a late copy of a player's crossing into the galaxy comes after the player went on into System 8. The galaxy
/// has no dot for the player, so the copy waits here, and it leaves 5.12 s later.
#[derive(Resource, Debug, Default)]
pub struct PendingCrossings {
    waiting: BTreeMap<EntityId, PendingCrossing>,
    lives: Lives<EntityId>,
}

impl PendingCrossings {
    /// The crossing of `entity` waits for its dot's adopt from the local tick `now`, by the rule above.
    fn wait(
        &mut self,
        entity: EntityId,
        crossing: PendingCrossing,
        now: u64,
        stats: &mut StubStats,
    ) {
        let held = self.waiting.get(&entity).map(|w| (w.fence, w.transfer));
        match step_in_wait(held, (crossing.fence, crossing.transfer)) {
            InWait::Same => {}
            InWait::Older => stats.crossings_stale += 1,
            InWait::Takes => {
                let gave_place = self.waiting.insert(entity, crossing).is_some();
                stats.crossings_stale += u64::from(gave_place);
                stats.crossings_buffered += 1;
                self.lives.start(entity, now);
            }
        }
    }

    /// The waiting crossing of `entity`, out of the book.
    fn take(&mut self, entity: EntityId) -> Option<PendingCrossing> {
        self.lives.end(entity);
        self.waiting.remove(&entity)
    }

    /// ★ THE END OF THE DRAIN at the local tick `now`: each crossing that waited `life` ticks leaves, counted
    /// (`crossings_waited_out`). `life` 0 is disarmed (unit rigs only). It reads the due entries only.
    pub(crate) fn end_of_drain(&mut self, now: u64, life: u32, stats: &mut StubStats) {
        while let Some((_, entity)) = self
            .lives
            .first()
            .filter(|(since, _)| is_over(*since, now, life))
        {
            let _ = self.take(entity);
            stats.crossings_waited_out += 1;
        }
    }

    /// ★ How many crossings wait for their dot's adopt (slice 2's census, G-COUNT; the step 1 plan's §3.59).
    /// Example: a player's crossing into the galaxy waits here until the galaxy's adopt grant for the player
    /// flips.
    #[must_use]
    pub fn len(&self) -> usize {
        self.waiting.len()
    }

    /// ★ Whether no crossing waits (slice 2's census).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.waiting.is_empty()
    }
}

/// DEST side of the 1d.1 crossing: adopt the crossed entity STATE (the pose, and since S1.9 part 2
/// the thing's own state from its bytes). Consumes only `StubCrossing` (other payload kinds are a counted no-op).
/// ★ The thing lands by its row of the table of kinds (`stub::kinds::land`, PH33): a hull as a child,
/// an occupant on its adopted dot. If the adopt grant has not flipped yet (the crossing, emitted at
/// CAS, races ahead of the dest's adopt under the 1c.8 promote-before-demote model), BUFFER it for the
/// flip to drain — do NOT journal/ack until the pose is actually applied. Bytes that this shard cannot
/// read, or a kind with no row, refuse the crossing (counted, not acked, not buffered; §3.31 item 4,
/// §3.33 item 1).
#[allow(clippy::too_many_arguments)]
pub(crate) fn on_transfer_envelope(
    env: TransferEnvelope,
    current_epoch: EpochId,
    config: &StubConfig,
    regions: &mut RealmRegions,
    placements: &PlacementLedger,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    pending: &mut PendingCrossings,
    owned: &mut OwnedTransients,
    adopt: crate::stub::exterior::AdoptSide<'_>,
    waits: crate::stub::placing::WaitSide<'_>,
    tick: vd_core::ids::UniverseTick,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    // transfer_protocol §3.3 fail-safe: a crossing leg whose `universe_epoch` does not match this
    // shard's current epoch is REFUSED — discarded, never applied/buffered/acked — so no entity is
    // ever placed at a stale celestial position. Checked here (before the payload match) so it
    // covers every payload of THIS (`Transfer`) arm — durable crossing, transient batch, initial spawn —
    // and a stale-epoch envelope cannot even strand a `PendingCrossings` entry. The OTHER pose-placing
    // ingress, `on_re_home` (the `InterShardFlow::ReHome` arm), carries the SAME guard, so §3.3 is UNIFORM
    // across both. Counted + fail-loud, mirroring the follower clock's `epoch_mismatches` counted-ignore.
    // (Epoch is exact-match by construction — unlike `schema_version`, a version FLOOR owed at D-31's
    // TLV-blob handshake.)
    if env.universe_epoch != current_epoch {
        stats.crossings_epoch_mismatch += 1;
        return;
    }
    let (entity, to_realm, pose, state) = match env.payload {
        // `to_realm` is READ, not assumed to be this shard's own realm: a co-hosting shard is the
        // destination for every link of the chain it holds, and the arrival has to be measured from the
        // centre of the realm the crossing NAMED. Assuming `config.realm` here is what re-converted an
        // already-placed pose back up into the parent and re-fired the crossing forever.
        TransitionPayload::StubCrossing {
            entity,
            to_realm,
            pose,
            state,
            ..
        } => (entity, to_realm, pose, state),
        // D-7: the DEST adopts a transient batch into its uncounted `Arriving` tier + acks
        // `BatchAdopted` (the gate that lets the orchestrator emit the adopt-before-drop
        // `TransientDrop`). Handled fully here — never the durable StubCrossing dot machinery.
        // `to_realm` is READ here too (audit :105/:374/:384 — it used to be discarded by `..`):
        // the adopt runs the SAME receiver-side conversion as the durable arm below.
        TransitionPayload::TransientBatch {
            to_realm,
            dst_realm_fence,
            items,
            ..
        } => {
            adopt_transient_batch(
                env.transfer_id,
                to_realm,
                dst_realm_fence,
                items,
                config,
                regions,
                placements,
                owned,
                applied,
                stats,
                outbox,
            );
            return;
        }
        TransitionPayload::InitialSpawn { .. } => {
            stats.crossings_unhandled += 1;
            return;
        }
    };
    // THE RECEIVER'S CONVERSION (see `place_arriving_motion` for the two directions and the third case
    // that is a refusal). A pose this shard cannot measure is DROPPED, not applied: applying it would
    // put the entity at a number nobody computed — which, at the scales this arc exists for, is the
    // player standing at the star instead of on the planet.
    // ★ The spin that rides with the pose comes from the thing's row (a hull's exterior states its spin, the star system's
    // physics, design §3.7), placed with the pose through the same book: a crossing never changes how a thing turns.
    let spin = super::kinds::spin_of(entity, &state);
    // ★ F8-16a (§3.124 item 4): the record as it came, for an arrival that waits here longer than the window.
    let came = Handed {
        pose,
        spin,
        to: to_realm,
    };
    let (pose, spin) =
        match place_arriving_motion(pose, spin, to_realm, config, regions, placements, stats) {
            Ok(placed) => placed,
            Err(err) => {
                stats.arrivals_unplaceable += 1;
                // Stage A: the refusal line carries the transfer id (joins the source's "CROSSING REQUEST
                // EMITTED" and the orchestrator's "CROSSING SAGA STARTED") plus the pose's stamp and FULL
                // position — a post-commit refusal here is the permanent strand (§4u refutation 4).
                tracing::error!(
                    %err,
                    transfer = ?env.transfer_id,
                    arriving = ?pose.frame,
                    at_tick = pose.universe_tick.0,
                    pos_m = ?pose
                        .pos
                        .delta_m(vd_core::pose::LatticePos::ORIGIN, pose.frame.tier()),
                    into = ?to_realm,
                    own = ?config.realm,
                    %entity,
                    "refusing a crossing this shard cannot place — the entity is NOT adopted"
                );
                return;
            }
        };
    // ★ THE THING LANDS BY ITS ROW (PH33; the step 1 plan's §3.33 item 1): a hull as a driven child's EXTERIOR onto this
    // realm's roster (the ruler switch, slice 2: `transfer_protocol` §8, "what transfers is the ship's exterior"), an
    // occupant from its own state on its adopted dot ([`land_occupant`]). A refusal after the directory's commit strands
    // the thing: the source has demoted and this shard never promotes it (registered with D-31: the version floor belongs
    // at PREPARE, before the commit).
    super::kinds::land(
        Arrival {
            transfer: env.transfer_id,
            step_id: env.step_id,
            fence: env.fence,
            entity,
            to_realm,
            pose,
            spin,
            came,
            state: &state,
        },
        Landing {
            config,
            regions,
            adopt,
            dots,
            applied,
            pending,
            tick,
            stats,
            outbox,
            waits,
        },
    );
}

/// ★ AN OCCUPANT LANDS FROM ITS OWN STATE (PH33; reached through `stub::kinds::land`): on its adopted dot where the grant
/// has flipped, or BUFFERED from the local tick `now` for the flip to drain (no journal and no ack until the pose and
/// the state are applied; [`PendingCrossings`] says which crossing waits, and how long).
#[allow(clippy::too_many_arguments)]
pub(crate) fn land_occupant(
    arrival: &Arrival<'_>,
    restored: Restored,
    now: u64,
    dots: &mut Dots,
    applied: &mut AppliedSteps,
    pending: &mut PendingCrossings,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let went_on = arrival.came.went_on_in(arrival.pose.frame, arrival.spin);
    // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone, from the book's index.
    let found = dots
        .0
        .copies_of(arrival.entity)
        .find(|(_, d)| crossing_target(d, arrival.entity))
        .map(|(s, _)| s);
    match found {
        Some(session) => {
            let dot = dots.0.get_mut(&session).expect("just found");
            let is_older_body = holds_an_older_body(dot);
            let landed = apply_crossing(
                dot,
                arrival.transfer,
                arrival.step_id,
                arrival.fence,
                (arrival.pose, went_on),
                restored,
                applied,
                config,
                stats,
                outbox,
            );
            // ★ F8-7, PART (c) (ruling PH77; the step 1 plan's §3.107 item 3 (c)): the copy is this crossing's
            // destination, so its life as a tombstone ends. Example: a player walks back into the planet while the
            // planet's old copy of the player is a tombstone; the copy stays for the return's promote.
            crate::stub::stale_picture::crossing_lands(&mut dots.1.tombs, session, landed, stats);
            if landed & is_older_body {
                let dot = dots.0.get_mut(&session).expect("just found");
                waits_for_its_promote(dot, arrival.transfer, arrival.fence, TickId(now));
            }
            if landed {
                dots.0.keep_record(session, arrival.came);
            }
        }
        // The adopt grant has not flipped yet: buffer for the flip to drain (no journal/ack).
        None => pending.wait(
            arrival.entity,
            PendingCrossing {
                transfer: arrival.transfer,
                step_id: arrival.step_id,
                fence: arrival.fence,
                pose: arrival.pose,
                went_on,
                came: arrival.came,
                restored,
            },
            now,
            stats,
        ),
    }
}

/// Whether this shard holds the thing at a fence of an earlier stay: the copy holds it, and it does not hand it over (a
/// hand-over whose source is its own destination demotes its copy by its own order). Monomorphic (HR5).
fn holds_an_older_body(dot: &Dot) -> bool {
    dot.authority.holds() & !crate::stub::kinds::is_handed_over(dot)
}

/// ★ A BODY OF AN EARLIER STAY STOPS WHERE THE THING ARRIVES ANEW (F8-16a; the step 1 plan's §3.124 item 4). The
/// directory gave the thing to another shard since, and now it gives it to this one again at `fence`, so the older body
/// holds nothing from the landing on. It waits for its promote as a copy does on a shard that held nothing, so both
/// take the same steps at the same tick. (Before, the older body went on by itself until the promote.) A paused body
/// stops in the same way, so its realm's resume cannot make it the owner before the promote.
///
/// ★ Its slot opens here (rule 18): the word of the slot came while the older body lived here and opened nothing, or it comes
/// next. The inputs from now on turn the body that landed.
///
/// **Example.** The galaxy's computer is cut off with a player, and the orchestrator gives the player back to System 7.
/// Later the player flies into the galaxy again. From the landing on the galaxy moves no second figure of the player.
fn waits_for_its_promote(dot: &mut Dot, transfer: TransferId, fence: Fence, at_tick: TickId) {
    dot.input_active = true;
    dot.authority = dot
        .authority
        .apply(AuthorityCmd::Freeze { transfer })
        .and_then(|frozen| {
            frozen.apply(AuthorityCmd::Demote {
                new_owner_fence: fence,
                at_tick,
            })
        })
        .expect("a copy that holds the thing freezes, and a landing's fence is newer than its own");
}

/// Whether a dot is the ADOPTED dest dot for `entity`: authority-held (`granted`), not departing.
/// Monomorphic predicate.
///
/// 1d.3 dropped a former `simulates()`-style term, and 1d.5b.3b made that DROP load-bearing: the
/// adopt dot stays `Ghost` (NOT simulating) from adopt all the way until the saga `Promote` flips it
/// in `on_saga_promote` (`apply_crossing` only STORES the pose now — it no longer promotes), so a
/// `!simulates()`-style guard would NEVER match the adopt dot and the crossing could never land. With
/// the term dropped, both the pre-promote Ghost AND a post-promote `Owned` redelivery match; the
/// journal returns `AlreadyApplied` on the redelivery, so it re-acks WITHOUT re-applying (a guard that
/// missed it would fall to `land_occupant`'s `None` arm and wait in `PendingCrossings` with no adopt to come).
/// Sound because AUTHORITY-UNIQUE guarantees at most one granted non-departing dot per entity here,
/// AND the saga addresses the crossing envelope (`InterShardFlow::Transfer`) to the DEST node only,
/// so a widened predicate can never misland on the SOURCE's render-ready dot.
///
/// ⚠️ INTENTIONALLY identical-bodied to [`foreign_takeover_target`] AND [`flush_target`] — the
/// `twin-D1` triplet, DO NOT merge them (the tag is local DRY-legibility bookkeeping, NOT the
/// unrelated DEFERRED `D-1`). The NAMES are the documentation of intent: this finds the DEST dot to
/// APPLY a crossing; `foreign_takeover_target` finds the source's holder to DEMOTE on a takeover;
/// `flush_target` finds the source's holder to SHIP its pose. They serve disjoint call sites on
/// different shards and never fire on the same dot, so the shared body is safe — but a "DRY" merge
/// would break each call site's legibility.
#[must_use]
pub(crate) fn crossing_target(dot: &Dot, entity: EntityId) -> bool {
    (dot.entity == entity) & dot.granted & !dot.departing
}

/// Apply one crossing to its adopted dot (the shared immediate + drained path). Fence rule 1: a
/// crossing below the dot's recorded authority fence is a stale leftover (counted, dropped, NOT
/// acked). Otherwise consult-before-effect via the 1d.0 journal (FirstApply ⇒ land the occupant's own
/// state from its bytes, then sanitize + store the pose; redelivery ⇒ re-ack only), then ack the step either way.
///
/// ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): a crossing with no row here
/// whose dot this shard already owns at the crossing's fence or a newer one, or holds at a newer fence, is late
/// ([`crate::authority::Authority::step_is_late`]). It is acknowledged only (`crossings_late`), with no new row: the
/// dot is never moved back to the crossing's pose, so the handler gives the same result with its row and without it.
/// Example: a player promoted in the galaxy; a copy of its crossing comes again after the galaxy's row left; the player
/// stays where it walked.
#[allow(clippy::too_many_arguments)]
fn apply_crossing(
    dot: &mut Dot,
    transfer: TransferId,
    step_id: u32,
    fence: Fence,
    (pose, went_on): (StampedPose, WentOn),
    restored: Restored,
    applied: &mut AppliedSteps,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    if fence.is_stale_against(dot.entity_fence) {
        stats.crossings_stale += 1;
        tracing::warn!(
            entity = %dot.entity,
            ?transfer,
            ?fence,
            entity_fence = ?dot.entity_fence,
            "crossing DROPPED as stale — below the dot's recorded authority fence"
        );
        return false;
    }
    // ★ F8-7 (ruling PH77; the step 1 plan's §3.107 item 3 (c)): whether the step lands on the copy now.
    let landed = if applied.is_applied(transfer, step_id) {
        // A redelivery: the journal holds the step, so it is acknowledged again below and applied no second time.
        false
    } else if dot.authority.step_is_late(fence) {
        stats.crossings_late += 1;
        false
    } else {
        let _ = applied.journal_step(transfer, step_id);
        // Never trust the network: sanitize to finite at this ingress before storing. The crossing
        // STORES the pose but the dot STAYS Ghost — the `Ghost→Owned` promote RELOCATED to
        // `on_saga_promote` (1d.5b.3b) so the demote-before-promote ordering is STRICT (the dest
        // becomes Owned only on the saga `Promote`, after the source has demoted). `on_saga_promote`
        // gates its flip on THIS journal entry (`STUB_CROSSING_STEP` applied) — pose-before-promote,
        // so the relocated promote still never emits a poseless origin-default frame.
        // ★ THE WHOLE ARRIVING POSE (2026-09-14): the position, the facing the crossing computed,
        // and the swept prior re-seeded at the arrival point — [`Dot::adopt_pose`] writes the three
        // together, because the look rebuilds the orientation from the angle pair every tick and a
        // pose written without its pair is a facing thrown away on the next input. The Ghost this
        // lands on was minted with a ZERO pair and its prior at the realm ORIGIN, so both matter:
        // without the pair a pilot who boards a hull looking one way faces the hull's default the
        // moment their first look arrives; without the prior the first membership scan sweeps a
        // realm-wide line from the destination's centre.
        // ★ THE THING'S OWN STATE FIRST (PH33; §3.31 item 4): all of it from the bytes the source shipped — the body, the
        // suit with its switch, and the switch key's parity, so a press made while the crossing flew is applied once. The
        // slot held no state until now; the pose's write below makes the thing an arrival.
        restored.land_on(dot);
        // ★ THE NUMBER OF THE INPUTS IS THE STATE'S (F8-16a, rule 18): where no slot is open, the copy's own number is of an
        // earlier stay, and the slot that comes next names the record's.
        dot.last_applied_seq = dot.last_applied_seq.filter(|_| dot.input_active);
        dot.adopt_motion(pose.sanitized(), went_on);
        // ★ THE LANDING RECORDS ITS FENCE ON THE DOT (S1.9 part 3; the step 1 plan's §3.48 item 5, as the build CORRECTS
        // it): the crossing's fence is the directory's fence after its commit (the check above holds it at or over the
        // dot's own). A fresh adopt recorded it at its grant already; a return that lands on the copy it left raises the
        // copy's own older fence to it. So a delete older than this crossing refuses the copy (`ghost::on_ghost_flow`),
        // and the dot renews and revokes its lease at the directory's fence after its promote.
        dot.entity_fence = fence;
        stats.crossings_applied += 1;
        true
    };
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::Accepted {
            transfer_id: transfer,
            step_id,
        }),
    );
    landed
}

/// Drain a crossing buffered before its dot adopted (1d.1): on the adopt grant-flip, apply the
/// stored pose and records to the now-granted dot. No buffered crossing for the entity ⇒ no-op (an adopt with
/// nothing pending — e.g. a crossing that arrived after adopt, or none at all).
#[allow(clippy::too_many_arguments)]
pub(crate) fn drain_pending_crossing(
    dots: &mut crate::stub::CopyBook,
    session: SessionId,
    entity: EntityId,
    applied: &mut AppliedSteps,
    pending: &mut PendingCrossings,
    config: &StubConfig,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let Some(crossing) = pending.take(entity) else {
        return;
    };
    let dot = dots.get_mut(&session).expect("the just-adopted dot");
    // A copy that its grant adopted just now is no tombstone (its grant changed its state), so the landing ends no
    // tombstone here.
    let landed = apply_crossing(
        dot,
        crossing.transfer,
        crossing.step_id,
        crossing.fence,
        (crossing.pose, crossing.went_on),
        crossing.restored,
        applied,
        config,
        stats,
        outbox,
    );
    if landed {
        dots.keep_record(session, crossing.came);
    }
}
