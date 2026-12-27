//! ★ THE EXTERIOR CROSSING ON THE SHARDS (the ruler switch, slice 2; owner-approved 2026-09-03 —
//! `docs/design/realm_crossing_plan_2026-09-02.md` §3.5–3.6).
//!
//! A hull is a realm its parent authors. When the parent's swept verdict hands the hull to another
//! realm, three things move on the shards, on the one transfer machinery:
//! - **the source FLUSHES** the hull's exterior — its authored placement as a stamped pose, in the
//!   frame SL1 dictates (verbatim in its own frame going UP, subtracted into the child's frame going
//!   DOWN), plus the blob the pose cannot carry — and freezes the hull's drive so the pose it shipped
//!   stays the truth until the hand-over commits;
//! - **the destination ADOPTS** the exterior: it places the arriving pose (its parent's number as
//!   given, or its child's number added through its own book), re-advances it to its own tick,
//!   takes the hull onto its roster without a rebuild, seeds the driven state, records the exterior
//!   lease at the crossing's fence, writes the berth row into its own store, and asks the directory
//!   for the hull's node so the up-lanes admit it from its first tick;
//! - **the source RELEASES** the hull at the demote: off its roster, out of its driven set, its
//!   exterior lease dropped, its berth row deleted.
//!
//! Nothing here names the hull's motion, drive or kind (SL4): a station or a rock with an exterior
//! key would take the identical path. The hull's own shard is never touched; what it must learn —
//! its new parent — is slice 3.
//!
//! Example: System 7 flushes the hull's pose in System 7's frame. The galaxy adds System 7's
//! placement, which it authored, at its own two-metre rung; the hull sits on the galaxy's roster
//! next tick; System 7 forgets it at the demote.

use super::authored::{AuthoredMotion, MovingChildren};
use super::realm_head::{ChildRealmNodes, ExteriorAuthority};
use super::{RealmRegions, StubConfig, StubStats};
use crate::io::{MsgClass, Store};
use crate::runtime::OutboundBox;
use bevy_ecs::prelude::Resource;
use std::collections::BTreeMap;
use vd_core::built::Berth;
use vd_core::geometry::ParentCentre;
use vd_core::glam::DVec3;
use vd_core::ids::UniverseTick;
use vd_core::pose::{LatticePos, RealmId, StampedPose};
use vd_core::{EntityId, Fence, TransferId};
use vd_wire::intershard::{ExteriorState, InterShardFlow, TransferAck};
use vd_wire::seams::directory::{DirectoryKey, DirectoryOp};

/// ★ THIS REALM'S OWN DURABLE STORE, at runtime (the ruler switch, slice 2). The shard bin opens the
/// realm's file at boot and reads its berths and its body; until now the handle was dropped after the
/// read, because nothing wrote at runtime. An adopted hull's berth row is the first runtime write:
/// without it a restart re-plants the hull under its OLD parent (`shard.rs` reads berths at boot).
/// `None` for a shard with no store, which is what every test rig and every seeded-only shard has.
#[derive(Resource, Default)]
pub struct RealmStore(pub Option<Box<dyn Store + Send + Sync>>);

impl std::fmt::Debug for RealmStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("RealmStore")
            .field(&self.0.is_some())
            .finish()
    }
}

/// ★ WHAT THIS LIFE KNOWS OF ITS CHILDREN'S BERTH ROWS (F8-13, after the two reviews of its code; the step 1 plan's
/// §3.114 item 9 (a) and (h)): one entry for each child that is here and that this life adopted, or whose row it wrote
/// again. The store shows a write only when its batch is on the disk ([`Store::get`]), so this realm reads its own word
/// here, and the store only for a child that an earlier life left ([`berth_of`]). It holds the same with no store.
/// Default empty.
///
/// **Example.** System 7 restarts with a parked ship whose row says fence 6. The directory gives it the ship at fence 9,
/// and it writes the row. An old answer with no record and an old answer that names the galaxy at fence 8 come in the
/// same tick: System 7 compares the last one with the 9 that it wrote and keeps the ship. With the 6 that its file still
/// shows, it would release the ship.
///
/// Cost: one entry in RAM for each child that was adopted or re-stamped in this life; no walk reads it (SL9). Crash: it
/// is gone with the process, and a new life's file shows each row that reached the disk.
#[derive(Debug, Default)]
pub struct BerthsWritten(BTreeMap<RealmId, OwnBerth>);

/// ★ One child's berth row in this life. The row stands in a box, so an owed one costs 16 bytes and not a whole row.
#[derive(Clone, Debug, PartialEq)]
enum OwnBerth {
    /// The child came in at this fence, and its row is not written yet. The end of its arrival's catch-up writes it
    /// ([`put_berth`]), or its next lease where the adoption's lease was lost before that ([`settle_berth_at_head`]).
    /// A row that the file still shows for the child is an older stay's.
    Owed(Fence),
    /// This life's own last write of the row.
    Written(Box<Berth>),
}

impl OwnBerth {
    /// The fence at which this realm held the child last.
    fn fence(&self) -> Fence {
        match self {
            OwnBerth::Owed(fence) => *fence,
            OwnBerth::Written(berth) => berth.fence,
        }
    }
}

impl BerthsWritten {
    /// ★ Whether `child` stands here since an adoption or a lease at `fence` or a newer one. It reads the same as the
    /// child's lease, and it stays when a head with no record took that lease (the state guard,
    /// [`ExteriorAuthority::holds_at_or_past`]).
    pub(crate) fn held_at_or_past(&self, child: RealmId, fence: Fence) -> bool {
        self.0.get(&child).is_some_and(|own| own.fence() >= fence)
    }
}

/// The fence at which a berth row and a lease are compared: a hull built in place keeps its row at fence 0 at its first
/// lease, fence 1, and both read as 1.
fn raised(fence: Fence) -> Fence {
    fence.max(Fence::GENESIS.next())
}

/// ★ THE CHECK OF THE HARNESS (the step 1 plan's §3.114 part (d)): whether each child that this life adopted or whose row
/// it wrote, and whose lease this realm holds, has its row written at that lease's fence. A child with no lease here is
/// not checked (a head with no record took the lease, or the child is paused; the row keeps the fence at which this realm
/// held the child last). It reads the same in a shard with no store. It walks this life's rows, so the game never calls
/// it.
#[must_use]
pub fn rows_follow_leases(exterior: &ExteriorAuthority) -> bool {
    let ExteriorAuthority(leases, _, written) = exterior;
    written.0.iter().all(|(child, own)| {
        leases.get(child).is_none_or(|lease| {
            matches!(own, OwnBerth::Written(berth) if raised(berth.fence) == raised(*lease))
        })
    })
}

/// The destination's mutable half of an adoption, bundled so the dispatch stays legible. The berth row is written after
/// the arrival's catch-up ([`put_berth`], S1.9 part 1), not here.
pub(crate) struct AdoptSide<'a> {
    pub driven: &'a mut MovingChildren,
    pub exterior: &'a mut ExteriorAuthority,
    pub owed: &'a mut super::lineage::LineageOwed,
    /// ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (b)): whether this realm is paused. A child adopted then
    /// joins the pause: its lease goes into the paused set at the adoption's fence, and its own head answers after the
    /// resume.
    pub paused: bool,
}

/// ★ THE BERTH ROW OF AN ADOPTED HULL (the ruler switch, slice 2; S1.9 part 1, the step 1 plan's §3.29 item 4), durable
/// in this realm's own store, so a restart re-plants the hull under this realm as it stands at the end of its arrival's
/// catch-up: its offset, its facing (★ its attitude when its home changed, 2026-09-27: a restart re-plants the hull as it
/// was adopted, never in this realm's own axes), its bound and look, its fence. ★ F8-13 (§3.114 item 9 (i)): the write is
/// STAGED, and the caller commits once for all the rows of its pass ([`commit_staged_berths`]). A child that does not
/// stand here (no motion or no region) gets no row; a shard with no store keeps the row in this life's book alone.
/// Returns whether the row was written.
pub(crate) fn put_berth(
    child: RealmId,
    fence: Fence,
    own_realm: RealmId,
    (driven, regions): (&MovingChildren, &RealmRegions),
    store: &mut RealmStore,
    written: &mut BerthsWritten,
    staged: &mut bool,
) -> bool {
    let stands = driven
        .motion_of(child)
        .zip(regions.direct_child(own_realm, child));
    let Some((motion, region)) = stands else {
        return false;
    };
    let berth = Berth {
        child,
        offset_m: motion.place().delta_m(LatticePos::ORIGIN, motion.tier()),
        facing: motion.orient(),
        bound: region.shape,
        look: region.look.unwrap_or(region.shape),
        fence,
    };
    stage_berth(store, written, berth, staged);
    true
}

/// Stage the berth row `berth` into the store, if there is one, and keep it as this life's last write of the row.
fn stage_berth(
    store: &mut RealmStore,
    written: &mut BerthsWritten,
    berth: Berth,
    staged: &mut bool,
) {
    if let Some(store) = store.0.as_mut() {
        store.put(
            &super::built_store::berth_key(berth.child),
            &crate::io::bytes(super::built_store::encode_berth(&berth)),
        );
    }
    written
        .0
        .insert(berth.child, OwnBerth::Written(Box::new(berth)));
    *staged = true;
}

/// What this realm knows of `child`'s berth row: this life's own word, else the row in the store. The store is read only
/// for a child that this life neither adopted nor wrote, so the row is an earlier life's, on the disk before this life
/// opened the store. `None` with no word, and no store, no row or a row that does not decode.
fn berth_of(store: &RealmStore, written: &BerthsWritten, child: RealmId) -> Option<OwnBerth> {
    written.0.get(&child).cloned().or_else(|| {
        let store = store.0.as_ref()?;
        let row = store.get(&super::built_store::berth_key(child))?;
        super::built_store::decode_berth(&row)
            .ok()
            .map(|berth| OwnBerth::Written(Box::new(berth)))
    })
}

/// The per-child tables a parent keeps beside its roster — the area-of-interest rows, the interest
/// byte latch, the in-band verdict and the child's luma. Every one is keyed by the child, so a release
/// must drop the child's rows from each, or the old parent keeps a stale record of a hull it no longer
/// authors (a stale row is small, and wrong).
pub(crate) struct ChildTables<'a> {
    pub aoi: &'a mut super::aoi::AoiMembership,
    pub interest_latch: &'a mut super::relay::InterestEmitLatch,
    pub in_band: &'a mut super::relay::InBandVerdict,
    pub luma: &'a mut super::window::ChildLuma,
}

/// The source's mutable half of a release, bundled likewise.
pub(crate) struct ReleaseSide<'a> {
    pub regions: &'a mut RealmRegions,
    pub driven: &'a mut MovingChildren,
    pub exterior: &'a mut ExteriorAuthority,
    pub child_nodes: &'a mut ChildRealmNodes,
    pub child_liveness: &'a mut super::aoi::ChildLiveness,
    pub relay_held: &'a mut super::relay::RelayHeld,
    pub store: &'a mut RealmStore,
    /// ★ Set when a berth row was staged: the drain's caller commits the staged rows once after its loop
    /// ([`commit_staged_berths`]; F1b, the step 1 plan's §3.43 (c), and F8-13, §3.114 item 9 (i)).
    pub staged: &'a mut bool,
    pub tables: ChildTables<'a>,
    pub owed: &'a mut super::lineage::LineageOwed,
}

/// THE SOURCE FLUSHES a driven child's exterior — the reply to a `FlushSource` whose subject is a
/// `Ship` key. Refused and counted when this realm does not hold that exterior (a stale saga, or a
/// request for a hull that is not mine) or cannot place the destination. ★ It runs with the occupants'
/// flushes after this tick's steps, and never for a child that waits for its ground
/// (`saga_arms::ship_due_flushes`; F8-15d, rule W): the pose it stamps with the tick of now speaks at it.
///
/// ★ `holds` says whether the flush is the one of the crossing in flight here (slice 2's part 2d; the step 1 plan's §3.68
/// item 12). Only that flush holds the child. The place of any other flush goes out, and the flush is counted
/// (`flushes_late`); before this rule such a flush took the engine away, and nothing gave it back while the hull stayed.
/// Example: a hull flew from the galaxy into System 7 and back; a late copy of the galaxy's flush comes, and the pilot's
/// next push still moves the hull.
#[allow(clippy::too_many_arguments)]
pub(crate) fn flush_exterior(
    transfer: TransferId,
    step_id: u32,
    entity: EntityId,
    to_realm: RealmId,
    holds: bool,
    config: &StubConfig,
    regions: &RealmRegions,
    placements: &vd_core::placement::PlacementLedger,
    tick: UniverseTick,
    driven: &mut MovingChildren,
    exterior: &ExteriorAuthority,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let child = RealmId::Ship(entity);
    let held = exterior.0.contains_key(&child);
    let region = regions.direct_child(config.realm, child).copied();
    let Some((region, state)) = region.filter(|_| held).zip(driven.motion_of(child)) else {
        stats.exterior_flush_unheld += 1;
        tracing::warn!(
            %child,
            own = %config.realm,
            held,
            "FlushSource for an exterior this realm does not author — no pose to ship",
        );
        return;
    };
    let own_frame = regions.own_frame(config.realm);
    let pose = super::containment::exterior_pose(&state, own_frame, tick);
    // ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): THE FLUSH ASKS THE SCAN'S OWN QUESTION AGAIN. The
    // scan decided the crossing on the hull's LED point (the early start, M-D: its place led by its own velocity over a
    // request's life), so the flush asks the same two questions — has it left this realm, has it reached the destination
    // — on the same led point, now. A crossing that is not true any more is answered at once: the orchestrator cancels
    // the hand-over, and the hull keeps its drive. Example: a pilot turns back 30 m short of the galaxy's edge; at the
    // flush the led point is inside System 7 again, so the hull's drive stays and no hand-over stays open.
    let lead_s = f64::from(config.request_ttl_ticks) * config.tick_dt_s;
    let led = super::containment::led_pose(&pose, lead_s);
    let stale_before = stats.flush_stale_exit + stats.flush_stale_entry;
    let asked = super::conversion::flush_motion_for_dest(
        led,
        state.spin_radps(),
        to_realm,
        config,
        regions,
        placements,
        tick,
        stats,
        true,
    );
    if stats.flush_stale_exit + stats.flush_stale_entry > stale_before {
        super::saga_arms::answer_not_true(transfer, step_id, config, stats, outbox);
        return;
    }
    // The pose that ships is the hull's own place, by the one conversion every flush takes, with no second
    // re-validation: the led point answered both questions above.
    let Some((pose, spin)) = asked.and_then(|_| {
        super::conversion::flush_motion_for_dest(
            pose,
            state.spin_radps(),
            to_realm,
            config,
            regions,
            placements,
            tick,
            stats,
            false,
        )
    }) else {
        stats.exterior_flush_unplaceable += 1;
        return;
    };
    // FROZEN: the drive is no longer applied, so the pose shipped stays the truth the destination
    // re-advances from — both sides coast at the same velocity until the hand-over commits, and a
    // thrust the pilot pushes in those ticks is lost rather than doubled. ★ Only for the crossing in flight here.
    if holds {
        driven.hold(child);
    } else {
        stats.flushes_late += 1;
    }
    let mut row = region;
    row.center = ParentCentre::ORIGIN; // the child's placement in MY frame is not the destination's to read
    row.parent = None;
    let blob = ExteriorState { region: row, spin };
    stats.exterior_flushed += 1;
    tracing::info!(
        %child,
        to = ?to_realm,
        own = %config.realm,
        pose_frame = ?pose.frame,
        at_tick = pose.universe_tick.0,
        holds,
        "EXTERIOR FLUSHED: the hull's authored placement leaves for its new parent; its drive freezes where this is the \
         crossing in flight here",
    );
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::SourceFlushed {
            transfer_id: transfer,
            step_id,
            pose,
            drained_seq: 0,
            state: blob.encode(),
        }),
    );
}

/// ★ THE SPIN A HULL'S EXTERIOR SHIPS (the star system's physics, design §3.7), stated for the shipped pose's frame, for
/// the receiver to place with the pose (`place_arriving_motion`). The hull's row of the table of kinds reads it
/// (`stub::kinds::spin_of`, PH33); a kind that states no spin reads nought there. An unreadable blob reads nought here and
/// is refused by [`adopt_exterior`].
pub(crate) fn shipped_spin(state: &[u8]) -> DVec3 {
    ExteriorState::decode(state).map_or(DVec3::ZERO, |blob| blob.spin)
}

/// THE DESTINATION ADOPTS an exterior that arrived on a `StubCrossing` envelope — `pose` and `spin`
/// already placed in THIS realm's frame by `place_arriving_motion`. Idempotent on the applied-steps journal,
/// so a re-emitted envelope adopts once and acks every time. Refused and counted when the blob does
/// not decode or the destination named is not this realm: an exterior lands only in the realm that
/// will author it. The effect is [`adopt_child`]; this wrapper keeps the envelope's journal and ack. ★ CORRECTED by F7-1
/// (ruling PH60; the step 1 plan's §3.90 item 3, D-PHYS-1 (ff)): THE ENVELOPE JOURNALS ITS ADOPT, NOT ITS ARRIVAL — the
/// step is journaled only after [`adopt_child`] adopted the hull. A refused envelope journals nothing and is not
/// acknowledged, so each later copy is read again and refused again (each refusal counted). Before, the journal came
/// before the read (registered in §3.37): the next copy of a refused envelope found the row and was acknowledged, with
/// no hull adopted. Example: a hull's crossing from System 7 into the galaxy carries bytes that the galaxy cannot read;
/// the galaxy refuses each copy and answers the promote "no copy", so the hull goes back to System 7, which can read
/// them.
///
/// ★ AN ENVELOPE WITH NO ROW AND NO STATE GUARD WAITS FOR ITS HEAD (slice 2's part 2d; ruling PH49; the step 1 plan's
/// §3.65 item 2): it goes into the book of waiting steps (`stub::placing`) under the hull's key, with no row and no
/// acknowledgement, and the head that the orchestrator sends right after it decides it. The head that names this shard
/// at the envelope's fence brings it back here with `waits.decided` set, and it lands. Example: a copy of a hull's
/// envelope into System 7 at fence 7 comes after the hull left for the galaxy at fence 9; the hull's head names the
/// galaxy, so System 7 never adopts the copy.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adopt_exterior(
    arrival: &super::kinds::Arrival<'_>,
    config: &StubConfig,
    regions: &mut RealmRegions,
    side: AdoptSide<'_>,
    applied: &mut super::AppliedSteps,
    waits: super::placing::WaitSide<'_>,
    tick: UniverseTick,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) {
    let super::kinds::Arrival {
        transfer,
        step_id,
        fence,
        entity,
        to_realm,
        pose,
        spin,
        state,
        late_m,
    } = *arrival;
    if applied.is_applied(transfer, step_id) {
        // A redelivery: the journal holds the step, so it is acknowledged again below and adopted no second time.
    } else if side
        .exterior
        .holds_or_paused_at_or_past(side.driven, RealmId::Ship(entity), fence)
    {
        // ★ D1, THE STATE GUARD (slice 2; ruling PH48; the step 1 plan's §3.59 item 3 and §3.61): an envelope with no row
        // here whose hull this realm holds as its child at the envelope's fence or a newer one is late. It is
        // acknowledged only, with no new row, and the hull is never moved back. Example: the galaxy adopted the hull at
        // fence 7; a copy of that envelope comes after the galaxy's row left; the hull flies on where it is. ★ F8-3 (the
        // step 1 plan's §3.92 item 8): a hull that this realm holds paused at such a fence is held the same way.
        stats.exterior_envelopes_late += 1;
    } else if !waits.decided {
        waits.book.park(
            DirectoryKey::Ship(entity),
            super::placing::PlacingStep::Arrival(super::placing::HeldArrival {
                transfer,
                step_id,
                fence,
                entity,
                to_realm,
                pose,
                spin,
                state: state.to_vec(),
                late_m,
            }),
            waits.now,
            stats,
        );
        return;
    } else {
        let adopted = adopt_child(
            fence,
            entity,
            Arrived {
                to_realm,
                pose,
                spin,
                state,
            },
            config,
            regions,
            side,
            tick,
            stats,
            outbox,
        );
        if !adopted {
            return;
        }
        // ★ F7-1, (ff): the journal holds the step only once the hull is adopted.
        let _ = applied.journal_step(transfer, step_id);
    }
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::TransferAck(TransferAck::Accepted {
            transfer_id: transfer,
            step_id,
        }),
    );
}

/// An exterior's arrival at its new parent: the realm it names, its pose and spin already placed in that realm's frame,
/// and its bytes.
#[derive(Clone, Copy)]
pub(crate) struct Arrived<'a> {
    pub to_realm: RealmId,
    pub pose: StampedPose,
    pub spin: DVec3,
    pub state: &'a [u8],
}

/// ★ A HULL LANDS AS THIS REALM'S CHILD (F1; the step 1 plan's §3.37 item 3): the effect of an exterior's adoption, shared
/// by the crossing's envelope ([`adopt_exterior`], which journals and acks) and the re-home
/// (`stub::kinds::re_home_child`, whose caller journals and acks). The hull goes onto the roster and into the moving
/// children's book at its arrival's place, its lease at `fence`, its lineage owed; the law steps it over the gap. Returns
/// whether the hull is adopted: an unreadable blob, or a destination that is not this realm, refuses it, counted
/// (`exterior_arrival_refused`).
///
/// **Example.** The galaxy's shard dies after a hull's commit. The orchestrator re-homes the hull to System 7 with its
/// exterior bytes, and System 7 adopts it here at the flushed place, at the re-home's fence.
#[allow(clippy::too_many_arguments)]
pub(crate) fn adopt_child(
    fence: Fence,
    entity: EntityId,
    arrived: Arrived<'_>,
    config: &StubConfig,
    regions: &mut RealmRegions,
    side: AdoptSide<'_>,
    tick: UniverseTick,
    stats: &mut StubStats,
    outbox: &mut OutboundBox,
) -> bool {
    let AdoptSide {
        driven,
        exterior,
        owed,
        paused,
    } = side;
    let Arrived {
        to_realm,
        pose,
        spin,
        state,
    } = arrived;
    let child = RealmId::Ship(entity);
    let blob = ExteriorState::decode(state);
    let (Some(blob), true) = (blob, to_realm == config.realm) else {
        stats.exterior_arrival_refused += 1;
        tracing::error!(
            %child,
            into = ?to_realm,
            own = %config.realm,
            decodes = ExteriorState::decode(state).is_some(),
            "refusing an exterior this realm cannot adopt — not its own realm, or an unreadable blob",
        );
        return false;
    };
    // ★ THE ARRIVAL AT ITS RECORD (S1.4; S1.9 part 1, ruling PH-Q6, the step 1 plan's §3.29 item 4): the motion the
    // source flushed, on the record's grids, which speaks at its tick. This realm steps it over the gap by its own law
    // right after the inbound (the placement module's pass of the arrivals, outside this fence), and only then writes
    // its centre, facing and berth row again, so the four agree bit for bit. Before S1.9 the record went on a straight
    // line with no pull. A motion already on the grid keeps its velocity, facing and spin exactly (a crossing never
    // changes a speed).
    let arrived = AuthoredMotion::new(pose.pos, pose.vel, pose.orient, spin, pose.frame.tier());
    let mut region = blob.region;
    region.realm = child;
    region.parent = Some(config.realm);
    region.center = ParentCentre::authored(arrived.place());
    regions.adopt_child(region);
    // The hull restates what it IS to its new parent (slice 3): it is adopted with no push and no facts.
    driven.adopt_arrival(child, arrived, pose.universe_tick, tick);
    // ★ F8-3: at a paused realm the lease waits in the paused set (no step until the child's own head answers).
    if paused {
        driven.pause_child(child, fence);
    } else {
        exterior.0.insert(child, fence);
    }
    // ★ F8-13 (§3.114 item 9 (h)): its berth row is owed from here, so no row of an older stay speaks for it.
    exterior.2.0.insert(child, OwnBerth::Owed(fence));
    // The hull must be TOLD it is mine now (slice 3): owed until its facts arrive.
    super::lineage::lineage_owed(child, owed);
    // ★ THE ATTITUDE IT STANDS IN (2026-09-27), held with this realm's berthed facings — the same fact the berth row
    // makes durable after the catch-up.
    regions.set_facing(child, arrived.orient());
    // WHO RUNS THE HULL: the directory says; the reply fills the up-lanes' admission map.
    outbox.push_flow(
        config.orchestrator,
        MsgClass::Saga,
        &InterShardFlow::Directory(DirectoryOp::HeadRead {
            key: DirectoryKey::Realm(child),
        }),
    );
    stats.exterior_adopted += 1;
    tracing::info!(
        %child,
        own = %config.realm,
        ?fence,
        at_tick = tick.0,
        record_tick = pose.universe_tick.0,
        pos_m = %vd_core::pose::describe(pose.pos, pose.frame),
        "EXTERIOR ADOPTED: this realm authors the hull's placement from now on",
    );
    true
}

/// THE SOURCE RELEASES an exterior at the demote: off the roster, out of the driven set, the lease
/// and the admission dropped, the berth row deleted. A hull already released is a no-op, so a
/// re-driven demote is harmless. ★ F8-13 (§3.114 item 9 (i)): the delete is STAGED, and the drain commits once for all
/// the hulls that leave in it ([`commit_staged_berths`]); before, each hull that left made its own commit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn release_exterior(
    entity: EntityId,
    config: &StubConfig,
    side: ReleaseSide<'_>,
    stats: &mut StubStats,
) {
    let ReleaseSide {
        regions,
        driven,
        exterior,
        child_nodes,
        child_liveness,
        relay_held,
        store,
        staged,
        tables,
        owed,
    } = side;
    let child = RealmId::Ship(entity);
    let was_mine = driven.release(child);
    regions.release_child(child);
    exterior.0.remove(&child);
    child_nodes.0.remove(&child);
    child_liveness.0.remove(&child);
    relay_held.0.remove(&child);
    // The per-child tables: the hull as a WATCHED realm and as an OBSERVER (the occupied-child proxy)
    // both leave the area-of-interest rows; its latch, its verdict, its luma and the lineage I owed it go.
    tables.aoi.0.retain(|(observer, watched), _| {
        (*watched != child) & (*observer != super::aoi::ObserverId::Child(child))
    });
    tables.interest_latch.0.remove(&child);
    tables.in_band.0.remove(&child);
    tables.luma.0.remove(&child);
    super::lineage::lineage_heard(child, owed);
    exterior.2.0.remove(&child);
    if let Some(store) = store.0.as_mut() {
        store.delete(&super::built_store::berth_key(child));
    }
    *staged = true;
    stats.exterior_released += u64::from(was_mine);
    tracing::info!(
        %child,
        own = %config.realm,
        was_mine,
        "EXTERIOR RELEASED: this realm no longer authors the hull's placement",
    );
}

/// ★ F1b — THE STALE COPY OF A HULL (the step 1 plan's §3.40, CORRECTED by §3.43; D-PHYS-1 (ii)). What a `Ship` head
/// does to this realm's own berth row of a DIRECT CHILD, after the lease's own rule (`realm_head::resolve_exterior_head`)
/// ran:
/// - the head names THIS shard and changes the lease that this realm holds for the child (`lease_before`: none, or one
///   at an older fence): the row's fence is written again when it differs after both are raised to `GENESIS.next()`
///   (the re-stamp), so the row holds the fence at which this realm last held the child. The write is STAGED;
///   `process_inbound` commits the drain's re-stamps once after its loop ([`commit_staged_berths`]), so many leases in
///   one drain cost one commit. ★ F8-13 (ruling PH83; the step 1 plan's §3.114 part (d); D-PHYS-1 (iiiiiii)): before it
///   a head that RAISED a held lease wrote nothing, so the row could stay lower than the lease. ★ F8-13 (item 9 (h)):
///   where the row is still owed (the child came in in this life, and its lease was lost before its row was written),
///   the whole row is written here, as the child stands;
/// - the head names ANOTHER node, this realm did not hold the child's lease before the head, it holds its own realm
///   head (`realm_held`), no transfer locks the head, and the head's fence is past the larger of the row's fence and
///   `GENESIS.next()` (the fence of a first lease while no revoke happened): the child crossed away after this realm's
///   row was written, so the copy that a restart re-planted is stale, and this realm releases it whole, as at a demote.
///   ★ F8-13 (item 9 (h)): for a child that came in in this life the fence is the one at which this realm held it last.
///   ★ F7-3 (ruling PH65; the step 1 plan's §3.95): a key that comes back after a revoke starts past the directory's
///   water, so a row of the key's earlier life reads as older ((jj) cured). After a revoke a first lease is past
///   `GENESIS.next()`, so the floor no longer covers a row at fence 0 in the tick between a first lease and its
///   re-stamp (D-PHYS-1, §3.95 item 5 (b), registered; F7-8 cures it).
///
/// Anything else changes nothing (today's rule). The memory checks run before the one row read, so a realm reads its
/// store only at a head that gives it a new lease, or that names another node for a child whose lease it does not
/// hold. Monomorphic: every branch here (HR5).
///
/// Example: System 7 comes back from its file with the hull that flew on to the galaxy. The head says "the galaxy at
/// fence 10", the row says fence 9, and System 7 holds its own realm head: System 7 releases its copy and deletes the
/// row. A head that names a dead static node at the row's own fence 9 releases nothing.
#[allow(clippy::too_many_arguments)]
pub(crate) fn settle_berth_at_head(
    entity: EntityId,
    record: Option<&vd_wire::seams::directory::OwnerRecord>,
    lease_before: Option<Fence>,
    realm_held: bool,
    self_node: vd_core::NodeId,
    config: &StubConfig,
    side: ReleaseSide<'_>,
    stats: &mut StubStats,
) {
    let child = RealmId::Ship(entity);
    let mine = side.regions.parent_of(child) == Some(config.realm);
    let Some(record) = record.filter(|_| mine) else {
        return;
    };
    if record.authority == vd_wire::seams::directory::AuthorityRef::Shard(self_node) {
        // Only the reply that CHANGES the lease re-stamps: a second reply for a lease already held reads nothing, so a
        // staged write that the store does not show yet is never written twice. The lease's own rule never lowers a
        // held lease, so the row takes the lease's fence and not the head's.
        let lease = side.exterior.0.get(&child).copied();
        if let Some(fence) = lease.filter(|_| lease != lease_before) {
            restamp_berth(child, fence, config.realm, side, stats);
        }
        return;
    }
    // The memory checks first: a held lease keeps today's rule (a late head drops only the lease), a realm that does
    // not hold its own head decides nothing (the boot before the reaper), and a locked head is a crossing in flight.
    // ★ F7-4 (the step 1 plan's §3.96 item 8): a head of another node at a newer fence than a held lease, with no
    // crossing of the hull in flight here, released the hull before this rule (`stub::stale`); so a held lease here
    // meets only a late head (a fence that is not newer) or a crossing in flight.
    if lease_before.is_some() | !realm_held | record.in_transfer.is_some() {
        return;
    }
    let row = berth_of(side.store, &side.exterior.2, child).map(|own| own.fence());
    if row.is_some_and(|row| record.fence > raised(row)) {
        stats.exterior_stale_released += 1;
        tracing::warn!(
            %child,
            own = %config.realm,
            holder = ?record.authority,
            head_fence = ?record.fence,
            row_fence = ?row,
            "STALE HULL RELEASED: the directory names another node past this realm's own berth row",
        );
        release_exterior(entity, config, side, stats);
    }
}

/// ★ F1b's RE-STAMP: stage `fence` into this realm's berth row for `child` when the row exists and its fence differs
/// from `fence` after both are raised to `GENESIS.next()` (a hull built in place keeps its row at fence 0 at its first
/// lease, fence 1: the release's test reads both as 1, so that write would change no decision). The other fields stay
/// bit for bit. ★ F8-13 (§3.114 item 9 (h)): a row that the child's adoption still owes is written whole, as the child
/// stands ([`put_berth`]); a child that this life did not adopt and that has no row gets none. The write is staged;
/// [`commit_staged_berths`] commits it once after the drain (§3.43 (c)). ★ The row is this life's own last write where
/// there is one ([`BerthsWritten`]): three heads of a ship in one drain (the lease lost, given at fence 6 and raised to
/// 9) end with the row at 9, although the store shows none of the writes yet.
fn restamp_berth(
    child: RealmId,
    fence: Fence,
    own_realm: RealmId,
    side: ReleaseSide<'_>,
    stats: &mut StubStats,
) {
    let (store, written) = (side.store, &mut side.exterior.2);
    let wrote = match berth_of(store, written, child) {
        Some(OwnBerth::Written(berth)) if raised(berth.fence) != raised(fence) => {
            stage_berth(store, written, Berth { fence, ..*berth }, side.staged);
            true
        }
        Some(OwnBerth::Owed(_)) => put_berth(
            child,
            fence,
            own_realm,
            (side.driven, side.regions),
            store,
            written,
            side.staged,
        ),
        _ => false,
    };
    stats.berth_restamped += u64::from(wrote);
}

/// ★ F1b's ONE COMMIT (the step 1 plan's §3.43 (c)): `process_inbound` calls this once after its loop, so the drain's
/// re-stamps reach the store in one batch. The production store's `commit` waits for the batch before it, so a commit
/// at each re-stamp made K leases in one drain wait for about K − 1 disk syncs. A drain with no re-stamp (`staged`
/// false) adds no commit, so it never waits on the disk here. ★ F8-13 (§3.114 item 9 (i)): so do the rows of the hulls
/// that leave in one drain, and the rows of the hulls that came in in one tick (the step that lands the arrivals calls
/// this once after its loop).
///
/// Example: a star system restarts on a new node with 300 hulls that crossed in, and the 300 leases come in one drain:
/// it stages 300 rows and commits once.
pub(crate) fn commit_staged_berths(store: &mut RealmStore, staged: bool) {
    // One test, two outcomes that both occur. With no store a staged row stands in this life's book alone.
    if let Some(store) = store.0.as_mut().filter(|_| staged) {
        store.commit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::entity_kind::EntityKind;

    /// ★ G-ROW-CHECK (F8-13, ADDED after the second review of its code; the step 1 plan's §3.114 item 9 (k), written before
    /// its run): the harness's check of the berth rows sees each fault that it is there for, and nothing else. A child's
    /// lease at fence 9 beside:
    /// - a row at fence 9: right; a row at fence 6: a fault; a row that is still owed: a fault; no word of this life
    ///   (the child stood here when the realm booted): right.
    ///
    /// A child with no lease is right in each of these cases. A lease at fence 1 beside a row at fence 0 is right (a hull
    /// built in place). Predicted: PASSES; its control (a check that compares the owed row's own fence) FAILS at the owed
    /// row.
    ///
    /// **Example.** System 7 holds a parked ship at fence 9, and System 7's own row of it says fence 6. The harness stops
    /// the scenario at that tick.
    #[test]
    fn g_row_check_the_harness_sees_a_row_that_is_behind_its_lease_or_missing() {
        let child = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
        let row = |fence: u64| {
            OwnBerth::Written(Box::new(Berth {
                child,
                offset_m: DVec3::ZERO,
                facing: vd_core::glam::DQuat::IDENTITY,
                bound: vd_core::geometry::Boundary::Shell { r: 20.0 },
                look: vd_core::geometry::Boundary::Shell { r: 20.0 },
                fence: Fence(fence),
            }))
        };
        let check = |own: Option<OwnBerth>, lease: Option<u64>| {
            let mut exterior = ExteriorAuthority::default();
            exterior.0.extend(lease.map(|fence| (child, Fence(fence))));
            exterior.2.0.extend(own.map(|own| (child, own)));
            rows_follow_leases(&exterior)
        };
        let cases = [
            Some(row(9)),
            Some(row(6)),
            Some(OwnBerth::Owed(Fence(9))),
            None,
        ];
        assert_eq!(
            cases.map(|own| [check(own.clone(), Some(9)), check(own, None)]),
            [[true, true], [false, true], [false, true], [true, true]],
            "(with a lease at fence 9, with no lease) beside a row at 9, a row at 6, an owed row, no word"
        );
        assert!(
            check(Some(row(0)), Some(1)),
            "a hull built in place keeps its row at fence 0 at its first lease"
        );
    }

    /// A child that does not stand here gets no row (F8-13; the step 1 plan's §3.114 item 9 (h)): [`put_berth`] writes
    /// nothing for a hull with no motion here, and says so.
    #[test]
    fn a_child_that_does_not_stand_here_gets_no_berth_row() {
        let child = RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 1, 0));
        let (mut store, mut written) = (RealmStore::default(), BerthsWritten::default());
        let mut staged = false;
        let wrote = put_berth(
            child,
            Fence(9),
            RealmId::System(7),
            (&MovingChildren::default(), &RealmRegions::new(Vec::new())),
            &mut store,
            &mut written,
            &mut staged,
        );
        assert_eq!((wrote, staged, written.0.len()), (false, false, 0));
    }
}
