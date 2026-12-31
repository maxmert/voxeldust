//! THE WORLD BUILD AND THE INBOUND DISPATCH: where every lane in this module tree is installed,
//! and where every delivered message is handed to one.
//!
//! Owns: the one registration a shard binary calls, the schedule order the systems run in, and the
//! per-tick drain that routes each inbound message to its arm.
//!
//! Does NOT own: any per-kind fork. Registration is NEVER gated on a node kind — a shard type is a
//! capability config, so the same systems are installed everywhere and the `ShardProfile` decides
//! what they do, not which of them exist (HR3, HR4).

use super::{
    AppliedSteps, ChildLiveness, ChildLuma, ChildRealmNodes, CoHostedAuthority,
    ContainmentProgress, CrossingProgress, Dots, EntityMint, FrameCounter, GatewayMsgCtx,
    GhostColliderRegistration, HandoffHolds, HoldRole, InBandVerdict, InputLog, InterestEmitLatch,
    InterestHeld, OpenWindows, OwnedTransients, ParentRealmNode, PendingCrossings, PendingFlushes,
    PendingInputSlots, Placements, RealmAuthority, RealmConfirmedAt, RealmRegions, RelayHeld,
    RelayShip, RequestInFlight, StubConfig, StubStats, WasOccupied, announce_presence,
    author_placements, close_silent_windows, emit_frames, emit_realm_frames, emit_transient_batch,
    emit_window_rosters, evaluate_realm_aoi, evaluate_realm_boundaries, feed_source_ghosts,
    is_retained_ghost, on_directory_reply, on_gateway_msg, on_ghost_flow, placement_window_ticks,
    prune_holds, push_entity_removed, readvance_dots, redrive_pending_adoptions,
    redrive_stranded_crossings, request_pending_grants, retain_child_live, self_fence_lapsed_realm,
};
use crate::io::{Inbound, MsgClass};
use crate::runtime::{ClockSample, InboundBox, LeaseClock, NodeIdentity, OutboundBox};
use bevy_ecs::prelude::{IntoScheduleConfigs, Res, ResMut, Schedule, World};
use bevy_ecs::schedule::ScheduleConfigs;
use bevy_ecs::system::ScheduleSystem;
use vd_core::placement::PlacementLedger;
use vd_wire::intershard::InterShardFlow;

/// ★ WHAT A REALM SAYS OF ITSELF IN A TICK, IN ITS ORDER (F8-17b, rule (o); ruling PH83; the step 1 plan's §3.128). The windows that went silent close; the realm
/// judges who has whom in range, and says the lists; then it says where each one is, and then who stands still, what each one says of itself, and the ends of the
/// openings. So the place of the lookers, their list, the level, the still rows and the end of an opening are all of one tick.
///
/// One function, so that a test that runs a realm's words alone runs them in the game's own order.
///
/// **Example.** A pilot's hull comes into the range of a second pilot in this tick. The list of this tick names the hull, and the level of this tick has it. Before,
/// the level went out first, by what the realm had judged one tick before.
pub(crate) fn a_realm_speaks() -> ScheduleConfigs<ScheduleSystem> {
    (
        close_silent_windows,
        evaluate_realm_aoi,
        emit_realm_frames,
        emit_window_rosters,
    )
        .chain()
}

/// Install the stub-shard systems and resources onto a node's world + schedule.
/// Called EXPLICITLY by the shard bin (RLM Step 5a: for a `NodeKind::Shard(profile)`; was
/// `NodeKind::StubShard` pre-5a) — never by feature code, and NEVER gated on the node kind (the
/// carried `ShardProfile` is capability-inert at P1–P3, proven byte-identical by the 5a inertness gate).
///
/// ★ `life` is this life's draw (D10, ruling PH48; F8-4, ruling PH63; the step 1 plan's §3.60 item 2.1 and §3.93): the
/// start of the ids that this life mints — the ids of its adopts of loose batches and the ids of its players. An
/// argument, so no caller can leave it out: production draws it from the operating system's own random source at each
/// boot; a rig states it, and a rig that builds a shard again gives it a new number.
pub fn register_stub_shard(
    world: &mut World,
    schedule: &mut Schedule,
    config: StubConfig,
    life: crate::io::LifeDraw,
) {
    // Slice 3e — FAIL-LOUD boundary-tuning validation at boot (mirroring the tick-pair guard): a
    // zero dwell/pad/cell would silently disable anti-flap or divide the cell rebase. The registry is
    // EMPTY in prod (the trigger is inert), but the tuning is validated regardless so a misconfigured
    // deployment never boots a half-armed trigger.
    config
        .boundary
        .validate()
        .expect("StubConfig.boundary is a valid BoundaryTuning (n_entry/k_dwell/pad/cell > 0)");
    // RLM Step 2 (L3 co-hosting hygiene): the AoI loop (`aoi_decide`) builds exactly ONE `own_coord` per
    // shard from `config.realm`, so it names the PRIMARY realm's direct children — correct for
    // node-per-realm (`held_realms == {realm}`, the base; co-hosting is D-44 KEPT-unused). A co-hosting
    // shard's CO-HOSTED realms' children are simply not AoI-evaluated here (a per-held-realm coord loop is
    // owed if/when D-44 is revived) — an incompleteness, NOT a mis-key, so it is safe for dormant infra
    // and NOT a boot tripwire (an unconditional `held_realms.len() == 1` panic would break the dormant
    // co-hosting grant/affirm/re-home tests, which legitimately build multi-realm shards). The live-AoI
    // composer (RLM Step 5/6) builds node-per-realm shards, so the primary path is always complete.
    // RLM Step 2 (M-2 single-source): the AoI hysteresis BANDS are baked into each `RealmRegion.aoi` at
    // GENERATION from `UniverseConfig.interest` (occupant_v_max_mps + tick_dt_s), and the runtime horizon
    // reads `StubConfig.tick_dt_s` — so the two must agree on `tick_dt_s`. `register_stub_shard` sees only
    // `StubConfig` (never `UniverseConfig`), so the cross-check belongs at the COMPOSER boot where both
    // meet (the live-AoI shard wiring, RLM Step 5/6); `InterestConfig` already carries the inputs for it.
    // RLM 5f-4a: `UniverseConfig::walk_demand(occupant_v_max_mps, tick_dt_s)` now takes BOTH as RUNTIME
    // arguments (no hardcoded `AOI_TICK_DT_S` — which is 0.05 and would be WRONG at the dev cluster's 50 Hz =
    // 0.02), so the composer (5f-4b) passes the live cluster's `tick_dt_s`/`move_speed·time_multiplier` and
    // the two homes agree BY CONSTRUCTION; the `debug_assert!` cross-check lands with that composer wiring.
    // Capture the scalar params read AFTER the config move (`StubConfig` is no longer `Copy` — the
    // `held_realms` set is heap-backed).
    let mint_seed = config.mint_seed;
    let input_log_capacity = config.input_log_capacity;
    // VU AoI S2a-2b [MAJOR guard] — the parent-realm resolve keys the parent's `HeadRead` on the LOSSY
    // `RealmId` (`lowered()`), exactly like the directory. `RealmLevel::to_realm_id` collapses Galaxy →
    // System(1), so a shard whose PARENT lowers to the SAME `RealmId` as itself would drive its own
    // parent-Head reply through the PRIMARY-FOREIGN self-fence branch (a false self-fence of a healthy
    // shard). That universe is UNREPRESENTABLE in today's lowered-keyed directory (the two realms would
    // share a directory key), so this is a boot tripwire, not a runtime path — and it must migrate to
    // `path()`-keying together with the directory (see DEFERRED.md). `debug_assert` (dev/test only): the
    // release directory is already lowered-keyed, so a colliding universe cannot boot there either.
    debug_assert!(
        config.own_coord.parent().map(|p| p.lowered()) != Some(config.realm),
        "own parent aliases own RealmId under lowered() — the parent resolve would self-fence; \
         migrate parent-resolve + directory to path()-keying together (DEFERRED)",
    );
    // The placement ledger's window derives from the config BEFORE the config moves into the world.
    let placement_window = placement_window_ticks(&config);
    // ★ F8-16c (the step 1 plan's §3.126, rule C-5): the clock's follower gives it its beat, where the node has one.
    world.init_resource::<LeaseClock>();
    world.insert_resource(config);
    world.insert_resource(Placements(PlacementLedger::new(placement_window)));
    world.insert_resource(Dots::default());
    world.insert_resource(RealmAuthority::default());
    world.insert_resource(CoHostedAuthority::default());
    world.insert_resource(crate::stub::realm_head::ExteriorAuthority::default());
    world.insert_resource(RealmConfirmedAt::default());
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92): the realm's pause, empty in the steady state.
    world.insert_resource(crate::stub::pause::RealmPause::default());
    // ★ F8-4 (ruling PH63; the step 1 plan's §3.93): the players' ids of this life start at its draw.
    world.insert_resource(EntityMint::new(life, mint_seed));
    world.insert_resource(InputLog::new(input_log_capacity));
    world.insert_resource(FrameCounter::default());
    world.insert_resource(crate::stub::interest::InterestHeld::default());
    world.insert_resource(StubStats::default());
    world.insert_resource(AppliedSteps::default());
    world.insert_resource(PendingCrossings::default());
    // ★ Slice 2's part 2d: the steps that place a thing and wait for their head.
    world.insert_resource(crate::stub::placing::PlacingSteps::default());
    world.insert_resource(PendingInputSlots::default());
    world.insert_resource(GhostColliderRegistration::default());
    // ★ D10: the loose book of this life, with this life's adopt ids.
    world.insert_resource(OwnedTransients::for_life(life));
    // ★ S1.8: the law's small book of loose things (their rest clocks, the last pass's steps).
    world.insert_resource(crate::stub::loose::LooseLaw::default());
    // ★ PH52 (the step 1 plan's §3.83): the rows of the things at rest — the dwell's queue, the proof's count, the
    // pins.
    world.insert_resource(crate::stub::rest_rows::RestRows::default());
    // task #135 — the CONTAINMENT trigger state. `RealmRegions` defaults EMPTY, so
    // `evaluate_realm_boundaries` early-returns in prod (inert through C-3; seed boot-population is
    // C-5/C-6); tests populate it via `RealmRegions::new`.
    world.insert_resource(CrossingProgress::default());
    world.insert_resource(ContainmentProgress::default());
    world.insert_resource(RequestInFlight::default());
    world.insert_resource(PendingFlushes::default());
    world.insert_resource(HandoffHolds::default());
    world.insert_resource(crate::stub::containment::ExteriorScan::default());
    world.insert_resource(crate::stub::exterior::RealmStore::default());
    world.insert_resource(crate::stub::artifact_ship::ArtifactSource::default());
    world.insert_resource(crate::stub::artifact_ship::ArtifactWants::default());
    world.insert_resource(crate::stub::fine_ship::FineSource::default());
    world.insert_resource(crate::stub::fine_ship::OpenGround::default());
    // Ruling B81 Q6 — the realm's ground and the children it stands on it; inert until the host injects a ground.
    world.insert_resource(crate::stub::stand::GroundSource::default());
    // The track's decision after PH22: whether the realm's ground comes; `false` until the host states it.
    world.insert_resource(crate::stub::stand::GroundComing::default());
    world.insert_resource(crate::stub::stand::Standing::default());
    world.insert_resource(crate::stub::lineage::LineageOwed::default());
    // ★ F8-16c, RULE B-4 (iii): what this realm's node says about its words to the parent (the node runtime writes the
    // book; a rig with no node has an empty one), and the tick of the last loss.
    world.init_resource::<crate::runtime::LostWords>();
    world.insert_resource(crate::stub::lineage::LostUp::default());
    world.insert_resource(crate::stub::lineage::PendingLineage::default());
    world.insert_resource(RealmRegions::default());
    // RLM Step 2 — the per-CHILD AoI hysteresis ledger. Defaults EMPTY; `evaluate_realm_aoi` is inert
    // (early-returns) until regions are planted AND the shard is clock-synced, so this is byte-identical
    // through walk/canonical scale (inert AoI ⇒ no demand ⇒ never touched).
    world.insert_resource(crate::stub::ranges::Ranges::default());
    world.insert_resource(crate::stub::reach::StatedReach::default());
    world.insert_resource(ParentRealmNode::default());
    world.insert_resource(ChildRealmNodes::default());
    world.insert_resource(WasOccupied::default());
    world.insert_resource(crate::stub::aoi::SaidEmpty::default());
    // Ruling B91 — the host's word that a first solve has not landed; `false` until the host writes it.
    world.insert_resource(crate::stub::aoi::WorkInHand::default());
    world.insert_resource(ChildLiveness::default());
    world.insert_resource(OpenWindows::default());
    world.insert_resource(RelayShip::default());
    world.insert_resource(RelayHeld::default());
    // Look horizon slice 3 — the §3.4.5 forward gate's store. Defaults EMPTY (no verdict, no
    // interior forward) until the AoI fold writes one; byte-identical wherever AoI is inert.
    world.insert_resource(InBandVerdict::default());
    // Look horizon slice 4 — the interest byte's two stores: the CHILD-side holder (the
    // down-proxy's power source) and the PARENT-side per-child emission latch. Both default
    // empty ⇒ byte-identical until the lane fires.
    world.insert_resource(InterestHeld::default());
    // D-MOVE-2 — every driven child this realm holds: where each is, how it is moving, and the
    // freshest push it stated. Empty on a realm that holds none, which is most of them.
    world.insert_resource(crate::stub::authored::MovingChildren::default());
    // D-MOVE-2 — what this realm IS, read from its own file at boot, and what it last told its parent.
    // Both empty on a realm the seed made, which is most of them.
    world.insert_resource(crate::stub::drive::OwnBody::default());
    world.insert_resource(crate::stub::drive::StatedFacts::default());
    world.insert_resource(InterestEmitLatch::default());
    world.insert_resource(ChildLuma::default());
    // B140 — the charters this realm states about its bodied children; planted by the boot, empty on most realms.
    world.insert_resource(crate::stub::window::ChildCharters::default());
    world.insert_resource(crate::stub::told::WorldTag::default());
    world.insert_resource(crate::stub::told::ToldCharter::default());
    world.insert_resource(crate::stub::told::ToldPlacement::default());
    world.insert_resource(crate::stub::drive::FrameTurn::default());
    world.insert_resource(crate::stub::drive::RealmLevel::default());
    world.insert_resource(crate::stub::drive::RealmField::default());
    world.insert_resource(crate::stub::drive::RealmBodies::default());
    world.insert_resource(crate::stub::drive::RealmMedium::default());
    world.insert_resource(crate::stub::almanac::Almanac::default());
    world.insert_resource(crate::stub::weather::WeatherSource::default());
    world.insert_resource(crate::stub::weather::WeatherList::default());
    world.insert_resource(crate::stub::weather::WeatherWants::default());
    world.insert_resource(crate::stub::told::ToldRowsAt::default());
    // `feed_source_ghosts` runs AFTER `process_inbound` (this tick's promote has registered the
    // neighbor + the dest dot is Owned) and BEFORE `emit_frames` (the source consumes the Delta it
    // received this tick before emitting) — the dest→source ghost collider feed (1d.5b.3b).
    // ★ `step_loose_things` (S1.8, the step 1 plan's §3.45; in the slot of the old closed-form re-advance)
    // runs AFTER `process_inbound` (this tick's promote/drop settled the held-set), AFTER the stand (it
    // reads the patches whose ground changed this tick) and BEFORE `emit_transient_batch` (a crossing item
    // is emitted with the pose the law stepped to this tick, keeping the source/dest origins consistent).
    // It is `has_synced`-gated, as the placement writer is (a clock before its first sync writes no place). `emit_transient_batch` (D-7) runs
    // AFTER `process_inbound` and is independent of the ghost/frame egress — it ships the source's
    // pending transient crossings as ONE batch per dest realm.
    // `self_fence_lapsed_realm` (D-3 Slice 5) runs AFTER `process_inbound` (so THIS tick's realm-head
    // confirmation has already refreshed `RealmConfirmedAt` — a fresh reply pre-empts a spurious
    // self-fence) and BEFORE the egress systems (a holder that self-fences this tick drops its
    // transients and emits NO frames this tick — a stale partitioned owner stops affecting clients at
    // once). INERT unless `self_fence_grace_ticks > 0` (the pre-D-3 default and every single-shard rig).
    // `redrive_pending_adoptions` (CA-1 S3/S4) runs AFTER `process_inbound` (this tick's promote/discard
    // settled the Arriving set — a just-promoted item is Held, not re-driven) and AFTER
    // `self_fence_lapsed_realm` (a self-fenced holder already dropped its Arriving items, so it re-drives
    // nothing). It is an orchestrator-bound egress like `emit_transient_batch`.
    // `evaluate_realm_boundaries` (Slice 3e) runs AFTER `self_fence_lapsed_realm` (a holder that lost its
    // realm this tick emits NO crossing request — the authority gate short-circuits) and BEFORE
    // `step_loose_things` / `emit_transient_batch`: a TRANSIENT crossing it flags emits a
    // `TransientCrossingRequest` this tick, and the source's own position (read from the settled
    // post-inbound pose) drives the swept segment. Its `CrossingRequest`/`TransientCrossingRequest`
    // egress is orchestrator-bound like `emit_transient_batch`. INERT unless `RealmBoundaries` is
    // non-empty (the composer plants none through P3 — behaviour-identical).
    // The full per-tick order is a single strict chain. Bevy's system-tuple `.chain()` supports at most
    // 8 direct elements, so the 9 systems are expressed as two chained groups joined by
    // `.after(readvance_dots)` — the SAME total order as one flat `.chain()` (group A ends at
    // `self_fence_lapsed_realm`; group B is itself chained and runs strictly after it). Splitting here is
    // a mechanical arity workaround, NOT a semantics change.
    schedule.add_systems(
        (
            // THE ONE PLACEMENT WRITER, at the head of the tick (the placement arc S2), before any consumer — so
            // every system this tick reads the SAME authored rows. ★ THE CLOCK FOLLOWER RUNS LAST (the order record,
            // the move to Bevy 0.20 UP3, 2026-11-02): `observe_clock_syncs` has no stated edge to this chain and
            // Bevy 0.18 runs it after every tick system, so the writer reads the sample the PREVIOUS tick's sync left. `has_synced`-gated:
            // a pre-sync clock must not author placements (D-Finding-1, same gate as every author).
            // ★ THE PARKED CHILDREN STAND ON THE GROUND FIRST (ruling B81 Q6): the lifts this tick's rows carry.
            // ★ THE FRAME'S TURN IS READ FIRST (B137 Q1), off the row held as the tick begins; and the rows the writer
            // just authored are told to the running children right after it (B137 Q3).
            (
                crate::stub::stand::stand_on_ground,
                crate::stub::told::turn_of_told,
                // ★ B147 — the body's almanac off the same held row: its season and its hour.
                crate::stub::almanac::read_almanac,
                // ★ B147 — the live weather steps on the almanac it just read (a no-op until its source is armed).
                crate::stub::weather::step_weather,
                author_placements,
                crate::stub::told::tell_rows,
            )
                .chain()
                .run_if(has_synced),
            request_pending_grants,
            // ★ THE HELD STICK MOVES ITS WALKER EVERY TICK (2026-10-01; since the physics track's S1.6 by the law,
            // `stub::walker::step_walkers`): right after this tick's inbound, so an input that arrived this tick moves
            // its walker this tick; nested to stay within the chain's arity (the same total order).
            // ★ B147 WA1 — the weather's wants of this inbound are answered right after it.
            // ★ S1.9 part 1 (rulings PH-Q6, PH16; the step 1 plan's §3.29): the arrivals this inbound adopted are stepped
            // over their gap by this realm's law before anything reads them, and an occupant's flush ships right after
            // the walker step, so its record speaks at this tick.
            (
                process_inbound,
                crate::stub::placement::live_arrivals,
                crate::stub::walker::step_walkers,
                crate::stub::saga_arms::ship_due_flushes,
                crate::stub::weather::answer_weather_wants,
            )
                .chain(),
            // D-MOVE-2 — a self-driven realm states its push AFTER this tick's inbound, so a stick that
            // arrived this tick is the one that travels. Placed here rather than at the head for that
            // reason: at the head it would always send yesterday's stick, adding a tick of lag to every
            // control input for no gain.
            // ★ F8-16c, RULE B-4 (iii): right before it, what this realm said is forgotten where its words were thrown away.
            (
                crate::stub::lineage::say_again_behind_a_loss,
                crate::stub::drive::emit_own_drive.run_if(has_synced),
            )
                .chain(),
            // ★ THE REACH (2026-09-04): this realm's own reach, upward, when it changed.
            crate::stub::reach::emit_own_reach.run_if(has_synced),
            // RLM 5f RG-1: the reactive greeting — UNGATED (fires pre-sync/pre-lease, reachability precedes
            // authority) and after `process_inbound` so THIS tick's inbound counts as contact. No-op unless a
            // demand boot inserted `PresenceAnnounce`, so group order is byte-identical for static rigs.
            announce_presence,
            self_fence_lapsed_realm,
            // Stage B4 (§4u refutation 8): re-stamp input-idle durable poses to the current tick, AFTER
            // `process_inbound` (this tick's input already integrated — an active dot is a dt=0 no-op) and
            // BEFORE `evaluate_realm_boundaries` (group B is `.after` this system), so the containment scan
            // and the flush measure a parked occupant against the LIVE world, never one frozen at its
            // last-input instant. `has_synced`-gated: a pre-sync clock must not stamp anything.
            readvance_dots.run_if(has_synced),
        )
            .chain(),
    );
    // RLM Step 2 (M-1 retrofit, behaviour-CHANGING by design): `evaluate_realm_boundaries` and
    // `emit_realm_frames` are the two AUTHORING systems — both previously gated ONLY on `RealmAuthority`
    // (`authority.0`), the D-Finding-1 hole where a fresh shard authors at tick 0 BEFORE its first
    // `ClockSync` (a pre-sync celestial pose is wrong). `.run_if(has_synced)` closes it. Both early-return
    // on empty snaps/regions, so at walk/static scale this is inert (byte-identical); at visual scale the
    // first-sync boundary is exactly what must be gated. `ClockSample` is persistent and `synced` latches, so reading
    // it is order-correct on either side of `observe_clock_syncs` — which runs LAST (the order record, UP3), so the
    // gate opens the tick after the first sync.
    // The per-tick FrameAbs producer used to be ordered in here, ahead of the feed group, so every reader
    // saw ONE folded absolute per tick. There is no fold and no table any more — a shard authors its
    // children in its own frame and ships that — so the ordering it needed is gone with it. Group B's own
    // `.after(readvance_dots)` (group A's tail) already expresses the order that remains.
    schedule.add_systems(
        (
            evaluate_realm_boundaries.run_if(has_synced),
            redrive_stranded_crossings,
            crate::stub::loose::step_loose_things.run_if(has_synced),
            emit_transient_batch,
            redrive_pending_adoptions,
            feed_source_ghosts,
            emit_frames,
        )
            .chain()
            .after(readvance_dots),
    );
    // RLM Step 2 — the demand-driven realm-lifecycle detector, and behind it all that a realm says of itself: a THIRD chained
    // group. The AoI decision reads the SAME per-tick child placements that the observer feed ships behind it (H-1), and
    // `.run_if(has_synced)` holds both back (a fresh shard demands nothing pre-sync — determinism).
    // ★ WHATEVER A REALM SAYS OF A RANGE GOES BEHIND THE FOLD (owner decision 3, 2026-09-02 — R10; since F8-17b, rule (o), the
    // levels too — [`a_realm_speaks`]): the range is what the fold just decided.
    // ★ THE ARTIFACT SHIP (slice 8c stage C4c) runs after the rosters: what an occupant is shipped
    // follows the pose the frames just read.
    schedule.add_systems(
        (
            a_realm_speaks(),
            crate::stub::artifact_ship::emit_artifact,
            // ★ THE FINE SHIP (B2) after the artifact's: the same occupants, the same pose.
            crate::stub::fine_ship::emit_fine,
        )
            .chain()
            .after(emit_frames)
            .run_if(has_synced),
    );
    // ★ F8-15e (the step 1 plan's §3.123 item 3 (h)): what goes behind each other word of the tick, in each tick.
    schedule.add_systems(
        crate::stub::session::close_the_tick
            .after(emit_realm_frames)
            .after(crate::stub::fine_ship::emit_fine),
    );
    // ★ PH52 (the step 1 plan's §3.83 items 3 and 6): the boot reads the rows of the things at rest before the law's
    // step, and the rows follow the book's changes after it, before the fold reads which things at rest are awake.
    // Group B is at Bevy's chain arity, so each is ordered by `.after`/`.before`, as the retry below.
    schedule.add_systems(
        crate::stub::rest_rows::restore_things_at_rest
            .after(redrive_stranded_crossings)
            .before(crate::stub::loose::step_loose_things)
            .run_if(has_synced),
    );
    schedule.add_systems(
        crate::stub::rest_rows::keep_rest_rows
            .after(crate::stub::loose::step_loose_things)
            .before(emit_transient_batch)
            .run_if(has_synced),
    );
    // ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6): no kept flush is tried again — a flush whose
    // crossing is not true any more is answered at once (`answer_not_true`), so the retry of D-TERRAIN-5 item 15 is gone.
}

/// The receive-side VU AoI stores, bundled into ONE tuple `SystemParam` because bevy caps a system at 16
/// top-level params and this is the last slot: the read-only region forest (its `frame_context` REBASES a
/// flushed crossing pose into the dest realm's live frame — the moving-realm crossing fix) and the cached
/// parent-realm node (parent Head reply) beside the lanes' own stores. All are receive-side; grouping
/// them is a mechanical arity fix, not a coupling change, and it is destructured straight back into the
/// individual borrows at the top of the system.
type VuAoiInbound<'w> = (
    // MUTABLE since the ruler switch, slice 2: an adopted exterior joins the roster at its envelope
    // and a released one leaves it at the demote (`adopt_child` / `release_child`).
    ResMut<'w, RealmRegions>,
    // The placement ledger — READ-ONLY here (the one writer is `author_placements`): the arrival and
    // flush ingress arms select their books from it.
    Res<'w, Placements>,
    ResMut<'w, ParentRealmNode>,
    // Lane cure (findings 0/43) — the directory-derived admission map for this shard's direct children:
    // written by the realm-Head reply arm, consulted by every up-lane receive.
    ResMut<'w, ChildRealmNodes>,
    // Step 5 slice A + the Q2 relay: the two parent-side stores their receive arms write — the SL7
    // bit table and the sealed relay holder.
    ResMut<'w, ChildLiveness>,
    ResMut<'w, RelayHeld>,
    // Look horizon slice 4 — the CHILD-side interest holder the `RealmInterest` receive writes.
    ResMut<'w, InterestHeld>,
    ResMut<'w, crate::stub::authored::MovingChildren>,
    // The ruler switch, slice 0 — the exterior leases this realm holds for its built children,
    // written by the `Ship` head reply arm.
    ResMut<'w, crate::stub::realm_head::ExteriorAuthority>,
    // The ruler switch, slice 2 — this realm's own store, for the adopted hull's berth row.
    ResMut<'w, crate::stub::exterior::RealmStore>,
    // The ruler switch, slice 3 — the lineage stores: what facts I stated, my occupancy edge, the
    // children I owe a statement, the statement I hold.
    ResMut<'w, crate::stub::drive::StatedFacts>,
    ResMut<'w, crate::stub::aoi::WasOccupied>,
    ResMut<'w, crate::stub::lineage::LineageOwed>,
    ResMut<'w, crate::stub::lineage::PendingLineage>,
    // The per-child tables a release clears (nested: the outer tuple is at bevy's arity limit).
    (
        ResMut<'w, InterestEmitLatch>,
        ResMut<'w, crate::stub::relay::InBandVerdict>,
        ResMut<'w, ChildLuma>,
        // B140 — what a parent tells its children and what this child was told (the world they belong to, the held
        // charter, the charters this realm states).
        Res<'w, crate::stub::told::WorldTag>,
        ResMut<'w, crate::stub::told::ToldCharter>,
        Res<'w, crate::stub::window::ChildCharters>,
        // B137 Q3 — the live row this child was told.
        ResMut<'w, crate::stub::told::ToldPlacement>,
        // ★ F8-5, part (d) (ruling PH69; the step 1 plan's §3.99 item 4): the reach this realm stated, forgotten at the
        // apply of a lineage so that the new parent gets it.
        ResMut<'w, crate::stub::reach::StatedReach>,
        // ★ F8-13 (the step 1 plan's §3.114 item 9 (b)): the picture this realm sent up, forgotten there for the same
        // reason.
        ResMut<'w, RelayShip>,
    ),
);

/// Drain and dispatch everything delivered this tick.
/// Was this reliable-carrier message a child's declared facts? If so it is consumed here and the
/// caller does nothing more with it (D-MOVE-2).
///
/// Decoded ONCE. Peeking and then decoding again would repeat the work on every directory reply in
/// the world, and the "cannot happen" branch that shape needs is an arm no input can reach —
/// permanently uncovered, which is exactly what the coverage discipline exists to prevent.
#[allow(clippy::too_many_arguments)]
fn took_child_facts(
    bytes: &[u8],
    from: vd_core::ids::NodeId,
    own_realm: vd_core::pose::RealmId,
    own_coord: &vd_core::realm_coord::RealmCoord,
    integrates: bool,
    child_nodes: &std::collections::BTreeMap<vd_core::pose::RealmId, vd_core::ids::NodeId>,
    driven: &mut crate::stub::drive::DrivenChildren,
    owed: &mut crate::stub::lineage::LineageOwed,
    regions: &mut crate::stub::regions::RealmRegions,
    stats: &mut StubStats,
) -> bool {
    match postcard::from_bytes::<InterShardFlow>(bytes) {
        Ok(InterShardFlow::ChildFacts(cf)) => {
            // ★ F8-16c, RULE B-4 (ii) (the step 1 plan's §3.125): facts pay no debt (before, they did, also where this realm
            // refused them); facts that came before this realm knew the child's computer stay outstanding.
            let child = cf.child.lowered();
            let had_one = driven.state_of(child).is_some();
            let came = crate::stub::drive::on_child_facts(
                cf,
                from,
                own_realm,
                integrates,
                child_nodes,
                stood_parked(regions, child),
                driven,
                stats,
            );
            names_an_opened_entry(regions, driven, (child, had_one));
            let is_mine = regions.parent_of(child) == Some(own_realm);
            crate::stub::lineage::facts_came(child, came, is_mine, owed);
            true
        }
        // ★ THE REACH (2026-09-04): a child states how far it is seen; the table re-bands it.
        Ok(InterShardFlow::ReachStated(rs)) => {
            // ★ F8-16c, RULE B-4 (ii): only a reach that this realm takes proves that the child heard its lineage (F8-5's
            // part (b): under this realm's name, by its whole lineage, F8-14a).
            if crate::stub::reach::on_reach_stated(
                &rs,
                from,
                own_realm,
                child_nodes,
                regions,
                stats,
            ) {
                crate::stub::lineage::heard_by(&rs.child, own_coord, owed);
            }
            true
        }
        // Everything else on this carrier is the directory's business, INCLUDING a message that does
        // not decode: reporting that is the reply path's job, not this one's.
        _ => false,
    }
}

/// The gateways' wants the inbound records — the artifact's and the weather's (ruling B147 WA1) — one tuple, to keep the
/// inbound system inside bevy's parameter count.
type InboundWants<'w> = (
    ResMut<'w, crate::stub::artifact_ship::ArtifactWants>,
    ResMut<'w, crate::stub::weather::WeatherWants>,
);

/// What the shard knows about its realm's lease, in one tuple (bevy takes at most 16 parameters): the fence at which it holds the
/// realm, the own time of the last confirmation, and the leases of the realms beside it.
/// ★ F8-3 (ruling PH62; the step 1 plan's §3.92): the realm's pause, which the realm's head and each paused thing's own head end.
/// ★ F8-16c (ruling PH83; the step 1 plan's §3.126, rule C-5): the clock on which the age of a lease is read.
type RealmLease<'w> = (
    ResMut<'w, RealmAuthority>,
    ResMut<'w, RealmConfirmedAt>,
    ResMut<'w, CoHostedAuthority>,
    ResMut<'w, crate::stub::pause::RealmPause>,
    Res<'w, LeaseClock>,
);

/// Does THIS shard do the physics for what is inside it (D-MOVE-2)?
///
/// Read from the node's own identity, which already carries its profile — so the capability decides
/// what an installed system DOES, never which systems exist. The same systems are installed on every
/// shard (HR3), and a realm that does no physics refuses a drive and counts the refusal rather than
/// silently having no arm for it.
fn integrates_children(identity: &NodeIdentity) -> bool {
    match identity.kind {
        crate::capability::NodeKind::Shard(profile) => profile.integrates_children(),
        // Every other node kind — a gateway, an orchestrator, the relay, the test stub — holds no
        // realm and therefore integrates nothing. A drive reaching one is a misroute by definition.
        _ => false,
    }
}

/// ★ A lane that opens an entry for a child writes the child's place, because an entry has it on the record's grid (stage S4t; FOUND by a reader;
/// [`crate::stub::regions::RealmRegions::stands_anew`]). `had_one` says whether the child had an entry before the word that came now.
fn names_an_opened_entry(
    regions: &mut crate::stub::regions::RealmRegions,
    driven: &crate::stub::drive::DrivenChildren,
    (child, had_one): (vd_core::pose::RealmId, bool),
) {
    if !had_one & driven.state_of(child).is_some() {
        regions.stands_anew(child);
    }
}

/// Where this realm parked a child and stands it: its parked attitude, its stood place and this realm's tier — what a
/// child's first entry opens at, by its first drive or its first facts (ruling B81 Q6; S1.4).
fn stood_parked(
    regions: &crate::stub::regions::RealmRegions,
    child: vd_core::pose::RealmId,
) -> (
    vd_core::glam::DQuat,
    vd_core::pose::LatticePos,
    vd_core::pose::Tier,
) {
    let (stood, tier) = regions.stood_place(child);
    (regions.facing_of(child), stood, tier)
}

#[allow(clippy::too_many_arguments)]
// ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 4, gate 6): `pub(crate)` so that a reading runs the drain alone.
pub(crate) fn process_inbound(
    mut config: ResMut<StubConfig>,
    identity: Res<NodeIdentity>,
    clock: Res<ClockSample>,
    inbox: Res<InboundBox>,
    mut dots: ResMut<Dots>,
    realm_auth: RealmLease<'_>,
    mut mint: ResMut<EntityMint>,
    mut log: ResMut<InputLog>,
    mut stats: ResMut<StubStats>,
    mut applied: ResMut<AppliedSteps>,
    // Bundled tuple `SystemParam` (bevy's 16-param ceiling): the two dest-side pending buffers — the
    // entity-state crossing awaiting its adopt (1d.1) and the input slot awaiting the realm lease
    // (Stage B2) — plus the window registry the gateway-lane control arms register into (Slice A;
    // riding this tuple is the same mechanical arity fix). Destructured below.
    pending: (
        ResMut<PendingCrossings>,
        ResMut<PendingInputSlots>,
        ResMut<OpenWindows>,
        InboundWants<'_>,
        // ★ Slice 2's part 2d: the steps that place a thing and wait for their head (`stub::placing`).
        ResMut<crate::stub::placing::PlacingSteps>,
    ),
    // The ghost-path store (slice F shrank the pair to one: the source-side feed mirror died with
    // the pose feed).
    mut registration: ResMut<GhostColliderRegistration>,
    mut owned_transients: ResMut<OwnedTransients>,
    // Bundled tuple `SystemParam` (bevy's 16-param ceiling): 3f-D threads `CrossingProgress` into the
    // `CrossingAborted` demux (for the L1 dwell re-arm + attempt bump) — both are the crossing-trigger
    // latch/dwell stores, so grouping them is a mechanical arity fix. Destructured to two `&mut` below.
    crossing: (
        ResMut<RequestInFlight>,
        ResMut<CrossingProgress>,
        ResMut<HandoffHolds>,
        ResMut<PendingFlushes>,
    ),
    mut outbox: ResMut<OutboundBox>,
    // Bundled tuple `SystemParam` (bevy's 16-param, LAST slot) — see [`VuAoiInbound`].
    vu_aoi: VuAoiInbound,
) {
    let (
        mut regions,
        placements,
        mut parent_node,
        mut child_nodes,
        mut child_liveness,
        mut relay_held,
        mut interest_held,
        mut driven,
        mut exterior,
        mut store,
        mut stated,
        mut was_occupied,
        mut owed,
        mut pending_lineage,
        (
            mut interest_latch,
            mut in_band,
            mut luma,
            world_tag,
            mut told,
            charters,
            mut told_row,
            mut stated_reach,
            mut relay_ship,
        ),
    ) = vu_aoi;
    let (mut in_flight, mut progress, mut holds, mut pending_flushes) = crossing;
    let (
        mut pending,
        mut pending_slots,
        mut open_windows,
        (mut artifact_wants, mut weather_wants),
        mut placing,
    ) = pending;
    let (mut authority, mut confirmed, mut cohosted, mut pause, leases) = realm_auth;
    // UNGATED, and first: an expired hold must be reclaimed even on a shard that has lost its lease and
    // is doing nothing else, or the ledger would outlive the thing it describes. Inert at a zero budget.
    // The EVICTION for an expired Source hold fans AFTER the inbound loop below (review-caught): the
    // lease it is gated on may arrive in THIS tick's directory replies, and a one-shot suppressed on a
    // lease that was one message away would strand the phantom it exists to clear.
    let hold = crate::stub::source_hold(&config);
    let expired_holds = prune_holds(&mut holds, clock.local_tick, hold);
    // ★ F1b (the step 1 plan's §3.43 (c)): the berth rows that this drain's `Ship` heads re-stamp are staged, and
    // committed once after the loop, so many leases in one drain cost one commit of the realm's store.
    let mut berths_staged = false;
    for msg in &inbox.0 {
        let Inbound::Wire { from, class, bytes } = msg else {
            // Unreachability notices are observed by the node shell (TickReport);
            // the stub has no retry obligations in P1.
            continue;
        };
        match class {
            MsgClass::Control | MsgClass::Input => {
                let ctx = GatewayMsgCtx {
                    config: &config,
                    identity: &identity,
                    clock: &clock,
                    realm_fence: authority.0,
                };
                on_gateway_msg(
                    bytes,
                    *from,
                    &ctx,
                    &mut dots,
                    &mut mint,
                    &mut log,
                    &mut pending_slots,
                    &mut registration,
                    &mut open_windows,
                    &mut artifact_wants,
                    &mut weather_wants,
                    &mut stats,
                    &mut outbox,
                );
            }
            // D-MOVE-2 — what a child IS: its mass, cross-section, drag coefficient and declared
            // states. On the RELIABLE carrier, because a change stated once and then lost would leave
            // this realm computing drag from a mass that is wrong for ever, with nothing to correct it.
            //
            // Decoded ONCE and matched, rather than peeked at and decoded again: a second decode of
            // the same bytes is wasted work on every directory reply in the world, and the `else`
            // branch it needs is an arm no input can reach — permanently uncovered, which the coverage
            // rule forbids for exactly this reason.
            // D-MOVE-2 — the reliable carrier now serves TWO arms, so it decodes once and asks which.
            // What a child IS (its mass, cross-section, drag coefficient and declared states) must
            // arrive reliably: a change stated once and then lost would leave this realm computing
            // drag from a mass that is wrong for ever, with nothing to correct it.
            MsgClass::Saga
                if took_child_facts(
                    bytes,
                    *from,
                    config.realm,
                    &config.own_coord,
                    integrates_children(&identity),
                    &child_nodes.0,
                    driven.integrator_mut(),
                    &mut owed,
                    &mut regions,
                    &mut stats,
                ) => {}
            MsgClass::Saga => on_directory_reply(
                bytes,
                *from,
                &identity,
                &mut config,
                &clock,
                &leases,
                &mut regions,
                &placements.0,
                &mut authority,
                &mut confirmed,
                &mut cohosted,
                &mut pause,
                &mut dots,
                &mut applied,
                &mut pending,
                &mut pending_slots,
                &mut registration,
                &mut owned_transients,
                &mut in_flight,
                &mut progress,
                &mut pending_flushes,
                &mut placing,
                &mut stats,
                &mut outbox,
                &mut parent_node,
                &mut child_nodes,
                &mut exterior,
                &mut driven,
                &mut child_liveness,
                &mut store,
                &mut berths_staged,
                crate::stub::lineage::LineageSide {
                    stated: &mut stated,
                    was_occupied: &mut was_occupied,
                    owed: &mut owed,
                    pending: &mut pending_lineage,
                    reach: &mut stated_reach,
                    relay: &mut relay_ship,
                },
                crate::stub::exterior::ChildTables {
                    interest_latch: &mut interest_latch,
                    in_band: &mut in_band,
                    luma: &mut luma,
                },
                &mut relay_held,
                &mut interest_held,
                &mut holds,
                crate::stub::told::ToldSide {
                    world: *world_tag,
                    held: &mut told,
                    row: &mut told_row,
                    charters: &charters,
                },
            ),
            // 1d.5b.3b: the SOURCE-side ghost feed consumer — Spawn/Delta/Despawn from the dest owner
            // refresh this shard's RETAINED ghost dot (kinematic collider; pose+GhostRefresh, never a
            // second authority store). On the dedicated Ghost carriers, NOT the Saga dispatch.
            MsgClass::GhostReliable | MsgClass::GhostDelta => {
                on_ghost_flow(
                    bytes,
                    &clock,
                    authority.0,
                    &mut dots,
                    &mut in_flight,
                    (&mut *holds, hold),
                    &mut stats,
                    &mut outbox,
                );
            }
            // Membership (clock sync) is consumed by the node-level follower system;
            // Snapshot / RealmSnapshot are gateway→client render datagrams and never target a shard.
            MsgClass::Membership | MsgClass::Snapshot | MsgClass::RealmSnapshot => {}
            // THE BULK LANE (the voxel foundation, slice 4 plant; R-3). A shard sends its ground to a
            // gateway on it (`ShardToGateway::BulkFor`, ★ F8-15a) and never receives on it. Bytes on
            // it arriving here are a mis-route or a peer ahead of this build: COUNTED, never decoded.
            MsgClass::Bulk => stats.bulk_unrouted += 1,
            // The up-lanes' carrier. A malformed / mis-classed payload — and a frame of any
            // TOMBSTONED lane that rode it (`OccupantInterest`, slice D; `EntityInterest`/
            // `EntityCascade`, slice E; discriminants reserved forever) — is counted as
            // undecodable, never a panic.
            MsgClass::SignalDelta => match postcard::from_bytes::<InterShardFlow>(bytes) {
                // Step 5 slice A — a direct child's SL7 occupancy bit. Presence-is-the-bit; last-wins
                // by (fence, at); the sender NodeId is the return address for the down-lanes.
                // D-MOVE-2 — a child realm's per-tick push and turn, in its OWN frame. The carrier is
                // the unreliable up-lane because the next tick restates the whole intent: a lost
                // datagram is corrected before anybody could read the gap.
                // ★ B137 Q3 — my parent's live row for me, on the unreliable carrier (the next tick restates it).
                Ok(InterShardFlow::PlacementTold(pt)) => {
                    crate::stub::told::on_placement_told(
                        pt,
                        *from,
                        &config,
                        &parent_node,
                        *world_tag,
                        &mut told,
                        &mut told_row,
                        &mut stats,
                    );
                }
                Ok(InterShardFlow::ChildDrive(cd)) => {
                    let child = cd.child.lowered();
                    let parked = stood_parked(&regions, child);
                    let had_one = driven.integrator_book().state_of(child).is_some();
                    crate::stub::drive::on_child_drive(
                        cd,
                        *from,
                        config.realm,
                        integrates_children(&identity),
                        &child_nodes.0,
                        parked,
                        driven.integrator_mut(),
                        &mut stats,
                    );
                    let driven = driven.integrator_book();
                    names_an_opened_entry(&mut regions, driven, (child, had_one));
                }
                Ok(InterShardFlow::ChildLive(cl)) => {
                    retain_child_live(
                        &mut child_liveness,
                        &config,
                        cl,
                        clock.local_tick,
                        *from,
                        (&child_nodes, &mut owed),
                        &mut stats,
                        &mut outbox,
                    );
                }
                // ★TOMBSTONES (window lane Slice C1/C2, minors 17/19): `RealmShapeObservation`
                // (32), `RealmObservation` (31) and `RealmCascade` (26) have NO arm here any more
                // — a received frame of any of them falls to the `_` fall-through below and counts
                // `undecodable` on its real carrier, the established tombstone accounting. The
                // whole picture leaves this shard through its own windows now
                // (`ShardToGateway::WindowFrame`/`WindowBody`/`WindowMembership`), and for a realm
                // an observer is BESIDE rather than inside, through the SEALED `WindowRelay` — a
                // reliable Saga-class carrier received in `on_directory_reply`.
                //
                // ★TOMBSTONED lanes fall through here and are COUNTED: the per-occupant cull hint
                // (`OccupantInterest`, slice D), the entity lane's two legs
                // (`EntityInterest`/`EntityCascade`, slice E) and the three scenery lanes above
                // all rode this carrier; their frames still decode (reserved discriminants) and
                // land in this closed fall-through.
                _ => stats.undecodable += 1,
            },
        }
    }
    crate::stub::exterior::commit_staged_berths(&mut store, berths_staged);
    // ★ THE END OF THE DRAIN (slice 2's part 2d; the step 1 plan's §3.65 item 2.4 and §3.68 item 7): the three books whose
    // entries have a life end it here, in one place. A hand-over's rows leave W ticks after its last new row; a crossing
    // that waits for its dot and a placing step that waits for its head leave W ticks after they came. A placing step
    // that came in this drain and still waits asks for its head once. Example: the rows of a crate's batch that came at
    // tick 10 leave here at tick 266.
    let (now, life) = (clock.local_tick.0, config.rows_life_ticks);
    applied.end_of_drain(now, life);
    pending.end_of_drain(now, life, &mut stats);
    placing.end_of_drain(now, life, config.orchestrator, &mut stats, &mut outbox);
    // The expired-hold evictions, fanned with the lease as THIS TICK's inbound left it (see the
    // prune note above): an expired Source hold with a still-hosted retained ghost is a
    // leaver-vanish the take-over proof never delivered (a logout mid-crossing) — lease-gated,
    // loud on suppression, exactly like the proof-driven emit. ★ F8-16a: a copy that its new owner deleted while the hold
    // was open goes here, behind the word to the clients (`handoff::note_delete`).
    for ((entity, role), deleted_at) in expired_holds {
        // ★ F7-9b (ruling PH76; the step 1 plan's §3.106 item 3 (b)): the copies of the thing alone.
        let ghost_hosted = dots
            .0
            .copies_of(entity)
            .any(|(_, d)| (d.entity == entity) & is_retained_ghost(d));
        match (matches!(role, HoldRole::Source) & ghost_hosted, authority.0) {
            (true, Some(fence)) => {
                push_entity_removed(&dots, fence, entity, clock.universe_tick, &mut outbox);
            }
            (true, None) => {
                stats.entity_removals_suppressed_no_lease += 1;
                tracing::warn!(%entity, "entity removal suppressed: no realm lease");
            }
            (false, _) => {}
        }
        if let Some(fence) = deleted_at {
            let _ = crate::stub::ghost::delete_copy(&mut dots, entity, fence, &mut stats);
        }
    }
}

/// RLM Step 2 — the run-condition: a fresh shard AUTHORS NOTHING (its celestial poses, boundary crossings,
/// AoI demands) until its clock is LIVE (D-Finding-1). `ClockSample.synced` latches `true` on the first
/// `ClockSync` and never resets, so once synced every subsequent tick runs the gated authors. Reading the
/// persistent latch is order-correct on either side of `observe_clock_syncs`, which runs LAST (the order record of
/// the move to Bevy 0.20, UP3): the gate opens the tick after the first sync.
fn has_synced(clock: Res<ClockSample>) -> bool {
    clock.synced
}
