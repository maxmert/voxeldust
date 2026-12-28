//! THE PLACEMENT LEDGER: the ONE writer, and the books every other lane reads.
//!
//! Owns: the per-tick authoring of a [`vd_core::placement::PlacementBook`] for every anchor this
//! shard can be asked about, and the two conversions between a book row and a stamped pose. ONE
//! writer publishes at the head of every synced tick; containment, crossing, AoI and the scene
//! lanes SELECT a book by an instant they already hold as data and read rows with no clock of their
//! own.
//!
//! Does NOT own: how anything moves. A mover's row runs an opaque closure injected at boot from a
//! crate this one has no edge to; a static child's row is its stored centre. Both arms write the
//! same kind of value into the same row and no reader can tell which ran — which is exactly SL4's
//! demand that a static flag may decide whether to recompute, never what anyone reads.

use super::{RealmRegions, StubConfig, StubStats};
use crate::runtime::ClockSample;
use crate::stub::handed::counts_as;
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::BTreeMap;
use vd_core::UniverseTick;
use vd_core::frame::FramePlacement;
use vd_core::geometry::RealmRegion;
use vd_core::glam::{DQuat, DVec3};
use vd_core::placement::{MotionFn, PlacementBook, PlacementLedger};
use vd_core::pose::{LatticePos, RealmId, StampedPose};

/// THE PLACEMENT LEDGER (the placement arc S2): every anchor this shard hosts × a bounded backward
/// window of exact per-instant [`PlacementBook`]s. ONE writer ([`author_placements`], at the head of
/// every synced tick) publishes; every consumer — containment, crossing, AoI, the scene lanes,
/// realm-frame authoring — SELECTS a book by an instant it already holds as data and reads rows with
/// no clock. `Res` everywhere downstream: Bevy's `Res`/`ResMut` split is itself a partial structural
/// guarantee that no consumer can write the store. SCOPE of the "one writer" fence, stated honestly
/// (batch review): the clippy `publish` ban binds THIS crate only (measured — see clippy.toml), and
/// this field is `pub` — the crates above the seam are held to it by the observation that none of
/// them names `Placements`, until the writer-in-node rework (D-PLACE-4) closes the surface.
#[derive(Resource, Debug, Default)]
pub struct Placements(pub PlacementLedger);

/// ★ WHAT THE ONE LAW READS OF ITS REALM (rulings B137 Q1, B143, PH-Q2, B403; the track's decision after PH22): the realm's
/// field, its own turn, its level, its ground, whether its ground comes, and its medium (the air's density and wind, W4.4)
/// — the placement writer's pass and the walkers' pass.
pub(crate) type RealmFacts<'w> = (
    Res<'w, crate::stub::drive::RealmField>,
    Res<'w, crate::stub::drive::FrameTurn>,
    Res<'w, crate::stub::drive::RealmLevel>,
    Res<'w, crate::stub::stand::GroundSource>,
    Res<'w, crate::stub::stand::GroundComing>,
    Res<'w, crate::stub::drive::RealmMedium>,
);

/// THE ONE PLACEMENT WRITER (the placement arc S2): at the head of every synced tick, author a
/// [`PlacementBook`] for every anchor this shard can be asked about — every region with a direct
/// child in its forest (its own realm, each co-hosted realm, and each ancestor whose visible child
/// chain it holds) plus every held realm (so a childless leaf still publishes an empty book and the
/// detector's head-selection is total). Everything downstream this tick reads THESE rows; nothing
/// re-derives a placement, so what a body is doing cannot decide what any consumer reads (SL4).
// THE ONE stated exemption from the crate-wide `publish` ban (clippy.toml): this IS the writer.
#[allow(clippy::disallowed_methods)]
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources
pub(crate) fn author_placements(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut regions: ResMut<RealmRegions>,
    mut placements: ResMut<Placements>,
    mut driven: ResMut<crate::stub::authored::MovingChildren>,
    // ★ REST BY LAW (S1.5): the standing book reads a child's ground again at the tick it rests.
    mut standing: ResMut<crate::stub::stand::Standing>,
    (field, turn, level, ground, coming, medium): RealmFacts,
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92): the realm's pause.
    pause: Res<crate::stub::pause::RealmPause>,
    // ★ F8-16b: the bodies that hold a child, and the containment's memory of where each child was read last.
    bodies: Res<crate::stub::drive::RealmBodies>,
    mut scan: ResMut<crate::stub::containment::ExteriorScan>,
    mut stats: ResMut<StubStats>,
) {
    // ★ A PAGE FOR EACH TICK OF THE WINDOW (F8-16b, rule 3): where the clock went on by several ticks at once, the writer
    // goes over them one by one, one window of them at most. A tick that no page tells is a place that nobody knows: a player
    // who left the planet in it, or whose window ended in it, stood off by the planet's way of all those ticks.
    // Example: a star system's computer hears the orchestrator again after five seconds, and in that tick it takes a player
    // whose record is of two seconds ago. It reads where the planet was two seconds ago.
    let (now, tick_hz) = (clock.universe_tick, 1.0 / config.tick_dt_s);
    let window = u64::from(super::placement_window_ticks(&config));
    let step_s = config.tick_dt_s * config.time_multiplier;
    let last = driven.integrator_book().last_pass().unwrap_or(now);
    let hung = now.0.saturating_sub(last.0) > window;
    let first = (last.0 + 1).max(now.0.saturating_sub(window)).min(now.0);
    let anchors = placement_anchors(&regions, &config);
    for tick in (first..=now.0).map(UniverseTick) {
        // ★ THE PHYSICS PASS RUNS FIRST, AND ONLY THEN IS THE ROW WRITTEN (D-MOVE-2). ★ F8-3 (§3.92 item 3 (e)): a paused
        // realm steps no child, and the book's clock follows the universe's, so at the resume each child takes one step a
        // tick and none catches up the paused time. ★ F8-16b, rule 3: a computer that hung for longer than the window steps
        // its children in the tick of now alone.
        let lives = !pause.is_paused() & (!hung | (tick == now));
        // ★ THE TIME THAT A CHILD DID NOT LIVE (F8-16b): it goes on beside the body that holds it. The swept line of its next
        // scan starts where it is now.
        let beside = crate::stub::beside::Beside::new(&config, &bodies, &regions);
        let book = driven.integrator_mut();
        stats.ticks_beside += book.arrivals_go_on_beside(tick, (window, step_s), &beside);
        let gone = if lives {
            book.wait_for_their_leases(tick, (window, step_s), &beside)
        } else {
            book.hold_at(tick, &beside)
        };
        for (child, ticks) in gone {
            stats.ticks_beside += ticks;
            if let Some(entity) = vd_wire::seams::directory::DirectoryKey::exterior_entity(child) {
                scan.0.remove(&entity);
            }
        }
        if lives {
            step_children(
                &config,
                tick,
                &mut regions,
                &mut driven,
                &mut standing,
                (&field, &turn, &level, &ground, &coming, &medium),
            );
            stats.ground_waits += driven.integrator_book().waited_last();
        }
        for anchor in &anchors {
            let page = regions.author_book_driven(*anchor, tick_hz, tick, &driven);
            placements.0.publish(*anchor, page);
        }
    }
}

/// ★ THE PHYSICS PASS (D-MOVE-2; S1.5) of the tick `now`: the law steps every awake child this realm moves, and each child
/// that rests at this
/// tick has its rest place folded into its authored centre and its ground read again there. The placement writer runs it
/// before any row is written; G-SCALE times it alone (the plan §3.23: the stand and this pass, never the books).
///
/// The order is the movement ruling's own: take what each child stated it is DOING, add this realm's own ambient,
/// advance one tick. Authoring from a book computed BEFORE the pass would publish last tick's positions for ever.
pub(crate) fn step_children(
    config: &StubConfig,
    now: UniverseTick,
    regions: &mut RealmRegions,
    driven: &mut crate::stub::authored::MovingChildren,
    standing: &mut crate::stub::stand::Standing,
    (field, turn, level, ground, coming, medium): (
        &crate::stub::drive::RealmField,
        &crate::stub::drive::FrameTurn,
        &crate::stub::drive::RealmLevel,
        &crate::stub::stand::GroundSource,
        &crate::stub::stand::GroundComing,
        &crate::stub::drive::RealmMedium,
    ),
) {
    let ambient = crate::stub::drive::Ambient {
        field: field.0.clone(),
        turn: turn.0,
        level_m: level.0,
        medium: medium.0.clone(),
        now_s: vd_core::kinematics::secs_since_epoch(now.0, 1.0 / config.tick_dt_s),
        ..ambient_of(config)
    };
    let ground = crate::stub::stand::ground_here(ground, coming, field);
    let rested = driven.integrator_mut().advance_all_in(
        now,
        crate::stub::drive::DRIVE_STALE_AFTER_TICKS,
        &ambient,
        (
            config.tick_dt_s * config.time_multiplier,
            1.0 / config.tick_dt_s,
            u64::from(super::placement_window_ticks(config)),
        ),
        // ★ THE REALM HOLDS GROUND where its ground is here or comes (the track's decision after PH22): while it comes, an
        // entry that only its facts or a nought drive opened is not stepped, as over ground that is not final.
        ground.is_some() | coming.0,
        &|child, state| place_of(regions, ground, child, state),
    );
    // ★ A CHILD RESTS AT THIS TICK (S1.5; the plan §3.23): its rest place folds into its authored centre BEFORE the books
    // are authored, so a static row and its motion agree from this tick.
    for child in rested {
        crate::stub::stand::rested(standing, ground, regions, driven, child);
    }
}

/// ★ THE ARRIVALS CAUGHT UP (S1.9 part 1, rulings PH-Q6 and PH16; the step 1 plan's §3.29 item 4), right after this tick's
/// inbound: each child adopted at its record this tick is stepped over its gap by this realm's own law
/// ([`crate::stub::drive::DrivenChildren::catch_up_arrivals`]), to the tick of this tick's pass. Then its centre, its
/// facing and its berth row are written where it stands. A child that came to rest during its catch-up rests as a child
/// of the pass does ([`crate::stub::stand::rested`]).
///
/// **Example.** A hull leaves a station's realm and falls into the home planet's realm. The planet's shard adopts the
/// hull's record of tick 96 in its inbound of tick 100. This system takes the hull four steps on by the planet's field and
/// turn, and the berth row stores where the hull is at tick 100. ★ F8-13: the rows of all the hulls that came in in one
/// tick reach the store in one commit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn live_arrivals(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut regions: ResMut<RealmRegions>,
    mut driven: ResMut<crate::stub::authored::MovingChildren>,
    mut standing: ResMut<crate::stub::stand::Standing>,
    // ★ F8-13: mutable for the berth row that this life writes last (`BerthsWritten`).
    mut exterior: ResMut<crate::stub::realm_head::ExteriorAuthority>,
    mut store: ResMut<crate::stub::exterior::RealmStore>,
    mut stats: ResMut<StubStats>,
    (field, turn, level, ground, coming, medium): RealmFacts,
    // ★ F8-16b: the bodies that hold a child.
    bodies: Res<crate::stub::drive::RealmBodies>,
) {
    if driven.integrator_book().3.is_empty() {
        return;
    }
    let window = u64::from(super::placement_window_ticks(&config));
    let step_s = config.tick_dt_s * config.time_multiplier;
    let beside = crate::stub::beside::Beside::new(&config, &bodies, &regions);
    let book = driven.integrator_mut();
    let last = book.last_pass().unwrap_or_default();
    stats.ticks_beside += book.arrivals_go_on_beside(last, (window, step_s), &beside);
    let ambient = crate::stub::drive::Ambient {
        field: field.0.clone(),
        turn: turn.0,
        level_m: level.0,
        medium: medium.0.clone(),
        now_s: vd_core::kinematics::secs_since_epoch(clock.universe_tick.0, 1.0 / config.tick_dt_s),
        ..ambient_of(&config)
    };
    let ground = crate::stub::stand::ground_here(&ground, &coming, &field);
    let caught = driven.integrator_mut().catch_up_arrivals(
        crate::stub::drive::DRIVE_STALE_AFTER_TICKS,
        &ambient,
        (step_s, 1.0 / config.tick_dt_s),
        window,
        &|child, state| place_of(&regions, ground, child, state),
    );
    let mut staged = false;
    for arrival in caught {
        arrival.gap.count(&mut stats);
        let Some(motion) = driven.motion_of(arrival.child) else {
            continue;
        };
        if arrival.rests {
            crate::stub::stand::rested(&mut standing, ground, &mut regions, &driven, arrival.child);
        } else {
            regions.arrived_at(arrival.child, motion.place(), motion.orient());
        }
        // A child whose lease was lost in this drain keeps its row owed: its next lease writes it (F8-13; the step 1
        // plan's §3.114 item 9 (h)).
        let crate::stub::realm_head::ExteriorAuthority(leases, _, written) = &mut *exterior;
        if let Some(&fence) = leases.get(&arrival.child) {
            crate::stub::exterior::put_berth(
                arrival.child,
                fence,
                config.realm,
                (&driven, &regions),
                &mut store,
                written,
                &mut staged,
            );
        }
    }
    // ★ F8-13 (§3.114 item 9 (i)): one commit for all the hulls that came in in this tick.
    crate::stub::exterior::commit_staged_berths(&mut store, staged);
}

/// WHAT THIS REALM IS MADE OF, for the children flying inside it (D-MOVE-1 M2a: *"the realm holds its
/// own medium; nothing about the medium crosses in either direction"*).
///
/// ★ THE PULL IS THE REALM'S FIELD (ruling B143), injected by the composition root and read by the
/// writer above with the realm's own told turn; ★ THE MEDIUM IS THE REALM'S [`crate::stub::drive::RealmMedium`] (W4.4,
/// ruling B403: a body's air by the barometric law and its climate's wind), injected the same way; this states the uniform
/// rest — no density where the realm states no medium (a vacuum).
fn ambient_of(_config: &StubConfig) -> crate::stub::drive::Ambient {
    crate::stub::drive::Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    }
}

/// ★ WHAT IS UNDER A DRIVEN CHILD, for the one law (ruling B143): its floor on this realm's ground — the floor the
/// stand would stand it on ([`crate::stub::stand::floor_of`], the ONE rule) as a function of its place, at its own
/// facing, with the grip the ground states (ruling B144 item 2 as the cure amends it; the cure of S1.6's downhill
/// defect, part D: the hulls share the walker's floor step). Open space where it has no berth here or the realm holds
/// no ground. ★ The child says where it is and where it will be ([`crate::stub::stand::tread_path`]).
fn place_of<'g>(
    regions: &RealmRegions,
    ground: Option<&'g dyn crate::stub::stand::Ground>,
    child: RealmId,
    state: &crate::stub::authored::AuthoredMotion,
) -> crate::stub::drive::Place<'g> {
    let Some(parked) = regions.parked_at(child) else {
        return crate::stub::drive::Place::OPEN;
    };
    let reach_m = parked.shape.circumscribed_extent();
    let floor = ground.map(|ground| {
        crate::stub::stand::tread_path(ground, state.metres(), state.vel_mps(), reach_m);
        Box::new(crate::stub::stand::BodyFloor {
            ground,
            shape: parked.shape,
            facing: Some(state.orient()),
            clearance_m: crate::stub::stand::STAND_CLEARANCE_M,
            friction: true,
            comes: std::cell::Cell::default(),
        }) as Box<dyn vd_core::law::ContactFloor + 'g>
    });
    crate::stub::drive::Place { floor, reach_m }
}

/// The anchors the writer authors for. Deterministic (forest order, then the held set), deduped.
pub(crate) fn placement_anchors(regions: &RealmRegions, config: &StubConfig) -> Vec<RealmId> {
    // ★ A SCAN INSIDE A SCAN, EVERY TICK (fixed 2026-08-30). This asked, for EVERY region, whether
    // ANY region named it as a parent — a full pass over the forest per region.
    //
    // MEASURED on THE world: a galaxy shard holds 279 380 direct children, so this is about
    // 78 000 000 000 comparisons PER TICK. A six-beat measurement did not finish its FIRST beat in
    // twelve minutes, and this was the whole of it.
    //
    // "Which realms have children" is precisely what the region table's parent index holds, and its
    // KEYS are the answer. SL9: a lookup, never a scan.
    let mut anchors: Vec<RealmId> = regions.parents_with_children().collect();
    for &held in &config.held_realms {
        anchors.push(held);
    }
    anchors.sort_unstable();
    anchors.dedup();
    anchors
}

/// Author ONE child's placement row (the placement arc) — THE single motion test in this crate: a
/// mover's row RUNS its injected [`MotionFn`] at the book's instant, a static child's row is its
/// stored region `center`. Both arms write the SAME kind of value into the SAME row; nobody
/// downstream can tell which arm ran — which is exactly SL4's demand (a static flag may decide
/// WHETHER TO RECOMPUTE, never WHAT ANYONE READS). And the mover arm cannot even NAME what it runs:
/// the closure was injected at boot from the motion crate, which this crate has no edge to.
/// Monomorphic — the `match` is covered once here (a mover test + a static test), NOT per generic
/// monomorphization (HR5).
///
/// The static arm carries the WHOLE stored position, integer cell anchor included. It used to read
/// only the f64 remainder and silently threw the anchor away — invisible while every region is
/// authored at cell ZERO, and it would have stayed invisible until the first child placed a
/// cell-block out drew at the wrong place.
/// ★ A THIRD WAY TO FILL A ROW (D-MOVE-2). A parent had two: ask an orbit, or repeat the spot a child
/// was authored at. A DRIVEN child is neither — it has no orbit to ask, and its authored spot goes
/// stale the moment a pilot touches the controls, because the physics pass has already moved it.
///
/// **THE DRIVEN BOOK IS ASKED FIRST, AND IT IS A LOOKUP RATHER THAN A KIND TEST.** SL4 forbids the
/// placement path from asking WHAT KIND of thing a child is — "a `does this child have orbital
/// elements?` test inside a placement lookup is STILL a specific and is forbidden". Asking "do I hold
/// a driven state for this realm?" is membership in an opaque set, exactly like the motion book beside
/// it. The difference is not cosmetic: with a lookup, a station that grows engines starts moving the
/// day it appears in the book, with no code change anywhere; with a kind test, somebody has to
/// remember to add stations to a list, and the day they forget, a station with engines sits still and
/// nobody can see why.
pub(crate) fn placement_row(
    moving: &BTreeMap<RealmId, MotionFn>,
    driven: &crate::stub::authored::MovingChildren,
    r: &RealmRegion,
    (facing, lift): (DQuat, DVec3),
    secs: f64,
) -> FramePlacement {
    if let Some(state) = driven.written_motion(r.realm) {
        // Where the physics pass just put it; ★ a child that waits for its ground, where its own speed takes it
        // (F8-15d, rule W). The row keeps its form: the cell anchor is the child's berth cell, and the offset carries
        // the travel from it (the tiered place less that cell, S1.4).
        let anchor = r.center.in_parents_frame().cell();
        return FramePlacement {
            origin_cell: anchor,
            origin: state.place().delta_m(
                vd_core::pose::LatticePos::at(anchor, DVec3::ZERO),
                state.tier(),
            ),
            // ★ THE VELOCITY THE PARENT WROTE, travelling DOWNWARD where it belongs. A child never
            // states this — it is half a placement (SL1 clause 3) — but the parent authored it, and
            // the parent's own rows are exactly where an authored velocity is allowed to appear.
            velocity: state.vel_mps(),
            orientation: state.orient(),
            angular_velocity: state.spin_radps(),
        };
    }
    match moving.get(&r.realm) {
        Some(motion) => (motion.0)(secs),
        None => FramePlacement {
            // The centre AS THE PARENT AUTHORED IT — this row is a placement in the parent's own
            // frame, so it carries the parent's own numbers verbatim, unit and all — and the lift it
            // stands the child on its ground with (ruling B81 Q6).
            origin_cell: r.center.in_parents_frame().cell(),
            origin: r.center.in_parents_frame().offset() + lift,
            velocity: DVec3::ZERO,
            // ★ THE ATTITUDE IT WAS PARKED IN (2026-09-27): its berth's facing, or this realm's own
            // axes for a child parked with none.
            orientation: facing,
            angular_velocity: DVec3::ZERO,
        },
    }
}

/// A book row read back as a stamped pose in the book's own anchor frame, at the book's own instant —
/// the ONE conversion between the two shapes of "where this child is", so no lane can end up stamping
/// a different frame or instant onto the same fact.
///
/// ★ THE ATTITUDE RIDES WITH THE CENTRE (2026-10-01, G-CROSSING at the boarding): a placement is centre
/// AND facing, and the walker's conversion into the child's frame reads the row's orientation. This
/// pose held the identity, so the window drew a parked hull in this realm's own axes while its frame
/// stood in its berth's facing, and the boarding's scene swap turned the hull's box in one frame.
pub(crate) fn pose_of_row(book: &PlacementBook, at: FramePlacement) -> StampedPose {
    StampedPose {
        frame: book.anchor(),
        pos: LatticePos::at(at.origin_cell, at.origin),
        vel: at.velocity,
        orient: at.orientation,
        universe_tick: book.at(),
    }
}

/// Select the book for an ARRIVING HAND-OFF's instant — clamped into the window in BOTH directions when
/// the window no longer (or does not yet) retain it, because a hand-off is a RETAINED, RETRIED message
/// whose pose stamp never changes across redeliveries: one missed delivery plus an exact-instant law
/// wedged the saga PERMANENTLY (MEASURED at process tier, 2026-08-14 — `at_tick=2105` refused against
/// a head that had advanced to 2450+, once per redelivery, forever; the demand round-trip froze on
/// it). The receiver reads a later world instead: the occupant lands relative to where the realm
/// IS, not where it was at the stamp — the same "an occupant rides its realm" rule the up-observation
/// ride measurement pinned, and the same one-instant rule the flush follows. Both directions are
/// COUNTED with their size; `None` only before the writer's first pass (no head at all).
///
/// ★ A RECORD OLDER THAN THE WINDOW IS READ AT THE WINDOW'S OLDEST TICK (F8-16a; the step 1 plan's §3.124 item 4;
/// [`counts_as`]), or in the first book of a shard that booted since. Then the thing takes one window of
/// steps from there, as many as its source took before it stood still. Before F8-16a it was read at the newest tick and
/// took no step, while its source had stepped it on. A record that is ahead of the newest book is read there, as before.
///
/// **Example.** A hull's record of tick 1 000 reaches System 7 at tick 1 100, and the window is 57 ticks: the planet that
/// the hull left is read at tick 1 043, and the hull takes 57 steps to now.
pub(crate) fn arrival_book<'a>(
    placements: &'a PlacementLedger,
    anchor: RealmId,
    stamp: UniverseTick,
    stats: &mut StubStats,
) -> Option<(&'a PlacementBook, UniverseTick)> {
    if let Ok(book) = placements.at(anchor, stamp) {
        return Some((book, stamp));
    }
    let head = placements.head(anchor)?;
    stats.placement_skew_clamped += 1;
    // PER-DIRECTION gauges (batch review): a forward stamp measures clock-phase lead (`span_ahead`);
    // a backward one measures redelivery staleness. One |Δ| magnitude conflated the two, and the
    // arrival lane's staleness (345 ticks at the measured wedge) drowned the forward bound.
    if stamp > head.at() {
        stats.placement_skew_ahead_max_ticks = stats
            .placement_skew_ahead_max_ticks
            .max(stamp.0.saturating_sub(head.at().0));
    } else {
        stats.placement_skew_behind_max_ticks = stats
            .placement_skew_behind_max_ticks
            .max(head.at().0.saturating_sub(stamp.0));
    }
    let book = placements
        .first_from(anchor, counts_as(placements, anchor, stamp))
        .unwrap_or(head);
    Some((book, book.at()))
}

/// The anchor whose authored book measures a subject standing in `owning`: the realm itself when this
/// shard hosts it (a co-hosted realm answers for its own children), else the shard's PRIMARY realm —
/// the fallback for a subject in a realm this shard carries no region for (a fault, counted as
/// `containment_prior_unhosted` by the scan). Monomorphic so both arms are covered once (HR5).
#[must_use]
pub(crate) fn book_anchor(
    ix_of: &BTreeMap<RealmId, usize>,
    config_realm: RealmId,
    owning: RealmId,
) -> RealmId {
    if owning != config_realm && ix_of.contains_key(&owning) {
        owning
    } else {
        config_realm
    }
}
