//! ★ THE MATRIX OF REAL CROSSINGS (S1.9 part 3; ruling PH42; the step 1 plan's §3.48).
//!
//! The owner's condition (PH42): real things cross by the shipped path, between real shard kinds, a ship shard
//! included. So no cell here teleports a thing across a seam:
//! - a player logs in through the gateway and moves by its own stick (the client's script holds the stick);
//! - a loose thing moves by the law of the realm that holds it;
//! - a hull flies by the stick of the player aboard it (the seat's interim).
//!
//! THE CELLS (the table of §3.48):
//! - M1: a player walks out of its planet into its star system, walks on until the copy that the planet keeps of it
//!   goes, and then walks back into the planet (the copy's band; a return with no copy).
//! - M2: the same player turns back at once after its promote (a return that lands on the copy).
//! - M3a: a player with no suit coasts across the seam (its records with no suit; its speed kept, bit for bit).
//! - M3b: a player with no suit falls across the seam by the pull of the planet's body, on both realms' fields.
//! - M4: a player flies by its suit into a berthed hull's shell (a ship shard takes it), and its stick flies the hull out
//!   of its star system, through the galaxy and into the next star system.
//! - M5: a loose thing coasts out of the hull's shell into the star system, and on into the galaxy.
//! - M6: a player walks out of its star system into the galaxy (real profiles), and back after its copy goes.
//! - M7: the control: a crossing inside one node makes no copy.
//! - M8 (ADDED after the second run, §3.49): a player that logs out near the seam leaves no copy behind.
//! - M9 (ADDED after the second run, §3.49): a delete held on the link does not remove a return that landed on the copy.
//!
//! THE ONE CHECK OF A COAST (ADDED by ruling PH44; the step 1 plan's §3.54–§3.55): `vd_tests::coast` holds each
//! statement of a coasting thing, in every realm on its path, within half a grid unit a write of its true line, and
//! each hop within its own write and its gap's steps. It names no kind of thing and no kind of realm:
//! - M3a (e) and M5 (e) (ADDED): the check on M3a's player and on M5's loose thing; no older clause changed its value
//!   (★ CORRECTED, §3.55: M5's (a′) and (b) read `record_drift_bound_m` in place of the literal);
//! - M10: a loose thing passes through a berthed hull (DOWN and UP) and on into the galaxy;
//! - M11: a loose thing leaves a moving hull turned 30° from its star system's axes;
//! - M12: a loose thing passes through a planet's realm whose centre is off the grid;
//! - M13: a player with no suit coasts through the galaxy into the next star system;
//! - M14: a hull with no one aboard coasts out of its star system into the galaxy (its rows are its statements).
//!
//! ★ T6, ONE HOLDER AT EACH TICK (ADDED after the third run; §3.55): every coast cell reads HR2's two per-tick laws
//! over every node at each tick that it observes, and M14 reads its hull's one parent. M10 FAILS at T6: System 7 keeps
//! the thing after the galaxy takes it up (an older defect, D-PHYS-1 (jjj); not cured here).
//!
//! ★ G-RETIRED (ADDED by ruling PH49; the step 1 plan's §3.68 item 10): a player, a loose thing and a hull with its pilot
//! each cross out of System 7, back and out again. After the rows' life nothing of a hand-over is left. Then each step of
//! the ended hand-overs comes a second time, and it changes nothing: one function for all things.
//!
//! ★ G-REHOME-AGAIN and G-LOWERED-LEASE (ADDED after a review of part 2d; the step 1 plan's §3.70 items 7 and 8): the
//! orchestrator refuses a request older than its subject's head, so a holder's fence must be the head's fence. A player and
//! a hull that a re-home brought back leave again, and a hull whose lease an older head lowered still leaves its parent.
//! ★ CORRECTED at F7-4's build (the step 1 plan's §3.96 item 8): an older head no longer lowers a held lease, so
//! G-LOWERED-LEASE now proves that a second copy of an older head leaves the lease and the crossing as they were.
//!
//! ★ F4's GATES (ADDED by ruling PH50; the step 1 plan's §3.77 item 10): the stick, the picture, the chain of realms and the
//! hand-over of a thing that a re-home brought back (G-REHOME-STICK, G-REHOME-ENDS, G-REHOME-PICTURE, G-LATE-HEAD,
//! G-REHOME-PARENT), with two readings: a shard that was only cut off, and a player that logs out in the outage.
//! ★ G-TRUE-REQUEST (ADDED after a trace of those cells; §3.79): a thing that came back inside its realm before the dead
//! shard lived again stays there, and its old request starts no hand-over. A reading beside it, THE QUICK TURN: a thing that
//! turns back in the first ticks of its crossing.
//! ★ G-NEW-SHARD (ADDED after a review of F4; §3.80): both shards die, and the player comes home to a new process of its home
//! realm, on another computer or on the same one.
//!
//! ★ G-LOST-GRANT and G-LOOSE-DEAD-DEST d (ADDED with slice 2's part 2f; the step 1 plan's §3.73 item 9): a loose thing is
//! never lost where the orchestrator's question comes before its grant, and none leaves toward a dead shard. Both cells
//! read at each tick that some live shard has a copy of the thing, because T6 reads only that never two hold it.
//!
//! ★ G-COUNT FOR EACH THING and G-BURST b (ADDED with slice 2's part 2g; the step 1 plan's §3.75 item 5): G-RETIRED's
//! flights also read that the orchestrator's store holds no record of their hand-overs; and 100 crates cross out of
//! System 7 while 100 others cross into it, beside 900 that stand there: none is lost, none has two holders, nothing of
//! the hand-overs is left, and a crate in the burst moves bit for bit as it does alone.
//!
//! ★ M22 and M23 (ADDED with F8-15e; the step 1 plan's §3.123 item 4): who stands in whom, as the gateway knows it. A
//! player comes through the door of a hull that leaves its star system in that moment; and a player comes back while the
//! gateway still holds the picture of its home open. Each one stands where it stands, with the right sky round it.
//!
//! ★ M15 (ADDED with F7-5; the step 1 plan's §3.97 item 5): a player flies out of System 7 into the galaxy, dips into
//! System 8 and comes back into the galaxy at once, then logs out there. No node keeps a copy of the player after it.
//!
//! THE ORDER (PH42 item 3): this file runs FIRST on the code before part 3 (`67edfaa1`; the plan's §3.49), and then on
//! the build with no edit (§3.50). A cell that is red before part 3 shows an older defect. The tolerances are the
//! plan's, written before the first run (PH-Q14); a reading is printed, never asserted.
//!
//! THE TIER: the in-process harness (the virtual clock and the fault fabric), a real login through the gateway, and the
//! real shard profiles where the rig has them (M4–M6). The process cluster session stays owed (B74).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use vd_client_harness::camera::FollowCamera;
use vd_connection_plane::gateway::{GatewaySessions, GatewayStats};
use vd_core::entity_kind::EntityKind;
use vd_core::fence::Fence;
use vd_core::frame::{FramePlacement, transfer_motion};
use vd_core::geometry::{Boundary, ContainmentBand, RealmRegion};
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{EntityId, NodeId, SessionId, TickId, UniverseTick};
use vd_core::occupant::{EVA_SUIT, Suit};
use vd_core::placement::{MotionFn, PlacementBook};
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose, Tier, frame_for_realm};
use vd_harness::client::ScriptedClient;
use vd_harness::fabric::{FaultFabric, LinkPolicy, SentCopy};
use vd_harness::topology::Topology;
use vd_sim::io::MsgClass;
use vd_sim::io::mem::{MemHub, MemSpawner, MemStore};
use vd_sim::runtime::OutboundStagingCap;
use vd_tests::coast::{CoastLine, LegReading, SeamReading, Trace, row_pose, seam, truth_row};
use vd_tests::rigs::{
    BERTH_M, HULL_SHELL_M, PLANET, PLANET_AT_M, PLANET_SHELL_M, SYSTEM, SYSTEM_8_CENTRE_M,
    SYSTEM_8_SHELL_M, Stick, TICK_S, applied_count, boot_hull_cell, boot_hull_cell_with_store,
    boot_hull_rig, boot_planet_cell, boot_planet_cell_at, boot_planet_rig, crossed_to, fly_on,
    galaxy, head_of, held, hold_link, hull_body, hull_holders, live_region, loose_pose, metres,
    now_on, report, seed_loose, simulates_on, stats, steered, step_until, tick, with_client,
    with_client_on, world_of,
};
use vd_tests::{
    DEST, GALAXY, GALAXY_SEED, GATEWAY, HULL_NODE, HandOverCensus, HandOverSets, ORCH, RIG_TICK_HZ,
    RigD3, SHARD, SPARE, armed_crossing_redrive_budget, armed_request_ttl_ticks,
    armed_rows_life_ticks, crossing_requests_refused, dest_unreachable_resolutions,
    entity_head_node, hand_over_census, hand_over_sets, hull_crossing_cluster_and,
    hull_crossing_cluster_d3, hull_entity, hull_realm, live_saga_views, live_sagas, mesh_redial,
    mesh_redial_without_leases, p2_cluster_cohost, p2_cluster_planet_in_system_and,
    p2_cluster_planet_in_system_d3, plant_seed_neighbourhood_held, read_subject, realm_fence,
    rebuild_orchestrator_as, saga_states, start_shard, transient_refusals_on_orchestrator,
};
use vd_wire::channels::SubId;
use vd_wire::intershard::InterShardFlow;
use vd_wire::seams::directory::{DirectoryKey, DirectoryReply};

/// ★ THE LAW'S REACH FOR THE RIG'S WALKER (the step 1 plan's §3.48 item 1; G-REACH's first answer; ADDED after the second
/// run, §3.49). The rig's suit (push 40 m/s², top 2 m/s) and the human body (the legs: push 3 m/s², top 6 m/s; the jump
/// 2.906 m/s), at the cruise 2 m/s, with no pull, over the window of 20 steps of 0.05 s (1 s):
/// `(2 + min(40 × 1, max(6 − 2, 0)) + 2.906 + 0) × 1 = 8.906 m`.
const SUIT_WALKER_REACH_M: f64 = 8.906;
/// The same law for a player with no suit, thrown at 3 m/s with no pull (M3a): the legs are its one actuator,
/// `(3 + min(3 × 1, max(6 − 3, 0)) + 2.906 + 0) × 1 = 8.906 m`.
const THROWN_WALKER_REACH_M: f64 = 8.906;

// ── The reads: what a node holds, read off its own world (the harness's inspect surface carries no records) ──

/// Change the player's dot on `node` in place (its walker or its pose): the cell's fixture, before any crossing.
fn with_player(
    topo: &mut Topology,
    node: NodeId,
    entity: EntityId,
    f: impl FnOnce(&mut vd_sim::stub::Dot),
) {
    let mut dots = world_of(topo, node).resource_mut::<vd_sim::stub::Dots>();
    let dot = dots
        .0
        .values_mut()
        .find(|d| d.entity == entity)
        .expect("the node holds the player");
    f(dot);
}

/// The anchor of the copy that `node` registered for `entity` (the place where it crossed), if any. ★ F7-5: the entry
/// of the least node, where `node` keeps entries of more than one copy.
fn copy_anchor(topo: &mut Topology, node: NodeId, entity: EntityId) -> Option<LatticePos> {
    world_of(topo, node)
        .resource::<vd_sim::stub::GhostColliderRegistration>()
        .of(entity)
        .next()
        .map(|n| n.anchor)
}

fn copies_registered(topo: &mut Topology, node: NodeId) -> usize {
    world_of(topo, node)
        .resource::<vd_sim::stub::GhostColliderRegistration>()
        .0
        .len()
}

// ── The client: a player that holds its own stick ────────────────────────────────────────────────────────────

// ── The regions: each cell plants its own, with the sizes it states (no seed fixture decides them) ───────────

// ── M1, M2, M6: a player out and back by its own stick ──────────────────────────────────────────────────────

/// THE OUT-AND-BACK WALK (M1, M6): out of the source's realm by the stick, on until the copy goes, back by the stick.
fn out_and_back_after_the_copy_goes(
    label: &str,
    topo: &mut Topology,
    stick: &Stick,
    session: SessionId,
    subject: EntityId,
    far: NodeId,
) {
    let shipped = held(topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the source holds the player's records");

    // (a) OUT, by the stick.
    stick.set(1);
    let out = step_until(topo, 600, |t| crossed_to(t, far, subject));
    assert!(
        out.is_some(),
        "[{label}] (a) the crossing out commits within 600 ticks of the first stick: head {:?}, sagas {:?}",
        entity_head_node(topo, subject),
        saga_states(topo),
    );
    let promoted_at = now_on(topo, far);
    // (b) The records crossed bit for bit.
    assert_eq!(
        held(topo, far, subject).and_then(|h| h.records),
        Some(shipped.clone()),
        "[{label}] (b) the far node holds the records the source shipped, bit for bit",
    );
    // (c) The source keeps the copy, and the far node registered it.
    assert_eq!(
        held(topo, SHARD, subject).map(|h| h.copy),
        Some(true),
        "[{label}] (c) the source keeps the player's copy after the promote",
    );
    let anchor =
        copy_anchor(topo, far, subject).expect("the far node registers the copy at the promote");

    // (c) ON, until the copy goes.
    let gone = step_until(topo, 3_000, |t| {
        stats(t, far).ghost_band_exits >= 1 && stats(t, SHARD).ghost_despawns >= 1
    });
    let at = held(topo, far, subject).expect("the far node holds the player");
    let from_anchor_m = at.pose.pos.delta_m(anchor, at.pose.frame.tier()).length();
    let ticks = now_on(topo, far).0.saturating_sub(promoted_at.0);
    println!(
        "[{label}] reading: the copy went {ticks} ticks after the promote, the player {from_anchor_m:.4} m from the \
         place it crossed, at {:.4} m/s (band exits {}, deletes at the source {})",
        at.pose.vel.length(),
        stats(topo, far).ghost_band_exits,
        stats(topo, SHARD).ghost_despawns,
    );
    assert!(
        gone.is_some(),
        "[{label}] (c) within 3 000 ticks the far node counts one band exit and the source one delete",
    );
    assert_eq!(
        held(topo, SHARD, subject).map(|h| h.copy),
        None,
        "[{label}] (c) the source holds no copy after the delete",
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): part 3's claim. The copy goes only once the player is past
    // the law's reach for its own motion, here the rig's suit at its cruise (`SUIT_WALKER_REACH_M`).
    assert!(
        from_anchor_m > SUIT_WALKER_REACH_M,
        "[{label}] (c) the copy goes only past the law's reach ({SUIT_WALKER_REACH_M} m): it went at {from_anchor_m} m",
    );

    // (d) BACK, by the stick.
    let applied_before = applied_count(topo, SHARD, session);
    stick.set(-1);
    let back = step_until(topo, 600, |t| crossed_to(t, SHARD, subject));
    assert!(
        back.is_some(),
        "[{label}] (d) the return commits within 600 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(topo, subject),
        saga_states(topo),
    );
    assert_eq!(
        held(topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "[{label}] (d) the source holds the same records again, bit for bit",
    );
    let resumed = step_until(topo, 120, |t| {
        applied_count(t, SHARD, session) > applied_before
    });
    assert!(
        resumed.is_some(),
        "[{label}] (d) the source applies the player's input again",
    );
    let settled = step_until(topo, 600, |t| live_sagas(t) == 0);
    assert!(
        settled.is_some(),
        "[{label}] the sagas settle: {:?}",
        saga_states(topo)
    );
    println!(
        "[{label}] reading: after the return the far node keeps {} copy registration(s), the source {}",
        copies_registered(topo, far),
        copies_registered(topo, SHARD),
    );
}

#[test]
fn m1_a_player_walks_out_of_its_planet_and_back_after_its_copy_goes() {
    let fabric = FaultFabric::new(0x0051_9301, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_planet_cell(&fabric, &stick);
    out_and_back_after_the_copy_goes("M1", &mut topo, &stick, session, subject, DEST);
}

/// ★ THE CELL'S CONDITION (ADDED after the second run; the track's decision under PH30, the step 1 plan's §3.49): a
/// return lands on the copy where the seam's dead zone (the containment band's inset plus its outset, the walk a player
/// that turns back makes before it can enter again) is shorter than the player's reach. Here the dead zone is 4 m and
/// the reach 8.906 m (`SUIT_WALKER_REACH_M`). On a wider seam the copy goes first, and the return lands on a new dot, as
/// M1 (d) shows.
#[test]
fn m2_a_player_that_turns_back_at_its_promote_lands_on_its_copy() {
    let fabric = FaultFabric::new(0x0051_9302, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");

    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(out.is_some(), "the crossing out commits within 600 ticks");
    // At once: the stick turns back.
    stick.set(-1);
    let deletes_before = stats(&mut topo, SHARD).ghost_despawns;
    let landed_before = stats(&mut topo, SHARD).crossings_applied;
    // ★ ADDED after the second run (the step 1 plan's §3.49): the second run passed while the planet deleted the copy
    // before the return (deletes 0 → 1), so the return landed on a new dot and the cell did not test its claim. Each
    // event's tick is now read, and the claim is checked: the copy stays until the return's promote, and the return
    // lands on it.
    let mut deleted_at = None;
    let mut landed_at = None;
    let back = step_until(&mut topo, 600, |t| {
        let s = stats(t, SHARD);
        let n = now_on(t, SHARD).0;
        if deleted_at.is_none() && s.ghost_despawns > deletes_before {
            deleted_at = Some(n);
        }
        if landed_at.is_none() && s.crossings_applied > landed_before {
            landed_at = Some(n);
        }
        crossed_to(t, SHARD, subject)
    });
    println!(
        "[M2] reading: the return took {back:?} ticks; the planet deleted the copy at {deleted_at:?}, the return landed at \
         {landed_at:?}, its promote at {:?} (universe ticks)",
        back.map(|_| now_on(&mut topo, SHARD).0),
    );
    assert!(
        back.is_some(),
        "the return lands and its promote flips it within 600 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        (deleted_at, landed_at.is_some()),
        (None, true),
        "the copy stays until the return's promote, and the return lands on it",
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "the planet holds the same records again, bit for bit",
    );
    assert!(
        step_until(&mut topo, 600, |t| live_sagas(t) == 0).is_some(),
        "the sagas settle: {:?}",
        saga_states(&mut topo),
    );
}

// ── M3: a player with no suit ───────────────────────────────────────────────────────────────────────────────

/// Take the suit off the player and set its velocity (the cell's fixture: a player thrown with no suit).
fn throw_without_suit(
    topo: &mut Topology,
    subject: EntityId,
    place_m: Option<DVec3>,
    vel_mps: DVec3,
) {
    let now = now_on(topo, SHARD);
    with_player(topo, SHARD, subject, |dot| {
        dot.walker
            .as_mut()
            .expect("the player holds its state")
            .suit = None;
        if let Some(place) = place_m {
            dot.pose = StampedPose::at_rest(dot.pose.frame, place, now);
        }
        dot.pose.vel = vel_mps;
    });
}

#[test]
fn m3a_a_player_with_no_suit_coasts_across_the_seam_with_its_speed() {
    let fabric = FaultFabric::new(0x0051_9331, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let thrown = DVec3::new(0.0, 0.0, -3.0);
    throw_without_suit(&mut topo, subject, None, thrown);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");
    // (e) ★ ADDED (ruling PH44; the step 1 plan's §3.54): each tick notes each holder's statement and System 7's head
    // book, for the one check of a coast at the cell's end.
    let thrown_at = held(&mut topo, SHARD, subject)
        .expect("the planet holds the player")
        .pose
        .universe_tick;
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note("planet", player_statement(t, SHARD, subject));
        trace.note("S7", player_statement(t, DEST, subject));
        trace.note_book("S7 book", head_book(t, DEST, SYSTEM));
    };
    let mut trace = Trace::default();

    let out = step_until(&mut topo, 600, |t| {
        observe(t, &mut trace);
        crossed_to(t, DEST, subject)
    });
    assert!(
        out.is_some(),
        "the coast carries the player across the seam within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let far = held(&mut topo, DEST, subject).expect("the star system holds the player");
    assert_eq!(
        far.suit,
        Some(false),
        "the star system's walker wears no suit"
    );
    assert_eq!(
        far.records,
        Some(shipped.clone()),
        "the records with no suit crossed, bit for bit"
    );
    let anchor = copy_anchor(&mut topo, DEST, subject)
        .expect("the star system registers the copy at the promote");
    let exits_before = stats(&mut topo, DEST).ghost_band_exits;
    let mut speeds = Vec::new();
    let mut exit_m = None;
    for n in 0..600 {
        tick(&mut topo);
        observe(&mut topo, &mut trace);
        let now = held(&mut topo, DEST, subject).expect("the star system holds the player");
        if n < 40 {
            speeds.push(now.pose.vel);
        }
        if exit_m.is_none() && stats(&mut topo, DEST).ghost_band_exits > exits_before {
            exit_m = Some(now.pose.pos.delta_m(anchor, now.pose.frame.tier()).length());
        }
        if n >= 40 && exit_m.is_some() {
            break;
        }
    }
    assert_eq!(
        far.pose.vel, thrown,
        "the speed at the promote is the speed the planet shipped, bit for bit"
    );
    assert!(
        speeds.iter().all(|v| *v == thrown),
        "no pull acts, so the speed stays the same, bit for bit: {speeds:?}",
    );
    println!(
        "[M3a] reading: the records are {} bytes; the copy went at {exit_m:?} m from the place it crossed",
        shipped.len(),
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): part 3's claim for a player with no suit. Its copy goes, and
    // only once the player is past the law's reach for its own motion (`THROWN_WALKER_REACH_M`).
    let exit_m = exit_m.expect("the copy goes within 600 ticks of the promote");
    assert!(
        exit_m > THROWN_WALKER_REACH_M,
        "the copy goes only past the law's reach ({THROWN_WALKER_REACH_M} m): it went at {exit_m} m",
    );

    // (e) ★ ADDED (PH44; §3.54): the one check over the path, from the first statement after the throw's first step:
    // the planet's realm, then System 7 (through the planet's static row).
    let line0 = CoastLine::from_statement(
        trace
            .first_from("planet", thrown_at.0 + 1)
            .expect("the planet stepped the thrown player"),
        TICK_S,
    );
    let t1 = trace
        .first_from("S7", 0)
        .expect("System 7 states the player")
        .universe_tick;
    let line1 = line0.carried(
        t1,
        planet_rig_system(),
        &planet_rig_truth(t1, PLANET_AT_M),
        0,
    );
    assert_coast(
        &trace,
        "[M3a (e)]",
        &[
            line0.check_all(
                "[M3a (e)] T1/T2 the planet's realm",
                trace.statements("planet", thrown_at.0 + 1..),
            ),
            line1.check_all("[M3a (e)] T1/T2 System 7", trace.statements("S7", ..)),
            static_rows(
                &trace,
                "S7 book",
                planet_rig_planet(),
                |at| planet_rig_truth(at, PLANET_AT_M),
                "[M3a (e)] T4 the planet's rows in System 7",
            ),
        ],
        &[(
            "[M3a (e)] T3 out of the planet",
            seam_from(
                &trace,
                ("planet", "S7 book", "S7"),
                (record_of_a_walker(&mut topo, DEST, t1), t1),
            ),
        )],
    );
}

/// The pull of a body at `centre` (a point mass, `gm` in m³/s²): the field of the realm that holds the body.
fn pull_of(gm: f64, centre: DVec3) -> vd_core::law::FieldFn {
    vd_core::law::FieldFn(Arc::new(move |p: DVec3, _secs: f64| {
        let d = p - centre;
        let r2 = d.length_squared();
        -d * (gm / (r2 * r2.sqrt()))
    }))
}

#[test]
fn m3b_a_player_with_no_suit_falls_across_the_seam_by_the_bodys_pull() {
    // The planet's body: G·M 960 m³/s² at its centre. Thrown out at 8 m/s from 15 m, the player climbs to 30 m (past the
    // shell's outer edge, 22 m) and falls back.
    const GM: f64 = 960.0;
    let fabric = FaultFabric::new(0x0051_9332, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    // Each realm states the body's pull: the planet at its own centre, the star system at the place it authors for it.
    world_of(&mut topo, SHARD).insert_resource(vd_sim::stub::drive::RealmField(Some(pull_of(
        GM,
        DVec3::ZERO,
    ))));
    world_of(&mut topo, DEST).insert_resource(vd_sim::stub::drive::RealmField(Some(pull_of(
        GM,
        PLANET_AT_M,
    ))));
    throw_without_suit(
        &mut topo,
        subject,
        Some(DVec3::new(0.0, 0.0, -15.0)),
        DVec3::new(0.0, 0.0, -8.0),
    );

    // UP: the throw carries the player out.
    let up = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        up.is_some(),
        "the throw carries the player out of the planet: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let top = held(&mut topo, DEST, subject).expect("the star system holds the player");
    assert_eq!(
        top.suit,
        Some(false),
        "the star system's walker wears no suit"
    );
    let speed_at_up = top.pose.vel.length();

    // DOWN: the pull brings it back across the seam. The slowest speed on the star system is the top of the climb.
    let mut slowest = f64::INFINITY;
    let down = step_until(&mut topo, 1_200, |t| {
        if let Some(h) = held(t, DEST, subject).filter(|h| h.simulates) {
            slowest = slowest.min(h.pose.vel.length());
        }
        crossed_to(t, SHARD, subject)
    });
    assert!(
        down.is_some(),
        "the pull brings the player back into the planet: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let fell = held(&mut topo, SHARD, subject).expect("the planet holds the player");
    assert_eq!(fell.suit, Some(false), "the planet's walker wears no suit");
    let speed_at_down = fell.pose.vel.length();
    println!(
        "[M3b] reading: {speed_at_up:.6} m/s at the promote up, {slowest:.6} m/s at the slowest, {speed_at_down:.6} m/s \
         at the promote down, {:.4} m from the planet's centre",
        metres(&fell.pose).length(),
    );
    assert!(
        speed_at_down > slowest,
        "the player falls toward the body: {speed_at_down} m/s at the promote down against {slowest} m/s at the top",
    );
}

// ── M4: a player boards a hull by its suit; its stick flies the hull to the next star system ──────────────────

#[test]
fn m4_a_player_boards_a_hull_and_its_stick_flies_the_hull_to_the_next_system() {
    let fabric = FaultFabric::new(0x0051_9304, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("System 7 holds the player's records");
    let pushes_before = stats(&mut topo, SHARD).child_drive_received;

    // (a) BOARD: the player flies by its suit into the hull's shell.
    stick.set(1);
    let boarded = step_until(&mut topo, 600, |t| crossed_to(t, HULL_NODE, subject));
    assert!(
        boarded.is_some(),
        "(a) the boarding commits within 600 ticks of the first stick: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        held(&mut topo, HULL_NODE, subject).and_then(|h| h.records),
        Some(shipped),
        "(a) the ship shard holds the records System 7 shipped, the suit included, bit for bit",
    );

    // The stick flies the hull for one second, then the hull coasts.
    let mut head_moved = Vec::new();
    for _ in 0..20 {
        tick(&mut topo);
        let head = entity_head_node(&mut topo, subject);
        if head != Some(HULL_NODE) {
            head_moved.push(head);
        }
    }
    stick.set(0);
    // (b) The hull's push reaches System 7.
    let pushed = step_until(&mut topo, 200, |t| {
        stats(t, SHARD).child_drive_received > pushes_before
    });
    assert!(
        pushed.is_some(),
        "(b) the push of the hull under the player's stick reaches System 7",
    );

    // (c) OUT to the galaxy, IN to System 8.
    let mut galaxy_held = false;
    let mut hull_copies = 0_usize;
    let into_8 = step_until(&mut topo, 4_000, |t| {
        let head = entity_head_node(t, subject);
        if head != Some(HULL_NODE) {
            head_moved.push(head);
        }
        for node in [SHARD, GALAXY, DEST, HULL_NODE] {
            if world_of(t, node)
                .resource::<vd_sim::stub::GhostColliderRegistration>()
                .of(hull_entity())
                .next()
                .is_some()
            {
                hull_copies += 1;
            }
        }
        let holders = hull_holders(t);
        galaxy_held |= holders == vec![GALAXY];
        holders == vec![DEST]
    });
    assert!(
        into_8.is_some(),
        "(c) the hull leaves System 7 for the galaxy and enters System 8 within 4 000 ticks: holders {:?}",
        hull_holders(&mut topo),
    );
    assert!(galaxy_held, "(c) the galaxy held the hull on the way");
    assert_eq!(hull_copies, 0, "(d) no node registers a copy of the hull");
    assert_eq!(
        head_moved,
        Vec::<Option<NodeId>>::new(),
        "(e) the player's head stays on the ship shard while the hull crosses",
    );
    println!(
        "[M4] reading: the player's copy on System 7: {:?}; the ship shard registers it: {}; the ship shard's band \
         exits {}, skips {}",
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        copy_anchor(&mut topo, HULL_NODE, subject).is_some(),
        stats(&mut topo, HULL_NODE).ghost_band_exits,
        stats(&mut topo, HULL_NODE).ghost_feed_skipped,
    );
    // ★ ADDED after the second run (the step 1 plan's §3.49): the verdict on the boarded player's copy. The hull is in
    // System 8, so the copy that System 7's node keeps at the boarding place is near nothing of the player. The claim: once
    // its hull has left the star system, no node keeps a copy of the player there, and the ship shard registers none.
    // It was red until F8-16, as "the seam that left" (D-PHYS-1 (aaa)): a pilot was never stepped, so it stated no reach,
    // and the ship shard kept the copy's registration for ever. Now a player who arrives at the controls flies on until
    // the old picture has ended, then stands and states a reach of nought (§3.124, rule 4), so the watch ends the copy.
    assert_eq!(
        (
            held(&mut topo, SHARD, subject).map(|h| h.copy),
            copy_anchor(&mut topo, HULL_NODE, subject).is_some(),
        ),
        (None, false),
        "(f) after its hull left System 7, System 7's node keeps no copy of the player and the ship shard registers none",
    );
}

// ── PH44: the one check of a coast across every crossing (the step 1 plan's §3.54) ──────────────────────────

/// ★ A VELOCITY OFF THE nm/s GRID (§3.54): the seeds of M10, M11 and M12 and M14's hull move along each axis, mostly
/// along −Z.
const OFF_GRID_VEL: DVec3 = DVec3::new(0.012_345_678_9, -0.006_543_2, -3.000_001_7);

/// The hull's own frame.
fn hull_frame() -> FrameRef {
    FrameRef::ShipLocal {
        ship: hull_entity(),
    }
}

/// A realm's own frame.
fn frame_of(realm: RealmId) -> FrameRef {
    frame_for_realm(realm, None).expect("a seeded realm resolves a frame")
}

/// `realm`'s head book on `node`, if it published one: the book a hop converted through at its instant.
fn head_book(topo: &mut Topology, node: NodeId, realm: RealmId) -> Option<PlacementBook> {
    world_of(topo, node)
        .resource::<vd_sim::stub::Placements>()
        .0
        .head(realm)
        .cloned()
}

/// A player's statement on `node`: its pose where the node holds its records and does not keep it as a copy.
fn player_statement(topo: &mut Topology, node: NodeId, subject: EntityId) -> Option<StampedPose> {
    held(topo, node, subject)
        .filter(|h| !h.copy && h.records.is_some())
        .map(|h| h.pose)
}

/// Notes a loose thing's statement on each `(name, arriving name, node)`: under the name in any state, and under the
/// arriving name where it is a fresh arrival (the converted pose before its first step there).
fn note_loose(
    topo: &mut Topology,
    trace: &mut Trace,
    entity: EntityId,
    holders: &[(&'static str, &'static str, NodeId)],
) {
    for &(name, arriving, node) in holders {
        let held = world_of(topo, node)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&entity)
            .map(|t| {
                (
                    t.pose,
                    matches!(t.status, vd_sim::stub::TransientStatus::Arriving { .. }),
                )
            });
        trace.note(name, held.map(|(pose, _)| pose));
        trace.note(
            arriving,
            held.filter(|(_, fresh)| *fresh).map(|(pose, _)| pose),
        );
    }
}

/// THE GALAXY'S TRUTH BOOK at `at`, by the rig's own numbers: System 7 at the galaxy's centre, System 8 3 km down −Z.
fn galaxy_truth(at: UniverseTick) -> PlacementBook {
    let row = |m: DVec3| {
        truth_row(
            LatticePos::from_metres(m, Tier::Galaxy),
            DVec3::ZERO,
            DQuat::IDENTITY,
        )
    };
    PlacementBook::new(
        frame_of(galaxy()),
        at,
        vec![
            (frame_of(SYSTEM), row(DVec3::ZERO)),
            (frame_of(RealmId::System(8)), row(SYSTEM_8_CENTRE_M)),
        ],
    )
}

/// The hull's TRUE LINE in System 7's frame: at its berth, with `vel` and `facing` since `from` (the rig's adoption).
fn hull_line(vel: DVec3, facing: DQuat, from: UniverseTick) -> CoastLine {
    CoastLine::seeded(
        StampedPose {
            frame: frame_of(SYSTEM),
            pos: LatticePos::from_metres(BERTH_M, Tier::Fine),
            vel,
            orient: facing,
            universe_tick: from,
        },
        TICK_S,
    )
}

/// SYSTEM 7'S TRUTH BOOK at `at` in the hull rig: the hull's row from its true line.
fn system_7_truth(at: UniverseTick, hull: &CoastLine) -> PlacementBook {
    let truth = hull.truth_at(at);
    PlacementBook::new(
        frame_of(SYSTEM),
        at,
        vec![(hull_frame(), truth_row(truth.pos, truth.vel, truth.orient))],
    )
}

/// System 7's frame in the planet rig.
fn planet_rig_system() -> FrameRef {
    FrameRef::SystemSpace { system_seed: 7 }
}

/// The planet's frame in the planet rig.
fn planet_rig_planet() -> FrameRef {
    FrameRef::PlanetCentered { planet_seed: 7 }
}

/// SYSTEM 7'S TRUTH BOOK at `at` in the planet rig: the planet's centre at `planet_at_m`, a static row.
fn planet_rig_truth(at: UniverseTick, planet_at_m: DVec3) -> PlacementBook {
    PlacementBook::new(
        planet_rig_system(),
        at,
        vec![(
            planet_rig_planet(),
            truth_row(
                LatticePos::from_metres(planet_at_m, planet_rig_system().tier()),
                DVec3::ZERO,
                DQuat::IDENTITY,
            ),
        )],
    )
}

/// The hop's instant: the first fresh arrival noted under `arriving` at a stamp of `after` or later.
fn hop_at(trace: &Trace, arriving: &'static str, after: UniverseTick) -> UniverseTick {
    trace
        .first_from(arriving, after.0)
        .unwrap_or_else(|| {
            panic!("a fresh arrival is noted under {arriving:?} at or after {after:?}")
        })
        .universe_tick
}

/// T3 at the hop whose receiver states the thing first at `first_at` (§3.54): the `source`'s last statement at or
/// before `first_at` (the statement it shipped: its hop's instant `T`), mapped through the `author`'s head book at `T`,
/// against the `receiver`'s first statement, carried on over the gap. ★ CORRECTED after the first run (the step 1
/// plan's §3.55): the source's statement AT `first_at` holds for a loose thing only (the receiver notes its converted
/// pose before its first step, at `T`); a walker's receiver steps the gap in the tick it lands it, so its first
/// statement is later than `T`, and its source states nothing after `T`.
fn seam_at(
    trace: &Trace,
    names: (&'static str, &'static str, &'static str),
    first_at: UniverseTick,
) -> SeamReading {
    seam_from(trace, names, (first_at, first_at))
}

/// The tick of the record that a walker left with, where the computer `node` states the walker first at `first_at` and got no
/// arrival before: as many ticks before as its own steps over the gap. ★ CORRECTED with F8-16a (the step 1 plan's §3.124
/// item 2): the source steps the player on behind the record until it hears the order to demote, so its last statement holds
/// writes that the record does not. The check read that last one and counted the receiver's writes behind it alone, two too
/// few, and one run passed that bound by a fiftieth.
fn record_of_a_walker(topo: &mut Topology, node: NodeId, first_at: UniverseTick) -> UniverseTick {
    UniverseTick(first_at.0 - stats(topo, node).arrival_gap_ticks_max)
}

/// [`seam_at`] from the `source`'s last statement at or before the tick `record` to the `receiver`'s first one at `first_at`.
fn seam_from(
    trace: &Trace,
    (source, author, receiver): (&'static str, &'static str, &'static str),
    (record, first_at): (UniverseTick, UniverseTick),
) -> SeamReading {
    let first = trace
        .at(receiver, first_at.0)
        .unwrap_or_else(|| panic!("{receiver} holds a statement at {first_at:?}"));
    let from = *trace
        .statements(source, ..=record.0)
        .last()
        .unwrap_or_else(|| panic!("{source} holds a statement at or before {record:?}"));
    let book = trace.book(author, from.universe_tick.0).unwrap_or_else(|| {
        panic!(
            "{author} holds a head book at the hop's instant {:?}",
            from.universe_tick
        )
    });
    seam(&from, book, &first, TICK_S)
}

/// T4 for a static row (§3.54): `author`'s row of `frame` at each instant, against the truth book's row (no write
/// makes a static row, so the bound is the double's own rounding).
fn static_rows(
    trace: &Trace,
    author: &'static str,
    frame: FrameRef,
    truth: impl Fn(UniverseTick) -> PlacementBook,
    label: &str,
) -> LegReading {
    let rows = trace.rows(author, frame);
    let first = rows
        .first()
        .unwrap_or_else(|| panic!("{author} states a row of {frame:?}"));
    let truth_pose =
        row_pose(&truth(first.universe_tick), frame).expect("the truth book holds the row");
    CoastLine::from_statement(truth_pose, TICK_S).check_all(label, rows.iter())
}

/// THE READINGS OF A PATH, printed before any assert (a red cell shows every leg's numbers), then each asserted.
fn assert_coast(trace: &Trace, cell: &str, legs: &[LegReading], seams: &[(&str, SeamReading)]) {
    let holders = trace.holders();
    let t6 = format!("{cell} T6 one holder at each tick");
    for leg in legs {
        println!("{}", leg.line());
    }
    for (label, reading) in seams {
        println!("{}", reading.line(label));
    }
    println!("{}", holders.line(&t6));
    for leg in legs {
        leg.assert_within();
    }
    for (label, reading) in seams {
        reading.assert_within(label);
    }
    holders.assert_one(&t6);
}

/// ★ T6 (ADDED after the run; the step 1 plan's §3.55): the holders at this tick, read by HR2's two per-tick laws over
/// every node's report ([`Trace::note_holders`]).
fn note_holders(topo: &mut Topology, trace: &mut Trace) {
    let at = now_on(topo, SHARD);
    let reports = topo.inspect_all();
    trace.note_holders(at, &reports);
}

// ── M5: a loose thing coasts out of the hull into its star system and on into the galaxy ─────────────────────

#[test]
fn m5_a_loose_thing_coasts_out_of_a_hull_into_its_star_system_and_on_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9305, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let debris = EntityId::pack(EntityKind::Debris, HULL_NODE.0 as u32, 1, 0);
    let hull_frame = FrameRef::ShipLocal {
        ship: hull_entity(),
    };
    let start_m = DVec3::new(0.0, 0.0, -5.0);
    let vel = DVec3::new(0.0, 0.0, -3.0);
    let fence = realm_fence(&mut topo, hull_realm());
    let seeded_at = now_on(&mut topo, HULL_NODE);
    let pose = StampedPose {
        vel,
        ..StampedPose::at_rest(hull_frame, start_m, seeded_at)
    };
    world_of(&mut topo, HULL_NODE)
        .resource_mut::<vd_sim::stub::OwnedTransients>()
        .0
        .insert(
            debris,
            vd_sim::stub::Transient {
                pose,
                anchor_fence: fence,
                status: vd_sim::stub::TransientStatus::Held { outbound: None },
                prev_at: pose.universe_tick,
                prev_offset: pose.pos,
                stay: vd_wire::intershard::GENESIS_STAY,
            },
        );

    let copies = |t: &mut Topology| {
        [SHARD, GALAXY, DEST, HULL_NODE]
            .into_iter()
            .map(|node| {
                usize::from(
                    world_of(t, node)
                        .resource::<vd_sim::stub::GhostColliderRegistration>()
                        .of(debris)
                        .next()
                        .is_some(),
                )
            })
            .sum::<usize>()
    };
    // (e) ★ ADDED (ruling PH44; the step 1 plan's §3.54): the one check of a coast over the whole path. Each tick notes
    // each holder's statement and each author's head book.
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            debris,
            &[
                ("hull", "hull arriving", HULL_NODE),
                ("S7", "S7 arriving", SHARD),
                ("galaxy", "galaxy arriving", GALAXY),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);

    // (a) OUT of the hull, into System 7. The ship shard's place of it is kept at each tick, by the pose's own stamp.
    let mut in_hull: BTreeMap<u64, DVec3> = BTreeMap::new();
    let into_7 = step_until(&mut topo, 600, |t| {
        observe(t, &mut trace);
        if let Some(p) = loose_pose(t, HULL_NODE, debris) {
            in_hull.insert(p.universe_tick.0, metres(&p));
        }
        loose_pose(t, SHARD, debris).is_some()
    });
    assert!(
        into_7.is_some(),
        "(a) System 7 holds the loose thing within 600 ticks: on the ship shard {:?}",
        loose_pose(&mut topo, HULL_NODE, debris),
    );
    // (a′) ★ ADDED after the second run (the step 1 plan's §3.49; this tolerance written before its run): THE SEAM'S OWN
    // STEP. Each frame's place is read off the true line (the hull's frame: the start plus the coast; System 7: the berth
    // plus that). At System 7's first stamp, its offset from the line is within one step's grid bound (0.5 µm on each
    // axis) of the ship shard's offset at the same stamp; where the ship shard holds no sample at that stamp, the bound
    // grows by 0.5 µm a step from its last sample before it.
    let first_7 = loose_pose(&mut topo, SHARD, debris).expect("System 7 holds the loose thing");
    let s7 = first_7.universe_tick.0;
    let (sh, hull_m) = in_hull
        .range(..=s7)
        .next_back()
        .map(|(s, m)| (*s, *m))
        .expect("the ship shard held the loose thing before System 7 did");
    #[allow(clippy::cast_precision_loss)]
    let line = |s: u64| start_m + vel * ((s - seeded_at.0) as f64 * TICK_S);
    let seam_m = ((metres(&first_7) - BERTH_M - line(s7)) - (hull_m - line(sh)))
        .abs()
        .max_element();
    // ★ CORRECTED (PH44; the step 1 plan's §3.55): the bound through the one count of writes every coast check reads,
    // the value unchanged (0.5 µm a write).
    let seam_bound_m = vd_core::law::record_drift_bound_m(1 + s7 - sh);
    println!(
        "[M5] reading: the seam's own step {:.4} µm (System 7's first stamp {s7}, the ship shard's sample at {sh}; the \
         bound {:.4} µm)",
        seam_m * 1.0e6,
        seam_bound_m * 1.0e6,
    );
    assert!(
        seam_m <= seam_bound_m,
        "(a′) the seam adds no step past one step's grid bound: {seam_m} m against {seam_bound_m} m",
    );
    // (b) Its place is the berth plus its own coast, and its velocity the seeded one, at every tick in System 7.
    let mut worst_m = 0.0_f64;
    let mut speeds_off = Vec::new();
    let mut ticks_in_7 = 0;
    // ★ CORRECTED after the first run (the step 1 plan's §3.49): the first run held the place to 1 µm and FAILED as
    // written (31.75 µm at the 157th step). The cause is the record's grid, which rounds a steady step one way (0.2 µm a
    // step at 3 m/s, the same in the hull's frame and in System 7; the hull stays at its berth bit for bit). PH40 kept
    // that grid's bound as the claim for a coasting thing: at most 0.5 µm a step off its true line on each axis. The
    // check is now that claim, at each sampled step.
    let mut worst_share = 0.0_f64;
    for _ in 0..40 {
        let Some(at) = loose_pose(&mut topo, SHARD, debris) else {
            break;
        };
        ticks_in_7 += 1;
        let steps = at.universe_tick.0 - seeded_at.0;
        #[allow(clippy::cast_precision_loss)]
        let since_s = steps as f64 * TICK_S;
        let expected = BERTH_M + start_m + vel * since_s;
        let off_m = (metres(&at) - expected).abs().max_element();
        worst_m = worst_m.max(off_m);
        // ★ CORRECTED (PH44; §3.55): the same bound through the one count of writes, the value unchanged.
        let bound_m = vd_core::law::record_drift_bound_m(steps);
        worst_share = worst_share.max(off_m / bound_m);
        if at.vel != vel {
            speeds_off.push(at.vel);
        }
        tick(&mut topo);
        observe(&mut topo, &mut trace);
    }
    println!(
        "[M5] reading: in System 7 for {ticks_in_7} sampled ticks, the place at most {:.3} µm off the berth plus the \
         coast, at most {:.3} of the grid's bound",
        worst_m * 1.0e6,
        worst_share,
    );
    assert!(
        worst_share <= 1.0,
        "(b) the place in System 7 is the berth plus the coast within the grid's bound (PH40: 0.5 µm a step on each \
         axis): at most {worst_m} m, {worst_share} of the bound"
    );
    assert_eq!(
        speeds_off,
        Vec::<DVec3>::new(),
        "(b) the velocity is the seeded one, bit for bit"
    );
    assert_eq!(copies(&mut topo), 0, "(c) no node registers a copy of it");

    // (d) ON into the galaxy.
    let into_galaxy = step_until(&mut topo, 4_000, |t| {
        observe(t, &mut trace);
        loose_pose(t, GALAXY, debris).is_some()
    });
    assert!(
        into_galaxy.is_some(),
        "(d) the galaxy holds the loose thing within 4 000 ticks: in System 7 {:?}",
        loose_pose(&mut topo, SHARD, debris),
    );
    let in_galaxy = loose_pose(&mut topo, GALAXY, debris).expect("the galaxy holds it");
    assert_eq!(
        in_galaxy.vel, vel,
        "(d) the velocity in the galaxy is the seeded one, bit for bit"
    );
    assert_eq!(copies(&mut topo), 0, "(c) no node registers a copy of it");

    // (e) ★ ADDED (PH44; §3.54): 40 ticks in the galaxy, then the one check over the path: the hull's realm, System 7
    // (through the still hull's row), and the galaxy (through System 7's static row, a tier change).
    for _ in 0..40 {
        tick(&mut topo);
        observe(&mut topo, &mut trace);
    }
    let still_hull = hull_line(DVec3::ZERO, DQuat::IDENTITY, UniverseTick(0));
    let t1 = hop_at(&trace, "S7 arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "galaxy arriving", t1);
    let line0 = CoastLine::seeded(pose, TICK_S);
    let line1 = line0.carried(
        t1,
        frame_of(SYSTEM),
        &system_7_truth(t1, &still_hull),
        still_hull.writes(t1),
    );
    let line2 = line1.carried(t2, frame_of(galaxy()), &galaxy_truth(t2), 0);
    let hull_rows = trace.rows("S7 book", hull_frame);
    assert_coast(
        &trace,
        "[M5 (e)]",
        &[
            line0.check_all(
                "[M5 (e)] T1/T2 the hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line1.check_all("[M5 (e)] T1/T2 System 7", trace.statements("S7", ..)),
            line2.check_all("[M5 (e)] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            still_hull.check_all("[M5 (e)] T4 the hull's rows in System 7", hull_rows.iter()),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M5 (e)] T4 System 7's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M5 (e)] T3 out of the hull",
                seam_at(&trace, ("hull", "S7 book", "S7"), t1),
            ),
            (
                "[M5 (e)] T3 into the galaxy",
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t2),
            ),
        ],
    );
}

// ── M10–M14: the one check of a coast on new paths (ruling PH44; the step 1 plan's §3.54) ─────────────────────

/// Step `max` ticks at most until `cond`, noting each tick; panics with `what` past the budget (T5).
fn hop_within(
    topo: &mut Topology,
    trace: &mut Trace,
    observe: &dyn Fn(&mut Topology, &mut Trace),
    max: u64,
    what: &str,
    mut cond: impl FnMut(&mut Topology, &Trace) -> bool,
) -> u64 {
    let took = step_until(topo, max, |t| {
        observe(t, trace);
        cond(t, trace)
    });
    took.unwrap_or_else(|| panic!("T5: {what} within {max} ticks"))
}

/// Step `n` ticks, noting each.
fn note_ticks(
    topo: &mut Topology,
    trace: &mut Trace,
    observe: &dyn Fn(&mut Topology, &mut Trace),
    n: u32,
) {
    for _ in 0..n {
        tick(topo);
        observe(topo, trace);
    }
}

#[test]
fn m10_a_loose_thing_passes_through_a_berthed_hull_and_on_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9310, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let thing = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        SHARD,
        SYSTEM,
        thing,
        frame_of(SYSTEM),
        DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37),
        OFF_GRID_VEL,
    );
    // ★ A READING OF T6's CAUSE (ADDED after the run; §3.55): each change of System 7's state of the thing, with the
    // clock's tick. Two hand-overs from System 7 at one realm fence show one batch id.
    let s7_states = std::cell::RefCell::new(Vec::<(u64, String)>::new());
    let s7_states_ref = &s7_states;
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("S7", "S7 arriving", SHARD),
                ("hull", "hull arriving", HULL_NODE),
                ("galaxy", "galaxy arriving", GALAXY),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
        let state = world_of(t, SHARD)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&thing)
            .map_or_else(|| "none".to_owned(), |x| format!("{:?}", x.status));
        let at = now_on(t, SHARD).0;
        let mut states = s7_states_ref.borrow_mut();
        if states.last().map(|(_, last)| last) != Some(&state) {
            states.push((at, state));
        }
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: into the hull (600 ticks), out of it (600), into the galaxy (4 000), and 40 ticks there.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the ship's shard holds the thing",
        |t, _| loose_pose(t, HULL_NODE, thing).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing again",
        |_, tr| tr.first_from("S7 arriving", 0).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        4_000,
        "the galaxy holds the thing",
        |t, _| loose_pose(t, GALAXY, thing).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);
    for (at, state) in s7_states.borrow().iter() {
        println!("[M10] reading: System 7's state of the thing from tick {at}: {state}");
    }
    let still_hull = hull_line(DVec3::ZERO, DQuat::IDENTITY, UniverseTick(0));
    let t1 = hop_at(&trace, "hull arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "S7 arriving", t1);
    let t3 = hop_at(&trace, "galaxy arriving", t2);
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(
        t1,
        hull_frame(),
        &system_7_truth(t1, &still_hull),
        still_hull.writes(t1),
    );
    let line2 = line1.carried(
        t2,
        frame_of(SYSTEM),
        &system_7_truth(t2, &still_hull),
        still_hull.writes(t2),
    );
    let line3 = line2.carried(t3, frame_of(galaxy()), &galaxy_truth(t3), 0);
    let hull_rows = trace.rows("S7 book", hull_frame());
    assert_coast(
        &trace,
        "[M10]",
        &[
            line0.check_all(
                "[M10] T1/T2 System 7, before the hull",
                trace.statements("S7", ..t2.0),
            ),
            line1.check_all(
                "[M10] T1/T2 the hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line2.check_all(
                "[M10] T1/T2 System 7, after the hull",
                trace.statements("S7", t2.0..),
            ),
            line3.check_all("[M10] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            still_hull.check_all("[M10] T4 the hull's rows in System 7", hull_rows.iter()),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M10] T4 System 7's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M10] T3 into the hull",
                seam_at(&trace, ("S7", "S7 book", "hull"), t1),
            ),
            (
                "[M10] T3 out of the hull",
                seam_at(&trace, ("hull", "S7 book", "S7"), t2),
            ),
            (
                "[M10] T3 into the galaxy",
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t3),
            ),
        ],
    );
}

/// System 7 adopts the hull again at its berth, with `vel` and `facing` (the facing on its grid): the cell's fixture.
/// The instant the record speaks at, and the hull's true line from it. ★ CORRECTED after the first run (the step 1
/// plan's §3.55): the record speaks at the writer's last pass (the next pass steps it one step a tick from there), and
/// that pass ran one tick before the clock that `now_on` reads between ticks (RUN: the head book's instant is that
/// clock less one; the cause, that a shard takes the clock's word late in its tick, is read from the order record's
/// example, not measured). The first form took the clock's tick and put the true line one step behind the rows. And the
/// speed may stand off its grid (M14's does): the seed's write counts it; only the facing must stand on its grid, as
/// the truth's row reads it.
fn move_the_hull(topo: &mut Topology, vel: DVec3, facing: DQuat) -> (UniverseTick, CoastLine) {
    let berth = LatticePos::from_metres(BERTH_M, Tier::Fine);
    let record =
        vd_sim::stub::authored::AuthoredMotion::new(berth, vel, facing, DVec3::ZERO, Tier::Fine);
    assert_eq!(
        record.orient(),
        facing,
        "the rig's facing stands on the record's grid",
    );
    let at = head_book(topo, SHARD, SYSTEM)
        .expect("System 7 publishes its head book")
        .at();
    world_of(topo, SHARD)
        .resource_mut::<vd_sim::stub::authored::MovingChildren>()
        .adopt(hull_realm(), record, at);
    (at, hull_line(vel, facing, at))
}

/// A facing of 30° about (0.3, 1, 0.2), written onto the facing's grid: one write leaves it as it is.
fn turned_facing() -> DQuat {
    let turn = DQuat::from_axis_angle(DVec3::new(0.3, 1.0, 0.2).normalize(), 30_f64.to_radians());
    let on_grid = vd_sim::stub::authored::AuthoredMotion::new(
        LatticePos::ORIGIN,
        DVec3::ZERO,
        turn,
        DVec3::ZERO,
        Tier::Fine,
    )
    .orient();
    assert_ne!(on_grid, DQuat::IDENTITY, "the facing is turned");
    on_grid
}

#[test]
fn m11_a_loose_thing_leaves_a_moving_turned_hull_into_its_star_system() {
    let fabric = FaultFabric::new(0x0051_9311, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 1_000.0, true);
    let (moved_at, hull) = move_the_hull(&mut topo, DVec3::new(1.0, 0.5, -0.7), turned_facing());
    let skew_before = stats(&mut topo, SHARD).placement_skew_clamped;
    let thing = EntityId::pack(EntityKind::Debris, HULL_NODE.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        HULL_NODE,
        hull_realm(),
        thing,
        hull_frame(),
        DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37),
        OFF_GRID_VEL,
    );
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("hull", "hull arriving", HULL_NODE),
                ("S7", "S7 arriving", SHARD),
            ],
        );
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: out of the moving hull (600 ticks), and 40 ticks in System 7.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing",
        |t, _| loose_pose(t, SHARD, thing).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);
    println!(
        "[M11] reading: System 7's placement_skew_clamped {skew_before} before, {} after",
        stats(&mut topo, SHARD).placement_skew_clamped,
    );

    let t1 = hop_at(&trace, "S7 arriving", UniverseTick(0));
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(
        t1,
        frame_of(SYSTEM),
        &system_7_truth(t1, &hull),
        hull.writes(t1),
    );
    // The rows from the first pass after the adoption (the book of the adoption's own tick is older than it).
    let hull_rows: Vec<StampedPose> = trace
        .rows("S7 book", hull_frame())
        .into_iter()
        .filter(|row| row.universe_tick > moved_at)
        .collect();
    assert_coast(
        &trace,
        "[M11]",
        &[
            line0.check_all(
                "[M11] T1/T2 the moving, turned hull's realm (the ship's shard)",
                trace.statements("hull", ..),
            ),
            line1.check_all("[M11] T1/T2 System 7 (turned)", trace.statements("S7", ..)),
            hull.check_all(
                "[M11] T4 the moving hull's rows in System 7",
                hull_rows.iter(),
            ),
        ],
        &[(
            "[M11] T3 out of the moving, turned hull",
            seam_at(&trace, ("hull", "S7 book", "S7"), t1),
        )],
    );
}

/// M12's planet: its centre off the cell's corner in System 7's frame (§3.54).
const PLANET_OFF_CELL_M: DVec3 = DVec3::new(2_000.000_123_4, -0.000_045_6, 0.000_078_9);

#[test]
fn m12_a_loose_thing_passes_through_a_planets_realm_whose_centre_is_off_the_grid() {
    let fabric = FaultFabric::new(0x0051_9312, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_planet_cell_at(&fabric, &stick, PLANET_OFF_CELL_M);
    let thing = EntityId::pack(EntityKind::Debris, DEST.0 as u32, 1, 0);
    let seed = seed_loose(
        &mut topo,
        DEST,
        SYSTEM,
        thing,
        planet_rig_system(),
        PLANET_OFF_CELL_M + DVec3::new(0.000_123_4, -0.000_045_6, 30.000_000_37),
        OFF_GRID_VEL,
    );
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            thing,
            &[
                ("S7", "S7 arriving", DEST),
                ("planet", "planet arriving", SHARD),
            ],
        );
        trace.note_book("S7 book", head_book(t, DEST, SYSTEM));
    };
    let mut trace = Trace::default();
    observe(&mut topo, &mut trace);
    // T5: into the planet's realm (600 ticks), out of it (600), and 40 ticks in System 7.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the planet's shard holds the thing",
        |t, _| loose_pose(t, SHARD, thing).is_some(),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "System 7 holds the thing again",
        |_, tr| tr.first_from("S7 arriving", 0).is_some(),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);

    let truth = |at: UniverseTick| planet_rig_truth(at, PLANET_OFF_CELL_M);
    let t1 = hop_at(&trace, "planet arriving", UniverseTick(0));
    let t2 = hop_at(&trace, "S7 arriving", t1);
    let line0 = CoastLine::seeded(seed, TICK_S);
    let line1 = line0.carried(t1, planet_rig_planet(), &truth(t1), 0);
    let line2 = line1.carried(t2, planet_rig_system(), &truth(t2), 0);
    assert_coast(
        &trace,
        "[M12]",
        &[
            line0.check_all(
                "[M12] T1/T2 System 7, before the planet",
                trace.statements("S7", ..t2.0),
            ),
            line1.check_all(
                "[M12] T1/T2 the planet's realm",
                trace.statements("planet", ..),
            ),
            line2.check_all(
                "[M12] T1/T2 System 7, after the planet",
                trace.statements("S7", t2.0..),
            ),
            static_rows(
                &trace,
                "S7 book",
                planet_rig_planet(),
                truth,
                "[M12] T4 the planet's rows in System 7 (off the grid)",
            ),
        ],
        &[
            (
                "[M12] T3 into the planet",
                seam_at(&trace, ("S7", "S7 book", "planet"), t1),
            ),
            (
                "[M12] T3 out of the planet",
                seam_at(&trace, ("planet", "S7 book", "S7"), t2),
            ),
        ],
    );
}

#[test]
fn m13_a_player_with_no_suit_coasts_through_the_galaxy_into_the_next_star_system() {
    let fabric = FaultFabric::new(0x0051_9313, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, false);
    // ★ CORRECTED after the second run (the step 1 plan's §3.55): the speed off the grid on each axis. The design's
    // (0, 0, −20) m/s steps exactly 1 m a tick (1 024 whole cells), so its legs could show no drift at all.
    throw_without_suit(
        &mut topo,
        subject,
        Some(DVec3::new(0.000_123_4, -0.000_045_6, -5.000_000_37)),
        DVec3::new(0.012_345_678_9, -0.006_543_2, -20.000_001_7),
    );
    let thrown_at = now_on(&mut topo, SHARD);
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note("S7", player_statement(t, SHARD, subject));
        trace.note("galaxy", player_statement(t, GALAXY, subject));
        trace.note("S8", player_statement(t, DEST, subject));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    // T5: into the galaxy (600 ticks), into System 8 (2 600), and 40 ticks there.
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        600,
        "the galaxy takes the player",
        |t, _| crossed_to(t, GALAXY, subject),
    );
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        2_600,
        "System 8 takes the player",
        |t, _| crossed_to(t, DEST, subject),
    );
    note_ticks(&mut topo, &mut trace, &observe, 40);

    let line0 = CoastLine::from_statement(
        trace
            .first_from("S7", thrown_at.0 + 1)
            .expect("System 7 stepped the thrown player"),
        TICK_S,
    );
    let t1 = trace
        .first_from("galaxy", 0)
        .expect("the galaxy states the player")
        .universe_tick;
    let t2 = trace
        .first_from("S8", 0)
        .expect("System 8 states the player")
        .universe_tick;
    let line1 = line0.carried(t1, frame_of(galaxy()), &galaxy_truth(t1), 0);
    let line2 = line1.carried(t2, frame_of(RealmId::System(8)), &galaxy_truth(t2), 0);
    assert_coast(
        &trace,
        "[M13]",
        &[
            line0.check_all(
                "[M13] T1/T2 System 7",
                trace.statements("S7", thrown_at.0 + 1..),
            ),
            line1.check_all("[M13] T1/T2 the galaxy", trace.statements("galaxy", ..)),
            line2.check_all("[M13] T1/T2 System 8", trace.statements("S8", ..)),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M13] T4 System 7's rows in the galaxy",
            ),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(RealmId::System(8)),
                galaxy_truth,
                "[M13] T4 System 8's rows in the galaxy",
            ),
        ],
        &[
            (
                "[M13] T3 into the galaxy",
                seam_from(
                    &trace,
                    ("S7", "galaxy book", "galaxy"),
                    (record_of_a_walker(&mut topo, GALAXY, t1), t1),
                ),
            ),
            (
                "[M13] T3 into System 8",
                seam_from(
                    &trace,
                    ("galaxy", "galaxy book", "S8"),
                    (record_of_a_walker(&mut topo, DEST, t2), t2),
                ),
            ),
        ],
    );
}

#[test]
fn m14_a_hull_with_no_one_aboard_coasts_out_of_its_star_system_into_the_galaxy() {
    let fabric = FaultFabric::new(0x0051_9314, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let (moved_at, hull) = move_the_hull(&mut topo, OFF_GRID_VEL, DQuat::IDENTITY);
    let gap_before = stats(&mut topo, GALAXY).arrival_gap_ticks_max;
    let skew_before = stats(&mut topo, GALAXY).placement_skew_clamped;
    let observe = |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        trace.note_book("S7 book", head_book(t, SHARD, SYSTEM));
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
    };
    let mut trace = Trace::default();
    // T5: into the galaxy (2 000 ticks), and 40 ticks of rows there. The adoption's pass is noted as it happens: the
    // catch-up steps the record to the writer's last pass of the tick it lands in (its head book's instant then).
    let mut adopted_at = None;
    hop_within(
        &mut topo,
        &mut trace,
        &observe,
        2_000,
        "the galaxy adopts the hull",
        |t, _| {
            let moves = world_of(t, GALAXY)
                .resource::<vd_sim::stub::authored::MovingChildren>()
                .moves(hull_realm());
            if moves && adopted_at.is_none() {
                adopted_at = head_book(t, GALAXY, galaxy()).map(|book| book.at());
            }
            moves
        },
    );
    note_ticks(&mut topo, &mut trace, &observe, 41);
    let gap = stats(&mut topo, GALAXY).arrival_gap_ticks_max;
    println!(
        "[M14] reading: the galaxy adopted the hull at its pass {adopted_at:?} after a gap of {gap} ticks (the stat \
         {gap_before} before); the galaxy's placement_skew_clamped {skew_before} before, {} after",
        stats(&mut topo, GALAXY).placement_skew_clamped,
    );

    let in_7: Vec<StampedPose> = trace
        .rows("S7 book", hull_frame())
        .into_iter()
        .filter(|row| row.universe_tick > moved_at)
        .collect();
    let in_galaxy = trace.rows("galaxy book", hull_frame());
    let first = *in_galaxy.first().expect("the galaxy states the hull's row");
    // The hop's instant (§3.54 T3): the adoption's pass less its gap, where the stat was nought before the hop.
    let hop = adopted_at
        .filter(|_| gap_before == 0)
        .map(|at| UniverseTick(at.0 - gap));
    let line1 = hull.carried(
        hop.unwrap_or(UniverseTick(first.universe_tick.0 - 1)),
        frame_of(galaxy()),
        &galaxy_truth(hop.unwrap_or(UniverseTick(first.universe_tick.0 - 1))),
        0,
    );
    let mut seams = Vec::new();
    match hop {
        Some(at) => {
            let from = in_7
                .iter()
                .find(|row| row.universe_tick == at)
                .expect("System 7 states the hull's row at the hop's instant");
            let book = trace
                .book("galaxy book", at.0)
                .expect("the galaxy's head book at the hop's instant");
            seams.push(("[M14] T3 into the galaxy", seam(from, book, &first, TICK_S)));
        }
        None => println!(
            "[M14] T3 NOT CHECKED: the hop's instant is not known (the gap's stat was {gap_before} before)"
        ),
    }
    assert_coast(
        &trace,
        "[M14]",
        &[
            hull.check_all("[M14] T1/T2 the hull's rows in System 7", in_7.iter()),
            line1.check_all(
                "[M14] T1/T2 the hull's rows in the galaxy",
                in_galaxy.iter(),
            ),
            static_rows(
                &trace,
                "galaxy book",
                frame_of(SYSTEM),
                galaxy_truth,
                "[M14] T4 System 7's rows in the galaxy",
            ),
        ],
        &seams,
    );
    // ★ T6 FOR A CARRIER (ADDED after the run; the step 1 plan's §3.55): one parent states the hull's row at each
    // instant (SL1: the parent is the only writer).
    let one_parent = trace.row_authors(&["S7 book", "galaxy book"], hull_frame());
    let label = "[M14] T6 one parent states the hull's row at each instant";
    println!("{}", one_parent.line(label));
    one_parent.assert_one(label);
}

// ── M6: a player out of its star system into the galaxy and back (real profiles) ─────────────────────────────

#[test]
fn m6_a_player_walks_out_of_its_star_system_into_the_galaxy_and_back_after_its_copy_goes() {
    let fabric = FaultFabric::new(0x0051_9306, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_hull_cell(&fabric, &stick, 20.0, false);
    out_and_back_after_the_copy_goes("M6", &mut topo, &stick, session, subject, GALAXY);
}

// ── M7: the control — a crossing inside one node makes no copy ──────────────────────────────────────────────

#[test]
fn m7_a_crossing_inside_one_node_makes_no_copy() {
    let fabric = FaultFabric::new(0x0051_9307, 2);
    let mut topo = p2_cluster_cohost(&fabric, 8);
    // Movement[1] drives the player along +X, toward the co-hosted Planet 7 (the one-node walk test's own stick).
    let stick = Stick::default();
    stick.set(1);
    topo.add_node(Box::new(steered(&fabric, &stick, 1)));
    let ready = step_until(&mut topo, 150, |t| {
        let r = t.inspect_all();
        report(&r, SHARD)
            .held_realms
            .iter()
            .any(|(realm, _)| *realm == PLANET)
            && !report(&r, SHARD).held_entities.is_empty()
    });
    assert!(
        ready.is_some(),
        "the node holds Planet 7 and the logged-in player"
    );
    let held_realms = BTreeSet::from([SYSTEM, PLANET, RealmId::Area(7)]);
    plant_seed_neighbourhood_held(&mut topo, SHARD, 0, &held_realms);
    let (_session, subject, _) = read_subject(&mut topo);

    let mut registered = 0_usize;
    let mut crossed_at: Option<u64> = None;
    for n in 0..600_u64 {
        tick(&mut topo);
        registered += copies_registered(&mut topo, SHARD);
        if crossed_at.is_none() && report(&topo.inspect_all(), ORCH).crossings_started >= 1 {
            crossed_at = Some(n);
        }
        if crossed_at.is_some_and(|t0| n - t0 >= 60) {
            break;
        }
    }
    assert!(
        crossed_at.is_some(),
        "the player's stick carried it across a seam inside the node"
    );
    assert_eq!(
        entity_head_node(&mut topo, subject),
        Some(SHARD),
        "the crossing stayed on the node"
    );
    assert_eq!(registered, 0, "no copy registration is made on the node");
    let s = stats(&mut topo, SHARD);
    assert_eq!(
        (s.ghost_band_exits, s.ghost_despawns, s.ghost_feed_skipped),
        (0, 0, 0),
        "the node counts no band exit, no delete and no skip",
    );
}

// ── M8 and M9 (ADDED after the second run, the step 1 plan's §3.49): the owner leaves, and a delete in flight ──────────

#[test]
fn m8_a_player_that_logs_out_near_the_seam_leaves_no_copy() {
    let fabric = FaultFabric::new(0x0051_9308, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        out.is_some(),
        "the crossing out commits within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    // The player stops near the place it crossed: a released stick, and its suit holds it still.
    stick.set(0);
    let anchor = copy_anchor(&mut topo, DEST, subject)
        .expect("the star system registers the copy at the promote");
    for _ in 0..10 {
        tick(&mut topo);
    }
    let near = held(&mut topo, DEST, subject).expect("the star system holds the player");
    let near_m = near
        .pose
        .pos
        .delta_m(anchor, near.pose.frame.tier())
        .length();
    assert!(
        near_m < 2.0,
        "the fixture: the player stands inside today's band of the copy (2 m), so no band exit ends the copy: {near_m} m",
    );
    // The player logs out.
    with_client(&mut topo, ScriptedClient::send_bye);
    let released = step_until(&mut topo, 600, |t| held(t, DEST, subject).is_none());
    assert!(
        released.is_some(),
        "the star system releases the player within 600 ticks of its logout",
    );
    // The claim: the copy goes too, and no node registers it.
    let cleaned = step_until(&mut topo, 600, |t| {
        held(t, SHARD, subject).is_none() & (copies_registered(t, DEST) == 0)
    });
    println!(
        "[M8] reading: the player stood {near_m:.4} m from the place it crossed; {:?} ticks after the release the planet \
         holds {:?} of it, and the star system registers {} copy",
        cleaned,
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        copies_registered(&mut topo, DEST),
    );
    assert!(
        cleaned.is_some(),
        "within 600 ticks of the release, the planet's node keeps no copy of the player and the star system registers none",
    );
}

#[test]
fn m9_a_delete_held_on_the_link_does_not_remove_a_return_that_landed_on_the_copy() {
    let fabric = FaultFabric::new(0x0051_9309, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_planet_cell(&fabric, &stick);
    let shipped = held(&mut topo, SHARD, subject)
        .and_then(|h| h.records)
        .expect("the planet holds the player's records");

    // (a) OUT, by the stick. From the promote on, the link from the star system's node to the planet's node holds what
    // it carries, so the copy's delete waits there. The return's state comes from the orchestrator, on another link.
    stick.set(1);
    let out = step_until(&mut topo, 600, |t| crossed_to(t, DEST, subject));
    assert!(
        out.is_some(),
        "(a) the crossing out commits within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    hold_link(&fabric, DEST, SHARD, true);
    // (b) ON, past the copy's edge: the star system's band exit sends the delete, and the link holds it.
    let exited = step_until(&mut topo, 3_000, |t| stats(t, DEST).ghost_band_exits >= 1);
    assert!(
        exited.is_some(),
        "(b) the star system counts the copy's band exit within 3 000 ticks",
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        Some(true),
        "(b) the delete waits on the link, so the planet keeps its copy",
    );
    // (c) BACK, by the stick: the return lands on the copy.
    stick.set(-1);
    let landed_before = stats(&mut topo, SHARD).crossings_applied;
    let landed = step_until(&mut topo, 1_200, |t| {
        stats(t, SHARD).crossings_applied > landed_before
    });
    assert!(
        landed.is_some(),
        "(c) the return lands on the planet's node within 1 200 ticks of the turn: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    // The race, set by the fixture: the orchestrator's link to the planet's node holds the promote, and the held delete
    // goes. The fabric delivers a held message within its retry delay (2 ticks) of the release.
    hold_link(&fabric, ORCH, SHARD, true);
    let at_landing = held(&mut topo, SHARD, subject).map(|h| (h.simulates, h.copy));
    hold_link(&fabric, DEST, SHARD, false);
    for _ in 0..10 {
        tick(&mut topo);
    }
    let after_delete = held(&mut topo, SHARD, subject).map(|h| (h.simulates, h.copy));
    hold_link(&fabric, ORCH, SHARD, false);
    let back = step_until(&mut topo, 600, |t| crossed_to(t, SHARD, subject));
    println!(
        "[M9] reading: the planet's dot (simulates, copy) at the landing {at_landing:?}, after the held delete went \
         {after_delete:?}; the return's promote after {back:?} ticks; the planet's deletes {}",
        stats(&mut topo, SHARD).ghost_despawns,
    );
    assert_eq!(
        at_landing,
        Some((false, true)),
        "the fixture: the return landed on the copy and waits for its promote",
    );
    assert_eq!(
        after_delete,
        Some((false, true)),
        "(d) the held delete leaves the dot that the return landed on",
    );
    assert!(
        back.is_some(),
        "(e) the return's promote flips it within 600 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    assert_eq!(
        held(&mut topo, SHARD, subject).and_then(|h| h.records),
        Some(shipped),
        "(e) the planet holds the same records again, bit for bit",
    );
    assert!(
        step_until(&mut topo, 600, |t| live_sagas(t) == 0).is_some(),
        "the sagas settle: {:?}",
        saga_states(&mut topo),
    );
}

// ── ★ M15 (F7-5; the step 1 plan's §3.97 item 5): a copy for each node that keeps one ────────────────────────────────

/// ★ M15's System 7 shell: 5 m short of System 8's (System 8's centre is 3 000 m from System 7's, and its shell is
/// 1 000 m). The rig's band is 2 m in and 2 m out, so a player that leaves System 7 at 1 997 m enters System 8 at
/// 2 002 m, within the reach of the galaxy's entry toward System 7, and a player that leaves System 8 at 1 998 m enters
/// System 7 only at 1 993 m.
const M15_SYSTEM_7_SHELL_M: f64 = 1_995.0;

/// ★ M15 (F7-5; the step 1 plan's §3.97 item 5; the red run first): a player flies out of System 7 into the galaxy, on
/// into System 8 and back into the galaxy at once, before System 8 ends the galaxy's copy: the return lands on the
/// galaxy's copy. Then the player stands still between the two shells and logs out. The claim: no node keeps a copy of
/// the player, and the galaxy registers none. Before F7-5 the return's promote replaced the galaxy's entry toward
/// System 7, so System 7 kept its copy for as long as its realm ran.
#[test]
fn m15_a_player_that_dips_into_the_next_star_system_and_logs_out_in_the_galaxy_leaves_no_copy() {
    let fabric = FaultFabric::new(0x0051_9315, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) =
        boot_hull_cell(&fabric, &stick, M15_SYSTEM_7_SHELL_M, false);
    assert_eq!(
        (SYSTEM_8_CENTRE_M.z, SYSTEM_8_SHELL_M),
        (-3_000.0, 1_000.0),
        "the fixture: System 8 stands as M15's shell assumes",
    );
    // The fixture: the player stands 3 m inside System 7's shell on the line to System 8's centre, at rest, and faces
    // System 8 (the stick's forward is the facing's −Z).
    let now = now_on(&mut topo, SHARD);
    with_player(&mut topo, SHARD, subject, |dot| {
        dot.pose = StampedPose::at_rest(
            dot.pose.frame,
            DVec3::new(0.0, 0.0, -(M15_SYSTEM_7_SHELL_M - 3.0)),
            now,
        );
        dot.yaw = 0.0;
        dot.pitch = 0.0;
        dot.prev_offset = dot.pose.pos;
    });
    // OUT of System 7 into the galaxy.
    stick.set(1);
    let out = step_until(&mut topo, 400, |t| crossed_to(t, GALAXY, subject));
    assert!(
        out.is_some(),
        "the fixture: the galaxy takes the player within 400 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let s7_anchor = copy_anchor(&mut topo, GALAXY, subject)
        .expect("the galaxy registers System 7's copy at the promote");
    // ON into System 8.
    let on = step_until(&mut topo, 400, |t| crossed_to(t, DEST, subject));
    assert!(
        on.is_some(),
        "the fixture: System 8 takes the player within 400 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    let at_dip = held(&mut topo, DEST, subject).expect("System 8 holds the player");
    // BACK into the galaxy at once, then still.
    stick.set(-1);
    let back = step_until(&mut topo, 400, |t| crossed_to(t, GALAXY, subject));
    stick.set(0);
    assert!(
        back.is_some(),
        "the fixture: the galaxy takes the player again within 400 ticks: head {:?}, sagas {:?}",
        entity_head_node(&mut topo, subject),
        saga_states(&mut topo),
    );
    for _ in 0..20 {
        tick(&mut topo);
    }
    let still = held(&mut topo, GALAXY, subject).expect("the galaxy holds the player");
    let still_z = still
        .pose
        .pos
        .delta_m(LatticePos::ORIGIN, still.pose.frame.tier())
        .z;
    let from_s7_anchor_m = still
        .pose
        .pos
        .delta_m(s7_anchor, still.pose.frame.tier())
        .length();
    let after_return = copies_registered(&mut topo, GALAXY);
    println!(
        "[M15] reading: in the dip the player stood at z {:.4} m from System 8's centre; after the return it stands \
         at z {still_z:.4} m in the galaxy, {from_s7_anchor_m:.4} m from System 7's seam; the galaxy registers \
         {after_return} copy entries; System 7 keeps {:?} of the player, System 8 {:?}",
        at_dip
            .pose
            .pos
            .delta_m(LatticePos::ORIGIN, at_dip.pose.frame.tier())
            .z,
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        held(&mut topo, DEST, subject).map(|h| h.copy),
    );
    assert!(
        crossed_to(&mut topo, GALAXY, subject),
        "the fixture: the player stands still in the galaxy, between the two shells"
    );
    // The player logs out.
    with_client(&mut topo, ScriptedClient::send_bye);
    let released = step_until(&mut topo, 600, |t| held(t, GALAXY, subject).is_none());
    assert!(
        released.is_some(),
        "the galaxy releases the player within 600 ticks of its logout",
    );
    // THE CLAIM: no node keeps a copy, and the galaxy registers none.
    let cleaned = step_until(&mut topo, 600, |t| {
        held(t, SHARD, subject).is_none()
            & held(t, DEST, subject).is_none()
            & (copies_registered(t, GALAXY) == 0)
    });
    println!(
        "[M15] reading: {cleaned:?} ticks after the release, System 7 keeps {:?} of the player, System 8 {:?}, and the \
         galaxy registers {} copy entries",
        held(&mut topo, SHARD, subject).map(|h| h.copy),
        held(&mut topo, DEST, subject).map(|h| h.copy),
        copies_registered(&mut topo, GALAXY),
    );
    assert!(
        cleaned.is_some(),
        "within 600 ticks of the release, System 7 and System 8 keep no copy of the player, and the galaxy registers \
         none",
    );
}

// ── ★ M16 (F8-10; the step 1 plan's §3.109 gate 6): a loose thing leaves a hull before the hull hears its parent ──

/// ★ M16's crate: 3 m inside the hull's 20 m shell, on the hull's own axis of motion, moving out at 1 m/s in the hull's
/// own frame. The rig's band is 2 m out, so the crate leaves the hull's realm about 100 ticks after it is placed.
const M16_CRATE_AT_M: DVec3 = DVec3::new(0.000_123_4, -0.000_045_6, -17.000_000_37);
const M16_CRATE_VEL: DVec3 = DVec3::new(0.000_234_5, 0.000_112_3, -1.000_000_3);
/// ★ M16's cut after the crate is placed: long enough for the crate's hand-over toward the old parent to end.
const M16_CUT_TICKS: u32 = 400;

/// ★ M16 (F8-10; the step 1 plan's §3.109 gate 6; D-PHYS-1 (hhhhhhh); the red run first): the hull coasts out of System
/// 7 into the galaxy while the link between the galaxy's shard and the ship's shard is cut, so the galaxy's statement
/// of the hull's lineage waits. Then a crate leaves the hull's realm. The hull's realm still names System 7 as its
/// parent, and System 7 holds no row of the hull any more. The claim: at each tick a shard holds the crate, no tick has
/// two holders, the crate coasts on its line in the hull's frame, and the galaxy holds it after the link heals, with no
/// step at the seam past the grid's bound.
///
/// **Example.** A pilot flies a cargo hull out of System 7 into the galaxy. A crate of ore floats out of the cargo door
/// just after the crossing. Before F8-10, System 7 could not place the crate, and no shard held it after its hand-over.
#[test]
fn m16_a_loose_thing_that_leaves_a_hull_before_the_hull_hears_its_new_parent_stays_held() {
    let fabric = FaultFabric::new(0x0051_9316, 2);
    let stick = Stick::default();
    let (mut topo, _session, _subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let _ = a_crate_leaves_the_hull_in_a_cut("[M16]", &fabric, &mut topo);
}

/// ★ M16b's bound: how many times the galaxy may state the hull's lineage in the cut of [`M16_CUT_TICKS`] ticks. The
/// wait between two statements grows from the re-check (10 ticks) to the longest grace (100 ticks): 0, 10, 30, 70, 150,
/// 250 and 350, and one more for the tick at which the reading starts.
const M16B_MOST_STATEMENTS: u64 = 8;

/// ★ M16b (F8-13; ruling PH83; the step 1 plan's §3.114 item 4, gate 10; D-PHYS-1 (vvvvvvv)): M16's flight on the
/// shipped cloud mesh and its D-3 set (the reaper off), so the hull's keys are read again each half a second. The
/// claims of M16 hold there too, and the galaxy states the hull's lineage at most [`M16B_MOST_STATEMENTS`] times in the
/// cut.
///
/// **Example.** The link between the galaxy's shard and the cargo hull's shard is cut for 20 s. The galaxy says the
/// hull's parents again after 0.5 s, then after 1 s, 2 s and 4 s, and then each 5 s. Before F8-13 it said them each
/// half a second, and all 40 statements waited on the cut link.
///
/// PREDICTED on the scaffold: FAILS at the count alone, with about 40 statements.
#[test]
fn m16b_on_the_cloud_mesh_a_cut_link_does_not_stack_the_statements_of_the_hull_s_lineage() {
    let fabric = FaultFabric::with_lane_order_and_redial(0x0051_931B, 2, mesh_redial(RIG_TICK_HZ));
    let stick = Stick::default();
    let (cluster, _store) = hull_crossing_cluster_d3(
        &fabric,
        8,
        &[],
        Some(RigD3::cloud_without_reaper(RIG_TICK_HZ)),
    );
    let (mut topo, _session, _subject) = boot_hull_rig(cluster, &fabric, &stick, 60.0, true);
    let stated = a_crate_leaves_the_hull_in_a_cut("[M16b]", &fabric, &mut topo);
    assert!(
        stated <= M16B_MOST_STATEMENTS,
        "[M16b] the galaxy stated the hull's lineage {stated} times in the cut, more than {M16B_MOST_STATEMENTS}"
    );
}

/// ★ THE FLIGHT OF M16 AND M16b on the booted hull rig `topo`, with its claims; `cell` names the cell in each reading.
/// Returns how many times the galaxy stated the hull's lineage while the link was cut.
fn a_crate_leaves_the_hull_in_a_cut(cell: &str, fabric: &FaultFabric, topo: &mut Topology) -> u64 {
    let crate_ = EntityId::pack(EntityKind::Debris, HULL_NODE.0 as u32, 1, 0);
    let set_cut = |partitioned: bool| {
        for (from, to) in [(GALAXY, HULL_NODE), (HULL_NODE, GALAXY)] {
            fabric.set_policy(
                from,
                to,
                LinkPolicy {
                    partitioned,
                    ..LinkPolicy::default()
                },
            );
        }
    };
    let parent_of_the_hull = |t: &mut Topology| {
        world_of(t, HULL_NODE)
            .resource::<vd_sim::stub::StubConfig>()
            .own_coord
            .parent()
            .map(|p| p.lowered())
    };

    // (a) THE HULL INTO THE GALAXY while the cut holds the galaxy's statement of its lineage (2 000 ticks).
    let (moved_at, _) = move_the_hull(topo, OFF_GRID_VEL, DQuat::IDENTITY);
    set_cut(true);
    let adopted = step_until(topo, 2_000, |t| {
        world_of(t, GALAXY)
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .moves(hull_realm())
    });
    assert!(
        adopted.is_some(),
        "(a) the galaxy moves the hull within 2 000 ticks"
    );
    let adopted_at = now_on(topo, SHARD);
    let parent_at_adopt = parent_of_the_hull(topo);
    let unplaceable_before = stats(topo, SHARD).transient_arrivals_unplaceable;
    let lineage_before = stats(topo, HULL_NODE).lineage_applied;
    let stated_before = stats(topo, GALAXY).lineage_stated;
    // ★ The cost's readings (ADDED after the green run, readings only): the refusals and the keeps in the cut.
    let refused_before = stats(topo, SHARD).transient_batches_refused;
    let kept_before = stats(topo, HULL_NODE).transient_kept_at_refusal;
    let keeps_before = transient_refusals_on_orchestrator(topo);

    // (b) THE CRATE, placed in the hull's realm after the galaxy took the hull.
    let seed = seed_loose(
        topo,
        HULL_NODE,
        hull_realm(),
        crate_,
        hull_frame(),
        M16_CRATE_AT_M,
        M16_CRATE_VEL,
    );
    let none_at = std::cell::RefCell::new(Vec::<u64>::new());
    let changes = std::cell::RefCell::new(Vec::<(u64, Vec<NodeId>)>::new());
    let (none_ref, changes_ref) = (&none_at, &changes);
    let observe = move |t: &mut Topology, trace: &mut Trace| {
        note_holders(t, trace);
        note_loose(
            t,
            trace,
            crate_,
            &[
                ("hull", "hull arriving", HULL_NODE),
                ("S7", "S7 arriving", SHARD),
                ("galaxy", "galaxy arriving", GALAXY),
            ],
        );
        trace.note_book("galaxy book", head_book(t, GALAXY, galaxy()));
        let by: Vec<NodeId> = [SHARD, DEST, GALAXY, HULL_NODE]
            .into_iter()
            .filter(|&node| loose_pose(t, node, crate_).is_some())
            .collect();
        let at = now_on(t, SHARD).0;
        if by.is_empty() {
            none_ref.borrow_mut().push(at);
        }
        let mut changes = changes_ref.borrow_mut();
        if changes.last().map(|(_, last)| last) != Some(&by) {
            changes.push((at, by));
        }
    };
    let mut trace = Trace::default();
    observe(topo, &mut trace);

    // (c) THE CRATE'S HAND-OVER while the cut holds, then the heal, then the galaxy holds the crate (600 ticks).
    note_ticks(topo, &mut trace, &observe, M16_CUT_TICKS);
    let parent_at_heal = parent_of_the_hull(topo);
    let unplaceable = stats(topo, SHARD).transient_arrivals_unplaceable - unplaceable_before;
    let stated_in_cut = stats(topo, GALAXY).lineage_stated - stated_before;
    let refused = stats(topo, SHARD).transient_batches_refused - refused_before;
    let kept = stats(topo, HULL_NODE).transient_kept_at_refusal - kept_before;
    let keeps = transient_refusals_on_orchestrator(topo);
    let (keeps, foreign) = (keeps.0 - keeps_before.0, keeps.1 - keeps_before.1);
    set_cut(false);
    let into_galaxy = step_until(topo, 600, |t| {
        observe(t, &mut trace);
        loose_pose(t, GALAXY, crate_).is_some()
    });
    note_ticks(topo, &mut trace, &observe, 40);
    let lineage = stats(topo, HULL_NODE).lineage_applied - lineage_before;
    let parent_at_end = parent_of_the_hull(topo);
    println!(
        "{cell} reading: the hull moved at {moved_at:?}; the galaxy took it at {adopted_at:?}, the hull's realm then \
         naming {parent_at_adopt:?} its parent; at the heal it named {parent_at_heal:?}, at the end \
         {parent_at_end:?}; the galaxy stated the lineage {stated_in_cut} times in the cut; lineages applied after the \
         take {lineage}; System 7 counted {unplaceable} unplaceable arrivals in the cut; the galaxy holds the crate \
         after the heal: {}",
        into_galaxy.is_some(),
    );
    for (at, by) in changes.borrow().iter() {
        println!("{cell} reading: the crate's holders from tick {at}: {by:?}");
    }
    println!(
        "{cell} reading: in the cut System 7 refused {refused} batches, the orchestrator moved {keeps} hand-overs to \
         the keep ({foreign} refusals named no live hand-over), and the hull's realm kept the crate {kept} times"
    );
    println!(
        "{cell} reading: the sagas at the end {:?}",
        saga_states(topo)
    );

    // THE CLAIMS. ★ (hhhhhhh) is a LOSS, which T6 (two holders) does not see: each tick is read for no holder too.
    let none_at = none_at.borrow();
    assert!(
        none_at.is_empty(),
        "{cell} a shard holds the crate at each tick: none held it at {} ticks, the first {:?}, the last {:?}",
        none_at.len(),
        none_at.first(),
        none_at.last(),
    );
    let held_by: Vec<NodeId> = [SHARD, DEST, GALAXY, HULL_NODE]
        .into_iter()
        .filter(|&node| loose_pose(topo, node, crate_).is_some())
        .collect();
    assert_eq!(
        held_by,
        vec![GALAXY],
        "{cell} the galaxy alone holds the crate at the end"
    );
    let t1 = hop_at(&trace, "galaxy arriving", seed.universe_tick);
    let line0 = CoastLine::seeded(seed, TICK_S);
    assert_coast(
        &trace,
        cell,
        &[line0.check_all(
            format!("{cell} T1/T2 the hull's realm (the ship's shard)"),
            trace.statements("hull", ..),
        )],
        &[(
            &format!("{cell} T3 into the galaxy"),
            seam_at(&trace, ("hull", "galaxy book", "galaxy"), t1),
        )],
    );
    stated_in_cut
}

// ── ★ M18 (F8-13; ruling PH83; the step 1 plan's §3.114 gate 14): a quiet picture over a quiet lane ──────────────────

/// How long M18 reads the parked ship (ticks).
const M18_QUIET_TICKS: u64 = 200;
/// How long the ship flies in M18 (ticks): 2 s.
const M18_FLIGHT_TICKS: u64 = 40;
/// The oldest row that the client may draw in M18 (ticks), and the oldest relay behind it.
const M18_OLDEST_ROW: u64 = 4;
/// The ship's speed in M18's flight, and the turn of its direction at each tick: a circle of 0.75 m at 12 m/s².
const M18_SPEED_MPS: f64 = 3.0;
const M18_TURN_RAD: f64 = 0.2;
/// The beat of a cluster's shards at 20 Hz (ticks): half a second.
const M18_BEAT_TICKS: u64 = 10;

/// What M18 reads of the lanes, each one a count since the start: the galaxy's static rosters, System 7's relays, the
/// rows that the gateway refused for their instant, the relays that it missed, and the relayed rows that it composed.
fn quiet_lanes(topo: &mut Topology) -> [u64; 5] {
    let gateway = gateway_stats(topo);
    [
        stats(topo, GALAXY).window_static_rows_sent,
        stats(topo, SHARD).window_relays_sent,
        gateway.window_instant_mismatch,
        gateway.window_relay_stamp_missing,
        gateway.window_relay_rows_composed,
    ]
}

/// The newest row of the ship that the client holds.
#[derive(Clone, Copy, Debug)]
struct ShipRow {
    /// The tick that the row speaks at, and its age against the galaxy's clock (ticks).
    at: UniverseTick,
    age: u64,
    /// Its place in the frame that the client draws in, and the size of that place's cell.
    place: LatticePos,
    tier: Tier,
}

fn ship_row(topo: &mut Topology) -> Option<ShipRow> {
    let now = now_on(topo, GALAXY);
    with_client(topo, |client| {
        let realms = client.pictures.newest().realms();
        let at = realms.realm_newest_tick(hull_realm())?;
        let drawn = realms.realm_pose(hull_realm(), at.0 as f64)?;
        Some(ShipRow {
            at,
            age: now.0.saturating_sub(at.0),
            place: LatticePos::at(drawn.cell, drawn.pos),
            tier: drawn.tier,
        })
    })
}

/// `ticks` ticks of the cluster, and the ship's row after each one.
fn ship_rows(topo: &mut Topology, ticks: u64) -> Vec<Option<ShipRow>> {
    (0..ticks)
        .map(|_| {
            tick(topo);
            ship_row(topo)
        })
        .collect()
}

/// The oldest of `rows` (ticks), and how many ticks had no row.
fn oldest_and_missing(rows: &[Option<ShipRow>]) -> (Option<u64>, usize) {
    (
        rows.iter().flatten().map(|row| row.age).max(),
        rows.iter().filter(|row| row.is_none()).count(),
    )
}

/// The ship's place and velocity in System 7's own book, and the tick that the book speaks at.
fn ship_in_the_book(topo: &mut Topology) -> (UniverseTick, LatticePos, DVec3) {
    let book = head_book(topo, SHARD, SYSTEM).expect("System 7 publishes its head book");
    let ship = book.of(hull_frame()).expect("the book holds the ship");
    (
        book.at(),
        LatticePos::at(ship.origin_cell, ship.origin),
        ship.velocity,
    )
}

/// One step of M18's flight: System 7 holds the ship where it is, with the velocity of the step `i` on its circle.
fn steer_the_ship(topo: &mut Topology, i: u64) {
    let (at, _, _) = ship_in_the_book(topo);
    let angle = M18_TURN_RAD * i as f64;
    let vel = DVec3::new(angle.cos(), 0.0, angle.sin()) * M18_SPEED_MPS;
    let world = world_of(topo, SHARD);
    let mut moving = world.resource_mut::<vd_sim::stub::authored::MovingChildren>();
    let place = moving
        .motion_of(hull_realm())
        .expect("System 7 holds the ship's motion")
        .place();
    let motion = vd_sim::stub::authored::AuthoredMotion::new(
        place,
        vel,
        DQuat::IDENTITY,
        DVec3::ZERO,
        Tier::Fine,
    );
    moving.adopt(hull_realm(), motion, at);
}

/// The fixture of M18 and M19: the player stands 3 m inside System 7's shell, on the side away from the ship, with its
/// back to the shell, walks backwards out of System 7 into the galaxy, and stands still beside it.
fn walk_out_of_system_7(topo: &mut Topology, stick: &Stick, subject: EntityId) {
    let now = now_on(topo, SHARD);
    with_player(topo, SHARD, subject, |dot| {
        dot.pose = StampedPose::at_rest(dot.pose.frame, DVec3::new(0.0, 0.0, 57.0), now);
        dot.yaw = 0.0;
        dot.pitch = 0.0;
        dot.prev_offset = dot.pose.pos;
    });
    stick.set(-1);
    let out = step_until(topo, 400, |t| crossed_to(t, GALAXY, subject));
    stick.set(0);
    assert!(
        out.is_some(),
        "the fixture: the galaxy takes the player within 400 ticks: head {:?}, sagas {:?}",
        entity_head_node(topo, subject),
        saga_states(topo),
    );
    assert!(
        step_until(topo, 600, |t| live_sagas(t) == 0).is_some(),
        "the fixture: the hand-over ends within 600 ticks: {:?}",
        saga_states(topo),
    );
    for _ in 0..60 {
        tick(topo);
    }
}

/// ★ THE BEAT OF A CLUSTER'S SHARDS (ADDED after the first run of M19): the rig's shards beat each 4 ticks, a cluster's
/// shards each half a second. M18 and M19 read what stands one beat, so they arm the cluster's beat.
fn arm_the_cluster_s_beat(topo: &mut Topology) {
    for shard in HULL_RIG_SHARDS {
        let mut config = world_of(topo, shard).resource_mut::<vd_sim::stub::StubConfig>();
        config.realm_recheck_interval = M18_BEAT_TICKS;
        assert_eq!(
            vd_sim::stub::aoi_recheck_cadence(&config),
            M18_BEAT_TICKS,
            "the fixture: the beat of {shard:?}"
        );
    }
}

/// The ticks of `rows` at which the client got no new row of the ship: the picture that the gateway made at that tick has
/// no ship in it. (This test client keeps the last row of a realm for ever; the game's client takes the ship out of the
/// picture.)
fn ticks_with_no_new_row(rows: &[Option<ShipRow>]) -> usize {
    rows.windows(2)
        .filter(|pair| pair[0].map(|row| row.at) == pair[1].map(|row| row.at))
        .count()
}

/// ★ M18 (F8-13; ruling PH83; the step 1 plan's §3.114 item 4, gate 14; D-PHYS-1 (hhhhhhhh)): a player walks out of
/// System 7 into the galaxy and stands still beside it. A ship is parked in System 7, so the client's picture of the
/// ship comes by System 7's relay, through the galaxy. Over 200 ticks the client's row of the ship is at most 4 ticks
/// old at each tick and stands at one place bit for bit, while the galaxy states no roster and System 7 sends at most
/// two relays at each beat. Then the ship flies a circle: its row stays as young, its place changes at each tick, and it
/// is drawn where it is.
///
/// ★ THE FLIGHT CORRECTED after the review of F8-13's code (§3.114 item 9): the first form flew the ship straight on and
/// read the row's tick. That tick is the tick of the composer's own fold, and the composer moves a row on by its
/// velocity from the relay's tick, so neither reading could see an old relay. Now the ship turns at each tick, and the
/// drawn place is compared with the ship's place in System 7's own book at the row's tick: a relay that is `n` ticks old
/// draws the ship about `n²` × 1.5 cm beside it. The claim is the bound at 4 ticks, 0.24 m. The test also says how far
/// beside the ship a picture of one beat before stands, and that is past the bound.
///
/// **Example.** A pilot floats beside System 7 and looks at a cargo ship that is parked in it for ten seconds. Before
/// F8-13 the ship's star system said at each tick of the clock where the ship stands, and the galaxy said where its
/// star systems stand, each on a lane that keeps every message.
///
/// PREDICTED on the scaffold: FAILS at the two counts alone, 200 rosters and 200 relays. PREDICTED for the flight's true
/// reading, before its run: PASSES, the relay one or two ticks old (1.5 to 6 cm).
#[test]
fn m18_a_player_beside_a_star_system_sees_its_parked_ship_over_a_quiet_lane() {
    let fabric = FaultFabric::new(0x0051_9318, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    walk_out_of_system_7(&mut topo, &stick, subject);
    // THE PARKED SHIP.
    let beat = M18_BEAT_TICKS;
    let before = quiet_lanes(&mut topo);
    let parked = ship_rows(&mut topo, M18_QUIET_TICKS);
    let after = quiet_lanes(&mut topo);
    let [rosters, relays, refused, missed, composed] =
        std::array::from_fn(|i| after[i] - before[i]);
    let (oldest, missing) = oldest_and_missing(&parked);
    let from_origin = |row: &ShipRow| row.place.delta_m(LatticePos::ORIGIN, row.tier);
    let places: BTreeSet<[u64; 3]> = parked
        .iter()
        .flatten()
        .map(|row| from_origin(row).to_array().map(f64::to_bits))
        .collect();
    println!(
        "[M18] reading: over {M18_QUIET_TICKS} ticks beside the parked ship the galaxy stated {rosters} rosters, \
         System 7 sent {relays} relays (its beat {beat} ticks), the gateway composed {composed} relayed rows, refused \
         {refused} for their instant and missed {missed} relays; the ship's row was at most {oldest:?} ticks old, \
         {missing} ticks had none, and it stood at {} places, the last {:?}",
        places.len(),
        parked
            .last()
            .copied()
            .flatten()
            .map(|row| from_origin(&row)),
    );
    // THE FLYING SHIP: each step of its flight from where it stood, in the client's picture and in System 7's book.
    let drawn_at_rest = parked
        .last()
        .copied()
        .flatten()
        .expect("the client draws the parked ship");
    let (_, stood, _) = ship_in_the_book(&mut topo);
    let mut truth: BTreeMap<u64, (DVec3, DVec3)> = BTreeMap::new();
    let mut flown = Vec::new();
    for i in 0..M18_OLDEST_ROW + 1 + M18_FLIGHT_TICKS {
        steer_the_ship(&mut topo, i);
        tick(&mut topo);
        let (at, place, vel) = ship_in_the_book(&mut topo);
        truth.insert(at.0, (place.delta_m(stood, Tier::Fine), vel));
        flown.push(ship_row(&mut topo));
    }
    let flown = flown.split_off(M18_OLDEST_ROW as usize + 1);
    let (oldest_flown, missing_flown) = oldest_and_missing(&flown);
    let still = flown
        .windows(2)
        .filter(|pair| pair[0].map(|row| row.place) == pair[1].map(|row| row.place))
        .count();
    let beside: Vec<f64> = flown
        .iter()
        .flatten()
        .map(|row| {
            let drawn = row.place.delta_m(drawn_at_rest.place, row.tier);
            (drawn - truth[&row.at.0].0).length()
        })
        .collect();
    let widest = beside.iter().copied().fold(0.0, f64::max);
    let acceleration = M18_SPEED_MPS * M18_TURN_RAD / TICK_S;
    let bound = acceleration * (M18_OLDEST_ROW as f64 * TICK_S).powi(2) / 2.0;
    // What a relay of one beat before would draw: its place moved on by its velocity over the beat.
    let one_beat_old = truth
        .iter()
        .filter_map(|(at, (place, _))| {
            let (then, vel) = truth.get(&(at - M18_BEAT_TICKS))?;
            Some((*then + *vel * (M18_BEAT_TICKS as f64 * TICK_S) - *place).length())
        })
        .fold(f64::INFINITY, f64::min);
    println!(
        "[M18] reading: while the ship flew, its row was at most {oldest_flown:?} ticks old, {missing_flown} ticks had \
         none, and {still} of {} steps left its place as it was; it was drawn at most {widest:.4} m beside its place \
         in System 7's book (the bound {bound:.4} m; a relay of one beat before: at least {one_beat_old:.4} m)",
        flown.len() - 1,
    );
    // THE CLAIMS: the picture first, then the lanes.
    assert_eq!(
        (missing, places.len(), refused, missed),
        (0, 1, 0, 0),
        "[M18] (ticks with no row of the ship, the places it stood at, rows refused for their instant, relays missed)"
    );
    assert!(
        oldest <= Some(M18_OLDEST_ROW),
        "[M18] the parked ship's row was {oldest:?} ticks old"
    );
    assert!(
        composed >= M18_QUIET_TICKS,
        "[M18] the ship's picture comes by the relay: {composed} relayed rows"
    );
    assert_eq!(
        (missing_flown, still),
        (0, 0),
        "[M18] (ticks with no row of the flying ship, steps that left its place as it was)"
    );
    assert!(
        oldest_flown <= Some(M18_OLDEST_ROW),
        "[M18] the flying ship's row was {oldest_flown:?} ticks old"
    );
    assert!(
        one_beat_old > bound,
        "[M18] the reading sees a relay of one beat before: {one_beat_old} m against {bound} m"
    );
    assert!(
        widest <= bound,
        "[M18] the flying ship was drawn {widest} m beside its place, the bound {bound} m"
    );
    let most_relays = 2 * (M18_QUIET_TICKS / beat + 1);
    assert_eq!(
        (rosters, relays.saturating_sub(most_relays)),
        (0, 0),
        "[M18] (the galaxy's rosters, System 7's relays past {most_relays}) beside a parked ship"
    );
}

// ── ★ M19 (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (d)): a stop beside a quiet lane ──

/// How long System 7's computer says nothing to the galaxy's in M19 (ticks), each stop from the tick before its beat.
const M19_STOPS: [u64; 6] = [6, 10, 14, 18, 20, 24];
/// The longest of these stops that the picture must outlive (ticks): 0.9 s.
const M19_OUTLIVES: u64 = 18;
/// How long M19 reads the picture from the start of a stop (ticks).
const M19_READ_TICKS: u64 = 60;

/// ★ M19 (F8-13, ADDED after the review of its code; the step 1 plan's §3.114 item 9 (d), written before its run): a
/// player floats beside System 7, and a ship is parked in it, so System 7 tells the galaxy what its picture holds once
/// in each beat. System 7's computer says nothing to the galaxy's for a while, from the tick before a beat, the worst
/// moment. The parked ship stays in the player's picture at each tick of each stop of up to 18 ticks (0.9 s): each tick
/// brings a new row of it, and the gateway never tells the client that the ship left. The two longer stops are readings.
///
/// THE NUMBER: a picture may be 31 ticks old (three beats and one tick). One beat of that is over when the stop begins,
/// and the mesh's new try after the stop takes about 2 ticks.
///
/// PREDICTED before the cure (21 ticks): FAILS, the ship out of the picture for about 1 tick at the stop of 10, 5 at the
/// stop of 14 and 9 at the stop of 18. PREDICTED after it: no tick without the ship up to the stop of 18.
///
/// ★ THE READING CORRECTED after its first run, which showed no tick without the ship at any stop, also at 24 ticks: this
/// test client keeps a realm's last row for ever, so a row was always there; and the rig's shards beat each 4 ticks and
/// not each 10. Now a tick with no new row counts, the count of the gateway's scene changes is read beside it, and the
/// shards beat as a cluster's do. The predictions stand as written.
///
/// RUN before the cure: FAILED. No tick without the ship up to the stop of 14; 4 ticks at 18, 6 at 20 and 10 at 24, and
/// at each of these three the gateway told the client twice that the scene changed (the ship out, the ship in). The
/// predicted numbers FAILED AS WRITTEN: the player sees a picture that is about 3 ticks old, so the limit comes 3 ticks
/// later there and not 3 ticks sooner.
///
/// **Example.** A pilot beside System 7 looks at a cargo ship that is parked in it. System 7's computer is busy for
/// 0.9 s. The cargo ship stays in the pilot's picture.
#[test]
fn m19_a_parked_ship_stays_in_the_picture_while_its_star_system_says_nothing_for_a_while() {
    let fabric = FaultFabric::new(0x0051_9319, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    walk_out_of_system_7(&mut topo, &stick, subject);
    let beat = M18_BEAT_TICKS;
    let mut readings = Vec::new();
    for stop in M19_STOPS {
        // To the first relay of a beat, and from there to the tick before the next beat.
        let sent = stats(&mut topo, SHARD).window_relays_sent;
        assert!(
            step_until(&mut topo, 2 * beat, |t| {
                stats(t, SHARD).window_relays_sent > sent
            })
            .is_some(),
            "[M19] the fixture: System 7 says its picture within two beats"
        );
        let first = ship_rows(&mut topo, beat - 1);
        assert_eq!(
            (oldest_and_missing(&first).1, ticks_with_no_new_row(&first)),
            (0, 0),
            "[M19] the fixture: the ship is in the picture before the stop of {stop} ticks"
        );
        let from = topo.tick();
        let deltas = gateway_stats(&mut topo).scene_deltas_sent;
        fabric.flap(SHARD, GALAXY, TickId(from.0 + stop));
        let rows = ship_rows(&mut topo, M19_READ_TICKS);
        let without = ticks_with_no_new_row(&rows);
        let changes = gateway_stats(&mut topo).scene_deltas_sent - deltas;
        println!(
            "[M19] reading: a stop of {stop} ticks from the tick before the beat: {without} ticks without the ship, \
             the first at {:?}; the gateway told the client {changes} times that the scene changed",
            rows.windows(2)
                .position(|pair| pair[0].map(|row| row.at) == pair[1].map(|row| row.at)),
        );
        readings.push((stop, without, changes));
        // The next stop begins on a whole picture.
        for _ in 0..3 * beat {
            tick(&mut topo);
        }
    }
    let gaps: Vec<(u64, usize, u64)> = readings
        .into_iter()
        .filter(|(stop, without, changes)| {
            (*stop <= M19_OUTLIVES) & ((*without > 0) | (*changes > 0))
        })
        .collect();
    assert_eq!(
        gaps,
        vec![],
        "[M19] (the stop, the ticks without the ship, the scene changes) for each stop of up to {M19_OUTLIVES} ticks"
    );
}

// ── ★ G-RETIRED (ADDED by ruling PH49; the step 1 plan's §3.68 item 10): each step of an ended hand-over, a second time ──
//
// A THING crosses out of System 7 into the galaxy, back into System 7 and out again, by the shipped path: a player by its
// stick, a loose thing by the law, a hull by its pilot's stick (the pilot boarded it first, so a ship shard crosses too).
// Each hand-over ends before the thing turns. The fabric keeps a copy of each message. Then:
// (iii) after the rows' life (W) and a margin no shard holds a row, a waiting step or a kept batch, no saga is live, and
//       the orchestrator refused no request; ★ ADDED with part 2g (G-COUNT for each thing): its store holds no saga record
//       and no token record;
// then each step of the hand-overs comes again, one at a time and in its order; the next one waits until nothing of the
// last one is open (no live saga, no `Arriving` copy, no kept batch). So the late pair of a loose thing (a late request
// and a late batch in one saga's life; §3.68 item 9, limit 1) is not run here. The steps that go to the gateway, and the
// gateway's own messages to the shards, are not in this gate (limit 5).
// (ii)  the thing's holder, place, motion and records at each tick are bit for bit those of a run with no late copy;
// (i)   one holder at each tick (T6), and one parent of the hull;
// (iv)  after another W nothing of a hand-over is left.
// The stick changes at each tick, so a step that only holds the thing for one tick shows at (ii).

/// The hull rig's shards.
const HULL_RIG_SHARDS: [NodeId; 4] = [SHARD, GALAXY, DEST, HULL_NODE];
/// The margin of a rest over the rows' life, in ticks: two re-drive periods of a saga.
const REST_MARGIN_TICKS: usize = 16;
/// The ticks between a late copy and the check that nothing is open: the copy arrives, is answered, and the answer
/// arrives.
const COPY_SETTLE_TICKS: usize = 4;

/// ★ A THING AT THE END OF ITS FLIGHT (G-RETIRED): three hand-overs (a hull's pilot boarded before them), each ended.
struct Flight {
    fabric: FaultFabric,
    topo: Topology,
    /// The orchestrator's store.
    store: MemStore,
    stick: Stick,
    /// The stick at each even tick and at each odd tick after the flight.
    sways: [i32; 2],
    /// The entities whose copies the gate reads.
    things: Vec<EntityId>,
}

/// Whether `flow` is a step of a hand-over. Each arm states its class here, so a new arm does not pass unread.
fn is_hand_over_step(flow: &InterShardFlow) -> bool {
    match flow {
        InterShardFlow::Transfer(_)
        | InterShardFlow::Saga(_)
        | InterShardFlow::SagaAck(_)
        | InterShardFlow::FlushSource(_)
        | InterShardFlow::TransferAck(_)
        | InterShardFlow::Demote(_)
        | InterShardFlow::Promote(_)
        | InterShardFlow::TransientRelease(_)
        | InterShardFlow::TransientDrop(_)
        | InterShardFlow::ReleaseComplete(_)
        | InterShardFlow::TransientAbandon(_)
        | InterShardFlow::ReHome(_)
        | InterShardFlow::TransientDiscard(_)
        | InterShardFlow::ReSolicitBatch(_)
        | InterShardFlow::CrossingRequest(_)
        | InterShardFlow::TransientCrossingRequest(_)
        | InterShardFlow::TransientCrossingGrant(_)
        | InterShardFlow::CrossingAborted(_)
        | InterShardFlow::CrossingAbortedAck(_)
        | InterShardFlow::ExteriorCrossingRequest(_)
        | InterShardFlow::TransientReSolicit(_)
        | InterShardFlow::TransientPromote(_)
        | InterShardFlow::TransientDiscardCopy(_) => true,
        // The directory's own lane (a late lease or a late head is §3.66's registered finding), the copy at the seam, the
        // realms' lives, looks and placements.
        InterShardFlow::Directory(_)
        | InterShardFlow::DirectoryReply(_)
        | InterShardFlow::Ghost(_)
        | InterShardFlow::RealmDemand(_)
        | InterShardFlow::ShardPresence(_)
        | InterShardFlow::OccupantInterest(_)
        | InterShardFlow::ProxySceneSet(_)
        | InterShardFlow::RealmCascade(_)
        | InterShardFlow::EntityInterest(_)
        | InterShardFlow::EntityCascade(_)
        | InterShardFlow::ShardRoster(_)
        | InterShardFlow::ChildLive(_)
        | InterShardFlow::RealmObservation(_)
        | InterShardFlow::RealmShapeObservation(_)
        | InterShardFlow::ChildSceneSet(_)
        | InterShardFlow::WindowRelay(_)
        | InterShardFlow::RealmInterest(_)
        | InterShardFlow::ChildDrive(_)
        | InterShardFlow::ChildFacts(_)
        | InterShardFlow::LineageStated(_)
        | InterShardFlow::ExteriorMoved(_)
        | InterShardFlow::PeerLocate(_)
        | InterShardFlow::PeerLocated(_)
        | InterShardFlow::ReachStated(_)
        | InterShardFlow::ChildFelt(_)
        | InterShardFlow::PlacementTold(_) => false,
    }
}

/// The steps of the flight's hand-overs that come again, each with its words: every hand-over message to a shard or to the
/// orchestrator, in the order of the sends, each distinct one once. Of the gateway's messages only its answers to the
/// orchestrator are here.
fn steps_of(sent: Vec<SentCopy>) -> Vec<(String, SentCopy)> {
    let mut seen = BTreeSet::new();
    sent.into_iter()
        .filter(|copy| (copy.to != GATEWAY) & ((copy.from != GATEWAY) | (copy.to == ORCH)))
        .filter_map(|copy| {
            let flow = postcard::from_bytes::<InterShardFlow>(&copy.bytes).ok()?;
            let first_time = seen.insert((copy.from, copy.to, copy.bytes.clone()));
            let words: String = format!("{flow:?}").chars().take(220).collect();
            (first_time & is_hand_over_step(&flow))
                .then(|| (format!("{:?} to {:?}: {words}", copy.from, copy.to), copy))
        })
        .collect()
}

/// ★ WHAT THE SHARDS HOLD OF `thing` (G-RETIRED (ii)), as text, in every book that can hold it: an occupant's dot (its
/// holder state, its place and motion, its look and its records' bytes), a loose thing that moves or rests, a driven
/// child's motion, lease and region. A float's text is the shortest one that reads back to the same bits, so equal text is
/// equal bits. Two things are not read: a loose copy that waits for its promote (`Arriving`), which is no holder, and
/// the hand-over's own marks on a walker (a hold shows in the place, because the stick changes at each tick).
fn held_of(topo: &mut Topology, thing: EntityId) -> Vec<String> {
    let carried = RealmId::Ship(thing);
    let mut lines = Vec::new();
    for (node, own) in [
        (SHARD, SYSTEM),
        (GALAXY, galaxy()),
        (DEST, RealmId::System(8)),
        (HULL_NODE, hull_realm()),
    ] {
        let world = world_of(topo, node);
        for d in world.resource::<vd_sim::stub::Dots>().0.values() {
            if d.entity == thing {
                let records = d.walker.as_ref().map(|w| w.records().blob(thing));
                let holds = (d.authority, d.entity_fence, d.granted, d.departing);
                let look = (d.yaw, d.pitch, d.up);
                let seq = d.last_applied_seq;
                lines.push(format!(
                    "{node:?} holds {holds:?}, input {seq:?}, {:?}, look {look:?}, records {records:?}",
                    d.pose,
                ));
            }
        }
        let owned = world.resource::<vd_sim::stub::OwnedTransients>();
        for t in [owned.0.get(&thing), owned.still().get(&thing)]
            .into_iter()
            .flatten()
        {
            if !matches!(t.status, vd_sim::stub::TransientStatus::Arriving { .. }) {
                lines.push(format!("{node:?} holds {t:?}"));
            }
        }
        let motion = world
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .motion_of(carried);
        let lease = world
            .resource::<vd_sim::stub::ExteriorAuthority>()
            .0
            .get(&carried);
        let region = world
            .resource::<vd_sim::stub::RealmRegions>()
            .direct_child(own, carried);
        if motion.is_some() | lease.is_some() | region.is_some() {
            lines.push(format!(
                "{node:?} carries it: {motion:?}, lease {lease:?}, {region:?}"
            ));
        }
    }
    lines
}

/// ★ A RUN AFTER THE FLIGHT (G-RETIRED): what the shards held of the things at each tick, the holders (T6), and the late
/// copies with the tick that each one came before.
#[derive(Default)]
struct AfterFlight {
    held: Vec<Vec<String>>,
    came: Vec<(usize, String)>,
    trace: Trace,
}

/// The two books that can state the hull's row in this rig.
const SYSTEM_7_BOOK: &str = "System 7's book";
const GALAXY_BOOK: &str = "the galaxy's book";

impl AfterFlight {
    /// Step `ticks` ticks on, the stick swayed, and read each one.
    fn step(&mut self, flight: &mut Flight, ticks: usize) {
        for _ in 0..ticks {
            flight.stick.set(flight.sways[self.held.len() % 2]);
            let topo = &mut flight.topo;
            tick(topo);
            note_holders(topo, &mut self.trace);
            self.trace
                .note_book(SYSTEM_7_BOOK, head_book(topo, SHARD, SYSTEM));
            self.trace
                .note_book(GALAXY_BOOK, head_book(topo, GALAXY, galaxy()));
            let held = flight
                .things
                .iter()
                .flat_map(|thing| held_of(topo, *thing))
                .collect();
            self.held.push(held);
        }
    }

    /// The first tick whose holders, places, motions or records are not those of `control`: the tick after the flight, the
    /// last late copy before it, and the lines of each run.
    fn first_difference(&self, control: &AfterFlight) -> Option<String> {
        let at = (0..self.held.len()).find(|n| self.held.get(*n) != control.held.get(*n))?;
        let last = self
            .came
            .iter()
            .rfind(|(before, _)| *before <= at)
            .map_or("no copy came yet", |(_, words)| words);
        Some(format!(
            "tick {at} after the flight, the last copy: {last}\n  with the copies: {:#?}\n  without them: {:#?}",
            self.held[at],
            control.held.get(at),
        ))
    }
}

/// The rows that the shards hold, with their lives, as text (a failed census prints them), and each shard's local tick.
fn rows_of(topo: &mut Topology) -> String {
    HULL_RIG_SHARDS
        .map(|node| {
            let now = world_of(topo, node)
                .resource::<vd_sim::runtime::ClockSample>()
                .local_tick;
            let rows = world_of(topo, node).resource::<vd_sim::stub::AppliedSteps>();
            format!("{node:?} at {now:?}: {rows:?}")
        })
        .join("\n  ")
}

/// The census of the hull rig at which nothing of a hand-over is left, in a shard, at the orchestrator or in its store.
fn nothing_left() -> HandOverCensus {
    HandOverCensus {
        sets: HandOverSets::nought(HULL_RIG_SHARDS.len()),
        saga_records: 0,
        token_records: 0,
    }
}

/// ★ G-RETIRED for the thing that `fly` flies: the claims (i) to (iv) above, and the count of requests that the
/// orchestrator refuses among the late copies: (older than their subject's head, a hull's from a sender that does not hold
/// it). One function for all things.
fn late_steps_change_nothing(label: &str, fly: fn() -> Flight, refused: (u64, u64)) {
    let life = usize::try_from(armed_rows_life_ticks()).expect("the rows' life fits");
    let rest = life + REST_MARGIN_TICKS;

    let mut flight = fly();
    let steps = steps_of(flight.fabric.take_sent());
    let mut run = AfterFlight::default();
    run.step(&mut flight, rest);
    assert_eq!(
        (
            hand_over_census(&mut flight.topo, &HULL_RIG_SHARDS, &flight.store),
            crossing_requests_refused(&mut flight.topo),
        ),
        (nothing_left(), (0, 0)),
        "[{label}] (iii) after the flight and {rest} ticks nothing of a hand-over is left, and no request was refused: {}",
        rows_of(&mut flight.topo),
    );
    let mut longest = 0;
    let mut open = None;
    for (words, copy) in &steps {
        run.came.push((run.held.len(), words.clone()));
        flight.fabric.send_again(copy);
        run.step(&mut flight, COPY_SETTLE_TICKS);
        let mut waited = 0;
        while open.is_none() {
            let sets = hand_over_sets(&mut flight.topo, &HULL_RIG_SHARDS);
            let waits = sets.live_sagas + sets.arriving.iter().chain(&sets.kept).sum::<usize>();
            if waits == 0 {
                break;
            }
            if waited == life {
                open = Some((words.clone(), sets));
                break;
            }
            run.step(&mut flight, 1);
            waited += 1;
        }
        longest = longest.max(COPY_SETTLE_TICKS + waited);
        if open.is_some() {
            break;
        }
    }
    run.step(&mut flight, rest);
    let left = hand_over_census(&mut flight.topo, &HULL_RIG_SHARDS, &flight.store);
    let counted = crossing_requests_refused(&mut flight.topo);
    println!(
        "[{label}] reading: {} of {} steps came again, the longest wait {longest} ticks; {} ticks read after the flight; \
         requests refused: {} late, {} from a sender that does not hold the hull",
        run.came.len(),
        steps.len(),
        run.held.len(),
        counted.0,
        counted.1,
    );

    let mut control_flight = fly();
    let mut control = AfterFlight::default();
    control.step(&mut control_flight, run.held.len());
    let difference = run.first_difference(&control);
    assert!(
        difference.is_none(),
        "[{label}] (ii) the late copies change what the shards hold at {}",
        difference.unwrap_or_default(),
    );
    assert_eq!(
        open, None,
        "[{label}] a late copy leaves nothing open after {life} ticks"
    );
    let holders = run.trace.holders();
    println!("{}", holders.line(&format!("[{label}] (i) the holder")));
    holders.assert_one(&format!("[{label}] (i) one holder at each tick"));
    for thing in &flight.things {
        let parents = run.trace.row_authors(
            &[SYSTEM_7_BOOK, GALAXY_BOOK],
            FrameRef::ShipLocal { ship: *thing },
        );
        println!(
            "{}",
            parents.line(&format!("[{label}] (i) the parents of {thing}"))
        );
        assert_eq!(
            parents.doubled,
            vec![],
            "[{label}] (i) at most one parent states {thing}'s row at each instant",
        );
    }
    assert_eq!(
        (left, counted),
        (nothing_left(), refused),
        "[{label}] (iv) after another {rest} ticks nothing of a hand-over is left; and the requests refused (late, from a \
         sender that does not hold the hull)",
    );
}

/// A player flies by its stick out of System 7, back and out again, and on until its copy at the seam goes.
fn a_player_flies_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9315, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, player) =
        boot_hull_cell_with_store(&fabric, &stick, 20.0, false);
    fabric.keep_sent(MsgClass::Saga);
    for (value, to) in [(1, GALAXY), (-1, SHARD), (1, GALAXY)] {
        stick.set(value);
        fly_on(&mut topo, "the player crosses", |t| {
            crossed_to(t, to, player)
        });
    }
    fly_on(&mut topo, "the player's copy at the seam goes", |t| {
        held(t, SHARD, player).is_none() & (copies_registered(t, GALAXY) == 0)
    });
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [1, -1],
        things: vec![player],
    }
}

/// A loose thing coasts at 3 m/s out of System 7, back and out again. The law flies it; the cell only turns it round at the
/// far side of a seam, as a wall would.
fn a_loose_thing_coasts_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9316, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, _player) =
        boot_hull_cell_with_store(&fabric, &stick, 20.0, false);
    let thing = EntityId::pack(
        EntityKind::Debris,
        u32::try_from(SHARD.0).expect("the node id fits"),
        0x0C15,
        0,
    );
    seed_loose(
        &mut topo,
        SHARD,
        SYSTEM,
        thing,
        frame_of(SYSTEM),
        DVec3::ZERO,
        DVec3::new(0.0, 0.0, 3.0),
    );
    fabric.keep_sent(MsgClass::Saga);
    let settled = vd_sim::stub::TransientStatus::Held { outbound: None };
    for (from, to) in [(SHARD, GALAXY), (GALAXY, SHARD), (SHARD, GALAXY)] {
        let mut owned = world_of(&mut topo, from).resource_mut::<vd_sim::stub::OwnedTransients>();
        let mut turned = owned.0.remove(&thing).expect("the holder has the thing");
        turned.pose.vel = -turned.pose.vel;
        owned.0.insert(thing, turned);
        fly_on(&mut topo, "the loose thing crosses", |t| {
            let on = |t: &mut Topology, node| {
                let owned = world_of(t, node).resource::<vd_sim::stub::OwnedTransients>();
                owned.0.get(&thing).map(|copy| copy.status)
            };
            (on(t, to) == Some(settled)) & on(t, from).is_none()
        });
    }
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [0, 0],
        things: vec![thing],
    }
}

/// The motion that the galaxy states for the hull, if it carries it.
fn hull_in_the_galaxy(topo: &mut Topology) -> Option<vd_sim::stub::authored::AuthoredMotion> {
    world_of(topo, GALAXY)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(hull_realm())
}

/// A player boards the berthed hull by its stick, and its stick then flies the hull out of System 7, back and out again.
/// The hull's engine is 2 m/s², so that the pilot can turn it. The pilot flies on to 100 m from System 7's centre and
/// brakes there until the hull stands (★ CORRECTED after the first run: the hull stood 2 m past the seam, drifted back and
/// crossed a fourth time in the rest).
fn a_hull_flies_out_back_and_out() -> Flight {
    let fabric = FaultFabric::new(0x0051_9317, 2);
    let stick = Stick::default();
    let (mut topo, store, _session, pilot) = boot_hull_cell_with_store(&fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    fabric.keep_sent(MsgClass::Saga);
    stick.set(1);
    fly_on(&mut topo, "the pilot boards", |t| {
        crossed_to(t, HULL_NODE, pilot)
    });
    for (value, to) in [(1, GALAXY), (-1, SHARD), (1, GALAXY)] {
        stick.set(value);
        fly_on(&mut topo, "the hull crosses", |t| hull_holders(t) == [to]);
    }
    fly_on(&mut topo, "the hull flies on, clear of the seam", |t| {
        hull_in_the_galaxy(t).is_some_and(|motion| motion.metres().z < -100.0)
    });
    stick.set(-1);
    fly_on(&mut topo, "the pilot brakes the hull", |t| {
        hull_in_the_galaxy(t).is_some_and(|motion| motion.vel_mps().z >= 0.0)
    });
    Flight {
        fabric,
        topo,
        store,
        stick,
        sways: [1, -1],
        things: vec![hull_entity(), pilot],
    }
}

#[test]
fn g_retired_a_players_late_steps_change_nothing() {
    late_steps_change_nothing(
        "G-RETIRED, a player",
        a_player_flies_out_back_and_out,
        (3, 0),
    );
}

#[test]
fn g_retired_a_loose_things_late_steps_change_nothing() {
    late_steps_change_nothing(
        "G-RETIRED, a loose thing",
        a_loose_thing_coasts_out_back_and_out,
        (0, 0),
    );
}

#[test]
fn g_retired_a_hulls_and_its_pilots_late_steps_change_nothing() {
    late_steps_change_nothing("G-RETIRED, a hull", a_hull_flies_out_back_and_out, (2, 2));
}

// ── ★ G-REHOME-AGAIN (ADDED after a review of part 2d; the step 1 plan's §3.70 item 7): after a re-home, out once more ──
//
// The orchestrator refuses a request that is older than its subject's head. A re-home gives the thing to its old shard at a
// NEWER fence, so that shard's next request must state the newer fence. A thing flies out of System 7; the galaxy's shard
// dies when the directory names it; the re-home brings the thing back; it flies on toward the dead galaxy; then the
// galaxy's shard lives again:
// (a) the re-home brings the thing back: System 7 holds it, and the directory names System 7. ★ CORRECTED by ruling PH50
//     (F4; the plan's §3.77, G-REHOME-ENDS): its hand-over ends too, for a player as for a hull, at most 40 ticks after the
//     death. Until F4 a player's hand-over waited on without end (D-36: the gateway still looked at the dead shard for the
//     player's picture);
// (b) toward the dead galaxy at least one request is refused as such. The check of the fence comes first, so the request
//     passed it;
// (c) the galaxy's shard lives again: the thing crosses into the galaxy and this hand-over ends;
// (d) no request was refused as late or from a wrong sender; at each tick at most one live shard simulates the thing, and
//     at most one parent states a hull's row;
// (e) ★ ADDED after the first run: for two lives of the rows more the thing stays in the galaxy at its fence, and System 7
//     places nothing. ★ CORRECTED by PH50 (G-REHOME-ENDS): no copy of the re-home comes to System 7 any more, because no
//     hand-over stays.
//
// ★ F4's GATES (ADDED by ruling PH50; the step 1 plan's §3.77 item 10), on the same rig:
// - G-REHOME-STICK: the stick of a thing's player works after the return as before it left, on two pairs of realms. It
//   takes the place of the pin of D-36;
// - G-REHOME-PICTURE: the galaxy dies after its picture reached the client; the player's one picture is then its star
//   system's again;
// - G-LATE-HEAD: an older head, sent a second time, moves nothing;
// - G-FORMER-HOLDER: a reading with the galaxy's shard only cut off;
// - G-REHOME-PARENT: a hull's chain of realms names the parent that holds it;
// - THE LOG-OUT: a reading that states a defect older than F4.

/// One side of a leaver's seam: its shard, the realm that the shard holds, and the name of that realm's book in the trace.
#[derive(Clone, Copy)]
struct Side {
    node: NodeId,
    realm: RealmId,
    book: &'static str,
}

const PLANET_BOOK: &str = "the planet's book";

/// ★ A THING THAT FLIES OUT OF ITS HOME REALM with its stick held outward, and what the gate reads of it at each tick.
struct Leaver {
    fabric: FaultFabric,
    topo: Topology,
    /// The client's stick: the player's own, or the pilot's.
    stick: Stick,
    /// The key under which the directory names its holder.
    key: DirectoryKey,
    thing: EntityId,
    /// The realm that it leaves, and that a re-home brings it back to.
    home: Side,
    /// The realm that it enters, whose shard dies.
    far: Side,
    /// The shards of the rig.
    shards: Vec<NodeId>,
    trace: Trace,
    /// The most live shards that simulated it at one tick.
    most: usize,
}

/// What a leaver's way out and its return read, in ticks.
#[derive(Debug)]
struct Returned {
    /// From the start to the commit that names the far shard.
    committed: Option<u64>,
    /// The fence of that commit.
    left_at: Option<Fence>,
    /// From the death of the far shard until the home shard holds the thing and the directory names it.
    back: Option<u64>,
    /// From the death until its hand-over is at its end too.
    ended: Option<u64>,
}

impl Leaver {
    /// Step at most `max` ticks until `over` holds, and read the thing at each one; the count of ticks, or `None`.
    fn until(&mut self, max: u64, over: impl Fn(&mut Leaver) -> bool) -> Option<u64> {
        for n in 1..=max {
            tick(&mut self.topo);
            for side in [self.home, self.far] {
                self.trace
                    .note_book(side.book, head_book(&mut self.topo, side.node, side.realm));
            }
            let simulating = self
                .live_shards()
                .into_iter()
                .filter(|node| simulates_on(&mut self.topo, *node, self.thing))
                .count();
            self.most = self.most.max(simulating);
            if over(self) {
                return Some(n);
            }
        }
        None
    }

    fn live_shards(&self) -> Vec<NodeId> {
        let dead = self.topo.dead_nodes();
        self.shards
            .iter()
            .copied()
            .filter(|node| !dead.contains(node))
            .collect()
    }

    /// Whether the thing is at `node`: the directory names `node`, and `node` is the one live shard that simulates it or
    /// carries it as a driven child.
    fn is_at(&mut self, node: NodeId) -> bool {
        let carried = RealmId::Ship(self.thing);
        let holders: Vec<NodeId> = self
            .live_shards()
            .into_iter()
            .filter(|node| {
                let carries = world_of(&mut self.topo, *node)
                    .resource::<vd_sim::stub::authored::MovingChildren>()
                    .moves(carried);
                carries | simulates_on(&mut self.topo, *node, self.thing)
            })
            .collect();
        let named = head_of(&mut self.topo, self.key).map(|record| record.authority.node());
        (holders == [node]) & (named == Some(node))
    }

    /// Whether the thing is at `node` and no hand-over is open.
    fn is_settled_at(&mut self, node: NodeId) -> bool {
        let at_rest = live_sagas(&mut self.topo) == 0;
        self.is_at(node) & at_rest
    }

    /// [`loses_its_words`] in this run.
    fn loses_its_words(&mut self, from: NodeId, to: NodeId, is_lost: bool) {
        loses_its_words(&self.fabric, &mut self.topo, from, to, is_lost);
    }

    /// Fly out of the home realm until the directory names the far shard: the ticks, and the head's fence then.
    fn fly_to_the_commit(&mut self) -> (Option<u64>, Option<Fence>) {
        let committed = self.until(1_200, |run| {
            saga_states(&mut run.topo)
                .iter()
                .any(|state| state.starts_with("Demoting"))
        });
        let left_at = head_of(&mut self.topo, self.key).map(|record| record.fence);
        (committed, left_at)
    }

    /// Wait for the re-home: the ticks until the thing is home, and until its hand-over ended too.
    fn home_again(&mut self) -> (Option<u64>, Option<u64>) {
        let home = self.home.node;
        let back = self.until(1_500, |run| run.is_at(home));
        let more = if live_sagas(&mut self.topo) == 0 {
            Some(0)
        } else {
            self.until(200, |run| run.is_settled_at(home))
        };
        let ended = back.zip(more).map(|(back, more)| back + more);
        (back, ended)
    }

    /// Fly out of the home realm, let the far shard die at the commit, and wait for the re-home.
    fn out_and_re_homed(&mut self) -> Returned {
        let (committed, left_at) = self.fly_to_the_commit();
        self.fabric.kill(self.far.node);
        let (back, ended) = self.home_again();
        Returned {
            committed,
            left_at,
            back,
            ended,
        }
    }

    /// The copies of a re-home that the home shard refused: (by its row, by the thing's own state, by the directory's head).
    fn re_homes_refused(&mut self) -> (u64, u64, u64) {
        let read = stats(&mut self.topo, self.home.node);
        (
            read.re_home_redelivered,
            read.re_homes_late,
            read.placing_steps_refused,
        )
    }

    /// The requests that the orchestrator refused toward a dead shard.
    fn refused_toward_the_dead(&mut self) -> u64 {
        world_of(&mut self.topo, ORCH)
            .resource::<vd_node::saga_runtime::SagaRuntimeRes>()
            .crossing_dest_dead()
    }

    /// The player's velocity on `node`, where `node` simulates it.
    fn velocity_on(&mut self, node: NodeId) -> Option<DVec3> {
        held(&mut self.topo, node, self.thing)
            .filter(|h| h.simulates)
            .map(|h| h.pose.vel)
    }

    /// Set the stick, and count the ticks until the player on `node` moves at `speed_mps` along `out`: at most 40.
    fn stick_to(&mut self, value: i32, node: NodeId, out: DVec3, speed_mps: f64) -> Option<u64> {
        self.stick.set(value);
        self.until(40, |run| {
            run.velocity_on(node).map(|vel| vel.dot(out)) == Some(speed_mps)
        })
    }

    /// Wait until the player cruises outward at its home, read what its stick does there, and hold the stick outward again:
    /// the direction of the way out, and the answer.
    fn stick_at_home(&mut self) -> (DVec3, StickAnswer) {
        let home = self.home.node;
        let cruises = self.until(40, |run| {
            run.velocity_on(home).map(DVec3::length) == Some(CRUISE_MPS)
        });
        assert!(
            cruises.is_some(),
            "the fixture: the player cruises at its home within 40 ticks",
        );
        let out = self
            .velocity_on(home)
            .expect("the home shard simulates the player")
            / CRUISE_MPS;
        let answer = self.stick_answers(home, out);
        self.stick.set(1);
        (out, answer)
    }

    /// ★ THE STICK'S ANSWER on `node` (G-REHOME-STICK): the ticks until a player that flies outward at the rig's cruise
    /// stops when its stick is let go, and then until it flies inward at that cruise with its stick inward; with its speed
    /// along `out` at the end of each part.
    fn stick_answers(&mut self, node: NodeId, out: DVec3) -> StickAnswer {
        let stops = self.stick_to(0, node, out, 0.0);
        let still = self.velocity_on(node).map(|vel| vel.dot(out));
        let turns = self.stick_to(-1, node, out, -CRUISE_MPS);
        let inward = self.velocity_on(node).map(|vel| vel.dot(out));
        StickAnswer {
            stops,
            still,
            turns,
            inward,
        }
    }
}

/// The rig's suit: its cruise, in metres a second.
const CRUISE_MPS: f64 = 2.0;

/// What a player's stick does, as [`Leaver::stick_answers`] reads it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct StickAnswer {
    /// The ticks from the released stick to the stop.
    stops: Option<u64>,
    /// The speed along the way out then.
    still: Option<f64>,
    /// The ticks from the stick inward to the cruise inward.
    turns: Option<u64>,
    /// The speed along the way out then.
    inward: Option<f64>,
}

/// The client's session.
fn session_of(topo: &mut Topology) -> SessionId {
    with_client(topo, |client| client.session()).expect("the client is logged in")
}

/// What the gateway holds for the client's session: its open pictures (the shard, the subscription), and its chain of
/// realms from the root.
fn pictures_and_chain(topo: &mut Topology) -> (Vec<(NodeId, SubId)>, Vec<RealmId>) {
    let session = session_of(topo);
    let sessions = world_of(topo, GATEWAY).resource::<GatewaySessions>();
    (sessions.open_subs_of(session), sessions.lineage_of(session))
}

/// The gateway's counters now.
fn gateway_stats(topo: &mut Topology) -> GatewayStats {
    *world_of(topo, GATEWAY).resource::<GatewayStats>()
}

/// The count of the newest frame that the client applied on `sub`.
fn newest_frame_on(topo: &mut Topology, sub: SubId) -> Option<u64> {
    with_client(topo, |client| {
        client.view.last_frame.get(&sub).map(|frame| frame.frame_id)
    })
}

/// The frames refused until now as older than the newest: (by the client, by the gateway).
fn frames_refused(topo: &mut Topology) -> (u64, u64) {
    (
        with_client(topo, |client| client.view.stale_frames_dropped),
        gateway_stats(topo).stale_frames_dropped,
    )
}

/// ★ G-REHOME-AGAIN for the thing that `boot` sends out of System 7: the claims (a) to (e) above. One function for all things.
fn a_rehomed_thing_leaves_again(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let way = run.out_and_re_homed();
    let back_at = head_of(&mut run.topo, run.key);
    let stayed = saga_states(&mut run.topo);
    let before = run.refused_toward_the_dead();
    let _ = run.until(200, |_| false);
    let toward_the_dead = run.refused_toward_the_dead() - before;
    let while_dead = crossing_requests_refused(&mut run.topo);
    // The shard that comes back keeps its own world, as a shard that was cut off does.
    let far = run.far.node;
    drop(run.fabric.reregister(far));
    let again = run.until(1_200, |run| run.is_settled_at(far));
    let refused = crossing_requests_refused(&mut run.topo);
    // (e) past the life of System 7's rows.
    let in_the_galaxy = head_of(&mut run.topo, run.key);
    let copies = run.re_homes_refused();
    let _ = run.until(2 * u64::from(armed_rows_life_ticks()), |_| false);
    let copies_after = run.re_homes_refused();
    let refused_then = (
        copies_after.0 - copies.0,
        copies_after.1 - copies.1,
        copies_after.2 - copies.2,
    );
    let still = (run.is_settled_at(far), head_of(&mut run.topo, run.key));
    println!(
        "[{label}] reading: out after {:?} ticks at {:?}; back after {:?} ticks at {:?}, its hand-over at its end after \
         {:?} ticks, the hand-overs open then {stayed:?}; {toward_the_dead} requests refused toward the dead galaxy; in \
         the galaxy {again:?} ticks after its shard lives again, at {:?}; requests refused as late or from a wrong sender \
         {refused:?}; at most {} live shards simulated it; copies of the re-home that System 7 refused by its row, by the \
         state and by the head: {copies:?} until then, {refused_then:?} in two lives of the rows more",
        way.committed,
        way.left_at,
        way.back,
        back_at.map(|record| record.fence),
        way.ended,
        in_the_galaxy.map(|record| record.fence),
        run.most,
    );
    assert!(
        way.committed.is_some(),
        "[{label}] the fixture: the thing leaves System 7, and its saga passes the commit",
    );
    assert!(
        way.back.is_some(),
        "[{label}] (a) the re-home brings the thing back to System 7: head {back_at:?}, sagas {stayed:?}",
    );
    assert!(
        toward_the_dead >= 1,
        "[{label}] (b) a request toward the dead galaxy passes the check of the fence; refused as late or from a wrong \
         sender: {while_dead:?}",
    );
    assert_eq!(
        refused,
        (0, 0),
        "[{label}] (d) no request was refused as late or from a wrong sender",
    );
    assert!(
        run.most <= 1,
        "[{label}] (d) {} live shards simulated the thing at one tick",
        run.most
    );
    let parents = run.trace.row_authors(
        &[run.home.book, run.far.book],
        FrameRef::ShipLocal { ship: run.thing },
    );
    println!("{}", parents.line(&format!("[{label}] (d) the parents")));
    assert_eq!(
        parents.doubled,
        vec![],
        "[{label}] (d) at most one parent states the hull's row at each instant",
    );
    // ★ G-REHOME-ENDS (PH50, F4): no hand-over stays, and no copy of the re-home comes after its end.
    assert!(
        way.ended.is_some_and(|ticks| ticks <= 40),
        "[{label}] (a) G-REHOME-ENDS: the thing is back with its hand-over at its end at most 40 ticks after the death: \
         {:?}, the hand-overs open {stayed:?}",
        way.ended,
    );
    assert!(
        again.is_some(),
        "[{label}] (c) the thing leaves System 7 again when the galaxy's shard lives again: head {:?}, sagas {:?}, \
         refused {refused:?}",
        head_of(&mut run.topo, run.key),
        saga_states(&mut run.topo),
    );
    assert_eq!(
        still,
        (true, in_the_galaxy),
        "[{label}] (e) the thing stays in the galaxy at its fence, and no hand-over is open",
    );
    assert_eq!(
        refused_then,
        (0, 0, 0),
        "[{label}] (e) G-REHOME-ENDS: no copy of the re-home comes to System 7 after the hand-over's end",
    );
}

/// System 7's side of the hull rig, and the galaxy's.
const FROM_SYSTEM_7: Side = Side {
    node: SHARD,
    realm: SYSTEM,
    book: SYSTEM_7_BOOK,
};
const INTO_THE_GALAXY: Side = Side {
    node: GALAXY,
    realm: RealmId::Galaxy(GALAXY_SEED),
    book: GALAXY_BOOK,
};

/// A player that flies out of System 7 into the galaxy by its own stick.
fn a_player_leaves() -> Leaver {
    a_player_leaves_system_7(0x0051_9318, &[])
}

/// [`a_player_leaves`] in a rig whose orchestrator sends its clock to the numbers `spares` too.
fn a_player_leaves_system_7(seed: u64, spares: &[NodeId]) -> Leaver {
    a_player_leaves_system_7_on(FaultFabric::new(seed, 2), spares)
}

/// [`a_player_leaves_system_7`] on the network `fabric`.
fn a_player_leaves_system_7_on(fabric: FaultFabric, spares: &[NodeId]) -> Leaver {
    let stick = Stick::default();
    let (cluster, _store) = hull_crossing_cluster_and(&fabric, 8, spares);
    let (topo, _session, player) = boot_hull_rig(cluster, &fabric, &stick, 20.0, false);
    stick.set(1);
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Entity(player),
        thing: player,
        home: FROM_SYSTEM_7,
        far: INTO_THE_GALAXY,
        shards: HULL_RIG_SHARDS.to_vec(),
        trace: Trace::default(),
        most: 0,
    }
}

/// A player that flies out of its planet's realm into System 7 by its own stick (★ ADDED by PH50; HR4: a second pair of
/// realms, with other shards and no real profile).
fn a_player_leaves_its_planet() -> Leaver {
    a_player_leaves_planet_7(0x0051_931D, &[])
}

/// [`a_player_leaves_its_planet`] in a rig whose orchestrator sends its clock to the numbers `spares` too.
fn a_player_leaves_planet_7(seed: u64, spares: &[NodeId]) -> Leaver {
    a_player_leaves_planet_7_on(FaultFabric::new(seed, 2), spares)
}

/// [`a_player_leaves_planet_7`] on the network `fabric`.
fn a_player_leaves_planet_7_on(fabric: FaultFabric, spares: &[NodeId]) -> Leaver {
    let cluster = p2_cluster_planet_in_system_and(&fabric, 8, spares);
    let run = a_player_in_planet_7(fabric, cluster);
    run.stick.set(1);
    run
}

/// A player who stands still in the realm of the planet 7, on the cluster `cluster` (built on the network `fabric`).
fn a_player_in_planet_7(fabric: FaultFabric, cluster: Topology) -> Leaver {
    let stick = Stick::default();
    let (topo, _session, player) = boot_planet_rig(cluster, &fabric, &stick, PLANET_AT_M);
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Entity(player),
        thing: player,
        home: Side {
            node: SHARD,
            realm: PLANET,
            book: PLANET_BOOK,
        },
        far: Side {
            node: DEST,
            realm: SYSTEM,
            book: SYSTEM_7_BOOK,
        },
        shards: vec![SHARD, DEST],
        trace: Trace::default(),
        most: 0,
    }
}

/// A hull that its pilot flies out of System 7 (the pilot boarded it first, and that hand-over ended).
fn a_hull_leaves() -> Leaver {
    a_hull_leaves_on(FaultFabric::new(0x0051_9319, 2))
}

/// [`a_hull_leaves`] on the network `fabric`.
fn a_hull_leaves_on(fabric: FaultFabric) -> Leaver {
    let (topo, stick, _pilot) = a_piloted_hull(&fabric);
    a_hull_on_its_way(fabric, topo, stick)
}

/// The hull of [`a_piloted_hull`], on its way out of System 7.
fn a_hull_on_its_way(fabric: FaultFabric, topo: Topology, stick: Stick) -> Leaver {
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Ship(hull_entity()),
        thing: hull_entity(),
        home: FROM_SYSTEM_7,
        far: INTO_THE_GALAXY,
        shards: HULL_RIG_SHARDS.to_vec(),
        trace: Trace::default(),
        most: 0,
    }
}

/// The hull rig with a pilot that boarded the berthed hull by its stick and holds it outward. The hull's engine is 2 m/s²,
/// so that the pilot can turn it.
fn a_piloted_hull(fabric: &FaultFabric) -> (Topology, Stick, EntityId) {
    a_piloted_hull_on(fabric, hull_crossing_cluster_and(fabric, 8, &[]).0)
}

/// [`a_piloted_hull`] on the cluster `cluster`, built before.
fn a_piloted_hull_on(fabric: &FaultFabric, cluster: Topology) -> (Topology, Stick, EntityId) {
    let stick = Stick::default();
    let (mut topo, _session, pilot) = boot_hull_rig(cluster, fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    stick.set(1);
    fly_on(&mut topo, "the pilot boards", |t| {
        crossed_to(t, HULL_NODE, pilot)
    });
    (topo, stick, pilot)
}

#[test]
fn g_rehome_again_a_player_that_came_back_leaves_again() {
    a_rehomed_thing_leaves_again("G-REHOME-AGAIN, a player", a_player_leaves);
}

#[test]
fn g_rehome_again_a_hull_that_came_back_leaves_again() {
    a_rehomed_thing_leaves_again("G-REHOME-AGAIN, a hull", a_hull_leaves);
}

/// ★ G-REHOME-STICK (ADDED by ruling PH50, F4; the step 1 plan's §3.77 item 10; it takes the place of the pin of D-36): the
/// stick of a player that a re-home brought back answers as it did before the player left.
///
/// Example: a player flies in System 7 at 2 m/s. It lets the stick go, and its suit stops it within 3 ticks. It flies on
/// into the galaxy, the galaxy's shard dies, and the player is back in System 7. It lets the stick go: the suit stops it
/// within the same count of ticks. Before F4 each stick went to the dead galaxy, and the player flew on at 2 m/s.
fn a_rehomed_player_obeys_its_stick(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let home = run.home.node;
    let (out, before) = run.stick_at_home();
    let way = run.out_and_re_homed();
    let at_the_return = run.velocity_on(home).map(|vel| vel.dot(out));
    let after = run.stick_answers(home, out);
    println!(
        "[{label}] reading: the stick before the player left {before:?}; out after {:?} ticks at {:?}, back after {:?} \
         ticks at {at_the_return:?} m/s outward, its hand-over at its end after {:?} ticks; the stick after the return \
         {after:?}; the gateway's heads of the player that moved a route {} and that moved nothing {}",
        way.committed,
        way.left_at,
        way.back,
        way.ended,
        gateway_stats(&mut run.topo).player_heads_applied,
        gateway_stats(&mut run.topo).player_heads_idle,
    );
    assert_eq!(
        (before.still, before.inward),
        (Some(0.0), Some(-CRUISE_MPS)),
        "[{label}] the fixture: the stick stops the player and turns it round before it leaves",
    );
    assert!(
        (before.stops <= Some(3)) & (before.turns <= Some(3)),
        "[{label}] the fixture: the stick's answer takes at most 3 ticks: {before:?}",
    );
    assert!(
        way.back.is_some(),
        "[{label}] the fixture: the re-home brings the player back: sagas {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        at_the_return,
        Some(CRUISE_MPS),
        "[{label}] the return keeps the player's speed",
    );
    assert_eq!(
        after, before,
        "[{label}] the stick answers after the return as it did before the player left",
    );
}

#[test]
fn g_rehome_stick_a_player_back_in_its_star_system_obeys_its_stick() {
    a_rehomed_player_obeys_its_stick("G-REHOME-STICK, System 7", a_player_leaves);
}

#[test]
fn g_rehome_stick_a_player_back_on_its_planet_obeys_its_stick() {
    a_rehomed_player_obeys_its_stick("G-REHOME-STICK, the planet", a_player_leaves_its_planet);
}

/// ★ G-SLOT-AGAIN ON THE REAL PATH, A LOST WORD (F8-16c, rule B-3; rulings PH42 and PH83; the step 1 plan's §3.125; D-PHYS-1
/// (hhhhhhhhhh); written before its run): both shards die at the commit, the home realm lives again on another computer, and the
/// directory gives the player back to it. In that time each word of the gateway to that computer is lost for good, also the one
/// that the player's stick comes there. Then the line is whole again. Required, within forty ticks behind that: the hand-over is
/// at its end, and the stick answers as it did before the player left.
///
/// ★ CORRECTED before the cure: the first form let the home shard live on, and it PASSED on the text before. That shard holds the
/// player's older copy with its client, so the stick needs no word there.
///
/// PREDICTED on the text before: FAILS, on both pairs of realms (no key does anything). ★ CORRECTED behind its red run: the
/// player does not fly on at 2 m/s in the meantime. Their last stick is past its life, so the suit brakes and they stand.
///
/// **Example.** The computer of System 7 and the galaxy stops, and System 7 starts again on another one. The cable between the
/// gateway and that one is broken just then. The cable is whole again, and `W` moves the player at once. Before, the player stood
/// still until the log-out.
fn a_player_whose_slot_was_lost_obeys_its_stick(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let (old, far) = (run.home.node, run.far.node);
    let (out, before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    run.fabric.kill(far);
    run.fabric.kill(old);
    let _ = run.until(60, |_| false);
    run.home_lives_again(SPARE);
    run.loses_its_words(GATEWAY, SPARE, true);
    let back = run.until(1_500, |run| run.is_at(SPARE));
    let _ = run.until(20, |_| false);
    let flies_on = run.velocity_on(SPARE).map(|vel| vel.dot(out));
    let joined = stats(&mut run.topo, SPARE).input_slots_joined;
    run.loses_its_words(GATEWAY, SPARE, false);
    let ended = run.until(40, |run| run.is_settled_at(SPARE));
    let after = run.stick_answers(SPARE, out);
    println!(
        "[{label}] reading: out after {committed:?} ticks, back after {back:?}; the player flies at {flies_on:?} m/s outward \
         behind the cut, slots joined then {joined}; the hand-over at its end {ended:?} ticks behind the heal; the stick \
         {before:?} before and {after:?} after; the words of the slot said again: {}",
        gateway_stats(&mut run.topo).slots_said_again,
    );
    assert_eq!(
        (back.is_some(), flies_on, joined),
        (true, Some(0.0), 0),
        "[{label}] the fixture: the player is back with no client, because the word was lost"
    );
    assert!(ended.is_some(), "[{label}] the hand-over ends");
    assert_eq!(after, before, "[{label}] the stick answers again");
}

#[test]
fn g_slot_again_a_lost_word_in_a_star_system() {
    let (label, boot) = (
        "G-SLOT-AGAIN, System 7",
        a_player_leaves_system_7_with_a_spare,
    );
    a_player_whose_slot_was_lost_obeys_its_stick(label, boot);
}

#[test]
fn g_slot_again_a_lost_word_on_a_planet() {
    let (label, boot) = (
        "G-SLOT-AGAIN, the planet",
        a_player_leaves_planet_7_with_a_spare,
    );
    a_player_whose_slot_was_lost_obeys_its_stick(label, boot);
}

/// ★ G-SLOT-AGAIN ON THE REAL PATH, A LOST ANSWER (F8-16c, rule B-3; written before its run): a player flies into the next realm. From
/// the commit until ten ticks behind the take-over each word of that realm's shard to the gateway is lost for good, also the one
/// that the player is there. Then the line is whole again. Required, forty ticks behind that: the one open picture is the next
/// realm's, the hand-over is at its end, and the stick answers as it did before.
///
/// PREDICTED on the text before: FAILS, on both pairs of realms (the next realm's picture never opens, and the hand-over stays open).
fn a_player_whose_arrival_was_lost_sees_the_next_realm(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let (far, thing) = (run.far.node, run.thing);
    let (out, before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    run.loses_its_words(far, GATEWAY, true);
    let taken = run.until(60, |run| simulates_on(&mut run.topo, far, thing));
    let _ = run.until(10, |_| false);
    run.loses_its_words(far, GATEWAY, false);
    let ended = run.until(40, |run| run.is_settled_at(far));
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let shards: Vec<NodeId> = pictures.iter().map(|(shard, _)| *shard).collect();
    let after = run.stick_answers(far, out);
    println!(
        "[{label}] reading: out after {committed:?} ticks, taken over after {taken:?} more; the hand-over at its end {ended:?} \
         ticks behind the heal; the pictures {pictures:?}, the chain {chain:?}; the stick {before:?} before and {after:?} after; \
         the words of the slot said again: {}",
        gateway_stats(&mut run.topo).slots_said_again,
    );
    assert!(
        taken.is_some(),
        "[{label}] the fixture: the next shard takes the player over"
    );
    assert!(ended.is_some(), "[{label}] the hand-over ends");
    assert_eq!(shards, [far], "[{label}] the one open picture");
    assert_eq!(after, before, "[{label}] the stick answers");
}

#[test]
fn g_slot_again_a_lost_answer_of_the_galaxy() {
    let label = "G-SLOT-AGAIN, into the galaxy";
    a_player_whose_arrival_was_lost_sees_the_next_realm(label, a_player_leaves);
}

#[test]
fn g_slot_again_a_lost_answer_of_a_star_system() {
    let label = "G-SLOT-AGAIN, into System 7";
    a_player_whose_arrival_was_lost_sees_the_next_realm(label, a_player_leaves_its_planet);
}

/// ★ G-REHOME-PICTURE (ADDED by ruling PH50, F4; the step 1 plan's §3.77 items 1 and 10): the galaxy's shard dies AFTER its
/// picture reached the client and BEFORE its word "promoted" reached the orchestrator. The hand-over then ends by itself,
/// and before F4 the gateway closed the picture of System 7 at that end: no picture and no stick.
///
/// ★ CORRECTED after the first red run: the link closes at the promote, not at the commit. Until the promote the galaxy's
/// shard still needs the directory's answer about the player, and it asks for it over that link.
#[test]
fn g_rehome_picture_a_player_that_saw_the_galaxy_sees_its_star_system_again() {
    let label = "G-REHOME-PICTURE";
    let mut run = a_player_leaves();
    let home = run.home.node;
    let (first_pictures, first_chain) = pictures_and_chain(&mut run.topo);
    let (out, stick_before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    let (far, thing) = (run.far.node, run.thing);
    let promoted = run.until(40, |run| simulates_on(&mut run.topo, far, thing));
    // The galaxy's word "promoted" waits on its link; its picture goes to the gateway.
    hold_link(&run.fabric, far, ORCH, true);
    let seen = run.until(100, |run| {
        let (pictures, _) = pictures_and_chain(&mut run.topo);
        pictures
            .iter()
            .any(|(shard, sub)| (*shard == far) & newest_frame_on(&mut run.topo, *sub).is_some())
    });
    let (both, chain_out) = pictures_and_chain(&mut run.topo);
    run.fabric.kill(far);
    let (back, ended) = run.home_again();
    for _ in 0..COPY_SETTLE_TICKS {
        tick(&mut run.topo);
    }
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let frame_then: Vec<Option<u64>> = first_pictures
        .iter()
        .map(|(_, sub)| newest_frame_on(&mut run.topo, *sub))
        .collect();
    let _ = run.until(10, |_| false);
    let frame_later: Vec<Option<u64>> = first_pictures
        .iter()
        .map(|(_, sub)| newest_frame_on(&mut run.topo, *sub))
        .collect();
    let drawn = with_client(&mut run.topo, |client| {
        client.view.poses.get(&thing).copied()
    });
    let now = now_on(&mut run.topo, home);
    let stick_after = run.stick_answers(home, out);
    println!(
        "[{label}] reading: the pictures at the start {first_pictures:?} and the chain {first_chain:?}; out after \
         {committed:?} ticks, promoted after {promoted:?} more; the galaxy's picture at the client after {seen:?} more, \
         the pictures {both:?}, the chain {chain_out:?}; back after {back:?} ticks, the hand-over at its end after \
         {ended:?}; then the pictures {pictures:?}, the chain {chain:?}; the newest frames {frame_then:?} and 10 ticks \
         later {frame_later:?}; the client draws the player in {:?}, {:?} ticks old; the stick before {stick_before:?} \
         and after {stick_after:?}; closes of the route's own picture refused: {}",
        drawn.map(|pose| pose.frame),
        drawn.map(|pose| now.0.saturating_sub(pose.universe_tick.0)),
        gateway_stats(&mut run.topo).sub_close_refused_authority,
    );
    assert!(
        seen.is_some(),
        "[{label}] the fixture: the galaxy's picture reaches the client"
    );
    assert!(
        back.is_some(),
        "[{label}] the fixture: the re-home brings the player back: sagas {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        pictures, first_pictures,
        "[{label}] the one open picture is System 7's, the same subscription as at the start",
    );
    let grown: Vec<Option<u64>> = frame_then
        .iter()
        .map(|frame| frame.map(|frame| frame + 10))
        .collect();
    assert_eq!(
        frame_later, grown,
        "[{label}] a frame of System 7 comes at each tick"
    );
    assert_eq!(
        drawn.map(|pose| pose.frame),
        Some(frame_of(SYSTEM)),
        "[{label}] the client draws the player in System 7",
    );
    assert_eq!(
        chain, first_chain,
        "[{label}] the chain of realms is the one before the player left",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] the stick answers after the return as it did before the player left",
    );
    assert!(
        ended.is_some_and(|ticks| ticks <= 40),
        "[{label}] the hand-over ends at most 40 ticks after the death: {ended:?}",
    );
}

/// ★ G-LATE-HEAD (ADDED by ruling PH50, F4; the step 1 plan's §3.77 item 10): the head that brought the player home comes a
/// second time, when the player is in the galaxy again at a newer fence. It moves nothing.
#[test]
fn g_late_head_an_older_head_does_not_take_the_stick_away() {
    let label = "G-LATE-HEAD";
    let mut run = a_player_leaves();
    let home = run.home.node;
    let (out, stick_at_home) = run.stick_at_home();
    let way = run.out_and_re_homed();
    let at_home = head_of(&mut run.topo, run.key);
    let far = run.far.node;
    drop(run.fabric.reregister(far));
    let again = run.until(1_200, |run| run.is_settled_at(far));
    let in_the_galaxy = head_of(&mut run.topo, run.key);
    let idle_before = gateway_stats(&mut run.topo).player_heads_idle;
    run.fabric.send_again(&SentCopy {
        from: ORCH,
        to: GATEWAY,
        class: MsgClass::Saga,
        bytes: vd_sim::io::bytes(
            postcard::to_allocvec(&InterShardFlow::DirectoryReply(DirectoryReply::Head {
                key: run.key,
                record: at_home,
            }))
            .expect("a head encodes"),
        ),
    });
    let _ = run.until(COPY_SETTLE_TICKS as u64, |_| false);
    let idle = gateway_stats(&mut run.topo).player_heads_idle - idle_before;
    let answer = run.stick_answers(far, out);
    println!(
        "[{label}] reading: the stick at home {stick_at_home:?}; {way:?}; home at {:?}, in the galaxy again after \
         {again:?} ticks at {:?}; after the late head the stick in the galaxy {answer:?}; heads that moved nothing \
         +{idle}",
        at_home.map(|record| record.fence),
        in_the_galaxy.map(|record| record.fence),
    );
    assert!(
        way.back.is_some() & way.ended.is_some() & again.is_some(),
        "[{label}] the fixture (★ ADDED after the controls): the player comes back, that hand-over ends, and the player is \
         in the galaxy again: {way:?}, {again:?}",
    );
    assert_eq!(
        (
            at_home.map(|record| (record.authority.node(), record.fence)),
            in_the_galaxy.map(|record| (record.authority.node(), record.fence)),
        ),
        (Some((home, Fence(3))), Some((far, Fence(4)))),
        "[{label}] the fixture: home at fence 3, then in the galaxy at fence 4",
    );
    assert_eq!(
        (answer.still, answer.inward),
        (Some(0.0), Some(-CRUISE_MPS)),
        "[{label}] the stick still works in the galaxy: {answer:?}",
    );
    assert_eq!(
        idle, 1,
        "[{label}] the gateway counts the head that moved nothing"
    );
}

/// What a cut-off of the far shard read, in ticks.
#[derive(Debug)]
struct CutOff {
    /// From the start to the commit that names the far shard.
    committed: Option<u64>,
    /// The fence of that commit (★ ADDED by F6-1, ruling PH55: a re-home's fence is the next one).
    left_at: Option<Fence>,
    /// From the commit to the order to promote.
    ordered: Option<u64>,
    /// From the cut until the home shard holds the thing and the directory names it (★ CHANGED by F6-1: "holds" is
    /// [`Leaver::holds_on`], so a hull that the home shard carries counts as a player that it simulates does).
    back: Option<u64>,
}

impl Leaver {
    /// ★ THE FAR SHARD IS ONLY CUT OFF from the orchestrator, in both directions, at the order to promote (before it, that
    /// shard has no answer of the directory about the player, so it refuses a late promote). The orchestrator takes it as
    /// dead and gives the player back; the player then holds its stick at `stick`; and the links are good again after
    /// [`CUT_OFF_TICKS`], so the promote that waited on them reaches the far shard.
    fn cut_off(&mut self, stick: i32) -> CutOff {
        let (committed, left_at) = self.fly_to_the_commit();
        let (home, far) = (self.home.node, self.far.node);
        let ordered = self.until(40, |run| {
            saga_states(&mut run.topo)
                .iter()
                .any(|state| state.starts_with("Promoting"))
        });
        let cut_at = self.topo.tick();
        self.fabric
            .flap(ORCH, far, TickId(cut_at.0 + CUT_OFF_TICKS));
        hold_link(&self.fabric, far, ORCH, true);
        let back = self.until(CUT_OFF_TICKS, |run| {
            let named = head_of(&mut run.topo, run.key).map(|record| record.authority.node());
            (named == Some(home)) & run.holds_on(home)
        });
        self.stick.set(stick);
        while self.topo.tick().0 < cut_at.0 + CUT_OFF_TICKS {
            let _ = self.until(1, |_| false);
        }
        hold_link(&self.fabric, far, ORCH, false);
        CutOff {
            committed,
            left_at,
            ordered,
            back,
        }
    }

    /// Whether `node` holds the thing: it simulates it, or it carries it as a driven child (a hull). ★ ADDED by F6-1
    /// (ruling PH55; the step 1 plan's §3.86 item 4), from [`Leaver::is_at`]'s own question.
    fn holds_on(&mut self, node: NodeId) -> bool {
        let carries = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .moves(RealmId::Ship(self.thing));
        carries | simulates_on(&mut self.topo, node, self.thing)
    }

    /// How many live shards hold the thing at this tick ([`Leaver::holds_on`]).
    fn holders(&mut self) -> usize {
        self.live_shards()
            .into_iter()
            .filter(|node| self.holds_on(*node))
            .count()
    }

    /// Whether `node`'s frames carry the thing as a retained ghost: a copy that a demote made, granted and not departing,
    /// whose hand-over hold as a source is still open (the shard's own emit rule, read from the outside).
    fn shows_a_ghost_on(&mut self, node: NodeId) -> bool {
        let thing = self.thing;
        let ghost = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .any(|dot| {
                let retained = matches!(
                    dot.authority,
                    vd_sim::authority::Authority::Ghost { source_fence, .. } if source_fence != Fence::GENESIS
                );
                (dot.entity == thing) & retained & dot.granted & !dot.departing
            });
        let held = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::HandoffHolds>()
            .0
            .contains_key(&(thing, vd_sim::stub::HoldRole::Source));
        ghost & held
    }

    /// ★ F6-1's count (ruling PH55; the step 1 plan's §3.86 item 4): step `ticks` ticks, and count the ticks in which two
    /// or more live shards hold the thing, and the ticks in which `node`'s frames carry its retained ghost. `pilot` moves
    /// the stick after each tick (★ ADDED with the hull cell's correction).
    fn count_holders(
        &mut self,
        ticks: u64,
        node: NodeId,
        pilot: impl Fn(&mut Leaver),
    ) -> (u64, u64) {
        let doubled = std::cell::Cell::new(0_u64);
        let ghost = std::cell::Cell::new(0_u64);
        let _ = self.until(ticks, |run| {
            doubled.set(doubled.get() + u64::from(run.holders() >= 2));
            ghost.set(ghost.get() + u64::from(run.shows_a_ghost_on(node)));
            pilot(run);
            false
        });
        (doubled.get(), ghost.get())
    }

    /// The thing's velocity on `node`: a driven child that `node` carries (a hull), or a body that it simulates. ★ ADDED
    /// with the hull cell's correction (F6-1; ruling PH55; the step 1 plan's §3.86 item 4).
    fn velocity_of(&mut self, node: NodeId) -> Option<DVec3> {
        let carried = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .motion_of(RealmId::Ship(self.thing))
            .map(|motion| motion.vel_mps());
        carried.or_else(|| self.velocity_on(node))
    }

    /// ★ THE FIXTURE'S PILOT THAT BRINGS THE HULL BACK AND STOPS IT (F6-1's hull cell, corrected after its red run and
    /// again after the build's first run; ruling PH55; the step 1 plan's §3.86 item 4): one stick for the next tick, from
    /// the place and the speed along `out` that `node` authors for the hull. It flies toward the place `stop_m` along
    /// `out`, no faster than the speed from which half the engine's push stops it there, and it lets the stick go within
    /// half a push step of that speed ([`HALF_PUSH_STEP_MPS`]). No stick where `node` does not carry the hull.
    fn bring_back(&mut self, node: NodeId, out: DVec3, stop_m: f64) {
        let stick = world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .motion_of(RealmId::Ship(self.thing))
            .map_or(0, |motion| {
                let off_m = motion.metres().dot(out) - stop_m;
                let speed = motion.vel_mps().dot(out);
                let wanted = -off_m.signum() * (RIG_PUSH_MPS2 * off_m.abs()).sqrt();
                i32::from(speed < wanted - HALF_PUSH_STEP_MPS)
                    - i32::from(speed > wanted + HALF_PUSH_STEP_MPS)
            });
        self.stick.set(stick);
    }

    /// The shard that the gateway's route of the player names.
    fn route(&mut self) -> Option<NodeId> {
        let session = session_of(&mut self.topo);
        world_of(&mut self.topo, GATEWAY)
            .resource::<GatewaySessions>()
            .home_shard_of(session)
    }
}

/// How long the far shard is cut off in G-FORMER-HOLDER: longer than a re-home takes (35 ticks, RUN, §3.70 item 7), and
/// then as long as the player needs to fly from its place of return back through System 7's edge (under 40 ticks at
/// 2 m/s), with a margin.
const CUT_OFF_TICKS: u64 = 120;

/// How long F6-1's cells watch the holders after the repair of the links (★ ADDED by F6-1, ruling PH55): the span of the
/// reading that ran as D-PHYS-1 (uuuu).
const FORMER_HOLDER_WATCH_TICKS: u64 = 600;

/// The push of the hull rig's engine, in m/s² ([`a_piloted_hull`]; ★ ADDED with the hull cell's correction, F6-1). The
/// fixture's pilot brakes on half of it: from a speed `v`, half the push stops the hull in `v² / RIG_PUSH_MPS2` metres.
const RIG_PUSH_MPS2: f64 = 2.0;

/// Half of one push step of the hull rig's pilot (★ ADDED with the hull cell's correction, F6-1): the engine's push for
/// one tick ([`TICK_S`]), halved. The fixture's pilot lets the stick go within it ([`Leaver::bring_back`]).
const HALF_PUSH_STEP_MPS: f64 = RIG_PUSH_MPS2 * TICK_S / 2.0;

/// ★ F6-1's bound (ruling PH55; the step 1 plan's §3.86 item 4): the most ticks in which two shards may hold the thing
/// after the repair of the links. The late promote and the demote after it wait on one lane, and the fabric tries each
/// held message again on its own schedule, so the two can land at most its retry delay apart (2 ticks in these rigs).
const FORMER_HOLDER_DOUBLE_TICKS: u64 = 2;

/// ★ G-FORMER-HOLDER, THE READING (ADDED by ruling PH50, F4; the step 1 plan's §3.77 items 5, 9 and 10): the galaxy's shard
/// was only cut off ([`Leaver::cut_off`]), and the player stays in System 7. What F4 cures: the galaxy's word "the player
/// is here" then moves nothing at the gateway. What it does not cure, and the reading states: the galaxy simulates a
/// second player, and for how long (the class of F1c).
///
/// ★ CORRECTED after the first green run of the other cells: the player lets its stick go for the long wait. Before, it
/// held the stick inward for 500 ticks, flew through the whole of System 7 and left it on the other side.
///
/// ★ ADDED after the controls: the pictures, the chain of realms and the one refused word. Without them this cell passed
/// with the gateway's rule off, because the old word changed the chain only, and the stick stayed right.
///
/// ★ CHANGED by F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): THE READING BECOMES A REQUIREMENT. The re-home orders
/// the shard that the first commit named to demote, so the galaxy's copy stops after the late promote. THE PREDICTION,
/// written before the run: from the repair of the links, over [`FORMER_HOLDER_WATCH_TICKS`] ticks, two shards hold the
/// player in at most [`FORMER_HOLDER_DOUBLE_TICKS`] ticks; before F6-1, in each tick from the late promote to the end
/// (RUN as D-PHYS-1 (uuuu)). The ticks in which the galaxy's frames carry the player's ghost are a reading only.
///
/// ★ CORRECTED after the build's first run (§3.86 item 4): the clause "the gateway refuses the galaxy's word" FAILED AS
/// WRITTEN, because F6-1 removes that word (the galaxy's copy never promotes). The clause now requires no word.
///
/// ★ CORRECTED AGAIN after F8-15a's audit of the order across classes (ruling PH83; the step 1 plan's §3.118): "no
/// word" held only where the order to demote overtakes the late promote, which no real lane allows. A lane that keeps
/// its order brings the promote first and the order right behind it, both in one tick: the galaxy's copy says one word,
/// and the gateway refuses it. The clause now requires at most that one word; what it may move, the clauses beside it
/// say.
///
/// ★ ADDED after the build's second run (§3.86 item 4): THE GHOST BECOMES A REQUIREMENT. In that run the galaxy's frames
/// carried a ghost of the player in 55 ticks, at the galaxy's centre, where an arrival is made: the demote opened a hold
/// for a copy that it only fenced. Required now: the galaxy's frames carry no ghost of the player (0 ticks).
#[test]
fn g_former_holder_the_galaxys_late_word_does_not_move_the_player() {
    let label = "G-FORMER-HOLDER";
    let mut run = a_player_leaves();
    let (first_pictures, first_chain) = pictures_and_chain(&mut run.topo);
    let (home, far) = (run.home.node, run.far.node);
    let (_, stick_before) = run.stick_at_home();
    let cut = run.cut_off(-1);
    run.stick.set(0);
    let (doubled, ghost) = run.count_holders(FORMER_HOLDER_WATCH_TICKS, far, |_| ());
    let refused = gateway_stats(&mut run.topo).former_holder_words_refused;
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let route = run.route();
    run.stick.set(1);
    let outward = run.until(40, |run| {
        run.velocity_on(home).map(DVec3::length) == Some(CRUISE_MPS)
    });
    let out = run
        .velocity_on(home)
        .map_or(DVec3::ZERO, |vel| vel / CRUISE_MPS);
    let stick_after = run.stick_answers(home, out);
    println!(
        "[{label}] reading: {cut:?}, cut off for {CUT_OFF_TICKS} ticks; after the links are good again: two shards hold \
         the player in {doubled} of {FORMER_HOLDER_WATCH_TICKS} ticks (at most {} at one tick), and the galaxy's frames \
         carry its ghost in {ghost} ticks; the words of a former holder refused {refused}; the route {route:?}, the \
         pictures {pictures:?}, the chain {chain:?}; outward again after {outward:?} ticks; the stick before \
         {stick_before:?} and after {stick_after:?}; the head {:?}; the sagas {:?}",
        run.most,
        head_of(&mut run.topo, run.key),
        saga_states(&mut run.topo),
    );
    assert!(
        cut.committed.is_some() & cut.ordered.is_some() & cut.back.is_some(),
        "[{label}] the fixture: the player leaves, the galaxy's shard is ordered to promote it, the orchestrator takes \
         that shard as dead, and the player is back in System 7: {cut:?}",
    );
    assert!(
        doubled <= FORMER_HOLDER_DOUBLE_TICKS,
        "[{label}] ★ F6-1: from the repair of the links, two shards hold the player in at most \
         {FORMER_HOLDER_DOUBLE_TICKS} ticks: {doubled} of {FORMER_HOLDER_WATCH_TICKS}",
    );
    assert_eq!(
        ghost, 0,
        "[{label}] ★ F6-1: the galaxy's frames carry no ghost of the player, because a fenced copy opens no hold",
    );
    assert_eq!(
        route,
        Some(home),
        "[{label}] the route names System 7's shard, the one that the directory names",
    );
    // ★ CORRECTED by F6-1's run (ruling PH55; the step 1 plan's §3.86 item 4): before F6-1 the galaxy's late promote
    // made its copy say "the player is here", and the gateway refused that word (F4's rule, which keeps its own tests
    // in the gateway's crate). Now the order to demote stands right behind that promote: the galaxy's copy says one
    // word at most, in the one tick that brings both, and no word where the order comes first (F8-15a's audit).
    assert!(
        refused <= 1,
        "[{label}] ★ F6-1: the galaxy's copy says at most the one word of its late promote: {refused} refused"
    );
    assert_eq!(
        (pictures, chain),
        (first_pictures, first_chain),
        "[{label}] the pictures and the chain of realms are the ones before the player left",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] the stick answers in System 7 as it did before the player left",
    );
}

/// ★ G-FORMER-HOLDER b (ADDED after the first red run of F4's gates; the step 1 plan's §3.78): the same cut-off, and then
/// the player leaves System 7 again. The galaxy's shard still simulates the body of its late promote, at fence 2, and the
/// player's next hand-over comes to it at fence 4. Before F4 that promote STOPPED the galaxy's shard, and with it
/// everyone in the galaxy (an older fault: part 2b's state guard did not know a body owned at an older fence).
///
/// ★ ADDED after a review of F4 (§3.80): the client never draws the player at the place of that older body. The input slot
/// finds a body that simulates, so the galaxy's shard can say "the player is here" before the promote. THE PREDICTION, written
/// before the run: the place drawn moves by at most 0.5 m from one tick to the next (5 ticks at the cruise of 2 m/s), from
/// the repair of the links until the second hand-over ended. The envelope of that hand-over reaches the old body before the
/// slot does, and it gives the body the player's own place.
/// ★ CORRECTED after the first run: the prediction also said that the old body stands tens of metres away, and the cell read
/// it at the repair of the links, when the galaxy's shard held an empty slot (0.0 m). Now the cell reads the old body at each
/// tick while the directory still names System 7, and it requires that the old body stands at least 1 m from the player. So
/// a picture of the old body would be a step that the first claim refuses.
#[test]
fn g_former_holder_b_a_player_that_leaves_again_does_not_stop_the_galaxys_shard() {
    let label = "G-FORMER-HOLDER b";
    let mut run = a_player_leaves();
    let (home, far, thing) = (run.home.node, run.far.node, run.thing);
    let (out, _) = run.stick_at_home();
    let cut = run.cut_off(1);
    // System 7 stands at the galaxy's centre, so a distance along the way out reads the same in both realms.
    let along = |pose: StampedPose| {
        let place = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
        place.dot(out)
    };
    // Each tick: the place drawn, and how far from it the older body stands while the directory names System 7.
    let drawn_m = std::cell::RefCell::new(Vec::new());
    let apart_m = std::cell::RefCell::new(Vec::new());
    let again = run.until(600, |run| {
        let named = head_of(&mut run.topo, run.key).map(|record| record.authority.node());
        let drawn = run.drawn().map(along);
        let old_body = held(&mut run.topo, far, thing)
            .filter(|h| h.simulates & (named == Some(home)))
            .map(|h| along(h.pose));
        apart_m
            .borrow_mut()
            .extend(drawn.zip(old_body).map(|(drawn, old)| old - drawn));
        drawn_m.borrow_mut().push(drawn);
        let ended = live_sagas(&mut run.topo) == 0;
        ended & (named == Some(far)) & simulates_on(&mut run.topo, far, thing)
    });
    let bodies = [home, far].map(|node| {
        world_of(&mut run.topo, node)
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .filter(|dot| (dot.entity == thing) & dot.authority.simulates())
            .count()
    });
    let route = run.route();
    let head =
        head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence));
    let answer = run.stick_answers(far, out);
    let drawn_m: Vec<f64> = drawn_m.into_inner().into_iter().flatten().collect();
    let largest_step_m = drawn_m
        .windows(2)
        .map(|pair| (pair[1] - pair[0]).abs())
        .fold(0.0, f64::max);
    let apart_m = apart_m.into_inner();
    let nearest_m = apart_m
        .iter()
        .map(|m| m.abs())
        .fold(f64::INFINITY, f64::min);
    println!(
        "[{label}] reading: {cut:?}, cut off for {CUT_OFF_TICKS} ticks; in the galaxy again {again:?} ticks after the links \
         are good, the head {head:?}, the route {route:?}; the bodies that simulate the player in System 7 and in the \
         galaxy {bodies:?} (at most {} shards at one tick); the client drew the player from {:?} to {:?} m out, with a \
         largest step of {largest_step_m} m from one tick to the next; the older body stood in {} ticks before the second \
         commit, from {:?} to {:?} m ahead of the place drawn, {nearest_m} m at the nearest; the stick there {answer:?}",
        run.most,
        drawn_m.first(),
        drawn_m.last(),
        apart_m.len(),
        apart_m.first(),
        apart_m.last(),
    );
    assert!(
        cut.committed.is_some() & cut.ordered.is_some() & cut.back.is_some(),
        "[{label}] the fixture: the player leaves, the galaxy's shard is ordered to promote it, the orchestrator takes \
         that shard as dead, and the player is back in System 7: {cut:?}",
    );
    assert!(
        again.is_some(),
        "[{label}] the player is in the galaxy again and its hand-over ended: head {head:?}, sagas {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        (head, route, bodies),
        (Some((far, Fence(4))), Some(far), [0, 1]),
        "[{label}] one body, in the galaxy, at the directory's fence, and the route names it",
    );
    assert_eq!(
        (answer.still, answer.inward),
        (Some(0.0), Some(-CRUISE_MPS)),
        "[{label}] the stick works in the galaxy: {answer:?}",
    );
    // ★ CORRECTED with F6-1 (ruling PH55; the step 1 plan's §3.86 item 4): this clause was the fixture's ("the older body
    // stands apart from the player"), and F6-1 removes that body: the re-home orders the galaxy to demote it. The clause is
    // now the requirement: the older body simulates in at most `FORMER_HOLDER_DOUBLE_TICKS` ticks while the directory
    // names System 7, and its distance is read only where it exists.
    assert!(
        (apart_m.len() as u64 <= FORMER_HOLDER_DOUBLE_TICKS)
            & (apart_m.is_empty() | (nearest_m >= 1.0)),
        "[{label}] ★ F6-1: the older body simulates in at most {FORMER_HOLDER_DOUBLE_TICKS} ticks, and where it exists \
         it stands apart from the player: {nearest_m} m in {} ticks",
        apart_m.len(),
    );
    assert!(
        (largest_step_m > 0.0) & (largest_step_m <= 0.5),
        "[{label}] the client draws the player on its own way out, never at the old body: {largest_step_m} m",
    );
}

/// ★ G-FORMER-HULL (ADDED by F6-1; ruling PH55; the step 1 plan's §3.86 item 4): the cut of [`G-FORMER-HOLDER`] on a hull
/// that its pilot flies from System 7 into the galaxy, so the same rule acts on a ship realm. The galaxy's shard lands the
/// hull at its envelope before the cut, and the re-home plants it in System 7 again. THE PREDICTIONS, written before the
/// run: before F6-1, the galaxy still carries the hull [`FORMER_HOLDER_WATCH_TICKS`] ticks after the repair of the links;
/// after it, two shards hold the hull in at most [`FORMER_HOLDER_DOUBLE_TICKS`] ticks from the repair on, System 7 alone
/// holds it at the end, and the hull's head names System 7 at the fence after the commit's. During the cut both shards
/// hold the hull: the partition's form of D-PHYS-1 (ll), whose cure is F1c, NOT BUILT.
///
/// ★ CORRECTED after the red run (§3.86 item 4): the "before" prediction FAILED AS WRITTEN (175 of 600 ticks, and the
/// galaxy alone held the hull at fence 6 at the end). The stick (-1 from the return on) drove the hull through System 7
/// and out at its far side by a lawful crossing, and its envelope took the place of the stale copy. So in the watch the
/// fixture's pilot stops the hull inside System 7, along the way out that the hull flew before it left. The corrected
/// predictions: before F6-1, two shards hold the hull in each of the 600 ticks, both hold it at the end, and the head
/// names System 7 at fence 3; after F6-1, as above.
///
/// ★ CORRECTED AGAIN after the build's first run (§3.86 item 4): a pilot that only braked FAILED AS WRITTEN. The re-home
/// planted the hull 71 m out, past System 7's 60 m shell (F1 keeps it there while the galaxy's shard is taken as dead),
/// and the hull stopped there; when the galaxy's shard was back, System 7 sent the hull into the galaxy by a lawful
/// crossing (fence 4). So the pilot brings the hull back to the berth, where its way out began, and stops it there
/// ([`Leaver::bring_back`]). The predictions stay as above.
///
/// [`G-FORMER-HOLDER`]: g_former_holder_the_galaxys_late_word_does_not_move_the_player
#[test]
fn g_former_hull_the_galaxy_releases_a_hull_that_a_re_home_took_back() {
    let label = "G-FORMER-HULL";
    let mut run = a_hull_leaves();
    let (home, far) = (run.home.node, run.far.node);
    let _ = run.until(40, |run| {
        run.velocity_of(home).is_some_and(|vel| vel.length() > 0.0)
    });
    let out = run
        .velocity_of(home)
        .filter(|vel| vel.length() > 0.0)
        .map(DVec3::normalize)
        .expect("the fixture: the pilot flies the hull outward");
    let cut = run.cut_off(-1);
    let berth_m = BERTH_M.dot(out);
    let (doubled, ghost) = run.count_holders(FORMER_HOLDER_WATCH_TICKS, far, |run| {
        run.bring_back(home, out, berth_m);
    });
    let head =
        head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence));
    let at_end = [home, far].map(|node| run.holds_on(node));
    let way_at_end = world_of(&mut run.topo, home)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(RealmId::Ship(run.thing))
        .map(|motion| (motion.metres().dot(out), motion.vel_mps().dot(out)));
    println!(
        "[{label}] reading: {cut:?}, cut off for {CUT_OFF_TICKS} ticks; after the links are good again: two shards hold \
         the hull in {doubled} of {FORMER_HOLDER_WATCH_TICKS} ticks, the galaxy's frames carry a ghost in {ghost}; at the \
         end System 7 and the galaxy hold it {at_end:?}, its place (m) and speed (m/s) along its way out on System 7 \
         {way_at_end:?}, the berth at {berth_m} m; the head {head:?}; the sagas {:?}",
        saga_states(&mut run.topo),
    );
    assert!(
        cut.committed.is_some() & cut.ordered.is_some() & cut.back.is_some(),
        "[{label}] the fixture: the hull leaves, the galaxy's shard is ordered to promote it, the orchestrator takes that \
         shard as dead, and the hull is back in System 7: {cut:?}",
    );
    assert_eq!(
        head,
        cut.left_at.map(|fence| (home, fence.next())),
        "[{label}] the hull's head names System 7 at the re-home's fence",
    );
    assert!(
        doubled <= FORMER_HOLDER_DOUBLE_TICKS,
        "[{label}] ★ F6-1: from the repair of the links, two shards hold the hull in at most \
         {FORMER_HOLDER_DOUBLE_TICKS} ticks: {doubled} of {FORMER_HOLDER_WATCH_TICKS}",
    );
    assert_eq!(
        at_end,
        [true, false],
        "[{label}] ★ F6-1: System 7 alone holds the hull at the end"
    );
}

/// ★ G-REHOME-PARENT (ADDED by ruling PH50, F4; the step 1 plan's §3.77 items 1, 4 and 10): after a hull's re-home the
/// orchestrator's note, the realm lifecycle's row and the chain of those aboard name the parent that holds the hull. Before
/// F4 they named the dead galaxy.
///
/// ★ CORRECTED after the first red run: the gate reads EVERY row of the hull (a realm has one parent, so it has one row),
/// from the galaxy down, because this rig states the galaxy as the top of each shard's own coordinate.
/// ★ CORRECTED with F8-15e: the chain of the pilot goes up to the universe, as at its login. Before, the note about the
/// hull took the place of everything above the hull, and in this rig the universe went with it.
#[test]
fn g_rehome_parent_a_hulls_chain_names_the_parent_that_holds_it() {
    let label = "G-REHOME-PARENT";
    let mut run = a_hull_leaves();
    let (_, chain_aboard) = pictures_and_chain(&mut run.topo);
    let rows_aboard = hull_rows(&mut run.topo);
    let way = run.out_and_re_homed();
    for _ in 0..COPY_SETTLE_TICKS {
        tick(&mut run.topo);
    }
    let (_, chain) = pictures_and_chain(&mut run.topo);
    let rows = hull_rows(&mut run.topo);
    let lifecycle =
        world_of(&mut run.topo, ORCH).resource::<vd_node::rlm_runtime::RlmReconcilerRes>();
    let counts = (
        lifecycle.reparents_applied,
        lifecycle.reparents_unresolved,
        lifecycle.exterior_moves_told,
    );
    // The pilot turns the hull round: its push reaches the parent that holds the hull.
    let fast = hull_on_the_way_out(&mut run.topo).map(|(_, out_mps)| out_mps);
    run.stick.set(-1);
    let pushed = run.until(60, |run| {
        hull_on_the_way_out(&mut run.topo).map(|(_, out_mps)| out_mps) < fast
    });
    let from = hull_on_the_way_out(&mut run.topo).map(|(_, out_mps)| out_mps);
    let _ = run.until(20, |_| false);
    let to = hull_on_the_way_out(&mut run.topo).map(|(_, out_mps)| out_mps);
    let braked = from.zip(to).map(|(from, to)| (from - to) / (20.0 * TICK_S));
    println!(
        "[{label}] reading: {way:?}; the pilot's chain aboard in System 7 {chain_aboard:?}, after the return {chain:?}; \
         the lifecycle's rows of the hull {rows_aboard:?} aboard, {rows:?} after the return; (reparents applied, not \
         resolved, gateways told) {counts:?}; the hull outward at {fast:?} m/s; the pilot's stick inward slows it after \
         {pushed:?} ticks, at {braked:?} m/s²",
    );
    assert!(
        way.ended.is_some(),
        "[{label}] the fixture: the re-home brings the hull back, and its hand-over ends"
    );
    assert!(
        braked.is_some_and(|rate| (rate - 2.0).abs() < 1.0e-3),
        "[{label}] the pilot's push turns the hull at its engine's 2 m/s²: {braked:?}",
    );
    let under_system_7 = vec![RealmId::Galaxy(GALAXY_SEED), SYSTEM, hull_realm()];
    assert_eq!(
        chain,
        from_the_universe(&under_system_7),
        "[{label}] the chain of the pilot is the universe, the galaxy, System 7, the hull",
    );
    assert_eq!(
        rows,
        vec![under_system_7],
        "[{label}] the lifecycle holds one row of the hull, under System 7",
    );
}

/// `path`, which starts at the galaxy as this rig's shards do, from the universe down, as a login's chain does.
fn from_the_universe(path: &[RealmId]) -> Vec<RealmId> {
    [&[RealmId::Universe], path].concat()
}

/// Every row that the realm lifecycle holds for the hull: the chain of realms of each, from its top.
fn hull_rows(topo: &mut Topology) -> Vec<Vec<RealmId>> {
    world_of(topo, ORCH)
        .resource::<vd_node::rlm_runtime::RlmReconcilerRes>()
        .ledger()
        .iter()
        .map(|(_, cell)| cell.coord.lineage_realms())
        .filter(|chain| chain.last() == Some(&hull_realm()))
        .collect()
}

// ── ★ M20 (F8-14a; ruling PH83; the step 1 plan's §3.115 item 4 gate 9): one row for one hull, on the real path ───────

/// How long M20 reads the hull's rows after each crossing (ticks): longer than each statement under the old name comes.
const M20_READ_TICKS: u64 = 120;

/// A pilot of M20's hull: its stick, from the hull's distance from the star (m) and its speed outward (m/s).
type HullPilot = fn(f64, f64) -> i32;

/// ★ M20 (F8-14a; the step 1 plan's §3.115 item 4 gate 9, written before its run): a pilot flies a hull out of System 7
/// into the galaxy, back into System 7, and out again. Required, exact, at each of the 120 ticks from each commit on: the
/// realm lifecycle holds ONE row of the hull, and that row stands under the parent that the directory names. At the end of
/// each reading the chain of realms of the pilot's session names the same place.
///
/// Predicted on the code before F8-14a: FAILS after the first crossing. The old parent's last keep-alive, the hull's own
/// and its pilot's name the old lineage, so a second row stands under System 7 ((xxxx), RUN in F4).
///
/// **Example.** A pilot flies the ship out of System 7, turns round for something it forgot, and leaves again. At no moment
/// does the cluster think that the ship is in two places, so no place where the ship was stays awake for it.
#[test]
fn m20_a_hull_that_crosses_out_back_and_out_has_one_row_at_its_place() {
    let fabric = FaultFabric::new(0x0051_9332, 2);
    let (mut topo, stick, _pilot) = a_piloted_hull(&fabric);
    let under = |parent: NodeId| match parent {
        SHARD => vec![RealmId::Galaxy(GALAXY_SEED), SYSTEM, hull_realm()],
        _ => vec![RealmId::Galaxy(GALAXY_SEED), hull_realm()],
    };
    let coast: HullPilot = |_, _| 0;
    // Each leg: the parent it ends at, the pilot until the commit, and the pilot of the reading after it.
    let legs: [(NodeId, HullPilot, HullPilot); 3] = [
        (GALAXY, fly_out, coast),
        (SHARD, fly_to_the_centre, fly_to_the_centre),
        (GALAXY, fly_out, coast),
    ];
    let steer = |t: &mut Topology, pilot: HullPilot| {
        if let Some((out_m, out_mps)) = hull_on_the_way_out(t) {
            stick.set(pilot(out_m, out_mps));
        }
    };
    let mut seen = Vec::new();
    for (to, pilot, after) in legs {
        let crossed = step_until(&mut topo, 2_400, |t| {
            steer(t, pilot);
            let head = head_of(t, DirectoryKey::Ship(hull_entity()));
            head.map(|record| record.authority.node()) == Some(to)
        });
        let (mut most, mut elsewhere) = (0, 0);
        for _ in 0..M20_READ_TICKS {
            let rows = hull_rows(&mut topo);
            most = most.max(rows.len());
            elsewhere += u64::from(rows != [under(to)]);
            steer(&mut topo, after);
            tick(&mut topo);
        }
        let (_, chain) = pictures_and_chain(&mut topo);
        println!(
            "[M20] reading: at the commit after {crossed:?} ticks; in {M20_READ_TICKS} ticks the most rows of the hull at \
             one tick {most}, the ticks with other rows than its place's {elsewhere}, at the end {:?}; the pilot's chain \
             {chain:?}",
            hull_rows(&mut topo),
        );
        let at_its_place = chain == from_the_universe(&under(to));
        seen.push((crossed.is_some(), most, elsewhere, at_its_place));
    }
    assert_eq!(
        seen,
        vec![(true, 1, 0, true); 3],
        "[M20] out, back and out: (the hull crossed; the most rows of the hull at one tick; the ticks with other rows than \
         its place's; the pilot's chain names its place)"
    );
}

/// ★ M21 (F8-14a; the step 1 plan's §3.115 item 4 gate 15; ADDED after the review of F8-14a's code and written before its
/// run): THE NOTE THAT DIES WITH THE ORCHESTRATOR IS SAID AGAIN. A pilot flies a hull out of System 7 into the galaxy, on
/// the shipped mesh (a process that dies takes its held messages with it). While the hull's hand-over runs, the
/// orchestrator's link to the gateway is held, so the note "the hull stands in the galaxy" waits there. The orchestrator
/// dies 2 ticks after the commit, and it starts again from its store 2 ticks later. Required:
/// (1) the fixture: in the cut the pilot's chain of realms still names System 7 above the hull;
/// (2) the chain names the galaxy above the hull within 40 ticks (2 s) of the restart.
///
/// ★ CORRECTED after its first run (FAILED at (1), NOT PREDICTED): (1) compared the whole chain, and the chain of a login
/// also names the Universe above the galaxy, because the gateway plants its home from the Universe down and the rig's
/// hull starts its path at the galaxy. Now both claims read the realm above the hull.
///
/// Predicted with no word at the restart (control 7, and F8-14a's first text): (1) PASSES and (2) FAILS: the chain names
/// System 7 until the hull crosses again.
///
/// ★ SINCE F8-15e (ruling PH83; the step 1 plan's §3.123) the gateway asks at each beat where the hull stands, and the
/// answer comes with no word at the restart too. So this cell guards that a lost note heals, and G-MOVE-NOTE
/// (`rlm_runtime/move_gates.rs`) guards the word itself.
///
/// **Example.** The orchestrator's computer loses its power in the moment in which a ship leaves System 7. When it runs
/// again, the pilot sees the galaxy around the ship, and not the star system that the ship left.
#[test]
fn m21_a_note_that_dies_with_the_orchestrator_is_said_again() {
    let redial = mesh_redial_without_leases(RIG_TICK_HZ); // this rig renews no lease (H32)
    let fabric = FaultFabric::with_lane_order_and_redial(0x0051_9334, 2, redial);
    let stick = Stick::default();
    let (mut topo, store, _session, pilot) = boot_hull_cell_with_store(&fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    stick.set(1);
    fly_on(&mut topo, "the pilot boards", |t| {
        crossed_to(t, HULL_NODE, pilot) & (live_sagas(t) == 0)
    });
    let chain = |t: &mut Topology| pictures_and_chain(t).1;
    let above_the_hull = |chain: &[RealmId]| {
        let hull = chain.iter().position(|realm| *realm == hull_realm())?;
        chain[..hull].last().copied()
    };
    let galaxy = Some(RealmId::Galaxy(GALAXY_SEED));
    let aboard = chain(&mut topo);
    let asked = step_until(&mut topo, 2_400, |t| live_sagas(t) > 0);
    hold_link(&fabric, ORCH, GATEWAY, true);
    let committed = step_until(&mut topo, 400, |t| hull_holders(t) == [GALAXY]);
    let _ = step_until(&mut topo, 2, |_| false);
    let in_the_cut = chain(&mut topo);
    fabric.crash(ORCH);
    let _ = step_until(&mut topo, 2, |_| false);
    let peers = HULL_RIG_CLOCK_PEERS.to_vec();
    rebuild_orchestrator_as(&mut topo, &fabric, store, peers, &HULL_RIG_SHARDS);
    hold_link(&fabric, ORCH, GATEWAY, false);
    let told = step_until(&mut topo, 200, |t| above_the_hull(&chain(t)) == galaxy);
    println!(
        "[M21] reading: aboard {aboard:?}; the hand-over began after {asked:?} ticks and committed {committed:?} later; \
         in the cut {in_the_cut:?}; the chain names the galaxy {told:?} ticks after the restart, and then it is {:?}",
        chain(&mut topo),
    );
    assert_eq!(
        (
            asked.is_some() & committed.is_some(),
            above_the_hull(&aboard),
            above_the_hull(&in_the_cut)
        ),
        (true, Some(SYSTEM), Some(SYSTEM)),
        "[M21] (1) the fixture: (the hull crossed; the realm above it aboard; the realm above it in the cut, 2 ticks after \
         the commit)"
    );
    assert!(
        told.is_some_and(|ticks| ticks <= 40),
        "[M21] (2) the pilot's chain names the galaxy within 40 ticks of the restart: {told:?}"
    );
}

// ── ★ M22 AND M23 (F8-15e part (a); ruling PH83; the step 1 plan's §3.123 item 4): who stands in whom ───────────────

/// The realm round `realm` in a chain of realms from the root down.
fn realm_above(chain: &[RealmId], realm: RealmId) -> Option<RealmId> {
    let at = chain.iter().position(|each| *each == realm)?;
    chain[..at].last().copied()
}

/// How old the client's newest row of `realm` is against the clock of `node` (ticks). `None`: no row of it ever came.
fn row_age(topo: &mut Topology, node: NodeId, realm: RealmId) -> Option<u64> {
    let now = now_on(topo, node);
    let newest = with_client(topo, |client| {
        client.pictures.newest().realms().realm_newest_tick(realm)
    })?;
    Some(now.0.saturating_sub(newest.0))
}

/// The oldest that the client's row of `realm` was in the next 60 ticks, from 20 ticks on. `None`: no row ever came.
fn oldest_row(topo: &mut Topology, node: NodeId, realm: RealmId) -> Option<u64> {
    let _ = step_until(topo, 20, |_| false);
    let ages = (0..60).map(|_| {
        tick(topo);
        row_age(topo, node, realm)
    });
    ages.collect::<Option<Vec<u64>>>()?.into_iter().max()
}

/// The places of driven realms that a gateway asked the orchestrator for: (told, not known).
fn places_told(topo: &mut Topology) -> (u64, u64) {
    let lifecycle = world_of(topo, ORCH).resource::<vd_node::rlm_runtime::RlmReconcilerRes>();
    (lifecycle.places_told, lifecycle.places_unknown)
}

/// The oldest that a row in a client's picture may be in M22 and M23 (ticks): half a second.
const FRESH_ROW_TICKS: u64 = 10;
/// Where M22's hull is when the player comes to its door (m along Z): 12 ticks before it asks for the galaxy, which it does
/// at −59.3 m (RUN).
const M22_DOOR_Z_M: f64 = -58.7;
/// How long M23's line stays slow after the player's return, and how soon after that commit the gateway knows it (ticks).
const M23_SLOW_TICKS: u64 = 60;
const M23_HEARS_TICKS: u64 = 5;

/// ★ M22 (F8-15e part (a); the step 1 plan's §3.123 item 4; written before its run): A PLAYER IN THE DOOR OF A HULL THAT
/// LEAVES SEES THE SKY ROUND IT. A hull coasts out of System 7 at 1 m/s with nobody aboard. Shortly before it asks for the
/// galaxy the player is at its door and flies in by its own stick, so the player's hand-over is open while the hull's
/// commits. The hull's shard answers the orchestrator late (its link is held until 4 ticks after the hull is in the
/// galaxy), so the gateway hears where the hull stands before it hears that the player is aboard. Required:
/// (1) the fixture: the hull leaves while the player's hand-over is open, and the player comes aboard;
/// (2) when the player's hand-over ends, the galaxy stands round the hull in the player's chain of realms, not System 7;
/// (3) from 20 ticks later on, for 60 ticks, the client's row of System 8 is never older than 10 ticks. To a player aboard
///     the hull only the galaxy gives that row;
/// (4) in those 80 ticks the gateway asks for the hull's place at each beat of 10 ticks, and the orchestrator answers
///     each question: at least 7 places told, and none that it does not know.
///
/// PREDICTED on the code before F8-15e: (1) PASSES. (2) FAILS: System 7 stands round the hull, because the note about the
/// hull went only through the chains that held the hull when it came. (3) FAILS: the row stands still.
///
/// ★ CORRECTED after its first run (the fixture FAILED, NOT PREDICTED): the player came to the door when the hull asked, and
/// the hull was gone before System 7 shipped the player, so that hand-over ended. Now the player comes 12 ticks sooner.
///
/// **Example.** A ship leaves System 7 while a passenger runs through its door. The passenger looks out of the window and
/// sees the galaxy round the ship, and not the star system that the ship left.
#[test]
fn m22_a_player_in_the_door_of_a_hull_that_leaves_sees_the_sky_round_it() {
    let fabric = FaultFabric::new(0x0051_9336, 2);
    let stick = Stick::default();
    let (mut topo, _session, player) = boot_hull_cell(&fabric, &stick, 60.0, true);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    let stand = |t: &mut Topology, z_m: f64, vel: DVec3| {
        let now = now_on(t, SHARD);
        with_player(t, SHARD, player, |dot| {
            dot.pose = StampedPose::at_rest(dot.pose.frame, DVec3::new(0.0, 0.0, z_m), now);
            dot.pose.vel = vel;
        });
    };
    // The player flies after the hull from the far side of System 7, too far behind to reach it.
    let _ = move_the_hull(&mut topo, DVec3::new(0.0, 0.0, -1.0), DQuat::IDENTITY);
    stand(&mut topo, 50.0, DVec3::ZERO);
    stick.set(1);
    let hull_z = |t: &mut Topology| {
        let (_, place, _) = ship_in_the_book(t);
        place.delta_m(LatticePos::ORIGIN, Tier::Fine).z
    };
    let near = step_until(&mut topo, 2_000, |t| hull_z(t) <= M22_DOOR_Z_M);
    // The player is 0.1 m before the line where the hull takes a thing aboard.
    let hull_z_m = hull_z(&mut topo);
    stand(
        &mut topo,
        hull_z_m + HULL_SHELL_M - 2.0 + 0.1,
        DVec3::new(0.0, 0.0, -2.0),
    );
    hold_link(&fabric, HULL_NODE, ORCH, true);
    let entering = step_until(&mut topo, 40, |t| live_sagas(t) == 1);
    let left = step_until(&mut topo, 200, |t| hull_holders(t) == [GALAXY]);
    let _ = step_until(&mut topo, 4, |_| false);
    let open_then = saga_states(&mut topo);
    let aboard_then = crossed_to(&mut topo, HULL_NODE, player);
    hold_link(&fabric, HULL_NODE, ORCH, false);
    let aboard = step_until(&mut topo, 200, |t| crossed_to(t, HULL_NODE, player));
    stick.set(0);
    let ended = step_until(&mut topo, 200, |t| live_sagas(t) == 0);
    let (pictures, chain) = pictures_and_chain(&mut topo);
    let told_before = places_told(&mut topo);
    let oldest = oldest_row(&mut topo, GALAXY, RealmId::System(8));
    let later = pictures_and_chain(&mut topo).1;
    let told = places_told(&mut topo).0 - told_before.0;
    let unknown = places_told(&mut topo).1;
    println!(
        "[M22] reading: the hull near its exit after {near:?} ticks at {hull_z_m:.2} m; the player's hand-over opened \
         {entering:?} ticks later, and the hull was in the galaxy {left:?} after that, with {open_then:?} open 4 ticks \
         later; the player aboard after {aboard:?} ticks, its hand-over at its end {ended:?} later; then the pictures \
         {pictures:?} and the chain {chain:?}, 80 ticks later {later:?}; the oldest row of System 8 {oldest:?} ticks; \
         the places told in the 80 ticks {told}, and those not known until then {unknown}",
    );
    assert_eq!(
        (
            near.is_some() & entering.is_some() & left.is_some(),
            open_then.len(),
            aboard_then,
            aboard.is_some() & ended.is_some(),
        ),
        (true, 1, false, true),
        "[M22] (1) the fixture: (the hull left after the player's hand-over opened; the hand-overs open 4 ticks later; the \
         player aboard then; the player came aboard)"
    );
    assert_eq!(
        realm_above(&chain, hull_realm()),
        Some(galaxy()),
        "[M22] (2) the realm round the hull at the end of the player's hand-over: {chain:?}"
    );
    assert!(
        oldest.is_some_and(|age| age <= FRESH_ROW_TICKS),
        "[M22] (3) the oldest row of System 8 in the client's picture: {oldest:?} ticks"
    );
    assert!(
        (told >= 7) & (unknown == 0),
        "[M22] (4) the places told in 80 ticks {told}, and those not known {unknown}"
    );
}

/// ★ M23 (F8-15e part (a); the step 1 plan's §3.123 item 4; written before its run): A PLAYER THAT COMES BACK WHILE THE
/// PICTURE OF ITS HOME IS STILL OPEN STANDS AT HOME. The player flies out of its home realm. At the commit the link from
/// the new realm's shard to the gateway is held, as on a slow line, so the new picture does not come and the home picture
/// stays open. The player turns back at once, and its return commits while the link is held. The line stays slow for 60
/// ticks more, and then it is good again. `sibling` is a realm that only the home realm's parent draws. One function for
/// each pair of realms. Required:
/// (1) the fixture: the home picture is open at each tick from the commit out to the end of the slow line;
/// (2) at each tick from 5 ticks after the commit back on, the chain of realms is the one from before the player left; and
///     with no hand-over open the player has one picture, its home shard's;
/// (3) from 20 ticks later on, for 60 ticks, the client's row of `sibling` is never older than 10 ticks.
///
/// ★ A GUARD, NOT A RED CELL (RUN on the code before F8-15e: it PASSES on both pairs of realms; two predictions of a
/// failure FAILED AS WRITTEN). The older gateway forgot such a player only where the far shard's word "the player is here"
/// came before the first frame of its picture, and then no frame came for as long as the player needed to turn round. The
/// gateway's own gate shows that (G-STANDS-AGAIN). Here the slow line holds the word with the frames, and none of 160
/// other seeds on each pair had the word one tick before the first frame.
///
/// **Example.** A player steps out of its planet's realm into System 7 and at once back again, while System 7's computer
/// answers slowly. The planet is under its feet, and System 7 is round the planet.
fn a_player_comes_back_onto_an_open_picture(
    label: &str,
    boot: fn() -> Leaver,
    sibling: Option<RealmId>,
) {
    let mut run = boot();
    let (home, far, key) = (run.home.node, run.far.node, run.key);
    let before = pictures_and_chain(&mut run.topo);
    let (committed, _) = run.fly_to_the_commit();
    hold_link(&run.fabric, far, GATEWAY, true);
    run.stick.set(-1);
    let mut closed = None;
    let mut back = None;
    for n in 1..=400u64 {
        let _ = run.until(1, |_| false);
        let open = pictures_and_chain(&mut run.topo).0;
        let is_open = open.iter().any(|(node, _)| *node == home);
        closed = closed.or((!is_open).then_some(n));
        if head_of(&mut run.topo, key).map(|record| record.authority.node()) == Some(home) {
            back = Some(n);
            break;
        }
    }
    let open_back = saga_states(&mut run.topo);
    // (Its stick stays inward for 10 ticks more, so that it is well inside; then it stands.)
    let mut elsewhere: Vec<(u64, Option<RealmId>)> = Vec::new();
    for n in 1..=M23_SLOW_TICKS {
        run.stick.set(if n <= 10 { -1 } else { 0 });
        let _ = run.until(1, |_| false);
        let (open, chain) = pictures_and_chain(&mut run.topo);
        let is_open = open.iter().any(|(node, _)| *node == home);
        closed = closed.or((!is_open).then_some(1_000 + n));
        if (n >= M23_HEARS_TICKS) & (chain != before.1) {
            elsewhere.push((n, chain.last().copied()));
        }
    }
    hold_link(&run.fabric, far, GATEWAY, false);
    let settled = run.until(400, |run| run.is_settled_at(home));
    let after = pictures_and_chain(&mut run.topo);
    let oldest = sibling.and_then(|realm| oldest_row(&mut run.topo, home, realm));
    let later = pictures_and_chain(&mut run.topo);
    println!(
        "[{label}] reading: out after {committed:?} ticks, the commit back {back:?} ticks later with {open_back:?} open; \
         the home picture closed at {closed:?}; {} ticks of the slow line with another chain, the first {:?}, the last \
         {:?}; settled at home {settled:?} ticks after the link was good; the pictures and the chain before {before:?}, \
         after {after:?}, and 80 ticks later {later:?}; the oldest row of {sibling:?} {oldest:?} ticks",
        elsewhere.len(),
        elsewhere.first(),
        elsewhere.last(),
    );
    assert_eq!(
        (
            committed.is_some(),
            back.is_some(),
            closed,
            settled.is_some()
        ),
        (true, true, None, true),
        "[{label}] (1) the fixture: (the commit out, the commit back, the first tick with the home picture closed, home)"
    );
    assert_eq!(
        (
            elsewhere.first(),
            after.1,
            after.0.iter().map(|(node, _)| *node).collect::<Vec<_>>()
        ),
        (None, before.1, vec![home]),
        "[{label}] (2) (the first tick of the slow line with another chain and the realm where that one ends; the chain at \
         the end; the pictures then)"
    );
    assert!(
        sibling.is_none() | oldest.is_some_and(|age| age <= FRESH_ROW_TICKS),
        "[{label}] (3) the oldest row of {sibling:?} in the client's picture: {oldest:?} ticks"
    );
}

#[test]
fn m23_a_player_back_in_its_star_system_onto_its_open_picture() {
    a_player_comes_back_onto_an_open_picture(
        "M23, System 7",
        a_player_leaves,
        Some(RealmId::System(8)),
    );
}

#[test]
fn m23_a_player_back_on_its_planet_onto_its_open_picture() {
    a_player_comes_back_onto_an_open_picture("M23, the planet", a_player_leaves_its_planet, None);
}

// ── ★ M24 (F8-15e part (d); ruling PH83; the step 1 plan's §3.123 item 4): what is parked stays in the picture ─────────

/// ★ M24 (F8-15e part (d); the step 1 plan's §3.123 item 4; written before its run): NOTHING LEAVES THE PICTURE OF THE LAST
/// PLAYER WHO GOES OUT OF A REALM. The only player of the gateway stands in System 7, a ship is parked there, and System 8
/// stands 3 km away. The player walks out into the galaxy, stands still beside System 7 (the walk of M18), and walks in
/// again. Each time nobody else looks in the realm that the player leaves. Required:
/// (1) the fixture: the player comes out and in again; the client's rows of the ship and of System 8 are at most 10 ticks
///     old before the walk, outside, and at home again;
/// (2) from the first step on the gateway never tells the client that a realm left the picture.
///
/// ★ CORRECTED after its first run, which PASSED on the code before F8-15e, NOT PREDICTED. The first form watched the parked
/// ship on the way out. A ship stands among the things that move, and each window gets those whole. The list of the realms
/// in range cuts only what never moves, and here that is System 8 in the galaxy. So the player also walks in again, and
/// each realm counts.
///
/// ★ A GUARD, NOT A RED CELL (RUN on the code before F8-15e: this form PASSES there too; two predictions of a failure
/// FAILED AS WRITTEN). The computer of the realm that the player leaves hears of it only after the gateway's commit, so the
/// gateway has left the older picture when the word "nobody looks here" comes. The shard's own gate shows that word
/// (G-VERDICT-STAYS).
///
/// **Example.** A pilot steps from the galaxy into System 7 and looks at the next star. The star does not blink.
#[test]
fn m24_nothing_leaves_the_picture_of_a_player_who_walks_out_and_in_again() {
    let fabric = FaultFabric::new(0x0051_9324, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    let _ = step_until(&mut topo, 3 * M18_BEAT_TICKS, |_| false);
    let watched = [hull_realm(), RealmId::System(8)];
    let ages = |t: &mut Topology| watched.map(|realm| row_age(t, GALAXY, realm));
    let told = with_client(&mut topo, |client| client.left.len());
    let (from, before) = (topo.tick(), ages(&mut topo));
    walk_out_of_system_7(&mut topo, &stick, subject);
    let (turns, outside) = (topo.tick(), ages(&mut topo));
    stick.set(1);
    let back = step_until(&mut topo, 400, |t| crossed_to(t, SHARD, subject));
    stick.set(0);
    let ended = step_until(&mut topo, 600, |t| live_sagas(t) == 0);
    let _ = step_until(&mut topo, 60, |_| false);
    let home = ages(&mut topo);
    let left = with_client(&mut topo, |client| client.left[told..].to_vec());
    println!(
        "[M24] reading: out from tick {from:?} on and in again from {turns:?} on, inside after {back:?} ticks and the \
         hand-over at its end {ended:?} later; the ages of the rows of the ship and of System 8 before the walk \
         {before:?}, outside {outside:?}, at home {home:?}; the realms that the gateway said had left: {left:?}",
    );
    let is_fresh = |ages: [Option<u64>; 2]| {
        let fresh = ages.map(|age| age.is_some_and(|age| age <= FRESH_ROW_TICKS));
        fresh == [true, true]
    };
    assert_eq!(
        (
            back.is_some() & ended.is_some(),
            [before, outside, home].map(is_fresh)
        ),
        (true, [true; 3]),
        "[M24] (1) the fixture: (the player came in again; both rows are fresh before the walk, outside, at home)"
    );
    assert_eq!(
        left,
        Vec::<(TickId, RealmId)>::new(),
        "[M24] (2) the client's tick and the realm of each word that a realm left"
    );
}

// ── ★ M25 (F8-15e, a review's finding; ruling PH83; the step 1 plan's §3.123 item 4): two players of one gateway ──────

/// Where M25's second player stands in the galaxy (m along Y): too far to see System 7. (System 8 has a longer reach.)
const M25_FAR_M: f64 = 60_000.0;

/// The most ticks that a word of the galaxy's computer takes longer on M25's slow link to the gateway.
const M25_SLOW_TICKS: u64 = 3;

/// How often each realm was missing in a row of pictures: only the realms that the first one and the last one draw.
fn realms_that_blinked(pictures: &[BTreeSet<RealmId>]) -> BTreeMap<RealmId, usize> {
    let (Some(first), Some(last)) = (pictures.first(), pictures.last()) else {
        return BTreeMap::new();
    };
    let missing = first.intersection(last).map(|realm| {
        let gone = pictures.iter().filter(|drawn| !drawn.contains(realm));
        (*realm, gone.count())
    });
    missing.filter(|(_, ticks)| *ticks > 0).collect()
}

/// M25's tape: the player walks out of System 7 into the galaxy, with or without a second player there. The pictures of
/// the player's client at each tick, from the last one before the walk to 60 ticks after the hand-over's end; and what the
/// second player's client draws before the walk. With a `slow` seed, each word of the galaxy's computer takes up to
/// [`M25_SLOW_TICKS`] longer to the gateway from the walk on, and each lane keeps its order.
fn m25_walk_out(
    with_a_second_player: bool,
    slow: Option<u64>,
) -> (Vec<BTreeSet<RealmId>>, BTreeSet<RealmId>) {
    let fabric = match slow {
        Some(seed) => FaultFabric::with_lane_order(seed, 2),
        None => FaultFabric::new(0x0051_9325, 2),
    };
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    if with_a_second_player {
        topo.add_node(Box::new(watcher_client(&fabric, &Stick::default())));
        let logged = both_until(&mut topo, 400, |t| {
            the_watcher(t, subject).is_some_and(|w| simulates_on(t, SHARD, w))
        });
        assert!(
            logged.is_some(),
            "[M25] the fixture: the second player logs in"
        );
        let second = the_watcher(&mut topo, subject).expect("the second player");
        let at = |t: &mut Topology, node: NodeId, place_m: DVec3| {
            let now = now_on(t, node);
            with_player(t, node, second, |dot| {
                dot.pose = StampedPose::at_rest(dot.pose.frame, place_m, now);
                dot.prev_offset = dot.pose.pos;
            });
        };
        at(&mut topo, SHARD, DVec3::new(0.0, 70.0, 0.0));
        let out = both_until(&mut topo, 600, |t| {
            crossed_to(t, GALAXY, second) && live_sagas(t) == 0
        });
        assert!(
            out.is_some(),
            "[M25] the fixture: the second player is in the galaxy"
        );
        at(&mut topo, GALAXY, DVec3::new(0.0, M25_FAR_M, 0.0));
    }
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    let second_draws = realms_drawn(&mut topo, WATCHER);
    if slow.is_some() {
        let link = LinkPolicy {
            max_extra_delay_ticks: M25_SLOW_TICKS,
            ..LinkPolicy::default()
        };
        fabric.set_policy(GALAXY, GATEWAY, link);
    }
    let now = now_on(&mut topo, SHARD);
    with_player(&mut topo, SHARD, subject, |dot| {
        dot.pose = StampedPose::at_rest(dot.pose.frame, DVec3::new(0.0, 0.0, 57.0), now);
        (dot.yaw, dot.pitch) = (0.0, 0.0);
        dot.prev_offset = dot.pose.pos;
    });
    let mut pictures = vec![realms_drawn(&mut topo, vd_tests::rigs::CLIENT)];
    stick.set(-1);
    let out = both_until(&mut topo, 400, |t| {
        pictures.push(realms_drawn(t, vd_tests::rigs::CLIENT));
        crossed_to(t, GALAXY, subject)
    });
    stick.set(0);
    let ended = both_until(&mut topo, 600, |t| {
        pictures.push(realms_drawn(t, vd_tests::rigs::CLIENT));
        live_sagas(t) == 0
    });
    let _ = both_until(&mut topo, 60, |t| {
        pictures.push(realms_drawn(t, vd_tests::rigs::CLIENT));
        false
    });
    assert!(
        out.is_some() & ended.is_some(),
        "[M25] the fixture: the player is in the galaxy, and its hand-over ended"
    );
    (pictures, second_draws)
}

/// ★ M25 (F8-15e, a review's finding; the step 1 plan's §3.123 item 4; written before its run): A STAR SYSTEM DOES NOT
/// BLINK FOR A PLAYER WHO FLIES OUT OF IT WHERE ANOTHER PLAYER STANDS. A player of the same gateway stands in the galaxy,
/// 60 km from System 7, too far to see it. So the gateway has the galaxy's picture open already, with no star system in it.
/// Then the player walks out of System 7. Required, with the second player and without it:
/// (1) the fixture: the second player does not draw System 7; System 7 and the ship that is parked in it are in the player's
///     picture before the walk and 60 ticks after the hand-over's end;
/// (2) each realm that is in the first and in the last picture is in each picture between them.
///
/// PREDICTED on the code before the cure: without the second player PASSES. With it (2) FAILS: System 7 is away for a tick
/// or some ticks at the swap, because the galaxy names it from a later tick on than the one of the swap.
///
/// **Example.** A pilot waits in the dark between the stars. Another pilot of the same gateway leaves System 7 in a suit
/// and looks back: the star and the planets stand there, and nothing blinks.
#[test]
fn m25_a_star_system_does_not_blink_for_a_player_who_leaves_it_beside_another_player() {
    let read = |second: bool| {
        let (pictures, second_draws) = m25_walk_out(second, None);
        let ends = [pictures.first(), pictures.last()];
        let both = [SYSTEM, hull_realm()].iter().all(|realm| {
            let drawn = ends.iter().flatten();
            drawn.filter(|picture| picture.contains(realm)).count() == 2
        });
        let blinked = realms_that_blinked(&pictures);
        println!(
            "[M25] reading: with a second player {second}: {} pictures, the first {:?}, the last {:?}; the second player \
             draws {second_draws:?}; the realms that blinked and for how many ticks {blinked:?}",
            pictures.len(),
            ends[0],
            ends[1],
        );
        (both & !second_draws.contains(&SYSTEM), blinked)
    };
    let (alone, beside) = (read(false), read(true));
    assert_eq!(
        (alone.0, beside.0),
        (true, true),
        "[M25] (1) the fixture, without the second player and with it"
    );
    assert_eq!(
        (alone.1, beside.1),
        (BTreeMap::new(), BTreeMap::new()),
        "[M25] (2) the realms that blinked, without the second player and with it"
    );
}

/// ★ M25b (F8-15e; written before its run): THE SAME OVER A SLOW LINK. The words that the galaxy's computer says in one
/// tick come to the gateway in one tick or in more than one, in their order: the player is here; System 7 is in range;
/// System 7 stands there. So the gateway can know that the player is in the galaxy before the galaxy names System 7.
/// Forty seeds, twenty with the second player and twenty without: no realm blinks in any of them.
///
/// PREDICTED on the cure of M25 alone: FAILS in some seeds, with the second player.
#[test]
fn m25b_a_star_system_does_not_blink_where_the_words_of_one_tick_come_apart() {
    let mut blinks = Vec::new();
    for seed in 0..20u64 {
        for second in [false, true] {
            let (pictures, _) = m25_walk_out(second, Some(0x0051_9400 + seed));
            let blinked = realms_that_blinked(&pictures);
            if !blinked.is_empty() {
                blinks.push((seed, second, blinked));
            }
        }
    }
    println!(
        "[M25b] reading: (the seed, with a second player, the realms that blinked and for how many ticks) {blinks:?}"
    );
    assert_eq!(
        blinks.len(),
        0,
        "[M25b] the tapes in which a realm blinked: {blinks:?}"
    );
}

// ── ★ M26 (F8-15e part (h); ruling PH83; the step 1 plan's §3.123 item 4): no way through the edges blinks ────────────

/// A way through the edges of the hull's rig.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    /// The player flies out of System 7 into the galaxy, and in again.
    Out,
    In,
    /// The player flies aboard the berthed hull, and out of it.
    Aboard,
    Ashore,
    /// The player's hull flies out of System 7 into the galaxy, and in again.
    HullOut,
    HullIn,
}

impl Way {
    /// The ways that lead to where this one begins, from the player's first place in System 7.
    fn before(self) -> &'static [Way] {
        match self {
            Way::Out | Way::Aboard => &[],
            Way::In => &[Way::Out],
            Way::Ashore | Way::HullOut => &[Way::Aboard],
            Way::HullIn => &[Way::Aboard, Way::HullOut],
        }
    }

    /// The player's stick on this way, and whether the way is over.
    fn stick(self) -> i32 {
        match self {
            Way::In | Way::Aboard | Way::HullOut => 1,
            Way::Out | Way::Ashore | Way::HullIn => -1,
        }
    }

    fn is_over(self, topo: &mut Topology, subject: EntityId) -> bool {
        match self {
            Way::Out => crossed_to(topo, GALAXY, subject),
            Way::In | Way::Ashore => crossed_to(topo, SHARD, subject),
            Way::Aboard => crossed_to(topo, HULL_NODE, subject),
            Way::HullOut => hull_holders(topo) == [GALAXY],
            Way::HullIn => hull_holders(topo) == [SHARD],
        }
    }

    /// The realm that the way leads into, where M26's second player stands: the gateway holds a window of it already.
    fn leads_into(self) -> NodeId {
        match self {
            Way::Out | Way::HullOut => GALAXY,
            Way::In | Way::Ashore | Way::HullIn => SHARD,
            Way::Aboard => HULL_NODE,
        }
    }

    /// The player begins this way. Until a seat exists, a player aboard a hull with an engine is at its controls. So the
    /// hull has its `engine`, in µm/s², on its own ways alone: on each other way it stands, and the stick moves the player.
    fn begins(self, topo: &mut Topology, stick: &Stick, subject: EntityId, engine: i64) {
        if self == Way::Out {
            let now = now_on(topo, SHARD);
            with_player(topo, SHARD, subject, |dot| {
                dot.pose = StampedPose::at_rest(dot.pose.frame, DVec3::new(0.0, 0.0, 57.0), now);
                (dot.yaw, dot.pitch) = (0.0, 0.0);
                dot.prev_offset = dot.pose.pos;
            });
        }
        let mut body = hull_body();
        body.facts.max_push_micro_mps2 = engine;
        let flies = matches!(self, Way::HullOut | Way::HullIn).then_some(body);
        world_of(topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(flies));
        stick.set(self.stick());
    }
}

/// The player goes the `ways` one after the other, each one from the tick on in which the one before it is over, and
/// stands still for 60 ticks after the last hand-over's end. `sees` looks at each tick. How many ticks each way took.
fn goes_the_ways(
    ways: &[Way],
    engine: i64,
    topo: &mut Topology,
    stick: &Stick,
    subject: EntityId,
    sees: &mut impl FnMut(&mut Topology),
) -> Vec<Option<u64>> {
    let mut took = Vec::new();
    for way in ways {
        way.begins(topo, stick, subject, engine);
        took.push(both_until(topo, 2_000, |t| {
            sees(t);
            way.is_over(t, subject)
        }));
    }
    stick.set(0);
    let ended = both_until(topo, 600, |t| {
        sees(t);
        live_sagas(t) == 0
    });
    let _ = both_until(topo, 60, |t| {
        sees(t);
        false
    });
    assert!(
        took.iter().all(Option::is_some) & ended.is_some(),
        "[M26] the fixture: the ways {ways:?} end: {took:?} {ended:?}, the head {:?}, the hull at {:?}, the hand-overs \
         {:?}",
        entity_head_node(topo, subject),
        hull_holders(topo),
        saga_states(topo),
    );
    took
}

/// What one tape of M26 or M27 read.
#[derive(Clone, Debug, PartialEq)]
struct WaySeen {
    /// How many ticks each way took.
    took: Vec<Option<u64>>,
    /// How many pictures; and which of System 7 and the hull were in the first one and in the last one.
    pictures: usize,
    ends: [bool; 2],
    blinked: BTreeMap<RealmId, usize>,
    /// How many ticks the gateway kept an old picture because the new one was not whole, and how many swaps did not wait
    /// any longer.
    waited: u64,
    forced: u64,
}

/// The hull's engine on its own ways in M26 and in M27, in µm/s²: 2 m/s² for a hull that goes one way, and 60 m/s² for one
/// that turns back at once.
const M26_ENGINE: i64 = 2_000_000;
const M27_ENGINE: i64 = 60_000_000;

/// One tape of M26 or M27: the player goes the ways with a second player in the realm that the first one leads into, or
/// alone. With a `slow` seed each word toward the gateway takes up to [`M25_SLOW_TICKS`] longer from the first way's
/// first tick on, and each lane keeps its order.
fn one_tape_of_the_ways(
    ways: &[Way],
    engine: i64,
    with_a_second_player: bool,
    slow: Option<u64>,
) -> WaySeen {
    let fabric = FaultFabric::with_lane_order(slow.unwrap_or(0x0051_9500), 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    if with_a_second_player {
        the_second_player_stands_in(&mut topo, &fabric, subject, ways[0].leads_into());
    }
    for first in ways[0].before() {
        let _ = goes_the_ways(&[*first], engine, &mut topo, &stick, subject, &mut |_| ());
    }
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    if slow.is_some() {
        let link = LinkPolicy {
            max_extra_delay_ticks: M25_SLOW_TICKS,
            ..LinkPolicy::default()
        };
        for from in [SHARD, GALAXY, DEST, HULL_NODE, ORCH] {
            fabric.set_policy(from, GATEWAY, link);
        }
    }
    let waits = |t: &mut Topology| {
        let stats = gateway_stats(t);
        (
            stats.window_origin_swap_deferred,
            stats.window_origin_swap_forced,
        )
    };
    let before = waits(&mut topo);
    let mut pictures = vec![realms_drawn(&mut topo, vd_tests::rigs::CLIENT)];
    let took = goes_the_ways(ways, engine, &mut topo, &stick, subject, &mut |t| {
        pictures.push(realms_drawn(t, vd_tests::rigs::CLIENT));
    });
    let after = waits(&mut topo);
    let holds_both = |picture: Option<&BTreeSet<RealmId>>| {
        picture.is_some_and(|p| p.contains(&SYSTEM) & p.contains(&hull_realm()))
    };
    WaySeen {
        took,
        pictures: pictures.len(),
        ends: [pictures.first(), pictures.last()].map(holds_both),
        blinked: realms_that_blinked(&pictures),
        waited: after.0 - before.0,
        forced: after.1 - before.1,
    }
}

/// The realms that the client on `node` draws: those of the picture that the player sees now, as long as the picture that the
/// gateway stated last names them too. So a realm that leaves either of the two for a tick shows.
fn realms_drawn(topo: &mut Topology, node: NodeId) -> BTreeSet<RealmId> {
    let node = topo.node_mut(node).and_then(|node| node.as_any_mut());
    let client = node.and_then(|any| any.downcast_mut::<ScriptedClient>());
    let Some(client) = client else {
        return BTreeSet::new();
    };
    let newest = client.pictures.newest().level();
    let seen = client.drawn().map(|drawn| drawn.level());
    let seen = seen.into_iter().flat_map(|level| level.iter());
    let seen = seen.map(|(realm, _)| realm);
    seen.filter(|realm| newest.get(*realm).is_some()).collect()
}

/// A second player of the same gateway logs in and stands still in the realm of `node`; in the galaxy 60 km from System 7.
fn the_second_player_stands_in(
    topo: &mut Topology,
    fabric: &FaultFabric,
    subject: EntityId,
    node: NodeId,
) {
    let _ = the_second_player_stands_at(topo, fabric, subject, node, M25_FAR_M);
}

/// The same, in the galaxy `off_m` metres from System 7's centre. Who the second player is.
fn the_second_player_stands_at(
    topo: &mut Topology,
    fabric: &FaultFabric,
    subject: EntityId,
    node: NodeId,
    off_m: f64,
) -> EntityId {
    the_second_player_with(&Stick::default(), topo, fabric, subject, node, off_m)
}

/// The same, with the second player's own `stick`.
fn the_second_player_with(
    stick: &Stick,
    topo: &mut Topology,
    fabric: &FaultFabric,
    subject: EntityId,
    node: NodeId,
    off_m: f64,
) -> EntityId {
    topo.add_node(Box::new(watcher_client(fabric, stick)));
    let logged = both_until(topo, 400, |t| {
        the_watcher(t, subject).is_some_and(|w| simulates_on(t, SHARD, w))
    });
    assert!(
        logged.is_some(),
        "[M26] the fixture: the second player logs in"
    );
    let second = the_watcher(topo, subject).expect("the second player");
    let stands = |t: &mut Topology, on: NodeId, place_m: DVec3| {
        let now = now_on(t, on);
        with_player(t, on, second, |dot| {
            dot.pose = StampedPose::at_rest(dot.pose.frame, place_m, now);
            dot.prev_offset = dot.pose.pos;
        });
    };
    let way_there = match node {
        GALAXY => DVec3::new(0.0, 70.0, 0.0),
        HULL_NODE => BERTH_M,
        _ => DVec3::new(0.0, 40.0, 0.0),
    };
    stands(topo, SHARD, way_there);
    let there = both_until(topo, 600, |t| {
        simulates_on(t, node, second) && live_sagas(t) == 0
    });
    assert!(
        there.is_some(),
        "[M26] the fixture: the second player is on {node:?}"
    );
    if node == GALAXY {
        stands(topo, GALAXY, DVec3::new(0.0, off_m, 0.0));
    }
    second
}

/// ★ M26 (F8-15e part (h); the step 1 plan's §3.123 item 4; written before its run): NOTHING BLINKS ON ANY WAY. Nine tapes
/// alone and nine beside a second player who stands in the realm that the way leads into: one on a good line, and eight
/// in which each word toward the gateway takes up to 3 ticks longer. Required for each of the six ways:
/// (1) the fixture: System 7 and the hull are in the first picture and in the last one;
/// (2) each realm that is in the first and in the last picture is in each picture between them;
/// (3) no swap is forced: each one waits for its whole picture, and has it within one hold.
///
/// PREDICTED on e19's rules: PASSES.
///
/// **Example.** A pilot boards a ship, flies out of System 7 and back, and walks down its ramp, and the line to the hall
/// where the gateway stands is bad all the time. The star, the planets and the ship stand in the picture at each moment.
fn m26_nothing_blinks_on_the_way(way: Way) {
    let _ = nothing_blinks("M26", &[way], M26_ENGINE, 8);
}

/// M26's three clauses over the tapes of the `ways`, alone and beside a second player: one on a good line, and `slow`
/// ones on a slow one. What each tape read.
fn nothing_blinks(cell: &str, ways: &[Way], engine: i64, slow: u64) -> Vec<WaySeen> {
    let slow = (0..slow).map(|seed| Some(0x0051_9510 + seed));
    let lines: Vec<Option<u64>> = std::iter::once(None).chain(slow).collect();
    let tapes = lines
        .into_iter()
        .flat_map(|line| [false, true].map(|second| (line, second)));
    let seen = tapes.map(|(line, second)| {
        let seen = one_tape_of_the_ways(ways, engine, second, line);
        ((line, second), seen)
    });
    let seen: Vec<((Option<u64>, bool), WaySeen)> = seen.collect();
    let waited: Vec<u64> = seen.iter().map(|(_, seen)| seen.waited).collect();
    println!("[{cell}] reading, {ways:?}: the ticks that each swap waited {waited:?}; {seen:?}");
    let without = |fault: fn(&WaySeen) -> bool| {
        let faulty = seen.iter().filter(|(_, seen)| fault(seen));
        faulty.map(|(tape, _)| *tape).collect::<Vec<_>>()
    };
    assert_eq!(
        without(|seen| seen.ends != [true; 2]),
        [],
        "[{cell}, {ways:?}] (1) the fixture: the tapes (the seed, with a second player) whose first or last picture lacks \
         one"
    );
    assert_eq!(
        without(|seen| !seen.blinked.is_empty()),
        [],
        "[{cell}, {ways:?}] (2) the tapes in which a realm blinked"
    );
    assert_eq!(
        without(|seen| seen.forced > 0),
        [],
        "[{cell}, {ways:?}] (3) the tapes in which a swap was forced"
    );
    seen.into_iter().map(|(_, seen)| seen).collect()
}

/// How long a way back of M27 may take on a good line, in ticks of 50 ms, so that it is a quick turn.
const M27_QUICK_TICKS: u64 = 100;

/// How many words toward the gateway a player's hand-over waits for, one behind the other: two until the next computer is ready, and one each
/// for the cut, the freeze and the swap.
const HAND_OVER_WORDS: u64 = 5;

/// ★ M27 (F8-15e part (i), the second reader's finding: M26 stands still for three seconds after each way; the step 1
/// plan's §3.123 item 4; written before its run): NOTHING BLINKS AT A QUICK TURN. The player goes one way and, in the tick
/// in which it is over, the next one: so the parts of the picture that two hand-overs leave behind are held at one time.
/// Five tapes alone and five beside a second player in the realm that the first way leads into: one on a good line, and four
/// on a slow one. Required beside M26's three clauses:
/// (4) the fixture: no way is over when it begins, and each way after the first one takes 5 s at most, and 1.5 s more on a slow line.
///
/// PREDICTED: PASSES. (On the text of F8-15d (2) FAILS on the slow lines.)
///
/// ★ (4) CORRECTED by F8-17b: it said 5 s for a slow line too. There each of a hand-over's [`HAND_OVER_WORDS`] comes up to
/// [`M25_SLOW_TICKS`] later, so the player flies up to 15 ticks too far on the first way, flies them back, and waits for 15 more on the way back.
/// MEASURED in the hull's door over 400 slow tapes: the way back takes 76 ticks on the good line and 82 to 104 on the slow one, on the text before
/// F8-17b as on this one, and some 2 % of the tapes were over 100.
///
/// ★ CORRECTED after the first run: two of the four fixtures were wrong. The hull had its engine while the player went
/// aboard with the stick held, so it flew off with them: it had left System 7 before the tape began, a way ashore took
/// 20 s, and the ship passed its own range, 1.58 km, in the tape. Now a hull has its engine on its own ways alone.
///
/// **Example.** A pilot flies out of System 7, turns at once, and is back two seconds later. System 7, its ships and System 8
/// stand in the picture at each moment.
fn m27_nothing_blinks_at_a_quick_turn(ways: &[Way]) {
    let seen = nothing_blinks("M27", ways, M27_ENGINE, 4);
    // (The first two tapes have a good line.)
    let slower = |tape: usize| u64::from(tape > 1) * 2 * HAND_OVER_WORDS * M25_SLOW_TICKS;
    let is_no_turn = |(tape, took): &(usize, Vec<Option<u64>>)| {
        let ticks: Vec<u64> = took.iter().map(|took| took.unwrap_or(u64::MAX)).collect();
        let most = M27_QUICK_TICKS + slower(*tape);
        ticks.contains(&1) | ticks[1..].iter().any(|took| *took > most)
    };
    let took = seen.into_iter().map(|seen| seen.took).enumerate();
    let no_turns: Vec<(usize, Vec<Option<u64>>)> = took.filter(is_no_turn).collect();
    assert!(
        no_turns.is_empty(),
        "[M27, {ways:?}] (4) the fixture: the tapes with a way that was over at once, or a slow turn: {no_turns:?}"
    );
}

#[test]
fn m27_nothing_blinks_for_a_player_who_turns_at_the_edge_of_a_star_system() {
    m27_nothing_blinks_at_a_quick_turn(&[Way::Out, Way::In]);
}

#[test]
fn m27_nothing_blinks_for_a_player_who_turns_in_the_door_of_a_hull() {
    m27_nothing_blinks_at_a_quick_turn(&[Way::Aboard, Way::Ashore]);
}

#[test]
fn m27_nothing_blinks_for_a_pilot_whose_hull_turns_at_the_edge_of_a_star_system() {
    m27_nothing_blinks_at_a_quick_turn(&[Way::HullOut, Way::HullIn]);
}

#[test]
fn m27_nothing_blinks_for_a_player_who_goes_through_three_realms() {
    m27_nothing_blinks_at_a_quick_turn(&[Way::Ashore, Way::Out, Way::In]);
}

/// How long the next computer's line to the gateway stands still in M28, in ticks.
const M28_LINE_STANDS_TICKS: u64 = 12;

/// ★ M28 (F8-16a, the end of rule 10 of the step 1 plan's §3.124 item 3b; found by M27; written before its run): NOTHING
/// BLINKS WHILE THE NEXT COMPUTER IS NOT HEARD. Two players of one gateway are in the galaxy, the first one at the edge of
/// System 7 and the second one 60 km out, where nobody sees System 7 or the ship in it. The first one flies in, and in the
/// tick in which System 7's computer has the player its line to the gateway stops for 12 ticks. The galaxy's copy ends
/// meanwhile, and the galaxy judges for the far player alone. Required:
/// (1) the fixture: the copy ended while the line stood still, and the client's picture had not changed then;
/// (2) System 7 and the ship are in each picture;
/// (3) the client's picture is System 7's at the end.
///
/// PREDICTED on the text before: (2) FAILS (both are out of the picture for some seven ticks).
///
/// **Example.** Two friends fly at the edge of System 7, one near and one far out. The near one flies in, and System 7's
/// computer hangs for half a second. For that time the picture stands still, and no planet and no ship leaves it.
#[test]
fn m28_nothing_blinks_while_the_next_computer_is_not_heard() {
    let fabric = FaultFabric::with_lane_order(0x0051_9600, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    the_second_player_stands_in(&mut topo, &fabric, subject, GALAXY);
    let out = [Way::Out];
    let _ = goes_the_ways(&out, M27_ENGINE, &mut topo, &stick, subject, &mut |_| ());
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    let client = vd_tests::rigs::CLIENT;
    let epoch = |t: &mut Topology| with_client(t, |client| client.pictures.newest().epoch());
    let mut pictures = vec![realms_drawn(&mut topo, client)];
    let galaxy_s = epoch(&mut topo);
    Way::In.begins(&mut topo, &stick, subject, M27_ENGINE);
    let has = both_until(&mut topo, 2_000, |t| {
        pictures.push(realms_drawn(t, client));
        simulates_on(t, SHARD, subject)
    });
    hold_link(&fabric, SHARD, GATEWAY, true);
    let _ = both_until(&mut topo, M28_LINE_STANDS_TICKS, |t| {
        pictures.push(realms_drawn(t, client));
        false
    });
    let far_one_sees_the_copy = with_client_on(&mut topo, WATCHER, |client| {
        client.view.poses.contains_key(&subject)
    });
    let fixture = (has.is_some(), far_one_sees_the_copy, epoch(&mut topo));
    hold_link(&fabric, SHARD, GATEWAY, false);
    stick.set(0);
    let _ = both_until(&mut topo, 60, |t| {
        pictures.push(realms_drawn(t, client));
        false
    });
    let blinked = realms_that_blinked(&pictures);
    let ends = [pictures.first(), pictures.last()]
        .map(|picture| picture.is_some_and(|p| p.contains(&SYSTEM) & p.contains(&hull_realm())));
    println!(
        "[M28] reading: System 7 had the player after {has:?} ticks; the far one still saw the copy {}; {} pictures, the \
         ends {ends:?}, blinked {blinked:?}; the epochs {galaxy_s} to {}",
        fixture.1,
        pictures.len(),
        epoch(&mut topo),
    );
    assert_eq!(
        (fixture, ends),
        ((true, false, galaxy_s), [true; 2]),
        "[M28] (1) the fixture: System 7 has the player, the far one lost sight of the copy, and the picture had not changed"
    );
    assert_eq!(
        blinked,
        BTreeMap::new(),
        "[M28] (2) the realms that blinked"
    );
    assert_eq!(
        epoch(&mut topo),
        galaxy_s + 1,
        "[M28] (3) one change of the picture"
    );
}

/// How long the cable between the gateway and the galaxy's computer is cut in M31, in ticks of 50 ms: 15 s.
const M31_CUT_TICKS: u64 = 300;

/// What M31 read in one tick: which computers simulate the player, whom the directory names, the player's speed along the
/// way out, m/s, and the moment and the epoch of the picture that the player sees.
#[derive(Clone, Debug)]
struct M31Tick {
    simulated: Vec<NodeId>,
    named: Option<NodeId>,
    speed_mps: Option<f64>,
    drawn: Option<(f64, u64)>,
}

/// One flight of M31 from `from_m` metres on: the suit thrusts for a second and rests for half a second, by turns, and the
/// cable is cut for [`M31_CUT_TICKS`] ticks. What each tick read, and how long the galaxy took to have the player after it.
fn m31_flight(from_m: f64) -> (Vec<M31Tick>, Option<u64>, Option<u64>) {
    let fabric = FaultFabric::with_lane_order(0x0051_9800, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    let now = now_on(&mut topo, SHARD);
    with_player(&mut topo, SHARD, subject, |dot| {
        dot.pose = StampedPose::at_rest(dot.pose.frame, DVec3::new(0.0, 0.0, from_m), now);
        (dot.yaw, dot.pitch) = (0.0, 0.0);
        dot.prev_offset = dot.pose.pos;
    });
    let cable = |cut: bool| {
        hold_link(&fabric, GATEWAY, GALAXY, cut);
        hold_link(&fabric, GALAXY, GATEWAY, cut);
    };
    cable(true);
    let mut seen = Vec::new();
    for n in 0..M31_CUT_TICKS {
        stick.set(-i32::from(n % 30 < 20));
        step_both(&mut topo);
        let on = [SHARD, GALAXY].into_iter();
        let simulated: Vec<NodeId> = on
            .filter(|on| simulates_on(&mut topo, *on, subject))
            .collect();
        let at = simulated
            .first()
            .and_then(|on| held(&mut topo, *on, subject));
        seen.push(M31Tick {
            simulated,
            named: entity_head_node(&mut topo, subject),
            speed_mps: at.map(|held| held.pose.vel.z),
            drawn: with_client(&mut topo, |client| {
                client.drawn().map(|drawn| (drawn.at(), drawn.epoch()))
            }),
        });
    }
    cable(false);
    stick.set(-1);
    let took = both_until(&mut topo, 200, |t| crossed_to(t, GALAXY, subject));
    stick.set(0);
    let _ = both_until(&mut topo, 60, |_| false);
    let ends = with_client(&mut topo, |client| {
        client.drawn().map(|drawn| drawn.epoch())
    });
    (seen, took, ends)
}

/// ★ M31 (F8-16a; rule 8 of the step 1 plan's §3.124 item 3a, the gate G-PREPARE-DEAF on the real path; written before its
/// run): NO PLAYER IS SENT WHERE ITS GATEWAY HEARS NOBODY. A player flies over the edge of System 7 while the cable between
/// the gateway and the galaxy's computer is cut for 15 s, one second of thrust and half a second of rest by turns. A second
/// player makes the same flight deep inside System 7. Required:
/// (1) in each tick of the cut System 7's computer alone simulates the player, and the directory names it;
/// (2) the stick works in each tick of the cut: the speed is the second player's, to within 0.1 mm/s;
/// (3) the picture is System 7's in each tick of the cut, and its moment goes on in each one;
/// (4) the galaxy has the player within one life of a request (57 ticks) after the cable is back, and the picture changed
///     once; the second player stays.
///
/// PREDICTED on F8-15e's text: (1) FAILS: the hand-over commits, fails and comes back, each 45 ticks.
///
/// **Example.** The cable to the galaxy's computer breaks while a pilot flies out of System 7. The pilot flies on, a little
/// past the edge, the stick and the picture work, and the galaxy takes them over when the cable is back.
#[test]
fn m31_no_player_is_sent_where_the_gateway_hears_nobody() {
    let (seen, took, ends) = m31_flight(57.0);
    let (inside, never, stays) = m31_flight(0.0);
    let wrong = |is_wrong: &dyn Fn(usize) -> bool| {
        (0..seen.len()).filter(|n| is_wrong(*n)).collect::<Vec<_>>()
    };
    let sent = wrong(&|n| (seen[n].simulated != [SHARD]) | (seen[n].named != Some(SHARD)));
    let off_mps = |n: usize| {
        let both = seen[n].speed_mps.zip(inside[n].speed_mps);
        both.map_or(f64::INFINITY, |(here, there)| (here - there).abs())
    };
    let deaf = wrong(&|n| off_mps(n) > 1.0e-4);
    let first = seen[0].drawn.map(|(_, epoch)| epoch);
    let stood: Vec<usize> = wrong(&|n| {
        let before = n.checked_sub(1).and_then(|n| seen[n].drawn);
        let now = seen[n].drawn;
        (now.map(|(_, epoch)| epoch) != first)
            | before
                .zip(now)
                .is_some_and(|((before, _), (now, _))| now <= before)
    });
    let fastest = seen
        .iter()
        .filter_map(|seen| seen.speed_mps)
        .fold(0.0, f64::max);
    println!(
        "[M31] reading: {} ticks, the fastest {fastest} m/s; sent {sent:?}; the stick did not work {deaf:?}; the picture stood \
         {stood:?}; the galaxy had the player after {took:?} ticks; the epochs {first:?} to {ends:?}; the second player: \
         {never:?}, {:?} to {stays:?}",
        seen.len(),
        inside[0].drawn,
    );
    let none = Vec::<usize>::new();
    assert_eq!(
        sent, none,
        "[M31] (1) the ticks in which another computer had the player, or was named"
    );
    assert_eq!(
        deaf, none,
        "[M31] (2) the ticks in which the stick did not work"
    );
    assert_eq!(
        stood, none,
        "[M31] (3) the ticks in which the picture stood or changed"
    );
    assert_eq!(
        (
            took.is_some_and(|took| took <= u64::from(armed_request_ttl_ticks())),
            ends
        ),
        (true, first.map(|epoch| epoch + 1)),
        "[M31] (4) the galaxy takes the player soon, and the picture changed once"
    );
    assert_eq!(
        (never, stays),
        (None, inside[0].drawn.map(|(_, epoch)| epoch)),
        "[M31] the fixture: the second player stays in System 7"
    );
}

#[test]
fn m26_nothing_blinks_for_a_player_who_flies_out_of_a_star_system() {
    m26_nothing_blinks_on_the_way(Way::Out);
}

#[test]
fn m26_nothing_blinks_for_a_player_who_flies_into_a_star_system() {
    m26_nothing_blinks_on_the_way(Way::In);
}

#[test]
fn m26_nothing_blinks_for_a_player_who_goes_aboard_a_hull() {
    m26_nothing_blinks_on_the_way(Way::Aboard);
}

#[test]
fn m26_nothing_blinks_for_a_player_who_leaves_a_hull() {
    m26_nothing_blinks_on_the_way(Way::Ashore);
}

#[test]
fn m26_nothing_blinks_for_a_pilot_whose_hull_flies_out_of_a_star_system() {
    m26_nothing_blinks_on_the_way(Way::HullOut);
}

#[test]
fn m26_nothing_blinks_for_a_pilot_whose_hull_flies_into_a_star_system() {
    m26_nothing_blinks_on_the_way(Way::HullIn);
}

// ── ★ M29, G-EDGE-PICTURE (F8-16a; ruling PH83; the step 1 plan's §3.124 item 4): what is drawn stands where it is ────────

/// Where everything stood at each tick of the universe, by each computer's own word: the books of the two realms that place
/// others, and the player on each computer that has it, in the frame of that computer's realm.
#[derive(Default)]
struct Stood {
    books: BTreeMap<(u64, RealmId), PlacementBook>,
    player: BTreeMap<(u64, RealmId), StampedPose>,
}

impl Stood {
    /// Reads the books and the player after a tick. Between the demote and the promote no computer holds the player, and
    /// the copy that goes on at the source says where it is.
    fn note(&mut self, topo: &mut Topology, subject: EntityId) {
        for (node, realm) in [(SHARD, SYSTEM), (GALAXY, galaxy())] {
            if let Some(book) = head_book(topo, node, realm) {
                self.books.entry((book.at().0, realm)).or_insert(book);
            }
        }
        for (node, realm) in [
            (SHARD, SYSTEM),
            (GALAXY, galaxy()),
            (HULL_NODE, hull_realm()),
        ] {
            let held = held(topo, node, subject).filter(|held| held.records.is_some());
            if let Some(held) = held.filter(|held| held.pose.frame == frame_of(realm)) {
                let at = (held.pose.universe_tick.0, realm);
                self.player.entry(at).or_insert(held.pose);
            }
        }
    }

    /// `pose` in the frame `to`, through the books of its own tick: in one hop, or in two over the frame that two books
    /// share. A hull that crosses stands in two books for some ticks: the one of the first realm in `by` is asked first.
    fn seen_from(&self, pose: &StampedPose, by: &[RealmId], to: FrameRef) -> Option<StampedPose> {
        if pose.frame == to {
            return Some(*pose);
        }
        let at = pose.universe_tick.0;
        let books = by.iter().map(|realm| self.books.get(&(at, *realm)));
        let books: Vec<&PlacementBook> = books.flatten().collect();
        let hop = |pose: &StampedPose, to: FrameRef| {
            let through = |book: &&PlacementBook| transfer_motion(pose, DVec3::ZERO, to, book).ok();
            books.iter().find_map(through).map(|(pose, _)| pose)
        };
        let over = |book: &&PlacementBook| hop(&hop(pose, book.anchor())?, to);
        hop(pose, to).or_else(|| books.iter().find_map(over))
    }

    /// How `who` lay at the moment `at` in the frame `to`, between its places at the two ticks `words` round that moment,
    /// each by the word of the first computer in its list of `by` that has one. `who` is a realm, or `None` for the player.
    ///
    /// The player moves on a line in the realm that it stands in, and the hull in the realm round it. So in a picture from
    /// aboard the hull it is the picture's own frame that moves on a line and turns evenly, in the frame of each other realm:
    /// the sky round a hull that turns goes on an arc.
    fn lies(
        &self,
        who: Option<RealmId>,
        by: [&[RealmId]; 2],
        to: FrameRef,
        (words, at): (Words, f64),
    ) -> Option<Lies> {
        let is_aboard = to == frame_of(hull_realm());
        let lies = |by: &[RealmId], tick: UniverseTick| {
            let mut player = by.iter().map(|realm| self.player.get(&(tick.0, *realm)));
            let centre = |frame: FrameRef| StampedPose::at_rest(frame, DVec3::ZERO, tick);
            let (pose, to) = match who {
                None => (*player.find_map(|pose| pose)?, to),
                Some(realm) if is_aboard => (centre(to), frame_of(realm)),
                Some(realm) => (centre(frame_of(realm)), to),
            };
            let seen = self.seen_from(&pose, by, to)?;
            Some(Lies {
                at: seen.pos.delta_m(LatticePos::ORIGIN, to.tier()),
                facing: seen.orient,
            })
        };
        let (first, next) = (lies(by[0], words.0)?, lies(by[1], words.1)?);
        #[allow(clippy::cast_precision_loss)]
        let share = (at - words.0.0 as f64) / apart(words).max(1) as f64;
        let between = Lies {
            at: first.at.lerp(next.at, share),
            facing: first.facing.slerp(next.facing, share),
        };
        let turned = who.filter(|_| is_aboard);
        Some(turned.map_or(between, |_| between.inverse()))
    }
}

/// Where a thing stands in a frame, metres, and how it is turned there.
#[derive(Clone, Copy, Debug)]
struct Lies {
    at: DVec3,
    facing: DQuat,
}

impl Lies {
    /// How the frame lies in the thing's own axes.
    fn inverse(self) -> Lies {
        let facing = self.facing.inverse();
        Lies {
            at: -(facing * self.at),
            facing,
        }
    }

    /// How far two readings of one thing are apart: metres, and radians. (★ CORRECTED by M30's first run: the records keep a
    /// facing on a grid of its four parts, so its length is one to some parts in 10⁹, and the arc cosine of two such facings
    /// reads up to 0.06 mrad where they are one. The vector part of the turn between them does not.)
    fn apart(self, other: Lies) -> [f64; 2] {
        let turn = self.facing.normalize().inverse() * other.facing.normalize();
        [
            self.at.distance(other.at),
            2.0 * turn.xyz().length().min(1.0).asin(),
        ]
    }
}

/// The ticks of the two words between which the client draws a thing, and how many ticks lie between them.
type Words = (UniverseTick, UniverseTick);

fn apart(words: Words) -> u64 {
    words.1.0 - words.0.0
}

/// What the client drew in one tick: the moment, the realm of the picture, and how each realm and the player (`None`) lay in
/// it, and between which two words.
struct DrewNow {
    at: f64,
    origin: RealmId,
    places: BTreeMap<Option<RealmId>, (Lies, Words)>,
}

/// What the client on the machine `node` draws now.
fn drew_now(topo: &mut Topology, node: NodeId) -> Option<DrewNow> {
    with_client_on(topo, node, |client| {
        let drawn = client.drawn()?;
        // A thing with no word of its own stands still in the picture: its place at the drawn moment itself.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let tick = UniverseTick(drawn.at().floor() as u64);
        let words = |who: Option<RealmId>| drawn.words_of(who).unwrap_or((tick, tick));
        let figures = client.pictures.figures();
        let own = drawn.figures().into_iter();
        let own = own.filter(|(entity, ..)| Some(*entity) == figures.own_entity());
        let own = own.map(|(.., pose)| {
            let lies = Lies {
                at: figures.world_pos(&pose),
                facing: pose.orient,
            };
            (None, (lies, words(None)))
        });
        let scene = drawn.scene();
        let realms = scene.iter().map(|(realm, shown)| {
            let lies = Lies {
                at: shown.draw_center(),
                facing: DQuat::from_array(shown.facing),
            };
            (Some(realm), (lies, words(Some(realm))))
        });
        Some(DrewNow {
            at: drawn.at(),
            origin: drawn.origin()?,
            places: realms.chain(own).collect(),
        })
    })
}

/// What one tape of M29 read.
#[derive(Debug, Default)]
struct EdgeSeen {
    /// How many pictures; and in how many the player's own figure was missing, and the hull.
    pictures: usize,
    without_the_player: usize,
    without_the_hull: usize,
    /// The realms in whose frames the pictures stood, in the order of the drawn moments.
    origins: Vec<RealmId>,
    /// The drawn places with no computer's word, and the farthest place and facing from the words of the computer that speaks
    /// in the picture: metres and radians, who, the moment.
    without_truth: usize,
    worst: [(f64, Option<RealmId>, f64); 2],
    /// The farthest place and facing from the word of the computer that holds the thing.
    astray: [(f64, Option<RealmId>, f64); 2],
    /// The least and the largest way of the moment in one tick, in ticks, and for how many ticks it stood at most.
    goes: (f64, f64),
    stands: usize,
    /// How many ticks lay at most between the two words of one thing.
    apart: u64,
    /// For how many ticks the gateway took a computer's last word on, at most: one of a window's, and one of an inside that
    /// a neighbour relayed.
    gone_on: [u64; 2],
    /// The farthest that the thing went back along its way from one picture to the next, metres, and the farthest that it went
    /// ahead for one tick of the moment: each with its moment (M33).
    back: (f64, f64),
    ahead: (f64, f64),
    /// ★ How far the pilot's hull, which coasts, fell short of its even way from one picture to the next at most, metres, and
    /// its moment (M33).
    short: (f64, f64),
    /// The longest gap between the record of a thing and its landing, ticks.
    gap: u64,
    /// How many hand-overs the orchestrator began on the way (M33).
    begun: u64,
}

/// One tape of M29, or of M30.
#[derive(Clone, Copy, Debug)]
struct AtTheEdge {
    /// The player goes this way, which ends in the realm `ends`.
    way: Way,
    ends: RealmId,
    /// Whether the pilot's hull turns by 50° a second about its up axis. Then it has no engine and goes on by its speed.
    turns: bool,
    /// The seed of a line that brings each word toward the gateway up to [`M25_SLOW_TICKS`] later. `None`: a good line.
    slow: Option<u64>,
    /// Whose picture the tape reads: the one of the player who goes the way, or of a second player who stands still in the
    /// realm of this computer (M30).
    bystander: Option<NodeId>,
    /// The orchestrator falls silent for [`M33_SILENT`] ticks, this many ticks behind the one in which it takes up the
    /// hand-over (M33). `None`: it speaks all the time.
    silence: Option<(Silence, u64)>,
}

/// How the orchestrator falls silent (M33).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Silence {
    /// Its computer hangs: it takes no step, and what comes for it waits in its line.
    Hangs,
    /// Its cable is out: it goes on, nobody hears it, and it hears nobody.
    IsCutOff,
}

impl AtTheEdge {
    /// How the thing that goes this way stands in System 7, along the way, metres: `drawn` in the axes of System 7. The thing
    /// is the player, or the pilot's hull on the hull's own ways. `None` where the picture lacks one of the two.
    fn along(&self, drawn: &DrewNow) -> Option<f64> {
        let centre = Lies {
            at: DVec3::ZERO,
            facing: DQuat::IDENTITY,
        };
        let lies = |who: Option<RealmId>| {
            let is_the_origin = who == Some(drawn.origin);
            let place = drawn.places.get(&who).map(|(lies, _)| *lies);
            place.or_else(|| is_the_origin.then_some(centre))
        };
        let is_hull = matches!(self.way, Way::HullOut | Way::HullIn);
        let (thing, seven) = (lies(is_hull.then_some(hull_realm()))?, lies(Some(SYSTEM))?);
        let at = seven.facing.inverse() * (thing.at - seven.at);
        Some(at.z * f64::from(-self.way.stick()))
    }
}

/// ★ THE HULL COASTS toward the edge at 7 m/s and turns by 50° a second about its up axis, on the computer that holds it: a
/// pilot who holds the turn key and lets the engine rest.
fn the_hull_coasts_and_turns(topo: &mut Topology, way: Way) {
    let (node, realm, speed) = match way {
        Way::HullIn => (GALAXY, galaxy(), 7.0),
        _ => (SHARD, SYSTEM, -7.0),
    };
    let at = head_book(topo, node, realm)
        .expect("the realm places the hull")
        .at();
    let world = world_of(topo, node);
    let mut held = world.resource_mut::<vd_sim::stub::authored::MovingChildren>();
    let stands = held
        .motion_of(hull_realm())
        .expect("this computer holds the hull");
    let turning = vd_sim::stub::authored::AuthoredMotion::new(
        stands.place(),
        DVec3::new(0.0, 0.0, speed),
        stands.orient(),
        DVec3::new(0.0, 50_f64.to_radians(), 0.0),
        stands.tier(),
    );
    println!(
        "[M29] the hull begins at {:?} m, tier {:?}",
        turning.metres(),
        stands.tier()
    );
    held.adopt(hull_realm(), turning, at);
}

fn one_tape_at_the_edge(tape: AtTheEdge) -> EdgeSeen {
    let AtTheEdge {
        way,
        ends,
        turns,
        slow,
        bystander,
        silence,
    } = tape;
    let seed = slow.unwrap_or(0x0051_9700);
    let fabric = match silence {
        None => FaultFabric::with_lane_order(seed, 2),
        // (A cut takes the lanes down, and they come back as the shipped link does it.)
        Some(_) => {
            let redial = vd_tests::mesh_redial_without_leases(RIG_TICK_HZ);
            FaultFabric::with_lane_order_and_redial(seed, 2, redial)
        }
    };
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    let (looks, client) = bystander.map_or((subject, vd_tests::rigs::CLIENT), |node| {
        let beside = M30_BESIDE_M;
        let second = the_second_player_stands_at(&mut topo, &fabric, subject, node, beside);
        (second, WATCHER)
    });
    for first in way.before() {
        let _ = goes_the_ways(
            &[*first],
            M26_ENGINE,
            &mut topo,
            &stick,
            subject,
            &mut |_| (),
        );
    }
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    if slow.is_some() {
        let link = LinkPolicy {
            max_extra_delay_ticks: M25_SLOW_TICKS,
            ..LinkPolicy::default()
        };
        for from in [SHARD, GALAXY, DEST, HULL_NODE, ORCH] {
            fabric.set_policy(from, GATEWAY, link);
        }
    }
    let (mut stood, mut drew) = (Stood::default(), Vec::new());
    if turns {
        the_hull_coasts_and_turns(&mut topo, way);
    }
    // (The test gives a hull its speed at one tick. The words from before it are off the lines and out of the pictures when
    // the tape begins: a relayed word is one hop and up to four ticks late, and the client draws 2.4 ticks behind. ★ 8 ticks
    // were too few, M30's first run.)
    for _ in 0..20 {
        tick(&mut topo);
        stood.note(&mut topo, looks);
    }
    let engine = if turns { 0 } else { M26_ENGINE };
    let key = match way {
        Way::HullOut | Way::HullIn => DirectoryKey::Ship(hull_entity()),
        _ => DirectoryKey::Entity(subject),
    };
    let cut = |is_cut: bool| {
        for node in [GATEWAY, SHARD, GALAXY, DEST, HULL_NODE] {
            hold_link(&fabric, ORCH, node, is_cut);
            hold_link(&fabric, node, ORCH, is_cut);
        }
    };
    let begun = |topo: &mut Topology| -> u64 {
        let runtime = world_of(topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        runtime.crossings_started() + runtime.exterior_crossings_started()
    };
    let before = begun(&mut topo);
    let (mut silence, mut heals_in) = (silence, None::<u32>);
    let (mut on_its_way, mut taken_up_at) = (0, usize::MAX);
    let _ = goes_the_ways(&[way], engine, &mut topo, &stick, subject, &mut |t| {
        stood.note(t, looks);
        drew.extend(drew_now(t, client));
        let taken_up = head_of(t, key).is_some_and(|head| head.in_transfer.is_some());
        if taken_up {
            taken_up_at = taken_up_at.min(drew.len());
        }
        on_its_way += u64::from(taken_up | (on_its_way > 0));
        heals_in = heals_in.map(|left| left - 1);
        if heals_in == Some(0) {
            cut(false);
            heals_in = None;
        }
        match silence.filter(|(_, behind)| on_its_way > *behind) {
            None => {}
            Some((how, _)) => {
                if how == Silence::Hangs {
                    t.hang(ORCH, M33_SILENT);
                } else {
                    cut(true);
                    heals_in = Some(M33_SILENT);
                }
                silence = None;
            }
        }
    });
    assert_eq!(
        silence, None,
        "[M33] the fixture: the orchestrator fell silent"
    );
    let mut seen = EdgeSeen {
        begun: begun(&mut topo) - before,
        pictures: drew.len(),
        goes: (f64::INFINITY, 0.0),
        ..EdgeSeen::default()
    };
    seen.gap = [SHARD, GALAXY, HULL_NODE]
        .map(|node| stats(&mut topo, node).arrival_gap_ticks_max)
        .into_iter()
        .fold(0, u64::max);
    let is_traced = std::env::var("VD_TRACE").is_ok();
    // (The way out begins with a step of the fixture, so the way is read from the hand-over's first tick on.)
    for pair in drew[taken_up_at.min(drew.len())..].windows(2) {
        let goes = pair[1].at - pair[0].at;
        let places = tape.along(&pair[0]).zip(tape.along(&pair[1]));
        let went = places.map_or(0.0, |(from, to)| to - from);
        let short = goes * M33_WAYS_M[1] - went;
        if is_traced {
            println!(
                "[M33] {:.3} goes {goes:.3} went {went:.4} short {short:.4} at {:?} {:?}",
                pair[1].at,
                places.map(|(_, to)| to),
                pair[1].origin
            );
        }
        if -went > seen.back.0 {
            seen.back = (-went, pair[1].at);
        }
        if (goes > 0.0) & (went / goes.max(1.0) > seen.ahead.0) {
            seen.ahead = (went / goes.max(1.0), pair[1].at);
        }
        if short > seen.short.0 {
            seen.short = (short, pair[1].at);
        }
    }
    let (mut last, mut stands) = (None::<f64>, 0);
    let moments = drew.iter().map(|drawn| (drawn.at, drawn.origin));
    let mut moments: Vec<(f64, RealmId)> = moments.collect();
    moments.sort_by(|one, other| one.0.total_cmp(&other.0));
    seen.origins = moments.into_iter().map(|(_, origin)| origin).collect();
    seen.origins.dedup();
    for drawn in &drew {
        seen.without_the_player += usize::from(!drawn.places.contains_key(&None));
        let has_the_hull = drawn.places.contains_key(&Some(hull_realm()));
        seen.without_the_hull += usize::from(!has_the_hull & (drawn.origin != hull_realm()));
        for (who, (lies, words)) in &drawn.places {
            seen.apart = seen.apart.max(apart(*words));
            // Whose words are on the screen: the player's by the computer of the picture's realm, another realm's by the book
            // of either of the two computers that place it. And whose are the true ones: those of the computer that took the
            // thing.
            let speaks: Vec<Vec<RealmId>> = match who {
                None => vec![vec![drawn.origin]],
                Some(_) => vec![vec![SYSTEM, galaxy()], vec![galaxy(), SYSTEM]],
            };
            let holds = [ends, drawn.origin, SYSTEM, galaxy()];
            let off = |by: [&[RealmId]; 2]| {
                let word = stood.lies(*who, by, frame_of(drawn.origin), (*words, drawn.at));
                word.map(|word| lies.apart(word))
            };
            let pairs = speaks
                .iter()
                .flat_map(|first| speaks.iter().map(move |next| [first, next]));
            let said = pairs.filter_map(|[first, next]| off([first, next]));
            let said = said.min_by(|one, other| one[0].total_cmp(&other[0]));
            seen.without_truth += usize::from(said.is_none());
            for (farthest, off) in [
                (&mut seen.worst, said),
                (&mut seen.astray, off([&holds; 2])),
            ] {
                for (farthest, off) in farthest.iter_mut().zip(off.unwrap_or_default()) {
                    if off > farthest.0 {
                        *farthest = (off, *who, drawn.at);
                    }
                }
            }
        }
        if let Some(last) = last {
            let goes = drawn.at - last;
            seen.goes = (seen.goes.0.min(goes), seen.goes.1.max(goes));
            stands = if goes > 0.0 { 0 } else { stands + 1 };
            seen.stands = seen.stands.max(stands);
        }
        last = Some(drawn.at);
    }
    let stats = gateway_stats(&mut topo);
    seen.gone_on = [
        stats.window_gone_on_ticks_max,
        stats.window_relay_moving_skew_ticks,
    ];
    seen
}

/// How far a drawn place may stand from the truth at its moment in M29, metres. The records' grid is 1 µm; a player's
/// two computers each write one step a tick of the hand-over, and each place is turned into another frame at most twice.
const M29_OFF_M: f64 = 1.0e-4;

/// How far a drawn place may stand from the word of the computer that holds the thing, on a slow line, metres. The old
/// computer's copy goes on for three ticks behind the word of the take-over, which is one tick on its way, and it holds the
/// speed. So a player who walks at 2 m/s and stops in the tick of the take-over is drawn 4 ticks × 0.1 m too far at most.
const M29_ASTRAY_M: f64 = 0.4;

/// How far a drawn facing may be turned from the truth at its moment in M29, radians: 0.02 mm at one metre, and one pixel of a
/// 4K screen in 40. The records' grid for a facing is finer.
const M29_ASKEW: f64 = 2.0e-5;

/// How many ticks apart two words of one thing may lie on a good line in M29: the picture may stand one tick behind the
/// newest word of the player's own realm, where another computer's word is of that tick (rule 16; `late_ticks` at 20 Hz).
const M29_APART_TICKS: u64 = 2;

/// How far the push of a hull's engine takes the hull in the ticks in which no computer was heard, metres: a · t² / 2. The
/// gateway takes the last word on by its own speed and turn (rule 16), and nobody knows a push before it is heard.
fn unheard_m(way: Way, turns: bool, gone_on: u64) -> f64 {
    let is_pushed = matches!(way, Way::HullOut | Way::HullIn) & !turns;
    #[allow(clippy::cast_precision_loss)]
    let (push, secs) = (M26_ENGINE as f64 * 1.0e-6, gone_on as f64 / 20.0);
    f64::from(u8::from(is_pushed)) * push * secs * secs / 2.0
}

/// ★ M29, G-EDGE-PICTURE (F8-16a; the step 1 plan's §3.124 item 4; written before its run): WHAT A PLAYER SEES STANDS WHERE
/// IT IS, on each of the six ways through the edges of System 7 and of a hull. At each tick the test reads what the shipped
/// client draws and at which moment, and what the computers of System 7, of the galaxy and of the hull wrote of that
/// moment. One tape on a good line, and four in which each word toward the gateway comes up to 3 ticks later. Required:
/// (1) the fixture: in the order of the drawn moments the picture stands in the realm where the way begins, then in the one
/// where it ends, and in no other;
/// (2) in each picture, each realm and the player's own figure stand within 0.1 mm of a computer's own words: on the line
/// between the places of the two words round the drawn moment that came to the client. The player's words are those of the
/// computer whose realm the picture stands in. A word that the gateway took on by its own speed and turn misses the push of
/// the ticks in which no computer was heard, and nothing more ([`unheard_m`]);
/// (3) the player's own figure is in each picture, and no drawn place is without a computer's word;
/// (4) on the good line the moment goes on by one tick in each tick, and no two words lie farther apart than two ticks;
/// (5) on the good line each place is also within 0.1 mm of the word of the computer that HOLDS the thing. On a slow line it
/// is within 0.4 m of it: there the client draws the old computer's copy for some ticks after the take-over, while the
/// holder already obeys the stick.
///
/// PREDICTED: PASSES. On the text before F8-16 (4) FAILS on the good line: the picture stands for 5 to 8 ticks.
/// ★ RESTATED THREE TIMES, each time before the next run. In each run the good line was exact on each way. For a slow line
/// (2) first said nothing of three lawful things. A word can come later than the client's buffer of 2.4 ticks: the figure
/// stands at its newest word. A tick's word can never come: where three words land in one tick, the gateway tells the newest
/// one alone, and the client draws the straight line over the gap; a hull with a push of 2 m/s² bends off it by 5 mm over
/// three ticks. And the old computer's copy holds its speed while the holder obeys the stick: 5 cm at most in these tapes,
/// now claim (5). And (4) said that the moment never goes back on a slow line. It does, by up to 1.4 ticks: the client's own
/// clock, F8-16b's.
/// ★ RESTATED A FOURTH TIME with rules 15 and 16, before the first run on them: a late computer's last word goes on, so (2)
/// counts the push that nobody heard, and (4) lets the picture leave out one tick.
/// ★ RESTATED A FIFTH TIME: (1) read the pictures in the order of the ticks. Where the client's clock went back by two ticks
/// over the change (F8-16b's), the old picture was drawn once more, at its own moments.
///
/// **Example.** A pilot steps out of a hull that flies past System 7's station. In each frame the station, the hull and
/// the pilot stand where they stood at one instant, also in the frame in which the picture changes to System 7's.
fn m29_what_is_drawn_stands_where_it_is(way: Way, begins: RealmId, ends: RealmId) {
    m29_the_tapes(way, false, begins, ends);
}

/// ★ THE PILOT'S HULL TURNS WHILE IT CROSSES (ADDED to M29 after its fifth run): the same claims, with a hull that coasts over
/// the edge at 7 m/s and turns by 50° a second. The whole sky goes round the pilot, and System 8 stands 3 km away.
///
/// WHY: in three tapes of the slow lines the client held words that no computer wrote. Between the last word of the old star
/// system about the hull and the first one of the galaxy, the gateway holds the old rows and moves them by their speed. It does
/// not turn them.
///
/// PREDICTED before its first run: FAILS on the good line too: the sky stands for 2 to 3 ticks while the hull turns by 2.5° a
/// tick, so System 8 is drawn 130 to 400 m beside its place, and then it jumps. RUN: System 8 stood 7.2 m beside its place and
/// 4° askew on the good line, up to 122 m and 16.5° on a slow one. PREDICTED with rules 15 and 16: PASSES on each line, at most
/// 0.1 mm and 0.02 mrad off, because a word goes on by its turn too.
///
/// **Example.** A pilot flies out of System 7 and holds the turn key. The stars and the planets go round the hull evenly, also
/// in the ticks in which the galaxy takes the hull.
fn m29_the_sky_goes_round_a_hull_that_turns(way: Way) {
    m29_the_tapes(way, true, hull_realm(), hull_realm());
}

fn m29_the_tapes(way: Way, turns: bool, begins: RealmId, ends: RealmId) {
    let lines: Vec<Option<u64>> = [None]
        .into_iter()
        .chain((0..4).map(|n| Some(0x0051_9710 + n)))
        .collect();
    let into = match way.leads_into() {
        GALAXY => galaxy(),
        HULL_NODE => hull_realm(),
        _ => SYSTEM,
    };
    let tape = |slow: Option<u64>| AtTheEdge {
        way,
        ends: into,
        turns,
        slow,
        bystander: None,
        silence: None,
    };
    let seen = lines
        .into_iter()
        .map(|line| (line, one_tape_at_the_edge(tape(line))));
    let seen: Vec<(Option<u64>, EdgeSeen)> = seen.collect();
    for (line, seen) in &seen {
        println!("[M29] reading, {way:?}, turns {turns}, {line:?}: {seen:?}");
    }
    let mut origins = vec![begins, ends];
    origins.dedup();
    let without = |fault: &dyn Fn(&Option<u64>, &EdgeSeen) -> bool| {
        let faulty = seen.iter().filter(|(line, seen)| fault(line, seen));
        faulty.map(|(line, _)| *line).collect::<Vec<_>>()
    };
    assert_eq!(
        without(&|_, seen| (seen.origins != origins) | (seen.pictures < 60)),
        [],
        "[M29, {way:?}] (1) the tapes whose picture did not stand in {origins:?}, one after the other"
    );
    assert_eq!(
        without(&|_, seen| {
            let may_miss = M29_OFF_M + unheard_m(way, turns, seen.gone_on[0]);
            (seen.worst[0].0 > may_miss) | (seen.worst[1].0 > M29_ASKEW)
        }),
        [],
        "[M29, {way:?}] (2) the tapes with a drawn place or facing off the truth"
    );
    assert_eq!(
        without(&|_, seen| (seen.without_the_player > 0) | (seen.without_truth > 0)),
        [],
        "[M29, {way:?}] (3) the tapes with a picture without the player, or a place without a word"
    );
    let goes_wrong = |line: &Option<u64>, seen: &EdgeSeen| {
        let even = (seen.goes.0 - 1.0).abs().max((seen.goes.1 - 1.0).abs()) <= 1.0e-9;
        line.is_none() & !(even & (seen.apart <= M29_APART_TICKS))
    };
    assert_eq!(
        without(&goes_wrong),
        [],
        "[M29, {way:?}] (4) the good line, where a tick's word is missing or the moment did not go on by one tick"
    );
    let may_stand = |line: &Option<u64>| line.map_or(M29_OFF_M, |_| M29_ASTRAY_M);
    assert_eq!(
        without(&|line, seen| seen.astray[0].0 > may_stand(line)),
        [],
        "[M29, {way:?}] (5) the tapes with a drawn place too far from the word of the computer that holds the thing"
    );
}

#[test]
fn m29_what_a_player_sees_stands_where_it_is_on_the_way_out_of_a_star_system() {
    m29_what_is_drawn_stands_where_it_is(Way::Out, SYSTEM, galaxy());
}

#[test]
fn m29_what_a_player_sees_stands_where_it_is_on_the_way_into_a_star_system() {
    m29_what_is_drawn_stands_where_it_is(Way::In, galaxy(), SYSTEM);
}

#[test]
fn m29_what_a_player_sees_stands_where_it_is_on_the_way_aboard_a_hull() {
    m29_what_is_drawn_stands_where_it_is(Way::Aboard, SYSTEM, hull_realm());
}

#[test]
fn m29_what_a_player_sees_stands_where_it_is_on_the_way_out_of_a_hull() {
    m29_what_is_drawn_stands_where_it_is(Way::Ashore, hull_realm(), SYSTEM);
}

#[test]
fn m29_what_a_pilot_sees_stands_where_it_is_while_the_hull_flies_out_of_a_star_system() {
    m29_what_is_drawn_stands_where_it_is(Way::HullOut, hull_realm(), hull_realm());
}

#[test]
fn m29_what_a_pilot_sees_stands_where_it_is_while_the_hull_flies_into_a_star_system() {
    m29_what_is_drawn_stands_where_it_is(Way::HullIn, hull_realm(), hull_realm());
}

#[test]
fn m29_the_sky_goes_round_a_hull_that_turns_while_it_flies_out_of_a_star_system() {
    m29_the_sky_goes_round_a_hull_that_turns(Way::HullOut);
}

#[test]
fn m29_the_sky_goes_round_a_hull_that_turns_while_it_flies_into_a_star_system() {
    m29_the_sky_goes_round_a_hull_that_turns(Way::HullIn);
}

// ── ★ M30 (F8-16a; ruling PH83; the step 1 plan's §3.124 item 4): what a bystander sees of a hull that crosses ────────

/// How far from System 7's centre M30's second player stands in the galaxy, metres: beside the edge that the hull crosses.
const M30_BESIDE_M: f64 = 90.0;

/// ★ M30, G-EDGE-PICTURE FOR A BYSTANDER (F8-16a, rule 17 of the step 1 plan's §3.124 item 3b; written before its run). A
/// hull crosses the edge of System 7 while a second player stands still near it, in System 7 or in the galaxy. System 7's
/// computer names the hull up to the tick before the galaxy takes it, and the galaxy's from the tick behind that one on, so
/// for one tick at least nobody names it; the two words come over two lines, and
/// what is inside System 7 reaches a player in the galaxy one hop later. Ten tapes: the hull flies with its engine, or it
/// coasts and turns by 50° a second; each on a good line and on four slow ones. Required for the second player's picture:
/// (1) the fixture: it stands in the second player's own realm from the first tick to the last one;
/// (2) the hull and the player's own figure are in each picture, and no drawn place is without a computer's word;
/// (3) each realm and the own figure stand within 0.1 mm of a computer's own words round the drawn moment. The hull may miss
/// the push of the ticks in which no computer was heard, and nothing more ([`unheard_m`]);
/// (4) no facing is off by more than 0.02 mrad.
///
/// PREDICTED: PASSES on each line. On the text of F8-15e (2) FAILS on the slow lines: the hull is out of the picture for some
/// ticks, because System 7's next word names it no more and the galaxy's is late.
///
/// **Example.** A pilot flies out of System 7 past a friend who floats at the edge in a suit. The friend sees the hull fly
/// on and turn in each frame, also in the tick in which the galaxy takes it.
fn m30_a_bystander_sees_the_hull_where_it_is(way: Way, bystander: NodeId) {
    let (into, home) = match (way, bystander) {
        (Way::HullOut, GALAXY) => (galaxy(), galaxy()),
        (Way::HullOut, _) => (galaxy(), SYSTEM),
        (_, GALAXY) => (SYSTEM, galaxy()),
        (_, _) => (SYSTEM, SYSTEM),
    };
    let slow = (0..4).map(|n| Some(0x0051_9730 + n));
    let lines: Vec<Option<u64>> = std::iter::once(None).chain(slow).collect();
    let tapes = lines
        .into_iter()
        .flat_map(|slow| [false, true].map(|turns| (slow, turns)));
    let seen = tapes.map(|(slow, turns)| {
        let tape = AtTheEdge {
            way,
            ends: into,
            turns,
            slow,
            bystander: Some(bystander),
            silence: None,
        };
        ((slow, turns), one_tape_at_the_edge(tape))
    });
    let seen: Vec<((Option<u64>, bool), EdgeSeen)> = seen.collect();
    for (tape, seen) in &seen {
        println!("[M30] reading, {way:?} seen from {home:?}, {tape:?}: {seen:?}");
    }
    let without = |fault: &dyn Fn(bool, &EdgeSeen) -> bool| {
        let faulty = seen.iter().filter(|((_, turns), seen)| fault(*turns, seen));
        faulty.map(|(tape, _)| *tape).collect::<Vec<_>>()
    };
    assert_eq!(
        without(&|_, seen| (seen.origins != [home]) | (seen.pictures < 60)),
        [],
        "[M30, {way:?}] (1) the tapes (the seed, whether the hull turns) whose picture did not stand in {home:?}"
    );
    let is_whole = |seen: &EdgeSeen| {
        let lacks = [
            seen.without_the_hull,
            seen.without_the_player,
            seen.without_truth,
        ];
        lacks == [0; 3]
    };
    assert_eq!(
        without(&|_, seen| !is_whole(seen)),
        [],
        "[M30, {way:?}] (2) the tapes with a picture without the hull or the player, or a place without a word"
    );
    assert_eq!(
        without(&|turns, seen| {
            let [windows, relays] = seen.gone_on;
            seen.worst[0].0 > M29_OFF_M + unheard_m(way, turns, windows.max(relays))
        }),
        [],
        "[M30, {way:?}] (3) the tapes with a drawn place off the truth"
    );
    assert_eq!(
        without(&|_, seen| seen.worst[1].0 > M29_ASKEW),
        [],
        "[M30, {way:?}] (4) the tapes with a facing off the truth"
    );
}

#[test]
fn m30_a_player_in_a_star_system_sees_a_hull_fly_out_of_it() {
    m30_a_bystander_sees_the_hull_where_it_is(Way::HullOut, SHARD);
}

#[test]
fn m30_a_player_in_the_galaxy_sees_a_hull_fly_out_of_a_star_system() {
    m30_a_bystander_sees_the_hull_where_it_is(Way::HullOut, GALAXY);
}

#[test]
fn m30_a_player_in_a_star_system_sees_a_hull_fly_into_it() {
    m30_a_bystander_sees_the_hull_where_it_is(Way::HullIn, SHARD);
}

#[test]
fn m30_a_player_in_the_galaxy_sees_a_hull_fly_into_a_star_system() {
    m30_a_bystander_sees_the_hull_where_it_is(Way::HullIn, GALAXY);
}

// ── ★ M32, G-WHOLE-BODY (F8-16a; ruling PH83; the step 1 plan's §3.124 items 2, 4 and 14): the body goes over whole ──────

/// ★ THE PLAYER'S WINDOW AND HAND (F8-16a; the step 1 plan's §3.124 item 3b, rule 18): the shipped camera as the window runs it,
/// one frame a tick. The mouse turns the view at once, and the next input says the same look to the server. What the camera
/// asks for goes there the same way.
struct Eyes {
    camera: FollowCamera,
    stick: Stick,
    /// Each look that the camera asked the server for.
    asked: Vec<[f32; 2]>,
}

impl Eyes {
    fn of(stick: &Stick) -> Eyes {
        Eyes {
            camera: FollowCamera::new(DVec3::Y),
            stick: stick.clone(),
            asked: Vec::new(),
        }
    }

    /// The mouse turns by `look`, yaw and pitch, degrees.
    fn turns(&mut self, look: [f64; 2]) {
        let look = look.map(f64::to_radians);
        self.camera.apply_look(look[0], look[1]);
        self.stick.looks(look);
    }

    /// One frame: its moment, the realm in whose axes the picture stands, the camera there, and whether the player's own figure
    /// is in it.
    fn sees(&mut self, topo: &mut Topology) -> Option<(f64, RealmId, FollowCamera, bool)> {
        let camera = &mut self.camera;
        let seen = with_client(topo, |client| {
            let drawn = client.drawn()?;
            let own = client.pictures.figures().own_entity();
            let is_there = drawn.figures().iter().any(|(who, ..)| Some(*who) == own);
            let seen = camera.follow(&drawn);
            Some((drawn.at(), drawn.origin()?, seen, is_there))
        });
        let word = self.camera.take_word();
        word.into_iter()
            .for_each(|word| self.stick.looks(word.map(f64::from)));
        self.asked.extend(word);
        seen
    }

    /// How far the view and the player's body at `node` are turned apart, whole, radians.
    fn beside_the_body(&self, topo: &mut Topology, node: NodeId, subject: EntityId) -> f64 {
        let body = held(topo, node, subject).filter(|held| held.simulates);
        body.map_or(f64::INFINITY, |body| {
            turned_apart(picture_of(&self.camera), body.pose.orient)
        })
    }
}

/// A camera's picture as one turn: its look, and how the picture lies round it.
fn picture_of(camera: &FollowCamera) -> DQuat {
    vd_core::kinematics::orient_in_frame(camera.up, camera.yaw, camera.pitch)
}

/// How far two facings are turned apart, whole, radians: the look, and the roll round it.
fn turned_apart(one: DQuat, other: DQuat) -> f64 {
    let turn = other * one.inverse();
    2.0 * turn.xyz().length().atan2(turn.w.abs())
}

/// The angle between two directions, radians.
fn ways_apart(one: DVec3, other: DVec3) -> f64 {
    one.cross(other).length().atan2(one.dot(other))
}

/// What one tape of M32 read.
#[derive(Debug)]
struct WholeBody {
    /// The realms in whose frames the pictures stood, in the order of the drawn moments; how many pictures there were, and in
    /// how many the player's own figure was missing.
    origins: Vec<RealmId>,
    pictures: usize,
    without_the_player: usize,
    /// How far the two computers have the player apart, metres: in the tick in which the next one takes the player over, and
    /// in each of the ticks in which its old computer still states its copy; and how many ticks behind that tick the drawn
    /// picture changed.
    apart_m: Vec<f64>,
    changed: f64,
    /// How far the two have the player turned apart in the first of these ticks, whole, radians.
    askew: Option<f64>,
    /// How far the shipped camera's picture is turned beside the body's own facing at most, whole, radians, and at which moment.
    beside: (f64, f64),
    /// How far off the deck's level the eye's up lies at most, and the body's up at the next computer, radians.
    leans: [f64; 2],
    /// Each look that the camera asked the server for.
    asked: Vec<[f32; 2]>,
}

/// The hull turns at its berth by `degrees` a second about its up axis: its pilot turned it and let the key go, and nothing
/// brakes a turn in space.
fn the_berthed_hull_turns(topo: &mut Topology, degrees: f64) {
    let at = head_book(topo, SHARD, SYSTEM)
        .expect("System 7 places the hull")
        .at();
    let world = world_of(topo, SHARD);
    let mut held = world.resource_mut::<vd_sim::stub::authored::MovingChildren>();
    let stands = held
        .motion_of(hull_realm())
        .expect("System 7 holds the hull");
    let turning = vd_sim::stub::authored::AuthoredMotion::new(
        stands.place(),
        DVec3::ZERO,
        stands.orient(),
        DVec3::new(0.0, degrees.to_radians(), 0.0),
        stands.tier(),
    );
    held.adopt(hull_realm(), turning, at);
}

/// The cluster of M32 and M36 on the line `seed`: a player who went the `ways`, and a hull at its berth that turns by `degrees` a
/// second. System 7 tells the hull its row, as in the game.
fn beside_a_hull_that_turns(
    seed: u64,
    stick: &Stick,
    ways: &[Way],
    degrees: f64,
) -> (Topology, EntityId) {
    let fabric = FaultFabric::with_lane_order(seed, 2);
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, stick, 60.0, true);
    arm_the_cluster_s_beat(&mut topo);
    for node in [SHARD, HULL_NODE] {
        world_of(&mut topo, node).insert_resource(vd_sim::stub::told::WorldTag(1));
    }
    for way in ways {
        let _ = goes_the_ways(&[*way], M26_ENGINE, &mut topo, stick, subject, &mut |_| ());
    }
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    the_berthed_hull_turns(&mut topo, degrees);
    (topo, subject)
}

/// On how many lines M32 is played: each brings the words of one tick that take two lanes in another order.
const M32_LINES: u64 = 8;

/// One tape of M32: the player goes the `way` from the realm `begins` to the realm `ends`, over the edge of a hull that turns
/// by `degrees` a second, on the line `line`, and looks `down` degrees down. System 7 tells the hull its row, as in the game. On the way aboard the hull has
/// its body with an engine, as each built hull of the game has, so whoever is aboard is at its controls; the engine pushes
/// by nothing.
fn one_tape_of_a_whole_body(
    way: Way,
    (begins, ends): (RealmId, RealmId),
    (degrees, line, down): (f64, u64, f64),
) -> WholeBody {
    let stick = Stick::default();
    let (mut topo, subject) =
        beside_a_hull_that_turns(0x0051_9700 + line, &stick, way.before(), degrees);
    let (mut stood, mut taken_at) = (Stood::default(), None);
    let mut eyes = Eyes::of(&stick);
    let mut drew: Vec<(f64, RealmId, FollowCamera, bool)> = Vec::new();
    // The client draws some ticks behind the words, so the words are read for some ticks before the first picture is. The
    // player looks down in the eleventh of them.
    for tick in 0..40 {
        if (tick == 10) & (down > 0.0) {
            eyes.turns([0.0, -down]);
        }
        step_both(&mut topo);
        stood.note(&mut topo, subject);
        let _ = eyes.sees(&mut topo);
    }
    let mut leans = [0.0_f64; 2];
    let mut sees = |t: &mut Topology| {
        stood.note(t, subject);
        let holder = held(t, way.leads_into(), subject).filter(|held| held.simulates);
        if holder.is_some() {
            with_player(t, way.leads_into(), subject, |dot| {
                leans[1] = leans[1].max(ways_apart(dot.up, DVec3::Y));
            });
        }
        taken_at = taken_at.or(holder.map(|held| held.pose.universe_tick.0));
        drew.extend(eyes.sees(t));
    };
    let _ = goes_the_ways(&[way], 0, &mut topo, &stick, subject, &mut |t| {
        let mut body = hull_body();
        body.facts.max_push_micro_mps2 = 0;
        let has_its_body = (way == Way::Aboard).then_some(body);
        world_of(t, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(has_its_body));
        sees(t);
    });
    let taken = taken_at.expect("the fixture: the next computer takes the player over");
    let word_of = |tick: u64, realm: RealmId| stood.player.get(&(tick, realm));
    let two = |tick: u64| {
        let [was, is] = [begins, ends].map(|realm| {
            let word = word_of(tick, realm)?;
            stood.seen_from(word, &[SYSTEM], frame_of(SYSTEM))
        });
        was.zip(is)
    };
    let both = (taken..=taken + vd_wire::channels::copy_ticks(RIG_TICK_HZ)).filter_map(two);
    let apart_m = both.map(|(was, is)| was.pos.delta_m(is.pos, was.frame.tier()).length());
    let askew = two(taken).map(|(was, is)| turned_apart(was.orient, is.orient));
    // The body's own facing at a moment is the word of the computer that holds the player then.
    let mut beside = (0.0, 0.0);
    for (at, origin, seen, _) in &drew {
        leans[0] = leans[0].max(ways_apart(seen.up, DVec3::Y));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let words = [at.floor(), at.ceil()].map(|tick| UniverseTick(tick as u64));
        let by = words.map(|tick| [[begins, ends][usize::from(tick.0 >= taken)], begins, SYSTEM]);
        let body = stood.lies(
            None,
            [&by[0], &by[1]],
            frame_of(*origin),
            ((words[0], words[1]), *at),
        );
        let off = body.map_or(f64::INFINITY, |body| {
            turned_apart(body.facing, picture_of(seen))
        });
        if off > beside.0 {
            beside = (off, *at);
        }
    }
    let mut moments: Vec<(f64, RealmId)> = drew.iter().map(|drawn| (drawn.0, drawn.1)).collect();
    moments.sort_by(|one, other| one.0.total_cmp(&other.0));
    #[allow(clippy::cast_precision_loss)]
    let changed = moments
        .iter()
        .find(|(_, origin)| *origin == ends)
        .map_or(f64::INFINITY, |(at, _)| at - taken as f64);
    let mut origins: Vec<RealmId> = moments.into_iter().map(|(_, origin)| origin).collect();
    origins.dedup();
    WholeBody {
        origins,
        pictures: drew.len(),
        without_the_player: drew.iter().filter(|drawn| !drawn.3).count(),
        apart_m: apart_m.collect(),
        changed,
        askew,
        beside,
        leans,
        asked: eyes.asked,
    }
}

/// How far the steps in a frame that turns by `degrees` a second leave the straight line, metres: the split step is off by a
/// sixth of the cube of the turn of one tick, times the way to the axis, in each tick (`vd_core::law::split_step`). A
/// hand-over here takes at most 12 ticks, and the player is at most 20 m from the hull's axis.
fn turned_steps_off_m(degrees: f64) -> f64 {
    let turn = degrees.to_radians() * TICK_S;
    12.0 * HULL_SHELL_M * turn.powi(3) / 6.0
}

/// ★ M32, G-WHOLE-BODY (F8-16a; the step 1 plan's §3.124 items 2, 4 and 14; FOUND by two reviews; written before its run):
/// THE BODY GOES OVER WHOLE, AND THE LOOK WITH IT. A player flies aboard a hull that has its engine, and out of a hull; the
/// hull is still, or turns by 10° or by 50° a second. Required on each tape:
/// (1) the fixture: the picture stands in the realm where the way begins, then in the one where it ends, and in no other, and
/// the player is in each picture;
/// (2) in the tick in which the next computer takes the player over, the two computers have the player at one place within
/// 0.1 mm, plus the step's own error in a frame that turns ([`turned_steps_off_m`]), and the player looks one way by both
/// within 0.02 mrad; in each later tick of the copy they are apart by no more than the way that the holder's suit can have
/// pushed the player since, `a · t² / 2`; and the drawn picture changes at most two ticks behind the take-over;
/// (3) in each frame the shipped camera's picture lies as the player's body faces, whole, by the word of the computer that holds
/// the player, within 0.02 mrad;
/// (4) (ADDED with rule 18) the eye's up is the deck's in each frame, and the body's up at the next computer in each of its ticks,
/// within 0.02 mrad, also where the player looks 25° down at the sill; and the camera asks the server for nothing.
///
/// WHY M26 TO M29 DO NOT SHOW IT: they take the hull's body away on the ways of a player, and they tell the hull no turn.
///
/// PREDICTED on the text before f40 to f50: FAILS aboard: the places 0.3 to 0.6 m apart at the 2 m/s of this rig, and at 50°
/// a second the looks 2.5° for each tick of the hand-over; out of the hull that turns the places some centimetres.
/// PREDICTED now: PASSES.
/// ★ CORRECTED twice, by three faults of the test: it read a picture of a tick before its first word, and (2) asked for one
/// place in all the ticks of the copy, then up to the change of the picture. Behind the take-over the holder obeys the stick
/// and the copy holds its speed (M29's claim (5)). RUN: out of a hull that turns by 50° a second the suit brakes the 17 m/s
/// that the player has round the hull's axis, so the two are 4.8 cm apart one tick behind the take-over, and the picture
/// changes in that tick. The push itself changes the way of a tick by 10 cm from one tick to the next.
/// ★ ADDED: each turn on eight lines ([`M32_LINES`]), because one line hid a fault: where the player's first row in the hull
/// came before the word "the player is here", the gateway dropped it, and the look went over with the turn of the tick after
/// (0.0087 rad at 10° a second, 0.0436 rad at 50°, for the whole stay). Rule 14 has its cure (`gateway/early.rs`).
/// PREDICTED for claim (4) on the text before rule 18: FAILS on each tape with a look down: both ups lean by 25°.
///
/// **Example.** A pilot turned the ship and let the key go. A friend floats into it, looks at a station through the door, and
/// takes the controls. The view does not step back, does not roll, and still looks at the station, and `W` pushes the ship
/// toward it.
fn m32_the_body_goes_over_whole(way: Way, begins: RealmId, ends: RealmId) {
    let turns = [0.0, 10.0, 50.0].into_iter();
    let turns = turns.flat_map(|degrees| [0.0, 25.0].map(|down| (degrees, down)));
    let tapes =
        turns.flat_map(|(degrees, down)| (0..M32_LINES).map(move |line| (degrees, line, down)));
    let tapes = tapes.map(|tape| {
        let seen = one_tape_of_a_whole_body(way, (begins, ends), tape);
        let (degrees, line, down) = tape;
        println!(
            "[M32] reading, {way:?}, the hull turns by {degrees} degrees a second, line {line}, the player looks {down} degrees \
             down: {seen:?}"
        );
        (tape, seen)
    });
    let tapes: Vec<((f64, u64, f64), WholeBody)> = tapes.collect();
    let wrong = |fault: &dyn Fn(f64, &WholeBody) -> bool| {
        let faulty = tapes.iter().filter(|(tape, seen)| fault(tape.0, seen));
        faulty
            .map(|(tape, _)| *tape)
            .collect::<Vec<(f64, u64, f64)>>()
    };
    let is_whole = |seen: &WholeBody| {
        (seen.origins == [begins, ends]) & (seen.pictures >= 60) & (seen.without_the_player == 0)
    };
    assert_eq!(
        wrong(&|_, seen| !is_whole(seen)),
        [],
        "[M32, {way:?}] (1) the turns of the hull at which the picture changed more than once, or lacked the player"
    );
    let ticks =
        usize::try_from(vd_wire::channels::copy_ticks(RIG_TICK_HZ)).expect("some ticks") + 1;
    let push = vd_sim::stub::StubConfig::rig_suit(2.0, TICK_S).push_mps2;
    let are_one = |degrees: f64, seen: &WholeBody| {
        let off = M29_OFF_M + turned_steps_off_m(degrees);
        #[allow(clippy::cast_precision_loss)]
        let pushed = |tick: usize| push * (tick as f64 * TICK_S).powi(2) / 2.0;
        let mut apart = seen.apart_m.iter().enumerate();
        (seen.apart_m.len() == ticks)
            & apart.all(|(tick, apart)| *apart <= off + pushed(tick))
            & seen.askew.is_some_and(|askew| askew <= M29_ASKEW)
            & (seen.changed <= 2.0)
    };
    assert_eq!(
        wrong(&|degrees, seen| !are_one(degrees, seen)),
        [],
        "[M32, {way:?}] (2) the turns of the hull at which the two computers have the player at two places, or turned"
    );
    assert_eq!(
        wrong(&|_, seen| seen.beside.0 > M29_ASKEW),
        [],
        "[M32, {way:?}] (3) the turns of the hull at which the camera looks beside the body"
    );
    let is_level = |seen: &WholeBody| seen.leans.iter().all(|lean| *lean <= M29_ASKEW);
    assert_eq!(
        wrong(&|_, seen| !is_level(seen) | !seen.asked.is_empty()),
        [],
        "[M32, {way:?}] (4) the turns of the hull at which the eye or the body stands askew, or the camera asks for a look"
    );
}

#[test]
fn m32_the_body_goes_over_whole_on_the_way_aboard_a_hull_with_its_engine() {
    m32_the_body_goes_over_whole(Way::Aboard, SYSTEM, hull_realm());
}

#[test]
fn m32_the_body_goes_over_whole_on_the_way_out_of_a_hull() {
    m32_the_body_goes_over_whole(Way::Ashore, hull_realm(), SYSTEM);
}

// ── ★ M36, G-ONE ON THE REAL PATH (F8-16a; rulings PH42 and PH83; the step 1 plan's §3.124 item 3b, rule 18) ───────────

/// What a tape of M36 read.
#[derive(Debug)]
struct LooksSeen {
    /// Each look that the camera asked the server for.
    asked: Vec<[f32; 2]>,
    /// How far the view and the body are turned apart, whole, radians: ten ticks behind the mouse's last turn, and at most from two
    /// and a half seconds behind it on.
    lands: f64,
    heals: f64,
    /// How far the view turned by itself behind the mouse's last turn, whole, radians.
    strays: f64,
    /// How far the way that `W` takes the player lies beside the way that the player looks, radians.
    way: f64,
}

/// The rest of a tape of M36, from the mouse's last turn on: ten ticks, then forty, then sixty; then `W` for a second.
fn m36_reads_the_rest(
    (topo, node, subject): (&mut Topology, NodeId, EntityId),
    eyes: &mut Eyes,
) -> LooksSeen {
    let view = picture_of(&eyes.camera);
    let mut goes = |eyes: &mut Eyes, ticks: u32| {
        let apart = (0..ticks).map(|_| {
            step_both(topo);
            let _ = eyes.sees(topo);
            eyes.beside_the_body(topo, node, subject)
        });
        apart.collect::<Vec<f64>>()
    };
    let lands = goes(eyes, 10)[9];
    let _ = goes(eyes, 40);
    let heals = goes(eyes, 60).into_iter().fold(0.0, f64::max);
    let strays = turned_apart(view, picture_of(&eyes.camera));
    let place =
        |topo: &mut Topology| metres(&held(topo, node, subject).expect("the player is here").pose);
    let from = place(topo);
    eyes.stick.set(1);
    let _ = both_until(topo, 20, |t| eyes.sees(t).is_none());
    let went = place(topo) - from;
    LooksSeen {
        asked: eyes.asked.clone(),
        lands,
        heals,
        strays,
        way: ways_apart(went, eyes.camera.forward()),
    }
}

/// ★ M36 (F8-16a; the step 1 plan's §3.124 item 3b, rule 18; written before its run): THE LINE LOSES THREE INPUTS while a player
/// turns the mouse by 60° to the left and 20° down in half a second. The player floats in System 7, or stands aboard a hull that
/// turns by 10° a second. Required on each of four lines:
/// (1) the fixture: ten ticks behind the mouse's last turn the body stands 19° beside the view;
/// (2) from two and a half seconds behind it on, the view and the body are one, whole, within a pixel; the camera asked for one
/// look, and the view did not turn by itself (0.02 mrad);
/// (3) then `W` takes the player the way that they look, within a pixel.
///
/// PREDICTED on the text before rule 18: FAILS at (2) and (3): the body stays 19° beside the view for good.
///
/// **Example.** A player turns to a station while somebody in the house starts a download. Before, `W` took them 19° beside the
/// station, and each later loss came on top.
fn m36_the_line_loses_a_look(aboard: bool) {
    let tapes = (0..4).map(|line| {
        let stick = Stick::default();
        let ways: &[Way] = if aboard { &[Way::Aboard] } else { &[] };
        let node = [SHARD, HULL_NODE][usize::from(aboard)];
        let (mut topo, subject) = beside_a_hull_that_turns(0x0051_9736 + line, &stick, ways, 10.0);
        let mut eyes = Eyes::of(&stick);
        for tick in 0..30 {
            if tick >= 20 {
                eyes.turns([6.0, -2.0]);
            }
            if tick == 24 {
                with_client(&mut topo, |client| client.loses_inputs(3));
            }
            step_both(&mut topo);
            let _ = eyes.sees(&mut topo);
        }
        m36_reads_the_rest((&mut topo, node, subject), &mut eyes)
    });
    let tapes: Vec<LooksSeen> = tapes.collect();
    println!("[M36] reading, aboard {aboard}: {tapes:?}");
    let a_pixel = vd_core::geometry::drawable_theta_min_rad();
    let lost = [18.0_f64, 6.0].map(f64::to_radians);
    let lost = lost[0].hypot(lost[1]);
    assert!(
        tapes
            .iter()
            .all(|seen| (seen.lands - lost).abs() < 0.1 * lost),
        "[M36, aboard {aboard}] (1) the fixture: the line lost {lost} rad: {tapes:?}"
    );
    let is_one = |seen: &LooksSeen| (seen.heals <= a_pixel) & (seen.strays <= M29_ASKEW);
    assert!(
        tapes
            .iter()
            .all(|seen| is_one(seen) & (seen.asked.len() == 1)),
        "[M36, aboard {aboard}] (2) the view and the body behind the camera's word: {tapes:?}"
    );
    assert!(
        tapes.iter().all(|seen| seen.way <= a_pixel),
        "[M36, aboard {aboard}] (3) the way that `W` goes beside the view: {tapes:?}"
    );
}

#[test]
fn m36_the_server_hears_a_look_that_the_line_lost_in_a_star_system() {
    m36_the_line_loses_a_look(false);
}

#[test]
fn m36_the_server_hears_a_look_that_the_line_lost_aboard_a_hull_that_turns() {
    m36_the_line_loses_a_look(true);
}

/// ★ M36, A QUICK TURN AT AN EDGE (F8-16a; the step 1 plan's §3.124 item 3b, rule 18; written before its run): the thing's computer
/// asks for a hand-over, the player turns back at once and turns the mouse by 5° a tick for 20 ticks, and the hand-over ends where
/// it began. In its cut the gateway keeps the inputs. Required: (1) the fixture: one hand-over is open and stands at its freeze,
/// and the player stays at home; (2) ten ticks behind the mouse's last turn the view and the body are one, whole (0.02 mrad),
/// before any word of the camera; (3) the camera asks for nothing, and `W` takes the player the way that they look, within a
/// pixel.
///
/// PREDICTED on the text before the gateway gave the kept inputs back (b33_gw): FAILS at (2): the looks of 2 to 4 ticks, 10° to
/// 20°, are gone until the camera's word; and at (3), one word.
///
/// **Example.** A player floats out of a hull's door by 5 cm, thinks again and turns round. The hull's inside stands where they
/// look.
fn m36_a_quick_turn_at_an_edge(label: &str, boot: fn() -> Leaver) {
    let mut run = boot();
    let (home, thing) = (run.home.node, run.thing);
    let mut eyes = Eyes::of(&run.stick);
    let asked = (0..1_200).find(|_| {
        let _ = run.until(1, |_| false);
        let _ = eyes.sees(&mut run.topo);
        run.request_in_flight().is_some()
    });
    run.stick.set(-1);
    let mut states: Vec<String> = Vec::new();
    for _ in 0..20 {
        eyes.turns([5.0, 1.0]);
        let _ = run.until(1, |_| false);
        let _ = eyes.sees(&mut run.topo);
        states.extend(saga_states(&mut run.topo));
    }
    run.stick.set(0);
    let seen = m36_reads_the_rest((&mut run.topo, home, thing), &mut eyes);
    let freezes = states
        .iter()
        .filter(|state| state.starts_with("Freezing"))
        .count();
    let stays = run.is_settled_at(home);
    println!(
        "[M36, {label}] reading: asked after {asked:?} ticks, {freezes} ticks at the freeze, at home {stays}: {seen:?}"
    );
    assert!(
        asked.is_some() & (freezes > 0) & stays,
        "[M36, {label}] (1) the fixture: {asked:?}, {freezes}, {stays}: {states:?}"
    );
    assert!(
        seen.lands <= M29_ASKEW,
        "[M36, {label}] (2) the view beside the body: {seen:?}"
    );
    let a_pixel = vd_core::geometry::drawable_theta_min_rad();
    assert!(
        seen.asked.is_empty() & (seen.way <= a_pixel),
        "[M36, {label}] (3) the camera's words, and the way that `W` goes: {seen:?}"
    );
}

#[test]
fn m36_a_quick_turn_at_the_edge_of_a_star_system_loses_no_look() {
    m36_a_quick_turn_at_an_edge("System 7", a_player_leaves);
}

#[test]
fn m36_a_quick_turn_at_the_edge_of_a_planet_loses_no_look() {
    m36_a_quick_turn_at_an_edge("the planet", a_player_leaves_its_planet);
}

/// ★ M36, THE MOUSE TURNS THROUGH A HAND-OVER (F8-16a; the step 1 plan's §3.124 item 3b, rule 18; written before its run): a player
/// goes each of the four ways, through the edge of System 7 and of a hull that turns by 50° a second, and swings the mouse all
/// the while: 4° to the left and 1° up in each of five ticks, then back. In each tick it goes 0.1° to the left besides, so the
/// looks of no run of ticks sum to nought. Required: ten ticks behind the mouse's last turn the view and the body are one, whole
/// (0.02 mrad), and the camera asks for nothing: each look counts once, whichever computer has the player.
///
/// PREDICTED for the first run, with no 0.1°: PASSES. RUN: 11 of the 16 tapes FAILED, NOT PREDICTED: one look is lost where the
/// record left before it came to the old computer, and five to six on each quick way back, where an older copy of the player
/// stands at the new one. Of the other five, four were right only because the looks that they lost summed to nought; so the
/// 0.1° was added. PREDICTED with it, on that text: at least 12 of the 16 tapes FAIL: three on the way out of System 7, all on
/// the two ways back (into System 7, out of the hull), and one or more on the way aboard.
fn m36_the_mouse_turns_through_a_hand_over(way: Way, node: NodeId) {
    let tapes = (0..4).map(|line| {
        let stick = Stick::default();
        let (mut topo, subject) =
            beside_a_hull_that_turns(0x0051_9760 + line, &stick, way.before(), 50.0);
        let mut eyes = Eyes::of(&stick);
        let _ = both_until(&mut topo, 20, |t| {
            let _ = eyes.sees(t);
            false
        });
        let mut tick = 0_u32;
        let _ = goes_the_ways(&[way], M26_ENGINE, &mut topo, &stick, subject, &mut |t| {
            let _ = eyes.sees(t);
            let swing = [1.0, -1.0][usize::from(tick % 10 >= 5)];
            eyes.turns([4.0 * swing + 0.1, swing]);
            tick += 1;
        });
        m36_reads_the_rest((&mut topo, node, subject), &mut eyes)
    });
    let tapes: Vec<LooksSeen> = tapes.collect();
    println!("[M36] reading, the mouse turns, {way:?}: {tapes:?}");
    assert!(
        tapes
            .iter()
            .all(|seen| (seen.lands <= M29_ASKEW) & seen.asked.is_empty()),
        "[M36, {way:?}] the view and the body behind a hand-over in which the mouse turned: {tapes:?}"
    );
}

#[test]
fn m36_the_mouse_turns_on_the_way_out_of_a_star_system() {
    m36_the_mouse_turns_through_a_hand_over(Way::Out, GALAXY);
}

#[test]
fn m36_the_mouse_turns_on_the_way_into_a_star_system() {
    m36_the_mouse_turns_through_a_hand_over(Way::In, SHARD);
}

#[test]
fn m36_the_mouse_turns_on_the_way_aboard_a_hull_that_turns() {
    m36_the_mouse_turns_through_a_hand_over(Way::Aboard, HULL_NODE);
}

#[test]
fn m36_the_mouse_turns_on_the_way_out_of_a_hull_that_turns() {
    m36_the_mouse_turns_through_a_hand_over(Way::Ashore, SHARD);
}

// ── ★ M33, G-ONE-TIME ON THE SIX WAYS (F8-16b; ruling PH83; the step 1 plan's §3.124 item 4): a silent orchestrator ───────

/// For how many ticks the orchestrator is silent in M33: longer than the window of a hand-over, 57 ticks.
const M33_SILENT: u32 = 100;

/// How far the player goes in one tick in M33, and the pilot's hull, which coasts, metres.
const M33_WAYS_M: [f64; 2] = [0.1, 0.35];

/// ★ M33 (F8-16b; ruling PH83; the step 1 plan's §3.124 item 4; written before its run): THE ORCHESTRATOR FALLS SILENT IN
/// THE MIDDLE OF A HAND-OVER, AND THE THING THAT CROSSES GOES ITS WAY. On each of the six ways through the edges of System 7
/// and of a hull the orchestrator's computer hangs, or its cable is out, for five seconds, from one of eight ticks on: the
/// one in which it takes up the hand-over, or up to seven ticks later. The pilot's hull coasts at 7 m/s and turns by 50° a
/// second. Required on each tape:
/// (1) the fixture: the picture stands in the realm where the way begins, then in the one where it ends, and in no other;
/// (2) each drawn place is within 0.1 mm of a computer's own words, and each facing within 0.02 mrad;
/// (3) the player is in each picture, and no drawn place is without a word;
/// (4) the moment never goes back, and it stands for at most 60 ticks, while no clock goes on;
/// (5) the thing never goes back along its way, and in one tick of the moment it goes ahead by at most four ticks of its way.
/// (Where the window of the hand-over is over, the old computer's copy stands at the edge and the body goes on from the
/// promote, up to three ticks ahead of it.)
/// (6) where the orchestrator hung, it began one hand-over: what it waited for lies in its line when it goes on, it reads its
/// line before it judges anybody, and a deadline counts the ticks that it lived.
///
/// PREDICTED for the first text (the hang alone, claims 1 to 5): the four ways of the player PASS, the two of the hull FAIL at
/// (5) by a step back of 0.35 m to 1.75 m. RUN: all PASS, the hull at most 0.4 µm off its even way: NOT PREDICTED. A hull at
/// its source has no bound of its own, and it needs none: while the orchestrator is silent the clock of the source stands,
/// and the word that takes the hull away comes with the clock's next one. The run showed another fault: the orchestrator
/// gave up each hand-over whose answer lay in its line, because its clock went on by all the ticks of the hang at once.
/// PREDICTED for claim (6) on that text: FAILS in the tapes in which the hang begins before the commit. (The claim's first
/// form read the shards' count of cleared latches, which counts the normal end of a hand-over too: CORRECTED.)
///
/// **Example.** A pilot flies out of System 7, and in that moment the orchestrator's computer reads a slow disk for five
/// seconds. The stars stand for two of them. Then the flight goes on from where it stood.
fn m33_the_orchestrator_is_silent_in_a_hand_over(way: Way, begins: RealmId, ends: RealmId) {
    let is_hull = matches!(way, Way::HullOut | Way::HullIn);
    let into = match way.leads_into() {
        GALAXY => galaxy(),
        HULL_NODE => hull_realm(),
        _ => SYSTEM,
    };
    let tapes = [Silence::Hangs, Silence::IsCutOff]
        .into_iter()
        .flat_map(|how| (0..8).map(move |behind| (how, behind)));
    let seen = tapes.map(|silence| {
        let tape = AtTheEdge {
            way,
            ends: into,
            turns: is_hull,
            slow: None,
            bystander: None,
            silence: Some(silence),
        };
        (silence, one_tape_at_the_edge(tape))
    });
    let seen: Vec<((Silence, u64), EdgeSeen)> = seen.collect();
    for ((how, behind), seen) in &seen {
        println!("[M33] reading, {way:?}, {how:?} {behind} ticks behind: {seen:?}");
    }
    let without = |fault: &dyn Fn(&EdgeSeen) -> bool| {
        let faulty = seen.iter().filter(|(_, seen)| fault(seen));
        faulty.map(|(silence, _)| *silence).collect::<Vec<_>>()
    };
    let mut origins = vec![begins, ends];
    origins.dedup();
    let none: [(Silence, u64); 0] = [];
    assert_eq!(
        without(&|seen| (seen.origins != origins) | (seen.pictures < 60)),
        none,
        "[M33, {way:?}] (1) the tapes whose picture did not stand in {origins:?}, one after the other"
    );
    assert_eq!(
        without(&|seen| (seen.worst[0].0 > M29_OFF_M) | (seen.worst[1].0 > M29_ASKEW)),
        none,
        "[M33, {way:?}] (2) the tapes with a drawn place or facing off the computers' words"
    );
    assert_eq!(
        without(&|seen| (seen.without_the_player > 0) | (seen.without_truth > 0)),
        none,
        "[M33, {way:?}] (3) the tapes with a picture without the player, or a place without a word"
    );
    assert_eq!(
        without(&|seen| (seen.goes.0 < 0.0) | (seen.stands > 60)),
        none,
        "[M33, {way:?}] (4) the tapes whose moment went back, or stood for too long"
    );
    let goes_m = M33_WAYS_M[usize::from(is_hull)];
    assert_eq!(
        without(&|seen| (seen.back.0 > M29_OFF_M) | (seen.ahead.0 > 4.0 * goes_m)),
        none,
        "[M33, {way:?}] (5) the tapes in which the thing did not go its way evenly"
    );
    let mut began_again = without(&|seen| seen.begun != 1);
    began_again.retain(|(how, _)| *how == Silence::Hangs);
    assert_eq!(
        began_again, none,
        "[M33, {way:?}] (6) the tapes in which a hang ended a hand-over, so that another one began"
    );
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_player_flies_out_of_a_star_system() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::Out, SYSTEM, galaxy());
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_player_flies_into_a_star_system() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::In, galaxy(), SYSTEM);
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_player_goes_aboard_a_hull() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::Aboard, SYSTEM, hull_realm());
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_player_leaves_a_hull() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::Ashore, hull_realm(), SYSTEM);
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_hull_flies_out_of_a_star_system() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::HullOut, hull_realm(), hull_realm());
}

#[test]
fn m33_the_orchestrator_is_silent_while_a_hull_flies_into_a_star_system() {
    m33_the_orchestrator_is_silent_in_a_hand_over(Way::HullIn, hull_realm(), hull_realm());
}

// ── ★ M34 (F8-16b; rulings PH42, PH55 and PH83; the step 1 plan's §3.124 part A2, rule 7): a realm that flies ─────────

/// System 7's shell in M34, and how fast it flies through the galaxy. In the 57 ticks by which the game leads a hull, that is
/// 85.5 km, so a place that is led by it lies deep in the shell.
const M34_SHELL_M: f64 = 100_000.0;
const M34_FLIES_MPS: f64 = 30_000.0;

/// How far inside System 7's edge the hull stands at the start of M34, and how fast it coasts out.
const M34_INSIDE_M: f64 = 40.0;
const M34_COASTS_MPS: f64 = 5.0;

/// ★ M34 (F8-16b; the step 1 plan's §3.124 part A2, rule 7; written before its run): A HULL LEAVES A STAR SYSTEM THAT FLIES
/// THROUGH THE GALAXY AT 30 km/s, AND ITS PILOT TURNS BACK. The hull coasts out over the edge of System 7's realm at 5 m/s, on
/// the side behind the star system's way, before it or beside it. From the commit on the pilot pushes back with the engine
/// (2 m/s²), until the hull is in System 7 again; then it coasts. Required:
/// (1) System 7 has the hull, then the galaxy, then System 7, and no more changes in 200 ticks after it: two hand-overs begin;
/// (2) the engine answers: the hull is slower by 1 m/s at most 40 ticks behind the stick.
///
/// PREDICTED on the text before rule 7: FAILS on each side. Behind the way the galaxy leads the hull 85.5 km into System 7 and
/// gives it back at once, again and again. Before the way and beside it the led place is outside System 7 for good, so the
/// galaxy keeps the hull when it is back inside.
///
/// **Example.** A pilot flies out of the third planet's realm to see it whole, and turns home. The ship changes hands twice,
/// and the engine works on both sides.
fn m34_a_hull_leaves_a_star_system_that_flies_and_comes_back(label: &str, way: DVec3) {
    let fabric = FaultFabric::new(0x0051_9834, 2);
    let (mut topo, stick, _pilot) = a_piloted_hull(&fabric);
    stick.set(0);
    let root = live_region(galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy);
    let system = live_region(
        SYSTEM,
        Some(galaxy()),
        DVec3::ZERO,
        M34_SHELL_M,
        Tier::Galaxy,
    );
    let hull = live_region(
        hull_realm(),
        Some(SYSTEM),
        BERTH_M,
        HULL_SHELL_M,
        Tier::Fine,
    );
    let flies = MotionFn(Arc::new(move |secs| {
        let centre = LatticePos::from_metres(way * (M34_FLIES_MPS * secs), Tier::Galaxy);
        FramePlacement {
            origin_cell: centre.cell(),
            origin: centre.offset(),
            velocity: way * M34_FLIES_MPS,
            orientation: DQuat::IDENTITY,
            angular_velocity: DVec3::ZERO,
        }
    }));
    for (node, own, regions, moves) in [
        (SHARD, SYSTEM, vec![root, system, hull], BTreeMap::new()),
        (
            GALAXY,
            galaxy(),
            vec![root, system],
            [(SYSTEM, flies)].into(),
        ),
    ] {
        *world_of(&mut topo, node).resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(regions)
                .with_own_realm(own)
                .with_moving_children(moves);
    }
    let edge = DVec3::NEG_Z * (M34_SHELL_M - M34_INSIDE_M);
    let coasts = vd_sim::stub::authored::AuthoredMotion::new(
        LatticePos::from_metres(edge, Tier::Fine),
        DVec3::NEG_Z * M34_COASTS_MPS,
        DQuat::IDENTITY,
        DVec3::ZERO,
        Tier::Fine,
    );
    let at = head_book(&mut topo, SHARD, SYSTEM)
        .expect("System 7 places the hull")
        .at();
    world_of(&mut topo, SHARD)
        .resource_mut::<vd_sim::stub::authored::MovingChildren>()
        .adopt(hull_realm(), coasts, at);
    let begun = |t: &mut Topology| {
        let runtime = world_of(t, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        runtime.exterior_crossings_started()
    };
    // How fast the hull flies out of System 7, from the computer that has it.
    let out_mps = |t: &mut Topology, node: NodeId| {
        let hulls = world_of(t, node).resource::<vd_sim::stub::authored::MovingChildren>();
        let motion = hulls.motion_of(hull_realm())?;
        let system = if node == GALAXY {
            way * M34_FLIES_MPS
        } else {
            DVec3::ZERO
        };
        Some((motion.vel_mps() - system).dot(DVec3::NEG_Z))
    };
    let before = begun(&mut topo);
    let mut held_by = vec![SHARD];
    let (mut turned_at, mut answers) = (None, None);
    let mut rests = 0;
    for k in 0..2_400_u64 {
        tick(&mut topo);
        let holders = hull_holders(&mut topo);
        let holds = (holders.len() == 1).then(|| holders[0]);
        held_by.extend(holds.filter(|node| held_by.last() != Some(node)));
        if turned_at.is_none() & (held_by.last() == Some(&GALAXY)) {
            stick.set(-1);
            turned_at = Some(k);
        }
        let last = *held_by.last().expect("System 7 had it first");
        let mps = out_mps(&mut topo, last).unwrap_or(M34_COASTS_MPS);
        let is_slower = turned_at.is_some() & (mps < M34_COASTS_MPS - 1.0);
        answers = answers
            .or(is_slower.then_some(k))
            .filter(|_| turned_at.is_some());
        if held_by.len() > 2 {
            stick.set(0);
            rests += 1;
        }
        if rests > 200 {
            break;
        }
    }
    let answers = answers
        .zip(turned_at)
        .map(|(answers, turned)| answers - turned);
    println!(
        "[M34] reading, {label}: the hull's computers {held_by:?}, {} hand-overs begun; the engine answers {answers:?} ticks \
         behind the stick",
        begun(&mut topo) - before,
    );
    assert_eq!(
        (held_by, begun(&mut topo) - before),
        (vec![SHARD, GALAXY, SHARD], 2),
        "[M34, {label}] (1) the computers that had the hull, and the hand-overs that began"
    );
    assert!(
        answers.is_some_and(|ticks| ticks <= 40),
        "[M34, {label}] (2) the engine answers {answers:?} ticks behind the stick"
    );
}

#[test]
fn m34_a_hull_leaves_a_flying_star_system_behind_its_way() {
    m34_a_hull_leaves_a_star_system_that_flies_and_comes_back("behind the way", DVec3::Z);
}

#[test]
fn m34_a_hull_leaves_a_flying_star_system_before_its_way() {
    m34_a_hull_leaves_a_star_system_that_flies_and_comes_back("before the way", DVec3::NEG_Z);
}

#[test]
fn m34_a_hull_leaves_a_flying_star_system_beside_its_way() {
    m34_a_hull_leaves_a_star_system_that_flies_and_comes_back("beside the way", DVec3::X);
}

// ── ★ M35 (F8-16a; rulings PH42 and PH83; the step 1 plan's §3.124 item 3a, rule 4): into the game's own ship ──────────

/// Half of the game's own hull, as its builder states it: 12 m wide, 6 m high and 40 m long.
const M35_HALF_M: DVec3 = DVec3::new(6.0, 3.0, 20.0);
/// How hard its engine pushes, µm/s².
const M35_ENGINE: i64 = 5_000_000;
/// System 7's shell in M35, metres: the ship does not come to it.
const M35_SHELL_M: f64 = 2_000.0;
/// How long M35 watches the player in the ship, ticks.
const M35_ABOARD_TICKS: u64 = 120;

/// ★ M35 (F8-16a; the step 1 plan's §3.124 item 3a, rule 4; written before its run): A PLAYER DIVES INTO THEIR OWN SHIP AND
/// STAYS IN IT. The player wears the game's own suit and flies at its full stick, 15 m/s, into the game's own hull, which
/// floats in System 7 with its engine; the stick stays pushed. Each way in is a cell. Required:
/// (1) one hand-over begins, and from the take-over on the hull's computer has the player in each of 120 ticks;
/// (2) each picture has the player and the ship. In the ship's axes the player's eye never goes back by more than 1 mm, goes
/// ahead by no more than its speed and 1 cm, and does not leave the ship again (1 mm);
/// (3) the ship obeys the stick: it flies at 1 m/s at most 40 ticks behind the take-over.
///
/// PREDICTED on the text before rule 4 had its walls: through the roof and through the floor (1) and (2) FAIL: the eye is up to
/// 3 m past the far side, and the hull asks System 7 to take the player. Through a side and through the stern: PASSES.
/// RUN: ALL FOUR FAILED. Through the roof and the floor the player never got aboard and flew 353 m past the ship; through a
/// side the ship gave them back at once; through the stern the eye went 4.4 cm ahead in one picture, because the ship
/// started before its pilot stood in it. PREDICTED now: PASSES. RUN: so.
///
/// **Example.** A player jumps out of a station, dives down on their ship and flies off with it. Before, they flew right
/// through the ship, and it coasted away.
fn m35_a_player_dives_into_their_own_ship(label: &str, turned: DQuat) {
    let fabric = FaultFabric::with_lane_order(0x0051_9835, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) = boot_hull_cell(&fabric, &stick, M35_SHELL_M, true);
    arm_the_cluster_s_beat(&mut topo);
    let door = ContainmentBand::for_containment_velocity_safe(0.5, 1.0, 0.0, 1.0, 0.0);
    let bound = Boundary::Aabb { half: M35_HALF_M };
    let ship = RealmRegion {
        shape: bound,
        look: Some(bound),
        band: door.expect("a door's band"),
        ..live_region(
            hull_realm(),
            Some(SYSTEM),
            BERTH_M,
            HULL_SHELL_M,
            Tier::Fine,
        )
    };
    let root = live_region(galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy);
    let round = |parent| live_region(SYSTEM, parent, DVec3::ZERO, M35_SHELL_M, Tier::Galaxy);
    for (node, own, regions) in [
        (SHARD, SYSTEM, vec![root, round(Some(galaxy())), ship]),
        (HULL_NODE, hull_realm(), vec![round(None), ship]),
    ] {
        *world_of(&mut topo, node).resource_mut::<vd_sim::stub::RealmRegions>() =
            vd_sim::stub::RealmRegions::new(regions).with_own_realm(own);
    }
    let mut body = hull_body();
    body.bound = bound;
    body.look = bound;
    body.facts.max_push_micro_mps2 = M35_ENGINE;
    world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    let stands = vd_sim::stub::authored::AuthoredMotion::new(
        LatticePos::from_metres(BERTH_M, Tier::Fine),
        DVec3::ZERO,
        turned,
        DVec3::ZERO,
        Tier::Fine,
    );
    let at = head_book(&mut topo, SHARD, SYSTEM)
        .expect("System 7 places the hull")
        .at();
    world_of(&mut topo, SHARD)
        .resource_mut::<vd_sim::stub::authored::MovingChildren>()
        .adopt(hull_realm(), stands, at);
    with_player(&mut topo, SHARD, subject, |dot| {
        let walker = dot.walker.as_mut().expect("the player holds its state");
        walker.suit = Some(Suit::worn(EVA_SUIT));
    });
    let _ = both_until(&mut topo, 6 * M18_BEAT_TICKS, |_| false);
    let begun = |topo: &mut Topology| -> u64 {
        let runtime = world_of(topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        runtime.crossings_started() + runtime.exterior_crossings_started()
    };
    let speed_mps = |topo: &mut Topology| {
        let hulls = world_of(topo, SHARD).resource::<vd_sim::stub::authored::MovingChildren>();
        hulls
            .motion_of(hull_realm())
            .map_or(0.0, |ship| ship.vel_mps().length())
    };
    let client = vd_tests::rigs::CLIENT;
    let before = begun(&mut topo);
    let mut drew = Vec::new();
    stick.set(1);
    let took = both_until(&mut topo, 400, |t| {
        drew.extend(drew_now(t, client));
        crossed_to(t, HULL_NODE, subject)
    });
    let (mut lost, mut answers) = (Vec::new(), None);
    for k in 0..M35_ABOARD_TICKS {
        step_both(&mut topo);
        drew.extend(drew_now(&mut topo, client));
        lost.extend((!crossed_to(&mut topo, HULL_NODE, subject)).then_some(k));
        answers = answers.or((speed_mps(&mut topo) >= 1.0).then_some(k));
    }
    // Where the player's eye is in the ship's axes, in each picture: the moment and the place.
    let centre = Lies {
        at: DVec3::ZERO,
        facing: DQuat::IDENTITY,
    };
    let seen = drew.iter().map(|drawn| {
        let lies = |who: Option<RealmId>| {
            let place = drawn.places.get(&who).map(|(lies, _)| *lies);
            place.or_else(|| (who == Some(drawn.origin)).then_some(centre))
        };
        let (eye, ship) = lies(None).zip(lies(Some(hull_realm())))?;
        Some((drawn.at, ship.facing.inverse() * (eye.at - ship.at)))
    });
    let seen: Vec<Option<(f64, DVec3)>> = seen.collect();
    let blind = seen.iter().filter(|place| place.is_none()).count();
    let places: Vec<(f64, DVec3)> = seen.into_iter().flatten().collect();
    let along = turned.inverse() * DVec3::NEG_Z;
    let (mut back, mut ahead, mut past) = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0));
    let mut was_in = false;
    for pair in places.windows(2) {
        let [(from_at, from), (at, to)] = [pair[0], pair[1]];
        let went = (to - from).dot(along);
        let most = EVA_SUIT.cruise_mps * (at - from_at) * TICK_S;
        let out = bound.signed_distance(to);
        was_in |= out < -0.1;
        for (worst, off) in [
            (&mut back, -went),
            (&mut ahead, went - most),
            (&mut past, if was_in { out } else { 0.0 }),
        ] {
            if off > worst.0 {
                *worst = (off, at);
            }
        }
    }
    println!(
        "[M35] reading, {label}: aboard after {took:?} ticks, {} hand-overs begun, lost in {lost:?}; {} pictures, {blind} \
         with no player or no ship; the eye went back {back:?}, ahead {ahead:?}, out {past:?} (metres, the moment); it ends \
         at {:?}; the ship flies {answers:?} ticks behind the take-over",
        begun(&mut topo) - before,
        places.len(),
        places.last(),
    );
    assert_eq!(
        (took.is_some(), begun(&mut topo) - before, lost),
        (true, 1, vec![]),
        "[M35, {label}] (1) aboard, the hand-overs that began, and the ticks in which the ship did not have the player"
    );
    assert_eq!(
        (
            blind,
            was_in,
            back.0 <= 1.0e-3,
            ahead.0 <= 1.0e-2,
            past.0 <= 1.0e-3
        ),
        (0, true, true, true, true),
        "[M35, {label}] (2) the pictures: with no player or no ship, the eye in the ship, back, ahead and out again: \
         {back:?} {ahead:?} {past:?}"
    );
    assert!(
        answers.is_some_and(|ticks| ticks <= 40),
        "[M35, {label}] (3) the ship flies {answers:?} ticks behind the take-over"
    );
}

#[test]
fn m35_a_player_dives_into_their_own_ship_through_its_roof() {
    let turned = DQuat::from_rotation_x(std::f64::consts::FRAC_PI_2);
    m35_a_player_dives_into_their_own_ship("through the roof", turned);
}

#[test]
fn m35_a_player_dives_into_their_own_ship_through_its_floor() {
    let turned = DQuat::from_rotation_x(-std::f64::consts::FRAC_PI_2);
    m35_a_player_dives_into_their_own_ship("through the floor", turned);
}

#[test]
fn m35_a_player_dives_into_their_own_ship_through_a_side() {
    let turned = DQuat::from_rotation_y(-std::f64::consts::FRAC_PI_2);
    m35_a_player_dives_into_their_own_ship("through a side", turned);
}

#[test]
fn m35_a_player_dives_into_their_own_ship_through_its_stern() {
    m35_a_player_dives_into_their_own_ship("through the stern", DQuat::IDENTITY);
}

// ── ★ G-NEW-SHARD (ADDED after a review of F4; ruling PH50; the step 1 plan's §3.80) ──────────────────────────────────
//
// In the cells above the home shard lives on, and the gateway still holds its picture. Here BOTH shards die at the commit,
// and the home realm lives again on a new process that holds nothing of the player. So the body lands with no client, the
// input slot joins it, and the new shard's own word opens the picture. Three ways ([`LivesAgain`]), on two pairs of realms.
//
// WHAT EACH WAY MUST READ (written before the first run; predicted: PASS on F4's code):
// - the directory names the new process at fence 3, one body of the player stands there, and never two live shards simulate it;
// - the slots that joined a landed body: 1 where the landing comes first, 0 where the slot comes first;
// - one open picture: on another computer it is the new shard's, with another subscription than at the start; on the same
//   computer it is the one of the start;
// - a frame of it comes at each tick, the client draws the player in its home realm, and the chain of realms is the one
//   before the player left;
// - the stick answers as it did before the player left, and the hand-over ends.
//
// ★ CORRECTED after the first run: the two cells on the same computer FAILED. The new process counts its frames from 0, and
// the client dropped each of them, because it had drawn frame 254 of the old process. Its picture stood still for 253 ticks
// after the end of the hand-over. The fault is older than F4; the order of a subscription's frames cured it
// (`vd_wire::channels::FrameOrder`). ★ ADDED with that cure, for each way:
// - the client draws the player at home 3 ticks after the hand-over's end, as old as a picture always is; it refuses no frame.
//
// THE CONTROLS (predicted): with the join off, the two ways with the landing first FAIL (two bodies, and the stick reaches
// the empty one). With the slot's word off, the way on another computer with the landing first FAILS (no picture opens, and
// the hand-over stays). With the landing's word off, the way with the slot first FAILS in the same form. ★ RUN: each control
// fails the predicted cells on both pairs of realms, and no other cell.

/// How the home realm lives again after its shard died.
#[derive(Clone, Copy, Debug, PartialEq)]
enum LivesAgain {
    /// On another computer, 60 ticks (3 s) after the death: the re-home lands first, and then the slot comes.
    AnotherComputer,
    /// On another computer, 5 ticks after the death. The orchestrator's messages to the new shard wait on their link until
    /// the player's slot is there, so the slot comes first.
    AnotherComputerSlotFirst,
    /// On the same computer, 60 ticks after the death: a new process with the number of the old one.
    SameComputer,
}

impl Leaver {
    /// ★ THE HOME REALM LIVES AGAIN on a new process with the number `new`. The process gets what its boot gives it: the
    /// realm's config, the shard's kind and the realm's forest. It gets nothing else of the dead one.
    ///
    /// On another computer the dead shard's leases are freed first, as the lifecycle manager does for a shard that does not
    /// run any more (`RlmReconcilerRes::reap_retired_heads`; that manager is inert in these rigs). Then the new shard asks
    /// the directory for its realm by its own message.
    fn home_lives_again(&mut self, new: NodeId) {
        let old = self.home.node;
        let boot = boot_of(&mut self.topo, old);
        if new != old {
            frees_the_realms_of(&mut self.topo, old);
        }
        starts_with(&mut self.topo, &self.fabric, new, boot);
        self.home.node = new;
        if !self.shards.contains(&new) {
            self.shards.push(new);
        }
    }

    /// The thing as the client draws it now.
    fn drawn(&mut self) -> Option<StampedPose> {
        let thing = self.thing;
        with_client(&mut self.topo, |client| {
            client.view.poses.get(&thing).copied()
        })
    }

    /// How old the drawn thing is against the clock of `node`, in ticks.
    fn drawn_age(&mut self, node: NodeId) -> Option<u64> {
        let now = now_on(&mut self.topo, node);
        self.drawn()
            .map(|pose| now.0.saturating_sub(pose.universe_tick.0))
    }

    /// The bodies of the thing on `node`, of every authority.
    fn bodies_on(&mut self, node: NodeId) -> usize {
        world_of(&mut self.topo, node)
            .resource::<vd_sim::stub::Dots>()
            .0
            .values()
            .filter(|dot| dot.entity == self.thing)
            .count()
    }

    /// Hold the orchestrator's messages to `new` from the grant of its realm until the player's slot is there: the records of
    /// the player there then (`Some(None)`: a slot with no thing in it).
    fn slot_before_the_landing(&mut self, new: NodeId) -> Option<Option<Vec<u8>>> {
        let granted = self.until(40, |run| {
            world_of(&mut run.topo, new)
                .resource::<vd_sim::stub::RealmAuthority>()
                .0
                .is_some()
        });
        assert!(
            granted.is_some(),
            "the fixture: the new shard holds its realm"
        );
        hold_link(&self.fabric, ORCH, new, true);
        let thing = self.thing;
        let _ = self.until(200, |run| held(&mut run.topo, new, thing).is_some());
        let there = held(&mut self.topo, new, thing).map(|h| h.records);
        hold_link(&self.fabric, ORCH, new, false);
        there
    }
}

/// ★ G-NEW-SHARD for the player that `boot` sends out of its home realm: the claims above. One function for each way and each
/// pair of realms.
///
/// Example: a player flies out of System 7 into the galaxy. One computer runs both shards, and it stops. Three seconds later
/// System 7 runs on another computer. The player is back at the edge of System 7, sees it, and its stick works.
fn a_player_comes_home_to_a_new_shard(label: &str, boot: fn() -> Leaver, lives: LivesAgain) {
    let mut run = boot();
    let (old, far) = (run.home.node, run.far.node);
    let (first_pictures, first_chain) = pictures_and_chain(&mut run.topo);
    let (out, stick_before) = run.stick_at_home();
    let age_before = run.drawn_age(old);
    let (committed, _) = run.fly_to_the_commit();
    run.fabric.kill(far);
    run.fabric.kill(old);
    let (new, no_shard_ticks) = match lives {
        LivesAgain::AnotherComputer => (SPARE, 60),
        LivesAgain::AnotherComputerSlotFirst => (SPARE, 5),
        LivesAgain::SameComputer => (old, 60),
    };
    let _ = run.until(no_shard_ticks, |_| false);
    run.home_lives_again(new);
    let slot_first = lives == LivesAgain::AnotherComputerSlotFirst;
    let there = slot_first.then(|| run.slot_before_the_landing(new));
    let (back, ended) = run.home_again();
    let ended_at = now_on(&mut run.topo, new);
    let seen = run.until(400, |run| {
        run.drawn()
            .is_some_and(|pose| pose.universe_tick >= ended_at)
    });
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let newest = |run: &mut Leaver| -> Vec<Option<u64>> {
        pictures
            .iter()
            .map(|(_, sub)| newest_frame_on(&mut run.topo, *sub))
            .collect()
    };
    let frames_then = newest(&mut run);
    let refused_then = frames_refused(&mut run.topo);
    let _ = run.until(10, |_| false);
    let frames_later = newest(&mut run);
    let refused_later = frames_refused(&mut run.topo);
    let refused = (
        refused_later.0 - refused_then.0,
        refused_later.1 - refused_then.1,
    );
    let drawn = run.drawn();
    let age = run.drawn_age(new);
    let head =
        head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence));
    let bodies = run.bodies_on(new);
    let joined = stats(&mut run.topo, new).input_slots_joined;
    let gateway = gateway_stats(&mut run.topo);
    let stick_after = run.stick_answers(new, out);
    println!(
        "[{label}] reading: {lives:?}; the pictures at the start {first_pictures:?}; out after {committed:?} ticks; the \
         player there before the landing {:?}; back {back:?} ticks after the new shard's start, the hand-over at its end \
         after {ended:?}; the client draws it there {seen:?} ticks after that end; the head {head:?}; bodies there {bodies}, \
         slots joined {joined}, at most {} live shards simulated the player; the pictures {pictures:?}, the chain {chain:?}; \
         the newest frames {frames_then:?} and 10 ticks later {frames_later:?}, frames refused in them by the client and by \
         the gateway {refused:?}; the client draws the player in {:?}, {age:?} ticks old, and {age_before:?} before it left; \
         heads that moved the session {}, that moved nothing {}, words refused {}; the stick before {stick_before:?} and \
         after {stick_after:?}; the sagas {:?}",
        there
            .as_ref()
            .map(|there| there.as_ref().map(|records| records.is_some())),
        run.most,
        drawn.map(|pose| pose.frame),
        gateway.player_heads_applied,
        gateway.player_heads_idle,
        gateway.former_holder_words_refused,
        saga_states(&mut run.topo),
    );
    assert!(
        committed.is_some() & (there.is_none() | (there == Some(Some(None)))),
        "[{label}] the fixture: the player leaves; where the slot comes first, it holds no thing when the orchestrator's \
         messages go on: {there:?}",
    );
    assert_eq!(
        (head, bodies, joined),
        (Some((new, Fence(3))), 1, u64::from(!slot_first)),
        "[{label}] the directory names the new shard, one body stands there, and the slots that joined a landed body",
    );
    assert!(
        back.is_some() & (run.most <= 1),
        "[{label}] the player is back, and at most one live shard simulated it at a tick: {back:?}, {}",
        run.most,
    );
    let shards: Vec<NodeId> = pictures.iter().map(|(shard, _)| *shard).collect();
    assert_eq!(
        (shards, pictures == first_pictures),
        (vec![new], new == old),
        "[{label}] one open picture, the new shard's; on the same computer it is the one of the start: {pictures:?}",
    );
    let grown: Vec<Option<u64>> = frames_then
        .iter()
        .map(|frame| frame.map(|frame| frame + 10))
        .collect();
    assert_eq!(
        (frames_later, frames_then.iter().all(Option::is_some)),
        (grown, true),
        "[{label}] a frame of the new shard comes at each tick",
    );
    assert_eq!(
        (drawn.map(|pose| pose.frame), chain),
        (Some(frame_of(run.home.realm)), first_chain),
        "[{label}] the client draws the player in its home realm, under the chain of realms from before",
    );
    assert_eq!(
        (seen, age, refused),
        (age_before, age_before, (0, 0)),
        "[{label}] the client draws the player at home as soon as a frame can come, as fresh as before it left, and no \
         frame is refused",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] the stick answers after the return as it did before the player left",
    );
    assert!(
        ended.is_some(),
        "[{label}] the hand-over ends: sagas {:?}",
        saga_states(&mut run.topo),
    );
}

/// The two pairs of realms of G-NEW-SHARD, with a spare computer.
fn a_player_leaves_system_7_with_a_spare() -> Leaver {
    a_player_leaves_system_7(0x0051_931E, &[SPARE])
}

/// See [`a_player_leaves_system_7_with_a_spare`].
fn a_player_leaves_planet_7_with_a_spare() -> Leaver {
    a_player_leaves_planet_7(0x0051_931F, &[SPARE])
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_star_system_on_another_computer() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, System 7 on another computer",
        a_player_leaves_system_7_with_a_spare,
        LivesAgain::AnotherComputer,
    );
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_star_system_where_the_slot_comes_first() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, System 7 on another computer, the slot first",
        a_player_leaves_system_7_with_a_spare,
        LivesAgain::AnotherComputerSlotFirst,
    );
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_star_system_on_the_same_computer() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, System 7 on the same computer",
        a_player_leaves,
        LivesAgain::SameComputer,
    );
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_planet_on_another_computer() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, the planet on another computer",
        a_player_leaves_planet_7_with_a_spare,
        LivesAgain::AnotherComputer,
    );
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_planet_where_the_slot_comes_first() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, the planet on another computer, the slot first",
        a_player_leaves_planet_7_with_a_spare,
        LivesAgain::AnotherComputerSlotFirst,
    );
}

#[test]
fn g_new_shard_a_player_comes_home_to_its_planet_on_the_same_computer() {
    a_player_comes_home_to_a_new_shard(
        "G-NEW-SHARD, the planet on the same computer",
        a_player_leaves_its_planet,
        LivesAgain::SameComputer,
    );
}

// ── ★ G-LOG-OUT-OUTAGE (F6-2; ruling PH56; the step 1 plan's §3.86 item 5) ───────────────────────────────────────────
//
// A player logs out while its hand-over is open. The gateway answers no command of a hand-over whose session it does not
// hold, so before F6-2 the hand-over waited without end, and a copy of the player could stay at a shard with no client.
// F6-2: at each deadline of a hand-over that names a session, the orchestrator reads the session's head; where it has none,
// the hand-over ends, the orchestrator revokes the player's record and sends the head with no record to each shard that
// the hand-over named, and each shard removes its granted copy.
//
// The cells (the track's decisions under PH30), each on two pairs of realms (System 7 into the galaxy, and a planet into
// System 7):
// (a) THE LOG-OUT IN THE OUTAGE: the far shard dies at the commit, and the player logs out 5 ticks later (D-PHYS-1 (rrrr),
//     RUN by F4 as a reading);
// (b) THE LOG-OUT AFTER THE RE-HOME: the far shard dies at the commit, and the player logs out when the re-home landed it
//     at home, while its hand-over waits for the picture there;
// (c) THE LOG-OUT AFTER THE COMMIT: every shard lives (D-23's WEDGE-1);
// (d) THE LOG-OUT BEFORE THE COMMIT: every shard lives, and the hand-over waits for the gateway (WEDGE-1's twin).
//
// Required in each cell: the cell's fixture at the log-out; within one deadline after the log-out (24 ticks after the
// commit, 40 before it: the deadline, the session's revoke and the heads on their links), no live shard holds a copy of
// the player, the directory holds no record of it, the gateway holds no session and no hand-over is open; 600 ticks later
// the same.

/// When the player logs out in a G-LOG-OUT-OUTAGE cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogOut {
    /// (a) The far shard dies at the commit, and the player logs out 5 ticks later.
    InTheOutage,
    /// (b) The far shard dies at the commit, and the player logs out 3 ticks after the re-home landed it at home. The home
    /// shard's link to the gateway is held from the death until 5 ticks after the log-out, so the picture there cannot end
    /// the hand-over first.
    AfterTheReHome,
    /// (c) Every shard lives, and the player logs out at the commit.
    AfterTheCommit,
    /// (d) Every shard lives, and the player logs out at the hand-over's start. The orchestrator's link to the gateway is
    /// held from then until 5 ticks after the log-out, so the hand-over waits for the gateway before its commit.
    BeforeTheCommit,
}

/// What a G-LOG-OUT-OUTAGE cell reads of the player after its log-out.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AfterLogOut {
    /// Each live shard that holds a copy of the player, with whether it simulates it.
    holders: Vec<(NodeId, bool)>,
    /// The fence of the directory's record of the player, where it has one.
    record: Option<Fence>,
    /// The sessions at the gateway.
    sessions: usize,
    /// The states of the open hand-overs.
    open: Vec<String>,
}

impl AfterLogOut {
    /// The end of a log-out: nothing of the player is left.
    fn gone() -> AfterLogOut {
        AfterLogOut {
            holders: vec![],
            record: None,
            sessions: 0,
            open: vec![],
        }
    }
}

impl Leaver {
    /// What is left of the player now.
    fn after_log_out(&mut self) -> AfterLogOut {
        let holders = self
            .live_shards()
            .into_iter()
            .filter_map(|node| held(&mut self.topo, node, self.thing).map(|h| (node, h.simulates)))
            .collect();
        AfterLogOut {
            holders,
            record: head_of(&mut self.topo, self.key).map(|record| record.fence),
            sessions: world_of(&mut self.topo, GATEWAY)
                .resource::<GatewaySessions>()
                .len(),
            open: saga_states(&mut self.topo),
        }
    }

    /// Whether nothing of the player is left.
    fn is_gone(&mut self) -> bool {
        self.after_log_out() == AfterLogOut::gone()
    }
}

/// Whether a hand-over's state is before its commit.
fn before_the_commit(state: &str) -> bool {
    ["Preparing", "Cutting", "Freezing"]
        .iter()
        .any(|phase| state.starts_with(phase))
}

/// Whether a hand-over's state is after its commit and before its end.
fn after_the_commit(state: &str) -> bool {
    ["Swapping", "Demoting", "Promoting", "Releasing"]
        .iter()
        .any(|phase| state.starts_with(phase))
}

/// ★ G-LOG-OUT-OUTAGE for the player that `boot` sends out of its home realm, logged out at `when`.
fn a_log_out(label: &str, boot: fn() -> Leaver, when: LogOut) {
    let mut run = boot();
    let home = run.home.node;
    let far = run.far.node;
    // The way to the log-out, and the link that the cell holds until 5 ticks after it.
    let (reached, held_link) = match when {
        LogOut::InTheOutage => {
            let (committed, _) = run.fly_to_the_commit();
            run.fabric.kill(far);
            let _ = run.until(5, |_| false);
            (committed, None)
        }
        LogOut::AfterTheReHome => {
            let (committed, _) = run.fly_to_the_commit();
            run.fabric.kill(far);
            hold_link(&run.fabric, home, GATEWAY, true);
            let back = run.until(1_500, |run| run.is_at(home));
            let _ = run.until(3, |_| false);
            (committed.and(back), Some((home, GATEWAY)))
        }
        LogOut::AfterTheCommit => {
            let (committed, _) = run.fly_to_the_commit();
            (committed, None)
        }
        LogOut::BeforeTheCommit => {
            let started = run.until(1_200, |run| live_sagas(&mut run.topo) > 0);
            hold_link(&run.fabric, ORCH, GATEWAY, true);
            (started, Some((ORCH, GATEWAY)))
        }
    };
    let open_then = saga_states(&mut run.topo);
    let record_then = head_of(&mut run.topo, run.key);
    with_client(&mut run.topo, ScriptedClient::send_bye);
    let early = run.until(5, |run| run.is_gone());
    if let Some((from, to)) = held_link {
        hold_link(&run.fabric, from, to, false);
    }
    let bound = if when == LogOut::BeforeTheCommit {
        40
    } else {
        24
    };
    let gone = early.or_else(|| run.until(bound - 5, |run| run.is_gone()).map(|n| n + 5));
    let at_the_bound = run.after_log_out();
    let _ = run.until(600, |_| false);
    let later = run.after_log_out();
    println!(
        "[{label}] reading: the way to the log-out {reached:?} ticks; at the log-out the hand-overs {open_then:?} and the \
         record {record_then:?}; nothing left after {gone:?} ticks (the bound {bound}); then {at_the_bound:?}; 600 ticks \
         later {later:?}; at most {} live shards simulated the player at one tick",
        run.most,
    );
    assert!(
        reached.is_some(),
        "[{label}] the fixture: the way to the log-out"
    );
    let fixture = match when {
        LogOut::InTheOutage | LogOut::AfterTheCommit => {
            (open_then.len() == 1) & open_then.iter().all(|state| after_the_commit(state))
        }
        LogOut::AfterTheReHome => {
            let named = record_then.map(|record| record.authority.node());
            (open_then.len() == 1)
                & open_then.iter().all(|state| {
                    state.starts_with("Promoting") & state.contains("rehome_target: Some")
                })
                & (named == Some(home))
        }
        LogOut::BeforeTheCommit => {
            let locked = record_then.is_some_and(|record| record.in_transfer.is_some());
            (open_then.len() == 1) & open_then.iter().all(|state| before_the_commit(state)) & locked
        }
    };
    assert!(
        fixture,
        "[{label}] the fixture: at the log-out one hand-over is open in its cell's phase: {open_then:?}, the record \
         {record_then:?}",
    );
    assert!(
        gone.is_some(),
        "[{label}] nothing of the player is left within {bound} ticks of its log-out: {at_the_bound:?}",
    );
    assert_eq!(
        later,
        AfterLogOut::gone(),
        "[{label}] nothing of the player is left 600 ticks later",
    );
}

/// ★ G-LOG-OUT-OUTAGE (a), System 7 into the galaxy. ★ CHANGED by F6-2 (ruling PH56; the step 1 plan's §3.86 item 5): THE
/// READING BECOMES A REQUIREMENT. It was `the_log_out_in_the_outage_leaves_the_hand_over_open_and_the_body_in_its_star_system`
/// (ADDED by ruling PH50, F4; the step 1 plan's §3.77 items 9 and 10), a reading that stated a defect older than F4 (D-23's
/// form after the commit, and D-34): 600 ticks after the log-out, System 7 held the player's body with no client, the
/// gateway 0 sessions, and 1 hand-over stayed open.
///
/// Example: a player flies into the galaxy, and the galaxy's shard dies. The player sees a frozen picture and logs out.
/// Before F6-2 the re-home still brought its body home, where it stayed with no client, and the hand-over waited without
/// end for a picture that nobody looks at. With F6-2 the hand-over ends at its next deadline, and nothing is left.
#[test]
fn g_log_out_outage_a_the_log_out_in_the_outage_leaves_nothing_of_a_player_from_system_7() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (a), System 7",
        a_player_leaves,
        LogOut::InTheOutage,
    );
}

/// ★ G-LOG-OUT-OUTAGE (a) on the second pair of realms: a planet into System 7.
#[test]
fn g_log_out_outage_a_the_log_out_in_the_outage_leaves_nothing_of_a_player_from_its_planet() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (a), the planet",
        a_player_leaves_its_planet,
        LogOut::InTheOutage,
    );
}

/// ★ G-LOG-OUT-OUTAGE (b), System 7 into the galaxy: the log-out after the re-home landed the player at home.
#[test]
fn g_log_out_outage_b_the_log_out_after_the_re_home_leaves_nothing_of_a_player_from_system_7() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (b), System 7",
        a_player_leaves,
        LogOut::AfterTheReHome,
    );
}

/// ★ G-LOG-OUT-OUTAGE (b) on the second pair of realms.
#[test]
fn g_log_out_outage_b_the_log_out_after_the_re_home_leaves_nothing_of_a_player_from_its_planet() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (b), the planet",
        a_player_leaves_its_planet,
        LogOut::AfterTheReHome,
    );
}

/// ★ G-LOG-OUT-OUTAGE (c), System 7 into the galaxy: the log-out at the commit, with every shard alive (D-23's WEDGE-1).
#[test]
fn g_log_out_outage_c_the_log_out_after_the_commit_leaves_nothing_of_a_player_from_system_7() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (c), System 7",
        a_player_leaves,
        LogOut::AfterTheCommit,
    );
}

/// ★ G-LOG-OUT-OUTAGE (c) on the second pair of realms.
#[test]
fn g_log_out_outage_c_the_log_out_after_the_commit_leaves_nothing_of_a_player_from_its_planet() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (c), the planet",
        a_player_leaves_its_planet,
        LogOut::AfterTheCommit,
    );
}

/// ★ G-LOG-OUT-OUTAGE (d), System 7 into the galaxy: the log-out before the commit, with every shard alive (WEDGE-1's twin).
#[test]
fn g_log_out_outage_d_the_log_out_before_the_commit_leaves_nothing_of_a_player_from_system_7() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (d), System 7",
        a_player_leaves,
        LogOut::BeforeTheCommit,
    );
}

/// ★ G-LOG-OUT-OUTAGE (d) on the second pair of realms.
#[test]
fn g_log_out_outage_d_the_log_out_before_the_commit_leaves_nothing_of_a_player_from_its_planet() {
    a_log_out(
        "G-LOG-OUT-OUTAGE (d), the planet",
        a_player_leaves_its_planet,
        LogOut::BeforeTheCommit,
    );
}

// ── ★ G-TRUE-REQUEST (ADDED by ruling PH50, F4, after a trace of G-FORMER-HOLDER; the step 1 plan's §3.79) ────────────
//
// A shard says a crossing request again while nobody answers it. A thing that a re-home brought back asks for the dead
// galaxy; then it comes back inside its realm; then the galaxy's shard lives again. The old request is not true any more:
// (a) the fixture: after its return the thing asked for the realm whose shard is dead, and it is inside its own realm's edge
//     when that shard lives again;
// (b) no hand-over opens in all the lives of a request;
// (c) the directory names the home shard at the same fence at each tick, and a player's stick answers at once;
// (d) the thing flies out again, and then it crosses: the request that is true goes.
//
// ★ CORRECTED after the first run on the cure: the fixture first asked that the old request still stands in (a). The cure
// takes a hull's request back while the hull still flies in, because its scan measures the place that the hull reaches in the
// request's life (the early start). So a hull has two cells: the dead shard lives again when that measured place is inside,
// and when the hull itself is inside.

/// The release edge of the rigs' realms stands 2 m outside their shells ([`walk_band`]): a thing is back in its realm when
/// it is inside that edge.
const RELEASE_M: f64 = 2.0;

impl Leaver {
    /// The thing's way out from its home realm's centre and its speed along it, in metres and metres a second, as the home
    /// shard holds them; `None` while that shard does not hold it.
    fn on_the_way_out(&mut self) -> Option<(f64, f64)> {
        if matches!(self.key, DirectoryKey::Ship(_)) {
            return hull_on_the_way_out(&mut self.topo);
        }
        let pose = held(&mut self.topo, self.home.node, self.thing)
            .filter(|h| h.simulates)?
            .pose;
        let place = pose.pos.delta_m(LatticePos::ORIGIN, pose.frame.tier());
        Some((place.length(), pose.vel.dot(place.normalize_or_zero())))
    }

    /// Set the stick that `pilot` gives for the thing's way out and its speed along it.
    fn steer(&mut self, pilot: fn(f64, f64) -> i32) {
        if let Some((out_m, out_mps)) = self.on_the_way_out() {
            self.stick.set(pilot(out_m, out_mps));
        }
    }

    /// The crossing request that stands at the home shard for the thing: the realm that it names, and its re-drives so far.
    fn request_in_flight(&mut self) -> Option<(RealmId, u32)> {
        let state = *world_of(&mut self.topo, self.home.node)
            .resource::<vd_sim::stub::CrossingProgress>()
            .0
            .get(&self.thing)?;
        state
            .latched_crossing
            .map(|request| (request.to_realm, state.redrives_spent))
    }

    /// Whether the thing is back inside the edge of its realm's shell of `shell_m`, by the place that its shard's scan
    /// measures: a player's own place, and for a hull the place that it reaches in a request's life (the early start). With
    /// `itself` the thing's own place is inside too.
    fn is_back_inside(&mut self, shell_m: f64, itself: bool) -> bool {
        let lead_s = match self.key {
            DirectoryKey::Ship(_) => f64::from(armed_request_ttl_ticks()) * TICK_S,
            _ => 0.0,
        };
        let edge_m = shell_m + RELEASE_M;
        self.on_the_way_out().is_some_and(|(out_m, out_mps)| {
            ((out_m + out_mps * lead_s).abs() < edge_m) & (!itself | (out_m.abs() < edge_m))
        })
    }
}

/// A player's stick back into its realm: inward until the player is inside the 20 m shell, then let go.
fn fly_back_inside(out_m: f64, _out_mps: f64) -> i32 {
    if out_m > 20.0 { -1 } else { 0 }
}

/// ★ G-TRUE-REQUEST for the thing that `boot` sends out of its home realm, a shell of `shell_m`: the claims (a) to (d)
/// above. `pilot` brings it back inside and keeps it there; the dead shard lives again when the thing is back inside by the
/// place that the scan measures, or with `itself` when its own place is inside too. One function for all things.
///
/// Example: the galaxy's shard dies when a player flies into it, and the player is back at the edge of System 7. The player
/// turns round, flies 3 m into System 7 and stands there. Two seconds later the galaxy's shard lives again. Nothing happens
/// to the player: its stick works at each moment.
///
/// Predicted on today's code: FAILED at (b) for each thing, because the home shard says the old request again within 57
/// ticks after the galaxy lives. A player: the hand-over is open for about 32 ticks and ends by the abort; the player stays
/// at fence 3, and its stick answers after about 25 to 35 ticks in place of 3. A hull: the directory names the galaxy at
/// fence 4 while the hull is inside System 7, because a hull's flush does not read whether the hull left; then the galaxy
/// gives it back at fence 5.
fn a_thing_back_inside_stays(
    label: &str,
    boot: fn() -> Leaver,
    shell_m: f64,
    itself: bool,
    pilot: fn(f64, f64) -> i32,
) {
    let mut run = boot();
    let (home, far) = (run.home.node, run.far.node);
    let is_player = matches!(run.key, DirectoryKey::Entity(_));
    let way = run.out_and_re_homed();
    let mut asked = run.request_in_flight().map(|(realm, _)| realm);
    let mut turned = None;
    for n in 1..=600 {
        run.steer(pilot);
        let _ = run.until(1, |_| false);
        asked = asked.or(run.request_in_flight().map(|(realm, _)| realm));
        if run.is_back_inside(shell_m, itself) {
            turned = Some(n);
            break;
        }
    }
    let (request, place) = (run.request_in_flight(), run.on_the_way_out());
    let at_home = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
    // The shard that comes back keeps its own world, as a shard that was cut off does.
    drop(run.fabric.reregister(far));
    let lives = armed_request_ttl_ticks() * (armed_crossing_redrive_budget() + 1);
    let mut heads = vec![at_home];
    let mut opened: Option<(u32, u32)> = None;
    let mut states: Vec<String> = Vec::new();
    // The player's stick from rest: the tick when it is pushed inward, and the ticks until the player flies at the cruise.
    // It is pushed when a hand-over holds the player, or 40 ticks before the end.
    let (mut pushed, mut answered): (Option<u32>, Option<u32>) = (None, None);
    for n in 1..=lives {
        match (pushed, answered) {
            (Some(_), None) => run.stick.set(-1),
            _ => run.steer(pilot),
        }
        let _ = run.until(1, |_| false);
        let now = saga_states(&mut run.topo);
        if !now.is_empty() {
            let (first, count) = opened.unwrap_or((n, 0));
            opened = Some((first, count + 1));
            let names = now.iter().map(|state| {
                state
                    .split([' ', '{'])
                    .next()
                    .unwrap_or_default()
                    .to_owned()
            });
            states.extend(names);
            states.dedup();
        }
        let head = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
        if heads.last() != Some(&head) {
            heads.push(head);
        }
        let flies = run.velocity_on(home).map(DVec3::length) == Some(CRUISE_MPS);
        answered = answered.or(pushed.filter(|_| flies).map(|from| n - from));
        let held = now.iter().any(|state| state.starts_with("Freezing"));
        pushed = pushed.or((is_player & (held | (n + 40 == lives))).then_some(n));
    }
    let stays = run.is_settled_at(home);
    run.stick.set(1);
    let again = run.until(1_200, |run| run.is_settled_at(far));
    let then = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
    println!(
        "[{label}] reading: {way:?}; back inside the edge after {turned:?} ticks at {place:?} (m, m/s outward), the request \
         that stands then {request:?}; in {lives} ticks after the dead shard lives again: a hand-over opened (at the tick, \
         for how many) {opened:?} with the states {states:?}, the heads {heads:?}; the stick pushed inward from rest at \
         {pushed:?}, the ticks to the cruise {answered:?}; settled at home {stays}; then out again after {again:?} ticks \
         at {then:?}",
    );
    assert!(
        way.ended.is_some() & turned.is_some(),
        "[{label}] (a) the fixture: the re-home brings the thing back, and it comes back inside: {way:?}, {turned:?}",
    );
    assert_eq!(
        asked,
        Some(run.far.realm),
        "[{label}] (a) the fixture: after its return the thing asked for the realm whose shard is dead",
    );
    assert_eq!(
        opened, None,
        "[{label}] (b) the old request opens no hand-over: {states:?}",
    );
    assert_eq!(
        (heads, stays),
        (vec![Some((home, Fence(3)))], true),
        "[{label}] (c) the thing stays at its home shard, at the fence of its return",
    );
    assert_eq!(
        answered,
        is_player.then_some(3),
        "[{label}] (c) the player's stick answers after 3 ticks, as before it left",
    );
    assert_eq!(
        (again.is_some(), then),
        (true, Some((far, Fence(4)))),
        "[{label}] (d) the thing flies out again and crosses: {again:?}",
    );
}

#[test]
fn g_true_request_a_player_back_in_its_star_system_stays_there() {
    a_thing_back_inside_stays(
        "G-TRUE-REQUEST, System 7",
        a_player_leaves,
        20.0,
        true,
        fly_back_inside,
    );
}

#[test]
fn g_true_request_a_player_back_on_its_planet_stays_there() {
    a_thing_back_inside_stays(
        "G-TRUE-REQUEST, the planet",
        a_player_leaves_its_planet,
        PLANET_SHELL_M,
        true,
        fly_back_inside,
    );
}

#[test]
fn g_true_request_a_hull_that_flies_back_in_stays_in_its_star_system() {
    a_thing_back_inside_stays(
        "G-TRUE-REQUEST, a hull on its way in",
        a_hull_leaves,
        60.0,
        false,
        fly_to_the_centre,
    );
}

#[test]
fn g_true_request_a_hull_back_in_its_star_system_stays_there() {
    a_thing_back_inside_stays(
        "G-TRUE-REQUEST, a hull inside",
        a_hull_leaves,
        60.0,
        true,
        fly_to_the_centre,
    );
}

/// ★ THE QUICK TURN (ADDED by ruling PH50, F4; a reading of a limit that G-TRUE-REQUEST does not cure; the step 1 plan's
/// §3.79): every shard lives, and the thing that `boot` sends out turns back in the tick after its shard asked for the
/// crossing. `pilot` flies it back. The reading: the hand-overs, the directory's heads, and for a player the ticks that its
/// stick stays dead.
///
/// Example: a player crosses the edge of System 7 by 5 cm and turns round at once. The galaxy's hand-over is on its way, so
/// the gateway holds the stick until the hand-over ends by its abort.
///
/// Predicted. A player: one hand-over opens within 2 ticks, is open for about 30 ticks (the freeze waits 24) and ends by
/// its abort; the head stays; the stick that is let go in the freeze stops the player after about 25 to 30 ticks. A hull: it
/// goes to the galaxy and comes back, two hand-overs, because a hull's hand-over starts early and does not ask again.
///
/// ★ F6-3 (rulings PH55 and PH57; the step 1 plan's §3.86 item 6; written before its run): the source answers a flush whose
/// crossing is not true any more at once, and the orchestrator aborts the hand-over. Predicted: a player's hand-over is open
/// for 12 ticks or fewer (before: 32, RUN), and the stick that is let go at the freeze stops the player within 8 ticks
/// (before: 28, RUN). A hull: two hand-overs, as before — its led point (the place plus the velocity over the request's
/// life of 57 ticks) is still out at the flush, 2 to 4 ticks after the request, by the early start's law (registered).
fn a_quick_turn(label: &str, boot: fn() -> Leaver, pilot: fn(f64, f64) -> i32) -> QuickTurn {
    let mut run = boot();
    let home = run.home.node;
    let is_player = matches!(run.key, DirectoryKey::Entity(_));
    let asked = run.until(1_200, |run| run.request_in_flight().is_some());
    let place = run.on_the_way_out();
    let mut heads = vec![head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence))];
    let mut open_at: Vec<u32> = Vec::new();
    let (mut let_go, mut stopped): (Option<u32>, Option<u32>) = (None, None);
    for n in 1..=400 {
        match (is_player, let_go) {
            (true, None) => run.stick.set(-1),
            (true, Some(_)) => run.stick.set(0),
            (false, _) => run.steer(pilot),
        }
        let _ = run.until(1, |_| false);
        let now = saga_states(&mut run.topo);
        open_at.extend((!now.is_empty()).then_some(n));
        let head = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
        if heads.last() != Some(&head) {
            heads.push(head);
        }
        let stands = run.velocity_on(home).map(DVec3::length) == Some(0.0);
        stopped = stopped.or(let_go.filter(|_| stands).map(|from| n - from));
        let frozen = now.iter().any(|state| state.starts_with("Freezing"));
        let_go = let_go.or((is_player & frozen).then_some(n));
    }
    let settled = run.is_settled_at(home);
    println!(
        "[{label}] reading: asked after {asked:?} ticks at {place:?} (m, m/s outward); then a hand-over open at the ticks \
         {:?} to {:?}, {} ticks in all; the heads {heads:?}; the stick let go at {let_go:?} stops the player after \
         {stopped:?} ticks; settled at home {settled}",
        open_at.first(),
        open_at.last(),
        open_at.len(),
    );
    assert!(
        asked.is_some() & settled,
        "[{label}] the thing asks, and it is at home with no hand-over open in the end: {asked:?}, {settled}",
    );
    QuickTurn {
        holders: heads.iter().flatten().map(|(node, _)| *node).collect(),
        open: open_at.len(),
        stopped,
    }
}

/// What [`a_quick_turn`] read (★ F6-3: the cells read the hand-over's open ticks and the stick's stop too).
struct QuickTurn {
    /// The nodes that the directory named, in their order, each change once.
    holders: Vec<NodeId>,
    /// The ticks with a hand-over open.
    open: usize,
    /// For a player, the ticks from the stick that is let go at the freeze until the player stands.
    stopped: Option<u32>,
}

#[test]
fn the_quick_turn_of_a_player_ends_by_the_abort() {
    let turn = a_quick_turn("THE QUICK TURN, a player", a_player_leaves, fly_back_inside);
    assert_eq!(
        turn.holders,
        [SHARD],
        "the player never leaves its star system"
    );
    assert!(
        turn.open <= 12,
        "★ F6-3: the hand-over is open for 12 ticks or fewer: {}",
        turn.open
    );
    assert!(
        turn.stopped.is_some_and(|ticks| ticks <= 8),
        "★ F6-3: the stick that is let go at the freeze stops the player within 8 ticks: {:?}",
        turn.stopped
    );
}

#[test]
fn the_quick_turn_of_a_hull_crosses_and_comes_back() {
    let turn = a_quick_turn("THE QUICK TURN, a hull", a_hull_leaves, fly_to_the_centre);
    assert_eq!(
        turn.holders.len(),
        3,
        "the hull leaves and comes back: {:?}",
        turn.holders
    );
}

// ── ★ G-LATE-REQUEST (F6-3; rulings PH55 and PH57; the step 1 plan's §3.86 item 6, the correction's part 4) ──
//
// The link from the thing's shard to the orchestrator is held. The thing flies out, its shard asks for the galaxy, and the
// request waits on the link. The thing turns back, and at the request's expiry its shard takes the request back
// (G-TRUE-REQUEST). Then the link is released, and the request comes late. Its fence is the thing's head, so a hand-over
// opens, and its flush finds the thing inside its realm:
// (a) the fixture: the shard asked, took the request back while the link was held, and the late request opened a
//     hand-over;
// (b) the hand-over is open for at most `open_at_most` ticks;
// (c) the directory names the home shard at the same fence at each tick;
// (d) in the end the thing is at home with no hand-over open.

/// ★ G-LATE-REQUEST for the thing that `boot` sends out of its home realm; `pilot` brings it back inside and keeps it there.
/// One function for all things.
///
/// Example: System 7's link to the orchestrator is cut while a player flies out by 5 cm. The player turns round and stands
/// 3 m inside System 7. When the link is good again, System 7's old request comes; the hand-over opens, System 7 refuses
/// its flush, and the hand-over ends within 12 ticks. The player's stick is held only for those ticks.
///
/// Predicted on today's code (written before its run): FAILED at (b) for each thing. A player: the hand-over is open for
/// about 32 ticks, until the freeze's deadline; the head stays. A hull: its flush ships, because a hull's flush asks
/// nothing; the walk commits, the hull goes to the galaxy and comes back, so (c) FAILS too.
fn a_late_request(
    label: &str,
    boot: fn() -> Leaver,
    pilot: fn(f64, f64) -> i32,
    open_at_most: usize,
) {
    let mut run = boot();
    let home = run.home.node;
    hold_link(&run.fabric, home, ORCH, true);
    let asked = run.until(1_200, |run| run.request_in_flight().is_some());
    let mut taken_back = None;
    for n in 1..=400u32 {
        run.steer(pilot);
        let _ = run.until(1, |_| false);
        if run.request_in_flight().is_none() {
            taken_back = Some(n);
            break;
        }
    }
    hold_link(&run.fabric, home, ORCH, false);
    let mut heads = vec![head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence))];
    let mut open: Vec<u32> = Vec::new();
    for n in 1..=200u32 {
        run.steer(pilot);
        let _ = run.until(1, |_| false);
        open.extend((!saga_states(&mut run.topo).is_empty()).then_some(n));
        let head = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
        if heads.last() != Some(&head) {
            heads.push(head);
        }
    }
    let settled = run.is_settled_at(home);
    println!(
        "[{label}] reading: asked after {asked:?} ticks, taken back {taken_back:?} ticks later; after the release a \
         hand-over open at the ticks {:?} to {:?}, {} ticks in all; the heads {heads:?}; settled at home {settled}",
        open.first(),
        open.last(),
        open.len(),
    );
    assert!(
        asked.is_some() & taken_back.is_some() & !open.is_empty(),
        "[{label}] (a) the fixture: the shard asked, took the request back, and the late request opened a hand-over",
    );
    assert!(
        open.len() <= open_at_most,
        "[{label}] (b) the late hand-over is open for {open_at_most} ticks or fewer: {}",
        open.len()
    );
    assert_eq!(
        heads.len(),
        1,
        "[{label}] (c) the head never changes: {heads:?}"
    );
    assert_eq!(
        heads[0].map(|(node, _)| node),
        Some(home),
        "[{label}] (c) the head names the home shard"
    );
    assert!(settled, "[{label}] (d) at home with no hand-over open");
}

#[test]
fn g_late_request_a_players_late_request_ends_at_its_flush() {
    a_late_request(
        "G-LATE-REQUEST, a player",
        a_player_leaves,
        fly_back_inside,
        12,
    );
}

#[test]
fn g_late_request_a_hulls_late_request_ends_at_its_flush() {
    a_late_request(
        "G-LATE-REQUEST, a hull",
        a_hull_leaves,
        fly_to_the_centre,
        4,
    );
}

// ── ★ G-LOWERED-LEASE (ADDED after the same review; the step 1 plan's §3.70 item 8): an older head, then the hull leaves ──
//
// A parent holds its hull at a lease, and the lease took the fence of each head that names the parent. A second copy
// of an older head lowered it (limit (eeee)), and the parent never read the hull's head again by itself. Its request
// then stated the lowered fence, and the orchestrator refused it as late.
// ★ CORRECTED at F7-4's build (the step 1 plan's §3.96 item 8): a head that names this shard never lowers a held lease
// (F7-4's guard in `resolve_exterior_head`; after F7-3 a key's fences only grow), so (eeee) is cured. The cell before:
// (a) the lease went from 3 to 1 (4 to 2), (b) the hull left after 279 (278) ticks, (c) 4 requests were refused. Now:
// (a) the second copy of the older head comes, and the lease stays as it was;
// (b) the hull still leaves that parent, and its hand-over ends;
// (c) the orchestrator refuses no request of the hull: its first attempt crosses.

/// The lease at which `parent` holds the hull, if it holds it.
fn lease_at(topo: &mut Topology, parent: NodeId) -> Option<Fence> {
    world_of(topo, parent)
        .resource::<vd_sim::stub::ExteriorAuthority>()
        .0
        .get(&hull_realm())
        .copied()
}

/// The oldest head of the hull that the orchestrator sent to `parent` and that names `parent`: its fence and its message.
fn oldest_head_for(sent: Vec<SentCopy>, parent: NodeId) -> (Fence, SentCopy) {
    sent.into_iter()
        .filter(|copy| (copy.from == ORCH) & (copy.to == parent))
        .filter_map(
            |copy| match postcard::from_bytes::<InterShardFlow>(&copy.bytes) {
                Ok(InterShardFlow::DirectoryReply(DirectoryReply::Head {
                    key: DirectoryKey::Ship(hull),
                    record: Some(record),
                })) if (hull == hull_entity()) & (record.authority.node() == parent) => {
                    Some((record.fence, copy))
                }
                _ => None,
            },
        )
        .min_by_key(|(fence, _)| *fence)
        .expect("the orchestrator told the parent that it holds the hull")
}

/// The hull's place and speed along the way out of System 7 (its −Z), in metres and metres a second, from the parent that
/// carries it now; `None` while no parent carries it. System 7 stands at the galaxy's centre, so both state one line.
fn hull_on_the_way_out(topo: &mut Topology) -> Option<(f64, f64)> {
    let parent = *hull_holders(topo).first()?;
    let motion = world_of(topo, parent)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(hull_realm())?;
    Some((-motion.metres().z, -motion.vel_mps().z))
}

/// The pilot's stick outward, always.
fn fly_out(_out_m: f64, _out_mps: f64) -> i32 {
    1
}

/// The pilot's stick to System 7's centre, and there the hull stops: it pushes toward the centre, and it brakes where the
/// way that is left is 1.5 times the stopping way of the engine (2 m/s²) or less.
fn fly_to_the_centre(out_m: f64, out_mps: f64) -> i32 {
    let stops_at = out_m + 1.5 * out_mps * out_mps.abs() / (2.0 * 2.0);
    if stops_at > 0.0 { -1 } else { 1 }
}

/// ★ G-LOWERED-LEASE for the parent that the hull reaches after `legs` (each one the stick and the parent it ends at): the
/// parent holds the hull at `lease.0`, and a second copy of its older head at `lease.1` comes; then the pilot flies the
/// hull by `pilot` to `next`. One function for both kinds of parent. ★ CORRECTED after the red run: the pilot brakes
/// inside System 7, because the hull came in at about 20 m/s and left its 120 m on the other side before the first
/// attempt's 228 ticks (11.4 s) were over. ★ CORRECTED at F7-4's build: the lease stays at `lease.0` (the guard).
fn a_hull_leaves_after_an_older_head(
    label: &str,
    legs: &[(i32, NodeId)],
    lease: (Fence, Fence),
    (pilot, next): (fn(f64, f64) -> i32, NodeId),
) {
    let fabric = FaultFabric::new(0x0051_931A, 2);
    fabric.keep_sent(MsgClass::Saga);
    let (mut topo, stick, _pilot) = a_piloted_hull(&fabric);
    for (value, to) in legs {
        stick.set(*value);
        fly_on(&mut topo, "the hull crosses", |t| hull_holders(t) == [*to]);
    }
    let parent = legs.last().expect("the flight has a leg").1;
    let held = lease_at(&mut topo, parent);
    let (older, late_head) = oldest_head_for(fabric.take_sent(), parent);
    fabric.send_again(&late_head);
    for _ in 0..COPY_SETTLE_TICKS {
        tick(&mut topo);
    }
    let lowered = lease_at(&mut topo, parent);
    let left = step_until(&mut topo, 1_200, |t| {
        if let Some((out_m, out_mps)) = hull_on_the_way_out(t) {
            stick.set(pilot(out_m, out_mps));
        }
        (hull_holders(t) == [next]) & (live_sagas(t) == 0)
    });
    let refused = crossing_requests_refused(&mut topo);
    println!(
        "[{label}] reading: the lease {held:?}, after the late head at {older:?} {lowered:?}; at the next parent after \
         {left:?} ticks; requests refused as late or from a wrong sender {refused:?}",
    );
    assert_eq!(
        (held, older, lowered),
        (Some(lease.0), lease.1, Some(lease.0)),
        "[{label}] (a) the second copy of the older head leaves the lease as it was (F7-4's guard)",
    );
    assert!(
        left.is_some(),
        "[{label}] (b) the hull leaves its parent: holders {:?}, the lease {:?}, refused {refused:?}",
        hull_holders(&mut topo),
        lease_at(&mut topo, parent),
    );
    assert_eq!(
        refused,
        (0, 0),
        "[{label}] (c) no request of the hull is refused: its first attempt crosses",
    );
}

#[test]
fn g_lowered_lease_a_hull_still_leaves_a_star_system() {
    a_hull_leaves_after_an_older_head(
        "G-LOWERED-LEASE, a star system",
        &[(1, GALAXY), (-1, SHARD)],
        (Fence(3), Fence(1)),
        (fly_out, GALAXY),
    );
}

#[test]
fn g_lowered_lease_a_hull_still_leaves_the_galaxy() {
    a_hull_leaves_after_an_older_head(
        "G-LOWERED-LEASE, the galaxy",
        &[(1, GALAXY), (-1, SHARD), (1, GALAXY)],
        (Fence(4), Fence(2)),
        (fly_to_the_centre, SHARD),
    );
}

// ── ★ G-LOST-GRANT and G-LOOSE-DEAD-DEST (ADDED by slice 2's part 2f; the step 1 plan's §3.73): a loose thing is held ───
//
// A loose thing has no record in the directory: its shard's copy is all that there is of it. So both cells read, at each
// tick, that some live shard has a copy of the thing (T6 reads that never two hold it; it cannot see a lost thing).

/// ★ A LOOSE THING UNDER WATCH: its holders at each tick (T6), and the first tick at which no live shard had a copy of it.
struct LooseWatch {
    topo: Topology,
    thing: EntityId,
    /// The shards that are read for a copy of the thing.
    shards: Vec<NodeId>,
    trace: Trace,
    /// The ticks watched so far.
    ticks: u64,
    /// The first watched tick at which no live shard had a copy of the thing, moving or at rest.
    lost_at: Option<u64>,
}

impl LooseWatch {
    /// The hull rig with a loose thing in System 7's book at 15 m from its centre, coasting out at 3 m/s. System 7's shell
    /// is 20 m.
    fn coasting_out(fabric: &FaultFabric, seq: u64) -> LooseWatch {
        let (topo, _session, _player) = boot_hull_cell(fabric, &Stick::default(), 20.0, false);
        LooseWatch::on_its_way(topo, seq, (SHARD, SYSTEM), (15.0, 3.0))
    }

    /// A crate in the book of `realm`, which the shard `node` runs: on the z axis `z_m` metres from System 7's centre, with
    /// the speed `mps` along that axis.
    fn on_its_way(
        mut topo: Topology,
        seq: u64,
        (node, realm): (NodeId, RealmId),
        (z_m, mps): (f64, f64),
    ) -> LooseWatch {
        let thing = EntityId::pack(
            EntityKind::Debris,
            u32::try_from(SHARD.0).expect("the node id fits"),
            seq,
            0,
        );
        seed_loose(
            &mut topo,
            node,
            realm,
            thing,
            frame_of(realm),
            DVec3::new(0.0, 0.0, z_m),
            DVec3::new(0.0, 0.0, mps),
        );
        LooseWatch {
            topo,
            thing,
            shards: HULL_RIG_SHARDS.to_vec(),
            trace: Trace::default(),
            ticks: 0,
            lost_at: None,
        }
    }

    /// Each live shard that has a copy of the thing, with the copy's status.
    fn copies(&mut self) -> Vec<(NodeId, vd_sim::stub::TransientStatus)> {
        let dead = self.topo.dead_nodes();
        let mut found = Vec::new();
        for node in self.shards.iter().copied() {
            let owned = world_of(&mut self.topo, node).resource::<vd_sim::stub::OwnedTransients>();
            let copy = owned
                .0
                .get(&self.thing)
                .or_else(|| owned.still().get(&self.thing));
            if let Some(t) = copy.filter(|_| !dead.contains(&node)) {
                found.push((node, t.status));
            }
        }
        found
    }

    /// The status of the thing's copy on `node`, if that shard has one.
    fn status_on(&mut self, node: NodeId) -> Option<vd_sim::stub::TransientStatus> {
        let copies = self.copies().into_iter();
        copies
            .filter(|(at, _)| *at == node)
            .map(|(_, is)| is)
            .next()
    }

    /// The shards that step the thing: each one that holds it and whose realm is not paused.
    fn stepped_on(&mut self) -> Vec<NodeId> {
        let copies = self.copies();
        let topo = &mut self.topo;
        copies
            .into_iter()
            .filter(|(node, status)| {
                let pause = world_of(topo, *node).resource::<vd_sim::stub::pause::RealmPause>();
                status.is_held() & !pause.is_paused()
            })
            .map(|(node, _)| node)
            .collect()
    }

    /// Step at most `max` ticks until `over` holds, and read the thing at each one; the count of ticks, or `None`.
    fn until(&mut self, max: u64, over: impl Fn(&mut LooseWatch) -> bool) -> Option<u64> {
        for n in 1..=max {
            tick(&mut self.topo);
            self.ticks += 1;
            note_holders(&mut self.topo, &mut self.trace);
            if self.copies().is_empty() {
                self.lost_at.get_or_insert(self.ticks);
            }
            if over(self) {
                return Some(n);
            }
        }
        None
    }

    /// Whether `node`'s shard is the only one that has a copy of the thing, free there, with no hand-over live.
    fn is_settled_at(&mut self, node: NodeId) -> bool {
        let free = vd_sim::stub::TransientStatus::Held { outbound: None };
        (self.copies() == [(node, free)]) & (live_sagas(&mut self.topo) == 0)
    }

    /// The orchestrator's counts: requests refused toward a dead shard, and hand-overs that ended by the abandon.
    fn refused_and_abandoned(&mut self) -> (u64, u64) {
        let runtime =
            world_of(&mut self.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        (
            runtime.crossing_dest_dead(),
            runtime.dest_unreachable_resolutions(),
        )
    }
}

/// ★ G-LOST-GRANT (rule R2; the step 1 plan's §3.73 items 2, 3 and 9; written before its run): the orchestrator's
/// question of a crate's hand-over comes to System 7 before the grants of it. A real lane keeps its order, so there
/// this is the case of a lost grant (the orchestrator dies between its store's write and its send); the harness loses
/// no message, so the link holds the grants back ([`FaultFabric::with_own_retries`]). The fabric tries a held message
/// again every 5 ticks. With T the tick of the first grant, the grants (one each 5 ticks, at the crate's requests) are
/// tried at T + 1, T + 6, T + 11 and T + 16, and the question (sent at T + 8) at T + 9 and T + 14. The link opens after
/// T + 11. Required:
/// (i) the fixture: the question comes before every grant;
/// (ii) at each tick some live shard has a copy of the crate, and never two hold it;
/// (iii) within 200 ticks the galaxy holds it, free, and no hand-over lives.
///
/// Predicted on the code before part 2f: FAILS at (ii), about 8 ticks after the question: System 7 ships the hand-over
/// with no crate, then again with it; the galaxy ends it as a hand-over that moved nothing, and System 7 removes its copy.
#[test]
fn g_lost_grant_a_question_before_its_grant_never_loses_the_crate() {
    let fabric = FaultFabric::with_own_retries(0x0051_9321, 4);
    let mut run = LooseWatch::coasting_out(&fabric, 0x0C21);
    let asked = run.until(200, |run| live_sagas(&mut run.topo) == 1);
    hold_link(&fabric, ORCH, SHARD, true);
    let _ = run.until(11, |_| false);
    hold_link(&fabric, ORCH, SHARD, false);
    // System 7's readings: questions answered with no item, and the grants that came (that moved the crate, of another
    // stay, with no effect).
    let read = |run: &mut LooseWatch| {
        let s = stats(&mut run.topo, SHARD);
        (
            s.transient_re_solicits_empty,
            (
                s.transient_grants_applied,
                s.transient_grant_other_stay,
                s.transient_grant_noop,
            ),
        )
    };
    let at_release = read(&mut run);
    let question = run.until(10, |run| {
        stats(&mut run.topo, SHARD).transient_re_solicits_empty > 0
    });
    let at_question = read(&mut run);
    let there = run.until(200, |run| run.is_settled_at(GALAXY));
    let (copies, sagas) = (run.copies(), saga_states(&mut run.topo));
    println!(
        "[G-LOST-GRANT] reading: the crate asked after {asked:?} ticks; System 7 at the release {at_release:?}, at the \
         question ({question:?} ticks on) {at_question:?}, at the end {:?}; the crate settled in the galaxy {there:?} \
         ticks after the question; the first tick with no copy {:?} of {} watched; copies {copies:?}, sagas {sagas:?}",
        read(&mut run),
        run.lost_at,
        run.ticks,
    );
    assert_eq!(
        (asked.is_some(), at_release, at_question),
        (true, (0, (0, 0, 0)), (1, (0, 0, 0))),
        "(i) the fixture: the question comes to System 7 before every grant",
    );
    assert_eq!(
        run.lost_at, None,
        "(ii) at each tick some live shard has a copy of the crate",
    );
    let holders = run.trace.holders();
    println!("{}", holders.line("G-LOST-GRANT (ii)"));
    holders.assert_one("G-LOST-GRANT (ii)");
    assert!(
        there.is_some(),
        "(iii) within 200 ticks the galaxy holds the crate and no hand-over lives: copies {copies:?}, sagas {sagas:?}",
    );
}

/// ★ G-LOOSE-DEAD-DEST d (the step 1 plan's §3.73 items 5 and 9; written before its run): the galaxy's shard dies before a
/// crate flies out of System 7. Required:
/// (i) the fixture: the orchestrator refuses at least one request as toward a dead shard;
/// (ii) for 200 ticks after the first such request System 7 holds the crate, free, no hand-over lives, and none ended by
///     the abandon;
/// (iii) the galaxy's shard lives again: within 200 ticks the galaxy holds the crate, free, and no hand-over lives;
/// (iv) at each tick some live shard has a copy of the crate, and never two hold it.
///
/// Example: a crate flies out of System 7 while the galaxy's shard is down. It flies on in System 7's book, and it goes
/// into the galaxy when the shard is back.
///
/// Predicted on the code before part 2f: FAILS (no request is refused; the hand-over toward the dead shard starts, and its
/// abandon removes the crate from System 7, which lives and holds it).
#[test]
fn g_loose_dead_dest_d_a_crate_stays_in_its_star_system_until_the_galaxys_shard_is_back() {
    let fabric = FaultFabric::new(0x0051_9322, 2);
    let mut run = LooseWatch::coasting_out(&fabric, 0x0C22);
    fabric.kill(GALAXY);
    let refused = run.until(200, |run| run.refused_and_abandoned().0 > 0);
    let mut not_free = None;
    for n in 1..=200 {
        let _ = run.until(1, |_| false);
        if !run.is_settled_at(SHARD) {
            not_free.get_or_insert((n, run.copies(), saga_states(&mut run.topo)));
        }
    }
    let while_dead = run.refused_and_abandoned();
    // The shard that comes back keeps its own world, as a shard that was cut off does.
    drop(fabric.reregister(GALAXY));
    let there = run.until(200, |run| run.is_settled_at(GALAXY));
    let (copies, sagas) = (run.copies(), saga_states(&mut run.topo));
    println!(
        "[G-LOOSE-DEAD-DEST d] reading: the first request refused after {refused:?} ticks; in the 200 ticks after it the \
         first tick where System 7 did not hold the crate free {not_free:?}; refused and abandoned {while_dead:?}; in the \
         galaxy {there:?} ticks after its shard lives again; the first tick with no copy {:?} of {} watched; copies \
         {copies:?}, sagas {sagas:?}",
        run.lost_at, run.ticks,
    );
    assert!(
        refused.is_some(),
        "(i) the fixture: a request toward the dead galaxy is refused",
    );
    assert_eq!(
        (not_free, while_dead.1),
        (None, 0),
        "(ii) System 7 holds the crate free while the galaxy's shard is dead, and no hand-over is abandoned",
    );
    assert!(
        there.is_some(),
        "(iii) the crate goes into the galaxy when its shard lives again: copies {copies:?}, sagas {sagas:?}",
    );
    assert_eq!(
        run.lost_at, None,
        "(iv) at each tick some live shard has a copy of the crate",
    );
    let holders = run.trace.holders();
    println!("{}", holders.line("G-LOOSE-DEAD-DEST d (iv)"));
    holders.assert_one("G-LOOSE-DEAD-DEST d (iv)");
}

// ── ★ G-CRATE-CUT (F8-16c, rule B-9; D-PHYS-1 (lllllllllllll); written before the rule) ─────────────────────────────────
//
// A loose thing has no record in the directory, so its hand-over alone knows which one of two copies is the old one. In these
// stories the computer of the realm that a crate leaves loses every line in the tick in which the next realm holds the crate as
// an arrival. The rig has the shipped lease times, and the mesh's own order and re-dials.

/// B-9's stated limit: for so many ticks behind a heal two computers can step the crate, where the cut was so long that the word
/// of the old copy's release is gone (a deadline of the hand-over, and the way of its word).
const TWICE_BEHIND_A_HEAL: usize = 12;

/// ★ THE WAY OF A CRATE over System 7's edge: the computer of the realm that it leaves, that realm, the next computer, and the
/// crate's place and speed on the z axis at the start. A thing leaves System 7 at 22 m and enters it at 18 m from its centre.
#[derive(Clone, Copy, Debug)]
struct CrateWay {
    source: NodeId,
    leaves: RealmId,
    dest: NodeId,
    z_m: f64,
    mps: f64,
}

/// Out of System 7 into the galaxy.
fn crate_out() -> CrateWay {
    CrateWay {
        source: SHARD,
        leaves: SYSTEM,
        dest: GALAXY,
        z_m: 21.0,
        mps: 1.0,
    }
}

/// Out of the galaxy into System 7. The crate is in there for 800 ticks.
fn crate_in() -> CrateWay {
    CrateWay {
        source: GALAXY,
        leaves: galaxy(),
        dest: SHARD,
        z_m: 19.0,
        mps: -1.0,
    }
}

/// ★ A CRATE WHOSE LAST REALM IS CUT OFF behind its batch.
struct CutCrate {
    fabric: FaultFabric,
    store: MemStore,
    run: LooseWatch,
    way: CrateWay,
    /// The ticks at which two computers stepped the crate.
    twice: Vec<u64>,
    /// The story's times so far.
    times: Vec<(&'static str, Option<u64>)>,
    /// The most ticks by which a word between the crate's last computer and the orchestrator is late behind the heal.
    late_ticks: u64,
    /// The computer that is cut off: the one that the crate leaves, or (G-FOLLOWS) the one of its next realm.
    silent: NodeId,
}

/// Every line of the computer `node` is cut, or stands again.
fn cut_off(fabric: &FaultFabric, node: NodeId, is_cut: bool) {
    for peer in [ORCH, GATEWAY, SHARD, GALAXY, DEST, HULL_NODE, SPARE] {
        if peer != node {
            hold_link(fabric, node, peer, is_cut);
            hold_link(fabric, peer, node, is_cut);
        }
    }
}

/// The realm `realm` of the computer `node` goes to the spare one, which starts now and knows `forest`.
fn goes_to_the_spare(
    topo: &mut Topology,
    fabric: &FaultFabric,
    node: NodeId,
    realm: RealmId,
    forest: vd_sim::stub::RealmRegions,
) {
    let (config, kind) = {
        let world = world_of(topo, node);
        (
            world.resource::<vd_sim::stub::StubConfig>().clone(),
            world.resource::<vd_sim::runtime::NodeIdentity>().kind,
        )
    };
    let key = DirectoryKey::Realm(realm);
    let old = head_of(topo, key).map(|record| record.fence);
    let _ = world_of(topo, ORCH)
        .resource_mut::<vd_node::orchestrator::DirectoryRes>()
        .0
        .revoke(key, old.expect("the realm has a record"));
    start_shard(topo, fabric, SPARE, kind, config);
    *world_of(topo, SPARE).resource_mut::<vd_sim::stub::RealmRegions>() = forest;
}

/// Whether the directory names the spare computer as the holder of `realm`.
fn is_with_the_spare(topo: &mut Topology, realm: RealmId) -> bool {
    let holder = head_of(topo, DirectoryKey::Realm(realm));
    holder.is_some_and(|record| record.authority.node() == SPARE)
}

impl CutCrate {
    /// The crate at the start of its `way`, in the rig of the shipped lease times.
    fn on(seed: u64, way: CrateWay) -> CutCrate {
        let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
        let (cluster, store) = hull_crossing_cluster_d3(
            &fabric,
            8,
            &[SPARE],
            Some(RigD3::cloud_without_reaper(RIG_TICK_HZ)),
        );
        let still = Stick::default();
        let (topo, _session, _player) = boot_hull_rig(cluster, &fabric, &still, 20.0, false);
        let from = (way.source, way.leaves);
        CutCrate {
            run: LooseWatch::on_its_way(topo, seed & 0xFFFF, from, (way.z_m, way.mps)),
            fabric,
            store,
            way,
            twice: Vec::new(),
            times: Vec::new(),
            late_ticks: 0,
            silent: way.source,
        }
    }

    /// At most `max` ticks until `over` holds, noted as `what`.
    fn until(
        &mut self,
        what: &'static str,
        max: u64,
        over: impl Fn(&mut LooseWatch) -> bool,
    ) -> Option<u64> {
        let mut took = None;
        for n in 1..=max {
            let _ = self.run.until(1, |_| false);
            if self.run.stepped_on().len() > 1 {
                self.twice.push(self.run.ticks);
            }
            if over(&mut self.run) {
                took = Some(n);
                break;
            }
        }
        self.times.push((what, took));
        took
    }

    /// [`cut_off`] in this story.
    fn cut(&self, node: NodeId, is_cut: bool) {
        cut_off(&self.fabric, node, is_cut);
    }

    /// The crate flies to the edge, and every line of the computer that it leaves breaks in the tick in which the next one
    /// holds it as an arrival.
    fn is_cut_behind_its_batch(&mut self) {
        let CrateWay { source, dest, .. } = self.way;
        let _ = self.until("arrives", 400, |run| {
            let status = run.status_on(dest);
            status.is_some_and(|is| matches!(is, vd_sim::stub::TransientStatus::Arriving { .. }))
        });
        self.cut(source, true);
    }

    /// The crate flies to the edge, and every line of the computer that it leaves breaks in the tick in which its batch goes
    /// out, so the next computer never hears of it. The orchestrator gives the silent computer up, and 40 ticks more go by.
    fn is_cut_before_its_batch_comes(&mut self) {
        let CrateWay { source, .. } = self.way;
        let _ = self.until("leaves", 400, |run| {
            let left = vd_sim::stub::TransientStatus::Held { outbound: None };
            let status = run.status_on(source);
            status.is_some_and(|is| is.is_held() & (is != left))
        });
        self.cut(source, true);
        let _ = self.until("the last computer keeps it", 400, |run| {
            let states = saga_states(&mut run.topo);
            states.iter().any(|is| is.contains("KeepAtSource"))
        });
        let _ = self.until("40 ticks more", 40, |_| false);
    }

    /// The crate flies to the edge, and every line of the computer that it leaves breaks in the tick in which the orchestrator
    /// starts the hand-over, so the grant waits on the line. The orchestrator gives the silent computer up, and `more` ticks go
    /// by.
    fn is_cut_before_its_grant_comes(&mut self, more: u64) {
        let _ = self.until("asks", 400, |run| live_sagas(&mut run.topo) > 0);
        self.cut(self.way.source, true);
        let _ = self.until("the last computer keeps it", 400, |run| {
            let states = saga_states(&mut run.topo);
            states.iter().any(|is| is.contains("KeepAtSource"))
        });
        let _ = self.until("some ticks more", more, |_| false);
    }

    /// The realm `realm` of the computer `node` goes to the spare one, which starts now.
    fn the_spare_takes(&mut self, node: NodeId, realm: RealmId) {
        let topo = &mut self.run.topo;
        goes_to_the_spare(topo, &self.fabric, node, realm, forest_of(realm));
        self.it_lives_on_the_spare(realm, 40);
    }

    /// The spare computer, which starts, has the realm `realm`, and `more` ticks go by.
    fn it_lives_on_the_spare(&mut self, realm: RealmId, more: u64) {
        self.run.shards.push(SPARE);
        let _ = self.until("the realm lives on the spare", 200, move |run| {
            is_with_the_spare(&mut run.topo, realm)
        });
        let _ = self.until("some ticks more", more, |_| false);
    }

    /// The orchestrator gives the computer up that nobody hears, and the next one takes the crate over alone.
    fn is_taken_over_alone(&mut self) {
        let dest = self.way.dest;
        let _ = self.until("taken over alone", 600, |run| {
            run.status_on(dest).is_some_and(|is| is.is_held())
        });
    }

    /// The process on `node` ends, and a new one starts there 20 ticks later with the realms of the old one.
    fn starts_again(&mut self, node: NodeId) {
        let boot = boot_of(&mut self.run.topo, node);
        self.fabric.crash(node);
        let _ = self.until("20 ticks down", 20, |_| false);
        starts_with(&mut self.run.topo, &self.fabric, node, boot);
    }

    /// The lines of the computer that was cut off stand again. The claims of each story: at each tick some computer had a copy
    /// of the crate; two computers stepped it for at most `twice` ticks; within 400 ticks the crate is free on `node` alone and
    /// no hand-over is open; and so it stays for 200 ticks more. It gives back the ticks behind the heal until the crate was
    /// settled, and how many crates the orchestrator counted as lost with their computer.
    fn heals(mut self, label: &str, node: NodeId, twice: usize) -> (Option<u64>, u64) {
        let source = self.silent;
        self.cut(source, false);
        let late = LinkPolicy {
            max_extra_delay_ticks: self.late_ticks,
            ..LinkPolicy::default()
        };
        self.fabric.set_policy(ORCH, source, late);
        self.fabric.set_policy(source, ORCH, late);
        let _ = self.until("settled", 400, |run| run.is_settled_at(node));
        let _ = self.until("stirs", 200, |run| !run.is_settled_at(node));
        let (copies, open) = (self.run.copies(), live_saga_views(&mut self.run.topo));
        let lost = world_of(&mut self.run.topo, ORCH)
            .resource::<vd_node::saga_runtime::SagaRuntimeRes>()
            .batch_lost_source_crash();
        println!(
            "[{label}] reading: {:?}; copies {copies:?}; open {open:?}; the first tick with no copy {:?}; two computers \
             stepped it at {:?}; counted as lost {lost}",
            self.times, self.run.lost_at, self.twice,
        );
        let took = |what: &str| {
            let at = self.times.iter().find(|(is, _)| *is == what);
            at.and_then(|(_, took)| *took)
        };
        let begins = self.times.first().and_then(|(_, took)| *took);
        assert!(
            begins.is_some(),
            "[{label}] the fixture: the crate came to the edge",
        );
        assert_eq!(
            self.run.lost_at, None,
            "[{label}] at each tick some computer has a copy of the crate",
        );
        assert!(
            self.twice.len() <= twice,
            "[{label}] two computers stepped the crate at {:?}",
            self.twice,
        );
        assert_eq!(
            (took("settled").is_some(), took("stirs")),
            (true, None),
            "[{label}] one computer has the crate and no hand-over is open: copies {copies:?}, open {open:?}",
        );
        (took("settled"), lost)
    }
}

/// (1) The cut is longer than the time in which a silent computer is given up, and then the lines stand again: System 7's
/// computer lives, and its older words come now. The crate stays where it is, once.
///
/// PREDICTED on the text before the rule: FAILS: an old request of System 7 starts the ended hand-over again, and it never ends.
fn a_crate_leaves_a_computer_that_is_cut_off(label: &str, seed: u64, way: CrateWay) {
    let mut cell = CutCrate::on(seed, way);
    cell.is_cut_behind_its_batch();
    cell.is_taken_over_alone();
    let _ = cell.until("40 ticks more", 40, |_| false);
    let _ = cell.heals(label, way.dest, 0);
}

#[test]
fn g_crate_cut_1_a_star_system_is_cut_off() {
    a_crate_leaves_a_computer_that_is_cut_off("G-CRATE-CUT 1, out", 0x0051_9A01, crate_out());
}

#[test]
fn g_crate_cut_1_the_galaxy_is_cut_off() {
    a_crate_leaves_a_computer_that_is_cut_off("G-CRATE-CUT 1, in", 0x0051_9A02, crate_in());
}

/// (2) The crate flew on into System 8 before the lines stand again, and the galaxy forgot the hand-over (its rows live 256
/// ticks). There is one crate.
///
/// PREDICTED on the text before the rule: FAILS with two crates: System 7's old record lands in the galaxy and is promoted.
#[test]
fn g_crate_cut_2_the_crate_went_on_into_the_next_star_system() {
    let way = CrateWay {
        z_m: -15.0,
        mps: -60.0,
        ..crate_out()
    };
    let mut cell = CutCrate::on(0x0051_9A03, way);
    cell.is_cut_behind_its_batch();
    cell.is_taken_over_alone();
    let _ = cell.until("in System 8", 1_200, |run| {
        let there =
            run.status_on(DEST) == Some(vd_sim::stub::TransientStatus::Held { outbound: None });
        there & run.status_on(GALAXY).is_none()
    });
    let rows = u64::from(armed_rows_life_ticks());
    let _ = cell.until("the rows' life", rows, |_| false);
    let _ = cell.heals("G-CRATE-CUT 2", DEST, 0);
}

/// (3) The next computer starts again while the last one is cut off, so the only copy is the old one. `forgets`: the cut was so
/// long that the last computer's requests are gone too. The crate goes on from its old copy.
///
/// PREDICTED on the text before the rule: with the old requests one of them starts the hand-over again and saves the crate; without
/// them it FAILS: nobody holds the crate any more.
fn the_next_computer_starts_again_in_the_cut(label: &str, seed: u64, way: CrateWay, forgets: bool) {
    let mut cell = CutCrate::on(seed, way);
    cell.is_cut_behind_its_batch();
    let _ = cell.until("20 ticks more", 20, |_| false);
    cell.starts_again(way.dest);
    let _ = cell.until("the promote alone is over", 600, |run| {
        let states = saga_states(&mut run.topo);
        !states
            .iter()
            .any(|is| is.contains("AwaitRelease") | is.contains("PromoteAlone"))
    });
    let _ = cell.until("40 ticks more", 40, |_| false);
    if forgets {
        let _ = cell.fabric.lose_what_waits(way.source, ORCH);
    }
    let _ = cell.heals(label, way.dest, 0);
}

#[test]
fn g_crate_cut_3_the_galaxys_computer_starts_again() {
    let way = crate_out();
    the_next_computer_starts_again_in_the_cut("G-CRATE-CUT 3, out", 0x0051_9A04, way, false);
    the_next_computer_starts_again_in_the_cut("G-CRATE-CUT 3, out, long", 0x0051_9A05, way, true);
}

#[test]
fn g_crate_cut_3_the_star_systems_computer_starts_again() {
    let way = crate_in();
    the_next_computer_starts_again_in_the_cut("G-CRATE-CUT 3, in", 0x0051_9A06, way, false);
    the_next_computer_starts_again_in_the_cut("G-CRATE-CUT 3, in, long", 0x0051_9A07, way, true);
}

/// (4) The realm that the crate left goes to another computer in the cut. Behind the heal the old computer hears that, and its old
/// requests start nothing.
///
/// PREDICTED on the text before the rule: FAILS: an old request starts the hand-over again, and the old computer has nothing to say
/// to it.
fn the_last_realm_goes_to_another_computer(label: &str, seed: u64, way: CrateWay) {
    let mut cell = CutCrate::on(seed, way);
    cell.is_cut_behind_its_batch();
    cell.is_taken_over_alone();
    cell.the_spare_takes(way.source, way.leaves);
    let _ = cell.heals(label, way.dest, 0);
}

#[test]
fn g_crate_cut_4_the_star_systems_realm_went_to_another_computer() {
    the_last_realm_goes_to_another_computer("G-CRATE-CUT 4, out", 0x0051_9A08, crate_out());
}

#[test]
fn g_crate_cut_4_the_galaxys_realm_went_to_another_computer() {
    the_last_realm_goes_to_another_computer("G-CRATE-CUT 4, in", 0x0051_9A09, crate_in());
}

/// (5) The crate comes back to the realm that it left, `behind` ticks behind the heal, and the cut was so long that the word of the
/// old copy's release is gone. The crate is there once.
///
/// PREDICTED on the text before the rule: FAILS: the old copy keeps its place, and the hand-over that an old request starts never
/// ends.
fn the_crate_comes_back_behind_the_heal(label: &str, seed: u64, way: CrateWay, behind: u64) {
    let mut cell = CutCrate::on(seed, way);
    cell.is_cut_behind_its_batch();
    cell.is_taken_over_alone();
    let _ = cell.until("40 ticks more", 40, |_| false);
    let _ = cell.fabric.lose_what_waits(ORCH, way.source);
    // The crate turns round by hand: it is over the edge again `behind` ticks from now.
    let edge_m = if way.mps > 0.0 { 18.0 } else { 22.0 };
    let ticks = behind as f64 - 0.5;
    let thing = cell.run.thing;
    let mut book =
        world_of(&mut cell.run.topo, way.dest).resource_mut::<vd_sim::stub::OwnedTransients>();
    let mut turned = *book
        .0
        .get(&thing)
        .expect("the next computer holds the crate");
    let z_m = edge_m + way.mps * ticks * TICK_S;
    let tier = turned.pose.frame.tier();
    turned.pose.pos = LatticePos::from_metres(DVec3::new(0.0, 0.0, z_m), tier);
    turned.pose.vel = DVec3::new(0.0, 0.0, -way.mps);
    (turned.prev_offset, turned.prev_at) = (turned.pose.pos, turned.pose.universe_tick);
    let _ = book.0.insert(thing, turned);
    let _ = cell.heals(label, way.source, TWICE_BEHIND_A_HEAL);
}

#[test]
fn g_crate_cut_5_the_crate_comes_back_into_the_star_system() {
    for behind in 0..=16 {
        let label = format!("G-CRATE-CUT 5, back into System 7 behind {behind} ticks");
        the_crate_comes_back_behind_the_heal(&label, 0x0051_9A10 + behind, crate_out(), behind);
    }
}

#[test]
fn g_crate_cut_5_the_crate_comes_back_into_the_galaxy() {
    for behind in 0..=16 {
        let label = format!("G-CRATE-CUT 5, back into the galaxy behind {behind} ticks");
        the_crate_comes_back_behind_the_heal(&label, 0x0051_9A30 + behind, crate_in(), behind);
    }
}

/// (6) The orchestrator starts again in the cut. It forgot that the computer is silent, says its word, gives the computer up a second
/// time and waits on.
///
/// PREDICTED on the text before the rule: FAILS as (1).
fn the_orchestrator_starts_again_in_the_cut(label: &str, seed: u64, way: CrateWay) {
    let mut cell = CutCrate::on(seed, way);
    cell.is_cut_behind_its_batch();
    cell.is_taken_over_alone();
    let _ = cell.until("10 ticks more", 10, |_| false);
    cell.fabric.crash(ORCH);
    let _ = cell.until("2 ticks down", 2, |_| false);
    vd_tests::rebuild_orchestrator_as_d3(
        &mut cell.run.topo,
        &cell.fabric,
        cell.store.clone(),
        [&HULL_RIG_CLOCK_PEERS[..], &[SPARE]].concat(),
        &HULL_RIG_SHARDS,
        Some(RigD3::cloud_without_reaper(RIG_TICK_HZ)),
    );
    let _ = cell.until("400 ticks more", 400, |_| false);
    let _ = cell.heals(label, way.dest, 0);
}

#[test]
fn g_crate_cut_6_the_orchestrator_starts_again() {
    the_orchestrator_starts_again_in_the_cut("G-CRATE-CUT 6, out", 0x0051_9A0A, crate_out());
    the_orchestrator_starts_again_in_the_cut("G-CRATE-CUT 6, in", 0x0051_9A0B, crate_in());
}

/// What becomes of the crate's batch and of the next realm in story (7).
#[derive(Clone, Copy)]
enum NeverHeard {
    /// The batch waits on the line until the heal.
    Waits,
    /// The cut was so long that the line threw the batch away.
    IsGone,
    /// The next realm's computer died in the cut, and another computer runs that realm now.
    ByAnotherComputer,
}

/// The most ticks behind the heal in which the crate of story (7) is over the edge: a deadline of the hand-over (8 ticks), the
/// crate's own dwell (5), a whole hand-over (about 12) and the ways of the words between them.
const OVER_THE_EDGE_BEHIND_A_HEAL: u64 = 60;

/// (7) The computer is cut off in the tick in which the crate's batch goes out, so the next computer never hears of the crate, and
/// the only copy is the old one. The orchestrator tells the last computer to keep the crate, and behind the heal the crate goes
/// over the edge in a new hand-over. Required beside the claims of each story: no crate is counted as lost, and the crate is over
/// the edge within [`OVER_THE_EDGE_BEHIND_A_HEAL`].
///
/// PREDICTED on the text before the rule: FAILS: the orchestrator counts the crate as lost and tells the next computer to refuse it,
/// so behind the heal the crate stands at the edge for about ten seconds.
fn the_next_computer_never_hears_of_the_crate(label: &str, seed: u64, way: CrateWay) {
    for (n, fate) in [
        NeverHeard::Waits,
        NeverHeard::IsGone,
        NeverHeard::ByAnotherComputer,
    ]
    .into_iter()
    .enumerate()
    {
        let label = format!("{label} ({n})");
        let mut cell = CutCrate::on(seed + n as u64, way);
        cell.is_cut_before_its_batch_comes();
        let node = match fate {
            NeverHeard::Waits => way.dest,
            NeverHeard::IsGone => {
                let _ = cell.fabric.lose_what_waits(way.source, way.dest);
                way.dest
            }
            NeverHeard::ByAnotherComputer => {
                cell.fabric.kill(way.dest);
                let enters = if way.leaves == SYSTEM {
                    galaxy()
                } else {
                    SYSTEM
                };
                cell.the_spare_takes(way.dest, enters);
                SPARE
            }
        };
        let (settled, lost) = cell.heals(&label, node, 0);
        assert_eq!(lost, 0, "[{label}] no crate is counted as lost");
        assert!(
            settled <= Some(OVER_THE_EDGE_BEHIND_A_HEAL),
            "[{label}] the crate is over the edge {settled:?} ticks behind the heal",
        );
    }
}

#[test]
fn g_crate_cut_7_a_star_system_is_cut_off_before_the_galaxy_hears_of_its_crate() {
    let way = crate_out();
    the_next_computer_never_hears_of_the_crate("G-CRATE-CUT 7, out", 0x0051_9A50, way);
}

#[test]
fn g_crate_cut_7_the_galaxy_is_cut_off_before_the_star_system_hears_of_its_crate() {
    let way = crate_in();
    the_next_computer_never_hears_of_the_crate("G-CRATE-CUT 7, in", 0x0051_9A54, way);
}

/// (8) The computer is cut off in the tick in which the orchestrator starts the crate's hand-over, so the grant waits on the line,
/// and the crate asks on until its realm pauses. The orchestrator tells the silent computer to keep the crate. At the heal the
/// computer hears the grant and the keep in its pause, then its realm's head, and then a grant for each of its old requests.
/// Required as in story (7): one crate at each tick, no crate counted as lost, and the crate over the edge in time. The story is
/// played at each phase of the hand-over's own deadline (8 ticks), because the keep is said again there, on a good line and on one
/// whose words come up to five ticks late behind the heal.
///
/// (★ FOUND by the wide sweep of faults, hull seed 0x18eed003a7: the crate had two holders for five ticks.)
///
/// PREDICTED on the text before the rule "the keep spends the id": FAILS both ways: two computers step the crate for about five
/// ticks behind the heal. ★ The first run, with one phase: FAILED AS WRITTEN by another face of the same cause: no tick with two
/// crates, but the crate stood at the edge for 275 ticks, until the next computer forgot the old hand-over (its rows live 256
/// ticks). RESTATED BEFORE THE NEXT RUN, with more heals: each heal on a good line is red by the crate that stands, and on a late
/// line some are red by the two crates. RUN on that text over 200 heals each way: the crate stood for 275 to 289 ticks in most of
/// them, and in 17 of the 384 on a late line two computers stepped it for 5 to 14 ticks. `late`: four of those.
fn the_grant_and_the_keep_come_at_the_heal(label: &str, seed: u64, way: CrateWay, late: &[u64]) {
    let good = (0..8).map(|n| (n, 0));
    for (n, late_ticks) in good.chain(late.iter().map(|n| (*n, 1 + n % 5))) {
        let label = format!("{label} (heal {n}, {late_ticks} ticks late)");
        let mut cell = CutCrate::on(seed + n, way);
        cell.late_ticks = late_ticks;
        cell.is_cut_before_its_grant_comes(40 + n % 8);
        let (settled, lost) = cell.heals(&label, way.dest, 0);
        assert_eq!(lost, 0, "[{label}] no crate is counted as lost");
        assert!(
            settled <= Some(OVER_THE_EDGE_BEHIND_A_HEAL),
            "[{label}] the crate is over the edge {settled:?} ticks behind the heal",
        );
    }
}

#[test]
fn g_crate_cut_8_a_star_system_is_cut_off_before_its_grant_comes() {
    let (way, late) = (crate_out(), [19, 37, 54, 69]);
    the_grant_and_the_keep_come_at_the_heal("G-CRATE-CUT 8, out", 0x0051_9B00, way, &late);
}

#[test]
fn g_crate_cut_8_the_galaxy_is_cut_off_before_its_grant_comes() {
    let (way, late) = (crate_in(), [28, 44, 83, 132]);
    the_grant_and_the_keep_come_at_the_heal("G-CRATE-CUT 8, in", 0x0051_9D00, way, &late);
}

/// The forest of `realm` in the rig with a System 7 of 20 m, as `plant_hull_rig` gives it to the realm's shard.
fn forest_of(realm: RealmId) -> vd_sim::stub::RealmRegions {
    forest_with(realm, 20.0)
}

/// [`forest_of`] in the rig with a System 7 of `system_7_shell_m`.
fn forest_with(realm: RealmId, system_7_shell_m: f64) -> vd_sim::stub::RealmRegions {
    let root = live_region(galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy);
    let star_system = |seed: u64, centre_m: DVec3, r: f64| {
        live_region(
            RealmId::System(seed),
            Some(galaxy()),
            centre_m,
            r,
            Tier::Galaxy,
        )
    };
    let system_7 = star_system(7, DVec3::ZERO, system_7_shell_m);
    let regions = if realm == SYSTEM {
        vec![root, system_7]
    } else {
        vec![
            root,
            system_7,
            star_system(8, SYSTEM_8_CENTRE_M, SYSTEM_8_SHELL_M),
        ]
    };
    vd_sim::stub::RealmRegions::new(regions).with_own_realm(realm)
}

// ── ★ G-FOLLOWS 4 (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): A HAND-OVER FOLLOWS ITS REALM ────────────────
//
// A thing is on its way into a realm, and the computer of THAT realm loses every line. The directory gives the realm to another
// computer in the first moment in which it may: the silent one's lease is over, and it can go on no longer. Then the lines stand
// again, forty ticks later or at once. The rig has the shipped lease times, and the mesh's own order and re-dials.

/// The first tick behind the last word of a silent computer in which its realm can go to another one: its lease (40 ticks), the
/// longest time for which it goes on with no answer (100 ticks), and some ticks for the new computer's start.
const ITS_REALM_IS_FREE: u64 = 148;

/// The ticks from the realm's start on its new computer until the lines stand again, in the usual story: the thing has its way
/// behind it by then.
const THE_LINES_STAND_AGAIN: u64 = 40;

/// The most ticks from the realm's start on its new computer until the thing is there alone and no hand-over is open: the time
/// before the heal, and forty ticks more. Behind the heal the old computer asks for its realm at once and drops what it had at the
/// answer, some ten ticks.
const FOLLOWED: u64 = THE_LINES_STAND_AGAIN + 40;

/// The ticks between two deadlines of a hand-over. A word of the old computer that comes between the realm's move and the next
/// deadline finds a hand-over that still names it.
const A_DEADLINE: u64 = 8;

/// When a realm goes on with its new computer: how many ticks behind [`ITS_REALM_IS_FREE`] that computer starts, and how many
/// ticks behind the realm's start there the lines stand again.
#[derive(Clone, Copy)]
struct GoesOn {
    later: u64,
    heals_at: u64,
}

impl GoesOn {
    /// The usual story: at once, and the lines stand again when the thing has its way behind it.
    const USUAL: GoesOn = GoesOn::healed_at(THE_LINES_STAND_AGAIN);

    /// At once, and the lines stand again `heals_at` ticks behind the realm's start.
    const fn healed_at(heals_at: u64) -> GoesOn {
        GoesOn { later: 0, heals_at }
    }
}

impl CutCrate {
    /// The crate flies to the edge, and every line of the computer of the realm that it ENTERS breaks in the tick in which that
    /// computer holds it: as an arrival, or as its own where the promote came (`promoted`). That realm, `enters`, goes to the
    /// spare computer as `when` says, up to the tick before the heal. Where the crate lies in the realm's own file
    /// (`in_its_file`), the spare computer reads it there: it came to rest before the cable broke.
    fn its_next_realm_goes_on(
        &mut self,
        enters: RealmId,
        promoted: bool,
        when: GoesOn,
        in_its_file: bool,
    ) {
        let dest = self.way.dest;
        let _ = self.until("arrives", 400, |run| {
            let status = run.status_on(dest);
            status.is_some_and(|is| is.is_held() | !promoted)
        });
        self.silent = dest;
        self.cut(dest, true);
        let free = ITS_REALM_IS_FREE + when.later;
        let _ = self.until("its realm is free", free, |_| false);
        goes_to_the_spare(
            &mut self.run.topo,
            &self.fabric,
            dest,
            enters,
            forest_of(enters),
        );
        if in_its_file {
            let file = self.the_realms_file_with_the_crate(dest);
            world_of(&mut self.run.topo, SPARE).insert_resource(file);
        }
        self.it_lives_on_the_spare(enters, when.heals_at);
    }

    /// The realm's own file, with the crate at rest where the computer `node` has it, in the stay that its last hand-over began.
    fn the_realms_file_with_the_crate(
        &mut self,
        node: NodeId,
    ) -> vd_sim::stub::exterior::RealmStore {
        use vd_sim::io::Store as _;
        use vd_sim::stub::built_store::{StoredRest, encode_rest, rest_key};
        let thing = self.run.thing;
        let world = world_of(&mut self.run.topo, node);
        let book = world.resource::<vd_sim::stub::OwnedTransients>();
        let crate_there = *book
            .0
            .get(&thing)
            .expect("the fixture: that computer has the crate");
        let row = StoredRest {
            thing,
            pose: StampedPose {
                vel: DVec3::ZERO,
                ..crate_there.pose
            },
            stay: crate_there.stay,
            patches: Vec::new(),
        };
        let mut file = MemStore::new();
        file.put(&rest_key(thing), &vd_sim::io::bytes(encode_rest(&row)));
        file.commit();
        vd_sim::stub::exterior::RealmStore(Some(Box::new(file)))
    }
}

/// ★ G-FOLLOWS 4 for a crate on `way` into the realm `enters`, which goes on with its new computer as `when` says. Required: at
/// each tick some computer has a copy of the crate; never do two computers step it; within
/// [`FOLLOWED`] ticks of that start it is free on the realm's new computer alone and no hand-over is open, and so it stays; and
/// nothing is counted as lost.
///
/// **Example.** A crate flies out of System 7 into the galaxy, and the galaxy's computer loses its cable when it takes the crate.
/// Another computer runs the galaxy. System 7 gives the crate to that computer. Before, the old computer took the crate again
/// behind the heal, for a realm that it did not have, and nobody moved it any more. (★ The rig moves the realm by hand, seven
/// seconds behind the last word. The game moves it later, and a hand-over gives the crate up first today: D-PHYS-1 (oooo).)
///
/// PREDICTED with the rule off: FAILS in each case: the crate ends on the old computer, or it is nowhere.
fn a_crate_follows_its_realm(label: &str, seed: u64, way: CrateWay, enters: RealmId, when: GoesOn) {
    let GoesOn { later, heals_at } = when;
    for promoted in [false, true] {
        let label = &format!(
            "{label}, moved {later} ticks later, healed {heals_at} ticks behind the move, its promote came: {promoted}"
        );
        let mut cell = CutCrate::on(seed + u64::from(promoted), way);
        cell.its_next_realm_goes_on(enters, promoted, when, false);
        let (settled, lost) = cell.heals(label, SPARE, 0);
        assert!(
            settled.is_some_and(|ticks| heals_at + ticks <= FOLLOWED),
            "[{label}] the crate is on the realm's new computer {settled:?} ticks behind the heal"
        );
        assert_eq!(lost, 0, "[{label}] the crates counted as lost");
    }
}

/// ★ G-FOLLOWS 4, A CRATE THAT CAME TO REST. It lies in the realm's own file, and the realm's new computer reads it there. Required:
/// as above, and the crate is there once, at rest where it lay: the copy that the last realm still had is gone.
///
/// **Example.** A crate fell from a ship onto the planet and came to rest, and then the planet's cable broke. The planet's new
/// computer has the crate from the planet's file, and the ship's copy goes.
///
/// PREDICTED with the rule off: FAILS. ★ FAILED AS WRITTEN: it PASSES there, because the old computer's late word "it lives here"
/// ends the hand-over, and the file has the crate. It guards the rule's form: where the source keeps the crate because its next
/// realm went to another computer, the crate is there twice.
fn a_crate_at_rest_is_there_once(label: &str, seed: u64, way: CrateWay, enters: RealmId) {
    let mut cell = CutCrate::on(seed, way);
    cell.its_next_realm_goes_on(enters, true, GoesOn::USUAL, true);
    let thing = cell.run.thing;
    let world = world_of(&mut cell.run.topo, SPARE);
    let book = world.resource::<vd_sim::stub::OwnedTransients>();
    let is_at_rest = book.1.get(&thing).is_some();
    assert!(
        is_at_rest,
        "[{label}] the new computer read the crate from the realm's file"
    );
    let (settled, lost) = cell.heals(label, SPARE, 0);
    assert_eq!(
        (settled.is_some(), lost),
        (true, 0),
        "[{label}] (it is there once, counted as lost)"
    );
}

#[test]
fn g_follows_4_a_crate_that_rests_in_the_galaxy_is_there_once() {
    a_crate_at_rest_is_there_once(
        "G-FOLLOWS 4, a crate at rest, out",
        0x0051_9E70,
        crate_out(),
        galaxy(),
    );
}

#[test]
fn g_follows_4_a_crate_that_rests_in_a_star_system_is_there_once() {
    a_crate_at_rest_is_there_once(
        "G-FOLLOWS 4, a crate at rest, in",
        0x0051_9E71,
        crate_in(),
        SYSTEM,
    );
}

/// ★ G-FOLLOWS 4, THE OLD COMPUTER'S LATE WORDS. The lines stand again in each tick from the realm's start on its new computer to
/// the next deadline of the hand-over, so each word that the old computer said into the broken cable comes while the hand-over
/// still names it. Required: as above, in each of these ticks.
///
/// PREDICTED with the rule off: FAILS; with the address alone and each word counted: FAILS where the crate's promote came (the old
/// computer's "it lives here" ends the hand-over, and then it drops the crate).
#[test]
fn g_follows_4_the_old_computers_late_words_move_no_crate() {
    for at in 0..=A_DEADLINE {
        let when = GoesOn::healed_at(at);
        let label = "G-FOLLOWS 4, late words, a crate out";
        a_crate_follows_its_realm(label, 0x0051_9E80 + 2 * at, crate_out(), galaxy(), when);
        let label = "G-FOLLOWS 4, late words, a crate in";
        a_crate_follows_its_realm(label, 0x0051_9EA0 + 2 * at, crate_in(), SYSTEM, when);
    }
}

#[test]
fn g_follows_4_the_old_computers_late_words_move_no_player() {
    for at in 0..=A_DEADLINE {
        let when = GoesOn::healed_at(at);
        let label = "G-FOLLOWS 4, late words, a player out of System 7";
        for (acked, seed) in [(false, 0x0051_9EC0 + at), (true, 0x0051_9ED0 + at)] {
            let forest = forest_of(galaxy());
            a_thing_follows_its_realm(label, flies_out_of_system_7, seed, (acked, when), forest);
        }
    }
}

/// ★ G-FOLLOWS 4, IN EACH TICK BETWEEN TWO DEADLINES (ADDED: the late words above met one tick of the hand-over's deadline alone,
/// and a word that comes before it was not seen there). The lines stand again in the tick in which the realm starts on its new
/// computer, and that start moves over the ticks between two deadlines. So the old computer's words come from one to eight ticks
/// before the next deadline. Required: as above.
///
/// **Example.** A picture of the galaxy waited on the broken cable, and it reaches the player's gateway before the next deadline.
/// The player is at System 7's edge again at that deadline.
///
/// PREDICTED for a player with the gateway's word counted from each computer, and for a ship with the promote's acknowledgement
/// counted from each one: FAILS at (2) where the deadline comes behind that word: no hand-over is open, and the record names the
/// old computer.
#[test]
fn g_follows_4_a_late_word_in_each_tick_before_a_deadline_moves_no_crate() {
    for later in 1..A_DEADLINE {
        let when = GoesOn { later, heals_at: 0 };
        let label = "G-FOLLOWS 4, each tick, a crate out";
        a_crate_follows_its_realm(label, 0x0051_A000 + 2 * later, crate_out(), galaxy(), when);
        let label = "G-FOLLOWS 4, each tick, a crate in";
        a_crate_follows_its_realm(label, 0x0051_A010 + 2 * later, crate_in(), SYSTEM, when);
    }
}

#[test]
fn g_follows_4_a_late_word_in_each_tick_before_a_deadline_moves_no_player() {
    for later in 1..A_DEADLINE {
        let when = (true, GoesOn { later, heals_at: 0 });
        let label = "G-FOLLOWS 4, each tick, a player out of System 7";
        let forest = forest_of(galaxy());
        a_thing_follows_its_realm(
            label,
            flies_out_of_system_7,
            0x0051_A020 + later,
            when,
            forest,
        );
        let label = "G-FOLLOWS 4, each tick, a player out of the planet";
        let forest = the_planets_star_system();
        a_thing_follows_its_realm(
            label,
            flies_out_of_planet_7,
            0x0051_A030 + later,
            when,
            forest,
        );
    }
}

#[test]
fn g_follows_4_a_late_word_in_each_tick_before_a_deadline_moves_no_ship() {
    for later in 1..A_DEADLINE {
        let when = (false, GoesOn { later, heals_at: 0 });
        let label = "G-FOLLOWS 4, each tick, a ship out of System 7";
        let forest = forest_with(galaxy(), 60.0);
        let leaves = a_ship_flies_out_of_system_7;
        a_thing_follows_its_realm(label, leaves, 0x0051_A040 + later, when, forest);
        let label = "G-FOLLOWS 4, each tick, a ship into System 7";
        let forest = forest_with(SYSTEM, 60.0);
        let leaves = a_ship_flies_into_system_7;
        a_thing_follows_its_realm(label, leaves, 0x0051_A050 + later, when, forest);
    }
}

/// What a new computer of System 7 knows in the planet's rig.
fn the_planets_star_system() -> vd_sim::stub::RealmRegions {
    let known = vd_tests::rigs::planet_in_system_forest_at(PLANET_AT_M);
    vd_sim::stub::RealmRegions::new(known).with_own_realm(SYSTEM)
}

#[test]
fn g_follows_4_a_crate_leaves_a_star_system_while_the_galaxy_goes_to_another_computer() {
    a_crate_follows_its_realm(
        "G-FOLLOWS 4, a crate out",
        0x0051_9E00,
        crate_out(),
        galaxy(),
        GoesOn::USUAL,
    );
}

#[test]
fn g_follows_4_a_crate_enters_a_star_system_that_goes_to_another_computer() {
    a_crate_follows_its_realm(
        "G-FOLLOWS 4, a crate in",
        0x0051_9E10,
        crate_in(),
        SYSTEM,
        GoesOn::USUAL,
    );
}

impl Leaver {
    /// The living computers that move the thing now: each one that holds it and whose realm is not paused.
    fn moved_by(&mut self) -> Vec<NodeId> {
        let holds: Vec<NodeId> = self
            .live_shards()
            .into_iter()
            .filter(|node| self.holds_on(*node))
            .collect();
        let topo = &mut self.topo;
        let moves = holds.into_iter().filter(|node| {
            let pause = world_of(topo, *node).resource::<vd_sim::stub::pause::RealmPause>();
            !pause.is_paused()
        });
        moves.collect()
    }

    /// The thing is in its next realm with no hand-over open, and it turns round there: that realm is its home now.
    fn turns_round_in_its_next_realm(mut self) -> Leaver {
        let far = self.far.node;
        let there = self.until(1_200, |run| run.is_settled_at(far));
        assert!(there.is_some(), "the fixture: the thing is over the edge");
        self.stick.set(-1);
        Leaver {
            home: self.far,
            far: self.home,
            ..self
        }
    }
}

/// ★ G-FOLLOWS 4 for the player or the ship that `leaves` sends over an edge, into a realm whose computer loses every line behind
/// the commit: in the tick in which the promote goes out, or (`acked`) in the tick in which its acknowledgement is known and no
/// picture of that realm came. The realm goes on with its new computer as `when` says, and `forest` is what that computer knows.
/// Required:
/// (1) never do two computers move the thing;
/// (2) within [`FOLLOWED`] ticks of that start it is on the realm's new computer alone and no hand-over is open;
/// (3) a player's stick stops them there.
///
/// **Example.** A player flies out of System 7 into the galaxy, and the galaxy's computer loses its cable. Thirteen seconds later
/// another computer runs the galaxy. The player is at System 7's edge again, with their stick held outward, and flies over it.
/// Before, the player was nowhere for good: the old computer took nobody for a realm that it did not have.
///
/// PREDICTED with the rule off: FAILS at (2) in each case.
fn a_thing_follows_its_realm(
    label: &str,
    leaves: fn(u64) -> Leaver,
    seed: u64,
    (acked, when): (bool, GoesOn),
    forest: vd_sim::stub::RealmRegions,
) {
    let GoesOn { later, heals_at } = when;
    let label = &format!(
        "{label}, moved {later} ticks later, healed {heals_at} ticks behind the move, acknowledged: {acked}"
    );
    let mut run = leaves(seed);
    let (home, far) = (run.home.node, run.far);
    let (committed, _) = run.fly_to_the_commit();
    hold_link(&run.fabric, far.node, GATEWAY, acked);
    let waits = if acked {
        "promote_acked: true"
    } else {
        "Promoting"
    };
    let ordered = run.until(60, |run| a_saga_in(&mut run.topo, waits));
    let open = saga_states(&mut run.topo);
    cut_off(&run.fabric, far.node, true);
    let twice = std::cell::Cell::new(0_u64);
    let watch = |run: &mut Leaver, max: u64, over: &dyn Fn(&mut Leaver) -> bool| {
        run.until(max, |run| {
            twice.set(twice.get() + u64::from(run.moved_by().len() > 1));
            over(run)
        })
    };
    let _ = watch(&mut run, ITS_REALM_IS_FREE + later, &|_| false);
    goes_to_the_spare(&mut run.topo, &run.fabric, far.node, far.realm, forest);
    run.shards.push(SPARE);
    let lives = watch(&mut run, 200, &|run| {
        is_with_the_spare(&mut run.topo, far.realm)
    });
    let mut there = None;
    for n in 1..=heals_at {
        let _ = watch(&mut run, 1, &|_| false);
        there = there.or(run.moved_by().contains(&SPARE).then_some(n));
    }
    cut_off(&run.fabric, far.node, false);
    let settled = watch(&mut run, 400, &|run| run.is_settled_at(SPARE));
    let head = head_of(&mut run.topo, run.key).map(|r| (r.authority.node(), r.fence));
    let left_open = saga_states(&mut run.topo);
    let stops = match (run.key, settled) {
        (DirectoryKey::Entity(_), Some(_)) => run.stick_to(0, SPARE, DVec3::Z, 0.0),
        _ => settled,
    };
    println!(
        "[{label}] reading: from {home:?}, over the edge after {committed:?} ticks, the promote {ordered:?} ticks later {open:?}; \
         the realm lives on the new computer {lives:?} ticks behind its lease's end, and the thing is there {there:?} ticks later; \
         behind the heal settled after {settled:?}; the record names {head:?}, open {left_open:?}; moved by two at {} ticks; the \
         stick stops it after {stops:?}",
        twice.get(),
    );
    assert!(
        committed.is_some() & ordered.is_some() & lives.is_some(),
        "[{label}] the fixture: over the edge {committed:?}, ordered {ordered:?}, the realm's new computer {lives:?}"
    );
    assert_eq!(
        twice.get(),
        0,
        "[{label}] (1) the ticks in which two computers moved the thing"
    );
    assert!(
        settled.is_some_and(|ticks| heals_at + ticks <= FOLLOWED),
        "[{label}] (2) the thing is on the realm's new computer {settled:?} ticks behind the heal; the record names {head:?}, open \
         {left_open:?}"
    );
    assert!(stops.is_some(), "[{label}] (3) the stick stops the player");
}

/// A player who flies out of System 7 into the galaxy, with the shipped lease times and a spare computer.
fn flies_out_of_system_7(seed: u64) -> Leaver {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(leases));
    let run = a_player_in_system_7_on(fabric, cluster, 20.0, false);
    run.stick.set(1);
    run
}

/// A player who flies from the galaxy into System 7.
fn flies_into_system_7(seed: u64) -> Leaver {
    flies_out_of_system_7(seed).turns_round_in_its_next_realm()
}

/// A player who flies out of the planet's realm into its star system (HR4: the second pair of realms).
fn flies_out_of_planet_7(seed: u64) -> Leaver {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = p2_cluster_planet_in_system_d3(&fabric, 8, &[SPARE], Some(leases));
    let run = a_player_in_planet_7(fabric, cluster);
    run.stick.set(1);
    run
}

/// A ship that its pilot flies out of System 7.
fn a_ship_flies_out_of_system_7(seed: u64) -> Leaver {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(leases));
    let (topo, stick, _pilot) = a_piloted_hull_on(&fabric, cluster);
    a_hull_on_its_way(fabric, topo, stick)
}

/// A ship that its pilot flies from the galaxy into System 7.
fn a_ship_flies_into_system_7(seed: u64) -> Leaver {
    a_ship_flies_out_of_system_7(seed).turns_round_in_its_next_realm()
}

#[test]
fn g_follows_4_a_player_leaves_a_star_system_while_the_galaxy_goes_to_another_computer() {
    let label = "G-FOLLOWS 4, a player out of System 7";
    for (seed, acked) in [(0x0051_9E20, false), (0x0051_9E21, true)] {
        let when = (acked, GoesOn::USUAL);
        a_thing_follows_its_realm(
            label,
            flies_out_of_system_7,
            seed,
            when,
            forest_of(galaxy()),
        );
    }
}

#[test]
fn g_follows_4_a_player_enters_a_star_system_that_goes_to_another_computer() {
    let label = "G-FOLLOWS 4, a player into System 7";
    for (seed, acked) in [(0x0051_9E30, false), (0x0051_9E31, true)] {
        let when = (acked, GoesOn::USUAL);
        a_thing_follows_its_realm(label, flies_into_system_7, seed, when, forest_of(SYSTEM));
    }
}

#[test]
fn g_follows_4_a_player_leaves_a_planet_whose_star_system_goes_to_another_computer() {
    let label = "G-FOLLOWS 4, a player out of the planet";
    for (seed, acked) in [(0x0051_9E40, false), (0x0051_9E41, true)] {
        let when = (acked, GoesOn::USUAL);
        let forest = the_planets_star_system();
        a_thing_follows_its_realm(label, flies_out_of_planet_7, seed, when, forest);
    }
}

#[test]
fn g_follows_4_a_ship_leaves_a_star_system_while_the_galaxy_goes_to_another_computer() {
    let label = "G-FOLLOWS 4, a ship out of System 7";
    let forest = forest_with(galaxy(), 60.0);
    let when = (false, GoesOn::USUAL);
    a_thing_follows_its_realm(
        label,
        a_ship_flies_out_of_system_7,
        0x0051_9E50,
        when,
        forest,
    );
}

#[test]
fn g_follows_4_a_ship_enters_a_star_system_that_goes_to_another_computer() {
    let label = "G-FOLLOWS 4, a ship into System 7";
    let forest = forest_with(SYSTEM, 60.0);
    let when = (false, GoesOn::USUAL);
    a_thing_follows_its_realm(label, a_ship_flies_into_system_7, 0x0051_9E60, when, forest);
}

// ── ★ G-ONE-WAY-HEAL (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5): A LEASE IS AS OLD AS ITS RECORD SAYS ────────
//
// Each way between two computers is a line of its own, so behind a cut one of them heals first. A realm's computer loses every line,
// and the realm goes to another computer. Then the way TOWARD the old computer heals alone, and it brings what waited there: an
// answer from before the cut, which says "the realm is yours".

/// For how long the way back to the old computer is whole and its own words do not go through: three seconds, the time for which a
/// computer goes on behind an answer that it believes.
const ONE_WAY_TICKS: u64 = 60;

/// For how long the two computers are watched behind the heal of both ways.
const BOTH_WAYS_TICKS: u64 = 100;

/// Whether the computer `node` holds the lease of its realm.
fn holds_its_realm(topo: &mut Topology, node: NodeId) -> bool {
    let authority = world_of(topo, node).resource::<vd_sim::stub::RealmAuthority>();
    authority.0.is_some()
}

/// What two computers did with one realm behind a heal or a stand: in how many ticks both held it, in how many of them the old one still
/// moved the thing in it, and how many answers the old one found too old.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TwoHolders {
    both: u64,
    moved: u64,
    old_answers: u64,
}

impl Leaver {
    /// The realm of this run's home goes to the spare computer, which starts now and knows `forest`, and it lives there.
    fn its_realm_lives_on_the_spare(&mut self, forest: vd_sim::stub::RealmRegions) {
        let (node, realm) = (self.home.node, self.home.realm);
        goes_to_the_spare(&mut self.topo, &self.fabric, node, realm, forest);
        let lives = self.until(200, |run| {
            is_with_the_spare(&mut run.topo, realm) & holds_its_realm(&mut run.topo, SPARE)
        });
        assert!(
            lives.is_some(),
            "the fixture: the realm lives on the spare computer"
        );
    }

    /// The next tick, and what the old computer and the spare one do with the realm in it.
    fn notes_two_holders(&mut self, so_far: &mut TwoHolders) {
        let (node, thing) = (self.home.node, self.thing);
        let _ = self.until(1, |_| false);
        let two = holds_its_realm(&mut self.topo, node) & holds_its_realm(&mut self.topo, SPARE);
        so_far.both += u64::from(two);
        so_far.moved += u64::from(simulates_on(&mut self.topo, node, thing));
        so_far.old_answers = stats(&mut self.topo, node).realm_heads_too_old;
    }

    /// The process of the realm's computer dies, and a new one with its number starts five ticks later.
    fn its_computer_starts_again(&mut self) {
        let node = self.home.node;
        let boot = boot_of(&mut self.topo, node);
        self.fabric.crash(node);
        let _ = self.until(5, |_| false);
        starts_with(&mut self.topo, &self.fabric, node, boot);
    }
}

/// ★ G-ONE-WAY-HEAL for the realm of `run`'s home. Its computer is cut off `phase` ticks behind the rig's start, the realm goes to the
/// spare computer, and the way toward the old one heals alone; where `reborn` says so, the old computer lost its power in the cut and
/// starts again under its old number before that. At the end the spare one holds the realm, and the old one, where it lived through the
/// cut, heard so.
fn the_way_back_heals_alone(
    mut run: Leaver,
    phase: u64,
    reborn: bool,
    forest: vd_sim::stub::RealmRegions,
) -> TwoHolders {
    let node = run.home.node;
    let _ = run.until(phase, |_| false);
    cut_off(&run.fabric, node, true);
    let _ = run.until(ITS_REALM_IS_FREE, |_| false);
    run.its_realm_lives_on_the_spare(forest);
    if reborn {
        run.its_computer_starts_again();
    }
    let mut two = TwoHolders::default();
    for peer in [ORCH, GATEWAY, DEST] {
        hold_link(&run.fabric, peer, node, false);
    }
    for tick in 0..ONE_WAY_TICKS + BOTH_WAYS_TICKS {
        if tick == ONE_WAY_TICKS {
            cut_off(&run.fabric, node, false);
        }
        run.notes_two_holders(&mut two);
    }
    let heard = world_of(&mut run.topo, node)
        .resource::<vd_sim::stub::pause::RealmPause>()
        .is_released();
    let ends = [SPARE, node].map(|node| holds_its_realm(&mut run.topo, node));
    assert_eq!(
        (ends, heard),
        ([true, false], !reborn),
        "(the spare holds the realm at the end and the old one does not; the old one, where it lived, heard so)"
    );
    two
}

/// ★ G-ONE-WAY-HEAL, on two shard kinds, with the shipped lease times: the cut begins in each tick of the realm's beat, so the answer of
/// that beat is on its way at some of them. Required, exact:
/// - at no tick do both computers hold the realm, and at none does the old one move the thing that rests there;
/// - (ADDED with the causes' clock) in one story at least an old answer came, and the old computer found it too old. So the story is
///   the one that the rule is for;
/// - (b) (ADDED) the same where the old computer lost its power in the cut and starts again under its old number. Four old words of the
///   universe's clock come to it with the old answer, and by them the answer would be fresh.
///
/// **Example.** The planet's cable breaks while the orchestrator says "the planet is yours". Thirteen seconds later another computer
/// runs the planet. The way toward the old computer heals, and it hears that answer. Before, it believed it, and two planets ran for
/// three seconds.
///
/// PREDICTED before the rule: FAILS at the one to three ticks of the beat in which an answer is on its way: both hold the realm for
/// about 60 ticks. PREDICTED for (b) before the causes' clock: PASSES, because every word of the cut waits, and all of them come in one
/// tick of this network; with four words in the cut and no causes: FAILS.
fn no_old_answer_wakes_the_old_computer(
    label: &str,
    rests: fn(u64) -> Leaver,
    seed: u64,
    forest: fn() -> vd_sim::stub::RealmRegions,
) {
    for reborn in [false, true] {
        let two: Vec<TwoHolders> = (0..10)
            .map(|phase| the_way_back_heals_alone(rests(seed + phase), phase, reborn, forest()))
            .collect();
        println!(
            "[{label}, the old computer starts again: {reborn}] by the tick of the beat: {two:?}"
        );
        let held: Vec<(u64, u64)> = two.iter().map(|two| (two.both, two.moved)).collect();
        assert_eq!(
            held,
            vec![(0, 0); 10],
            "[{label}, the old computer starts again: {reborn}] (ticks in which both hold the realm, ticks in which the old one moves the \
             thing), by the tick of the beat"
        );
        let old: u64 = two.iter().map(|two| two.old_answers).sum();
        assert!(
            old > 0,
            "[{label}, the old computer starts again: {reborn}] the fixture: no old answer came"
        );
    }
}

/// For how long a machine stands in G-FROZEN, in ticks: twelve seconds, longer than the seven for which its realm is not given away.
const FROZEN_TICKS: u64 = 240;

/// ★ G-FROZEN (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5 (d); a reader's finding; written before its run): A MACHINE THAT
/// STOOD LEARNS IT FROM A WORD. The machine of the realm's computer is suspended `phase` ticks behind the rig's start, for twelve
/// seconds, with its lines and its own clock. The realm goes to the spare computer. The machine wakes, and nobody tells its first tick
/// that time passed: its lease looks as young as before. Four old words of the clock wait for it, and the next one is a new word. Required,
/// at each tick of the beat, on two shard kinds:
/// - both computers hold the realm in at most four ticks: the one in which the machine wakes, two in which its acknowledgement goes to the
///   orchestrator and the new word comes, and the one in which it reads that word;
/// - at the end the spare one holds it, and the old one heard so.
///
/// **Example.** The laptop that runs the planet's computer sleeps for twelve seconds and wakes. A fifth of a second later it knows that its
/// lease is old, and it holds the planet no more. Before, it ran the planet until the answer of its next beat, for up to two thirds of a
/// second.
///
/// PREDICTED before the rule: FAILS at five phases of ten or more, with up to 13 ticks.
fn a_machine_that_stood_lets_its_realm_go(
    label: &str,
    rests: fn(u64) -> Leaver,
    seed: u64,
    forest: fn() -> vd_sim::stub::RealmRegions,
) {
    let both: Vec<u64> = (0..10)
        .map(|phase| {
            let mut run = rests(seed + phase);
            let node = run.home.node;
            let _ = run.until(phase, |_| false);
            cut_off(&run.fabric, node, true);
            let ticks = u32::try_from(FROZEN_TICKS).expect("a short stand");
            run.topo.freeze(node, ticks);
            let wakes_at = run.topo.tick().0 + FROZEN_TICKS;
            let _ = run.until(ITS_REALM_IS_FREE, |_| false);
            run.its_realm_lives_on_the_spare(forest());
            let _ = run.until(FROZEN_TICKS, |run| run.topo.tick().0 == wakes_at);
            cut_off(&run.fabric, node, false);
            let mut two = TwoHolders::default();
            for _ in 0..BOTH_WAYS_TICKS {
                run.notes_two_holders(&mut two);
            }
            let pause = world_of(&mut run.topo, node).resource::<vd_sim::stub::pause::RealmPause>();
            let heard = pause.is_released();
            assert_eq!(
                (holds_its_realm(&mut run.topo, SPARE), heard),
                (true, true),
                "[{label}, {phase}] (the spare holds the realm at the end, the old one heard so)"
            );
            two.both
        })
        .collect();
    println!(
        "[{label}] reading, the ticks in which both hold the realm, by the tick of the beat: {both:?}"
    );
    assert!(
        both.iter().all(|ticks| *ticks <= 4),
        "[{label}] the ticks in which both hold the realm, by the tick of the beat: {both:?}"
    );
}

#[test]
fn g_frozen_a_machine_that_stood_lets_its_star_system_go() {
    a_machine_that_stood_lets_its_realm_go(
        "G-FROZEN, a star system",
        rests_in_system_7,
        0x0051_9F20,
        || forest_of(SYSTEM),
    );
}

#[test]
fn g_frozen_a_machine_that_stood_lets_its_planet_go() {
    a_machine_that_stood_lets_its_realm_go(
        "G-FROZEN, a planet",
        rests_in_planet_7,
        0x0051_9F30,
        || {
            let known = vd_tests::rigs::planet_in_system_forest_at(PLANET_AT_M);
            vd_sim::stub::RealmRegions::new(known).with_own_realm(PLANET)
        },
    );
}

/// For how long a computer hangs in G-HANG-BACK, in ticks: four and a half seconds, longer than the three for which a holder goes on, and
/// shorter than the five behind which its links are given up.
const HUNG_TICKS: u32 = 90;

/// ★ G-HANG-BACK (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5 (e) and (f); a reader's finding; written before its run): HOW SOON
/// A COMPUTER IS BACK BEHIND A HANG. A player stands in the realm, with the shipped lease times, and one computer hangs for four and a half
/// seconds from each tick of its beat on: the gateway, or the realm's own one. Required, exact, on two shard kinds: the gateway takes its
/// player up again two ticks behind its first one, and so does the realm behind its computer's first one. (★ RESTATED by F8-17b, rule (m): a
/// beat was a number of the computer's ticks, so the realm lived again three ticks behind the first one, and two only where that one was a beat, in the
/// last story of ten. By its own time the hang covers nine beats, so the first tick says the two words in each story.)
///
/// **Example.** The gateway writes a big file for four and a half seconds with 1 000 players logged in, and a tenth of a second later all of
/// them play on. Before, its first answers spoke of the renewal before the file, so the players waited for the gateway's next beat too.
///
/// PREDICTED before the rule: FAILS: the gateway two to twelve ticks by the tick of the beat, the realm six. (The words about the beat are
/// a CORRECTION behind the first run of the rule: this gate asked for three ticks in each story, and FAILED AS WRITTEN in the last one.)
fn a_computer_that_hung_is_back_soon(label: &str, rests: fn(u64) -> Leaver, seed: u64) {
    let back: Vec<[Option<u64>; 2]> = (0..10)
        .map(|phase| {
            let mut run = rests(seed + phase);
            let _ = run.until(phase, |_| false);
            let node = run.home.node;
            let hangs = |run: &mut Leaver, node: NodeId, is_back: fn(&mut Leaver) -> bool| {
                run.topo.hang(node, HUNG_TICKS);
                let _ = run.until(u64::from(HUNG_TICKS) + 1, |_| false);
                assert!(
                    !is_back(run),
                    "[{label}] the fixture: it knows that it hung"
                );
                run.until(60, is_back)
            };
            let gateway = hangs(&mut run, GATEWAY, |run| {
                let gateway = gateway_stats(&mut run.topo);
                gateway.sessions_resumed == gateway.sessions_self_fenced_lapsed
            });
            let _ = run.until(40, |_| false);
            let shard = hangs(&mut run, node, |run| {
                holds_its_realm(&mut run.topo, run.home.node)
            });
            [gateway, shard]
        })
        .collect();
    println!(
        "[{label}] reading, the ticks behind the first tick (the gateway, the realm), by the tick of the beat: {back:?}"
    );
    assert_eq!(
        back,
        vec![[Some(2), Some(2)]; 10],
        "[{label}] the ticks behind the first tick (the gateway, the realm), by the tick of the beat"
    );
}

#[test]
fn g_hang_back_in_a_star_system() {
    a_computer_that_hung_is_back_soon("G-HANG-BACK, a star system", rests_in_system_7, 0x0051_9F40);
}

#[test]
fn g_hang_back_on_a_planet() {
    a_computer_that_hung_is_back_soon("G-HANG-BACK, a planet", rests_in_planet_7, 0x0051_9F50);
}

/// For how long the orchestrator's words do not come to one computer in G-CLOCK-WAITS 5, in ticks: ten seconds.
const NO_WORD_TICKS: u64 = 200;

/// ★ G-CLOCK-WAITS 5, THE CLOCK'S WORDS IN A CUT, ON THE REAL PATH (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-5 (a); written
/// before its run). The way from the orchestrator to the realm's computer is out for ten seconds, and that computer's own words go through.
/// Required, on two shard kinds:
/// - no more than four words of the clock wait at the end of the cut (each of them counts 69 bytes);
/// - four ticks behind the heal at most the clock of that computer reads the universe's tick as before the cut: the computer takes the
///   old words in the first one, the orchestrator counts its acknowledgement in the second one, it says its next word in the third one,
///   and that word comes in the fourth. The realm, which paused in the cut, lives again within ten.
///
/// **Example.** The cable toward the planet's computer is out for ten seconds. Behind it four old words of the clock come, and then the newest
/// one. Before, two hundred came, and on a slow line each of them told the planet's computer an older time.
///
/// PREDICTED before the rule: FAILS at the first claim: 200 words wait, 13 800 bytes. (The four ticks are a CORRECTION behind the first run
/// of the rule: this gate asked for three, and FAILED AS WRITTEN. Before the rule it is one, because the newest word waits with the others.)
fn few_words_of_the_clock_wait(label: &str, rests: fn(u64) -> Leaver, seed: u64) {
    let mut run = rests(seed);
    let node = run.home.node;
    let _ = run.until(30, |_| false);
    let late = |run: &mut Leaver| {
        let [ours, theirs] = [ORCH, node].map(|node| {
            let clock = world_of(&mut run.topo, node).resource::<vd_sim::runtime::ClockSample>();
            clock.universe_tick.0
        });
        ours.saturating_sub(theirs)
    };
    let before = late(&mut run);
    hold_link(&run.fabric, ORCH, node, true);
    let _ = run.until(NO_WORD_TICKS, |_| false);
    let waited = run.fabric.waits(ORCH, node, MsgClass::Membership);
    let in_the_cut = (late(&mut run), holds_its_realm(&mut run.topo, node));
    hold_link(&run.fabric, ORCH, node, false);
    let right = run.until(20, |run| late(run) <= before);
    let lives = run.until(20, |run| holds_its_realm(&mut run.topo, run.home.node));
    println!(
        "[{label}] reading: {waited} bytes waited; the clock was {before} ticks late before the cut and {in_the_cut:?} in it (whether the realm \
         lived); right {right:?} ticks behind the heal, and the realm lives {lives:?} ticks later"
    );
    assert!(waited <= 4 * 69, "[{label}] {waited} bytes waited");
    assert!(
        right.is_some_and(|ticks| ticks <= 4),
        "[{label}] the clock is right {right:?} ticks behind the heal"
    );
    assert!(
        !in_the_cut.1 & lives.is_some_and(|ticks| ticks <= 6),
        "[{label}] the realm paused in the cut, and lives {lives:?} ticks behind the right clock"
    );
}

#[test]
fn g_clock_waits_5_toward_a_star_system() {
    few_words_of_the_clock_wait(
        "G-CLOCK-WAITS 5, a star system",
        rests_in_system_7,
        0x0051_9F60,
    );
}

#[test]
fn g_clock_waits_5_toward_a_planet() {
    few_words_of_the_clock_wait("G-CLOCK-WAITS 5, a planet", rests_in_planet_7, 0x0051_9F61);
}

/// A player who stands still in System 7, with the shipped lease times and a spare computer.
fn rests_in_system_7(seed: u64) -> Leaver {
    let run = flies_out_of_system_7(seed);
    run.stick.set(0);
    run
}

/// A player who stands still in the planet's realm.
fn rests_in_planet_7(seed: u64) -> Leaver {
    let run = flies_out_of_planet_7(seed);
    run.stick.set(0);
    run
}

#[test]
fn g_one_way_heal_an_old_answer_wakes_no_star_system() {
    let forest = || forest_of(SYSTEM);
    no_old_answer_wakes_the_old_computer(
        "G-ONE-WAY-HEAL, a star system",
        rests_in_system_7,
        0x0051_9F00,
        forest,
    );
}

#[test]
fn g_one_way_heal_an_old_answer_wakes_no_planet() {
    let forest = || {
        let known = vd_tests::rigs::planet_in_system_forest_at(PLANET_AT_M);
        vd_sim::stub::RealmRegions::new(known).with_own_realm(PLANET)
    };
    no_old_answer_wakes_the_old_computer(
        "G-ONE-WAY-HEAL, a planet",
        rests_in_planet_7,
        0x0051_9F10,
        forest,
    );
}

// ── ★ G-ASKED 4 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-10): AN OLD REQUEST BEHIND A CUT ───────────────────
//
// A thing leaves its realm while the line between that realm's computer and the orchestrator is cut, both ways. The words about
// its hand-over wait on the line and pass each other at the heal. Behind the heal the realm's computer hangs for a second from
// the tick on in which the directory names the next computer, so that a thing that two computers fly is seen.

/// The two stories of a cut.
#[derive(Clone, Copy, Debug)]
enum Asks {
    /// The hand-over began, and the orchestrator aborted it because no flush came. The realm's computer asked once more
    /// before it heard so. At the heal the abort and that request pass each other.
    AgainBehindAnAbort,
    /// The request never arrived. The thing turned back, so its realm took the request back; then the thing left once more,
    /// and its realm asked anew. At the heal both requests arrive. (Only the way to the orchestrator is cut: a realm that
    /// hears no clock for 57 ticks stands still, so with both ways cut nothing turns back and leaves again. ★ CORRECTED after
    /// the first run, which cut both.)
    AnewBehindATurn,
}

/// How long the last computer hangs from the tick on in which the directory names the next one, in ticks.
const LAST_COMPUTER_HANGS: u32 = 20;

/// The most ticks from the heal until the thing is over the edge and its hand-over ended: the refusal of the old hand-over
/// (about 9 for a player, whose stick is cut first), the abort's reply (at each eighth tick), a whole hand-over (about 12), and
/// the hang.
const OVER_BEHIND_AN_OLD_REQUEST: u64 = 60;

/// The same where the thing's newer request came to the orchestrator while the older hand-over lived: it is dropped there, and
/// it goes again one life of a request behind its first word (57 ticks). The thing obeys its player until then.
const OVER_BEHIND_A_REQUEST_MADE_ANEW: u64 = 57 + OVER_BEHIND_AN_OLD_REQUEST;

impl Leaver {
    /// Whether the home realm's computer waits for the hand-over of the thing that it asked for.
    fn has_asked(&mut self) -> bool {
        world_of(&mut self.topo, self.home.node)
            .resource::<vd_sim::stub::RequestInFlight>()
            .0
            .contains_key(&self.thing)
    }

    /// Whether the home realm's computer moves the thing by the thing's own push: a player by its stick, a hull by its
    /// pilot's. A thing whose record left here goes on as the record says and does not obey.
    fn obeys_at_home(&mut self) -> bool {
        let (node, thing) = (self.home.node, self.thing);
        let world = world_of(&mut self.topo, node);
        let hulls = world.resource::<vd_sim::stub::authored::MovingChildren>();
        let hull = RealmId::Ship(thing);
        let flies = hulls.moves(hull) & !hulls.is_held(hull);
        let left = world
            .resource::<vd_sim::stub::Dots>()
            .0
            .copies_of(thing)
            .any(|(_, dot)| dot.walker.is_some_and(|walker| walker.hands_over.is_some()));
        flies | (simulates_on(&mut self.topo, node, thing) & !left)
    }

    /// The line between the home realm's computer and the orchestrator is cut, both ways, or whole again.
    fn cut_from_the_orchestrator(&self, is_cut: bool) {
        hold_link(&self.fabric, self.home.node, ORCH, is_cut);
        hold_link(&self.fabric, ORCH, self.home.node, is_cut);
    }
}

/// One tape of G-ASKED 4: the thing that `leaves` flies meets the story `asks`. Required: in no tick the directory names the
/// next computer while the last one still flies the thing by its own push; and the thing is over the edge, its hand-over ended,
/// within [`OVER_BEHIND_AN_OLD_REQUEST`] ticks of the heal, or [`OVER_BEHIND_A_REQUEST_MADE_ANEW`]. In the first story one
/// hand-over begins behind the heal, the one that the realm asks for under its next number.
///
/// **Example.** A pilot flies a ship out of System 7 behind a broken cable. When the cable is whole again, the ship goes into the
/// galaxy once. Before, the galaxy flew it from its record, and System 7's computer flew it on by the pilot's stick.
///
/// PREDICTED on the text before the rule: FAILS in both stories for each thing: the last computer flies it by its own push for
/// about 20 ticks behind the commit (its hang).
fn an_old_request_takes_nothing(
    label: &str,
    leaves: fn(FaultFabric) -> Leaver,
    seed: u64,
    asks: Asks,
) {
    let label = &format!("{label}, {asks:?}");
    let mut run = leaves(FaultFabric::with_lane_order(seed, 2));
    let (home, far) = (run.home.node, run.far.node);
    let first = run.until(1_200, Leaver::has_asked);
    let (before, again) = match asks {
        Asks::AgainBehindAnAbort => {
            let began = run.until(40, |run| live_sagas(&mut run.topo) == 1);
            run.cut_from_the_orchestrator(true);
            let aborted = run.until(100, |run| live_sagas(&mut run.topo) == 0);
            let said = stats(&mut run.topo, home).crossings_redriven;
            let again = run.until(100, |run| {
                stats(&mut run.topo, run.home.node).crossings_redriven > said
            });
            (
                began.zip(aborted).map(|(began, aborted)| began + aborted),
                again,
            )
        }
        Asks::AnewBehindATurn => {
            hold_link(&run.fabric, home, ORCH, true);
            run.stick.set(-1);
            let back = run.until(400, |run| {
                stats(&mut run.topo, run.home.node).crossings_taken_back == 1
            });
            run.stick.set(1);
            (back, run.until(400, Leaver::has_asked))
        }
    };
    assert!(
        first.is_some() & before.is_some() & again.is_some(),
        "[{label}] the story: asked {first:?}, then {before:?}, once more {again:?}",
    );
    let began = begun(&mut run.topo);
    run.cut_from_the_orchestrator(false);
    let (mut flown_twice, mut named, mut over) = (0_u64, None, None);
    for n in 1..=300 {
        let _ = run.until(1, |_| false);
        let holder = head_of(&mut run.topo, run.key).map(|record| record.authority.node());
        let is_far = holder == Some(far);
        if is_far & named.is_none() {
            named = Some(n);
            run.topo.hang(home, LAST_COMPUTER_HANGS);
        }
        flown_twice += u64::from(is_far & run.obeys_at_home());
        if run.is_settled_at(far) {
            over = Some(n);
            break;
        }
    }
    println!(
        "[{label}] asked {first:?}, {before:?}, once more {again:?}; behind the heal: the directory names the next computer \
         {named:?}, over the edge {over:?}, flown twice {flown_twice} ticks, hand-overs that began {}",
        begun(&mut run.topo) - began,
    );
    assert_eq!(
        flown_twice, 0,
        "[{label}] ticks in which the next computer has the thing and the last one flies it by its own push",
    );
    let more = begun(&mut run.topo) - began;
    let (most, at_most) = match asks {
        Asks::AgainBehindAnAbort => (OVER_BEHIND_AN_OLD_REQUEST, 1),
        Asks::AnewBehindATurn => (OVER_BEHIND_A_REQUEST_MADE_ANEW, more),
    };
    assert_eq!(
        more, at_most,
        "[{label}] the hand-overs that began behind the heal"
    );
    assert!(
        over.is_some() & (over <= Some(most)),
        "[{label}] over the edge {over:?} ticks behind the heal, at most {most}",
    );
}

/// The hand-overs of players and hulls that began since the orchestrator's start.
fn begun(topo: &mut Topology) -> u64 {
    let sagas = world_of(topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
    sagas.crossings_started() + sagas.exterior_crossings_started()
}

#[test]
fn g_asked_4_a_player_leaves_a_star_system_behind_its_old_request() {
    let leaves = |fabric| a_player_leaves_system_7_on(fabric, &[]);
    for (seed, asks) in [
        (0x0051_9B00, Asks::AgainBehindAnAbort),
        (0x0051_9B01, Asks::AnewBehindATurn),
    ] {
        an_old_request_takes_nothing("G-ASKED 4, a player out of System 7", leaves, seed, asks);
    }
}

#[test]
fn g_asked_4_a_player_leaves_a_planet_behind_its_old_request() {
    let leaves = |fabric| a_player_leaves_planet_7_on(fabric, &[]);
    for (seed, asks) in [
        (0x0051_9B10, Asks::AgainBehindAnAbort),
        (0x0051_9B11, Asks::AnewBehindATurn),
    ] {
        an_old_request_takes_nothing("G-ASKED 4, a player out of a planet", leaves, seed, asks);
    }
}

#[test]
fn g_asked_4_a_ship_leaves_a_star_system_behind_its_old_request() {
    for (seed, asks) in [
        (0x0051_9B20, Asks::AgainBehindAnAbort),
        (0x0051_9B21, Asks::AnewBehindATurn),
    ] {
        an_old_request_takes_nothing(
            "G-ASKED 4, a ship out of System 7",
            a_hull_leaves_on,
            seed,
            asks,
        );
    }
}

// ── ★ G-BURST b (ADDED by slice 2's part 2g; the step 1 plan's §3.75 item 5): a burst of hand-overs by the shipped path ──
//
// System 7's shell is 60 m: a thing leaves it at 62 m and enters it at 58 m from its centre. 100 crates start at 55 m and
// coast out at 3 m/s, 100 others start in the galaxy at 65 m and coast in at 3 m/s, each in its own direction. So all 200
// meet their edge in the same tick, after 7 m. 900 more crates stand in System 7. The law moves every crate. ★ CORRECTED
// after the first run: with a shell of 20 m the crates that came in left System 7 again on its far side, 314 ticks after
// the start, inside the gate's own rest; 60 m gives them 800 ticks.

/// System 7's shell in the burst, in metres.
const BURST_SHELL_M: f64 = 60.0;
/// The crates that cross out of System 7, and as many that cross into it.
const BURST_EACH_WAY: u32 = 100;
/// The crates that stand in System 7 during the burst.
const BURST_STANDING: u32 = 900;
/// The ticks of the burst that the bit-for-bit clause compares: the flight to the edge takes 47, a hand-over about 12.
const BURST_COMPARED_TICKS: usize = 160;

/// One crate of the burst: where it starts, in the frame of the realm that holds it, and its speed.
#[derive(Clone, Copy)]
struct BurstCrate {
    thing: EntityId,
    from: NodeId,
    to: NodeId,
    place_m: DVec3,
    vel: DVec3,
}

/// The `n`-th crate of the burst: first those that cross out, then those that cross in, then those that stand. The
/// directions lie evenly on a ball, by the golden angle.
fn burst_crate(n: u32) -> BurstCrate {
    let all = 2 * BURST_EACH_WAY + BURST_STANDING;
    let z = 1.0 - (2.0 * f64::from(n) + 1.0) / f64::from(all);
    let turn = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt()) * f64::from(n);
    let flat = (1.0 - z * z).sqrt();
    let way = DVec3::new(flat * turn.cos(), flat * turn.sin(), z);
    let (from, to, out_m, out_mps) = if n < BURST_EACH_WAY {
        (SHARD, GALAXY, BURST_SHELL_M - 5.0, 3.0)
    } else if n < 2 * BURST_EACH_WAY {
        (GALAXY, SHARD, BURST_SHELL_M + 5.0, -3.0)
    } else {
        (SHARD, SHARD, 10.0, 0.0)
    };
    BurstCrate {
        thing: EntityId::pack(
            EntityKind::Debris,
            u32::try_from(SHARD.0).expect("the node id fits"),
            0x0C30,
            n,
        ),
        from,
        to,
        place_m: way * out_m,
        vel: way * out_mps,
    }
}

/// ★ A RUN OF THE BURST: the cluster, what the shards held of the named crates at each tick, the peak of each set, and the
/// first tick at which a crate had no copy or more than one holder.
struct BurstRun {
    topo: Topology,
    store: MemStore,
    held: Vec<Vec<Vec<String>>>,
    peak: HandOverSets,
    broken: Option<String>,
}

/// The larger of two readings of each set.
fn larger(a: &HandOverSets, b: &HandOverSets) -> HandOverSets {
    let each = |a: &[usize], b: &[usize]| -> Vec<usize> {
        a.iter().zip(b).map(|(x, y)| *x.max(y)).collect()
    };
    HandOverSets {
        rows: each(&a.rows, &b.rows),
        kept: each(&a.kept, &b.kept),
        waiting: each(&a.waiting, &b.waiting),
        arriving: each(&a.arriving, &b.arriving),
        departing: each(&a.departing, &b.departing),
        pending_crossings: each(&a.pending_crossings, &b.pending_crossings),
        placing_steps: each(&a.placing_steps, &b.placing_steps),
        live_sagas: a.live_sagas.max(b.live_sagas),
        tokens: a.tokens.max(b.tokens),
    }
}

impl BurstRun {
    /// The hull rig with `crates` in the books of their shards, each at its start.
    fn with(crates: &[BurstCrate]) -> BurstRun {
        let fabric = FaultFabric::new(0x0051_9323, 2);
        let (mut topo, store, _session, _player) =
            boot_hull_cell_with_store(&fabric, &Stick::default(), BURST_SHELL_M, false);
        for c in crates {
            let realm = if c.from == SHARD { SYSTEM } else { galaxy() };
            seed_loose(
                &mut topo,
                c.from,
                realm,
                c.thing,
                frame_of(realm),
                c.place_m,
                c.vel,
            );
        }
        BurstRun {
            topo,
            store,
            held: Vec::new(),
            peak: HandOverSets::nought(HULL_RIG_SHARDS.len()),
            broken: None,
        }
    }

    /// For each crate with a copy at some shard: how many copies it has, and how many of them hold it.
    fn copies(&mut self) -> BTreeMap<EntityId, (usize, usize)> {
        let mut found: BTreeMap<EntityId, (usize, usize)> = BTreeMap::new();
        for node in HULL_RIG_SHARDS {
            let owned = world_of(&mut self.topo, node).resource::<vd_sim::stub::OwnedTransients>();
            for c in (0..2 * BURST_EACH_WAY + BURST_STANDING).map(|n| burst_crate(n).thing) {
                if let Some(copy) = owned.0.get(&c).or_else(|| owned.still().get(&c)) {
                    let entry = found.entry(c).or_default();
                    entry.0 += 1;
                    entry.1 += usize::from(copy.status.is_held());
                }
            }
        }
        found
    }

    /// Step `ticks` ticks on, and read each one: what the shards hold of `named`, the sets, and the copies of `crates`.
    fn step(&mut self, ticks: usize, crates: &[BurstCrate], named: &[BurstCrate]) {
        for _ in 0..ticks {
            tick(&mut self.topo);
            let held = named
                .iter()
                .map(|c| held_of(&mut self.topo, c.thing))
                .collect();
            self.held.push(held);
            let sets = hand_over_sets(&mut self.topo, &HULL_RIG_SHARDS);
            self.peak = larger(&self.peak, &sets);
            let copies = self.copies();
            let wrong = crates
                .iter()
                .map(|c| (c.thing, copies.get(&c.thing).copied().unwrap_or((0, 0))))
                .find(|(_, (copies, holders))| (*copies == 0) | (*holders > 1));
            if let (None, Some((thing, (copies, holders)))) = (&self.broken, wrong) {
                self.broken = Some(format!(
                    "tick {}: {thing} has {copies} copies and {holders} holders",
                    self.held.len(),
                ));
            }
        }
    }
}

/// ★ G-BURST b (rulings PH46 to PH48; the step 1 plan's §3.75 item 5; written before its run): 100 crates coast out of
/// System 7 into the galaxy and 100 others coast from the galaxy into System 7 at once, beside 900 that stand in System 7.
/// Required, exact:
/// (i) at each tick each of the 1 100 crates has a copy at some shard, and none has two holders;
/// (ii) the peaks: 200 live hand-overs, 200 go-tokens, and at each of the two shards 300 rows, 100 copies that wait for
///      their promote and 100 released ones; nothing else of a hand-over;
/// (iii) each crate ends at its far shard, free; after the rows' life nothing of a hand-over is left, also in the
///       orchestrator's store;
/// (iv) the first, the middle and the last crate of each group: what the shards hold of it at each of 160 ticks is bit for
///      bit what they hold of the same crate that crosses alone.
///
/// Predicted: PASS on the code before the index by hand-over and after it.
#[test]
fn g_burst_b_a_hundred_crates_cross_each_way_at_once_beside_nine_hundred() {
    let crates: Vec<BurstCrate> = (0..2 * BURST_EACH_WAY + BURST_STANDING)
        .map(burst_crate)
        .collect();
    let last = BURST_EACH_WAY - 1;
    let named: Vec<BurstCrate> = [0, last / 2, last]
        .into_iter()
        .flat_map(|n| [n, BURST_EACH_WAY + n])
        .map(burst_crate)
        .collect();
    let life = usize::try_from(armed_rows_life_ticks()).expect("the rows' life fits");
    let mut run = BurstRun::with(&crates);
    run.step(
        BURST_COMPARED_TICKS + life + REST_MARGIN_TICKS,
        &crates,
        &named,
    );
    let settled = vd_sim::stub::TransientStatus::Held { outbound: None };
    let mut not_there = Vec::new();
    for c in &crates {
        let at = world_of(&mut run.topo, c.to)
            .resource::<vd_sim::stub::OwnedTransients>()
            .0
            .get(&c.thing)
            .map(|copy| copy.status);
        if at != Some(settled) {
            not_there.push((c.thing, at));
        }
    }
    let left = hand_over_census(&mut run.topo, &HULL_RIG_SHARDS, &run.store);
    println!("[G-BURST b] reading: the peaks {:?}", run.peak);
    let each = BURST_EACH_WAY as usize;
    let two = |n: usize| vec![n, n, 0, 0];
    assert_eq!(run.broken, None, "(i) the first tick that breaks the claim");
    assert_eq!(
        run.peak,
        HandOverSets {
            rows: two(3 * each),
            arriving: two(each),
            departing: two(each),
            live_sagas: 2 * each,
            tokens: 2 * each,
            ..HandOverSets::nought(HULL_RIG_SHARDS.len())
        },
        "(ii) the peaks: System 7, the galaxy, System 8, the hull; the orchestrator",
    );
    assert_eq!(
        (not_there, left),
        (vec![], nothing_left()),
        "(iii) the crates that are not free at their far shard, and what the hand-overs left",
    );
    for (k, c) in named.iter().enumerate() {
        let mut alone = BurstRun::with(std::slice::from_ref(c));
        alone.step(BURST_COMPARED_TICKS, &[*c], std::slice::from_ref(c));
        let differs = (0..BURST_COMPARED_TICKS)
            .find(|n| run.held[*n][k] != alone.held[*n][0])
            .map(|n| (n, run.held[n][k].clone(), alone.held[n][0].clone()));
        assert_eq!(
            differs, None,
            "(iv) {}: the first tick that differs: in the burst, alone",
            c.thing
        );
    }
}

// ── ★ F6-5's RED RUNS (ruling PH68; the step 1 plan's §3.98): the stick's window, the overtaken hand-over, a destination
// that starts again ──
//
// Each cell is written before its first run, with its prediction (the step 1 plan's §3.98 item 1).

/// The clock peers of the hull rig's orchestrator, as its builder gave them: a rebuild reads the same config.
const HULL_RIG_CLOCK_PEERS: [NodeId; 5] = [GATEWAY, SHARD, GALAXY, DEST, HULL_NODE];

/// [`a_player_leaves`] on the shipped mesh (S0's H20: the re-dials, and a process that dies takes its held messages with
/// it), with the orchestrator's store.
fn a_player_leaves_system_7_on_the_mesh(seed: u64) -> (Leaver, MemStore) {
    let redial = mesh_redial_without_leases(RIG_TICK_HZ); // this rig renews no lease (H32)
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, redial);
    let stick = Stick::default();
    let (topo, store, _session, player) = boot_hull_cell_with_store(&fabric, &stick, 20.0, false);
    stick.set(1);
    let run = Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Entity(player),
        thing: player,
        home: FROM_SYSTEM_7,
        far: INTO_THE_GALAXY,
        shards: HULL_RIG_SHARDS.to_vec(),
        trace: Trace::default(),
        most: 0,
    };
    (run, store)
}

/// Whether the state of a live hand-over contains `part`.
fn a_saga_in(topo: &mut Topology, part: &str) -> bool {
    saga_states(topo).iter().any(|state| state.contains(part))
}

/// ★ G-STICK-WINDOW ((wwww); F6-5; the step 1 plan's §3.98; the red run first): a re-home brings the player back to
/// System 7 after the galaxy's picture reached the client. The orchestrator dies 2 ticks after the re-home, and its last
/// messages to the gateway (the player's head and the release) die with it. The restarted orchestrator sends the release
/// again. The claims: (1) the hand-over ends; (2) the one open picture is System 7's, the same subscription as at the
/// start; (3) the stick answers as it did before the player left.
///
/// Example: a player flies from System 7 into the galaxy, and the galaxy's computer dies. The orchestrator brings the
/// player back to System 7, and it dies 2 ticks later. When it starts again, the player sees System 7, and its stick
/// works.
///
/// Predicted on `c19c2eac`: (1) PASSES; (2) and (3) FAIL (the release closes System 7's picture, and the stick goes to
/// the dead galaxy).
#[test]
fn g_stick_window_a_player_keeps_its_stick_when_the_orchestrator_dies_after_the_re_home() {
    let label = "G-STICK-WINDOW";
    let (mut run, store) = a_player_leaves_system_7_on_the_mesh(0x0051_9320);
    let home = run.home.node;
    let (first_pictures, first_chain) = pictures_and_chain(&mut run.topo);
    let (out, stick_before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    let (far, thing) = (run.far.node, run.thing);
    let promoted = run.until(40, |run| simulates_on(&mut run.topo, far, thing));
    // The galaxy's word "promoted" waits on its link; its picture goes to the gateway.
    hold_link(&run.fabric, far, ORCH, true);
    let seen = run.until(100, |run| {
        let (pictures, _) = pictures_and_chain(&mut run.topo);
        pictures
            .iter()
            .any(|(shard, sub)| (*shard == far) & newest_frame_on(&mut run.topo, *sub).is_some())
    });
    run.fabric.kill(far);
    // The re-home commits. From the next tick, the orchestrator's messages to the gateway wait on their link.
    let re_homed = run.until(1_500, |run| a_saga_in(&mut run.topo, "rehome_target: Some"));
    hold_link(&run.fabric, ORCH, GATEWAY, true);
    let releasing = run.until(40, |run| a_saga_in(&mut run.topo, "Releasing"));
    let state_then = saga_states(&mut run.topo);
    // The orchestrator dies, and it starts again from its store 2 ticks later.
    run.fabric.crash(ORCH);
    let _ = run.until(2, |_| false);
    rebuild_orchestrator_as(
        &mut run.topo,
        &run.fabric,
        store,
        HULL_RIG_CLOCK_PEERS.to_vec(),
        &HULL_RIG_SHARDS,
    );
    hold_link(&run.fabric, ORCH, GATEWAY, false);
    let recovered = saga_states(&mut run.topo);
    let ended = run.until(200, |run| live_sagas(&mut run.topo) == 0);
    let _ = run.until(COPY_SETTLE_TICKS as u64, |_| false);
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let head =
        head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence));
    let gateway = gateway_stats(&mut run.topo);
    let stick_after = run.stick_answers(home, out);
    println!(
        "[{label}] reading: the pictures at the start {first_pictures:?}, the chain {first_chain:?}; out after \
         {committed:?} ticks, promoted after {promoted:?} more, the galaxy's picture at the client after {seen:?} more; \
         the re-home committed {re_homed:?} ticks after the death, the hand-over in its release {releasing:?} ticks later \
         ({state_then:?}); after the restart the hand-overs {recovered:?}, all at their end after {ended:?} ticks; the head \
         {head:?}; the pictures {pictures:?}, the chain {chain:?}; heads of the player that moved the session {}, that \
         moved nothing {}; closes of the route's own picture refused {}; the stick before {stick_before:?} and after \
         {stick_after:?}; at most {} live shards simulated the player",
        gateway.player_heads_applied,
        gateway.player_heads_idle,
        gateway.sub_close_refused_authority,
        run.most,
    );
    assert!(
        committed.is_some()
            & promoted.is_some()
            & seen.is_some()
            & re_homed.is_some()
            & releasing.is_some(),
        "[{label}] the fixture: the player leaves, the galaxy promotes it and its picture reaches the client, the re-home \
         commits, and the hand-over enters its release",
    );
    assert!(
        ended.is_some(),
        "[{label}] (1) the hand-over ends within 200 ticks of the restart: {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        pictures, first_pictures,
        "[{label}] (2) the one open picture is System 7's, the same subscription as at the start",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] (3) the stick answers after the restart as it did before the player left",
    );
}

/// Where the player's turn in G-OVERTAKEN (b) ends, along the line of System 8's centre: 3 m outside System 8's shell
/// (z = −2 000 m), past the band of 2 m by which System 8 still holds a point, so the flush of a late copy of the
/// galaxy's request finds the player outside, and that hand-over aborts too. System 7's entry stands at z = −1 993 m.
const OVERTAKEN_TURN_BACK_Z_M: f64 = -1_997.0;

/// How the later hand-over of [`an_overtaken_hand_over`] ends.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Later {
    /// (a) It commits: the player flies on into System 8.
    Commits,
    /// (b) It aborts before any fence moves: the player turns back at the galaxy's ask, and from H2's start the gateway's
    /// link to the orchestrator holds its messages until H2 aborts and the player stands 3 m outside System 8's shell.
    Aborts,
}

/// The realm that `node` asks the orchestrator to hand `thing` to now, if it asks.
fn asks_on(topo: &mut Topology, node: NodeId, thing: EntityId) -> Option<RealmId> {
    world_of(topo, node)
        .resource::<vd_sim::stub::CrossingProgress>()
        .0
        .get(&thing)?
        .latched_crossing
        .map(|request| request.to_realm)
}

/// One change of a run after the later hand-over's end (G-OVERTAKEN): the tick, the thing's head (its holder and
/// fence), and the live hand-overs' states.
type RunChange = (u64, Option<(NodeId, Fence)>, Vec<String>);

/// The player's place and speed along the line of System 8's centre on `node`, in metres and metres a second (the
/// frame's z; System 8's shell stands at z = −2 000 m), if `node` holds it.
fn along_the_line(topo: &mut Topology, node: NodeId, thing: EntityId) -> Option<(f64, f64)> {
    held(topo, node, thing).map(|h| {
        (
            h.pose
                .pos
                .delta_m(LatticePos::ORIGIN, h.pose.frame.tier())
                .z,
            h.pose.vel.z,
        )
    })
}

/// ★ G-OVERTAKEN ((ssss); F6-5; the step 1 plan's §3.98; the red run first): THE OVERTAKEN HAND-OVER. The player stands
/// 3 m inside System 7's shell on the line to System 8's centre (M15's shells). The gateway hears nothing of the galaxy's
/// shard, so the first hand-over (H1, System 7 to the galaxy) commits and waits for its picture. The player flies on, and
/// the second hand-over (H2, the galaxy to System 8) starts while H1 is live: its prepare replaces H1's progress at the
/// gateway (D-23's RACE-1). The claims:
/// - (a) H2 commits: (1) both hand-overs end within 400 ticks of H2's start; (2) the one open picture is System 8's.
/// - (b) H2 aborts: (1) the fixture, the head stays at H1's holder and fence; (2) H1 ends within 200 ticks of H2's end;
///   (3) the one open picture is the galaxy's.
///
/// Example: a player flies through the galaxy into System 8 while the gateway cannot hear the galaxy's computer. The player
/// sees System 8, and no picture of System 7 stays open.
///
/// Predicted on `c19c2eac`: (a) (1) PASSES and (2) FAILS (System 7's picture stays open); (b) (1) holds, (2) and (3) FAIL
/// (H1 waits for ever, and System 7's picture stays open).
///
/// ★ CORRECTED BY F8-16a (rule 8 of the step 1 plan's §3.124 item 3a; NOT PREDICTED BY NAME): the line was cut before H1 began,
/// and a computer that the gateway does not hear gets no player any more, so H1 never committed. Now the line is cut in the
/// tick in which H1's prepare is answered; the claims are the same.
fn an_overtaken_hand_over(label: &str, seed: u64, later: Later) {
    let fabric = FaultFabric::new(seed, 2);
    let stick = Stick::default();
    let (mut topo, _session, subject) =
        boot_hull_cell(&fabric, &stick, M15_SYSTEM_7_SHELL_M, false);
    let key = DirectoryKey::Entity(subject);
    let now = now_on(&mut topo, SHARD);
    with_player(&mut topo, SHARD, subject, |dot| {
        dot.pose = StampedPose::at_rest(
            dot.pose.frame,
            DVec3::new(0.0, 0.0, -(M15_SYSTEM_7_SHELL_M - 3.0)),
            now,
        );
        dot.yaw = 0.0;
        dot.pitch = 0.0;
        dot.prev_offset = dot.pose.pos;
    });
    let (first_pictures, _) = pictures_and_chain(&mut topo);
    stick.set(1);
    // H1: out of System 7 into the galaxy, past its commit. The gateway hears nothing of the galaxy's shard after its answer.
    let _ = step_until(&mut topo, 400, is_past_its_prepare);
    hold_link(&fabric, GALAXY, GATEWAY, true);
    let h1_committed = step_until(&mut topo, 400, |t| {
        entity_head_node(t, subject) == Some(GALAXY)
    });
    let h1_head = head_of(&mut topo, key).map(|record| (record.authority.node(), record.fence));
    let h1: Vec<String> = live_saga_views(&mut topo)
        .into_iter()
        .map(|view| view.transfer)
        .collect();
    // The galaxy asks for System 8 while H1 is live. ★ CORRECTED after the first four runs (the fixture FAILED AS
    // WRITTEN four times): a turn at H2's start, then at the galaxy's ask, did not abort H2, because the flush asks only
    // whether the player is inside System 8's sphere, with no band, and a turn at 2 m/s does not leave it before the
    // freeze; a hold of the galaxy's link to the orchestrator from the ask held the galaxy's request too; and a hold of
    // that link from H2's start held H2's flush, but the freeze held the player's turn and a late copy of the request
    // started a third hand-over that committed. Now in (b) the player turns back at the galaxy's ask, and from H2's
    // start the gateway's link to the orchestrator holds its messages: H2 waits in its prepare and aborts at its
    // deadline, before any fence moves, and its lock refuses each new request until its end. ★ CORRECTED after the
    // fifth, sixth and seventh runs: the abort waits for the gateway's acknowledgement, so H2 keeps its lock until the
    // link is good again; and a late copy of the galaxy's request starts a hand-over after H2's end, whose flush asks only
    // whether System 8 holds the player's place (its shell's band reaches 2 m out). So the link stays held, and H2 keeps
    // its lock, until the player stands 3 m outside System 8's shell; there the stick is let go.
    let asked = step_until(&mut topo, 400, |t| asks_on(t, GALAXY, subject).is_some());
    let at_the_ask = along_the_line(&mut topo, GALAXY, subject);
    if later == Later::Aborts {
        stick.set(-1);
    }
    // H2 starts while H1 is live.
    let h2_started = step_until(&mut topo, 40, |t| {
        live_saga_views(t)
            .iter()
            .any(|view| !h1.contains(&view.transfer))
    });
    if later == Later::Aborts {
        hold_link(&fabric, GATEWAY, ORCH, true);
    }
    let views_then = live_saga_views(&mut topo);
    let h1_live = views_then.iter().any(|view| h1.contains(&view.transfer));
    let h2: Vec<String> = views_then
        .iter()
        .filter(|view| !h1.contains(&view.transfer))
        .map(|view| view.transfer.clone())
        .collect();
    let h2_live = |t: &mut Topology| {
        live_saga_views(t)
            .iter()
            .any(|view| h2.contains(&view.transfer))
    };
    let mut h2_ended = None;
    let mut aborting = None;
    for n in 1..=400_u64 {
        tick(&mut topo);
        let views = live_saga_views(&mut topo);
        let h2_aborts = views
            .iter()
            .any(|view| h2.contains(&view.transfer) & view.state.starts_with("Aborting"));
        aborting = aborting.or(h2_aborts.then_some(n));
        let turned = along_the_line(&mut topo, GALAXY, subject)
            .is_some_and(|(z, _)| z >= OVERTAKEN_TURN_BACK_Z_M);
        if (later == Later::Aborts) & turned {
            stick.set(0);
        }
        if (later == Later::Aborts) & turned & aborting.is_some() {
            hold_link(&fabric, GATEWAY, ORCH, false);
        }
        if !h2_live(&mut topo) {
            h2_ended = Some(n);
            break;
        }
    }
    let head_after_h2 =
        head_of(&mut topo, key).map(|record| (record.authority.node(), record.fence));
    let at_h2_end = along_the_line(&mut topo, GALAXY, subject);
    stick.set(0);
    // The links are good again.
    hold_link(&fabric, GATEWAY, ORCH, false);
    hold_link(&fabric, GALAXY, GATEWAY, false);
    let budget = match later {
        Later::Commits => 400_u64.saturating_sub(h2_ended.unwrap_or(400)),
        Later::Aborts => 200,
    };
    let mut changes: Vec<RunChange> = Vec::new();
    let mut places: Vec<(u64, Option<(f64, f64)>)> = Vec::new();
    let mut all_ended = None;
    for n in 1..=budget {
        tick(&mut topo);
        let head = head_of(&mut topo, key).map(|record| (record.authority.node(), record.fence));
        let states = saga_states(&mut topo);
        if changes.last().is_none_or(|(_, last_head, last_states)| {
            (*last_head != head) | (*last_states != states)
        }) {
            changes.push((n, head, states.clone()));
            places.push((n, along_the_line(&mut topo, GALAXY, subject)));
        }
        if states.is_empty() {
            all_ended = Some(n);
            break;
        }
    }
    let left = saga_states(&mut topo);
    for _ in 0..20 {
        tick(&mut topo);
    }
    let (pictures, chain) = pictures_and_chain(&mut topo);
    let shards: Vec<NodeId> = pictures.iter().map(|(shard, _)| *shard).collect();
    println!(
        "[{label}] reading: {later:?}; the pictures at the start {first_pictures:?}; H1 {h1:?} committed after \
         {h1_committed:?} ticks at {h1_head:?}; the galaxy asked after {asked:?} more; H2 {h2:?} started \
         {h2_started:?} ticks later with H1 live {h1_live} \
         ({:?}); H2 in its abort after {aborting:?} ticks, at its end after {h2_ended:?}, the head then \
         {head_after_h2:?}; the place and speed along the line at the ask {at_the_ask:?}, at H2's end {at_h2_end:?}, at \
         each change {places:?}; then the heads and hand-overs at each change {changes:?}; all hand-overs at their end after \
         {all_ended:?} more ticks, else live {left:?}; the pictures \
         {pictures:?}, the chain {chain:?}",
        views_then
            .iter()
            .map(|view| view.state.as_str())
            .collect::<Vec<_>>(),
    );
    assert!(
        h1_committed.is_some()
            & asked.is_some()
            & h2_started.is_some()
            & h1_live
            & h2_ended.is_some(),
        "[{label}] the fixture: H1 commits, the galaxy asks, H2 starts while H1 is live, and H2 ends",
    );
    match later {
        Later::Commits => {
            assert!(
                all_ended.is_some(),
                "[{label}] (a) (1) both hand-overs end within 400 ticks of H2's start: {left:?}",
            );
            assert_eq!(
                shards,
                vec![DEST],
                "[{label}] (a) (2) the one open picture is System 8's: {pictures:?}",
            );
        }
        Later::Aborts => {
            assert_eq!(
                head_after_h2, h1_head,
                "[{label}] (b) (1) the fixture: H2 aborts, and the head stays at H1's holder and fence",
            );
            assert!(
                all_ended.is_some(),
                "[{label}] (b) (2) H1 ends within 200 ticks of H2's end: {left:?}",
            );
            assert_eq!(
                shards,
                vec![GALAXY],
                "[{label}] (b) (3) the one open picture is the galaxy's: {pictures:?}",
            );
        }
    }
}

#[test]
fn g_overtaken_a_the_later_hand_over_commits_and_no_picture_of_system_7_stays() {
    an_overtaken_hand_over("G-OVERTAKEN a", 0x0051_9321, Later::Commits);
}

#[test]
fn g_overtaken_b_the_later_hand_over_aborts_and_the_first_one_ends() {
    an_overtaken_hand_over("G-OVERTAKEN b", 0x0051_9322, Later::Aborts);
}

/// ★ G-DEST-RESTART ((tttt); F6-5; the step 1 plan's §3.98; the red run first): A DESTINATION THAT STARTS AGAIN UNDER ITS
/// OWN NUMBER inside a hand-over. The player flies out of System 7. The galaxy's shard crashes in the tick after it holds
/// a copy of the player (the commit's slot or envelope), and a new process with its number starts 20 ticks later. The
/// stick stays outward. The claims: (1) at most one live shard simulates the player at each tick; (2) within 1 500 ticks
/// of the restart the player is in the galaxy with no hand-over open; (3) the stick answers there as it did before the
/// player left.
///
/// Example: a player flies out of System 7 into the galaxy, and the galaxy's computer starts again in the middle of the
/// hand-over. The player ends in the galaxy, and its stick works.
///
/// Predicted on `c19c2eac` (its mechanism is NOT READ): PASSES (F7-1's part (c) and F4).
#[test]
fn g_dest_restart_a_player_whose_destination_starts_again_keeps_its_stick() {
    let label = "G-DEST-RESTART";
    let mut run = a_player_leaves_system_7(0x0051_9323, &[]);
    let (out, stick_before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    let (far, thing) = (run.far.node, run.thing);
    let copy = run.until(40, |run| held(&mut run.topo, far, thing).is_some());
    let simulated_then = simulates_on(&mut run.topo, far, thing);
    let state_then = saga_states(&mut run.topo);
    a_shard_starts_again(&mut run, far);
    let (holders, settled) = the_heads_until_settled(&mut run, far);
    let left = saga_states(&mut run.topo);
    let gateway = gateway_stats(&mut run.topo);
    let stick_after = run.stick_answers(far, out);
    println!(
        "[{label}] reading: out after {committed:?} ticks; the galaxy held a copy after {copy:?} more (simulated \
         {simulated_then}; the hand-overs {state_then:?}); after its restart the heads {holders:?}; in the galaxy with no \
         hand-over open after {settled:?} ticks, else live {left:?}; heads of the player that moved the session {}, that \
         moved nothing {}; at most {} live shards simulated the player; the stick before {stick_before:?} and after \
         {stick_after:?}",
        gateway.player_heads_applied, gateway.player_heads_idle, run.most,
    );
    assert!(
        committed.is_some() & copy.is_some(),
        "[{label}] the fixture: the player leaves, and the galaxy holds a copy of it",
    );
    assert!(
        run.most <= 1,
        "[{label}] (1) at most one live shard simulates the player at each tick: {}",
        run.most,
    );
    assert!(
        settled.is_some(),
        "[{label}] (2) within 1 500 ticks of the restart the player is in the galaxy with no hand-over open: {left:?}",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] (3) the stick answers in the galaxy as it did before the player left",
    );
}

/// What the boot of a shard's process gives it: its realm's config, the shard's kind and the realm's forest.
struct Boot {
    config: vd_sim::stub::StubConfig,
    kind: vd_sim::capability::NodeKind,
    forest: vd_sim::stub::RealmRegions,
}

/// The boot of the process on `node`, whose forest it takes: that process steps nothing any more.
fn boot_of(topo: &mut Topology, node: NodeId) -> Boot {
    let world = world_of(topo, node);
    let forest = std::mem::take(&mut *world.resource_mut::<vd_sim::stub::RealmRegions>());
    Boot {
        config: world.resource::<vd_sim::stub::StubConfig>().clone(),
        kind: world.resource::<vd_sim::runtime::NodeIdentity>().kind,
        forest,
    }
}

/// A new process starts on `node` with `boot`, and it gets nothing else.
fn starts_with(topo: &mut Topology, fabric: &FaultFabric, node: NodeId, boot: Boot) {
    start_shard(topo, fabric, node, boot.kind, boot.config);
    *world_of(topo, node).resource_mut::<vd_sim::stub::RealmRegions>() = boot.forest;
}

/// A shard's process crashes, and a new process with its number starts 20 ticks later, with the realms that the
/// rig's forest names (G-DEST-RESTART).
fn a_shard_starts_again(run: &mut Leaver, node: NodeId) {
    let boot = boot_of(&mut run.topo, node);
    run.fabric.crash(node);
    let _ = run.until(20, |_| false);
    starts_with(&mut run.topo, &run.fabric, node, boot);
}

/// The process on `node` runs no more, and the launcher says so: the directory frees the realms and the ships that it held, as
/// the lifecycle manager does it (`RlmReconcilerRes::reap_retired_heads`; that manager is inert in these rigs).
fn frees_the_realms_of(topo: &mut Topology, node: NodeId) {
    let directory = &mut world_of(topo, ORCH)
        .resource_mut::<vd_node::orchestrator::DirectoryRes>()
        .0;
    let leases: Vec<(DirectoryKey, Fence)> = directory
        .entries()
        .filter(|(key, record)| {
            matches!(key, DirectoryKey::Realm(_) | DirectoryKey::Ship(_))
                & (record.authority.node() == node)
        })
        .map(|(key, record)| (*key, record.fence))
        .collect();
    for (key, fence) in leases {
        let _ = directory.revoke(key, fence);
    }
}

// ── ★ G-LONG-CUT (F8-16c; ruling PH83; the step 1 plan's §3.125, rules B-1 and B-2): A FRIEND IS GONE, AND NOBODY SAYS SO ────
//
// A computer names each figure in a player's reach at each tick, so five seconds of pictures that leave a figure out say that
// it is gone. No word has to arrive for it.

/// The longest time that a friend who left stands on the screen behind the heal (ticks): five seconds of pictures, and the
/// film's own delay with one word on its way.
const GONE_BEHIND_A_HEAL: u64 = 100 + 5;

/// Whether the client on [`vd_tests::rigs::CLIENT`] draws `figure` now.
fn draws(topo: &mut Topology, figure: EntityId) -> bool {
    with_client_on(topo, vd_tests::rigs::CLIENT, |client| {
        client.drawn().is_some_and(|drawn| {
            let mut figures = drawn.figures().into_iter();
            figures.any(|(entity, ..)| entity == figure)
        })
    })
}

/// ★ Two players stand in one realm, on the computer `node`, and the first one's client draws the second. The line from the
/// gateway to that client is cut, and the second player logs out. The word that says so waits on the line, and the line
/// throws it away for good. Required: (1) the friend stands on the screen as long as the line is cut, because nobody knows
/// more there; (2) behind the heal it is gone within [`GONE_BEHIND_A_HEAL`] ticks and stays gone; (3) the player's own figure
/// is drawn at each tick behind the heal's first pictures.
///
/// PREDICTED: PASSES. Its control (the client never forgets a figure): FAILS at (2).
fn a_friend_is_gone_and_nobody_says_so(
    label: &str,
    fabric: &FaultFabric,
    mut topo: Topology,
    own: EntityId,
    node: NodeId,
) {
    let client = vd_tests::rigs::CLIENT;
    topo.add_node(Box::new(watcher_client(fabric, &Stick::default())));
    let both = both_until(&mut topo, 400, |topo| {
        the_watcher(topo, own).is_some_and(|friend| draws(topo, friend))
    });
    let friend = the_watcher(&mut topo, own).expect("the friend's player");
    hold_link(fabric, GATEWAY, client, true);
    with_client_on(&mut topo, WATCHER, ScriptedClient::send_bye);
    let left = both_until(&mut topo, 60, |topo| held(topo, node, friend).is_none());
    let _ = both_until(&mut topo, 40, |_| false);
    let stood = draws(&mut topo, friend);
    let lost = fabric.lose_what_waits(GATEWAY, client);
    hold_link(fabric, GATEWAY, client, false);
    let gone = both_until(&mut topo, 400, |topo| !draws(topo, friend));
    let mut later = [0_u32; 2];
    for _ in 0..60 {
        step_both(&mut topo);
        later[0] += u32::from(draws(&mut topo, friend));
        later[1] += u32::from(draws(&mut topo, own));
    }
    println!(
        "[{label}] reading: both players after {both:?} ticks; the friend left the computer after {left:?}; {lost} words \
         lost; the friend stood in the cut {stood}, and was gone {gone:?} ticks behind the heal; in the 60 ticks behind \
         that the client drew the friend and the player itself {later:?} times"
    );
    assert!(
        both.is_some() & left.is_some() & (lost > 0),
        "[{label}] the fixture: the friend logs in and out, and the line loses words"
    );
    assert!(
        stood,
        "[{label}] (1) the friend stands while the line is cut"
    );
    assert!(
        gone.is_some_and(|ticks| ticks <= GONE_BEHIND_A_HEAL),
        "[{label}] (2) the friend is gone within {GONE_BEHIND_A_HEAL} ticks of the heal: {gone:?}"
    );
    assert_eq!(
        later,
        [0, 60],
        "[{label}] (2), (3) the friend stays gone, and the player itself stands"
    );
}

/// ★ G-LONG-CUT in a star system. **Example.** A player's line is out for some minutes, and a friend beside them logs out.
/// Before the cure the friend stood there until the player left the star system.
#[test]
fn g_long_cut_a_friend_who_left_a_star_system_in_the_cut_is_gone() {
    let fabric = FaultFabric::with_lane_order(0x0051_9490, 2);
    let (topo, _, own) = boot_hull_cell(&fabric, &Stick::default(), 1.0e6, false);
    a_friend_is_gone_and_nobody_says_so("G-LONG-CUT, a star system", &fabric, topo, own, SHARD);
}

/// ★ G-LONG-CUT on a planet (HR4).
#[test]
fn g_long_cut_a_friend_who_left_a_planet_in_the_cut_is_gone() {
    let fabric = FaultFabric::with_lane_order(0x0051_9491, 2);
    let (topo, _, own) = boot_planet_cell(&fabric, &Stick::default());
    a_friend_is_gone_and_nobody_says_so("G-LONG-CUT, a planet", &fabric, topo, own, SHARD);
}

/// ★ EACH WORD of `from` TO `to` IS LOST FOR GOOD from now on (`is_lost`), or each one arrives again (F8-16c): the line takes
/// nothing, and `from` has no room for what waits. That is the end of a cut of some minutes, when the room is full.
fn loses_its_words(
    fabric: &FaultFabric,
    topo: &mut Topology,
    from: NodeId,
    to: NodeId,
    is_lost: bool,
) {
    let policy = LinkPolicy {
        send_reject_p: f64::from(u8::from(is_lost)),
        ..LinkPolicy::default()
    };
    fabric.set_policy(from, to, policy);
    let room = if is_lost {
        OutboundStagingCap { bytes: 0 }
    } else {
        OutboundStagingCap::default()
    };
    world_of(topo, from).insert_resource(room);
}

/// The longest time until a star system knows what its ship became in the cut, behind the heal (ticks): one beat of the ship
/// (the rig's is 4 ticks) and the word's way.
const KNOWS_THE_MASS: u64 = 4 + 5;

/// ★ G-LONG-CUT (3) (rule B-4 (iii)): A FREIGHTER'S MASS CHANGES WHILE ITS LINE TO ITS STAR SYSTEM IS OUT. The line throws each
/// word of the freighter's computer away, also the one of the new mass. The freighter flies past nobody and says nothing new
/// behind it. Required: (1) while the line is out, System 7 reads the older mass; (2) behind the heal it reads the new one
/// within [`KNOWS_THE_MASS`] ticks.
///
/// PREDICTED: PASSES. On the text before the rule: FAILS at (2) (a ship says a change once).
///
/// **Example.** A freighter in orbit takes 2 000 tonnes of ore aboard, while the cable between its computer and System 7's is
/// out for some minutes. The cable is whole again, and System 7 lets the air slow down a ship of 3 000 tonnes. Before the
/// cure it slowed down one of 1 000 tonnes, until the freighter's next change.
#[test]
fn g_long_cut_a_ship_whose_mass_changed_in_the_cut_says_it_again() {
    let label = "G-LONG-CUT, a ship's mass";
    let fabric = FaultFabric::with_lane_order(0x0051_9492, 2);
    let (mut topo, _, _) = boot_hull_cell(&fabric, &Stick::default(), 1.0e6, true);
    let mass_kg = |topo: &mut Topology| {
        let hulls = world_of(topo, SHARD).resource::<vd_sim::stub::authored::MovingChildren>();
        let ship = hulls.integrator_book().0.get(&hull_realm());
        ship.and_then(|ship| ship.facts).map(|facts| facts.mass_kg)
    };
    let weighs = |topo: &mut Topology, tonnes: u64| {
        let mut body = hull_body();
        body.facts.mass_g = tonnes * 1_000_000;
        world_of(topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    };
    weighs(&mut topo, 1_000);
    let first = both_until(&mut topo, 60, |topo| mass_kg(topo) == Some(1.0e6));
    loses_its_words(&fabric, &mut topo, HULL_NODE, SHARD, true);
    let _ = both_until(&mut topo, 5, |_| false);
    weighs(&mut topo, 3_000);
    let in_the_cut = both_until(&mut topo, 100, |topo| mass_kg(topo) != Some(1.0e6));
    loses_its_words(&fabric, &mut topo, HULL_NODE, SHARD, false);
    let behind = both_until(&mut topo, 200, |topo| mass_kg(topo) == Some(3.0e6));
    println!(
        "[{label}] reading: System 7 knew the first mass after {first:?} ticks; a change of what it reads in the 100 ticks \
         of the cut {in_the_cut:?}; the new mass {behind:?} ticks behind the heal"
    );
    assert!(
        first.is_some(),
        "[{label}] the fixture: System 7 knows the ship"
    );
    assert_eq!(in_the_cut, None, "[{label}] (1) nothing arrives in the cut");
    assert!(
        behind.is_some_and(|ticks| ticks <= KNOWS_THE_MASS),
        "[{label}] (2) System 7 reads the new mass within {KNOWS_THE_MASS} ticks of the heal: {behind:?}"
    );
}

/// For how long the player is looked at behind the heal (ticks): a copy whose owner is gone asks for its thing once in five
/// seconds, and a copy that is over stays for the life of a hand-over's rows (256).
const LOOKED_AT_BEHIND: u64 = 100 + 256 + 20;

/// ★ G-LONG-CUT (4): A PLAYER STEPS ABOARD A SHIP AND OUT OF IT AGAIN WHILE THE LINE BETWEEN THE SHIP'S COMPUTER AND ITS STAR
/// SYSTEM'S IS OUT, and each word between the two is lost for good. The orchestrator and the gateway hear both computers. A
/// friend floats 40 m beside the way. Required: (1) both hand-overs end while the line is out; (2) at each tick behind the heal
/// ([`LOOKED_AT_BEHIND`]) the friend's client and the player's own one draw the player once; (3) System 7's computer alone steps
/// the player at each of them; (4) the player steps aboard once more by the stick.
///
/// PREDICTED: PASSES (a hand-over's record goes through the orchestrator). ★ (3) asked at first that no other copy stands
/// anywhere, and FAILED AS WRITTEN: the player waits at the ship's door, so the ship's computer keeps its copy at the seam.
///
/// **Example.** The cable between a freighter's computer and System 7's is out for minutes. A pilot walks aboard, forgets a tool
/// and walks out again. The cable is whole again. The friend on the pier sees one pilot, and the pilot walks aboard.
#[test]
fn g_long_cut_a_player_steps_aboard_and_out_again_in_the_cut() {
    let label = "G-LONG-CUT, aboard and out again";
    let fabric = FaultFabric::with_lane_order(0x0051_9493, 2);
    let stick = Stick::default();
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(leases));
    let (mut topo, _, player) = boot_hull_rig(cluster, &fabric, &stick, 60.0, true);
    let _ = the_second_player_stands_at(&mut topo, &fabric, player, SHARD, 0.0);
    let is_out = |topo: &mut Topology, is_lost: bool| {
        for (from, to) in [(SHARD, HULL_NODE), (HULL_NODE, SHARD)] {
            loses_its_words(&fabric, topo, from, to, is_lost);
        }
    };
    let drawn = |topo: &mut Topology| {
        [vd_tests::rigs::CLIENT, WATCHER].map(|node| {
            with_client_on(topo, node, |client| {
                let figures = client.drawn().map(|drawn| drawn.figures());
                let figures = figures.unwrap_or_default().into_iter();
                figures.filter(|(entity, ..)| *entity == player).count()
            })
        })
    };
    let steps = |topo: &mut Topology| {
        let shards = HULL_RIG_SHARDS.into_iter();
        shards
            .filter(|node| simulates_on(topo, *node, player))
            .collect::<Vec<NodeId>>()
    };
    is_out(&mut topo, true);
    let ways = [Way::Aboard, Way::Ashore];
    let in_the_cut = goes_the_ways(&ways, 0, &mut topo, &stick, player, &mut |_| ());
    is_out(&mut topo, false);
    let mut wrong = Vec::new();
    for tick in 0..LOOKED_AT_BEHIND {
        step_both(&mut topo);
        let now = (drawn(&mut topo), steps(&mut topo));
        (now != ([1, 1], vec![SHARD])).then(|| wrong.push((tick, now)));
    }
    let again = goes_the_ways(&[Way::Aboard], 0, &mut topo, &stick, player, &mut |_| ());
    println!(
        "[{label}] reading: the ways in the cut took {in_the_cut:?} ticks; the ticks of the {LOOKED_AT_BEHIND} behind the heal \
         in which the two clients did not draw the player once, or another computer than {SHARD:?} stepped the player \
         {wrong:?}; aboard again after {again:?}"
    );
    assert_eq!(wrong, [], "[{label}] (2), (3) one player, drawn once");
}

// ── ★ G-DEMAND-CUT 5 and 6 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-6): THE PARENT'S CABLE IS OUT ─────────────
//
// A parent says twice a second that it wants the realms in a player's range, and a realm that nobody wants and nobody is in
// stops after some four seconds. A parent whose cable is out cannot say it. Each gate was written before its run.

/// How long the cable is out (ticks, 8 s): longer than the life of a demand (4 s) and than the time after which the directory
/// takes the computer's players for lost (7 s), and shorter than the time after which its realm goes to another computer
/// (about 12 s).
const CABLE_OUT: u64 = 160;

/// ★ A player stands in the realm of the computer `parent`, beside the realm `child`, which runs at its own computer with nobody
/// in it. The orchestrator's realm manager runs with the shipped cloud times. The cable between the parent's computer and the
/// orchestrator is out for [`CABLE_OUT`] ticks. Required: (1) the realm `child` is held by the same computer at the same fence
/// at each tick: six seconds before, in the cut, and ten seconds behind the heal; (2) its demand was held, so the cut was a
/// story of this rule; (3) the player logs out, and then the realm stops: a hold is no life for good.
///
/// PREDICTED on the text before the rule: FAILS at (1), about 90 ticks into the cut. ★ (3) FAILED at the first run, NOT
/// PREDICTED, with rule B-6 built: an older fault locked the player for good ([`a_player_behind_a_cut`], rule B-11).
fn an_empty_realm_outlives_the_silence_of_its_parent(
    label: &str,
    run: Leaver,
    parent: NodeId,
    child: RealmId,
) {
    let Leaver {
        fabric, mut topo, ..
    } = run;
    // No launcher starts a process in this rig: each computer runs from the start.
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1_000_000), 8);
    world_of(&mut topo, ORCH).insert_resource(vd_node::rlm_runtime::RlmReconcilerRes::new(
        vd_sim::rlm::RlmTuning::cloud(RIG_TICK_HZ),
        Box::new(launcher),
    ));
    let holder = |topo: &mut Topology| {
        let head = head_of(topo, DirectoryKey::Realm(child));
        head.map(|record| (record.authority.node(), record.fence))
    };
    let first = holder(&mut topo);
    let mut changes = |ticks: u64| step_until(&mut topo, ticks, |topo| holder(topo) != first);
    let cable = |is_out: bool| {
        for (from, to) in [(ORCH, parent), (parent, ORCH)] {
            hold_link(&fabric, from, to, is_out);
        }
    };
    let before = changes(120);
    cable(true);
    let in_the_cut = changes(CABLE_OUT);
    cable(false);
    let behind = changes(200);
    let manager = world_of(&mut topo, ORCH).resource::<vd_node::rlm_runtime::RlmReconcilerRes>();
    let demands_held = manager.demands_held;
    with_client(&mut topo, ScriptedClient::send_bye);
    let stops = step_until(&mut topo, 300, |topo| holder(topo) != first);
    println!(
        "[{label}] reading: {first:?} holds {child:?}; its first change in the 6 s before the cut {before:?}, in the cut \
         {in_the_cut:?}, in the 10 s behind the heal {behind:?}; {demands_held} demands were held; the realm stopped \
         {stops:?} ticks behind the player's log-out"
    );
    assert_eq!(
        (first.is_some(), [before, in_the_cut, behind]),
        (true, [None; 3]),
        "[{label}] (1) the empty realm runs on at its computer"
    );
    assert!(demands_held > 0, "[{label}] (2) a demand was held");
    assert!(
        stops.is_some(),
        "[{label}] (3) nobody wants the realm any more, so it stops"
    );
}

/// ★ G-DEMAND-CUT 5: an empty ship in a star system. **Example.** A pilot stands beside their parked ship, and the cable of
/// System 7's computer is out for eight seconds. The pilot walks aboard behind the heal. Before, the ship's computer was
/// stopped, and the pilot waited until it had started again.
#[test]
fn g_demand_cut_5_an_empty_ship_outlives_the_silence_of_its_star_system() {
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let (run, _store) = a_player_in_system_7_with(0x0051_94A0, leases, 1.0e6, true);
    an_empty_realm_outlives_the_silence_of_its_parent("G-DEMAND-CUT 5", run, SHARD, hull_realm());
}

/// ★ G-DEMAND-CUT 6: an empty star system in the galaxy (HR4). **Example.** A pilot flies out of System 7, looks back, and the
/// cable of the galaxy's computer breaks for eight seconds. System 7 runs on, and the pilot flies back in.
#[test]
fn g_demand_cut_6_an_empty_star_system_outlives_the_silence_of_the_galaxy() {
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let (mut run, _store) = a_player_in_system_7_with(0x0051_94A1, leases, 20.0, false);
    run.stick.set(1);
    let settled = run.until(600, |run| run.is_settled_at(GALAXY));
    run.stick.set(0);
    assert!(
        settled.is_some(),
        "the fixture: the player stands in the galaxy beside System 7"
    );
    an_empty_realm_outlives_the_silence_of_its_parent("G-DEMAND-CUT 6", run, GALAXY, SYSTEM);
}

// ── ★ G-SLOW (F8-17b; ruling PH83; the step 1 plan's §3.128, rule (m)): A COMPUTER THAT IS TOO SLOW ─────────────────────────────
//
// What a computer says once in a beat counts for some beats elsewhere. A beat is a beat of its own time, so a computer that takes one
// tick in ten periods says each word in time. Each gate was written before its run.

/// One tick of a computer that is too slow takes as long as so many ticks of the others.
const SLOW: u64 = 10;

/// How long the computer is too slow (ticks, 20 s): five times the life of a wish, and seven times the time that a realm goes on with no answer
/// about its lease.
const SLOW_FOR: u64 = 400;

/// Step `topo` at most `ticks` ticks until `over` holds, while the computer `node` takes one tick in [`SLOW`].
fn steps_with_a_slow(
    topo: &mut Topology,
    node: NodeId,
    ticks: u64,
    over: impl Fn(&mut Topology) -> bool,
) -> Option<u64> {
    for n in 0..ticks {
        if n.is_multiple_of(SLOW) {
            topo.hang(node, SLOW as u32 - 1);
        }
        tick(topo);
        if over(topo) {
            return Some(n);
        }
    }
    None
}

/// ★ A player stands in the realm of the computer `parent`, beside the realm `child`, which runs at its own computer with nobody in it. The
/// orchestrator's realm manager runs with the shipped cloud times. The computer `parent` is too slow for [`SLOW_FOR`] ticks. Required: (1) the realm
/// `child` is held by the same computer at the same fence at each tick: six seconds before, while the parent is slow, and ten seconds behind it; (2) the
/// parent's realm never pauses, and its demands are never held: nobody takes the computer for silent; (3) the player logs out, and then the realm stops.
///
/// PREDICTED on the text before: with no leases (1) FAILS (each wish goes once in 100 ticks, and it lives for 80); with the shipped leases (2) FAILS (the
/// lease is renewed once in 100 ticks, and the realm goes on for 60 with no answer).
fn an_empty_realm_outlives_a_slow_parent(label: &str, run: Leaver, parent: NodeId, child: RealmId) {
    let Leaver { mut topo, .. } = run;
    arm_the_cluster_s_beat(&mut topo);
    // No launcher starts a process in this rig: each computer runs from the start.
    let launcher = MemSpawner::new(MemHub::new(), NodeId(1_000_000), 8);
    world_of(&mut topo, ORCH).insert_resource(vd_node::rlm_runtime::RlmReconcilerRes::new(
        vd_sim::rlm::RlmTuning::cloud(RIG_TICK_HZ),
        Box::new(launcher),
    ));
    let holder = |topo: &mut Topology| {
        let head = head_of(topo, DirectoryKey::Realm(child));
        head.map(|record| (record.authority.node(), record.fence))
    };
    let first = holder(&mut topo);
    let is_moved = |topo: &mut Topology| holder(topo) != first;
    let before = step_until(&mut topo, 120, is_moved);
    let pauses_before = stats(&mut topo, parent).realm_self_fenced_lapsed;
    let slow = steps_with_a_slow(&mut topo, parent, SLOW_FOR, is_moved);
    let behind = step_until(&mut topo, 200, is_moved);
    let pauses = stats(&mut topo, parent).realm_self_fenced_lapsed - pauses_before;
    let manager = world_of(&mut topo, ORCH).resource::<vd_node::rlm_runtime::RlmReconcilerRes>();
    let demands_held = manager.demands_held;
    with_client(&mut topo, ScriptedClient::send_bye);
    let stops = step_until(&mut topo, 300, is_moved);
    println!(
        "[{label}] reading: {first:?} holds {child:?}; its first change in the 6 s before {before:?}, while {parent:?} was slow {slow:?}, in the 10 s \
         behind {behind:?}; the parent's realm paused {pauses} times, {demands_held} demands were held; the realm stopped {stops:?} ticks behind the \
         player's log-out"
    );
    assert_eq!(
        (first.is_some(), [before, slow, behind]),
        (true, [None; 3]),
        "[{label}] (1) the empty realm runs on at its computer"
    );
    assert_eq!(
        (pauses, demands_held),
        (0, 0),
        "[{label}] (2) (the pauses of the parent's realm, the demands held)"
    );
    assert!(
        stops.is_some(),
        "[{label}] (3) nobody wants the realm any more, so it stops"
    );
}

/// ★ G-SLOW 1 and 2: an empty ship in a star system whose computer is too slow, with no leases (the game's own cluster today) and with the shipped ones.
/// **Example.** A pilot stands beside their parked ship in a star system full of pilots, and the star system's computer needs half a second for a tick. The pilot
/// walks aboard: the ship's computer runs. Before, it was stopped, and the pilot waited until it had started again.
#[test]
fn g_slow_1_an_empty_ship_outlives_a_slow_star_system() {
    let fabric = FaultFabric::with_lane_order_and_redial(0x0051_9C01, 2, mesh_redial(RIG_TICK_HZ));
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[], None);
    let run = a_player_in_system_7_on(fabric, cluster, 1.0e6, true);
    an_empty_realm_outlives_a_slow_parent("G-SLOW 1", run, SHARD, hull_realm());
}

#[test]
fn g_slow_2_an_empty_ship_outlives_a_slow_star_system_with_leases() {
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let (run, _store) = a_player_in_system_7_with(0x0051_9C02, leases, 1.0e6, true);
    an_empty_realm_outlives_a_slow_parent("G-SLOW 2", run, SHARD, hull_realm());
}

/// The player of `run` flies out of System 7 and stands in the galaxy beside it.
fn beside_system_7(mut run: Leaver) -> Leaver {
    run.stick.set(1);
    let settled = run.until(600, |run| run.is_settled_at(GALAXY));
    run.stick.set(0);
    assert!(
        settled.is_some(),
        "the fixture: the player stands in the galaxy beside System 7"
    );
    run
}

/// ★ G-SLOW 3 and 4: an empty star system in the galaxy, whose computer is too slow (HR4). **Example.** A pilot flies out of System 7 and looks back. The galaxy's
/// computer needs half a second for a tick. System 7 runs on, and the pilot flies back in.
#[test]
fn g_slow_3_an_empty_star_system_outlives_a_slow_galaxy() {
    let fabric = FaultFabric::with_lane_order_and_redial(0x0051_9C03, 2, mesh_redial(RIG_TICK_HZ));
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[], None);
    let run = beside_system_7(a_player_in_system_7_on(fabric, cluster, 20.0, false));
    an_empty_realm_outlives_a_slow_parent("G-SLOW 3", run, GALAXY, SYSTEM);
}

#[test]
fn g_slow_4_an_empty_star_system_outlives_a_slow_galaxy_with_leases() {
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let run = a_player_in_system_7_with(0x0051_9C04, leases, 20.0, false).0;
    an_empty_realm_outlives_a_slow_parent("G-SLOW 4", beside_system_7(run), GALAXY, SYSTEM);
}

/// ★ G-SLOW 5: the gateway's computer is too slow for [`SLOW_FOR`] ticks, with the shipped leases. Required: no session pauses, so the player plays at each tick of
/// the gateway.
///
/// PREDICTED on the text before: FAILS (the gateway renews a session once in 100 ticks, and it goes on for 60 with no answer).
///
/// **Example.** The hall with the gateway of a thousand pilots is overloaded, and each tick there takes half a second. The pilots see a slow picture, and
/// nobody stands still in between.
#[test]
fn g_slow_5_no_player_of_a_slow_gateway_pauses() {
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let (run, _store) = a_player_in_system_7_with(0x0051_9C05, leases, 1.0e6, true);
    let Leaver { mut topo, .. } = run;
    let _ = step_until(&mut topo, 120, |_| false);
    let paused = |topo: &mut Topology| gateway_stats(topo).sessions_self_fenced_lapsed;
    let before = paused(&mut topo);
    let _ = steps_with_a_slow(&mut topo, GATEWAY, SLOW_FOR, |_| false);
    let _ = step_until(&mut topo, 100, |_| false);
    let pauses = paused(&mut topo) - before;
    println!("[G-SLOW 5] reading: the sessions of the slow gateway paused {pauses} times");
    assert_eq!(pauses, 0, "[G-SLOW 5] the pauses of the gateway's sessions");
}

// ── ★ G-NOT-LOST (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-11): THE CABLE WAS OUT, THE PLAYER IS NOT LOST ────────
//
// Where a computer says nothing for seven seconds, the directory takes each of its players for lost and marks them, until a
// saved record can bring them back (P7). A computer whose cable was out lived all the time and holds its players. The mark must
// then hold nobody. Each gate was written before its run.

/// What a player does whose computer had no cable for [`CABLE_OUT`] ticks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BehindACut {
    /// They fly out behind the heal.
    FliesOut,
    /// The cable breaks a second time for as long, and they fly out behind that heal.
    FliesOutBehindTwo,
    /// They log out while the cable is out.
    LogsOutInIt,
}

/// The most ticks that a flight out can take longer behind a heal than with no cut: the paused computer hears its realm's head
/// at its beat, and then each player's own (10 ticks each), the stick reaches it, and the hand-over ends. A request that waits for
/// its next turn (57 ticks) is over the bound.
const LATER_BEHIND_A_HEAL: u64 = 40;

/// The most ticks behind the heal in which a player who logged out in the cut is gone.
const GONE_BEHIND_THE_HEAL: u64 = 40;

/// ★ One story: the cable between the computer of the player's realm and the orchestrator is out ([`BehindACut`]), with the
/// shipped leases and their reaper. `calm` flies the same player out with no cut. Required: (0) the directory took the player for
/// lost in each cut, or the tape tells nothing; (1) a player who flies out is in the next realm, with no hand-over open, at most
/// [`LATER_BEHIND_A_HEAL`] ticks later than with no cut; (2) of a player who logged out, no computer keeps a body and the directory
/// keeps no record [`GONE_BEHIND_THE_HEAL`] ticks behind the heal, and no hand-over is open.
///
/// **Example.** A pilot floats in System 7, and somebody pulls the cable of System 7's computer for eight seconds. The pilot
/// stands still for that time. Then they fly out into the galaxy. Before, they flew on in System 7 for good: the orchestrator
/// dropped each request to cross without a word, and behind a log-out their body stayed there.
///
/// PREDICTED on the text before the rule: FAILS in each story, at (1) or at (2), for good.
fn a_player_behind_a_cut(label: &str, rig: fn(u64) -> Leaver, story: BehindACut) {
    let flies_out = |run: &mut Leaver| {
        let far = run.far.node;
        run.stick.set(1);
        run.until(900, |run| run.is_settled_at(far))
    };
    let mut calm = rig(0x0051_94B0);
    let with_no_cut = flies_out(&mut calm).expect("the fixture: the player flies out");
    let mut run = rig(0x0051_94B0);
    let cuts = 1 + u32::from(story == BehindACut::FliesOutBehindTwo);
    let mut taken_for_lost = 0;
    for _ in 0..cuts {
        let _ = run.until(120, |_| false);
        run.cut_from_the_orchestrator(true);
        let _ = run.until(CABLE_OUT / 2, |_| false);
        if story == BehindACut::LogsOutInIt {
            with_client(&mut run.topo, ScriptedClient::send_bye);
        }
        let _ = run.until(CABLE_OUT / 2, |_| false);
        let states = saga_states(&mut run.topo);
        taken_for_lost += u32::from(states.iter().any(|state| state.starts_with("ReHoming")));
        run.cut_from_the_orchestrator(false);
    }
    assert_eq!(
        taken_for_lost, cuts,
        "[{label}] (0) the directory took the player for lost in each cut"
    );
    if story == BehindACut::LogsOutInIt {
        let gone = run.until(400, |run| run.is_gone());
        println!(
            "[{label}] reading: the player who logged out in the cut is gone {gone:?} ticks behind the heal"
        );
        assert!(
            gone.is_some_and(|ticks| ticks <= GONE_BEHIND_THE_HEAL),
            "[{label}] (2) the player is gone within {GONE_BEHIND_THE_HEAL} ticks of the heal: {gone:?}"
        );
        return;
    }
    let out = flies_out(&mut run);
    println!(
        "[{label}] reading: the player is over the edge {out:?} ticks behind the heal, and {with_no_cut} with no cut; {:?}",
        saga_states(&mut run.topo)
    );
    assert!(
        out.is_some_and(|ticks| ticks <= with_no_cut + LATER_BEHIND_A_HEAL),
        "[{label}] (1) the player is over the edge at most {LATER_BEHIND_A_HEAL} ticks later than with no cut: {out:?}, \
         {with_no_cut}"
    );
}

/// A player who stands still in System 7, with the shipped leases and their reaper.
fn floats_in_system_7(seed: u64) -> Leaver {
    a_player_in_system_7_with(seed, RigD3::cloud(RIG_TICK_HZ), 20.0, false).0
}

/// A player who stands still in the realm of the planet 7, with the shipped leases and their reaper (HR4: a second pair).
fn floats_beside_planet_7(seed: u64) -> Leaver {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let leases = RigD3::cloud(RIG_TICK_HZ);
    let (cluster, _store) = p2_cluster_planet_in_system_d3(&fabric, 8, &[], Some(leases));
    a_player_in_planet_7(fabric, cluster)
}

/// ★ G-NOT-LOST 1: out of a star system behind a cut.
#[test]
fn g_not_lost_1_a_player_flies_out_of_a_star_system_behind_a_cut() {
    a_player_behind_a_cut("G-NOT-LOST 1", floats_in_system_7, BehindACut::FliesOut);
}

/// ★ G-NOT-LOST 2: out of a planet's realm behind a cut.
#[test]
fn g_not_lost_2_a_player_flies_out_of_a_planets_realm_behind_a_cut() {
    a_player_behind_a_cut("G-NOT-LOST 2", floats_beside_planet_7, BehindACut::FliesOut);
}

/// ★ G-NOT-LOST 3: out of a star system behind two cuts.
#[test]
fn g_not_lost_3_a_player_flies_out_of_a_star_system_behind_two_cuts() {
    a_player_behind_a_cut(
        "G-NOT-LOST 3",
        floats_in_system_7,
        BehindACut::FliesOutBehindTwo,
    );
}

/// ★ G-NOT-LOST 4: out of a planet's realm behind two cuts.
#[test]
fn g_not_lost_4_a_player_flies_out_of_a_planets_realm_behind_two_cuts() {
    a_player_behind_a_cut(
        "G-NOT-LOST 4",
        floats_beside_planet_7,
        BehindACut::FliesOutBehindTwo,
    );
}

/// ★ G-NOT-LOST 5: a log-out in a star system in the cut.
#[test]
fn g_not_lost_5_a_player_who_logs_out_in_the_cut_leaves_their_star_system() {
    a_player_behind_a_cut("G-NOT-LOST 5", floats_in_system_7, BehindACut::LogsOutInIt);
}

/// ★ G-NOT-LOST 6: a log-out in a planet's realm in the cut.
#[test]
fn g_not_lost_6_a_player_who_logs_out_in_the_cut_leaves_their_planet() {
    a_player_behind_a_cut(
        "G-NOT-LOST 6",
        floats_beside_planet_7,
        BehindACut::LogsOutInIt,
    );
}

// ── ★ G-WAITING-LOGIN 3 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-12): THE LOGIN WAITED, THE CABLE WAS OUT ──────

/// How long the client of a login may wait for the word that its session is over, behind the heal (ticks, 1 s): the cable
/// dials again within three ticks here, the gateway renews each ten, and the refusal comes back in a few.
const TOLD_BEHIND_A_HEAL: u64 = 20;

/// ★ G-WAITING-LOGIN 3 (written before its run; its unit gates give each word by hand): the login, the cable, the lease reaper and
/// the client are the shipped ones. A player logs in while the line from the gateway to System 7's computer is out, so the login
/// waits for that computer's answer. In that time the gateway's cable to the orchestrator is out for [`CABLE_OUT`] ticks, and the
/// reaper takes the session's record. Required: (1) the client reads that its session is over at most [`TOLD_BEHIND_A_HEAL`]
/// ticks behind the heal of the cable, while the line to System 7 is still out; (2) when that line is whole too, no body of the
/// login stays in System 7; (3) the same player logs in again and stands there.
///
/// PREDICTED on the text before: FAILS at (1), for good: a login of a static cluster renews nothing, and nobody reads the head of
/// a login that waits.
///
/// **Example.** A player waits at the loading screen, because their star system's computer does not answer. In that time the
/// gateway's cable to the orchestrator is out for eight seconds. Half a second behind the heal the player reads that the
/// session ended, and logs in again.
#[test]
fn g_waiting_login_3_a_login_whose_session_ended_in_the_cut_is_told_and_comes_again() {
    use vd_harness::client::ClientPhase;
    let mut run = floats_in_system_7(0x5EED_12A0);
    let fabric = run.fabric.clone();
    let phase = |topo: &mut Topology| with_client_on(topo, WATCHER, |client| client.phase());
    let cable = |is_out: bool| {
        hold_link(&fabric, GATEWAY, ORCH, is_out);
        hold_link(&fabric, ORCH, GATEWAY, is_out);
    };
    hold_link(&fabric, GATEWAY, SHARD, true);
    run.topo
        .add_node(Box::new(watcher_client(&fabric, &Stick::default())));
    let waits = step_until(&mut run.topo, 40, |topo| {
        phase(topo) == ClientPhase::AwaitingSubscription
    });
    assert!(waits.is_some(), "the fixture: the login is welcomed");
    cable(true);
    for _ in 0..CABLE_OUT {
        tick(&mut run.topo);
    }
    assert_eq!(
        phase(&mut run.topo),
        ClientPhase::AwaitingSubscription,
        "the fixture: the login waits through the whole cut"
    );
    cable(false);
    let told = step_until(&mut run.topo, 200, |topo| {
        phase(topo) == ClientPhase::Closed
    });
    let reason = with_client_on(&mut run.topo, WATCHER, |client| {
        client.close_reason().map(str::to_owned)
    });
    println!("G-WAITING-LOGIN 3: told {told:?} ticks behind the heal: {reason:?}");
    assert!(
        told.is_some_and(|ticks| ticks <= TOLD_BEHIND_A_HEAL),
        "(1) the client reads that its session is over within {TOLD_BEHIND_A_HEAL} ticks: {told:?}"
    );
    assert_eq!(reason.as_deref(), Some("the session's lease ended"), "(1)");

    hold_link(&fabric, GATEWAY, SHARD, false);
    for _ in 0..TOLD_BEHIND_A_HEAL {
        tick(&mut run.topo);
    }
    let bodies = world_of(&mut run.topo, SHARD)
        .resource::<vd_sim::stub::Dots>()
        .0
        .len();
    assert_eq!(
        bodies, 0,
        "(2) the login that is over leaves no body, and the reaper took the first player's session too"
    );

    let again = NodeId(WATCHER.0 + 1);
    run.topo.add_node(Box::new(vd_tests::p1_client(
        &fabric,
        again,
        WATCHER_ACCOUNT,
        |_view| None,
    )));
    let first = run.thing;
    let stands = step_until(&mut run.topo, 100, |topo| {
        the_watcher(topo, first).is_some_and(|player| simulates_on(topo, SHARD, player))
    });
    println!(
        "G-WAITING-LOGIN 3: the player stands in System 7 {stands:?} ticks behind the new login"
    );
    assert!(stands.is_some(), "(3) the player logs in again");
}

// ── ★ G-NO-BODY 2 and 3 (F8-17b; ruling PH86; the step 1 plan's §3.128): A PLAYER WHOM NO COMPUTER HAS ─────────────────────────
//
// A player's body is in the memory of the one computer that runs their realm. Where that computer crashes and the realm starts
// again, nobody has the body any more, and the player must read so. A computer that only says nothing for a time still has it.

/// How long the client can wait for that word behind the start of the realm's new process, in ticks: the process comes into the
/// cluster and the gateway opens its windows on it (two beats of ten ticks), a figure that the pictures leave out for five seconds
/// is not there (100 ticks), and the question to the directory, its answer and the last word (ten).
const TOLD_BEHIND_A_START: u64 = 2 * 10 + 100 + 10;

/// What the client reads then.
const NOBODY_HAS_THE_PLAYER: &str =
    "the place where you stood has stopped; log in again to come back";

/// The pilot of a ship that floats in System 7, with the stick let go: the computer of the ship's own realm has the body.
fn rests_in_a_ship(seed: u64) -> Leaver {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(leases));
    let (topo, stick, pilot) = a_piloted_hull_on(&fabric, cluster);
    stick.set(0);
    Leaver {
        key: DirectoryKey::Entity(pilot),
        thing: pilot,
        home: Side {
            node: HULL_NODE,
            realm: hull_realm(),
            book: "the hull's book",
        },
        far: FROM_SYSTEM_7,
        ..a_hull_on_its_way(fabric, topo, stick)
    }
}

/// Whether the first client's session is over.
fn is_closed(run: &mut Leaver) -> bool {
    let phase = with_client(&mut run.topo, |client| client.phase());
    phase == vd_harness::client::ClientPhase::Closed
}

/// ★ G-NO-BODY 2 (written before its run; its unit gates give each word by hand). A player stands in a realm, with the shipped lease
/// times. The computer of that realm crashes, and one second later a new process with its number runs the realm again. Required:
/// (1) the client reads [`NOBODY_HAS_THE_PLAYER`] at most [`TOLD_BEHIND_A_START`] ticks behind the start;
/// (2) the directory names nobody for the player any more, two ticks later at most;
/// (3) the same player logs in again, stands where a login stands, and draws each realm of `sees`.
///
/// PREDICTED on the text before: FAILS at (1), for good: the session goes on, the new process drops each input of a player whom it
/// does not know, and no key does anything.
///
/// **Example.** Ann sits in her ship, which floats in System 7, and the computer of the ship's own realm crashes. Six seconds behind
/// its start she reads that the place where she stood has stopped. She logs in again beside the ship, and there it is.
fn a_player_whose_computer_started_again_is_told(
    label: &str,
    rests: fn(u64) -> Leaver,
    seed: u64,
    sees: &[RealmId],
) {
    let mut run = rests(seed);
    let (node, first) = (run.home.node, run.thing);
    let _ = run.until(40, |_| false);
    assert!(
        run.is_settled_at(node),
        "[{label}] the fixture: the player stands in the realm"
    );
    a_shard_starts_again(&mut run, node);
    let told = run.until(600, is_closed);
    let reason = with_client(&mut run.topo, |client| {
        client.close_reason().map(str::to_owned)
    });
    let freed = run.until(20, |run| head_of(&mut run.topo, run.key).is_none());
    println!(
        "[{label}] reading: told {told:?} ticks behind the start: {reason:?}; the record is free {freed:?} ticks later"
    );
    assert!(
        told.is_some_and(|ticks| ticks <= TOLD_BEHIND_A_START),
        "[{label}] (1) the player reads it within {TOLD_BEHIND_A_START} ticks behind the start: {told:?}"
    );
    assert_eq!(
        reason.as_deref(),
        Some(NOBODY_HAS_THE_PLAYER),
        "[{label}] (1)"
    );
    assert!(
        freed.is_some_and(|ticks| ticks <= 2),
        "[{label}] (2) the directory names nobody for the player: {freed:?}"
    );

    let again = NodeId(WATCHER.0 + 1);
    let client = vd_tests::p1_client(&run.fabric, again, vd_core::ids::AccountId(1000), |_view| {
        None
    });
    run.topo.add_node(Box::new(client));
    let stands = step_until(&mut run.topo, 100, |topo| {
        the_watcher(topo, first).is_some_and(|player| simulates_on(topo, SHARD, player))
    });
    let draws = step_until(&mut run.topo, 100, |topo| {
        let drawn = realms_drawn(topo, again);
        sees.iter().all(|realm| drawn.contains(realm))
    });
    let drawn = realms_drawn(&mut run.topo, again);
    println!(
        "[{label}] reading: the player stands again {stands:?} ticks behind the new login, and draws all {draws:?} ticks later; {drawn:?}"
    );
    assert!(stands.is_some(), "[{label}] (3) the player logs in again");
    assert!(draws.is_some(), "[{label}] (3) the player sees {sees:?}");
}

#[test]
fn g_no_body_2_in_a_star_system() {
    a_player_whose_computer_started_again_is_told(
        "G-NO-BODY 2, a star system",
        rests_in_system_7,
        0x0051_9F80,
        &[SYSTEM, RealmId::System(8)],
    );
}

#[test]
fn g_no_body_2_on_a_planet() {
    a_player_whose_computer_started_again_is_told(
        "G-NO-BODY 2, a planet",
        rests_in_planet_7,
        0x0051_9F81,
        &[PLANET],
    );
}

#[test]
fn g_no_body_2_in_a_ship() {
    a_player_whose_computer_started_again_is_told(
        "G-NO-BODY 2, a ship",
        rests_in_a_ship,
        0x0051_9F82,
        &[SYSTEM, hull_realm()],
    );
}

/// How long each silence of G-NO-BODY 3 lasts, in ticks: ten seconds, twice the time in which a figure is taken for gone. (No shard is
/// held for dead by then: that is 248 ticks behind the first notice at the soonest.)
const SAYS_NOTHING_TICKS: u32 = 200;

/// Who says nothing in G-NO-BODY 3.
#[derive(Clone, Copy, Debug)]
enum SaysNothing {
    /// A program hangs.
    Hangs(NodeId),
    /// The line between two programs is out, both ways.
    IsCutOff(NodeId, NodeId),
}

/// ★ G-NO-BODY 3, THE GUARD (written before its run). A player stands in a realm, with the shipped lease times. For ten seconds the realm's
/// computer hangs, or its line to the gateway is out, or the gateway hangs, or the gateway's line to the orchestrator is out, or the
/// orchestrator hangs. Required in each story:
/// (1) nobody is logged out, in the silence and for ten seconds behind it;
/// (2) the gateway never looked for the player;
/// (3) the stick works: the player flies within two seconds.
///
/// PREDICTED: PASSES before the rule and behind it.
///
/// **Example.** The planet's computer writes a big file for ten seconds. Its players wait, and then they walk on.
fn a_silence_logs_nobody_out(label: &str, rests: fn(u64) -> Leaver, seed: u64) {
    let home = rests(seed).home.node;
    let silences = [
        SaysNothing::Hangs(home),
        SaysNothing::IsCutOff(home, GATEWAY),
        SaysNothing::Hangs(GATEWAY),
        SaysNothing::IsCutOff(GATEWAY, ORCH),
        SaysNothing::Hangs(ORCH),
    ];
    for (story, silence) in (0_u64..).zip(silences) {
        let label = format!("{label}, {silence:?}");
        let mut run = rests(seed + story);
        let fabric = run.fabric.clone();
        let is_out = |is_out: bool| {
            if let SaysNothing::IsCutOff(one, other) = silence {
                hold_link(&fabric, one, other, is_out);
                hold_link(&fabric, other, one, is_out);
            }
        };
        let _ = run.until(40, |_| false);
        if let SaysNothing::Hangs(node) = silence {
            run.topo.hang(node, SAYS_NOTHING_TICKS);
        }
        is_out(true);
        let closed_in_it = run.until(u64::from(SAYS_NOTHING_TICKS), is_closed);
        is_out(false);
        let closed_behind = run.until(u64::from(SAYS_NOTHING_TICKS), is_closed);
        let sought = gateway_stats(&mut run.topo).players_sought;
        run.stick.set(1);
        let flies = run.until(40, |run| {
            run.velocity_on(run.home.node).map(DVec3::length) == Some(CRUISE_MPS)
        });
        println!(
            "[{label}] reading: closed {closed_in_it:?} in it and {closed_behind:?} behind it; looked for {sought} times; flies {flies:?} \
             ticks behind the stick"
        );
        assert_eq!(
            (closed_in_it, closed_behind),
            (None, None),
            "[{label}] (1) nobody is logged out"
        );
        assert_eq!(sought, 0, "[{label}] (2) nobody looked for the player");
        assert!(flies.is_some(), "[{label}] (3) the stick works");
    }
}

#[test]
fn g_no_body_3_in_a_star_system() {
    a_silence_logs_nobody_out("G-NO-BODY 3, a star system", rests_in_system_7, 0x0051_9F88);
}

#[test]
fn g_no_body_3_on_a_planet() {
    a_silence_logs_nobody_out("G-NO-BODY 3, a planet", rests_in_planet_7, 0x0051_9F90);
}

// ── ★ G-LATE-GRANT 5 to 11 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-16): THE LOG-OUT CAME BEFORE THE ANSWER ─────
//
// A login asks the directory for its player's record. Where the player logs out before the answer comes, the computer of their
// realm must give that record back, or the directory names it as the player's for good. A second player logs in to the realm where
// the first one stands. Each gate was written before its run.

/// What is left of the second player, who logged out: the players whom the directory names, the players who stand in the realm of
/// `home`, the sessions at the gateway and the open hand-overs.
fn left_beside_the_first_player(run: &mut Leaver) -> (Vec<EntityId>, Vec<EntityId>, usize, usize) {
    let named = world_of(&mut run.topo, ORCH)
        .resource::<vd_node::orchestrator::DirectoryRes>()
        .0
        .entries()
        .filter_map(|(key, _)| match key {
            DirectoryKey::Entity(who) => Some(*who),
            _ => None,
        })
        .collect();
    let bodies = world_of(&mut run.topo, run.home.node)
        .resource::<vd_sim::stub::Dots>()
        .0
        .values()
        .map(|dot| dot.entity)
        .collect();
    let sessions = world_of(&mut run.topo, GATEWAY)
        .resource::<GatewaySessions>()
        .len();
    (named, bodies, sessions, live_sagas(&mut run.topo))
}

/// Whether nothing is left of the second player: the first one is as they were.
fn the_first_player_is_alone(run: &mut Leaver) -> bool {
    let first = run.thing;
    left_beside_the_first_player(run) == (vec![first], vec![first], 1, 0)
}

/// The second player logs in; the story goes on until the gateway welcomed them.
fn a_second_player_logs_in(run: &mut Leaver) {
    use vd_harness::client::ClientPhase;
    let client = watcher_client(&run.fabric, &Stick::default());
    run.topo.add_node(Box::new(client));
    let welcomed = run.until(40, |run| {
        with_client_on(&mut run.topo, WATCHER, |client| client.phase())
            == ClientPhase::AwaitingSubscription
    });
    assert!(welcomed.is_some(), "the fixture: the login is welcomed");
}

/// ★ G-LATE-GRANT 5 and 6 (written before their run): the line from the gateway to the computer of the realm is out. The second
/// player logs in and gives up, so the login and the log-out come there together when the line heals. Required: (0) the directory
/// named the second player at some tick, or the tape tells nothing; (1) at most [`TOLD_BEHIND_A_HEAL`] ticks behind the heal
/// nothing is left of them (two round trips to the orchestrator and the line's own turn: about 12 ticks).
///
/// PREDICTED on the text before: FAILS at (1), for good: the directory names the second player as the realm's.
///
/// **Example.** A player clicks Play while the cable between the gateway and the home planet's computer is out. They wait for a
/// second at the loading screen and close the window. When the cable is whole again, the planet's computer hears both words at once.
fn a_login_and_its_log_out_come_together(label: &str, rig: fn(u64) -> Leaver, seed: u64) {
    let mut run = rig(seed);
    let home = run.home.node;
    hold_link(&run.fabric, GATEWAY, home, true);
    a_second_player_logs_in(&mut run);
    let _ = run.until(20, |_| false);
    with_client_on(&mut run.topo, WATCHER, ScriptedClient::send_bye);
    let _ = run.until(10, |_| false);
    hold_link(&run.fabric, GATEWAY, home, false);
    let mut was_named = false;
    let gone = (1..=200_u64).find(|_| {
        tick(&mut run.topo);
        was_named |= left_beside_the_first_player(&mut run).0.len() == 2;
        was_named & the_first_player_is_alone(&mut run)
    });
    println!(
        "[{label}] reading: nothing is left of the second player {gone:?} ticks behind the heal; {:?}",
        left_beside_the_first_player(&mut run)
    );
    assert!(
        was_named,
        "[{label}] (0) the directory named the second player"
    );
    assert!(
        gone.is_some_and(|ticks| ticks <= TOLD_BEHIND_A_HEAL),
        "[{label}] (1) nothing is left of the second player within {TOLD_BEHIND_A_HEAL} ticks: {gone:?}"
    );
}

/// ★ G-LATE-GRANT 5: in a star system.
#[test]
fn g_late_grant_5_a_login_and_its_log_out_come_to_a_star_system_together() {
    a_login_and_its_log_out_come_together("G-LATE-GRANT 5", floats_in_system_7, 0x0051_9B16);
}

/// ★ G-LATE-GRANT 6: in a planet's realm (HR4).
#[test]
fn g_late_grant_6_a_login_and_its_log_out_come_to_a_planet_together() {
    a_login_and_its_log_out_come_together("G-LATE-GRANT 6", floats_beside_planet_7, 0x0051_9B17);
}

/// When the second player logs out beside the cable that breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LogsOut {
    /// While the cable is out.
    InTheCut,
    /// Just before it breaks: the login and the log-out came together, from behind a broken line to the gateway.
    JustBefore,
}

/// ★ G-LATE-GRANT 7 to 10 (written before their run): the second player logs in, and behind the ask for their record the cable
/// between the realm's computer and the orchestrator breaks for [`CABLE_OUT`] ticks. The player logs out ([`LogsOut`]). With the
/// shipped leases the directory takes each player of that computer for lost and marks them. Required: (0) it marked both players, or
/// the tape tells nothing; (1) at most [`GONE_BEHIND_THE_HEAL`] ticks behind the heal nothing is left of the second player, and no
/// mark stands (the realm hears its own head within 10 ticks, the record goes in one round trip, and a mark looks once in 8 ticks).
///
/// PREDICTED on the text before: FAILS at (1), for good: the record of a player whom nobody holds, and its mark. RUN: the record stands
/// in each case. Its mark stands for good where the player logged out just before the cut; where they logged out in it, the asks that
/// the login had repeated until the pause came at the heal and renewed the record, so its mark went (NOT PREDICTED). (FOUND by the
/// sweep of random faults: the hull rig's seed 0x19eed00092.)
///
/// **Example.** A player closes the window in the moment in which the cable of their planet's computer breaks. Eight seconds later the
/// cable is whole. Before, the orchestrator waited for good for a saved player to bring back, whom nobody had lost.
fn the_cable_breaks_behind_a_login(
    label: &str,
    rig: fn(u64) -> Leaver,
    seed: u64,
    logs_out: LogsOut,
) {
    let mut run = rig(seed);
    let home = run.home.node;
    if logs_out == LogsOut::JustBefore {
        hold_link(&run.fabric, GATEWAY, home, true);
        a_second_player_logs_in(&mut run);
        with_client_on(&mut run.topo, WATCHER, ScriptedClient::send_bye);
        let _ = run.until(10, |_| false);
        hold_link(&run.fabric, GATEWAY, home, false);
        let named = run.until(40, |run| left_beside_the_first_player(run).0.len() == 2);
        assert!(
            named.is_some(),
            "[{label}] the fixture: the directory made the second player's record"
        );
        run.cut_from_the_orchestrator(true);
        let _ = run.until(CABLE_OUT, |_| false);
    } else {
        a_second_player_logs_in(&mut run);
        let asked = run.until(40, |run| left_beside_the_first_player(run).1.len() == 2);
        assert!(
            asked.is_some(),
            "[{label}] the fixture: the realm asked for the second player's record"
        );
        hold_link(&run.fabric, ORCH, home, true);
        let _ = run.until(6, |_| false);
        hold_link(&run.fabric, home, ORCH, true);
        let _ = run.until(CABLE_OUT / 2, |_| false);
        with_client_on(&mut run.topo, WATCHER, ScriptedClient::send_bye);
        let _ = run.until(CABLE_OUT / 2, |_| false);
    }
    let states = saga_states(&mut run.topo);
    let marks = states.iter().filter(|state| state.starts_with("ReHoming"));
    assert_eq!(
        marks.count(),
        2,
        "[{label}] (0) the directory marked both players: {states:?}"
    );
    run.cut_from_the_orchestrator(false);
    let gone = run.until(400, the_first_player_is_alone);
    println!(
        "[{label}] reading: nothing is left of the second player {gone:?} ticks behind the heal; {:?}; {:?}",
        left_beside_the_first_player(&mut run),
        saga_states(&mut run.topo)
    );
    assert!(
        gone.is_some_and(|ticks| ticks <= GONE_BEHIND_THE_HEAL),
        "[{label}] (1) nothing is left of the second player within {GONE_BEHIND_THE_HEAL} ticks: {gone:?}"
    );
}

/// ★ G-LATE-GRANT 7: in a star system, in the cut.
#[test]
fn g_late_grant_7_the_cable_of_a_star_system_breaks_behind_a_login() {
    let rig = floats_in_system_7;
    the_cable_breaks_behind_a_login("G-LATE-GRANT 7", rig, 0x0051_9B18, LogsOut::InTheCut);
}

/// ★ G-LATE-GRANT 8: in a planet's realm (HR4), in the cut.
#[test]
fn g_late_grant_8_the_cable_of_a_planet_breaks_behind_a_login() {
    let rig = floats_beside_planet_7;
    the_cable_breaks_behind_a_login("G-LATE-GRANT 8", rig, 0x0051_9B19, LogsOut::InTheCut);
}

/// ★ G-LATE-GRANT 9: in a star system, just before the cut.
#[test]
fn g_late_grant_9_the_cable_of_a_star_system_breaks_behind_a_log_out() {
    let rig = floats_in_system_7;
    the_cable_breaks_behind_a_login("G-LATE-GRANT 9", rig, 0x0051_9B1A, LogsOut::JustBefore);
}

/// ★ G-LATE-GRANT 10: in a planet's realm (HR4), just before the cut.
#[test]
fn g_late_grant_10_the_cable_of_a_planet_breaks_behind_a_log_out() {
    let rig = floats_beside_planet_7;
    the_cable_breaks_behind_a_login("G-LATE-GRANT 10", rig, 0x0051_9B1B, LogsOut::JustBefore);
}

/// ★ G-LATE-GRANT 11 (written before its run): ordinary play on a good line. The second player logs out n ticks behind their first
/// word, for each n from 1 to 12, on one and the same tape until then. Required: [`GONE_BEHIND_THE_HEAL`] ticks later nothing is left
/// of them, whatever n is; and at least one of the log-outs came before the directory's answer, or the tapes tell nothing.
///
/// PREDICTED on the text before: FAILS for two to four of the twelve. RUN: for two of them, 4 and 5 ticks behind the first word.
///
/// **Example.** A player clicks Play, sees that they are on the wrong account, and closes the window within half a second.
#[test]
fn g_late_grant_11_who_logs_out_in_the_first_moment_of_a_login_leaves_nothing() {
    let mut left = Vec::new();
    let mut before_the_answer = 0;
    for ticks in 1..=12_u64 {
        let mut run = floats_in_system_7(0x0051_9B20);
        let client = watcher_client(&run.fabric, &Stick::default());
        run.topo.add_node(Box::new(client));
        let _ = run.until(ticks, |_| false);
        with_client_on(&mut run.topo, WATCHER, ScriptedClient::send_bye);
        let _ = run.until(GONE_BEHIND_THE_HEAL, |_| false);
        before_the_answer += stats(&mut run.topo, SHARD).ended_logins_heard;
        if !the_first_player_is_alone(&mut run) {
            left.push((ticks, left_beside_the_first_player(&mut run)));
        }
    }
    println!(
        "G-LATE-GRANT 11: {before_the_answer} of 12 log-outs came before the directory's answer; left: {left:?}"
    );
    assert!(
        left.is_empty(),
        "something is left of the second player: {left:?}"
    );
    assert!(before_the_answer > 0, "a log-out came before the answer");
}

// ── ★ G-CHILD-SAYS 7 to 9 (F8-16c; ruling PH83; the step 1 plan's §3.125, rule B-4): A PARENT'S COMPUTER STARTS AGAIN ────────
//
// A realm says once what it is and how far it is seen, and its parent keeps both words in its computer's memory. A parent
// that starts again knows neither, and a child that runs on does not know that. Each gate was written before its run.

/// How long a parent may take to know its child again (ticks, 3 s).
const KNOWS_ITS_CHILD: u64 = 60;

/// The forest that a new process of `realm` builds: the realms of `of`, each one (its name, its parent, its centre in the
/// parent's frame, the size of its shell and the parent's tier).
fn a_new_forest(
    realm: RealmId,
    of: &[(RealmId, Option<RealmId>, DVec3, f64, Tier)],
) -> vd_sim::stub::RealmRegions {
    let regions = of.iter().map(|(name, parent, centre_m, shell_m, tier)| {
        live_region(*name, *parent, *centre_m, *shell_m, *tier)
    });
    vd_sim::stub::RealmRegions::new(regions.collect()).with_own_realm(realm)
}

/// One machine runs the computers of System 7 and of a ship that is parked there, and the machine stops. System 7's computer
/// starts again 20 ticks later with its number and its ships. A player logs in beside the berth, so System 7 asks for the
/// ship's computer at each shipped beat (10 ticks). `later` ticks behind the login that computer starts, with a new number,
/// as each process that the launcher starts. The orchestrator stands far from System 7's computer, so each of its words
/// there comes up to 5 ticks later. The ticks from the ship's start until System 7 took what the ship is and how far it is
/// seen, or `None` where it did not within [`KNOWS_ITS_CHILD`].
fn a_ship_starts_behind_its_star_system(later: u64) -> Option<u64> {
    let fabric = FaultFabric::with_lane_order(0x0051_9470 + later, 2);
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (cluster, _store) = hull_crossing_cluster_d3(&fabric, 8, &[SPARE], Some(leases));
    let shell_m = 1.0e6;
    let (mut topo, _, first) = boot_hull_rig(cluster, &fabric, &Stick::default(), shell_m, true);
    let [mut system_7, ship] = [SHARD, HULL_NODE].map(|node| {
        let boot = boot_of(&mut topo, node);
        fabric.crash(node);
        boot
    });
    system_7.forest = a_new_forest(
        SYSTEM,
        &[
            (galaxy(), None, DVec3::ZERO, 1.0e12, Tier::Galaxy),
            (SYSTEM, Some(galaxy()), DVec3::ZERO, shell_m, Tier::Galaxy),
            (
                hull_realm(),
                Some(SYSTEM),
                BERTH_M,
                HULL_SHELL_M,
                Tier::Fine,
            ),
        ],
    );
    frees_the_realms_of(&mut topo, HULL_NODE);
    let _ = both_until(&mut topo, 20, |_| false);
    starts_with(&mut topo, &fabric, SHARD, system_7);
    topo.add_node(Box::new(watcher_client(&fabric, &Stick::default())));
    let logged = both_until(&mut topo, 400, |topo| {
        the_watcher(topo, first).is_some_and(|player| simulates_on(topo, SHARD, player))
    });
    assert!(
        logged.is_some(),
        "[G-CHILD-SAYS 7] the fixture: a player logs in on System 7's new process"
    );
    let _ = both_until(&mut topo, later, |_| false);
    let far = LinkPolicy {
        max_extra_delay_ticks: 5,
        ..LinkPolicy::default()
    };
    fabric.set_policy(ORCH, SHARD, far);
    starts_with(&mut topo, &fabric, SPARE, ship);
    world_of(&mut topo, SPARE).insert_resource(vd_sim::stub::drive::OwnBody(Some(hull_body())));
    both_until(&mut topo, KNOWS_ITS_CHILD, |topo| {
        let system_7 = stats(topo, SHARD);
        (system_7.child_facts_received > 0) & (system_7.reach_received > 0)
    })
}

/// ★ G-CHILD-SAYS 7 (rule B-4): the ship's computer starts at each tick of the half second in which System 7 asks for it.
/// The ship asks for its parent's computer at the same beat, so in some of them its first words come before System 7 hears
/// the new number. Required in each one: System 7 takes the ship's facts and its reach within three seconds. PREDICTED on
/// the text before the rule: FAILS in at least one of the ten (System 7 refuses the facts, takes them all the same as the
/// sign that the ship heard where it stands, and never asks again).
///
/// **Example.** The machine that runs the computers of System 7 and of a freighter stops and starts again. A pilot walks
/// aboard and pushes the stick. Before the cure the freighter stood still for good, because System 7 did not know its mass.
#[test]
fn g_child_says_7_a_ship_that_starts_behind_its_star_system_says_what_it_is() {
    let told: Vec<Option<u64>> = (0..10).map(a_ship_starts_behind_its_star_system).collect();
    println!(
        "[G-CHILD-SAYS 7] reading: the ticks until System 7 knows the ship, by the ticks between the player's login and the \
         start of the ship's computer: {told:?}"
    );
    assert!(
        told.iter().all(Option::is_some),
        "[G-CHILD-SAYS 7] System 7 knows the ship within {KNOWS_ITS_CHILD} ticks of its start: {told:?}"
    );
}

/// ★ G-CHILD-SAYS 8 and 9 (rule B-4 (i)): the computer of the far realm starts again with its number, 20 ticks after its
/// death, and the realm in it that holds the player runs on. Required: the new process takes how far that realm is seen
/// within three seconds. Both realms run with the forest that `forest` gives, so the new process knows no word that the old
/// one heard. PREDICTED on the text before the rule: FAILS in both (a planet and a star system say their reach once, and
/// nobody asks them again).
fn a_parent_that_starts_again_knows_its_child(
    label: &str,
    mut run: Leaver,
    forest: fn(RealmId) -> vd_sim::stub::RealmRegions,
) {
    run.stick.set(0);
    let parent = run.far.node;
    for side in [run.home, run.far] {
        *world_of(&mut run.topo, side.node).resource_mut::<vd_sim::stub::RealmRegions>() =
            forest(side.realm);
    }
    let _ = run.until(60, |_| false);
    let before = stats(&mut run.topo, parent).reach_received;
    let mut boot = boot_of(&mut run.topo, parent);
    boot.forest = forest(run.far.realm);
    run.fabric.crash(parent);
    let _ = run.until(20, |_| false);
    starts_with(&mut run.topo, &run.fabric, parent, boot);
    let took = run.until(KNOWS_ITS_CHILD, |run| {
        stats(&mut run.topo, parent).reach_received > 0
    });
    let child = run.home.node;
    let (up, down) = (stats(&mut run.topo, parent), stats(&mut run.topo, child));
    println!(
        "[{label}] reading: the old process took {before} reaches; the new one its first after {took:?} ticks; it owed \
         {} children their lineage by their computer, said it {} times and refused {} reaches; the child said its reach \
         {} times and heard its lineage {} times ({} live bits of it refused, {} taken)",
        up.lineage_owed_at_computer,
        up.lineage_stated,
        up.reach_unattested + up.reach_misrouted,
        down.reach_sent,
        down.lineage_applied,
        up.child_live_unattested + up.child_live_misrouted,
        up.child_live_received,
    );
    assert!(
        took.is_some(),
        "[{label}] the new process knows how far its child is seen within {KNOWS_ITS_CHILD} ticks"
    );
}

/// ★ G-CHILD-SAYS 8. **Example.** Players built a lamp on a station in System 7 that is seen from another star. The galaxy's
/// computer starts again. System 7 tells it again how far its light goes, and the lamp stays in the far sky.
#[test]
fn g_child_says_8_a_galaxy_that_starts_again_hears_how_far_its_star_system_is_seen() {
    a_parent_that_starts_again_knows_its_child(
        "G-CHILD-SAYS 8",
        a_player_leaves_system_7_on(FaultFabric::with_lane_order(0x0051_9480, 2), &[]),
        forest_of,
    );
}

/// ★ G-CHILD-SAYS 9: the second pair of realms (HR4), a planet in its star system.
#[test]
fn g_child_says_9_a_star_system_that_starts_again_hears_how_far_its_planet_is_seen() {
    a_parent_that_starts_again_knows_its_child(
        "G-CHILD-SAYS 9",
        a_player_leaves_planet_7_on(FaultFabric::with_lane_order(0x0051_9481, 2), &[]),
        |realm| {
            a_new_forest(
                realm,
                &[
                    (SYSTEM, None, DVec3::ZERO, 1.0e9, Tier::Galaxy),
                    (
                        PLANET,
                        Some(SYSTEM),
                        PLANET_AT_M,
                        PLANET_SHELL_M,
                        Tier::Fine,
                    ),
                ],
            )
        },
    );
}

/// Step at most 1 500 ticks until the thing is at `node` with no hand-over open: each head of the thing that the steps
/// passed (its holder and fence, the first one now), and the ticks, or `None`.
fn the_heads_until_settled(
    run: &mut Leaver,
    node: NodeId,
) -> (Vec<Option<(NodeId, Fence)>>, Option<u64>) {
    let mut holders =
        vec![head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence))];
    for n in 1..=1_500_u64 {
        let _ = run.until(1, |_| false);
        let head =
            head_of(&mut run.topo, run.key).map(|record| (record.authority.node(), record.fence));
        if holders.last() != Some(&head) {
            holders.push(head);
        }
        if run.is_settled_at(node) {
            return (holders, Some(n));
        }
    }
    (holders, None)
}

/// ★ G-DEST-RESTART b ((tttt)'s second window; F6-5; the step 1 plan's §3.98; written after cell (a) PASSED, before its own
/// first run): THE DESTINATION STARTS AGAIN AFTER ITS PROMOTE, on the shipped mesh (a process that dies takes its held
/// messages with it, S0's H22). The player flies out of System 7. The galaxy's shard promotes it, and its acknowledgement
/// reaches the orchestrator, but its word "the player is here" and its frames wait on its link to the gateway, so the
/// hand-over waits for its delivery. Then the galaxy's shard crashes, a new process with its number starts 20 ticks later,
/// and its link to the gateway is good again. The stick stays outward. The claims are cell (a)'s: (1) at most one live
/// shard simulates the player at each tick; (2) within 1 500 ticks of the restart the player is in the galaxy with no
/// hand-over open; (3) the stick answers there as it did before the player left.
///
/// Example: a player flies out of System 7 into the galaxy, and the galaxy's computer starts again after it took the
/// player, before the client saw the galaxy. The player ends in the galaxy, and its stick works.
///
/// Predicted on `c19c2eac` (read in the code, NOT RUN): (1) and (2) PASS: the hand-over's re-drive at its deadline lands
/// the player at the new process from its flushed bytes and promotes it there, that process's word opens the galaxy's
/// picture, and the hand-over ends; (3) FAILS: the gateway sent the input slot once, to the old process, so the new
/// process drops each stick.
#[test]
fn g_dest_restart_b_a_destination_that_starts_again_after_its_promote_keeps_the_stick() {
    let label = "G-DEST-RESTART b";
    let (mut run, _store) = a_player_leaves_system_7_on_the_mesh(0x0051_9324);
    let (out, stick_before) = run.stick_at_home();
    let (committed, _) = run.fly_to_the_commit();
    let (far, thing) = (run.far.node, run.thing);
    // The galaxy's word and its frames wait on its link to the gateway.
    hold_link(&run.fabric, far, GATEWAY, true);
    let promoted = run.until(40, |run| {
        simulates_on(&mut run.topo, far, thing) & a_saga_in(&mut run.topo, "promote_acked: true")
    });
    let state_then = saga_states(&mut run.topo);
    a_shard_starts_again(&mut run, far);
    hold_link(&run.fabric, far, GATEWAY, false);
    let (holders, settled) = the_heads_until_settled(&mut run, far);
    let left = saga_states(&mut run.topo);
    let (pictures, chain) = pictures_and_chain(&mut run.topo);
    let gateway = gateway_stats(&mut run.topo);
    let (no_copy_answers, no_copy_re_homes) = {
        let sagas =
            world_of(&mut run.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        (
            sagas.promote_no_copy_answers(),
            sagas.promote_no_copy_rehomes(),
        )
    };
    let stick_after = run.stick_answers(far, out);
    println!(
        "[{label}] reading: out after {committed:?} ticks; the galaxy promoted the player and the orchestrator holds its \
         acknowledgement after {promoted:?} more (the hand-overs {state_then:?}); after its restart the heads {holders:?}; \
         in the galaxy with no hand-over open after {settled:?} ticks, else live {left:?}; the pictures {pictures:?}, the \
         chain {chain:?}; heads of the player that moved the session {}, that moved nothing {}; promotes answered \"no \
         copy\" {no_copy_answers}, re-homes by those answers {no_copy_re_homes}; at most {} live shards simulated the \
         player; the stick before {stick_before:?} and after {stick_after:?}",
        gateway.player_heads_applied, gateway.player_heads_idle, run.most,
    );
    assert!(
        committed.is_some() & promoted.is_some(),
        "[{label}] the fixture: the player leaves, and the galaxy promotes it",
    );
    assert!(
        run.most <= 1,
        "[{label}] (1) at most one live shard simulates the player at each tick: {}",
        run.most,
    );
    assert!(
        settled.is_some(),
        "[{label}] (2) within 1 500 ticks of the restart the player is in the galaxy with no hand-over open: {left:?}",
    );
    assert_eq!(
        stick_after, stick_before,
        "[{label}] (3) the stick answers in the galaxy as it did before the player left",
    );
}

// ── ★ F6-4: the wait for the picture asks about its own session (ruling PH74; the step 1 plan's §3.104 item 4, gate 6) ──

/// ★ F6-4's watcher: a second client with its own account, its stick on the first axis as the cell's player's.
const WATCHER: NodeId = NodeId(101);
const WATCHER_ACCOUNT: vd_core::ids::AccountId = vd_core::ids::AccountId(1001);

/// ★ F6-4: how long the link from the destination's shard to the gateway is held, in ticks (2 s at 20 Hz).
const OWN_PICTURE_HOLD_TICKS: usize = 40;

/// ★ F6-4: the scripted watcher.
fn watcher_client(fabric: &FaultFabric, stick: &Stick) -> ScriptedClient {
    let held_stick = stick.clone();
    vd_tests::p1_client(fabric, WATCHER, WATCHER_ACCOUNT, move |_view| {
        let mut movement = [0.0_f32; 3];
        #[allow(clippy::cast_precision_loss)]
        let value = held_stick.0.load(std::sync::atomic::Ordering::SeqCst) as f32;
        movement[0] = value;
        Some(vd_harness::client::InputCmd {
            movement,
            look: [0.0, 0.0],
        })
    })
}

/// ★ F6-4: one tick with the input of both clients resumed (a scripted client pauses at the marker that it stamps).
fn step_both(topo: &mut Topology) {
    for node in [vd_tests::rigs::CLIENT, WATCHER] {
        if let Some(client) = topo
            .node_mut(node)
            .and_then(|n| n.as_any_mut())
            .and_then(|any| any.downcast_mut::<ScriptedClient>())
        {
            client.resume_input();
        }
    }
    topo.step();
}

/// ★ F6-4: [`step_both`] at most `max` ticks until `cond` holds; the count of steps it took, or `None`.
fn both_until(
    topo: &mut Topology,
    max: u64,
    mut cond: impl FnMut(&mut Topology) -> bool,
) -> Option<u64> {
    (1..=max).find(|_| {
        step_both(topo);
        cond(topo)
    })
}

/// ★ F6-4: the player of the gateway's session that is not `subject`'s (the watcher's).
fn the_watcher(topo: &mut Topology, subject: EntityId) -> Option<EntityId> {
    let sessions = world_of(topo, GATEWAY).resource::<GatewaySessions>();
    sessions
        .sessions()
        .filter_map(|s| sessions.entity_of(s))
        .find(|e| *e != subject)
}

/// ★ G-OWN-PICTURE-E2E (F6-4; ruling PH74; the step 1 plan's §3.104 item 4, gate 6; written before its run): the watcher
/// walks from the login realm (on `source`) into the realm of `dest` and stops there. Then the cell's player walks the
/// same way, and at its commit the link from `dest` to the gateway is held for [`OWN_PICTURE_HOLD_TICKS`]. Required: (i)
/// at each tick of the hold, the player's hand-over is live, its state does not read `dest_delivered: true`, and the
/// player's picture of `source` stays open; (ii) after the hold, the hand-over ends within 60 ticks, and `dest`
/// simulates the player. PREDICTED on `1f2b54ac`: (i) FAILS (the watcher's earlier frames report the hand-over, and its
/// release closes the player's picture of `source` during the hold); (ii) PASSES.
#[allow(clippy::too_many_arguments)]
fn own_picture_e2e(
    label: &str,
    topo: &mut Topology,
    fabric: &FaultFabric,
    stick: &Stick,
    session: SessionId,
    subject: EntityId,
    source: NodeId,
    dest: NodeId,
) {
    let watcher_stick = Stick::default();
    topo.add_node(Box::new(watcher_client(fabric, &watcher_stick)));
    let logged = both_until(topo, 400, |t| {
        the_watcher(t, subject).is_some_and(|w| simulates_on(t, source, w))
    });
    assert!(
        logged.is_some(),
        "[{label}] the fixture: the watcher logs in on {source:?}"
    );
    let watcher = the_watcher(topo, subject).expect("the watcher's player");
    watcher_stick.set(1);
    let arrived = both_until(topo, 1_200, |t| {
        crossed_to(t, dest, watcher) && live_sagas(t) == 0
    });
    watcher_stick.set(0);
    assert!(
        arrived.is_some(),
        "[{label}] the fixture: the watcher walks into the realm of {dest:?}: sagas {:?}",
        saga_states(topo)
    );
    stick.set(1);
    let committed = both_until(topo, 600, |t| entity_head_node(t, subject) == Some(dest));
    assert!(
        committed.is_some(),
        "[{label}] the fixture: the player's crossing into the realm of {dest:?} commits"
    );
    hold_link(fabric, dest, GATEWAY, true);
    let mut readings = Vec::new();
    let mut states_seen = Vec::new();
    for _ in 0..OWN_PICTURE_HOLD_TICKS {
        step_both(topo);
        let states = saga_states(topo);
        states_seen.push(states.clone());
        let read_delivered = states.iter().any(|s| s.contains("dest_delivered: true"));
        let source_open = world_of(topo, GATEWAY)
            .resource::<GatewaySessions>()
            .open_subs_of(session)
            .iter()
            .any(|(node, _)| *node == source);
        readings.push((states.len(), read_delivered, source_open));
    }
    hold_link(fabric, dest, GATEWAY, false);
    let ended = both_until(topo, 60, |t| {
        live_sagas(t) == 0 && simulates_on(t, dest, subject)
    });
    stick.set(0);
    let first_bad = readings
        .iter()
        .position(|&(live, read_delivered, source_open)| {
            (live != 1) | read_delivered | !source_open
        });
    println!(
        "[{label}] reading: the first tick of the hold that breaks (i): {first_bad:?} of {OWN_PICTURE_HOLD_TICKS} \
         (its reading (live hand-overs, read delivered, the source's picture open): {:?}); the hand-over ended {ended:?} \
         ticks after the hold",
        first_bad.map(|i| readings[i]),
    );
    println!(
        "[{label}] reading: the hand-overs at the hold's first tick {:?} and at its last tick {:?}; the first tick of \
         the hold with the source's picture closed {:?}, with no live hand-over {:?}",
        states_seen.first(),
        states_seen.last(),
        readings.iter().position(|r| !r.2),
        readings.iter().position(|r| r.0 == 0),
    );
    assert_eq!(
        (first_bad, ended.is_some()),
        (None, true),
        "[{label}] (i) the first tick of the hold where the hand-over is not live, reads its destination delivered or \
         closed the player's picture of the source; (ii) the hand-over ends within 60 ticks after the hold"
    );
}

#[test]
fn g_own_picture_e2e_a_star_system_into_the_galaxy_with_a_watcher_there() {
    let fabric = FaultFabric::new(0x0051_9364, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_hull_cell(&fabric, &stick, 20.0, false);
    own_picture_e2e(
        "G-OWN-PICTURE-E2E (a)",
        &mut topo,
        &fabric,
        &stick,
        session,
        subject,
        SHARD,
        GALAXY,
    );
}

#[test]
fn g_own_picture_e2e_b_a_planet_into_its_star_system_with_a_watcher_there() {
    let fabric = FaultFabric::new(0x0051_9365, 2);
    let stick = Stick::default();
    let (mut topo, session, subject) = boot_planet_cell(&fabric, &stick);
    own_picture_e2e(
        "G-OWN-PICTURE-E2E (b)",
        &mut topo,
        &fabric,
        &stick,
        session,
        subject,
        SHARD,
        DEST,
    );
}

// ── ★ M17 (F8-11 part A; ruling PH80; the step 1 plan's §3.110 item 4 (8)): a late promote after a run of "no copy"
// answers ──

/// ★ M17's seed: the mesh's draw of the order between two lanes. The tape reads its events at each tick, never at a
/// fixed tick.
const M17_SEED: u64 = 0x0051_9380;

/// The newest of `copies` that the orchestrator sent `to`: a promote of the subject `key`.
fn newest_promote_to(copies: &[SentCopy], to: NodeId, key: DirectoryKey) -> Option<SentCopy> {
    copies
        .iter()
        .rev()
        .find(|copy| {
            let promote = match postcard::from_bytes::<InterShardFlow>(&copy.bytes) {
                Ok(InterShardFlow::Promote(cmd)) => cmd.subject == key,
                _ => false,
            };
            (copy.from == ORCH) & (copy.to == to) & promote
        })
        .cloned()
}

/// Whether `node` holds a copy of the player `thing` that the directory granted.
fn granted_on(topo: &mut Topology, node: NodeId, thing: EntityId) -> bool {
    world_of(topo, node)
        .resource::<vd_sim::stub::Dots>()
        .0
        .values()
        .any(|dot| (dot.entity == thing) & dot.granted)
}

/// ★ [`a_player_leaves_system_7_on_the_mesh`] with the shipped cloud D-3 set armed (S0's H21; the reaper off, as in
/// the sweep's rigs): each holder renews its leases, a shard whose lease is not confirmed past the grace pauses (F8-3),
/// and a rule that reads a death acts only past the reassign horizon (F8-1).
///
/// ★ ADDED BY F8-11 (§3.110 item 9): M17 first ran on the test profile, whose leases are inert. There a shard that is
/// only cut off is dead at the latch (the horizon 0), and nothing pauses it, so no rule can keep one holder in a cut.
///
/// Example: the galaxy's computer loses its link to the orchestrator for 20 s. On this mesh it pauses the player 3 s
/// after its last confirmation, and the orchestrator gives the player to another computer only 7 s after the first
/// failed message.
fn a_player_leaves_system_7_on_the_cloud_mesh(seed: u64) -> (Leaver, MemStore) {
    let leases = RigD3::cloud_without_reaper(RIG_TICK_HZ);
    let (run, store) = a_player_in_system_7_with(seed, leases, 20.0, false);
    run.stick.set(1);
    (run, store)
}

/// A player who stands still in System 7 (its shell `shell_m` metres), with the shipped re-dials and the leases `leases`. An
/// empty ship is parked beside them where `berth` says so.
fn a_player_in_system_7_with(
    seed: u64,
    leases: RigD3,
    shell_m: f64,
    berth: bool,
) -> (Leaver, MemStore) {
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let (cluster, store) = hull_crossing_cluster_d3(&fabric, 8, &[], Some(leases));
    let run = a_player_in_system_7_on(fabric, cluster, shell_m, berth);
    (run, store)
}

/// [`a_player_in_system_7_with`] on the cluster `cluster` (built on the network `fabric`).
fn a_player_in_system_7_on(
    fabric: FaultFabric,
    cluster: Topology,
    shell_m: f64,
    berth: bool,
) -> Leaver {
    let stick = Stick::default();
    let (topo, _session, player) = boot_hull_rig(cluster, &fabric, &stick, shell_m, berth);
    Leaver {
        fabric,
        topo,
        stick,
        key: DirectoryKey::Entity(player),
        thing: player,
        home: FROM_SYSTEM_7,
        far: INTO_THE_GALAXY,
        shards: HULL_RIG_SHARDS.to_vec(),
        trace: Trace::default(),
        most: 0,
    }
}

/// The readings of M17's tape up to the re-home's commit.
struct M17Window {
    committed: Option<u64>,
    answered: Option<u64>,
    granted: Option<u64>,
    promote: bool,
    flipped: Option<u64>,
    re_homed: Option<u64>,
    state_then: Vec<String>,
}

impl M17Window {
    /// Whether the tape had its window: the player leaves, the galaxy answers "no copy" 4 times, its copy is granted, a
    /// kept promote flips it, and the re-home commits.
    fn held(&self) -> bool {
        self.committed.is_some()
            & self.answered.is_some()
            & self.granted.is_some()
            & self.promote
            & self.flipped.is_some()
            & self.re_homed.is_some()
    }
}

/// Whether a hand-over is live and the gateway answered its prepare.
fn is_past_its_prepare(topo: &mut Topology) -> bool {
    let states = saga_states(topo);
    states.iter().any(|state| !state.starts_with("Preparing"))
}

/// M17's tape up to the re-home's commit. After it, both links between the galaxy and the orchestrator are cut, and the
/// stick turns inward, so that the player stays at System 7.
///
/// ★ CORRECTED BY F8-16a (rule 8; NOT PREDICTED BY NAME): the gateway's link to the galaxy was cut before the hand-over began,
/// and a computer that the gateway does not hear gets no player any more. Now it is cut in the tick in which the prepare is
/// answered, some ticks before the commit; the claims of M17 and M17b are the same.
fn m17_to_the_re_homes_commit(run: &mut Leaver) -> M17Window {
    let (home, far, thing, key) = (run.home.node, run.far.node, run.thing, run.key);
    run.fabric.keep_sent(MsgClass::Saga);
    let ready = run.until(1_200, |run| is_past_its_prepare(&mut run.topo));
    hold_link(&run.fabric, GATEWAY, far, true);
    let (more, _) = run.fly_to_the_commit();
    let committed = ready.zip(more).map(|(ready, more)| ready + more);
    let answered = run.until(400, |run| stats(&mut run.topo, far).promotes_no_copy >= 4);
    hold_link(&run.fabric, GATEWAY, far, false);
    let granted = run.until(100, |run| granted_on(&mut run.topo, far, thing));
    hold_link(&run.fabric, far, ORCH, true);
    let promote = newest_promote_to(&run.fabric.take_sent(), far, key);
    if let Some(copy) = &promote {
        let _ = run.fabric.send_again(copy);
    }
    let flipped = run.until(40, |run| simulates_on(&mut run.topo, far, thing));
    hold_link(&run.fabric, ORCH, far, true);
    let re_homed = run.until(400, |run| {
        head_of(&mut run.topo, run.key).is_some_and(|record| record.authority.node() == home)
    });
    let state_then = saga_states(&mut run.topo);
    run.stick.set(-1);
    M17Window {
        committed,
        answered,
        granted,
        promote: promote.is_some(),
        flipped,
        re_homed,
        state_then,
    }
}

/// The re-homes by a run of "no copy" answers, as the orchestrator counts them.
fn rehomes_by_a_run(run: &mut Leaver) -> (u64, u64) {
    let sagas = world_of(&mut run.topo, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
    (
        sagas.promote_no_copy_answers(),
        sagas.promote_no_copy_rehomes(),
    )
}

/// ★ M17 (F8-11 part A; §3.110 item 4 (8); written before its run; ★ CORRECTED BY §3.110 item 9): THE RED RUN OF
/// (nnnnnn) ON THE MESH. A player flies out of System 7 into the galaxy with its stick held outward. The gateway's link
/// to the galaxy is cut some ticks before the commit, so the galaxy holds no copy and answers "no copy" to each promote; the
/// orchestrator keeps its saga lane's copies. When the galaxy has answered "no copy" 4 times, the gateway's link heals.
/// When the galaxy's copy is granted, the galaxy's link to the orchestrator is cut (its acknowledgement waits), and the
/// newest kept promote goes again. When the galaxy simulates the player, the orchestrator's link to the galaxy is cut
/// too (the order to demote waits). At the re-home's commit (the head names System 7) the stick turns inward, so that
/// the player stays at System 7; 12 ticks later both links heal.
///
/// The claims: (1) at most one live shard simulates the player at each tick; (2) within 1 500 ticks of the heal the
/// player is at System 7 with no hand-over open; (3) one re-home by the run of answers; (4) (ADDED by the correction)
/// no rule of a death ends the wait: the galaxy's own answer ends it.
///
/// **Example.** A player walks from System 7 into the galaxy while the gateway's link to the galaxy is cut. The link
/// heals just before the run of "no copy" answers ripens, so the galaxy's copy is granted, and a promote that was in
/// flight flips it. The re-home gives the player back to System 7: System 7 must not take the player while the galaxy
/// still simulates it.
///
/// Predicted on the scaffold (`95815390` with the new tests only): (1) FAILS (two shards: System 7 takes the player at
/// the re-home's commit, and the galaxy holds it until the order lands); (2) and (3) PASS. After the build: each claim
/// PASSES. Where the run ripens before the galaxy's flip, the tape has no window (the fixture fails), and the tape is
/// written again before the build.
///
/// ★ CORRECTED BY F8-11 (§3.110 item 9; NOT PREDICTED): on the build, on the test profile's mesh, (1) FAILED (2
/// shards): the orchestrator latched the cut-off galaxy dead 6 ticks after the commit, the reassign horizon there is 0
/// (the renewals are off; F8-1), so the deadline 8 ticks after the commit ended the wait by the galaxy's death while
/// the galaxy still simulated. The tape now runs on the shipped cloud D-3 set
/// ([`a_player_leaves_system_7_on_the_cloud_mesh`]), and claim (4) checks that the short cut ends by the galaxy's own
/// answer. Predicted on the build: each claim PASSES; under control (1) (the wait off), (1) FAILS.
#[test]
fn m17_a_late_promote_after_a_run_of_no_copy_answers_makes_no_second_holder() {
    let label = "M17";
    let (mut run, _store) = a_player_leaves_system_7_on_the_cloud_mesh(M17_SEED);
    let (home, far) = (run.home.node, run.far.node);
    let window = m17_to_the_re_homes_commit(&mut run);
    let _ = run.until(12, |_| false);
    hold_link(&run.fabric, far, ORCH, false);
    hold_link(&run.fabric, ORCH, far, false);
    let settled = run.until(1_500, |run| run.is_settled_at(home));
    let (answers, rehomes) = rehomes_by_a_run(&mut run);
    let deaths = dest_unreachable_resolutions(&mut run.topo);
    println!(
        "[{label}] reading: out after {:?} ticks; the galaxy's fourth \"no copy\" after {:?} more; its copy granted \
         after {:?} more; a kept promote sent again {}; the galaxy simulated after {:?} more; the re-home's commit \
         after {:?} more ({:?}); at System 7 with no hand-over open {settled:?} ticks after the heal, else live {:?}; \
         the answers that armed a run {answers}, the re-homes by a run {rehomes}; the waits ended by a death {deaths}; \
         at most {} live shards simulated the player",
        window.committed,
        window.answered,
        window.granted,
        window.promote,
        window.flipped,
        window.re_homed,
        window.state_then,
        saga_states(&mut run.topo),
        run.most,
    );
    assert!(
        window.held(),
        "[{label}] the fixture: the player leaves, the galaxy answers \"no copy\" 4 times, its copy is granted, a kept \
         promote flips it, and the re-home commits",
    );
    assert!(
        run.most <= 1,
        "[{label}] (1) at most one live shard simulates the player at each tick: {}",
        run.most,
    );
    assert!(
        settled.is_some(),
        "[{label}] (2) within 1 500 ticks of the heal the player is at System 7 with no hand-over open: {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        rehomes, 1,
        "[{label}] (3) one re-home by the run of answers"
    );
    assert_eq!(deaths, 0, "[{label}] (4) no rule of a death ends the wait");
}

/// ★ M17b (F8-11 part A; ADDED BY §3.110 item 9, written before its run): THE LONG CUT. M17's tape on the shipped cloud
/// D-3 set, but both links between the galaxy and the orchestrator stay cut after the re-home's commit until System 7
/// simulates the player, and 12 ticks more. The galaxy's own answer cannot come, so the wait ends by the galaxy's death
/// past the reassign horizon (F8-1), and the galaxy pauses its copy before that (F8-3).
///
/// The claims: (1) at most one live shard simulates the player at each tick; (2) within 1 500 ticks of the heal the
/// player is at System 7 with no hand-over open; (3) one re-home by the run of answers; (4) one rule of a death ends
/// the wait, and the galaxy paused its copy before System 7 simulated the player.
///
/// **Example.** A player walks from System 7 into the galaxy, and the galaxy's computer loses its link to the
/// orchestrator for 10 s just after a late promote flipped its copy. The galaxy stops the player 3 s after its last
/// confirmation, and System 7 takes the player back about 7 s after the first failed message. At no tick do two
/// computers move the player.
///
/// Predicted on the build: each claim PASSES (the galaxy pauses about 57 ticks after the commit, System 7 simulates
/// about 150 ticks after it). Under control (1) (the wait off): (1) FAILS. Under control (3) (the death rule off): the
/// fixture of the adopt fails (System 7 never simulates in 400 ticks).
#[test]
fn m17b_a_long_cut_ends_the_wait_after_the_first_destination_paused() {
    let label = "M17b";
    let (mut run, _store) = a_player_leaves_system_7_on_the_cloud_mesh(M17_SEED);
    let (home, far, thing) = (run.home.node, run.far.node, run.thing);
    let window = m17_to_the_re_homes_commit(&mut run);
    let adopted = run.until(400, |run| simulates_on(&mut run.topo, home, thing));
    let paused_then = stats(&mut run.topo, far).copies_paused;
    let _ = run.until(12, |_| false);
    hold_link(&run.fabric, far, ORCH, false);
    hold_link(&run.fabric, ORCH, far, false);
    let settled = run.until(1_500, |run| run.is_settled_at(home));
    let (answers, rehomes) = rehomes_by_a_run(&mut run);
    let deaths = dest_unreachable_resolutions(&mut run.topo);
    let galaxy = stats(&mut run.topo, far);
    println!(
        "[{label}] reading: out after {:?} ticks; the galaxy's fourth \"no copy\" after {:?} more; its copy granted \
         after {:?} more; a kept promote sent again {}; the galaxy simulated after {:?} more; the re-home's commit \
         after {:?} more ({:?}); System 7 simulated {adopted:?} ticks after the commit, the galaxy's copies paused \
         then {paused_then}; at System 7 with no hand-over open {settled:?} ticks after the heal, else live {:?}; the \
         answers that armed a run {answers}, the re-homes by a run {rehomes}; the waits ended by a death {deaths}; the \
         galaxy's paused copies fenced {}, resumed {}, kept {}; at most {} live shards simulated the player",
        window.committed,
        window.answered,
        window.granted,
        window.promote,
        window.flipped,
        window.re_homed,
        window.state_then,
        saga_states(&mut run.topo),
        galaxy.paused_copies_fenced,
        galaxy.paused_copies_resumed,
        galaxy.paused_copies_kept,
        run.most,
    );
    assert!(
        window.held() & adopted.is_some(),
        "[{label}] the fixture: the tape's window, and System 7 simulates the player within 400 ticks of the commit",
    );
    assert!(
        run.most <= 1,
        "[{label}] (1) at most one live shard simulates the player at each tick: {}",
        run.most,
    );
    assert!(
        settled.is_some(),
        "[{label}] (2) within 1 500 ticks of the heal the player is at System 7 with no hand-over open: {:?}",
        saga_states(&mut run.topo),
    );
    assert_eq!(
        rehomes, 1,
        "[{label}] (3) one re-home by the run of answers"
    );
    assert_eq!(
        (deaths, paused_then >= 1),
        (1, true),
        "[{label}] (4) one rule of a death ends the wait, and the galaxy paused its copy first",
    );
}

// ── ★ M37 to M39 (F8-16c, rule B-13; ruling PH83; the step 1 plan's §3.125): a realm knows where its flying ships are ────

/// Where the pilot of these cells stops the ship: so far from System 7's centre, metres. The ship's row on its parent's roster
/// names its berth, 270 m from there, or the place where it came into the galaxy, about 240 m from there.
const STOPS_AT_M: f64 = 300.0;

/// How long a thing may take to be aboard or out again, ticks (15 s): it begins 12 m before the door, at 2 m/s.
const THROUGH_THE_DOOR: u64 = 300;

/// The hull's rig with a pilot aboard, who flew the ship from its berth to [`STOPS_AT_M`] in the realm of `parent` and stopped it
/// there. The ship has no engine from then on, so each player aboard walks by their stick.
struct ShipThatStopped {
    fabric: FaultFabric,
    topo: Topology,
    /// The pilot's stick, and the friend's.
    sticks: [Stick; 2],
    pilot: EntityId,
    parent: Side,
}

impl ShipThatStopped {
    /// The rig with the pilot aboard, before the flight. The ship stands at its berth, in System 7, and has its engine.
    fn at_its_berth(seed: u64, parent: Side) -> ShipThatStopped {
        let fabric = FaultFabric::new(seed, 2);
        let sticks = [Stick::default(), Stick::default()];
        let stick = &sticks[0];
        // (System 7 is large enough for the whole flight, or the ship leaves it on the way.)
        let shell_m = if parent.node == SHARD { 1_000.0 } else { 60.0 };
        // (SPARE is the computer of the second ship that comes in M38 and M39.)
        let (cluster, _store) = hull_crossing_cluster_and(&fabric, 8, &[SPARE]);
        let (mut topo, _session, pilot) = boot_hull_rig(cluster, &fabric, stick, shell_m, true);
        let mut body = hull_body();
        body.facts.max_push_micro_mps2 = 2_000_000;
        world_of(&mut topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
        stick.set(1);
        fly_on(&mut topo, "the pilot boards", |t| {
            crossed_to(t, HULL_NODE, pilot)
        });
        ShipThatStopped {
            fabric,
            topo,
            sticks,
            pilot,
            parent,
        }
    }

    fn new(label: &str, seed: u64, parent: Side) -> ShipThatStopped {
        let mut ship = ShipThatStopped::at_its_berth(seed, parent);
        let (topo, stick) = (&mut ship.topo, &ship.sticks[0]);
        // Out until the way that is left is the way in which the engine stops the ship; then it brakes.
        fly_on(topo, "the pilot flies the ship out", |t| {
            hull_on_the_way_out(t).is_some_and(|(out_m, out_mps)| {
                out_m + out_mps * out_mps / (2.0 * 2.0) >= STOPS_AT_M
            })
        });
        stick.set(-1);
        fly_on(topo, "the pilot stops the ship", |t| {
            hull_on_the_way_out(t).is_some_and(|(_, out_mps)| out_mps <= 0.0)
        });
        stick.set(0);
        world_of(topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(None));
        let _ = step_until(topo, 10, |_| false);
        let (at_z_m, by_its_row_m) = ship.stands();
        println!(
            "[{label}] reading: the ship stands at {at_z_m:.1} m; the roster of its parent names a place {by_its_row_m:.1} m \
             from there"
        );
        assert!(
            (hull_holders(&mut ship.topo) == [parent.node]) & (by_its_row_m > 200.0),
            "[{label}] the fixture: the ship stands in {:?}, far from where it came in: {:?}, {by_its_row_m} m",
            parent.realm,
            hull_holders(&mut ship.topo),
        );
        ship
    }

    /// Where the ship is on the way (its Z in its parent's frame), and how far that is from the place that the parent's roster
    /// names for it, metres.
    fn stands(&mut self) -> (f64, f64) {
        let world = world_of(&mut self.topo, self.parent.node);
        let place = world
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .motion_of(hull_realm())
            .expect("the parent holds the ship")
            .place();
        let roster = world.resource::<vd_sim::stub::RealmRegions>();
        let row = roster.direct_child(self.parent.realm, hull_realm());
        let row = row.expect("the parent's roster names the ship");
        let tier = frame_of(self.parent.realm).tier();
        let away = place.delta_m(row.center.in_parents_frame(), tier);
        (place.delta_m(LatticePos::ORIGIN, tier).z, away.length())
    }

    /// The friend logs in and stands in the realm of the ship's parent, 30 m behind the ship on its line. Who the friend is.
    fn a_friend_stands_behind_it(&mut self) -> EntityId {
        let (stick, parent) = (&self.sticks[1], self.parent.node);
        let (pilot, far_m) = (self.pilot, 200.0);
        let friend =
            the_second_player_with(stick, &mut self.topo, &self.fabric, pilot, parent, far_m);
        let behind = DVec3::new(0.0, 0.0, self.stands().0 + 30.0);
        let now = now_on(&mut self.topo, parent);
        with_player(&mut self.topo, parent, friend, |dot| {
            dot.pose = StampedPose::at_rest(dot.pose.frame, behind, now);
            (dot.yaw, dot.pitch) = (0.0, 0.0);
            dot.prev_offset = dot.pose.pos;
        });
        friend
    }

    /// The player `who` pushes the stick `at` by `value` until the computer `to` steps them and no hand-over is open, and lets go
    /// of it. The ticks that it took.
    fn goes(&mut self, at: usize, value: i32, who: EntityId, to: NodeId) -> Option<u64> {
        self.sticks[at].set(value);
        let took = both_until(&mut self.topo, THROUGH_THE_DOOR, |t| {
            crossed_to(t, to, who) && live_sagas(t) == 0
        });
        self.sticks[at].set(0);
        took
    }
}

/// ★ M37, G-ABOARD-AGAIN (rule B-13 (a); D-PHYS-1 (xxxxxxxxxxxxx); written before its run): A SHIP IS BOARDED WHERE IT IS. A pilot
/// flies the ship 270 m and stops it. Required, each within 15 s:
/// (1) a friend who floats behind the ship flies aboard;
/// (2) the friend flies out again;
/// (3) the pilot flies out of the ship, and (4) aboard again.
///
/// PREDICTED on the text before: FAILS at (1), and at (4) alike: no realm asks about a ship that is not where it came in.
///
/// **Example.** Two friends meet at a rock in System 7. The one flew their ship there. The other one floats over to it and
/// goes aboard. Before, the ship stood open, and the friend flew right through it into the dark.
fn m37_a_ship_is_boarded_where_it_is(label: &str, seed: u64, parent: Side) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let friend = ship.a_friend_stands_behind_it();
    let pilot = ship.pilot;
    let took = [
        ship.goes(1, 1, friend, HULL_NODE),
        ship.goes(1, -1, friend, parent.node),
        ship.goes(0, -1, pilot, parent.node),
        ship.goes(0, 1, pilot, HULL_NODE),
    ];
    let asked = stats(&mut ship.topo, parent.node);
    println!(
        "[{label}] reading: aboard, out, the pilot out and aboard again after {took:?} ticks; the parent asked about the ship \
         {} times, and it held the thing {} times",
        asked.containment_ship_asked, asked.containment_ship_member,
    );
    assert!(
        took.iter().all(Option::is_some),
        "[{label}] (1) the friend aboard, (2) the friend out, (3) the pilot out, (4) the pilot aboard again: {took:?}"
    );
}

#[test]
fn m37_a_ship_that_flew_through_its_star_system_is_boarded_where_it_is() {
    m37_a_ship_is_boarded_where_it_is("M37 System 7", 0x0051_9b37, FROM_SYSTEM_7);
}

#[test]
fn m37_a_ship_that_flew_through_the_galaxy_is_boarded_where_it_is() {
    m37_a_ship_is_boarded_where_it_is("M37 the galaxy", 0x0051_9b38, INTO_THE_GALAXY);
}

/// The second ship of M38 and M39.
fn second_ship() -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, 2, 0)
}

/// The computers that move the ship `ship` now, of `among`.
fn movers_of_ship(topo: &mut Topology, ship: EntityId, among: &[NodeId]) -> Vec<NodeId> {
    let moves = |node: &NodeId| {
        world_of(topo, *node)
            .resource::<vd_sim::stub::authored::MovingChildren>()
            .moves(RealmId::Ship(ship))
    };
    among.iter().copied().filter(moves).collect()
}

/// ★ A second ship comes: a ball of `shell_m` metres with a computer of its own (SPARE), nobody aboard and no engine. It waits at
/// rest 500 m beside the star until its parent knows what it is. Then it comes in at `at_z_m` on the line of the first ship, as a ship
/// that crossed an edge there, at `mps` along +Z.
fn a_second_ship_comes(ship: &mut ShipThatStopped, at_z_m: f64, mps: f64, shell_m: f64) {
    let (topo, parent) = (&mut ship.topo, ship.parent);
    let realm = RealmId::Ship(second_ship());
    let tier = frame_of(parent.realm).tier();
    let region_at = |at_m: DVec3| live_region(realm, Some(parent.realm), at_m, shell_m, tier);
    let region = region_at(DVec3::Y * 500.0);
    let config_of = |topo: &mut Topology, node| {
        let world = world_of(topo, node);
        world.resource::<vd_sim::stub::StubConfig>().clone()
    };
    let round_it = config_of(topo, parent.node).own_coord;
    let boot = Boot {
        config: vd_sim::stub::StubConfig {
            realm,
            own_coord: round_it.child(vd_core::worldgen::level_of(realm)),
            held_realms: vd_sim::stub::StubConfig::single_realm(realm),
            frame: region.frame,
            mint_seed: 31,
            ..config_of(topo, HULL_NODE)
        },
        kind: world_of(topo, HULL_NODE)
            .resource::<vd_sim::runtime::NodeIdentity>()
            .kind,
        forest: vd_sim::stub::RealmRegions::new(vec![
            live_region(parent.realm, None, DVec3::ZERO, 1.0e12, tier),
            region,
        ])
        .with_own_realm(realm),
    };
    starts_with(topo, &ship.fabric, SPARE, boot);
    let bound = Boundary::Shell { r: shell_m };
    let mut body = vd_core::built::BuiltBody {
        realm,
        bound,
        look: bound,
        ..hull_body()
    };
    body.facts.max_push_micro_mps2 = 0;
    world_of(topo, SPARE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    let stands_at = |topo: &mut Topology, region: RealmRegion, mps: f64| {
        let at = head_book(topo, parent.node, parent.realm)
            .expect("the parent publishes its head book")
            .at();
        let motion = vd_sim::stub::authored::AuthoredMotion::new(
            region.center.in_parents_frame(),
            DVec3::Z * mps,
            DQuat::IDENTITY,
            DVec3::ZERO,
            tier,
        );
        let world = world_of(topo, parent.node);
        world
            .resource_mut::<vd_sim::stub::RealmRegions>()
            .adopt_child(region);
        world
            .resource_mut::<vd_sim::stub::authored::MovingChildren>()
            .adopt(realm, motion, at);
        // (The scan reads it for the first time where it comes in.)
        world
            .resource_mut::<vd_sim::stub::ExteriorScan>()
            .0
            .remove(&second_ship());
    };
    stands_at(topo, region, 0.0);
    world_of(topo, parent.node)
        .resource_mut::<vd_sim::stub::ChildRealmNodes>()
        .0
        .insert(realm, SPARE);
    let knows = step_until(topo, 100, |t| {
        knows_what_it_is(t, parent.node, second_ship())
            && head_of(t, DirectoryKey::Ship(second_ship())).is_some()
            && head_of(t, DirectoryKey::Realm(realm)).is_some()
    });
    assert!(
        knows.is_some(),
        "the fixture: the parent holds the second ship and knows what it is"
    );
    stands_at(topo, region_at(DVec3::Z * at_z_m), mps);
}

/// Whether the computer `node` moves `ship` and knows what it is (its mass).
fn knows_what_it_is(topo: &mut Topology, node: NodeId, ship: EntityId) -> bool {
    let world = world_of(topo, node);
    let children = world.resource::<vd_sim::stub::authored::MovingChildren>();
    let child = children.integrator_book().0.get(&RealmId::Ship(ship));
    child.is_some_and(|child| child.facts.is_some())
}

/// ★ M38, G-FITS on the real path (rule B-13 (b); D-PHYS-1 (yyyyyyyyyyyyy); written before its run): TWO SHIPS THAT MEET STAY
/// WHERE THEY ARE. The first ship stands, and its pilot is aboard. A second ship of the same size flies right through it at
/// 20 m/s (no ship touches another one yet: physics, step 3). Required over the whole pass, at each tick: the parent moves both,
/// and no hand-over begins.
///
/// PREDICTED on the text before: FAILS: the second ship goes into the first one. ★ FAILED AS WRITTEN: the two ships are far from
/// where they came in, so that text finds neither of them, and the cell passes there. It stands for part (b) beside part (a): without
/// (b) each one goes into the other one. The loss on the text before is
/// [`m38_a_ship_that_comes_in_where_another_one_stands_stays_there`].
///
/// **Example.** Two freighters pass each other at System 7's spaceport, and each one flies on with its crew.
fn m38_two_ships_meet(label: &str, seed: u64, parent: Side) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let from_m = ship.stands().0 - 250.0;
    a_second_ship_comes(&mut ship, from_m, 20.0, HULL_SHELL_M);
    m38_the_ships_pass(label, ship);
}

/// The pass of [`m38_two_ships_meet`], for 18 s, and what it requires.
fn m38_the_ships_pass(label: &str, mut ship: ShipThatStopped) {
    let (pilot, parent) = (ship.pilot, ship.parent);
    let topo = &mut ship.topo;
    let begun_before = begun_by_ships(topo);
    let shards = [SHARD, GALAXY, HULL_NODE, SPARE];
    let (mut astray, mut nearest_m) = (0_u64, f64::MAX);
    for _ in 0..360 {
        tick(topo);
        let holders = [hull_entity(), second_ship()].map(|it| movers_of_ship(topo, it, &shards));
        astray += u64::from(holders != [vec![parent.node], vec![parent.node]]);
        let book = world_of(topo, parent.node).resource::<vd_sim::stub::authored::MovingChildren>();
        let places = [hull_entity(), second_ship()]
            .map(|it| book.motion_of(RealmId::Ship(it)).map(|m| m.metres()));
        if let [Some(one), Some(other)] = places {
            nearest_m = nearest_m.min((one - other).length());
        }
    }
    let begun = begun_by_ships(topo) - begun_before;
    let moved_by = [hull_entity(), second_ship()].map(|it| movers_of_ship(topo, it, &shards));
    println!(
        "[{label}] reading: the ships' centres came as near as {nearest_m:.2} m; {begun} hand-overs of a ship began; ticks with \
         another holder than the parent {astray}; at the end the two ships are moved by {moved_by:?}"
    );
    assert_eq!(
        (begun, astray, crossed_to(topo, HULL_NODE, pilot)),
        (0, 0, true),
        "[{label}] (the hand-overs of a ship that began, the ticks with another holder than the parent, the pilot aboard); the two \
         ships are moved by {moved_by:?}"
    );
    assert!(
        nearest_m < 2.0,
        "[{label}] the fixture: the second ship flies through the first one: {nearest_m} m"
    );
}

/// How many hand-overs of a ship the orchestrator began.
fn begun_by_ships(topo: &mut Topology) -> u64 {
    world_of(topo, ORCH)
        .resource::<vd_node::saga_runtime::SagaRuntimeRes>()
        .exterior_crossings_started()
}

#[test]
fn m38_two_ships_that_meet_in_a_star_system_stay_there() {
    m38_two_ships_meet("M38 System 7", 0x0051_9b39, FROM_SYSTEM_7);
}

#[test]
fn m38_two_ships_that_meet_in_the_galaxy_stay_there() {
    m38_two_ships_meet("M38 the galaxy", 0x0051_9b3a, INTO_THE_GALAXY);
}

/// ★ M38 (3) (ADDED after the first run on the text before; written before its own runs): A SHIP COMES IN WHERE ANOTHER ONE STANDS. The
/// first ship stands at its berth with its pilot aboard, and the second one comes in 15 m from it, at 5 m/s toward it. Required as
/// in [`m38_two_ships_meet`].
///
/// PREDICTED on the text before: FAILS: each of the two goes into the other one, both hand-overs commit, and neither System 7 nor
/// the galaxy moves a ship any more. (RUN there: six hand-overs of a ship in 18 s, and at the end each ship was moved by its own
/// computer alone: each one left the other one into the realm round it, which was itself.)
///
/// **Example.** A freighter waits at the door of System 7, and a second one of the same size comes in through that door. Before,
/// each freighter was taken into the other one, and then into itself. No star system knew them any more, and both crews were lost.
#[test]
fn m38_a_ship_that_comes_in_where_another_one_stands_stays_there() {
    let mut ship = ShipThatStopped::at_its_berth(0x0051_9b3d, FROM_SYSTEM_7);
    ship.sticks[0].set(0);
    world_of(&mut ship.topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(None));
    let from_m = ship.stands().0 - 15.0;
    a_second_ship_comes(&mut ship, from_m, 5.0, HULL_SHELL_M);
    m38_the_ships_pass("M38 the door", ship);
}

/// ★ M39 (rule B-13 (a); rulings PH42 and PH55; written before its run): A SMALL SHIP FLIES THROUGH A BIG ONE. A shuttle of 5 m with
/// nobody aboard coasts at 4 m/s through the ship that stands, 40 m wide. Required:
/// (1) it goes into the ship's realm, and out of it on the other side, each hand-over ended;
/// (2) while it is inside, the ship's computer knows what it is, and the shuttle's own computer names the ship as the realm round
///     it; when it is out, its parent and its own computer know the same of each other;
/// (3) at each instant one realm states where it is;
/// (4) at the end its place is on its line within 1 mm, and its speed is the same within 1 mm/s.
///
/// PREDICTED on the text before: FAILS at (1): nobody asks about the ship where it is.
///
/// **Example.** A shuttle flies through a freighter's hangar while the freighter waits at a rock. The freighter's realm takes it, and
/// gives it back on the other side.
fn m39_a_shuttle_flies_through_a_ship(label: &str, seed: u64, parent: Side) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let mps = 4.0;
    let from_m = ship.stands().0 - 80.0;
    a_second_ship_comes(&mut ship, from_m, mps, 5.0);
    let topo = &mut ship.topo;
    let shuttle = RealmId::Ship(second_ship());
    let frame = FrameRef::ShipLocal {
        ship: second_ship(),
    };
    let motion_at = |t: &mut Topology| {
        let world = world_of(t, parent.node);
        let book = world.resource::<vd_sim::stub::authored::MovingChildren>();
        let motion = book
            .motion_of(shuttle)
            .expect("the parent moves the shuttle");
        (motion.metres(), motion.vel_mps())
    };
    let (start, start_at) = (motion_at(topo), now_on(topo, parent.node));
    let round = |t: &mut Topology| {
        let world = world_of(t, SPARE);
        let config = world.resource::<vd_sim::stub::StubConfig>();
        config.own_coord.parent().map(|round| round.lowered())
    };
    let mut trace = Trace::default();
    let mut legs = Vec::new();
    for (to, realm) in [(HULL_NODE, hull_realm()), (parent.node, parent.realm)] {
        let took = step_until(topo, 600, |t| {
            trace.note_book("outside", head_book(t, parent.node, parent.realm));
            trace.note_book("the ship", head_book(t, HULL_NODE, hull_realm()));
            let head = head_of(t, DirectoryKey::Ship(second_ship()));
            (head.map(|record| record.authority.node()) == Some(to))
                && live_sagas(t) == 0
                && knows_what_it_is(t, to, second_ship())
                && round(t) == Some(realm)
        });
        legs.push(took);
    }
    assert!(
        legs.iter().all(Option::is_some),
        "[{label}] (1), (2) the shuttle is in the ship's realm, and out of it, and each computer knows it: {legs:?}; its \
         record {:?}, the hand-overs {:?}, round it {:?}",
        head_of(topo, DirectoryKey::Ship(second_ship())),
        saga_states(topo),
        round(topo),
    );
    let one_parent = trace.row_authors(&["outside", "the ship"], frame);
    let (end, end_at) = (motion_at(topo), now_on(topo, parent.node));
    let lasts_s = (end_at.0 - start_at.0) as f64 * TICK_S;
    let off_m = (end.0 - start.0 - start.1 * lasts_s).length();
    let off_mps = (end.1 - start.1).length();
    println!(
        "[{label}] reading: in and out after {legs:?} ticks; {lasts_s:.2} s later {:.3} mm off its line, its speed {:.3} mm/s off; {}",
        off_m * 1.0e3,
        off_mps * 1.0e3,
        one_parent.line(label),
    );
    one_parent.assert_one(label);
    assert!(
        (off_m < 1.0e-3) & (off_mps < 1.0e-3),
        "[{label}] (4) {off_m} m off its line, {off_mps} m/s off its speed"
    );
}

#[test]
fn m39_a_shuttle_flies_through_a_ship_in_a_star_system() {
    m39_a_shuttle_flies_through_a_ship("M39 System 7", 0x0051_9b3b, FROM_SYSTEM_7);
}

#[test]
fn m39_a_shuttle_flies_through_a_ship_in_the_galaxy() {
    m39_a_shuttle_flies_through_a_ship("M39 the galaxy", 0x0051_9b3c, INTO_THE_GALAXY);
}

/// ★ M40, G-STARTS-AGAIN 3 (rule B-14 (2); D-PHYS-1 (bbbbbbbbbbbbbb); written before its run): A SHUTTLE'S COMPUTER STARTS AGAIN IN
/// THE SHIP THAT CARRIES IT. A shuttle of 5 m coasts at 1 m/s into the ship that stands. There its computer stops, and starts again
/// with its number, with the forest that its program builds: its lineage names the ship, but its own row stands in the realm round
/// both, because the seed made no ship. Required:
/// (1) within 60 ticks the ship's computer hears again what the shuttle is and how far it is seen;
/// (2) the pilot, who is aboard the ship, flies aboard the shuttle, and (3) out of it again, into the ship;
/// (4) a crate that floats toward the shuttle goes in, and out of it on the other side, and one computer steps it at each tick.
///
/// PREDICTED: PASSES (each word that goes up, and each thing that leaves, takes the name of the realm round it from the lineage).
/// ★ FAILED in the galaxy (NOT PREDICTED) at (2): the ship had flown into the galaxy, of which it has no row, and it found no way down
/// into the shuttle. Rule B-15 is its cure (D-PHYS-1 (cccccccccccccc)); (4) is ADDED with it.
///
/// **Example.** A shuttle stands in a freighter's hangar, and the shuttle's computer stops. When it runs again, the freighter's pilot
/// steps aboard the shuttle and out again, and stands in the hangar.
fn m40_a_shuttles_computer_starts_again_in_its_ship(label: &str, seed: u64, parent: Side) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let from_m = ship.stands().0 - 30.0;
    a_second_ship_comes(&mut ship, from_m, 1.0, 5.0);
    let shuttle = RealmId::Ship(second_ship());
    let topo = &mut ship.topo;
    let is_in = step_until(topo, 600, |t| {
        let head = head_of(t, DirectoryKey::Ship(second_ship()));
        (head.map(|record| record.authority.node()) == Some(HULL_NODE))
            && live_sagas(t) == 0
            && knows_what_it_is(t, HULL_NODE, second_ship())
    });
    assert!(
        is_in.is_some(),
        "[{label}] the fixture: the shuttle flies into the ship"
    );

    let mut boot = boot_of(topo, SPARE);
    let lineage = boot.config.own_coord.lineage_realms();
    assert_eq!(
        lineage.iter().rev().take(3).collect::<Vec<_>>(),
        [&shuttle, &hull_realm(), &parent.realm],
        "[{label}] the fixture: the shuttle's computer names the ship as the realm round it"
    );
    boot.forest = vd_sim::stub::RealmRegions::new(vec![
        live_region(parent.realm, None, DVec3::ZERO, 1.0e12, Tier::Galaxy),
        live_region(shuttle, Some(parent.realm), DVec3::ZERO, 5.0, Tier::Fine),
    ])
    .with_own_realm(shuttle);
    let heard = |topo: &mut Topology| {
        let ship = stats(topo, HULL_NODE);
        (ship.child_facts_received, ship.reach_received)
    };
    let before = heard(topo);
    ship.fabric.crash(SPARE);
    let _ = step_until(topo, 20, |_| false);
    starts_with(topo, &ship.fabric, SPARE, boot);
    let bound = Boundary::Shell { r: 5.0 };
    let mut body = vd_core::built::BuiltBody {
        realm: shuttle,
        bound,
        look: bound,
        ..hull_body()
    };
    body.facts.max_push_micro_mps2 = 0;
    world_of(topo, SPARE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    let knows = step_until(topo, 60, |t| {
        let now = heard(t);
        (now.0 > before.0) & (now.1 > before.1)
    });

    // (No engine: whoever is aboard the shuttle walks by their stick. The pilot stands 9 m before it, on its line.)
    world_of(topo, SPARE).insert_resource(vd_sim::stub::drive::OwnBody(None));
    let shuttle_z_m = world_of(topo, HULL_NODE)
        .resource::<vd_sim::stub::authored::MovingChildren>()
        .motion_of(shuttle)
        .expect("the ship moves the shuttle")
        .metres()
        .z;
    let (pilot, now) = (ship.pilot, now_on(topo, HULL_NODE));
    with_player(topo, HULL_NODE, pilot, |dot| {
        let before_it = DVec3::new(0.0, 0.0, shuttle_z_m + 9.0);
        dot.pose = StampedPose::at_rest(dot.pose.frame, before_it, now);
        (dot.yaw, dot.pitch) = (0.0, 0.0);
        dot.prev_offset = dot.pose.pos;
    });
    // (The rig has one player, so `goes` steps the pilot alone.)
    let aboard = ship.goes(0, 1, pilot, SPARE);
    let out = ship.goes(0, -1, pilot, HULL_NODE);

    // (4) The crate begins 9 m before the shuttle, and it floats at 2 m/s toward it.
    let topo = &mut ship.topo;
    let crate_ = EntityId::pack(EntityKind::Debris, 1, 40, 1);
    let children = world_of(topo, HULL_NODE).resource::<vd_sim::stub::authored::MovingChildren>();
    let shuttle_at = children.motion_of(shuttle).expect("the ship moves it");
    let before_it = DVec3::new(0.0, 0.0, shuttle_at.metres().z + 9.0);
    let (frame, to_it) = (frame_of(hull_realm()), DVec3::NEG_Z * 2.0);
    let _ = seed_loose(
        topo,
        HULL_NODE,
        hull_realm(),
        crate_,
        frame,
        before_it,
        to_it,
    );
    // (The ticks in which two computers step it, and the ones in which none has a copy. A copy that waits for the last word of its
    // hand-over is not stepped.)
    let (mut twice, mut nowhere) = (0_u32, 0_u32);
    let mut floats_to = |topo: &mut Topology, node: NodeId| {
        step_until(topo, THROUGH_THE_DOOR, |t| {
            let copies = [HULL_NODE, SPARE, parent.node]
                .into_iter()
                .filter_map(|node| {
                    let things = world_of(t, node).resource::<vd_sim::stub::OwnedTransients>();
                    let copy = things.0.get(&crate_)?;
                    Some((node, copy.status.is_held()))
                });
            let copies: Vec<(NodeId, bool)> = copies.collect();
            twice += u32::from(copies.iter().filter(|(_, held)| *held).count() > 1);
            nowhere += u32::from(copies.is_empty());
            (copies == [(node, true)]) && live_sagas(t) == 0
        })
    };
    let crate_way = [SPARE, HULL_NODE].map(|node| floats_to(topo, node));
    println!(
        "[{label}] reading: the shuttle was in the ship after {is_in:?} ticks; behind its start the ship heard it after {knows:?} ticks; \
         the shuttle stood at {shuttle_z_m:.1} m in the ship; the pilot aboard it after {aboard:?} ticks, and out again after {out:?}; \
         a crate in and out after {crate_way:?} ticks, stepped by two computers in {twice} ticks and nowhere in {nowhere}"
    );
    assert_eq!(
        (crate_way.iter().all(Option::is_some), twice, nowhere),
        (true, 0, 0),
        "[{label}] (4) the crate in and out {crate_way:?}, one computer at each tick"
    );
    assert!(
        knows.is_some() & aboard.is_some() & out.is_some(),
        "[{label}] (1) the ship hears it: {knows:?}; (2) the pilot aboard it: {aboard:?}; (3) out of it into the ship: {out:?}"
    );
}

#[test]
fn m40_a_shuttles_computer_starts_again_in_a_ship_in_a_star_system() {
    m40_a_shuttles_computer_starts_again_in_its_ship("M40 System 7", 0x0051_9b40, FROM_SYSTEM_7);
}

#[test]
fn m40_a_shuttles_computer_starts_again_in_a_ship_in_the_galaxy() {
    m40_a_shuttles_computer_starts_again_in_its_ship(
        "M40 the galaxy",
        0x0051_9b41,
        INTO_THE_GALAXY,
    );
}

/// A shuttle with a computer of its own (SPARE) flies into the ship and stands there from now on: the shuttle's realm, and where it
/// stands in the ship, metres.
fn a_shuttle_stands_in_it(label: &str, ship: &mut ShipThatStopped) -> (RealmId, DVec3) {
    let from_m = ship.stands().0 - 30.0;
    a_second_ship_comes(ship, from_m, 1.0, 5.0);
    let shuttle = RealmId::Ship(second_ship());
    let is_in = step_until(&mut ship.topo, 600, |t| {
        movers_of_ship(t, second_ship(), &[HULL_NODE]) == [HULL_NODE] && live_sagas(t) == 0
    });
    assert!(
        is_in.is_some(),
        "[{label}] (1) the fixture: the shuttle flies into the ship"
    );
    let now = now_on(&mut ship.topo, HULL_NODE);
    let world = world_of(&mut ship.topo, HULL_NODE);
    let mut children = world.resource_mut::<vd_sim::stub::authored::MovingChildren>();
    let motion = children
        .motion_of(shuttle)
        .expect("the ship moves the shuttle");
    let still = vd_sim::stub::authored::AuthoredMotion::new(
        motion.place(),
        DVec3::ZERO,
        motion.orient(),
        DVec3::ZERO,
        motion.tier(),
    );
    children.adopt(shuttle, still, now);
    (shuttle, still.metres())
}

/// ★ M41 (F8-16c, rule B-15; ruling PH42's condition; written before its run): A PASSENGER IN THE HANGAR'S SHUTTLE FLIES WITH THE SHIP OVER
/// AN EDGE. A shuttle stands in the ship, and the pilot of before sits in it. A friend flies the ship out of the realm of `parent` and into
/// the one of `next`. Required:
/// (1) the fixture: both are aboard, and the ship goes into the next realm;
/// (2) at each tick of the flight the shuttle's computer steps the passenger, and no hand-over begins but the ship's one;
/// (3) within 40 ticks of the ship's commit the passenger's chain of realms names the next realm round the ship, and the ship round
///     the shuttle;
/// (4) from 20 ticks later on, for 60 ticks, the client's rows of the ship and of the star system `seen` (which the galaxy says) are
///     never older than 10 ticks;
/// (5) the passenger steps out of the shuttle into the ship, and aboard again.
///
/// PREDICTED: PASSES.
///
/// **Example.** A freighter flies from the galaxy into System 8 with a player in the shuttle in its hangar. The player looks out and
/// sees the sky go by, and in System 8 they step out of the shuttle, and aboard again.
fn m41_a_passenger_in_the_hangar_flies_over_an_edge(
    label: &str,
    seed: u64,
    (parent, next): (Side, Side),
    seen: RealmId,
) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let (shuttle, stands_m) = a_shuttle_stands_in_it(label, &mut ship);
    // (The pilot stands 9 m before it.)
    let (pilot, now) = (ship.pilot, now_on(&mut ship.topo, HULL_NODE));
    with_player(&mut ship.topo, HULL_NODE, pilot, |dot| {
        let before_it = DVec3::new(0.0, 0.0, stands_m.z + 9.0);
        dot.pose = StampedPose::at_rest(dot.pose.frame, before_it, now);
        (dot.yaw, dot.pitch) = (0.0, 0.0);
        dot.prev_offset = dot.pose.pos;
    });
    // (No engine: whoever is aboard the shuttle walks by their stick.)
    world_of(&mut ship.topo, SPARE).insert_resource(vd_sim::stub::drive::OwnBody(None));
    let in_the_shuttle = ship.goes(0, 1, pilot, SPARE);
    let friend = ship.a_friend_stands_behind_it();
    let aboard = ship.goes(1, 1, friend, HULL_NODE);
    assert!(
        in_the_shuttle.is_some() & aboard.is_some(),
        "[{label}] (1) the fixture: the passenger in the shuttle {in_the_shuttle:?}, the friend aboard the ship {aboard:?}"
    );

    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut ship.topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    ship.sticks[1].set(1);
    let topo = &mut ship.topo;
    let begun = |t: &mut Topology| {
        let sagas = world_of(t, ORCH).resource::<vd_node::saga_runtime::SagaRuntimeRes>();
        [
            sagas.crossings_started(),
            sagas.exterior_crossings_started(),
        ]
    };
    let begun_before = begun(topo);
    let mut astray = 0_u32;
    let crossed = both_until(topo, 1_400, |t| {
        astray += u32::from(!simulates_on(t, SPARE, pilot));
        hull_holders(t) == [next.node]
    });
    let names = |t: &mut Topology| {
        let chain = pictures_and_chain(t).1;
        [hull_realm(), shuttle].map(|realm| realm_above(&chain, realm))
    };
    let told = both_until(topo, 200, |t| {
        astray += u32::from(!simulates_on(t, SPARE, pilot));
        names(t) == [Some(next.realm), Some(hull_realm())]
    });
    let begun_after = begun(topo);
    let begun_in_the_flight = [0, 1].map(|k| begun_after[k] - begun_before[k]);
    let oldest = [(HULL_NODE, hull_realm()), (GALAXY, seen)]
        .map(|(node, realm)| oldest_row(topo, node, realm));
    ship.sticks[1].set(0);
    world_of(&mut ship.topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(None));
    let steps = [
        ship.goes(0, -1, pilot, HULL_NODE),
        ship.goes(0, 1, pilot, SPARE),
    ];
    println!(
        "[{label}] reading: the ship went into {:?} after {crossed:?} ticks; the passenger was astray in {astray} ticks; hand-overs begun \
         [of players, of ships] {begun_in_the_flight:?}; the chain names the new realm after {told:?} ticks: {:?}; the oldest rows of \
         the ship and of {seen:?}: {oldest:?} ticks; out of the shuttle and aboard again after {steps:?} ticks",
        next.realm,
        names(&mut ship.topo),
    );
    assert!(
        crossed.is_some(),
        "[{label}] (1) the ship goes into {:?}",
        next.realm
    );
    assert_eq!(
        (astray, begun_in_the_flight),
        (0, [0, 1]),
        "[{label}] (2) the ticks in which the shuttle's computer did not step the passenger; the hand-overs begun [of players, of ships]"
    );
    assert!(
        told.is_some_and(|ticks| ticks <= 40),
        "[{label}] (3) the passenger's chain names {:?} round the ship within 40 ticks: {told:?}",
        next.realm
    );
    assert!(
        oldest
            .iter()
            .all(|age| age.is_some_and(|age| age <= FRESH_ROW_TICKS)),
        "[{label}] (4) the oldest rows of the ship and of {seen:?}: {oldest:?}"
    );
    assert!(
        steps.iter().all(Option::is_some),
        "[{label}] (5) out of the shuttle into the ship, and aboard again: {steps:?}"
    );
}

#[test]
fn m41_a_passenger_in_the_hangar_flies_out_of_a_star_system() {
    m41_a_passenger_in_the_hangar_flies_over_an_edge(
        "M41 out of System 7",
        0x0051_9b42,
        (FROM_SYSTEM_7, INTO_THE_GALAXY),
        RealmId::System(8),
    );
}

#[test]
fn m41_a_passenger_in_the_hangar_flies_into_another_star_system() {
    let system_8 = Side {
        node: DEST,
        realm: RealmId::System(8),
        ..INTO_THE_GALAXY
    };
    m41_a_passenger_in_the_hangar_flies_over_an_edge(
        "M41 into System 8",
        0x0051_9b43,
        (INTO_THE_GALAXY, system_8),
        SYSTEM,
    );
}

// ── ★ M42 (F8-16c, rule C-6; ruling PH83; the step 1 plan's §3.126): what stands in a ship goes with the ship ────────────

/// How many ticks behind the crossing the onlooker of M42 looks on. (In that time the ship of the second cell flies through System
/// 7's 60 m and out of it again.)
const M42_LOOKS_ON_TICKS: u64 = 100;

/// How far the shuttle may stand off its place in the ship of the same picture, metres: a millimetre.
const M42_OFF_M: f64 = 1.0e-3;

/// ★ M42, G-INSIDE-GOES-ALONG on the real path (rule C-6; D-PHYS-1 (oooooooooooooo); its trial ran before the rule was written): WHAT
/// STANDS IN A SHIP GOES WITH THE SHIP IN THE EYES OF WHO LOOKS ON. A shuttle with a computer of its own stands in the ship's hangar. The
/// pilot of before floats in System 7 and looks on, while a friend flies the ship from the realm of `parent` into the one of `next`.
/// Required:
/// (1) the fixture: the onlooker is in System 7, the friend is aboard, and the ship goes into the next realm;
/// (2) each picture that shows the ship shows the shuttle in it, from the start to [`M42_LOOKS_ON_TICKS`] ticks behind the crossing;
/// (3) and in each one the shuttle stands in the ship where it stands, to a millimetre.
///
/// PREDICTED on the text before: FAILS at (2). RUN then: 5 pictures without the shuttle out of System 7, and 4 and 4 on the way in and
/// out again; the ship was in each one.
///
/// **Example.** A freighter with a shuttle in its open hangar flies out of System 7. A player who floats beside its way sees the shuttle
/// go with it. Before, the hangar was empty for a quarter of a second.
fn m42_what_stands_in_a_ship_goes_with_it(label: &str, seed: u64, (parent, next): (Side, Side)) {
    let mut ship = ShipThatStopped::new(label, seed, parent);
    let (shuttle, stands_m) = a_shuttle_stands_in_it(label, &mut ship);
    let pilot = ship.pilot;
    let out = ship.goes(0, -1, pilot, parent.node);
    let friend = ship.a_friend_stands_behind_it();
    let aboard = ship.goes(1, 1, friend, HULL_NODE);
    let mut at_home = Some(0);
    if parent.node != SHARD {
        // (The pilot floats home: into System 7, 30 m beside the ship's way.)
        let now = now_on(&mut ship.topo, parent.node);
        with_player(&mut ship.topo, parent.node, pilot, |dot| {
            let beside = DVec3::new(30.0, 0.0, 58.0);
            dot.pose = StampedPose::at_rest(dot.pose.frame, beside, now);
            (dot.yaw, dot.pitch) = (0.0, 0.0);
            dot.prev_offset = dot.pose.pos;
        });
        at_home = ship.goes(0, 1, pilot, SHARD);
    }
    assert!(
        out.is_some() & aboard.is_some() & at_home.is_some(),
        "[{label}] (1) the fixture: the pilot out {out:?} and in System 7 {at_home:?}, the friend aboard {aboard:?}"
    );
    let _ = both_until(&mut ship.topo, 60, |_| false);
    let mut body = hull_body();
    body.facts.max_push_micro_mps2 = 2_000_000;
    world_of(&mut ship.topo, HULL_NODE).insert_resource(vd_sim::stub::drive::OwnBody(Some(body)));
    ship.sticks[1].set(if parent.node == SHARD { 1 } else { -1 });

    // Of each picture that shows the ship: how far the shuttle stands off its place there; none where it is not shown.
    let looks = |t: &mut Topology| -> Option<Option<f64>> {
        let drawn = realms_drawn(t, vd_tests::rigs::CLIENT);
        let off_m = with_client(t, |client| {
            let realms = client.pictures.newest().realms();
            let place = |realm| {
                let at = realms.realm_newest_tick(realm)?;
                let row = realms.realm_pose(realm, at.0 as f64)?;
                Some((LatticePos::at(row.cell, row.pos), row.orient, row.tier))
            };
            let (ship, facing, tier) = place(hull_realm())?;
            let (inside, ..) = place(shuttle)?;
            let there = facing.inverse() * inside.delta_m(ship, tier);
            Some(there.distance(stands_m))
        });
        let off_m = off_m.filter(|_| drawn.contains(&shuttle));
        drawn.contains(&hull_realm()).then_some(off_m)
    };
    let topo = &mut ship.topo;
    let mut seen = Vec::new();
    let crossed = both_until(topo, 1_400, |t| {
        seen.push(looks(t));
        hull_holders(t) == [next.node]
    });
    let before = seen.len();
    let _ = both_until(topo, M42_LOOKS_ON_TICKS, |t| {
        seen.push(looks(t));
        false
    });
    let shows = seen.iter().flatten();
    let (shown, without) = (shows.clone().count(), shows.clone().filter(|o| o.is_none()));
    let without = without.count();
    let widest_m = shows.flatten().copied().fold(0.0, f64::max);
    println!(
        "[{label}] reading: the ship went into {:?} after {crossed:?} ticks; the onlooker had {} pictures ({before} up to then), {shown} \
         with the ship, {without} of them without the shuttle; it stood off its place by {widest_m:.6} m at most",
        next.realm,
        seen.len(),
    );
    assert!(
        crossed.is_some(),
        "[{label}] (1) the ship goes into {:?}",
        next.realm
    );
    assert_eq!(
        (shown, without),
        (seen.len(), 0),
        "[{label}] (2) the pictures with the ship, and those of them without the shuttle"
    );
    assert!(
        widest_m <= M42_OFF_M,
        "[{label}] (3) the shuttle stood off its place in the ship by {widest_m} m"
    );
}

#[test]
fn m42_what_stands_in_a_ship_goes_with_it_out_of_a_star_system() {
    m42_what_stands_in_a_ship_goes_with_it(
        "M42 out of System 7",
        0x0051_9b60,
        (FROM_SYSTEM_7, INTO_THE_GALAXY),
    );
}

#[test]
fn m42_what_stands_in_a_ship_goes_with_it_into_a_star_system() {
    m42_what_stands_in_a_ship_goes_with_it(
        "M42 into System 7",
        0x0051_9b61,
        (INTO_THE_GALAXY, FROM_SYSTEM_7),
    );
}
