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

use vd_connection_plane::gateway::{GatewaySessions, GatewayStats};
use vd_core::entity_kind::EntityKind;
use vd_core::fence::Fence;
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::{EntityId, NodeId, SessionId, TickId, UniverseTick};
use vd_core::placement::PlacementBook;
use vd_core::pose::{FrameRef, LatticePos, RealmId, StampedPose, Tier, frame_for_realm};
use vd_harness::client::ScriptedClient;
use vd_harness::fabric::{FaultFabric, LinkPolicy, SentCopy};
use vd_harness::topology::Topology;
use vd_sim::io::MsgClass;
use vd_sim::io::mem::MemStore;
use vd_tests::coast::{CoastLine, LegReading, SeamReading, Trace, row_pose, seam, truth_row};
use vd_tests::rigs::{
    BERTH_M, HULL_SHELL_M, PLANET, PLANET_AT_M, PLANET_SHELL_M, SYSTEM, SYSTEM_8_CENTRE_M,
    SYSTEM_8_SHELL_M, Stick, TICK_S, applied_count, boot_hull_cell, boot_hull_cell_with_store,
    boot_hull_rig, boot_planet_cell, boot_planet_cell_at, boot_planet_rig, crossed_to, fly_on,
    galaxy, head_of, held, hold_link, hull_body, hull_holders, loose_pose, metres, now_on, report,
    seed_loose, simulates_on, stats, steered, step_until, tick, with_client, world_of,
};
use vd_tests::{
    DEST, GALAXY, GALAXY_SEED, GATEWAY, HULL_NODE, HandOverCensus, HandOverSets, ORCH, RIG_TICK_HZ,
    RigD3, SHARD, SPARE, armed_crossing_redrive_budget, armed_request_ttl_ticks,
    armed_rows_life_ticks, crossing_requests_refused, dest_unreachable_resolutions,
    entity_head_node, hand_over_census, hand_over_sets, hull_crossing_cluster_and,
    hull_crossing_cluster_d3, hull_entity, hull_realm, live_saga_views, live_sagas, mesh_redial,
    mesh_redial_without_leases, p2_cluster_cohost, p2_cluster_planet_in_system_and,
    plant_seed_neighbourhood_held, read_subject, realm_fence, rebuild_orchestrator_as, saga_states,
    start_shard, transient_refusals_on_orchestrator,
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
            seam_at(&trace, ("planet", "S7 book", "S7"), t1),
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
    // Part 3 does not reach it (a pilot states no reach, and the seam itself moved); REGISTERED as the seam that left.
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
    (source, author, receiver): (&'static str, &'static str, &'static str),
    first_at: UniverseTick,
) -> SeamReading {
    let first = trace
        .at(receiver, first_at.0)
        .unwrap_or_else(|| panic!("{receiver} holds a statement at {first_at:?}"));
    let from = *trace
        .statements(source, ..=first_at.0)
        .last()
        .unwrap_or_else(|| panic!("{source} holds a statement at or before {first_at:?}"));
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
                seam_at(&trace, ("S7", "galaxy book", "galaxy"), t1),
            ),
            (
                "[M13] T3 into System 8",
                seam_at(&trace, ("galaxy", "galaxy book", "S8"), t2),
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
        let at = client.realm_view.realm_newest_tick(hull_realm())?;
        let drawn = client.realm_view.realm_pose(hull_realm(), at.0 as f64)?;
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
    let fabric = FaultFabric::new(seed, 2);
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
    let fabric = FaultFabric::new(seed, 2);
    let stick = Stick::default();
    let cluster = p2_cluster_planet_in_system_and(&fabric, 8, spares);
    let (topo, _session, player) = boot_planet_rig(cluster, &fabric, &stick, PLANET_AT_M);
    stick.set(1);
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
    let fabric = FaultFabric::new(0x0051_9319, 2);
    let (topo, stick, _pilot) = a_piloted_hull(&fabric);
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
    let stick = Stick::default();
    let (mut topo, _session, pilot) = boot_hull_cell(fabric, &stick, 60.0, true);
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
    let newest = with_client(topo, |client| client.realm_view.realm_newest_tick(realm))?;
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
    let drawn_by = |t: &mut Topology, client: NodeId| -> BTreeSet<RealmId> {
        let node = t.node_mut(client).and_then(|node| node.as_any_mut());
        let client = node.and_then(|any| any.downcast_mut::<ScriptedClient>());
        let scene = client.map(|client| client.scene.iter().map(|(realm, _)| realm).collect());
        scene.unwrap_or_default()
    };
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
    let second_draws = drawn_by(&mut topo, WATCHER);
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
    let mut pictures = vec![drawn_by(&mut topo, vd_tests::rigs::CLIENT)];
    stick.set(-1);
    let out = both_until(&mut topo, 400, |t| {
        pictures.push(drawn_by(t, vd_tests::rigs::CLIENT));
        crossed_to(t, GALAXY, subject)
    });
    stick.set(0);
    let ended = both_until(&mut topo, 600, |t| {
        pictures.push(drawn_by(t, vd_tests::rigs::CLIENT));
        live_sagas(t) == 0
    });
    let _ = both_until(&mut topo, 60, |t| {
        pictures.push(drawn_by(t, vd_tests::rigs::CLIENT));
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

/// The realms that the client on `node` draws.
fn realms_drawn(topo: &mut Topology, node: NodeId) -> BTreeSet<RealmId> {
    let node = topo.node_mut(node).and_then(|node| node.as_any_mut());
    let client = node.and_then(|any| any.downcast_mut::<ScriptedClient>());
    let scene = client.map(|client| client.scene.iter().map(|(realm, _)| realm).collect());
    scene.unwrap_or_default()
}

/// A second player of the same gateway logs in and stands still in the realm of `node`; in the galaxy 60 km from System 7.
fn the_second_player_stands_in(
    topo: &mut Topology,
    fabric: &FaultFabric,
    subject: EntityId,
    node: NodeId,
) {
    topo.add_node(Box::new(watcher_client(fabric, &Stick::default())));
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
        stands(topo, GALAXY, DVec3::new(0.0, M25_FAR_M, 0.0));
    }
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

/// How long a way back of M27 may take, in ticks of 50 ms, so that it is a quick turn.
const M27_QUICK_TICKS: u64 = 100;

/// ★ M27 (F8-15e part (i), the second reader's finding: M26 stands still for three seconds after each way; the step 1
/// plan's §3.123 item 4; written before its run): NOTHING BLINKS AT A QUICK TURN. The player goes one way and, in the tick
/// in which it is over, the next one: so the parts of the picture that two hand-overs leave behind are held at one time.
/// Five tapes alone and five beside a second player in the realm that the first way leads into: one on a good line, and four
/// on a slow one. Required beside M26's three clauses:
/// (4) the fixture: no way is over when it begins, and each way after the first one takes 5 s at most.
///
/// PREDICTED: PASSES. (On the text of F8-15d (2) FAILS on the slow lines.)
///
/// ★ CORRECTED after the first run: two of the four fixtures were wrong. The hull had its engine while the player went
/// aboard with the stick held, so it flew off with them: it had left System 7 before the tape began, a way ashore took
/// 20 s, and the ship passed its own range, 1.58 km, in the tape. Now a hull has its engine on its own ways alone.
///
/// **Example.** A pilot flies out of System 7, turns at once, and is back two seconds later. System 7, its ships and System 8
/// stand in the picture at each moment.
fn m27_nothing_blinks_at_a_quick_turn(ways: &[Way]) {
    let seen = nothing_blinks("M27", ways, M27_ENGINE, 4);
    let is_no_turn = |took: &Vec<Option<u64>>| {
        let ticks: Vec<u64> = took.iter().map(|took| took.unwrap_or(u64::MAX)).collect();
        ticks.contains(&1) | ticks[1..].iter().any(|took| *took > M27_QUICK_TICKS)
    };
    let took = seen.into_iter().map(|seen| seen.took);
    let no_turns: Vec<Vec<Option<u64>>> = took.filter(is_no_turn).collect();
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
        let (config, kind, forest) = {
            let world = world_of(&mut self.topo, old);
            let forest = std::mem::take(&mut *world.resource_mut::<vd_sim::stub::RealmRegions>());
            (
                world.resource::<vd_sim::stub::StubConfig>().clone(),
                world.resource::<vd_sim::runtime::NodeIdentity>().kind,
                forest,
            )
        };
        if new != old {
            let directory = &mut world_of(&mut self.topo, ORCH)
                .resource_mut::<vd_node::orchestrator::DirectoryRes>()
                .0;
            let leases: Vec<(DirectoryKey, Fence)> = directory
                .entries()
                .filter(|(key, record)| {
                    matches!(key, DirectoryKey::Realm(_) | DirectoryKey::Ship(_))
                        & (record.authority.node() == old)
                })
                .map(|(key, record)| (*key, record.fence))
                .collect();
            for (key, fence) in leases {
                let _ = directory.revoke(key, fence);
            }
        }
        start_shard(&mut self.topo, &self.fabric, new, kind, config);
        *world_of(&mut self.topo, new).resource_mut::<vd_sim::stub::RealmRegions>() = forest;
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
        let (mut topo, _session, _player) = boot_hull_cell(fabric, &Stick::default(), 20.0, false);
        let thing = EntityId::pack(
            EntityKind::Debris,
            u32::try_from(SHARD.0).expect("the node id fits"),
            seq,
            0,
        );
        seed_loose(
            &mut topo,
            SHARD,
            SYSTEM,
            thing,
            frame_of(SYSTEM),
            DVec3::new(0.0, 0.0, 15.0),
            DVec3::new(0.0, 0.0, 3.0),
        );
        LooseWatch {
            topo,
            thing,
            trace: Trace::default(),
            ticks: 0,
            lost_at: None,
        }
    }

    /// Each live shard that has a copy of the thing, with the copy's status.
    fn copies(&mut self) -> Vec<(NodeId, vd_sim::stub::TransientStatus)> {
        let dead = self.topo.dead_nodes();
        let mut found = Vec::new();
        for node in HULL_RIG_SHARDS {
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
    // The gateway hears nothing of the galaxy's shard.
    hold_link(&fabric, GALAXY, GATEWAY, true);
    stick.set(1);
    // H1: out of System 7 into the galaxy, past its commit.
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

/// A shard's process crashes, and a new process with its number starts 20 ticks later, with the realms that the
/// rig's forest names (G-DEST-RESTART).
fn a_shard_starts_again(run: &mut Leaver, node: NodeId) {
    let (config, kind, forest) = {
        let world = world_of(&mut run.topo, node);
        let forest = std::mem::take(&mut *world.resource_mut::<vd_sim::stub::RealmRegions>());
        (
            world.resource::<vd_sim::stub::StubConfig>().clone(),
            world.resource::<vd_sim::runtime::NodeIdentity>().kind,
            forest,
        )
    };
    run.fabric.crash(node);
    let _ = run.until(20, |_| false);
    start_shard(&mut run.topo, &run.fabric, node, kind, config);
    *world_of(&mut run.topo, node).resource_mut::<vd_sim::stub::RealmRegions>() = forest;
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
    let fabric = FaultFabric::with_lane_order_and_redial(seed, 2, mesh_redial(RIG_TICK_HZ));
    let stick = Stick::default();
    let (cluster, store) = hull_crossing_cluster_d3(
        &fabric,
        8,
        &[],
        Some(RigD3::cloud_without_reaper(RIG_TICK_HZ)),
    );
    let (topo, _session, player) = boot_hull_rig(cluster, &fabric, &stick, 20.0, false);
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

/// M17's tape up to the re-home's commit. After it, both links between the galaxy and the orchestrator are cut, and the
/// stick turns inward, so that the player stays at System 7.
fn m17_to_the_re_homes_commit(run: &mut Leaver) -> M17Window {
    let (home, far, thing, key) = (run.home.node, run.far.node, run.thing, run.key);
    hold_link(&run.fabric, GATEWAY, far, true);
    run.fabric.keep_sent(MsgClass::Saga);
    let (committed, _) = run.fly_to_the_commit();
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
/// to the galaxy is cut from before the commit, so the galaxy holds no copy and answers "no copy" to each promote; the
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
