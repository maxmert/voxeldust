//! ★ S1.9 PART 3's COPY GATES: THE COPY AT THE SEAM FOLLOWS THE THING'S OWN MOTION (the physics track's step 1; the step 1
//! plan's §3.48 gates 4–7 and 9, each tolerance written before the build and its run; ruling PH42).
//!
//! The rig is the shard's own schedule at the rig's tick (0.05 s, no field, no ground). A walker crosses in through the
//! real messages: the destination takes the input slot, the directory's head, the crossing (stamped at the rig's clock,
//! so its first step here steps no gap) and the promote from the first crossing's source, `FIRST`. Its stick is the
//! session's own input, full forward. The rig's walker wears the rig's suit (2 m/s at its cruise), so its reach is
//! 8.906 m at its cruise (G-REACH's first answer).

use super::*;
use crate::stub::drive::OwnBody;
use crate::stub::walker::Walker;
use vd_core::occupant::{Records, Suit};

/// The first crossing's source: the node that keeps the copy.
const FIRST: NodeId = DEST_OWNER;
/// The next destination of a chain (gate 6 (c)).
const NEXT: NodeId = NodeId(77);
/// The ticks a gate waits at most for the copy to go.
const BOUND: u64 = 400;

/// The place a crossing lands at, stamped at the rig's clock (universe tick 100).
fn landing() -> StampedPose {
    StampedPose::at_rest(
        FrameRef::SystemSpace { system_seed: 7 },
        DVec3::new(4.0, -5.0, 6.0),
        UniverseTick(100),
    )
}

/// A rig of `kind` with `cfg`, its realm granted.
fn rig_of(kind: NodeKind, cfg: StubConfig) -> Rig {
    let mut rig = Rig::with_config_and_kind(cfg, kind);
    rig.grant_realm();
    rig
}

/// A walker crosses into `rig` from `FIRST` and is promoted at `Fence(2)`: the destination registers the copy.
fn cross_in(rig: &mut Rig) {
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let _ = rig.tick(vec![adopted_head(Fence(2))]);
    let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), landing())]);
    let _ = rig.tick(vec![promote_msg(Fence(2), FIRST)]);
}

/// The registration of `SUBJECT`'s copy at `FIRST`, if any.
fn copy_of(rig: &Rig) -> Option<GhostNeighbor> {
    rig.world
        .resource::<GhostColliderRegistration>()
        .get(SUBJECT, FIRST)
        .copied()
}

/// The delete of `entity`'s copy at `fence`, as a flow.
fn delete(entity: EntityId, fence: Fence) -> InterShardFlow {
    InterShardFlow::Ghost(GhostFlow::Despawn {
        entity,
        source_fence: fence,
    })
}

/// The delete of `entity`'s copy at `fence` from `from`, as the copy's node receives it on the reliable carrier.
fn delete_in(from: NodeId, entity: EntityId, fence: Fence) -> Inbound {
    Inbound::Wire {
        from,
        class: MsgClass::GhostReliable,
        bytes: crate::io::bytes(postcard::to_allocvec(&delete(entity, fence)).expect("encode")),
    }
}

/// A saga promote of `entity` at `fence` for `transfer`, from `source`.
fn promote_of(entity: EntityId, transfer: TransferId, fence: Fence, source: NodeId) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Promote(PromoteCmd {
            transfer,
            subject: DirectoryKey::Entity(entity),
            new_fence: fence,
            step_id: PROMOTE_STEP,
            source,
        }),
    )
}

/// What one run of G-COPY-EDGE read: the tick of the delete (from the first stick after the promote), the edge and the
/// dot's distance from the anchor at the delete (their bits), and the band exits counted.
#[derive(Debug, PartialEq, Eq)]
struct EdgeRun {
    delete_at: u64,
    edge_bits: u64,
    past_bits: u64,
    band_exits: u64,
}

/// ★ ONE RUN OF G-COPY-EDGE (§3.48 gate 4) on `kind`, the server's speed `move_speed_mps`: the walker holds the stick
/// full forward. The edge is read from the thing's own state: its distance from the anchor at its first stated reach, plus
/// that reach. The copy stays while the dot is within the edge; the first sweep past it sends one delete with the
/// promote's fence, ends the registration and counts one band exit; the next tick sends nothing.
fn edge_run(kind: NodeKind, move_speed_mps: f64) -> EdgeRun {
    let mut rig = rig_of(
        kind,
        StubConfig {
            move_speed_mps,
            ..config()
        },
    );
    cross_in(&mut rig);
    let anchor = copy_of(&rig)
        .expect("the promote registers the copy")
        .anchor;
    let tier = config().frame.tier();
    let mut due: Option<f64> = None;
    let (mut first_held, mut last_held) = (None, None);
    for n in 1..=BOUND {
        let sent = rig.tick(vec![input_for(SESSION, 5 + n, GATEWAY)]);
        let dot = rig.world.resource::<Dots>().0[&SESSION];
        let from_anchor = dot.pose.pos.delta_m(anchor, tier).length();
        let edge = *due.get_or_insert_with(|| {
            from_anchor
                + dot
                    .walker()
                    .window_travel_m
                    .expect("the walker states its reach at its first step")
        });
        if from_anchor <= edge {
            assert_eq!(
                flows_to(&sent, FIRST),
                Vec::<InterShardFlow>::new(),
                "tick {n}: the copy stays while the dot is within its edge ({from_anchor} m of {edge} m)"
            );
            let held = copy_of(&rig).expect("the registration stays").edge_m;
            first_held = first_held.or(held);
            last_held = held;
            continue;
        }
        assert_eq!(
            flows_to(&sent, FIRST),
            vec![delete(SUBJECT, Fence(2))],
            "tick {n}: one delete with the promote's fence at the first sweep past the edge"
        );
        assert_eq!(copy_of(&rig), None, "tick {n}: the registration ends");
        assert_eq!(
            (first_held.map(f64::to_bits), last_held.map(f64::to_bits)),
            (Some(edge.to_bits()), Some(edge.to_bits())),
            "the registration held the thing's own edge, fixed once"
        );
        let band_exits = rig.world.resource::<StubStats>().ghost_band_exits;
        let after = rig.tick(vec![input_for(SESSION, 6 + n, GATEWAY)]);
        assert_eq!(
            flows_to(&after, FIRST),
            Vec::<InterShardFlow>::new(),
            "the sweep is silent after the registration ends"
        );
        return EdgeRun {
            delete_at: n,
            edge_bits: edge.to_bits(),
            past_bits: from_anchor.to_bits(),
            band_exits,
        };
    }
    panic!("no delete in {BOUND} ticks");
}

/// ★ G-COPY-EDGE (§3.48 gate 4; the red run first): the copy goes at the first sweep past the thing's own edge, one band
/// exit; the server's speed set ten times larger moves no tick of the delete (the control: the sweep reads no server
/// speed).
///
/// **Example.** A player cruises at 2 m/s out of System 8 into System 7. System 7's law states that the player can go
/// 8.906 m in the next 20 steps, so System 8 keeps its copy until the player is 8.906 m past the place where it stated
/// that, 91 ticks after its first step here — not 2.0 m past it, as the server's one speed set it.
#[test]
fn g_copy_edge_the_copy_goes_at_the_first_sweep_past_the_things_own_reach() {
    let run = edge_run(system_kind(), 2.0);
    assert_eq!(run.band_exits, 1, "one band exit");
    eprintln!(
        "G-COPY-EDGE READING: the delete at tick {} after the first stick, the edge {:.6} m, the dot {:.6} m from the \
         anchor",
        run.delete_at,
        f64::from_bits(run.edge_bits),
        f64::from_bits(run.past_bits)
    );
    assert_eq!(
        edge_run(system_kind(), 20.0),
        run,
        "the control: the server's speed ten times larger moves no tick of the delete"
    );
}

/// ★ G-COPY-CONTROLS (§3.48 gate 5, RESTATED by F8-16a; its name was G-COPY-UNSTATED): on a ship profile with a body (the
/// seat's interim) a promoted player flies on for as long as the old picture can show its copy, `COPY_TICKS` + 1 ticks, and
/// states no reach there (counted). Then the player stands at the controls and goes nowhere, so the player states a reach of
/// nought, and the copy's edge is where the player stands.
/// - A player who landed 0.1 m past the line (as nearly every crossing does): one delete, in that tick.
/// - One who landed 0.1 m before it: no delete in 500 ticks, because the player never leaves that place.
///
/// Before F8-16a the player stated no reach there, so each star system kept its copy of each pilot for ever ((aaa) of the
/// registry, the matrix's M4).
///
/// **Example.** A player walks aboard a parked ship and takes its stick. The star system's copy of the player goes some ticks
/// after the take-over, and not when the ship is in another star system.
#[test]
fn g_copy_controls_a_player_at_the_controls_goes_nowhere_and_its_copy_ends() {
    let stands = crate::stub::COPY_TICKS + 1;
    for (past_m, gone_at) in [(0.1, Some(stands)), (-0.1, None)] {
        let mut rig = rig_of(
            NodeKind::Shard(crate::capability::profiles::ship().expect("ship profile")),
            config(),
        );
        rig.world
            .insert_resource(OwnBody(Some(super::pilot::a_built_hull())));
        // The realm's own bound: its line lies 50 m inside it, and the player lands `past_m` past that line.
        let from_centre = landing()
            .pos
            .delta_m(LatticePos::ORIGIN, landing().frame.tier());
        let bound_m = from_centre.length() + band().inset() + past_m;
        *rig.world.resource_mut::<RealmRegions>() = RealmRegions::new(vec![
            root_region(),
            region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, bound_m),
        ]);
        let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
        let _ = rig.tick(vec![adopted_head(Fence(2))]);
        let _ = rig.tick(vec![crossing_msg(TransferId(7), Fence(2), landing())]);
        let mut deletes = Vec::new();
        for n in 0..=500_u64 {
            rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(100 + n);
            let promote = (n == 0).then(|| promote_msg(Fence(2), FIRST));
            let word = promote.unwrap_or_else(|| input_for(SESSION, 5 + n, GATEWAY));
            let sent = flows_to(&rig.tick(vec![word]), FIRST);
            let gone = sent
                .iter()
                .filter(|flow| **flow == delete(SUBJECT, Fence(2)));
            deletes.extend(gone.map(|_| n));
        }
        assert_eq!(
            deletes,
            Vec::from_iter(gone_at),
            "{past_m} m past the line: the ticks behind the promote with a delete"
        );
        let dot = rig.world.resource::<Dots>().0[&SESSION];
        assert_eq!(
            (dot.walker().window_travel_m, dot.pose.vel, dot.pose.pos),
            (Some(0.0), DVec3::ZERO, landing().pos),
            "at the controls nobody walks"
        );
        assert_eq!(
            copy_of(&rig).map(|copy| copy.edge_m),
            gone_at.is_none().then_some(Some(0.0)),
            "the edge is where the player stands"
        );
        let stats = rig.world.resource::<StubStats>();
        assert_eq!(
            (stats.ghost_band_unstated, stats.ghost_band_exits),
            (stands, 0),
            "{past_m} m past the line: the ticks with no reach, and no edge was passed"
        );
    }
}

/// What one run of G-COPY-OWNER-LEFT read (the counts of the shard at each part's end).
#[derive(Debug, PartialEq, Eq)]
struct OwnerLeftRun {
    skipped_departing: u64,
    owner_left: u64,
    skipped_copy: u64,
    chain_despawns: u64,
    chain_owner_left: u64,
}

/// ★ ONE RUN OF G-COPY-OWNER-LEFT (§3.48 gate 6) on `kind`:
/// - (b) the dot departs (a logout before the directory confirms it): the registration stays and the sweep counts a skip
///   each tick;
/// - (a) the directory confirms the logout and the dot goes: the same tick's sweep sends one delete with the
///   registration's fence, ends the registration and counts `ghost_owner_left` 1;
/// - (b) the dot is a copy itself (the player crossed on to the next destination): the registration stays, a skip each
///   tick;
/// - (c) the chain: the next destination deletes that copy, and the same tick's sweep deletes the first copy.
fn owner_left_run(kind: NodeKind) -> OwnerLeftRun {
    // (b) and (a): the logout.
    let mut rig = rig_of(kind, config());
    cross_in(&mut rig);
    let skipped = |rig: &Rig| rig.world.resource::<StubStats>().ghost_feed_skipped;
    let before = skipped(&rig);
    let detach = GatewayToShard::DetachSession {
        session: SESSION,
        fence: Fence(1),
    };
    let sent = rig.tick(vec![wire_msg(GATEWAY, MsgClass::Control, &detach)]);
    let sent2 = rig.tick(vec![]);
    assert_eq!(
        (flows_to(&sent, FIRST), flows_to(&sent2, FIRST)),
        (Vec::new(), Vec::new()),
        "(b) a departing dot: no delete"
    );
    assert_ne!(copy_of(&rig), None, "(b) a departing dot keeps its copy");
    let skipped_departing = skipped(&rig) - before;
    let confirmed = wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::DirectoryReply(DirectoryReply::Head {
            key: DirectoryKey::Entity(SUBJECT),
            record: None,
        }),
    );
    let sent = rig.tick(vec![confirmed]);
    assert_eq!(
        rig.world.resource::<Dots>().0.get(&SESSION),
        None,
        "(a) the logout removed the dot"
    );
    assert_eq!(
        flows_to(&sent, FIRST),
        vec![delete(SUBJECT, Fence(2))],
        "(a) one delete with the registration's fence"
    );
    assert_eq!(copy_of(&rig), None, "(a) the registration ends");
    let owner_left = rig.world.resource::<StubStats>().ghost_owner_left;

    // (b) and (c): the chain. The player crosses on to `NEXT`: the saga's demote at Fence(3) leaves the dot here as a copy.
    let mut rig = rig_of(kind, config());
    cross_in(&mut rig);
    let before = skipped(&rig);
    let sent = rig.tick(vec![demote_msg(SUBJECT, Fence(3))]);
    let sent2 = rig.tick(vec![]);
    assert_eq!(
        (flows_to(&sent, FIRST), flows_to(&sent2, FIRST)),
        (Vec::new(), Vec::new()),
        "(b) a dot that is a copy itself: no delete"
    );
    assert_ne!(copy_of(&rig), None, "(b) the registration stays");
    let skipped_copy = skipped(&rig) - before;
    // (c) `NEXT`'s sweep deletes its copy here with its own fence; this shard's sweep then finds the dot gone.
    let sent = rig.tick(vec![delete_in(NEXT, SUBJECT, Fence(3))]);
    assert_eq!(
        rig.world.resource::<Dots>().0.get(&SESSION),
        None,
        "(c) the next destination's delete removed the copy here"
    );
    assert_eq!(
        flows_to(&sent, FIRST),
        vec![delete(SUBJECT, Fence(2))],
        "(c) the same tick's sweep deletes the first copy with its own fence"
    );
    assert_eq!(copy_of(&rig), None, "(c) the registration ends");
    assert_eq!(
        flows_to(&rig.tick(vec![]), FIRST),
        Vec::<InterShardFlow>::new(),
        "(c) then the sweep is silent"
    );
    let stats = rig.world.resource::<StubStats>();
    OwnerLeftRun {
        skipped_departing,
        owner_left,
        skipped_copy,
        chain_despawns: stats.ghost_despawns,
        chain_owner_left: stats.ghost_owner_left,
    }
}

/// ★ G-COPY-OWNER-LEFT (§3.48 gate 6; the red run first): the owner that leaves ends its copy; a departing dot and a dot
/// that is a copy itself keep it; a chain cleans itself.
///
/// **Example.** A player walks from Planet 7 into System 7 and logs out there. System 7's sweep finds the player's dot
/// gone and deletes the copy on Planet 7's node. A player that walks on into the galaxy ends both copies in turn.
#[test]
fn g_copy_owner_left_the_owner_that_leaves_ends_its_copy_and_a_chain_cleans_itself() {
    assert_eq!(
        owner_left_run(system_kind()),
        OwnerLeftRun {
            skipped_departing: 2,
            owner_left: 1,
            skipped_copy: 2,
            chain_despawns: 1,
            chain_owner_left: 1,
        }
    );
}

/// What one run of G-COPY-LATE-DELETE read: the dot after the return's promote and the counts.
#[derive(Debug, PartialEq)]
struct LateDeleteRun {
    dot: Dot,
    refused: u64,
    no_copy: u64,
    despawns: u64,
    promotes: u64,
}

/// ★ ONE RUN OF G-COPY-LATE-DELETE (§3.48 gate 7) on `kind`, on the first crossing's source: the player left a copy at
/// `Fence(2)` and returns. The return crossing (`Fence(3)`) lands on the copy; the first crossing's late delete
/// (`Fence(2)`) arrives and is refused; a delete with another fence removes no copy; the return's promote flips the dot
/// with the landed records and the landed place. ★ ADDED at the build (the track's decision under PH30; §3.48 item 5 as
/// the build CORRECTS it): after the promote the dot's fence is the return's. ★ RESTATED by F8-16a (f44): the late delete
/// comes behind the end of the source's hold, as in the game; where it `is_early` it comes while the hold is open, it goes
/// with the hold, and it is refused there, because the return landed meanwhile.
fn late_delete_run(kind: NodeKind, is_early: bool) -> LateDeleteRun {
    let mut rig = Rig::with_config_and_kind(config(), kind);
    let entity = make_retained_ghost(&mut rig, Fence(2));
    let the_hold_ends = |rig: &mut Rig| {
        let now = rig.world.resource::<ClockSample>().local_tick.0;
        rig.set_local_tick(now + COPY_TICKS);
        let _ = rig.tick(vec![]);
        assert_eq!(rig.world.resource::<HandoffHolds>().0.len(), 0, "the hold");
    };
    let taken = ghost_lifecycle(GhostFlow::SpawnV2 {
        entity,
        source_fence: Fence(2),
    });
    if is_early {
        let _ = rig.tick(vec![delete_in(DEST_OWNER, entity, Fence(2))]);
    } else {
        let _ = rig.tick(vec![taken]);
        the_hold_ends(&mut rig);
    }
    let landed = Records {
        suit: Some(Suit {
            engaged: Some(true),
            ..Suit::worn(config().login_suit)
        }),
        switch_seen: Some(true),
        ..Walker::login(&config()).records()
    };
    let place = StampedPose::at_rest(
        config().frame,
        DVec3::new(7.0, 1.0, -2.0),
        UniverseTick(100),
    );
    let _ = rig.tick(vec![crossing_msg_of(
        entity,
        TransferId(8),
        Fence(3),
        place,
        landed.blob(entity),
    )]);
    assert_eq!(
        rig.world.resource::<StubStats>().crossings_applied,
        1,
        "the return lands on the copy"
    );
    if is_early {
        the_hold_ends(&mut rig);
    } else {
        let _ = rig.tick(vec![delete_in(DEST_OWNER, entity, Fence(2))]);
    }
    assert_ne!(
        rig.world.resource::<Dots>().0.get(&SESSION),
        None,
        "the late delete leaves the copy that the return landed on"
    );
    let _ = rig.tick(vec![delete_in(DEST_OWNER, entity, Fence(5))]);
    assert_ne!(
        rig.world.resource::<Dots>().0.get(&SESSION),
        None,
        "a delete with another fence removes no copy"
    );
    let _ = rig.tick(vec![promote_of(
        entity,
        TransferId(8),
        Fence(3),
        DEST_OWNER,
    )]);
    let dot = rig.world.resource::<Dots>().0[&SESSION];
    assert_eq!(
        dot.authority,
        Authority::Owned { fence: Fence(3) },
        "the return's promote flips the copy"
    );
    assert_eq!(dot.walker().records(), landed, "the landed records");
    assert_eq!(dot.pose, place, "the landed place");
    assert_eq!(dot.entity_fence, Fence(3), "the return's fence (ADDED)");
    let stats = rig.world.resource::<StubStats>();
    LateDeleteRun {
        dot,
        refused: stats.ghost_despawn_refused_landed,
        no_copy: stats.ghost_despawn_no_host,
        despawns: stats.ghost_despawns,
        promotes: stats.promotes_confirmed,
    }
}

/// ★ G-COPY-LATE-DELETE (§3.48 gate 7; the red run first): a late delete never removes the copy that a return crossing
/// landed on; the return's promote finds it.
///
/// **Example.** A player walks out of Planet 7 into System 7 and turns back at once. System 7's delete of Planet 7's copy
/// is late on the link, and the return lands on the copy first. The delete carries the first crossing's fence, older than
/// the return's, so Planet 7 keeps the copy and the return's promote finds it.
#[test]
fn g_copy_late_delete_a_late_delete_never_removes_a_copy_that_a_return_landed_on() {
    for is_early in [false, true] {
        let run = late_delete_run(system_kind(), is_early);
        assert_eq!(
            (run.refused, run.no_copy, run.despawns, run.promotes),
            (1, 1, 0, 1),
            "the late delete refused and counted; the other fence found no copy; nothing removed; one promote ({is_early})"
        );
    }
}

/// ★ G-IDENTICAL (HR4; §3.48 gate 9): gates 4, 6 and 7 on a star system's shard and on a planet's shard give equal
/// results, bit for bit.
#[test]
fn g_identical_the_copy_gates_give_the_same_bits_on_a_star_systems_shard_and_a_planets_shard() {
    assert_eq!(
        edge_run(system_kind(), 2.0),
        edge_run(planet_kind(), 2.0),
        "gate 4"
    );
    assert_eq!(
        owner_left_run(system_kind()),
        owner_left_run(planet_kind()),
        "gate 6"
    );
    for is_early in [false, true] {
        let (system, planet) = (
            late_delete_run(system_kind(), is_early),
            late_delete_run(planet_kind(), is_early),
        );
        assert_eq!(
            (
                system.dot.pose.pos,
                system.dot.pose.vel.to_array().map(f64::to_bits)
            ),
            (
                planet.dot.pose.pos,
                planet.dot.pose.vel.to_array().map(f64::to_bits)
            ),
            "gate 7: the place and the velocity"
        );
        assert_eq!(system, planet, "gate 7");
    }
}

// ── G-COPY-SOURCES and G-COPY-SAME-SOURCE (F7-5; the step 1 plan's §3.97 item 5): one entry for each copy ──────────

/// The hand-over that takes the walker on from here (its demote here).
const ON: TransferId = TransferId(8);
/// The hand-over that brings the walker back here (its crossing and its promote here).
const BACK: TransferId = TransferId(9);

/// ★ The book's entries of `SUBJECT`: the node that keeps the copy, the entry's fence and its anchor, in the book's
/// order.
fn entries(rig: &Rig) -> Vec<(NodeId, Fence, LatticePos)> {
    rig.world
        .resource::<GhostColliderRegistration>()
        .of(SUBJECT)
        .map(|n| (n.source, n.fence, n.anchor))
        .collect()
}

/// The saga's demote of `entity` at `fence` for the hand-over `transfer` (the walker crossed on from here).
fn demote_of(entity: EntityId, transfer: TransferId, fence: Fence) -> Inbound {
    wire_msg(
        ORCH,
        MsgClass::Saga,
        &InterShardFlow::Demote(DemoteCmd {
            transfer,
            subject: DirectoryKey::Entity(entity),
            new_owner_fence: fence,
            step_id: DEMOTE_STEP,
        }),
    )
}

/// The place where the return lands: 1 m from the first landing, along the walker's forward.
fn back_landing() -> StampedPose {
    StampedPose::at_rest(
        FrameRef::SystemSpace { system_seed: 7 },
        DVec3::new(4.0, -5.0, 5.0),
        UniverseTick(100),
    )
}

/// What one run of G-COPY-SOURCES or G-COPY-SAME-SOURCE read.
#[derive(Debug, PartialEq)]
struct SourcesRun {
    /// The book's entries of the walker after the return.
    after_return: Vec<(NodeId, Fence, LatticePos)>,
    /// Each flow that the sweep sent to `FIRST` or to `NEXT` during the walk: the tick (from the first stick), the node
    /// and the flow.
    sent: Vec<(u64, NodeId, InterShardFlow)>,
    /// The book's entries of the walker at the end of the walk.
    at_end: Vec<(NodeId, Fence, LatticePos)>,
}

/// ★ ONE RUN of G-COPY-SOURCES (`from` is `NEXT`) or G-COPY-SAME-SOURCE (`from` is `FIRST`) on `kind`: the walker
/// crosses in from `FIRST` at fence 2, crosses on to `from` (the demote of the hand-over `ON` at fence 3), and comes
/// back from `from` before `from` ends this copy: the return of the hand-over `BACK` lands on the copy at fence 4, 1 m
/// from the first landing, and `from`'s promote flips it. Then the stick is full forward for `BOUND` ticks.
fn sources_run(kind: NodeKind, from: NodeId) -> SourcesRun {
    let mut rig = rig_of(kind, config());
    cross_in(&mut rig);
    let _ = rig.tick(vec![demote_of(SUBJECT, ON, Fence(3))]);
    let _ = rig.tick(vec![crossing_msg_of(
        SUBJECT,
        BACK,
        Fence(4),
        back_landing(),
        Walker::login(&config()).records().blob(SUBJECT),
    )]);
    let _ = rig.tick(vec![promote_of(SUBJECT, BACK, Fence(4), from)]);
    let after_return = entries(&rig);
    let mut sent = Vec::new();
    for n in 1..=BOUND {
        let out = rig.tick(vec![input_for(SESSION, 5 + n, GATEWAY)]);
        for node in [FIRST, NEXT] {
            sent.extend(flows_to(&out, node).into_iter().map(|flow| (n, node, flow)));
        }
    }
    SourcesRun {
        after_return,
        sent,
        at_end: entries(&rig),
    }
}

/// The nodes and the flows of a run's `sent`, with no tick.
fn flows_of(run: &SourcesRun) -> Vec<(NodeId, InterShardFlow)> {
    run.sent
        .iter()
        .map(|(_, node, flow)| (*node, flow.clone()))
        .collect()
}

/// ★ G-COPY-SOURCES (F7-5; the step 1 plan's §3.97 item 5; the red run first): a return to this shard keeps the entry
/// of the older copy beside the new one, and each entry ends its own copy with its own fence.
///
/// **Example.** A player walks out of a hull berthed near System 7's edge into System 7, steps out into the galaxy and
/// back into System 7 at once, and flies on. System 7 keeps an entry for the hull's copy and one for the galaxy's, and
/// it deletes each copy when the player passes that copy's edge.
#[test]
fn g_copy_sources_a_return_keeps_the_entry_of_the_older_copy_and_each_entry_ends_its_own_copy() {
    let run = sources_run(system_kind(), NEXT);
    println!(
        "G-COPY-SOURCES reading: the flows of the walk (tick, node, flow): {:?}",
        run.sent
    );
    assert_eq!(
        run.after_return,
        vec![
            (NEXT, Fence(4), back_landing().pos),
            (FIRST, Fence(2), landing().pos)
        ],
        "(a) after the return the book holds both copies: NEXT's at fence 4 and FIRST's at fence 2"
    );
    assert_eq!(
        flows_of(&run),
        vec![
            (FIRST, delete(SUBJECT, Fence(2))),
            (NEXT, delete(SUBJECT, Fence(4)))
        ],
        "(b) one delete of each copy with its own fence, each once"
    );
    assert_eq!(run.at_end, Vec::new(), "(c) then the book is empty");
}

/// ★ G-COPY-SAME-SOURCE (F7-5; the step 1 plan's §3.97 item 5; the control of the replace rule): a return from the node
/// that keeps the older copy replaces that entry, because the node keeps one dot of the thing.
///
/// **Example.** A player walks out of Planet 7 into System 7, back onto Planet 7, and out again. System 7 keeps one
/// entry for Planet 7's copy, at the newest crossing's fence and place.
#[test]
fn g_copy_same_source_a_return_from_the_same_node_replaces_its_entry() {
    let run = sources_run(system_kind(), FIRST);
    println!(
        "G-COPY-SAME-SOURCE reading: the flows of the walk (tick, node, flow): {:?}",
        run.sent
    );
    assert_eq!(
        run.after_return,
        vec![(FIRST, Fence(4), back_landing().pos)],
        "one entry: FIRST's at fence 4, with the second landing as its anchor"
    );
    assert_eq!(
        flows_of(&run),
        vec![(FIRST, delete(SUBJECT, Fence(4)))],
        "one delete with fence 4, and none with fence 2"
    );
    assert_eq!(run.at_end, Vec::new(), "then the book is empty");
}

/// ★ G-IDENTICAL (HR4; the step 1 plan's §3.97 item 5): G-COPY-SOURCES and G-COPY-SAME-SOURCE on a star system's shard
/// and on a planet's shard give equal readings, bit for bit.
#[test]
fn g_identical_the_copies_of_each_source_give_the_same_bits_on_two_shard_kinds() {
    assert_eq!(
        sources_run(system_kind(), NEXT),
        sources_run(planet_kind(), NEXT),
        "G-COPY-SOURCES"
    );
    assert_eq!(
        sources_run(system_kind(), FIRST),
        sources_run(planet_kind(), FIRST),
        "G-COPY-SAME-SOURCE"
    );
    assert_eq!(
        join_run(system_kind()),
        join_run(planet_kind()),
        "G-COPY-JOIN"
    );
}

// ── G-COPY-JOIN (F7-5): the join moves each entry of the thing ─────────────────────────────────────────────────────

/// A re-home of `SUBJECT` from `source` at `fence` by the hand-over `transfer`, to `place`, as the orchestrator sends
/// it at its commit: the command with the thing's bytes, then the directory's head, which names this shard.
fn re_home_of(
    transfer: TransferId,
    fence: Fence,
    source: NodeId,
    place: StampedPose,
) -> Vec<Inbound> {
    let key = DirectoryKey::Entity(SUBJECT);
    let re_home = InterShardFlow::ReHome(ReHomeCmd {
        transfer,
        universe_epoch: vd_core::EpochId(1),
        subject: key,
        new_fence: fence,
        step_id: RE_HOME_STEP,
        state: ReHomeState::PoseAndState {
            pose: place,
            state: Walker::login(&config()).records().blob(SUBJECT),
        },
        source,
    });
    vec![
        wire_msg(ORCH, MsgClass::Saga, &re_home),
        head(key, SHARD, fence),
    ]
}

/// What G-COPY-JOIN reads.
#[derive(Debug, PartialEq)]
struct JoinRun {
    /// The entries of the walker after the join: the node that keeps each copy, and the session of the dot it mirrors.
    joined: Vec<(NodeId, SessionId)>,
    /// The flows of the walk to `FIRST` and `NEXT`: (tick, node, flow).
    sent: Vec<(u64, NodeId, InterShardFlow)>,
    /// The entries of the walker after the walk.
    at_end: Vec<(NodeId, Fence, LatticePos)>,
}

/// A re-home lands the walker here from `FIRST` at fence 2 with no client (its entry at the body's key), and a second
/// re-home from `NEXT` at fence 3 flips the same body before its slot comes (a second entry at the same key). Then the
/// input slot joins the body, and the stick is full forward for `BOUND` ticks.
fn join_run(kind: NodeKind) -> JoinRun {
    let mut rig = rig_of(kind, config());
    let _ = rig.tick(re_home_of(ON, Fence(2), FIRST, landing()));
    let _ = rig.tick(re_home_of(BACK, Fence(3), NEXT, back_landing()));
    let _ = rig.tick(vec![open_input_slot(SESSION, GATEWAY, 5)]);
    let joined = rig
        .world
        .resource::<GhostColliderRegistration>()
        .of(SUBJECT)
        .map(|n| (n.source, n.session))
        .collect();
    let mut sent = Vec::new();
    for n in 1..=BOUND {
        let out = rig.tick(vec![input_for(SESSION, 5 + n, GATEWAY)]);
        for node in [FIRST, NEXT] {
            sent.extend(flows_to(&out, node).into_iter().map(|flow| (n, node, flow)));
        }
    }
    JoinRun {
        joined,
        sent,
        at_end: entries(&rig),
    }
}

/// ★ G-COPY-JOIN (F7-5; the step 1 plan's §3.97 item 5; its control is (2)): the input slot that joins a body with no
/// client moves the session of each entry of the thing, so the sweep finds the body by each entry, and each entry ends
/// its own copy.
///
/// **Example.** The galaxy's shard dies twice while a player crosses into System 7, and two re-homes land the same body
/// in System 7 before the player's gateway sends its slot. System 7 keeps two entries, and the slot moves both. When
/// the player walks past each copy's edge, System 7 deletes that copy, each once.
#[test]
fn g_copy_join_the_slot_moves_each_entry_of_the_thing() {
    let run = join_run(system_kind());
    println!(
        "G-COPY-JOIN reading: the flows of the walk (tick, node, flow): {:?}",
        run.sent
    );
    assert_eq!(
        run.joined,
        vec![(NEXT, SESSION), (FIRST, SESSION)],
        "both entries carry the slot's session"
    );
    let mut deletes: Vec<(NodeId, InterShardFlow)> = run
        .sent
        .iter()
        .map(|(_, node, flow)| (*node, flow.clone()))
        .collect();
    deletes.sort_by_key(|(node, _)| *node);
    assert_eq!(
        deletes,
        vec![
            (NEXT, delete(SUBJECT, Fence(3))),
            (FIRST, delete(SUBJECT, Fence(2)))
        ],
        "the walk past both edges deletes both copies, each once, with its own fence"
    );
    assert_eq!(run.at_end, Vec::new(), "then the book is empty");
}

// ── G-SWEEP-SCALE (gate 10): the sweep's cost at a realm's count ───────────────────────────────────────────────────

/// A rig that holds `n` players, each with a registered copy at each node of `sources` and a stated reach (8.906 m),
/// each 1 m from its copies' anchor: the sweep finds each dot, measures it and keeps its copies every tick.
fn sweep_rig(n: usize, sources: &[NodeId]) -> Rig {
    let mut rig = rig_of(system_kind(), config());
    for i in 0..n {
        let session = SessionId(1_000 + i as u128);
        let entity = EntityId::pack(EntityKind::Player, 10, 1_000 + i as u64, 7);
        let place = DVec3::new(10.0 * i as f64, 0.0, 0.0);
        let mut dot = slice6_dot(entity, config().frame, Authority::Owned { fence: Fence(2) });
        dot.pose = StampedPose::at_rest(config().frame, place + DVec3::X, UniverseTick(100));
        dot.walker.as_mut().expect("a login walker").window_travel_m = Some(8.906);
        rig.world.resource_mut::<Dots>().0.insert(session, dot);
        for &source in sources {
            rig.world
                .resource_mut::<GhostColliderRegistration>()
                .register(
                    entity,
                    GhostNeighbor {
                        source,
                        anchor: LatticePos::from_metres(place, config().frame.tier()),
                        session,
                        fence: Fence(2),
                        edge_m: None,
                        seam: None,
                    },
                );
        }
    }
    rig
}

/// TODAY'S WALK, replayed on the same rig (the sweep before part 3, `67edfaa1`): for each registration a walk over all
/// the dots to find its dot, then the distance against one edge. Returns the exits it finds.
fn todays_walk(rig: &Rig, edge_m: f64) -> usize {
    let dots = rig.world.resource::<Dots>();
    let registrations = rig.world.resource::<GhostColliderRegistration>();
    let mut exits = 0;
    for (&(entity, _), neighbor) in &registrations.0 {
        let Some(dot) = dots
            .0
            .values()
            .find(|d| (d.entity == entity) & d.authority.simulates())
        else {
            continue;
        };
        let from = dot
            .pose
            .pos
            .delta_m(neighbor.anchor, dot.pose.frame.tier())
            .length();
        exits += usize::from(from > edge_m);
    }
    exits
}

/// The median of one run's times, µs.
fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// One timed run: 1 000 calls of `run`, the median of each call's wall time, µs.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn timed_us(rig: &mut Rig, mut run: impl FnMut(&mut Rig)) -> f64 {
    let mut times = Vec::with_capacity(1_000);
    for _ in 0..1_000 {
        let start = std::time::Instant::now();
        run(rig);
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
        rig.world.resource_mut::<OutboundBox>().0.clear();
    }
    median_us(times)
}

/// ★ G-SWEEP-SCALE (S1.9 part 3; the step 1 plan §3.48 gate 10: a reading for the owner, PH35; a release build on this
/// Mac). The sweep alone (`feed_source_ghosts`) with 1, 600 and 2 400 copies and as many dots, five runs of 1 000 ticks
/// each; the five medians' spread is the noise, stated first. Today's walk is replayed beside it on the same rig. Each
/// reading per copy per tick. No copy goes during a run (each dot stays within its edge). ★ F7-5 (the step 1 plan's
/// §3.97 item 5): also 1 200 things with two copies each (2 400 entries).
/// `cargo test --release -p vd-sim --lib g_sweep_scale -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_sweep_scale_the_copy_sweep_finds_each_dot_by_its_session() {
    for (n, sources) in [
        (1_usize, &[FIRST][..]),
        (600, &[FIRST][..]),
        (2_400, &[FIRST][..]),
        (1_200, &[FIRST, NEXT][..]),
    ] {
        let copies = n * sources.len();
        let mut sweep = Vec::new();
        let mut walk = Vec::new();
        for _ in 0..5 {
            // One schedule for each rig: a system runs only on the world it was made for.
            let mut schedule = Schedule::default();
            schedule.add_systems(crate::stub::ghost::feed_source_ghosts);
            let mut rig = sweep_rig(n, sources);
            sweep.push(timed_us(&mut rig, |rig: &mut Rig| {
                schedule.run(&mut rig.world)
            }));
            let stats = rig.world.resource::<StubStats>().clone();
            assert_eq!(
                (stats.ghost_band_exits, stats.ghost_owner_left),
                (0, 0),
                "no copy goes during a run"
            );
            assert_eq!(
                rig.world.resource::<GhostColliderRegistration>().0.len(),
                copies
            );
            walk.push(timed_us(&mut rig, |rig: &mut Rig| {
                assert_eq!(std::hint::black_box(todays_walk(rig, 2.0)), 0);
            }));
        }
        let spread = |v: &[f64]| {
            v.iter().copied().fold(0.0_f64, f64::max)
                - v.iter().copied().fold(f64::INFINITY, f64::min)
        };
        let (s, w) = (median_us(sweep.clone()), median_us(walk.clone()));
        println!(
            "G-SWEEP-SCALE: {n} things with {} copies each ({copies} copies): the sweep {s:.3} µs a tick ({:.4} µs a \
             copy; the five medians {sweep:.3?}, the noise {:.3} µs); today's walk {w:.3} µs a tick ({:.4} µs a copy; \
             the noise {:.3} µs)",
            sources.len(),
            s / copies as f64,
            spread(&sweep),
            w / copies as f64,
            spread(&walk)
        );
    }
}
