//! C-6c — THE 3-SHARD CONTAINMENT ROUND-TRIP (task #135 capstone, harness tier).
//!
//! This gate proves the SEED-DERIVED containment model routes a subject through the FULL mandate chain
//! BOTH WAYS over a REAL 3-shard cluster (orchestrator + gateway + System 7 + Galaxy + System 8), with the
//! re-homes driven by the REAL geometric detector (`worldgen::realm_neighbourhood_for` planted per shard)
//! and the REAL transfer saga (NOTHING hand-fed — a grep of this file finds ZERO `trigger_transfer`).
//!
//! THE CORRECTED CONTAINMENT MODEL: a SIBLING crossing routes THROUGH THE SHARED PARENT. A subject leaving
//! System 7's SOI lands in the GALAXY (System 7's ancestor — the System 7 shard already has the Galaxy in
//! its neighbourhood, so it re-homes 7→Galaxy). The GALAXY shard (which hosts System 7 + System 8 as its
//! OWNED CHILDREN) then detects the subject entering System 8 and re-homes Galaxy→8. So NO shard ever needs
//! a sibling in its scan, and the between-systems space IS the Galaxy realm — which is why the round-trip
//! needs a GALAXY SHARD to own it.
//!
//! THE HEADLINE ASSERTION: the AUTHORITATIVE HOLDER (`head(Realm(subject))` in the containment sense — which
//! shard OWNS the subject) flips through the FULL chain BOTH WAYS: System 7 → Galaxy → System 8 → Galaxy →
//! System 7. The RETURN legs (8→Galaxy→7) are the reverse-cross proof; a one-way assertion would be a FAIL.
//!
//! SCOPE — read before the headline reads bigger than it is: this proves the containment DECISION routes
//! both ways; it is NOT one durable PLAYER dot surviving a continuous journey. The subject is a TRANSIENT and
//! each leg is a FRESH one (the two notes below explain why), so the `[7,Galaxy,8,Galaxy,7]` vector is an
//! AGGREGATE of four INDEPENDENT one-hop re-homes, not one entity's four-hop survival. A durable dot CANNOT
//! complete this round-trip TODAY (2nd hop dies `Cutting`→`CutTimeout`; the gateway session-route migration
//! is owed, ledgered to D-44) — its ONE-hop re-home is proven by `crossing_e2e`.
//!
//! SUBJECT = a TRANSIENT (Debris, HR2 second class). A transient re-homes via the batched `TransientGo`
//! path with NO client cut-marker, so it self-drives across shards on the SAME containment detector + saga
//! machinery a durable dot uses — and its ownership is the `owned_transients` held-set (a transient has no
//! directory `OwnerRecord` by design, HR2). A DURABLE dot's directory Entity head additionally needs the
//! gateway to MIGRATE the client session-route to each successive source shard (a multi-hop session-
//! following concern orthogonal to the containment decision under test); that durable multi-hop is proven
//! ONE hop by `crossing_e2e` and ledgered for the N-shard process tier (D-44). This gate isolates the
//! CONTAINMENT round-trip — the re-home DECISION routing a sibling crossing through the parent, both ways.
//!
//! WHY A FRESH SUBJECT PER LEG: the batched transient go-token is idempotency-keyed on
//! `crossing_transfer_id(entity, src_realm_fence, 0)` (`saga_runtime::handle_transient_crossing_request`).
//! At this P3 tier every realm rests at `Fence(1)` (a static-fence artifact of the harness — production
//! fences ADVANCE per re-home), so re-homing the SAME entity BACK to a shard it already visited re-mints a
//! COLLIDING id → the dest journals it `AlreadyApplied` and drops the re-visit. So each leg uses a FRESH
//! Debris seeded on its CURRENT owner: every leg is still a REAL, autonomous, saga-driven ownership flip
//! through the correct container, and the OBSERVED holder sequence is the full both-ways chain. (One entity
//! surviving all four hops is a same-subject batch-idempotency concern, orthogonal to the CONTAINMENT
//! routing under test — a durable dot, whose entity fence advances per commit, has no such collision.)
//!
//! ★ CORRECTED (2026-12-16, the step 1 plan's §3.56; D-PHYS-1 (jjj)): the premise "production fences ADVANCE per
//! re-home" does not hold for a loose thing. A realm's fence changes only at a new grant of its lease, so in a cluster
//! too every hand-over of one thing within its realms' leases takes one batch id. The cells R1 and R2 at the end of
//! this file drive ONE thing through the legs, and on today's code they FAIL by the defect's second and third forms.
//!
//! ★ ADDED (2026-12-16, ruling PH46; the step 1 plan's §3.58): the cure is built. The request carries the thing's
//! stay, and the orchestrator mints each hand-over's id from it (`transient_batch_id`). A hand-over that moves no
//! thing ships its batch with no item and ends the stay (rules E-1, E-2 and E-3). R1, R2 and C-6c PASS. C-6c keeps
//! its fresh subject for each leg as written; R1 and R2 drive one thing.
//!
//! TIER: HARNESS (in-process `Topology`), per the vetted plan — the IDENTICAL detector + saga + directory
//! the process bins run. Each leg's position is SCRIPTED (the physical walk-across-SOI is the D-15/D-30
//! visual owed line); each leg's re-home is a REAL saga-driven batched handoff.

use vd_core::entity_kind::EntityKind;
use vd_core::glam::DVec3;
use vd_core::pose::{FrameRef, RealmId};
use vd_core::{EntityId, NodeId};
use vd_harness::fabric::FaultFabric;
use vd_harness::topology::{InspectReport, Topology};
use vd_tests::{
    DEST, GALAXY, GALAXY_SEED, SHARD, dest_stub_config, galaxy_stub_config, p3_galaxy_cluster,
    plant_seed_neighbourhood, realm_fence, seed_held_transient_on, set_transient_offset_on,
    shard_stats, stub_config, transient_holder,
};

/// The universe seed the whole cluster shares.
///
/// This gate deliberately rides the HAND-PLACED WALK FIXTURE forest — the topology small enough that a
/// person can walk across every boundary in it. `worldgen::realm_regions_for` returns that forest for
/// ANY seed: it takes the seed only to keep the frozen `f(seed)` signature and then discards it (see
/// `worldgen::walk`), because nothing in the walk forest is drawn from a seed stream. That is exactly
/// why the home-seed flip every world-deriving process now defaults to cannot reach this file, and why
/// pinning a seed here still says something rather than nothing.
const UNIVERSE_SEED: u64 = 0;
/// The three shards, in the order the holder-search checks them.
const SHARDS: [NodeId; 3] = [SHARD, GALAXY, DEST];

/// The walk galaxy's OWN extent in metres, read straight off the forest the shards are planted with
/// (`worldgen::realm_regions_for` → the Galaxy region's `finite_extent`).
///
/// WHY IT IS READ AND NOT WRITTEN DOWN. The comments below used to describe this realm as "the r=1000
/// between-space", a radius the walk forest has never produced: `worldgen::walk` sizes the galaxy to
/// contain System B's far face and nothing else. A quoted extent cannot notice the forest changing
/// shape — this one is the forest's own answer, recomputed on the run that reads it.
fn walk_galaxy_extent_m() -> f64 {
    vd_physics::worldgen::realm_regions_for(UNIVERSE_SEED)
        .iter()
        .find(|r| r.realm == galaxy_stub_config().realm)
        .expect("the walk forest rosters the Galaxy the middle shard hosts")
        .shape
        .finite_extent()
}

/// One round-trip WAYPOINT along +X: the shard the subject STARTS on (its current owner), the position it
/// is driven to, and the shard the ownership must flip TO once this leg's re-home commits. Outbound
/// 7→Galaxy→8, return 8→Galaxy→7. The `home` is a position inside the owner's OWN region (so the fresh
/// transient is genuinely owned there before it is moved to `offset`, proving a REAL re-home, not a spawn).
struct Leg {
    home: f64,
    offset: f64,
    owner: NodeId,
    expect_holder: NodeId,
    label: &'static str,
}

/// The waypoint out in the gap between the two systems — far enough that a subject standing there has
/// genuinely LEFT the system it came from, read off the same forest the detector reads.
///
/// ★ THIS USED TO BE THE LITERAL 50. It was outside the release edge only while every band in the
/// universe was the same three metres wide. Once bands are sized from the bodies they wrap, a
/// forty-metre system's release edge sits at fifty-three metres and a subject at fifty had never left,
/// so the holder never flipped and the chain stalled on its first leg. Both systems in the walk forest
/// have the same extent, so one value serves every leg.
fn walk_gap_offset_m() -> f64 {
    let r = vd_physics::worldgen::realm_regions_for(UNIVERSE_SEED)
        .iter()
        .find(|r| r.realm == stub_config().realm)
        .copied()
        .expect("the walk forest rosters the system the first shard hosts");
    // One whole band past the release edge, so the waypoint stays unambiguously outside rather than
    // outside by a margin that shrinks whenever the band changes.
    r.shape.finite_extent() + r.band.outset() + (r.band.inset() + r.band.outset())
}

fn report(reports: &[(NodeId, InspectReport)], id: NodeId) -> &InspectReport {
    &reports
        .iter()
        .find(|(n, _)| *n == id)
        .expect("node present")
        .1
}

fn step_until(topo: &mut Topology, max: u64, mut cond: impl FnMut(&mut Topology) -> bool) -> bool {
    for _ in 0..max {
        topo.step();
        if cond(topo) {
            return true;
        }
    }
    false
}

/// The frame a subject at rest carries on shard `node` (its realm's `SystemSpace` frame). Under
/// `IdentityFrames` (P3) the frame is a render no-op, so positions are frame-invariant — but the transient's
/// pose still carries the owning realm's frame for correctness.
/// ★ EACH SHARD'S OWN FRAME, TAKEN FROM ITS OWN CONFIG (slice S9).
///
/// This used to build `SystemSpace { system_seed }` for every node from a hand-written seed table,
/// which was right while every realm in the fixture was a star system wearing a system frame. The
/// galaxy is a GALAXY now — its frame is `GalaxySpace`, and it counts in two-metre steps rather than
/// millimetres. Handing it a system frame seeded with its own number produced a frame no shard in the
/// cluster answers for, and the transient seeded in it was never inside anything.
///
/// Reading it off the shard's own config is also what stops the table drifting again: there is one
/// place a shard's frame is stated, and this is not a second one.
fn frame_of(node: NodeId) -> FrameRef {
    match node {
        n if n == SHARD => stub_config().frame,
        n if n == GALAXY => galaxy_stub_config().frame,
        n if n == DEST => dest_stub_config().frame,
        _ => FrameRef::UniverseSpace,
    }
}

/// Drive ONE round-trip leg with a FRESH transient `subject` (see the module note on the batch-id
/// collision). SEED it on the owner INSIDE the owner's own region (`home` — genuinely owned there, not a
/// spawn-at-destination), confirm the owner holds it, then MOVE it to the waypoint (`offset`) and drive the
/// REAL seed-forest re-home + batched-handoff saga to the ownership flip to `expect_holder`. HOLD the
/// waypoint each tick (the manual write lands before `evaluate_realm_boundaries`). Bounded + deterministic.
fn drive_leg(topo: &mut Topology, subject: EntityId, leg: &Leg, clear_after: bool) {
    // 1) Seed the fresh transient at `home` (inside the owner's own realm region) with the owner's realm
    //    fence — it is genuinely OWNED by `owner` (container == owner's realm ⇒ no re-home yet).
    let owner_realm = realm_of(leg.owner);
    let anchor = realm_fence(topo, owner_realm);
    seed_held_transient_on(
        topo,
        leg.owner,
        frame_of(leg.owner),
        subject,
        anchor,
        DVec3::new(leg.home, 0.0, 0.0),
    );
    let owned_at_home = step_until(topo, 20, |t| {
        transient_holder(&t.inspect_all(), &SHARDS, subject) == Some(leg.owner)
    });
    assert!(
        owned_at_home,
        "LEG {}: the fresh transient is genuinely OWNED by {:?} at home x={} before the re-home",
        leg.label, leg.owner, leg.home,
    );

    // 2) MOVE it to the waypoint → the seed-forest detector re-homes it. The leg completes when the NEW
    //    holder holds it AND the handoff saga has tombstoned (`live_sagas == 0`) — a STABLE `Held` state.
    let off = DVec3::new(leg.offset, 0.0, 0.0);
    let flipped = step_until(topo, 200, |t| {
        set_transient_offset_on(t, leg.owner, subject, off);
        set_transient_offset_on(t, leg.expect_holder, subject, off);
        transient_holder(&t.inspect_all(), &SHARDS, subject) == Some(leg.expect_holder)
            && vd_tests::live_sagas(t) == 0
    });
    assert!(
        flipped,
        "LEG {}: the authoritative holder must flip to {:?} (the transient re-homes {:?}→{:?} at x={}) — got {:?}",
        leg.label,
        leg.expect_holder,
        leg.owner,
        leg.expect_holder,
        leg.offset,
        transient_holder(&topo.inspect_all(), &SHARDS, subject),
    );

    // 3) Clean up this leg's transient (each leg is a fresh subject) so the final single-holder assert reads
    //    only the last leg's landed subject. The LAST leg keeps its subject (the final home-state proof).
    if clear_after {
        clear_transient(topo, subject);
    }
}

/// The realm a shard hosts (its `SystemSpace` realm id).
fn realm_of(node: NodeId) -> RealmId {
    match node {
        n if n == SHARD => stub_config().realm,
        n if n == GALAXY => galaxy_stub_config().realm,
        n if n == DEST => dest_stub_config().realm,
        _ => RealmId::System(0),
    }
}

/// Remove `subject` from every shard's transient set (each leg uses a fresh subject; drop the prior leg's
/// so the final holder assert is unambiguous).
fn clear_transient(topo: &mut Topology, subject: EntityId) {
    for n in SHARDS {
        vd_tests::remove_transient_on(topo, n, subject);
    }
}

/// THE ROUND-TRIP: a transient driven origin → x=50 → x=100 → x=50 → origin re-homes through the FULL
/// containment chain, and the authoritative holder flips System 7 → Galaxy → System 8 → Galaxy → System 7.
/// The RETURN legs (8→Galaxy→7) prove the reverse-cross — a one-way assertion would be a FAIL.
#[test]
fn three_shard_round_trip_flips_the_holder_through_the_full_chain_both_ways() {
    let fabric = FaultFabric::new(0xC6C_909, 2);
    let mut topo = p3_galaxy_cluster(&fabric, 8);
    let ready = step_until(&mut topo, 40, |t| {
        let r = t.inspect_all();
        let holds = |node: NodeId, realm| {
            report(&r, node)
                .held_realms
                .iter()
                .any(|(rl, _)| *rl == realm)
        };
        holds(SHARD, stub_config().realm)
            && holds(GALAXY, galaxy_stub_config().realm)
            && holds(DEST, dest_stub_config().realm)
    });
    assert!(
        ready,
        "all three shards must grant their realms (System 7 + Galaxy + System 8) before the round-trip",
    );

    // Plant the SEED-DERIVED containment neighbourhood on EACH shard (the exact geometry production
    // `shard.rs` boots): System 7 → {Universe, Galaxy, System 7, Planet 7}; the Galaxy → {Universe, Galaxy,
    // System 7, System 8} (it OWNS the two systems as children — the sibling-routing shard); System 8 →
    // {Universe, Galaxy, System 8}. NO shard sees a sibling — the crossing routes through the Galaxy parent.
    plant_seed_neighbourhood(&mut topo, SHARD, UNIVERSE_SEED, stub_config().realm);
    plant_seed_neighbourhood(&mut topo, GALAXY, UNIVERSE_SEED, galaxy_stub_config().realm);
    plant_seed_neighbourhood(&mut topo, DEST, UNIVERSE_SEED, dest_stub_config().realm);

    // The Galaxy realm IS the seed forest's between-space (`System(1)`), and the Galaxy shard OWNS it (so
    // `head(Realm(Galaxy))` resolves and authority can REST in the between-space).
    assert_eq!(
        galaxy_stub_config().realm,
        RealmId::Galaxy(GALAXY_SEED),
        "the Galaxy realm is the seed forest's between-space",
    );

    // THE FULL BOTH-WAYS CHAIN. Each leg seeds a FRESH transient on its owner (inside the owner's own
    // region — `home`), then moves it to the waypoint (`offset`) so the REAL seed-forest detector +
    // batched-handoff saga flip its ownership. Outbound: 7 → Galaxy → 8. Return: 8 → Galaxy → 7 (the
    // reverse-cross). `home` is a point clearly inside the owner's own region: each system owns the shell
    // the walk forest gives it, centred on its own origin (home = 0, the system's own centre); the Galaxy
    // owns the between-space the two systems sit in, and IT is centred on the galactic origin — 50 is a
    // point out in the gap, not where the galaxy is. The waypoints 0/50/100 are `worldgen::walk`'s own,
    // blessed by its doc; the extent they have to fall inside is asserted below rather than quoted.
    let legs = [
        Leg {
            home: 0.0,
            offset: walk_gap_offset_m(),
            owner: SHARD,
            expect_holder: GALAXY,
            label: "7→Galaxy (escape SOI)",
        },
        Leg {
            home: walk_gap_offset_m(),
            offset: 100.0,
            owner: GALAXY,
            expect_holder: DEST,
            label: "Galaxy→8 (enter sibling)",
        },
        Leg {
            home: 100.0,
            offset: walk_gap_offset_m(),
            owner: DEST,
            expect_holder: GALAXY,
            label: "8→Galaxy (return, reverse-cross)",
        },
        Leg {
            home: walk_gap_offset_m(),
            offset: 0.0,
            owner: GALAXY,
            expect_holder: SHARD,
            label: "Galaxy→7 (home, reverse-cross)",
        },
    ];

    // ANTI-DRIFT, and the reason the prose above states no radius: every waypoint has to lie inside the
    // walk galaxy, or the "gap" leg is happening in a realm no shard here hosts and the chain proves
    // nothing. The extent is read off the SAME forest the three shards were planted with, so a change to
    // the walk geometry shows up here as a failure instead of as a comment that quietly stops being true.
    let galaxy_extent_m = walk_galaxy_extent_m();
    assert!(
        legs.iter()
            .all(|l| l.home.abs() < galaxy_extent_m && l.offset.abs() < galaxy_extent_m),
        "every round-trip waypoint must lie inside the walk galaxy's own extent ({galaxy_extent_m} \
         m) — the between-space legs are only meaningful while the Galaxy still contains them: {:?}",
        legs.iter().map(|l| (l.home, l.offset)).collect::<Vec<_>>(),
    );

    let mut observed = vec![SHARD]; // the origin: System 7 owns the subject at the start of leg 1
    let mut final_subject = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 0, 0);
    for (i, leg) in legs.iter().enumerate() {
        // A distinct fresh Debris per leg (avoids the static-fence batch-id collision — see the module note).
        let subject = EntityId::pack(EntityKind::Debris, leg.owner.0 as u32, (i + 1) as u64, 0);
        let is_last = i + 1 == legs.len();
        drive_leg(&mut topo, subject, leg, !is_last);
        observed.push(leg.expect_holder);
        if is_last {
            final_subject = subject; // the last leg's landed subject (NOT cleared) for the final assert
        }
    }

    // THE HEADLINE: the holder flipped through the full chain BOTH ways. This vector is the reverse-cross
    // proof — it shows the RETURN legs (8→Galaxy→7), not just the outbound. Each transition is a REAL,
    // autonomous, saga-driven ownership flip through the CORRECT container (the sibling crossing routing
    // THROUGH the Galaxy parent, both directions).
    assert_eq!(
        observed,
        vec![SHARD, GALAXY, DEST, GALAXY, SHARD],
        "the containment DECISION flipped the holder System 7 → Galaxy → System 8 → Galaxy → System 7 \
         (both ways) — four INDEPENDENT transient re-homes aggregated, NOT one durable dot's journey",
    );

    // FINAL STATE: the last leg's subject landed home (System 7 holds it), exactly one shard holds it, and
    // the single-transient-holder oracle holds (no {a,b}-both-held window).
    let final_reports = topo.inspect_all();
    assert_eq!(
        transient_holder(&final_reports, &SHARDS, final_subject),
        Some(SHARD),
        "the final leg's transient is HOME — System 7 holds it (Galaxy→7, the reverse-cross)",
    );
    let holders: Vec<NodeId> = SHARDS
        .into_iter()
        .filter(|n| {
            report(&final_reports, *n)
                .owned_transients
                .iter()
                .any(|(e, _)| *e == final_subject)
        })
        .collect();
    assert_eq!(
        holders,
        vec![SHARD],
        "exactly ONE shard (System 7) holds the final leg's transient after the round-trip",
    );
    vd_harness::oracle::verify_transient_authority_held(&final_reports)
        .expect("TRANSIENT-AUTHORITY-HELD holds after the round-trip settles");
    let _ = fabric; // keep the fabric alive for the whole run (the transports hold clones)
}

// ★ (jjj)'s RED CELLS (the step 1 plan's §3.56; ruling PH45; the track's decisions under PH30; written before their
// first run). ONE loose thing goes through every leg, so each hand-over after the first meets the journal rows of the
// earlier ones. Today the orchestrator mints one batch id for every hand-over of one thing from realms at one fence,
// and a step that a shard's journal holds does nothing (its acknowledgement still moves the saga on). PREDICTED on
// today's code: R1 FAILED at its third hand-over (form 2: System 7 keeps the thing, and the galaxy never holds it
// again); R2 FAILED at its third hand-over (form 3: no shard holds the thing after System 8 releases it). Each tick
// reads every shard's held things, and each cell asserts at most one holder at each tick.

/// One leg of ONE thing: the waypoint, and the shard that must hold the thing alone when the leg ends.
#[derive(Clone, Copy)]
struct OneLeg {
    offset: f64,
    expect_holder: NodeId,
    label: &'static str,
}

/// What the legs of one thing read.
struct OneThingReading {
    /// Each leg's label and whether its holder flipped, in order, up to the first leg that did not.
    legs: Vec<(&'static str, bool)>,
    /// The ticks that the legs read.
    ticks_read: u64,
    /// Each tick (counted from the first leg) with more than one holder, and its holders.
    doubled: Vec<(u64, Vec<NodeId>)>,
    /// The holders after the last leg that ran.
    end_holders: Vec<NodeId>,
    /// ★ ADDED after the first run (§3.57): each shard's journal hits at the end of each leg that ran, in `SHARDS`'s
    /// order: (release no-ops, adopts redelivered, promote no-ops).
    leg_hits: Vec<[(u64, u64, u64); 3]>,
}

/// Each shard's journal hits now, in `SHARDS`'s order.
fn journal_hits(topo: &mut Topology) -> [(u64, u64, u64); 3] {
    SHARDS.map(|n| {
        let s = shard_stats(topo, n);
        (
            s.transient_release_noop,
            s.transients_adopt_redelivered,
            s.transient_drop_noop,
        )
    })
}

/// Every shard of the rig that holds `subject` (its held things only: `Arriving` and `Departing` are not held).
fn holders_of(reports: &[(NodeId, InspectReport)], subject: EntityId) -> Vec<NodeId> {
    SHARDS
        .into_iter()
        .filter(|n| {
            report(reports, *n)
                .owned_transients
                .iter()
                .any(|(e, _)| *e == subject)
        })
        .collect()
}

/// Seed ONE thing at System 7's centre and drive it through `legs`. Each tick writes the leg's waypoint into every
/// copy of the thing (C-6c's scripted position), steps the rig once and reads every shard's holders. A leg ends when
/// its holder holds the thing alone and no saga is live, or after 200 ticks; the drive stops at the first leg that
/// does not end.
fn drive_one_thing(topo: &mut Topology, subject: EntityId, legs: &[OneLeg]) -> OneThingReading {
    let anchor = realm_fence(topo, realm_of(SHARD));
    seed_held_transient_on(topo, SHARD, frame_of(SHARD), subject, anchor, DVec3::ZERO);
    let owned_at_home = step_until(topo, 20, |t| {
        holders_of(&t.inspect_all(), subject) == vec![SHARD]
    });
    assert!(
        owned_at_home,
        "System 7 holds the seeded thing at its centre before the first leg"
    );
    let mut reading = OneThingReading {
        legs: Vec::new(),
        ticks_read: 0,
        doubled: Vec::new(),
        end_holders: Vec::new(),
        leg_hits: Vec::new(),
    };
    drive_legs(topo, subject, legs, &mut reading);
    reading
}

/// Drive the thing `subject`, which a shard of the rig holds, through `legs` (★ split out of [`drive_one_thing`] for
/// slice 2's census, which drives the same thing again after a rest). It adds to `reading`.
fn drive_legs(
    topo: &mut Topology,
    subject: EntityId,
    legs: &[OneLeg],
    reading: &mut OneThingReading,
) {
    for leg in legs {
        let off = DVec3::new(leg.offset, 0.0, 0.0);
        let mut ended = false;
        for _ in 0..200 {
            for n in SHARDS {
                set_transient_offset_on(topo, n, subject, off);
            }
            topo.step();
            reading.ticks_read += 1;
            let holders = holders_of(&topo.inspect_all(), subject);
            if holders.len() > 1 {
                reading.doubled.push((reading.ticks_read, holders.clone()));
            }
            if holders == vec![leg.expect_holder] && vd_tests::live_sagas(topo) == 0 {
                ended = true;
                break;
            }
        }
        reading.legs.push((leg.label, ended));
        reading.leg_hits.push(journal_hits(topo));
        if !ended {
            break;
        }
    }
    reading.end_holders = holders_of(&topo.inspect_all(), subject);
}

/// Boot C-6c's rig (System 7, the galaxy, System 8) and plant each shard's neighbourhood, as the round trip does.
fn boot_round_trip_rig(fabric: &FaultFabric) -> Topology {
    let mut topo = p3_galaxy_cluster(fabric, 8);
    ready_round_trip_rig(&mut topo);
    topo
}

/// Step C-6c's rig until each shard holds its realm, then plant each shard's neighbourhood (★ split out of
/// [`boot_round_trip_rig`] for slice 2's census, which builds the rig with the orchestrator's store kept).
fn ready_round_trip_rig(topo: &mut Topology) {
    let ready = step_until(topo, 40, |t| {
        let r = t.inspect_all();
        let holds = |node: NodeId, realm| {
            report(&r, node)
                .held_realms
                .iter()
                .any(|(rl, _)| *rl == realm)
        };
        holds(SHARD, stub_config().realm)
            && holds(GALAXY, galaxy_stub_config().realm)
            && holds(DEST, dest_stub_config().realm)
    });
    assert!(ready, "all three shards grant their realms before the legs");
    plant_seed_neighbourhood(topo, SHARD, UNIVERSE_SEED, stub_config().realm);
    plant_seed_neighbourhood(topo, GALAXY, UNIVERSE_SEED, galaxy_stub_config().realm);
    plant_seed_neighbourhood(topo, DEST, UNIVERSE_SEED, dest_stub_config().realm);
}

/// Print a cell's reading, its realms' fences and each shard's journal hits, then assert every leg and one holder at
/// each tick.
fn report_and_assert(topo: &mut Topology, cell: &str, reading: &OneThingReading, legs: &[OneLeg]) {
    for n in SHARDS {
        let fence = realm_fence(topo, realm_of(n));
        let stats = shard_stats(topo, n);
        println!(
            "{cell} reading: {:?} holds {:?} at {:?}; release no-ops {}, adopts redelivered {}, promote no-ops {}",
            n,
            realm_of(n),
            fence,
            stats.transient_release_noop,
            stats.transients_adopt_redelivered,
            stats.transient_drop_noop,
        );
    }
    for ((label, ended), hits) in reading.legs.iter().zip(&reading.leg_hits) {
        println!(
            "{cell} leg {label}: {}; the hits after it (release no-ops, adopts redelivered, promote no-ops) by \
             System 7, the galaxy, System 8: {hits:?}",
            if *ended { "PASS" } else { "FAILED" }
        );
    }
    for n in SHARDS {
        let s = shard_stats(topo, n);
        println!(
            "{cell} grants at {n:?}: requested {}, applied {}, another stay's {}, no-ops {}, no lease {}, at rest {}, \
             no entity {}; batches with no thing {}, kept {}",
            s.transient_crossings_requested,
            s.transient_grants_applied,
            s.transient_grant_other_stay,
            s.transient_grant_noop,
            s.transient_grant_no_lease,
            s.transient_grant_at_rest,
            s.transient_grant_no_entity,
            s.transient_batches_with_no_thing,
            s.transient_batches_kept,
        );
    }
    let (granted, unresolved) = vd_tests::transient_grants_on_orchestrator(topo);
    println!(
        "{cell} the orchestrator: grants sent {granted}, requests with no destination head {unresolved}"
    );
    println!(
        "{cell} live sagas at the end: {:?}",
        vd_tests::live_saga_views(topo)
    );
    println!(
        "{cell} holders after the last leg: {:?}; ticks read {}; ticks with two holders {} (the first {:?})",
        reading.end_holders,
        reading.ticks_read,
        reading.doubled.len(),
        reading.doubled.first(),
    );
    let ran: Vec<&str> = reading.legs.iter().map(|(l, _)| *l).collect();
    let all: Vec<&str> = legs.iter().map(|l| l.label).collect();
    assert_eq!(
        reading.legs.iter().filter(|(_, e)| *e).count(),
        legs.len(),
        "{cell}: every leg's holder flips (legs run {ran:?} of {all:?}); the holders after the last leg run are \
         {:?}",
        reading.end_holders,
    );
    assert!(
        reading.doubled.is_empty(),
        "{cell}: at most one holder at each tick; {} ticks had two (the first {:?})",
        reading.doubled.len(),
        reading.doubled.first(),
    );
}

/// R1, OUT, BACK AND OUT (§3.56): ONE thing System 7 → galaxy → System 7 → galaxy.
#[test]
fn r1_one_thing_out_back_and_out_keeps_one_holder_at_each_leg() {
    let fabric = FaultFabric::new(0x0006_A115, 2);
    let mut topo = boot_round_trip_rig(&fabric);
    let gap = walk_gap_offset_m();
    let legs = [
        OneLeg {
            offset: gap,
            expect_holder: GALAXY,
            label: "1 System 7 → galaxy",
        },
        OneLeg {
            offset: 0.0,
            expect_holder: SHARD,
            label: "2 galaxy → System 7",
        },
        OneLeg {
            offset: gap,
            expect_holder: GALAXY,
            label: "3 System 7 → galaxy again",
        },
    ];
    let subject = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 0x0A11, 0);
    let reading = drive_one_thing(&mut topo, subject, &legs);
    report_and_assert(&mut topo, "[R1]", &reading, &legs);
    let _ = fabric;
}

/// R2, THE CHAIN (§3.56): ONE thing System 7 → galaxy → System 8 → galaxy → System 7.
#[test]
fn r2_one_thing_through_the_chain_keeps_one_holder_at_each_leg() {
    let fabric = FaultFabric::new(0x0006_A116, 2);
    let mut topo = boot_round_trip_rig(&fabric);
    let gap = walk_gap_offset_m();
    let legs = [
        OneLeg {
            offset: gap,
            expect_holder: GALAXY,
            label: "1 System 7 → galaxy",
        },
        OneLeg {
            offset: 100.0,
            expect_holder: DEST,
            label: "2 galaxy → System 8",
        },
        OneLeg {
            offset: gap,
            expect_holder: GALAXY,
            label: "3 System 8 → galaxy",
        },
        OneLeg {
            offset: 0.0,
            expect_holder: SHARD,
            label: "4 galaxy → System 7",
        },
    ];
    let subject = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 0x0A12, 0);
    let reading = drive_one_thing(&mut topo, subject, &legs);
    report_and_assert(&mut topo, "[R2]", &reading, &legs);
    let _ = fabric;
}

// ── ★ G-COUNT, THE CENSUS (slice 2; the step 1 plan's §3.59 item 2) ────────────────────────────────────────────────
//
// ONE crate goes out of System 7 into the galaxy and back, N and then 2N times, by the real path; after each set it
// rests in System 7. The cell reads the exact size of each set that a hand-over leaves behind (the census), and the
// hand-over counters and the store's records across ticks at rest. It asserts the cure's result: at rest, nothing of
// an ended hand-over is kept, and nothing moves. Prediction for the code before slice 2 (written before its run): the
// journals hold 3 rows a round trip at System 7 and 3 at the galaxy (6N and then 12N), the orchestrator holds 2N and
// then 4N go-tokens with as many store records, and every other set is empty; at rest nothing moves. So the cell
// FAILS on the rows and the tokens.

/// The ticks of each rest: past the row's life W (the design's 256 ticks) with a margin. ★ The build reads W from the
/// transfer tuning.
const CENSUS_REST_TICKS: u64 = 300;
/// The ticks at rest across which the cell reads the hand-over counters and the store's records.
const CENSUS_QUIET_TICKS: u64 = 50;
/// The round trips of the first set (N); the second set adds N more.
const CENSUS_ROUND_TRIPS: usize = 2;

/// Hold `subject` at `offset` for `ticks` ticks (its scripted place, as each leg holds it): a crate at rest.
fn rest_at(topo: &mut Topology, subject: EntityId, offset: f64, ticks: u64) {
    let off = DVec3::new(offset, 0.0, 0.0);
    for _ in 0..ticks {
        for n in SHARDS {
            set_transient_offset_on(topo, n, subject, off);
        }
        topo.step();
    }
}

/// ★ G-COUNT on a loose thing (slice 2's census; §3.59 items 2 and 4).
#[test]
fn g_count_a_crate_at_rest_after_round_trips_leaves_no_row_token_or_record() {
    let fabric = FaultFabric::new(0x0006_C0C1, 2);
    let (mut topo, store) = vd_tests::p3_galaxy_cluster_durable_orch(&fabric, 8);
    ready_round_trip_rig(&mut topo);
    let gap = walk_gap_offset_m();
    let round_trip = [
        OneLeg {
            offset: gap,
            expect_holder: GALAXY,
            label: "out: System 7 → galaxy",
        },
        OneLeg {
            offset: 0.0,
            expect_holder: SHARD,
            label: "back: galaxy → System 7",
        },
    ];
    let set: Vec<OneLeg> = round_trip
        .iter()
        .copied()
        .cycle()
        .take(2 * CENSUS_ROUND_TRIPS)
        .collect();
    let subject = EntityId::pack(EntityKind::Debris, SHARD.0 as u32, 0x0C01, 0);

    let mut reading = drive_one_thing(&mut topo, subject, &set);
    rest_at(&mut topo, subject, 0.0, CENSUS_REST_TICKS);
    let after_n = vd_tests::hand_over_census(&mut topo, &SHARDS, &store);
    drive_legs(&mut topo, subject, &set, &mut reading);
    rest_at(&mut topo, subject, 0.0, CENSUS_REST_TICKS);
    let after_2n = vd_tests::hand_over_census(&mut topo, &SHARDS, &store);
    let counters_before = vd_tests::hand_over_counters(&mut topo, &SHARDS);
    let records_before = vd_node::saga_runtime::hand_over_records(&store);
    rest_at(&mut topo, subject, 0.0, CENSUS_QUIET_TICKS);
    let counters_after = vd_tests::hand_over_counters(&mut topo, &SHARDS);
    let records_after = vd_node::saga_runtime::hand_over_records(&store);

    println!("[G-COUNT] legs: {:?}", reading.legs);
    println!("[G-COUNT] the census after {CENSUS_ROUND_TRIPS} round trips and a rest: {after_n:?}");
    println!(
        "[G-COUNT] the census after {} round trips and a rest: {after_2n:?}",
        2 * CENSUS_ROUND_TRIPS
    );
    println!(
        "[G-COUNT] across {CENSUS_QUIET_TICKS} ticks at rest: the counters {} ({counters_before:?} → \
         {counters_after:?}); the store's saga and token records {records_before:?} → {records_after:?}",
        if counters_before == counters_after {
            "did not move"
        } else {
            "MOVED"
        },
    );
    assert_eq!(
        reading.legs.iter().filter(|(_, ended)| *ended).count(),
        4 * CENSUS_ROUND_TRIPS,
        "every leg's holder flips: {:?}",
        reading.legs
    );
    let nought = vd_tests::HandOverCensus {
        rows: vec![0; 3],
        kept: vec![0; 3],
        waiting: vec![0; 3],
        arriving: vec![0; 3],
        departing: vec![0; 3],
        pending_crossings: vec![0; 3],
        ..vd_tests::HandOverCensus::default()
    };
    assert_eq!(
        (after_n, after_2n),
        (nought.clone(), nought),
        "at rest, no shard keeps a row or a copy of an ended hand-over, and the orchestrator keeps no saga, token or \
         store record of one"
    );
    assert_eq!(
        (counters_after, records_after),
        (counters_before, records_before),
        "at rest, no hand-over counter moves and the store's records do not change"
    );
    let _ = fabric;
}
