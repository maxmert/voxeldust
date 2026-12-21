//! ★ F7-7, (dd) AND (uuuuu) (ruling PH72; the step 1 plan's §3.102): A HAND-OVER THAT WAITS FOR THE OWNER OF ITS THING'S
//! REALM WANTS THAT REALM ALIVE FOR AS LONG AS IT WAITS, AND A MISSING RECORD READS AS NO OWNER. Two gates (§3.102 item
//! 4): G-NO-OWNER through the deadline scan, and G-WANT-WAITS through the saga runtime's wanted realms. Each prediction
//! was written before its run, and each gate drives the API of `5db556c5` with F7-7's scaffold (the wanted realms as
//! the arrival set alone), so it runs on the build before the cure and after it.
//!
//! The hand-over is stored at tick 0 with the default budgets (the re-drive at 8 ticks, the abort at 24) and the default
//! liveness (one notice latches a death); the directory renews no lease, so D-3's reassign horizon is 0.

use super::*;

/// The re-home's first target.
const TARGET: NodeId = NodeId(6);

/// The live owner of the realm of the flushed place (node 9: [`scan_at`] reads its flows).
const OWNER: NodeId = NodeId(9);

/// A place at rest in `realm`'s own frame (a star system's).
fn place_in(system_seed: u64) -> StampedPose {
    StampedPose::at_rest(
        FrameRef::SystemSpace { system_seed },
        DVec3::new(1.0, 2.0, 3.0),
        UniverseTick(5),
    )
}

/// The state of the test's hand-over, if it is open.
fn state_of(runtime: &SagaRuntimeRes) -> Option<SagaState> {
    runtime.sagas.get(&XFER).map(|live| live.state)
}

// ── ★ G-NO-OWNER (§3.102 item 4, gate 1) ────────────────────────────────────────────────────────────────────────────

/// A player's hand-over re-homed to [`TARGET`] at fence 3 (`Promoting { new_fence: 3, rehome_target: Some(TARGET) }`),
/// its flushed place in [`FROM_REALM`], whose head names the live [`OWNER`], and its first destination [`DEST`] latched
/// dead at tick 1. `record` is the holder of the thing's record at fence 3 (`None`: the record is gone); `session` states
/// the head of the player's session; `target_dead` latches [`TARGET`] dead at tick 1 too.
fn re_homed(
    record: Option<NodeId>,
    session: bool,
    target_dead: bool,
) -> (SagaRuntimeRes, DirectoryCore) {
    let state = SagaState::Promoting {
        new_fence: Fence(3),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: Some(TARGET),
    };
    let (mut runtime, mut dir) =
        one_hand_over(state, record.map(|node| (node, Fence(3), false)), session);
    stash_flush(&mut runtime, XFER, flushed_pose(), Vec::new());
    let _ = dir.grant(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(OWNER),
        Fence(1),
        UniverseTick(0),
    );
    runtime.liveness.record_unreachable(DEST, UniverseTick(1));
    if target_dead {
        runtime.liveness.record_unreachable(TARGET, UniverseTick(1));
    }
    (runtime, dir)
}

/// The two scans of the gate: the first at tick 8 anchors the budget of a death, the second at tick 40 (32 ticks
/// later) is past the budget and the horizon. Returns the hand-over's state after them, the thing's record (holder and
/// fence) and the count of the sessions ended.
fn two_scans(
    runtime: &mut SagaRuntimeRes,
    dir: &mut DirectoryCore,
) -> (Option<SagaState>, Option<(AuthorityRef, Fence)>, u64) {
    let _ = scan_at(runtime, dir, 8);
    let _ = scan_at(runtime, dir, 40);
    (
        state_of(runtime),
        dir.head(subject())
            .map(|record| (record.authority, record.fence)),
        runtime.sessions_ended(),
    )
}

/// ★ G-NO-OWNER (a) (F7-7; §3.102 item 4, gate 1): THE THING'S RECORD GONE, THE SESSION'S HEAD PRESENT. Required: the
/// hand-over stays open in `Promoting { new_fence: 3, rehome_target: Some(TARGET) }`, and the record stays gone (no
/// commit). PREDICTED on `5db556c5`: FAILS (the scan reads the dead first destination as the holder, the deadline gives
/// `ReHomeTo { OWNER }`, the commit loses, and the hand-over ends `Aborted { CasLost }`).
///
/// **Example.** A player's hand-over into the galaxy was re-homed, and the player's record is gone. The orchestrator
/// does not read the galaxy's dead computer as the player's holder, so it sends no re-home toward the dead first
/// destination's realm.
#[test]
fn g_no_owner_a_a_missing_record_reads_as_no_owner() {
    let (mut runtime, mut dir) = re_homed(None, true, false);
    let (state, record, ended) = two_scans(&mut runtime, &mut dir);
    assert_eq!(
        (state, record, ended),
        (
            Some(SagaState::Promoting {
                new_fence: Fence(3),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: Some(TARGET),
            }),
            None,
            0
        ),
        "[G-NO-OWNER (a)] (the hand-over's state, the thing's record, the sessions ended)"
    );
}

/// ★ G-NO-OWNER (b) (F7-7; §3.102 item 4, gate 1): THE RECORD NAMES THE TARGET AT FENCE 3, AND THE TARGET IS LATCHED
/// DEAD. Required: the hand-over re-homes to [`OWNER`] (`Promoting { new_fence: 4, rehome_target: Some(OWNER) }`), and
/// the record names [`OWNER`] at fence 4. PREDICTED on `5db556c5`: PASSES.
///
/// **Example.** A player's re-home landed at a computer that died too; the orchestrator re-homes the player again, to
/// the live owner of the realm of its flushed place.
#[test]
fn g_no_owner_b_a_dead_target_re_homes_the_thing_again() {
    let (mut runtime, mut dir) = re_homed(Some(TARGET), true, true);
    let (state, record, ended) = two_scans(&mut runtime, &mut dir);
    assert_eq!(
        (state, record, ended),
        (
            Some(SagaState::Promoting {
                new_fence: Fence(4),
                promote_acked: false,
                dest_delivered: false,
                rehome_target: Some(OWNER),
            }),
            Some((AuthorityRef::Shard(OWNER), Fence(4))),
            0
        ),
        "[G-NO-OWNER (b)] (the hand-over's state, the thing's record, the sessions ended)"
    );
}

/// ★ G-NO-OWNER (c) (F7-7; §3.102 item 4, gate 1): THE RECORD GONE AND THE SESSION'S HEAD GONE (a log-out revokes
/// both). Required: F6-2's rule ends the hand-over (it is not open, and one session ended). PREDICTED on `5db556c5`:
/// PASSES.
///
/// **Example.** A player logs out while its re-home waits; the hand-over ends as a log-out ends it.
#[test]
fn g_no_owner_c_a_log_out_ends_the_hand_over() {
    let (mut runtime, mut dir) = re_homed(None, false, false);
    let (state, record, ended) = two_scans(&mut runtime, &mut dir);
    assert_eq!(
        (state, record, ended),
        (None, None, 1),
        "[G-NO-OWNER (c)] (the hand-over's state, the thing's record, the sessions ended)"
    );
}

// ── ★ G-WANT-WAITS (§3.102 item 4, gate 2) ──────────────────────────────────────────────────────────────────────────

/// The arrival shield's age of an armed reconciler at 20 ticks a second with the default saga budgets (56 ticks).
fn shield_age() -> u64 {
    vd_sim::rlm::derive_arrival_shield_ticks(
        &vd_sim::rlm::RlmTuning::cloud(20),
        &SagaTuning::default(),
    )
}

/// One case of the gate: the hand-over's state, the realm of its flushed place (`None`: no flushed place), the holder
/// of its thing's record (`None`: the record is gone), the dead nodes, and the sweep's tick (the hand-over opened at
/// tick 0).
struct Case {
    state: SagaState,
    place: Option<u64>,
    holder: Option<(NodeId, Fence)>,
    dead: &'static [NodeId],
    now: u64,
}

/// The wanted realms and the count of the waits of one case.
fn wanted(case: &Case) -> (BTreeSet<RealmId>, u64) {
    let (mut runtime, mut dir) = saga_book();
    inject_saga(&mut runtime, case.state, UniverseTick(0));
    if let Some(seed) = case.place {
        stash_flush(&mut runtime, XFER, place_in(seed), Vec::new());
    }
    if let Some((node, fence)) = case.holder {
        let _ = dir.grant(subject(), AuthorityRef::Shard(node), fence, UniverseTick(0));
    }
    let dead = case.dead;
    let wanted = runtime.wanted_realms(UniverseTick(case.now), shield_age(), &dir, &|node| {
        dead.contains(&node)
    });
    (wanted.realms, wanted.waits)
}

/// A hand-over that waits for its promote (`Promoting`, no re-home).
fn promoting() -> SagaState {
    SagaState::Promoting {
        new_fence: Fence(2),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: None,
    }
}

/// ★ G-WANT-WAITS (F7-7; §3.102 item 4, gate 2): THE SAGA RUNTIME'S WANTED REALMS, with a hand-over in `Promoting`
/// older than the shield's age (the sweep at tick 1 000; the shield 56 ticks). Required, exact, each case alone:
/// (a) its flushed place in realm R (System 8), its record names D, and D is dead: R is wanted;
/// (b) the same with D alive: nothing is wanted (the leak bound of a wedged hand-over stays);
/// (c) re-homed to T (`rehome_target: Some(T)`), the record names T, and T is dead: R is wanted;
/// (d) no flushed place (a standing re-home's form): nothing is wanted;
/// (e) the record gone: nothing is wanted;
/// (f) the thing goes up (its flushed place in the source realm S, System 7), the record names the dead destination: S
///     is wanted, and `ctx.to_realm` (System 8) is not;
/// (g) within the shield's age (the sweep at tick 10), D alive: `ctx.to_realm` is wanted by the shield, as before;
/// (h) ADDED before the first run (the state's other value): a hand-over in `Demoting` (its source has not demoted the
///     thing yet), otherwise as (a): nothing is wanted (the wait starts when the hand-over enters `Promoting`).
/// The count of the waits is 1 in the cases (a), (c) and (f), and 0 in the others. PREDICTED on `5db556c5` (the
/// scaffold: the arrival set alone): (a), (c) and (f) FAIL (nothing is wanted past the age); (b), (d), (e), (g) and (h)
/// PASS.
///
/// **Example.** A player waits to land in its planet, and the planet's computer died; the orchestrator's sweep wants the
/// planet alive, although the hand-over is older than the shield's age.
#[test]
fn g_want_waits_a_hand_over_that_waits_for_its_realm_wants_it() {
    let system_7 = || BTreeSet::from([FROM_REALM]);
    let system_8 = || BTreeSet::from([TO_REALM]);
    let none = BTreeSet::<RealmId>::new;
    let re_homed = SagaState::Promoting {
        new_fence: Fence(3),
        promote_acked: false,
        dest_delivered: false,
        rehome_target: Some(NodeId(6)),
    };
    let cases = [
        (
            "a",
            Case {
                state: promoting(),
                place: Some(8),
                holder: Some((DEST, Fence(2))),
                dead: &[DEST],
                now: 1_000,
            },
            (system_8(), 1),
        ),
        (
            "b",
            Case {
                state: promoting(),
                place: Some(8),
                holder: Some((DEST, Fence(2))),
                dead: &[],
                now: 1_000,
            },
            (none(), 0),
        ),
        (
            "c",
            Case {
                state: re_homed,
                place: Some(8),
                holder: Some((NodeId(6), Fence(3))),
                dead: &[NodeId(6)],
                now: 1_000,
            },
            (system_8(), 1),
        ),
        (
            "d",
            Case {
                state: promoting(),
                place: None,
                holder: Some((DEST, Fence(2))),
                dead: &[DEST],
                now: 1_000,
            },
            (none(), 0),
        ),
        (
            "e",
            Case {
                state: promoting(),
                place: Some(8),
                holder: None,
                dead: &[DEST],
                now: 1_000,
            },
            (none(), 0),
        ),
        (
            "f",
            Case {
                state: promoting(),
                place: Some(7),
                holder: Some((DEST, Fence(2))),
                dead: &[DEST],
                now: 1_000,
            },
            (system_7(), 1),
        ),
        (
            "g",
            Case {
                state: promoting(),
                place: Some(8),
                holder: Some((DEST, Fence(2))),
                dead: &[],
                now: 10,
            },
            (system_8(), 0),
        ),
        (
            "h",
            Case {
                state: SagaState::Demoting {
                    new_fence: Fence(2),
                    dest_delivered: false,
                },
                place: Some(8),
                holder: Some((DEST, Fence(2))),
                dead: &[DEST],
                now: 1_000,
            },
            (none(), 0),
        ),
    ];
    let got: Vec<(&str, (BTreeSet<RealmId>, u64))> = cases
        .iter()
        .map(|(name, case, _)| (*name, wanted(case)))
        .collect();
    let required: Vec<(&str, (BTreeSet<RealmId>, u64))> = cases
        .iter()
        .map(|(name, _, required)| (*name, required.clone()))
        .collect();
    assert_eq!(
        got, required,
        "[G-WANT-WAITS] each case: (the wanted realms, the count of the waits)"
    );
}

// ── ★ G-WANT-SIDE (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 3) ──────────────────────────────────────

/// The waited realms of one case of gate 3, each with its hand-over's other side.
fn waited(case: &Case) -> BTreeMap<RealmId, Option<RealmId>> {
    let (mut runtime, mut dir) = saga_book();
    inject_saga(&mut runtime, case.state, UniverseTick(0));
    if let Some(seed) = case.place {
        stash_flush(&mut runtime, XFER, place_in(seed), Vec::new());
    }
    if let Some((node, fence)) = case.holder {
        let _ = dir.grant(subject(), AuthorityRef::Shard(node), fence, UniverseTick(0));
    }
    let dead = case.dead;
    runtime
        .wanted_realms(UniverseTick(case.now), shield_age(), &dir, &|node| {
            dead.contains(&node)
        })
        .waited
}

/// ★ G-WANT-SIDE (F8-12; ruling PH81; the step 1 plan's §3.111 item 4, gate 3; written before its run): THE WANT NAMES
/// ITS HAND-OVER'S OTHER SIDE. The hand-over goes from System 7 (`ctx.from_realm`) to System 8 (`ctx.to_realm`), waits
/// in `Promoting`, and the record of its thing names [`DEST`]. Required, exact, each case alone:
/// (a) its flushed place in System 8 (it goes down), [`DEST`] dead, past the shield's age: System 8 with System 7;
/// (b) its flushed place in System 7 (it goes up), the same: System 7 with System 8;
/// (c) its flushed place in a third realm, System 9, the same: System 9 with `None`;
/// (d) within the shield's age (the sweep at tick 10), [`DEST`] alive: no entry.
/// PREDICTED on `f34b7f44` with the scaffold (`waited` always empty): (a), (b) and (c) FAIL; (d) PASSES.
///
/// **Example.** A player waits to land in its planet, and the planet's computer died. The want names the planet with
/// the star system that the player came from, which is the planet's parent.
#[test]
fn g_want_side_the_want_names_its_hand_overs_other_side() {
    let case = |place: u64, dead: &'static [NodeId], now: u64| Case {
        state: promoting(),
        place: Some(place),
        holder: Some((DEST, Fence(2))),
        dead,
        now,
    };
    let got = vec![
        ("a", waited(&case(8, &[DEST], 1_000))),
        ("b", waited(&case(7, &[DEST], 1_000))),
        ("c", waited(&case(9, &[DEST], 1_000))),
        ("d", waited(&case(8, &[], 10))),
    ];
    let required = vec![
        ("a", BTreeMap::from([(TO_REALM, Some(FROM_REALM))])),
        ("b", BTreeMap::from([(FROM_REALM, Some(TO_REALM))])),
        ("c", BTreeMap::from([(RealmId::System(9), None)])),
        ("d", BTreeMap::new()),
    ];
    for ((name, g), (_, r)) in got.iter().zip(&required) {
        println!("  reading [G-WANT-SIDE] ({name}): {g:?}; required {r:?}");
    }
    assert_eq!(
        got, required,
        "[G-WANT-SIDE] each case: the waited realms, each with its hand-over's other side"
    );
}

// ── ★ G-WANT-COST (§3.102 item 5) ────────────────────────────────────────────────────────────────────────────────────

/// The wall time of `run`, in milliseconds.
// A hand-run measurement of WALL time, which is the thing it measures; the orchestrator's own clock is what this lint
// protects, and no orchestrator logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ G-WANT-COST (F7-7; §3.102 item 5; a reading in a release build on this Mac, not a gate; its prediction written
/// before its run). One walk of the reconciler's sweep over 10 000 live hand-overs in `Promoting`, each with its own
/// thing, its record and a flushed place in System 8, the sweep within the shield's age (tick 10), three walks each:
/// - BEFORE: the arrival set alone ([`SagaRuntimeRes::arriving_dest_realms`], the walk before F7-7);
/// - AFTER, THE STEADY STATE: the wanted realms with every holder alive (the want reads one head and one death for each
///   hand-over, and wants nothing more);
/// - AFTER, THE WAIT: the wanted realms with every holder dead (each hand-over wants System 8 by its wait).
///
/// PREDICTED: before 5 to 30 ns a hand-over (0.05 to 0.3 ms a walk); after 40 to 200 ns a hand-over (0.4 to 2 ms a
/// walk) in both cases.
///
/// **Example.** 10 000 players cross into one planet at once; the orchestrator's sweep walks their hand-overs once a
/// tick, as before F7-7, and reads one head and one death for each.
/// `cargo test --release -p vd-node --lib g_want_cost -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::cast_precision_loss)]
fn g_want_cost_one_sweep_over_many_hand_overs() {
    const N: u64 = 10_000;
    let (mut runtime, mut dir) = saga_book();
    for i in 1..=N {
        let entity = EntityId::pack(EntityKind::Player, 1, i, 0);
        let transfer = TransferId(u128::from(i));
        let ctx = SagaCtx {
            transfer,
            subject: DirectoryKey::Entity(entity),
            ..ctx(DurabilityClass::Durable, Fence(1))
        };
        inject_saga_ctx(&mut runtime, ctx, promoting(), UniverseTick(0));
        stash_flush(&mut runtime, transfer, place_in(8), Vec::new());
        let _ = dir.grant(
            DirectoryKey::Entity(entity),
            AuthorityRef::Shard(DEST),
            Fence(2),
            UniverseTick(0),
        );
    }
    let age = shield_age();
    let now = UniverseTick(10);
    for pass in 1..=3 {
        let mut before = None;
        let mut steady = None;
        let mut wait = None;
        let before_ms = wall_ms(|| before = Some(runtime.arriving_dest_realms(now, age)));
        let steady_ms =
            wall_ms(|| steady = Some(runtime.wanted_realms(now, age, &dir, &|_| false)));
        let wait_ms =
            wall_ms(|| wait = Some(runtime.wanted_realms(now, age, &dir, &|n| n == DEST)));
        let (before, steady, wait) = (
            before.expect("the walk ran"),
            steady.expect("the walk ran"),
            wait.expect("the walk ran"),
        );
        assert_eq!(
            (
                before.0.len(),
                steady.realms.len(),
                steady.waits,
                wait.realms.len(),
                wait.waits
            ),
            (1, 1, 0, 1, N),
            "(the arrival set, the wanted realms and waits alive, the wanted realms and waits dead)"
        );
        let per = |ms: f64| ms * 1.0e6 / N as f64;
        println!(
            "G-WANT-COST, {N} hand-overs, walk {pass}: before {before_ms:.3} ms ({:.1} ns a hand-over); after, the steady \
             state {steady_ms:.3} ms ({:.1} ns); after, the wait {wait_ms:.3} ms ({:.1} ns)",
            per(before_ms),
            per(steady_ms),
            per(wait_ms),
        );
    }
}
