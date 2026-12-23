//! ★ F8-13, THE LEASES THAT A REALM WAITS FOR (ruling PH83; the step 1 plan's §3.114 part (a), gates 1 and 2 and a
//! reading of gate 12; D-PHYS-1 (ccccccc) and (dddddddd)). A realm that does not hold one of its keys (its own, a
//! co-hosted realm's, a built child's) asks for it at once, and then once in each retry interval. The children that
//! wait stand in an index, so a realm whose children hold their leases reads none of them. Each prediction was written
//! before its run (§3.114 item 4). G-CHILD-AT-RESUME is in `resume.rs`, beside the pause's rig.
//!
//! **Example.** The planet's shard starts while the orchestrator is down for 10 s: it asks for the planet's lease 20
//! times, not 500. 1 000 ships stand parked on the planet, and a head with no record takes one ship's lease away: that
//! ship alone asks, at the next tick and then each half second.

use super::*;
use crate::stub::realm_head::exterior_keys_wanted;

/// The retry interval of the gates (ticks).
const RETRY: u64 = 10;

/// How long the orchestrator does not answer (ticks).
const SILENCE: u64 = 200;

/// The ship that is the `n`-th built child of the realm.
fn built_ship(n: u64) -> EntityId {
    EntityId::pack(EntityKind::Ship, 1, n + 1, 0)
}

/// The `n`-th built child of the realm.
fn built(n: u64) -> RealmId {
    RealmId::Ship(built_ship(n))
}

/// The exterior key of `child`.
fn key_of(child: RealmId) -> DirectoryKey {
    DirectoryKey::exterior_of(child).expect("a built child has an exterior key")
}

/// The realm's forest: its own shell of 100 km, and `children` built children of 5 m, each 30 m from the next one.
fn forest(children: u64) -> RealmRegions {
    let mut regions = vec![root_region(), own_region()];
    regions.extend((0..children).map(|n| {
        let centre = DVec3::new(100.0 + 30.0 * n as f64, 0.0, 0.0);
        region(built(n), Some(OWN_REALM), centre, 5.0)
    }));
    RealmRegions::new(regions).with_own_realm(OWN_REALM)
}

/// The keys whose lease a tick asked the orchestrator for.
fn lease_asks(sent: &[(NodeId, MsgClass, Vec<u8>)]) -> Vec<DirectoryKey> {
    to_orch(sent)
        .into_iter()
        .filter_map(|flow| match flow {
            InterShardFlow::Directory(DirectoryOp::LeaseGrant { key, .. }) => Some(key),
            _ => None,
        })
        .collect()
}

/// How many times `rig` asks for each of `keys` over the local ticks `from` to `to`, both included, with no inbound.
fn asked_over(rig: &mut Rig, keys: &[DirectoryKey; 3], from: u64, to: u64) -> [usize; 3] {
    let mut asked = [0; 3];
    for t in from..=to {
        rig.set_local_tick(t);
        let asks = lease_asks(&rig.tick(vec![]));
        for (count, key) in asked.iter_mut().zip(keys) {
            *count += asks.iter().filter(|ask| *ask == key).count();
        }
    }
    asked
}

/// One run of G-LEASE-CADENCE on a shard of the kind `kind` at the retry interval `retry`: the asks for (the realm's
/// own key, its co-hosted planet's key, its built child's key) over [`SILENCE`] ticks with no answer, and over the same
/// number of ticks after the three answers.
fn cadence_run(kind: NodeKind, retry: u64) -> ([usize; 3], [usize; 3]) {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm_recheck_interval: retry,
            ..cohost_planet_config()
        },
        kind,
    );
    *rig.world.resource_mut::<RealmRegions>() = forest(1);
    let keys = [
        DirectoryKey::Realm(OWN_REALM),
        DirectoryKey::Realm(RealmId::Planet(7)),
        key_of(built(0)),
    ];
    let silent = asked_over(&mut rig, &keys, 1, SILENCE);
    rig.set_local_tick(SILENCE + 1);
    let _ = rig.tick(keys.iter().map(|key| head(*key, SHARD, Fence(1))).collect());
    let answered = asked_over(&mut rig, &keys, SILENCE + 2, 2 * SILENCE + 1);
    (silent, answered)
}

/// ★ G-LEASE-CADENCE (§3.114 gate 1; written before its run): the orchestrator does not answer for 200 ticks. At a
/// retry interval of 10 ticks a realm asks 20 times for its own key, for its co-hosted planet's key and for its built
/// child's key, and not again after the answers. At an interval of 0 it asks 200 times for each, as before F8-13. On
/// two shard kinds (HR4). Predicted on the scaffold: FAILS at the interval of 10 (200 asks for each key).
///
/// **Example.** The orchestrator's computer is down for 10 s while the planet's shard starts. The shard sends 20 asks
/// for the planet, and the orchestrator that comes back answers 20 and not 500.
#[test]
fn g_lease_cadence_a_key_that_is_not_held_asks_once_in_each_interval() {
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            (cadence_run(kind, RETRY), cadence_run(kind, 0)),
            (([20; 3], [0; 3]), ([200; 3], [0; 3])),
            "{name}: ((at the interval of 10), (at the interval of 0)), each one ((own, co-hosted, built child) asks \
             in the silence, after the answers)"
        );
    }
}

/// What G-CHILD-NO-WALK reads: how many children wait after 100 ticks of the steady state and the asks in them, each
/// ask after the head with no record as (its tick after the head, its key), the asks after the answer, and how many wait
/// at the end.
type NoWalk = (usize, usize, Vec<(u64, DirectoryKey)>, usize, usize);

/// One run of G-CHILD-NO-WALK on a shard of the kind `kind`.
fn no_walk_run(kind: NodeKind) -> NoWalk {
    const CHILDREN: u64 = 1_000;
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            realm_recheck_interval: RETRY,
            ..config()
        },
        kind,
    );
    *rig.world.resource_mut::<RealmRegions>() = forest(CHILDREN);
    rig.world.resource_mut::<ExteriorAuthority>().0 =
        (0..CHILDREN).map(|n| (built(n), Fence(3))).collect();
    rig.grant_realm();
    let waiting = |rig: &Rig| {
        rig.world
            .resource::<ExteriorAuthority>()
            .1
            .waiting_children()
    };
    let ticks = |rig: &mut Rig, from: u64, to: u64| -> Vec<(u64, DirectoryKey)> {
        (from..=to)
            .flat_map(|t| {
                rig.set_local_tick(t);
                let asks = lease_asks(&rig.tick(vec![]));
                asks.into_iter().map(move |key| (t, key))
            })
            .collect()
    };
    // (a) The steady state: each child holds its lease for 100 ticks.
    let steady = ticks(&mut rig, 2, 101).len();
    let indexed = waiting(&rig);
    // (b) A head with no record takes one child's lease at tick T.
    let t0 = 102;
    let dropped = key_of(built(500));
    rig.set_local_tick(t0);
    let gone = super::kinds::ship_head(built_ship(500), None, 0, false);
    let _ = rig.tick(vec![gone]);
    let after: Vec<(u64, DirectoryKey)> = ticks(&mut rig, t0 + 1, t0 + 41)
        .into_iter()
        .map(|(t, key)| (t - t0, key))
        .collect();
    // (c) The child's own head names this shard again.
    rig.set_local_tick(t0 + 42);
    let _ = rig.tick(vec![head(dropped, SHARD, Fence(3))]);
    let answered = ticks(&mut rig, t0 + 43, t0 + 92).len();
    (indexed, steady, after, answered, waiting(&rig))
}

/// ★ G-CHILD-NO-WALK (§3.114 gate 2; written before its run): 1 000 built children hold their leases. Over 100 ticks no
/// child waits and none asks. A head with no record takes one child's lease at tick T: that child alone asks at T+1,
/// T+11, T+21, T+31 and T+41, and not after its answer, and then no child waits. On two shard kinds (HR4). Predicted on
/// the scaffold: FAILS (the child asks at each of the 41 ticks).
///
/// ★ CORRECTED (§3.114 item 9 (h)): in its first form a late head of another node took the lease, which it does no more.
#[test]
fn g_child_no_walk_a_child_that_holds_its_lease_is_not_read_and_a_dropped_one_asks_alone() {
    let dropped = key_of(built(500));
    let asks: Vec<(u64, DirectoryKey)> = [1, 11, 21, 31, 41].map(|t| (t, dropped)).to_vec();
    for (kind, name) in [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ] {
        assert_eq!(
            no_walk_run(kind),
            (0, 0, asks.clone(), 0, 0),
            "{name}: (children that wait in the steady state, their asks, the asks after the head with no record, the \
             asks after the answer, children that wait at the end)"
        );
    }
}

/// The wall time of `run`, in milliseconds.
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn wall_ms(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e3
}

/// ★ G-CHILD-LEASE-COST (§3.114 gate 12; NOT A GATE; a release build on this Mac; its prediction written before its
/// run): one tick's pass for the leases of 10 000 built children that hold them, the median of 101 ticks: the walk of
/// before F8-13 (`exterior_keys_wanted`, now the check's specification), and the due entries. PREDICTED: 0.3 to 1.5 ms
/// before, under 0.001 ms after.
///
/// **Example.** 10 000 ships stand parked on the home planet with their leases held.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_the_children_s_leases -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn reading_the_cost_of_the_children_s_leases() {
    const CHILDREN: u64 = 10_000;
    let cfg = StubConfig {
        realm_recheck_interval: RETRY,
        ..config()
    };
    let mut regions = forest(CHILDREN);
    let mut exterior = ExteriorAuthority(
        (0..CHILDREN).map(|n| (built(n), Fence(3))).collect(),
        crate::stub::lease_asks::LeaseAsks::default(),
        crate::stub::exterior::BerthsWritten::default(),
    );
    let _ = exterior.1.due_asks(&cfg, &mut regions, &exterior.0, 1);
    let median = |mut runs: Vec<f64>| {
        runs.sort_by(f64::total_cmp);
        runs[runs.len() / 2]
    };
    let walk = median(
        (0..101)
            .map(|_| {
                let mut wanted = usize::MAX;
                let took =
                    wall_ms(|| wanted = exterior_keys_wanted(&cfg, &regions, &exterior).len());
                assert_eq!(wanted, 0, "each child holds its lease");
                took
            })
            .collect(),
    );
    let due = median(
        (0..101)
            .map(|t| {
                let mut asked = usize::MAX;
                let took = wall_ms(|| {
                    asked = exterior
                        .1
                        .due_asks(&cfg, &mut regions, &exterior.0, 2 + t)
                        .len();
                });
                assert_eq!(asked, 0, "each child holds its lease");
                took
            })
            .collect(),
    );
    println!(
        "[G-CHILD-LEASE-COST] 10 000 children: the walk {walk:.4} ms a tick, the due entries {due:.6} ms a tick"
    );
}
