//! ★ SLICE 2's PART 2g, THE ACCEPTANCE AT THE ORCHESTRATOR (rulings PH46 to PH48; the step 1 plan's §3.75): how many
//! records one loose hand-over writes (G-STORE-COUNT), and what the scan of the deadlines costs with many live
//! hand-overs (G-BURST d, a timing reading: ignored). Each prediction was written before its run.

use super::*;
use std::sync::{Arc, Mutex};
use vd_sim::io::Bytes;

/// What the orchestrator did to its store: for each kind of record (the first byte of its key), how many writes and how
/// many removals; and how many commits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct StoreOps {
    records: BTreeMap<u8, (u32, u32)>,
    commits: u32,
}

/// ★ G-STORE-COUNT's INSTRUMENT: a [`MemStore`] that counts every operation.
#[derive(Clone, Default)]
struct CountingStore {
    store: MemStore,
    ops: Arc<Mutex<StoreOps>>,
}

impl CountingStore {
    /// The operations since the last read.
    fn take(&self) -> StoreOps {
        std::mem::take(&mut self.ops.lock().expect("one thread counts"))
    }

    fn count(&self, key: &[u8], (writes, removals): (u32, u32)) {
        let mut ops = self.ops.lock().expect("one thread counts");
        let kind = ops.records.entry(key[0]).or_default();
        *kind = (kind.0 + writes, kind.1 + removals);
    }
}

impl Store for CountingStore {
    fn put(&mut self, key: &[u8], value: &Bytes) {
        self.count(key, (1, 0));
        self.store.put(key, value);
    }
    fn delete(&mut self, key: &[u8]) {
        self.count(key, (0, 1));
        self.store.delete(key);
    }
    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)> {
        self.store.scan(prefix)
    }
    fn get(&self, key: &[u8]) -> Option<Bytes> {
        self.store.get(key)
    }
    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)> {
        self.store.range(from, to, limit)
    }
    fn commit(&mut self) {
        self.ops.lock().expect("one thread counts").commits += 1;
        self.store.commit();
    }
    fn flush(&mut self) {
        self.store.flush();
    }
}

/// The universe tick of the orchestrator.
fn tick_of(rig: &mut Rig) -> u64 {
    rig.orch
        .world_mut()
        .resource::<crate::orchestrator::UniverseClockRes>()
        .0
        .now()
        .0
}

/// ★ G-STORE-COUNT (PH46's two records; (mmmm); the step 1 plan's §3.75 items 5 and 6; written before its run): what one
/// loose hand-over writes into the orchestrator's store, from its request to its end. Required, exact:
/// - the saga's record: four writes (the start, the adopt, the release, the promote) and one removal (the end);
/// - the go-token's record: one write and one removal;
/// - no other record of it: the directory holds no row of a loose thing;
/// - one commit in each tick, with a hand-over or without one, so neither record costs a commit of its own.
///
/// Example: a crate flies out of System 7 into System 8. Its go-token is two of the seven operations of its hand-over.
///
/// Predicted on today's code: PASS.
#[test]
fn g_store_count_a_loose_hand_over_writes_its_saga_five_times_and_its_token_twice() {
    let counting = CountingStore::default();
    let mut rig = Rig::on_store(counting.store.clone(), Box::new(counting.clone()));
    let realm_fence = Fence(4);
    rig.grant_key(
        DirectoryKey::Realm(TO_REALM),
        AuthorityRef::Shard(DEST),
        realm_fence,
    );
    // ★ F8-16c (the step 1 plan's §3.125, rule B-9): the source holds the realm that the crate leaves.
    rig.grant_key(
        DirectoryKey::Realm(FROM_REALM),
        AuthorityRef::Shard(SOURCE),
        Fence(2),
    );
    let _ = counting.take();
    let began = tick_of(&mut rig);
    rig.transient_crossing_request(transient_req(Fence(2)));
    rig.settle();
    let batch = transient_batch_id(subject(), FROM_REALM, Fence(2), GENESIS_STAY);
    rig.batch_adopted(batch);
    rig.drop_applied_of(batch, TRANSIENT_RELEASE_STEP);
    dest_promote_applied(&mut rig, batch);
    let before_the_end = rig.live();
    rig.drop_applied_of(batch, TRANSIENT_COMPLETE_STEP);
    let ticks = u32::try_from(tick_of(&mut rig) - began).expect("a few ticks");
    assert_eq!(
        (before_the_end, rig.live(), hand_over_records(&rig.store)),
        (1, 0, (0, 0)),
        "(live before the last step, live after it, the records that stay)"
    );
    let kind = |key: StoreKey| key.bytes()[0];
    assert_eq!(
        counting.take(),
        StoreOps {
            records: BTreeMap::from([
                (kind(StoreKey::Saga(batch)), (4, 1)),
                (kind(StoreKey::BatchGo(BatchId(batch))), (1, 1)),
                (kind(StoreKey::Clock), (ticks, 0)),
            ]),
            commits: ticks,
        },
        "(each kind of record: its writes and its removals), the commits"
    );
}

/// The wall time of `run`, µs.
// A hand-run measurement of WALL time, which is the thing it measures; the orchestrator's own clock is what this lint
// protects, and no orchestrator logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn wall_us(run: impl FnOnce()) -> f64 {
    let start = std::time::Instant::now();
    run();
    start.elapsed().as_secs_f64() * 1.0e6
}

/// ★ G-BURST d (PH35 and PH48; the step 1 plan's §3.75 item 6; a reading in a release build on this Mac, written before its
/// run): one scan of the deadlines with 100, 1 000 and 10 000 live loose hand-overs and none due. Five runs of 1 000
/// scans each; the middle one is the reading. Tolerance: 100 µs at 1 000 live hand-overs, which is about 3 000 hand-overs
/// a second at 16 ticks each. THE RULE: inside it the scan stays as it is; over it a queue in the order of the deadlines
/// becomes its own item.
/// `cargo test --release -p vd-node --lib g_burst_d -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_burst_d_the_scan_of_the_deadlines_with_many_live_hand_overs() {
    for live in [100_u32, 1_000, 10_000] {
        let (mut runtime, mut dir) = saga_book();
        for n in 1..=live {
            inject_saga_id(
                &mut runtime,
                TransferId(u128::from(n)),
                DurabilityClass::Transient,
                SagaState::BatchHandoff {
                    phase: BatchHandoffPhase::AwaitAdopt,
                    new_fence: Fence(4),
                },
            );
        }
        let mut outbox = OutboundBox::default();
        let mut runs: [f64; 5] = std::array::from_fn(|_| {
            wall_us(|| {
                for _ in 0..1_000 {
                    scan_deadlines(
                        &mut runtime,
                        &mut dir,
                        &mut outbox,
                        EpochId(1),
                        UniverseTick(1),
                    );
                }
            }) / 1_000.0
        });
        runs.sort_by(f64::total_cmp);
        assert_eq!(
            (outbox.0.len(), runtime.live()),
            (0, live as usize),
            "no hand-over is due"
        );
        println!(
            "G-BURST d, {live} live hand-overs: {:.2} µs a scan (the spread {:.2} µs)",
            runs[2],
            runs[4] - runs[0]
        );
    }
}
