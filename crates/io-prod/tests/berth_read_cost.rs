//! ★ G-BERTH-READ (F1b, the step 1 plan's §3.40, gate 4) — WHAT ONE BERTH ROW READ COSTS on the production store.
//!
//! F1b reads a hull's berth row when the directory names another node for a hull that the realm re-planted from
//! its file (the test for a stale copy). A held hull gets no head, so it costs nothing. A hull that stays stuck
//! (the residues R1 and R2 of §3.40) asks for its lease on each tick, and each reply reads its row once. This
//! reading puts a number on that read.
//!
//! THE TOLERANCE (written before the run): on a real file that holds 1 000 berth rows, the median of 10 000 reads
//! is 20 µs or less on the track's Mac, in a debug build. If it fails, the design keeps each row's fence in
//! memory beside the facings, and the reply's path reads no store.
//!
//! ADDED before its run, a reading only (no tolerance): the same reads after 100 000 other rows of 1 KiB go into
//! the file. A planet's store also holds its tiles, so its tree is deeper.
//!
//! Example: a star system restarts from its file with 1 000 parked hulls. Its boot scans the berth rows, so their
//! pages are in memory when the first heads come. If ten of those hulls stay stuck, the system reads ten rows on
//! each tick.
//!
//! ★ G-RESTAMP-WRITE (F1b CORRECTED, the step 1 plan's §3.43, gate 4) — WHAT ONE DRAIN'S RE-STAMPS COST on the
//! production store. Its tolerance is on its own test below.
//!
//! Both are timing readings, marked `#[ignore]` (§3.43), so the suite does not write their files or test a wall clock
//! on each run. Tier-B (a real redb file). Run by hand, one test at a time so the two files do not share the disk:
//! `cargo test -p vd-io-prod --test berth_read_cost -- --ignored --nocapture --test-threads=1`.

use std::time::{Duration, Instant};

use vd_core::built::Berth;
use vd_core::entity_kind::EntityKind;
use vd_core::fence::Fence;
use vd_core::geometry::Boundary;
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::EntityId;
use vd_core::pose::RealmId;
use vd_io_prod::store::{DurabilityHandle, RedbStore, StoreTuning};
use vd_sim::io::Store as _;
use vd_sim::stub::built_store::{berth_key, decode_berth, encode_berth};

/// The berth rows in the file: a star system with a thousand parked hulls.
const BERTHS: u64 = 1_000;
/// The timed reads in each part.
const READS: usize = 10_000;
/// ★ THE TOLERANCE, written before the run (§3.40, gate 4): the median of `READS` reads.
const READ_P50_BUDGET: Duration = Duration::from_micros(20);
/// ADDED: the other rows of the deeper file.
const OTHER_ROWS: u64 = 100_000;
/// ADDED: the size of each other row.
const OTHER_ROW_BYTES: usize = 1_024;
/// ADDED: the other rows go in this many commits, so no one batch holds the whole 100 MiB.
const OTHER_ROWS_PER_COMMIT: u64 = 10_000;
/// G-RESTAMP-WRITE: the re-stamps in one drain.
const RESTAMPS: usize = 100;
/// ★ G-RESTAMP-WRITE's TOLERANCE, written before the run (§3.43, gate 4): one drain's `RESTAMPS` re-stamps and its one
/// commit, with no batch in flight before (50 µs a hull).
const DRAIN_BUDGET: Duration = Duration::from_millis(5);

fn hull(seq: u64) -> RealmId {
    RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, seq, 0))
}

fn berth(child: RealmId) -> Berth {
    Berth {
        child,
        offset_m: DVec3::new(40.0, 0.0, 0.0),
        facing: DQuat::IDENTITY,
        bound: Boundary::Shell { r: 20.0 },
        look: Boundary::Shell { r: 20.0 },
        fence: Fence(9),
    }
}

/// Open a realm store on `path`. A fresh temp file, so a label written here cannot refuse a real world.
fn open(path: &std::path::Path) -> RedbStore {
    open_with_handle(path).0
}

/// Open a realm store on `path`, with its durability handle (which counts the commits that waited).
fn open_with_handle(path: &std::path::Path) -> (RedbStore, DurabilityHandle) {
    let stamp = vd_core::store_stamp::StoreStamp::new(
        vd_core::store_stamp::StoreRole::RealmStore,
        0,
        vd_core::EpochId(0),
        &[],
    );
    RedbStore::open(path, StoreTuning::default(), stamp)
        .unwrap_or_else(|e| panic!("a realm store opens at {}: {e}", path.display()))
}

/// The sorted times of `READS` row reads, round the berth rows in order.
fn timed_reads(store: &RedbStore, keys: &[Vec<u8>]) -> Vec<Duration> {
    let mut times = Vec::with_capacity(READS);
    for i in 0..READS {
        let key = &keys[i % keys.len()];
        let start = Instant::now();
        let row = store.get(key);
        times.push(start.elapsed());
        std::hint::black_box(row.expect("every berth row is in the file"));
    }
    times.sort_unstable();
    times
}

/// The sorted times of `READS` row reads with the decode, as F1b's `berth_fence` does them.
fn timed_reads_and_decodes(store: &RedbStore, keys: &[Vec<u8>]) -> Vec<Duration> {
    let mut times = Vec::with_capacity(READS);
    for i in 0..READS {
        let key = &keys[i % keys.len()];
        let start = Instant::now();
        let fence = store
            .get(key)
            .and_then(|row| decode_berth(&row).ok())
            .map(|berth| berth.fence);
        times.push(start.elapsed());
        assert_eq!(
            fence,
            Some(Fence(9)),
            "every berth row reads back its fence"
        );
    }
    times.sort_unstable();
    times
}

fn report(part: &str, file_bytes: u64, read: &[Duration], read_and_decode: &[Duration]) {
    let at = |times: &[Duration], per_mille: usize| times[times.len() * per_mille / 1_000];
    println!(
        "G-BERTH-READ {part}: file {:.1} MiB; one read p50 {:?} p99 {:?} max {:?}; \
         read + decode p50 {:?} p99 {:?} max {:?}",
        file_bytes as f64 / (1024.0 * 1024.0),
        at(read, 500),
        at(read, 990),
        read[read.len() - 1],
        at(read_and_decode, 500),
        at(read_and_decode, 990),
        read_and_decode[read_and_decode.len() - 1],
    );
}

#[test]
#[ignore = "a timing reading (F1b, §3.43): run by hand with --ignored --nocapture --test-threads=1"]
fn g_berth_read_one_berth_row_read_costs_at_most_20_us_at_the_median() {
    let path = std::env::temp_dir().join(format!("vd-berth-read-cost-{}.redb", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let mut store = open(&path);

    // THE FILE: a thousand berth rows, durable on the disk.
    let keys: Vec<Vec<u8>> = (1..=BERTHS).map(|seq| berth_key(hull(seq))).collect();
    for (seq, key) in (1..=BERTHS).zip(&keys) {
        store.put(key, &vd_sim::io::bytes(encode_berth(&berth(hull(seq)))));
    }
    store.commit();
    store.flush_blocking();

    // THE BOOT'S SCAN of the berth rows, as `read_realm_store` does it before any head comes.
    let prefix = [keys[0][0]];
    assert_eq!(
        store.scan(&prefix).len(),
        keys.len(),
        "the boot's scan reads every berth row"
    );

    let read = timed_reads(&store, &keys);
    let read_and_decode = timed_reads_and_decodes(&store, &keys);
    let file_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    report("1 000 berth rows", file_bytes, &read, &read_and_decode);
    let read_p50 = read[read.len() / 2];

    // ADDED, a reading only: a deeper tree. The other rows sort after the berth rows.
    let other_prefix = keys[0][0].wrapping_add(1);
    for chunk in 0..OTHER_ROWS / OTHER_ROWS_PER_COMMIT {
        for i in 0..OTHER_ROWS_PER_COMMIT {
            let n = chunk * OTHER_ROWS_PER_COMMIT + i;
            let mut key = vec![other_prefix];
            key.extend_from_slice(&n.to_be_bytes());
            store.put(&key, &vd_sim::io::bytes(vec![0x5a; OTHER_ROW_BYTES]));
        }
        store.commit();
    }
    store.flush_blocking();
    assert_eq!(
        store.scan(&prefix).len(),
        keys.len(),
        "the boot's scan reads every berth row"
    );
    let deep_read = timed_reads(&store, &keys);
    let deep_read_and_decode = timed_reads_and_decodes(&store, &keys);
    let deep_bytes = std::fs::metadata(&path).map_or(0, |m| m.len());
    report(
        "1 000 berth rows + 100 000 other rows",
        deep_bytes,
        &deep_read,
        &deep_read_and_decode,
    );

    drop(store);
    let _ = std::fs::remove_file(&path);

    // ★ THE GATE: only the first part's median, as §3.40 wrote it before the run.
    assert!(
        read_p50 <= READ_P50_BUDGET,
        "G-BERTH-READ: one berth row read takes {read_p50:?} at the median, over the {READ_P50_BUDGET:?} tolerance; \
         keep each row's fence in memory beside the facings"
    );
}

/// One drain's re-stamps of the rows `keys`, as F1b's `restamp_berth` does them: for each row a read, a decode, an
/// encode at fence 1 and a staged write. `commit_each` is the old form (a commit at each re-stamp); else one commit
/// after the drain (§3.43 (c)). Returns the time from the first read to the last commit's return, and how many of the
/// drain's commits waited for the batch before them.
fn timed_drain(
    store: &mut RedbStore,
    handle: &DurabilityHandle,
    keys: &[Vec<u8>],
    commit_each: bool,
) -> (Duration, u64) {
    let waits_before = handle.backpressure_stalls();
    let start = Instant::now();
    for key in keys {
        let berth = store
            .get(key)
            .and_then(|row| decode_berth(&row).ok())
            .expect("every berth row is in the file and decodes");
        store.put(
            key,
            &vd_sim::io::bytes(encode_berth(&Berth {
                fence: Fence(1),
                ..berth
            })),
        );
        if commit_each {
            store.commit();
        }
    }
    if !commit_each {
        store.commit();
    }
    (start.elapsed(), handle.backpressure_stalls() - waits_before)
}

/// ★ G-RESTAMP-WRITE (F1b CORRECTED, the step 1 plan's §3.43, gate 4): one drain's re-stamps on the production store.
///
/// F1b writes a hull's berth row at the fence of the lease that the realm gets (the re-stamp). §3.43 (c) stages the
/// drain's re-stamps and commits them once after the drain. The production store's `commit` waits for the batch
/// before it ("block on prior"), so the old form (a commit at each re-stamp) waited for one disk sync a hull.
///
/// THE TOLERANCE (written before the run): on a real file that holds 1 000 berth rows, 100 re-stamps (for each row a
/// read, a decode, an encode and a staged write; then one commit; no batch in flight before), timed from the first
/// read to the commit's return, take 5 ms or less (50 µs a hull), in a debug build on the track's Mac.
///
/// Two readings with no tolerance: the same with one batch in flight before (the commit waits for it), and the old
/// form (100 re-stamps, each with its own commit). A stale release also commits once a hull, so the old form shows
/// that cost too.
///
/// Example: a star system with 300 hulls that crossed in restarts on a new node, and the 300 leases come in one
/// drain. Before the correction it committed 300 times and waited for about 299 disk syncs; now it stages 300 writes
/// and commits once.
#[test]
#[ignore = "a timing reading (F1b, §3.43): run by hand with --ignored --nocapture --test-threads=1"]
fn g_restamp_write_one_drains_100_re_stamps_cost_at_most_5_ms() {
    let path =
        std::env::temp_dir().join(format!("vd-restamp-write-cost-{}.redb", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let (mut store, handle) = open_with_handle(&path);

    // THE FILE: a thousand berth rows at fence 9, durable on the disk.
    let keys: Vec<Vec<u8>> = (1..=BERTHS).map(|seq| berth_key(hull(seq))).collect();
    for (seq, key) in (1..=BERTHS).zip(&keys) {
        store.put(key, &vd_sim::io::bytes(encode_berth(&berth(hull(seq)))));
    }
    store.commit();
    store.flush_blocking();
    let part = |n: usize| &keys[n * RESTAMPS..(n + 1) * RESTAMPS];

    // ★ THE GATE: one drain, no batch in flight before.
    store.flush_blocking();
    let (drain, drain_waits) = timed_drain(&mut store, &handle, part(0), false);

    // A reading: one batch in flight before (one other row, committed just before the drain).
    store.flush_blocking();
    let mut other = vec![keys[0][0].wrapping_add(1)];
    other.extend_from_slice(&0u64.to_be_bytes());
    store.put(&other, &vd_sim::io::bytes(vec![0x5a; OTHER_ROW_BYTES]));
    store.commit();
    let (in_flight, in_flight_waits) = timed_drain(&mut store, &handle, part(1), false);

    // A reading: the old form, a commit at each re-stamp.
    store.flush_blocking();
    let (old_form, old_form_waits) = timed_drain(&mut store, &handle, part(2), true);

    // Every re-stamp landed, and no other row changed.
    store.flush_blocking();
    let fences: Vec<Fence> = keys
        .iter()
        .map(|key| {
            store
                .get(key)
                .and_then(|row| decode_berth(&row).ok())
                .expect("every berth row reads back")
                .fence
        })
        .collect();
    let restamped = 3 * RESTAMPS;
    assert_eq!(
        fences[..restamped],
        vec![Fence(1); restamped][..],
        "every re-stamped row reads back at fence 1"
    );
    assert_eq!(
        fences[restamped..],
        vec![Fence(9); keys.len() - restamped][..],
        "every other berth row keeps fence 9"
    );
    println!(
        "G-RESTAMP-WRITE {RESTAMPS} re-stamps: one commit, no batch in flight {drain:?} ({drain_waits} waits); \
         one commit, one batch in flight before {in_flight:?} ({in_flight_waits} waits); \
         the old form, a commit each {old_form:?} ({old_form_waits} waits)"
    );

    drop(store);
    let _ = std::fs::remove_file(&path);

    // ★ THE GATE: only the first drain, as §3.43 wrote it before the run.
    assert!(
        drain <= DRAIN_BUDGET,
        "G-RESTAMP-WRITE: one drain's {RESTAMPS} re-stamps take {drain:?}, over the {DRAIN_BUDGET:?} tolerance"
    );
}
