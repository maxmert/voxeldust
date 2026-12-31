//! ★ PH52's GATES (form 2 on the owner's two conditions; the step 1 plan's §3.83 item 11): a thing at rest stays awake
//! for its dwell, then goes dormant only with its row proven on the disk; a dormant thing looks at nothing and does not
//! keep its realm occupied; the boot reads the rows back; a player keeps its realm occupied at every tick. Each
//! prediction was written in §3.83 before its run. The dwell T is 10 ticks in these rigs.
//!
//! **Example.** A crate rests 60 m beside a parked hull. For 10 ticks it is awake: the realm demands the hull and
//! reports no `Empty`. At the 10th tick after its rest the module's commit proves its row, the crate goes dormant, the
//! realm stops demanding the hull and reports itself empty. A new shard on the same file reads the crate back, dormant,
//! at its place.

use super::loose::{
    Boot, GRANT_TICK, LooseRig, OCCUPIED_PARENT, containment_rows, debris, empties, home_regions,
    index_run_on, parented_on, parked_hull, parked_hulls_booted, rest_crates, rest_from,
    three_runs, timed_for,
};
use super::rest::{Ball, HOME_LEVEL_M, HULL_HALF, floor_along, spread};
use super::*;
use crate::io::{Bytes, Store};
use crate::stub::built_store::{StoredRest, decode_rest, encode_rest, rest_key, rest_prefix};
use crate::stub::exterior::RealmStore;
use crate::stub::ranges::Ranges;
use crate::stub::rest_rows::derive_dormant_after_ticks;
use crate::stub::stand::Patch;
use std::sync::{Arc, Mutex, MutexGuard};
use vd_wire::intershard::GENESIS_STAY;

/// The dwell T of these rigs, in ticks (the shard's binary derives 3 000 at 50 Hz).
const DWELL: u32 = 10;

/// [`DWELL`] as a count of universe ticks.
const T: u64 = DWELL as u64;

/// ★ THE TEST FILE OF PH52's GATES (the step 1 plan's §3.83 item 11): a realm's own store as the production store keeps
/// it. A file that LAGS makes the batch of its commit k durable at its commit k + 1 (the production store's commit
/// waits for the batch before it); a file that does not lag makes each batch durable at its own commit (the memory
/// store). The running shard reads only the durable rows, as the production store does: its read opens a redb read
/// transaction, which sees only the batches that its writer has written (`RedbStore::scan`). ★ CORRECTED by the build
/// (the step 1 plan's §3.84): the first model let the shard read its committed batch before it was on the disk. A
/// crash keeps only the durable rows. The file counts its commits. A clone is the same file.
///
/// **Example.** A crate rests at tick 160, and its row is in the file's commit 1. In a lagging file the row is on the
/// disk only at commit 2; a crash between the two commits loses it.
#[derive(Clone, Debug, Default)]
pub(super) struct TestFile(Arc<Mutex<FileState>>);

/// The layers of a [`TestFile`]: the durable rows, the committed batch not yet on the disk, the staged writes.
#[derive(Debug, Default)]
struct FileState {
    lags: bool,
    durable: BTreeMap<Vec<u8>, Bytes>,
    submitted: BTreeMap<Vec<u8>, Option<Bytes>>,
    staged: BTreeMap<Vec<u8>, Option<Bytes>>,
    commits: u64,
}

/// A batch of writes onto `rows`: a put writes its row, a delete removes it.
fn apply(rows: &mut BTreeMap<Vec<u8>, Bytes>, batch: BTreeMap<Vec<u8>, Option<Bytes>>) {
    for (key, value) in batch {
        match value {
            Some(bytes) => {
                rows.insert(key, bytes);
            }
            None => {
                rows.remove(&key);
            }
        }
    }
}

impl TestFile {
    /// A file whose commit k makes the batch of commit k − 1 durable, as the production store's does.
    pub(super) fn lagging() -> TestFile {
        let file = TestFile::default();
        file.state().lags = true;
        file
    }

    /// A file whose commit makes its own batch durable, as the memory store's does.
    pub(super) fn instant() -> TestFile {
        TestFile::default()
    }

    fn state(&self) -> MutexGuard<'_, FileState> {
        self.0.lock().expect("the file's lock")
    }

    /// The rows in the file: the durable rows, with the committed batch that is not yet on the disk over them. A test
    /// reads them; the shard reads the durable rows only.
    fn visible(&self) -> BTreeMap<Vec<u8>, Bytes> {
        let state = self.state();
        let mut rows = state.durable.clone();
        apply(&mut rows, state.submitted.clone());
        rows
    }

    /// Whether the file holds the row at `key`, on the disk or in the committed batch that is not yet on the disk.
    pub(super) fn holds(&self, key: &[u8]) -> bool {
        self.visible().contains_key(key)
    }

    /// How many commits the file took.
    pub(super) fn commits(&self) -> u64 {
        self.state().commits
    }

    /// Whether the row at `key` is on the disk.
    pub(super) fn is_durable(&self, key: &[u8]) -> bool {
        self.state().durable.contains_key(key)
    }

    /// The shard's process dies: its staged writes and its committed batch that is not yet on the disk are lost.
    pub(super) fn crash(&self) {
        let mut state = self.state();
        state.staged.clear();
        state.submitted.clear();
    }

    /// A row written beside the shard, on the disk at once (G-DORMANT-UNREADABLE's rows).
    pub(super) fn write_durable(&self, key: Vec<u8>, value: Vec<u8>) {
        self.state().durable.insert(key, crate::io::bytes(value));
    }
}

impl Store for TestFile {
    fn put(&mut self, key: &[u8], value: &Bytes) {
        self.state()
            .staged
            .insert(key.to_vec(), Some(value.clone()));
    }

    fn delete(&mut self, key: &[u8]) {
        self.state().staged.insert(key.to_vec(), None);
    }

    fn scan(&self, prefix: &[u8]) -> Vec<(Vec<u8>, Bytes)> {
        self.state()
            .durable
            .iter()
            .filter(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    fn get(&self, key: &[u8]) -> Option<Bytes> {
        self.state().durable.get(key).cloned()
    }

    fn range(&self, from: &[u8], to: &[u8], limit: usize) -> Vec<(Vec<u8>, Bytes)> {
        self.state()
            .durable
            .clone()
            .into_iter()
            .filter(|(k, _)| (k.as_slice() >= from) & (k.as_slice() < to))
            .take(limit)
            .collect()
    }

    fn commit(&mut self) {
        let mut state = self.state();
        let submitted = std::mem::take(&mut state.submitted);
        apply(&mut state.durable, submitted);
        let staged = std::mem::take(&mut state.staged);
        if state.lags {
            state.submitted = staged;
        } else {
            apply(&mut state.durable, staged);
        }
        state.commits += 1;
    }

    fn flush(&mut self) {
        let mut state = self.state();
        let submitted = std::mem::take(&mut state.submitted);
        apply(&mut state.durable, submitted);
    }
}

/// ★ G-DORMANT-COUNT's check at the end of a tick: the rows that the shard reads from `file` are the book's things at
/// rest, each with its pose, its stay and its patches.
pub(super) fn assert_rows_are_the_book(file: &TestFile, rig: &Rig, now: u64) {
    let rows: BTreeMap<EntityId, StoredRest> = file
        .scan(&rest_prefix())
        .into_iter()
        .map(|(_, bytes)| {
            let row = decode_rest(&bytes).expect("a row of the module decodes");
            (row.thing, row)
        })
        .collect();
    let still = rig.world.resource::<OwnedTransients>().still();
    let book: BTreeMap<EntityId, StoredRest> = still
        .walk_at_rest()
        .map(|(entity, t)| {
            let patches = still
                .patches_of(entity)
                .expect("a thing at rest has its patches");
            let row = StoredRest {
                thing: *entity,
                pose: t.pose,
                stay: t.stay,
                patches: patches.to_vec(),
            };
            (*entity, row)
        })
        .collect();
    assert_eq!(
        rows, book,
        "tick {now}: the store's rows are the book's things at rest"
    );
}

/// The boot of a rig with the dwell armed on `file`: the lease at fence 1 at [`GRANT_TICK`], the clock synced.
fn armed(file: &TestFile) -> Boot {
    Boot {
        dwell: DWELL,
        store: Some(Box::new(file.clone())),
        ..Boot::plain()
    }
}

/// ★ PH52's REALM: the home planet's realm with one parked hull (the rest gates' hull, a live band with a grace of 2
/// runs of the fold), booted by `boot`, and the place 60 m beside the hull where a crate is let go on the floor (the
/// geometry of the trial of form 2, the step 1 plan's §3.81 item 9).
fn hull_and_crate(kind: NodeKind, boot: Boot) -> (LooseRig, DVec3) {
    let up = DVec3::Y;
    let side = (up * HOME_LEVEL_M + up.cross(DVec3::Z).normalize() * 40.0).normalize();
    let hull = parked_hull(0);
    let hull_region = RealmRegion {
        aoi: aoi_band(2),
        ..region_box(
            hull,
            Some(OWN_REALM),
            side * (floor_along(side) + 5.0),
            HULL_HALF,
        )
    };
    let regions = RealmRegions::new(vec![
        root_region(),
        region(OWN_REALM, Some(ROOT_REALM), DVec3::ZERO, 2.0 * HOME_LEVEL_M),
        hull_region,
    ])
    .with_berthed_facings(BTreeMap::from([(hull, DQuat::IDENTITY)]))
    .with_own_realm(OWN_REALM);
    let rig = LooseRig::booted(kind, regions, boot);
    let tangent = side.cross(DVec3::Z).normalize();
    let place = (side * HOME_LEVEL_M + tangent * 60.0).normalize() * HOME_LEVEL_M;
    (rig, place)
}

/// One tick's reading of PH52's realm: whether the crate rests, whether it is awake, whether the realm wants the
/// hull (its one child), the `Empty` reports, whether the tick is a beat, and the module's commits in the tick. (★ CORRECTED by F8-17b, rule (m): a
/// wish and the word "empty" are said once in a beat; before, the reading held the verb of each tick's word.)
#[derive(Clone, Debug, PartialEq)]
struct TickReading {
    rests: bool,
    awake: bool,
    wants_hull: bool,
    empties: usize,
    is_beat: bool,
    commits: u64,
}

/// Whether the tick that `world` just went through is a beat of its realm.
fn is_a_beat(world: &World) -> bool {
    let beat = crate::stub::config::aoi_recheck_cadence(world.resource::<StubConfig>());
    let now = world.resource::<ClockSample>().local_tick;
    now.0.is_multiple_of(beat)
}

/// One tick of PH52's realm at `now`, read for the crate `thing`.
fn read_tick(rig: &mut LooseRig, now: u64, thing: EntityId) -> TickReading {
    let commits_before = rig.stats().rest_rows_commits;
    let sent = rig.tick(now);
    let world = &rig.rig.world;
    let still = world.resource::<OwnedTransients>().still();
    TickReading {
        rests: still.get(&thing).is_some(),
        awake: still.is_awake(&thing),
        wants_hull: world
            .resource::<Ranges>()
            .wanted()
            .contains(&parked_hull(0)),
        empties: empties(&sent),
        is_beat: is_a_beat(world),
        commits: rig.stats().rest_rows_commits - commits_before,
    }
}

/// The readings of the ticks from [`GRANT_TICK`] + 1 to `last` with one crate let go 60 m beside the hull, and the tick
/// of its rest.
fn dwell_run(kind: NodeKind, boot: Boot, last: u64) -> (Vec<(u64, TickReading)>, u64) {
    let (mut rig, place) = hull_and_crate(kind, boot);
    let thing = debris(1);
    rig.let_go(thing, place, GRANT_TICK);
    let seen: Vec<(u64, TickReading)> = (GRANT_TICK + 1..=last)
        .map(|now| (now, read_tick(&mut rig, now, thing)))
        .collect();
    let rested = seen
        .iter()
        .find(|(_, s)| s.rests)
        .map(|(now, _)| *now)
        .expect("the crate rests");
    (seen, rested)
}

/// ★ G-DORMANT-DWELL (ruling PH52; the step 1 plan's §3.83 item 11; written before its run), on both shard kinds (HR4).
/// A crate falls and rests 60 m beside a parked hull with a live band, and no player is in the realm. While the crate
/// is awake, the realm wants the hull at each tick and sends no `Empty`. From the tick rest + T on, it wants
/// no hull and says `Empty` in that tick and at each beat. Exact, and the same readings on both kinds. Predicted: FAILS on
/// F5's build (the demand lasts to the end of the run, and no `Empty` comes), PASSES after PH52's build.
/// ★ CORRECTED by F8-17b (rule (m)): the words go once in a beat; before, one went at each tick.
#[test]
fn g_dormant_dwell_a_crate_stops_looking_after_its_dwell_and_its_realm_reports_itself_empty() {
    let runs: Vec<(Vec<(u64, TickReading)>, u64)> = [system_kind(), planet_kind()]
        .into_iter()
        .map(|kind| dwell_run(kind, armed(&TestFile::instant()), GRANT_TICK + 300))
        .collect();
    for (seen, rested) in &runs {
        let first = seen
            .iter()
            .find(|(_, s)| s.wants_hull)
            .map(|(now, _)| *now)
            .expect("the moving crate demands the hull");
        let last = seen
            .iter()
            .rev()
            .find(|(_, s)| s.wants_hull)
            .map(|(now, _)| *now);
        let empty_from = seen
            .iter()
            .find(|(_, s)| s.empties > 0)
            .map(|(now, _)| *now);
        println!(
            "G-DORMANT-DWELL: the crate rested at tick {rested}; the hull demanded from tick {first} to {last:?}; the \
             first Empty at tick {empty_from:?}"
        );
        assert!(first < *rested, "the moving crate demands the hull");
        for (now, s) in seen {
            if *now < rested + T {
                assert_eq!(
                    s.empties, 0,
                    "tick {now}: no Empty while the crate is awake"
                );
                assert_eq!(
                    s.awake, s.rests,
                    "tick {now}: a crate at rest is awake in its dwell"
                );
                assert_eq!(
                    s.wants_hull,
                    *now >= first,
                    "tick {now}: the realm demands the hull while the crate is awake"
                );
            } else {
                let says_so = (*now == rested + T) | s.is_beat;
                assert_eq!(
                    (s.rests, s.awake, s.wants_hull, s.empties),
                    (true, false, false, usize::from(says_so)),
                    "tick {now}: the crate is dormant, the realm demands no hull and reports itself empty"
                );
            }
        }
    }
    assert_eq!(runs[0], runs[1], "the same readings on both shard kinds");
}

/// ★ G-DORMANT-PROOF (ruling PH52; the step 1 plan's §3.83 items 4 and 11; written before its run), with the LAGGING
/// file, on both shard kinds. The crate goes dormant at rest + T, in the tick of the module's proving commit, and not
/// before. The module commits once at the rest, once at rest + T, and never between or after. The crate's row is not on
/// the disk from its rest to rest + T − 1 (its batch waits for the next commit), and it is on the disk from rest + T
/// on. Exact. Predicted: FAILS on F5's build (no commit, no row, no dormant thing), PASSES after PH52's build.
#[test]
fn g_dormant_proof_a_crate_goes_dormant_only_when_its_row_is_on_the_disk() {
    for kind in [system_kind(), planet_kind()] {
        let file = TestFile::lagging();
        let (mut rig, place) = hull_and_crate(kind, armed(&file));
        let thing = debris(1);
        rig.let_go(thing, place, GRANT_TICK);
        let key = rest_key(thing);
        let seen: Vec<(u64, TickReading, bool)> = (GRANT_TICK + 1..=GRANT_TICK + 200)
            .map(|now| {
                let reading = read_tick(&mut rig, now, thing);
                (now, reading, file.is_durable(&key))
            })
            .collect();
        let rested = seen
            .iter()
            .find(|(_, s, _)| s.rests)
            .map(|(now, _, _)| *now)
            .expect("the crate rests");
        println!(
            "G-DORMANT-PROOF, {kind:?}: the crate rested at tick {rested}; the file took {} commits",
            file.commits()
        );
        for (now, s, durable) in &seen {
            let required = if *now < rested {
                (false, false, 0, false)
            } else if *now == rested {
                (true, true, 1, false)
            } else if *now < rested + T {
                (true, true, 0, false)
            } else if *now == rested + T {
                (true, false, 1, true)
            } else {
                (true, false, 0, true)
            };
            assert_eq!(
                (s.rests, s.awake, s.commits, *durable),
                required,
                "{kind:?}, tick {now}: (rests, awake, the module's commits, the row on the disk)"
            );
        }
    }
}

/// The crate's record in the book's second part: its pose, its stay, its patches, its anchor fence, its tier, and
/// whether it is awake.
type AtRest = (
    StampedPose,
    TransferId,
    Vec<Patch>,
    Fence,
    TransientStatus,
    bool,
);

/// The crate `thing` as it rests in `rig`.
fn at_rest(rig: &LooseRig, thing: EntityId) -> AtRest {
    let still = rig.rig.world.resource::<OwnedTransients>().still();
    let t = still.get(&thing).expect("the crate rests");
    (
        t.pose,
        t.stay,
        still.patches_of(&thing).expect("its patches").to_vec(),
        t.anchor_fence,
        t.status,
        still.is_awake(&thing),
    )
}

/// One run of G-DORMANT-RESTORE on `kind`: the crate's record before the crash, then after the boot of the new shard;
/// the module's puts and commits in the new shard, and the `Empty` reports of the tick that read the rows.
fn restore_run(kind: NodeKind) -> (AtRest, AtRest, (u64, u64, u64), usize) {
    let file = TestFile::lagging();
    let (mut rig, place) = hull_and_crate(kind, armed(&file));
    let thing = debris(1);
    rig.let_go(thing, place, GRANT_TICK);
    let rested = rest_from(&mut rig, thing, GRANT_TICK);
    for now in rested + 1..=rested + T + 5 {
        let _ = rig.tick(now);
    }
    let before = at_rest(&rig, thing);
    // The shard dies.
    file.crash();
    drop(rig);
    // A new shard on the same file, its lease at fence 2, its clock synced one tick after its grant.
    let boot = Boot {
        dwell: DWELL,
        store: Some(Box::new(file.clone())),
        fence: Fence(2),
        at: rested + T + 6,
        synced: false,
    };
    let (mut rig, _) = hull_and_crate(kind, boot);
    assert_eq!(
        rig.rig.world.resource::<OwnedTransients>().still().len(),
        0,
        "{kind:?}: no row is read before the clock syncs"
    );
    rig.rig.world.resource_mut::<ClockSample>().synced = true;
    let sent = rig.tick(rested + T + 7);
    let after = at_rest(&rig, thing);
    let stats = rig.stats();
    (
        before,
        after,
        (
            stats.rest_rows_restored,
            stats.rest_rows_put,
            stats.rest_rows_commits,
        ),
        empties(&sent),
    )
}

/// ★ G-DORMANT-RESTORE (ruling PH52; the step 1 plan's §3.83 items 6 and 11; written before its run), on both shard
/// kinds (HR4), with the LAGGING file. The crate is dormant, and the shard dies: a new rig on the same file, at fence
/// 2, its clock synced one tick after its grant. The new realm holds the crate at rest with its pose, its stay and its
/// patches bit for bit, held and settled, its anchor fence 2, dormant. It reports `Empty`, and the boot stages no
/// write. ★ CORRECTED by the build (§3.84), before its run after the cure: the boot makes one commit with nothing
/// staged, which proves the row that it read. Exact. Predicted: FAILS on F5's build (no row is written), PASSES after
/// PH52's build.
#[test]
fn g_dormant_restore_a_dormant_crate_is_there_when_its_realm_boots_again() {
    let runs: Vec<_> = [system_kind(), planet_kind()]
        .into_iter()
        .map(restore_run)
        .collect();
    for (before, after, (restored, puts, commits), empty) in &runs {
        println!(
            "G-DORMANT-RESTORE: before the crash {before:?}; after the boot {after:?}; restored {restored}, puts \
             {puts}, commits {commits}; Empty {empty}"
        );
        assert!(!before.5, "the crate was dormant before the crash");
        assert_eq!(
            after,
            &(
                before.0,
                before.1,
                before.2.clone(),
                Fence(2),
                TransientStatus::Held { outbound: None },
                false
            ),
            "the crate is back at rest, bit for bit, anchored at the new fence, dormant"
        );
        assert_eq!(
            (*restored, *puts, *commits, *empty),
            (1, 0, 1, 1),
            "one row read, no write, one commit (the proof of the row read), one Empty"
        );
    }
    assert_eq!(runs[0], runs[1], "the same readings on both shard kinds");
}

/// ★ G-DORMANT-RESTORE-DWELL (ruling PH52; the step 1 plan's §3.83 items 6 and 11; written before its run), on both
/// shard kinds, with the instant file. The shard dies T/2 after the crate's rest. The crate comes back awake, and it
/// goes dormant at rest + T by the universe's clock, with no commit of the module in the new shard (★ CORRECTED by the
/// build, §3.84, before its run after the cure: with one commit, at rest + T, which proves the row read). Exact.
/// Predicted: FAILS on F5's build, PASSES after PH52's build.
#[test]
fn g_dormant_restore_dwell_a_crate_that_comes_back_awake_ends_its_dwell_by_the_clock() {
    for kind in [system_kind(), planet_kind()] {
        let file = TestFile::instant();
        let (mut rig, place) = hull_and_crate(kind, armed(&file));
        let thing = debris(1);
        rig.let_go(thing, place, GRANT_TICK);
        let rested = rest_from(&mut rig, thing, GRANT_TICK);
        for now in rested + 1..=rested + T / 2 {
            let _ = rig.tick(now);
        }
        file.crash();
        drop(rig);
        let boot = Boot {
            dwell: DWELL,
            store: Some(Box::new(file.clone())),
            fence: Fence(2),
            at: rested + T / 2 + 1,
            ..Boot::plain()
        };
        let (mut rig, _) = hull_and_crate(kind, boot);
        let mut awake = vec![(rested + T / 2 + 1, at_rest(&rig, thing).5)];
        for now in rested + T / 2 + 2..=rested + T + 3 {
            let _ = rig.tick(now);
            awake.push((now, at_rest(&rig, thing).5));
        }
        println!(
            "G-DORMANT-RESTORE-DWELL, {kind:?}: the crate rested at tick {rested}; awake {awake:?}"
        );
        for (now, is_awake) in &awake {
            assert_eq!(
                *is_awake,
                *now < rested + T,
                "{kind:?}, tick {now}: awake until rest + T"
            );
        }
        assert_eq!(
            (
                rig.stats().rest_rows_restored,
                rig.stats().rest_rows_commits
            ),
            (1, 1),
            "{kind:?}: one row read, one commit of the module (the proof of the row read)"
        );
    }
}

/// The crate's reading at the wake's ticks: whether it moves, whether its copy is pinned, the containment's rows of it,
/// the pins counted, the module's deletes and commits.
type WakeReading = (bool, bool, (bool, bool, bool), u64, u64, u64);

/// The wake's reading of `thing` in `rig`.
fn wake_reading(rig: &LooseRig, thing: EntityId) -> WakeReading {
    let owned = rig.rig.world.resource::<OwnedTransients>();
    let stats = rig.stats();
    (
        rig.moving_pose(thing).is_some(),
        owned.0.is_pinned(&thing),
        containment_rows(rig, thing),
        stats.crossing_pinned,
        stats.rest_rows_deleted,
        stats.rest_rows_commits,
    )
}

/// A crate let go 60 m beside the hull, dormant 5 ticks after its dwell, on `file`: the rig, the crate, its pose at
/// rest and the last tick run.
fn dormant_crate(kind: NodeKind, file: &TestFile) -> (LooseRig, EntityId, StampedPose, u64) {
    let (mut rig, place) = hull_and_crate(kind, armed(file));
    let thing = debris(1);
    rig.let_go(thing, place, GRANT_TICK);
    let rested = rest_from(&mut rig, thing, GRANT_TICK);
    for now in rested + 1..=rested + T + 5 {
        let _ = rig.tick(now);
    }
    let pose = at_rest(&rig, thing).0;
    assert!(!at_rest(&rig, thing).5, "{kind:?}: the crate is dormant");
    (rig, thing, pose, rested + T + 5)
}

/// The patch under `thing` drops 2 m, so the next tick wakes it.
fn drop_its_patch(rig: &LooseRig, thing: EntityId) {
    let patch = rig
        .rig
        .world
        .resource::<OwnedTransients>()
        .still()
        .patches_of(&thing)
        .and_then(|p| p.first().copied())
        .expect("the crate rests over a patch");
    rig.ball.drop_patch(patch.id, 2.0);
}

/// ★ G-DORMANT-WAKE (ruling PH52; the step 1 plan's §3.83 items 5 and 11; written before its run), on both shard kinds,
/// with the LAGGING file. A dormant crate's patch changes, and the law wakes it at tick w. Its delete commits at w, and
/// its copy is pinned. At w + 1 the containment skips it (one pin counted) and keeps no row of it; the module's commit
/// at w + 1 proves the delete and ends the pin. From w + 2 the containment reads it. A crash after tick w (the delete
/// not on the disk) brings the crate back at its place of rest, dormant, at the new shard's fence. Exact. Predicted:
/// FAILS on F5's build (no pin, no row), PASSES after PH52's build.
#[test]
fn g_dormant_wake_a_woken_crate_asks_for_nothing_until_its_delete_is_on_the_disk() {
    for kind in [system_kind(), planet_kind()] {
        // The wake.
        let file = TestFile::lagging();
        let (mut rig, thing, _, last) = dormant_crate(kind, &file);
        let (pins, deletes, commits) = (
            rig.stats().crossing_pinned,
            rig.stats().rest_rows_deleted,
            rig.stats().rest_rows_commits,
        );
        drop_its_patch(&rig, thing);
        let readings: Vec<WakeReading> = (last + 1..=last + 3)
            .map(|now| {
                let _ = rig.tick(now);
                wake_reading(&rig, thing)
            })
            .collect();
        println!("G-DORMANT-WAKE, {kind:?}: the ticks w, w + 1, w + 2: {readings:?}");
        assert_eq!(
            readings,
            vec![
                (
                    true,
                    true,
                    (false, false, false),
                    pins,
                    deletes + 1,
                    commits + 1
                ),
                (
                    true,
                    false,
                    (false, false, false),
                    pins + 1,
                    deletes + 1,
                    commits + 2
                ),
                (
                    true,
                    false,
                    (true, true, false),
                    pins + 1,
                    deletes + 1,
                    commits + 2
                ),
            ],
            "{kind:?}: (moves, pinned, the containment's rows, pins, deletes, commits) at w, w + 1, w + 2"
        );
        // The crash before the proof.
        let file = TestFile::lagging();
        let (mut rig, thing, pose, last) = dormant_crate(kind, &file);
        drop_its_patch(&rig, thing);
        let _ = rig.tick(last + 1);
        assert!(rig.moving_pose(thing).is_some(), "{kind:?}: the crate woke");
        file.crash();
        drop(rig);
        let boot = Boot {
            dwell: DWELL,
            store: Some(Box::new(file.clone())),
            fence: Fence(2),
            at: last + 2,
            ..Boot::plain()
        };
        let (rig, _) = hull_and_crate(kind, boot);
        let back = at_rest(&rig, thing);
        assert_eq!(
            (back.0, back.3, back.5),
            (pose, Fence(2), false),
            "{kind:?}: the crate is back at its place of rest, dormant"
        );
    }
}

/// The realm's head at `now`, as the directory states it: the lease at `fence`, or revoked (`None`); everything the
/// shard sent.
fn head_at(rig: &mut LooseRig, now: u64, fence: Option<Fence>) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    let reply = DirectoryReply::Head {
        key: DirectoryKey::Realm(config().realm),
        record: fence.map(|fence| vd_wire::seams::directory::OwnerRecord {
            authority: AuthorityRef::Shard(SHARD),
            fence,
            lease_expires: UniverseTick(1_000),
            in_transfer: None,
        }),
    };
    rig.tick_with(
        now,
        vec![wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::DirectoryReply(reply),
        )],
    )
}

/// One run of G-DORMANT-REFENCE on `kind`: the crate before the self-fence; after it, the book's counts and whether the
/// file holds the crate's row and has it on the disk; the crate at the lease that comes back, and whether its row is on
/// the disk then; the crate's pose and anchor fence in a new shard after the crash; the file's commits.
type RefenceRun = (
    AtRest,
    ((usize, usize), bool, bool),
    AtRest,
    bool,
    Option<(StampedPose, Fence)>,
    u64,
);

/// One run of G-DORMANT-REFENCE on `kind`.
fn refence_run(kind: NodeKind) -> RefenceRun {
    let file = TestFile::lagging();
    let (mut rig, place) = hull_and_crate(kind, armed(&file));
    let thing = debris(1);
    rig.let_go(thing, place, GRANT_TICK);
    let rested = rest_from(&mut rig, thing, GRANT_TICK);
    let key = rest_key(thing);
    let before = at_rest(&rig, thing);
    // The directory gives the realm to another shard at fence 2: the self-fence and the release (★ CORRECTED by F8-3,
    // ruling PH62: a head with no record now pauses the realm and empties nothing; another holder's head releases it).
    let _ = rig.tick_with(
        rested + 1,
        vec![head(
            DirectoryKey::Realm(config().realm),
            DEST_NODE,
            Fence(2),
        )],
    );
    let fenced = (rig.counts(), file.holds(&key), file.is_durable(&key));
    // The lease comes back to the same shard at fence 3, after the crate's dwell.
    let _ = head_at(&mut rig, rested + T + 1, Some(Fence(3)));
    let back = at_rest(&rig, thing);
    let on_disk = file.is_durable(&key);
    // The shard dies, and a new one boots on the same file at fence 4.
    file.crash();
    drop(rig);
    let boot = Boot {
        dwell: DWELL,
        store: Some(Box::new(file.clone())),
        fence: Fence(4),
        at: rested + T + 3,
        ..Boot::plain()
    };
    let (rig, _) = hull_and_crate(kind, boot);
    let again = rig
        .rig
        .world
        .resource::<OwnedTransients>()
        .still()
        .get(&thing)
        .map(|t| (t.pose, t.anchor_fence));
    (before, fenced, back, on_disk, again, file.commits())
}

/// ★ G-DORMANT-REFENCE (★ ADDED by the build, before its run; ruling PH52; the step 1 plan's §3.83 items 4 and 6 and
/// §3.84), on both shard kinds, with the LAGGING file. A crate rests at tick r, and its row is in the module's commit
/// at r, not yet on the disk. At r + 1 the directory revokes the realm's lease: the self-fence empties the book, the
/// row stays in the file, and the module writes nothing. At r + T + 1 the lease comes back to the same shard at fence
/// 2: the boot reads the crate back after its dwell, and the crate is dormant in that tick with its row ON THE DISK.
/// The shard dies: a new shard on the same file at fence 3 holds the crate at its place. Exact, and the same readings
/// on both kinds. Predicted: FAILS on the build before §3.84's cure (the boot takes a row read from the file as on the
/// disk, so the crate goes dormant at r + T + 1 on a row that is not on the disk, and after the crash it is not back);
/// PASSES after the cure (a row read at a boot is proven by the module's first commit in the book's new life).
/// ★ CORRECTED by the build (§3.84), after a reading of the production store, its prediction written before its run:
/// the test file now reads only its durable rows, as the production store does, so the boot's scan does not see a batch
/// that is not yet on the disk. Predicted then: FAILS with no wait at the boot (the crate is not in the book at fence
/// 2); PASSES when the boot waits for every committed batch before its scan.
/// ★ CORRECTED by F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (c)): a head with no record now pauses the realm and
/// empties nothing, so the self-fence here is the release (another holder's head at fence 2); the lease comes back at
/// fence 3, and the new shard boots at fence 4. The story and its readings are otherwise the same.
#[test]
fn g_dormant_refence_a_crate_read_back_after_a_self_fence_waits_for_its_rows_proof() {
    let runs: Vec<RefenceRun> = [system_kind(), planet_kind()]
        .into_iter()
        .map(refence_run)
        .collect();
    for (before, fenced, back, on_disk, again, commits) in &runs {
        println!(
            "G-DORMANT-REFENCE: after the self-fence (counts, in the file, on the disk) {fenced:?}; at fence 3 the \
             crate's fence {:?}, awake {}, its row on the disk {on_disk}; after the crash {again:?}; the file's \
             commits {commits}",
            back.3, back.5
        );
        assert!(
            before.5,
            "the crate is awake in its dwell before the self-fence"
        );
        assert_eq!(
            *fenced,
            ((0, 0), true, false),
            "the self-fence empties the book; the row stays in the file, not yet on the disk"
        );
        assert_eq!(
            (back.0, back.1, back.2.clone(), back.3, back.5),
            (before.0, before.1, before.2.clone(), Fence(3), false),
            "the crate is back at the lease at fence 3, dormant"
        );
        assert!(*on_disk, "the dormant crate's row is on the disk");
        assert_eq!(
            *again,
            Some((before.0, Fence(4))),
            "after the crash the crate is back at its place"
        );
    }
    assert_eq!(runs[0], runs[1], "the same readings on both shard kinds");
}

/// ★ G-DORMANT-NO-STORE (ruling PH52; the step 1 plan's §3.83 items 3 and 11; written before its run), on both shard
/// kinds. The dwell armed and no store: the crate stays awake for 3 T after its rest, the realm wants the hull in
/// each of those ticks, and no `Empty` comes. Predicted: PASSES on F5's build and after PH52's (a guard).
#[test]
fn g_dormant_no_store_a_crate_with_no_file_never_goes_dormant() {
    for kind in [system_kind(), planet_kind()] {
        let boot = Boot {
            dwell: DWELL,
            ..Boot::plain()
        };
        let (mut rig, place) = hull_and_crate(kind, boot);
        let thing = debris(1);
        rig.let_go(thing, place, GRANT_TICK);
        let rested = rest_from(&mut rig, thing, GRANT_TICK);
        for now in rested + 1..=rested + 3 * T {
            let s = read_tick(&mut rig, now, thing);
            assert_eq!(
                (s.rests, s.awake, s.wants_hull, s.empties, s.commits),
                (true, true, true, 0, 0),
                "{kind:?}, tick {now}: awake, the hull demanded, no Empty, no commit"
            );
        }
    }
}

/// The universe tick of G-PLAYER-STAYS's local tick 0: the rig's own clock, so every tick stays inside the leases of
/// its realm and of its player (to universe tick 1 000).
const PLAYER_EPOCH: u64 = 100;

/// One tick of G-PLAYER-STAYS's rig at local tick `t` (universe tick [`PLAYER_EPOCH`] + `t`); everything it sent.
fn tick_at(rig: &mut Rig, t: u64) -> Vec<(NodeId, MsgClass, Vec<u8>)> {
    {
        let mut clock = rig.world.resource_mut::<ClockSample>();
        clock.local_tick = TickId(t);
        clock.universe_tick = UniverseTick(PLAYER_EPOCH + t);
    }
    rig.tick(vec![])
}

/// One run of G-PLAYER-STAYS on `kind`: G-OCCUPIED's planet under its parent, the dwell armed on a file, a player with
/// no input when `player`, and two crates put to rest by the book's own call at local tick 5 (this rig has no ground).
/// For each tick from 6 to 6 + 3 T: the `Empty` reports, whether the beats came at the cadence, whether the crates
/// are awake, and whether the tick is a beat.
fn player_run(kind: NodeKind, player: bool) -> Vec<(u64, usize, bool, [bool; 2], bool)> {
    let mut rig = parented_on(kind);
    let file = TestFile::instant();
    rig.world
        .insert_resource(RealmStore(Some(Box::new(file.clone()))));
    rig.world.resource_mut::<StubConfig>().dormant_after_ticks = DWELL;
    let cfg = rig.world.resource::<StubConfig>().clone();
    if player {
        let _ = rig.attach();
    }
    for t in 2..=4 {
        let _ = tick_at(&mut rig, t);
    }
    let crates = [debris(3), debris(4)];
    {
        let mut owned = rig.world.resource_mut::<OwnedTransients>();
        for (i, thing) in crates.iter().enumerate() {
            let pose = StampedPose::at_rest(
                cfg.frame,
                DVec3::new(500.0 + 10.0 * i as f64, 0.0, 0.0),
                UniverseTick(PLAYER_EPOCH + 5),
            );
            owned.0.insert(
                *thing,
                Transient {
                    pose,
                    anchor_fence: Fence(1),
                    status: TransientStatus::Held { outbound: None },
                    prev_at: pose.universe_tick,
                    prev_offset: pose.pos,
                    stay: GENESIS_STAY,
                },
            );
            owned.rest(*thing, first_ground([1]));
        }
    }
    let _ = tick_at(&mut rig, 5);
    (6..=6 + 3 * T)
        .map(|t| {
            let sent = tick_at(&mut rig, t);
            let beats = child_live_bits(&sent)
                .iter()
                .filter(|(to, _)| *to == OCCUPIED_PARENT)
                .count();
            let still = rig.world.resource::<OwnedTransients>().still();
            let is_beat = is_a_beat(&rig.world);
            (
                t,
                empties(&sent),
                beats == usize::from(is_beat),
                [still.is_awake(&crates[0]), still.is_awake(&crates[1])],
                is_beat,
            )
        })
        .collect()
}

/// ★ G-PLAYER-STAYS (ruling PH52's second message; the step 1 plan's §3.83 items 7 and 11; written before its run), on
/// both shard kinds. A player with no input for 3 T beside two crates at rest: the crates go dormant at rest + T, and
/// the realm sends no `Empty` at any tick and a beat at each tick of the cadence. Its control, the same run with no
/// player: the realm reports `Empty` at rest + T and at each beat behind it. Predicted: the gate PASSES on F5's build and after
/// PH52's (a guard); the control FAILS on F5's build (the crates never go dormant) and PASSES after PH52's.
#[test]
fn g_player_stays_a_player_keeps_its_realm_occupied_beside_dormant_crates() {
    for kind in [system_kind(), planet_kind()] {
        let with = player_run(kind, true);
        let without = player_run(kind, false);
        println!("G-PLAYER-STAYS, {kind:?}: with the player {with:?}; with no player {without:?}");
        for (t, empty, beat_on_cadence, awake, _) in &with {
            let dormant = *t >= 5 + T;
            assert_eq!(
                (*empty, *beat_on_cadence, *awake),
                (0, true, [!dormant, !dormant]),
                "{kind:?}, tick {t}: no Empty, the beat on the cadence, the crates dormant from rest + T"
            );
        }
        for (t, empty, _, awake, is_beat) in &without {
            let dormant = *t >= 5 + T;
            let says_so = (*t == 5 + T) | (dormant & is_beat);
            assert_eq!(
                (*empty, *awake),
                (usize::from(says_so), [!dormant, !dormant]),
                "{kind:?}, tick {t}: with no player, Empty from rest + T (the control)"
            );
        }
    }
}

/// A row of a crate at rest over patch 1 on the home planet's floor, stamped 50 ticks before the grant.
fn row_of(thing: EntityId) -> StoredRest {
    StoredRest {
        thing,
        pose: StampedPose::at_rest(
            config().frame,
            DVec3::X * HOME_LEVEL_M,
            UniverseTick(GRANT_TICK - 50),
        ),
        stay: GENESIS_STAY,
        patches: first_ground([1]),
    }
}

/// ★ G-DORMANT-UNREADABLE (ruling PH52; the step 1 plan's §3.83 items 6 and 11; written before its run), on both shard
/// kinds. A row of bad bytes beside a good row: the good row's crate comes back, dormant, at its place; the bad row's
/// thing does not; the bad row stays in the store as it was; one row is counted unreadable. Exact. Predicted: FAILS on
/// F5's build, PASSES after PH52's build.
#[test]
fn g_dormant_unreadable_a_row_of_bad_bytes_is_kept_and_counted() {
    for kind in [system_kind(), planet_kind()] {
        let file = TestFile::instant();
        let good = row_of(debris(1));
        file.write_durable(rest_key(debris(1)), encode_rest(&good));
        file.write_durable(rest_key(debris(2)), vec![0xFF; 7]);
        let rig = LooseRig::booted(kind, home_regions(), armed(&file));
        let back = at_rest(&rig, debris(1));
        let still = rig.rig.world.resource::<OwnedTransients>().still();
        assert_eq!(
            (back.0, back.1, back.2, back.5),
            (good.pose, good.stay, good.patches.clone(), false),
            "{kind:?}: the good row's crate is back, dormant"
        );
        assert_eq!(
            still.get(&debris(2)),
            None,
            "{kind:?}: the bad row plants nothing"
        );
        assert_eq!(
            file.get(&rest_key(debris(2))).map(|b| b.to_vec()),
            Some(vec![0xFF; 7]),
            "{kind:?}: the bad row stays in the store"
        );
        assert_eq!(
            (
                rig.stats().rest_rows_restored,
                rig.stats().rest_rows_unreadable
            ),
            (1, 1),
            "{kind:?}: one row read, one row unreadable"
        );
    }
}

/// ★ G-DORMANT-RESTORE-SKIP (★ ADDED by the build, before its run; ruling PH52; the step 1 plan's §3.83 item 6): a row
/// whose thing the book holds already plants nothing, and it is counted. Before the clock syncs, the book holds crate
/// 1's moving copy and crate 2 at rest at another place; the file holds a row of each. At the sync both rows are
/// skipped, and each crate stays as the book holds it. On both shard kinds. Predicted: FAILS on F5's build (no count),
/// PASSES after PH52's build. ★ RESTATED (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4): crate 1's moving copy is of
/// another stay than its row. In the row's own stay the row is right (G-FOLLOWS 5).
#[test]
fn g_dormant_restore_skip_a_row_of_a_thing_the_book_holds_plants_nothing() {
    for kind in [system_kind(), planet_kind()] {
        let file = TestFile::instant();
        for n in [1, 2] {
            file.write_durable(rest_key(debris(n)), encode_rest(&row_of(debris(n))));
        }
        let boot = Boot {
            synced: false,
            ..armed(&file)
        };
        let mut rig = LooseRig::booted(kind, home_regions(), boot);
        rig.let_go(debris(1), DVec3::Y * (HOME_LEVEL_M + 100.0), GRANT_TICK);
        let mut owned = rig.rig.world.resource_mut::<OwnedTransients>();
        owned.0.restay(debris(1), TransferId(0x0051_9E05));
        rig.let_go(debris(2), DVec3::Z * HOME_LEVEL_M, GRANT_TICK);
        rig.rig
            .world
            .resource_mut::<OwnedTransients>()
            .rest(debris(2), first_ground([3]));
        rig.rig.world.resource_mut::<ClockSample>().synced = true;
        let _ = rig.tick(GRANT_TICK + 1);
        let stats = rig.stats();
        assert_eq!(
            (stats.rest_rows_restored, stats.rest_rows_restore_skipped),
            (0, 2),
            "{kind:?}: both rows skipped"
        );
        assert!(
            rig.moving_pose(debris(1)).is_some(),
            "{kind:?}: crate 1 moves"
        );
        assert_eq!(
            rig.still_pose(debris(2)).map(|p| p.pos),
            Some(
                StampedPose::at_rest(
                    config().frame,
                    DVec3::Z * HOME_LEVEL_M,
                    UniverseTick(GRANT_TICK)
                )
                .pos
            ),
            "{kind:?}: crate 2 rests where the book put it"
        );
    }
}

/// ★ G-DORMANT-COUNT (ruling PH52; the step 1 plan's §3.83 items 3 and 11; written before its run), on both shard
/// kinds: the steps of G-INDEX-DEST (an adopt, a promote, a rest, a wake, a rest again, a change of stay by rule E-2, a
/// departure by a wake, a release and a retire, an adopt and its discard, an adopt and the realm's self-fence) with the
/// dwell armed on a file. At the end of each tick the store's rows are the book's things at rest, each with its pose,
/// its stay and its patches. Exact. Predicted: FAILS on F5's build (no row at the first rest), PASSES after PH52's.
#[test]
fn g_dormant_count_the_stores_rows_are_the_books_things_at_rest_at_each_tick() {
    for kind in [system_kind(), planet_kind()] {
        let file = TestFile::instant();
        let mut rig = LooseRig::booted(kind, home_regions(), armed(&file));
        rig.rows_of = Some(file.clone());
        index_run_on(&mut rig);
        let stats = rig.stats();
        println!(
            "G-DORMANT-COUNT, {kind:?}: puts {}, deletes {}, commits {}",
            stats.rest_rows_put, stats.rest_rows_deleted, stats.rest_rows_commits
        );
        assert_eq!(
            (stats.rest_rows_put, stats.rest_rows_deleted),
            (3, 2),
            "{kind:?}: two rests and a change of stay put a row; two wakes delete one"
        );
    }
}

/// The middle of three readings, and their spread.
fn middle_of_three(mut runs: [f64; 3]) -> (f64, f64) {
    runs.sort_by(f64::total_cmp);
    (runs[1], runs[2] - runs[0])
}

/// ★ G-DORMANT-PARKED (ruling PH52; the step 1 plan's §3.83 item 11: a reading, not a gate; its prediction written
/// there before the run). G-PARKED's realm with a file and the dwell armed: 10 000 crates at rest beside 0, 1, 10 and
/// 100 parked hulls, every crate dormant after its dwell. For each count: the whole tick, the containment's scan alone,
/// the fold alone and the rows' module alone; three runs of 1 000 ticks, the median tick of each, and the middle run is
/// the reading. Asserted before the readings: every crate rests and none is awake. Predicted: within twice the trial of
/// form 2, 2 to 50 µs a tick at 0 to 100 hulls. `cargo test --release -p vd-sim --lib g_dormant_parked -- --ignored
/// --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_dormant_parked_the_tick_with_ten_thousand_dormant_crates_beside_parked_hulls() {
    let n = 10_000_usize;
    let ups = spread(n);
    for hulls in [0_usize, 1, 10, 100] {
        let (mut rig, last) =
            parked_hulls_booted(&ups, hulls, system_kind(), armed(&TestFile::instant()));
        let rested = rest_crates(&mut rig, &ups, last);
        let mut now = rested;
        while rig
            .rig
            .world
            .resource::<OwnedTransients>()
            .still()
            .any_awake()
        {
            now += 1;
            let _ = rig.tick(now);
            assert!(now < rested + T + 500, "every crate goes dormant");
        }
        let (awake, dormant) = (
            rig.rig
                .world
                .resource::<OwnedTransients>()
                .still()
                .awake_count(),
            rig.stats().things_gone_dormant,
        );
        println!(
            "G-DORMANT-PARKED, {hulls} parked hulls: the crates rested by tick {rested}, every one dormant at tick \
             {now}; {dormant} went dormant"
        );
        assert_eq!(
            (rig.counts(), awake, dormant),
            ((0, n), 0, n as u64),
            "every crate rests, and none is awake"
        );
        let (mut scan, mut fold, mut rows) = (
            Schedule::default(),
            Schedule::default(),
            Schedule::default(),
        );
        scan.add_systems(crate::stub::containment::evaluate_realm_boundaries);
        fold.add_systems(crate::stub::aoi::evaluate_realm_aoi);
        rows.add_systems(crate::stub::rest_rows::keep_rest_rows);
        let mut from = now + 1;
        for (part, alone) in [
            ("the whole tick", None),
            ("the containment's scan alone", Some(scan)),
            ("the fold alone", Some(fold)),
            ("the rows' module alone", Some(rows)),
        ] {
            let (middle, spread, next) = three_runs(&mut rig, from, 1_000, alone);
            from = next;
            println!(
                "G-DORMANT-PARKED, {n} dormant crates and {hulls} parked hulls: {part} {middle:.2} µs (the spread \
                 {spread:.2} µs; 1 000 ticks a run)"
            );
        }
    }
}

/// G-DORMANT-BURST's rig: the home planet's realm with a file and the dwell armed, and a crate at each of `ups` rested
/// by the book's own call at [`GRANT_TICK`] (their rows not yet written); the file.
fn burst_rig(ups: &[DVec3]) -> (LooseRig, TestFile) {
    let file = TestFile::instant();
    let mut rig = LooseRig::booted(system_kind(), home_regions(), armed(&file));
    for (i, up) in ups.iter().enumerate() {
        rig.let_go(debris(i as u32), *up * HOME_LEVEL_M, GRANT_TICK);
    }
    {
        let mut owned = rig.rig.world.resource_mut::<OwnedTransients>();
        for (i, up) in ups.iter().enumerate() {
            owned.rest(debris(i as u32), first_ground([Ball::patch(*up)]));
        }
    }
    (rig, file)
}

/// ★ G-DORMANT-BURST (ruling PH52; the step 1 plan's §3.83 items 9 and 11: a reading, not a gate; its prediction
/// written there before the run). 10 000 crates rest in one tick by the book's own call, on the home planet's realm
/// with a file (the test file, in memory) and the dwell armed. The tick that drains their rests, once: the whole tick
/// (the fold reads the 10 000 awake crates, as in F5's build), and the rows' module alone (10 000 rows encoded and
/// staged, one commit). Three fresh rigs for each; the middle one is the reading. Asserted after each run: the file
/// holds the 10 000 rows. Predicted: 5 to 50 ms for that tick, once. The test file keeps its rows in memory, so the
/// disk's own write is not in the reading. `cargo test --release -p vd-sim --lib g_dormant_burst -- --ignored
/// --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_dormant_burst_the_tick_in_which_ten_thousand_crates_rest() {
    let n = 10_000_usize;
    let ups = spread(n);
    let whole: [f64; 3] = std::array::from_fn(|_| {
        let (mut rig, file) = burst_rig(&ups);
        let took = timed_for(&mut rig, GRANT_TICK + 1, 1, |rig: &mut Rig| {
            rig.schedule.run(&mut rig.world)
        });
        assert_eq!(
            file.scan(&rest_prefix()).len(),
            n,
            "the file holds every row"
        );
        took
    });
    let alone: [f64; 3] = std::array::from_fn(|_| {
        let (mut rig, file) = burst_rig(&ups);
        // A schedule serves the one world that it first ran on, so each fresh rig has its own.
        let mut rows = Schedule::default();
        rows.add_systems(crate::stub::rest_rows::keep_rest_rows);
        let took = timed_for(&mut rig, GRANT_TICK + 1, 1, |rig: &mut Rig| {
            rows.run(&mut rig.world)
        });
        assert_eq!(
            (file.scan(&rest_prefix()).len(), file.commits()),
            (n, 1),
            "the module wrote every row in one commit"
        );
        took
    });
    for (part, runs) in [("the whole tick", whole), ("the rows' module alone", alone)] {
        let (middle, spread) = middle_of_three(runs);
        println!(
            "G-DORMANT-BURST, {n} crates rest in one tick: {part} {:.2} ms (the spread {:.2} ms; three fresh rigs)",
            middle / 1_000.0,
            spread / 1_000.0
        );
    }
}

/// G-DORMANT-BOOT's rig: a file with a row of a crate at rest at each of `ups`, each stamped 50 ticks before the grant
/// (each dwell ended), and a shard booted on it, its clock not yet synced; the file.
fn boot_rig(ups: &[DVec3]) -> (LooseRig, TestFile) {
    let file = TestFile::instant();
    for (i, up) in ups.iter().enumerate() {
        let row = StoredRest {
            thing: debris(i as u32),
            pose: StampedPose::at_rest(
                config().frame,
                *up * HOME_LEVEL_M,
                UniverseTick(GRANT_TICK - 50),
            ),
            stay: GENESIS_STAY,
            patches: first_ground([Ball::patch(*up)]),
        };
        file.write_durable(rest_key(row.thing), encode_rest(&row));
    }
    let boot = Boot {
        synced: false,
        ..armed(&file)
    };
    let mut rig = LooseRig::booted(system_kind(), home_regions(), boot);
    rig.rig.world.resource_mut::<ClockSample>().synced = true;
    (rig, file)
}

/// ★ G-DORMANT-BOOT (ruling PH52; the step 1 plan's §3.83 items 6, 9 and 11: a reading, not a gate; its prediction
/// written there before the run). A file with 10 000 rows of crates at rest, each dwell ended; a shard boots on it, and
/// its clock syncs. The tick that reads the rows, once: the whole tick, and the boot's read alone followed by the rows'
/// module alone (the 10 000 dwells end, one commit proves the rows, each crate goes dormant). Three fresh rigs for
/// each; the middle one is the reading. Asserted after each run: 10 000 crates read, none awake, one commit. Predicted:
/// 5 to 50 ms, once. `cargo test --release -p vd-sim --lib g_dormant_boot -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_dormant_boot_the_tick_that_reads_ten_thousand_rows() {
    let n = 10_000_usize;
    let ups = spread(n);
    let check = |rig: &LooseRig, file: &TestFile| {
        let still = rig.rig.world.resource::<OwnedTransients>().still();
        assert_eq!(
            (
                still.len(),
                still.awake_count(),
                rig.stats().rest_rows_restored,
                file.commits()
            ),
            (n, 0, n as u64, 1),
            "every crate read, none awake, one commit"
        );
    };
    let whole: [f64; 3] = std::array::from_fn(|_| {
        let (mut rig, file) = boot_rig(&ups);
        let took = timed_for(&mut rig, GRANT_TICK + 1, 1, |rig: &mut Rig| {
            rig.schedule.run(&mut rig.world)
        });
        check(&rig, &file);
        took
    });
    let (mut read_alone, mut rows_alone) = ([0.0; 3], [0.0; 3]);
    for k in 0..3 {
        let (mut rig, file) = boot_rig(&ups);
        // A schedule serves the one world that it first ran on, so each fresh rig has its own.
        let (mut read, mut rows) = (Schedule::default(), Schedule::default());
        read.add_systems(crate::stub::rest_rows::restore_things_at_rest);
        rows.add_systems(crate::stub::rest_rows::keep_rest_rows);
        read_alone[k] = timed_for(&mut rig, GRANT_TICK + 1, 1, |rig: &mut Rig| {
            read.run(&mut rig.world)
        });
        rows_alone[k] = timed_for(&mut rig, GRANT_TICK + 1, 1, |rig: &mut Rig| {
            rows.run(&mut rig.world)
        });
        check(&rig, &file);
    }
    for (part, runs) in [
        ("the whole tick", whole),
        ("the boot's read alone", read_alone),
        ("the rows' module alone after it", rows_alone),
    ] {
        let (middle, spread) = middle_of_three(runs);
        println!(
            "G-DORMANT-BOOT, {n} rows: {part} {:.2} ms (the spread {:.2} ms; three fresh rigs)",
            middle / 1_000.0,
            spread / 1_000.0
        );
    }
}

/// ★ THE DWELL's LENGTH (ruling PH52; the step 1 plan's §3.83 item 8): the larger of the rows' life W and 60 s at the
/// tick, 0 where W is 0. Example: W = 256 ticks at 50 Hz gives 3 000 ticks.
#[test]
fn the_dwell_is_the_larger_of_the_rows_life_and_sixty_seconds() {
    assert_eq!(
        [
            derive_dormant_after_ticks(0, 0.02),
            derive_dormant_after_ticks(256, 0.02),
            derive_dormant_after_ticks(256, 0.05),
            derive_dormant_after_ticks(5_000, 0.02),
            derive_dormant_after_ticks(1, 0.02),
        ],
        [0, 3_000, 1_200, 5_000, 3_000]
    );
}

/// ★ THE BOOK's LOG AND ITS STATES (ruling PH52; the step 1 plan's §3.83 items 2, 3 and 5), by its own calls: a change
/// of stay after a rest stays a rest, a rest after a departure is a rest, a departure after a rest is a departure; a
/// plant logs nothing, refuses a thing that rests already and plants a thing awake (★ CORRECTED by the build, §3.84); a
/// thing goes dormant once; the self-fence empties the log and starts the next life; a pin ends only with its own
/// batch, and a removal ends it.
#[test]
fn the_books_log_nets_each_things_changes_and_its_pins_end_with_their_batch() {
    let copy = |at: f64| {
        let pose = StampedPose::at_rest(config().frame, DVec3::X * at, UniverseTick(5));
        Transient {
            pose,
            anchor_fence: Fence(1),
            status: TransientStatus::Held { outbound: None },
            prev_at: pose.universe_tick,
            prev_offset: pose.pos,
            stay: GENESIS_STAY,
        }
    };
    let (a, b, c) = (debris(1), debris(2), debris(3));
    let mut owned = OwnedTransients::default();
    let still = &mut owned.1;
    still.rest(a, copy(1.0), first_ground([1]));
    still.restay(a, TransferId(7));
    still.rest(b, copy(2.0), first_ground([2]));
    let _ = still.remove(&b);
    still.rest(b, copy(3.0), first_ground([2]));
    still.rest(c, copy(4.0), first_ground([3]));
    assert_eq!(
        still.take_changes(),
        BTreeMap::from([
            (a, RowChange::Rested),
            (b, RowChange::Rested),
            (c, RowChange::Rested)
        ]),
        "a change of stay after a rest stays a rest; a rest after a departure is a rest"
    );
    let _ = still.remove(&c);
    still.restay(b, TransferId(8));
    still.restay(c, TransferId(9));
    assert_eq!(
        still.take_changes(),
        BTreeMap::from([(b, RowChange::Restayed), (c, RowChange::Left)]),
        "a change of stay alone; a departure; a change of stay of a thing that left changes nothing"
    );
    assert_eq!(
        (
            still.awake_count(),
            still.sleep(a),
            still.sleep(a),
            still.awake_count()
        ),
        (2, true, false, 1),
        "a thing goes dormant once"
    );
    assert_eq!(
        (
            still.walk_awake().map(|(e, _)| *e).collect::<Vec<_>>(),
            still.any_awake()
        ),
        (vec![b], true),
        "only the awake ones are walked"
    );
    assert!(
        !still.plant(a, copy(9.0), first_ground([9])),
        "a plant refuses a thing at rest"
    );
    assert!(
        still.plant(c, copy(5.0), first_ground([3])),
        "a plant of a thing that does not rest"
    );
    assert_eq!(
        (
            still.take_changes(),
            still.is_awake(&c),
            still.row_of(&c).map(|(t, p)| (t.pose, p.to_vec()))
        ),
        (
            BTreeMap::new(),
            true,
            Some((copy(5.0).pose, first_ground([3])))
        ),
        "a plant logs nothing, the planted thing is awake (★ CORRECTED by the build, §3.84), and the row is the \
         planted record"
    );
    let life = still.life();
    still.rest(c, copy(6.0), first_ground([3]));
    still.clear();
    assert_eq!(
        (
            still.take_changes(),
            still.any_awake(),
            still.life(),
            still.row_of(&a)
        ),
        (BTreeMap::new(), false, life + 1, None),
        "the self-fence empties the log and starts the next life"
    );
    let moving = &mut owned.0;
    let _ = moving.insert(a, copy(1.0));
    moving.pin(a, 5);
    moving.unpin(a, 4);
    assert_eq!(
        (moving.is_pinned(&a), moving.pins()),
        (true, 1),
        "another batch's proof keeps the pin"
    );
    moving.unpin(a, 5);
    assert_eq!(
        (moving.is_pinned(&a), moving.pins()),
        (false, 0),
        "its own batch's proof ends it"
    );
    moving.pin(a, 6);
    let _ = moving.remove(&a);
    assert_eq!(
        (moving.is_pinned(&a), moving.pins()),
        (false, 0),
        "a removal ends the pin"
    );
    moving.pin(b, 7);
    moving.clear();
    assert_eq!(moving.pins(), 0, "the self-fence ends every pin");
}
