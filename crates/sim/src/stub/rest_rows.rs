//! ★ THE ROWS OF THE THINGS AT REST (ruling PH52; the step 1 plan's §3.83): a loose thing at rest has one row in its
//! realm's own store, from its rest until it leaves the book's second part. It stays AWAKE (an observer of the fold,
//! and its realm occupied) until its dwell has ended AND its row is proven on the disk; then it goes DORMANT. A boot
//! reads the rows back in one scan, so a dormant thing is there when its realm's shard starts again.
//!
//! Owns: the resource [`RestRows`] (the dwell's queue, the count of this module's commits, the rows that wait for their
//! proof, the pins' batches), the two systems [`keep_rest_rows`] and [`restore_things_at_rest`], and the dwell's
//! derivation ([`derive_dormant_after_ticks`]).
//!
//! Does NOT own: the book (`stub::loose_book`: the awake set, the log of changes, the pins), the law that rests and
//! wakes a thing (`stub::loose`), nor the row's codec (`stub::built_store`). It names no kind of thing and no state of
//! a thing: a row is the thing's record as it rested.
//!
//! ★ THE PROOF (§3.83 item 4). The production store's commit waits for the batch before it (block-on-prior), so the
//! rows of this module's commit k are on the disk when its commit k + 1 returns. This module counts its own commits in
//! each life of the book: a row in the batch of commit k is proven when the count passes k. A row read from the store
//! at a boot has batch 0, proven by this life's first commit (★ CORRECTED by the build, §3.84: after the boot's wait
//! the row is on the disk already, so that commit waits for nothing; it keeps the proof one rule). When a thing waits
//! for its proof, this module commits at that tick, with nothing staged if need be.
//!
//! ★ THE BOOT'S READ (★ ADDED by the build, §3.84). The production store's read sees only the batches that its writer
//! has written (`RedbStore::scan` opens a redb read transaction). So the boot first waits for every batch that the
//! shard committed (`Store::flush`): after a self-fence the lease can come back before the writer has written the last
//! batch, and the scan would miss its rows.
//!
//! **Example.** A crate rests on the home planet at tick 1 000: its row is staged and committed (commit 7). It stays
//! awake. At tick 4 000 its dwell ends, and this module commits again (commit 8), which returns when commit 7's batch
//! is on the disk; the crate goes dormant in that tick. The planet's shard dies at tick 9 000; at its next boot the
//! crate is read back, dormant, at its place.

use crate::runtime::ClockSample;
use crate::stub::built_store::{StoredRest, decode_rest, encode_rest, rest_key, rest_prefix};
use crate::stub::exterior::RealmStore;
use crate::stub::{
    MovingThings, OwnedTransients, RealmAuthority, RowChange, StillThings, StubConfig, StubStats,
    Transient, TransientStatus,
};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::collections::{BTreeMap, BTreeSet};
use vd_core::EntityId;

/// ★ THE DWELL's CLOCK TIME (ruling PH52; the step 1 plan's §3.83 item 8; the track's decision under PH30, NOT RULED):
/// the track's reading of the owner's "quite some time", 60 s of the universe's clock.
pub const DWELL_S: f64 = 60.0;

/// ★ THE DWELL T IN TICKS (PH52, item 8): the larger of the rows' life W (so no step of a thing's last hand-over can
/// come after its realm may stop) and [`DWELL_S`] at the tick `tick_dt_s`; 0 (disarmed) where W is 0. Example: W = 256
/// ticks at 0.02 s gives 3 000 ticks.
#[must_use]
pub fn derive_dormant_after_ticks(rows_life_ticks: u32, tick_dt_s: f64) -> u32 {
    let dwell = (DWELL_S / tick_dt_s).ceil() as u32;
    u32::from(rows_life_ticks > 0) * rows_life_ticks.max(dwell)
}

/// ★ THE MODULE's OWN STATE (ruling PH52; the step 1 plan's §3.83 items 3 to 6), for one life of the book: another life
/// (a self-fence) starts it again. No pass over it walks the things: each part is a queue or an index.
#[derive(Resource, Debug, Default)]
pub struct RestRows {
    /// The book's life this state belongs to ([`StillThings::life`]).
    life: u64,
    /// The commits this module made in this life: the rows of commit k are proven when this passes k.
    commits: u64,
    /// The dwell's queue: (the universe tick of the rest, the thing), the oldest first.
    dwell: BTreeSet<(u64, EntityId)>,
    /// Each queued thing's tick of rest, to take it off the queue when it leaves.
    dwell_at: BTreeMap<EntityId, u64>,
    /// The batch of each awake thing's newest row while it is armed; 0 = read from the store (proven at this life's
    /// first commit).
    row_batch: BTreeMap<EntityId, u64>,
    /// The things whose dwell ended and whose row waits for its proof: (its batch, the thing).
    waiting: BTreeSet<(u64, EntityId)>,
    /// The pins: (the batch of the wake's delete, the thing).
    pins: BTreeSet<(u64, EntityId)>,
}

impl RestRows {
    /// How many commits this module made in this life.
    #[must_use]
    pub fn commits(&self) -> u64 {
        self.commits
    }

    /// A new life of the book starts this state again (its rows are read at the next lease).
    fn follow(&mut self, life: u64) {
        if self.life != life {
            *self = RestRows {
                life,
                ..RestRows::default()
            };
        }
    }

    /// The thing leaves this module's queues (a wake, or a rest again).
    fn forget(&mut self, thing: EntityId) {
        if let Some(at) = self.dwell_at.remove(&thing) {
            self.dwell.remove(&(at, thing));
        }
        if let Some(batch) = self.row_batch.remove(&thing) {
            self.waiting.remove(&(batch, thing));
        }
    }

    /// The thing's dwell starts at the tick of its rest `at`, its row in the batch `batch`.
    fn dwell_from(&mut self, thing: EntityId, at: u64, batch: u64) {
        self.forget(thing);
        self.dwell.insert((at, thing));
        self.dwell_at.insert(thing, at);
        self.row_batch.insert(thing, batch);
    }

    /// A dwelling thing's newer row is in the batch `batch`, so its proof waits for that batch; a thing that does not
    /// dwell (dormant, or the dwell disarmed) only has its row rewritten. No proof waits here: each tick drains the
    /// book's changes before its dwells end, and each tick's last commit proves every proof that the tick queued.
    fn newer_row(&mut self, thing: EntityId, batch: u64) {
        if let Some(row) = self.row_batch.get_mut(&thing) {
            *row = batch;
        }
    }

    /// Each thing whose dwell ended by `now` (the dwell `t` > 0) waits for its row's proof.
    fn end_dwells(&mut self, now: u64, t: u64) {
        while let Some(&(at, thing)) = self.dwell.first() {
            if at.saturating_add(t) > now {
                break;
            }
            self.dwell.remove(&(at, thing));
            self.dwell_at.remove(&thing);
            let batch = self.row_batch.get(&thing).copied().unwrap_or(0);
            self.waiting.insert((batch, thing));
        }
    }

    /// Each waiting thing whose row is proven goes dormant, and each pin whose delete is proven ends.
    fn release(
        &mut self,
        still: &mut StillThings,
        moving: &mut MovingThings,
        stats: &mut StubStats,
    ) {
        // A batch k is proven when this module has made more than k commits in this life: batch 0 (read from the
        // store at the boot) at its first commit, which waits for every batch before it.
        let below = self.commits;
        while let Some(&(batch, thing)) = self.waiting.first() {
            if batch >= below {
                break;
            }
            self.waiting.remove(&(batch, thing));
            self.row_batch.remove(&thing);
            stats.things_gone_dormant += u64::from(still.sleep(thing));
        }
        while let Some(&(batch, thing)) = self.pins.first() {
            if batch >= below {
                break;
            }
            self.pins.remove(&(batch, thing));
            moving.unpin(thing, batch);
        }
    }
}

/// ★ THE ROWS FOLLOW THE REST (ruling PH52; the step 1 plan's §3.83 items 3 to 5), once a tick after the law's step and
/// before the fold:
/// 1. the book's changes since the last tick become puts (a rest, a change of stay) and deletes (a wake) — a woken
///    thing is pinned until its delete is proven;
/// 2. each thing whose dwell ended waits for its row's proof;
/// 3. one commit if anything was staged or anything waits for a proof;
/// 4. each proven thing goes dormant, and each proven pin ends.
///
/// With no store it writes nothing, and no thing goes dormant.
pub(crate) fn keep_rest_rows(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut store: ResMut<RealmStore>,
    mut owned: ResMut<OwnedTransients>,
    mut rows: ResMut<RestRows>,
    mut stats: ResMut<StubStats>,
) {
    let OwnedTransients(moving, still, _, _) = &mut *owned;
    rows.follow(still.life());
    let changes = still.take_changes();
    let Some(store) = store.0.as_deref_mut() else {
        return;
    };
    let t = u64::from(config.dormant_after_ticks);
    let armed = t > 0;
    let batch = rows.commits + 1;
    let staged = !changes.is_empty();
    for (thing, change) in changes {
        // A thing is in the book exactly when its net change is a rest or a change of stay: a departure after either
        // nets to `Left`, and a rest after a departure to `Rested`.
        match still.row_of(&thing) {
            None => {
                store.delete(&rest_key(thing));
                stats.rest_rows_deleted += 1;
                rows.forget(thing);
                moving.pin(thing, batch);
                rows.pins.insert((batch, thing));
            }
            Some((at_rest, patches)) => {
                let row = StoredRest {
                    thing,
                    pose: at_rest.pose,
                    stay: at_rest.stay,
                    patches: patches.to_vec(),
                };
                store.put(&rest_key(thing), &crate::io::bytes(encode_rest(&row)));
                stats.rest_rows_put += 1;
                if (change == RowChange::Rested) & armed {
                    rows.dwell_from(thing, at_rest.pose.universe_tick.0, batch);
                } else {
                    rows.newer_row(thing, batch);
                }
            }
        }
    }
    // The queue holds a thing only when the dwell is armed.
    rows.end_dwells(clock.universe_tick.0, t);
    rows.release(still, moving, &mut stats);
    if staged | !rows.waiting.is_empty() | !rows.pins.is_empty() {
        store.commit();
        rows.commits += 1;
        stats.rest_rows_commits += 1;
        rows.release(still, moving, &mut stats);
    }
}

/// ★ THE BOOT READS THE ROWS (ruling PH52; the step 1 plan's §3.83 item 6), before the law's step, at the first tick at
/// which the realm holds its lease (its clock synced: the schedule's gate) in each life of the book: first it waits for
/// every batch that the shard committed (★ ADDED by the build, §3.84: the store's read sees only the written batches,
/// and after a self-fence the last one may not be written yet), then ONE prefix scan of the family, and each row's
/// thing is planted at rest, held and settled, anchored at the realm's fence. Each planted thing is awake and continues
/// its dwell from the instant of its rest, its row in batch 0: a thing whose dwell ended by the universe's clock goes
/// dormant in the same tick at this life's first commit (★ CORRECTED by the build, §3.84). A row that does not decode
/// is kept, never planted, never defaulted, and counted; a thing that the book holds already is not planted again.
///
/// ★ THE FILE IS RIGHT ABOUT A THING THAT CAME TO REST HERE (F8-16c; ruling PH83; the step 1 plan's §3.126, rule C-4). The row names
/// the hand-over behind which the thing came to rest. A moving copy in that same stay came by a second batch of that hand-over, which
/// waited in the source's line while this computer started again. The copy goes, and the thing lies where it lay. (Before, the row
/// stayed in the file beside the copy: the thing was gone behind the copy's discard until the realm's next start, or it was there
/// twice behind that start.)
pub(crate) fn restore_things_at_rest(
    config: Res<StubConfig>,
    authority: Res<RealmAuthority>,
    mut store: ResMut<RealmStore>,
    mut owned: ResMut<OwnedTransients>,
    mut rows: ResMut<RestRows>,
    mut stats: ResMut<StubStats>,
) {
    let OwnedTransients(moving, still, _, _) = &mut *owned;
    rows.follow(still.life());
    let (Some(fence), Some(store), false) = (authority.0, store.0.as_deref_mut(), still.is_read())
    else {
        return;
    };
    still.reads_its_file();
    let armed = config.dormant_after_ticks > 0;
    // Every batch that the shard committed is written before the scan reads (the store's read sees only those).
    store.flush();
    for (_, bytes) in store.scan(&rest_prefix()) {
        let Ok(row) = decode_rest(&bytes) else {
            stats.rest_rows_unreadable += 1;
            continue;
        };
        let thing = Transient {
            pose: row.pose,
            anchor_fence: fence,
            status: TransientStatus::Held { outbound: None },
            prev_offset: row.pose.pos,
            prev_at: row.pose.universe_tick,
            stay: row.stay,
        };
        if moving.get(&row.thing).map(|copy| copy.stay) == Some(row.stay) {
            moving.remove(&row.thing);
            stats.rest_rows_over_a_late_copy += 1;
        }
        if moving.contains_key(&row.thing) {
            stats.rest_rows_restore_skipped += 1;
            continue;
        }
        if !still.plant(row.thing, thing, row.patches) {
            stats.rest_rows_restore_skipped += 1;
            continue;
        }
        stats.rest_rows_restored += 1;
        if armed {
            rows.dwell_from(row.thing, row.pose.universe_tick.0, 0);
        }
    }
}
