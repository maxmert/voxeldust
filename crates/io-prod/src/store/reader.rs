//! ★ A READING HANDLE OF THE STORE, FOR THREADS BESIDE THE TICK (F8-17, ruling PH83; the step 1 plan's §3.127, rule (b)).
//!
//! WHY. A row that the machine does not hold in its memory costs the disk: 0.2 ms at the median and 2 ms at the worst (RUN), and a planet's
//! tick asks for up to a thousand of them. So other threads read a row first, and the tick finds it in the memory of the store's engine.
//!
//! - IT READS WHAT THE DISK HAS, as the store's own `get` does: a batch shows once it is written. It never writes.
//! - ★ IT NEVER HOLDS THE STORE OPEN. A job reads under a gate. The store shuts the gate before it closes, and waits for the jobs of that moment;
//!   from then on the handle answers "closed". A store that a thread held open is repaired at its next start: 14 minutes for the home planet's
//!   (RUN).
//! - A broken disk is an error that the job gives back, and never an empty answer. ★ The store's engine panics at some damaged pages: that is such an error
//!   too (rule (y)). A thread that died of it would say nothing, and what it was asked for would never come.
//!
//! **Example.** The home planet's shard ends while four threads read the ground of a valley. Each of them ends the row that it reads, the
//! store closes, and the next start opens it at once.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, PoisonError, RwLock};

use redb::{Database, ReadOnlyTable};

use super::{KV, StoreError};

/// ★ THE GATE OF A STORE: its open database, for as long as the store is open.
#[derive(Clone)]
pub(super) struct Gate(Arc<RwLock<Option<Arc<Database>>>>);

impl Gate {
    /// The gate of an open database.
    pub(super) fn of(db: &Arc<Database>) -> Gate {
        Gate(Arc::new(RwLock::new(Some(Arc::clone(db)))))
    }

    /// ★ THE GATE SHUTS: the jobs of this moment end first, and no later one reads.
    pub(super) fn shuts(&self) {
        let mut open = self.0.write().unwrap_or_else(PoisonError::into_inner);
        *open = None;
    }
}

/// ★ A READING HANDLE of a store (see the module's head). Each copy of it reads the same store.
#[derive(Clone)]
pub struct StoreReader(Gate);

impl std::fmt::Debug for StoreReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("StoreReader")
    }
}

impl StoreReader {
    pub(super) fn new(gate: &Gate) -> StoreReader {
        StoreReader(gate.clone())
    }

    /// What `job` makes of the rows as the disk has them now, all of one moment; `None` where the store is closed.
    ///
    /// # Errors
    /// The disk does not read, or the store's engine panics at a page of it.
    pub fn read<T>(
        &self,
        job: impl FnOnce(&Rows) -> Result<T, StoreError>,
    ) -> Result<Option<T>, StoreError> {
        let gate = self.0.0.read().unwrap_or_else(PoisonError::into_inner);
        let read = AssertUnwindSafe(|| {
            let rows = gate.as_deref().map(Rows::of).transpose()?;
            rows.as_ref().map(job).transpose()
        });
        catch_unwind(read).unwrap_or_else(|panic| Err(broken(said(&*panic))))
    }
}

/// What a panic said.
fn said(panic: &(dyn Any + Send)) -> &str {
    let text = panic.downcast_ref::<String>().map(String::as_str);
    let text = text.or_else(|| panic.downcast_ref::<&str>().copied());
    text.unwrap_or("the store's engine panicked")
}

/// The rows of a store at one moment.
pub struct Rows(ReadOnlyTable<&'static [u8], &'static [u8]>);

impl Rows {
    fn of(db: &Database) -> Result<Rows, StoreError> {
        let txn = db.begin_read().map_err(broken)?;
        txn.open_table(KV).map(Rows).map_err(broken)
    }

    /// ★ The row `key`, read into the memory of the store's engine: what `look` makes of it, and `None` where there is no such row.
    ///
    /// # Errors
    /// The disk does not read.
    pub fn row<T>(
        &self,
        key: &[u8],
        look: impl FnOnce(&[u8]) -> T,
    ) -> Result<Option<T>, StoreError> {
        let row = self.0.get(key).map_err(broken)?;
        Ok(row.map(|row| look(row.value())))
    }

    /// ★ The rows whose keys begin with `prefix`, in their order, each handed to `look`. It reads the very pages that the store's own `scan` of the
    /// prefix reads, and so one row behind them too: a tick that scans it next asks the disk for nothing.
    ///
    /// # Errors
    /// The disk does not read.
    pub fn scan(&self, prefix: &[u8], look: &mut dyn FnMut(&[u8])) -> Result<(), StoreError> {
        for row in self.0.range(prefix..).map_err(broken)? {
            let (key, row) = row.map_err(broken)?;
            if !key.value().starts_with(prefix) {
                break;
            }
            look(row.value());
        }
        Ok(())
    }
}

fn broken(error: impl std::fmt::Display) -> StoreError {
    StoreError::Txn(error.to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

    use vd_sim::io::{Store, bytes};

    use super::super::{RedbStore, StoreTuning, test_stamp};
    use super::*;

    const ROWS: u64 = 64;
    const ROW_BYTES: usize = 1 << 15;

    fn temp_path() -> PathBuf {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let next = NEXT.fetch_add(1, Ordering::Relaxed);
        std::env::temp_dir().join(format!("vd-reader-{}-{next}.redb", std::process::id()))
    }

    fn open(path: &PathBuf) -> RedbStore {
        let opened = RedbStore::open(path, StoreTuning::default(), test_stamp());
        opened.expect("a store").0
    }

    fn row(k: u64) -> Vec<u8> {
        vec![k as u8; ROW_BYTES]
    }

    /// A store with [`ROWS`] rows of 32 KB on the disk.
    fn filled(path: &PathBuf) -> RedbStore {
        let mut store = open(path);
        for k in 0..ROWS {
            store.put(&k.to_be_bytes(), &bytes(row(k)));
        }
        store.commit();
        store.flush();
        store
    }

    fn length(reader: &StoreReader, k: u64) -> Option<Option<usize>> {
        let read = reader.read(|rows| rows.row(&k.to_be_bytes(), <[u8]>::len));
        read.expect("the disk reads")
    }

    /// ★ G-READER-CLOSES 1 (F8-17; the step 1 plan's §3.127, rule (b)): a store closes while four threads read it, and they read on behind that. Each
    /// read is a whole row or says that the store is closed. The handles are still there, and the store opens again: its engine repairs
    /// nothing.
    ///
    /// **Example.** The home planet's shard ends while its readers warm the ground of a valley. The next start takes a second and not 14 minutes.
    #[test]
    fn g_reader_closes_a_store_that_is_read_closes_whole() {
        let path = temp_path();
        let store = filled(&path);
        let readers: Vec<StoreReader> = (0..4).map(|_| store.reader()).collect();
        let begins = Barrier::new(readers.len() + 1);
        let is_over = AtomicBool::new(false);
        let others = std::thread::scope(|scope| {
            let works = readers.iter().map(|reader| {
                let (begins, is_over) = (&begins, &is_over);
                scope.spawn(move || {
                    begins.wait();
                    let reads = (0..).take_while(|_: &u64| !is_over.load(Ordering::Relaxed));
                    let reads = reads.map(|k| length(reader, k % ROWS));
                    let other = |read: &Option<_>| !matches!(read, None | Some(Some(ROW_BYTES)));
                    reads.filter(other).count()
                })
            });
            let works: Vec<_> = works.collect();
            begins.wait();
            drop(store);
            is_over.store(true, Ordering::Relaxed);
            let others = works.into_iter().map(|work| work.join().expect("a reader"));
            others.sum::<usize>()
        });
        assert_eq!(others, 0, "a whole row, or closed");
        let after = length(&readers[0], 0);
        assert_eq!(after, None, "the handle says that the store is closed");
        let repairs = Arc::new(AtomicBool::new(false));
        let told = Arc::clone(&repairs);
        let again = redb::Builder::new()
            .set_repair_callback(move |_| told.store(true, Ordering::Relaxed))
            .open(&path);
        let again = again.map(|_| repairs.load(Ordering::Relaxed));
        assert_eq!(again.map_err(|e| e.to_string()), Ok(false), "no repair");
        let _ = std::fs::remove_file(&path);
    }

    /// ★ G-STORE-BROKEN (F8-17a, rule (y); the step 1 plan's §3.127; an independent reader ran it on the text before: the thread that read the page died in
    /// silence): A DAMAGED PAGE IS AN ERROR OF THE READ. A store is closed whole, and then one page of its file is nought. The store opens. Each read of the
    /// row on that page is an error, and so is a scan of it. A row of another page reads on, by the same handle.
    ///
    /// **Example.** The disk of the home planet's computer lost a block of a valley's tile. A pilot comes over the valley: the computer says so and ends,
    /// as at each other read that fails, and the operator sees it. Before, the valley was asked for and never came.
    ///
    /// PREDICTED before its run: PASSES; and with no catch the test itself panics.
    #[test]
    fn g_store_broken_a_damaged_page_is_an_error_of_the_read() {
        let path = temp_path();
        let key = b"the row on a damaged page";
        let mut store = filled(&path);
        store.put(key, &bytes(row(7)));
        store.commit();
        store.flush();
        drop(store);
        let mut file = std::fs::read(&path).expect("the store's file");
        // (A leaf page begins with the byte one, and with one row in it the row's bytes stand right behind its key.)
        let begins = [&key[..], &[7; 16]].concat();
        let mut rows = file.windows(begins.len());
        let at = rows.rposition(|bytes| bytes == begins).expect("the row");
        let page = at / 4_096 * 4_096;
        assert_eq!(file[page], 1, "the fixture: a leaf page");
        file[page..page + 4_096].fill(0);
        std::fs::write(&path, &file).expect("the damaged file");
        let store = open(&path);
        let reader = store.reader();
        for _ in 0..2 {
            let one = reader.read(|rows| rows.row(key, <[u8]>::len));
            let all = reader.read(|rows| rows.scan(key, &mut |_| {}));
            assert!(matches!(one, Err(StoreError::Txn(_))), "{one:?}");
            assert!(matches!(all, Err(StoreError::Txn(_))), "{all:?}");
            assert_eq!(length(&reader, 1), Some(Some(ROW_BYTES)), "another page");
        }
        drop(store);
        let _ = std::fs::remove_file(&path);
    }

    /// ★ G-READER-CLOSES 2: a handle reads what the store's own `get` and `scan` read: a row that is staged shows once its batch is written, one that is
    /// not there does not, and one that was deleted no more.
    #[test]
    fn g_reader_closes_a_handle_reads_what_the_store_reads() {
        let path = temp_path();
        let mut store = filled(&path);
        let reader = store.reader();
        let looks = |store: &RedbStore| {
            for prefix in [&[][..], &[0; 7], &[1]] {
                let mut rows = Vec::new();
                let read = reader.read(|r| r.scan(prefix, &mut |row| rows.push(row.to_vec())));
                assert_eq!(read.expect("the disk reads"), Some(()));
                let own = store.scan(prefix).into_iter();
                let own: Vec<Vec<u8>> = own.map(|(_, row)| row.to_vec()).collect();
                assert_eq!(rows, own);
            }
            [0, 1, ROWS].map(|k: u64| {
                let own = store.get(&k.to_be_bytes()).map(|row| row.len());
                assert_eq!(length(&reader, k), Some(own));
                own
            })
        };
        let before = [Some(ROW_BYTES), Some(ROW_BYTES), None];
        assert_eq!(looks(&store), before);
        store.put(&ROWS.to_be_bytes(), &bytes(vec![1; 7]));
        store.delete(&0_u64.to_be_bytes());
        assert_eq!(looks(&store), before, "staged");
        store.commit();
        store.flush();
        assert_eq!(looks(&store), [None, Some(ROW_BYTES), Some(7)], "written");
        drop(store);
        let _ = std::fs::remove_file(&path);
    }
}
