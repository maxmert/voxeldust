//! ★ THE SOLVE OFF THE TICK (the landform arc, slice 8c stage C4; 03 §5.3: "the solve does NOT run on
//! the shard's tick thread"). A shard is a tick loop; a minute of solving inside a tick is a realm
//! that stops answering its lane, which the peer book reads as a lost connection. So the solve runs
//! on a worker the composition root injects — INLINE in a Tier-A test, a thread in the binary — and
//! the tick loop polls it, exactly the seam the client's chunk workers use (ruling S7-6).
//!
//! The sim never sees the worker: it lives in the composition root, and what it produces is handed
//! to the store as rows and to the lane as tiles by the root's own hands. The BYTES the worker
//! produces do not depend on when it finishes, so nothing here touches determinism.
//!
//! **Example.** The rocky planet's shard boots for the first time, finds no artifact in its store,
//! and hands the solve to the worker. It keeps ticking; a client watching from orbit sees the
//! realm's look bag. Twenty-seven seconds later the worker answers; the shard writes the rows,
//! states its surface, and the tiles begin to flow.

use std::sync::Arc;

use vd_terrain::BodyDefinition;
use vd_terrain::artifact::Artifact;
use vd_terrain::par::Cores;
use vd_terrain::sea_wind::{SeaWind, SeasonRows};
use vd_terrain::solve::{Schedule, SolveWords};

/// What the worker is asked: a body and its charter's words.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SolveJob {
    pub body: BodyDefinition,
    pub words: SolveWords,
}

/// What the worker answers: the artifact, and the wall time it took in milliseconds (the number
/// the wake-ahead lead is measured against).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SolveDone {
    /// The solved world; `None` for a wind-only job (the world was already in the store).
    pub artifact: Option<Artifact>,
    /// ★ THE SEA'S WIND (ruling B109), computed by the same worker on the solved or stored world; `None` where it has
    /// none (`vd_terrain::sea_wind::blows`).
    pub wind: Option<SeaWind>,
    /// ★ EACH SEASON'S AIR BY LATITUDE (ruling B147), from the same run of the chain: the storms' season, server-private.
    pub rows: Option<SeasonRows>,
    /// ★ THE FAR SHARES (ruling B247 item 3): the fold of every node's ground on the world, the generator's record — after
    /// the climate it reads; `None` where the job folded none (no lattice, or a job that did not fold).
    pub far: Option<Vec<u8>>,
    pub millis: u64,
}

impl SolveDone {
    /// A job's answer: its world (if it solved one), the climate the chain gave on it, the wall time.
    #[must_use]
    pub fn of(
        artifact: Option<Artifact>,
        climate: Option<(SeaWind, SeasonRows)>,
        millis: u64,
    ) -> SolveDone {
        let (wind, rows) = climate.unzip();
        SolveDone {
            artifact,
            wind,
            rows,
            far: None,
            millis,
        }
    }

    /// The same answer with the far shares folded on `world` (the job's new world, or the stored one) after its climate.
    #[must_use]
    pub fn with_far(mut self, job: &SolveJob, world: &Artifact, cores: Cores) -> SolveDone {
        self.far = far_of(job, world, self.wind.as_ref(), cores);
        self
    }
}

/// ★ THE FAR SHARES of a world on the job's body (ruling B247 item 3): the generator's fold of every node's ground
/// (`vd_terrain::far_shares::fold_artifact`), the plants from the climate record `wind` where the body carries life, on
/// `cores` — the record's bytes. `None` where the body has no lattice.
#[must_use]
pub fn far_of(
    job: &SolveJob,
    artifact: &Artifact,
    wind: Option<&SeaWind>,
    cores: Cores,
) -> Option<Vec<u8>> {
    let lattice = job.body.macro_lattice()?;
    let words = vd_terrain::substance::SubstanceWords::of(&job.words);
    // ★ THE BARE ROCK BY THE RECORD (the world move's S5): the body's outcrop laws, read where the world holds the record.
    let laws = vd_terrain::structure::OutcropLaws::of(&job.body);
    vd_terrain::far_shares::fold_artifact(
        artifact,
        &lattice,
        words,
        wind,
        Some(&laws),
        cores.threads(),
    )
    .to_bytes()
}

/// ★ THE SEA'S WIND of a world on the job's body (ruling B109), and each season's air by latitude for its storms (B147):
/// the seasons' chain once on its ground, on `cores`.
#[must_use]
pub fn wind_of(job: &SolveJob, artifact: &Artifact, cores: Cores) -> Option<(SeaWind, SeasonRows)> {
    let lattice = job.body.macro_lattice()?;
    vd_terrain::sea_wind::climate_of(&job.body, &lattice, &job.words, artifact, cores.threads())
}

/// THE SOLVE, as the worker runs it: the full schedule, the climate over the final relief, the
/// artifact. `None` where the body has no lattice.
#[must_use]
pub fn run_solve(job: &SolveJob) -> Option<Artifact> {
    run_solve_on(job, Cores::default())
}

/// [`run_solve`] ON `cores` THREADS (ruling B64): the same artifact, byte for byte, on any number of them.
#[must_use]
pub fn run_solve_on(job: &SolveJob, cores: Cores) -> Option<Artifact> {
    // ★ THE CLIMATE THE SOLVE READ LAST OVER THE FINAL GROUND (ruling B101; before it, 2026-09-24, ruling B7 item 1, the
    // climate over the connected ocean): the seasons' chain on a body with air, the same sea the solve's own budget read,
    // so the artifact's climate bytes and its lakes agree.
    let solved = vd_terrain::solve::solve_full_with_on(
        &job.body,
        &job.words,
        Schedule::standard(job.words.age_yr),
        cores,
        vd_terrain::solve::SHIPPED_ACCOMMODATION,
    )?;
    let artifact = Artifact::of(
        &solved.state,
        &solved.facies,
        &solved.climate,
        job.words.water_km3 > 0,
    );
    // ★ THE ROCK RECORD (the world move's S2, B266): the column the shipped laws recorded, every tile's block, folded into
    // the digest and stored with the world — the outcrop's drawing, the fine solves' per-point rock and the fill read it.
    Some(match (&solved.column, job.body.macro_lattice()) {
        (Some(column), Some(lattice)) => artifact.with_structure(&lattice, column, cores.threads()),
        _ => artifact,
    })
}

/// The seam: start a solve, poll for its answer. ONE job at a time per worker.
pub trait ArtifactWorker: Send {
    /// Begin solving `job`, then its sea's wind; a job already running is refused (`false`).
    fn start(&mut self, job: SolveJob) -> bool;
    /// ★ Begin computing the sea's wind of `stored`, a world already in the store (ruling B109), then its far shares
    /// (ruling B247 item 3); refused like `start`.
    fn start_wind(&mut self, job: SolveJob, stored: Arc<Artifact>) -> bool;
    /// ★ Begin folding the far shares of `stored` alone (ruling B247 item 3), its climate record `wind` already held;
    /// refused like `start`.
    fn start_far(
        &mut self,
        job: SolveJob,
        stored: Arc<Artifact>,
        wind: Option<Arc<SeaWind>>,
    ) -> bool;
    /// The finished solve, once; `None` while it runs or when nothing was started. A body with no
    /// lattice answers `Some(None)`.
    fn poll(&mut self) -> Option<Option<SolveDone>>;
    /// Whether a job is running.
    fn busy(&self) -> bool;
}

/// The Tier-A worker: the solve runs at `start`, on the caller's thread.
#[derive(Default)]
pub struct InlineWorker {
    done: Option<Option<SolveDone>>,
    busy: bool,
}

impl ArtifactWorker for InlineWorker {
    fn start(&mut self, job: SolveJob) -> bool {
        if self.busy {
            return false;
        }
        self.busy = true;
        self.done = Some(run_solve(&job).map(|artifact| {
            let climate = wind_of(&job, &artifact, Cores::default());
            // ★ THE FAR SHARES after the climate they read (ruling B247 item 3).
            let far = far_of(
                &job,
                &artifact,
                climate.as_ref().map(|(w, _)| w),
                Cores::default(),
            );
            SolveDone {
                far,
                ..SolveDone::of(Some(artifact), climate, 0)
            }
        }));
        true
    }

    fn start_wind(&mut self, job: SolveJob, stored: Arc<Artifact>) -> bool {
        if self.busy {
            return false;
        }
        self.busy = true;
        self.done = Some(Some(
            SolveDone::of(None, wind_of(&job, &stored, Cores::default()), 0).with_far(
                &job,
                &stored,
                Cores::default(),
            ),
        ));
        true
    }

    fn start_far(
        &mut self,
        job: SolveJob,
        stored: Arc<Artifact>,
        wind: Option<Arc<SeaWind>>,
    ) -> bool {
        if self.busy {
            return false;
        }
        self.busy = true;
        self.done = Some(Some(SolveDone {
            far: far_of(&job, &stored, wind.as_deref(), Cores::default()),
            ..SolveDone::of(None, None, 0)
        }));
        true
    }

    fn poll(&mut self) -> Option<Option<SolveDone>> {
        let done = self.done.take();
        if done.is_some() {
            self.busy = false;
        }
        done
    }

    fn busy(&self) -> bool {
        self.busy
    }
}

/// The binary's worker: one thread per solve, the answer on a channel the tick loop drains; the solve's steps run on
/// the worker's share of the host's cores ([`ThreadedWorker::with_cores`], ruling B64).
#[derive(Default)]
pub struct ThreadedWorker {
    receiver: Option<crossbeam_channel::Receiver<Option<SolveDone>>>,
    cores: Cores,
}

impl ThreadedWorker {
    /// A worker whose solves use `cores` threads.
    #[must_use]
    pub fn with_cores(cores: Cores) -> ThreadedWorker {
        ThreadedWorker {
            receiver: None,
            cores,
        }
    }
}

impl ArtifactWorker for ThreadedWorker {
    fn start(&mut self, job: SolveJob) -> bool {
        if self.receiver.is_some() {
            return false;
        }
        let (sender, receiver) = crossbeam_channel::bounded(1);
        let cores = self.cores;
        std::thread::Builder::new()
            .name("artifact-solve".to_owned())
            .spawn(move || {
                // ★ BELOW THE TICK AND THE WINDOW (ruling B91): this thread and every helper of the solve's steps.
                vd_terrain::par::adopt_start_step(crate::thread_class::lower_to_solve_class);
                let started = std::time::Instant::now();
                let answer = run_solve_on(&job, cores).map(|artifact| {
                    let climate = wind_of(&job, &artifact, cores);
                    // ★ THE FAR SHARES after the climate they read (ruling B247 item 3).
                    let far = far_of(&job, &artifact, climate.as_ref().map(|(w, _)| w), cores);
                    SolveDone {
                        far,
                        ..SolveDone::of(
                            Some(artifact),
                            climate,
                            started.elapsed().as_millis() as u64,
                        )
                    }
                });
                // The receiver may be gone (the shard shut down mid-solve): nobody to answer.
                let _ = sender.send(answer);
            })
            .expect("a solve thread spawns");
        self.receiver = Some(receiver);
        true
    }

    fn start_wind(&mut self, job: SolveJob, stored: Arc<Artifact>) -> bool {
        if self.receiver.is_some() {
            return false;
        }
        let (sender, receiver) = crossbeam_channel::bounded(1);
        let cores = self.cores;
        std::thread::Builder::new()
            .name("sea-wind".to_owned())
            .spawn(move || {
                // ★ BELOW THE TICK AND THE WINDOW (ruling B91), as the solve's own thread.
                vd_terrain::par::adopt_start_step(crate::thread_class::lower_to_solve_class);
                let started = std::time::Instant::now();
                let answer = SolveDone::of(None, wind_of(&job, &stored, cores), 0)
                    .with_far(&job, &stored, cores);
                let answer = SolveDone {
                    millis: started.elapsed().as_millis() as u64,
                    ..answer
                };
                let _ = sender.send(Some(answer));
            })
            .expect("a wind thread spawns");
        self.receiver = Some(receiver);
        true
    }

    fn start_far(
        &mut self,
        job: SolveJob,
        stored: Arc<Artifact>,
        wind: Option<Arc<SeaWind>>,
    ) -> bool {
        if self.receiver.is_some() {
            return false;
        }
        let (sender, receiver) = crossbeam_channel::bounded(1);
        let cores = self.cores;
        std::thread::Builder::new()
            .name("far-shares".to_owned())
            .spawn(move || {
                // ★ BELOW THE TICK AND THE WINDOW (ruling B91), as the solve's own thread.
                vd_terrain::par::adopt_start_step(crate::thread_class::lower_to_solve_class);
                let started = std::time::Instant::now();
                let far = far_of(&job, &stored, wind.as_deref(), cores);
                let _ = sender.send(Some(SolveDone {
                    far,
                    ..SolveDone::of(None, None, started.elapsed().as_millis() as u64)
                }));
            })
            .expect("a far shares thread spawns");
        self.receiver = Some(receiver);
        true
    }

    fn poll(&mut self) -> Option<Option<SolveDone>> {
        let answer = match self.receiver.as_ref()?.try_recv() {
            Ok(answer) => answer,
            Err(crossbeam_channel::TryRecvError::Empty) => return None,
            // ★ A SOLVE THREAD THAT DIED (a panic in a step) dropped its sender: the solve ENDED with nothing, once.
            // Before ruling B91 this read "still running" for ever, which since B91 would keep the realm alive for
            // ever (a first solve that has not landed keeps its realm).
            Err(crossbeam_channel::TryRecvError::Disconnected) => None,
        };
        self.receiver = None;
        Some(answer)
    }

    fn busy(&self) -> bool {
        self.receiver.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_terrain::home::{home_moon, home_moon_solve_words};

    /// The inline worker solves the moon at `start`, answers once, and refuses a second job while
    /// the first stands unpolled; the threaded worker answers the same bytes on its own thread.
    #[test]
    fn both_workers_answer_the_moons_artifact() {
        let job = SolveJob {
            body: home_moon(),
            words: home_moon_solve_words(),
        };
        let mut inline = InlineWorker::default();
        assert!(!inline.busy());
        assert_eq!(inline.poll(), None);
        assert!(inline.start(job));
        assert!(inline.busy());
        assert!(!inline.start(job), "one job at a time");
        let first = inline.poll().expect("answered").expect("a lattice");
        assert_eq!(first.millis, 0);
        assert!(!inline.busy());
        assert_eq!(inline.poll(), None);
        let mut threaded = ThreadedWorker::default();
        assert_eq!(threaded.poll(), None);
        assert!(threaded.start(job));
        assert!(threaded.busy());
        assert!(!threaded.start(job));
        let mut answer = None;
        // A guard against a hung thread, never a speed gate: the moon's whole solve takes about 73 s in a debug build
        // on the 414-pass axis (ruling B56; MEASURED 2026-10-05 beside a loaded machine), twice the 214-pass axis's.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(600);
        while answer.is_none() && std::time::Instant::now() < deadline {
            answer = threaded.poll();
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let second = answer.expect("the thread answered").expect("a lattice");
        assert_eq!(second.artifact, first.artifact);
        assert!(!threaded.busy());
        assert_eq!(threaded.poll(), None);
    }

    /// ★ A SOLVE THREAD THAT DIED ENDS ITS SOLVE (ruling B91): its sender is gone, so the worker answers "nothing" once
    /// and is free — never "still running" for ever, which would keep the realm alive for ever.
    #[test]
    fn a_dead_solve_thread_ends_the_solve_with_nothing() {
        let (sender, receiver) = crossbeam_channel::bounded::<Option<SolveDone>>(1);
        drop(sender);
        let mut worker = ThreadedWorker {
            receiver: Some(receiver),
            cores: Cores::default(),
        };
        assert!(worker.busy());
        assert_eq!(worker.poll(), Some(None));
        assert!(!worker.busy());
        assert_eq!(worker.poll(), None);
    }
}
