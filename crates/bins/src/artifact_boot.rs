//! ★ THE ARTIFACT AT BOOT (the landform arc, slice 8c stage C4): what a shard does about its
//! planet's artifact when it starts — reads it from its own store, or solves it once on the worker
//! and writes it — and how the tick loop learns it is ready. The decisions live here, in the
//! composition root's library, so a test drives them on an in-memory store with the inline worker
//! and the shard binary is four lines.
//!
//! - A store with no head: the realm was never solved here — the worker starts.
//! - A head under ANOTHER WORLD TAG or another artifact version: another build's artifact — the
//!   worker starts and the rows are overwritten when it answers (the reason is logged).
//! - A head that agrees but rows that do not (a tile missing, a digest wrong): the store lies, and a
//!   store that lies REFUSES the boot — never a quiet re-solve over corrupt rows.
//! - No store at all (a test rig, a seeded-only shard): the worker solves and nothing is written.
//! - ★ A whole world's solve the run's control holds (`VD_WORLD_SOLVES`, [`world_solve_held`]): the worker is never started,
//!   the realm holds no world and no work in hand, and its next start without the hold solves it.
//!
//! **Example.** The home planet's shard boots on a pod for the first time: no head, the worker
//! starts, the shard ticks and states its look; a minute later the worker answers, the rows are
//! written, and the surface is stated. It boots again after a crash: the head agrees, the tiles
//! are read, the surface is stated within the boot.

use std::sync::Arc;

use vd_sim::io::Store;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::Artifact;
use vd_terrain::macro_lattice::MacroLattice;
use vd_terrain::solve::SolveWords;

use crate::artifact_store::{
    read_artifact, read_far_shares, read_sea_wind, read_season_rows, read_words, stored_digest,
    words_digest, write_artifact, write_far_shares, write_sea_wind, write_season_rows, write_words,
};
use crate::artifact_worker::{ArtifactWorker, SolveJob};
use vd_terrain::sea_wind::{SeaWind, SeasonRows};

/// Why the worker was started, for the log.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SolveReason {
    /// No head in the store: never solved here.
    NeverSolved,
    /// A head from another world tag or artifact version.
    AnotherBuild,
    /// No store to read.
    NoStore,
    /// ★ The world is in the store but its sea's wind is not (ruling B109): the worker computes the wind alone.
    SeaWind,
    /// ★ The world in the store was solved from OTHER words than the body's told charter — or before the record of its
    /// words existed (ruling B141): solved again, for this body alone.
    OtherWords,
    /// ★ The world and its climate are in the store but its far shares are not, or were folded from other inputs (ruling
    /// B247 item 3): the worker folds them alone.
    FarShares,
}

/// ★ WHAT A JOB LANDED (ruling B109): its wall time, whether a new world landed with it (a solve) or only facts of the world
/// the store already held, and whether the world's climate came with it — every job's does but the far shares' fold's alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landed {
    pub millis: u64,
    pub new_artifact: bool,
    pub climate: bool,
}

/// ★ WHAT A WORLD SAYS OF ITSELF, worked out once in its shard's life (F8-17a, rule (h); ruling PH83; the step 1 plan's §3.127): each word is a pass over
/// every row. On the home planet the digest takes 0.1 s and the range 0.25 s, and the start of a planet's computer worked the one out nine
/// times and the other twice, on one tick (RUN).
///
/// **Example.** The computer of the home planet stops, and the next one starts. Some seconds later it hears its charter and reads its world, and a
/// second earlier than before the pilots who fly there have their ground again.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldFacts {
    pub digest: [u64; 2],
    /// The lowest and the highest ground that any column reads, whole metres over the body's radius (`Artifact::drawn_range_m`).
    pub drawn_m: (i32, i32),
}

impl WorldFacts {
    /// The facts of `artifact`, worked out here.
    #[must_use]
    pub fn of(artifact: &Artifact, lattice: &MacroLattice) -> WorldFacts {
        WorldFacts {
            digest: artifact.digest(),
            drawn_m: artifact.drawn_range_m(lattice),
        }
    }
}

/// The artifact's state on this shard.
pub struct ArtifactBoot {
    world_tag: u64,
    lattice: MacroLattice,
    /// The digest of the words this body is solved from (ruling B141), written beside a world that lands.
    words: u64,
    /// ★ THE WORDS' OWN (the rivers' laws, B341): the node law's words and the body's year, for the fine solves' seasons.
    solve_words: SolveWords,
    artifact: Option<Arc<Artifact>>,
    /// ★ What that world says of itself; `None` with no world.
    facts: Option<WorldFacts>,
    /// ★ THE SEA'S WIND (ruling B109), once computed or read; `None` while owed or where the world has none.
    wind: Option<Arc<SeaWind>>,
    /// ★ EACH SEASON'S AIR BY LATITUDE (ruling B147), once computed or read: the storms' season, server-private.
    rows: Option<Arc<SeasonRows>>,
    /// ★ THE FAR SHARES (ruling B247 item 3), the generator's record, once folded or read; `None` while owed.
    far: Option<Arc<Vec<u8>>>,
    /// Whether the job running folds the far shares alone (its answer leaves the climate held as it is).
    far_only: bool,
    worker: Box<dyn ArtifactWorker>,
    /// Why the worker runs, while it runs.
    pub solving: Option<SolveReason>,
    /// ★ Why the worker WOULD run, when the run's control holds the world's solve ([`world_solve_held`]).
    pub held: Option<SolveReason>,
}

/// ★ THE WORLD SOLVES' RUN CONTROL (2026-11-23; DEFERRED "PAUSED SHARDS OVERLOAD THE COORDINATOR": a far planet's first solve
/// was held by stopping its process, which filled its peers' queues within ~2 h). Unset, every body solves its world as the
/// product does; `held` (any word that names no seed) holds every whole world's solve; a comma list of planet seeds lets only
/// those solve. A held shard runs and answers its peers; it only never starts the solve. A run's control, never the product's;
/// the sea's wind and the far shares over a world already held are never held (seconds, and the world is in hand).
pub const WORLD_SOLVES_ENV: &str = "VD_WORLD_SOLVES";

/// Whether the run's control ([`WORLD_SOLVES_ENV`], read once) holds the whole-world solve of the planet `planet_seed`.
#[must_use]
pub fn world_solve_held(planet_seed: u64) -> bool {
    static RULE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    held_by(
        RULE.get_or_init(|| std::env::var(WORLD_SOLVES_ENV).ok())
            .as_deref(),
        planet_seed,
    )
}

/// The rule itself: no rule holds nothing; a rule holds every seed it does not list.
fn held_by(rule: Option<&str>, planet_seed: u64) -> bool {
    rule.is_some_and(|rule| {
        !rule
            .split(',')
            .any(|seed| seed.trim().parse::<u64>() == Ok(planet_seed))
    })
}

impl ArtifactBoot {
    /// ★ BEGIN: read the store, or start the worker. Refuses (with the store's own words) when the
    /// store holds rows that do not agree with their head.
    ///
    /// # Errors
    /// The store's artifact rows are present and wrong.
    pub fn begin(
        store: Option<&dyn Store>,
        world_tag: u64,
        body: &BodyDefinition,
        words: &SolveWords,
        worker: Box<dyn ArtifactWorker>,
    ) -> Result<ArtifactBoot, String> {
        Self::begin_held(store, world_tag, body, words, worker, false)
    }

    /// ★ BEGIN, with the run's control: as [`ArtifactBoot::begin`], but when `hold` is set a whole world's solve is never
    /// started — the boot holds no world and is not solving; [`ArtifactBoot::held`] says why it would have solved.
    ///
    /// # Errors
    /// The store's artifact rows are present and wrong (a held boot refuses them too).
    pub fn begin_held(
        store: Option<&dyn Store>,
        world_tag: u64,
        body: &BodyDefinition,
        words: &SolveWords,
        mut worker: Box<dyn ArtifactWorker>,
        hold: bool,
    ) -> Result<ArtifactBoot, String> {
        let lattice = body
            .macro_lattice()
            .ok_or("the body has no macro lattice")?;
        let digest = words_digest(words);
        let reason = match store {
            None => SolveReason::NoStore,
            Some(store) => match read_artifact(store, world_tag, &lattice) {
                Ok(Some(artifact)) if read_words(store) == Some(digest) => {
                    // ★ THE SEA'S WIND (ruling B109): read beside the world, or computed once by the worker when the world
                    // has one and the store does not hold it yet (a world solved before the wind was kept).
                    let artifact = Arc::new(artifact);
                    // (The digest is the head's word: the read has just proved it.)
                    let facts = WorldFacts {
                        digest: stored_digest(store).expect("the head was read"),
                        drawn_m: artifact.drawn_range_m(&lattice),
                    };
                    let wind = read_sea_wind(store, facts.digest).map(Arc::new);
                    // ★ B147 — and the season rows from the same chain: a world kept before them computes both again.
                    let rows = read_season_rows(store, facts.digest).map(Arc::new);
                    let owed = (wind.is_none() | rows.is_none())
                        & vd_terrain::sea_wind::blows(words, &artifact);
                    let job = SolveJob {
                        body: *body,
                        words: *words,
                    };
                    // ★ THE FAR SHARES (ruling B247 item 3): read where the store holds them folded from this world, its
                    // climate and this build's laws; else folded by the worker — with the wind when the wind is owed too.
                    let far = (!owed)
                        .then(|| {
                            let laws = vd_terrain::structure::OutcropLaws::of(body);
                            let input = vd_terrain::far_shares::input_of(
                                &artifact,
                                &lattice,
                                vd_terrain::substance::SubstanceWords::of(words),
                                wind.as_deref(),
                                Some(&laws),
                            );
                            read_far_shares(store, facts.digest, input)
                        })
                        .flatten()
                        .map(Arc::new);
                    let far_owed = !owed & far.is_none();
                    if owed {
                        let started = worker.start_wind(job, Arc::clone(&artifact));
                        debug_assert!(started, "a fresh worker starts");
                    } else if far_owed {
                        let started = worker.start_far(job, Arc::clone(&artifact), wind.clone());
                        debug_assert!(started, "a fresh worker starts");
                    }
                    return Ok(ArtifactBoot {
                        world_tag,
                        lattice,
                        words: digest,
                        solve_words: *words,
                        artifact: Some(artifact),
                        facts: Some(facts),
                        wind,
                        rows,
                        far,
                        far_only: far_owed,
                        worker,
                        solving: if owed {
                            Some(SolveReason::SeaWind)
                        } else {
                            far_owed.then_some(SolveReason::FarShares)
                        },
                        held: None,
                    });
                }
                // ★ B141: a world solved from other words — or stored before its words were recorded — solves again.
                Ok(Some(_)) => SolveReason::OtherWords,
                Ok(None) => SolveReason::NeverSolved,
                Err(reason) if reason.contains("world tag") || reason.contains("version") => {
                    SolveReason::AnotherBuild
                }
                Err(reason) => return Err(reason),
            },
        };
        let started = !hold
            && worker.start(SolveJob {
                body: *body,
                words: *words,
            });
        debug_assert!(started | hold, "a fresh worker starts");
        Ok(ArtifactBoot {
            world_tag,
            lattice,
            words: digest,
            solve_words: *words,
            artifact: None,
            facts: None,
            wind: None,
            rows: None,
            far: None,
            far_only: false,
            worker,
            solving: started.then_some(reason),
            held: hold.then_some(reason),
        })
    }

    /// ★ POLL, once a tick: when the worker answers, write the rows (if a store is here) and hold
    /// the artifact and its sea's wind. Returns what landed on the tick it lands.
    pub fn poll(&mut self, store: Option<&mut dyn Store>) -> Option<Landed> {
        let done = self.worker.poll()?;
        self.solving = None;
        let done = done?;
        let new_artifact = done.artifact.is_some();
        if let Some(artifact) = done.artifact {
            self.facts = Some(WorldFacts::of(&artifact, &self.lattice));
            self.artifact = Some(Arc::new(artifact));
        }
        let digest = self.facts.map(|facts| facts.digest);
        if let Some(store) = store {
            if new_artifact && let Some(artifact) = self.artifact.as_ref() {
                // ★ B141: the words it was solved from, staged first so the world's one commit carries them.
                write_words(store, self.words);
                write_artifact(store, self.world_tag, artifact);
            }
            if let (Some(wind), Some(digest)) = (done.wind.as_ref(), digest) {
                write_sea_wind(store, digest, wind);
            }
            if let (Some(rows), Some(digest)) = (done.rows.as_ref(), digest) {
                write_season_rows(store, digest, rows);
            }
            if let (Some(far), Some(digest)) = (done.far.as_ref(), digest) {
                write_far_shares(store, digest, far);
            }
            // ★ THE LANDING'S OWN COMMIT (2026-10-28, found by the climate record's version 4): the world's write commits
            // itself, but the sea's wind and the season rows were staged after it and nothing committed them — a wind
            // computed again over a world the store already held was lost at the shard's stop and computed once more at
            // every start, unless some other write (a fine tile's) happened to commit it first.
            store.commit();
        }
        // A fold alone leaves the climate it read as it is held.
        let climate = !std::mem::take(&mut self.far_only);
        if climate {
            self.wind = done.wind.map(Arc::new);
            self.rows = done.rows.map(Arc::new);
        }
        self.far = done.far.map(Arc::new);
        Some(Landed {
            millis: done.millis,
            new_artifact,
            climate,
        })
    }

    /// Each season's air by latitude, once it is here (ruling B147): the storms' season.
    #[must_use]
    pub fn season_rows(&self) -> Option<&Arc<SeasonRows>> {
        self.rows.as_ref()
    }

    /// ★ The far shares' record, once folded or read (ruling B247 item 3).
    #[must_use]
    pub fn far(&self) -> Option<&Arc<Vec<u8>>> {
        self.far.as_ref()
    }

    /// The sea's wind, once it is here (ruling B109).
    #[must_use]
    pub fn wind(&self) -> Option<&Arc<SeaWind>> {
        self.wind.as_ref()
    }

    /// The words this body is solved from (the rivers' laws read the node law's words and the year, B341).
    #[must_use]
    pub fn solve_words(&self) -> SolveWords {
        self.solve_words
    }

    /// The artifact, once it is here.
    #[must_use]
    pub fn artifact(&self) -> Option<&Arc<Artifact>> {
        self.artifact.as_ref()
    }

    /// ★ What the artifact says of itself, once it is here ([`WorldFacts`]).
    #[must_use]
    pub fn facts(&self) -> Option<WorldFacts> {
        self.facts
    }

    /// Whether the worker is still solving.
    #[must_use]
    pub fn solving(&self) -> bool {
        self.solving.is_some()
    }

    /// ★ Whether the worker folds the far shares alone (ruling B247 item 3): the artifact ship waits the few seconds the
    /// fold takes, so every gateway's first head already counts the far record's parts, and the coast's stream goes out
    /// once — a head served before them brings the whole stream a second time (`TileSource::revision`).
    #[must_use]
    pub fn far_owed(&self) -> bool {
        self.solving == Some(SolveReason::FarShares)
    }

    /// ★ Whether the world is held and its climate is still being computed (a store kept before this build's record): the
    /// ground is served as it is stored, and what reads the climate waits for it — the fine tiles' solves above all, whose
    /// channels carry each season's water (`crate::body_start::arm_climate`).
    #[must_use]
    pub fn climate_owed(&self) -> bool {
        self.solving == Some(SolveReason::SeaWind)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact_store::head_of;
    use crate::artifact_worker::InlineWorker;
    use vd_sim::io::mem::MemStore;
    use vd_sim::stub::built_store::{artifact_head_key, artifact_tile_key, encode_artifact_head};
    use vd_terrain::home::{home_moon, home_moon_solve_words};

    /// ★ THE FOUR BOOTS on the moon: a fresh store solves and writes; the next boot reads without a
    /// worker; another build's head is re-solved and overwritten; a corrupt store refuses; no store
    /// solves and writes nothing.
    #[test]
    fn a_shard_solves_once_then_reads_and_refuses_a_lying_store() {
        let moon = home_moon();
        let words = home_moon_solve_words();
        let mut store = MemStore::default();
        // 1. Fresh.
        let mut boot = ArtifactBoot::begin(
            Some(&store),
            7,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(boot.solving, Some(SolveReason::NeverSolved));
        assert!(boot.solving());
        assert!(boot.artifact().is_none());
        let landed = boot
            .poll(Some(&mut store))
            .expect("the inline worker answered");
        assert_eq!(
            landed,
            Landed {
                millis: 0,
                new_artifact: true,
                climate: true
            }
        );
        assert!(!boot.solving());
        let first = boot.artifact().expect("held").clone();
        assert_eq!(boot.poll(Some(&mut store)), None);
        // ★ (F8-17a, rule (h)) What each boot says of the world that it holds is what a pass over its rows says.
        let lattice = moon.macro_lattice().expect("a lattice");
        let facts = Some(WorldFacts::of(&first, &lattice));
        assert_eq!(boot.facts(), facts, "of a world that was solved here");
        // 2. The next boot reads.
        let again = ArtifactBoot::begin(
            Some(&store),
            7,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert!(!again.solving());
        assert_eq!(again.artifact().map(|a| a.as_ref()), Some(first.as_ref()));
        assert_eq!(again.facts(), facts, "of a stored one");
        // ★ THE FAR SHARES (ruling B247 item 3): folded with the first solve and read beside the world; a store that lost
        // them (or holds them folded from other inputs) folds them alone, the climate it holds untouched.
        let far = again.far().expect("the far shares are read").clone();
        assert_eq!(
            vd_terrain::far_shares::FarShares::head_of(&far).map(|(_, d, _)| d),
            Some(first.digest())
        );
        store.delete(&vd_sim::stub::built_store::far_shares_key(first.digest()));
        store.commit();
        let mut lost = ArtifactBoot::begin(
            Some(&store),
            7,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(lost.solving, Some(SolveReason::FarShares));
        assert!(lost.far_owed());
        assert!(!lost.climate_owed());
        assert!(lost.far().is_none());
        assert_eq!(
            lost.poll(Some(&mut store)),
            Some(Landed {
                millis: 0,
                new_artifact: false,
                climate: false
            })
        );
        assert_eq!(lost.far().map(|f| f.as_slice()), Some(far.as_slice()));
        assert!(!lost.solving());
        assert!(!lost.far_owed());
        assert!(
            crate::artifact_store::read_far_shares(
                &store,
                first.digest(),
                vd_terrain::far_shares::FarShares::head_of(&far)
                    .expect("a head")
                    .2
            )
            .is_some()
        );
        // ★ B141: told OTHER words (a tilt moved), the stored world is solved again; and a world stored before its words
        // were recorded is solved again too.
        let tilted = SolveWords {
            obliquity_cos_q1024: words.obliquity_cos_q1024.map(|c| c - 1),
            ..words
        };
        assert_ne!(
            crate::artifact_store::words_digest(&tilted),
            crate::artifact_store::words_digest(&words)
        );
        let other = ArtifactBoot::begin(
            Some(&store),
            7,
            &moon,
            &tilted,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(other.solving, Some(SolveReason::OtherWords));
        let mut unrecorded = MemStore::default();
        crate::artifact_store::write_artifact(&mut unrecorded, 7, &first);
        let old = ArtifactBoot::begin(
            Some(&unrecorded),
            7,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(old.solving, Some(SolveReason::OtherWords));
        assert_eq!(crate::artifact_store::read_words(&unrecorded), None);
        crate::artifact_store::write_words(&mut unrecorded, 7);
        unrecorded.commit();
        assert_eq!(crate::artifact_store::read_words(&unrecorded), Some(7));
        // 3. Another build's head: re-solved and overwritten.
        let mut other = ArtifactBoot::begin(
            Some(&store),
            8,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(other.solving, Some(SolveReason::AnotherBuild));
        assert_eq!(other.facts(), None, "no world is held");
        other.poll(Some(&mut store));
        assert_eq!(
            crate::artifact_store::read_artifact(
                &store,
                8,
                &moon.macro_lattice().expect("a lattice")
            )
            .expect("reads")
            .map(|a| a.digest()),
            Some(first.digest())
        );
        // A version from another build, likewise.
        let mut head = head_of(&first, 8);
        head.version += 1;
        store.put(&artifact_head_key(), &encode_artifact_head(&head).into());
        store.commit();
        let versioned = ArtifactBoot::begin(
            Some(&store),
            8,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        )
        .expect("begins");
        assert_eq!(versioned.solving, Some(SolveReason::AnotherBuild));
        // 4. A corrupt store: a tile removed under a good head refuses the boot.
        store.put(
            &artifact_head_key(),
            &encode_artifact_head(&head_of(&first, 8)).into(),
        );
        store.delete(&artifact_tile_key(0, 0, 0));
        store.commit();
        let refused = ArtifactBoot::begin(
            Some(&store),
            8,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
        );
        assert_eq!(
            refused.err().expect("refused"),
            "the stored artifact holds the rock record of 23 tiles of 24"
        );
        // 5. No store: solved, nothing written.
        let mut none =
            ArtifactBoot::begin(None, 7, &moon, &words, Box::new(InlineWorker::default()))
                .expect("begins");
        assert_eq!(none.solving, Some(SolveReason::NoStore));
        none.poll(None);
        assert!(none.artifact().is_some());
    }

    /// ★ THE RUN'S HOLD: a held fresh store starts no worker — no world, no work in hand, nothing written — and says why it
    /// would have solved; the rule holds every seed a list does not name, and nothing when unset.
    #[test]
    fn a_held_world_solve_never_starts_and_the_rule_names_who_may_solve() {
        let moon = home_moon();
        let words = home_moon_solve_words();
        let mut store = MemStore::default();
        let mut held = ArtifactBoot::begin_held(
            Some(&store),
            7,
            &moon,
            &words,
            Box::new(InlineWorker::default()),
            true,
        )
        .expect("begins");
        assert_eq!(held.solving, None);
        assert_eq!(held.held, Some(SolveReason::NeverSolved));
        assert_eq!(held.poll(Some(&mut store)), None);
        assert!(held.artifact().is_none());
        assert_eq!(
            read_artifact(&store, 7, &moon.macro_lattice().expect("a lattice")),
            Ok(None)
        );
        assert!(!held_by(None, 5));
        assert!(held_by(Some("held"), 5));
        assert!(!held_by(Some("4, 5"), 5));
        assert!(held_by(Some("4,6"), 5));
    }
}
