//! ★ THE PLAYER'S DISK CACHE (ruling B86 item 7: "the client keeps every finished level it received on its own disk,
//! keyed by the world version's input word and the tile; a new world version reads none of the old. On arrival the client
//! reads its disk first, and the shard never sends a piece the client holds").
//!
//! The cache stands beside the client's transport, outside the client's core: it reads the artifact parts the gateway
//! relays (`ServerControlMsg::ArtifactPart`, each one `BulkMsg`) as they pass and keeps them on disk; what it reads back
//! goes into the same stream, the same bytes into the same receiver, so the client holds them before the wire would have
//! brought them, and states the 128 m tiles it holds as it always does (`ClientControlMsg::FineHeld`), which the gateway
//! passes over.
//!
//! **What is read back, and when.** When a realm's head names an artifact the disk holds, its own parts (the pyramid, the
//! tiles, the coast, the lakes) follow the head at once: the gateway serves them whole to every session that
//! draws the realm. Its FINE TILES are read BY NEED, never all at once: the renderer states where its eyes stand on each
//! body (`vd_client::artifact_book::FineEye`), the cache names the tiles those eyes read by the one call the gateway and
//! the realm's shard make (`vd_terrain::artifact::fine_needs_of_head`: the 128 m ring first, then the 16 m level, each the
//! nearest first) and reads, within [`READ_BYTES_A_STEP`] a step, the records that bring each named tile to its level —
//! so a body visited once and seen far away later costs its far copies, not the whole of what the disk keeps for it.
//!
//! **The climate record is never kept** (2026-11-01, ruling B162): the planet's shard computes it from the stored world and
//! its laws, so a new law gives a new record under the SAME artifact's digest — kept by its bytes, every version's parts sat
//! in one directory and came back together at a head; a reader of the new version refused the old bytes and, its parts
//! already in, drew the clouds with no record (MEASURED: the record's version 8 never reached the client). It is a few
//! megabytes the wire brings at every login; parts of it kept by an older client are not read back either.
//!
//! **Nor is the far record** (ruling B398): the far lakes' list or the far ground, folded again by the shard under the same
//! input word — it comes with the wire at every login (5.5 MB on the home planet).
//!
//! **Nor are the far shares** (ruling B247 item 3): the coast stream's parts after the mask carry the shard's fold of every
//! node's ground, which, like the climate record, a new law folds again under the same digest — so only the mask's own
//! parts are kept, and the far record comes with the wire at every login (2.2 MB on the home planet).
//!
//! **What is kept, and how.** One directory per artifact: its digest and the two fine levels' input words
//! (`vd_terrain::fine::tile::input_word_of`), so a new world version, or a new version of the fine tiles' law, names a
//! directory nothing has written. In it, every part of the artifact but its head, one file a part named by its bytes'
//! digest, and every fine tile RECORD whole (its parts joined as the receiver joins them), one file named by its level,
//! its tile and its first level; a tile's records go back the coarsest first, each as one part, and each joins what the
//! receiver holds (`FineBook::insert_water_from`: a record reaching the coarsest level, or the finest held). Each file is
//! written whole under a temporary name and renamed, so a reader never meets half a file.
//!
//! **The far words' law.** A 128 m tile's far records carry its far words (ruling B399), which the shard makes again for a new law
//! (`vd_terrain::plants::far_words::FAR_WORDS_VERSION`) under the same input word: the directory's mark ([`words_mark`]) names the law
//! its far records were made by, and at a head under another one they are forgotten and asked of the wire again.
//!
//! **The wire's own records come first.** A record the wire is still bringing (some of its parts here, within
//! [`ASSEMBLY_HOLD_STEPS`]) holds its tile's reads back: a disk record landing between a wire record's parts would start
//! the receiver's assembly of that tile over and lose the wire's record.
//!
//! **The bound** is the player's own setting (`VD_FINE_CACHE_MB`; the default stated below, the owner's word owed): at the
//! start the oldest artifacts' directories leave until the cache is under it, and a run that fills it writes no more.
//!
//! **The plants' pieces** (rulings B386–B395; the plants' design §9a step 3): each piece of a 16 m tile's plants record
//! (`BulkMsg::PlantsPart` — its plane's levels and its standing trees) is kept whole as it passes, in the artifact's directory
//! under a name holding the realm's CLIMATE RECORD's digest and the plants' law version — a record is made from the climate the
//! shard computes, which a new law changes under the same artifact (the note above), so a new climate names files nothing has
//! written. They are read back BY NEED as the fine tiles are: each 16 m tile the eyes name, its plane at the level they read
//! (the coarser ones its folds) and its standing trees where an eye stands within their reach (the one call the gateway serves
//! them by, `vd_terrain::artifact::trees_within_of_head`), after the ground's own records in a step's budget. Nothing is read
//! before the climate record is whole this run.
//!
//! **Example.** The second login at the walker's stand: the home planet's head lands and its artifact follows from the
//! disk in the same step; the renderer's first eye names the 128 m ring and the 16 m tiles under it, and the disk brings
//! them, the nearest first, at 1 MiB a step — about five seconds for the stand's 100 MB — while the gateway, told the 128 m
//! tiles are held, sends none of them.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::{Path, PathBuf};

use vd_core::pose::RealmId;
use vd_terrain::fine::tile::{
    RUNON_FOLD_LO, carries_far_words, carries_runon_fold, owes_far_words, owes_runon_fold,
};
use vd_wire::channels::BulkMsg;

/// The 128 m level's number in a fine tile's name (`BulkMsg::FineTilePart::level`): the level whose records carry the run-on fold.
const L1_LEVEL: u8 = 1;

/// ★ THE STATED DEFAULT BOUND, in mebibytes (ruling B86 item 7: "its default asked at the build" — the owner's word owed):
/// two gibibytes, about twenty logins' worth of the walker's stand (~100 MB of tiles each).
pub const DEFAULT_CACHE_MB: u64 = 2_048;

/// ★ THE BYTES READ BACK A STEP: 1 MiB. MEASURED at the walker's stand's warm login: at 2 MiB a step the network
/// thread's steps ran 50–79 ms while the disk caught up (the 50 ms step at 20 Hz; the decode ~10 ms a MiB, the rest the
/// records' files and messages), so a cached body met mid-flight would have held the picture's positions back for
/// seconds; 1 MiB still reads four times the wire's stated pace (B86 item 8, ~5 MiB/s), and a warm login waits on its
/// builders, not its tiles (4 359 tiles in hand at 8 s).
pub const READ_BYTES_A_STEP: u64 = 1 << 20;

/// ★ HOW LONG A WIRE RECORD ON ITS WAY HOLDS ITS TILE'S READS BACK, in steps: 40 (two seconds at 20 Hz). The gateway sends
/// a record's parts back to back (a 440 KB record in 14 parts within a tenth of a second at the stated pace); an assembly
/// untouched this long was cut short and is not waited on.
pub const ASSEMBLY_HOLD_STEPS: u64 = 40;

/// ★ HOW FAR AN EYE MOVES BEFORE ITS NEEDS ARE NAMED AGAIN, in metres: 1 km, a sixteenth of a 16 m tile's side (8 km)
/// and a sixty-fourth of a 128 m tile's — the needs change at a tile's edge, so a kilometre never leaves a tile unnamed
/// for more than a sliver of it.
pub const REPLAN_M: f64 = 1_000.0;

/// ★ THE STEPS BETWEEN TWO NAMINGS AT MOST: 4 (a fifth of a second at 20 Hz). A naming costs the one call per level and
/// eye (MEASURED 0.7 ms at the stand, 10 ms at 600 km up), so a fast eye names its needs five times a second, never
/// every step.
pub const PLAN_EVERY_STEPS: u64 = 4;

/// Two eyes nearer than this, in metres, name the same tiles: the lead is named only past it.
const SAME_EYE_M: f64 = 100.0;

/// The fraction of the bound the start leaves the cache at, in percent: room for the run before it fills.
const START_FILL_PERCENT: u64 = 90;

/// A fine tile's name in the stream: its fine level, face and tile.
pub type FineTile = (u8, u8, u32, u32);

/// A fine tile's record on its way, by realm and tile: its parts by index and the step a part last came.
type Assembling = BTreeMap<(RealmId, FineTile), (Vec<Option<Vec<u8>>>, u64)>;

/// A plants piece on its way: its parts by index, by realm, tile and piece.
type PlantsJoining = BTreeMap<(RealmId, PlantsTile, u8), Vec<Option<Vec<u8>>>>;

/// What the cache did, for the client's log.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CacheCounts {
    /// Artifact parts read back at a head.
    pub parts_read: u64,
    /// Fine records read back by need.
    pub records_read: u64,
    /// Bytes read back.
    pub read_bytes: u64,
    /// Files written.
    pub written: u64,
    /// Bytes written.
    pub written_bytes: u64,
    /// Needs named, and the milliseconds the naming took.
    pub plans: u64,
    pub plan_ms: f64,
    /// Reads held back a step by a wire record on its way.
    pub held_back: u64,
    /// Plants' pieces read back by need.
    pub plants_read: u64,
}

/// ★ THE CACHE: where it lives, its bound, the bytes it holds, and what it knows of this run's stream.
#[derive(Debug)]
pub struct DiskCache {
    root: PathBuf,
    budget: u64,
    held_bytes: u64,
    /// The artifact each realm's head named last: its digest and its directory.
    heads: BTreeMap<RealmId, ([u64; 2], PathBuf)>,
    /// Each realm's lattice edge, by its last head: where its coast stream's mask ends and its far shares begin.
    edges: BTreeMap<RealmId, u32>,
    /// The directories whose parts were read back this run (a head stated again is not read twice).
    read: BTreeSet<PathBuf>,
    /// The files each directory holds, as names (read once per directory).
    names: BTreeMap<PathBuf, BTreeSet<String>>,
    /// The fine records the disk holds for each realm's artifact: each tile's first levels.
    records: BTreeMap<RealmId, BTreeMap<FineTile, BTreeSet<u8>>>,
    /// The finest first level the stream carried of each tile this run, from the wire or the disk.
    held: BTreeMap<(RealmId, FineTile), u8>,
    /// A fine tile's record on its way: its parts by index, keyed by realm, level and tile.
    assembling: Assembling,
    /// The needs to read, by realm, in order.
    planned: BTreeMap<RealmId, VecDeque<(FineTile, u8)>>,
    /// The eyes each realm's needs were last named at, and the step.
    planned_at: BTreeMap<RealmId, (Vec<[f64; 3]>, u64)>,
    step: u64,
    counts: CacheCounts,
    /// Each realm's climate record this run: each part's digest as it passes, and the whole record's once every part came.
    climate_parts: BTreeMap<RealmId, Vec<Option<u64>>>,
    climate: BTreeMap<RealmId, u64>,
    /// A plants piece on its way, by realm, tile and piece: its parts by index.
    plants_join: PlantsJoining,
    /// What the stream carried of each 16 m tile's plants this run: its finest plane level and whether its standing trees.
    plants_held: BTreeMap<(RealmId, PlantsTile), (u8, bool)>,
    /// The plants' pieces to read, by realm, in order.
    plants_planned: BTreeMap<RealmId, VecDeque<(PlantsTile, u8)>>,
}

/// A 16 m tile's name in the plants' stream: its face and tile.
type PlantsTile = (u8, u32, u32);

/// The most parts a plants piece may come in ([`vd_client::artifact_book::MAX_PLANTS_PARTS`]): a count past it is no piece.
const MAX_PLANTS_PARTS: u32 = vd_client::artifact_book::MAX_PLANTS_PARTS;

impl DiskCache {
    /// A cache in `root` bounded by `budget_mb` mebibytes, the oldest artifacts' directories let go until it stands under
    /// the start's share of the bound. `None` for a bound of nought (the cache off) or a root that cannot be made.
    #[must_use]
    pub fn open(root: &Path, budget_mb: u64) -> Option<DiskCache> {
        if budget_mb == 0 {
            return None;
        }
        std::fs::create_dir_all(root).ok()?;
        let budget = budget_mb << 20;
        let held_bytes = prune(root, budget * START_FILL_PERCENT / 100);
        Some(DiskCache {
            root: root.to_path_buf(),
            budget,
            held_bytes,
            heads: BTreeMap::new(),
            edges: BTreeMap::new(),
            read: BTreeSet::new(),
            names: BTreeMap::new(),
            records: BTreeMap::new(),
            held: BTreeMap::new(),
            assembling: BTreeMap::new(),
            planned: BTreeMap::new(),
            planned_at: BTreeMap::new(),
            step: 0,
            counts: CacheCounts::default(),
            climate_parts: BTreeMap::new(),
            climate: BTreeMap::new(),
            plants_join: BTreeMap::new(),
            plants_held: BTreeMap::new(),
            plants_planned: BTreeMap::new(),
        })
    }

    /// What the cache did so far.
    #[must_use]
    pub fn counts(&self) -> CacheCounts {
        self.counts
    }

    /// The needs still to read, over every realm.
    #[must_use]
    pub fn planned_len(&self) -> usize {
        self.planned.values().map(VecDeque::len).sum()
    }

    /// ★ ONE PART AS IT PASSES (`part`: a `BulkMsg`'s bytes, as the gateway relays them): a head names its realm's
    /// directory and returns the artifact's parts kept there to go into the stream behind it (the first time this run);
    /// any other part of a realm whose head is named is kept. Bytes that are no `BulkMsg` pass untouched.
    pub fn pass(&mut self, part: &[u8]) -> Vec<Vec<u8>> {
        let Ok(msg) = postcard::from_bytes::<BulkMsg>(part) else {
            return Vec::new();
        };
        match msg {
            BulkMsg::ArtifactHead {
                realm,
                digest,
                edge,
                ..
            } => {
                self.edges.insert(realm, edge);
                self.head(realm, digest)
            }
            BulkMsg::FineTilePart {
                realm,
                level,
                face,
                tx,
                ty,
                part: index,
                parts,
                bytes,
            } => {
                let tile = (level, face, tx, ty);
                if let Some(record) = self.join(realm, tile, (index, parts), bytes) {
                    let first = record.get(1).copied().unwrap_or(0);
                    let held = self.held.entry((realm, tile)).or_insert(first);
                    *held = (*held).min(first);
                    if let Some((_, dir)) = self.heads.get(&realm).cloned() {
                        let name = record_name(tile, first);
                        // ★ A 128 m RECORD OF THE RUN-ON FORM TAKES THE PLACE OF AN OLDER ONE (ruling B377 §4): written again,
                        // so a far level the disk kept without its fold does not stand beside the wire's new one — ★ and one of
                        // the far words' form (ruling B399) so.
                        let kept = if (tile.0 == L1_LEVEL)
                            & (carries_runon_fold(&record) | carries_far_words(&record))
                        {
                            self.keep_again(&dir, &name, &record)
                        } else {
                            self.keep(&dir, &name, &record)
                        };
                        if kept {
                            self.records
                                .entry(realm)
                                .or_default()
                                .entry(tile)
                                .or_default()
                                .insert(first);
                        }
                    }
                }
                Vec::new()
            }
            // ★ THE CLIMATE RECORD names the plants' files (the module's note); it is never kept itself.
            BulkMsg::ArtifactWind {
                realm,
                part: index,
                parts,
                bytes,
            } => {
                self.climate_part(realm, (index, parts), &bytes);
                Vec::new()
            }
            BulkMsg::PlantsPart {
                realm,
                face,
                tx,
                ty,
                piece,
                part: index,
                parts,
                bytes,
            } => {
                self.plants_part(realm, ((face, tx, ty), piece), (index, parts), bytes);
                Vec::new()
            }
            other => {
                if let Some(realm) = realm_of(&other)
                    && !self.is_far_shares(&other)
                    && let Some((_, dir)) = self.heads.get(&realm).cloned()
                {
                    self.keep(&dir, &part_name(part), part);
                }
                Vec::new()
            }
        }
    }

    /// A head: its realm's directory named; on its first naming this run, the artifact's parts read back and the fine
    /// records indexed. A realm whose artifact changed forgets what the stream carried of the old one.
    fn head(&mut self, realm: RealmId, digest: [u64; 2]) -> Vec<Vec<u8>> {
        let dir = self.root.join(dir_name(digest));
        if self.heads.get(&realm).is_some_and(|(d, _)| *d != digest) {
            self.held.retain(|(r, _), _| *r != realm);
            self.planned.remove(&realm);
            self.planned_at.remove(&realm);
            self.plants_held.retain(|(r, _), _| *r != realm);
            self.plants_planned.remove(&realm);
        }
        self.heads.insert(realm, (digest, dir.clone()));
        if !self.read.insert(dir.clone()) {
            return Vec::new();
        }
        let names = names_in(&dir);
        let mut records: BTreeMap<FineTile, BTreeSet<u8>> = BTreeMap::new();
        let mut parts = Vec::new();
        for name in &names {
            if let Some((tile, first)) = parse_record_name(name) {
                records.entry(tile).or_default().insert(first);
                continue;
            }
            if name.starts_with(PLANTS_PREFIX) | name.starts_with(WORDS_MARK) {
                continue;
            }
            if let Ok(bytes) = std::fs::read(dir.join(name)) {
                if is_climate_record(&bytes) {
                    continue;
                }
                self.counts.parts_read += 1;
                self.counts.read_bytes += bytes.len() as u64;
                parts.push(bytes);
            }
        }
        self.records.insert(realm, records);
        self.names.insert(dir.clone(), names);
        self.keep_words_of_this_law(realm, &dir);
        touch(&dir);
        parts
    }

    /// ★ THE FAR RECORDS OF ANOTHER FAR WORDS' LAW FORGOTTEN (the far design §20; the module's note): under a directory without this
    /// build's mark every 128 m tile's far records go and the tile is the wire's for this run, as one owing its words is
    /// ([`DiskCache::read_tile`]); its near records and the 16 m tiles stay. Then the mark is this build's.
    fn keep_words_of_this_law(&mut self, realm: RealmId, dir: &Path) {
        let mark = words_mark();
        let names = self.names.entry(dir.to_path_buf()).or_default();
        if names.contains(&mark) {
            return;
        }
        let older: Vec<String> = names
            .iter()
            .filter(|n| n.starts_with(WORDS_MARK))
            .cloned()
            .collect();
        for name in older {
            let _ = std::fs::remove_file(dir.join(&name));
            names.remove(&name);
        }
        let tiles: Vec<FineTile> = self
            .records
            .get(&realm)
            .map(|r| r.keys().filter(|t| t.0 == L1_LEVEL).copied().collect())
            .unwrap_or_default();
        for tile in tiles {
            self.forget_far(realm, dir, tile);
            self.held.insert((realm, tile), 0);
        }
        if std::fs::create_dir_all(dir).is_ok() && std::fs::write(dir.join(&mark), []).is_ok() {
            self.names
                .entry(dir.to_path_buf())
                .or_default()
                .insert(mark);
        }
    }

    /// ★ Whether a part is a coast part past its mask's own parts — the far shares' record (ruling B247 item 3), never kept.
    fn is_far_shares(&self, msg: &BulkMsg) -> bool {
        let BulkMsg::ArtifactCoast { realm, part, .. } = msg else {
            return false;
        };
        self.edges.get(realm).is_none_or(|&edge| {
            let mask = vd_terrain::artifact::coast_bytes(6 * (edge as usize).pow(2));
            *part as usize >= mask.div_ceil(vd_sim::stub::built_store::COAST_PART_BYTES)
        })
    }

    /// Whether the realm's head names the artifact `digest`.
    #[must_use]
    pub fn holds(&self, realm: RealmId, digest: [u64; 2]) -> bool {
        self.heads.get(&realm).is_some_and(|(d, _)| *d == digest)
    }

    /// ★ THE EYES' NEEDS NAMED (the one call, [`needs_of`]) for each body whose artifact the head names, where its drawn
    /// eye moved [`REPLAN_M`] since the last naming and [`PLAN_EVERY_STEPS`] passed; the reads follow in
    /// [`DiskCache::read_planned`].
    pub fn plan_eyes(&mut self, eyes: &[vd_client::artifact_book::FineEye]) {
        for eye in eyes {
            let Some(drawn) = eye.eyes.first() else {
                continue;
            };
            if !self.holds(eye.realm, eye.digest) {
                continue;
            }
            let due = self.planned_at.get(&eye.realm).is_none_or(|(at, step)| {
                (self.step >= step + PLAN_EVERY_STEPS)
                    & at.first().is_none_or(|a| distance(*a, *drawn) > REPLAN_M)
            });
            if !due {
                continue;
            }
            let started = std::time::Instant::now();
            let needs = needs_of(eye);
            let plants = self.plants_needs(eye, &needs);
            self.counts.plan_ms += started.elapsed().as_secs_f64() * 1e3;
            self.counts.plans += 1;
            self.planned_at
                .insert(eye.realm, (eye.eyes.clone(), self.step));
            self.plan(eye.realm, needs);
            self.plants_planned.insert(eye.realm, plants);
        }
    }

    /// The needs of a realm, in order: each tile named to the level it must reach, kept only where the disk holds a
    /// record finer than what the stream carried.
    pub fn plan(&mut self, realm: RealmId, needs: Vec<(FineTile, u8)>) {
        let records = self.records.get(&realm);
        let queue: VecDeque<(FineTile, u8)> = needs
            .into_iter()
            .filter(|(tile, k)| {
                let held = self.held.get(&(realm, *tile)).copied().unwrap_or(u8::MAX);
                (held > *k)
                    && records
                        .and_then(|r| r.get(tile))
                        .and_then(|firsts| firsts.first())
                        .is_some_and(|f| *f < held)
            })
            .collect();
        self.planned.insert(realm, queue);
    }

    /// ★ THE STEP'S READS: the planned needs in order, each tile's records the coarsest first from under what the stream
    /// carried down to its level, until [`READ_BYTES_A_STEP`] — or `budget` bytes — are read; a tile whose wire record is
    /// on its way waits. Returns the records as fine parts, each whole in one part.
    pub fn read_planned(&mut self, budget: u64) -> Vec<Vec<u8>> {
        self.step += 1;
        let mut out = Vec::new();
        let mut bytes = 0u64;
        let realms: Vec<RealmId> = self.planned.keys().copied().collect();
        for realm in realms {
            let mut waiting = Vec::new();
            while bytes < budget {
                let Some((tile, k)) = self.planned.get_mut(&realm).and_then(VecDeque::pop_front)
                else {
                    break;
                };
                if self
                    .assembling
                    .get(&(realm, tile))
                    .is_some_and(|(_, at)| self.step <= at + ASSEMBLY_HOLD_STEPS)
                {
                    self.counts.held_back += 1;
                    waiting.push((tile, k));
                    continue;
                }
                bytes += self.read_tile(realm, tile, k, &mut out);
            }
            if let Some(queue) = self.planned.get_mut(&realm) {
                for need in waiting.into_iter().rev() {
                    queue.push_front(need);
                }
            }
        }
        self.planned.retain(|_, q| !q.is_empty());
        // ★ THE PLANTS' PIECES after the ground's own, in what the step's budget leaves.
        let realms: Vec<RealmId> = self.plants_planned.keys().copied().collect();
        for realm in realms {
            while bytes < budget {
                let Some((tile, piece)) = self
                    .plants_planned
                    .get_mut(&realm)
                    .and_then(VecDeque::pop_front)
                else {
                    break;
                };
                bytes += self.read_plants(realm, tile, piece, &mut out);
            }
        }
        self.plants_planned.retain(|_, q| !q.is_empty());
        out
    }

    /// ★ The plants' pieces an eye's needs read from the disk, in the needs' order: each 16 m tile's plane at the finest kept level
    /// at or under what the needs read and finer than the stream carried, and its standing trees where an eye stands within their
    /// reach — none before the realm's climate record is whole this run.
    fn plants_needs(
        &mut self,
        eye: &vd_client::artifact_book::FineEye,
        needs: &[(FineTile, u8)],
    ) -> VecDeque<(PlantsTile, u8)> {
        let mut out = VecDeque::new();
        let (Some(&climate), Some((_, dir))) =
            (self.climate.get(&eye.realm), self.heads.get(&eye.realm))
        else {
            return out;
        };
        let dir = dir.clone();
        if !self.names.contains_key(&dir) {
            let found = names_in(&dir);
            self.names.insert(dir.clone(), found);
        }
        let Some(names) = self.names.get(&dir) else {
            return out;
        };
        let at: Vec<([f64; 3], f64)> = eye
            .eyes
            .iter()
            .filter_map(|e| {
                let r = distance(*e, [0.0; 3]);
                (r.is_finite() && r > 0.0).then(|| ([e[0] / r, e[1] / r, e[2] / r], r))
            })
            .collect();
        let l2 = vd_terrain::fine::level::FineLevel::L2.id();
        for &((level, face, tx, ty), k) in needs {
            if level != l2 {
                continue;
            }
            let tile = (face, tx, ty);
            let (finest, trees) = self
                .plants_held
                .get(&(eye.realm, tile))
                .copied()
                .unwrap_or((u8::MAX, false));
            if let Some(j) = (k..finest).find(|&j| names.contains(&plants_name(climate, tile, j))) {
                out.push_back((tile, j));
            }
            if !trees
                && (k == 0
                    || vd_terrain::artifact::trees_within_of_head(&eye.body, eye.band, tile, &at))
            {
                // (The rocks' field crosses with the standing trees, B389.)
                for piece in [
                    vd_terrain::plants::record::PLANTS_PIECE,
                    vd_terrain::plants::record::ROCKS_PIECE,
                ] {
                    if names.contains(&plants_name(climate, tile, piece)) {
                        out.push_back((tile, piece));
                    }
                }
            }
        }
        out
    }

    /// One plants piece from the disk into `out` as one whole part; the bytes read.
    fn read_plants(
        &mut self,
        realm: RealmId,
        tile: PlantsTile,
        piece: u8,
        out: &mut Vec<Vec<u8>>,
    ) -> u64 {
        let (Some(&climate), Some((_, dir))) = (self.climate.get(&realm), self.heads.get(&realm))
        else {
            return 0;
        };
        let Ok(bytes) = std::fs::read(dir.join(plants_name(climate, tile, piece))) else {
            return 0;
        };
        let len = bytes.len() as u64;
        self.counts.plants_read += 1;
        self.counts.read_bytes += len;
        let (face, tx, ty) = tile;
        let msg = BulkMsg::PlantsPart {
            realm,
            face,
            tx,
            ty,
            piece,
            part: 0,
            parts: 1,
            bytes,
        };
        if let Ok(encoded) = postcard::to_allocvec(&msg) {
            out.push(encoded);
        }
        self.note_plants(realm, tile, piece);
        len
    }

    /// What the stream now carries of a tile's plants: a plane level, or its standing trees.
    fn note_plants(&mut self, realm: RealmId, tile: PlantsTile, piece: u8) {
        let held = self
            .plants_held
            .entry((realm, tile))
            .or_insert((u8::MAX, false));
        if piece == vd_terrain::plants::record::PLANTS_PIECE {
            held.1 = true;
        } else {
            held.0 = held.0.min(piece);
        }
    }

    /// A part of a realm's climate record: its digest noted; the whole record's digest once every part came — a new one asks the
    /// eyes' needs again, so the plants' pieces it names are read.
    fn climate_part(&mut self, realm: RealmId, (index, parts): (u32, u32), bytes: &[u8]) {
        if parts == 0 || parts > MAX_PLANTS_PARTS {
            return;
        }
        let slots = self.climate_parts.entry(realm).or_default();
        if slots.len() != parts as usize {
            *slots = vec![None; parts as usize];
        }
        let Some(slot) = slots.get_mut(index as usize) else {
            return;
        };
        *slot = Some(vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, bytes));
        if slots.iter().any(Option::is_none) {
            return;
        }
        let digest = slots
            .iter()
            .flatten()
            .fold(vd_seed::digest::FNV_OFFSET, |h, d| {
                vd_seed::digest::fnv1a(h, &d.to_le_bytes())
            });
        if self.climate.insert(realm, digest) != Some(digest) {
            self.planned_at.remove(&realm);
        }
    }

    /// A plants part joined to its piece; the whole piece noted as carried and kept under the climate's name once it is known.
    fn plants_part(
        &mut self,
        realm: RealmId,
        (tile, piece): (PlantsTile, u8),
        (index, parts): (u32, u32),
        bytes: Vec<u8>,
    ) {
        if parts == 0 || parts > MAX_PLANTS_PARTS {
            return;
        }
        let key = (realm, tile, piece);
        let slots = self
            .plants_join
            .entry(key)
            .or_insert_with(|| vec![None; parts as usize]);
        if slots.len() != parts as usize {
            *slots = vec![None; parts as usize];
        }
        let Some(slot) = slots.get_mut(index as usize) else {
            return;
        };
        *slot = Some(bytes);
        if slots.iter().any(Option::is_none) {
            return;
        }
        let whole: Vec<u8> = self
            .plants_join
            .remove(&key)
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        self.note_plants(realm, tile, piece);
        if let (Some(&climate), Some((_, dir))) =
            (self.climate.get(&realm), self.heads.get(&realm).cloned())
        {
            self.keep(&dir, &plants_name(climate, tile, piece), &whole);
        }
    }

    /// One tile's records from under what the stream carried down to level `k`, the coarsest first, as fine parts into
    /// `out`; the bytes read.
    fn read_tile(&mut self, realm: RealmId, tile: FineTile, k: u8, out: &mut Vec<Vec<u8>>) -> u64 {
        let Some((_, dir)) = self.heads.get(&realm).cloned() else {
            return 0;
        };
        let held = self.held.get(&(realm, tile)).copied().unwrap_or(u8::MAX);
        let firsts: Vec<u8> = self
            .records
            .get(&realm)
            .and_then(|r| r.get(&tile))
            .map(|f| f.iter().rev().copied().filter(|f| *f < held).collect())
            .unwrap_or_default();
        let mut bytes = 0u64;
        for first in firsts {
            let Ok(record) = std::fs::read(dir.join(record_name(tile, first))) else {
                break;
            };
            // ★ A 128 m RECORD OWING THE RUN-ON FOLD IS NOT FINAL (ruling B377 §4): the tile's far records are forgotten and the
            // tile is the wire's for this run — every level of it, the run-on form's far copies and the near levels they join.
            // ★ (Ruling B399: so is one owing the far words.)
            if (tile.0 == L1_LEVEL) & (owes_runon_fold(&record) | owes_far_words(&record)) {
                self.forget_far(realm, &dir, tile);
                self.held.insert((realm, tile), 0);
                break;
            }
            bytes += record.len() as u64;
            self.counts.records_read += 1;
            self.counts.read_bytes += record.len() as u64;
            let (level, face, tx, ty) = tile;
            let msg = BulkMsg::FineTilePart {
                realm,
                level,
                face,
                tx,
                ty,
                part: 0,
                parts: 1,
                bytes: record,
            };
            if let Ok(encoded) = postcard::to_allocvec(&msg) {
                out.push(encoded);
            }
            self.held.insert((realm, tile), first);
            if first <= k {
                break;
            }
        }
        bytes
    }

    /// A fine part joined to its record: the whole record once its last part is here.
    fn join(
        &mut self,
        realm: RealmId,
        tile: FineTile,
        (index, parts): (u32, u32),
        bytes: Vec<u8>,
    ) -> Option<Vec<u8>> {
        let step = self.step;
        let (slots, at) = self
            .assembling
            .entry((realm, tile))
            .or_insert_with(|| (vec![None; parts as usize], step));
        if slots.len() != parts as usize {
            *slots = vec![None; parts as usize];
        }
        *at = step;
        *slots.get_mut(index as usize)? = Some(bytes);
        if slots.iter().any(Option::is_none) {
            return None;
        }
        let record = self
            .assembling
            .remove(&(realm, tile))
            .map(|(slots, _)| slots)
            .unwrap_or_default()
            .into_iter()
            .flatten()
            .flatten()
            .collect();
        Some(record)
    }

    /// ★ A TILE'S FAR RECORDS FORGOTTEN (ruling B377 §4): each record from the run-on fold's first level up — its file removed,
    /// its name and its first level let go, its bytes off the count.
    fn forget_far(&mut self, realm: RealmId, dir: &Path, tile: FineTile) {
        let far: Vec<u8> = self
            .records
            .get_mut(&realm)
            .and_then(|r| r.get_mut(&tile))
            .map(|firsts| {
                let far = firsts.split_off(&(RUNON_FOLD_LO as u8));
                far.into_iter().collect()
            })
            .unwrap_or_default();
        for first in far {
            let name = record_name(tile, first);
            let path = dir.join(&name);
            let len = std::fs::metadata(&path).map_or(0, |m| m.len());
            if std::fs::remove_file(&path).is_ok() {
                self.held_bytes = self.held_bytes.saturating_sub(len);
            }
            if let Some(known) = self.names.get_mut(dir) {
                known.remove(&name);
            }
        }
    }

    /// [`DiskCache::keep`], writing the file again where the directory holds one of its name (ruling B377 §4).
    fn keep_again(&mut self, dir: &Path, name: &str, bytes: &[u8]) -> bool {
        self.names
            .entry(dir.to_path_buf())
            .or_insert_with(|| names_in(dir))
            .remove(name);
        self.keep(dir, name, bytes)
    }

    /// A file kept under `dir` once: written whole under a temporary name and renamed; nothing past the bound. Whether
    /// the disk holds it now.
    fn keep(&mut self, dir: &Path, name: &str, bytes: &[u8]) -> bool {
        let known = self
            .names
            .entry(dir.to_path_buf())
            .or_insert_with(|| names_in(dir));
        if known.contains(name) {
            return true;
        }
        if (self.held_bytes + bytes.len() as u64 > self.budget)
            || std::fs::create_dir_all(dir).is_err()
        {
            return false;
        }
        let tmp = dir.join(format!("{name}.tmp"));
        if std::fs::write(&tmp, bytes).is_ok() && std::fs::rename(&tmp, dir.join(name)).is_ok() {
            known.insert(name.to_owned());
            self.held_bytes += bytes.len() as u64;
            self.counts.written += 1;
            self.counts.written_bytes += bytes.len() as u64;
            return true;
        }
        false
    }
}

/// ★ THE FINE TILES AN EYE'S BODY READS, by the one call the gateway and the realm's shard make
/// (`vd_terrain::artifact::fine_needs_of_head`): the 128 m level for the drawn eye and then the lead, then the 16 m level
/// the same way, each the nearest first; a tile named again only for a finer level (the gateway's `merge_needs`). A lead
/// within [`SAME_EYE_M`] of the drawn eye names nothing new and is not asked.
#[must_use]
pub fn needs_of(eye: &vd_client::artifact_book::FineEye) -> Vec<(FineTile, u8)> {
    use vd_terrain::fine::level::FineLevel;
    let pixel_rad = vd_core::geometry::drawable_theta_min_rad();
    let mut eyes: Vec<[f64; 3]> = Vec::with_capacity(eye.eyes.len());
    for e in &eye.eyes {
        if eyes.iter().all(|kept| distance(*kept, *e) > SAME_EYE_M) {
            eyes.push(*e);
        }
    }
    let mut named: BTreeMap<FineTile, u8> = BTreeMap::new();
    let mut out = Vec::new();
    for level in [FineLevel::L1, FineLevel::L2] {
        for e in &eyes {
            let radial_m = distance(*e, [0.0; 3]);
            if !(radial_m.is_finite() && radial_m > 0.0) {
                continue;
            }
            let dir = [e[0] / radial_m, e[1] / radial_m, e[2] / radial_m];
            let needs = vd_terrain::artifact::fine_needs_of_head(
                level, &eye.body, eye.band, dir, radial_m, pixel_rad,
            );
            for ((face, tx, ty), k) in needs {
                let tile = (level.id(), face, tx, ty);
                if named.get(&tile).is_some_and(|n| *n <= k) {
                    continue;
                }
                named.insert(tile, k);
                out.push((tile, k));
            }
        }
    }
    out
}

/// The distance between two points, in metres.
fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt()
}

/// The directory of one artifact: its digest and the two fine levels' input words.
fn dir_name(digest: [u64; 2]) -> String {
    use vd_terrain::fine::level::FineLevel;
    use vd_terrain::fine::tile::input_word_of;
    format!(
        "{:016x}{:016x}-{:016x}-{:016x}",
        digest[0],
        digest[1],
        input_word_of(FineLevel::L1, digest),
        input_word_of(FineLevel::L2, digest)
    )
}

/// A fine record's file: its level, its tile and its first level.
fn record_name((level, face, tx, ty): FineTile, first: u8) -> String {
    format!("fine-{level}-{face}-{tx}-{ty}-{first}.rec")
}

/// The tile and first level a record's file names; `None` for any other file.
fn parse_record_name(name: &str) -> Option<(FineTile, u8)> {
    let rest = name.strip_prefix("fine-")?.strip_suffix(".rec")?;
    let mut it = rest.split('-');
    let level = it.next()?.parse().ok()?;
    let face = it.next()?.parse().ok()?;
    let tx = it.next()?.parse().ok()?;
    let ty = it.next()?.parse().ok()?;
    let first = it.next()?.parse().ok()?;
    it.next()
        .is_none()
        .then_some(((level, face, tx, ty), first))
}

/// The first word of a directory's mark of the far words' law.
const WORDS_MARK: &str = "far-words-";

/// ★ THE MARK OF THE FAR WORDS' LAW a directory's 128 m far records were made by: an empty file of this name.
fn words_mark() -> String {
    format!(
        "{WORDS_MARK}{}.mark",
        vd_terrain::plants::far_words::FAR_WORDS_VERSION
    )
}

/// The plants' files' first word.
const PLANTS_PREFIX: &str = "plants-";

/// A plants piece's file: the climate record's digest, the plants' law version, its tile and its piece.
fn plants_name(climate: u64, (face, tx, ty): PlantsTile, piece: u8) -> String {
    format!(
        "{PLANTS_PREFIX}{climate:016x}-{}-{face}-{tx}-{ty}-{piece}.pp",
        vd_terrain::plants::record::PLANTS_VERSION
    )
}

/// An artifact part's file: its bytes' digest.
fn part_name(bytes: &[u8]) -> String {
    format!(
        "{:016x}.part",
        vd_seed::digest::fnv1a(vd_seed::digest::FNV_OFFSET, bytes)
    )
}

/// The realm an artifact part the cache keeps (not its head, not a fine part, not the climate record) belongs to.
fn realm_of(msg: &BulkMsg) -> Option<RealmId> {
    match msg {
        BulkMsg::ArtifactPyramid { realm, .. }
        | BulkMsg::ArtifactTile { realm, .. }
        | BulkMsg::ArtifactRecordPart { realm, .. }
        | BulkMsg::ArtifactCoast { realm, .. } => Some(*realm),
        // ★ (ruling B398) The far record — the far lakes' list or the far ground — is never kept: the shard folds it again
        // under the same input word (the far ground from its stored tiles), and kept by its bytes an older record came back
        // whole beside the new one and the client took the first. It comes with the wire at every login (5.5 MB home).
        _ => None,
    }
}

/// Whether a kept part's bytes are the climate record's (never read back: the module's note).
fn is_climate_record(bytes: &[u8]) -> bool {
    matches!(
        postcard::from_bytes::<BulkMsg>(bytes),
        Ok(BulkMsg::ArtifactWind { .. })
    )
}

/// The finished files of a directory (never a temporary one), by name.
fn names_in(dir: &Path) -> BTreeSet<String> {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|e| e.file_name().into_string().ok())
                .filter(|n| !n.ends_with(".tmp"))
                .collect()
        })
        .unwrap_or_default()
}

/// A directory's time set to now (its last use).
fn touch(dir: &Path) {
    if let Ok(file) = std::fs::File::open(dir) {
        let _ = file.set_modified(std::time::SystemTime::now());
    }
}

/// ★ THE START'S BOUND: the cache's directories, the oldest used first, let go until the rest holds at most `keep` bytes;
/// returns the bytes the rest holds.
fn prune(root: &Path, keep: u64) -> u64 {
    let mut dirs: Vec<(std::time::SystemTime, PathBuf, u64)> = std::fs::read_dir(root)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|e| e.path().is_dir())
                .map(|e| {
                    let path = e.path();
                    let when = e
                        .metadata()
                        .and_then(|m| m.modified())
                        .unwrap_or(std::time::UNIX_EPOCH);
                    let size = size_of_dir(&path);
                    (when, path, size)
                })
                .collect()
        })
        .unwrap_or_default();
    dirs.sort();
    let mut total: u64 = dirs.iter().map(|d| d.2).sum();
    for (_, path, size) in dirs {
        if total <= keep {
            break;
        }
        if std::fs::remove_dir_all(&path).is_ok() {
            total -= size;
        }
    }
    total
}

/// The bytes of a directory's files.
fn size_of_dir(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter_map(|e| e.metadata().ok())
                .map(|m| m.len())
                .sum()
        })
        .unwrap_or(0)
}

/// ★ THE CACHE'S PLACE (the player's setting `VD_FINE_CACHE_DIR`, else the user's own cache folder): `~/Library/Caches`
/// on macOS, `$XDG_CACHE_HOME` or `~/.cache` elsewhere, under `voxeldust/tiles`.
#[must_use]
pub fn default_root() -> Option<PathBuf> {
    let home = std::env::var_os("HOME").map(PathBuf::from)?;
    let base = if cfg!(target_os = "macos") {
        home.join("Library").join("Caches")
    } else {
        std::env::var_os("XDG_CACHE_HOME").map_or_else(|| home.join(".cache"), PathBuf::from)
    };
    Some(base.join("voxeldust").join("tiles"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("vd-disk-cache-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    fn head(realm: RealmId, digest: [u64; 2]) -> Vec<u8> {
        postcard::to_allocvec(&BulkMsg::ArtifactHead {
            realm,
            world_tag: 9,
            version: 3,
            edge: 16,
            digest,
            tiles_per_edge: 1,
            levels: 1,
            sea_m: 0,
            coast_parts: 0,
            low_m: 0,
            high_m: 0,
            wind_parts: 0,
            records: false,
        })
        .expect("encode")
    }

    fn fine(realm: RealmId, tx: u32, part: u32, parts: u32, bytes: Vec<u8>) -> Vec<u8> {
        postcard::to_allocvec(&BulkMsg::FineTilePart {
            realm,
            level: 1,
            face: 2,
            tx,
            ty: 5,
            part,
            parts,
            bytes,
        })
        .expect("encode")
    }

    const R: RealmId = RealmId::Planet(7);

    fn tile(tx: u32) -> FineTile {
        (1, 2, tx, 5)
    }

    /// A first run: a pyramid part, then tile 3's coarse record (first level 4) in two parts and its finer one (first
    /// level 0), and tile 4's coarse record.
    fn first_run(root: &Path) -> Vec<u8> {
        let pyramid = postcard::to_allocvec(&BulkMsg::ArtifactPyramid {
            realm: R,
            level: 1,
            part: 0,
            parts: 1,
            z_m: vec![5],
            water_m: vec![],
        })
        .expect("encode");
        let mut cache = DiskCache::open(root, 64).expect("a cache");
        assert!(cache.pass(&pyramid).is_empty(), "no head yet: not kept");
        assert!(cache.pass(&head(R, [1, 2])).is_empty(), "nothing kept yet");
        assert!(cache.pass(&pyramid).is_empty());
        assert!(cache.pass(&fine(R, 3, 0, 2, vec![9, 4, 2, 9])).is_empty());
        assert!(cache.pass(&fine(R, 3, 1, 2, vec![7, 7])).is_empty());
        assert!(
            cache
                .pass(&fine(R, 3, 0, 1, vec![9, 0, 4, 9, 1]))
                .is_empty()
        );
        assert!(cache.pass(&fine(R, 4, 0, 1, vec![9, 4, 2, 9])).is_empty());
        assert!(cache.pass(&[0xFF, 0xFF]).is_empty());
        assert!(cache.pass(&pyramid).is_empty(), "kept once");
        let counts = cache.counts();
        assert_eq!(
            (counts.written, counts.parts_read, counts.records_read),
            (4, 0, 0)
        );
        pyramid
    }

    /// ★ THE CLIMATE RECORD IS NEVER KEPT (ruling B162): a wind part passing a named head writes nothing, and a wind part an
    /// older client left in the artifact's directory is not read back with the head — the pyramid alone comes back.
    #[test]
    fn the_climate_record_is_neither_kept_nor_read_back() {
        let root = temp_root("wind");
        let pyramid = first_run(&root);
        let wind = postcard::to_allocvec(&BulkMsg::ArtifactWind {
            realm: R,
            part: 0,
            parts: 1,
            bytes: vec![9, 0, 0, 0],
        })
        .expect("encode");
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        assert_eq!(cache.pass(&head(R, [1, 2])), vec![pyramid.clone()]);
        let written = cache.counts().written;
        assert!(cache.pass(&wind).is_empty());
        assert_eq!(cache.counts().written, written, "the wind is not kept");
        // An older client's wind part in the directory.
        let dir = root.join(dir_name([1, 2]));
        std::fs::write(dir.join(part_name(&wind)), &wind).expect("an old part");
        let mut next = DiskCache::open(&root, 64).expect("a cache");
        assert_eq!(next.pass(&head(R, [1, 2])), vec![pyramid]);
    }

    /// ★ THE FAR SHARES ARE NEVER KEPT (ruling B247 item 3): the edge-16 head's mask is one coast part, so a coast part
    /// past it (the far record) passing the named head writes nothing, while the mask's own part is kept; a coast part of a
    /// realm whose head never came is not kept either.
    #[test]
    fn the_far_shares_after_the_mask_are_not_kept() {
        let root = temp_root("far");
        let coast = |realm: RealmId, part: u32| {
            postcard::to_allocvec(&BulkMsg::ArtifactCoast {
                realm,
                part,
                parts: 3,
                bits: vec![part as u8; 8],
            })
            .expect("encode")
        };
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        assert!(cache.pass(&head(R, [1, 2])).is_empty());
        cache.pass(&coast(R, 0));
        assert_eq!(cache.counts().written, 1, "the mask's part is kept");
        cache.pass(&coast(R, 1));
        cache.pass(&coast(R, 2));
        cache.pass(&coast(RealmId::Planet(8), 0));
        assert_eq!(cache.counts().written, 1, "the far record's parts are not");
    }

    /// ★ THE HEAD BRINGS THE ARTIFACT'S PARTS, THE NEEDS BRING THE FINE RECORDS: the next run's head returns the pyramid
    /// part alone, once; a need for tile 3 at level 2 reads its coarse record and then its finer one (the first under the
    /// need), each whole in one part; a need the stream already carried, or the disk cannot better, reads nothing; a head
    /// of another artifact forgets what the stream carried and reads nothing.
    #[test]
    fn the_head_brings_the_artifact_and_the_needs_bring_the_records_coarse_first() {
        let root = temp_root("needs");
        let pyramid = first_run(&root);
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        assert_eq!(cache.pass(&head(R, [1, 2])), vec![pyramid]);
        assert!(cache.pass(&head(R, [1, 2])).is_empty(), "read once a run");
        assert!(cache.holds(R, [1, 2]));
        // Tile 4 comes from the wire first: its coarse record is carried, the disk has nothing finer.
        assert!(cache.pass(&fine(R, 4, 0, 1, vec![9, 4, 2, 9])).is_empty());
        cache.plan(R, vec![(tile(4), 0), (tile(3), 2), (tile(9), 0)]);
        assert_eq!(
            cache.planned_len(),
            1,
            "only tile 3 is the disk's to better"
        );
        let back = cache.read_planned(READ_BYTES_A_STEP);
        assert_eq!(
            back,
            vec![
                fine(R, 3, 0, 1, vec![9, 4, 2, 9, 7, 7]),
                fine(R, 3, 0, 1, vec![9, 0, 4, 9, 1])
            ]
        );
        assert_eq!(cache.counts().records_read, 2);
        cache.plan(R, vec![(tile(3), 0)]);
        assert_eq!(cache.planned_len(), 0, "carried now");
        assert!(
            cache.pass(&head(R, [3, 4])).is_empty(),
            "another artifact holds nothing"
        );
        assert!(!cache.holds(R, [1, 2]));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ A WIRE RECORD ON ITS WAY HOLDS ITS TILE BACK, THE BUDGET STOPS A STEP: a need for a tile whose record has one
    /// part of two here waits (and later needs go on); once the wire's record is whole the need is the wire's; a budget
    /// of one byte reads one tile a step.
    #[test]
    fn a_wire_record_on_its_way_holds_its_tile_and_the_budget_stops_a_step() {
        let root = temp_root("hold");
        let _ = first_run(&root);
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        let _ = cache.pass(&head(R, [1, 2]));
        assert!(cache.pass(&fine(R, 3, 0, 3, vec![9, 0])).is_empty());
        cache.plan(R, vec![(tile(3), 0), (tile(4), 4)]);
        assert_eq!(
            cache.read_planned(READ_BYTES_A_STEP),
            vec![fine(R, 4, 0, 1, vec![9, 4, 2, 9])]
        );
        assert_eq!(cache.counts().held_back, 1);
        assert_eq!(cache.planned_len(), 1, "tile 3 waits");
        assert!(cache.pass(&fine(R, 3, 1, 3, vec![4, 9])).is_empty());
        assert!(cache.pass(&fine(R, 3, 2, 3, vec![1])).is_empty());
        cache.plan(R, vec![(tile(3), 0)]);
        assert_eq!(cache.planned_len(), 0, "the wire carried it");
        // A fresh run: a budget of one byte reads one tile's records a step.
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        let _ = cache.pass(&head(R, [1, 2]));
        cache.plan(R, vec![(tile(4), 4), (tile(3), 4)]);
        assert_eq!(cache.read_planned(1).len(), 1);
        assert_eq!(cache.read_planned(1).len(), 1);
        assert!(cache.read_planned(1).is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ FAR WORDS OF ANOTHER LAW ARE ASKED OF THE WIRE AGAIN (the far design §20): a directory marked by another law of the far words,
    /// or by none, gives back no 128 m far record — its files gone, the tile the wire's for the run — while the near record and the
    /// 16 m tile's stay; once marked by this build's law the wire's new records come back at the next run.
    #[test]
    fn far_words_of_another_law_are_asked_of_the_wire_again() {
        let root = temp_root("words-law");
        let run = |root: &Path| {
            let mut cache = DiskCache::open(root, 64).expect("a cache");
            let parts = cache.pass(&head(R, [7, 8]));
            (cache, parts)
        };
        let dir = root.join(dir_name([7, 8]));
        let far = |tag: u8| fine(R, 1, 0, 1, vec![9, 4, 2, 9, tag]);
        for older in [Some("far-words-0.mark"), None] {
            let (mut cache, _) = run(&root);
            let _ = cache.pass(&far(1));
            let _ = cache.pass(&fine(R, 1, 0, 1, vec![6, 1, 1, 9, 3]));
            drop(cache);
            assert!(dir.join(words_mark()).exists());
            std::fs::remove_file(dir.join(words_mark())).expect("the mark");
            if let Some(name) = older {
                std::fs::write(dir.join(name), []).expect("an older mark");
            }
            let (mut cache, parts) = run(&root);
            assert!(parts.is_empty(), "a mark is no part of the artifact");
            cache.plan(R, vec![(tile(1), 0)]);
            assert_eq!(cache.planned_len(), 0, "the tile is the wire's");
            assert!(!dir.join(record_name(tile(1), 4)).exists(), "forgotten");
            assert!(
                dir.join(record_name(tile(1), 1)).exists(),
                "the near record stays"
            );
            assert!(!dir.join("far-words-0.mark").exists());
            // The wire's record by this law is kept, and comes back at the next run.
            let _ = cache.pass(&far(2));
            drop(cache);
            let (mut cache, _) = run(&root);
            cache.plan(R, vec![(tile(1), 4)]);
            assert_eq!(cache.read_planned(READ_BYTES_A_STEP), vec![far(2)]);
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ A FAR RECORD OWING ITS WORDS IS ASKED OF THE WIRE AGAIN (rulings B377 §4 and B399): a 128 m far record of an older form the
    /// disk kept is not read back — the tile's far records forgotten, their files gone, every level of the tile the wire's for the
    /// run, its near record kept — while a 16 m record of the older form comes back; the wire's record with the words then takes
    /// the place of an older one of its name, and the next run reads the tile back whole.
    #[test]
    fn an_older_far_record_is_asked_of_the_wire_again() {
        let root = temp_root("runon");
        let finer = |tx: u32, bytes: Vec<u8>| {
            postcard::to_allocvec(&BulkMsg::FineTilePart {
                realm: R,
                level: 2,
                face: 2,
                tx,
                ty: 5,
                part: 0,
                parts: 1,
                bytes,
            })
            .expect("encode")
        };
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        let _ = cache.pass(&head(R, [5, 6]));
        // Tile 1: older far records (levels 4–5 in the run-on form, 2–3 in the river's) and an older near one (level 1); a 16 m
        // tile's older one.
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![8, 4, 2, 9]));
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![6, 2, 2, 9, 5]));
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![6, 1, 1, 9, 3]));
        let _ = cache.pass(&finer(1, vec![6, 0, 3, 9]));
        // The wire brings a far record with its words of a name the disk holds: written again.
        let _ = cache.pass(&fine(R, 2, 0, 1, vec![6, 4, 2, 9]));
        let _ = cache.pass(&fine(R, 2, 0, 1, vec![9, 4, 2, 9, 1]));
        drop(cache);
        let dir = root.join(dir_name([5, 6]));
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        let _ = cache.pass(&head(R, [5, 6]));
        cache.plan(R, vec![(tile(1), 1), ((2, 2, 1, 5), 0), (tile(2), 4)]);
        assert_eq!(
            cache.read_planned(READ_BYTES_A_STEP),
            vec![
                finer(1, vec![6, 0, 3, 9]),
                fine(R, 2, 0, 1, vec![9, 4, 2, 9, 1])
            ]
        );
        assert!(!dir.join(record_name(tile(1), 4)).exists(), "forgotten");
        assert!(!dir.join(record_name(tile(1), 2)).exists(), "forgotten");
        assert!(
            dir.join(record_name(tile(1), 1)).exists(),
            "the near record stays"
        );
        // The tile is the wire's for the run: its near record is not read back.
        cache.plan(R, vec![(tile(1), 0)]);
        assert_eq!(cache.planned_len(), 0);
        // The wire's far records with their words are kept; the next run reads the tile back, the coarsest first.
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![9, 4, 2, 9]));
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![9, 2, 2, 9, 5]));
        drop(cache);
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        let _ = cache.pass(&head(R, [5, 6]));
        cache.plan(R, vec![(tile(1), 1)]);
        assert_eq!(
            cache.read_planned(READ_BYTES_A_STEP),
            vec![
                fine(R, 1, 0, 1, vec![9, 4, 2, 9]),
                fine(R, 1, 0, 1, vec![9, 2, 2, 9, 5]),
                fine(R, 1, 0, 1, vec![6, 1, 1, 9, 3])
            ]
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ THE BOUND: a bound of nought is no cache; a run stops writing at its bound; the next start lets the oldest
    /// artifact's directory go until the cache stands under its share of the bound.
    #[test]
    fn the_bound_stops_the_writes_and_the_start_lets_the_oldest_go() {
        assert!(DiskCache::open(&temp_root("off"), 0).is_none());
        let root = temp_root("bound");
        let mut cache = DiskCache::open(&root, 1).expect("a cache");
        let _ = cache.pass(&head(R, [1, 1]));
        let _ = cache.pass(&fine(R, 1, 0, 1, vec![4; 950 * 1024]));
        let _ = cache.pass(&fine(R, 2, 0, 1, vec![4; 700 * 1024]));
        assert_eq!(
            cache.counts().written,
            1,
            "the second record passes the bound"
        );
        drop(cache);
        let older = root.join(dir_name([1, 1]));
        let newer = root.join(dir_name([2, 2]));
        std::fs::create_dir_all(&newer).expect("a dir");
        std::fs::write(newer.join("x.part"), vec![1u8; 10]).expect("a file");
        touch(&newer);
        let pruned = DiskCache::open(&root, 1).expect("a cache");
        assert!(!older.exists(), "the oldest went");
        assert!(newer.exists());
        assert_eq!(pruned.held_bytes, 10);
        assert_eq!(parse_record_name("fine-1-2-3-4-5-6.rec"), None);
        assert_eq!(parse_record_name("other.part"), None);
        let _ = std::fs::remove_dir_all(&root);
    }

    /// ★ THE EYES' NEEDS ARE THE GATEWAY'S CALL: on the home planet's body, the drawn eye's needs are the one call's for
    /// each level, the 128 m level first; a lead within [`SAME_EYE_M`] names nothing more; a body whose artifact the head
    /// does not name plans nothing, and one it names plans once until its eye moves [`REPLAN_M`].
    /// ★ THE PLANTS' PIECES (B395): kept whole as they pass once the realm's climate record is whole, under its name; read back
    /// by need on the next run — the plane at the level the needs read and the standing trees within their reach — after the
    /// climate record came again; a new climate names none of them.
    #[test]
    fn the_plants_pieces_are_kept_under_the_climate_and_read_back_by_need() {
        use vd_terrain::fine::level::FineLevel;
        use vd_terrain::plants::record::PLANTS_PIECE;
        let body = crate::home_body(vd_physics::worldgen::HOME_SEED).expect("the home body");
        let band = (-6_000, 5_000, 0);
        let r = body.radius_m() + 2_000.0;
        let at = [r * 0.6, r * 0.0, r * 0.8];
        let eye = vd_client::artifact_book::FineEye {
            realm: R,
            digest: [1, 2],
            body: std::sync::Arc::new(body),
            band,
            eyes: vec![at],
        };
        let pixel = vd_core::geometry::drawable_theta_min_rad();
        let ((face, tx, ty), k) = vd_terrain::artifact::fine_needs_of_head(
            FineLevel::L2,
            &body,
            band,
            [0.6, 0.0, 0.8],
            r,
            pixel,
        )[0];
        let wind = |part: u32, bytes: Vec<u8>| {
            postcard::to_allocvec(&BulkMsg::ArtifactWind {
                realm: R,
                part,
                parts: 2,
                bytes,
            })
            .expect("encode")
        };
        let plants = |piece: u8, part: u32, parts: u32, bytes: Vec<u8>| {
            postcard::to_allocvec(&BulkMsg::PlantsPart {
                realm: R,
                face,
                tx,
                ty,
                piece,
                part,
                parts,
                bytes,
            })
            .expect("encode")
        };
        let root = temp_root("plants");
        {
            let mut cache = DiskCache::open(&root, 64).expect("a cache");
            let _ = cache.pass(&head(R, [1, 2]));
            let _ = cache.pass(&plants(k, 0, 1, vec![1, 1]));
            assert_eq!(cache.counts().written, 0, "no climate yet: not kept");
            let _ = cache.pass(&wind(0, vec![5]));
            let _ = cache.pass(&wind(1, vec![6]));
            let _ = cache.pass(&plants(k, 0, 2, vec![3, 1]));
            let _ = cache.pass(&plants(k, 1, 2, vec![4]));
            let _ = cache.pass(&plants(PLANTS_PIECE, 0, 1, vec![9, 9, 9]));
            assert_eq!(
                cache.counts().written,
                2,
                "the plane and the trees, each whole"
            );
        }
        let read = |climate: Vec<u8>| -> Vec<BulkMsg> {
            let mut cache = DiskCache::open(&root, 64).expect("a cache");
            let _ = cache.pass(&head(R, [1, 2]));
            cache.plan_eyes(std::slice::from_ref(&eye));
            assert!(
                cache.read_planned(READ_BYTES_A_STEP).is_empty(),
                "no climate this run yet: nothing read"
            );
            let _ = cache.pass(&wind(0, climate));
            let _ = cache.pass(&wind(1, vec![6]));
            cache.plan_eyes(std::slice::from_ref(&eye));
            cache
                .read_planned(READ_BYTES_A_STEP)
                .iter()
                .map(|b| postcard::from_bytes::<BulkMsg>(b).expect("a part"))
                .collect()
        };
        assert_eq!(
            read(vec![5]),
            vec![
                BulkMsg::PlantsPart {
                    realm: R,
                    face,
                    tx,
                    ty,
                    piece: k,
                    part: 0,
                    parts: 1,
                    bytes: vec![3, 1, 4]
                },
                BulkMsg::PlantsPart {
                    realm: R,
                    face,
                    tx,
                    ty,
                    piece: PLANTS_PIECE,
                    part: 0,
                    parts: 1,
                    bytes: vec![9, 9, 9]
                },
            ]
        );
        assert!(
            read(vec![7]).is_empty(),
            "another climate names none of them"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn the_eyes_needs_are_the_one_call_and_are_named_again_only_when_the_eye_moves() {
        use vd_terrain::fine::level::FineLevel;
        let body = crate::home_body(vd_physics::worldgen::HOME_SEED).expect("the home body");
        let band = (-6_000, 5_000, 0);
        let r = body.radius_m() + 2_000.0;
        let eye = [r * 0.6, r * 0.0, r * 0.8];
        let fine_eye = |eyes: Vec<[f64; 3]>| vd_client::artifact_book::FineEye {
            realm: R,
            digest: [1, 2],
            body: std::sync::Arc::new(body),
            band,
            eyes,
        };
        let one = needs_of(&fine_eye(vec![eye]));
        let near_lead = needs_of(&fine_eye(vec![eye, [eye[0] + 50.0, eye[1], eye[2]]]));
        assert_eq!(one, near_lead);
        let pixel = vd_core::geometry::drawable_theta_min_rad();
        let call = |level: FineLevel| -> Vec<(FineTile, u8)> {
            vd_terrain::artifact::fine_needs_of_head(level, &body, band, [0.6, 0.0, 0.8], r, pixel)
                .into_iter()
                .map(|((f, tx, ty), k)| ((level.id(), f, tx, ty), k))
                .collect()
        };
        let mut expected = call(FineLevel::L1);
        expected.extend(call(FineLevel::L2));
        assert!(!expected.is_empty());
        assert_eq!(one, expected);
        let root = temp_root("plan");
        let mut cache = DiskCache::open(&root, 64).expect("a cache");
        cache.plan_eyes(&[fine_eye(vec![eye])]);
        assert_eq!(cache.counts().plans, 0, "no head names the artifact");
        let _ = cache.pass(&head(R, [1, 2]));
        cache.plan_eyes(&[fine_eye(vec![eye]), fine_eye(vec![])]);
        assert_eq!(cache.counts().plans, 1);
        for _ in 0..PLAN_EVERY_STEPS {
            let _ = cache.read_planned(READ_BYTES_A_STEP);
        }
        cache.plan_eyes(&[fine_eye(vec![[eye[0] + 500.0, eye[1], eye[2]]])]);
        assert_eq!(
            cache.counts().plans,
            1,
            "the eye moved less than a kilometre"
        );
        cache.plan_eyes(&[fine_eye(vec![[eye[0] + 2_000.0, eye[1], eye[2]]])]);
        assert_eq!(cache.counts().plans, 2);
        let _ = std::fs::remove_dir_all(&root);
    }
}
