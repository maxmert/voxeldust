//! ★ THE CANOPY PLANES BUILT AHEAD (ruling B379, the owner: "Tabulate + ahead"). MEASURED with the system's sampler on a fast
//! descent: every terrain builder spent 85–100 % of its time making 16 m canopy planes inside the pieces' own builds
//! (`crate::ecotone::Field`'s plane, the law at each of a tile's 512² cells), a piece 0.6–1.9 s against 0.11–0.14 s once the
//! planes stood, and the builders waited for each other's planes. Now a plane is made AHEAD, by its own low-priority builders,
//! as soon as its 16 m tile lands, and a piece's build never makes one nor waits for one: it reads the plane kept, the 128 m
//! level's law where none is made yet, and is built again once its planes are (`crate::chunks::ChunkLane`'s canopy wait).
//!
//! - **WHAT IS BUILT**: every 16 m tile the realm's book holds at its finest level, once ([`state`] names the realm's newest
//!   ground; the builder reads which tiles it holds), and every plane a piece's build found missing or made before a neighbour
//!   landed ([`ask`]) — the asks first, then the landed tiles nearest the realm's eye ([`set_eye`]), else in their order.
//! - **WHO BUILDS**: [`threads`] threads (`VD_CANOPY_AHEAD_THREADS`, two by default; `VD_CANOPY_AHEAD=0` none — the pieces then
//!   make and wait for their planes as before), each running [`run_builder`] after the host's start step ([`set_start_step`]:
//!   the client's program lowers them below the terrain builders, as the solves are lowered).
//! - **THE PIECES' SWITCH**: [`running`] — only while a builder runs does a piece's build read ahead, so a host with no builder
//!   (a bench, a test) builds as before.
//!
//! ★ AND THE 128 m LEVEL'S (ruling B399, rungs 7–8): every 128 m tile the realm's book holds at its finest level gets its plane too,
//! so a rung-7 or rung-8 piece draws the canopy and the bare rock at its own columns (the far rungs' words come from the shard).
//! A plane is named by its level and its tile ([`PlaneKey`]).
//!
//! Client-only: no wire, no store, no world change; the planes are the same planes.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use vd_core::pose::RealmId;
use vd_terrain::BodyDefinition;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::substance::SubstanceWords;

use crate::artifact_book::ArtifactCache;

/// The builders by default (ruling B379: one or two, under the terrain builders).
pub const DEFAULT_THREADS: usize = 2;

/// ★ A CANOPY PLANE'S NAME (ruling B399): its fine level and its tile on that level.
pub type PlaneKey = (FineLevel, TileKey);

/// ★ A REALM'S GROUND AS THE BUILDER AHEAD READS IT: its body, its newest artifact and its substance words (the plane's
/// [`crate::ecotone::Field`]'s inputs).
pub struct AheadContext {
    pub realm: RealmId,
    pub body: Arc<BodyDefinition>,
    pub artifact: Arc<ArtifactCache>,
    pub words: SubstanceWords,
}

/// The builders' queue.
#[derive(Default)]
struct Queue {
    /// Each realm's newest ground.
    contexts: BTreeMap<RealmId, Arc<AheadContext>>,
    /// The realms whose ground changed since the builders last read which tiles it holds.
    fresh: BTreeSet<RealmId>,
    /// The tiles each realm's book was seen holding at its finest level (each queued once on landing).
    seen: BTreeMap<RealmId, BTreeSet<PlaneKey>>,
    /// The planes the pieces asked for, in the order asked, and the set of them.
    asked: VecDeque<(RealmId, PlaneKey)>,
    asked_set: BTreeSet<(RealmId, PlaneKey)>,
    /// The landed tiles not yet built, in the order seen.
    landed: Vec<(RealmId, PlaneKey)>,
    /// Each realm's drawn eye in its body's frame (m).
    eyes: BTreeMap<RealmId, [f64; 3]>,
    closed: bool,
}

/// The queue and its wake.
fn queue() -> &'static (Mutex<Queue>, Condvar) {
    static QUEUE: OnceLock<(Mutex<Queue>, Condvar)> = OnceLock::new();
    QUEUE.get_or_init(|| (Mutex::new(Queue::default()), Condvar::new()))
}

fn lock() -> std::sync::MutexGuard<'static, Queue> {
    queue()
        .0
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The builders running now.
static RUNNING: AtomicUsize = AtomicUsize::new(0);

/// The host's start step for a builder's thread ([`set_start_step`]).
static START_STEP: OnceLock<fn()> = OnceLock::new();

/// ★ THE BUILDERS ASKED FOR (`VD_CANOPY_AHEAD=0` none; `VD_CANOPY_AHEAD_THREADS=<n>`, [`DEFAULT_THREADS`] unset), read once.
#[must_use]
pub fn threads() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        threads_of(
            std::env::var("VD_CANOPY_AHEAD").ok().as_deref(),
            std::env::var("VD_CANOPY_AHEAD_THREADS").ok().as_deref(),
        )
    })
}

/// [`threads`] from the two variables' values.
fn threads_of(ahead: Option<&str>, count: Option<&str>) -> usize {
    if ahead.is_some_and(|v| v.trim() == "0") {
        return 0;
    }
    count
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(DEFAULT_THREADS)
}

/// ★ WHETHER A BUILDER AHEAD RUNS (the pieces' switch: only then does a piece's build read the planes ahead).
#[must_use]
pub fn running() -> bool {
    RUNNING.load(Ordering::Relaxed) > 0
}

/// ★ THE HOST'S START STEP for each builder's thread (the client's program: its scheduling class under the terrain builders'),
/// stated once before the builders start; a second statement is ignored.
pub fn set_start_step(step: fn()) {
    let _ = START_STEP.set(step);
}

/// ★ A REALM'S NEWEST GROUND (the lane's, with every change of its artifact): the builders read which 16 m tiles it holds and
/// queue each new one. Nothing while no builder is asked for.
pub fn state(
    realm: RealmId,
    body: Arc<BodyDefinition>,
    artifact: Arc<ArtifactCache>,
    words: SubstanceWords,
) {
    if threads() == 0 {
        return;
    }
    {
        let mut q = lock();
        q.contexts.insert(
            realm,
            Arc::new(AheadContext {
                realm,
                body,
                artifact,
                words,
            }),
        );
        q.fresh.insert(realm);
    }
    queue().1.notify_all();
}

/// ★ A PLANE A PIECE'S BUILD WAITS FOR (missing, or made before a neighbour landed): asked once until a builder takes it.
pub fn ask(realm: RealmId, key: PlaneKey) {
    if !running() {
        return;
    }
    {
        let mut q = lock();
        if q.asked_set.insert((realm, key)) {
            q.asked.push_back((realm, key));
        }
    }
    queue().1.notify_all();
}

/// ★ A REALM'S DRAWN EYE in its body's frame (m), each frame: the landed tiles nearest it are built first.
pub fn set_eye(realm: RealmId, eye: [f64; 3]) {
    if !running() {
        return;
    }
    lock().eyes.insert(realm, eye);
}

/// Forget a realm: its ground, its tiles and its asks.
pub fn forget(realm: RealmId) {
    let mut q = lock();
    q.contexts.remove(&realm);
    q.fresh.remove(&realm);
    q.seen.remove(&realm);
    q.eyes.remove(&realm);
    q.asked.retain(|(r, _)| *r != realm);
    q.asked_set.retain(|(r, _)| *r != realm);
    q.landed.retain(|(r, _)| *r != realm);
}

/// Close the builders: each leaves once its plane is done.
pub fn close() {
    lock().closed = true;
    queue().1.notify_all();
}

/// ★ ONE BUILDER'S LOOP (one thread; the host starts [`threads`] of them): the host's start step, then plane after plane until
/// [`close`].
pub fn run_builder() {
    if let Some(step) = START_STEP.get() {
        step();
    }
    RUNNING.fetch_add(1, Ordering::Relaxed);
    while let Some(job) = take() {
        // (A panic in the law ends that plane, never the builder: the pieces would wait for it for ever.)
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job.build()));
    }
    RUNNING.fetch_sub(1, Ordering::Relaxed);
}

/// ★ ONE PLANE TO MAKE: a tile of a realm's newest ground.
pub struct AheadJob {
    ctx: Arc<AheadContext>,
    key: PlaneKey,
}

impl AheadJob {
    /// The plane's level and tile.
    #[must_use]
    pub fn key(&self) -> PlaneKey {
        self.key
    }

    /// Make the plane (a fresh field a plane, so each plane reads its own cells first: the same plane whoever makes it);
    /// `false` where the realm's ground cannot read the law (no charter or climate record yet) or the tile is not held.
    #[must_use]
    pub fn build(&self) -> bool {
        let ctx = &*self.ctx;
        let Some(lattice) = ctx.body.macro_lattice() else {
            return false;
        };
        crate::ecotone::Field::new(&ctx.body, &ctx.artifact, ctx.realm, &lattice, ctx.words)
            .is_some_and(|mut f| f.build_plane_ahead(self.key))
    }
}

/// The next plane to make, waiting while there is none; `None` once closed.
fn take() -> Option<AheadJob> {
    let mut q = lock();
    loop {
        if q.closed {
            return None;
        }
        landed(&mut q);
        if let Some(job) = pick(&mut q) {
            return Some(job);
        }
        q = queue()
            .1
            .wait(q)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
    }
}

/// Queue each tile a changed realm's book now holds at its finest level and was not seen holding.
fn landed(q: &mut Queue) {
    let fresh = std::mem::take(&mut q.fresh);
    for realm in fresh {
        let Some(ctx) = q.contexts.get(&realm).cloned() else {
            continue;
        };
        let seen = q.seen.entry(realm).or_default();
        // ★ Each level's book (ruling B399: the 128 m level's finished tiles too).
        for (level, book) in [
            (FineLevel::L2, ctx.artifact.finer()),
            (FineLevel::L1, ctx.artifact.fine()),
        ] {
            let Some(book) = book else {
                continue;
            };
            let new: Vec<PlaneKey> = book
                .keys()
                .filter(|k| book.held_from(*k) == Some(0) && !seen.contains(&(level, *k)))
                .map(|k| (level, k))
                .collect();
            seen.extend(new.iter().copied());
            q.landed.extend(new.into_iter().map(|k| (realm, k)));
        }
    }
}

/// The next job: the oldest ask whose realm is held, else the landed tile nearest its realm's eye (the first seen without one).
fn pick(q: &mut Queue) -> Option<AheadJob> {
    while let Some((realm, key)) = q.asked.pop_front() {
        q.asked_set.remove(&(realm, key));
        if let Some(ctx) = q.contexts.get(&realm) {
            return Some(AheadJob {
                ctx: Arc::clone(ctx),
                key,
            });
        }
    }
    let mut best: Option<(usize, f64)> = None;
    for (i, (realm, key)) in q.landed.iter().enumerate() {
        let near = match (q.eyes.get(realm), q.contexts.get(realm)) {
            (Some(eye), Some(ctx)) => closeness(*eye, tile_dir(ctx, *key)),
            _ => 0.0,
        };
        if best.is_none_or(|(_, b)| near > b) {
            best = Some((i, near));
        }
    }
    let (i, _) = best?;
    let (realm, key) = q.landed.remove(i);
    let ctx = q.contexts.get(&realm)?;
    Some(AheadJob {
        ctx: Arc::clone(ctx),
        key,
    })
}

/// How near a direction stands to an eye: the cosine of the angle between them (one under the eye).
fn closeness(eye: [f64; 3], dir: Option<[f64; 3]>) -> f64 {
    let Some(d) = dir else {
        return -2.0;
    };
    let len = (eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2]).sqrt();
    if len <= 0.0 {
        return 0.0;
    }
    (eye[0] * d[0] + eye[1] * d[1] + eye[2] * d[2]) / len
}

/// The unit direction of a plane's tile's centre on a realm's ground; `None` with no book of its level.
fn tile_dir(ctx: &AheadContext, (level, key): PlaneKey) -> Option<[f64; 3]> {
    let book = match level {
        FineLevel::L1 => ctx.artifact.fine()?,
        FineLevel::L2 => ctx.artifact.finer()?,
    };
    Some(tile_centre_dir(
        key,
        book.side() as f64,
        f64::from(book.edge_cells()),
    ))
}

/// The unit direction of tile `key`'s centre, its side `side` cells of a face `edge` cells wide.
fn tile_centre_dir(key: TileKey, side: f64, edge: f64) -> [f64; 3] {
    let at = |t: i32| ((f64::from(t) + 0.5) * side / edge) * 2.0 - 1.0;
    vd_seed::bend::direction(key.face, at(key.tx), at(key.ty))
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_seed::bend::Face;

    fn key(tx: i32, ty: i32) -> TileKey {
        TileKey {
            face: Face::PosX,
            tx,
            ty,
        }
    }

    /// ★ The builders asked for: two unset, none under `VD_CANOPY_AHEAD=0`, the count where stated, two for a count that does
    /// not read.
    #[test]
    fn the_builders_asked_for() {
        assert_eq!(threads_of(None, None), DEFAULT_THREADS);
        assert_eq!(threads_of(Some("0"), Some("4")), 0);
        assert_eq!(threads_of(Some("1"), Some(" 3 ")), 3);
        assert_eq!(threads_of(None, Some("many")), DEFAULT_THREADS);
    }

    /// ★ A tile's centre: the middle tile of a face stands on the face's normal; a nearer tile is the nearer to an eye over it.
    #[test]
    fn the_nearest_tile_to_the_eye() {
        let mid = tile_centre_dir(key(1, 1), 4.0, 12.0);
        let n = Face::PosX.basis().n;
        for (m, a) in mid.iter().zip(n) {
            assert!((m - f64::from(a)).abs() < 1.0e-12, "{mid:?}");
        }
        let eye = [7.0e6, 0.0, 0.0];
        let edge = tile_centre_dir(key(0, 0), 4.0, 12.0);
        assert!(closeness(eye, Some(mid)) > closeness(eye, Some(edge)));
        assert!((closeness(eye, Some(mid)) - 1.0).abs() < 1.0e-12);
        assert_eq!(closeness(eye, None), -2.0);
        assert_eq!(closeness([0.0; 3], Some(mid)), 0.0);
    }

    /// A realm's ground whose 16 m book holds `tiles` at their finest level (a body two nodes on an edge, a tile a node).
    fn ground(realm: RealmId, tiles: &[(i32, i32)]) -> Arc<AheadContext> {
        let mut book = vd_terrain::fine::read::FineBook::with_side(
            vd_terrain::fine::level::FineLevel::L2,
            2,
            3,
            0,
        )
        .expect("a book");
        for &(tx, ty) in tiles {
            assert!(book.insert(
                key(tx, ty),
                vec![vec![400; 64], vec![400; 16], vec![400; 4]]
            ));
        }
        Arc::new(AheadContext {
            realm,
            body: Arc::new(vd_terrain::home::home_planet()),
            artifact: Arc::new(crate::surface::tests::tiny_cache(realm, 0, None).with_finer(book)),
            words: SubstanceWords {
                has_air: true,
                age_yr: 1,
                year_s: 1,
                p_sea_pa: None,
                scale_height_m: None,
            },
        })
    }

    /// ★ The asks go first, oldest first, once each; an ask for a realm with no ground is dropped; then the landed tiles — each
    /// queued once, the nearest the realm's eye first, in their order where no eye is stated; nothing to do, nothing taken.
    #[test]
    fn the_asks_first_then_the_landed_tile_nearest_the_eye() {
        let mut q = Queue::default();
        let realm = RealmId::Planet(5);
        assert!(pick(&mut q).is_none());
        q.contexts.insert(realm, ground(realm, &[(0, 0), (1, 1)]));
        q.fresh.insert(realm);
        landed(&mut q);
        let l2 = |tx, ty| (FineLevel::L2, key(tx, ty));
        assert_eq!(q.landed, vec![(realm, l2(0, 0)), (realm, l2(1, 1))]);
        q.fresh.insert(realm);
        landed(&mut q);
        assert_eq!(q.landed.len(), 2, "each tile queued once");
        q.asked = VecDeque::from([(RealmId::Planet(6), l2(9, 9)), (realm, l2(0, 0))]);
        assert_eq!(pick(&mut q).map(|j| j.key()), Some(l2(0, 0)), "the ask");
        let eye = tile_centre_dir(key(1, 1), 8.0, 16.0).map(|c| c * 7.0e6);
        q.eyes.insert(realm, eye);
        assert_eq!(
            pick(&mut q).map(|j| j.key()),
            Some(l2(1, 1)),
            "the nearest"
        );
        q.eyes.clear();
        assert_eq!(pick(&mut q).map(|j| j.key()), Some(l2(0, 0)));
        assert!(pick(&mut q).is_none());
        // A ground that cannot read the law (no charter, no climate record) makes nothing.
        let job = AheadJob {
            ctx: ground(realm, &[(0, 0)]),
            key: l2(0, 0),
        };
        assert!(!job.build());
    }
}
