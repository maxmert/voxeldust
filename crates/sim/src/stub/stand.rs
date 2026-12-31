//! ★ A BODY STANDS ON ITS REALM'S GROUND (the fine ground's way-in design §4.3 and its Q6, accepted by ruling B81; built
//! 2026-10-13, when the owner found hull 15 under the ground ruling B93 solved).
//!
//! A realm with ground (a planet, a moon) authors where its parked children stand. Their berths were written over the
//! ground of their day — hull 15's over the 8 km ground, a metre under its belly — and a finer ground solved later may
//! stand higher or lower there. The realm reads its own LIVE ground under each parked child (the fine tiles it holds,
//! the coarser ground elsewhere: what every client draws there) and stands the child on it, its belly
//! [`STAND_CLEARANCE_M`] over the highest ground under its footprint. The sim never names the generator: the composition
//! root injects a [`Ground`] (the shape of [`super::fine_ship::FineTiles`]).
//!
//! - **WHO STANDS.** A parked child (a berth this realm read at boot, or a child it adopted) stands when its belly is in
//!   the ground or within the clearance over it — a hull parked on a plain. A child parked high (a ship stopped over the
//!   planet) hovers and is never moved. A child the realm stood on its ground stays on it as the ground changes, lifted
//!   or lowered, until it flies: until its drive state leaves the place it was stood on, or moves.
//! - **WHEN.** Once, when the ground arrives (every parked child: the realm's first statement of where they stand), and
//!   then only for the children over a patch whose ground changed — a lookup, never a walk of every child (SL9). ★ Each one in its
//!   turn, so many a second ([`STANDS_PER_S`]; F8-17a, rule (j)): when the ground arrives so many children ask for theirs in each tick, and each one stands when that
//!   is here ([`Standing`], rule (t)).
//! - **WHAT IT KEEPS** (2026-11-23, the stand's cure). The first statement comes before the realm holds any fine tile, so
//!   it stands its children on the coarser ground; the fine ground under them joined the realm's ground only when a
//!   viewer's want named its tiles, and left it with the viewer (a client serving its own disk cache names nothing it
//!   holds: MEASURED 2026-11-21, a hull stood 82 m over the ground every client drew, and no crossing started). The realm
//!   now KEEPS the patches under its children ([`Ground::keep`]): the provider holds that ground whether anyone looks
//!   or not, so the children stand on the ground every client draws there. ★ F8-17a, rule (i): for as long as a child waits for its
//!   ground, or its ground carries it. One that rests on its final ground knows its words, and the realm lets it go ([`Standing`]).
//! - **THE GROUND UNDER A BODY IN THE LAW** (F8-15d; the step 1 plan's §3.122). A body that falls, walks or flies low
//!   is not in this book. Every read of a floor says where it reads ([`Ground::tread`]), and the provider holds the
//!   ground round that place for some seconds: for a hull, a walker and a crate alike, and with or without a viewer.
//! - **HOW FAST.** A change after the first statement follows the ground over [`STAND_RAMP_S`], the fine ground's own
//!   arrival ramp (ruling B18 Q7), so the body and the ground under it move together.
//! - **WHAT IT WRITES.** The parent's own lift for the child (SL1: the parent is the only writer), added to the centre it
//!   authored; a drive state at rest on that place moves with it.

use super::config::{a_tick, aoi_recheck_cadence};
use super::{RealmRegions, StubConfig};
use crate::directory::due_this_tick;
use crate::runtime::ClockSample;
use crate::stub::authored::MovingChildren;
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use vd_core::geometry::Boundary;
use vd_core::glam::{DQuat, DVec3};
use vd_core::kinematics::secs_since_epoch;
use vd_core::pose::RealmId;

/// The belly's clearance over the highest ground under a standing body's footprint, metres: the drawn surface stands
/// within the extractor's step of the field it is read from, and a metre keeps the belly out of it (the window stand's
/// own clearance, `examples/window_stand.rs`).
pub const STAND_CLEARANCE_M: f64 = 1.0;

/// The time a standing body takes to follow its ground to a new height, seconds: the fine ground's own arrival ramp
/// (ruling B18 Q7), so the body and the ground under it move together.
pub const STAND_RAMP_S: f64 = 0.5;

/// ★ HOW MANY PARKED CHILDREN THE REALM STANDS IN ONE SECOND (F8-17a, rule (j); ruling PH83; the step 1 plan's §3.127; the track's number under
/// PH30). At its turn a child reads its whole floor, and the law steps it for one second before it rests (ruling PH-Q11). So at most so many of
/// them are awake for the stand at one time, and they cost their realm some 6 ms a tick for as long as it lasts (RUN: fifteen hundred ships, each at a place of its own). The others stay
/// where they stand until their turn comes. Whoever pushes a stick waits for no turn. ★ As many ask for their ground in a second (rule (t)).
///
/// **Example.** A planet's computer starts, and a thousand ships are parked at one port. Without turns the law steps all of them in the same
/// second: 48 ms a tick, and 180 beside rivers (RUN). With turns the port takes five seconds, and nobody sees it, because each ship stands at its
/// berth meanwhile.
pub const STANDS_PER_S: usize = 200;

/// ★ HOW LONG THE LINE OF THOSE WHOSE TURN COMES MAY BE while new ones ask for their ground, in ticks of the stand (rule (t)): the ticks in which the disk has a tile, so the line
/// is never empty while somebody waits. A longer one would only hold their ground in the memory. ★ And so many turns a tick has for each child that it stands: a child whose
/// ground is not here yet costs its turn alone, and no floor.
const LINE_TICKS: usize = 4;

/// ★ HOW FAR AHEAD A BODY SAYS WHERE IT WILL READ ITS GROUND, seconds of its own flight (F8-15d, rule W; the step 1
/// plan's §3.122; the track's number under PH30): a tile is read back from the realm's own store in a few tenths of a
/// second, so the ground is there before the body is.
pub(crate) const TREAD_LEAD_S: f64 = 1.0;

/// ★ HOW FAR ROUND ITSELF A BODY THAT MOVES SAYS THAT ITS GROUND IS NEEDED, seconds of its own flight (F8-17a, rule (z); the step 1 plan's §3.127; the
/// track's number under PH30): the way that it can come, wherever it turns, while a tile is read back from the realm's own store.
pub(crate) const TREAD_ROUND_S: f64 = 0.25;

/// The footprint's samples along a body's length (its own `z`) and across it (its own `x`), as fractions of its half
/// extents — the window stand's five by three.
const ALONG: [f64; 5] = [-1.0, -0.5, 0.0, 0.5, 1.0];
const ACROSS: [f64; 3] = [-1.0, 0.0, 1.0];

/// ★ ONE PATCH OF THE GROUND (F8-15d; the step 1 plan's §3.122): the opaque id of a unit that the ground changes in,
/// and the word of the ground that the realm holds there now; nought where it holds none, and a coarser ground answers.
/// Equal words are one ground, in every life of the realm's shard, so a ground that leaves the memory and comes back is
/// no change.
///
/// **Example.** A crate rests on the home belt. The walkers leave, and an hour later a ship flies over: the tile is
/// read back with the word that the crate keeps, and the crate rests on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Patch {
    pub id: u64,
    pub word: u64,
}

impl Patch {
    /// The word of a ground that is not known (a row that was written before the words). No ground states it, so the
    /// first ground that comes there is another one. ★ As news (F8-17a, rule (i)): the realm took the record of the patch back, and
    /// nobody holds its ground. Who stands there asks for it again; what rests there by its word alone rests on.
    pub const UNKNOWN: u64 = u64::MAX;
}

/// The realm's own live ground, injected by the composition root; the sim reads radii.
pub trait Ground: Send + Sync {
    /// The live ground's radius along the unit direction `dir` (this realm's own frame), metres from its centre — the
    /// ground every client draws there; `None` where none is held.
    fn radius_m(&self, dir: DVec3) -> Option<f64>;
    /// ★ THE GROUND FOR A BODY'S STEP (F8-15d, rule W; the step 1 plan's §3.122): the radius that [`Ground::radius_m`]
    /// gives along `dir`, and whether a finer ground than the one that answers is ON ITS WAY from the realm's own
    /// store, for a body whose lowest point stands `low_m` from the centre (a body over every ground of the realm waits
    /// for none). A ground that the store lacks must be made: it is not on its way, and the one that answers stands
    /// (PH22). A ground that is whole from its start is never on its way.
    fn read(&self, dir: DVec3, low_m: f64) -> (Option<f64>, bool) {
        let _ = low_m;
        (self.radius_m(dir), false)
    }
    /// ★ ONE FLOOR (F8-17a, rule (f); ruling PH83; the step 1 plan's §3.127): the highest ground along `dirs`, the directions under a
    /// body's footprint, for a body whose lowest point stands `low_m` from the centre: [`Ground::read`] along each of them in
    /// their order, up to the first one along which no ground is held. A ground that can read them together for less states it here.
    fn highest(&self, dirs: &[DVec3], low_m: f64) -> (Option<f64>, bool) {
        let mut comes = false;
        let highest = dirs
            .iter()
            .map(|dir| {
                let (radius, coming) = self.read(*dir, low_m);
                comes |= coming;
                radius
            })
            .try_fold(f64::NEG_INFINITY, |hi, r| r.map(|r| hi.max(r)));
        (highest, comes)
    }
    /// ★ WHETHER THE GROUND SURELY STANDS UNDER A HEIGHT (F8-17a, rule (k); the step 1 plan's §3.127): along each of `dirs` no floor that
    /// [`Ground::highest`] can read now stands `top_m` metres from the centre or higher, and none waits for a finer ground there (rule W). A
    /// ground that does not know it says `false`, and its floors are read. The directions are made one by one, so the first one along which the
    /// ground can reach the height ends the question.
    fn is_under(&self, dirs: &mut dyn Iterator<Item = DVec3>, top_m: f64) -> bool {
        let _ = (dirs, top_m);
        false
    }
    /// The patches that the read along `dir` depends on, each with the word of the ground that the realm holds there
    /// now.
    fn patches(&self, dir: DVec3) -> Vec<Patch>;
    /// ★ THE PATCHES UNDER A FOOTPRINT (F8-17a, rule (t); the step 1 plan's §3.127): [`Ground::patches`] of each of `dirs`, each once. A ground that can
    /// name them together for less states it here.
    fn patches_under(&self, dirs: &[DVec3]) -> Vec<Patch> {
        let under = dirs.iter().flat_map(|dir| self.patches(*dir));
        let under: BTreeSet<Patch> = under.collect();
        under.into_iter().collect()
    }
    /// ★ THE GROUND'S GRIP along the unit direction `dir` (ruling B144 item 2, as the cure of S1.6's downhill defect amends
    /// it; the owner's word "Proceed with the cure", 2026-12-13): the friction coefficient of its surface there, stated by
    /// the ground. Every ground states Byerlee's rock law until the grip by the ground's kind (the step 1 plan's §3.25
    /// question 1a, after the first window session).
    fn grip(&self, dir: DVec3) -> f64;
    /// ★ WHETHER THE GROUND ALONG `dir` IS THE FINAL GROUND (ruling PH22, 2026-12-13: "We wait for the final ground to be
    /// loaded"): the finest level the body has there is held, so no later tile moves it. A parked child stands, and a
    /// walker born at login moves, only on final ground. A ground with one level only is final wherever it answers.
    ///
    /// **Example.** The home planet's shard holds the 128 m tile under a hull's berth but not yet the 16 m tile: its radius
    /// answers, its ground is not final, and the hull waits at its berth until the 16 m tile is held.
    fn final_at(&self, dir: DVec3) -> bool {
        let _ = dir;
        true
    }
    /// ★ WHAT THE FINAL GROUND UNDER A FOOTPRINT IS MADE OF (F8-17a, rule (t); rulings PH22 and PH83; the step 1 plan's §3.127): the ids of its patches, each
    /// once, and whether all of it is here ([`Ground::final_at`] along each of `dirs`). Where it is not here, a parked child waits: the realm keeps these patches, and a
    /// change of one of them brings the child here again. A ground that knows the patches of its final ground without the coarser ones names those alone.
    ///
    /// **Example.** A ship is parked over the edge of two 16 m tiles. The home planet's shard names these two, and not the 128 m tile under them. It names that one too
    /// where a 16 m tile can never be made: there the 128 m ground is the final one.
    fn final_ground(&self, dirs: &[DVec3]) -> (Vec<u64>, bool) {
        let ids = self.patches_under(dirs).into_iter().map(|patch| patch.id);
        (ids.collect(), dirs.iter().all(|dir| self.final_at(*dir)))
    }
    /// ★ THE PATCHES WHOSE GROUND CAME, OR WAS MADE AGAIN, since the last call, each with its word now. A ground that
    /// the realm only lets go of is not among them (F8-15d). ★ One whose record the realm took back while nobody held it is, with the
    /// word [`Patch::UNKNOWN`] (F8-17a, rule (i)).
    fn changed(&self) -> Vec<Patch>;
    /// ★ A FLOOR IS READ AT `at`, metres in the realm's own frame, for a body that reaches `own_m` from there (F8-15d;
    /// the step 1 plan's §3.122): the provider holds the ground round that place for some seconds from now, whoever
    /// reads it, with or without a viewer. Every read of a floor says it, so it must cost little where nothing is new.
    /// A ground that is whole from its start has nothing to do.
    ///
    /// **Example.** A crate that nobody watches falls toward the home belt. Its first floor read under the summits'
    /// height makes the planet's shard read the tiles under it back from its store, and it comes down on them. Where
    /// the store lacks a tile, it comes down on the coarser ground, and the ramp carries it once the tile is made.
    fn tread(&self, at: DVec3, own_m: f64) {
        let _ = (at, own_m);
    }
    /// ★ THE GROUND THE REALM'S CHILDREN WAIT FOR, KEPT (2026-11-23, the stand's cure): from now on the provider holds the ground of
    /// the patches of `begins` — reading or solving what it lacks —, with or without a viewer, until a later call names them in
    /// `ends`. Called where something changed, never once a tick, and it says the change alone (F8-17a, rule (i): with ten thousand
    /// parked ships each one that came to rest cost a pass over all of them).
    fn keep(&self, begins: &[u64], ends: &[u64]);
}

/// The injected ground: `None` until the realm's ground is here (a body still solving, a realm with no ground, a test
/// rig).
#[derive(Resource, Default)]
pub struct GroundSource(pub Option<Box<dyn Ground>>);

/// ★ WHETHER THE REALM'S GROUND COMES (the track's decision after ruling PH22, under PH23's condition; NOT RULED; the step
/// 1 plan's §3.26 "the ground that comes"): `true` while the realm will hold a ground that it does not hold yet. The
/// composition root states it: from the boot of a realm that draws itself in a body's frame (it does not know yet whether
/// its body has a solid surface), then by its told charter (a solid surface the recipe defines: its first solve begins),
/// and `false` when the ground is armed. While it is `true` and no ground is here, a body that only its facts or a nought
/// drive opened is not stepped, and a walker born at login waits, as over ground that is not final. A body in flight is
/// stepped and meets no floor (registered): to stop it would be a sim. ★ But before the charter, where the realm does not know
/// what pulls there either, it waits as over a ground that is read back (F8-16c, rule C-3: [`ground_here`]).
///
/// **Example.** A moon's first solve runs for an hour. A hull berthed over the moon states its facts before the moon's
/// charter comes: it holds its berth, is not a mover, and falls once onto the 16 m tile under it when that tile is held.
#[derive(Resource, Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GroundComing(pub bool);

impl std::fmt::Debug for GroundSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GroundSource")
            .field("present", &self.0.is_some())
            .finish()
    }
}

/// ★ THE GROUND OF A BODY'S REALM THAT DID NOT HEAR ITS CHARTER (F8-16c, rule C-3; [`ground_here`]): it is on its way.
struct BeforeTheCharter;

impl Ground for BeforeTheCharter {
    fn radius_m(&self, _: DVec3) -> Option<f64> {
        None
    }
    fn read(&self, _: DVec3, _: f64) -> (Option<f64>, bool) {
        (None, true)
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        Vec::new()
    }
    fn grip(&self, _: DVec3) -> f64 {
        0.0
    }
    fn final_at(&self, _: DVec3) -> bool {
        false
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// ★ THE GROUND THAT THE BODIES OF A REALM ARE STEPPED OVER (F8-16c, rule C-3; rulings PH55 and PH83; the step 1 plan's §3.126;
/// D-PHYS-1 (iiiiiiiiiii) and (ss)), one function for the walkers, the loose things and the ships: the realm's `source`. A body's
/// realm that did not hear its charter does not know what pulls there (`field`), nor its ground. There the ground is on its way
/// ([`GroundComing`]), so by rule W no body takes a step, and behind the charter each one takes the steps that it missed. With the
/// pull and without the ground (a first solve runs) a body in flight falls and meets no floor, as before (PH24).
///
/// **Example.** A planet's computer crashed, and a new one starts. A pilot flies into the planet's realm four ticks before the star
/// system told the charter. The ship hangs for those four ticks. Then it takes four steps of the planet's pull, and it is where it
/// would be. Before, it flew straight on with no pull, and in a long cut it flew through the planet.
pub(crate) fn ground_here<'a>(
    source: &'a GroundSource,
    coming: &GroundComing,
    field: &crate::stub::drive::RealmField,
) -> Option<&'a dyn Ground> {
    static ON_ITS_WAY: BeforeTheCharter = BeforeTheCharter;
    let on_its_way: &dyn Ground = &ON_ITS_WAY;
    let unheard = coming.0 & field.0.is_none();
    source.0.as_deref().or(unheard.then_some(on_its_way))
}

/// Where a parked child stands, as the realm holds it ([`RealmRegions::parked_at`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Parked {
    /// Its authored centre, metres in this realm's own frame.
    pub centre: DVec3,
    /// The lift this realm stands it on its ground with.
    pub lift: DVec3,
    /// The attitude it was parked in.
    pub facing: DQuat,
    /// Its bound.
    pub shape: Boundary,
}

/// One child following its ground: from one lift to another over [`STAND_RAMP_S`].
#[derive(Clone, Copy, Debug, PartialEq)]
struct Ramp {
    from: DVec3,
    to: DVec3,
    start_s: f64,
}

/// ★ THE REALM'S STANDING BOOK: which children it moves over its ground and reads the ground under (S1.5: every parked
/// child it entered into the law, falling or at rest), the patches each one's footprint reads (the lookup a changed patch
/// is answered by: its support events), and the children its ground carries now.
///
/// ★ WHOSE GROUND THE REALM HOLDS IN ITS MEMORY (F8-17a, rule (i); ruling PH83; the step 1 plan's §3.127; D-PHYS-1 (hhhhhhhhhhh)):
/// - A child that WAITS for its ground, and one that its ground carries: the patches under it are kept. It waits at its berth until its
///   final ground is here, at rest over a patch that changed, and at rest on a coarser ground while a finer one can come.
/// - A child that the law steps says at each step where it is ([`Ground::tread`]): nothing is kept for it here.
/// - A child AT REST ON ITS FINAL GROUND knows the words of its patches, as a crate at rest does: the realm lets them go. The same
///   ground that comes back does not concern it.
/// - ★ Who can take off at any tick keeps its ground: a child at rest that somebody is in says once a beat where it stands, as a body
///   does that the law steps ([`stand_on_ground`]).
///
/// **Example.** A thousand ships are parked at a thousand places of the home planet, and one place is a tile of 1.4 MB. An hour later nobody is
/// near them, and the planet's computer holds none of these tiles. A lake drains, and the tile under one of them is made again: that ship asks
/// for its ground, stands on it, and lets it go. A pilot who sat in their parked ship for the hour pushes the stick, and the ship moves in that tick.
///
/// ★ WHO STANDS WHEN (F8-17a, rules (j) and (t); ruling PH83; the step 1 plan's §3.127):
/// - When the realm's ground arrives, each parked child ASKS for the final ground under it once: so many in a tick as the realm stands in a tick, and none while the line is long.
/// - A child whose ground is here JOINS THE LINE, and so does each one under which the ground changed. Who comes first has the first turn. At most [`STANDS_PER_S`] of them read
///   their floor in a second. One whose ground is not here at its turn asks for it, and joins the line again when that comes.
/// - A child that somebody is in goes before the ones that did not ask yet.
///
/// WHY. The children had their turns by their numbers, round and round: in the first round each one asked, in the second one it stood. So three thousand ships at places of their
/// own needed two rounds, and the ground of all of them came into the memory before the first one stood (an independent reader found it; RUN: 6 000 tiles). Now each one's ground
/// is there for its own turn alone, and a ship whose tile must be made first holds up nobody.
#[derive(Resource, Debug, Default)]
pub struct Standing {
    seeded: bool,
    /// ★ The children that did not ask for their ground yet, and the line of those whose turn comes.
    fresh: BTreeSet<RealmId>,
    line: Line,
    /// The children at rest over each patch.
    on_patch: BTreeMap<u64, BTreeSet<RealmId>>,
    /// The patches under each child at rest, each with the word of the ground that the child knows there.
    patches_of: BTreeMap<RealmId, Vec<Patch>>,
    ramps: BTreeMap<RealmId, Ramp>,
    /// ★ The patches that the realm keeps, each with the children that wait for its ground or that it carries; and those of each such child.
    kept: BTreeMap<u64, BTreeSet<RealmId>>,
    kept_for: BTreeMap<RealmId, Vec<u64>>,
    /// The patches whose keep turned since the realm last said so to its ground ([`Ground::keep`]), each with whether it was kept then.
    turned: BTreeMap<u64, bool>,
    /// ★ G-SCALE (S1.5): the children the ramp moved in its last pass.
    carried_last: u64,
    /// ★ THE PATCHES WHOSE GROUND CHANGED AT THIS TICK (S1.8; the step 1 plan's §3.45 item 6): the stand stays the one
    /// caller of [`Ground::changed`] (the call drains the ground's list), and it leaves the list here for the loose
    /// things' pass later in the same tick.
    changed_now: Vec<Patch>,
}

/// ★ THE LINE OF THE CHILDREN WHOSE TURN COMES: who came first has the first turn, and who stands in it already keeps that place. So nobody waits for good behind one whose ground
/// changes again and again, or behind new ones that come in each tick.
#[derive(Debug, Default)]
struct Line {
    order: VecDeque<RealmId>,
    /// The same names, to look one up.
    inside: BTreeSet<RealmId>,
}

impl Line {
    fn joins(&mut self, child: RealmId) {
        if self.inside.insert(child) {
            self.order.push_back(child);
        }
    }

    fn next(&mut self) -> Option<RealmId> {
        let child = self.order.pop_front()?;
        self.inside.remove(&child);
        Some(child)
    }
}

impl Standing {
    /// ★ G-SCALE (S1.5): the children the realm's ground carried in the stand's last pass.
    #[must_use]
    pub fn carried_last(&self) -> u64 {
        self.carried_last
    }

    /// Whether a change of the ground brings `child` its turn: it rests on patches that it knows, it waits for its ground, or its ground carries it. (One that the law
    /// steps meets its ground at each step.)
    #[must_use]
    pub fn stands(&self, child: RealmId) -> bool {
        self.patches_of.contains_key(&child) | self.kept_for.contains_key(&child)
    }

    /// Whether the realm's ground carries `child` over the ramp now.
    #[must_use]
    pub fn ramps(&self, child: RealmId) -> bool {
        self.ramps.contains_key(&child)
    }

    /// ★ THE PATCHES WHOSE GROUND CHANGED AT THIS TICK (S1.8), as the stand's pass of this tick read them; empty where the
    /// realm holds no ground.
    #[must_use]
    pub fn changed_now(&self) -> &[Patch] {
        &self.changed_now
    }

    /// ★ The children that a change of `patches` concerns, each once: over such a patch those that wait for its ground or are carried by it; and those at rest that
    /// know another ground there. (The ground that a child rests on can only have come back into the memory. And one that asks for its ground hears of that alone.)
    fn over(&self, patches: &[Patch]) -> BTreeSet<RealmId> {
        let mut over = BTreeSet::new();
        for patch in patches {
            over.extend(self.kept.get(&patch.id).into_iter().flatten().copied());
            let there = self.on_patch.get(&patch.id).into_iter().flatten();
            let hears = |child: &&RealmId| {
                // (News of an older ground would begin its ramp anew.)
                !self.kept_for.contains_key(*child) & !self.patches_of[*child].contains(patch)
            };
            over.extend(there.filter(hears).copied());
        }
        over
    }

    /// ★ THE CHILDREN THAT DID NOT ASK YET ASK FOR THEIR GROUND (rule (t)): at most `most` of them, and none while the line is long ([`LINE_TICKS`]). One whose ground is
    /// here joins the line; for the others the realm keeps it, and its coming brings their turn. (One that a pilot took off already says itself where it is.)
    fn ask(
        &mut self,
        ground: &dyn Ground,
        regions: &RealmRegions,
        driven: &MovingChildren,
        most: usize,
    ) {
        for _ in 0..most {
            if self.line.inside.len() >= LINE_TICKS * most {
                return;
            }
            let Some(child) = self.fresh.pop_first() else {
                return;
            };
            let parked = regions
                .parked_at(child)
                .filter(|_| !driven.law_steps(child));
            let Some((_, dirs)) = parked.as_ref().and_then(stance) else {
                continue;
            };
            let (needs, is_here) = ground.final_ground(&dirs);
            if is_here {
                self.line.joins(child);
            } else {
                self.waits(child, needs);
            }
        }
    }

    /// The child is gone from the realm: its ramp and its ground go with it. (Its name can stay among those that ask and in the line: its turn finds nobody.)
    fn forget(&mut self, child: RealmId) {
        self.ramps.remove(&child);
        self.unlink(child);
    }

    /// The child's patches leave the lookup, and nothing is kept for it.
    fn unlink(&mut self, child: RealmId) {
        self.lets_go(child);
        for p in self.patches_of.remove(&child).unwrap_or_default() {
            leaves(&mut self.on_patch, p.id, child);
        }
    }

    /// ★ THE PATCHES UNDER A CHILD AT REST (S1.5), read along its footprint's directions, each with the word of its ground now: the lookup a changed patch is
    /// answered by. Nothing is kept for the child ([`Standing::waits`] does).
    fn link(&mut self, ground: &dyn Ground, child: RealmId, dirs: &[DVec3]) {
        let patches = ground.patches_under(dirs);
        self.unlink(child);
        for p in &patches {
            self.on_patch.entry(p.id).or_default().insert(child);
        }
        self.patches_of.insert(child, patches);
    }

    /// ★ The child waits for its ground, or its ground carries it: the patches `needs`, which its final ground is made of, are kept from now on, and no other ones for it
    /// (rules (i) and (t)).
    fn waits(&mut self, child: RealmId, needs: Vec<u64>) {
        self.lets_go(child);
        for id in &needs {
            self.turns(*id);
            self.kept.entry(*id).or_default().insert(child);
        }
        self.kept_for.insert(child, needs);
    }

    /// ★ The law steps the child, or it rests on the ground that it knows: nothing is kept for it (rule (i)).
    fn lets_go(&mut self, child: RealmId) {
        for id in self.kept_for.remove(&child).unwrap_or_default() {
            self.turns(id);
            leaves(&mut self.kept, id, child);
        }
    }

    /// The keep of a patch turns: whether it was kept when the realm last said so to its ground is noted.
    fn turns(&mut self, id: u64) {
        let was_kept = self.kept.contains_key(&id);
        self.turned.entry(id).or_insert(was_kept);
    }

    /// ★ THE KEPT GROUND: the patches whose keep began, and those whose keep ended, since the last call are stated to the ground
    /// ([`Ground::keep`]) — once a change, never once a tick, and the change alone.
    fn keep(&mut self, ground: &dyn Ground) {
        let mut news: [Vec<u64>; 2] = Default::default();
        for (patch, was_kept) in std::mem::take(&mut self.turned) {
            if was_kept != self.kept.contains_key(&patch) {
                news[usize::from(was_kept)].push(patch);
            }
        }
        let [begins, ends] = news;
        if !(begins.is_empty() & ends.is_empty()) {
            ground.keep(&begins, &ends);
        }
    }

    /// ★ ONE CHILD AGAINST ITS GROUND, AT ITS TURN (S1.5: rest by law; rulings PH-Q3, B81 Q6): its first turn, or one behind a change of a
    /// patch under it. Whether its floor was read: such a turn is one of the realm's stands ([`STANDS_PER_S`]).
    ///
    /// - An AWAKE child (a pilot's hull, a body that falls or settles) meets its ground by the law's contact, read live
    ///   at each step: the stand has nothing to do.
    /// - A child AT REST whose floor moved by more than the contact's slop leaves the rest set at this tick, and the ramp
    ///   carries it to its new floor; a child the ramp carries follows the newest ground.
    /// - A child not yet in the law (its realm could not answer its support before; ★ PH22: or only its facts or a nought
    ///   drive opened its entry): over ground that is not held it waits; in its ground or within the clearance over it, it stands — at once at its first turn, else over the
    ///   ramp — and enters the law awake; ★ HIGHER, NOTHING SUPPORTS IT: it enters the law awake at its berth and falls
    ///   (PH-Q3; today's "parked high, it hovers" is deleted).
    /// - ★ ONLY ON FINAL GROUND (PH22): a child at rest or not yet in the law whose footprint is not all on final ground
    ///   ([`Ground::final_ground`]) waits — it is not stood, not carried and does not enter the law — until the change that
    ///   brings its final ground. Example: at the shard's start a hull parked 100 m over a valley waits at its berth until
    ///   the 16 m tile under it is held, then falls once onto the valley floor.
    fn settle(
        &mut self,
        ground: &dyn Ground,
        regions: &mut RealmRegions,
        driven: &mut MovingChildren,
        child: RealmId,
        now_s: f64,
    ) -> bool {
        let Some(parked) = regions.parked_at(child) else {
            self.forget(child); // it left while it stood in the line
            return false;
        };
        let Some((at, dirs)) = stance(&parked) else {
            return false; // a child at the realm's very centre stands on no ground
        };
        if driven.law_steps(child) {
            self.unlink(child);
            return false; // the law moves it, and meets its ground by the contact
        }
        // ★ IN THE LAW (PH22; the step 1 plan §3.26 item 4): the stand entered it, a push woke it, or a crossing brought it.
        // A child whose facts or nought drive alone opened its entry is not: it is parked at its berth, as a child with no
        // entry, until this stand enters it on its final ground (the old ground's berth may lie under the new).
        let in_law = driven.in_law(child);
        // (Its ground was here when it asked for it: the realm's first statement of where it stands.)
        let first = !self.kept_for.contains_key(&child);
        let (needs, is_here) = ground.final_ground(&dirs);
        self.waits(child, needs);
        if !is_here {
            // ★ IT WAITS FOR ITS FINAL GROUND (PH22): its patches stay kept, and their change brings it here again.
            tracing::info!(
                ?child,
                radius_m = at.length(),
                "a child waits for its final ground (PH22)"
            );
            return false;
        }
        let Some((need, up)) = floor_of(ground, at, parked.shape, parked.facing) else {
            return true; // some of its ground is not held: it waits for the change that brings it
        };
        let to = up * need - parked.centre;
        if driven.rests(child) {
            if (at.length() - need).abs() <= vd_core::law::CONTACT_SLOP_M {
                self.link(ground, child, &dirs);
                return true; // its floor did not move: it rests on, and knows its new ground
            }
            // ★ ITS SUPPORT CHANGED (S1.5): it leaves the rest set at this tick; its ground carries it (B81 Q6).
            tracing::info!(
                ?child,
                from_radius_m = at.length(),
                to_radius_m = need,
                "a resting child's support changed: its ground carries it"
            );
            driven.carry_on_ground(child);
        }
        if in_law {
            self.ramp(child, parked.lift, to, now_s);
            return true;
        }
        if at.length() > need + STAND_CLEARANCE_M {
            // ★ NOTHING SUPPORTS IT (PH-Q3): it enters the law at its berth and falls (a child already in it falls on).
            tracing::info!(
                ?child,
                radius_m = at.length(),
                floor_m = need,
                "a parked child over its ground enters the law and falls (PH-Q3)"
            );
            driven.enter_law(child, parked.facing, regions.stood_place(child));
            self.lets_go(child);
            return true;
        }
        tracing::info!(
            ?child,
            from_radius_m = at.length(),
            to_radius_m = need,
            first,
            "a parked child stands on its realm's ground (ruling B81 Q6)"
        );
        if first {
            put(regions, driven, child, to);
            land(regions, driven, child);
            driven.enter_law(child, parked.facing, regions.stood_place(child));
            self.lets_go(child);
        } else {
            self.ramp(child, parked.lift, to, now_s);
        }
        true
    }

    /// The ground carries `child` from the lift `from` to the lift `to`, from `now_s`.
    fn ramp(&mut self, child: RealmId, from: DVec3, to: DVec3, start_s: f64) {
        self.ramps.insert(child, Ramp { from, to, start_s });
    }

    /// ★ THE RAMPS ONE TICK ON (B81 Q6): each child its ground carries follows it; at the ramp's end it lands, and the law
    /// holds it on its floor (a child not yet in the law enters it there). A child that a push woke in the ramp flies:
    /// its ramp ends. The count of the children the ramp moved.
    fn step(&mut self, regions: &mut RealmRegions, driven: &mut MovingChildren, now_s: f64) -> u64 {
        let (mut done, mut flown, mut moved) = (Vec::new(), Vec::new(), 0_u64);
        for (&child, ramp) in &self.ramps {
            if driven.law_steps(child) {
                flown.push(child);
                continue;
            }
            moved += 1;
            let t = ((now_s - ramp.start_s) / STAND_RAMP_S).clamp(0.0, 1.0);
            put(regions, driven, child, ramp.from.lerp(ramp.to, t));
            if t >= 1.0 {
                done.push(child);
            }
        }
        for child in done {
            self.ramps.remove(&child);
            self.lets_go(child);
            land(regions, driven, child);
            if driven.in_law(child) {
                driven.land_on_floor(child);
            } else {
                driven.enter_law(child, regions.facing_of(child), regions.stood_place(child));
            }
        }
        for child in flown {
            self.ramps.remove(&child);
            self.lets_go(child);
        }
        moved
    }
}

/// `child` leaves the set of `patch`, and a set that is empty leaves the lookup.
fn leaves(lookup: &mut BTreeMap<u64, BTreeSet<RealmId>>, patch: u64, child: RealmId) {
    let there = lookup.entry(patch).or_default();
    there.remove(&child);
    if there.is_empty() {
        lookup.remove(&patch);
    }
}

/// ★ A CHILD RESTS (S1.5; the plan §3.23), at the tick the law rests it: its rest place and facing fold into the centre this
/// realm authors for it ([`RealmRegions::rest_at`]), and the standing book reads its patches again at its rest place, so
/// a change of its support wakes it. ★ On its final ground nothing is kept for it; on a coarser one it waits for the finer one (rule (i),
/// [`Standing`]). A realm with no ground has no book to read.
pub(crate) fn rested(
    standing: &mut Standing,
    ground: Option<&dyn Ground>,
    regions: &mut RealmRegions,
    driven: &MovingChildren,
    child: RealmId,
) {
    let Some(motion) = driven.motion_of(child) else {
        return;
    };
    regions.rest_at(child, motion.place(), motion.orient());
    let (Some(ground), Some(parked)) = (ground, regions.parked_at(child)) else {
        return;
    };
    let Some((_, dirs)) = stance(&parked) else {
        return;
    };
    standing.link(ground, child, &dirs);
    let (needs, is_here) = ground.final_ground(&dirs);
    if !is_here {
        standing.waits(child, needs);
    }
}

/// Where a parked child stands, and the directions under its footprint there; `None` at the realm's very centre, where it stands on no ground.
fn stance(parked: &Parked) -> Option<(DVec3, Vec<DVec3>)> {
    let at = parked.centre + parked.lift;
    at.try_normalize()?;
    let (half, axes) = box_of(parked.shape, parked.facing);
    Some((at, footprint(at, half, axes).collect()))
}

/// The child stood at `lift`: the realm's lift, and its authored motion with it, at its stood place.
fn put(regions: &mut RealmRegions, driven: &mut MovingChildren, child: RealmId, lift: DVec3) {
    regions.set_lift(child, lift);
    driven.stand_at(child, regions.stood_place(child).0);
}

/// The stand lands: the lift folds into the child's authored centre ([`RealmRegions::fold_lift`]), and its authored
/// motion stands at that centre (its stood place, read AFTER the fold, with no lift left).
fn land(regions: &mut RealmRegions, driven: &mut MovingChildren, child: RealmId) {
    regions.fold_lift(child);
    driven.stand_at(child, regions.stood_place(child).0);
}

/// ★ THE FLOOR UNDER A BODY (rulings B81 Q6 and B143): the radius its centre stands at on its realm's ground — the highest
/// ground under its footprint, how far it reaches below its centre along the radial "up", and [`STAND_CLEARANCE_M`] —
/// with that up. The ONE rule a parked child is stood by and an integrated one rests on (the law's contact), so the two
/// never disagree. `None` where some of its ground is not held, or at the realm's very centre.
pub(crate) fn floor_of(
    ground: &dyn Ground,
    at: DVec3,
    shape: Boundary,
    facing: DQuat,
) -> Option<(f64, DVec3)> {
    floor_under(ground, at, shape, facing).map(|(floor, up)| (floor + STAND_CLEARANCE_M, up))
}

/// ★ THE FLOOR UNDER A BODY WITH NO CLEARANCE (the physics track's S1.6): the highest ground under its footprint and how
/// far it reaches below its centre along the radial "up" — [`floor_of`] without the belly's clearance. A walker stands on
/// it: its feet on the ground, its eye its body's reach over them. `None` where some of its ground is not held, or at the
/// realm's very centre.
pub(crate) fn floor_under(
    ground: &dyn Ground,
    at: DVec3,
    shape: Boundary,
    facing: DQuat,
) -> Option<(f64, DVec3)> {
    let (read, _) = highest_under(ground, at, shape, facing);
    read.map(|(highest, below, up)| (highest + below, up))
}

/// The highest ground under a body's footprint, how far it reaches below its centre along the radial "up", and that up;
/// `None` where some of its ground is not held, or at the realm's very centre. ★ And whether one of these reads
/// answered from a coarser ground while the finer one is on its way (rule W; [`Ground::read`]).
fn highest_under(
    ground: &dyn Ground,
    at: DVec3,
    shape: Boundary,
    facing: DQuat,
) -> (Option<(f64, f64, DVec3)>, bool) {
    let up = at.normalize_or_zero();
    if up == DVec3::ZERO {
        return (None, false);
    }
    ground.tread(at, shape.circumscribed_extent());
    let (half, axes) = box_of(shape, facing);
    let below = support(half, axes, up);
    let low_m = at.length() - below;
    let dirs: Vec<DVec3> = footprint(at, half, axes).collect();
    let (highest, comes) = ground.highest(&dirs, low_m);
    (highest.map(|highest| (highest, below, up)), comes)
}

/// ★ A BODY SAYS WHERE IT IS AND WHERE IT WILL BE (F8-15d, rule W; the step 1 plan's §3.122): the ground round its
/// place, and round the place that its velocity takes it to in [`TREAD_LEAD_S`]; and round each of them the way of [`TREAD_ROUND_S`] (F8-17a,
/// rule (z)). So a flight finds its ground held, and one that turns too.
///
/// **Example.** A hull flies at 7.9 km/s, 100 m over the home planet's plain. Two kilometres round it are a quarter of
/// a second of its flight; the tiles under it were asked for a second before it came. A walker says a few metres.
pub(crate) fn tread_path(ground: &dyn Ground, at: DVec3, vel: DVec3, own_m: f64) {
    let round_m = own_m + vel.length() * TREAD_ROUND_S;
    ground.tread(at, round_m);
    ground.tread(at + vel * TREAD_LEAD_S, round_m);
}

/// ★ A BODY'S FLOOR ON ITS REALM'S GROUND, AS A FUNCTION OF ITS PLACE (the cure of S1.6's downhill defect, part B, B1;
/// the step 1 plan's §3.25): at any place, the highest ground under the body's footprint plus how far it reaches below its
/// centre and its clearance ([`floor_of`] for a parked hull, [`floor_under`] for a walker), the grip the ground states
/// there. The law reads it at the step's start, at the normal's two neighbours and at the step's end.
///
/// **Example.** Hull 15 on the home planet: its facing is its own, its clearance a metre, and the ground holds it by its
/// grip. A walker stands up along the radial wherever it is, with no clearance; its legs are its friction while its feet
/// hold, and the ground's grip brakes it while they slide (PH29).
pub(crate) struct BodyFloor<'a> {
    /// The realm's ground.
    pub ground: &'a dyn Ground,
    /// The body's bound.
    pub shape: Boundary,
    /// The body's facing; `None` for a body that stands up along the radial wherever it is (a walker).
    pub facing: Option<DQuat>,
    /// The belly's clearance over the ground, metres.
    pub clearance_m: f64,
    /// Whether the floor holds the body by its grip. A hull: always. A walker: only in a step in which its feet slide
    /// (PH29, the step 1 plan's §3.27); while they hold, its legs' push is the contact's friction and this is nought.
    pub friction: bool,
    /// ★ Whether one of the floors read here answered from a coarser ground while the finer one is on its way (rule W).
    pub comes: Cell<bool>,
}

impl vd_core::law::ContactFloor for BodyFloor<'_> {
    fn floor_at(&self, at: DVec3) -> Option<vd_core::law::FloorAt> {
        let facing = self
            .facing
            .unwrap_or_else(|| vd_core::kinematics::frame_from_up(at.normalize_or_zero()));
        let (read, comes) = highest_under(self.ground, at, self.shape, facing);
        self.comes.set(self.comes.get() | comes);
        let (highest, below, up) = read?;
        Some(vd_core::law::FloorAt {
            floor_m: highest + below + self.clearance_m,
            ground_m: highest,
            mu: if self.friction {
                self.ground.grip(up)
            } else {
                0.0
            },
        })
    }

    fn comes(&self) -> bool {
        self.comes.get()
    }

    /// ★ The ground along the footprint surely stands under the body's lowest point, its clearance and the contact's slop counted in
    /// ([`Ground::is_under`]). (The body said this tick where it is and where it will be, [`tread_path`]: so this question does not say it.)
    fn is_clear(&self, at: DVec3) -> bool {
        let Some(up) = at.try_normalize() else {
            return false; // the realm's very centre
        };
        let facing = self
            .facing
            .unwrap_or_else(|| vd_core::kinematics::frame_from_up(up));
        let (half, axes) = box_of(self.shape, facing);
        let lowest_m = at.length() - support(half, axes, up) - self.clearance_m;
        let top_m = lowest_m - vd_core::law::CONTACT_SLOP_M;
        self.ground.is_under(&mut footprint(at, half, axes), top_m)
    }
}

/// ★ A POINT BODY'S FLOOR (S1.8; the step 1 plan's §3.45 item 2): the ground under the body's centre, with no footprint and
/// no clearance, held by the grip the ground states there. It reads the ground once at a place (one radius and one grip),
/// not at the 15 points of a body's footprint. `None` where the ground is not held there, or at the realm's very centre.
///
/// **Example.** A piece of debris over the home planet's plain: its floor is the plain's radius under its centre, and
/// Byerlee's 0.85 holds it there.
pub(crate) struct PointFloor<'a> {
    /// The realm's ground.
    pub ground: &'a dyn Ground,
    /// ★ Whether one of the floors read here answered from a coarser ground while the finer one is on its way (rule W).
    pub comes: Cell<bool>,
}

impl vd_core::law::ContactFloor for PointFloor<'_> {
    fn floor_at(&self, at: DVec3) -> Option<vd_core::law::FloorAt> {
        let up = at.normalize_or_zero();
        if up == DVec3::ZERO {
            return None; // the realm's very centre has no ground under it
        }
        self.ground.tread(at, 0.0);
        let (radius, comes) = self.ground.read(up, at.length());
        self.comes.set(self.comes.get() | comes);
        let radius = radius?;
        Some(vd_core::law::FloorAt {
            floor_m: radius,
            ground_m: radius,
            mu: self.ground.grip(up),
        })
    }

    fn comes(&self) -> bool {
        self.comes.get()
    }

    /// ★ As [`BodyFloor`]'s, under the one point.
    fn is_clear(&self, at: DVec3) -> bool {
        let top_m = at.length() - vd_core::law::CONTACT_SLOP_M;
        let up = at.try_normalize();
        up.is_some_and(|up| self.ground.is_under(&mut std::iter::once(up), top_m))
    }
}

/// ★ WHETHER A BODY'S WHOLE FOOTPRINT AT `at` IS ON FINAL GROUND (ruling PH22; [`Ground::final_ground`]), for a body that waits for it at its place: it says where it is
/// ([`Ground::tread`]). ★ The standing book asks its ground itself, and treads nothing: the ground under a parked child that waits is kept, and it goes behind the ground of what
/// moves. (F8-17a, rule (i): it trod there before, so at a planet's start a player who logged in waited behind the ground of every parked ship.)
pub(crate) fn final_under(ground: &dyn Ground, at: DVec3, shape: Boundary, facing: DQuat) -> bool {
    ground.tread(at, shape.circumscribed_extent());
    let (half, axes) = box_of(shape, facing);
    let dirs: Vec<DVec3> = footprint(at, half, axes).collect();
    ground.final_ground(&dirs).1
}

/// A bound as a box in this realm's frame: its half extents and its three axes (a shell its enclosing cube).
fn box_of(shape: Boundary, facing: DQuat) -> (DVec3, [DVec3; 3]) {
    let (half, orient) = match shape {
        Boundary::Shell { r } => (DVec3::splat(r), facing),
        Boundary::Aabb { half } => (half, facing),
        Boundary::Obb { half, orient } => (half, facing * orient),
    };
    (
        half,
        [orient * DVec3::X, orient * DVec3::Y, orient * DVec3::Z],
    )
}

/// How far the box reaches below its centre along `up`: its belly.
fn support(half: DVec3, axes: [DVec3; 3], up: DVec3) -> f64 {
    axes[0].dot(up).abs() * half.x + axes[1].dot(up).abs() * half.y + axes[2].dot(up).abs() * half.z
}

/// The directions under the box's footprint: five along its length, three across it.
fn footprint(at: DVec3, half: DVec3, axes: [DVec3; 3]) -> impl Iterator<Item = DVec3> {
    ALONG.iter().flat_map(move |a| {
        ACROSS
            .iter()
            .map(move |b| (at + axes[0] * (b * half.x) + axes[2] * (a * half.z)).normalize())
    })
}

/// ★ THE SYSTEM, before the placement writer each synced tick: the children that left the realm leave the book, and
/// their ground with them; the children over the patches whose ground changed join the line; once the ground is here every parked child asks for its own, so many in a
/// tick, and joins the line when that is here; then those at the head of the line have their turns ([`STANDS_PER_S`]); then the ramps one tick on, then the ground of the
/// children that wait kept when that changed.
///
/// ★ WHO CAN TAKE OFF AT ANY TICK KEEPS ITS GROUND (F8-17a, rule (i)): a child at rest that somebody is in says once a beat where it stands
/// ([`Ground::tread`]; its ground then stays for some seconds). The one bit of the occupancy says it, which the parent has.
/// **Example.** A pilot sits in the parked ship for an hour. Without this its tile left the memory, the first push waited three ticks for it, and
/// then the ship took the missed ticks at once: a jump of half a metre.
#[allow(clippy::too_many_arguments)] // a Bevy system: all params are injected resources
pub(crate) fn stand_on_ground(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    source: Res<GroundSource>,
    crews: Res<crate::stub::aoi::ChildLiveness>,
    mut regions: ResMut<RealmRegions>,
    mut driven: ResMut<MovingChildren>,
    mut standing: ResMut<Standing>,
) {
    // ★ (F8-15d's second review.) A child that left was forgotten only when the ground under its last berth changed, so
    // the realm held that ground until its shard ended.
    for child in regions.take_left() {
        standing.forget(child);
    }
    let Some(ground) = source.0.as_deref() else {
        standing.changed_now.clear();
        return;
    };
    let now_s = secs_since_epoch(clock.universe_tick.0, 1.0 / config.tick_dt_s);
    let is_beat = due_this_tick(aoi_recheck_cadence(&config), clock.local_tick.0);
    let changed = ground.changed();
    for child in standing.over(&changed) {
        standing.line.joins(child);
    }
    if !std::mem::replace(&mut standing.seeded, true) {
        standing.fresh.extend(regions.parked_children());
    }
    for child in crews.0.keys().filter(|_| is_beat) {
        if standing.fresh.remove(child) {
            standing.line.joins(*child);
        }
    }
    let stands = a_tick(STANDS_PER_S, &config);
    standing.ask(ground, &regions, &driven, stands);
    let (mut left, mut turns) = (stands, LINE_TICKS * stands);
    while (left > 0) & (turns > 0) {
        let Some(child) = standing.line.next() else {
            break;
        };
        turns -= 1;
        let is_read = standing.settle(ground, &mut regions, &mut driven, child, now_s);
        left -= usize::from(is_read);
    }
    standing.carried_last = standing.step(&mut regions, &mut driven, now_s);
    standing.keep(ground);
    standing.changed_now = changed;
    if is_beat {
        let crewed = crews.0.keys().filter(|child| driven.rests(**child));
        for parked in crewed.filter_map(|child| regions.parked_at(*child)) {
            let own_m = parked.shape.circumscribed_extent();
            ground.tread(parked.centre + parked.lift, own_m);
        }
    }
}
