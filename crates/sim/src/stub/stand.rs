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
//!   then only for the children over a patch whose ground changed — a lookup, never a walk of every child (SL9).
//! - **WHAT IT KEEPS** (2026-11-23, the stand's cure). The first statement comes before the realm holds any fine tile, so
//!   it stands its children on the coarser ground; the fine ground under them joined the realm's ground only when a
//!   viewer's want named its tiles, and left it with the viewer (a client serving its own disk cache names nothing it
//!   holds: MEASURED 2026-11-21, a hull stood 82 m over the ground every client drew, and no crossing started). The realm
//!   now KEEPS the patches its standing book reads ([`Ground::keep`]): the provider holds that ground whether anyone looks
//!   or not, so the children stand on the ground every client draws there. A child judged hovering on the coarser ground
//!   is kept too — the finer ground may still rise into it.
//! - **THE GROUND UNDER A BODY IN THE LAW** (F8-15d; the step 1 plan's §3.122). A body that falls, walks or flies low
//!   is not in this book. Every read of a floor says where it reads ([`Ground::tread`]), and the provider holds the
//!   ground round that place for some seconds: for a hull, a walker and a crate alike, and with or without a viewer.
//! - **HOW FAST.** A change after the first statement follows the ground over [`STAND_RAMP_S`], the fine ground's own
//!   arrival ramp (ruling B18 Q7), so the body and the ground under it move together.
//! - **WHAT IT WRITES.** The parent's own lift for the child (SL1: the parent is the only writer), added to the centre it
//!   authored; a drive state at rest on that place moves with it.

use super::{RealmRegions, StubConfig};
use crate::runtime::ClockSample;
use crate::stub::authored::MovingChildren;
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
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

/// ★ HOW FAR AHEAD A BODY SAYS WHERE IT WILL READ ITS GROUND, seconds of its own flight (F8-15d, rule W; the step 1
/// plan's §3.122; the track's number under PH30): a tile is read back from the realm's own store in a few tenths of a
/// second, so the ground is there before the body is.
pub(crate) const TREAD_LEAD_S: f64 = 1.0;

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
    /// first ground that comes there is another one.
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
    /// The patches that the read along `dir` depends on, each with the word of the ground that the realm holds there
    /// now.
    fn patches(&self, dir: DVec3) -> Vec<Patch>;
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
    /// ★ THE PATCHES WHOSE GROUND CAME, OR WAS MADE AGAIN, since the last call, each with its word now. A ground that
    /// the realm only lets go of is not among them (F8-15d).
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
    /// ★ THE GROUND THE REALM'S CHILDREN STAND ON, KEPT (2026-11-23, the stand's cure): `patches` are every patch a child in
    /// the standing book reads (the set as a whole, the last call's replaced); the provider holds their ground — reading
    /// or solving what it lacks — for as long as they are kept, with or without a viewer. Called when the set changes,
    /// never once a tick.
    fn keep(&self, patches: &[u64]);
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
    fn keep(&self, _: &[u64]) {}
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
#[derive(Resource, Debug, Default)]
pub struct Standing {
    seeded: bool,
    on_patch: BTreeMap<u64, BTreeSet<RealmId>>,
    patches_of: BTreeMap<RealmId, Vec<u64>>,
    ramps: BTreeMap<RealmId, Ramp>,
    /// Whether the patches the book reads changed since the realm last stated them to its ground ([`Ground::keep`]).
    kept_changed: bool,
    /// ★ G-SCALE (S1.5): the children the ramp moved in its last pass.
    carried_last: u64,
    /// ★ THE PATCHES WHOSE GROUND CHANGED AT THIS TICK (S1.8; the step 1 plan's §3.45 item 6): the stand stays the one
    /// caller of [`Ground::changed`] (the call drains the ground's list), and it leaves the list here for the loose
    /// things' pass later in the same tick.
    changed_now: Vec<Patch>,
}

impl Standing {
    /// ★ G-SCALE (S1.5): the children the realm's ground carried in the stand's last pass.
    #[must_use]
    pub fn carried_last(&self) -> u64 {
        self.carried_last
    }

    /// Whether this realm reads its ground under `child` (it stands on it, falls toward it, or waits for it).
    #[must_use]
    pub fn stands(&self, child: RealmId) -> bool {
        self.patches_of.contains_key(&child)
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

    /// The children over any of `patches`, each once.
    fn over(&self, patches: &[Patch]) -> Vec<RealmId> {
        patches
            .iter()
            .filter_map(|p| self.on_patch.get(&p.id))
            .flatten()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    /// The child leaves the book: it is gone from the realm.
    fn forget(&mut self, child: RealmId) {
        self.ramps.remove(&child);
        self.unlink(child);
    }

    /// The child's patches leave the lookup.
    fn unlink(&mut self, child: RealmId) {
        for p in self.patches_of.remove(&child).unwrap_or_default() {
            self.on_patch.entry(p).or_default().remove(&child);
            self.kept_changed = true;
        }
    }

    /// ★ THE PATCHES UNDER A CHILD, READ AT ITS PLACE `at` (its footprint's directions; S1.5: again at its rest place): the
    /// lookup a changed patch is answered by, and the ground the realm keeps.
    fn link(&mut self, ground: &dyn Ground, child: RealmId, at: DVec3, parked: &Parked) {
        let patches = patches_under(ground, at, parked.shape, parked.facing);
        if self.patches_of.get(&child) == Some(&patches) {
            return;
        }
        self.unlink(child);
        for p in &patches {
            self.on_patch.entry(*p).or_default().insert(child);
        }
        self.patches_of.insert(child, patches);
        self.kept_changed = true;
    }

    /// ★ THE KEPT GROUND: when the patches the book reads changed, the patches no child reads any more leave it, and the
    /// rest are stated to the ground ([`Ground::keep`]) — once a change, never once a tick.
    fn keep(&mut self, ground: &dyn Ground) {
        if !self.kept_changed {
            return;
        }
        self.kept_changed = false;
        self.on_patch.retain(|_, children| !children.is_empty());
        let kept: Vec<u64> = self.on_patch.keys().copied().collect();
        ground.keep(&kept);
    }

    /// ★ ONE CHILD AGAINST ITS GROUND (S1.5: rest by law; rulings PH-Q3, B81 Q6): on the realm's `first` statement, or when
    /// a patch under it changed.
    ///
    /// - An AWAKE child (a pilot's hull, a body that falls or settles) meets its ground by the law's contact, read live
    ///   at each step: the stand only reads its patches on the first statement.
    /// - A child AT REST whose floor moved by more than the contact's slop leaves the rest set at this tick, and the ramp
    ///   carries it to its new floor; a child the ramp carries follows the newest ground.
    /// - A child not yet in the law (its realm could not answer its support before; ★ PH22: or only its facts or a nought
    ///   drive opened its entry): over ground that is not held it waits; in its ground or within the clearance over it, it stands — at once on the first statement, else over the
    ///   ramp — and enters the law awake; ★ HIGHER, NOTHING SUPPORTS IT: it enters the law awake at its berth and falls
    ///   (PH-Q3; today's "parked high, it hovers" is deleted).
    /// - ★ ONLY ON FINAL GROUND (PH22): a child at rest or not yet in the law whose footprint is not all on final ground
    ///   ([`Ground::final_at`]) waits — it is not stood, not carried and does not enter the law — until the change that
    ///   brings its final ground. Example: at the shard's start a hull parked 100 m over a valley waits at its berth until
    ///   the 16 m tile under it is held, then falls once onto the valley floor.
    fn settle(
        &mut self,
        ground: &dyn Ground,
        regions: &mut RealmRegions,
        driven: &mut MovingChildren,
        child: RealmId,
        now_s: f64,
        first: bool,
    ) {
        let Some(parked) = regions.parked_at(child) else {
            self.forget(child);
            return;
        };
        let at = parked.centre + parked.lift;
        let up = at.normalize_or_zero();
        if up == DVec3::ZERO {
            return; // a child at the realm's very centre stands on no ground
        }
        if first {
            self.link(ground, child, at, &parked);
        }
        // ★ IN THE LAW (PH22; the step 1 plan §3.26 item 4): the stand entered it, a push woke it, or a crossing brought it.
        // A child whose facts or nought drive alone opened its entry is not: it is parked at its berth, as a child with no
        // entry, until this stand enters it on its final ground (the old ground's berth may lie under the new).
        let in_law = driven.in_law(child);
        if driven.law_steps(child) {
            return; // the law moves it, and meets its ground by the contact
        }
        if !final_under(ground, at, parked.shape, parked.facing) {
            // ★ IT WAITS FOR ITS FINAL GROUND (PH22): its patches stay kept, and their change brings it here again.
            tracing::info!(
                ?child,
                radius_m = at.length(),
                "a child waits for its final ground (PH22)"
            );
            return;
        }
        let Some((need, _)) = floor_of(ground, at, parked.shape, parked.facing) else {
            return; // some of its ground is not held: it waits for the change that brings it
        };
        let to = up * need - parked.centre;
        if driven.rests(child) {
            if (at.length() - need).abs() <= vd_core::law::CONTACT_SLOP_M {
                return; // its floor did not move: it rests on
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
            return;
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
            return;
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
        } else {
            self.ramp(child, parked.lift, to, now_s);
        }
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
            land(regions, driven, child);
            if driven.in_law(child) {
                driven.land_on_floor(child);
            } else {
                driven.enter_law(child, regions.facing_of(child), regions.stood_place(child));
            }
        }
        for child in flown {
            self.ramps.remove(&child);
        }
        moved
    }
}

/// ★ A CHILD RESTS (S1.5; the plan §3.23), at the tick the law rests it: its rest place and facing fold into the centre this
/// realm authors for it ([`RealmRegions::rest_at`]), and the standing book reads its patches again at its rest place, so
/// a change of its support wakes it and the realm keeps the ground it rests on. A realm with no ground has no book to read.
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
    standing.link(ground, child, parked.centre + parked.lift, &parked);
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
    let mut comes = false;
    let highest = footprint(at, half, axes)
        .iter()
        .map(|d| {
            let (radius, coming) = ground.read(*d, low_m);
            comes |= coming;
            radius
        })
        .try_fold(f64::NEG_INFINITY, |hi, r| r.map(|r| hi.max(r)));
    (highest.map(|highest| (highest, below, up)), comes)
}

/// ★ A BODY SAYS WHERE IT IS AND WHERE IT WILL BE (F8-15d, rule W; the step 1 plan's §3.122): the ground round its
/// place, and round the place that its velocity takes it to in [`TREAD_LEAD_S`]. So a flight finds its ground held.
///
/// **Example.** A hull flies at 7.9 km/s, 100 m over the home planet's plain. Two kilometres round it are a quarter of
/// a second of its flight; the tiles under it were asked for a second before it came.
pub(crate) fn tread_path(ground: &dyn Ground, at: DVec3, vel: DVec3, own_m: f64) {
    ground.tread(at, own_m);
    ground.tread(at + vel * TREAD_LEAD_S, own_m);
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
}

/// ★ WHETHER A BODY'S WHOLE FOOTPRINT AT `at` IS ON FINAL GROUND (ruling PH22): every point of it ([`Ground::final_at`]).
pub(crate) fn final_under(ground: &dyn Ground, at: DVec3, shape: Boundary, facing: DQuat) -> bool {
    ground.tread(at, shape.circumscribed_extent());
    let (half, axes) = box_of(shape, facing);
    footprint(at, half, axes)
        .iter()
        .all(|d| ground.final_at(*d))
}

/// The patches under a parked child: the units of ground its footprint reads at `at`, each once.
fn patches_under(ground: &dyn Ground, at: DVec3, shape: Boundary, facing: DQuat) -> Vec<u64> {
    let (half, axes) = box_of(shape, facing);
    footprint(at, half, axes)
        .iter()
        .flat_map(|d| ground.patches(*d))
        .map(|patch| patch.id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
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
fn footprint(at: DVec3, half: DVec3, axes: [DVec3; 3]) -> Vec<DVec3> {
    ALONG
        .iter()
        .flat_map(|a| {
            ACROSS
                .iter()
                .map(move |b| (at + axes[0] * (b * half.x) + axes[2] * (a * half.z)).normalize())
        })
        .collect()
}

/// ★ THE SYSTEM, before the placement writer each synced tick: the children that left the realm leave the book, and
/// their ground with them; the first statement of where every parked child stands once the ground is here, then the
/// children over the patches whose ground changed, then the ramps one tick on, then the ground the book reads kept when
/// it changed.
pub(crate) fn stand_on_ground(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    source: Res<GroundSource>,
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
    let changed = ground.changed();
    let first = !standing.seeded;
    let due = if first {
        standing.seeded = true;
        regions.parked_children()
    } else {
        standing.over(&changed)
    };
    for child in due {
        standing.settle(ground, &mut regions, &mut driven, child, now_s, first);
    }
    standing.carried_last = standing.step(&mut regions, &mut driven, now_s);
    standing.keep(ground);
    standing.changed_now = changed;
}
