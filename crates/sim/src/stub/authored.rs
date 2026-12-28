//! ★ THE AUTHORED BOOK OF THE CHILDREN A REALM MOVES (the physics track, step 1, S1.4; the design's §6.2: the law's
//! fence).
//!
//! Owns: the one book a realm keeps of each child it moves — the motion it authored for the child in its own frame
//! (place, velocity, facing, spin), read by the crossing, containment, interest and window code through a few narrow
//! methods, and nothing more.
//!
//! Does NOT own: how a child moves. The integrator's own book (what each child states it does and is, and the step)
//! sits inside, private; only the physics pass reaches it ([`MovingChildren::integrator_mut`]), and the stand alone
//! stands a child ([`MovingChildren::stand_at`]). The law's fence (`tests/tests/crate_isolation.rs`) refuses both names,
//! the integrator's types and the law's module in every crossing and containment module (SL4: physics produces a
//! placement; the crossing consumes it and may never ask how a thing moves).
//!
//! **Example.** The home planet's shard asks if a hull leaves its bound at 30 127 km. Containment reads the hull's
//! authored place and velocity here. It cannot reach the push the hull stated, its mass, or the step that moved it —
//! so a rock, a hull and a station cross by the same code.

use crate::stub::drive::{DrivenChild, DrivenChildren, Owed};
use bevy_ecs::prelude::Resource;
use vd_core::fence::Fence;
use vd_core::glam::{DQuat, DVec3};
use vd_core::ids::UniverseTick;
use vd_core::law::MotionRecord;
use vd_core::pose::{LatticePos, RealmId, Tier};

/// WHERE A MOVING CHILD IS AND HOW IT IS MOVING, in its PARENT'S frame — the motion only a parent authors, and the only
/// party entitled to write it (SL1: a child never states its own placement).
///
/// ★ IT IS THE RECORD (ruling PH-Q4; the design's §3.3; S1.4): the place is the tiered coordinate in the parent's frame
/// (an integer cell and an offset, in the realm's tier), and the one constructor ([`AuthoredMotion::new`]) puts the
/// place, the velocity, the facing and the spin on the record's grids. The fields are private, so no writer can skip
/// the grids, and the step reads the grids, steps, and writes the grids again.
///
/// **Example.** A hull 400 km over the home planet: its place is a cell of 2⁻¹⁰ m and an offset of whole micrometres,
/// its velocity whole nanometres per second, in the planet's frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuthoredMotion {
    /// The place in the parent's frame, in the realm's tier.
    place: LatticePos,
    /// Velocity in the parent's frame, in metres per second. **It lives HERE and never travels upward** — a velocity
    /// is half a placement, and only the parent writes those.
    vel_mps: DVec3,
    /// Which way the child is facing, in the parent's frame. The parent authored it, which is why the parent can
    /// rotate the child's own-frame push into its own directions.
    orient: DQuat,
    /// How fast the child is turning, in radians per second, in the parent's frame.
    spin_radps: DVec3,
    /// The tier of the parent's frame, which the place's cell counts in.
    tier: Tier,
}

impl AuthoredMotion {
    /// ★ THE ONE WAY TO WRITE A MOTION: the place, the velocity, the facing and the spin, put on the record's grids in
    /// the parent's `tier`.
    #[must_use]
    pub fn new(
        place: LatticePos,
        vel_mps: DVec3,
        orient: DQuat,
        spin_radps: DVec3,
        tier: Tier,
    ) -> AuthoredMotion {
        let record = MotionRecord::write(place, vel_mps, orient, spin_radps, tier, 0);
        AuthoredMotion {
            place: record.place(),
            vel_mps: record.velocity(),
            orient: record.facing(),
            spin_radps: record.spin(),
            tier,
        }
    }

    /// The same motion at another place (its velocity, facing and spin kept), on the grid.
    #[must_use]
    pub fn at_place(self, place: LatticePos) -> AuthoredMotion {
        AuthoredMotion::new(place, self.vel_mps, self.orient, self.spin_radps, self.tier)
    }

    /// The same motion `by_m` metres farther on and `by_mps` faster (its facing and spin kept), on the grid (F8-16b).
    #[must_use]
    pub(crate) fn goes_on_by(self, by_m: DVec3, by_mps: DVec3) -> AuthoredMotion {
        AuthoredMotion::new(
            self.place.translated(by_m, self.tier),
            self.vel_mps + by_mps,
            self.orient,
            self.spin_radps,
            self.tier,
        )
    }

    /// A test's motion with another velocity (its place, facing and spin kept), on the grid.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_velocity(self, vel_mps: DVec3) -> AuthoredMotion {
        AuthoredMotion::new(self.place, vel_mps, self.orient, self.spin_radps, self.tier)
    }

    /// A test's motion with another spin (its place, velocity and facing kept), on the grid.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn with_spin(self, spin_radps: DVec3) -> AuthoredMotion {
        AuthoredMotion::new(self.place, self.vel_mps, self.orient, spin_radps, self.tier)
    }

    /// A test's reading of this motion's record written and read back through the one constructor (the fixed-point
    /// gate, the plan §3.22).
    #[cfg(test)]
    #[must_use]
    pub(crate) fn read_back(self) -> AuthoredMotion {
        let record = self.motion_record(11);
        AuthoredMotion::new(
            record.place(),
            record.velocity(),
            record.facing(),
            record.spin(),
            self.tier,
        )
    }

    /// The place in the parent's frame.
    #[must_use]
    pub fn place(&self) -> LatticePos {
        self.place
    }

    /// The velocity in the parent's frame, m/s.
    #[must_use]
    pub fn vel_mps(&self) -> DVec3 {
        self.vel_mps
    }

    /// The facing in the parent's frame, as the record holds it (its length may differ from one by about 2⁻³⁰: a user
    /// that turns a vector by it normalises a copy first).
    #[must_use]
    pub fn orient(&self) -> DQuat {
        self.orient
    }

    /// The spin in the parent's axes, rad/s.
    #[must_use]
    pub fn spin_radps(&self) -> DVec3 {
        self.spin_radps
    }

    /// The tier of the parent's frame.
    #[must_use]
    pub fn tier(&self) -> Tier {
        self.tier
    }

    /// The place in metres from the parent's centre (the field and the ground read it there).
    #[must_use]
    pub fn metres(&self) -> DVec3 {
        self.place.delta_m(LatticePos::ORIGIN, self.tier)
    }

    /// ★ THE RECORD of this motion at the end of `tick` (ruling PH-Q4): its place, velocity, facing and spin as the
    /// integers they already are. The law's fence refuses this name in the crossing and containment code until the
    /// crossing carries the record (S1.9).
    #[must_use]
    pub fn motion_record(&self, tick: u64) -> MotionRecord {
        MotionRecord::write(
            self.place,
            self.vel_mps,
            self.orient,
            self.spin_radps,
            self.tier,
            tick,
        )
    }
}

/// ★ EVERY CHILD THIS REALM MOVES — the parent's own book, and the only place a moving child's velocity and facing
/// exist (SL1: only a parent writes those).
///
/// **UNBOUNDED, like every other child set (SL9).** A realm may hold six ships or six hundred; nothing here is a fixed
/// width, and a child is found by a lookup.
#[derive(Debug, Default, Resource)]
pub struct MovingChildren {
    book: DrivenChildren,
}

impl MovingChildren {
    /// The motion this realm authored for `child`, if it moves it: its own record, which a flush ships and the next
    /// step starts from. ★ For a child that waits for its ground it speaks at the last tick that the child stepped
    /// (rule W).
    #[must_use]
    pub fn motion_of(&self, child: RealmId) -> Option<AuthoredMotion> {
        self.book.state_of(child)
    }

    /// ★ THE MOTION THAT THIS REALM'S BOOK WRITES FOR `child` (F8-15d, rule W; the step 1 plan's §3.122): its own
    /// motion, and for a child that waits for its ground, where its own speed and spin take it in the ticks that it
    /// missed. The row of the child, which every viewer sees and every conversion reads, is written from it.
    ///
    /// **Example.** A hull flies at 300 m/s over the home planet's plain and waits three ticks for its ground. The book
    /// of the third tick writes it 18 m on; in the next tick its own steps bring it there, to a few centimetres.
    #[must_use]
    pub fn written_motion(&self, child: RealmId) -> Option<AuthoredMotion> {
        self.book.written_of(child)
    }

    /// ★ WHETHER `child` WAITS FOR ITS GROUND (F8-15d, rule W): it owes steps, so its own record speaks at an older
    /// tick, and no hand-over ships it until it has them.
    #[must_use]
    pub fn waits_for_ground(&self, child: RealmId) -> bool {
        let held = self.book.0.get(&child);
        held.is_some_and(|held| held.owed.ticks > 0)
    }

    /// ★ DOES THIS CHILD MOVE? A child moves the moment it is held awake, not only when its push is not nought: a hull
    /// that coasts still changes place every tick. ★ A child at rest does not move (S1.5).
    #[must_use]
    pub fn moves(&self, child: RealmId) -> bool {
        self.book.moves(child)
    }

    /// ★ WHETHER `child` FLIES ON ITS OCCUPANT'S STICK, as far as this realm heard (F8-16a; `stub::walls`): it said what it
    /// is, and only a realm with engines and a built body says that ([`crate::stub::drive::emit_own_drive`]).
    pub(crate) fn flies_on_a_stick(&self, child: RealmId) -> bool {
        self.book.is_built(child)
    }

    /// ★ IS THIS CHILD AT REST (S1.5; rulings PH-Q3, PH-Q11)? No pass steps it until an event wakes it.
    #[must_use]
    pub fn rests(&self, child: RealmId) -> bool {
        self.book.rests(child)
    }

    /// Whether this realm moves no child at all (every child it holds is at rest or waits for the stand, or it holds none).
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.book.moving().next().is_none()
    }

    /// The children this realm moves (the awake), in order. A child at rest is not among them (S1.5), nor a child that
    /// waits for the stand on its final ground (PH22).
    pub fn children(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.book.moving().map(|(child, _)| child)
    }

    /// ★ EVERY CHILD THIS REALM HOLDS A MOTION FOR (S1.5): the awake and the children at rest, in order — the subjects whose
    /// per-child state a realm keeps while they rest.
    pub fn held(&self) -> impl Iterator<Item = RealmId> + '_ {
        self.book.0.keys().copied().chain(self.book.at_rest())
    }

    /// Each child this realm moves (the awake, not waiting for the stand) with the motion that its book writes for it
    /// ([`MovingChildren::written_motion`]), in order.
    pub fn written(&self) -> impl Iterator<Item = (RealmId, AuthoredMotion)> + '_ {
        self.book.written()
    }

    /// ★ A HAND-OVER HOLDS THE CHILD (the ruler switch, slice 2): its drive is no longer applied, so the motion the
    /// flush shipped stays the truth — the child coasts until the release removes it or an abort frees it. A child at
    /// rest is held where it rests.
    pub fn hold(&mut self, child: RealmId) {
        if let Some(held) = self.book.held_mut(child) {
            held.frozen = true;
        }
    }

    /// An aborted hand-over frees the child: it is this realm's to drive again.
    pub fn free(&mut self, child: RealmId) {
        if let Some(held) = self.book.held_mut(child) {
            held.frozen = false;
        }
    }

    /// ★ THE REQUEST OF `child` ENDED WITH NO HAND-OVER (F8-16c, rule C-1; rulings PH55 and PH83; the step 1 plan's §3.126; D-PHYS-1
    /// (uuuuuuuuuuuuu)): a child at rest is in the law again, so the next scan of the edges asks about it. It stands on its floor, and
    /// where it belongs here it rests again after the rule's time. A child that is awake stays as it is.
    ///
    /// **Example.** A shuttle rests in the hangar of a carrier that stands on a planet, and the carrier's computer is down. The
    /// planet's computer gave the shuttle's request up after 11 seconds. The shuttle wakes, and its next request brings it to the
    /// carrier's new computer. Before, it rested on, nobody asked again, and the carrier took off without it.
    pub(crate) fn wakes_to_ask(&mut self, child: RealmId) {
        if self.book.rests(child) {
            self.book.wake(child);
        }
    }

    /// Whether a hand-over holds `child` (its drive withheld).
    #[must_use]
    pub fn is_held(&self, child: RealmId) -> bool {
        self.book.0.get(&child).is_some_and(|held| held.frozen) | self.book.2.is_frozen(child)
    }

    /// ★ A CROSSING'S DESTINATION ADOPTS A CHILD at the motion it placed in this realm's frame, at `tick`: no push, no
    /// facts yet (the child restates what it IS to its new parent, slice 3).
    /// A crossing's arrival enters awake (S1.5): the destination finds its supports again; rest is never carried.
    pub fn adopt(&mut self, child: RealmId, motion: AuthoredMotion, tick: UniverseTick) {
        let _ = self.book.2.take(child);
        self.book.0.insert(
            child,
            DrivenChild {
                state: motion,
                drive: ([0; 3], [0; 3]),
                drive_at: (Fence::GENESIS, tick),
                facts: None,
                facts_at: (Fence::GENESIS, tick),
                frozen: false,
                slow_steps: 0,
                carried: false,
                in_law: true,
                owed: Owed::default(),
            },
        );
    }

    /// ★ A CROSSING'S DESTINATION ADOPTS A CHILD AT ITS RECORD (S1.9 part 1, ruling PH-Q6; the step 1 plan's §3.29 item 4):
    /// [`adopt`](Self::adopt) at the motion of the record, which speaks at its tick `at`, and the arrival noted, so this
    /// realm's next catch-up steps it over the gap by its own law (`placement::live_arrivals`).
    ///
    /// **Example.** A hull's record of tick 96 reaches the home planet's shard at its tick 100: the hull is adopted at the
    /// record, and right after the inbound the catch-up takes it four steps on by the planet's field and turn.
    pub fn adopt_arrival(
        &mut self,
        child: RealmId,
        motion: AuthoredMotion,
        at: UniverseTick,
        tick: UniverseTick,
    ) {
        self.adopt(child, motion, tick);
        self.book.3.insert(child, at);
    }

    /// A crossing's source releases a child at the demote: it leaves the book, awake or at rest, the arrivals' list and
    /// the paused set (F8-3). Whether this realm held it.
    pub fn release(&mut self, child: RealmId) -> bool {
        let awake = self.book.0.remove(&child).is_some();
        let at_rest = self.book.2.take(child).is_some();
        self.book.3.remove(&child);
        self.book.4.remove(&child);
        awake | at_rest
    }

    /// ★ F8-3, THE PAUSE (ruling PH62; the step 1 plan's §3.92 item 3 (a)): this realm cannot confirm its lease, so it
    /// keeps `child` where it is, with the fence of the child's own lease that it held, and no pass steps the child until
    /// the child's own key's head answers. Example: the galaxy's computer loses its link to the orchestrator for 6 s; a
    /// ship that flies in the galaxy stops where it is, and no other computer moves it.
    pub fn pause_child(&mut self, child: RealmId, fence: Fence) {
        self.book.4.insert(child, fence);
    }

    /// The fence of the lease this realm held for `child` when it paused, if `child` is paused.
    #[must_use]
    pub fn paused_fence(&self, child: RealmId) -> Option<Fence> {
        self.book.4.get(&child).copied()
    }

    /// ★ F8-3: whether `child` is paused (no pass steps it; a reading for the harness and the tests too).
    #[must_use]
    pub fn is_paused(&self, child: RealmId) -> bool {
        self.book.4.contains_key(&child)
    }

    /// ★ F8-3: the child's own key's head gives this realm the lease again, so the child steps from the next tick, with no
    /// catch-up of the paused time. The fence of the paused lease, if `child` was paused.
    pub fn unpause(&mut self, child: RealmId) -> Option<Fence> {
        self.book.4.remove(&child)
    }

    /// ★ F8-3: the paused children, in order, each with the fence of its paused lease. Empty in the steady state.
    pub fn paused(&self) -> impl Iterator<Item = (RealmId, Fence)> + '_ {
        self.book.4.iter().map(|(child, fence)| (*child, *fence))
    }

    /// ★ F8-13: whether a child is paused here (`false` in the steady state).
    #[must_use]
    pub fn has_paused(&self) -> bool {
        !self.book.4.is_empty()
    }

    /// ★ THE PHYSICS PASS'S BOOK (the integrator alone: what each child states it does and is, and the step). The law's
    /// fence refuses this name in the crossing and containment code.
    pub(crate) fn integrator_mut(&mut self) -> &mut DrivenChildren {
        &mut self.book
    }

    /// The integrator's book, read (a test's or a tool's reading of what a child stated it does and is). The law's fence
    /// refuses this name in the crossing and containment code.
    #[must_use]
    pub fn integrator_book(&self) -> &DrivenChildren {
        &self.book
    }

    /// ★ THE STAND STANDS A CHILD at `place` in this realm's frame, on the grid (ruling B81 Q6; S1.5 replaces the stand
    /// by rest by law). The law's fence refuses this name in the crossing and containment code.
    pub(crate) fn stand_at(&mut self, child: RealmId, place: LatticePos) {
        if let Some(held) = self.book.held_mut(child) {
            held.state = held.state.at_place(place);
        }
    }

    /// ★ THE STAND ENTERS A PARKED CHILD INTO THE LAW (S1.5; ruling PH-Q3): awake at `stood` in its parked attitude, once
    /// its realm can answer its support. The law's fence refuses this name in the crossing and containment code.
    pub(crate) fn enter_law(
        &mut self,
        child: RealmId,
        parked: DQuat,
        (stood, tier): (LatticePos, Tier),
    ) {
        self.book.enter(child, (parked, stood, tier));
    }

    /// ★ ITS GROUND CARRIES IT (S1.5; ruling B81 Q6): a child at rest whose ground changed leaves the rest set at this tick.
    pub(crate) fn carry_on_ground(&mut self, child: RealmId) {
        self.book.carry(child);
    }

    /// ★ THE RAMP LANDS (S1.5): the law holds it on its floor from now.
    pub(crate) fn land_on_floor(&mut self, child: RealmId) {
        self.book.land(child);
    }

    /// Whether its ground carries `child` over the ramp (S1.5).
    #[must_use]
    pub fn carried(&self, child: RealmId) -> bool {
        self.book.carried(child)
    }

    /// ★ DOES THE LAW STEP IT IN A REALM WITH GROUND (PH22)? Awake, in the law and not carried by its ground.
    #[must_use]
    pub fn law_steps(&self, child: RealmId) -> bool {
        self.book.law_steps(child)
    }

    /// ★ IS THIS CHILD IN THE LAW (PH22; the step 1 plan §3.26 item 4)? The stand entered it, a push that is not nought woke
    /// it, a crossing brought it, or the law moved it — never its facts or a nought drive alone. A child at rest is in the
    /// law.
    #[must_use]
    pub fn in_law(&self, child: RealmId) -> bool {
        self.book.in_law(child)
    }
}

/// A test's book, built from an integrator's book it filled through the up-lanes.
#[cfg(test)]
impl From<DrivenChildren> for MovingChildren {
    fn from(book: DrivenChildren) -> MovingChildren {
        MovingChildren { book }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_core::EntityId;
    use vd_core::entity_kind::EntityKind;

    fn hull() -> RealmId {
        RealmId::Ship(EntityId::pack(EntityKind::Ship, 1, 2, 3))
    }

    fn at_x(x: f64) -> LatticePos {
        LatticePos::from_metres(DVec3::new(x, 0.0, 0.0), Tier::Fine)
    }

    fn coasting(x: f64) -> AuthoredMotion {
        AuthoredMotion::new(
            at_x(x),
            DVec3::new(0.0, 5.0, 0.0),
            DQuat::IDENTITY,
            DVec3::ZERO,
            Tier::Fine,
        )
    }

    #[test]
    fn an_adopted_child_is_read_held_freed_and_released_through_the_narrow_methods() {
        let mut book = MovingChildren::default();
        assert!(book.is_empty());
        assert_eq!(book.motion_of(hull()), None);
        // Nothing to hold or free yet: both are quiet no-ops.
        book.hold(hull());
        book.free(hull());
        assert!(!book.is_held(hull()));
        book.adopt(hull(), coasting(1.0), UniverseTick(7));
        assert!(book.moves(hull()));
        assert!(!book.is_empty());
        assert_eq!(book.motion_of(hull()), Some(coasting(1.0)));
        assert_eq!(book.children().collect::<Vec<_>>(), vec![hull()]);
        assert_eq!(
            book.written().collect::<Vec<_>>(),
            vec![(hull(), coasting(1.0))]
        );
        book.hold(hull());
        assert!(book.is_held(hull()));
        book.free(hull());
        assert!(!book.is_held(hull()));
        book.stand_at(hull(), at_x(2.0));
        assert_eq!(book.motion_of(hull()).expect("held").place(), at_x(2.0));
        assert_eq!(
            book.motion_of(hull()).expect("held").metres(),
            DVec3::new(2.0, 0.0, 0.0)
        );
        // The integrator's book is the same book.
        assert!(book.integrator_mut().moves(hull()));
        assert!(book.integrator_book().moves(hull()));
        assert!(MovingChildren::from(DrivenChildren::default()).is_empty());
        assert!(book.release(hull()));
        assert!(!book.release(hull()));
        book.stand_at(hull(), LatticePos::ORIGIN);
        assert!(!book.moves(hull()));
    }

    /// A motion with every part off the record's grids: thirds and sevenths, signs both ways, an offset a hair under the
    /// fine cell's far edge (976.5624 µm of 976.5625 µm), a cell far from the origin, a facing of two turns.
    fn awkward() -> AuthoredMotion {
        AuthoredMotion::new(
            LatticePos::at(
                vd_core::glam::I64Vec3::new(-3, 7, 1 << 40),
                DVec3::new(1.0 / 3.0 * 1e-3, 2.0 / 7.0 * 1e-3, 0.000_976_562_4),
            ),
            DVec3::new(7_712.345_678_912_3, -1.0 / 3.0, 1e-10),
            DQuat::from_rotation_y(0.6) * DQuat::from_rotation_x(1.0 / 3.0),
            DVec3::new(1e-13, -0.25, std::f64::consts::TAU / 86_164.1),
            Tier::Fine,
        )
    }

    /// ★ THE FIXED-POINT GATE (S1.4, the plan §3.22): every writer of this book leaves the motion a fixed point of the
    /// record's grids — its record written and read back gives the same motion and the same record, bit for bit. The
    /// step and the two first states are drive's own writers (`drive::tests`).
    #[test]
    fn every_writer_of_the_book_leaves_the_motion_a_fixed_point_of_the_records_grids() {
        let fixed = |motion: AuthoredMotion| {
            assert_eq!(motion.read_back(), motion);
            assert_eq!(
                motion.read_back().motion_record(11),
                motion.motion_record(11)
            );
        };
        // The one constructor, in the fine tier and in the galaxy's 2 m cells (an offset that rounds onto the cell's
        // far edge belongs to the next cell).
        fixed(awkward());
        fixed(AuthoredMotion::new(
            LatticePos::from_metres(DVec3::new(1.0e15 / 3.0, -5.0, 1.999_999_9), Tier::Galaxy),
            DVec3::new(2.0e5 / 3.0, 0.0, -1.0 / 7.0),
            DQuat::from_rotation_z(-2.0),
            DVec3::ZERO,
            Tier::Galaxy,
        ));
        // The same motion at another place.
        fixed(awkward().at_place(LatticePos::from_metres(
            DVec3::new(6_371_000.123_456_7, -0.1, 1.0 / 3.0),
            Tier::Fine,
        )));
        // The crossing's adopt and the stand.
        let mut book = MovingChildren::default();
        book.adopt(hull(), awkward(), UniverseTick(3));
        fixed(book.motion_of(hull()).expect("held"));
        book.stand_at(
            hull(),
            LatticePos::from_metres(DVec3::splat(1.0 / 3.0), Tier::Fine),
        );
        fixed(book.motion_of(hull()).expect("held"));
    }

    /// ★ A CROSSING DOES NOT CHANGE THE SPEED (S1.4, the plan §3.22): a motion on the grids placed again — in the same
    /// tier or in another — keeps its velocity, facing and spin bit for bit, and its place moves at most ½ µm on an axis.
    /// The facing crosses as the record holds it, never normalised again.
    #[test]
    fn a_crossing_keeps_an_on_grid_velocity_facing_and_spin_bit_for_bit() {
        let arriving = awkward();
        for (place, tier) in [
            (
                LatticePos::from_metres(DVec3::new(-1.0 / 3.0, 4.0e6, 5.5), Tier::Fine),
                Tier::Fine,
            ),
            (
                LatticePos::from_metres(DVec3::new(1.0e12 / 7.0, 0.3, -2.0 / 3.0), Tier::Galaxy),
                Tier::Galaxy,
            ),
        ] {
            let adopted = AuthoredMotion::new(
                place,
                arriving.vel_mps(),
                arriving.orient(),
                arriving.spin_radps(),
                tier,
            );
            assert_eq!(adopted.vel_mps(), arriving.vel_mps());
            assert_eq!(adopted.orient(), arriving.orient());
            assert_eq!(adopted.spin_radps(), arriving.spin_radps());
            let moved = adopted.place().delta_m(place, tier);
            assert!(moved.abs().max_element() <= 0.5e-6, "{moved:?}");
        }
        let elsewhere = arriving.at_place(at_x(-12.0));
        assert_eq!(elsewhere.vel_mps(), arriving.vel_mps());
        assert_eq!(elsewhere.orient(), arriving.orient());
        assert_eq!(elsewhere.spin_radps(), arriving.spin_radps());
        assert_eq!(elsewhere.place(), at_x(-12.0));
    }
}
