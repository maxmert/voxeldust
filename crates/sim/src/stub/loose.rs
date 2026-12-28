//! ★ LOOSE THINGS UNDER THE LAW (S1.8; ruling PH39; the step 1 plan's §3.45).
//!
//! Owns: the law's pass over the realm's loose things — each held moving thing stepped by the realm's one law (its pull at
//! the step's two instants, the floor contact on the realm's ground, rest by law), the wake of a thing at rest over a
//! changed patch, and the rest clock's small book ([`LooseLaw`]).
//!
//! Does NOT own: the book of loose things (`stub::loose_book`, the crossing's) or the step itself (the hull's
//! step, `drive::advance_driven_between`, called with no push, no turn and no facts). It names no kind of thing (PH1,
//! B143): a debris, a projectile, a dropped block and a rocket fall by the same code. A rocket's guidance is its push,
//! which comes with P11 as what the rocket DOES.
//!
//! **Example.** A hull sheds a piece of debris 100 m over the home planet's plain. The planet's shard steps it by the
//! planet's pull each tick: it lands 4.5 s later and rests 1 s after that. From then on no pass steps it, until the ground
//! under it changes.

use crate::runtime::ClockSample;
use crate::stub::authored::AuthoredMotion;
use crate::stub::drive::{
    Ambient, Gap, Place, advance_driven_between, rests_at_end, step_instants,
};
use crate::stub::stand::{Ground, Patch, PointFloor, Standing, tread_path};
use crate::stub::{CopyMotion, OwnedTransients, StubConfig, StubStats, TransientStatus};
use bevy_ecs::prelude::{Res, ResMut, Resource};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use vd_core::glam::DVec3;
use vd_core::pose::{FrameRef, LatticePos};
use vd_core::{EntityId, UniverseTick};

/// ★ THE LAW'S SMALL BOOK OF LOOSE THINGS (S1.8; the step 1 plan's §3.45 item 7): each moving thing's rest clock (its
/// passing steps in a row), rebuilt at each pass from the things the pass visited, so it keeps nothing for a thing that is
/// gone; and the count of steps the last pass took (G-LOOSE-SCALE).
///
/// **Example.** A debris slides to a stop on the plain: from its first passing step its count rises by one a tick; at 50
/// it rests and leaves this book. A debris that a crossing takes away leaves it at the next pass.
#[derive(Resource, Debug, Default)]
pub struct LooseLaw {
    slow_steps: BTreeMap<EntityId, u32>,
    /// ★ The things that wait for their ground, each with the ticks that it was behind when its wait began
    /// ([`Gap::before_the_wait`]); empty in the steady state.
    waits: BTreeMap<EntityId, u64>,
    stepped: u64,
}

impl LooseLaw {
    /// The steps the law took in its last pass (a thing stepped twice over a gap of two ticks counts twice).
    #[must_use]
    pub fn stepped_last(&self) -> u64 {
        self.stepped
    }

    /// A moving thing's passing steps in a row, if it has any.
    #[must_use]
    pub fn slow_steps(&self, entity: &EntityId) -> Option<u32> {
        self.slow_steps.get(entity).copied()
    }
}

/// What one pass reads of its realm: its own ambient and open space's, its ground, its own frame, the clock's rate, the
/// step's length, the ledger's window and the rest clock's steps.
struct LooseRealm<'a> {
    own: &'a Ambient,
    open: &'a Ambient,
    ground: Option<&'a dyn Ground>,
    frame: FrameRef,
    tick_hz: f64,
    dt_s: f64,
    bound: u64,
    need: u32,
    /// ★ The bodies that hold the things of the realm (F8-16b).
    beside: crate::stub::beside::Beside<'a>,
}

impl<'a> LooseRealm<'a> {
    /// ★ The thing did not live until the tick `to` (F8-16b, rule 5): it is beside the body that holds it then.
    fn goes_on_beside(&self, thing: &mut CopyMotion<'_>, to: UniverseTick, stats: &mut StubStats) {
        let read_last = (&mut *thing.prev_offset, &mut *thing.prev_at);
        stats.ticks_beside += self.beside.takes((thing.pose, read_last), to);
    }

    /// The realm's ground, where the thing is in the realm's own frame.
    fn ground_of(&self, thing: &CopyMotion<'_>) -> Option<&'a dyn Ground> {
        self.ground.filter(|_| thing.pose.frame == self.frame)
    }

    /// The thing's place, metres from its frame's centre.
    fn metres(&self, thing: &CopyMotion<'_>) -> DVec3 {
        let tier = thing.pose.frame.tier();
        thing.pose.pos.delta_m(LatticePos::ORIGIN, tier)
    }
}

/// What the law did to one thing in one pass: its rest clock after the pass, the steps it took, and the patches under it
/// where it came to rest (`None` while it moves).
struct Stepped {
    count: u32,
    steps: u64,
    rests_on: Option<Vec<Patch>>,
    /// Whether the pass ended at a step whose ground is on its way.
    waits: bool,
}

/// ★ THE SYSTEM (S1.8; the step 1 plan's §3.45 items 1–7), in the slot of the old closed-form re-advance: after
/// containment's scan and before the batch emit, gated by the synced clock (a clock before its first sync writes no
/// place, D-Finding-1).
/// 1. **The wake.** Each thing at rest over a patch whose ground changed at this tick (the stand's list) goes back to the
///    moving map, stamped at the tick before (it rested until then: its place held, its velocity nought).
/// 2. **The step.** Each held moving thing steps from its stamp to the realm's tick, one ordinary step a tick at that
///    tick's two instants, within the ledger's window ([`Gap::of`], as the walker's gap): normally one step; at the
///    promote, an arrival's whole gap (PH-Q6); a gap past the window is refused and takes one step; a stamp after the
///    realm's tick takes no step. A gap other than the one tick of an ordinary step is counted with the arrivals'. In the
///    realm's own frame the thing reads the realm's field, turn, level and ground; in another frame it moves in open
///    space.
/// 3. **Rest by law (PH-Q3, PH-Q11).** A settled thing (`Held` with no batch out) whose steps pass the one rest test
///    ([`rests_at_end`]) 50 times in a row at 0.02 s rests: its velocity on the record is nought, and it moves into the
///    book's second part with the patches under it.
///
/// ★ A HAND-OVER TAKES ONE WINDOW FROM A LOOSE THING, as from each other thing (F8-16a, item 4; FOUND by a reader): a copy that
/// left in its batch takes one window of steps from its record's tick, and then it stands at the seam
/// ([`crate::stub::loose_book::MovingThings`]). A copy that a promote just gave to this shard takes the ticks of its
/// hand-over, whatever pause of the realm lies in them.
///
/// ★ ITS GROUND (F8-15d, rule W; the step 1 plan's §3.122). A thing whose floor is on its way from the realm's own
/// store takes no step: its record and its stamp stay, and when its ground is here the gap's steps bring it on (★ within
/// one window of its wait, and the gap of its hand-over comes on top: [`Gap::before_the_wait`]). It
/// leaves in no batch while it waits ([`crate::stub::loose_book::MovingThings`]). A copy that waits here for its
/// promote says where it stands, so its ground is held when the promote comes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn step_loose_things(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    (field, turn, level, source, coming, medium): crate::stub::placement::RealmFacts,
    standing: Res<Standing>,
    mut owned: ResMut<OwnedTransients>,
    mut law: ResMut<LooseLaw>,
    mut stats: ResMut<StubStats>,
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92): the realm's pause.
    pause: Res<crate::stub::pause::RealmPause>,
    // ★ F8-16b: the bodies that hold a thing, and their motions.
    bodies: Res<crate::stub::drive::RealmBodies>,
    regions: Res<crate::stub::RealmRegions>,
    // ★ F8-16a: where the realm at the seam of a hand-over is at each tick.
    placements: Res<crate::stub::placement::Placements>,
) {
    let tick_hz = 1.0 / config.tick_dt_s;
    let now = clock.universe_tick;
    // ★ THE REALM'S MEDIUM (ruling B403) is in the realm's own ambient, as its field is; open space past the realm's edge
    // has none. This pass reads no drag yet: a walker and a loose thing state no drag facts until step 2, the air.
    let own = Ambient {
        field: field.0.clone(),
        turn: turn.0,
        level_m: level.0,
        density_kgpm3: 0.0,
        medium: medium.0.clone(),
        now_s: vd_core::kinematics::secs_since_epoch(now.0, tick_hz),
    };
    let open = Ambient {
        field: None,
        turn: None,
        level_m: None,
        density_kgpm3: 0.0,
        medium: None,
        now_s: own.now_s,
    };
    let dt_s = config.tick_dt_s * config.time_multiplier;
    let realm = LooseRealm {
        own: &own,
        open: &open,
        ground: crate::stub::stand::ground_here(&source, &coming, &field),
        frame: config.frame,
        tick_hz,
        dt_s,
        bound: u64::from(crate::stub::placement_window_ticks(&config)),
        need: vd_core::law::rest_steps(dt_s),
        beside: crate::stub::beside::Beside::new(&config, &bodies, &regions),
    };
    let OwnedTransients(moving, still, _, _) = &mut *owned;
    // 1. THE WAKE (item 6). ★ F8-3: it runs while the realm is paused too, so a change of the ground in a pause wakes
    // the things on it; they step from the resume.
    for (entity, mut thing) in still.wake_over(standing.changed_now()) {
        thing.pose.universe_tick = UniverseTick(now.0.saturating_sub(1));
        (thing.prev_offset, thing.prev_at) = (thing.pose.pos, thing.pose.universe_tick);
        moving.insert(entity, thing);
    }
    // ★ F8-3 (ruling PH62; the step 1 plan's §3.92 item 3 (b)): a paused realm steps no loose thing. ★ F8-16b, rule 5: in
    // the tick in which it pauses it does, as its hulls and its walkers took their step of that tick before it paused.
    if pause.is_paused() & !pause.began_at(clock.local_tick) {
        law.stepped = 0;
        return;
    }
    moving.take_up_their_motions(&placements.0);
    // 2. THE STEP (items 1–4). ★ F8-3 (§3.92 item 3 (e)): a thing counts its gap from the last resume at the earliest,
    // so it does not catch up the paused time (a stamp at the resume's tick takes its first step at the next tick, with
    // the realm's children). ★ F8-16b, rule 5: it is beside the body that holds it then. ★ But not a thing that just landed:
    // its hand-over took those ticks, one window of them at most, and it takes them here (FOUND by a reader).
    let (mut counts, mut stepped, mut rested) = (BTreeMap::new(), 0_u64, Vec::new());
    let waited = std::mem::take(&mut law.waits);
    let (lands, mut still_lands) = (moving.take_lands(), BTreeSet::new());
    for (entity, mut thing) in moving.walk_motions() {
        if let Some(ground) = realm.ground_of(&thing) {
            tread_path(ground, realm.metres(&thing), thing.pose.vel, 0.0);
        }
        if !thing.status.is_held() {
            continue;
        }
        let just_landed = lands.contains(&entity);
        if !just_landed & (thing.pose.universe_tick < pause.resumed_at) {
            realm.goes_on_beside(&mut thing, pause.resumed_at, &mut stats);
        }
        let count = law.slow_steps.get(&entity).copied().unwrap_or(0);
        let was = waited.get(&entity).copied();
        let bound = realm.bound + was.unwrap_or(0);
        let missed = now.0.saturating_sub(thing.pose.universe_tick.0);
        if was.is_none() & (missed > bound) {
            // ★ F8-16b, rule 5: its computer hung for longer than the window. (One that waits for its ground stays where it
            // is, and goes on from there.)
            realm.goes_on_beside(&mut thing, UniverseTick(now.0 - 1), &mut stats);
            stats.arrival_gap_refused += 1;
        }
        let done = step_one(&mut thing, (count, bound), now, &realm, &mut stats);
        stepped += done.steps;
        if done.waits {
            let behind = now.0.saturating_sub(thing.pose.universe_tick.0);
            let earlier = was.filter(|_| done.steps == 0);
            let before = Gap::before_the_wait(earlier, behind);
            law.waits.insert(entity, before);
            still_lands.extend(just_landed.then_some(entity));
        }
        match done.rests_on {
            Some(patches) => rested.push((entity, patches)),
            None => {
                counts.insert(entity, done.count);
            }
        }
    }
    moving.still_lands(still_lands);
    // ★ Past its window a thing that left stands at the seam (F8-16a, item 4), as a player does.
    moving.stand_at_their_seams(now, realm.bound, &placements.0);
    // ★ The book hears how far this pass went, so a hand-over knows the things that wait for their ground (rule W).
    moving.passed(now);
    // 3. REST (items 4 and 5): the thing leaves the moving map for the book's second part.
    for (entity, patches) in rested {
        owned.rest(entity, patches);
    }
    counts.retain(|_, count| *count > 0);
    law.slow_steps = counts;
    law.stepped = stepped;
}

/// ★ ONE THING'S PASS (items 2–4): its gap by the ordinary step within `bound` ticks, the rest clock at each step's end,
/// and where it rests. A step whose ground is on its way is not taken (rule W): the thing keeps its record and its stamp,
/// and the next pass begins there.
fn step_one(
    thing: &mut CopyMotion<'_>,
    (count, bound): (u32, u64),
    now: UniverseTick,
    realm: &LooseRealm<'_>,
    stats: &mut StubStats,
) -> Stepped {
    let home = thing.pose.frame == realm.frame;
    let gap = Gap::of(thing.pose.universe_tick, now, bound);
    let steps = gap.steps.max(u64::from(gap.refused));
    let settled = thing.status == TransientStatus::Held { outbound: None };
    // ★ The last tick that a thing which hands over steps to (F8-16a).
    let last_step = thing
        .hands_over
        .map_or(u64::MAX, |hands| hands.last_step(realm.bound));
    let ambient = if home { realm.own } else { realm.open };
    let ground = realm.ground_of(thing);
    let place = Place {
        floor: ground.map(|ground| {
            let comes = Cell::default();
            Box::new(PointFloor { ground, comes }) as Box<dyn vd_core::law::ContactFloor + '_>
        }),
        reach_m: 0.0,
    };
    let tier = thing.pose.frame.tier();
    let mut done = Stepped {
        count,
        steps: 0,
        rests_on: None,
        waits: false,
    };
    for j in 0..steps {
        let end = now.0 - (steps - 1 - j);
        if end > last_step {
            break;
        }
        let instants = step_instants(end, realm.tick_hz);
        let start = AuthoredMotion::new(
            thing.pose.pos,
            thing.pose.vel,
            thing.pose.orient,
            DVec3::ZERO,
            tier,
        );
        let next = advance_driven_between(
            &start, [0; 3], [0; 3], None, ambient, &place, instants, realm.dt_s,
        );
        let passes = settled & rests_at_end(&next, None, false, ambient, &place, instants.1);
        if place.comes() {
            stats.ground_waits += 1;
            done.waits = true;
            return done;
        }
        thing.pose.pos = next.place();
        thing.pose.vel = next.vel_mps();
        thing.pose.universe_tick = UniverseTick(end);
        let (counted, rests) = vd_core::law::rest_clock(done.count, passes, realm.need);
        done.count = counted;
        done.steps = j + 1;
        if rests {
            // ★ IT RESTS: its velocity on the record is nought, and the patches under its centre are the wake's lookup.
            thing.pose.vel = DVec3::ZERO;
            let up = realm.metres(thing).normalize_or_zero();
            done.rests_on = Some(ground.map_or_else(Vec::new, |g| g.patches(up)));
            break;
        }
    }
    if (gap.steps != 1) | gap.ahead | gap.refused {
        gap.count(stats);
    }
    done
}
