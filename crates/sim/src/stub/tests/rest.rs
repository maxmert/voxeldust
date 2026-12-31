//! ★ REST BY LAW (S1.5; rulings PH-Q3, PH-Q11; `docs/investigation/2026-12-12/physics_step1_plan.md` §3.23): G-REST items
//! 1, 2 and 5 and G-SCALE through the realm's own two passes — the stand, then the placement writer — on the home
//! planet's realm as its composition root composes it. Each fixture and each tolerance was written before the run.

use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::drive::{Ambient, FrameTurn, Place, RealmField, RealmLevel};
use crate::stub::stand::{
    BodyFloor, Ground, GroundSource, Patch, STAND_CLEARANCE_M, Standing, stand_on_ground,
};
use bevy_ecs::schedule::Schedule;
use bevy_ecs::system::{Res, ResMut};
use std::sync::{Arc, Mutex};
use vd_core::ids::EntityId;
use vd_core::law::{BYERLEE_FRICTION_LOW_STRESS, CONTACT_SLOP_M, ContactFloor};

const PLANET: RealmId = RealmId::Planet(9);
/// Hull 15, with its bound (half extents 6, 3, 20 m) in the realm's own axes.
const HULL: RealmId = RealmId::Ship(EntityId(15));
pub(super) const HULL_HALF: DVec3 = DVec3::new(6.0, 3.0, 20.0);

/// The home planet's `G·M` word, m³/s² (ruling PH15), its day, s, and its level (its datum and its sea), m — the words
/// the bins pin (`crates/bins/tests/one_law_field.rs`).
pub(super) const HOME_GM_WORD: u64 = 398_512_734_331_776;
pub(super) const HOME_DAY_S: f64 = 259_597.0;
pub(super) const HOME_LEVEL_M: f64 = 6_341_670.037 + 3_660.0;
/// The game's tick, s.
pub(super) const GAME_DT: f64 = 0.02;

pub(super) fn home_gm() -> f64 {
    vd_core::law::gm_of_word(HOME_GM_WORD)
}

pub(super) fn home_turn() -> DVec3 {
    DVec3::new(0.0, 0.0, std::f64::consts::TAU / HOME_DAY_S)
}

/// The home planet's field as its composition root composes it: the point mass of its `G·M` word at its centre.
pub(super) fn home_field() -> vd_core::law::FieldFn {
    let gm = home_gm();
    vd_core::law::FieldFn(Arc::new(move |at, _| vd_core::law::point_mass_pull(gm, at)))
}

/// The ambient the placement writer composes from the realm's field, its told turn and its level.
pub(super) fn home_ambient() -> Ambient {
    Ambient {
        field: Some(home_field()),
        turn: Some(home_turn()),
        level_m: Some(HOME_LEVEL_M),
        density_kgpm3: 0.0,
        medium: None,
        now_s: 0.0,
    }
}

/// How far a box in the realm's own axes reaches below its centre along `up`.
fn support(up: DVec3) -> f64 {
    up.x.abs() * HULL_HALF.x + up.y.abs() * HULL_HALF.y + up.z.abs() * HULL_HALF.z
}

/// The floor of a hull's centre over the level's sphere along `up`: the level, its support and the clearance.
pub(super) fn floor_along(up: DVec3) -> f64 {
    HOME_LEVEL_M + support(up) + STAND_CLEARANCE_M
}

/// `n` directions spread over the sphere (a Fibonacci lattice; no direction at a pole).
pub(super) fn spread(n: usize) -> Vec<DVec3> {
    (0..n)
        .map(|i| {
            let z = 1.0 - (2.0 * i as f64 + 1.0) / n as f64;
            let ring = (1.0 - z * z).sqrt();
            let phi = i as f64 * 2.399_963_229_728_653;
            DVec3::new(ring * phi.cos(), ring * phi.sin(), z)
        })
        .collect()
}

/// The test's ground: the level's sphere, its patches the stand rig's five, each patch dropped by a stated depth; a patch
/// held "not final" answers its radius but is not the final ground (PH22's gates).
#[derive(Default)]
pub(super) struct Ball {
    dropped: Mutex<BTreeMap<u64, f64>>,
    changed: Mutex<Vec<u64>>,
    not_final: Mutex<std::collections::BTreeSet<u64>>,
    /// ★ How many grounds each patch had before this one (F8-15d): its word is one more, so each change that a helper
    /// below makes is another ground.
    before: Mutex<BTreeMap<u64, u64>>,
    /// ★ The patches whose fine ground is out of the realm's memory (F8-15d): the coarser ground answers there.
    out: Mutex<BTreeMap<u64, Away>>,
    /// ★ How far the coarser ground stands over the ball's own, metres ([`Ball::coarse_over`]; rule W).
    coarse_over_m: Mutex<Option<f64>>,
    /// ★ Where the realm read a floor since a gate asked ([`Ball::watch`]; F8-15d).
    trodden: Mutex<Option<Vec<DVec3>>>,
    /// ★ From how far over it the ball says that it stands under a body, metres; `None` where it never says so
    /// ([`Ball::says_it_is_under`]; F8-17a, rule (k)).
    says_from_m: Mutex<Option<f64>>,
    /// ★ How many places were read for a body's floor so far ([`Ball::floors_read`]).
    places_read: Mutex<u64>,
    /// ★ The patches that the realm keeps for the ships that wait (F8-17a, rule (i)).
    kept: Mutex<BTreeSet<u64>>,
    /// ★ The ball lets go of what nobody needs ([`Ball::lives`]).
    life: Mutex<Option<Life>>,
    /// ★ The patches whose record the realm took back ([`Ball::takes_back`]).
    lost: Mutex<BTreeSet<u64>>,
}

/// ★ HOW THE BALL HOLDS ITS GROUND AS THE GAME'S PROVIDER DOES (F8-17a, rule (i)): a patch that nobody trod on for `holds` ticks, and that the
/// realm does not keep, leaves the memory; the store has it back `needs` ticks after somebody treads there, or after the realm begins to keep it.
#[derive(Clone, Debug, Default)]
struct Life {
    holds: u64,
    needs: u64,
    /// How many ticks ago somebody trod on each patch.
    ages: [u64; 5],
}

/// How far the coarser ground stands under the ball's own, metres, where a gate states nothing else ([`Ball::leaves`]).
pub(super) const COARSE_BELOW_M: f64 = 5.0;

/// ★ A patch whose fine ground is out of the realm's memory (rule W; the step 1 plan's §3.122).
#[derive(Clone, Copy, Debug, Default)]
struct Away {
    /// In how many ticks from the first tread the realm's own store has it back; `None` where the store lacks it too.
    needs: Option<u64>,
    /// The ticks that are left, once somebody trod there.
    left: Option<u64>,
}

impl Ball {
    pub(super) fn patch(dir: DVec3) -> u64 {
        if dir.x > 0.5 {
            1
        } else if dir.y > 0.5 {
            2
        } else if dir.z > 0.5 {
            3
        } else if dir.z < -0.5 {
            4
        } else {
            0
        }
    }

    pub(super) fn drop_patch(&self, patch: u64, by: f64) {
        *self
            .dropped
            .lock()
            .expect("the ground's lock")
            .entry(patch)
            .or_default() += by;
        self.another(patch);
    }

    /// The patch has another ground from now on, and says so.
    fn another(&self, patch: u64) {
        *self
            .before
            .lock()
            .expect("the ground's lock")
            .entry(patch)
            .or_default() += 1;
        self.changed.lock().expect("the ground's lock").push(patch);
    }

    /// The word of the patch's ground: nought while its fine ground is out of the memory.
    pub(super) fn word(&self, patch: u64) -> u64 {
        let before = self.before.lock().expect("the ground's lock");
        let out = self.out.lock().expect("the ground's lock");
        let held = u64::from(!out.contains_key(&patch));
        held * (1 + before.get(&patch).copied().unwrap_or(0))
    }

    /// How far the ground that answers in the patch stands over the ball's own: nought where its fine ground is held.
    fn coarse_m(&self, patch: u64) -> f64 {
        let over = *self.coarse_over_m.lock().expect("the ground's lock");
        over.unwrap_or(-COARSE_BELOW_M) * f64::from(u8::from(self.word(patch) == 0))
    }

    /// The highest ground that the ball can answer with, metres from its centre.
    fn highest_m(&self) -> f64 {
        let over = *self.coarse_over_m.lock().expect("the ground's lock");
        HOME_LEVEL_M + over.unwrap_or(0.0).max(0.0)
    }

    /// The coarser ground stands `over_m` over the ball's own (under it where that is less than nought).
    pub(super) fn coarse_over(&self, over_m: f64) {
        *self.coarse_over_m.lock().expect("the ground's lock") = Some(over_m);
    }

    /// The patch as the ground states it now.
    pub(super) fn stated(&self, patch: u64) -> Patch {
        Patch {
            id: patch,
            word: self.word(patch),
        }
    }

    /// ★ The patch's fine ground leaves the realm's memory, and the realm's store lacks it: the coarser ground answers
    /// there, and nothing says a change.
    pub(super) fn leaves(&self, patch: u64) {
        let mut out = self.out.lock().expect("the ground's lock");
        out.insert(patch, Away::default());
    }

    /// ★ The patch's fine ground leaves the realm's memory, and the realm's own store has it: it is back `needs` ticks
    /// after the first tread there ([`Ball::serve`]).
    pub(super) fn goes_to_disk(&self, patch: u64, needs: u64) {
        let away = Away {
            needs: Some(needs),
            left: None,
        };
        let mut out = self.out.lock().expect("the ground's lock");
        out.insert(patch, away);
    }

    /// ★ The patch's ground is made again, at the same height, whoever holds it: its news comes with its new word.
    pub(super) fn made_again(&self, patch: u64) {
        self.another(patch);
    }

    /// Whether the patch's fine ground is on its way from the realm's own store.
    fn comes(&self, patch: u64) -> bool {
        let out = self.out.lock().expect("the ground's lock");
        out.get(&patch).is_some_and(|away| away.left.is_some())
    }

    /// ★ From now on the ball holds its ground as the game's provider does ([`Life`]).
    pub(super) fn lives(&self, holds: u64, needs: u64) {
        let life = Life {
            holds,
            needs,
            ..Life::default()
        };
        *self.life.lock().expect("the ground's lock") = Some(life);
    }

    /// ★ The patches that the realm keeps now.
    pub(super) fn kept(&self) -> Vec<u64> {
        let kept = self.kept.lock().expect("the ground's lock");
        kept.iter().copied().collect()
    }

    /// ★ The patch's tile is made again and is the very same ground, whoever holds it: its news has the word that it had.
    pub(super) fn says_again(&self, patch: u64) {
        self.changed.lock().expect("the ground's lock").push(patch);
    }

    /// ★ The finer ground that the patch waited for can never be made: the ground that answers there is the final one, and the news has the
    /// word that it had.
    pub(super) fn never_gets_finer(&self, patch: u64) {
        let mut not_final = self.not_final.lock().expect("the ground's lock");
        not_final.remove(&patch);
        self.says_again(patch);
    }

    /// ★ The realm takes the record of a patch back that nobody holds: it is nowhere, and the news says so.
    pub(super) fn takes_back(&self, patch: u64) {
        self.leaves(patch);
        self.lost.lock().expect("the ground's lock").insert(patch);
        self.changed.lock().expect("the ground's lock").push(patch);
    }

    /// ★ The record that the realm took back is made again, at the same height: the store has it from now on.
    pub(super) fn is_made(&self, patch: u64, needs: u64) {
        let is_kept = self.kept().contains(&patch);
        let away = Away {
            needs: Some(needs),
            left: is_kept.then_some(needs),
        };
        let mut out = self.out.lock().expect("the ground's lock");
        out.insert(patch, away);
        self.lost.lock().expect("the ground's lock").remove(&patch);
        self.another(patch);
    }

    /// ★ The end of a tick at the realm's own store: each patch that somebody trod on comes a tick nearer, and one that
    /// is here says so.
    pub(super) fn serve(&self) {
        self.lets_go();
        let mut out = self.out.lock().expect("the ground's lock");
        let mut here = Vec::new();
        for (patch, away) in out.iter_mut() {
            away.left = away.left.map(|left| left - 1);
            if away.left == Some(0) {
                here.push(*patch);
            }
        }
        out.retain(|patch, _| !here.contains(patch));
        self.changed.lock().expect("the ground's lock").extend(here);
    }

    /// ★ What nobody needs leaves the memory ([`Life`]).
    fn lets_go(&self) {
        let mut life = self.life.lock().expect("the ground's lock");
        let Some(life) = life.as_mut() else {
            return;
        };
        let mut out = self.out.lock().expect("the ground's lock");
        let kept = self.kept.lock().expect("the ground's lock");
        for (patch, age) in (0..).zip(&mut life.ages) {
            *age += 1;
            if (*age > life.holds) & !kept.contains(&patch) {
                out.entry(patch).or_insert(Away {
                    needs: Some(life.needs),
                    left: None,
                });
            }
        }
    }

    /// ★ The very ground that left comes back: it says so, with the word that it had.
    pub(super) fn comes_back(&self, patch: u64) {
        self.out.lock().expect("the ground's lock").remove(&patch);
        self.changed.lock().expect("the ground's lock").push(patch);
    }

    /// ★ From now on the ball says that it stands under a body whose lowest point is more than `from_m` over the ground that
    /// answers, and for which no ground is on its way (F8-17a, rule (k)).
    pub(super) fn says_it_is_under(&self, from_m: f64) {
        *self.says_from_m.lock().expect("the ground's lock") = Some(from_m);
    }

    /// ★ How many places were read for a body's floor so far.
    pub(super) fn floors_read(&self) -> u64 {
        *self.places_read.lock().expect("the ground's lock")
    }

    /// Where the realm reads a floor is noted from now on.
    pub(super) fn watch(&self) {
        *self.trodden.lock().expect("the ground's lock") = Some(Vec::new());
    }

    /// Where the realm read a floor since the last call.
    pub(super) fn take_trodden(&self) -> Vec<DVec3> {
        let mut trodden = self.trodden.lock().expect("the ground's lock");
        trodden.replace(Vec::new()).unwrap_or_default()
    }

    /// The patch's ground answers but is not final from now (a change of the patch).
    pub(super) fn hold_not_final(&self, patch: u64) {
        self.not_final
            .lock()
            .expect("the ground's lock")
            .insert(patch);
        self.another(patch);
    }

    /// The patch's final ground joins (a change of the patch).
    pub(super) fn make_final(&self, patch: u64) {
        self.not_final
            .lock()
            .expect("the ground's lock")
            .remove(&patch);
        self.another(patch);
    }
}

pub(super) struct Shared(pub(super) Arc<Ball>);

impl Ground for Shared {
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        let patch = Ball::patch(dir);
        let coarse = self.0.coarse_m(patch);
        let dropped = self.0.dropped.lock().expect("the ground's lock");
        Some(HOME_LEVEL_M - dropped.get(&patch).copied().unwrap_or(0.0) + coarse)
    }
    fn read(&self, dir: DVec3, low_m: f64) -> (Option<f64>, bool) {
        *self.0.places_read.lock().expect("the ground's lock") += 1;
        let comes = self.0.comes(Ball::patch(dir)) & (low_m <= self.0.highest_m());
        (self.radius_m(dir), comes)
    }
    fn is_under(&self, dirs: &mut dyn Iterator<Item = DVec3>, top_m: f64) -> bool {
        let says_from_m = *self.0.says_from_m.lock().expect("the ground's lock");
        let Some(from_m) = says_from_m else {
            return false;
        };
        for dir in dirs {
            let ground_m = self.radius_m(dir).expect("the ball answers everywhere");
            if self.0.comes(Ball::patch(dir)) | (ground_m + from_m >= top_m) {
                return false;
            }
        }
        true
    }
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        vec![self.0.stated(Ball::patch(dir))]
    }
    /// The patches at `at` and at the ends of a cross round it, two kilometres and the body's own size away.
    fn tread(&self, at: DVec3, own_m: f64) {
        let mut trodden = self.0.trodden.lock().expect("the ground's lock");
        trodden.iter_mut().for_each(|places| places.push(at));
        let up = at.normalize_or_zero();
        let (along, reach_m) = (up.any_orthonormal_vector(), 2_000.0 + own_m);
        let across = up.cross(along);
        let mut out = self.0.out.lock().expect("the ground's lock");
        let mut life = self.0.life.lock().expect("the ground's lock");
        for off in [DVec3::ZERO, along, -along, across, -across] {
            let patch = Ball::patch((at + off * reach_m).normalize_or_zero());
            if let Some(away) = out.get_mut(&patch) {
                away.left = away.left.or(away.needs);
            }
            if let Some(life) = life.as_mut() {
                life.ages[patch as usize] = 0;
            }
        }
    }
    /// (★ The coarser ground that answers where the fine one is out of the memory is not the final one: F8-17a, rule (i).)
    fn final_at(&self, dir: DVec3) -> bool {
        let patch = Ball::patch(dir);
        let not_final = self.0.not_final.lock().expect("the ground's lock");
        !not_final.contains(&patch) & (self.0.word(patch) != 0)
    }
    fn changed(&self) -> Vec<Patch> {
        let changed = std::mem::take(&mut *self.0.changed.lock().expect("the ground's lock"));
        let before = self.0.before.lock().expect("the ground's lock");
        let lost = self.0.lost.lock().expect("the ground's lock");
        // (The news of a ground that nobody holds has the word of the ground that was made.)
        let news = changed.into_iter().map(|id| Patch {
            id,
            word: if lost.contains(&id) {
                Patch::UNKNOWN
            } else {
                1 + before.get(&id).copied().unwrap_or(0)
            },
        });
        news.collect()
    }
    fn keep(&self, begins: &[u64], ends: &[u64]) {
        let mut kept = self.0.kept.lock().expect("the ground's lock");
        let mut out = self.0.out.lock().expect("the ground's lock");
        for patch in begins {
            assert!(kept.insert(*patch), "{patch} was not kept");
            if let Some(away) = out.get_mut(patch) {
                away.left = away.left.or(away.needs);
            }
        }
        for patch in ends {
            assert!(kept.remove(patch), "{patch} was kept");
        }
    }
}

/// ★ THE LAW'S PASS ALONE (G-SCALE's timed scope): the same function the placement writer runs first, with no book.
fn law_pass(
    config: Res<StubConfig>,
    clock: Res<ClockSample>,
    mut regions: ResMut<RealmRegions>,
    mut driven: ResMut<MovingChildren>,
    mut standing: ResMut<Standing>,
    (field, turn, level, ground, coming, medium): crate::stub::placement::RealmFacts,
) {
    crate::stub::placement::step_children(
        &config,
        clock.universe_tick,
        &mut regions,
        &mut driven,
        &mut standing,
        (&field, &turn, &level, &ground, &coming, &medium),
    );
}

/// The home planet's realm with its hulls, and its passes.
struct Rig {
    world: World,
    stand: Schedule,
    writer: Schedule,
    pass: Schedule,
    ball: Arc<Ball>,
}

impl Rig {
    /// The home planet's realm: the point mass of its `G·M` word, its told turn about z, its level, a ground that is the
    /// level's sphere and the game's tick; each hull berthed with its centre at its place, in the realm's own axes.
    fn home(hulls: &[(RealmId, DVec3)]) -> Rig {
        let ball = Arc::new(Ball::default());
        let faced: Vec<_> = hulls
            .iter()
            .map(|&(hull, at)| (hull, at, DQuat::IDENTITY))
            .collect();
        Rig::home_on(&faced, Box::new(Shared(Arc::clone(&ball))), ball)
    }

    /// The home planet's realm on `ground`, each hull berthed with its centre at its place and its own facing (the cure of
    /// S1.6's downhill defect: the hulls on a slope).
    fn home_on(hulls: &[(RealmId, DVec3, DQuat)], ground: Box<dyn Ground>, ball: Arc<Ball>) -> Rig {
        let mut forest = vec![region(PLANET, None, DVec3::ZERO, 2.0 * HOME_LEVEL_M)];
        forest.extend(
            hulls
                .iter()
                .map(|&(hull, at, _)| region_box(hull, Some(PLANET), at, HULL_HALF)),
        );
        let facings: BTreeMap<RealmId, DQuat> = hulls
            .iter()
            .map(|&(hull, _, facing)| (hull, facing))
            .collect();
        let mut world = World::new();
        world.insert_resource(StubConfig {
            tick_dt_s: GAME_DT,
            ..config()
        });
        world.insert_resource(ClockSample::default());
        world.insert_resource(
            RealmRegions::new(forest)
                .with_berthed_facings(facings)
                .with_own_realm(PLANET),
        );
        world.insert_resource(Placements::default());
        world.insert_resource(MovingChildren::default());
        world.insert_resource(RealmField(Some(home_field())));
        world.insert_resource(FrameTurn(Some(home_turn())));
        world.insert_resource(RealmLevel(Some(HOME_LEVEL_M)));
        world.insert_resource(GroundSource(Some(ground)));
        world.insert_resource(crate::stub::stand::GroundComing::default());
        // ★ THE REALM'S MEDIUM (ruling B403; the merge of PH54): one of the facts the one law reads of its realm. None here.
        world.insert_resource(crate::stub::drive::RealmMedium::default());
        // ★ THE REALM'S PAUSE (F8-3; ruling PH62): the placement writer reads it. Not paused here.
        world.insert_resource(crate::stub::pause::RealmPause::default());
        world.insert_resource(crate::stub::drive::RealmBodies::default());
        world.insert_resource(crate::stub::containment::ExteriorScan::default());
        world.insert_resource(StubStats::default());
        world.insert_resource(Standing::default());
        world.insert_resource(crate::stub::aoi::ChildLiveness::default());
        let (mut stand, mut writer, mut pass) = (
            Schedule::default(),
            Schedule::default(),
            Schedule::default(),
        );
        stand.add_systems(stand_on_ground);
        writer.add_systems(author_placements);
        pass.add_systems(law_pass);
        Rig {
            world,
            stand,
            writer,
            pass,
            ball,
        }
    }

    /// The stand's pass at universe tick `at`.
    fn stand_at(&mut self, at: u64) {
        self.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(at);
        self.stand.run(&mut self.world);
    }

    /// One whole tick: the stand, then the placement writer (the law's pass and the books).
    fn tick(&mut self, at: u64) {
        self.stand_at(at);
        self.writer.run(&mut self.world);
    }

    fn book(&self) -> &MovingChildren {
        self.world.resource::<MovingChildren>()
    }

    fn motion(&self, child: RealmId) -> AuthoredMotion {
        self.book().motion_of(child).expect("a motion")
    }

    /// The child's rest clock, while it is awake.
    fn slow_steps(&self, child: RealmId) -> Option<u32> {
        self.book()
            .integrator_book()
            .0
            .get(&child)
            .map(|held| held.slow_steps)
    }

    fn stepped(&self) -> u64 {
        self.book().integrator_book().stepped_last()
    }

    /// Where the realm stands a parked child before any tick: its berth, metres from the realm's centre.
    fn berth(&self, child: RealmId) -> DVec3 {
        let (stood, tier) = self.world.resource::<RealmRegions>().stood_place(child);
        stood.delta_m(vd_core::pose::LatticePos::ORIGIN, tier)
    }

    /// ★ THE FENCE-POST (PH-Q11): from tick `from` on, the child passes `N` steps in a row and rests at the end of the
    /// N-th. The ticks are counted from the first passing step of the run that rests it (read off its count, so a run
    /// that began before `from` is counted whole); the rest tick is returned. Once the run is found, each step's count is
    /// checked to be one more than the last, and it rests at N.
    fn rests_after_n_passing_steps(&mut self, child: RealmId, from: u64, limit: u64) -> u64 {
        let need = vd_core::law::rest_steps(GAME_DT);
        let mut first_pass = None;
        for now in from..from + limit {
            self.tick(now);
            if self.book().rests(child) {
                let first = first_pass.expect("it passed before it rested");
                assert_eq!(now - first + 1, u64::from(need), "the N-th passing step");
                return now;
            }
            let count = self.slow_steps(child).expect("awake");
            match first_pass {
                None if count >= 1 => first_pass = Some(now + 1 - u64::from(count)),
                None => {}
                Some(first) => assert_eq!(u64::from(count), now - first + 1, "tick {now}"),
            }
        }
        panic!("{child:?} never rested")
    }
}

/// The radial height and radial speed of a motion.
pub(super) fn radial(m: &AuthoredMotion) -> (f64, f64) {
    let (p, v) = (m.metres(), m.vel_mps());
    (p.length(), v.dot(p) / p.length())
}

/// ★ G-REST ITEMS 1 AND 2 (S1.5; the plan §3.23, written before the run). Hull 15 berthed 200 m over its floor on the home
/// planet's level, at the equator and at 45°, nobody driving it.
///
/// 1. It falls by the law. The known answer is `t = arcosh(1/(1 − γh/g₀))/√γ` from the pinned words; the formula's own
///    error is +0.014 µs at the equator and −0.053 µs at 45° (a model against RK4 at 1 ms). The book redoes the landing
///    step as the floor step, so the time is read at the law's level: from the last state over the floor, one split step
///    with no contact and the crossing of `r_f` on the Hermite cubic, counted from the start of the hull's first step.
///    **Tolerance 1 µs.** Then it rests at the end of its N-th passing step on its floor (N = 50 at 0.02 s).
/// 2. At rest, 10 000 ticks more: its record (place, velocity, facing, spin) stays the same, bit for bit, at every tick,
///    and the law steps **0** bodies at every tick (exact).
#[test]
fn g_rest_a_hull_falls_by_the_known_answer_rests_on_its_floor_and_costs_nothing_at_rest() {
    let ambient = home_ambient();
    for lat_deg in [0.0_f64, 45.0] {
        let lat = lat_deg.to_radians();
        let up = DVec3::new(lat.cos(), 0.0, lat.sin());
        let r_f = floor_along(up);
        let mut rig = Rig::home(&[(HULL, up * (r_f + 200.0))]);
        // The known answer, from the pinned words alone.
        let (gm, om, r0, s) = (
            home_gm(),
            std::f64::consts::TAU / HOME_DAY_S,
            HOME_LEVEL_M,
            lat.sin(),
        );
        let g0 = gm / (r_f * r_f) - om * om * r_f * (1.0 - s * s)
            + om * om * r0.powi(5) * 0.5 * (3.0 * s * s - 1.0) / r_f.powi(4);
        let gamma = 2.0 * gm / r_f.powi(3);
        let h = rig.berth(HULL).length() - r_f;
        let known = (1.0 / (1.0 - gamma * h / g0)).acosh() / gamma.sqrt();
        // The fall: the stand enters it at its berth at the first statement, and the writer steps it from that tick.
        let first = 1_000_u64;
        let mut over = None;
        let mut landed = None;
        for now in first..first + 2_000 {
            rig.tick(now);
            assert!(rig.book().moves(HULL), "awake while it falls");
            let m = rig.motion(HULL);
            if m.metres().length() <= r_f + CONTACT_SLOP_M {
                landed = Some(now);
                break;
            }
            over = Some((now, m));
        }
        let landed = landed.expect("the hull landed");
        let (last, m0) = over.expect("a state over the floor");
        assert_eq!(landed, last + 1);
        // The landing step again, with no contact: the law's own split step from the last state over the floor.
        let instants = (
            vd_core::kinematics::secs_since_epoch(last, 1.0 / GAME_DT),
            vd_core::kinematics::secs_since_epoch(landed, 1.0 / GAME_DT),
        );
        let m1 = crate::stub::drive::advance_driven_between(
            &m0,
            [0; 3],
            [0; 3],
            None,
            &ambient,
            &Place::OPEN,
            instants,
            GAME_DT,
        );
        let ((ra, ua), (rb, ub)) = (radial(&m0), radial(&m1));
        assert!((ra > r_f) & (rb < r_f), "the free step crosses the floor");
        let hermite = |f: f64| {
            let (f2, f3) = (f * f, f * f * f);
            (2.0 * f3 - 3.0 * f2 + 1.0) * ra
                + (f3 - 2.0 * f2 + f) * GAME_DT * ua
                + (-2.0 * f3 + 3.0 * f2) * rb
                + (f3 - f2) * GAME_DT * ub
        };
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..200 {
            let f = 0.5 * (lo + hi);
            if hermite(f) > r_f {
                lo = f;
            } else {
                hi = f;
            }
        }
        // Counted from the start of the hull's first step (the step that ends at `first`).
        let fell = (last - (first - 1)) as f64 * GAME_DT + 0.5 * (lo + hi) * GAME_DT;
        let error_us = (fell - known) * 1.0e6;
        println!(
            "G-REST item 1 at {lat_deg}°: h {h:.6} m, the law {fell:.9} s, the known answer {known:.9} s, \
             {error_us:+.4} µs"
        );
        assert!(error_us.abs() <= 1.0, "{error_us} µs at {lat_deg}°");
        // ★ IT RESTS at the end of its N-th passing step, on its floor, with nought speed and nought spin.
        let rested = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
        let at_rest = rig.motion(HULL);
        let record = at_rest.motion_record(0);
        assert_eq!(record.velocity, [0; 3]);
        assert_eq!(record.spin, [0; 3]);
        let off_floor = at_rest.metres().length() - r_f;
        assert!(
            off_floor.abs() <= CONTACT_SLOP_M,
            "{off_floor} m off its floor"
        );
        println!(
            "G-REST item 1 at {lat_deg}°: landed at tick {landed}, rested at tick {rested} \
             ({} ticks later), {off_floor:+.3e} m off its floor",
            rested - landed
        );
        // ★ ITEM 2: 10 000 ticks more at rest — the record bit for bit, and no body stepped.
        for now in rested + 1..=rested + 10_000 {
            rig.tick(now);
            assert!(rig.book().rests(HULL), "tick {now}");
            assert_eq!(rig.motion(HULL).motion_record(0), record, "tick {now}");
            assert_eq!(rig.stepped(), 0, "tick {now}");
        }
    }
}

/// ★ G-REST ITEM 5 (S1.5; the plan §3.23, written before the run). Hull 15 at rest on patch 1 of the test ground at the
/// equator; the patch drops 2 m at tick k.
/// - At the end of the stand's pass at tick k, the hull is not at rest (exact).
/// - The ramp carries it to its new floor in 0.5 s: at the ramp's end its place is within 1 µm of its new floor.
/// - It rests again N passing steps later.
#[test]
fn g_rest_the_ground_drops_under_a_resting_hull_the_ramp_carries_it_and_it_rests_again() {
    let r_f = floor_along(DVec3::X);
    // Its belly a metre in the ground: the first statement stands it at once on its floor and enters it awake.
    let mut rig = Rig::home(&[(HULL, DVec3::X * (r_f - 1.0))]);
    rig.tick(1_000);
    assert!(rig.book().moves(HULL));
    let stood = rig.motion(HULL).metres().length();
    assert!((stood - r_f).abs() <= 1.0e-6, "stood {stood} against {r_f}");
    let rested = rig.rests_after_n_passing_steps(HULL, 1_001, 500);
    // The patch under it drops 2 m.
    let k = rested + 10;
    for now in rested + 1..k {
        rig.tick(now);
    }
    rig.ball.drop_patch(1, 2.0);
    rig.stand_at(k);
    assert!(
        !rig.book().rests(HULL),
        "awake at the end of the stand's pass at tick k"
    );
    assert!(rig.book().carried(HULL), "its ground carries it");
    rig.writer.run(&mut rig.world);
    let ramp_ticks = (crate::stub::stand::STAND_RAMP_S / GAME_DT).round() as u64;
    let mut landed = None;
    for now in k + 1..k + 2 * ramp_ticks {
        rig.stand_at(now);
        if !rig.book().carried(HULL) {
            landed = Some(now);
            break;
        }
        rig.writer.run(&mut rig.world);
    }
    let landed = landed.expect("the ramp landed");
    assert_eq!(landed - k, ramp_ticks, "the ramp's 0.5 s");
    let off = rig.motion(HULL).metres().length() - (r_f - 2.0);
    println!(
        "G-REST item 5: the ramp landed {} ticks after the drop, {off:+.3e} m off its new floor",
        landed - k
    );
    assert!(off.abs() <= 1.0e-6, "{off} m off its new floor");
    // The writer's pass at the ramp's end is the first step the law holds it on its new floor.
    rig.writer.run(&mut rig.world);
    let first = rig.slow_steps(HULL).expect("awake");
    assert_eq!(first, 1, "the first step on its new floor passes");
    let again = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
    let need = u64::from(vd_core::law::rest_steps(GAME_DT));
    assert_eq!(
        again - landed + 1,
        need,
        "it rests again N passing steps later"
    );
}

/// ★ G-FINAL 1 (PH22; the step 1 plan's §3.26, written before the run). Hull 15 berthed 200 m over its floor at the
/// equator, its ground answering but not final: for 120 ticks it is not in the law, not on a ramp, and its berth stays the
/// same bit for bit. When its ground becomes final (its patch changes) it enters the law and falls exactly as a hull whose
/// first statement is on that ground: its record bit for bit at each of 120 more ticks.
#[test]
fn g_final_1_a_parked_hull_waits_at_its_berth_until_its_ground_is_final_then_falls_as_on_a_first_statement()
 {
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let mut waiting = Rig::home(&[(HULL, berth)]);
    waiting.ball.hold_not_final(1);
    let start = waiting.berth(HULL);
    let first = 1_000_u64;
    for now in first..first + 120 {
        waiting.tick(now);
        assert_eq!(
            waiting.book().motion_of(HULL),
            None,
            "tick {now}: not in the law"
        );
        assert!(
            !waiting.world.resource::<Standing>().ramps(HULL),
            "tick {now}: not on a ramp"
        );
        assert_eq!(waiting.berth(HULL), start, "tick {now}: its berth");
    }
    assert!(
        waiting.world.resource::<Standing>().stands(HULL),
        "its ground is still read"
    );
    let k = first + 120;
    waiting.ball.make_final(1);
    let mut reference = Rig::home(&[(HULL, berth)]);
    for now in k..k + 120 {
        waiting.tick(now);
        reference.tick(now);
        assert!(reference.book().moves(HULL), "tick {now}: it falls");
        assert_eq!(
            waiting.motion(HULL).motion_record(0),
            reference.motion(HULL).motion_record(0),
            "tick {now}"
        );
    }
    let fell = start.length() - waiting.motion(HULL).metres().length();
    println!(
        "G-FINAL 1: waited 120 ticks at its berth, then fell {fell:.6} m in 120 ticks, bit for bit"
    );
}

/// ★ G-FINAL 2 (PH22; §3.26). Hull 15 at rest on its floor; the patch under it drops 2 m and is not final: for 120 ticks
/// it stays at rest, is not carried, and its record stays the same bit for bit. When the patch is final again, the ramp
/// carries it to its new floor within 1 µm (G-REST item 5's bound).
#[test]
fn g_final_2_a_resting_hull_whose_ground_stops_being_final_is_not_carried_until_it_is_final_again()
{
    let r_f = floor_along(DVec3::X);
    let mut rig = Rig::home(&[(HULL, DVec3::X * (r_f - 1.0))]);
    rig.tick(1_000);
    let rested = rig.rests_after_n_passing_steps(HULL, 1_001, 500);
    let record = rig.motion(HULL).motion_record(0);
    rig.ball.hold_not_final(1);
    rig.ball.drop_patch(1, 2.0);
    for now in rested + 1..rested + 121 {
        rig.tick(now);
        assert!(rig.book().rests(HULL), "tick {now}: at rest");
        assert!(!rig.book().carried(HULL), "tick {now}: not carried");
        assert_eq!(rig.motion(HULL).motion_record(0), record, "tick {now}");
    }
    let k = rested + 121;
    rig.ball.make_final(1);
    rig.stand_at(k);
    assert!(rig.book().carried(HULL), "its final ground carries it");
    rig.writer.run(&mut rig.world);
    let ramp_ticks = (crate::stub::stand::STAND_RAMP_S / GAME_DT).round() as u64;
    let mut landed = None;
    for now in k + 1..k + 2 * ramp_ticks {
        rig.stand_at(now);
        if !rig.book().carried(HULL) {
            landed = Some(now);
            break;
        }
        rig.writer.run(&mut rig.world);
    }
    assert_eq!(landed.expect("the ramp landed") - k, ramp_ticks);
    let off = rig.motion(HULL).metres().length() - (r_f - 2.0);
    println!(
        "G-FINAL 2: not carried for 120 ticks; then the ramp landed {off:+.3e} m off its new floor"
    );
    assert!(off.abs() <= 1.0e-6, "{off} m off its new floor");
}

/// ★ G-FINAL 4, THE HULL (PH22; §3.26). Hull 15 falls from 200 m over its floor; 10 ticks into the fall its ground stops
/// being final. An awake hull does not wait: its record equals the record of the same fall on final ground, bit for bit,
/// at every tick until it has rested for 10 ticks.
#[test]
fn g_final_4_an_awake_hull_does_not_wait_for_its_final_ground() {
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let (mut a, mut b) = (Rig::home(&[(HULL, berth)]), Rig::home(&[(HULL, berth)]));
    let mut rested = None;
    for now in 1_000_u64..4_000 {
        if now == 1_010 {
            a.ball.hold_not_final(1);
        }
        a.tick(now);
        b.tick(now);
        assert_eq!(
            a.motion(HULL).motion_record(0),
            b.motion(HULL).motion_record(0),
            "tick {now}"
        );
        if b.book().rests(HULL) {
            let at = *rested.get_or_insert(now);
            if now >= at + 10 {
                break;
            }
        }
    }
    let at = rested.expect("it rested");
    assert!(
        a.book().rests(HULL),
        "it rests on the ground that is not final"
    );
    println!(
        "G-FINAL 4 (the hull): fell, landed and rested at tick {at}, bit for bit with the fall on final ground"
    );
}

/// The node that hosts hull 15 (its up-lanes' attested sender).
const HULL_NODE: NodeId = NodeId(77);

/// Hull 15's coordinate: a ship inside the planet 9 — the sender's name on its up-lanes.
fn hull_coord() -> RealmCoord {
    RealmCoord::from_path(RealmPath::from_levels(vec![
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Universe, 0),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Galaxy, 2),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::System, 7),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Planet, 9),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Ship, 15),
    ]))
    .expect("a five-level path has a leaf")
}

/// ★ HULL 15 STATES WHAT IT IS AND WHAT IT DOES AT `at` (PH22; §3.26 G-FINAL 7): its facts (50 t, 12 m², 0.82) and its
/// drive `push`, admitted through the realm's own up-lanes (`drive::on_child_facts`, `drive::on_child_drive`) as the
/// tick's inbound admits them after the tick's pass.
fn admit_up(rig: &mut Rig, at: u64, push: [i64; 3]) {
    let berth = {
        let regions = rig.world.resource::<RealmRegions>();
        let (stood, tier) = regions.stood_place(HULL);
        (regions.facing_of(HULL), stood, tier)
    };
    let nodes = BTreeMap::from([(HULL, HULL_NODE)]);
    let mut stats = crate::stub::StubStats::default();
    let mut driven = rig.world.resource_mut::<MovingChildren>();
    let book = driven.integrator_mut();
    crate::stub::drive::on_child_facts(
        vd_wire::intershard::ChildFacts {
            child: hull_coord(),
            child_fence: Fence(3),
            at: UniverseTick(at),
            mass_g: 50_000_000,
            cross_section_mm2: 12_000_000,
            drag_micro: 820_000,
            declared: vd_wire::intershard::DeclaredStates::default(),
        },
        HULL_NODE,
        PLANET,
        true,
        &nodes,
        berth,
        book,
        &mut stats,
    );
    crate::stub::drive::on_child_drive(
        vd_wire::intershard::ChildDrive {
            child: hull_coord(),
            child_fence: Fence(3),
            at: UniverseTick(at),
            push,
            turn: [0; 3],
        },
        HULL_NODE,
        PLANET,
        true,
        &nodes,
        berth,
        book,
        &mut stats,
    );
    assert_eq!(
        (stats.child_facts_received, stats.child_drive_received),
        (1, 1),
        "tick {at}: both admitted"
    );
}

/// ★ G-FINAL 7, THE HULL'S ORDER (PH22; §3.26, written before the run). Hull 15 berthed 200 m over its floor at the
/// equator, its ground answering but not final; its facts and a nought drive admitted every tick, (a) from before the
/// stand's first statement and (b) from after it. For 120 ticks its berth and its record stay bit for bit, it is not in
/// the law, the law steps no body and it is on no ramp. When its ground becomes final it enters the law at its berth
/// and falls: its record at each of 120 more ticks equals, bit for bit, that of a hull given the same facts and drive at
/// the same ticks whose ground is final from its first statement.
#[test]
fn g_final_7_a_hull_whose_facts_come_first_waits_for_its_final_ground_then_falls_as_on_a_first_statement()
 {
    assert_eq!(hull_coord().lowered(), HULL);
    assert_eq!(hull_coord().parent().expect("a parent").lowered(), PLANET);
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let first = 1_000_u64;
    let k = first + 120;
    for (case, from) in [("(a) before", first - 1), ("(b) after", first)] {
        let mut waiting = Rig::home(&[(HULL, berth)]);
        waiting.ball.hold_not_final(1);
        let start = waiting.berth(HULL);
        if from < first {
            admit_up(&mut waiting, from, [0; 3]);
        }
        let mut record = None;
        for now in first..k {
            waiting.tick(now);
            admit_up(&mut waiting, now, [0; 3]);
            let held = waiting.motion(HULL).motion_record(0);
            assert_eq!(
                *record.get_or_insert(held),
                held,
                "{case}, tick {now}: its record"
            );
            assert!(
                !waiting.book().in_law(HULL) & !waiting.book().rests(HULL),
                "{case}, tick {now}: not in the law"
            );
            assert_eq!(
                waiting.stepped(),
                0,
                "{case}, tick {now}: the law steps no body"
            );
            assert!(
                !waiting.world.resource::<Standing>().ramps(HULL),
                "{case}, tick {now}: on no ramp"
            );
            assert_eq!(waiting.berth(HULL), start, "{case}, tick {now}: its berth");
        }
        waiting.ball.make_final(1);
        let mut reference = Rig::home(&[(HULL, berth)]);
        admit_up(&mut reference, k - 1, [0; 3]);
        for now in k..k + 120 {
            waiting.tick(now);
            reference.tick(now);
            admit_up(&mut waiting, now, [0; 3]);
            admit_up(&mut reference, now, [0; 3]);
            assert!(reference.book().moves(HULL), "{case}, tick {now}: it falls");
            assert_eq!(
                waiting.motion(HULL).motion_record(0),
                reference.motion(HULL).motion_record(0),
                "{case}, tick {now}"
            );
        }
        let fell = start.length() - waiting.motion(HULL).metres().length();
        println!(
            "G-FINAL 7 {case}: its facts admitted, it waited 120 ticks at its berth, then fell {fell:.6} m in 120 ticks, \
             bit for bit"
        );
    }
}

/// ★ G-FINAL 13, A HULL THAT WAITS FOR ITS FINAL GROUND OWES NO TICK (F8-16b, rule 5; the step 1 plan's §3.124 part A2; FOUND
/// by a reader, and written before the cure). Hull 15 of G-FINAL 7 (a) waits at its berth, 200 m over its floor. Its realm
/// goes on behind a pause, and the hull's own lease comes back 30 ticks later. 20 ticks after that its ground becomes final.
/// Required: from that tick on its record is, bit for bit, that of the hull whose ground is final from its first statement.
///
/// PREDICTED on the text before: FAILS at the first of these ticks: the hull takes a step for each tick of its lease too, so
/// it falls for 0.6 s in one tick.
///
/// **Example.** The home planet's computer goes on after an outage of the orchestrator, and it still reads the fine ground
/// under a parked ship from its disk. The ship stands still until the ground is here. Then it settles, as after each start of
/// the planet, and does not drop by a metre in one picture.
#[test]
fn g_final_13_a_hull_that_waits_for_its_final_ground_owes_no_tick_of_its_lease() {
    let berth = DVec3::X * (floor_along(DVec3::X) + 200.0);
    let (first, k) = (1_000_u64, 1_060_u64);
    let mut waiting = Rig::home(&[(HULL, berth)]);
    waiting.ball.hold_not_final(1);
    admit_up(&mut waiting, first - 1, [0; 3]);
    for now in first..k {
        let mut hulls = waiting.world.resource_mut::<MovingChildren>();
        if now == first + 10 {
            hulls.pause_child(HULL, Fence(3));
        }
        if now == first + 40 {
            assert_eq!(hulls.unpause(HULL), Some(Fence(3)), "its lease is back");
        }
        waiting.tick(now);
        admit_up(&mut waiting, now, [0; 3]);
    }
    waiting.ball.make_final(1);
    let mut reference = Rig::home(&[(HULL, berth)]);
    admit_up(&mut reference, k - 1, [0; 3]);
    for now in k..k + 120 {
        for rig in [&mut waiting, &mut reference] {
            rig.tick(now);
            admit_up(rig, now, [0; 3]);
        }
        assert_eq!(
            waiting.motion(HULL).motion_record(0),
            reference.motion(HULL).motion_record(0),
            "tick {now}"
        );
    }
}

/// ★ G-FINAL 7, THE PUSH AND THE REALM WITH NO GROUND (PH22; §3.26, written before the run). A push that is not nought,
/// admitted while hull 15 waits, puts it in the law at that tick: from then its record equals, bit for bit, that of a
/// hull over the same ground whose facts and push first arrive at that tick. In a realm with no ground, a hull opened by
/// its facts and a nought drive alone is stepped by the law bit for bit as a hull a push put in the law at that tick.
#[test]
fn g_final_7_a_push_puts_a_waiting_hull_in_the_law_and_a_realm_with_no_ground_steps_it() {
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let up = [20 * vd_wire::intershard::DRIVE_UNITS_PER_MPS2 as i64, 0, 0];
    let (first, p) = (1_000_u64, 1_060_u64);
    let (mut waiting, mut late) = (Rig::home(&[(HULL, berth)]), Rig::home(&[(HULL, berth)]));
    for rig in [&mut waiting, &mut late] {
        rig.ball.hold_not_final(1);
    }
    admit_up(&mut waiting, first - 1, [0; 3]);
    for now in first..p {
        waiting.tick(now);
        late.tick(now);
        admit_up(&mut waiting, now, [0; 3]);
    }
    for now in p..p + 120 {
        waiting.tick(now);
        late.tick(now);
        admit_up(&mut waiting, now, up);
        admit_up(&mut late, now, up);
        assert!(waiting.book().in_law(HULL), "tick {now}: in the law");
        assert_eq!(
            waiting.motion(HULL).motion_record(0),
            late.motion(HULL).motion_record(0),
            "tick {now}"
        );
    }
    let rose = waiting.motion(HULL).metres().length() - berth.length();
    println!(
        "G-FINAL 7 (the push): in the law at its push, rose {rose:.6} m in 119 ticks, bit for bit"
    );
    // The realm with no ground.
    let (mut opened, mut pushed) = (Rig::home(&[(HULL, berth)]), Rig::home(&[(HULL, berth)]));
    for rig in [&mut opened, &mut pushed] {
        rig.world.resource_mut::<GroundSource>().0 = None;
        admit_up(rig, first - 1, [0; 3]);
    }
    pushed
        .world
        .resource_mut::<MovingChildren>()
        .integrator_mut()
        .wake(HULL);
    for now in first..first + 120 {
        opened.tick(now);
        pushed.tick(now);
        admit_up(&mut opened, now, [0; 3]);
        admit_up(&mut pushed, now, [0; 3]);
        assert_eq!(opened.stepped(), 1, "tick {now}: the law steps it");
        assert_eq!(
            opened.motion(HULL).motion_record(0),
            pushed.motion(HULL).motion_record(0),
            "tick {now}"
        );
    }
    let fell = berth.length() - opened.motion(HULL).metres().length();
    println!(
        "G-FINAL 7 (no ground): stepped by the law, fell {fell:.6} m in 120 ticks, bit for bit"
    );
}

/// ★ G-FINAL 8, THE HULL'S ORDER WITH NO GROUND FIRST (PH22; §3.26, written before the run). Hull 15 berthed 200 m over
/// its floor; its facts and a nought drive admitted every tick. (1) 60 ticks with no field and no ground: its record bit
/// for bit, not in the law. (2) The field told, no ground, 60 ticks: it falls, in the law from its first step that moves
/// it, bit for bit with a hull put in the law at the field's tick. (3) The ground comes, not final, 60 ticks; then final,
/// 60 ticks: it does not wait (a body in flight), bit for bit with that hull at every tick.
#[test]
fn g_final_8_a_hull_the_field_moves_before_its_ground_comes_is_in_the_law_and_does_not_wait() {
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let (mut opened, mut pushed) = (Rig::home(&[(HULL, berth)]), Rig::home(&[(HULL, berth)]));
    let first = 1_000_u64;
    for rig in [&mut opened, &mut pushed] {
        rig.world.resource_mut::<GroundSource>().0 = None;
        rig.world.resource_mut::<RealmField>().0 = None;
        rig.world.resource_mut::<FrameTurn>().0 = None;
        admit_up(rig, first - 1, [0; 3]);
    }
    let record = opened.motion(HULL).motion_record(0);
    for now in first..first + 60 {
        opened.tick(now);
        admit_up(&mut opened, now, [0; 3]);
        assert_eq!(
            opened.motion(HULL).motion_record(0),
            record,
            "(1) tick {now}"
        );
        assert!(
            !opened.book().in_law(HULL),
            "(1) tick {now}: not in the law"
        );
    }
    let f = first + 60;
    for now in first..f {
        pushed.tick(now);
        admit_up(&mut pushed, now, [0; 3]);
    }
    for rig in [&mut opened, &mut pushed] {
        rig.world.resource_mut::<RealmField>().0 = Some(home_field());
        rig.world.resource_mut::<FrameTurn>().0 = Some(home_turn());
    }
    pushed
        .world
        .resource_mut::<MovingChildren>()
        .integrator_mut()
        .wake(HULL);
    let g = f + 60;
    for now in f..g + 120 {
        if now == g {
            for rig in [&mut opened, &mut pushed] {
                let ground = Shared(Arc::clone(&rig.ball));
                rig.ball.hold_not_final(1);
                rig.world.resource_mut::<GroundSource>().0 = Some(Box::new(ground));
            }
        }
        if now == g + 60 {
            for rig in [&mut opened, &mut pushed] {
                rig.ball.make_final(1);
            }
        }
        opened.tick(now);
        pushed.tick(now);
        admit_up(&mut opened, now, [0; 3]);
        admit_up(&mut pushed, now, [0; 3]);
        assert!(opened.book().in_law(HULL), "tick {now}: in the law");
        assert_eq!(
            opened.motion(HULL).motion_record(0),
            pushed.motion(HULL).motion_record(0),
            "tick {now}"
        );
    }
    let fell = berth.length() - opened.motion(HULL).metres().length();
    println!(
        "G-FINAL 8: still for 60 ticks with no field; then in the law from its first moving step, fell {fell:.6} m in 180 \
         ticks, bit for bit"
    );
}

/// ★ G-FINAL 9, A WAITING HULL IS NOT A MOVER (PH22; §3.26, written before the run). While a child waits (G-FINAL 7's
/// order (a)), it is not among the realm's moving children, nor in the book's children or its iteration, and the book is
/// empty. At the tick the stand enters it, it is among them. ★ THE FIRST RUN FAILED its first clause for hull 15: a ship
/// is always among the moving children by the 2026-09-05 placement rule (`RealmRegions`: a ship's row is always the
/// overlay's, at rest too), which the cure does not change. So the first clause is checked on station 5 (a lawful driven
/// child, as the pad's test does), and the book's clauses on both.
#[test]
fn g_final_9_a_waiting_hull_is_not_a_mover() {
    const PAD: RealmId = RealmId::Station(5);
    let r_f = floor_along(DVec3::X);
    for child in [HULL, PAD] {
        let mut rig = Rig::home(&[(child, DVec3::X * (r_f + 200.0))]);
        rig.ball.hold_not_final(1);
        let movers = |rig: &Rig| {
            rig.world
                .resource::<RealmRegions>()
                .moving_children_of(PLANET, rig.book())
        };
        let first = 1_000_u64;
        admit_child(&mut rig, child, first - 1);
        for now in first..first + 120 {
            rig.tick(now);
            admit_child(&mut rig, child, now);
            if child == PAD {
                assert!(
                    !movers(&rig).contains(&child),
                    "{child:?}, tick {now}: not a mover"
                );
            }
            assert_eq!(
                rig.book().children().count(),
                0,
                "{child:?}, tick {now}: children"
            );
            assert_eq!(rig.book().written().count(), 0, "{child:?}, tick {now}");
            assert!(rig.book().is_empty(), "{child:?}, tick {now}: empty");
        }
        let k = first + 120;
        rig.ball.make_final(1);
        rig.tick(k);
        assert!(
            movers(&rig).contains(&child),
            "{child:?}, tick {k}: a mover"
        );
        assert_eq!(rig.book().children().collect::<Vec<_>>(), vec![child]);
        assert!(!rig.book().is_empty());
    }
}

/// ★ G-FINAL 10, THE GROUND THAT COMES (the track's decision after PH22; §3.26, written before the run). Hull 15 berthed
/// 200 m over its floor; its facts and a nought drive admitted every tick; the realm's ground comes and is not here. (1) 60
/// ticks with the told turn and no field (before the charter): its record bit for bit, not in the law, not among the
/// book's children or its iteration, the book empty, the law steps no body. (2) 60 ticks with the field (the body started,
/// its solve running): the same. (3) The ground armed (it no longer comes), not final, 60 ticks: the same. (4) The ground
/// final: at each of 120 more ticks its record equals, bit for bit, that of a hull with the same facts and drive whose
/// ground is final from its first statement, and that hull falls. (5) The control: with the ground not coming, phase 1
/// moves the hull by the turn alone, and it is in the law from its first moving step (the hole the decision closes).
#[test]
fn g_final_10_a_hull_waits_while_its_realms_ground_comes() {
    let r_f = floor_along(DVec3::X);
    let berth = DVec3::X * (r_f + 200.0);
    let first = 1_000_u64;
    // Before the charter the shard holds no field and no level (`start_body` states both), only the told turn (CORRECTED
    // after the first run: the first fixture kept the level, whose part at the equator adds half the centrifugal term).
    let before_the_charter = |rig: &mut Rig, coming: bool| {
        rig.world.resource_mut::<GroundSource>().0 = None;
        rig.world.resource_mut::<RealmField>().0 = None;
        rig.world.resource_mut::<RealmLevel>().0 = None;
        rig.world
            .resource_mut::<crate::stub::stand::GroundComing>()
            .0 = coming;
    };
    let mut rig = Rig::home(&[(HULL, berth)]);
    before_the_charter(&mut rig, true);
    let start = rig.berth(HULL);
    admit_up(&mut rig, first - 1, [0; 3]);
    let record = rig.motion(HULL).motion_record(0);
    let still = |rig: &Rig, phase: &str, now: u64| {
        assert_eq!(
            rig.motion(HULL).motion_record(0),
            record,
            "{phase}, tick {now}: its record"
        );
        assert!(
            !rig.book().in_law(HULL) & !rig.book().rests(HULL),
            "{phase}, tick {now}: not in the law"
        );
        assert_eq!(
            rig.book().children().count(),
            0,
            "{phase}, tick {now}: children"
        );
        assert_eq!(rig.book().written().count(), 0, "{phase}, tick {now}");
        assert!(rig.book().is_empty(), "{phase}, tick {now}: empty");
        assert_eq!(
            rig.stepped(),
            0,
            "{phase}, tick {now}: the law steps no body"
        );
        assert_eq!(rig.berth(HULL), start, "{phase}, tick {now}: its berth");
    };
    let (f, g, k) = (first + 60, first + 120, first + 180);
    for now in first..k {
        if now == f {
            rig.world.resource_mut::<RealmField>().0 = Some(home_field());
            rig.world.resource_mut::<RealmLevel>().0 = Some(HOME_LEVEL_M);
        }
        if now == g {
            let ground = Shared(Arc::clone(&rig.ball));
            rig.ball.hold_not_final(1);
            rig.world.resource_mut::<GroundSource>().0 = Some(Box::new(ground));
            rig.world
                .resource_mut::<crate::stub::stand::GroundComing>()
                .0 = false;
        }
        rig.tick(now);
        admit_up(&mut rig, now, [0; 3]);
        let phase = match now {
            n if n < f => "(1) the turn, no field",
            n if n < g => "(2) the field, no ground",
            _ => "(3) the ground, not final",
        };
        still(&rig, phase, now);
    }
    rig.ball.make_final(1);
    let mut reference = Rig::home(&[(HULL, berth)]);
    admit_up(&mut reference, k - 1, [0; 3]);
    for now in k..k + 120 {
        rig.tick(now);
        reference.tick(now);
        admit_up(&mut rig, now, [0; 3]);
        admit_up(&mut reference, now, [0; 3]);
        assert!(reference.book().moves(HULL), "(4) tick {now}: it falls");
        assert_eq!(
            rig.motion(HULL).motion_record(0),
            reference.motion(HULL).motion_record(0),
            "(4) tick {now}"
        );
    }
    let fell = start.length() - rig.motion(HULL).metres().length();
    // (5) The control: the same order with no ground coming.
    let mut open = Rig::home(&[(HULL, berth)]);
    before_the_charter(&mut open, false);
    admit_up(&mut open, first - 1, [0; 3]);
    let mut moved_at = None;
    for now in first..f {
        open.tick(now);
        admit_up(&mut open, now, [0; 3]);
        if moved_at.is_none() && open.motion(HULL).motion_record(0) != record {
            moved_at = Some(now);
        }
        assert_eq!(
            open.book().in_law(HULL),
            moved_at.is_some(),
            "(5) tick {now}: in the law from its first moving step"
        );
    }
    let moved_at = moved_at.expect("(5) the turn alone moves it");
    let rose = open.motion(HULL).metres().length() - start.length();
    println!(
        "G-FINAL 10: held its berth 180 ticks while its ground came, then fell {fell:.6} m in 120 ticks, bit for bit; the \
         control (no ground coming) moved at tick {moved_at} by the turn alone and rose {rose:.3e} m in 60 ticks"
    );
}

/// `child`'s facts and a nought drive admitted at `at` through the realm's own up-lanes (a hull through [`admit_up`]; the
/// station by its own coordinate).
fn admit_child(rig: &mut Rig, child: RealmId, at: u64) {
    if child == HULL {
        admit_up(rig, at, [0; 3]);
        return;
    }
    let coord = RealmCoord::from_path(RealmPath::from_levels(vec![
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Universe, 0),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Galaxy, 2),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::System, 7),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Planet, 9),
        vd_core::realm_path::RealmLevel::new(vd_core::realm_path::RealmKindTag::Station, 5),
    ]))
    .expect("a five-level path has a leaf");
    assert_eq!(coord.lowered(), child);
    let berth = {
        let regions = rig.world.resource::<RealmRegions>();
        let (stood, tier) = regions.stood_place(child);
        (regions.facing_of(child), stood, tier)
    };
    let nodes = BTreeMap::from([(child, HULL_NODE)]);
    let mut stats = crate::stub::StubStats::default();
    let mut driven = rig.world.resource_mut::<MovingChildren>();
    let book = driven.integrator_mut();
    crate::stub::drive::on_child_facts(
        vd_wire::intershard::ChildFacts {
            child: coord.clone(),
            child_fence: Fence(3),
            at: UniverseTick(at),
            mass_g: 50_000_000,
            cross_section_mm2: 12_000_000,
            drag_micro: 820_000,
            declared: vd_wire::intershard::DeclaredStates::default(),
        },
        HULL_NODE,
        PLANET,
        true,
        &nodes,
        berth,
        book,
        &mut stats,
    );
    crate::stub::drive::on_child_drive(
        vd_wire::intershard::ChildDrive {
            child: coord,
            child_fence: Fence(3),
            at: UniverseTick(at),
            push: [0; 3],
            turn: [0; 3],
        },
        HULL_NODE,
        PLANET,
        true,
        &nodes,
        berth,
        book,
        &mut stats,
    );
    assert_eq!(
        (stats.child_facts_received, stats.child_drive_received),
        (1, 1)
    );
}

/// ★ ONE LANE AT EACH TICK (S1.5): the window lane's two lanes are chosen by one set, the orbit's movers and the awake
/// children (`RealmRegions::moving_children_of`); both window systems read it after the tick's inbound. A station's pad
/// parked on its floor is in it while the law holds it awake, and leaves it at the tick it rests; then its static row
/// stands at its rest place.
#[test]
fn a_pad_at_rest_leaves_the_movers_and_its_static_row_stands_where_it_rests() {
    const PAD: RealmId = RealmId::Station(5);
    let r_f = floor_along(DVec3::X);
    let mut rig = Rig::home(&[(PAD, DVec3::X * (r_f - 1.0))]);
    let movers = |rig: &Rig| {
        rig.world
            .resource::<RealmRegions>()
            .moving_children_of(PLANET, rig.book())
    };
    rig.tick(1_000);
    assert!(movers(&rig).contains(&PAD), "awake: a mover");
    let rested = rig.rests_after_n_passing_steps(PAD, 1_001, 500);
    assert!(
        !movers(&rig).contains(&PAD),
        "at rest at tick {rested}: static"
    );
    let place = rig.motion(PAD).place();
    let rows = rig
        .world
        .resource::<RealmRegions>()
        .static_rows_of(PLANET)
        .expect("the planet's static rows")
        .clone();
    let row = rows
        .iter()
        .find(|(f, _)| *f == frame_for_realm(PAD, None).expect("a frame"))
        .expect("the pad's row");
    let tier = rig
        .world
        .resource::<RealmRegions>()
        .own_frame(PLANET)
        .tier();
    let off = vd_core::pose::LatticePos::at(row.1.origin_cell, row.1.origin).delta_m(place, tier);
    assert!(
        off.length() <= 1.0e-6,
        "the row stands at its rest place: {off:?}"
    );
}

/// ★ G-LANDED (F8-16c, rule B-13 (a); D-PHYS-1 (xxxxxxxxxxxxx); written before its run): hull 15 is berthed 300 m over its floor on
/// the home planet. It falls, lands and rests. A second later its engine pushes it up and to the side for three seconds; it flies on, lands,
/// slides and rests again. At each tick the gate asks the two lookups of the edges' scan about three places: where the realm wrote
/// the hull, its berth, and the place where it rested first. Required: at each tick the hull is found at a place exactly where it is not
/// farther from there than its ball (1 mm at the ball's edge is left out).
///
/// PREDICTED: PASSES. Where a child that moves is found nowhere it FAILS in both flights; where the place in which a ship stood last
/// answers too, it FAILS in the second one.
///
/// **Example.** A freighter falls into the spaceport's valley and lies there, and a player who walks into its hangar goes aboard. Its
/// pilot flies it some hundred metres on and lands again, and the next player goes aboard there, and nobody at the old place.
#[test]
fn g_landed_a_ship_is_found_where_its_realm_wrote_it_at_each_tick() {
    use crate::stub::movers::Movers;
    use vd_core::geometry::Asked;
    let up = DVec3::X;
    let mut rig = Rig::home(&[(HULL, up * (floor_along(up) + 300.0))]);
    let (own, tier) = (frame_of(PLANET), vd_core::pose::Tier::Fine);
    let is_found = |rig: &Rig, now: u64, place: LatticePos| {
        let regions = rig.world.resource::<RealmRegions>();
        let placements = rig.world.resource::<Placements>();
        let page = placements.0.head(PLANET).expect("this tick's page");
        let pose = StampedPose {
            pos: place,
            ..StampedPose::at_rest(own, DVec3::ZERO, UniverseTick(now))
        };
        let asked = Asked {
            now: (pose, page),
            before: None,
            lead_s: 0.0,
        };
        let (mut found, mut stats) = (Vec::new(), StubStats::default());
        let line = (place, place);
        let standing = regions.child_index();
        standing.candidates_segment(line.0, line.1, tier, &mut found);
        Movers::new(regions, rig.book()).beside(&asked, line, tier, &mut found, &mut stats);
        found.contains(&HULL)
    };
    let hull = |rig: &Rig| {
        let regions = rig.world.resource::<RealmRegions>();
        let reaches_m =
            crate::stub::regions::ball_m(regions.region_of(HULL).expect("the hull's row"));
        (regions.stood_place(HULL).0, reaches_m)
    };
    let (berth, ball_m) = hull(&rig);
    let mut places = vec![berth];
    let mut phases: Vec<(bool, u64)> = Vec::new();
    let mut wrong = Vec::new();
    let mut now = 1_000_u64;
    while phases.len() < 4 {
        rig.tick(now);
        let rests = rig.book().rests(HULL);
        if phases.last().map(|(rested, _)| *rested) != Some(rests) {
            phases.push((rests, now));
        }
        let here = rig.motion(HULL).place();
        for (which, place) in std::iter::once(here).chain(places.clone()).enumerate() {
            let off_m = here.delta_m(place, tier).length() - ball_m;
            let as_it_must = is_found(&rig, now, place) == (off_m < 0.0);
            if !as_it_must & (off_m.abs() > 1.0e-3) {
                wrong.push((now, which, off_m));
            }
        }
        let since = phases.last().map_or(0, |(_, from)| now - from);
        if (phases.len() == 2) & (since == 0) {
            places.push(here);
        }
        // Up and to the side, from 50 ticks behind the first rest on, for 150 ticks.
        let begins = phases.get(1).map_or(u64::MAX, |(_, from)| from + 50);
        if (begins..begins.saturating_add(150)).contains(&now) {
            let mut driven = rig.world.resource_mut::<MovingChildren>();
            let book = driven.integrator_mut();
            let held = book.held_mut(HULL).expect("held");
            held.drive = ([20_000_000, 0, 22_000_000], [0; 3]);
            held.drive_at = (vd_core::fence::Fence(1), UniverseTick(now));
            book.wake(HULL);
        }
        now += 1;
        assert!(now < 8_000, "the story ends: {phases:?}");
    }
    let last = rig.motion(HULL).place();
    let apart_m: Vec<f64> = places
        .iter()
        .map(|place| last.delta_m(*place, tier).length())
        .collect();
    eprintln!(
        "G-LANDED READING: (at rest, from tick) {phases:?}; the ball {ball_m:.1} m; the last place is {apart_m:.1?} m from the two older ones"
    );
    assert!(
        apart_m.iter().all(|m| *m > 2.0 * ball_m),
        "the fixture: the hull lies far from its berth and from its first rest place: {apart_m:?}"
    );
    assert!(
        wrong.is_empty(),
        "{} wrong answers, the first: (tick, which place, metres past the ball) {:?}",
        wrong.len(),
        wrong.first()
    );
}

/// The hulls of G-SCALE: `n` of them, each berthed 5 m over its own floor at a direction spread over the planet.
fn many_hulls(n: usize, over_m: f64) -> Vec<(RealmId, DVec3)> {
    spread(n)
        .into_iter()
        .enumerate()
        .map(|(i, up)| {
            (
                RealmId::Ship(EntityId(1_000 + i as u128)),
                up * (floor_along(up) + over_m),
            )
        })
        .collect()
}

/// Every hull rests: ticks from `from` until the book moves no child; the tick after the last one rested.
fn settle_all(rig: &mut Rig, from: u64, limit: u64) -> u64 {
    for now in from..from + limit {
        rig.tick(now);
        if rig.book().is_empty() {
            return now + 1;
        }
    }
    panic!("not every hull rested")
}

/// ★ A PUSH ADMITTED AT `at` (S1.5): what the drive's admission writes into the book (`drive::on_child_drive`): the push,
/// its fence and instant, and the wake.
fn admit_push(rig: &mut Rig, child: RealmId, at: u64) {
    let mut driven = rig.world.resource_mut::<MovingChildren>();
    let book = driven.integrator_mut();
    let held = book.held_mut(child).expect("held");
    held.drive = ([0, 1_000_000, 0], [0; 3]);
    held.drive_at = (vd_core::fence::Fence(1), UniverseTick(at));
    book.wake(child);
}

/// ★ G-SCALE, THE STRUCTURAL PART (S1.5; the plan §3.23, exact). 600 and 2 400 hulls, each berthed over its own floor on
/// the test ground. After they rest, the law steps **0** bodies at every tick for 100 ticks. With k of them woken by a
/// push, it steps **k**.
#[test]
fn g_scale_hulls_at_rest_cost_the_law_nothing_and_a_push_costs_one_body() {
    for n in [600_usize, 2_400] {
        let hulls = many_hulls(n, 5.0);
        let mut rig = Rig::home(&hulls);
        let quiet = settle_all(&mut rig, 1_000, 1_000);
        for now in quiet..quiet + 100 {
            rig.tick(now);
            assert_eq!(rig.stepped(), 0, "{n} hulls at tick {now}");
        }
        // The pushes are admitted at tick k, in the inbound after that tick's pass; the law steps them from k + 1.
        let at = quiet + 100;
        rig.tick(at);
        assert_eq!(rig.stepped(), 0);
        let woken: Vec<RealmId> = hulls
            .iter()
            .step_by(n / 7)
            .take(7)
            .map(|&(h, _)| h)
            .collect();
        for &hull in &woken {
            admit_push(&mut rig, hull, at);
        }
        rig.tick(at + 1);
        println!(
            "G-SCALE: {n} hulls rested by tick {quiet}; {} woken, the law stepped {}",
            woken.len(),
            rig.stepped()
        );
        assert_eq!(rig.stepped(), woken.len() as u64, "{n} hulls");
    }
}

/// The median of a run's tick times, µs.
fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(f64::total_cmp);
    times[times.len() / 2]
}

/// One timed run: 1 000 ticks of the stand and `pass` (the law's pass alone, or the whole writer), each tick's time.
// A hand-run measurement of WALL time, which is the thing it measures; the sim's own clock is what this lint protects,
// and no sim logic reads the wall here.
#[allow(clippy::disallowed_methods)]
fn timed(rig: &mut Rig, from: u64, whole_writer: bool) -> f64 {
    let mut times = Vec::with_capacity(1_000);
    for now in from..from + 1_000 {
        rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(now);
        let start = std::time::Instant::now();
        rig.stand.run(&mut rig.world);
        if whole_writer {
            rig.writer.run(&mut rig.world);
        } else {
            rig.pass.run(&mut rig.world);
        }
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
    }
    median_us(times)
}

/// ★ G-SCALE, THE TIMING PART (S1.5; the plan §3.23: a reading for the owner, a release build on this Mac). THE TIMED
/// SCOPE: the stand's system and the law's pass with its rest handling, never the books. Five runs of 1 000 ticks with no
/// hull give the noise (the spread of their medians), stated first; then 600 and 2 400 hulls at rest; then 600 hulls in
/// orbit, with their growth. The whole writer's time beside each, a second reading.
/// `cargo test --release -p vd-sim --lib g_scale_timing -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
fn g_scale_timing_the_law_and_the_stand_cost_nothing_for_hulls_at_rest() {
    let mut empty: Vec<f64> = Vec::new();
    let mut empty_writer: Vec<f64> = Vec::new();
    for _ in 0..5 {
        let mut rig = Rig::home(&[]);
        rig.tick(999);
        empty.push(timed(&mut rig, 1_000, false));
        empty_writer.push(timed(&mut rig, 2_000, true));
    }
    let lo = empty.iter().copied().fold(f64::INFINITY, f64::min);
    let hi = empty.iter().copied().fold(0.0_f64, f64::max);
    let (noise, base) = (hi - lo, median_us(empty.clone()));
    println!("G-SCALE timing: no hull, the five medians {empty:.3?} µs; the noise {noise:.3} µs");
    println!("G-SCALE timing: no hull, the whole writer's medians {empty_writer:.3?} µs");
    for n in [600_usize, 2_400] {
        let mut rig = Rig::home(&many_hulls(n, 5.0));
        let quiet = settle_all(&mut rig, 1_000, 1_000);
        let pass = timed(&mut rig, quiet, false);
        let whole = timed(&mut rig, quiet + 1_000, true);
        println!(
            "G-SCALE timing: {n} hulls at rest, the stand and the law {pass:.3} µs ({:+.3} µs over no hull; within \
             the noise: {}), the whole writer {whole:.3} µs",
            pass - base,
            (pass - base).abs() <= noise
        );
    }
    // 600 hulls 400 km up, each on a circular orbit (prograde, in the turning frame): the law steps every one.
    let gm = home_gm();
    let orbit: Vec<(RealmId, DVec3)> = spread(600)
        .into_iter()
        .enumerate()
        .map(|(i, up)| {
            (
                RealmId::Ship(EntityId(5_000 + i as u128)),
                up * (HOME_LEVEL_M + 4.0e5),
            )
        })
        .collect();
    let mut rig = Rig::home(&orbit);
    rig.tick(999);
    {
        let mut driven = rig.world.resource_mut::<MovingChildren>();
        let book = driven.integrator_mut();
        for &(hull, at) in &orbit {
            // The inertial circular speed less the frame's own speed there (Ω × r points east).
            let east = DVec3::Z.cross(at).normalize();
            let speed = (gm / at.length()).sqrt() - home_turn().z * DVec3::Z.cross(at).length();
            let held = book.held_mut(hull).expect("entered");
            held.state = held.state.with_velocity(east * speed);
        }
    }
    let pass = timed(&mut rig, 1_000, false);
    println!(
        "G-SCALE timing: 600 hulls in orbit, the stand and the law {pass:.3} µs ({:.4} µs a hull over no hull); \
         the law stepped {}",
        (pass - base) / 600.0,
        rig.stepped()
    );
}

/// ★ THE COST OF THE PAGES BEHIND A HANG (F8-16b; the step 1 plan's §3.124 part A2, rules 2 and 3; a reading in a release
/// build). The writer states a page of every child for each tick that passed, one window of them at most. Hulls in orbit,
/// each one stepped by the law, or hulls that hang on nothing and fall alike: the time of one ordinary tick, and of the one
/// tick behind a hang of 20 ticks, of one window, and of five windows (there the children lived none of them).
///
/// PREDICTED: a hang of `k` ticks costs at most `k` ordinary ticks, and one that is longer than the window no more than the
/// window's.
///
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_the_pages -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
#[allow(clippy::disallowed_methods)]
fn reading_the_cost_of_the_pages_behind_a_hang() {
    for n in [600_usize, 2_400] {
        let mut rig = Rig::home(&many_hulls(n, 4.0e5));
        rig.world
            .resource_mut::<StubConfig>()
            .handoff_hold_ttl_ticks = 76;
        let window = u64::from(crate::stub::placement_window_ticks(
            rig.world.resource::<StubConfig>(),
        ));
        rig.tick(999);
        let one = timed(&mut rig, 1_000, true);
        println!(
            "G-PAGES: {n} hulls that fall, one tick of the writer {one:.1} µs, the window {window} ticks"
        );
        let mut now = 1_999;
        for by in [20, window, 5 * window] {
            let mut times = Vec::new();
            for _ in 0..15 {
                for by in [by, 1] {
                    now += by;
                    let mut clock = rig.world.resource_mut::<ClockSample>();
                    (clock.universe_tick, clock.elapsed) = (UniverseTick(now), by);
                    let start = std::time::Instant::now();
                    rig.stand.run(&mut rig.world);
                    rig.writer.run(&mut rig.world);
                    times.extend((by > 1).then(|| start.elapsed().as_secs_f64() * 1.0e6));
                }
            }
            let hang = median_us(times);
            println!(
                "G-PAGES: {n} hulls, the tick behind a hang of {by} ticks {hang:.1} µs: {:.1} ordinary ticks",
                hang / one
            );
        }
    }
}

/// ★ How many of the `trodden` places stand farther than a metre from every place that a body treads in a step: where
/// it is before the step and after it, and where its velocity takes it in one second (F8-15d, rule W's lead).
pub(super) fn trodden_elsewhere(
    trodden: &[DVec3],
    was: &crate::stub::authored::AuthoredMotion,
    is: &crate::stub::authored::AuthoredMotion,
) -> usize {
    let ahead = was.metres() + was.vel_mps() * crate::stub::stand::TREAD_LEAD_S;
    let own = [was.metres(), is.metres(), ahead];
    let far = |place: &&DVec3| own.iter().all(|at| place.distance(*at) > 1.0);
    trodden.iter().filter(far).count()
}

/// ★ G-TREAD-SAYS, a hull (F8-15d; written before its run): the law's step of a falling hull says where it reads its
/// floor, at each step within a metre of the hull's centre, or of the place where the hull is one second later; a hull
/// at rest says nothing.
#[test]
fn g_tread_says_a_falling_hull_names_the_ground_under_it_and_one_at_rest_does_not() {
    let mut rig = Rig::home(&[(HULL, DVec3::X * (floor_along(DVec3::X) + 5.0))]);
    rig.ball.watch();
    rig.tick(101);
    let mut was = rig.motion(HULL);
    assert!(!rig.ball.take_trodden().is_empty(), "its first step");
    let mut now = 101;
    while !rig.book().rests(HULL) {
        now += 1;
        rig.tick(now);
        let is = rig.motion(HULL);
        let trodden = rig.ball.take_trodden();
        assert!(!trodden.is_empty(), "tick {now}");
        assert_eq!(trodden_elsewhere(&trodden, &was, &is), 0, "tick {now}");
        was = is;
    }
    rig.tick(now + 1);
    assert_eq!(rig.ball.take_trodden(), Vec::new(), "at rest");
}

/// ★ THE CURE OF S1.6's DOWNHILL DEFECT, PART D: THE HULLS ON A SLOPE (the step 1 plan's §3.25 item 5; every tolerance
/// written before the build). A straight ramp through the equator's `+X`: it falls `grade` metres a metre along the
/// realm's `+Y`, so the turn's terms push nothing across a slide along it.
struct Ramp {
    grade: f64,
}

impl Ground for Ramp {
    fn grip(&self, _: DVec3) -> f64 {
        BYERLEE_FRICTION_LOW_STRESS
    }
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        Some(HOME_LEVEL_M - self.grade * dir.y * HOME_LEVEL_M)
    }
    fn patches(&self, _: DVec3) -> Vec<Patch> {
        vec![Patch { id: 0, word: 1 }]
    }
    fn changed(&self) -> Vec<Patch> {
        Vec::new()
    }
    fn keep(&self, _: &[u64], _: &[u64]) {}
}

/// Hull 15 standing up along the equator's radial: its `+Y` the radial `+X`, its length along the ramp's contour.
fn upright() -> DQuat {
    vd_core::kinematics::frame_from_up(DVec3::X)
}

/// Hull 15's floor on `ramp` as the realm reads it for a parked child (`placement::place_of`).
fn hull_floor(ramp: &Ramp) -> BodyFloor<'_> {
    BodyFloor {
        ground: ramp,
        shape: vd_core::geometry::Boundary::Aabb { half: HULL_HALF },
        facing: Some(upright()),
        clearance_m: STAND_CLEARANCE_M,
        friction: true,
        comes: std::cell::Cell::default(),
    }
}

/// The home planet's realm with hull 15 upright on a ramp of `grade`, its centre `over_m` over its floor at the equator.
fn on_ramp(grade: f64, over_m: f64) -> Rig {
    let ramp = Ramp { grade };
    let floor = hull_floor(&ramp)
        .floor_at(DVec3::X * HOME_LEVEL_M)
        .expect("held")
        .floor_m;
    Rig::home_on(
        &[(HULL, DVec3::X * (floor + over_m), upright())],
        Box::new(Ramp { grade }),
        Arc::new(Ball::default()),
    )
}

/// ★ G-REST-SLOPE (§3.25 item 5, written before the build; the build's reading of the gates). Hull 15 let go 1 cm over a
/// 50 % ramp rests as on the flat: at the end of its N-th passing step in a row (N = 50), on its floor within the slop.
/// On a 100 % ramp it never rests in 300 ticks, and it slides at `g·(sin θ − μ·cos θ)` from the field at its place
/// (1.049 m/s²), within 0.1 %.
#[test]
fn g_rest_slope_a_hull_rests_on_a_slope_it_can_hold_and_slides_on_one_it_cannot() {
    let first = 1_000_u64;
    for grade in [0.5_f64, 1.0] {
        let ramp = Ramp { grade };
        let floor = hull_floor(&ramp);
        let floor_m = |p: DVec3| floor.floor_at(p).expect("held").floor_m;
        let mut rig = on_ramp(grade, 0.01);
        let mut landed = None;
        for now in first..first + 100 {
            rig.tick(now);
            let at = rig.motion(HULL).metres();
            if at.length() <= floor_m(at) + CONTACT_SLOP_M {
                landed = Some(now);
                break;
            }
        }
        let landed = landed.expect("the hull lands");
        if grade < 1.0 {
            let rested = rig.rests_after_n_passing_steps(HULL, landed + 1, 500);
            let at = rig.motion(HULL).metres();
            let off_floor = at.length() - floor_m(at);
            let slid = (at - DVec3::X * at.length()).length();
            println!(
                "G-REST-SLOPE READING: 50 %: landed at tick {landed}, rested at tick {rested} ({} ticks later), \
                 {off_floor:+.3e} m off its floor, slid {slid:.4} m across the radial of its berth",
                rested - landed
            );
            assert!(
                off_floor.abs() <= CONTACT_SLOP_M,
                "{off_floor} m off its floor"
            );
            continue;
        }
        let mut speeds = Vec::new();
        for now in landed + 1..=landed + 300 {
            rig.tick(now);
            assert!(!rig.book().rests(HULL), "tick {now}: it never rests");
            speeds.push((now, rig.motion(HULL)));
        }
        let (a, b) = (&speeds[49].1, &speeds[99].1);
        let rate = (b.vel_mps().length() - a.vel_mps().length()) / (50.0 * GAME_DT);
        let (mid, vel) = (speeds[74].1.metres(), speeds[74].1.vel_mps());
        let n = vd_core::law::contact_at(&floor, mid).expect("held").up;
        let other =
            home_ambient().pull_at(mid) + vd_core::law::turning_terms(home_turn(), mid, vel);
        let due =
            (other - n * other.dot(n)).length() - BYERLEE_FRICTION_LOW_STRESS * (-other.dot(n));
        println!(
            "G-REST-SLOPE READING: 100 %: landed at tick {landed}; slides at {rate:.6} m/s², the law {due:.6} m/s² \
             ({:+.4} %)",
            (rate / due - 1.0) * 100.0
        );
        assert!(
            (rate / due - 1.0).abs() <= 1.0e-3,
            "the slide {rate} m/s², the law {due} m/s²"
        );
    }
}

/// ★ G-SLOPE 7, THE LIFT-OFF, THE HULL (§3.25 item 5, written before the build; the build's reading of the gates). Hull 15
/// on its floor on a 50 % ramp; from tick k its engines push it up along its own `+Y` at its realm's pull plus 0.1 m/s².
/// Its height over its floor is over nought after its first pushed step and grows at every step for 500 steps (nothing
/// presses it, so the follow rule never puts it back); it passes the slop at its 7th step (the semi-implicit step lifts it
/// `a·dt²·k(k+1)/2`: 0.84 mm at step 6, 1.12 mm at step 7).
#[test]
fn g_slope_7_a_hull_whose_engines_lift_it_leaves_its_floor_and_is_never_put_back() {
    let ramp = Ramp { grade: 0.5 };
    let floor = hull_floor(&ramp);
    let floor_m = |p: DVec3| floor.floor_at(p).expect("held").floor_m;
    let mut rig = on_ramp(0.5, 0.0);
    let k = 1_000_u64;
    rig.tick(k - 1);
    let at = rig.motion(HULL).metres();
    let lift = -(home_ambient().pull_at(at)
        + vd_core::law::turning_terms(home_turn(), at, DVec3::ZERO))
    .dot(DVec3::X)
        + 0.1;
    let units = (lift * vd_wire::intershard::DRIVE_UNITS_PER_MPS2).round() as i64;
    let (mut last, mut past_slop) = (0.0_f64, None);
    for now in k..k + 500 {
        {
            let mut driven = rig.world.resource_mut::<MovingChildren>();
            let book = driven.integrator_mut();
            let held = book.held_mut(HULL).expect("held");
            held.drive = ([0, units, 0], [0; 3]);
            held.drive_at = (vd_core::fence::Fence(1), UniverseTick(now));
            book.wake(HULL);
        }
        rig.tick(now);
        let at = rig.motion(HULL).metres();
        let over = at.length() - floor_m(at);
        assert!(
            over > last,
            "tick {now}: {over} m over its floor, {last} m the step before"
        );
        if over > CONTACT_SLOP_M && past_slop.is_none() {
            past_slop = Some(now - k + 1);
        }
        last = over;
    }
    println!(
        "G-SLOPE 7 READING: the hull passed the slop at its pushed step {past_slop:?}; {last:.4} m over its floor after \
         500 steps"
    );
    assert_eq!(past_slop, Some(7), "past the slop at its 7th pushed step");
}

/// ★ THE COST OF SEVEN PUSHED HULLS ON THEIR FLOOR, A READING (the cure of S1.6's downhill defect; the step 1 plan's §3.25
/// item 5; NOT A GATE; a release build on this Mac): 600 hulls at rest on the test ground, seven of them pushed each tick
/// (1 m/s² along their own `+Y`, held by their friction); the stand and the law's pass, the median of 1 000 ticks.
/// `cargo test --release -p vd-sim --lib reading_the_cost_of_seven_pushed_hulls -- --ignored --nocapture`
#[test]
#[ignore = "a timing reading: run in a release build on the owner's word"]
// The reading times its own run: the wall clock is the reading, never the law's input.
#[allow(clippy::disallowed_methods)]
fn reading_the_cost_of_seven_pushed_hulls_on_their_floor() {
    let hulls = many_hulls(600, 5.0);
    let mut rig = Rig::home(&hulls);
    let quiet = settle_all(&mut rig, 1_000, 1_000);
    let mut times = Vec::new();
    for now in quiet..quiet + 1_000 {
        for &(hull, _) in hulls.iter().take(7) {
            admit_push(&mut rig, hull, now);
        }
        rig.world.resource_mut::<ClockSample>().universe_tick = UniverseTick(now);
        let start = std::time::Instant::now();
        rig.stand.run(&mut rig.world);
        rig.pass.run(&mut rig.world);
        times.push(start.elapsed().as_secs_f64() * 1.0e6);
        assert_eq!(
            rig.stepped(),
            7,
            "tick {now}: the law steps the seven pushed hulls"
        );
    }
    println!(
        "HULL COST READING: 600 hulls at rest, seven pushed on their floor: the stand and the law {:.3} µs a tick",
        median_us(times)
    );
}
