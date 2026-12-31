//! ★ G-PARKED-REST (F8-17a, rule (i); rulings PH55 and PH83; the step 1 plan's §3.127; D-PHYS-1 (hhhhhhhhhhh); each gate and its
//! prediction were written before its run): A PARKED SHIP AT REST HOLDS NO GROUND.
//!
//! WHY. A crate at rest knows the word of its ground, and the realm lets the tile go. A parked ship kept its tile of 1.4 MB for as long as
//! it was parked: a thousand ships at a thousand places of the home planet held some 2 GB.
//!
//! THE RIG. The home planet's realm through the shard's own schedule (`loose::LooseRig`), with one hull that falls 50 m onto the middle of
//! the ball's patch 2, and nobody else there. The ball holds its ground as the game's provider does (`rest::Ball::lives`): a patch that
//! nobody trod on for [`HOLDS`] ticks, and that the realm does not keep, leaves the memory, and it is back [`NEEDS`] ticks after somebody
//! treads there or the realm begins to keep it. Where it is out a coarser ground answers, 300 m over it.

use super::ground_waits::{FALL, one, three};
use super::loose::{GRANT_TICK, LooseRig, debris, parked_hull};
use super::rest::{Ball, HOME_LEVEL_M};
use super::*;
use crate::stub::authored::{AuthoredMotion, MovingChildren};
use crate::stub::stand::Ground;

/// How long the ball holds a patch that nobody trod on, ticks.
const HOLDS: u64 = 50;
/// In how many ticks its store has a patch back.
const NEEDS: u64 = 3;
/// The patch under the ship.
const PATCH: u64 = 2;

/// The realm with its ship.
struct Yard {
    rig: LooseRig,
    now: u64,
    /// Whether somebody is in the ship.
    is_crewed: bool,
}

impl Yard {
    /// The ship begins its fall; beside it a crate where the gate wants one.
    fn falls(kind: NodeKind, has_crate: bool) -> Yard {
        let mut rig = three(kind, FALL);
        let world = &mut rig.rig.world;
        world.resource_mut::<Dots>().0.remove(&SESSION);
        if !has_crate {
            world.resource_mut::<OwnedTransients>().0.remove(&debris(1));
        }
        rig.ball.lives(HOLDS, NEEDS);
        Yard {
            rig,
            now: GRANT_TICK,
            is_crewed: false,
        }
    }

    /// The ship, and the crate, at rest.
    fn at_rest(kind: NodeKind, has_crate: bool) -> Yard {
        let mut yard = Yard::falls(kind, has_crate);
        yard.until(|yard| yard.rests() & (yard.rig.counts().0 == 0));
        yard
    }

    fn ticks(&mut self, n: u64) {
        for _ in 0..n {
            self.now += 1;
            if self.is_crewed {
                inject_bit(&mut self.rig.rig, parked_hull(0));
            }
            one(&mut self.rig, self.now);
        }
    }

    /// The ticks until `is` holds.
    fn until(&mut self, is: impl Fn(&Yard) -> bool) -> u64 {
        let found = (1..2_000).find(|_| {
            self.ticks(1);
            is(self)
        });
        found.expect("it comes")
    }

    fn book(&self) -> &MovingChildren {
        self.rig.rig.world.resource::<MovingChildren>()
    }

    fn rests(&self) -> bool {
        self.book().rests(parked_hull(0))
    }

    fn ship(&self) -> AuthoredMotion {
        self.book().motion_of(parked_hull(0)).expect("the ship")
    }

    /// The patches that the realm keeps.
    fn kept(&self) -> Vec<u64> {
        self.rig.ball.kept()
    }

    /// Whether the ground under the ship is in the memory.
    fn is_held(&self) -> bool {
        self.rig.ball.word(PATCH) != 0
    }

    /// Somebody flies over the ship.
    fn somebody_treads(&self) {
        let ground = super::rest::Shared(std::sync::Arc::clone(&self.rig.ball));
        ground.tread(DVec3::Y * (HOME_LEVEL_M + 500.0), 0.0);
    }

    /// The pilot pushes the stick: the ship is awake, and flies up at 3 m/s.
    fn push(&mut self) {
        let mut driven = self.rig.rig.world.resource_mut::<MovingChildren>();
        let book = driven.integrator_mut();
        assert!(book.wake(parked_hull(0)));
        let ship = book.0.get_mut(&parked_hull(0)).expect("the ship");
        let up = ship.state.metres().normalize();
        ship.state = ship.state.with_velocity(up * 3.0);
    }

    /// How far the ship stands from the planet's centre, metres.
    fn radius_m(&self) -> f64 {
        self.ship().metres().length()
    }
}

/// ★ G-PARKED-REST 1, on two shard kinds. The ship is at rest.
/// 1. The realm keeps nothing for it. Its ground leaves the memory [`HOLDS`] ticks later, and the ship rests on.
/// 2. Somebody flies over it, and the same ground comes back: nothing is kept, and nothing moves.
/// 3. The tile is made again while nobody holds it, and it is the very same ground: nothing is kept.
/// 4. It is made again at the same height with another word: the ship keeps its patch for the three ticks in which it comes, rests on, bit for
///    bit, and lets it go.
/// 5. It is made again 0.4 m lower while nobody holds it: the ship is carried from the fourth tick on, comes to rest 0.4 m lower, and lets
///    it go.
///
/// PREDICTED before its run: PASSES; and with the older rule (a control: what is at rest keeps its ground) RED at item 1.
#[test]
fn g_parked_rest_a_ship_at_rest_keeps_no_ground_and_knows_its_word() {
    let ends = [system_kind(), planet_kind()].map(|kind| {
        let mut yard = Yard::at_rest(kind, false);
        let stood = yard.ship();
        assert!(yard.is_held());
        yard.ticks(HOLDS + 1);
        assert_eq!((yard.kept(), yard.is_held()), (vec![], false), "{kind:?}");
        assert_eq!((yard.ship(), yard.rests()), (stood, true), "{kind:?}");
        yard.somebody_treads();
        for _ in 0..HOLDS {
            yard.ticks(1);
            assert_eq!((yard.kept(), yard.rests()), (vec![], true));
            assert_eq!(yard.ship(), stood);
        }
        assert!(yard.is_held(), "somebody flew over");
        yard.ticks(HOLDS);
        assert!(!yard.is_held());
        yard.rig.ball.says_again(PATCH);
        yard.ticks(NEEDS + 2);
        assert_eq!((yard.kept(), yard.is_held()), (vec![], false), "{kind:?}");
        yard.rig.ball.made_again(PATCH);
        let kept: Vec<usize> = (0..6)
            .map(|_| {
                yard.ticks(1);
                assert_eq!((yard.ship(), yard.rests()), (stood, true), "{kind:?}");
                yard.kept().len()
            })
            .collect();
        assert_eq!(kept, [1, 1, 1, 0, 0, 0], "{kind:?}");
        yard.ticks(2 * HOLDS);
        assert!(!yard.is_held());
        let before_m = yard.radius_m();
        yard.rig.ball.drop_patch(PATCH, 0.4);
        assert_eq!(yard.until(|yard| !yard.rests()), NEEDS + 1);
        assert_eq!(yard.kept(), [PATCH], "its ground carries it");
        yard.until(Yard::rests);
        assert_eq!(yard.kept(), []);
        let lower_m = before_m - yard.radius_m();
        assert!((lower_m - 0.4).abs() < 1.0e-3, "{kind:?}: {lower_m} m");
        yard.ticks(HOLDS + 1);
        assert_eq!((yard.kept(), yard.is_held()), (vec![], false));
        yard.ship()
    });
    assert_eq!(ends[0], ends[1], "G-IDENTICAL");
}

/// ★ G-PARKED-REST 2, on two shard kinds: A SHIP ON A COARSER GROUND WAITS FOR THE FINER ONE. While the ship falls its ground turns out not to
/// be the final one (the finer tile must be made). It comes down on it and rests. Then the realm keeps the patch, for as long as it takes. When the
/// final ground is here, at the same height, the ship rests on and lets it go. And where the finer tile can never be made, the coarser ground is the
/// final one: the news has the very word that the ship knows, and it hears it all the same.
///
/// PREDICTED before its run: PASSES.
#[test]
fn g_parked_rest_a_ship_on_a_coarser_ground_waits_for_the_finer_one() {
    let ways: [fn(&Ball, u64); 2] = [Ball::make_final, Ball::never_gets_finer];
    let cases = ways.into_iter();
    for (kind, becomes_final) in cases.flat_map(|way| [(system_kind(), way), (planet_kind(), way)])
    {
        let mut yard = Yard::falls(kind, false);
        yard.ticks(5);
        assert!(yard.book().law_steps(parked_hull(0)) & yard.kept().is_empty());
        yard.rig.ball.hold_not_final(PATCH);
        yard.until(Yard::rests);
        let stood = yard.ship();
        yard.ticks(4 * HOLDS);
        assert_eq!((yard.kept(), yard.is_held()), (vec![PATCH], true));
        becomes_final(&yard.rig.ball, PATCH);
        yard.ticks(1);
        assert_eq!((yard.kept(), yard.rests()), (vec![], true), "{kind:?}");
        assert_eq!(yard.ship(), stood);
    }
}

/// ★ G-PARKED-REST 3, on two shard kinds: WHO SITS IN A PARKED SHIP TAKES OFF IN THE TICK OF THE PUSH. Two ships are at rest, and a pilot
/// sits in one of them.
/// 1. The one with the pilot says once a beat (25 ticks at 50 Hz) where it stands, and nothing else does; so its ground stays in the
///    memory. The other one's leaves.
/// 2. Both are pushed. The one with the pilot moves in that tick. The other one waits [`NEEDS`] ticks for its ground, bit for bit where it
///    stood; then it is where the first one is, and stays so to its next rest. In its flight nobody says any more that something stands where it
///    stood.
///
/// PREDICTED before its run: PASSES; and with a control (nobody says where the ship with the pilot stands) RED at item 1.
#[test]
fn g_parked_rest_who_sits_in_a_parked_ship_takes_off_at_once() {
    let ends = [system_kind(), planet_kind()].map(|kind| {
        let mut yards = [true, false].map(|is_crewed| {
            let mut yard = Yard::at_rest(kind, false);
            yard.is_crewed = is_crewed;
            yard.rig.ball.watch();
            yard.ticks(200);
            yard
        });
        let stood = yards[0].ship();
        let trodden = yards.each_ref().map(|yard| yard.rig.ball.take_trodden());
        assert_eq!(trodden, [vec![stood.metres(); 8], vec![]], "{kind:?}");
        let state = |yard: &Yard| (yard.is_held(), yard.ship(), yard.kept().len());
        assert_eq!(
            yards.each_ref().map(state),
            [(true, stood, 0), (false, stood, 0)]
        );
        yards.iter_mut().for_each(Yard::push);
        let pushed = yards[1].ship();
        for n in 1..=300 {
            yards.iter_mut().for_each(|yard| yard.ticks(1));
            let [crewed, empty] = yards.each_ref().map(Yard::ship);
            assert_ne!(
                crewed.place(),
                stood.place(),
                "{kind:?}, tick {n}: it flies"
            );
            let expected = if n <= NEEDS { pushed } else { crewed };
            assert_eq!(empty, expected, "{kind:?}, tick {n}");
            if yards[0].rests() {
                break;
            }
            let trodden = yards[0].rig.ball.take_trodden();
            let is_there = trodden.contains(&stood.metres());
            assert_eq!(is_there, n == 1, "{kind:?}, tick {n}: it takes off there");
        }
        assert_eq!(yards.each_ref().map(Yard::rests), [true, true]);
        yards[0].ship()
    });
    assert_eq!(ends[0], ends[1], "G-IDENTICAL");
}

/// ★ G-PARKED-REST 4, on two shard kinds: A TILE THAT THE REALM TAKES BACK. A lake drains lower, so the records that read its older level go. A
/// ship and a crate rest on such a tile, and nobody is near.
/// 1. The ship asks for its ground again: its patch is kept, so the tile is made again. It rests on meanwhile.
/// 2. The crate hears nothing: it would be stepped on the coarser ground, 300 m up.
/// 3. The tile is made again at the same height: the ship rests on, bit for bit, and lets it go. The crate wakes, and comes to rest again
///    where it was, to the contact's slop.
///
/// PREDICTED before its run: PASSES; and with a control (the crate hears it) RED at item 2.
#[test]
fn g_parked_rest_a_tile_that_the_realm_takes_back_is_asked_for_again() {
    for kind in [system_kind(), planet_kind()] {
        let mut yard = Yard::at_rest(kind, true);
        yard.ticks(HOLDS + 1);
        assert!(!yard.is_held());
        let stood = crate_and_ship(&yard);
        yard.rig.ball.takes_back(PATCH);
        for _ in 0..HOLDS {
            yard.ticks(1);
            assert_eq!((yard.kept(), yard.is_held()), (vec![PATCH], false));
            assert_eq!(yard.rig.counts(), (0, 1), "the crate rests");
            assert_eq!(crate_and_ship(&yard), stood);
        }
        yard.rig.ball.is_made(PATCH, NEEDS);
        assert_eq!(yard.until(|yard| yard.kept().is_empty()), NEEDS + 1);
        assert_eq!((yard.ship(), yard.rests()), (stood.1, true));
        yard.until(|yard| yard.rig.counts() == (0, 1));
        let (crate_, ship) = crate_and_ship(&yard);
        let off_m = crate_.pos.delta_m(stood.0.pos, vd_core::pose::Tier::Fine);
        let slop_m = vd_core::law::CONTACT_SLOP_M;
        assert!(off_m.length() < slop_m, "{kind:?}: {off_m}");
        assert_eq!(ship, stood.1);
    }
}

/// The records of the crate and of the ship.
fn crate_and_ship(yard: &Yard) -> (StampedPose, AuthoredMotion) {
    let (moves, rests) = (
        yard.rig.moving_pose(debris(1)),
        yard.rig.still_pose(debris(1)),
    );
    (moves.or(rests).expect("the crate"), yard.ship())
}

/// ★ G-PARKED-REST 5, on two shard kinds: A PARKED SHIP THAT WAITS FOR ITS GROUND TREADS NOWHERE. At a planet's start the ground of every parked
/// ship must be read. It goes behind the ground of what moves; a ship that trod there stood in the same queue as a player who logs in, and with
/// ten thousand ships that player waited for minutes. Here the ground of a ship at rest is made again while nobody holds it, and its store has it
/// five ticks later: in these ticks the realm keeps the patch, and nobody says that something treads there.
///
/// PREDICTED before its run: PASSES; and with a control (the stand treads where it asks whether the ground is final, as before) RED. (★ RESTATED
/// before that: the first form let the ship wait at its berth, and the rig's own boot had stood it already.)
#[test]
fn g_parked_rest_a_ship_that_waits_for_its_ground_treads_nowhere() {
    for kind in [system_kind(), planet_kind()] {
        let mut yard = Yard::at_rest(kind, false);
        yard.rig.ball.goes_to_disk(PATCH, 5);
        yard.rig.ball.made_again(PATCH);
        yard.rig.ball.watch();
        for n in 1..=5 {
            yard.ticks(1);
            assert_eq!(yard.kept(), [PATCH], "{kind:?}, tick {n}");
            assert_eq!(yard.rig.ball.take_trodden(), Vec::<DVec3>::new());
        }
        yard.ticks(1);
        assert_eq!((yard.kept(), yard.rests()), (vec![], true), "{kind:?}");
    }
}
