//! ★ THE FAR BANK OF A RIVER IS GROUND THAT A BODY STANDS ON TOO (F8-17a, rule (w); ruling PH83; the step 1 plan's §3.127; an independent reader found that nobody
//! waited for it; each gate and its prediction were written before its run).
//!
//! A river's bed is cut under the lower one of its two banks. Where a creek opens into a wide river near the end of a tile, a bank of it can lie in the next tile. As long as that tile is
//! not here, the bed is cut under the ground of each cell itself: another floor, by some metres.

use super::cells::{NOBODY_LOOKS, floor, ground_of_world, lands_a_river, river_bodies};
use super::gates::*;
use super::*;
use crate::body_ground::{BodyGround, Records, Source};
use crate::ground::{ShardGround, key_of as patch_key, patch_id};
use vd_core::glam::DVec3;
use vd_seed::bend::cell_centre;
use vd_sim::stub::stand::Ground;

/// A creek's mouth: the level whose ground answers there; how wide the river is, tens of metres; and how many of the level's cells the creek runs from the end of its tile.
#[derive(Clone, Copy, Debug)]
struct Mouth {
    level: FineLevel,
    river: u8,
    creek: u8,
}

/// The mouths of the gates: rivers from ten metres to three hundred on the 16 m level, and up to two and a half kilometres on the 128 m one. ★ And one of twenty kilometres there (behind an outside reader's change that no
/// gate saw), nine kilometres from the end of its tile: no 16 m tile near the walker lies at that end.
fn mouths() -> impl Iterator<Item = Mouth> {
    let levels = [
        (FineLevel::L2, [1, 10, 30]),
        (FineLevel::L1, [10, 120, 250]),
    ];
    let creeks = [2, 3, 8];
    let mouths = levels.into_iter().flat_map(move |(level, rivers)| {
        rivers.into_iter().flat_map(move |river| {
            creeks.map(|creek| Mouth {
                level,
                river,
                creek,
            })
        })
    });
    mouths.chain([Mouth {
        level: FineLevel::L1,
        river: 254,
        creek: 70,
    }])
}

impl Mouth {
    /// The creek's tile, and the one behind its end.
    fn own(self) -> LKey {
        (self.level, tile(Face::PosX, 1, 2))
    }

    fn next(self) -> LKey {
        (self.level, tile(Face::PosX, 2, 2))
    }

    /// What the realm's store has of a tile: the creek in its own tile, ten metres lower ground in all others; and none of the finer level where the coarser one answers.
    fn record_of(self, key: LKey) -> Option<[u8; 3]> {
        let record = if key == self.own() {
            [50, self.river, self.creek]
        } else {
            [49, 0, 0]
        };
        (key.0 == self.level).then_some(record)
    }

    /// The direction of the place in the mouth's row, `off` of the level's cells from the tile's end.
    fn at(self, world: &World, off: u8) -> DVec3 {
        let (cell_m, tile_m) = (1 << self.level.rung(), 512 << self.level.rung());
        let along = 2 * tile_m - cell_m * i32::from(off);
        let across = 2 * tile_m + 200 * cell_m + cell_m / 2;
        let n0 = world.body.ladder().cells_per_edge(0);
        DVec3::from(cell_centre(Face::PosX, (along, across), n0))
    }
}

/// The realm's disk at a mouth, which answers late, in the eighth tick: for the creek's own tile, or for the other ones of the level.
struct Late {
    mouth: Mouth,
    is_own: bool,
    tick: u32,
}

impl Records for Late {
    fn stands(&mut self, key: LKey) -> Said<()> {
        let is_late = (key.0 == self.mouth.level) & ((key == self.mouth.own()) == self.is_own);
        if is_late & (self.tick < 8) {
            return Said::Asked;
        }
        Said::of(self.mouth.record_of(key).map(|_| ()))
    }

    fn source(&mut self, key: LKey) -> Option<Source> {
        let record = self.mouth.record_of(key)?;
        Some(Source::Here(record.to_vec().into()))
    }
}

/// ★ THE GROUND UNDER A PARKED SHIP COMES: the realm keeps the tiles that its final ground is made of, and each of them lands, or can never be made; until all of it is here. Returns the tiles that it is
/// made of in the end.
fn comes_whole(
    ground: &ShardGround,
    bodies: &BodyGround,
    dirs: &[DVec3],
    mouth: Mouth,
) -> BTreeSet<LKey> {
    let mut turns = 0;
    loop {
        let (needs, is_here) = ground.final_ground(dirs);
        let needs: BTreeSet<LKey> = needs.into_iter().filter_map(patch_key).collect();
        if is_here {
            return needs;
        }
        for key in needs {
            bodies.keep(&[key], &[]);
            let is_held = bodies.now().book(key.0).holds(key.1);
            match mouth.record_of(key).filter(|_| !is_held) {
                Some(record) => lands_a_river(bodies, key, record),
                None => bodies.refused(key, true),
            }
        }
        turns += 1;
        assert!(turns < 5, "its ground comes whole: {mouth:?}");
    }
}

/// ★ G-BANK-PARKED: A SHIP THAT IS PARKED AT A CREEK'S MOUTH WAITS FOR THE FAR BANK'S GROUND, AND KNOWS IT. The realm keeps the tiles that the ship's final ground is made of. Once all of them are here the
/// ship stands. Then the next tile comes, where the ship did not wait for it, and the floor under the ship stays where it is. Then that tile is made again, two hundred metres lower: where the floor under the ship
/// is another one now, the ship knew that tile, so it hears of it. So it is on both levels, for rivers of ten metres to two and a half kilometres and for three ships at each mouth.
///
/// **Example.** A freighter is parked where a creek opens into a river of three hundred metres, a hundred metres from the end of a tile. The river's lower bank lies in the next tile, ten metres lower. The freighter waits
/// for that tile too, and stands on the bed that everybody sees.
///
/// PREDICTED before its run: PASSES. On the text before it is RED for ships of both levels.
#[test]
fn g_bank_parked_a_ship_waits_for_the_far_banks_ground() {
    let world = small_world(&[]);
    let radius_m = world.body.radius_m() + 505.0;
    let (mut moved, mut unheard) = (Vec::new(), Vec::new());
    let mut hang = [0; 2];
    for mouth in mouths() {
        for off in [mouth.creek - 1, mouth.creek, mouth.creek + 2] {
            let bodies = river_bodies(&world);
            let ground = ground_of_world(&world, &bodies);
            let dirs = floor(mouth.at(&world, off), 15.0, radius_m);
            let needs = comes_whole(&ground, &bodies, &dirs, mouth);
            let floor_m = || ground.highest(&dirs, radius_m).0.expect("a floor");
            let (stands_m, next) = (floor_m(), mouth.next());
            if !needs.contains(&next) {
                bodies.keep(&[next], &[]);
                lands_a_river(&bodies, next, [49, 0, 0]);
            }
            let there_m = floor_m();
            if there_m != stands_m {
                moved.push((mouth, off, there_m - stands_m));
            }
            let mut patches = ground.patches_under(&dirs).into_iter();
            let knows = patches.any(|patch| patch.id == patch_id(next));
            lands_a_river(&bodies, next, [30, 0, 0]);
            if floor_m() != there_m {
                hang[usize::from(mouth.level == FineLevel::L2)] += 1;
                unheard.extend((!knows).then_some((mouth, off)));
            }
        }
    }
    println!(
        "ships whose floor hangs on the next tile, of the coarser and of the finer level: {hang:?}"
    );
    let (moved_n, unheard_n) = (moved.len(), unheard.len());
    assert!(
        moved.is_empty() & unheard.is_empty(),
        "{moved_n} floors that were final moved, {unheard_n} ships did not know a tile under them: {moved:.2?} {unheard:?}"
    );
    assert!(hang.iter().all(|ships| *ships > 5), "{hang:?}");
}

/// ★ G-BANK-WALKER: NO GROUND CHANGES UNDER A WALKER WHO DID NOT WAIT FOR IT. A walker stands at a creek's mouth, and the tiles under them and round them are read back from the realm's disk, which answers
/// late for the creek's own tile, or for the others. The floor is another one in the next tick only where the walker waits in this one (rule W), and never where the ground
/// said that it is final. And soon it is final. So it is on both levels.
///
/// **Example.** A player logs in at a river's mouth. Their first step waits until the river's other bank is here, too: a tenth of a second.
///
/// PREDICTED before its run: PASSES. On the text before it is RED: the floor falls by metres under a walker who does not wait.
#[test]
fn g_bank_walker_no_ground_changes_under_who_did_not_wait_for_it() {
    let world = small_world(&[]);
    let radius_m = world.body.radius_m() + 505.0;
    let mut falls = Vec::new();
    let mut waited = [0; 2];
    for (mouth, is_own) in mouths().flat_map(|mouth| [true, false].map(|way| (mouth, way))) {
        let bodies = river_bodies(&world);
        let ground = ground_of_world(&world, &bodies);
        let at = mouth.at(&world, mouth.creek);
        let dirs = floor(at, 0.25, radius_m);
        let mut before: Option<(f64, bool, bool)> = None;
        for tick in 0..14 {
            ground.tread(at * radius_m, 0.25);
            let (floor_m, waits) = ground.highest(&dirs, radius_m);
            let floor_m = floor_m.expect("the coarse rows at least");
            let is_final = dirs.iter().all(|dir| ground.final_at(*dir));
            if let Some((before_m, waited, was_final)) = before
                && floor_m != before_m
                && !waited | was_final
            {
                falls.push((mouth, is_own, tick, waited, was_final, floor_m - before_m));
            }
            before = Some((floor_m, waits, is_final));
            waited[usize::from(mouth.level == FineLevel::L2)] += u32::from(waits);
            let mut disk = Late {
                mouth,
                is_own,
                tick,
            };
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
            // (Where the coarser level answers, the finer tiles can never be made.)
            for key in bodies.lacking(false, usize::MAX) {
                bodies.refused(key, true);
            }
        }
        let (_, waits, is_final) = before.expect("some ticks");
        assert!(!waits & is_final, "it stands soon: {mouth:?} {is_own}");
    }
    println!("ticks of waiting on the coarser and on the finer level: {waited:?}");
    assert!(
        falls.is_empty(),
        "{} floors moved under who did not wait: {falls:.2?}",
        falls.len()
    );
}
