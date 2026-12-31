//! ★ A BODY THAT IS OVER EVERY GROUND ROUND IT READS NO FLOOR (F8-17a, rule (k); rulings PH55 and PH83; the step 1 plan's §3.127; each gate and
//! its prediction were written before its run). Here: what the shard's ground says of a flight and of an orbit. (Against its plain reads at random
//! places and times: G-CLEAR-SAME, in the random story of G-CELLS-SAME. What the law's step does with it: `stub/tests/clear.rs` of vd-sim.)

use super::cells::{Disk, NOBODY_LOOKS, beside, floor, ground_of_world, rough_bodies};
use super::gates::*;
use super::*;
use crate::body_ground::{Records, Source};
use crate::ground::ShardGround;
use vd_core::glam::DVec3;
use vd_seed::bend::cell_centre;
use vd_sim::stub::stand::Ground;

/// ★ G-CLEAR: A SHIP THAT FLIES OVER THE GROUND READS NONE OF IT. A ship of 30 m flies for a minute at 1 km/s, 85 m over a ground whose neighbouring
/// samples differ by up to 16 m, with a river in every second tile. The planet's store has each tile, and the ground is read back as the ship comes: once
/// with the 16 m level, and once where nobody solved that, so the 128 m level answers. In at least 95 of 100 ticks the ground says that it stands
/// under the ship, and no cell of a metre is computed. Of a height that is under the ground it never says so.
///
/// **Example.** A hundred pilots race over the plains of the home planet. Its computer steps their ships as if they flew in open space, but for the
/// moments in which one crosses the edge of a tile.
///
/// PREDICTED before its run: PASSES, with some 97 of 100 ticks (a ship is within 60 m of an edge of the 8 km tiles in some 3 of 100).
#[test]
fn g_clear_a_ship_that_flies_over_the_ground_reads_none_of_it() {
    let world = small_world(&[]);
    let n0 = world.body.ladder().cells_per_edge(0);
    let plain_m = world.body.radius_m() + 500.0;
    let start = DVec3::from(cell_centre(Face::PosX, (90_000, 100_000), n0));
    for has_finest in [true, false] {
        let bodies = rough_bodies(&world);
        let ground = ground_of_world(&world, &bodies);
        let mut disk = Disk::default();
        for level in [Some(FineLevel::L1), has_finest.then_some(FineLevel::L2)] {
            let tiles = level
                .into_iter()
                .flat_map(|level| tiles_of(level).map(move |t| (level, t)));
            let tiles = tiles.map(|(level, t)| ((level, t), 1 + ((t.tx + t.ty) & 1) as u8));
            disk.0.extend(tiles);
        }
        let place = |s: f64| beside(start, (800.0 * s, 600.0 * s), plain_m);
        let mut says = [0; 2];
        for tick in 0..1_200 {
            let now_s = f64::from(tick) / 20.0;
            for ahead_s in [0.0, 1.0] {
                let at = place(now_s + ahead_s) * (plain_m + 100.0);
                bodies.tread(at.to_array(), 16.0);
            }
            let _ = bodies.serve(&NOBODY_LOOKS, &mut disk);
            let dirs = floor(place(now_s), 15.0, plain_m);
            for (says, over_m) in says.iter_mut().zip([100.0, -10.0]) {
                *says += u32::from(ground.is_under(&mut dirs.iter().copied(), plain_m + over_m));
            }
        }
        println!(
            "the 16 m ground {has_finest}: clear in {} of 1200 ticks",
            says[0]
        );
        assert!(says[0] >= 1_140, "{has_finest}: {says:?}");
        assert_eq!(says[1], 0, "{has_finest}: a height under the ground");
        assert_eq!(ground.computed(), 0, "{has_finest}: no cell is read");
    }
}

/// Every tile of a level on the test world's face +X.
fn tiles_of(level: FineLevel) -> impl Iterator<Item = TileKey> {
    let edge = [4, 32][usize::from(level == FineLevel::L2)];
    (0..edge * edge).map(move |n| tile(Face::PosX, n % edge, n / edge))
}

/// ★ G-CLEAR-ORBIT: OVER ALL OF A BODY, AND OVER ALL THAT ITS COARSE GROUND ALLOWS, NOBODY READS A FLOOR, on a planet with fine levels and on a dry moon,
/// which has none. No tile is held, so the coarse rows answer with their noise.
/// 1. At four places on each face of the cube (each in the middle of a tile of the finest level: beside a tile's edge the ground says nothing):
///    eleven metres over the highest ground that the rows allow round the place the ground says that it stands under a ship; nine metres over it, it
///    does not (the last curve can pass a cell). Each plain read stands under it.
/// 2. On the planet a fine tile is on its way under a place. There the ground says nothing of any height that a fine ground can reach, however high it
///    is over the rows. A ship that is over the highest ground of the whole planet is clear there all the same.
///
/// **Example.** Sixty ships wait in orbit round a dry moon, and ten more cruise over its plains, lower than its summits. The moon's computer reads no
/// ground for them.
///
/// PREDICTED before its run: PASSES. (★ RESTATED twice: before its run on the text with the rows' ceiling, because the first form asked about the whole
/// body's highest ground alone; and behind that run, whose first place stood on a tile's edge.)
#[test]
fn g_clear_orbit_over_all_that_the_coarse_ground_allows_nobody_reads_it() {
    let wet = small_world(&[]);
    let mut artifact = Artifact::clone(&wet.artifact);
    artifact.sea_m = DRY_M;
    let on_dry = ShardGround::new(wet.body, Arc::new(artifact), None);
    let bodies = rough_bodies(&wet);
    let on_wet = ground_of_world(&wet, &bodies);
    // (The rows stand at 500 m, and their curve can pass them by a metre.)
    let noise_m = vd_terrain::units::metres_of_q28(wet.body.fine_relief_bound());
    let rows_m = wet.body.radius_m() + 501.0 + noise_m;
    let says = |ground: &ShardGround, dir: DVec3, top_m: f64| {
        ground.is_under(&mut floor(dir, 15.0, rows_m).into_iter(), top_m)
    };
    let n0 = wet.body.ladder().cells_per_edge(0);
    let middle = |face: Face, (tx, ty): (i32, i32)| {
        let cell = [tx, ty].map(|t| 8_192 * t + 4_096);
        DVec3::from(cell_centre(face, (cell[0], cell[1]), n0))
    };
    for ground in [&on_wet, &on_dry] {
        let places = (0..24).map(|n| (Face::ALL[n as usize % 6], (n, 31 - n)));
        for (face, tile) in places {
            let dir = middle(face, tile);
            let clear = [11.0, 9.0].map(|over_m| says(ground, dir, rows_m + over_m));
            assert_eq!(clear, [true, false], "{dir}");
            let (floor_m, ..) = ground.plainly(dir, rows_m);
            assert!(
                floor_m.is_some_and(|floor_m| floor_m < rows_m),
                "{dir}: {floor_m:?}"
            );
        }
        assert_eq!(ground.computed(), 0, "no cell is read");
    }
    let dir = middle(Face::PosX, (11, 12));
    bodies.tread((dir * rows_m).to_array(), 16.0);
    for _ in 0..4 {
        let _ = bodies.serve(&NOBODY_LOOKS, &mut Slow);
    }
    assert!(
        !bodies.now().coming().is_empty(),
        "the fixture: a tile is on its way"
    );
    let top_m = bodies.top_m();
    let clear =
        [rows_m + 11.0, top_m - 1.0, top_m + 9.0, top_m + 11.0].map(|at| says(&on_wet, dir, at));
    assert_eq!(clear, [false, false, false, true]);
}

/// A realm's store whose disk never answers.
struct Slow;

impl Records for Slow {
    fn stands(&mut self, _: LKey) -> Said<()> {
        Said::Asked
    }

    fn source(&mut self, _: LKey) -> Option<Source> {
        None
    }
}
