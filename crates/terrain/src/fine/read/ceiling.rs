//! ★ HOW HIGH THE GROUND CAN STAND ROUND A PLACE (F8-17a, rule (k); rulings PH55 and PH83; the step 1 plan's §3.127): a height that no floor of a
//! body passes there, read off some twenty-five samples of one held tile, or off as many of the coarse rows where no tile is held. So a body
//! that flies over it knows without a floor that nothing touches it. (A ship's floor reads 240 cells of one metre.)
//!
//! **The two curves.** The height of a cell of one metre is a Catmull–Rom curve over sixteen samples of the level, less what a channel cuts
//! away. The floor is such a curve over the four by four cells round the place.
//! - The height of one of the cells is read as it is. The others lie two metres from it at most on each axis, and the ground between them is no
//!   steeper than the samples let it be: along an axis such a curve changes by at most `3/2` of the greatest step between two neighbouring
//!   samples over one sample, and by `5/4` of that beside it (its weights there add up to that much, their signs left out).
//! - A curve passes its words by at most 9/32 of their range ([`passes`]), and so the floor passes the highest cell.
//!
//! **The channels.** They only cut the ground down, but beside a cut the second curve swings up. A channel cuts to its parabola under the
//! lower one of its two banks ([`crate::fine::channel`]). So where the tile's index lists a channel for the cells of the place, the lowest
//! ground of the square that holds those banks, less the deepest peak, is the lower end of the cells' range.
//!
//! **Where it is not known.** The samples must be one tile's, and lie two samples from its edges at least: so no channel of another tile cuts
//! there. A place near an edge has no ceiling, and its reader reads the floor.
//!
//! **The coarse rows** ([`rows_round`]) answer with their own curve and the noise on it. What that noise can lift them by is the body's own word
//! ([`crate::BodyDefinition::fine_relief_bound`]): 1 543 m on the home planet, 989 m on its moon.
//!
//! **Example.** A ship flies 10 m over a slope of 32° on the home planet, where the samples stand 16 m apart. The four cells rise by 3.5 m over the
//! middle one at most, and the floor by 1.5 m more. So the ground under that point of the ship cannot touch it, and nobody reads the cells.

use super::{FineBook, QUARTER_STEPS, sample_and_fraction};
use crate::artifact::{Artifact, node_and_fraction, node_at};
use crate::fine::l1::TileKey;
use crate::macro_lattice::MacroLattice;
use crate::units::LENGTH_BITS;
use vd_recipe::Gi;
use vd_recipe::macro_field::catmull_rom_16;
use vd_seed::bend::Face;

/// How far a Catmull–Rom curve over sixteen words can pass them, for words that spread over `range`, rounded up: 9/32 of it, the most that its
/// negative weights are together (`2 · (1/8) · (9/8)`, half way between the words on both axes; as in `Artifact::drawn_range_m`).
const fn passes(range: i64) -> i64 {
    (9 * range + 31) >> 5
}

/// `n / 2^bits`, rounded up.
const fn up(n: i64, bits: u8) -> i64 {
    (n + (1 << bits) - 1) >> bits
}

/// ★ HOW HIGH THE COARSE ROWS' CURVE CAN STAND ROUND A PLACE, whole metres over the body's radius, with none of the noise: `cell` as in
/// [`FineBook::ceiling`]. The highest of the sixteen rows that its curve reads, and what a curve can pass them by. (The other cells lie two metres
/// from it at most. Where one of them lies past the next row, its curve reads one row more, with a weight of one in ten millions.) `None`
/// where one of the cells lies on another face, which reads its rows its own way.
///
/// **Example.** A ship crosses a plain of a dry moon at 3 km. The moon's summits stand higher than the ship, but the sixteen rows round it say that
/// no ground near it does.
pub(crate) fn rows_round(
    artifact: &Artifact,
    lattice: &MacroLattice,
    face: Face,
    cell: (i32, i32),
) -> Option<i32> {
    let end = lattice.edge as i32 * lattice.cells_per_node as i32;
    let nodes = [cell.0, cell.1].map(|v| {
        let node = node_and_fraction(lattice, 0, v).0;
        ((v > 0) & (v + 2 < end)).then(|| node - 1..=node + 2)
    });
    let [Some(along), Some(across)] = nodes else {
        return None;
    };
    let nodes = across.flat_map(|j| along.clone().map(move |i| node_at(lattice, face, i, j)));
    let rows = nodes.map(|node| i64::from(artifact.rows[node as usize].z_m));
    let (low, high) = rows.fold((i64::MAX, i64::MIN), |(low, high), z| {
        (low.min(z), high.max(z))
    });
    // (One metre more for what the kernel cuts off, as in `Artifact::drawn_range_m`.)
    Some((high + passes(high - low) + 1) as i32)
}

impl FineBook {
    /// ★ THE CEILING ROUND A PLACE (see the module's head): of the four by four rung-0 cells round it, `cell` is the second one along each axis
    /// (`vd_seed::bend::AmongCells::cell`). The height that no curve between them passes, in the height's unit over the body's radius as
    /// [`super::FineZ::Held`] gives it, with the tile that holds the samples. The tile alone where it is not held with its finest level. `None`
    /// where the samples are not one tile's.
    #[must_use]
    pub fn ceiling(&self, face: Face, cell: (i32, i32)) -> Option<(TileKey, Option<Gi>)> {
        let rung = self.geom.level.rung();
        let cells = [cell.0, cell.1];
        // The sample before the first cell on each axis. (The one before the last cell is the same or the next: four cells are narrower than one
        // of the level's.) So the four cells' curves read five samples on each axis, from the one before it on.
        let first = cells.map(|v| sample_and_fraction(rung, 0, 0, v - 1).0);
        let square = |more: i64| {
            let corner = first.map(|x| x - 1 - more);
            let span = 4 + 2 * more;
            let (key, _) = self.one_tile(face, 0, (corner[0], corner[1]), span)?;
            Some((key, corner, span))
        };
        let (key, ..) = square(1)?;
        let Some(held) = self.tiles.get(&key).filter(|held| held.lo == 0) else {
            return Some((key, None));
        };
        let (side, mask) = (self.geom.ts, self.geom.side() - 1);
        let row = |[x, y]: [i64; 2], len: i64| {
            let from = (((y & mask) << side) | (x & mask)) as usize;
            &held.levels[0][from..from + len as usize]
        };
        let near: [&[i32]; 5] =
            std::array::from_fn(|b| row([first[0] - 1, first[1] - 1 + b as i64], 5));
        // The height of the one cell, in whole steps over the sea.
        let [(x, ta), (y, tb)] = cells.map(|v| sample_and_fraction(rung, 0, 0, v));
        let (x, y) = ((x - first[0]) as usize, (y - first[1]) as usize);
        let words = std::array::from_fn(|k| {
            Gi::new(i64::from(near[y + (k >> 2)][x + (k & 3)]) * QUARTER_STEPS) << LENGTH_BITS
        });
        let own = catmull_rom_16(&words, ta, tb).raw() >> LENGTH_BITS;
        // The greatest step between two neighbouring samples along the one axis and along the other, together, in steps.
        let along = near.iter().flat_map(|row| row.windows(2));
        let along = along.map(|two| (two[1] - two[0]).abs());
        let across = near.windows(2).flat_map(|rows| rows[0].iter().zip(rows[1]));
        let across = across.map(|(a, b)| (b - a).abs());
        let steep = along.fold(0, i32::max) + across.fold(0, i32::max);
        let steep = i64::from(steep) * QUARTER_STEPS;
        // (3/2 · 5/4 of it over one of the level's cells: so 15/4 over two metres, and 45/8 over the three metres that the four cells span.)
        let high = own + 1 + up(15 * steep, rung + 2);
        let of_level = |ahead: i32| cells.map(|v| i64::from((v + ahead) >> rung));
        let channels = self.channels_at(key);
        let cuts = channels.and_then(|channels| channels.around(of_level(-1), of_level(2)));
        let spread = match cuts {
            None => up(45 * steep, rung + 3),
            Some((reach, peak)) => {
                let (_, corner, span) = square(reach)?;
                let (mut lowest, mut highest) = (i32::MAX, i32::MIN);
                for y in corner[1]..=corner[1] + span {
                    for q in row([corner[0], y], span + 1) {
                        (lowest, highest) = (lowest.min(*q), highest.max(*q));
                    }
                }
                let lowest = i64::from(lowest) - passes(i64::from(highest) - i64::from(lowest));
                high - (lowest * QUARTER_STEPS - peak)
            }
        };
        // (One step more for what the kernels cut off.)
        let top = high + passes(spread) + 1;
        Some((key, Some((Gi::new(top) << LENGTH_BITS) + self.sea)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{ARTIFACT_VERSION, DRY_M, ROW_BYTES, Row, sample_z};
    use crate::fine::level::{FineLevel, LevelGeom};
    use crate::fine::read::{FineZ, channels_of};
    use crate::fine::river_list::{LENGTH_UNIT_M, ListLink, ListPoint, class_of};
    use crate::height::{height_field_m, rows_ceiling_m};
    use crate::home::{home_moon, home_planet};
    use crate::units::{STEPS_PER_M, metres_of_q28};
    use std::ops::Range;
    use vd_seed::bend::{catmull_rom, cell_centre};

    /// A test's own dice.
    struct Dice(u64);

    impl Dice {
        fn below(&mut self, n: i64) -> i64 {
            let next = self.0.wrapping_mul(0x5851_F42D_4C95_7F2D);
            self.0 = next.wrapping_add(0x1405_7B7E_F767_814F);
            ((self.0 >> 33) as i64).rem_euclid(n)
        }
    }

    /// The tile of the gate, its side, and the row of its river in it.
    const AT: (i32, i32) = (3, 4);
    const SIDE: i64 = 512;
    const ROW: i64 = 200;
    /// The column in which the river opens into a wide one.
    const OPENS: i64 = 300;

    /// The kinds of ground.
    const KINDS: [&str; 7] = [
        "level",
        "noise",
        "a cliff",
        "needles",
        "the pattern",
        "a slope",
        "a trench",
    ];

    /// A sample of such a ground, quarter metres: noise over 250 m; a cliff of 500 m; needles of 500 m; the pattern whose curve passes it by the
    /// whole 9/32; a slope of 32° along one axis and 17° along the other; a plain with a trench 100 m deep three of the level's cells beside
    /// the river.
    fn height(kind: &str, (x, y): (i64, i64), dice: &mut Dice) -> i32 {
        let is_middle = |v: i64| (v & 3 == 1) | (v & 3 == 2);
        let q = match kind {
            "noise" => dice.below(1_000),
            "a cliff" => 2_000 * i64::from(x + y > 500),
            "needles" => 2_000 * i64::from(dice.below(40) == 0),
            "the pattern" => 1_000 * i64::from(is_middle(x) == is_middle(y)),
            "a slope" => 40 * x + 20 * y,
            "a trench" => 400 - 400 * i64::from((y == ROW + 3) | (y == ROW + 4)),
            _ => 400,
        };
        q as i32
    }

    /// The one tile's book on the home planet: its ground of `kind`, and a river along [`ROW`], narrower than the level's cell and 4 m deep, which
    /// opens into one that is six cells wide.
    fn book(level: FineLevel, kind: &str, has_river: bool) -> FineBook {
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        let mut book = FineBook::new(level, &body, &lattice, -40).expect("a book");
        book.set_points_seed(body.seed());
        let mut dice = Dice(7);
        let mut finest = Vec::new();
        for y in 0..SIDE {
            finest.extend((0..SIDE).map(|x| height(kind, (x, y), &mut dice)));
        }
        let mut levels = vec![finest];
        levels.extend((1..=level.mean_levels()).map(|k| vec![400; (512usize >> k).pow(2)]));
        assert!(book.insert(key(), levels));
        let cell_m = f64::from(1u32 << level.rung());
        let point = |x: i64| ListPoint {
            face: 0,
            i: AT.0 * SIDE as i32 + x as i32,
            j: AT.1 * SIDE as i32 + ROW as i32,
            k: 0,
        };
        let links = (20..OPENS + 1).map(|x| ListLink {
            from: point(x),
            to: point(x + 1),
            width: class_of(if x < OPENS { 0.4 } else { 6.0 } * cell_m, LENGTH_UNIT_M),
            depth: class_of(4.0, LENGTH_UNIT_M),
            thalweg_cm: 0,
            stage: class_of(0.4, LENGTH_UNIT_M),
            speed: 300,
            d50: 400,
            state: 0,
        });
        let links: Vec<ListLink> = links.filter(|_| has_river).collect();
        let geom = LevelGeom::of(level, &body, &lattice).expect("a geometry");
        let channels = channels_of(book.points_level().as_ref(), geom, key(), &links);
        assert!(book.insert_rivers_built(key(), links, channels));
        book
    }

    fn key() -> TileKey {
        let face = Face::from_index(0).expect("a face");
        let (tx, ty) = AT;
        TileKey { face, tx, ty }
    }

    /// The highest of the floors between the four by four cells round `cell`, metres over the radius.
    fn highest_floor(book: &FineBook, cell: (i32, i32), dice: &mut Dice) -> f64 {
        let heights = std::array::from_fn(|k| {
            let (i, j) = (cell.0 - 1 + (k & 3) as i32, cell.1 - 1 + (k >> 2) as i32);
            let FineZ::Held(z) = book.z(key().face, 0, 0, i, j) else {
                panic!("the tile holds the cell {i} {j}");
            };
            metres_of_q28(z)
        });
        let quarters = (0..5).flat_map(|b| (0..5).map(move |a| (a, b)));
        let quarters = quarters.map(|(a, b)| (f64::from(a) / 4.0, f64::from(b) / 4.0));
        let mut rolls = || dice.below(1_000) as f64 / 1_000.0;
        let others: Vec<(f64, f64)> = (0..25).map(|_| (rolls(), rolls())).collect();
        let floors = quarters
            .chain(others)
            .map(|(ta, tb)| catmull_rom(&heights, ta, tb));
        floors.fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a })
    }

    /// How far the ceiling round `cell` stands over the highest of those floors, metres.
    fn over_the_floor(book: &FineBook, cell: (i32, i32), dice: &mut Dice) -> f64 {
        let Some((of, Some(top))) = book.ceiling(key().face, cell) else {
            panic!("the ceiling is known at {cell:?}");
        };
        assert_eq!(of, key());
        metres_of_q28(top) - highest_floor(book, cell, dice)
    }

    /// ★ G-CEILING: NO FLOOR STANDS OVER THE CEILING. Two levels, seven kinds of ground (among them a cliff of 500 m, needles, and the pattern
    /// whose curve passes it as far as a curve can), with a river and without, and four hundred places of each: half of them near the
    /// river or where it opens into a wide one. And two walks: on the plain with the trench across the river where it opens, metre by metre, and
    /// on level ground along the river, on both sides of each border of the level's cells beside it. No floor between the cells there stands
    /// over the ceiling. And the ceiling says something: over level ground it lies 2 cm over it, and over a slope of 32° at most 5.5 m.
    ///
    /// **Example.** A river 6 m wide and 4 m deep opens into one of 96 m on a plain, and the plain falls into a trench 50 m beside it. Where the
    /// river's section reaches the trench its water stands at the trench's height, and the other bank is a wall of 100 m. Beside such a wall
    /// the floor's curve swings up by some metres, and the ceiling holds it.
    ///
    /// PREDICTED before its run: PASSES. (★ The walks were ADDED behind controls that had no red gate: none of the four hundred places stood on the wall
    /// that the trench makes on the river's other side, and none stood with its middle cell just outside the level's cells that the river reaches
    /// and with the river's bank under the last of its four.)
    #[test]
    fn g_ceiling_no_floor_stands_over_it() {
        let mut dice = Dice(1);
        for level in FineLevel::ALL {
            let rung = level.rung();
            for (kind, has_river) in KINDS
                .iter()
                .flat_map(|kind| [(*kind, false), (*kind, true)])
            {
                let book = book(level, kind, has_river);
                let corner = [AT.0, AT.1].map(|t| (i64::from(t) * SIDE) << rung);
                let (mut least, mut most) = (f64::INFINITY, 0.0);
                for n in 0..400 {
                    // (A cell of the level, and then somewhere in it.)
                    let (x, y) = match n & 3 {
                        0 => (OPENS - 1 + dice.below(4), ROW - 4 + dice.below(9)),
                        1 => (20 + dice.below(280), ROW - 1 + dice.below(4)),
                        _ => (3 + dice.below(SIDE - 8), 3 + dice.below(SIDE - 8)),
                    };
                    let mut place = |v: i64, first: i64| {
                        let within = dice.below(1 << rung);
                        (first + (v << rung) + within) as i32
                    };
                    let cell = (place(x, corner[0]), place(y, corner[1]));
                    let over = over_the_floor(&book, cell, &mut dice);
                    assert!(
                        over >= 0.0,
                        "{level:?} {kind} {has_river} at {x} {y}: {over} m"
                    );
                    least = if over < least { over } else { least };
                    most = if over > most { over } else { most };
                }
                let allowed = match (kind, has_river) {
                    ("level", false) => 0.05,
                    ("level", true) => 8.5,
                    ("a slope", false) => 5.5,
                    _ => f64::INFINITY,
                };
                assert!(
                    most <= allowed,
                    "{level:?} {kind} {has_river}: {least} to {most} m"
                );
            }
            let corner = [AT.0, AT.1].map(|t| (i64::from(t) * SIDE) << rung);
            let apart = if level == FineLevel::L2 { 1 } else { 48 };
            let mut walks = |kind: &str, columns: Range<i64>, across: &[i64]| {
                let book = book(level, kind, true);
                for x in (columns.start << rung..columns.end << rung).step_by(apart) {
                    for y in across {
                        let cell = ((corner[0] + x) as i32, (corner[1] + y) as i32);
                        let over = over_the_floor(&book, cell, &mut dice);
                        assert!(
                            over >= 0.0,
                            "a walk on {kind}, {level:?}, at {x} {y}: {over} m"
                        );
                    }
                }
            };
            // (The last link before the wide river grows within its one cell from a fifth of a cell to three cells each way.)
            let across: Vec<i64> = ((ROW - 5) << rung..(ROW + 6) << rung).collect();
            walks("a trench", OPENS - 2..OPENS + 1, &across);
            // (The river's line wanders from cell to cell of the level, and so do its banks.)
            let borders = (ROW - 1..ROW + 3).flat_map(|row| [(row << rung) - 1, row << rung]);
            let borders: Vec<i64> = borders.collect();
            walks("level", 100..160, &borders);
        }
    }

    /// ★ G-CEILING, WHERE IT IS NOT KNOWN: within two samples of the tile's edge the samples are not one tile's; in a tile that is not held, and in
    /// one that is held with its coarse copies alone, the tile is named and nothing else.
    #[test]
    fn g_ceiling_a_place_near_an_edge_or_in_no_tile_has_none() {
        for level in FineLevel::ALL {
            let mut book = book(level, "level", true);
            let rung = level.rung();
            // (In the middle of the level's cell `x` the first of the four cells lies just before its sample: its curve begins at `x - 2`.)
            let cell = |x: i64, y: i64| {
                let at = |t: i32, v: i64| {
                    (((i64::from(t) * SIDE + v) << rung) + (1 << (rung - 1))) as i32
                };
                (at(AT.0, x), at(AT.1, y))
            };
            let ceiling = |book: &FineBook, x: i64, y: i64| book.ceiling(key().face, cell(x, y));
            let is_known =
                |x: i64, y: i64| ceiling(&book, x, y).is_some_and(|(_, top)| top.is_some());
            for at in [(2, 50), (SIDE - 3, 50), (50, 2), (50, SIDE - 3)] {
                assert_eq!(ceiling(&book, at.0, at.1), None, "{at:?}");
            }
            for at in [(3, 50), (SIDE - 4, 50), (50, 3), (50, SIDE - 4)] {
                assert!(is_known(at.0, at.1), "{at:?}");
            }
            let next = TileKey {
                tx: AT.0 + 1,
                ..key()
            };
            assert_eq!(
                ceiling(&book, SIDE + 50, 50),
                Some((next, None)),
                "not held"
            );
            let copies = (2..=level.mean_levels()).map(|k| vec![400; (512usize >> k).pow(2)]);
            assert!(book.insert_from(next, 2, copies.collect()));
            assert_eq!(
                ceiling(&book, SIDE + 50, 50),
                Some((next, None)),
                "its copies alone"
            );
        }
    }

    /// A dry moon whose rows are of `kind`.
    fn dry_moon(kind: &str, lattice: &MacroLattice, dice: &mut Dice) -> Artifact {
        let edge = i64::from(lattice.edge);
        let nodes = 0..6 * edge * edge;
        let rows = nodes.map(|node| {
            let mut row = Row::from_bytes([0; ROW_BYTES]);
            let at = (
                node.rem_euclid(edge),
                node.div_euclid(edge).rem_euclid(edge),
            );
            row.z_m = height(kind, at, dice) as i16;
            row
        });
        Artifact {
            edge: lattice.edge,
            version: ARTIFACT_VERSION,
            sea_m: DRY_M,
            rows: rows.collect(),
            pyramid: Vec::new(),
            pyramid_water: Vec::new(),
            coast: Vec::new(),
            lakes: Vec::new(),
            structure: Vec::new(),
        }
    }

    /// ★ G-CEILING OF THE ROWS: NO CURVE BETWEEN THE ROWS STANDS OVER IT, AND NO GROUND OVER IT WITH THE NOISE COUNTED IN. The home planet's moon with four
    /// kinds of rows (among them the pattern whose curve passes it as far as a curve can); three hundred places on each: within the faces, near
    /// their edges and near the corners of the cube. The curve at each of the four by four cells stands under the ceiling; the ground
    /// at the middle one stands under it with the noise's bound added; and over level rows it is one metre. Where the curve can pass its rows it
    /// comes within two metres of the ceiling.
    ///
    /// PREDICTED before its run: PASSES.
    #[test]
    fn g_ceiling_of_the_rows_no_curve_stands_over_it() {
        let body = home_moon();
        let lattice = body.macro_lattice().expect("a lattice");
        let n0 = body.ladder().cells_per_edge(0);
        let end = i64::from(n0);
        let steps = (STEPS_PER_M << LENGTH_BITS) as f64;
        let mut dice = Dice(3);
        for kind in ["level", "noise", "needles", "the pattern"] {
            let artifact = dry_moon(kind, &lattice, &mut dice);
            let mut most_under = f64::INFINITY;
            let kinds = (0..5).flat_map(|a| (0..5).map(move |b| (a, b)));
            for (a, b) in (0..12).flat_map(|_| kinds.clone()) {
                let face = Face::from_index(dice.below(6) as u8).expect("a face");
                let mut axis = |kind: i64| match kind {
                    0 => dice.below(2) * dice.below(3 * 8_192),
                    1 => end - 1 - dice.below(2) * dice.below(3 * 8_192),
                    // (One of the four cells lies past a row.)
                    3 => 8_192 * dice.below(end >> 13) + 4_094 + dice.below(4),
                    // (Half way between two rows, where the pattern's curve passes them by the most.)
                    2 => 8_192 * (4 * dice.below(end >> 15) + 2),
                    _ => dice.below(end),
                };
                let cell = (axis(a) as i32, axis(b) as i32);
                let is_within = [cell.0, cell.1]
                    .iter()
                    .all(|v| (*v > 0) & (i64::from(*v) + 2 < end));
                let top = rows_round(&artifact, &lattice, face, cell);
                assert_eq!(top.is_some(), is_within, "{cell:?}");
                let Some(top) = top.map(f64::from) else {
                    continue;
                };
                for k in 0..16 {
                    let (i, j) = (cell.0 - 1 + (k & 3), cell.1 - 1 + (k >> 2));
                    let z = sample_z(&lattice, &artifact, face, 0, i, j).expect("each row is held");
                    let under = top - z.raw() as f64 / steps;
                    assert!(under >= 0.0, "{kind} {face:?} {cell:?}: {under} m");
                    most_under = if under < most_under {
                        under
                    } else {
                        most_under
                    };
                }
                let ground_m = height_field_m(&body, &artifact, cell_centre(face, cell, n0), 0);
                let ceiling_m = rows_ceiling_m(&body, &artifact, &lattice, face, cell);
                assert!(ground_m < ceiling_m, "{ground_m:?} {ceiling_m:?}");
            }
            let tight_m = if kind == "level" { 1.01 } else { 2.0 };
            assert!(
                (kind == "noise") | (kind == "needles") | (most_under < tight_m),
                "{kind}: {most_under}"
            );
        }
    }
}
