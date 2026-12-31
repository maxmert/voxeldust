//! ★ WHO CAN BE IN RANGE, FOR MANY LOOKERS IN ONE TICK (F8-17b, rule (l); ruling PH83; the step 1 plan's §3.128; D-PHYS-1
//! (qqqqqqqqqq)).
//!
//! [`crate::child_index::ChildIndex`] answers "which child holds this point?". At most one does, so its answer is a list of names.
//! The interest asks another question: "whom can this looker have in range?" In a crowd the answer is nearly everybody, for nearly
//! everybody, at each tick. So this index makes no list. It hands out the rows themselves, some tens of neighbours at a time and
//! side by side in the memory, and the one who asks judges each row where it finds it.
//!
//! It is the same tree (the `rstar` crate) with wide nodes: a node of the lowest level holds up to [`WIDE`] rows. A node that no
//! end of a look comes near is passed over with all its rows. It gives no verdict: a row that it hands out can be out of range.
//!
//! **Example.** 1 000 pilots meet at one place in System 7, and 200 more are far away at another planet. For each pilot of the
//! crowd System 7 opens some thirty nodes with the thousand ships round it, and one look at a box passes over the 200 others.

use crate::geometry::AoiConfig;
use crate::glam::DVec3;
use crate::pose::{LatticePos, Tier};
use rstar::{AABB, ParentNode, RStarInsertionStrategy, RTree, RTreeNode, RTreeObject, RTreeParams};

/// How many rows stand side by side in a node of the lowest level. A pair costs some nanoseconds and a node some more, so a node
/// pays for itself where it passes over some tens of rows.
pub const WIDE: usize = 32;

/// One child as a looker asks about it, everything that a verdict reads in one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RangeRow {
    /// The small number by which the one who asks knows this child.
    pub number: u32,
    /// Where it stands, in the frame of the realm that asks.
    pub centre: LatticePos,
    /// How fast it goes there, m/s.
    pub vel: DVec3,
    /// How near a looker must be.
    pub band: AoiConfig,
}

/// A row in the tree. Two leaves are the same one where they carry the same number.
#[derive(Clone, Copy, Debug)]
struct Leaf {
    row: RangeRow,
    /// How far from the centre a looker's end can stand and still have it in range, metres.
    reach_m: f64,
    tier: Tier,
}

impl PartialEq for Leaf {
    fn eq(&self, other: &Self) -> bool {
        self.row.number == other.row.number
    }
}

impl RTreeObject for Leaf {
    type Envelope = AABB<[f64; 3]>;

    fn envelope(&self) -> Self::Envelope {
        let centre = metres(self.row.centre, self.tier);
        let reach = DVec3::splat(self.reach_m + slack(centre, self.reach_m, self.tier));
        AABB::from_corners((centre - reach).to_array(), (centre + reach).to_array())
    }
}

/// The tree's shape: wide nodes, for many answers to one question.
struct Wide;

impl RTreeParams for Wide {
    const MIN_SIZE: usize = WIDE / 3;
    const MAX_SIZE: usize = WIDE;
    const REINSERTION_COUNT: usize = WIDE / 4;
    type DefaultInsertionStrategy = RStarInsertionStrategy;
}

/// The rows of a realm's children, for the question "whom can this looker have in range?".
#[derive(Default)]
pub struct RangeIndex {
    tree: RTree<Leaf, Wide>,
}

impl std::fmt::Debug for RangeIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RangeIndex({} rows)", self.tree.size())
    }
}

/// Some neighbours, side by side.
#[derive(Clone, Copy)]
pub struct Rows<'a>(&'a [RTreeNode<Leaf>]);

impl<'a> Rows<'a> {
    pub fn iter(self) -> impl Iterator<Item = &'a RangeRow> {
        self.0.iter().filter_map(row_of)
    }
}

/// The row of a node of the lowest level.
fn row_of(node: &RTreeNode<Leaf>) -> Option<&RangeRow> {
    if let RTreeNode::Leaf(leaf) = node {
        Some(&leaf.row)
    } else {
        None
    }
}

/// The node under `node`, where it is not one of the rows.
fn inner_of(node: &RTreeNode<Leaf>) -> Option<&ParentNode<Leaf>> {
    if let RTreeNode::Parent(inner) = node {
        Some(inner)
    } else {
        None
    }
}

/// One look: its two ends, and how much farther than a row's own reach it asks.
struct Look {
    ends: [DVec3; 2],
    more_m: f64,
}

impl Look {
    /// Whether one of the ends comes near to the box of `node`.
    fn comes_near(&self, node: &ParentNode<Leaf>) -> bool {
        let envelope = node.envelope();
        let (low, high) = (
            DVec3::from_array(envelope.lower()),
            DVec3::from_array(envelope.upper()),
        );
        let away = self.ends.map(|end| {
            let gap = (low - end).max(end - high).max(DVec3::ZERO);
            gap.length_squared()
        });
        away[0].min(away[1]) <= self.more_m * self.more_m
    }
}

impl RangeIndex {
    /// The index of `rows`. Each row's reach is the outer edge of its band and `more_m` of it more.
    pub fn build(
        rows: impl IntoIterator<Item = RangeRow>,
        more_m: impl Fn(&RangeRow) -> f64,
        tier: Tier,
    ) -> RangeIndex {
        let leaves = rows.into_iter().map(|row| Leaf {
            reach_m: row.band.tear_down_r_m() + more_m(&row),
            row,
            tier,
        });
        RangeIndex {
            tree: RTree::bulk_load_with_params(leaves.collect()),
        }
    }

    /// One row more. The caller took out the older row of the same number.
    pub fn insert(&mut self, row: RangeRow, tier: Tier) {
        self.tree.insert(Leaf {
            reach_m: row.band.tear_down_r_m(),
            row,
            tier,
        });
    }

    /// Takes `row` out, as it was put in. Whether it was there.
    pub fn remove(&mut self, row: RangeRow, tier: Tier) -> bool {
        let leaf = Leaf {
            reach_m: row.band.tear_down_r_m(),
            row,
            tier,
        };
        self.tree.remove(&leaf).is_some()
    }

    /// How many rows it holds.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tree.size()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tree.size() == 0
    }

    /// ★ Hands `each` the rows that can be within their own reach and `more_m` of one of the two `ends`. A row that it does not
    /// hand out is farther than that from both.
    pub fn near(
        &self,
        ends: [LatticePos; 2],
        more_m: f64,
        tier: Tier,
        each: &mut dyn FnMut(Rows<'_>),
    ) {
        let ends = ends.map(|end| metres(end, tier));
        let farther = ends[0].abs().max(ends[1].abs());
        let look = Look {
            ends,
            more_m: more_m + slack(farther, more_m, tier),
        };
        descend(self.tree.root(), &look, each);
    }

    /// Hands `each` all rows.
    pub fn all(&self, each: &mut dyn FnMut(Rows<'_>)) {
        let look = Look {
            ends: [DVec3::ZERO; 2],
            more_m: f64::INFINITY,
        };
        descend(self.tree.root(), &look, each);
    }
}

/// Goes down from `node` to each node of the lowest level that `look` comes near.
fn descend(node: &ParentNode<Leaf>, look: &Look, each: &mut dyn FnMut(Rows<'_>)) {
    let rows = node.children();
    if rows.first().and_then(row_of).is_some() {
        each(Rows(rows));
        return;
    }
    for inner in rows.iter().filter_map(inner_of) {
        if look.comes_near(inner) {
            descend(inner, look, each);
        }
    }
}

/// A place as metres from the lattice's origin: the tree's own ruler. It rounds at the size of a galaxy, so each box and each look
/// carries [`slack`], and the caller judges each row on the lattice.
fn metres(place: LatticePos, tier: Tier) -> DVec3 {
    place.separation(LatticePos::ORIGIN, tier).metres()
}

/// What the rounding of a place at `from_origin` and of a reach of `reach_m` can amount to: some units in the last place, and one
/// cell of the lattice.
fn slack(from_origin: DVec3, reach_m: f64, tier: Tier) -> f64 {
    (from_origin.abs().max_element() + reach_m) * f64::EPSILON * 8.0 + tier.cell_edge_m()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::SplitMix64;

    const T: Tier = Tier::Fine;

    fn at(place: DVec3) -> LatticePos {
        LatticePos::from_metres(place, T)
    }

    /// A row at `place` with a range of `in_m`, and twice as much on the way out.
    fn row(number: u32, place: DVec3, in_m: f64) -> RangeRow {
        let band = AoiConfig::for_velocity_safe(in_m, 1.0, 2.0, 0.0, 0.05, 0, 0.0);
        RangeRow {
            number,
            centre: at(place),
            vel: DVec3::ZERO,
            band: band.expect("a live band"),
        }
    }

    fn numbers(ask: impl FnOnce(&mut dyn FnMut(Rows<'_>))) -> Vec<u32> {
        let mut found = Vec::new();
        ask(&mut |rows: Rows<'_>| found.extend(rows.iter().map(|row| row.number)));
        found.sort_unstable();
        found
    }

    /// `n` rows in a ball of `wide_m`, each with a range of its own up to `in_m`.
    fn cloud(dice: &mut SplitMix64, n: u32, wide_m: f64, in_m: f64) -> Vec<RangeRow> {
        let mut unit = || (dice.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
        (0..n)
            .map(|k| {
                let place = DVec3::new(unit(), unit(), unit()) * 2.0 - DVec3::ONE;
                row(k, place * wide_m, in_m * (0.01 + unit()))
            })
            .collect()
    }

    /// ★ A LOOK MISSES NOBODY: whoever is within a row's own reach, and `more_m` more, of one of the two ends is handed out. And it
    /// passes over the others in whole nodes. Example: 3 000 ships in a ball of 100 km; a pilot who sees 1 km asks a few
    /// nodes, and not a hundred.
    #[test]
    fn a_look_hands_out_everybody_who_can_be_in_range() {
        let mut dice = SplitMix64::new(0x5eed);
        for round in 0..40 {
            let rows = cloud(&mut dice, 3_000, 100_000.0, 1_000.0);
            let index = RangeIndex::build(rows.iter().copied(), |_| 0.0, T);
            assert_eq!(index.len(), 3_000);
            let looker = cloud(&mut dice, 2, 100_000.0, 1.0);
            let ends = [looker[0].centre, looker[1].centre];
            let more_m = f64::from(round) * 50.0;
            let found = numbers(|each| index.near(ends, more_m, T, each));
            let in_range = |row: &&RangeRow| {
                let away = ends.map(|end| row.centre.delta_m(end, T).length());
                away[0].min(away[1]) <= row.band.tear_down_r_m() + more_m
            };
            let missed = rows.iter().filter(in_range);
            let missed = missed.filter(|row| found.binary_search(&row.number).is_err());
            assert_eq!(missed.count(), 0, "round {round}");
            assert!(found.len() < 1_500, "round {round}: {} rows", found.len());
        }
    }

    /// ★ Rows come and go one by one, and a look finds who is there then. Example: ships park at a planet and leave it, some hundreds in a
    /// day, and the index of the ones that stand is never made anew.
    #[test]
    fn rows_come_and_go_and_a_look_finds_who_is_there() {
        let mut dice = SplitMix64::new(7);
        let mut index = RangeIndex::default();
        assert!(index.is_empty());
        assert_eq!(
            numbers(|each| index.all(each)),
            [0_u32; 0],
            "an empty index"
        );
        let rows = cloud(&mut dice, 1_000, 50_000.0, 4_000.0);
        let end = at(DVec3::new(9_000.0, -3_000.0, 500.0));
        let ends = [end, end];
        let near = |rows: &[RangeRow]| -> Vec<u32> {
            let away_m = |row: &RangeRow| row.centre.delta_m(end, T).length();
            let near = rows.iter().filter(|r| away_m(r) <= r.band.tear_down_r_m());
            near.map(|row| row.number).collect()
        };
        let mut here: Vec<RangeRow> = Vec::new();
        for (k, row) in rows.iter().enumerate() {
            index.insert(*row, T);
            here.push(*row);
            if k % 3 == 2 {
                let gone = here.remove(dice.range_u64(0, here.len() as u64) as usize);
                assert!(index.remove(gone, T), "it was there");
                assert!(!index.remove(gone, T), "it is not there any more");
            }
            let found = numbers(|each| index.near(ends, 0.0, T, each));
            let missed = near(&here);
            let missed = missed.iter().filter(|n| found.binary_search(n).is_err());
            assert_eq!(missed.count(), 0, "behind the row {k}");
        }
        let mut all: Vec<u32> = here.iter().map(|row| row.number).collect();
        all.sort_unstable();
        assert_eq!(numbers(|each| index.all(each)), all, "each row once");
        assert!(!index.is_empty());
        assert_eq!(format!("{index:?}"), "RangeIndex(667 rows)");
    }

    /// ★ G-RANGE-ANY-COUNT: AN INDEX THAT WAS BUILT OF ANY COUNT OF ROWS TAKES EACH ONE OUT AND IN AGAIN (written behind an outside reader's point about the index of a realm's children:
    /// `rstar` 0.13.0 with its own small nodes built a tree with leaves on two levels for 49 to 55 things, and the next one that went in stopped the program. With nodes of [`WIDE`] rows no count does
    /// that). Example: fifty ships stand in a star system. One after the other takes off and lands elsewhere.
    #[test]
    fn g_range_any_count_of_rows_takes_each_one_out_and_in_again() {
        let mut dice = SplitMix64::new(0xF817);
        let counts = (1..=300)
            .chain((1_000..=1_100).step_by(9))
            .chain([2_050, 8_190, 8_193]);
        for count in counts {
            let rows = cloud(&mut dice, count, 50_000.0, 100.0);
            let mut index = RangeIndex::build(rows.iter().copied(), |_| 0.0, T);
            let goes = rows.iter().step_by(1 + count as usize / 40);
            for (old, new) in goes.zip(cloud(&mut dice, count, 50_000.0, 100.0)) {
                assert!(index.remove(*old, T), "{count}");
                let new = RangeRow {
                    number: old.number,
                    ..new
                };
                index.insert(new, T);
                let found = numbers(|each| index.near([new.centre; 2], 0.0, T, each));
                assert!(found.contains(&new.number), "{count}");
            }
            assert_eq!(index.len(), count as usize);
        }
    }

    /// ★ In the galaxy's own ruler too: at 10¹⁸ m from its middle a metre is less than a float can tell, and a look misses nobody.
    #[test]
    fn a_look_misses_nobody_at_the_size_of_a_galaxy() {
        let tier = Tier::Galaxy;
        let far = DVec3::new(1.0e18, -7.0e17, 3.0e16);
        let origin = LatticePos::from_metres(far, tier);
        let band = AoiConfig::for_velocity_safe(5_000.0, 1.0, 2.0, 0.0, 0.05, 0, 0.0);
        let band = band.expect("a live band");
        let row = |number: u32| RangeRow {
            number,
            centre: origin.translated(DVec3::X * 100.0 * f64::from(number), tier),
            vel: DVec3::ZERO,
            band,
        };
        let index = RangeIndex::build((0..1_000).map(row), |_| 0.0, tier);
        let ends = [origin, origin.translated(DVec3::X * 40_000.0, tier)];
        let found = numbers(|each| index.near(ends, 0.0, tier, each));
        let in_range = |n: &u32| {
            let away = ends.map(|end| row(*n).centre.delta_m(end, tier).length());
            away[0].min(away[1]) <= 10_000.0
        };
        let missed = (0..1_000).filter(in_range);
        let missed = missed.filter(|n| found.binary_search(n).is_err());
        assert_eq!(missed.count(), 0);
        assert!(found.len() < 1_000, "and it passes over the others");
    }

    /// ★ THE ROUNDING IS COUNTED: a look from the very edge of a row's reach finds it, however far from the middle of the realm the two are.
    /// The boxes are made of floats, and at 10¹⁸ m one step of a float is 128 m. Example: a pilot comes to exactly 10 km from a star system
    /// at the rim of the galaxy, and the galaxy asks for it in that tick.
    #[test]
    fn a_look_from_the_very_edge_finds_the_row() {
        let mut dice = SplitMix64::new(0xed9e);
        let mut unit = || (dice.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
        let ways = [
            DVec3::X,
            DVec3::NEG_X,
            DVec3::Y,
            DVec3::NEG_Y,
            DVec3::Z,
            DVec3::NEG_Z,
        ];
        for (tier, wide_m) in [
            (Tier::Fine, 1.0e5),
            (Tier::Fine, 1.0e11),
            (Tier::Galaxy, 1.0e18),
        ] {
            for round in 0..100 {
                let place = DVec3::new(unit(), unit(), unit()) * 2.0 - DVec3::ONE;
                let centre = LatticePos::from_metres(place * wide_m, tier);
                let in_m = 5_000.0 * (0.5 + unit());
                let band = AoiConfig::for_velocity_safe(in_m, 1.0, 2.0, 0.0, 0.05, 0, 0.0);
                let band = band.expect("a live band");
                // (Forty rows at one place: each node's box is this place and its reach.)
                let rows = (0..40).map(|number| RangeRow {
                    number,
                    centre,
                    vel: DVec3::ZERO,
                    band,
                });
                let index = RangeIndex::build(rows, |_| 0.0, tier);
                for way in ways {
                    let end = centre.translated(way * 3.0 * in_m * (1.0 + unit()), tier);
                    let away_m = centre.delta_m(end, tier).length();
                    let more_m = away_m - band.tear_down_r_m();
                    let found = numbers(|each| index.near([end, end], more_m, tier, each));
                    assert_eq!(found.len(), 40, "{tier:?}, round {round}, {way}");
                }
            }
        }
    }

    /// A row has no node under it, and a node is no row.
    #[test]
    fn a_row_and_a_node_are_two_things() {
        let index = RangeIndex::build((0..100).map(|k| row(k, DVec3::ZERO, 1.0)), |_| 1.0, T);
        let node = &index.tree.root().children()[0];
        assert!(row_of(node).is_none());
        let inner = inner_of(node).expect("a hundred rows have a node over them");
        let row = &inner.children()[0];
        assert!(inner_of(row).is_none());
        assert_eq!(row_of(row).map(|row| row.vel), Some(DVec3::ZERO));
    }
}
