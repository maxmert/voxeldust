//! ★ THE CELLS UNDER THE REALM'S BODIES ARE READ ONCE (F8-17a, rule (f); ruling PH83; the step 1 plan's §3.127; D-PHYS-1
//! (xxxxxxxxxx)).
//!
//! WHY. The ground under a body is a curve between sixteen cells of one metre, and it is read at fifteen places under the body's
//! footprint. A walker's step reads four to six such floors: some 1 200 cells, of which about twenty-five are different ones. A cell
//! costs 0.2 us, and near a river 2 to 4 (RUN). So some 250 people who walked took up a planet's whole tick, and some 25 along a
//! river.
//!
//! WHAT IS KEPT. The height of each cell that somebody read, and what the finest ground is there ([`Finest`]), in squares of eight by eight
//! cells. The curve between them is computed at each read as before, from the same heights, so each read gives the number that it
//! gave before, to the bit. At most [`SQUARES`] squares are kept. Where a new one needs a place, the first one goes that nobody read
//! since the last time round (the clock's rule), so the ground of somebody who stands still stays. (When the table is full for the
//! first time each square was read since, so the oldest ones go, once.)
//!
//! WHEN A CELL IS READ AGAIN. When a tile near its square came, went or was made again ([`Held::changed_since`]): as near as any ground that is held can read
//! that tile ([`Held::reach_m`]; ★ a creek that opens into a wide river reads the far bank of that river, rule (w)).
//!
//! ★ THE READ STAYS THE SPECIFICATION: a debug build reads each kept cell again and compares the two.
//!
//! **Example.** Two hundred people stand on a market place beside a river. At each tick all of them read the ground under their
//! feet, and nobody computes a cell a second time. A pilot flies past at 1 km/s, and the tiles under the ship come and go: the market's
//! cells stay.

use vd_core::collections::DetHashMap;
use vd_seed::bend::{AmongCells, Face};
use vd_terrain::fine::l1::TileKey;

use crate::body_ground::Held;

/// A square's side as a power of two, and in cells.
const SIDE_BITS: i32 = 3;
const SIDE: i32 = 1 << SIDE_BITS;
const CELLS: usize = (SIDE * SIDE) as usize;

/// How many squares are kept at most, 4.7 MB. A walker stands on one to four of them.
const SQUARES: usize = 8_192;

/// A square of cells: its face, and its place there in sides of a square (under nought past the face's edge).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Square {
    face: Face,
    at: (i32, i32),
}

impl Square {
    /// The square of a cell, and the cell's place in it.
    fn of(face: Face, (i, j): (i32, i32)) -> (Square, usize) {
        let at = (i >> SIDE_BITS, j >> SIDE_BITS);
        let place = ((j & (SIDE - 1)) << SIDE_BITS) | (i & (SIDE - 1));
        (Square { face, at }, place as usize)
    }

    /// Its name as one number. (A face has at most 2³⁰ cells along an edge, so 28 bits name a square's place there.)
    fn name(self) -> u64 {
        let part = |v: i32| u64::from(v as u32 & 0x0FFF_FFFF);
        (u64::from(self.face.index()) << 56) | (part(self.at.0) << 28) | part(self.at.1)
    }

    /// Whether a cell of the square can read `tile`, which is `side` cells wide and is read from `reach` cells away, on a body with `n0` cells along a face's
    /// edge. (Past a face's edge the ground of the next face is read, so a square near an edge reads any tile of another face.)
    fn reads(self, tile: TileKey, (side, reach): (i64, i64), n0: u32) -> bool {
        let cells = |v: i32| {
            let first = i64::from(v) << SIDE_BITS;
            (first, first + i64::from(SIDE))
        };
        let ((i0, i1), (j0, j1)) = (cells(self.at.0), cells(self.at.1));
        if self.face == tile.face {
            let near = |t: i32, first: i64, end: i64| {
                let start = i64::from(t) * side;
                (first < start + side + reach) & (end > start - reach)
            };
            return near(tile.tx, i0, i1) & near(tile.ty, j0, j1);
        }
        let end = i64::from(n0) - reach;
        (i0 < reach) | (j0 < reach) | (i1 > end) | (j1 > end)
    }
}

/// ★ WHAT THE FINEST GROUND IS IN A CELL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finest {
    /// It does not answer: a coarser ground stands there.
    Away,
    /// It answers, and a tile that its rivers read is not here ([`vd_terrain::fine::read::FineBook::rivers_under`]): the ground moves when that one comes.
    Open,
    /// It answers, and no tile that comes moves it.
    Whole,
}

/// What is known of a square's cells: a height that is no number where nobody read it, and what the finest ground is there.
struct Known {
    heights: [f64; CELLS],
    finest: [Option<Finest>; CELLS],
}

const NOTHING: Known = Known {
    heights: [f64::NAN; CELLS],
    finest: [None; CELLS],
};

/// ★ The cells that were read (see the module's head).
pub struct Cells {
    /// How many squares are kept at most.
    most: usize,
    /// How many changes of the ground were heard.
    heard: u64,
    /// The place of each square, by its name.
    places: DetHashMap<u64, usize>,
    squares: Vec<Square>,
    known: Vec<Known>,
    /// Whether somebody read the square since the hand went past.
    is_read: Vec<bool>,
    hand: usize,
    /// The places that were read last, one for each of four neighbouring squares: as a rule the next cell lies in one of them.
    last: [usize; 4],
    /// How many cells were asked of the ground so far: their heights, and what the finest ground is there (a reading).
    computed: u64,
}

impl Default for Cells {
    fn default() -> Cells {
        Cells::of(SQUARES)
    }
}

impl Cells {
    /// A table of at most `most` squares.
    #[must_use]
    pub fn of(most: usize) -> Cells {
        Cells {
            most,
            heard: 0,
            places: DetHashMap::default(),
            squares: Vec::new(),
            // (All of it at once: a table that grows would copy megabytes on a tick. What nobody reads takes no memory.)
            known: Vec::with_capacity(most),
            is_read: Vec::new(),
            hand: 0,
            last: [0; 4],
            computed: 0,
        }
    }

    /// How many cells were asked of the ground so far: their heights, and what the finest ground is there (a reading).
    #[must_use]
    pub fn computed(&self) -> u64 {
        self.computed
    }

    /// ★ What the realm's ground became since the last call: the cells near each tile that changed are not known any more.
    pub fn hears(&mut self, held: &Held, n0: u32) {
        if held.count() == self.heard {
            return;
        }
        match held.changed_since(self.heard) {
            Some(changed) => {
                let reach = held.reach_m();
                for (level, tile) in changed {
                    let side = held.book(level).side() as i64;
                    self.forgets(tile, (side << level.rung(), reach), n0);
                }
            }
            None => *self = Cells::of(self.most),
        }
        self.heard = held.count();
    }

    /// The cells that can read a tile of `side` cells from `reach` cells away are not known any more.
    fn forgets(&mut self, tile: TileKey, (side, reach): (i64, i64), n0: u32) {
        for (square, known) in self.squares.iter().zip(&mut self.known) {
            if square.reads(tile, (side, reach), n0) {
                *known = NOTHING;
            }
        }
    }

    /// ★ THE HEIGHTS OF THE SIXTEEN CELLS round a direction, row by row: `compute` gives the height of one that is not known. None where
    /// one of them has none.
    pub fn heights(
        &mut self,
        among: &AmongCells,
        compute: &mut dyn FnMut((i32, i32)) -> Option<f64>,
    ) -> Option<[f64; 16]> {
        let mut heights = [0.0; 16];
        for (height, cell) in heights.iter_mut().zip(among.cells()) {
            let (known, k) = self.at(among.face, cell);
            if known.heights[k].is_nan() {
                known.heights[k] = compute(cell)?;
                *height = known.heights[k];
                self.computed += 1;
            } else {
                *height = known.heights[k];
                debug_assert_eq!(
                    compute(cell).map(f64::to_bits),
                    Some(height.to_bits()),
                    "a kept cell is the ground's: {:?} {cell:?}",
                    among.face
                );
            }
        }
        Some(heights)
    }

    /// What the finest ground is in a cell: `ask` says it of one that is not known.
    pub fn finest(
        &mut self,
        face: Face,
        cell: (i32, i32),
        ask: &mut dyn FnMut() -> Finest,
    ) -> Finest {
        let (known, k) = self.at(face, cell);
        if let Some(finest) = known.finest[k] {
            debug_assert_eq!(
                ask(),
                finest,
                "a kept cell is the ground's: {face:?} {cell:?}"
            );
            return finest;
        }
        let finest = ask();
        known.finest[k] = Some(finest);
        self.computed += 1;
        finest
    }

    /// What is known of a cell's square, and the cell's place in it.
    fn at(&mut self, face: Face, cell: (i32, i32)) -> (&mut Known, usize) {
        let (square, k) = Square::of(face, cell);
        let of_four = ((square.at.0 & 1) | ((square.at.1 & 1) << 1)) as usize;
        let mut place = self.last[of_four];
        if self.squares.get(place) != Some(&square) {
            let known = self.places.get(&square.name()).copied();
            place = known.unwrap_or_else(|| self.takes_a_place(square));
            self.last[of_four] = place;
        }
        self.is_read[place] = true;
        (&mut self.known[place], k)
    }

    /// A new square takes a place: a free one, or the first one behind the hand that nobody read since the hand went past.
    fn takes_a_place(&mut self, square: Square) -> usize {
        let place = if self.squares.len() < self.most {
            self.squares.push(square);
            self.known.push(NOTHING);
            self.is_read.push(true);
            self.squares.len() - 1
        } else {
            while std::mem::take(&mut self.is_read[self.hand]) {
                self.hand = (self.hand + 1) % self.most;
            }
            let place = self.hand;
            self.hand = (self.hand + 1) % self.most;
            self.places.remove(&self.squares[place].name());
            self.squares[place] = square;
            self.known[place] = NOTHING;
            place
        };
        self.places.insert(square.name(), place);
        place
    }
}
