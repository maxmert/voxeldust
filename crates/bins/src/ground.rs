//! ★ THE REALM'S GROUND, AS ITS SHARD HOLDS IT (ruling B81 Q6, built 2026-10-13): the [`vd_sim::stub::stand::Ground`] a
//! body's shard injects, so the realm stands its parked children on the ground every client draws there — the finished
//! tiles that the shard holds for its bodies ([`crate::body_ground`]), and the coarser ground (the artifact's rows and
//! their octaves) where it holds none. The read is the one the client's chunks make
//! (`vd_terrain::height::height_field_m` at rung 0), so a hull stands on the surface the player sees under it.
//!
//! ★ THE FINAL GROUND (ruling PH22, 2026-12-13; amends B81 Q6's first stand): the ground states where its answer is
//! final ([`vd_sim::stub::stand::Ground::final_at`]) — the 16 m tile answers there, or the body has no fine level.
//! Where only the 128 m tile or the rows answer, a parked child and a walker born at login wait. MEASURED (the step 1
//! plan's §3.26): the rows with their octaves stood ~420 m over the node's row at the first window session's stand, and
//! a body stood on them moved 301 m at the median when the fine ground came. ★ Where a finer tile can never be made,
//! the coarser ground is the final one (F8-15d; such a hull waited for ever before).
//!
//! **Example.** Hull 15's berth over the home planet: at boot the shard holds no fine tile, so the hull waits at its
//! berth; the realm keeps the patches under it ([`vd_sim::stub::stand::Ground::keep`], 2026-11-23), the shard reads their
//! tiles back from the store (or solves them) with or without a viewer, the tiles join the book, their patches change,
//! and when the 16 m tile is held the hull stands on it (or falls onto it) once.
//!
//! ★ THE WORD OF A PATCH (F8-15d): each patch says which ground stands there, a digest of its tile's record, so a crate
//! that rests knows whether the tile that came back is the one it rests on ([`vd_sim::stub::stand::Patch`]).
//!
//! ★ AND THE FAR BANK OF A RIVER IS A PART OF THE GROUND (F8-17a, rule (w); the step 1 plan's §3.127): a river's bed is cut under the lower one of its two
//! banks, and at a creek's mouth one of them can lie in the next tile. So that tile belongs to the final ground too, a floor waits for it where it is on its way,
//! and a body at rest knows it. (A ship at such a mouth stood ten metres over the bed that everybody saw, for good. An independent reader found it; RUN.)
//!
//! ★ EACH CELL IS READ ONCE (F8-17a, rule (f); the step 1 plan's §3.127): the heights of the cells under the realm's bodies are
//! kept until the ground near them changes ([`cells`]).
//!
//! ★ AND NOT AT ALL UNDER A BODY THAT IS OVER ALL OF THEM (rule (k)): the ground says that it stands under a body where the body is over the
//! highest ground of the whole planet, or where what is held round it lets no floor reach it: the samples of a fine tile
//! ([`vd_terrain::height::ceiling_m`]), or the coarse rows and the most that their noise lifts them ([`vd_terrain::height::rows_ceiling_m`]).
//! So a hundred ships in orbit cost their planet's tick nothing. (Each one read two floors a tick of the rows with their noise, 0.14 ms: a
//! hundred of them 14 ms. RUN.)

use std::cell::OnceCell;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use vd_core::glam::DVec3;
use vd_seed::bend::{
    AmongCells, Face, among_cells, catmull_rom, cell_centre, cell_stencil, face_coords, face_of,
    unbend,
};
use vd_seed::ladder::index_of;
use vd_terrain::BodyDefinition;
use vd_terrain::artifact::{Artifact, ZField};
use vd_terrain::chunk::CHUNK_EDGE;
use vd_terrain::fine::l1::TileKey;
use vd_terrain::fine::level::FineLevel;
use vd_terrain::fine::read::FineBook;
use vd_terrain::fine::read::{FineField, FineZ};
use vd_terrain::height::{ceiling_m, height_field_m, rows_ceiling_m};
use vd_terrain::macro_lattice::MacroLattice;

use crate::body_ground::{BodyGround, Held};
use crate::fine_source::LKey;
use vd_sim::stub::stand::Patch;

mod cells;

use cells::{Cells, Finest};

/// How far over the highest ground that the coarse rows allow, of the whole body or round a place, a height must stand for the ground to say that it
/// is under it, metres. No cell of one metre stands over that highest ground, and the floor is a curve between such cells, which passes the
/// highest one by at most 9/32 of what they differ by. So these metres are a wall of 35 m between two cells.
const OVER_ALL_M: f64 = 10.0;

/// ★ ONE BODY'S GROUND: its artifact, and the tiles that its shard holds for the realm's bodies where the fine levels
/// apply.
pub struct ShardGround {
    body: BodyDefinition,
    artifact: Arc<Artifact>,
    fine: Option<Arc<BodyGround>>,
    /// The lattice of the coarse rows; `None` on a body that has none.
    lattice: Option<MacroLattice>,
    /// ★ The cells that somebody read.
    cells: Mutex<Cells>,
}

impl ShardGround {
    /// The ground of `body` over its `artifact`, with its bodies' tiles where the fine levels apply (`None` on a dry
    /// body: its artifact's ground alone).
    #[must_use]
    pub fn new(
        body: BodyDefinition,
        artifact: Arc<Artifact>,
        fine: Option<Arc<BodyGround>>,
    ) -> ShardGround {
        ShardGround {
            lattice: body.macro_lattice(),
            body,
            artifact,
            fine,
            cells: Mutex::default(),
        }
    }

    /// ★ The ground whose table keeps `most` squares of cells at most (a test's own).
    #[cfg(test)]
    pub(crate) fn keeping(self, most: usize) -> ShardGround {
        ShardGround {
            cells: Mutex::new(Cells::of(most)),
            ..self
        }
    }

    /// How many cells were asked of the ground so far ([`cells`]; a reading).
    #[must_use]
    pub fn computed(&self) -> u64 {
        self.table().computed()
    }

    fn table(&self) -> MutexGuard<'_, Cells> {
        self.cells.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// ★ The cells that somebody read, and the ground as it stands now, of which they heard. (The table is taken first: so the ground is
    /// never an older one than the table's.)
    fn opened(&self) -> (MutexGuard<'_, Cells>, Option<Held>) {
        let mut cells = self.table();
        let held = self.fine.as_ref().map(|fine| fine.now());
        if let Some(held) = &held {
            cells.hears(held, self.body.ladder().cells_per_edge(0));
        }
        (cells, held)
    }

    /// The rung-0 cell under a direction: its face and its indices along the face's two axes.
    fn cell0(&self, dir: [f64; 3]) -> (Face, i32, i32) {
        let face = face_of(dir);
        let (t, s) = face_coords(face, dir);
        let n0 = self.body.ladder().cells_per_edge(0);
        (face, index_of(unbend(t), n0), index_of(unbend(s), n0))
    }
}

/// A tile of a level as an opaque patch id: its level, its face, then its two indices.
pub(crate) fn patch_id((level, key): LKey) -> u64 {
    (u64::from(level.id()) << 61)
        | (u64::from(key.face.index()) << 58)
        | ((u64::from(key.tx as u32) & 0x1FFF_FFFF) << 29)
        | (u64::from(key.ty as u32) & 0x1FFF_FFFF)
}

/// The tile a patch id names ([`patch_id`] read back); `None` for an id no level or face holds.
pub(crate) fn key_of(id: u64) -> Option<LKey> {
    Some((
        FineLevel::from_id((id >> 61) as u8)?,
        TileKey {
            face: Face::from_index(((id >> 58) & 0x7) as u8)?,
            tx: ((id >> 29) & 0x1FFF_FFFF) as i32,
            ty: (id & 0x1FFF_FFFF) as i32,
        },
    ))
}

/// A square of cells of one metre on a face: its first cell, and how many cells it is wide.
type Square = (Face, (i32, i32), i32);

/// ★ THE TILES THAT THE FINAL GROUND IN A SQUARE OF CELLS IS READ FROM (ruling PH22; F8-17a, rule (t); the step 1 plan's §3.127): those of the 16 m level. A cell that reads one of
/// these that can never be made is answered by the 128 m level for good, whatever comes beside that one; so it needs the tiles of that level, and where one of
/// those can never be made either the coarse rows answer it.
///
/// ★ And those that the rivers of the level that answers read there (rule (w)): the ones in which their banks lie. (Where one of these can never be made the bed is cut under the ground
/// of the cell itself, for good.)
///
/// ★ The tiles that can never be made are among them: the bodies' book knows that of a tile for as long as somebody needs it, so a ship that let one go would
/// ask for it for ever.
fn needs_of(held: &Held, (face, first, side): Square, needs: &mut BTreeSet<LKey>) {
    let is_never = |key: &LKey| held.never().contains(key);
    for level in [FineLevel::L2, FineLevel::L1] {
        let tiles = held.book(level).tiles_under(face, 0, first, side);
        let tiles = tiles.into_iter().map(|tile| (level, tile));
        let tiles: Vec<LKey> = tiles.collect();
        if !tiles.iter().any(is_never) {
            needs.extend(tiles);
            let rivers = held.book(level).rivers_under(face, first, side);
            needs.extend(rivers.into_iter().map(|tile| (level, tile)));
            return;
        }
        if side > 1 {
            for k in 0..side * side {
                let cell = (first.0 + k % side, first.1 + k / side);
                needs_of(held, (face, cell, 1), needs);
            }
            return;
        }
        needs.extend(tiles.into_iter().filter(is_never));
    }
}

/// Whether nobody has to wait for any of these tiles: each one is here, or it can never be made.
fn is_here(held: &Held, needs: &BTreeSet<LKey>) -> bool {
    let is_here = |key: &LKey| held.book(key.0).holds(key.1) | held.never().contains(key);
    needs.iter().all(is_here)
}

impl ShardGround {
    /// ★ THE FINEST GROUND HELD (ruling B95), as two fields: the 16 m tiles over the 128 m ones, and the 128 m ones
    /// alone. A missing tile answers nothing, and the next coarser ground stands. No field for a body with no fine
    /// level.
    fn fine_fields(&self, held: Option<&Held>) -> Vec<FineField> {
        let books = held.into_iter().map(|held| held.books().clone());
        let fields = books.flat_map(|[base, finer]| {
            [Some(finer), None].map(|finer| FineField {
                inner: Arc::clone(&self.artifact) as Arc<dyn ZField + Send + Sync>,
                book: Arc::clone(&base),
                finer,
            })
        });
        fields.collect()
    }

    /// ★ ONE CELL'S GROUND (today's read before the cure's part A): the height of the rung-0 cell `d` falls in — the
    /// finest ground held there, one height a cell.
    fn cell_m(&self, fields: &[FineField], d: [f64; 3]) -> Option<f64> {
        let mut fine = fields
            .iter()
            .filter_map(|field| height_field_m(&self.body, field, d, 0));
        fine.next()
            .or_else(|| height_field_m(&self.body, &*self.artifact, d, 0))
    }

    /// What the 16 m tiles are for the rung-0 cell that `d` falls in.
    fn finest(&self, finer: &FineBook, d: [f64; 3]) -> Finest {
        let (face, i, j) = self.cell0(d);
        if !matches!(finer.z(face, 0, 0, i, j), FineZ::Held(_)) {
            return Finest::Away;
        }
        if finer.any_river_under(face, (i, j), 1, &mut |tile| !finer.holds(tile)) {
            Finest::Open
        } else {
            Finest::Whole
        }
    }

    /// ★ WHETHER THE GROUND THAT ANSWERS IN THE CELL OF `d` IS THE FINAL ONE (ruling PH22): no later tile moves it.
    fn is_final(&self, held: &Held, d: [f64; 3]) -> bool {
        let (face, i, j) = self.cell0(d);
        let mut needs = BTreeSet::new();
        needs_of(held, (face, (i, j), 1), &mut needs);
        is_here(held, &needs)
    }

    /// ★ WHETHER A FINER GROUND THAN THE ONE THAT ANSWERS IN THE CELL OF `d` IS ON ITS WAY (rule W): the first tile
    /// that the 16 m level lacks there, or, where that one must be made, the first one that the 128 m level lacks; ★ or one that the rivers of the level that answers read there (rule (w)).
    fn cell_comes(&self, held: &Held, d: [f64; 3]) -> bool {
        let (face, i, j) = self.cell0(d);
        let [base, finer] = held.books();
        for book in [finer, base] {
            let mut comes = |tile| held.coming().contains(&(book.level(), tile));
            match book.z(face, 0, 0, i, j) {
                FineZ::Held(_) => return book.any_river_under(face, (i, j), 1, &mut comes),
                FineZ::Missing(tile) if comes(tile) => return true,
                FineZ::Missing(_) | FineZ::Outside => {}
            }
        }
        false
    }

    /// ★ HOW HIGH ANY FLOOR ROUND A PLACE CAN STAND (rule (k)), metres from the centre, by the ground that answers there: the finest tile that is held,
    /// else the coarse rows. `None` where it is not known: beside an edge of a tile or of a face, and where a finer ground is on its way (a body
    /// that needs it waits for it, rule W).
    fn ceiling_m(&self, held: Option<&Held>, among: &AmongCells) -> Option<f64> {
        let (face, cell) = (among.face, among.cell);
        for level in [FineLevel::L2, FineLevel::L1] {
            let Some(held) = held else { break };
            let (tile, ceiling) = ceiling_m(&self.body, held.book(level), face, cell)?;
            if ceiling.is_some() | held.coming().contains(&(level, tile)) {
                return ceiling;
            }
        }
        let rows_m = rows_ceiling_m(
            &self.body,
            &self.artifact,
            self.lattice.as_ref()?,
            face,
            cell,
        )?;
        Some(rows_m + OVER_ALL_M)
    }

    /// ★ WHETHER ANY TILE THAT A FLOOR READS IS ON ITS WAY (rule (f)): only then each of its cells is asked whether it waits for one. Some tile is on its way in most ticks of a planet
    /// with players, and as a rule none of them is here. So this is asked once for the square that holds all cells of the floor. (Cell by cell, a cell that nobody read yet cost twice as
    /// much while any tile on the planet was on its way, and a known one a third more: RUN.) Past an edge of the face the cells are asked.
    fn may_wait(&self, held: &Held, among: &[AmongCells]) -> bool {
        let n0 = self.body.ladder().cells_per_edge(0) as i32;
        let Some(one) = among.first() else {
            return false;
        };
        let (mut first, mut last) = (one.cell, one.cell);
        for among in among {
            first = (first.0.min(among.cell.0), first.1.min(among.cell.1));
            last = (last.0.max(among.cell.0), last.1.max(among.cell.1));
        }
        // (The curve reads the cells from one before to two behind.)
        let first = (first.0 - 1, first.1 - 1);
        let side = 3 + (last.0 - first.0).max(last.1 - first.1);
        let is_on = |first: i32| (first >= 0) & (first + side <= n0);
        if among.iter().any(|among| among.face != one.face) | !(is_on(first.0) & is_on(first.1)) {
            return true;
        }
        [FineLevel::L2, FineLevel::L1].into_iter().any(|level| {
            let book = held.book(level);
            let mut comes = |tile| held.coming().contains(&(level, tile));
            let tiles = book.tiles_under(one.face, 0, first, side);
            tiles.into_iter().any(&mut comes)
                || book.any_river_under(one.face, first, side, &mut comes)
        })
    }

    /// ★ THE SQUARES OF CELLS that the curve between the cells reads round a direction, each on the face that holds it, by its first cell and its side: the four by four
    /// cells; and past a face's edge each of them by itself, on its own face.
    fn squares(&self, among: &AmongCells) -> Vec<Square> {
        let n0 = self.body.ladder().cells_per_edge(0);
        let first = (among.cell.0 - 1, among.cell.1 - 1);
        let is_on = |cell: i32| (cell >= 0) & (cell + 3 < n0 as i32);
        if is_on(first.0) & is_on(first.1) {
            return vec![(among.face, first, 4)];
        }
        let each = among.cells().map(|cell| {
            let (face, i, j) = self.cell0(cell_centre(among.face, cell, n0));
            (face, (i, j), 1)
        });
        each.to_vec()
    }

    /// ★ THE GROUND ALONG `dir` WITH NO CELL KEPT, as it was read before (F8-17a): the radius, whether a finer ground is on its way for a
    /// body whose lowest point stands `low_m` from the centre, and whether it is final. The specification of the reads below.
    pub(crate) fn plainly(&self, dir: DVec3, low_m: f64) -> (Option<f64>, bool, bool) {
        let n0 = self.body.ladder().cells_per_edge(0);
        let held = self.fine.as_ref().map(|fine| (fine.now(), fine.top_m()));
        let fields = self.fine_fields(held.as_ref().map(|(held, _)| held));
        let radius =
            vd_seed::bend::between_cells(dir.to_array(), n0, &mut |d| self.cell_m(&fields, d));
        let cells = cell_stencil(dir.to_array(), n0).dirs;
        let comes = held.as_ref().is_some_and(|(held, top_m)| {
            (low_m <= *top_m) && cells.iter().any(|d| self.cell_comes(held, *d))
        });
        let is_final = held.is_none_or(|(held, _)| cells.iter().all(|d| self.is_final(&held, *d)));
        (radius, comes, is_final)
    }
}

impl vd_sim::stub::stand::Ground for ShardGround {
    /// ★ THE FLOOR BETWEEN THE CELLS (the physics track's cure of S1.6's downhill defect, part A; the step 1 plan's
    /// §3.25): the Catmull–Rom curve over the 4 × 4 cells round `dir` (`vd_seed::bend::between_cells`), each cell its own
    /// finest ground ([`Self::cell_m`]) — never one height a cell, a staircase.
    fn radius_m(&self, dir: DVec3) -> Option<f64> {
        self.read(dir, f64::INFINITY).0
    }

    /// ★ THE FLOOR, AND WHETHER A FINER ONE IS ON ITS WAY (rule W): one of the sixteen cells that the read takes has a
    /// finer tile that the shard reads back from its store now. What stands and what comes are read at one instant.
    fn read(&self, dir: DVec3, low_m: f64) -> (Option<f64>, bool) {
        self.highest(&[dir], low_m)
    }

    /// ★ ONE FLOOR (F8-17a, rule (f)): the reads along `dirs` at one instant, each cell under the body read once ([`cells`]).
    fn highest(&self, dirs: &[DVec3], low_m: f64) -> (Option<f64>, bool) {
        let n0 = self.body.ladder().cells_per_edge(0);
        let (mut cells, held) = self.opened();
        let among = dirs.iter().map(|dir| among_cells(dir.to_array(), n0));
        let among: Vec<AmongCells> = among.collect();
        let is_low = self.fine.as_ref().is_some_and(|fine| low_m <= fine.top_m());
        let waits = held
            .as_ref()
            .filter(|held| is_low & !held.coming().is_empty())
            .filter(|held| self.may_wait(held, &among));
        let fields = OnceCell::new();
        let (mut highest, mut comes) = (f64::NEG_INFINITY, false);
        for among in &among {
            let centre = |cell| cell_centre(among.face, cell, n0);
            // (Where the finest ground is whole nothing is on its way, so that is asked first: it is known as a rule.)
            comes |= waits.is_some_and(|held| {
                let finer = held.book(FineLevel::L2);
                among.cells().into_iter().any(|cell| {
                    let mut finest = || self.finest(finer, centre(cell));
                    (cells.finest(among.face, cell, &mut finest) != Finest::Whole)
                        && self.cell_comes(held, centre(cell))
                })
            });
            let heights = cells.heights(among, &mut |cell| {
                let fields = fields.get_or_init(|| self.fine_fields(held.as_ref()));
                self.cell_m(fields, centre(cell))
            });
            let Some(heights) = heights else {
                return (None, comes);
            };
            highest = highest.max(catmull_rom(&heights, among.ta, among.tb));
        }
        (Some(highest), comes)
    }

    /// ★ WHETHER THE GROUND STANDS UNDER A BODY (rule (k)): along each of `dirs` the body is over all that the ground there allows
    /// ([`Self::ceiling_m`]). One that is over the highest ground that a fine level can have on the whole planet is so at once, also where such a
    /// ground is on its way. No cell is read. ★ THE READ STAYS THE SPECIFICATION: a debug build reads the floor along the first direction all the
    /// same, and compares.
    fn is_under(&self, dirs: &mut dyn Iterator<Item = DVec3>, top_m: f64) -> bool {
        let fine = self.fine.as_ref();
        if fine.is_some_and(|fine| top_m > fine.top_m() + OVER_ALL_M) {
            return true;
        }
        let held = fine.map(|fine| fine.now());
        let n0 = self.body.ladder().cells_per_edge(0);
        let mut is_first = true;
        for dir in dirs {
            let among = among_cells(dir.to_array(), n0);
            let ceiling_m = self.ceiling_m(held.as_ref(), &among);
            if ceiling_m.is_none_or(|ceiling_m| ceiling_m >= top_m) {
                return false;
            }
            debug_assert!(
                !std::mem::take(&mut is_first) || {
                    let (floor_m, comes, _) = self.plainly(dir, top_m);
                    floor_m.is_some_and(|floor_m| floor_m < top_m) & !comes
                },
                "no floor stands over its ceiling: {among:?} {ceiling_m:?} {top_m}"
            );
        }
        true
    }

    /// The patches of the sixteen cells the read takes, each once, with the word of the ground that is held there.
    fn patches(&self, dir: DVec3) -> Vec<Patch> {
        self.patches_under(&[dir])
    }

    /// ★ THE TILES THAT THE READS OF A FOOTPRINT DEPEND ON, over the chunk of each cell: where the 16 m tiles answer, those alone — the 128 m ground
    /// under them can come and go, and nothing changes there (F8-15d) — else the tiles of both levels; ★ and the ones that the rivers there read (rule (w)). ★ Each chunk, and each of a level's
    /// cells, is asked once (F8-17a, rule (t)): a ship that comes to rest reads 240 cells of at most a few chunks. (Cell by cell it was 58 µs a ship, and 330 beside rivers. RUN.)
    fn patches_under(&self, dirs: &[DVec3]) -> Vec<Patch> {
        let (Some(fine), (mut cells, Some(held))) = (&self.fine, self.opened()) else {
            return Vec::new();
        };
        let n0 = self.body.ladder().cells_per_edge(0);
        let edge = CHUNK_EDGE as i32;
        let (mut chunks, mut beds) = (BTreeSet::new(), BTreeSet::new());
        for dir in dirs {
            let among = among_cells(dir.to_array(), n0);
            for (face, first, side) in self.squares(&among) {
                let of = |k: i32| (first.0 + k % side, first.1 + k / side);
                for (i, j) in (0..side * side).map(of) {
                    let mut finest =
                        || self.finest(held.book(FineLevel::L2), cell_centre(face, (i, j), n0));
                    let is_finest = cells.finest(face, (i, j), &mut finest) != Finest::Away;
                    chunks.insert((face, i.div_euclid(edge), j.div_euclid(edge), is_finest));
                    for level in &[FineLevel::L2, FineLevel::L1][..2 - usize::from(is_finest)] {
                        let rung = level.rung();
                        beds.insert((*level, face, i >> rung << rung, j >> rung << rung));
                    }
                }
            }
        }
        let rivers = beds.into_iter().flat_map(|(level, face, i, j)| {
            let tiles = held.book(level).rivers_under(face, (i, j), 1).into_iter();
            tiles.map(move |tile| (level, tile))
        });
        let tiles = chunks.into_iter().flat_map(|(face, x, y, is_finest)| {
            let read = &held.books()[usize::from(is_finest)..];
            let of = |book: &Arc<FineBook>| -> Vec<LKey> {
                let tiles = book.tiles_of_chunk(face, 0, x, y).into_iter();
                tiles.map(|key| (book.level(), key)).collect()
            };
            read.iter().flat_map(of).collect::<Vec<_>>()
        });
        let tiles: BTreeSet<LKey> = tiles.chain(rivers).collect();
        let patches = tiles.into_iter().map(|key| Patch {
            id: patch_id(key),
            word: fine.word(key).unwrap_or(0),
        });
        patches.collect()
    }

    /// ★ A FLOOR IS READ HERE: the tiles round the place are held from now on ([`BodyGround::tread`]).
    fn tread(&self, at: DVec3, own_m: f64) {
        if let Some(fine) = &self.fine {
            fine.tread(at.to_array(), own_m);
        }
    }

    /// ★ THE GROUND'S GRIP (ruling B144 item 2, as the cure amends it): the ground states its grip at a place — Byerlee's
    /// rock law on every ground until the grip by the ground's kind (the step 1 plan's §3.25 question 1a).
    fn grip(&self, _: DVec3) -> f64 {
        vd_core::law::BYERLEE_FRICTION_LOW_STRESS
    }

    /// ★ THE FINAL GROUND (ruling PH22): every one of the sixteen cells the read takes answered by the 16 m tile, or by
    /// the coarser ground where the finer one can never be made ([`Self::is_final`]), with the banks of its rivers (rule (w)); a body with no fine level is
    /// final wherever its rows answer.
    fn final_at(&self, dir: DVec3) -> bool {
        let (mut cells, held) = self.opened();
        let Some(held) = held else {
            return true;
        };
        let n0 = self.body.ladder().cells_per_edge(0);
        let among = among_cells(dir.to_array(), n0);
        among.cells().into_iter().all(|cell| {
            let centre = cell_centre(among.face, cell, n0);
            let mut finest = || self.finest(held.book(FineLevel::L2), centre);
            let is_whole = cells.finest(among.face, cell, &mut finest) == Finest::Whole;
            is_whole || self.is_final(&held, centre)
        })
    }

    /// ★ THE TILES THAT THE FINAL GROUND UNDER A FOOTPRINT IS READ FROM, AND WHETHER ALL OF THEM ARE HERE (F8-17a, rule (t); [`needs_of`]). No height is read.
    fn final_ground(&self, dirs: &[DVec3]) -> (Vec<u64>, bool) {
        let Some(fine) = &self.fine else {
            return (Vec::new(), true);
        };
        let held = fine.now();
        let n0 = self.body.ladder().cells_per_edge(0);
        let mut needs = BTreeSet::new();
        for dir in dirs {
            let among = among_cells(dir.to_array(), n0);
            for square in self.squares(&among) {
                needs_of(&held, square, &mut needs);
            }
        }
        let is_here = is_here(&held, &needs);
        (needs.into_iter().map(patch_id).collect(), is_here)
    }

    fn changed(&self) -> Vec<Patch> {
        let changed = self.fine.iter().flat_map(|fine| fine.take_changed());
        let patches = changed.map(|(key, word)| Patch {
            id: patch_id(key),
            word,
        });
        patches.collect()
    }

    fn keep(&self, begins: &[u64], ends: &[u64]) {
        if let Some(fine) = &self.fine {
            let [begins, ends] = [begins, ends]
                .map(|patches| -> Vec<_> { patches.iter().filter_map(|&id| key_of(id)).collect() });
            fine.keep(&begins, &ends);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A patch id reads back as its tile, at both levels, on every face, at the indices' far ends.
    #[test]
    fn a_patch_id_reads_back_as_its_tile() {
        for level in FineLevel::ALL {
            for face in 0..6 {
                for (tx, ty) in [(0, 0), (3, 917), (0x1FFF_FFFF, 12)] {
                    let key = TileKey {
                        face: Face::from_index(face).expect("a face"),
                        tx,
                        ty,
                    };
                    assert_eq!(key_of(patch_id((level, key))), Some((level, key)));
                }
            }
        }
        assert_eq!(key_of(0), None, "no level holds id 0");
    }
}
