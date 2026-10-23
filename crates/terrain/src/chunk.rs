//! ★ THE CHUNK — the recipe's unit of work: one chunk of `62 × 62 × 62` cells at one rung, each cell a
//! substance and a gap. The evaluation order is FIXED: every column's surface first (one height per
//! column, with the rung's octaves), then every cell in the packing order of the address
//! (`(c·62 + b)·62 + a`, `a` fastest), so two hosts fold the same bytes in the same order.
//!
//! **Two steps, the first shared.** A [`ColumnField`] is the column pass of one chunk column — the
//! direction, the surface and the biome of each of the `62 × 62` columns, plus the least and the
//! greatest surface among them. Every chunk of that column along the radial reuses it. The cell pass
//! then decides, from the column extremes, whether the chunk is wholly air, wholly bedrock, or crossed
//! by the surface or a cave; only the crossed chunk pays per cell. ★ No cell is water since ruling B22
//! (2026-09-28): the charter states no sea and no column states a water, so the dry sea floor shows
//! until the one-volume fill step.
//!
//! **A skip writes exactly the bytes the cell pass would.** A chunk is skipped as "above" only when
//! its lowest cell centre is more than one cell above every surface of the column, so every cell's gap
//! clamps to the top code; it is skipped as "below" only when its highest cell centre is more than one
//! cell under every surface, every stratum and every cave, so every cell's gap clamps to the bottom
//! code and every cell is bedrock. A test generates a skipped chunk both ways and compares cell for
//! cell.
//!
//! **The gap byte's conventions** (Format B): `(r − h) / cell` for the rock, clamped to one cell, then
//! the greater of that and a cave's hollow, quantised to a signed byte in 1/128 of a cell: negative
//! inside rock, positive in air; a cell whose centre is exactly ON the surface reads 0 and is AIR;
//! `+1` cell clamps to the top code 127, one step short of a full cell, which the extractor never needs.
//!
//! ★ **THE PER-CELL ARITHMETIC IS THE RECIPE'S OWN KERNEL** (ruling F7, step G1): this module runs
//! the ORCHESTRATION — the column pass, the cavern lattice's nodes, the carvers a chunk can reach —
//! and every cell's substance and gap come from `vd_recipe::cell::cell_word`, the same function the
//! client's card runs (`crate::gpu`). One arithmetic, three hosts; the substance CODES travel to it
//! in the body's charter ([`charter_of`]), so the recipe names no substance and this crate keeps
//! the naming.
//!
//! ★ **THE DENSITY IS ALL INTEGERS** (ruling F7). A cell centre's radius is an EXACT whole number of
//! gap steps (the floor is whole metres and a cell is a power of two metres, so `floor + (k + ½)·cell`
//! times 128 is a whole number — `vd_seed::ladder::cell_radius_steps`); the surface is the same unit at
//! the noise's fraction bits; the gap is ONE subtraction, ONE shift by `rung + the noise's bits` (which
//! divides by the cell's width and floors in one step) and the clamp to the byte. Nothing rounds twice
//! and nothing is a float.
//!
//! **Example.** Chunk (face 2, rung 0, 19, 1, 4) of the home planet spans 62 m of radius; its columns'
//! surfaces run through it, so it pays: 3 844 heights once for the column, then 238 328 cells for this
//! chunk. The chunk two above it is skipped: every cell is air at the top code, exactly as the cell pass
//! would write it.

use crate::body::BodyDefinition;
use crate::carve::{
    CAVERN_STRIDE, CAVERN_STRIDE_LOG2, caverns_carve_at, cell_steps, tube_region, tubes_carve_at,
    tubes_near,
};
use crate::fine::read::FineZ;
use crate::height::biome_of_code;
use crate::macro_lattice::MacroLattice;
use crate::strata::{Biome, Stratum};
use crate::units::{LENGTH_BITS, STEPS_PER_M, greater, lesser};
use vd_recipe::Gi;
use vd_recipe::cell::{
    CellAt, CellCharter, PROVINCES, Tube, above_cell_word, below_cell_word, cell_word, gap_of_word,
    province_row, strata_row, stratum_of_word,
};
use vd_recipe::plan::{FieldRead, PlanCharter, column_surface_at};
use vd_recipe::root::isqrt;

/// ★ THE ARITHMETIC IS THE RECIPE'S (ruling F7, step G1). A point in the body's frame and the
/// cavern lattice's blend are kernels of `vd_recipe::cell`, re-read here under their own names, so
/// the generator, the collider and the shader run ONE body of code and never a copy of it.
pub(crate) use vd_recipe::cell::{point_at, trilinear8};

use vd_seed::bend::Face;

/// Cells per chunk edge.
pub const CHUNK_EDGE: usize = 62;
/// Cells per chunk.
pub const CHUNK_CELLS: usize = CHUNK_EDGE * CHUNK_EDGE * CHUNK_EDGE;
/// Gap steps per cell: the registry's density convention (1/128 of a cell). Cross-pinned against
/// `vd_core::registry::GAP_STEPS_PER_CELL` in `tests/tests/voxel_pins.rs` and against the recipe's own
/// constant by this module's test.
pub const GAP_STEPS_PER_CELL: i64 = 128;
const _: () = assert!(GAP_STEPS_PER_CELL == vd_recipe::height::GAP_STEPS_PER_CELL);
const _: () = assert!(GAP_STEPS_PER_CELL == STEPS_PER_M);
/// The most nodes per axis a chunk's cavern lattice needs: the global nodes that cover its 62 cells.
pub const CAVERN_NODES: usize = (CHUNK_EDGE >> CAVERN_STRIDE_LOG2) + 2;

/// Which chunk: the face, the rung, and the chunk's coordinates in cells-per-62 along the face's
/// two axes and the radial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ChunkKey {
    pub face: Face,
    pub rung: u8,
    pub x: i32,
    pub y: i32,
    pub z: i32,
}

/// One cell: what it is and where the surface is relative to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cell {
    pub stratum: Stratum,
    /// The gap in 1/128 of a cell: negative inside solid, positive in air, 0 exactly on the surface
    /// (air), clamped to `[−128, 127]`.
    pub gap: i8,
}

/// A generated chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkLattice {
    pub key: ChunkKey,
    /// `CHUNK_CELLS` cells in the packing order `(c·62 + b)·62 + a`.
    pub cells: Vec<Cell>,
    /// How the chunk was made: by a skip, or cell by cell. The bytes are the same either way.
    pub how: How,
}

/// How a chunk was produced.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum How {
    /// More than a cell above every surface of its column: air at the top code.
    AboveSurface,
    /// More than a cell below every surface, stratum and cave of its column: bedrock at the bottom
    /// code.
    BelowSurface,
    /// The surface or the caves cross it: every cell evaluated.
    Evaluated,
}

/// The column pass of one chunk column: what every chunk along the radial shares.
#[derive(Clone, Debug, PartialEq)]
pub struct ColumnField {
    pub face: Face,
    pub rung: u8,
    pub x: i32,
    pub y: i32,
    /// `62 × 62` entries in packing order `b·62 + a`: the direction at the bend's fraction bits, the
    /// surface radius in gap steps at [`LENGTH_BITS`], the biome.
    pub columns: Vec<([Gi; 3], Gi, Biome)>,
    /// ★ The same columns' ROCK PROVINCE (slice 8d step 2), as the charter's rock map indexes it:
    /// the nearest artifact row's word, or the stated default where the field holds none.
    pub province: Vec<Gi>,
    /// The same columns' sites: a cell of this face, or — in a PARTIAL chunk at a face's far edge —
    /// the partner face's cell or a corner phantom (slice 6, `lattice::site_of`).
    pub sites: Vec<crate::lattice::Site>,
    /// The least and the greatest surface radius among the columns, in gap steps at [`LENGTH_BITS`].
    pub lowest: Gi,
    pub highest: Gi,
}

impl ChunkLattice {
    /// The cell at `(a, b, c)` inside the chunk, `a` along the face's first axis, `c` radial.
    #[must_use]
    pub fn cell(&self, a: usize, b: usize, c: usize) -> Cell {
        self.cells[(c * CHUNK_EDGE + b) * CHUNK_EDGE + a]
    }
}

/// Quantise a gap already counted in GAP STEPS (1/128 of a cell) to the signed byte: clamped to
/// `[−128, 127]`. The floor happened in the one shift that made the steps, so nothing rounds twice;
/// `+1` cell (128 steps) clamps to the top code 127, one step short of a full cell.
#[must_use]
pub fn quantise_gap(gap_steps: Gi) -> i8 {
    vd_recipe::cell::gap_code(gap_steps).raw() as i8
}

/// Whether a chunk key names a chunk of the body at all.
pub fn in_ladder(body: &BodyDefinition, key: ChunkKey) -> bool {
    if key.rung >= body.ladder.rungs || key.x < 0 || key.y < 0 || key.z < 0 {
        return false;
    }
    let n_l = body.ladder.cells_per_edge(key.rung) as i64;
    let band = i64::from(body.ladder.cells_in_band(key.rung));
    let edge = CHUNK_EDGE as i64;
    i64::from(key.x) * edge < n_l && i64::from(key.y) * edge < n_l && i64::from(key.z) * edge < band
}

/// The column pass for the column of `(face, rung, x, y)`; `None` for a column outside the body.
#[must_use]
pub fn column_field(
    body: &BodyDefinition,
    field: Option<&dyn crate::artifact::ZField>,
    face: Face,
    rung: u8,
    x: i32,
    y: i32,
) -> Option<ColumnField> {
    if !in_ladder(
        body,
        ChunkKey {
            face,
            rung,
            x,
            y,
            z: 0,
        },
    ) {
        return None;
    }
    let key = ChunkKey {
        face,
        rung,
        x,
        y,
        z: 0,
    };
    let mut columns = Vec::with_capacity(CHUNK_EDGE * CHUNK_EDGE);
    let mut province = Vec::with_capacity(CHUNK_EDGE * CHUNK_EDGE);
    let mut sites = Vec::with_capacity(CHUNK_EDGE * CHUNK_EDGE);
    // The extremes start at the FIRST column's own surface, never at a sentinel (the refuter's
    // finding: a sentinel the arithmetic absorbs reads a column's floor kilometres out).
    let mut lowest = Gi::ZERO;
    let mut highest = Gi::ZERO;
    let words = ColumnWords::of(body, field, face, rung)?;
    let read = words.read(body, field, key);
    let block = read.fine_block((0, 0), (CHUNK_EDGE, CHUNK_EDGE));
    let mut b = 0;
    while b < CHUNK_EDGE {
        let mut a = 0;
        while a < CHUNK_EDGE {
            let held = block.as_ref().map(|z| z[b * CHUNK_EDGE + a]);
            let got = read.column_held(a as i32, b as i32, held)?;
            if (a == 0) & (b == 0) {
                lowest = got.h;
                highest = got.h;
            } else {
                lowest = lesser(lowest, got.h);
                highest = greater(highest, got.h);
            }
            columns.push((got.dir, got.h, got.biome));
            province.push(got.province);
            sites.push(got.site);
            a += 1;
        }
        b += 1;
    }
    Some(ColumnField {
        face,
        rung,
        x,
        y,
        columns,
        province,
        sites,
        lowest,
        highest,
    })
}

/// ★ A PATCH OF A CHUNK COLUMN'S SURFACE (ruling B124, the ground's detail map): the axis sum (the direction before the
/// integer root, `vd_recipe::plan::site_axes`), the surface radius and the site of every column in the `w × h`
/// rectangle of local columns from `(a0, b0)` of the chunk column `(face, rung, x, y)`,
/// in rows (`b` outer, `a` fastest) — read by the very rule [`column_field`] reads its core and halo by, so a column
/// answers the same words whichever chunk asks. The rectangle may reach past the chunk's own 62 columns, across a face's
/// seam (the partner face's cell) and, at a cube corner, onto the corner phantom (`lattice::site_of`). `None` for a
/// column outside the body, or where the field does not hold a column's stencil (a tile not here).
///
/// **Example.** The client draws a rung-6 piece and shades it with the rung-5 ground: it reads the 130 × 130 rung-5
/// columns over the piece's footprint and one column beyond, and takes each one's slope from its four neighbours.
#[must_use]
pub fn column_patch(
    body: &BodyDefinition,
    field: Option<&dyn crate::artifact::ZField>,
    (face, rung): (Face, u8),
    (x, y): (i32, i32),
    (a0, b0): (i32, i32),
    (w, h): (usize, usize),
) -> Option<Vec<([Gi; 3], Gi, crate::lattice::Site)>> {
    let key = ChunkKey {
        face,
        rung,
        x,
        y,
        z: 0,
    };
    if !in_ladder(body, key) {
        return None;
    }
    let words = ColumnWords::of(body, field, face, rung)?;
    let read = words.read(body, field, key);
    // ★ ONCE A BLOCK (the speed work, 2026-10-23): the fine ground's heights of the whole patch where it holds them, and
    // the bend of each of its rows and columns on the key's own face — a column reads the very words it read alone.
    let block = read.fine_block((a0, b0), (w, h));
    let edge = CHUNK_EDGE as i32;
    let bends = |first: i32, count: usize| -> Vec<Gi> {
        (first..first + count as i32)
            .map(|c| vd_recipe::bend::face_bend(c, words.charter.inv_n))
            .collect()
    };
    let (along_i, along_j) = (bends(x * edge + a0, w), bends(y * edge + b0, h));
    let own_face = i32::from(face.index());
    let mut out = Vec::with_capacity(w * h);
    for (bi, b) in (b0..b0 + h as i32).enumerate() {
        for (ai, a) in (a0..a0 + w as i32).enumerate() {
            let held = block.as_ref().map(|z| z[bi * w + ai]);
            let (site, fr, _) = read.field_read(a, b, false, held)?;
            // ★ THE COLUMN'S SURFACE ALONE (ruling B124): its axis sum and its height, with no rock province and no biome
            // read; the direction is worked out only where an octave over the column reads it
            // (`vd_recipe::plan::column_height_of_axes`): the fine ground's own height reads none.
            let axes = if i32::from(site.face) == own_face {
                vd_recipe::bend::axes_of_bends(own_face, along_i[ai], along_j[bi])
            } else {
                vd_recipe::plan::site_axes(&words.charter, i32::from(site.face), site.i, site.j)
            };
            let h = vd_recipe::plan::column_height_of_axes(&words.charter, axes, &fr);
            out.push((axes, h, site));
        }
    }
    Some(out)
}

/// ★ THE RENDER SEAM FOR A COLUMN'S SURFACE POINT (ruling B124): the column's axis sum ([`column_patch`]) put on the
/// sphere as a float, times its surface radius in gap steps at [`LENGTH_BITS`], in metres in the body's frame — the last
/// step out of the integers, for a host that shades the ground. The float root stands within a few parts in 10¹⁶ of the
/// integer direction, far under the detail map's eight-bit normal; the shape never reads it.
#[must_use]
pub fn surface_point_m(axes: [Gi; 3], h: Gi) -> [f64; 3] {
    use crate::gf::Gf;
    let r = Gf::from_f64(crate::units::metres_of_fixed(h, LENGTH_BITS));
    let [x, y, z] = axes.map(|d| Gf::from_i64(d.raw()));
    let scale = r / (x * x + y * y + z * z).sqrt();
    [
        (x * scale).to_f64(),
        (y * scale).to_f64(),
        (z * scale).to_f64(),
    ]
}

/// ★ THE WORDS A COLUMN READ TAKES ONCE PER CHUNK COLUMN (ruling B124 split them out of [`column_field`], so a patch of
/// columns reads by the same rule): the rung's charter, the field's lattice, the first fine octave, the slope step and
/// the rung's cells per face edge.
struct ColumnWords {
    charter: PlanCharter,
    lattice: Option<MacroLattice>,
    first: usize,
    slope_charter: crate::artifact::SlopeCharter,
    n_cells: i32,
}

impl ColumnWords {
    /// The words of `(face, rung)` over `field`; `None` where the field's level has no lattice.
    fn of(
        body: &BodyDefinition,
        field: Option<&dyn crate::artifact::ZField>,
        face: Face,
        rung: u8,
    ) -> Option<ColumnWords> {
        // ★ ONE COLUMN PASS (step G2-A): the charter once per chunk, then the recipe's own kernel per
        // column — the very kernel the card runs, so the shard's hill is the card's hill.
        let charter = body.plan_charter(rung, face);
        // ★ THE MACRO FIELD (slice 8c stage C4): with an artifact every column reads `Z` under its
        // own site and sums the FINE octaves only; a column whose stencil the field does not hold
        // makes no chunk (the client keeps the coarser rung standing, ruling F9). Without a field the
        // column is the recipe's own coarse relief — the crate's kernel tests and the pre-artifact
        // measurements, never a shipped path.
        // The field stands at a pyramid level (zero for the rows): the read gathers on the lattice of
        // that level, so a coarse rung reads the means the client holds from orbit.
        let lattice = match field {
            Some(f) => Some(body.macro_lattice()?.coarser(f.level())?),
            None => None,
        };
        let first = if field.is_some() {
            body.first_fine()
        } else {
            0
        };
        // ★ THE SLOPE STEP, ONCE PER CHUNK (2026-09-21): the cells one macro node covers at this rung
        // and the reciprocal of twice that step. Every column of the chunk reads the same two words, so
        // the float door of `node_m` is crossed once a chunk and never once a column.
        let slope_charter = match lattice.as_ref() {
            Some(l) => crate::artifact::slope_charter(body, l, rung),
            None => crate::artifact::SlopeCharter::NONE,
        };
        Some(ColumnWords {
            charter,
            lattice,
            first,
            slope_charter,
            n_cells: body.ladder.cells_per_edge(rung) as i32,
        })
    }

    /// The read of `key`'s columns over these words.
    fn read<'a>(
        &'a self,
        body: &'a BodyDefinition,
        field: Option<&'a dyn crate::artifact::ZField>,
        key: ChunkKey,
    ) -> ColumnRead<'a> {
        ColumnRead {
            body,
            field,
            lattice: self.lattice.as_ref(),
            charter: &self.charter,
            first: self.first,
            slope_charter: self.slope_charter,
            key,
            n_cells: self.n_cells,
        }
    }
}

/// ★ ONE COLUMN RULE FOR THE CORE AND THE HALO (2026-09-20): what a column's site reads under a
/// field — its `Z` from the field's stencil, its slope share and its province, the fine octaves over
/// it — and, with no field, the recipe's own relief. The halo columns used to read the recipe's
/// relief while the core read the artifact, so every chunk's boundary quad sloped to a height its
/// neighbour did not share: a grid of cracks, one per chunk edge, that the owner photographed from
/// 400 km and the pilot-eye capture measured as a one-pixel line of sea colour on every edge at
/// 20 km. A column past a face's edge (the halo across a seam, a corner phantom) reads by the same
/// rule as the core's seam columns.
///
/// ★ NO WATER AND NO COAST (2026-09-28, ruling B22 step 1): the row's water words, its coast bit
/// and the mask's side word reach no column, so a column is its plain ground at every rung.
pub(crate) struct ColumnRead<'a> {
    pub body: &'a BodyDefinition,
    pub field: Option<&'a dyn crate::artifact::ZField>,
    /// The macro lattice of the field's level, when a field is read.
    pub lattice: Option<&'a MacroLattice>,
    pub charter: &'a PlanCharter,
    /// The first fine octave summed over a field (zero without one).
    pub first: usize,
    /// ★ THE SLOPE CHARTER of this chunk's rung (2026-09-21): the cells one macro node covers, the
    /// reciprocal of twice that step, and the body's own slope reference. Only a column that reads a
    /// field reads it, so a chunk with no field carries [`crate::artifact::SlopeCharter::NONE`].
    pub slope_charter: crate::artifact::SlopeCharter,
    pub key: ChunkKey,
    pub n_cells: i32,
}

/// What one column's read answers: everything the cell pass needs about the column, and nothing
/// about the chunk. A STRUCT and not a tuple, because five unnamed things at a call site is how a
/// radius ends up in a province's place.
pub(crate) struct ColumnAt {
    /// The column's direction, at the bend's fraction bits.
    pub dir: [Gi; 3],
    /// The surface radius, in gap steps at [`LENGTH_BITS`].
    pub h: Gi,
    pub biome: Biome,
    /// ★ The ROCK PROVINCE (slice 8d step 2), as the charter's rock map indexes it.
    pub province: Gi,
    pub site: crate::lattice::Site,
}

impl ColumnRead<'_> {
    /// The column at `(a, b)` of the key's chunk, the halo's `−1` and `CHUNK_EDGE` included: its
    /// direction, surface height, biome, rock province and site. `None` when the field does not
    /// hold the column's stencil (the chunk is not built; the coarser rung stands, ruling F9).
    pub fn column(&self, a: i32, b: i32) -> Option<ColumnAt> {
        self.column_held(a, b, None)
    }

    /// [`Self::column`] with its fine height already read in a block ([`Self::fine_block`]), or read here (`None`).
    pub fn column_held(&self, a: i32, b: i32, held: Option<Gi>) -> Option<ColumnAt> {
        let (site, read, province) = self.field_read(a, b, true, held)?;
        let dir =
            vd_recipe::plan::site_direction(self.charter, i32::from(site.face), site.i, site.j);
        let surface = column_surface_at(self.charter, dir, &read);
        Some(ColumnAt {
            dir,
            h: surface.h,
            biome: biome_of_code(surface.biome),
            province,
            site,
        })
    }

    /// ★ THE FINE GROUND OF A BLOCK OF COLUMNS (the speed work, 2026-10-23): the heights of the key's columns `(a0 + a,
    /// b0 + b)`, `a < w`, `b < h`, in rows, as each column reads them alone — where every one stands on the key's own face
    /// and the field holds them all at the fine level (`ZField::fine_z_block`); `None` otherwise.
    pub fn fine_block(&self, (a0, b0): (i32, i32), (w, h): (usize, usize)) -> Option<Vec<Gi>> {
        let (Some(f), Some(_)) = (self.field, self.lattice) else {
            return None;
        };
        let edge = CHUNK_EDGE as i32;
        let (i0, j0) = (self.key.x * edge + a0, self.key.y * edge + b0);
        let inside =
            |first: i32, count: usize| (first >= 0) & (first + count as i32 <= self.n_cells);
        if !(inside(i0, w) & inside(j0, h)) {
            return None;
        }
        f.fine_z_block(self.key.face, self.key.rung, (i0, j0), (w, h))
    }

    /// The column's site, what it reads off the field (its `Z`, the first octave summed over it, its slope share) and its
    /// rock province (read only when `full`); `None` where the field does not hold the column's stencil. `held` is the
    /// column's fine height when a block read it ([`Self::fine_block`]).
    fn field_read(
        &self,
        a: i32,
        b: i32,
        full: bool,
        held: Option<Gi>,
    ) -> Option<(crate::lattice::Site, FieldRead, Gi)> {
        let body = self.body;
        let key = self.key;
        let rung = key.rung;
        let face = key.face;
        let site = crate::lattice::site_of(body, key, a, b);
        let mut slope_share = Gi::ZERO;
        // ★ THE ROCK PROVINCE (slice 8d step 2): the nearest row's own word. A column that reads no
        // row — a body with no artifact, a pyramid level, a tile not yet here — stands on the
        // STATED default, so the rock is never a guess.
        let mut province = crate::strata::DEFAULT_PROVINCE.code();
        let (z, first) = match (self.field, self.lattice) {
            (Some(f), Some(l)) => {
                // A corner phantom names no cell: its `Z` is the key face's corner node,
                // which the read reaches by the cell the phantom would be on that face.
                let (zf, zi, zj) = if site.face == crate::lattice::CORNER_FACE {
                    let gi = key.x * CHUNK_EDGE as i32 + a;
                    let gj = key.y * CHUNK_EDGE as i32 + b;
                    (face, gi.clamp(-1, self.n_cells), gj.clamp(-1, self.n_cells))
                } else {
                    (Face::from_index(site.face).unwrap_or(face), site.i, site.j)
                };
                if full {
                    province = crate::artifact::sample_province(l, f, zf, rung, zi, zj)
                        .unwrap_or(crate::strata::DEFAULT_PROVINCE.code());
                }
                match held.map_or_else(|| f.fine_z(zf, rung, rung, zi, zj), FineZ::Held) {
                    // ★ THE FINE GROUND (B1 (g)): the finished tiles' own height at the column, and NO
                    // noise octave under it (B81 Q1: the solve's ground is the ground). A tile of the
                    // stencil not held makes no chunk: the coarser rung stands (F9, B81 Q5).
                    FineZ::Held(z) => (z, vd_recipe::height::OCTAVES_CAP),
                    FineZ::Missing(_) => return None,
                    FineZ::Outside => {
                        // ★ THE SOLVED FIELD'S OWN SLOPE (2026-09-21): the share that says whether
                        // this column stands on a RANGE the solve raised or on a PLAIN it left. The
                        // column reads it off the very field its `Z` comes from, so a chunk and its
                        // halo agree by construction — the share is a function of the site, never
                        // of which chunk asked.
                        slope_share = crate::artifact::slope_share(
                            &self.slope_charter,
                            l,
                            f,
                            zf,
                            rung,
                            zi,
                            zj,
                        )?;
                        (
                            crate::artifact::sample_z(l, f, zf, rung, zi, zj)?,
                            self.first,
                        )
                    }
                }
            }
            _ => (Gi::ZERO, self.first),
        };
        let read = FieldRead {
            z,
            first,
            slope_share,
        };
        Some((site, read, Gi::new(i64::from(province))))
    }
}

/// ★ THE CHARTER OF THIS BODY AT THIS RUNG — every number the recipe's cell kernel reads that is
/// not the cell's own, drawn ONCE per chunk and handed to every cell (`vd_recipe::cell`). The
/// substance CODES travel in it, so the recipe names no substance and this crate keeps the naming:
/// a renumbering here can never move a bit of that arithmetic. `box_edge` is what a GPU shell reads
/// to find a cell's column; the CPU's own loops never read it.
#[must_use]
pub fn charter_of(body: &BodyDefinition, rung: u8, box_edge: usize) -> CellCharter {
    let code = |s: Stratum| Gi::new(i64::from(s.code()));
    let bedrock = body.strata.bedrock.stratum();
    let row = |topsoil: Stratum, subsoil: Stratum| {
        strata_row(code(topsoil), code(subsoil), code(body.strata.sediment))
    };
    // ★ THE ROCK MAP (slice 8d step 2): one row of four substance codes per province, in the
    // province enum's own order, and the rows the enum does not fill state the basement's — a mask
    // can name any of the eight, and a row nobody owns must still name a real rock.
    let mut provinces = [Gi::ZERO; PROVINCES];
    let mut p = 0;
    while p < PROVINCES {
        let rocks = crate::strata::Province::from_code(p as u8)
            .unwrap_or(crate::strata::DEFAULT_PROVINCE)
            .rocks();
        provinces[p] = province_row(
            code(rocks[0]),
            code(rocks[1]),
            code(rocks[2]),
            code(rocks[3]),
        );
        p += 1;
    }
    // The bed stack's own two words and its hardness seed, read from the BENCH so the rock and the
    // tread stand at one radius. The bench's strength is a per-rung word and no rock reads it.
    let bench = body.terrace_at(rung);
    let carve_any = tubes_carve_at(body, rung) | caverns_carve_at(body, rung);
    CellCharter {
        // ★ NO SEA IN ANY CELL (2026-09-28, ruling B22 step 1): the charter states ZERO whatever the
        // body's solved sea is, so the skip, the halo and the card all read air over the ground and
        // the dry sea floor shows. The one-volume fill step states the water again; the body's sea
        // stays the biome's datum.
        sea_radius: Gi::ZERO,
        cave_min: Gi::new(i64::from(body.caves.min_depth_m) * STEPS_PER_M) << LENGTH_BITS,
        cave_max: Gi::new(i64::from(body.caves.max_depth_m) * STEPS_PER_M) << LENGTH_BITS,
        cavern_threshold: body.caves.cavern_threshold,
        cavern_scale_steps: body.caves.cavern_scale_steps,
        carve_any: if carve_any { Gi::ONE } else { Gi::ZERO },
        rung: Gi::new(i64::from(rung)),
        topsoil_m: Gi::new(i64::from(body.strata.topsoil_m)),
        subsoil_end_m: Gi::new(i64::from(body.strata.topsoil_m + body.strata.subsoil_m)),
        strata_end_m: Gi::new(i64::from(body.strata.max_depth_m())),
        air_code: code(Stratum::Air),
        water_code: code(Stratum::Water),
        bedrock_code: code(bedrock),
        box_edge: Gi::new(box_edge as i64),
        // The rows in the biomes' own order (`Biome as u8`), each the topsoil, the subsoil and the
        // body's sediment. A highland's subsoil is the body's bedrock: bare rock under the gravel.
        strata: [
            row(Stratum::Sand, Stratum::Sandstone),
            row(Stratum::Dirt, Stratum::Clay),
            row(Stratum::Snow, Stratum::Permafrost),
            row(Stratum::Gravel, bedrock),
        ],
        bed_datum: bench.datum,
        bed_spacing_recip: bench.spacing_recip,
        bed_seed: bench.hardness_seed,
        provinces,
    }
}

/// THE REFUSED SUBSTANCE — what a cell word names when its low byte names no stratum at all.
///
/// A word this crate's own charter made always names one, so this is reached ONLY by a garbled
/// readback: a card that wrote nonsense, a buffer read short, a driver that lost a dispatch. Two
/// things must hold then. The client must NOT PANIC — a wrong hill is a fault the GPU self-check
/// counts and the log names, while a crash throws the player out of the world for a byte. And the
/// cell must NOT BE A HOLE — a hole under a pilot's boots drops them through the ground, where a
/// wrong rock only looks wrong. So the refusal is SOLID ROCK, and the self-check's differing count
/// is what says a card is not to be trusted.
pub const REFUSED_STRATUM: Stratum = Stratum::Granite;

/// The cell a recipe word names: the substance by its code, the gap byte as it stands. The decode
/// is TOTAL — a code no stratum owns reads [`REFUSED_STRATUM`], never a panic.
#[must_use]
pub fn cell_of_word(word: u32) -> Cell {
    Cell {
        stratum: match Stratum::from_code(stratum_of_word(word)) {
            Some(stratum) => stratum,
            None => REFUSED_STRATUM,
        },
        gap: gap_of_word(word),
    }
}

/// The cell more than a cell above every surface: the fluid at its radius, at the top code. No
/// column states a water since ruling B22, so the fluid is the charter's air.
#[must_use]
pub fn above_surface_cell(charter: &CellCharter, r: Gi) -> Cell {
    cell_of_word(above_cell_word(charter, r, Gi::ZERO))
}

/// The cell more than a cell below every surface, stratum and cave: bedrock at the bottom code.
#[must_use]
pub fn below_surface_cell(charter: &CellCharter) -> Cell {
    cell_of_word(below_cell_word(charter))
}

/// A chunk filled from one rule per radial layer AND column: the skip's fill (the layer's radius
/// decides a cell above every surface; a cell below every surface is one rule for all).
fn filled(
    key: ChunkKey,
    mut cell: impl FnMut(usize, usize) -> (Stratum, i8),
    how: How,
) -> ChunkLattice {
    let mut cells = Vec::with_capacity(CHUNK_CELLS);
    let mut c = 0;
    while c < CHUNK_EDGE {
        let mut n = 0;
        while n < CHUNK_EDGE * CHUNK_EDGE {
            let (stratum, gap) = cell(n, c);
            cells.push(Cell { stratum, gap });
            n += 1;
        }
        c += 1;
    }
    ChunkLattice { key, cells, how }
}

/// Generate one chunk from its column pass; `None` for a `z` outside the body or a column pass of
/// another column. A chunk more than a cell above every surface, or more than a cell below every
/// surface, stratum and cave, is filled by rule with the bytes the cell pass would write.
#[must_use]
pub fn generate_in(body: &BodyDefinition, column: &ColumnField, z: i32) -> Option<ChunkLattice> {
    generate_in_reading(body, column, z, None)
}

/// A function that hands over a cavern lattice already built over the chunk's own face (see [`cell_pass_reading`]).
pub(crate) type OwnLattice<'a> = &'a dyn Fn() -> &'a NodeLattice;

/// [`generate_in`], the cell pass reading the chunk's own-face cavern nodes from `own` where it is given (a lattice over a
/// superset of the chunk's own nodes, see [`cell_pass_reading`]).
pub(crate) fn generate_in_reading(
    body: &BodyDefinition,
    column: &ColumnField,
    z: i32,
    own: Option<OwnLattice<'_>>,
) -> Option<ChunkLattice> {
    let key = ChunkKey {
        face: column.face,
        rung: column.rung,
        x: column.x,
        y: column.y,
        z,
    };
    if !in_ladder(body, key) || column.columns.len() != CHUNK_EDGE * CHUNK_EDGE {
        return None;
    }
    let rung = key.rung;
    let edge = CHUNK_EDGE as i32;
    let k0 = z * edge;
    let charter = charter_of(body, rung, CHUNK_EDGE);
    // A half cell, in gap steps at LENGTH_BITS: the distance from a cell's lower corner to its centre.
    let half_cell = (cell_steps(rung) << LENGTH_BITS) >> 1;
    let r_low = corner_radius(body, k0, rung);
    let r_high = corner_radius(body, k0 + edge, rung);
    let reach = reach_steps(body, rung);
    // Above: the lowest cell CENTRE (r_low + ½ cell) is more than a cell over the highest surface,
    // so every gap is ≥ 1 and clamps to the top code; the fluid by the cell's radius.
    if r_low - half_cell > column.highest {
        return Some(filled(
            key,
            |_, c| {
                let r = cell_radius(body, k0 + c as i32, rung);
                let cell = above_surface_cell(&charter, r);
                (cell.stratum, cell.gap)
            },
            How::AboveSurface,
        ));
    }
    // Below: the highest cell CENTRE (r_high − ½ cell) is more than a cell under the lowest surface
    // less every reach, so every gap is ≤ −1 and clamps to the bottom code, and every cell is past
    // the deepest stratum and the deepest cave: bedrock.
    if r_high + half_cell < column.lowest - reach {
        let cell = below_surface_cell(&charter);
        return Some(filled(
            key,
            |_, _| (cell.stratum, cell.gap),
            How::BelowSurface,
        ));
    }
    Some(cell_pass_reading(body, column, key, own))
}

/// A cell centre's radius in gap steps at [`LENGTH_BITS`] — exact (the leaf's own integer twin).
#[must_use]
pub(crate) fn cell_radius(body: &BodyDefinition, k: i32, rung: u8) -> Gi {
    Gi::new(body.ladder.cell_radius_steps(k, rung)) << LENGTH_BITS
}

/// A cell's lower corner radius in gap steps at [`LENGTH_BITS`] — exact.
#[must_use]
pub(crate) fn corner_radius(body: &BodyDefinition, k: i32, rung: u8) -> Gi {
    Gi::new(body.ladder.corner_radius_steps(k, rung)) << LENGTH_BITS
}

/// How far under a surface the strata and the caves can still change a cell, in gap steps at
/// [`LENGTH_BITS`], at a rung.
pub(crate) fn reach_steps(body: &BodyDefinition, rung: u8) -> Gi {
    let carve_any = tubes_carve_at(body, rung) | caverns_carve_at(body, rung);
    let cave_reach = if carve_any {
        (Gi::new(i64::from(body.caves.max_depth_m) * STEPS_PER_M) + body.caves.cavern_scale_steps)
            << LENGTH_BITS
    } else {
        Gi::ZERO
    };
    let strata_reach =
        Gi::new((i64::from(body.strata.max_depth_m()) + 1) * STEPS_PER_M) << LENGTH_BITS;
    greater(strata_reach, cave_reach)
}

/// The tubes that can reach a box of cells whose centre and eight corners are given in gap steps: the
/// regions around the corners, then only the tubes within their radius of the box's bounding sphere. A
/// SUPERSET of what any one cell's owner keeps, and a hollow is the exact greatest over the list, so
/// the superset changes no byte. The cell pass and the halo share it.
#[must_use]
pub(crate) fn tubes_reaching(
    body: &BodyDefinition,
    centre: [Gi; 3],
    corners: [[Gi; 3]; 8],
) -> Vec<crate::carve::Tube> {
    let mut reach = Gi::ZERO;
    let mut lo = tube_region(body, centre);
    let mut hi = lo;
    let mut corner = 0;
    while corner < 8 {
        let p = corners[corner];
        let mut sum = 0u64;
        let mut axis = 0;
        while axis < 3 {
            let d = (p[axis] - centre[axis]).unsigned_abs();
            sum = sum.wrapping_add(d.wrapping_mul(d));
            axis += 1;
        }
        reach = greater(reach, Gi::new(isqrt(sum) as i64));
        let region = tube_region(body, p);
        let mut axis = 0;
        while axis < 3 {
            lo[axis] = lo[axis].min(region[axis]);
            hi[axis] = hi[axis].max(region[axis]);
            axis += 1;
        }
        corner += 1;
    }
    let mut tubes = Vec::new();
    for tube in tubes_near(body, lo, hi) {
        if tube.distance_steps(centre) <= reach + tube.radius_steps {
            tubes.push(tube);
        }
    }
    tubes
}

/// The cell pass: every cell of the chunk, in packing order. Public so a test can compare a skipped
/// chunk against it cell for cell.
#[must_use]
pub fn cell_pass(body: &BodyDefinition, column: &ColumnField, key: ChunkKey) -> ChunkLattice {
    cell_pass_reading(body, column, key, None)
}

/// [`cell_pass`], its own-face cavern nodes read from `own` where it is given: a lattice built over the chunk's own face
/// on the global node grid and covering every node the chunk's own lattice holds — the box's lattice, one node wider on
/// every side ([`crate::lattice::sample_box_in`]). A node's value is a function of its global index alone, so the cells
/// are the same words.
///
/// ★ THE BOX'S LATTICE SERVES THE CHUNK (the speed work, 2026-10-22). MEASURED before: a box at a rung that carves
/// caverns built the chunk's 17³ nodes for its core and then the box's 19³ for its halo, the first set inside the second.
pub(crate) fn cell_pass_reading(
    body: &BodyDefinition,
    column: &ColumnField,
    key: ChunkKey,
    own: Option<OwnLattice<'_>>,
) -> ChunkLattice {
    let rung = key.rung;
    let edge = CHUNK_EDGE as i32;
    let (i0, j0, k0) = (key.x * edge, key.y * edge, key.z * edge);
    let r_low = body.ladder.corner_radius_steps(k0, rung);
    let r_high = body.ladder.corner_radius_steps(k0 + edge, rung);
    let carve_tubes = tubes_carve_at(body, rung);
    let carve_caverns = caverns_carve_at(body, rung);
    // The tubes that can reach this chunk: every tube of the regions around the chunk's own, then
    // only those that come within their radius of the chunk's bounding sphere (most chunks keep
    // none, and then no cell pays a segment distance).
    let mut tubes = Vec::new();
    if carve_tubes {
        let half = CHUNK_EDGE >> 1;
        let centre_col = column.columns[half * CHUNK_EDGE + half].0;
        let r_mid = Gi::new((r_low + r_high) >> 1);
        let centre = point_at(centre_col, r_mid);
        let mut corners = [[Gi::ZERO; 3]; 8];
        let mut corner = 0;
        while corner < 8 {
            let a = if corner & 1 == 0 { 0 } else { CHUNK_EDGE - 1 };
            let b = if corner & 2 == 0 { 0 } else { CHUNK_EDGE - 1 };
            let (dir, _, _) = column.columns[b * CHUNK_EDGE + a];
            let r = Gi::new(if corner & 4 == 0 { r_low } else { r_high });
            corners[corner] = point_at(dir, r);
            corner += 1;
        }
        tubes = tubes_reaching(body, centre, corners);
    }
    // The cavern lattice on the GLOBAL node grid (one node per `CAVERN_STRIDE` cells of the face and
    // of the radial, counted from the face's and the band's origin), so two neighbouring chunks share
    // their boundary nodes exactly and the field is continuous across every chunk edge. Each node's
    // direction comes from its own face parameter, never from a clamped column. A PARTIAL chunk at a
    // face's far edge holds the partner face's columns as well: those read a lattice of the
    // partner's own nodes, built over exactly the columns present.
    // The node a cell sits in is the stride's own SHIFT, never a divide (ruling F7): the stride is a
    // power of two, and the shift floors on both sides of zero, which is what the halo's `−1` wants.
    let node = |v: i32| v >> CAVERN_STRIDE_LOG2;
    let node0 = [node(i0), node(j0), node(k0)];
    let built;
    let lattice: &NodeLattice = match (carve_caverns, own) {
        (true, Some(own)) => own(),
        (true, None) => {
            built = NodeLattice::build(body, rung, key.face, node0, [CAVERN_NODES; 3]);
            &built
        }
        (false, _) => {
            built = NodeLattice::empty(key.face);
            &built
        }
    };
    let foreign: Vec<NodeLattice> = if carve_caverns {
        foreign_extents(key.face, &column.sites, node0[2], CAVERN_NODES)
            .into_iter()
            .map(|e| NodeLattice::build(body, rung, e.face, e.node0, e.dims))
            .collect()
    } else {
        Vec::new()
    };
    let charter = charter_of(body, rung, CHUNK_EDGE);
    // ★ EACH COLUMN'S OWN TUBES (the speed step, 2026-10-20): of the tubes reaching the chunk, those that can reach the
    // column's cave band — a superset of every tube that opens one of its cells, so the hollow, the greatest over the
    // list, is the same word. MEASURED before: every cell of the band paid every tube of the chunk, 10 % of a build.
    let column_tubes: Vec<Vec<Tube>> = if tubes.is_empty() {
        Vec::new()
    } else {
        column
            .columns
            .iter()
            .map(|&(dir, h, _)| tubes_near_column(&tubes, dir, h, &charter))
            .collect()
    };
    let mut cells = Vec::with_capacity(CHUNK_CELLS);
    // ★ A LAYER OVER EVERY SURFACE, OR UNDER EVERY SURFACE AND REACH, IS FILLED BY THE CHUNK'S OWN SKIP RULE ([`generate_in`]:
    // the speed work, 2026-10-21), one radial layer at a time — the same inequality on the layer's own corners, so the
    // same bytes the cell pass writes (the generator's identity pin and the chunk bench's hashes hold). MEASURED before:
    // a chunk the surface crosses evaluated every cell of its 62 layers, most of them clear air or bedrock.
    let half_cell = (cell_steps(rung) << LENGTH_BITS) >> 1;
    let reach = reach_steps(body, rung);
    let mut c = 0;
    while c < CHUNK_EDGE {
        let k = k0 + c as i32;
        let above = corner_radius(body, k, rung) - half_cell > column.highest;
        let below = corner_radius(body, k + 1, rung) + half_cell < column.lowest - reach;
        if above | below {
            let cell = if above {
                above_surface_cell(&charter, cell_radius(body, k, rung))
            } else {
                below_surface_cell(&charter)
            };
            cells.extend(std::iter::repeat_n(cell, CHUNK_EDGE * CHUNK_EDGE));
            c += 1;
            continue;
        }
        let r_steps = Gi::new(body.ladder.cell_radius_steps(k0 + c as i32, rung));
        let r = r_steps << LENGTH_BITS;
        let mut b = 0;
        while b < CHUNK_EDGE {
            let mut a = 0;
            while a < CHUNK_EDGE {
                let (dir, h, biome) = column.columns[b * CHUNK_EDGE + a];
                let province = column.province[b * CHUNK_EDGE + a];
                let site = column.sites[b * CHUNK_EDGE + a];
                let k = k0 + c as i32;
                // A column of this face reads the chunk's node lattice; a partner face's column (a
                // partial chunk at the face's far edge) reads that face's own global nodes, and a
                // corner phantom reads the field at its own centre — the same rule the halo uses,
                // so a partial chunk's cell beyond the face IS the partner's cell, byte for byte.
                // The cavern value is read only where a cave can be — inside the depth band — so a
                // cell far above or far below the surface pays no interpolation.
                let value = if carve_caverns & charter.in_band(h - r) {
                    cavern_of(lattice, &foreign, site, k)
                } else {
                    Gi::ZERO
                };
                cells.push(finish_cell(
                    &charter,
                    &CellSite {
                        dir,
                        h,
                        biome,
                        r_steps,
                        province,
                    },
                    value,
                    column_tubes
                        .get(b * CHUNK_EDGE + a)
                        .map_or(&tubes[..], Vec::as_slice),
                ));
                a += 1;
            }
            b += 1;
        }
        c += 1;
    }
    ChunkLattice {
        key,
        cells,
        how: How::Evaluated,
    }
}

/// How far past a tube's radius its box is widened for [`tubes_near_column`], in gap steps: the projection's rounding in
/// [`Tube::distance2_steps`] moves the nearest point by a few steps at most; half a metre holds it many times over.
const TUBE_BOX_MARGIN_STEPS: i64 = STEPS_PER_M >> 1;

/// The tubes of `tubes` whose segment, widened by its radius and [`TUBE_BOX_MARGIN_STEPS`], meets the box of the cave
/// band of the column at `dir` with its surface at `h` (gap steps at [`LENGTH_BITS`]): the cells whose depth the charter
/// carves lie on the column's radial between the band's two radii, and a point along a radial moves monotonically in
/// every axis, so the band's two ends span its box. A tube whose widened box misses it is farther than its radius from
/// every such cell and opens none of them.
fn tubes_near_column(tubes: &[Tube], dir: [Gi; 3], h: Gi, charter: &CellCharter) -> Vec<Tube> {
    let low = point_at(dir, (h - charter.cave_max) >> LENGTH_BITS);
    let high = point_at(dir, ((h - charter.cave_min) >> LENGTH_BITS) + Gi::ONE);
    tubes
        .iter()
        .filter(|t| {
            let reach = t.radius_steps + Gi::new(TUBE_BOX_MARGIN_STEPS);
            (0..3).all(|k| {
                let (c_lo, c_hi) = (lesser(low[k], high[k]), greater(low[k], high[k]));
                let (t_lo, t_hi) = (lesser(t.start[k], t.end[k]), greater(t.start[k], t.end[k]));
                (c_hi >= t_lo - reach) & (c_lo <= t_hi + reach)
            })
        })
        .copied()
        .collect()
}

/// A box of cavern nodes on ONE face's global node grid: the nodes from `node0` over `dims`, each
/// the field at the node's own direction and corner radius. The chunk's own lattice, the halo's
/// extension of it, and the small lattices a partial chunk builds over a partner face's columns are
/// all this one type, so every cell reads its nodes through one trilinear rule.
pub(crate) struct NodeLattice {
    pub face: Face,
    pub node0: [i32; 3],
    pub dims: [usize; 3],
    /// The field at each node, at the noise's fraction bits.
    pub values: Vec<Gi>,
}

impl NodeLattice {
    /// Build the lattice: every node evaluated, in `(c, b, a)` order.
    pub(crate) fn build(
        body: &BodyDefinition,
        rung: u8,
        face: Face,
        node0: [i32; 3],
        dims: [usize; 3],
    ) -> NodeLattice {
        // The plan charter once per lattice, never once per node: the card's node pass reads the
        // same row for the whole dispatch.
        let charter = body.plan_charter(rung, face);
        let s = CAVERN_STRIDE as i32;
        let mut values = Vec::with_capacity(dims[0] * dims[1] * dims[2]);
        let mut nc = 0;
        while nc < dims[2] {
            let k = (node0[2] + nc as i32) * s;
            let r = Gi::new(body.ladder.corner_radius_steps(k, rung));
            let mut nb = 0;
            while nb < dims[1] {
                let j = (node0[1] + nb as i32) * s;
                let mut na = 0;
                while na < dims[0] {
                    let i = (node0[0] + na as i32) * s;
                    values.push(node_value(&charter, face, i, j, r));
                    na += 1;
                }
                nb += 1;
            }
            nc += 1;
        }
        NodeLattice {
            face,
            node0,
            dims,
            values,
        }
    }

    /// A lattice with no nodes, for a rung where caverns do not carve (never read).
    pub(crate) fn empty(face: Face) -> NodeLattice {
        NodeLattice {
            face,
            node0: [0; 3],
            dims: [0; 3],
            values: Vec::new(),
        }
    }

    /// The field at a global cell of this face, interpolated from the eight nodes around it with
    /// weights that are multiples of `1/CAVERN_STRIDE`: the stride is a power of two, so each weight
    /// is an exact word at the noise's fraction bits — the same number on every target, and the same
    /// number from whichever lattice holds the nodes.
    ///
    /// ★ NO `/` AND NO `%` (ruling F7): the stride is a power of two, so the node a cell sits in is an
    /// arithmetic SHIFT and the weight inside the node pair is a MASK. The shift and the mask carry
    /// FLOOR semantics on both sides of zero, which is what a halo wants: a cell at `−1` reads the node
    /// pair `(−1, 0)` with the weight three quarters, instead of the truncating divide's pair `(0, 1)`
    /// with the weight minus one quarter — an EXTRAPOLATION past the field's own node. (A cell index is
    /// non-negative on every path the generator walks today, so this changes no byte of the world; it
    /// is the arithmetic a GPU kernel can run, and it is right where the float recipe was wrong.)
    #[inline]
    pub(crate) fn value_at(&self, cell: [i32; 3]) -> Gi {
        let node = |v: i32| v >> CAVERN_STRIDE_LOG2;
        let (na, nb, nc) = (
            (node(cell[0]) - self.node0[0]) as usize,
            (node(cell[1]) - self.node0[1]) as usize,
            (node(cell[2]) - self.node0[2]) as usize,
        );
        let at =
            |x: usize, y: usize, z: usize| self.values[(z * self.dims[1] + y) * self.dims[0] + x];
        let mask = CAVERN_STRIDE as i32 - 1;
        let weight = |v: i32| Gi::new(i64::from(v & mask)) << (LENGTH_BITS - CAVERN_STRIDE_LOG2);
        trilinear8(
            [
                at(na, nb, nc),
                at(na + 1, nb, nc),
                at(na, nb + 1, nc),
                at(na + 1, nb + 1, nc),
                at(na, nb, nc + 1),
                at(na + 1, nb, nc + 1),
                at(na, nb + 1, nc + 1),
                at(na + 1, nb + 1, nc + 1),
            ],
            [weight(cell[0]), weight(cell[1]), weight(cell[2])],
        )
    }
}

/// The lattices of every PARTNER face present among `sites` (a partial chunk's columns beyond its
/// face, or a halo across a seam): one per face, over the node range those columns need, on the
/// radial node range `[k_node0, k_node0 + k_dims)`.
pub(crate) fn foreign_extents(
    my_face: Face,
    sites: &[crate::lattice::Site],
    k_node0: i32,
    k_dims: usize,
) -> Vec<crate::lattice::LatticeExtent> {
    // The node a face index sits in: the stride's shift, as `NodeLattice::value_at` reads it.
    let node = |v: i32| v >> CAVERN_STRIDE_LOG2;
    let mut out = Vec::new();
    for face in Face::ALL {
        if face == my_face {
            continue;
        }
        let mut lo = [i32::MAX; 2];
        let mut hi = [i32::MIN; 2];
        let mut any = false;
        for site in sites {
            if site.face == face.index() {
                lo = [lo[0].min(site.i), lo[1].min(site.j)];
                hi = [hi[0].max(site.i), hi[1].max(site.j)];
                any = true;
            }
        }
        if any {
            let node0 = [node(lo[0]), node(lo[1]), k_node0];
            out.push(crate::lattice::LatticeExtent {
                face,
                node0,
                dims: [
                    (node(hi[0]) - node0[0] + 2) as usize,
                    (node(hi[1]) - node0[1] + 2) as usize,
                    k_dims,
                ],
            });
        }
    }
    out
}

/// The cavern value of a cell by its SITE: the chunk's own lattice for a cell of its face, the
/// partner's lattice for a cell across a seam. A corner PHANTOM has no lattice and no cave: the
/// extractor never reads a phantom's bytes (its corner group is a prism of the three real columns),
/// so its value is zero by rule. The same rule from a partial chunk's cell pass and from the halo,
/// so a cell beyond the face IS the partner's cell, byte for byte.
#[inline]
pub(crate) fn cavern_of(
    own: &NodeLattice,
    foreign: &[NodeLattice],
    site: crate::lattice::Site,
    k: i32,
) -> Gi {
    if site.face == own.face.index() {
        return own.value_at([site.i, site.j, k]);
    }
    for lattice in foreign {
        if site.face == lattice.face.index() {
            return lattice.value_at([site.i, site.j, k]);
        }
    }
    Gi::ZERO
}

/// The cavern field at one global node: the node's own direction on its face, at the corner
/// radius `r` (in whole gap steps) of its radial index. Shared by the cell pass and the halo.
pub(crate) fn node_value(charter: &PlanCharter, face: Face, i: i32, j: i32, r: Gi) -> Gi {
    vd_recipe::plan::node_value(charter, i32::from(face.index()), i, j, r)
}

/// What a cell's column and radial layer state about it: the inputs of the per-cell tail.
pub(crate) struct CellSite {
    /// The column's direction, at the bend's fraction bits.
    pub dir: [Gi; 3],
    /// The column's surface radius, in gap steps at [`LENGTH_BITS`].
    pub h: Gi,
    pub biome: Biome,
    /// The cell centre's radius in WHOLE gap steps — exact.
    pub r_steps: Gi,
    /// ★ The column's ROCK PROVINCE (slice 8d step 2), as the charter's rock map indexes it.
    pub province: Gi,
}

/// ★ THE PER-CELL TAIL IS THE RECIPE'S KERNEL (ruling F7, step G1). This function only names the
/// crate's own types on either side of `vd_recipe::cell::cell_word`: the charter and the cell's
/// numbers go in as words, one word comes back, and the substance code becomes a [`Stratum`] again.
/// So the cell pass, the halo (slice 6) and the shader all run ONE arithmetic, and a halo cell one
/// chunk computes is byte-identical to the same cell in the chunk that owns it.
///
/// **Example.** The cell under the pilot's boots is asked by the shard for collision and by the
/// card for the picture. Both calls land here, and here they land on the same function.
#[inline]
pub(crate) fn finish_cell(
    charter: &CellCharter,
    site: &CellSite,
    value: Gi,
    tubes: &[Tube],
) -> Cell {
    cell_of_word(cell_word(
        charter,
        &CellAt {
            dir: site.dir,
            h: site.h,
            biome: Gi::new(site.biome as i64),
            r_steps: site.r_steps,
            // ★ NO COLUMN STATES A WATER (2026-09-28, ruling B22 step 1): every cell over the
            // ground is air until the one-volume fill step.
            water: Gi::ZERO,
            province: site.province,
        },
        value,
        tubes,
    ))
}

/// Generate one chunk; `None` for a key outside the body's ladder. The column pass and the cell
/// pass in one call, for a host that needs one chunk.
#[must_use]
pub fn generate(
    body: &BodyDefinition,
    field: Option<&dyn crate::artifact::ZField>,
    key: ChunkKey,
) -> Option<ChunkLattice> {
    let column = column_field(body, field, key.face, key.rung, key.x, key.y)?;
    generate_in(body, &column, key.z)
}

#[cfg(test)]
mod tests {
    //! ★ A TEST MAY DIVIDE (ruling F7's rule is about the SHIPPED path, not the measurement): a test
    //! states the exact quotient a reciprocal stands for, and a fixture picks its sample columns with a
    //! remainder. Neither runs in a kernel.
    #![allow(
        clippy::integer_division,
        clippy::modulo_arithmetic,
        reason = "a test states an exact quotient or picks a sample column; never a kernel's path"
    )]
    use super::*;
    use crate::home::home_planet;
    use vd_seed::ladder::cell_m;

    fn key(face: Face, rung: u8, x: i32, y: i32, z: i32) -> ChunkKey {
        ChunkKey {
            face,
            rung,
            x,
            y,
            z,
        }
    }

    fn surface_z(m: &BodyDefinition, face: Face, rung: u8, x: i32, y: i32) -> i32 {
        crate::digest::surface_chunk_z(m, face, rung, x, y)
    }

    /// ★ THE FINE GROUND IN A CHUNK (B1 (g)): a column whose field holds its fine height stands on it with NO noise
    /// octave (the surface is the bench over the radius and the height alone), and a column whose tile is missing makes
    /// no chunk, so the coarser rung stands.
    #[test]
    fn a_column_on_held_fine_ground_reads_it_with_no_octave_and_a_missing_tile_makes_no_chunk() {
        use crate::fine::l1::TileKey;
        use crate::fine::read::test_field::OneFineRead;
        let body = home_planet();
        let face = Face::from_index(0).expect("a face");
        let z0 = Gi::new(250 * STEPS_PER_M) << LENGTH_BITS;
        let held = OneFineRead(FineZ::Held(z0));
        let chunk = column_field(&body, Some(&held), face, 3, 10, 12).expect("built");
        let want = vd_recipe::terrace::terrace(&body.terrace_at(3), body.radius + z0);
        assert_eq!(chunk.columns.iter().filter(|c| c.1 != want).count(), 0);
        let missing = OneFineRead(FineZ::Missing(TileKey { face, tx: 0, ty: 0 }));
        assert!(column_field(&body, Some(&missing), face, 3, 10, 12).is_none());
    }

    /// ★ THE PATCH READS THE COLUMN RULE (ruling B124): over a chunk's own columns a patch answers the column pass's very
    /// surfaces and the axis sums its directions are the root of, past them its neighbour's (and across the face's seam
    /// its partner's), and a patch on a missing tile or off the body answers nothing.
    #[test]
    fn a_patch_of_columns_answers_the_column_pass_and_its_neighbours() {
        use crate::fine::l1::TileKey;
        use crate::fine::read::test_field::OneFineRead;
        let m = home_planet();
        let (face, rung, x, y) = (Face::PosY, 5u8, 40, 21);
        let own = column_field(&m, None, face, rung, x, y).expect("a column");
        let next = column_field(&m, None, face, rung, x + 1, y).expect("a column");
        // Columns −1..=62 of `x`: the halo's −1 from `x − 1`, the core from `x`, 62 the first of `x + 1`.
        let patch = column_patch(
            &m,
            None,
            (face, rung),
            (x, y),
            (0, 0),
            (CHUNK_EDGE + 1, CHUNK_EDGE),
        )
        .expect("a patch");
        for b in 0..CHUNK_EDGE {
            for a in 0..CHUNK_EDGE {
                let p = patch[b * (CHUNK_EDGE + 1) + a];
                let c = own.columns[b * CHUNK_EDGE + a];
                assert_eq!(
                    (vd_recipe::bend::normalise(p.0), p.1),
                    (c.0, c.1),
                    "column ({a}, {b})"
                );
                assert_eq!(p.2, own.sites[b * CHUNK_EDGE + a]);
            }
            let p = patch[b * (CHUNK_EDGE + 1) + CHUNK_EDGE];
            let c = next.columns[b * CHUNK_EDGE];
            assert_eq!(
                (vd_recipe::bend::normalise(p.0), p.1),
                (c.0, c.1),
                "the neighbour's first column, row {b}"
            );
        }
        // The surface point stands on the column's integer direction at its radius, to the direction's own unit (2⁻⁴⁰).
        let (axes, h, _) = patch[0];
        let pt = surface_point_m(axes, h);
        let r = (pt[0] * pt[0] + pt[1] * pt[1] + pt[2] * pt[2]).sqrt();
        let want = crate::units::metres_of_fixed(h, LENGTH_BITS);
        assert!((r - want).abs() < want * 1e-9);
        let dir = own.columns[0].0;
        for (c, d) in pt.iter().zip(dir) {
            let unit = d.raw() as f64 / f64::from(1u32 << 20) / f64::from(1u32 << 20);
            assert!((c / r - unit).abs() < 1e-11, "{c} {r} {unit}");
        }
        // Across the face's first edge: the partner face's columns, read the same way.
        let seam = column_patch(&m, None, (face, rung), (0, y), (-3, 0), (3, 1)).expect("a patch");
        assert!(seam.iter().all(|c| c.2.face != face.index()));
        // A missing tile, and a chunk column off the body.
        let missing = OneFineRead(FineZ::Missing(TileKey { face, tx: 0, ty: 0 }));
        assert!(column_patch(&m, Some(&missing), (face, 3), (10, 12), (0, 0), (2, 2)).is_none());
        assert!(column_patch(&m, None, (face, rung), (-1, 0), (0, 0), (1, 1)).is_none());
    }

    /// The column of the first `count` sampled columns whose surface stands deepest under the sea,
    /// by the column pass alone (cheap), with how deep.
    fn deepest_sea_column(m: &BodyDefinition, rung: u8, count: i32) -> (Face, i32, i32, Gi) {
        let chunks = m.ladder.cells_per_edge(rung) as i32 / CHUNK_EDGE as i32;
        let mut best = (Face::PosX, 0, 0, Gi::ZERO);
        let mut i = 0;
        while i < count {
            let face = Face::ALL[(i % 6) as usize];
            let x = (i * 7919) % chunks;
            let y = (i * 104_729) % chunks;
            let column = column_field(m, None, face, rung, x, y).expect("a column");
            let depth = m.sea_radius - column.highest;
            if (i == 0) | (depth > best.3) {
                best = (face, x, y, depth);
            }
            i += 1;
        }
        best
    }

    /// A whole number of metres as gap steps at the length format's fraction bits.
    fn s(metres: i64) -> Gi {
        Gi::new(metres * STEPS_PER_M) << LENGTH_BITS
    }

    /// ★ THE CHARTER'S PACKED ROWS ARE THE DEPTH TABLE — every biome, every whole metre the table
    /// covers and one past its end, on three bodies whose seeds draw different sediments and
    /// different bedrock. The recipe's kernel reads the rows and never this crate's table, so this
    /// is the measurement that the two say the same thing; without it a renumbering of the
    /// substances would move the world's bytes and nothing would go red.
    #[test]
    fn the_charters_packed_rows_read_what_the_depth_table_reads() {
        for seed in [0x5EEDu64, 0xA11CE, 0xF00D] {
            let m = BodyDefinition::from_seed(seed, 6_371_000.0, crate::home::home_facts())
                .expect("a body");
            let charter = charter_of(&m, 0, CHUNK_EDGE);
            let deepest = m.strata.max_depth_m() + 5;
            // A radius inside the body's own relief, so the bed index is a real one.
            let r = m.radius;
            let basement = Gi::new(i64::from(crate::strata::DEFAULT_PROVINCE.code()));
            for biome in Biome::ALL {
                let mut depth = 0u32;
                while depth <= deepest {
                    let code = charter
                        .stratum_code(
                            Gi::new(biome as i64),
                            Gi::new(i64::from(depth)),
                            basement,
                            r,
                        )
                        .raw() as u8;
                    // ★ THE THIRD BAND IS THE ROCK MAP'S (slice 8d step 2): inside the veneer's
                    // deepest band the kernel answers the BED's rock at this radius, not the body's
                    // one sediment. Above and below that band the depth table still holds.
                    let sediment_band = (depth >= m.strata.topsoil_m + m.strata.subsoil_m)
                        & (depth < m.strata.max_depth_m());
                    let want = if sediment_band {
                        Stratum::from_code(charter.bed_rock(basement, r).raw() as u8)
                    } else {
                        Some(m.strata.at(biome, depth))
                    };
                    assert_eq!(
                        Stratum::from_code(code),
                        want,
                        "seed {seed:x}, {biome:?} at {depth} m"
                    );
                    depth += 1;
                }
            }
            // ★ THE ROCK IS ONE OF THE PROVINCE'S OWN FOUR, and the map covers every province.
            for p in crate::strata::Province::ALL {
                let word = Gi::new(i64::from(p.code()));
                let rock = Stratum::from_code(charter.bed_rock(word, r).raw() as u8);
                assert!(
                    p.rocks().iter().any(|&s| Some(s) == rock),
                    "{p:?} reads {rock:?}, which is not one of its four"
                );
            }
            // ★ THE CHARTER STATES NO SEA (2026-09-28, ruling B22 step 1), whatever the body's
            // own: a cell under a stated sea's level is air, and the codes still name the two
            // fluids the one-volume fill step will need.
            let wet = m.with_sea_m(Some(0));
            let charter_wet = charter_of(&wet, 0, CHUNK_EDGE);
            assert_eq!(charter_wet.sea_radius, Gi::ZERO);
            assert_eq!(
                charter_wet.fluid_code(wet.sea_radius - Gi::ONE).raw() as u8,
                Stratum::Air.code()
            );
            assert_eq!(charter.sea_radius, Gi::ZERO);
            assert_eq!(charter.fluid_code(Gi::ONE).raw() as u8, Stratum::Air.code());
            assert_eq!(charter.water_code.raw() as u8, Stratum::Water.code());
            // The bedrock the skip writes is the table's own deepest answer.
            assert_eq!(
                below_surface_cell(&charter).stratum,
                m.strata.at(Biome::Grassland, deepest)
            );
            // ★ EVERY BIOME READS ITS OWN ROW, AND NO TWO SHARE ONE. The kernel picks a row by a
            // MASK over the biome's own discriminant, so a row that folded onto another's would
            // read the wrong substance for a whole climate and nothing would go red. Two
            // measurements say it cannot: the row a biome picks is the row AT ITS DISCRIMINANT,
            // and the four topsoils are four different substances.
            let mut topsoils = std::collections::BTreeSet::new();
            for biome in Biome::ALL {
                let row = charter.strata[biome as usize];
                let picked =
                    charter.stratum_code(Gi::new(biome as i64), Gi::ZERO, basement, m.radius);
                assert_eq!(
                    picked,
                    (row >> vd_recipe::cell::ROW_TOPSOIL) & Gi::new(0xFF),
                    "seed {seed:x}, {biome:?} reads the row at its own discriminant"
                );
                assert!(
                    topsoils.insert(picked),
                    "seed {seed:x}, {biome:?} shares its row with another biome"
                );
            }
            assert_eq!(topsoils.len(), Biome::ALL.len());
        }
    }

    /// A GARBLED WORD IS REFUSED, NEVER A PANIC (the decode is total): a low byte no stratum owns
    /// reads solid rock, and every byte a charter can write reads its own stratum.
    #[test]
    fn a_cell_word_whose_code_names_no_stratum_reads_the_refused_rock() {
        let word = |code: i64, gap: i64| vd_recipe::cell::pack(Gi::new(code), Gi::new(gap));
        // Every code this crate's own charter can write reads back as itself.
        for stratum in Stratum::ALL {
            let cell = cell_of_word(word(i64::from(stratum.code()), -7));
            assert_eq!(cell.stratum, stratum);
            assert_eq!(cell.gap, -7);
        }
        // A byte past the last stratum, and the widest byte a word can carry: refused, not a panic,
        // and the gap still reads what the word says.
        let past = Stratum::ALL.len() as i64;
        assert_eq!(cell_of_word(word(past, 42)).stratum, REFUSED_STRATUM);
        assert_eq!(cell_of_word(word(past, 42)).gap, 42);
        assert_eq!(cell_of_word(word(255, 0)).stratum, REFUSED_STRATUM);
        assert!(REFUSED_STRATUM.is_solid(), "a refusal is never a hole");
    }

    #[test]
    fn the_gap_quantises_to_a_signed_byte_and_clamps() {
        // The steps arrive already floored by the one shift, so this is the clamp and nothing else.
        assert_eq!(quantise_gap(Gi::ZERO), 0, "on the surface: zero, and air");
        assert_eq!(quantise_gap(Gi::new(-39)), -39);
        assert_eq!(quantise_gap(Gi::new(64)), 64);
        assert_eq!(
            quantise_gap(Gi::new(128)),
            127,
            "one cell clamps to the top code, one step short"
        );
        assert_eq!(quantise_gap(Gi::new(-128)), -128);
        assert_eq!(quantise_gap(Gi::new(-5_000)), -128);
        assert_eq!(quantise_gap(Gi::new(9 * 128)), 127);
    }

    #[test]
    fn a_surface_chunk_is_evaluated_and_its_cells_are_rock_below_and_air_above() {
        let m = home_planet();
        let z = surface_z(&m, Face::PosX, 0, 300, 700);
        let chunk = generate(&m, None, key(Face::PosX, 0, 300, 700, z)).expect("in the ladder");
        assert_eq!(chunk.how, How::Evaluated);
        assert_eq!(chunk.cells.len(), CHUNK_CELLS);
        let mut air = 0;
        let mut rock = 0;
        let mut a = 0;
        while a < CHUNK_EDGE {
            let mut c = 0;
            while c < CHUNK_EDGE {
                let cell = chunk.cell(a, 3, c);
                if cell.stratum.is_solid() {
                    assert!(cell.gap < 0, "solid is under the surface");
                    rock += 1;
                } else {
                    assert!(cell.gap >= 0, "air is over the surface");
                    air += 1;
                }
                c += 1;
            }
            a += 1;
        }
        assert!(
            air > 0,
            "the surface passes through: {air} air, {rock} rock"
        );
        assert!(
            rock > 0,
            "the surface passes through: {air} air, {rock} rock"
        );
        assert_eq!(
            chunk,
            generate(&m, None, chunk.key).expect("again"),
            "the same bytes"
        );
        // The column pass is shared: the chunk is the same whether built alone or in the column.
        let column = column_field(&m, None, Face::PosX, 0, 300, 700).expect("a column");
        assert_eq!(generate_in(&m, &column, z), Some(chunk));
        assert!(column.lowest <= column.highest);
        assert_eq!(column.columns.len(), CHUNK_EDGE * CHUNK_EDGE);
        assert_eq!(generate_in(&m, &column, -1), None, "below the band");
        let other = column_field(&m, None, Face::PosX, 0, 301, 700).expect("a column");
        let mut short = other.clone();
        short.columns.truncate(5);
        assert_eq!(
            generate_in(&m, &short, z),
            None,
            "a broken column pass is refused"
        );
    }

    /// The refuter's finding 1: a skip must write exactly the bytes the cell pass would. Both skips,
    /// compared cell for cell against the forced cell pass, at a fine rung and at the coarsest.
    #[test]
    fn a_skipped_chunk_is_byte_identical_to_its_cell_pass() {
        let m = home_planet();
        let mut checked = 0;
        // A fine rung, a middle rung and the coarsest: the last holds only a chunk or two per column.
        for rung in [0u8, 5, m.ladder.rungs - 1] {
            // The coarsest rung has ONE column a face, so the sample column is clamped to what the
            // rung actually holds.
            let columns = (m.ladder.cells_per_edge(rung) as i32 - 1) / CHUNK_EDGE as i32;
            let (x, y) = (10.min(columns), 10.min(columns));
            let column = column_field(&m, None, Face::NegZ, rung, x, y).expect("a column");
            let top = (m.ladder.cells_in_band(rung) as i32 - 1) / CHUNK_EDGE as i32;
            let zs = surface_z(&m, Face::NegZ, rung, x, y);
            for z in [0, 1, zs - 3, zs - 1, zs + 1, zs + 3, top - 1, top] {
                if z < 0 || z > top {
                    continue;
                }
                let made = generate_in(&m, &column, z).expect("in the band");
                let forced = cell_pass(&m, &column, made.key);
                assert_eq!(
                    made.cells, forced.cells,
                    "rung {rung} z {z} ({:?}): a skip must equal the cell pass",
                    made.how
                );
                checked += 1;
            }
        }
        assert!(checked >= 16, "enough chunks compared: {checked}");
    }

    #[test]
    fn chunks_wholly_above_and_below_the_surface_skip_every_cell() {
        // A sea at the ladder radius, stated (C5: the seed draws none); the relief stands on both
        // sides of it, so some columns are under water.
        let m = home_planet().with_sea_m(Some(0));
        let z = surface_z(&m, Face::NegZ, 0, 10, 10);
        let top = (m.ladder.cells_in_band(0) as i32 - 1) / CHUNK_EDGE as i32;
        let above = generate(&m, None, key(Face::NegZ, 0, 10, 10, top)).expect("in the band");
        assert_eq!(above.how, How::AboveSurface);
        assert!(above.cells.iter().all(|c| !c.stratum.is_solid()));
        assert!(above.cells.iter().all(|c| c.gap == i8::MAX));
        let below = generate(&m, None, key(Face::NegZ, 0, 10, 10, 0)).expect("in the band");
        assert_eq!(below.how, How::BelowSurface);
        assert!(below.cells.iter().all(|c| c.gap == i8::MIN));
        assert!(
            below
                .cells
                .iter()
                .all(|c| c.stratum == m.strata.bedrock.stratum())
        );
        assert!(top > z, "the band reaches above the surface");
        // Outside the ladder: refused, never a default chunk.
        assert_eq!(
            generate(&m, None, key(Face::PosX, m.ladder.rungs, 0, 0, 0)),
            None,
            "past the top rung"
        );
        assert_eq!(generate(&m, None, key(Face::PosX, 0, -1, 0, 0)), None);
        assert_eq!(generate(&m, None, key(Face::PosX, 0, 0, -1, 0)), None);
        assert_eq!(generate(&m, None, key(Face::PosX, 0, 0, 0, -1)), None);
        assert_eq!(
            generate(&m, None, key(Face::PosX, 0, 0, 0, top + 1)),
            None,
            "past the band"
        );
        assert_eq!(
            generate(&m, None, key(Face::PosX, 0, 1 << 20, 0, 0)),
            None,
            "past the face"
        );
        assert_eq!(column_field(&m, None, Face::PosX, 0, 0, 1 << 20), None);
        // ★ THE DRY SEA FLOOR SHOWS (2026-09-28, ruling B22 step 1): a chunk above the SEABED but
        // under the SEA's level is skipped as above every surface and holds only AIR — before the
        // ruling it held water. RE-MEASURED 2026-09-16 on slice 8a stage 2 (the ridged band): the
        // deepest of 1 000 sampled columns at rung 2 (4 m cells, 248 m chunks) stands 1 382 m under
        // the sea, more than a chunk and two cells, so the first chunk above its highest surface
        // that is skipped as "above" still starts under the sea's level.
        //
        // ★ WHY THE SCAN WIDENED FROM 300 COLUMNS TO 1 000, and it is a MEASUREMENT. Ridged noise is
        // ONE-SIDED, so the ground ROSE where the crests stand while the sea's own draw did not move
        // (the sea is solved against the lifted field in stage 6, `slice_8a_design.md` §1.6). The wet
        // share of the surface therefore fell, and the SAME 300 scattered columns now meet nothing
        // deeper than 126 m — a third of a chunk. One thousand columns meet 1 382 m, and ten thousand
        // meet 2 389 m, so the deep sea is still there and the scan was simply too thin to find it.
        // (The wet share itself is UNMEASURED at this stage; stage 6 solves the sea and states it.)
        let rung = 2;
        let (face, x, y, depth) = deepest_sea_column(&m, rung, 1_000);
        let chunk_m = s(i64::from(cell_m(rung)) * CHUNK_EDGE as i64);
        let two_cells = s(2 * i64::from(cell_m(rung)));
        assert!(
            depth > chunk_m + two_cells,
            "the home planet's sea stands more than a chunk deep somewhere: {depth:?}"
        );
        let column = column_field(&m, None, face, rung, x, y).expect("a column");
        let highest_m = (column.highest >> (LENGTH_BITS + 7)).raw();
        let z_high = ((highest_m - i64::from(m.ladder.floor_m))
            / (i64::from(cell_m(rung)) * CHUNK_EDGE as i64)) as i32;
        // The chunk right above the one that holds the highest surface: on THE world (SL5, one world,
        // so this is a pinned fact, not luck) its lowest cell centre stands more than a cell over that
        // surface, and its floor is still under the sea.
        let z = z_high + 1;
        assert!(
            corner_radius(&m, z * CHUNK_EDGE as i32, rung) < m.sea_radius,
            "the chunk's floor is under the sea"
        );
        let under_sea = generate_in(&m, &column, z).expect("in the band");
        assert_eq!(under_sea.how, How::AboveSurface);
        assert!(under_sea.cells.iter().all(|c| c.stratum == Stratum::Air));
        assert!(under_sea.cells.iter().all(|c| c.gap == i8::MAX));
    }

    /// ★ A FIELD'S WATER WORDS REACH NO COLUMN AND NO CELL (2026-09-28, ruling B22 step 1). Over the
    /// same heights, dry rows, rows of the sea with the coast bit, rows of a lake 30 km over every
    /// column, and dry rows with the coast bit give ONE column field: the same surfaces, the same
    /// biomes and the same provinces. The rows' water, their facies and the mask's side word are
    /// the solve's data, and nothing reads them until the one-volume fill step. Three controls say
    /// what the old read did with each, and each could fail:
    ///
    /// 1. THE SEA'S ROWS: the shore law held every column of them UNDER the sea; every column
    ///    stands over it.
    /// 2. THE COAST BIT: the old read made every column over its water a beach of sand; a column
    ///    here is no desert.
    /// 3. THE LAKE'S ROWS: the old read filled the chunk over the ground with the lake; that chunk
    ///    holds only air.
    ///
    /// The same test states the column field's refusals: a level the lattice holds makes a column
    /// field, and a level the lattice cannot coarsen to, a cache missing the tile and a body with
    /// no macro lattice make none.
    ///
    /// **Example.** A pilot flies over the moon's stated coast: the ground under her is the solve's
    /// ground and the fine octaves over it, whatever water the rows under it state.
    #[test]
    fn a_fields_water_words_reach_no_column_and_no_cell() {
        use crate::artifact::{DRY_M, PyramidField, SparseRows, TileCache, nodes_of_chunk};
        use crate::solve::{FACIES_COAST, FACIES_LAKE, FACIES_SEA};
        let moon = crate::home::home_moon().with_sea_m(Some(-500));
        let lattice = moon.macro_lattice().expect("a lattice");
        let key = ChunkKey {
            face: Face::PosZ,
            rung: 0,
            x: 4_000,
            y: 4_000,
            z: 0,
        };
        let rows = |water: i16, facies: u8| {
            let mut field = SparseRows(Default::default(), -500);
            for node in nodes_of_chunk(&lattice, key) {
                field.0.insert(node, (0, water, facies, 0));
            }
            field
        };
        let columns = |water: i16, facies: u8| {
            column_field(
                &moon,
                Some(&rows(water, facies)),
                Face::PosZ,
                0,
                4_000,
                4_000,
            )
            .expect("columns")
        };
        let dry = columns(DRY_M, 0);
        let lake = columns(30_000, FACIES_LAKE | FACIES_COAST);
        for (water, facies) in [
            (-500, FACIES_SEA | FACIES_COAST),
            (30_000, FACIES_LAKE | FACIES_COAST),
            (DRY_M, FACIES_COAST),
        ] {
            assert_eq!(
                columns(water, facies),
                dry,
                "the rows' water {water} and facies {facies:#x}"
            );
        }
        // 1 and 2: every column stands over the stated sea, and one is no desert.
        assert!(dry.columns.iter().all(|c| c.1 > moon.sea_radius));
        assert!(dry.columns.iter().any(|c| c.2 != Biome::Desert));
        // 3: the chunk right over the highest column, under the lake's level, holds only air.
        let level = moon.radius + (Gi::new(30_000 * STEPS_PER_M) << LENGTH_BITS);
        let highest_m = (lake.highest >> (LENGTH_BITS + 7)).raw();
        let z = ((highest_m - i64::from(moon.ladder.floor_m))
            / (i64::from(cell_m(0)) * CHUNK_EDGE as i64)) as i32
            + 1;
        assert!(corner_radius(&moon, (z + 1) * CHUNK_EDGE as i32, 0) < level);
        let over = generate_in(&moon, &lake, z).expect("in the band");
        assert_eq!(over.how, How::AboveSurface);
        assert!(over.cells.iter().all(|c| c.stratum == Stratum::Air));
        // The refusals, and one level the lattice holds.
        let coarse = lattice.coarser(1).expect("a level");
        let level_1 = PyramidField {
            level: 1,
            z_m: vec![0; coarse.node_count()],
            water_m: vec![],
            coast: None,
            counts: None,
        };
        assert!(column_field(&moon, Some(&level_1), Face::PosZ, 0, 4_000, 4_000).is_some());
        let level_9 = PyramidField {
            level: 9,
            z_m: vec![],
            water_m: vec![],
            coast: None,
            counts: None,
        };
        assert!(column_field(&moon, Some(&level_9), Face::PosZ, 0, 4_000, 4_000).is_none());
        let torn = TileCache::new(lattice.edge);
        assert!(column_field(&moon, Some(&torn), Face::PosZ, 0, 4_000, 4_000).is_none());
        let rock = moon.without_macro_lattice();
        assert!(rock.macro_lattice().is_none());
        assert!(column_field(&rock, Some(&torn), Face::PosZ, 0, 0, 0).is_none());
    }

    /// ★ THE DRY SEA FLOOR SHOWS AT A COARSE RUNG TOO (2026-09-28, ruling B22 step 1): the deepest
    /// sampled column's surface chunk stands under the stated sea's level and holds rock and AIR
    /// over it, and no cell of it is water. RED before the ruling: that chunk held water over its
    /// rock.
    #[test]
    fn a_coarse_rung_evaluates_the_same_surface_and_its_sea_floor_is_dry() {
        let m = home_planet().with_sea_m(Some(0));
        let rung = 3;
        let z = surface_z(&m, Face::PosY, rung, 20, 20);
        let chunk = generate(&m, None, key(Face::PosY, rung, 20, 20, z)).expect("in the ladder");
        assert_eq!(chunk.how, How::Evaluated);
        assert_eq!(chunk.cells.len(), CHUNK_CELLS);
        let (face, x, y, depth) = deepest_sea_column(&m, rung, 300);
        assert!(
            depth > Gi::ZERO,
            "the home planet's ground dips under the stated sea"
        );
        let zs = surface_z(&m, face, rung, x, y);
        let floor = generate(&m, None, key(face, rung, x, y, zs)).expect("in the ladder");
        assert!(floor.cells.iter().all(|c| c.stratum != Stratum::Water));
        assert!(
            floor.cells.iter().any(|c| c.stratum.is_solid()),
            "the sea floor is rock"
        );
        assert!(
            floor.cells.iter().any(|c| c.stratum == Stratum::Air),
            "and air stands over it"
        );
    }

    /// ★ FAILING FIRST (slice 8d step 2): THE SUBSTANCE STANDS AT A FIXED RADIUS, NOT AT A DEPTH.
    ///
    /// One real chunk of the home planet at the metre rung, read cell by cell. Four statements,
    /// each of which could fail.
    ///
    /// 1. INSIDE THE VENEER'S DEEPEST BAND every cell of one radial layer reads ONE substance,
    ///    whatever its column's surface height — which is what makes a tread run along a whole
    ///    hillside. Before this step the band read the body's ONE sediment, so this would have
    ///    passed for the wrong reason; statement 3 is what says the rock is really the bed's.
    /// 2. That substance is the bed's own rock at the layer's radius.
    /// 3. A HARD bed reads one of the province's hard pair and a SOFT bed one of its soft pair, and
    ///    the chunk meets both.
    /// 4. BELOW THE VENEER every cell is the body's own bedrock, with no lookup.
    ///
    /// RED before this step: the veneer's band answered `body.strata.sediment` at every radius.
    #[test]
    fn the_veneers_substance_reads_the_bed_at_the_cells_own_radius() {
        let m = home_planet();
        let rung = 0u8;
        let (x, y) = (40, 41);
        let z = surface_z(&m, Face::PosZ, rung, x, y);
        let column = column_field(&m, None, Face::PosZ, rung, x, y).expect("a column");
        let charter = charter_of(&m, rung, CHUNK_EDGE);
        let basement = Gi::new(i64::from(crate::strata::DEFAULT_PROVINCE.code()));
        let rocks = crate::strata::DEFAULT_PROVINCE.rocks();
        let band_start = m.strata.topsoil_m + m.strata.subsoil_m;
        let band_end = m.strata.max_depth_m();
        let mut hard = 0;
        let mut soft = 0;
        let mut deep = 0;
        let mut layers = 0;
        // The chunks from the surface down: the veneer is tens of metres deep, so a few chunks of
        // 62 m cover it and the one below is past it.
        for dz in 0..3i32 {
            let chunk = generate_in(&m, &column, z - dz).expect("in the band");
            let k0 = (z - dz) * CHUNK_EDGE as i32;
            for c in 0..CHUNK_EDGE {
                let r = cell_radius(&m, k0 + c as i32, rung);
                let want = charter.bed_rock(basement, r);
                let rock = Stratum::from_code(want.raw() as u8).expect("a named rock");
                let mut seen_in_band = 0;
                for n in 0..CHUNK_EDGE * CHUNK_EDGE {
                    let (_, h, _) = column.columns[n];
                    if h <= r {
                        continue;
                    }
                    let depth_m = ((h - r) >> (LENGTH_BITS + 7)).raw();
                    let cell = chunk.cells[(c * CHUNK_EDGE * CHUNK_EDGE) + n];
                    // A CAVE takes the cell out of the reading: the carvers answer air wherever a
                    // room opens, whatever the bed under it says.
                    if cell.stratum == Stratum::Air {
                        continue;
                    }
                    if (depth_m >= i64::from(band_start)) & (depth_m < i64::from(band_end)) {
                        // (1) and (2): one rock over the whole layer, and it is the bed's.
                        assert_eq!(
                            cell.stratum, rock,
                            "layer {c} cell {n} at depth {depth_m} m"
                        );
                        seen_in_band += 1;
                    } else if depth_m >= i64::from(band_end) {
                        // (4) below the veneer: the body's bedrock, and never a bed's rock.
                        assert_eq!(
                            cell.stratum,
                            m.strata.bedrock.stratum(),
                            "layer {c} cell {n}"
                        );
                        deep += 1;
                    }
                }
                if seen_in_band > 0 {
                    layers += 1;
                    // (3) the half the bed's own hardness names: the hard pair or the soft pair.
                    let is_hard = vd_recipe::terrace::bed_hardness(
                        m.terrace_at(rung).hardness_seed.raw() as u64,
                        vd_recipe::terrace::bed_of(charter.bed_datum, charter.bed_spacing_recip, r),
                    ) > Gi::ZERO;
                    hard += i32::from(is_hard);
                    soft += i32::from(!is_hard);
                    let pair = [[rocks[0], rocks[1]], [rocks[2], rocks[3]]][usize::from(is_hard)];
                    assert!(
                        (rock == pair[0]) | (rock == pair[1]),
                        "a bed (hard: {is_hard}) reads {rock:?}"
                    );
                }
            }
        }
        assert!(layers > 20, "layers inside the veneer's band: {layers}");
        assert!(hard + soft == layers, "every layer read its own half");
        assert!(deep > 0, "a cell below the veneer was met: {deep}");
        // (3) BOTH HALVES ARE REACHABLE on this body's own bed stack. Three chunks span under two
        // of its 138 m beds, so the chunk scan above may meet one half only; the radius scan says
        // the other half is a rock the same hillside reads a hundred metres higher.
        let mut hard_radii = 0;
        let mut soft_radii = 0;
        let mut step = 0i64;
        while step < 400 {
            let r = column.lowest + (Gi::new(step * 128 * 20) << LENGTH_BITS);
            let rock = Stratum::from_code(charter.bed_rock(basement, r).raw() as u8)
                .expect("a named rock");
            if (rock == rocks[2]) | (rock == rocks[3]) {
                hard_radii += 1;
            } else {
                soft_radii += 1;
            }
            step += 1;
        }
        assert!(hard_radii > 50, "hard beds over the scan: {hard_radii}");
        assert!(soft_radii > 50, "soft beds over the scan: {soft_radii}");
    }

    /// ★ FAILING FIRST (slice 8d step 2): THE PROVINCE RIDES FROM THE ROW INTO THE CELL. Two
    /// columns of one stated province read one rock at one radius; the SAME columns under another
    /// province read that province's own rock instead. A stated field, so no solve runs.
    #[test]
    fn a_stated_province_decides_which_rock_the_veneer_holds() {
        use crate::artifact::{DRY_M, SparseRows, nodes_of_chunk};
        let moon = crate::home::home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let rung = 0u8;
        let key_at = |x: i32, y: i32| ChunkKey {
            face: Face::PosZ,
            rung,
            x,
            y,
            z: 0,
        };
        // One field per province, the same heights under both, so only the rock can differ.
        let field_of = |province: crate::strata::Province| {
            let mut rows = SparseRows::default();
            for (x, y) in [(4_000, 4_000), (4_001, 4_040)] {
                for node in nodes_of_chunk(&lattice, key_at(x, y)) {
                    rows.0.insert(node, (0, DRY_M, 0, province.code()));
                }
            }
            rows
        };
        let shelf = field_of(crate::strata::Province::FlatShelf);
        let rift = field_of(crate::strata::Province::RiftBasalt);
        let charter = charter_of(&moon, rung, CHUNK_EDGE);
        let band_start = moon.strata.topsoil_m + moon.strata.subsoil_m;
        let band_end = moon.strata.max_depth_m();
        let mut met = 0;
        for (x, y) in [(4_000, 4_000), (4_001, 4_040)] {
            let shelf_col =
                column_field(&moon, Some(&shelf), Face::PosZ, rung, x, y).expect("a column");
            let rift_col =
                column_field(&moon, Some(&rift), Face::PosZ, rung, x, y).expect("a column");
            // The chunk that holds the columns' own surfaces. The field states `Z`, so the recipe's
            // own relief names another chunk and a scan there would meet no veneer at all.
            let highest_m = (shelf_col.highest >> (LENGTH_BITS + 7)).raw();
            let z = ((highest_m - i64::from(moon.ladder.floor_m))
                / (i64::from(cell_m(rung)) * CHUNK_EDGE as i64)) as i32;
            // The row's province really reached the column.
            assert_eq!(
                shelf_col.province[0],
                Gi::new(i64::from(crate::strata::Province::FlatShelf.code()))
            );
            let a = generate_in(&moon, &shelf_col, z).expect("in the band");
            let b = generate_in(&moon, &rift_col, z).expect("in the band");
            let k0 = z * CHUNK_EDGE as i32;
            for c in 0..CHUNK_EDGE {
                let r = cell_radius(&moon, k0 + c as i32, rung);
                let want = |p: crate::strata::Province| {
                    Stratum::from_code(
                        charter.bed_rock(Gi::new(i64::from(p.code())), r).raw() as u8
                    )
                    .expect("a named rock")
                };
                let shelf_rock = want(crate::strata::Province::FlatShelf);
                let rift_rock = want(crate::strata::Province::RiftBasalt);
                for n in 0..CHUNK_EDGE * CHUNK_EDGE {
                    let (_, h, _) = shelf_col.columns[n];
                    if h <= r {
                        continue;
                    }
                    let depth_m = ((h - r) >> (LENGTH_BITS + 7)).raw();
                    if (depth_m < i64::from(band_start)) | (depth_m >= i64::from(band_end)) {
                        continue;
                    }
                    let at = c * CHUNK_EDGE * CHUNK_EDGE + n;
                    // A cave answers air whatever the bed says; it is not this reading.
                    if a.cells[at].stratum == Stratum::Air {
                        continue;
                    }
                    assert_eq!(a.cells[at].stratum, shelf_rock);
                    assert_eq!(b.cells[at].stratum, rift_rock);
                    // The shelf's four rocks and the rift's four share none, so the two differ.
                    assert_ne!(shelf_rock, rift_rock);
                    met += 1;
                }
            }
        }
        assert!(met > 10, "cells inside the veneer's band: {met}");
    }

    #[test]
    fn caves_hollow_some_cells_under_a_fine_surface_and_none_at_a_coarse_rung() {
        let m = home_planet();
        let z = surface_z(&m, Face::PosZ, 0, 40, 41);
        let column = column_field(&m, None, Face::PosZ, 0, 40, 41).expect("a column");
        assert!(z >= 6, "the surface chunk sits well above the floor");
        let mut hollow = 0;
        let mut dz = 1;
        while dz <= 6 {
            let ch = generate_in(&m, &column, z - dz).expect("in the band");
            // A cave cell is air with a non-negative gap; a bedrock chunk holds none.
            hollow += ch
                .cells
                .iter()
                .filter(|c| c.stratum == Stratum::Air)
                .filter(|c| c.gap >= 0)
                .count();
            dz += 1;
        }
        assert!(hollow > 0, "some cave cells under the fine surface");
        // At a coarse rung the same ground carries no cave: the cell is wider than the detail.
        let rung = m.ladder.rungs - 1;
        assert!(!tubes_carve_at(&m, rung));
        assert!(!caverns_carve_at(&m, rung));
        let zc = surface_z(&m, Face::PosZ, rung, 0, 0);
        let coarse = generate(&m, None, key(Face::PosZ, rung, 0, 0, zc)).expect("in the ladder");
        assert_eq!(coarse.how, How::Evaluated);
    }

    /// The refuter's finding 2: the cavern field is one global field. Two neighbouring chunks sample
    /// the same global nodes, so a cell reads the same value whichever chunk holds it, and the
    /// interpolation is exact on every node.
    /// ★ TWO NEIGHBOURS AGREE ON THEIR SHARED COLUMN UNDER THE ARTIFACT (2026-09-20): the left
    /// chunk's halo column past its edge is the right chunk's own first column — the same height,
    /// the same biome, the same direction — at a fine rung (the rows) and a coarse one (a pyramid
    /// level). Before this the halo read the recipe's relief while the core read the artifact,
    /// and every chunk edge was a crack the pilot-eye capture measured from 20 km.
    #[test]
    fn two_neighbours_agree_on_their_shared_column_under_the_artifact() {
        use crate::home::{HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words};
        use crate::lattice::{HALO, SampleBox, box_columns};
        use crate::solve::Schedule;
        let moon = home_moon();
        let lattice = moon.macro_lattice().expect("a lattice");
        let words = home_moon_solve_words();
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            crate::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact =
            crate::artifact::Artifact::of(&state, &facies, &climate, words.water_km3 > 0);
        let level1 = crate::artifact::PyramidField::of(&artifact, 1, &artifact.coast_counts())
            .expect("level 1");
        let edge = CHUNK_EDGE as i32;
        for (rung, field, x, y) in [
            (3u8, &artifact as &dyn crate::artifact::ZField, 40i32, 41i32),
            (11u8, &level1 as &dyn crate::artifact::ZField, 1, 1),
        ] {
            let key = |x: i32| ChunkKey {
                face: Face::PosZ,
                rung,
                x,
                y,
                z: 0,
            };
            let left_columns =
                column_field(&moon, Some(field), Face::PosZ, rung, x, y).expect("columns");
            let right_columns =
                column_field(&moon, Some(field), Face::PosZ, rung, x + 1, y).expect("columns");
            let left = box_columns(&moon, Some(field), key(x), &left_columns).expect("a box");
            let right = box_columns(&moon, Some(field), key(x + 1), &right_columns).expect("a box");
            let mut b = -HALO;
            while b <= edge {
                let l = SampleBox::column_index(edge, b);
                let r = SampleBox::column_index(0, b);
                assert_eq!(left.surfaces[l], right.surfaces[r], "rung {rung} b {b}");
                assert_eq!(left.dirs[l], right.dirs[r], "rung {rung} b {b}");
                b += 1;
            }
        }
    }

    #[test]
    fn the_cavern_lattice_is_continuous_across_a_chunk_edge() {
        let blank = |node0: [i32; 3]| NodeLattice {
            face: Face::PosX,
            node0,
            dims: [CAVERN_NODES; 3],
            values: vec![Gi::ZERO; CAVERN_NODES * CAVERN_NODES * CAVERN_NODES],
        };
        let one = Gi::ONE << LENGTH_BITS;
        let mut lattice_a = blank([0, 0, 0]);
        let mut lattice_b = blank([15, 0, 0]);
        // Chunk A covers cells 0..62 (global nodes 0..=16); chunk B covers 62..124 (node0 = 15,
        // global nodes 15..=31). Give global node 16 the value one in both.
        lattice_a.values[16] = one;
        lattice_b.values[1] = one;
        // Global cell 63 sits in chunk B, three quarters of the way from node 15 (cell 60) to node
        // 16 (cell 64); chunk A holds cell 61, a quarter of the way. The weights are exact words.
        assert_eq!(lattice_b.value_at([63, 0, 0]), (one >> 2) * Gi::new(3));
        assert_eq!(lattice_a.value_at([61, 0, 0]), one >> 2);
        assert_eq!(lattice_b.value_at([64, 0, 0]), one, "exact on the node");
        assert_eq!(lattice_a.value_at([0, 0, 0]), Gi::ZERO);
        // An empty lattice is what a rung without caverns holds; it is never read.
        let none = NodeLattice::empty(Face::NegY);
        assert_eq!(none.values.len(), 0);
        assert_eq!(none.face, Face::NegY);
        // On the home planet, two neighbouring evaluated chunks under the surface both carve.
        let m = home_planet();
        let z = surface_z(&m, Face::PosZ, 0, 40, 41) - 2;
        let left = generate(&m, None, key(Face::PosZ, 0, 40, 41, z)).expect("in the band");
        let right = generate(&m, None, key(Face::PosZ, 0, 41, 41, z)).expect("in the band");
        assert_eq!(left.how, How::Evaluated);
        assert_eq!(right.how, How::Evaluated);
    }
}
