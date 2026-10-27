//! ★ THE CELL — what one cell of the world IS, on words alone (ruling F7; the GPU step G1 of
//! `slice_08_integer_recipe_design.md` §2). Given a column's direction and surface, a cell's radius,
//! the cavern field's value there and the tube carvers that can reach it, this module answers with
//! ONE WORD: the cell's substance code in the low byte and its gap byte above it. The server's
//! collision, the client's CPU worker and the client's GPU all call the SAME function, so a hill a
//! player walks on and a hill the card draws are the same hill by construction, not by agreement.
//!
//! **The kernel names no substance.** A substance's code arrives in the charter ([`CellCharter`]),
//! drawn once per body by the host that owns the naming (`vd_terrain::strata`). So the recipe never
//! learns what "granite" is, and a host may renumber its own substances without moving a single bit
//! of this arithmetic.
//!
//! **The inputs are plain words.** No heap, no CONST table read at run time, no `/` and no `%`, and
//! no loop whose value is read after it ends (the GPU compiler's rules, §1b of the design, two of
//! them MEASURED in this module's own kernels on 2026-09-13): a charter of words, an array of tube
//! carvers, and one cell's own numbers. That is what lets the same source compile for a shader,
//! where there is no allocator and a division is a compiler's argument.
//!
//! **The two byte conventions** (Format B, unchanged by this module):
//! - the GAP is the signed distance to the surface in 1/128 of a cell — negative inside the rock,
//!   positive in the air, `0` exactly on the surface (which is air), clamped to `[−128, 127]`;
//! - the SUBSTANCE is the host's own code, and a hollow cell reads the charter's air code.
//!
//! **Example.** The pilot's boots stand in cell (face 2, 1181, 77, radial 88 of the metre rung). The
//! column says the ground is at 815 406 723 gap steps; the cell's centre is at 815 406 720; the
//! cavern field reads under its threshold and no tube passes. The kernel answers "dirt, gap −3": the
//! boots are three 128ths of a metre inside the ground, and the shard and the card agree on it.

use crate::bend::DIR_BITS;
use crate::gi::Gi;
use crate::height::GAP_STEPS_PER_CELL;
use crate::noise::NOISE_BITS;
use crate::root::isqrt;
use crate::terrace::{bed_hardness, bed_of, bed_pick};

/// The fraction bits a LENGTH carries on the recipe's path: the noise's own, so a surface and an
/// octave sum add without a shift.
pub const LENGTH_BITS: u32 = NOISE_BITS;

/// The shift from gap steps to whole metres: 128 steps a metre, so the shift is seven.
pub const STEP_SHIFT: u32 = GAP_STEPS_PER_CELL.trailing_zeros();

/// How many biomes a column can hold. A POWER OF TWO, so the charter's row for a biome is a mask
/// and never a bounds branch.
pub const BIOMES: usize = 4;
/// The mask that picks a biome's row.
pub const BIOME_MASK: i64 = BIOMES as i64 - 1;
const _: () = assert!(BIOMES.is_power_of_two());

/// ★ HOW MANY ROCK PROVINCES a body can hold (slice 8d step 2, the rock map). A POWER OF TWO, so a
/// province picks its row by a MASK and never by a bounds branch — the rule the biome's row already
/// stands on. The host names the provinces (`vd_terrain::strata::Province`); the recipe only reads a
/// row of four substance codes.
pub const PROVINCES: usize = 8;
/// The mask that picks a province's row.
pub const PROVINCE_MASK: i64 = PROVINCES as i64 - 1;
const _: () = assert!(PROVINCES.is_power_of_two());

/// The shift of a province's SOFT pair inside its row: two substance codes, in two bytes.
pub const ROCK_SOFT: u32 = 0;
/// The shift of a province's HARD pair inside its row.
pub const ROCK_HARD: u32 = 16;

/// One byte, as a word.
const BYTE: Gi = Gi::new(0xFF);

/// The shift of the TOPSOIL's code inside a charter row.
pub const ROW_TOPSOIL: u32 = 0;
/// The shift of the SUBSOIL's code inside a charter row.
pub const ROW_SUBSOIL: u32 = 8;
/// The shift of the SEDIMENT's code inside a charter row.
pub const ROW_SEDIMENT: u32 = 16;

/// The gap byte's ends: a full cell of air clamps to the top code, one step short of a whole cell,
/// which the extractor never needs; a full cell of rock clamps to the bottom code.
pub const GAP_TOP: Gi = Gi::new(127);
/// The gap byte's bottom code.
pub const GAP_BOTTOM: Gi = Gi::new(-128);

/// A radial layer that the cell rule EVALUATES, cell by cell.
pub const LAYER_EVALUATED: i64 = 0;
/// A radial layer under the body's band: bedrock at the bottom code, without a lookup.
pub const LAYER_BELOW: i64 = 1;
/// A radial layer over the body's band: the fluid at its radius, at the top code.
pub const LAYER_ABOVE: i64 = 2;

/// The fraction bits a tube's projection parameter carries.
pub const TUBE_T_BITS: u32 = 30;
/// The fraction bits of a tube's squared-length reciprocal.
pub const TUBE_RECIP_BITS: u32 = 62;

/// The greater of two words, by the comparison — the recipe has no `max` (the float fence's rule,
/// kept for the integer path so one reading order holds everywhere). A tie keeps the LEFT word.
#[must_use]
pub fn greater(a: Gi, b: Gi) -> Gi {
    if b > a { b } else { a }
}

/// The lesser of two words, by the comparison. A tie keeps the LEFT word.
#[must_use]
pub fn lesser(a: Gi, b: Gi) -> Gi {
    if b < a { b } else { a }
}

/// A point in the body's frame, in WHOLE gap steps: a direction at the bend's fraction bits times a
/// radius in whole gap steps, through the two-word product (the product passes 63 bits at a planet's
/// radius, so a plain multiply would wrap). What the carvers read.
#[must_use]
#[inline]
pub fn point_at(dir: [Gi; 3], radius_steps: Gi) -> [Gi; 3] {
    [
        dir[0].mul_shr(radius_steps, DIR_BITS),
        dir[1].mul_shr(radius_steps, DIR_BITS),
        dir[2].mul_shr(radius_steps, DIR_BITS),
    ]
}

/// The trilinear blend of eight node values `v[(c·2 + b)·2 + a]` at weights `t`, at
/// [`LENGTH_BITS`]: the one arithmetic the cavern lattice's cell pass, the halo and the GPU share.
#[must_use]
pub fn trilinear8(v: [Gi; 8], t: [Gi; 3]) -> Gi {
    let x00 = blend(v[0], v[1], t[0]);
    let x10 = blend(v[2], v[3], t[0]);
    let x01 = blend(v[4], v[5], t[0]);
    let x11 = blend(v[6], v[7], t[0]);
    blend(blend(x00, x10, t[1]), blend(x01, x11, t[1]), t[2])
}

/// `p + w(q − p)` at [`LENGTH_BITS`]: one multiply, one shift, one add, in that order.
fn blend(p: Gi, q: Gi, w: Gi) -> Gi {
    p + ((w * (q - p)) >> LENGTH_BITS)
}

/// A gap already counted in GAP STEPS (1/128 of a cell) clamped to the signed byte's range, still a
/// word. The floor happened in the one shift that made the steps, so nothing rounds twice.
#[must_use]
pub fn gap_code(gap_steps: Gi) -> Gi {
    if gap_steps < GAP_BOTTOM {
        GAP_BOTTOM
    } else if gap_steps > GAP_TOP {
        GAP_TOP
    } else {
        gap_steps
    }
}

/// ★ THE CELL'S ONE WORD: the substance code in the low byte, the gap byte in the next. A shader
/// writes this word and a host reads it back with [`stratum_of_word`] and [`gap_of_word`], so the
/// two hosts move one `u32` per cell and never a struct whose layout they must agree on.
#[must_use]
pub fn pack(stratum: Gi, gap: Gi) -> u32 {
    let s = (stratum.raw() as u32) & 0xFF;
    let g = (gap.raw() as u32) & 0xFF;
    s | (g << 8)
}

/// The substance code of a cell word.
#[must_use]
pub const fn stratum_of_word(word: u32) -> u8 {
    (word & 0xFF) as u8
}

/// The gap byte of a cell word.
#[must_use]
pub const fn gap_of_word(word: u32) -> i8 {
    ((word >> 8) & 0xFF) as u8 as i8
}

/// A TUBE CARVER: a segment in the body's frame, in GAP STEPS, with a radius and the reciprocal of
/// its own squared length (drawn once with the tube by the host, so no cell divides). `repr(C)`:
/// eight words in this order, so a GPU reads a list of them in place from a buffer the CPU filled.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Tube {
    pub start: [Gi; 3],
    pub end: [Gi; 3],
    pub radius_steps: Gi,
    /// `floor(2^TUBE_RECIP_BITS / |end − start|²)`. A segment of no length reads one, and then the
    /// projection lands on the start, which is the right answer for a point.
    pub inv_len2: Gi,
}

impl Tube {
    /// The distance from a point to the segment, in gap steps: the SQUARED distance, then one
    /// integer square root.
    #[must_use]
    pub fn distance_steps(&self, point: [Gi; 3]) -> Gi {
        Gi::new(isqrt(self.distance2_steps(point)) as i64)
    }

    /// The SQUARED distance from a point to the segment, in squared gap steps: the projection
    /// clamped to the segment by the stored reciprocal, and no root at all. A caller that only
    /// asks "is this point inside the carver?" compares this with the radius SQUARED and pays no
    /// root (MEASURED, 2026-09-13, `terrain-cost`: the root written out ADDED 73 % to the
    /// cave-dense chunk at the eight-metre rung — 42.7 ms of cell pass to 73.7 — because a box
    /// there is 496 m across, holds many carvers, and almost every cell stands outside every one
    /// of them. With this guard that chunk is 7.8 ms, and no byte of the world moved).
    ///
    /// ★ THE THREE AXES ARE WRITTEN OUT, not walked by an index loop (step G1, 2026-09-13). Three
    /// terms are three terms; a loop over them buys nothing, and on the card it makes the two
    /// offset triples LOCAL ARRAYS the shader must index at run time — the shape the kernel rules
    /// name (§1b) and the shape whose loop tail the SPIR-V back end mis-spelled in [`isqrt`].
    #[must_use]
    pub fn distance2_steps(&self, point: [Gi; 3]) -> u64 {
        let (ab0, ab1, ab2) = (
            self.end[0] - self.start[0],
            self.end[1] - self.start[1],
            self.end[2] - self.start[2],
        );
        let (ap0, ap1, ap2) = (
            point[0] - self.start[0],
            point[1] - self.start[1],
            point[2] - self.start[2],
        );
        let dot = ap0 * ab0 + ap1 * ab1 + ap2 * ab2;
        // t = dot / |ab|², at TUBE_T_BITS, clamped to the segment.
        let t = dot.mul_shr(self.inv_len2, TUBE_RECIP_BITS - TUBE_T_BITS);
        let one = Gi::ONE << TUBE_T_BITS;
        let t = if t < Gi::ZERO {
            Gi::ZERO
        } else if t > one {
            one
        } else {
            t
        };
        let d0 = (ap0 - ((ab0 * t) >> TUBE_T_BITS)).unsigned_abs();
        let d1 = (ap1 - ((ab1 * t) >> TUBE_T_BITS)).unsigned_abs();
        let d2 = (ap2 - ((ab2 * t) >> TUBE_T_BITS)).unsigned_abs();
        d0.wrapping_mul(d0)
            .wrapping_add(d1.wrapping_mul(d1))
            .wrapping_add(d2.wrapping_mul(d2))
    }
}

/// Whether `p` stands farther than `reach` outside the span between `a` and `b` (either way round), on one axis.
#[must_use]
#[inline]
pub fn beyond(p: Gi, a: Gi, b: Gi, reach: Gi) -> bool {
    (p < lesser(a, b) - reach) | (p > greater(a, b) + reach)
}

/// The hollow a list of tubes opens at a point, in GAP STEPS: the greatest of `radius − distance`
/// over the list, never below zero. An INDEX LOOP, never an iterator: the GPU compiler refuses an
/// iterator's pointer arithmetic. An EMPTY list opens nothing, which is what most cells meet.
#[must_use]
pub fn tube_hollow_steps(tubes: &[Tube], point_steps: [Gi; 3]) -> Gi {
    let mut best = Gi::ZERO;
    let mut t = 0;
    while t < tubes.len() {
        // ★ THE ROOT IS PAID ONLY INSIDE A CARVER (MEASURED, 2026-09-13): a point is inside one
        // exactly where its SQUARED distance is under the radius SQUARED (the root floors, so
        // `isqrt(d²) < r` and `d² < r²` are the same statement), and a carver the point stands
        // outside opens nothing. A box at the eight-metre rung holds many carvers and almost every
        // cell is outside every one, so the guard takes 73 % off that chunk and changes no byte.
        let radius = tubes[t].radius_steps;
        // ★ A POINT OUTSIDE THE CARVER'S BOX PAYS NO DISTANCE (the speed work, 2026-10-22): the projection the distance
        // takes lands inside the segment's own box (its parameter is clamped to the segment, and the floored step stays
        // between the two ends), so a point farther than the radius from that box along any one axis is farther than the
        // radius from the segment, and opens nothing — the same word. MEASURED at the walker's stand: 70 % of the
        // distances the cell pass took were for such points.
        let outside = beyond(point_steps[0], tubes[t].start[0], tubes[t].end[0], radius)
            | beyond(point_steps[1], tubes[t].start[1], tubes[t].end[1], radius)
            | beyond(point_steps[2], tubes[t].start[2], tubes[t].end[2], radius);
        let d2 = if outside {
            u64::MAX
        } else {
            tubes[t].distance2_steps(point_steps)
        };
        let open = if d2 < (radius * radius).unsigned_abs() {
            radius - Gi::new(isqrt(d2) as i64)
        } else {
            Gi::ZERO
        };
        // ★ THE GREATEST, WRITTEN AS AN ADDITION (MEASURED, 2026-09-13, step G1): add only what
        // this carver opens ABOVE what the list has opened so far. Written as
        // `best = greater(best, open)` the card read the hollow back as ZERO — 87 of the probe's
        // 200 points — because rust-gpu carries an accumulator that a BRANCH assigns out of a loop
        // in a spilled word written before the step (`crate::root::isqrt` names the same fault).
        // An accumulator the loop only ADDS to leaves in a phi, which is the shape the octave sum
        // already proves on 3 936 256 columns.
        best += if open > best { open - best } else { Gi::ZERO };
        t += 1;
    }
    best
}

/// ★ THE CHARTER OF A BODY AT A RUNG — everything the cell kernel reads that is not the cell's own
/// numbers, as words. The host draws it ONCE per body per rung and hands it to every cell, on the
/// CPU by reference and on the GPU as one small buffer. `repr(C)`, so the two hosts read the same
/// bytes in the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CellCharter {
    /// The sea's radius, in gap steps at [`LENGTH_BITS`]: a cell that is not rock and stands under
    /// it is water, over it air. ★ SINCE RULING B22 (2026-09-28) THE HOST STATES ZERO: no cell is
    /// water until the one-volume fill step, so every cell over the ground is air. The slot and the
    /// fluid rule stay for that step.
    ///
    /// **Example.** A chunk 300 m over the belt's sea floor and under the sea's level holds only
    /// air, and the pilot sees the dry floor.
    pub sea_radius: Gi,
    /// The depth band caves live in, in gap steps at [`LENGTH_BITS`] under the surface.
    pub cave_min: Gi,
    pub cave_max: Gi,
    /// The cavern field's threshold at the noise's fraction bits, and how many GAP STEPS of hollow
    /// one unit of the field above it opens.
    pub cavern_threshold: Gi,
    pub cavern_scale_steps: Gi,
    /// ONE where anything carves at this rung, ZERO where nothing does (a coarse rung draws the
    /// hill without its caves).
    pub carve_any: Gi,
    /// The rung: a cell is `2^rung` metres across, so the rung is the shift from metres of gap step
    /// to cells of gap step.
    pub rung: Gi,
    /// The topsoil's last metre, the subsoil's last metre and the deepest metre the strata change
    /// at, each a WHOLE number of metres under the surface.
    pub topsoil_m: Gi,
    pub subsoil_end_m: Gi,
    pub strata_end_m: Gi,
    /// The codes the HOST names its substances by: the atmosphere, the sea, and this body's
    /// bedrock. The recipe never learns what they mean.
    pub air_code: Gi,
    pub water_code: Gi,
    pub bedrock_code: Gi,
    /// How many cells a BOX is across — a chunk's own 62, or 64 with its halo. A GPU shell reads it
    /// to find a cell's column and its radial layer; the CPU's own cell pass walks its loops and
    /// never reads it.
    pub box_edge: Gi,
    /// One packed row per biome: the topsoil's code at [`ROW_TOPSOIL`], the subsoil's at
    /// [`ROW_SUBSOIL`], the sediment's at [`ROW_SEDIMENT`] ([`strata_row`] packs one).
    pub strata: [Gi; BIOMES],
    /// ★ THE BED STACK'S DATUM RADIUS and its spacing's reciprocal (slice 8d step 2), the cap-rock
    /// bench's own two words: the cell kernel reads THE SAME bed index the bench's shape reads, so a
    /// riser's rock and the riser stand at one radius.
    pub bed_datum: Gi,
    pub bed_spacing_recip: Gi,
    /// The bench's hardness seed as a word — the body's bench salt. The kernel folds it with the bed
    /// index for the bed's hardness and for its pick, so nothing about the beds crosses a lane.
    pub bed_seed: Gi,
    /// ★ ONE ROW PER PROVINCE ([`province_row`] packs one): the SOFT pair of rocks in the low two
    /// bytes, the HARD pair in the next two. A row of ZERO states no rocks, and the kernel then
    /// reads the biome's own sediment byte — which is what a host that has not drawn a rock map
    /// hands over.
    pub provinces: [Gi; PROVINCES],
}

/// One biome's row of the charter's strata table: three substance codes in three bytes.
#[must_use]
pub fn strata_row(topsoil: Gi, subsoil: Gi, sediment: Gi) -> Gi {
    ((topsoil & BYTE) << ROW_TOPSOIL)
        | ((subsoil & BYTE) << ROW_SUBSOIL)
        | ((sediment & BYTE) << ROW_SEDIMENT)
}

/// ★ ONE PROVINCE'S ROW of the charter's rock map (slice 8d step 2): four substance codes in four
/// bytes — the two SOFT rocks first, then the two HARD ones. A bed that drew hard reads the hard
/// pair and a bed that drew soft reads the soft pair, and a second draw picks WHICH of the two.
///
/// **Example.** The folded belt's row packs shale and slate as its soft pair and granite and
/// quartzite as its hard pair. A hard bed of that belt is granite or quartzite along the whole
/// hillside; the soft bed over it is shale or slate.
#[must_use]
pub fn province_row(soft0: Gi, soft1: Gi, hard0: Gi, hard1: Gi) -> Gi {
    ((soft0 & BYTE) << ROCK_SOFT)
        | ((soft1 & BYTE) << (ROCK_SOFT + 8))
        | ((hard0 & BYTE) << ROCK_HARD)
        | ((hard1 & BYTE) << (ROCK_HARD + 8))
}

impl CellCharter {
    /// Whether a cell at `depth` under the surface can hold a cave at this rung.
    #[must_use]
    pub fn in_band(&self, depth: Gi) -> bool {
        (self.carve_any != Gi::ZERO) & (depth >= self.cave_min) & (depth <= self.cave_max)
    }

    /// ★ THE FLUID at a radius under a COLUMN's water surface (slice 8c stage C5): water under
    /// `water`, the atmosphere over it. A column's water is the word its host states, or ZERO for a
    /// dry column — and a radius is never under zero, so a dry column holds only air above its
    /// rock. ★ Since ruling B22 (2026-09-28) the host states ZERO for every column; the one-volume
    /// fill step will state the water here again.
    #[must_use]
    pub fn fluid_at(&self, r: Gi, water: Gi) -> Gi {
        if r < water {
            self.water_code
        } else {
            self.air_code
        }
    }

    /// THE FLUID at a radius under the charter's own sea: what the card's plan reads for every
    /// column, because a card holds no row. The host states no sea since ruling B22, so it answers
    /// air.
    #[must_use]
    pub fn fluid_code(&self, r: Gi) -> Gi {
        self.fluid_at(r, self.sea_radius)
    }

    /// ★ THE ROCK OF THE BED AT A RADIUS (slice 8d step 2; `slice_8d_design.md` §3.4 and §3.5): the
    /// bed index at the cell's OWN radius, that bed's hardness, and the province's row.
    ///
    /// **Why a radius and not a depth.** A depth band drapes over the hill, so it is soft over hard
    /// everywhere and no cliff can grow a cap. A bed stands at a FIXED RADIUS, so one rock runs
    /// along a whole hillside at one height — which is what a tread and a riser are, and it is the
    /// same index the cap-rock bench pulls the surface with.
    ///
    /// A HARD bed (its hardness over the bench's cap threshold, which [`bed_hardness`] reads as a
    /// share over zero) takes the province's hard pair; a soft one takes its soft pair; a second
    /// draw picks which of the two. A province row of ZERO states no rocks and answers zero, and the
    /// caller then reads the biome's own sediment byte.
    ///
    /// ★ A STATED READING AT THE DATUM. The datum stands under the deepest SURFACE the body can
    /// reach, and a veneer cell stands a little under its own surface, so a cell of the very
    /// lowest column can dip under the datum. There the two-word product truncates toward zero
    /// instead of flooring, which moves ONE bed boundary by one bed at that depth. It is the same
    /// answer on every host (one product, one truncation), so it is a reading and not a drift; the
    /// cure, if the owner ever wants it, is to drop the datum by the veneer's own depth, which
    /// moves the bench's phase and therefore every picture already judged.
    ///
    /// **Example.** A miner digs into a shelf province at 6 341 900 m. The bed there drew soft, so
    /// she cuts shale; forty metres higher the next bed drew hard and the same wall is sandstone.
    #[must_use]
    pub fn bed_rock(&self, province: Gi, r: Gi) -> Gi {
        let bed = bed_of(self.bed_datum, self.bed_spacing_recip, r);
        let seed = self.bed_seed.raw() as u64;
        let half = if bed_hardness(seed, bed) > Gi::ZERO {
            ROCK_HARD
        } else {
            ROCK_SOFT
        };
        let pick = (bed_pick(seed, bed).raw() as u32) << 3;
        let row = self.provinces[(province & Gi::new(PROVINCE_MASK)).raw() as usize];
        (row >> (half + pick)) & BYTE
    }

    /// The substance at `depth_m` WHOLE metres under the surface (0 is the surface cell) in a
    /// biome: the topsoil, then the subsoil, then THE BED'S OWN ROCK at the cell's radius `r`, then
    /// the body's bedrock. The biome picks its row by a MASK, so no bound is tested and no arm can
    /// be missed.
    ///
    /// ★ THE THIRD BAND IS THE ROCK MAP'S (slice 8d step 2). It was the body's ONE sediment at every
    /// depth of the band, over every province; it is now the bed's rock ([`bed_rock`]). The band's
    /// DEPTH does not move, so the cheap chunk skip that writes a solid column's deep chunks with no
    /// cell pass keeps writing exactly the bytes the cell pass would. A charter that states no
    /// province rocks still reads the sediment byte, so a host with no rock map is unchanged.
    ///
    /// ★ AN OWED CHANGE, NAMED (`slice_8d_design.md` §3.4): the design wants the SOIL's thickness
    /// stripped on the SOLVE's slope, so a cell's substance is the same at every rung. Today the
    /// soil's depths are the body's own whole metres and nothing strips them at all, and the band's
    /// EXTENT still moves with the surface, which a coarse rung draws with fewer octaves. The BED's
    /// own rock does not move: it stands at a fixed radius and reads the same at every rung. The
    /// strip is owed and is not this step's.
    ///
    /// [`bed_rock`]: CellCharter::bed_rock
    #[must_use]
    pub fn stratum_code(&self, biome: Gi, depth_m: Gi, province: Gi, r: Gi) -> Gi {
        let row = self.strata[(biome & Gi::new(BIOME_MASK)).raw() as usize];
        if depth_m < self.topsoil_m {
            (row >> ROW_TOPSOIL) & BYTE
        } else if depth_m < self.subsoil_end_m {
            (row >> ROW_SUBSOIL) & BYTE
        } else if depth_m < self.strata_end_m {
            let rock = self.bed_rock(province, r);
            if rock == Gi::ZERO {
                (row >> ROW_SEDIMENT) & BYTE
            } else {
                rock
            }
        } else {
            self.bedrock_code
        }
    }

    /// The hollow the cavern field opens for a field value, in GAP STEPS of METRE: zero outside a
    /// room, positive inside.
    #[must_use]
    pub fn cavern_hollow_steps(&self, value: Gi) -> Gi {
        let over = value - self.cavern_threshold;
        if over > Gi::ZERO {
            (over * self.cavern_scale_steps) >> NOISE_BITS
        } else {
            Gi::ZERO
        }
    }
}

/// What a cell's column and radial layer state about it: the inputs of the per-cell tail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct CellAt {
    /// The column's direction, at the bend's fraction bits.
    pub dir: [Gi; 3],
    /// The column's surface radius, in gap steps at [`LENGTH_BITS`].
    pub h: Gi,
    /// The column's biome, as an index the charter's rows are ordered by.
    pub biome: Gi,
    /// The cell centre's radius in WHOLE gap steps — exact.
    pub r_steps: Gi,
    /// ★ The column's water surface radius in gap steps at [`LENGTH_BITS`] (slice 8c stage C5),
    /// or ZERO for a dry column. ★ Since ruling B22 (2026-09-28) the host passes ZERO for every
    /// column, so no cell is water; the slot is the one-volume fill step's.
    pub water: Gi,
    /// ★ THE COLUMN'S ROCK PROVINCE (slice 8d step 2), an index into the charter's rock map: the
    /// host fills it from the artifact's row under the column, or states its default where it holds
    /// no row.
    pub province: Gi,
}

/// ★ THE CELL KERNEL — one cell's substance and gap, as one word.
///
/// The whole tail is integers (ruling F7): one subtraction for the gap, ONE shift by
/// `rung + LENGTH_BITS` that divides by the cell's width and floors in the same step, and the clamp
/// to the byte. A hollow comes in as gap steps of METRE and shifts by the rung alone to become gap
/// steps of CELL. `value` is the cavern field at this cell (ZERO where nothing carves) and `tubes`
/// the carvers that can reach it (empty for most cells).
///
/// **Example.** Forty metres under a cliff the cavern field reads over its threshold: the kernel
/// turns that into a metre of hollow, the greater of the rock's gap and the hollow wins, and the
/// cell reads "air, gap +128 steps of metre" — a room in the rock, the same room the shard's
/// collider finds.
#[must_use]
#[inline]
pub fn cell_word(charter: &CellCharter, at: &CellAt, value: Gi, tubes: &[Tube]) -> u32 {
    let rung = charter.rung.raw() as u32;
    let r = at.r_steps << LENGTH_BITS;
    let depth = at.h - r;
    // The rock's gap in gap steps OF A CELL: `(r − h) / cell`, floored once. A cell whose centre is
    // exactly on the surface reads 0, which is air.
    let mut gap_steps = (r - at.h) >> (rung + LENGTH_BITS);
    let mut stratum = if depth <= Gi::ZERO {
        charter.fluid_at(r, at.water)
    } else {
        charter.stratum_code(
            at.biome,
            depth >> (LENGTH_BITS + STEP_SHIFT),
            at.province,
            r,
        )
    };
    if charter.in_band(depth) {
        let p = point_at(at.dir, at.r_steps);
        let hollow_steps = greater(
            charter.cavern_hollow_steps(value),
            tube_hollow_steps(tubes, p),
        );
        if hollow_steps > Gi::ZERO {
            // A hollow is never negative, so the greater is in air: the cell is hollow. The hollow
            // is metres of gap step; the rung's shift makes it cells of gap step.
            gap_steps = greater(gap_steps, hollow_steps >> rung);
            stratum = charter.air_code;
        }
    }
    pack(stratum, gap_code(gap_steps))
}

/// ★ THE TOP GAP (the one-volume model's top, `docs/investigation/2026-09-27/one_volume_design.md` §1.1; the build plan
/// `docs/investigation/2026-10-25/water_top_build.md` step T1): a cell's gap to the HIGHER of its column's ground and its
/// column's water level, `t = min(s, f)` — `s` the cell's own gap byte (`gap`, a code of [`gap_code`]) and `f` the gap to
/// the water `(r − water) / cell`, floored by the kernel's one shift and clamped to the byte as the gap is. Because
/// `min((r − h)/c, (r − λ)/c) = (r − max(h, λ))/c` and the minimum of two floors is the floor of the minimum, `t` is one
/// signed distance to one surface, exact to the byte. A dry column states `water` ZERO: a radius is never under zero, so
/// `f` is the top code and `t` is the gap itself. `r_steps` is the cell centre's radius in whole gap steps, `water` the
/// column's water radius in gap steps at [`LENGTH_BITS`], `rung` the cell's rung.
///
/// **Example.** A cell 20 m out from a beach at rung 0 has its centre 0.3 m over the sea floor and 1.2 m under the sea's
/// level: `s` is +38 and `f` −128 (clamped), so `t` is −128 — under the top, in the water.
#[must_use]
#[inline]
pub fn top_gap_code(gap: Gi, r_steps: Gi, water: Gi, rung: u32) -> Gi {
    let f = gap_code(((r_steps << LENGTH_BITS) - water) >> (rung + LENGTH_BITS));
    lesser(gap, f)
}

/// The cell of a layer more than a cell ABOVE every surface of its column: the fluid at its radius
/// under the column's water surface, at the top code. `r` is the cell centre's radius in gap steps
/// at [`LENGTH_BITS`].
#[must_use]
pub fn above_cell_word(charter: &CellCharter, r: Gi, water: Gi) -> u32 {
    pack(charter.fluid_at(r, water), GAP_TOP)
}

/// The cell of a layer more than a cell BELOW every surface, stratum and cave: bedrock at the
/// bottom code.
#[must_use]
pub fn below_cell_word(charter: &CellCharter) -> u32 {
    pack(charter.bedrock_code, GAP_BOTTOM)
}

/// ONE RADIAL LAYER of a box, as a GPU shell reads it: the layer's cell radius, which rule it
/// follows, and where the cavern lattice's radial node sits for it. `repr(C)`, four words.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Layer {
    /// The cell centre's radius in WHOLE gap steps — exact.
    pub r_steps: Gi,
    /// [`LAYER_EVALUATED`], [`LAYER_BELOW`] or [`LAYER_ABOVE`].
    pub rule: Gi,
    /// The radial node index inside the column's own cavern lattice.
    pub node: Gi,
    /// The weight between that node and the next, at [`LENGTH_BITS`].
    pub weight: Gi,
}

/// ONE COLUMN of a box, as a GPU shell reads it: what the column pass said about it, and where its
/// cavern lattice sits in the flat node buffer. `repr(C)`, thirteen words.
///
/// The host resolves the lattice's TOPOLOGY — which face a column belongs to across a seam, and
/// whether it is a corner phantom with no lattice at all — and states the answer here as a base, two
/// node indices, two strides and two weights. The kernel then does arithmetic only.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(C)]
pub struct Column {
    /// The column's direction, at the bend's fraction bits.
    pub dir: [Gi; 3],
    /// The column's surface radius, in gap steps at [`LENGTH_BITS`].
    pub h: Gi,
    /// The column's biome.
    pub biome: Gi,
    /// Where this column's cavern lattice starts in the node buffer.
    pub base: Gi,
    /// The node indices along the lattice's two face axes.
    pub na: Gi,
    pub nb: Gi,
    /// The lattice's two face strides.
    pub d0: Gi,
    pub d1: Gi,
    /// The weights inside the node cube along the two face axes, at [`LENGTH_BITS`].
    pub wa: Gi,
    pub wb: Gi,
    /// ONE where this column has a cavern lattice at all; ZERO for a corner phantom, and ZERO at a
    /// rung where the caverns do not carve.
    pub has: Gi,
}

/// The cavern field at one cell, read from the flat node buffer: eight nodes around it, blended.
/// A column with no lattice reads ZERO, which opens no room — the same answer the host's own cell
/// pass writes for a corner phantom.
#[must_use]
pub fn cavern_at(column: &Column, layer: &Layer, nodes: &[Gi]) -> Gi {
    if column.has == Gi::ZERO {
        return Gi::ZERO;
    }
    let base = column.base.raw() as usize;
    let d0 = column.d0.raw() as usize;
    let d1 = column.d1.raw() as usize;
    let na = column.na.raw() as usize;
    let nb = column.nb.raw() as usize;
    let nc = layer.node.raw() as usize;
    trilinear8(
        [
            node_at(nodes, base, d0, d1, na, nb, nc),
            node_at(nodes, base, d0, d1, na + 1, nb, nc),
            node_at(nodes, base, d0, d1, na, nb + 1, nc),
            node_at(nodes, base, d0, d1, na + 1, nb + 1, nc),
            node_at(nodes, base, d0, d1, na, nb, nc + 1),
            node_at(nodes, base, d0, d1, na + 1, nb, nc + 1),
            node_at(nodes, base, d0, d1, na, nb + 1, nc + 1),
            node_at(nodes, base, d0, d1, na + 1, nb + 1, nc + 1),
        ],
        [column.wa, column.wb, layer.weight],
    )
}

/// One node of a flat lattice buffer. Written out rather than closed over: a closure's capture is
/// one more shape the GPU compiler has to agree with, and this one buys nothing.
fn node_at(nodes: &[Gi], base: usize, d0: usize, d1: usize, x: usize, y: usize, z: usize) -> Gi {
    nodes[base + (z * d1 + y) * d0 + x]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A charter a test can read: the sea at 1 000 steps, caves between 10 and 100 steps of depth,
    /// four biomes whose rows are easy to name apart.
    fn charter() -> CellCharter {
        CellCharter {
            sea_radius: Gi::new(1_000) << LENGTH_BITS,
            cave_min: Gi::new(10) << LENGTH_BITS,
            cave_max: Gi::new(100) << LENGTH_BITS,
            cavern_threshold: Gi::new(1 << (NOISE_BITS - 1)),
            cavern_scale_steps: Gi::new(20 * GAP_STEPS_PER_CELL),
            carve_any: Gi::ONE,
            rung: Gi::ZERO,
            topsoil_m: Gi::new(2),
            subsoil_end_m: Gi::new(7),
            strata_end_m: Gi::new(47),
            air_code: Gi::ZERO,
            water_code: Gi::ONE,
            bedrock_code: Gi::new(13),
            box_edge: Gi::new(64),
            strata: [
                strata_row(Gi::new(4), Gi::new(9), Gi::new(10)),
                strata_row(Gi::new(5), Gi::new(6), Gi::new(10)),
                strata_row(Gi::new(2), Gi::new(8), Gi::new(10)),
                strata_row(Gi::new(7), Gi::new(13), Gi::new(10)),
            ],
            // Beds 100 gap steps apart from a datum at zero, on a bench seed whose first beds are
            // named apart below. NO ROCK MAP: every province row is zero, so the third band still
            // reads the biome's own sediment byte — the arm a host with no rock map takes.
            bed_datum: Gi::ZERO,
            bed_spacing_recip: Gi::new(crate::root::recip_pow2(
                100,
                crate::terrace::TERRACE_RECIP_BITS,
            ) as i64),
            bed_seed: Gi::new(0x5EED),
            provinces: [Gi::ZERO; PROVINCES],
        }
    }

    /// ★ THE TOP GAP: a dry column keeps the gap; under the water's level the gap to the level wins; over both the lesser;
    /// the water's gap is floored by the cell's width and clamped to the byte, as the gap is.
    #[test]
    fn the_top_gap_is_the_gap_to_the_higher_of_the_ground_and_the_water() {
        let r = Gi::new(10_000);
        let level = |steps: i64| Gi::new(steps) << LENGTH_BITS;
        // Dry: the water word ZERO reads the top code, so the gap stands.
        assert_eq!(top_gap_code(Gi::new(-40), r, Gi::ZERO, 0), Gi::new(-40));
        assert_eq!(top_gap_code(Gi::new(90), r, Gi::ZERO, 0), Gi::new(90));
        // Rung 0: a level 30 steps over the centre — the cell is 30 steps under the water's top.
        assert_eq!(top_gap_code(Gi::new(90), r, level(10_030), 0), Gi::new(-30));
        // The ground higher than the level: the gap stands.
        assert_eq!(top_gap_code(Gi::new(-5), r, level(9_980), 0), Gi::new(-5));
        // Far under the level: clamped to the bottom code.
        assert_eq!(top_gap_code(Gi::new(90), r, level(10_500), 0), GAP_BOTTOM);
        // Rung 2: the gap to the water in steps of a 4 m cell, floored (−30 steps of metre is −7.5 of the cell: −8).
        assert_eq!(top_gap_code(Gi::new(90), r, level(10_030), 2), Gi::new(-8));
        // Over the level by a cell's 17 steps of metre at rung 2: floored to 4.
        assert_eq!(top_gap_code(Gi::new(90), r, level(9_983), 2), Gi::new(4));
    }

    /// The same charter WITH a rock map: province 1 states 20 and 21 as its soft pair and 30 and 31
    /// as its hard pair, so a test can say which half and which member a bed read.
    fn charter_with_rocks() -> CellCharter {
        let mut c = charter();
        c.provinces[1] = province_row(Gi::new(20), Gi::new(21), Gi::new(30), Gi::new(31));
        c
    }

    /// A radius in gap steps at the length format.
    fn radius(steps: i64) -> Gi {
        Gi::new(steps) << LENGTH_BITS
    }

    #[test]
    fn the_greater_and_the_lesser_are_comparisons_and_keep_the_left_word_on_a_tie() {
        assert_eq!(greater(Gi::new(3), Gi::new(7)), Gi::new(7));
        assert_eq!(greater(Gi::new(7), Gi::new(3)), Gi::new(7));
        assert_eq!(greater(Gi::new(3), Gi::new(3)), Gi::new(3));
        assert_eq!(lesser(Gi::new(3), Gi::new(7)), Gi::new(3));
        assert_eq!(lesser(Gi::new(7), Gi::new(3)), Gi::new(3));
        assert_eq!(lesser(Gi::new(3), Gi::new(3)), Gi::new(3));
    }

    #[test]
    fn a_point_is_the_direction_times_the_radius_through_the_two_word_product() {
        let one = Gi::ONE << DIR_BITS;
        let r = Gi::new(815_405_260);
        assert_eq!(
            point_at([one, Gi::ZERO, Gi::ZERO], r),
            [r, Gi::ZERO, Gi::ZERO]
        );
        // Half the direction reads half the radius, and the product passes 63 bits on the way.
        let half = one >> 1;
        assert_eq!(point_at([half, half, Gi::ZERO], r)[0], Gi::new(407_702_630));
        // A negative component keeps its sign.
        assert_eq!(
            point_at([Gi::ZERO - one, Gi::ZERO, Gi::ZERO], r)[0],
            Gi::ZERO - r
        );
    }

    #[test]
    fn the_trilinear_blend_reads_its_corners_and_its_centre() {
        let one = Gi::ONE << LENGTH_BITS;
        let v = [
            Gi::new(0),
            Gi::new(100),
            Gi::new(200),
            Gi::new(300),
            Gi::new(400),
            Gi::new(500),
            Gi::new(600),
            Gi::new(700),
        ];
        assert_eq!(trilinear8(v, [Gi::ZERO; 3]), Gi::ZERO);
        assert_eq!(trilinear8(v, [one, one, one]), Gi::new(700));
        assert_eq!(trilinear8(v, [one, Gi::ZERO, Gi::ZERO]), Gi::new(100));
        assert_eq!(trilinear8(v, [Gi::ZERO, one, Gi::ZERO]), Gi::new(200));
        assert_eq!(trilinear8(v, [Gi::ZERO, Gi::ZERO, one]), Gi::new(400));
        // The centre is the mean of the eight.
        let half = one >> 1;
        assert_eq!(trilinear8(v, [half, half, half]), Gi::new(350));
    }

    #[test]
    fn the_gap_clamps_to_the_signed_byte_and_the_word_carries_both_halves() {
        assert_eq!(gap_code(Gi::ZERO), Gi::ZERO);
        assert_eq!(gap_code(Gi::new(-39)), Gi::new(-39));
        assert_eq!(gap_code(Gi::new(64)), Gi::new(64));
        assert_eq!(
            gap_code(Gi::new(128)),
            GAP_TOP,
            "a full cell is one step short"
        );
        assert_eq!(gap_code(Gi::new(-128)), GAP_BOTTOM);
        assert_eq!(gap_code(Gi::new(-5_000)), GAP_BOTTOM);
        assert_eq!(gap_code(Gi::new(9 * 128)), GAP_TOP);
        // The word: the substance below, the gap above, and back again.
        let w = pack(Gi::new(12), Gi::new(-39));
        assert_eq!(stratum_of_word(w), 12);
        assert_eq!(gap_of_word(w), -39);
        let w = pack(Gi::new(255), GAP_TOP);
        assert_eq!(stratum_of_word(w), 255);
        assert_eq!(gap_of_word(w), 127);
        assert_eq!(gap_of_word(pack(Gi::ZERO, GAP_BOTTOM)), -128);
    }

    #[test]
    fn a_tube_measures_its_distance_and_clamps_the_projection_to_its_ends() {
        // A tube along +x from 0 to 100 steps, three steps wide.
        let tube = Tube {
            start: [Gi::ZERO; 3],
            end: [Gi::new(100), Gi::ZERO, Gi::ZERO],
            radius_steps: Gi::new(3),
            inv_len2: Gi::new(crate::root::recip_pow2(100 * 100, TUBE_RECIP_BITS) as i64),
        };
        // Beside the middle: the perpendicular distance.
        assert_eq!(
            tube.distance_steps([Gi::new(50), Gi::new(7), Gi::ZERO]),
            Gi::new(7)
        );
        // Past the far end: the distance to the end, because the projection clamps to one.
        assert_eq!(
            tube.distance_steps([Gi::new(140), Gi::ZERO, Gi::ZERO]),
            Gi::new(40)
        );
        // Before the start: the distance to the start, because the projection clamps to zero.
        assert_eq!(
            tube.distance_steps([Gi::new(-9), Gi::ZERO, Gi::ZERO]),
            Gi::new(9)
        );
        // A tube of NO length is a point: the projection lands on the start.
        let point = Tube {
            start: [Gi::new(5), Gi::ZERO, Gi::ZERO],
            end: [Gi::new(5), Gi::ZERO, Gi::ZERO],
            radius_steps: Gi::new(1),
            inv_len2: Gi::new(crate::root::recip_pow2(0, TUBE_RECIP_BITS) as i64),
        };
        assert_eq!(
            point.distance_steps([Gi::new(9), Gi::ZERO, Gi::ZERO]),
            Gi::new(4)
        );
        // The hollow: the greatest of `radius − distance`, never below zero, and nothing at all
        // from an empty list.
        assert_eq!(
            tube_hollow_steps(&[], [Gi::ZERO, Gi::ZERO, Gi::ZERO]),
            Gi::ZERO
        );
        assert_eq!(
            tube_hollow_steps(&[tube], [Gi::new(50), Gi::new(1), Gi::ZERO]),
            Gi::new(2)
        );
        assert_eq!(
            tube_hollow_steps(&[tube], [Gi::new(50), Gi::new(90), Gi::ZERO]),
            Gi::ZERO,
            "far from the tube nothing is hollow"
        );
        // THE GREATEST over the list, whichever way round the list is read. (The long tube's own
        // hollow at the middle reads 2, not 3: the stored reciprocal floors, so the projection lands
        // one step short of the centre — the same one step on every host, which is the point.)
        let fat = Tube {
            start: [Gi::new(50), Gi::ZERO, Gi::ZERO],
            end: [Gi::new(50), Gi::ZERO, Gi::ZERO],
            radius_steps: Gi::new(9),
            inv_len2: Gi::new(crate::root::recip_pow2(0, TUBE_RECIP_BITS) as i64),
        };
        let middle = [Gi::new(50), Gi::ZERO, Gi::ZERO];
        assert_eq!(fat.distance_steps(middle), Gi::ZERO);
        assert_eq!(tube_hollow_steps(&[tube], middle), Gi::new(2));
        assert_eq!(tube_hollow_steps(&[point, tube], middle), Gi::new(2));
        assert_eq!(tube_hollow_steps(&[tube, fat], middle), Gi::new(9));
        assert_eq!(tube_hollow_steps(&[fat, tube], middle), Gi::new(9));
        assert_eq!(Tube::default().radius_steps, Gi::ZERO);
    }

    /// ★ THE BOX SKIP CHANGES NO HOLLOW: over a lattice of points around a slanted tube and a point tube, on and off every
    /// axis of their boxes, the list's hollow is the greatest `radius − distance` the plain distance gives, never below
    /// zero — the word the cell pass wrote before the skip.
    #[test]
    fn the_box_skip_opens_the_same_hollow_as_the_distance() {
        let slanted = Tube {
            start: [Gi::new(-40), Gi::new(10), Gi::new(-25)],
            end: [Gi::new(60), Gi::new(-35), Gi::new(30)],
            radius_steps: Gi::new(12),
            inv_len2: Gi::new(crate::root::recip_pow2(
                100 * 100 + 45 * 45 + 55 * 55,
                TUBE_RECIP_BITS,
            ) as i64),
        };
        let point = Tube {
            start: [Gi::new(20), Gi::new(20), Gi::new(20)],
            end: [Gi::new(20), Gi::new(20), Gi::new(20)],
            radius_steps: Gi::new(7),
            inv_len2: Gi::new(crate::root::recip_pow2(0, TUBE_RECIP_BITS) as i64),
        };
        let plain = |t: &Tube, p: [Gi; 3]| {
            let d2 = t.distance2_steps(p);
            if d2 < (t.radius_steps * t.radius_steps).unsigned_abs() {
                t.radius_steps - Gi::new(isqrt(d2) as i64)
            } else {
                Gi::ZERO
            }
        };
        let (mut inside, mut skipped) = (0, 0);
        for x in (-70..=90).step_by(3) {
            for y in (-60..=45).step_by(3) {
                for z in (-50..=55).step_by(3) {
                    let p = [Gi::new(x), Gi::new(y), Gi::new(z)];
                    let want = greater(plain(&slanted, p), plain(&point, p));
                    assert_eq!(tube_hollow_steps(&[slanted, point], p), want, "{x} {y} {z}");
                    inside += i32::from(want > Gi::ZERO);
                    skipped += i32::from(
                        (0..3).any(|k| beyond(p[k], slanted.start[k], slanted.end[k], Gi::new(12))),
                    );
                }
            }
        }
        // Both answers met: hollow points, and points the box skip turned away.
        assert!(inside > 0, "no point inside a tube");
        assert!(skipped > 0, "no point outside the slanted tube's box");
    }

    #[test]
    fn the_charter_reads_its_band_its_fluid_its_strata_and_its_cavern() {
        let c = charter();
        // A whole number of gap steps, at the length format's fraction bits.
        let q = |v: i64| Gi::new(v) << LENGTH_BITS;
        // The band: inside, on both ends, and outside.
        assert!(c.in_band(q(10)));
        assert!(c.in_band(q(100)));
        assert!(c.in_band(q(55)));
        assert!(!c.in_band(q(10) - Gi::ONE));
        assert!(!c.in_band(q(100) + Gi::ONE));
        let quiet = CellCharter {
            carve_any: Gi::ZERO,
            ..c
        };
        assert!(!quiet.in_band(q(55)), "a rung with no caves carves none");
        // The fluid, under the body's sea and under a column's own water (a lake over the sea, a
        // dry column with none).
        assert_eq!(c.fluid_code(q(1_000) - Gi::ONE), c.water_code);
        assert_eq!(c.fluid_code(q(1_000)), c.air_code);
        assert_eq!(c.fluid_code(q(1_000) + Gi::ONE), c.air_code);
        assert_eq!(c.fluid_at(q(1_000) + Gi::ONE, q(1_200)), c.water_code);
        assert_eq!(c.fluid_at(q(1_200), q(1_200)), c.air_code);
        assert_eq!(c.fluid_at(Gi::ONE, Gi::ZERO), c.air_code);
        // The strata, in every biome, at every depth the table covers.
        for (biome, topsoil, subsoil) in [(0, 4, 9), (1, 5, 6), (2, 2, 8), (3, 7, 13)] {
            let b = Gi::new(biome);
            let r = radius(2_000);
            assert_eq!(c.stratum_code(b, Gi::ZERO, Gi::ZERO, r), Gi::new(topsoil));
            assert_eq!(c.stratum_code(b, Gi::ONE, Gi::ZERO, r), Gi::new(topsoil));
            assert_eq!(c.stratum_code(b, Gi::new(2), Gi::ZERO, r), Gi::new(subsoil));
            assert_eq!(c.stratum_code(b, Gi::new(6), Gi::ZERO, r), Gi::new(subsoil));
            assert_eq!(c.stratum_code(b, Gi::new(7), Gi::ZERO, r), Gi::new(10));
            assert_eq!(c.stratum_code(b, Gi::new(46), Gi::ZERO, r), Gi::new(10));
            assert_eq!(c.stratum_code(b, Gi::new(47), Gi::ZERO, r), c.bedrock_code);
            assert_eq!(
                c.stratum_code(b, Gi::new(5_000), Gi::ZERO, r),
                c.bedrock_code
            );
        }
        // A biome word past the table wraps by the mask, never out of the rows.
        assert_eq!(
            c.stratum_code(Gi::new(4), Gi::ZERO, Gi::ZERO, radius(2_000)),
            c.stratum_code(Gi::ZERO, Gi::ZERO, Gi::ZERO, radius(2_000))
        );
        // The cavern's hollow: nothing under the threshold, and the scale above it.
        assert_eq!(c.cavern_hollow_steps(Gi::ZERO), Gi::ZERO);
        assert_eq!(c.cavern_hollow_steps(c.cavern_threshold), Gi::ZERO);
        let over = c.cavern_threshold + (Gi::ONE << (NOISE_BITS - 2));
        assert_eq!(c.cavern_hollow_steps(over), Gi::new(5 * GAP_STEPS_PER_CELL));
    }

    /// ★ FAILING FIRST (slice 8d step 2): THE PROVINCE ROW PACKS FOUR CODES INTO FOUR BYTES, the
    /// soft pair under the hard pair, and a code past a byte keeps only its byte.
    #[test]
    fn the_province_row_packs_four_codes_into_four_bytes() {
        let row = province_row(Gi::new(20), Gi::new(21), Gi::new(30), Gi::new(31));
        assert_eq!((row >> ROCK_SOFT) & BYTE, Gi::new(20));
        assert_eq!((row >> (ROCK_SOFT + 8)) & BYTE, Gi::new(21));
        assert_eq!((row >> ROCK_HARD) & BYTE, Gi::new(30));
        assert_eq!((row >> (ROCK_HARD + 8)) & BYTE, Gi::new(31));
        assert_eq!(
            (province_row(Gi::new(0x1FF), Gi::ZERO, Gi::ZERO, Gi::ZERO) >> (ROCK_SOFT + 8)) & BYTE,
            Gi::ZERO
        );
    }

    /// ★ FAILING FIRST (slice 8d step 2): THE BED'S ROCK IS THE SAME ALONG A HILLSIDE AND CHANGES
    /// WITH THE RADIUS. Five statements, each of which could fail.
    ///
    /// 1. Every cell inside one bed's 100 steps reads ONE rock, whatever the column.
    /// 2. A HARD bed reads the province's hard pair and a SOFT bed its soft pair, and the scan meets
    ///    both (the even split of the cap threshold says it must).
    /// 3. The rock is always one of the province's own four.
    /// 4. A province the charter states NO rocks for answers zero, so the caller falls back.
    /// 5. A province word past the table wraps by the mask and never out of the rows.
    #[test]
    fn the_beds_rock_stands_at_a_fixed_radius_and_reads_its_own_half() {
        let c = charter_with_rocks();
        let p = Gi::ONE;
        let mut hard = 0i32;
        let mut soft = 0i32;
        for bed in 0..200i64 {
            // The reciprocal is FLOORED, so a radius exactly ON a bed top reads one bed low. The
            // bench's own kernel reads that same index there, so the rock and the tread agree; the
            // scan samples inside the bed and never on its floor.
            let first = c.bed_rock(p, radius(bed * 100 + 1));
            // (1) ONE ROCK OVER THE WHOLE BED.
            for step in [37i64, 66, 99] {
                assert_eq!(c.bed_rock(p, radius(bed * 100 + step)), first, "bed {bed}");
            }
            // (2) and (3): the half the bed's hardness names, and a member of the province's four.
            let is_hard = bed_hardness(0x5EED, Gi::new(bed)) > Gi::ZERO;
            if is_hard {
                hard += 1;
                assert!(
                    (first == Gi::new(30)) | (first == Gi::new(31)),
                    "bed {bed} drew hard and reads {first:?}"
                );
            } else {
                soft += 1;
                assert!(
                    (first == Gi::new(20)) | (first == Gi::new(21)),
                    "bed {bed} drew soft and reads {first:?}"
                );
            }
        }
        assert!(hard > 50, "hard beds met: {hard}");
        assert!(soft > 50, "soft beds met: {soft}");
        // (4) A PROVINCE WITH NO ROCKS answers zero, at every radius.
        assert_eq!(c.bed_rock(Gi::ZERO, radius(0)), Gi::ZERO);
        assert_eq!(c.bed_rock(Gi::ZERO, radius(4_321)), Gi::ZERO);
        // (5) A province word past the table wraps by the mask.
        assert_eq!(
            c.bed_rock(Gi::new(PROVINCES as i64 + 1), radius(4_321)),
            c.bed_rock(Gi::ONE, radius(4_321))
        );
    }

    /// ★ FAILING FIRST (slice 8d step 2): THE THIRD BAND READS THE BED, THE SOIL DOES NOT, AND
    /// BELOW THE VENEER EVERY CELL IS THE BODY'S BEDROCK. The same column at two depths inside the
    /// band reads two rocks where the beds differ; the topsoil and the subsoil read the biome's own
    /// codes whatever the province.
    #[test]
    fn the_veneers_third_band_reads_the_bed_and_the_soil_does_not() {
        let c = charter_with_rocks();
        let p = Gi::ONE;
        let r = radius(2_050);
        let b = Gi::ONE;
        // The soil is the biome's, province or no province.
        assert_eq!(c.stratum_code(b, Gi::ZERO, p, r), Gi::new(5));
        assert_eq!(c.stratum_code(b, Gi::new(3), p, r), Gi::new(6));
        // The third band is the bed's rock, never the biome's sediment byte (10).
        let rock = c.stratum_code(b, Gi::new(20), p, r);
        assert_eq!(rock, c.bed_rock(p, r));
        assert_ne!(rock, Gi::new(10));
        // Below the veneer: the body's bedrock, with no lookup at all.
        assert_eq!(c.stratum_code(b, Gi::new(47), p, r), c.bedrock_code);
        // A radius one bed higher may read another rock; over a hundred beds it certainly does.
        let mut seen = std::collections::BTreeSet::new();
        for bed in 0..100i64 {
            seen.insert(
                c.stratum_code(b, Gi::new(20), p, radius(bed * 100 + 50))
                    .raw(),
            );
        }
        assert_eq!(seen.len(), 4, "all four of the province's rocks appear");
    }

    #[test]
    fn the_strata_row_packs_three_codes_into_three_bytes() {
        let row = strata_row(Gi::new(4), Gi::new(9), Gi::new(10));
        assert_eq!((row >> ROW_TOPSOIL) & BYTE, Gi::new(4));
        assert_eq!((row >> ROW_SUBSOIL) & BYTE, Gi::new(9));
        assert_eq!((row >> ROW_SEDIMENT) & BYTE, Gi::new(10));
        // A code past a byte keeps only its byte, so a row can never bleed into its neighbour.
        assert_eq!(
            (strata_row(Gi::new(0x1FF), Gi::ZERO, Gi::ZERO) >> ROW_SUBSOIL) & BYTE,
            Gi::ZERO
        );
    }

    /// One cell of rock, one of air, one of water, one hollowed by a cavern and one by a tube.
    #[test]
    fn the_cell_kernel_reads_the_rock_the_fluid_and_the_two_carvers() {
        let c = charter();
        let one = Gi::ONE << DIR_BITS;
        let step = Gi::ONE << LENGTH_BITS;
        let at = |r_steps: i64, h_steps: i64, biome: i64| CellAt {
            dir: [one, Gi::ZERO, Gi::ZERO],
            h: Gi::new(h_steps) * step,
            biome: Gi::new(biome),
            r_steps: Gi::new(r_steps),
            water: c.sea_radius,
            province: Gi::ZERO,
        };
        // A cell whose centre is 39 steps under a surface at 2 000: rock, gap −39, and at 2 metres
        // of depth (39 steps is 0 whole metres) the topsoil of biome 1.
        let w = cell_word(&c, &at(2_000 - 39, 2_000, 1), Gi::ZERO, &[]);
        assert_eq!(gap_of_word(w), -39);
        assert_eq!(stratum_of_word(w), 5);
        // A cell 300 steps under the surface: two metres down, the subsoil.
        let w = cell_word(&c, &at(2_000 - 300, 2_000, 1), Gi::ZERO, &[]);
        assert_eq!(stratum_of_word(w), 6);
        assert_eq!(gap_of_word(w), -128, "past a cell of rock the byte clamps");
        // A cell exactly ON the surface reads 0 and is air (the fluid rule, over the sea).
        let w = cell_word(&c, &at(2_000, 2_000, 1), Gi::ZERO, &[]);
        assert_eq!(gap_of_word(w), 0);
        assert_eq!(stratum_of_word(w), 0);
        // A cell over the surface but UNDER the sea is water.
        let w = cell_word(&c, &at(900, 800, 1), Gi::ZERO, &[]);
        assert_eq!(stratum_of_word(w), 1);
        assert!(gap_of_word(w) > 0);
        // A CAVERN hollows a cell inside the band: the field over the threshold turns the cell to
        // air and lifts the gap.
        let deep = at(2_000 - 50, 2_000, 1);
        let value = c.cavern_threshold + (Gi::ONE << (NOISE_BITS - 2));
        let w = cell_word(&c, &deep, value, &[]);
        assert_eq!(stratum_of_word(w), 0, "a room is air");
        assert_eq!(
            gap_of_word(w),
            127,
            "five metres of hollow clamps to the top"
        );
        // The same cell with the field UNDER the threshold stays rock.
        let w = cell_word(&c, &deep, Gi::ZERO, &[]);
        assert_eq!(stratum_of_word(w), 5);
        // A TUBE through the cell hollows it just as a cavern does.
        let p = point_at(deep.dir, deep.r_steps);
        let tube = Tube {
            start: [p[0], p[1], p[2]],
            end: [p[0], p[1] + Gi::new(1_000), p[2]],
            radius_steps: Gi::new(4),
            inv_len2: Gi::new(crate::root::recip_pow2(1_000 * 1_000, TUBE_RECIP_BITS) as i64),
        };
        let w = cell_word(&c, &deep, Gi::ZERO, &[tube]);
        assert_eq!(stratum_of_word(w), 0);
        assert_eq!(gap_of_word(w), 4);
        // OUTSIDE the band neither carver is asked: the same tube leaves the cell alone.
        let shallow = at(2_000 - 5, 2_000, 1);
        let w = cell_word(&c, &shallow, value, &[tube]);
        assert_eq!(stratum_of_word(w), 5);
        // A COARSER RUNG: the rung shifts the gap and the hollow into cells of gap step.
        let coarse = CellCharter {
            rung: Gi::new(2),
            ..c
        };
        let w = cell_word(&coarse, &at(2_000 - 40, 2_000, 1), Gi::ZERO, &[]);
        assert_eq!(
            gap_of_word(w),
            -10,
            "a four-metre cell reads a quarter of the steps"
        );
        // The skips write the bytes the kernel would.
        let high = Gi::new(2_000) << LENGTH_BITS;
        let under_the_sea = Gi::new(500) << LENGTH_BITS;
        assert_eq!(gap_of_word(above_cell_word(&c, high, c.sea_radius)), 127);
        assert_eq!(stratum_of_word(above_cell_word(&c, high, c.sea_radius)), 0);
        assert_eq!(
            stratum_of_word(above_cell_word(&c, under_the_sea, c.sea_radius)),
            1
        );
        assert_eq!(gap_of_word(below_cell_word(&c)), -128);
        assert_eq!(stratum_of_word(below_cell_word(&c)), 13);
    }

    #[test]
    fn a_column_reads_its_cavern_from_the_flat_node_buffer_and_a_phantom_reads_nothing() {
        // A 2 × 2 × 2 lattice whose values are 0, 100, 200 … 700, laid out after two spare words.
        let nodes: Vec<Gi> = (0..10).map(|i| Gi::new((i - 2) * 100)).collect();
        let column = Column {
            base: Gi::new(2),
            na: Gi::ZERO,
            nb: Gi::ZERO,
            d0: Gi::new(2),
            d1: Gi::new(2),
            wa: Gi::ZERO,
            wb: Gi::ZERO,
            has: Gi::ONE,
            ..Default::default()
        };
        let layer = Layer {
            node: Gi::ZERO,
            weight: Gi::ZERO,
            ..Default::default()
        };
        assert_eq!(cavern_at(&column, &layer, &nodes), Gi::ZERO);
        let one = Gi::ONE << LENGTH_BITS;
        let far = Column {
            wa: one,
            wb: one,
            ..column
        };
        let top = Layer {
            weight: one,
            ..layer
        };
        assert_eq!(cavern_at(&far, &top, &nodes), Gi::new(700));
        // A corner phantom has no lattice and opens no room.
        let phantom = Column {
            has: Gi::ZERO,
            ..far
        };
        assert_eq!(cavern_at(&phantom, &top, &nodes), Gi::ZERO);
        assert_eq!(Layer::default().rule, Gi::ZERO);
        assert_eq!(LAYER_EVALUATED, 0);
        assert_eq!(LAYER_BELOW, 1);
        assert_eq!(LAYER_ABOVE, 2);
        assert_eq!(Gi::new(BIOME_MASK), Gi::new(3));
    }
}
