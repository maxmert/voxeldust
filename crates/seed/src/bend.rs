//! ★ THE FACE BEND — the map from a flat cube face onto the sphere, and its inverse.
//!
//! A face position `a` runs from `-1` to `+1` across a face. The bend turns it into a tangent value
//! `W(a)`, and one normalisation puts the direction `(n + W(a)·u + W(b)·v)` on the unit sphere. The
//! bend is a polynomial of degree five whose three constants sum to exactly `1.0`, so `W(1) = 1` and a
//! face edge lands exactly on the cube edge. Its derivative at the centre is `π/4`, which makes a cell
//! at the face centre exactly one metre and the radius arithmetic closed-form.
//!
//! **Everything here is a function of its inputs and of the constants below, computed with
//! operations IEEE-754 fixes on every target** (SL10 V1.4): add, subtract, multiply, divide and
//! square root; the round-to-integral family (`floor`, `ceil`, `round`); comparison, `abs`, `clamp`;
//! saturating integer casts; and integer shifts and `leading_zeros`. No transcendental function, no
//! fused multiply-add (Rust does not contract), no `f64::min`/`max`. ONE evaluation order, so the
//! server and every client name the same cell for the same position. The constants, the evaluation
//! order (Horner form), the inverse's FIRST GUESS and its STEP COUNT are part of the generator's
//! world identity (ruling V6, Format D): change any of them and every stored edit on every planet
//! re-addresses.
//!
//! **Scalars in the bend.** The bend runs on `f64` and `[f64; 3]`, under the leaf's own float fence
//! (`clippy.toml`): plain scalar arithmetic, no vector library. The boundary to the position lattice
//! lives in `vd-core`'s grid, above this crate.

/// `k₁ = π/4` — the standard library's CONSTANT (a literal bit pattern, never a function call).
pub const K1: f64 = std::f64::consts::FRAC_PI_4;
/// `k₂` — the cubic weight (the investigation's `VD-ASC5`).
pub const K2: f64 = 0.15;
/// `k₃ = 1 − k₁ − k₂` in THIS order, so that `(k₁ + k₂) + k₃` and `k₁ + (k₂ + k₃)` are both exactly
/// `1.0` in IEEE `f64` (asserted at compile time below; MEASURED 2026-09-07 in Python first, and the
/// crate's own assertion is the gate).
pub const K3: f64 = 1.0 - K1 - K2;
/// The Newton inverse runs exactly this many steps from the first guess `a₀ = t`. FOUR reaches the
/// `f64` floor from either guess (MEASURED: 2.2 × 10⁻¹⁶ worst residual over 200 001 samples); three
/// from the obvious alternative guess would leave a third of a cell at the largest legal body.
pub const INVERSE_STEPS: u32 = 4;

// THE CONSTANTS' SUM, in both evaluation orders, at compile time (U-2). A build on any target that
// cannot make these exact does not build at all.
const _: () = assert!((K1 + K2) + K3 == 1.0);
const _: () = assert!(K1 + (K2 + K3) == 1.0);

/// The forward bend `W(a) = k₁a + k₂a³ + k₃a⁵`, in Horner form: `a·(k₁ + a²·(k₂ + a²·k₃))`.
#[must_use]
pub fn bend(a: f64) -> f64 {
    let a2 = a * a;
    a * (K1 + a2 * (K2 + a2 * K3))
}

/// The inverse bend: the `a` with `W(a) = t`, by [`INVERSE_STEPS`] Newton steps from `a₀ = t`, then
/// clamped to the face. The derivative `k₁ + a²·(3k₂ + a²·5k₃)` is positive everywhere (every constant
/// is positive), so no step divides by zero. A `t` a hair outside `[−1, 1]` — which rounding at a cube
/// edge can produce — clamps to the edge rather than naming a cell off the face.
#[must_use]
pub fn unbend(t: f64) -> f64 {
    let mut a = t;
    let mut step = 0;
    while step < INVERSE_STEPS {
        let a2 = a * a;
        let f = a * (K1 + a2 * (K2 + a2 * K3)) - t;
        let df = K1 + a2 * (3.0 * K2 + a2 * (5.0 * K3));
        a -= f / df;
        step += 1;
    }
    clamp_unit(a)
}

/// Clamp to `[−1, 1]`. `f64::clamp` is two comparisons that return the input itself when it is not
/// outside the range — never `f64::min`/`max`, whose result on a signed zero the standard leaves
/// unspecified (ruling V6 D, the fenced float's rule, kept here too).
fn clamp_unit(a: f64) -> f64 {
    a.clamp(-1.0, 1.0)
}

/// One of the six cube faces. The discriminant is the `face` byte of a cell address and is part of
/// the address format (ruling V6, Format A): it never renumbers.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
#[repr(u8)]
pub enum Face {
    PosX = 0,
    NegX = 1,
    PosY = 2,
    NegY = 3,
    PosZ = 4,
    NegZ = 5,
}

/// An integer unit axis: exactly one non-zero component, `±1`. Integer, so the basis table and the
/// seam table are exact and can be built at compile time.
pub type Axis = [i8; 3];

/// A face's basis: its outward normal `n` and its two tangent axes `u` (the `i` direction) and `v`
/// (the `j` direction), right-handed as `(u, v, n)`: `u × v = n` on every face.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FaceBasis {
    pub n: Axis,
    pub u: Axis,
    pub v: Axis,
}

/// THE FACE BASIS TABLE — part of the address format. A cell's `(i, j)` counts along `u` and `v`.
pub const BASIS: [FaceBasis; 6] = [
    // PosX: (u, v, n) = (+Y, +Z, +X)
    FaceBasis {
        n: [1, 0, 0],
        u: [0, 1, 0],
        v: [0, 0, 1],
    },
    // NegX: (u, v, n) = (+Z, +Y, −X)
    FaceBasis {
        n: [-1, 0, 0],
        u: [0, 0, 1],
        v: [0, 1, 0],
    },
    // PosY: (u, v, n) = (+Z, +X, +Y)
    FaceBasis {
        n: [0, 1, 0],
        u: [0, 0, 1],
        v: [1, 0, 0],
    },
    // NegY: (u, v, n) = (+X, +Z, −Y)
    FaceBasis {
        n: [0, -1, 0],
        u: [1, 0, 0],
        v: [0, 0, 1],
    },
    // PosZ: (u, v, n) = (+X, +Y, +Z)
    FaceBasis {
        n: [0, 0, 1],
        u: [1, 0, 0],
        v: [0, 1, 0],
    },
    // NegZ: (u, v, n) = (+Y, +X, −Z)
    FaceBasis {
        n: [0, 0, -1],
        u: [0, 1, 0],
        v: [1, 0, 0],
    },
];

impl Face {
    /// Every face, in discriminant order.
    pub const ALL: [Face; 6] = [
        Face::PosX,
        Face::NegX,
        Face::PosY,
        Face::NegY,
        Face::PosZ,
        Face::NegZ,
    ];

    /// The face byte of an address.
    #[must_use]
    pub const fn index(self) -> u8 {
        self as u8
    }

    /// The face for an address byte; `None` for a byte no face owns (a decoder REFUSES, never defaults).
    #[must_use]
    pub const fn from_index(b: u8) -> Option<Face> {
        match b {
            0 => Some(Face::PosX),
            1 => Some(Face::NegX),
            2 => Some(Face::PosY),
            3 => Some(Face::NegY),
            4 => Some(Face::PosZ),
            5 => Some(Face::NegZ),
            _ => None,
        }
    }

    /// This face's basis row.
    #[must_use]
    pub const fn basis(self) -> FaceBasis {
        BASIS[self as usize]
    }

    /// The face whose outward normal is `axis`. Every unit axis names exactly one face, so this is
    /// total over unit axes; a non-unit axis (never produced by the table) answers `PosX` by the
    /// fall-through, which the seam-table test excludes by construction.
    #[must_use]
    pub const fn with_normal(axis: Axis) -> Face {
        let mut f = 0;
        while f < 6 {
            if axis_eq(BASIS[f].n, axis) {
                // SAFETY-FREE: `f < 6` and every value in `0..6` is a face discriminant.
                return match f {
                    0 => Face::PosX,
                    1 => Face::NegX,
                    2 => Face::PosY,
                    3 => Face::NegY,
                    4 => Face::PosZ,
                    _ => Face::NegZ,
                };
            }
            f += 1;
        }
        Face::PosX
    }
}

/// Exact integer-axis equality, usable at compile time.
#[must_use]
pub const fn axis_eq(a: Axis, b: Axis) -> bool {
    a[0] == b[0] && a[1] == b[1] && a[2] == b[2]
}

/// The negated axis.
#[must_use]
pub const fn axis_neg(a: Axis) -> Axis {
    [-a[0], -a[1], -a[2]]
}

/// `d · axis` — exact, because the axis components are `0` or `±1`.
#[must_use]
pub fn dot_axis(d: [f64; 3], axis: Axis) -> f64 {
    d[0] * f64::from(axis[0]) + d[1] * f64::from(axis[1]) + d[2] * f64::from(axis[2])
}

/// Which face a direction falls on: the axis with the largest magnitude, its sign choosing the side.
/// Ties resolve `x` before `y` before `z` (a point exactly on a cube edge belongs to ONE face), and a
/// zero component counts as positive, so the answer is total and deterministic.
#[must_use]
pub fn face_of(d: [f64; 3]) -> Face {
    let ax = d[0].abs();
    let ay = d[1].abs();
    let az = d[2].abs();
    if ax >= ay && ax >= az {
        if d[0] >= 0.0 { Face::PosX } else { Face::NegX }
    } else if ay >= az {
        if d[1] >= 0.0 { Face::PosY } else { Face::NegY }
    } else if d[2] >= 0.0 {
        Face::PosZ
    } else {
        Face::NegZ
    }
}

/// The face coordinates `(t, s)` of a direction on `face`: the tangents `d·u / d·n` and `d·v / d·n`.
/// On the face [`face_of`] chose, `d·n` is the largest component and positive, so both lie in
/// `[−1, 1]` up to rounding.
#[must_use]
pub fn face_coords(face: Face, d: [f64; 3]) -> (f64, f64) {
    let b = face.basis();
    let dn = dot_axis(d, b.n);
    (dot_axis(d, b.u) / dn, dot_axis(d, b.v) / dn)
}

/// The unit direction of face position `(a, b)` on `face`: `normalize(n + W(a)·u + W(b)·v)`.
#[must_use]
pub fn direction(face: Face, a: f64, b: f64) -> [f64; 3] {
    let basis = face.basis();
    let wa = bend(a);
    let wb = bend(b);
    let x = f64::from(basis.n[0]) + wa * f64::from(basis.u[0]) + wb * f64::from(basis.v[0]);
    let y = f64::from(basis.n[1]) + wa * f64::from(basis.u[1]) + wb * f64::from(basis.v[1]);
    let z = f64::from(basis.n[2]) + wa * f64::from(basis.u[2]) + wb * f64::from(basis.v[2]);
    normalize([x, y, z])
}

/// THE INTEGER DIRECTION (ruling F7): the unit direction of cell `(face, i, j)` at 40 fraction bits
/// from the recipe's integer bend, for a body whose cell-count reciprocal at this rung is `inv_n`
/// (`vd_recipe::bend::inv_n_of(n_l)`). The same word triple on every host; the float [`direction`]
/// stays beside it for the inverse path until its integer form lands.
#[must_use]
pub fn direction_q(face: Face, i: i32, j: i32, inv_n: vd_recipe::Gi) -> [vd_recipe::Gi; 3] {
    vd_recipe::bend::direction(i32::from(face.index()), i, j, inv_n)
}

/// `v / |v|`, one square root and one divide per component, in this order.
#[must_use]
pub fn normalize(v: [f64; 3]) -> [f64; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    [v[0] / len, v[1] / len, v[2] / len]
}

/// ★ WHERE A DIRECTION STANDS AMONG THE CENTRES OF THE CELLS (F8-17a, rule (f); ruling PH83; the step 1 plan's §3.127): on which face,
/// between which of its rung-0 cells, and how far on from the one before to the next one along each of the face's axes. The curve
/// between the cells reads the four by four cells round it ([`Self::cells`]), so a host that keeps a cell's height by its face and its
/// two numbers reads each cell once.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmongCells {
    pub face: Face,
    /// The cell whose centre is the last one that is not past the direction, along each axis: the second column and the second row
    /// of the four by four. (A number under nought is a cell past the face's edge.)
    pub cell: (i32, i32),
    /// The fraction from that centre to the next one along the first axis and along the second one, in `[0, 1)`.
    pub ta: f64,
    pub tb: f64,
}

impl AmongCells {
    /// The four by four cells round the direction, row by row (`row * 4 + column`), by their two numbers on the face's grid.
    #[must_use]
    pub fn cells(&self) -> [(i32, i32); 16] {
        let (i, j) = self.cell;
        std::array::from_fn(|k| {
            let k = k as i32;
            (i - 1 + (k & 3), j - 1 + (k >> 2))
        })
    }
}

/// Where the direction `dir` stands among the rung-0 cells of a body with `n0` of them along a face's edge.
#[must_use]
pub fn among_cells(dir: [f64; 3], n0: u32) -> AmongCells {
    let face = face_of(dir);
    let (t, s) = face_coords(face, dir);
    let n = f64::from(n0);
    let cu = (unbend(t) + 1.0) * 0.5 * n - 0.5;
    let cv = (unbend(s) + 1.0) * 0.5 * n - 0.5;
    let (i, j) = (cu.floor(), cv.floor());
    AmongCells {
        face,
        cell: (i as i32, j as i32),
        ta: cu - i,
        tb: cv - j,
    }
}

/// The direction of the centre of a rung-0 cell, by its two numbers on `face`'s grid with `n0` cells along an edge. The centre of one past
/// the face's edge lies on the bend's own continuation: a direction on the next face.
#[must_use]
pub fn cell_centre(face: Face, (i, j): (i32, i32), n0: u32) -> [f64; 3] {
    let along = |k: i32| (f64::from(k) + 0.5) / f64::from(n0) * 2.0 - 1.0;
    direction(face, along(i), along(j))
}

/// ★ THE SIXTEEN CELLS ROUND A DIRECTION (the physics track's cure of S1.6's downhill defect, part A; the step 1 plan's
/// §3.25): the directions of the centres of the 4 × 4 rung-0 cells round `dir` (`n0` cells along a face's edge), from one
/// cell before the point to two after along each of the face's axes (rows along the second axis, columns along the first,
/// as the fine level's [`vd_recipe`] curve reads its words), and the point's fractions between the middle centres.
///
/// A centre off the face (the point within a cell and a half of a face's edge) lies on the bend's own continuation past
/// the edge: a direction on the next face. A ground that answers one height a cell reads there the cell that holds that
/// direction (registered: the floor at a face's edge reads the next face's cells off this face's grid).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellStencil {
    /// The sixteen centres' directions, `dirs[row * 4 + column]`.
    pub dirs: [[f64; 3]; 16],
    /// The point's fraction from the second column's centre to the third's, in `[0, 1)`.
    pub ta: f64,
    /// The point's fraction from the second row's centre to the third's, in `[0, 1)`.
    pub tb: f64,
}

/// ★ THE STENCIL OF [`between_cells`]: the sixteen cells round `dir` and its fractions (see [`CellStencil`]).
#[must_use]
pub fn cell_stencil(dir: [f64; 3], n0: u32) -> CellStencil {
    let among = among_cells(dir, n0);
    CellStencil {
        dirs: among.cells().map(|cell| cell_centre(among.face, cell, n0)),
        ta: among.ta,
        tb: among.tb,
    }
}

/// The four Catmull–Rom weights at the fraction `t` (the fine level's curve, `vd_recipe::macro_field::weights`, in
/// floating point): `(−t³ + 2t² − t)/2`, `(3t³ − 5t² + 2)/2`, `(−3t³ + 4t² + t)/2`, `(t³ − t²)/2`.
fn curve_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        (2.0 * t2 - t3 - t) * 0.5,
        (3.0 * t3 - 5.0 * t2 + 2.0) * 0.5,
        (4.0 * t2 - 3.0 * t3 + t) * 0.5,
        (t3 - t2) * 0.5,
    ]
}

/// ★ THE CURVE OVER SIXTEEN HEIGHTS (part A): the Catmull–Rom value of `h[row * 4 + column]` at the fractions `ta` (along
/// the columns) and `tb` (along the rows), summed row by row as the fine level's curve is. The heights are read from the
/// second row's second height, so a radius of millions of metres keeps its fine digits. The curve passes through every
/// height, its slope is continuous across every centre, and it gives a quadratic exactly.
///
/// **Example.** Sixteen heights that rise 0.1 m a cell along the columns read at `ta = 0.25` 0.025 m over the second
/// column's height: a 10 % ramp read between its cells is the ramp.
#[must_use]
pub fn catmull_rom(h: &[f64; 16], ta: f64, tb: f64) -> f64 {
    let base = h[5];
    let (wa, wb) = (curve_weights(ta), curve_weights(tb));
    let mut out = 0.0;
    for (row, w_row) in wb.iter().enumerate() {
        let mut along = 0.0;
        for (column, w) in wa.iter().enumerate() {
            along += (h[row * 4 + column] - base) * w;
        }
        out += along * w_row;
    }
    base + out
}

/// ★ THE FLOOR BETWEEN THE CELLS (the physics track's cure of S1.6's downhill defect, part A; the step 1 plan's §3.25;
/// the owner's word "Proceed with the cure", 2026-12-13): the ground at `dir` from a ground that answers one height a
/// rung-0 cell (`cell`, read at a cell's centre's direction): the Catmull–Rom curve over the 4 × 4 cells round the point
/// ([`cell_stencil`], [`catmull_rom`]) — the form the fine level itself uses one level up. `None` where any of the sixteen
/// cells is not held. ONE function: the realm's shard reads its floor through it, and the sim's fixtures with it.
///
/// **Example.** A walker on a 10 % slope of the home planet: the shard's ground answers one height a metre, a staircase of
/// 0.1 m steps. Read through this function the walker's floor is the slope itself, with no step at a cell's edge.
pub fn between_cells(
    dir: [f64; 3],
    n0: u32,
    cell: &mut dyn FnMut([f64; 3]) -> Option<f64>,
) -> Option<f64> {
    let stencil = cell_stencil(dir, n0);
    let mut h = [0.0; 16];
    for (k, d) in stencil.dirs.iter().enumerate() {
        h[k] = cell(*d)?;
    }
    Some(catmull_rom(&h, stencil.ta, stencil.tb))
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

    /// The face byte on the wire is the address format's face number (ruling V6, Format A) — the
    /// serde index, pinned face by face, so a reorder can never re-label a cell address.
    #[test]
    fn every_face_encodes_as_its_address_byte() {
        let table = [
            (Face::PosX, 0u8),
            (Face::NegX, 1),
            (Face::PosY, 2),
            (Face::NegY, 3),
            (Face::PosZ, 4),
            (Face::NegZ, 5),
        ];
        for (face, byte) in table {
            assert_eq!(
                postcard::to_allocvec(&face).expect("encodes"),
                vec![byte],
                "{face:?}"
            );
            assert_eq!(face as u8, byte, "{face:?}: the repr and the wire agree");
            assert_eq!(postcard::from_bytes::<Face>(&[byte]), Ok(face));
        }
        assert!(
            postcard::from_bytes::<Face>(&[6]).is_err(),
            "a seventh face is refused"
        );
    }

    #[test]
    fn the_bend_is_odd_monotone_and_reaches_the_edge_exactly() {
        assert_eq!(bend(0.0), 0.0);
        assert_eq!(
            bend(1.0),
            1.0,
            "W(1) = 1: the face edge lands on the cube edge"
        );
        assert_eq!(bend(-1.0), -1.0);
        let mut last = bend(-1.0);
        let mut i = 1;
        while i <= 2000 {
            let a = -1.0 + f64::from(i) / 1000.0;
            let w = bend(a);
            assert!(w > last, "monotone at a = {a}");
            assert!((bend(-a) + w).abs() < 1e-15, "odd at a = {a}");
            last = w;
            i += 1;
        }
    }

    #[test]
    fn the_inverse_reaches_the_f64_floor_across_the_face_at_the_largest_legal_body() {
        // U-1: the residual in CELLS at N = 2^26, sampled densely, from the frozen guess and count.
        let n = f64::from(1u32 << 26);
        let mut worst_cells = 0.0_f64;
        let mut i = 0;
        while i <= 200_000 {
            let a = -1.0 + f64::from(i) / 100_000.0;
            let back = unbend(bend(a));
            let cells = (back - a).abs() * n / 2.0;
            if cells > worst_cells {
                worst_cells = cells;
            }
            i += 1;
        }
        assert!(
            worst_cells < 1e-6,
            "the inverse bend's worst residual is {worst_cells} cells at N = 2^26 (gate: < 1e-6)"
        );
    }

    #[test]
    fn the_inverse_clamps_a_tangent_that_rounding_pushed_past_the_edge() {
        assert_eq!(unbend(1.000_000_1), 1.0, "past +1 clamps to the edge");
        assert_eq!(unbend(-1.000_000_1), -1.0, "past -1 clamps to the edge");
        assert_eq!(unbend(0.0), 0.0, "the centre is a fixed point");
        assert_eq!(unbend(1.0), 1.0, "the edge is a fixed point");
    }

    #[test]
    fn every_face_basis_is_right_handed_and_names_a_distinct_normal() {
        for f in Face::ALL {
            let b = f.basis();
            // u × v == n
            let cross = [
                b.u[1] * b.v[2] - b.u[2] * b.v[1],
                b.u[2] * b.v[0] - b.u[0] * b.v[2],
                b.u[0] * b.v[1] - b.u[1] * b.v[0],
            ];
            assert_eq!(cross, b.n, "face {f:?} basis is right-handed");
            assert_eq!(Face::with_normal(b.n), f, "the normal names the face back");
            assert_eq!(Face::from_index(f.index()), Some(f), "the byte round-trips");
        }
        assert_eq!(Face::from_index(6), None, "a byte no face owns is refused");
        assert_eq!(
            Face::with_normal([0, 0, 0]),
            Face::PosX,
            "the fall-through arm (never reached by a unit axis) is total"
        );
        assert_eq!(axis_neg([1, 0, 0]), [-1, 0, 0]);
    }

    #[test]
    fn face_of_picks_the_largest_axis_and_resolves_ties_and_zeros_deterministically() {
        assert_eq!(face_of([0.9, 0.1, 0.2]), Face::PosX);
        assert_eq!(face_of([-0.9, 0.1, 0.2]), Face::NegX);
        assert_eq!(face_of([0.1, 0.9, 0.2]), Face::PosY);
        assert_eq!(face_of([0.1, -0.9, 0.2]), Face::NegY);
        assert_eq!(face_of([0.1, 0.2, 0.9]), Face::PosZ);
        assert_eq!(face_of([0.1, 0.2, -0.9]), Face::NegZ);
        // Ties: x before y before z; an edge point belongs to one face.
        assert_eq!(face_of([0.7, 0.7, 0.1]), Face::PosX);
        assert_eq!(face_of([0.1, 0.7, 0.7]), Face::PosY);
        assert_eq!(
            face_of([0.0, 0.0, 0.0]),
            Face::PosX,
            "a zero direction is still total"
        );
    }

    #[test]
    fn direction_and_face_coords_round_trip_on_every_face() {
        for f in Face::ALL {
            let mut i = 0;
            while i <= 20 {
                let a = -1.0 + f64::from(i) / 10.0;
                let b = 1.0 - f64::from(i) / 10.0;
                let d = direction(f, a, b);
                let len = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                assert!((len - 1.0).abs() < 1e-15, "unit length on {f:?}");
                // An interior point lands on its own face. A point ON a cube edge or corner ties, and
                // the tie rule gives it to ONE neighbouring face — by design, so the face check skips
                // the edge samples; the coordinate round trip below still holds on the source face.
                if (a.abs() < 1.0) & (b.abs() < 1.0) {
                    assert_eq!(
                        face_of(d),
                        f,
                        "the direction lands on its own face ({f:?}, {a}, {b})"
                    );
                }
                let (t, s) = face_coords(f, d);
                assert!((unbend(t) - a).abs() < 1e-12, "a round-trips on {f:?}");
                assert!((unbend(s) - b).abs() < 1e-12, "b round-trips on {f:?}");
                i += 1;
            }
        }
    }

    #[test]
    fn the_cell_edge_spread_across_a_face_is_the_measured_band() {
        // U-3: the tangential cell edge under the bend, scaled so the face-centre cell is 1.000 m at
        // N cells per edge: |d(direction)/da| · (2/N) · R with R = 2N/π ⇒ |d dir/da| · 4/π.
        let mut lo = f64::MAX;
        let mut hi = 0.0_f64;
        let h = 1e-6;
        let mut i = 0;
        while i <= 400 {
            let a = -1.0 + f64::from(i) / 200.0;
            let mut j = 0;
            while j <= 400 {
                let b = -1.0 + f64::from(j) / 200.0;
                let p = direction(Face::PosX, a - h, b);
                let q = direction(Face::PosX, a + h, b);
                let d = [
                    (q[0] - p[0]) / (2.0 * h),
                    (q[1] - p[1]) / (2.0 * h),
                    (q[2] - p[2]) / (2.0 * h),
                ];
                // The cell edge is |∂dir/∂a| · (2/N) · R = |∂dir/∂a| · 4/π = |∂dir/∂a| / k₁.
                let edge = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / K1;
                lo = if edge < lo { edge } else { lo };
                hi = if edge > hi { edge } else { hi };
                j += 40;
            }
            i += 40;
        }
        let centre = {
            let p = direction(Face::PosX, -h, 0.0);
            let q = direction(Face::PosX, h, 0.0);
            let d = [
                (q[0] - p[0]) / (2.0 * h),
                (q[1] - p[1]) / (2.0 * h),
                (q[2] - p[2]) / (2.0 * h),
            ];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt() / K1
        };
        assert!(
            (centre - 1.0).abs() < 1e-6,
            "the face-centre cell is 1.000 m (got {centre})"
        );
        assert!(lo > 0.70, "the narrowest cell edge is ~0.707 m (got {lo})");
        assert!(lo < 0.72, "the narrowest cell edge is ~0.707 m (got {lo})");
        assert!(hi > 0.99, "the widest cell edge is ~1.005 m (got {hi})");
        assert!(hi < 1.02, "the widest cell edge is ~1.005 m (got {hi})");
    }

    #[test]
    fn the_integer_direction_matches_the_float_bend_within_a_few_units() {
        // MEASURED (bench part 3): within 0.02 mm laterally on the home planet — under four units
        // of 2⁻⁴⁰; eight is the bar here, on every face, at the centre, the edges and a corner.
        let n_l = 9_961_472u32;
        let inv_n = vd_recipe::bend::inv_n_of(n_l);
        let one = (1u64 << vd_recipe::bend::DIR_BITS) as f64;
        for face in [
            Face::PosX,
            Face::NegX,
            Face::PosY,
            Face::NegY,
            Face::PosZ,
            Face::NegZ,
        ] {
            for (i, j) in [
                (0, 0),
                (4_980_736, 4_980_736),
                (9_961_471, 0),
                (7, 9_961_471),
            ] {
                let f = direction(
                    face,
                    crate::ladder::face_param(i, n_l),
                    crate::ladder::face_param(j, n_l),
                );
                let q = direction_q(face, i, j, inv_n);
                for c in 0..3 {
                    let units = (q[c].raw() as f64 - f[c] * one).abs();
                    assert!(units <= 8.0, "{face:?} ({i}, {j}) [{c}]: {units} units");
                }
            }
        }
        // The recipe's basis table is this crate's.
        for face in [
            Face::PosX,
            Face::NegX,
            Face::PosY,
            Face::NegY,
            Face::PosZ,
            Face::NegZ,
        ] {
            let b = face.basis();
            // ★ THE KERNEL'S OWN FORM, not the table beside it: `basis_of` is the function every
            // direction on either host reads, and `BASIS` is read by no kernel at all. Comparing
            // the table alone would leave a mistyped row in the match invisible to every gate.
            let r = vd_recipe::bend::basis_of(i32::from(face.index()));
            let wide = |a: Axis| [i32::from(a[0]), i32::from(a[1]), i32::from(a[2])];
            assert_eq!(
                (wide(b.n), wide(b.u), wide(b.v)),
                (r.n, r.u, r.v),
                "{face:?}"
            );
            assert_eq!(r, vd_recipe::bend::BASIS[face.index() as usize], "{face:?}");
        }
    }

    /// The larger of two numbers, by the comparison the fence asks for (no `f64::max`).
    fn larger(a: f64, b: f64) -> f64 {
        if a >= b { a } else { b }
    }

    /// The home planet's rung-0 cells along a face's edge (its level's radius `2N/π`), for part A's gate.
    const HOME_N0: u32 = 9_967_266;
    /// The home planet's level, metres: the base every fixture height stands on.
    const HOME_R: f64 = 6_345_330.037;

    /// A point's cell coordinates on `face` (the centres at whole numbers): the stencil's own coordinate.
    fn cell_coords(d: [f64; 3]) -> (f64, f64) {
        let (t, s) = face_coords(face_of(d), d);
        let n = f64::from(HOME_N0);
        (
            (unbend(t) + 1.0) * 0.5 * n - 0.5,
            (unbend(s) + 1.0) * 0.5 * n - 0.5,
        )
    }

    /// The direction of the point at cell coordinates `(cu, cv)` on the face `+X`.
    fn at_cells(cu: f64, cv: f64) -> [f64; 3] {
        let n = f64::from(HOME_N0);
        direction(
            Face::PosX,
            (cu + 0.5) / n * 2.0 - 1.0,
            (cv + 0.5) / n * 2.0 - 1.0,
        )
    }

    /// The cell a centre's direction names: its two indices.
    fn cell_of(d: [f64; 3]) -> (f64, f64) {
        let (cu, cv) = cell_coords(d);
        ((cu + 0.5).floor(), (cv + 0.5).floor())
    }

    /// A fixture of one height a cell from a function of the cell's two indices.
    fn read(f: &dyn Fn(f64, f64) -> f64, cu: f64, cv: f64) -> f64 {
        between_cells(at_cells(cu, cv), HOME_N0, &mut |d| {
            let (i, j) = cell_of(d);
            Some(f(i, j))
        })
        .expect("every cell is held")
    }

    /// ★ PART A's GATE (the step 1 plan's §3.25 item 5, the tolerances written before the run): cells from a linear ramp
    /// and from a parabola read between their centres give the ramp and the parabola within 10⁻⁷ m.
    #[test]
    fn part_a_the_floor_between_the_cells_gives_a_ramp_and_a_parabola() {
        let c0 = f64::from(HOME_N0 / 2) - 0.5;
        let ramp = |i: f64, j: f64| HOME_R + 0.1 * (i - c0) - 0.3 * (j - c0);
        let bowl =
            |i: f64, j: f64| HOME_R + 0.05 * (i - c0) * (i - c0) + 0.02 * (i - c0) * (j - c0);
        let (mut worst_ramp, mut worst_bowl) = (0.0_f64, 0.0_f64);
        for k in 0..400_u32 {
            let cu = c0 - 7.0 + f64::from(k) * 0.0371;
            let cv = c0 + 3.0 - f64::from(k) * 0.0173;
            let (u, v) = cell_coords(at_cells(cu, cv));
            worst_ramp = larger(
                worst_ramp,
                (read(&ramp, cu, cv) - (HOME_R + 0.1 * (u - c0) - 0.3 * (v - c0))).abs(),
            );
            let want = HOME_R + 0.05 * (u - c0) * (u - c0) + 0.02 * (u - c0) * (v - c0);
            worst_bowl = larger(worst_bowl, (read(&bowl, cu, cv) - want).abs());
        }
        eprintln!(
            "PART A READING: the ramp within {worst_ramp:.3e} m, the parabola within {worst_bowl:.3e} m"
        );
        assert!(worst_ramp <= 1.0e-7, "the ramp: {worst_ramp}");
        assert!(worst_bowl <= 1.0e-7, "the parabola: {worst_bowl}");
        // The curve passes through each height at its cell's centre.
        assert!((read(&bowl, c0 + 2.0, c0 - 1.0) - bowl(c0 + 2.0, c0 - 1.0)).abs() <= 1.0e-7);
    }

    /// ★ PART A's GATE, CONTINUITY (§3.25 item 5): on rough cells (a hashed height in a metre's range each) the read and its
    /// slope are continuous where the curve's pieces join (the cells' centres) and at the cells' edges — two points
    /// 2⁻²⁰ of a cell apart differ in height by no more than the slope times their distance plus 10⁻⁷ m, and the slopes on
    /// the two sides (by second-order one-sided differences over steps of 2⁻¹⁰ of a cell) differ by under 10⁻⁴.
    #[test]
    fn part_a_the_floor_between_the_cells_and_its_slope_are_continuous() {
        let rough = |i: f64, j: f64| {
            let k = (i as i64).wrapping_mul(0x9E37_79B9) ^ (j as i64).wrapping_mul(0x85EB_CA6B);
            HOME_R + f64::from((k.rem_euclid(1_000)) as u32) / 1_000.0
        };
        let c0 = f64::from(HOME_N0 / 2);
        let (h, tiny) = (1.0 / 1024.0, 1.0 / 1_048_576.0);
        let (mut worst_jump, mut worst_kink) = (0.0_f64, 0.0_f64);
        for k in 0..40_u32 {
            for offset in [0.0, 0.5] {
                let edge = c0 + f64::from(k) + offset;
                let cv = c0 + 0.37 + 0.11 * f64::from(k);
                let f = |cu: f64| read(&rough, cu, cv);
                let left = (3.0 * f(edge) - 4.0 * f(edge - h) + f(edge - 2.0 * h)) / (2.0 * h);
                let right = (-3.0 * f(edge) + 4.0 * f(edge + h) - f(edge + 2.0 * h)) / (2.0 * h);
                let slope = larger(left.abs(), right.abs());
                let jump = (f(edge + tiny * 0.5) - f(edge - tiny * 0.5)).abs() - slope * tiny;
                worst_jump = larger(worst_jump, jump);
                worst_kink = larger(worst_kink, (left - right).abs());
            }
        }
        eprintln!(
            "PART A READING: a jump over the slope's {worst_jump:.3e} m, a kink {worst_kink:.3e}"
        );
        assert!(worst_jump <= 1.0e-7, "the read is continuous: {worst_jump}");
        assert!(worst_kink < 1.0e-4, "its slope is continuous: {worst_kink}");
    }

    /// The stencil as it was written before a cell had a name (F8-17a): the centres' face parameters from the column's and the row's
    /// distance from the point's own cell.
    fn stencil_before(dir: [f64; 3], n0: u32) -> CellStencil {
        let face = face_of(dir);
        let (t, s) = face_coords(face, dir);
        let n = f64::from(n0);
        let cu = (unbend(t) + 1.0) * 0.5 * n - 0.5;
        let cv = (unbend(s) + 1.0) * 0.5 * n - 0.5;
        let (i, j) = (cu.floor(), cv.floor());
        let mut dirs = [[0.0; 3]; 16];
        for row in 0..4_u8 {
            for column in 0..4_u8 {
                let a = (i + f64::from(column) - 0.5) / n * 2.0 - 1.0;
                let b = (j + f64::from(row) - 0.5) / n * 2.0 - 1.0;
                dirs[usize::from(row * 4 + column)] = direction(face, a, b);
            }
        }
        CellStencil {
            dirs,
            ta: cu - i,
            tb: cv - j,
        }
    }

    /// ★ G-CELLS-SAME, the stencil's part (F8-17a, rule (f)): THE CENTRE OF A CELL BY ITS NAME IS THE CENTRE THAT THE STENCIL HAD, to the
    /// bit, wherever a direction points: all over the globe, at the edges of the faces and at the cube's corners, for a small
    /// moon and for the largest ladder. So a host that keeps a cell's height by its name gives each read the height that it had.
    ///
    /// PREDICTED before its run: PASSES (whole and half numbers are exact as numbers of 64 bits).
    #[test]
    fn g_cells_same_a_cells_centre_by_its_name_is_the_stencils_to_the_bit() {
        let mut seen = std::collections::BTreeSet::new();
        for n0 in [1_024, 157_080, HOME_N0, 1 << 27] {
            let n = f64::from(n0);
            for k in 0..3_000_u32 {
                let (x, y) = (f64::from(k) * 0.618_034, f64::from(k) * 0.754_878);
                let (x, y) = (x - x.floor(), y - y.floor());
                // Every third one within two cells of a face's edge, and every ninth one of a corner.
                let edge = |u: f64| 1.0 - u * 4.0 / n;
                let (a, b) = match k % 9 {
                    0 => (edge(x), edge(y)),
                    3 => (edge(x), 2.0 * y - 1.0),
                    6 => (2.0 * x - 1.0, -edge(y)),
                    _ => (2.0 * x - 1.0, 2.0 * y - 1.0),
                };
                let face = Face::from_index((k / 9 % 6) as u8).expect("a face");
                let dir = direction(face, a, b);
                let now = cell_stencil(dir, n0);
                assert_eq!(now, stencil_before(dir, n0), "{n0} {face:?} {a} {b}");
                let AmongCells { face, cell, .. } = among_cells(dir, n0);
                let side = |c: i32| [c < 1, c > n0 as i32 - 4];
                seen.insert((face, side(cell.0), side(cell.1)));
            }
        }
        let (low, inside, high) = ([true, false], [false, false], [false, true]);
        for face in (0..6).filter_map(Face::from_index) {
            for sides in [
                (high, high),
                (high, inside),
                (inside, low),
                (inside, inside),
            ] {
                assert!(
                    seen.contains(&(face, sides.0, sides.1)),
                    "{face:?} {sides:?}"
                );
            }
        }
    }

    /// The read answers nothing where one of its sixteen cells is not held; near a face's edge its stencil reads the next
    /// face's cells, and the read stays finite.
    #[test]
    fn the_floor_between_the_cells_needs_all_sixteen_and_reads_past_a_faces_edge() {
        let c0 = f64::from(HOME_N0 / 2);
        let mut count = 0;
        let none = between_cells(at_cells(c0, c0), HOME_N0, &mut |_| {
            count += 1;
            (count < 9).then_some(HOME_R)
        });
        assert_eq!(none, None);
        assert_eq!(count, 9, "it stops at the first cell it lacks");
        let n = f64::from(HOME_N0);
        let stencil = cell_stencil(at_cells(n - 1.2, c0), HOME_N0);
        assert_ne!(
            face_of(stencil.dirs[3]),
            Face::PosX,
            "past the edge: the next face"
        );
        let edge = between_cells(at_cells(n - 1.2, c0), HOME_N0, &mut |_| Some(HOME_R));
        assert_eq!(edge, Some(HOME_R), "a level ground reads level at the edge");
    }
}
