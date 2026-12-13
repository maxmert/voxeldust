//! ★ THE LOOSE ROCKS WHERE ROCK IS, ONE LAW FOR BOTH HOSTS (ruling B389: "Field + shared code"; the plants' design
//! `docs/investigation/2026-12-12/stateless_plants_design.md` §9a step 4). The law is B327–B330's (`docs/investigation/2026-11-30/
//! rocks_by_law_design.md`, the client's `vd_client::rocks` it moves here), now under the generator's fence in two halves:
//!
//! - **THE FIELD** ([`rock_field`]): each 16 m cell of a finished tile, the cover its clasts make (`1 − e^(−Λ)`: the joint blocks
//!   resting on gentle bare rock and the talus the steep bare rock round it sheds), its rock kind, its channel share and the
//!   least clast its channel keeps. The planet's shard makes it with the tile's plants record, from the tile's own plane (its
//!   bare share, [`crate::plants::field::P_BARE`]) and ground, and sends it with the record.
//! - **THE CLASTS** ([`cell_clasts`]): each rung-0 cell's clasts from the field read at its place ([`RockFields::at`]) — how many,
//!   where in the cell, how big, turned how — by integer draws and the fenced float, so every host holding the fields holds the
//!   same rocks: the client draws them, the shard's physics will collide with them.
//!
//! **The laws** (each named and sourced in `vd_client::rocks` before this move, unchanged):
//! - SIZE: Verdian et al. 2021 (ESurf 9:1073) — a rock's clasts Weibull at its joint spacing, the median b-axis
//!   [`SPACING_TO_B`] × the median spacing ([`SPACINGS`], a NAMED California calibration, the nearest measured kind where none).
//! - WHERE: the bare rock by the soil law; on ground gentler than the blocks' resting angle the bare rock shows its own joint
//!   blocks (their cover the bare share), on steeper ground its blocks fall, traced down the steepest descent and laid down as talus
//!   where Jaboyedoff et al. 2011's energy line stops them ([`stopped_by`]: 34° ± 1.6°; none past Evans & Hungr 1993's 27.5°).
//!   THE AMOUNT has no law: the talus covers as much ground as the cliff above it exposes (a NAMED INTERIM until the breakdown law).
//! - THE CHANNELS: a cell's channel share keeps only the clasts its flow cannot move (Lamb et al. 2008, [`competence_m`]; past
//!   22° a channel is colluvial, Prancevic et al. 2014).
//!
//! **What moved with the move** (a world change for the rocks, shown in pairs): the bare share is the plane's byte (1/255) where
//! the client read the soil law's float; the cover crosses as a byte, and is read between the cells' centres as its intensity
//! `Λ = −ln(1 − c)` as the client read it (desc29: read as the cover itself it thinned the talus's sharp edges, 24 % fewer clasts).

use std::collections::BTreeMap;

use crate::fine::l1::TileKey;
use crate::fine::read::FineBook;
use crate::gf::Gf;
use crate::plants::field::LawField;
use crate::substance::{Ground, ROCK_MATERIALS};

/// ★ The talus's median b-axis over the cliff's median joint spacing (Verdian et al. 2021: "+42 % on average").
pub const SPACING_TO_B: f64 = 1.42;
/// A clast's a-axis over its b-axis (Verdian et al. 2021: the a-axis ~2.5 × the spacing, the b-axis 1.42 ×) — its plan area
/// `π/4·a·b`.
pub const A_OVER_B: f64 = 2.5 / 1.42;
/// ★ EACH ROCK KIND'S JOINT SPACING, (median mm, geometric SD as log10), Verdian et al. 2021's Table 2: basalt 70 mm, granite
/// 280 mm, sandstone and limestone at the metasediment's 120 mm, shale at the ribbon chert's 21.5 mm (each kind without its own
/// reading MARKED, B327 Q2).
pub const SPACINGS: [(f64, f64); ROCK_MATERIALS] = [
    (70.0, 0.286),
    (280.0, 0.411),
    (120.0, 0.309),
    (120.0, 0.309),
    (21.5, 0.236),
];
/// ★ THE ENERGY LINE where a falling block stops (Jaboyedoff et al. 2011: 34° ± 1.6°) and the shadow line none passes (Evans &
/// Hungr 1993: 27.5°), as tangents (the angles' tangents written once, the fence's: no platform tangent), and the angle's spread
/// carried to its tangent (`1.6° in radians / cos² 34°`).
pub const TAN_ENERGY_LINE: f64 = 0.674_508_516_842_426_7;
pub const TAN_SHADOW: f64 = 0.520_567_050_551_746_2;
pub const SD_TAN_ENERGY_LINE: f64 = 0.040_630_196_545_929_09;
/// ★ LAMB, DIETRICH & VENDITTI 2008: `τ*_c = 0.15·S^0.25`; the clasts' submerged density over the water's (2 650 kg/m³ rock, a
/// NAMED calibration); past 22° (its tangent) a channel is colluvial (Prancevic, Lamb & Fuller 2014).
pub const LAMB_SHIELDS: f64 = 0.15;
pub const LAMB_SLOPE_EXP: f64 = 0.25;
pub const SUBMERGED_DENSITY: f64 = 1.65;
pub const TAN_COLLUVIAL: f64 = 0.404_026_225_835_156_8;
/// ★ LEOPOLD & MADDOCK 1953's depth `d = 0.4·Q^0.4` m at Earth's gravity (the game's own hydraulic geometry), falling as `1/g`.
pub const LM_DEPTH_COEFF: f64 = 0.4;
pub const LM_DEPTH_EXP: f64 = 0.4;
pub const EARTH_G_M_S2: f64 = 9.807;
/// The Julian year, s.
const YEAR_S: f64 = 31_557_600.0;
/// The sources' margin round a tile, 16 m cells (1 024 m: a 470 m cliff's blocks reach 900 m at the shadow line).
pub const MARGIN_CELLS: i64 = 64;
/// A trace's step, cells, and each source cell's traces a side.
const TRACE_STEP_CELLS: f64 = 0.25;
const TRACE_SUB: usize = 2;
/// A trace's longest run, m.
const TRACE_RUN_M: f64 = 3_000.0;

/// ★ THE LEAST CLAST A CHANNEL KEEPS, m (Lamb et al. 2008): at the bed's slope `slope` under a mean discharge `q_m3_s` on a body of
/// gravity `g`; nought past the colluvial slope (all kept) or with no flow.
#[must_use]
pub fn competence_m(q_m3_s: f64, slope: f64, g: f64) -> f64 {
    if q_m3_s <= 0.0 || slope <= 0.0 || slope >= TAN_COLLUVIAL || g <= 0.0 {
        return 0.0;
    }
    let depth = LM_DEPTH_COEFF
        * Gf::from_f64(q_m3_s)
            .powf(Gf::from_f64(LM_DEPTH_EXP))
            .to_f64()
        * EARTH_G_M_S2
        / g;
    depth * slope
        / (SUBMERGED_DENSITY
            * LAMB_SHIELDS
            * Gf::from_f64(slope)
                .powf(Gf::from_f64(LAMB_SLOPE_EXP))
                .to_f64())
}

/// ★ A KIND'S CLASTS: the Weibull `P(b > D) = exp(−(D/λ)^k)` its spacing's median and spread give (`k = π/(√6·σ_ln)`; `λ` from the
/// median).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clasts {
    pub shape: Gf,
    pub scale_m: Gf,
}

impl Clasts {
    /// The clasts of rock kind `kind` (an index under [`ROCK_MATERIALS`]); granite's past them.
    #[must_use]
    pub fn of(kind: usize) -> Clasts {
        let i = if kind < ROCK_MATERIALS {
            kind
        } else {
            ROCK_MATERIALS - 1
        };
        let (spacing_mm, gsd) = SPACINGS[i];
        let median = Gf::from_f64(SPACING_TO_B * spacing_mm / 1000.0);
        let shape = Gf::from_f64(std::f64::consts::PI)
            / (Gf::from_f64(6.0).sqrt()
                * Gf::from_f64(gsd)
                * Gf::from_f64(std::f64::consts::LN_10));
        Clasts {
            shape,
            scale_m: median / Gf::from_f64(std::f64::consts::LN_2).powf(Gf::ONE / shape),
        }
    }

    /// The median b-axis, m.
    #[must_use]
    pub fn median_m(&self) -> Gf {
        self.scale_m * Gf::from_f64(std::f64::consts::LN_2).powf(Gf::ONE / self.shape)
    }

    /// The share of the clasts whose b-axis passes `d` metres (all of them at nought).
    #[must_use]
    pub fn above(&self, d: Gf) -> Gf {
        if d <= Gf::ZERO {
            return Gf::ONE;
        }
        (-(d / self.scale_m).powf(self.shape)).exp()
    }

    /// A clast's b-axis among those past `d`, at the uniform draw `u` in (0, 1).
    #[must_use]
    pub fn sample_above(&self, d: Gf, u: Gf) -> Gf {
        let past = if d <= Gf::ZERO {
            Gf::ZERO
        } else {
            (d / self.scale_m).powf(self.shape)
        };
        self.scale_m * (past - u.ln()).powf(Gf::ONE / self.shape)
    }

    /// The mean plan area of a clast, m² (`π/4·a·b` with `a = A_OVER_B·b`).
    #[must_use]
    pub fn mean_area_m2(&self) -> Gf {
        Gf::from_f64(std::f64::consts::PI / 4.0 * A_OVER_B)
            * self.scale_m
            * self.scale_m
            * gamma(Gf::ONE + Gf::TWO / self.shape)
    }
}

/// Γ(x) for x ≥ ½ (Lanczos, g = 7, nine terms: ~15 digits) under the fence.
fn gamma(x: Gf) -> Gf {
    const G: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let x = x - Gf::ONE;
    let mut a = Gf::from_f64(G[0]);
    let t = x + Gf::from_f64(7.5);
    for (i, g) in G.iter().enumerate().skip(1) {
        a += Gf::from_f64(*g) / (x + Gf::from_i64(i as i64));
    }
    Gf::from_f64(2.0 * std::f64::consts::PI).sqrt() * t.powf(x + Gf::HALF) * (-t).exp() * a
}

/// The standard normal's distribution (Abramowitz & Stegun 7.1.26 for erf: |ε| < 1.5 × 10⁻⁷) under the fence.
fn normal_cdf(z: f64) -> f64 {
    let x = z.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * Gf::from_f64(-x * x).exp().to_f64();
    if z >= 0.0 {
        0.5 * (1.0 + y)
    } else {
        0.5 * (1.0 - y)
    }
}

/// ★ THE SHARE OF FALLEN BLOCKS STOPPED by the point whose energy line from their source stands at `tan β`: `P(tan φ_p ≥ tan β)`
/// over Jaboyedoff's Gaussian, every block past the shadow line.
#[must_use]
pub fn stopped_by(tan_beta: f64) -> f64 {
    if tan_beta <= TAN_SHADOW {
        return 1.0;
    }
    1.0 - normal_cdf((tan_beta - TAN_ENERGY_LINE) / SD_TAN_ENERGY_LINE)
}

/// ★ A FINISHED 16 m TILE'S ROCK FIELD ([`rock_field`]): each cell's clasts' cover (1/255), its rock kind, its channel share
/// (1/255) and the least clast its channel keeps (mm), row by row, `side²`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RockField {
    pub side: u32,
    pub cover: Vec<u8>,
    pub kind: Vec<u8>,
    pub river: Vec<u8>,
    pub dc_mm: Vec<u16>,
}

impl RockField {
    /// Cell `(x, y)`'s cover, kind, channel share and least kept clast (m).
    #[must_use]
    pub fn cell(&self, x: usize, y: usize) -> (Gf, u8, Gf, Gf) {
        let i = y * self.side as usize + x;
        (
            Gf::from_i64(i64::from(self.cover[i])) / Gf::from_i64(255),
            self.kind[i],
            Gf::from_i64(i64::from(self.river[i])) / Gf::from_i64(255),
            Gf::from_i64(i64::from(self.dc_mm[i])) / Gf::from_i64(1_000),
        )
    }
}

/// ★ THE ROCK FIELD OF A FINISHED 16 m TILE (`key` on `book`, the finest level): its cells' bare rock by its plane, their joint
/// blocks where they rest, the talus every bare cell steeper than the energy line within [`MARGIN_CELLS`] sheds into it, and its
/// channels' competence. `None` until the tile and its ring of cells beside it are held.
pub fn rock_field(
    field: &mut LawField<'_>,
    body: &crate::BodyDefinition,
    book: &FineBook,
    key: TileKey,
) -> Option<RockField> {
    let face = key.face;
    let side = book.side() as i64;
    let n = i64::from(book.edge_cells());
    let m = MARGIN_CELLS;
    let w = side + 2 * m;
    let (x0, y0) = (i64::from(key.tx) * side - m, i64::from(key.ty) * side - m);
    let cell = f64::from(1u32 << book.level().rung());
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let dir = |x: f64, y: f64| {
        vd_seed::bend::direction(
            face,
            (x + 0.5) * cell / n0 * 2.0 - 1.0,
            (y + 0.5) * cell / n0 * 2.0 - 1.0,
        )
    };
    // The cells' size at the tile's centre (the bend changes it by a few per cent over a tile).
    let (cx, cy) = (
        (i64::from(key.tx) * side + (side >> 1)) as f64,
        (i64::from(key.ty) * side + (side >> 1)) as f64,
    );
    let (p, q) = (dir(cx, cy), dir(cx + 1.0, cy));
    let cell_m = body.radius_m()
        * ((p[0] - q[0]) * (p[0] - q[0])
            + (p[1] - q[1]) * (p[1] - q[1])
            + (p[2] - q[2]) * (p[2] - q[2]))
            .sqrt();
    // The heights over the window; the tile and its ring must be held.
    let mut z = vec![f64::NAN; (w * w) as usize];
    for y in 0..w {
        for x in 0..w {
            let (gx, gy) = (x0 + x, y0 + y);
            if gx < 0 || gy < 0 || gx >= n || gy >= n {
                continue;
            }
            if let Some(s) = book.sample_at(face, 0, gx, gy) {
                z[(y * w + x) as usize] = f64::from(s) / 4.0;
            }
        }
    }
    for y in m - 1..m + side + 1 {
        for x in m - 1..m + side + 1 {
            if z[(y * w + x) as usize].is_nan() {
                return None;
            }
        }
    }
    // Each window cell's bare rock (its plane's), each tile cell's rock kind and node (its strongest land node's province rock).
    let ctx = field.substance_context();
    let lattice = field.lattice();
    let mut kinds_of: BTreeMap<u32, Option<u8>> = BTreeMap::new();
    let mut bare = vec![0.0f64; (w * w) as usize];
    let mut kind = vec![1u8; (side * side) as usize];
    let mut core_node = vec![u32::MAX; (side * side) as usize];
    for y in 0..w {
        for x in 0..w {
            let i = (y * w + x) as usize;
            if z[i].is_nan() {
                continue;
            }
            let (gx, gy) = (x0 + x, y0 + y);
            bare[i] = field.bare_cell(book, face, (gx, gy)).unwrap_or(0.0);
            let (tx, ty) = (x - m, y - m);
            if !((0..side).contains(&tx) && (0..side).contains(&ty)) {
                continue;
            }
            let c = |g: i64| ((g as f64 + 0.5) * cell) as i32;
            let mut strongest = (Gf::ZERO, 1u8, u32::MAX);
            for (nd, wt) in crate::forest::nodes_around(lattice, face, 0, (c(gx), c(gy))) {
                let k = *kinds_of.entry(nd).or_insert_with(|| {
                    match crate::substance::node(&ctx, nd, None)? {
                        Ground::Land(node) => {
                            let province = crate::substance::bare_rock(node.province);
                            Some(
                                (0..ROCK_MATERIALS)
                                    .max_by_key(|&k| (province[k], std::cmp::Reverse(k)))
                                    .unwrap_or(1) as u8,
                            )
                        }
                        Ground::Water => None,
                    }
                });
                if let Some(k) = k
                    && wt > strongest.0
                {
                    strongest = (wt, k, nd);
                }
            }
            kind[(ty * side + tx) as usize] = strongest.1;
            core_node[(ty * side + tx) as usize] = strongest.2;
        }
    }
    // The heights between the cells' centres.
    let at = |fx: f64, fy: f64| -> f64 {
        let (u, v) = (fx - 0.5, fy - 0.5);
        let (i, j) = (u.floor(), v.floor());
        if i < 0.0 || j < 0.0 || i >= (w - 1) as f64 || j >= (w - 1) as f64 {
            return f64::NAN;
        }
        let (a, b) = (u - i, v - j);
        let (i, j) = (i as i64, j as i64);
        let zz = |x: i64, y: i64| z[(y * w + x) as usize];
        zz(i, j) * (1.0 - a) * (1.0 - b)
            + zz(i + 1, j) * a * (1.0 - b)
            + zz(i, j + 1) * (1.0 - a) * b
            + zz(i + 1, j + 1) * a * b
    };
    let mut lam = vec![0.0f64; (side * side) as usize];
    let area = cell_m * cell_m;
    let core = |x: i64, y: i64| -> Option<usize> {
        let (cx, cy) = (x - m, y - m);
        ((0..side).contains(&cx) && (0..side).contains(&cy)).then(|| (cy * side + cx) as usize)
    };
    let steps = (TRACE_RUN_M / (TRACE_STEP_CELLS * cell_m)) as usize;
    for y in 1..w - 1 {
        for x in 1..w - 1 {
            let i = (y * w + x) as usize;
            if bare[i] <= 0.0 || z[i].is_nan() {
                continue;
            }
            let sx = (z[i + 1] - z[i - 1]) / (2.0 * cell_m);
            let sy = (z[i + w as usize] - z[i - w as usize]) / (2.0 * cell_m);
            let s = (sx * sx + sy * sy).sqrt();
            if s.is_nan() {
                continue;
            }
            if s < TAN_ENERGY_LINE {
                // Gentle bare rock: its own joint blocks rest on it.
                if let Some(k) = core(x, y) {
                    lam[k] += -Gf::from_f64(1.0 - 0.999 * bare[i]).ln().to_f64();
                }
                continue;
            }
            // Steep bare rock: its exposed area traced down as falling blocks.
            let shed = area * bare[i] * (1.0 + s * s).sqrt() / (TRACE_SUB * TRACE_SUB) as f64;
            for b in 0..TRACE_SUB {
                for a in 0..TRACE_SUB {
                    let mut p = (
                        x as f64 + (a as f64 + 0.5) / TRACE_SUB as f64,
                        y as f64 + (b as f64 + 0.5) / TRACE_SUB as f64,
                    );
                    let z0 = at(p.0, p.1);
                    if z0.is_nan() {
                        continue;
                    }
                    let (mut run, mut done) = (0.0, 0.0);
                    for _ in 0..steps {
                        let h = 0.25;
                        let gx = (at(p.0 + h, p.1) - at(p.0 - h, p.1)) / (2.0 * h);
                        let gy = (at(p.0, p.1 + h) - at(p.0, p.1 - h)) / (2.0 * h);
                        let g = (gx * gx + gy * gy).sqrt();
                        if g.is_nan() {
                            break;
                        }
                        if g < 1.0e-4 {
                            if let Some(k) = core(p.0.floor() as i64, p.1.floor() as i64) {
                                lam[k] += (1.0 - done) * shed / area;
                            }
                            break;
                        }
                        p = (
                            p.0 - gx / g * TRACE_STEP_CELLS,
                            p.1 - gy / g * TRACE_STEP_CELLS,
                        );
                        run += TRACE_STEP_CELLS * cell_m;
                        let zp = at(p.0, p.1);
                        if zp.is_nan() {
                            break;
                        }
                        let f = stopped_by((z0 - zp) / run);
                        if f > done {
                            if let Some(k) = core(p.0.floor() as i64, p.1.floor() as i64) {
                                lam[k] += (f - done) * shed / area;
                            }
                            done = f;
                        }
                        if done >= 0.999 {
                            break;
                        }
                    }
                }
            }
        }
    }
    // ★ THE CHANNELS' COMPETENCE (B329): each channel cell's mean discharge (its run-on times its node's runoff), the least clast
    // its flow leaves.
    let g = f64::from(body.facts().gravity_mm_s2) / 1000.0;
    let mut runoffs: BTreeMap<u32, Option<f64>> = BTreeMap::new();
    let (mut river, mut dc_mm) = (vec![0u8; lam.len()], vec![0u16; lam.len()]);
    for ty in 0..side {
        for tx in 0..side {
            let k = (ty * side + tx) as usize;
            let (x, y) = (tx + m, ty + m);
            let Some((share, upslope)) = field.river_cell(book, face, (x0 + x, y0 + y)) else {
                continue;
            };
            if share <= 0.0 || core_node[k] == u32::MAX {
                continue;
            }
            river[k] = (share * 255.0).round() as u8;
            let nd = core_node[k];
            let Some(runoff) = *runoffs
                .entry(nd)
                .or_insert_with(|| field.node_runoff_mm(nd))
            else {
                continue;
            };
            let i = (y * w + x) as usize;
            let sx = (z[i + 1] - z[i - 1]) / (2.0 * cell_m);
            let sy = (z[i + w as usize] - z[i - w as usize]) / (2.0 * cell_m);
            let q = runoff / 1000.0 * upslope * cell_m * cell_m / YEAR_S;
            let d = competence_m(q, (sx * sx + sy * sy).sqrt(), g);
            dc_mm[k] = (d * 1000.0).round().clamp(0.0, f64::from(u16::MAX)) as u16;
        }
    }
    let cover = lam
        .iter()
        .map(|&l| {
            ((1.0 - Gf::from_f64(-l).exp().to_f64()) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8
        })
        .collect();
    Some(RockField {
        side: side as u32,
        cover,
        kind,
        river,
        dc_mm,
    })
}

/// ★ THE TILES' ROCK FIELDS AS ONE GROUND (the clasts' reader): a tile's field by its key, the fields' level's cell in rung-0
/// cells ([`RockFields::at`] reads between them).
pub struct RockFields<'a> {
    /// The finest level's tile side (cells) and its cell in rung-0 cells.
    pub side: i64,
    pub cell0: i64,
    pub face: vd_seed::bend::Face,
    /// The field of a tile `(tx, ty)` on `face`, where held.
    pub get: &'a dyn Fn(i32, i32) -> Option<&'a RockField>,
}

impl RockFields<'_> {
    /// ★ THE FIELD AT RUNG-0 CELL `(i, j)`: its cover read between the 16 m cells' centres as their intensity `Λ = −ln(1 − c)`
    /// (each cover under 0.999, the law's own cap for a resting cover), its kind, channel share and least kept clast at the nearest
    /// cell. `None` where a cell it reads is not held.
    #[must_use]
    pub fn at(&self, (i, j): (i64, i64)) -> Option<(Gf, u8, Gf, Gf)> {
        let c = self.cell0 as f64;
        let (u, v) = ((i as f64 + 0.5) / c - 0.5, (j as f64 + 0.5) / c - 0.5);
        let (fi, fj) = (u.floor(), v.floor());
        let (a, b) = (u - fi, v - fj);
        let (fi, fj) = (fi as i64, fj as i64);
        let cell = |x: i64, y: i64| -> Option<(Gf, u8, Gf, Gf)> {
            let (tx, ty) = (x.div_euclid(self.side), y.div_euclid(self.side));
            let f = (self.get)(tx as i32, ty as i32)?;
            Some(f.cell(
                x.rem_euclid(self.side) as usize,
                y.rem_euclid(self.side) as usize,
            ))
        };
        let (c00, c10, c01, c11) = (
            cell(fi, fj)?,
            cell(fi + 1, fj)?,
            cell(fi, fj + 1)?,
            cell(fi + 1, fj + 1)?,
        );
        let (ga, gb) = (Gf::from_f64(a), Gf::from_f64(b));
        let lam = |c: Gf| {
            let c = if c > Gf::from_f64(0.999) {
                Gf::from_f64(0.999)
            } else {
                c
            };
            -(Gf::ONE - c).ln()
        };
        let l = lam(c00.0) * (Gf::ONE - ga) * (Gf::ONE - gb)
            + lam(c10.0) * ga * (Gf::ONE - gb)
            + lam(c01.0) * (Gf::ONE - ga) * gb
            + lam(c11.0) * ga * gb;
        let cover = Gf::ONE - (-l).exp();
        let near = [[c00, c10], [c01, c11]][usize::from(b >= 0.5)][usize::from(a >= 0.5)];
        Some((cover, near.1, near.2, near.3))
    }
}

/// ★ ONE CLAST OF A RUNG-0 CELL ([`cell_clasts`]): its place in the cell (`0..1` along the face's two axes), its b-axis (m),
/// its kind, whether it lies in the cell's channel, and four draws the reader spends as it needs (its turn about the ground's
/// normal as a share of a whole turn, its rank for a distance's keep, its pick among meshes, its dither).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clast {
    pub at: (Gf, Gf),
    pub size_m: Gf,
    pub kind: u8,
    pub channel: bool,
    pub turn: Gf,
    pub rank: Gf,
    pub pick: Gf,
    pub dither: Gf,
}

/// A cell's hash of four words (splitmix's finaliser over a running word).
fn mix(words: [u64; 4]) -> u64 {
    let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ 0x524F_434Bu64;
    for w in words {
        h ^= w
            .wrapping_add(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(h << 6)
            .wrapping_add(h >> 2);
        h = (h ^ (h >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = (h ^ (h >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= h >> 31;
    }
    h
}

/// A hash's uniform draw in (0, 1).
fn unit(h: u64) -> Gf {
    Gf::from_f64(((h >> 11) as f64 + 0.5) / (1u64 << 53) as f64)
}

/// A Poisson count of mean `mean` at the uniform draw `u` (the distribution summed until it passes `u`).
fn poisson(mean: Gf, u: Gf) -> u32 {
    let (mut k, mut p) = (0u32, (-mean).exp());
    let mut c = p;
    while u > c && k < 10_000 {
        k += 1;
        p = p * mean / Gf::from_i64(i64::from(k));
        c += p;
    }
    k
}

/// ★ A RUNG-0 CELL'S CLASTS: the cell `(i, j)` of `face`, `area_m2` its area, its field `(cover, kind, river, dc)` read at it
/// ([`RockFields::at`]), and the least b-axis drawn `floor_m` (the reader's: a mesh library's least, physics' least) — the clasts
/// on its cover past that size, on its hillslope share past `floor_m` and in its channel share past the larger of `floor_m` and the
/// channel's competence. **The surface shows its top layer**: a cover `c` shows the clasts whose plan areas fill it, `c/E[A]` a
/// square metre (a talus a hundred clasts thick shows one layer of them).
#[must_use]
pub fn cell_clasts(
    (face, i, j): (u8, i64, i64),
    area_m2: Gf,
    (cover, kind, river, dc): (Gf, u8, Gf, Gf),
    floor_m: Gf,
) -> Vec<Clast> {
    if cover <= Gf::ZERO {
        return Vec::new();
    }
    let clasts = Clasts::of(usize::from(kind));
    let count = area_m2 * cover / clasts.mean_area_m2();
    let in_channel = if dc > floor_m { dc } else { floor_m };
    let words = [u64::from(face), i as u32 as u64, j as u32 as u64];
    let n_hill = poisson(
        count * (Gf::ONE - river) * clasts.above(floor_m),
        unit(mix([words[0], words[1], words[2], 0])),
    );
    let n_channel = poisson(
        count * river * clasts.above(in_channel),
        unit(mix([words[0], words[1], words[2], 1 << 40])),
    );
    (1..=n_hill + n_channel)
        .map(|k| {
            let rr = |s: u64| unit(mix([words[0], words[1], words[2], u64::from(k) * 8 + s]));
            let channel = k > n_hill;
            Clast {
                at: (rr(1), rr(2)),
                size_m: clasts.sample_above(if channel { in_channel } else { floor_m }, rr(3)),
                kind,
                channel,
                turn: rr(6),
                rank: rr(5),
                pick: rr(4),
                dither: rr(7),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdians_clasts_keep_their_median_and_spread() {
        let g = Clasts::of(1);
        assert!((g.median_m().to_f64() - 0.3976).abs() < 1e-9);
        assert!((g.above(g.median_m()).to_f64() - 0.5).abs() < 1e-12);
        assert_eq!(g.above(Gf::ZERO), Gf::ONE);
        assert!(g.sample_above(Gf::from_f64(0.2), Gf::HALF) > Gf::from_f64(0.2));
        let e = Gf::from_f64(-1.0).exp();
        assert!((g.sample_above(Gf::ZERO, e) - g.scale_m).abs() < Gf::from_f64(1e-12));
        let two = Clasts {
            shape: Gf::TWO,
            scale_m: Gf::ONE,
        };
        assert!(
            (two.mean_area_m2().to_f64() - std::f64::consts::PI / 4.0 * A_OVER_B).abs() < 1e-12
        );
        assert!((gamma(Gf::from_f64(5.0)).to_f64() - 24.0).abs() < 1e-9);
        assert_eq!(Clasts::of(99), Clasts::of(ROCK_MATERIALS - 1));
    }

    #[test]
    fn the_energy_line_stops_the_blocks() {
        assert!((stopped_by(TAN_ENERGY_LINE) - 0.5).abs() < 1e-6);
        assert_eq!(stopped_by(0.50), 1.0);
        assert!(stopped_by(1.0) < 1.0e-6);
        assert!(stopped_by(0.6) > 0.9 && stopped_by(0.6) < 1.0);
        assert!((normal_cdf(1.96) - 0.975).abs() < 1e-4 && normal_cdf(-1.96) < 0.026);
    }

    #[test]
    fn a_channel_keeps_what_its_flow_cannot_move() {
        let d = competence_m(10.0, 0.05, EARTH_G_M_S2);
        let depth = 0.4 * Gf::from_f64(10.0).powf(Gf::from_f64(0.4)).to_f64();
        let want =
            depth * 0.05 / (1.65 * 0.15 * Gf::from_f64(0.05).powf(Gf::from_f64(0.25)).to_f64());
        assert!((d - want).abs() < 1e-12, "{d} {want}");
        assert!(competence_m(100.0, 0.05, EARTH_G_M_S2) > d);
        assert_eq!(competence_m(10.0, 0.5, EARTH_G_M_S2), 0.0);
        assert_eq!(competence_m(0.0, 0.05, EARTH_G_M_S2), 0.0);
        assert!(competence_m(10.0, 0.05, 1.62) > d);
    }

    #[test]
    fn a_cells_clasts_are_its_own_and_follow_its_cover() {
        // The same cell and field give the same clasts; a bare cell none; a fuller cover more; the channel's clasts past its
        // competence, the hillslope's past the floor.
        let field = (Gf::from_f64(0.6), 1u8, Gf::from_f64(0.3), Gf::from_f64(0.5));
        let a = cell_clasts(
            (3, 1_000, 2_000),
            Gf::from_f64(1.0),
            field,
            Gf::from_f64(0.1),
        );
        assert_eq!(
            a,
            cell_clasts(
                (3, 1_000, 2_000),
                Gf::from_f64(1.0),
                field,
                Gf::from_f64(0.1)
            )
        );
        assert!(
            cell_clasts(
                (3, 1_000, 2_000),
                Gf::ONE,
                (Gf::ZERO, 1, Gf::ZERO, Gf::ZERO),
                Gf::from_f64(0.1)
            )
            .is_empty()
        );
        let count = |c: f64| -> usize {
            (0..200)
                .map(|i| {
                    cell_clasts(
                        (3, i, 7),
                        Gf::ONE,
                        (Gf::from_f64(c), 4, Gf::ZERO, Gf::ZERO),
                        Gf::from_f64(0.02),
                    )
                    .len()
                })
                .sum()
        };
        assert!(count(0.8) > count(0.2), "{} {}", count(0.8), count(0.2));
        let many: Vec<Clast> = (0..400)
            .flat_map(|i| cell_clasts((3, i, 9), Gf::from_f64(4.0), field, Gf::from_f64(0.1)))
            .collect();
        assert!(many.iter().any(|c| c.channel) && many.iter().any(|c| !c.channel));
        for c in &many {
            assert!(
                c.size_m
                    > if c.channel {
                        field.3
                    } else {
                        Gf::from_f64(0.1)
                    }
            );
            assert!(c.at.0 > Gf::ZERO && c.at.0 < Gf::ONE && c.rank < Gf::ONE);
        }
    }

    #[test]
    fn the_fields_are_read_between_their_cells() {
        // A 2 × 2 tile of covers 0, 255 / 0, 255: between the two columns' centres the intensity's share; the kind at the nearest.
        let f = RockField {
            side: 2,
            cover: vec![0, 255, 0, 255],
            kind: vec![1, 4, 1, 4],
            river: vec![0; 4],
            dc_mm: vec![0, 0, 0, 1_500],
        };
        let get = |tx: i32, ty: i32| (tx == 0 && ty == 0).then_some(&f);
        let fields = RockFields {
            side: 2,
            cell0: 16,
            face: vd_seed::bend::Face::from_index(3).expect("a face"),
            get: &get,
        };
        // (Read as the intensity: `a` of the way from cover 0 to cover 1 (capped 0.999) reads `1 − 0.001^a`.)
        let (c, k, _, _) = fields.at((15, 8)).expect("held");
        let a: f64 = 15.5 / 16.0 - 0.5;
        let want = 1.0 - Gf::from_f64(0.001).powf(Gf::from_f64(a)).to_f64();
        assert!((c.to_f64() - want).abs() < 1e-12, "{c:?} {want}");
        assert_eq!(k, 1);
        let (_, k, _, d) = fields.at((22, 22)).expect("held");
        assert_eq!((k, d), (4, Gf::from_f64(1.5)));
        assert_eq!(fields.at((40, 8)), None, "past the held tile");
    }
}
