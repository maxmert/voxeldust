//! ★ THE LOOSE ROCKS WHERE ROCK IS — THE BENCH (ruling B327; `docs/investigation/2026-11-30/rocks_by_law_design.md`, its sources
//! `rock_sources.md`). The owner: *"Bench both side by side"* — this is the first of the two forms: rocks only where the ground's
//! own laws already put rock, from the fields the client holds; the second (a supply–breakdown balance) waits for its law.
//!
//! - **SIZE** (Verdian et al. 2021, ESurf 9:1073; 15 cliff–talus pairs in California): a rock's clasts are Weibull-distributed
//!   at its joint spacing, the median b-axis [`SPACING_TO_B`] × the median spacing, the spread (geometric SD) the spacing's.
//!   Each game kind takes its measured lithology's spacing, or the NEAREST measured kind's where none was measured ([`SPACINGS`],
//!   B327 Q2: a NAMED California calibration). The paper does not state the base of its geometric SD: READ AS log10 (a base-e
//!   reading gives a ±40 % band, narrower than any talus measured) — a marked reading.
//! - **WHERE**: each 16 m cell's bare rock by the soil law (`crate::ecotone::Field::bare_cell`, the ground's own placement);
//!   on ground gentler than the blocks' resting angle the bare rock shows its own joint blocks (their cover the bare share), on
//!   steeper ground its blocks fall: each such cell's exposed area is traced down the steepest descent and laid down as TALUS
//!   where Jaboyedoff et al. 2011's energy line stops it ([`stopped_by`]: Gaussian in `tan φ_p` at 34° ± 1.6°; none past Evans &
//!   Hungr 1993's 27.5° shadow line). THE AMOUNT has no law (B327): the talus covers as much ground as the cliff above it exposes
//!   — one layer of its own blocks, a NAMED INTERIM until the breakdown law.
//! - **THE SURFACE**: a cover `c = 1 − e^(−Λ)` shows the clasts that fill it, `c/E[A]` a square metre (one closed layer
//!   where a deposit is deep: its buried clasts are not seen) — `try_rocks`.
//! - ★ **THE CHANNELS** (B329): a cell's channel share (its river's ground) keeps only the clasts its flow cannot move (Lamb et al. 2008: `D > τ_b/((ρ_s −
//!   ρ)·g·τ*_c)`, `τ*_c = 0.15·S^0.25`; the bed's shear `ρ·g·h·S` at Leopold & Maddock 1953's depth `0.4·Q^0.4` m — the game's own
//!   hydraulic geometry, `vd_terrain::river` — at the cell's mean discharge, its run-on times its node's runoff); past 22° a
//!   channel is colluvial (Prancevic et al. 2014) and keeps them all. Its clasts are the talus that reaches it.
//! - **NOT YET**: the outcrop rule's per-point rock (each cell takes its nearest node's strongest rock), the soil mantle's
//!   clasts.

use std::collections::BTreeMap;
use std::f64::consts::{LN_2, LN_10, PI};
use std::sync::{Arc, Mutex, OnceLock};

use vd_seed::bend::Face;
use vd_terrain::BodyDefinition;
use vd_terrain::substance::{Context, Ground, ROCK_MATERIALS, SHARE_ONE};

use crate::ecotone::Field;

/// ★ The talus's median b-axis over the cliff's median joint spacing (Verdian et al. 2021: "+42 % on average").
pub const SPACING_TO_B: f64 = 1.42;
/// A clast's a-axis over its b-axis (Verdian et al. 2021: the a-axis ~2.5 × the spacing, the b-axis 1.42 ×) — its plan area
/// `π/4·a·b`.
pub const A_OVER_B: f64 = 2.5 / 1.42;

/// ★ EACH ROCK KIND'S JOINT SPACING, (median mm, geometric SD as log10), from Verdian et al. 2021's Table 2 (the medians over a
/// lithology's sites): basalt (EP-26, EP-28, GP-1: 70 mm, 0.286), granite (the granodiorites CB-1–3, MT-38–39: 280 mm, 0.411),
/// sandstone and limestone at the NEAREST measured kind, the metasediment CB-5 (120 mm, 0.309), shale at the thin-bedded ribbon
/// chert TP-3–4 (21.5 mm, 0.236) — each kind without its own reading MARKED (B327 Q2).
pub const SPACINGS: [(f64, f64); ROCK_MATERIALS] = [
    (70.0, 0.286),
    (280.0, 0.411),
    (120.0, 0.309),
    (120.0, 0.309),
    (21.5, 0.236),
];

/// ★ THE ENERGY LINE where a falling block stops (Jaboyedoff et al. 2011: Gaussian in `tan φ_p`, 34° ± 1.6° from compiled
/// rockfalls) and the shadow line none passes (Evans & Hungr 1993, the Canadian Rockies: 27.5°). The blocks on bare rock rest
/// where the ground is gentler than the energy line's mean.
pub const ENERGY_LINE_DEG: f64 = 34.0;
pub const ENERGY_LINE_SD_DEG: f64 = 1.6;
pub const SHADOW_DEG: f64 = 27.5;

/// ★ LAMB, DIETRICH & VENDITTI 2008 (JGR 113): the critical Shields stress rises with the bed's slope, `τ*_c = 0.15·S^0.25`
/// (flume and field compilation), and a clast stays where the bed's shear cannot move it.
pub const LAMB_SHIELDS: f64 = 0.15;
pub const LAMB_SLOPE_EXP: f64 = 0.25;
/// The clasts' submerged density over the water's, `ρ_s/ρ − 1` (quartz-feldspar rock, 2 650 kg/m³: a NAMED calibration).
pub const SUBMERGED_DENSITY: f64 = 1.65;
/// ★ PAST 22° A CHANNEL BED FAILS AS A DEBRIS FLOW before its grains move (Prancevic, Lamb & Fuller 2014): colluvial, every clast
/// kept.
pub const COLLUVIAL_DEG: f64 = 22.0;
/// ★ LEOPOLD & MADDOCK 1953's depth `d = 0.4·Q^0.4` m at Earth's gravity (the game's own hydraulic geometry, `vd_terrain::river`),
/// the depth falling as `1/g` on another body.
pub const LM_DEPTH_COEFF: f64 = 0.4;
pub const LM_DEPTH_EXP: f64 = 0.4;
pub const EARTH_G_M_S2: f64 = 9.807;
/// The Julian year, s (the climate's rain law's).
const YEAR_S: f64 = 31_557_600.0;

/// ★ THE LEAST CLAST A CHANNEL KEEPS, m (Lamb et al. 2008): at the bed's slope `slope` (rise over run) under a mean discharge
/// `q_m3_s` on a body of gravity `g`; nought past the colluvial slope (all kept) or with no flow.
#[must_use]
pub fn competence_m(q_m3_s: f64, slope: f64, g: f64) -> f64 {
    if q_m3_s <= 0.0 || slope <= 0.0 || slope >= COLLUVIAL_DEG.to_radians().tan() || g <= 0.0 {
        return 0.0;
    }
    let depth = LM_DEPTH_COEFF * q_m3_s.powf(LM_DEPTH_EXP) * EARTH_G_M_S2 / g;
    depth * slope / (SUBMERGED_DENSITY * LAMB_SHIELDS * slope.powf(LAMB_SLOPE_EXP))
}

/// ★ A KIND's CLASTS: the Weibull `P(b > D) = exp(−(D/λ)^k)` its spacing's median and spread give (`k = π/(√6·σ_ln)`, the
/// spread of `ln D` for a Weibull; `λ` from the median).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clasts {
    pub shape: f64,
    pub scale_m: f64,
}

impl Clasts {
    /// The clasts of rock kind `kind` (an index under [`ROCK_MATERIALS`]); granite's past them.
    #[must_use]
    pub fn of(kind: usize) -> Clasts {
        let (spacing_mm, gsd) = SPACINGS[kind.min(ROCK_MATERIALS - 1)];
        let median = SPACING_TO_B * spacing_mm / 1000.0;
        let shape = PI / (6.0f64.sqrt() * gsd * LN_10);
        Clasts {
            shape,
            scale_m: median / LN_2.powf(1.0 / shape),
        }
    }

    /// The median b-axis, metres.
    #[must_use]
    pub fn median_m(&self) -> f64 {
        self.scale_m * LN_2.powf(1.0 / self.shape)
    }

    /// The share of the clasts whose b-axis passes `d` metres.
    #[must_use]
    pub fn above(&self, d: f64) -> f64 {
        (-(d / self.scale_m).powf(self.shape)).exp()
    }

    /// A clast's b-axis among those past `d`, at the uniform draw `u` in (0, 1].
    #[must_use]
    pub fn sample_above(&self, d: f64, u: f64) -> f64 {
        self.scale_m
            * ((d / self.scale_m).powf(self.shape) - u.max(1.0e-300).ln()).powf(1.0 / self.shape)
    }

    /// The mean plan area of a clast, m² (`π/4·a·b` with `a = A_OVER_B·b`).
    #[must_use]
    pub fn mean_area_m2(&self) -> f64 {
        PI / 4.0 * A_OVER_B * self.scale_m * self.scale_m * gamma(1.0 + 2.0 / self.shape)
    }
}

/// Γ(x) for x > 0 (Lanczos, g = 7, nine terms: ~15 digits).
fn gamma(x: f64) -> f64 {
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
    if x < 0.5 {
        return PI / ((PI * x).sin() * gamma(1.0 - x));
    }
    let x = x - 1.0;
    let mut a = G[0];
    let t = x + 7.5;
    for (i, g) in G.iter().enumerate().skip(1) {
        a += g / (x + i as f64);
    }
    (2.0 * PI).sqrt() * t.powf(x + 0.5) * (-t).exp() * a
}

/// The standard normal's distribution (Abramowitz & Stegun 7.1.26 for erf: |ε| < 1.5 × 10⁻⁷).
fn normal_cdf(z: f64) -> f64 {
    let x = z.abs() / 2.0f64.sqrt();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    if z >= 0.0 {
        0.5 * (1.0 + y)
    } else {
        0.5 * (1.0 - y)
    }
}

/// ★ THE SHARE OF FALLEN BLOCKS STOPPED by the point whose energy line from their source stands at `tan β` (rise over run):
/// `P(tan φ_p ≥ tan β)` over Jaboyedoff's Gaussian ([`ENERGY_LINE_DEG`] ± [`ENERGY_LINE_SD_DEG`], the angle's spread carried to
/// its tangent), every block past the shadow line ([`SHADOW_DEG`]).
#[must_use]
pub fn stopped_by(tan_beta: f64) -> f64 {
    if tan_beta <= SHADOW_DEG.to_radians().tan() {
        return 1.0;
    }
    let mean = ENERGY_LINE_DEG.to_radians();
    let sd = ENERGY_LINE_SD_DEG.to_radians() / mean.cos().powi(2);
    1.0 - normal_cdf((tan_beta - mean.tan()) / sd)
}

/// A region's side in the finest level's cells (16 m: 1 024 m).
pub const REGION_CELLS: i64 = 64;
/// The sources' margin round a region, cells (1 024 m: a 470 m cliff's blocks reach 900 m at the shadow line).
pub const MARGIN_CELLS: i64 = 64;
/// A trace's step, cells.
const TRACE_STEP_CELLS: f64 = 0.25;
/// Each source cell's traces a side.
const TRACE_SUB: usize = 2;

/// ★ A REGION's ROCKS: over its `REGION_CELLS²` cells, the clasts' cover as a Boolean intensity `Λ` (the cover `1 − e^(−Λ)`:
/// the joint blocks on gentle bare rock and the talus laid down), the cell's rock kind, and its heights (metres over the sea,
/// with a one-cell ring) and its cells' size (metres).
#[derive(Clone, Debug)]
pub struct Region {
    pub lam: Vec<f32>,
    pub kind: Vec<u8>,
    /// ★ Each cell's channel share (its river's ground, the soil law's split) and the least clast its channel keeps, m (B329).
    pub river: Vec<f32>,
    pub dc: Vec<f32>,
    pub z_m: Vec<f32>,
    pub cell_m: f64,
    /// The talus's share of the region's intensity (a bench's reading).
    pub talus: f64,
}

impl Region {
    /// The intensity, the kind and the ground's slope (metres a metre along the face's x and y) at `(fx, fy)` in the region's
    /// cells (a cell's centre at `i + ½`), between the cells' centres.
    #[must_use]
    pub fn at(&self, fx: f64, fy: f64) -> (f64, u8, (f64, f64), (f64, f64)) {
        let r = REGION_CELLS as usize;
        let (u, v) = (fx - 0.5, fy - 0.5);
        let (i, j) = (
            u.floor().clamp(0.0, (r - 2) as f64) as usize,
            v.floor().clamp(0.0, (r - 2) as f64) as usize,
        );
        let (a, b) = (
            (u - i as f64).clamp(0.0, 1.0),
            (v - j as f64).clamp(0.0, 1.0),
        );
        let l = |x: usize, y: usize| f64::from(self.lam[y * r + x]);
        let lam = l(i, j) * (1.0 - a) * (1.0 - b)
            + l(i + 1, j) * a * (1.0 - b)
            + l(i, j + 1) * (1.0 - a) * b
            + l(i + 1, j + 1) * a * b;
        let near = |t: f64| (t.round() as usize).min(r - 1);
        let kind = self.kind[near(v) * r + near(u)];
        // The slope off the ringed heights (index + 1), central over the nearest cell.
        let w = r + 2;
        let z = |x: usize, y: usize| f64::from(self.z_m[y * w + x]);
        let (ci, cj) = (near(u) + 1, near(v) + 1);
        let sx = (z(ci + 1, cj) - z(ci - 1, cj)) / (2.0 * self.cell_m);
        let sy = (z(ci, cj + 1) - z(ci, cj - 1)) / (2.0 * self.cell_m);
        (
            lam,
            kind,
            (sx, sy),
            (
                f64::from(self.river[near(v) * r + near(u)]),
                f64::from(self.dc[near(v) * r + near(u)]),
            ),
        )
    }
}

/// A region's key: its realm, face and place in regions.
type RegionKey = (u64, u8, i64, i64);
/// The regions made.
type Regions = BTreeMap<RegionKey, Arc<Region>>;

/// The regions made (by realm, face and region), bounded.
fn store() -> std::sync::MutexGuard<'static, Regions> {
    static S: OnceLock<Mutex<Regions>> = OnceLock::new();
    S.get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// ★ REGION `(rx, ry)` of `face` (in [`REGION_CELLS`]) on the finest held level, kept by `realm`: its cells' bare rock by the
/// soil law, their joint blocks where they rest, and the talus every bare cell steeper than the energy line within
/// [`MARGIN_CELLS`] sheds into it. `None` until every core cell and its ring are held.
pub fn region(
    field: &mut Field<'_>,
    ctx: &Context<'_>,
    body: &BodyDefinition,
    realm: u64,
    face: Face,
    (rx, ry): (i64, i64),
) -> Option<Arc<Region>> {
    let key = (realm, face.index(), rx, ry);
    if let Some(r) = store().get(&key) {
        return Some(Arc::clone(r));
    }
    let made = Arc::new(make_region(field, ctx, body, face, (rx, ry))?);
    let mut s = store();
    if s.len() > 256 {
        s.clear();
    }
    s.insert(key, Arc::clone(&made));
    Some(made)
}

fn make_region(
    field: &mut Field<'_>,
    ctx: &Context<'_>,
    body: &BodyDefinition,
    face: Face,
    (rx, ry): (i64, i64),
) -> Option<Region> {
    let (n, cell) = {
        let book = field.book()?;
        (i64::from(book.edge_cells()), 1u32 << book.level().rung())
    };
    let (r, m) = (REGION_CELLS, MARGIN_CELLS);
    let (x0, y0) = (rx * r - m, ry * r - m);
    let w = r + 2 * m;
    let n0 = f64::from(body.ladder().cells_per_edge(0));
    let dir = |x: f64, y: f64| {
        let cu = (x + 0.5) * f64::from(cell);
        let cv = (y + 0.5) * f64::from(cell);
        vd_seed::bend::direction(face, cu / n0 * 2.0 - 1.0, cv / n0 * 2.0 - 1.0)
    };
    // The cells' size at the region's centre (the face's bend changes it by a few per cent over a kilometre).
    let (cx, cy) = ((rx * r + r / 2) as f64, (ry * r + r / 2) as f64);
    let (p, q) = (dir(cx, cy), dir(cx + 1.0, cy));
    let cell_m = body.radius_m()
        * ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) + (p[2] - q[2]).powi(2)).sqrt();
    // The heights over the window; the core and its ring must be held.
    let mut z = vec![f64::NAN; (w * w) as usize];
    {
        let book = field.book()?;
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
    }
    for y in m - 1..m + r + 1 {
        for x in m - 1..m + r + 1 {
            if z[(y * w + x) as usize].is_nan() {
                return None;
            }
        }
    }
    // Each cell's nodes (their blend's weights), then its bare rock and its nodes' strongest rock.
    let mut arounds: Vec<[(u32, f64); 4]> = Vec::with_capacity((w * w) as usize);
    {
        let lattice = field.lattice();
        for y in 0..w {
            for x in 0..w {
                let (gx, gy) = (x0 + x, y0 + y);
                let c = |g: i64| ((g as f64 + 0.5) * f64::from(cell)) as i32;
                arounds.push(
                    vd_terrain::forest::nodes_around(lattice, face, 0, (c(gx), c(gy)))
                        .map(|(nd, wt)| (nd, wt.to_f64())),
                );
            }
        }
    }
    let mut nodes: BTreeMap<u32, Option<(f64, u8)>> = BTreeMap::new();
    let mut node_of = |n: u32| -> Option<(f64, u8)> {
        *nodes
            .entry(n)
            .or_insert_with(|| match vd_terrain::substance::node(ctx, n, None)? {
                Ground::Land(node) => {
                    let rock = &node.shares[..ROCK_MATERIALS];
                    let e: f64 =
                        rock.iter().map(|&v| f64::from(v)).sum::<f64>() / f64::from(SHARE_ONE);
                    // ★ The kind is the province's bare rock (`substance::bare_rock`, the node law both hosts read) — a node with
                    // no exposure still has the soil law's own bare cells, and they are its province's rock, never a default.
                    let province = vd_terrain::substance::bare_rock(node.province);
                    let kind = (0..ROCK_MATERIALS)
                        .max_by_key(|&k| (province[k], std::cmp::Reverse(k)))
                        .unwrap_or(1) as u8;
                    Some((e, kind))
                }
                Ground::Water => None,
            })
    };
    let mut bare = vec![0.0f64; (w * w) as usize];
    let mut kind = vec![1u8; (r * r) as usize];
    let mut core_node = vec![u32::MAX; (r * r) as usize];
    for y in 0..w {
        for x in 0..w {
            let i = (y * w + x) as usize;
            if z[i].is_nan() {
                continue;
            }
            let (gx, gy) = (x0 + x, y0 + y);
            let mut held: Vec<(f64, u32, f64)> = Vec::with_capacity(4);
            let mut strongest = (0.0, 1u8, u32::MAX);
            for (nd, wt) in arounds[i] {
                if let Some((e, k)) = node_of(nd) {
                    held.push((wt, nd, e));
                    if wt > strongest.0 {
                        strongest = (wt, k, nd);
                    }
                }
            }
            bare[i] = field.bare_cell(face, (gx, gy), &held).unwrap_or(0.0);
            let (cxr, cyr) = (x - m, y - m);
            if (0..r).contains(&cxr) && (0..r).contains(&cyr) {
                kind[(cyr * r + cxr) as usize] = strongest.1;
                core_node[(cyr * r + cxr) as usize] = strongest.2;
            }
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
    let rest = ENERGY_LINE_DEG.to_radians().tan();
    let mut lam = vec![0.0f64; (r * r) as usize];
    let mut talus = 0.0;
    let area = cell_m * cell_m;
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
            let (cxr, cyr) = (x - m, y - m);
            let core = (0..r).contains(&cxr) && (0..r).contains(&cyr);
            if s < rest {
                // Gentle bare rock: its own joint blocks rest on it.
                if core {
                    lam[(cyr * r + cxr) as usize] += -(1.0 - 0.999 * bare[i]).ln();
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
                    for _ in 0..(3_000.0 / (TRACE_STEP_CELLS * cell_m)) as usize {
                        let h = 0.25;
                        let gx = (at(p.0 + h, p.1) - at(p.0 - h, p.1)) / (2.0 * h);
                        let gy = (at(p.0, p.1 + h) - at(p.0, p.1 - h)) / (2.0 * h);
                        let g = (gx * gx + gy * gy).sqrt();
                        if g.is_nan() {
                            done = 1.0;
                            break;
                        }
                        let (cxr, cyr) = (p.0.floor() as i64 - m, p.1.floor() as i64 - m);
                        let here = ((0..r).contains(&cxr) && (0..r).contains(&cyr))
                            .then(|| (cyr * r + cxr) as usize);
                        if g < 1.0e-4 {
                            if let Some(k) = here {
                                lam[k] += (1.0 - done) * shed / area;
                                talus += (1.0 - done) * shed / area;
                            }
                            done = 1.0;
                            break;
                        }
                        p = (
                            p.0 - gx / g * TRACE_STEP_CELLS,
                            p.1 - gy / g * TRACE_STEP_CELLS,
                        );
                        run += TRACE_STEP_CELLS * cell_m;
                        let zp = at(p.0, p.1);
                        if zp.is_nan() {
                            done = 1.0;
                            break;
                        }
                        let f = stopped_by((z0 - zp) / run);
                        if f > done {
                            let (cxr, cyr) = (p.0.floor() as i64 - m, p.1.floor() as i64 - m);
                            if (0..r).contains(&cxr) && (0..r).contains(&cyr) {
                                let k = (cyr * r + cxr) as usize;
                                lam[k] += (f - done) * shed / area;
                                talus += (f - done) * shed / area;
                            }
                            done = f;
                        }
                        if done >= 0.999 {
                            break;
                        }
                    }
                    let _ = done;
                }
            }
        }
    }
    // ★ THE CHANNELS' COMPETENCE (B329): each channel cell's mean discharge (its run-on times its node's runoff), its depth and
    // the least clast its flow leaves.
    let g = f64::from(body.facts().gravity_mm_s2) / 1000.0;
    let mut runoffs: BTreeMap<u32, Option<f64>> = BTreeMap::new();
    let mut dc = vec![0.0f32; (r * r) as usize];
    let mut rivers = vec![0.0f32; (r * r) as usize];
    let (mut channel_cells, mut colluvial_cells) = (0usize, 0usize);
    let (mut wet_cells, mut most_river, mut most_upslope) = (0usize, 0.0f64, 0.0f64);
    for cyr in 0..r {
        for cxr in 0..r {
            let k = (cyr * r + cxr) as usize;
            let (x, y) = (cxr + m, cyr + m);
            let Some((river, upslope)) = field.river_cell(face, (x0 + x, y0 + y)) else {
                continue;
            };
            wet_cells += usize::from(river > 0.05);
            most_river = most_river.max(river);
            most_upslope = most_upslope.max(upslope);
            if river <= 0.0 || core_node[k] == u32::MAX {
                continue;
            }
            rivers[k] = river as f32;
            let nd = core_node[k];
            let runoff = *runoffs
                .entry(nd)
                .or_insert_with(|| field.node_runoff_mm(nd));
            let Some(runoff) = runoff else {
                continue;
            };
            let i = (y * w + x) as usize;
            let sx = (z[i + 1] - z[i - 1]) / (2.0 * cell_m);
            let sy = (z[i + w as usize] - z[i - w as usize]) / (2.0 * cell_m);
            let q = runoff / 1000.0 * upslope * cell_m * cell_m / YEAR_S;
            let slope = (sx * sx + sy * sy).sqrt();
            channel_cells += 1;
            colluvial_cells += usize::from(slope >= COLLUVIAL_DEG.to_radians().tan());
            dc[k] = competence_m(q, slope, g) as f32;
        }
    }
    let total: f64 = lam.iter().sum();
    // (A bench's reading: the region's place, its mean intensity, its rock-covered share and its kinds.)
    if std::env::var("VD_DEBUG_ROCK_REGIONS").is_ok() {
        let mut kinds = [0usize; ROCK_MATERIALS];
        for (k, &l) in kind.iter().zip(&lam) {
            if l > 0.05 {
                kinds[usize::from(*k).min(ROCK_MATERIALS - 1)] += 1;
            }
        }
        let covered = lam.iter().filter(|&&l| l > 0.05).count() as f64 / lam.len() as f64;
        let c = dir(cx, cy);
        let mut chan: Vec<f32> = dc.iter().copied().filter(|&d| d > 0.0).collect();
        chan.sort_by(f32::total_cmp);
        eprintln!(
            "ROCKCHANNELS {} {} {} river>0.05 {} most river {:.3} most run-on {:.0} channel cells {} colluvial {} moving {} dc p50 {:.3} p90 {:.3} max {:.3}",
            face.index(),
            rx,
            ry,
            wet_cells,
            most_river,
            most_upslope,
            channel_cells,
            colluvial_cells,
            chan.len(),
            chan.get(chan.len() / 2).copied().unwrap_or(0.0),
            chan.get(chan.len() * 9 / 10).copied().unwrap_or(0.0),
            chan.last().copied().unwrap_or(0.0)
        );
        eprintln!(
            "ROCKREGION {} {} {} {:.9} {:.9} {:.9} mean {:.3} covered {:.3} talus {:.3} kinds {:?}",
            face.index(),
            rx,
            ry,
            c[0],
            c[1],
            c[2],
            total / lam.len() as f64,
            covered,
            if total > 0.0 { talus / total } else { 0.0 },
            kinds
        );
    }
    let ring = r + 2;
    let mut z_ring = vec![0.0f32; (ring * ring) as usize];
    for y in 0..ring {
        for x in 0..ring {
            z_ring[(y * ring + x) as usize] = z[((y + m - 1) * w + (x + m - 1)) as usize] as f32;
        }
    }
    Some(Region {
        lam: lam.iter().map(|&v| v as f32).collect(),
        kind,
        river: rivers,
        dc,
        z_m: z_ring,
        cell_m,
        talus: if total > 0.0 { talus / total } else { 0.0 },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verdians_clasts_keep_their_median_and_spread() {
        // Granite: the median b-axis 1.42 × 280 mm; a Weibull's ln-spread π/(√6·k) is the spacing's 0.411 log10.
        let g = Clasts::of(1);
        assert!((g.median_m() - 0.3976).abs() < 1e-9, "{}", g.median_m());
        assert!((PI / (6.0f64.sqrt() * g.shape) - 0.411 * LN_10).abs() < 1e-12);
        assert!((g.above(g.median_m()) - 0.5).abs() < 1e-12);
        // A draw past a size stays past it; the draw at u = e^(−1)… the scale's own growth.
        let d = g.sample_above(0.2, 0.5);
        assert!(d > 0.2);
        assert!((g.sample_above(0.0, (-1.0f64).exp()) - g.scale_m).abs() < 1e-12);
        // The mean area of a Weibull: π/4·(a/b)·λ²·Γ(1 + 2/k); at k = 2, Γ(2) = 1.
        let two = Clasts {
            shape: 2.0,
            scale_m: 1.0,
        };
        assert!((two.mean_area_m2() - PI / 4.0 * A_OVER_B).abs() < 1e-12);
        assert!((gamma(5.0) - 24.0).abs() < 1e-9 && (gamma(0.5) - PI.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn the_energy_line_stops_the_blocks() {
        // Half at the mean, all past the shadow line, almost none on a 45° line.
        assert!((stopped_by(34.0f64.to_radians().tan()) - 0.5).abs() < 1e-6);
        assert_eq!(stopped_by(27.0f64.to_radians().tan()), 1.0);
        assert!(stopped_by(1.0) < 1.0e-6);
        assert!(stopped_by(0.6) > 0.9 && stopped_by(0.6) < 1.0);
        assert!((normal_cdf(0.0) - 0.5).abs() < 1e-9 && (normal_cdf(1.96) - 0.975).abs() < 1e-4);
    }

    #[test]
    fn a_channel_keeps_what_its_flow_cannot_move() {
        // 10 m³/s on a 5 % bed at Earth's gravity: depth 0.4·10^0.4 = 1.005 m, D_c = d·S^0.75/(1.65·0.15) = 0.4 m.
        let d = competence_m(10.0, 0.05, EARTH_G_M_S2);
        assert!(
            (d - 1.0048 * 0.05f64.powf(0.75) / (1.65 * 0.15)).abs() < 1e-3,
            "{d}"
        );
        // A stronger flow moves bigger clasts; a colluvial bed (past 22°) and a dry one keep them all.
        assert!(competence_m(100.0, 0.05, EARTH_G_M_S2) > d);
        assert_eq!(competence_m(10.0, 0.5, EARTH_G_M_S2), 0.0);
        assert_eq!(competence_m(0.0, 0.05, EARTH_G_M_S2), 0.0);
        // A low-gravity body's rivers run deeper: the same flow moves bigger clasts.
        assert!(competence_m(10.0, 0.05, 1.62) > d);
    }
}
