//! ★ ONE LEVEL UNDER THE NEXT COARSER LEVEL (rulings B96, B97; ruling B81 item 4: ONE generic tile machinery) — the solve
//! the 16 m level runs under the 128 m flow, written once for every level that refines a coarser one: the points of a
//! square domain at the level's rung, their planar graph, the coarser flow's links that cross the domain's rim (exits and
//! inflows), each point's rate and rain read from the coarser points by a Gaussian of the logarithms, the steady form of
//! the joint law under the threshold with the half step and the settle law, and the raster in B96's form (today's drawn
//! coarser ground plus the law's detail finer than the coarser cell).
//!
//! The 16 m level calls it over the 128 m flow ([`super::l2`]); the 4 m bench level over the 16 m flow record
//! ([`super::l3`]). The arithmetic is the 16 m solve's own, moved here unchanged, so a 16 m tile's bytes do not move.
//!
//! **Example.** A 4 m tile beside hull 19: 768 × 768 cells of 4 m with its buffer, about 560 000 points, the 16 m flow's
//! links crossing its rim as its exits, the steady form, then 640 × 640 heights — today's 16 m curve plus the law's
//! detail under 16 m.

use super::delaunay::{Dir, Graph, NONE, triangulate_on_face};
use super::geometry::{Geometry, geometry, locate};
use super::points::{CellId, Level, chart_cell, chart_of, domain_points};
use super::read::{FineBook, FineZ};
use super::tree::{accumulate, tree};
use crate::gf::Gf;
use crate::solve::{JOINT_K_LP, JOINT_N};
use crate::units::{LENGTH_BITS, STEPS_PER_M};
use vd_seed::bend::Face;

/// The drawn ground of `book` at the centre of `cell` (a cell of `rung`) in metres over the sea; `None` where its tile is
/// not held.
pub(crate) fn drawn(book: &FineBook, cell: &CellId, rung: u8, sea: Gf) -> Option<Gf> {
    let face = Face::from_index(cell.face)?;
    match book.z(face, rung, rung, cell.i, cell.j) {
        FineZ::Held(z) => {
            Some(Gf::from_i64(z.raw()) / Gf::from_i64(STEPS_PER_M << LENGTH_BITS) - sea)
        }
        FineZ::Missing(_) | FineZ::Outside => None,
    }
}

/// A direction as metres on the sphere.
pub(crate) fn metres(d: &Dir, r_m: Gf) -> [Gf; 3] {
    let s = r_m / Gf::from_f64((1u64 << vd_recipe::bend::DIR_BITS) as f64);
    [
        Gf::from_i64(d[0].raw()) * s,
        Gf::from_i64(d[1].raw()) * s,
        Gf::from_i64(d[2].raw()) * s,
    ]
}

pub(crate) fn dist2(a: &[Gf; 3], b: &[Gf; 3]) -> Gf {
    let (x, y, z) = (a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    x * x + y * y + z * z
}

/// The median of `v` (the lower of the two middles), `None` when empty.
pub(crate) fn median(mut v: Vec<Gf>) -> Option<Gf> {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    (!v.is_empty()).then(|| v[(v.len() - 1) >> 1])
}

/// ★ THE SOIL LAW (Roering, Kirchner & Dietrich 1999; Roering, Perron & Kirchner 2007; the landforms design §2.0 S1): the
/// creep flux `q = K_h·S / (1 − (S/S_c)²)` carries what a steady hillslope sheds, `q = (ρ_r/ρ_s)·E·x` (E the rate, x the
/// area drained per unit of contour). Near a divide it carries the rock at a gentler slope than the river law, so there
/// it sets the slope; downstream the river law does; the channel head is where the two slopes meet (the slope–area
/// plot's rollover, Montgomery & Foufoula-Georgiou 1993). Bench only (the 4 m level's comb, ruling B99 step 2).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SoilLaw {
    /// The creep coefficient `K_h`, m²/yr (an Earth interim: Oregon's 0.003, Roering et al. 1999).
    pub kh_m2_yr: f64,
    /// The rock's density over the soil's (Roering et al. 2007's 2).
    pub rock_over_soil: f64,
}

/// The soil law's slope for the rate `e` and the area `x` drained per unit of contour under the threshold `sc`:
/// `S = 2q / (K_h + √(K_h² + 4q²/S_c²))`, the closed form of the nonlinear flux law.
pub(crate) fn soil_slope(law: &SoilLaw, e: Gf, x: Gf, sc: Gf) -> Gf {
    let kh = Gf::from_f64(law.kh_m2_yr);
    let q = Gf::from_f64(law.rock_over_soil) * e * x;
    Gf::from_i64(2) * q / (kh + (kh * kh + Gf::from_i64(4) * q * q / (sc * sc)).sqrt())
}

/// The joint law's slope for the rate `u` and the water `q` (`(U/(K·Q))^(1/n)`); unbounded (a large word) where no water.
pub(crate) fn river_slope(u: Gf, q: Gf) -> Gf {
    let k = Gf::from_f64(JOINT_K_LP);
    if q <= Gf::ZERO || u <= Gf::ZERO {
        return Gf::from_f64(f64::MAX);
    }
    (u / (k * q)).powf_fine(Gf::from_f64(1.0 / JOINT_N))
}

/// A grid of point indices by their cells on a chart rectangle (compressed rows): every point whose cell stands at
/// `(x, y)` of the rectangle `[x0, x0 + w) × [y0, y0 + h)`.
pub(crate) struct CellGrid {
    x0: i32,
    y0: i32,
    w: i32,
    h: i32,
    start: Vec<u32>,
    pts: Vec<u32>,
}

impl CellGrid {
    pub(crate) fn new(at: &[Option<(i32, i32)>], (x0, y0, w, h): (i32, i32, i32, i32)) -> CellGrid {
        let slot = |&(x, y): &(i32, i32)| {
            ((x >= x0) & (y >= y0) & (x < x0 + w) & (y < y0 + h))
                .then(|| ((y - y0) * w + (x - x0)) as usize)
        };
        let mut start = vec![0u32; (w * h) as usize + 1];
        for s in at.iter().flatten().filter_map(slot) {
            start[s + 1] += 1;
        }
        for i in 0..start.len() - 1 {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut pts = vec![0u32; start[start.len() - 1] as usize];
        for (p, a) in at.iter().enumerate() {
            if let Some(s) = a.as_ref().and_then(slot) {
                pts[fill[s] as usize] = p as u32;
                fill[s] += 1;
            }
        }
        CellGrid {
            x0,
            y0,
            w,
            h,
            start,
            pts,
        }
    }

    /// The points of the cells `[xa, xb] × [ya, yb]` (clipped to the rectangle).
    pub(crate) fn near(
        &self,
        (xa, xb): (i32, i32),
        (ya, yb): (i32, i32),
    ) -> impl Iterator<Item = u32> + '_ {
        let (xa, xb) = (xa.max(self.x0), xb.min(self.x0 + self.w - 1));
        let (ya, yb) = (ya.max(self.y0), yb.min(self.y0 + self.h - 1));
        (ya..=yb).flat_map(move |y| {
            (xa..=xb).flat_map(move |x| {
                let s = ((y - self.y0) * self.w + (x - self.x0)) as usize;
                self.pts[self.start[s] as usize..self.start[s + 1] as usize]
                    .iter()
                    .copied()
            })
        })
    }
}

/// ★ THE COARSER LEVEL'S FLOW a finer level reads: each coarser point's cell (at the coarser rung), whether it is an
/// outlet, its drawn height, its receiver, the water through it, its rate and its rain, its place in metres; the chart
/// rectangle its points stand in; its rung, its cells a face edge and its spacing in metres.
pub(crate) struct Coarse<'a> {
    pub cells: &'a [CellId],
    pub outlet: &'a [bool],
    pub h: &'a [Gf],
    pub recv: &'a [u32],
    pub q: &'a [Gf],
    pub rate: &'a [Gf],
    pub rain: &'a [Gf],
    /// ★ THE RUNOFF (the rivers' bench, B338 R0): each coarser point's runoff over its area and the runoff its links carry —
    /// read as the rain and the water are; `None` where the coarser record holds none (the 4 m bench's).
    pub runoff: Option<(&'a [Gf], &'a [Gf])>,
    pub pos: &'a [[Gf; 3]],
    /// The coarser points' chart rectangle at the coarser rung: `(x0, y0, side)`.
    pub rect: (i32, i32, i32),
    pub n: i32,
    pub spacing: Gf,
}

/// ★ A FINER LEVEL'S DOMAIN, SET UP: its points, graph and geometry; each point's drawn coarser ground (an exit's the
/// coarser link's height), whether it is an outlet, its chart place; its rate, rain and water read from the coarser flow
/// (the rim's inflows added to the water); the nearest coarser point of each (its CELL), and the read's weights.
pub(crate) struct Setup {
    pub dirs: Vec<Dir>,
    pub cells: Vec<CellId>,
    /// Each point's candidate index in its cell (the river list names a point by its cell and this, B341).
    pub ks: Vec<u8>,
    pub graph: Graph,
    pub geom: Geometry,
    pub pos: Vec<[Gf; 3]>,
    pub base: Vec<Gf>,
    pub outlet: Vec<bool>,
    pub rate: Vec<Gf>,
    pub rain: Vec<Gf>,
    pub water: Vec<Gf>,
    /// ★ THE RUNOFF THROUGH EACH POINT'S AREA, the coarser rivers entering at the rim as `water`'s (the rivers' bench, B338 R0):
    /// the water a channel carries; empty where the coarser read holds none.
    pub runoff: Vec<Gf>,
    /// ★ EACH RIM INFLOW'S OWN REACH SLOPE (the backwater hold, B342): where a coarser river enters, its link's drop over its length;
    /// nought elsewhere.
    pub inflow_slope: Vec<f64>,
    pub cell_of: Vec<u32>,
    pub wstart: Vec<u32>,
    pub wcell: Vec<u32>,
    pub wval: Vec<Gf>,
}

/// The read's Gaussian over the coarser points, in coarser spacings, and its reach in widths (the 128 m level's own read).
pub(crate) const READ_SIGMA: f64 = 0.5;
pub(crate) const READ_REACH: f64 = 2.5;

/// ★ SET UP the finer level's square domain `(i0, j0, side)` (cells of `rung`, `n` a face edge) on `face` under the
/// coarser flow `c`, `down` rungs coarser: the points, the planar graph, the drawn coarser ground by `drawn_at`, the
/// read, the rim. `None` where a domain cannot be built or the drawn ground is not held.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn setup(
    seed: u64,
    r_m: Gf,
    face: Face,
    rung: u8,
    n: i32,
    down: u32,
    (i0, j0, side): (i32, i32, i32),
    c: &Coarse<'_>,
    drawn_at: &dyn Fn(&CellId) -> Option<Gf>,
) -> Option<Setup> {
    let level = Level::new(seed, rung, n as u32)?;
    let pts = domain_points(&level, face, i0, j0, side, side);
    let dirs: Vec<Dir> = pts.iter().map(|p| p.dir).collect();
    let cells: Vec<CellId> = pts.iter().map(|p| p.cell).collect();
    let ks: Vec<u8> = pts.iter().map(|p| p.k).collect();
    // The face's plane (`triangulate_on_face`): the words shifted so a face's edge spans about 2^28 units — about 8 000
    // between two neighbours.
    let plane_shift = (32 - (n as u32).leading_zeros()).saturating_add(12).min(40);
    let graph = triangulate_on_face(&dirs, face, 40 - plane_shift)?;
    let geom = geometry(&dirs, &graph, r_m);
    let np = dirs.len();
    let pos: Vec<[Gf; 3]> = dirs.iter().map(|d| metres(d, r_m)).collect();
    let mut base = Vec::with_capacity(np);
    for cell in &cells {
        base.push(drawn_at(cell)?);
    }
    let mut outlet: Vec<bool> = base.iter().map(|&b| b <= Gf::ZERO).collect();
    // Each point's place on the chart, and each coarser point's in the same chart (its cell's middle): where a link
    // crosses the domain's rim, and which cells a search reads.
    let at4: Vec<Option<(i32, i32)>> = cells.iter().map(|&cl| chart_of(face, cl, n)).collect();
    let at7: Vec<Option<(i32, i32)>> = c.cells.iter().map(|&cl| chart_of(face, cl, c.n)).collect();
    let mid = 1i32 << (down - 1);
    let in4 = |a: Option<(i32, i32)>| -> Option<(i32, i32)> {
        a.map(|(x, y)| ((x << down) + mid, (y << down) + mid))
    };
    let inside = |a: Option<(i32, i32)>| {
        in4(a).is_some_and(|(x, y)| (x >= i0) & (y >= j0) & (x < i0 + side) & (y < j0 + side))
    };
    let grid4 = CellGrid::new(&at4, (i0, j0, side, side));
    let (fi0, fj0, fside) = c.rect;
    let grid7 = CellGrid::new(&at7, (fi0, fj0, fside, fside));
    // The point nearest a place on the chart (its cell and the eight around; ties to the lower index).
    let nearest4 = |x: i32, y: i32, target: &[Gf; 3]| -> Option<usize> {
        grid4
            .near((x - 1, x + 1), (y - 1, y + 1))
            .map(|p| (dist2(&pos[p as usize], target), p))
            .min_by(|a, b| {
                a.0.partial_cmp(&b.0)
                    .unwrap_or(core::cmp::Ordering::Equal)
                    .then(a.1.cmp(&b.1))
            })
            .map(|b| b.1 as usize)
    };
    // THE READ'S WEIGHTS AND EACH POINT'S CELL: the coarser points within the reach of each point, by the Gaussian of their
    // distance (σ half a coarser spacing); its cell the nearest (ties to the lower index).
    let sigma = c.spacing * Gf::from_f64(READ_SIGMA);
    let reach2 = (sigma * Gf::from_f64(READ_REACH)) * (sigma * Gf::from_f64(READ_REACH));
    let two_s2 = sigma * sigma * Gf::TWO;
    let (mut wstart, mut wcell, mut wval) = (Vec::with_capacity(np + 1), Vec::new(), Vec::new());
    let mut cell_of = vec![u32::MAX; np];
    for p in 0..np {
        wstart.push(wcell.len() as u32);
        let Some((x, y)) = at4[p] else {
            continue;
        };
        let (cx, cy) = (x >> down, y >> down);
        let first = wcell.len();
        let mut sum = Gf::ZERO;
        let mut best: Option<(Gf, u32)> = None;
        for m in grid7.near((cx - 2, cx + 2), (cy - 2, cy + 2)) {
            let d2 = dist2(&pos[p], &c.pos[m as usize]);
            if best.is_none_or(|b| (d2, m) < b) {
                best = Some((d2, m));
            }
            if d2 <= reach2 {
                let w = (-(d2 / two_s2)).exp_fine();
                wcell.push(m);
                wval.push(w);
                sum += w;
            }
        }
        if let Some(b) = best {
            cell_of[p] = b.1;
            if wcell.len() == first {
                wcell.push(b.1);
                wval.push(Gf::ONE);
                sum = Gf::ONE;
            }
        }
        for w in &mut wval[first..] {
            *w = *w / sum;
        }
    }
    wstart.push(wcell.len() as u32);
    // Each point's rate and rain by the same weights (the logarithm of the rate), its water the rain over its area.
    let ln_rate1: Vec<Gf> = c.rate.iter().map(|r| r.ln_fine()).collect();
    let mut rate = Vec::with_capacity(np);
    let mut rains = Vec::with_capacity(np);
    let mut water = Vec::with_capacity(np);
    let mut runoff = Vec::with_capacity(if c.runoff.is_some() { np } else { 0 });
    for p in 0..np {
        let (mut l, mut rain) = (Gf::ZERO, Gf::ZERO);
        for w in wstart[p] as usize..wstart[p + 1] as usize {
            l += wval[w] * ln_rate1[wcell[w] as usize];
            rain += wval[w] * c.rain[wcell[w] as usize];
        }
        if let Some((per_area, _)) = c.runoff {
            let mut o = Gf::ZERO;
            for w in wstart[p] as usize..wstart[p + 1] as usize {
                o += wval[w] * per_area[wcell[w] as usize];
            }
            runoff.push(o * geom.area[p]);
        }
        rate.push(if wstart[p + 1] > wstart[p] {
            l.exp_fine()
        } else {
            Gf::ZERO
        });
        rains.push(rain);
        water.push(rain * geom.area[p]);
    }
    // THE RIM: a coarser link leaving the domain is an exit at the point nearest its crossing, on the drawn ground along
    // the link; a link entering hands its water to the point nearest its crossing.
    let lerp = |a: Gf, b: Gf, t: Gf| a + (b - a) * t;
    let crossing = |ci: usize, r: usize| -> Option<(i32, i32, Gf)> {
        let (a, b) = (in4(at7[ci])?, in4(at7[r])?);
        // The parameter where the segment meets the rim, by bisection on the chart (forty halvings, exact in `Gf`).
        let (mut lo, mut hi) = (Gf::ZERO, Gf::ONE);
        let at = |t: Gf| {
            let x = Gf::from_i32(a.0) + Gf::from_i32(b.0 - a.0) * t;
            let y = Gf::from_i32(a.1) + Gf::from_i32(b.1 - a.1) * t;
            (
                x.floor().to_i64_floor() as i32,
                y.floor().to_i64_floor() as i32,
            )
        };
        let inside_xy =
            |(x, y): (i32, i32)| (x >= i0) & (y >= j0) & (x < i0 + side) & (y < j0 + side);
        let a_in = inside_xy(a);
        for _ in 0..40 {
            let m = (lo + hi) * Gf::HALF;
            if inside_xy(at(m)) == a_in {
                lo = m;
            } else {
                hi = m;
            }
        }
        let (x, y) = at(if a_in { lo } else { hi });
        Some((x, y, lo))
    };
    let mut exits = 0usize;
    let mut inflow_slope = vec![0.0f64; np];
    for ci in 0..c.h.len() {
        let r = c.recv[ci];
        if r == NONE || c.outlet[ci] {
            continue;
        }
        let r = r as usize;
        let (c_in, r_in) = (inside(at7[ci]), inside(at7[r]));
        if c_in == r_in {
            continue;
        }
        let Some((x, y, t)) = crossing(ci, r) else {
            continue;
        };
        let foot = [
            lerp(c.pos[ci][0], c.pos[r][0], t),
            lerp(c.pos[ci][1], c.pos[r][1], t),
            lerp(c.pos[ci][2], c.pos[r][2], t),
        ];
        let Some(p) = nearest4(x, y, &foot) else {
            continue;
        };
        if c_in {
            let z = lerp(c.h[ci], c.h[r], t);
            base[p] = if outlet[p] { base[p].lesser(z) } else { z };
            outlet[p] = true;
            exits += 1;
        } else if !outlet[p] {
            water[p] += c.q[ci];
            let len = {
                let d = [
                    c.pos[ci][0] - c.pos[r][0],
                    c.pos[ci][1] - c.pos[r][1],
                    c.pos[ci][2] - c.pos[r][2],
                ];
                (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
            };
            if len > Gf::ZERO {
                let drop = ((c.h[ci] - c.h[r]) / len).to_f64();
                if drop > inflow_slope[p] {
                    inflow_slope[p] = drop;
                }
            }
            if let Some((_, q_runoff)) = c.runoff {
                runoff[p] += q_runoff[ci];
            }
        }
    }
    if exits == 0 && !outlet.iter().any(|&o| o) {
        // No coarser water leaves and no sea: the rim's lowest point drains the domain.
        let rim = |p: usize| {
            at4[p].is_some_and(|(x, y)| {
                (x == i0) | (y == j0) | (x == i0 + side - 1) | (y == j0 + side - 1)
            })
        };
        if let Some(p) = (0..np).filter(|&p| rim(p)).min_by(|&a, &b| {
            base[a]
                .partial_cmp(&base[b])
                .unwrap_or(core::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        }) {
            outlet[p] = true;
        }
    }
    Some(Setup {
        dirs,
        cells,
        ks,
        graph,
        geom,
        pos,
        base,
        outlet,
        rate,
        rain: rains,
        water,
        runoff,
        inflow_slope,
        cell_of,
        wstart,
        wcell,
        wval,
    })
}

/// ★ THE CLIFF LAW (rulings B191, B192; Culmann 1866 as Schmidt & Montgomery 1995 read it, Science 270:617,
/// doi:10.1126/science.270.5236.617): a slope of height `H` stands at most at the angle `β` whose critical height
/// `H_c(β) = 4c·sin β·cos φ / (ρg[1 − cos(β − φ)])` is `H` — `c` and `φ` the ROCK MASS's (back-calculated from Earth's
/// landscapes, a named calibration: no law turns intact strength into a rock mass's, `cliff_law_sources.md`), `ρ` its
/// density, `g` the body's own. Written in the slope's tangent `t` (`sin β = t/√(1 + t²)`, `cos β = 1/√(1 + t²)`), so the
/// fence needs roots alone; each height's tangent solved once by bisection into a table read by its logarithm. Under
/// `H_c(90°)` a wall stands vertical: the law bounds nothing there. The 16 m solve's hard beds read it (B206, [`BedLaw::hold`]).
pub struct CliffLaw {
    /// Rising heights' logarithms (metres) and each one's steepest tangent.
    table: Vec<(Gf, Gf)>,
    /// The tallest wall the rock mass holds vertical, `H_c(90°)`, metres.
    pub vertical_m: Gf,
    /// ★ THE RISE OVER A RUN (B207, B209): rising `(run, height)` pairs — the tallest planar slope a horizontal run
    /// holds, `H` where `H / tan β_c(H)` is the run (a run of nought holds the vertical wall).
    rise: Vec<(Gf, Gf)>,
    /// The rock mass's friction's sine and cosine.
    friction: (Gf, Gf),
}

/// The tangent of the mean of two angles in `[0°, 90°]` given by their tangents (a word past 10⁶ reads as vertical): the
/// bisector of their unit vectors (roots only, no sine under the fence).
fn mean_angle_tan(ta: Gf, tb: Gf) -> Gf {
    let unit = |t: Gf| -> (Gf, Gf) {
        if t > Gf::from_f64(1.0e6) {
            return (Gf::ZERO, Gf::ONE);
        }
        let r = (Gf::ONE + t * t).sqrt();
        (Gf::ONE / r, t / r)
    };
    let ((ax, ay), (bx, by)) = (unit(ta), unit(tb));
    let (x, y) = (ax + bx, ay + by);
    if x <= Gf::from_f64(1.0e-9) {
        Gf::from_f64(1.0e6)
    } else {
        y / x
    }
}

/// The cliff law's table: its entries, and the tallest slope it holds (past it the rock mass stands at its friction).
const CLIFF_ENTRIES: usize = 256;
const CLIFF_TOP_M: f64 = 100_000.0;
/// The bisection's halvings (the tangent to the fence's precision).
const CLIFF_HALVINGS: usize = 60;

/// ★ THE ROCK MASS (B206): Chuckanut's sedimentary envelope (Schmidt & Montgomery 1995: c 150 kPa, φ 21°, γ 25 kN/m³ on
/// Earth's 9.81 m/s²), a NAMED EARTH CALIBRATION read for every flat-lying hard bed until a law turns a rock's strength into
/// its rock mass's (none found, `cliff_law_sources.md`) — MARKED, registered in DEFERRED.
const ROCK_MASS_COHESION_PA: f64 = 150.0e3;
/// Its friction angle's sine and cosine (21°; the fence has no sine).
const ROCK_MASS_SIN_PHI: f64 = 0.358_367_950;
const ROCK_MASS_COS_PHI: f64 = 0.933_580_426;
/// Its density, kg/m³: the envelope's unit weight over the gravity it was weighed in (25 kN/m³ / 9.81 m/s²).
const ROCK_MASS_DENSITY_KG_M3: f64 = 25.0e3 / 9.81;

impl CliffLaw {
    /// The law for a rock mass of cohesion `c_pa` and friction `sin φ`, `cos φ` (stated, the fence has no sine), density
    /// `rho_kg_m3`, on a body of gravity `g_m_s2`.
    #[must_use]
    pub fn new(c_pa: f64, sin_phi: f64, cos_phi: f64, rho_kg_m3: f64, g_m_s2: f64) -> CliffLaw {
        let weight = Gf::from_f64(rho_kg_m3) * Gf::from_f64(g_m_s2);
        CliffLaw::with_weight(
            Gf::from_f64(c_pa),
            Gf::from_f64(sin_phi),
            Gf::from_f64(cos_phi),
            weight,
        )
    }

    /// ★ THE ROCK MASS's law (B206) on a body of gravity `gravity_mm_s2` (the charter's whole word).
    #[must_use]
    pub fn of_rock_mass(gravity_mm_s2: u32) -> CliffLaw {
        let g = Gf::from_i64(i64::from(gravity_mm_s2)) / Gf::from_i64(1_000);
        CliffLaw::with_weight(
            Gf::from_f64(ROCK_MASS_COHESION_PA),
            Gf::from_f64(ROCK_MASS_SIN_PHI),
            Gf::from_f64(ROCK_MASS_COS_PHI),
            Gf::from_f64(ROCK_MASS_DENSITY_KG_M3) * g,
        )
    }

    /// The law for cohesion `c`, friction `sp`, `cp` and unit weight `weight` (N/m³).
    fn with_weight(c: Gf, sp: Gf, cp: Gf, weight: Gf) -> CliffLaw {
        let four = Gf::from_f64(4.0);
        let critical = |t: Gf| -> Gf {
            let r = (Gf::ONE + t * t).sqrt();
            let (s, co) = (t / r, Gf::ONE / r);
            let gap = Gf::ONE - (co * cp + s * sp);
            if gap <= Gf::ZERO {
                Gf::from_f64(f64::MAX)
            } else {
                four * c * s * cp / (weight * gap)
            }
        };
        let vertical_m = four * c * cp / (weight * (Gf::ONE - sp));
        let (lo0, hi0) = (sp / cp, Gf::from_f64(1.0e6));
        let (ln_lo, ln_hi) = (vertical_m.ln(), Gf::from_f64(CLIFF_TOP_M).ln());
        let table = (0..CLIFF_ENTRIES)
            .map(|k| {
                let ln_h = ln_lo
                    + (ln_hi - ln_lo) * Gf::from_i64(k as i64)
                        / Gf::from_i64((CLIFF_ENTRIES - 1) as i64);
                let h = ln_h.exp();
                let (mut lo, mut hi) = (lo0, hi0);
                for _ in 0..CLIFF_HALVINGS {
                    let mid = (lo + hi) * Gf::HALF;
                    // A slope at `mid` stands taller than `h`: it may be steeper.
                    if critical(mid) > h {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                (ln_h, lo)
            })
            .collect::<Vec<(Gf, Gf)>>();
        let rise = table
            .iter()
            .map(|&(ln_h, t)| {
                let h = ln_h.exp();
                (h / t, h)
            })
            .collect();
        CliffLaw {
            table,
            vertical_m,
            rise,
            friction: (sp, cp),
        }
    }

    /// ★ THE MEAN SLOPE OF HYLANDS' FAILURE CYCLE (B209, B211; the port note's construction, unpublished — a NAMED construction): a slope `h`
    /// tall steepens to Culmann's `β_c`, fails to its failure plane `(β_c + φ)/2`, and steepens again — its mean over the
    /// cycle `(3β_c + φ)/4`, as a tangent.
    #[must_use]
    pub fn cycle_tan(&self, h_m: Gf) -> Gf {
        let tan_phi = self.friction.0 / self.friction.1;
        let beta = self.tan_at(h_m);
        mean_angle_tan(mean_angle_tan(beta, tan_phi), beta)
    }

    /// ★ THE RISE's TANGENT LINES (B209, B211): `k` lines `a + b·run` touching [`CliffLaw::rise_over`] at runs spread by
    /// their logarithm from the vertical wall's to the table's end — the concave rise is their lower envelope.
    #[must_use]
    pub fn envelope_lines(&self, k: usize) -> Vec<(Gf, Gf)> {
        let n = self.rise.len();
        (0..k)
            .map(|i| {
                let j = (1 + (i * (n - 3)).div_euclid((k - 1).max(1))).min(n - 2);
                let ((r0, h0), (r1, h1), (r2, h2)) =
                    (self.rise[j - 1], self.rise[j], self.rise[j + 1]);
                let b = (h2 - h0) / (r2 - r0).greater(Gf::from_f64(1.0e-6));
                (h1 - b * r1, b)
            })
            .collect()
    }

    /// ★ THE TALLEST SLOPE OVER A RUN (B207, B209): the height a planar slope of horizontal run `run_m` stands to —
    /// Culmann's bound on the whole slope from its foot, never a link's; the vertical wall's height at a run of nought, the
    /// table's top tangent past its end.
    #[must_use]
    pub fn rise_over(&self, run_m: Gf) -> Gf {
        let n = self.rise.len();
        if run_m <= self.rise[0].0 {
            return self.rise[0].1;
        }
        if run_m >= self.rise[n - 1].0 {
            return self.rise[n - 1].1 * run_m / self.rise[n - 1].0;
        }
        let k = self.rise.partition_point(|&(r, _)| r <= run_m);
        let ((r0, h0), (r1, h1)) = (self.rise[k - 1], self.rise[k]);
        h0 + (h1 - h0) * (run_m - r0) / (r1 - r0)
    }

    /// The steepest tangent a slope `h_m` tall stands at; unbounded under the vertical wall's height.
    #[must_use]
    pub fn tan_at(&self, h_m: Gf) -> Gf {
        if h_m <= self.vertical_m {
            return Gf::from_f64(f64::MAX);
        }
        let x = h_m.ln();
        let k = self.table.partition_point(|&(l, _)| l <= x);
        if k >= self.table.len() {
            return self.table[self.table.len() - 1].1;
        }
        let ((l0, t0), (l1, t1)) = (self.table[k - 1], self.table[k]);
        t0 + (t1 - t0) * (x - l0) / (l1 - l0)
    }
}

/// ★ THE BEDS' OWN ERODIBILITY AND THE HARD BEDS' OWN HOLD (rulings B194, B202, B206; Sklar & Dietrich 2001's `K ∝ T⁻²`,
/// Perne et al. 2017's continuity across horizontal beds, Culmann's critical height): each point erodes as the rock of the bed
/// at its own height — the generator's beds (`vd_recipe::terrace::bed_of` on the body's datum and spacing, each bed's rock by
/// `bed_hardness` and `bed_pick` from the province's four), its erodibility `(T_shale / T)²` of the solve's reference — and a
/// bed stronger than the bed under it, in a flat-lying stack, stands at its own slope: Perne's `(K_under / K)^(1/(n − 1))`
/// times the soft bed's threshold slope, at most the rock mass's critical slope at the bed's thickness ([`CliffLaw`] on the
/// body's own gravity) — a rock escarpment the drainage carves, 45–65° by the law (B206).
pub struct BedLaw {
    datum: vd_recipe::gi::Gi,
    spacing_recip: vd_recipe::gi::Gi,
    datum_steps: i64,
    spacing_steps: i64,
    seed: u64,
    sea_steps: i64,
    /// The rock mass's critical slopes on the body's gravity ([`CliffLaw::of_rock_mass`]).
    rock: CliffLaw,
    /// ★ THE ROCK FAMILIES' laws (B207, B210): weak, sedimentary and crystalline ([`ROCK_FAMILIES`]).
    families: [CliffLaw; 3],
    /// ★ THE ENVELOPE's tangent lines by family (B209; [`CliffLaw::envelope_lines`]).
    envelopes: [Vec<(Gf, Gf)>; 3],
    /// ★ THE ROCK LAW (B211, the game's 16 m solve): each link held at its rock family's failure-cycle slope for its hillslope
    /// ([`BedLaw::cycle_hold`]) and every point under its family's envelope ([`rock_envelope`]); off, the B206 form.
    pub rock_by_kind: bool,
    /// ★ THE STRUCTURE INTERIM'S GROUND HALF (rulings B246, B247 item 2, a BENCH switch: [`set_structure_bench`]; off,
    /// today's bytes): no bed at a fixed radius — a basement province is its one massive rock ([`crate::strata::Province::massive_rock`]) and a layered one
    /// erodes as its stack ([`BedLaw::stack_erodibility`]) with the interbedded stack's own landscape envelope, no hard bed's
    /// hold (its units lie under the cell; the formations' contacts are the world move's column).
    pub structure: bool,
}

/// ★ THE STRUCTURE INTERIM'S GROUND SWITCH (rulings B246, B247 item 2): set once by a bench host (the shard under
/// `VD_BENCH_STRUCTURE_GROUND`) before any fine solve; every [`BedLaw::new`] after it reads it. Never the product's: off,
/// every tile is today's. (The drawing half is the game's since B247 item 1: `crate::substance::bare_rock`.)
static STRUCTURE_BENCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// ★ THE 16 m LEVEL'S HILLSLOPE SWITCHES (ruling B253's bench, `docs/investigation/2026-11-15/hillslope_creep_research.md`;
/// ADOPTED by ruling B276): [`HILLSLOPE_READ_BACK_K`] and [`HILLSLOPE_CREEP`], the game's solve [`HILLSLOPE_GAME`] (both);
/// nought the 16 m solve before B276 byte for byte, a bench's control.
static HILLSLOPE_BENCH: std::sync::atomic::AtomicU32 =
    std::sync::atomic::AtomicU32::new(HILLSLOPE_GAME);
/// ★ The erodibility counted once: the 16 m level reads the rate back from the drawn 128 m links WITH each link's bed
/// erodibility (`U = K_lp·k·Q·Sⁿ`, the rate the 128 m form was solved with), so dividing by the 16 m point's own `k` counts
/// it once (without it the read-back is `U/k₁₂₈` and the 16 m slopes stand `k^(−1/n)` too steep).
pub const HILLSLOPE_READ_BACK_K: u32 = 1;
/// ★ The soil creep below the channel head (Roering, Kirchner & Dietrich 1999; Roering, Perron & Kirchner 2007): each 16 m
/// point takes the gentler of the river law's slope and the creep's steady slope for the node's erosion rate (the rate over
/// the basement's erodibility, Adams' calibration body) and the area it drains per unit of contour, under Roering's critical
/// gradient — the channel head where the two cross. Oregon's calibration ([`crate::soil`], B227).
pub const HILLSLOPE_CREEP: u32 = 2;
/// ★ THE GAME'S 16 m SOLVE (ruling B276, the owner on the conifer stand's pairs: "Adopt at 16 m"): the erodibility counted once
/// and the creep below the channel head — the knife-edge crests (44 % of the 16 m links over 35° at the conifer stand) rounded
/// into the 128 m level's hills, the mountains kept (their needles over 63° gone).
pub const HILLSLOPE_GAME: u32 = HILLSLOPE_READ_BACK_K | HILLSLOPE_CREEP;

/// Set the 16 m level's hillslope switches ([`HILLSLOPE_BENCH`]; [`HILLSLOPE_GAME`] the game's).
pub fn set_hillslope_bench(bits: u32) {
    HILLSLOPE_BENCH.store(bits, std::sync::atomic::Ordering::Relaxed);
}

/// The 16 m level's hillslope switches ([`HILLSLOPE_BENCH`]).
#[must_use]
pub fn hillslope_bench() -> u32 {
    HILLSLOPE_BENCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// Set the structure interim's bench switch ([`STRUCTURE_BENCH`]).
pub fn set_structure_bench(on: bool) {
    STRUCTURE_BENCH.store(on, std::sync::atomic::Ordering::Relaxed);
}

/// Whether the structure interim's bench switch is set ([`STRUCTURE_BENCH`]).
#[must_use]
pub fn structure_bench() -> bool {
    STRUCTURE_BENCH.load(std::sync::atomic::Ordering::Relaxed)
}

/// ★ THE INTERBEDDED STACK'S FAMILY (ruling B246's interim): the sedimentary and foliated family, whose envelope IS a layered
/// stack's — the Chuckanut Formation, folded interbedded sandstone and mudstone (Schmidt & Montgomery 1995;
/// `docs/investigation/2026-11-07/rock_mass_strength_sources.md` §7.5) — an index into [`ROCK_FAMILIES`].
const STACK_FAMILY: usize = 1;

/// ★ THE ROCK FAMILIES (B207, B210; `docs/investigation/2026-11-07/rock_mass_strength_sources.md` §7): each
/// family's Earth landscape envelope `(c Pa, sin φ, cos φ, γ N/m³)` read by Culmann on the body's gravity — W, the weak and
/// fissile (Santa Cruz, Schmidt & Montgomery 1995), F, the sedimentary and foliated (Chuckanut, the same), B, the crystalline
/// (Wolong granite and diorite, Wang, Liu & Sun 2021). Named Earth calibrations; the fracture state has no law.
const ROCK_FAMILIES: [(f64, f64, f64, f64); 3] = [
    (60.0e3, 0.342_020_143, 0.939_692_621, 20.0e3),
    (150.0e3, 0.358_367_950, 0.933_580_426, 25.0e3),
    (270.0e3, 0.390_731_128, 0.920_504_853, 26.25e3),
];

/// The tangent lines the rock's envelope is drawn with (B209): within about 1 % of the rise curve.
const ENVELOPE_LINES: usize = 12;

/// A rock's family (an index into [`ROCK_FAMILIES`]): shale and salt weak, sandstone, limestone and slate sedimentary,
/// the rest crystalline.
fn rock_family(rock: crate::strata::Stratum) -> usize {
    use crate::strata::Stratum;
    match rock {
        Stratum::Shale | Stratum::Salt => 0,
        Stratum::Sandstone | Stratum::Limestone | Stratum::Slate => 1,
        _ => 2,
    }
}

impl BedLaw {
    /// The beds of `body` with its sea at `sea_m` (the artifact's, metres over the ladder radius); each read names its
    /// point's province (its node's row), whose four rocks the beds are drawn from.
    #[must_use]
    pub fn new(body: &crate::BodyDefinition, sea_m: i16) -> BedLaw {
        let t = body.terrace_at(0);
        // Each family's unit weight over the gravity it was weighed in (Earth's 9.81 m/s²) is its density; on the body's own.
        let g = Gf::from_i64(i64::from(body.facts.gravity_mm_s2)) / Gf::from_i64(1_000);
        let families: [CliffLaw; 3] = ROCK_FAMILIES.map(|(c, sp, cp, gamma)| {
            CliffLaw::with_weight(
                Gf::from_f64(c),
                Gf::from_f64(sp),
                Gf::from_f64(cp),
                Gf::from_f64(gamma / 9.81) * g,
            )
        });
        BedLaw {
            datum: t.datum,
            spacing_recip: t.spacing_recip,
            datum_steps: t.datum.raw() >> LENGTH_BITS,
            spacing_steps: t.spacing.raw(),
            seed: t.hardness_seed.raw() as u64,
            sea_steps: body.radius_steps.raw() + i64::from(sea_m) * STEPS_PER_M,
            rock: CliffLaw::of_rock_mass(body.facts.gravity_mm_s2),
            envelopes: families
                .each_ref()
                .map(|f| f.envelope_lines(ENVELOPE_LINES)),
            families,
            rock_by_kind: false,
            structure: structure_bench(),
        }
    }

    /// ★ A LAYERED STACK'S ERODIBILITY over the reference's (ruling B246's interim; ruling B203's own rule, the macro
    /// solve's): its units lie under the cell, and a river cutting alternating layers spends longer in the hard ones, so the
    /// stack erodes at the HARMONIC MEAN of its rocks' `(T_shale / T)²` (Forte et al. 2016; Perne et al. 2017) —
    /// `T_shale² · n / Σ T²` over the province's rocks, each rock its share; a basement province its one rock's.
    fn stack_erodibility(province: crate::strata::Province) -> Gf {
        let reference = i64::from(crate::strata::tensile_strength_mpa(
            crate::strata::Stratum::Shale,
        ));
        if let Some(rock) = province.massive_rock() {
            let ratio = Gf::from_i64(reference)
                / Gf::from_i64(i64::from(crate::strata::tensile_strength_mpa(rock)));
            return ratio * ratio;
        }
        let rocks = province.rocks();
        let squares: i64 = rocks
            .iter()
            .map(|&r| {
                let t = i64::from(crate::strata::tensile_strength_mpa(r));
                t * t
            })
            .sum();
        Gf::from_i64(reference * reference * rocks.len() as i64) / Gf::from_i64(squares)
    }

    /// A bed's erodibility over the reference's, `(T_shale / T)²`, by its index, in `province` (under the structure interim
    /// the province's stack's, [`BedLaw::stack_erodibility`]).
    fn erodibility(&self, bed: vd_recipe::gi::Gi, province: crate::strata::Province) -> Gf {
        if self.structure {
            return Self::stack_erodibility(province);
        }
        let rock = self.rock(bed, province);
        let reference = Gf::from_i64(i64::from(crate::strata::tensile_strength_mpa(
            crate::strata::Stratum::Shale,
        )));
        let ratio = reference / Gf::from_i64(i64::from(crate::strata::tensile_strength_mpa(rock)));
        ratio * ratio
    }

    /// A bed's rock by its index, in `province`.
    fn rock(
        &self,
        bed: vd_recipe::gi::Gi,
        province: crate::strata::Province,
    ) -> crate::strata::Stratum {
        if self.structure
            && let Some(rock) = province.massive_rock()
        {
            return rock;
        }
        province.rocks()[self.slot(bed)]
    }

    /// ★ WHICH OF A PROVINCE'S FOUR ROCKS a bed is (`Province::rocks`' index: twice its hardness bit and its pick), by its
    /// index — the seed's identity draws (`bed_hardness`, `bed_pick`), the same in every province (B220 step three: the
    /// drawing reads it per bed, the province per place).
    #[must_use]
    pub fn slot(&self, bed: vd_recipe::gi::Gi) -> usize {
        let hard = vd_recipe::terrace::bed_hardness(self.seed, bed) > vd_recipe::gi::Gi::ZERO;
        let pick = vd_recipe::terrace::bed_pick(self.seed, bed).raw() as usize;
        2 * usize::from(hard) + pick
    }

    /// ★ THE BEDS' FRAME for a host outside the recipe (B220 step three, the drawing): the datum's radius from the body's
    /// centre and the beds' spacing, metres — bed `b` stands from `datum + b·spacing` to the next.
    #[must_use]
    pub fn bed_frame_m(&self) -> (f64, f64) {
        let per_m = STEPS_PER_M as f64;
        (
            self.datum_steps as f64 / per_m,
            self.spacing_steps as f64 / per_m,
        )
    }

    /// ★ THE BED at `h` metres over the sea: its index (`vd_recipe::terrace::bed_of` on the body's datum and spacing), the
    /// one every host reads — the fine solves' erodibility and the cell pass's rock (the drawing reads no bed since B247).
    #[must_use]
    pub fn bed_at(&self, h: Gf) -> vd_recipe::gi::Gi {
        let steps = self.sea_steps + (h * Gf::from_i64(STEPS_PER_M)).to_i64_floor();
        vd_recipe::terrace::bed_of(
            self.datum,
            self.spacing_recip,
            vd_recipe::gi::Gi::new(steps << LENGTH_BITS),
        )
    }

    /// ★ THE ROCK of the bed at `h` metres over the sea in `province` (B220 step three: the rock the fine solves erode there;
    /// the ground's drawing shows `crate::substance::bare_rock` since B247).
    #[must_use]
    pub fn rock_at(&self, h: Gf, province: crate::strata::Province) -> crate::strata::Stratum {
        self.rock(self.bed_at(h), province)
    }

    /// The rock family of the bed at `h` in `province` (an index into the families).
    #[must_use]
    pub fn family_at(&self, h: Gf, province: crate::strata::Province) -> usize {
        if self.structure && province.massive_rock().is_none() {
            return STACK_FAMILY;
        }
        rock_family(self.rock_at(h, province))
    }

    /// ★ THE ROCK'S HOLD OVER A LINK (B209, B211): its family's [`CliffLaw::cycle_tan`] for a hillslope `relief` tall.
    #[must_use]
    pub fn cycle_hold(&self, h: Gf, province: crate::strata::Province, relief: Gf) -> Gf {
        self.families[self.family_at(h, province)].cycle_tan(relief)
    }

    /// ★ THE LAYER at a height `h` over the sea (the contour bands, B195): its erodibility and the bed under it's, over the
    /// reference's, and its base and top over the sea in metres — `(k, k_under, base, top)`.
    #[must_use]
    pub fn layer(&self, h: Gf, province: crate::strata::Province) -> (Gf, Gf, Gf, Gf) {
        let steps = self.sea_steps + (h * Gf::from_i64(STEPS_PER_M)).to_i64_floor();
        let bed = vd_recipe::terrace::bed_of(
            self.datum,
            self.spacing_recip,
            vd_recipe::gi::Gi::new(steps << LENGTH_BITS),
        );
        let under = vd_recipe::gi::Gi::new(bed.raw() - 1);
        let at = |b: i64| {
            Gf::from_i64(self.datum_steps + b * self.spacing_steps - self.sea_steps)
                / Gf::from_i64(STEPS_PER_M)
        };
        (
            self.erodibility(bed, province),
            self.erodibility(under, province),
            at(bed.raw()),
            at(bed.raw() + 1),
        )
    }

    /// ★ THE ERODIBILITY a point at `h` over the sea erodes with in `province` (rulings B194, B202): its bed's rock's
    /// `(T_shale / T)²` over the solve's reference.
    #[must_use]
    pub fn erodibility_at(&self, h: Gf, province: crate::strata::Province) -> Gf {
        self.erodibility(self.bed_at(h), province)
    }

    /// ★ THE HOLD of a point at `h` over the sea in `province` (B206): the threshold `tan`, or — in a bed stronger than the bed
    /// under it, in a flat-lying stack (the shelf, the deep sediment: Perne's law is a horizontal stack's; the basement is
    /// massive, the folded belt dips) — Perne's `(K_under / K)^(1/(n − 1))·tan`, at most the rock mass's critical slope at the
    /// bed's thickness.
    #[must_use]
    pub fn hold(&self, h: Gf, province: crate::strata::Province, tan: Gf) -> Gf {
        // ★ The structure interim (B246): no bed at a fixed radius, so no hard bed's hold (a formation's is the column's).
        let flat = !self.structure
            && matches!(
                province,
                crate::strata::Province::FlatShelf | crate::strata::Province::DeepSediment
            );
        let (k, k_under, base, top) = self.layer(h, province);
        if !flat || k >= k_under {
            return tan;
        }
        (tan * (k_under / k).powf_fine(Gf::from_f64(1.0 / (JOINT_N - 1.0))))
            .lesser(self.rock.tan_at(top - base))
    }
}

/// ★ THE PASSES' BOUND ON THE RECORD'S COLUMNS (ruling B231: "the contact rule adopted with a bound high enough for the settle
/// law to end the passes"): MEASURED on the bench under the contact rule, 211–793 passes at 168007 and up to 2 000 at 5121968
/// (`docs/investigation/2026-11-11/fine_border_cure.md`); a guarantee of an end, never a law.
pub const STEADY_COLUMN_BOUND: usize = 2_000;

/// ★ WHAT A POINT'S ROCK IS READ FROM (the world move's S3): its 8 km node's province (every world stored before
/// generator 30, byte for byte as before), or its own column from the world's rock record ([`super::rock`]).
#[derive(Clone, Copy, Debug)]
pub enum PointGround<'a> {
    Province(crate::strata::Province),
    Column(&'a super::rock::PointColumn),
}

/// ★ EVERY POINT'S ROCK OVER A DOMAIN: the points' provinces, or their columns ([`PointGround`]).
#[derive(Clone, Debug)]
pub enum Grounds {
    Provinces(Vec<crate::strata::Province>),
    Columns(Vec<super::rock::PointColumn>),
}

impl Grounds {
    /// Point `p`'s rock.
    #[must_use]
    pub fn at(&self, p: usize) -> PointGround<'_> {
        match self {
            Grounds::Provinces(v) => PointGround::Province(v[p]),
            Grounds::Columns(v) => PointGround::Column(&v[p]),
        }
    }

    /// Whether the points read their own columns (the record's world).
    #[must_use]
    pub fn columns(&self) -> bool {
        matches!(self, Grounds::Columns(_))
    }
}

impl BedLaw {
    /// [`BedLaw::erodibility_at`] on a point's rock: its province's bed, or (S3) its column's formation at `h`.
    #[must_use]
    pub fn erodibility_on(&self, h: Gf, g: PointGround<'_>) -> Gf {
        match g {
            PointGround::Province(p) => self.erodibility_at(h, p),
            PointGround::Column(c) => c.erodibility_at(h),
        }
    }

    /// ★ [`BedLaw::erodibility_on`] over a window of `w` metres (ruling B354): a column's stretches inside it as one layer
    /// ([`super::rock::PointColumn::erodibility_over`]); a province's bed at `h` (the worlds before the record).
    #[must_use]
    pub fn erodibility_on_window(&self, h: Gf, g: PointGround<'_>, w: Gf) -> Gf {
        match g {
            PointGround::Province(p) => self.erodibility_at(h, p),
            PointGround::Column(c) => c.erodibility_over(h, w),
        }
    }

    /// [`BedLaw::family_at`] on a point's rock.
    #[must_use]
    pub fn family_on(&self, h: Gf, g: PointGround<'_>) -> usize {
        match g {
            PointGround::Province(p) => self.family_at(h, p),
            PointGround::Column(c) => c.family_at(h),
        }
    }

    /// [`BedLaw::cycle_hold`] on a point's rock.
    #[must_use]
    pub fn cycle_hold_on(&self, h: Gf, g: PointGround<'_>, relief: Gf) -> Gf {
        self.families[self.family_on(h, g)].cycle_tan(relief)
    }

    /// [`BedLaw::layer`] on a point's rock: `(k, k_under, base, top)`.
    #[must_use]
    pub fn layer_on(&self, h: Gf, g: PointGround<'_>) -> (Gf, Gf, Gf, Gf) {
        match g {
            PointGround::Province(p) => self.layer(h, p),
            PointGround::Column(c) => {
                let (k, under, base, top, _) = c.layer(h);
                (k, under, base, top)
            }
        }
    }

    /// [`BedLaw::hold`] on a point's rock: under a column (S3) the formation at `h` held at Perne's slope over the rock under
    /// it where it is stronger and lies flat (its fold bit clear), at most the rock mass's critical slope at its own
    /// thickness; the basement massive.
    #[must_use]
    pub fn hold_on(&self, h: Gf, g: PointGround<'_>, tan: Gf) -> Gf {
        match g {
            PointGround::Province(p) => self.hold(h, p, tan),
            PointGround::Column(c) => {
                let (k, k_under, base, top, flat) = c.layer(h);
                if !flat || k >= k_under {
                    return tan;
                }
                (tan * (k_under / k).powf_fine(Gf::from_f64(1.0 / (JOINT_N - 1.0))))
                    .lesser(self.rock.tan_at(top - base))
            }
        }
    }
}

/// ★ EACH POINT'S HILLSLOPE RELIEF (B209, B211; Schmidt & Montgomery 1995's ridge-to-valley relief): a point's
/// hillslope runs down its receivers to its FOOT, the first point its river law grades at the threshold `tan` or gentler (an
/// outlet, a point with no receiver); the relief is the highest point draining to that foot less the foot, on the heights `h`.
fn hillslope_relief(
    s: &Setup,
    t: &super::tree::Tree,
    q: &[Gf],
    h: &[Gf],
    tan: Gf,
    law: &BedLaw,
    grounds: &Grounds,
) -> Vec<Gf> {
    let n = h.len();
    let mut foot = vec![u32::MAX; n];
    for &c in &t.order {
        let c = c as usize;
        let r = t.recv[c];
        let k = law.erodibility_on(h[c], grounds.at(c));
        let fluvial = s.outlet[c] || r == NONE || river_slope(s.rate[c] / k, q[c]) <= tan;
        foot[c] = if fluvial { c as u32 } else { foot[r as usize] };
    }
    let mut top = h.to_vec();
    for c in 0..n {
        let f = foot[c];
        if f != u32::MAX {
            top[f as usize] = top[f as usize].greater(h[c]);
        }
    }
    (0..n)
        .map(|c| match foot[c] {
            u32::MAX => Gf::ZERO,
            f => top[f as usize] - h[f as usize],
        })
        .collect()
}

/// ★ THE STEADY FORM'S BENCH (ruling B229, bench only: why the 16 m solve does not settle): the switches a bench sets and
/// what each pass moved. The game's solve passes none ([`steady`]'s `bench` is `None`), and its bytes do not move.
#[derive(Clone, Debug, Default)]
pub struct SteadyBench {
    /// Build the drainage again only every this many passes (nought or one: every pass, the game's).
    pub rebuild_every: usize,
    /// The passes' bound in place of the solve's (nought: the solve's own).
    pub bound: usize,
    /// ★ THE CONTACT RULE (a candidate cure): a point's bed read at the height its own form gives it, not at its last
    /// height — walked up from its receiver's bed; where a bed's form falls back under that bed's base (a softer bed over a
    /// harder one), the point stands at their contact.
    pub contact: bool,
    /// ★ THE FULL STEP WHERE THE DRAINAGE HOLDS (a candidate cure): the half step only on points whose receiver changed at
    /// the last build; every other point takes its full form.
    pub full_where_kept: bool,
    /// ★ THE FINER DRAINAGE REFINES THE COARSER (ruling B231's candidate (a)): each point drains within its own coarser
    /// cell or into the cell its coarser cell drains to — the coarser points' receivers, filled by the level's solve
    /// (`fine::l2::solve_l2_traced`) when [`SteadyBench::refine_coarse`] is set.
    pub refine_coarse: bool,
    pub coarse_recv: Option<Vec<u32>>,
    /// ★ THE SOLVE'S BUFFER as a shift under the node (nought: the level's own); the raster stays the level's.
    pub buffer_shift: u32,
    /// Each pass's readings, filled by the solve.
    pub trace: Vec<PassTrace>,
    /// ★ THE CARVE'S LINKS (the rivers' design, B337: the channel list's measured size): when set, the 16 m solve
    /// (`fine::l2::solve_l2_traced`) fills [`SteadyBench::links`] with every link of its carve's drainage.
    pub want_links: bool,
    pub links: Vec<BenchLink>,
    /// The carve's tree's order (downstream first: accumulating walks it backwards), filled with [`SteadyBench::links`].
    pub order: Vec<u32>,
}

/// One link of the 16 m carve's drainage, read by the bench ([`SteadyBench::want_links`]): the point and its receiver (the
/// solve's indices), the point's cell, its discharge (m³ a body year), its link's width by the width law and its length
/// (metres), and its height (the bank the carve reads, metres over the ladder radius).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchLink {
    pub point: u32,
    pub recv: u32,
    pub cell: super::points::CellId,
    pub q_m3_yr: f64,
    pub width_m: f64,
    pub link_m: f64,
    pub bank_m: f64,
    /// The point's own water before accumulation (m³ a body year): its runoff over its area under `RIVERS_RUNOFF`, else its
    /// rain; the coarser rivers entering at the rim included.
    pub own_m3_yr: f64,
    /// The point's own area (m²), for the drainage area a channel head reads.
    pub area_m2: f64,
}

/// One pass of the steady form, read by the bench ([`SteadyBench`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassTrace {
    /// The settle law's reading: the largest move of a coarser cell's mean, metres.
    pub moved: f64,
    /// That cell's index among the coarser points.
    pub top_cell: usize,
    /// The largest and the RMS move of a point, metres.
    pub max_dh: f64,
    pub rms_dh: f64,
    /// The correlation of the points' moves with the last pass's (−1 a 2-cycle, +1 a drift).
    pub corr_prev: f64,
    /// Whether the drainage was built this pass, and how many points' receivers changed against the last build.
    pub rebuilt: bool,
    pub recv_changed: usize,
    /// The share of the squared moves on points whose receiver changed this pass, on points with no donor (crests), and on
    /// points whose bed changed.
    pub on_recv_changed: f64,
    pub on_crests: f64,
    pub on_bed_changed: f64,
    /// The points whose bed changed this pass, and the points standing at their hold or the threshold.
    pub bed_changed: usize,
    pub at_cap: usize,
    /// The point that moved most: its cell on its face's chart.
    pub top_point: (i32, i32),
}

/// ★ THE STEADY FORM, the 128 m level's own law (ruling B97): each pass builds the drainage from the last pass's heights
/// (the first from the drawn coarser ground), brings each point the water its tree carries, and stands each point over
/// its receiver by the joint law's slope for its rate and that water, never steeper than `tan`; from the second pass each
/// point moves HALF way to that form (the 128 m level's half step, B92). The passes stop when no coarser cell's mean
/// (over its `ncell` coarser points) moves more than `settle` metres, within `bound`. With a `soil` law each point takes
/// the gentler of the river law's slope and the soil law's (its area drained per unit of contour: the area through it
/// over the square root of its own). With `beds` each point erodes as its bed's rock and stands at most at its bed's own
/// hold ([`BedLaw::hold`], B206) — the soil law is not read there. Returns the heights, the passes and how many points the
/// soil law set in the last. A `bench` ([`SteadyBench`], ruling B229) sets the bench's switches and reads each pass.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn steady(
    s: &Setup,
    ncell: usize,
    tan: Gf,
    settle: Gf,
    bound: usize,
    soil: Option<&SoilLaw>,
    beds: Option<(&BedLaw, &Grounds)>,
    mut bench: Option<&mut SteadyBench>,
) -> (Vec<Gf>, usize, usize) {
    let cell_means = |h: &[Gf]| -> Vec<Gf> {
        let (mut sum, mut area) = (vec![Gf::ZERO; ncell], vec![Gf::ZERO; ncell]);
        for ((&c, &hp), &ap) in s.cell_of.iter().zip(h).zip(&s.geom.area) {
            if c != u32::MAX {
                sum[c as usize] += hp * ap;
                area[c as usize] += ap;
            }
        }
        (0..ncell)
            .map(|c| {
                if area[c] > Gf::ZERO {
                    sum[c] / area[c]
                } else {
                    Gf::ZERO
                }
            })
            .collect()
    };
    let mut h = s.base.clone();
    let mut last = cell_means(&h);
    // ★ THE ROCK LAW (B209, B211): each point's hold over a link, the mean slope of HyLands' failure cycle `(3β_c + φ)/4` for
    // the hillslope's relief read ONCE on the drawn coarser ground (never on the solve's own moving heights: no feedback).
    let cycle_cap: Option<Vec<Gf>> =
        beds.filter(|(law, _)| law.rock_by_kind)
            .map(|(law, grounds)| {
                let t0 = tree(&h, &s.outlet, &s.graph, &s.geom.len);
                let q0 = accumulate(&t0, &s.water);
                let relief = hillslope_relief(s, &t0, &q0, &h, tan, law, grounds);
                (0..h.len())
                    .map(|c| law.cycle_hold_on(h[c], grounds.at(c), relief[c]))
                    .collect()
            });
    // ★ THE CREEP BELOW THE CHANNEL HEAD (B253's bench, the game's by B276): the soil law of the project's one soil body, read
    // only on the beds path.
    let creep = (beds.is_some() && hillslope_bench() & HILLSLOPE_CREEP != 0).then_some(SoilLaw {
        kh_m2_yr: crate::soil::CREEP_KAPPA_M2_YR,
        rock_over_soil: crate::soil::ROCK_OVER_SOIL,
    });
    let creep_sc = Gf::from_f64(crate::soil::CREEP_CRITICAL_SLOPE);
    let basement_k = Gf::from_i64(i64::from(
        crate::strata::Province::CrystallineBasement.erodibility_q8(),
    )) / Gf::from_i64(256);
    let mut passes = 0usize;
    let mut on_soil = 0usize;
    // The bench's drainage rebuild (the game's: every pass) and its readings' memory.
    let rebuild_every = bench.as_ref().map_or(1, |b| b.rebuild_every.max(1));
    // THE CONTACT RULE (ruling B231) stays the bench's: on the record's columns MEASURED far past its price (the world move's
    // S3 at 168007: a median of 22 formations a point, 42 % of them under 2 m, walked at every pass; four 16 m tiles past
    // sixteen CPU-hours against today's four minutes, stopped), so the record's columns take today's form until a lawful
    // reading of the formations the 16 m solve cannot resolve is benched ([`STEADY_COLUMN_BOUND`] the bench's then).
    let on_columns = false;
    let contact = bench.as_ref().is_some_and(|b| b.contact);
    let full_where_kept = bench.as_ref().is_some_and(|b| b.full_where_kept);
    let mut kept: Vec<bool> = Vec::new();
    let mut last_recv: Option<Vec<u32>> = None;
    let one_step = Gf::ONE / Gf::from_i64(STEPS_PER_M);
    let bound = bench
        .as_ref()
        .and_then(|b| (b.bound > 0).then_some(b.bound))
        .unwrap_or(if on_columns {
            STEADY_COLUMN_BOUND
        } else {
            bound
        });
    let mut age = 0usize;
    let mut built: Option<(super::tree::Tree, Vec<Gf>)> = None;
    let mut prev_recv: Option<Vec<u32>> = None;
    let mut prev_dh: Option<Vec<Gf>> = None;
    for pass in 1..=bound {
        passes = pass;
        on_soil = 0;
        let rebuilt = built.is_none() || age >= rebuild_every;
        if rebuilt {
            let t = match bench.as_ref().and_then(|b| b.coarse_recv.as_ref()) {
                Some(cr) => {
                    let allowed = |c: usize, m: usize| {
                        let (a, b) = (s.cell_of[c], s.cell_of[m]);
                        a == b || (a != u32::MAX && cr.get(a as usize) == Some(&b))
                    };
                    super::tree::tree_within(&h, &s.outlet, &s.graph, &s.geom.len, &allowed)
                }
                None => tree(&h, &s.outlet, &s.graph, &s.geom.len),
            };
            let q = accumulate(&t, &s.water);
            built = Some((t, q));
            age = 0;
        }
        age += 1;
        let Some((t, q)) = built.as_ref() else {
            break;
        };
        if full_where_kept && rebuilt {
            kept = match &last_recv {
                Some(p) => p.iter().zip(&t.recv).map(|(a, b)| a == b).collect(),
                None => vec![false; h.len()],
            };
            last_recv = Some(t.recv.clone());
        }
        let half_at =
            |c: usize| pass > 1 && !(full_where_kept && kept.get(c).copied().unwrap_or(false));
        let before: Option<Vec<Gf>> = bench.as_ref().map(|_| h.clone());
        let mut at_cap = 0usize;
        // ★ THE CLIFF LAW (bench, B192): each point's bound by its hillslope's height on the last pass's heights.
        let per_width: Option<Vec<Gf>> = soil.or(creep.as_ref()).map(|_| {
            accumulate(t, &s.geom.area)
                .iter()
                .zip(&s.geom.area)
                .map(|(&a, &own)| a / own.sqrt())
                .collect()
        });
        for &c in &t.order {
            let c = c as usize;
            let r = t.recv[c];
            if s.outlet[c] || r == NONE {
                h[c] = s.base[c];
                continue;
            }
            // ★ THE BEDS (B202, B206): the point erodes as its bed at its last height, held at its bed's own hold.
            if let Some((law, grounds)) = beds {
                let ground = grounds.at(c);
                let k = law.erodibility_on(h[c], ground);
                let mut cap = law.hold_on(h[c], ground, tan);
                if let Some(cycle) = &cycle_cap {
                    cap = cap.greater(cycle[c]);
                }
                let river = river_slope(s.rate[c] / k, q[c]);
                at_cap += usize::from(river >= cap);
                let mut slope = river.lesser(cap);
                // ★ THE CREEP BELOW THE CHANNEL HEAD (the hillslope bench, B253): the gentler slope sets the point.
                if let (Some(law), Some(x)) = (&creep, &per_width) {
                    let e = s.rate[c] / basement_k;
                    let held = soil_slope(law, e, x[c], creep_sc);
                    if held < slope {
                        slope = held;
                        on_soil += 1;
                    }
                }
                let mut full = h[r as usize] + slope * t.link[c];
                if contact {
                    // The bed at the point's own new height: walked up from the receiver's.
                    let slope_in = |z: Gf| -> Gf {
                        let k = law.erodibility_on(z, ground);
                        let mut cap = law.hold_on(z, ground, tan);
                        if let Some(cycle) = &cycle_cap {
                            cap = cap.greater(cycle[c]);
                        }
                        river_slope(s.rate[c] / k, q[c]).lesser(cap)
                    };
                    let (hr, l) = (h[r as usize], t.link[c]);
                    let mut at = hr;
                    let mut z = hr + slope_in(at) * l;
                    full = loop {
                        let (_, _, _, top) = law.layer_on(at, ground);
                        if z < top {
                            break z;
                        }
                        let next = top + one_step;
                        let z2 = hr + slope_in(next) * l;
                        if z2 < top {
                            break top;
                        }
                        at = next;
                        z = z2;
                    };
                }
                h[c] = if half_at(c) {
                    (h[c] + full) * Gf::HALF
                } else {
                    full
                };
                continue;
            }
            let river = river_slope(s.rate[c], q[c]);
            at_cap += usize::from(river >= tan);
            let mut slope = river.lesser(tan);
            if let (Some(law), Some(x)) = (soil, &per_width) {
                let creep = soil_slope(law, s.rate[c], x[c], tan);
                if creep < slope {
                    slope = creep;
                    on_soil += 1;
                }
            }
            let full = h[r as usize] + slope * t.link[c];
            h[c] = if half_at(c) {
                (h[c] + full) * Gf::HALF
            } else {
                full
            };
        }
        let now = cell_means(&h);
        let (moved, top_cell) = now
            .iter()
            .zip(&last)
            .map(|(x, y)| (*x - *y).abs())
            .enumerate()
            .fold(
                (Gf::ZERO, 0usize),
                |(m, k), (i, d)| {
                    if d > m { (d, i) } else { (m, k) }
                },
            );
        last = now;
        if let (Some(b), Some(before)) = (bench.as_deref_mut(), before) {
            let dh: Vec<Gf> = h.iter().zip(&before).map(|(a, z)| *a - *z).collect();
            let sq: Vec<f64> = dh.iter().map(|d| (*d * *d).to_f64()).collect();
            let total: f64 = sq.iter().sum();
            let changed: Vec<bool> = match (&prev_recv, rebuilt) {
                (Some(p), true) => p.iter().zip(&t.recv).map(|(a, b)| a != b).collect(),
                _ => vec![false; h.len()],
            };
            let crest: Vec<bool> = (0..h.len()).map(|c| q[c] <= s.water[c]).collect();
            let bed: Vec<bool> = match beds {
                Some((law, _)) => (0..h.len())
                    .map(|c| law.bed_at(h[c]) != law.bed_at(before[c]))
                    .collect(),
                None => vec![false; h.len()],
            };
            let share = |on: &[bool]| -> f64 {
                sq.iter()
                    .zip(on)
                    .filter(|(_, o)| **o)
                    .map(|(v, _)| v)
                    .sum::<f64>()
                    / if total > 0.0 { total } else { 1.0 }
            };
            let corr_prev = prev_dh.as_ref().map_or(0.0, |p| {
                let (mut xy, mut xx, mut yy) = (0.0f64, 0.0f64, 0.0f64);
                for (a, z) in dh.iter().zip(p) {
                    let (a, z) = (a.to_f64(), z.to_f64());
                    xy += a * z;
                    xx += a * a;
                    yy += z * z;
                }
                let norm = (xx * yy).sqrt();
                if norm > 0.0 { xy / norm } else { 0.0 }
            });
            let top = (0..dh.len()).fold(0usize, |k, c| if sq[c] > sq[k] { c } else { k });
            b.trace.push(PassTrace {
                top_point: (s.cells[top].i, s.cells[top].j),
                moved: moved.to_f64(),
                top_cell,
                max_dh: dh
                    .iter()
                    .map(|d| d.abs().to_f64())
                    .fold(0.0, |m, v| if v > m { v } else { m }),
                rms_dh: (total / h.len().max(1) as f64).sqrt(),
                corr_prev,
                rebuilt,
                recv_changed: changed.iter().filter(|c| **c).count(),
                on_recv_changed: share(&changed),
                on_crests: share(&crest),
                on_bed_changed: share(&bed),
                bed_changed: bed.iter().filter(|c| **c).count(),
                at_cap,
            });
            if rebuilt {
                prev_recv = Some(t.recv.clone());
            }
            prev_dh = Some(dh);
        }
        // The settle law reads a pass that built its drainage (every pass in the game's solve; on a bench that keeps the
        // drainage, a pass on the last build's tree reads only that tree's own form).
        if moved <= settle && rebuilt {
            break;
        }
    }
    // ★ THE ROCK LAW (B209, B211): HyLands' certain-failure boundary between any two points, ONCE on the settled ground.
    // MEASURED (2026-11-07, stand 8791739): read every eight passes it never settled — each sweep cut the slopes the passes
    // between had rebuilt over it, 60–600 m at the coarser cells' means, whatever the passes; read once at the end the
    // passes settle as today's ground does, and a tile costs 18 s against 9 s today's.
    if cycle_cap.is_some()
        && let Some((law, grounds)) = beds
    {
        rock_envelope(s, &mut h, law, grounds);
    }
    (h, passes, on_soil)
}

/// ★ THE ROCK'S ENVELOPE (B209, B211; `docs/investigation/2026-11-07/hylands_port_sources.md`, HyLands' certain-failure
/// boundary read between any two points): on the settled ground every point stands at most `min_q [z(q) + R(d(p, q))]`,
/// `R` the tallest slope its rock family holds over a run (Culmann, [`CliffLaw::rise_over`]), each point's family read once
/// on the settled ground. Read in rounds ([`envelope_on`]) until a round lowers nothing: a point a weaker family lowered
/// is a lower foot for a stronger family's points beside it.
fn rock_envelope(s: &Setup, h: &mut [Gf], law: &BedLaw, grounds: &Grounds) {
    let family: Vec<usize> = (0..h.len())
        .map(|c| law.family_on(h[c], grounds.at(c)))
        .collect();
    envelope_on(&s.graph, &s.geom.len, &s.outlet, h, &family, &law.envelopes);
}

/// [`rock_envelope`] on a graph: each point of family `f` under `envelopes[f]`'s lines, the families weakest first and
/// each lowering its points before the next reads them, in rounds until one lowers nothing; an outlet never moves. `R` is
/// concave, so it is the lower envelope of its tangent lines `a_k + b_k·d`, and each line is ONE multi-source walk over
/// the graph (every point a source at its own height, each link costing `b_k` times its length). A family's first walk
/// starts from the points that lower a neighbour (a walk from any other point is never the shortest), each later one from
/// the points lowered since that family last read the ground (no other point's reach has changed). A point reads the
/// others through its neighbours, never its own height. Returns the rounds.
fn envelope_on(
    graph: &Graph,
    len: &[Gf],
    outlet: &[bool],
    h: &mut [Gf],
    family: &[usize],
    envelopes: &[Vec<(Gf, Gf)>; 3],
) -> usize {
    let n = h.len();
    let mm = |x: Gf| (x * Gf::from_i64(1_000)).to_i64_floor();
    // When each point was last lowered and when each family last read the ground (0: never), in family readings.
    let mut lowered_at = vec![0u32; n];
    let mut read_at = [0u32; 3];
    let mut reading = 0u32;
    let mut rounds = 0usize;
    loop {
        rounds += 1;
        let mut lowered = 0usize;
        for (f, lines) in envelopes.iter().enumerate() {
            if !family.contains(&f) {
                continue;
            }
            reading += 1;
            let z: Vec<i64> = h.iter().map(|&v| mm(v)).collect();
            let since = read_at[f];
            let mut bound = vec![i64::MAX; n];
            for &(a, b) in lines {
                let mut best = z.clone();
                let mut heap: std::collections::BinaryHeap<std::cmp::Reverse<(i64, u32)>> =
                    std::collections::BinaryHeap::new();
                for c in 0..n {
                    let seed = if since == 0 {
                        let (from, to) = (graph.start[c] as usize, graph.start[c + 1] as usize);
                        graph.adj[from..to]
                            .iter()
                            .zip(&len[from..to])
                            .any(|(&m, &l)| z[c] + mm(b * l) < z[m as usize])
                    } else {
                        lowered_at[c] > since
                    };
                    if seed {
                        heap.push(std::cmp::Reverse((z[c], c as u32)));
                    }
                }
                if heap.is_empty() {
                    continue;
                }
                while let Some(std::cmp::Reverse((d, c))) = heap.pop() {
                    let c = c as usize;
                    if d > best[c] {
                        continue;
                    }
                    let (from, to) = (graph.start[c] as usize, graph.start[c + 1] as usize);
                    for (&m, &l) in graph.adj[from..to].iter().zip(&len[from..to]) {
                        let m = m as usize;
                        let nd = d + mm(b * l);
                        if nd < best[m] {
                            best[m] = nd;
                            heap.push(std::cmp::Reverse((nd, m as u32)));
                        }
                    }
                }
                let am = mm(a);
                for c in 0..n {
                    if family[c] != f {
                        continue;
                    }
                    let (from, to) = (graph.start[c] as usize, graph.start[c + 1] as usize);
                    for (&m, &l) in graph.adj[from..to].iter().zip(&len[from..to]) {
                        bound[c] = bound[c].min(am + best[m as usize] + mm(b * l));
                    }
                }
            }
            read_at[f] = reading;
            for c in 0..n {
                if family[c] == f && !outlet[c] && bound[c] < z[c] {
                    h[c] = Gf::from_i64(bound[c]) / Gf::from_i64(1_000);
                    lowered_at[c] = reading;
                    lowered += 1;
                }
            }
        }
        if lowered == 0 {
            return rounds;
        }
    }
}

/// ★ THE RASTER IN B96's FORM over `(ri0, rj0, rside)` (cells of the level's rung, `n` a face edge, `down` rungs under the
/// coarser cell): the law's heights `h` read at each cell's centre by the walk's weights, beside the drawn coarser ground
/// by `drawn_at`; the law's raster less its own coarser version (the box means over each coarser cell, read back by the
/// same Catmull-Rom between the cells' centres) added to the drawn ground. Returns each cell's height in metres over the
/// sea (`None` off the faces), and the detail's sizes. `None` where a cell cannot be located or its drawn ground is not
/// held.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn raster(
    s: &Setup,
    h: &[Gf],
    face: Face,
    n: i32,
    down: u32,
    (ri0, rj0, rside): (i32, i32, i32),
    drawn_at: &dyn Fn(&CellId) -> Option<Gf>,
) -> Option<(Vec<Option<Gf>>, Vec<Gf>)> {
    raster_carved(s, h, face, n, down, (ri0, rj0, rside), drawn_at, None).map(|r| (r.0, r.1))
}

/// A cell's carve in the law's raster: from its triangle, its direction and its law height ([`super::carve::carve_cell`]).
pub(crate) type CarveAt<'a> = &'a dyn Fn([u32; 3], &Dir, Gf) -> super::carve::Carve;

/// [`raster`] with THE RIVER CARVE in the law's raster (slice W2; the one-volume revision §3.5): each cell's law height
/// carved by `carve` before the detail is taken, so a channel narrower than the coarser cell arrives in the drawn ground as
/// detail; its bank moves by the cell's own offset (the drawn ground less the law's coarser version). Returns the heights,
/// the detail's sizes, each cell's carved river's bank (metres over the sea) and each cell's narrower rivers' share.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn raster_carved(
    s: &Setup,
    h: &[Gf],
    face: Face,
    n: i32,
    down: u32,
    (ri0, rj0, rside): (i32, i32, i32),
    drawn_at: &dyn Fn(&CellId) -> Option<Gf>,
    carve: Option<CarveAt<'_>>,
) -> Option<(Vec<Option<Gf>>, Vec<Gf>, Vec<Option<Gf>>, Vec<Gf>)> {
    let rs = rside as usize;
    let mut bank_law: Vec<Option<Gf>> = Vec::with_capacity(rs * rs);
    let mut share: Vec<Gf> = Vec::with_capacity(rs * rs);
    let inv_n = vd_recipe::bend::inv_n_of(n as u32);
    let mut law: Vec<Option<Gf>> = Vec::with_capacity(rs * rs);
    let mut curve: Vec<Option<Gf>> = Vec::with_capacity(rs * rs);
    let mut row_from = 0u32;
    for bj in 0..rside {
        let mut from = row_from;
        for ai in 0..rside {
            let Some(c) = chart_cell(face, ri0 + ai, rj0 + bj, n) else {
                law.push(None);
                curve.push(None);
                bank_law.push(None);
                share.push(Gf::ZERO);
                continue;
            };
            let qd = vd_recipe::bend::direction(i32::from(c.face), c.i, c.j, inv_n);
            let (tri, w) = locate(&s.dirs, &s.graph, from, &qd)?;
            let v = s.graph.tris[tri as usize];
            let lz = w[0] * h[v[0] as usize] + w[1] * h[v[1] as usize] + w[2] * h[v[2] as usize];
            match carve {
                Some(at) => {
                    let cv = at(v, &qd, lz);
                    law.push(Some(cv.z));
                    bank_law.push(cv.bank);
                    share.push(cv.share);
                }
                None => {
                    law.push(Some(lz));
                    bank_law.push(None);
                    share.push(Gf::ZERO);
                }
            }
            curve.push(Some(drawn_at(&c)?));
            if ai == 0 {
                row_from = tri;
            }
            from = tri;
        }
    }
    // ★ THE DETAIL (ruling B96): today's drawn coarser ground plus the law's detail finer than the coarser cell — the
    // law's raster less its own coarser version, made exactly as today's curve is made from its samples (the box means
    // over each coarser cell, read back by the same Catmull-Rom between the cells' centres).
    let k = 1usize << down;
    let mb = rs >> down;
    let mut means = vec![Gf::ZERO; mb * mb];
    for by in 0..mb {
        for bx in 0..mb {
            let (mut sum, mut cnt) = (Gf::ZERO, 0i64);
            for y in by * k..(by + 1) * k {
                for x in bx * k..(bx + 1) * k {
                    if let Some(z) = law[y * rs + x] {
                        sum += z;
                        cnt += 1;
                    }
                }
            }
            means[by * mb + bx] = if cnt > 0 {
                sum / Gf::from_i64(cnt)
            } else {
                Gf::ZERO
            };
        }
    }
    // The Catmull-Rom weights at the fraction `t` (Catmull & Rom 1974, the kernel the fine read draws with).
    let cr = |t: Gf| -> [Gf; 4] {
        let (t2, t3) = (t * t, t * t * t);
        [
            (Gf::TWO * t2 - t3 - t) * Gf::HALF,
            (Gf::from_i64(3) * t3 - Gf::from_i64(5) * t2 + Gf::TWO) * Gf::HALF,
            (Gf::from_i64(4) * t2 - Gf::from_i64(3) * t3 + t) * Gf::HALF,
            (t3 - t2) * Gf::HALF,
        ]
    };
    // A cell's place among the coarser cells' centres: `(x + ½ − k/2) / k`, its whole part and its fraction.
    let place = |x: usize| -> (i64, Gf) {
        let u = (Gf::from_i64(x as i64) + Gf::HALF - Gf::from_i64((k >> 1) as i64))
            / Gf::from_i64(k as i64);
        let i = u.floor();
        (i.to_i64_floor(), u - i)
    };
    let clampm = |i: i64| i.clamp(0, mb as i64 - 1) as usize;
    let (mut out, mut detail) = (Vec::with_capacity(rs * rs), Vec::new());
    let mut bank: Vec<Option<Gf>> = Vec::with_capacity(rs * rs);
    for y in 0..rs {
        let (iy, ty) = place(y);
        let wy = cr(ty);
        for x in 0..rs {
            let (Some(lz), Some(cz)) = (law[y * rs + x], curve[y * rs + x]) else {
                out.push(None);
                bank.push(None);
                continue;
            };
            let (ix, tx) = place(x);
            let wx = cr(tx);
            let mut low = Gf::ZERO;
            for (dy, &wyv) in wy.iter().enumerate() {
                for (dx, &wxv) in wx.iter().enumerate() {
                    low += wyv
                        * wxv
                        * means[clampm(iy + dy as i64 - 1) * mb + clampm(ix + dx as i64 - 1)];
                }
            }
            let d = lz - low;
            detail.push(d.abs());
            out.push(Some(cz + d));
            bank.push(bank_law[y * rs + x].map(|b| cz + b - low));
        }
    }
    detail.sort_by(|a, b| a.partial_cmp(b).unwrap_or(core::cmp::Ordering::Equal));
    Some((out, detail, bank, share))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Earth's standard gravity, the back-calculations' own.
    const G_EARTH: f64 = 9.81;

    /// Schmidt & Montgomery 1995's two sedimentary envelopes, each with its own unit weight: their worked heights
    /// (`cliff_law_sources.md`, item 1) read back by the law's table — Santa Cruz (60 kPa, 20°, 20 kN/m³) stands 190 m
    /// at 35° and 17 m vertical, Chuckanut (150 kPa, 21°, 25 kN/m³) 433 m at 35°.
    #[test]
    fn the_cliff_law_reads_the_published_heights_back() {
        let tan35 = 0.700_207_538;
        let santa_cruz = CliffLaw::new(
            60.0e3,
            0.342_020_143,
            0.939_692_621,
            20.0e3 / G_EARTH,
            G_EARTH,
        );
        assert!(
            (santa_cruz.vertical_m.to_f64() - 17.0).abs() < 0.5,
            "{}",
            santa_cruz.vertical_m.to_f64()
        );
        let t = santa_cruz.tan_at(Gf::from_f64(190.0)).to_f64();
        assert!((t / tan35 - 1.0).abs() < 0.02, "{t}");
        let chuckanut = CliffLaw::new(
            150.0e3,
            0.358_367_950,
            0.933_580_426,
            25.0e3 / G_EARTH,
            G_EARTH,
        );
        let t = chuckanut.tan_at(Gf::from_f64(433.0)).to_f64();
        assert!((t / tan35 - 1.0).abs() < 0.02, "{t}");
        // A taller slope lies gentler, down toward the rock mass's friction; a shorter one stands steeper.
        let tall = santa_cruz.tan_at(Gf::from_f64(1_252.0)).to_f64();
        assert!((tall - 0.466_307_658).abs() < 0.01, "{tall}");
        assert!(santa_cruz.tan_at(Gf::from_f64(85.0)).to_f64() > 0.99);
        // Under the vertical wall's height the law bounds nothing; past its table's top (100 km) it holds the top's tangent,
        // a few per cent over the friction's `tan 20° = 0.364` (reached only at no end).
        assert_eq!(santa_cruz.tan_at(Gf::from_f64(10.0)).to_f64(), f64::MAX);
        let top = santa_cruz.tan_at(Gf::from_f64(1.0e6)).to_f64();
        assert!(top > 0.364 && top < 0.38, "{top}");
    }

    /// ★ THE BEDS (B194): the home planet's beds stand one spacing apart (138 m), each one's erodibility its rock's
    /// `(T_shale / T)²` — shale's one, the province's others under it — and the bed over a bed's top is the next one.
    #[test]
    fn a_bed_law_reads_each_beds_rock_and_its_bounds() {
        use crate::strata::{Province, Stratum, tensile_strength_mpa};
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let rocks = Province::FlatShelf.rocks();
        let allowed: Vec<f64> = rocks
            .iter()
            .map(|&r| {
                let t = f64::from(tensile_strength_mpa(Stratum::Shale))
                    / f64::from(tensile_strength_mpa(r));
                t * t
            })
            .collect();
        for h in [-500.0, -1.0, 0.0, 137.0, 600.0, 2_900.0] {
            let (k, k_under, base, top) = law.layer(Gf::from_f64(h), Province::FlatShelf);
            let (base, top) = (base.to_f64(), top.to_f64());
            assert!((top - base - 138.0).abs() < 1e-6, "{base} {top}");
            assert!(base <= h && h < top, "{h} in [{base}, {top})");
            for kk in [k, k_under] {
                assert!(
                    allowed.iter().any(|a| (a - kk.to_f64()).abs() < 1e-9),
                    "{}",
                    kk.to_f64()
                );
            }
            assert_eq!(
                law.erodibility_at(Gf::from_f64(h), Province::FlatShelf)
                    .to_f64(),
                k.to_f64()
            );
            // The bed over this one starts at its top, and reads this one as the bed under it.
            let (_, k_next_under, next_base, _) =
                law.layer(Gf::from_f64(top + 1.0), Province::FlatShelf);
            assert_eq!(next_base.to_f64(), top);
            assert_eq!(k_next_under.to_f64(), k.to_f64());
        }
    }

    /// ★ THE HARD BEDS' HOLD (B206): on the home planet's beds, a bed stronger than the one under it in a flat-lying stack
    /// holds at Perne's slope over the threshold, at most the rock mass's critical slope at its 138 m — every other bed, and
    /// every bed of the massive basement, at the threshold.
    #[test]
    fn a_hard_bed_holds_at_pernes_slope_under_the_rock_mass() {
        use crate::strata::Province;
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let rock = CliffLaw::of_rock_mass(body.facts.gravity_mm_s2);
        let tan = Gf::from_f64(0.700_207_538);
        let (mut hard, mut level, mut bound) = (0usize, 0usize, [0usize; 2]);
        for b in -60..60 {
            let h = Gf::from_f64(f64::from(b) * 69.0);
            let (k, k_under, base, top) = law.layer(h, Province::FlatShelf);
            let hold = law.hold(h, Province::FlatShelf, tan);
            assert_eq!(
                law.hold(h, Province::CrystallineBasement, tan).to_f64(),
                tan.to_f64()
            );
            assert!(law.hold(h, Province::DeepSediment, tan) >= tan);
            if k < k_under {
                let perne = tan * (k_under / k).powf_fine(Gf::from_f64(1.0 / (JOINT_N - 1.0)));
                let culmann = rock.tan_at(top - base);
                assert_eq!(hold.to_f64(), perne.lesser(culmann).to_f64());
                // A 138 m bed of the rock mass stands at about 49° (tan 47.5°–50.5°): it binds a strong bed over shale
                // (Perne's 59–66°), a bed little stronger than the one under it stands at Perne's own (limestone over
                // sandstone, 43°).
                assert!(
                    culmann.to_f64() > 1.091 && culmann.to_f64() < 1.214,
                    "{}",
                    culmann.to_f64()
                );
                bound[usize::from(perne > culmann)] += 1;
                hard += 1;
            } else {
                assert_eq!(hold.to_f64(), tan.to_f64());
                level += 1;
            }
        }
        assert!(hard > 0 && level > 0, "{hard} {level}");
        assert!(bound[0] > 0 && bound[1] > 0, "{bound:?}");
    }

    /// ★ THE MEAN OF TWO ANGLES (B209): the bisector by unit vectors — 0° and 90° give 45°, 0° and 45° give 22.5°, two equal
    /// angles their own.
    #[test]
    fn the_mean_angle_is_the_bisector() {
        assert!((mean_angle_tan(Gf::ZERO, Gf::from_f64(1.0e7)).to_f64() - 1.0).abs() < 1e-6);
        assert!((mean_angle_tan(Gf::ZERO, Gf::ONE).to_f64() - 0.414_213_562).abs() < 1e-6);
        assert!((mean_angle_tan(Gf::ONE, Gf::ONE).to_f64() - 1.0).abs() < 1e-6);
        // Two vertical angles stay vertical.
        assert!(mean_angle_tan(Gf::from_f64(1.0e7), Gf::from_f64(1.0e7)) >= Gf::from_f64(1.0e6));
    }

    /// ★ THE FAILURE CYCLE'S MEAN SLOPE (B209) of the crystalline family: under its vertical wall's height `(3·90° + 23°)/4`
    /// (73.25°, tan 3.32); a 150 m slope between its failure plane and Culmann's angle; a tall one toward the friction.
    #[test]
    fn the_failure_cycle_lies_between_its_plane_and_culmann() {
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let b = &law.families[2];
        let short = b.cycle_tan(Gf::from_f64(10.0)).to_f64();
        assert!(short > 3.2 && short < 3.46, "{short}");
        let tan_phi = b.friction.0 / b.friction.1;
        for h in [150.0, 500.0, 2_000.0] {
            let beta = b.tan_at(Gf::from_f64(h));
            let plane = mean_angle_tan(beta, tan_phi);
            let cycle = b.cycle_tan(Gf::from_f64(h));
            assert!(
                cycle > plane && cycle < beta,
                "{h}: {} {} {}",
                plane.to_f64(),
                cycle.to_f64(),
                beta.to_f64()
            );
        }
    }

    /// ★ THE ENVELOPE's LINES (B209): their lower envelope stays over the rise curve and within 5 % of it on every family.
    #[test]
    fn the_envelope_lines_follow_the_rise() {
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        for (f, lines) in law.envelopes.iter().enumerate() {
            for run in [1.0, 16.0, 64.0, 300.0, 1_500.0, 8_000.0] {
                let r = Gf::from_f64(run);
                let rise = law.families[f].rise_over(r).to_f64();
                let line = lines
                    .iter()
                    .map(|&(a, b)| (a + b * r).to_f64())
                    .fold(f64::MAX, |m, x| if x < m { x } else { m });
                assert!(
                    line >= rise * 0.999 && line <= rise * 1.05,
                    "family {f} run {run}: {line} against {rise}"
                );
            }
        }
    }

    /// ★ THE ENVELOPE (B209) on a line of five points 16 m apart: a 300 m spike of crystalline rock comes down to the tallest
    /// slope its rock holds over 16 m (over the vertical wall's 62 m, under 90 m); the ground beside it and an outlet stay.
    #[test]
    fn the_envelope_lowers_a_spike_to_its_rocks_rise() {
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let graph = Graph {
            tris: Vec::new(),
            tri_n: Vec::new(),
            start: vec![0, 1, 3, 5, 7, 8],
            adj: vec![1, 0, 2, 1, 3, 2, 4, 3],
        };
        let len = vec![Gf::from_f64(16.0); 8];
        let outlet = [true, false, false, false, false];
        let mut h: Vec<Gf> = [500.0, 0.0, 300.0, 0.0, 0.0]
            .iter()
            .map(|&v| Gf::from_f64(v))
            .collect();
        envelope_on(&graph, &len, &outlet, &mut h, &[2; 5], &law.envelopes);
        let spike = h[2].to_f64();
        assert!(spike > 62.0 && spike < 90.0, "{spike}");
        assert_eq!(h[0].to_f64(), 500.0);
        assert_eq!(h[3].to_f64(), 0.0);
        // A weak family's spike comes lower than a strong one's.
        let mut weak: Vec<Gf> = [0.0, 0.0, 300.0, 0.0, 0.0]
            .iter()
            .map(|&v| Gf::from_f64(v))
            .collect();
        envelope_on(
            &graph,
            &len,
            &[false; 5],
            &mut weak,
            &[0; 5],
            &law.envelopes,
        );
        assert!(weak[2].to_f64() < spike);
    }

    /// ★ THE ENVELOPE's ROUNDS (B211) on a line of twelve points 16 m apart: an outlet, ten points of a weak bed and one of a
    /// strong bed, all 1 km over it. The weak bed lowered is the strong point's lower foot in the same round (the families
    /// weakest first): the strong point stands under the strong rock's rise from its weak neighbour, far below its rise from
    /// the outlet alone; the second round lowers nothing.
    #[test]
    fn a_weak_bed_lowered_is_a_strong_beds_foot_in_one_round() {
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let n = 12usize;
        let mut start = vec![0u32];
        let mut adj = Vec::new();
        for c in 0..n {
            if c > 0 {
                adj.push(c as u32 - 1);
            }
            if c + 1 < n {
                adj.push(c as u32 + 1);
            }
            start.push(adj.len() as u32);
        }
        let graph = Graph {
            tris: Vec::new(),
            tri_n: Vec::new(),
            start,
            adj,
        };
        let len = vec![Gf::from_f64(16.0); 2 * (n - 1)];
        let mut h = vec![Gf::from_f64(1_000.0); n];
        h[0] = Gf::ZERO;
        let mut outlet = vec![false; n];
        outlet[0] = true;
        let mut family = vec![0usize; n];
        family[0] = 2;
        family[n - 1] = 2;
        let rounds = envelope_on(&graph, &len, &outlet, &mut h, &family, &law.envelopes);
        assert_eq!(rounds, 2);
        let rise = |f: usize, run: f64| law.families[f].rise_over(Gf::from_f64(run)).to_f64();
        let (weak, strong) = (h[n - 2].to_f64(), h[n - 1].to_f64());
        assert!(weak <= rise(0, 160.0) * 1.05, "{weak}");
        assert!(
            strong <= weak + rise(2, 16.0) * 1.05,
            "{strong} over {weak}"
        );
        assert!(
            strong < rise(2, 176.0),
            "{strong} against {}",
            rise(2, 176.0)
        );
    }

    /// ★ THE ROCK'S HOLD (B211) on the home planet's beds: each bed's family by its rock, and a short hillslope of any family
    /// held steeper than the soil's 35°.
    #[test]
    fn a_bed_reads_its_rock_family_and_its_cycle_hold() {
        use crate::strata::Province;
        let body = crate::home::home_planet();
        let law = BedLaw::new(&body, 0);
        let mut seen = [false; 3];
        for b in -40..40 {
            let h = Gf::from_f64(f64::from(b) * 69.0);
            for province in [Province::FlatShelf, Province::CrystallineBasement] {
                let f = law.family_at(h, province);
                seen[f] = true;
                assert!(
                    law.cycle_hold(h, province, Gf::from_f64(20.0)) > Gf::from_f64(0.700_207_538)
                );
            }
        }
        assert_eq!(seen, [true, true, true]);
        // ★ The drawing's readers (B220 step three): each bed's rock is its slot's of the province's four, and the frame
        // puts a height inside its own bed.
        let (datum, spacing) = law.bed_frame_m();
        let r0 = body.radius_steps.raw() as f64 / STEPS_PER_M as f64;
        for b in -40..40 {
            let h = f64::from(b) * 69.0 + 1.0;
            let bed = law.bed_at(Gf::from_f64(h));
            assert_eq!(bed.raw(), ((r0 + h - datum) / spacing).floor() as i64);
            for province in [Province::FlatShelf, Province::FoldedBelt] {
                assert_eq!(
                    law.rock_at(Gf::from_f64(h), province),
                    province.rocks()[law.slot(bed)]
                );
            }
        }
    }

    /// ★ THE STRUCTURE INTERIM (ruling B246): no bed at a fixed radius — a basement province reads its one massive rock at
    /// every height (granite on the shield, basalt on the rift), a layered one erodes as its stack's harmonic mean with the
    /// interbedded stack's family and holds no hard bed; nothing a point reads changes with its height. Off, today's beds.
    #[test]
    fn the_structure_interim_reads_no_bed_at_any_height() {
        use crate::strata::{Province, Stratum};
        let body = crate::home::home_planet();
        // (Setting the process-wide switch OFF changes nothing another test reads; ON is never set in the tests.)
        set_structure_bench(false);
        assert!(!structure_bench());
        let today = BedLaw::new(&body, 0);
        assert!(
            !today.structure,
            "the bench switch is off unless a host sets it"
        );
        let mut law = BedLaw::new(&body, 0);
        law.structure = true;
        let tan = Gf::from_f64(0.700_207_538);
        for province in Province::ALL {
            let k0 = law.erodibility_at(Gf::ZERO, province);
            let f0 = law.family_at(Gf::ZERO, province);
            let mut today_ks = std::collections::BTreeSet::new();
            for b in -60..60 {
                let h = Gf::from_f64(f64::from(b) * 47.0 + 3.0);
                assert_eq!(law.erodibility_at(h, province), k0, "{province:?} at {b}");
                assert_eq!(law.family_at(h, province), f0, "{province:?} at {b}");
                assert_eq!(law.hold(h, province, tan), tan, "{province:?} at {b}");
                today_ks.insert(today.erodibility_at(h, province).to_f64().to_bits());
            }
            match province.massive_rock() {
                Some(rock) => {
                    assert_eq!(law.rock_at(Gf::from_f64(1_234.0), province), rock);
                    assert_eq!(f0, 2, "a basement is crystalline");
                    let t = f64::from(crate::strata::tensile_strength_mpa(rock));
                    assert!((k0.to_f64() - (3.0 / t) * (3.0 / t)).abs() < 1e-9);
                }
                None => {
                    assert_eq!(
                        f0, STACK_FAMILY,
                        "a layered stack is Chuckanut's interbedded family"
                    );
                    // The harmonic mean of `(T_shale / T)²` over the stack: B203's own `erodibility_q8` over 256.
                    let want = f64::from(province.erodibility_q8()) / 256.0;
                    assert!(
                        (k0.to_f64() - want).abs() < 4.0 / 256.0,
                        "{province:?} {k0:?} {want}"
                    );
                }
            }
            // Today's beds give a layered or a mixed province more than one erodibility over the heights.
            if province != Province::RiftBasalt {
                assert!(today_ks.len() > 1, "{province:?}");
            }
        }
        assert_eq!(
            Province::CrystallineBasement.massive_rock(),
            Some(Stratum::Granite)
        );
    }

    /// ★ THE ROCK MASS (B206) on a body's own gravity: Chuckanut's envelope (35 m vertical, 433 m at 35° on Earth's
    /// 9.81 m/s²) read on the home planet's 9.818 m/s².
    #[test]
    fn the_rock_mass_is_chuckanuts_on_the_bodys_gravity() {
        let home = CliffLaw::of_rock_mass(9_818);
        let scale = G_EARTH / 9.818;
        assert!(
            (home.vertical_m.to_f64() - 35.0 * scale).abs() < 0.6,
            "{}",
            home.vertical_m.to_f64()
        );
        let t = home.tan_at(Gf::from_f64(433.0 * scale)).to_f64();
        assert!((t / 0.700_207_538 - 1.0).abs() < 0.02, "{t}");
    }

    /// The same rock on a body of a third of Earth's gravity holds three times the height at every angle.
    #[test]
    fn the_cliff_law_moves_with_the_bodys_gravity() {
        let earth = CliffLaw::new(
            60.0e3,
            0.342_020_143,
            0.939_692_621,
            20.0e3 / G_EARTH,
            G_EARTH,
        );
        let light = CliffLaw::new(
            60.0e3,
            0.342_020_143,
            0.939_692_621,
            20.0e3 / G_EARTH,
            G_EARTH / 3.0,
        );
        assert!((light.vertical_m.to_f64() / earth.vertical_m.to_f64() - 3.0).abs() < 1e-6);
        let (a, b) = (
            earth.tan_at(Gf::from_f64(190.0)),
            light.tan_at(Gf::from_f64(570.0)),
        );
        assert!(
            (a.to_f64() / b.to_f64() - 1.0).abs() < 1e-3,
            "{} {}",
            a.to_f64(),
            b.to_f64()
        );
    }
}
