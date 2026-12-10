//! ★ THE 128 m LEVEL'S SOLVE (B1 (d); the way-in design revision 4 §3.2–§3.4; rulings B80, B82, B84).
//!
//! A TILE is 8 × 8 macro nodes of a face; its DOMAIN adds a buffer of two nodes each side (the measured seam rule). On
//! the domain's hashed Poisson-disk points ([`super::points`]) and their spherical Delaunay graph ([`super::delaunay`])
//! the joint law's STEADY STATE is solved: each point stands over its receiver by `min(S, S_c)·L`, `S = (U/(K·Q))^(1/n)`
//! (Adams et al. 2020, `n` = 2.2), `Q` its rain over the area that drains through it, `S_c` = tan 35° (B82: Burbank et
//! al. 1996). Each node's `U/K` is solved by B80's rounds so the law's mean meets the node's own row: the same law first
//! on points four times further apart (the coarse start), then three rounds at this level, each round's tree passes
//! stopped when no node's mean moves more than 5 m, each round taking HALF the logarithm of `(row/mean)^n` (no clamp,
//! B23). No correction follows (B84): the swap to the rows is measured under a pixel at its switch.
//!
//! **The rim.** The domain is closed except where the macro world's own rivers cross it: a link from a node inside to
//! its receiver outside leaves at the domain point nearest the link's midpoint, at the LOWER of the two nodes' rows (a
//! property of the link, the same for the tiles on both sides) — under the game's rule at its BED under that row
//! ([`exits_at_bed`], ruling B94 item 1); a link from a node outside to a receiver inside hands the
//! outside node's whole discharge to the point nearest its midpoint. Every point over the sea's level of the smooth
//! macro surface below 0 m is the sea, an outlet at that surface.
//!
//! **Example.** The tile of nodes (3, 184 … 191, 552 … 559) on the home planet's belt: about 605 000 points, its 8 km
//! rivers' exits and entries found from their links, the coarse start and three rounds, then 640 × 640 heights in
//! quarter metres — the tile and half its buffer — the same on any host.

use super::delaunay::{Dir, Graph, NONE, chord2, triangulate};
use super::geometry::{Geometry, geometry, locate};
use super::points::{CellId, Level, chart_cell, domain_points_on};
use super::tree::{Tree, accumulate, tree};
use crate::artifact::{Artifact, RECEIVER_NONE, RECEIVER_SLOT_MASK, node_at, sample_z};
use crate::body::{BodyDefinition, TAN_REPOSE};
use crate::gf::Gf;
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::solve::{JOINT_K_LP, JOINT_N};
use crate::units::{LENGTH_BITS, STEPS_PER_M};
use std::collections::BTreeMap;
use vd_seed::bend::Face;

/// The level's rung (the rung-7 cell: 128 m on the home planet).
pub const L1_RUNG: u8 = 7;
/// The coarse start's rung: points four times further apart.
pub const COARSE_RUNG: u8 = L1_RUNG + 2;
/// A tile's side in macro nodes.
pub const TILE_NODES: i32 = 8;
/// The buffer each side, in macro nodes (B0 step 2b: one node let a cut run along a valley the halves placed apart).
pub const BUFFER_NODES: i32 = 2;
/// The rounds of the coarse start (each rebuilding its drainage every pass, B0 step 3).
pub const COARSE_ROUNDS: usize = 10;
/// A coarse round's passes at most, and the mean's move under which a round or a pass stops (metres).
pub const MAX_PASSES: usize = 60;
pub const SETTLE_M: f64 = 5.0;
/// ★ THE FINE ROUNDS' BOUND (ruling B92): this level's rounds stop by the settle law ([`SETTLE_M`]); the bound only
/// guarantees an end, and it is the old method's own pass budget for this level (three rounds of [`MAX_PASSES`]), so
/// the rounds are never slower than the method they replaced. MEASURED: three tiles beside the home berth settled at 78,
/// 78 and 132 rounds with the drainage rebuilt every [`REBUILD_ROUNDS`] rounds.
pub const FINE_ROUND_BOUND: usize = 3 * MAX_PASSES;
/// ★ THE DRAINAGE'S REBUILD (ruling B92 amended, 2026-10-13): this level's drainage is built again from the heights after
/// every `REBUILD_ROUNDS` rounds. MEASURED (the bench's census, three tiles beside the berth, the same start): built only
/// ONCE, the two sides of a divide grew apart with no capture to join them — 1.0–1.7 % of the links over 63°, peaks of
/// 11.5–24.4 km (the owner saw the walls and a spire in the window); rebuilt after every round, the rounds settled on one
/// tile of three; rebuilt after every second round they settled on all three, with 0.02–0.05 % of the links over 63°
/// and peaks of 4.7–5.6 km (the method before B92: 0.0003–0.012 %, 5.5–6.5 km, never settled).
pub const REBUILD_ROUNDS: usize = 2;
/// The Gaussian read's width and reach, in nodes (the same weight in every direction; a node enters or leaves the
/// window only at a weight of 4·10⁻⁶).
pub const READ_SIGMA: f64 = 0.7;
pub const READ_REACH: f64 = 3.5 * READ_SIGMA;
/// The rounds' first rise over `K` for land and for the sea (the steady law's scale; the rounds move it).
pub const U0_LAND: f64 = 1.0e-3;
pub const U0_SEA: f64 = 1.0e-9;

/// A 128 m tile: its face and its index there (nodes `[tx·8, tx·8 + 8) × [ty·8, ty·8 + 8)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct TileKey {
    pub face: Face,
    pub tx: i32,
    pub ty: i32,
}

/// The integer inverse of the artifact's logarithm class (`log2_class`): the class's lower bound.
#[must_use]
pub fn decode_class(class: u8, frac: u32) -> u64 {
    let bits = u32::from(class) >> frac;
    let below = u64::from(class) & ((1u64 << frac) - 1);
    (((1u64 << frac) | below) << bits >> frac).saturating_sub(1)
}

/// The cells of `rung` to a node, as a shift: `None` unless the rung's cells nest in the nodes by a power of two.
#[must_use]
pub fn cells_per_node_shift(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    rung: u8,
) -> Option<u32> {
    let n_r = body.ladder().cells_per_edge(rung);
    (0..20u32).find(|&s| lattice.edge << s == n_r)
}

/// One solved domain's working set.
pub struct Domain {
    pub dirs: Vec<Dir>,
    pub cells: Vec<CellId>,
    /// Each point's candidate index in its cell (the river list names a point by its cell and this, B341).
    pub ks: Vec<u8>,
    pub graph: Graph,
    pub geom: Geometry,
    /// Each point's node, as its index into `nodes`.
    pub pnode: Vec<u32>,
    /// The domain's nodes (the chart's 12 × 12, global indices) and each one's row over the sea and whether it is held.
    pub nodes: Vec<u32>,
    pub node_z: Vec<Gf>,
    pub held: Vec<bool>,
    /// Each domain node's BASE LEVEL over the sea (the rounds hold its mean's height over it): nought under
    /// [`OutletRule::Today`], the first standing water its 8 km drainage reaches under [`OutletRule::StandingWater`]
    /// ([`base_levels`]).
    pub node_base: Vec<Gf>,
    /// Every node a weight reads (global indices, sorted), each one's first rise by its own row (land or sea), and
    /// each domain node's place among them.
    pub refs: Vec<u32>,
    pub ref_u0: Vec<Gf>,
    pub node_ref: Vec<u32>,
    /// Each point's Gaussian weights over nearby nodes (indices into `refs`), flat.
    pub wstart: Vec<u32>,
    pub wnode: Vec<u32>,
    pub wval: Vec<Gf>,
    pub base: Vec<Gf>,
    pub water: Vec<Gf>,
    /// ★ THE RUNOFF THROUGH EACH POINT'S OWN AREA (the rivers' design, B338 R0; `crate::substance::runoff_of_row`, the rows'
    /// Turc–Pike runoff read as the rain is, m³ a body year), the 8 km rivers entering at the rim as `water`'s: the water a
    /// channel carries, where the erosion's `water` is the rain (B51). Read by the rivers' bench alone until ruled.
    pub runoff: Vec<Gf>,
    /// Each point's own rain (metres a body year): the rivers' laws read a rim river's drainage area as its water's under it.
    pub rain: Vec<Gf>,
    /// ★ EACH RIM INFLOW'S OWN REACH SLOPE (the backwater hold, B342): where an 8 km river enters the domain, its link's drop over
    /// its length (the rows'); nought elsewhere — the river's last normal-flow reach upstream of the domain.
    pub inflow_slope: Vec<f64>,
    pub outlet: Vec<bool>,
    /// The 8 km rivers that leave the domain: each exit's point, its node (an index into `nodes`) and the receiver
    /// outside (a global index) — [`exits_at_bed`] reads them.
    pub exits: Vec<(u32, u32, u32)>,
    /// ★ THE BEDS (rulings B194, B202): each point erodes as the bed at its height, of its node's province (`node_province`,
    /// by `pnode`) — the outcrop rule's lawful borders owed (C14).
    pub beds: super::refine::BedLaw,
    pub node_province: Vec<crate::strata::Province>,
    /// ★ EACH POINT'S OWN ROCK (the world move's S3, B229 item 1): its column from the world's rock record by the outcrop rule
    /// ([`super::rock::point_columns`]); `None` for a world stored without the record, whose points read their node's
    /// province (`node_province`) as before.
    pub columns: Option<Vec<super::rock::PointColumn>>,
    /// ★ THE GLACIAL EPOCH (B208, BENCH ONLY): `None` is the game's solve.
    pub ice: Option<GlacialField>,
    /// ★ B214's TRY (BENCH ONLY): each point's natural log of the factor on its rise ([`UpliftForm`]); `None` is the game's
    /// solve.
    pub uplift_form: Option<Vec<Gf>>,
    /// ★ B275's BENCH (BENCH ONLY): the hillslope's creep held under each point's slope ([`Creep`]); `None` is the game's solve.
    pub creep: Option<Creep>,
    /// ★ (B381, the solve's speed) How many threads the domain's own steps take (the rounds' slopes and drainage): an operational
    /// word, never part of the ground — the same bytes on any number ([`crate::par::Cores`]).
    pub cores: crate::par::Cores,
    /// ★ The rung the domain's points stand at (its cell `2^rung` metres; ruling B357 (D): the rounds' windows read it, so the
    /// coarse start runs the same rounds at its own cell).
    pub rung: u8,
}

/// ★ THE HILLSLOPE'S CREEP (ruling B275, BENCH ONLY): Roering, Kirchner & Dietrich 1999's nonlinear creep,
/// `q_s = κ·S/(1 − (S/S_c)²)`, carrying at steady state the rock its hillslope lowers, `q_s = E·(ρr/ρs)·A/w` (the point's
/// rise `E`, its upstream area `A` over its contour width `w`); a point's slope is held under the slope that creep alone
/// carries its flux at, so a divide's points, which drain almost nothing, stand on a convex hilltop of curvature
/// `−E·(ρr/ρs)/κ` (Roering, Perron & Kirchner 2007) in place of the river law's steepest slope.
#[derive(Clone, Copy, Debug)]
pub struct Creep {
    /// `κ`, m²/yr ([`crate::soil::CREEP_KAPPA_M2_YR`]).
    pub kappa_m2_yr: Gf,
    /// `ρr/ρs` ([`crate::soil::ROCK_OVER_SOIL`]).
    pub rock_over_soil: Gf,
    /// `S_c` ([`crate::soil::CREEP_CRITICAL_SLOPE`]).
    pub critical: Gf,
}

impl Creep {
    /// The soil law's Oregon calibration.
    #[must_use]
    pub fn oregon() -> Creep {
        Creep {
            kappa_m2_yr: Gf::from_f64(crate::soil::CREEP_KAPPA_M2_YR),
            rock_over_soil: Gf::from_f64(crate::soil::ROCK_OVER_SOIL),
            critical: Gf::from_f64(crate::soil::CREEP_CRITICAL_SLOPE),
        }
    }
}

/// ★ B275's CREEP (BENCH ONLY) on a round's slopes: each point's held under the creep's slope for its flux, the quadratic
/// `(b/S_c²)·S² + κ·S − b = 0` with `b = E·(ρr/ρs)·A/w`, `w` the square root of the point's own area.
fn creep_slopes(d: &Domain, t: &Tree, u: &[Gf], c: &Creep, slopes: &mut [Gf]) {
    let up = point_rises(d, u);
    let area = accumulate(t, &d.geom.area);
    let inv_sc2 = Gf::ONE / (c.critical * c.critical);
    let (two, four) = (Gf::from_i64(2), Gf::from_i64(4));
    for (p, slope) in slopes.iter_mut().enumerate() {
        let w = d.geom.area[p].sqrt();
        if w <= Gf::ZERO {
            continue;
        }
        let b = up[p] * c.rock_over_soil * area[p] / w;
        if b <= Gf::ZERO {
            continue;
        }
        let a = b * inv_sc2;
        let s = ((c.kappa_m2_yr * c.kappa_m2_yr + four * a * b).sqrt() - c.kappa_m2_yr) / (two * a);
        *slope = (*slope).lesser(s);
    }
}

/// ★ B214's TRY (BENCH ONLY): AN UPLIFT FORM over the fine points — the natural log of each point's factor on the rise its
/// nodes give it (the owner's mountain asset as the bench places it), so the steady state raises the asset's massif where it
/// stands; the half step still holds every node's mean to its row, so the 8 km world does not move.
pub struct UpliftForm<'a> {
    pub ln_factor: &'a (dyn Fn(&Dir) -> f64 + Sync),
}

/// ★ B214's TRY, OPTION 1 (BENCH ONLY): THE ASSET AS THE START OF A TRANSIENT EROSION. Each point's `(share, form)`: the
/// start is today's steady ground blended toward the smooth 8 km surface plus `form` (the asset's centred height, ~[−½, ½])
/// times THE RELIEF THE LAW BUILT THERE (each node's steady range, between the nodes by the rises' own weights), by `share`
/// — so the asset reshapes the law's ground at the law's own height, neither flattening nor exaggerating it; then the joint law
/// (the same discharge, beds and rises as the steady rounds) erodes it in implicit steps (Braun & Willett 2013's order,
/// [`crate::solve::joint_root`]), every slope under the repose. Today's steady ground is the steps' fixed point, so a point no
/// asset reaches keeps its ground; an asset's massif erodes toward the law's own.
///
/// ★ EACH POINT ITS OWN TIME (B216, the last uplift pulse): `at` gives each point's `(share, form, years)`; the steps run the
/// whole tile to the longest time a formed point reads and each point keeps the tile's ground at its own time (linear between
/// the two steps around it); a point no form reaches keeps the last step's. The steps start at `step_years` and grow by
/// [`TRANSIENT_STEP_GROWTH`] of the time already run (the implicit step is stable at any length and lands on the steady
/// ground over long times), so a time of a billion years costs some forty steps.
pub struct TransientForm<'a> {
    pub at: &'a (dyn Fn(&Dir) -> (f64, f64, f64) + Sync),
    pub step_years: f64,
    /// The step's growth ([`TRANSIENT_STEP_GROWTH`]; a bench halves it to measure the rule).
    pub step_growth: f64,
    /// The drainage built again every this many steps (1: every step; a bench measures 2).
    pub rebuild_every: usize,
}

/// The transient's Newton tolerance, metres (a millimetre, far under the tile's quarter-metre quantum).
pub const TRANSIENT_TOLERANCE_M: f64 = 1.0e-3;

/// ★ THE TRANSIENT'S STEP GROWTH: each step after the first is at least this share of the time already run (a log-time
/// step: the same relative accuracy at every age). A numerical rule, measured by its own halving.
pub const TRANSIENT_STEP_GROWTH: f64 = 0.25;

/// [`TransientForm`] on the settled fine ground `h` of `d` (`smooth` the 8 km surface at each point, `u` the settled rises).
fn transient_form(d: &Domain, smooth: &[Gf], u: &[Gf], h: &mut [Gf], form: &TransientForm<'_>) {
    // Each read node's steady range over its points, then at each point by the rises' weights (smooth across the nodes).
    let mut lo = vec![Gf::from_f64(1.0e9); u.len()];
    let mut hi = vec![Gf::from_f64(-1.0e9); u.len()];
    for (p, &z) in h.iter().enumerate() {
        let r = d.node_ref[d.pnode[p] as usize] as usize;
        if r < u.len() {
            lo[r] = lo[r].lesser(z);
            hi[r] = hi[r].greater(z);
        }
    }
    let range: Vec<Gf> = lo
        .iter()
        .zip(&hi)
        .map(|(&a, &b)| (b - a).greater(Gf::ZERO))
        .collect();
    // Each point's placement, read once.
    let placed: Vec<(f64, f64, f64)> = (0..h.len())
        .map(|p| {
            if d.outlet[p] {
                (0.0, 0.0, 0.0)
            } else {
                (form.at)(&d.dirs[p])
            }
        })
        .collect();
    let mut start: Vec<Gf> = (0..h.len())
        .map(|p| {
            if d.outlet[p] {
                return h[p];
            }
            let (share, shape, _) = placed[p];
            if share <= 0.0 {
                return h[p];
            }
            let mut relief = Gf::ZERO;
            for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
                relief += d.wval[t] * range[d.wnode[t] as usize];
            }
            let share = Gf::from_f64(share);
            (Gf::ONE - share) * h[p] + share * (smooth[p] + Gf::from_f64(shape) * relief)
        })
        .collect();
    // ★ THE START HOLDS EVERY NODE'S MEAN (B215 step 3): each node's mean change taken off its points (between the nodes by
    // the rises' weights), so the 8 km world does not move however the forms combine.
    let mut moved = vec![(Gf::ZERO, 0_i64); u.len()];
    for p in 0..h.len() {
        let r = d.node_ref[d.pnode[p] as usize] as usize;
        if r < u.len() {
            moved[r].0 += start[p] - h[p];
            moved[r].1 += 1;
        }
    }
    let moved: Vec<Gf> = moved
        .iter()
        .map(|&(sum, n)| {
            if n > 0 {
                sum / Gf::from_i64(n)
            } else {
                Gf::ZERO
            }
        })
        .collect();
    for (p, s) in start.iter_mut().enumerate() {
        if d.outlet[p] {
            continue;
        }
        let mut off = Gf::ZERO;
        for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
            off += d.wval[t] * moved[d.wnode[t] as usize];
        }
        *s -= off;
    }
    h.copy_from_slice(&start);
    let ln_u: Vec<Gf> = u.iter().map(|x| x.ln_fine()).collect();
    let rise: Vec<Gf> = (0..h.len())
        .map(|p| {
            let mut l = Gf::ZERO;
            for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
                l += d.wval[t] * ln_u[d.wnode[t] as usize];
            }
            l.exp_fine()
        })
        .collect();
    // Each formed point's own time (`None` where no form reaches: the last step's ground).
    let own: Vec<Option<f64>> = (0..h.len())
        .map(|p| {
            let (share, _, years) = placed[p];
            (share > 0.0 && !d.outlet[p]).then_some(if years > 0.0 { years } else { 0.0 })
        })
        .collect();
    let end = own
        .iter()
        .flatten()
        .fold(0.0_f64, |a, &b| if b > a { b } else { a });
    let mut kept: Vec<Option<Gf>> = own
        .iter()
        .zip(h.iter())
        .map(|(o, &z)| o.filter(|&y| y <= 0.0).map(|_| z))
        .collect();
    let (n, tan) = (Gf::from_f64(JOINT_N), Gf::from_f64(TAN_REPOSE));
    let tolerance = Gf::from_f64(TRANSIENT_TOLERANCE_M);
    // ★ THE TRANSIENT SETTLES BY THE FINE ROUNDS' OWN LAW (B215 step 4): the steps stop once no held node's mean moves more
    // than [`SETTLE_M`] in a step; every point whose time is not yet reached keeps the last step's ground. (A point's own
    // change never settles: the drainage keeps capturing.)
    let (settle, one_over_n) = (Gf::from_f64(SETTLE_M), Gf::ONE / n);
    let mut last_means = node_means(d, h);
    let mut run = 0.0_f64;
    let mut built: Option<(Tree, Vec<Gf>)> = None;
    let mut steps = 0_usize;
    while run < end {
        let grown = form.step_growth * run;
        let step = if grown > form.step_years {
            grown
        } else {
            form.step_years
        };
        let step = if step < end - run { step } else { end - run };
        let dt = Gf::from_f64(step);
        if steps.is_multiple_of(form.rebuild_every.max(1)) || built.is_none() {
            built = Some(network(d, h));
        }
        steps += 1;
        let (t, ln_kq) = built.as_ref().expect("the drainage is built");
        let old = h.to_vec();
        for &c in &t.order {
            let c = c as usize;
            let r = t.recv[c];
            if d.outlet[c] || r == NONE {
                h[c] = d.base[c];
                continue;
            }
            let below = h[r as usize];
            let target = old[c] + dt * rise[c];
            let x0 = target - below;
            if x0 <= Gf::ZERO {
                h[c] = target;
                continue;
            }
            let ln_k = d.beds.erodibility_on(old[c], d.ground(c)).ln_fine();
            let c_dt = dt * (ln_kq[c] + ln_k).exp_fine();
            // From the lesser of `x₀` and where the erosion term alone reaches `x₀` (both over the root).
            let start = x0.lesser(t.link[c] * (x0 / c_dt).powf_fine(one_over_n));
            let x = crate::solve::joint_root_from(x0, start, c_dt, t.link[c], n, tolerance);
            h[c] = below + x.lesser(tan * t.link[c]);
        }
        let next = run + step;
        for p in 0..h.len() {
            if let (Some(y), None) = (own[p], kept[p])
                && y <= next
            {
                let a = Gf::from_f64((y - run) / step);
                kept[p] = Some(old[p] + a * (h[p] - old[p]));
            }
        }
        run = next;
        let means = node_means(d, h);
        let moved = moved_max(d, &means, &last_means);
        last_means = means;
        if moved <= settle {
            break;
        }
    }
    for (z, k) in h.iter_mut().zip(kept) {
        if let Some(k) = k {
            *z = k;
        }
    }
}

/// ★ THE GLACIAL EPOCH AT 128 m (B208, BENCH ONLY; `docs/investigation/2026-11-07/glacial_temperate_sources.md` §5.4): per
/// point today's equilibrium line (metres over the sea), the year's mean air at the sea (°C) and Ohmura's summer temperature
/// at the line for its rain (°C); the body's lapse (K/m) and gravity (m/s²); the epoch's climate states, each `(its share of
/// the epoch, its cooling K)` — a NAMED Earth history (Lisiecki & Raymo 2005's stack binned, Porter 2001's 4.7 K), the owner's
/// word owed.
pub struct GlacialField {
    pub ela_m: Vec<Gf>,
    pub t_sea_c: Vec<Gf>,
    pub t_line_c: Vec<Gf>,
    pub lapse_k_m: Gf,
    pub gravity: Gf,
    pub states: Vec<(Gf, Gf)>,
}

/// The firn's mean density over the annual wave's depth, kg/m³ (a MARKED calibration), and that depth, m (Cuffey & Paterson
/// 2010, Table 9.2), and the latent heat over the ice's heat capacity, K (C&P Table 9.1).
const FIRN_DENSITY_KGM3: f64 = 550.0;
const FIRN_WAVE_DEPTH_M: f64 = 10.2;
const LATENT_OVER_HEAT_K: f64 = 159.0;
/// Seconds in a year (the sliding speed's m/yr into the dissipation's W/m²).
const YEAR_S: f64 = 3.155_76e7;

/// One pass's glacial terms at every point: the glacial erosion per unit slope over the epoch (`E_g = g·S`, m/yr), the
/// epoch's ice-free share (the river's weight), and the time-weighted ice over the bed (m, nought outside every warm swath).
struct GlacialTerms {
    g: Vec<Gf>,
    free: Vec<Gf>,
    ice: Vec<Gf>,
}

/// ★ THE EPOCH'S GLACIERS on the heights `h` and the last terms' ice surface (B208, BENCH ONLY): for each climate state,
/// Egholm's balance on the ice surface against the state's line, the flux down the tree, the firn warmed by Ohmura's melt
/// (`T_firn = min(0, T̄ + (L/c)·M/(ρ_f·z₅))`) carried as the ice's temperature, Bahr's width, the plastic sheet's thickness,
/// the bed warm where the ice's temperature plus the geothermal and sliding heat through the ice reaches the pressure-melting
/// point, the swath of every warm glacier point; then each point's share of the epoch under warm ice (its glacial term,
/// `kₑ·ρg·q/(τ·w)` with NO rock factor), under no ice (the river's) and under cold ice (none).
fn glacial_terms(d: &Domain, t: &Tree, h: &[Gf], ice_top: &[Gf], f: &GlacialField) -> GlacialTerms {
    use crate::solve::{
        GEOTHERMAL_FLUX_W_M2, GLACIAL_EROSION_K, ICE_ABLATION_M_YR_K, ICE_ACCUMULATION_M_YR_K,
        ICE_BASAL_MELT_M_YR_K, ICE_CONDUCTIVITY_W_M_K, ICE_DENSITY_KGM3, ICE_PRESSURE_MELT_K_PER_M,
        ICE_YIELD_STRESS_PA,
    };
    let n = h.len();
    let (acc, abl, basal) = (
        Gf::from_f64(ICE_ACCUMULATION_M_YR_K),
        Gf::from_f64(ICE_ABLATION_M_YR_K),
        Gf::from_f64(ICE_BASAL_MELT_M_YR_K),
    );
    let tau = Gf::from_f64(ICE_YIELD_STRESS_PA);
    let weight = Gf::from_f64(ICE_DENSITY_KGM3) * f.gravity;
    let firn_k_per_m =
        Gf::from_f64(LATENT_OVER_HEAT_K * 1_000.0 / (FIRN_DENSITY_KGM3 * FIRN_WAVE_DEPTH_M));
    let (oa, ob, oc) = (
        Gf::from_f64(crate::climate::OHMURA_A_MM),
        Gf::from_f64(crate::climate::OHMURA_B_MM_K),
        Gf::from_f64(crate::climate::OHMURA_C_MM_K2),
    );
    let melt_root = Gf::from_f64(-2.35);
    let (geo, k_ice, melt) = (
        Gf::from_f64(GEOTHERMAL_FLUX_W_M2),
        Gf::from_f64(ICE_CONDUCTIVITY_W_M_K),
        Gf::from_f64(ICE_PRESSURE_MELT_K_PER_M),
    );
    let (q0, wc, alpha) = (Gf::from_f64(1.0e4), Gf::from_f64(150.0), Gf::from_f64(0.3));
    let ke = Gf::from_f64(GLACIAL_EROSION_K);
    let mut out = GlacialTerms {
        g: vec![Gf::ZERO; n],
        free: vec![Gf::ZERO; n],
        ice: vec![Gf::ZERO; n],
    };
    for &(share, cooling) in &f.states {
        let surface = |c: usize| h[c] + ice_top[c];
        let line = |c: usize| f.ela_m[c] - cooling / f.lapse_k_m;
        let air = |c: usize| f.t_sea_c[c] - cooling - f.lapse_k_m * surface(c);
        // The balance, the flux and the ice's heat down the tree.
        let (mut inflow, mut heat_in) = (vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
        let (mut flux, mut t_ice) = (vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
        for &c in t.order.iter().rev() {
            let c = c as usize;
            let over = f.lapse_k_m * (surface(c) - line(c));
            let b = acc * over.greater(Gf::ZERO)
                - abl * (-over).greater(Gf::ZERO)
                - basal * air(c).greater(Gf::ZERO);
            let own = if d.outlet[c] {
                Gf::ZERO
            } else {
                b * d.geom.area[c]
            };
            let mut heat = heat_in[c];
            if own > Gf::ZERO {
                // The firn: the summer at this height melts by Ohmura's curve, the melt refreezes into the firn.
                let summer = f.t_line_c[c] - f.lapse_k_m * (surface(c) - line(c));
                let m = if summer > melt_root {
                    (oa + ob * summer + oc * summer * summer) / Gf::from_i64(1_000)
                } else {
                    Gf::ZERO
                };
                let firn = (air(c) + firn_k_per_m * m).lesser(Gf::ZERO);
                heat += own * firn;
            }
            let v = (own + inflow[c]).greater(Gf::ZERO);
            flux[c] = v;
            t_ice[c] = if v > Gf::ZERO {
                (heat / v).lesser(Gf::ZERO)
            } else {
                Gf::ZERO
            };
            let r = t.recv[c];
            if r != NONE && v > Gf::ZERO {
                inflow[r as usize] += v;
                heat_in[r as usize] += t_ice[c] * v;
            }
        }
        // The distance to the margin, receivers first; the width, the thickness, the warm bed.
        let mut margin = vec![Gf::ZERO; n];
        for &c in &t.order {
            let c = c as usize;
            let r = t.recv[c];
            if flux[c] > Gf::ZERO {
                margin[c] = t.link[c]
                    + if r != NONE && flux[r as usize] > Gf::ZERO {
                        margin[r as usize]
                    } else {
                        Gf::ZERO
                    };
            }
        }
        let mut width = vec![Gf::ZERO; n];
        let mut thick = vec![Gf::ZERO; n];
        let mut warm = vec![false; n];
        for c in 0..n {
            if flux[c] > Gf::ZERO {
                width[c] = wc * (flux[c] / q0).powf_fine(alpha);
                // The macro's thickness: the LESSER of the plastic sheet's over the distance to the margin and Nye's over
                // the slope to the receiver (`τ/(ρgS)`), so a valley glacier on its own slope is never a sheet.
                let r = t.recv[c];
                let slope = if r != NONE {
                    ((h[c] - h[r as usize]) / t.link[c].greater(Gf::ONE))
                        .greater(Gf::from_f64(1.0e-3))
                } else {
                    Gf::from_f64(1.0e-3)
                };
                thick[c] = (Gf::TWO * tau * margin[c] / weight)
                    .sqrt()
                    .lesser(tau / (weight * slope));
                let speed = flux[c] / (width[c] * thick[c]).greater(Gf::ONE) / Gf::from_f64(YEAR_S);
                let heat_flux = geo + tau * speed;
                warm[c] = t_ice[c] + heat_flux * thick[c] / k_ice >= -(melt * thick[c]);
            }
        }
        // The swath: a multi-source walk from every warm glacier point, each reaching half its width; the nearest wins.
        let cm = |x: Gf| (x * Gf::from_i64(100)).to_i64_floor();
        let mut swath = vec![NONE; n];
        let mut best = vec![i64::MAX; n];
        let mut heap = std::collections::BinaryHeap::new();
        for c in 0..n {
            if warm[c] {
                swath[c] = c as u32;
                best[c] = 0;
                heap.push(std::cmp::Reverse((0i64, c as u32)));
            }
        }
        while let Some(std::cmp::Reverse((dist, c))) = heap.pop() {
            let c = c as usize;
            if dist > best[c] {
                continue;
            }
            let src = swath[c] as usize;
            let reach = cm(width[src] * Gf::HALF);
            for e in d.graph.start[c] as usize..d.graph.start[c + 1] as usize {
                let m = d.graph.adj[e] as usize;
                let nd = dist + cm(d.geom.len[e]);
                if nd <= reach && nd < best[m] {
                    best[m] = nd;
                    swath[m] = src as u32;
                    heap.push(std::cmp::Reverse((nd, m as u32)));
                }
            }
        }
        for c in 0..n {
            if swath[c] != NONE {
                let s = swath[c] as usize;
                out.g[c] += share * ke * weight * flux[s] / (tau * width[s]);
                out.ice[c] += share * thick[s];
            } else if flux[c] <= Gf::ZERO {
                out.free[c] += share;
            }
        }
    }
    out
}

/// ★ THE EPOCH'S STEADY SLOPE (B208, BENCH ONLY; the note §4.3): the slope `S` where the river's erosion over the ice-free
/// share and the glacier's over the warm-ice share together equal the rise, `free·(K·q·k)·Sⁿ + g·S = U`, by bisection under
/// the hold `tan` (the sum rises with `S`, so one root); the hold where even it cannot keep up (cold ice all epoch).
fn epoch_slope(free: Gf, kqk: Gf, g: Gf, u: Gf, tan: Gf) -> Gf {
    let n = Gf::from_f64(JOINT_N);
    let e = |s: Gf| free * kqk * s.powf_fine(n) + g * s;
    if e(tan) <= u {
        return tan;
    }
    let (mut lo, mut hi) = (Gf::ZERO, tan);
    for _ in 0..40 {
        let mid = (lo + hi) * Gf::HALF;
        if e(mid) < u {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi
}

fn metres_over_sea(z: vd_recipe::Gi, sea_m: i16) -> Gf {
    Gf::from_i64(z.raw()) / Gf::from_i64(STEPS_PER_M << LENGTH_BITS)
        - Gf::from_i32(i32::from(sea_m))
}

fn chord2_m(a: &Dir, b: &Dir, r_m: Gf) -> Gf {
    let s = r_m / Gf::from_f64((1u64 << vd_recipe::bend::DIR_BITS) as f64);
    let d = |k: usize| Gf::from_i64(a[k].raw() - b[k].raw()) * s;
    d(0) * d(0) + d(1) * d(1) + d(2) * d(2)
}

/// ★ THE DOMAIN of `key` at `rung` (see the module's head). `None` where the rung's cells do not nest in the nodes by
/// a power of two, the level refuses, or the domain holds too few points.
#[must_use]
pub fn domain(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    key: TileKey,
) -> Option<Domain> {
    domain_on(body, lattice, artifact, rung, key, 1)
}

/// [`domain`] on `workers` threads ([`domain_nodes_on`]).
#[must_use]
pub fn domain_on(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    key: TileKey,
    workers: usize,
) -> Option<Domain> {
    domain_nodes_on(
        body,
        lattice,
        artifact,
        rung,
        key.face,
        (
            key.tx * TILE_NODES - BUFFER_NODES,
            key.ty * TILE_NODES - BUFFER_NODES,
        ),
        TILE_NODES + 2 * BUFFER_NODES,
        workers,
    )
}

/// ★ THE DOMAIN OVER ANY SQUARE OF NODES: the `side × side` macro nodes of `face`'s chart from the node `(ni0, nj0)`, at
/// `rung` — [`domain`]'s rule for a tile, and the 16 m level's view of the 128 m ground's flow
/// ([`super::l2`]). `None` as [`domain`].
#[must_use]
pub fn domain_nodes(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    face: Face,
    corner: (i32, i32),
    side: i32,
) -> Option<Domain> {
    domain_nodes_on(body, lattice, artifact, rung, face, corner, side, 1)
}

/// ★ [`domain_nodes`] ON `workers` THREADS (ruling B381, the solve's speed; B64: the same bytes on any number of them): the
/// points, the Gaussian weights and the rock columns, each a pure function of its own cell or point, over the threads and joined
/// in the points' order. One thread: the caller's own.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the domain's square, its rung and the cores"
)]
#[must_use]
pub fn domain_nodes_on(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    rung: u8,
    face: Face,
    (ni0, nj0): (i32, i32),
    side: i32,
    workers: usize,
) -> Option<Domain> {
    let n_r = body.ladder().cells_per_edge(rung);
    let shift = cells_per_node_shift(body, lattice, rung)?;
    let level = Level::new(body.seed(), rung, n_r)?;
    let r_m = Gf::from_f64(body.radius_m());
    let node_m = Gf::from_f64(lattice.node_m());
    let edge = lattice.edge as i32;
    // The domain's nodes, in chart order.
    let mut nodes = Vec::new();
    let mut local: BTreeMap<u32, u32> = BTreeMap::new();
    for b in nj0..nj0 + side {
        for a in ni0..ni0 + side {
            if let Some(c) = chart_cell(face, a, b, edge) {
                let node = lattice.index(Face::from_index(c.face)?, c.i, c.j);
                local.entry(node).or_insert_with(|| {
                    nodes.push(node);
                    (nodes.len() - 1) as u32
                });
            }
        }
    }
    let sea = artifact.sea_m;
    let z_of =
        |node: u32| Gf::from_i32(i32::from(artifact.rows[node as usize].z_m) - i32::from(sea));
    let node_z: Vec<Gf> = nodes.iter().map(|&n| z_of(n)).collect();
    let held: Vec<bool> = node_z.iter().map(|&z| z > Gf::ZERO).collect();
    let pts = domain_points_on(
        &level,
        face,
        ni0 << shift,
        nj0 << shift,
        side << shift,
        side << shift,
        workers,
    );
    let dirs: Vec<Dir> = pts.iter().map(|p| p.dir).collect();
    let cells: Vec<CellId> = pts.iter().map(|p| p.cell).collect();
    let ks: Vec<u8> = pts.iter().map(|p| p.k).collect();
    let graph = triangulate(&dirs)?;
    let geom = geometry(&dirs, &graph, r_m);
    let n = dirs.len();
    let mut pnode = Vec::with_capacity(n);
    let mut base = Vec::with_capacity(n);
    for c in &cells {
        let face = Face::from_index(c.face)?;
        let node = lattice.index(face, c.i >> shift, c.j >> shift);
        pnode.push(*local.get(&node)?);
        base.push(metres_over_sea(
            sample_z(lattice, artifact, face, rung, c.i, c.j)?,
            sea,
        ));
    }
    // The Gaussian weights over the nodes near each point.
    let two_s2 = Gf::from_f64(2.0 * READ_SIGMA * READ_SIGMA);
    let reach2 = Gf::from_f64(READ_REACH * READ_REACH);
    let (mut wstart, mut wnode, mut wval) = (Vec::with_capacity(n + 1), Vec::new(), Vec::new());
    // Each domain node's nearby nodes (7 × 7, deduplicated at a cube corner) with their directions, ONCE: every point
    // of a node reads the same list.
    let near_of: Vec<Vec<(u32, Dir)>> = nodes
        .iter()
        .map(|&k| {
            let (face, ni, nj) = lattice.split(k);
            let mut near: Vec<u32> = Vec::with_capacity(49);
            for dj in -3..=3 {
                for di in -3..=3 {
                    near.push(node_at(
                        lattice,
                        face,
                        i64::from(ni) + di,
                        i64::from(nj) + dj,
                    ));
                }
            }
            near.sort_unstable();
            near.dedup();
            near.into_iter()
                .map(|m| (m, lattice.direction(m)))
                .collect()
        })
        .collect();
    // ★ (B381) Each range of points' weights on its own thread, joined in the points' order (each point's weights its own).
    let weights = |range: std::ops::Range<usize>| -> (Vec<u32>, Vec<u32>, Vec<Gf>) {
        let (mut count, mut wn, mut wv) = (Vec::with_capacity(range.len()), Vec::new(), Vec::new());
        for p in range {
            let first = wn.len();
            let mut sum = Gf::ZERO;
            for &(m, ref dm) in &near_of[pnode[p] as usize] {
                let d2 = chord2_m(&dirs[p], dm, r_m) / (node_m * node_m);
                if d2 <= reach2 {
                    let w = (-(d2 / two_s2)).exp_fine();
                    wn.push(m);
                    wv.push(w);
                    sum += w;
                }
            }
            for w in &mut wv[first..] {
                *w = *w / sum;
            }
            count.push((wn.len() - first) as u32);
        }
        (count, wn, wv)
    };
    let shares = crate::par::ranges(n, workers.max(1) * crate::par::SHARES_A_THREAD);
    let parts = crate::par::map_shared(shares.len(), workers, |k| weights(shares[k].clone()));
    for (count, mut wn, mut wv) in parts {
        let mut at = wnode.len() as u32;
        for c in count {
            wstart.push(at);
            at += c;
        }
        wnode.append(&mut wn);
        wval.append(&mut wv);
    }
    wstart.push(wnode.len() as u32);
    // The weights' nodes, dense: each read node once, its first rise by its own row.
    let mut refs: Vec<u32> = wnode.clone();
    refs.sort_unstable();
    refs.dedup();
    for w in &mut wnode {
        *w = refs.binary_search(w).expect("a read node") as u32;
    }
    let ref_u0: Vec<Gf> = refs
        .iter()
        .map(|&m| Gf::from_f64(if z_of(m) > Gf::ZERO { U0_LAND } else { U0_SEA }))
        .collect();
    let node_ref: Vec<u32> = nodes
        .iter()
        .map(|m| refs.binary_search(m).unwrap_or(usize::MAX) as u32)
        .collect();
    let rain_m = |node: u32| {
        Gf::from_i64(decode_class(artifact.rows[node as usize].rain, 4) as i64)
            / Gf::from_i64(1_000)
    };
    let ref_rain: Vec<Gf> = refs.iter().map(|&m| rain_m(m)).collect();
    let ref_runoff: Vec<Gf> = refs
        .iter()
        .map(|&m| crate::substance::runoff_of_row(artifact.rows[m as usize]) / Gf::from_i64(1_000))
        .collect();
    let mut water = Vec::with_capacity(n);
    let mut runoff = Vec::with_capacity(n);
    let mut rain = Vec::with_capacity(n);
    for p in 0..n {
        let (mut r, mut o) = (Gf::ZERO, Gf::ZERO);
        for t in wstart[p] as usize..wstart[p + 1] as usize {
            r += wval[t] * ref_rain[wnode[t] as usize];
            o += wval[t] * ref_runoff[wnode[t] as usize];
        }
        water.push(r * geom.area[p]);
        runoff.push(o * geom.area[p]);
        rain.push(r);
    }
    let mut outlet: Vec<bool> = base.iter().map(|&b| b <= Gf::ZERO).collect();
    let mut inflow_slope = vec![0.0f64; n];
    // The macro rivers that cross the rim.
    let nearest = |node_local: u32, target: &Dir| -> Option<usize> {
        let mut best: Option<(i128, usize)> = None;
        for (p, &k) in pnode.iter().enumerate() {
            if k == node_local {
                let d = chord2(&dirs[p], target);
                if best.is_none_or(|b| d < b.0) {
                    best = Some((d, p));
                }
            }
        }
        best.map(|b| b.1)
    };
    let receiver = |node: u32| {
        let f = artifact.rows[node as usize].receiver_facies;
        if f & RECEIVER_NONE != 0 {
            NO_NODE
        } else {
            lattice.neighbours(node)[(f & RECEIVER_SLOT_MASK) as usize]
        }
    };
    // The link's midpoint: the half-sum of the two directions (about one unit long, so every component stays under one
    // — the recipe's normalise holds only there; the whole sum, two units long, was slow and wrong).
    let midpoint = |a: u32, b: u32| {
        let (da, db) = (lattice.direction(a), lattice.direction(b));
        vd_recipe::bend::normalise([
            (da[0] + db[0]) >> 1,
            (da[1] + db[1]) >> 1,
            (da[2] + db[2]) >> 1,
        ])
    };
    let mut exits = Vec::new();
    for (li, &k) in nodes.iter().enumerate() {
        let r = receiver(k);
        if r != NO_NODE
            && !local.contains_key(&r)
            && let Some(p) = nearest(li as u32, &midpoint(k, r))
        {
            outlet[p] = true;
            base[p] = node_z[li].lesser(z_of(r));
            exits.push((p as u32, li as u32, r));
        }
        for o in lattice.neighbours(k) {
            if o != NO_NODE
                && !local.contains_key(&o)
                && receiver(o) == k
                && let Some(p) = nearest(li as u32, &midpoint(o, k))
                && !outlet[p]
            {
                let q = artifact.rows[o as usize].discharge_log;
                let inflow = Gf::from_i64(decode_class(q, 2) as i64) / Gf::from_i64(1_000);
                water[p] += inflow;
                runoff[p] += inflow;
                // The entering river's own reach: its link's drop over its length (the larger where two enter at one point).
                let len = chord2_m(&lattice.direction(o), &lattice.direction(k), r_m).sqrt();
                if len > Gf::ZERO {
                    let drop = ((z_of(o) - node_z[li]) / len).to_f64();
                    if drop > inflow_slope[p] {
                        inflow_slope[p] = drop;
                    }
                }
            }
        }
    }
    if exits.is_empty() && !outlet.iter().any(|&o| o) {
        // No river leaves and no sea: the rim's lowest point drains the domain.
        let rim = |c: &CellId| -> bool {
            let (a, b) = (c.i - (ni0 << shift), c.j - (nj0 << shift));
            let s = side << shift;
            (c.face == face.index()) & ((a == 0) | (b == 0) | (a == s - 1) | (b == s - 1))
        };
        let low = (0..n).filter(|&p| rim(&cells[p])).min_by(|&a, &b| {
            base[a]
                .partial_cmp(&base[b])
                .expect("finite")
                .then(a.cmp(&b))
        });
        if let Some(p) = low {
            outlet[p] = true;
        }
    }
    let node_base = vec![Gf::ZERO; nodes.len()];
    let node_province = nodes
        .iter()
        .map(|&g| {
            artifact
                .rows
                .get(g as usize)
                .and_then(|row| crate::strata::Province::from_code(row.province))
                .unwrap_or(crate::strata::DEFAULT_PROVINCE)
        })
        .collect();
    let beds = super::refine::BedLaw::new(body, artifact.sea_m);
    let columns = super::rock::point_columns_on(body, lattice, artifact, rung, &cells, workers);
    Some(Domain {
        dirs,
        cells,
        ks,
        graph,
        geom,
        pnode,
        nodes,
        node_z,
        held,
        node_base,
        refs,
        ref_u0,
        node_ref,
        wstart,
        wnode,
        wval,
        base,
        water,
        runoff,
        rain,
        inflow_slope,
        outlet,
        exits,
        beds,
        node_province,
        columns,
        ice: None,
        uplift_form: None,
        creep: None,
        cores: crate::par::Cores(workers),
        rung,
    })
}

impl Domain {
    /// ★ Point `p`'s rock: its own column (the record's world, S3) or its node's province.
    #[must_use]
    pub fn ground(&self, p: usize) -> super::refine::PointGround<'_> {
        match &self.columns {
            Some(c) => super::refine::PointGround::Column(&c[p]),
            None => {
                super::refine::PointGround::Province(self.node_province[self.pnode[p] as usize])
            }
        }
    }
}

/// Each held-or-not node's mean height over its points on `d`, weighted by the points' areas (nought for a node with none).
fn node_means(d: &Domain, h: &[Gf]) -> Vec<Gf> {
    let nl = d.nodes.len();
    let (mut sum, mut area) = (vec![Gf::ZERO; nl], vec![Gf::ZERO; nl]);
    for ((&k, &hp), &a) in d.pnode.iter().zip(h).zip(&d.geom.area) {
        sum[k as usize] += hp * a;
        area[k as usize] += a;
    }
    (0..nl)
        .map(|k| {
            if area[k] > Gf::ZERO {
                sum[k] / area[k]
            } else {
                Gf::ZERO
            }
        })
        .collect()
}

/// Each point's rise: the Gaussian of the read nodes' logarithms.
fn point_rises(d: &Domain, u: &[Gf]) -> Vec<Gf> {
    let ln_u: Vec<Gf> = u.iter().map(|x| x.ln_fine()).collect();
    (0..d.base.len())
        .map(|p| {
            let mut s = Gf::ZERO;
            for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
                s += d.wval[t] * ln_u[d.wnode[t] as usize];
            }
            s.exp_fine()
        })
        .collect()
}

/// ★ ONE EXACT PASS of the joint law's steady state on the tree `t` with its flow `q`: from the outlets up the order, each
/// point its receiver's height plus the law's slope over its link (an outlet or a point no outlet reaches its base).
fn steady_pass(d: &Domain, t: &Tree, q: &[Gf], up: &[Gf], h: &mut [Gf]) {
    // ★ Each point erodes as its own bed (B202), read at its last height.
    let (k_lp, inv_n) = (Gf::from_f64(JOINT_K_LP), Gf::from_f64(1.0 / JOINT_N));
    let tan = Gf::from_f64(TAN_REPOSE);
    let tiny = Gf::from_f64(f64::MIN_POSITIVE);
    for &c in &t.order {
        let c = c as usize;
        let r = t.recv[c];
        if d.outlet[c] || r == NONE {
            h[c] = d.base[c];
            continue;
        }
        let k = d.beds.erodibility_on(h[c], d.ground(c));
        let s = (up[c] / (k_lp * k * q[c].greater(tiny)))
            .powf_fine(inv_n)
            .lesser(tan);
        h[c] = h[r as usize] + s * t.link[c];
    }
}

/// Point `p`'s rise less its flow's logarithm, `a = L − ln(K·q)`: `L` the Gaussian of the read nodes' logarithms of the rise
/// (`ln_u`) with the uplift form, `ln(K·q)` the point's own ([`round_slopes`]' numerator before the rock, the contact rule's `a`).
fn rise_less_flow(d: &Domain, ln_u: &[Gf], ln_kq: &[Gf], p: usize) -> Gf {
    let mut l = Gf::ZERO;
    for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
        l += d.wval[t] * ln_u[d.wnode[t] as usize];
    }
    if let Some(form) = &d.uplift_form {
        l += form[p];
    }
    l - ln_kq[p]
}

/// ★ A ROUND'S SLOPES ON THE NETWORK, in logarithms (ruling B92): each point's slope is exp((L − ln(K·q)) / n) — L the
/// Gaussian of the read nodes' logarithms of the rise, ln(K·q) the point's own, taken once with each network — held under
/// the 35° repose; one exponential a point a round, where the rise and the power took three.
fn round_slopes(
    d: &Domain,
    u: &[Gf],
    ln_kq: &[Gf],
    h: &[Gf],
    last_slope: Option<&[Gf]>,
) -> Vec<Gf> {
    let inv_n = Gf::from_f64(1.0 / JOINT_N);
    let tan = Gf::from_f64(TAN_REPOSE);
    let cell = Gf::from_i64(1i64 << d.rung);
    let ln_u: Vec<Gf> = u.iter().map(|x| x.ln_fine()).collect();
    (0..d.base.len())
        .map(|p| {
            let a = rise_less_flow(d, &ln_u, ln_kq, p);
            // ★ Each point erodes as its own bed (B202), read at its last height. B354's bench (8): the column's stretches over
            // the level's steepest vertical resolution (tan 35° × the cell) as one layer; (16) over the point's own last slope × the
            // cell.
            let k = match rounds_bench() & 24 {
                0 => d.beds.erodibility_on(h[p], d.ground(p)),
                8 => d.beds.erodibility_on_window(h[p], d.ground(p), tan * cell),
                _ => d.beds.erodibility_on_window(
                    h[p],
                    d.ground(p),
                    last_slope.map_or(tan, |s| s[p]) * cell,
                ),
            };
            let ln_k = k.ln_fine();
            ((a - ln_k) * inv_n).exp_fine().lesser(tan)
        })
        .collect()
}

/// ★ THE ROUND'S HEIGHTS AS THE LEAST-HEIGHT STEADY STATE (ruling B279; the walls, 2026-11-25): each point stands at the
/// least of its neighbours' heights plus its own slope over the link to it, solved from the points the round's tree pins
/// (an outlet, or a point with no receiver: at its base, as the tree's integration held them) up, by a priority walk — the point
/// nearest the pins' heights first, ties by index. The same joint law and threshold as the tree's integration, the
/// drainage consistent with the heights inside the round: the water leaves each point through the neighbour it stands
/// lowest over (its steepest descent on the result), and no point stands over ANY neighbour by more than its own slope
/// times their link (at most tan 35°, Burbank 1996), where the tree's integration held it only over its own receiver and
/// two branches drifted apart across a divide (MEASURED: single-cell steps of 0.9–1.6 km; after, links over 60° 0.000 %
/// on eight tiles, the largest step 141 m).
/// ★ THE CONTACT RULE AT THE 128 m LEVEL (ruling B354; B231's rule on the level's resolved column): a point reached from a height
/// `z0` over a link `len` stands where its own form puts it — walking its resolved layers up from `z0`, the first layer whose
/// slope (`exp((a − ln k)/n)` under the repose, `a` the point's rise less its flow's logarithm) lands it inside that layer; where a
/// softer layer's slope falls back under the layer's base (its form has no place in it), the point stands at their contact.
///
/// ★ (B381, the solve's speed) Each layer's slope is taken once a round for every point ([`Layers::set_slopes`]), the same
/// words; the walk reads it. MEASURED before (5:87:98): the walk took ~3.1 exponentials a point a round, one at every
/// neighbour that reached it, on the walk's own path; a point holds ~2.1 layers.
fn contact_height(layers: &[Layer], z0: Gf, len: Gf) -> Gf {
    let i0 = layers
        .partition_point(|l| l.top <= z0)
        .min(layers.len().saturating_sub(1));
    for i in i0..layers.len() {
        let base = if i == i0 { z0 } else { layers[i - 1].top };
        let z = z0 + layers[i].slope * len;
        if z < base {
            return base;
        }
        if z <= layers[i].top || i + 1 == layers.len() {
            return z;
        }
    }
    z0
}

/// ★ (B381, the solve's speed) EACH POINT'S RESOLVED LAYERS IN ONE LIST: point `p`'s are `items[start[p] .. start[p + 1]]`,
/// the same words as its own column's [`super::rock::PointColumn::resolved_layers`], laid side by side in the points' order.
/// Before: a list of its own a point, reached through a second address at every neighbour the walk relaxed. MEASURED with the
/// walk's state byte ([`WALK_DONE`]): the six stand tiles on one thread 53.5 → 51.5 s, the same digests.
struct Layers {
    start: Vec<u32>,
    items: Vec<Layer>,
}

/// One resolved layer of a point's column: its top, its erodibility's logarithm, and the round's slope on it
/// (`exp((a − ln k)/n)` under the repose, [`Layers::set_slopes`]).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Layer {
    top: Gf,
    ln_k: Gf,
    slope: Gf,
}

impl Layers {
    /// Each column's resolved layers over the window `w`, in the points' order.
    fn of(columns: &[super::rock::PointColumn], w: Gf) -> Layers {
        let mut start = Vec::with_capacity(columns.len() + 1);
        let mut items = Vec::new();
        start.push(0u32);
        for c in columns {
            items.extend(c.resolved_layers(w).into_iter().map(|(top, ln_k)| Layer {
                top,
                ln_k,
                slope: Gf::ZERO,
            }));
            start.push(items.len() as u32);
        }
        Layers { start, items }
    }

    /// Point `p`'s layers.
    fn at(&self, p: usize) -> &[Layer] {
        &self.items[self.start[p] as usize..self.start[p + 1] as usize]
    }

    /// ★ THE ROUND'S SLOPE ON EVERY LAYER (the contact rule's, [`contact_height`]): `exp((a − ln k)/n)` under the repose, `a` each
    /// point's rise less its flow's logarithm (`rise`, [`rise_less_flow`]); on `workers` threads each share of the points' slopes
    /// is taken on its own and laid in after (one: in place, on the caller's thread).
    fn set_slopes(&mut self, rise: &(dyn Fn(usize) -> Gf + Sync), workers: usize) {
        let inv_n = Gf::from_f64(1.0 / JOINT_N);
        let tan = Gf::from_f64(TAN_REPOSE);
        let n = self.start.len() - 1;
        if workers <= 1 {
            for p in 0..n {
                let a = rise(p);
                let (i, j) = (self.start[p] as usize, self.start[p + 1] as usize);
                for l in &mut self.items[i..j] {
                    l.slope = ((a - l.ln_k) * inv_n).exp_fine().lesser(tan);
                }
            }
            return;
        }
        let shares = crate::par::ranges(n, workers * crate::par::SHARES_A_THREAD);
        let this = &*self;
        let parts = crate::par::map_shared(shares.len(), workers, |k| {
            let mut out = Vec::new();
            for p in shares[k].clone() {
                let a = rise(p);
                out.extend(
                    this.at(p)
                        .iter()
                        .map(|l| ((a - l.ln_k) * inv_n).exp_fine().lesser(tan)),
                );
            }
            out
        });
        for (l, s) in self.items.iter_mut().zip(parts.into_iter().flatten()) {
            l.slope = s;
        }
    }
}

fn least_heights(d: &Domain, t: &Tree, slopes: &[Gf], h: &mut [Gf]) {
    least_heights_by(d, t, slopes, None, h);
}

/// The walk's point states ([`walk`]): pinned by the round's tree, done (its height final), set (a height reached).
const WALK_PINNED: u8 = 1;
const WALK_DONE: u8 = 2;
const WALK_SET: u8 = 4;

/// How a point the walk reaches from a neighbour stands: its own slope over the link, or the contact rule on its layers.
#[derive(Clone, Copy)]
enum Relax<'a> {
    Slopes(&'a [Gf]),
    Contact(&'a Layers),
}

impl Relax<'_> {
    /// Point `m`'s height reached from `z0` over a link `len`.
    fn height(&self, m: usize, z0: Gf, len: Gf) -> Gf {
        match self {
            Relax::Slopes(s) => z0 + s[m] * len,
            Relax::Contact(layers) => contact_height(layers.at(m), z0, len),
        }
    }
}

/// ★ (B381, the solve's speed) THE WALK'S QUEUE: the points in the order of their keys (whole 1/4096 m of height), then their
/// index — as one word a point (`Words`: the key's offset over the least key it holds above the index's bits, so the words'
/// order is the pairs' own), or as the pairs (`Pairs`) where a key falls outside the word's room (a height past ±2^(63 − bits)
/// / 4096 m, bits the index's: never on a world's ground; the walk is then walked again on the pairs, the same order). MEASURED
/// before: the pairs' queue, sixteen bytes an entry and a two-part comparison, 13 % of the six stand tiles' solve.
enum WalkQueue {
    Words {
        heap: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
        bits: u32,
        offset: i64,
    },
    Pairs(std::collections::BinaryHeap<std::cmp::Reverse<(i64, u32)>>),
}

impl WalkQueue {
    /// The words' queue for `n` points.
    fn words(n: usize) -> WalkQueue {
        let bits = (u64::BITS - (n as u64).leading_zeros()).max(1);
        WalkQueue::Words {
            heap: std::collections::BinaryHeap::new(),
            bits,
            offset: 1i64 << (63 - bits),
        }
    }

    /// Queue point `p` at `key`; `false` where the word has no room for the key (the queue is then of no use).
    fn push(&mut self, key: i64, p: usize) -> bool {
        match self {
            WalkQueue::Words { heap, bits, offset } => {
                let k = key.wrapping_add(*offset) as u64;
                let fits = k >> (64 - *bits) == 0;
                heap.push(std::cmp::Reverse((k << *bits) | p as u64));
                fits
            }
            WalkQueue::Pairs(heap) => {
                heap.push(std::cmp::Reverse((key, p as u32)));
                true
            }
        }
    }

    /// The next point.
    fn pop(&mut self) -> Option<usize> {
        match self {
            WalkQueue::Words { heap, bits, .. } => heap
                .pop()
                .map(|std::cmp::Reverse(w)| (w & ((1u64 << *bits) - 1)) as usize),
            WalkQueue::Pairs(heap) => heap.pop().map(|std::cmp::Reverse((_, p))| p as usize),
        }
    }
}

/// ★ THE LEAST-HEIGHT WALK on `graph` (link lengths `len`): every pinned point (`state`'s [`WALK_PINNED`]) at its `base`, then
/// each point at the least height its done neighbours give it by `relax`, the point nearest the pins' heights first, ties by
/// index; a point no pinned point reaches keeps its base. `false` where the queue had no room for a key (`h` is then to be walked
/// again: no height the walk wrote is read before it is written again).
fn walk(
    graph: &Graph,
    len: &[Gf],
    base: &[Gf],
    mut state: Vec<u8>,
    relax: Relax<'_>,
    mut queue: WalkQueue,
    h: &mut [Gf],
) -> bool {
    // The walk's order: whole 1/4096 m of height, then the point's index (the same order on every host).
    let key = |z: Gf| (z * Gf::from_i64(4_096) + Gf::HALF).to_i64_floor();
    let mut room = true;
    for p in 0..h.len() {
        if state[p] & WALK_PINNED != 0 {
            h[p] = base[p];
            room &= queue.push(key(h[p]), p);
        }
    }
    while let Some(c) = queue.pop() {
        if state[c] & WALK_DONE != 0 {
            continue;
        }
        state[c] |= WALK_DONE;
        let (a, b) = (graph.start[c] as usize, graph.start[c + 1] as usize);
        for (&m, &l) in graph.adj[a..b].iter().zip(&len[a..b]) {
            let m = m as usize;
            let sm = state[m];
            if sm & (WALK_DONE | WALK_PINNED) != 0 {
                continue;
            }
            let z = relax.height(m, h[c], l);
            if sm & WALK_SET == 0 || z < h[m] {
                h[m] = z;
                state[m] = sm | WALK_SET;
                room &= queue.push(key(z), m);
            }
        }
    }
    // A point no pinned point reaches (none in a connected domain) keeps its base.
    for p in 0..h.len() {
        if state[p] & WALK_SET == 0 {
            h[p] = base[p];
        }
    }
    room
}

fn least_heights_by(d: &Domain, t: &Tree, slopes: &[Gf], contact: Option<&Layers>, h: &mut [Gf]) {
    // ★ (B381) Each point's three states in one byte (one read a neighbour where three lists and the tree's receiver took four).
    let state: Vec<u8> = d
        .outlet
        .iter()
        .zip(&t.recv)
        .map(|(&o, &r)| u8::from(o | (r == NONE)) * (WALK_PINNED | WALK_SET))
        .collect();
    let relax = contact.map_or(Relax::Slopes(slopes), Relax::Contact);
    least_walk(&d.graph, &d.geom.len, &d.base, state, relax, h);
}

/// The walk ([`walk`]) on the words' queue, walked again on the pairs' where a key had no room in a word: the same heights.
fn least_walk(
    graph: &Graph,
    len: &[Gf],
    base: &[Gf],
    state: Vec<u8>,
    relax: Relax<'_>,
    h: &mut [Gf],
) {
    if !walk(
        graph,
        len,
        base,
        state.clone(),
        relax,
        WalkQueue::words(h.len()),
        h,
    ) {
        let pairs = WalkQueue::Pairs(std::collections::BinaryHeap::new());
        walk(graph, len, base, state, relax, pairs, h);
    }
}

/// The largest move of a held node's mean between two passes.
fn moved_max(d: &Domain, now: &[Gf], last: &[Gf]) -> Gf {
    (0..d.nodes.len())
        .filter(|&k| d.held[k])
        .map(|k| (now[k] - last[k]).abs())
        .fold(Gf::ZERO, Gf::greater)
}

/// The clamp-free half step (B23): each held node's rise times (row/mean)^(n/2), both heights over the node's own base
/// level, a node over its base level only. A node whose mean stays over a row it cannot reach (its points already flat on
/// their outlets) has the law's own limit, a rise of nought; the word keeps it at the smallest positive normal number, so
/// its logarithm stays finite — the floor the steady pass gives the flow (`q.greater(tiny)`). MEASURED before (2026-10-18,
/// the basin lake's tiles): such a rise shrank by 0.0016 a round, reached nought after about a hundred rounds, and its
/// logarithm made every height downstream a NaN.
fn half_step(d: &Domain, u: &mut [Gf], means: &[Gf]) {
    // ★ B354's bench (2): the step at a quarter of the law's exponent (a diagnosis, never the game's).
    let half_n = Gf::from_f64(if rounds_bench() & 2 != 0 { 0.25 } else { 0.5 } * JOINT_N);
    let tiny = Gf::from_f64(f64::MIN_POSITIVE);
    for (k, &mean) in means.iter().enumerate() {
        let r = d.node_ref[k] as usize;
        let b = d.node_base[k];
        if d.held[k] && mean > b && r < u.len() {
            u[r] = (u[r] * ((d.node_z[k] - b) / (mean - b)).powf_fine(half_n)).greater(tiny);
        }
    }
}

/// The heights on `d` after `rounds` rounds from the rises `u` (one a read node, `d.refs`' order) and the start `h`, the
/// drainage REBUILT every pass; returns each round's passes. The coarse start's method.
pub fn rounds(d: &Domain, u: &mut [Gf], h: &mut [Gf], rounds: usize) -> Vec<usize> {
    let settle = Gf::from_f64(SETTLE_M);
    let mut log = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let up = point_rises(d, u);
        let mut last = node_means(d, h);
        let mut passes = 0;
        while passes < MAX_PASSES {
            passes += 1;
            let t = tree(h, &d.outlet, &d.graph, &d.geom.len);
            let q = accumulate(&t, &d.water);
            steady_pass(d, &t, &q, &up, h);
            let now = node_means(d, h);
            let moved = moved_max(d, &now, &last);
            last = now;
            if moved <= settle {
                break;
            }
        }
        log.push(passes);
        half_step(d, u, &last);
    }
    log
}

/// The drainage of the heights `h` on `d` and each point's ln(K·q) on it (the flow is fixed until the next rebuild).
fn network(d: &Domain, h: &[Gf]) -> (Tree, Vec<Gf>) {
    let t = super::tree::tree_on(h, &d.outlet, &d.graph, &d.geom.len, d.cores.threads());
    let (k_lp, tiny) = (Gf::from_f64(JOINT_K_LP), Gf::from_f64(f64::MIN_POSITIVE));
    let ln_kq = accumulate(&t, &d.water)
        .iter()
        .map(|&qc| (k_lp * qc.greater(tiny)).ln_fine())
        .collect();
    (t, ln_kq)
}

/// ★ THE FINE ROUNDS (ruling B92, 2026-10-13, amended the same day): each round is ONE exact pass of the joint law's
/// steady state on the drainage (B77's "the stream law's analytic solution on a drainage network built first") and the
/// half step of the rises; the drainage is built again after every [`REBUILD_ROUNDS`] rounds, so a divide's two sides
/// meet again by capture; the rounds stop when no held node's mean moves more than [`SETTLE_M`] (the settle law), within
/// [`FINE_ROUND_BOUND`]. Returns the rounds run. MEASURED before B92 (the bench `fine_settle_bench`): rebuilt every PASS,
/// the drainage never stopped capturing (~1 % of the points changed their receiver in every pass), so every round ended
/// at its pass limit mid-drift.
///
/// **Example.** A 128 m tile beside the home berth: the drainage of its start is built, two rounds run on it, it is built
/// again from their heights, and after 78 rounds no node's mean moves 5 m; a ridge between two valleys that drain apart
/// stays one ridge, because the higher side's points drain over it once the drainage is built again.
pub fn fine_rounds(d: &Domain, u: &mut [Gf], h: &mut [Gf]) -> usize {
    fine_rounds_within(d, u, h, FINE_ROUND_BOUND)
}

/// ★ THE ROUNDS' TRACE (a bench's reading, ruling B354: why the 128 m rounds no longer settle): when switched on, each fine round's
/// settle reading — the largest held node mean's move, metres — is kept, a `NaN` at each call's start; the game never switches it on.
static ROUNDS_TRACE: std::sync::Mutex<Option<Vec<f64>>> = std::sync::Mutex::new(None);

/// Switch [`ROUNDS_TRACE`] on (empty) or off.
pub fn trace_rounds(on: bool) {
    if let Ok(mut t) = ROUNDS_TRACE.lock() {
        *t = on.then(Vec::new);
    }
}

/// The settle readings kept since the trace was switched on (emptied).
#[must_use]
pub fn take_rounds_trace() -> Vec<f64> {
    ROUNDS_TRACE
        .lock()
        .ok()
        .and_then(|mut t| t.as_mut().map(std::mem::take))
        .unwrap_or_default()
}

/// ★ THE ROUNDS' NODES (B354's bench): each round, how many held nodes moved past the settle law, the largest mover's index
/// and its mean before and after (`NaN`-free; kept beside [`ROUNDS_TRACE`] when it is on).
static ROUNDS_NODES: std::sync::Mutex<Vec<(usize, usize, f64, f64)>> =
    std::sync::Mutex::new(Vec::new());

/// The rounds' nodes kept since the trace was switched on (emptied).
#[must_use]
pub fn take_rounds_nodes() -> Vec<(usize, usize, f64, f64)> {
    ROUNDS_NODES
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

fn trace_nodes(d: &Domain, now: &[Gf], last: &[Gf]) {
    let on = ROUNDS_TRACE.lock().is_ok_and(|t| t.is_some());
    if !on {
        return;
    }
    let settle = Gf::from_f64(SETTLE_M);
    let mut over = 0usize;
    let mut top = (0usize, Gf::ZERO);
    for k in (0..d.nodes.len()).filter(|&k| d.held[k]) {
        let m = (now[k] - last[k]).abs();
        if m > settle {
            over += 1;
        }
        if m > top.1 {
            top = (k, m);
        }
    }
    if let Ok(mut v) = ROUNDS_NODES.lock() {
        v.push((over, top.0, last[top.0].to_f64(), now[top.0].to_f64()));
    }
    // The hold's error after the round: each held node's mean less its own height (the rises' target, `half_step`).
    let (mut worst, mut sq, mut n, mut far) = (0.0f64, 0.0f64, 0usize, 0usize);
    for k in (0..d.nodes.len()).filter(|&k| d.held[k]) {
        let e = (now[k] - d.node_z[k]).to_f64();
        worst = if e.abs() > worst.abs() { e } else { worst };
        sq += e * e;
        n += 1;
        far += usize::from(e.abs() > 10.0 * SETTLE_M);
    }
    if let Ok(mut v) = ROUNDS_HOLD.lock() {
        v.push((worst, (sq / n.max(1) as f64).sqrt(), far, n));
    }
}

static ROUNDS_HOLD: std::sync::Mutex<Vec<(f64, f64, usize, usize)>> =
    std::sync::Mutex::new(Vec::new());

/// The rounds' hold errors kept since the trace was switched on (emptied): each round's worst node mean less its height, the
/// error's root mean square, the nodes off by more than ten settle readings, and the held nodes (m).
#[must_use]
pub fn take_rounds_hold() -> Vec<(f64, f64, usize, usize)> {
    ROUNDS_HOLD
        .lock()
        .map(|mut v| std::mem::take(&mut *v))
        .unwrap_or_default()
}

/// ★ B354's diagnosis switches (a bench's, never the game's): 1 freezes the fine rounds' drainage after round 60, 2 takes the
/// rises' step at a quarter of the law's exponent.
static ROUNDS_BENCH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Set [`ROUNDS_BENCH`]'s bits.
pub fn set_rounds_bench(bits: u32) {
    ROUNDS_BENCH.store(bits, std::sync::atomic::Ordering::Relaxed);
}

fn rounds_bench() -> u32 {
    ROUNDS_BENCH.load(std::sync::atomic::Ordering::Relaxed)
}

fn trace_round(moved: f64) {
    if let Ok(mut t) = ROUNDS_TRACE.lock()
        && let Some(v) = t.as_mut()
    {
        v.push(moved);
    }
}

/// [`fine_rounds`] within `bound` rounds: the rounds run, `bound` when the settle law never held.
fn fine_rounds_within(d: &Domain, u: &mut [Gf], h: &mut [Gf], bound: usize) -> usize {
    trace_round(f64::NAN);
    let settle = Gf::from_f64(SETTLE_M);
    let (mut t, mut ln_kq) = network(d, h);
    let mut last = node_means(d, h);
    // ★ B208 (BENCH ONLY): the epoch's glaciers on each network.
    let mut ice_top = vec![Gf::ZERO; h.len()];
    let mut terms = d.ice.as_ref().map(|f| glacial_terms(d, &t, h, &ice_top, f));
    // ★ B354's bench (4): the rock read at the heights of round 60, frozen (a diagnosis, never the game's).
    let mut rock_h: Option<Vec<Gf>> = None;
    let mut last_slopes: Option<Vec<Gf>> = None;
    // ★ THE CONTACT RULE ON THE COLUMN THE LEVEL RESOLVES (ruling B354; B231's rule, B262/B203's reading of the formations under
    // the level's vertical resolution, tan 35° × the cell): each point's layers once a solve. MEASURED on the bench (three tiles):
    // the rounds read the rock at each point's last height and never settled (a limit cycle of 100–650 m between beds; every tile at
    // the 180-round bound, 23–26 s); with the rule they settle in 6, 14 and 162 rounds (4, 5 and 26 s). B354's bench (64): off.
    let mut resolved: Option<Layers> = (rounds_bench() & 64 == 0)
        .then_some(d.columns.as_ref())
        .flatten()
        .map(|cols| {
            // B354's bench (128): every stretch its own layer (no reading of the thin beds as one).
            let w = if rounds_bench() & 128 != 0 {
                Gf::ZERO
            } else {
                Gf::from_f64(TAN_REPOSE) * Gf::from_i64(1i64 << d.rung)
            };
            Layers::of(cols, w)
        });
    for round in 1..=bound {
        if rounds_bench() & 4 != 0 && round == 61 {
            rock_h = Some(h.to_vec());
        }
        // ★ (B381) The slopes only where something reads them: the walk without the contact rule, the bench's ice, creep or last
        // slope's window; the contact rule's own on every layer ([`Layers::set_slopes`]).
        let mut slopes = if resolved.is_none()
            | terms.is_some()
            | d.creep.is_some()
            | (rounds_bench() & 16 != 0)
        {
            round_slopes(
                d,
                u,
                &ln_kq,
                rock_h.as_deref().unwrap_or(h),
                last_slopes.as_deref(),
            )
        } else {
            Vec::new()
        };
        if let Some(gt) = &terms {
            epoch_slopes(d, u, &ln_kq, h, gt, &mut slopes);
        }
        if let Some(c) = &d.creep {
            creep_slopes(d, &t, u, c, &mut slopes);
        }
        match &mut resolved {
            Some(layers) => {
                let ln_u: Vec<Gf> = u.iter().map(|x| x.ln_fine()).collect();
                layers.set_slopes(&|p| rise_less_flow(d, &ln_u, &ln_kq, p), d.cores.threads());
                least_heights_by(d, &t, &slopes, Some(layers), h);
            }
            None => least_heights(d, &t, &slopes, h),
        }
        if let Some(gt) = &terms {
            hang(d, &t, &slopes, gt, h);
        }
        last_slopes = Some(slopes);
        let now = node_means(d, h);
        let moved = moved_max(d, &now, &last);
        trace_round(moved.to_f64());
        trace_nodes(d, &now, &last);
        half_step(d, u, &now);
        last = now;
        if moved <= settle {
            return round;
        }
        // ★ B354's bench (1): the drainage frozen after round 60 (a diagnosis, never the game's).
        if round % REBUILD_ROUNDS == 0 && !(rounds_bench() & 1 != 0 && round > 60) {
            (t, ln_kq) = network(d, h);
            if let Some(f) = &d.ice {
                if let Some(gt) = &terms {
                    ice_top.clone_from(&gt.ice);
                }
                terms = Some(glacial_terms(d, &t, h, &ice_top, f));
            }
        }
    }
    bound
}

/// ★ B208 (BENCH ONLY): each point under the epoch's ice takes [`epoch_slope`] in place of the river's alone.
fn epoch_slopes(
    d: &Domain,
    u: &[Gf],
    ln_kq: &[Gf],
    h: &[Gf],
    gt: &GlacialTerms,
    slopes: &mut [Gf],
) {
    let tan = Gf::from_f64(TAN_REPOSE);
    let ln_u: Vec<Gf> = u.iter().map(|x| x.ln_fine()).collect();
    for p in 0..slopes.len() {
        if gt.g[p] <= Gf::ZERO && gt.free[p] >= Gf::ONE {
            continue;
        }
        let mut l = Gf::ZERO;
        for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
            l += d.wval[t] * ln_u[d.wnode[t] as usize];
        }
        let k = d.beds.erodibility_on(h[p], d.ground(p));
        slopes[p] = epoch_slope(
            gt.free[p],
            ln_kq[p].exp_fine() * k,
            gt.g[p],
            l.exp_fine(),
            tan,
        );
    }
}

/// ★ B208 (BENCH ONLY): a TRIBUTARY CHANNEL outside every warm swath whose receiver lies in one stands over the receiver's
/// time-weighted ice surface (Hergarten 2021 §6), not its bed — the hanging valley; a hillside point beside the swath (one
/// standing at the hold, no channel) rises from the trough's floor at its slope — the trough's wall. Again from the outlets up.
fn hang(d: &Domain, t: &Tree, slopes: &[Gf], gt: &GlacialTerms, h: &mut [Gf]) {
    let tan = Gf::from_f64(TAN_REPOSE);
    for &c in &t.order {
        let c = c as usize;
        let r = t.recv[c];
        if d.outlet[c] || r == NONE {
            continue;
        }
        let channel = slopes[c] < tan;
        let lift = if channel && gt.ice[c] <= Gf::ZERO {
            gt.ice[r as usize]
        } else {
            Gf::ZERO
        };
        h[c] = h[r as usize] + lift + slopes[c] * t.link[c];
    }
}

/// ★ WHERE A TILE'S WATER ENDS ITS RIVERS (the one-volume revision §3.2; ruling B105 item 1, Q1 (b)): the rule the
/// domain's outlets follow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutletRule {
    /// Today's (the world's FINE_VERSION 3): every point whose smooth base stands under the sea's level, the 8 km
    /// rivers' exits at the rim, and the rim's lowest point where neither stands.
    Today,
    /// ★ EVERY STANDING WATER'S POINTS UNDER ITS LEVEL (B105 Q1 (b); bench only until the world move): each water spreads
    /// from its own 8 km nodes through the points whose smooth base stands under its level — the sea at its level from
    /// the ocean's nodes, each lake at its water word from its own nodes — so a shore follows the base's own contour,
    /// never a node square, and a pocket under the sea's level no path joins to the ocean is no sea; a dry end node's
    /// points under its own row are its floor; the 8 km rivers' exits at the rim stay, each at its bed
    /// ([`exits_at_bed`]).
    StandingWater,
    /// ★ THE DROWNED BASIN (the lake floor design; the game's rule since ruling B118): the solve takes every lake's basin
    /// as LAND that drains along the lake's own tree to its deepest node ([`Waters::drowned_receiver`]; the pit's floor
    /// the basin's outlet inside the lake, a dry end's rule; a link leaving the domain an exit, [`drowned_exits`]), and the
    /// water map then floods that eroded ground at the lake's level — so a shore follows the drowned valleys, never the
    /// smooth 8 km surface's contour. The sea, the rivers' exits and the dry ends stay as [`OutletRule::StandingWater`]
    /// has them.
    Drowned,
    /// ★ THE RIVERS END AT THE LAKE (ruling B120 Part 1, Powell 1875's base level; bench only until the owner's look): the
    /// tile is solved as [`OutletRule::Drowned`] (the shape the basin had when its water rose), then every point under a
    /// lake's level becomes an outlet AT that level — the water's surface is the base level — and the land over it is solved
    /// again from there, so a river ends at the lake's surface and nothing is cut under it; the points under the water keep
    /// the drowned basin's floor.
    Graded,
    /// ★ THE DELTAS (ruling B121 Part 3; Gilbert 1885; bench only until the owner's look): the tile is solved as
    /// [`OutletRule::Drowned`] on THE BEDROCK — the artifact the caller hands in is [`bedrock_view`]'s, every lake record's
    /// laid rock taken off its row — and the rock is then laid back by [`delta_fans`]: each river's share of its lake's
    /// rock builds a delta from its mouth, its top at the lake's level, its front at the angle its grain rests at.
    Deltas,
}

/// ★ THE STANDING WATERS A SOLVE READS (rulings B105 Q1 (b), B115): each macro node's standing water in quarter metres
/// over the sea — the sea at nought; a lake at its FINE level where `levels` names its lake (its id: the lowest node index
/// of the connected nodes under its word, [`super::spill::lake_ids`]' rule), else at its 8 km word; none on dry ground,
/// and none on a lake node whose own row stands at or over its lake's fine level (its floor dry under the lowered lake).
///
/// **Example.** The basin lake stands at −2 002 m on the 8 km world; with its fine level −2 721 m named, a node of its
/// floor at −2 500 m reads no water (dry land that drains to the lowered lake), and a node at −3 100 m reads −2 721 m.
pub struct Waters<'a> {
    lattice: &'a MacroLattice,
    artifact: &'a Artifact,
    levels: &'a BTreeMap<u32, i32>,
    /// [`OutletRule::Drowned`]'s view for the solve: every lake's basin is land.
    drowned: bool,
    ids: std::cell::RefCell<BTreeMap<u32, u32>>,
    members: std::cell::RefCell<BTreeMap<u32, std::sync::Arc<Vec<u32>>>>,
    /// [`OutletRule::Drowned`]'s drainage inside each lake: every lake node's receiver on the way to the lake's pit.
    trees: std::cell::RefCell<BTreeMap<u32, std::sync::Arc<BTreeMap<u32, u32>>>>,
}

impl<'a> Waters<'a> {
    /// The waters of `artifact` with the lakes' fine `levels` (lake id → quarter metres over the sea; empty: every lake at
    /// its 8 km word).
    #[must_use]
    pub fn new(
        lattice: &'a MacroLattice,
        artifact: &'a Artifact,
        levels: &'a BTreeMap<u32, i32>,
    ) -> Waters<'a> {
        Waters {
            lattice,
            artifact,
            levels,
            drowned: false,
            ids: std::cell::RefCell::new(BTreeMap::new()),
            members: std::cell::RefCell::new(BTreeMap::new()),
            trees: std::cell::RefCell::new(BTreeMap::new()),
        }
    }

    /// [`OutletRule::Drowned`]'s view of the same waters for the solve: every lake's basin is land.
    #[must_use]
    pub fn drowned(mut self) -> Waters<'a> {
        self.drowned = true;
        self
    }

    /// ★ A LAKE'S DEEPEST NODE: the lowest row among its nodes (the lower index on a tie) — the drowned basin's outlet.
    #[must_use]
    pub fn lake_pit(&self, lake: u32) -> u32 {
        let nodes = self.lake_nodes(lake);
        nodes
            .iter()
            .copied()
            .min_by_key(|&k| (self.artifact.rows[k as usize].z_m, k))
            .unwrap_or(lake)
    }

    /// ★ THE DROWNED BASIN'S DRAINAGE (the lake floor design, ruling B118; 2026-10-19): under [`OutletRule::Drowned`] a
    /// lake node's receiver on the way to its lake's pit — the pit's own is [`NO_NODE`] — so a tile whose domain does not
    /// hold the pit still drains its part of the basin, through an exit at its rim as a river leaves a tile; `None` for a
    /// node no lake holds, or outside the drowned view. The tree is a priority flood from the pit over the lake's nodes
    /// (each node reached through the lowest pass of rows, ties by the node's index): one answer on every host. MEASURED
    /// before (the drowned bench at 3,96,22): a tile without the pit filled its part of the basin lake to its domain's
    /// lowest rim point — a dry plate of 17 nodes at exactly −1 707.8 m, a kilometre over their own rows.
    #[must_use]
    pub fn drowned_receiver(&self, node: u32) -> Option<u32> {
        if !self.drowned || !self.under_lake(node) {
            return None;
        }
        let lake = self.lake_of(node);
        let tree = {
            let cached = self.trees.borrow().get(&lake).map(std::sync::Arc::clone);
            match cached {
                Some(t) => t,
                None => {
                    let t = std::sync::Arc::new(self.lake_tree(lake));
                    self.trees
                        .borrow_mut()
                        .insert(lake, std::sync::Arc::clone(&t));
                    t
                }
            }
        };
        tree.get(&node).copied()
    }

    /// The drowned lake's tree: each of its nodes' receiver toward its pit ([`Self::drowned_receiver`]).
    fn lake_tree(&self, lake: u32) -> BTreeMap<u32, u32> {
        use std::cmp::Reverse;
        let nodes = self.lake_nodes(lake);
        let members: std::collections::BTreeSet<u32> = nodes.iter().copied().collect();
        let z = |k: u32| self.artifact.rows[k as usize].z_m;
        let pit = self.lake_pit(lake);
        let mut receiver = BTreeMap::from([(pit, NO_NODE)]);
        let mut heap = std::collections::BinaryHeap::from([Reverse((z(pit), pit))]);
        while let Some(Reverse((h, k))) = heap.pop() {
            for m in self.lattice.neighbours(k) {
                if m != NO_NODE && members.contains(&m) && !receiver.contains_key(&m) {
                    receiver.insert(m, k);
                    heap.push(Reverse((h.max(z(m)), m)));
                }
            }
        }
        receiver
    }

    /// Whether the node is the sea's (its facies; the sea's level is the body's, never its row's water word).
    #[must_use]
    pub fn sea(&self, node: u32) -> bool {
        use crate::artifact::FACIES_SHIFT;
        (self.artifact.rows[node as usize].receiver_facies >> FACIES_SHIFT)
            & crate::solve::FACIES_SEA
            != 0
    }

    /// Whether the node lies under a lake on the 8 km world (its word over its row, not the sea).
    pub fn under_lake(&self, node: u32) -> bool {
        let r = &self.artifact.rows[node as usize];
        !self.sea(node) && r.water_m != crate::artifact::DRY_M && r.water_m > r.z_m
    }

    /// ★ THE LAKE of a lake node: the lowest node index of the connected nodes under its word (eight neighbours), found
    /// once by a walk over the lake and kept.
    #[must_use]
    pub fn lake_of(&self, node: u32) -> u32 {
        if let Some(&id) = self.ids.borrow().get(&node) {
            return id;
        }
        let word = self.artifact.rows[node as usize].water_m;
        let mut members = vec![node];
        let mut seen = std::collections::BTreeSet::from([node]);
        let mut i = 0;
        while i < members.len() {
            for m in self.lattice.neighbours(members[i]) {
                if m != NO_NODE
                    && self.artifact.rows[m as usize].water_m == word
                    && self.under_lake(m)
                    && seen.insert(m)
                {
                    members.push(m);
                }
            }
            i += 1;
        }
        members.sort_unstable();
        let id = members.first().copied().unwrap_or(node);
        let mut ids = self.ids.borrow_mut();
        for &m in &members {
            ids.insert(m, id);
        }
        self.members
            .borrow_mut()
            .insert(id, std::sync::Arc::new(members));
        id
    }

    /// A lake's nodes, in index order (`lake` its id).
    #[must_use]
    pub fn lake_nodes(&self, lake: u32) -> std::sync::Arc<Vec<u32>> {
        let id = self.lake_of(lake);
        std::sync::Arc::clone(self.members.borrow().get(&id).expect("a walked lake"))
    }

    /// ★ THE TILES WHOSE RASTER HOLDS A LAKE'S CELLS: each tile of a lake node or of a node beside one (a raster reaches
    /// half a node past its tile, [`BUFFER_NODES`]), so the lake's spill is read over all of them.
    #[must_use]
    pub fn lake_tiles(&self, lake: u32) -> std::collections::BTreeSet<TileKey> {
        let tile = |node: u32| {
            let (face, ni, nj) = self.lattice.split(node);
            TileKey {
                face,
                tx: ni.div_euclid(TILE_NODES),
                ty: nj.div_euclid(TILE_NODES),
            }
        };
        let mut out = std::collections::BTreeSet::new();
        for &k in self.lake_nodes(lake).iter() {
            out.insert(tile(k));
            for m in self.lattice.neighbours(k) {
                if m != NO_NODE {
                    out.insert(tile(m));
                }
            }
        }
        out
    }

    /// ★ THE LAKES IN A TILE'S DOMAIN (the tile and its buffer, [`BUFFER_NODES`] a side): every lake with a node there —
    /// the lakes whose level the tile's solve reads.
    #[must_use]
    pub fn domain_lakes(&self, key: TileKey) -> std::collections::BTreeSet<u32> {
        let edge = self.lattice.edge as i32;
        let side = TILE_NODES + 2 * BUFFER_NODES;
        let (ni0, nj0) = (
            key.tx * TILE_NODES - BUFFER_NODES,
            key.ty * TILE_NODES - BUFFER_NODES,
        );
        let mut out = std::collections::BTreeSet::new();
        for b in nj0..nj0 + side {
            for a in ni0..ni0 + side {
                if let Some(c) = chart_cell(key.face, a, b, edge)
                    && let Some(face) = Face::from_index(c.face)
                {
                    let node = self.lattice.index(face, c.i, c.j);
                    if self.under_lake(node) {
                        out.insert(self.lake_of(node));
                    }
                }
            }
        }
        out
    }

    /// ★ THE NODE'S STANDING WATER, quarter metres over the sea (see the type's head).
    #[must_use]
    pub fn level_q(&self, node: u32) -> Option<i32> {
        if self.sea(node) {
            return Some(0);
        }
        if !self.under_lake(node) || self.drowned {
            return None;
        }
        let r = &self.artifact.rows[node as usize];
        let sea = i32::from(self.artifact.sea_m);
        let word = 4 * (i32::from(r.water_m) - sea);
        if self.levels.is_empty() {
            return Some(word);
        }
        let level = self
            .levels
            .get(&self.lake_of(node))
            .copied()
            .unwrap_or(word);
        (4 * (i32::from(r.z_m) - sea) < level).then_some(level)
    }

    /// ★ A LAKE'S LEVEL by its id: its fine level where `levels` names it, else its 8 km word (quarter metres over the sea).
    #[must_use]
    pub fn lake_level_q(&self, lake: u32) -> i32 {
        let word = 4
            * (i32::from(self.artifact.rows[lake as usize].water_m)
                - i32::from(self.artifact.sea_m));
        self.levels.get(&lake).copied().unwrap_or(word)
    }

    /// ★ THE BASE OF A LOWERED LAKE'S DRY FLOOR (ruling B115; Powell 1875): a lake node that its lake's fine level leaves
    /// dry is land that drains into that lake, so its base level is the lake's fine level (metres over the sea) — never a
    /// dry end's playa, though the 8 km world gives a closed lake's nodes no receiver. MEASURED before (2026-10-18, the
    /// owner's window over the basin lake, *"Doesn't look believable"*): all 255 nodes of the closed basin lake end their
    /// water; the 162 left dry at −2 721 m each stood as a smooth flat plate one node square wide, so straight node edges
    /// crossed the lake.
    fn lowered_base_m(&self, node: u32) -> Option<Gf> {
        if !self.under_lake(node) || self.level_q(node).is_some() {
            return None;
        }
        let lake = self.lake_of(node);
        if self.drowned {
            // The drowned basin drains to its deepest node: that node's floor is the base.
            let pit = self.lake_pit(lake);
            let sea = i32::from(self.artifact.sea_m);
            return Some(Gf::from_i32(
                i32::from(self.artifact.rows[pit as usize].z_m) - sea,
            ));
        }
        Some(Gf::from_i32(self.lake_level_q(lake)) / Gf::from_i64(4))
    }

    /// Whether a node is a DRY END for the solve: no water and no receiver — and on a lake's floor only the drowned
    /// basin's deepest node (a lowered lake's dry floor drains into its lake).
    fn dry_end(&self, node: u32) -> bool {
        if self.level_q(node).is_some() {
            return false;
        }
        if self.under_lake(node) {
            return self.drowned && node == self.lake_pit(self.lake_of(node));
        }
        self.ends_dry(node) && self.dry_pit(node) == node
    }

    /// Whether the 8 km world ends a node's water on dry ground: no water, no receiver.
    fn ends_dry(&self, node: u32) -> bool {
        !self.sea(node)
            && !self.under_lake(node)
            && self.artifact.rows[node as usize].receiver_facies & RECEIVER_NONE != 0
    }

    /// ★ THE PIT A DRY HOLLOW'S NODE DRAINS TO (Powell 1875; ruling B116's bench): the 8 km world ends the water of EVERY
    /// node of a dry hollow, not of its lowest alone, so from a node that ends dry the path goes down to its lowest
    /// neighbour that also ends dry and stands lower (the lower index on a tie), until none does — that node is the
    /// hollow's pit, and only it keeps a dry end's playa; the others are land whose base level is the pit's floor.
    /// MEASURED before (2026-10-19, the home planet): 6 584 nodes end dry, 5 451 of them in 148 clusters of more than one
    /// node (the largest 2 322 and 1 106), and every one stood as a smooth playa a node square wide — the broad smooth
    /// floors with straight edges in every picture of the basins.
    #[must_use]
    pub fn dry_pit(&self, node: u32) -> u32 {
        let z = |k: u32| self.artifact.rows[k as usize].z_m;
        let mut at = node;
        for _ in 0..self.lattice.node_count() {
            let lower = self
                .lattice
                .neighbours(at)
                .into_iter()
                .filter(|&m| m != NO_NODE && self.ends_dry(m) && z(m) < z(at))
                .min_by_key(|&m| (z(m), m));
            match lower {
                Some(m) => at = m,
                None => return at,
            }
        }
        at
    }

    /// The node's standing water in metres over the sea.
    fn level_m(&self, node: u32) -> Option<Gf> {
        self.level_q(node)
            .map(|q| Gf::from_i32(q) / Gf::from_i64(4))
    }
}

/// ★ THE POINTS UNDER EACH LAKE (ruling B120 Part 1): each lake's level spread from its own nodes' points under it through
/// the points of `h` under it (the sea keeps its own rule); `None` for a point no lake's water reaches.
fn lake_points(d: &Domain, waters: &Waters<'_>, h: &[Gf]) -> Vec<Option<Gf>> {
    let n = d.dirs.len();
    let level: Vec<Option<Gf>> = d
        .nodes
        .iter()
        .map(|&k| waters.under_lake(k).then(|| waters.level_m(k)).flatten())
        .collect();
    let mut out: Vec<Option<Gf>> = vec![None; n];
    let mut levels: Vec<Gf> = level.iter().flatten().copied().collect();
    levels.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    levels.dedup();
    for lam in levels {
        let mut stack: Vec<usize> = (0..n)
            .filter(|&p| level[d.pnode[p] as usize] == Some(lam) && h[p] < lam && out[p].is_none())
            .collect();
        for &p in &stack {
            out[p] = Some(lam);
        }
        while let Some(p) = stack.pop() {
            for &q in d.graph.neighbours(p) {
                let q = q as usize;
                if out[q].is_none() && h[q] < lam {
                    out[q] = Some(lam);
                    stack.push(q);
                }
            }
        }
    }
    out
}

/// ★ THE LAND GRADED TO ITS LAKES AND THE FLOOR FILLED (ruling B120 Parts 1–2; Powell 1875, Davis 1899/1902; the infill
/// of Einsele & Hinderer 1997, focused to the deep floor, Lehman 1975 / Hilton 1985): after the drowned basin's rounds,
/// every point under a lake becomes an outlet at the lake's level and the rounds run again, so the land's rivers end at the
/// water's surface (a node with a point under the water is not held). The floor under the water is then the drowned basin's
/// FILLED from the bottom up to the 8 km world's own floor — its smooth surface `smooth`, the rows the 8 km solve leaves
/// after it kept each closed basin's rock (B51) — and never over the lake's level: a canyon under the water fills to a flat
/// floor, a rock spur over the fill stays a shoal or an island, and a drowned arm outside the 8 km lake fills to the
/// lake's level, a flat valley floor (Davis: as the delta builds forward the valley floor aggrades). Returns the rounds run.
fn graded_rounds(
    d: &mut Domain,
    waters: &Waters<'_>,
    smooth: &[Gf],
    u: &mut [Gf],
    h: &mut [Gf],
) -> usize {
    let under = lake_points(d, waters, h);
    let floor: Vec<Gf> = h.to_vec();
    for (p, lam) in under.iter().enumerate() {
        if let Some(lam) = *lam {
            d.outlet[p] = true;
            d.base[p] = lam;
            h[p] = lam;
            d.held[d.pnode[p] as usize] = false;
        }
    }
    let rounds = fine_rounds(d, u, h);
    for (p, lam) in under.iter().enumerate() {
        if let Some(lam) = *lam {
            h[p] = floor[p].greater(smooth[p]).lesser(lam);
        }
    }
    rounds
}

/// ★ THE BEDROCK UNDER THE LAKES (ruling B121 Part 3; bench only until the owner's look): `artifact` with each lake
/// record's laid rock taken off its node's row (the 8 km solve laid it there since the node joined its lake), and each
/// record node the rock had filled up to its lake's level — dry on the rows — given the word of the lake beside it, so the
/// 128 m solve shapes the basin the water rose into and [`delta_fans`] lays the rock back by its own law. A record node
/// no lake word reaches keeps its row.
///
/// **Example.** A node of an old lake that 310 m of rock filled up to the lake's level reads 310 m lower and under the
/// lake; its neighbour, still 40 m under the water with 12 m laid, reads 52 m under it.
#[must_use]
pub fn bedrock_view(artifact: &Artifact, lattice: &MacroLattice) -> Artifact {
    use crate::artifact::DRY_M;
    let mut bed = artifact.clone();
    let none = BTreeMap::new();
    let waters = Waters::new(lattice, artifact, &none);
    // Each record node's lake word: its own where the rows hold it under its water, else that of a record node beside
    // it, walked out from the lakes' own nodes in node order.
    let mut queue: std::collections::VecDeque<u32> = artifact
        .lakes
        .iter()
        .map(|r| r.node)
        .filter(|&k| waters.under_lake(k))
        .collect();
    let mut word: BTreeMap<u32, i16> = queue
        .iter()
        .map(|&k| (k, artifact.rows[k as usize].water_m))
        .collect();
    while let Some(k) = queue.pop_front() {
        let w = word[&k];
        for m in lattice.neighbours(k) {
            if m != NO_NODE
                && !word.contains_key(&m)
                && artifact.rows[m as usize].water_m == DRY_M
                && artifact.lake_record(m).is_some()
            {
                word.insert(m, w);
                queue.push_back(m);
            }
        }
    }
    for r in &artifact.lakes {
        let Some(&w) = word.get(&r.node) else {
            continue;
        };
        let row = &mut bed.rows[r.node as usize];
        let laid_m = i16::try_from(r.laid_q.div_ceil(4)).unwrap_or(i16::MAX);
        row.z_m = row.z_m.saturating_sub(laid_m);
        row.water_m = w;
    }
    bed
}

/// The submerged weight of a quartz grain over the water's, `s − 1` (quartz 2 650 kg/m³ in water 1 000 kg/m³; the
/// calibration body Earth's rivers, whose sand and gravel are mostly quartz).
const SUBMERGED_RATIO: f64 = 1.65;
/// The water's kinematic viscosity, m²/s (water at 20 °C).
const WATER_NU_M2_S: f64 = 1.0e-6;
/// The grain the water holds in cohesion under, metres: the sand–silt limit of Wentworth 1922 (63 µm).
const MUD_LIMIT_M: f64 = 63.0e-6;
/// ★ THE FRONT OF A MUD DELTA (Adams, Schlager & Anselmetti 2001, *Sedimentology* 48:661–679, the Swiss lakes' deltas):
/// fine-grained delta slopes stand at about 10°, `tan 10°`; sand and gravel rest at their angle of repose
/// ([`TAN_REPOSE`], the talus law's 35°).
const TAN_MUD_FRONT: f64 = 0.1763;

/// ★ THE RIVER'S COMPETENCE (Shields 1936; the critical Shields number by Soulsby & Whitehouse 1997,
/// `θcr = 0.30/(1 + 1.2·D*) + 0.055·(1 − e^(−0.020·D*))`, `D* = D·((s−1)·g/ν²)^(1/3)`): the largest grain, metres, a
/// river of mean depth `depth_m` on the slope `slope` moves — the fixed point of `D = depth·S / ((s−1)·θcr(D))` (the bed's
/// shear `ρ·g·depth·S` over the grain's submerged weight). The body's gravity `g_m_s2` enters through `D*`.
///
/// **Example.** A river 2 m deep on a slope of 1/1 000 moves gravel of about 2.7 cm; the same river on a slope of
/// 1/100 000 moves fine sand of about 0.16 mm — a mountain stream into the basin lake brings gravel, a lowland river sand.
#[must_use]
pub fn competence_m(depth_m: Gf, slope: Gf, g_m_s2: Gf) -> Gf {
    let s1 = Gf::from_f64(SUBMERGED_RATIO);
    let push = depth_m * slope / s1;
    if push <= Gf::ZERO {
        return Gf::ZERO;
    }
    let scale = (s1 * g_m_s2 / Gf::from_f64(WATER_NU_M2_S * WATER_NU_M2_S))
        .powf_fine(Gf::ONE / Gf::from_i64(3));
    let mut d = push / Gf::from_f64(0.045);
    for _ in 0..40 {
        let star = d * scale;
        let theta = Gf::from_f64(0.30) / (Gf::ONE + Gf::from_f64(1.2) * star)
            + Gf::from_f64(0.055) * (Gf::ONE - (Gf::from_f64(-0.020) * star).exp_fine());
        d = push / theta;
    }
    d
}

/// ★ THE DELTAS AND THE SHOREFACE (ruling B121 Part 3; Gilbert 1885, USGS 5th Annual Report; the owner at the old lake,
/// 2026-10-20: *"Shores are not believable"* — a cone about each of thousands of gully mouths made rows of round scallops
/// and small circles): on `h`, the bedrock the drowned basin solved, each lake's rock in the domain — every domain node's
/// record, its laid metres over its area, the rock the 8 km solve laid in the lake since the node joined it — is shared
/// among the streams that enter that lake by their water (the stated closure: one sediment load per cubic metre of water).
/// - A RIVER — a stream whose channel the width law makes at least a cell wide (`river::channel_width_mm`, the carve's own
///   rule for a drawn channel) — builds a delta from its mouth: its top at the lake's level, its front falling from the
///   top's edge at the angle its grain rests at ([`competence_m`]: sand and gravel at [`TAN_REPOSE`], mud at
///   [`TAN_MUD_FRONT`]), the top's reach along the water found so the delta holds its share; a share too small for the
///   whole front from the mouth fills the floor at its foot first; rock a water has no room for runs on down the
///   drainage to the next water (the 8 km deposit's own rule).
/// - The narrower streams' rock, joined per lake, is the SHOREFACE the waves spread along the whole shore (longshore
///   drift; the waves' forms need far less than any lake's age): a band of the same reach from every shore point, its
///   top at the lake's level, its front at the angle of the lake's largest river's grain — so narrow arms fill and the
///   shore runs smooth, never a scallop a gully made.
///
/// The walks go only through the lake's water and over earlier tops, so nothing crosses a headland. Returns the readings:
/// the rivers' mouths, the rock the records hold, the rock laid, the rock no water had room for (cubic metres).
///
/// **Example.** A river that carries a quarter of the old lake's water in the domain and is 300 m wide builds a quarter of
/// the lake's rock into a plain up the drowned arm it enters, its front at 35° where it brings sand or gravel; the gullies
/// on the arm's sides lay theirs along the whole shore, a band that closes the arm's narrow side bays.
#[allow(clippy::too_many_lines)]
fn delta_fans(
    d: &Domain,
    waters: &Waters<'_>,
    artifact: &Artifact,
    lattice: &MacroLattice,
    gravity_mm_s2: u32,
    h: &mut [Gf],
    rivers: Option<&super::hydraulics::RiverLaws<'_>>,
) -> Vec<u64> {
    use std::cmp::Reverse;
    let n = d.dirs.len();
    let under = lake_points(d, waters, h);
    let key = |lam: Gf| lam.to_bits();
    let thousand = Gf::from_i64(1_000);
    let to_mm = |v: Gf| (v * thousand).to_i64_floor();
    let adj = |x: usize| d.graph.start[x] as usize..d.graph.start[x + 1] as usize;
    // Each lake's rock in the domain, by its level.
    let mut rock: BTreeMap<u64, Gf> = BTreeMap::new();
    for &k in &d.nodes {
        if let (true, Some(lam), Some(r)) = (
            waters.under_lake(k),
            waters.level_m(k),
            artifact.lake_record(k),
        ) {
            *rock.entry(key(lam)).or_insert(Gf::ZERO) += Gf::from_i64(i64::from(r.laid_q))
                / Gf::from_i64(4)
                * Gf::from_i64(lattice.area_m2(k) as i64);
        }
    }
    // The drainage on the bedrock and each mouth: a point over its lake's level whose receiver stands under it.
    let (t, _) = network(d, h);
    let q = accumulate(&t, &d.water);
    let mut best_donor = vec![NONE; n];
    for x in 0..n {
        let r = t.recv[x];
        if r != NONE
            && (best_donor[r as usize] == NONE || q[x] > q[best_donor[r as usize] as usize])
        {
            best_donor[r as usize] = x as u32;
        }
    }
    let g_m_s2 = Gf::from_i64(i64::from(gravity_mm_s2)) / thousand;
    let cell_m = Gf::from_i64(1i64 << L1_RUNG);
    let class_of =
        |qx: Gf| crate::artifact::log2_class((qx * thousand).to_i64_floor().max(0) as u64, 2);
    let slope_of_mouth = |x: usize| -> Gf {
        let donor = best_donor[x];
        if donor == NONE {
            Gf::ZERO
        } else {
            ((h[donor as usize] - h[x]) / t.link[donor as usize]).greater(Gf::ZERO)
        }
    };
    // ★ THE RIVERS' LAWS (B338–B341), where given: each mouth's channel and bed by Parker and Lamb & Venditti at its seasons'
    // formative flow of the runoff — its width decides a river, its bankfull depth the top's stage, its bed's grain the front.
    let law_q = rivers.map(|laws| {
        let node_of = |p: usize| Some(d.nodes[d.pnode[p] as usize]);
        super::hydraulics::seasonal_flows(&t, &d.runoff, &node_of, laws).peak
    });
    let g_f64 = f64::from(gravity_mm_s2) / 1_000.0;
    let channel_at = |x: usize, slope: Gf| {
        let q_bf = law_q.as_ref().map_or(0.0, |q| q[x]);
        let s = slope.to_f64();
        if s > 0.0 {
            super::hydraulics::channel_and_bed(q_bf, s, g_f64)
        } else {
            None
        }
    };
    let law_tan = |c: Option<(super::hydraulics::Bankfull, super::hydraulics::Bed)>| match c {
        Some((_, bed)) if bed.d50_m < MUD_LIMIT_M => Gf::from_f64(TAN_MUD_FRONT),
        _ => Gf::from_f64(TAN_REPOSE),
    };
    let tan_of_mouth = |x: usize| -> Gf {
        let slope = slope_of_mouth(x);
        if law_q.is_some() {
            return law_tan(channel_at(x, slope));
        }
        let depth = Gf::from_i64(crate::river::channel_depth_mm(
            class_of(q[x]),
            gravity_mm_s2,
        )) / thousand;
        if competence_m(depth, slope, g_m_s2) >= Gf::from_f64(MUD_LIMIT_M) {
            Gf::from_f64(TAN_REPOSE)
        } else {
            Gf::from_f64(TAN_MUD_FRONT)
        }
    };
    let mut mouths: Vec<(usize, u64)> = Vec::new();
    let mut inflow: BTreeMap<u64, Gf> = BTreeMap::new();
    let mut main_river: BTreeMap<u64, usize> = BTreeMap::new();
    for x in 0..n {
        let r = t.recv[x];
        if under[x].is_some() || r == NONE {
            continue;
        }
        if let Some(lam) = under[r as usize]
            && h[x] >= lam
            && q[x] > Gf::ZERO
        {
            mouths.push((x, key(lam)));
            *inflow.entry(key(lam)).or_insert(Gf::ZERO) += q[x];
            // The lake's main river: its largest stream with a slope read here (a river entering at the domain's rim has
            // no point upstream in it).
            if best_donor[x] != NONE {
                let e = main_river.entry(key(lam)).or_insert(x);
                if q[x] > q[*e] {
                    *e = x;
                }
            }
        }
    }
    let mut laid_total = Gf::ZERO;
    for v in rock.values() {
        laid_total += *v;
    }
    // Each lake's grain: what its main river's depth moves on the water-weighted mean slope of its streams' last links read
    // here (one link is a weak reading: a flat one reads nought).
    let mut grade_of: BTreeMap<u64, Gf> = BTreeMap::new();
    {
        let mut sums: BTreeMap<u64, (Gf, Gf)> = BTreeMap::new();
        for &(x, lk) in &mouths {
            if best_donor[x] != NONE {
                let e = sums.entry(lk).or_insert((Gf::ZERO, Gf::ZERO));
                e.0 += q[x] * slope_of_mouth(x);
                e.1 += q[x];
            }
        }
        for (lk, (sq, qq)) in sums {
            if qq > Gf::ZERO {
                grade_of.insert(lk, sq / qq);
            }
        }
    }
    // ★ THE TOP'S STAGE: a delta's top is built by the floods that overtop its river's banks, so it stands at the river's
    // BANKFULL depth over the lake's level (the channel law's depth for its water, `river::channel_depth_mm`); the
    // shoreface band at the lake's main river's. Never a flat at the level itself (MEASURED 2026-10-20 at the old lake: a
    // top at the level turned whole 128 m blocks of plain into sheets of water by a centimetre's rounding).
    let stage_of = |x: usize| -> Gf {
        if law_q.is_some() {
            return channel_at(x, slope_of_mouth(x))
                .map_or(Gf::ZERO, |(c, _)| Gf::from_f64(c.depth_m));
        }
        Gf::from_i64(crate::river::channel_depth_mm(
            class_of(q[x]),
            gravity_mm_s2,
        )) / thousand
    };
    let lake_tan = |lk: u64| -> Gf {
        let (Some(&x), Some(&grade)) = (main_river.get(&lk), grade_of.get(&lk)) else {
            return Gf::from_f64(TAN_REPOSE);
        };
        if law_q.is_some() {
            return law_tan(channel_at(x, grade));
        }
        let depth = Gf::from_i64(crate::river::channel_depth_mm(
            class_of(q[x]),
            gravity_mm_s2,
        )) / thousand;
        if competence_m(depth, grade, g_m_s2) >= Gf::from_f64(MUD_LIMIT_M) {
            Gf::from_f64(TAN_REPOSE)
        } else {
            Gf::from_f64(TAN_MUD_FRONT)
        }
    };
    // The rivers' shares (a delta each) and the narrower streams' (the lake's shoreface).
    let mut fans: Vec<(Gf, Vec<usize>, u64, Gf, Gf, bool)> = Vec::new();
    let mut shoreface: BTreeMap<u64, Gf> = BTreeMap::new();
    let mut river_mouths = 0u64;
    for &(x, lk) in &mouths {
        let Some(&total) = rock.get(&lk) else {
            continue;
        };
        let share = total * q[x] / inflow[&lk];
        if share <= Gf::ZERO {
            continue;
        }
        let wide = if law_q.is_some() {
            channel_at(x, slope_of_mouth(x)).is_some_and(|(c, _)| Gf::from_f64(c.width_m) >= cell_m)
        } else {
            Gf::from_i64(crate::river::channel_width_mm(
                class_of(q[x]),
                gravity_mm_s2,
            )) / thousand
                >= cell_m
        };
        if wide {
            river_mouths += 1;
            // A river entering at the domain's rim, or on a flat last link, reads its lake's grain.
            let tan = if best_donor[x] == NONE || slope_of_mouth(x) <= Gf::ZERO {
                lake_tan(lk)
            } else {
                tan_of_mouth(x)
            };
            fans.push((share, vec![x], lk, tan, stage_of(x), true));
        } else {
            *shoreface.entry(lk).or_insert(Gf::ZERO) += share;
        }
    }
    fans.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("finite").then(a.1.cmp(&b.1)));
    // Each lake's shoreface: from every water point beside its shore.
    for (&lk, &share) in &shoreface {
        let lam = Gf::from_bits(lk);
        let shore: Vec<usize> = (0..n)
            .filter(|&x| {
                under[x] == Some(lam)
                    && h[x] < lam
                    && adj(x).any(|a| {
                        let y = d.graph.adj[a] as usize;
                        under[y].is_none() || h[y] >= lam
                    })
            })
            .collect();
        let tan = lake_tan(lk);
        let stage = main_river.get(&lk).map_or(Gf::ZERO, |&x| stage_of(x));
        if !shore.is_empty() {
            fans.push((share, shore, lk, tan, stage, false));
        }
    }
    // The deepest ground under each lake, for how far past its top a front can reach.
    let mut deepest: BTreeMap<u64, Gf> = BTreeMap::new();
    for x in 0..n {
        if let Some(lam) = under[x] {
            let e = deepest.entry(key(lam)).or_insert(h[x]);
            *e = e.lesser(h[x]);
        }
    }
    let (mut placed, mut over) = (Gf::ZERO, Gf::ZERO);
    let mut dist = vec![Gf::from_f64(f64::INFINITY); n];
    let mut work: std::collections::VecDeque<(Gf, Vec<usize>, u64, Gf, Gf, bool)> =
        fans.into_iter().collect();
    while let Some((share, starts, lk, tan, stage, from_land)) = work.pop_front() {
        let lam = Gf::from_bits(lk);
        // The walk goes through the lake's water and over the tops earlier deltas laid in it; the rock fills only what
        // stands under the level.
        let through = |x: usize| under[x] == Some(lam);
        let mut heap = std::collections::BinaryHeap::new();
        let mut touched: Vec<usize> = Vec::new();
        for &start in &starts {
            if from_land {
                for a in adj(start) {
                    let y = d.graph.adj[a] as usize;
                    if through(y) && d.geom.len[a] < dist[y] {
                        dist[y] = d.geom.len[a];
                        touched.push(y);
                        heap.push(Reverse((to_mm(dist[y]), y)));
                    }
                }
            } else if dist[start] > Gf::ZERO {
                dist[start] = Gf::ZERO;
                touched.push(start);
                heap.push(Reverse((0, start)));
            }
        }
        // The water's points in order of their distance along the water from the start, until the ones passed would hold
        // the share filled to the top and the front's foot is passed too.
        let mut seen: Vec<usize> = Vec::new();
        let mut room = Gf::ZERO;
        let mut stop = Gf::from_f64(f64::INFINITY);
        while let Some(Reverse((mm, x))) = heap.pop() {
            if mm != to_mm(dist[x]) {
                continue;
            }
            if dist[x] > stop {
                break;
            }
            seen.push(x);
            room += d.geom.area[x] * (lam - h[x]).greater(Gf::ZERO);
            if room >= share && stop.to_f64().is_infinite() {
                stop = dist[x] + (lam - deepest[&lk]) / tan;
            }
            for a in adj(x) {
                let y = d.graph.adj[a] as usize;
                let dy = dist[x] + d.geom.len[a];
                if through(y) && dy < dist[y] {
                    dist[y] = dy;
                    touched.push(y);
                    heap.push(Reverse((to_mm(dy), y)));
                }
            }
        }
        // The rock's surface: under the top and its front (`edge` the top's reach along the water), and under the level
        // `fill` it has risen to from the floor — a share too small for the whole front from the start rolls down it and
        // fills the floor at its foot first.
        let crest = lam + stage;
        let top = |x: usize, edge: Gf| crest - tan * (dist[x] - edge).greater(Gf::ZERO);
        let held = |edge: Gf, fill: Gf| {
            let mut v = Gf::ZERO;
            for &x in &seen {
                v += d.geom.area[x] * (top(x, edge).lesser(fill) - h[x]).greater(Gf::ZERO);
            }
            v
        };
        let (edge, fill) = if room < share {
            (Gf::from_f64(f64::INFINITY), crest)
        } else if held(Gf::ZERO, lam) >= share {
            let (mut lo, mut hi) = (deepest[&lk], lam);
            for _ in 0..48 {
                let mid = (lo + hi) * Gf::HALF;
                if held(Gf::ZERO, mid) < share {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (Gf::ZERO, hi)
        } else {
            let (mut lo, mut hi) = (Gf::ZERO, seen.last().map_or(Gf::ZERO, |&x| dist[x]));
            for _ in 0..48 {
                let mid = (lo + hi) * Gf::HALF;
                if held(mid, crest) < share {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            (hi, crest)
        };
        for &x in &seen {
            let z = if edge.to_f64().is_infinite() {
                crest
            } else {
                top(x, edge).lesser(fill)
            };
            if z > h[x] {
                placed += d.geom.area[x] * (z - h[x]);
                h[x] = z;
            }
        }
        // ★ THE ROCK NO ROOM HELD GOES ON (the 8 km deposit's own rule: what a full hollow cannot hold runs on to its
        // receiver): from a river's mouth down the drainage to the first water of the lake this walk did not reach, where
        // it builds the next delta; a shoreface that fills its lake's water, or none found in the domain, counts it over.
        if room < share {
            let mut next = None;
            if from_land {
                let mut y = starts[0];
                for _ in 0..n {
                    let r = t.recv[y];
                    if r == NONE {
                        break;
                    }
                    y = r as usize;
                    if through(y) && h[y] < lam && dist[y].to_f64().is_infinite() {
                        next = Some(y);
                        break;
                    }
                }
            }
            match next {
                Some(y) => work.push_front((share - room, vec![y], lk, tan, stage, false)),
                None => over += share - room,
            }
        }
        // Every point the walk touched forgets its distance for the next delta.
        for x in touched {
            dist[x] = Gf::from_f64(f64::INFINITY);
        }
    }
    let m3 = |v: Gf| v.to_i64_floor().max(0) as u64;
    vec![river_mouths, m3(laid_total), m3(placed), m3(over)]
}

/// The outlets of `d` under [`OutletRule::StandingWater`]: the domain's own river exits at any height, each standing
/// water's spread through the points under its level, and each dry end node's floor; a domain none of them reaches drains
/// at its lowest point.
///
/// MEASURED before (2026-10-18, slice W1 item 5's bench on the basin lake's tiles 3,97,20 … 3,98,21): the exits were kept
/// only over the sea's level, as if the sea took every exit under it. In the closed basin east of the belt no sea stands,
/// so a node whose 8 km river left the domain at −3 026 m lost its only outlet; its points filled to their spill at about
/// −2 314 m, the rounds drove its rise toward nought by 0.0016 a round, its logarithm ran to minus infinity, and every
/// height that drains through it became a NaN, stored as 0 m — 433 252 finished cells of nine tiles, a 2 km cliff at the
/// lake.
#[must_use]
pub fn standing_water_outlets(d: &Domain, waters: &Waters<'_>) -> Vec<bool> {
    let n = d.dirs.len();
    // Each domain node's standing water over the sea ([`Waters`]), or none; and whether it is a dry end (no receiver, no
    // water, and no lake's floor: a lowered lake's dry floor drains into its lake).
    let level: Vec<Option<Gf>> = d.nodes.iter().map(|&k| waters.level_m(k)).collect();
    let dry_end: Vec<bool> = d.nodes.iter().map(|&k| waters.dry_end(k)).collect();
    // The river exits, at any height (a closed basin under the sea's level drains through them as any land does); and
    // today's other outlets over the sea's level (the sea's own rule sets the rest).
    let mut out: Vec<bool> = (0..n)
        .map(|p| d.outlet[p] && d.base[p] > Gf::ZERO)
        .collect();
    for &(p, _, _) in &d.exits {
        out[p as usize] = true;
    }
    // Each distinct level spreads from its own nodes' points under it, through the points under it.
    let mut levels: Vec<Gf> = level.iter().flatten().copied().collect();
    levels.sort_by(|a, b| a.partial_cmp(b).expect("finite"));
    levels.dedup();
    for lam in levels {
        let mut seen = vec![false; n];
        let mut stack: Vec<usize> = (0..n)
            .filter(|&p| level[d.pnode[p] as usize] == Some(lam) && d.base[p] <= lam)
            .collect();
        for &p in &stack {
            seen[p] = true;
        }
        while let Some(p) = stack.pop() {
            out[p] = true;
            for &q in d.graph.neighbours(p) {
                let q = q as usize;
                if !seen[q] && d.base[q] <= lam {
                    seen[q] = true;
                    stack.push(q);
                }
            }
        }
    }
    // A dry end node's floor: its points whose base stands at or under its own row — or at its lowest point, where the
    // smooth base stands over the row at every point (the curve between a lone low node's samples).
    let mut lowest = vec![None::<Gf>; d.nodes.len()];
    for (&k, &b) in d.pnode.iter().zip(&d.base) {
        let l = &mut lowest[k as usize];
        *l = Some(l.map_or(b, |m| m.lesser(b)));
    }
    for (o, (&k, &b)) in out.iter_mut().zip(d.pnode.iter().zip(&d.base)) {
        let k = k as usize;
        if dry_end[k] && lowest[k].is_some_and(|m| b <= d.node_z[k].greater(m)) {
            *o = true;
        }
    }
    // A domain no outlet reaches: its lowest point (the first lowest by index).
    if !out.iter().any(|&o| o)
        && let Some(p) = (0..n).min_by(|&a, &b| {
            d.base[a]
                .partial_cmp(&d.base[b])
                .expect("finite")
                .then(a.cmp(&b))
        })
    {
        out[p] = true;
    }
    out
}

/// ★ THE BASE LEVEL of a macro node (Powell 1875: a river's work ends at the water it runs into — the sea the grand base
/// level, a lake a local one; ruling B94 item 1, the one-volume revision §3.2): along the node's 8 km receiver chain, the
/// first node that holds standing water gives its level ([`Waters`]: the sea at nought, a lake at its fine or 8 km level), and a chain
/// that ends dry gives its end's floor (the end node's row). Metres over the sea. The receiver tree has no loop; the walk is
/// bounded by the lattice's node count only so it always ends.
fn base_level(waters: &Waters<'_>, node: u32) -> Gf {
    let (lattice, artifact) = (waters.lattice, waters.artifact);
    let sea = i32::from(artifact.sea_m);
    let mut k = node;
    for _ in 0..lattice.node_count() {
        let r = &artifact.rows[k as usize];
        if let Some(level) = waters.level_m(k) {
            return level;
        }
        if let Some(base) = waters.lowered_base_m(k) {
            return base;
        }
        // A drowned lake's node drains along its lake's tree to the pit, whose row is its base.
        match waters.drowned_receiver(k) {
            Some(NO_NODE) => return Gf::from_i32(i32::from(r.z_m) - sea),
            Some(next) => {
                k = next;
                continue;
            }
            None => {}
        }
        if r.receiver_facies & RECEIVER_NONE != 0 {
            // A dry hollow's node drains to its pit: the pit's floor is its base (its own row where it is the pit).
            let pit = if waters.ends_dry(k) {
                waters.dry_pit(k)
            } else {
                k
            };
            return Gf::from_i32(i32::from(artifact.rows[pit as usize].z_m) - sea);
        }
        let next = lattice.neighbours(k)[(r.receiver_facies & RECEIVER_SLOT_MASK) as usize];
        if next == NO_NODE {
            return Gf::from_i32(i32::from(r.z_m) - sea);
        }
        k = next;
    }
    Gf::from_i32(i32::from(artifact.rows[k as usize].z_m) - sea)
}

/// ★ THE BASE LEVELS under [`OutletRule::StandingWater`]: each domain node's [`base_level`]; a node is held where its row
/// stands over it, and every read node's first rise is the land's where its row stands over its own base level (a dry
/// basin's slopes under the sea's level rise as land, never as the sea's floor).
pub fn base_levels(d: &mut Domain, waters: &Waters<'_>) {
    let artifact = waters.artifact;
    let sea = i32::from(artifact.sea_m);
    d.node_base = d.nodes.iter().map(|&k| base_level(waters, k)).collect();
    d.held = d
        .node_z
        .iter()
        .zip(&d.node_base)
        .map(|(&z, &b)| z > b)
        .collect();
    d.ref_u0 = d
        .refs
        .iter()
        .map(|&m| {
            let z = Gf::from_i32(i32::from(artifact.rows[m as usize].z_m) - sea);
            Gf::from_f64(if z > base_level(waters, m) {
                U0_LAND
            } else {
                U0_SEA
            })
        })
        .collect();
}

/// ★ THE BURIED SURFACE'S OWN BASE LEVEL (the alluvial fill, ruling B253; BENCH ONLY): the bedrock under a node's fill was
/// graded to the base level of its own time — today's less the room its fill has filled since (the accommodation the
/// fill's thickness measures) — so each filled node's base level is lowered by its fill, and the solve holds its bedrock at
/// its row even where the column puts that row under today's sea. A node under a lake keeps its lake's law; a node with no
/// fill keeps today's base level. MEASURED before (2026-11-16, newland 1, the fill 142 m): its bedrock rows at −59…−150 m
/// stood under today's base level (the sea), so the solve held no node there; the bedrock stood at 37 / 56 / 74 m, rougher
/// than the game's ground (the 128 m relief 37 m against 19 m), and the fill's volume, the drawn mean less that, was nought.
fn fill_base_levels(d: &mut Domain, fill: &AlluvialFill<'_>, waters: &Waters<'_>) {
    let thick = |k: u32| {
        if waters.under_lake(k) {
            Gf::ZERO
        } else {
            (fill.thickness_m)(k).greater(Gf::ZERO)
        }
    };
    for (&k, b) in d.nodes.iter().zip(d.node_base.iter_mut()) {
        *b -= thick(k);
    }
    d.held = d
        .node_z
        .iter()
        .zip(&d.node_base)
        .map(|(&z, &b)| z > b)
        .collect();
    let artifact = waters.artifact;
    let sea = i32::from(artifact.sea_m);
    d.ref_u0 = d
        .refs
        .iter()
        .map(|&m| {
            let z = Gf::from_i32(i32::from(artifact.rows[m as usize].z_m) - sea);
            Gf::from_f64(if z > base_level(waters, m) - thick(m) {
                U0_LAND
            } else {
                U0_SEA
            })
        })
        .collect();
}

/// Hack's law in Whipple & Tucker 1999's metric form `A = ka·x^h` (Hack 1957): the coefficient (m^0.33) and the exponent.
pub const HACK_KA: f64 = 6.69;
pub const HACK_H: f64 = 1.67;
/// The channel head's drainage area, m² (Whipple & Tucker 1999; their calibration bodies the King Range and Taiwan's
/// Central Range). Its distance from the divide, `xc = (A_c/ka)^(1/h)` by Hack's law, is about 316 m.
pub const CHANNEL_HEAD_AREA_M2: f64 = 1.0e5;

/// ★ THE DROWNED BASIN'S EXITS (the lake floor design, ruling B118; 2026-10-19): under [`OutletRule::Drowned`] each link of
/// a lake's tree ([`Waters::drowned_receiver`]) that leaves the domain is an exit like an 8 km river's — its node's point
/// nearest the link's midpoint, at the lower of the two rows (then lowered to its bed by [`exits_at_bed`]).
pub fn drowned_exits(
    d: &mut Domain,
    lattice: &MacroLattice,
    artifact: &Artifact,
    waters: &Waters<'_>,
) {
    let sea = i32::from(artifact.sea_m);
    let local: std::collections::BTreeSet<u32> = d.nodes.iter().copied().collect();
    for li in 0..d.nodes.len() {
        let k = d.nodes[li];
        let Some(r) = waters
            .drowned_receiver(k)
            .filter(|&r| r != NO_NODE && !local.contains(&r))
        else {
            continue;
        };
        let (da, db) = (lattice.direction(k), lattice.direction(r));
        let mid = vd_recipe::bend::normalise([
            (da[0] + db[0]) >> 1,
            (da[1] + db[1]) >> 1,
            (da[2] + db[2]) >> 1,
        ]);
        let nearest = d
            .pnode
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n as usize == li)
            .min_by_key(|&(p, _)| (chord2(&d.dirs[p], &mid), p))
            .map(|(p, _)| p);
        if let Some(p) = nearest {
            d.outlet[p] = true;
            d.base[p] =
                d.node_z[li].lesser(Gf::from_i32(i32::from(artifact.rows[r as usize].z_m) - sea));
            d.exits.push((p as u32, li as u32, r));
        }
    }
}

/// ★ THE CHANNEL'S DEPTH UNDER THE CELL'S MEAN, metres: [`exits_at_bed`]'s `HI·Rf` for a link of `len_m` whose rows drop
/// by `slope` and whose node drains `area_m2`; nought where the law gives no relief (no drop, no area, or a link no longer
/// than the channel head's distance from the divide).
#[must_use]
pub fn bed_depth_m(slope: Gf, area_m2: Gf, len_m: Gf) -> Gf {
    if slope <= Gf::ZERO || area_m2 <= Gf::ZERO {
        return Gf::ZERO;
    }
    let theta = Gf::ONE / Gf::from_f64(JOINT_N);
    let ka = Gf::from_f64(HACK_KA);
    let hack_p = Gf::from_f64(HACK_H) * theta;
    let rest = Gf::ONE - hack_p;
    let hi = rest / (Gf::TWO - hack_p);
    let head = (Gf::from_f64(CHANNEL_HEAD_AREA_M2) / ka)
        .powf_fine(Gf::ONE / Gf::from_f64(HACK_H))
        .powf_fine(rest);
    let ks = slope * area_m2.powf_fine(theta);
    hi * (ks * ka.powf_fine(-theta) / rest * (len_m.powf_fine(rest) - head)).greater(Gf::ZERO)
}

/// ★ A RIVER LEAVES THE TILE AT ITS BED (ruling B94 item 1; the one-volume revision §3.2), under [`OutletRule::
/// StandingWater`]: each 8 km river that leaves the domain leaves under the lower of its link's two rows by the channel's
/// depth under the cell's mean, `D = HI·Rf`:
/// - `Rf`, the channel relief inside the cell — Whipple & Tucker 1999 (JGR 104:17661) eq. 22,
///   `Rf = ks·ka^−θ·(L^(1−p) − xc^(1−p))/(1−p)`, with the steepness `ks = S·A^θ` read off the 8 km world (`S` the rows'
///   drop over the link, `A` the node's discharge over its rain), `θ = 1/n` of the joint law, `p = h·θ` by Hack's law,
///   `L` the link's length;
/// - `HI = (1−p)/(2−p)`, the share of that relief under the channel's mean — the same law's steady profile
///   `z ∝ L^(1−p) − x^(1−p)` averaged along the channel (Pike & Wilson 1971: the depth under the mean is the hypsometric
///   integral of the relief).
///
/// The bed never falls under the node's base level (Powell 1875: a river cuts no lower than the water it runs into): where
/// the lower row stands under it — a river that runs into the sea or a lake over that water's floor — the river leaves at
/// the water's level. Every term is the link's own, so each tile that holds the exit reads the same bed. MEASURED before
/// (2026-10-18, the river mouth's tiles 5,73,79 … 5,75,81): an exit kept at the sea floor's row (−94 m) cut the land's
/// drainage under the sea's level where no sea reaches — 23 464 finished dry cells under it against 494.
///
/// **Example.** A river that drains 300 km² leaves the hill tile over a link 8 km long whose rows drop 40 m: `ks` 36,
/// `Rf` 294 m, so it leaves 57 m under the lower row. A river of the same area on a plain whose rows drop 1 m over the
/// same link leaves 1.4 m under it, as Kansas's rivers lie a few metres under their uplands.
pub fn exits_at_bed(
    d: &mut Domain,
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
) {
    let r_m = Gf::from_f64(body.radius_m());
    let sea = i32::from(artifact.sea_m);
    let thousand = Gf::from_i64(1_000);
    let beds: Vec<(usize, Gf)> = d
        .exits
        .iter()
        .filter(|&&(p, _, _)| d.outlet[p as usize])
        .map(|&(p, li, r)| {
            let (li, k) = (li as usize, d.nodes[li as usize]);
            let row = &artifact.rows[k as usize];
            let zk = d.node_z[li];
            let zr = Gf::from_i32(i32::from(artifact.rows[r as usize].z_m) - sea);
            let len = chord2_m(&lattice.direction(k), &lattice.direction(r), r_m).sqrt();
            let q = Gf::from_i64(decode_class(row.discharge_log, 2) as i64) / thousand;
            let rain = Gf::from_i64(decode_class(row.rain, 4) as i64) / thousand;
            let area = if rain > Gf::ZERO { q / rain } else { Gf::ZERO };
            let depth = bed_depth_m((zk - zr) / len, area, len);
            let lower = zk.lesser(zr);
            (p as usize, (lower - depth).greater(d.node_base[li]))
        })
        .collect();
    for (p, z) in beds {
        d.base[p] = z;
    }
}

/// A solved 128 m tile: the tile and half its buffer as `side × side` heights in quarter metres over the sea (rows of
/// the tile's face chart from its north-west corner), and the readings.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L1Tile {
    pub side: usize,
    pub quarters: Vec<i32>,
    pub points: usize,
    pub passes: Vec<usize>,
    /// ★ THE RIVERS' WATER under [`OutletRule::StandingWater`] (the bench, slice W1): each raster cell a carved channel
    /// holds, its bank's height in quarter metres over the sea ([`super::carve`]); `i32::MIN` where none (every cell under
    /// [`OutletRule::Today`]).
    pub river: Vec<i32>,
    /// Each raster cell's share of the narrower rivers through it, in 255ths ([`super::carve::Carve::share`]).
    pub river_share: Vec<u8>,
    /// ★ THE SOLVE'S RIVER LIST (B341 step 2): every channel link of the domain by the rivers' laws; empty for today's carve.
    pub links: Vec<super::river_list::ListLink>,
    /// ★ THE WATER MAP of the raster under [`OutletRule::StandingWater`] ([`super::water::raster_water`]): each cell's
    /// water level in quarter metres over the sea, [`super::water::DRY`] where none (every cell under
    /// [`OutletRule::Today`]).
    pub water: Vec<i32>,
    /// ★ THE LAKES' SPILLS IN THIS RASTER (ruling B115; [`super::spill::raster_passes`]): each lake with a cell here whose
    /// lowest path to lower ground stays under its level, and that path's height (quarter metres over the sea); empty under
    /// [`OutletRule::Today`].
    pub spills: Vec<(u32, i32)>,
    /// ★ [`OutletRule::Deltas`]' readings (the bench): the mouths, the rock the domain's lake records hold, the rock the
    /// deltas laid, the rock no water in the domain had room for (cubic metres); empty under every other rule.
    pub deltas: Vec<u64>,
}

/// ★ THE 128 m TILE `key`: the coarse start, the rounds, the raster. `None` where a domain cannot be built.
#[must_use]
pub fn solve_l1(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
) -> Option<L1Tile> {
    solve_l1_with(body, lattice, artifact, key, OutletRule::Today)
}

/// [`solve_l1`] under the outlet `rule` (the game's is [`OutletRule::Drowned`], ruling B118), every lake at its 8 km word.
#[must_use]
pub fn solve_l1_with(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
) -> Option<L1Tile> {
    solve_l1_levels(body, lattice, artifact, key, rule, &BTreeMap::new())
}

/// ★ [`solve_l1_with`] WITH THE LAKES' FINE LEVELS (ruling B115, form (a′)): each lake `levels` names (its id → quarter
/// metres over the sea) stands at that level in the outlets, the base levels and the water map, so the ground under its
/// old water is solved as land.
#[must_use]
pub fn solve_l1_levels(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body, lattice, artifact, key, rule, levels, None, None, None, None, None, None, 1,
    )
}

/// ★ [`solve_l1`] WITH THE HILLSLOPE'S CREEP (ruling B275, BENCH ONLY): the tile under today's outlets, each round's slopes
/// held under the creep's ([`Creep`]).
#[must_use]
pub fn solve_l1_creep(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    creep: Creep,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        artifact,
        key,
        OutletRule::Today,
        &BTreeMap::new(),
        None,
        None,
        None,
        None,
        Some(creep),
        None,
        1,
    )
}

/// ★ [`solve_l1_levels`] WITH THE ASSET AS THE START OF A TRANSIENT EROSION (B214's try, option 1): the game's own solve
/// (its rule and its lakes' fine levels) for the window's try, behind the shard's `VD_TRY_FORMS`.
#[must_use]
pub fn solve_l1_levels_transient(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
    form: &TransientForm<'_>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        artifact,
        key,
        rule,
        levels,
        None,
        None,
        Some(form),
        None,
        None,
        None,
        1,
    )
}

/// ★ [`solve_l1_with`] WITH THE ASSET AS THE START OF A TRANSIENT EROSION (B214's try, option 1, BENCH ONLY).
#[must_use]
pub fn solve_l1_transient(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    form: &TransientForm<'_>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        artifact,
        key,
        rule,
        &BTreeMap::new(),
        None,
        None,
        Some(form),
        None,
        None,
        None,
        1,
    )
}

/// ★ [`solve_l1_with`] UNDER AN UPLIFT FORM (B214's try, BENCH ONLY): the fine rounds raise the form's massif.
#[must_use]
pub fn solve_l1_form(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    form: &UpliftForm<'_>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        artifact,
        key,
        rule,
        &BTreeMap::new(),
        None,
        Some(form),
        None,
        None,
        None,
        None,
        1,
    )
}

/// ★ B208's inputs (BENCH ONLY): each 8 km node's equilibrium line (m over the sea), year's mean air at the sea (°C) and
/// Ohmura's summer temperature at its line (°C); the body's lapse and gravity; the epoch's climate states.
pub struct GlacialNodes<'a> {
    pub at: &'a (dyn Fn(u32) -> Option<(Gf, Gf, Gf)> + Sync),
    pub lapse_k_m: Gf,
    pub gravity: Gf,
    pub states: Vec<(Gf, Gf)>,
}

/// ★ [`solve_l1_with`] UNDER THE GLACIAL EPOCH (B208, BENCH ONLY): the fine rounds read the epoch's glaciers.
#[must_use]
pub fn solve_l1_glacial(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    nodes: &GlacialNodes<'_>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        artifact,
        key,
        rule,
        &BTreeMap::new(),
        Some(nodes),
        None,
        None,
        None,
        None,
        None,
        1,
    )
}

/// ★ THE ALLUVIAL FILL (ruling B253, BENCH ONLY; `docs/investigation/2026-11-15/lowland_fill_research.md` §3): land the
/// rivers built up is a plain at its laid rock's top, not an erosion form about its node's height. The solve's `artifact` is
/// the BEDROCK (each row less its node's active fill); the fill is laid back over the solved bedrock as the smooth 8 km
/// surface of the drawn rows ([`AlluvialFill::top`]) lifted or lowered by each node's own offset — the offsets laid between
/// the nodes as the rows are, so the fill's top has no node edge (B233) — each node's offset found so the ground's mean over
/// its points is its drawn surface's (mass balance with the 8 km world: the column's fill wherever the solved bedrock
/// stands at its rows). A node with no fill in its column takes none; the bedrock's lowering is the fill's only other
/// word (where the solve shapes the buried relief). The ground is the higher of the bedrock and the fill's top: a thick fill buries the old relief, a thin
/// one fills the valleys and leaves the hills. A node under a lake keeps its lake's own law (`delta_fans`).
pub struct AlluvialFill<'a> {
    /// The drawn rows the fill's top stands on.
    pub top: &'a Artifact,
    /// Each 8 km node's active fill, metres, by its global index (the youngest river, lake, basin and sea formations).
    pub thickness_m: &'a (dyn Fn(u32) -> Gf + Sync),
    /// ★ THE TOP READ SMOOTH (BENCH ONLY; the filled plains' rivers followed the lattice, 2026-11-16): the fill's top is laid
    /// on the domain's own Gaussian read of the nodes' VISIBLE surface (a wet node at its water's level), its nodes' offsets
    /// read the same way, with no correction rounds — so the rows' whole-metre terraces (exact flats with 1 m steps along the
    /// lattice) no longer steer the plain's rivers; each node's volume is kept on its own points before the read and
    /// regionally after it. `false` is the Catmull–Rom laying through the rows.
    pub smooth: bool,
}

/// The fill's corrections: each node's offset moved by its volume's shortfall over its wet area after the offsets are laid
/// between the nodes (the laying moves each node's volume a little; four rounds bring it within a few per cent).
const FILL_CORRECTIONS: usize = 4;
/// The halvings of each node's offset's bracket (a bracket of twice the body's relief range to under a millimetre).
const FILL_HALVINGS: usize = 26;

/// ★ [`solve_l1_levels`] WITH THE ALLUVIAL FILL (B253, BENCH ONLY): `bedrock` the rows less their fill, `fill` its top's
/// rows and each node's thickness.
#[must_use]
pub fn solve_l1_fill(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    bedrock: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
    fill: &AlluvialFill<'_>,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        bedrock,
        key,
        rule,
        levels,
        None,
        None,
        None,
        Some(fill),
        None,
        None,
        1,
    )
}

/// ★ [`solve_l1_fill`] (or [`solve_l1_levels`] with no fill) GIVEN THE RIVERS' LAWS (rulings B338–B341): the carve's channels by
/// [`super::carve::channels_by_law`] and the deltas' rivers by Parker's channel and Lamb & Venditti's bed, at the seasons' flows of
/// the runoff. Read by the bench until the world move moves the level (its word is the game's).
#[allow(
    clippy::too_many_arguments,
    reason = "the 128 m solve's own inputs, the fill and the rivers' laws"
)]
#[must_use]
pub fn solve_l1_rivers(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    bedrock: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
    fill: Option<&AlluvialFill<'_>>,
    rivers: &super::hydraulics::RiverLaws<'_>,
) -> Option<L1Tile> {
    solve_l1_rivers_on(body, lattice, bedrock, key, rule, levels, fill, rivers, 1)
}

/// ★ [`solve_l1_rivers`] ON `workers` THREADS (ruling B381, the solve's speed: a first arrival's own tiles on the cores it has;
/// B64: the same bytes on any number of them). The precompute, which solves many tiles at once on all cores, asks one; a view's
/// own tiles, wanted alone and soon, more.
#[allow(
    clippy::too_many_arguments,
    reason = "the 128 m solve's own inputs, the fill, the rivers' laws and the cores"
)]
#[must_use]
pub fn solve_l1_rivers_on(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    bedrock: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
    fill: Option<&AlluvialFill<'_>>,
    rivers: &super::hydraulics::RiverLaws<'_>,
    workers: usize,
) -> Option<L1Tile> {
    solve_l1_inner(
        body,
        lattice,
        bedrock,
        key,
        rule,
        levels,
        None,
        None,
        None,
        fill,
        None,
        Some(rivers),
        workers,
    )
}

/// ★ THE FILL LAID BACK ([`AlluvialFill`]): `h` the solved bedrock at the domain's points, `top_base` the drawn rows'
/// smooth surface at the same points. Each node's offset is found on its own points alone (the highest offset whose rock
/// over the bedrock is at most its fill's volume — the rock that keeps the node's drawn mean: stable and exact), then the offsets are laid between the nodes by the
/// rows' own Catmull–Rom (`sample_z`; whole metres, a node outside the domain at nought), so the fill's top has no node
/// edge (B233); the laying moves each node's volume a little, so its offset is corrected by the shortfall over its wet area.
/// (A first form read the offsets by the rise's Gaussian and solved them together: undoing a blur, the offsets swung to
/// hundreds of metres — MEASURED on the bench at newland 2, heights −58 to 156 m against 22 to 74 m.)
fn alluvial_fill(
    d: &Domain,
    lattice: &MacroLattice,
    top_base: &[Gf],
    laid_base: Option<&[Gf]>,
    fill: &AlluvialFill<'_>,
    waters: &Waters,
    h: &mut [Gf],
) {
    // The surface the fill is laid on: the rows' Catmull–Rom, or (`fill.smooth`) their Gaussian read.
    let lay_base = laid_base.unwrap_or(top_base);
    use crate::artifact::ZField;
    let nl = d.nodes.len();
    let mut points: Vec<Vec<u32>> = vec![Vec::new(); nl];
    let mut area = vec![Gf::ZERO; nl];
    for (p, &k) in d.pnode.iter().enumerate() {
        points[k as usize].push(p as u32);
        area[k as usize] += d.geom.area[p];
    }
    let bedrock = h.to_vec();
    // ★ EACH FILLED NODE'S VOLUME KEEPS ITS DRAWN ROW (the 8 km world's mass; B84, B227): the rock that brings the ground's
    // mean over its points to the drawn surface's mean — the column's own fill wherever the solved bedrock stands at its
    // rows (their mean the drawn row less the fill), less where the solve holds the bedrock over its rows. MEASURED before
    // (2026-11-15, newland 1, the fill 142 m): the volume was the column's fill over the SOLVED bedrock; the rows sank to
    // −86 m under the sea, the solve held the bedrock at 37 / 56 / 74 m, and the fill stood at 170 / 216 / 268 m over a
    // 56 m row (half the fill: 131 m; a quarter: 60 m).
    let target: Vec<Gf> = (0..nl)
        .map(|k| {
            let node = d.nodes[k];
            if waters.under_lake(node) || (fill.thickness_m)(node) <= Gf::ZERO {
                return Gf::ZERO;
            }
            let mut v = Gf::ZERO;
            for &p in &points[k] {
                let p = p as usize;
                v += (top_base[p] - bedrock[p]) * d.geom.area[p];
            }
            v.greater(Gf::ZERO)
        })
        .collect();
    let reach = Gf::from_i64(i64::from(i16::MAX));
    // Each node's own offset: the highest whose rock over its points' bedrock is at most its volume.
    let mut offset: Vec<Gf> = (0..nl)
        .map(|k| {
            let volume = |o: Gf| -> Gf {
                let mut v = Gf::ZERO;
                for &p in &points[k] {
                    let p = p as usize;
                    v += (lay_base[p] + o - bedrock[p]).greater(Gf::ZERO) * d.geom.area[p];
                }
                v
            };
            let (mut lo, mut hi) = (-reach, reach);
            for _ in 0..FILL_HALVINGS {
                let mid = (lo + hi) * Gf::HALF;
                if volume(mid) <= target[k] {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            lo
        })
        .collect();
    // The offsets laid between the nodes as the rows are (whole metres; a node outside the domain at nought).
    struct Offsets<'a> {
        index: &'a BTreeMap<u32, usize>,
        offset: &'a [Gf],
    }
    impl ZField for Offsets<'_> {
        fn z_m(&self, node: u32) -> Option<i16> {
            let o = self
                .index
                .get(&node)
                .map_or(0.0, |&k| self.offset[k].to_f64());
            Some(o.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16)
        }
        fn water_facies(&self, _node: u32) -> Option<(i16, u8)> {
            None
        }
        fn province(&self, _node: u32) -> Option<u8> {
            None
        }
        fn water_side(&self, _node: u32) -> Option<crate::artifact::Side> {
            None
        }
    }
    if laid_base.is_some() {
        // ★ THE OFFSETS READ BY THE SAME GAUSSIAN, no correction rounds (undoing a blur swings the offsets: the doc above).
        let mut by_ref = vec![Gf::ZERO; d.refs.len()];
        for (k, &r) in d.node_ref.iter().enumerate() {
            if let Some(o) = by_ref.get_mut(r as usize) {
                *o = offset[k];
            }
        }
        for (p, hp) in h.iter_mut().enumerate() {
            let (mut num, mut den) = (Gf::ZERO, Gf::ZERO);
            for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
                num += d.wval[t] * by_ref[d.wnode[t] as usize];
                den += d.wval[t];
            }
            let laid = if den > Gf::ZERO { num / den } else { Gf::ZERO };
            *hp = bedrock[p].greater(lay_base[p] + laid);
        }
        return;
    }
    let index: BTreeMap<u32, usize> = d.nodes.iter().enumerate().map(|(k, &n)| (n, k)).collect();
    let mut laid = vec![Gf::ZERO; bedrock.len()];
    for round in 0..=FILL_CORRECTIONS {
        let field = Offsets {
            index: &index,
            offset: &offset,
        };
        for (p, c) in d.cells.iter().enumerate() {
            laid[p] = Face::from_index(c.face)
                .and_then(|face| sample_z(lattice, &field, face, L1_RUNG, c.i, c.j))
                .map_or(Gf::ZERO, |g| metres_over_sea(g, 0));
        }
        if round == FILL_CORRECTIONS {
            break;
        }
        for k in 0..nl {
            let (mut v, mut wet) = (Gf::ZERO, Gf::ZERO);
            for &p in &points[k] {
                let p = p as usize;
                let over = top_base[p] + laid[p] - bedrock[p];
                if over > Gf::ZERO {
                    v += over * d.geom.area[p];
                    wet += d.geom.area[p];
                }
            }
            if wet > Gf::ZERO {
                offset[k] += (target[k] - v) / wet;
            }
        }
    }
    for (p, hp) in h.iter_mut().enumerate() {
        *hp = bedrock[p].greater(top_base[p] + laid[p]);
    }
}

/// ★ THE NODES' VISIBLE SURFACE READ BY THE DOMAIN'S GAUSSIAN at each point (the fill's smooth top, BENCH ONLY): each read
/// node's row over the sea, or its water's level where that stands higher (the sea, a lake), weighted as the rises are.
fn visible_read(d: &Domain, rows: &Artifact) -> Vec<Gf> {
    let sea = i32::from(rows.sea_m);
    let vis: Vec<Gf> = d
        .refs
        .iter()
        .map(|&m| {
            let r = rows.rows[m as usize];
            let z = i32::from(r.z_m) - sea;
            let w = if r.water_m == crate::artifact::DRY_M {
                z
            } else {
                z.max(i32::from(r.water_m) - sea)
            };
            Gf::from_i32(w)
        })
        .collect();
    (0..d.dirs.len())
        .map(|p| {
            let (mut num, mut den) = (Gf::ZERO, Gf::ZERO);
            for t in d.wstart[p] as usize..d.wstart[p + 1] as usize {
                num += d.wval[t] * vis[d.wnode[t] as usize];
                den += d.wval[t];
            }
            if den > Gf::ZERO { num / den } else { Gf::ZERO }
        })
        .collect()
}

/// ★ B357 (C)'s BENCH (never the game's): the 128 m solve's domain and rounds over ANY square of nodes — the coarse start and the
/// fine rounds of [`solve_l1_inner`] on `side × side` nodes from `(ni0, nj0)` of `face` under the game's rule ([`OutletRule::Deltas`],
/// no lake's level) — so a block of tiles solved as one domain is timed against its tiles' own domains. Returns the seconds of the
/// domains and of the rounds by the caller's clock `now` (seconds; the generator reads no clock), the coarse and the fine rounds,
/// and the fine domain's points.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn bench_square_rounds(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    fill: Option<&AlluvialFill<'_>>,
    face: Face,
    (ni0, nj0): (i32, i32),
    side: i32,
    now: &dyn Fn() -> f64,
) -> Option<(f64, f64, usize, usize, usize)> {
    let levels = BTreeMap::new();
    let solving = Waters::new(lattice, artifact, &levels).drowned();
    let prepare = |d: &mut Domain| {
        drowned_exits(d, lattice, artifact, &solving);
        d.outlet = standing_water_outlets(d, &solving);
        base_levels(d, &solving);
        if let Some(f) = fill {
            fill_base_levels(d, f, &solving);
        }
        exits_at_bed(d, body, lattice, artifact);
    };
    let t0 = now();
    let mut coarse = domain_nodes(body, lattice, artifact, COARSE_RUNG, face, (ni0, nj0), side)?;
    prepare(&mut coarse);
    let mut fine = domain_nodes(body, lattice, artifact, L1_RUNG, face, (ni0, nj0), side)?;
    prepare(&mut fine);
    let t1 = now();
    let t_domains = t1 - t0;
    let (mut uc, mut hc) = (coarse.ref_u0.clone(), coarse.base.clone());
    let coarse_rounds = fine_rounds(&coarse, &mut uc, &mut hc);
    let mut u: Vec<Gf> = fine
        .refs
        .iter()
        .zip(&fine.ref_u0)
        .map(|(m, &u0)| coarse.refs.binary_search(m).map_or(u0, |i| uc[i]))
        .collect();
    let mut h = fine.base.clone();
    let mut from = 0u32;
    for ((hp, dir), &out) in h.iter_mut().zip(&fine.dirs).zip(&fine.outlet) {
        if out {
            continue;
        }
        if let Some((t, w)) = locate(&coarse.dirs, &coarse.graph, from, dir) {
            let v = coarse.graph.tris[t as usize];
            *hp = w[0] * hc[v[0] as usize] + w[1] * hc[v[1] as usize] + w[2] * hc[v[2] as usize];
            from = t;
        }
    }
    let fine_rounds_run = fine_rounds(&fine, &mut u, &mut h);
    Some((
        t_domains,
        now() - t1,
        coarse_rounds,
        fine_rounds_run,
        fine.base.len(),
    ))
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn solve_l1_inner(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    artifact: &Artifact,
    key: TileKey,
    rule: OutletRule,
    levels: &BTreeMap<u32, i32>,
    ice: Option<&GlacialNodes<'_>>,
    form: Option<&UpliftForm<'_>>,
    transient: Option<&TransientForm<'_>>,
    fill: Option<&AlluvialFill<'_>>,
    creep: Option<Creep>,
    rivers: Option<&super::hydraulics::RiverLaws<'_>>,
    workers: usize,
) -> Option<L1Tile> {
    let waters = Waters::new(lattice, artifact, levels);
    // The solve's view: the same waters, or under [`OutletRule::Drowned`] every lake's basin as land.
    let solving = match rule {
        OutletRule::Drowned | OutletRule::Graded | OutletRule::Deltas => {
            Waters::new(lattice, artifact, levels).drowned()
        }
        _ => Waters::new(lattice, artifact, levels),
    };
    let wet_rule = rule != OutletRule::Today;
    let mut coarse = domain_on(body, lattice, artifact, COARSE_RUNG, key, workers)?;
    if wet_rule {
        drowned_exits(&mut coarse, lattice, artifact, &solving);
        coarse.outlet = standing_water_outlets(&coarse, &solving);
        base_levels(&mut coarse, &solving);
        if let Some(f) = fill {
            fill_base_levels(&mut coarse, f, &solving);
        }
        exits_at_bed(&mut coarse, body, lattice, artifact);
    }
    let mut uc = coarse.ref_u0.clone();
    let mut hc = coarse.base.clone();
    // ★ THE COARSE START BY THE SETTLE LAW (ruling B357 (D)): the fine rounds' own method at the coarse rung (the drainage built
    // every second round, the least-height steady state, the contact rule on the column the rung resolves), ended by the settle law.
    // MEASURED before: B80's ten rounds of the drainage rebuilt every pass ran every round to its 60-pass bound (B92: rebuilt every
    // pass the drainage never settles) — 600 passes on every tile, 7 % of a land tile's solve.
    let mut passes = vec![fine_rounds(&coarse, &mut uc, &mut hc)];
    let mut fine = domain_on(body, lattice, artifact, L1_RUNG, key, workers)?;
    // The smooth 8 km surface at each fine point (the domain's own base before any outlet changes it).
    let smooth = fine.base.clone();
    if wet_rule {
        drowned_exits(&mut fine, lattice, artifact, &solving);
        fine.outlet = standing_water_outlets(&fine, &solving);
        base_levels(&mut fine, &solving);
        if let Some(f) = fill {
            fill_base_levels(&mut fine, f, &solving);
        }
        exits_at_bed(&mut fine, body, lattice, artifact);
    }
    // The fine rises: the coarse start's where it read the node, else the first rise by the row.
    let mut u: Vec<Gf> = fine
        .refs
        .iter()
        .zip(&fine.ref_u0)
        .map(|(m, &u0)| coarse.refs.binary_search(m).map_or(u0, |i| uc[i]))
        .collect();
    // The fine start: the coarse heights at each fine point (the outlets keep their base).
    let mut h = fine.base.clone();
    let mut from = 0u32;
    for ((hp, dir), &out) in h.iter_mut().zip(&fine.dirs).zip(&fine.outlet) {
        if out {
            continue;
        }
        if let Some((t, w)) = locate(&coarse.dirs, &coarse.graph, from, dir) {
            let v = coarse.graph.tris[t as usize];
            *hp = w[0] * hc[v[0] as usize] + w[1] * hc[v[1] as usize] + w[2] * hc[v[2] as usize];
            from = t;
        }
    }
    if let Some(nodes) = ice {
        let mut ela_m = Vec::with_capacity(h.len());
        let mut t_sea_c = Vec::with_capacity(h.len());
        let mut t_line_c = Vec::with_capacity(h.len());
        for &pn in &fine.pnode {
            let (e, t, l) = (nodes.at)(fine.nodes[pn as usize]).unwrap_or((
                Gf::from_i64(1_000_000),
                Gf::ZERO,
                Gf::ZERO,
            ));
            ela_m.push(e);
            t_sea_c.push(t);
            t_line_c.push(l);
        }
        fine.ice = Some(GlacialField {
            ela_m,
            t_sea_c,
            t_line_c,
            lapse_k_m: nodes.lapse_k_m,
            gravity: nodes.gravity,
            states: nodes.states.clone(),
        });
    }
    fine.creep = creep;
    if let Some(f) = form {
        fine.uplift_form = Some(
            fine.dirs
                .iter()
                .map(|d| Gf::from_f64((f.ln_factor)(d)))
                .collect(),
        );
    }
    passes.push(fine_rounds(&fine, &mut u, &mut h));
    if let Some(t) = transient {
        transient_form(&fine, &smooth, &u, &mut h, t);
    }
    if rule == OutletRule::Graded {
        passes.push(graded_rounds(&mut fine, &waters, &smooth, &mut u, &mut h));
    }
    // ★ THE ALLUVIAL FILL (B253, BENCH ONLY): the laid rock back over the bedrock just solved, at its own volume.
    if let Some(f) = fill {
        // The drawn rows' smooth surface at the same points (the domain's own base rule, `sample_z` read on the top's rows;
        // no second domain).
        let sea = f.top.sea_m;
        let top_base: Vec<Gf> = fine
            .cells
            .iter()
            .map(|c| {
                Face::from_index(c.face)
                    .and_then(|face| sample_z(lattice, f.top, face, L1_RUNG, c.i, c.j))
                    .map_or(Gf::ZERO, |z| metres_over_sea(z, sea))
            })
            .collect();
        let laid_base = f.smooth.then(|| visible_read(&fine, f.top));
        alluvial_fill(
            &fine,
            lattice,
            &top_base,
            laid_base.as_deref(),
            f,
            &waters,
            &mut h,
        );
    }
    // ★ (B381, the solve's speed) The domain's nodes' seasons read once for the solve's two readings of the flows (the deltas' and
    // the channels', [`super::hydraulics::KeptSeasons`]; before: each node's bucket run twice a tile; MEASURED: the six stand tiles
    // on one thread 48.7 → 47.4 s).
    let kept =
        rivers.map(|laws| super::hydraulics::KeptSeasons::of(laws.seasons, &fine.nodes, workers));
    let kept_laws = rivers
        .zip(kept.as_ref())
        .map(|(laws, seasons)| super::hydraulics::RiverLaws {
            seasons,
            year_s: laws.year_s,
        });
    let rivers = kept_laws.as_ref();
    let deltas = if rule == OutletRule::Deltas {
        delta_fans(
            &fine,
            &waters,
            artifact,
            lattice,
            body.facts().gravity_mm_s2,
            &mut h,
            rivers,
        )
    } else {
        Vec::new()
    };
    // THE RIVER CARVE (the bench's rule only until the world move): the channels of the settled drainage.
    let carve = wet_rule.then(|| {
        let (t, _) = network(&fine, &h);
        // The rung's cell: rung 0 is one metre, each rung twice the one under it.
        let cell_m = Gf::from_i64(1i64 << L1_RUNG);
        let ch = match rivers {
            // ★ THE RIVERS' LAWS (B338–B341), given only where the level moves (the bench until the world move: the 128 m word
            // is never salted, `bins::lowland_fill::salt`): the seasons' flows of the runoff, the channels and their water.
            Some(laws) => {
                let node_of = |p: usize| Some(fine.nodes[fine.pnode[p] as usize]);
                let flows = super::hydraulics::seasonal_flows(&t, &fine.runoff, &node_of, laws);
                let area =
                    super::hydraulics::drainage_area(&t, &fine.geom.area, &fine.water, &fine.rain);
                // Each point's standing water: the lake its 8 km node lies under (its level) — a delta's top built over the
                // lake's old floor too, which stands in that lake's backwater —, or the sea (at nought on these heights).
                let under = lake_points(&fine, &waters, &h);
                let control = |p: usize| {
                    let node = fine.nodes[fine.pnode[p] as usize];
                    under[p]
                        .or_else(|| {
                            waters
                                .under_lake(node)
                                .then(|| waters.level_m(node))
                                .flatten()
                        })
                        .map(Gf::to_f64)
                        .or_else(|| (waters.sea(node) | (h[p] <= Gf::ZERO)).then_some(0.0))
                };
                super::carve::channels_by_law_on(
                    &t,
                    &fine.graph,
                    &flows,
                    &h,
                    &area,
                    &control,
                    &fine.inflow_slope,
                    body.facts().gravity_mm_s2,
                    cell_m,
                    workers,
                )
            }
            None => {
                let q = super::tree::accumulate(&t, &fine.water);
                super::carve::channels(&t, &fine.graph, &q, body.facts().gravity_mm_s2, cell_m)
            }
        };
        (t, ch, cell_m)
    });
    let r_m = Gf::from_f64(body.radius_m());
    // The raster: the tile and half its buffer, cell centres at this rung, by the walk's weights.
    let n_r = body.ladder().cells_per_edge(L1_RUNG);
    let shift = cells_per_node_shift(body, lattice, L1_RUNG)?;
    let half = BUFFER_NODES >> 1;
    let (i0, j0) = (
        (key.tx * TILE_NODES - half) << shift,
        (key.ty * TILE_NODES - half) << shift,
    );
    let side = ((TILE_NODES + 2 * half) << shift) as usize;
    let inv_n = vd_recipe::bend::inv_n_of(n_r);
    let mut quarters = Vec::with_capacity(side * side);
    let mut river = vec![i32::MIN; side * side];
    // Each raster cell's node: its standing water ([`Waters`], quarter metres over the sea), its lake (where it lies under
    // one) and its row (quarter metres over the sea).
    let mut node_level: Vec<Option<i32>> = Vec::with_capacity(side * side);
    let mut cell_lake: Vec<u32> = Vec::with_capacity(side * side);
    let mut cell_row: Vec<i32> = Vec::with_capacity(side * side);
    let sea = i32::from(artifact.sea_m);
    // The rows a lake's pass reads (`cell_row`): under the alluvial fill (B253, bench only) the drawn rows — the bedrock's
    // stand each node's fill under them, so a filled plain beside a lake would read as lower ground and drain the lake.
    let rows_of = fill.map_or(artifact, |f| f.top);
    let mut share = vec![0u8; side * side];
    let mut row_from = 0u32;
    for b in 0..side as i32 {
        let mut from = row_from;
        for a in 0..side as i32 {
            let Some((c, node)) = chart_cell(key.face, i0 + a, j0 + b, n_r as i32).and_then(|c| {
                let f = Face::from_index(c.face)?;
                Some((c, lattice.index(f, c.i >> shift, c.j >> shift)))
            }) else {
                quarters.push(i32::MIN);
                node_level.push(None);
                cell_lake.push(super::spill::NO_LAKE);
                cell_row.push(i32::MAX);
                continue;
            };
            let level = waters.level_q(node);
            node_level.push(level);
            cell_lake.push(if level.is_some() && waters.under_lake(node) {
                waters.lake_of(node)
            } else {
                super::spill::NO_LAKE
            });
            cell_row.push(4 * (i32::from(rows_of.rows[node as usize].z_m) - sea));
            let q = vd_recipe::bend::direction(i32::from(c.face), c.i, c.j, inv_n);
            let (t, w) = locate(&fine.dirs, &fine.graph, from, &q)?;
            let v = fine.graph.tris[t as usize];
            let mut z = w[0] * h[v[0] as usize] + w[1] * h[v[1] as usize] + w[2] * h[v[2] as usize];
            if let Some((tree, ch, cell_m)) = &carve {
                let cv = super::carve::carve_cell(ch, &fine.dirs, tree, &h, r_m, v, &q, z, *cell_m);
                z = cv.z;
                if let Some(bank) = cv.bank {
                    river[quarters.len()] =
                        (bank * Gf::from_i64(4) + Gf::HALF).floor().to_i64_floor() as i32;
                }
                share[quarters.len()] =
                    (cv.share.lesser(Gf::ONE) * Gf::from_i64(255) + Gf::HALF).to_i64_floor() as u8;
            }
            quarters.push((z * Gf::from_i64(4) + Gf::HALF).floor().to_i64_floor() as i32);
            if a == 0 {
                row_from = t;
            }
            from = t;
        }
    }
    let (water, spills) = if carve.is_some() {
        (
            super::water::raster_water(&quarters, side, &node_level, &river),
            super::spill::raster_passes(&quarters, side, &cell_lake, &cell_row, |l| {
                waters.lake_level_q(l)
            }),
        )
    } else {
        (vec![super::water::DRY; side * side], Vec::new())
    };
    let links = carve.as_ref().map_or_else(Vec::new, |(t, ch, _)| {
        super::river_list::of_channels(&ch.law, &t.recv, &fine.cells, &fine.ks)
    });
    Some(L1Tile {
        side,
        water,
        spills,
        deltas,
        quarters,
        points: fine.dirs.len(),
        passes,
        river,
        river_share: share,
        links,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact::{ZField, log2_class};
    use crate::home::{HOME_SYSTEM_AGE_YR, home_moon, home_planet, home_solve_words};
    use crate::solve::{Schedule, SolveWords};

    /// A `w × w` lattice of points, each joined to its four neighbours (lists in increasing index), the links' lengths 100 m
    /// to 131 m by a fixed rule; and the point `w²` joined to nothing.
    fn lattice_graph(w: usize) -> (Graph, Vec<Gf>) {
        let (mut start, mut adj, mut len) = (vec![0u32], Vec::new(), Vec::new());
        for y in 0..w {
            for x in 0..w {
                let p = y * w + x;
                let mut near = Vec::new();
                if y > 0 {
                    near.push(p - w);
                }
                if x > 0 {
                    near.push(p - 1);
                }
                if x + 1 < w {
                    near.push(p + 1);
                }
                if y + 1 < w {
                    near.push(p + w);
                }
                for m in near {
                    adj.push(m as u32);
                    len.push(Gf::from_i64(100 + ((p * 7 + m * 13) & 31) as i64));
                }
                start.push(adj.len() as u32);
            }
        }
        start.push(adj.len() as u32);
        let graph = Graph {
            tris: Vec::new(),
            tri_n: Vec::new(),
            start,
            adj,
        };
        (graph, len)
    }

    /// Each point pinned (an outlet) or free, as the walk's states.
    fn pinned_states(pins: &[bool]) -> Vec<u8> {
        pins.iter()
            .map(|&o| u8::from(o) * (WALK_PINNED | WALK_SET))
            .collect()
    }

    /// ★ (B381) THE WALK ON THE WORDS' QUEUE IS THE WALK ON THE PAIRS': by its slopes and by the contact rule on layers, over a
    /// lattice with flat stretches (many points at one key, taken by index), two pinned edges and a point no pin reaches (its base).
    #[test]
    fn the_walk_on_words_is_the_walk_on_pairs() {
        let w = 32;
        let n = w * w + 1;
        let (graph, len) = lattice_graph(w);
        // The first row and the last column pinned.
        let pins: Vec<bool> = (0..n).map(|p| (p < w) | (p & (w - 1) == w - 1)).collect();
        let base: Vec<Gf> = (0..n).map(|p| Gf::from_i64((p & 7) as i64 - 3)).collect();
        // Slopes: nought over a quarter of the points (flats), else 0.001–0.512.
        let slopes: Vec<Gf> = (0..n)
            .map(|p| {
                Gf::from_f64(if p & 3 == 0 {
                    0.0
                } else {
                    (((p * 37) & 511) + 1) as f64 * 1.0e-3
                })
            })
            .collect();
        // Two or three layers a point: a basement, a soft bed and a hard cap, their slopes by the point.
        let mut layers = Layers {
            start: vec![0],
            items: Vec::new(),
        };
        for p in 0..n {
            let count = 2 + (p & 1);
            for k in 0..count {
                layers.items.push(Layer {
                    top: Gf::from_f64(if k + 1 == count {
                        1.0e12
                    } else {
                        -20.0 + 15.0 * k as f64 + (p & 3) as f64
                    }),
                    ln_k: Gf::ZERO,
                    slope: Gf::from_f64([0.02, 0.4, 0.05][k] * (1 + (p & 3)) as f64),
                });
            }
            layers.start.push(layers.items.len() as u32);
        }
        for relax in [Relax::Slopes(&slopes), Relax::Contact(&layers)] {
            let (mut by_words, mut by_pairs) = (vec![Gf::ZERO; n], vec![Gf::ONE; n]);
            let state = pinned_states(&pins);
            assert!(walk(
                &graph,
                &len,
                &base,
                state.clone(),
                relax,
                WalkQueue::words(n),
                &mut by_words
            ));
            let pairs = WalkQueue::Pairs(std::collections::BinaryHeap::new());
            assert!(walk(
                &graph,
                &len,
                &base,
                state,
                relax,
                pairs,
                &mut by_pairs
            ));
            assert_eq!(by_words, by_pairs);
            // The pins at their base, the lone point at its base, every other point over the pin it was reached from.
            assert_eq!(by_words[0], base[0]);
            assert_eq!(by_words[n - 1], base[n - 1]);
            assert!(by_words[w + 1] >= base[1]);
        }
        // A key past the words' room (a height of 10¹⁵ m): the words' walk says so, and the walk is walked again on the pairs.
        let mut far = base.clone();
        far[0] = Gf::from_f64(1.0e15);
        far[1] = Gf::from_f64(-1.0e15);
        let (mut once, mut pairs_h) = (vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
        assert!(!walk(
            &graph,
            &len,
            &far,
            pinned_states(&pins),
            Relax::Slopes(&slopes),
            WalkQueue::words(n),
            &mut once
        ));
        least_walk(
            &graph,
            &len,
            &far,
            pinned_states(&pins),
            Relax::Slopes(&slopes),
            &mut once,
        );
        let pairs = WalkQueue::Pairs(std::collections::BinaryHeap::new());
        walk(
            &graph,
            &len,
            &far,
            pinned_states(&pins),
            Relax::Slopes(&slopes),
            pairs,
            &mut pairs_h,
        );
        assert_eq!(once, pairs_h);
        assert_eq!(once[0], far[0]);
        // No point: an empty walk.
        let empty = Graph {
            tris: Vec::new(),
            tri_n: Vec::new(),
            start: vec![0],
            adj: Vec::new(),
        };
        assert!(walk(
            &empty,
            &[],
            &[],
            Vec::new(),
            Relax::Slopes(&[]),
            WalkQueue::words(0),
            &mut []
        ));
    }

    /// ★ (B381) EACH POINT'S RESOLVED LAYERS IN ONE LIST: the columns' own layers in the points' order, and each layer's slope a
    /// round `exp((a − ln k)/n)` under the repose — the same on any number of threads.
    #[test]
    fn the_layers_list_holds_each_columns_own_and_their_slopes() {
        use super::super::rock::{PointColumn, Segment};
        let column = |base: f64, k: f64| PointColumn {
            cover_base: Gf::from_f64(base),
            segments: vec![
                Segment {
                    top: Gf::from_f64(base + 80.0),
                    k: Gf::from_f64(k),
                    family: 0,
                    flat: true,
                },
                Segment {
                    top: Gf::from_f64(base + 400.0),
                    k: Gf::from_f64(4.0 * k),
                    family: 0,
                    flat: true,
                },
            ],
            basement_k: Gf::from_f64(0.1),
        };
        let columns: Vec<PointColumn> = (0..200)
            .map(|p| column(f64::from(p), 1.0 + f64::from(p) * 0.01))
            .collect();
        let w = Gf::from_f64(TAN_REPOSE) * Gf::from_i64(128);
        let mut one = Layers::of(&columns, w);
        for (p, c) in columns.iter().enumerate() {
            let own: Vec<(Gf, Gf)> = one.at(p).iter().map(|l| (l.top, l.ln_k)).collect();
            assert_eq!(own, c.resolved_layers(w));
        }
        let rise = |p: usize| Gf::from_f64(-9.0 + p as f64 * 0.03);
        one.set_slopes(&rise, 1);
        let l = one.at(7)[1];
        assert_eq!(
            l.slope,
            ((rise(7) - l.ln_k) * Gf::from_f64(1.0 / JOINT_N))
                .exp_fine()
                .lesser(Gf::from_f64(TAN_REPOSE))
        );
        let mut many = Layers::of(&columns, w);
        many.set_slopes(&rise, 3);
        assert_eq!(many.items, one.items);
    }

    /// The bed's depth law on the doc's two rivers (300 km² over an 8 km link: a 40 m drop on the hills, 1 m on a plain),
    /// and nought with no drop, no area, or a link shorter than the channel head's distance.
    #[test]
    fn a_river_leaves_at_its_bed_by_the_channel_law() {
        let (area, len) = (Gf::from_f64(3.0e8), Gf::from_f64(8_000.0));
        let hill = bed_depth_m(Gf::from_f64(40.0 / 8_000.0), area, len).to_f64();
        assert!((hill - 57.1).abs() < 0.2, "{hill}");
        let plain = bed_depth_m(Gf::from_f64(1.0 / 8_000.0), area, len).to_f64();
        assert!((plain - 1.43).abs() < 0.01, "{plain}");
        assert_eq!(bed_depth_m(Gf::ZERO, area, len), Gf::ZERO);
        assert_eq!(bed_depth_m(Gf::from_f64(0.01), Gf::ZERO, len), Gf::ZERO);
        assert_eq!(
            bed_depth_m(Gf::from_f64(0.01), area, Gf::from_f64(200.0)),
            Gf::ZERO
        );
    }

    #[test]
    fn a_class_decodes_to_its_lower_bound_and_a_rung_nests_by_its_shift() {
        // 1 000 falls in the class of 992 … 1 022; the next class starts at 1 023; the first class is nought.
        let c = log2_class(1_000, 4);
        assert_eq!(
            [
                decode_class(c, 4),
                decode_class(c + 1, 4),
                decode_class(0, 4)
            ],
            [991, 1_023, 0]
        );
        let body = home_planet();
        let lattice = MacroLattice::of(&body).expect("a lattice");
        assert_eq!(cells_per_node_shift(&body, &lattice, L1_RUNG), Some(6));
        let one =
            MacroLattice::with_edge(&body, body.ladder().n).expect("a lattice of one-cell nodes");
        assert_eq!(cells_per_node_shift(&body, &one, L1_RUNG), None);
    }

    /// ★ ONE 128 m TILE OF THE WET MOON, END TO END (the bench's premise: `erosion_bench --fine-moon`). The tile is
    /// picked by a rule — the most land nodes, the first of equals, faces then rows then columns — and solves: the coarse
    /// start's ten rounds and this level's three, each within its passes; the raster the tile and half its buffer, every
    /// cell a face holds given a height.
    #[test]
    fn the_wet_moon_tile_with_the_most_land_solves_end_to_end() {
        let moon = home_moon();
        let words = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let (state, facies, _) =
            crate::test_solves::solved(&moon, &words, Schedule::standard(HOME_SYSTEM_AGE_YR));
        let climate =
            crate::climate::climate(&moon, &lattice, &words, &state.z, Some(state.sea_view()));
        let artifact = Artifact::of(&state, &facies, &climate, true);
        let edge = lattice.edge as i32;
        let mut best = (
            0usize,
            TileKey {
                face: Face::PosX,
                tx: 0,
                ty: 0,
            },
        );
        for f in 0..6u8 {
            let face = Face::from_index(f).expect("a face");
            for ty in 0..=(edge - 1) >> 3 {
                for tx in 0..=(edge - 1) >> 3 {
                    let land = (0..64)
                        .map(|k| (tx * 8 + (k & 7), ty * 8 + (k >> 3)))
                        .filter(|&(i, j)| (i < edge) & (j < edge))
                        .filter(|&(i, j)| {
                            artifact
                                .z_m(lattice.index(face, i, j))
                                .is_some_and(|z| z > artifact.sea_m)
                        })
                        .count();
                    if land > best.0 {
                        best = (land, TileKey { face, tx, ty });
                    }
                }
            }
        }
        let tile = solve_l1(&moon, &lattice, &artifact, best.1).expect("the tile solves");
        // The fine rounds' own end (ruling B92): within a bound of none no round runs and the start stands as it was.
        let fine = domain(&moon, &lattice, &artifact, L1_RUNG, best.1).expect("the fine domain");
        let (mut u, mut h) = (fine.ref_u0.clone(), fine.base.clone());
        assert_eq!(fine_rounds_within(&fine, &mut u, &mut h, 0), 0);
        assert_eq!((u, h), (fine.ref_u0.clone(), fine.base.clone()));
        assert_eq!((tile.side, tile.quarters.len()), (640, 640 * 640));
        // ★ (B381) The same domain and the same tile on three threads (B64: the same bytes on any number of them).
        let many = domain_on(&moon, &lattice, &artifact, L1_RUNG, best.1, 3).expect("the domain");
        assert_eq!(
            (&many.dirs, &many.cells, &many.ks),
            (&fine.dirs, &fine.cells, &fine.ks)
        );
        assert_eq!(
            (&many.graph, &many.geom, &many.pnode),
            (&fine.graph, &fine.geom, &fine.pnode)
        );
        assert_eq!(
            (&many.wstart, &many.wnode, &many.wval),
            (&fine.wstart, &fine.wnode, &fine.wval)
        );
        assert_eq!(
            (&many.base, &many.water, &many.columns),
            (&fine.base, &fine.water, &fine.columns)
        );
        let on_three = solve_l1_inner(
            &moon,
            &lattice,
            &artifact,
            best.1,
            OutletRule::Today,
            &BTreeMap::new(),
            None,
            None,
            None,
            None,
            None,
            None,
            3,
        );
        assert_eq!(on_three.as_ref(), Some(&tile));
        // The rivers' laws' tile (every season the year's mean) on one thread and on three: the same bytes.
        struct Even;
        impl super::super::hydraulics::NodeSeasons for Even {
            fn factors(&self, _node: u32) -> Option<Vec<f64>> {
                None
            }
        }
        let laws = super::super::hydraulics::RiverLaws {
            seasons: &Even,
            year_s: 3.0e7,
        };
        let levels = BTreeMap::new();
        let one = solve_l1_rivers(
            &moon,
            &lattice,
            &artifact,
            best.1,
            OutletRule::Deltas,
            &levels,
            None,
            &laws,
        )
        .expect("the rivers' tile");
        let three = solve_l1_rivers_on(
            &moon,
            &lattice,
            &artifact,
            best.1,
            OutletRule::Deltas,
            &levels,
            None,
            &laws,
            3,
        );
        assert_eq!(three, Some(one));
        // The coarse start's rounds and this level's (B357 (D): both by the settle law), each within the bound.
        assert_eq!(tile.passes.len(), 2, "{:?}", tile.passes);
        assert!(
            tile.passes
                .iter()
                .all(|p| (1..=FINE_ROUND_BOUND).contains(p)),
            "{:?}",
            tile.passes
        );
        // Every raster cell a face holds has a height; only the cube corner's diagonal region has none.
        let shift = cells_per_node_shift(&moon, &lattice, L1_RUNG).expect("nests") as i32;
        let n7 = edge << shift;
        let (i0, j0) = (
            (best.1.tx * TILE_NODES - 1) << shift,
            (best.1.ty * TILE_NODES - 1) << shift,
        );
        let unheld = (0..640)
            .flat_map(|b| (0..640).map(move |a| (a, b)))
            .filter(|&(a, b)| {
                chart_cell(best.1.face, i0 + a, j0 + b, n7).is_some()
                    & (tile.quarters[(b * 640 + a) as usize] == i32::MIN)
            })
            .count();
        assert_eq!(unheld, 0);
        // MEASURED on the bench (release, 2026-10-11): the rule picks (NegX, 7, 0), all 64 nodes land, 563 134 points,
        // 3.4 s, the heights −0.8 … 80.8 m over the sea; since generator 27 (the seasons' climate, 2026-10-17) it picked
        // (NegX, 7, 2); since generator 30 (the world move, ruling B266: the moon's 8 km world moved) it picks (NegX, 6, 0) — the
        // pick reads the 8 km world alone, before any 128 m solve (MEASURED 2026-12-03, B354's run).
        assert_eq!(
            best.1,
            TileKey {
                face: Face::NegX,
                tx: 6,
                ty: 0
            }
        );
    }
}
