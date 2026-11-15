//! ★ L2 — THE SEASONAL MOIST ENERGY BALANCE on the climate grid (the design §3.2; North, Short & Mengel 1983's land–sea
//! structure, Siler, Roe & Armour 2018's moist transport):
//!
//! `C·∂T/∂t = Q·(1 − α) − (A + B·T) + ∇·((p_s/g)·D·∇h)`, `h = c_p·T + L·RH·q*(T)`,
//!
//! solved by IMPLICIT STEPS through the year (the proven route: spacesim's and climlab's). Each step is one linear solve:
//! the moist diffusivity `∂h/∂T` is taken at the step's start as the mean of each edge's two cells (so the operator is
//! symmetric and positive, and a Jacobi-preconditioned conjugate gradient in a fixed order solves it), and the moist
//! part's curvature over the edge — `h_j − h_i − ∂h/∂T·(T_j − T_i)` — rides the step's right side. The year repeats
//! until two years agree ([`periodic_year`]).
//!
//! The constants and their bodies (B41): `B` = 1.9 W/(m²·K) and the Bond albedo (today's climate law, Earth); `D` =
//! 1.16 × 10⁶ m²/s (Siler et al. 2018, fitted on ERA-Interim, Earth); the sea's 50 m mixed layer (today's, Earth's
//! mid-latitude ocean); the latent heat of water at 0 °C, 2.501 × 10⁶ J/kg (water's own). `A` is no constant: it is
//! solved so the body's annual global mean is the charter's surface temperature, `A = Q̄·(1 − α) − B·T_charter` (the
//! diffusion conserves energy).
//!
//! **Example.** On the home planet the north polar continent stands under a sun that sets for a quarter of the year and
//! shines all day at midsummer; its small heat capacity lets it swing tens of kelvin, while the sea beside it, fifty
//! metres of water deep, swings a few. The energy the balance carries from the summer continent is what the rain belt
//! and the monsoon read next.

use crate::climate::saturation_vapour_pa;
use crate::gf::Gf;

use super::grid::{ClimateGrid, cyclic_three_band};
use super::sun::SunTable;

/// ★ THE LATENT HEAT OF VAPORISATION of water at 0 °C, J/kg (water's own property).
pub const LATENT_J_KG: f64 = 2.501e6;
/// ★ THE MOIST DIFFUSIVITY of the energy balance, m²/s (Siler, Roe & Armour 2018, fitted on ERA-Interim: calibration
/// body Earth, a constant the law cannot compute yet).
pub const DIFFUSIVITY_M2_S: f64 = 1.16e6;
/// The molar mass of water, kg/mol (water's own).
pub const WATER_KG_MOL: f64 = 18.015e-3;
/// ★ THE CONJUGATE GRADIENT'S STOP: every cell's residual, divided by its diagonal, under this many kelvin.
pub const SOLVE_TOL_K: f64 = 1e-7;
/// ★ THE ICE–ALBEDO LAW (Williams & Kasting 1997; North, Short & Mengel 1983; Earth's calibration, named): a surface
/// fully frozen below 263.15 K and free above 273.15 K, linear between, reflects `ICE_CONTRAST` more of the sunlight
/// than the ice-free surface (Earth's ice 0.62 against its ice-free planet's 0.30). The ice-free albedo is SOLVED so the
/// body's sunlight-weighted mean albedo over the year is the charter's Bond albedo — the same closure the outgoing
/// longwave's `A` makes, so the charter's two words still hold exactly.
pub const ICE_FROZEN_K: f64 = 263.15;
pub const ICE_FREE_K: f64 = 273.15;
pub const ICE_CONTRAST: f64 = 0.32;
/// A bound on the conjugate gradient's iterations: never reached by a well-posed step (the bench reports the count);
/// past it the step returns what it holds and says so.
pub const SOLVE_BOUND: usize = 20_000;
/// ★ STAGE B's STOP (ruling B171): the passes between the air and the water end when no column changes its state and no
/// air moves more than this many kelvin nor any held column this many kg/m² over a pass.
pub const QE_TOL: f64 = 1e-5;
/// A bound on stage B's passes in one step: never reached by a well-posed step (the bench reports the count).
pub const QE_BOUND: usize = 200;

/// The body's words the balance reads, computed once from the charter.
#[derive(Clone, Copy, Debug)]
pub struct BalanceWords {
    /// The outgoing longwave's sensitivity `B`, W/(m²·K).
    pub b_w_m2_k: Gf,
    /// `1 − α`, the share of the sunlight the body keeps (the charter's Bond albedo `α`, the year's mean).
    pub kept: Gf,
    /// Whether ice can form: the body holds water (a dry body's surface does not frost into ice sheets).
    pub ice: bool,
    /// The charter's annual global mean surface temperature, K.
    pub t_mean_k: Gf,
    /// The air column's mass, `p_s/g`, kg/m² (zero without air).
    pub column_kg_m2: Gf,
    /// The surface pressure, Pa.
    pub p_surf_pa: Gf,
    /// The air's heat capacity at constant pressure, J/(kg·K).
    pub cp_j_kg_k: Gf,
    /// The ratio of water's molar mass to the air's.
    pub eps: Gf,
    /// The moist diffusivity `D`, m²/s.
    pub diffusivity_m2_s: Gf,
    /// The year, seconds.
    pub year_s: Gf,
}

/// The surface each cell stands on for one year: its heat capacity, J/(m²·K), and its relative humidity's share.
#[derive(Clone, Debug)]
pub struct Surface {
    pub capacity: Vec<Gf>,
    pub rh: Vec<Gf>,
}

/// ★ THE BALANCE'S WORDS from the charter, by law: the air column `p_s/g`, the air's heat capacity `c_p = (7/2)·R/μ` (a
/// diatomic gas, as the lapse rate reads it), water's mass ratio `μ_water/μ`; a body with no air has no column, so its
/// cells carry no heat and no vapour between them.
#[must_use]
pub fn balance_words(
    body: &crate::body::BodyDefinition,
    words: &crate::solve::SolveWords,
) -> BalanceWords {
    use crate::climate::{GAS_CONSTANT_J_MOL_K, OLR_SENSITIVITY_W_M2_K};
    let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
    let p = Gf::from_i64(i64::from(words.p_surf_pa.unwrap_or(0)));
    let mu = Gf::from_i64(i64::from(words.mu_q8.unwrap_or(0))) * Gf::from_f64(1.0e-3 / 256.0);
    let (cp, eps) = if mu > Gf::ZERO {
        (
            Gf::from_f64(3.5) * Gf::from_f64(GAS_CONSTANT_J_MOL_K) / mu,
            Gf::from_f64(WATER_KG_MOL) / mu,
        )
    } else {
        (Gf::ZERO, Gf::ZERO)
    };
    BalanceWords {
        b_w_m2_k: Gf::from_f64(OLR_SENSITIVITY_W_M2_K),
        kept: Gf::ONE - Gf::from_i64(i64::from(words.bond_albedo_q12)) / Gf::from_i64(4_096),
        ice: words.water_km3 > 0,
        t_mean_k: Gf::from_i64(i64::from(words.t_surface_mk.unwrap_or(words.t_eq_mk)))
            / Gf::from_i64(1_000),
        column_kg_m2: p / g,
        p_surf_pa: p,
        cp_j_kg_k: cp,
        eps,
        diffusivity_m2_s: Gf::from_f64(DIFFUSIVITY_M2_S),
        year_s: Gf::from_i64(words.year_s as i64),
    }
}

/// ★ THE SEASONAL HEAT CAPACITY of a cell with sea share `sea`, J/(m²·K) (NSM83: land and sea differ only by their
/// capacity): the sea's 50 m mixed layer, and on land the air column over it plus the ground's annual skin (today's rock
/// law, `crate::climate::seasonal_capacity_j_m2_k`'s dry half).
#[must_use]
pub fn capacity_j_m2_k(words: &BalanceWords, sea: Gf, year_s: u64) -> Gf {
    let water = crate::climate::seasonal_capacity_j_m2_k(Gf::ONE, year_s);
    let rock = crate::climate::seasonal_capacity_j_m2_k(Gf::ZERO, year_s);
    sea * water + (Gf::ONE - sea) * (words.column_kg_m2 * words.cp_j_kg_k + rock)
}

/// The moist static energy `h = c_p·T + L·RH·q*(T)` and its slope `∂h/∂T`, J/kg and J/(kg·K) (no vapour where there is
/// no air).
#[must_use]
pub fn moist_energy(words: &BalanceWords, t_k: Gf, rh: Gf) -> (Gf, Gf) {
    if words.p_surf_pa <= Gf::ZERO {
        return (words.cp_j_kg_k * t_k, words.cp_j_kg_k);
    }
    let l = Gf::from_f64(LATENT_J_KG);
    let e = saturation_vapour_pa(t_k);
    let q = words.eps * e / words.p_surf_pa;
    // Tetens's slope: d ln e_s / dT = 17.27·237.3/(t + 237.3)², t in °C.
    let tc =
        t_k - Gf::from_f64(crate::climate::FREEZING_K) + Gf::from_f64(crate::climate::TETENS_C_C);
    let dlog = Gf::from_f64(crate::climate::TETENS_B * crate::climate::TETENS_C_C) / (tc * tc);
    let h = words.cp_j_kg_k * t_k + l * rh * q;
    let dh = words.cp_j_kg_k + l * rh * q * dlog;
    (h, dh)
}

/// The global annual mean of the sunlight over the grid, W/m², by each cell's area.
#[must_use]
pub fn mean_sun(grid: &ClimateGrid, sun: &SunTable) -> Gf {
    let (mut s, mut a) = (Gf::ZERO, Gf::ZERO);
    for r in 0..grid.rows {
        s += sun.harmonic(grid.sin_lat[r], 0).0 * grid.area[r];
        a += grid.area[r];
    }
    s / a
}

/// One year of the balance: the temperature at the end of each step.
#[derive(Clone, Debug)]
pub struct Year {
    /// `[step][cell]`, K.
    pub t: Vec<Vec<Gf>>,
    /// `[step][cell]`, the sunlight kept over the step, W/m².
    pub kept: Vec<Vec<Gf>>,
    /// The conjugate gradient's largest iteration count in the year, and whether every step met its stop.
    pub worst_iterations: usize,
    pub all_met: bool,
    /// The year's sunlight-weighted mean albedo the ice gave (the closure reads it).
    pub mean_albedo: Gf,
    /// ★ THE TWO-LAYER STEP'S RECORDS (ruling B167; empty in the one-layer balance), `[step][cell]`: the slab's temperature, K;
    /// the sea's evaporation per square metre of sea, kg/m²/s; the latent and the sensible heat the slab pays, the surface's
    /// net longwave and the air's absorbed sunlight, W/m².
    pub t_s: Vec<Vec<Gf>>,
    pub evap_sea: Vec<Vec<Gf>>,
    pub latent: Vec<Vec<Gf>>,
    pub sensible: Vec<Vec<Gf>>,
    pub lw_net: Vec<Vec<Gf>>,
    pub sw_air: Vec<Vec<Gf>>,
    /// The sea layers and the land's thermals at the year's end (the next year's and the next call's start), and each
    /// season's sea layers at its last step (the readings).
    pub carry: Vec<super::layer::SeaLayer>,
    pub land_gust: Vec<Gf>,
    pub season_layers: Vec<Vec<super::layer::SeaLayer>>,
    /// ★ THE WATER STEPPED (B168): each step's water (the column, the rain, the evaporation …), `[step]`.
    pub water: Vec<super::vapour::Water>,
    /// ★ THE WINDS STEPPED (B168): the cells' winds of the year's last step (the next year's first step reads them), and
    /// each step's wind speed per cell, m/s (empty unless the winds are stepped).
    pub wind_end: Option<super::wind::Winds>,
    pub speed: Vec<Vec<Gf>>,
    /// ★ STAGE B (B171; nought and empty without it): the most passes between the air and the water in one step, whether
    /// every step met [`QE_TOL`], the columns run dry over the year (cell-steps), and each step's share of the cells
    /// convecting.
    pub qe_worst: usize,
    pub qe_met: bool,
    pub qe_dry: usize,
    pub qe_share: Vec<Gf>,
    /// Each step's mean over the sea cells within 20° of the equator of the adiabat's air less the slab and less the air at
    /// the step's start, K (a bench reading).
    pub qe_gap: Vec<(Gf, Gf, usize)>,
    /// ★ THE FLAT TROPICAL AIR (B172; empty without it): the band's edge, the sine of its latitude, and each step's band
    /// temperature, K.
    pub band_sin: Gf,
    pub band_t: Vec<Gf>,
    /// ★ THE IN-STEP FIXED POINT (B245; empty without [`TwoLayer::step_fixed`]): each step's full solves and, per step, the
    /// winds' change after each solve (the largest change of a row's east or north wind between the winds the solve read
    /// and the winds its own state gives), m/s; whether every step met the stop.
    pub fixed_solves: Vec<usize>,
    pub fixed_trace: Vec<Vec<Gf>>,
    pub fixed_met: bool,
    /// Beside each change: the rows' root mean square change, m/s, and the sine of the latitude of the row that changed most.
    pub fixed_rms: Vec<Vec<Gf>>,
    pub fixed_at: Vec<Vec<Gf>>,
    /// The probe's Jacobian of the year (its step, and the map's row-major matrix `∂G_i/∂x_k` over the rows' east then north
    /// winds; empty without the probe).
    pub fixed_jacobian: Option<(usize, Vec<Gf>)>,
    /// The probe's base solved twice: the largest change of a row wind between the two (the map's determinism), m/s.
    pub fixed_repeat: Option<Gf>,
    /// The line probe's readings: each fraction, the step's largest row change there (m/s), the map's residual there and its
    /// error against the Jacobian's prediction (m/s).
    pub fixed_line: Vec<(Gf, Gf, Gf, Gf)>,
}

/// ★ THE IN-STEP FIXED POINT'S WORDS (ruling B245, W-B step 1; bench only): the step's cells' winds read from the step's OWN
/// state — the step solved again from its start with the winds its last solve gave until they agree within `tol_m_s`
/// (numerics: the fixed point is the law's own), within `bound` solves (a bound the bench reports, never a law); `accel`
/// combines the solves by Anderson's acceleration (Walker & Ni 2011; [`super::accel`]), else each solve reads the last's
/// winds as they came (Picard).
#[derive(Clone, Copy, Debug)]
pub struct StepFixed {
    pub accel: bool,
    pub tol_m_s: Gf,
    pub bound: usize,
    /// ★ A BENCH PROBE: at this step of every year the map's Jacobian by finite differences (each row wind moved by
    /// [`PROBE_STEP_M_S`], one full solve each), then Newton's steps on it frozen (the chord method) in place of Anderson's.
    pub probe: Option<usize>,
    /// ★ A BENCH PROBE: after the Jacobian, the map along the full Newton step from the base, at [`LINE_FRACTIONS`] of it,
    /// against the Jacobian's own prediction (in place of Newton's steps).
    pub line: bool,
}

/// The fractions of the Newton step the line probe reads.
pub const LINE_FRACTIONS: [f64; 7] = [0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0];

/// The probe's finite difference, m/s.
pub const PROBE_STEP_M_S: f64 = 0.1;

/// `a·x = b` for a dense `n × n` matrix (row-major), by elimination with partial pivoting; `None` where a pivot vanishes.
fn solve_dense(mut a: Vec<Gf>, mut b: Vec<Gf>, n: usize) -> Option<Vec<Gf>> {
    for col in 0..n {
        let p = (col..n).fold(col, |best, r| {
            if a[r * n + col].abs() > a[best * n + col].abs() {
                r
            } else {
                best
            }
        });
        if a[p * n + col] == Gf::ZERO {
            return None;
        }
        if p != col {
            for q in 0..n {
                a.swap(col * n + q, p * n + q);
            }
            b.swap(col, p);
        }
        for r in col + 1..n {
            let l = a[r * n + col] / a[col * n + col];
            if l == Gf::ZERO {
                continue;
            }
            for q in col..n {
                let v = a[col * n + q];
                a[r * n + q] -= l * v;
            }
            let v = b[col];
            b[r] -= l * v;
        }
    }
    let mut x = vec![Gf::ZERO; n];
    for r in (0..n).rev() {
        let mut v = b[r];
        for q in r + 1..n {
            v -= a[r * n + q] * x[q];
        }
        x[r] = v / a[r * n + r];
    }
    Some(x)
}

/// The rows' east and north winds of a step's cells' winds (the cells' law without departures: each row one wind), east
/// rows then north rows.
fn row_winds(grid: &ClimateGrid, w: &super::wind::Winds) -> Vec<Gf> {
    let cols = grid.cols;
    (0..grid.rows)
        .map(|r| w.east[r * cols])
        .chain((0..grid.rows).map(|r| w.north[r * cols]))
        .collect()
}

/// `base` with its rows' east and north winds set from `x` ([`row_winds`]'s order).
fn with_rows(grid: &ClimateGrid, base: &super::wind::Winds, x: &[Gf]) -> super::wind::Winds {
    let mut w = base.clone();
    for i in 0..grid.len() {
        let r = grid.row(i);
        w.east[i] = x[r];
        w.north[i] = x[grid.rows + r];
    }
    w
}

/// The frozen share of a surface at `t_k` (one below [`ICE_FROZEN_K`], nought above [`ICE_FREE_K`], linear between).
#[must_use]
pub fn frozen_share(t_k: Gf) -> Gf {
    let lo = Gf::from_f64(ICE_FROZEN_K);
    let hi = Gf::from_f64(ICE_FREE_K);
    if t_k <= lo {
        Gf::ONE
    } else if t_k >= hi {
        Gf::ZERO
    } else {
        (hi - t_k) / (hi - lo)
    }
}

/// ★ ONE YEAR from `start` (the temperature at the year's start, K) in `2^steps_shift` implicit steps, with the ice-free
/// albedo `alpha_free` (each cell's albedo by its frozen share at the step's start).
#[must_use]
pub fn balance_year(
    grid: &ClimateGrid,
    words: &BalanceWords,
    sun: &SunTable,
    steps_shift: u32,
    surface: &Surface,
    start: &[Gf],
    alpha_free: Gf,
) -> Year {
    let n = grid.len();
    let steps = 1usize << steps_shift;
    let dt = words.year_s / Gf::from_i64(steps as i64);
    let a_olr = mean_sun(grid, sun) * words.kept - words.b_w_m2_k * words.t_mean_k;
    let k0 = words.column_kg_m2 * words.diffusivity_m2_s;
    let mut t = start.to_vec();
    let mut out = Year {
        t: Vec::with_capacity(steps),
        kept: Vec::with_capacity(steps),
        worst_iterations: 0,
        all_met: true,
        mean_albedo: Gf::ZERO,
        t_s: Vec::new(),
        evap_sea: Vec::new(),
        latent: Vec::new(),
        sensible: Vec::new(),
        lw_net: Vec::new(),
        sw_air: Vec::new(),
        carry: Vec::new(),
        land_gust: Vec::new(),
        season_layers: Vec::new(),
        water: Vec::new(),
        wind_end: None,
        speed: Vec::new(),
        qe_worst: 0,
        qe_met: true,
        qe_dry: 0,
        qe_share: Vec::new(),
        qe_gap: Vec::new(),
        band_sin: Gf::ZERO,
        band_t: Vec::new(),
        fixed_solves: Vec::new(),
        fixed_trace: Vec::new(),
        fixed_met: true,
        fixed_rms: Vec::new(),
        fixed_at: Vec::new(),
        fixed_jacobian: None,
        fixed_repeat: None,
        fixed_line: Vec::new(),
    };
    let contrast = if words.ice {
        Gf::from_f64(ICE_CONTRAST)
    } else {
        Gf::ZERO
    };
    let (mut reflected, mut incoming) = (Gf::ZERO, Gf::ZERO);
    // The step's matrix: the diagonal and each edge's coupling (symmetric).
    let mut diag = vec![Gf::ZERO; n];
    let mut coupling = vec![[Gf::ZERO; 4]; n];
    let mut rhs = vec![Gf::ZERO; n];
    for step in 0..steps {
        let row_sun: Vec<Gf> = (0..grid.rows)
            .map(|r| sun.season_mean(grid.sin_lat[r], step, steps_shift))
            .collect();
        let kept: Vec<Gf> = (0..n)
            .map(|i| {
                let q = row_sun[grid.row(i)];
                let albedo = alpha_free + contrast * frozen_share(t[i]);
                let area = grid.area[grid.row(i)];
                reflected += q * albedo * area;
                incoming += q * area;
                q * (Gf::ONE - albedo)
            })
            .collect();
        let he: Vec<(Gf, Gf)> = (0..n)
            .map(|i| moist_energy(words, t[i], surface.rh[i]))
            .collect();
        for i in 0..n {
            let area = grid.area[grid.row(i)];
            let ca = surface.capacity[i] * area / dt;
            let mut d = ca + words.b_w_m2_k * area;
            let mut b = ca * t[i] + area * (kept[i] - a_olr);
            for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                let Some((m, c)) = edge else {
                    coupling[i][slot] = Gf::ZERO;
                    continue;
                };
                let dh = (he[i].1 + he[m].1) * Gf::HALF;
                let kk = k0 * c * dh;
                coupling[i][slot] = kk;
                d += kk;
                // The curvature the linear coupling misses over this edge, at the step's start.
                b += k0 * c * ((he[m].0 - he[i].0) - dh * (t[m] - t[i]));
            }
            diag[i] = d;
            rhs[i] = b;
        }
        let (iterations, met) = conjugate_gradient(grid, &diag, &coupling, &rhs, &mut t);
        out.worst_iterations = out.worst_iterations.max(iterations);
        out.all_met &= met;
        out.t.push(t.clone());
        out.kept.push(kept);
    }
    out.mean_albedo = if incoming > Gf::ZERO {
        reflected / incoming
    } else {
        Gf::ONE - words.kept
    };
    out
}

/// `y = M·x` for the step's matrix: the diagonal less each edge's coupling to its neighbour.
fn apply(grid: &ClimateGrid, diag: &[Gf], coupling: &[[Gf; 4]], x: &[Gf], y: &mut [Gf]) {
    for i in 0..x.len() {
        let mut s = diag[i] * x[i];
        for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
            if let Some((m, _)) = edge {
                s -= coupling[i][slot] * x[m];
            }
        }
        y[i] = s;
    }
}

/// ★ THE ROW-PRECONDITIONED CONJUGATE GRADIENT on the step's symmetric positive matrix, in the cells' own order, from
/// `x`'s start; its iterations and whether every residual met [`SOLVE_TOL_K`]. The preconditioner solves each latitude
/// row's own east–west coupling EXACTLY (its cyclic three-band block, symmetric and positive as the matrix is): the
/// stiffness of the thin polar rows lives along the rows, so the iterations no longer pay for it.
fn conjugate_gradient(
    grid: &ClimateGrid,
    diag: &[Gf],
    coupling: &[[Gf; 4]],
    rhs: &[Gf],
    x: &mut [Gf],
) -> (usize, bool) {
    let n = x.len();
    let cols = grid.cols;
    let tol = Gf::from_f64(SOLVE_TOL_K);
    let mut ax = vec![Gf::ZERO; n];
    apply(grid, diag, coupling, x, &mut ax);
    let mut r: Vec<Gf> = (0..n).map(|i| rhs[i] - ax[i]).collect();
    let met = |r: &[Gf]| (0..n).all(|i| (r[i] / diag[i]).abs() < tol);
    if met(&r) {
        return (0, true);
    }
    let (mut lo, mut di, mut up, mut rr, mut zz) = (
        vec![Gf::ZERO; cols],
        vec![Gf::ZERO; cols],
        vec![Gf::ZERO; cols],
        vec![Gf::ZERO; cols],
        vec![Gf::ZERO; cols],
    );
    let mut precondition = |r: &[Gf], z: &mut [Gf]| {
        for row in 0..grid.rows {
            for c in 0..cols {
                let i = row * cols + c;
                lo[c] = coupling[i][0];
                up[c] = coupling[i][1];
                di[c] = diag[i];
                rr[c] = r[i];
            }
            cyclic_three_band(&lo, &di, &up, &rr, &mut zz);
            z[row * cols..(row + 1) * cols].copy_from_slice(&zz);
        }
    };
    let mut z = vec![Gf::ZERO; n];
    precondition(&r, &mut z);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let mut ap = vec![Gf::ZERO; n];
    for it in 1..=SOLVE_BOUND {
        apply(grid, diag, coupling, &p, &mut ap);
        let alpha = rz / dot(&p, &ap);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        if met(&r) {
            return (it, true);
        }
        precondition(&r, &mut z);
        let rz_next = dot(&r, &z);
        let beta = rz_next / rz;
        rz = rz_next;
        for i in 0..n {
            p[i] = z[i] + beta * p[i];
        }
    }
    (SOLVE_BOUND, false)
}

/// ★ THE FLAT TROPICAL AIR'S STEP (ruling B172): the air of the band's cells one temperature `T_b`, the rest by the step's
/// matrix with the band's air given — the band's rows summed into one (the heat its cells exchange carried whole inside it),
/// whose residual is affine in `T_b` (the rest's solution is), so two solves from the band's start mean and a kelvin over it
/// give its root exactly and a third the field. Returns the band's temperature, the iterations of the three solves and
/// whether all met their stop.
fn band_solve(
    grid: &ClimateGrid,
    diag: &[Gf],
    coupling: &[[Gf; 4]],
    rhs: &[Gf],
    band: &[bool],
    x: &mut [Gf],
) -> (Gf, usize, bool) {
    let n = x.len();
    let (mut d2, mut c2) = (diag.to_vec(), coupling.to_vec());
    for i in 0..n {
        if band[i] {
            (d2[i], c2[i]) = (Gf::ONE, [Gf::ZERO; 4]);
            continue;
        }
        for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
            if let Some((m, _)) = edge
                && band[m]
            {
                c2[i][slot] = Gf::ZERO;
            }
        }
    }
    let (mut sum, mut count) = (Gf::ZERO, 0i64);
    for i in 0..n {
        if band[i] {
            sum += x[i];
            count += 1;
        }
    }
    let start = sum / Gf::from_i64(count.max(1));
    let (mut iterations, mut all_met) = (0, true);
    let mut solve_at = |level: Gf, x: &mut [Gf]| -> Gf {
        let mut r2 = rhs.to_vec();
        for i in 0..n {
            if band[i] {
                r2[i] = level;
                x[i] = level;
                continue;
            }
            for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                if let Some((m, _)) = edge
                    && band[m]
                {
                    r2[i] += coupling[i][slot] * level;
                }
            }
        }
        let (it, met) = conjugate_gradient(grid, &d2, &c2, &r2, x);
        iterations += it;
        all_met &= met;
        // The band's summed row's residual at this level.
        let mut f = Gf::ZERO;
        for i in 0..n {
            if !band[i] {
                continue;
            }
            let mut r = diag[i] * level - rhs[i];
            for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                if let Some((m, _)) = edge {
                    r -= coupling[i][slot] * x[m];
                }
            }
            f += r;
        }
        f
    };
    let f0 = solve_at(start, x);
    let f1 = solve_at(start + Gf::ONE, x);
    let level = start - f0 / (f1 - f0);
    let _ = solve_at(level, x);
    (level, iterations, all_met)
}

/// Stefan–Boltzmann's constant, W/(m²·K⁴).
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;

/// ★ THE TWO-LAYER STEP'S INPUTS (ruling B167; the two-layer design §11.1; bench only, behind the chain's switch): the steps
/// a season holds; per cell the slab's heat capacity (the sea's mixed layer, the land's rock skin — the air column now its
/// own), J/(m²·K), and its sea share; the air's heat capacity `c_p·p_s/g`, J/(m²·K); per season and cell (the last call's
/// column): the air's share of the kept sunlight, the air's longwave emissivity seen from the surface, the land's evaporation
/// per square metre of land, kg/(m²·s), and THE SEA LAYER'S SLOW INPUTS (its pressure, wind, column water and the column's
/// radiative cooling — the layer itself SOLVED IN EACH STEP from the step's own slab and air, one pass of its law from the
/// step before); the surface pressure, Pa; the body's air the layer reads; the sea layers and the land's thermals to start
/// from; the threads the layer's cells run on (each its own: the same bytes on any number).
#[derive(Clone, Debug, Default)]
pub struct TwoLayer {
    pub per_season: usize,
    pub slab: Vec<Gf>,
    pub sea: Vec<Gf>,
    pub air: Gf,
    pub sw_air: Vec<Vec<Gf>>,
    pub emissivity: Vec<Vec<Gf>>,
    pub e_land: Vec<Vec<Gf>>,
    pub sea_cells: Vec<Vec<super::layer::SeaCell>>,
    pub p_pa: Gf,
    pub layer_air: super::layer::BodyAir,
    pub carry: Vec<super::layer::SeaLayer>,
    pub land_gust: Vec<Gf>,
    pub threads: usize,
    /// ★ THE WATER STEPPED (ruling B168): each season's wind east and north, its cells' share of the transport and its
    /// rain-out rate per cell (the last call's); the cells' ground over the datum, m; the lapse, K/m; the body's mean kept
    /// sunlight, W/m²; the column's water at the year's start, kg/m².
    pub east: Vec<Vec<Gf>>,
    pub north: Vec<Vec<Gf>>,
    pub share: Vec<Vec<Gf>>,
    pub rain_rate: Vec<Vec<Gf>>,
    pub height: Vec<Gf>,
    pub lapse: Gf,
    pub kept_mean: Gf,
    pub w_start: Vec<Gf>,
    /// ★ THE RADIATION IN THE STEP (B168; the bench's switch): the convective cover, the air's emissivity, its share of the
    /// sunlight and the column's cooling read each step from the step's own air, water and rain (none lagged a call);
    /// `None` reads each season's from the last call.
    pub step_rad: Option<StepRadiation>,
    /// ★ THE WINDS STEPPED (B168; the bench's switch): each step reads the cells' winds of the step before (as it reads its
    /// rain), solved from that step's own air, sunlight and storage — the winds no longer a call behind the evaporation they
    /// drive; the heating's departures stay each season's of the last call. `None` reads each season's winds from the last
    /// call.
    pub step_winds: Option<StepWinds>,
    /// ★ THE HEAT AT THE RAIN (B169; the bench's switch): the air takes the latent heat when the vapour leaves the column (as
    /// rain or carried away) — `L·E` less the column's vapour storage `L·ΔW/Δt` over the step; the moist energy conserved, the
    /// moist transport kept. `false` takes `L·E` the step the water evaporates (stage A′).
    pub heat_at_rain: bool,
    /// ★ STAGE B (B171; the bench's switch, the two-layer design §5): CONVECTIVE QUASI-EQUILIBRIUM — where a sea cell's air
    /// is colder than the layer's moist adiabat allows ([`super::layer::SeaLayer::t_qe`]) the column convects and its air
    /// stands on it; the moist energy that holds it there is the column's water (the latent heat taken as the vapour leaves,
    /// as [`TwoLayer::heat_at_rain`]), its rain the water budget's residual; a column stops convecting where that rain would
    /// fall under the rain law's. `false`: every air by its budget.
    pub qe_air: bool,
    /// ★ THE FLAT TROPICAL AIR (B172; the bench's switch): the body's spin, rad/s — the air flat within the equatorial
    /// deformation radius (the winds' band, Gill 1980, at the year's start air on the equator), its one temperature a step by
    /// the band's whole energy budget (Lindzen & Farrell 1977's homogenised tropics; the weak temperature gradient, Sobel &
    /// Bretherton 2000), the heat carried inside the band whole; the sea layers' hold beneath it keeps each convecting layer
    /// on its adiabat (quasi-equilibrium). `None`: every air by its own budget.
    pub wtg_omega: Option<Gf>,
    /// ★ THE IN-STEP FIXED POINT (B245, W-B step 1; the bench's switch, with [`TwoLayer::step_winds`]): the step's winds from
    /// its own state ([`StepFixed`]); `None` reads the step before's (B168).
    pub step_fixed: Option<StepFixed>,
}

/// The parts of the winds in the step ([`TwoLayer::step_winds`]): the body's spin, rad/s; each season's land–sea departures
/// east and north per cell (the last call's), m/s; the cells' winds of the step before the year's first (the last year's or
/// the last call's last; `None` reads the first step's from the last call).
#[derive(Clone, Debug, Default)]
pub struct StepWinds {
    pub omega: Gf,
    pub dep_east: Vec<Vec<Gf>>,
    pub dep_north: Vec<Vec<Gf>>,
    pub start: Option<super::wind::Winds>,
    pub exact_crossing: bool,
    pub both_branches: bool,
    pub eddy_law: bool,
    pub eddy_belts: bool,
    pub eddy_robust: bool,
    pub eddy_momentum: bool,
    pub lower_mixed: bool,
}

/// The fixed parts of the radiation in the step ([`TwoLayer::step_rad`]): the charter's infrared optical depth, each season's
/// sunlit cosine and daily-mean sunlight at the top per row, and the outgoing longwave's line `A + B·T`.
#[derive(Clone, Debug, Default)]
pub struct StepRadiation {
    pub tau_ir: Gf,
    pub mu: Vec<Vec<Gf>>,
    pub toa: Vec<Vec<Gf>>,
    pub a_olr: Gf,
    pub b_w: Gf,
}

/// A column's state in stage B's step ([`TwoLayer::qe_air`]): its air by its budget, held on the layer's moist adiabat, or
/// run dry (its water nought, its air by its budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Column {
    Free,
    Convects,
    Dry,
}

/// ★ ONE YEAR OF THE TWO-LAYER BALANCE (ruling B167; the two-layer design §11.1, stage A′): the air `T_a` (the surface air's
/// temperature, the outgoing longwave's `A + B·T_a`, the moist transport's) and the slab `T_s`, each by its own budget —
///
///     C_s·dT_s/dt = S_s − LW_net,s − L·E − H                        (the slab pays)
///     C_a·dT_a/dt = S_a + LW_net,s + L·E + H − (A + B·T_a) + ∇·((p_s/g)·D·∇h(T_a))
///
/// — the rain's heat in no energy budget (the column's moist energy holds `L·E + H` only); the fluxes linearised at the step's
/// start (`σT⁴`, the sea's saturation by Tetens's slope); THE SLAB ELIMINATED EXACTLY PER CELL (it has no lateral coupling: the
/// Schur complement), so the air's step is today's symmetric positive operator with its diagonal and its right side grown —
/// today's solver, its order, the same bytes. The surface's ice (the albedo) reads the slab.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the balance's grid, words, sun, steps, surface, its second layer and the two starts with the albedo"
)]
pub fn balance_year_two(
    grid: &ClimateGrid,
    words: &BalanceWords,
    sun: &SunTable,
    steps_shift: u32,
    surface: &Surface,
    two: &TwoLayer,
    start: (&[Gf], &[Gf]),
    alpha_free: Gf,
) -> Year {
    let n = grid.len();
    let steps = 1usize << steps_shift;
    let dt = words.year_s / Gf::from_i64(steps as i64);
    let a_olr = mean_sun(grid, sun) * words.kept - words.b_w_m2_k * words.t_mean_k;
    let k0 = words.column_kg_m2 * words.diffusivity_m2_s;
    let l = Gf::from_f64(LATENT_J_KG);
    let c_p = words.cp_j_kg_k;
    let sigma = Gf::from_f64(STEFAN_BOLTZMANN);
    let (mut t, mut ts) = (start.0.to_vec(), start.1.to_vec());
    let mut carry = if two.carry.len() == n {
        two.carry.clone()
    } else {
        vec![super::layer::SeaLayer::default(); n]
    };
    let mut land_gust = if two.land_gust.len() == n {
        two.land_gust.clone()
    } else {
        vec![Gf::ZERO; n]
    };
    let mut out = Year {
        t: Vec::with_capacity(steps),
        kept: Vec::with_capacity(steps),
        worst_iterations: 0,
        all_met: true,
        mean_albedo: Gf::ZERO,
        t_s: Vec::with_capacity(steps),
        evap_sea: Vec::with_capacity(steps),
        latent: Vec::with_capacity(steps),
        sensible: Vec::with_capacity(steps),
        lw_net: Vec::with_capacity(steps),
        sw_air: Vec::with_capacity(steps),
        carry: Vec::new(),
        land_gust: Vec::new(),
        season_layers: Vec::new(),
        water: Vec::with_capacity(steps),
        wind_end: None,
        speed: Vec::new(),
        qe_worst: 0,
        qe_met: true,
        qe_dry: 0,
        qe_share: Vec::new(),
        qe_gap: Vec::new(),
        band_sin: Gf::ZERO,
        band_t: Vec::new(),
        fixed_solves: Vec::new(),
        fixed_trace: Vec::new(),
        fixed_met: true,
        fixed_rms: Vec::new(),
        fixed_at: Vec::new(),
        fixed_jacobian: None,
        fixed_repeat: None,
        fixed_line: Vec::new(),
    };
    let mut w = if two.w_start.len() == n {
        two.w_start.clone()
    } else {
        vec![Gf::ZERO; n]
    };
    // The rain of the step before (the radiation in the step's cover): the year's first step reads the last call's season.
    let mut rain_prev: Vec<Gf> = (0..n)
        .map(|i| two.sea_cells.first().map_or(Gf::ZERO, |c| c[i].rain))
        .collect();
    // The cells' winds of the step before (the winds in the step).
    let mut wind_prev: Option<super::wind::Winds> =
        two.step_winds.as_ref().and_then(|sw| sw.start.clone());
    let contrast = if words.ice {
        Gf::from_f64(ICE_CONTRAST)
    } else {
        Gf::ZERO
    };
    let (mut reflected, mut incoming) = (Gf::ZERO, Gf::ZERO);
    let mut diag = vec![Gf::ZERO; n];
    let mut coupling = vec![[Gf::ZERO; 4]; n];
    let mut rhs = vec![Gf::ZERO; n];
    // Each cell's slab as `T_s = (R_s + c_sa·T_a)/d_s` this step, and its linearised fluxes' pieces.
    let mut slab_r = vec![Gf::ZERO; n];
    let mut slab_c = vec![Gf::ZERO; n];
    let mut slab_d = vec![Gf::ZERO; n];
    let per = two.per_season.max(1);
    let seasons = two.sw_air.len().max(1);
    // ★ THE FLAT TROPICAL AIR: the band's cells, its edge from the year's start air on the equator's two rows.
    let band: Vec<bool> = match two.wtg_omega {
        Some(omega) => {
            let (lo, hi) = ((grid.rows - 1) / 2, grid.rows / 2);
            let mut t_eq = Gf::ZERO;
            for c in 0..grid.cols {
                t_eq += t[lo * grid.cols + c] + t[hi * grid.cols + c];
            }
            t_eq = t_eq / Gf::from_i64(2 * grid.cols as i64);
            out.band_sin = super::wind::tropics_band_sin(words, omega, grid.radius_m, t_eq);
            (0..n)
                .map(|i| grid.sin_lat[grid.row(i)].abs() <= out.band_sin)
                .collect()
        }
        None => Vec::new(),
    };
    for step in 0..steps {
        let m = (step / per).min(seasons - 1);
        // ★ B245 (the in-step fixed point): the step's start, kept so the step can be solved again from it.
        let fixed = two.step_fixed.filter(|_| two.step_winds.is_some());
        let saved = fixed.map(|_| {
            (
                t.clone(),
                ts.clone(),
                w.clone(),
                carry.clone(),
                land_gust.clone(),
                rain_prev.clone(),
                (reflected, incoming),
                out.band_t.len(),
            )
        });
        let mut wind_in = wind_prev.clone();
        let mut fixed_accel = super::accel::Anderson::new();
        let mut trace: Vec<Gf> = Vec::new();
        let (mut trace_rms, mut trace_at): (Vec<Gf>, Vec<Gf>) = (Vec::new(), Vec::new());
        // ★ The probe (at its step): the base winds and their map, the Jacobian's columns, then Newton's frozen matrix `J − I`.
        let probing = fixed.is_some_and(|f| f.probe == Some(step));
        let (mut x0, mut g0, mut columns): (Vec<Gf>, Vec<Gf>, Vec<Vec<Gf>>) =
            (Vec::new(), Vec::new(), Vec::new());
        let mut newton: Option<Vec<Gf>> = None;
        let mut repeat: Option<Gf> = None;
        // The line probe: the Newton step from the base, its image under the Jacobian, the fractions read so far.
        let (mut line_d, mut line_jd, mut line_k): (Vec<Gf>, Vec<Gf>, usize) =
            (Vec::new(), Vec::new(), 0);
        let (stepped, kept, sw_air, evap_sea, latent, sensible, lw_net, water) = loop {
            let row_sun: Vec<Gf> = (0..grid.rows)
                .map(|r| sun.season_mean(grid.sin_lat[r], step, steps_shift))
                .collect();
            let kept: Vec<Gf> = (0..n)
                .map(|i| {
                    let q = row_sun[grid.row(i)];
                    let albedo = alpha_free + contrast * frozen_share(ts[i]);
                    let area = grid.area[grid.row(i)];
                    reflected += q * albedo * area;
                    incoming += q * area;
                    q * (Gf::ONE - albedo)
                })
                .collect();
            let he: Vec<(Gf, Gf)> = (0..n)
                .map(|i| moist_energy(words, t[i], surface.rh[i]))
                .collect();
            let mut sw_air = vec![Gf::ZERO; n];
            // ★ THE RADIATION IN THE STEP (the bench's switch): each cell's emissivity, sunlight share and cooling from the
            // step's own air, the water and the rain of the step before.
            let rad: Option<Vec<(Gf, Gf, Gf)>> = two.step_rad.as_ref().map(|sr| {
                crate::par::map(n, two.threads.max(1), |i| {
                    let r = grid.row(i);
                    let cover = super::cover::convective_cover(rain_prev[i]);
                    let mu = sr.mu[m][r];
                    let cool = super::layer::column_cooling(
                        &two.layer_air,
                        &super::layer::ColumnCell {
                            t_k: t[i],
                            p_pa: two.p_pa,
                            w_kg_m2: w[i],
                            cover,
                            toa_w_m2: sr.toa[m][r],
                            mu,
                            olr_w_m2: sr.a_olr + sr.b_w * t[i],
                            tau_ir: sr.tau_ir,
                        },
                    );
                    (
                        super::layer::air_emissivity(sr.tau_ir, w[i], cover),
                        super::layer::sunlight_share(w[i], mu),
                        cool.k_s,
                    )
                })
            });
            // ★ THE WINDS IN THE STEP (the bench's switch): the cells' winds of the step before plus the season's departures, their
            // speed, and the cells' share of the transport by row.
            #[allow(clippy::type_complexity)]
            let stepped: Option<(Vec<Gf>, Vec<Gf>, Vec<Gf>, Vec<Gf>)> =
                match (&two.step_winds, &wind_in) {
                    (Some(sw), Some(cw)) => {
                        let east: Vec<Gf> =
                            (0..n).map(|i| cw.east[i] + sw.dep_east[m][i]).collect();
                        let north: Vec<Gf> =
                            (0..n).map(|i| cw.north[i] + sw.dep_north[m][i]).collect();
                        let share = (0..n).map(|i| cw.cell_share[grid.row(i)]).collect();
                        let speed = (0..n)
                            .map(|i| (east[i] * east[i] + north[i] * north[i]).sqrt())
                            .collect();
                        Some((east, north, share, speed))
                    }
                    _ => None,
                };
            let speed_of = |i: usize| {
                stepped
                    .as_ref()
                    .map_or(two.sea_cells[m][i].wind_m_s, |s| s.3[i])
            };
            let eps_of = |i: usize| rad.as_ref().map_or(two.emissivity[m][i], |r| r[i].0);
            let sw_of = |i: usize| rad.as_ref().map_or(two.sw_air[m][i], |r| r[i].1);
            let cool_of = |i: usize| {
                rad.as_ref()
                    .map_or(two.sea_cells[m][i].cooling_k_s, |r| r[i].2)
            };
            // ★ THE SEA LAYERS IN THE STEP: one pass of the layer's law per sea cell from the step before, on the step's own slab
            // and air (no layer lagged across calls — the settle gate's cause); the land's conductance by its own thermals.
            carry = crate::par::map(n, two.threads.max(1), |i| {
                if two.sea[i] <= Gf::ZERO {
                    return super::layer::SeaLayer::default();
                }
                let mut cell = two.sea_cells[m][i];
                cell.t_a = ts[i];
                cell.t_air = t[i];
                cell.qe_air = two.qe_air;
                cell.wind_m_s = speed_of(i);
                if rad.is_some() {
                    cell.w_kg_m2 = w[i];
                    cell.cooling_k_s = cool_of(i);
                    cell.rain = rain_prev[i];
                }
                super::layer::sea_pass(&two.layer_air, &cell, &carry[i], carry[i].q_m)
            });
            let rcu_sea_now: Vec<Gf> = carry.iter().map(|l| l.rho * l.cu).collect();
            let rcu_land_now: Vec<Gf> = (0..n)
                .map(|i| {
                    let rho = if t[i] > Gf::ZERO {
                        two.p_pa / (two.layer_air.r_d * t[i])
                    } else {
                        Gf::ZERO
                    };
                    let wind = speed_of(i);
                    let gust = Gf::from_f64(super::layer::GUSTINESS) * land_gust[i];
                    rho * super::layer::land_conductance((wind * wind + gust * gust).sqrt())
                })
                .collect();
            // ★ THE WATER STEPPED (B168): the sea's evaporation by the layers' column law `A − B·W` (a convecting cell's held
            // by quasi-equilibrium, its evaporation the water's own no more), one implicit step of the vapour from the last
            // step's column — the evaporation and the water solved together in the step.
            let law: Vec<(Gf, Gf)> = carry
                .iter()
                .map(|lay| {
                    if lay.q_d > Gf::ZERO {
                        (lay.rho * lay.cu * (lay.q_sea_sat - lay.q_d), Gf::ZERO)
                    } else {
                        lay.sea_law()
                    }
                })
                .collect();
            let zero = vec![Gf::ZERO; n];
            let w0 = w.clone();
            let t_start = t.clone();
            let ts_before = ts.clone();
            let vapour = |held: Option<&[Option<Gf>]>, from: Option<&[Gf]>| {
                super::vapour::season_water(
                    grid,
                    words,
                    super::vapour::Forcing {
                        east: stepped.as_ref().map_or(&two.east[m], |s| &s.0),
                        north: stepped.as_ref().map_or(&two.north[m], |s| &s.1),
                        t: &t_start,
                        kept: &kept,
                        g_store: &zero,
                        sea: &two.sea,
                        height_m: &two.height,
                        land_evap: &two.e_land[m],
                        cell_share: stepped.as_ref().map_or(&two.share[m], |s| &s.2),
                        kept_mean: two.kept_mean,
                        rain_law: super::vapour::RainLaw::Residence,
                        eddy_everywhere: true,
                        rain_rate: &two.rain_rate[m],
                        lapse_k_m: two.lapse,
                        sea_law: Some(&law),
                        step: Some((dt, &w0)),
                        held,
                        from,
                    },
                )
            };
            let mut water = vapour(None, None);
            // ★ STAGE B (the bench's switch): each sea cell's air on the layer's moist adiabat (nought: no layer, the air free);
            // a cell convects from the step's start where its air is colder.
            let qe: Vec<Gf> = (0..n)
                .map(|i| {
                    if two.qe_air & (two.sea[i] > Gf::ZERO) {
                        carry[i].t_qe
                    } else {
                        Gf::ZERO
                    }
                })
                .collect();
            if two.qe_air {
                let (mut gs, mut ga, mut k) = (Gf::ZERO, Gf::ZERO, 0i64);
                for i in 0..n {
                    if (qe[i] > Gf::ZERO) & (grid.sin_lat[grid.row(i)].abs() < Gf::from_f64(0.342))
                    {
                        gs += qe[i] - ts[i];
                        ga += qe[i] - t_start[i];
                        k += 1;
                    }
                }
                let k = Gf::from_i64(k.max(1));
                out.qe_gap.push((gs / k, ga / k, 0));
            }
            let mut column = vec![Column::Free; n];
            for i in 0..n {
                if (qe[i] > Gf::ZERO) & (t_start[i] <= qe[i]) {
                    column[i] = Column::Convects;
                }
            }
            let mut held: Vec<Option<Gf>> = vec![None; n];
            let mut heat = vec![Gf::ZERO; n];
            let mut e_step: Vec<Gf>;
            let mut passes = 0usize;
            let tol = Gf::from_f64(QE_TOL);
            loop {
                let w_now = &water.column;
                e_step = (0..n).map(|i| law[i].0 - law[i].1 * w_now[i]).collect();
                for i in 0..n {
                    let area = grid.area[grid.row(i)];
                    let (s0, a0) = (ts[i], t_start[i]);
                    let sea = two.sea[i];
                    let eps = eps_of(i);
                    let s_a = sw_of(i) * kept[i];
                    sw_air[i] = s_a;
                    let s_s = kept[i] - s_a;
                    let cs = two.slab[i] / dt;
                    let ca = two.air / dt;
                    let s3 = sigma * s0 * s0 * s0;
                    let a3 = eps * sigma * a0 * a0 * a0;
                    // The sea's saturation and its slope at the slab's start (Tetens, as the moist energy reads it).
                    let (_, dq) = saturation_and_slope(words, s0, two.p_pa);
                    let rcu_sea = rcu_sea_now[i] * sea;
                    let rcu = rcu_sea + rcu_land_now[i] * (Gf::ONE - sea);
                    let e_land = two.e_land[m][i] * (Gf::ONE - sea);
                    let d_s = cs + Gf::from_i64(4) * s3 + l * rcu_sea * dq + c_p * rcu;
                    let c_sa = Gf::from_i64(4) * a3 + c_p * rcu;
                    let r_s = cs * s0 + s_s - (s3 * s0 - Gf::from_i64(4) * s3 * s0)
                        + (a3 * a0 - Gf::from_i64(4) * a3 * a0)
                        - l * sea * (e_step[i] - rcu_sea_now[i] * dq * s0)
                        - l * e_land;
                    slab_r[i] = r_s;
                    slab_c[i] = c_sa;
                    slab_d[i] = d_s;
                    let mut d = area * (ca + words.b_w_m2_k + cs * c_sa / d_s);
                    let mut b = area * (ca * a0 + s_a - a_olr + s_s + cs * s0 - cs * r_s / d_s);
                    if two.heat_at_rain | two.qe_air {
                        heat[i] = area * l * (w_now[i] - w0[i]) / dt;
                        b -= heat[i];
                    }
                    for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                        let Some((m2, c)) = edge else {
                            coupling[i][slot] = Gf::ZERO;
                            continue;
                        };
                        let dh = (he[i].1 + he[m2].1) * Gf::HALF;
                        let kk = k0 * c * dh;
                        coupling[i][slot] = kk;
                        d += kk;
                        b += k0 * c * ((he[m2].0 - he[i].0) - dh * (t_start[m2] - t_start[i]));
                    }
                    diag[i] = d;
                    rhs[i] = b;
                }
                if !two.qe_air {
                    let (iterations, met) = if band.iter().any(|b| *b) {
                        let (level, iterations, met) =
                            band_solve(grid, &diag, &coupling, &rhs, &band, &mut t);
                        out.band_t.push(level);
                        (iterations, met)
                    } else {
                        conjugate_gradient(grid, &diag, &coupling, &rhs, &mut t)
                    };
                    out.worst_iterations = out.worst_iterations.max(iterations);
                    out.all_met &= met;
                    break;
                }
                passes += 1;
                // The air with the convecting columns' air given: their rows the adiabat's temperature, their neighbours' couplings
                // to them moved to the right side (the matrix stays symmetric and positive).
                let (mut d2, mut c2, mut r2) = (diag.clone(), coupling.clone(), rhs.clone());
                for i in 0..n {
                    if column[i] == Column::Convects {
                        (d2[i], r2[i], c2[i]) = (Gf::ONE, qe[i], [Gf::ZERO; 4]);
                        t[i] = qe[i];
                        continue;
                    }
                    for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                        if let Some((m2, _)) = edge
                            && column[m2] == Column::Convects
                        {
                            r2[i] += coupling[i][slot] * qe[m2];
                            c2[i][slot] = Gf::ZERO;
                        }
                    }
                }
                let t_pass = t.clone();
                let (iterations, met) = conjugate_gradient(grid, &d2, &c2, &r2, &mut t);
                out.worst_iterations = out.worst_iterations.max(iterations);
                out.all_met &= met;
                // Each convecting column's water: the moist energy its free row lacks at the adiabat, taken from (or left in)
                // its vapour; a column the energy would empty runs dry (its water nought, its air free); a free air colder than
                // its adiabat starts convecting.
                let mut changed = false;
                let mut moved = Gf::ZERO;
                for i in 0..n {
                    match column[i] {
                        Column::Convects => {
                            let area = grid.area[grid.row(i)];
                            let mut lack = diag[i] * qe[i] - (rhs[i] + heat[i]);
                            for (slot, edge) in grid.neighbours(i).into_iter().enumerate() {
                                if let Some((m2, _)) = edge {
                                    lack -= coupling[i][slot] * t[m2];
                                }
                            }
                            let w_held = w0[i] - dt * lack / (area * l);
                            if w_held < Gf::ZERO {
                                column[i] = Column::Dry;
                                held[i] = Some(Gf::ZERO);
                                changed = true;
                            } else {
                                moved = moved.greater((w_held - held[i].unwrap_or(w_now[i])).abs());
                                held[i] = Some(w_held);
                            }
                        }
                        Column::Free => {
                            if (qe[i] > Gf::ZERO) & (t[i] < qe[i]) {
                                column[i] = Column::Convects;
                                changed = true;
                            }
                        }
                        Column::Dry => {}
                    }
                    moved = moved.greater((t[i] - t_pass[i]).abs());
                }
                water = vapour(Some(held.as_slice()), Some(water.column.as_slice()));
                // A convecting column whose rain falls under the rain law's needs no convection: its air free again.
                for i in 0..n {
                    if (column[i] == Column::Convects)
                        & (water.rain[i] < water.column[i] * two.rain_rate[m][i])
                    {
                        column[i] = Column::Free;
                        held[i] = None;
                        changed = true;
                    }
                }
                if (!changed & (moved < tol)) | (passes >= QE_BOUND) {
                    out.qe_met &= !changed & (moved < tol);
                    break;
                }
            }
            if two.qe_air {
                if let Some(g) = out.qe_gap.last_mut() {
                    g.2 = passes;
                }
                out.qe_worst = out.qe_worst.max(passes);
                out.qe_dry += column.iter().filter(|c| **c == Column::Dry).count();
                let convecting = column.iter().filter(|c| **c == Column::Convects).count();
                out.qe_share
                    .push(Gf::from_i64(convecting as i64) / Gf::from_i64(n as i64));
            }
            w.clone_from(&water.column);
            rain_prev.clone_from(&water.rain);
            // The slab from the air, and the fluxes it paid (linearised at the step's start, as the step solved them).
            let (mut evap_sea, mut latent, mut sensible, mut lw_net) = (
                vec![Gf::ZERO; n],
                vec![Gf::ZERO; n],
                vec![Gf::ZERO; n],
                vec![Gf::ZERO; n],
            );
            for i in 0..n {
                let (s0, a0) = (ts[i], t_start[i]);
                let new_s = (slab_r[i] + slab_c[i] * t[i]) / slab_d[i];
                let sea = two.sea[i];
                let eps = eps_of(i);
                let (_, dq) = saturation_and_slope(words, s0, two.p_pa);
                let e_sea = e_step[i] + rcu_sea_now[i] * dq * (new_s - s0);
                evap_sea[i] = e_sea;
                latent[i] = l * (e_sea * sea + two.e_land[m][i] * (Gf::ONE - sea));
                let rcu = rcu_sea_now[i] * sea + rcu_land_now[i] * (Gf::ONE - sea);
                sensible[i] = c_p * rcu * (new_s - t[i]);
                // The land's thermals for the next step: its sensible heat over the layer its energy holds against the cooling.
                let rho = if t[i] > Gf::ZERO {
                    two.p_pa / (two.layer_air.r_d * t[i])
                } else {
                    Gf::ZERO
                };
                let cooling = cool_of(i);
                let h_kin = if rho > Gf::ZERO {
                    (rcu_land_now[i] / rho * (new_s - t[i])).greater(Gf::ZERO)
                } else {
                    Gf::ZERO
                };
                land_gust[i] = if (h_kin > Gf::ZERO) & (cooling > Gf::ZERO) {
                    (two.layer_air.g / t[i] * h_kin * (h_kin / cooling))
                        .powf(Gf::ONE / Gf::from_i64(3))
                } else {
                    Gf::ZERO
                };
                let s3 = sigma * s0 * s0 * s0;
                let a3 = eps * sigma * a0 * a0 * a0;
                let up = s3 * s0 + Gf::from_i64(4) * s3 * (new_s - s0);
                let down = a3 * a0 + Gf::from_i64(4) * a3 * (t[i] - a0);
                lw_net[i] = up - down;
                ts[i] = new_s;
            }
            // The step's own cells' winds (the next step reads them): its air, its sunlight and the column's storage over it.
            let mut wind_out = None;
            if let Some(sw) = &two.step_winds {
                let g: Vec<Gf> = (0..n)
                    .map(|i| {
                        two.slab[i] * (ts[i] - ts_before[i]) / dt
                            + two.air * (t[i] - t_start[i]) / dt
                    })
                    .collect();
                wind_out = Some(super::wind::winds(
                    grid,
                    words,
                    sw.omega,
                    super::wind::StepFields {
                        t: &t,
                        kept: &kept,
                        g_store: &g,
                        rh: &surface.rh,
                        a_olr,
                        departures: false,
                        exact_crossing: sw.exact_crossing,
                        both_branches: sw.both_branches,
                        eddy_law: sw.eddy_law,
                        eddy_belts: sw.eddy_belts,
                        eddy_robust: sw.eddy_robust,
                        eddy_momentum: sw.eddy_momentum,
                        lower_mixed: sw.lower_mixed,
                    },
                ));
            }
            // ★ B245: the winds this solve read against the winds its own state gives; within the stop the step stands, else it is
            // solved again from its start with the next winds (the last's, or Anderson's combination of the solves).
            match (fixed, saved.as_ref(), wind_in.as_ref(), wind_out.as_ref()) {
                (Some(fx), Some(sv), Some(win), Some(wout)) => {
                    let (x_in, x_out) = (row_winds(grid, win), row_winds(grid, wout));
                    let dim = x_in.len();
                    let h = Gf::from_f64(PROBE_STEP_M_S);
                    // The base solved twice first (the map's own determinism, a reading), then the columns.
                    let repeating = probing & newton.is_none() & !x0.is_empty() & repeat.is_none();
                    if repeating {
                        repeat = Some(
                            x_out
                                .iter()
                                .zip(&g0)
                                .fold(Gf::ZERO, |a, (p, q)| a.greater((*p - *q).abs())),
                        );
                        out.fixed_repeat = repeat;
                    }
                    let in_jacobian = probing & newton.is_none() & !x0.is_empty() & !repeating;
                    if in_jacobian {
                        columns.push((0..dim).map(|i| (x_out[i] - g0[i]) / h).collect());
                    }
                    if probing & x0.is_empty() {
                        x0.clone_from(&x_in);
                        g0.clone_from(&x_out);
                    }
                    let (mut change, mut at, mut sq) = (Gf::ZERO, 0usize, Gf::ZERO);
                    for (k, (p, q)) in x_in.iter().zip(&x_out).enumerate() {
                        let d = (*q - *p).abs();
                        sq += d * d;
                        if d > change {
                            (change, at) = (d, k % grid.rows);
                        }
                    }
                    if !in_jacobian {
                        trace.push(change);
                        // The readings beside it: the rows' root mean square change and the sine of the row that changed most.
                        trace_rms.push((sq / Gf::from_i64(x_in.len() as i64)).sqrt());
                        trace_at.push(grid.sin_lat[at]);
                    }
                    let probe_busy = probing & newton.is_none();
                    if !probe_busy & ((change < fx.tol_m_s) | (trace.len() >= fx.bound)) {
                        out.fixed_met &= change < fx.tol_m_s;
                        wind_prev = wind_out;
                        break (
                            stepped, kept, sw_air, evap_sea, latent, sensible, lw_net, water,
                        );
                    }
                    t.clone_from(&sv.0);
                    ts.clone_from(&sv.1);
                    w.clone_from(&sv.2);
                    carry.clone_from(&sv.3);
                    land_gust.clone_from(&sv.4);
                    rain_prev.clone_from(&sv.5);
                    (reflected, incoming) = sv.6;
                    out.band_t.truncate(sv.7);
                    let mut x = x_in;
                    if probing & newton.is_none() & repeat.is_none() {
                        x.clone_from(&x0);
                    } else if probing & newton.is_none() & (columns.len() < dim) {
                        // The next column: the base winds with one row's wind moved.
                        x.clone_from(&x0);
                        x[columns.len()] += h;
                    } else if probing {
                        if newton.is_none() {
                            // `J − I`, row-major, frozen; Newton's steps from the base.
                            let mut a = vec![Gf::ZERO; dim * dim];
                            for (k, col) in columns.iter().enumerate() {
                                for i in 0..dim {
                                    a[i * dim + k] = col[i];
                                }
                            }
                            out.fixed_jacobian = Some((step, a.clone()));
                            for i in 0..dim {
                                a[i * dim + i] -= Gf::ONE;
                            }
                            newton = Some(a);
                            x.clone_from(&x0);
                        }
                        if fx.line {
                            if line_d.is_empty() {
                                let rhs: Vec<Gf> = (0..dim).map(|i| x0[i] - g0[i]).collect();
                                line_d = newton
                                    .as_ref()
                                    .and_then(|a| solve_dense(a.clone(), rhs, dim))
                                    .unwrap_or_else(|| vec![Gf::ZERO; dim]);
                                line_jd = (0..dim)
                                    .map(|i| {
                                        (0..dim)
                                            .fold(Gf::ZERO, |a, k| a + columns[k][i] * line_d[k])
                                    })
                                    .collect();
                            } else {
                                // The fraction just read: the map against its linear prediction.
                                let f = Gf::from_f64(LINE_FRACTIONS[line_k - 1]);
                                let err = (0..dim).fold(Gf::ZERO, |a, i| {
                                    a.greater((x_out[i] - (g0[i] + f * line_jd[i])).abs())
                                });
                                let step_len =
                                    line_d.iter().fold(Gf::ZERO, |a, v| a.greater(v.abs())) * f;
                                out.fixed_line.push((f, step_len, change, err));
                            }
                            if line_k < LINE_FRACTIONS.len() {
                                let f = Gf::from_f64(LINE_FRACTIONS[line_k]);
                                for i in 0..dim {
                                    x[i] = x0[i] + f * line_d[i];
                                }
                                line_k += 1;
                            } else {
                                x.clone_from(&x_out);
                            }
                            wind_in = Some(with_rows(grid, wout, &x));
                            continue;
                        }
                        let (g_now, x_now) = if columns.len() == dim && trace.len() == 1 {
                            (g0.clone(), x0.clone())
                        } else {
                            (x_out.clone(), x.clone())
                        };
                        let rhs: Vec<Gf> = (0..dim).map(|i| x_now[i] - g_now[i]).collect();
                        if let Some(d) = newton
                            .as_ref()
                            .and_then(|a| solve_dense(a.clone(), rhs, dim))
                        {
                            for i in 0..dim {
                                x[i] = x_now[i] + d[i];
                            }
                        } else {
                            x.clone_from(&x_out);
                        }
                    } else if fx.accel {
                        let wide = Gf::from_i64(1_000);
                        fixed_accel.step(&mut x, &x_out, change, (-wide, wide));
                    } else {
                        x.clone_from(&x_out);
                    }
                    wind_in = Some(with_rows(grid, wout, &x));
                }
                _ => {
                    if wind_out.is_some() {
                        wind_prev = wind_out;
                    }
                    break (
                        stepped, kept, sw_air, evap_sea, latent, sensible, lw_net, water,
                    );
                }
            }
        };
        if fixed.is_some() {
            out.fixed_solves.push(trace.len());
            out.fixed_trace.push(trace);
            out.fixed_rms.push(trace_rms);
            out.fixed_at.push(trace_at);
        }
        if let Some(s) = &stepped {
            out.speed.push(s.3.clone());
        }
        out.t.push(t.clone());
        out.kept.push(kept);
        out.t_s.push(ts.clone());
        out.evap_sea.push(evap_sea);
        out.latent.push(latent);
        out.sensible.push(sensible);
        out.lw_net.push(lw_net);
        out.sw_air.push(sw_air);
        if (step + 1) % per == 0 {
            out.season_layers.push(carry.clone());
        }
        out.water.push(water);
    }
    out.carry = carry;
    out.land_gust = land_gust;
    out.wind_end = wind_prev;
    out.mean_albedo = if incoming > Gf::ZERO {
        reflected / incoming
    } else {
        Gf::ONE - words.kept
    };
    out
}

/// The saturation specific humidity at `t_k` over a surface at `p_pa` and its slope in temperature (Tetens's, as
/// [`moist_energy`] reads it); nought where there is no air.
fn saturation_and_slope(words: &BalanceWords, t_k: Gf, p_pa: Gf) -> (Gf, Gf) {
    if p_pa <= Gf::ZERO {
        return (Gf::ZERO, Gf::ZERO);
    }
    let e = saturation_vapour_pa(t_k).lesser(Gf::HALF * p_pa);
    let q = words.eps * e / (p_pa - (Gf::ONE - words.eps) * e);
    let tc =
        t_k - Gf::from_f64(crate::climate::FREEZING_K) + Gf::from_f64(crate::climate::TETENS_C_C);
    let dlog = Gf::from_f64(crate::climate::TETENS_B * crate::climate::TETENS_C_C) / (tc * tc);
    (q, q * dlog)
}

/// ★ THE TWO-LAYER PERIODIC YEAR (ruling B167): years stepped from the two starts until neither field's year-start moves more
/// than `stop.0` kelvin over a year and the ice-free albedo meets the Bond albedo (as [`periodic_year_from`]), within
/// `stop.1` years.
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the balance's grid, words, sun, steps, surface, its second layer, the two starts, the albedo and the stop"
)]
pub fn periodic_year_two(
    grid: &ClimateGrid,
    words: &BalanceWords,
    sun: &SunTable,
    steps_shift: u32,
    surface: &Surface,
    two: &TwoLayer,
    start: (&[Gf], &[Gf]),
    alpha_start: Gf,
    stop: (Gf, usize),
) -> Periodic {
    let (tol_k, bound) = stop;
    let (mut from_a, mut from_s) = (start.0.to_vec(), start.1.to_vec());
    let mut years = 0;
    let target = Gf::ONE - words.kept;
    let mut alpha_free = alpha_start;
    let albedo_tol = Gf::from_f64(1e-4);
    // The water, the sea layers and the land's thermals carry from year to year, as the temperatures do (B168).
    let mut two = two.clone();
    let mut changes = Vec::new();
    loop {
        let year = balance_year_two(
            grid,
            words,
            sun,
            steps_shift,
            surface,
            &two,
            (&from_a, &from_s),
            alpha_free,
        );
        years += 1;
        let end_a = year.t.last().expect("a year has steps");
        let end_s = year.t_s.last().expect("a year has steps");
        let mut change = Gf::ZERO;
        for (a, b) in end_a.iter().zip(&from_a) {
            change = change.greater((*a - *b).abs());
        }
        for (a, b) in end_s.iter().zip(&from_s) {
            change = change.greater((*a - *b).abs());
        }
        let miss = target - year.mean_albedo;
        changes.push(change);
        if (change < tol_k && miss.abs() < albedo_tol) || years >= bound {
            return Periodic {
                year,
                years,
                change_k: change,
                alpha_free,
                changes,
            };
        }
        alpha_free += miss;
        from_a.clone_from(end_a);
        from_s.clone_from(end_s);
        two.carry.clone_from(&year.carry);
        two.land_gust.clone_from(&year.land_gust);
        if let Some(last) = year.water.last() {
            two.w_start.clone_from(&last.column);
        }
        if let Some(sw) = two.step_winds.as_mut() {
            sw.start.clone_from(&year.wind_end);
        }
    }
}

fn dot(a: &[Gf], b: &[Gf]) -> Gf {
    let mut s = Gf::ZERO;
    for (x, y) in a.iter().zip(b) {
        s += *x * *y;
    }
    s
}

/// A periodic year and how it was reached.
#[derive(Clone, Debug)]
pub struct Periodic {
    pub year: Year,
    /// The years stepped, and the largest change of a cell's year-start temperature over the last of them, K.
    pub years: usize,
    pub change_k: Gf,
    /// The ice-free albedo the closure found.
    pub alpha_free: Gf,
    /// Each year's change (a bench reading; the two-layer year's only), K.
    pub changes: Vec<Gf>,
}

/// ★ THE PERIODIC YEAR: years stepped from `start` until no cell's year-start temperature moves more than `stop.0` kelvin
/// over a year, within `stop.1` years (a bound the bench reads, never a law: past it the last year is returned with its
/// change).
#[must_use]
pub fn periodic_year(
    grid: &ClimateGrid,
    words: &BalanceWords,
    sun: &SunTable,
    steps_shift: u32,
    surface: &Surface,
    start: &[Gf],
    stop: (Gf, usize),
) -> Periodic {
    periodic_year_from(
        grid,
        words,
        sun,
        steps_shift,
        surface,
        start,
        Gf::ONE - words.kept,
        stop,
    )
}

/// [`periodic_year`] from a known ice-free albedo (a warm start: the last pass's).
#[must_use]
#[allow(
    clippy::too_many_arguments,
    reason = "the balance's grid, words, sun, steps, surface and its two warm-start words"
)]
pub fn periodic_year_from(
    grid: &ClimateGrid,
    words: &BalanceWords,
    sun: &SunTable,
    steps_shift: u32,
    surface: &Surface,
    start: &[Gf],
    alpha_start: Gf,
    stop: (Gf, usize),
) -> Periodic {
    let (tol_k, bound) = stop;
    let mut from = start.to_vec();
    let mut years = 0;
    // The ice-free albedo's closure: move it each year by the year's miss.
    let target = Gf::ONE - words.kept;
    let mut alpha_free = alpha_start;
    let albedo_tol = Gf::from_f64(1e-4);
    loop {
        let year = balance_year(grid, words, sun, steps_shift, surface, &from, alpha_free);
        years += 1;
        let end = year.t.last().expect("a year has steps");
        let mut change = Gf::ZERO;
        for (a, b) in end.iter().zip(&from) {
            change = change.greater((*a - *b).abs());
        }
        let miss = target - year.mean_albedo;
        if (change < tol_k && miss.abs() < albedo_tol) || years >= bound {
            return Periodic {
                year,
                years,
                change_k: change,
                alpha_free,
                changes: Vec::new(),
            };
        }
        alpha_free += miss;
        from.clone_from(end);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::seasons::sun::YEAR_SAMPLES_SHIFT;
    use crate::solve::SolveWords;

    /// Earth's charter on the home planet's body (the G-ICE test's words), with the tilt's cosine `cos_tilt_q1024`.
    pub(crate) fn earth_words(cos_tilt_q1024: i32) -> SolveWords {
        SolveWords {
            insolation_q12: 4_096,
            t_eq_mk: 255_000,
            t_surface_mk: Some(288_000),
            bond_albedo_q12: 1_253,
            mu_q8: Some(7_416),
            scale_height_m: Some(8_500),
            p_surf_pa: Some(101_325),
            tau_ir_q12: Some(2_458),
            day_s: Some(86_400),
            obliquity_cos_q1024: Some(cos_tilt_q1024),
            ecc_q16: 0,
            year_s: 31_557_600,
            water_km3: 1_386_000_000,
            ..crate::home::home_solve_words()
        }
    }

    /// An aquaplanet of `rows` latitude bands on the home planet's radius: its grid, words, sun and surface.
    pub(crate) fn aquaplanet(
        rows: usize,
        cos_tilt_q1024: i32,
    ) -> (ClimateGrid, BalanceWords, SunTable, Surface, SolveWords) {
        let body = crate::home::home_planet();
        let words = earth_words(cos_tilt_q1024);
        let bw = balance_words(&body, &words);
        let grid = ClimateGrid::new(Gf::from_f64(body.ladder().radius_m()), rows);
        let sun = SunTable::new(
            Gf::from_f64(crate::climate::SOLAR_CONSTANT_W_M2),
            Gf::ZERO,
            Gf::from_i64(i64::from(cos_tilt_q1024)) / Gf::from_i64(1_024),
            257,
            YEAR_SAMPLES_SHIFT,
        );
        let surface = Surface {
            capacity: vec![capacity_j_m2_k(&bw, Gf::ONE, words.year_s); grid.len()],
            rh: vec![Gf::from_f64(0.8); grid.len()],
        };
        (grid, bw, sun, surface, words)
    }

    /// ★ THE BALANCE KEEPS THE CHARTER: on an aquaplanet with no tilt, the periodic year's global mean is the charter's
    /// 288 K (the closure), the two hemispheres mirror each other, the equator is warmer than the poles, and the ice-free
    /// albedo's closure meets the charter's mean albedo.
    #[test]
    fn the_balance_keeps_the_charters_mean_and_its_symmetry() {
        let (grid, bw, sun, surface, _) = aquaplanet(18, 1_024);
        let start = vec![bw.t_mean_k; grid.len()];
        let p = periodic_year(
            &grid,
            &bw,
            &sun,
            5,
            &surface,
            &start,
            (Gf::from_f64(0.01), 400),
        );
        assert!(p.year.all_met);
        assert!(p.years < 400);
        let steps = p.year.t.len();
        let annual: Vec<f64> = (0..grid.len())
            .map(|i| (0..steps).map(|s| p.year.t[s][i].to_f64()).sum::<f64>() / steps as f64)
            .collect();
        let (mut sum, mut area) = (0.0, 0.0);
        for (i, a) in annual.iter().enumerate() {
            sum += a * grid.area[grid.row(i)].to_f64();
            area += grid.area[grid.row(i)].to_f64();
        }
        assert!((sum / area - 288.0).abs() < 0.05, "{}", sum / area);
        let row = |r: usize| {
            (0..grid.cols)
                .map(|c| annual[r * grid.cols + c])
                .sum::<f64>()
                / grid.cols as f64
        };
        for r in 0..grid.rows / 2 {
            assert!((row(r) - row(grid.rows - 1 - r)).abs() < 0.02, "row {r}");
        }
        assert!(row(grid.rows / 2) > row(grid.rows - 1) + 20.0);
        assert!((p.year.mean_albedo - (Gf::ONE - bw.kept)).abs().to_f64() < 1e-3);
        // The frozen share's three sides.
        assert_eq!(frozen_share(Gf::from_f64(250.0)), Gf::ONE);
        assert_eq!(frozen_share(Gf::from_f64(280.0)), Gf::ZERO);
        assert!((frozen_share(Gf::from_f64(268.15)).to_f64() - 0.5).abs() < 1e-12);
    }

    /// ★ A BODY WITH NO AIR carries no heat and no vapour: no column, no heat capacity of air, a dry moist energy.
    #[test]
    fn an_airless_body_has_no_column_and_no_vapour() {
        let moon = crate::home::home_moon();
        let words = crate::home::home_moon_solve_words();
        let bw = balance_words(&moon, &words);
        assert_eq!(bw.column_kg_m2, Gf::ZERO);
        assert!(!bw.ice);
        let (h, dh) = moist_energy(&bw, Gf::from_f64(250.0), Gf::from_f64(0.8));
        assert_eq!(h, bw.cp_j_kg_k * Gf::from_f64(250.0));
        assert_eq!(dh, bw.cp_j_kg_k);
    }

    /// ★ THE BENCH'S DENSE SOLVE: a system that needs a row swap answers exactly; a singular one answers `None`.
    #[test]
    fn the_dense_solve_pivots_and_refuses_a_singular_system() {
        let g = Gf::from_f64;
        // 0·x + 2·y = 4, 3·x + 1·y = 5 → x = 1, y = 2 (the first pivot is zero: a swap).
        let x = solve_dense(
            vec![g(0.0), g(2.0), g(3.0), g(1.0)],
            vec![g(4.0), g(5.0)],
            2,
        )
        .expect("a regular system");
        assert!((x[0].to_f64() - 1.0).abs() < 1e-12);
        assert!((x[1].to_f64() - 2.0).abs() < 1e-12);
        // A lower row already free of the column skips its elimination.
        let x = solve_dense(
            vec![g(2.0), g(1.0), g(0.0), g(4.0)],
            vec![g(4.0), g(8.0)],
            2,
        )
        .expect("a triangular system");
        assert!((x[0].to_f64() - 1.0).abs() < 1e-12);
        assert!((x[1].to_f64() - 2.0).abs() < 1e-12);
        assert_eq!(
            solve_dense(
                vec![g(1.0), g(2.0), g(2.0), g(4.0)],
                vec![g(1.0), g(2.0)],
                2
            ),
            None
        );
    }
}
