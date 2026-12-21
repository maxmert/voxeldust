//! ★ L3 — THE RAIN BELT AND THE SURFACE WINDS of one step of the year (the design §3.3), on the climate grid.
//!
//! 1. **The rain belt** (the rising branch) is the ENERGY-FLUX EQUATOR of the step's zonal transport — the latitude where
//!    the heat the air carries turns from southward to northward (Bischoff & Schneider 2014; Donohoe et al. 2013 measured
//!    it on Earth's seasons) — the crossing nearest the zonal moist energy's maximum where there are several (Privé &
//!    Plumb 2007: the belt stands at that maximum's equatorward side).
//! 2. **The mean cells** span from the rising branch to their sinking edges. The edges stand where the eddies take over
//!    (Held 2000; Kang & Lu 2012): `φ_d ∝ (g·H·Δ_v/(Ω²·a²))^{1/4}`, so `φ_d = 30° × √(Ω_E·a_E/(Ω·a))` — the constant
//!    `g·H·Δ_v` calibrated on Earth's annual 30° edge (a constant the law cannot compute yet, named); an edge past the
//!    pole is a cell over the whole hemisphere (the slow spin's global cell), never a cap. Inside the cells the mass flux
//!    is `ψ = F/g_ms` with the gross moist stability `g_ms = h_T − h(φ)`, `h_T = 1.06 ×` the zonal moist energy's maximum
//!    over THE CONVECTING TROPICS (Siler, Roe & Armour 2018's 1.06, Earth; positive everywhere by construction): the free
//!    troposphere matches the convecting tropics' near-surface air (convective quasi-equilibrium, Emanuel, Neelin &
//!    Bretherton 1994) and the weak temperature gradient spreads it over the equatorial deformation radius
//!    `φ_eq = √(c/(2Ω·a))` (Matsuno 1966; Gill 1980), `c = N·D/π` the gravest baroclinic wave under the tropopause (Gill's
//!    eq. 2.1), `N² = (g/T)·(g/c_p − Γ)` from the body's own lapse rate and `D` the tropopause's height at 0.1 bar
//!    (Robinson & Catling 2014); a column whose own air outdoes that free troposphere convects through it, so its upper
//!    air is at least the ratio over its own `h` (the same law read locally; `g_ms ≥ 0.06·h`). MEASURED (2026-10-18): over the whole globe the maximum stood at the summer pole of the
//!    home planet's 55° tilt in most seasons (g_ms 40–61 kJ/kg at the equator against ExoPlaSim's 13–16). The lower branch carries `ψ` back
//!    toward the rising branch in the lowest tenth of the column's mass (Siler et al.: below 900 hPa, named), so
//!    `v = −ψ·g/(2π·a·cos φ·0.1·p_s)`.
//! 3. **The boundary layer's balance** of the Coriolis turn and the surface drag, `f·v·δ = C_D·|U|·u` (the bulk drag law,
//!    `C_D` = 1.3 × 10⁻³ over the sea, Earth, named; `δ` the lower tenth's depth, `0.1·p_s/(ρ·g)`): in the cells it gives
//!    `u` from `v` in closed form, `u² = (√(v⁴ + 4a²) − v²)/2`, `a = f·v·δ/C_D`; the trades, and a cross-equator
//!    monsoon's westerlies where the flow turns poleward.
//! 4. **The eddy belts** (poleward of the edges): the atmosphere's angular momentum is steady, so the surface's torque
//!    sums to nought over the globe — the eddy belts' westerly stress returns exactly the cells' easterly torque, spread
//!    by the eddies' own transport `|F|`, and only when the cells' torque IS easterly (a cells' torque of the other sign is
//!    the cells' own error, never storm-belt easterlies, as in [`super::gill`]; MEASURED 2026-10-18: −12 m/s polar
//!    easterlies on the home planet); `u` from the stress by the drag law, `v` from the same balance (poleward under
//!    westerlies: the Ferrel cell's lower branch).
//! 5. **The land–sea departure** (Lindzen & Nigam 1987): the boundary layer's pressure falls over a column warmer than its
//!    latitude's mean, `Φ' = −(g·δ/T̄)·T'`, and the wind answers the pressure, the Coriolis turn and the same drag, `r·u' −
//!    f·v' = −∂Φ'/∂x`, `f·u' + r·v' = −∂Φ'/∂y`, `r = C_D·|U|/δ` with the wind's own speed (a fixed point of a few rounds).
//!    This is the monsoon's pull toward a hot summer continent and its push away in winter.
//!
//! **Example.** In Earth's July the energy-flux equator stands near 10° N; the southern trades cross the equator, turn
//! east under the northern Coriolis force and blow onto India as the monsoon's westerlies, while the heat over the
//! Tibetan Plateau's continent pulls the low-level air inland.

use crate::gf::Gf;

use super::balance::{BalanceWords, moist_energy};
use super::grid::ClimateGrid;

/// ★ THE CELLS' EDGE on Earth, degrees (the annual Hadley edge; the eddy limit's calibration, named), and Earth's spin
/// (rad/s) and radius (m) it was measured at.
pub const EARTH_EDGE_DEG: f64 = 30.0;
pub const EARTH_SPIN_RAD_S: f64 = 7.292e-5;
pub const EARTH_RADIUS_M: f64 = 6.371e6;

/// ★ THE CELLS' EDGE of a body turning at `omega` (rad/s) of radius `radius_m`, radians: Held's eddy limit scaled from Earth's
/// annual 30° ([`EARTH_EDGE_DEG`], named) by `√(Ω_E·a_E/(Ω·a))` — the one edge the winds' cells, Gill's departures and the
/// clouds' free troposphere read (ruling B423).
#[must_use]
pub fn cells_edge_rad(omega: Gf, radius_m: Gf) -> Gf {
    Gf::from_f64(EARTH_EDGE_DEG) * Gf::from_f64(std::f64::consts::PI) / Gf::from_i64(180)
        * (Gf::from_f64(EARTH_SPIN_RAD_S * EARTH_RADIUS_M) / (omega * radius_m)).sqrt()
}
/// ★ SILER, ROE & ARMOUR 2018's mean cells' share width in `sin φ` (their Earth fit), over Earth's cell half-width in
/// `sin φ` (`sin 30°`) it was fitted on: the share's width is that fraction of each cell's own half-width (named).
pub const CELL_SHARE_WIDTH: f64 = 0.3;
pub const EARTH_HALF_WIDTH: f64 = 0.5;
/// ★ SILER et al.'s top moist energy over the zonal maximum (their Earth fit; named).
pub const TOP_ENERGY_RATIO: f64 = 1.06;
/// ★ THE LOWER BRANCH'S SHARE of the column's mass (Siler et al.: below 900 hPa; named).
pub const LOWER_BRANCH_SHARE: f64 = 0.1;
/// ★ THE SURFACE'S DRAG COEFFICIENT over the sea (the bulk law's Earth value; named).
pub const DRAG_COEFFICIENT: f64 = 1.3e-3;
/// ★ THE TROPOPAUSE'S PRESSURE, Pa (Robinson & Catling 2014: the thick atmospheres of the Solar System hold their
/// tropopause near 0.1 bar, where the air turns thin enough to the infrared; the Solar System's bodies, named).
pub const TROPOPAUSE_PA: f64 = 10_000.0;
/// The rounds of the departure's fixed point between its speed and its drag.
pub const DEPARTURE_ROUNDS: usize = 6;
/// ★ THE EDDIES' DIFFUSIVITY LAW'S CONSTANT (ruling B240, bench W-A, read only under [`StepFields::eddy_law`] or
/// [`StepFields::eddy_belts`]): Lapeyre &
/// Held 2003's closure (J. Atmos. Sci. 60, 2907, their eq. 15) `D = C·β⁻²·U³·λ⁻³·(1 − ξ⁻¹)^{3/2}` leaves its O(1) constant
/// free. It is fixed ONCE, on Earth (named): on Earth's charter and relief the year's mean of the law's diffusivity at the
/// two 45° rows equals Siler, Roe & Armour's fitted `D` (ERA-Interim; the middle latitudes, where the eddies carry nearly
/// all of Earth's transport) — MEASURED 2026-11-11 by `climate_bench chain-winds earth` at `C = 1`: `D_e/D` = 2.231 there,
/// so `C` = 1/2.231. The first choice, the cells' annual 30° edge ([`EARTH_EDGE_DEG`]), cannot fix it: the chain's Earth
/// climate is subcritical at 30° (Stone's `ξ < 1`), where the law gives nought whatever `C`.
pub const EDDY_LAW_CONSTANT: f64 = 0.448_174;
/// ★ THE ROBUST FORM'S CONSTANT (the owner's ruling 2026-11-11 "Bench the robust form", after W-A failed; read only under
/// [`StepFields::eddy_robust`]): Lapeyre & Held 2003's eq. 11, `D = c·β^{-4/5}·ε^{3/5}`, with `ε` the heat engine's work per
/// unit mass by Barry, Craig & Thuburn 2002's entropy budget (Lapeyre & Held's eqs. 18–19) — `ε = η·F·(−∂T/∂y)/(T·m)`,
/// [`eddy_rows_robust`]. Their two O(1) numbers enter only as the product `c·η^{3/5}`, fixed ONCE on Earth (named), by the
/// same rule as [`EDDY_LAW_CONSTANT`]: on Earth's charter and relief the year's mean of the law's diffusivity at the two 45°
/// rows equals Siler, Roe & Armour 2018's fitted `D` (ERA-Interim; the middle latitudes, where the eddies carry nearly all of
/// Earth's transport, Trenberth & Stepaniak 2003) — MEASURED 2026-11-11 by `climate_bench chain-winds earth` at a constant
/// of 1: `D_e/D` = 3.0026 there, so the constant is its inverse. Lapeyre & Held's own fits of `c` alone were 1–1.44 (their
/// Fig. 3); with it `η` ≈ 0.09–0.16 (`(C/c)^{5/3}`), the share of the transport's Carnot work the eddies spend.
pub const EDDY_ROBUST_CONSTANT: f64 = 0.333_049;

/// One step's winds: east and north components at each cell, m/s; and the rising branch's latitude's sine.
#[derive(Clone, Debug)]
pub struct Winds {
    pub east: Vec<Gf>,
    pub north: Vec<Gf>,
    pub rising_sin_lat: Gf,
    /// The transport's upward crossings (a reading: more than one is a double rising branch).
    pub crossings: usize,
    /// Each ROW's mean cells' share of the transport (nought in the eddy belts): the vapour's eddy diffusion carries the
    /// rest (Siler, Roe & Armour 2018's partition).
    pub cell_share: Vec<Gf>,
    /// The cells' closure by ROW (readings for the bench): the northward energy transport at the row's centre (W), the
    /// gross moist stability `h_T − h` (J/kg), the zonal moist energy `h` (J/kg) and the mean cells' mass flux `ψ` (kg/s).
    pub row_transport: Vec<Gf>,
    pub row_gms: Vec<Gf>,
    pub row_h: Vec<Gf>,
    pub row_psi: Vec<Gf>,
    /// The eddies' share of the transport by ROW, `D_e/D` (a reading; nought unless [`StepFields::eddy_law`] or
    /// [`StepFields::eddy_belts`]).
    pub row_eddy: Vec<Gf>,
    /// The zonal-mean temperature by ROW, K (a reading for the bench: the heat engine's work, [`eddy_rows_robust`]).
    pub row_t: Vec<Gf>,
    /// The momentum law's own torque over the cells' easterly torque (a reading; one where the law's own stress returns the
    /// cells' torque exactly, under nought where its net torque is easterly; nought unless [`StepFields::eddy_momentum`]).
    pub belt_scale: Gf,
}

/// One step's fields the winds read: the temperature `t` (K), the kept sunlight `kept` (W/m²), the heat store
/// `g_store` (`C·∂T/∂t`, W/m²), each cell's humidity share `rh`, and the outgoing longwave's intercept `a_olr`.
#[derive(Clone, Copy, Debug)]
pub struct StepFields<'a> {
    pub t: &'a [Gf],
    pub kept: &'a [Gf],
    pub g_store: &'a [Gf],
    pub rh: &'a [Gf],
    pub a_olr: Gf,
    /// ★ THE BENCH'S SWITCH (ruling B38): whether the land–sea departures (Lindzen & Nigam 1987) run.
    pub departures: bool,
    /// ★ THE BENCH'S SWITCH (B169): the rising branch at the transport's zero itself (interpolated between the two row edges
    /// it falls between), not the row edge past it.
    pub exact_crossing: bool,
    /// ★ THE BENCH'S SWITCH (B170): every upward crossing of the transport a rising branch, each weighted by its own ascent.
    pub both_branches: bool,
    /// ★ THE BENCH'S SWITCH (B240, W-A): the eddies' share of the transport by LAW ([`eddy_rows`]: Lapeyre & Held 2003 on
    /// Stone's supercriticality) in place of Siler, Roe & Armour's Gaussian — the mean cells carry the rest, `w = 1 − F_e/F`.
    pub eddy_law: bool,
    /// ★ THE BENCH'S SWITCH (B240, W-A): the storm belts' westerly stress spread by the eddies' own transport `|F_e|`
    /// ([`eddy_rows`]) in place of the cells' Gaussian width beyond their edges.
    pub eddy_belts: bool,
    /// ★ THE BENCH'S SWITCH (the robust form, after W-A): under [`StepFields::eddy_law`] / [`StepFields::eddy_belts`] the
    /// eddies' diffusivity by Lapeyre & Held 2003's eq. 11 on the heat engine's work ([`eddy_rows_robust`]) in place of
    /// their eq. 15 on Stone's supercriticality ([`eddy_rows`]).
    pub eddy_robust: bool,
    /// ★ THE BENCH'S SWITCH (B243 (1)): the belts' stress spread by the eddies' momentum-flux convergence
    /// ([`eddy_momentum_rows`], signed: easterly where subcritical) in place of `|F_e|` or the cells' Gaussian, the torque
    /// return kept.
    pub eddy_momentum: bool,
    /// ★ THE BENCH'S SWITCH (B243 (2)): the lower branch's depth the mixed layer's top — the condensation level of the row's
    /// surface air (Romps 2017, [`super::condensation::condensation_level_m`]; the lifted layer of
    /// [`super::cloud_heights`]) — in place of Siler et al.'s lower tenth of the column's mass.
    pub lower_mixed: bool,
}

/// ★ THE STEP'S WINDS on a body spinning at `omega` rad/s.
#[must_use]
pub fn winds(
    grid: &ClimateGrid,
    words: &BalanceWords,
    omega: Gf,
    step_fields: StepFields<'_>,
) -> Winds {
    let StepFields {
        t,
        kept,
        g_store,
        rh,
        a_olr,
        departures,
        exact_crossing,
        both_branches,
        eddy_law,
        eddy_belts,
        eddy_robust,
        eddy_momentum,
        lower_mixed,
    } = step_fields;
    let rows = grid.rows;
    let cols = grid.cols;
    let n = grid.len();
    let pi = Gf::from_f64(std::f64::consts::PI);
    // The zonal rows: net heating (W), moist energy (J/kg), temperature (K).
    let mut net = vec![Gf::ZERO; rows];
    let mut h = vec![Gf::ZERO; rows];
    let mut tz = vec![Gf::ZERO; rows];
    let mut rh_row = vec![Gf::ZERO; rows];
    let inv_cols = Gf::ONE / Gf::from_i64(cols as i64);
    for i in 0..n {
        let r = grid.row(i);
        let olr = a_olr + words.b_w_m2_k * t[i];
        net[r] += (kept[i] - olr - g_store[i]) * grid.area[r];
        h[r] += moist_energy(words, t[i], rh[i]).0 * inv_cols;
        tz[r] += t[i] * inv_cols;
        rh_row[r] += rh[i] * inv_cols;
    }
    // The northward transport at each row's northern edge (W): the southern cap's net heating carried north.
    let mut f_edge = vec![Gf::ZERO; rows];
    let mut acc = Gf::ZERO;
    for r in 0..rows {
        acc += net[r];
        f_edge[r] = acc;
    }
    // The rising branch: the upward crossing of the transport nearest the moist energy's maximum.
    let mut hmax_row = 0;
    for r in 1..rows {
        if h[r] > h[hmax_row] {
            hmax_row = r;
        }
    }
    let step = pi / Gf::from_i64(rows as i64);
    let edge_sin = |r: usize| -> Gf {
        // The northern edge of row r: latitude −π/2 + (r + 1)·step; its sine by the grid's own rows (the mean of the two
        // rows' centre sines is within the grid's step of it; the exact sine is not needed for a belt's position).
        if r + 1 < rows {
            (grid.sin_lat[r] + grid.sin_lat[r + 1]) * Gf::HALF
        } else {
            Gf::ONE
        }
    };
    let mut rising = grid.sin_lat[hmax_row];
    let mut best = usize::MAX;
    let mut crossings = 0;
    for r in 0..rows - 1 {
        let below = if r == 0 { Gf::ZERO } else { f_edge[r - 1] };
        if below < Gf::ZERO && f_edge[r] >= Gf::ZERO {
            crossings += 1;
            let d = r.abs_diff(hmax_row);
            if d < best {
                best = d;
                rising = if exact_crossing {
                    let x0 = edge_sin(r - 1);
                    x0 + (edge_sin(r) - x0) * (-below) / (f_edge[r] - below)
                } else {
                    edge_sin(r)
                };
            }
        }
    }
    // The convecting tropics' band (the equatorial deformation radius) and the free troposphere's moist energy over it.
    let s_eq = tropics_band_sin(words, omega, grid.radius_m, tz[rows / 2]);
    let mut h_band = h[rows / 2];
    for (&s, &hr) in grid.sin_lat.iter().zip(&h) {
        if s.abs() <= s_eq && hr > h_band {
            h_band = hr;
        }
    }
    let h_top = Gf::from_f64(TOP_ENERGY_RATIO) * h_band;
    // The cells' edges in sin φ: Held's eddy limit scaled from Earth's; the region holds the rising branch.
    let edge_rad = cells_edge_rad(omega, grid.radius_m);
    let s_d = if edge_rad >= Gf::from_f64(std::f64::consts::FRAC_PI_2) {
        Gf::ONE
    } else {
        super::grid::cos_series(Gf::from_f64(std::f64::consts::FRAC_PI_2) - edge_rad)
    };
    // ★ BOTH RISING BRANCHES (B170; the bench's switch): every upward crossing of the transport is a rising branch (the
    // energy flux equators, Bischoff & Schneider 2016), at the transport's zero itself, weighted by its own ascent — the net
    // energy input at it (Neelin & Held 1987's closure: the ascent carries the column's net input over its gross moist
    // stability), read off the rows' slopes `dF/d(sin φ)` interpolated between the rows' centres to the crossing, so a branch's
    // weight moves with it and a branch is born (at a tangent crossing) with almost none. One branch is today's law.
    let branches: Vec<(Gf, Gf)> = if both_branches {
        let edge_x = |e: usize| if e == 0 { -Gf::ONE } else { edge_sin(e - 1) };
        let edge_f = |e: usize| if e == 0 { Gf::ZERO } else { f_edge[e - 1] };
        // Row r's slope, between its southern edge (edge r) and its northern (edge r + 1) in the shifted numbering.
        let slope = |r: usize| (edge_f(r + 1) - edge_f(r)) / (edge_x(r + 1) - edge_x(r));
        let mut found = Vec::new();
        for r in 1..rows {
            let (below, above) = (edge_f(r), edge_f(r + 1));
            if below < Gf::ZERO && above >= Gf::ZERO {
                let (x0, x1) = (edge_x(r), edge_x(r + 1));
                let x = x0 + (x1 - x0) * (-below) / (above - below);
                let c = grid.sin_lat[r];
                let q = if x >= c && r + 1 < rows {
                    let c1 = grid.sin_lat[r + 1];
                    slope(r) + (slope(r + 1) - slope(r)) * (x - c) / (c1 - c)
                } else if x < c {
                    let c0 = grid.sin_lat[r - 1];
                    slope(r - 1) + (slope(r) - slope(r - 1)) * (x - c0) / (c - c0)
                } else {
                    slope(r)
                };
                found.push((x, q.greater(Gf::ZERO)));
            }
        }
        let total = found.iter().fold(Gf::ZERO, |a, b| a + b.1);
        if found.is_empty() {
            vec![(grid.sin_lat[hmax_row], Gf::ONE)]
        } else if total > Gf::ZERO {
            found.into_iter().map(|(x, q)| (x, q / total)).collect()
        } else {
            let each = Gf::ONE / Gf::from_i64(found.len() as i64);
            found.into_iter().map(|(x, _)| (x, each)).collect()
        }
    } else {
        vec![(rising, Gf::ONE)]
    };
    let rising = if branches.len() == 1 {
        branches[0].0
    } else {
        branches.iter().fold(Gf::ZERO, |a, b| a + b.0 * b.1)
    };
    // The mean cells' share of the transport inside each cell (Siler et al.'s Gaussian about the rising branch, its width
    // the cell's own: Earth's 0.3 over Earth's half-width 0.5 in sin φ), less its own value at the edge and renormalised,
    // so it falls to nought AT the edge: the cells' wind dies away into the calm of the sinking air (the horse latitudes)
    // and no wind jumps at an edge.
    let share_of = |x: Gf, rising: Gf| {
        let (lo, hi) = (rising.lesser(-s_d), rising.greater(s_d));
        let gauss = |x: Gf, half: Gf| {
            let sigma = Gf::from_f64(CELL_SHARE_WIDTH / EARTH_HALF_WIDTH) * half;
            let u = (x - rising) / sigma;
            (-(u * u)).exp()
        };
        if x < lo || x > hi {
            return Gf::ZERO;
        }
        let half = if x >= rising {
            hi - rising
        } else {
            rising - lo
        };
        if half <= Gf::ZERO {
            return Gf::ZERO;
        }
        let at_edge = gauss(rising + half, half);
        (gauss(x, half) - at_edge) / (Gf::ONE - at_edge)
    };
    // The eddy belts' own weight: nought at the edge, growing over the cell's own Gaussian width beyond it, so the
    // storms' westerlies rise out of the same calm.
    let eddy_of = |x: Gf, rising: Gf| {
        let (lo, hi) = (rising.lesser(-s_d), rising.greater(s_d));
        let beyond = if x > hi {
            x - hi
        } else if x < lo {
            lo - x
        } else {
            return Gf::ZERO;
        };
        let half = if x > hi { hi - rising } else { rising - lo };
        let sigma =
            Gf::from_f64(CELL_SHARE_WIDTH / EARTH_HALF_WIDTH) * half.greater(Gf::from_f64(1e-3));
        let u = beyond / sigma;
        Gf::ONE - (-(u * u)).exp()
    };
    // Each branch's own cell, weighted by its ascent (one branch: its own, as it stands).
    let weighted = |x: Gf, f: &dyn Fn(Gf, Gf) -> Gf| {
        if branches.len() == 1 {
            f(x, branches[0].0)
        } else {
            branches.iter().fold(Gf::ZERO, |a, &(r, w)| a + w * f(x, r))
        }
    };
    let share = |x: Gf| weighted(x, &share_of);
    let eddy_weight = |x: Gf| weighted(x, &eddy_of);
    // ★ B240 (W-A, the bench's switch): the eddies' share of the transport by law, per row (eq. 15, or the robust eq. 11).
    let row_eddy = if (eddy_law || eddy_belts) && eddy_robust {
        eddy_rows_robust(grid, words, omega, &tz, &f_edge)
    } else if eddy_law || eddy_belts {
        eddy_rows(grid, words, omega, &tz)
    } else {
        vec![Gf::ZERO; rows]
    };
    // ★ B243 (1): the eddies' momentum-flux convergence's own stress, per row (kinematic, m²/s²).
    let row_momentum = if eddy_momentum {
        eddy_momentum_rows(grid, words, omega, &tz, &f_edge)
    } else {
        Vec::new()
    };
    // Each row's zonal-mean meridional wind at its centre: the mean cells' lower branch.
    let two_pi_a = Gf::TWO * pi * grid.radius_m;
    let low_mass = Gf::from_f64(LOWER_BRANCH_SHARE) * words.column_kg_m2;
    // The surface air's density at the equator's row (the gas law), and the lower tenth's depth.
    let rho = words.p_surf_pa / rd_t(words, tz[rows / 2]);
    let delta = low_mass / rho;
    // ★ B243 (2): each row's lower branch as deep as its mixed layer (the row's surface air's condensation level), its mass
    // that depth's air; today's lower tenth otherwise (the same words, so the game's bytes stand).
    let (delta_row, low_row): (Vec<Gf>, Vec<Gf>) = if lower_mixed {
        let g = gravity_from(words);
        let depth: Vec<Gf> = (0..rows)
            .map(|r| {
                super::condensation::condensation_level_m(words.p_surf_pa, tz[r], rh_row[r], g)
            })
            .collect();
        let mass = depth.iter().map(|&z| rho * z).collect();
        (depth, mass)
    } else {
        (vec![delta; rows], vec![low_mass; rows])
    };
    let cd = Gf::from_f64(DRAG_COEFFICIENT);
    let mut v_row = vec![Gf::ZERO; rows];
    let mut u_row = vec![Gf::ZERO; rows];
    let mut eddy_shape = vec![Gf::ZERO; rows];
    let mut cell_share = vec![Gf::ZERO; rows];
    let (mut row_transport, mut row_gms, mut row_psi) = (
        vec![Gf::ZERO; rows],
        vec![Gf::ZERO; rows],
        vec![Gf::ZERO; rows],
    );
    let mut torque = Gf::ZERO;
    for r in 0..rows {
        let x = grid.sin_lat[r];
        // The transport at the row's centre: the mean of its two edges.
        let f_mid = ((if r == 0 { Gf::ZERO } else { f_edge[r - 1] }) + f_edge[r]) * Gf::HALF;
        // Under the eddy law the direct cells carry what the eddies do not (`F − F_e`, over `F` the row's `1 − D_e/D`, since
        // the balance's transport is the moist energy's diffusion by `D`); where the eddies carry it all the mean flow is the
        // indirect (Ferrel) cell, which the belts' torque return below stands for — the regime's own split, continuous at
        // `D_e = D`.
        let w = if eddy_law {
            (Gf::ONE - row_eddy[r]).greater(Gf::ZERO)
        } else {
            share(x)
        };
        cell_share[r] = w;
        // A column whose own air outdoes the tropics' free troposphere convects through it (the same quasi-equilibrium,
        // read locally): its upper air is at least the ratio over its own moist energy, so g_ms stays positive.
        let g_ms = h_top.greater(Gf::from_f64(TOP_ENERGY_RATIO) * h[r]) - h[r];
        let psi = w * f_mid / g_ms;
        (row_transport[r], row_gms[r], row_psi[r]) = (f_mid, g_ms, psi);
        let cosl = grid.cos_lat[r];
        let v = -psi / (two_pi_a * cosl * low_row[r]);
        let f = Gf::TWO * omega * x;
        let a = f * v * delta_row[r] / cd;
        let u_mag = (((v * v * v * v + Gf::from_i64(4) * a * a).sqrt() - v * v) * Gf::HALF).sqrt();
        let u = if a < Gf::ZERO { -u_mag } else { u_mag };
        v_row[r] = v;
        u_row[r] = u;
        // The cells' surface stress and its torque about the axis over the row's ring.
        let speed = (u * u + v * v).sqrt();
        let stress = rho * cd * speed * u;
        let ring = grid.area[r] * Gf::from_i64(cols as i64);
        torque += stress * grid.radius_m * cosl * ring;
        // The eddy belts only: beyond the cells' edges, rising out of the edge's calm (under the eddy law: the eddies' own
        // transport `|F_e| = (D_e/D)·|F|`, wherever it runs).
        eddy_shape[r] = if eddy_momentum {
            row_momentum[r]
        } else if eddy_belts {
            row_eddy[r] * f_mid.abs()
        } else {
            eddy_weight(x) * f_mid.abs()
        };
    }
    // The eddy belts return the torque: their westerly stress spread by the eddies' share.
    let mut shape_torque = Gf::ZERO;
    for ((shape, area), cosl) in eddy_shape.iter().zip(&grid.area).zip(&grid.cos_lat) {
        shape_torque += *shape * grid.radius_m * *cosl * *area * Gf::from_i64(cols as i64);
    }
    // The momentum law's own torque over the cells' easterly torque (a reading: one closes the budget by itself; under
    // nought the law's net torque is easterly too and there is nothing for the return to scale).
    let belt_scale = if eddy_momentum && torque < Gf::ZERO {
        rho * shape_torque / -torque
    } else {
        Gf::ZERO
    };
    if torque < Gf::ZERO && shape_torque > Gf::ZERO {
        for r in 0..rows {
            let stress = -torque * eddy_shape[r] / shape_torque;
            let u = {
                let m = (stress.abs() / (rho * cd)).sqrt();
                if stress < Gf::ZERO { -m } else { m }
            };
            let f = Gf::TWO * omega * grid.sin_lat[r];
            // The same balance gives the eddy belt's meridional wind: v = C_D·|U|·u/(f·δ).
            let v = if f.abs() > Gf::ZERO {
                cd * u.abs() * u / (f * delta_row[r])
            } else {
                Gf::ZERO
            };
            u_row[r] += u;
            v_row[r] += v;
        }
    }
    // The land–sea departures (Lindzen & Nigam 1987) on the zonal winds.
    let mut east = vec![Gf::ZERO; n];
    let mut north = vec![Gf::ZERO; n];
    let phi: Vec<Gf> = (0..n)
        .map(|i| {
            let r = grid.row(i);
            -(gravity_from(words) * delta / tz[r]) * (t[i] - tz[r])
        })
        .collect();
    let mut speed: Vec<Gf> = (0..n)
        .map(|i| {
            let r = grid.row(i);
            (u_row[r] * u_row[r] + v_row[r] * v_row[r]).sqrt()
        })
        .collect();
    let rounds = if departures { DEPARTURE_ROUNDS } else { 1 };
    for _ in 0..rounds {
        for i in 0..n {
            let r = grid.row(i);
            let c = i % cols;
            let west = r * cols + (c + cols - 1) % cols;
            let eastc = r * cols + (c + 1) % cols;
            let dx = Gf::TWO * step * grid.radius_m * grid.cos_lat[r];
            let x_force = -(phi[eastc] - phi[west]) / dx;
            let y_force = if r > 0 && r + 1 < rows {
                -(phi[(r + 1) * cols + c] - phi[(r - 1) * cols + c])
                    / (Gf::TWO * step * grid.radius_m)
            } else {
                Gf::ZERO
            };
            let f = Gf::TWO * omega * grid.sin_lat[r];
            let drag = cd * speed[i] / delta;
            let den = drag * drag + f * f;
            let (du, dv) = if departures && den > Gf::ZERO {
                (
                    (drag * x_force + f * y_force) / den,
                    (drag * y_force - f * x_force) / den,
                )
            } else {
                (Gf::ZERO, Gf::ZERO)
            };
            east[i] = u_row[r] + du;
            north[i] = v_row[r] + dv;
        }
        for i in 0..n {
            speed[i] = (east[i] * east[i] + north[i] * north[i]).sqrt();
        }
    }
    Winds {
        east,
        north,
        rising_sin_lat: rising,
        crossings,
        cell_share,
        row_transport,
        row_gms,
        row_h: h,
        row_psi,
        row_eddy,
        row_t: tz,
        belt_scale,
    }
}

/// ★ THE EDDIES' SHARE OF THE TRANSPORT BY LAW, per row (ruling B240, bench W-A): `D_e/D`, the baroclinic eddies'
/// diffusivity over the balance's own moist diffusivity `D`. At each edge between two rows, on the step's zonal-mean
/// temperatures:
///
/// - Stone's supercriticality (Stone 1978; Phillips 1954's criterion, as `vd_weather_shard` reads it)
///   `ξ = |f|·g·|∂T/∂y| / (β·T·N²·H)`, `f = 2Ω·sin φ`, `β = 2Ω·cos φ/a`, `N` and `H` the column's stability and the
///   troposphere's depth under the body's own lapse ([`column_stability`]) — the two-layer model's `U/(β·λ²)` with the
///   thermal wind `U = g·H·|∂T/∂y|/(f·T)` and the deformation radius `λ = N·H/|f|`;
/// - Lapeyre & Held 2003's diffusivity (their eq. 15; Held & Larichev 1996 its `ξ → ∞` limit)
///   `D_e = C·β⁻²·(U/λ)³·(1 − ξ⁻¹)^{3/2}`, `U/λ = g·|∂T/∂y|/(T·N)` the Eady shear's frequency, and nought where `ξ ≤ 1`
///   (no baroclinic instability: the law's own threshold, not a clamp); `C` = [`EDDY_LAW_CONSTANT`] (named, Earth).
///
/// A row reads the mean of its two edges (the polar rows their one edge).
#[must_use]
pub fn eddy_rows(grid: &ClimateGrid, words: &BalanceWords, omega: Gf, tz: &[Gf]) -> Vec<Gf> {
    let rows = grid.rows;
    let pi = Gf::from_f64(std::f64::consts::PI);
    let dy = pi / Gf::from_i64(rows as i64) * grid.radius_m;
    let g = gravity_from(words);
    let c_law = Gf::from_f64(EDDY_LAW_CONSTANT);
    let edges: Vec<Gf> = (0..rows.saturating_sub(1))
        .map(|r| {
            let s = (grid.sin_lat[r] + grid.sin_lat[r + 1]) * Gf::HALF;
            let c = (Gf::ONE - s * s).sqrt();
            let t = (tz[r] + tz[r + 1]) * Gf::HALF;
            let grad = (tz[r + 1] - tz[r]).abs() / dy;
            let (n, depth) = column_stability(g, words.p_surf_pa, words.cp_j_kg_k, t);
            let f = (Gf::TWO * omega * s).abs();
            let beta = Gf::TWO * omega * c / grid.radius_m;
            let xi = f * g * grad / (beta * t * n * n * depth);
            if xi <= Gf::ONE {
                return Gf::ZERO;
            }
            let shear = g * grad / (t * n);
            let excess = Gf::ONE - Gf::ONE / xi;
            c_law * shear * shear * shear / (beta * beta) * excess * excess.sqrt()
                / words.diffusivity_m2_s
        })
        .collect();
    (0..rows)
        .map(
            |r| match (r.checked_sub(1).and_then(|k| edges.get(k)), edges.get(r)) {
                (Some(&a), Some(&b)) => (a + b) * Gf::HALF,
                (Some(&a), None) | (None, Some(&a)) => a,
                (None, None) => Gf::ZERO,
            },
        )
        .collect()
}

/// ★ THE EDDIES' SHARE OF THE TRANSPORT BY THE ROBUST LAW, per row (the owner's ruling 2026-11-11, "Bench the robust form"):
/// `D_e/D`, the eddies' diffusivity over the balance's own moist diffusivity `D`. At each edge between two rows, on the step's
/// zonal-mean temperatures `tz` and the northward transport `f_edge` (W) the balance carries across the edge:
///
/// - the heat engine's work per unit mass (Barry, Craig & Thuburn 2002, Nature 415, 774, as Lapeyre & Held 2003 state it in
///   their eqs. 18–19: `ε/T₀ = η·[Q/T]`, `ε ∝ Q₀·δT/T₀`; their §3b: satisfied at each latitude where the eddies are made and
///   spent at about the same latitude) — the transport `F` carries its heat down the temperature's gradient, and the Carnot
///   work it does over a metre of latitude, `F·(−∂T/∂y)/T`, is spent over that metre's ring of air,
///   `m = 2π·a·cos φ·p_s/g` kg/m: `ε = F·(−∂T/∂y)/(T·m)` (W/kg; `T₀` the latitude's own air, where the friction spends it).
///   A transport running UP the gradient does no work (a heat engine runs only down it): there the law gives no eddies — its
///   own condition, not a clamp;
/// - the inverse cascade halted by `β` (Lapeyre & Held 2003's eq. 11; Rhines 1975, Vallis & Maltrud 1993's `k_β`)
///   `D_e = C·β^{-4/5}·ε^{3/5}`, `β = 2Ω·cos φ/a`; `C` = [`EDDY_ROBUST_CONSTANT`] (named, Earth: `c·η^{3/5}`).
///
/// No supercriticality enters (eq. 11 is the half Lapeyre & Held found robust; the fragile half, eq. 14, ties `ε` to the
/// mean shear and gives eq. 15 back). A row reads the mean of its two edges (the polar rows their one edge).
#[must_use]
pub fn eddy_rows_robust(
    grid: &ClimateGrid,
    words: &BalanceWords,
    omega: Gf,
    tz: &[Gf],
    f_edge: &[Gf],
) -> Vec<Gf> {
    let edges: Vec<Gf> = robust_edges(grid, omega, tz, f_edge, words.column_kg_m2)
        .into_iter()
        .map(|d| d / words.diffusivity_m2_s)
        .collect();
    edges_to_rows(&edges, grid.rows)
}

/// The robust law's diffusivity `D_e` (m²/s) at each edge between two rows ([`eddy_rows_robust`]'s law, undivided).
fn robust_edges(
    grid: &ClimateGrid,
    omega: Gf,
    tz: &[Gf],
    f_edge: &[Gf],
    column_kg_m2: Gf,
) -> Vec<Gf> {
    let rows = grid.rows;
    let pi = Gf::from_f64(std::f64::consts::PI);
    let dy = pi / Gf::from_i64(rows as i64) * grid.radius_m;
    let c_law = Gf::from_f64(EDDY_ROBUST_CONSTANT);
    let (three_fifths, four_fifths) = (Gf::from_f64(0.6), Gf::from_f64(0.8));
    (0..rows.saturating_sub(1))
        .map(|r| {
            let s = (grid.sin_lat[r] + grid.sin_lat[r + 1]) * Gf::HALF;
            let c = (Gf::ONE - s * s).sqrt();
            let t = (tz[r] + tz[r + 1]) * Gf::HALF;
            let grad = (tz[r + 1] - tz[r]) / dy;
            let ring = Gf::TWO * pi * grid.radius_m * c * column_kg_m2;
            let eps = -f_edge[r] * grad / (t * ring);
            let beta = Gf::TWO * omega * c / grid.radius_m;
            if eps <= Gf::ZERO || beta <= Gf::ZERO {
                return Gf::ZERO;
            }
            c_law * (three_fifths * eps.ln() - four_fifths * beta.ln()).exp()
        })
        .collect()
}

/// A row's value: the mean of its two edges (the polar rows their one edge).
fn edges_to_rows(edges: &[Gf], rows: usize) -> Vec<Gf> {
    (0..rows)
        .map(
            |r| match (r.checked_sub(1).and_then(|k| edges.get(k)), edges.get(r)) {
                (Some(&a), Some(&b)) => (a + b) * Gf::HALF,
                (Some(&a), None) | (None, Some(&a)) => a,
                (None, None) => Gf::ZERO,
            },
        )
        .collect()
}

/// ★ THE SURFACE STRESS OF THE EDDIES' MOMENTUM-FLUX CONVERGENCE, per row (the owner's ruling B243, "Two more laws on bench"):
/// the kinematic drag `C_D·|U|·u` (m²/s², westerly positive) the eddies' vertically integrated momentum-flux convergence holds,
/// `−∂_y∫u'v'dz`. By the quasi-geostrophic Taylor identity `v'q' = −∂_y(u'v') + ∂_z(f·v'b'/N²)` (Edmon, Hoskins & McIntyre
/// 1980) integrated over the column, it is the column's eddy PV flux with the surface's heat flux (Bretherton's sheet); under
/// Green 1970's down-gradient closure `v'q' = −K·∂_y q̄`, `v'b' = −K·∂_y b̄` with ONE transfer coefficient `K` through the
/// troposphere of depth `H` (the tropopause's sharp PV gradient not mixed), on a β-plane (the relative vorticity's curvature
/// neglected) and the thermal wind's shear constant with height:
///
/// `drag = K·(f²·Λ/N² − β·H)`, `Λ = ∂_z ū = −(g/(f·T))·∂T/∂y`,
///
/// westerly where the column is supercritical (`ξ = f²Λ/(β·N²·H) > 1`, Phillips's criterion) and easterly where it is not —
/// the eddies' momentum converging into the baroclinic zone and diverging over the subtropics. `K` is the robust law's `D_e`
/// (Lapeyre & Held 2003's eq. 11 is the lower layer's PV diffusivity, [`robust_edges`]); `N` and `H` the column's
/// ([`column_stability`]); `f` signed, so a reversed gradient (a warm pole) gives an easterly shear and an easterly stress.
#[must_use]
pub fn eddy_momentum_rows(
    grid: &ClimateGrid,
    words: &BalanceWords,
    omega: Gf,
    tz: &[Gf],
    f_edge: &[Gf],
) -> Vec<Gf> {
    let rows = grid.rows;
    let pi = Gf::from_f64(std::f64::consts::PI);
    let dy = pi / Gf::from_i64(rows as i64) * grid.radius_m;
    let g = gravity_from(words);
    let k = robust_edges(grid, omega, tz, f_edge, words.column_kg_m2);
    let edges: Vec<Gf> = (0..rows.saturating_sub(1))
        .map(|r| {
            let s = (grid.sin_lat[r] + grid.sin_lat[r + 1]) * Gf::HALF;
            let c = (Gf::ONE - s * s).sqrt();
            let t = (tz[r] + tz[r + 1]) * Gf::HALF;
            let grad = (tz[r + 1] - tz[r]) / dy;
            let (n, depth) = column_stability(g, words.p_surf_pa, words.cp_j_kg_k, t);
            let f = Gf::TWO * omega * s;
            let beta = Gf::TWO * omega * c / grid.radius_m;
            // f²·Λ/N² with Λ = −(g/(f·T))·∂T/∂y: −f·g·∂T/∂y/(T·N²).
            let stretch = -f * g * grad / (t * n * n);
            k[r] * (stretch - beta * depth)
        })
        .collect();
    edges_to_rows(&edges, rows)
}

/// ★ THE CONVECTING TROPICS' BAND, the sine of its edge's latitude: the equatorial deformation radius
/// `φ_eq = √(c/(2Ω·a))`, `c = N·D/π` (Gill 1980, eq. 2.1), `N² = (g/T)·(g/c_p − Γ)` at the equator's temperature `t_k` with
/// the body's own lapse rate `Γ` ([`crate::climate::LAPSE_MOIST_SHARE`] of the dry adiabat), and `D` the height where the
/// pressure falls to [`TROPOPAUSE_PA`] along that lapse, `D = (T/Γ)·(1 − (p_tp/p_s)^{R·Γ/g})`. Air no thicker than the
/// tropopause's pressure has no troposphere to spread a temperature: the band is the equator's row alone (a sine of
/// nought); a band past the pole is the whole globe.
pub(crate) fn tropics_band_sin(words: &BalanceWords, omega: Gf, radius_m: Gf, t_k: Gf) -> Gf {
    let p_tp = Gf::from_f64(TROPOPAUSE_PA);
    if words.p_surf_pa <= p_tp || omega <= Gf::ZERO {
        return Gf::ZERO;
    }
    let (n, depth) = column_stability(gravity_from(words), words.p_surf_pa, words.cp_j_kg_k, t_k);
    let c = n * depth / Gf::from_f64(std::f64::consts::PI);
    let phi = (c / (Gf::TWO * omega * radius_m)).sqrt();
    if phi >= Gf::from_f64(std::f64::consts::FRAC_PI_2) {
        Gf::ONE
    } else {
        super::grid::cos_series(Gf::from_f64(std::f64::consts::FRAC_PI_2) - phi)
    }
}

/// ★ THE COLUMN'S STABILITY at `t_k`: the buoyancy frequency `N = √((g/T)·(g/c_p − Γ))` under the body's own lapse `Γ`
/// ([`crate::climate::LAPSE_MOIST_SHARE`] of the dry adiabat) and the troposphere's depth `D = (T/Γ)·(1 − (p_tp/p_s)^{R·Γ/g})`,
/// the height where the pressure falls to [`TROPOPAUSE_PA`] along that lapse; for air thicker than the tropopause's
/// pressure (`p_s` over it).
fn column_stability(g: Gf, p_surf_pa: Gf, cp_j_kg_k: Gf, t_k: Gf) -> (Gf, Gf) {
    let p_tp = Gf::from_f64(TROPOPAUSE_PA);
    let dry = g / cp_j_kg_k;
    let lapse = Gf::from_f64(crate::climate::LAPSE_MOIST_SHARE) * dry;
    let r_gas = cp_j_kg_k / Gf::from_f64(3.5);
    let depth = t_k / lapse * (Gf::ONE - ((p_tp / p_surf_pa).ln() * r_gas * lapse / g).exp());
    let n = (g / t_k * (dry - lapse)).sqrt();
    (n, depth)
}

/// ★ THE SYNOPTIC SCALE (ruling B159): the deformation radius at 45° of the body's mean air, metres — the size of the
/// mid-latitude weather systems, which Wood & Field (2011, J. Climate 24, §3d) take to set the break of the cloud sizes'
/// power law (their `L*` about 2 000 km in Earth's mid-latitudes against a Rossby radius of about 1 000 km). The f-plane's
/// `N·D/|f|` (Gill 1982) or, where it is the smaller, the equatorial β-plane's `√(N·D/β)` (Matsuno 1966), with the column's
/// stability ([`column_stability`]) at `t_k` and `f = β·a = 2Ω·sin 45°`. `None` for air no thicker than the tropopause's
/// pressure or a body that does not turn.
#[must_use]
pub fn synoptic_radius_m(
    gravity_mps2: Gf,
    p_surf_pa: Gf,
    cp_j_kg_k: Gf,
    t_k: Gf,
    omega: Gf,
    radius_m: Gf,
) -> Option<Gf> {
    if p_surf_pa <= Gf::from_f64(TROPOPAUSE_PA) || omega <= Gf::ZERO || t_k <= Gf::ZERO {
        return None;
    }
    let (n, depth) = column_stability(gravity_mps2, p_surf_pa, cp_j_kg_k, t_k);
    let f = Gf::TWO * omega * Gf::HALF.sqrt();
    let nd = n * depth;
    Some((nd / f).lesser((nd * radius_m / f).sqrt()))
}

/// ★ THE SYNOPTIC SCALE OF A BODY'S BALANCE: [`synoptic_radius_m`] on its balance's words at its mean surface temperature,
/// turning at `omega`.
#[must_use]
pub fn synoptic_radius_of(words: &BalanceWords, omega: Gf, radius_m: Gf) -> Option<Gf> {
    synoptic_radius_m(
        gravity_from(words),
        words.p_surf_pa,
        words.cp_j_kg_k,
        words.t_mean_k,
        omega,
        radius_m,
    )
}

/// ★ EARTH'S SYNOPTIC SCALE by the same law on Earth's own words (its gravity, sea-level pressure, air of molar mass
/// 28.97 g/mol, mean surface temperature, spin and radius) — the calibration body of the cloud sizes' break (ruling B159).
#[must_use]
pub fn earth_synoptic_radius_m() -> Gf {
    let mu = Gf::from_f64(EARTH_AIR_KG_MOL);
    synoptic_radius_m(
        Gf::from_f64(crate::belts::EARTH_GRAVITY_M_S2),
        Gf::from_f64(crate::climate::EARTH_P_SURF_PA),
        Gf::from_f64(3.5) * Gf::from_f64(crate::climate::GAS_CONSTANT_J_MOL_K) / mu,
        Gf::from_f64(crate::climate::EARTH_MEAN_SURFACE_K),
        Gf::from_f64(EARTH_SPIN_RAD_S),
        Gf::from_f64(EARTH_RADIUS_M),
    )
    .unwrap_or(Gf::ZERO)
}

/// Earth's air's mean molar mass, kg/mol.
pub const EARTH_AIR_KG_MOL: f64 = 0.028_97;

/// The surface gravity, m/s², from the balance's column and pressure (`g = p_s/(p_s/g)`).
fn gravity_from(words: &BalanceWords) -> Gf {
    words.p_surf_pa / words.column_kg_m2
}

/// The gas's `R·T/μ` at temperature `t`, J/kg: `c_p·T/3.5` for the diatomic air the balance reads.
fn rd_t(words: &BalanceWords, t: Gf) -> Gf {
    words.cp_j_kg_k * t / Gf::from_f64(3.5)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seasons::balance::tests::aquaplanet;
    use crate::seasons::balance::{mean_sun, periodic_year};

    /// ★ THE SYNOPTIC SCALE (ruling B159) on Earth's words: the f-plane's radius at 45°, about 1 600 km with the 0.1 bar's
    /// depth (a reading); a third of the spin on a wide body triples it, on a narrow one the β-plane's form holds and it
    /// grows by √3; thin air and a still body have none.
    #[test]
    fn the_synoptic_scale_grows_as_the_spin_slows() {
        let earth = earth_synoptic_radius_m().to_f64();
        assert!((1.2e6..2.0e6).contains(&earth), "{earth}");
        let at = |omega: f64, radius: f64| {
            synoptic_radius_m(
                Gf::from_f64(9.81),
                Gf::from_f64(101_325.0),
                Gf::from_f64(1_004.5),
                Gf::from_f64(288.0),
                Gf::from_f64(omega),
                Gf::from_f64(radius),
            )
            .map(Gf::to_f64)
        };
        let wide = |omega| at(omega, 1.0e9).expect("air");
        assert!((wide(EARTH_SPIN_RAD_S / 3.0) / wide(EARTH_SPIN_RAD_S) - 3.0).abs() < 1.0e-9);
        let narrow = |omega| at(omega, 1.0e5).expect("air");
        let ratio = narrow(EARTH_SPIN_RAD_S / 3.0) / narrow(EARTH_SPIN_RAD_S);
        assert!((ratio - 3f64.sqrt()).abs() < 1.0e-9, "{ratio}");
        assert_eq!(at(0.0, EARTH_RADIUS_M), None);
        let thin = synoptic_radius_m(
            Gf::from_f64(9.81),
            Gf::from_f64(5_000.0),
            Gf::from_f64(1_004.5),
            Gf::from_f64(288.0),
            Gf::from_f64(EARTH_SPIN_RAD_S),
            Gf::from_f64(EARTH_RADIUS_M),
        );
        assert_eq!(thin, None);
    }

    /// ★ THE WINDS OF AN AQUAPLANET WITH NO TILT, at its equinox: the rain belt at the equator, the trades from the east
    /// at 15° and blowing toward the equator, the westerlies at 50°, and the calm at the cells' 30° edge.
    #[test]
    fn the_aquaplanets_winds_stand_where_earths_do() {
        let (grid, bw, sun, surface, words) = aquaplanet(36, 1_024);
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
        let steps = p.year.t.len();
        let st = steps / 4;
        let prev = st - 1;
        let dt = bw.year_s / Gf::from_i64(steps as i64);
        let g: Vec<Gf> = (0..grid.len())
            .map(|i| surface.capacity[i] * (p.year.t[st][i] - p.year.t[prev][i]) / dt)
            .collect();
        let a_olr = mean_sun(&grid, &sun) * bw.kept - bw.b_w_m2_k * bw.t_mean_k;
        let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
            / Gf::from_i64(i64::from(words.day_s.expect("a day")));
        let w = winds(
            &grid,
            &bw,
            omega,
            StepFields {
                t: &p.year.t[st],
                kept: &p.year.kept[st],
                g_store: &g,
                rh: &surface.rh,
                a_olr,
                departures: false,
                exact_crossing: false,
                both_branches: false,
                eddy_law: false,
                eddy_belts: false,
                eddy_robust: false,
                eddy_momentum: false,
                lower_mixed: false,
            },
        );
        assert!(
            w.rising_sin_lat.abs().to_f64() < 0.1,
            "{}",
            w.rising_sin_lat.to_f64()
        );
        let at = |lat: f64| {
            let r = ((lat + 90.0) / 180.0 * grid.rows as f64) as usize;
            let i = r * grid.cols;
            (w.east[i].to_f64(), w.north[i].to_f64())
        };
        let (u15, v15) = at(15.0);
        assert!(u15 < -1.0, "the trades at 15° N: {u15}");
        assert!(v15 < 0.0, "toward the equator: {v15}");
        let (u50, _) = at(50.0);
        assert!(u50 > 1.0, "the westerlies at 50° N: {u50}");
        let (u_s15, v_s15) = at(-15.0);
        assert!(u_s15 < -1.0);
        assert!(v_s15 > 0.0);
        assert_eq!(w.cell_share.len(), grid.rows);
    }

    /// ★ THE CONVECTING TROPICS' BAND by the body's own air and spin: Earth's air at Earth's spin gives a tropopause near
    /// 16 km, a gravest wave near 53 m/s and a band near 14°; a third of the spin widens it by √3; air thinner than the
    /// tropopause's pressure keeps the equator's row alone; a body spinning slowly enough has one band over the globe.
    #[test]
    fn the_tropics_band_follows_the_air_and_the_spin() {
        let (grid, bw, _, _, _) = aquaplanet(36, 1_024);
        let earth = Gf::from_f64(7.292e-5);
        let t = Gf::from_f64(300.0);
        // Earth's band between 12° and 16° (their sines 0.2079 and 0.2756).
        let e = tropics_band_sin(&bw, earth, grid.radius_m, t).to_f64();
        assert!((0.2079..0.2756).contains(&e), "Earth's band's sine {e}");
        // A third of the spin: the angle √3 times as wide (the sines' ratio within 0.1 of it at these small angles).
        let slow = tropics_band_sin(&bw, earth / Gf::from_i64(3), grid.radius_m, t).to_f64();
        assert!(
            (slow / e - 3f64.sqrt()).abs() < 0.1,
            "a third of the spin: {slow} against {e}"
        );
        let thin = BalanceWords {
            p_surf_pa: Gf::from_f64(TROPOPAUSE_PA),
            ..bw
        };
        assert_eq!(tropics_band_sin(&thin, earth, grid.radius_m, t), Gf::ZERO);
        assert_eq!(tropics_band_sin(&bw, Gf::ZERO, grid.radius_m, t), Gf::ZERO);
        assert_eq!(
            tropics_band_sin(&bw, earth / Gf::from_i64(10_000), grid.radius_m, t),
            Gf::ONE
        );
    }

    /// ★ THE EDDIES' SHARE BY LAW (ruling B240, W-A): an even temperature drives no eddies anywhere; a winter's gradient (80 K
    /// from the equator to the pole as `sin²φ`, ~1.3 × 10⁻⁵ K/m at 45°) makes the middle latitudes supercritical and leaves
    /// the deep tropics, where
    /// `f` is small and `β` large, below Stone's criticality (nought, the law's own threshold); a third of the spin leaves
    /// the threshold where it stands (`f/β = a·tan φ`: Stone's `ξ` holds no spin) and, past it, multiplies the diffusivity
    /// by nine (`β⁻²`: slower spin, larger eddies).
    #[test]
    fn the_eddies_share_is_nought_below_criticality_and_grows_past_it() {
        let (grid, bw, _, _, _) = aquaplanet(36, 1_024);
        let earth = Gf::from_f64(7.292e-5);
        let even = vec![Gf::from_f64(288.0); grid.rows];
        assert!(
            eddy_rows(&grid, &bw, earth, &even)
                .iter()
                .all(|&e| e == Gf::ZERO)
        );
        let tz: Vec<Gf> = grid
            .sin_lat
            .iter()
            .map(|&s| Gf::from_f64(300.0) - Gf::from_f64(80.0) * s * s)
            .collect();
        let e = eddy_rows(&grid, &bw, earth, &tz);
        // The row holding a latitude: the rows are even in latitude from the south pole.
        let row = |lat: f64| ((lat + 90.0) * grid.rows as f64 / 180.0) as usize;
        assert_eq!(e[row(2.5)], Gf::ZERO, "the deep tropics are subcritical");
        assert!(e[row(47.5)] > Gf::ZERO, "the middle latitudes carry eddies");
        let (north, south) = (e[row(47.5)].to_f64(), e[row(-47.5)].to_f64());
        assert!(
            (north - south).abs() < 1.0e-9 * north,
            "the hemispheres alike: {north} {south}"
        );
        let slow = eddy_rows(&grid, &bw, earth / Gf::from_i64(3), &tz);
        let first = |v: &[Gf]| {
            (row(0.0)..grid.rows)
                .find(|&r| v[r] > Gf::ZERO)
                .expect("a supercritical row")
        };
        assert_eq!(first(&slow), first(&e), "the threshold holds no spin");
        let r = row(47.5);
        let ratio = (slow[r] / e[r]).to_f64();
        assert!((ratio - 9.0).abs() < 1.0e-6, "β⁻²: {ratio}");
    }

    /// ★ THE ROBUST FORM (Lapeyre & Held 2003 eq. 11 on the heat engine's work): no transport or an even temperature makes
    /// no eddies; a transport down the gradient makes them everywhere it works, with no threshold; a transport UP the
    /// gradient does no work and makes none; a third of the spin multiplies the diffusivity by `3^{4/5}` (`β^{-4/5}`) and
    /// twice the transport by `2^{3/5}` (`ε^{3/5}`).
    #[test]
    fn the_robust_eddies_follow_the_heat_engines_work() {
        let (grid, bw, _, _, _) = aquaplanet(36, 1_024);
        let earth = Gf::from_f64(7.292e-5);
        let tz: Vec<Gf> = grid
            .sin_lat
            .iter()
            .map(|&s| Gf::from_f64(300.0) - Gf::from_f64(80.0) * s * s)
            .collect();
        // Five petawatts poleward in each hemisphere, as `sin 2φ` (northward in the north, southward in the south).
        let poleward: Vec<Gf> = (0..grid.rows)
            .map(|r| {
                let s = (grid.sin_lat[r] + grid.sin_lat.get(r + 1).copied().unwrap_or(Gf::ONE))
                    * Gf::HALF;
                Gf::from_f64(5.0e15) * Gf::TWO * s * (Gf::ONE - s * s).sqrt()
            })
            .collect();
        let none = vec![Gf::ZERO; grid.rows];
        let even = vec![Gf::from_f64(288.0); grid.rows];
        assert!(
            eddy_rows_robust(&grid, &bw, earth, &tz, &none)
                .iter()
                .all(|&e| e == Gf::ZERO)
        );
        assert!(
            eddy_rows_robust(&grid, &bw, earth, &even, &poleward)
                .iter()
                .all(|&e| e == Gf::ZERO)
        );
        let e = eddy_rows_robust(&grid, &bw, earth, &tz, &poleward);
        let row = |lat: f64| ((lat + 90.0) * grid.rows as f64 / 180.0) as usize;
        assert!(e[row(7.5)] > Gf::ZERO, "no threshold: the tropics too");
        assert!(
            e[row(47.5)] > e[row(7.5)],
            "more where the gradient is steep"
        );
        let (north, south) = (e[row(47.5)].to_f64(), e[row(-47.5)].to_f64());
        assert!((north - south).abs() < 1.0e-9 * north, "{north} {south}");
        let equatorward: Vec<Gf> = poleward.iter().map(|&f| -f).collect();
        assert!(
            eddy_rows_robust(&grid, &bw, earth, &tz, &equatorward)
                .iter()
                .all(|&x| x == Gf::ZERO),
            "up the gradient: no work"
        );
        let r = row(47.5);
        let slow = eddy_rows_robust(&grid, &bw, earth / Gf::from_i64(3), &tz, &poleward);
        let spin = (slow[r] / e[r]).to_f64();
        let three = Gf::from_i64(3).powf(Gf::from_f64(0.8)).to_f64();
        assert!((spin - three).abs() < 1.0e-9, "β^(-4/5): {spin}");
        let twice: Vec<Gf> = poleward.iter().map(|&f| f * Gf::TWO).collect();
        let more = eddy_rows_robust(&grid, &bw, earth, &tz, &twice);
        let work = (more[r] / e[r]).to_f64();
        let two = Gf::TWO.powf(Gf::from_f64(0.6)).to_f64();
        assert!((work - two).abs() < 1.0e-9, "ε^(3/5): {work}");
    }

    /// ★ THE EDDIES' MOMENTUM-FLUX STRESS (B243 (1), Green 1970's closure on the Taylor identity): no eddies make no stress; a
    /// winter's gradient makes the middle latitudes supercritical (westerly) and the subtropics subcritical (easterly, the
    /// momentum flux diverging there), alike in both hemispheres; a warm pole (an easterly shear) makes the stress easterly.
    #[test]
    fn the_momentum_stress_is_westerly_where_supercritical() {
        let (grid, bw, _, _, _) = aquaplanet(36, 1_024);
        let earth = Gf::from_f64(7.292e-5);
        let edge_sin = |r: usize| {
            (grid.sin_lat[r] + grid.sin_lat.get(r + 1).copied().unwrap_or(Gf::ONE)) * Gf::HALF
        };
        let poleward: Vec<Gf> = (0..grid.rows)
            .map(|r| {
                let s = edge_sin(r);
                Gf::from_f64(5.0e15) * Gf::TWO * s * (Gf::ONE - s * s).sqrt()
            })
            .collect();
        let tz: Vec<Gf> = grid
            .sin_lat
            .iter()
            .map(|&s| Gf::from_f64(300.0) - Gf::from_f64(80.0) * s * s)
            .collect();
        let even = vec![Gf::from_f64(288.0); grid.rows];
        assert!(
            eddy_momentum_rows(&grid, &bw, earth, &even, &poleward)
                .iter()
                .all(|&x| x == Gf::ZERO)
        );
        let m = eddy_momentum_rows(&grid, &bw, earth, &tz, &poleward);
        let row = |lat: f64| ((lat + 90.0) * grid.rows as f64 / 180.0) as usize;
        assert!(
            m[row(47.5)] > Gf::ZERO,
            "westerly at 47.5°: {}",
            m[row(47.5)].to_f64()
        );
        assert!(
            m[row(17.5)] < Gf::ZERO,
            "easterly at 17.5°: {}",
            m[row(17.5)].to_f64()
        );
        let (north, south) = (m[row(47.5)].to_f64(), m[row(-47.5)].to_f64());
        assert!(
            (north - south).abs() < 1.0e-9 * north.abs(),
            "{north} {south}"
        );
        // A warm pole: the heat runs toward the equator, down its own gradient, under an easterly shear.
        let warm_pole: Vec<Gf> = grid
            .sin_lat
            .iter()
            .map(|&s| Gf::from_f64(220.0) + Gf::from_f64(80.0) * s * s)
            .collect();
        let equatorward: Vec<Gf> = poleward.iter().map(|&f| -f).collect();
        let w = eddy_momentum_rows(&grid, &bw, earth, &warm_pole, &equatorward);
        assert!(
            w[row(47.5)] < Gf::ZERO,
            "easterly under a warm pole: {}",
            w[row(47.5)].to_f64()
        );
    }
}
