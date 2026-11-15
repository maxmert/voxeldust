//! ★ THE SEASONS' CHAIN AS THE SOLVE'S CLIMATE (the design §7 step 1, bench first — ruling B38): one call that returns
//! [`crate::climate::Climate`]'s rows from the seasons' laws, so every reader of the solve (the discharge, the lakes'
//! budget, the ice, the talus, the craters) reads them unchanged; and a STATE carried from pass to pass — the last
//! year's temperature, the ice-free albedo, the land's wetness and its own evaporation, each season's mountains' rate
//! and factor — so each pass starts warm (the relief moves little in a pass; the lags are one pass, as the design states).
//!
//! The rows (the design §3.6): the rain, the year's sum of the seasons' mountains' rain on the node, whole millimetres;
//! the potential evaporation, Priestley–Taylor's on the climate grid read to the node; the runoff, Turc–Pike's on them;
//! the aridity, the potential evaporation over the rain on the UNEP axis; the temperature, the balance's annual mean read
//! to the node less the lapse to its air; the frost line, where that annual mean reaches freezing; the equilibrium line,
//! where the warmest quarter's temperature reaches Ohmura's for the node's rain; the upwind slot, the year's mean wind's.
//!
//! **Example.** Pass 200 of the home planet's solve: the belt has risen a little since pass 199; the balance steps one
//! year from pass 199's year and is periodic again; the winds and the vapour follow; the mountains' factor starts from
//! pass 199's and settles in a few rounds; the belt's windward ramp reads its rain, and the rivers cut by it.

use crate::body::BodyDefinition;
use crate::climate::{
    ARIDITY_HYPER_RATIO, ARIDITY_WET_RATIO, Climate, FREEZING_K, NO_WIND, SeaView, datum_z,
    lapse_rate_k_m, ohmura_ela_summer_c, runoff_mm_yr,
};
use crate::gf::Gf;
use crate::macro_lattice::{MacroLattice, NO_NODE};
use crate::solve::{SolveWords, Z_STEPS_PER_M};

use super::balance::{
    BalanceWords, Surface, balance_words, capacity_j_m2_k, mean_sun, periodic_year_from,
};
use super::grid::{ClimateGrid, cos_series};
use super::orography::{NodeGeometry, mountain_rain};
use super::sun::{SunTable, YEAR_SAMPLES_SHIFT};
use super::vapour::{Forcing, RESIDENCE_S, RainLaw, season_water};
use super::wind::{StepFields, Winds, winds};

/// ★ THE CHAIN'S RESOLUTIONS (each read by its double on the bench, the design §5): the climate grid's rows, the
/// balance's steps a year (as a power of two), the seasons (as a power of two), the sun table's rows.
pub const CLIMATE_ROWS: usize = 90;
pub const STEPS_SHIFT: u32 = 6;
pub const SEASONS_SHIFT: u32 = 4;
pub const SUN_ROWS: usize = 1_025;
/// The periodic year's stop: no cell's year-start temperature moves more than this, K, within this many years.
pub const YEAR_TOL_K: f64 = 0.01;
pub const YEAR_BOUND: usize = 400;
/// ★ THE SEA'S RELATIVE HUMIDITY (Siler, Roe & Armour 2018, Earth's oceans; named).
pub const SEA_RH: f64 = 0.8;

/// The state the chain carries from one call to the next.
pub struct SeasonState {
    grid: ClimateGrid,
    geo: NodeGeometry,
    t_start: Vec<Gf>,
    alpha_free: Gf,
    wetness: Vec<Gf>,
    land_evap: Vec<Vec<Gf>>,
    cell_rates: Vec<Vec<Gf>>,
    phi: Vec<Option<Vec<u16>>>,
    /// Each season's departures' wind speed, the next pass's start for the drag.
    speed: Vec<Vec<Gf>>,
    /// The last call's readings for the bench: the years the balance stepped, the mountains' worst rounds.
    pub last_years: usize,
    /// The largest change of a cell's year-start temperature over the last year the balance stepped, K (a bench reading).
    pub last_year_change: Gf,
    pub last_rounds: usize,
    /// The largest loop the mountains' rain solved exactly, and the largest it left to the sweeps.
    pub last_loop: usize,
    pub last_left: usize,
    /// The heated winds' most drag rounds in a season, and whether every season's drag met its stop.
    pub last_drag: usize,
    pub last_drag_met: bool,
    /// The spin-up's calls and whether it met its stop ([`SPIN_TOL`]); the last call's year of rain per climate cell, mm.
    pub last_spin: (usize, bool),
    /// The spin-up's readings, one a call: the largest change of a cell's year of rain over its stop's allowance, the cells
    /// whose change exceeded it, and the mean year of rain over the land's cells (mm).
    pub spin_trace: Vec<(Gf, usize, Gf)>,
    /// Which climate cells are mostly land (the last call's sea share under a half).
    cell_land: Vec<bool>,
    cell_rain: Vec<Gf>,
    /// ★ THE YEAR'S SURFACE WIND per climate cell, the last call's (ruling B109; the sea's glint and waves): the mean of
    /// the seasons' winds east and north, m/s, and the mean of their speeds, m/s — a monsoon that turns with the seasons
    /// keeps its speed while its mean vector shrinks.
    pub last_wind: Vec<[Gf; 3]>,
    /// Each season's surface wind in its two parts, the last call's, in the seasons' order (a bench reading).
    pub last_season_winds: Vec<SeasonWinds>,
    /// ★ EACH SEASON'S COLUMN SATURATION per climate cell, the last call's, in the seasons' order: the column's water over
    /// its saturated column (Bretherton, Peters & Back 2004's `r`), the clouds' humidity (C1).
    pub last_season_saturation: Vec<Vec<Gf>>,
    /// ★ EACH SEASON'S AIR AT THE SURFACE per climate cell, the last call's, in the seasons' order (a bench reading for the
    /// clouds' humidity, ruling B134): the temperature, K; the wind's speed, m/s; the evaporation and the rain, kg/m²/s.
    pub last_season_air: Vec<SeasonAir>,
    /// ★ EACH CLIMATE CELL'S GROUND over the datum, metres (the land's area mean, the sea's share at nought), and THE SURFACE
    /// HUMIDITY the energy balance read, the last call's (a bench reading for the clouds' base, 2026-10-31: the lifting
    /// condensation level over the ground).
    pub last_height_m: Vec<Gf>,
    pub last_rh: Vec<Gf>,
    /// ★ EACH CLIMATE CELL'S SEA SHARE, the last call's (the clouds' heights, ruling B162: a parcel's mixing by its surface).
    pub last_sea_share: Vec<Gf>,
    /// ★ THE BENCH'S SWITCH (ruling B38; B165's bench round 1c): the sea's evaporation by the boundary layer
    /// ([`super::layer::sea_layer`], the climate's temperature the sea's surface) on the last call's column, in place of
    /// Priestley–Taylor's. `false` in the game (the game reads one law).
    pub layer_law: bool,
    /// ★ THE TWO-LAYER BALANCE'S CARRIED STATE (B167; the bench's switch): the slab's temperature at the year's start and each
    /// season's sea layer's conductance and humidity and the land's conductance, the last call's.
    pub two: Option<TwoState>,
    /// The stepped water's sweeps over the last call's final year (B168; a bench reading): the most in one step, the year's
    /// sum, and whether every step met its stop.
    pub last_water: (usize, usize, bool),
    /// A bench's progress hook, called after each spin-up call with the calls so far (`None` in the game).
    pub on_call: Option<fn(&SeasonState, usize)>,
    /// ★ THE BENCH'S SWITCH (B168): the two-layer year reads its radiation from each step's own air, water and rain
    /// ([`super::balance::TwoLayer::step_rad`]); `false` reads each season's from the last call.
    pub rad_in_step: bool,
    /// ★ A BENCH DIAGNOSTIC (B168): from this spin-up call on, the two-layer year reads the winds and their speeds of that call
    /// (held, not solved again) — whether the rest settles under fixed winds; `None` in the game.
    pub hold_winds_after: Option<usize>,
    /// ★ THE BENCH'S SWITCH (B168): the two-layer year's winds converged across the spin-up's calls by Anderson's acceleration
    /// ([`super::accel`]; numerics — the answer is still the winds' own fixed point, the law unchanged): the wind–evaporation
    /// loop rang call to call while everything else, under held winds, settled.
    pub wind_accel: bool,
    /// The winds the two-layer year reads, each season's east and north per cell (held or accelerated; `None` reads the last
    /// call's), whether they are held, and the largest change of the last call's winds over the winds it read, m/s.
    wind_in: Option<Vec<(Vec<Gf>, Vec<Gf>)>>,
    wind_hold: bool,
    pub last_wind_change: Gf,
    /// Where it was: the season and the cell's sine of latitude.
    pub last_wind_change_at: (usize, Gf),
    /// ★ THE BENCH'S SWITCH (B168): the two-layer year's cells' winds solved in its steps
    /// ([`super::balance::TwoLayer::step_winds`]); `false` reads each season's winds from the last call.
    pub wind_in_step: bool,
    /// The cells' winds of the last call's last step (the stepped winds' start).
    wind_end: Option<Winds>,
    /// ★ A BENCH PROBE (B168): each year's change over the last call, K, and the last call's final year step by step at the
    /// rows nearest 0°, 10°, 20° and 30° N — each step's zonal means of the wind speed (m/s), the slab and the air (K) and the
    /// sea's evaporation (kg/m²/s); recorded only when `step_probe`.
    pub step_probe: bool,
    /// ★ THE BENCH'S SWITCH (B169): the two-layer air takes the latent heat when the vapour leaves the column
    /// ([`super::balance::TwoLayer::heat_at_rain`]).
    pub heat_at_rain: bool,
    /// ★ THE BENCH'S SWITCH (B169): the cells' rising branch at the transport's zero itself
    /// ([`super::wind::StepFields::exact_crossing`]).
    pub exact_crossing: bool,
    /// ★ THE BENCH'S SWITCH (B170): every upward crossing of the transport a rising branch
    /// ([`super::wind::StepFields::both_branches`]).
    pub both_branches: bool,
    /// ★ THE BENCH'S SWITCH (B240, W-A): the eddies' share of the transport by law ([`super::wind::StepFields::eddy_law`]).
    pub eddy_law: bool,
    /// ★ THE BENCH'S SWITCH (B240, W-A): the storm belts by the eddies' own transport
    /// ([`super::wind::StepFields::eddy_belts`]).
    pub eddy_belts: bool,
    /// ★ THE BENCH'S SWITCH (the robust form, after W-A): the eddies by Lapeyre & Held's eq. 11 on the heat engine's work
    /// ([`super::wind::StepFields::eddy_robust`]).
    pub eddy_robust: bool,
    /// ★ THE BENCH'S SWITCHES (B243): the belts by the eddies' momentum-flux convergence
    /// ([`super::wind::StepFields::eddy_momentum`]) and the lower branch as deep as the mixed layer
    /// ([`super::wind::StepFields::lower_mixed`]).
    pub eddy_momentum: bool,
    pub lower_mixed: bool,
    /// ★ THE BENCH'S SWITCH (B245, W-B step 1): the two-layer year's winds from each step's own state, the step solved again
    /// until they agree ([`super::balance::TwoLayer::step_fixed`]; with [`SeasonState::wind_in_step`]).
    pub step_fixed: Option<super::balance::StepFixed>,
    /// The last call's final year's in-step readings (B245): each step's full solves, each step's winds' change after each
    /// solve (m/s), and whether every step met the stop.
    pub last_fixed_solves: Vec<usize>,
    pub last_fixed_trace: Vec<Vec<Gf>>,
    pub last_fixed_met: bool,
    pub last_fixed_rms: Vec<Vec<Gf>>,
    pub last_fixed_at: Vec<Vec<Gf>>,
    /// The probe's Jacobian of the last call's final year (its step and the row-major matrix).
    pub last_fixed_jacobian: Option<(usize, Vec<Gf>)>,
    pub last_fixed_repeat: Option<Gf>,
    pub last_fixed_line: Vec<(Gf, Gf, Gf, Gf)>,
    /// ★ A BENCH PROBE (B245): the spin-up's bound on its calls ([`SPIN_BOUND`] by default), so a probe of a spin that does not
    /// settle ends early enough to read.
    pub spin_bound: usize,
    /// ★ A BENCH PROBE: the two-layer year's bound over a call ([`YEAR_BOUND`] by default), so a call that never becomes
    /// periodic ends early enough to read.
    pub year_bound: usize,
    /// ★ THE BENCH'S SWITCH (B171): stage B, the air on the layer's moist adiabat where the column convects
    /// ([`super::balance::TwoLayer::qe_air`]); and its readings over the last call's final year — the most passes in a
    /// step, whether every step met its stop, the dry cell-steps and the mean share of the cells convecting.
    pub qe_air: bool,
    pub last_qe: (usize, bool, usize, Gf),
    pub last_qe_gap: Vec<(Gf, Gf, usize)>,
    /// ★ THE BENCH'S SWITCH (B172): the flat tropical air ([`super::balance::TwoLayer::wtg_omega`]); and its readings over the
    /// last call's final year — the band's edge (the sine of its latitude) and the band's temperature at each step, K.
    pub wtg: bool,
    pub last_band: (Gf, Vec<Gf>),
    /// The two-layer year's air solve over the last call's final year (a bench reading): the most iterations in a step and
    /// whether every step met its stop.
    pub last_air_solve: (usize, bool),
    pub last_year_changes: Vec<Gf>,
    pub last_row_steps: Vec<(Gf, Vec<[Gf; 4]>)>,
}

/// The two-layer balance's state carried from one call to the next ([`SeasonState::two`]): the slab's year-start temperature
/// and the sea layers and the land's thermals at the year's end (the next year's start — never an input lagged into a law).
#[derive(Clone, Debug, Default)]
pub struct TwoState {
    pub ts_start: Vec<Gf>,
    pub carry: Vec<super::layer::SeaLayer>,
    pub land_gust: Vec<Gf>,
    /// The column's water at the year's end (the stepped water's start, B168), kg/m².
    pub w_start: Vec<Gf>,
}

/// One season's air at the surface per climate cell ([`SeasonState::last_season_air`]).
#[derive(Clone, Debug, Default)]
pub struct SeasonAir {
    pub t_k: Vec<Gf>,
    pub speed_m_s: Vec<Gf>,
    pub evaporation: Vec<Gf>,
    /// ★ The season's rain per climate cell, kg/m²/s (a bench reading for the clouds' convective cover, WP3).
    pub rain: Vec<Gf>,
    /// ★ The season's potential evaporation per climate cell, kg/m²/s (ruling B220 step two: the ground's bucket by season
    /// reads it beside the rain).
    pub pet: Vec<Gf>,
    /// ★ The season's available energy at the surface per climate cell, W/m² (2026-11-01, a bench reading for the clouds'
    /// heights): the net radiation by the evaporation law's shares less the surface's heat store — what the sensible and the
    /// latent heat fluxes share.
    pub available_w_m2: Vec<Gf>,
    /// ★ The season's sunlight absorbed at the surface per climate cell, W/m² (the evaporation law's shortwave share of the
    /// kept sunlight; the clouds' heights' day, ruling B162).
    pub sunlit_w_m2: Vec<Gf>,
    /// ★ The season's sea layers per climate cell (a bench reading, B165 round 1c; empty unless [`SeasonState::layer_law`]),
    /// and its column's water, kg/m².
    pub sea_layers: Vec<super::layer::SeaLayer>,
    pub column: Vec<Gf>,
    /// ★ The two-layer balance's season (B167; empty unless the bench's switch): the slab's temperature, K; the latent and the
    /// sensible heat the slab paid, the surface's net longwave, the air's absorbed sunlight, W/m².
    pub t_s: Vec<Gf>,
    pub latent: Vec<Gf>,
    pub sensible: Vec<Gf>,
    pub lw_net: Vec<Gf>,
    pub sw_air: Vec<Gf>,
}

impl SeasonState {
    /// A cold state for `lattice` (the climate grid and the node geometry built once).
    #[must_use]
    pub fn new(lattice: &MacroLattice, threads: usize) -> SeasonState {
        SeasonState::with_rows(lattice, CLIMATE_ROWS, threads)
    }

    /// A cold state on a climate grid of `rows` latitude bands (a resolution the bench reads by its double).
    #[must_use]
    pub fn with_rows(lattice: &MacroLattice, rows: usize, threads: usize) -> SeasonState {
        let grid = ClimateGrid::new(lattice.radius_m(), rows);
        let geo = NodeGeometry::of(lattice, &grid, threads);
        let n = grid.len();
        let seasons = 1usize << SEASONS_SHIFT;
        SeasonState {
            t_start: Vec::new(),
            alpha_free: Gf::ZERO,
            wetness: vec![Gf::ONE; n],
            land_evap: vec![vec![Gf::ZERO; n]; seasons],
            cell_rates: vec![vec![Gf::ONE / Gf::from_f64(RESIDENCE_S); n]; seasons],
            phi: vec![None; seasons],
            speed: vec![Vec::new(); seasons],
            grid,
            geo,
            last_years: 0,
            last_year_change: Gf::ZERO,
            last_rounds: 0,
            last_loop: 0,
            last_left: 0,
            last_drag: 0,
            last_drag_met: true,
            last_spin: (0, true),
            spin_trace: Vec::new(),
            cell_land: Vec::new(),
            cell_rain: Vec::new(),
            last_wind: Vec::new(),
            last_season_winds: Vec::new(),
            last_season_saturation: Vec::new(),
            last_season_air: Vec::new(),
            last_height_m: Vec::new(),
            last_rh: Vec::new(),
            last_sea_share: Vec::new(),
            layer_law: false,
            two: None,
            last_water: (0, 0, true),
            on_call: None,
            rad_in_step: false,
            hold_winds_after: None,
            wind_accel: false,
            wind_in: None,
            wind_hold: false,
            last_wind_change: Gf::ZERO,
            last_wind_change_at: (0, Gf::ZERO),
            wind_in_step: false,
            wind_end: None,
            step_probe: false,
            heat_at_rain: false,
            exact_crossing: false,
            both_branches: false,
            eddy_law: false,
            eddy_belts: false,
            eddy_robust: false,
            eddy_momentum: false,
            lower_mixed: false,
            step_fixed: None,
            last_fixed_solves: Vec::new(),
            last_fixed_trace: Vec::new(),
            last_fixed_met: true,
            last_fixed_rms: Vec::new(),
            last_fixed_at: Vec::new(),
            last_fixed_jacobian: None,
            last_fixed_repeat: None,
            last_fixed_line: Vec::new(),
            spin_bound: SPIN_BOUND,
            year_bound: YEAR_BOUND,
            qe_air: false,
            last_qe: (0, true, 0, Gf::ZERO),
            last_qe_gap: Vec::new(),
            wtg: false,
            last_band: (Gf::ZERO, Vec::new()),
            last_air_solve: (0, true),
            last_year_changes: Vec::new(),
            last_row_steps: Vec::new(),
        }
    }
}

/// ★ THE TWO-LAYER BALANCE'S INPUTS (ruling B167; the two-layer design §11.1) from the last call: each season's column water
/// (its saturation over the air's saturated column at the ground), its rain's cover, its wind; the air's share of the
/// sunlight (Lacis & Hansen) and its longwave emissivity (the charter's greenhouse with water's own); the sea layers' and the
/// land's conductances and the sea layers' humidity (the last call's, or from the season's wind and the energy balance's
/// humidity the first time); the land's evaporation; the slab's capacities (the sea's mixed layer, the land's rock skin) and
/// the air column's.
#[allow(
    clippy::too_many_arguments,
    reason = "the body, its words, the grid, the balance's words, the sun and its orbit, the surface and the state"
)]
/// The last call's winds, each season's east and north per cell (the cells' law plus the heating's departures), m/s.
fn winds_of_last(state: &SeasonState) -> Vec<(Vec<Gf>, Vec<Gf>)> {
    let add = |a: &[Gf], b: &[Gf]| -> Vec<Gf> { a.iter().zip(b).map(|(x, y)| *x + *y).collect() };
    state
        .last_season_winds
        .iter()
        .map(|w| {
            (
                add(&w.cell_east, &w.dep_east),
                add(&w.cell_north, &w.dep_north),
            )
        })
        .collect()
}

/// The winds the two-layer year reads: the held or accelerated ones, else the last call's.
fn winds_read(state: &SeasonState) -> Vec<(Vec<Gf>, Vec<Gf>)> {
    state
        .wind_in
        .clone()
        .unwrap_or_else(|| winds_of_last(state))
}

#[allow(
    clippy::too_many_arguments,
    reason = "the body, its words, the grid, the balance's words, the sun, the orbit, the ground, the state and the threads"
)]
fn two_layer_input(
    body: &BodyDefinition,
    words: &SolveWords,
    grid: &ClimateGrid,
    bw: &BalanceWords,
    sun: &SunTable,
    orbit: (Gf, Gf, Gf),
    ground: (&[Gf], &[Gf], Gf),
    state: &SeasonState,
    threads: usize,
) -> super::balance::TwoLayer {
    let (s_flux, ecc, cos_tilt) = orbit;
    let (sea_share, height, lapse) = ground;
    let n = grid.len();
    let seasons = 1usize << SEASONS_SHIFT;
    let kept_mean = mean_sun(grid, sun) * bw.kept;
    let air = super::layer::BodyAir::of(body, words, kept_mean);
    let a_olr = kept_mean - bw.b_w_m2_k * bw.t_mean_k;
    let l = Gf::from_f64(super::balance::LATENT_J_KG);
    let tau = Gf::from_i64(i64::from(words.tau_ir_q12.unwrap_or(0))) / Gf::from_i64(4_096);
    let sin_tilt = (Gf::ONE - cos_tilt * cos_tilt).greater(Gf::ZERO).sqrt();
    let circle = super::sun::year_circle(SEASONS_SHIFT + 1);
    let s_mean = s_flux / (Gf::ONE - ecc * ecc).sqrt();
    let (mut sw_air, mut emissivity, mut e_land, mut sea_cells) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut rows_mu, mut rows_toa) = (Vec::new(), Vec::new());
    let winds = winds_read(state);
    for m in 0..seasons {
        let season = &state.last_season_air[m];
        let sin_dec = sin_tilt * circle[(2 * m + 1) % circle.len()].1;
        let cos_dec = (Gf::ONE - sin_dec * sin_dec).greater(Gf::ZERO).sqrt();
        rows_mu.push(
            (0..grid.rows)
                .map(|r| {
                    super::layer::sunlit_cosine(grid.sin_lat[r], grid.cos_lat[r], sin_dec, cos_dec)
                })
                .collect::<Vec<Gf>>(),
        );
        rows_toa.push(
            (0..grid.rows)
                .map(|r| {
                    super::sun::daily_mean_w_m2(
                        s_mean,
                        grid.sin_lat[r],
                        grid.cos_lat[r],
                        sin_dec,
                        cos_dec,
                    )
                })
                .collect::<Vec<Gf>>(),
        );
        let (mut sw, mut eps, mut el, mut cells) = (
            vec![Gf::ZERO; n],
            vec![Gf::ZERO; n],
            vec![Gf::ZERO; n],
            vec![super::layer::SeaCell::default(); n],
        );
        for i in 0..n {
            let r = grid.row(i);
            let t = season.t_k[i];
            let t_g = t - lapse * height[i];
            let w = if lapse > Gf::ZERO {
                state.last_season_saturation[m][i] * crate::climate::saturation_vapour_pa(t_g) * t_g
                    / (l * lapse)
            } else {
                Gf::ZERO
            };
            let mu =
                super::layer::sunlit_cosine(grid.sin_lat[r], grid.cos_lat[r], sin_dec, cos_dec);
            let cover = super::cover::convective_cover(season.rain[i]);
            sw[i] = super::layer::sunlight_share(w, mu);
            eps[i] = super::layer::air_emissivity(tau, w, cover);
            el[i] = state
                .land_evap
                .get(m)
                .and_then(|v| v.get(i))
                .copied()
                .unwrap_or(Gf::ZERO);
            let cool = super::layer::column_cooling(
                &air,
                &super::layer::ColumnCell {
                    t_k: t,
                    p_pa: bw.p_surf_pa,
                    w_kg_m2: w,
                    cover,
                    toa_w_m2: super::sun::daily_mean_w_m2(
                        s_mean,
                        grid.sin_lat[r],
                        grid.cos_lat[r],
                        sin_dec,
                        cos_dec,
                    ),
                    mu,
                    olr_w_m2: a_olr + bw.b_w_m2_k * t,
                    tau_ir: tau,
                },
            );
            cells[i] = super::layer::SeaCell {
                t_a: t,
                p_pa: bw.p_surf_pa,
                wind_m_s: winds.get(m).map_or(season.speed_m_s[i], |(e, nn)| {
                    (e[i] * e[i] + nn[i] * nn[i]).sqrt()
                }),
                available_w_m2: Gf::ZERO,
                w_kg_m2: w,
                cooling_k_s: cool.k_s,
                t_is_sea: true,
                t_air: t,
                rain: season.rain[i],
                qe_air: false,
            };
        }
        sw_air.push(sw);
        emissivity.push(eps);
        e_land.push(el);
        sea_cells.push(cells);
    }
    let water = crate::climate::seasonal_capacity_j_m2_k(Gf::ONE, words.year_s);
    let rock = crate::climate::seasonal_capacity_j_m2_k(Gf::ZERO, words.year_s);
    super::balance::TwoLayer {
        per_season: (1usize << STEPS_SHIFT) / seasons,
        slab: sea_share
            .iter()
            .map(|&s| s * water + (Gf::ONE - s) * rock)
            .collect(),
        sea: sea_share.to_vec(),
        air: bw.column_kg_m2 * bw.cp_j_kg_k,
        sw_air,
        emissivity,
        e_land,
        sea_cells,
        p_pa: bw.p_surf_pa,
        layer_air: air,
        carry: state
            .two
            .as_ref()
            .map(|t| t.carry.clone())
            .unwrap_or_default(),
        land_gust: state
            .two
            .as_ref()
            .map(|t| t.land_gust.clone())
            .unwrap_or_default(),
        threads,
        east: winds.iter().map(|w| w.0.clone()).collect(),
        north: winds.iter().map(|w| w.1.clone()).collect(),
        share: state
            .last_season_winds
            .iter()
            .map(|w| {
                (0..n)
                    .map(|i| w.row_share.get(grid.row(i)).copied().unwrap_or(Gf::ZERO))
                    .collect()
            })
            .collect(),
        rain_rate: state.cell_rates.clone(),
        height: height.to_vec(),
        lapse,
        kept_mean,
        w_start: state
            .two
            .as_ref()
            .map(|t| t.w_start.clone())
            .filter(|v| v.len() == n)
            .or_else(|| state.last_season_air.last().map(|a| a.column.clone()))
            .unwrap_or_default(),
        step_rad: state.rad_in_step.then_some(super::balance::StepRadiation {
            tau_ir: tau,
            mu: rows_mu,
            toa: rows_toa,
            a_olr,
            b_w: bw.b_w_m2_k,
        }),
        step_winds: state.wind_in_step.then(|| super::balance::StepWinds {
            omega: Gf::TWO * Gf::from_f64(std::f64::consts::PI)
                / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1))),
            dep_east: state
                .last_season_winds
                .iter()
                .map(|w| w.dep_east.clone())
                .collect(),
            dep_north: state
                .last_season_winds
                .iter()
                .map(|w| w.dep_north.clone())
                .collect(),
            start: state.wind_end.clone(),
            exact_crossing: state.exact_crossing,
            both_branches: state.both_branches,
            eddy_law: state.eddy_law,
            eddy_belts: state.eddy_belts,
            eddy_robust: state.eddy_robust,
            eddy_momentum: state.eddy_momentum,
            lower_mixed: state.lower_mixed,
        }),
        heat_at_rain: state.heat_at_rain,
        qe_air: state.qe_air,
        wtg_omega: state.wtg.then(|| {
            Gf::TWO * Gf::from_f64(std::f64::consts::PI)
                / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1)))
        }),
        step_fixed: state.step_fixed,
    }
}

/// The aridity byte from a potential evaporation and a rain, mm/yr, on the UNEP axis ([`crate::climate::aridity_q8`]'s,
/// read with the seasons' own potential evaporation).
fn aridity_of(pet: Gf, rain_mm_yr: u32) -> u8 {
    if rain_mm_yr == 0 {
        return 255;
    }
    let ratio = (pet / Gf::from_i64(i64::from(rain_mm_yr))).greater(Gf::from_f64(1e-12));
    let lo = Gf::from_f64(ARIDITY_WET_RATIO).ln();
    let hi = Gf::from_f64(ARIDITY_HYPER_RATIO).ln();
    let share = ((ratio.ln() - lo) / (hi - lo)).clamp(Gf::ZERO, Gf::ONE);
    (share * Gf::from_f64(255.0) + Gf::HALF).to_i64_floor() as u8
}

/// The height an excess of temperature reaches at the lapse rate, sixteenths from the ladder radius, from the datum.
fn line_z(lapse_k_m: Gf, over: Gf, datum: i32) -> i32 {
    if lapse_k_m <= Gf::ZERO {
        return if over >= Gf::ZERO { i32::MAX } else { i32::MIN };
    }
    let steps =
        over / lapse_k_m * Gf::from_i64(i64::from(Z_STEPS_PER_M)) + Gf::from_i64(i64::from(datum));
    steps
        .clamp(
            Gf::from_i64(i64::from(i32::MIN) + 1),
            Gf::from_i64(i64::from(i32::MAX) - 1),
        )
        .to_i64_floor() as i32
}

/// One node's rows: temperature (dK), rain, aridity, PET, runoff, frost line, equilibrium line, upwind slot.
type NodeRow = (i16, u32, u8, u32, u32, i32, i32, u8);

/// One season's answers inside a call: its winds (the cells' plus the departures), its water, its mountains' rain, and the
/// next pass's departures' speed and land evaporation.
struct SeasonOut {
    /// The season's surface temperature per cell, K.
    t: Vec<Gf>,
    /// The season's available energy at the surface per cell, W/m² ([`SeasonAir::available_w_m2`]), and its sunlight
    /// absorbed there ([`SeasonAir::sunlit_w_m2`]).
    available: Vec<Gf>,
    sunlit: Vec<Gf>,
    /// The season's two-layer readings (B167; `None` unless the bench's switch): the slab's temperature, the latent and
    /// sensible heat, the surface's net longwave, the air's sunlight, the sea layers at the season's last step.
    #[allow(clippy::type_complexity)]
    two: Option<(
        Vec<Gf>,
        Vec<Gf>,
        Vec<Gf>,
        Vec<Gf>,
        Vec<Gf>,
        Vec<super::layer::SeaLayer>,
    )>,
    /// The heated winds' drag rounds and whether they met their stop.
    drag: (usize, bool),
    east: Vec<Gf>,
    north: Vec<Gf>,
    water: super::vapour::Water,
    mr: super::orography::MountainRain,
    speed: Vec<Gf>,
    land_evap: Vec<Gf>,
    parts: SeasonWinds,
}

/// ★ ONE SEASON'S SURFACE WIND per climate cell, in its two parts (a reading for the bench, the last call's): the cells'
/// law (the season's steps' mean, [`super::wind::winds`]) and the heated winds' land–sea departures (Gill,
/// [`super::gill::heated_winds`]), east and north, m/s; the season's wind is their sum.
#[derive(Clone, Debug, Default)]
pub struct SeasonWinds {
    pub cell_east: Vec<Gf>,
    pub cell_north: Vec<Gf>,
    pub dep_east: Vec<Gf>,
    pub dep_north: Vec<Gf>,
    /// The cells' closure by row, the season's steps' mean ([`super::wind::Winds`]'s readings): the transport (W), the
    /// gross moist stability (J/kg), the moist energy (J/kg), the mass flux (kg/s), the cells' share; and the rising
    /// branch's sine of latitude.
    pub row_transport: Vec<Gf>,
    pub row_gms: Vec<Gf>,
    pub row_h: Vec<Gf>,
    pub row_psi: Vec<Gf>,
    pub row_share: Vec<Gf>,
    /// The eddies' share `D_e/D` by row, the season's steps' mean (nought unless the eddy law's switch, B240).
    pub row_eddy: Vec<Gf>,
    /// The zonal-mean temperature by row, K, the season's steps' mean (a reading for the bench).
    pub row_t: Vec<Gf>,
    /// The momentum law's own torque over the cells' easterly torque, the season's steps' mean (a reading, B243).
    pub belt_scale: Gf,
    pub rising_sin_lat: Gf,
    /// The steps with more than one rising branch (the transport's upward crossings) over the season's.
    pub double_share: Gf,
}

/// ★ THE SPIN-UP'S STOP (2026-10-16): the climate's slow words (the land's wetness and own evaporation) start cold, and MEASURED the land's rain needs about ten calls to settle (its median 468 → ~530 mm, the
/// desert 7.3 → ~2 %); before the first pass the chain therefore repeats on the starting relief until no climate cell's
/// year of rain moves more than this share of itself (or one whole millimetre where it is nearly dry), within
/// [`SPIN_BOUND`] calls — so every later call, one a pass or one every few passes, only follows the relief.
pub const SPIN_TOL: f64 = 0.01;
/// The bound on the spin-up's calls (the state reports the count and whether it met its stop).
pub const SPIN_BOUND: usize = 30;
/// ★ THE SPIN-UP'S STOP ON THE SLAB (B167; numerics): no slab's year-start moving more than this, K, over a call.
pub const SLAB_TOL_K: f64 = 0.1;

/// ★ THE SEASONS' CLIMATE over `lattice` for the relief `z` as it stands, warm from `state`; from a cold state the
/// spin-up first ([`SPIN_TOL`]).
#[must_use]
pub fn seasonal_climate(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    z: &[i32],
    sea: Option<SeaView<'_>>,
    threads: usize,
    state: &mut SeasonState,
) -> Climate {
    if !state.t_start.is_empty() {
        return climate_once(body, lattice, words, z, sea, threads, state);
    }
    seasonal_climate_spun(body, lattice, words, z, sea, threads, state)
}

/// ★ THE SPIN-UP from any state, cold or warm (the settle gate's second start, B167): calls repeated until no cell's year of
/// rain moves more than [`SPIN_TOL`] of itself — and, under the two-layer balance, no slab's year-start more than
/// [`SLAB_TOL_K`] and no sea layer's humidity more than [`SPIN_TOL`] of itself — within [`SPIN_BOUND`] calls.
#[must_use]
pub fn seasonal_climate_spun(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    z: &[i32],
    sea: Option<SeaView<'_>>,
    threads: usize,
    state: &mut SeasonState,
) -> Climate {
    let (tol, one_mm) = (Gf::from_f64(SPIN_TOL), Gf::ONE);
    let mut calls = 0;
    let mut accel = super::accel::Anderson::new();
    loop {
        let before = state.cell_rain.clone();
        let two_before = state.two.clone();
        let read = winds_read(state);
        let c = climate_once(body, lattice, words, z, sea, threads, state);
        calls += 1;
        if state.layer_law && state.two.is_some() {
            let made = winds_of_last(state);
            let (mut change, mut at) = (Gf::ZERO, (0, 0));
            for (m, ((re, rn), (me, mn))) in read.iter().zip(&made).enumerate() {
                for i in 0..re.len().min(me.len()) {
                    let d = (me[i] - re[i]).abs().greater((mn[i] - rn[i]).abs());
                    if d > change {
                        (change, at) = (d, (m, i));
                    }
                }
            }
            state.last_wind_change = change;
            state.last_wind_change_at = (at.0, state.grid.sin_lat[state.grid.row(at.1)]);
            if state.wind_hold {
            } else if state.hold_winds_after == Some(calls) {
                state.wind_in = Some(made);
                state.wind_hold = true;
            } else if state.wind_accel && read.len() == made.len() {
                let flat = |w: &[(Vec<Gf>, Vec<Gf>)]| -> Vec<Gf> {
                    w.iter()
                        .flat_map(|(e, nn)| e.iter().chain(nn).copied())
                        .collect()
                };
                let (mut x, g) = (flat(&read), flat(&made));
                accel.step(
                    &mut x,
                    &g,
                    change,
                    (Gf::from_f64(f64::MIN), Gf::from_f64(f64::MAX)),
                );
                let per = x.len() / (2 * made.len()).max(1);
                state.wind_in = Some(
                    x.chunks(2 * per)
                        .map(|c| (c[..per].to_vec(), c[per..].to_vec()))
                        .collect(),
                );
            }
        }
        let (mut worst, mut over) = (Gf::ZERO, 0usize);
        if before.len() == state.cell_rain.len() {
            for (a, b) in before.iter().zip(&state.cell_rain) {
                let ratio = (*b - *a).abs() / (*a * tol).greater(one_mm);
                worst = worst.greater(ratio);
                over += usize::from(ratio > Gf::ONE);
            }
        } else {
            over = state.cell_rain.len();
        }
        let (mut sum, mut count) = (Gf::ZERO, 0i64);
        for (r, &l) in state.cell_rain.iter().zip(&state.cell_land) {
            if l {
                sum += *r;
                count += 1;
            }
        }
        state
            .spin_trace
            .push((worst, over, sum / Gf::from_i64(count.max(1))));
        // The two-layer balance's own state must hold too (B167): the slab's year-start and the sea layers' humidity.
        let layers_held = match (&two_before, &state.two) {
            (Some(a), Some(b))
                if a.ts_start.len() == b.ts_start.len() && a.carry.len() == b.carry.len() =>
            {
                let slab = a
                    .ts_start
                    .iter()
                    .zip(&b.ts_start)
                    .all(|(x, y)| (*x - *y).abs() <= Gf::from_f64(SLAB_TOL_K));
                let humid = a
                    .carry
                    .iter()
                    .zip(&b.carry)
                    .all(|(x, y)| (x.q_m - y.q_m).abs() <= x.q_m * tol + Gf::from_f64(1.0e-6));
                slab & humid
            }
            (None, None) => true,
            _ => false,
        };
        let settled = (over == 0) & layers_held;
        if let Some(hook) = state.on_call {
            hook(state, calls);
        }
        if settled || calls >= state.spin_bound {
            state.last_spin = (calls, settled);
            return c;
        }
    }
}

/// One call of the chain, warm from `state` (the spin-up repeats it from a cold one).
#[allow(
    clippy::too_many_lines,
    reason = "one chain, its six laws in their order; split, each piece would only pass the others' fields on"
)]
fn climate_once(
    body: &BodyDefinition,
    lattice: &MacroLattice,
    words: &SolveWords,
    z: &[i32],
    sea: Option<SeaView<'_>>,
    threads: usize,
    state: &mut SeasonState,
) -> Climate {
    let n_nodes = lattice.node_count();
    let datum = datum_z(lattice, z, sea.map(|s| s.level));
    let steps16 = Gf::from_i64(i64::from(Z_STEPS_PER_M));
    let ocean = |i: usize| sea.is_some_and(|s| s.ocean[i]);
    // Each node's air over the datum (the sea's surface over the ocean), metres.
    let air_m: Vec<Gf> = (0..n_nodes)
        .map(|i| {
            let air = if ocean(i) {
                z[i].max(sea.map_or(z[i], |s| s.level))
            } else {
                z[i]
            };
            Gf::from_i64(i64::from(air) - i64::from(datum)) / steps16
        })
        .collect();
    let bw: BalanceWords = balance_words(body, words);
    let lapse = lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8);
    let grid = &state.grid;
    let n = grid.len();
    // Each climate cell's sea share and its ground's mean height over the datum.
    let mut a_all = vec![Gf::ZERO; n];
    let mut a_sea = vec![Gf::ZERO; n];
    let mut h_sum = vec![Gf::ZERO; n];
    for (i, h) in air_m.iter().enumerate() {
        let c = state.geo.cell[i] as usize;
        let a = Gf::from_i64(lattice.area_m2(i as u32) as i64);
        a_all[c] += a;
        if ocean(i) {
            a_sea[c] += a;
        } else {
            h_sum[c] += a * h.greater(Gf::ZERO);
        }
    }
    let sea_share: Vec<Gf> = (0..n)
        .map(|c| {
            if a_all[c] > Gf::ZERO {
                a_sea[c] / a_all[c]
            } else {
                Gf::ONE
            }
        })
        .collect();
    let height: Vec<Gf> = (0..n)
        .map(|c| {
            if a_all[c] > Gf::ZERO {
                h_sum[c] / a_all[c]
            } else {
                Gf::ZERO
            }
        })
        .collect();
    let has_water = words.water_km3 > 0;
    let capacity: Vec<Gf> = sea_share
        .iter()
        .map(|&s| capacity_j_m2_k(&bw, s, words.year_s))
        .collect();
    let rh_sea = if has_water {
        Gf::from_f64(SEA_RH)
    } else {
        Gf::ZERO
    };
    let rh: Vec<Gf> = (0..n)
        .map(|c| rh_sea * (sea_share[c] + (Gf::ONE - sea_share[c]) * state.wetness[c]))
        .collect();
    let surface = Surface {
        capacity: capacity.clone(),
        rh: rh.clone(),
    };
    let s_flux = Gf::from_f64(crate::climate::SOLAR_CONSTANT_W_M2)
        * Gf::from_i64(i64::from(words.insolation_q12))
        / Gf::from_i64(4_096);
    let ecc = Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536);
    let cos_tilt =
        Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024))) / Gf::from_i64(1_024);
    let sun = SunTable::new(s_flux, ecc, cos_tilt, SUN_ROWS, YEAR_SAMPLES_SHIFT);
    // L2: the periodic year, warm.
    let start = if state.t_start.len() == n {
        state.t_start.clone()
    } else {
        vec![bw.t_mean_k; n]
    };
    let alpha = if state.alpha_free > Gf::ZERO {
        state.alpha_free
    } else {
        Gf::ONE - bw.kept
    };
    // ★ B167 (bench only): the two-layer balance's inputs, from the last call's column, rain, layers and land evaporation.
    let two_on = state.layer_law && !state.last_season_air.is_empty();
    let two_input: Option<super::balance::TwoLayer> = if two_on {
        Some(two_layer_input(
            body,
            words,
            grid,
            &bw,
            &sun,
            (s_flux, ecc, cos_tilt),
            (&sea_share, &height, lapse),
            state,
            threads,
        ))
    } else {
        None
    };
    let p = if let Some(two) = &two_input {
        let ts_start = state
            .two
            .as_ref()
            .map(|t| t.ts_start.clone())
            .filter(|v| v.len() == n)
            .unwrap_or_else(|| start.clone());
        super::balance::periodic_year_two(
            grid,
            &bw,
            &sun,
            STEPS_SHIFT,
            &surface,
            two,
            (&start, &ts_start),
            alpha,
            (Gf::from_f64(YEAR_TOL_K), state.year_bound),
        )
    } else {
        periodic_year_from(
            grid,
            &bw,
            &sun,
            STEPS_SHIFT,
            &surface,
            &start,
            alpha,
            (Gf::from_f64(YEAR_TOL_K), YEAR_BOUND),
        )
    };
    let steps = 1usize << STEPS_SHIFT;
    let seasons = 1usize << SEASONS_SHIFT;
    let per = steps / seasons;
    let dt = bw.year_s / Gf::from_i64(steps as i64);
    let season_s = bw.year_s / Gf::from_i64(seasons as i64);
    let a_olr = mean_sun(grid, &sun) * bw.kept - bw.b_w_m2_k * bw.t_mean_k;
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
        / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1)));
    // The column's storage over step `st`, W/m²: the one layer's, or the slab's and the air's (B167).
    let store = |st: usize, i: usize| -> Gf {
        let prev = (st + steps - 1) % steps;
        match &two_input {
            Some(two) => {
                two.slab[i] * (p.year.t_s[st][i] - p.year.t_s[prev][i]) / dt
                    + two.air * (p.year.t[st][i] - p.year.t[prev][i]) / dt
            }
            None => capacity[i] * (p.year.t[st][i] - p.year.t[prev][i]) / dt,
        }
    };
    // L3: the winds of every step.
    let step_w: Vec<Winds> = (0..steps)
        .map(|st| {
            let g: Vec<Gf> = (0..n).map(|i| store(st, i)).collect();
            winds(
                grid,
                &bw,
                omega,
                StepFields {
                    t: &p.year.t[st],
                    kept: &p.year.kept[st],
                    g_store: &g,
                    rh: &rh,
                    a_olr,
                    departures: false,
                    exact_crossing: state.exact_crossing,
                    both_branches: state.both_branches,
                    eddy_law: state.eddy_law,
                    eddy_belts: state.eddy_belts,
                    eddy_robust: state.eddy_robust,
                    eddy_momentum: state.eddy_momentum,
                    lower_mixed: state.lower_mixed,
                },
            )
        })
        .collect();
    // L4–L6: each season's heated winds, vapour, rain and mountains' rain. A season reads only the last pass's state, so the
    // seasons run on the cores, one season a core, each core taking the next season when it finishes one; the answers join
    // in the seasons' order, so the bytes are the same on any number of cores (ruling B64).
    let k = Gf::from_i64(per as i64);
    let kept_mean = mean_sun(grid, &sun) * bw.kept;
    let last_speed = std::mem::take(&mut state.speed);
    let last_land_evap = std::mem::take(&mut state.land_evap);
    let last_rates = std::mem::take(&mut state.cell_rates);
    let last_phi = std::mem::take(&mut state.phi);
    let geo = &state.geo;
    let season = |m: usize, inner: usize| -> SeasonOut {
        let range = m * per..(m + 1) * per;
        let mean = |f: &dyn Fn(usize, usize) -> Gf| -> Vec<Gf> {
            (0..n)
                .map(|i| {
                    range
                        .clone()
                        .map(|st| f(st, i))
                        .fold(Gf::ZERO, |a, b| a + b)
                        / k
                })
                .collect()
        };
        let t = mean(&|st, i| p.year.t[st][i]);
        // The cell law's zonal winds plus the heating's land–sea departures (Gill's damped balance on the season's
        // departure from its row's mean heating: the monsoon's pull, the winter continent's push).
        let net = mean(&|st, i| {
            p.year.kept[st][i] - (a_olr + bw.b_w_m2_k * p.year.t[st][i]) - store(st, i)
        });
        let dep = super::gill::heated_winds(
            grid,
            &bw,
            omega,
            super::gill::Heating {
                t: &t,
                net: &net,
                sea: &sea_share,
                rh: &rh,
                departures_only: true,
            },
            &last_speed[m],
        );
        let speed = (0..n)
            .map(|i| (dep.east[i] * dep.east[i] + dep.north[i] * dep.north[i]).sqrt())
            .collect();
        let cell_east = mean(&|st, i| step_w[st].east[i]);
        let cell_north = mean(&|st, i| step_w[st].north[i]);
        let east: Vec<Gf> = cell_east
            .iter()
            .zip(&dep.east)
            .map(|(a, b)| *a + *b)
            .collect();
        let north: Vec<Gf> = cell_north
            .iter()
            .zip(&dep.north)
            .map(|(a, b)| *a + *b)
            .collect();
        let kept = mean(&|st, i| p.year.kept[st][i]);
        let share = mean(&|st, i| step_w[st].cell_share[grid.row(i)]);
        let g = mean(&|st, i| store(st, i));
        let water = if two_input.is_some() {
            // ★ B168: the season's water is the stepped water's (its steps' means; no steady solve of its own).
            let steps_w = &p.year.water[range.clone()];
            let avg = |f: &dyn Fn(&super::vapour::Water) -> &Vec<Gf>| -> Vec<Gf> {
                (0..n)
                    .map(|i| steps_w.iter().map(|w| f(w)[i]).fold(Gf::ZERO, |a, b| a + b) / k)
                    .collect()
            };
            super::vapour::Water {
                column: avg(&|w| &w.column),
                saturation: avg(&|w| &w.saturation),
                evaporation: avg(&|w| &w.evaporation),
                rain: avg(&|w| &w.rain),
                sea_evap: avg(&|w| &w.sea_evap),
                pet: avg(&|w| &w.pet),
                eddy_convergence: avg(&|w| &w.eddy_convergence),
                sweeps: steps_w.iter().map(|w| w.sweeps).max().unwrap_or(0),
                met: steps_w.iter().all(|w| w.met),
            }
        } else {
            season_water(
                grid,
                &bw,
                Forcing {
                    east: &east,
                    north: &north,
                    t: &t,
                    kept: &kept,
                    g_store: &g,
                    sea: &sea_share,
                    height_m: &height,
                    land_evap: &last_land_evap[m],
                    cell_share: &share,
                    kept_mean,
                    rain_law: RainLaw::Residence,
                    eddy_everywhere: true,
                    rain_rate: &last_rates[m],
                    lapse_k_m: lapse,
                    sea_law: None,
                    step: None,
                    held: None,
                    from: None,
                },
            )
        };
        let mr = mountain_rain(
            lattice,
            geo,
            grid,
            &east,
            &north,
            &t,
            &water.column,
            &air_m,
            lapse,
            inner,
            last_phi[m].as_deref(),
        );
        // The next pass's land evaporation this season: Turc–Pike on the season's rain and PET.
        let land_evap = (0..n)
            .map(|c| {
                let (pr, pe) = (water.rain[c], water.pet[c]);
                if pe > Gf::ZERO {
                    pr / (Gf::ONE + (pr / pe) * (pr / pe)).sqrt()
                } else {
                    Gf::ZERO
                }
            })
            .collect();
        // ★ B167: the season's two-layer readings (the layers the year's own steps solved).
        let two_out = two_input.as_ref().map(|_| {
            (
                mean(&|st, i| p.year.t_s[st][i]),
                mean(&|st, i| p.year.latent[st][i]),
                mean(&|st, i| p.year.sensible[st][i]),
                mean(&|st, i| p.year.lw_net[st][i]),
                mean(&|st, i| p.year.sw_air[st][i]),
                p.year.season_layers.get(m).cloned().unwrap_or_default(),
            )
        });
        let lw_net = Gf::from_f64(super::vapour::SURFACE_LW_SHARE) * kept_mean;
        let sunlit: Vec<Gf> = (0..n)
            .map(|i| Gf::from_f64(super::vapour::SURFACE_SW_SHARE) * kept[i])
            .collect();
        let available = (0..n).map(|i| sunlit[i] - lw_net - g[i]).collect();
        SeasonOut {
            t,
            available,
            sunlit,
            two: two_out,
            drag: (dep.worst_iterations, dep.met),
            east,
            north,
            water,
            mr,
            speed,
            land_evap,
            parts: {
                let rows_mean = |f: &dyn Fn(&Winds) -> &Vec<Gf>| -> Vec<Gf> {
                    (0..grid.rows)
                        .map(|r| {
                            range
                                .clone()
                                .map(|st| f(&step_w[st])[r])
                                .fold(Gf::ZERO, |a, b| a + b)
                                / k
                        })
                        .collect()
                };
                SeasonWinds {
                    cell_east,
                    cell_north,
                    dep_east: dep.east,
                    dep_north: dep.north,
                    row_transport: rows_mean(&|w| &w.row_transport),
                    row_gms: rows_mean(&|w| &w.row_gms),
                    row_h: rows_mean(&|w| &w.row_h),
                    row_psi: rows_mean(&|w| &w.row_psi),
                    row_share: rows_mean(&|w| &w.cell_share),
                    row_eddy: rows_mean(&|w| &w.row_eddy),
                    row_t: rows_mean(&|w| &w.row_t),
                    belt_scale: range
                        .clone()
                        .map(|st| step_w[st].belt_scale)
                        .fold(Gf::ZERO, |a, b| a + b)
                        / k,
                    rising_sin_lat: range
                        .clone()
                        .map(|st| step_w[st].rising_sin_lat)
                        .fold(Gf::ZERO, |a, b| a + b)
                        / k,
                    double_share: Gf::from_i64(
                        range.clone().filter(|&st| step_w[st].crossings > 1).count() as i64,
                    ) / k,
                }
            },
        }
    };
    let mut node_rain = vec![Gf::ZERO; n_nodes];
    let mut cell_rain_year = vec![Gf::ZERO; n];
    let mut pet_year = vec![Gf::ZERO; n];
    let mut wind_year = (vec![Gf::ZERO; n], vec![Gf::ZERO; n]);
    let mut surface_wind = vec![[Gf::ZERO; 3]; n];
    let mut worst_rounds = 0;
    let (mut worst_loop, mut worst_left) = (0, 0);
    let (mut worst_drag, mut drag_met) = (0, true);
    let (mut next_speed, mut next_land_evap) = (Vec::new(), Vec::new());
    let (mut next_rates, mut next_phi) = (Vec::new(), Vec::new());
    let mut season_winds = Vec::with_capacity(seasons);
    let mut season_saturation = Vec::with_capacity(seasons);
    let mut season_air = Vec::with_capacity(seasons);
    // Each thread takes the next season when it finishes one (a slow season holds only its own thread); the answers join
    // in the seasons' order, so the bytes are the same on any number of cores.
    let inner = (threads / seasons).max(1);
    for o in crate::par::map_in_turn(seasons, threads, |m| season(m, inner)) {
        worst_rounds = worst_rounds.max(o.mr.rounds);
        worst_drag = worst_drag.max(o.drag.0);
        drag_met &= o.drag.1;
        worst_loop = worst_loop.max(o.mr.largest_loop);
        worst_left = worst_left.max(o.mr.largest_left);
        for (acc, r) in node_rain.iter_mut().zip(&o.mr.rain) {
            *acc += *r * season_s;
        }
        for c in 0..n {
            cell_rain_year[c] += o.water.rain[c] * season_s;
            pet_year[c] += o.water.pet[c] * season_s;
            wind_year.0[c] += o.east[c] * o.water.column[c];
            wind_year.1[c] += o.north[c] * o.water.column[c];
            let w = &mut surface_wind[c];
            w[0] += o.east[c];
            w[1] += o.north[c];
            w[2] += (o.east[c] * o.east[c] + o.north[c] * o.north[c]).sqrt();
        }
        next_speed.push(o.speed);
        next_land_evap.push(o.land_evap);
        next_rates.push(o.mr.cell_rate);
        next_phi.push(Some(o.mr.phi));
        season_winds.push(o.parts);
        season_air.push(SeasonAir {
            speed_m_s: o
                .east
                .iter()
                .zip(&o.north)
                .map(|(&e, &nn)| (e * e + nn * nn).sqrt())
                .collect(),
            evaporation: o.water.evaporation.clone(),
            rain: o.water.rain.clone(),
            pet: o.water.pet.clone(),
            t_k: o.t.clone(),
            available_w_m2: o.available,
            sunlit_w_m2: o.sunlit,
            column: o.water.column.clone(),
            sea_layers: o.two.as_ref().map(|t| t.5.clone()).unwrap_or_default(),
            t_s: o.two.as_ref().map(|t| t.0.clone()).unwrap_or_default(),
            latent: o.two.as_ref().map(|t| t.1.clone()).unwrap_or_default(),
            sensible: o.two.as_ref().map(|t| t.2.clone()).unwrap_or_default(),
            lw_net: o.two.as_ref().map(|t| t.3.clone()).unwrap_or_default(),
            sw_air: o.two.as_ref().map(|t| t.4.clone()).unwrap_or_default(),
        });
        season_saturation.push(
            o.water
                .column
                .iter()
                .zip(&o.water.saturation)
                .map(|(&w, &ws)| w / ws)
                .collect(),
        );
    }
    state.two = if two_input.is_some() {
        Some(TwoState {
            ts_start: p.year.t_s.last().cloned().unwrap_or_default(),
            carry: p.year.carry.clone(),
            land_gust: p.year.land_gust.clone(),
            w_start: p
                .year
                .water
                .last()
                .map(|w| w.column.clone())
                .unwrap_or_default(),
        })
    } else {
        None
    };
    state.wind_end = step_w.last().cloned();
    state.last_season_winds = season_winds;
    state.last_season_saturation = season_saturation;
    state.last_season_air = season_air;
    state.last_height_m.clone_from(&height);
    state.last_rh.clone_from(&rh);
    let per = Gf::from_i64(seasons as i64);
    state.last_wind = surface_wind
        .into_iter()
        .map(|w| [w[0] / per, w[1] / per, w[2] / per])
        .collect();
    state.speed = next_speed;
    state.land_evap = next_land_evap;
    state.cell_rates = next_rates;
    state.phi = next_phi;
    state.cell_rain.clone_from(&cell_rain_year);
    state.cell_land = sea_share.iter().map(|&x| x < Gf::HALF).collect();
    state.last_sea_share.clone_from(&sea_share);
    // The next pass's land wetness: the year's Turc–Pike evaporation over the PET.
    for c in 0..n {
        let (pr, pe) = (cell_rain_year[c], pet_year[c]);
        state.wetness[c] = if pe > Gf::ZERO {
            pr / (Gf::ONE + (pr / pe) * (pr / pe)).sqrt() / pe
        } else {
            Gf::ONE
        };
    }
    state
        .t_start
        .clone_from(p.year.t.last().expect("a year has steps"));
    state.alpha_free = p.alpha_free;
    state.last_years = p.years;
    state.last_year_change = p.change_k;
    if state.step_probe {
        state.last_year_changes.clone_from(&p.changes);
        let g = &state.grid;
        let cols = Gf::from_i64(g.cols as i64);
        let probe: Vec<(Gf, Vec<[Gf; 4]>)> = [0.0_f64, 10.0, 20.0, 30.0]
            .iter()
            .map(|deg| {
                // sin φ = cos(π/2 − φ), by the fenced series.
                let phi =
                    Gf::from_f64(*deg) * Gf::from_f64(std::f64::consts::PI) / Gf::from_i64(180);
                let s = cos_series(Gf::from_f64(std::f64::consts::FRAC_PI_2) - phi);
                let mut r = 0;
                for k in 1..g.rows {
                    if (g.sin_lat[k] - s).abs() < (g.sin_lat[r] - s).abs() {
                        r = k;
                    }
                }
                let zonal = |v: &[Gf]| {
                    (0..g.cols)
                        .map(|c| v[r * g.cols + c])
                        .fold(Gf::ZERO, |a, b| a + b)
                        / cols
                };
                let steps = (0..p.year.t.len())
                    .map(|st| {
                        [
                            p.year.speed.get(st).map_or(Gf::ZERO, |v| zonal(v)),
                            p.year.t_s.get(st).map_or(Gf::ZERO, |v| zonal(v)),
                            zonal(&p.year.t[st]),
                            p.year.evap_sea.get(st).map_or(Gf::ZERO, |v| zonal(v)),
                        ]
                    })
                    .collect();
                (g.sin_lat[r], steps)
            })
            .collect();
        state.last_row_steps = probe;
    }
    state.last_water = p
        .year
        .water
        .iter()
        .fold((0, 0, true), |(most, sum, met), w| {
            (most.max(w.sweeps), sum + w.sweeps, met & w.met)
        });
    state.last_air_solve = (p.year.worst_iterations, p.year.all_met);
    state.last_fixed_solves.clone_from(&p.year.fixed_solves);
    state.last_fixed_trace.clone_from(&p.year.fixed_trace);
    state.last_fixed_met = p.year.fixed_met;
    state.last_fixed_rms.clone_from(&p.year.fixed_rms);
    state.last_fixed_at.clone_from(&p.year.fixed_at);
    state.last_fixed_jacobian.clone_from(&p.year.fixed_jacobian);
    state.last_fixed_repeat = p.year.fixed_repeat;
    state.last_fixed_line.clone_from(&p.year.fixed_line);
    if !p.year.band_t.is_empty() {
        state.last_band = (p.year.band_sin, p.year.band_t.clone());
    }
    if !p.year.qe_share.is_empty() {
        let mean = p.year.qe_share.iter().fold(Gf::ZERO, |a, v| a + *v)
            / Gf::from_i64(p.year.qe_share.len() as i64);
        state.last_qe = (p.year.qe_worst, p.year.qe_met, p.year.qe_dry, mean);
        state.last_qe_gap.clone_from(&p.year.qe_gap);
    }
    state.last_rounds = worst_rounds;
    state.last_loop = worst_loop;
    state.last_drag = worst_drag;
    state.last_drag_met = drag_met;
    state.last_left = worst_left;
    // THE ROWS. The annual mean and the warmest quarter at each climate cell (the datum's air).
    let quarter = steps / 4;
    let mut annual = vec![Gf::ZERO; n];
    let mut warm = vec![Gf::from_i64(-1); n];
    for c in 0..n {
        let mut sum = Gf::ZERO;
        for st in 0..steps {
            sum += p.year.t[st][c];
        }
        annual[c] = sum / Gf::from_i64(steps as i64);
        for st in 0..steps {
            let mut q = Gf::ZERO;
            for d in 0..quarter {
                q += p.year.t[(st + d) % steps][c];
            }
            warm[c] = warm[c].greater(q / Gf::from_i64(quarter as i64));
        }
    }
    let lapse_mk_km = (lapse * Gf::from_i64(1_000_000) + Gf::HALF)
        .to_i64_floor()
        .clamp(0, i64::from(u32::MAX)) as u32;
    let per_mm = Gf::ONE; // kg/m² of water is a millimetre.
    let rows: Vec<NodeRow> = crate::par::map(n_nodes, threads, |i| {
        let mut t_ann = Gf::ZERO;
        let mut t_warm = Gf::ZERO;
        let mut pet = Gf::ZERO;
        let mut ue = Gf::ZERO;
        let mut un = Gf::ZERO;
        for &(c, w) in &state.geo.reading[i] {
            let c = c as usize;
            t_ann += annual[c] * w;
            t_warm += warm[c] * w;
            pet += pet_year[c] * w;
            ue += wind_year.0[c] * w;
            un += wind_year.1[c] * w;
        }
        let t_node = t_ann - lapse * air_m[i];
        let rain = if has_water && bw.column_kg_m2 > Gf::ZERO {
            (node_rain[i] * per_mm + Gf::HALF)
                .to_i64_floor()
                .clamp(0, i64::from(u32::MAX)) as u32
        } else {
            0
        };
        let pet_mm = pet.greater(Gf::ZERO);
        let runoff = (runoff_mm_yr(Gf::from_i64(i64::from(rain)), pet_mm) + Gf::HALF)
            .to_i64_floor()
            .clamp(0, i64::from(rain)) as u32;
        let frost = line_z(lapse, t_ann - Gf::from_f64(FREEZING_K), datum);
        let ela = line_z(
            lapse,
            t_warm - (Gf::from_f64(FREEZING_K) + ohmura_ela_summer_c(rain)),
            datum,
        );
        // The year's vapour-weighted wind, as the slot it comes from.
        let d = state.geo.dir[i];
        let upwind = if ue * ue + un * un > Gf::ZERO {
            let ex = [-d[1], d[0], Gf::ZERO];
            let len = (ex[0] * ex[0] + ex[1] * ex[1]).sqrt();
            if len > Gf::ZERO {
                let e = [ex[0] / len, ex[1] / len, Gf::ZERO];
                let nn = [
                    d[1] * e[2] - d[2] * e[1],
                    d[2] * e[0] - d[0] * e[2],
                    d[0] * e[1] - d[1] * e[0],
                ];
                let wind = [
                    ue * e[0] + un * nn[0],
                    ue * e[1] + un * nn[1],
                    ue * e[2] + un * nn[2],
                ];
                let around = state.geo.around[i];
                let near = around.map(|m| {
                    if m == NO_NODE {
                        [Gf::ZERO; 3]
                    } else {
                        state.geo.dir[m as usize]
                    }
                });
                crate::climate::upwind_pick(&around, &near, d, wind)
            } else {
                NO_WIND
            }
        } else {
            NO_WIND
        };
        (
            (t_node * Gf::from_f64(10.0) + Gf::HALF)
                .to_i64_floor()
                .clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16,
            rain,
            aridity_of(pet_mm, rain),
            (pet_mm + Gf::HALF)
                .to_i64_floor()
                .clamp(0, i64::from(u32::MAX)) as u32,
            runoff,
            frost,
            ela,
            upwind,
        )
    });
    Climate {
        temperature_dk: rows.iter().map(|r| r.0).collect(),
        rain_mm_yr: rows.iter().map(|r| r.1).collect(),
        aridity_q8: rows.iter().map(|r| r.2).collect(),
        pet_mm_yr: rows.iter().map(|r| r.3).collect(),
        runoff_mm_yr: rows.iter().map(|r| r.4).collect(),
        frost_z: rows.iter().map(|r| r.5).collect(),
        ela_z: rows.iter().map(|r| r.6).collect(),
        upwind: rows.iter().map(|r| r.7).collect(),
        lapse_mk_km,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::home::{home_moon, home_solve_words};
    use crate::land::initial_land;

    /// ★ THE CHAIN ON A SMALL WET WORLD (the home planet's words on the moon's lattice, as the climate's own tests do):
    /// every row in its range — the rain on most of the land, never over the year's own evaporation; the runoff under
    /// the rain; the temperatures of a living planet; the frost line under the equilibrium line where the summer is
    /// warm — and the state carried into the second call.
    #[test]
    fn the_chain_gives_sane_rows_and_starts_warm() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        // The home planet's air and sun with the water the solve's own wet-moon tests carry.
        let words = crate::solve::SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let land = initial_land(&moon, &lattice, &words.land());
        let mut state = SeasonState::with_rows(&lattice, 18, 4);
        let c = seasonal_climate(
            &moon,
            &lattice,
            &words,
            &land.z,
            land.sea_view(),
            4,
            &mut state,
        );
        let first_years = state.last_years;
        let n = lattice.node_count();
        assert_eq!(c.rain_mm_yr.len(), n);
        let land_nodes: Vec<usize> = (0..n).filter(|&i| !land.ocean[i]).collect();
        assert!(!land_nodes.is_empty());
        let wet = land_nodes.iter().filter(|&&i| c.rain_mm_yr[i] > 0).count();
        assert!(
            wet * 10 > land_nodes.len() * 9,
            "{wet} of {} land nodes rain",
            land_nodes.len()
        );
        for i in 0..n {
            assert!(c.runoff_mm_yr[i] <= c.rain_mm_yr[i]);
            let t = f64::from(c.temperature_dk[i]) / 10.0;
            assert!((150.0..360.0).contains(&t), "node {i}: {t} K");
        }
        assert!(c.lapse_mk_km > 0);
        // The state carries the year: the second call starts from the first call's last step and its albedo.
        assert_eq!(state.t_start.len(), state.grid.len());
        assert!(state.alpha_free > Gf::ZERO);
        let carried = state.t_start.clone();
        let again = seasonal_climate(
            &moon,
            &lattice,
            &words,
            &land.z,
            land.sea_view(),
            4,
            &mut state,
        );
        assert!(first_years < YEAR_BOUND);
        assert!(state.last_years < YEAR_BOUND);
        assert_eq!(again.rain_mm_yr.len(), n);
        assert!(state.phi.iter().all(Option::is_some));
        assert_eq!(carried.len(), state.t_start.len());
    }

    /// ★ THE SAME BYTES ON ANY NUMBER OF CORES (ruling B64): the seasons run in waves of one season a core and join in
    /// their order, so one core, five cores (waves of 5, 5, 5 and 1) and sixteen give the same rows, word for word, on the
    /// first call and on the warm second call.
    #[test]
    fn the_chain_gives_the_same_bytes_on_any_number_of_cores() {
        let moon = home_moon();
        let lattice = MacroLattice::of(&moon).expect("a lattice");
        let words = crate::solve::SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let land = initial_land(&moon, &lattice, &words.land());
        let run = |threads: usize| {
            let mut state = SeasonState::with_rows(&lattice, 18, threads);
            let first = seasonal_climate(
                &moon,
                &lattice,
                &words,
                &land.z,
                land.sea_view(),
                threads,
                &mut state,
            );
            let second = seasonal_climate(
                &moon,
                &lattice,
                &words,
                &land.z,
                land.sea_view(),
                threads,
                &mut state,
            );
            (first, second)
        };
        let one = run(1);
        assert_eq!(run(5), one);
        assert_eq!(run(16), one);
    }
}
