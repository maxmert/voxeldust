//! ★ THE CLOUDS' HEIGHTS BY THE BOUNDARY LAYER (ruling B162, 2026-11-01; the owner: "they all should not start from exactly
//! same height by law", then "Agree to send"; `docs/investigation/2026-11-01/cloud_heights_by_law.md`): per climate cell and
//! season, from the climate's own state, how far the clouds' bases spread, how deep the clouds stand over their condensation
//! level, and how far their tops spread — every term a published law:
//!
//! - THE SURFACE'S FLUXES AT THE DAY'S HEIGHT (2026-11-01, the owner on the law's first clouds: "clouds became super dark and
//!   thin" → "Can we add those inputs?"): cumulus are the afternoon's clouds, and the climate's seasons hold the day's MEAN.
//!   Over land the surface's sunlight at noon is the day's mean times the sun's own `cos(φ − δ)` over the day's mean of its
//!   elevation's sine (the declination by the season's angle and the tilt), the net longwave the day's; the land shares that
//!   surplus between its sensible and latent heat by its own daily evaporative fraction (nearly constant through a day:
//!   Crago 1996; Shuttleworth et al. 1989); the sea takes its surplus into its store (its fluxes barely turn with the day).
//!   The sensible heat the available energy less the latent, `H = R_n − G − L·E`; the buoyancy flux `F = H/(ρ c_p) +
//!   0.61·T·E/ρ`.
//! - WHERE THE AIR SINKS: the divergence of the climate's own surface wind; HOW FAST: the radiative–subsidence balance, the free
//!   troposphere cooled at the rate the surface's turbulent fluxes heat it on the body's mean (energy conserved),
//!   `Q_r = R̄·g/(c_p·p_s)`, sinking at `Q_r/γ` (`γ = Γ_d − Γ`, the climate's lapse against the dry adiabat).
//! - THE CAPPED LAYER (sinking air whose mixed layer reaches its condensation level): Lilly 1968's mass budget in steady state,
//!   the entrainment the subsidence, `w_e = 0.2·F/Δθ` (the entrainment ratio) with the jump `Δθ = γ·z_i`: the top
//!   `z_i = 0.2·F/Q_r`; the clouds fill the layer from the condensation level to the inversion, their tops flat under it.
//! - THE LIFTED AIR (rising, or a mixed layer under its condensation level): the mixed layer as deep as the condensation level,
//!   the clouds' tops where an ENTRAINING PARCEL's rise ends (Neggers, Siebesma & Jonker 2002, JAS 59, 1655:
//!   `dw/dz = B/w − εw`, `ε = η/(τ_c·w)`; τ_c 300 s, an Earth LES number; η each surface's own measured case, BOMEX's 0.9
//!   over the sea, SCMS's 1.2 over land, between them by the sea's share), its moist static energy and its water mixed toward
//!   the environment's, its buoyancy with its vapour and its condensate's weight; ITS CONDENSATE FREEZES between nought and
//!   −40 °C (the homogeneous freezing point) and gives its fusion heat (the liquid–ice static energy conserved; saturation
//!   over the mixed phase, Romps 2017's ice branch).
//! - THE BASES' SPREAD: the humidity's variance where the mixed layer meets the air over it (Sorbjan 2005, BLM 116, 467:
//!   `σ_q² = 0.175·(g_i·w*/N_i)²`, the interfacial layer's humidity gradient and buoyancy frequency, the layer 0.3 of the mixed
//!   layer's depth — Deardorff, Willis & Stockton 1980's measured 0.2–0.4, its middle — its jump and the stratification over
//!   it), turned into height by the dry adiabat's saturation rate `−d ln q_s/dz = (g/T)(L/(c_p R_v T) − 1/R_d)`; THE TOPS'
//!   SPREAD the rise of a parcel one such spread moister. ONLY THE MOIST TAIL MAKES CLOUD (Weckwerth et al. 1996: the bases
//!   match the moistest updrafts; Berg & Stull 2004): the parcels that condense are the share the climate's cover states, so
//!   the spread among THE CLOUDS is the Gaussian's tail past the cover's quantile, `√(1 + aλ − λ²)` of the whole (`a =
//!   Φ⁻¹(1 − C)`, `λ = φ(a)/C`) — the variance at the layer's top is mostly the dry air mixed down, and with it whole a 300 m
//!   cloud hung its bases a kilometre (MEASURED in the owner's view, 2026-11-01).
//!
//! The environment of the free troposphere: the climate's lapse over the mixed layer, its water the column's (the climate's
//! saturation of its saturated column) less the mixed layer's, decaying over the vapour's scale height under the lapse and the
//! air's own. MEASURED on the home planet (`climate_bench chain-bl`): capped layers 21 % of the sea's seasons and 5 % of land's,
//! their bases spread 40–130 m and their clouds a few hundred metres deep; the rising air's tops 0.5–6 km over the sea.
//!
//! **Example.** Sinking air over a warm sea, its surface heating the air by 20 mK·m/s against a free troposphere cooling at
//! 0.6 K/day: the layer's top 0.2·0.020/6.9·10⁻⁶ ≈ 580 m, its condensation level 430 m, a stratocumulus 150 m deep whose
//! bases spread some tens of metres; the same sea under converging air lifts a parcel to the level of its own rise's end.

use super::condensation::{condensation_level_m, saturation_pa};
use crate::gf::Gf;

/// The entrainment ratio: the buoyancy flux down through the layer's top over the surface's (Lilly 1968; Tennekes 1973).
const ENTRAINMENT_RATIO: f64 = 0.2;
/// Sorbjan 2005's constant of the humidity's variance at the mixed layer's top (free convection, LES).
const SORBJAN_CQ: f64 = 0.175;
/// The entrainment zone's thickness over the mixed layer's depth (Deardorff, Willis & Stockton 1980, J. Fluid Mech. 100, 41:
/// measured 0.2–0.4; its middle).
const ENTRAINMENT_ZONE_SHARE: f64 = 0.3;
/// Neggers, Siebesma & Jonker 2002's turnover of a cloud's mixing, s (an Earth LES number), and their two cases' η: BOMEX over
/// the sea, SCMS over land.
const TAU_C_S: f64 = 300.0;
const ETA_SEA: f64 = 0.9;
const ETA_LAND: f64 = 1.2;
/// The parcel's step, metres.
const STEP_M: f64 = 25.0;
/// The latent heat of vaporisation (the climate's), J/kg, and the vapour's gas constant, J/kg/K.
const L_J_KG: f64 = super::balance::LATENT_J_KG;
const R_V: f64 = super::vapour::R_VAPOUR;

/// ★ THE BODY'S AIR the law reads: gravity, the dry air's gas constant and heat capacity, the climate's lapse, the sea-level
/// pressure and the free troposphere's radiative cooling.
#[derive(Clone, Copy, Debug, Default)]
pub struct BodyAir {
    pub g: Gf,
    pub r_d: Gf,
    pub c_p: Gf,
    pub lapse_k_m: Gf,
    pub p_sea_pa: Gf,
    /// The free troposphere's radiative cooling, K/s (`Q_r = R̄·g/(c_p·p_s)`).
    pub cooling_k_s: Gf,
}

/// ★ ONE CELL'S SEASON the law reads.
#[derive(Clone, Copy, Debug)]
pub struct CellAir {
    /// The surface air's temperature at the sea's level, K, and the ground's height, m.
    pub t_sea_k: Gf,
    pub ground_m: Gf,
    /// The surface air's relative humidity (the energy balance's).
    pub rh: Gf,
    /// The surface's available energy, W/m², and its evaporation, kg/m²/s.
    pub available_w_m2: Gf,
    pub evaporation: Gf,
    /// The column's water over its saturated column (the climate's `r`).
    pub saturation: Gf,
    /// The surface wind's divergence, 1/s.
    pub divergence: Gf,
    /// The cell's sea share.
    pub sea: Gf,
    /// The season's cloud cover there (the climate's, the convective law's), nought to one.
    pub cover: Gf,
    /// The season's sunlight absorbed at the surface, W/m², and the day's noon over its mean ([`noon_factor`]).
    pub sunlit_w_m2: Gf,
    pub noon: Gf,
}

/// ★ THE DAY'S NOON OVER ITS MEAN: the sun's elevation's sine at noon, `cos(φ − δ)`, over its mean through the whole day
/// (`crate::seasons::sun::daily_mean_w_m2` at a unit flux) at the latitude and the declination given by their sines and
/// cosines; one where the sun does not rise (no day to peak).
#[must_use]
pub fn noon_factor(sin_lat: Gf, cos_lat: Gf, sin_dec: Gf, cos_dec: Gf) -> Gf {
    let mean = super::sun::daily_mean_w_m2(Gf::ONE, sin_lat, cos_lat, sin_dec, cos_dec);
    let noon = sin_lat * sin_dec + cos_lat * cos_dec;
    if (mean <= Gf::ZERO) | (noon <= Gf::ZERO) {
        return Gf::ONE;
    }
    noon / mean
}

/// ★ THE CLOUDS' COLUMN of a cell's season, metres: the bases' spread (one standard deviation), the clouds' depth over the
/// condensation level, the tops' spread (one standard deviation).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CloudColumn {
    pub spread_m: Gf,
    pub depth_m: Gf,
    pub top_spread_m: Gf,
}

/// ★ THE TAIL'S SPREAD (the truncated Gaussian's): the standard deviation of a standard normal's share `c` past its quantile
/// `a = Φ⁻¹(1 − c)`, `√(1 + aλ − λ²)` with `λ = φ(a)/c`; nought for no share, one for the whole. The quantile by Acklam's
/// rational approximation (its relative error under 1.2·10⁻⁹) through the fenced logarithm and root.
#[must_use]
pub fn tail_spread(c: Gf) -> Gf {
    if c <= Gf::ZERO {
        return Gf::ZERO;
    }
    if c >= Gf::ONE {
        return Gf::ONE;
    }
    let a = normal_quantile(Gf::ONE - c);
    let phi = (-(a * a) / Gf::TWO).exp() / Gf::from_f64((2.0 * std::f64::consts::PI).sqrt());
    let lambda = phi / c;
    (Gf::ONE + a * lambda - lambda * lambda)
        .greater(Gf::ZERO)
        .sqrt()
}

/// The standard normal's quantile at `p` in (0, 1) (Acklam's algorithm: a rational function in the middle, in `√(−2 ln p)` in
/// the tails).
fn normal_quantile(p: Gf) -> Gf {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    let poly = |k: &[f64], x: Gf| k.iter().fold(Gf::ZERO, |acc, &v| acc * x + Gf::from_f64(v));
    let low = Gf::from_f64(0.024_25);
    let tail = |q: Gf| {
        let x = (-(Gf::TWO * q.ln())).sqrt();
        poly(&C, x) / (poly(&D, x) * x + Gf::ONE)
    };
    if p < low {
        return tail(p);
    }
    if p > Gf::ONE - low {
        return -tail(Gf::ONE - p);
    }
    let q = p - Gf::HALF;
    let r = q * q;
    poly(&A, r) * q / (poly(&B, r) * r + Gf::ONE)
}

/// The specific humidity of vapour at `e_pa` in air at `p_pa`, with `eps = R_d/R_v`.
fn specific(e_pa: Gf, p_pa: Gf, eps: Gf) -> Gf {
    eps * e_pa / (p_pa - (Gf::ONE - eps) * e_pa)
}

/// The saturation specific humidity at `t_k` and `p_pa` (the vapour's pressure held under half the air's).
fn saturated(t_k: Gf, p_pa: Gf, eps: Gf) -> Gf {
    specific(saturation_pa(t_k).lesser(Gf::HALF * p_pa), p_pa, eps)
}

/// The melting point and the homogeneous freezing point of water, K, and the latent heat of fusion at the triple point,
/// J/kg (Romps 2017's `E0s`).
const MELTING_K: f64 = 273.15;
const HOMOGENEOUS_K: f64 = 233.15;
const FUSION_J_KG: f64 = 0.3337e6;

/// ★ THE CONDENSATE'S ICE SHARE at `t_k`: nought at the melting point, one at the homogeneous freezing point, linear between
/// (the mixed phase).
fn ice_share(t_k: Gf) -> Gf {
    ((Gf::from_f64(MELTING_K) - t_k) / Gf::from_f64(MELTING_K - HOMOGENEOUS_K))
        .clamp(Gf::ZERO, Gf::ONE)
}

/// The saturation specific humidity over the mixed phase at `t_k` and `p_pa`: liquid's and ice's by the ice share.
fn saturated_mixed(t_k: Gf, p_pa: Gf, eps: Gf) -> Gf {
    let f = ice_share(t_k);
    let ice = specific(
        super::condensation::saturation_ice_pa(t_k).lesser(Gf::HALF * p_pa),
        p_pa,
        eps,
    );
    (Gf::ONE - f) * saturated(t_k, p_pa, eps) + f * ice
}

/// ★ THE CLOUDS' COLUMN of one cell's season ([`CloudColumn`]) under the body's air.
#[must_use]
pub fn cloud_column(air: &BodyAir, cell: &CellAir) -> CloudColumn {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let l = Gf::from_f64(L_J_KG);
    let r_v = Gf::from_f64(R_V);
    let eps = r_d / r_v;
    let gamma_d = g / c_p;
    let gamma = gamma_d - air.lapse_k_m;
    // A body with no lapse has no free troposphere over a mixed layer (no air: no clouds to stand).
    if air.lapse_k_m <= Gf::ZERO {
        return CloudColumn {
            spread_m: Gf::ZERO,
            depth_m: Gf::ZERO,
            top_spread_m: Gf::ZERO,
        };
    }
    let t = cell.t_sea_k - air.lapse_k_m * cell.ground_m;
    let p = air.p_sea_pa * (-(g * cell.ground_m) / (r_d * Gf::HALF * (cell.t_sea_k + t))).exp();
    let rh = cell.rh.clamp(Gf::from_f64(1.0e-3), Gf::ONE);
    let q = specific(rh * saturation_pa(t), p, eps);
    let rho = p / (r_d * t * (Gf::ONE + Gf::from_f64(0.61) * q));
    // The day's height: the land's noon surplus of sunlight, shared by its daily evaporative fraction (its domain nought to
    // one: a day that evaporates more than its whole available energy gives the surplus to evaporation, one that evaporates
    // none to the sensible heat).
    let surplus = cell.sunlit_w_m2 * (cell.noon - Gf::ONE).greater(Gf::ZERO) * (Gf::ONE - cell.sea);
    let fraction = if cell.available_w_m2 > Gf::ZERO {
        (l * cell.evaporation / cell.available_w_m2).clamp(Gf::ZERO, Gf::ONE)
    } else {
        Gf::ZERO
    };
    let evaporation = cell.evaporation + fraction * surplus / l;
    let sensible = cell.available_w_m2 - l * cell.evaporation + (Gf::ONE - fraction) * surplus;
    let flux = sensible / (rho * c_p) + Gf::from_f64(0.61) * t * evaporation / rho;
    let z_lcl = condensation_level_m(p, t, rh, g);
    // The free troposphere's water over a mixed layer `z` deep: the column's less the mixed layer's, decaying over the
    // vapour's scale height and the air's own.
    let h0 = r_v * t * t / (l * air.lapse_k_m);
    let column = cell.saturation * saturation_pa(t) * h0 / (r_v * t);
    let above = |z: Gf| -> Gf {
        let t_top = t - gamma_d * z;
        let p_top = p * (t_top / t).powf(g / (r_d * gamma_d));
        let h_eff = Gf::ONE / (Gf::ONE / h0 + g / (r_d * t_top));
        (column - rho * q * z).greater(Gf::ZERO) / (p_top / (r_d * t_top) * h_eff)
    };
    // The humidity's spread where a mixed layer `z` deep meets the air over it, its temperature jump `jump`.
    // (No thermals with no buoyancy flux; no stratification over an absolutely unstable lapse.)
    let spread_q = |z: Gf, jump: Gf| -> Gf {
        if (flux <= Gf::ZERO) | (gamma <= Gf::ZERO) {
            return Gf::ZERO;
        }
        let w_star = (g / t * flux * z).powf(Gf::ONE / Gf::from_i64(3));
        let delta = Gf::from_f64(ENTRAINMENT_ZONE_SHARE) * z;
        let n = (g / t * (jump / delta + gamma)).sqrt();
        Gf::from_f64(SORBJAN_CQ).sqrt() * (q - above(z)).abs() / delta * w_star / n
    };
    // A humidity spread as the bases' spread: the dry adiabat's saturation rate at the condensation level.
    let t_lcl = t - gamma_d * z_lcl;
    let rate = g / t_lcl * (l / (c_p * r_v * t_lcl) - Gf::ONE / r_d);
    // (The clouds' share of the parcels: the spread among them, [`tail_spread`].)
    let tail = tail_spread(cell.cover);
    let as_height = |sq: Gf| tail * sq / (q * rate);
    let cooling = air.cooling_k_s;
    let z_i = Gf::from_f64(ENTRAINMENT_RATIO) * flux / cooling;
    if (cell.divergence > Gf::ZERO) & (flux > Gf::ZERO) & (cooling > Gf::ZERO) & (z_i > z_lcl) {
        return CloudColumn {
            spread_m: as_height(spread_q(z_i, gamma * z_i)),
            depth_m: z_i - z_lcl,
            top_spread_m: Gf::ZERO,
        };
    }
    // The lifted air: the mixed layer as deep as the condensation level, the clouds' tops by the entraining parcel.
    let sq = spread_q(z_lcl, Gf::ZERO);
    let eta = Gf::from_f64(ETA_SEA) * cell.sea + Gf::from_f64(ETA_LAND) * (Gf::ONE - cell.sea);
    let parcel = Parcel {
        air,
        t,
        p,
        q,
        rh,
        z_ml: z_lcl,
        q_above: above(z_lcl),
        h0,
        flux,
        eta,
    };
    let top = parcel.top(Gf::ZERO);
    let moist = parcel.top(sq);
    CloudColumn {
        spread_m: as_height(sq),
        depth_m: top - z_lcl,
        top_spread_m: tail * (moist - top),
    }
}

/// ★ THE SURFACE WIND'S DIVERGENCE per cell of `grid`, 1/s: centred differences on the latitude–longitude grid (the columns
/// wrap; a pole's row takes the one-sided difference toward the equator).
#[must_use]
pub fn divergence(grid: &super::grid::ClimateGrid, east: &[Gf], north: &[Gf]) -> Vec<Gf> {
    let (rows, cols) = (grid.rows, grid.cols);
    let pi = Gf::from_f64(std::f64::consts::PI);
    let d_lat = pi / Gf::from_i64(rows as i64);
    let d_lon = Gf::TWO * pi / Gf::from_i64(cols as i64);
    let a = grid.radius_m;
    (0..grid.len())
        .map(|c| {
            let (r, k) = (c / cols, c % cols);
            let du = (east[r * cols + (k + 1) % cols] - east[r * cols + (k + cols - 1) % cols])
                / (Gf::TWO * a * grid.cos_lat[r] * d_lon);
            let (r0, r1) = (r.saturating_sub(1), (r + 1).min(rows - 1));
            let dv = (north[r1 * cols + k] * grid.cos_lat[r1]
                - north[r0 * cols + k] * grid.cos_lat[r0])
                / (Gf::from_i64((r1 - r0) as i64) * a * d_lat * grid.cos_lat[r]);
            du + dv
        })
        .collect()
}

/// ★ THE CLOUDS' COLUMNS of a body's climate (ruling B162; the climate record's version 9, the day's height and the ice, B163):
/// each season's bases' spread, the clouds' depth over their condensation level and the tops' spread per cell, whole metres
/// held inside their words, season after season — the law ([`cloud_column`]) on the chain's last call (`state`), on `threads`
/// threads (each cell its own: the same bytes on any number). The free troposphere's cooling is the body's mean available
/// energy at the surface (every season, every cell by its area) over its air's mass.
#[must_use]
pub fn columns(
    body: &crate::BodyDefinition,
    words: &crate::solve::SolveWords,
    lattice: &crate::macro_lattice::MacroLattice,
    state: &super::chain::SeasonState,
    threads: usize,
) -> [Vec<u16>; 3] {
    let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
    let mu = Gf::from_i64(i64::from(words.mu_q8.unwrap_or(0)))
        * Gf::from_f64(crate::climate::MU_Q8_KG_MOL);
    let r_d = Gf::from_f64(crate::climate::GAS_CONSTANT_J_MOL_K) / mu.greater(Gf::from_f64(1.0e-9));
    let c_p = Gf::from_f64(3.5) * r_d;
    let p_sea = super::balance::balance_words(body, words).p_surf_pa;
    let grid = super::grid::ClimateGrid::new(lattice.radius_m(), super::chain::CLIMATE_ROWS);
    let n = grid.len();
    let (mut sum, mut total) = (Gf::ZERO, Gf::ZERO);
    for air in &state.last_season_air {
        for (c, a) in air.available_w_m2.iter().enumerate() {
            sum += *a * grid.area[grid.row(c)];
            total += grid.area[grid.row(c)];
        }
    }
    let mean = sum / total.greater(Gf::ONE);
    let air = BodyAir {
        g,
        r_d,
        c_p,
        lapse_k_m: crate::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8),
        p_sea_pa: p_sea,
        cooling_k_s: mean * g / (c_p * p_sea.greater(Gf::ONE)),
    };
    let divergences: Vec<Vec<Gf>> = state
        .last_season_winds
        .iter()
        .map(|w| {
            let east: Vec<Gf> = w
                .cell_east
                .iter()
                .zip(&w.dep_east)
                .map(|(a, b)| *a + *b)
                .collect();
            let north: Vec<Gf> = w
                .cell_north
                .iter()
                .zip(&w.dep_north)
                .map(|(a, b)| *a + *b)
                .collect();
            divergence(&grid, &east, &north)
        })
        .collect();
    let seasons = state.last_season_air.len();
    // The day's noon over its mean per season and row: the season's centre on the year, the declination by the tilt.
    let cos_tilt =
        Gf::from_i64(i64::from(words.obliquity_cos_q1024.unwrap_or(1_024))) / Gf::from_i64(1_024);
    let sin_tilt = (Gf::ONE - cos_tilt * cos_tilt).greater(Gf::ZERO).sqrt();
    let circle = super::sun::year_circle(super::chain::SEASONS_SHIFT + 1);
    let noons: Vec<Vec<Gf>> = (0..seasons)
        .map(|s| {
            // The season's centre: angle `2π·(s + ½)/seasons`, the circle's odd point `2s + 1`.
            let sin_dec = sin_tilt * circle[(2 * s + 1) % circle.len()].1;
            let cos_dec = (Gf::ONE - sin_dec * sin_dec).greater(Gf::ZERO).sqrt();
            (0..grid.rows)
                .map(|r| noon_factor(grid.sin_lat[r], grid.cos_lat[r], sin_dec, cos_dec))
                .collect()
        })
        .collect();
    let whole = |v: Gf| (v + Gf::HALF).to_i64_floor().clamp(0, i64::from(u16::MAX)) as u16;
    let all = crate::par::map(seasons * n, threads, |i| {
        let (s, c) = (i / n, i % n);
        let season = &state.last_season_air[s];
        let column = cloud_column(
            &air,
            &CellAir {
                t_sea_k: season.t_k[c],
                ground_m: state.last_height_m[c],
                rh: state.last_rh[c],
                available_w_m2: season.available_w_m2[c],
                evaporation: season.evaporation[c],
                saturation: state.last_season_saturation[s][c],
                divergence: divergences[s][c],
                sea: state.last_sea_share[c],
                cover: super::cover::convective_cover(season.rain[c]),
                sunlit_w_m2: season.sunlit_w_m2[c],
                noon: noons[s][grid.row(c)],
            },
        );
        [column.spread_m, column.depth_m, column.top_spread_m].map(whole)
    });
    std::array::from_fn(|k| all.iter().map(|v| v[k]).collect())
}

/// An entraining parcel's start and environment ([`cloud_column`]'s lifted air).
struct Parcel<'a> {
    air: &'a BodyAir,
    /// The surface air's temperature, pressure, specific and relative humidity.
    t: Gf,
    p: Gf,
    q: Gf,
    rh: Gf,
    /// The mixed layer's top (the mean parcel's condensation level), the free troposphere's water over it and its scale
    /// height, the surface's buoyancy flux, the mixing's η.
    z_ml: Gf,
    q_above: Gf,
    h0: Gf,
    flux: Gf,
    eta: Gf,
}

impl Parcel<'_> {
    /// ★ THE TOP over the ground of a parcel `extra` moister than the surface air: where its rise ends.
    fn top(&self, extra: Gf) -> Gf {
        let (g, r_d, c_p) = (self.air.g, self.air.r_d, self.air.c_p);
        let l = Gf::from_f64(L_J_KG);
        let r_v = Gf::from_f64(R_V);
        let eps = r_d / r_v;
        let gamma_d = g / c_p;
        let lapse = self.air.lapse_k_m;
        let q_s = self.q + extra;
        let rh = (q_s / saturated(self.t, self.p, eps))
            .lesser(Gf::ONE)
            .greater(self.rh);
        let z_lcl = condensation_level_m(self.p, self.t, rh, g);
        let t_ml = self.t - gamma_d * self.z_ml;
        let p_ml = self.p * (t_ml / self.t).powf(g / (r_d * gamma_d));
        // The environment at `z`: the mixed layer (dry adiabatic, the surface air's water) to its top, the lapse over it.
        let env = |z: Gf| -> (Gf, Gf, Gf) {
            if z <= self.z_ml {
                let te = self.t - gamma_d * z;
                return (te, self.p * (te / self.t).powf(g / (r_d * gamma_d)), self.q);
            }
            let te = t_ml - lapse * (z - self.z_ml);
            let pe = p_ml * (te / t_ml).powf(g / (r_d * lapse));
            let qe = (self.q_above * (-(z - self.z_ml) / self.h0).exp())
                .lesser(saturated_mixed(te, pe, eps));
            (te, pe, qe)
        };
        let w0 = if self.flux > Gf::ZERO {
            (g / self.t * self.flux * z_lcl).powf(Gf::ONE / Gf::from_i64(3))
        } else {
            Gf::ZERO
        };
        let mut t_p = self.t - gamma_d * z_lcl;
        let mut h_p = c_p * t_p + g * z_lcl + l * q_s;
        let mut q_t = q_s;
        let mut w2 = w0 * w0;
        let mut z = z_lcl;
        let step = Gf::from_f64(STEP_M);
        let tau = Gf::from_f64(TAU_C_S);
        loop {
            let next = z + step;
            let (te, pe, qe) = env(next);
            if (te <= Gf::ZERO) | !te.is_finite() {
                return z;
            }
            z = next;
            let w = w2.greater(Gf::ZERO).sqrt().greater(Gf::from_f64(1.0e-3));
            let mix = (-(self.eta * step / (tau * w))).exp();
            let h_e = c_p * te + g * z + l * qe;
            h_p = h_e + (h_p - h_e) * mix;
            q_t = qe + (q_t - qe) * mix;
            // Saturated where its water passes saturation at its energy's dry temperature: the liquid–ice static energy
            // `c_p·T + g·z + L_v·q_v − L_f·f_ice(T)·q_c` held, Newton's steps from the last (the slope by a hundredth of a
            // kelvin).
            let dry = (h_p - g * z - l * q_t) / c_p;
            let q_v = if q_t > saturated_mixed(dry, pe, eps) {
                let lf = Gf::from_f64(FUSION_J_KG);
                let energy = |t: Gf| {
                    let qv = saturated_mixed(t, pe, eps).lesser(q_t);
                    c_p * t + l * qv - lf * ice_share(t) * (q_t - qv) - (h_p - g * z)
                };
                let dt = Gf::from_f64(0.01);
                for _ in 0..6 {
                    let e0 = energy(t_p);
                    let slope = (energy(t_p + dt) - e0) / dt;
                    t_p -= e0 / slope;
                }
                saturated_mixed(t_p, pe, eps).lesser(q_t)
            } else {
                t_p = dry;
                q_t
            };
            let q_l = (q_t - q_v).greater(Gf::ZERO);
            let tv_p = t_p * (Gf::ONE + Gf::from_f64(0.61) * q_v - q_l);
            let tv_e = te * (Gf::ONE + Gf::from_f64(0.61) * qe);
            let b = g * (tv_p - tv_e) / tv_e;
            w2 += Gf::TWO * (b - self.eta / tau * w) * step;
            if w2 <= Gf::ZERO {
                return z;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn earthlike() -> BodyAir {
        let g = Gf::from_f64(9.81);
        let r_d = Gf::from_f64(287.04);
        let c_p = Gf::from_f64(3.5) * r_d;
        BodyAir {
            g,
            r_d,
            c_p,
            lapse_k_m: Gf::from_f64(0.666) * g / c_p,
            p_sea_pa: Gf::from_f64(101_325.0),
            cooling_k_s: Gf::from_f64(0.8 / 86_400.0),
        }
    }

    fn sea(divergence: f64, available: f64, evaporation: f64) -> CellAir {
        CellAir {
            t_sea_k: Gf::from_f64(298.0),
            ground_m: Gf::ZERO,
            rh: Gf::from_f64(0.8),
            available_w_m2: Gf::from_f64(available),
            evaporation: Gf::from_f64(evaporation),
            saturation: Gf::from_f64(0.6),
            divergence: Gf::from_f64(divergence),
            sea: Gf::ONE,
            cover: Gf::from_f64(0.3),
            sunlit_w_m2: Gf::from_f64(180.0),
            noon: Gf::from_f64(2.5),
        }
    }

    /// ★ THE DAY'S NOON OVER ITS MEAN: at the equinox on the equator the sun's sine peaks at one against a mean of 1/π (π);
    /// a polar night has no noon (one).
    #[test]
    fn the_noon_is_the_suns_own_peak_over_its_mean() {
        let at_equinox = noon_factor(Gf::ZERO, Gf::ONE, Gf::ZERO, Gf::ONE).to_f64();
        assert!(
            (at_equinox - std::f64::consts::PI).abs() < 1.0e-9,
            "{at_equinox}"
        );
        let (s, c) = (Gf::from_f64(0.9), Gf::from_f64((1.0f64 - 0.81).sqrt()));
        let (sd, cd) = (Gf::from_f64(-0.5), Gf::from_f64(0.75f64.sqrt()));
        assert_eq!(noon_factor(s, c, sd, cd), Gf::ONE);
    }

    /// ★ THE LAND'S DAY RAISES ITS THERMALS: the same air over land with the noon's surplus stands a cloud no lower than at
    /// the day's mean; ice forms past the melting point and is whole past the homogeneous freezing point.
    #[test]
    fn the_lands_day_and_the_ice_feed_the_clouds() {
        let land = |noon: f64| CellAir {
            sea: Gf::ZERO,
            noon: Gf::from_f64(noon),
            ..sea(-2.0e-6, 120.0, 2.0e-5)
        };
        let mean = cloud_column(&earthlike(), &land(1.0));
        let noon = cloud_column(&earthlike(), &land(2.5));
        assert!(noon.depth_m >= mean.depth_m, "{noon:?} {mean:?}");
        assert_eq!(ice_share(Gf::from_f64(280.0)), Gf::ZERO);
        assert_eq!(ice_share(Gf::from_f64(220.0)), Gf::ONE);
        assert!((ice_share(Gf::from_f64(253.15)).to_f64() - 0.5).abs() < 1.0e-9);
        // A day that evaporates past its available energy, and a night's: the fraction's own ends.
        let wet = cloud_column(
            &earthlike(),
            &CellAir {
                evaporation: Gf::from_f64(1.0e-4),
                ..land(2.5)
            },
        );
        let night = cloud_column(
            &earthlike(),
            &CellAir {
                available_w_m2: Gf::from_f64(-20.0),
                ..land(2.5)
            },
        );
        assert!(wet.depth_m >= Gf::ZERO && night.depth_m >= Gf::ZERO);
    }

    /// ★ THE TAIL'S SPREAD: half a standard normal past its median keeps √(1 − 2/π) of the spread; a tenth past its quantile
    /// about 0.41; none and all at the ends.
    #[test]
    fn the_tails_spread_is_the_truncated_gaussians() {
        let half = tail_spread(Gf::HALF).to_f64();
        assert!(
            (half - (1.0 - 2.0 / std::f64::consts::PI).sqrt()).abs() < 1.0e-6,
            "{half}"
        );
        let tenth = tail_spread(Gf::from_f64(0.1)).to_f64();
        assert!((tenth - 0.4127).abs() < 2.0e-3, "{tenth}");
        let thin = tail_spread(Gf::from_f64(0.01)).to_f64();
        assert!(thin > 0.2 && thin < 0.35, "{thin}");
        let full = tail_spread(Gf::from_f64(0.99)).to_f64();
        assert!(full > 0.8 && full < 1.0, "{full}");
        assert_eq!(tail_spread(Gf::ZERO), Gf::ZERO);
        assert_eq!(tail_spread(Gf::ONE), Gf::ONE);
    }

    /// ★ THE CAPPED LAYER: sinking air whose mixed layer passes its condensation level holds a cloud from that level to the
    /// inversion, its top flat, its bases spread by the humidity jump over the layer.
    #[test]
    fn a_capped_layer_holds_a_flat_topped_cloud_with_spread_bases() {
        let c = cloud_column(&earthlike(), &sea(2.0e-6, 200.0, 4.0e-5));
        assert!(
            c.depth_m.to_f64() > 50.0 && c.depth_m.to_f64() < 3_000.0,
            "{c:?}"
        );
        assert_eq!(c.top_spread_m, Gf::ZERO);
        assert!(
            c.spread_m.to_f64() > 1.0 && c.spread_m.to_f64() < 1_000.0,
            "{c:?}"
        );
    }

    /// ★ THE RISING AIR: a parcel lifted from the condensation level rises to where its buoyancy and its mixing end; a moister
    /// parcel rises no lower; the bases spread.
    #[test]
    fn rising_air_lifts_an_entraining_parcel_and_a_moister_one_rises_higher() {
        let c = cloud_column(&earthlike(), &sea(-2.0e-6, 200.0, 4.0e-5));
        assert!(
            c.depth_m.to_f64() >= STEP_M && c.depth_m.to_f64() < 20_000.0,
            "{c:?}"
        );
        assert!(c.top_spread_m >= Gf::ZERO, "{c:?}");
        assert!(c.spread_m > Gf::ZERO, "{c:?}");
        // The land's mixing (SCMS's η) stops a parcel no higher than the sea's.
        let land = cloud_column(
            &earthlike(),
            &CellAir {
                sea: Gf::ZERO,
                noon: Gf::ONE,
                ..sea(-2.0e-6, 200.0, 4.0e-5)
            },
        );
        assert!(land.depth_m <= c.depth_m, "{land:?} {c:?}");
    }

    /// ★ A COOLED SURFACE (no buoyancy flux) lifts no thermals: the bases do not spread, the parcel starts at rest.
    #[test]
    fn a_cooled_surface_spreads_no_bases() {
        let c = cloud_column(&earthlike(), &sea(2.0e-6, -50.0, 0.0));
        assert_eq!(c.spread_m, Gf::ZERO);
        assert_eq!(c.top_spread_m, Gf::ZERO);
        assert!(c.depth_m >= Gf::ZERO);
    }

    /// ★ A SINKING LAYER UNDER ITS CONDENSATION LEVEL (a weak flux) is lifted air; a body with no cooling caps nothing.
    #[test]
    fn a_shallow_sinking_layer_and_a_body_without_cooling_lift_their_clouds() {
        let shallow = cloud_column(&earthlike(), &sea(2.0e-6, 30.0, 1.0e-5));
        assert!(shallow.depth_m >= Gf::ZERO);
        let air = BodyAir {
            cooling_k_s: Gf::ZERO,
            ..earthlike()
        };
        let c = cloud_column(&air, &sea(2.0e-6, 200.0, 4.0e-5));
        assert!(c.depth_m >= Gf::ZERO);
        // A column drier than its mixed layer holds no water over it.
        let dry = cloud_column(
            &earthlike(),
            &CellAir {
                saturation: Gf::from_f64(0.01),
                ..sea(-2.0e-6, 200.0, 4.0e-5)
            },
        );
        assert!(dry.spread_m > Gf::ZERO);
    }

    /// ★ A PARCEL IN AN ABSOLUTELY UNSTABLE COLUMN rises until its environment's temperature leaves the scale: the loop ends,
    /// and no stratification spreads its bases; a body with no lapse stands no cloud.
    #[test]
    fn a_parcel_in_an_unbounded_warm_column_ends_at_the_scales_floor() {
        let air = BodyAir {
            lapse_k_m: Gf::from_f64(0.03),
            ..earthlike()
        };
        let c = cloud_column(
            &air,
            &CellAir {
                rh: Gf::ONE,
                ..sea(-2.0e-6, 400.0, 1.0e-4)
            },
        );
        assert!(c.depth_m >= Gf::ZERO, "{c:?}");
        assert_eq!(c.spread_m, Gf::ZERO);
        let none = BodyAir {
            lapse_k_m: Gf::ZERO,
            ..earthlike()
        };
        let c = cloud_column(&none, &sea(-2.0e-6, 200.0, 4.0e-5));
        assert_eq!(c.depth_m, Gf::ZERO);
    }
}
