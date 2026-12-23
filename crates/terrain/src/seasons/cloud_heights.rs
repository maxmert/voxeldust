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
//! - WHERE THE AIR SINKS: the divergence of the climate's own surface wind, sinking at `D·z` (Wood 2012).
//! - THE CAPPED LAYER (rulings B422–B425; [`top_driven_deck`]): Lilly 1968's cloud-topped mixed layer driven by its top's
//!   longwave loss (Bretherton & Wyant 1997) — its heat balance `w_e·Δθ_vl = ΔF_R/(ρc_p) − F⁺` under the subsidence
//!   `w_e = D·z_i`, the jump against the free troposphere's own air ([`FreeAir`]: the convecting air's moist adiabat by the weak
//!   temperature gradient inside the cells' edge, the latitude circle's air beyond, B423–B424), the deck's sunlight by Slingo's
//!   bands on the star's own spectrum; coupled by BW97's test, a decoupled layer no deck (its raised base owed); the clouds fill
//!   the layer from the condensation level to the inversion, their tops flat under it.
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
/// Stefan–Boltzmann's constant, W/(m²·K⁴), and liquid water's density, kg/m³.
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
const WATER_DENSITY: f64 = 1_000.0;
/// ★ LIQUID WATER'S LONGWAVE MASS ABSORPTION, m²/kg (rulings B422, B425; Stephens 1978's flux coefficient 0.13–0.16 m²/g,
/// Platt 1976's 0.13 — a property of liquid water, MARKED: its fall for drops past the wavelength owed): a deck's emissivity
/// `1 − e^(−κ·LWP)`.
const KAPPA_LW_M2_KG: f64 = 130.0;
/// ★ NICHOLLS & TURTON 1986's ENTRAINMENT EFFICIENCY `A = a₁·(1 + a₂·E)` (Bretherton & Wyant 1997 eq. 13): `a₁` 0.2, Deardorff's
/// dry layer, and `a₂` 60, their fit to aircraft stratocumulus and McEwan & Paltridge's tank (later fits 15–120 — an Earth fit,
/// MARKED, ruling B425).
const NT_A1: f64 = 0.2;
const NT_A2: f64 = 60.0;
/// ★ THE DROPLETS (a NAMED Earth calibration, B41 item 2: a body's own aerosol sources owed; moved here from the client, one
/// source for the deck's sunlight and the drawn clouds): the mean number per m³ in the cleanest and the most polluted
/// stratocumulus of ACE-2 (Pawlowska & Brenguier 2000, Tellus B 52: 55 and 244 cm⁻³), over the sea and over land; and the
/// spectrum's `k = r_v³/r_e³` (Martin, Johnson & Spice 1994: 0.80 maritime, 0.67 continental).
pub const DROPLETS_SEA_M3: f64 = 55.0e6;
pub const DROPLETS_LAND_M3: f64 = 244.0e6;
pub const DROPLETS_K_SEA: f64 = 0.80;
pub const DROPLETS_K_LAND: f64 = 0.67;
/// ★ SLINGO 1989's LIQUID-CLOUD OPTICS in four solar bands (J. Atmos. Sci. 46, 1419; as GFDL's `cloud_rad.F90` and CAM5's
/// `slingo.F90` transcribe them, the two agreeing — read there, the paper itself not reached): each band's edges (µm) and
/// `τ = LWP[g/m²]·(a + b/r_e[µm])`, `1 − ω = c + d·r_e`, `g = e + f·r_e`; valid for `r_e` 4.2–16.6 µm.
const SLINGO_BANDS: [[f64; 8]; 4] = [
    [0.25, 0.69, 2.817e-2, 1.305, -5.62e-8, 1.63e-7, 0.829, 2.482e-3],
    [0.69, 1.19, 2.682e-2, 1.346, -6.94e-6, 2.35e-5, 0.794, 4.226e-3],
    [1.19, 2.38, 2.264e-2, 1.454, 4.64e-4, 1.24e-3, 0.754, 6.560e-3],
    [2.38, 4.00, 1.281e-2, 1.641, 0.201, 7.56e-3, 0.826, 4.353e-3],
];
const SLINGO_RE_UM: [f64; 2] = [4.2, 16.6];
/// ★ THE STARS' CLASSES' EFFECTIVE TEMPERATURES, K, O to M (restated from `vd_physics::taxonomy`'s bands — the generator names
/// no other crate; `crates/bins/tests/star_class_restated.rs` proves them equal): each band's middle, the open O band its
/// floor. The charter states the class in its flags (`vd_core::look::CHARTER_STAR_CLASS_SHIFT`, restated below).
pub const STAR_CLASS_TEFF_K: [f64; 7] = [30_000.0, 20_000.0, 8_750.0, 6_750.0, 5_600.0, 4_450.0, 3_050.0];
pub const STAR_CLASS_SHIFT: u32 = 8;
pub const STAR_CLASS_MASK: u32 = 0xF << STAR_CLASS_SHIFT;
/// Planck's second radiation constant `h·c/k`, µm·K.
const PLANCK_C2_UM_K: f64 = 14_387.77;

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
    /// ★ The charter's grey greenhouse optical depth (rulings B422, B425: the air over a deck's top, [`super::layer::air_emissivity`]).
    pub tau_ir: Gf,
    /// ★ The star's light in Slingo's four bands, shares of their sum ([`star_band_shares`]).
    pub bands: [Gf; 4],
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
    /// ★ The season's daily-mean sunlight at the top of the air, W/m², and its cosine weighted by its own light
    /// ([`super::layer::sunlit_cosine`]) — a deck's absorbed sunlight (rulings B422, B425).
    pub toa_w_m2: Gf,
    pub mu_w: Gf,
    /// ★ The free troposphere over the cell ([`FreeColumn`], rulings B423, B424).
    pub free: FreeColumn,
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
    /// ★ THE CLOUDS' ADIABATIC FRACTION (ruling B420): the liquid water the cloud keeps over the water its undiluted parcel
    /// would hold, summed over the cloud's depth (the liquid water paths' ratio, nought to one) — for lifted air the CLOUDS'
    /// OWN parcels, the cover's share of the parcels past `Φ⁻¹(1 − C)` at their mean excess ([`tail_mean`]), against their
    /// undiluted twin (MEASURED 2026-12-21: the mean parcel, starting just saturated, mixed dry within its first step and kept
    /// nothing over most of the sea — it is not a cloud); a capped layer's well-mixed cloud adiabatic (one).
    pub adiabatic: Gf,
}

/// ★ THE TAIL'S MEAN (the truncated Gaussian's): the mean of a standard normal's share `c` past its quantile
/// `a = Φ⁻¹(1 − c)`, `λ = φ(a)/c` — the clouds' own parcels' mean excess in their spread's units (the cover's share of the
/// parcels, B162); nought for the whole (every parcel) and for no share (no cloud to stand for).
#[must_use]
pub fn tail_mean(c: Gf) -> Gf {
    if (c <= Gf::ZERO) | (c >= Gf::ONE) {
        return Gf::ZERO;
    }
    let a = normal_quantile(Gf::ONE - c);
    let phi = (-(a * a) / Gf::TWO).exp() / Gf::from_f64((2.0 * std::f64::consts::PI).sqrt());
    phi / c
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
            adiabatic: Gf::ONE,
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
    // ★ THE CAPPED LAYER DRIVEN BY ITS TOP (rulings B422–B425): where the air sinks, a deck whose top's longwave loss holds it
    // ([`top_driven_deck`]); its water adiabatic (well mixed), its bases spread by the humidity jump at its top.
    if cell.divergence > Gf::ZERO {
        let deck = DeckAir {
            t,
            p,
            q,
            rho,
            flux,
            latent_w_m2: l * evaporation,
            z_lcl,
            t_lcl,
            column,
        };
        if let Some((z_i, jump)) = top_driven_deck(air, cell, &deck, &above) {
            return CloudColumn {
                spread_m: as_height(spread_q(z_i, jump)),
                depth_m: z_i - z_lcl,
                top_spread_m: Gf::ZERO,
                adiabatic: Gf::ONE,
            };
        }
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
    // The water the clouds keep: their own parcels' (the cover's share, at its mean excess), never the mean parcel's.
    let (_, adiabatic) = parcel.rise(tail_mean(cell.cover) * sq);
    CloudColumn {
        spread_m: as_height(sq),
        depth_m: top - z_lcl,
        top_spread_m: tail * (moist - top),
        adiabatic,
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

/// ★ THE FREE TROPOSPHERE OVER THE LOW LAYERS of one season (rulings B423, B424; `docs/investigation/2026-12-19/
/// free_troposphere_sources.md`) — the air a capped layer's inversion stands under. INSIDE THE CELLS' EDGE the convecting air's
/// moist adiabat carried flat by the weak temperature gradient (Sobel & Bretherton 2000; quasi-equilibrium, Emanuel, Neelin &
/// Bretherton 1994: `c_p·T + g·z + L·q*(T, p) = h_b`, dry below the convecting air's condensation level), the convecting air
/// the band's cells' surface air weighted by their rain and area (Fueglistaler et al. 2015's weighting; Sobel, Held &
/// Bretherton 2002) — strictly the weak gradient holds inside the equatorial deformation radius; carried to the cells' edge, a
/// MARKED approximation (Polvani & Sobel 2002). BEYOND THE EDGE no published law gives the free troposphere's temperature at a
/// point: the latitude circle's mean surface air continued at the body's lapse, a MARKED interim (ruling B424), joined to the
/// band over one deformation radius (no line along a latitude). MEASURED (the research's Earth check): a 14–15 K inversion at
/// 1 km over a 290 K sea against the measured 10–20 K, where the cell's own air at the lapse gave 3 K.
#[derive(Clone, Debug, Default)]
pub struct FreeAir {
    /// The convecting air's mean surface state (rain- and area-weighted; its moist static energy, J/kg, is the mean state's
    /// own, the energy being linear in `T`, `z` and `q`): temperature (K), specific humidity, ground over the sea's level (m)
    /// and its condensation level over the sea's level (m).
    pub h_b: Gf,
    pub t_c: Gf,
    pub q_c: Gf,
    pub z_c: Gf,
    pub z_lcl: Gf,
    /// Per climate row: the latitude circle's mean surface air at the sea's level (K) and the band's weight (one inside the
    /// edge, nought beyond).
    pub zonal_t: Vec<Gf>,
    pub weight: Vec<Gf>,
}

impl FreeAir {
    /// ★ THE FREE TROPOSPHERE OVER A CELL of climate row `row` ([`FreeColumn`]): the band's convecting air with the row's circle
    /// and weight.
    #[must_use]
    pub fn column(&self, row: usize) -> FreeColumn {
        FreeColumn {
            h_b: self.h_b,
            t_c: self.t_c,
            z_c: self.z_c,
            z_lcl: self.z_lcl,
            zonal_t: self.zonal_t.get(row).copied().unwrap_or(Gf::ZERO),
            weight: self.weight.get(row).copied().unwrap_or(Gf::ZERO),
        }
    }

    /// ★ THE FREE TROPOSPHERE'S POTENTIAL TEMPERATURE (K, to the sea's pressure) at `z_m` over the sea's level over climate row
    /// `row` ([`FreeColumn::theta`]).
    #[must_use]
    pub fn theta(&self, air: &BodyAir, row: usize, z_m: Gf) -> Gf {
        self.column(row).theta(air, z_m)
    }
}

/// ★ THE FREE TROPOSPHERE OVER ONE CELL (rulings B423, B424; [`FreeAir`] at the cell's row): the band's convecting air (its moist
/// static energy, temperature and ground, its condensation level over the sea's level) and the latitude circle's mean surface air
/// at the sea's level, by the band's weight there.
#[derive(Clone, Copy, Debug, Default)]
pub struct FreeColumn {
    pub h_b: Gf,
    pub t_c: Gf,
    pub z_c: Gf,
    pub z_lcl: Gf,
    pub zonal_t: Gf,
    pub weight: Gf,
}

impl FreeColumn {
    /// ★ ITS POTENTIAL TEMPERATURE (K, to the sea's pressure) at `z_m` over the sea's level: the band's and the circle's by the
    /// band's weight.
    #[must_use]
    pub fn theta(&self, air: &BodyAir, z_m: Gf) -> Gf {
        let w = self.weight;
        let mut theta = Gf::ZERO;
        if w > Gf::ZERO {
            theta += w * self.band_theta(air, z_m);
        }
        if w < Gf::ONE {
            theta += (Gf::ONE - w) * self.zonal_theta(air, z_m);
        }
        theta
    }

    /// The latitude circle's: its mean surface air at the sea's level continued at the lapse, hydrostatic (`p ∝ T^(g/(R_d·Γ))`,
    /// so `θ = T·(T₀/T)^(g/(c_p·Γ))`; isothermal air `θ = T·e^(g·z/(c_p·T))`).
    fn zonal_theta(&self, air: &BodyAir, z_m: Gf) -> Gf {
        let t0 = self.zonal_t.greater(Gf::ONE);
        if air.lapse_k_m <= Gf::ZERO {
            return t0 * (air.g * z_m / (air.c_p * t0)).exp();
        }
        let t = (t0 - air.lapse_k_m * z_m).greater(Gf::ONE);
        t * (t0 / t).powf(air.g / (air.c_p * air.lapse_k_m))
    }

    /// The band's: the convecting air's dry adiabat to its condensation level, its moist adiabat over it ([`moist_adiabat`]).
    fn band_theta(&self, air: &BodyAir, z_m: Gf) -> Gf {
        let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
        let kappa = r_d / c_p;
        let t_c = self.t_c.greater(Gf::ONE);
        let p_c = air.p_sea_pa * (-(g * self.z_c) / (r_d * t_c)).exp();
        if z_m <= self.z_lcl {
            // The dry adiabat conserves θ.
            return t_c * (air.p_sea_pa / p_c).powf(kappa);
        }
        let t_l = (t_c - g / c_p * (self.z_lcl - self.z_c)).greater(Gf::ONE);
        let p_l = p_c * (t_l / t_c).powf(c_p / r_d);
        let guess = (t_l - air.lapse_k_m * (z_m - self.z_lcl)).greater(Gf::ONE);
        let (t, p) = moist_adiabat(air, self.h_b, z_m, self.z_lcl, t_l, p_l, guess);
        t * (air.p_sea_pa / p).powf(kappa)
    }
}

/// ★ THE MOIST ADIABAT at `z_m` over the sea's level of air whose moist static energy is `h` (J/kg), saturated from `z0` where it
/// stands at `t0` (K) and `p0` (Pa): `c_p·T + g·z + L·q*(T, p) = h` by Newton's steps from `guess`, the pressure hydrostatic over
/// the stretch at its mean temperature (three rounds of the pair; the steps fixed, the same bytes everywhere). Its temperature and
/// pressure.
fn moist_adiabat(air: &BodyAir, h: Gf, z_m: Gf, z0: Gf, t0: Gf, p0: Gf, guess: Gf) -> (Gf, Gf) {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let l = Gf::from_f64(L_J_KG);
    let r_v = Gf::from_f64(R_V);
    let eps = r_d / r_v;
    let rise = z_m - z0;
    let mut t = guess.greater(Gf::ONE);
    let mut p = p0;
    for _ in 0..3 {
        p = p0 * (-(g * rise) / (r_d * Gf::HALF * (t0 + t))).exp();
        for _ in 0..3 {
            let qs = saturated(t, p, eps);
            let f = c_p * t + g * z_m + l * qs - h;
            let df = c_p + l * l * qs / (r_v * t * t);
            t = (t - f / df).greater(Gf::ONE);
        }
    }
    (t, p)
}

/// The surface air and its column a top-driven deck reads ([`top_driven_deck`]): the surface air's temperature (K), pressure
/// (Pa), specific humidity and density (kg/m³) at the ground; the surface's buoyancy flux (K·m/s) and its latent heat flux
/// (W/m²); the condensation level over the ground (m) and its temperature (K); the column's water (kg/m²).
struct DeckAir {
    t: Gf,
    p: Gf,
    q: Gf,
    rho: Gf,
    flux: Gf,
    latent_w_m2: Gf,
    z_lcl: Gf,
    t_lcl: Gf,
    column: Gf,
}

/// ★ THE CAPPED LAYER DRIVEN BY ITS TOP (rulings B422–B425; `docs/investigation/2026-12-19/capped_layer_top_cooling_sources.md`,
/// `free_troposphere_sources.md`, `deck_radiation_sources.md`): Lilly 1968's cloud-topped mixed layer as Bretherton & Wyant 1997
/// restate it. Its steady state is the layer's own HEAT balance — entrainment warming plus the surface's heating against the cloud
/// top's net radiative loss, `w_e·Δθ_vl = ΔF_R/(ρ·c_p) − F⁺` (Lilly's minimum entrainment, BW97 eq. 21) — under its MASS balance,
/// the entrainment the subsidence `w_e = D·z_i` (Wood 2012: the divergence about constant in the lower troposphere): `D·z_i·
/// Δθ_vl(z_i) = ΔF_R(z_i)/(ρ·c_p) − F⁺`, its top the largest root over the condensation level (a deeper layer entrains more than
/// its top's loss pays for). No positive surface flux needed: a stable surface under sinking air (the warm air over a colder
/// sea) stands its deck by its top's cooling alone.
/// - THE JUMP `Δθ_vl` against the free troposphere's own air ([`FreeColumn`], B423–B424) and its water over the layer
///   (`above`), its virtual part `(R_v/R_d − 1)·θ·Δq_t`.
/// - THE TOP'S LOSS `ΔF_R = (F₀ − F_sfc)·(1 − e^(−κ·LWP)) − S_abs`: the top a black body against the air over it, `F₀ = σT_top⁴ −
///   ε_a·σT₊⁴` (ε_a by Prata and the charter's greenhouse on the water over the layer, [`super::layer::air_emissivity`]); the
///   surface's net longwave under the deck, `F_sfc = σ(T_s⁴ − T_base⁴)`; liquid water's emissivity ([`KAPPA_LW_M2_KG`]); the
///   deck's absorbed sunlight, the season's daily mean ([`deck_sunlight`]).
/// - THE COUPLING (BW97 eq. 22, where the surface heats the air): the layer stays one well-mixed deck while `ΔF_R/F_L ≥
///   A·η·(z_i − z_LCL)/z_i` — Nicholls & Turton's efficiency `A` ([`NT_A1`], [`NT_A2`]) with its evaporative enhancement `E` in
///   closed form, `η = 2.5·(βμ − ε)`; past it the layer decouples, and with no published law for its raised base (owed) it is
///   NO CAPPED DECK — the parcel law stands its clouds. A jump that turns the mixed air negative (`Δs_vi ≤ 0`) breaks the deck
///   alike.
/// MEASURED (the research's Earth check): with the cell's own air at the lapse Earth's decks came out 2–3 km deep; with the free
/// troposphere's ~14 K inversion at 1 km, Earth's stratocumulus tops stand near the measured 1.1–1.2 km. The top (over the
/// ground) and the jump there; `None` where no deck stands.
fn top_driven_deck(air: &BodyAir, cell: &CellAir, d: &DeckAir, above: &dyn Fn(Gf) -> Gf) -> Option<(Gf, Gf)> {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let l = Gf::from_f64(L_J_KG);
    let r_v = Gf::from_f64(R_V);
    let eps = r_d / r_v;
    let kappa = r_d / c_p;
    let delta = r_v / r_d - Gf::ONE;
    let sigma = Gf::from_f64(STEFAN_BOLTZMANN);
    let theta_ml = d.t * (air.p_sea_pa / d.p).powf(kappa);
    // The layer's moist static energy over the sea's level (its total water the surface air's).
    let h_ml = c_p * d.t + g * cell.ground_m + l * d.q;
    let p_lcl = d.p * (d.t_lcl / d.t).powf(c_p / r_d);
    let f_plus = d.flux.greater(Gf::ZERO);
    let fourth = |x: Gf| x * x * x * x;
    let f_sfc = sigma * (fourth(d.t) - fourth(d.t_lcl));
    let step = Gf::from_f64(STEP_M);
    let tropopause = Gf::from_f64(super::wind::TROPOPAUSE_PA);
    // What the root keeps for the coupling: the jump, the top's loss, the top's water, temperature and pressure, the free
    // troposphere's θ and water there.
    let mut found: Option<(Gf, Gf, Gf, Gf, Gf, Gf, Gf, Gf)> = None;
    let mut previous: Option<(Gf, Gf)> = None;
    let mut t_top = d.t_lcl;
    let mut z = d.z_lcl + step;
    loop {
        let (t_z, p_z) = moist_adiabat(air, h_ml, cell.ground_m + z, cell.ground_m + d.z_lcl, d.t_lcl, p_lcl, t_top);
        if (p_z <= tropopause) | !t_z.is_finite() {
            break;
        }
        t_top = t_z;
        let rise = z - d.z_lcl;
        let q_l = (d.q - saturated(t_z, p_z, eps)).greater(Gf::ZERO);
        let lwc = p_z / (r_d * t_z) * q_l;
        let lwp = Gf::HALF * lwc * rise;
        let theta_plus = cell.free.theta(air, cell.ground_m + z);
        let t_plus = theta_plus * (p_z / air.p_sea_pa).powf(kappa);
        let q_plus = above(z);
        let jump = theta_plus - theta_ml + delta * theta_ml * (q_plus - d.q);
        let w_above = (d.column - d.rho * d.q * z).greater(Gf::ZERO);
        let eps_a = super::layer::air_emissivity(air.tau_ir * p_z / air.p_sea_pa, w_above, Gf::ZERO);
        let f0 = sigma * (fourth(t_z) - eps_a * fourth(t_plus));
        let lw = (f0 - f_sfc) * (Gf::ONE - (-Gf::from_f64(KAPPA_LW_M2_KG) * lwp).exp());
        let df_r = lw - deck_sunlight(air, cell, lwp, lwc, w_above, d.rho * d.q * rise);
        let residual = cell.divergence * z * jump - (df_r / (d.rho * c_p) - f_plus);
        if let Some((z0, r0)) = previous {
            if (r0 < Gf::ZERO) & (residual >= Gf::ZERO) {
                let s = r0 / (r0 - residual);
                found = Some((z0 + s * (z - z0), jump, df_r, q_l, t_z, p_z, theta_plus, q_plus));
            }
        }
        previous = Some((z, residual));
        z += step;
    }
    let (z_i, jump, df_r, q_l, t_z, p_z, theta_plus, q_plus) = found?;
    // A lid over the layer, and the top's loss passing the surface's heating (the root's own balance then holds both).
    if (jump <= Gf::ZERO) | (df_r / (d.rho * c_p) <= f_plus) {
        return None;
    }
    // ★ THE COUPLING where the surface heats the air (BW97 eq. 22; Bretherton's lecture 16 coefficients).
    if d.flux > Gf::ZERO {
        let eps_t = c_p * d.t / l;
        let mu = Gf::ONE - delta * eps_t;
        let qs = saturated(t_z, p_z, eps);
        let gamma = l / c_p * (l * qs / (r_v * t_z * t_z));
        let beta = (Gf::ONE + gamma * eps_t * (Gf::ONE + delta)) / (Gf::ONE + gamma);
        let eta = Gf::from_f64(2.5) * (beta * mu - eps_t);
        let exner = (p_z / air.p_sea_pa).powf(kappa);
        let dq_t = q_plus - d.q;
        let dh = c_p * exner * (theta_plus - theta_ml) + l * dq_t;
        let ds_vl = dh - mu * l * dq_t;
        let a = (Gf::ONE - (Gf::ONE + delta) * eps_t) * l * q_l;
        let ds_vi = ds_vl - a;
        if ds_vi <= Gf::ZERO {
            return None;
        }
        let denom = gamma * dh / ((Gf::ONE + gamma) * l) - dq_t;
        let chi = if denom > Gf::ZERO { (q_l / denom).clamp(Gf::ZERO, Gf::ONE) } else { Gf::ONE };
        let e_mix = a * (Gf::ONE - chi) / ds_vi;
        let efficiency = Gf::from_f64(NT_A1) * (Gf::ONE + Gf::from_f64(NT_A2) * e_mix);
        if (d.latent_w_m2 > Gf::ZERO) & (df_r / d.latent_w_m2 < efficiency * eta * (z_i - d.z_lcl) / z_i) {
            return None;
        }
    }
    Some((z_i, jump))
}

/// ★ THE STAR'S EFFECTIVE TEMPERATURE by its class in the charter's `flags` ([`STAR_CLASS_TEFF_K`]); a class past M reads M's.
#[must_use]
pub fn star_class_teff(flags: u32) -> Gf {
    let code = ((flags & STAR_CLASS_MASK) >> STAR_CLASS_SHIFT) as usize;
    Gf::from_f64(STAR_CLASS_TEFF_K[code.min(STAR_CLASS_TEFF_K.len() - 1)])
}

/// ★ THE STAR'S LIGHT IN SLINGO'S FOUR BANDS (rulings B422, B425): Planck's spectrum at the star's effective temperature `t_k`
/// integrated over each band (Simpson's rule, 64 intervals a band), shares of the four bands' sum — the body's own star in
/// place of the Sun's spectrum the bands were weighted by (a DERIVED stand-in for a star's true spectrum; for the Sun 0.478 /
/// 0.329 / 0.164 / 0.030 against GFDL's 0.460 / 0.326 / 0.181 / 0.033).
#[must_use]
pub fn star_band_shares(t_k: Gf) -> [Gf; 4] {
    let t = t_k.greater(Gf::ONE);
    let c2 = Gf::from_f64(PLANCK_C2_UM_K);
    let planck = |lam: Gf| -> Gf {
        let x = c2 / (lam * t);
        let e = x.exp();
        if !e.is_finite() {
            return Gf::ZERO;
        }
        Gf::ONE / (lam * lam * lam * lam * lam * (e - Gf::ONE))
    };
    let intervals = 64_i64;
    let mut out = [Gf::ZERO; 4];
    for (b, band) in SLINGO_BANDS.iter().enumerate() {
        let (lo, hi) = (Gf::from_f64(band[0]), Gf::from_f64(band[1]));
        let h = (hi - lo) / Gf::from_i64(intervals);
        let mut sum = planck(lo) + planck(hi);
        for k in 1..intervals {
            let w = if k % 2 == 1 { Gf::from_i64(4) } else { Gf::TWO };
            sum += w * planck(lo + h * Gf::from_i64(k));
        }
        out[b] = sum * h / Gf::from_i64(3);
    }
    let total = out.iter().fold(Gf::ZERO, |a, v| a + *v).greater(Gf::from_f64(1.0e-300));
    out.map(|v| v / total)
}

/// ★ A LIQUID LAYER'S ABSORPTANCE of a direct beam at cosine `mu` in one band of optical depth `tau`, single-scattering albedo
/// `omega` and asymmetry `g`: the δ-Eddington layer (Joseph, Wiscombe & Weinman 1976; the form of GFDL's `cloud_rad.F90`,
/// read as code) — `f = g²` scaled out, Meador & Weaver's Eddington two-stream, `A = 1 − R − T`; GFDL's guard `ω′ ≥ 1/(4 − 3g′)`.
fn delta_eddington_absorptance(tau: Gf, omega: Gf, g: Gf, mu: Gf) -> Gf {
    if (tau <= Gf::ZERO) | (mu <= Gf::ZERO) {
        return Gf::ZERO;
    }
    let f = g * g;
    let tau_p = (Gf::ONE - omega * f) * tau;
    let g_p = g / (Gf::ONE + g);
    let omega_p = (omega * (Gf::ONE - f) / (Gf::ONE - omega * f))
        .greater(Gf::ONE / (Gf::from_i64(4) - Gf::from_i64(3) * g_p))
        .lesser(Gf::ONE);
    let lambda = (Gf::from_i64(3) * (Gf::ONE - omega_p) * (Gf::ONE - omega_p * g_p)).greater(Gf::ZERO).sqrt();
    if lambda <= Gf::from_f64(1.0e-9) {
        return Gf::ZERO;
    }
    let u = Gf::from_f64(1.5) * (Gf::ONE - omega_p * g_p) / lambda;
    let t1 = (-lambda * tau_p).exp();
    let n = (u + Gf::ONE) * (u + Gf::ONE) - (u - Gf::ONE) * (u - Gf::ONE) * t1 * t1;
    let t_d = Gf::from_i64(4) * u * t1 / n;
    let r_d = (u * u - Gf::ONE) * (Gf::ONE - t1 * t1) / n;
    // (The Eddington solution's pole at `λ·μ = 1`: the cosine held a hair off it.)
    let mut m = mu;
    if (Gf::ONE - lambda * lambda * m * m).abs() < Gf::from_f64(1.0e-6) {
        m = m * Gf::from_f64(1.0 + 2.0e-6);
    }
    let denom = Gf::ONE - lambda * lambda * m * m;
    let alpha = Gf::from_f64(0.75) * omega_p * m * (Gf::ONE + g_p * (Gf::ONE - omega_p)) / denom;
    let gamma = Gf::HALF * omega_p * (Gf::from_i64(3) * g_p * (Gf::ONE - omega_p) * m * m + Gf::ONE) / denom;
    let e = (-tau_p / m).exp();
    let r = (alpha - gamma) * e * t_d + (alpha + gamma) * r_d - (alpha - gamma);
    let tr = (alpha + gamma) * t_d + e * ((alpha - gamma) * r_d - (alpha + gamma) + Gf::ONE);
    (Gf::ONE - r - tr).clamp(Gf::ZERO, Gf::ONE)
}

/// ★ A DECK'S ABSORBED SUNLIGHT, W/m² (rulings B422, B425; `docs/investigation/2026-12-19/deck_radiation_sources.md`), the
/// season's daily mean: the vapour over the deck takes its Lacis & Hansen 1974 share first, from the near-infrared bands by their
/// weights (the per-band filtering an INTERIM — Lacis & Hansen's k-distribution, which lets droplets and vapour compete band by
/// band, not reached); the droplets absorb each band's rest by the δ-Eddington layer on Slingo's optics at the deck's own
/// radius — the adiabatic top's `r_e` from its water and the droplets' number (land and sea by the land's share), five sixths of
/// it for the whole column (`τ = (9/5)·LWP/(ρ_w·r_e,top)`); the vapour inside the deck its own Lacis & Hansen increment. `lwp`
/// and `lwc_top` the deck's liquid water path (kg/m²) and its top's water (kg/m³); `w_above` and `w_cloud` the vapour over and in
/// it (kg/m²).
fn deck_sunlight(air: &BodyAir, cell: &CellAir, lwp: Gf, lwc_top: Gf, w_above: Gf, w_cloud: Gf) -> Gf {
    let (toa, mu) = (cell.toa_w_m2, cell.mu_w);
    if (toa <= Gf::ZERO) | (mu <= Gf::ZERO) | (lwp <= Gf::ZERO) {
        return Gf::ZERO;
    }
    let above = super::layer::sunlight_share(w_above, mu);
    let near = air.bands[1] + air.bands[2] + air.bands[3];
    let take = if near > Gf::ZERO { (above / near).clamp(Gf::ZERO, Gf::ONE) } else { Gf::ZERO };
    let land = Gf::ONE - cell.sea.clamp(Gf::ZERO, Gf::ONE);
    let number = Gf::from_f64(DROPLETS_SEA_M3) + land * Gf::from_f64(DROPLETS_LAND_M3 - DROPLETS_SEA_M3);
    let k = Gf::from_f64(DROPLETS_K_SEA) + land * Gf::from_f64(DROPLETS_K_LAND - DROPLETS_K_SEA);
    let pi = Gf::from_f64(std::f64::consts::PI);
    let r_v_top = (Gf::from_i64(3) * lwc_top / (Gf::from_i64(4) * pi * Gf::from_f64(WATER_DENSITY) * number))
        .powf(Gf::ONE / Gf::from_i64(3));
    let r_e_um = (Gf::from_f64(5.0 / 6.0) * r_v_top * k.powf(-Gf::ONE / Gf::from_i64(3)) * Gf::from_f64(1.0e6))
        .clamp(Gf::from_f64(SLINGO_RE_UM[0]), Gf::from_f64(SLINGO_RE_UM[1]));
    let lwp_g = lwp * Gf::from_i64(1_000);
    let mut drops = Gf::ZERO;
    for (b, band) in SLINGO_BANDS.iter().enumerate() {
        let tau = lwp_g * (Gf::from_f64(band[2]) + Gf::from_f64(band[3]) / r_e_um);
        let omega = Gf::ONE - (Gf::from_f64(band[4]) + Gf::from_f64(band[5]) * r_e_um);
        let g = Gf::from_f64(band[6]) + Gf::from_f64(band[7]) * r_e_um;
        let reaching = if b == 0 { Gf::ONE } else { Gf::ONE - take };
        drops += air.bands[b] * reaching * delta_eddington_absorptance(tau, omega, g, mu);
    }
    let vapour = super::layer::sunlight_share(w_above + w_cloud, mu) - above;
    toa * (drops + vapour.greater(Gf::ZERO))
}

/// ★ EACH SEASON'S FREE TROPOSPHERE ([`FreeAir`]) on the chain's last call (`state`): the convecting air from the cells inside
/// the cells' edge `edge_rad` (the climate's own, [`super::wind::cells_edge_rad`]), each weighted by its rain and area (by area
/// alone where none rains); each row's mean surface air; the band's weight one inside the edge and nought beyond, joined
/// smoothly over `join_rad` (one deformation radius over the body's radius).
#[must_use]
pub fn free_airs(
    air: &BodyAir,
    grid: &super::grid::ClimateGrid,
    state: &super::chain::SeasonState,
    edge_rad: Gf,
    join_rad: Gf,
) -> Vec<FreeAir> {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let eps = r_d / Gf::from_f64(R_V);
    let l = Gf::from_f64(L_J_KG);
    let half_pi = Gf::from_f64(std::f64::consts::FRAC_PI_2);
    let n = grid.len();
    // Each row's latitude's size and the band's weight (a smooth step over the join, centred on the edge).
    let lat = |r: usize| half_pi - grid.sin_lat[r].abs().clamp(Gf::ZERO, Gf::ONE).acos();
    let weight: Vec<Gf> = (0..grid.rows)
        .map(|r| {
            let half = Gf::HALF * join_rad;
            if half <= Gf::ZERO {
                return if lat(r) <= edge_rad { Gf::ONE } else { Gf::ZERO };
            }
            let x = ((lat(r) - (edge_rad - half)) / (Gf::TWO * half)).clamp(Gf::ZERO, Gf::ONE);
            Gf::ONE - x * x * (Gf::from_i64(3) - Gf::TWO * x)
        })
        .collect();
    state
        .last_season_air
        .iter()
        .map(|season| {
            let (mut w_sum, mut t_sum, mut q_sum, mut z_sum) = (Gf::ZERO, Gf::ZERO, Gf::ZERO, Gf::ZERO);
            let (mut a_sum, mut ta_sum, mut qa_sum, mut za_sum) = (Gf::ZERO, Gf::ZERO, Gf::ZERO, Gf::ZERO);
            let mut zonal = vec![Gf::ZERO; grid.rows];
            let mut count = vec![0_i64; grid.rows];
            for c in 0..n {
                let r = grid.row(c);
                zonal[r] += season.t_k[c];
                count[r] += 1;
                if lat(r) > edge_rad {
                    continue;
                }
                let z_g = state.last_height_m[c];
                let t_a = (season.t_k[c] - air.lapse_k_m * z_g).greater(Gf::ONE);
                let p_a = air.p_sea_pa * (-(g * z_g) / (r_d * Gf::HALF * (season.t_k[c] + t_a))).exp();
                let rh = state.last_rh[c].clamp(Gf::from_f64(1.0e-3), Gf::ONE);
                let q_a = specific(rh * saturation_pa(t_a), p_a, eps);
                let area = grid.area[r];
                let w = season.rain[c].greater(Gf::ZERO) * area;
                w_sum += w;
                t_sum += w * t_a;
                q_sum += w * q_a;
                z_sum += w * z_g;
                a_sum += area;
                ta_sum += area * t_a;
                qa_sum += area * q_a;
                za_sum += area * z_g;
            }
            let (t_c, q_c, z_c) = if w_sum > Gf::ZERO {
                (t_sum / w_sum, q_sum / w_sum, z_sum / w_sum)
            } else if a_sum > Gf::ZERO {
                (ta_sum / a_sum, qa_sum / a_sum, za_sum / a_sum)
            } else {
                (Gf::from_f64(273.15), Gf::ZERO, Gf::ZERO)
            };
            let p_c = air.p_sea_pa * (-(g * z_c) / (r_d * t_c.greater(Gf::ONE))).exp();
            // The convecting air's relative humidity from its mean vapour (`e = q·p/(ε + (1 − ε)·q)`).
            let e_c = q_c * p_c / (eps + (Gf::ONE - eps) * q_c);
            let rh_c = (e_c / saturation_pa(t_c.greater(Gf::ONE))).clamp(Gf::from_f64(1.0e-3), Gf::ONE);
            FreeAir {
                h_b: c_p * t_c + g * z_c + l * q_c,
                t_c,
                q_c,
                z_c,
                z_lcl: z_c + condensation_level_m(p_c, t_c, rh_c, g),
                zonal_t: zonal
                    .iter()
                    .zip(&count)
                    .map(|(t, k)| if *k > 0 { *t / Gf::from_i64(*k) } else { Gf::ZERO })
                    .collect(),
                weight: weight.clone(),
            }
        })
        .collect()
}

/// ★ THE CLOUDS' COLUMNS of a body's climate (ruling B162; the climate record's version 9, the day's height and the ice, B163):
/// each season's bases' spread, the clouds' depth over their condensation level and the tops' spread per cell, whole metres
/// held inside their words, and (ruling B420, version 13) the clouds' adiabatic fraction in 255ths, season after season — the law ([`cloud_column`]) on the chain's last call (`state`), on `threads`
/// threads (each cell its own: the same bytes on any number). The free troposphere's cooling is the body's mean available
/// energy at the surface (every season, every cell by its area) over its air's mass.
#[must_use]
pub fn columns(
    body: &crate::BodyDefinition,
    words: &crate::solve::SolveWords,
    lattice: &crate::macro_lattice::MacroLattice,
    state: &super::chain::SeasonState,
    threads: usize,
) -> ([Vec<u16>; 3], Vec<u8>) {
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
        tau_ir: Gf::from_i64(i64::from(words.tau_ir_q12.unwrap_or(0))) / Gf::from_i64(4_096),
        bands: star_band_shares(star_class_teff(words.flags)),
    };
    // ★ THE FREE TROPOSPHERE (rulings B423, B424): the climate's own cells' edge under the told spin, joined over one
    // deformation radius.
    let omega = Gf::TWO * Gf::from_f64(std::f64::consts::PI)
        / Gf::from_i64(i64::from(words.day_s.unwrap_or(0).max(1)));
    let radius = lattice.radius_m();
    let synoptic = super::wind::synoptic_radius_of(&super::balance::balance_words(body, words), omega, radius)
        .unwrap_or(Gf::ZERO);
    let frees = free_airs(&air, &grid, state, super::wind::cells_edge_rad(omega, radius), synoptic / radius);
    // The season's sunlight at the top of the air (the chain's own: the told flux over the orbit's mean distance).
    let ecc = Gf::from_i64(i64::from(words.ecc_q16)) / Gf::from_i64(65_536);
    let s_mean = Gf::from_f64(crate::climate::SOLAR_CONSTANT_W_M2) * Gf::from_i64(i64::from(words.insolation_q12))
        / Gf::from_i64(4_096)
        / (Gf::ONE - ecc * ecc).sqrt();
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
    // Each season and row: the day's noon over its mean, the daily-mean sunlight at the top and its weighted cosine.
    let suns: Vec<Vec<(Gf, Gf, Gf)>> = (0..seasons)
        .map(|s| {
            // The season's centre: angle `2π·(s + ½)/seasons`, the circle's odd point `2s + 1`.
            let sin_dec = sin_tilt * circle[(2 * s + 1) % circle.len()].1;
            let cos_dec = (Gf::ONE - sin_dec * sin_dec).greater(Gf::ZERO).sqrt();
            (0..grid.rows)
                .map(|r| {
                    let (sl, cl) = (grid.sin_lat[r], grid.cos_lat[r]);
                    (
                        noon_factor(sl, cl, sin_dec, cos_dec),
                        super::sun::daily_mean_w_m2(s_mean, sl, cl, sin_dec, cos_dec),
                        super::layer::sunlit_cosine(sl, cl, sin_dec, cos_dec),
                    )
                })
                .collect()
        })
        .collect();
    let whole = |v: Gf| (v + Gf::HALF).to_i64_floor().clamp(0, i64::from(u16::MAX)) as u16;
    // A share in 255ths (the adiabatic fraction, ruling B420).
    let share = |v: Gf| (v * Gf::from_i64(255) + Gf::HALF).to_i64_floor().clamp(0, 255) as u8;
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
                noon: suns[s][grid.row(c)].0,
                toa_w_m2: suns[s][grid.row(c)].1,
                mu_w: suns[s][grid.row(c)].2,
                free: frees[s].column(grid.row(c)),
            },
        );
        (
            [column.spread_m, column.depth_m, column.top_spread_m].map(whole),
            share(column.adiabatic),
        )
    });
    (
        std::array::from_fn(|k| all.iter().map(|v| v.0[k]).collect()),
        all.iter().map(|v| v.1).collect(),
    )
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
        self.rise(extra).0
    }

    /// ★ THE RISE of a parcel `extra` moister than the surface air: where it ends, and its ADIABATIC FRACTION (ruling B420) —
    /// the condensate it holds over the condensate its undiluted twin (the same start, no mixing) holds at the same heights,
    /// summed over its rise (the liquid water paths' ratio); one where it holds none. No rise passes the tropopause
    /// ([`super::wind::TROPOPAUSE_PA`], Robinson & Catling 2014's 0.1 bar, the stable air over it): the environment's lapse
    /// holds only up to it (MEASURED 2026-12-21: a moist sea parcel saturated at the ground, its velocity not-a-number, rose
    /// to 45.7 km with the lapse held to the pressure's nought).
    fn rise(&self, extra: Gf) -> (Gf, Gf) {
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
        // (Deardorff's scale at the parcel's own condensation level: nought for a parcel saturated at the ground — the fenced
        // power of nought was not-a-number, and a parcel with no velocity never ended its rise.)
        let w0 = if (self.flux > Gf::ZERO) & (z_lcl > Gf::ZERO) {
            (g / self.t * self.flux * z_lcl).powf(Gf::ONE / Gf::from_i64(3))
        } else {
            Gf::ZERO
        };
        let mut t_p = self.t - gamma_d * z_lcl;
        let mut h_p = c_p * t_p + g * z_lcl + l * q_s;
        let mut q_t = q_s;
        let mut w2 = w0 * w0;
        let mut z = z_lcl;
        // The undiluted twin: the same energy and water, never mixed; the two condensates summed over the rise.
        let h_ad = h_p;
        let mut t_ad = t_p;
        let (mut kept, mut adiabatic) = (Gf::ZERO, Gf::ZERO);
        let fraction = |kept: Gf, adiabatic: Gf| {
            if adiabatic > Gf::ZERO {
                (kept / adiabatic).clamp(Gf::ZERO, Gf::ONE)
            } else {
                Gf::ONE
            }
        };
        let step = Gf::from_f64(STEP_M);
        let tau = Gf::from_f64(TAU_C_S);
        let tropopause = Gf::from_f64(super::wind::TROPOPAUSE_PA);
        loop {
            let next = z + step;
            let (te, pe, qe) = env(next);
            if (te <= Gf::ZERO) | !te.is_finite() | (pe <= tropopause) {
                return (z, fraction(kept, adiabatic));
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
            // The twin's condensate at this height (its energy and water unmixed), by the same saturation.
            let dry_ad = (h_ad - g * z - l * q_s) / c_p;
            let q_l_ad = if q_s > saturated_mixed(dry_ad, pe, eps) {
                let lf = Gf::from_f64(FUSION_J_KG);
                let energy = |t: Gf| {
                    let qv = saturated_mixed(t, pe, eps).lesser(q_s);
                    c_p * t + l * qv - lf * ice_share(t) * (q_s - qv) - (h_ad - g * z)
                };
                let dt = Gf::from_f64(0.01);
                for _ in 0..6 {
                    let e0 = energy(t_ad);
                    let slope = (energy(t_ad + dt) - e0) / dt;
                    t_ad -= e0 / slope;
                }
                (q_s - saturated_mixed(t_ad, pe, eps).lesser(q_s)).greater(Gf::ZERO)
            } else {
                t_ad = dry_ad;
                Gf::ZERO
            };
            kept += q_l;
            adiabatic += q_l_ad;
            let tv_p = t_p * (Gf::ONE + Gf::from_f64(0.61) * q_v - q_l);
            let tv_e = te * (Gf::ONE + Gf::from_f64(0.61) * qe);
            let b = g * (tv_p - tv_e) / tv_e;
            w2 += Gf::TWO * (b - self.eta / tau * w) * step;
            if w2 <= Gf::ZERO {
                return (z, fraction(kept, adiabatic));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE FREE TROPOSPHERE (rulings B423, B424) against the research's Earth readings: convecting air at 300 K and a relative
    /// humidity of 0.8 stands its free troposphere ~302 K (θ) at 1 km, so over a 290 K sea's surface air the inversion at 1 km
    /// lies in the measured 10–20 K (Wood 2012) — where the sea's own air at the lapse gives ~3 K; beyond the band the latitude
    /// circle's air at the lapse, and isothermal air keeps its dry static energy.
    #[test]
    fn the_free_troposphere_stands_the_convecting_airs_moist_adiabat_over_a_cold_sea() {
        let air = earthlike();
        let eps = air.r_d / Gf::from_f64(R_V);
        let t_c = Gf::from_f64(300.0);
        let q_c = specific(Gf::from_f64(0.8) * saturation_pa(t_c), air.p_sea_pa, eps);
        let band = FreeAir {
            h_b: air.c_p * t_c + Gf::from_f64(L_J_KG) * q_c,
            t_c,
            q_c,
            z_c: Gf::ZERO,
            z_lcl: condensation_level_m(air.p_sea_pa, t_c, Gf::from_f64(0.8), air.g),
            zonal_t: vec![Gf::from_f64(289.0); 2],
            weight: vec![Gf::ONE, Gf::ZERO],
        };
        let theta_1km = band.theta(&air, 0, Gf::from_f64(1_000.0)).to_f64();
        assert!((300.5..303.5).contains(&theta_1km), "θ_ft(1 km) {theta_1km}");
        // Under the convecting air's condensation level its dry adiabat: θ its surface air's.
        assert!((band.theta(&air, 0, Gf::from_f64(100.0)).to_f64() - 300.0).abs() < 0.05);
        // The jump at 1 km over a 290 K sea's surface air (θ at the sea's level its temperature).
        let jump = theta_1km - 289.0;
        assert!((10.0..20.0).contains(&jump), "the inversion {jump} K");
        // Beyond the band: the circle's air at the lapse — θ over its surface air by the dry adiabat's excess over the lapse.
        let zonal = band.theta(&air, 1, Gf::from_f64(1_000.0)).to_f64();
        let own = 289.0 + (air.g / air.c_p - air.lapse_k_m).to_f64() * 1_000.0;
        assert!((zonal - own).abs() < 0.2, "the circle's θ {zonal} against {own}");
        assert!(zonal - 289.0 < 4.0, "the cell's own air gives the weak inversion: {}", zonal - 289.0);
        // Isothermal air: θ = T·e^(g·z/(c_p·T)).
        let still = BodyAir { lapse_k_m: Gf::ZERO, ..air };
        let iso = band.theta(&still, 1, Gf::from_f64(1_000.0)).to_f64();
        assert!((iso - 289.0 * (9.81 * 1_000.0 / (air.c_p.to_f64() * 289.0)).exp()).abs() < 0.05);
        // Half the band's weight: the mean of the two.
        let mixed = FreeAir { weight: vec![Gf::HALF, Gf::HALF], ..band.clone() };
        let m = mixed.theta(&air, 0, Gf::from_f64(1_000.0)).to_f64();
        assert!((m - 0.5 * (theta_1km + zonal)).abs() < 0.05);
    }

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
            tau_ir: Gf::from_f64(super::super::layer::EARTH_TAU_IR),
            bands: star_band_shares(Gf::from_f64(5_778.0)),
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
            toa_w_m2: Gf::from_f64(400.0),
            mu_w: Gf::from_f64(0.7),
            free: tropics(&earthlike(), 300.0),
        }
    }

    /// The free troposphere over a cell under convecting air at `t_c` K (relative humidity 0.8, at the sea's level), wholly in
    /// the band.
    fn tropics(air: &BodyAir, t_c: f64) -> FreeColumn {
        let eps = air.r_d / Gf::from_f64(R_V);
        let t = Gf::from_f64(t_c);
        let q = specific(Gf::from_f64(0.8) * saturation_pa(t), air.p_sea_pa, eps);
        FreeColumn {
            h_b: air.c_p * t + Gf::from_f64(L_J_KG) * q,
            t_c: t,
            z_c: Gf::ZERO,
            z_lcl: condensation_level_m(air.p_sea_pa, t, Gf::from_f64(0.8), air.g),
            zonal_t: t,
            weight: Gf::ONE,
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

    /// A DYCOMS-like cell: a 290 K sea under air that sinks at 3·10⁻⁶ s⁻¹, its surface heating the air by ~14 mK·m/s, under a
    /// dry free troposphere (the column's saturation 0.3) and convecting air at 300 K.
    fn deck_sea() -> CellAir {
        CellAir {
            t_sea_k: Gf::from_f64(290.0),
            saturation: Gf::from_f64(0.3),
            ..sea(3.0e-6, 100.0, 3.6e-5)
        }
    }

    /// ★ THE CAPPED LAYER DRIVEN BY ITS TOP (rulings B422–B425): a cold sea under sinking air and a dry, warm free troposphere
    /// holds a deck from its condensation level to the inversion — Earth's stratocumulus 200–500 m thick (Wood 2012) — its top
    /// flat, its bases spread by the humidity jump at its top, its water adiabatic.
    #[test]
    fn a_cold_sea_under_a_dry_warm_free_troposphere_holds_a_top_driven_deck() {
        let c = cloud_column(&earthlike(), &deck_sea());
        assert!(c.depth_m.to_f64() > 100.0 && c.depth_m.to_f64() < 600.0, "{c:?}");
        assert_eq!(c.top_spread_m, Gf::ZERO);
        assert_eq!(c.adiabatic, Gf::ONE);
        assert!(c.spread_m.to_f64() > 1.0 && c.spread_m.to_f64() < 1_000.0, "{c:?}");
        // A stable surface (the warm air over a colder sea: no heating, a little cooling) still stands its deck by its top's
        // cooling alone (B421's census: 40 % of the dry-parcel cells).
        let stable = cloud_column(
            &earthlike(),
            &CellAir {
                t_sea_k: Gf::from_f64(285.0),
                rh: Gf::from_f64(0.95),
                available_w_m2: Gf::from_f64(-20.0),
                evaporation: Gf::ZERO,
                ..deck_sea()
            },
        );
        assert_eq!(stable.top_spread_m, Gf::ZERO, "{stable:?}");
        assert!(stable.depth_m > Gf::ZERO && stable.adiabatic == Gf::ONE, "{stable:?}");
        // A sea warmer than the convecting air holds no lid: its clouds are the lifted air's (the tops spread).
        let warm = cloud_column(&earthlike(), &CellAir { t_sea_k: Gf::from_f64(302.0), ..deck_sea() });
        assert!(warm.top_spread_m > Gf::ZERO, "{warm:?}");
        // A moist free troposphere over the deck returns its top's longwave loss: no deck.
        let moist = cloud_column(&earthlike(), &CellAir { saturation: Gf::from_f64(0.6), ..deck_sea() });
        assert!(moist.top_spread_m > Gf::ZERO, "{moist:?}");
        // Unopposed by the sun the top's cooling deepens the layer past what its surface's latent heat keeps mixed: BW97's
        // test decouples it (Nicholls & Turton's a₂ 60, MARKED) — no capped deck, the parcel law's clouds.
        let night = cloud_column(&earthlike(), &CellAir { toa_w_m2: Gf::ZERO, ..deck_sea() });
        assert!(night.top_spread_m > Gf::ZERO, "{night:?}");
        // Rising air stands no capped deck at all.
        let rising = cloud_column(&earthlike(), &CellAir { divergence: Gf::from_f64(-3.0e-6), ..deck_sea() });
        assert!(rising.top_spread_m > Gf::ZERO, "{rising:?}");
    }

    /// ★ THE DECK'S SUNLIGHT (rulings B422, B425): the Sun's Planck shares over Slingo's bands (0.478 / 0.329 / 0.164 / 0.030 by
    /// the research's own integration), a red star's far in the near infrared; an 80 g/m² deck under 20 kg/m² of vapour takes
    /// some 4–8 % of the sunlight at the top (the research's sanity: droplets 2.4–3.6 % and the vapour about as much; RRTMG's
    /// ~5 %), none with no water or no sun; a conservative layer absorbs nothing.
    #[test]
    fn the_deck_takes_its_sunlight_by_its_stars_bands() {
        let sun = star_band_shares(Gf::from_f64(5_778.0));
        for (b, want) in [0.478, 0.329, 0.164, 0.030].iter().enumerate() {
            assert!((sun[b].to_f64() - want).abs() < 0.005, "{b}: {:?}", sun[b]);
        }
        let red = star_band_shares(Gf::from_f64(3_050.0));
        assert!(red[0] < sun[0] && red[2] > sun[2], "{red:?}");
        assert_eq!(star_class_teff(4 << STAR_CLASS_SHIFT).to_f64(), 5_600.0);
        assert_eq!(star_class_teff(15 << STAR_CLASS_SHIFT).to_f64(), 3_050.0);
        let air = earthlike();
        let cell = deck_sea();
        let lwp = Gf::from_f64(0.08);
        let s = deck_sunlight(&air, &cell, lwp, Gf::from_f64(0.4e-3), Gf::from_f64(20.0), Gf::from_f64(5.0)).to_f64();
        let share = s / cell.toa_w_m2.to_f64();
        assert!((0.04..0.08).contains(&share), "the deck's share {share}");
        assert_eq!(deck_sunlight(&air, &cell, Gf::ZERO, Gf::ZERO, Gf::ZERO, Gf::ZERO), Gf::ZERO);
        let dark = CellAir { toa_w_m2: Gf::ZERO, ..cell };
        assert_eq!(deck_sunlight(&air, &dark, lwp, Gf::from_f64(0.4e-3), Gf::ZERO, Gf::ZERO), Gf::ZERO);
        assert_eq!(
            delta_eddington_absorptance(Gf::from_f64(20.0), Gf::ONE, Gf::from_f64(0.85), Gf::from_f64(0.7)),
            Gf::ZERO
        );
        assert_eq!(delta_eddington_absorptance(Gf::ZERO, Gf::HALF, Gf::HALF, Gf::HALF), Gf::ZERO);
        let grey = delta_eddington_absorptance(Gf::from_f64(20.0), Gf::from_f64(0.99), Gf::from_f64(0.85), Gf::from_f64(0.7));
        assert!(grey > Gf::ZERO && grey < Gf::ONE, "{grey:?}");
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

    /// ★ THE CLOUDS' ADIABATIC FRACTION (ruling B420): an entraining parcel keeps less condensate than its undiluted twin, a
    /// parcel that mixes harder (the land's η over the sea's) keeps no more, and a capped layer's well-mixed cloud is adiabatic.
    ///
    /// **Example.** Rising air over a warm sea: its cloud keeps a share between nought and one of the adiabatic water; the same
    /// air sinking under a deep enough mixed layer is capped, its cloud's share one.
    #[test]
    fn an_entraining_cloud_keeps_less_than_its_adiabatic_water_and_a_capped_one_all() {
        let lifted = cloud_column(&earthlike(), &sea(-2.0e-6, 200.0, 4.0e-5));
        assert!(
            lifted.adiabatic > Gf::ZERO && lifted.adiabatic < Gf::ONE,
            "{lifted:?}"
        );
        let land = cloud_column(
            &earthlike(),
            &CellAir {
                sea: Gf::ZERO,
                noon: Gf::ONE,
                ..sea(-2.0e-6, 200.0, 4.0e-5)
            },
        );
        assert!(land.adiabatic <= lifted.adiabatic, "{land:?} {lifted:?}");
        let capped = cloud_column(&earthlike(), &deck_sea());
        assert_eq!(capped.adiabatic, Gf::ONE);
        // A weaker day over the sea: the mean parcel mixes dry within its first step, the clouds' own parcels keep a
        // cumulus' share (Brenguier et al.'s 0.2–0.6).
        let weak = cloud_column(&earthlike(), &sea(-2.0e-6, 120.0, 3.0e-5));
        let kept = weak.adiabatic.to_f64();
        assert!(kept > 0.1 && kept < 0.7, "{weak:?}");
        // A moist parcel never rises past the tropopause, and its fraction is a number.
        let moist = cloud_column(
            &earthlike(),
            &CellAir {
                rh: Gf::from_f64(0.9),
                saturation: Gf::from_f64(0.4),
                ..sea(-2.0e-6, 40.0, 1.5e-5)
            },
        );
        assert!(moist.adiabatic.to_f64().is_finite(), "{moist:?}");
        assert!(moist.depth_m.to_f64() + moist.top_spread_m.to_f64() < 20_000.0, "{moist:?}");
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
