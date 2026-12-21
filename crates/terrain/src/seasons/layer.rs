//! ★ BENCH ONLY (ruling B164, "Design first, then build": parked; the game's climate reads Priestley–Taylor's evaporation and the
//! named surface humidity until the boundary layer's design is ruled — the vapour solve's [`super::vapour::Forcing::layer`] is
//! this module's switch, `None` in the game). The refuted structures and the readings: `docs/investigation/2026-11-01/
//! cloud_heights_by_law.md` §5d–5e.
//!
//! ★ THE BOUNDARY LAYER (ruling B163, 2026-11-01; the owner: "Yes please, fix it … all laws should be applicable to any other
//! planets/moons"; `docs/investigation/2026-11-01/cloud_heights_by_law.md` §5d): per climate cell and season, the layer of air
//! the surface mixes, what leaves it through its top, the sea's evaporation into it, and the humidities of the layer and of the
//! free troposphere over it — ONE law the climate's water and the clouds' heights both read:
//!
//! - THE LAYER (Lilly 1968): the surface's buoyancy flux `F = H/(ρ c_p) + 0.61·T·E/ρ`, the sensible heat the available energy
//!   less the latent; where the air sinks (the surface wind's divergence) and the layer's top, `z_i = 0.2·F/Q_r` (the
//!   entrainment ratio over the free troposphere's radiative cooling), passes the condensation level, the layer is CAPPED there
//!   (a stratocumulus fills it, its air well mixed).
//! - ELSEWHERE THE CUMULUS-TOPPED LAYER (Betts 1985's mixing line; Betts & Ridgway 1989, as restated by Stevens 2006 eqs.
//!   42–44): the subcloud layer to its air's condensation level, over it the cumulus layer to the inversion, its air on the
//!   mixing line between the subcloud air and the free troposphere's just over the inversion, its temperature on the climate's
//!   lapse. THE INVERSION'S HEIGHT BY THE LAYER'S ENERGY: the whole layer's moist static energy in steady state — the surface's
//!   fluxes in, the free troposphere's air entering, the radiation out — gives the cumulus layer's depth `2·H/(ρ·c_p·Q_r)` (the
//!   latent heat drops out: what the sea evaporates leaves as the entering air's deficit).
//! - WHAT ENTERS THROUGH THE TOP: the clear air sinking at the radiative balance's `Q_r/γ` (`γ = Γ_d − Γ`; between the clouds
//!   the air sinks so wherever the climate's net air rises or sinks — the weak temperature gradient; the net is the column's own
//!   water and rain). The layer's water over the entering air is `E/(ρ·w_s·(1 − φ))` at the surface, `φ` half the cumulus
//!   layer's share of the layer's mass (the mixing line's mean).
//! - THE SEA'S EVAPORATION, TWO RESISTANCES IN SERIES (Betts 1976; McNaughton & Spriggs 1986; Betts & Ridgway 1989): the
//!   surface layer's bulk law `E = ρ·C_E·U·(q*_s − q)` and the layer's budget `q = q_+ + E/(ρ·w_e)` — the evaporation the
//!   sea's saturation less the air entering from above, over the surface's resistance and the top's. `C_E` by the neutral log
//!   law `κ²/(ln(z/z_0m)·ln(z/z_0q))` at the wind's 10 m, the sea's roughness by Charnock's law `z_0m = α·u*²/g + 0.11·ν/u*`
//!   (Smith 1988; `α = 0.011`, the body's own gravity, the air's own viscosity by Sutherland's law), the vapour's by
//!   Brutsaert 1982 `z_0q = z_0m·exp(2 − 2.46·Re*^¼)`; the wind with the thermals' gusts `U = √(u² + (1.2·w*)²)` (Beljaars
//!   1995, Godfrey & Beljaars 1991). The neutral stability (no Monin–Obukhov correction) and the sea's surface at the air's
//!   temperature are stated simplifications.
//! - THE HUMIDITIES: the free troposphere at ONE relative humidity over the layer (Romps 2014's solution under one lapse), the
//!   column holding the climate's own water (the layer's on its mixing line, `W*_free` the saturated column over it by the
//!   climate's own `e_s·H₀/(R_v·T)`); with the budget both close: `RH_free = (W − m·E/(ρ w_s))/(m·q*_+ + W*_free)`,
//!   `q = RH_free·q*_+ + E/(ρ w_s (1 − φ))`, `m` the layer's mass. Over land the layer takes the land's own evaporation (its water's law, Turc–
//!   Pike's); the sea's then follows from the column. A layer nothing enters saturates (it evaporates nothing more).
//!
//! The climate's water reads the sea's evaporation as `A − B·W` (it falls as the column fills) on its solve's diagonal, and the
//! energy balance reads the layer's relative humidity; the clouds read the same law at the day's height.
//!
//! **Example.** A warm trade-wind sea at 299 K under air sinking at 2 mm/s, a 7 m/s wind (`C_E ≈ 1.1·10⁻³`): the surface's
//! resistance 130 s/m, the top's some 450 s/m, the free troposphere at 40 % over the layer — the sea evaporates about 3 mm a day
//! and its air stands near 80 % humid, its clouds' bases some 500 m up.

use super::condensation::condensation_level_m;
use crate::climate::saturation_vapour_pa;
use crate::gf::Gf;

/// The entrainment ratio: the buoyancy flux down through the layer's top over the surface's (Lilly 1968; Tennekes 1973).
pub const ENTRAINMENT_RATIO: f64 = 0.2;
/// The cumulus' mass flux through their base over the thermals' velocity (Grant 2001, QJRMS 127, 407: LES of Earth's trade
/// cumulus): the transition layer's jump at the clouds' base, `E/(ρ·M)`, the bases' spread reads.
pub const MASS_FLUX_SHARE: f64 = 0.03;
/// Von Kármán's constant.
pub const KARMAN: f64 = 0.4;
/// Charnock's constant of the sea's roughness (Smith 1988, the open sea's moderate winds).
pub const CHARNOCK: f64 = 0.011;
/// The smooth flow's roughness over the viscous length (Smith 1988).
pub const SMOOTH_SHARE: f64 = 0.11;
/// The gusts' share of the thermals' velocity (Beljaars 1995).
pub const GUSTINESS: f64 = 1.2;
/// The height the climate's surface wind stands at, m (the bulk law's reference).
pub const WIND_HEIGHT_M: f64 = 10.0;
/// Sutherland's law for the air's dynamic viscosity, `μ = b·T^1.5/(T + S)` (dry air's constants).
const SUTHERLAND_B: f64 = 1.458e-6;
const SUTHERLAND_S_K: f64 = 110.4;
/// The latent heat of vaporisation (the climate's), J/kg, and the vapour's gas constant, J/kg/K.
const L_J_KG: f64 = super::balance::LATENT_J_KG;
const R_V: f64 = super::vapour::R_VAPOUR;

pub use super::cloud_heights::{BodyAir, divergence};

/// Stefan–Boltzmann's constant, W/(m²·K⁴).
const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// Prata 1996's clear sky's emissivity, `ε = 1 − (1 + w)·exp(−√(a + b·w))`, `w` the column's water in g/cm² (Earth's radiative
/// transfer's fit).
const PRATA_A: f64 = 1.2;
const PRATA_B: f64 = 3.0;
/// Lacis & Hansen 1974's water vapour's absorption of sunlight, `A(y) = 2.9·y/((1 + 141.5·y)^0.635 + 5.925·y)`, `y` the
/// sunlight's water path in cm (the column's times the magnification `35/√(1224·μ² + 1)`).
const LH_A: f64 = 2.9;
const LH_B: f64 = 141.5;
const LH_C: f64 = 0.635;
const LH_D: f64 = 5.925;
const LH_M: f64 = 35.0;
const LH_N: f64 = 1_224.0;
/// The tropopause's pressure, Pa (Robinson & Catling 2014: about 0.1 bar on every body with air thick enough to convect; B113's).
const TROPOPAUSE_PA: f64 = 10_000.0;

/// ★ ONE COLUMN'S SEASON the radiation reads (ruling B165, the design §3.2): the surface air's temperature and pressure at the
/// ground, K and Pa; the column's water, kg/m²; the cloud cover; the sunlight at the top, W/m², and its weighted cosine
/// ([`sunlit_cosine`]); the outgoing longwave, W/m² (the climate's own law).
#[derive(Clone, Copy, Debug, Default)]
pub struct ColumnCell {
    pub t_k: Gf,
    pub p_pa: Gf,
    pub w_kg_m2: Gf,
    pub cover: Gf,
    pub toa_w_m2: Gf,
    pub mu: Gf,
    pub olr_w_m2: Gf,
    /// The charter's grey greenhouse optical depth ([`air_emissivity`]).
    pub tau_ir: Gf,
}

/// ★ THE COLUMN'S RADIATION (the design §3.2; Stephens et al. 1994 eqs. 9–10): the troposphere's radiative cooling, K/s, and
/// its terms, W/m² — the outgoing longwave, the surface's net longwave loss, the downward longwave, the air's absorbed
/// sunlight.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cooling {
    pub k_s: Gf,
    pub olr: Gf,
    pub lw_net: Gf,
    pub lw_down: Gf,
    pub sw_air: Gf,
}

/// ★ THE SUN'S COSINE WEIGHTED BY ITS OWN LIGHT over a day, `∫μ² dh / ∫μ dh` (μ the elevation's sine, h the hour angle over
/// the sunlit hours) at a latitude and a declination given by their sines and cosines; nought where the sun does not rise.
#[must_use]
pub fn sunlit_cosine(sin_lat: Gf, cos_lat: Gf, sin_dec: Gf, cos_dec: Gf) -> Gf {
    let pi = Gf::from_f64(std::f64::consts::PI);
    let (a, b) = (sin_lat * sin_dec, cos_lat * cos_dec);
    // The sunset's hour angle: the polar day and night where `−a/b` leaves [−1, 1] (or a pole's `b` nought).
    let (h0, sin_h0, cos_h0) = if b <= Gf::ZERO {
        if a > Gf::ZERO {
            (pi, Gf::ZERO, -Gf::ONE)
        } else {
            return Gf::ZERO;
        }
    } else {
        let c = -a / b;
        if c >= Gf::ONE {
            return Gf::ZERO;
        }
        if c <= -Gf::ONE {
            (pi, Gf::ZERO, -Gf::ONE)
        } else {
            (c.acos(), (Gf::ONE - c * c).sqrt(), c)
        }
    };
    let first = a * h0 + b * sin_h0;
    let second = a * a * h0 + Gf::TWO * a * b * sin_h0 + b * b * (h0 + sin_h0 * cos_h0) / Gf::TWO;
    if first <= Gf::ZERO {
        return Gf::ZERO;
    }
    second / first
}

/// ★ THE TROPOSPHERE'S RADIATIVE COOLING of one column (the design §3.2): `ΔF = OLR − (σT⁴ − F↓) − S_a` over the
/// troposphere's mass — the downward longwave by Prata 1996 on the column's own water, the clouds by Crawford & Duchon 1999
/// (`ε = c + (1 − c)·ε_clear`), the air's absorbed sunlight by Lacis & Hansen 1974 on the sunlight's water path; the surface at
/// the air's temperature (the sea's skin its own step). Air thinner than the tropopause's pressure is one troposphere.
#[must_use]
pub fn column_cooling(air: &BodyAir, c: &ColumnCell) -> Cooling {
    if (c.p_pa <= Gf::ZERO) | (air.c_p <= Gf::ZERO) {
        return Cooling::default();
    }
    let sigma = Gf::from_f64(STEFAN_BOLTZMANN);
    let t4 = c.t_k * c.t_k * c.t_k * c.t_k;
    let w_cm = c.w_kg_m2.greater(Gf::ZERO) / Gf::from_i64(10);
    let emissivity = air_emissivity(c.tau_ir, c.w_kg_m2, c.cover);
    let lw_down = emissivity * sigma * t4;
    let lw_net = sigma * t4 - lw_down;
    let sw_air = if (c.mu > Gf::ZERO) & (c.toa_w_m2 > Gf::ZERO) {
        let y = w_cm * Gf::from_f64(LH_M) / (Gf::from_f64(LH_N) * c.mu * c.mu + Gf::ONE).sqrt();
        Gf::from_f64(LH_A) * y
            / ((Gf::ONE + Gf::from_f64(LH_B) * y).powf(Gf::from_f64(LH_C)) + Gf::from_f64(LH_D) * y)
            * c.toa_w_m2
    } else {
        Gf::ZERO
    };
    let tropopause = Gf::from_f64(TROPOPAUSE_PA);
    let mass_pa = if c.p_pa > tropopause {
        c.p_pa - tropopause
    } else {
        c.p_pa
    };
    let net = c.olr_w_m2 - lw_net - sw_air;
    Cooling {
        k_s: net * air.g / (air.c_p * mass_pa),
        olr: c.olr_w_m2,
        lw_net,
        lw_down,
        sw_air,
    }
}

/// The sea layer's passes and the bisections' steps (fixed: the same bytes on any core).
const SEA_PASSES: usize = 16;
const BISECTIONS: usize = 48;

/// ★ ONE SEA CELL'S SEASON the sea layer reads (ruling B165, the design §3.1, §3.4; bench round 1b): the surface air's
/// temperature at the sea's level, K (the climate's), its pressure, Pa; the wind's speed, m/s; the sea's available energy,
/// W/m² (its net radiation less its store); the column's water, kg/m²; the column's radiative cooling, K/s ([`column_cooling`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct SeaCell {
    pub t_a: Gf,
    pub p_pa: Gf,
    pub wind_m_s: Gf,
    pub available_w_m2: Gf,
    pub w_kg_m2: Gf,
    pub cooling_k_s: Gf,
    /// ★ THE BENCH'S SWITCH (B38): `true` — `t_a` is THE SEA'S SURFACE (the climate's slab) and the air over it comes from the
    /// subcloud layer's heat budget, `(1 + 0.2)·C_H·U·(T_s − T_a) = Q_r·h`; `false` — `t_a` is the air and the sea's skin
    /// comes from its energy budget (Penman's elimination).
    pub t_is_sea: bool,
    /// The air's temperature when the climate holds its own (the two-layer balance, B167), K; nought: solved as above.
    pub t_air: Gf,
    /// The cell's rain, kg/m²/s (a reading the layer carries; the convective closure reads the temperatures alone).
    pub rain: Gf,
    /// ★ STAGE B (ruling B171; the two-layer design §5): the column's quasi-equilibrium holds THE AIR on the layer's moist
    /// adiabat ([`SeaLayer::t_qe`]), never the layer's humidity at the air's (`q_d` nought); `false` the layer-side hold.
    pub qe_air: bool,
}

/// ★ THE SEA'S LAYER (the design §3.1, §3.4, the cumulus form): the skin's temperature, K; the evaporation, kg/m²/s, and the
/// sensible heat, W/m²; the layer's humidity, kg/kg, and the surface air's relative humidity; its condensation level, the
/// subcloud layer's top and the inversion, m; the free troposphere's relative humidity; the cumulus' cloud share and mass
/// flux, m/s; the air entering, m/s; the last pass's largest change of the layer's humidity (a convergence reading).
#[derive(Clone, Copy, Debug, Default)]
pub struct SeaLayer {
    pub t_s: Gf,
    pub e: Gf,
    pub h_flux: Gf,
    pub q_m: Gf,
    pub rh: Gf,
    pub z_lcl: Gf,
    pub h: Gf,
    pub h_t: Gf,
    pub rh_free: Gf,
    pub a_c: Gf,
    pub m: Gf,
    pub v: Gf,
    pub w_star: Gf,
    pub t_air: Gf,
    pub settle: Gf,
    /// Retired (the rain-driven downdraughts, refuted by the settle gate): nought; and the convective quasi-equilibrium's
    /// humidity where the column convects (nought where it does not).
    pub m_d: Gf,
    pub q_d: Gf,
    /// The column's law's pieces ([`SeaLayer::sea_law`]): the air's density, the bulk conductance (nought over a frozen sea),
    /// the sea's saturation, the saturation just over the inversion, the layer's water's mass (`m_sub + m_cl/2`) and the
    /// free troposphere's saturated hold (`m_cl·q*_+/2 + W*_free`).
    pub rho: Gf,
    pub cu: Gf,
    pub q_sea_sat: Gf,
    pub q_up_sat: Gf,
    pub m_w: Gf,
    pub s_free: Gf,
    /// ★ STAGE B (ruling B171): the air's temperature on the layer's moist adiabat, K — where the layer's moist static energy
    /// `c_p·T + L·q_m` equals the free troposphere's saturated one just over the inversion `c_p·T_+ + g·h_T + L·q*(T_+, p_+)`
    /// (`T_+ = T − Γ·h_T` on the climate's lapse): the column convects when its air is colder; nought without
    /// [`SeaCell::qe_air`] or where no air temperature lets the layer pass the troposphere.
    pub t_qe: Gf,
}

impl SeaLayer {
    /// ★ THE SEA'S EVAPORATION per square metre of sea as `A − B·W` in the column's water `W` (kg/m²; the vapour solve's
    /// diagonal): law (0) with the free troposphere holding the column, `q_m = (C_E·U·q*_s + V·q*_+·W/S)/D`,
    /// `D = C_E·U + V·(1 + q*_+·m_w/S)` — `(A, B)` in kg/m²/s and 1/s; nought where nothing evaporates.
    #[must_use]
    pub fn sea_law(&self) -> (Gf, Gf) {
        if (self.cu <= Gf::ZERO) | (self.s_free <= Gf::ZERO) {
            return (Gf::ZERO, Gf::ZERO);
        }
        let d = self.cu + self.v * (Gf::ONE + self.q_up_sat * self.m_w / self.s_free);
        let a = self.rho * self.cu * self.q_sea_sat * (Gf::ONE - self.cu / d);
        let b = self.rho * self.cu * self.v * self.q_up_sat / (self.s_free * d);
        (a, b)
    }
}

/// The bulk conductance over the sea at the cell's own wind, the last pass's gusts not yet known (the air-given mode's
/// thermals' first estimate), m/s.
fn cu_guess(c: &SeaCell, rho: Gf, t: Gf, g: Gf) -> Gf {
    sea_conductance(c.wind_m_s, rho, t, g)
}

/// ★ THE SEA'S LAYER of one cell's season (the design's cumulus form; bench round 1b), every unknown solved INSIDE the call by a
/// fixed count of passes and bisections:
/// - THE SKIN by its energy budget `A = L·E(T_s) + H(T_s)` (Penman's elimination), the bulk laws' conductances (§3.1);
/// - THE SUBCLOUD LAYER'S TOP by its heat budget in steady state `H/(ρc_p) + 0.2·F_b = Q_r·h` (the entrainment's flux the
///   flux-jump closure's, the layer cooled at the troposphere's rate);
/// - THE INVERSION by the corrected moist static energy budget under constant divergence, `(h_T − h)² = 2·h_T·H/(ρc_pQ_r)`;
/// - THE AIR ENTERING `V = a_c·w* + w(h)`, `w(h) = (Q_r/γ)·h/h_T`, the cumulus' cloud share by the humidity's tail
///   (Cuijpers & Bechtold 1995) over Sorbjan's spread; its humidity the transition layer's on Betts' mixing line,
///   `q_in = q_m − α·(q_m − q_+)`, `α = δ/(2·(h_T − h))`, `δ = 0.3·h`;
/// - THE LAYER'S HUMIDITY by law (0), `q_m = (C_E·U·q*(T_s) + V·α·q_+)/(C_E·U + V·α)`, by bisection (its residual monotone);
/// - THE FREE TROPOSPHERE holding the column: `W = (m_sub + m_cl/2)·q_m + RH_free·(m_cl·q*_+/2 + W*_free)`.
#[must_use]
pub fn sea_layer(air: &BodyAir, c: &SeaCell) -> SeaLayer {
    let air_given = c.t_is_sea & (c.t_air > Gf::ZERO);
    let mut out = SeaLayer {
        t_air: if air_given { c.t_air } else { c.t_a },
        ..SeaLayer::default()
    };
    let mut q_m = Gf::ZERO;
    for _ in 0..SEA_PASSES {
        out = sea_pass(air, c, &out, q_m);
        q_m = out.q_m;
        if out.rho <= Gf::ZERO {
            return out;
        }
    }
    out
}

/// ★ ONE PASS OF THE SEA'S LAYER (the law of [`sea_layer`], ruling B167): from the last pass `out` (or a fresh one) and the
/// layer's humidity `q_m`, the next — the two-layer balance runs one pass a step from the step before (the layer settles in
/// about half a day against a step of days: its steady state), [`sea_layer`] runs [`SEA_PASSES`] from a start.
#[must_use]
pub fn sea_pass(air: &BodyAir, c: &SeaCell, out: &SeaLayer, q_m: Gf) -> SeaLayer {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let l = Gf::from_f64(L_J_KG);
    let eps = r_d / Gf::from_f64(R_V);
    if (air.lapse_k_m <= Gf::ZERO) | (c.p_pa <= Gf::ZERO) | (c.cooling_k_s <= Gf::ZERO) {
        return SeaLayer::default();
    }
    let gamma_d = g / c_p;
    let gamma = gamma_d - air.lapse_k_m;
    let p = c.p_pa;
    let q_star = |tk: Gf, pp: Gf| saturated(tk, pp, eps);
    let on_lapse = |t0: Gf, p0: Gf, dz: Gf| -> (Gf, Gf) {
        let tz = (t0 - air.lapse_k_m * dz).greater(Gf::ONE);
        (tz, p0 * (tz / t0).powf(g / (r_d * air.lapse_k_m)))
    };
    let free_sat = |tk: Gf| saturation_vapour_pa(tk) * tk / (l * air.lapse_k_m);
    let air_given = c.t_is_sea & (c.t_air > Gf::ZERO);
    let q_m = if q_m > Gf::ZERO {
        q_m
    } else {
        Gf::from_f64(0.8) * q_star(c.t_a, p)
    };
    // The air's temperature this pass: the climate's, or (the sea's surface given) the last pass's air.
    let t = if air_given {
        c.t_air
    } else if out.t_air > Gf::ZERO {
        out.t_air
    } else {
        c.t_a
    };
    let dry = |z: Gf| -> (Gf, Gf) {
        let tz = t - gamma_d * z;
        (tz, p * (tz / t).powf(g / (r_d * gamma_d)))
    };
    let rho = p / (r_d * t * (Gf::ONE + Gf::from_f64(0.61) * q_m));
    // The thermals: over a given sea the subcloud layer's heat budget fixes its sensible heat, `H/(ρc_p) = Q_r·h/1.2`
    // (the layer to its air's condensation level), whose buoyancy (with the last pass's evaporation) drives them — so a
    // calm sea still exchanges by free convection; over a sea whose skin is solved, the last pass's thermals.
    let thermals = if air_given {
        let cu_prev = if out.cu > Gf::ZERO {
            out.cu
        } else {
            cu_guess(c, rho, t, g)
        };
        let f_now = cu_prev * (c.t_a - t) + Gf::from_f64(0.61) * t * out.e.greater(Gf::ZERO) / rho;
        let rh_now = (vapour_pa(q_m, p, eps) / saturation_vapour_pa(t)).lesser(Gf::ONE);
        let h_now = condensation_level_m(p, t, rh_now, g);
        if (f_now > Gf::ZERO) & (h_now > Gf::ZERO) {
            (g / t * f_now * h_now).powf(Gf::ONE / Gf::from_i64(3))
        } else {
            Gf::ZERO
        }
    } else if c.t_is_sea {
        let rh_now = (vapour_pa(q_m, p, eps) / saturation_vapour_pa(t)).lesser(Gf::ONE);
        let h_now = condensation_level_m(p, t, rh_now, g);
        let f_now = c.cooling_k_s * h_now / (Gf::ONE + Gf::from_f64(ENTRAINMENT_RATIO))
            + Gf::from_f64(0.61) * t * out.e.greater(Gf::ZERO) / rho;
        if (f_now > Gf::ZERO) & (h_now > Gf::ZERO) {
            (g / t * f_now * h_now).powf(Gf::ONE / Gf::from_i64(3))
        } else {
            Gf::ZERO
        }
    } else {
        out.w_star
    };
    // The wind with the thermals' gusts; the conductances.
    let gusts = Gf::from_f64(GUSTINESS) * thermals;
    let u = (c.wind_m_s * c.wind_m_s + gusts * gusts).sqrt();
    // An ice-covered sea exchanges by the same bulk law (no switch at the freezing point: the ice's albedo is the energy
    // balance's continuous frozen share; the ice's own vapour pressure and roughness registered).
    let cu = sea_conductance(u, rho, t, g);
    // THE SKIN: given (the sea's surface, the climate's slab), or by its energy budget — bisection on T_s over ±30 K of
    // the air (the budget's residual rises with T_s).
    let t_s = if c.t_is_sea {
        c.t_a
    } else {
        let resid = |ts: Gf| {
            l * rho * cu * (q_star(ts, p) - q_m) + rho * c_p * cu * (ts - t) - c.available_w_m2
        };
        let (mut lo, mut hi) = (t - Gf::from_i64(30), t + Gf::from_i64(30));
        for _ in 0..BISECTIONS {
            let mid = Gf::HALF * (lo + hi);
            if resid(mid) > Gf::ZERO {
                hi = mid
            } else {
                lo = mid
            }
        }
        Gf::HALF * (lo + hi)
    };
    let e = rho * cu * (q_star(t_s, p) - q_m);
    let h_flux = rho * c_p * cu * (t_s - t);
    let f_b = h_flux / (rho * c_p) + Gf::from_f64(0.61) * t * e / rho;
    // THE SUBCLOUD LAYER'S TOP at its air's condensation level (Betts 1976's limit: the cumulus hold the layer's top at
    // its cloud base); the thermals over it by the surface's buoyancy flux.
    let rh_now = (vapour_pa(q_m, p, eps) / saturation_vapour_pa(t)).lesser(Gf::ONE);
    let h = condensation_level_m(p, t, rh_now, g);
    let w_star = if (f_b > Gf::ZERO) & (h > Gf::ZERO) {
        (g / t * f_b * h).powf(Gf::ONE / Gf::from_i64(3))
    } else {
        Gf::ZERO
    };
    // THE INVERSION by the whole layer's steady moist static energy under constant divergence (the corrected form):
    // `(h_T − h)² = 2·h_T·k`, `k = H/(ρ c_p Q_r)` — `h_T = h + k + √(k² + 2·h·k)`.
    let k = (h_flux / (rho * c_p * c.cooling_k_s)).greater(Gf::ZERO);
    let mut h_t = h + k + (k * k + Gf::TWO * h * k).sqrt();
    // The layers' masses and the free troposphere over the inversion (the climate's lapse from the ground).
    let (t_h, p_h) = dry(h);
    let solve_free = |h_t: Gf, q_m: Gf| -> (Gf, Gf, Gf, Gf, Gf) {
        let (_, p_t) = on_lapse(t_h, p_h, h_t - h);
        let t_up = (t - air.lapse_k_m * h_t).greater(Gf::ONE);
        let q_up = q_star(t_up, p_t);
        let m_sub = (p - p_h) / g;
        let m_cl = (p_h - p_t) / g;
        let rh_free = (c.w_kg_m2 - (m_sub + Gf::HALF * m_cl) * q_m)
            / (Gf::HALF * m_cl * q_up + free_sat(t_up));
        let phi = Gf::HALF * m_cl / (m_sub + m_cl).greater(Gf::from_f64(1.0e-9));
        (
            rh_free,
            q_up,
            phi,
            m_sub + Gf::HALF * m_cl,
            Gf::HALF * m_cl * q_up + free_sat(t_up),
        )
    };
    let (mut rh_free, mut q_up, mut phi, mut m_w, mut s_free) = solve_free(h_t, q_m);
    // THE COLUMN SETS THE CLOUD LAYER WHEN IT CANNOT HOLD IT: the inversion lowered (bisection) until the free
    // troposphere's humidity is nought.
    if rh_free < Gf::ZERO {
        let (mut lo, mut hi) = (h, h_t);
        for _ in 0..BISECTIONS {
            let mid = Gf::HALF * (lo + hi);
            if solve_free(mid, q_m).0 < Gf::ZERO {
                hi = mid
            } else {
                lo = mid
            }
        }
        h_t = lo;
        let held = solve_free(h_t, q_m);
        rh_free = held.0.greater(Gf::ZERO);
        q_up = held.1;
        phi = held.2;
        m_w = held.3;
        s_free = held.4;
    }
    // THE WHOLE LAYER'S MOISTURE closed at the inversion: the clear air sinking there at `Q_r/γ` (in steady state the
    // inversion's entrainment), the cumulus layer on Betts' mixing line (`1 − φ`), the surface by the bulk law —
    // law (0) with `V·α = w_s·(1 − φ)` toward the free troposphere's air.
    let q_plus = rh_free * q_up;
    let vent = c.cooling_k_s / gamma * (Gf::ONE - phi);
    // ★ CONVECTIVE QUASI-EQUILIBRIUM (Emanuel, Neelin & Bretherton 1994; ruling B167 — the rain-driven downdraughts'
    // lagged loop refuted by the settle gate): where the layer's moist static energy would pass the free troposphere's
    // saturated moist static energy just over the inversion, the column convects and holds it there (convective
    // adjustment: a law, never a clamp) — the layer's humidity `(h*_+ − c_p·T_a)/L`, never under the air entering it.
    let q_budget =
        (cu * q_star(t_s, p) + vent * q_plus) / (cu + vent).greater(Gf::from_f64(1.0e-12));
    let t_inv = (t - air.lapse_k_m * h_t).greater(Gf::ONE);
    let p_inv = p * (t_inv / t).powf(g / (r_d * air.lapse_k_m));
    let h_star = c_p * t_inv + g * h_t + l * q_star(t_inv, p_inv);
    let q_qe = ((h_star - c_p * t) / l).greater(q_plus);
    let convects = !c.qe_air & (q_budget > q_qe);
    let q_new = if convects { q_qe } else { q_budget };
    let (m_d, q_d) = (Gf::ZERO, if convects { q_qe } else { Gf::ZERO });
    let settle = (q_new - q_m).abs();
    let q_m = q_new;
    let (a_c, v) = (Gf::ZERO, vent);
    // The air over a given sea: the subcloud layer's heat budget, the surface's sensible heat and its entrainment's share
    // against the layer's radiative cooling.
    let t_air = if air_given {
        c.t_air
    } else if c.t_is_sea & (cu > Gf::ZERO) & (thermals > Gf::ZERO) {
        t_s - c.cooling_k_s * h / ((Gf::ONE + Gf::from_f64(ENTRAINMENT_RATIO)) * cu)
    } else if c.t_is_sea {
        t_s
    } else {
        t
    };
    // ★ STAGE B: the air on the layer's moist adiabat, by bisection on `h*_+(T) − h_b(T)` (it rises with `T`: the saturation
    // grows faster than `c_p`); under the bracket the inversion stands at 150 K (no vapour), over it at the sea's own
    // temperature at the inversion's lower pressure — more than the layer holds unless the free troposphere is
    // oversaturated (a registered defect), where the bracket's top steps up until it holds the root.
    let t_qe = if c.qe_air {
        let excess = |tk: Gf| {
            let t_up = tk - air.lapse_k_m * h_t;
            let p_up = p * (t_up / tk).powf(g / (r_d * air.lapse_k_m));
            c_p * t_up + g * h_t + l * q_star(t_up, p_up) - c_p * tk - l * q_m
        };
        let (mut lo, mut hi) = (
            Gf::from_i64(150) + air.lapse_k_m * h_t,
            t_s + air.lapse_k_m * h_t + Gf::ONE,
        );
        if excess(lo) >= Gf::ZERO {
            Gf::ZERO
        } else {
            while excess(hi) <= Gf::ZERO {
                hi += hi - lo;
            }
            for _ in 0..BISECTIONS {
                let mid = Gf::HALF * (lo + hi);
                if excess(mid) > Gf::ZERO {
                    hi = mid
                } else {
                    lo = mid
                }
            }
            Gf::HALF * (lo + hi)
        }
    } else {
        Gf::ZERO
    };
    let rh = (vapour_pa(q_m, p, eps) / saturation_vapour_pa(t)).lesser(Gf::ONE);
    SeaLayer {
        t_qe,
        t_s,
        e,
        h_flux,
        q_m,
        rh,
        z_lcl: condensation_level_m(p, t, rh, g),
        h,
        h_t,
        rh_free,
        a_c,
        m: a_c * w_star,
        v,
        w_star,
        t_air,
        settle,
        m_d,
        q_d,
        rho,
        cu,
        q_sea_sat: q_star(t_s, p),
        q_up_sat: q_up,
        m_w,
        s_free,
    }
}

/// ★ EARTH'S GREY GREENHOUSE OPTICAL DEPTH — the charter's own calibration point (`vd_physics::worldgen::charter`'s
/// `EARTH_TAU_IR`, Earth's 255 → 288 K by `T_s⁴ = T_eq⁴·(1 + 3τ/4)`): Prata's dry limit is Earth's greenhouse at this depth.
pub const EARTH_TAU_IR: f64 = 0.860;
/// The land's aerodynamic roughness, m (open land, Wieringa 1992's class; Earth's, named), and its heat roughness's share
/// (`ln(z_0/z_0h) ≈ 2.3`, Garratt 1992; named).
pub const LAND_ROUGHNESS_M: f64 = 0.1;
pub const LAND_HEAT_ROUGHNESS_SHARE: f64 = 0.1;

/// ★ THE AIR'S LONGWAVE EMISSIVITY seen from the surface (ruling B167; the two-layer design §11.1): the charter's own grey
/// greenhouse `τ_ir` for its dry part — Earth's dry transmissivity (Prata 1996's dry limit, `e^(−√1.2)`) raised to the body's
/// depth over Earth's (Beer's law in the optical depth) — times the water's own transmissivity by Prata on the column's water,
/// `(1 + w)·e^(−√(1.2 + 3w))` over its dry value; the clouds by Crawford & Duchon 1999, `ε = c + (1 − c)·ε_clear`. On Earth's
/// greenhouse exactly Prata; no greenhouse and no water: transparent; a deep greenhouse: opaque (Kirchhoff kept on every body).
#[must_use]
pub fn air_emissivity(tau_ir: Gf, w_kg_m2: Gf, cover: Gf) -> Gf {
    let w = w_kg_m2.greater(Gf::ZERO) / Gf::from_i64(10);
    let dry_limit = (-(Gf::from_f64(PRATA_A)).sqrt()).exp();
    let dry = if tau_ir > Gf::ZERO {
        dry_limit.powf(tau_ir / Gf::from_f64(EARTH_TAU_IR))
    } else {
        Gf::ONE
    };
    let water = (Gf::ONE + w) * (-(Gf::from_f64(PRATA_A) + Gf::from_f64(PRATA_B) * w).sqrt()).exp()
        / dry_limit;
    let clear = Gf::ONE - dry * water;
    let c = cover.clamp(Gf::ZERO, Gf::ONE);
    c + (Gf::ONE - c) * clear
}

/// ★ THE AIR'S SHARE OF THE KEPT SUNLIGHT (the two-layer design §11.1): Lacis & Hansen 1974's water vapour absorption on the
/// sunlight's water path (the column's water over the magnification at the sun's weighted cosine), `A(y)`; the surface keeps
/// the rest — `S_a = A·K`, `S_s = (1 − A)·K` (both never below nought; the reflected beam's own absorption and the other
/// absorbers registered).
#[must_use]
pub fn sunlight_share(w_kg_m2: Gf, mu: Gf) -> Gf {
    if mu <= Gf::ZERO {
        return Gf::ZERO;
    }
    let y = w_kg_m2.greater(Gf::ZERO) / Gf::from_i64(10) * Gf::from_f64(LH_M)
        / (Gf::from_f64(LH_N) * mu * mu + Gf::ONE).sqrt();
    (Gf::from_f64(LH_A) * y
        / ((Gf::ONE + Gf::from_f64(LH_B) * y).powf(Gf::from_f64(LH_C)) + Gf::from_f64(LH_D) * y))
        .clamp(Gf::ZERO, Gf::ONE)
}

/// ★ THE LAND'S BULK CONDUCTANCE `C_H·U`, m/s: the neutral log law at the wind's 10 m over the land's roughness and its heat
/// roughness (named), the wind `u` with the thermals' gusts.
#[must_use]
pub fn land_conductance(u: Gf) -> Gf {
    if u <= Gf::ZERO {
        return Gf::ZERO;
    }
    let kappa = Gf::from_f64(KARMAN);
    let z = Gf::from_f64(WIND_HEIGHT_M);
    let z0 = Gf::from_f64(LAND_ROUGHNESS_M);
    let z0h = z0 * Gf::from_f64(LAND_HEAT_ROUGHNESS_SHARE);
    kappa * kappa / ((z / z0).ln() * (z / z0h).ln()) * u
}

impl BodyAir {
    /// The body's air from its facts and words, the body's global annual mean of the kept sunlight `kept_mean`, W/m².
    #[must_use]
    pub fn of(
        body: &crate::BodyDefinition,
        words: &crate::solve::SolveWords,
        kept_mean: Gf,
    ) -> BodyAir {
        let g = Gf::from_i64(i64::from(body.facts().gravity_mm_s2)) / Gf::from_i64(1_000);
        let mu = Gf::from_i64(i64::from(words.mu_q8.unwrap_or(0)))
            * Gf::from_f64(crate::climate::MU_Q8_KG_MOL);
        let r_d =
            Gf::from_f64(crate::climate::GAS_CONSTANT_J_MOL_K) / mu.greater(Gf::from_f64(1.0e-9));
        let c_p = Gf::from_f64(3.5) * r_d;
        let p_sea = super::balance::balance_words(body, words).p_surf_pa;
        let available =
            Gf::from_f64(super::vapour::SURFACE_SW_SHARE - super::vapour::SURFACE_LW_SHARE)
                * kept_mean;
        BodyAir {
            g,
            r_d,
            c_p,
            lapse_k_m: crate::climate::lapse_rate_k_m(body.facts().gravity_mm_s2, words.mu_q8),
            p_sea_pa: p_sea,
            cooling_k_s: available * g / (c_p * p_sea.greater(Gf::ONE)),
            tau_ir: Gf::from_i64(i64::from(words.tau_ir_q12.unwrap_or(0))) / Gf::from_i64(4_096),
            bands: super::cloud_heights::star_band_shares(super::cloud_heights::star_class_teff(words.flags)),
        }
    }
}

/// ★ ONE CELL'S SEASON the layer reads: the surface air's temperature at the sea's level, K, and the ground's height, m; the
/// wind's speed, m/s, and its divergence, 1/s; the sea's share; the available energy, W/m²; and the surface's evaporation,
/// kg/m²/s, and its air's relative humidity the layer stands on (the last pass's).
#[derive(Clone, Copy, Debug, Default)]
pub struct LayerCell {
    pub t_sea_k: Gf,
    pub ground_m: Gf,
    pub wind_m_s: Gf,
    pub divergence: Gf,
    pub sea: Gf,
    pub available_w_m2: Gf,
    pub evaporation: Gf,
    pub rh: Gf,
}

/// ★ THE LAYER of one cell's season ([`layer`]).
#[derive(Clone, Copy, Debug, Default)]
pub struct Layer {
    /// The surface air at the ground: temperature, K, pressure, Pa, density, kg/m³.
    pub t_k: Gf,
    pub p_pa: Gf,
    pub rho: Gf,
    /// The surface's buoyancy flux, m·K/s, the thermals' velocity, m/s.
    pub flux: Gf,
    pub w_star: Gf,
    /// The condensation level of the layer's air over the ground, m.
    pub z_lcl: Gf,
    /// Whether the layer is capped under a stratocumulus, its top (the inversion), m, and the inversion's temperature jump, K.
    pub capped: bool,
    pub depth_m: Gf,
    pub jump_k: Gf,
    /// The entering air's speed the surface's air reads, `w_s·(1 − φ)`, m/s (nought: the layer saturates), and the cumulus'
    /// mass flux at their base, m/s (nought under a stratocumulus).
    pub entering: Gf,
    pub venting: Gf,
    /// The layer's mass and its water's share over the entering air's (`m·(1 − φ)`), kg/m², the saturation specific humidity
    /// just over the inversion, and the saturated column over it, kg/m².
    pub mass: Gf,
    pub wet_mass: Gf,
    pub q_top_sat: Gf,
    pub free_sat: Gf,
    /// The sea's surface: its saturation specific humidity, and the bulk law's conductance `C_E·U`, m/s (nought for no sea
    /// to evaporate: a frozen sea, no wind and no thermals).
    pub q_sea_sat: Gf,
    pub transfer: Gf,
}

/// ★ THE HUMIDITIES a layer holds under a column: the surface air's relative humidity, the free troposphere's, and the layer's
/// specific humidity.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Humidity {
    pub rh_surface: Gf,
    pub rh_free: Gf,
    pub q: Gf,
}

/// The specific humidity of a vapour pressure `e_pa` in air at `p_pa`.
fn specific(e_pa: Gf, p_pa: Gf, eps: Gf) -> Gf {
    eps * e_pa / (p_pa - (Gf::ONE - eps) * e_pa)
}

/// The saturation specific humidity at `t_k` and `p_pa` (the climate's saturation; the vapour's pressure held under half the
/// air's).
fn saturated(t_k: Gf, p_pa: Gf, eps: Gf) -> Gf {
    specific(saturation_vapour_pa(t_k).lesser(Gf::HALF * p_pa), p_pa, eps)
}

/// The vapour's pressure of air at `p_pa` holding `q`.
fn vapour_pa(q: Gf, p_pa: Gf, eps: Gf) -> Gf {
    q * p_pa / (eps + (Gf::ONE - eps) * q)
}

/// ★ THE BULK LAW'S CONDUCTANCE over the sea, `C_E·U`, m/s: the neutral log law at the wind's height over Charnock's and
/// Brutsaert's roughness (the friction velocity by six fixed-point steps from a thirtieth of the wind), for air of density
/// `rho` at `t_k` under gravity `g`, the wind `u` (gusts included).
#[must_use]
pub fn sea_conductance(u: Gf, rho: Gf, t_k: Gf, g: Gf) -> Gf {
    if u <= Gf::ZERO {
        return Gf::ZERO;
    }
    let kappa = Gf::from_f64(KARMAN);
    let z = Gf::from_f64(WIND_HEIGHT_M);
    let nu =
        Gf::from_f64(SUTHERLAND_B) * t_k * t_k.sqrt() / (t_k + Gf::from_f64(SUTHERLAND_S_K)) / rho;
    let roughness = |u_star: Gf| {
        Gf::from_f64(CHARNOCK) * u_star * u_star / g + Gf::from_f64(SMOOTH_SHARE) * nu / u_star
    };
    let mut u_star = u / Gf::from_i64(30);
    for _ in 0..6 {
        u_star = kappa * u / (z / roughness(u_star)).ln();
    }
    let z0m = roughness(u_star);
    let reynolds = u_star * z0m / nu;
    let z0q = z0m * (Gf::TWO - Gf::from_f64(2.46) * reynolds.sqrt().sqrt()).exp();
    kappa * kappa / ((z / z0m).ln() * (z / z0q).ln()) * u
}

/// ★ THE LAYER of one cell's season under the body's air ([`Layer`]).
#[must_use]
pub fn layer(air: &BodyAir, cell: &LayerCell) -> Layer {
    let (g, r_d, c_p) = (air.g, air.r_d, air.c_p);
    let l = Gf::from_f64(L_J_KG);
    let eps = r_d / Gf::from_f64(R_V);
    // No air or no lapse: no layer and no free troposphere over it.
    if (air.lapse_k_m <= Gf::ZERO) | (air.p_sea_pa <= Gf::ZERO) {
        return Layer::default();
    }
    let gamma_d = g / c_p;
    let gamma = gamma_d - air.lapse_k_m;
    let t = cell.t_sea_k - air.lapse_k_m * cell.ground_m;
    let p = air.p_sea_pa * (-(g * cell.ground_m) / (r_d * Gf::HALF * (cell.t_sea_k + t))).exp();
    let rh = cell.rh.clamp(Gf::from_f64(1.0e-3), Gf::ONE);
    let q = specific(rh * saturation_vapour_pa(t).lesser(Gf::HALF * p), p, eps);
    let rho = p / (r_d * t * (Gf::ONE + Gf::from_f64(0.61) * q));
    let sensible = cell.available_w_m2 - l * cell.evaporation;
    let flux = sensible / (rho * c_p) + Gf::from_f64(0.61) * t * cell.evaporation / rho;
    let z_lcl = condensation_level_m(p, t, rh, g);
    let cooling = air.cooling_k_s;
    let sinks = cell.divergence > Gf::ZERO;
    let z_i = if cooling > Gf::ZERO {
        Gf::from_f64(ENTRAINMENT_RATIO) * flux / cooling
    } else {
        Gf::ZERO
    };
    let capped = sinks & (flux > Gf::ZERO) & (z_i > z_lcl);
    // The clear air's subsidence over the layer by the radiative balance.
    let w_s = if (cooling > Gf::ZERO) & (gamma > Gf::ZERO) {
        cooling / gamma
    } else {
        Gf::ZERO
    };
    let dry = |z: Gf| -> (Gf, Gf) {
        let tz = t - gamma_d * z;
        (tz, p * (tz / t).powf(g / (r_d * gamma_d)))
    };
    // The layer's top and its pressure, the cumulus layer's mass share's half `φ`, the thermals' layer.
    let (h, p_top, phi, thermals) = if capped {
        (z_i, dry(z_i).1, Gf::ZERO, z_i)
    } else {
        let (t_lcl, p_lcl) = dry(z_lcl);
        let cumulus = if (sensible > Gf::ZERO) & (cooling > Gf::ZERO) {
            Gf::TWO * sensible / (rho * c_p * cooling)
        } else {
            Gf::ZERO
        };
        let t_top = (t_lcl - air.lapse_k_m * cumulus).greater(Gf::ONE);
        let p_top = p_lcl * (t_top / t_lcl).powf(g / (r_d * air.lapse_k_m));
        let phi = Gf::HALF * (p_lcl - p_top) / (p - p_top).greater(Gf::from_f64(1.0e-9));
        (z_lcl + cumulus, p_top, phi, z_lcl)
    };
    let w_star = if flux > Gf::ZERO {
        (g / t * flux * thermals).powf(Gf::ONE / Gf::from_i64(3))
    } else {
        Gf::ZERO
    };
    // The free troposphere just over the inversion stands on the climate's lapse from the ground.
    let t_up = (t - air.lapse_k_m * h).greater(Gf::ONE);
    let t_layer_top = if capped {
        dry(z_i).0
    } else {
        dry(z_lcl).0 - air.lapse_k_m * (h - z_lcl)
    };
    let mass = (p - p_top) / g;
    // The sea's surface: at the sea's level and the air's temperature; a frozen sea evaporates nothing (the phase rule).
    let sea_frozen = cell.t_sea_k <= Gf::from_f64(super::vapour::SEA_FREEZING_K);
    let gusts = Gf::from_f64(GUSTINESS) * w_star;
    let u = (cell.wind_m_s * cell.wind_m_s + gusts * gusts).sqrt();
    let rho_sea = air.p_sea_pa / (r_d * cell.t_sea_k);
    Layer {
        t_k: t,
        p_pa: p,
        rho,
        flux,
        w_star,
        z_lcl,
        capped,
        depth_m: h,
        jump_k: t_up - t_layer_top,
        entering: w_s * (Gf::ONE - phi),
        venting: if capped {
            Gf::ZERO
        } else {
            Gf::from_f64(MASS_FLUX_SHARE) * w_star
        },
        mass,
        wet_mass: mass * (Gf::ONE - phi),
        q_top_sat: saturated(t_up, p_top, eps),
        free_sat: saturation_vapour_pa(t_up) * t_up / (l * air.lapse_k_m),
        q_sea_sat: saturated(cell.t_sea_k, air.p_sea_pa, eps),
        transfer: if sea_frozen {
            Gf::ZERO
        } else {
            sea_conductance(u, rho_sea, cell.t_sea_k, g)
        },
    }
}

impl Layer {
    /// ★ THE SEA'S EVAPORATION per square metre of sea as `A − B·W` in the column's water `W` (kg/m²): the bulk law and the
    /// layer's budget in series with the column's free troposphere, the cell's land giving `land_kg_m2_s` (its share `1 − sea`
    /// of the cell) — `(A, B)`, kg/m²/s and 1/s; nought where nothing can carry vapour away.
    #[must_use]
    pub fn sea_law(&self, sea: Gf, land_kg_m2_s: Gf) -> (Gf, Gf) {
        let s = self.mass * self.q_top_sat + self.free_sat;
        if (self.entering <= Gf::ZERO) | (self.transfer <= Gf::ZERO) | (s <= Gf::ZERO) {
            return (Gf::ZERO, Gf::ZERO);
        }
        let cu = self.transfer;
        let share = Gf::ONE - self.wet_mass * self.q_top_sat / s;
        let d = self.entering + cu * sea * share;
        let a = (self.rho * cu * self.entering * self.q_sea_sat
            - cu * share * (Gf::ONE - sea) * land_kg_m2_s)
            / d;
        let b = self.rho * cu * self.entering * self.q_top_sat / (s * d);
        (a, b)
    }

    /// ★ THE SEA'S EVAPORATION per square metre of sea under a free troposphere held at `rh_free` (the day's turn of the layer:
    /// the free troposphere barely turns with the day, the layer does), the cell's land giving `land_kg_m2_s`: the bulk law and
    /// the budget in series, `E = (ρ·C_E·U·w_e·(q*_s − RH_free·q*_+) − C_E·U·(1 − sea)·E_land)/(w_e + C_E·U·sea)`.
    #[must_use]
    pub fn sea_under(&self, rh_free: Gf, sea: Gf, land_kg_m2_s: Gf) -> Gf {
        if (self.entering <= Gf::ZERO) | (self.transfer <= Gf::ZERO) {
            return Gf::ZERO;
        }
        let cu = self.transfer;
        (self.rho * cu * self.entering * (self.q_sea_sat - rh_free * self.q_top_sat)
            - cu * (Gf::ONE - sea) * land_kg_m2_s)
            / (self.entering + cu * sea)
    }

    /// ★ THE HUMIDITIES under a free troposphere held at `rh_free` with the cell's evaporation `e` (kg/m²/s): the budget's
    /// layer; a layer nothing enters saturates.
    #[must_use]
    pub fn humidities_under(&self, air: &BodyAir, rh_free: Gf, e: Gf) -> Humidity {
        let eps = air.r_d / Gf::from_f64(R_V);
        if self.p_pa <= Gf::ZERO {
            return Humidity::default();
        }
        let saturated_here = saturated(self.t_k, self.p_pa, eps);
        let q = if self.entering > Gf::ZERO {
            (rh_free * self.q_top_sat + e / (self.rho * self.entering))
                .lesser(saturated_here)
                .greater(Gf::ZERO)
        } else {
            saturated_here
        };
        Humidity {
            rh_surface: (vapour_pa(q, self.p_pa, eps) / saturation_vapour_pa(self.t_k))
                .lesser(Gf::ONE),
            rh_free,
            q,
        }
    }

    /// ★ THE HUMIDITIES under the column `w` (kg/m²) with the cell's evaporation `e` (kg/m²/s): the budget's layer, the free
    /// troposphere holding the rest of the column (none below nought); a layer nothing enters saturates.
    #[must_use]
    pub fn humidities(&self, air: &BodyAir, w: Gf, e: Gf) -> Humidity {
        let eps = air.r_d / Gf::from_f64(R_V);
        let s = self.mass * self.q_top_sat + self.free_sat;
        if (self.p_pa <= Gf::ZERO) | (s <= Gf::ZERO) {
            return Humidity::default();
        }
        let saturated_here = saturated(self.t_k, self.p_pa, eps);
        let (rh_free, q) = if self.entering > Gf::ZERO {
            let excess = e / (self.rho * self.entering);
            let rh_free = ((w - self.wet_mass * excess) / s).greater(Gf::ZERO);
            (
                rh_free,
                (rh_free * self.q_top_sat + excess).lesser(saturated_here),
            )
        } else {
            (
                ((w - self.wet_mass * saturated_here)
                    / self.free_sat.greater(Gf::from_f64(1.0e-9)))
                .greater(Gf::ZERO),
                saturated_here,
            )
        };
        let q = q.greater(Gf::ZERO);
        Humidity {
            rh_surface: (vapour_pa(q, self.p_pa, eps) / saturation_vapour_pa(self.t_k))
                .lesser(Gf::ONE),
            rh_free,
            q,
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
            lapse_k_m: Gf::from_f64(0.0063),
            p_sea_pa: Gf::from_f64(101_325.0),
            cooling_k_s: Gf::from_f64(1.0 / 86_400.0),
            ..BodyAir::default()
        }
    }

    fn trade_sea() -> LayerCell {
        LayerCell {
            t_sea_k: Gf::from_f64(299.0),
            ground_m: Gf::ZERO,
            wind_m_s: Gf::from_f64(7.0),
            divergence: Gf::from_f64(3.0e-6),
            sea: Gf::ONE,
            available_w_m2: Gf::from_f64(150.0),
            evaporation: Gf::from_f64(4.0e-5),
            rh: Gf::from_f64(0.8),
        }
    }

    /// ★ THE SUN'S WEIGHTED COSINE: at the equinox on the equator `∫cos²/∫cos` over a half turn is π/4; a polar night has none,
    /// a polar day under a sun 23° up its own sine.
    #[test]
    fn the_suns_weighted_cosine() {
        let eq = sunlit_cosine(Gf::ZERO, Gf::ONE, Gf::ZERO, Gf::ONE).to_f64();
        assert!((eq - std::f64::consts::FRAC_PI_4).abs() < 1.0e-9, "{eq}");
        let (sd, cd) = (Gf::from_f64(0.4), Gf::from_f64((1.0f64 - 0.16).sqrt()));
        assert_eq!(sunlit_cosine(-Gf::ONE, Gf::ZERO, sd, cd), Gf::ZERO);
        assert!((sunlit_cosine(Gf::ONE, Gf::ZERO, sd, cd).to_f64() - 0.4).abs() < 1.0e-9);
        let night = sunlit_cosine(
            Gf::from_f64(-0.99),
            Gf::from_f64((1.0f64 - 0.9801).sqrt()),
            sd,
            cd,
        );
        assert_eq!(night, Gf::ZERO);
    }

    /// ★ THE COLUMN'S COOLING: an Earth-like moist tropical column cools near a kelvin a day (Trenberth 2009's oceans 0.9);
    /// a cloudier column loses less at its surface; no air, no cooling.
    #[test]
    fn a_moist_column_cools_near_a_kelvin_a_day() {
        let air = earthlike();
        let cell = ColumnCell {
            t_k: Gf::from_f64(299.0),
            p_pa: Gf::from_f64(101_325.0),
            w_kg_m2: Gf::from_f64(45.0),
            cover: Gf::from_f64(0.2),
            toa_w_m2: Gf::from_f64(420.0),
            mu: Gf::from_f64(0.6),
            olr_w_m2: Gf::from_f64(265.0),
            tau_ir: Gf::from_f64(EARTH_TAU_IR),
        };
        let c = column_cooling(&air, &cell);
        let k_day = c.k_s.to_f64() * 86_400.0;
        assert!((0.3..2.5).contains(&k_day), "{c:?} {k_day}");
        let cloudy = column_cooling(
            &air,
            &ColumnCell {
                cover: Gf::from_f64(0.8),
                ..cell
            },
        );
        assert!(cloudy.lw_net < c.lw_net);
        assert_eq!(
            column_cooling(
                &air,
                &ColumnCell {
                    p_pa: Gf::ZERO,
                    ..cell
                }
            ),
            Cooling::default()
        );
        let thin = column_cooling(
            &air,
            &ColumnCell {
                p_pa: Gf::from_f64(600.0),
                toa_w_m2: Gf::ZERO,
                ..cell
            },
        );
        assert_eq!(thin.sw_air, Gf::ZERO);
    }

    /// ★ THE BULK LAW'S COEFFICIENT over a 7 m/s sea: COARE's measured neutral `C_E` about 1.1–1.3·10⁻³.
    #[test]
    fn the_sea_conducts_vapour_as_measured() {
        let u = Gf::from_f64(7.0);
        let c = (sea_conductance(
            u,
            Gf::from_f64(1.18),
            Gf::from_f64(299.0),
            Gf::from_f64(9.81),
        ) / u)
            .to_f64();
        assert!((1.0e-3..1.3e-3).contains(&c), "{c}");
        assert_eq!(
            sea_conductance(Gf::ZERO, Gf::ONE, Gf::from_f64(290.0), Gf::from_f64(9.81)),
            Gf::ZERO
        );
    }

    /// ★ THE TRADE SEA'S LAYER: its evaporation a few millimetres a day, its air between 60 and 95 % humid, the evaporation
    /// falling as the column fills, the budget closing on the column.
    #[test]
    fn a_trade_sea_evaporates_into_its_layer_and_the_column_closes() {
        // The trade wind's free troposphere cools some 2 K a day (Earth's subtropics).
        let air = BodyAir {
            cooling_k_s: Gf::from_f64(2.0 / 86_400.0),
            ..earthlike()
        };
        let layer = layer(&air, &trade_sea());
        assert!(!layer.capped && layer.entering > Gf::ZERO);
        let (a, b) = layer.sea_law(Gf::ONE, Gf::ZERO);
        assert!(b > Gf::ZERO);
        let w = Gf::from_f64(40.0);
        let e = a - b * w;
        let mm_day = e.to_f64() * 86_400.0;
        assert!((1.0..8.0).contains(&mm_day), "{mm_day}");
        let h = layer.humidities(&air, w, e);
        assert!((0.6..0.95).contains(&h.rh_surface.to_f64()), "{h:?}");
        // The column: the layer's water and the free troposphere's make the column back.
        let back = layer.wet_mass * h.q
            + h.rh_free * (layer.free_sat + (layer.mass - layer.wet_mass) * layer.q_top_sat);
        assert!((back - w).abs().to_f64() < 1.0e-6 * w.to_f64(), "{back:?}");
        // The surface's law: the evaporation the sea's saturation less the layer's air over its resistance.
        let surface = layer.rho * layer.transfer * (layer.q_sea_sat - h.q);
        assert!((surface - e).abs().to_f64() < 1.0e-9, "{surface:?} {e:?}");
        // Under its own free troposphere held, the day's law gives the same sea and the same layer.
        let under = layer.sea_under(h.rh_free, Gf::ONE, Gf::ZERO);
        assert!((under - e).abs().to_f64() < 1.0e-12, "{under:?} {e:?}");
        let held = layer.humidities_under(&air, h.rh_free, e);
        assert!((held.q - h.q).abs().to_f64() < 1.0e-12, "{held:?} {h:?}");
    }

    /// ★ A CAPPED LAYER, A LAYER NOTHING ENTERS, A FROZEN SEA, NO AIR: the stratocumulus' layer under sinking air, a converging
    /// cell whose ascent outruns its clouds' venting saturates, a frozen sea and an airless body evaporate nothing.
    #[test]
    fn the_layers_ends() {
        let air = earthlike();
        let capped = layer(
            &air,
            &LayerCell {
                t_sea_k: Gf::from_f64(290.0),
                available_w_m2: Gf::from_f64(120.0),
                evaporation: Gf::from_f64(2.0e-5),
                rh: Gf::from_f64(0.9),
                ..trade_sea()
            },
        );
        assert!(capped.capped && capped.jump_k > Gf::ZERO);
        let closed = layer(
            &BodyAir {
                cooling_k_s: Gf::ZERO,
                ..air
            },
            &LayerCell {
                divergence: Gf::from_f64(-1.0e-3),
                ..trade_sea()
            },
        );
        assert!(closed.entering <= Gf::ZERO);
        assert_eq!(closed.sea_law(Gf::ONE, Gf::ZERO), (Gf::ZERO, Gf::ZERO));
        assert_eq!(
            closed
                .humidities(&air, Gf::from_f64(40.0), Gf::ZERO)
                .rh_surface,
            Gf::ONE
        );
        assert_eq!(closed.sea_under(Gf::HALF, Gf::ONE, Gf::ZERO), Gf::ZERO);
        assert_eq!(
            closed.humidities_under(&air, Gf::HALF, Gf::ZERO).rh_surface,
            Gf::ONE
        );
        assert_eq!(
            Layer::default().humidities_under(&air, Gf::HALF, Gf::ZERO),
            Humidity::default()
        );
        let frozen = layer(
            &air,
            &LayerCell {
                t_sea_k: Gf::from_f64(260.0),
                ..trade_sea()
            },
        );
        assert_eq!(frozen.transfer, Gf::ZERO);
        let none = layer(
            &BodyAir {
                lapse_k_m: Gf::ZERO,
                ..air
            },
            &trade_sea(),
        );
        assert_eq!(none.sea_law(Gf::ONE, Gf::ZERO), (Gf::ZERO, Gf::ZERO));
        assert_eq!(
            none.humidities(&air, Gf::ONE, Gf::ZERO),
            Humidity::default()
        );
        // A cell half land: the land's evaporation takes the sea's share of what the layer can carry.
        let (a_sea, _) = layer(&air, &trade_sea()).sea_law(Gf::HALF, Gf::ZERO);
        let (a_land, _) = layer(&air, &trade_sea()).sea_law(Gf::HALF, Gf::from_f64(3.0e-5));
        assert!(a_land < a_sea);
    }
}
