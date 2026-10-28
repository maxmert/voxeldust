//! ★ THE STORMS' LAWS ON A BODY'S OWN FACTS (the weather design §3.3, WL12–WL14): where a body's mid-latitude storms can
//! grow and how large they are, from its spin, its gravity, its air and the season's temperature by latitude. Each law reads
//! the body's own facts, so another body gets other storms from the same code; no constant here was tuned toward Earth.
//!
//! - **The Coriolis parameter** `f = 2Ω·sin φ` and its northward rate `β = 2Ω·cos φ / a`.
//! - **The buoyancy frequency** `N² = (g/T)·(Γ_d − Γ)`, the dry adiabat `Γ_d = g/c_p` and the air's lapse `Γ` the climate's own
//!   (`vd_terrain::climate`: the moist share of the dry adiabat, `c_p = (7/2)·R/μ`) — the weather and the climate read one
//!   air.
//! - **The deformation radius** `L_R = N·H/|f|` (Gill 1982), and near the equator, where `f → 0`, the equatorial β-plane's
//!   `L_eq = √(N·H/β)` (Matsuno 1966): the smaller of the two is the radius the air feels (the f-plane law holds where it is
//!   the smaller; no floor on `f`).
//! - **The Eady wave**: its fastest wavelength `λ ≈ 3.9·L_R` and its growth `σ ≈ 0.31·g·(∂T/∂y)/(N·T)` (Eady 1949; Lindzen &
//!   Farrell 1980).
//! - **The Ekman spin-down** `τ_E = H·√(2/(K·|f_e|))` (Holton & Hakim 2013), `K` the boundary layer's eddy viscosity — a
//!   NAMED Earth calibration (the design §3.4 row 6), `f_e` the effective Coriolis parameter `N·H/L` of the radius above.
//! - **The thermal wind** `∂u/∂z = −(g/(f_e·T))·∂T/∂y` (Held & Hou 1980's use).
//! - **The storm zone**: a wave lives where the air is baroclinically UNSTABLE — the shear beats the β-effect, Phillips's
//!   criterion as Stone's supercriticality `ξ = f·g·|∂T/∂y| / (β·N²·H·T) > 1` (Phillips 1954; Stone 1978, "Baroclinic
//!   adjustment"; `ξ → 0` at the equator, about 2 in Earth's mid-latitudes) — and grows faster than the friction spins it
//!   down, `σ > 1/τ_E` (the design's WL14).
//!
//! **Example.** The home planet at 50° in its winter: its spin a third of Earth's, so its deformation radius is about four
//! thousand kilometres and its fastest storms about 16 000 km long — a storm zone of a few systems round the latitude circle.

/// ★ THE BOUNDARY LAYER'S EDDY VISCOSITY, m²/s — a NAMED Earth calibration (the design §3.4 row 6, ruling B131's WQ9: one
/// value, its source, written before any reading): 5 m²/s (Holton & Hakim 2013, "An Introduction to Dynamic Meteorology",
/// 5th ed., §8.4's Ekman layer example). The law owed: a boundary-layer law of the body.
pub const EDDY_VISCOSITY_M2_S: f64 = 5.0;

/// The Eady problem's fastest-growing wavelength in deformation radii (Eady 1949): `λ = 2π·L_R/1.61`.
pub const EADY_WAVELENGTH_PER_RADIUS: f64 = 2.0 * std::f64::consts::PI / 1.61;

/// The Eady problem's largest growth rate in units of `f·Λ/N` (Eady 1949; Lindzen & Farrell 1980): 0.31.
pub const EADY_GROWTH: f64 = 0.31;

/// What a body's air is, for its storms: the facts its told charter states, and its spin as its parent tells it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Air {
    /// The body's radius, metres.
    pub radius_m: f64,
    /// Its surface gravity, m/s².
    pub gravity_mps2: f64,
    /// Its spin rate, rad/s (as told, B137 Q1).
    pub spin_radps: f64,
    /// Its air's mean molecular mass, kg/mol.
    pub molar_mass_kg_mol: f64,
    /// The height of its troposphere, metres (the storms' depth).
    pub tropopause_m: f64,
}

impl Air {
    /// The air's heat capacity at constant pressure, J/(kg·K): `(7/2)·R/μ`, the climate's own.
    #[must_use]
    pub fn heat_capacity(&self) -> f64 {
        3.5 * vd_terrain::climate::GAS_CONSTANT_J_MOL_K / self.molar_mass_kg_mol
    }

    /// The buoyancy frequency `N`, 1/s, of air at `t_k`: `(g/T)·(Γ_d − Γ)`, `Γ` the climate's moist share of `Γ_d`.
    #[must_use]
    pub fn buoyancy(&self, t_k: f64) -> f64 {
        let dry = self.gravity_mps2 / self.heat_capacity();
        (self.gravity_mps2 / t_k * dry * (1.0 - vd_terrain::climate::LAPSE_MOIST_SHARE)).sqrt()
    }

    /// The Coriolis parameter `f = 2Ω·sin φ` at latitude `lat`, 1/s.
    #[must_use]
    pub fn coriolis(&self, lat: f64) -> f64 {
        2.0 * self.spin_radps * lat.sin()
    }

    /// The Coriolis parameter's northward rate `β = 2Ω·cos φ / a`, 1/(m·s).
    #[must_use]
    pub fn beta(&self, lat: f64) -> f64 {
        2.0 * self.spin_radps * lat.cos() / self.radius_m
    }

    /// ★ THE DEFORMATION RADIUS at `lat` for air at `t_k`, metres: the smaller of the f-plane's `N·H/|f|` and the equatorial
    /// β-plane's `√(N·H/β)` (both laws; each holds where it is the smaller).
    #[must_use]
    pub fn deformation_radius(&self, lat: f64, t_k: f64) -> f64 {
        let nh = self.buoyancy(t_k) * self.tropopause_m;
        let f_plane = nh / self.coriolis(lat).abs();
        let equatorial = (nh / self.beta(lat)).sqrt();
        f_plane.min(equatorial)
    }

    /// The effective Coriolis parameter `N·H/L` of that radius, 1/s (`|f|` off the equator).
    #[must_use]
    pub fn effective_coriolis(&self, lat: f64, t_k: f64) -> f64 {
        self.buoyancy(t_k) * self.tropopause_m / self.deformation_radius(lat, t_k)
    }

    /// The Ekman spin-down time at `lat`, seconds: `H·√(2/(K·f_e))`.
    #[must_use]
    pub fn spin_down_s(&self, lat: f64, t_k: f64) -> f64 {
        self.tropopause_m * (2.0 / (EDDY_VISCOSITY_M2_S * self.effective_coriolis(lat, t_k))).sqrt()
    }

    /// The Eady growth rate, 1/s, for a northward temperature gradient `dt_dy` (K/m) in air at `t_k`: `0.31·g·|∂T/∂y|/(N·T)`.
    #[must_use]
    pub fn eady_growth(&self, t_k: f64, dt_dy: f64) -> f64 {
        EADY_GROWTH * self.gravity_mps2 * dt_dy.abs() / (self.buoyancy(t_k) * t_k)
    }

    /// The fastest Eady wavelength at `lat`, metres: `3.9·L_R`.
    #[must_use]
    pub fn eady_wavelength(&self, lat: f64, t_k: f64) -> f64 {
        EADY_WAVELENGTH_PER_RADIUS * self.deformation_radius(lat, t_k)
    }

    /// ★ THE THERMAL WIND at `lat`: the eastward wind's growth with height, 1/s — `−(g/(f_e·T))·∂T/∂y`, its sign the
    /// hemisphere's (`f_e` carries `f`'s).
    #[must_use]
    pub fn thermal_wind(&self, lat: f64, t_k: f64, dt_dy: f64) -> f64 {
        -self.gravity_mps2 / (self.effective_coriolis(lat, t_k).copysign(lat) * t_k) * dt_dy
    }

    /// The net growth `σ − 1/τ_E`, 1/s: how much faster a wave grows than the friction spins it down.
    #[must_use]
    pub fn net_growth(&self, lat: f64, t_k: f64, dt_dy: f64) -> f64 {
        self.eady_growth(t_k, dt_dy) - 1.0 / self.spin_down_s(lat, t_k)
    }

    /// ★ THE SUPERCRITICALITY `ξ = |f|·g·|∂T/∂y| / (β·N²·H·T)` (Stone 1978; Phillips 1954's two-layer criterion in the
    /// continuous form): over one, the shear beats the β-effect and a baroclinic wave can grow at all.
    #[must_use]
    pub fn criticality(&self, lat: f64, t_k: f64, dt_dy: f64) -> f64 {
        let n = self.buoyancy(t_k);
        self.coriolis(lat).abs() * self.gravity_mps2 * dt_dy.abs()
            / (self.beta(lat) * n * n * self.tropopause_m * t_k)
    }

    /// ★ THE STORM ZONE'S TEST: the air is supercritical AND a wave outgrows the friction — inside the zone, the net
    /// growth; outside it, `None`.
    #[must_use]
    pub fn zone_growth(&self, lat: f64, t_k: f64, dt_dy: f64) -> Option<f64> {
        let net = self.net_growth(lat, t_k, dt_dy);
        ((self.criticality(lat, t_k, dt_dy) > 1.0) & (net > 0.0)).then_some(net)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Earth's facts (the laws on Earth's real numbers — a reading, never a target).
    fn earth() -> Air {
        Air {
            radius_m: 6.371e6,
            gravity_mps2: 9.81,
            spin_radps: 7.292e-5,
            molar_mass_kg_mol: 0.028_96,
            tropopause_m: 11_000.0,
        }
    }

    #[test]
    fn the_laws_on_earths_facts_read_earths_published_scales() {
        let e = earth();
        // c_p of air, 1 004 J/(kg·K); N about 0.01/s.
        assert!((e.heat_capacity() - 1_004.8).abs() < 1.0);
        let n = e.buoyancy(250.0);
        assert!((0.009..0.013).contains(&n), "{n}");
        // At 45°: f = 1.03 × 10⁻⁴, the deformation radius about a thousand km, the Eady wavelength about 4 000 km.
        let lat = 45f64.to_radians();
        assert!((e.coriolis(lat) - 1.031e-4).abs() < 1.0e-7);
        let l_r = e.deformation_radius(lat, 250.0);
        assert!((800.0e3..1_400.0e3).contains(&l_r), "{l_r}");
        assert!((e.eady_wavelength(lat, 250.0) / l_r - 3.902).abs() < 1.0e-3);
        // Earth's winter gradient (about 40 K over 4 500 km): an e-fold in about a day and a half (Hoskins & Valdes 1990's
        // order), and the Ekman spin-down a few days: the zone holds.
        let dt_dy = -40.0 / 4.5e6;
        let sigma = e.eady_growth(250.0, dt_dy);
        assert!(
            (1.0 / sigma / 86_400.0 - 1.0).abs() < 1.0,
            "{} d",
            1.0 / sigma / 86_400.0
        );
        assert!(e.net_growth(lat, 250.0, dt_dy) > 0.0);
        // The thermal wind: a westerly growing with height in the north's winter (a colder pole), and in the south's.
        assert!(e.thermal_wind(lat, 250.0, dt_dy) > 0.0);
        assert!(e.thermal_wind(-lat, 250.0, -dt_dy) > 0.0);
        // At the equator the β-plane's radius holds (f = 0): finite.
        let eq = e.deformation_radius(0.0, 300.0);
        assert!(eq.is_finite() && eq > 1.0e6, "{eq}");
        assert!(
            (e.effective_coriolis(0.0, 300.0) * eq - e.buoyancy(300.0) * 11_000.0).abs() < 1.0e-6
        );
        // No gradient, no growth: the friction wins.
        assert!(e.net_growth(lat, 250.0, 0.0) < 0.0);
        assert_eq!(e.zone_growth(lat, 250.0, 0.0), None);
        // Earth's mid-latitudes are supercritical (Stone 1978: about one to a few); the equator never is.
        let xi = e.criticality(lat, 250.0, dt_dy);
        assert!((1.0..6.0).contains(&xi), "{xi}");
        assert!(e.zone_growth(lat, 250.0, dt_dy).is_some());
        assert_eq!(e.criticality(0.0, 300.0, dt_dy), 0.0);
        assert_eq!(e.zone_growth(0.0, 300.0, dt_dy), None);
    }

    #[test]
    fn a_slower_spin_makes_wider_storms_on_the_same_air() {
        let e = earth();
        let slow = Air {
            spin_radps: e.spin_radps / 3.0,
            ..e
        };
        let lat = 50f64.to_radians();
        let ratio = slow.deformation_radius(lat, 250.0) / e.deformation_radius(lat, 250.0);
        assert!((ratio - 3.0).abs() < 1.0e-9, "{ratio}");
    }
}
