//! ★ THE SEA FLOOR'S SEDIMENT BY LAW (rulings B333–B335; the study `docs/investigation/2026-12-01/sea_floor_sources.md`, the
//! slice plan `water_volume_slices.md` §9–§10). What lies on the floor under the sea, by the waves that winnow it, the warmth and
//! light that grow carbonate on it, and the slope sediment can rest on — one law for the floor seen from under the water (the
//! floor companion's material words) and through it from above (the water's colour, Maritorena et al. 1994's floor albedo):
//!
//! - **THE MUD LINE** (George & Hill 2008, Marine Geology 254:121): the sand–mud transition lies where the waves' bed stress
//!   equals the erosion threshold of the largest mud grain (63 µm); their wave climate is the AVERAGE significant wave height and
//!   period — here the mean over the climate record's seasons of the drawn sea's waves (`crate::wet::sea_waves`). The bed's
//!   orbital velocity by linear theory, `u_b = πH/(T sinh kh)` with `ω² = gk tanh kh`; the stress `τ_w = ½ρ f_w u_b²`, van Rijn's
//!   friction `f_w = e^{−6 + 5.2 (A/k_s)^−0.19}` (at most 0.3, `A = u_b T/2π`, `k_s = 3 d₉₀`); the threshold Soulsby &
//!   Whitehouse's `θ_cr = 0.30/(1 + 1.2 D*) + 0.055 (1 − e^{−0.020 D*})` (as the rivers' competence, `vd_terrain::fine::l1`).
//!   Shallower than the line the floor is sand, deeper it is mud.
//! - **THE CARBONATE FACTORY**: where the year's coldest season is at least 18 °C (`crate::wet::CARBONATE_FACTORY_MIN_C`) and the
//!   floor lies in the photic zone — the depth where the sun's light in the visible band falls to a hundredth (Kirk's euphotic
//!   depth), through the sea's Case 1 water by Gordon's (1989) `K = 1.0395 (a + b_b)` — a STATED RULE: Bosscher & Schlager's
//!   (1992) light law needs a saturation light `I_k` of which only ranges are read (`carbonate_production_sources.md` §2.1).
//! - **BARE ROCK** where the floor stands steeper than loose sediment's repose (`vd_terrain::body::TAN_REPOSE`).
//!
//! THE COLOURS (measured, linear sRGB, as the land's law colours): shelf mud Werdell & Roesler 2003's clay/silt (5 %, flat); the
//! carbonate sand the mean of the in-water Bahamas ooid sand (HydroLight, CoBOP) and Maritorena et al.'s coral sand; the
//! terrigenous sand the land's sand under Lekner & Dorf's wet law — Zhang & Voss 2006 measured most natural sands submerged
//! between their wet and dry albedo, so the wet law is the lower bound (REGISTERED: no submerged measurement of our sand).
//!
//! **Example.** The home planet's calm sea (2–3 m/s): the average waves stand ~0.1 m high, their bed stress passes the 63 µm
//! grain's threshold only in the first metre or so — mud nearly to the waterline, a thin sand fringe, no carbonate (no coast's
//! coldest season reaches 18 °C there).

use crate::wet::Waves;

/// The largest mud grain, m: the sand–silt limit (George & Hill 2008's 63 µm).
pub const MUD_LIMIT_M: f64 = 63.0e-6;
/// Quartz's density over the water's (the rivers' competence: `s − 1` = 1.65).
pub const QUARTZ_S: f64 = 2.65;
/// The water's density, kg m⁻³, and kinematic viscosity, m² s⁻¹ (the rivers' competence's).
pub const WATER_KG_M3: f64 = 1000.0;
pub const KINEMATIC_VISCOSITY_M2_S: f64 = 1.0e-6;
/// Van Rijn's wave friction factor `e^{a + b (A/k_s)^c}`, at most [`FRICTION_MAX`]; `k_s` [`KS_PER_D90`] grains.
pub const VAN_RIJN_FRICTION: [f64; 3] = [-6.0, 5.2, -0.19];
pub const FRICTION_MAX: f64 = 0.3;
pub const KS_PER_D90: f64 = 3.0;
/// Gordon's (1989) factor of the diffuse attenuation, `K = 1.0395 (a + b_b)/μ`.
pub const GORDON: f64 = 1.0395;
/// The photic zone's floor: the light a hundredth of the surface's (Kirk's euphotic depth).
pub const PHOTIC_SHARE: f64 = 0.01;

/// ★ THE MEASURED COLOURS (linear sRGB): shelf mud (Werdell & Roesler 2003, clay/silt); the carbonate sand (the in-water ooid and
/// coral sands' mean); the terrigenous sand is [`sea_sand_colour`].
pub const SEA_MUD_LAW_COLOUR: [f64; 3] = [0.053, 0.050, 0.047];
pub const SEA_CARBONATE_LAW_COLOUR: [f64; 3] = [0.609, 0.519, 0.383];

/// The terrigenous sand under the water: the land's sand ([`crate::substance::LAW_COLOUR`]) under Lekner & Dorf's wet law.
#[must_use]
pub fn sea_sand_colour() -> [f64; 3] {
    let dry = crate::substance::LAW_COLOUR[vd_terrain::substance::Material::Sand as usize];
    dry.map(crate::wet::wet_albedo)
}

/// The wavenumber of a wave of angular frequency `omega` in water `h` deep (linear dispersion, Newton's steps from the
/// deep-water root).
#[must_use]
pub fn wavenumber(omega: f64, h: f64, g: f64) -> f64 {
    let mut k = (omega * omega / g).max(omega / (g * h).sqrt());
    for _ in 0..30 {
        let t = (k * h).tanh();
        let f = g * k * t - omega * omega;
        let df = g * t + g * k * h * (1.0 - t * t);
        let step = f / df;
        k -= step;
        if step.abs() < 1e-12 * k {
            break;
        }
    }
    k
}

/// ★ THE WAVES' BED STRESS, Pa, under waves `w` in water `h` deep on a body of gravity `g`, at a grain of `d` m (its roughness).
#[must_use]
pub fn bed_stress_pa(w: Waves, g: f64, h: f64, d: f64) -> f64 {
    if w.h0_m <= 0.0 || w.t_s <= 0.0 || h <= 0.0 {
        return 0.0;
    }
    let omega = std::f64::consts::TAU / w.t_s;
    let kh = wavenumber(omega, h, g) * h;
    if kh > 700.0 {
        return 0.0;
    }
    let u_b = std::f64::consts::PI * w.h0_m / (w.t_s * kh.sinh());
    let a = u_b * w.t_s / std::f64::consts::TAU;
    let [c0, c1, c2] = VAN_RIJN_FRICTION;
    let f_w = (c0 + c1 * (a / (KS_PER_D90 * d)).powf(c2)).exp();
    let f_w = if f_w < FRICTION_MAX {
        f_w
    } else {
        FRICTION_MAX
    };
    0.5 * WATER_KG_M3 * f_w * u_b * u_b
}

/// ★ THE THRESHOLD STRESS of a quartz grain `d` m on a body of gravity `g`, Pa (Soulsby & Whitehouse 1997).
#[must_use]
pub fn critical_stress_pa(d: f64, g: f64) -> f64 {
    let d_star =
        (g * (QUARTZ_S - 1.0) / (KINEMATIC_VISCOSITY_M2_S * KINEMATIC_VISCOSITY_M2_S)).cbrt() * d;
    let theta = 0.30 / (1.0 + 1.2 * d_star) + 0.055 * (1.0 - (-0.020 * d_star).exp());
    theta * (QUARTZ_S - 1.0) * WATER_KG_M3 * g * d
}

/// ★ THE MUD LINE, m under the water: the depth where the waves `w`'s bed stress falls to the 63 µm grain's threshold (George &
/// Hill 2008); nought where the waves move no mud grain even at the waterline.
#[must_use]
pub fn mud_line_m(w: Waves, g: f64) -> f64 {
    let tau_c = critical_stress_pa(MUD_LIMIT_M, g);
    let at = |h: f64| bed_stress_pa(w, g, h, MUD_LIMIT_M) - tau_c;
    let (mut lo, mut hi) = (1.0e-3, 4_000.0);
    if at(lo) <= 0.0 {
        return 0.0;
    }
    if at(hi) > 0.0 {
        return hi;
    }
    for _ in 0..80 {
        let mid = (lo * hi).sqrt();
        if at(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo * hi).sqrt()
}

/// ★ THE AVERAGE WAVES (George & Hill's statistic): the mean significant height and period of the seasons' waves under the
/// seasons' winds `speeds_m_s` (`crate::wet::sea_waves`); calm with none.
#[must_use]
pub fn average_waves(speeds_m_s: &[f64], g: f64) -> Waves {
    let n = speeds_m_s.len().max(1) as f64;
    let (h, t) = speeds_m_s
        .iter()
        .map(|&u| crate::wet::sea_waves(g, u))
        .fold((0.0, 0.0), |(h, t), w| (h + w.h0_m, t + w.t_s));
    Waves {
        h0_m: h / n,
        t_s: t / n,
    }
}

/// ★ THE PHOTIC ZONE'S DEPTH, m: where the sun's light overhead, the three channels' mean, falls to [`PHOTIC_SHARE`] through the
/// sea's water (Gordon's `K` on the Case 1 optics, `crate::ocean_optics::sea`).
#[must_use]
pub fn photic_depth_m() -> f64 {
    static PHOTIC: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *PHOTIC.get_or_init(photic_of_sea)
}

fn photic_of_sea() -> f64 {
    let w = crate::ocean_optics::sea();
    let k = [0, 1, 2].map(|i| GORDON * (w.absorb[i] + w.backscatter[i]));
    let light = |z: f64| k.iter().map(|k| (-k * z).exp()).sum::<f64>() / 3.0 - PHOTIC_SHARE;
    let (mut lo, mut hi) = (0.0, 2_000.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if light(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// ★ THE FLOOR'S LAWS OVER A DIRECTION `dir` (unit, the body's frame) of a body of gravity `g`: the seasons' winds of the
/// climate record there (`crate::chunks::sea_wind_reader`) give the average waves and the mud line, the coldest season the
/// carbonate factory's test; `None` with no record or no season.
#[must_use]
pub fn law_at(
    record: &vd_terrain::sea_wind::SeaWind,
    dir: [f64; 3],
    g: f64,
) -> Option<SeaFloorLaw> {
    let seasons = record.seasons as usize;
    if seasons == 0 {
        return None;
    }
    // ONE READING of the climate's cells over the direction, each season's wind speed weighed over them (the wind reader's
    // own rule, `crate::chunks::sea_wind_reader`; MEASURED before: a reader a season built the grid sixteen times a piece).
    use vd_terrain::Gf;
    let grid = vd_terrain::seasons::grid::ClimateGrid::new(Gf::ONE, record.rows as usize);
    let reading = grid.reading(dir.map(Gf::from_f64));
    let speeds: Vec<f64> = (0..seasons)
        .map(|s| {
            reading
                .iter()
                .map(|(cell, weight)| {
                    let w = weight.to_f64();
                    crate::season::season_cell_wind(record, *cell, s as i64 * 256).map_or_else(
                        || w * f64::from(record.speed_cms.get(*cell).copied().unwrap_or(0)) / 100.0,
                        |(e, n)| w * e.hypot(n),
                    )
                })
                .sum::<f64>()
        })
        .collect();
    Some(SeaFloorLaw {
        mud_line_m: mud_line_m(average_waves(&speeds, g), g),
        warm: crate::wet::coldest_season_c(record, dir)
            .is_some_and(|c| c >= crate::wet::CARBONATE_FACTORY_MIN_C),
        photic_m: photic_depth_m(),
    })
}

/// What one piece of sea knows of its floor's laws: the mud line, whether its sea is the carbonate factory's, the photic depth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeaFloorLaw {
    pub mud_line_m: f64,
    pub warm: bool,
    pub photic_m: f64,
}

/// ★ A FLOOR POINT'S SEDIMENT: the shares of bare rock, carbonate sand, terrigenous sand and mud at depth `depth_m` on a floor
/// of slope `tan`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FloorShares {
    pub rock: f64,
    pub carbonate: f64,
    pub sand: f64,
    pub mud: f64,
}

impl SeaFloorLaw {
    /// The floor at one point (each law whole where it holds).
    #[must_use]
    pub fn at(&self, depth_m: f64, tan: f64) -> FloorShares {
        let mut s = FloorShares::default();
        if tan > vd_terrain::body::TAN_REPOSE {
            s.rock = 1.0;
        } else if self.warm && depth_m < self.photic_m {
            s.carbonate = 1.0;
        } else if depth_m < self.mud_line_m {
            s.sand = 1.0;
        } else {
            s.mud = 1.0;
        }
        s
    }

    /// The sediment's albedo (no rock) at a depth: carbonate, sand or mud by the laws.
    #[must_use]
    pub fn sediment_colour(&self, depth_m: f64) -> [f64; 3] {
        let s = self.at(depth_m, 0.0);
        let sand = sea_sand_colour();
        [0, 1, 2].map(|i| {
            s.carbonate * SEA_CARBONATE_LAW_COLOUR[i]
                + s.sand * sand[i]
                + s.mud * SEA_MUD_LAW_COLOUR[i]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const G: f64 = 9.807;

    #[test]
    fn the_mud_line_deepens_with_the_waves() {
        // The 63 µm quartz grain's threshold on Earth: ~0.11 Pa (Soulsby's θ_cr ≈ 0.11 at D* ≈ 1.6).
        let tau = critical_stress_pa(MUD_LIMIT_M, G);
        assert!((0.08..0.15).contains(&tau), "{tau}");
        // Calm (2.3 m/s) waves winnow only the first metre or so; an Earth-like 6 m/s sea several metres; a 1.5 m swell of 10 s
        // tens of metres.
        let calm = mud_line_m(crate::wet::sea_waves(G, 2.3), G);
        let windy = mud_line_m(crate::wet::sea_waves(G, 6.0), G);
        let swell = mud_line_m(
            Waves {
                h0_m: 1.5,
                t_s: 10.0,
            },
            G,
        );
        assert!(
            calm < 3.0 && windy > calm && swell > 20.0,
            "{calm} {windy} {swell}"
        );
        // No waves: mud to the waterline.
        assert_eq!(
            mud_line_m(
                Waves {
                    h0_m: 0.0,
                    t_s: 0.0
                },
                G
            ),
            0.0
        );
        // The average of the seasons: between the calmest and the windiest.
        let avg = average_waves(&[2.0, 4.0], G);
        assert!(
            avg.h0_m > crate::wet::sea_waves(G, 2.0).h0_m
                && avg.h0_m < crate::wet::sea_waves(G, 4.0).h0_m
        );
    }

    #[test]
    fn the_floor_reads_rock_carbonate_sand_and_mud_by_its_laws() {
        let photic = photic_depth_m();
        // Clear Case 1 water lets the light reach ~100 m.
        assert!((60.0..140.0).contains(&photic), "{photic}");
        let law = SeaFloorLaw {
            mud_line_m: 5.0,
            warm: false,
            photic_m: photic,
        };
        assert_eq!(law.at(2.0, 0.1).sand, 1.0);
        assert_eq!(law.at(20.0, 0.1).mud, 1.0);
        assert_eq!(law.at(20.0, 1.0).rock, 1.0);
        let warm = SeaFloorLaw { warm: true, ..law };
        assert_eq!(warm.at(20.0, 0.1).carbonate, 1.0);
        assert_eq!(warm.at(photic + 1.0, 0.1).mud, 1.0);
        // The colours: mud the darkest, carbonate the brightest; the sand under water darker than the land's dry sand.
        let sand = sea_sand_colour();
        let dry = crate::substance::LAW_COLOUR[vd_terrain::substance::Material::Sand as usize];
        assert!(sand[1] < dry[1] && sand[1] > SEA_MUD_LAW_COLOUR[1]);
        assert!(SEA_CARBONATE_LAW_COLOUR[1] > sand[1]);
        // The kinds' table holds the law's colours (`crate::substance::SEA_SAND_LAW_COLOUR` to its six decimals).
        let held = crate::substance::SEA_SAND_LAW_COLOUR;
        assert!(
            (0..3).all(|i| (held[i] - sand[i]).abs() < 1e-6),
            "{held:?} {sand:?}"
        );
    }
}
