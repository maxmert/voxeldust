//! ★ THE ONE COPY OF THE MACRO SOLVE FOR THE BENCHES (rulings B37, B38; RE-BASED ON PHASE 2 of the ground step, rulings
//! B52–B53): a line-for-line copy of `vd_terrain::solve::solve_full` in which a bench may take ONE ruled law out at a
//! time — IN THE COPY ONLY. Nothing in the game reads this module: the game's solve is `vd_terrain::solve::solve_full`,
//! untouched (the owner, 2026-10-01: no test seams in the game; ruling B38: one bench, the binding rules unbroken).
//! THE CONTROL: with the default [`Laws`] — every law as the game runs it — the copy rebuilds the game's solve bit for
//! bit (the unit test `the_control_is_the_games_own_solve` on the home moon; the belts' bench's `phase2` case against
//! the release gate's pinned home artifact), or nothing a switch prints can be trusted.
//!
//! The copy calls the game's own law functions — the belts ([`vd_terrain::belts::belts`]), the joint law's sweep, the
//! stepped ice, the exact rebound, the landscape's time, the water's own paths, the peak law — so a switch can only take
//! a law OUT, back to the form the game had before it; the bench's own forms of the laws (runs 9–30,
//! `docs/investigation/2026-10-02/phase0_belts_bench.txt`) and the washboard bench's routing variants (rulings B10–B12)
//! ran on the pre-phase-2 erosion and are retired with it (DEFERRED D-TERRAIN-10: the variants return on the joint law
//! when R2 measures D∞, ruling B12).
//!
//! **Example.** The belts' bench solves the home planet in the copy twice — once as the game does, once with the water's
//! own paths taken out — and reads how many of the plateau's rivers end in closed basins each time. Neither run changes
//! a byte of the world the game solves.

use vd_terrain::BodyDefinition;

/// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (2026-10-13, ruling B94 step 2; the macro study's defect 1,
/// `docs/investigation/2026-10-11/macro_rain_rise_study.md`): the rain belt's factor renormalised so its area mean is one —
/// the belt then only moves the supply between latitudes and never removes it. Each band of the circulation is uniform in
/// the sine of the latitude, so the factor's area mean is `sinking + (rising − sinking)·8/15` (0.575) on any body. The
/// bench sets it (`belts_bench … +rain`); off, the copy is the game's. The rain is scaled after the game's climate, the
/// runoff and the aridity follow it; the ice's line does not (a probe, stated).
pub static RAIN_RENORMALISED: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// ★ THE COVER'S BASE AS A MARKER — A MEASUREMENT, NOT A LAW OF THE GAME (ruling B222; the sources
/// `docs/investigation/2026-11-10/cover_and_basement_sources.md` §2.7, §3, §5.1): the base of the sedimentary cover is a surface
/// fixed in the rock. It starts at the first ground less an inherited cover, rides every ROCK step (the uplift, the rebound)
/// and never a SURFACE step (the sweeps' cut and deposit, the talus, the ice, the craters, the peak law); where a surface step
/// lays rock on ground standing under the base (the basement bare), the base there becomes the ground it was laid on (a new
/// unconformity). The copy tracks one base for each inherited cover named here, in metres (empty: none tracked). It never
/// changes the ground, so the copy stays the game's whatever it holds.
pub static COVER_BASES_M: std::sync::Mutex<Vec<i32>> = std::sync::Mutex::new(Vec::new());

/// The tracked bases ([`COVER_BASES_M`]) and the ground at their last step.
struct CoverBases {
    covers_m: Vec<i32>,
    bases: Vec<Vec<i32>>,
    mark: Vec<i32>,
    /// The nodes a surface step re-based (rock laid on bare basement), summed over the solve, per cover.
    rebased: Vec<u64>,
    /// The first ground, and the rock's own rise since (every rock step summed), sixteenths: the exhumation is the rise less
    /// the ground's own change (the fold bench's internal zone reads it).
    start: Vec<i32>,
    risen: Vec<i32>,
    /// The tectonic part of the rise (the uplift steps alone, no rebound), sixteenths: the crust's thickening reads it.
    uplifted: Vec<i32>,
}

impl CoverBases {
    fn start(z: &[i32]) -> CoverBases {
        let covers_m = COVER_BASES_M.lock().map(|c| c.clone()).unwrap_or_default();
        let bases = covers_m
            .iter()
            .map(|&c| z.iter().map(|&h| h - c * Z_STEPS_PER_M).collect())
            .collect();
        let mark = if covers_m.is_empty() {
            Vec::new()
        } else {
            z.to_vec()
        };
        let rebased = vec![0; covers_m.len()];
        let start = mark.clone();
        let risen = vec![0; mark.len()];
        let uplifted = vec![0; mark.len()];
        CoverBases {
            covers_m,
            bases,
            mark,
            rebased,
            start,
            risen,
            uplifted,
        }
    }

    /// The ground moved by the surface since the last step: rock laid on bare basement re-bases the cover there.
    fn surface(&mut self, z: &[i32]) {
        if self.covers_m.is_empty() {
            return;
        }
        for (b, count) in self.bases.iter_mut().zip(self.rebased.iter_mut()) {
            for ((b, &m), &h) in b.iter_mut().zip(&self.mark).zip(z) {
                if (h > m) & (m < *b) {
                    *b = m;
                    *count += 1;
                }
            }
        }
        self.mark.copy_from_slice(z);
    }

    /// The rock moved since the last step (an uplift, `tectonic`, or a rebound): the base rides with it.
    fn rock(&mut self, z: &[i32], tectonic: bool) {
        if self.covers_m.is_empty() {
            return;
        }
        if tectonic {
            for ((u, &m), &h) in self.uplifted.iter_mut().zip(&self.mark).zip(z) {
                *u += h - m;
            }
        }
        for b in &mut self.bases {
            for ((b, &m), &h) in b.iter_mut().zip(&self.mark).zip(z) {
                *b += h - m;
            }
        }
        for ((r, &m), &h) in self.risen.iter_mut().zip(&self.mark).zip(z) {
            *r += h - m;
        }
        self.mark.copy_from_slice(z);
    }
}

/// ★ THE ACCOMMODATION LAWS UNDER MEASUREMENT — CANDIDATES THE BENCH ADDS, NOT LAWS OF THE GAME (ruling B223; the sources
/// `docs/investigation/2026-11-10/cover_and_basement_sources.md` §2.1–§2.4, §2.7): the solve only REMOVES rock, so the cover
/// survives only in closed hollows; on the Earth the ground also SINKS and fills. One bit a law, benched one at a time; zero is
/// the game's solve. [`ACCOMMODATION_SAG`] is the first.
pub static ACCOMMODATION: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// ★ LAW 1, THE THERMAL SAG AFTER THE RAISE (McKenzie 1978, as restated in full by Angevine, Heller & Paola 1990 ch. 4 and
/// Royden, Sclater & Von Herzen 1980; the cratonic basins and platforms by Allen & Armitage 2012 and Xie & Heller 2009): a plate's
/// last raise (the reworking law, [`raise_times`]) stretches its lithosphere by `β`; the crust's thinning sinks it at once (the
/// syn-rift term `S_i`) and the lithosphere's cooling sinks it after (`S_t`, time constant `τ = a²/(π²κ)`). Both are written
/// AIR-LOADED (the water's density out: the solve's sea is no load, and the rebound loads whatever fills the hole):
/// `S_i = a(1 − 1/β)[(ρm − ρc)(tc/a)(1 − αT₁tc/(2a)) − αT₁ρm/2] / [ρm(1 − αT₁)]`,
/// `S_t(t) = (4aαT₁/π²)(β/π)sin(π/β)(1 − e^(−t/τ))`. A plate the law never raised (its raise the body's own age — every plate of
/// a stagnant lid) never stretched: no sag. The sag scales with the node's crust share (the ocean floor's own cooling is its
/// depth law already). It moves the ROCK (the cover's base rides it) and loads nothing itself.
pub const ACCOMMODATION_SAG: u32 = 1;

/// ★ LAW 2, THE RIFTED MARGIN'S THERMAL SAG (McKenzie 1978 on the margin's own stretch; Sleep 1971's Atlantic shelf, Royden,
/// Sclater & Von Herzen 1980): a continent's edge where no boundary moves the ground (no belt, trench, arc, ridge or rift: the
/// ocean opened there long ago) is a rifted margin whose crust the land already thins by its crust share — the syn-rift sag is in
/// the land's Airy height. Its post-rift cooling is not: the stretch is the crust's own thinning, `β = t_c / t(S)` with
/// `t(S) = t_o + (t_c − t_o)·S` the land's own column, and the margin sinks `S·S_t(β)` after its plate's raise (weighted by the
/// share as law 1, so it fades to nothing at the ocean, whose floor keeps its own depth law, and in the interior, where `β` is
/// one). Additive to law 1 where both are on.
pub const ACCOMMODATION_MARGIN: u32 = 2;

/// The sag's named Earth calibrations (Angevine, Heller & Paola 1990, their constants for McKenzie 1978): the lithosphere's
/// thickness `a` (scaled, as the crust's, by the body's relief cap over Earth's), the volume expansion `α`, the asthenosphere's
/// temperature `T₁`, the thermal diffusivity `κ`. The densities are the game's own ([`vd_terrain::land`]).
pub const SAG_PLATE_M: f64 = 125_000.0;
pub const SAG_EXPANSION_PER_K: f64 = 3.28e-5;
pub const SAG_MANTLE_K: f64 = 1_333.0;
pub const SAG_DIFFUSIVITY_M2_S: f64 = 8.0e-7;

/// ★ THE STRETCH `β`, A NAMED SCATTER (an unrecoverable history, ruling T9): the cratonic basins' fitted stretch runs to 1.5
/// (Xie & Heller 2009: β 1.1–1.5; Allen & Armitage 2012: 1.05–1.2 in the Hudson Bay, under 1.6 in West Siberia), the shields
/// none — `β` uniform on `[1, SAG_BETA_MAX]` over the body, smooth at the basins' own size: the zero-isopach areas run from
/// 10⁵ to 3.5 × 10⁶ km² (Allen & Armitage 2012), whose geometric mean (5.9 × 10⁵ km²) is a disc 868 km across — the field's
/// cell ([`SAG_BASIN_M`]).
pub const SAG_BETA_MAX: f64 = 1.5;
pub const SAG_BASIN_M: f64 = 868_000.0;

/// One year in seconds (the Julian year).
const YEAR_S: f64 = 31_557_600.0;

/// The sag of each node over the solve ([`ACCOMMODATION_SAG`]): its stretch and its stretch time, and what it has sunk so far.
struct Sag {
    /// The node's air-loaded syn-rift sag and its final thermal sag, metres, already times its crust share (zero: none).
    rift_m: Vec<f64>,
    thermal_m: Vec<f64>,
    /// The node's stretch time, years from the solve's start.
    at_yr: Vec<u64>,
    tau_yr: f64,
    /// What each node has sunk so far, sixteenths (negative).
    applied: Vec<i32>,
    /// The stretch at each node (the map's reading).
    beta: Vec<f64>,
}

/// A 64-bit mix (SplitMix64's finaliser).
fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Smooth value noise in `[0, 1)` at a point measured in cells (trilinear over the eight corners, the quintic fade).
fn value_noise(seed: u64, p: vd_core::glam::DVec3) -> f64 {
    // ★ Gradient noise (Perlin 2002's improved form: a hashed edge direction at each lattice corner, the quintic fade):
    // the value noise first drawn here showed the lattice's squares in the stretch field (a bench defect, 2026-11-10).
    use vd_core::glam::DVec3;
    const DIRECTIONS: [[f64; 3]; 12] = [
        [1.0, 1.0, 0.0],
        [-1.0, 1.0, 0.0],
        [1.0, -1.0, 0.0],
        [-1.0, -1.0, 0.0],
        [1.0, 0.0, 1.0],
        [-1.0, 0.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 1.0, 1.0],
        [0.0, -1.0, 1.0],
        [0.0, 1.0, -1.0],
        [0.0, -1.0, -1.0],
    ];
    let base = p.floor();
    let f = p - base;
    let fade = |t: f64| t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
    let (u, v, w) = (fade(f.x), fade(f.y), fade(f.z));
    let corner = |dx: i64, dy: i64, dz: i64| {
        let mut h = mix64(seed);
        for c in [base.x as i64 + dx, base.y as i64 + dy, base.z as i64 + dz] {
            h = mix64(h ^ c as u64);
        }
        let g = DIRECTIONS[(h % 12) as usize];
        DVec3::new(g[0], g[1], g[2]).dot(f - DVec3::new(dx as f64, dy as f64, dz as f64))
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x00 = lerp(corner(0, 0, 0), corner(1, 0, 0), u);
    let x10 = lerp(corner(0, 1, 0), corner(1, 1, 0), u);
    let x01 = lerp(corner(0, 0, 1), corner(1, 0, 1), u);
    let x11 = lerp(corner(0, 1, 1), corner(1, 1, 1), u);
    lerp(lerp(x00, x10, v), lerp(x01, x11, v), w)
}

impl Sag {
    fn of(
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        land: &vd_terrain::land::Land,
        raise_yr: &[u64],
        age_yr: u64,
    ) -> Option<Sag> {
        use vd_terrain::land::{
            CONTINENTAL_CRUST_DENSITY_KGM3, EARTH_CONTINENTAL_CRUST_M, EARTH_RELIEF_CAP_M,
            MANTLE_DENSITY_KGM3,
        };
        let laws = ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed);
        if laws & (ACCOMMODATION_SAG | ACCOMMODATION_MARGIN) == 0 {
            return None;
        }
        let n = lattice.node_count();
        let cap_ratio = vd_terrain::land::relief_cap_m(body) / EARTH_RELIEF_CAP_M;
        let a = SAG_PLATE_M * cap_ratio;
        let at1 = SAG_EXPANSION_PER_K * SAG_MANTLE_K;
        let (rm, rc) = (MANTLE_DENSITY_KGM3, CONTINENTAL_CRUST_DENSITY_KGM3);
        let pi = std::f64::consts::PI;
        let tau_yr = a * a / (pi * pi * SAG_DIFFUSIVITY_M2_S) / YEAR_S;
        let e0 = 4.0 * a * at1 / (pi * pi);
        // The stretch field: the noise at the basins' cell, ranked to a uniform share over the body's nodes.
        let radius = body.radius_m();
        let seed = mix64(body.seed() ^ 0x5A61_6753_4167_0001);
        let mut beta = vec![1.0; n];
        if laws & ACCOMMODATION_SAG != 0 {
            let raw: Vec<f64> = (0..n as u32)
                .map(|k| {
                    value_noise(
                        seed,
                        crate::earth::dir_of(lattice, k) * (radius / SAG_BASIN_M),
                    )
                })
                .collect();
            let mut order: Vec<u32> = (0..n as u32).collect();
            order.sort_by(|&x, &y| raw[x as usize].total_cmp(&raw[y as usize]).then(x.cmp(&y)));
            for (rank, &k) in order.iter().enumerate() {
                beta[k as usize] = 1.0 + (SAG_BETA_MAX - 1.0) * (rank as f64 + 0.5) / n as f64;
            }
        }
        let t_o = vd_terrain::land::EARTH_OCEANIC_CRUST_M * cap_ratio;
        let freeboard = land.freeboard_factor.to_f64();
        let mut rift_m = vec![0.0; n];
        let mut thermal_m = vec![0.0; n];
        let mut at_yr = vec![0u64; n];
        for k in 0..n {
            let p = usize::from(land.plate[k]);
            if raise_yr[p] >= age_yr {
                beta[k] = 1.0;
                continue;
            }
            let share = f64::from(land.crust[k]) / 255.0;
            let b = beta[k];
            let tc = EARTH_CONTINENTAL_CRUST_M
                * cap_ratio
                * land.plates[p].crust_scatter.to_f64()
                * freeboard;
            let syn = a
                * (1.0 - 1.0 / b)
                * ((rm - rc) * (tc / a) * (1.0 - at1 * tc / (2.0 * a)) - at1 * rm / 2.0)
                / (rm * (1.0 - at1));
            rift_m[k] = share * syn;
            thermal_m[k] = share * e0 * (b / pi) * (pi / b).sin();
            if (laws & ACCOMMODATION_MARGIN != 0) & (land.uplift[k] == 0) & (share < 1.0) {
                let bm = tc / (t_o + (tc - t_o) * share);
                thermal_m[k] += share * e0 * (bm / pi) * (pi / bm).sin();
            }
            at_yr[k] = age_yr - raise_yr[p];
        }
        Some(Sag {
            rift_m,
            thermal_m,
            at_yr,
            tau_yr,
            applied: vec![0; n],
            beta,
        })
    }

    /// Each node's sag at `t`, metres down.
    fn at(&self, t: u64) -> Vec<f64> {
        (0..self.rift_m.len())
            .map(|k| {
                let at = self.at_yr[k];
                if (t <= at) | ((self.rift_m[k] == 0.0) & (self.thermal_m[k] == 0.0)) {
                    return 0.0;
                }
                self.rift_m[k]
                    + self.thermal_m[k] * (1.0 - (-((t - at) as f64) / self.tau_yr).exp())
            })
            .collect()
    }

    /// The pass `[t0, t1)`: each node sinks to its sag at `t1` (whole sixteenths, the remainder carried by the running total).
    fn step(&mut self, z: &mut [i32], t1: u64) {
        for (k, (h, applied)) in z.iter_mut().zip(self.applied.iter_mut()).enumerate() {
            let at = self.at_yr[k];
            if (t1 <= at) | ((self.rift_m[k] == 0.0) & (self.thermal_m[k] == 0.0)) {
                continue;
            }
            let t = (t1 - at) as f64;
            let sag_m = self.rift_m[k] + self.thermal_m[k] * (1.0 - (-t / self.tau_yr).exp());
            let target = -(sag_m * f64::from(Z_STEPS_PER_M)).round() as i32;
            *h += target - *applied;
            *applied = target;
        }
    }
}

/// ★ LAW 3, THE FOREDEEP: THE BELT'S WEIGHT BENDS THE PLATE BEFORE IT (Garfunkel & Greiling 2002 after Hetényi and Nadai; the
/// point load on a thin elastic plate over a fluid, Brotchie & Silvester 1969, Turcotte & Schubert 2014 §3): each pass the wedge's
/// rise is a load `P = ρc·g·ΔV` on its plate, which deflects every point at distance `r` by
/// `w(r) = −P·α²/(2πD)·kei(r/α)`, `α = (D/(ρm·g))^(1/4)` (the hole AIR-filled: whatever fills it loads the plate through the
/// solve's own rebound), `D = E·Te³/(12(1 − ν²))` from the body's elastic thickness; the deflection reaches zero near 3.9α and
/// rises in a low bulge beyond. THE LOAD BENDS ONLY THE PLATE IT STANDS ON: a plate's edge is a break (the trench, a ridge, a
/// suture), so the kernel is walked inside the loaded plate alone and scaled so that plate takes the load's whole volume
/// (`ρc/ρm` of it) — at a straight edge the scale is two, the broken plate's gain over the continuous one (Turcotte & Schubert
/// §3.18: `w₀ = V₀α³/(4D)` against `V₀α³/(8D)`). The belt's own nodes keep the surface its law gives them; the deflection moves
/// the ground no boundary moves (the foreland, the plains, the open ocean floor), so the trench, arcs, ridges and rifts keep
/// their profiles. The wedge's material that would fill its own deflection is not counted (a stated simplification: the load
/// is the surface rise).
pub const ACCOMMODATION_FOREDEEP: u32 = 4;

/// ★ RULING B224 Q8 (a), THE FREEBOARD AFTER THE SAG — bench only, with [`ACCOMMODATION_SAG`]: the freeboard law (Wise 1974)
/// is measured on Earth's COOLED continents, so it balances the first land as it will stand at the present, after the sag
/// the solve then applies over the history: the land copy's freeboard reads [`PRESENT_SAG_M`], the sag is read again on
/// the land it gives (its crust thickness follows the factor), twice.
pub const ACCOMMODATION_FREEBOARD_AFTER_SAG: u32 = 32;

/// The sag each node will have reached at the present, metres down, which the land copy's freeboard law reads (empty: none).
pub static PRESENT_SAG_M: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());

/// The kernel's reach in flexural parameters: `|kei|` at 12 is under 0.01 % of `kei(0)`, and the deflection inside it holds the
/// load's whole volume to 0.1 % (the unit test; at 8 it missed 0.7 %).
const FOREDEEP_REACH_ALPHAS: f64 = 12.0;

/// Kelvin's function `kei x` by its ascending series (Abramowitz & Stegun 1964, 9.9.12 with ν = 0); exact to the doubles' precision
/// over the kernel's reach.
fn kei(x: f64) -> f64 {
    if x < 1.0e-12 {
        return -std::f64::consts::FRAC_PI_4;
    }
    let q = x * x / 4.0;
    let q2 = q * q;
    let (mut ber, mut bei, mut tail) = (0.0, 0.0, 0.0);
    let (mut t_ber, mut t_bei) = (1.0, q);
    // ψ(2k + 2) at k = 0: 1 − γ.
    let mut psi = 1.0 - 0.577_215_664_901_532_9;
    for k in 0..60 {
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        ber += sign * t_ber;
        bei += sign * t_bei;
        tail += sign * psi * t_bei;
        let kk = f64::from(k);
        t_ber *= q2 / ((2.0 * kk + 1.0) * (2.0 * kk + 2.0)).powi(2);
        t_bei *= q2 / ((2.0 * kk + 2.0) * (2.0 * kk + 3.0)).powi(2);
        psi += 1.0 / (2.0 * kk + 2.0) + 1.0 / (2.0 * kk + 3.0);
        if (t_ber.abs() < 1.0e-20) & (t_bei.abs() < 1.0e-20) {
            break;
        }
    }
    -(x / 2.0).ln() * bei - std::f64::consts::FRAC_PI_4 * ber + tail
}

/// The foredeep's state over the solve ([`ACCOMMODATION_FOREDEEP`]).
struct Foredeep {
    coarse: vd_terrain::macro_lattice::MacroLattice,
    /// Each node's block on the coarse level, and the coarse nodes' directions.
    parent: Vec<u32>,
    coarse_dir: Vec<vd_core::glam::DVec3>,
    radius_m: f64,
    alpha_m: f64,
    /// `ρc·g·α²/(2πD)`: the deflection per cubic metre of load per unit of `−kei`.
    per_m3: f64,
    /// Each node's plate: the load bends the plate it stands on.
    plate: Vec<u8>,
    /// Each coarse block's plates and the area each holds in it, m².
    coarse_plates: Vec<Vec<(u8, f64)>>,
    /// Each loaded (block, plate)'s reach: the plate's coarse blocks within the kernel's reach, walked through the plate, with
    /// their `−kei(r/α)` scaled by the plate's gain (built on first load).
    reach: std::collections::BTreeMap<(u32, u8), Vec<(u32, f64)>>,
    /// The deflection so far at each coarse block, metres down, per loaded plate.
    w_c: std::collections::BTreeMap<u8, Vec<f64>>,
    /// The nodes the deflection moves, and what each has moved so far (sixteenths, down negative).
    open: Vec<bool>,
    applied: Vec<i32>,
    /// The readings: each reach's gain, the load's volume (m³) and the loads no plate could take.
    gains: Vec<f64>,
    load_m3: f64,
    lost_m3: f64,
}

impl Foredeep {
    fn of(
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        land: &vd_terrain::land::Land,
        belts: &Belts,
        words: &SolveWords,
    ) -> Option<Foredeep> {
        use vd_terrain::land::{
            CONTINENTAL_CRUST_DENSITY_KGM3, MANTLE_DENSITY_KGM3, POISSON_RATIO, YOUNG_MODULUS_PA,
        };
        if ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed) & ACCOMMODATION_FOREDEEP == 0 {
            return None;
        }
        let g = f64::from(body.facts().gravity_mm_s2) / 1_000.0;
        let te = f64::from(words.elastic_thickness_m);
        let d = YOUNG_MODULUS_PA * te * te * te / (12.0 * (1.0 - POISSON_RATIO * POISSON_RATIO));
        let alpha_m = (d / (MANTLE_DENSITY_KGM3 * g)).sqrt().sqrt();
        // The coarse level whose node is nearest half the flexural parameter.
        let mut k = 0u32;
        let mut best = f64::MAX;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            let off = (c.node_m() - alpha_m / 2.0).abs();
            if off < best {
                best = off;
                k = level;
            }
            level += 1;
        }
        let coarse = lattice.coarser(k)?;
        let n = lattice.node_count();
        let parent: Vec<u32> = (0..n as u32)
            .map(|node| {
                let (face, i, j) = lattice.split(node);
                coarse.index(face, i >> k, j >> k)
            })
            .collect();
        let coarse_dir: Vec<vd_core::glam::DVec3> = (0..coarse.node_count() as u32)
            .map(|c| crate::earth::dir_of(&coarse, c))
            .collect();
        let mut coarse_plates: Vec<Vec<(u8, f64)>> = vec![Vec::new(); coarse.node_count()];
        for node in 0..n {
            let here = &mut coarse_plates[parent[node] as usize];
            let p = land.plate[node];
            let a = lattice.area_m2(node as u32) as f64;
            match here.iter_mut().find(|(q, _)| *q == p) {
                Some((_, sum)) => *sum += a,
                None => here.push((p, a)),
            }
        }
        let open: Vec<bool> = (0..n)
            .map(|i| (land.uplift[i] == 0) & (belts.total[i] <= 0))
            .collect();
        eprintln!(
            "  the foredeep: α {:.1} km (Te {:.0} km), the kernel on the coarse level of {:.1} km, {} coarse blocks",
            alpha_m / 1_000.0,
            te / 1_000.0,
            coarse.node_m() / 1_000.0,
            coarse.node_count()
        );
        Some(Foredeep {
            coarse,
            parent,
            coarse_dir,
            radius_m: body.radius_m(),
            alpha_m,
            per_m3: CONTINENTAL_CRUST_DENSITY_KGM3 * g * alpha_m * alpha_m
                / (2.0 * std::f64::consts::PI * d),
            plate: land.plate.clone(),
            coarse_plates,
            reach: std::collections::BTreeMap::new(),
            w_c: std::collections::BTreeMap::new(),
            open,
            applied: vec![0; n],
            gains: Vec::new(),
            load_m3: 0.0,
            lost_m3: 0.0,
        })
    }

    /// The area plate `p` holds in coarse block `c`, m² (none where it holds nothing).
    fn area_on(&self, c: u32, p: u8) -> Option<f64> {
        self.coarse_plates[c as usize]
            .iter()
            .find(|(q, _)| *q == p)
            .map(|&(_, a)| a)
    }

    /// Plate `p`'s coarse blocks within the kernel's reach of `b`, walked through the plate over the coarse lattice's seam
    /// table, with their `−kei(r/α)` scaled so the plate takes the whole volume (`∫ −kei(r/α) dA = 2πα²` over the open plane),
    /// and that scale. Empty where the plate's part of the kernel holds no positive volume.
    fn reach_of(&self, b: u32, p: u8) -> (Vec<(u32, f64)>, f64) {
        use vd_terrain::macro_lattice::NO_NODE;
        let reach_m = FOREDEEP_REACH_ALPHAS * self.alpha_m;
        let mut seen = std::collections::BTreeSet::from([b]);
        let mut front = vec![b];
        let mut out = Vec::new();
        let mut held = 0.0;
        while !front.is_empty() {
            let mut next = Vec::new();
            for c in front {
                let r = (self.coarse_dir[c as usize] - self.coarse_dir[b as usize]).length()
                    * self.radius_m;
                let Some(area) = self.area_on(c, p) else {
                    continue;
                };
                if r > reach_m {
                    continue;
                }
                let kernel = -kei(r / self.alpha_m);
                held += kernel * area;
                out.push((c, kernel));
                for nb in self.coarse.neighbours(c) {
                    if (nb != NO_NODE) && seen.insert(nb) {
                        next.push(nb);
                    }
                }
            }
            front = next;
        }
        if held <= 0.0 {
            return (Vec::new(), 0.0);
        }
        let gain = 2.0 * std::f64::consts::PI * self.alpha_m * self.alpha_m / held;
        for o in &mut out {
            o.1 *= gain;
        }
        (out, gain)
    }

    /// The pass `[t0, t1)`: the wedge's rise loads its blocks on its own plate, the plate's coarse deflection grows, and every
    /// open node sinks (or rises on the bulge) to its plate's share of the coarse field read smoothly over its block's ring.
    fn step(
        &mut self,
        z: &mut [i32],
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        belts: &Belts,
        t0: u64,
        t1: u64,
    ) {
        use vd_terrain::macro_lattice::NO_NODE;
        let mut load: std::collections::BTreeMap<(u32, u8), f64> =
            std::collections::BTreeMap::new();
        for w in &belts.wedge {
            let step = vd_terrain::belts::wedge_step(w, t0, t1);
            if step != 0 {
                let v = step as f64 / f64::from(Z_STEPS_PER_M) * lattice.area_m2(w.node) as f64;
                let key = (self.parent[w.node as usize], self.plate[w.node as usize]);
                *load.entry(key).or_insert(0.0) += v;
            }
        }
        if load.is_empty() {
            return;
        }
        let cn = self.coarse.node_count();
        let mut touched: std::collections::BTreeMap<u8, Vec<bool>> =
            std::collections::BTreeMap::new();
        for ((b, p), v) in load {
            if !self.reach.contains_key(&(b, p)) {
                let (r, gain) = self.reach_of(b, p);
                self.gains.push(gain);
                self.reach.insert((b, p), r);
            }
            let reach = &self.reach[&(b, p)];
            self.load_m3 += v;
            if reach.is_empty() {
                self.lost_m3 += v;
                continue;
            }
            let w = self.w_c.entry(p).or_insert_with(|| vec![0.0; cn]);
            let t = touched.entry(p).or_insert_with(|| vec![false; cn]);
            for &(c, kernel) in reach {
                w[c as usize] += v * self.per_m3 * kernel;
                t[c as usize] = true;
            }
        }
        let spacing = self.coarse.node_m();
        let mut applied = std::mem::take(&mut self.applied);
        for (node, (h, applied)) in z.iter_mut().zip(applied.iter_mut()).enumerate() {
            if !self.open[node] {
                continue;
            }
            let p = self.plate[node];
            let Some(t) = touched.get(&p) else {
                continue;
            };
            let w = &self.w_c[&p];
            let pc = self.parent[node];
            let ring = self.coarse.neighbours(pc);
            if !t[pc as usize] && ring.iter().all(|&c| (c == NO_NODE) || !t[c as usize]) {
                continue;
            }
            let here = crate::earth::dir_of(lattice, node as u32);
            let (mut sum, mut weight) = (0.0, 0.0);
            for c in std::iter::once(pc).chain(ring.into_iter().filter(|&c| c != NO_NODE)) {
                if self.area_on(c, p).is_none() {
                    continue;
                }
                let d = (self.coarse_dir[c as usize] - here).length() * self.radius_m;
                let tent = (1.0 - d / (1.5 * spacing)).max(0.0);
                sum += tent * w[c as usize];
                weight += tent;
            }
            if weight <= 0.0 {
                continue;
            }
            let target = -(sum / weight * f64::from(Z_STEPS_PER_M)).round() as i32;
            *h += target - *applied;
            *applied = target;
        }
        self.applied = applied;
    }

    /// The readings at the solve's end: the load, what the plates took, what the open ground moved, and the plates' gains.
    fn report(&self, lattice: &vd_terrain::macro_lattice::MacroLattice) {
        use vd_terrain::land::{CONTINENTAL_CRUST_DENSITY_KGM3, MANTLE_DENSITY_KGM3};
        let (mut down, mut up) = (0.0, 0.0);
        for (node, &a) in self.applied.iter().enumerate() {
            let v = f64::from(a) / f64::from(Z_STEPS_PER_M) * lattice.area_m2(node as u32) as f64;
            if a < 0 {
                down -= v;
            } else {
                up += v;
            }
        }
        let mut g = self.gains.clone();
        g.sort_by(f64::total_cmp);
        let q = |f: f64| {
            if g.is_empty() {
                f64::NAN
            } else {
                g[((g.len() - 1) as f64 * f).round() as usize]
            }
        };
        eprintln!(
            "  the foredeep: the belts' load {:.3e} km³ (no plate took {:.3e}); the plates' share ρc/ρm {:.3e} km³; the open \
             ground sank {:.3e} km³ and rose {:.3e} km³ on the bulges; the plates' gains over {} reaches 10th/50th/90th/max \
             {:.2} / {:.2} / {:.2} / {:.2}",
            self.load_m3 / 1.0e9,
            self.lost_m3 / 1.0e9,
            (self.load_m3 - self.lost_m3) * CONTINENTAL_CRUST_DENSITY_KGM3
                / MANTLE_DENSITY_KGM3
                / 1.0e9,
            down / 1.0e9,
            up / 1.0e9,
            g.len(),
            q(0.1),
            q(0.5),
            q(0.9),
            q(1.0)
        );
    }
}

/// ★ RULING B224 Q9, THE RIVERS' DEPOSIT — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (`docs/investigation/2026-11-10/river_deposit_sources.md`): the rivers drop the rock they cannot carry. Davy & Lague 2009's
/// erosion–deposition (the bed gains `D = V·Qs/Q`, `V` a settling rate, `Qs` the rock the water carries) in Hergarten 2020's
/// rescaled form (his eq. 34: the cut times `1 + V·A/Q`, so ground that rises evenly wears exactly as the joint law's
/// calibration says, and rock is laid only where the uplift is uneven), on each node's OUTFLOW (Shobe et al. 2017 eq. 30–31: a
/// node never lays more rock than reaches it). Implicit on the sweep's own tree, outlets first, the node's height `x` over its
/// receiver's base solving `x − x₀′ + c′·(x/L)^n = 0` with `x₀′ = x₀ + V·W/(Q + V·a)`, `c′ = c·(Q + V·A)/(Q + V·a)` (`W` the
/// rock reaching it from its donors over the sweep, `a` its area, `A` its drainage area); the donors' rock coupled by Yuan et
/// al. 2019's Gauss–Seidel iterations, each tree until no node's height changes. Only DRY nodes lay rock (no lake water, not the
/// connected ocean): the rock reaching a lake or the sea goes on by the game's own walk (the lakes' room, the closed bodies,
/// `to_sea`), which receives the NET rock at each dry chain's exit. The landscape's time scales the deposit as it scales the cut
/// (a stated choice). Laid rock is as hard as its region's own (B224 Q9, no law exists) and loads the plate at the named
/// sediment density (B224 Q6) — in the air on land, less fresh water's in the lakes the walk fills.
pub const ACCOMMODATION_DEPOSIT: u32 = 8;

/// The settling rate `V = 1/ζ`, m/yr: Guerit et al. 2019's median ζ, 17 yr/m, over 68 natural catchment–fan systems read at
/// `n = 2` (NAMED; not yet recomputed at the joint law's `n = 2.2` — their Table DR2 unread).
pub const DEPOSIT_V_M_YR: f64 = 1.0 / 17.0;

/// The laid rock's density, kg/m³ (ruling B224 Q6: the middle of 2 300–2 500, named), and fresh water's.
pub const SEDIMENT_DENSITY_KGM3: f64 = 2_400.0;
pub const FRESH_WATER_DENSITY_KGM3: f64 = 1_000.0;

/// The iterations a tree may take before the bench stops it and counts it unsettled — a numerical bound read as a finding
/// (an unsettled tree is reported), never a law.
const DEPOSIT_ITERATIONS_BOUND: u32 = 64;

/// One node's state as the deposit's sweep holds it (the game's sweep cell with its area).
#[derive(Clone, Copy)]
struct DepositCell {
    z: i32,
    z_flood: i32,
    pit: u32,
    ocean: bool,
    receiver: u32,
    chord: u32,
    discharge: u64,
    erodibility_q8: u32,
    active: u32,
    removed: u32,
    pending: i32,
    cut: u32,
    area: u64,
    /// The node's height over its whole sixteenths, carried from sweep to sweep: a deposit under a sixteenth a sweep is
    /// otherwise rounded away every sweep (measured on the wet moon, 2026-11-11: nothing laid net over 1 600 sweeps).
    frac: f32,
}

impl DepositCell {
    /// The game's base level ([`vd_terrain::solve`]'s `base_level`): a lake at its flood level, the connected ocean at the
    /// sea's level, every other node at its ground — never under the ground.
    fn base(&self, sea_z: i32) -> i32 {
        let level = if self.pit > 0 {
            self.z_flood
        } else if self.ocean {
            sea_z
        } else {
            vd_terrain::solve::DRY
        };
        self.z.max(level)
    }

    fn dry(&self) -> bool {
        !self.ocean & (self.pit == 0)
    }
}

/// The deposit's readings over the solve.
#[derive(Clone, Copy, Default)]
struct DepositReadings {
    sweeps: u64,
    trees: u64,
    iterations: u64,
    max_iterations: u32,
    unsettled: u64,
    cycled: u64,
    /// Volumes, sixteenths·m²: cut from dry nodes, laid on dry nodes, handed to the walk at the dry chains' exits.
    cut: i128,
    laid: i128,
    exits: i128,
    /// The walk's lake fills (sixteenths, summed over nodes) whose load the named density lightened.
    lake_fill: i64,
    /// The rock to the sea the mouths' trace found down the trees, and the walk's own total (sixteenths·m²).
    traced: u128,
    to_sea: u128,
}

/// One core's share of the deposit's sweep.
struct DepositGroup {
    cells: Vec<DepositCell>,
    report: SweepReport,
    readings: DepositReadings,
    carries: Vec<(u32, i128)>,
}

/// The joint law's words for the deposit's sweep.
struct DepositStep {
    dt_yr: f64,
    k_lp: f64,
    basement: f64,
    n_exp: Gf,
    tolerance: Gf,
    v_m_yr: f64,
    /// The laid rock's load over the basement's, on land (`ρs/ρc`).
    air_load: f64,
}

/// One core's trees swept with the deposit ([`ACCOMMODATION_DEPOSIT`]).
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "one sweep: the cells, the iterations, the exits, in their order, on the bench's own carries"
)]
fn deposit_group(
    st: &MacroSolve,
    list: &[u32],
    skip: usize,
    local: &[u32],
    active: Option<&[u32]>,
    law: &DepositStep,
    carry: &[i128],
    frac: &[f32],
) -> DepositGroup {
    use vd_terrain::macro_lattice::NO_NODE;
    use vd_terrain::solve::ACTIVE_FULL;
    let orig: Vec<DepositCell> = list
        .iter()
        .map(|&v| {
            let i = v as usize;
            let r = st.receiver[i];
            DepositCell {
                z: st.z[i],
                z_flood: st.z_flood[i],
                pit: st.pit[i],
                ocean: st.ocean[i],
                receiver: if r == NO_NODE {
                    NO_NODE
                } else {
                    local[r as usize]
                },
                chord: st.chord[i],
                discharge: st.discharge[i],
                erodibility_q8: st.erodibility_q8[i],
                active: active.map_or(ACTIVE_FULL, |a| a[i]),
                removed: st.removed[i],
                pending: st.pending[i],
                cut: st.cut_now[i],
                area: st.area[i].max(1),
                frac: frac[i],
            }
        })
        .collect();
    let len = orig.len();
    // Each node's drainage area (its own included) and its tree, over the group's receivers, outlets first for the tree and
    // leaves first for the area.
    let mut up_area: Vec<f64> = orig.iter().map(|c| c.area as f64).collect();
    for k in (skip..len).rev() {
        let r = orig[k].receiver;
        if (r != NO_NODE) && (r as usize >= skip) {
            up_area[r as usize] += up_area[k];
        }
    }
    let mut tree = vec![u32::MAX; len];
    let mut trees = 0u32;
    for k in skip..len {
        let r = orig[k].receiver;
        tree[k] = if (r != NO_NODE) && (r as usize >= skip) {
            tree[r as usize]
        } else {
            trees += 1;
            trees - 1
        };
    }
    let mut settled = vec![false; trees as usize];
    let mut iterations = vec![0u32; trees as usize];
    let mut cells = orig.clone();
    let mut w_in = vec![0i128; len];
    // The rock two iterations back: an integer fixed point may cycle between two states (each rounds the other's rock),
    // which is read as settled and counted.
    let mut w_back = vec![-1i128; len];
    let mut report = SweepReport::default();
    let mut readings = DepositReadings::default();
    let steps = f64::from(Z_STEPS_PER_M);
    loop {
        let mut changed = vec![false; trees as usize];
        let mut any = false;
        for (t, s) in settled.iter().enumerate() {
            if !s {
                iterations[t] += 1;
                any = true;
            }
        }
        if !any {
            break;
        }
        for k in skip..len {
            let t = tree[k] as usize;
            if settled[t] {
                continue;
            }
            cells[k] = orig[k];
            let r = cells[k].receiver;
            if r == NO_NODE {
                continue;
            }
            let base = cells[r as usize].base(st.sea_z);
            let cell = &mut cells[k];
            // The game's lake rule (B46 item 2).
            if cell.pit > 0 {
                let level = base.max(cell.z);
                cell.z_flood = level;
                cell.pit = (i64::from(level) - i64::from(cell.z)) as u32;
                if cell.pit > 0 {
                    continue;
                }
            }
            if cell.active == 0 {
                continue;
            }
            let share = f64::from(cell.active) / f64::from(ACTIVE_FULL);
            let q = cell.discharge as f64 / 1_000.0;
            let rock = f64::from(cell.erodibility_q8) / law.basement;
            let c = law.dt_yr * share * law.k_lp * rock * q;
            let length = Gf::from_i64(i64::from(cell.chord.max(1)));
            let (x0, cp) = if cell.ocean {
                // The connected ocean's nodes cut as the game's, and lay nothing (the sea's own law is law 4's).
                (f64::from(cell.z - base) / steps, c)
            } else {
                let v = law.v_m_yr * share;
                let a = cell.area as f64;
                let denom = q + v * a;
                let w_m3 = w_in[k] as f64 / steps;
                (
                    f64::from(cell.z - base) / steps + v * w_m3 / denom,
                    c * (q + v * up_area[k]) / denom,
                )
            };
            if cell.ocean && (x0 <= 0.0) {
                continue;
            }
            let x = if (x0 <= 0.0) | (cp <= 0.0) {
                x0
            } else {
                vd_terrain::solve::joint_root(
                    Gf::from_f64(x0),
                    Gf::from_f64(cp),
                    length,
                    law.n_exp,
                    law.tolerance,
                )
                .to_f64()
            };
            let exact = f64::from(base) + x * steps + f64::from(cell.frac);
            let z_new = exact.floor() as i32;
            cell.frac = (exact - f64::from(z_new)) as f32;
            let cut = cell.z - z_new;
            if cut > 0 {
                cell.z -= cut;
                cell.removed = cell.removed.saturating_add(cut as u32);
                cell.pending = cell.pending.saturating_add(cut);
                // The walk's source: the ocean's cut as the game's; a dry node hands its rock on through `W`.
                cell.cut = if cell.ocean { cut as u32 } else { 0 };
            } else if cut < 0 {
                cell.z -= cut;
                cell.pending += (f64::from(cut) * law.air_load).round() as i32;
                cell.cut = 0;
            } else {
                cell.cut = 0;
            }
        }
        // The rock's way down the dry chains, leaves first: each dry node passes on what reached it and what it cut, less
        // what it laid; at a chain's end (a lake, the sea, a read-only root) the rest is the walk's.
        let mut next = vec![0i128; len];
        for k in (skip..len).rev() {
            if settled[tree[k] as usize] || !cells[k].dry() {
                continue;
            }
            let out = next[k] + i128::from(orig[k].z - cells[k].z) * i128::from(orig[k].area);
            let r = cells[k].receiver;
            if (r != NO_NODE) && (r as usize >= skip) && cells[r as usize].dry() {
                next[r as usize] += out;
            }
        }
        // A tree settles when the rock reaching each of its nodes is the rock its heights were solved with (Yuan et al.'s
        // fixed point, exact in the integers); a tree no rock moves through settles at its first iteration.
        let mut cycling = vec![true; trees as usize];
        for k in skip..len {
            let t = tree[k] as usize;
            if settled[t] {
                continue;
            }
            if next[k] != w_back[k] {
                cycling[t] = false;
            }
            if next[k] != w_in[k] {
                changed[t] = true;
            }
            w_back[k] = w_in[k];
            w_in[k] = next[k];
        }
        for t in 0..trees as usize {
            if settled[t] {
                continue;
            }
            if !changed[t] || cycling[t] || (iterations[t] >= DEPOSIT_ITERATIONS_BOUND) {
                settled[t] = true;
                readings.cycled += u64::from(changed[t] && cycling[t]);
                readings.unsettled += u64::from(changed[t] && !cycling[t]);
            }
        }
    }
    // The exits: each dry chain's end hands its rock to the walk as whole sixteenths over its area, the rest carried to the
    // node's next sweep. Recomputed once on the settled cells.
    let mut flux = vec![0i128; len];
    let mut carries = Vec::new();
    for k in (skip..len).rev() {
        let (o, c) = (orig[k], cells[k]);
        let dz = i128::from(o.z - c.z) * i128::from(o.area);
        report.skipped_lake += usize::from(c.pit > 0);
        if o.z > c.z {
            report.lowered += 1;
            report.max_cut = report.max_cut.max(o.z - c.z);
            report.total_cut += (o.z - c.z) as u64;
        }
        if c.dry() {
            if dz > 0 {
                readings.cut += dz;
            } else {
                readings.laid -= dz;
            }
        }
        if !c.dry() {
            continue;
        }
        let out = flux[k] + dz;
        let r = c.receiver;
        if (r != NO_NODE) && (r as usize >= skip) && cells[r as usize].dry() {
            flux[r as usize] += out;
            continue;
        }
        let total = out.max(0) + carry[list[k] as usize];
        let area = i128::from(o.area);
        let whole = total / area;
        cells[k].cut = u32::try_from(whole).unwrap_or(u32::MAX);
        readings.exits += total;
        carries.push((list[k], total - whole * area));
    }
    readings.trees = u64::from(trees);
    readings.iterations = iterations.iter().map(|&i| u64::from(i)).sum();
    readings.max_iterations = iterations.iter().copied().max().unwrap_or(0);
    DepositGroup {
        cells,
        report,
        readings,
        carries,
    }
}

/// [`MacroSolve::sweep_grouped`] with the rivers' deposit ([`ACCOMMODATION_DEPOSIT`]): the same capture, the same deal and
/// gather, the deposit's sweep in place of the joint law's, the game's own walk on the net rock, and the lakes' fills
/// loading the plate at the named sediment density less fresh water's.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    reason = "the game's sweep's own steps in their order, with the bench's own books"
)]
fn sweep_depositing(
    state: &mut MacroSolve,
    dt_yr: Gf,
    active: Option<&[u32]>,
    basins: Option<&vd_terrain::solve::Basins>,
    groups: &vd_terrain::solve::BasinGroups,
    carry: &mut [i128],
    frac: &mut [f32],
    readings: &mut DepositReadings,
    mouths: Option<&mut std::collections::BTreeMap<u32, u128>>,
) -> SweepReport {
    use vd_terrain::land::CONTINENTAL_CRUST_DENSITY_KGM3;
    use vd_terrain::macro_lattice::NO_NODE;
    let mut report = SweepReport::default();
    let law = DepositStep {
        dt_yr: dt_yr.to_f64(),
        k_lp: vd_terrain::solve::JOINT_K_LP,
        basement: f64::from(vd_terrain::strata::Province::CrystallineBasement.erodibility_q8()),
        n_exp: Gf::from_f64(vd_terrain::solve::JOINT_N),
        tolerance: Gf::from_f64(vd_terrain::solve::JOINT_TOLERANCE_M),
        v_m_yr: DEPOSIT_V_M_YR,
        air_load: SEDIMENT_DENSITY_KGM3 / CONTINENTAL_CRUST_DENSITY_KGM3,
    };
    state.cut_now.iter_mut().for_each(|c| *c = 0);
    if let Some(b) = basins {
        report.drained = state.drain_to_saddles(b);
    }
    let threads = state.cores.threads();
    let st: &MacroSolve = state;
    let carry_in: &[i128] = carry;
    let frac_in: &[f32] = frac;
    let swept = vd_terrain::par::per_range(groups.lists.len(), threads, |r| {
        r.map(|g| {
            deposit_group(
                st,
                &groups.lists[g],
                groups.skip[g],
                &groups.local,
                active,
                &law,
                carry_in,
                frac_in,
            )
        })
        .collect::<Vec<_>>()
    });
    let swept: Vec<DepositGroup> = swept.into_iter().flatten().collect();
    readings.sweeps += 1;
    for part in &swept {
        report.lowered += part.report.lowered;
        report.skipped_lake += part.report.skipped_lake;
        report.max_cut = report.max_cut.max(part.report.max_cut);
        report.total_cut += part.report.total_cut;
        let r = &part.readings;
        readings.trees += r.trees;
        readings.iterations += r.iterations;
        readings.max_iterations = readings.max_iterations.max(r.max_iterations);
        readings.unsettled += r.unsettled;
        readings.cycled += r.cycled;
        readings.cut += r.cut;
        readings.laid += r.laid;
        readings.exits += r.exits;
        for &(node, rest) in &part.carries {
            carry[node as usize] = rest;
        }
    }
    let n = state.node_count();
    let cell = |i: usize| -> Option<&DepositCell> {
        let g = groups.group[i];
        if g == NO_NODE {
            return None;
        }
        Some(&swept[g as usize].cells[groups.local[i] as usize])
    };
    let z: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.z[i], |c| c.z))
        .collect();
    let z_flood: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.z_flood[i], |c| c.z_flood))
        .collect();
    let pit: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.pit[i], |c| c.pit))
        .collect();
    let removed: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.removed[i], |c| c.removed))
        .collect();
    let pending: Vec<i32> = (0..n)
        .map(|i| cell(i).map_or(state.pending[i], |c| c.pending))
        .collect();
    let cut_now: Vec<u32> = (0..n)
        .map(|i| cell(i).map_or(state.cut_now[i], |c| c.cut))
        .collect();
    for (i, f) in frac.iter_mut().enumerate() {
        if let Some(c) = cell(i) {
            *f = c.frac;
        }
    }
    drop(swept);
    state.z = z;
    state.z_flood = z_flood;
    state.pit = pit;
    state.removed = removed;
    state.pending = pending;
    state.cut_now = cut_now;
    let laid = std::mem::take(&mut state.laid);
    state.laid = laid
        .iter()
        .zip(&state.cut_now)
        .map(|(&l, &c)| l.saturating_sub(c))
        .collect();
    let before = state.z.clone();
    let deposit = match basins {
        Some(b) => state.deposit_basins_grouped(b, groups),
        None => {
            let (filled, total_fill) = state.deposit();
            vd_terrain::solve::DepositReport {
                filled,
                total_fill,
                ..vd_terrain::solve::DepositReport::default()
            }
        }
    };
    // The lakes' fills: laid under fresh water, they load the plate at the sediment's density less the water's (B224 Q6);
    // the walk took a whole step of basement's load off each, so the difference is handed back.
    let lake_load =
        (SEDIMENT_DENSITY_KGM3 - FRESH_WATER_DENSITY_KGM3) / CONTINENTAL_CRUST_DENSITY_KGM3;
    for (i, (&now, &was)) in state.z.iter().zip(&before).enumerate() {
        let dz = now - was;
        if dz > 0 {
            state.pending[i] += dz - (f64::from(dz) * lake_load).round() as i32;
            readings.lake_fill += i64::from(dz);
        }
    }
    let laid = std::mem::take(&mut state.laid);
    state.laid = laid
        .iter()
        .zip(state.z.iter().zip(&before))
        .map(|(&l, (&now, &was))| l.saturating_add(now.saturating_sub(was).max(0) as u32))
        .collect();
    if let Some(book) = mouths {
        book_mouths(state, &before, deposit.to_sea, book, readings);
    }
    report.filled = deposit.filled;
    report.total_fill = deposit.total_fill;
    report.rock_to_sea = deposit.to_sea;
    report.rock_over_spill = deposit.over_spill;
    report.rock_dropped = deposit.dropped;
    report.rock_stuck = deposit.stuck;
    report.rock_remainder = deposit.remainder;
    report.rock_refused = deposit.refused;
    report
}

/// ★ THE MOUTHS' BOOK (law 4's source, ruling B224): the rock each river hands the sea this sweep. The game's walk sums it
/// into `to_sea`; the bench traces it again down the trees, leaves first — each node's rock from its donors and its own share
/// for the walk, less the lake room the walk filled at it — to the tree's end on the connected ocean. What the trace cannot
/// see (the rest a full closed body passes on over its saddle) is spread over the traced mouths in proportion, so the book
/// holds the walk's total exactly; the traced share is a reading.
fn book_mouths(
    state: &MacroSolve,
    before: &[i32],
    to_sea: u128,
    book: &mut std::collections::BTreeMap<u32, u128>,
    readings: &mut DepositReadings,
) {
    use vd_terrain::macro_lattice::NO_NODE;
    let n = state.node_count();
    let mut flux = vec![0u128; n];
    let mut in_order = vec![false; n];
    let mut found: Vec<(u32, u128)> = Vec::new();
    let step = |i: usize, flux: &mut [u128], found: &mut Vec<(u32, u128)>| {
        let a = u128::from(state.area[i].max(1));
        let raised = u128::from((state.z[i] - before[i]).max(0) as u32) * a;
        let f = (flux[i] + u128::from(state.cut_now[i]) * a).saturating_sub(raised);
        let r = state.receiver[i];
        if r != NO_NODE {
            flux[r as usize] += f;
        } else if state.ocean[i] && (f > 0) {
            found.push((i as u32, f));
        }
    };
    for &v in &state.order {
        in_order[v as usize] = true;
        step(v as usize, &mut flux, &mut found);
    }
    for (i, &ordered) in in_order.iter().enumerate() {
        if !ordered && (state.receiver[i] == NO_NODE) {
            step(i, &mut flux, &mut found);
        }
    }
    let traced: u128 = found.iter().map(|&(_, f)| f).sum();
    readings.traced += traced;
    readings.to_sea += to_sea;
    if traced == 0 {
        return;
    }
    // The walk's total over the traced mouths in proportion, the last unit to the largest.
    let mut given = 0u128;
    let mut largest = (0u32, 0u128);
    for &(m, f) in &found {
        let share = f * (to_sea / traced) + f * (to_sea % traced) / traced;
        *book.entry(m).or_insert(0) += share;
        given += share;
        if f > largest.1 {
            largest = (m, f);
        }
    }
    *book.entry(largest.0).or_insert(0) += to_sea - given;
}

/// ★ LAW 4, THE SHELF (ruling B224 Q4–Q7; `docs/investigation/2026-11-10/shelf_deposit_sources.md` §2.1, §4.3) — A CANDIDATE THE
/// BENCH ADDS, NOT A LAW OF THE GAME: the rock the rivers hand the sea spreads over the sea floor by slope-driven diffusion,
/// `∂z/∂t = ∇·(D∇z) + q_mouth/A` (Kenyon & Turcotte 1985; Jordan & Flemings 1991), WITHOUT WAVES (Q5: `D` the delta front's
/// `D_g` alone). Only the rock laid on the sea floor moves: the bare basement does not diffuse, so a node's outflow runs
/// only while the node holds laid rock — the set of covered blocks found by repeating the solve until it settles. Solved
/// IMPLICITLY once a pass (backward Euler; the front equilibrates within a pass) by conjugate gradients on the coarse level
/// that resolves the law's reach in a pass, `√(D·Δt)`, by eight blocks; each block's change is laid on its own 8 km sea
/// nodes lowest first (a level fill) or taken from its laid rock in proportion. A block filled over the sea's level is new
/// land (a delta's top), which the rivers then cross. Laid under the sea, the rock loads the plate at the named sediment
/// density less sea water's (Q6); the running sea rises over what it displaces (Q7, measured). The rock is kept: what the
/// sixteenths cannot hold is carried to the next pass's largest source.
pub const ACCOMMODATION_SHELF: u32 = 16;

/// ★ RULING B225 Q10 (a), THE SEA FLOOR'S SINK — A CANDIDATE THE BENCH ADDS, NOT A LAW OF THE GAME
/// (`docs/investigation/2026-11-11/sea_floor_sink_sources.md`): the rock law 4 laid on OCEANIC crust goes down with its floor
/// as the plates renew it, at Parsons' steady rate (Parsons 1982; the destruction uniform over ages, Becker et al. 2009;
/// the deep sea's exponential record, Peters & Husson 2017): once a pass `s ← s·exp(−k·φ_oc·Δt)`, `k = 3/t_m` (the mean
/// remaining life of floor chosen by area in the steady triangle of ages, `t_m/3`), `t_m` the plates' own turnover (the
/// belts' law, no new constant), `φ_oc` the node's oceanic share; rock on continental crust is kept. The removed rock goes
/// to the mantle (booked), unloading the plate at the sediment's density less sea water's; the share accreted at the trench
/// is none first (the study's Q2). Needs [`ACCOMMODATION_SHELF`].
pub const ACCOMMODATION_SINK: u32 = 64;

/// The delta front's diffusivity, m²/yr: Kenyon & Turcotte 1985's fits to the Mississippi, Fraser and Rhine deltas, ~10⁴ as
/// quoted by Flemings & Jordan 1990 (ruling B224 Q4: MARKED second-hand until read at first hand).
pub const SHELF_DIFFUSIVITY_M2_YR: f64 = 1.0e4;

/// Numerical bounds, read as findings (each run past them is counted), never laws: the covered set's rounds and the
/// conjugate gradients' steps; the gradients stop at a relative residual of 10⁻¹⁰.
const SHELF_ROUNDS_BOUND: u32 = 64;
const SHELF_CG_BOUND: u32 = 20_000;
const SHELF_CG_TOLERANCE: f64 = 1.0e-10;

/// The shelf's readings over the solve.
#[derive(Clone, Copy, Default)]
struct ShelfReadings {
    passes: u64,
    /// Rock handed to the sea (m³), laid on the 8 km nodes, taken back from them, laid within 200 m of the sea's level.
    supplied: f64,
    laid: f64,
    taken: f64,
    shallow: f64,
    /// 8 km sea nodes the fill raised over the sea's level (new land), summed over passes.
    new_land: u64,
    /// The covered set's rounds and the gradients' steps: summed and at most; runs past their bounds.
    rounds: u64,
    rounds_max: u32,
    cg_steps: u64,
    cg_max: u32,
    unsettled: u64,
    unconverged: u64,
    /// Rock the solve asked of bare blocks (the covered set unsettled at its bound), m³.
    created: f64,
    /// Rock the sea floor's sink took to the mantle, m³.
    sunk: f64,
    sea_first: Option<i32>,
    sea_last: i32,
}

/// Law 4's state over the solve ([`ACCOMMODATION_SHELF`]).
struct Shelf {
    coarse: vd_terrain::macro_lattice::MacroLattice,
    parent: Vec<u32>,
    /// Each coarse block's 8 km nodes (`nodes[start[c]..start[c + 1]]`) and its whole area, m².
    start: Vec<u32>,
    nodes: Vec<u32>,
    full: Vec<f64>,
    /// Each block's four edge neighbours.
    edges: Vec<[u32; 4]>,
    /// The rock law 4 laid on each 8 km node, sixteenths.
    sed: Vec<i32>,
    /// The sink ([`ACCOMMODATION_SINK`]): its rate a year (nought: off), each node's oceanic share, and each node's removal
    /// under a sixteenth carried to the next pass.
    sink_per_yr: f64,
    oceanic: Vec<f32>,
    sink_frac: Vec<f32>,
    /// The rock each river mouth handed the sea this pass (sixteenths·m², the deposit's sweep books it), and the rock
    /// carried to the next pass (sixteenths·m²; negative where a pass laid more than it was given).
    book: std::collections::BTreeMap<u32, u128>,
    carry: f64,
    readings: ShelfReadings,
}

impl Shelf {
    fn of(
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        pass_yr: f64,
        land: &vd_terrain::land::Land,
        t_m_yr: u64,
    ) -> Option<Shelf> {
        let laws = ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed);
        if laws & ACCOMMODATION_SHELF == 0 {
            return None;
        }
        let sink_per_yr = if (laws & ACCOMMODATION_SINK != 0) & (t_m_yr > 0) {
            3.0 / t_m_yr as f64
        } else {
            0.0
        };
        let oceanic: Vec<f32> = land
            .crust
            .iter()
            .map(|&c| f32::from(255 - c) / 255.0)
            .collect();
        let reach_m = (SHELF_DIFFUSIVITY_M2_YR * pass_yr).sqrt();
        let mut k = 0u32;
        let mut level = 0u32;
        while let Some(c) = lattice.coarser(level) {
            if c.node_m() <= reach_m / 8.0 {
                k = level;
            }
            level += 1;
        }
        let coarse = lattice.coarser(k)?;
        let n = lattice.node_count();
        let m = coarse.node_count();
        let parent: Vec<u32> = (0..n as u32)
            .map(|node| {
                let (face, i, j) = lattice.split(node);
                coarse.index(face, i >> k, j >> k)
            })
            .collect();
        let mut count = vec![0u32; m + 1];
        let mut full = vec![0.0; m];
        for (node, &c) in parent.iter().enumerate() {
            count[c as usize + 1] += 1;
            full[c as usize] += lattice.area_m2(node as u32) as f64;
        }
        for c in 0..m {
            count[c + 1] += count[c];
        }
        let start = count.clone();
        let mut nodes = vec![0u32; n];
        for (node, &c) in parent.iter().enumerate() {
            nodes[count[c as usize] as usize] = node as u32;
            count[c as usize] += 1;
        }
        // The stencil's edge slots: (0, −1), (−1, 0), (1, 0), (0, 1).
        let edges: Vec<[u32; 4]> = (0..m as u32)
            .map(|c| {
                let nb = coarse.neighbours(c);
                [nb[1], nb[3], nb[4], nb[6]]
            })
            .collect();
        eprintln!(
            "  the shelf: D {:.0} m²/yr, the law's reach in a mean pass {:.0} km, solved on the coarse level of {:.1} km",
            SHELF_DIFFUSIVITY_M2_YR,
            reach_m / 1_000.0,
            coarse.node_m() / 1_000.0
        );
        Some(Shelf {
            coarse,
            parent,
            start,
            nodes,
            full,
            edges,
            sed: vec![0; n],
            sink_per_yr,
            oceanic,
            sink_frac: vec![0.0; n],
            book: std::collections::BTreeMap::new(),
            carry: 0.0,
            readings: ShelfReadings::default(),
        })
    }

    /// The pass's shelf: the book spread by the law and laid on the 8 km nodes.
    #[allow(
        clippy::too_many_lines,
        reason = "one law's pass: the blocks, the rounds, the laying, the readings"
    )]
    fn pass(&mut self, state: &mut MacroSolve, dt_yr: f64, threads: usize) {
        use vd_terrain::land::{CONTINENTAL_CRUST_DENSITY_KGM3, WATER_DENSITY_KGM3};
        use vd_terrain::macro_lattice::NO_NODE;
        let steps = f64::from(Z_STEPS_PER_M);
        let sea = f64::from(state.sea_z) / steps;
        let r = &mut self.readings;
        r.passes += 1;
        r.sea_first.get_or_insert(state.sea_z);
        r.sea_last = state.sea_z;
        let m = self.coarse.node_count();
        // 1. The blocks over the connected ocean: their sea area, mean floor (m over the sea's level) and laid rock (m³).
        let mut area = vec![0.0f64; m];
        let mut z0 = vec![0.0f64; m];
        let mut laid = vec![0.0f64; m];
        for (i, &c) in self.parent.iter().enumerate() {
            if state.ocean[i] {
                let a = state.area[i].max(1) as f64;
                area[c as usize] += a;
                z0[c as usize] += (f64::from(state.z[i]) / steps - sea) * a;
                laid[c as usize] += f64::from(self.sed[i]) / steps * a;
            }
        }
        for c in 0..m {
            if area[c] > 0.0 {
                z0[c] /= area[c];
            }
        }
        // 2. The sources: each mouth's book at its block (a mouth the coast left keeps its rock for a later pass), the
        // carried rock with the largest.
        let mut source = vec![0.0f64; m];
        let mut kept = std::collections::BTreeMap::new();
        for (&mouth, &v) in &self.book {
            if state.ocean[mouth as usize] {
                source[self.parent[mouth as usize] as usize] += v as f64 / steps;
            } else {
                kept.insert(mouth, v);
            }
        }
        self.book = kept;
        let supplied: f64 = source.iter().sum();
        r.supplied += supplied;
        if let Some(big) = (0..m).max_by(|&a, &b| source[a].total_cmp(&source[b]).then(b.cmp(&a)))
            && (source[big] + self.carry / steps > 0.0)
        {
            source[big] += self.carry / steps;
            self.carry = 0.0;
        }
        // 3. The implicit step, `a·z + Σ κ(z − z_j) = a·z₀ + s`, over the blocks whose rock moves; the covered set by rounds.
        let kappa = SHELF_DIFFUSIVITY_M2_YR * dt_yr;
        let base: Vec<f64> = (0..m)
            .map(|c| {
                if area[c] > 0.0 {
                    z0[c] - laid[c] / area[c]
                } else {
                    0.0
                }
            })
            .collect();
        let mut moving: Vec<bool> = (0..m)
            .map(|c| (laid[c] > 0.0) | (source[c] > 0.0))
            .collect();
        let mut z: Vec<f64> = (0..m)
            .map(|c| {
                if area[c] > 0.0 {
                    z0[c] + source[c] / area[c]
                } else {
                    0.0
                }
            })
            .collect();
        // A block that once gave more than it held stays still for the pass (its switches are monotone, so the rounds end):
        // measured on the wet moon, 2026-11-11, blocks switched back and forth to the bound every pass.
        let mut stilled = vec![false; m];
        let mut rounds = 0u32;
        loop {
            rounds += 1;
            // The edges whose upslope block holds laid rock, each once, weighted by the wet share of its narrower side.
            let mut adj: Vec<Vec<(u32, f64)>> = vec![Vec::new(); m];
            for c in 0..m {
                if area[c] <= 0.0 {
                    continue;
                }
                for &d in &self.edges[c] {
                    if (d == NO_NODE) || (d as usize <= c) || (area[d as usize] <= 0.0) {
                        continue;
                    }
                    let d = d as usize;
                    let up = if z[c] >= z[d] { c } else { d };
                    if !moving[up] {
                        continue;
                    }
                    let w = kappa * (area[c] / self.full[c]).min(area[d] / self.full[d]);
                    adj[c].push((d as u32, w));
                    adj[d].push((c as u32, w));
                }
            }
            let domain: Vec<u32> = (0..m as u32)
                .filter(|&c| !adj[c as usize].is_empty())
                .collect();
            for c in 0..m {
                if (area[c] > 0.0) & adj[c].is_empty() {
                    z[c] = z0[c] + source[c] / area[c];
                }
            }
            let (cg, converged) = shelf_cg(&domain, &adj, &area, &z0, &source, &mut z, threads);
            r.cg_steps += u64::from(cg);
            r.cg_max = r.cg_max.max(cg);
            r.unconverged += u64::from(!converged);
            // A block that gave more than it held stops giving; a block that received starts to give.
            let mut changed = false;
            for c in 0..m {
                if area[c] <= 0.0 {
                    continue;
                }
                let held = (z[c] - base[c]) * area[c];
                let tol = 1.0e-3 * area[c];
                if moving[c] & (held < -tol) {
                    moving[c] = false;
                    stilled[c] = true;
                    changed = true;
                } else if !moving[c] & !stilled[c] & (held > tol) {
                    moving[c] = true;
                    changed = true;
                }
            }
            if !changed || (rounds >= SHELF_ROUNDS_BOUND) {
                r.unsettled += u64::from(changed);
                break;
            }
        }
        r.rounds += u64::from(rounds);
        r.rounds_max = r.rounds_max.max(rounds);
        // A block left under its basement (an edge whose direction turned in the last round) is raised to it, and the rock
        // that takes is owed by the next pass's largest source (the carry), counted.
        for c in 0..m {
            if (area[c] > 0.0) & (z[c] < base[c]) {
                let owed = (base[c] - z[c]) * area[c];
                r.created += owed;
                self.carry -= owed * steps;
                z[c] = base[c];
            }
        }
        // 4. Each block's change on its 8 km sea nodes.
        let load = (SEDIMENT_DENSITY_KGM3 - WATER_DENSITY_KGM3) / CONTINENTAL_CRUST_DENSITY_KGM3;
        let shallow = state.sea_z - 200 * Z_STEPS_PER_M;
        for c in 0..m {
            if area[c] <= 0.0 {
                continue;
            }
            let change = (z[c] - z0[c]) * area[c] * steps; // sixteenths·m²
            let block: Vec<usize> = self.nodes[self.start[c] as usize..self.start[c + 1] as usize]
                .iter()
                .map(|&v| v as usize)
                .filter(|&i| state.ocean[i])
                .collect();
            let mut done = 0.0;
            if change > 0.0 {
                // The level the change fills the block's floor to, lowest first.
                let mut floors: Vec<(i32, f64)> = block
                    .iter()
                    .map(|&i| (state.z[i], state.area[i].max(1) as f64))
                    .collect();
                floors.sort_by_key(|f| f.0);
                let (mut under, mut level, mut below) = (0.0, f64::from(floors[0].0), 0.0);
                for (k, &(_, a)) in floors.iter().enumerate() {
                    let next = floors.get(k + 1).map_or(f64::INFINITY, |n| f64::from(n.0));
                    under += a;
                    let room = (next - level) * under;
                    if below + room >= change {
                        level += (change - below) / under;
                        break;
                    }
                    below += room;
                    level = next;
                }
                for &i in &block {
                    let rise = (level - f64::from(state.z[i])).floor();
                    if rise >= 1.0 {
                        let dz = rise as i32;
                        let a = state.area[i].max(1) as f64;
                        state.z[i] += dz;
                        self.sed[i] += dz;
                        state.pending[i] -= (f64::from(dz) * load).round() as i32;
                        done += f64::from(dz) * a;
                        r.laid += f64::from(dz) / steps * a;
                        if state.z[i] >= shallow {
                            r.shallow += f64::from(dz) / steps * a;
                        }
                        r.new_land += u64::from(state.z[i] > state.sea_z);
                    }
                }
            } else if change < 0.0 {
                let held: f64 = block
                    .iter()
                    .map(|&i| f64::from(self.sed[i]) * state.area[i].max(1) as f64)
                    .sum();
                if held > 0.0 {
                    let share = (-change / held).min(1.0);
                    for &i in &block {
                        let take = (f64::from(self.sed[i]) * share).floor() as i32;
                        if take > 0 {
                            let a = state.area[i].max(1) as f64;
                            state.z[i] -= take;
                            self.sed[i] -= take;
                            state.pending[i] += (f64::from(take) * load).round() as i32;
                            done -= f64::from(take) * a;
                            r.taken += f64::from(take) / steps * a;
                        }
                    }
                }
            }
            self.carry += change - done;
        }
        // 5. ★ THE SEA FLOOR'S SINK: the laid rock on oceanic crust goes down with its floor.
        if self.sink_per_yr > 0.0 {
            for i in 0..self.sed.len() {
                let (held, share) = (self.sed[i], self.oceanic[i]);
                if (held <= 0) | (share <= 0.0) {
                    continue;
                }
                let gone = 1.0 - (-self.sink_per_yr * f64::from(share) * dt_yr).exp();
                let exact = f64::from(held) * gone + f64::from(self.sink_frac[i]);
                let take = (exact.floor() as i32).min(held);
                self.sink_frac[i] = (exact - f64::from(take)) as f32;
                if take > 0 {
                    state.z[i] -= take;
                    self.sed[i] -= take;
                    state.pending[i] += (f64::from(take) * load).round() as i32;
                    r.sunk += f64::from(take) / steps * state.area[i].max(1) as f64;
                }
            }
        }
    }

    /// The laid rock standing at the solve's end on oceanic and on continental crust (by each node's share), m³.
    fn stock_by_crust(&self, area: &[u64]) -> (f64, f64) {
        let steps = f64::from(Z_STEPS_PER_M);
        let (mut oc, mut co) = (0.0, 0.0);
        for (i, (&h, &share)) in self.sed.iter().zip(&self.oceanic).enumerate() {
            let v = f64::from(h.max(0)) / steps * area[i].max(1) as f64;
            oc += v * f64::from(share);
            co += v * (1.0 - f64::from(share));
        }
        (oc, co)
    }
}

/// The conjugate gradients for the shelf's implicit step on `domain` (Jacobi-preconditioned; the matrix `a + Σκ` on the
/// diagonal and `−κ` off it, symmetric and positive definite), from `z` as it stands. Returns the steps and whether the
/// residual fell under the tolerance.
fn shelf_cg(
    domain: &[u32],
    adj: &[Vec<(u32, f64)>],
    area: &[f64],
    z0: &[f64],
    source: &[f64],
    z: &mut [f64],
    threads: usize,
) -> (u32, bool) {
    if domain.is_empty() {
        return (0, true);
    }
    let n = domain.len();
    let mut local = vec![u32::MAX; z.len()];
    for (k, &c) in domain.iter().enumerate() {
        local[c as usize] = k as u32;
    }
    let diag: Vec<f64> = domain
        .iter()
        .map(|&c| area[c as usize] + adj[c as usize].iter().map(|&(_, w)| w).sum::<f64>())
        .collect();
    // The neighbours outside the domain hold their own values: on the right-hand side.
    let rhs: Vec<f64> = domain
        .iter()
        .map(|&c| {
            let c = c as usize;
            area[c] * z0[c]
                + source[c]
                + adj[c]
                    .iter()
                    .filter(|&&(d, _)| local[d as usize] == u32::MAX)
                    .map(|&(d, w)| w * z[d as usize])
                    .sum::<f64>()
        })
        .collect();
    let apply = |x: &[f64]| -> Vec<f64> {
        let parts = vd_terrain::par::per_range(n, threads, |r| {
            r.map(|k| {
                let c = domain[k] as usize;
                let mut y = diag[k] * x[k];
                for &(d, w) in &adj[c] {
                    let l = local[d as usize];
                    if l != u32::MAX {
                        y -= w * x[l as usize];
                    }
                }
                y
            })
            .collect::<Vec<f64>>()
        });
        parts.into_iter().flatten().collect()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
    let mut x: Vec<f64> = domain.iter().map(|&c| z[c as usize]).collect();
    let ax = apply(&x);
    let mut res: Vec<f64> = rhs.iter().zip(&ax).map(|(b, a)| b - a).collect();
    let mut pre: Vec<f64> = res.iter().zip(&diag).map(|(r, d)| r / d).collect();
    let mut dir = pre.clone();
    let mut rz = dot(&res, &pre);
    let norm_b = dot(&rhs, &rhs).sqrt().max(1.0);
    let mut steps = 0u32;
    let mut converged = dot(&res, &res).sqrt() <= SHELF_CG_TOLERANCE * norm_b;
    while !converged && (steps < SHELF_CG_BOUND) {
        steps += 1;
        let q = apply(&dir);
        let alpha = rz / dot(&dir, &q);
        for k in 0..n {
            x[k] += alpha * dir[k];
            res[k] -= alpha * q[k];
        }
        converged = dot(&res, &res).sqrt() <= SHELF_CG_TOLERANCE * norm_b;
        for k in 0..n {
            pre[k] = res[k] / diag[k];
        }
        let rz_next = dot(&res, &pre);
        let beta = rz_next / rz;
        rz = rz_next;
        for k in 0..n {
            dir[k] = pre[k] + beta * dir[k];
        }
    }
    for (k, &c) in domain.iter().enumerate() {
        z[c as usize] = x[k];
    }
    (steps, converged)
}

impl ShelfReadings {
    fn print(&self, sea_now: i32, carry: f64) {
        let km3 = |v: f64| v / 1.0e9;
        let steps = f64::from(Z_STEPS_PER_M);
        eprintln!(
            "  the shelf (D {:.0} m²/yr, no waves): {} passes; handed to the sea {:.3e} km³, laid {:.3e} km³ and taken back \
             {:.3e} km³ (net {:.3e}; {:.1} % of the laid within 200 m of the sea's level), carried at the end {:.3e} km³, made \
             at bare blocks and owed back {:.3e} km³; {} node-passes of new land; the covered set's rounds {:.1} a pass, {} at most, {} \
             unsettled; the gradients' steps {:.0} a round, {} at most, {} unconverged; the sea's level {:.0} m at the first \
             pass, {:.0} m at the last, {:.0} m at the end",
            SHELF_DIFFUSIVITY_M2_YR,
            self.passes,
            km3(self.supplied),
            km3(self.laid),
            km3(self.taken),
            km3(self.laid - self.taken),
            100.0 * self.shallow / self.laid.max(1.0),
            km3(carry / steps),
            km3(self.created),
            self.new_land,
            self.rounds as f64 / self.passes.max(1) as f64,
            self.rounds_max,
            self.unsettled,
            self.cg_steps as f64 / self.rounds.max(1) as f64,
            self.cg_max,
            self.unconverged,
            f64::from(self.sea_first.unwrap_or(0)) / steps,
            f64::from(self.sea_last) / steps,
            f64::from(sea_now) / steps
        );
    }
}

impl DepositReadings {
    fn print(&self) {
        let km3 = |v: i128| v as f64 / f64::from(Z_STEPS_PER_M) / 1.0e9;
        eprintln!(
            "  the rivers' deposit (V {:.4} m/yr): {} sweeps over {:.0} trees a sweep; iterations a tree {:.2} on average, {} at \
             most, {} trees unsettled at the bound, {} settled in a two-state cycle; dry ground cut {:.3e} km³, laid {:.3e} km³ ({:.1} % of the cut), handed to \
             the walk {:.3e} km³; the lakes' fills lightened over {} node-steps; the mouths' trace found {:.1} % of the rock to \
             the sea",
            DEPOSIT_V_M_YR,
            self.sweeps,
            self.trees as f64 / self.sweeps.max(1) as f64,
            self.iterations as f64 / self.trees.max(1) as f64,
            self.max_iterations,
            self.unsettled,
            self.cycled,
            km3(self.cut),
            km3(self.laid),
            100.0 * self.laid as f64 / self.cut.max(1) as f64,
            km3(self.exits),
            self.lake_fill,
            100.0 * self.traced as f64 / self.to_sea.max(1) as f64
        );
    }
}

fn rained(mut c: vd_terrain::climate::Climate) -> vd_terrain::climate::Climate {
    use vd_terrain::climate::{BELT_RISING_SHARE, BELT_SINKING_SHARE, aridity_q8, runoff_mm_yr};
    if !RAIN_RENORMALISED.load(std::sync::atomic::Ordering::Relaxed) {
        return c;
    }
    let mean = BELT_SINKING_SHARE + (BELT_RISING_SHARE - BELT_SINKING_SHARE) * 8.0 / 15.0;
    for i in 0..c.rain_mm_yr.len() {
        let rain = (f64::from(c.rain_mm_yr[i]) / mean).round() as u32;
        c.rain_mm_yr[i] = rain;
        let pet = Gf::from_i64(i64::from(c.pet_mm_yr[i]));
        c.runoff_mm_yr[i] = runoff_mm_yr(Gf::from_i64(i64::from(rain)), pet)
            .to_f64()
            .round()
            .max(0.0) as u32;
        let t_k = Gf::from_f64(f64::from(c.temperature_dk[i]) / 10.0);
        c.aridity_q8[i] = aridity_q8(t_k, rain);
    }
    c
}

/// The seasons' chain on `threads`, warm from this solve's `state`.
fn seasons_on(
    body: &BodyDefinition,
    lattice: &vd_terrain::macro_lattice::MacroLattice,
    words: &vd_terrain::solve::SolveWords,
    z: &[i32],
    sea: Option<vd_terrain::climate::SeaView<'_>>,
    threads: usize,
    state: &mut vd_terrain::seasons::chain::SeasonState,
) -> vd_terrain::climate::Climate {
    let clock = std::time::Instant::now();
    let c =
        vd_terrain::seasons::chain::seasonal_climate(body, lattice, words, z, sea, threads, state);
    if std::env::var_os("VD_BENCH_TIMES").is_some() {
        // The land's rain (the nodes off the connected ocean): its median and its share under 250 mm.
        let mut land: Vec<u32> = (0..c.rain_mm_yr.len())
            .filter(|&i| !sea.is_some_and(|s| s.ocean[i]))
            .map(|i| c.rain_mm_yr[i])
            .collect();
        land.sort_unstable();
        let median = land.get(land.len() / 2).copied().unwrap_or(0);
        let dry = land.iter().filter(|&&r| r < 250).count() as f64 / land.len().max(1) as f64;
        eprintln!(
            "SEASONS: a call in {:.1} s (the balance {} years, the mountains' worst rounds {}, the largest loop solved {}, left {}; the drag's rounds {} met {}; the spin-up {:?}); the land's rain median {median} mm, under 250 mm {:.1} %",
            clock.elapsed().as_secs_f64(),
            state.last_years,
            state.last_rounds,
            state.last_loop,
            state.last_left,
            state.last_drag,
            state.last_drag_met,
            state.last_spin,
            100.0 * dry
        );
    }
    c
}

/// ★ THE COPY'S ONE CLIMATE (the game's `vd_terrain::solve` climate source, ruling B101): with [`Laws::seasons`] in, a
/// body with air that is not locked to its star reads the seasons' chain, warm from call to call within this solve
/// (never shared between two solves); elsewhere — and with the law out, generator 26's climate — the temperature law of
/// `vd_terrain::climate`, then [`rained`].
struct CopyClimate {
    seasons: Option<vd_terrain::seasons::chain::SeasonState>,
}

impl CopyClimate {
    fn of(
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        words: &vd_terrain::solve::SolveWords,
        laws: &Laws,
        cores: vd_terrain::par::Cores,
    ) -> CopyClimate {
        let air = words.p_surf_pa.is_some_and(|p| p > 0);
        let locked = words.flags & vd_terrain::solve::WORD_FLAG_TIDALLY_LOCKED != 0;
        CopyClimate {
            seasons: (laws.seasons && air && !locked)
                .then(|| vd_terrain::seasons::chain::SeasonState::new(lattice, cores.threads())),
        }
    }

    /// The passes between two climates: [`Laws::rain_every`] for the chain, every pass for the temperature law.
    fn every(&self, laws: &Laws) -> u32 {
        if self.seasons.is_some() {
            laws.rain_every
        } else {
            1
        }
    }

    /// The climate over `z` as it stands.
    fn at(
        &mut self,
        body: &BodyDefinition,
        lattice: &vd_terrain::macro_lattice::MacroLattice,
        words: &vd_terrain::solve::SolveWords,
        z: &[i32],
        sea: Option<vd_terrain::climate::SeaView<'_>>,
        cores: vd_terrain::par::Cores,
    ) -> vd_terrain::climate::Climate {
        match self.seasons.as_mut() {
            Some(state) => seasons_on(body, lattice, words, z, sea, cores.threads(), state),
            None => rained(vd_terrain::climate::climate_on(
                body, lattice, words, z, sea, cores,
            )),
        }
    }
}
use vd_terrain::Gf;
use vd_terrain::artifact::Artifact;
use vd_terrain::belts::{BELT_NONE, BeltReport, Belts};
use vd_terrain::solve::{
    AGE_GATE_MIN_NODES, FullReport, GLACIAL_EPOCH_YR, LAKE_SEA_SOLVES, MacroSolve, Schedule,
    SolveWords, SweepReport, Z_STEPS_PER_M, active_share, belt_land, coast_band, erosion_starts,
    pass_uplift, raise_times, settle_lakes_sea, tan_repose_q16,
};

/// ★ THE CRITICAL TAPER's calibration body, TAIWAN (Davis, Suppe & Dahlen 1983, JGR 88): the wedge's internal friction
/// `μ`, its basal friction `μ_b`, the pore-pressure ratio `λ = λ_b`, and the basal dip `β` (rad).
pub const TAPER_MU: f64 = 1.03;
pub const TAPER_MU_B: f64 = 0.85;
pub const TAPER_LAMBDA: f64 = 0.7;
pub const TAPER_BETA_RAD: f64 = 6.0 * std::f64::consts::PI / 180.0;
/// ★ THE BACK (RETRO) FLANK's slope, rad: Taiwan's measured retro flank, 6° (Roe et al. 2008, p. 823).
pub const RETRO_TAPER_RAD: f64 = 6.0 * std::f64::consts::PI / 180.0;

/// ★ THE CRITICAL TAPER's front slope from its frictions, rad (Davis, Suppe & Dahlen 1983; in the form of Mouthereau et
/// al. 2006, Eq. 1): `α + β = [β + μ_b(1 − λ_b)] / [1 + (1 − λ)·2 sin φ/(1 − sin φ)]`, `φ = atan μ`. The game states its
/// value at Taiwan's numbers as a tangent ([`vd_terrain::belts::PRO_TAPER_TAN`]), because its fence offers no tangent;
/// the test `the_critical_taper_at_taiwan` checks that constant against this formula.
#[must_use]
pub fn critical_taper_rad(mu: f64, mu_b: f64, lambda: f64, beta: f64) -> f64 {
    let sin_phi = mu.atan().sin();
    (beta + mu_b * (1.0 - lambda)) / (1.0 + (1.0 - lambda) * 2.0 * sin_phi / (1.0 - sin_phi)) - beta
}

/// ★ THE LAWS THE COPY MAY TAKE OUT, one at a time (rulings B38, B52–B53). The default is the game's own: every law in.
/// A law taken out falls back to the form the game had before it — never to a knob. ★ A RUN WITH A LAW OUT IS A
/// MEASUREMENT OF THAT LAW'S OWN EFFECT, NEVER A CANDIDATE (ruling B38 item 4): the forms it falls back to were retired
/// for cause (the room's belts are a cap, ruling B37 item 4).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Laws {
    /// ★ THE BELTS AS CRITICAL WEDGES (rulings B49–B51: the wedge, the crust's partition, the collision's slowing, one
    /// level a pair). Out: no wedge rises, and every node keeps the land's own uplift — the belts by the room
    /// (`land.rs`), evenly over the age. The plates' turnover stays the law's, so the landscape's time still reads it.
    pub wedge: bool,
    /// ★ THE LANDSCAPE'S TIME (rulings B45–B46). Out: every plate is as old as the system, so every node erodes for the
    /// whole age and no crater is erased by a raise.
    pub landscape_time: bool,
    /// ★ THE CRATERS AT THEIR OWN AGE (ruling B37). Out: every crater of the record is stamped before the first pass.
    pub craters_at_own_age: bool,
    /// ★ THE WATER'S OWN PATHS (ruling B51 item 2). Out: the sweep reads the routing's own receivers, its discharge is
    /// the rain summed down the routing's tree, and the deposit fills the routing's own hollows.
    pub water_paths: bool,
    /// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (the convergence gate's cause, 2026-10-05; off by default, so the
    /// control stays the game's): a full lake passes the rain of its catchment in the SHARE of its water that leaves it
    /// — the budget's own water passed over its spill over the water it held and passed — where the game passes all of
    /// it (B51 item 2 as built: the sinks cleared). A closed lake passes nothing either way, so at the threshold the
    /// row below a hollow moves smoothly from nothing instead of jumping to the whole catchment's rain.
    pub pass_share: bool,
    /// ★ A CANDIDATE UNDER MEASUREMENT, NOT A RULED LAW (ruling B54: the cure first; off by default): the water's own
    /// tree wherever a hollow stands — its lakes, its closed bodies, its spills — and the ROUTING's own receivers (its
    /// D8 and phase 1's two-field flats) on the land outside every hollow, where the game's tree reads the ground's
    /// descent with the budget's own flat potential. Measures whether the young plateaus' capture speed is the flats'
    /// rule.
    pub routing_flats: bool,
    /// ★ THE CLIMATE'S SPACING — A RESOLUTION, NOT A LAW (ruling B68 measured with it; the bench's `^C`): the climate
    /// and the running sea re-solved every this many passes. The game re-solves both every pass (ruling B69 item 1),
    /// so the default is one; a larger spacing measures the error the game's twenty passes carried until generator 26.
    pub climate_every: u32,
    /// ★ THE CLIMATE'S OWN SPACING — A RESOLUTION, NOT A LAW (ruling B101; the bench's `+seasonsN`): the seasons' chain
    /// re-solved every this many passes, the running sea still every pass (ruling B68 found the sea's stale spacing, not
    /// the climate's, made the jump near the present). The game's [`vd_terrain::solve::SEASONS_EVERY`] by default; the
    /// temperature law is re-solved every pass whatever it states.
    pub rain_every: u32,
    /// ★ THE SEASONS' CLIMATE (rulings B99–B102, generator 27): a body with air that is not locked to its star reads the
    /// seasons' chain every [`Laws::rain_every`] passes, as the game does. Out: generator 26's climate, every pass.
    pub seasons: bool,
    /// ★ THE INITIAL LAND (rulings B58 item 2, B59–B61; [`crate::land_copy`]): the game's own by default (generator
    /// 26), or the bench land copy with a law taken out or a diagnostic in.
    pub land: crate::land_copy::LandLaws,
}

impl Default for Laws {
    fn default() -> Laws {
        Laws {
            wedge: true,
            landscape_time: true,
            craters_at_own_age: true,
            water_paths: true,
            pass_share: false,
            routing_flats: false,
            climate_every: 1,
            rain_every: vd_terrain::solve::SEASONS_EVERY as u32,
            seasons: true,
            land: crate::land_copy::LandLaws::default(),
        }
    }
}

/// The receivers' order, leaves first (each node before its receiver), for a tree the copy re-wires; a node on a
/// ring of receivers is left out.
fn leaves_first(receiver: &[u32]) -> Vec<u32> {
    use vd_terrain::macro_lattice::NO_NODE;
    let n = receiver.len();
    let mut donors = vec![0u32; n];
    for &r in receiver {
        if r != NO_NODE {
            donors[r as usize] += 1;
        }
    }
    let mut order: Vec<u32> = (0..n as u32).filter(|&i| donors[i as usize] == 0).collect();
    let mut k = 0;
    while k < order.len() {
        let r = receiver[order[k] as usize];
        if r != NO_NODE {
            donors[r as usize] -= 1;
            if donors[r as usize] == 0 {
                order.push(r);
            }
        }
        k += 1;
    }
    order
}

/// ★ THE CANDIDATE [`Laws::routing_flats`]: the routing's own receivers and chords on the land outside every hollow
/// (the budget's home the ocean's or none), the order rebuilt, and the discharge the rain on each node's area summed
/// down the tree with no sink, in the game's own units (mm·m²/yr). ★ NO RING: two rules can point at each other (open
/// land the routing leads into a hollow whose water leads back out; two flat rules on one flat), so a node the order
/// leaves out takes the water's own receiver back, until no node is left out. Returns the nodes so repaired.
fn routing_on_open_land(
    state: &mut MacroSolve,
    lakes: &vd_terrain::lakes::Lakes,
    routed: &[u32],
    routed_chord: &[u32],
) -> usize {
    use vd_terrain::lakes::{NO_DEP, OCEAN};
    let water: Vec<u32> = state.receiver.clone();
    let water_chord: Vec<u32> = state.chord.clone();
    // Open land: the budget's home is the ocean's or none, and the node is no sea. An edge from open land INTO a hollow
    // stays the water's own, so the routing can never lead open land into a hollow whose water leads back out to it:
    // the two rules then differ only where they walk the same ground — on the flats.
    let open = |v: u32| {
        let i = v as usize;
        ((lakes.home[i] == NO_DEP) | (lakes.home[i] == OCEAN)) & !state.ocean[i]
    };
    for i in 0..state.z.len() {
        let r = routed[i];
        if open(i as u32) && (r != vd_terrain::macro_lattice::NO_NODE) && open(r) {
            state.receiver[i] = r;
            state.chord[i] = routed_chord[i];
        }
    }
    let mut repaired = 0usize;
    loop {
        state.order = leaves_first(&state.receiver);
        if state.order.len() == state.z.len() {
            break;
        }
        let mut seen = vec![false; state.z.len()];
        for &v in &state.order {
            seen[v as usize] = true;
        }
        let mut moved = 0usize;
        for (i, &kept) in seen.iter().enumerate() {
            if !kept && (state.receiver[i] != water[i]) {
                state.receiver[i] = water[i];
                state.chord[i] = water_chord[i];
                moved += 1;
            }
        }
        repaired += moved;
        if moved == 0 {
            break;
        }
    }
    let mut q: Vec<u128> = state
        .rain
        .iter()
        .zip(&state.area)
        .map(|(&r, &a)| u128::from(r) * u128::from(a))
        .collect();
    for k in 0..state.order.len() {
        let i = state.order[k] as usize;
        let r = state.receiver[i];
        if r != vd_terrain::macro_lattice::NO_NODE {
            q[r as usize] += q[i];
        }
    }
    for (d, &v) in state.discharge.iter_mut().zip(&q) {
        *d = u64::try_from(v).unwrap_or(u64::MAX);
    }
    repaired
}

/// ★ THE CANDIDATE [`Laws::pass_share`]: the discharge rebuilt over the water's own tree the game's
/// `follow_the_budget` left (its receivers and order), each node's rain on its area summed down it, and at every full
/// lake's spill node only the share of the water that leaves (Σ passed over Σ held and passed of the full bodies that
/// spill there, the budget's own counts). Units as the game's row: mm·m²/yr.
fn pass_share_discharge(state: &mut MacroSolve, lakes: &vd_terrain::lakes::Lakes) {
    use std::collections::BTreeMap;
    let mut share: BTreeMap<u32, (u128, u128)> = BTreeMap::new();
    for (d, dep) in lakes.deps.iter().enumerate().skip(1) {
        if (lakes.body_of[d] == d as u32)
            & dep.full
            & (dep.spill_node != vd_terrain::macro_lattice::NO_NODE)
        {
            let e = share.entry(dep.spill_node).or_default();
            e.0 += dep.passed;
            e.1 += dep.held + dep.passed;
        }
    }
    let mut q: Vec<u128> = state
        .rain
        .iter()
        .zip(&state.area)
        .map(|(&r, &a)| u128::from(r) * u128::from(a))
        .collect();
    for k in 0..state.order.len() {
        let i = state.order[k] as usize;
        if let Some(&(passed, inflow)) = share.get(&(i as u32)) {
            // No inflow passes nothing on: the node keeps its own discharge.
            q[i] = (q[i] * passed).checked_div(inflow).unwrap_or(q[i]);
        }
        let r = state.receiver[i];
        if r != vd_terrain::macro_lattice::NO_NODE {
            q[r as usize] += q[i];
        }
    }
    for (d, &v) in state.discharge.iter_mut().zip(&q) {
        *d = u64::try_from(v).unwrap_or(u64::MAX);
    }
}

/// ★ ONE PASS OF THE LEDGER (ruling B41 item 1, the gate's cause): what each process did to the land and the sea floor,
/// and the land as the pass leaves it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PassLedger {
    /// The pass's start and end, years from the solve's start.
    pub t0_yr: u64,
    pub t1_yr: u64,
    /// Each process's change of volume, `[land, sea floor]`, m³ (the side by the sea's level before the pass).
    pub craters_m3: [f64; 2],
    pub talus_m3: [f64; 2],
    pub ice_m3: [f64; 2],
    pub uplift_m3: [f64; 2],
    /// The sweeps' net change: the cut less the deposit's fill (a negative volume where the land wears down).
    pub sweep_m3: [f64; 2],
    pub rebound_m3: [f64; 2],
    pub peak_m3: [f64; 2],
    /// The stepped ice's steps in the pass.
    pub ice_steps: u32,
    /// After the pass: the sea's level (sixteenths), the land's mean height over it (m, by area), the land's share over
    /// 1 000 m (by area), and the land's share of the globe.
    pub sea_z: i32,
    pub land_mean_m: f64,
    pub land_over_1km: f64,
    pub land_share: f64,
    /// ★ THE ROCK'S WAY over the pass's sweeps (the gate's cause, ruling B39), m³: the cut; the rises the deposit laid
    /// OUTSIDE the closed hollows (a spilling lake's room) and INSIDE them (a lake's room and the level fill), both read
    /// on the ground; and the game's own readings of the rest ([`vd_terrain::solve::SweepReport::rock_to_sea`]) — the
    /// rock that reached the SEA, the rock a full hollow passed OVER its spill, the rock DROPPED (an inland end no body
    /// holds, a ring of receivers, a body with no way: none is expected), and the level fill's REMAINDER.
    pub rock_cut_m3: f64,
    pub rock_laid_open_m3: f64,
    pub rock_laid_closed_m3: f64,
    pub rock_over_spill_m3: f64,
    pub rock_sea_m3: f64,
    pub rock_dropped_m3: f64,
    pub rock_remainder_m3: f64,
    /// The instrument's own check, sixteenths·m²: the cut less the rises, the sea, the dropped rock and the remainder —
    /// zero, or rock went somewhere the deposit does not say.
    pub rock_check: i128,
    /// ★ THE CLOSED HOLLOWS at the pass's routing: their count, their area (m²), and the area that changed sides since
    /// the routing before — opened (closed then, open now) and closed (open then, closed now).
    pub closed_bodies: u32,
    pub closed_m2: f64,
    pub opened_m2: f64,
    pub newly_closed_m2: f64,
    /// ★ THE LAND'S TEXTURE (the convergence gate's cause): at a pass that crosses a whole [`TEXTURE_EVERY_YR`], the
    /// median of Hammond's local relief over the land (m) and the plains' share of the land (half or more of the window
    /// gentle, under 90 m of relief; `stands::relief_readings`); `-1` at the other passes.
    pub relief_p50_m: f64,
    pub plains_pct: f64,
}

/// The ledger reads the land's texture once every this many years ([`PassLedger::relief_p50_m`]).
pub const TEXTURE_EVERY_YR: u64 = 250_000_000;

/// The land's texture now: the median local relief (m) and the plains' share of the land (%), by the stands' own rule.
fn texture(state: &MacroSolve) -> (f64, f64) {
    let z_m: Vec<i32> = state.z.iter().map(|&z| z / Z_STEPS_PER_M).collect();
    let land: Vec<bool> = state.z.iter().map(|&z| z > state.sea_z).collect();
    let readings = crate::stands::relief_readings(&state.lattice, &z_m, &land);
    let mut spans: Vec<i32> = readings.iter().flatten().map(|r| r.span_m).collect();
    let plains = readings
        .iter()
        .flatten()
        .filter(|r| {
            (u32::from(r.gentle) * 2 >= u32::from(r.window))
                & (r.span_m < crate::stands::LOW_RELIEF_M)
        })
        .count();
    let count = spans.len().max(1);
    spans.sort_unstable();
    let p50 = spans.get(spans.len() / 2).copied().unwrap_or(0);
    (f64::from(p50), 100.0 * plains as f64 / count as f64)
}

/// ★ THE ROCK'S WAY of one sweep (see [`PassLedger::rock_cut_m3`]), read after the game's own sweep from its own state
/// and report: the sweep's cut per node (`cut_now`), the rises since the ground before it (`z_pre`) inside and outside
/// the closed hollows, and the deposit's own readings. Returns `[cut, laid open, laid closed]` in m³ and the check.
fn rock_way(
    state: &MacroSolve,
    z_pre: &[i32],
    slot: Option<&[u32]>,
    r: &SweepReport,
) -> ([f64; 3], i128) {
    let (mut cut, mut laid_open, mut laid_closed) = (0u128, 0u128, 0u128);
    for i in 0..state.z.len() {
        let area = u128::from(state.area[i].max(1));
        cut += u128::from(state.cut_now[i]) * area;
        let rise = i64::from(state.z[i]) - i64::from(z_pre[i]) + i64::from(state.cut_now[i]);
        let laid = u128::from(rise.max(0) as u64) * area;
        if slot.is_some_and(|s| s[i] != u32::MAX) {
            laid_closed += laid;
        } else {
            laid_open += laid;
        }
    }
    let m3 = |x: u128| x as f64 / f64::from(Z_STEPS_PER_M);
    let check = cut as i128
        - (laid_open + laid_closed + r.rock_to_sea + r.rock_dropped + r.rock_remainder) as i128;
    ([m3(cut), m3(laid_open), m3(laid_closed)], check)
}

/// What the copy solved: the state, the facies and the game's own report, and the bench's readings beside them.
#[derive(Clone, Debug)]
pub struct Solved {
    pub state: MacroSolve,
    pub facies: Vec<u8>,
    /// The climate the artifact ships: the solve's own last reading over its final ground (ruling B101).
    pub climate: vd_terrain::climate::Climate,
    pub report: FullReport,
    /// The belts the wedges raised, where the law is in (`None` where [`Laws::wedge`] took it out).
    pub belts: Option<Belts>,
    /// The craters the solve stamped — never one a raise erased.
    pub craters: Vec<vd_terrain::craters::Crater>,
    /// The peak law's collapses over the passes and their rounds, and the largest excess over its cap left after any
    /// pass, sixteenths (zero: it settled every time).
    pub collapsed: usize,
    pub peak_left: i32,
    /// The pass ledger, one entry a pass, where the caller asked for it (empty otherwise).
    pub ledger: Vec<PassLedger>,
    /// The ledger by plate (rows by plate, columns by process, m³ summed over the solve), where the ledger is on.
    pub by_plate: Vec<[f64; 7]>,
    /// The ledger by plate and pass ([`PlatePass`]), where the ledger is on.
    pub plate_passes: Vec<PlatePass>,
    /// The landscape's time: each plate's raise time, years before the present, and each node's plate.
    pub raise_yr: Vec<u64>,
    pub plate_of: Vec<u8>,
    /// Every node that stands on a wedge's plateau at the end (empty where the wedge is out).
    pub widened: Vec<bool>,
    /// The candidate [`Laws::routing_flats`]'s ring repairs summed over the passes (zero where it is off).
    pub flats_repaired: u64,
    /// ★ THE COVER'S BASES ([`COVER_BASES_M`], ruling B222): for each inherited cover (metres), the base per node in
    /// sixteenths from the ladder radius, and the re-basings summed over the solve. Empty where none was asked.
    pub bases: Vec<(i32, Vec<i32>, u64)>,
    /// Beside the bases (empty where none was asked): the first ground and the rock's own rise over the solve (sixteenths),
    /// and the land's nearest plate boundary — its distance (whole metres) and its kind's discriminant.
    pub first_ground: Vec<i32>,
    pub rock_risen: Vec<i32>,
    pub rock_uplifted: Vec<i32>,
    pub boundary_m: Vec<u32>,
    pub boundary_kind: Vec<u8>,
    /// ★ THE ACCOMMODATION LAWS' MOVE ([`ACCOMMODATION`], ruling B223), empty where none is on: what each node sank over the
    /// solve by them all (sixteenths, negative where it sank) and law 1's stretch `β` (empty unless the sag or the margin is on).
    pub sag: Vec<i32>,
    pub sag_beta: Vec<f32>,
}

/// ★ THE LEDGER BY PLATE AND PASS (ruling B66 item 1: which process, where, WHEN): one row a plate a pass — each
/// process's volume change on that plate in that pass (m³, the columns of [`Solved::by_plate`]), and the plate's land
/// after the pass (land: no connected sea over it): its area (m²) and mean height over the sea (m); the same of its CALM
/// land — over the sea's level, and never moved by a margin, a ridge, a rift or a belt (the old plains' standing part:
/// the end's causes also take out the craters' reach and the closed basins' walls); and the area of its land at or under
/// the sea's level (the dry closed basins).
#[derive(Clone, Copy, Debug, Default)]
pub struct PlatePass {
    pub t1_yr: u64,
    pub plate: u8,
    pub process_m3: [f64; 7],
    pub land_m2: f64,
    pub land_mean_m: f64,
    pub calm_m2: f64,
    pub calm_mean_m: f64,
    pub under_m2: f64,
}

/// Each plate's land after a pass (see [`PlatePass`]): `[land m², land height·m², calm m², calm height·m², under m²]`.
fn plate_land(state: &MacroSolve, plate: &[u8], calm: &[bool], plates: usize) -> Vec<[f64; 5]> {
    let mut rows = vec![[0.0f64; 5]; plates];
    let sea_m = f64::from(state.sea_z) / f64::from(Z_STEPS_PER_M);
    for k in 0..state.z.len() {
        if state.ocean[k] {
            continue;
        }
        let a = state.area[k] as f64;
        let over = f64::from(state.z[k]) / f64::from(Z_STEPS_PER_M) - sea_m;
        let row = &mut rows[usize::from(plate[k])];
        row[0] += a;
        row[1] += over * a;
        if state.z[k] > state.sea_z {
            if calm[k] {
                row[2] += a;
                row[3] += over * a;
            }
        } else {
            row[4] += a;
        }
    }
    rows
}

/// ★ THE LEDGER BY PLATE (ruling B61 item 2: which process carries a plate's difference between two axes): each node's
/// volume change from `before` to `after`, m³, added to its plate's row in the column `proc` (0 craters, 1 talus, 2 ice,
/// 3 uplift, 4 sweep, 5 rebound, 6 peak).
fn plate_change(
    table: &mut [[f64; 7]],
    proc: usize,
    before: &[i32],
    after: &[i32],
    area: &[u64],
    plate: &[u8],
) {
    for k in 0..after.len() {
        let d = after[k] - before[k];
        if d != 0 {
            table[usize::from(plate[k])][proc] +=
                f64::from(d) * area[k] as f64 / f64::from(Z_STEPS_PER_M);
        }
    }
}

/// The volume each side of the sea's level gained from `before` to `after`, `[land, sea floor]`, m³ (sixteenths × m²
/// over sixteen).
fn volume_change(before: &[i32], after: &[i32], area: &[u64], sea_z: i32) -> [f64; 2] {
    let mut v = [0.0f64; 2];
    for ((&b, &a), &m2) in before.iter().zip(after).zip(area) {
        let side = usize::from(b <= sea_z);
        v[side] += f64::from(a - b) * m2 as f64 / f64::from(Z_STEPS_PER_M);
    }
    v
}

/// The land after a pass: its mean height over the sea (m, by area), its share over 1 000 m, and its share of the globe.
fn land_reading(state: &MacroSolve) -> (f64, f64, f64) {
    let (mut land, mut over_km, mut height, mut all) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&z, &m2) in state.z.iter().zip(&state.area) {
        let a = m2 as f64;
        all += a;
        if z > state.sea_z {
            let over = f64::from(z) / f64::from(Z_STEPS_PER_M)
                - f64::from(state.sea_z) / f64::from(Z_STEPS_PER_M);
            land += a;
            height += over * a;
            if over > 1_000.0 {
                over_km += a;
            }
        }
    }
    let per = |x: f64, of: f64| if of > 0.0 { x / of } else { 0.0 };
    (per(height, land), per(over_km, land), per(land, all))
}

/// One routing of a pass: the game's own (`route_for_pass`, ruling B73 item 1) — the ocean's label alone where the
/// budget's tree routes the rest (a body with water and the water's own paths in) — and the full routing where a law
/// taken out (`water_paths`) or a candidate (`routing_flats`) reads the routing's own receivers.
fn route_copy(
    state: &mut MacroSolve,
    has_water: bool,
    laws: &Laws,
) -> vd_terrain::solve::RouteReport {
    if has_water & laws.water_paths & !laws.routing_flats {
        return state.label_for_budget();
    }
    let report = state.route();
    state.accumulate();
    report
}

/// ★ THE COPY of `vd_terrain::solve::solve_full` (phase 2), line for line, with each law's hook marked `LAW`. Every other
/// line is the solve's own; the control proves it.
#[must_use]
pub fn solve_copy(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
) -> Option<Solved> {
    solve_copy_watched(body, words, schedule, laws, ledger_on, None)
}

/// A bench's look at the copy's state inside every pass: the pass's index, its end in years from the solve's start, the
/// stage just done (`craters`, `talus`, `ice`, `uplift`, `sweep`, `rebound`, `peak` — the last the pass's end; its
/// receivers are the ones the pass's sweeps read), and the state. It reads; it never writes.
pub type Watch<'a> = &'a mut dyn FnMut(usize, u64, &str, &MacroSolve);

/// [`solve_copy`] with a bench's [`Watch`] called at the end of every pass (ruling B58: where a grid mark forms in the
/// solve's history). The watch only reads, so the solve is the copy's own whether a watch is given or not.
#[must_use]
pub fn solve_copy_watched(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    watch: Option<Watch<'_>>,
) -> Option<Solved> {
    // ★ THE COPY'S CORES (ruling B64): `VD_BENCH_CORES` threads for the game's own steps the copy calls (a bench
    // setting; the same bytes on any number), one when unset.
    let cores = vd_terrain::par::Cores(
        std::env::var("VD_BENCH_CORES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1),
    );
    solve_copy_inner(body, words, schedule, laws, ledger_on, watch, cores)
}

/// [`solve_copy`] on `cores` threads (the same bytes on any number, ruling B64): for a test that solves the copy as the
/// shared test solves do, on all the host's cores (ruling B74 item 2).
#[must_use]
pub fn solve_copy_on(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    cores: vd_terrain::par::Cores,
) -> Option<Solved> {
    solve_copy_inner(body, words, schedule, laws, ledger_on, None, cores)
}

#[allow(clippy::too_many_lines)]
fn solve_copy_inner(
    body: &BodyDefinition,
    words: &SolveWords,
    schedule: Schedule,
    laws: &Laws,
    ledger_on: bool,
    mut watch: Option<Watch<'_>>,
    cores: vd_terrain::par::Cores,
) -> Option<Solved> {
    let lattice = body.macro_lattice()?;
    // LAND (B58 item 2, B59–B61): the game's own initial land, or the bench land copy with a law out.
    let mut land = if laws.land == crate::land_copy::LandLaws::default() {
        vd_terrain::land::initial_land_on(body, &lattice, &words.land(), cores)
    } else {
        crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land)
    };
    // ★ B224 Q8 (a): the land balanced after its sag, the sag read again on the land it gives, twice.
    if ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed)
        & (ACCOMMODATION_SAG | ACCOMMODATION_FREEBOARD_AFTER_SAG)
        == (ACCOMMODATION_SAG | ACCOMMODATION_FREEBOARD_AFTER_SAG)
    {
        let copy = crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land);
        eprintln!(
            "  the freeboard after the sag: the land copy is the land the solve read: {} (factor {:.4} against {:.4})",
            copy.z == land.z,
            copy.freeboard_factor.to_f64(),
            land.freeboard_factor.to_f64()
        );
        for round in 0..2 {
            let belts = vd_terrain::belts::belts(body, &lattice, words, &land, schedule.age_yr);
            let raise_yr = raise_times(&land.plates, schedule.age_yr, belts.report.t_m_yr > 0);
            if let Some(sag) = Sag::of(body, &lattice, &land, &raise_yr, schedule.age_yr) {
                let present = sag.at(schedule.age_yr);
                if let Ok(mut s) = PRESENT_SAG_M.lock() {
                    *s = present;
                }
            }
            land = crate::land_copy::initial_land_copy(body, &lattice, &words.land(), laws.land);
            eprintln!(
                "  the freeboard after the sag, round {}: the factor {:.4}",
                round + 1,
                land.freeboard_factor.to_f64()
            );
        }
        if let Ok(mut s) = PRESENT_SAG_M.lock() {
            s.clear();
        }
    }
    let n = lattice.node_count();
    let has_water = words.water_km3 > 0;
    let mut report = FullReport::default();
    // LAND (B59 item 2, B61 item 1): the game's belts' law, or the belts' copy with the share or the Andean coast out
    // (the coast goes with the margins).
    let mut belts = if laws.land == crate::land_copy::LandLaws::default() {
        vd_terrain::belts::belts(body, &lattice, words, &land, schedule.age_yr)
    } else {
        crate::belts_copy::belts_copy(
            body,
            &lattice,
            words,
            &land,
            schedule.age_yr,
            laws.land.share,
            laws.land.margins,
        )
    };
    // LAW (B49–B51): out, no wedge rises; the plates' turnover stays the law's.
    if !laws.wedge {
        belts = Belts {
            total: vec![0; n],
            start_yr: vec![schedule.age_yr; n],
            kind: vec![BELT_NONE; n],
            plateau: vec![false; n],
            wedge: Vec::new(),
            report: BeltReport {
                t_m_yr: belts.report.t_m_yr,
                ..BeltReport::default()
            },
        };
    }
    let even_total = belt_land(&belts, &mut land);
    // LAW (B45–B46): out, every plate as old as the system.
    let raise_yr = if laws.landscape_time {
        raise_times(&land.plates, schedule.age_yr, belts.report.t_m_yr > 0)
    } else {
        vec![schedule.age_yr; land.plates.len()]
    };
    let erosion_start = erosion_starts(&belts, &raise_yr, &land.plate, schedule.age_yr);
    let mut state = MacroSolve::from_land(body, &land)?;
    state.cores = cores;
    let gravity = body.facts().gravity_mm_s2;
    let mut source = CopyClimate::of(&lattice, words, laws, cores);
    let rain_every = source.every(laws);
    let pre_climate = source.at(body, &lattice, words, &land.z, land.sea_view(), cores);
    let surface = vd_terrain::craters::Surface {
        crust: &land.crust,
        boundary_m: &land.boundary_m,
        plate: &land.plate,
        plates: &land.plates,
        province: &land.province,
        rain_mm_yr: &pre_climate.rain_mm_yr,
    };
    let craters = vd_terrain::craters::crater_population(body, &lattice, words, &surface);
    drop(pre_climate);
    // LAW (B37): out, every crater of the record stamped before the first pass.
    if !laws.craters_at_own_age {
        vd_terrain::craters::apply_craters(&mut state.z, &lattice, &craters, gravity);
        report.crater_record.extend_from_slice(&craters);
    }
    state.z_flood.clone_from(&state.z);
    // ★ THE COVER'S BASES (B222): from the first ground, after any crater stamped before the first pass.
    let mut cover = CoverBases::start(&state.z);
    // ★ THE ACCOMMODATION LAWS UNDER MEASUREMENT (B223): none unless the bench asks.
    let mut sag = Sag::of(body, &lattice, &land, &raise_yr, schedule.age_yr);
    let mut foredeep = Foredeep::of(body, &lattice, &land, &belts, words);
    let depositing =
        ACCOMMODATION.load(std::sync::atomic::Ordering::Relaxed) & ACCOMMODATION_DEPOSIT != 0;
    let mut deposit_carry: Vec<i128> = if depositing {
        vec![0; lattice.node_count()]
    } else {
        Vec::new()
    };
    let mut deposit_readings = DepositReadings::default();
    let mut deposit_frac: Vec<f32> = if depositing {
        vec![0.0; lattice.node_count()]
    } else {
        Vec::new()
    };
    let mut shelf = Shelf::of(
        &lattice,
        schedule.age_yr as f64 / (schedule.times().len() - 1) as f64,
        &land,
        belts.report.t_m_yr,
    );
    assert!(
        shelf.is_none() || depositing,
        "the shelf reads the mouths' book the deposit's sweep keeps: run it with the deposit"
    );
    let peak_cap = (Gf::from_f64(vd_terrain::land::relief_cap_m(body))
        * Gf::from_i64(i64::from(Z_STEPS_PER_M)))
    .to_i64_floor() as i32;
    let alpha_m = vd_terrain::land::flexural_parameter_m(words.elastic_thickness_m, gravity);
    let times = schedule.times();
    let passes = times.len() - 1;
    let sub_sweeps = schedule.sub_sweeps.max(1);
    let epoch_start = schedule.age_yr.saturating_sub(GLACIAL_EPOCH_YR);
    let no_ice: Vec<i32> = if has_water {
        Vec::new()
    } else {
        vec![i32::MAX; n]
    };
    let mut since_climate = laws.climate_every;
    let mut since_rain = rain_every;
    let mut climate: Option<vd_terrain::climate::Climate> = None;
    let mut talus_done = 0u32;
    let mut ledger: Vec<PassLedger> = Vec::new();
    let mut by_plate: Vec<[f64; 7]> = if ledger_on {
        vec![[0.0; 7]; land.plates.len()]
    } else {
        Vec::new()
    };
    let mut plate_passes: Vec<PlatePass> = Vec::new();
    // The calm land ([`PlatePass`]): never moved by a margin, a ridge, a rift or a belt over the whole age.
    let calm: Vec<bool> = if ledger_on {
        (0..n)
            .map(|k| {
                (belts.total[k] <= 0)
                    & (land.uplift[k] == 0)
                    & (belts.kind[k] == BELT_NONE)
                    & !belts.plateau[k]
            })
            .collect()
    } else {
        Vec::new()
    };
    // The candidate's ring repairs over the passes ([`Laws::routing_flats`]).
    let mut flats_repaired = 0u64;
    // The ledger's closed hollows at the routing before (the gate's cause).
    let mut was_closed: Vec<bool> = if ledger_on {
        vec![false; n]
    } else {
        Vec::new()
    };
    // ★ THE STAGES' TIMES (ruling B62: where a solve's time goes), printed every 25 passes when `VD_BENCH_TIMES` is set —
    // a bench reading on stderr, never part of the solve.
    let timing = std::env::var("VD_BENCH_TIMES").is_ok();
    let started = std::time::Instant::now();
    let mut times_s = [0.0f64; 6];
    for pass in 0..passes {
        let (t0, t1) = (times[pass], times[pass + 1]);
        let last = pass + 1 == passes;
        let mut entry = PassLedger {
            t0_yr: t0,
            t1_yr: t1,
            ..PassLedger::default()
        };
        let mut before = if ledger_on {
            state.z.clone()
        } else {
            Vec::new()
        };
        let sea_before = state.sea_z;
        let plate_before = by_plate.clone();
        let book = |slot: &mut [f64; 2], state: &MacroSolve, before: &mut Vec<i32>| {
            if ledger_on {
                *slot = volume_change(before, &state.z, &state.area, sea_before);
                before.clone_from(&state.z);
            }
        };
        if laws.craters_at_own_age {
            let due: Vec<vd_terrain::craters::Crater> = craters
                .iter()
                .copied()
                .filter(|c| {
                    let at = schedule.age_yr.saturating_sub(c.age_yr);
                    (at >= erosion_start[c.node as usize])
                        & (at >= t0)
                        & ((at < t1) | (last & (at <= t1)))
                })
                .collect();
            vd_terrain::craters::apply_craters(&mut state.z, &lattice, &due, gravity);
            report.crater_record.extend_from_slice(&due);
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                0,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.craters_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "craters", &state);
        }
        if since_climate >= laws.climate_every {
            if let Some(sea) = vd_terrain::land::sea_level_connected(
                &lattice,
                &state.z,
                &state.area,
                words.water_km3,
                false,
            ) {
                state.sea_z = sea.level;
                state.ocean = sea.mask.ocean;
                report.sea_reseeded |= sea.reseeded;
                report.sea_unsettled |= !sea.settled;
            }
            if since_rain >= rain_every {
                let clock = std::time::Instant::now();
                let c = source.at(
                    body,
                    &lattice,
                    words,
                    &state.z,
                    has_water.then_some(state.sea_view()),
                    cores,
                );
                times_s[4] += clock.elapsed().as_secs_f64();
                state.rain.clone_from(&c.rain_mm_yr);
                climate = Some(c);
                since_rain = 0;
            }
            since_climate = 0;
        }
        since_climate += 1;
        since_rain += 1;
        let c = climate
            .as_ref()
            .expect("the climate stands from the first pass");
        let clock = std::time::Instant::now();
        report.routes.push(route_copy(&mut state, has_water, laws));
        times_s[0] += clock.elapsed().as_secs_f64();
        // CANDIDATE (B54): the routing's own receivers, kept for the open land.
        let (routed, routed_chord) = if laws.routing_flats {
            (state.receiver.clone(), state.chord.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        // LAW (B51 item 2): out, the routing's own receivers, discharge and hollows.
        let clock = std::time::Instant::now();
        let mut basins = if laws.water_paths {
            state.follow_the_budget(c, has_water)
        } else {
            None
        };
        times_s[1] += clock.elapsed().as_secs_f64();
        // CANDIDATE (not a ruled law): the full lakes pass their catchment's rain in the share of their water that leaves.
        if laws.water_paths & laws.pass_share & has_water {
            let lakes = vd_terrain::lakes::budget(&state, c);
            pass_share_discharge(&mut state, &lakes);
        }
        // CANDIDATE (B54, not a ruled law): the routing's own receivers on the land outside every hollow.
        if laws.water_paths & laws.routing_flats & has_water {
            let lakes = vd_terrain::lakes::budget(&state, c);
            flats_repaired +=
                routing_on_open_land(&mut state, &lakes, &routed, &routed_chord) as u64;
        }
        if let (true, Some(b)) = (ledger_on, &basins) {
            entry.closed_bodies = b.bodies.len() as u32;
            for (i, (&s, was)) in b.slot.iter().zip(was_closed.iter_mut()).enumerate() {
                let now = s != u32::MAX;
                let a = state.area[i] as f64;
                entry.closed_m2 += f64::from(u8::from(now)) * a;
                entry.opened_m2 += f64::from(u8::from(*was & !now)) * a;
                entry.newly_closed_m2 += f64::from(u8::from(!*was & now)) * a;
                *was = now;
            }
        }
        let talus_due = (pass as u64 + 1) * u64::from(schedule.talus_passes) / passes as u64
            > pass as u64 * u64::from(schedule.talus_passes) / passes as u64;
        if talus_due {
            let tan: Vec<u32> = c.aridity_q8.iter().map(|&a| tan_repose_q16(a)).collect();
            report.talus.push(state.talus(&tan));
            talus_done += 1;
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                1,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.talus_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "talus", &state);
        }
        let epoch = vd_terrain::belts::overlap(epoch_start, schedule.age_yr, t0, t1);
        if epoch > 0 {
            let line: &[i32] = if has_water { &c.ela_z } else { &no_ice };
            let (cut, steps, floored) =
                state.ice_stepped(line, &c.temperature_dk, c.lapse_mk_km, gravity, epoch);
            report.ice.2 += cut;
            report.ice_steps += steps;
            report.ice_floored += floored;
            entry.ice_steps = steps;
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                2,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.ice_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "ice", &state);
        }
        cover.surface(&state.z);
        pass_uplift(&mut state.z, &even_total, &belts, schedule.age_yr, t0, t1);
        cover.rock(&state.z, true);
        if let Some(s) = sag.as_mut() {
            s.step(&mut state.z, t1);
            cover.rock(&state.z, false);
        }
        if let Some(f) = foredeep.as_mut() {
            f.step(&mut state.z, &lattice, &belts, t0, t1);
            cover.rock(&state.z, false);
        }
        if ledger_on {
            plate_change(
                &mut by_plate,
                3,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.uplift_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "uplift", &state);
        }
        let active: Vec<u32> = erosion_start
            .iter()
            .map(|&st| active_share(st, t0, t1))
            .collect();
        let dt = Gf::from_i64((t1 - t0) as i64) / Gf::from_i64(i64::from(sub_sweeps));
        let mut cut_sum = vec![0u32; n];
        let mut lifted = [0.0f64; 2];
        // LAW (B65 item 1): the water routed again before each later share of the sweeps.
        let mut groups = state.basin_groups();
        for s in 0..sub_sweeps {
            if schedule.routes_before(s) {
                let clock = std::time::Instant::now();
                report.routes.push(route_copy(&mut state, has_water, laws));
                times_s[0] += clock.elapsed().as_secs_f64();
                let clock = std::time::Instant::now();
                basins = if laws.water_paths {
                    state.follow_the_budget(c, has_water)
                } else {
                    None
                };
                groups = state.basin_groups();
                times_s[1] += clock.elapsed().as_secs_f64();
            }
            let clock = std::time::Instant::now();
            cover.surface(&state.z);
            let swept = if depositing {
                sweep_depositing(
                    &mut state,
                    dt,
                    Some(&active),
                    basins.as_ref(),
                    &groups,
                    &mut deposit_carry,
                    &mut deposit_frac,
                    &mut deposit_readings,
                    shelf.as_mut().map(|s| &mut s.book),
                )
            } else {
                state.sweep_grouped(dt, Some(&active), basins.as_ref(), &groups)
            };
            report.sweeps.push(swept);
            cover.surface(&state.z);
            times_s[2] += clock.elapsed().as_secs_f64();
            for (sum, &cut) in cut_sum.iter_mut().zip(&state.cut_now) {
                *sum = sum.saturating_add(cut);
            }
            if ledger_on {
                // `before` still holds the ground just before this sweep (the last book).
                let r = report.sweeps.last().copied().unwrap_or_default();
                let slot = basins.as_ref().map(|b| b.slot.as_slice());
                let (way, check) = rock_way(&state, &before, slot, &r);
                let m3 = |x: u128| x as f64 / f64::from(Z_STEPS_PER_M);
                entry.rock_cut_m3 += way[0];
                entry.rock_laid_open_m3 += way[1];
                entry.rock_laid_closed_m3 += way[2];
                entry.rock_over_spill_m3 += m3(r.rock_over_spill);
                entry.rock_sea_m3 += m3(r.rock_to_sea);
                entry.rock_dropped_m3 += m3(r.rock_dropped);
                entry.rock_remainder_m3 += m3(r.rock_remainder);
                entry.rock_check += check;
            }
            let mut swept = [0.0f64; 2];
            if ledger_on {
                plate_change(
                    &mut by_plate,
                    4,
                    &before,
                    &state.z,
                    &state.area,
                    &land.plate,
                );
            }
            book(&mut swept, &state, &mut before);
            entry.sweep_m3[0] += swept[0];
            entry.sweep_m3[1] += swept[1];
            if let Some(w) = watch.as_mut() {
                w(pass, t1, "sweep", &state);
            }
            let clock = std::time::Instant::now();
            report.rebounds.push(state.rebound(alpha_m));
            cover.rock(&state.z, false);
            times_s[3] += clock.elapsed().as_secs_f64();
            if ledger_on {
                plate_change(
                    &mut by_plate,
                    5,
                    &before,
                    &state.z,
                    &state.area,
                    &land.plate,
                );
            }
            book(&mut lifted, &state, &mut before);
            entry.rebound_m3[0] += lifted[0];
            entry.rebound_m3[1] += lifted[1];
            if let Some(w) = watch.as_mut() {
                w(pass, t1, "rebound", &state);
            }
        }
        state.cut_now = cut_sum;
        if let Some(sh) = shelf.as_mut() {
            sh.pass(&mut state, (t1 - t0) as f64, cores.threads());
            cover.surface(&state.z);
        }
        let (collapsed, left) = state.peak_law(peak_cap);
        report.peak.0 += collapsed;
        report.peak.1 = report.peak.1.max(left);
        if ledger_on {
            plate_change(
                &mut by_plate,
                6,
                &before,
                &state.z,
                &state.area,
                &land.plate,
            );
        }
        book(&mut entry.peak_m3, &state, &mut before);
        if let Some(w) = watch.as_mut() {
            w(pass, t1, "peak", &state);
        }
        if timing && depositing && (pass % 25 == 0 || pass + 1 == passes) {
            deposit_readings.print();
        }
        if timing && (pass % 25 == 0 || pass + 1 == passes) {
            eprintln!(
                "TIMES pass {pass}/{passes}: {:.0} s in all; route {:.0} s, budget {:.0} s, sweeps {:.0} s, rebounds {:.0} s, climate {:.0} s",
                started.elapsed().as_secs_f64(),
                times_s[0],
                times_s[1],
                times_s[2],
                times_s[3],
                times_s[4]
            );
        }
        if ledger_on {
            (entry.relief_p50_m, entry.plains_pct) =
                if t1 / TEXTURE_EVERY_YR > t0 / TEXTURE_EVERY_YR {
                    texture(&state)
                } else {
                    (-1.0, -1.0)
                };
            (entry.land_mean_m, entry.land_over_1km, entry.land_share) = land_reading(&state);
            entry.sea_z = state.sea_z;
            ledger.push(entry);
            let lands = plate_land(&state, &land.plate, &calm, by_plate.len());
            for (p, (row, l)) in by_plate.iter().zip(&lands).enumerate() {
                let mut process_m3 = *row;
                for (d, b) in process_m3.iter_mut().zip(&plate_before[p]) {
                    *d -= b;
                }
                plate_passes.push(PlatePass {
                    t1_yr: t1,
                    plate: p as u8,
                    process_m3,
                    land_m2: l[0],
                    land_mean_m: l[1] / l[0].max(1.0),
                    calm_m2: l[2],
                    calm_mean_m: l[3] / l[2].max(1.0),
                    under_m2: l[4],
                });
            }
        }
    }
    report.craters = report.crater_record.len();
    let climate = match climate {
        Some(c) => c,
        None => source.at(
            body,
            &lattice,
            words,
            &state.z,
            has_water.then_some(state.sea_view()),
            cores,
        ),
    };
    let tan: Vec<u32> = climate
        .aridity_q8
        .iter()
        .map(|&a| tan_repose_q16(a))
        .collect();
    while talus_done < schedule.talus_passes {
        report.talus.push(state.talus(&tan));
        talus_done += 1;
    }
    cover.surface(&state.z);
    drop(tan);
    if let Some(sea) = vd_terrain::land::sea_level_connected(
        &lattice,
        &state.z,
        &state.area,
        words.water_km3,
        false,
    ) {
        state.sea_z = sea.level;
        report.sea_reseeded |= sea.reseeded;
        report.sea_unsettled |= !sea.settled;
    }
    report.routes.push(state.route());
    let ice_mask = {
        let line: &[i32] = if has_water { &climate.ela_z } else { &no_ice };
        let (mask, under, thickest) =
            state.ice_mask(line, &climate.temperature_dk, climate.lapse_mk_km, gravity);
        report.ice.0 = under;
        report.ice.1 = thickest.to_f64();
        mask
    };
    let mut final_climate = climate;
    let mut budget = None;
    if has_water {
        let mut climate = source.at(
            body,
            &lattice,
            words,
            &state.z,
            Some(state.sea_view()),
            cores,
        );
        let mut lakes = vd_terrain::lakes::budget(&state, &climate);
        let volume = lakes.report.volume_m3;
        let fix = settle_lakes_sea(
            &mut state,
            words.water_km3,
            LAKE_SEA_SOLVES,
            volume,
            &mut report.routes,
            &mut |s: &MacroSolve| {
                climate = source.at(body, &lattice, words, &s.z, Some(s.sea_view()), cores);
                lakes = vd_terrain::lakes::budget(s, &climate);
                lakes.report.volume_m3
            },
        );
        report.lake_sea_solves = fix.solves;
        report.lake_sea_converged = fix.converged;
        report.sea_reseeded |= fix.reseeded;
        report.sea_unsettled |= fix.unsettled;
        report.sea_before_lakes = (state.sea_z != fix.first).then_some(fix.first);
        report.lakes = lakes.report.clone();
        state.water_z.clone_from(&lakes.water);
        final_climate = climate;
        budget = Some(lakes);
    }
    report.sea_z = has_water.then_some(state.sea_z);
    report.ocean_share = state.ocean_share();
    report.coast_band = coast_band(words, gravity);
    report.integrals = state.hypsometric_integrals(AGE_GATE_MIN_NODES);
    report.deposits = state.sediment_by_basin().len();
    let tree = match &budget {
        Some(lakes) => vd_terrain::lakes::water_tree(&state, lakes),
        None => vd_terrain::lakes::dry_tree(&state),
    };
    drop(budget);
    report.tree = state.follow_the_water(tree, &final_climate.runoff_mm_yr);
    // ★ THE CLIMATE THE ARTIFACT SHIPS, as the game's (`solve_full_shipped_on`): the lakes' last reading on a wet body
    // with the chain, else one more reading over the final ground (a dry body reads no sea).
    let shipped = if has_water && source.seasons.is_some() {
        final_climate
    } else {
        drop(final_climate);
        source.at(
            body,
            &lattice,
            words,
            &state.z,
            has_water.then_some(state.sea_view()),
            cores,
        )
    };
    report.raise_yr.clone_from(&raise_yr);
    if let Some(f) = &foredeep {
        f.report(&lattice);
    }
    if depositing {
        deposit_readings.print();
    }
    if let Some(sh) = &shelf {
        sh.readings.print(state.sea_z, sh.carry);
        let (oc, co) = sh.stock_by_crust(&state.area);
        eprintln!(
            "  the sea floor's sink: {} (k {:.3e} a year, the residence {:.0} Myr); to the mantle {:.3e} km³; the laid rock \
             standing at the end on oceanic crust {:.3e} km³, on continental crust {:.3e} km³",
            if sh.sink_per_yr > 0.0 { "on" } else { "off" },
            sh.sink_per_yr,
            if sh.sink_per_yr > 0.0 {
                1.0e-6 / sh.sink_per_yr
            } else {
                0.0
            },
            sh.readings.sunk / 1.0e9,
            oc / 1.0e9,
            co / 1.0e9
        );
    }
    let widened = if laws.wedge {
        belts.plateau.clone()
    } else {
        Vec::new()
    };
    let wedge = laws.wedge.then(|| belts.clone());
    report.belts = belts;
    let facies = state.facies(&ice_mask, report.coast_band, has_water);
    Some(Solved {
        state,
        facies,
        climate: shipped,
        belts: wedge,
        craters: report.crater_record.clone(),
        collapsed: report.peak.0,
        peak_left: report.peak.1,
        report,
        ledger,
        by_plate,
        plate_passes,
        raise_yr,
        plate_of: land.plate,
        widened,
        flats_repaired,
        boundary_m: if cover.covers_m.is_empty() {
            Vec::new()
        } else {
            land.boundary_m.clone()
        },
        boundary_kind: if cover.covers_m.is_empty() {
            Vec::new()
        } else {
            land.kind.clone()
        },
        sag: match (&sag, &foredeep) {
            (Some(s), Some(f)) => s
                .applied
                .iter()
                .zip(&f.applied)
                .map(|(a, b)| a + b)
                .collect(),
            (Some(s), None) => s.applied.clone(),
            (None, Some(f)) => f.applied.clone(),
            (None, None) => Vec::new(),
        },
        sag_beta: sag
            .as_ref()
            .map(|s| s.beta.iter().map(|&b| b as f32).collect())
            .unwrap_or_default(),
        first_ground: std::mem::take(&mut cover.start),
        rock_risen: std::mem::take(&mut cover.risen),
        rock_uplifted: std::mem::take(&mut cover.uplifted),
        bases: {
            let CoverBases {
                covers_m,
                bases,
                rebased,
                ..
            } = cover;
            covers_m
                .into_iter()
                .zip(bases)
                .zip(rebased)
                .map(|((c, b), r)| (c, b, r))
                .collect()
        },
    })
}

/// The artifact exactly as `vd_bins::artifact_worker::run_solve` makes it from a solved state.
#[must_use]
pub fn artifact_of(words: &SolveWords, s: &Solved) -> Artifact {
    Artifact::of(&s.state, &s.facies, &s.climate, words.water_km3 > 0)
}

#[cfg(test)]
mod tests {
    /// Kelvin's `kei` by its series: `−π/4` at zero, its first zero at 3.9147 (Abramowitz & Stegun 1964, Table 9.12), and the
    /// point load's whole deflection the load over the restoring weight (`∫₀^∞ x·kei x dx = −1`).
    #[test]
    fn the_foredeeps_kernel_is_kelvins_kei() {
        assert!((super::kei(0.0) + std::f64::consts::FRAC_PI_4).abs() < 1.0e-12);
        assert!(super::kei(3.90) < 0.0);
        assert!(super::kei(3.93) > 0.0);
        let dx = 1.0e-4;
        let integral: f64 = (0..140_000)
            .map(|i| {
                let x = (f64::from(i) + 0.5) * dx;
                x * super::kei(x) * dx
            })
            .sum();
        assert!((integral + 1.0).abs() < 1.0e-3, "{integral}");
    }

    use super::*;
    use vd_terrain::home::{
        HOME_SYSTEM_AGE_YR, home_moon, home_moon_solve_words, home_solve_words,
    };

    /// ★ THE CONTROL (ruling B38 item 1): with every law in, the copy is the game's own solve, bit for bit — the state's
    /// ground, water, facies and report — on the home moon, dry and with the home planet's air and a sea; and a law
    /// taken out changes the world exactly where the moon's own facts let it act.
    #[test]
    #[ignore = "a bench reading on the wet moon (sets the accommodation switch): run alone, by name"]
    fn the_rivers_deposit_on_the_wet_moon() {
        let moon = home_moon();
        let wet = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        let cores =
            vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
        let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
        let land = |s: &Solved| s.state.z.iter().filter(|&&h| h > s.state.sea_z).count();
        let mean = |s: &Solved| {
            let l: Vec<f64> = s
                .state
                .z
                .iter()
                .filter(|&&h| h > s.state.sea_z)
                .map(|&h| f64::from(h - s.state.sea_z) / 16.0)
                .collect();
            l.iter().sum::<f64>() / l.len().max(1) as f64
        };
        let to_sea = |s: &Solved| {
            s.report
                .sweeps
                .iter()
                .map(|w| w.rock_to_sea as f64)
                .sum::<f64>()
                / 16.0
                / 1.0e9
        };
        let mut solved = Vec::new();
        // `VD_WET_MOON_ONLY=shelf` (or `deposit`, `today`) runs that one solve alone.
        let only = std::env::var("VD_WET_MOON_ONLY").unwrap_or_default();
        for (name, laws) in [
            ("the deposit", ACCOMMODATION_DEPOSIT),
            (
                "the deposit and the shelf",
                ACCOMMODATION_DEPOSIT | ACCOMMODATION_SHELF,
            ),
            ("today's solve", 0),
        ] {
            let key = match laws {
                0 => "today",
                ACCOMMODATION_DEPOSIT => "deposit",
                _ => "shelf",
            };
            if !only.is_empty() && only != key {
                continue;
            }
            ACCOMMODATION.store(laws, std::sync::atomic::Ordering::Relaxed);
            let started = std::time::Instant::now();
            let s = solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores)
                .expect("a copy");
            ACCOMMODATION.store(0, std::sync::atomic::Ordering::Relaxed);
            eprintln!(
                "WET MOON {name}: {:.1} s; land nodes {}, mean land height {:.0} m, the sea's level {:.0} m, the rock to the sea \
                 {:.3e} km³",
                started.elapsed().as_secs_f64(),
                land(&s),
                mean(&s),
                f64::from(s.state.sea_z) / 16.0,
                to_sea(&s)
            );
            solved.push(s);
        }
        if solved.len() < 3 {
            return;
        }
        let raised = solved[2]
            .state
            .z
            .iter()
            .zip(&solved[0].state.z)
            .filter(|&(&a, &b)| b > a)
            .count();
        eprintln!(
            "WET MOON nodes standing higher with the deposit than today: {raised} of {}",
            solved[0].state.z.len()
        );
    }

    #[test]
    fn the_control_is_the_games_own_solve() {
        let moon = home_moon();
        let wet = SolveWords {
            water_km3: 3_000_000,
            ..home_solve_words()
        };
        // Every solve on all the host's cores, as the shared test solves (ruling B74 item 2): the same bytes on any number.
        let cores =
            vd_terrain::par::Cores(std::thread::available_parallelism().map_or(1, usize::from));
        for words in [home_moon_solve_words(), wet] {
            let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
            let (state, facies, report, climate) =
                vd_terrain::solve::solve_full_shipped_on(&moon, &words, schedule, cores)
                    .expect("a solve");
            let copy = solve_copy_on(&moon, &words, schedule, &Laws::default(), true, cores)
                .expect("a copy");
            assert_eq!(copy.state.z, state.z);
            assert_eq!(copy.state.water_z, state.water_z);
            assert_eq!(copy.state.receiver, state.receiver);
            assert_eq!(copy.state.discharge, state.discharge);
            assert_eq!(copy.facies, facies);
            assert_eq!(copy.report, report);
            assert_eq!(copy.ledger.len(), schedule.times().len() - 1);
            // The ledger by plate and pass: a row a plate a pass, whose processes sum to the plate's totals.
            let plates = copy.by_plate.len();
            assert_eq!(copy.plate_passes.len(), copy.ledger.len() * plates);
            for (p, total) in copy.by_plate.iter().enumerate() {
                let mut sum = [0.0f64; 7];
                for r in copy
                    .plate_passes
                    .iter()
                    .filter(|r| usize::from(r.plate) == p)
                {
                    for (s, v) in sum.iter_mut().zip(r.process_m3) {
                        *s += v;
                    }
                }
                for (s, t) in sum.iter().zip(total) {
                    assert!(
                        (s - t).abs() <= 1e-6 * t.abs().max(1.0),
                        "plate {p}: {s} against {t}"
                    );
                }
            }
            assert_eq!(
                artifact_of(&words, &copy).digest(),
                Artifact::of(&state, &facies, &climate, words.water_km3 > 0).digest()
            );
        }
        // The water's paths or the craters' own time taken out moves the wet moon's ground; the landscape's time or the
        // wedge taken out moves nothing, because the moon is a stagnant lid — no ridge opens an ocean, so no belt rises
        // and no plate is reworked (every raise time is already the system's age).
        let schedule = Schedule::standard(HOME_SYSTEM_AGE_YR);
        let all =
            solve_copy_on(&moon, &wet, schedule, &Laws::default(), false, cores).expect("a copy");
        let out =
            |laws: Laws| solve_copy_on(&moon, &wet, schedule, &laws, false, cores).expect("a copy");
        let water = out(Laws {
            water_paths: false,
            ..Laws::default()
        });
        assert_ne!(water.state.z, all.state.z);
        let craters = out(Laws {
            craters_at_own_age: false,
            ..Laws::default()
        });
        assert_ne!(craters.state.z, all.state.z);
        let time = out(Laws {
            landscape_time: false,
            ..Laws::default()
        });
        assert_eq!(time.state.z, all.state.z);
        let wedge = out(Laws {
            wedge: false,
            ..Laws::default()
        });
        assert_eq!(wedge.state.z, all.state.z);
        assert!(all.belts.as_ref().is_some_and(|b| b.wedge.is_empty()));
        assert!(wedge.belts.is_none());
    }

    /// The front flank's constant is the critical taper's value at Taiwan's numbers, as a tangent, and the back flank's
    /// is the tangent of Taiwan's measured 6°.
    #[test]
    fn the_critical_taper_at_taiwan() {
        let a = critical_taper_rad(TAPER_MU, TAPER_MU_B, TAPER_LAMBDA, TAPER_BETA_RAD);
        assert!((a - 0.037_815).abs() < 1e-6, "{a}");
        assert!((a.tan() - vd_terrain::belts::PRO_TAPER_TAN).abs() < 1e-6);
        assert!((RETRO_TAPER_RAD.tan() - vd_terrain::belts::RETRO_TAPER_TAN).abs() < 1e-12);
    }
}
