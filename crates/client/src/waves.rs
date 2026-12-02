//! ★ THE SEA'S WAVES (slice S3; rulings B107, B110; `docs/investigation/2026-10-18/sea_waves_design.md`): plane waves in
//! the planet's own space. Each BAND of wavelengths (an octave) holds ONE 1D PROFILE (Jeschke et al. 2018, *Water Surface
//! Wavelets*) — a sum of its wavenumbers with phases from the world's seed, moving by the deep-water dispersion on the
//! universe's own clock — and SIXTEEN FIXED 3D DIRECTIONS, turned once for each band. A component is the profile read at
//! `x · d`, so it exists over the whole sphere with no chart and no seam; each place weighs the directions by its own
//! wind's spread and scales each band by its own spectrum (the shader's part). The waves are look only: no server reads
//! them, and every client builds the same ones from the same seed and the same clock.
//!
//! **Example.** The home planet's band 3 holds the waves 4–8 m long: 32 wavenumbers on a period of 256 m, 1 024 samples;
//! off the coast stand its profile is read along the directions that lie in the sea's plane there, and the 1.9 m/s breeze
//! weighs those that run with it.

use vd_core::glam::{DQuat, DVec3};

/// The bands, one octave each, from [`SHORTEST_M`].
pub const BANDS: usize = 10;
/// The shortest wave of the finest band, metres.
pub const SHORTEST_M: f64 = 0.5;
/// A band's profile's samples over its period.
pub const SAMPLES: usize = 1_024;
/// A band's period, in its longest waves: the wavenumbers of the octave are the period's harmonics 32 to 63.
pub const PERIOD_WAVES: usize = 32;
/// The fixed 3D directions of a band.
pub const DIRECTIONS: usize = 48;
/// The rows of a wave block (`[f32; 4]` each): the header, two rows per band, one row per band and kept direction (the
/// list padded to [`DIRECTIONS`]), the directions' weights four a row with their convergence's weights beside them, and
/// the profiles two samples a row (each sample's slope and convergence with their steps to the next, as half-float pairs);
/// then ★ THE WAVES' MOTION (slice S5): its header and each band's height and motion two samples a row, this frame's
/// and the frame before's ([`MOTION_ROWS`]).
pub const BLOCK_ROWS: usize = 1
    + 2 * BANDS
    + BANDS * DIRECTIONS
    + 2 * BANDS * DIRECTIONS / WALK
    + BANDS * SAMPLES / 2
    + MOTION_ROWS
    + RIVER_ROWS;
/// ★ THE RIVERS' STATIONARY WAVES (R3, ruling B346; `vd_terrain::fine::hydraulics::stationary_wavenumber`): a river's water draws
/// the waves that stand still on its current over its bed (Dolcetti et al. 2022 eq. 8), at its own wavenumber `k0`, in the
/// directions about its upstream by Dolcetti & García Nava 2019's spread `exp{b[cos(θ − π) − 1]}`, their height the named gravel
/// steepness. FIXED TO THE BED with no chart and no seam: each wave is a harmonic `k_n = 2πn/P` of [`RIVER_PERIOD_M`] along one of
/// [`RIVER_FIXED`] fixed 3D directions (the planet's frame, turned once from the seed), so ONE offset a direction — the eye's place
/// along it modulo the period, in f64 — serves every harmonic; a pixel blends the two harmonics about its `k0`, the variance kept.
pub const RIVER_PERIOD_M: f64 = 256.0;
/// The rivers' fixed directions (a Fibonacci sphere turned once).
pub const RIVER_FIXED: usize = 160;
/// The directions a frame hands the shader: those nearest the sea's plane at the eye, the nearest first, padded.
pub const RIVER_DIRECTIONS: usize = 32;
/// A direction is handed over while its part along the eye's radial stays under this share (its part in the plane over 0.97).
pub const RIVER_PLANE: f64 = 0.25;
/// Dolcetti & García Nava 2019's spread's `b` (their eq. 11; 1.0–1.9 measured, the mean 1.4).
pub const RIVER_SPREAD: f64 = 1.4;
/// The rivers' rows: the header (the period, the directions handed over, the spread, the steepness), then two rows a direction:
/// its render-space vector with the eye's offset along it in periods, and its seeded phase.
pub const RIVER_ROWS: usize = 1 + 2 * RIVER_DIRECTIONS;
/// ★ THE WAVES' MOTION ROWS (slice S5; rulings B128, B129): one header (the vertex's footprint per metre of its distance,
/// nought where no height is drawn), then each band's profile of the height `Σ a cos(k s + ψ)` and of the water's motion
/// along the direction `Σ a sin(k s + ψ)` two samples a row, at this frame's second and then at the frame before's.
pub const MOTION_ROWS: usize = 1 + BANDS * SAMPLES;
/// ★ THE VERTEX'S FOOTPRINT, in drawn pixels (slice S5): a vertex carries a wave by the fragment's filter
/// `exp(−(k·f)²/12)` over two of the drawn geometry's pixels (`ladder_view::pixel_rad`, about a cell where its rung hands
/// over, ruling B124), so a wave two cells long keeps under a fifth of its height and one eight cells long nine tenths —
/// by the distance alone, never the rung (B16): a finer rung's vertex and the coarser one under it move alike.
pub const VERTEX_FOOT_PIXELS: f64 = 2.0;
/// ★ THE LEAST MOTION DRAWN, in the screen's pixels (slice S5): a band moves a water vertex only while its motion
/// ([`MOTION_SIGMAS`] of its own height's `σ`) passes a quarter of the screen's pixel at the vertex's distance, fading in
/// to a half — under it the geometry moves under half a pixel, which shifts the shaded pattern under the pixel and draws
/// no shape; the slopes and the light still carry the band. MEASURED (2026-10-26, the windy sea 10 m over the water,
/// 7 m/s, the waves' clock held): with every band summed out to the longest band's footprint (about 300 km), three times
/// a frame, the frame 33.8 → 65.1 ms; the least motion at 1/16, 1/4, 1/2 and 1 pixel: 33.0, 28.6, 26.2 and 23.8 ms (no
/// height 20.1 ms); against 1/16 the quarter's picture past 2 levels on 10.7 % of its pixels and past 4 on 0.07 %, a
/// fine noise over the middle sea with no ring and no shape.
pub const MOTION_FLOOR_PIXELS: f64 = 1.0 / 4.0;
/// ★ A BAND'S MOTION IN ITS OWN `σ` (slice S5): three for the lift and three for the shift — a Gaussian sea passes three
/// `σ` at about one place in a thousand (the shader's constant of the same name).
pub const MOTION_SIGMAS: f64 = 6.0;
/// ★ THE REST OF A BAND'S SPREAD (ruling B157): a vertex sums a band's directions strongest first and stops once the ones
/// it has not read move it by under this share of the least motion drawn (their `σ` the band's over the spread's share
/// left; the shader's constant of the same name) — the fragment's slopes still read every one. MEASURED (the motion's
/// 64-bit test, 7 m/s, 300 points from 5 to 400 m): the worst motion dropped 0.114 of a pixel with every direction read,
/// 0.149 at a half, 0.248 at the whole floor (at the bound); a half keeps the floor's quarter pixel with room.
pub const MOTION_REST: f64 = 0.5;
/// ★ THE VERTEX'S VIEW OF THE WAVES' MOTION (slice S5): per metre of a vertex's distance, its footprint
/// ([`VERTEX_FOOT_PIXELS`] drawn pixels) and the least motion drawn ([`MOTION_FLOOR_PIXELS`] of the screen's pixel).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MotionView {
    /// The vertex's footprint per metre of its distance, radians.
    pub foot_per_m: f64,
    /// The least motion drawn per metre of its distance, radians.
    pub least_per_m: f64,
}
/// The directions the shader walks at once: their reads stand in flight together.
pub const WALK: usize = 4;
// The shader wraps a sample's index by a mask, and walks a list in whole steps of WALK.
const _: () = assert!(SAMPLES.is_power_of_two());
const _: () = assert!(DIRECTIONS.is_multiple_of(WALK));
/// ★ THE FULLY DEVELOPED SEA's peak (Pierson & Moskowitz 1964): `ω_p = 0.855 g / U` at the 10 m wind; the shader's own
/// constant of the same name reads the same number for the energy.
pub const WAVE_PEAK: f64 = 0.855;
/// ★ THE WHITECAPS' ONSET (slice S4, ruling B128): Callaghan, de Leeuw, Cohen & O'Dowd (2008) measured no whitecaps under a
/// 10 m wind of 3.70 m/s (Monahan & O'Muircheartaigh 1986: whitecapping negligible under 3–4 m/s). A sea sheet whose wind
/// passes it somewhere draws with the whitecaps' material; the shader's `whitecap_share` reads the same number.
pub const WHITECAP_ONSET_M_S: f64 = 3.70;
/// The share of a band's spread under which a direction is dropped from the band's list: it adds no visible slope.
pub const SPREAD_KEEP: f64 = 1e-3;
/// The seed's salt for the waves' phases and turns (an identity choice of the world, the same on every client).
const WAVE_SALT: u64 = 0x5741_5645_5300_0001;

/// ★ ONE BAND: its period, its wavenumbers' amplitudes (the saturation slope `k⁻³`, the profile's height variance one),
/// their seeded phases and their deep-water frequencies, and its turned directions.
#[derive(Clone, Debug, PartialEq)]
struct Band {
    period_m: f64,
    /// The profile's slope variance (and its convergence's, the same sum): `Σ a² k² / 2`.
    slope_var: f64,
    amp: Vec<f64>,
    phase: Vec<f64>,
    omega: Vec<f64>,
    dirs: [DVec3; DIRECTIONS],
}

/// ★ THE SEA'S WAVE BANDS of one body: its gravity and its ten bands.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveBands {
    g_m_s2: f64,
    bands: Vec<Band>,
    /// ★ The rivers' fixed directions (the planet's frame) and their seeded phases (R3, [`RIVER_FIXED`]).
    river: Vec<(DVec3, f64)>,
    /// The last call's second and motion rows (its bands' height and motion profiles), the frame before's for the next
    /// call.
    last_motion: Option<(f64, Vec<[f32; 4]>)>,
}

impl WaveBands {
    /// The bands of the body of `seed` under the gravity `g_m_s2`.
    #[must_use]
    pub fn new(seed: u64, g_m_s2: f64) -> WaveBands {
        let base = fibonacci_directions();
        let bands = (0..BANDS)
            .map(|b| {
                let mut rng = vd_seed::rng::SplitMix64::new(vd_seed::rng::child_seed(
                    seed, WAVE_SALT, b as u64,
                ));
                let period_m = PERIOD_WAVES as f64 * longest_m(b);
                let k = |j: usize| std::f64::consts::TAU * j as f64 / period_m;
                let js = PERIOD_WAVES..2 * PERIOD_WAVES;
                let amp = amplitudes(period_m);
                let slope_var = amp
                    .iter()
                    .zip(js.clone())
                    .map(|(a, j)| a * a * k(j) * k(j) / 2.0)
                    .sum();
                let phase = js
                    .clone()
                    .map(|_| rng.next_f64() * std::f64::consts::TAU)
                    .collect();
                let omega = js.map(|j| (g_m_s2 * k(j)).sqrt()).collect();
                let turn = uniform_turn(rng.next_f64(), rng.next_f64(), rng.next_f64());
                let dirs = base.map(|d| turn * d);
                Band {
                    period_m,
                    slope_var,
                    amp,
                    phase,
                    omega,
                    dirs,
                }
            })
            .collect();
        let mut rng = vd_seed::rng::SplitMix64::new(vd_seed::rng::child_seed(
            seed,
            WAVE_SALT,
            BANDS as u64 + 1,
        ));
        let turn = uniform_turn(rng.next_f64(), rng.next_f64(), rng.next_f64());
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let river = (0..RIVER_FIXED)
            .map(|i| {
                let z = 1.0 - (2 * i + 1) as f64 / RIVER_FIXED as f64;
                let r = (1.0 - z * z).sqrt();
                let a = golden * i as f64;
                (
                    turn * DVec3::new(r * a.cos(), r * a.sin(), z),
                    rng.next_f64() * std::f64::consts::TAU,
                )
            })
            .collect();
        WaveBands {
            g_m_s2,
            bands,
            river,
            last_motion: None,
        }
    }

    /// ★ THE RIVERS' ROWS (R3, [`RIVER_ROWS`]): the header, then for each fixed direction nearest the sea's plane at the eye (the
    /// eye's radial `up`) its vector turned into render space (`facing`) with the eye's place along it modulo [`RIVER_PERIOD_M`]
    /// in periods (f64, so the waves stand still on the planet as the eye moves), and its seeded phase.
    fn river_rows(&self, facing: DQuat, eye_planet: DVec3) -> Vec<[f32; 4]> {
        let up = eye_planet.normalize_or_zero();
        let mut near: Vec<&(DVec3, f64)> = self
            .river
            .iter()
            .filter(|(d, _)| d.dot(up).abs() < RIVER_PLANE)
            .collect();
        near.sort_by(|a, b| a.0.dot(up).abs().total_cmp(&b.0.dot(up).abs()));
        near.truncate(RIVER_DIRECTIONS);
        let mut rows = Vec::with_capacity(RIVER_ROWS);
        rows.push([
            RIVER_PERIOD_M as f32,
            near.len() as f32,
            RIVER_SPREAD as f32,
            vd_terrain::fine::hydraulics::STATIONARY_STEEPNESS as f32,
        ]);
        for k in 0..RIVER_DIRECTIONS {
            match near.get(k) {
                Some(&&(d, psi)) => {
                    let r = facing * d;
                    let offset = eye_planet.dot(d).rem_euclid(RIVER_PERIOD_M) / RIVER_PERIOD_M;
                    rows.push([r.x as f32, r.y as f32, r.z as f32, offset as f32]);
                    rows.push([psi as f32, 0.0, 0.0, 0.0]);
                }
                None => {
                    rows.push([0.0; 4]);
                    rows.push([0.0; 4]);
                }
            }
        }
        rows
    }

    /// ★ THE WAVE BLOCK's rows for the frame (the band table's, after the sun's row): the header (one, g, the bands,
    /// the samples); each band's period, its wavenumbers' ends and its shortest wave, then its list's length and its
    /// CONVERGENCE'S VARIANCE (below); each band's LIST of the directions its spread keeps under the wind over the eye
    /// (`wind_planet`, the planet's frame, m/s), the strongest first, ONE ROW each: the direction turned into this frame's
    /// render space (`facing`) over the band's period, and the eye's own place along it taken modulo the period in f64
    /// (`eye_planet`, the eye in the planet's frame), in periods — so a point's place in the profile is one dot product and
    /// one sum; each band's WEIGHTS, four a row in the list's order (nought past its end), each row followed by its
    /// CONVERGENCE'S WEIGHTS; and each band's profile at the universe's second `t_s`, TWO SAMPLES A ROW: each sample's slope
    /// and its convergence, each with its step to the next (the period wrapped), as half-float pairs in the row's words. The
    /// band's second row carries the logarithms of its wavenumbers' ends beside the list's length and the variance.
    ///
    /// ★ WHY HALF FLOATS (MEASURED 2026-10-24, slice S4): one sample a row in 32-bit floats doubled the profiles to 160 KB and
    /// the sea stand's main pass rose by 2.3 ms (three pairs back to back: 18.6 / 19.7 / 18.9 → 22.0 / 21.3 / 20.8 ms);
    /// half floats hold the profiles in the 80 KB the slope alone held, each value within a two-thousandth of itself.
    ///
    /// ★ THE CONVERGENCE (slice S4, ruling B128): as a wave passes, the water moves in orbits (linear theory: a wave
    /// `a cos(k·x − ωt)` carries the water `−k̂ a sin(k·x − ωt)` along the sea, Gerstner's motion in deep water), so the
    /// surface gathers under each crest and spreads under each trough. Its measure is the divergence of that motion, the
    /// Jacobian's linear part `J = 1 + ∇·D`: a direction `d` adds `−|d_t| Σ a k cos(k s + ψ)` at `s = x · d`, the profile's
    /// second channel weighed by the root of the direction's share times `|d_t|` (its part in the sea's plane, at the eye).
    /// Over many directions `J − 1` is Gaussian with the variance the band row carries (the profile's `Σ a² k² / 2` times
    /// `Σ share |d_t|²`), so the whitecaps' share the wind's law states sets the threshold under which the sea is white
    /// (Dupuy & Bruneton 2012).
    ///
    /// ★ WHY ONE ROW A DIRECTION AND A SAMPLE WITH ITS STEP (measured 2026-10-22, the speed work): every sea pixel reads
    /// its bands' lists and profiles, and four reads a direction (the direction, its share, two samples) cost the sea's
    /// pixels more than their arithmetic; one row and one pair halve the reads with the same numbers.
    ///
    /// ★ WHY THE PLACE IN PERIODS AND THE WEIGHTS APART (measured 2026-10-23, the speed step, part nine): the sea's pixels
    /// paid 0.33 ms a frame at the sea stand for each direction of every band (the main pass 21.0 ms with them all, 11.3 ms
    /// with a flat sea, 12.4 ms with the directions' loop alone taken out), far more than a direction's few dozen
    /// operations — each direction's two reads waited one after the other. The shader now walks [`WALK`] directions at
    /// once, their reads in flight together (the main pass 18.4–19.1 ms, the picture within two levels of 255 at 0.03 % of
    /// its pixels), and a padded direction (a nought row, a nought weight) adds nought where the old row's length divided
    /// nought by nought.
    ///
    /// ★ WHY THE SPREAD IS THE EYE'S (measured 2026-10-18): the spread read at every pixel cost every pixel 48 weights a
    /// band; the waves a pixel can show lie within a few kilometres of the eye, where the wind and the sea's plane do
    /// not change, so the spread is read once, under the eye, and each place keeps its own energy (its own wind's speed
    /// and depth, the shader's part).
    ///
    /// ★ THE WAVES' MOTION (slice S5; rulings B128, B129: the height and sharp crests near the eye, linear theory's orbital
    /// motion, no chop setting): with a [`MotionView`] the block ends with [`MOTION_ROWS`]: the header
    /// `[foot_per_m, least_per_m, the seconds since the last call's, 0]`, then each band's height and
    /// motion profiles two samples a row at `t_s`, then the same at the last call's second (the frame before's, for the
    /// motion prepass; this call's own on the first). In deep water's linear theory a component `a cos(k s + ψ)` carries
    /// the surface's particle `a cos(k s + ψ)` up and `−a sin(k s + ψ)` along its direction (Phillips 1977), so the shader
    /// moves each water vertex by the sum of both. `None`: the header nought, the profiles nought, nothing transformed.
    #[must_use]
    pub fn block_rows(
        &mut self,
        facing: DQuat,
        eye_planet: DVec3,
        t_s: f64,
        wind_planet: DVec3,
        view: Option<MotionView>,
    ) -> Vec<[f32; 4]> {
        let tau = std::f64::consts::TAU;
        let mut rows = Vec::with_capacity(BLOCK_ROWS);
        rows.push([1.0, self.g_m_s2 as f32, BANDS as f32, SAMPLES as f32]);
        let up = eye_planet.normalize_or_zero();
        let lists: Vec<Vec<(DVec3, f64)>> = self
            .bands
            .iter()
            .enumerate()
            .map(|(b, band)| self.spread(b, band, up, wind_planet))
            .collect();
        // Each kept direction's part in the sea's plane at the eye, `|d_t|`.
        let in_plane = |d: DVec3| (1.0 - d.dot(up) * d.dot(up)).max(0.0).sqrt();
        for (b, band) in self.bands.iter().enumerate() {
            rows.push([
                band.period_m as f32,
                (tau / longest_m(b)) as f32,
                (tau / shortest_m(b)) as f32,
                shortest_m(b) as f32,
            ]);
            let spread_in_plane: f64 = lists[b]
                .iter()
                .map(|&(d, share)| share * in_plane(d) * in_plane(d))
                .sum();
            rows.push([
                lists[b].len() as f32,
                (band.slope_var * spread_in_plane) as f32,
                (tau / longest_m(b)).ln() as f32,
                (tau / shortest_m(b)).ln() as f32,
            ]);
        }
        for (band, list) in self.bands.iter().zip(&lists) {
            for k in 0..DIRECTIONS {
                let Some(&(d, _)) = list.get(k) else {
                    rows.push([0.0; 4]);
                    continue;
                };
                let r = facing * d / band.period_m;
                let offset = eye_planet.dot(d).rem_euclid(band.period_m) / band.period_m;
                rows.push([r.x as f32, r.y as f32, r.z as f32, offset as f32]);
            }
        }
        for list in &lists {
            for k in (0..DIRECTIONS).step_by(WALK) {
                let weight = |j: usize, planar: bool| {
                    list.get(k + j).map_or(0.0, |&(d, share)| {
                        (share.sqrt() * if planar { in_plane(d) } else { 1.0 }) as f32
                    })
                };
                rows.push([
                    weight(0, false),
                    weight(1, false),
                    weight(2, false),
                    weight(3, false),
                ]);
                rows.push([
                    weight(0, true),
                    weight(1, true),
                    weight(2, true),
                    weight(3, true),
                ]);
            }
        }
        for band in &self.bands {
            let s = band.transform(t_s, Channel::Slope);
            let c = band.transform(t_s, Channel::Convergence);
            // One sample's two pairs: its slope with its step to the next, its convergence with its step, each the low and
            // high halves of one 32-bit word.
            let pairs = |n: usize| {
                let next = (n + 1) % SAMPLES;
                [
                    half_pair(s[n], s[next] - s[n]),
                    half_pair(c[n], c[next] - c[n]),
                ]
            };
            for n in (0..SAMPLES).step_by(2) {
                let ([a, b], [c2, d]) = (pairs(n), pairs(n + 1));
                rows.push([a, b, c2, d].map(f32::from_bits));
            }
        }
        match view {
            Some(view) => {
                let now = self.motion_rows(t_s);
                let (last_s, last) = self
                    .last_motion
                    .replace((t_s, now.clone()))
                    .unwrap_or_else(|| (t_s, now.clone()));
                rows.push([
                    view.foot_per_m as f32,
                    view.least_per_m as f32,
                    (t_s - last_s) as f32,
                    0.0,
                ]);
                rows.extend_from_slice(&now);
                rows.extend_from_slice(&last);
            }
            None => {
                self.last_motion = None;
                rows.resize(rows.len() + MOTION_ROWS, [0.0; 4]);
            }
        }
        rows.extend(self.river_rows(facing, eye_planet));
        rows
    }

    /// Each band's height and motion profiles at `t_s`, two samples a row: each sample's height and its motion, each with
    /// its step to the next (the period wrapped), as half-float pairs — the slope's and the convergence's own packing.
    fn motion_rows(&self, t_s: f64) -> Vec<[f32; 4]> {
        let mut rows = Vec::with_capacity(BANDS * SAMPLES / 2);
        for band in &self.bands {
            let h = band.transform(t_s, Channel::Height);
            let m = band.transform(t_s, Channel::Motion);
            let pairs = |n: usize| {
                let next = (n + 1) % SAMPLES;
                [
                    half_pair(h[n], h[next] - h[n]),
                    half_pair(m[n], m[next] - m[n]),
                ]
            };
            for n in (0..SAMPLES).step_by(2) {
                let ([a, b], [c, d]) = (pairs(n), pairs(n + 1));
                rows.push([a, b, c, d].map(f32::from_bits));
            }
        }
        rows
    }
}

impl WaveBands {
    /// ★ BAND `b`'s SPREAD over the sea's plane at the normal `n` under the wind `wind` (Hasselmann et al. 1980,
    /// `cos^{2s}(θ/2)`, the exponent `s` by the band's frequency over the peak's, at the fully developed sea's
    /// `U/c_p = 0.855`): each direction whose local wavelength stays within half an octave of the band's (`|d_t|² ≥ ½`,
    /// a smooth taper over a tenth), weighed by its angle to the wind; those under [`SPREAD_KEEP`] of the band dropped;
    /// the rest as shares of one, the strongest first. No wind: every kept direction alike.
    fn spread(&self, b: usize, band: &Band, n: DVec3, wind: DVec3) -> Vec<(DVec3, f64)> {
        let speed = wind.length();
        let to_wind = wind.normalize_or_zero();
        let tau = std::f64::consts::TAU;
        let k_m = (tau / longest_m(b) * tau / shortest_m(b)).sqrt();
        let omega_p = WAVE_PEAK * self.g_m_s2 / speed.max(1e-9);
        let ratio = (k_m * self.g_m_s2).sqrt() / omega_p;
        let s = if ratio < 1.0 {
            6.97 * ratio.powf(4.06)
        } else {
            9.77 * ratio.powf(-1.873)
        };
        let mut weighed: Vec<(DVec3, f64)> = band
            .dirs
            .iter()
            .filter_map(|&d| {
                let dt = d - d.dot(n) * n;
                let t2 = dt.length_squared();
                let taper = ((t2 - 0.5) / 0.1).clamp(0.0, 1.0);
                let lean = if speed > 1e-9 {
                    (0.5 + 0.5 * dt.dot(to_wind) / t2.sqrt()).powf(s)
                } else {
                    1.0
                };
                let w = lean * taper;
                (w > 0.0).then_some((d, w))
            })
            .collect();
        let all: f64 = weighed.iter().map(|(_, w)| w).sum();
        weighed.retain(|(_, w)| *w >= SPREAD_KEEP * all);
        weighed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let kept: f64 = weighed.iter().map(|(_, w)| w).sum();
        weighed.into_iter().map(|(d, w)| (d, w / kept)).collect()
    }
}

impl Band {
    /// The profile at the universe's second `t_s`: its height (variance one) and its slope along `s`, per sample — the
    /// two inverse transforms of the band's wavenumbers, each phase `φ − ω t` taken modulo a turn in f64.
    #[cfg(test)]
    fn profile(&self, t_s: f64) -> (Vec<f64>, Vec<f64>) {
        (
            self.transform(t_s, Channel::Height),
            self.transform(t_s, Channel::Slope),
        )
    }

    /// The inverse transform of the band's wavenumbers at the universe's second `t_s` for one [`Channel`] along `s`, each
    /// phase `φ − ω t` taken modulo a turn in f64. The height and the motion are transformed only for the waves' motion
    /// rows (slice S5), the slope and the convergence for every block.
    fn transform(&self, t_s: f64, channel: Channel) -> Vec<f64> {
        let tau = std::f64::consts::TAU;
        let (mut re, mut im) = (vec![0.0; SAMPLES], vec![0.0; SAMPLES]);
        for (m, ((a, p), w)) in self
            .amp
            .iter()
            .zip(&self.phase)
            .zip(&self.omega)
            .enumerate()
        {
            let j = PERIOD_WAVES + m;
            let psi = (p - (w * t_s).rem_euclid(tau)).rem_euclid(tau);
            let k = tau * j as f64 / self.period_m;
            let (c, s) = (a * psi.cos(), a * psi.sin());
            (re[j], im[j]) = match channel {
                Channel::Height => (c, s),
                // The slope's coefficient: i·k times the height's.
                Channel::Slope => (-k * s, k * c),
                // The convergence's: −k times the height's (the orbital motion `−a sin` along the direction, its
                // derivative `−a k cos`).
                Channel::Convergence => (-k * c, -k * s),
                // The motion's `a sin(k s + ψ)`: −i times the height's.
                Channel::Motion => (s, -c),
            };
        }
        inverse_dft(&mut re, &mut im);
        re
    }
}

/// ★ A PROFILE'S CHANNELS along `s`: the height `Σ a cos(k s + ψ)`, its slope `−Σ a k sin(k s + ψ)`, the
/// convergence of the water's orbital motion `−Σ a k cos(k s + ψ)` (the derivative of the motion `−Σ a sin(k s + ψ)`), and
/// the motion's own profile `Σ a sin(k s + ψ)` (slice S5; the shader moves the water by its negative).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channel {
    Height,
    Slope,
    Convergence,
    Motion,
}

/// ★ TWO HALF FLOATS IN ONE WORD (the shader's `unpack2x16float`): `low` in the low sixteen bits, `high` in the high.
fn half_pair(low: f64, high: f64) -> u32 {
    u32::from(half_bits(low as f32)) | (u32::from(half_bits(high as f32)) << 16)
}

/// ★ A FLOAT AS A HALF FLOAT's bits (IEEE 754 binary16), rounded to the nearest, ties to even; past the half's range an
/// infinity, under it a signed nought (the profiles' values stand far inside it).
fn half_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x007f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00 | u16::from(mantissa != 0) << 9;
    }
    let e = exponent - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    // The bits kept and the remainder rounded: a normal half drops 13 of the mantissa's bits, a subnormal more.
    let (kept, shift) = if e > 0 {
        ((e as u32) << 10 | mantissa >> 13, 13)
    } else if e >= -10 {
        let shift = (14 - e) as u32;
        ((mantissa | 0x0080_0000) >> shift, shift)
    } else {
        return sign;
    };
    let full = if e > 0 {
        mantissa
    } else {
        mantissa | 0x0080_0000
    };
    let rest = full & ((1 << shift) - 1);
    let half_way = 1 << (shift - 1);
    let up = rest > half_way || (rest == half_way && kept & 1 == 1);
    sign | (kept + u32::from(up)) as u16
}

/// The longest wave of band `b`, metres.
#[must_use]
pub fn longest_m(b: usize) -> f64 {
    2.0 * shortest_m(b)
}

/// The shortest wave of band `b`, metres.
#[must_use]
pub fn shortest_m(b: usize) -> f64 {
    SHORTEST_M * f64::from(1u32 << b)
}

/// The wavenumbers' amplitudes of a band over its period `period_m`: the saturation slope `k⁻³` (amplitudes `k^-1.5`),
/// scaled so the profile's height variance is one.
fn amplitudes(period_m: f64) -> Vec<f64> {
    let k = |j: usize| std::f64::consts::TAU * j as f64 / period_m;
    let raw: Vec<f64> = (PERIOD_WAVES..2 * PERIOD_WAVES)
        .map(|j| k(j).powf(-1.5))
        .collect();
    let norm = (raw.iter().map(|a| a * a / 2.0).sum::<f64>()).sqrt();
    raw.iter().map(|a| a / norm).collect()
}

/// ★ PIERSON & MOSKOWITZ'S SPECTRUM (1964): Phillips's saturation constant and the peak's form, the shader's `WAVE_ALPHA`
/// and `WAVE_BETA`.
const PM_ALPHA: f64 = 0.0081;
const PM_BETA: f64 = 1.25;

/// ★ THE DEEP SEA'S HEIGHT `σ` on a body of gravity `g_m_s2` under a wind of `speed_m_s` (Pierson & Moskowitz's closed
/// integral over every wavenumber, `σ² = α / (4 β k_p²)`; Hs = 4σ): the most any band's own `σ` or their sum reaches,
/// since each band's variance is a part of the integral (the shallow factor and the footprint's filter at most one).
#[must_use]
pub fn sea_sigma_m(g_m_s2: f64, speed_m_s: f64) -> f64 {
    if speed_m_s < 0.1 {
        return 0.0;
    }
    let omega_p = WAVE_PEAK * g_m_s2 / speed_m_s;
    let kp2 = (omega_p * omega_p / g_m_s2).powi(2);
    (PM_ALPHA / (4.0 * PM_BETA * kp2)).sqrt()
}

/// ★ THE WAVES' MOTION AT A WATER VERTEX, as drawn (slice S5): [`MOTION_SIGMAS`] of the deep sea's `σ` — what the thinning
/// compares with its tolerance (`crate::chunks`): a sheet vertex the waves move by more than the fold's own tolerance stays.
#[must_use]
pub fn sea_motion_m(g_m_s2: f64, speed_m_s: f64) -> f64 {
    MOTION_SIGMAS * sea_sigma_m(g_m_s2, speed_m_s)
}

/// ★ THE FARTHEST THE WAVES MOVE A WATER VERTEX (slice S5) on a body of gravity `g_m_s2` under a wind of at most
/// `speed_m_s`, metres along any axis: the shader's `sea_motion` bounded term by term — each band's deep-water variance (the
/// shallow factor, the footprint's filter and the breaking hold each at most one), its profile's farthest reach (the sum of
/// its wavenumbers' amplitudes, the height's and the motion's alike), a list of root shares summing to at most
/// `√DIRECTIONS`, the lift and the shift together. A sea sheet's box grows by it, so the engine culls no piece whose moved
/// vertex stands in view.
#[must_use]
pub fn motion_reach_m(g_m_s2: f64, speed_m_s: f64) -> f64 {
    if speed_m_s < 0.1 {
        return 0.0;
    }
    let tau = std::f64::consts::TAU;
    let omega_p = WAVE_PEAK * g_m_s2 / speed_m_s;
    let kp2 = (omega_p * omega_p / g_m_s2).powi(2);
    let reach: f64 = (0..BANDS)
        .map(|b| {
            let (k1, k2) = (tau / longest_m(b), tau / shortest_m(b));
            let e = PM_ALPHA / (4.0 * PM_BETA * kp2)
                * ((-PM_BETA * kp2 / (k2 * k2)).exp() - (-PM_BETA * kp2 / (k1 * k1)).exp());
            let farthest: f64 = amplitudes(PERIOD_WAVES as f64 * longest_m(b))
                .iter()
                .map(|a| a.abs())
                .sum();
            e.sqrt() * farthest
        })
        .sum();
    2.0 * (DIRECTIONS as f64).sqrt() * reach
}

/// ★ SIXTEEN DIRECTIONS EVENLY OVER THE SPHERE: the spherical Fibonacci set (`z` in even steps, the longitude by the
/// golden angle).
fn fibonacci_directions() -> [DVec3; DIRECTIONS] {
    let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
    std::array::from_fn(|i| {
        let z = 1.0 - (2 * i + 1) as f64 / DIRECTIONS as f64;
        let r = (1.0 - z * z).sqrt();
        let a = golden * i as f64;
        DVec3::new(r * a.cos(), r * a.sin(), z)
    })
}

/// ★ A UNIFORM TURN from three uniform numbers in [0, 1) (Shoemake 1992).
fn uniform_turn(u1: f64, u2: f64, u3: f64) -> DQuat {
    let tau = std::f64::consts::TAU;
    let (a, b) = ((1.0 - u1).sqrt(), u1.sqrt());
    DQuat::from_xyzw(
        a * (tau * u2).sin(),
        a * (tau * u2).cos(),
        b * (tau * u3).sin(),
        b * (tau * u3).cos(),
    )
    .normalize()
}

/// ★ THE INVERSE TRANSFORM in place, `x_n = Σ_j X_j e^{+2πi jn/N}` (no scale), radix 2 with the bit-reversed order; `N`
/// a power of two, at most [`SAMPLES`].
fn inverse_dft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let table = twiddles();
    let mut len = 2;
    while len <= n {
        let level = &table[len / 2 - 1..len - 1];
        for start in (0..n).step_by(len) {
            for (k, &(wr, wi)) in level.iter().enumerate() {
                let (a, b) = (start + k, start + k + len / 2);
                let tr = re[b] * wr - im[b] * wi;
                let ti = re[b] * wi + im[b] * wr;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

/// ★ THE TRANSFORM'S TURNS, worked once (the speed work, 2026-10-22): for each stage's length `L` = 2, 4, …, [`SAMPLES`] the
/// turns `(cos, sin)(2π k / L)` for `k < L/2`, the stage's at `L/2 − 1`, each the very expression the stage read before
/// (so the same bits). MEASURED before: the wave block worked them inside every butterfly, 100 000 a frame on the main
/// thread.
fn twiddles() -> &'static [(f64, f64)] {
    static TABLE: std::sync::OnceLock<Vec<(f64, f64)>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = Vec::with_capacity(SAMPLES);
        let mut len = 2;
        while len <= SAMPLES {
            let step = std::f64::consts::TAU / len as f64;
            for k in 0..len / 2 {
                table.push(((step * k as f64).cos(), (step * k as f64).sin()));
            }
            len <<= 1;
        }
        table
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// ★ THE TABLE'S TURNS ARE THE STAGE'S OWN (the speed work, 2026-10-22): the transform with the turns read from the
    /// table gives the very bits of the one that worked each turn in its butterfly, at the block's length.
    #[test]
    fn the_tables_turns_give_the_same_bits() {
        let n = SAMPLES;
        let input = |i: usize| ((i as f64 * 0.37).sin() * 3.0, (i as f64 * 1.3).cos());
        let (mut re, mut im): (Vec<f64>, Vec<f64>) = (0..n).map(input).unzip();
        let (mut want_re, mut want_im) = (re.clone(), im.clone());
        // The transform as it stood: each turn worked in its butterfly.
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if j > i {
                want_re.swap(i, j);
                want_im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let step = std::f64::consts::TAU / len as f64;
            for start in (0..n).step_by(len) {
                for k in 0..len / 2 {
                    let (wr, wi) = ((step * k as f64).cos(), (step * k as f64).sin());
                    let (a, b) = (start + k, start + k + len / 2);
                    let tr = want_re[b] * wr - want_im[b] * wi;
                    let ti = want_re[b] * wi + want_im[b] * wr;
                    want_re[b] = want_re[a] - tr;
                    want_im[b] = want_im[a] - ti;
                    want_re[a] += tr;
                    want_im[a] += ti;
                }
            }
            len <<= 1;
        }
        inverse_dft(&mut re, &mut im);
        assert_eq!(re, want_re);
        assert_eq!(im, want_im);
    }

    /// ★ THE TRANSFORM IS THE SUM: the inverse transform of a few wavenumbers equals their direct sum at every sample.
    #[test]
    fn the_transform_is_the_direct_sum() {
        let n = 64;
        let (mut re, mut im) = (vec![0.0; n], vec![0.0; n]);
        re[3] = 0.5;
        im[3] = -0.25;
        re[10] = 1.0;
        let direct = |x: usize| {
            let tau = std::f64::consts::TAU;
            let a = tau * (3 * x) as f64 / n as f64;
            let b = tau * (10 * x) as f64 / n as f64;
            0.5 * a.cos() + 0.25 * a.sin() + b.cos()
        };
        inverse_dft(&mut re, &mut im);
        for (x, v) in re.iter().enumerate() {
            assert!((v - direct(x)).abs() < 1e-12, "{x}: {v} {}", direct(x));
        }
    }

    /// ★ A PROFILE HAS HEIGHT VARIANCE ONE and the slope its wavenumbers carry, and it moves with the time: the same
    /// world and time give the same bytes, another time other ones.
    #[test]
    fn a_profile_has_variance_one_and_moves_with_the_time() {
        let waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let band = &waves.bands[3];
        let (h, s) = band.profile(1_000.0);
        let var = h.iter().map(|v| v * v).sum::<f64>() / SAMPLES as f64;
        assert!((var - 1.0).abs() < 1e-9, "{var}");
        let k_lo = std::f64::consts::TAU / longest_m(3);
        let k_hi = std::f64::consts::TAU / shortest_m(3);
        let slope_var = s.iter().map(|v| v * v).sum::<f64>() / SAMPLES as f64;
        assert!(
            slope_var > k_lo * k_lo && slope_var < k_hi * k_hi,
            "{slope_var}"
        );
        assert_eq!(band.profile(1_000.0), (h.clone(), s));
        assert_ne!(band.profile(1_001.0).0, h);
        assert_eq!(WaveBands::new(4_030_111_653_607_004_909, 9.81), waves);
        assert_ne!(WaveBands::new(1, 9.81).bands[3].phase, band.phase);
    }

    /// ★ THE BLOCK: its rows in order — the header, the bands, the directions turned into render space over the period
    /// with the eye's place along each in periods, the weights four a row, the profiles.
    #[test]
    fn the_block_holds_the_header_the_bands_the_directions_and_the_profiles() {
        let mut waves = WaveBands::new(7, 9.81);
        let facing = DQuat::from_rotation_z(0.3);
        let eye = DVec3::new(6.0e6, -1.0e6, 2.0e6);
        let up = eye.normalize();
        let wind = DVec3::Z.cross(up).normalize() * 7.0;
        let rows = waves.block_rows(facing, eye, 12.5, wind, None);
        assert_eq!(rows.len(), BLOCK_ROWS);
        assert_eq!(rows[0], [1.0, 9.81, BANDS as f32, SAMPLES as f32]);
        assert_eq!(rows[1][3], SHORTEST_M as f32);
        assert_eq!(rows[1][0], (PERIOD_WAVES as f64 * 1.0) as f32);
        // The first band's list: its strongest direction first, turned, over the period, with the eye's place along it
        // in periods; its row beside the band's carries the list's length and the convergence's variance.
        let list = waves.spread(0, &waves.bands[0], up, wind);
        assert_eq!(rows[2][0], list.len() as f32);
        let planar = |d: DVec3| (1.0 - d.dot(up) * d.dot(up)).sqrt();
        let spread_in_plane: f64 = list.iter().map(|&(d, w)| w * planar(d) * planar(d)).sum();
        assert_eq!(
            rows[2][1],
            (waves.bands[0].slope_var * spread_in_plane) as f32
        );
        let (d, share) = list[0];
        let period = waves.bands[0].period_m;
        let r = facing * d / period;
        let row = rows[1 + 2 * BANDS];
        assert_eq!(
            [row[0], row[1], row[2]],
            [r.x as f32, r.y as f32, r.z as f32]
        );
        assert_eq!(row[3], (eye.dot(d).rem_euclid(period) / period) as f32);
        // The list padded with nought rows past its length.
        assert_eq!(rows[1 + 2 * BANDS + list.len()], [0.0; 4]);
        // The weights, four a row: the roots of the shares in the list's order, nought past the list's end; each row
        // followed by the convergence's, the same roots times each direction's part in the sea's plane.
        let weights = 1 + 2 * BANDS + BANDS * DIRECTIONS;
        assert_eq!(rows[weights][0], share.sqrt() as f32);
        assert_eq!(rows[weights][1], list[1].1.sqrt() as f32);
        assert_eq!(rows[weights + 1][0], (share.sqrt() * planar(d)) as f32);
        assert!(list.len() <= DIRECTIONS - WALK, "{}", list.len());
        assert_eq!(rows[weights + 2 * DIRECTIONS / WALK - 2], [0.0; 4]);
        assert_eq!(rows[weights + 2 * DIRECTIONS / WALK - 1], [0.0; 4]);
        // Two samples a row: each sample's slope and convergence with their steps to the next as half-float pairs; the
        // last step wraps to the first sample; each value within a two-thousandth of itself.
        let s = waves.bands[0].transform(12.5, Channel::Slope);
        let c = waves.bands[0].transform(12.5, Channel::Convergence);
        let profiles = weights + 2 * BANDS * DIRECTIONS / WALK;
        assert_eq!(
            rows[profiles].map(f32::to_bits),
            [
                half_pair(s[0], s[1] - s[0]),
                half_pair(c[0], c[1] - c[0]),
                half_pair(s[1], s[2] - s[1]),
                half_pair(c[1], c[2] - c[1]),
            ]
        );
        let last = profile_sample(&rows, profiles, 0, SAMPLES - 1);
        assert_eq!(
            last[1],
            half_value(half_bits((s[0] - s[SAMPLES - 1]) as f32))
        );
        assert_eq!(
            last[3],
            half_value(half_bits((c[0] - c[SAMPLES - 1]) as f32))
        );
        for n in 0..SAMPLES {
            let q = profile_sample(&rows, profiles, 0, n);
            for (got, want) in [(q[0], s[n]), (q[2], c[n])] {
                assert!(
                    (f64::from(got) - want).abs() <= want.abs() / 2048.0 + 1e-7,
                    "{n}: {got} {want}"
                );
            }
        }
        // The convergence carries the slope's variance: the same amplitudes and wavenumbers, a quarter turn apart.
        let var = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>() / SAMPLES as f64;
        assert!((var(&c) - waves.bands[0].slope_var).abs() < 1e-9 * waves.bands[0].slope_var);
        assert!((var(&s) - waves.bands[0].slope_var).abs() < 1e-9 * waves.bands[0].slope_var);
    }

    /// ★ THE DIRECTIONS cover the sphere evenly (unit length, their mean near the centre), and a turn keeps their length.
    #[test]
    fn the_directions_are_even_and_a_turn_keeps_them_unit() {
        let dirs = fibonacci_directions();
        let mean = dirs.iter().fold(DVec3::ZERO, |a, d| a + *d) / DIRECTIONS as f64;
        assert!(mean.length() < 0.1, "{mean}");
        let turn = uniform_turn(0.2, 0.7, 0.4);
        for d in dirs {
            assert!((d.length() - 1.0).abs() < 1e-12);
            assert!(((turn * d).length() - 1.0).abs() < 1e-12);
        }
    }

    /// ★ THE SPREAD UNDER THE EYE: the kept directions lie in the sea's plane, lean with the wind, their shares sum to
    /// one, the strongest first; with no wind every kept direction weighs alike or less (the taper).
    #[test]
    fn the_spread_keeps_the_directions_in_the_plane_that_run_with_the_wind() {
        let waves = WaveBands::new(11, 9.81);
        let n = DVec3::new(0.3, -0.2, 0.93).normalize();
        let wind = DVec3::Z.cross(n).normalize() * 8.0;
        for b in 0..BANDS {
            let list = waves.spread(b, &waves.bands[b], n, wind);
            assert!(!list.is_empty(), "band {b}");
            let sum: f64 = list.iter().map(|(_, w)| w).sum();
            assert!((sum - 1.0).abs() < 1e-12, "band {b}: {sum}");
            assert!(list.windows(2).all(|p| p[0].1 >= p[1].1));
            for (d, _) in &list {
                assert!(
                    d.dot(n).abs() <= 0.5_f64.sqrt() + 1e-9,
                    "band {b}: off the plane"
                );
            }
            assert!(
                list[0].0.dot(wind) > 0.0,
                "band {b}: the strongest runs with the wind"
            );
        }
        let still = waves.spread(4, &waves.bands[4], n, DVec3::ZERO);
        assert!(still.iter().all(|(_, w)| *w <= still[0].1));
    }

    /// The spectrum's height variance in band `b` of the block `rows` over deep water under the wind `speed` (the shader's
    /// `sea_waves`: Pierson & Moskowitz's closed integral over the band's wavenumbers).
    fn band_energy(rows: &[[f32; 4]], b: usize, speed: f64) -> f64 {
        let omega_p = WAVE_PEAK * 9.81 / speed;
        let kp2 = (omega_p * omega_p / 9.81).powi(2);
        let (k1, k2) = (f64::from(rows[1 + 2 * b][1]), f64::from(rows[1 + 2 * b][2]));
        PM_ALPHA / (4.0 * PM_BETA * kp2)
            * ((-PM_BETA * kp2 / (k2 * k2)).exp() - (-PM_BETA * kp2 / (k1 * k1)).exp())
    }

    /// ★ THE BLOCK DRAWS THE 64-BIT SEA (the speed step, part nine; slice S4): the shader's sum over the block's rows (the
    /// direction over the period with the eye's place in periods, four directions a step, the weights and the convergence's
    /// weights apart, two half-float samples a row; the band weighed by its energy and the pixel's filter at a footprint of a
    /// milliradian) in 32 bits, at points from 20 m to 4 km round the eye, against the same sum in 64 bits: the normal within
    /// a milliradian, the convergence within a thousandth.
    #[test]
    fn the_block_draws_the_64_bit_sea() {
        use vd_core::glam::Vec3;
        let mut waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let n = eye.normalize();
        let east = DVec3::Z.cross(n).normalize();
        let north = n.cross(east);
        let speed = 6.0;
        let rows = waves.block_rows(DQuat::IDENTITY, eye, 3_600.0, east * speed, None);
        let lists = 1 + 2 * BANDS;
        let weights = lists + BANDS * DIRECTIONS;
        let profiles = weights + 2 * BANDS * DIRECTIONS / WALK;
        let samples = SAMPLES as u32;
        let fract = |x: f32| x - x.floor();
        let lists_of: Vec<Vec<(DVec3, f64)>> = (0..BANDS)
            .map(|b| waves.spread(b, &waves.bands[b], n, east * speed))
            .collect();
        let (mut worst_normal, mut worst_convergence) = (0.0f64, 0.0f64);
        for k in 0..400 {
            let a = k as f64 * 2.399_963;
            let r = 20.0 + 4_000.0 * (k as f64 * 0.618_034).fract();
            let p64 = (east * a.cos() + north * a.sin()) * r;
            let (p, nf) = (p64.as_vec3(), n.as_vec3());
            let foot = r * 1e-3;
            let (mut grad, mut conv) = (Vec3::ZERO, 0.0f32);
            let (mut exact, mut exact_conv) = (DVec3::ZERO, 0.0f64);
            for b in 0..BANDS {
                let e = band_energy(&rows, b, speed);
                let km = (f64::from(rows[1 + 2 * b][1]) * f64::from(rows[1 + 2 * b][2])).sqrt();
                let h2 = (-(km * foot) * (km * foot) / 12.0).exp();
                if e < 1e-8 || h2 < 1e-4 {
                    continue;
                }
                let c = (h2 * e).sqrt();
                let period = rows[1 + 2 * b][0];
                let count = rows[2 + 2 * b][0] as usize;
                assert_eq!(count, lists_of[b].len());
                let sample = |i: u32| profile_sample(&rows, profiles, b, i as usize);
                let read = |x: f32| {
                    let q = sample((x as u32) & (samples - 1));
                    (q[0] + fract(x) * q[1], q[2] + fract(x) * q[3])
                };
                // The shader's walk: four directions a step, the weights and the convergence's weights apart.
                let (mut band_grad, mut band_conv) = (Vec3::ZERO, 0.0f32);
                for i in (0..count).step_by(WALK) {
                    let w = rows[weights + b * 2 * DIRECTIONS / WALK + 2 * (i / WALK)];
                    let wc = rows[weights + b * 2 * DIRECTIONS / WALK + 2 * (i / WALK) + 1];
                    for j in 0..WALK {
                        let row = rows[lists + b * DIRECTIONS + i + j];
                        let dd = Vec3::new(row[0], row[1], row[2]);
                        let (sl, cv) = read(fract(p.dot(dd) + row[3]) * samples as f32);
                        band_grad += (w[j] * sl) * dd;
                        band_conv += wc[j] * cv;
                    }
                }
                grad += (c as f32 * period) * band_grad;
                conv += c as f32 * band_conv;
                // The same sum in 64 bits.
                for &(d, share) in &lists_of[b] {
                    let offset = eye.dot(d).rem_euclid(f64::from(period));
                    let x = ((p64.dot(d) + offset) / f64::from(period)).rem_euclid(1.0)
                        * f64::from(samples);
                    let i0 = (x.floor() as u32) % samples;
                    let (q0, q1) = (sample(i0), sample((i0 + 1) % samples));
                    let at = |m: usize| {
                        f64::from(q0[m]) + (f64::from(q1[m]) - f64::from(q0[m])) * x.fract()
                    };
                    let dt = d - d.dot(n) * n;
                    exact += c * share.sqrt() * at(0) * dt;
                    exact_conv += c * share.sqrt() * dt.length() * at(2);
                }
            }
            grad -= grad.dot(nf) * nf;
            let truth = (n - exact).normalize();
            let angle = (nf - grad).normalize().as_dvec3().angle_between(truth);
            worst_normal = worst_normal.max(angle);
            worst_convergence = worst_convergence.max((f64::from(conv) - exact_conv).abs());
        }
        assert!(
            worst_normal < 1e-3,
            "the normal stands {worst_normal} rad from the 64-bit sum"
        );
        assert!(
            worst_convergence < 1e-3,
            "the convergence stands {worst_convergence} from the 64-bit sum"
        );
    }

    /// ★ THE WAVES' MOTION DRAWS THE 64-BIT SEA (slice S5): the vertex stage's sum (`sea_motion`, both shader files) over the
    /// motion rows in 32 bits — four directions a step, each height up the radial and each motion along its direction turned
    /// back by the period and laid into the sea's plane, each band under the vertex's footprint (two drawn pixels of a
    /// thousandth of a radian each at the vertex's distance) — at points from 5 to 400 m round the eye under a 7 m/s wind,
    /// against the direct 64-bit sum of every component (`a cos(k s + ψ)` up, `−a sin(k s + ψ)` along): within a twentieth
    /// of the sea's own height `σ` (the profiles' 1 024 samples and half floats). Nought at the waterline (depth nought, the
    /// breaking depth's hold) and nought past the footprint that keeps the longest band. ★ THE LEAST MOTION DRAWN (a
    /// quarter of the reference pixel at the vertex; a whole band, and from ruling B157 the rest of a band's spread past its
    /// strongest directions): what it drops stays under a quarter of that pixel, and past the
    /// distance where the whole sea's motion falls under it the vertex stands still; the deep sea's `σ` (the closed integral)
    /// holds the bands' own variances within a twentieth.
    #[test]
    fn the_waves_motion_draws_the_64_bit_sea() {
        use vd_core::glam::Vec3;
        let mut waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let n = eye.normalize();
        let east = DVec3::Z.cross(n).normalize();
        let north = n.cross(east);
        let speed = 7.0;
        let t = 3_600.0;
        let foot_per_m = 2e-3;
        let pixel = crate::ladder_view::reference_pixel_rad();
        let mut rows_at = |least_per_m: f64| {
            waves.block_rows(
                DQuat::IDENTITY,
                eye,
                t,
                east * speed,
                Some(MotionView {
                    foot_per_m,
                    least_per_m,
                }),
            )
        };
        // Every motion drawn, and the least motion an eye sees.
        let rows = rows_at(1e-12);
        let seen_rows = rows_at(pixel * MOTION_FLOOR_PIXELS);
        let lists = 1 + 2 * BANDS;
        let weights = lists + BANDS * DIRECTIONS;
        let profiles = weights + 2 * BANDS * DIRECTIONS / WALK;
        let motion = profiles + BANDS * SAMPLES / 2;
        assert_eq!(motion, BLOCK_ROWS - MOTION_ROWS - RIVER_ROWS);
        let samples = SAMPLES as u32;
        let fract = |x: f32| x - x.floor();
        let lists_of: Vec<Vec<(DVec3, f64)>> = (0..BANDS)
            .map(|b| waves.spread(b, &waves.bands[b], n, east * speed))
            .collect();
        let tau = std::f64::consts::TAU;
        // The shader's sum in 32 bits over the block `rows` at a rest place `p` over `depth` metres, `dist` metres from the
        // eye.
        let sum = |rows: &[[f32; 4]], p: Vec3, depth: f64, dist: f64| {
            let foot = dist * f64::from(rows[motion][0]);
            let least = (dist * f64::from(rows[motion][1])).max(1e-6);
            if MOTION_SIGMAS * sea_sigma_m(9.81, speed) <= least {
                return Vec3::ZERO;
            }
            let nf = n.as_vec3();
            let (mut lift, mut shift, mut total) = (0.0f32, Vec3::ZERO, 0.0f64);
            for b in 0..BANDS {
                let e = band_energy(rows, b, speed);
                total += e;
                let km = (f64::from(rows[1 + 2 * b][1]) * f64::from(rows[1 + 2 * b][2])).sqrt();
                let h2 = (-(km * foot) * (km * foot) / 12.0).exp();
                let a = (h2 * e).sqrt();
                let seen = (MOTION_SIGMAS * a / least - 1.0).clamp(0.0, 1.0);
                if e < 1e-8 || h2 < 1e-4 || seen <= 0.0 {
                    continue;
                }
                let c = (a * seen) as f32;
                let period = rows[1 + 2 * b][0];
                let count = rows[2 + 2 * b][0] as usize;
                let read = |x: f32| {
                    let q =
                        profile_sample(rows, motion + 1, b, (x as u32 & (samples - 1)) as usize);
                    (q[0] + fract(x) * q[1], q[2] + fract(x) * q[3])
                };
                let (mut band_lift, mut band_shift, mut spread) = (0.0f32, Vec3::ZERO, 0.0f64);
                for i in (0..count).step_by(WALK) {
                    let w = rows[weights + b * 2 * DIRECTIONS / WALK + 2 * (i / WALK)];
                    for j in 0..WALK {
                        let row = rows[lists + b * DIRECTIONS + i + j];
                        let dd = Vec3::new(row[0], row[1], row[2]);
                        let (h, m) = read(fract(p.dot(dd) + row[3]) * samples as f32);
                        band_lift += w[j] * h;
                        band_shift += (w[j] * m) * dd;
                        spread += f64::from(w[j] * w[j]);
                    }
                    // The rest of the spread under the least motion drawn: the shader stops there.
                    if MOTION_SIGMAS * a * (1.0 - spread).max(0.0).sqrt() <= MOTION_REST * least {
                        break;
                    }
                }
                lift += c * band_lift;
                shift -= (c * period) * band_shift;
            }
            shift -= shift.dot(nf) * nf;
            let hold = (0.78 * depth.max(0.0) / (4.0 * total.sqrt()).max(1e-6)).min(1.0) as f32;
            (lift * nf + shift) * hold
        };
        // The direct sum in 64 bits, deep water.
        let exact = |p: DVec3, dist: f64| {
            let foot = dist * foot_per_m;
            let mut out = DVec3::ZERO;
            for b in 0..BANDS {
                let e = band_energy(&rows, b, speed);
                let km = (f64::from(rows[1 + 2 * b][1]) * f64::from(rows[1 + 2 * b][2])).sqrt();
                let h2 = (-(km * foot) * (km * foot) / 12.0).exp();
                if e < 1e-8 || h2 < 1e-4 {
                    continue;
                }
                let band = &waves.bands[b];
                for &(d, share) in &lists_of[b] {
                    let s_m = (p + eye).dot(d);
                    let dt = d - d.dot(n) * n;
                    for (j, ((a, ph), w)) in band
                        .amp
                        .iter()
                        .zip(&band.phase)
                        .zip(&band.omega)
                        .enumerate()
                    {
                        let k = tau * (PERIOD_WAVES + j) as f64 / band.period_m;
                        let psi = ph - w * t;
                        let amp = (h2 * e).sqrt() * share.sqrt() * a;
                        out += amp * (k * s_m + psi).cos() * n - amp * (k * s_m + psi).sin() * dt;
                    }
                }
            }
            out
        };
        let sigma: f64 = (0..BANDS)
            .map(|b| band_energy(&rows, b, speed))
            .sum::<f64>()
            .sqrt();
        let drawn = |p: Vec3, depth: f64, dist: f64| sum(&rows, p, depth, dist);
        let (mut worst, mut farthest, mut dropped) = (0.0f64, 0.0f64, 0.0f64);
        for k in 0..300 {
            let a = k as f64 * 2.399_963;
            let r = 5.0 + 395.0 * (k as f64 * 0.618_034).fract();
            let p = (east * a.cos() + north * a.sin()) * r;
            let got = drawn(p.as_vec3(), 1e4, r).as_dvec3();
            worst = worst.max((got - exact(p, r)).length());
            farthest = farthest.max(got.abs().max_element());
            let seen = sum(&seen_rows, p.as_vec3(), 1e4, r).as_dvec3();
            dropped = dropped.max((got - seen).length() / (r * pixel));
        }
        assert!(
            worst < 0.05 * sigma,
            "the motion stands {worst} m from the 64-bit sum (the sea's σ {sigma} m)"
        );
        assert!(
            dropped > 0.0 && dropped < 0.25,
            "the least motion drawn dropped {dropped} of a pixel (worst {worst} m)"
        );
        // Past the whole sea's motion over the least drawn, the vertex stands still; nearer, it moves.
        let still_m = MOTION_SIGMAS * sea_sigma_m(9.81, speed) / (pixel * MOTION_FLOOR_PIXELS);
        let p = |r: f64| (east * r).as_vec3();
        assert_eq!(
            sum(&seen_rows, p(1.01 * still_m), 1e4, 1.01 * still_m),
            Vec3::ZERO
        );
        assert!(sum(&seen_rows, p(0.2 * still_m), 1e4, 0.2 * still_m).length() > 0.0);
        let bands: f64 = (0..BANDS).map(|b| band_energy(&rows, b, speed)).sum();
        let deep = sea_sigma_m(9.81, speed).powi(2);
        assert!(
            bands <= deep && bands > 0.95 * deep,
            "the bands' variance {bands} m² against the deep sea's {deep} m²"
        );
        // Every moved vertex stays inside the reach its sheet's box grows by; no wind, no reach.
        let reach = motion_reach_m(9.81, speed);
        assert!(
            farthest > 0.0 && farthest < reach,
            "a vertex moved {farthest} m, the reach {reach} m"
        );
        assert_eq!(motion_reach_m(9.81, 0.0), 0.0);
        assert!(motion_reach_m(9.81, 2.0 * speed) > reach);
        // At the waterline the water stands still; past the longest band's footprint it does too.
        let p = (east * 30.0).as_vec3();
        assert_eq!(drawn(p, 0.0, 30.0), Vec3::ZERO);
        assert!(drawn(p, 1e4, 30.0).length() > 0.0);
        assert_eq!(drawn(p, 1e4, 1e7), Vec3::ZERO);
    }

    /// ★ THE WHITECAPS' SHARE IS THE WIND'S LAW (slice S4, ruling B128): over the open sea under a 10 m/s wind, every band
    /// resolved, the convergence `J − 1` of the waves that break (the shader's `sea_waves`: the bands between the peak's
    /// wavenumber and 2.48² times it, Banner, Gemmrich & Farmer 2002, each by its share of that range) at 40 000 places 3 km
    /// round the eye has the variance the band rows state (within a tenth), and the places under the threshold
    /// `1 + σ Φ⁻¹(W)` cover the share Callaghan et al.'s (2008) law gives, `W = 3.18 × 10⁻⁵ (U − 3.70)³` (0.8 %), within a
    /// fifth; over those white places fresh foam (where the waves too short to break converge most)
    /// covers 0.22 / 0.55 = 0.4 of them (Koepke's mean over Whitlock's fresh foam), within 0.08.
    #[test]
    fn the_whitecaps_share_is_the_winds_law() {
        let mut waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let n = eye.normalize();
        let east = DVec3::Z.cross(n).normalize();
        let north = n.cross(east);
        let speed = 10.0;
        let rows = waves.block_rows(DQuat::IDENTITY, eye, 7_200.0, east * speed, None);
        let lists = 1 + 2 * BANDS;
        let weights = lists + BANDS * DIRECTIONS;
        let profiles = weights + 2 * BANDS * DIRECTIONS / WALK;
        let energies: Vec<f64> = (0..BANDS).map(|b| band_energy(&rows, b, speed)).collect();
        // Each band's share of the breaking range, in octaves.
        let omega_p = WAVE_PEAK * 9.81 / speed;
        let (lo, hi) = (
            (omega_p * omega_p / 9.81).ln(),
            (omega_p * omega_p / 9.81 * 2.48 * 2.48).ln(),
        );
        let breaks: Vec<f64> = (0..BANDS)
            .map(|b| {
                let (k1, k2) = (f64::from(rows[1 + 2 * b][1]), f64::from(rows[1 + 2 * b][2]));
                ((k2.ln().min(hi) - k1.ln().max(lo)) / (k2 / k1).ln()).clamp(0.0, 1.0)
            })
            .collect();
        assert!(
            breaks.iter().filter(|&&w| w > 0.0).count() >= 3,
            "{breaks:?}"
        );
        // Each band's share of the waves too short to break (past the range), whose convergence sets the foam's density.
        let shorter: Vec<f64> = (0..BANDS)
            .map(|b| {
                let (k1, k2) = (f64::from(rows[1 + 2 * b][1]), f64::from(rows[1 + 2 * b][2]));
                ((k2.ln() - k1.ln().max(hi)) / (k2 / k1).ln()).clamp(0.0, 1.0)
            })
            .collect();
        let short_var: f64 = (0..BANDS)
            .map(|b| shorter[b] * shorter[b] * energies[b] * f64::from(rows[2 + 2 * b][1]))
            .sum();
        let shared_var: f64 = (0..BANDS)
            .map(|b| breaks[b] * shorter[b] * energies[b] * f64::from(rows[2 + 2 * b][1]))
            .sum();
        let stated: f64 = (0..BANDS)
            .map(|b| breaks[b] * breaks[b] * energies[b] * f64::from(rows[2 + 2 * b][1]))
            .sum();
        let lists_of: Vec<Vec<(DVec3, f64)>> = (0..BANDS)
            .map(|b| waves.spread(b, &waves.bands[b], n, east * speed))
            .collect();
        let mut rng = vd_seed::rng::SplitMix64::new(99);
        let places = 40_000;
        let (convergence, short): (Vec<f64>, Vec<f64>) = (0..places)
            .map(|_| {
                let a = rng.next_f64() * std::f64::consts::TAU;
                let r = 3_000.0 * rng.next_f64().sqrt();
                let p = (east * a.cos() + north * a.sin()) * r;
                let (mut sum, mut short) = (0.0, 0.0);
                for b in 0..BANDS {
                    let period = f64::from(rows[1 + 2 * b][0]);
                    for &(d, share) in &lists_of[b] {
                        let offset = eye.dot(d).rem_euclid(period);
                        let x = ((p.dot(d) + offset) / period).rem_euclid(1.0) * SAMPLES as f64;
                        let i0 = x.floor() as usize % SAMPLES;
                        let q = profile_sample(&rows, profiles, b, i0);
                        let cv = f64::from(q[2]) + f64::from(q[3]) * x.fract();
                        let dt = (d - d.dot(n) * n).length();
                        let term = energies[b].sqrt() * share.sqrt() * dt * cv;
                        sum += breaks[b] * term;
                        short += shorter[b] * term;
                    }
                }
                (sum, short)
            })
            .unzip();
        let mean = convergence.iter().sum::<f64>() / places as f64;
        let var = convergence
            .iter()
            .map(|c| (c - mean) * (c - mean))
            .sum::<f64>()
            / places as f64;
        assert!(
            (var / stated - 1.0).abs() < 0.1,
            "the variance {var} against the rows' {stated}"
        );
        // Callaghan et al. (2008), the lower branch: W = 3.18 × 10⁻⁵ (U − 3.70)³ (the shader's `whitecap_share`).
        let share = 3.18e-5 * (speed - WHITECAP_ONSET_M_S).powi(3);
        let threshold = inverse_normal(share) * stated.sqrt();
        let under = convergence.iter().filter(|&&c| c < threshold).count() as f64 / places as f64;
        assert!(
            (under / share - 1.0).abs() < 0.2,
            "the share under the threshold {under} against the law's {share}"
        );
        // Over the white places fresh foam covers Koepke's 0.22 over Whitlock's 0.55 = 0.4 (the shader's: the short waves'
        // convergence less its regression on the breaking waves', J_own, under its own 0.4 threshold), so the whitecaps'
        // mean reflectance stays Koepke's.
        let lean = shared_var / stated;
        let own_sd = (short_var - lean * shared_var).sqrt();
        let gathered = inverse_normal(0.22 / 0.55) * own_sd;
        let white: Vec<bool> = convergence
            .iter()
            .zip(&short)
            .filter(|&(&c, _)| c < threshold)
            .map(|(&c, &s)| s - lean * c < gathered)
            .collect();
        let fresh = white.iter().filter(|&&f| f).count() as f64 / white.len() as f64;
        assert!(
            (fresh - 0.4).abs() < 0.08,
            "fresh foam covers {fresh} of {} white places",
            white.len()
        );
    }

    /// A half float's value from its bits (the shader's `unpack2x16float`, one half).
    fn half_value(bits: u16) -> f32 {
        let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
        let exponent = i32::from((bits >> 10) & 0x1f);
        let mantissa = f32::from(bits & 0x3ff);
        match exponent {
            0 => sign * mantissa * 2f32.powi(-24),
            0x1f => sign * f32::INFINITY,
            _ => sign * (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15),
        }
    }

    /// ★ THE WAVES' MOTION ROWS (slice S5): with a footprint the block ends with its header and each band's height and
    /// motion two samples a row — each sample within a two-thousandth of the 64-bit sums `Σ a cos(k s + ψ)` and
    /// `Σ a sin(k s + ψ)` (the half floats' own error) — at this call's second, then at the last call's (this call's own
    /// on the first); without a footprint, nought.
    #[test]
    /// ★ THE RIVERS' ROWS (R3, B346): the header, the directions nearest the sea's plane at the eye (each in it within
    /// [`RIVER_PLANE`]) turned into render space, and the eye's offset along each in periods — moving the eye by a whole period
    /// along a direction leaves its offset, so its waves stand still on the planet.
    fn the_rivers_rows_hand_over_the_directions_in_the_plane_with_their_offsets() {
        let mut waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let up = eye.normalize();
        let rows = waves.block_rows(DQuat::IDENTITY, eye, 100.0, DVec3::ZERO, None);
        let river = &rows[BLOCK_ROWS - RIVER_ROWS..];
        assert_eq!(river[0][0], RIVER_PERIOD_M as f32);
        let count = river[0][1] as usize;
        assert!(
            count >= 20 && count <= RIVER_DIRECTIONS,
            "{count} directions"
        );
        for k in 0..count {
            let r = river[1 + 2 * k];
            let d = DVec3::new(f64::from(r[0]), f64::from(r[1]), f64::from(r[2]));
            assert!(d.dot(up).abs() < RIVER_PLANE + 1e-6);
            assert!((0.0..1.0).contains(&r[3]));
        }
        // The eye a whole period along the first direction: the same offset there.
        let first = river[1];
        let d = DVec3::new(
            f64::from(first[0]),
            f64::from(first[1]),
            f64::from(first[2]),
        )
        .normalize();
        let moved = waves.block_rows(
            DQuat::IDENTITY,
            eye + d * RIVER_PERIOD_M,
            100.0,
            DVec3::ZERO,
            None,
        );
        let again = &moved[BLOCK_ROWS - RIVER_ROWS..];
        assert_eq!(again[1][0], first[0]);
        assert!((again[1][3] - first[3]).abs() < 1e-4);
    }

    #[test]
    fn the_motion_rows_hold_the_height_and_the_motion_now_and_the_frame_before() {
        let mut waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let wind = DVec3::Z.cross(eye.normalize()).normalize() * 6.0;
        let motion = BLOCK_ROWS - MOTION_ROWS - RIVER_ROWS;
        let off = waves.block_rows(DQuat::IDENTITY, eye, 100.0, wind, None);
        assert_eq!(off.len(), BLOCK_ROWS);
        assert!(
            off[motion..BLOCK_ROWS - RIVER_ROWS]
                .iter()
                .all(|r| *r == [0.0; 4])
        );
        let view = Some(MotionView {
            foot_per_m: 0.002,
            least_per_m: 1e-4,
        });
        let first = waves.block_rows(DQuat::IDENTITY, eye, 100.0, wind, view);
        let second = waves.block_rows(DQuat::IDENTITY, eye, 100.25, wind, view);
        assert_eq!((first.len(), second.len()), (BLOCK_ROWS, BLOCK_ROWS));
        assert_eq!(first[motion], [0.002, 1e-4, 0.0, 0.0]);
        assert_eq!(second[motion], [0.002, 1e-4, 0.25, 0.0]);
        let half = BANDS * SAMPLES / 2;
        let (now, before, end) = (motion + 1, motion + 1 + half, BLOCK_ROWS - RIVER_ROWS);
        assert_eq!(first[now..before], first[before..end]);
        assert_eq!(second[before..end], first[now..before]);
        let tau = std::f64::consts::TAU;
        for b in [0, 4, BANDS - 1] {
            let band = &waves.bands[b];
            for n in [0, 1, 333, SAMPLES - 1] {
                let at = band.period_m * n as f64 / SAMPLES as f64;
                let (mut h, mut m) = (0.0, 0.0);
                for (j, ((a, p), w)) in band
                    .amp
                    .iter()
                    .zip(&band.phase)
                    .zip(&band.omega)
                    .enumerate()
                {
                    let k = tau * (PERIOD_WAVES + j) as f64 / band.period_m;
                    let psi = p - w * 100.25;
                    h += a * (k * at + psi).cos();
                    m += a * (k * at + psi).sin();
                }
                let got = profile_sample(&second, now, b, n);
                assert!(
                    (f64::from(got[0]) - h).abs() < 2e-3 * h.abs().max(1.0),
                    "band {b} sample {n}: the height {} against {h}",
                    got[0]
                );
                assert!(
                    (f64::from(got[2]) - m).abs() < 2e-3 * m.abs().max(1.0),
                    "band {b} sample {n}: the motion {} against {m}",
                    got[2]
                );
            }
        }
        // Off again: the frame before forgotten, so the next footprint's first call stands its own rows twice.
        let _ = waves.block_rows(DQuat::IDENTITY, eye, 101.0, wind, None);
        let again = waves.block_rows(DQuat::IDENTITY, eye, 102.0, wind, view);
        assert_eq!(again[now..before], again[before..end]);
    }

    /// Sample `n` of band `b`'s profile in the block `rows` whose profiles start at `profiles`, as the shader reads it:
    /// its slope, the slope's step, its convergence, the convergence's step.
    fn profile_sample(rows: &[[f32; 4]], profiles: usize, b: usize, n: usize) -> [f32; 4] {
        let row = rows[profiles + b * SAMPLES / 2 + n / 2];
        let (slope, convergence) = (row[2 * (n & 1)].to_bits(), row[2 * (n & 1) + 1].to_bits());
        [
            half_value(slope as u16),
            half_value((slope >> 16) as u16),
            half_value(convergence as u16),
            half_value((convergence >> 16) as u16),
        ]
    }

    /// ★ THE HALF FLOATS ROUND TO THE NEAREST: known values to their bits, and every value within half its last place
    /// across the half's normal and subnormal range, ties to even.
    #[test]
    fn the_half_floats_round_to_the_nearest() {
        assert_eq!(half_bits(1.0), 0x3c00);
        assert_eq!(half_bits(-2.0), 0xc000);
        assert_eq!(half_bits(0.5), 0x3800);
        assert_eq!(half_bits(65_504.0), 0x7bff);
        assert_eq!(half_bits(1e6), 0x7c00);
        assert_eq!(half_bits(0.0), 0x0000);
        assert_eq!(half_bits(2f32.powi(-24)), 0x0001);
        assert_eq!(half_bits(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(half_bits(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        let mut rng = vd_seed::rng::SplitMix64::new(5);
        for _ in 0..100_000 {
            let x = ((rng.next_f64() - 0.5) * 2.0 * 10f64.powf(rng.next_f64() * 12.0 - 8.0)) as f32;
            let back = half_value(half_bits(x));
            let place = if x.abs() < 2f32.powi(-14) {
                2f32.powi(-24)
            } else {
                2f32.powi(x.abs().log2().floor() as i32 - 10)
            };
            assert!((back - x).abs() <= place / 2.0, "{x}: {back}");
        }
    }

    /// The standard normal law's cumulative (Abramowitz & Stegun 7.1.26's erf, as the shader's `normal_cumulative`).
    fn normal_cumulative(x: f64) -> f64 {
        let z = x.abs() / std::f64::consts::SQRT_2;
        let t = 1.0 / (1.0 + 0.327_591_1 * z);
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        let erf = 1.0 - poly * (-z * z).exp();
        0.5 * (1.0 + erf.copysign(x))
    }

    /// The standard normal law's quantile at `p` by bisection over [`normal_cumulative`].
    fn inverse_normal(p: f64) -> f64 {
        let (mut lo, mut hi) = (-10.0, 10.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if normal_cumulative(mid) < p {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}
