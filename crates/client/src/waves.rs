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
/// list padded to [`DIRECTIONS`]), the directions' weights four a row, and the profiles' slopes two samples a row, each
/// with its step to the next.
pub const BLOCK_ROWS: usize =
    1 + 2 * BANDS + BANDS * DIRECTIONS + BANDS * DIRECTIONS / WALK + BANDS * SAMPLES / 2;
/// The directions the shader walks at once: their reads stand in flight together.
pub const WALK: usize = 4;
// The shader wraps a sample's index by a mask, and walks a list in whole steps of WALK.
const _: () = assert!(SAMPLES.is_power_of_two());
const _: () = assert!(DIRECTIONS.is_multiple_of(WALK));
/// ★ THE FULLY DEVELOPED SEA's peak (Pierson & Moskowitz 1964): `ω_p = 0.855 g / U` at the 10 m wind; the shader's own
/// constant of the same name reads the same number for the energy.
pub const WAVE_PEAK: f64 = 0.855;
/// The share of a band's spread under which a direction is dropped from the band's list: it adds no visible slope.
pub const SPREAD_KEEP: f64 = 1e-3;
/// The seed's salt for the waves' phases and turns (an identity choice of the world, the same on every client).
const WAVE_SALT: u64 = 0x5741_5645_5300_0001;

/// ★ ONE BAND: its period, its wavenumbers' amplitudes (the saturation slope `k⁻³`, the profile's height variance one),
/// their seeded phases and their deep-water frequencies, and its turned directions.
#[derive(Clone, Debug, PartialEq)]
struct Band {
    period_m: f64,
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
                let raw: Vec<f64> = js.clone().map(|j| k(j).powf(-1.5)).collect();
                let norm = (raw.iter().map(|a| a * a / 2.0).sum::<f64>()).sqrt();
                let amp = raw.iter().map(|a| a / norm).collect();
                let phase = js
                    .clone()
                    .map(|_| rng.next_f64() * std::f64::consts::TAU)
                    .collect();
                let omega = js.map(|j| (g_m_s2 * k(j)).sqrt()).collect();
                let turn = uniform_turn(rng.next_f64(), rng.next_f64(), rng.next_f64());
                let dirs = base.map(|d| turn * d);
                Band {
                    period_m,
                    amp,
                    phase,
                    omega,
                    dirs,
                }
            })
            .collect();
        WaveBands { g_m_s2, bands }
    }

    /// ★ THE WAVE BLOCK's rows for the frame (the band table's, after the sun's row): the header (one, g, the bands,
    /// the samples); each band's period, its wavenumbers' ends and its shortest wave, then its list's length; each
    /// band's LIST of the directions its spread keeps under the wind over the eye (`wind_planet`, the planet's frame,
    /// m/s), the strongest first, ONE ROW each: the direction turned into this frame's render space (`facing`) over the
    /// band's period, and the eye's own place along it taken modulo the period in f64 (`eye_planet`, the eye in the
    /// planet's frame), in periods — so a point's place in the profile is one dot product and one sum; each band's
    /// WEIGHTS, the roots of the directions' shares of the band's energy, four a row in the list's order (nought past its
    /// end); and each band's profile's slope at the universe's second `t_s`, two samples a row, each with its step to the
    /// next (the period wrapped).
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
    #[must_use]
    pub fn block_rows(
        &self,
        facing: DQuat,
        eye_planet: DVec3,
        t_s: f64,
        wind_planet: DVec3,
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
        for (b, band) in self.bands.iter().enumerate() {
            rows.push([
                band.period_m as f32,
                (tau / longest_m(b)) as f32,
                (tau / shortest_m(b)) as f32,
                shortest_m(b) as f32,
            ]);
            rows.push([lists[b].len() as f32, 0.0, 0.0, 0.0]);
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
                let weight = |j: usize| {
                    list.get(k + j)
                        .map_or(0.0, |&(_, share)| share.sqrt() as f32)
                };
                rows.push([weight(0), weight(1), weight(2), weight(3)]);
            }
        }
        for band in &self.bands {
            let s = band.slope_profile(t_s);
            let step = |n: usize| (s[(n + 1) % SAMPLES] - s[n]) as f32;
            for n in (0..SAMPLES).step_by(2) {
                rows.push([s[n] as f32, step(n), s[n + 1] as f32, step(n + 1)]);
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
        (self.transform(t_s, false), self.transform(t_s, true))
    }

    /// The slope of [`Band::profile`] alone: what the wave block carries. ★ THE HEIGHT IS NOT TRANSFORMED FOR IT (the speed
    /// work, 2026-10-22): the block reads the slope only, and the two transforms are apart.
    fn slope_profile(&self, t_s: f64) -> Vec<f64> {
        self.transform(t_s, true)
    }

    /// The inverse transform of the band's wavenumbers at the universe's second `t_s`: the height's, or (`slope`) the
    /// slope's along `s`, each phase `φ − ω t` taken modulo a turn in f64.
    fn transform(&self, t_s: f64, slope: bool) -> Vec<f64> {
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
            // The slope's coefficient: i·k times the height's.
            (re[j], im[j]) = if slope { (-k * s, k * c) } else { (c, s) };
        }
        inverse_dft(&mut re, &mut im);
        re
    }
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
        let waves = WaveBands::new(7, 9.81);
        let facing = DQuat::from_rotation_z(0.3);
        let eye = DVec3::new(6.0e6, -1.0e6, 2.0e6);
        let up = eye.normalize();
        let wind = DVec3::Z.cross(up).normalize() * 7.0;
        let rows = waves.block_rows(facing, eye, 12.5, wind);
        assert_eq!(rows.len(), BLOCK_ROWS);
        assert_eq!(rows[0], [1.0, 9.81, BANDS as f32, SAMPLES as f32]);
        assert_eq!(rows[1][3], SHORTEST_M as f32);
        assert_eq!(rows[1][0], (PERIOD_WAVES as f64 * 1.0) as f32);
        // The first band's list: its strongest direction first, turned, over the period, with the eye's place along it
        // in periods.
        let list = waves.spread(0, &waves.bands[0], up, wind);
        assert_eq!(rows[2][0], list.len() as f32);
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
        // The weights, four a row: the roots of the shares in the list's order, nought past the list's end.
        let weights = 1 + 2 * BANDS + BANDS * DIRECTIONS;
        assert_eq!(rows[weights][0], share.sqrt() as f32);
        assert_eq!(rows[weights][1], list[1].1.sqrt() as f32);
        assert!(list.len() <= DIRECTIONS - WALK, "{}", list.len());
        assert_eq!(rows[weights + DIRECTIONS / WALK - 1], [0.0; 4]);
        // Two samples a row, each with its step to the next; the last step wraps to the first sample.
        let (_, s) = waves.bands[0].profile(12.5);
        let profiles = weights + BANDS * DIRECTIONS / WALK;
        assert_eq!(
            rows[profiles],
            [
                s[0] as f32,
                (s[1] - s[0]) as f32,
                s[1] as f32,
                (s[2] - s[1]) as f32
            ]
        );
        let last = rows[profiles + SAMPLES / 2 - 1];
        assert_eq!(last[3], (s[0] - s[SAMPLES - 1]) as f32);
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

    /// ★ THE WALKED BLOCK DRAWS THE SAME SEA (the speed step, part nine, 2026-10-23): the shader's sum over the walked
    /// rows (the direction over the period with the eye's place in periods, the weights four a row, four directions a step,
    /// the period turning the sum back) against the packed sum it replaced (one row a direction weighed by the root of its
    /// share, the place in metres over the row's length; 2026-10-22), both in the shader's 32-bit arithmetic with its own
    /// band weights (the spectrum's share and the pixel's filter, a pixel of a milliradian), at points from 20 m to 4 km
    /// round the eye, each against the same sum in 64 bits: the walked sum stands no farther from it than the packed one
    /// did, and both within a milliradian.
    #[test]
    fn the_walked_block_draws_the_same_sea_as_the_packed_block() {
        use vd_core::glam::Vec3;
        let waves = WaveBands::new(4_030_111_653_607_004_909, 9.81);
        let eye = DVec3::new(-5.9e6, -1.42e6, -1.78e6);
        let n = eye.normalize();
        let east = DVec3::Z.cross(n).normalize();
        let north = n.cross(east);
        let speed = 6.0;
        let rows = waves.block_rows(DQuat::IDENTITY, eye, 3_600.0, east * speed);
        let lists = 1 + 2 * BANDS;
        let weights = lists + BANDS * DIRECTIONS;
        let profiles = weights + BANDS * DIRECTIONS / WALK;
        let samples = SAMPLES as u32;
        // The shader's band weight (`ladder_fade.wgsl` `sea_waves`): the spectrum's share of the band over deep water and
        // the pixel's filter at a footprint of `foot` metres.
        let omega_p = 0.855 * 9.81 / speed;
        let kp2 = (omega_p * omega_p / 9.81).powi(2);
        let weight = |b: usize, foot: f64| {
            let (k1, k2) = (f64::from(rows[1 + 2 * b][1]), f64::from(rows[1 + 2 * b][2]));
            let km = (k1 * k2).sqrt();
            let e = 0.0081 / (4.0 * 1.25 * kp2)
                * ((-1.25 * kp2 / (k2 * k2)).exp() - (-1.25 * kp2 / (k1 * k1)).exp());
            let h2 = (-(km * foot) * (km * foot) / 12.0).exp();
            if e < 1e-8 || h2 < 1e-4 {
                0.0
            } else {
                (h2 * e).sqrt()
            }
        };
        let fract = |x: f32| x - x.floor();
        let lists_of: Vec<Vec<(DVec3, f64)>> = (0..BANDS)
            .map(|b| waves.spread(b, &waves.bands[b], n, east * speed))
            .collect();
        let (mut worst_old, mut worst_new) = (0.0f64, 0.0f64);
        for k in 0..400 {
            let a = k as f64 * 2.399_963;
            let r = 20.0 + 4_000.0 * (k as f64 * 0.618_034).fract();
            let p64 = (east * a.cos() + north * a.sin()) * r;
            let (p, nf) = (p64.as_vec3(), n.as_vec3());
            let foot = r * 1e-3;
            let (mut old, mut new, mut exact) = (Vec3::ZERO, Vec3::ZERO, DVec3::ZERO);
            for b in 0..BANDS {
                let c = weight(b, foot);
                if c == 0.0 {
                    continue;
                }
                let period = rows[1 + 2 * b][0];
                let count = rows[2 + 2 * b][0] as usize;
                assert_eq!(count, lists_of[b].len());
                let pair = |i: u32| rows[profiles + b * SAMPLES / 2 + (i >> 1) as usize];
                let sample = |i: u32| pair(i)[2 * (i & 1) as usize];
                let slope_at = |x: f32| {
                    let i0 = (x as u32) & (samples - 1);
                    let q = pair(i0);
                    let (v, step) = if i0 & 1 == 0 {
                        (q[0], q[1])
                    } else {
                        (q[2], q[3])
                    };
                    v + fract(x) * step
                };
                // The packed sum it replaced: one row a direction weighed by the root of its share, the place in metres.
                let mut band_old = Vec3::ZERO;
                for &(d, share) in &lists_of[b] {
                    let wd = (d * share.sqrt()).as_vec3();
                    let offset = eye.dot(d).rem_euclid(f64::from(period)) as f32;
                    let s = p.dot(wd) / wd.length() + offset;
                    band_old += slope_at(fract(s / period) * samples as f32) * wd;
                }
                old += c as f32 * band_old;
                // The walked sum: four directions a step, the weights apart, the period turning the sum back.
                let mut band_new = Vec3::ZERO;
                for i in (0..count).step_by(WALK) {
                    let w = rows[weights + b * DIRECTIONS / WALK + i / WALK];
                    let term = |j: usize| {
                        let row = rows[lists + b * DIRECTIONS + i + j];
                        let dd = Vec3::new(row[0], row[1], row[2]);
                        (w[j] * slope_at(fract(p.dot(dd) + row[3]) * samples as f32)) * dd
                    };
                    band_new += term(0) + term(1) + term(2) + term(3);
                }
                new += (c as f32 * period) * band_new;
                // The same sum in 64 bits.
                let mut band_exact = DVec3::ZERO;
                for &(d, share) in &lists_of[b] {
                    let offset = eye.dot(d).rem_euclid(f64::from(period));
                    let x = ((p64.dot(d) + offset) / f64::from(period)).rem_euclid(1.0)
                        * f64::from(samples);
                    let i0 = (x.floor() as u32) % samples;
                    let (s0, s1) = (f64::from(sample(i0)), f64::from(sample((i0 + 1) % samples)));
                    band_exact += share.sqrt() * (s0 + (s1 - s0) * x.fract()) * (d - d.dot(n) * n);
                }
                exact += c * band_exact;
            }
            old -= old.dot(nf) * nf;
            new -= new.dot(nf) * nf;
            let truth = (n - exact).normalize();
            let angle = |v: Vec3| (nf - v).normalize().as_dvec3().angle_between(truth);
            worst_old = worst_old.max(angle(old));
            worst_new = worst_new.max(angle(new));
        }
        assert!(
            worst_new < 1e-3,
            "the walked sum stands {worst_new} rad from the 64-bit sum"
        );
        assert!(
            worst_new <= 1.5 * worst_old + 1e-5,
            "the walked sum {worst_new} rad against the packed one's {worst_old} rad from the 64-bit sum"
        );
    }
}
