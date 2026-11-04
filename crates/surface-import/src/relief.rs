//! ★ THE RELIEF'S TRUE METRES (the near-eye relief design `docs/investigation/2026-11-03/near_eye_displacement_design.md`
//! §2.1, step R0; ruling B180 item 3). A scan's height map is stored normalised to its own range and its publisher states
//! no scale (ambientCG writes a placeholder 1.0, Poly Haven nothing), so the metres are read from the NORMAL MAP, which is
//! baked from the same scan in true units: the height's amplitude `A` (metres for the normalised unit) is the one that
//! makes the height's gradient the normals' slopes.
//!
//! **The fit.** An OpenGL-convention normal (columns to the right, rows downward, the map's +y up) of a height `A·h` is
//! `n ∝ (−A·∂h/∂col, +A·∂h/∂row, 1)` per metre, so `n_x = −(A·h_col + b_x)·n_z` and `n_y = (A·h_row + b_y)·n_z`, where
//! `b` is the scan's mean slope (its lean, removed). Multiplied through by `n_z`, the residual stays finite where a
//! normal lies nearly flat (a near-horizontal normal's slope is unbounded; its `n_x` is not), so the least squares in
//! `(A, b_x, b_y)` weighs each texel by its `n_z²` — the same law, solved without dividing by nought. The gradient is the
//! fourth-order central difference over the texel's real size, wrapping (a scan tiles). It is fitted at every mip of at least 16² texels
//! (each from the box-mean height and the box-mean normals of the import's own chains), with its correlation, and along
//! each axis alone (a sign or a factor apart between the two axes is a map in another convention: flagged, never fixed).
//!
//! **THE CONFIRMED HEIGHT.** One amplitude for the whole height is REFUTED by R0 (2026-11-04): on most rock scans the fit
//! RISES with the mip (basalt 0.045 → 0.098 m from mip 0 to 7, gravel 0.004 → 0.098 m) while the correlation at mip 0 is
//! low (0.19–0.57) — the finest height carries detail the normal map does not confirm, so any one amplitude draws the fine
//! octaves too tall or the coarse ones too flat (R1: gravel's fine octaves at the coarse fit asked a 3.9 mm grid). So each
//! OCTAVE is scaled by its own mip's fit, the octaves joined by smooth (bilinear, wrapping) upsampling:
//! `H = A_0·h_0 + Σ_{m≥1} (A_m − A_{m−1})·up(h_m)` metres — exactly `A·h` were every fit `A` — with the last fitted mip's
//! `A` for the mips under [`FIT_MIN_SIDE`]; an octave the normals contradict (a negative fit) is not drawn. That height,
//! normalised to its own range, is what the colour array's alpha holds; its range is the layer's metres
//! ([`Relief::amplitude_m`]), and its own fit, mip by mip, must read that range back ([`Relief::confirmed_fit`], one where
//! the maps agree). **The octaves**: each mip's height less its parent's, the spread of that detail (normalised; times the
//! range, metres) — what the relief's octave rule reads. **The bound** (F2): a scan whose swing about its mean,
//! `A · max(μ − min, max − μ)` on the decoded height, passes HALF A METRE is refused for the relief and flagged — its relief
//! is landform, not surface; it is never scaled down (a cap, B23).

use crate::Img;
use serde::Serialize;

/// F2's bound: the relief's largest swing about the solved surface, metres.
pub const SWING_BOUND_M: f64 = 0.5;

/// The smallest mip side a fit is read at (fewer texels than this make no statistic).
pub const FIT_MIN_SIDE: usize = 16;

/// ★ THE STEEPEST SLOPE'S SHARE (ruling B188): a mip's steepest slope is the one fewer than this share of its texels pass —
/// one 8-bit display level of the layer's area, so a shadow only steeper texels could throw moves the mean light by under a
/// level (`ladder_fade.wesl`'s `self_shadow` marches only where the field can pass the star's elevation).
pub const STEEP_SHARE: f64 = 1.0 / 255.0;

/// The source height's fits against the normals, mip by mip.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Fits {
    /// Each mip's fit (metres for the normalised unit), mip 0 first, down to the last of at least [`FIT_MIN_SIDE`]² texels.
    pub amplitude_mips_m: Vec<f64>,
    /// Each mip's correlation between the fitted gradient and the normals' slopes (one: they agree).
    pub correlation_mips: Vec<f64>,
    /// The fit at mip 0 along the columns alone and along the rows alone.
    pub amplitude_axes_m: [f64; 2],
    /// The scan's mean slope (its lean), along the columns and the rows.
    pub lean: [f64; 2],
}

/// What R0 measured for a layer's relief.
#[derive(Debug, Clone, Default, Serialize, PartialEq)]
pub struct Relief {
    /// Metres a unit of the normalised CONFIRMED height carries (its range).
    pub amplitude_m: f64,
    /// The source height's fits.
    pub fits: Fits,
    /// The confirmed height's own fit at each mip over its range (one: the metres read back).
    pub confirmed_fit: Vec<f64>,
    /// The normalised confirmed height's mean μ (the solved surface the player stands on).
    pub height_mean: f64,
    /// The decoded (BC7) height's lowest and highest value at mip 0, normalised.
    pub height_decoded_range: [f64; 2],
    /// The decoded height's RMS error against its source at mip 0, normalised.
    pub height_decoded_rms: f64,
    /// Each octave's spread: the standard deviation of mip m's height less its parent's (mip m + 1), normalised, mip 0
    /// first (the last mip has none).
    pub octave_spread: Vec<f64>,
    /// The swing about the mean, `A · max(μ − min, max − μ)` on the decoded height, metres.
    pub swing_m: f64,
    /// ★ Each mip's steepest slope of the confirmed height (metres a metre; the one [`STEEP_SHARE`] of its texels pass),
    /// mip 0 first, every mip of the chain (B188).
    pub steep_mips: Vec<f64>,
    /// ★ The scan's mean slope taken off its normals before any fit (B188; `crate::normal::untilt`).
    pub lean_removed: [f64; 2],
    /// Refused for the relief (the swing passes [`SWING_BOUND_M`], or no octave is confirmed): drawn flat, its normals only.
    pub refused: bool,
}

/// The normal equations of one mip's fit, summed in f64.
#[derive(Default)]
struct Sums {
    /// [A·A, A·b_x, A·b_y, b·b] of the normal equations' matrix (b_x and b_y uncoupled, each with weight Σ n_z²), and the
    /// right side [A, b_x, b_y].
    gram: [f64; 4],
    rhs: [f64; 3],
    /// The per-axis fits: Σ g·y and Σ g·g along the columns and the rows (each with its own mean slope).
    axis: [[f64; 4]; 2],
    yy: f64,
}

/// One mip's fit: (A, b_col, b_row, correlation, A along the columns, A along the rows).
fn fit(height: &Img, normals: &Img, texel_m: f64) -> (f64, f64, f64, f64, [f64; 2]) {
    let side = height.side;
    let at = |x: usize, y: usize| f64::from(height.data[y * side + x]);
    let mut s = Sums::default();
    for y in 0..side {
        for x in 0..side {
            // The fourth-order central difference (wrapping): a wave of four texels reads 0.85 of its slope, of eight
            // 0.99 — the second-order one read 0.64 and 0.90, so detail near a mip's finest texels inflated the fit.
            let d = |p2: f64, p1: f64, m1: f64, m2: f64| {
                (-p2 + 8.0 * p1 - 8.0 * m1 + m2) / (12.0 * texel_m)
            };
            let col = d(
                at((x + 2) % side, y),
                at((x + 1) % side, y),
                at((x + side - 1) % side, y),
                at((x + side - 2) % side, y),
            );
            let row = d(
                at(x, (y + 2) % side),
                at(x, (y + 1) % side),
                at(x, (y + side - 1) % side),
                at(x, (y + side - 2) % side),
            );
            let n = &normals.data[(y * side + x) * 3..(y * side + x) * 3 + 3];
            let (nx, ny, nz) = (f64::from(n[0]), f64::from(n[1]), f64::from(n[2]));
            // Columns: target −n_x = A·(h_col·n_z) + b_x·n_z; rows: target n_y = A·(h_row·n_z) + b_y·n_z.
            let (gc, gr) = (col * nz, row * nz);
            let (yc, yr) = (-nx, ny);
            s.gram[0] += gc * gc + gr * gr;
            s.gram[1] += gc * nz;
            s.gram[2] += gr * nz;
            s.gram[3] += nz * nz;
            s.rhs[0] += gc * yc + gr * yr;
            s.rhs[1] += nz * yc;
            s.rhs[2] += nz * yr;
            s.axis[0][0] += gc * yc;
            s.axis[0][1] += gc * gc;
            s.axis[0][2] += gc * nz;
            s.axis[0][3] += nz * yc;
            s.axis[1][0] += gr * yr;
            s.axis[1][1] += gr * gr;
            s.axis[1][2] += gr * nz;
            s.axis[1][3] += nz * yr;
            s.yy += yc * yc + yr * yr;
        }
    }
    let [aa, ab, ac, bb] = s.gram;
    // The lean's two unknowns share one weight, Σ n_z² (each axis's own).
    let cc = bb;
    // Eliminate b_x and b_y (each couples only to A): A = (r_A − ab·r_b/bb − ac·r_c/cc) / (aa − ab²/bb − ac²/cc).
    let den = aa - ab * ab / bb - ac * ac / cc;
    let a = (s.rhs[0] - ab * s.rhs[1] / bb - ac * s.rhs[2] / cc) / den;
    let bx = (s.rhs[1] - ab * a) / bb;
    let by = (s.rhs[2] - ac * a) / cc;
    // The correlation of the fitted gradient term `A·g` with the slopes less their lean `y − b·n_z` (the weighted sums
    // expanded).
    let explained = a * (s.rhs[0] - bx * ab - by * ac);
    let total = s.yy - 2.0 * (bx * s.rhs[1] + by * s.rhs[2]) + (bx * bx + by * by) * bb;
    let modelled = a * a * aa;
    let correlation = explained / (total * modelled).sqrt().max(1e-30);
    let axis = |k: usize| {
        let [gy, gg, gn, ny] = s.axis[k];
        (gy - gn * ny / bb) / (gg - gn * gn / bb)
    };
    (a, bx, by, correlation, [axis(0), axis(1)])
}

/// The source height's fits from its normalised chain and its box-mean normal chain (mip 0 first, matching sides).
pub fn fits(heights: &[Img], normals: &[Img], real_size_m: f64) -> Fits {
    let mut out = Fits::default();
    for (k, (h, n)) in heights.iter().zip(normals).enumerate() {
        if h.side < FIT_MIN_SIDE {
            break;
        }
        let (a, bx, by, r, ax) = fit(h, n, real_size_m / h.side as f64);
        if k == 0 {
            out.amplitude_axes_m = ax;
            out.lean = [bx, by];
        }
        out.amplitude_mips_m.push(a);
        out.correlation_mips.push(r);
    }
    out
}

/// THE CONFIRMED HEIGHT, normalised to its own range, and that range in metres: each octave of the source chain scaled by
/// its own mip's fit (the module doc).
pub fn confirmed(heights: &[Img], fits: &Fits) -> (Img, f64) {
    let a = |m: usize| {
        fits.amplitude_mips_m
            .get(m)
            .or(fits.amplitude_mips_m.last())
            .copied()
            .unwrap_or(0.0)
            .max(0.0)
    };
    let side = heights[0].side;
    let mut h = Img::new(side, 1);
    for (o, v) in h.data.iter_mut().zip(&heights[0].data) {
        *o = (a(0) * f64::from(*v)) as f32;
    }
    for (m, level) in heights.iter().enumerate().skip(1) {
        let w = a(m) - a(m - 1);
        if w == 0.0 {
            continue;
        }
        let up = upsample(level, side);
        for (o, v) in h.data.iter_mut().zip(&up) {
            *o += (w * f64::from(*v)) as f32;
        }
    }
    let (lo, hi) = h.range()[0];
    let span = f64::from(hi - lo);
    if span > 0.0 {
        for v in &mut h.data {
            *v = ((f64::from(*v) - f64::from(lo)) / span) as f32;
        }
    }
    (h, span)
}

/// One channel's mip upsampled bilinearly (wrapping) to `side`: the texel centres of the finer grid read the coarser.
fn upsample(level: &Img, side: usize) -> Vec<f32> {
    let s = level.side;
    let scale = s as f64 / side as f64;
    let at = |x: i64, y: i64| {
        let (x, y) = (
            x.rem_euclid(s as i64) as usize,
            y.rem_euclid(s as i64) as usize,
        );
        f64::from(level.data[y * s + x])
    };
    // The weights along one axis are the same for every row: computed once.
    let axis: Vec<(i64, f64)> = (0..side)
        .map(|i| {
            let u = (i as f64 + 0.5) * scale - 0.5;
            let f = u.floor();
            (f as i64, u - f)
        })
        .collect();
    let mut out = vec![0.0f32; side * side];
    for (y, (y0, fy)) in axis.iter().enumerate() {
        for (x, (x0, fx)) in axis.iter().enumerate() {
            let top = at(*x0, *y0) * (1.0 - fx) + at(x0 + 1, *y0) * fx;
            let bottom = at(*x0, y0 + 1) * (1.0 - fx) + at(x0 + 1, y0 + 1) * fx;
            out[y * side + x] = (top * (1.0 - fy) + bottom * fy) as f32;
        }
    }
    out
}

/// Measures a layer's relief from its normalised CONFIRMED height chain and its range in metres, the source's fits, the
/// box-mean normal chain (the confirmed height's own fit), its real size and its decoded height at mip 0 (the BC7 alpha).
pub fn measure(
    heights: &[Img],
    amplitude_m: f64,
    source_fits: Fits,
    normals: &[Img],
    real_size_m: f64,
    decoded: &[f32],
) -> Relief {
    let side0 = heights[0].side;
    let own = fits(heights, normals, real_size_m);
    let confirmed_fit = own
        .amplitude_mips_m
        .iter()
        .map(|f| f / amplitude_m)
        .collect();
    let height_mean = heights[0].mean()[0];
    let source = &heights[0].data;
    let lo = decoded.iter().copied().fold(f32::INFINITY, f32::min);
    let hi = decoded.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let height_decoded_rms = (decoded
        .iter()
        .zip(source)
        .map(|(d, s)| f64::from(d - s).powi(2))
        .sum::<f64>()
        / (side0 * side0) as f64)
        .sqrt();
    let octave_spread = heights
        .windows(2)
        .map(|pair| octave(&pair[0], &pair[1]))
        .collect();
    let swing_m = amplitude_m * (height_mean - f64::from(lo)).max(f64::from(hi) - height_mean);
    let refused = !(amplitude_m.is_finite() && amplitude_m > 0.0) || swing_m > SWING_BOUND_M;
    let steep_mips = heights
        .iter()
        .map(|h| steepest(h, amplitude_m, real_size_m / h.side as f64))
        .collect();
    Relief {
        amplitude_m,
        fits: source_fits,
        confirmed_fit,
        height_mean,
        height_decoded_range: [f64::from(lo), f64::from(hi)],
        height_decoded_rms,
        octave_spread,
        swing_m,
        refused,
        steep_mips,
        lean_removed: [0.0; 2],
    }
}

/// A mip's steepest slope (metres a metre): the slope of `amplitude_m · h` (second-order central differences, wrapping) that
/// fewer than [`STEEP_SHARE`] of its texels pass; nought for a mip under two texels a side.
fn steepest(h: &Img, amplitude_m: f64, texel_m: f64) -> f64 {
    let side = h.side;
    if side < 2 {
        return 0.0;
    }
    let at = |x: usize, y: usize| f64::from(h.data[y * side + x]);
    let mut slopes: Vec<f64> = Vec::with_capacity(side * side);
    for y in 0..side {
        for x in 0..side {
            let col = (at((x + 1) % side, y) - at((x + side - 1) % side, y)) / (2.0 * texel_m);
            let row = (at(x, (y + 1) % side) - at(x, (y + side - 1) % side)) / (2.0 * texel_m);
            slopes.push(amplitude_m * col.hypot(row));
        }
    }
    let k = (((1.0 - STEEP_SHARE) * slopes.len() as f64) as usize).min(slopes.len() - 1);
    *slopes.select_nth_unstable_by(k, f64::total_cmp).1
}

/// The spread of a mip's detail over its parent: each texel less the parent texel that holds it.
fn octave(fine: &Img, coarse: &Img) -> f64 {
    let side = fine.side;
    let n = (side * side) as f64;
    let mut sum = 0.0;
    let mut sum2 = 0.0;
    for y in 0..side {
        for x in 0..side {
            let p = coarse.data
                [(y / 2).min(coarse.side - 1) * coarse.side + (x / 2).min(coarse.side - 1)];
            let d = f64::from(fine.data[y * side + x] - p);
            sum += d;
            sum2 += d * d;
        }
    }
    (sum2 / n - (sum / n) * (sum / n)).max(0.0).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mips;

    /// A tiling height `h = 0.5 + 0.5·sin(2πx/side)·cos(2πy·2/side)` and its exact OpenGL normals for amplitude `a` metres
    /// over `size` metres, leaning by `lean` (the mean slope along the columns).
    fn wave(side: usize, size: f64, a: f64, lean: f64) -> (Img, Img) {
        let mut h = Img::new(side, 1);
        let mut n = Img::new(side, 3);
        let k = std::f64::consts::TAU / side as f64;
        let texel = size / side as f64;
        for y in 0..side {
            for x in 0..side {
                let (fx, fy) = (x as f64, y as f64);
                h.data[y * side + x] = (0.5 + 0.5 * (k * fx).sin() * (2.0 * k * fy).cos()) as f32;
                // ∂h/∂col and ∂h/∂row per metre, in normalised units.
                let dc = 0.5 * k * (k * fx).cos() * (2.0 * k * fy).cos() / texel;
                let dr = -0.5 * 2.0 * k * (k * fx).sin() * (2.0 * k * fy).sin() / texel;
                let v = [-(a * dc + lean), a * dr, 1.0];
                let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
                for (o, c) in n.data[(y * side + x) * 3..][..3].iter_mut().zip(v) {
                    *o = (c / len) as f32;
                }
            }
        }
        (h, n)
    }

    #[test]
    fn the_fit_reads_the_metres_the_normals_were_made_from_and_removes_the_lean() {
        let (h, n) = wave(64, 2.0, 0.05, 0.2);
        let (a, bx, by, r, axes) = fit(&h, &n, 2.0 / 64.0);
        // The fourth-order difference reads a sampled sine's slope within a hundredth here.
        assert!((a / 0.05 - 1.0).abs() < 0.01, "{a}");
        assert!((bx - 0.2).abs() < 0.01 && by.abs() < 0.01, "{bx} {by}");
        assert!(r > 0.99, "{r}");
        assert!((axes[0] / a - 1.0).abs() < 0.05, "{axes:?}");
    }

    #[test]
    fn a_tilt_taken_off_leaves_the_metres_and_no_lean() {
        let (h, mut n) = wave(64, 2.0, 0.05, 0.2);
        let lean = fits(std::slice::from_ref(&h), std::slice::from_ref(&n), 2.0).lean;
        crate::normal::untilt(&mut n, lean);
        let (a, bx, by, _, _) = fit(&h, &n, 2.0 / 64.0);
        assert!((a / 0.05 - 1.0).abs() < 0.01, "{a}");
        assert!(bx.abs() < 1e-3 && by.abs() < 1e-3, "{bx} {by}");
    }

    #[test]
    fn the_steepest_slope_is_the_waves() {
        // `0.05 · h` over 2 m: the steepest slope is `0.05 · k / texel = 0.05 π` where sin(kx) and sin(2ky) are one.
        let (h, _) = wave(64, 2.0, 0.05, 0.0);
        let s = steepest(&h, 0.05, 2.0 / 64.0);
        let law = 0.05 * std::f64::consts::PI;
        assert!(s > 0.9 * law && s <= 1.0 * law, "{s} against {law}");
        assert_eq!(steepest(&Img::new(1, 1), 0.05, 2.0), 0.0);
    }

    #[test]
    fn a_map_with_its_rows_flipped_is_seen_by_its_axes() {
        let (h, mut n) = wave(64, 2.0, 0.05, 0.0);
        for t in n.data.chunks_exact_mut(3) {
            t[1] = -t[1];
        }
        let (_, _, _, _, axes) = fit(&h, &n, 2.0 / 64.0);
        assert!(axes[0] > 0.0 && axes[1] < 0.0, "{axes:?}");
    }

    #[test]
    fn the_confirmed_height_is_the_source_where_every_fit_agrees_and_scales_each_octave_by_its_own()
    {
        let (h, n) = wave(64, 2.0, 0.05, 0.0);
        let heights = mips::chain(&h);
        let normals = mips::chain(&n);
        let f = fits(&heights, &normals, 2.0);
        assert_eq!(f.amplitude_mips_m.len(), 3, "64, 32, 16");
        // Every fit one amplitude: the confirmed height is the source, its range that amplitude.
        let even = Fits {
            amplitude_mips_m: vec![0.05; 3],
            ..f.clone()
        };
        let (c, span) = confirmed(&heights, &even);
        assert!((span - 0.05).abs() < 1e-4, "{span}");
        for (a, b) in c.data.iter().zip(&h.data) {
            assert!((a - b).abs() < 1e-3, "{a} {b}");
        }
        // A finest fit of nought keeps only what the coarser mips carry: a smoother, lower height.
        let coarse_only = Fits {
            amplitude_mips_m: vec![0.0, 0.05, 0.05],
            ..f.clone()
        };
        assert!(confirmed(&heights, &coarse_only).1 < span);
        // The measurement: the metres read back, the octaves, the bound.
        let (c, span) = confirmed(&heights, &f);
        let chain = mips::chain(&c);
        let r = measure(&chain, span, f.clone(), &normals, 2.0, &c.data);
        assert!(!r.refused, "{r:?}");
        assert!((r.confirmed_fit[0] - 1.0).abs() < 0.03, "{r:?}");
        assert_eq!(r.octave_spread.len(), chain.len() - 1);
        assert_eq!(r.height_decoded_rms, 0.0);
        // The same shape at forty times the metres passes the bound.
        let r = measure(&chain, 40.0 * span, f, &normals, 2.0, &c.data);
        assert!(r.swing_m > SWING_BOUND_M && r.refused, "{r:?}");
    }

    #[test]
    fn the_upsampling_keeps_a_flat_level_and_wraps() {
        let mut level = Img::new(2, 1);
        level.data.copy_from_slice(&[1.0, 1.0, 1.0, 1.0]);
        assert!(upsample(&level, 8).iter().all(|v| (v - 1.0).abs() < 1e-6));
        level.data.copy_from_slice(&[0.0, 1.0, 0.0, 1.0]);
        let up = upsample(&level, 4);
        // The first texel centre sits a quarter texel left of the coarse centre 0: it reads a quarter of its wrapped
        // neighbour.
        assert!((up[0] - 0.25).abs() < 1e-6, "{up:?}");
    }
}
