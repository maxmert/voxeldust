//! The normal map: its decoding, its check, and its variance baked into the roughness mips.
//!
//! ★ LEAN IN TOKSVIG'S FORM (the surface design §6.1, review B-8). BC5 keeps only a normal's x and y; the shader rebuilds z
//! at unit length, so a mip's averaged normal — shorter than one where the texels it averages disagree — loses that
//! shortening, and with it the spread of normals the pixel actually covers. That spread is kept as roughness: a mean
//! normal of length `|n̄|` carries the variance `σ² = (1 − |n̄|) / |n̄|` (Toksvig 2005), added to the GGX alpha of the
//! same mip, `α' = √(α² + σ²)` with `α = roughness²`, so the far ground's sheen is the near ground's mean, not a polish.

use crate::Img;

/// The unit normals of an OpenGL-convention map whose channels encode `n · 0.5 + 0.5`.
pub fn decode(map: &Img) -> Img {
    let mut out = Img::new(map.side, 3);
    for (texel, n) in map
        .data
        .chunks_exact(map.channels)
        .zip(out.data.chunks_exact_mut(3))
    {
        let v = [
            texel[0] * 2.0 - 1.0,
            texel[1] * 2.0 - 1.0,
            texel[2] * 2.0 - 1.0,
        ];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        n.copy_from_slice(&[v[0] / len, v[1] / len, v[2] / len]);
    }
    out
}

/// ★ THE SCAN'S TILT OFF (ruling B188): an OpenGL normal of slope `s` (`−n_x/n_z` along the columns, `n_y/n_z` along the
/// rows) becomes the normal of `s − lean`, unit again. A tiling height has no mean slope, so a scan's `lean` (R0's fit,
/// `crate::relief::Fits::lean`) is its camera's, never the ground's: left in, every hex tap turns it another way and a low
/// star lights the hexes apart (MEASURED: `soil_weathered` 5.7°, `snow` 12.6°; the light nearly threefold under a 12° star).
pub fn untilt(unit: &mut Img, lean: [f64; 2]) {
    let (bx, by) = (lean[0] as f32, lean[1] as f32);
    for n in unit.data.chunks_exact_mut(3) {
        let v = [n[0] + bx * n[2], n[1] - by * n[2], n[2]];
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
        n.copy_from_slice(&[v[0] / len, v[1] / len, v[2] / len]);
    }
}

/// The mean normal of a map of unit normals and its length (one for a flat map, smaller where they spread).
pub fn mean_normal(normals: &Img) -> ([f64; 3], f64) {
    let m = normals.mean();
    let len = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    ([m[0], m[1], m[2]], len)
}

/// Each roughness mip widened by its normals' variance: `rough_mips[k]` (one channel, roughness) and `normal_mips[k]`
/// (the box means of the unit normals, NOT renormalised) give the roughness the mip draws.
pub fn lean_roughness(rough_mips: &[Img], normal_mips: &[Img]) -> Vec<Img> {
    rough_mips
        .iter()
        .zip(normal_mips)
        .map(|(rough, normals)| {
            let mut out = rough.clone();
            for (r, n) in out.data.iter_mut().zip(normals.data.chunks_exact(3)) {
                let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2])
                    .sqrt()
                    .clamp(1e-4, 1.0);
                let variance = (1.0 - len) / len;
                let alpha = *r * *r;
                let widened = (alpha * alpha + variance).sqrt();
                *r = widened.sqrt().clamp(0.0, 1.0);
            }
            out
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_flat_map_points_up_and_keeps_its_roughness() {
        let mut map = Img::new(4, 3);
        for t in map.data.chunks_exact_mut(3) {
            t.copy_from_slice(&[0.5, 0.5, 1.0]);
        }
        let n = decode(&map);
        let (mean, len) = mean_normal(&n);
        assert!((mean[2] - 1.0).abs() < 1e-6 && (len - 1.0).abs() < 1e-6);
        let mut rough = Img::new(4, 1);
        rough.data.iter_mut().for_each(|r| *r = 0.5);
        let out = lean_roughness(&[rough.clone()], &[n]);
        for (a, b) in out[0].data.iter().zip(&rough.data) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn a_tilted_map_untilted_points_up() {
        // A uniform lean of (0.1, −0.2): slope −n_x/n_z = 0.1, n_y/n_z = −0.2.
        let mut unit = Img::new(2, 3);
        let len = (0.1f32 * 0.1 + 0.2 * 0.2 + 1.0).sqrt();
        for t in unit.data.chunks_exact_mut(3) {
            t.copy_from_slice(&[-0.1 / len, -0.2 / len, 1.0 / len]);
        }
        untilt(&mut unit, [0.1, -0.2]);
        for t in unit.data.chunks_exact(3) {
            assert!(
                t[0].abs() < 1e-6 && t[1].abs() < 1e-6 && (t[2] - 1.0).abs() < 1e-6,
                "{t:?}"
            );
        }
    }

    #[test]
    fn spread_normals_widen_the_roughness() {
        let mut normals = Img::new(1, 3);
        // The mean of two normals 60° apart: length cos 30°.
        let c = (30f32).to_radians().cos();
        normals.data.copy_from_slice(&[0.0, 0.0, c]);
        let mut rough = Img::new(1, 1);
        rough.data[0] = 0.3;
        let out = lean_roughness(&[rough], &[normals]);
        assert!(out[0].data[0] > 0.3, "{}", out[0].data[0]);
    }
}
