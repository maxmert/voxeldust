//! ★ THE GROUND MATERIALS' IMPORT TOOL (the surface design `docs/investigation/2026-11-02/surface_design.md` §6.1; rulings
//! B174, B178 Q7 and Q8). Offline and Tier-B: it reads the picked scans from the asset library (outside git,
//! `docs/investigation/2026-11-03/ground_material_picks.md`) and writes the arrays the client ships.
//!
//! For each material, in the manifest's order (one array layer each):
//! - **the colour** (linear light) is normalised to its substance's colour: the scan's mean is moved onto the target by a
//!   per-channel scale, then, where that would leave the unit range (a bright kind such as snow), an AFFINE REMAP ABOUT
//!   THE MEAN pulls the extremes in — the mean stays exactly the target and no texel is clipped ([`colour`]);
//! - **the height** (the scan's displacement, normalised to its own range) rides in the colour's alpha;
//! - **the mips** are 2 × 2 box means in linear light, so every mip's mean is the scan's mean ([`mips`]);
//! - **the normal map** (OpenGL convention) is checked to point up on average, and its lost length at each mip — the
//!   normals' variance a mip averages away — is BAKED INTO THAT MIP'S ROUGHNESS (Toksvig's form of LEAN), since BC5 keeps
//!   only x and y and the shader rebuilds a unit z ([`normal`]);
//! - **the arrays** are BC7 (colour + height, sRGB), BC5 (normal) and BC7 (roughness, occlusion; linear), each mip DECODED
//!   BACK and its mean compared with the source mip's ([`bc`]), and written as KTX2 with zstd supercompression ([`ktx2`]);
//! - **the sidecar** (`ground_materials.json`) states each layer's source, real size, target, measured means and ranges.
//!
//! **Example.** Rock Face 03 (Poly Haven, 2.7 m) for the weathered rock face at the paint's albedo (0.30, 0.29, 0.27): its
//! 4 096² colour mean is measured and moved onto the target; its 13 mips are box means; each BC7 mip decodes to the target
//! within the tolerance; the layer goes to `ground_color.ktx2` layer 0, its normal to `ground_normal.ktx2` layer 0.

pub mod bc;
pub mod colour;
pub mod height;
pub mod image_io;
pub mod ktx2;
pub mod manifest;
pub mod mips;
pub mod normal;
pub mod relief;

/// A square, power-of-two image of `channels` f32 channels a texel, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct Img {
    pub side: usize,
    pub channels: usize,
    pub data: Vec<f32>,
}

impl Img {
    /// A zeroed image.
    pub fn new(side: usize, channels: usize) -> Img {
        Img {
            side,
            channels,
            data: vec![0.0; side * side * channels],
        }
    }

    /// The mean of each channel, summed in f64.
    pub fn mean(&self) -> Vec<f64> {
        let mut sum = vec![0.0f64; self.channels];
        for texel in self.data.chunks_exact(self.channels) {
            for (s, v) in sum.iter_mut().zip(texel) {
                *s += f64::from(*v);
            }
        }
        let n = (self.side * self.side) as f64;
        sum.into_iter().map(|s| s / n).collect()
    }

    /// The smallest and largest value of each channel.
    pub fn range(&self) -> Vec<(f32, f32)> {
        let mut r = vec![(f32::INFINITY, f32::NEG_INFINITY); self.channels];
        for texel in self.data.chunks_exact(self.channels) {
            for (m, v) in r.iter_mut().zip(texel) {
                m.0 = m.0.min(*v);
                m.1 = m.1.max(*v);
            }
        }
        r
    }

    /// One channel as its own image.
    pub fn channel(&self, c: usize) -> Img {
        Img {
            side: self.side,
            channels: 1,
            data: self
                .data
                .iter()
                .skip(c)
                .step_by(self.channels)
                .copied()
                .collect(),
        }
    }
}
