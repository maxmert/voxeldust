//! Block compression and ITS CHECK: BC7 (colour + height in sRGB, or the surface words linear) and BC5 (the normal's x, y),
//! each mip compressed and then DECODED BACK, its mean compared with the source mip's (the surface design §6.1: "verify the
//! decoded mean of every mip"). A mip smaller than one 4 × 4 block is tiled (wrapping) to fill the block, as the GPU reads
//! only its own texels of it.

use crate::Img;
use crate::colour::{linear_to_srgb, srgb_to_linear};

/// How the first three channels are encoded: sRGB (colour) or linear (normal, surface words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Transfer {
    Srgb,
    Linear,
}

/// The 8-bit texels (RGBA) of a 4-channel image in [0, 1], tiled to at least one 4 × 4 block.
fn rgba8(img: &Img, transfer: Transfer) -> (Vec<u8>, usize) {
    let side = img.side.max(4);
    let mut out = vec![0u8; side * side * 4];
    for y in 0..side {
        for x in 0..side {
            let src = ((y % img.side) * img.side + x % img.side) * img.channels;
            for c in 0..4 {
                let v = if c < img.channels {
                    img.data[src + c]
                } else {
                    1.0
                };
                let v = match (transfer, c < 3) {
                    (Transfer::Srgb, true) => linear_to_srgb(v),
                    _ => v.clamp(0.0, 1.0),
                };
                out[(y * side + x) * 4 + c] = (v * 255.0).round() as u8;
            }
        }
    }
    (out, side)
}

/// One mip's BC7 blocks (`alpha`: the fourth channel carries data, e.g. the height).
pub fn bc7(img: &Img, transfer: Transfer, alpha: bool) -> Vec<u8> {
    bc7_at(img, transfer, alpha, false)
}

/// ★ THE SLOWER PROFILE (2026-12-18, the weather's scans): a mip whose decoded mean misses [`crate::manifest::MEAN_TOLERANCE`]
/// at the basic profile is encoded again at the slow one — MEASURED: Snow With Forest Litter's (bright snow over dark litter)
/// missed by 0.0118. A mip that passes keeps the basic profile's bytes.
pub fn bc7_slow(img: &Img, transfer: Transfer, alpha: bool) -> Vec<u8> {
    bc7_at(img, transfer, alpha, true)
}

fn bc7_at(img: &Img, transfer: Transfer, alpha: bool, slow: bool) -> Vec<u8> {
    let (texels, side) = rgba8(img, transfer);
    let surface = intel_tex_2::RgbaSurface {
        width: side as u32,
        height: side as u32,
        stride: (side * 4) as u32,
        data: &texels,
    };
    let settings = match (alpha, slow) {
        (true, false) => intel_tex_2::bc7::alpha_basic_settings(),
        (true, true) => intel_tex_2::bc7::alpha_slow_settings(),
        (false, false) => intel_tex_2::bc7::opaque_basic_settings(),
        (false, true) => intel_tex_2::bc7::opaque_slow_settings(),
    };
    intel_tex_2::bc7::compress_blocks(&settings, &surface)
}

/// One mip's BC5 blocks from a 2-channel image of encoded values in [0, 1].
pub fn bc5(img: &Img) -> Vec<u8> {
    let side = img.side.max(4);
    let mut texels = vec![0u8; side * side * 2];
    for y in 0..side {
        for x in 0..side {
            let src = ((y % img.side) * img.side + x % img.side) * img.channels;
            for c in 0..2 {
                texels[(y * side + x) * 2 + c] =
                    (img.data[src + c].clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }
    }
    let surface = intel_tex_2::RgSurface {
        width: side as u32,
        height: side as u32,
        stride: (side * 2) as u32,
        data: &texels,
    };
    intel_tex_2::bc5::compress_blocks(&surface)
}

/// The mean of BC7 blocks' first `channels` channels over a `side` × `side` mip, decoded (sRGB decoded to linear).
pub fn bc7_mean(blocks: &[u8], side: usize, transfer: Transfer, channels: usize) -> Vec<f64> {
    decoded_mean(
        blocks,
        side,
        4,
        channels,
        |block, out| bcdec_rs::bc7(block, out, 16),
        transfer,
    )
}

/// One channel of BC7 blocks decoded texel by texel over a `side` × `side` mip, its encoded value in [0, 1] (no transfer:
/// the alpha, which BC7's sRGB form leaves linear).
pub fn bc7_channel(blocks: &[u8], side: usize, channel: usize) -> Vec<f32> {
    let padded = side.max(4);
    let per_row = padded / 4;
    let mut texels = vec![0.0f32; side * side];
    let mut out = [0u8; 64];
    for (b, block) in blocks.chunks_exact(16).enumerate() {
        bcdec_rs::bc7(block, &mut out, 16);
        let (bx, by) = ((b % per_row) * 4, (b / per_row) * 4);
        for ty in 0..4 {
            for tx in 0..4 {
                if bx + tx < side && by + ty < side {
                    texels[(by + ty) * side + bx + tx] =
                        f32::from(out[(ty * 4 + tx) * 4 + channel]) / 255.0;
                }
            }
        }
    }
    texels
}

/// The mean of BC5 blocks' two channels over a `side` × `side` mip, decoded (encoded values in [0, 1]).
pub fn bc5_mean(blocks: &[u8], side: usize) -> Vec<f64> {
    decoded_mean(
        blocks,
        side,
        2,
        2,
        |block, out| bcdec_rs::bc5(block, out, 8, false),
        Transfer::Linear,
    )
}

fn decoded_mean(
    blocks: &[u8],
    side: usize,
    texel_bytes: usize,
    channels: usize,
    decode: impl Fn(&[u8], &mut [u8]),
    transfer: Transfer,
) -> Vec<f64> {
    let padded = side.max(4);
    let per_row = padded / 4;
    let mut sum = vec![0.0f64; channels];
    let mut out = vec![0u8; 16 * texel_bytes];
    for (b, block) in blocks.chunks_exact(16).enumerate() {
        decode(block, &mut out);
        let (bx, by) = ((b % per_row) * 4, (b / per_row) * 4);
        for ty in 0..4 {
            for tx in 0..4 {
                if bx + tx >= side || by + ty >= side {
                    continue;
                }
                let t = &out[(ty * 4 + tx) * texel_bytes..];
                for (c, s) in sum.iter_mut().enumerate() {
                    let v = f32::from(t[c]) / 255.0;
                    let v = if transfer == Transfer::Srgb && c < 3 {
                        srgb_to_linear(v)
                    } else {
                        v
                    };
                    *s += f64::from(v);
                }
            }
        }
    }
    let n = (side * side) as f64;
    sum.into_iter().map(|s| s / n).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_compressed_mip_decodes_to_its_own_mean() {
        let mut img = Img::new(16, 4);
        for (i, t) in img.data.chunks_exact_mut(4).enumerate() {
            let v = (i % 16) as f32 / 15.0;
            t.copy_from_slice(&[0.2 + 0.1 * v, 0.15, 0.1 + 0.05 * v, v]);
        }
        let blocks = bc7(&img, Transfer::Srgb, true);
        assert_eq!(blocks.len(), 16 * 16);
        let mean = bc7_mean(&blocks, 16, Transfer::Srgb, 4);
        for (a, b) in mean.iter().zip(img.mean()) {
            assert!((a - b).abs() < 0.01, "{a} against {b}");
        }
    }

    #[test]
    fn a_channel_decodes_texel_by_texel() {
        let mut img = Img::new(8, 4);
        for (i, t) in img.data.chunks_exact_mut(4).enumerate() {
            t.copy_from_slice(&[0.3, 0.3, 0.3, (i % 8) as f32 / 7.0]);
        }
        let alpha = bc7_channel(&bc7(&img, Transfer::Srgb, true), 8, 3);
        for (d, s) in alpha.iter().zip(img.data.chunks_exact(4)) {
            assert!((d - s[3]).abs() < 0.02, "{d} against {}", s[3]);
        }
    }

    #[test]
    fn a_mip_under_one_block_is_tiled_and_read_back_alone() {
        let img = Img {
            side: 2,
            channels: 2,
            data: vec![0.2, 0.8, 0.4, 0.6, 0.6, 0.4, 0.8, 0.2],
        };
        let blocks = bc5(&img);
        assert_eq!(blocks.len(), 16);
        let mean = bc5_mean(&blocks, 2);
        assert!(
            (mean[0] - 0.5).abs() < 0.01 && (mean[1] - 0.5).abs() < 0.01,
            "{mean:?}"
        );
    }
}
