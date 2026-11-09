//! ★ THE HEIGHTS' DISTRIBUTIONS (ruling B217, the coverage-kept height blend): each layer's height — the colour's alpha — at
//! every mip, decoded from the library's own colour array, and its distribution as the share of texels at or under each of
//! [`CDF_POINTS`] even heights over `[0, 1]`. The shader maps a read height through it to its QUANTILE, which is uniform
//! over the layer whatever the scan's own spread, so a class shown where its quantile passes a threshold covers exactly its
//! share at every mip (a mip's heights blur toward the mean; its own table keeps the coverage).
//!
//! **Example.** A rock scan whose heights crowd at 0.45–0.55 at mip 9: the table there rises from nought to one across
//! those few points, so a pixel at 0.50 reads a quantile near a half, and a rock share of 0.3 shows where the quantile
//! passes 0.7 — three tenths of the ground, at that mip as at mip 0.

use std::path::Path;

/// The even heights a distribution is stated at: `k / (CDF_POINTS − 1)` for `k` in `0 ..= 64`.
pub const CDF_POINTS: usize = 65;

/// The share of `heights` (each in `[0, 1]`) at or under each of the [`CDF_POINTS`] even heights; the last is one. An empty
/// set answers a straight line (every height its own quantile).
#[must_use]
pub fn cdf(heights: &[f32]) -> Vec<f32> {
    let last = (CDF_POINTS - 1) as f32;
    if heights.is_empty() {
        return (0..CDF_POINTS).map(|k| k as f32 / last).collect();
    }
    let mut count = vec![0u64; CDF_POINTS];
    for &h in heights {
        // A height falls in the bin of the first even height at or over it.
        let k = (h.clamp(0.0, 1.0) * last).ceil() as usize;
        count[k.min(CDF_POINTS - 1)] += 1;
    }
    let total = heights.len() as f64;
    let mut run = 0u64;
    count
        .iter()
        .map(|&c| {
            run += c;
            (run as f64 / total) as f32
        })
        .collect()
}

/// ★ EVERY LAYER'S DISTRIBUTION AT EVERY MIP of a colour array the tool wrote (`ground_color.ktx2`): `[layer][mip]`, each
/// [`CDF_POINTS`] long.
///
/// # Errors
/// The file does not read as a BC7 array this tool wrote.
pub fn library_cdfs(colour: &Path) -> Result<Vec<Vec<Vec<f32>>>, String> {
    let bytes = std::fs::read(colour).map_err(|e| format!("{}: {e}", colour.display()))?;
    let reader =
        ktx2::Reader::new(&bytes[..]).map_err(|e| format!("{}: {e:?}", colour.display()))?;
    let header = reader.header();
    let layers = header.layer_count.max(1) as usize;
    let mut out = vec![Vec::new(); layers];
    for (k, level) in reader.levels().enumerate() {
        let mut data = Vec::with_capacity(level.uncompressed_byte_length as usize);
        let mut decoder = ruzstd::decoding::StreamingDecoder::new(level.data)
            .map_err(|e| format!("mip {k}: {e:?}"))?;
        std::io::Read::read_to_end(&mut decoder, &mut data).map_err(|e| format!("mip {k}: {e}"))?;
        let side = (header.pixel_width as usize >> k).max(1);
        let per_layer = data.len() / layers;
        for (l, chunk) in data.chunks_exact(per_layer).enumerate() {
            out[l].push(cdf(&crate::bc::bc7_channel(chunk, side, 3)));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The distribution counts each height at the first even height at or over it, ends at one, and is a straight line for
    /// no heights.
    #[test]
    fn a_distribution_counts_each_height_once() {
        let d = cdf(&[0.0, 0.5, 0.5, 1.0]);
        assert_eq!(d.len(), CDF_POINTS);
        assert_eq!(d[0], 0.25);
        assert_eq!(d[31], 0.25);
        assert_eq!(d[32], 0.75);
        assert_eq!(d[63], 0.75);
        assert_eq!(d[64], 1.0);
        let line = cdf(&[]);
        assert_eq!((line[0], line[32], line[64]), (0.0, 0.5, 1.0));
    }
}
