//! Reading the library's scans as linear f32 images: Poly Haven's half-float EXR maps (colour and normal as R, G, B; the
//! grey maps as one `Y` channel), ambientCG's and CGAxis's PNG maps (the colour sRGB-encoded, the others linear) and
//! CGAxis's 16-bit grey TIFF heights.

use crate::Img;
use crate::colour::srgb_to_linear;
use std::path::Path;

/// An EXR map's channels in the order R, G, B (or its single grey channel), as one image.
pub fn load_exr(path: &Path) -> Result<Img, String> {
    use exr::prelude::*;
    let image = read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_file(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let size = image.layer_data.size;
    let (w, h) = (size.width(), size.height());
    let list = &image.layer_data.channel_data.list;
    let named = |n: &str| list.iter().find(|c| c.name.eq(n));
    let order: Vec<&AnyChannel<FlatSamples>> =
        match (named("R"), named("G"), named("B"), named("Y")) {
            (Some(r), Some(g), Some(b), _) => vec![r, g, b],
            (_, _, _, Some(y)) => vec![y],
            _ => {
                return Err(format!(
                    "{}: neither R, G, B nor Y channels",
                    path.display()
                ));
            }
        };
    square(path, w, h)?;
    let mut img = Img::new(w, order.len());
    for (c, channel) in order.iter().enumerate() {
        for (i, v) in channel.sample_data.values_as_f32().enumerate() {
            img.data[i * order.len() + c] = v;
        }
    }
    Ok(img)
}

/// A PNG or TIFF map (the format by its extension) as `channels` (3: R, G, B; 1: the first channel) linear values in
/// [0, 1]; `srgb` decodes the colour.
pub fn load_image(path: &Path, channels: usize, srgb: bool) -> Result<Img, String> {
    let decoded = image::ImageReader::open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .decode()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .to_rgba32f();
    let (w, h) = (decoded.width() as usize, decoded.height() as usize);
    square(path, w, h)?;
    let mut img = Img::new(w, channels);
    for (texel, out) in decoded
        .as_raw()
        .chunks_exact(4)
        .zip(img.data.chunks_exact_mut(channels))
    {
        for (c, o) in out.iter_mut().enumerate() {
            *o = if srgb {
                srgb_to_linear(texel[c])
            } else {
                texel[c]
            };
        }
    }
    Ok(img)
}

/// A scan must be a power-of-two square (the mips' box tiles it exactly).
fn square(path: &Path, w: usize, h: usize) -> Result<(), String> {
    if w != h || !w.is_power_of_two() {
        return Err(format!(
            "{}: {w} × {h} is not a power-of-two square",
            path.display()
        ));
    }
    Ok(())
}
