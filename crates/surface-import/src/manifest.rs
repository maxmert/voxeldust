//! The manifest (what to import, in which layer, to which colour) and the per-material pipeline with its report.

use crate::bc::{self, Transfer};
use crate::{Img, colour, image_io, mips, normal, relief};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// The largest difference allowed between a source mip's mean and its decoded mean (linear light or encoded value).
pub const MEAN_TOLERANCE: f64 = 0.01;

/// The import's input: the materials, one array layer each, in this order.
#[derive(Debug, Deserialize)]
pub struct Manifest {
    pub materials: Vec<Material>,
}

/// One material: the substance it draws, its scan in the library and the substance's colour (linear albedo).
#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct Material {
    pub kind: String,
    /// `polyhaven`, `ambientcg`, `cgaxis` or `nm` (the id: the zip's file stem, e.g. `black_beach_sand_60_86`).
    pub source: String,
    pub id: String,
    /// The scan's real size along a side, metres.
    pub real_size_m: f64,
    pub target_albedo: [f64; 3],
    /// ★ A SNOW-OVER SCAN'S OWN SNOW SHARE (the weather's scans, 2026-12-18): the share of its texels that are snow — bright
    /// (sRGB luma over 0.62) and grey (chroma under 0.12) on a 512² box copy, measured by the scratch tool `snow_share.py`
    /// — the stage of a thin snow it photographs; the ground's patchy snow keeps its mean share by it. None on any other scan.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snow_share: Option<f64>,
}

/// What the import measured for a layer.
#[derive(Debug, Serialize)]
pub struct LayerReport {
    pub layer: usize,
    pub material: Material,
    pub side: usize,
    pub mips: usize,
    /// The scan's own colour mean (linear) before the normalisation, and the contrast each channel kept.
    pub source_mean: Vec<f64>,
    pub contrast_kept: Vec<f64>,
    /// The displacement's raw range (the height is stored normalised to it).
    pub height_range: (f32, f32),
    /// The normal map's mean direction and its length (one: flat).
    pub normal_mean: [f64; 3],
    pub normal_mean_length: f64,
    /// The roughness's and the occlusion's means (the roughness before the variance is added).
    pub roughness_mean: f64,
    pub occlusion_mean: f64,
    /// The largest |decoded − source| mean over every mip and channel, per array.
    pub colour_deviation: f64,
    pub normal_deviation: f64,
    pub surface_deviation: f64,
    /// Each mip's decoded colour mean (linear), mip 0 first.
    pub colour_mip_means: Vec<[f64; 3]>,
    /// ★ EACH MIP'S CONTRAST, mip 0 first: the standard deviation of its texels' luminance in display levels (sRGB, 255 a
    /// side) — what a pixel reading that mip can show; and of its normals' slope (the box-mean normal's x and y over its
    /// z) — what the light can show. The textured pass reads a layer only where its mip still shows a level.
    pub colour_mip_levels: Vec<f64>,
    pub normal_mip_slope: Vec<f64>,
    /// ★ THE RELIEF'S MEASUREMENTS (R0, [`relief`]): the true metres, the octaves, the half-metre check.
    pub relief: relief::Relief,
}

/// The standard deviation of a mip's texels' luminance (linear colour in) in sRGB display levels.
fn luminance_levels(img: &Img) -> f64 {
    let lum: Vec<f64> = img
        .data
        .chunks_exact(img.channels)
        .map(|t| {
            let y = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
            f64::from(colour::linear_to_srgb(y)) * 255.0
        })
        .collect();
    spread(&lum)
}

/// The standard deviation of the slope the box-mean normals of a mip draw (`√(x² + y²) / z`).
fn slope_spread(normals: &Img) -> f64 {
    let slopes: Vec<f64> = normals
        .data
        .chunks_exact(3)
        .map(|n| f64::from((n[0] * n[0] + n[1] * n[1]).sqrt() / n[2].max(1e-3)))
        .collect();
    spread(&slopes)
}

fn spread(v: &[f64]) -> f64 {
    let n = v.len().max(1) as f64;
    let mean = v.iter().sum::<f64>() / n;
    (v.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / n).sqrt()
}

/// A layer's compressed mips for the three arrays, mip 0 first, and its report.
pub struct Layer {
    pub colour: Vec<Vec<u8>>,
    pub normal: Vec<Vec<u8>>,
    pub surface: Vec<Vec<u8>>,
    pub report: LayerReport,
}

/// The five maps of a scan in the library.
struct Maps {
    colour: PathBuf,
    normal: PathBuf,
    rough: PathBuf,
    /// None: the scan ships no occlusion map (CGAxis's older sets) — read as one, nothing occluded.
    occlusion: Option<PathBuf>,
    height: PathBuf,
    exr: bool,
    /// The normal map's green points down the rows (DirectX's convention), turned to OpenGL's at load.
    normal_directx: bool,
    /// The roughness path is a glossiness map, read as `1 − gloss` (CGAxis's: MEASURED on Brown Wet Mud 80 12, which
    /// ships both, the two summing to 1.000 with correlation −1.000).
    gloss: bool,
}

fn maps(library: &Path, m: &Material) -> Result<Maps, String> {
    match m.source.as_str() {
        "polyhaven" => {
            let d = library.join("cc0/polyhaven").join(&m.id);
            let f = |map: &str| d.join(format!("{}_{map}_4k.exr", m.id));
            Ok(Maps {
                colour: f("Diffuse"),
                normal: f("nor_gl"),
                rough: f("Rough"),
                occlusion: Some(f("AO")),
                height: f("Displacement"),
                exr: true,
                normal_directx: false,
                gloss: false,
            })
        }
        "ambientcg" => {
            let d = library.join("cc0/ambientcg").join(&m.id);
            let f = |map: &str| d.join(format!("{}_4K-PNG_{map}.png", m.id));
            Ok(Maps {
                colour: f("Color"),
                normal: f("NormalGL"),
                rough: f("Roughness"),
                occlusion: Some(f("AmbientOcclusion")),
                height: f("Displacement"),
                exr: false,
                normal_directx: false,
                gloss: false,
            })
        }
        // CGAxis (bought, outside git; B178 Q7): 4K PNG maps and a 16-bit TIFF height, its own folder per scan.
        "cgaxis" => {
            let d = library.join("cgaxis").join(&m.id);
            let f = |map: &str| d.join(format!("{}_{map}.png", m.id));
            if f("basecolor_diffuse").exists() {
                return Ok(Maps {
                    colour: f("basecolor_diffuse"),
                    normal: f("normal_opengl"),
                    rough: f("roughness"),
                    occlusion: Some(f("ao")),
                    height: d.join(format!("{}_height.tif", m.id)),
                    exr: false,
                    normal_directx: false,
                    gloss: false,
                });
            }
            // ★ CGAXIS'S OLDER LAYOUT (its 2019-era sets; the weather's scans bought 2026-12-18): JPEG maps, 8K or 4K, an
            // 8-bit height, no OpenGL normal — its `normal` is DirectX's (MEASURED: its green against the height's slope down
            // the rows −0.74 to −0.92 on all seven such sets, as the newer sets' DirectX `normal.png` at −0.85 and their
            // `normal_opengl.png` at +0.85) —, a glossiness map where no roughness ships, and no occlusion map on most.
            let older = |map: &str| d.join(format!("{}_{map}.jpg", m.id));
            let (rough, gloss) = if older("roughness").exists() {
                (older("roughness"), false)
            } else {
                (older("glossiness"), true)
            };
            Ok(Maps {
                colour: older("diffuse"),
                normal: older("normal"),
                rough,
                occlusion: Some(older("ao")).filter(|p| p.exists()),
                height: older("height"),
                exr: false,
                normal_directx: true,
                gloss,
            })
        }
        // ★ NATUREMANUFACTURE (the owner's packs, outside git; ruling B273): each terrain layer split into the five maps
        // (`nm/scans/<id>/`, 8-bit PNGs and a 16-bit PNG height) by the scratch converter from the pack's colour, normal and
        // Unity terrain mask, tiled 2 × 2 to the library's side.
        "nm" => {
            let d = library.join("nm/scans").join(&m.id);
            let f = |map: &str| d.join(format!("{}_{map}.png", m.id));
            Ok(Maps {
                colour: f("basecolor_diffuse"),
                normal: f("normal_opengl"),
                rough: f("roughness"),
                occlusion: Some(f("ao")),
                height: f("height"),
                exr: false,
                normal_directx: false,
                gloss: false,
            })
        }
        other => Err(format!("unknown source {other}")),
    }
}

fn load(path: &Path, exr: bool, channels: usize, srgb: bool) -> Result<Img, String> {
    let img = if exr {
        image_io::load_exr(path)?
    } else {
        image_io::load_image(path, channels, srgb)?
    };
    if img.channels < channels {
        return Err(format!(
            "{}: {} channels, {channels} wanted",
            path.display(),
            img.channels
        ));
    }
    if img.channels == channels {
        return Ok(img);
    }
    // More channels than wanted: keep the first ones.
    let mut out = Img::new(img.side, channels);
    for (t, o) in img
        .data
        .chunks_exact(img.channels)
        .zip(out.data.chunks_exact_mut(channels))
    {
        o.copy_from_slice(&t[..channels]);
    }
    Ok(out)
}

/// A material's maps loaded, checked and joined: the colour (normalised to its target) with the height in its alpha, the
/// unit normals, the roughness and the occlusion.
struct Prepared {
    colour_height: Img,
    unit: Img,
    rough: Img,
    occlusion: Img,
    source_mean: Vec<f64>,
    contrast_kept: Vec<f64>,
    height_range: (f32, f32),
    /// The scan's mean slope taken off its normals (B188).
    lean_removed: [f64; 2],
}

/// The measurements R0 reads alone (`--relief-only`): the relief's from the normalised height and the normals, with the
/// height's BC7 decoding at mip 0 (the colour encoded beside it, as the arrays hold them).
pub fn relief_only(library: &Path, m: &Material) -> Result<relief::Relief, String> {
    let mut p = prepare(library, m)?;
    let normals = mips::chain(&p.unit);
    let (fits, span) = confirm(&mut p.colour_height, &normals, m.real_size_m);
    let blocks = bc::bc7(&p.colour_height, Transfer::Srgb, true);
    let decoded = bc::bc7_channel(&blocks, p.colour_height.side, 3);
    let heights: Vec<Img> = mips::chain(&p.colour_height.channel(3));
    let mut r = relief::measure(&heights, span, fits, &normals, m.real_size_m, &decoded);
    r.lean_removed = p.lean_removed;
    Ok(r)
}

/// ★ THE CONFIRMED HEIGHT INTO THE ALPHA (R0, [`relief`]): the source height's fits against the normals, then each octave
/// scaled by its own fit, normalised, in place of the source height; its range in metres.
fn confirm(colour_height: &mut Img, normals: &[Img], real_size_m: f64) -> (relief::Fits, f64) {
    let heights = mips::chain(&colour_height.channel(3));
    let fits = relief::fits(&heights, normals, real_size_m);
    let (height, span) = relief::confirmed(&heights, &fits);
    for (t, h) in colour_height.data.chunks_exact_mut(4).zip(&height.data) {
        t[3] = *h;
    }
    (fits, span)
}

fn prepare(library: &Path, m: &Material) -> Result<Prepared, String> {
    let p = maps(library, m)?;
    let colour = load(&p.colour, p.exr, 3, true)?;
    let height_raw = load(&p.height, p.exr, 1, false)?;
    let mut rough = load(&p.rough, p.exr, 1, false)?;
    if p.gloss {
        for r in &mut rough.data {
            *r = 1.0 - *r;
        }
    }
    let occlusion = match &p.occlusion {
        Some(path) => load(path, p.exr, 1, false)?,
        None => {
            let mut one = Img::new(colour.side, 1);
            one.data.fill(1.0);
            one
        }
    };
    let mut normal_raw = load(&p.normal, p.exr, 3, false)?;
    if p.normal_directx {
        for t in normal_raw.data.chunks_exact_mut(3) {
            t[1] = 1.0 - t[1];
        }
    }
    let side = colour.side;
    for (name, img) in [
        ("height", &height_raw),
        ("roughness", &rough),
        ("occlusion", &occlusion),
        ("normal", &normal_raw),
    ] {
        if img.side != side {
            return Err(format!(
                "{}: the {name} map is {} against the colour's {side}",
                m.id, img.side
            ));
        }
    }
    // ★ TO THE LIBRARY'S SIDE: a larger scan box-halved as its mips are (colour in linear light), its normals' spread
    // under each kept texel carried into that texel's roughness by the chain's own LEAN rule.
    let (mut colour, height_raw, occlusion) = (
        to_side(colour, LIBRARY_SIDE),
        to_side(height_raw, LIBRARY_SIDE),
        to_side(occlusion, LIBRARY_SIDE),
    );
    let (unit_full, rough) = normals_to_side(normal::decode(&normal_raw), rough, LIBRARY_SIDE);
    let side = colour.side;
    let source_mean = colour.mean();
    let contrast_kept = colour::normalise(&mut colour, m.target_albedo)?;
    let height_range = height_raw.range()[0];
    // The colour and the height (normalised to its own range) as one 4-channel image.
    let span = (height_range.1 - height_range.0).max(1e-6);
    let mut colour_height = Img::new(side, 4);
    for (i, t) in colour_height.data.chunks_exact_mut(4).enumerate() {
        t[..3].copy_from_slice(&colour.data[i * 3..i * 3 + 3]);
        t[3] = (height_raw.data[i] - height_range.0) / span;
    }
    // ★ THE SCAN'S TILT OFF (B188): R0's lean at mip 0 (its joint fit with the height's metres) taken off every normal,
    // before any chain is built from them — R0's own fit then reads the lean that is left (nought: the check).
    let mut unit = unit_full;
    let lean_removed = relief::fits(
        &[colour_height.channel(3)],
        std::slice::from_ref(&unit),
        m.real_size_m,
    )
    .lean;
    normal::untilt(&mut unit, lean_removed);
    Ok(Prepared {
        colour_height,
        lean_removed,
        unit,
        rough,
        occlusion,
        source_mean,
        contrast_kept,
        height_range,
    })
}

/// ★ THE LIBRARY'S SIDE (ruling B178 Q8: 4K textures): a larger scan is halved to it at load.
pub const LIBRARY_SIDE: usize = 4096;

/// A map box-halved until it is no wider than `max` ([`LIBRARY_SIDE`]).
fn to_side(mut img: Img, max: usize) -> Img {
    while img.side > max {
        img = mips::halve(&img);
    }
    img
}

/// The unit normals and the roughness halved together until no wider than `max` ([`LIBRARY_SIDE`]): each kept texel's normal the
/// box mean renormalised, its roughness the box mean widened by the mean's shortening (the chain's LEAN,
/// [`normal::lean_roughness`]), so the spread the dropped level drew is kept as roughness.
fn normals_to_side(mut unit: Img, mut rough: Img, max: usize) -> (Img, Img) {
    while unit.side > max {
        let means = mips::halve(&unit);
        rough = normal::lean_roughness(&[mips::halve(&rough)], std::slice::from_ref(&means))
            .swap_remove(0);
        unit = means;
        for n in unit.data.chunks_exact_mut(3) {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            n.iter_mut().for_each(|v| *v /= len);
        }
    }
    (unit, rough)
}

/// ★ ONE BLOCK FITTED TO ITS MEAN (2026-12-18): a mip of one BC7 block (4² or less) whose decoded mean misses
/// [`MEAN_TOLERANCE`] at every profile — MEASURED: Snow With Forest Litter's last mip, one texel near white, decoded 0.0118
/// off (the block's endpoint precision) — is encoded with each channel's input stepped by whole 8-bit levels (±8, one channel at
/// a time, twice over), keeping the encoding whose decoded mean lies nearest the mip's own.
fn one_block_fit(img: &Img, transfer: Transfer, alpha: bool, channels: usize) -> (Vec<u8>, Vec<f64>) {
    let target = img.mean();
    let shifted = |delta: &[i32; 4]| {
        let mut out = img.clone();
        for t in out.data.chunks_exact_mut(img.channels) {
            for (c, v) in t.iter_mut().enumerate().take(4) {
                let step = f64::from(delta[c]) / 255.0;
                *v = if c < 3 && transfer == Transfer::Srgb {
                    colour::srgb_to_linear((f64::from(colour::linear_to_srgb(*v)) + step).clamp(0.0, 1.0) as f32)
                } else {
                    (f64::from(*v) + step).clamp(0.0, 1.0) as f32
                };
            }
        }
        out
    };
    let score = |d: &[f64]| {
        d.iter()
            .zip(&target)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max)
    };
    let encode = |delta: &[i32; 4]| {
        let blocks = bc::bc7_slow(&shifted(delta), transfer, alpha);
        let decoded = bc::bc7_mean(&blocks, img.side, transfer, channels);
        (blocks, decoded)
    };
    let mut delta = [0i32; 4];
    let mut best = encode(&delta);
    for _ in 0..2 {
        for c in 0..channels.min(4) {
            for d in -8..=8 {
                let mut trial = delta;
                trial[c] = d;
                let got = encode(&trial);
                if score(&got.1) < score(&best.1) {
                    best = got;
                    delta = trial;
                }
            }
        }
    }
    best
}

/// Imports one material as array layer `layer`.
pub fn import(library: &Path, m: &Material, layer: usize) -> Result<Layer, String> {
    let Prepared {
        colour_height,
        unit,
        rough,
        occlusion,
        source_mean,
        contrast_kept,
        height_range,
        lean_removed,
    } = prepare(library, m)?;
    let mut colour_height = colour_height;
    let side = colour_height.side;
    // The normals: unit vectors, their box means kept unnormalised for the variance.
    let (normal_mean, normal_mean_length) = normal::mean_normal(&unit);
    let normal_mips = mips::chain(&unit);
    let (source_fits, span) = confirm(&mut colour_height, &normal_mips, m.real_size_m);
    let colour_mips = mips::chain(&colour_height);
    let rough_mips = normal::lean_roughness(&mips::chain(&rough), &normal_mips);
    let occlusion_mips = mips::chain(&occlusion);

    let mut layer_out = Layer {
        colour: Vec::new(),
        normal: Vec::new(),
        surface: Vec::new(),
        report: LayerReport {
            layer,
            material: m.clone(),
            side,
            mips: colour_mips.len(),
            source_mean,
            contrast_kept,
            height_range,
            normal_mean,
            normal_mean_length,
            roughness_mean: rough.mean()[0],
            occlusion_mean: occlusion.mean()[0],
            colour_deviation: 0.0,
            normal_deviation: 0.0,
            surface_deviation: 0.0,
            colour_mip_means: Vec::new(),
            colour_mip_levels: colour_mips.iter().map(luminance_levels).collect(),
            normal_mip_slope: normal_mips.iter().map(slope_spread).collect(),
            // Measured below, once mip 0's height is decoded.
            relief: relief::Relief::default(),
        },
    };
    let mut decoded_height = Vec::new();
    let worst = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max)
    };
    for k in 0..colour_mips.len() {
        let s = colour_mips[k].side;
        // Colour + height: BC7, sRGB (the slower profile where the basic one misses the mean).
        let mut blocks = bc::bc7(&colour_mips[k], Transfer::Srgb, true);
        let mut decoded = bc::bc7_mean(&blocks, s, Transfer::Srgb, 4);
        if worst(&decoded, &colour_mips[k].mean()) > MEAN_TOLERANCE {
            blocks = bc::bc7_slow(&colour_mips[k], Transfer::Srgb, true);
            decoded = bc::bc7_mean(&blocks, s, Transfer::Srgb, 4);
        }
        if worst(&decoded, &colour_mips[k].mean()) > MEAN_TOLERANCE && s <= 4 {
            (blocks, decoded) = one_block_fit(&colour_mips[k], Transfer::Srgb, true, 4);
        }
        if k == 0 {
            // The relief's height as the GPU will read it (R0).
            decoded_height = bc::bc7_channel(&blocks, s, 3);
        }
        let r = &mut layer_out.report;
        let d = worst(&decoded, &colour_mips[k].mean());
        if d > MEAN_TOLERANCE {
            eprintln!("{}: the colour's mip {k} ({s}²) decodes {d:.4} off its mean", m.id);
        }
        r.colour_deviation = r.colour_deviation.max(d);
        r.colour_mip_means
            .push([decoded[0], decoded[1], decoded[2]]);
        layer_out.colour.push(blocks);
        // The normal: the box mean renormalised, its x and y encoded.
        let mut xy = Img::new(s, 2);
        for (n, o) in normal_mips[k]
            .data
            .chunks_exact(3)
            .zip(xy.data.chunks_exact_mut(2))
        {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-6);
            o.copy_from_slice(&[n[0] / len * 0.5 + 0.5, n[1] / len * 0.5 + 0.5]);
        }
        let blocks = bc::bc5(&xy);
        let decoded = bc::bc5_mean(&blocks, s);
        let r = &mut layer_out.report;
        let d = worst(&decoded, &xy.mean());
        if d > MEAN_TOLERANCE {
            eprintln!("{}: the normal's mip {k} ({s}²) decodes {d:.4} off its mean", m.id);
        }
        r.normal_deviation = r.normal_deviation.max(d);
        layer_out.normal.push(blocks);
        // The surface words: roughness (with the normals' variance), occlusion; porosity reserved (nought) until the
        // substance law states it.
        let mut surface = Img::new(s, 4);
        for (i, t) in surface.data.chunks_exact_mut(4).enumerate() {
            t.copy_from_slice(&[rough_mips[k].data[i], occlusion_mips[k].data[i], 0.0, 1.0]);
        }
        let mut blocks = bc::bc7(&surface, Transfer::Linear, false);
        let mut decoded = bc::bc7_mean(&blocks, s, Transfer::Linear, 2);
        if worst(&decoded, &surface.mean()[..2]) > MEAN_TOLERANCE {
            blocks = bc::bc7_slow(&surface, Transfer::Linear, false);
            decoded = bc::bc7_mean(&blocks, s, Transfer::Linear, 2);
        }
        let r = &mut layer_out.report;
        let d = worst(&decoded, &surface.mean()[..2]);
        if d > MEAN_TOLERANCE {
            eprintln!("{}: the surface's mip {k} ({s}²) decodes {d:.4} off its mean", m.id);
        }
        r.surface_deviation = r.surface_deviation.max(d);
        layer_out.surface.push(blocks);
    }
    layer_out.report.relief = relief::measure(
        &colour_mips.iter().map(|c| c.channel(3)).collect::<Vec<_>>(),
        span,
        source_fits,
        &normal_mips,
        m.real_size_m,
        &decoded_height,
    );
    layer_out.report.relief.lean_removed = lean_removed;
    let r = &layer_out.report;
    let worst_deviation = r
        .colour_deviation
        .max(r.normal_deviation)
        .max(r.surface_deviation);
    if worst_deviation > MEAN_TOLERANCE {
        return Err(format!(
            "{}: a compressed mip's decoded mean is {worst_deviation:.4} off its source (tolerance {MEAN_TOLERANCE})",
            m.id
        ));
    }
    Ok(layer_out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A 4 × 4 map of unit normals tilted ±0.6 in x by column parity, flat roughness 0.3.
    fn spread_normals() -> (Img, Img) {
        let mut unit = Img::new(4, 3);
        for (i, n) in unit.data.chunks_exact_mut(3).enumerate() {
            let x = if i % 2 == 0 { 0.6 } else { -0.6 };
            n.copy_from_slice(&[x, 0.0, 0.8]);
        }
        let mut rough = Img::new(4, 1);
        rough.data.fill(0.3);
        (unit, rough)
    }

    #[test]
    fn a_wider_scan_halves_to_the_side_keeping_its_spread_as_roughness() {
        let (unit, rough) = spread_normals();
        let (u, r) = normals_to_side(unit, rough, 2);
        assert_eq!((u.side, r.side), (2, 2));
        for n in u.data.chunks_exact(3) {
            // The box mean of ±0.6 is straight up, renormalised.
            assert!((n[0].abs() + n[1].abs()) < 1e-6 && (n[2] - 1.0).abs() < 1e-6, "{n:?}");
        }
        // The dropped level's spread (mean length 0.8: σ² 0.25) widens 0.3: √√(0.3⁴ + 0.25) ≈ 0.7128.
        for v in &r.data {
            assert!((v - 0.7128).abs() < 1e-3, "{v}");
        }
    }

    #[test]
    fn a_scan_at_the_side_is_kept_as_it_is() {
        let (unit, rough) = spread_normals();
        let (u, r) = normals_to_side(unit.clone(), rough.clone(), 4);
        assert_eq!(u.data, unit.data);
        assert_eq!(r.data, rough.data);
        assert_eq!(to_side(rough.clone(), 4).data, rough.data);
        assert_eq!(to_side(rough, 1).side, 1);
    }
}
