//! ★ THE GROUND MATERIALS (the surface design `docs/investigation/2026-11-02/surface_design.md` §6; rulings B174, B178):
//! the import tool's three KTX2 arrays (`vd-surface-import`: colour + height BC7 sRGB, normal BC5, roughness + occlusion
//! BC7 linear; one layer a material, in its manifest's order) as three images every ground material binds, beside the
//! detail atlas. The arrays live in the asset library outside git; `VD_GROUND_LIBRARY` names the folder that holds them
//! (the tool's output). Without it — or with a file that does not read — each binds a 1 × 1 stand-in and the ground
//! draws as before.
//!
//! ★ THE LAYERS: the tool's sidecar (`ground_materials.json`, `vd_client::ground_lattice::sidecar_layers`) names each layer's
//! kind, period and colour; with all three arrays loaded and as many layers in each as the sidecar names, the detail atlas
//! takes them (`DetailAtlas::set_layers`) and every piece that lands carries its lattice words — else no layer is held and
//! the ground draws its paint untextured.
//!
//! ★ THE COST BENCH (M1's first item, §6.3 item 14): `VD_SURFACE_BENCH=k` makes every ground pixel take `k` reads of the
//! arrays at the scale and with the derivatives the textured pass will use, folded into its colour at a weight held at
//! nought in the material's uniform (a value the compiler cannot know) — the picture does not change, the GPU pays the
//! reads. The GPU clock's stages price them against `k = 0` at the stands before the textured pass is built.

use bevy::asset::RenderAssetUsages;
use bevy::image::{
    CompressedImageFormats, ImageAddressMode, ImageFilterMode, ImageSampler,
    ImageSamplerDescriptor, ImageType,
};
use bevy::prelude::*;
use bevy::render::render_resource::{
    Extent3d, TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};

/// The colour and height array (BC7, sRGB).
pub(crate) const GROUND_COLOUR: Handle<Image> =
    bevy::asset::uuid_handle!("7b0c2f4e-3a1d-4c8e-9f2b-5d6e7a8b9c01");
/// The normal array (BC5, the OpenGL convention's x and y).
pub(crate) const GROUND_NORMAL: Handle<Image> =
    bevy::asset::uuid_handle!("7b0c2f4e-3a1d-4c8e-9f2b-5d6e7a8b9c02");
/// The surface words' array (BC7 linear: roughness with the normals' variance, occlusion).
pub(crate) const GROUND_SURFACE: Handle<Image> =
    bevy::asset::uuid_handle!("7b0c2f4e-3a1d-4c8e-9f2b-5d6e7a8b9c03");

/// The folder holding the import tool's arrays.
const LIBRARY_ENV: &str = "VD_GROUND_LIBRARY";
/// The cost bench's reads a ground pixel (nought: none).
const BENCH_ENV: &str = "VD_SURFACE_BENCH";
/// ★ THE PARTS' PRICE (a bench switch, never the product's): bits that leave a part of the textured read out, so the GPU
/// clock prices each — 1 the normal and surface arrays, 2 the second plane, 4 every hex tap but the heaviest; 8 the
/// diagnosis (red the layers' near share, green the textured share, blue ten times the texture's deviation); 32 the second
/// scale not read; 64 the second scale's colour alone; 256 no haze cut (every layer read to its last shown mip); 512 the
/// haze's transmittance painted as a grey (one: none of the ground's light lost); 1024 THE RELIEF BLINKS (gone with rung
/// 0's sink under it for four seconds, back for four — its pictures and price inside one login); 2048 the relief's pixels
/// tinted; 8192 the relief's height painted (grey a half, ten times the metres, red over and blue under); 16384 THE RELIEF'S
/// CAST BLINKS (its nodes out of the shadow map alone, rung 0's sink kept there, four seconds out and four in); 32768 THE
/// TEXTURES' OWN SHADOW BLINKS (B187, four seconds out, four in); 65536 that shadow painted as a grey; 524288 each class
/// painted by its kind (the cover's kind a false colour, `ladder_fade.wesl`'s `kind_paint`); 1048576 no rock by the pixel's own
/// slope (the blotch note's option (a), with `VD_BENCH_SOIL_ROCK=1`); 8388608 the canopy's word painted (T2a: green the
/// crowns' cover, red its broad-leaf share); ★ 268435456 the canopy term's floor alone and 1073741824 its crowns alone (B369's
/// bench); and 128 THE
/// BLINK — the textured ground on for four seconds and off for four, so its price is read inside one login: MEASURED
/// (2026-11-03) the pass times fall for about a minute after a login while the ground is thinned (B127), so readings are
/// taken after it settles and folded on the period, never split by their thirds.
const PARTS_ENV: &str = "VD_SURFACE_PARTS_OFF";

/// ★ THE NO-SLOPE-ROCK BIT (1048576, the blotch note's option (a); THE DEFAULT since ruling B256): set while the soil law places
/// the rock (`vd_client::ecotone::slope_rock_off`), so the shader draws no rock by the pixel's own slope.
const NO_SLOPE_ROCK: u32 = 1_048_576;

/// ★ THE SNOW'S PATCHY STAGES (the weather's CGAxis scans, 2026-12-18; the weather design §19.3): the ground draws a thin snow
/// by its photographed stages and by Niu & Yang's share at a point, and the light pass leaves the season's snow it drew alone;
/// `VD_SNOW_STAGES=0` the before (the snow scan over the cover, the light pass's dusting over it), a bench's control.
pub(crate) fn snow_stages() -> bool {
    std::env::var("VD_SNOW_STAGES").map_or(true, |v| v != "0")
}

/// The surface word's parts: the bench's parts left out, with option (a)'s bit while the soil law places the rock.
pub(crate) fn surface_parts() -> u32 {
    surface_parts_off()
        | if vd_client::ecotone::slope_rock_off() {
            NO_SLOPE_ROCK
        } else {
            0
        }
}

/// ★ THE UNITS' LOOK PROTOTYPE (S4c, before the shard's per-age table): `VD_UNITS_BINS=n` cuts each bracketed formation's own
/// time coordinate into `n` bins whose edges are unit tops with even odds (a binned Bernoulli process: units of two bins at the
/// mean, the design §4.1 step 5); nought (the default) draws the band's heavier member, as S4a.
pub(crate) fn unit_bins() -> u32 {
    static BINS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var("VD_UNITS_BINS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    *BINS
}

/// The cost bench's reads a ground pixel, read once.
pub(crate) fn surface_bench_reads() -> u32 {
    static READS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var(BENCH_ENV)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    *READS
}

/// ★ THE RELIEF OFF (`VD_RELIEF=0`, a bench's control): no relief node and no rung-0 sink under it.
pub(crate) fn relief_off() -> bool {
    std::env::var("VD_RELIEF").as_deref() == Ok("0")
}

/// The bench's parts left out (nought: none).
pub(crate) fn surface_parts_off() -> u32 {
    static PARTS: std::sync::LazyLock<u32> = std::sync::LazyLock::new(|| {
        std::env::var(PARTS_ENV)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0)
    });
    *PARTS
}

/// ★ THE ANISOTROPY'S PRICE (a bench switch, never the product's): `VD_SURFACE_ANISO=n` reads the arrays with at most `n`
/// samples along a grazing footprint (16 otherwise, the GPU's most; MEASURED 2026-11-03 at 600 m: 16, 4 and 1 within the
/// readings' spread).
fn anisotropy() -> u16 {
    std::env::var("VD_SURFACE_ANISO")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(16)
}

/// The arrays' one sampler: repeating, trilinear, anisotropic (the design's one shared sampler, §6.1).
fn sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        address_mode_v: ImageAddressMode::Repeat,
        address_mode_w: ImageAddressMode::Repeat,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: anisotropy(),
        ..default()
    })
}

/// One array from the library's folder, viewed as a 2-D array.
fn load(dir: &str, file: &str, srgb: bool) -> Result<Image, String> {
    let path = std::path::Path::new(dir).join(file);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut image = Image::from_buffer(
        &bytes,
        ImageType::Extension("ktx2"),
        CompressedImageFormats::BC,
        srgb,
        sampler(),
        RenderAssetUsages::RENDER_WORLD,
    )
    .map_err(|e| format!("{}: {e:?}", path.display()))?;
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    Ok(image)
}

/// A 1 × 1, one-layer stand-in (the ground draws as before).
fn stand_in(format: TextureFormat) -> Image {
    let mut image = Image::new_fill(
        Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[128, 128, 255, 255],
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    image.sampler = sampler();
    image
}

/// At startup: the three arrays from the library, or their stand-ins; the layers into the detail atlas when all hold them.
pub(crate) fn create_ground_materials(
    mut images: ResMut<Assets<Image>>,
    terrain: Option<ResMut<crate::terrain::Terrain>>,
) {
    let dir = std::env::var(LIBRARY_ENV).ok();
    let mut layers_loaded = Vec::new();
    let arrays = [
        (
            GROUND_COLOUR,
            "ground_color.ktx2",
            true,
            TextureFormat::Rgba8UnormSrgb,
        ),
        (
            GROUND_NORMAL,
            "ground_normal.ktx2",
            false,
            TextureFormat::Rgba8Unorm,
        ),
        (
            GROUND_SURFACE,
            "ground_surface.ktx2",
            false,
            TextureFormat::Rgba8Unorm,
        ),
    ];
    for (handle, file, srgb, stand_in_format) in arrays {
        let image = match dir.as_deref().map(|d| load(d, file, srgb)) {
            Some(Ok(image)) => {
                layers_loaded.push(image.texture_descriptor.size.depth_or_array_layers);
                info!(
                    file,
                    layers = image.texture_descriptor.size.depth_or_array_layers,
                    mips = image.texture_descriptor.mip_level_count,
                    side = image.texture_descriptor.size.width,
                    "THE GROUND MATERIALS: an array loaded"
                );
                image
            }
            Some(Err(e)) => {
                warn!(%e, "THE GROUND MATERIALS: an array did not load; its stand-in binds");
                stand_in(stand_in_format)
            }
            None => stand_in(stand_in_format),
        };
        // An id stated by the crate is never refused (only a stale index is).
        let _ = images.insert(&handle, image);
    }
    let (Some(dir), Some(mut terrain)) = (dir, terrain) else {
        return;
    };
    let path = std::path::Path::new(&dir).join("ground_materials.json");
    let layers = std::fs::read_to_string(&path)
        .map_err(|e| format!("{}: {e}", path.display()))
        .and_then(|text| vd_client::ground_lattice::sidecar_layers(&text));
    match layers {
        Ok(layers)
            if layers_loaded.len() == 3
                && layers_loaded.iter().all(|&n| n as usize == layers.len()) =>
        {
            info!(
                layers = layers.len(),
                "THE GROUND MATERIALS: the layers held; the ground draws them"
            );
            terrain.detail.set_layers(&layers);
            terrain.relief.set_layers(&layers);
        }
        Ok(layers) => warn!(
            sidecar = layers.len(),
            arrays = ?layers_loaded,
            "THE GROUND MATERIALS: the arrays and the sidecar disagree; the ground draws its paint"
        ),
        Err(e) => warn!(%e, "THE GROUND MATERIALS: no sidecar; the ground draws its paint"),
    }
}
