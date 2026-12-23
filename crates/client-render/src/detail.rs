//! ★ THE GROUND'S DETAIL ATLAS (ruling B124, 2026-10-22; `vd_client::detail`): every drawn piece's detail map lives in a
//! SLOT of two texture arrays the ground's material binds once — the fine level's pages and the own level's — so the
//! pieces keep one material per rung and one draw for many (ruling B89). A piece LEASES its slot when it lands
//! ([`DetailAtlas::lease`]); the lease is a component of the piece's entity, so the slot returns to the free list the
//! moment the entity is despawned, wherever that happens. The map's bytes are written into the slot in the render
//! world's prepare stage of the frame the piece is first extracted in ([`write_detail_uploads`]), after the frame
//! before it was submitted, so a reused slot never shows a new map on the piece that left it.
//!
//! **Example.** A rung-5 piece lands. It leases slot 1 307: page 20, the fourth slot of the fourth row; its map's
//! 128 × 128 fine texels go to texels (384, 384) of the fine array's layer 20, its 64 × 64 own texels to (192, 192) of
//! the own array's, and every vertex of its mesh carries 1 307 beside its place on the map.

use std::sync::{Arc, Mutex};

use bevy::asset::RenderAssetUsages;
use bevy::image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor};
use bevy::prelude::*;
use bevy::render::Extract;
use bevy::render::render_asset::RenderAssets;
use bevy::render::render_resource::{
    Buffer, BufferDescriptor, BufferUsages, Extent3d, Origin3d, TexelCopyBufferLayout,
    TexelCopyTextureInfo, TextureAspect, TextureDimension, TextureFormat, TextureViewDescriptor,
    TextureViewDimension,
};
use bevy::render::renderer::{RenderDevice, RenderQueue};
use bevy::render::texture::GpuImage;
use vd_client::detail::{DetailMap, FINE_TEXELS, OWN_TEXELS};
use vd_client::ground_lattice::{
    COLOUR_ONE_LEVEL, KINDS, Layer, SLOPE_ONE_LEVEL, kind_layers, last_visible_mip, macro_layers,
    paint_layers, slot_words, variant_layers,
};
use vd_client::substance::MATERIAL_TEXELS;

/// The ground materials' mips at 4K: 4 096 down to one texel.
const GROUND_MIPS: usize = 13;
/// The `vec4`s of a layer's contrast curves in the header (`ladder_fade.wesl`'s `ground_contrast`).
pub(crate) const CURVE_VEC4S: usize = 7;
/// The `vec4`s of a layer's relief octaves' spreads (twelve).
pub(crate) const RELIEF_OCTAVE_VEC4S: usize = 3;
/// The `vec4`s of a layer's steepest slopes, one a mip (thirteen, 4K to one texel; B188).
pub(crate) const RELIEF_STEEP_VEC4S: usize = 4;
/// The `vec4`s of a layer's relief words in the header (`ladder_fade.wesl`'s `relief_word`): its metres, its mean, one
/// where it is refused, then its first twelve octaves' spreads, then each mip's steepest slope
/// (`vd_client::relief::LayerRelief`).
pub(crate) const RELIEF_VEC4S: usize = 1 + RELIEF_OCTAVE_VEC4S + RELIEF_STEEP_VEC4S;
/// ★ THE `vec4`s OF A LAYER'S HEIGHTS' DISTRIBUTION in the header (ruling B217; `ladder_fade.wesl`'s `height_quantile`):
/// [`vd_client::ground_lattice::HEIGHT_CDF_POINTS`] shares a mip for the thirteen mips (845 words, padded to 212 `vec4`s).
pub(crate) const CDF_VEC4S: usize =
    (GROUND_MIPS * vd_client::ground_lattice::HEIGHT_CDF_POINTS).div_ceil(4);
/// The first word of a layer's steepest slopes in its relief words.
const RELIEF_STEEP_AT: usize = 4 * (1 + RELIEF_OCTAVE_VEC4S);
/// An unmeasured mip's contrast: more than any haze can hide.
const UNMEASURED: f64 = 1.0e6;

use crate::terrain::Terrain;

/// Slots along a page's side; a page holds its square.
pub(crate) const SLOTS_ROW: u32 = 8;
/// Slots a page holds.
pub(crate) const SLOTS_PER_PAGE: u32 = SLOTS_ROW * SLOTS_ROW;
/// The fine array's page side, in texels.
pub(crate) const FINE_PAGE: u32 = SLOTS_ROW * FINE_TEXELS as u32;
/// The own array's page side, in texels.
pub(crate) const OWN_PAGE: u32 = SLOTS_ROW * OWN_TEXELS as u32;
/// ★ The material words' page side, in texels (`vd_client::substance::MATERIAL_TEXELS` a slot).
pub(crate) const MATERIAL_PAGE: u32 = SLOTS_ROW * MATERIAL_TEXELS as u32;
/// The `vec4`s the kinds' layers take in the material's uniform: four kinds a `vec4`.
pub(crate) const KIND_VEC4S: usize = KINDS.div_ceil(4);
/// ★ THE PAGES HELD by default (`TerrainConfig::detail_pages`): 96 pages, 6 144 slots — MEASURED 2 550 maps at the
/// walker's stand — and 480 MB of the card's memory (64 KB and 16 KB a slot), against the 1.9 GB of vertices the
/// coarser geometry no longer holds.
pub(crate) const DETAIL_PAGES: u32 = 96;

/// The page of a slot and its texel origin there, for a level of `texels` a slot side.
#[must_use]
pub(crate) fn slot_origin(slot: u32, texels: u32) -> (u32, u32, u32) {
    let page = slot / SLOTS_PER_PAGE;
    let cell = slot % SLOTS_PER_PAGE;
    (
        page,
        (cell % SLOTS_ROW) * texels,
        (cell / SLOTS_ROW) * texels,
    )
}

/// The fine array's asset: one per app, at a stated id, so a material made before the engine's images exist names it.
const FINE_ARRAY: Handle<Image> = bevy::asset::uuid_handle!("429fd500-1459-42cd-8839-3e473cae98a2");
/// The own array's asset.
const OWN_ARRAY: Handle<Image> = bevy::asset::uuid_handle!("3f29b755-1240-4023-b72a-ebe59c6b54ec");
/// ★ THE MATERIAL WORDS' ARRAYS (`vd_client::substance::pack`): the cover's colour and the exposure (sRGB), the rock's colour
/// and its kind's share (sRGB), the cover kind's share and the two kinds (read texel by texel).
const MATERIAL_A: Handle<Image> = bevy::asset::uuid_handle!("6b0e2a5c-4f7d-4c1e-9a3b-2d8f61c0a7e4");
const MATERIAL_B: Handle<Image> = bevy::asset::uuid_handle!("8d3f4b71-2e6a-4b90-bc15-7a4e9f0d3c82");
const MATERIAL_C: Handle<Image> = bevy::asset::uuid_handle!("1f7c9e24-6b3d-4a58-8e01-c5d2b7a94f36");
/// ★ THE FOURTH (ruling B217): each class's second kind and its split.
const MATERIAL_D: Handle<Image> = bevy::asset::uuid_handle!("5a2e8c47-9d1b-4f36-b0e5-3c7a19d4e862");
/// ★ THE FIFTH (T2a, the forest design §10): the crowns' cover and its broad-leaf share (linear, filtered).
const MATERIAL_E: Handle<Image> = bevy::asset::uuid_handle!("c4e19a76-3b52-4d8f-a061-7e2d95b3f418");
/// ★ THE SIXTH (the grass design §5): the grass's share of the cover and the open ground's green (linear, filtered).
const MATERIAL_F: Handle<Image> = bevy::asset::uuid_handle!("9e3b6d12-58c4-4f0a-b7d1-2a6c84e0f953");
/// ★ THE FINE PLANTS WORD'S ARRAY (B359, `vd_client::substance::MaterialMap::g`): the crowns' cover and the bare rock at each
/// piece column, on the own level's grid (unwritten: alpha nought, the material words read).
const MATERIAL_G: Handle<Image> = bevy::asset::uuid_handle!("5b8e2f14-93c7-4d61-a0e8-7f2c1d9b6a35");

/// ★ THE CROWNS' TILES (T2f, the forest design §10): each trees' tile's crowns at its 2 m cells — cover, the top crown's
/// surface over the ground, its tree's own keep draw, its kind — one layer a slot of `try_trees`' ring round the eye.
pub(crate) const CROWN_TILES: Handle<Image> =
    bevy::asset::uuid_handle!("e7b2c94d-1a38-4f6e-b5d0-92c4a7f83e15");

/// ★ THE CROWNS' IMPOSTORS' RASTER (B301 item 5, `try_trees::crown_raster`): each crown tile's cells' place in their top
/// crown's impostor (half floats), one layer a slot as the crowns' tiles; and the impostors' pictures (`try_trees::
/// impostor_images`): their premultiplied colours and their normals, one layer a variant.
pub(crate) const CROWN_IMPOSTOR: Handle<Image> =
    bevy::asset::uuid_handle!("3b8f1d62-7c4e-4a95-9e20-d5a7c31b84f6");
pub(crate) const IMPOSTOR_ALBEDO: Handle<Image> =
    bevy::asset::uuid_handle!("91c4e7a3-58d2-4b0f-8a6e-2f13b9d7c540");
pub(crate) const IMPOSTOR_NORMAL: Handle<Image> =
    bevy::asset::uuid_handle!("d06a2b95-e4f1-4c37-b8d9-7a5e13f20c68");
/// ★ THE FAR TILES' RASTERS (B301 item 4, `try_trees::far_raster`): each far tile's trees' crown cover and mean top at 8 m,
/// one layer a slot of the far ring.
pub(crate) const FAR_TILES: Handle<Image> =
    bevy::asset::uuid_handle!("6e2c9b41-d837-4fa5-b260-19c4e7a3d5f8");

/// ★ THE CROWNS' TABLE's buffer (T2f): the eye's chart frame and each slot's tile (`try_trees::crown_table_bytes`), made once
/// for every ground material and the trees' writer alike.
pub(crate) fn crown_buffer(device: &RenderDevice) -> Buffer {
    static BUFFER: std::sync::OnceLock<Buffer> = std::sync::OnceLock::new();
    BUFFER
        .get_or_init(|| {
            device.create_buffer(&BufferDescriptor {
                label: Some("vd crown table"),
                size: crate::try_trees::CROWN_TABLE_BYTES,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        })
        .clone()
}

/// ★ THE ROCK RECORD'S BANDS' ARRAYS (S4a, `vd_client::outcrop::StructureMap`): each material texel's four contacts in metres
/// over the ladder radius (f32), and its five bands' rocks packed in four words with the written mark (read texel by texel).
const STRUCTURE_H: Handle<Image> =
    bevy::asset::uuid_handle!("2c6d8e91-7a4b-4f3e-9d15-6b0a3c8e2f47");
const STRUCTURE_K: Handle<Image> =
    bevy::asset::uuid_handle!("9e1b4c73-5d2a-4e86-a7f0-3b9c6d2e8a15");

/// ★ THE ARRAYS every ground material binds: the detail map's two levels, the material words' four and the rock record's
/// bands' two.
#[derive(Clone, Debug)]
pub(crate) struct DetailArrays {
    pub(crate) fine: Handle<Image>,
    pub(crate) own: Handle<Image>,
    pub(crate) material: [Handle<Image>; 6],
    pub(crate) structure: [Handle<Image>; 2],
    /// ★ The fine plants word (B359).
    pub(crate) plants: Handle<Image>,
}

/// ★ THE LAYERS' WORDS every ground material carries ([`DetailAtlas::layer_words`]): the layers held and the paint's
/// rock, soil and snow layers; each material's layer by its kind (`kinds[k / 4][k % 4]`, −1: none); and each material's
/// second-scale layer (`vd_client::ground_lattice::macro_layers`, the same order, −1: none).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct LayerWords {
    pub(crate) layers: Vec4,
    pub(crate) kinds: [Vec4; KIND_VEC4S],
    pub(crate) macros: [Vec4; KIND_VEC4S],
    pub(crate) variants: [Vec4; KIND_VEC4S],
}

/// ★ THE ATLAS AS THE MAIN WORLD HOLDS IT: its pages, the free slots (shared with every lease), the maps leased this
/// frame and waiting for their upload, and how many pieces found no slot (drawn with their vertices' shade).
///
/// ★ THE GROUND MATERIALS' LATTICE (`vd_client::ground_lattice`; the surface design §6.3 item 1) rides the same slots: the
/// materials' periods, each leased piece's lattice words waiting for their upload, and the one buffer every ground
/// material binds — a header of two `vec4` a layer (its colour's linear mean and its period; the last mips its colour and
/// its normals show, `vd_client::ground_lattice::last_visible_mip`), then each slot's block of
/// `vd_client::ground_lattice::LAYER_WORDS` words a layer.
#[derive(Debug)]
pub(crate) struct DetailAtlas {
    pages: u32,
    free: Arc<Mutex<Vec<u32>>>,
    pub(crate) pending: Vec<(u32, Arc<DetailMap>)>,
    pub(crate) refused: u64,
    pub(crate) capacity: u32,
    periods: Vec<f64>,
    header: Vec<u32>,
    paint: [Option<u32>; 3],
    kinds: [Option<u32>; KINDS],
    macros: [Option<u32>; KINDS],
    variants: [Option<u32>; KINDS],
    pub(crate) pending_words: Vec<(u32, Vec<u32>)>,
    /// ★ THE WORDS' RAMPS waiting for their upload ([`DetailAtlas::words_ramp`]): each slot's record.
    pub(crate) pending_ramps: Vec<(u32, [u32; 4])>,
    lattice: Option<Buffer>,
}

/// One texture array of `pages` square pages of `side` texels, uninitialised (the card clears it), filtered linearly
/// with no mip and clamped at its edges.
fn array_image(side: u32, pages: u32) -> Image {
    array_image_of(side, pages, TextureFormat::Rgba8Unorm)
}

/// [`array_image`] in `format`.
fn array_image_of(side: u32, pages: u32, format: TextureFormat) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: pages,
        },
        TextureDimension::D2,
        format,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.texture_view_descriptor = Some(TextureViewDescriptor {
        dimension: Some(TextureViewDimension::D2Array),
        ..default()
    });
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Nearest,
        ..default()
    });
    image
}

impl DetailAtlas {
    /// The atlas of `pages` pages, every slot free; its arrays are made by [`create_detail_atlas`].
    pub(crate) fn new(pages: u32) -> DetailAtlas {
        let pages = pages.max(1);
        let capacity = pages * SLOTS_PER_PAGE;
        DetailAtlas {
            pages,
            free: Arc::new(Mutex::new((0..capacity).rev().collect())),
            pending: Vec::new(),
            refused: 0,
            capacity,
            periods: Vec::new(),
            header: Vec::new(),
            paint: [None; 3],
            kinds: [None; KINDS],
            macros: [None; KINDS],
            variants: [None; KINDS],
            pending_words: Vec::new(),
            pending_ramps: Vec::new(),
            lattice: None,
        }
    }

    /// ★ THE MATERIALS' LAYERS (`ground_materials`, at startup, before any piece lands): their periods for each lease's
    /// words and the buffer's header.
    pub(crate) fn set_layers(&mut self, layers: &[Layer]) {
        self.paint = paint_layers(layers);
        self.kinds = kind_layers(layers);
        self.macros = macro_layers(layers);
        self.variants = variant_layers(layers);
        self.periods = layers.iter().map(|l| l.real_size_m).collect();
        let last = |contrast: &[f64], floor: f64| {
            (last_visible_mip(contrast, floor, GROUND_MIPS) as f32).to_bits()
        };
        let means = layers.iter().flat_map(|l| {
            let [r, g, b] = l.target_albedo.map(|c| (c as f32).to_bits());
            [r, g, b, (l.real_size_m as f32).to_bits()]
        });
        // The shown mips, then (the weather's scans) a snow-over scan's own snow share (`ladder_fade.wesl`'s
        // `layer_snow_share`; nought on every other layer).
        let shown = layers.iter().flat_map(|l| {
            [
                last(&l.colour_mip_levels, COLOUR_ONE_LEVEL),
                last(&l.normal_mip_slope, SLOPE_ONE_LEVEL),
                (l.snow_share as f32).to_bits(),
                0,
            ]
        });
        // ★ THE CONTRAST CURVES (the haze's cut, B182): each layer's measured colour levels at mips 0–12, then its normals'
        // slope spread at mips 0–12, two words of padding — seven `vec4`s a layer; an unmeasured layer reads a contrast no
        // haze can hide (its last shown mip still ends it).
        let curve = |v: &[f64]| -> Vec<u32> {
            (0..GROUND_MIPS)
                .map(|m| (v.get(m).copied().unwrap_or(UNMEASURED) as f32).to_bits())
                .collect()
        };
        let curves = layers.iter().flat_map(|l| {
            let mut words = curve(&l.colour_mip_levels);
            words.extend(curve(&l.normal_mip_slope));
            words.extend([0, 0]);
            words
        });
        // ★ THE RELIEF'S WORDS (the near-eye relief, R2): a layer with no relief reads nought metres (it draws flat).
        let relief = layers.iter().flat_map(|l| {
            let r = l.relief.as_ref();
            let mut words = [0u32; 4 * RELIEF_VEC4S];
            if let Some(r) = r {
                words[0] = (r.amplitude_m as f32).to_bits();
                words[1] = (r.height_mean as f32).to_bits();
                words[2] = f32::from(u8::from(r.refused)).to_bits();
                for (w, s) in words[4..RELIEF_STEEP_AT].iter_mut().zip(&r.octave_spread) {
                    *w = (*s as f32).to_bits();
                }
                // A mip a library did not measure reads steeper than any star (the march is never skipped there).
                for (m, w) in words[RELIEF_STEEP_AT..].iter_mut().enumerate() {
                    *w = (r.steep_mips.get(m).map_or(UNMEASURED, |s| *s) as f32).to_bits();
                }
            }
            words
        });
        // ★ THE HEIGHTS' DISTRIBUTIONS (ruling B217): each mip's shares at the even heights; a mip or a layer the sidecar
        // does not state reads a straight line (its height its own quantile).
        let points = vd_client::ground_lattice::HEIGHT_CDF_POINTS;
        let cdfs = layers.iter().flat_map(|l| {
            let mut words = vec![0u32; 4 * CDF_VEC4S];
            for m in 0..GROUND_MIPS {
                for k in 0..points {
                    let line = k as f32 / (points - 1) as f32;
                    let v = l
                        .height_cdf
                        .get(m)
                        .and_then(|c| c.get(k))
                        .copied()
                        .unwrap_or(line);
                    words[m * points + k] = v.to_bits();
                }
            }
            words
        });
        self.header = means
            .chain(shown)
            .chain(curves)
            .chain(relief)
            .chain(cdfs)
            .collect();
    }

    /// The layers held (nought: the ground draws its paint untextured).
    pub(crate) fn layers(&self) -> u32 {
        self.periods.len() as u32
    }

    /// ★ THE MATERIALS' WORDS every ground material carries: the layers held, then the paint's rock, soil and snow
    /// layers (−1 where the arrays hold none: that kind draws its paint's colour); and each material's layer by its kind.
    pub(crate) fn layer_words(&self) -> LayerWords {
        let at = |k: Option<u32>| k.map_or(-1.0, |i| i as f32);
        let table = |of: &[Option<u32>; KINDS]| {
            let mut words = [Vec4::splat(-1.0); KIND_VEC4S];
            for (k, layer) in of.iter().enumerate() {
                words[k >> 2][k & 3] = at(*layer);
            }
            words
        };
        let kinds = table(&self.kinds);
        let macros = table(&self.macros);
        let variants = table(&self.variants);
        LayerWords {
            layers: Vec4::new(
                self.layers() as f32,
                at(self.paint[0]),
                at(self.paint[1]),
                at(self.paint[2]),
            ),
            kinds,
            macros,
            variants,
        }
    }

    /// The byte offset of a slot's block in the lattice buffer (past the header's two `vec4` a layer and the curves'
    /// seven).
    fn block_offset(&self, slot: u32) -> u64 {
        let layers = u64::from(self.layers());
        16 * ((2 + CURVE_VEC4S as u64 + RELIEF_VEC4S as u64 + CDF_VEC4S as u64) * layers
            + u64::from(slot) * layers * 3)
    }

    /// ★ The byte offset of a slot's WORDS' RAMP record ([`DetailAtlas::words_ramp`]): past every slot's block, one `vec4` a
    /// slot (`ladder_fade.wesl`'s `words_ramp_record`, which counts the slots from the own array's pages).
    fn ramp_offset(&self, slot: u32) -> u64 {
        self.block_offset(self.capacity) + 16 * u64::from(slot)
    }

    /// ★ THE WORDS' RAMP of the piece in `slot` (the rungs' blending in time, 2026-12-11; `VD_WORDS_RAMP=1`): `record` is
    /// the previous words' slot plus one (nought: none, the piece's own words at once), the place's mapping into that slot
    /// (`vd_client::arrival::ramp_mapping`) and the clock the ramp began — the fragment stage fades the piece's words in
    /// from the slot's over the arrival ramp. Written with every lease while the switch is on, so a slot never keeps a
    /// record of the piece that held it before.
    pub(crate) fn words_ramp(&mut self, slot: u32, record: [u32; 4]) {
        self.pending_ramps.push((slot, record));
    }

    /// ★ THE LATTICE BUFFER every ground material binds, made once with the first material (its header written then); the
    /// words' ramps after its slots' blocks.
    pub(crate) fn lattice_buffer(&mut self, device: &RenderDevice, queue: &RenderQueue) -> Buffer {
        if let Some(buffer) = &self.lattice {
            return buffer.clone();
        }
        let size = self.ramp_offset(self.capacity).max(16);
        let buffer = device.create_buffer(&BufferDescriptor {
            label: Some("vd ground lattice"),
            size,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        if !self.header.is_empty() {
            queue.write_buffer(&buffer, 0, &words_bytes(&self.header));
        }
        self.lattice = Some(buffer.clone());
        buffer
    }

    /// The arrays every ground material binds: the fine level's, the own level's and the material words'.
    pub(crate) fn arrays(&self) -> DetailArrays {
        DetailArrays {
            fine: FINE_ARRAY,
            own: OWN_ARRAY,
            material: [
                MATERIAL_A, MATERIAL_B, MATERIAL_C, MATERIAL_D, MATERIAL_E, MATERIAL_F,
            ],
            structure: [STRUCTURE_H, STRUCTURE_K],
            plants: MATERIAL_G,
        }
    }

    /// ★ LEASE A SLOT for `map`, its upload queued for this frame's extraction; `None` when every slot is held (the
    /// piece is drawn with its vertices' shade, counted).
    /// The piece's origin (metres, its body's frame) gives its lattice words, queued beside the map.
    pub(crate) fn lease(
        &mut self,
        map: &Arc<DetailMap>,
        origin_m: [f64; 3],
    ) -> Option<DetailLease> {
        let slot = lock(&self.free).pop();
        match slot {
            Some(slot) => {
                self.pending.push((slot, Arc::clone(map)));
                if !self.periods.is_empty() {
                    self.pending_words
                        .push((slot, slot_words(origin_m, &self.periods)));
                }
                Some(DetailLease {
                    hold: Arc::new(SlotHold {
                        slot,
                        free: Arc::clone(&self.free),
                    }),
                })
            }
            None => {
                self.refused += 1;
                None
            }
        }
    }

    /// The slots held now.
    pub(crate) fn held(&self) -> u32 {
        self.capacity - lock(&self.free).len() as u32
    }
}

fn lock(free: &Mutex<Vec<u32>>) -> std::sync::MutexGuard<'_, Vec<u32>> {
    free.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// ★ THE WORDS' RAMP'S SWITCH (the rungs' blending in time, 2026-12-11, `docs/investigation/2026-12-11/rung_blend.md`):
/// `VD_WORDS_RAMP=1` fades each landing piece's materials in from the words drawn at its place before it, over the arrival
/// ramp (the shader's `WORDS_RAMP` define); off, the shader is today's. A bench switch until the loading records judge it.
pub(crate) fn words_ramp_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("VD_WORDS_RAMP").is_ok_and(|v| v.trim() == "1"))
}

/// ★ THE WORDS' RAMP IN THE SHADER (the `WORDS_RAMP` define and every lease's record): on for the arrivals' words
/// ([`words_ramp_on`]) and for a rebuilt piece's fade from its old build's paint (`VD_REBUILD_RAMP=1`,
/// `vd_client::arrival::rebuild_ramp_on`; 2026-12-12).
pub(crate) fn words_shader_on() -> bool {
    words_ramp_on() | vd_client::arrival::rebuild_ramp_on() | piece_state_debug()
}

/// ★ THE PIECES' STATE TINT, a run's reading (`VD_DEBUG_PIECE_STATE=1`; B383, the loading's plain paint and steps): each piece's
/// record carries the ground its map's fine level stood on, whether it is incomplete, whether its words wait for canopy planes,
/// and the shader tints it by them (`ladder_fade.wesl`'s `piece_tint`); a piece with no map draws cyan. Never a picture's path.
pub(crate) fn piece_state_debug() -> bool {
    piece_state_mode() > 0
}

/// The tint's mode: 0 off, 1 the pieces' state, 2 the pieces' rung (`VD_DEBUG_PIECE_STATE=2`, the far rungs' reading,
/// 2026-12-14: which rung draws which part of a far view).
fn piece_state_mode() -> u8 {
    static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        match std::env::var("VD_DEBUG_PIECE_STATE")
            .as_deref()
            .map(str::trim)
        {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            _ => 0,
        }
    })
}

/// ★ A PIECE'S STATE IN ITS RECORD'S FOURTH WORD (`piece_state_debug`), past the words' own flags: the mark (bit 15), the
/// map's fine ground (bits 8–9: whole, coarse, rough, own), incomplete (bit 12), its words waiting for canopy planes (bit 13),
/// the tint by rung (bit 14, mode 2), the tint by face (bit 10, mode 3), the piece's rung (bits 16–20) and its face (bits 21–23).
pub(crate) fn piece_state_bits(
    map: &vd_client::detail::DetailMap,
    incomplete: bool,
    (rung, face): (u8, u8),
) -> u32 {
    let ground = match map.fine_ground {
        vd_client::detail::FineGround::Whole => 0,
        vd_client::detail::FineGround::Coarse => 1,
        vd_client::detail::FineGround::Rough => 2,
        vd_client::detail::FineGround::Own => 3,
    };
    0x8000
        | (ground << 8)
        | (u32::from(incomplete) << 12)
        | (u32::from(!map.material.canopy_wait.is_empty()) << 13)
        | (u32::from(piece_state_mode() == 2) << 14)
        | (u32::from(piece_state_mode() == 3) << 10)
        | (u32::from(rung & 31) << 16)
        | (u32::from(face & 7) << 21)
}

/// ★ THE RECORD'S FOURTH WORD FOR AN OLD BUILD PAINTED PLAIN (2026-12-12): a rebuilt piece whose old build drew no detail map
/// (its vertices' law paint) fades from that plain look (`ladder_fade.wesl`'s `plain_shade`).
pub(crate) const WORDS_PLAIN: u32 = 1;

/// ★ A PIECE'S SLOT, held by its entity: dropped with the entity, it frees the slot. ★ SHARED (the rungs' blending in time,
/// 2026-12-11): a piece fading in from the words drawn before it holds that slot too until its ramp ends
/// ([`DetailAtlas::words_ramp`]), so the atlas never writes another map into a slot a ramp still reads; the slot is freed when
/// the last holder lets go.
#[derive(Component, Clone)]
pub(crate) struct DetailLease {
    hold: Arc<SlotHold>,
}

/// The slot itself, freed when its last [`DetailLease`] is dropped.
struct SlotHold {
    slot: u32,
    free: Arc<Mutex<Vec<u32>>>,
}

impl DetailLease {
    /// The slot leased.
    pub(crate) fn slot(&self) -> u32 {
        self.hold.slot
    }
}

impl Drop for SlotHold {
    fn drop(&mut self) {
        lock(&self.free).push(self.slot);
    }
}

/// The atlas's arrays made once the engine's images exist (a startup system): the terrain is inserted before the
/// engine's plugins, so its arrays come after them, at the ids its materials already name.
pub(crate) fn create_detail_atlas(
    mut images: ResMut<Assets<Image>>,
    terrain: Option<Res<Terrain>>,
) {
    if let Some(terrain) = terrain {
        let pages = terrain.detail.pages;
        // An id stated by the crate is never refused (only a stale index is).
        let _ = images.insert(&FINE_ARRAY, array_image(FINE_PAGE, pages));
        let _ = images.insert(&OWN_ARRAY, array_image(OWN_PAGE, pages));
        // The colours in sRGB (the card decodes them to linear before it filters); the kinds' texel as it is.
        let srgb = TextureFormat::Rgba8UnormSrgb;
        let _ = images.insert(&MATERIAL_A, array_image_of(MATERIAL_PAGE, pages, srgb));
        let _ = images.insert(&MATERIAL_B, array_image_of(MATERIAL_PAGE, pages, srgb));
        let _ = images.insert(&MATERIAL_C, array_image(MATERIAL_PAGE, pages));
        let _ = images.insert(&MATERIAL_D, array_image(MATERIAL_PAGE, pages));
        let _ = images.insert(&MATERIAL_E, array_image(MATERIAL_PAGE, pages));
        let _ = images.insert(&MATERIAL_F, array_image(MATERIAL_PAGE, pages));
        let _ = images.insert(&MATERIAL_G, array_image(OWN_PAGE, pages));
        let _ = images.insert(
            &CROWN_TILES,
            array_image(
                crate::try_trees::CROWN_TILE_TEXELS,
                crate::try_trees::CROWN_SLOTS,
            ),
        );
        let _ = images.insert(
            &CROWN_IMPOSTOR,
            array_image_of(
                crate::try_trees::CROWN_TILE_TEXELS,
                crate::try_trees::CROWN_SLOTS,
                TextureFormat::Rgba16Float,
            ),
        );
        // The impostors' pictures (one blank layer without them, so the bindings always hold an array).
        let (albedo, normal) = crate::try_trees::impostor_images().unwrap_or_else(|| {
            (
                array_image_of(4, 1, TextureFormat::Rgba8UnormSrgb),
                array_image(4, 1),
            )
        });
        // (The far tiles with their levels down to one texel: `try_trees::far_raster`'s chain.)
        let mut far = array_image(crate::try_trees::FAR_TEXELS, crate::try_trees::FAR_SLOTS);
        far.texture_descriptor.mip_level_count = crate::try_trees::FAR_MIPS;
        let _ = images.insert(&FAR_TILES, far);
        let _ = images.insert(&IMPOSTOR_ALBEDO, albedo);
        let _ = images.insert(&IMPOSTOR_NORMAL, normal);
        // ★ The rock record's bands (S4a): exact words, never filtered.
        let _ = images.insert(
            &STRUCTURE_H,
            array_image_of(MATERIAL_PAGE, pages, TextureFormat::Rgba32Float),
        );
        let _ = images.insert(
            &STRUCTURE_K,
            array_image_of(MATERIAL_PAGE, pages, TextureFormat::Rgba32Uint),
        );
    }
}

/// The little-endian bytes of 32-bit words.
fn words_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

/// ★ THE UPLOADS AS THE RENDER WORLD HOLDS THEM: the maps extracted and not yet written (the arrays not prepared yet),
/// and the arrays' ids; the lattice words extracted, each with its block's byte offset, and the buffer.
#[derive(Resource, Default)]
pub(crate) struct RenderDetailUploads {
    pending: Vec<(u32, Arc<DetailMap>)>,
    arrays: Option<[AssetId<Image>; 11]>,
    words: Vec<(u64, Vec<u8>)>,
    lattice: Option<Buffer>,
}

/// Extract this frame's leased maps (cheap: the maps are shared, not copied).
pub(crate) fn extract_detail_uploads(
    mut uploads: ResMut<RenderDetailUploads>,
    terrain: Extract<Option<Res<Terrain>>>,
) {
    if let Some(t) = terrain.as_ref() {
        uploads.arrays = Some([
            FINE_ARRAY.id(),
            OWN_ARRAY.id(),
            MATERIAL_A.id(),
            MATERIAL_B.id(),
            MATERIAL_C.id(),
            MATERIAL_D.id(),
            MATERIAL_E.id(),
            MATERIAL_F.id(),
            STRUCTURE_H.id(),
            STRUCTURE_K.id(),
            MATERIAL_G.id(),
        ]);
        uploads.pending.extend(t.detail.pending.iter().cloned());
        uploads.lattice.clone_from(&t.detail.lattice);
        let detail = &t.detail;
        uploads.words.extend(
            detail
                .pending_words
                .iter()
                .map(|(slot, words)| (detail.block_offset(*slot), words_bytes(words))),
        );
        uploads.words.extend(
            detail
                .pending_ramps
                .iter()
                .map(|(slot, record)| (detail.ramp_offset(*slot), words_bytes(record))),
        );
    }
}

/// One level of a map into its slot of an array.
fn write_level(queue: &RenderQueue, texture: &GpuImage, slot: u32, texels: u32, level: &[[u8; 4]]) {
    write_bytes(queue, texture, slot, texels, level.as_flattened(), 4);
}

/// One level of a map into its slot of an array, `bytes` texel by texel, `per` bytes a texel.
fn write_bytes(
    queue: &RenderQueue,
    texture: &GpuImage,
    slot: u32,
    texels: u32,
    bytes: &[u8],
    per: u32,
) {
    let (page, x, y) = slot_origin(slot, texels);
    queue.write_texture(
        TexelCopyTextureInfo {
            texture: &texture.texture,
            mip_level: 0,
            origin: Origin3d { x, y, z: page },
            aspect: TextureAspect::All,
        },
        bytes,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(per * texels),
            rows_per_image: Some(texels),
        },
        Extent3d {
            width: texels,
            height: texels,
            depth_or_array_layers: 1,
        },
    );
}

/// ★ WRITE THE EXTRACTED MAPS into their slots (the render world's prepare stage, after the engine prepared the arrays);
/// a map whose arrays are not prepared yet waits for the next frame.
pub(crate) fn write_detail_uploads(
    mut uploads: ResMut<RenderDetailUploads>,
    images: Res<RenderAssets<GpuImage>>,
    queue: Res<RenderQueue>,
) {
    // The lattice words need no prepared image: the buffer exists from the first material on.
    if let Some(lattice) = uploads.lattice.clone() {
        for (offset, bytes) in uploads.words.drain(..) {
            queue.write_buffer(&lattice, offset, &bytes);
        }
    }
    let Some(ids) = uploads.arrays else {
        return;
    };
    let [
        Some(fine),
        Some(own),
        Some(ma),
        Some(mb),
        Some(mc),
        Some(md),
        Some(me),
        Some(mf),
        Some(sh),
        Some(sk),
        Some(mg),
    ] = ids.map(|id| images.get(id))
    else {
        return;
    };
    let side = MATERIAL_TEXELS as u32;
    for (slot, map) in uploads.pending.drain(..) {
        write_level(&queue, fine, slot, FINE_TEXELS as u32, &map.fine);
        write_level(&queue, own, slot, OWN_TEXELS as u32, &map.own);
        write_level(&queue, ma, slot, side, &map.material.a);
        write_level(&queue, mb, slot, side, &map.material.b);
        write_level(&queue, mc, slot, side, &map.material.c);
        write_level(&queue, md, slot, side, &map.material.d);
        write_level(&queue, me, slot, side, &map.material.e);
        write_level(&queue, mf, slot, side, &map.material.f);
        // ★ The fine plants word (B359); a piece without it writes the unwritten mark, so an earlier piece's never shows.
        let own_n = OWN_TEXELS * OWN_TEXELS;
        if map.material.g.len() == own_n {
            write_level(&queue, mg, slot, OWN_TEXELS as u32, &map.material.g);
        } else {
            write_level(&queue, mg, slot, OWN_TEXELS as u32, &vec![[0u8; 4]; own_n]);
        }
        // ★ The rock record's bands (S4a); a piece without them writes the unwritten mark (zeros), so a slot's earlier
        // piece's bands never show through.
        let n = (side * side) as usize;
        let (h, k) = match &map.structure {
            Some(s) => (
                s.h.iter()
                    .flat_map(|t| t.iter().flat_map(|v| v.to_le_bytes()))
                    .collect::<Vec<u8>>(),
                s.k.iter()
                    .flat_map(|t| t.iter().flat_map(|v| v.to_le_bytes()))
                    .collect::<Vec<u8>>(),
            ),
            None => (vec![0u8; 16 * n], vec![0u8; 16 * n]),
        };
        write_bytes(&queue, sh, slot, side, &h, 16);
        write_bytes(&queue, sk, slot, side, &k, 16);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_slot_names_its_page_and_its_place_on_both_levels() {
        assert_eq!(slot_origin(0, 128), (0, 0, 0));
        assert_eq!(slot_origin(1307, 128), (20, 384, 384));
        assert_eq!(slot_origin(1307, 64), (20, 192, 192));
        assert_eq!(slot_origin(63, 64), (0, 448, 448));
        assert_eq!(FINE_PAGE, 1024);
        assert_eq!(OWN_PAGE, 512);
        assert_eq!(MATERIAL_PAGE, 144);
        assert_eq!(KIND_VEC4S, 10);
    }

    /// ★ THE RELIEF'S BLOCK IS ONE (R2): `ladder_fade_prepass.wesl` (the shadow pass) holds the relief's shared block word
    /// for word as `ladder_fade.wesl` does, and every line of its copied dependencies is the picture shader's own — so the
    /// shadow falls from the surface the picture draws.
    #[test]
    fn the_relief_is_one_block_in_both_ground_shaders() {
        let main = include_str!("ladder_fade.wesl");
        let prepass = include_str!("ladder_fade_prepass.wesl");
        let block = |s: &'static str| -> &'static str {
            let begin = s
                .find("// ★★ THE RELIEF'S SHARED BLOCK — BEGIN")
                .expect("its begin");
            let end = s
                .find("// ★★ THE RELIEF'S SHARED BLOCK — END")
                .expect("its end");
            &s[begin..end]
        };
        assert_eq!(block(main), block(prepass));
        let begin = prepass
            .find("// ★★ THE RELIEF'S DEPENDENCIES — BEGIN")
            .expect("its begin");
        let end = prepass
            .find("// ★★ THE RELIEF'S DEPENDENCIES — END")
            .expect("its end");
        let lines: Vec<&str> = main.lines().collect();
        for line in prepass[begin..end].lines().skip(1) {
            assert!(
                lines.contains(&line),
                "not the picture shader's own: {line}"
            );
        }
    }

    /// ★ THE SHADER READS THE SAME WORDS (`ladder_fade.wesl`): the slots a row, each level's texels, the vertex quantum and
    /// the soil's critical slope are the crates' own.
    #[test]
    fn the_ground_shader_states_the_atlas_and_the_laws_words() {
        let wgsl = include_str!("ladder_fade.wesl");
        for line in [
            format!("const DETAIL_SLOTS_ROW: u32 = {SLOTS_ROW}u;"),
            format!("const DETAIL_FINE_TEXELS: f32 = {FINE_TEXELS}.0;"),
            format!("const DETAIL_OWN_TEXELS: f32 = {OWN_TEXELS}.0;"),
            format!("const MATERIAL_TEXELS: f32 = {MATERIAL_TEXELS}.0;"),
            format!(
                "const MATERIAL_STEP: f32 = {};",
                vd_client::substance::MATERIAL_STEP
            ),
            format!("const MATERIAL_KIND_VEC4S: u32 = {KIND_VEC4S}u;"),
            format!(
                "const KIND_LITTER_BROADLEAF: i32 = {};",
                vd_client::ground_lattice::LITTER_BROADLEAF_KIND
            ),
            format!(
                "const KIND_LITTER_NEEDLE: i32 = {};",
                vd_client::ground_lattice::LITTER_NEEDLE_KIND
            ),
            format!(
                "const KIND_SNOW_GRASS_THIN: u32 = {}u;",
                vd_client::ground_lattice::SNOW_GRASS_THIN_KIND
            ),
            format!(
                "const KIND_SNOW_GRASS_DEEP: u32 = {}u;",
                vd_client::ground_lattice::SNOW_GRASS_DEEP_KIND
            ),
            format!(
                "const KIND_SNOW_LITTER: u32 = {}u;",
                vd_client::ground_lattice::SNOW_LITTER_KIND
            ),
            format!(
                "const KIND_SNOW_ROCK: u32 = {}u;",
                vd_client::ground_lattice::SNOW_ROCK_KIND
            ),
            format!("const CURVE_VEC4S: u32 = {CURVE_VEC4S}u;"),
            format!("const RELIEF_VEC4S: u32 = {RELIEF_VEC4S}u;"),
            format!("const CDF_VEC4S: u32 = {CDF_VEC4S}u;"),
            format!(
                "const CDF_POINTS: u32 = {}u;",
                vd_client::ground_lattice::HEIGHT_CDF_POINTS
            ),
            // ★ A slot's block where `block_offset` writes it (the header's every vec4 a layer, then three planes a layer).
            "    return (2u + CURVE_VEC4S + RELIEF_VEC4S + CDF_VEC4S) * layers + (slot * layers + layer) * 3u + plane;"
                .to_owned(),
            // ★ A slot's words' ramp where `ramp_offset` writes it (past every slot's block; the slots the own array's pages).
            "    return ground_lattice[(2u + CURVE_VEC4S + RELIEF_VEC4S + CDF_VEC4S) * layers + slots * layers * 3u + slot];"
                .to_owned(),
            format!(
                "const CHUNK_EDGE_CELLS: f32 = {}.0;",
                vd_terrain::chunk::CHUNK_EDGE
            ),
            format!("const RELIEF_SLOTS: u32 = {}u;", crate::relief::SLOTS),
            format!(
                "const RELIEF_MAX_NODES: u32 = {}u;",
                crate::relief::MAX_NODES
            ),
            format!("const RELIEF_SIDE: u32 = {}u;", crate::relief::SIDE),
            format!("const RELIEF_GRID: u32 = {}u;", crate::relief::GRID),
            format!(
                "const RELIEF_PER_CELL: f32 = {}.0;",
                vd_client::relief::BASE_PER_CELL
            ),
            format!(
                "const RELIEF_QUADS: u32 = {}u;",
                vd_client::relief::NODE_QUADS
            ),
            format!(
                "const RELIEF_EDGE: f32 = {}.0;",
                vd_terrain::chunk::CHUNK_EDGE
            ),
            format!("const RELIEF_OCTAVES: u32 = {}u;", 4 * RELIEF_OCTAVE_VEC4S),
            format!("const RELIEF_MISSING: f32 = {:.1e};", crate::relief::MISSING),
            format!(
                "const WET_LEKNER_DORF: vec3<f32> = vec3<f32>({}, {}, {});",
                vd_client::wet::LEKNER_DORF[0],
                vd_client::wet::LEKNER_DORF[1],
                vd_client::wet::LEKNER_DORF[2]
            ),
            format!("const RELIEF_STEEP_AT: u32 = {RELIEF_STEEP_AT}u;"),
            format!("const HAZE_VEC4S: u32 = {}u;", vd_client::sky::HAZE_VEC4S),
            format!("const HAZE_STEPS: u32 = {}u;", vd_client::sky::HAZE_STEPS),
            format!(
                "const SLOPE_ONE_LEVEL: f32 = {};",
                vd_client::ground_lattice::SLOPE_ONE_LEVEL as f32
            ),
            format!(
                "const MATERIAL_SNOW: u32 = {}u;",
                vd_terrain::substance::Material::Snow as u32
            ),
            format!(
                "const DETAIL_QUANTUM: f32 = {}.0;",
                vd_terrain::VERTEX_QUANTUM
            ),
            format!(
                "const SOIL_CRITICAL_SLOPE: f32 = {};",
                vd_terrain::surface::SOIL_CRITICAL_SLOPE
            ),
        ] {
            assert!(wgsl.contains(&line), "the shader states {line}");
        }
        assert_eq!(vd_client::detail::FINE_FIRST, -2);
        assert_eq!(vd_client::detail::OWN_FIRST, -1);
    }

    /// ★ THE WORDS' RAMP (the rungs' blending in time): a shared lease keeps its slot until its last holder lets go (a piece
    /// fading in holds its older words' slot past that piece's own release), and a slot's ramp record lies past every slot's
    /// block, one `vec4` a slot.
    #[test]
    fn a_shared_lease_holds_its_slot_and_a_ramp_lies_past_the_blocks() {
        let mut atlas = DetailAtlas::new(1);
        let map = Arc::new(DetailMap {
            fine: vec![[0; 4]; FINE_TEXELS * FINE_TEXELS],
            own: vec![[0; 4]; OWN_TEXELS * OWN_TEXELS],
            fine_ground: vd_client::detail::FineGround::Whole,
            material: vd_client::substance::MaterialMap::today(),
            structure: None,
        });
        let first = atlas.lease(&map, [0.0; 3]).expect("a free slot");
        let held = first.clone();
        drop(first);
        assert_eq!(atlas.held(), 1, "the fade still holds the slot");
        assert_ne!(
            atlas.lease(&map, [0.0; 3]).map(|l| l.slot()),
            Some(held.slot())
        );
        drop(held);
        assert_eq!(atlas.held(), 0);
        atlas.words_ramp(3, [1, 2, 3, 0]);
        assert_eq!(atlas.pending_ramps, vec![(3, [1, 2, 3, 0])]);
        assert_eq!(
            atlas.ramp_offset(3),
            atlas.block_offset(atlas.capacity) + 48
        );
    }

    #[test]
    fn a_lease_takes_a_slot_queues_its_map_and_frees_it_when_dropped() {
        let mut atlas = DetailAtlas::new(1);
        let map = Arc::new(DetailMap {
            fine: vec![[0; 4]; FINE_TEXELS * FINE_TEXELS],
            own: vec![[0; 4]; OWN_TEXELS * OWN_TEXELS],
            fine_ground: vd_client::detail::FineGround::Whole,
            material: vd_client::substance::MaterialMap::today(),
            structure: None,
        });
        let first = atlas.lease(&map, [0.0; 3]).expect("a free slot");
        assert_eq!(first.slot(), 0);
        assert_eq!(atlas.pending.len(), 1);
        assert!(atlas.pending_words.is_empty(), "no layers, no words");
        assert_eq!(atlas.held(), 1);
        let held: Vec<DetailLease> = (1..SLOTS_PER_PAGE)
            .map(|_| atlas.lease(&map, [0.0; 3]).expect("a free slot"))
            .collect();
        assert_eq!(atlas.held(), SLOTS_PER_PAGE);
        assert!(atlas.lease(&map, [0.0; 3]).is_none());
        assert_eq!(atlas.refused, 1);
        drop(first);
        assert_eq!(atlas.held(), SLOTS_PER_PAGE - 1);
        assert_eq!(atlas.lease(&map, [0.0; 3]).map(|l| l.slot()), Some(0));
        drop(held);
        assert_eq!(atlas.held(), 0);
    }

    /// ★ THE LATTICE RIDES THE SLOT: with layers, a lease queues its piece's words at its block, after the header.
    #[test]
    fn a_lease_queues_its_pieces_lattice_words_at_its_block() {
        let mut atlas = DetailAtlas::new(1);
        atlas.set_layers(&[
            Layer {
                kind: "weathered_rock_face".into(),
                real_size_m: 2.7,
                target_albedo: [0.3, 0.29, 0.27],
                colour_mip_levels: vec![3.0, 2.0, 0.5],
                normal_mip_slope: Vec::new(),
                relief: None,
                height_cdf: Vec::new(),
                snow_share: 0.0,
            },
            Layer {
                kind: "soil".into(),
                real_size_m: 20.0,
                target_albedo: [0.17, 0.12, 0.08],
                colour_mip_levels: Vec::new(),
                normal_mip_slope: Vec::new(),
                relief: None,
                height_cdf: Vec::new(),
                snow_share: 0.0,
            },
        ]);
        assert_eq!(atlas.layers(), 2);
        assert_eq!(atlas.header[3], 2.7f32.to_bits());
        // The second vec4s: the rock's colour shows to 1⅔ mips (2.0 → 0.5 crosses one level two thirds of the way), its
        // unmeasured normals and the soil's to the last mip.
        assert!((f32::from_bits(atlas.header[8]) - 5.0 / 3.0).abs() < 1e-6);
        assert_eq!(f32::from_bits(atlas.header[9]), 12.0);
        assert_eq!(f32::from_bits(atlas.header[12]), 12.0);
        let words = atlas.layer_words();
        assert_eq!(words.layers, Vec4::new(2.0, 0.0, 1.0, -1.0));
        // The kinds: the rock face (5) at layer 0, the moderate soil (7) at layer 1, every other none.
        assert_eq!(words.kinds[1], Vec4::new(-1.0, 0.0, -1.0, 1.0));
        assert!(words.kinds[0].cmpeq(Vec4::splat(-1.0)).all());
        assert!(words.kinds[4].cmpeq(Vec4::splat(-1.0)).all());
        let arrays = atlas.arrays();
        assert_eq!((arrays.fine, arrays.own), (FINE_ARRAY, OWN_ARRAY));
        assert_eq!(
            arrays.material,
            [
                MATERIAL_A, MATERIAL_B, MATERIAL_C, MATERIAL_D, MATERIAL_E, MATERIAL_F
            ]
        );
        assert_eq!(arrays.structure, [STRUCTURE_H, STRUCTURE_K]);
        let map = Arc::new(DetailMap {
            fine: vec![[0; 4]; FINE_TEXELS * FINE_TEXELS],
            own: vec![[0; 4]; OWN_TEXELS * OWN_TEXELS],
            fine_ground: vd_client::detail::FineGround::Whole,
            material: vd_client::substance::MaterialMap::today(),
            structure: None,
        });
        let origin = [1_000.0, -2_000.0, 3_000.0];
        let _a = atlas.lease(&map, origin);
        let b = atlas.lease(&map, origin).expect("a free slot");
        assert_eq!(atlas.pending_words.len(), 2);
        assert_eq!(atlas.pending_words[1].1, slot_words(origin, &[2.7, 20.0]));
        assert_eq!(
            atlas.pending_words[1].1.len(),
            2 * vd_client::ground_lattice::LAYER_WORDS
        );
        // The header is 229 vec4s a layer (two, seven of curves, eight of relief, 212 of the heights' distributions); slot
        // b's block follows slot a's six.
        assert_eq!(
            atlas.block_offset(b.slot()),
            16 * (2 * 229 + u64::from(b.slot()) * 6)
        );
        // The curves follow the two vec4s a layer: the rock's colour at mip 1, its unmeasured normals.
        let curve0 = 4 * 4;
        assert_eq!(f32::from_bits(atlas.header[curve0 + 1]), 2.0);
        assert_eq!(f32::from_bits(atlas.header[curve0 + 13]), 1.0e6);
        assert_eq!(words_bytes(&[1, 2]), vec![1, 0, 0, 0, 2, 0, 0, 0]);
    }
}
