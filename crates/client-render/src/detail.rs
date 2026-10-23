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
    Extent3d, Origin3d, TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect,
    TextureDimension, TextureFormat, TextureViewDescriptor, TextureViewDimension,
};
use bevy::render::renderer::RenderQueue;
use bevy::render::texture::GpuImage;
use vd_client::detail::{DetailMap, FINE_TEXELS, OWN_TEXELS};

use crate::terrain::Terrain;

/// Slots along a page's side; a page holds its square.
pub(crate) const SLOTS_ROW: u32 = 8;
/// Slots a page holds.
pub(crate) const SLOTS_PER_PAGE: u32 = SLOTS_ROW * SLOTS_ROW;
/// The fine array's page side, in texels.
pub(crate) const FINE_PAGE: u32 = SLOTS_ROW * FINE_TEXELS as u32;
/// The own array's page side, in texels.
pub(crate) const OWN_PAGE: u32 = SLOTS_ROW * OWN_TEXELS as u32;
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

/// ★ THE ATLAS AS THE MAIN WORLD HOLDS IT: its pages, the free slots (shared with every lease), the maps leased this
/// frame and waiting for their upload, and how many pieces found no slot (drawn with their vertices' shade).
#[derive(Debug)]
pub(crate) struct DetailAtlas {
    pages: u32,
    free: Arc<Mutex<Vec<u32>>>,
    pub(crate) pending: Vec<(u32, Arc<DetailMap>)>,
    pub(crate) refused: u64,
    pub(crate) capacity: u32,
}

/// One texture array of `pages` square pages of `side` texels, uninitialised (the card clears it), filtered linearly
/// with no mip and clamped at its edges.
fn array_image(side: u32, pages: u32) -> Image {
    let mut image = Image::new_uninit(
        Extent3d {
            width: side,
            height: side,
            depth_or_array_layers: pages,
        },
        TextureDimension::D2,
        TextureFormat::Rgba8Unorm,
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
        }
    }

    /// The two arrays every ground material binds: the fine level's, then the own level's.
    pub(crate) fn arrays(&self) -> (Handle<Image>, Handle<Image>) {
        (FINE_ARRAY, OWN_ARRAY)
    }

    /// ★ LEASE A SLOT for `map`, its upload queued for this frame's extraction; `None` when every slot is held (the
    /// piece is drawn with its vertices' shade, counted).
    pub(crate) fn lease(&mut self, map: &Arc<DetailMap>) -> Option<DetailLease> {
        let slot = lock(&self.free).pop();
        match slot {
            Some(slot) => {
                self.pending.push((slot, Arc::clone(map)));
                Some(DetailLease {
                    slot,
                    free: Arc::clone(&self.free),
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

/// ★ A PIECE'S SLOT, held by its entity: dropped with the entity, it frees the slot.
#[derive(Component)]
pub(crate) struct DetailLease {
    slot: u32,
    free: Arc<Mutex<Vec<u32>>>,
}

impl DetailLease {
    /// The slot leased.
    pub(crate) fn slot(&self) -> u32 {
        self.slot
    }
}

impl Drop for DetailLease {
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
    }
}

/// ★ THE UPLOADS AS THE RENDER WORLD HOLDS THEM: the maps extracted and not yet written (the arrays not prepared yet),
/// and the arrays' ids.
#[derive(Resource, Default)]
pub(crate) struct RenderDetailUploads {
    pending: Vec<(u32, Arc<DetailMap>)>,
    arrays: Option<(AssetId<Image>, AssetId<Image>)>,
}

/// Extract this frame's leased maps (cheap: the maps are shared, not copied).
pub(crate) fn extract_detail_uploads(
    mut uploads: ResMut<RenderDetailUploads>,
    terrain: Extract<Option<Res<Terrain>>>,
) {
    if let Some(t) = terrain.as_ref() {
        uploads.arrays = Some((FINE_ARRAY.id(), OWN_ARRAY.id()));
        uploads.pending.extend(t.detail.pending.iter().cloned());
    }
}

/// One level of a map into its slot of an array.
fn write_level(queue: &RenderQueue, texture: &GpuImage, slot: u32, texels: u32, level: &[[u8; 4]]) {
    let (page, x, y) = slot_origin(slot, texels);
    queue.write_texture(
        TexelCopyTextureInfo {
            texture: &texture.texture,
            mip_level: 0,
            origin: Origin3d { x, y, z: page },
            aspect: TextureAspect::All,
        },
        level.as_flattened(),
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * texels),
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
    let Some((fine, own)) = uploads.arrays else {
        return;
    };
    let (Some(fine), Some(own)) = (images.get(fine), images.get(own)) else {
        return;
    };
    for (slot, map) in uploads.pending.drain(..) {
        write_level(&queue, fine, slot, FINE_TEXELS as u32, &map.fine);
        write_level(&queue, own, slot, OWN_TEXELS as u32, &map.own);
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
    }

    /// ★ THE SHADER READS THE SAME WORDS (`ladder_fade.wgsl`): the slots a row, each level's texels, the vertex quantum and
    /// the soil's critical slope are the crates' own.
    #[test]
    fn the_ground_shader_states_the_atlas_and_the_laws_words() {
        let wgsl = include_str!("ladder_fade.wgsl");
        for line in [
            format!("const DETAIL_SLOTS_ROW: u32 = {SLOTS_ROW}u;"),
            format!("const DETAIL_FINE_TEXELS: f32 = {FINE_TEXELS}.0;"),
            format!("const DETAIL_OWN_TEXELS: f32 = {OWN_TEXELS}.0;"),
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

    #[test]
    fn a_lease_takes_a_slot_queues_its_map_and_frees_it_when_dropped() {
        let mut atlas = DetailAtlas::new(1);
        let map = Arc::new(DetailMap {
            fine: vec![[0; 4]; FINE_TEXELS * FINE_TEXELS],
            own: vec![[0; 4]; OWN_TEXELS * OWN_TEXELS],
            fine_ground: vd_client::detail::FineGround::Whole,
        });
        let first = atlas.lease(&map).expect("a free slot");
        assert_eq!(first.slot(), 0);
        assert_eq!(atlas.pending.len(), 1);
        assert_eq!(atlas.held(), 1);
        let held: Vec<DetailLease> = (1..SLOTS_PER_PAGE)
            .map(|_| atlas.lease(&map).expect("a free slot"))
            .collect();
        assert_eq!(atlas.held(), SLOTS_PER_PAGE);
        assert!(atlas.lease(&map).is_none());
        assert_eq!(atlas.refused, 1);
        drop(first);
        assert_eq!(atlas.held(), SLOTS_PER_PAGE - 1);
        assert_eq!(atlas.lease(&map).map(|l| l.slot()), Some(0));
        drop(held);
        assert_eq!(atlas.held(), 0);
    }
}
