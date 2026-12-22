//! VOXELDUST PATCH (the clouds' shadow, 2026-10-26; ruling B132): the clouds' Beer shadow map (takram's three-clouds, MIT,
//! © 2024 Shota Matsuda) read by the sun's light on every lit surface. The game marches the map and states it on its view
//! as a `ViewCloudShadow`; a view without one binds the fallback, whose count of cascades is nought, so its light is
//! upstream's.

use bevy_ecs::{
    component::Component,
    resource::Resource,
    world::{FromWorld, World},
};
use bevy_math::{Mat4, UVec4, Vec4};
use bevy_render::{
    render_resource::{
        Buffer, Extent3d, ShaderType, TextureDescriptor, TextureDimension, TextureFormat,
        TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension, UniformBuffer,
    },
    renderer::{RenderDevice, RenderQueue},
};

/// The map's statement: `CloudShadow` in `types.wgsl`. Every vector in render axes, every place planet-centred, metres.
#[derive(ShaderType, Clone, Copy, Default, Debug)]
pub struct CloudShadowUniform {
    /// Each cascade's square, finest first: its centre (xyz) and its half width (w); up to eight (ruling B153).
    pub cascades: [Vec4; 8],
    /// ★ Each cascade's drift since its march (xyz, metres, render axes; 2026-10-31): the clouds' wind times the time since
    /// that cascade was marched — a point reads its cascade where the cloud now over it stood then, so the shadows glide
    /// with the clouds between marches instead of standing and jumping.
    pub shift: [Vec4; 8],
    /// The squares' axes and the direction toward the sun the map was marched for.
    pub right: Vec4,
    pub up: Vec4,
    pub sun: Vec4,
    /// The planet's frame from render axes (a turn): the clouds' weather stands on the planet.
    pub planet_from_render: Mat4,
    pub bottom_radius: f32,
    /// The shadowing layers' top and bottom heights over the bottom radius.
    pub top_height: f32,
    pub bottom_height: f32,
    /// The cascades in the map; nought states no map.
    pub count: u32,
    /// ★ The cloud droplets' asymmetry (ruling B157): the slab law's `g`, the droplets' phase's mean cosine at the body's
    /// droplets (the clouds' own light and the ground's under them read one value).
    pub droplet_g: f32,
    /// VOXELDUST PATCH (2026-12-22): how fast the clouds' highest top rises and their lowest base falls along the ground there,
    /// metres a metre: the map's march passes the empty air over the clouds in whole steps this bounds, and ends under them by it.
    pub reach_slope: f32,
    /// VOXELDUST PATCH (WP5 W5.2): THE WET GROUND'S MAP — the clouds' cover map's frame in the planet's axes (its centre, east,
    /// north; its reach: x the cap's angular radius, z one once baked); its third channel the ground's wetness.
    pub wet_centre: Vec4,
    pub wet_east: Vec4,
    pub wet_north: Vec4,
    pub wet_reach: Vec4,
    /// VOXELDUST PATCH (ruling B405, Overcast's puddles and ripples): the eye's place split on the weather's lattice, one row a
    /// body plane (across x, y, z): the integer skewed base's two words, then the skewed fraction's two (their bits) —
    /// `vd_client::ground_lattice::split` at `WEATHER_PERIOD_M`.
    pub weather_x: UVec4,
    pub weather_y: UVec4,
    pub weather_z: UVec4,
    /// VOXELDUST PATCH (ruling B405, Overcast's lying snow): the season's snow line as a radius from the body's centre (m), the
    /// snow's depth a metre over it, one where it applies.
    pub snow_line: Vec4,
    /// VOXELDUST PATCH (2026-12-21): the direction toward THE LIGHT the map shadows, as it stands this frame (render axes; nought
    /// with no map). A reader knows the map's light by it, never by `sun`: the map holds the sun it was marched for up to its own
    /// tolerance, which past some 40 km over the ground is wider than any reader's cone — read by `sun`, every cloud shadow
    /// went out for minutes at a time (MEASURED at 58 km: 2.2 of every 7.6 minutes; from orbit nearly always).
    pub light: Vec4,
}

/// A view's map (a two-dimensional array, a layer a cascade) and its statement's buffer.
#[derive(Component, Clone)]
pub struct ViewCloudShadow {
    pub texture: TextureView,
    pub uniform: Buffer,
    /// VOXELDUST PATCH (WP5 W5.2): the view's cover map (the wet ground's in its third channel).
    pub wet: TextureView,
    /// VOXELDUST PATCH (ruling B405): the view's fresh snow map (its first channel the fresh snow lying), the cover map's frame.
    pub fresh: TextureView,
    /// VOXELDUST PATCH (ruling B407): the snow's floor round the eye (the game's `snow_floor`: a header, then each cell's rise
    /// and share).
    pub drift: Buffer,
}

/// The map a view without clouds binds: one texel, and a statement of no cascades.
#[derive(Resource)]
pub struct CloudShadowFallback {
    pub texture: TextureView,
    pub uniform: Buffer,
    /// VOXELDUST PATCH (WP5 W5.2): one empty texel (no wet ground).
    pub wet: TextureView,
    /// VOXELDUST PATCH (ruling B405): one empty texel (no fresh snow).
    pub fresh: TextureView,
    /// VOXELDUST PATCH (ruling B407): a zeroed header (no snow's floor).
    pub drift: Buffer,
}

impl FromWorld for CloudShadowFallback {
    fn from_world(world: &mut World) -> Self {
        let device = world.resource::<RenderDevice>();
        let queue = world.resource::<RenderQueue>();
        let texture = device
            .create_texture(&TextureDescriptor {
                label: Some("cloud_shadow_fallback"),
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor {
                dimension: Some(TextureViewDimension::D2Array),
                ..Default::default()
            });
        let mut uniform = UniformBuffer::from(CloudShadowUniform::default());
        uniform.set_label(Some("cloud_shadow_fallback"));
        uniform.write_buffer(device, queue);
        let uniform = uniform
            .buffer()
            .expect("a written uniform has its buffer")
            .clone();
        let wet = device
            .create_texture(&TextureDescriptor {
                label: Some("cloud_wet_fallback"),
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default());
        let fresh = device
            .create_texture(&TextureDescriptor {
                label: Some("cloud_fresh_fallback"),
                size: Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::Rgba16Float,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&TextureViewDescriptor::default());
        let drift = device.create_buffer_with_data(&bevy_render::render_resource::BufferInitDescriptor {
            label: Some("cloud_drift_fallback"),
            contents: &[0u8; 256],
            usage: bevy_render::render_resource::BufferUsages::STORAGE,
        });
        Self {
            texture,
            uniform,
            wet,
            fresh,
            drift,
        }
    }
}
