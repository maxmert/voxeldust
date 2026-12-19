// ★ THE CLOUDS' COMPOSITE (ruling B131; slice C0): the march's light and transmittance at a quarter of the display, read
// bilinear at each display pixel, laid over the display picture after the reconstruction and the points pass, before bloom:
// the picture times the cloud's transmittance, plus the cloud's light (the pipeline's blend: one and the source's alpha).
// C0 reads no depth here: a cloud's edge against the ground blurs over a quarter-display texel (C4's depth-aware upsample).

import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;

@group(0) @binding(0) var march_tex: texture_2d<f32>;
@group(0) @binding(1) var march_sampler: sampler;
// ★ THE FLASH IN THE CLOUDS (the night's whiteout cure, `clouds_march.wesl`'s `flash_out`): the march's factor and this frame's
// light (rgb: the flash's luminous power in its tint over the factor's scale), added over the clouds at the display's rate.
@group(0) @binding(2) var flash_tex: texture_2d<f32>;
@group(0) @binding(3) var<uniform> flash_light: vec4<f32>;

@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    let clouds = textureSampleLevel(march_tex, march_sampler, in.uv, 0.0);
    let flash = textureSampleLevel(flash_tex, march_sampler, in.uv, 0.0).x;
    return vec4<f32>(clouds.rgb + flash * flash_light.rgb, clouds.a);
}
