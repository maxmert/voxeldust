// ★ THE CLOUDS' COMPOSITE (ruling B131; slice C0): the march's light and transmittance at a quarter of the display, read
// bilinear at each display pixel, laid over the display picture after the reconstruction and the points pass, before bloom:
// the picture times the cloud's transmittance, plus the cloud's light (the pipeline's blend: one and the source's alpha).
// C0 reads no depth here: a cloud's edge against the ground blurs over a quarter-display texel (C4's depth-aware upsample).

#import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput

@group(0) @binding(0) var march_tex: texture_2d<f32>;
@group(0) @binding(1) var march_sampler: sampler;

@fragment
fn composite(in: FullscreenVertexOutput) -> @location(0) vec4<f32> {
    return textureSampleLevel(march_tex, march_sampler, in.uv, 0.0);
}
