// ★ THE FAR TREES' DEPTH PYRAMID (B360, `far_trees.rs`): the view's depth after its prepass reduced into a pyramid of the FARTHEST
// depth over each texel's region (reverse Z: the least), level 0 at half the depth's size — the next frame's cull reads it with
// this frame's matrices and drops a far tree wholly behind everything over its rectangle.

@group(0) @binding(0) var depth: texture_depth_2d;
@group(0) @binding(1) var level0: texture_storage_2d<r32float, write>;

// Level 0: each texel the least of its 2 × 2 depth texels (clamped at the edge: a conservative reach).
@compute @workgroup_size(8, 8)
fn first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(level0);
    if gid.x >= out_size.x || gid.y >= out_size.y {
        return;
    }
    let size = vec2<i32>(textureDimensions(depth));
    let base = vec2<i32>(gid.xy) * 2;
    var least = 1.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let p = min(base + vec2<i32>(dx, dy), size - 1);
            least = min(least, textureLoad(depth, p, 0));
        }
    }
    textureStore(level0, vec2<i32>(gid.xy), vec4<f32>(least, 0.0, 0.0, 0.0));
}

@group(0) @binding(2) var src: texture_2d<f32>;
@group(0) @binding(3) var dst: texture_storage_2d<r32float, write>;

// Each next level: the least of its 2 × 2 texels of the level before.
@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_size = textureDimensions(dst);
    if gid.x >= out_size.x || gid.y >= out_size.y {
        return;
    }
    let size = vec2<i32>(textureDimensions(src));
    let base = vec2<i32>(gid.xy) * 2;
    var least = 1.0;
    for (var dy = 0; dy < 2; dy++) {
        for (var dx = 0; dx < 2; dx++) {
            let p = min(base + vec2<i32>(dx, dy), size - 1);
            least = min(least, textureLoad(src, p, 0).x);
        }
    }
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(least, 0.0, 0.0, 0.0));
}
