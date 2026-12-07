// ★ THE FAR TREES' CULL (B360, `far_trees.rs`): every far tree against the main view — the near ring's band (its own draw at or
// over the band's keep: the near tiles draw it under, so never both and never neither), the far fade into the ground's term,
// its least pixels of the reference view, the view's frustum — each one kept appended to its variant's list and counted into
// that variant's indirect draw.

struct Cull {
    clip_from_world: mat4x4<f32>,
    eye: vec4<f32>,
    origin: vec4<f32>,
    facing: vec4<f32>,
    // The near band's start and end, the far fade's start and end (metres).
    bands: vec4<f32>,
    // Pixels per height over distance at the reference view, the least pixels.
    px: vec4<f32>,
    // The trees' slots to read.
    count: vec4<u32>,
    // ★ The depth pyramid's frame (G2): last frame's clip matrix, eye and far frame, and the pyramid's level-0 size, levels and
    // validity.
    pyr_clip_from_world: mat4x4<f32>,
    pyr_eye: vec4<f32>,
    pyr_origin: vec4<f32>,
    pyr_facing: vec4<f32>,
    pyr: vec4<u32>,
}

// Two `vec4<u32>` a tree: (foot x, y, z, scale) as bits; (turn as four signed bytes, stretch | height as halves,
// variant | draw << 16, nought).
@group(0) @binding(0) var<storage, read> trees: array<vec4<u32>>;
// Three a variant: (centre x, y, z, radius); (frames, list start, list room, nought); (the crown's half width, half height).
@group(0) @binding(1) var<storage, read> variants: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> list: array<u32>;
// Five words a variant (the indexed indirect draw): the count its second.
@group(0) @binding(3) var<storage, read_write> args: array<atomic<u32>>;
@group(0) @binding(4) var<uniform> cull: Cull;
// ★ The farthest depth over each texel's region of last frame's view (reverse Z: the least).
@group(0) @binding(5) var pyramid: texture_2d<f32>;

// ★ WHETHER A SPHERE STOOD WHOLLY BEHIND LAST FRAME'S DEPTH (its centre `c` and radius `r` in the far frame's own axes): its
// rectangle in last frame's view, the pyramid's level where it spans about two texels, the farthest depth there against the
// sphere's nearest point's. Never true where it stood off or across the screen's edge, or before the eye's near reach.
fn occluded(c_local: vec3<f32>, r: f32) -> bool {
    if cull.pyr.w == 0u {
        return false;
    }
    let c = cull.pyr_origin.xyz + turned(cull.pyr_facing, c_local);
    let clip = cull.pyr_clip_from_world * vec4<f32>(c, 1.0);
    if clip.w <= r * 2.0 {
        return false;
    }
    let ndc = clip.xy / clip.w;
    let ext = vec2<f32>(abs(cull.pyr_clip_from_world[0][0]), abs(cull.pyr_clip_from_world[1][1])) * r / clip.w;
    let lo = vec2<f32>(0.5 * (ndc.x - ext.x) + 0.5, 0.5 - 0.5 * (ndc.y + ext.y));
    let hi = vec2<f32>(0.5 * (ndc.x + ext.x) + 0.5, 0.5 - 0.5 * (ndc.y - ext.y));
    if lo.x < 0.0 || lo.y < 0.0 || hi.x > 1.0 || hi.y > 1.0 {
        return false;
    }
    let size0 = vec2<f32>(f32(cull.pyr.x), f32(cull.pyr.y));
    let span = max((hi.x - lo.x) * size0.x, (hi.y - lo.y) * size0.y);
    let level = min(u32(ceil(log2(max(span, 1.0)))), cull.pyr.z - 1u);
    let dims = vec2<i32>(textureDimensions(pyramid, level));
    let a = clamp(vec2<i32>(lo * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    let b = clamp(vec2<i32>(hi * vec2<f32>(dims)), vec2<i32>(0), dims - 1);
    var farthest = 1.0;
    for (var y = a.y; y <= min(b.y, a.y + 1); y++) {
        for (var x = a.x; x <= min(b.x, a.x + 1); x++) {
            farthest = min(farthest, textureLoad(pyramid, vec2<i32>(x, y), i32(level)).x);
        }
    }
    // The sphere's nearest point toward last frame's eye, its depth (reverse Z: the greater the nearer).
    let toward = normalize(cull.pyr_eye.xyz - c);
    let near = cull.pyr_clip_from_world * vec4<f32>(c + toward * r, 1.0);
    if near.w <= 0.0 {
        return false;
    }
    return near.z / near.w < farthest;
}

fn turned(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

@compute @workgroup_size(256)
fn cull_trees(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= cull.count.x {
        return;
    }
    let a = trees[2u * i];
    let b = trees[2u * i + 1u];
    let scale = bitcast<f32>(a.w);
    if !(scale > 0.0) {
        return;
    }
    let local = vec3<f32>(bitcast<f32>(a.x), bitcast<f32>(a.y), bitcast<f32>(a.z));
    let sh = unpack2x16float(b.y);
    let variant = b.z & 0xffffu;
    let draw = (f32((b.z >> 16u) & 0xffu) + 0.5) / 64.0;
    let foot = cull.origin.xyz + turned(cull.facing, local);
    let d = length(foot - cull.eye.xyz);
    let near_keep = 1.0 - smoothstep(cull.bands.x, cull.bands.y, d);
    let far_keep = 1.0 - smoothstep(cull.bands.z, cull.bands.w, d);
    if draw < near_keep || draw >= far_keep || cull.px.x * sh.y / max(d, 1.0) < cull.px.y {
        return;
    }
    // The impostor's sphere in the world: its centre at the tree's own size and turn, its radius by its widest axis.
    let v0 = variants[3u * variant];
    let v1 = variants[3u * variant + 1u];
    let turn = normalize(unpack4x8snorm(b.x));
    let across = vec3<f32>(sh.x, 1.0, sh.x) * scale;
    let centre = foot + turned(cull.facing, turned(turn, v0.xyz * across));
    let radius = v0.w * scale * max(sh.x, 1.0);
    // The frustum's four side planes (the clip matrix's rows), the sphere wholly outside one of them culled.
    let m = transpose(cull.clip_from_world);
    let p = vec4<f32>(centre, 1.0);
    var planes = array<vec4<f32>, 4>(m[3] + m[0], m[3] - m[0], m[3] + m[1], m[3] - m[1]);
    for (var k = 0; k < 4; k++) {
        let pl = planes[k];
        if dot(pl, p) < -radius * length(pl.xyz) {
            return;
        }
    }
    // ★ (Wholly behind last frame's depth: not drawn.)
    let centre_local = local + turned(turn, v0.xyz * across);
    if occluded(centre_local, radius) {
        return;
    }
    let base = u32(v1.y);
    let room = u32(v1.z);
    let slot = atomicAdd(&args[variant * 5u + 1u], 1u);
    if slot < room {
        list[base + slot] = i;
    }
}
