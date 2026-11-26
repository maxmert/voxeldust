# The forest by law, revision 1: review B (can it be built, what it costs, will it look right)

Read-only review of `forest_by_law_design.md` against the named code and the converted assets (`voxeldust-assets/nm/trees/`,
outside git). BLOCKING: T1 cannot be built as described; SHOULD: answer before the slice that uses it. Costs are estimates.

## Findings

**1. BLOCKING: child entities do not remove the try's per-frame cost, and the law's count is 5 to 15 times the try's.**
`place_chunks` rewrites every piece's `Transform` each frame while the eye moves (terrain.rs:6219-6236; only a still
picture skips it, 6405-6414). If trees are Bevy children (the precedent is the split parts, terrain.rs:4994-5005), Bevy still
propagates `GlobalTransform` to every tree, re-extracts every changed mesh instance, and uploads its input row each moving
frame. The child relation only removes the try's own write loop (try_trees.rs:221-230). The try had 26 000 entities (~8 700 trees
× 3 primitives); §4.4 means 3 900 trees within 250 m (11 700 entities) plus ~137 000 crossed planes to 1.5 km.
*Fix:* each piece's tree list goes to the GPU once, in the piece's own frame, and the piece's one matrix places it. Two ways:
(a) a custom instanced draw (per-piece instance buffer, LOD/band/frustum chosen by compute into indirect args) queued into
the G-buffer, motion and shadow phases, ~2-3 weeks, then <0.5 ms CPU; (b) automatic batching with `MeshTag` indexing a global
tree-record buffer and a "copies" mesh of K trees a entity, ~1 week, entities ÷ K. Measure Bevy's per-entity cost first.

**2. BLOCKING: the ground under a tree moves in the vertex stage, and coarser pieces lie under finer ones.**
Ground vertices morph, sink, ramp in, hold for stand-ins and open quarters, and give way under the relief
(ladder_fade.wesl:2564-2589, 2621-2630); the coarser rung stays sunk beneath the finer (1-25), so its pieces carry trees in
rung L's ground. Rigid children float or bury by metres, double in every band, and poke through where a coarse piece
sinks. *Fix:* §4.1 must state the tree's own vertex rule, transliterated from the ground's:
- a tree on rung L is drawn only inside rung L's band, or where its quarter is still open;
- its foot follows the piece's morph, sink and ramp at the foot, using a per-tree `morph_m` and quarter interpolated from
  the piece's own triangles. The try read `drawn_field_m` at rung 0 (try_trees.rs:317); on rungs 1-3 that field is up to a
  cell off the drawn mesh.
The piece's tag is full (24 clock + 4 quarter + 4 flag bits, ladder_fade.wesl:1393-1430) and rewritten by the cover switch
(terrain.rs:4256-4261), so trees read it through a per-piece slot table. State which stacked piece owns a tree (its foot's slice).

**3. BLOCKING: the converted fir is 2.54 times too small, so the try's pictures are not at the asset's size.**
The FBX states `OriginalUnitScaleFactor` 2.54; the glTF has node scale 0.001 and a mesh 8.48 m tall with ~3 m crowns. The try
draws it at scale one (try_trees.rs:205-211): 8.5 m firs, 39 % of Unity's size (LODGroup `m_Size` 20.25 m; the cross mesh,
in metres, centred at y 9.86 m). §3.3's 19.6 m / ~8 m are right; the density and T0's renders depend on it. *Fix:*
`fir_convert.py` applies 2.54 and bakes the node scale, gated against `m_Size` and the cross mesh's AABB (else the LOD3 →
cross switch jumps 2.54×).

**4. SHOULD: textures. §1 says 2 048 px, but the leaves are 4 096 px, and none of them has mips.** `T_Fir_leaves_BC_T`
and `_N` are 4096², `T_Fir_bark_01_BC` and `_N` are 2048×4096. Bevy's PNG loader makes one mip level (bevy_image
image.rs:1157) and expands RGB to RGBA8. One species costs about 228 MiB unmipped, and distant needles sample a 4K map with
no mips: shimmer and texture-cache thrash, a likely part of the try's 2×. *Fix:* send the trees through `vd-surface-import`
(KTX2, BC7 colour / BC5 normal, box mips in linear light). Cutout alpha needs coverage-preserving mips (Castaño 2010), or the
needles thin out with distance. Size per client setting (B178 Q8): ~76 MiB a species at 4K, ~20 MiB at 2K.

**5. SHOULD: the glTF's vertex data and materials.**
- `COLOR_1` holds the leaf wind weights: 0-65535 on the leaves, zero on the bark. Bevy 0.20 maps only `Colors(0)` and drops
  the rest (bevy_gltf vertex_attributes.rs:303-323).
- `COLOR_0` is all 255. It adds `VERTEX_COLORS` and one varying for nothing.
- The leaves are `alphaMode: BLEND`. The pack clips at 0.5 (leaves) and 0.6 (cross).
- Every material, bark included, is `doubleSided`.

*Fix in the converter:* write `_WIND` and register it in `GltfPlugin::custom_vertex_attributes`, drop `COLOR_0`, write MASK
with the pack's cutoffs, and make the bark single-sided. Confirm what `TEXCOORD_1` carries.

**6. SHOULD: the crossed-plane mesh and the level distances.** `Fir_06_Forest_cross.asset` is a Unity YAML Mesh (52
vertices, 44 triangles, hex `m_VertexData`), with its own 4096×1024 atlas and normal map. It needs a small parser (about 1
day). The pack's LODGroup thresholds (1.7 / 0.999 / 0.737 / 0.215 / 0.025 of 20.25 m) put LOD3 out to about 82 m and the
cross to about 700 m at Unity's 60° FOV. §4.3/§4.4's 40 m and 1.5 km are a different choice. *Fix:* state the switch in
pixels by our own rule, and gate the pops by the seam law (B27).

**7. SHOULD: §4.2. The ground's light is the engine's own, so trees get it for free, but not the transmission.**
The ground is `ExtendedMaterial<StandardMaterial, LadderFade>` (lib.rs:1525-1573) and is lit through `apply_pbr_lighting`.
That is the vendored `pbr_lighting.wesl` (clouds' shadow, air under the sphere: 932-975), the view's sky map and the sky
pass's march to depth (the haze, PATCH.md rows 4, 6), so any StandardMaterial extension is lit as the ground is. A tree
material needs only its own vertex stage (wind, finding 2, previous place) and prepass/deferred fragment (hashed alpha).

Thin-leaf transmission is lost under the default one geometry pass (B130), because the G-buffer packs no
`diffuse_transmission` (vendor deferred/functions.wesl:21-80). The options are a G-buffer patch, or foliage drawn forward as
the sea is. Also, `_T` in `T_Fir_leaves_BC_T` is the cutout alpha: NM's leaf shader does `clip(tex.a − _Cutoff)` and has no
translucency. It is not a transmission map, so the needles' transmittance needs a named calibration.

**8. SHOULD: motion and hashed alpha under the reconstruction.** Bevy gives a newly spawned entity no previous place
(motion.rs:26-29: about 23 px at 528 m/s). Every piece rebuild respawns its trees: rough → 128 m → 16 m ground, thinning, the
climate record (chunks.rs:4345-4399). So the tree's prepass must use the ground's rule: `step_point` plus last frame's ramp
(ladder_fade.wesl:2706-2740), and the sway at last frame's second. Hashed alpha must be object-space and stable (Wyman &
McGuire 2017), with no per-frame term. The FSR 2.2 clamp (reconstruction.wesl:157-167) keeps per-frame noise as shimmer, and
there is no thin-feature lock. Measure walking and the 528 m/s flight at the 0.67 scale.

**9. SHOULD: discard on this GPU, and the "first two cascades".** On the ground, discard measured +9.4 ms against +4.4 ms
for one layer (ladder_fade.wesl:64-67). Masked foliage defeats Apple's hidden-surface removal at 4-10× overdraw. Bevy's
cascades (4 of them, reach 3.48 km = rung 2's reference switch, the first 54 m, then 217 / 869 m, 2048 px;
terrain.rs:116-118, 377, 5286-5294) cannot be limited per entity. *Fix:* in the shadow pass, collapse trees past 217 m in the
vertex stage (distance from the origin, as the ground's prepass does).

**10. SHOULD: §4.3. The fold is not exact as stated, and the handover will show a colour step unless it is calibrated.**
- (a) Matérn's core is r = cell/√π, which is the crown radius, so crowns overlap below 2r. The carded crowns are also porous.
  The meshes' cover seen from above is therefore not c. Measure it on top-down renders of the meshes.
- (b) The default path writes one albedo, normal and shadow byte per pixel. Li–Strahler's four components must fold into the
  base colour, `diffuse_occlusion` and the B187 shadow byte.
- (c) Mesh trees past the cascades cast nothing, so their ground is fully sunlit, while the term has K_z.
- (d) The handover is complementary in DENSITY, P_v(λ) = P_v(wλ)·P_v((1−w)λ). It is not a colour blend.
- (e) A per-tree on/off by hash pops (B27). Dissolve it through the alpha threshold instead.
- (f) Crowns 3-8 px wide at the handover vanish into a mean.

*Fix:* splat the placed trees' crowns into the detail map's fine level, about 2 texels per 8 m crown at rungs 3-4. That is
the same trees, so it is an exact fold. Use the analytic term past that. Fit the crown radiances from renders of the meshes.
On slopes, measure the zeniths from the radial (GOST, Fan et al. 2014).
*Data:* the material planes are full (substance.rs:807-829), and so are the fine/own texels (normal + river,
detail.rs:73-78). The fold needs a new RGBA8 plane at 18² (r̄ or H, ℓ/r, fir/pine/snag mix; 1.3 KB per piece) and an R8 crown
cover at 128² (16 KB per piece).
*Shader:* about 50 ALU operations, under 0.3 ms. Count the bindings against the Metal limits first: the group already has 11
textures and 3 storage buffers.

**11. SHOULD: §4.3's pixel thresholds against the distances.** A 20 m tree is 8 px at 2.2 km and 2 px at 8.7 km at the
reference pixel (geometry.rs:1160-1172). At the owner's 0.67-scale window (about 1 300 rows) it is 8 px at 4.0 km and 2 px at
15.9 km. That is 4.7-16 M trees as instances, which disagrees with §4.4's "~1.5 km". The term must take over at crowns of
8-10 px.

**12. SHOULD: rebuilds and hidden pieces.** The ecotone's 16 m cells need the 16 m tiles (ecotone.rs:21-25), so the tree
set changes at each rebuild and trees pop near the eye. Decide: trees wait for the whole ground, then dissolve in. B89 hides
a piece by its ground's `peak_m` (ladder_view.rs:1859-1935), so trees whose crowns clear a ridge vanish with their piece. Add
the canopy height to the peak, and to the B55 band for Q6.

**13. SHOULD: the Matérn level is one lattice per level.** `Level::new(seed, level, n_l)` takes one cell count
(points.rs:96-120). "The cell √CA(H_ref) of the stand" varies by place: two lattices meet in a line (B233). The rule keeps
about 0.98 points a cell (points.rs:7-8, 30), so λ ≤ ~1/s². That is a cap wherever crowns are smaller (B23). *Fix:* one
body-wide cell, sized by the smallest crown a law gives; thinning carries the rest. On the builder this is cheap: about 11k
i128 chord tests per rung-0 piece, about 180k per rung-2 piece.

**14. NOTE: the Q6 shell** touches morph targets, sink bounds, culling boxes, casters, sea sheets, the B55 band: displace in
the vertex stage (height × cover) on both rungs, past the mesh range only. ~1 week.

**15. NOTE: the relief.** Rung 0 gives way, and the relief mesh carries up to 0.5 m (ladder_fade.wesl:2621-2630), so trunks
float in hollows. Read the relief base, or rely on the roots: the mesh's −0.51 × 2.54 ≈ 1.3 m below the foot.

## Cost at 200 trees/ha (§4.4 distances; assumed LOD1 to 100 m, LOD2 to 175 m, LOD3 to 250 m)

| Band | Trees | Triangles each | Triangles |
|---|---|---|---|
| LOD0 < 40 m | 101 | 7 115 | 0.72 M |
| LOD1 40-100 m | 528 | 2 906 | 1.53 M |
| LOD2 100-175 m | 1 296 | 1 701 | 2.20 M |
| LOD3 175-250 m | 2 003 | 693 | 1.39 M |
| cross 0.25-1.5 km | 137 400 | 44 | 6.05 M |

11.9 M triangles round the eye, ~2.1 M in the frustum, +1-2 M in two cascades; vertices 2-3 ms (B127: ~0.6 ms/M); 5-15 M
masked fragments 3-8 ms. GPU ≈ +5-11 ms (16.5 → 22-28 ms); ~80 batched draws a pass; the CPU decides finding 1.

The try's 2× is unsplit: 26k transform writes and re-extraction, all 8.7k trees in 4 cascades, unmipped 4K maps, discard,
and a full respawn every 25 m (try_trees.rs:168-215). Split it first (`VD_CLIENT_UNPACED=1`, `gpu_clock`; still eye, shadows
off, KTX2 mips).
