# The forest by law — design (Step 3b, ruling B285; REVISION 2.1, 2026-11-26)

Answers B285 item 1 ("Design the forest by law": density and sizes by published laws, species by the climate, THE FAR FORM AS
THE TREES' OWN FOLD, our own batched drawing with wind; one design with reviews before more code). Bound by: B227 (every rung
the same view, only coarser), B233 (no seam or straight line at any rung), B23/B38 (no caps or knobs; a law's output or a NAMED
calibration), B27 (the seam law: no pop the eye sees), B246 (visual questions as renders), SL10 (one generator, two hosts, no
drift), SL6, V4 (trees are the owner's art assets placed by law; a tree's identity and record; the server's skeleton), **V10
("No impostors": near the full asset, middle the asset's own coarser MESH levels instanced, far the CANOPY FOLD as a textured
surface)**, R-15 (APPROVED: the canopy fold in the pyramid entry — per coarse cell occupancy, mean height, mean colour — from
the realm's shard, so the far forest shows what players felled), the seed ruling (trees are public; wood must never pay by seed).
Sources `forest_sources.md` ([S] read, [2] second-hand, [M] memory — read before the build, [A] ours). Reviews:
`forest_by_law_review_A_rules.md` (12 findings, 3 blocking), `forest_by_law_review_B_technical.md` (15 findings, 3 blocking);
§8 lists how each is answered.

## 1. What exists and is reused
The cover law (`terrain::substance::CoverClimate`, BIOME1's life form and its share `c`) and its per-cell ecotone law
(`terrain::substance::ecotone`: TREELIM at each cell's height, the soil bucket); the floor (`CoverClimate::floor`, LAI, `T`); the
hashed Matérn II points (`terrain::fine::points`, integer-exact, seam-free, one cell count a level); the 16 m tiles (both hosts);
the terrain pieces (built on the builders with their detail map, placed each frame); the owner's packs (outside git; firs
`Fir_01`–`Fir_08` in Plant / Small / Medium / Standalone / Forest / Dead, LOD0–3 each; forest, dwarf and beach pines; beech).

## 2. The rules every part keeps
1. **The trees are one function in `vd-terrain`** (`terrain::forest`), integer/`Gf` arithmetic under the float fence, reading only
   the seed, the charter, the climate record and the 16 m tile's own words — NOT the client's ecotone bench path (`client::
   ecotone` is client-only, switch-driven and rung-dependent), NOT the client's gully snow. Both hosts compute the same trees; a
   BYTE GATE (server vs client, the same tile) in T0. No new data crosses for the near trees (SL6 none).
2. **A tree exists only with its 16 m tile**, never by the rung drawn or the tiles held; one piece owns it (its foot's cell).
3. **The fold.** The far forest is the fold of the same law (B227): R-15's entry, a law's mean per coarse cell, never a separate
   canopy layer. No impostors (V10): no card, no crossed plane.
4. **No cap or knob.** Every distance and threshold below is a law's output, the pack's own number, or MEASURED under B27's seam
   law and kept in the one tuning struct; every interim is named and registered in DEFERRED.
5. **A tree has an identity** (V4 (c)/(d), V6): its 16 m cell and its Matérn index; its collider (later) from the same words; the
   frozen patch (F1) holds a built area's trees; a felled tree is a one-hop diff that the far fold also shows (R-15).

## 3. The laws (in `terrain::forest`)
- **3.1 Where.** A 16 m cell holds trees where the ecotone law (the terrain crate's, at the cell's own height and soil) places
  a tree form, with the share `c` its texels draw. Water, the soil law's bare cells, the river's ground hold none; the year-round
  snow by the climate law only (the gully snow is look, never placement).
- **3.2 How many — the crown cover.** `c` is the cover law's green share (fAPAR-like: leaves seen from above). The CROWN cover is
  `c_k = c / n_v`, `n_v` the variant's own nadir coverage (baked from its mesh, §4.3; the crowns are porous). The density
  `λ = −ln(1 − c_k) / A_v` (Boolean crowns: the union covers `c_k` with overlaps counted), `A_v` the variant's crown disc
  (Jucker 2017's `D = 0.557·(H·CD)^0.809` [S] with LPJ-GUESS's `H = 40·D^(2/3)` [S] a reading against the asset). Reineke's
  `SDI_max` (spruce 1 461/ha, Vacchiano 2013 [S]) and Long's closure stay readings (Q1).
- **3.3 How big.** The stand's height by Klein 2015's `P − PET` law (its unit and range READ before T1 — [2]); each tree's
  height from the stand's by the size law (3.4); the variant whose own height is nearest, scaled to the law's height EXACTLY (no
  ±band; the owner judges the scaled art in renders — Q4).
- **3.4 The sizes.** Old growth everywhere for now (a NAMED INTERIM: no disturbance law on held fields; Thonicke 2001 needs
  daily topsoil water and lightning — Q2). The size spread waits for a diameter-growth law (`g`, a named gap): until then each
  tree's height is the stand's, varied only by the variant set.
- **3.5 Which conifer.** Each species kept by its own limits (Hickler 2012 `europe.ins` [S]: GDD5, the coldest month, the
  drought word — its sign read first) on the held seasons and bucket; the packs' firs play the shade-tolerant boreal conifer;
  where fir and pine both pass, the drought word alone decides (no fire until a fire law); dwarf pines over the treeline where
  GDD5 ≥ 200 (LPJ-GUESS's shrub limit [S]); beach pine waits for a law. The leaf hue by the star (B176 Q2).
- **3.6 Where each tree stands.** A tree LEVEL of `fine::points` at ONE fixed cell for every place (the 4 m rung: at most 625
  candidates a hectare, the closure needs ~200): each kept candidate a tree with the chance `λ·s²` by its hash (dependent
  thinning keeps the hard core `s/√π`, a geometric minimum, never the crown; crowns overlap as the Boolean law counts). Old
  growth's clustering beyond the crown waits for a measured pair correlation (named gap).
- **3.7 Snags.** By old growth's measured mortality and the standing share (Fraver 2008 [S]: ~6.8 % of live stems, §7b; the
  earlier `m·τ_s` 13.5 % refuted), the pack's Dead variant, the larger first (Q3).

## 4. The drawing
- **4.1 Per-piece instance buffers.** The builder computes its piece's trees (the 16 m tile's, in the piece's frame: position,
  turn, scale, variant, identity) into ONE GPU instance buffer a piece; the draw is our own instanced pass into the G-buffer,
  the motion and the shadow passes with ONE matrix a piece (children entities refuted: the piece's transform changes every
  moving frame, re-propagating every child). Cost ~2–3 weeks (review B §1); the MeshTag-indexed alternative ~1 week (Q5).
- **4.2 The tree's foot moves with its ground.** Each instance carries its foot's morph target and quarter; the vertex stage
  applies the same morph, sink, ramp and relief rule the ground's vertex applies (`ladder_fade.wesl` 2564–2630), so a tree stands
  on the drawn ground in every band and fades with its piece (it never floats, sinks or doubles). Cull bounds include the
  trees' heights; a hidden piece's trees whose crowns clear the ridge stay drawn (the occlusion set reads the canopy height).
- **4.3 Levels and the fold — no impostor.**
  - Near and middle: the pack's LOD0–3 at the pack's own switch points (Unity's LODGroup screen heights 0.999 / 0.737 / 0.215 /
    0.025), instanced.
  - Far: the ground's CANOPY TERM. Each variant's mesh is BAKED once (offline, from the asset itself) into a small table: its
    coverage, mean lit colour and shadow over view zenith × sun angle. Per 16 m sample of a texel the term is Li–Strahler's
    four components from that cell's λ and the variant's table (visible ground `P_v = e^(−λ·A_v(θ_v))`, sunlit ground,
    sunlit/shaded crown), FOLDED LINEARLY over the texel's samples (the ecotone's own sample fold), so a forest edge keeps its
    brightness at every rung (review A §2). It writes the G-buffer's albedo, occlusion and shadow from the same lit materials.
  - The handover splits DENSITY, never colour: past a distance each tree drops by its hash against a weight `w(d)` that falls
    across a band, while the canopy term draws `(1 − w)` of the stand's λ; expected coverage and colour are continuous; the
    band and its width MEASURED under B27 (a dither in time over a few frames for the single tree that crosses). The crown-scale
    texture: the placed crowns splatted into the detail map at the handover rungs (3–4) so the term keeps their pattern.
  - Beyond the 16 m tiles held: R-15's entry per coarse cell (occupancy, mean height, mean colour) — the law's own fold of the
    16 m cells' trees under it. Where it comes from: Q6.
  - The skyline: the canopy's mean height in the far fold, morphing in across the band (part of R-15's fold, not a layer).
- **4.4 The material.** A `StandardMaterial` extension (the ground's vendored lighting: the air, the sky light, the clouds'
  shadows, the haze come with it), needles alpha-MASKED with a hashed threshold stable in object space (the reconstruction keeps
  no noise), two-sided leaves only, the motion vectors by the ground's previous-frame rule; textures through `vd-surface-import`
  (KTX2 BC7/BC5, coverage-preserving alpha mips; the leaves' 4 096² ~228 MiB a species without it). Leaf transmission is lost
  in the deferred G-buffer (a named gap; the pack's `_T` is cutout, not transmission). The wind (look only): each tree's first
  bending mode under the climate record's wind (Moore & Maguire 2004, to read); the leaves' weights from the pack's `COLOR_1`
  (Bevy's loader drops it: our import keeps it as a custom attribute; `COLOR_0` is white and dropped). Snow on the crowns by the
  snow law (B279) — a T4 item.
- **4.5 Shadows.** Foliage masked casters only near; past that, the tree collapses in the shadow pass's vertex stage and the
  canopy term carries its shadow.
- **4.6 Cost (estimate, review B).** ~11.9 M triangles round the eye at closure, ~80 batched draws a pass, +5–11 ms on the GPU
  (16.5 → 22–28 ms at the walker). First MEASURED: the try's 2× split into CPU and GPU (`VD_CLIENT_UNPACED=1`, `gpu_clock`).

## 5. The assets
`fir_convert.py` fixed: the node's leftover scale 0.001 removed (the meshes are in metres: LOD0 19.63 m — review B's "2.54×"
refuted by the accessors), `COLOR_1` kept, leaves `MASK`, bark single-sided, textures to `vd-surface-import`. Each pack's EULA in
`THIRD_PARTY_NOTICES.md`. The baked tables (§4.3) by an offline tool from the same meshes.

## 6. Slices
- **T0 (bench, no game change):** `terrain::forest` with its unit tests and the BYTE GATE; maps on three bodies (the home
  planet, the desert world, a moon) of `c`, λ, height, variant, species, snag share; Reineke and Long as readings; Klein,
  Jucker, Hickler read at source; the try's 2× split into CPU and GPU.
- **T1:** the per-piece instance buffers, the foot's morph, the material, the near LOD0–3; renders at 2 m, 25 m, 300 m.
- **T2:** the baked tables, the canopy term, the density handover, R-15's far fold; renders at 2 m … orbit — no edge, no pop.
- **T3:** the wind. **T4:** more species and sizes, snags, saplings, snow on the crowns, the broad-leaved forest.
Each slice ends with renders on three bodies for the owner's look; targeted tests; HR5 coverage owed at the base freeze.

## 7. Questions for the owner (recommendation first)
- **Q1 density:** the crown cover from the cover law's share (fold-exact, ~200/ha at the pack's fir) / Reineke's maximum / Long.
- **Q2 disturbance:** old growth everywhere now / Thonicke's fire law (a climate-chain change).
- **Q3 snags:** drawn now at `m·τ_s` / later.
- **Q4 sizes:** the nearest variant scaled to the law's height exactly / one variant scaled.
- **Q5 the draw:** our own per-piece instanced pass (~2–3 weeks, the right one) / the MeshTag path (~1 week, a stepping stone).
- **Q6 R-15's far fold:** computed by the CLIENT from the law's expectation now (no crossing), the shard's plane with the edit
  system (felled trees) / the shard's plane now.

## 7a. The owner's rulings (B286, 2026-11-26)
Q1 "the most realistic": a natural old-growth stand — the canopy from the cover share (§3.2), smaller trees beneath and in the
gaps by the size law (§3.4, its growth term read before the build), Reineke a ceiling reading; Q5 our own per-piece pass; Q6 the
SERVER's R-15 plane from the start (the shard folds the law per coarse cell; its size stated at the build); Q2 old growth now,
Q3 snags now, Q4 the nearest size scaled exactly.

## 7b. Read at source for T0 (2026-11-26; `forest_sources.md` §8) — corrections to §3
- **Height (§3.3):** Klein 2015's `P − PET` is the year's sum in mm/yr with HARGREAVES PET (ours is the chain's Priestley–Taylor:
  a named difference to bench); the abstract's slope is per cm (0.0077 m/mm); boreal stands reach under 40 % of the
  water-limited maximum (a temperature term missing — named gap).
- **Crown (§3.2):** Jucker 2017 Appendix S4's Palearctic gymnosperm coefficients (boreal α 1.430, β 0.649; temperate coniferous
  0.974 / 0.748) give a 20 m tree a 6.1–7.1 m crown — they replace the global equation's 8.5 m.
- **Species (§3.5):** LPJ-GUESS's `drought_tolerance` — LOWER is more tolerant (a species establishes where the growing season's
  upper-soil water share reaches it: spruce 0.43, fir 0.35, beech 0.30, pine 0.25); ONE LPJ-GUESS version named (4.0 differs).
- **The understorey (§3.4, B286 item 1):** Fraver 2008's boreal *Picea abies* mortality and growth by class with Gove 2017's
  steady state give de Liocourt's q ≈ 1.31 per 5 cm; the canopy count from the crown tiling fixes the scale; the worked 20 m stand
  316–665 stems/ha ≥ 5 cm, basal area 30–51 m²/ha, 34–59 % of Reineke's maximum (natural stands 41–55 %). The ⅔-of-top-height
  layer rule [M] read first. Height of a small tree by the Korf curve (Norway's λ 20, C 2.5) through 1.3 m and the canopy tree.
- **Snags (§3.7) CORRECTED:** only 42 % of Fraver's dead trees stand: snags ≈ 6.8 % of live stems (8.4 % observed), not 13.5 %.

## 8. The reviews answered
A1 (server can't compute) → §2.1 `terrain::forest` + byte gate. A2 (fold not exact) → §3.2 crown cover from `n_v`, Boolean λ,
§4.3 baked tables folded linearly. A3 (impostors) → §4.3 no crossed plane (V10). A4 → §2.2, §4.2. A5 (hidden numbers) → §3.3 no
±12 %, §3.5 no fire rule, §4.3 the pack's own switch points and MEASURED bands, H_ref gone (one fixed cell). A6 → §3.5 the star's
hue, §4.4 snow, §5 notices, §6 three bodies. A7–A8 → §2.5. A9 → §4.3 the skyline inside R-15's fold. B1 → §4.1. B2 → §4.2.
B3 → §5 (refuted, the scale fixed). B's SHOULDs → §4.3–§4.6, §5.

## 9. T1's build plan (2026-11-26; B287 "Good, build the drawing", the owner's Q5 "our own batched pass")
Bevy 0.20 lets a renderer put its own items into a binned phase with its own pipeline and draw command (`examples/
shader_advanced/custom_phase_item.rs`: `BinnedRenderPhaseType::NonMesh`). The ground already writes the deferred G-buffer through
the vendored `bevy_pbr`'s prepass (`prepass/io.wesl`'s `FragmentOutput`: normal, motion vector, the packed G-buffer and the
lighting pass id; `deferred/functions.wesl`'s `deferred_output`). The trees join the SAME passes, so they are lit by the same
deferred lighting (the air, the sky light, the clouds' shadows, the haze) with no forward copy of it.
- **T1a — one pass, one kind.** A `TreeBatch` per drawn piece and variant LOD part: its instances (the piece-frame foot, turn,
  scale, identity) in ONE storage buffer, the piece's placement (centre and facing, carried as the ground's pieces are) in ONE
  uniform a frame. Items queued into `AlphaMask3dDeferred` (the needles' and leaves' cutout), `Opaque3dDeferred` (bark),
  `Shadow` (every cascade's view) and, with `VD_DEFERRED=0`, `Opaque3d`/`AlphaMask3d`. The draw command: the prepass view bind
  group (0, 1), the batch's group (2), the variant's material group (3: base colour, normal, the ORM KTX2), then ONE
  `draw_indexed` with the instance count, the mesh's slice from Bevy's `MeshAllocator`. The shader imports the prepass IO and the
  deferred output, alpha-masked by a hashed threshold stable in object space (§4.4), the motion vector from the piece's previous
  placement. Renders at 2 m, 25 m, 300 m beside the try's entities (the same trees), and the frame split CPU/GPU.
- **T1b — every kind, the LODs, the foot.** All variants (firs, pines, beeches, oaks); the pack's LOD0–3 by the screen heights
  (§4.3) chosen per instance in a compute pass or per batch by distance band; the foot's morph and sink as the ground's vertex
  (§4.2); the trees placed per 16 m tile by `forest::trees_in` on the builders' threads, never round the eye alone.
- **T1c — the try retires.** `try_trees.rs`' entities go; the depth-only cost of the cutouts measured (§4.6).
Costs and pictures at each sub-slice; T2 (the canopy term and R-15's far fold) after T1's look.

**T1b–T1c BUILT (2026-11-27; the mixed beech stand 30 m over its ground, GPU / wall frame, unpaced, the canopy law the default):**
- THE TILES: the trees' level's cells in squares of 128 (~256 m), each tile's trees made ONCE on two worker threads by
  `forest::trees_in` (its seed shadows' margins: every tile its neighbours' trees), kept while the 16 m and 128 m tiles held
  round it stay the same (a fingerprint read every 60 frames), batched in the tile's own frame (the eye's move writes one
  placement a tile; a tile regroups only when its trees change their level). The ground settled 350 → 165 s at the stand (the
  placement off the main thread); the GPU frame unchanged (131 ms: the same 25 470 trees within the 400 m reach).
- THE CASCADES' SLICES: a batch drawn into a shadow cascade only where its view depths, widened by its height over the sun's
  slope, meet the depths whose receivers read that cascade (`[(1 − overlap)·far_{k−1}, far_k]`) — 127.8 → 67.6 ms GPU, 175 →
  103 ms wall, the pictures the same (`VD_TREE_SLICES=0` the control).
- THE PACK'S OWN SWITCH POINTS (§4.3): each prefab's LODGroup bound and screen heights (`lods.txt`, read from the four packs'
  prefabs, the oaks' from their overrides), at the reference view's 45° field, the last mesh level past them (the crossed card
  refused, V10) — 69.4 → 60.1 ms GPU at the stand, 45.1 → 41.0 on foot in the savanna; no gain from 132 m (every tree at its
  last level either way). `VD_TREE_LOD_BIAS` a look's comparison.
- THE FOOT: within the reach the ground is drawn at rungs 0–1 of the same 16 m field (rung 0 to ~470 m), so no foot morph is
  owed; it returns with T2's handover.
- T1c: the try's entity a part RETIRED; the pass is the trees' only drawing (`VD_TREE_PASS` gone).
- ★ THE BARK WAS NEVER DRAWN BY THE PASS (FOUND 2026-11-27 at the savanna on foot: the pines stood as crowns with no trunks under
  T1a and T1b alike, the entities' builds drew them whole; the trunks' shadows stood): Bevy 0.20's deferred node draws the
  `Opaque3dDeferred` phase only when it holds MESH items (`bevy_core_pipeline` `deferred/node.rs` 225–227), never non-mesh
  items alone, and nothing else in our frame is drawn there. The bark now joins `AlphaMask3dDeferred` (its pipeline without a
  discard). Every pass reading above lacks the bark's G-buffer draw; T1a's fir look was judged from above, where the crowns
  hide the trunks.
- STILL HEAVY: 41–88 ms GPU with trees against ~25 without — ~25 000 trees within 400 m, most at their last mesh (0.5–2.6 k
  triangles). The cure is T2's density handover to the canopy term (§4.3) and §4.5's near-only foliage shadows.

## 10. T2's build plan (2026-11-27; B298 "Commit, then T2"; the three bands agreed: "Roger that, please proceed")
The far forest is the GROUND'S OWN CANOPY TERM (§4.3), no impostor (V10). What the ground already holds: under the canopy law
(B297) every texel's forest floor IS the crowns' cover — the broad-leaf litter, the needle litter and the moss shares sum to the
texel's tree canopy `c` (`vd_client::ecotone`'s canopy branch), at every rung; nothing new crosses (SL6 untouched).
- **T2a — THE CANOPY WORD.** A fifth material word a texel (client-only): `c`, the broad-leaf share of it, room for the crowns'
  mean height; built with the other four (`vd_client::substance::pack`), uploaded beside them, read by the ground's shader.
  First check: a bench paint of `c` at the stands, from the ground to 30 km.
- **T2b — THE CROWNS' BAKE.** Each variant baked ONCE from its own asset (Blender, the pack's meshes and textures; an offline
  tool beside `tree_convert.py`): its crown's coverage over view zenith (the opaque share of its silhouette's disc), its
  leaves' mean albedo (linear, coverage-weighted) and its crown's sunlit share over sun zenith (a white crown under a sun, against
  one lit everywhere) — a small table a variant (`crowns.txt` beside the meshes), folded by kind (broad-leaf, needle-leaf) by the
  law's mix where the texel names only the kind.
- **T2c — THE TERM.** In the ground's fragment: the crowns of cover `c` as a layer of independent crowns (Li–Strahler): the
  ground seen `P_v = (1 − c)^{1/μ_v}`, the crowns seen `1 − P_v`; the crowns' albedo and their sunlit share from the table at
  the view's and the sun's zenith; the ground under them sunlit by `(1 − c)^{1/μ_s}`. It writes the G-buffer's albedo (the mix),
  its directional shadow factor (the sunlit shares) and its occlusion — so the deferred light lights it as it lights the ground.
- **T2d — THE HANDOVER (§4.3).** Past `d₀` each tree is kept while its own hash stands under `w(d)`, falling to nothing at `d₁`;
  the term draws the cover the dropped trees leave (`1 − (1 − c)^{1 − w}`): the expected cover and colour continuous through the
  band. `d₀`, `d₁` by the trees' size in pixels, the band MEASURED under B27 (pairs of frames, no pop the eye sees).
- **T2e — §4.5's SHADOWS.** The foliage casts only inside `d₀`; past it the term carries the shade.
- Later: the skyline (the canopy's height on the far silhouette), R-15's server fold (what players fell), the wind (T3).
Each slice with renders at the stands (on foot, 30 m, 132 m, 3 km, 30 km) and the GPU frame.

**T2a–T2d BUILT (2026-11-27; GPU, unpaced):** the canopy word (a fifth material word: the crowns' cover and its broad-leaf
share; the check paint `VD_SURFACE_PARTS_OFF=8388608`; at 60 km the far fold's node-sized blobs — the server's node law, not
the canopy law: a rung consistency OWED); the crowns' bake (`crown_jobs.py`, `crown_bake.py` in Blender 5.2 with Cycles'
persistent data, 28 variants in ~4 min; `crown_fold.py` → `crowns.txt`: broad-leaf albedo (0.148, 0.146, 0.048), needle-leaf
(0.061, 0.090, 0.035), k_o 0.39–0.52 / 0.66–0.75, the hotspot in E); the term in the ground's fragment (no cost: 40.0 against
40.3 ms at the woodland); the density handover (the trees kept by their own draws from 0.4 of the reach to the reach, the term
the cover they leave; `VD_CANOPY_TERM=0` the control): the woodland 132 m 40.0 → 35.3 ms and no hard edge at 400 m, the beech
canopy 56.4 → 49.1 ms, the savanna on foot 45.6 → 37.3 ms; the closed core from 3 km dark under the haze (a canopy reflects
~a fifth of bare soil). OPEN: the crowns' pattern in the far field (the law's placed crowns splatted, §4.3), the tone between
the meshes (the textures' own occlusion, no canopy's) and the term (the bake's sky light), the far fold's rung consistency.

**T2f — THE LAW'S OWN CROWNS PAST THE MESHES (2026-11-27, B299 "Crown pattern next"):** the tiles out to 1.5 km (MEASURED: a
256 m tile 250–450 ms for ~1 500 trees on one worker), each tile's crowns rasterised on its worker at the trees' 2 m cells
(cover; the top crown's surface and its centre, so a crown is a shell between `2·centre − top` and `top`; its tree's keep
draw in 64ths and its species group), uploaded to a ring of 16 × 16 slots, found by the ground through the face chart's
local linear map round the eye (`crown_table`: under half a metre off over 2 km). The ground marches the view through the
shells (16 steps by the march's length, a 4-step refinement), each crown stopping the ray by its kind's baked opacity at the
point's own draw (the porous grain), shades a hit by its sphere's normal, its species' baked albedo and sky light and the
leaves' share inside a crown (the bake's overhead E over a sphere's mean cosine), and the sun through porous crowns by a
short march on the filtered shell; the pattern takes the share of the crown layer its march climbs (grazing rays keep the
term's mean) and fades to the mean over its reach's last 15 %. A tree still drawn as a mesh is skipped by the same keep
draw. The bake folded by species group too (fir, pine, beech, oak: the dry oak's brown, sparse crowns had pulled the
broad-leaf mean to olive). `VD_CROWN_PATTERN=0` the mean alone. COST (GPU): the woodland 132 m 34.0 → 40.5 ms, the savanna
40 m 40.0 → 44.8 ms. DEFECTS FOUND ON THE WAY: crowns as solid columns (a height field: cured by the shells), a march too
short for grazing rays (cured by the climbed share), square crown shadows from nearest reads (the sun march filtered).

## 11. The far forest by the fold (2026-11-27; the owner on the descent: "Now just Color for far view is not good enough, as doesn't look believable" → "Fold the law's structure")

**What the descent measured.** Each tree layer drawn alone over the same ground (`layer_means.py`): the meshes, the law's
crowns (the pattern, T2f) and the canopy's mean (T2c) now agree to 0–17 % at the core stand from 150 m (they stood 1.27–1.33
and 0.47–0.54 before the day's cures: the joint gap, the opaque equivalent, the law's crown width, the leaf-area opacity, the
sphere-weighted mean). What still reads as a disc from 1 km is TEXTURE: past the pattern's 1.5 km the mean is one smooth colour,
while a forest keeps its crowns' sunlit tops and shaded gaps visible for kilometres — at 3 km from a 150 m eye a 10 m crown is
~8 pixels wide (grazing: a fraction of a pixel tall), and the eye reads it.

**Why the law's own trees cannot simply reach farther.** MEASURED (the worker's split, the 400 m stand): a 256 m tile's
trees take 684 ms on one core (≈2 900 trees; the points' own canopy shares 62 ms, the stands 12 ms — the rest the seed shadows'
sums per point, the ground's height per tree and the raster); the core holds ~46 000 trees a km², so a 10 km reach is ~14 million
trees and ~5 core-hours of placement — and a fast flight would outrun it. The pattern's 2 m raster ring (16 × 16 tiles, 4 km)
is already its memory's sensible bound.

**The fold, in three bands (one law, one mean):**
1. **The law's own trees** (as today): the meshes near, the pattern's crowns to its reach.
2. **The law's crowns by their distributions** past the pattern, to the horizon: evaluated per pixel in the ground's shader on a
   hashed grid of the trees' level's cells — each cell a crown by the place's stems per hectare and canopy share (the canopy
   word), its size by the stand's size curve, its species by the stand's mix, its clumping by the seed shadows' scale — drawn as
   the pattern draws a crown (its sphere, the bake's light, its interior leaves); NOT the very trees of band 1 (their placement
   cannot be had there) but the same law's statistics, so its mean is the mean's by construction. Its contrast fades by the
   pixel's footprint along both axes (the grazing pixel's long axis takes several crowns), the mean alone where a crown falls
   under the pixel. A band of a few hundred metres crossfades band 1 into band 2 where crowns are 1–2 pixels.
3. **The mean** (the canopy term) as band 2's limit — orbit, and wherever band 2 is sub-pixel.

**Costs.** Band 2 is GPU only (no data, no worker): a few hashed cells a pixel; budgeted against the pattern's ~4 ms.
**The owner's word owed:** band 2 draws the law's crowns by their statistics, not the very trees of band 1 — B227's "the same
view, only coarser" holds for every statistic, not for each tree's position past ~1.5 km.

**THE OWNER'S WORD (B301 item 4, "No, the very trees only"): band 2 REFUSED.** Past the pattern the far band draws the law's VERY
trees, never their statistics. Built:
- **The far ring** (`try_trees::far_raster`): far tiles of 512 trees' cells (1 km) placed by the same law over the same points,
  each kept as an 8 m raster of its trees' crown cover and mean top, a 16 × 16 ring to 8 km; the canopy's mean reads the very
  trees' local cover there in place of the law's smooth share. Every far tile within the ring is asked (a dark band near the eye
  stood where the near ring left them unasked).
- **The placement's exact speed-ups** (the same trees, measured tile by tile: counts and cover identical): the seed shadows'
  sums precomputed per point (`Shadows::near`: the kernel's constants once, centres farther than its cut plus the cell
  diagonal pruned), the inner points' parents' intensity kept, the candidates read through a lazy three-row window in place of
  the map; a near tile 581 → 413 ms (−28 %), a far tile ~4.9 → ~3.9 s in the game (−21 %; 1.74 s alone,
  a by-hand bench of `forest::trees_in` kept outside the repo). The rest is the seed shadows' intensity (~2/3) and the deterministic exponential: the exact floor
  without moving a tree is near.
- **The pattern's own crowns to 2.5 km** (`PATTERN_REACH_M` 1 500 → 2 500, the ring 16 → 24 tiles a side): +5 ms GPU at
  400 m and 1 km (30.8 and 33.0 ms). A tile past the meshes' reach plus 256 m keeps its crowns' rasters only (its trees let go,
  ~170 MB saved on the ring) and is asked again when the meshes' reach comes within half that margin.

OPEN: the 8 km ring fills ~4 minutes after arrival (a fast flight outruns it); the green from orbit judged at a straight-down
pose; the 150 m frame (~64 ms, the meshes' inner foliage).

**The placement's second exact round (2026-11-28).** A point's seed-shadow sum decides only whether its one draw falls under
its chance; so each 4-cell group of points takes a CEILING of the sum (each shadow's kernel at its distance to the group's
centre less the group's radius, read at the floor of a step table, 10⁻⁹ and a millimetre over for the rounding), and a point's
own sum is read only where its draw falls under its chance at that ceiling (`forest::Shadows::ceilings`); the trees beneath
are read before the canopy's sum; Matérn's rule reads its neighbours lent in place (`points::CandidateSource`); a cell's area
and stands once; the lattice corners shared by four cells. The same trees (five rectangles' digests equal to HEAD's); the
bench 1.22–1.85×; in the game at the core 1 km near tiles 370 → 253 ms, far tiles 3.1 → 2.6 s, both rings in 139 s against
183 s. What remains is the exact points themselves (four integer bends a cell and Matérn's chord test against 36 neighbours,
about a third in the game) and each point's canopy share by the per-cell law (about a fifth); the "~10 times" of B301 item 4
is not reachable while every tree keeps its place — the next lever is the placement on the GPU (the integer recipe's second
target) or a cheaper point process (the trees would move once), both the owner's word.

**The far ring's levels and fade (2026-11-28).** From 15 km straight down the ring stood as a 16 km square of speckle (its 8 m
texels under a pixel, read at the finest level alone, its edge the tiles' steps): each far tile now carries its levels (the
cover's mean, the top by cover; `try_trees::FAR_MIPS`), the shader blends the two round the pixel's footprint, and the very
trees' cover fades into the law's share between 6 and 7.5 km from the eye's ground point. OPEN: a faint disc remains from 15 km
(the clumps' texture above the pixel inside, the law's smooth share outside).

## 12. T3 the wind as built (2026-11-28; B304 "Commit, then forest wind")

§4's wind is built with ONE change: the packs' `COLOR_1` weights are NOT read (each pack writes its own convention — the
Mountain Trees firs nought on the bark and a grey on the foliage, the Mountain Environment pines their foliage in blue, the
Forest pack's beeches a bark red rising with height, the dwarf pine white everywhere), so a branch bends as a cantilever from
the stem (`(3ξ² − ξ³)/2`, ξ its distance from the stem's axis over the law's crown radius, carried in the instance), one phase a
branch from its azimuth and height, at the stem's own frequency × 1.3 (Spatz et al. 2007) — one rule for every tree and every
pack bought later. The foliage cards move with their branch: a single leaf's flutter (Tadrist et al. 2018, 6–8 Hz) drawn on a
card shook the whole twig's cluster (the owner: "leaves are too fast and bad"); it waits for foliage with a pivot per leaf. The laws and their sources: `try_trees::sway_of`,
`try_trees::crown_wind`, `tree_pass.wesl`'s `sway_at`; the status file's B304 entry. The sway is computed in the vertex stage
of every pass the trees draw in (depth, G-buffer, the cascades), last frame's at last frame's clock for the motion vectors.

## 13. T4's tropical forest (2026-11-28; B305–B306)

The tropical kinds by LPJ-GUESS `global.ins` (`forest_sources.md` §10): TrBE (`TropicalEvergreen`, tolerant, 500 yr) and TrIBE
(`TropicalPioneer`, intolerant, 200 yr), the coldest season ≥ 15.5 °C their one gate; TrBR a named gap. Drawn by the owner's
SeedMesh Jungle pack: the jungle and tall trees the evergreen, the medium trees both, the small trees the pioneer (`kinds_of`);
the crowns' group 3 (the broad-leaved evergreens, with holm oak — the raster word holds two bits). The import: each FBX's slots
mapped to their Unity materials by its `.meta`, each level's tree and climbing plants joined, the Unity import scale kept,
the leaves to the measured law colour, the bake and impostors on the converted geometry (`nm/trees/glb5`).

