# The ground's relief near the eye (ruling B178 Q12): the build design — DRAFT, revision 1

2026-11-03. Documents only: no code, no build, no run. It builds the ruled choice — *"within ~50 m of the eye a finer drawn grid
displaced by the material heights (correct depth, motion, contact shadows and silhouettes), bounded to F2's half metre; no
parallax"* (`owner_decisions_2026-09-22_believability.md` B178 item 10; the surface design §6.5) — on the client as it draws
the ground today. It answers to SL10 (the shape is the server's: this is LOOK ONLY, never collision, and nothing crosses a
realm — no SL6 ask, no wire arm), F2 (half a metre), B27 (no pop the eye sees), B81 (no seam, G-SEAM blocking), B23/B38 (no
knob, no cap), B124–B127 (detail map, coarser geometry, thinning), B89/B90 and B130 (speed, the one geometry pass).
Tags: MEASURED (read from a file or a run), ARITH (computed from measured or stated numbers), ESTIMATE, UNVERIFIED.

---

## 0. THE RECOMMENDATION IN ONE PAGE

- **THE RELIEF** is a second drawing of rung 0's ground near the eye: per near rung-0 piece, a quadtree of NODES on the
  piece's OWN cell lattice subdivided by powers of two (CDLOD, Strugar 2009 — written in our own code), each node one shared
  grid mesh, a child entity of its piece, drawn with the ground's own material under a `RELIEF` define. Everything stays
  inside Bevy's material pipeline: the deferred prepass, the motion vectors and the shadow cascades come with it.
- **ITS BASE IS THE DRAWN GROUND**: per near piece a BASE MAP — the radial hit of the piece's drawn mesh (the morph target's own
  rule, `ParentMesh::radial_hit`, `crates/client/src/chunks.rs:850`) at every point of a vertex-centred lattice of an eighth of
  a cell — built by the CPU when the piece is built (and again when it is thinned). The relief's vertices read it; where the
  relief ends it IS the drawn mesh to ≤ 12 mm at the sharpest crease the 16 m law allows (ARITH, §5.2): no crack, no step.
- **ITS DISPLACEMENT** is the blended material height along the ground's detail normal, read from THE SAME HEX TAPS the colour
  reads (the piece's lattice words, the global hex ids, the rotation and shift, the tangent plane, the biplanar choice, the
  variance-kept blend), in TRUE METRES measured from each scan's own normal map (§2.1), zero-mean, and only the OCTAVES AN EYE
  CAN SEE: each octave stands while its swing stands over one render pixel, fading out between two pixels and one (the sea's
  own rule, `ladder_fade.wesl:932`). That law alone ends the relief: ~49 m on the rock face, ~30 m on the soil, ~10 m on snow
  (ESTIMATE from the MEASURED slope spreads; R0 measures it) — the ruling's "~50 m" comes out of the law; no radius set by hand.
- **RUNG 0 GIVES WAY BY THE LADDER'S OWN SINK**: inside the relief's reach rung 0 drops along its own normal by the deepest
  hollow, over the same linear ramp every rung's sink uses; never cut on the near side (the ladder's measured lesson,
  `ladder_fade.wesl:16-24`). The colour's taps read at the relief's BASE point, so colour and height agree.
- **COST** (ESTIMATE): ~110–150 k relief vertices in view at a walker on rock (74 k by the law alone, CDLOD's granularity on
  top), ~450–600 k in the whole circle; +0.3–0.8 ms GPU in the full-screen window; 14–19 MB; 10–30 ms of one worker per near
  piece built. One vertex a render pixel would be 8.3 M in view.
  POM priced from the existing cost bench at ~50–290 dependent reads a pixel — ruled out everywhere (§7).
- **WHAT THE OWNER WILL SEE**: the scans' own relief is CENTIMETRES (rock face ~18 mm RMS, ~0.1 m peak to peak, ESTIMATE §2.1) —
  real occlusion, parallax and silhouettes at 2–30 m and shadows at a low sun, far under F2's half metre. More relief than the
  scans hold is never added (a knob); rougher ground comes from rougher scans (the buy list) or the rocks (C2).
- **ORDER**: R0 the import's measurements → R1 a headless census (counts, crease bound, build times) → R2 the drawing, priced by
  a new blink bit → R3 the gates → R4 the owner's look. 11–15 working days (ESTIMATE). Four questions in §11.

## 1. What the client draws near a walker today (code-verified)

- **Rung 0 is the nearest rung**: 1 m cells at a face's centre (`crates/seed/src/ladder.rs:49`), 62-cell pieces (`:24`). On
  the 16 m ground its switch is the curve step's floor, min(214, 435) m, whole to 193 m (ARITH: `ladder_view.rs:360-366`,
  `:733-756`, `vd_terrain::artifact::switch_floor_m`, B124's two pixels); elsewhere 435 m. Every relief distance below is far
  inside rung 0's whole ring.
- **A piece is surface nets in exact integer cell space** (`crates/terrain/src/extract.rs:1-30`), vertices in 1/256 cell
  (`:45`), skirts at the edges (`chunks.rs:171`), positions f32 from an f64 origin (`chunks.rs:123`), every vertex carrying its
  detail place and slot (`terrain.rs:3097-3101`). A resident piece is rebuilt THINNED within 1/16 cell — 6.25 cm at rung 0
  (`crates/client/src/thin.rs:22`, B127).
- **The morph target is a radial hit on the coarser MESH**, not on its field (`chunks.rs:95-103`, `:545-550`): the ladder
  already reads a drawn surface by its radial. The relief reuses that rule.
- **The textured pixel**: `detail_shade` (`ladder_fade.wesl:1019`) reads the detail map's normal, the slope law's rock, the
  vertex's snow word, then `ground_layer` → `hex_plane` → `hex_tap` (`:300`, `:228`, `:197`) at `at`, the pixel's place in its
  piece's frame (`:1075`). The colour array's ALPHA holds each scan's height (`crates/surface-import/src/manifest.rs:190-195`);
  `hex_tap` reads it (`:210`) and uses only `.rgb` — the height is unread today.
- **The ground at the feet casts no shadow itself**: the rung-1 caster casts for it (`terrain.rs:347-356`, `:4651-4663`,
  `:4849-4851`), sunk under the drawn ground by the caster's sink (`ladder_fade_prepass.wesl:442`). Four cascades, 2 048²,
  the first to 3 476 / 64 = 54 m (`terrain.rs:116-118`, `:377`, `:5205-5213`; ARITH). No screen-space contact shadows are on;
  Bevy 0.20 has them (`bevy_pbr-0.20.1/src/contact_shadows.rs:37`, a camera component needing the depth prepass).
- **The window's pixel**: 2 560 × 1 440 at the render scale 0.67 (`client-render/src/measure.rs:100-103`), Bevy's default 45°
  (`lib.rs:1752`) → **0.859 mrad a render pixel** (0.575 a display pixel; the capture's 720 rows 1.15) (ARITH).
- **The frame**: 16.5 ms at the walker's stand, 10.3 M vertices drawn (B127, MEASURED); the textured ground +1.2 ms there on the
  capture's render after the 90 s settle (status 2026-11-03, MEASURED by the blink, `ground_materials.rs:41-47`).

## 2. The relief's own laws

### 2.1 The true metres (Q2)

The import normalises each height to [0, 1] of its own range, and the scans' files are ALREADY normalised by their publishers:
the raw ranges read [0.00017, 1.0], [0.0039, 0.9956], [0.0053, 0.9946] for rock, soil and snow (MEASURED, the sidecar's
`height_range`); ambientCG's own material files state a displacement scale of 1.0 (MEASURED, the asset library's
`Ground109_4K-PNG.mtlx:22`, outside git) — a placeholder. **The metres are not in the files.** They are in the NORMAL MAP:
it is baked from the same scan in true units (slope per metre over the scan's real size), and the import already measures its
slope spread per mip (`normal_mip_slope`).

**THE LAW: the height's amplitude A (metres for the normalised unit) is the one that makes the height map's gradient the
normal map's slopes** — the least-squares `A = Σ ∇h·s / Σ ∇h·∇h` over the texels, `∇h` by central differences at the texel's
real size (`real_size_m / 4096`), `s = (−n_x, n_y)/n_z` in the map's own convention, the scan's mean slope removed first. It is
measured at mips 0–4 and their spread is stated as the fit's own error; the fit's correlation is stated too (a poor one means
the two maps disagree: the scan is flagged, never tuned). The import also measures the height's mean μ (the drawn relief is
zero-mean, so the drawn mean IS the solved surface the player stands on), its decoded minimum (the deepest hollow), each mip
step's height spread σ_m (the octave table of §2.2), and BC7's decoded error in the alpha. **THE BOUND**: a scan whose measured
swing `A · max(μ, 1 − μ)` passes F2's 0.5 m is REFUSED for the relief (drawn flat, its normals only) and flagged for
replacement — its relief is landform, not surface; it is never scaled down (a cap, B23).

What the bound meets (ESTIMATE, from the MEASURED slope spreads by a band model — each mip step's slope variance one octave of
wavelength ~3 texels, height = slope × λ / 2π): rock face σ_h ≈ 18 mm, its largest octave (1.35 m texels) 15 mm; soil ≈ 16 mm;
snow ≈ 4.5 mm; peak to peak ~0.1 m, ~0.1 m, ~0.03 m — a fifth of the bound. Found on the way: the snow scan's mean normal leans
~12° (MEASURED, `normal_mean` (0.143, 0.145, 0.935)) — the import's own +Z check (surface design §6.1) must flag it.

### 2.2 What an eye can see: the octaves, the reach, the spacing (Q3)

**THE OCTAVE RULE** (one continuous rule, no step at any distance — W16, B16): octave m of a layer (the detail between mip m and
m + 1) has the swing `2√2·σ_m`; at distance d it stands with the weight `seen_m = clamp(swing_m / (θ·d) − 1, 0, 1)` — whole
from two render pixels, gone at one — the sea's own form (`ladder_fade.wesl:932`), whose floor there is a quarter pixel for
MOTION; a still relief under one pixel shows only as light, which the normal map already carries. Since the swing grows with
the mip, the weights fall from the finest octave up, and the drawn height is a positive sum of the two or three mips where
they change: `h = Σ_m (seen_m − seen_{m−1}) · (level_m − μ)`. When the coarsest octave's weight reaches nought the relief is
nought: that is its reach, by law — **rock 49 m, soil 30 m, snow 10 m** (ESTIMATE). **THE SPACING** at d is the coarsest whose
chord misses every drawn octave by under half a render pixel (`a·(2πs/λ)²/8 ≤ θd/2`), rounded down to a power of two of a
cell and never coarser than one cell (rung 0's own lattice):

| d (m) | render pixel | finest octave drawn (rock) | spacing (rock) | node lattice |
|---|---|---|---|---|
| 1.7 (at the feet) | 1.5 mm | 21 mm texels | 1.5 cm | 1/128 cell |
| 5 | 4.3 mm | 84 mm | 6.5 cm | 1/16 |
| 10 | 8.6 mm | 0.34 m | 25 cm | 1/4 |
| 20 | 17 mm | 0.68 m | 60 cm | 1/2 |
| 30–49 | 26–42 mm | 1.35 m | ~1 m | 1 |

(ESTIMATE: §2.1's band model on the MEASURED spreads; the soil within 15 % to 10 m, coarser past it.) No relief detail is
finer than a render pixel at any distance: the finest node lattice is five render pixels at the feet, and at 40 m a one-cell
triangle still stands ~1.2 px tall at the 2.4° grazing angle — no micro-triangles.

### 2.3 Counts and memory (ESTIMATE, rock everywhere — the worst case)

The ideal grid holds 204 k vertices in the whole circle; on power-of-two lattices 296 k, ~74 k in view (a quarter of the
circle); CDLOD's node granularity and morph regions ×1.5–2 (ESTIMATE) → **~110–150 k in view, ~450–600 k in the circle**. For
scale: one vertex a render pixel would be 33 M in the circle, 8.3 M in view; the display pixel instead of the render pixel 904 k
in the circle (Q3); a quarter pixel 8.5 M. Memory: per near piece a base map of 513² samples (16-bit height + a byte of
sheets and dry margin, 0.8 MB) and a column grid (65² corners × point and radial, f32, 0.1 MB); 16 slots → **14–19 MB**.

## 3. Where the finer grid comes from

**(a) An eye-centred clipmap** (nested rings around the eye replacing the ladder within the reach). No surface the GPU can
evaluate is the drawn ground: the 16 m curve is evaluable, but rung 0's facets miss it by up to the curve step's 0.197 m
(`ladder_view.rs:360-366`, ARITH: 4.6 px at 49 m), and on a body without the fine level rung 0 is the recipe's noise. So the
base must be resampled from the drawn mesh anyway. The rings straddle pieces and faces, so every vertex must find its piece's
mesh and every PIXEL its piece's detail slot and place (the interpolated slot of a triangle across two pieces is garbage); the
rings either follow the eye (the relief swims) or re-anchor (the whole patch resamples at once — a risk under B27). Counts as
(b2). Not recommended.

**(b1) Refining the drawn triangles** (each near rung-0 triangle drawn again as a refinement pattern, its vertices barycentric
on the parent — Boubekeur & Schlick 2008's adaptive patterns, or Dupuy's concurrent binary trees, HPG 2020/2024). The base is
exact by construction and the fragment unchanged, but the per-edge levels must agree across pieces and faces from
frame-dependent floats (one flipped level is a T-junction whose displaced vertex opens a centimetre crack), the patterns for
eight levels run to ~3 M triangles of index data, the thinned triangles span several cells, and the draw lives outside Bevy's
material pipeline (custom phase items for the deferred, motion and shadow passes). Not recommended.

**(b2) Relief nodes on the ground's own lattice — RECOMMENDED.** Per near piece a CDLOD quadtree over a 64-cell root at the
piece's cell 0; every node lattice dyadic in cells (2⁻ᵏ cell, k ≥ 0) — so within a face every piece places the same points,
and across a face edge (whose cells align on both faces, `extract.rs:20-27`) dyadic fractions of a cell are symmetric under the
edge's reversal and both faces place the same points too; the 62-cell piece is closed by a second clip distance on its square
(cell 62 is a grid line at every relief level). Exactness at the edge comes from the base map (§5.2); crack-freedom between
levels from CDLOD's morph (an odd vertex slides onto its even neighbour by its OWN distance, so at a level's end the finer
node IS the coarser one, and both sides of any seam morph alike). Nodes never straddle a piece, so a node carries its piece's
detail slot and transform: the fragment stage is today's. A node is ONE shared grid of 32 × 32 quads (a packing constant;
an index order per handedness of a face's cell frame — UNVERIFIED whether the six differ — so back-face culling holds), a
child of its piece (as the sea sheet rides, `terrain.rs:4858`), its `MeshTag` the index of a 16-byte node record (origin
cells, lattice level, base-map slot, detail slot); a fixed pool of children rewritten each frame, so selection spawns nothing
and Bevy batches them into a few draws.
- *Per frame*: the selection over 9–16 pieces (~0.1–0.3 ms of the main thread with Bevy's per-entity costs, ESTIMATE) and
  ~16–32 KB of records. *Per eye move*: a base map for each piece entering the reach plus one piece (a new one every ~44 s at a
  walk; 9–16 at a login, under its loading screen). *GPU*: §9.

**(c) Mesh shaders**: present in wgpu 30 (`EXPERIMENTAL_MESH_SHADER`, `wgpu-types-30.0.1/src/features.rs:1302`; Metal's task
and mesh stages, `wgpu-hal-30.0.1/src/metal/device.rs:1540-1560`) but experimental, with no path through Bevy 0.20's
materials — every pass re-built by hand. They would only amplify (b2)'s nodes on the GPU, which needs no amplification at
~150 k vertices. Not needed.

## 4. The relief's vertex and its pixel

**The vertex** (`ladder_fade.wesl` and `ladder_fade_prepass.wesl` under `RELIEF`, step for step, mirrored in a Tier-A
`vd_client::relief` for the tests and the motion truth gate):
1. The node's grid point → the lattice point (x, y) in the piece's cells, after CDLOD's morph by its own distance.
2. **The base**: H (metres along the radial over the piece's reference radius) bilinear from the base map's four samples
   (`textureLoad`; exact at the k/8 points); the column's point C and unit radial r̂ bilinear from the column grid (built in f64 by
   `vd_seed::bend::direction`, `bend.rs:251`; the sphere's sagitta inside a cell is 2·10⁻⁸ m) → `B = C + r̂·H`, piece-local.
3. **The words rung 0 reads there**: the detail place `(x + 1)·256` quanta (linear in cells, as each rung-0 vertex carries it), the
   piece's slot, the detail map's normal n and river share at that place (`textureSampleLevel` in the vertex stage), the rock by
   the slope law, the snow by `snow_over(H, r̂·pole)`, the soil the rest — `detail_shade`'s own formulas.
4. **The height**: `h = Σ_kinds share · A_k · Σ_m w_m · (level_m − μ_k)` with `w_m = seen_m − seen_{m−1}` (§2.2), read through
   the colour's own taps — `hex_plane`'s lattice math shared by both paths, the colour by `textureSampleGrad`, the height by
   `textureSampleLevel` of the alpha. The blend between kinds is the colour's blend (today linear by share; when the surface
   design's coverage-kept height blend, §6.3 item 4, lands, the visible kind's height — one function for both).
5. Weighed by `(1 − river share)`, by the dry margin (§5.4) and by the sheet byte (§5.3); `P = B + n·h`.
6. Out: the position at P; `world_tangent = (place, slot, snow word)` as rung 0's (`ladder_fade.wesl:1290`); **the base B as a new
   varying**; the geometric normal (the shadow's normal bias) = n bent by the relief's own slope at the same taps and mips (the
   normal array read beside the alpha); the clip distances `R_eff − d` and the piece's square.

**The pixel**: `detail_shade` unchanged except that under `RELIEF` it reads its taps at the varying B and takes its mip from
`dpdx/dpdy(B)` (`:1075` reads the drawn place). The texture is fastened to the base, as a mapped displacement is: read at the
displaced P, its plane coordinates would slide by `h·tan` of the normal's lean off the projection's axis (~3 cm), and the colour
would no longer stand on its own height. The light is evaluated at P (the depth, the shadow, the contact shadows).
**The normals are KEPT**: the shading normal stays the normal map's surface gradient on the detail normal — by §2.1's law it IS the
height's gradient, so geometry, shading and shadow agree; the drawn mesh's own facets (coarser than the map) are never used to
shade.

## 5. The hand-over, the seams, the special columns

### 5.1 Rung 0 gives way — the ladder's own sink

Rung 0 gets a real fade-in band — the relief's — in its band-table row (today `FADE_ALWAYS_IN`, `ladder_view.rs:88`):
`in_lo = R_eff/2`, `sink_end = R_eff`. Under a `RELIEF_SINK` key its vertices drop along their OWN NORMAL (not the radial,
`ladder_fade.wesl:1235`) by S, the deepest hollow over the loaded layers (§2.1), with the ladder's linear ramp. Along the
normal because a radial drop hides nothing on a steep face; along it any orientation is covered. The ramp covers every hollow:
inside R/2 the hollow is at most S, and past it only the coarsest octave remains, weighed `R/d − 1 ≤ 2(1 − d/R)` (ARITH: the
weight is convex, under the ramp's chord). The probe's material takes the same sink; the sea's material does not (§6).

### 5.2 The relief's edge

At R_eff every octave weighs nought: the relief is its base. There the law's spacing is half a cell or more, so every relief
vertex IS a base sample — a radial hit on the drawn mesh — and between samples it differs from rung 0's facets only within an
eighth of a cell of a crease: `≤ Δslope · (1/8 cell)/4`, 12 mm at the 16 m law's sharpest bend (0.394 m⁻¹ over a metre,
`ladder_view.rs:360-366`), 0.29 render px at 49 m (ARITH); typical ground under a millimetre (ESTIMATE). Each base map states its
worst deviation along the reach's ring (R1). Just inside the edge the relief stands over rung 0 by at least its own hollow, and
reverse-Z depth separates millimetres at 49 m, so no depth fight shows; the cut is the clip distance, where both coincide.

### 5.3 Seams, multi-sheet columns, thinning, readiness

- **Piece and face seams**: the same dyadic points (§3 b2); the base at a seam point is a vertex-centred sample on both sides — the
  same radial hit, because each piece's `ParentMesh` holds every crossing of its box, owned or not (`chunks.rs:545-550`); the
  taps are global (`ground_lattice.rs:214`); the detail normal there interpolates the same two columns from each map's halo
  (UNVERIFIED across a face edge — G-SEAM measures it). A cube corner (three faces, the extractor's prism) is a gate stand.
- **A column the radial meets more than once** (a cave's mouth or an overhang the recipe holds; later an edit) carries no relief
  (nought over one node spacing around it) and its rung-0 vertices no sink: there the relief is its base, on rung 0's top sheet,
  and the lower sheets stay rung 0's. A height base cannot carry a second sheet; this is its stated limit.
- **The thinning's swap** (B127) moves the drawn ground by ≤ 1/16 cell; the job that thins a piece rebuilds its base map from the
  thinned mesh, and both swap in one frame — the relief moves exactly as the ground does today, no more.
- **READINESS**: the relief needs every piece in its reach whole, settled (no arrival ramp, no stand-in, no open quarter —
  `ladder_fade.wesl:433-482`) and holding a base map. Otherwise the reach SLIDES, at the ladder's own slew (a quarter of its length
  a second, `ladder_view.rs:457`), to the largest disc that is ready, and the octave rule reads the pixel scaled by `R_law/R_eff`
  so the relief fades to nothing there — continuously. A fast flight pulls rung 0's ring in (F9) and R_eff with it; at a hull's
  speed the relief is gone, as it should be.

### 5.4 Water

The base map's dry margin is the column's height over its water's level (the sea's datum or the water map's lake level, which the
client holds with the fine tiles): the relief weighs nought under a water's level and rises to whole over one swing above it. No
bump crosses a water's surface, no hollow dips under it, and the sea sheet's shore vertices — on the ground's own lattice (W18) —
keep their place. A narrower river's share (the detail map's fourth word) weighs it out. The sea's material keeps no relief sink:
the water never drops near the eye. Under the opaque water (B109) nothing changes.

## 6. Shadows, motion, the far edge, the probe

- **Shadows**: the relief CASTS (rung 0 does not; its rung-1 caster stays ~1 m under the drawn ground on the 16 m ground, the
  caster's sink, so it never shades the relief from inside). The shadow prepass runs the same vertex rule. The first cascade's
  texel is ~4 cm (ESTIMATE: 2 048² over the 54 m slice), so the relief's own shadows show where they are longer than that — a low
  sun; the shadow's normal bias reads the bent geometric normal (§4 item 6), so a bump's flank does not shade itself (R3 checks).
- **Contact shadows** (Q4): Bevy 0.20's screen-space march over the depth prepass sees the displaced depth, so the relief's
  centimetre shadows at a high sun and every contact (feet, later grass and rocks) come with one camera component.
- **Motion**: the previous place is the lattice point's base carried by the realm's step (`step_point`, `ladder_fade.wesl:1355`)
  plus the displacement at LAST frame's distance — evaluated again only where the eye's step could move it by the least motion
  drawn (the sea's rule, `:939`), else this frame's; at a walk the difference is ~0.05 mm (ESTIMATE).
- **The far edge and the bands**: the relief's own far edge is its clip distance at R_eff; rung 0's fade-out band (193–235 m on the
  16 m ground) is untouched and always outside it; no relief stands in any rung's band.
- **The probe**: a relief kind in `vd_client_harness::probe`, its twin drawn with the same rule, so the picture census, G-SEAM and
  the motion truth gate attribute the relief's pixels.

## 7. POM's price, for the record

Bevy 0.20's parallax (`bevy_pbr-0.20.1/src/render/parallax_mapping.wesl:40-138`) marches up to `max_parallax_layer_count` layers
of a depth map read at mip 0 (`:11`) and returns a texture coordinate only (`:138`): no depth, so no contact shadow, no motion
vector of the relief, no silhouette, no correct occlusion of anything standing on the ground. On our ground each step must read the
BLENDED height — 3 hex taps × 1–2 planes × 1–3 kinds — so 16 layers are ~50–290 dependent reads a pixel over the near
~30–45 % of a walker's screen; at the cost bench's MEASURED 0.09–0.19 ms a read on the capture's render that is ~2–20 ms
(ESTIMATE) against the relief's ~0.3–0.8 ms; with a depth offset written by the fragment the GPU's hidden-surface removal is
lost for the ground (the discard alone cost +5 ms at 600 m, MEASURED 2026-11-03). Beyond the reach the same law answers for POM
as for geometry: the swing is under a pixel, so a parallax shift there is sub-pixel too. **POM serves at no distance**; the
normal map carries the sub-pixel relief's light everywhere. The price is read on R2's stands by the existing bench
(`VD_SURFACE_BENCH=k`, k = POM's reads), with no POM code.

## 8. The bench first, then the gates

- **R0 — the import (offline)**: per layer A with its spread and correlation, μ, the decoded minimum, the octave table σ_m, BC7's
  alpha error, the half-metre check — for the three M1 layers and all sixteen picks (which picks carry relief worth drawing),
  written into the sidecar beside `normal_mip_slope`.
- **R1 — a headless census** (no drawing change) at the stands: the pieces in reach, nodes and vertices in view, in the circle and
  in cascade 0; each base map's build time and worst deviation on the reach's ring (§5.2); the selection's main-thread time.
- **R2 — the drawing, priced by THE BLINK**: a new bit 256 of `VD_SURFACE_PARTS_OFF` blinks the relief alone (its nodes hidden and
  rung 0's relief sink off for four seconds, on for four, by the band table's clock, as bit 128 blinks the whole textured path,
  `ladder_fade.wesl:1070`). Readings after the ~90 s settle (the thinning drifts the pass for about a minute after a login), the
  deferred prepass ("the ground pass") and the shadow passes folded on the eight-second period, a run with no blink for the fold's
  own bias (+0.1–0.4 ms, MEASURED); on the capture's render and in the full-screen window. **Stands**: the walker's stand; a walker
  on a rock slope at a 5°, 12° and 18° sun; a piece corner, a cube edge and a cube corner; a sea and a lake shore; the 600 m and
  3.2 km stands as controls that must read nought; a scripted walk at 1.4 and 6 m/s; a hull lifting off the walker's stand.
- **R3 — the gates**: THE EYE'S RULE (B27) on the walk and on still pairs — the node switches, the octave fades, the reach's slide,
  a thinning swap under the relief, the lift-off; **G-SEAM (blocking, B81)** at the relief's edge (the probe, the relief's pixels
  against rung 0's across the cut) and at the corner, edge and cube-corner stands; THE MOTION TRUTH GATE (T1) on the relief's
  pixels; THE PICTURE CENSUS (no hole, no rung-0 pixel inside R/2, no relief past R_eff); G-SHADE-NEST across the relief's band at
  the three low suns (the near ground's mean with and without the relief, in the display picture: its self-shadowing must not paint
  a ring that moves with the eye); no acne from 5° to 60°; no relief pixel under a water's level; THE PRICE to the owner (B167:
  performance a gate). HR5 on `vd_client::relief` on the owner's word (B74). The walker's frozen references change: B71's pairs.
- **R4 — the owner's look** in the window: relief on and off at the walker's stand, the rock slope at a low sun, a walk.

## 9. The estimate

| Part | ESTIMATE |
|---|---|
| R0 the import's measurements and the bound | 1 day |
| The base maps and column grids (CPU, on the builders' pool), the 16-slot pool and its upload | 2–3 days |
| `vd_client::relief`: the node selection, the octave and spacing law, the reach and its slide, with tests | 2–3 days |
| The shader path (both files, the shared tap math, the base varying), rung 0's normal sink, the band rows, the probe twin | 3–4 days |
| R1–R3 and their fixes | 3–4 days |
| **Total** | **11–15 working days** |

GPU (ESTIMATE): ~110–150 k relief vertices in the deferred prepass and ~200–300 k in cascade 0, each ~10–20 reads → **+0.3–0.8 ms
in the full-screen window**; the pixel cost unchanged (the relief replaces rung 0's visible pixels one for one; the sunk rung 0 is
dropped by the GPU's hidden-surface removal). Contact shadows, if ruled, +0.3–1.0 ms (ESTIMATE, UNVERIFIED on the M4). CPU: 10–30 ms
of one worker per base map (263 k radial hits, ESTIMATE); ~0.1–0.3 ms a frame on the main thread. Memory 14–19 MB.

## 10. Registered (interims and stated limits)

- **The snow word is the vertex's 0/1** (B75's first look): where the snow line crosses the reach, the relief's soft snow edge
  and rung 0's differ within a cell. Cured when the season layer is per pixel (surface design §6.3 item 9) — one function for both.
- **The relief is centimetres** by the scans' own metres. A look that still reads flat is cured by the picks (rougher scans,
  the buy list) and by the rocks (C2), never by scaling.
- **A height base carries one sheet** (§5.3): caves, overhangs and later edits draw without relief until a volume-aware relief.
- **The far ground's mean at a low sun**: if G-SHADE-NEST shows the relief's self-shadowing moving the near mean past the eye's
  rule, the far ground needs the relief's statistical shadowing (a horizon term from the height map) — designed only then.
- A landed hull's flat pad may show the relief's swing through it (look only, within F2). Grass (C1) and rocks (C2) stand on the
  relief by the same height function, so neither floats nor sinks.

## 11. THE OWNER'S QUESTIONS

**Q1 — Where the finer grid comes from.** (a) an eye-centred clipmap replacing the ladder near the eye; (b1) the drawn triangles
refined in place; **(b2) relief nodes on each near piece's own cell lattice, their base the drawn mesh by the ladder's own radial
hit, inside Bevy's material pipeline — RECOMMENDED** (§3); (c) mesh shaders.

**Q2 — The true metres.** **(a) Each scan's amplitude measured from its own normal map (the height's gradient made the normals'
slopes), zero-mean; a scan whose swing passes the half metre refused for the relief and flagged — RECOMMENDED** (§2.1); (b) the
publishers' stated scales (absent or a placeholder 1.0); (c) the swing scaled down to the half metre (a cap, B23).

**Q3 — How far the relief reaches.** **(a) Each octave while its swing stands over one RENDER pixel, fading from two (the sea's
form): rock 49 m, soil 30 m, snow 10 m, ~110–150 k vertices in view — RECOMMENDED**; (b) the DISPLAY pixel the reconstruction
rebuilds: 73 m on rock, ~3× the vertices; (c) a quarter pixel (the sea's motion floor): ~195 m, ~28× the vertices; (d) a fixed
50 m (a knob). All ESTIMATE until R0 measures the octave tables.

**Q4 — Contact shadows.** **(a) Bevy 0.20's screen-space contact shadows switched on with the relief and priced on R2's bench — the
ruling names contact shadows, and the shadow map's ~4 cm texel shows centimetre relief only at a low sun — RECOMMENDED**; (b) left
to THE LIGHT's own design (the surface design §11, LI), the relief shadowed by the shadow map alone until then.
