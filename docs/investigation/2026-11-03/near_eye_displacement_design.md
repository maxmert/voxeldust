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

## 12. R0 — MEASURED (2026-11-04)

`vd-surface-import --relief-only` (`vd_surface_import::relief`; its tests: a sine's metres, a flipped axis seen, the bound) over
the nineteen layers of `ground_materials.json` (≈ 21 s a layer, no arrays written). The fit is §2.1's law solved weighted by
`n_z²` (the residual multiplied through by `n_z`, so a near-flat normal does not blow it up), with the scan's lean removed and
each axis fitted alone: no map is in another convention (both axes agree in sign everywhere).

**§2.1's rule REFUTED and replaced.** On most rock scans the fit RISES with the mip (basalt 0.045 → 0.098 m from mip 0 to 7,
sandstone 0.027 → 0.096, shale 0.017 → 0.074, gravel 0.004 → 0.098) while the correlation at mip 0 is low (0.19–0.57): the
finest height carries detail the normal map does not share, which pulls a least squares low, so the mean of mips 0–4 is
biased. **THE AMPLITUDE IS THE FIT WHERE THE TWO MAPS AGREE BEST** (the mip of the highest correlation, 0.57–0.99), its error
the half-range of the fits at that mip and its two neighbours (1–13 %, gravel 30 %).

| Layer (scan, real size) | A (m) | at mip, r | swing (m) | reach (m) by §2.2's rule, θ = 0.859 mrad | coarsest seen octave |
|---|---|---|---|---|---|
| basalt (dark_rock, 2.4 m) | 0.089 | 4, 0.72 | 0.062 | 16.1 | mip 8 (0.15 m) |
| granite (rock_boulder_dry, 1.8 m) | 0.036 | 2, 0.90 | 0.018 | 10.4 | mip 9 (0.23 m) |
| sandstone (cliff_side, 1.8 m) | 0.078 | 5, 0.57 | 0.042 | 19.5 | mip 10 (0.46 m) |
| limestone (marble_cliff_05, 20 m) | 0.442 | 2, 0.85 | 0.293 | 77.9 | mip 8 (1.25 m) |
| shale (dark_rock_02, 2 m) | 0.067 | 5, 0.68 | 0.036 | 13.1 | mip 8 (0.13 m) |
| weathered rock face (rock_face_03, 2.7 m) | 0.101 | 4, 0.68 | 0.058 | 22.9 | mip 11 (1.35 m) |
| soil young (Ground109, 2.8 m) | 0.049 | 5, 0.86 | 0.035 | 6.7 | mip 7 (0.09 m) |
| soil (dirt_aerial_02, 20 m) | 0.227 | 2, 0.91 | 0.121 | 43.8 | mip 8 (1.25 m) |
| soil developed (brown_mud_dry, 1.3 m) | 0.047 | 2, 0.79 | 0.024 | 12.6 | mip 9 (0.16 m) |
| soil weathered (red_dirt_mud_01, 1.5 m) | 0.028 | 2, 0.94 | 0.021 | 3.4 | mip 10 (0.38 m) |
| gravel (gray_rocks, 1.8 m) | 0.076 | 6, 0.62 | 0.039 | 20.6 | mip 7 (0.06 m) |
| alluvium (brown_mud_02, 1.3 m) | 0.046 | 2, 0.73 | 0.029 | 8.9 | mip 8 (0.08 m) |
| sand (aerial_beach_01, 30 m) | 0.234 | 2, 0.99 | 0.123 | 49.0 | mip 5 (0.23 m) |
| salt (mud_cracked_dry_03, 1.5 m) | 0.028 | 4, 0.73 | 0.018 | 7.0 | mip 6 (0.02 m) |
| snow (snow_02, 2 m) | 0.061 | 1, 0.87 | 0.034 | 11.1 | mip 8 (0.13 m) |
| regolith (moon_01, 3.1 m) | 0.078 | 0, 0.96 | 0.040 | 21.8 | mip 10 (0.78 m) |
| macro_rock (rocky_terrain, 90 m) | 2.53 | 4, 0.82 | 1.62 REFUSED | — | — |
| macro_soil (dirt_aerial_03, 25 m) | 0.385 | 1, 0.89 | 0.228 | — | — |
| macro_snow (snow_field_aerial, 80 m) | 1.16 | 1, 0.97 | 0.86 REFUSED | — | — |

(The swing on the decoded height; the reach the farthest distance any octave's swing `2√2·A·σ_m` stands over one render pixel —
a reading for R1, the client computes its own.) **Every ground material passes F2** (2–12 cm; limestone 29 cm); the two large
second-scale scans would not, and carry no relief (they are luminance ratios, B182). **The reach is SHORTER than §2.2's
estimate**: 10–23 m on the rocks (the rock face 23 m, not 49 m), 3–44 m on the soils, 49 m on sand, 78 m on limestone — so
fewer relief vertices than §2.3 counts. NEXT R1, the census, on these tables.

### 12.1 R0 revised — THE CONFIRMED HEIGHT (2026-11-04)

R1's first census showed one amplitude per layer is still wrong: gravel's finest octaves at the coarse fit asked a 3.9 mm grid
(8.4 M vertices), because its normals confirm only 0.004 m of its height at mip 0 against 0.076 m at mip 6. **Each octave is
now scaled by its own mip's fit** — `H = A_0·h_0 + Σ_{m≥1} (A_m − A_{m−1})·up(h_m)`, bilinear (wrapping) upsampling, exactly
`A·h` were every fit equal — and that height, normalised to its range, is what the colour array's alpha will hold (unread today);
its range is the layer's metres. Its own fit over its range reads 0.9–1.1 at mips 3–8 on most scans and 0.55–0.98 at the finest
(the fine octaves drawn conservatively, never taller than the normals confirm). The fit's gradient is now the FOURTH-ORDER central
difference (a four-texel wave reads 0.85 of its slope, the second-order one read 0.64 — near-Nyquist detail had inflated every
fit). The table above stands for the method's history; the confirmed numbers (range, swing, reach at θ 0.859 mrad):

| layer | range (m) | swing (m) | reach (m) |
|---|---|---|---|
| basalt | 0.080 | 0.056 | 14.4 |
| granite | 0.038 | 0.019 | 11.1 |
| sandstone | 0.079 | 0.044 | 22.0 |
| limestone | 0.444 | 0.293 | 81.3 |
| shale | 0.062 | 0.034 | 12.5 |
| weathered rock face | 0.100 | 0.058 | 23.3 |
| soil young | 0.038 | 0.025 | 6.7 |
| soil (20 m) | 0.160 | 0.082 | 21.8 |
| soil developed | 0.039 | 0.020 | 10.2 |
| soil weathered | 0.023 | 0.017 | 2.5 |
| gravel | 0.053 | 0.030 | 18.5 |
| alluvium | 0.048 | 0.031 | 9.7 |
| sand (30 m) | 0.226 | 0.119 | 55.0 |
| salt | 0.021 | 0.014 | 5.8 |
| snow | 0.055 | 0.031 | 10.0 |
| regolith | 0.080 | 0.041 | 22.9 |

## 13. R1 — THE CENSUS, MEASURED AT THE WALKER'S STAND (2026-11-04)

`chunk_bench --relief-census relief.json` on a recording of the walker's login (`VD_RECORD_ARTIFACT`, 220 MB): the client's own
descent, the DRAWN rung-0 pieces (`geometry_with`) of the sixteen columns within the farthest reach and their neighbours, the
relief's base mesh (`vd_client::relief::BaseMesh`: the drawn triangles without skirts, bucketed by the vertices' cells) and the
base map (the radial hit at every point of an eighth-cell lattice, 497²); the eye 4.23 m over its ground.

- **THE BASE IS THE DRAWN GROUND'S OUTERMOST CROSSING, READ ACROSS THE PIECE'S NEIGHBOURS.** The morph's `ParentMesh` is NOT the
  drawn ground (its own doc: "never a drawn mesh": it holds the neighbours' halo edges). On the drawn ground 0–48 % of a piece's
  samples meet it MORE THAN ONCE: a HIDDEN CAVE FLOOR — the recipe's caves are sealed per box (`sealed_hollows`), so a cave whose
  roof lies in the next radial key keeps its floor drawn under the ground ("errs only toward drawing … hidden"); both crossings
  face the sky, 30–100 m apart. Today's ground has no overhang, so the ground the eye sees is the outermost crossing. A piece's
  last cells past its last vertex are covered by the NEIGHBOUR's triangles, so the base reads the eight neighbours too (without
  them ~1 % of a piece missed and fell onto a hidden floor). REGISTERED beside the relief: the hidden floors are drawn work no
  eye sees (up to 48 % of a piece's footprint here) — the `sealed_hollows` interim's own cost, its cure the hollow's reach to
  the open air (DEFERRED, the speed step).
- **THE BASE HOLDS THE DRAWN GROUND**: between samples the median deviation 0.00–0.04 mm, the 99.9th percentile 0.5–2.5 mm (the
  design's bound 12 mm, §5.2); 18 isolated squares of ~4 M off by metres, each one sample whose ray slips through a hairline at a
  piece seam (the skirts hide it on screen) onto a hidden floor — R2's builder reads such a sample again from a ray a hair aside.
- **TIMES**: a piece's base mesh 0.2–0.5 ms, its base map 22–63 ms on one core (with the neighbours' meshes), against §9's 10–30 ms.
- **THE NODES** (`vd_client::relief::select`, CDLOD on the piece's lattice; per material as if the whole ground were it), in the
  whole circle around the eye: granite 50 k, soil young 29 k, snow 63 k, soil developed 101 k, alluvium 133 k, regolith 133 k,
  soil 158 k, rock face 172 k, shale 176 k, basalt 254 k, salt 150 k, sandstone 456 k, limestone 1.41 M, gravel 1.63 M, sand
  2.03 M; a view holds about a quarter. The finest level at the feet 7 (7.8 mm) for gravel and sand, 4–6 elsewhere; no node asked
  past the deepest level. The heavy three are the long-reach scans (limestone and sand, 20–30 m scans whose large swing stands
  over a pixel far out) and gravel (its fine octaves still sharp after the confirmation).
NEXT R2: the drawing, priced by its own blink bit (bit 1024; 256 is the haze's).

## 14. R2a — THE RELIEF DRAWN (2026-11-04, first slice; the owner: "shadows should be casted")

BUILT (`vd_client::relief` the law, the base mesh and map; `vd_client_render::relief` the drawing; `ladder_fade.wesl` and
`ladder_fade_prepass.wesl` the `RELIEF` path):
- **The data**: the import writes the CONFIRMED height into the colour array's alpha (§12.1) and each layer's relief into the
  sidecar (`built20/`); the client reads it (and, CURED on the way, the sidecar's contrast curves, which it had read from inside
  the material and so never — B182's last-shown mip and B183's haze cut ran on no curve); four words a layer in the lattice
  header (metres, mean, refused, twelve octave spreads).
- **The base**: every rung-0 piece's drawn triangles bucketed on its worker (`ChunkReady::base`); a column's base map built on
  the relief's own thread from its and its eight neighbours' meshes — the outermost crossing (R1's hidden cave floors), a second
  ray a hair aside where the first fell through a seam's crack (MEASURED at the walker: no sample missed, none off by over a
  centimetre, 99.9 % within 2.5 mm; 80–170 ms a column).
- **The drawing**: one storage buffer (header, node records, sixteen slots of column grid and base map); each frame the nodes of
  every ready column inside the drawn reach (the law's, pulled in to the nearest column not ready); a pool of node entities, the
  shared 33² grid, their own bounds (`NoAutoAabb`), placed like their reference piece. The vertex: the base at the lattice
  point, lifted along the detail normal by the rock's and the cover's confirmed heights (their shares as the fragment reads
  them), each octave weighed by the law; a node's odd border points the mean of their even neighbours. Rung 0 sinks along its
  normal by the deepest hollow inside half the reach, nought at it — its motion carries the sink (without it a still eye
  smeared).
- **ONE PIXEL, BOTH PASSES**: the render pixel is the CPU's (the main camera's field over the render grid's rows) in the header;
  the picture and the shadow pass lift a point alike, the relief's block word for word in both shaders (`detail.rs`' test, the
  dependencies line by line the picture shader's own). THE RELIEF CASTS.
- **MEASURED at the walker**: 172 nodes, five columns, the reach 26 m, the deepest hollow 5.8 cm; the displacement ±1–2 cm (the
  height painted, switch 8192); within one login the blink's two phases differ and the same phase reads 0.18 levels.

FOUND AND CURED on the way: a still eye placed no new node (the placement's still test counted the lane's changes alone — the
relief's count joins it); the engine's own bounds from the node mesh's indices culled the nodes (`NoAutoAabb`); the hair-aside
ray read 2 mm aside on every slope (now only a centimetre farther out counts).

REGISTERED (R2b and after): the snow word on the relief nought (the vertex's word is per vertex, design §10); no slew of the
drawn reach (a column landing moves it at once); the motion of a point carries no change of its own lift between frames; the
pixel the CPU reads is the camera's at its viewport and the render scale, one value for the window; the price (the blink's
bit 1024 now works) and the gates R3 not yet run; a low-sun picture owed; the hidden cave floors (R1) unchanged.

### 14.1 Priced and lit (2026-11-04)

The relief +0.22 ms at the walker on the capture's render (58 nodes that login; the blink, bit 1024); Q4's contact shadows +0.37
ms (Bevy 0.20's, the engine's march at its defaults; 3.7 % of the pixels darker by over 8 levels along ledges) — ON BY DEFAULT
(B186). The eye's height for the selection is read over the ground the eye stands on (a column's own reference radius stood tens
of metres off it: no node at two stands). No stand holds a low sun near the feet; the low-sun pair is owed.

## 15. THE TEXTURES' OWN SHADOW (ruling B187, 2026-11-04)

MEASURED first (§14.1 corrected; B187): with the three cures (each slot's lattice words where Rust writes them, the base maps
asked again when their pieces change, rung 0's sink in the shadow pass) the relief CASTS, but its centimetres show nothing — 0.18
against 0.17 levels at the walker (the star 74° up), 0.08 against 0.05 on a sunlit plain with the star 12° up and to the side;
its shadows are finer than the shadow map's texel and the engine's contact march. §14.1's "3.7 % along ledges" was one band
beside the capture's ruler ball. The owner: "Height-map self-shadows".

**The law.** A ground pixel sees the star over its own textures' height field — Tatarchuk's parallax self-shadow ("Practical
Parallax Occlusion Mapping with Approximate Soft Shadows", ShaderX5, 2006) — the field the relief reads (R0's confirmed height,
the BC7 alpha, `A·(H − μ)` metres a layer), each material by its share, so the shadow belongs to the same surface the normals
light and the relief lifts. For the star at elevation `e` over the ground's own normal and its direction `d` laid on the ground:
- the march runs along `d` out to `L = (R − h₀) / tan e`, past which no point of the field can rise over the ray (`R` the field's
  highest rise, `Σ s A (1 − μ)·√3` — the hex blend keeps the variance, `√Σw²` ≥ 1/√3);
- in `SELF_SHADOW_STEPS` steps a constant ratio apart, from the pixel's footprint to `L`, each height read at the mip whose texel
  is its step's spacing (the pixel's own height at the pixel's mip), so a grain shadows its neighbour and a ridge the ground
  beyond it — MEASURED with equal steps first: eight of 1.7 cm at the 12° stand read the soil at a mip too smooth to rise 12°,
  no shadow anywhere;
- the visible share of the star's disc over a step at distance `x` with the field `Δ` over the ray is `½ − (Δ/x)/α` (`α` the
  disc's angular diameter, `vd_client::laws::sun_disk_angle_rad`, the light's own) — the pixel's light the least of them;
- nought marched where the longest shadow the field can throw is under one render pixel at the pixel's distance (`(R − h₀)/tan e
  < θ·d`): the law's own reach, metres at a high star, tens of metres at a low one.

**Where it enters the light.** The direct light alone (never the sky's): the engine's `directional_shadow_factor`, which the
lighting multiplies into the star's shadow. Under the one geometry pass (T3) the factor rides the G-buffer: the vendored
`deferred/functions.wesl` carries it in the byte upstream gives the clearcoat (the game draws no clearcoat; a `VOXELDUST PATCH`,
PATCH.md). The star's direction is the band table's sun row (B109) turned into the piece's frame; its disc rides the relief
buffer's header word `w` (written every frame, relief or none). No new data crosses anything.

**MEASURED (B188)**: grain shadows only where the star grazes the ground under ~8°; +2.39 ms at the 12° stand and +2.89 ms at
the walker, where nothing shows. **THE FOURTH BOUND, by the field's own slope**: the import records each mip's steepest slope of
the confirmed height (the one a 255th of the texels pass, `vd_surface_import::relief::STEEP_SHARE`), and the march runs only where
the pixel's materials, at every mip from its own up, can rise over the star (`Σ s · steep · √3 ≥ tan e`). With it the new library
takes each scan's mean tilt off its normals (the honeycomb, B188).

**The price, bounded three ways**: the law's reach above; the major plane alone in the march (the second is read only in the
projection's 3° band, where the shadow takes the major's); `SELF_SHADOW_STEPS` set by pictures — the smallest count whose
picture matches twice its count within the same-phase noise (as B126 chose the air's eight steps). §7's estimate (16 layers,
~2–20 ms) is the ceiling this stays far under; the price is read on the walker's and the 12° stands inside one login.

**Benches**: switch 32768 blinks the self-shadow (four seconds out, four in), switch 65536 paints the factor as a grey.
**Gates**: the pair at the 12° stand (agent 20) and the walker; no shadow from a texture onto a pixel the star does not reach by
its normal (the march ends at the engine's own `N·L`); the eye's rule on a walk (the step's mip follows the march, never a
pixel-size switch).
