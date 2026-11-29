# Grass and ground vegetation by law — design (Step 3's last part, ruling B310; REVISION 2, 2026-11-29)

Answers B310 ("Move on to grass and vegetation"). Bound by: B178 Q6 (THE RULED MACHINERY: "art clumps and blades instanced at
their own detail levels, placed by hash per piece; `bevy_grass`'s machinery ported (MIT)" — the surface design §7 as recommended),
B227 (every rung the same view, only coarser), B233 (no seam or straight line at any rung), B23/B38 (no caps or knobs), B27 (no pop
the eye sees), B246/B71 (renders decide), B298/B309 (the trees' bands; the very objects to 3 px), B302 (mesh foliage by a measured
leaf with transmittance), V4/V10, B234 (flowers out), B286, SL6/SL10. Sources `grass_sources.md`; the review of revision 1
`grass_by_law_review.md` (7 blocking, 14 should, 6 notes) — §9 answers each; the G0 try's numbers in §1.

## 1. What exists, and what the first try measured
- Walter's two layers (`client::ecotone::Field`; `open_at` now reads a point's canopy `c`, open green `g` and open forms' shares);
  the texel's drawn grass share `forms[Grass]·to_plants·(1 − wet)` less the beach (`client::substance`, the ground's own composite).
- The green season law (B234's bench), the plants' law colours, the trees' pass and their far term (the crowns' bake at five view
  and sun zeniths, read with Li & Strahler's gap; the Boolean handover `1 − (1 − f)^(1−k)`).
- The owner's packs, measured (`grass_probe/measure.tsv`; one-sided leaf area and nadir cover baked from each mesh and cut-out,
  `nm/grass/glb1/grass.txt`): the 3-D clumps — Meadow `grass_meadow_01/02_detailed` (110–186 tris, 0.54–1.63 m, leaf 0.19–0.70 m²),
  `grass_meadow_03_1…4` (49–81 tris, 0.40–1.48 m), Mountain `grass_01_*`, `grass_02_{a,b,c}_*` (0.20–0.34 m), `grass_03_*` (0.48–0.93
  m); their nadir cover is 0.1–0.3 of their leaf area (erect blades). The `_cross` and single-card prefabs are pictures of a tuft
  on one or two planes (zero nadir cover). The atlases hold seed heads, no flower heads (A9 checked on the renders).
- **THE FIRST TRY (G0a, the trees' pass, CPU placement; a measurement, retired by §4):** the savanna stand (agent 711's place) at
  the law reads ~12 clumps m⁻² of 0.6 m grass, 100 k clumps in a 40 m reach, a tile placed in 1–77 ms. The renders show what the
  review predicted: the clumps end in a hard line at the reach (no fold), the near grass reads darker than the far ground (the
  lawn spectrum on 3-D blades), the far ground reads nearly bare at grazing views (a nadir share drawn flat).

## 2. The rules
1. **Grass is look** (V4): client-only from fields both hosts hold; no identity, collision or crossing (SL6 none).
2. **One field**: the clumps follow the ground's own drawn grass share — the same composite, per point, interpolated between
   the 16 m cells' corners as the ground is (no 16 m staircase, B233); the life form and the season at each place's own air and
   bucket (never a node's), as `forest_at` reads the forest's chance.
3. **No stored instances**: every clump a function of its piece's integer face coordinates and its index (§7's port), never of
   the rung, the tiles held or the eye; only the drawing thins by distance.
4. **The fold** (B227, A2–A3): past the clumps the ground draws THE GRASS TERM — the clump field's own bake (colour and gap by view
   and sun zenith, as the crowns' bake) read with the view's gap; within the band the texture draws `1 − (1 − f_v)^(1 − k)` of it
   and the clumps are kept with the chance `k(d)` by their FIXED RANK (the same curve on the GPU for both, per pixel and per
   instance); where no clumps are held (a piece not yet placed, the 16 m level not held) the ground draws the whole term.
5. **No cap or knob**; each interim named and registered.

## 3. The laws
- **3.1 Where**: the drawn grass share of §2.2 (soil-limited, the wet share's mosses, the beach out); under trees only by Q4.
- **3.2 How much — the leaf area.** Cai's green `g` (the open ground's own, `g_open`) stands for the leaf area index
  `L = −2·ln(1 − g)` (its `k` ½). The clumps place THAT leaf area: inhomogeneous Poisson germs from an integer cell hash (Lewis &
  Shedler thinning) with intensity `(1 − c)·share·L / Ā`, `Ā` the eligible variants' mean leaf area at their drawn scale — the law
  exactly, no hard core, no saturation (B3). The gap at every view and sun angle is then the blades' own (their measured nadir cover
  0.1–0.3 of their leaf area: erect blades, as real grass canopies are); G0 measures the realised cover against `g` at nadir and at
  the reference view (B14).
- **3.3 How tall**: JULES's grass allometry `h = 0.5·L^(2/3)` m (Clark et al. 2011, Table 7 [S], a NAMED Earth model calibration;
  its domain L 1–4 stated, outside it extrapolated and marked) on `g_open`; each clump a variant within one octave of `h` (√2
  either side, else the nearest — a NAMED INTERIM until a grass height spread is read, B8) scaled to `h` exactly; no switch
  between packs by height (A4d).
- **3.4 The colour**: the blades by a measured grass LEAF with transmittance by band (B302's rule; PROSPECT-5 at a grass leaf's
  parameters or a measured grass leaf, read before G0b), the dormant by a measured straw spectrum (G1); the far colour by the bake.
- **3.5 The season** (G1): the green window per place from the green season law at its own air and bucket (its 4 °C base read at
  source first, A5), the clumps and the ground's grass term both tinted from the shader by the season uniform (B9: no new kind).
- **3.6 C3/C4** (later): a share by Collatz's month rule at each place's air (Winslow's "mixed"), the crossover [N]-derived until
  its constants are read; it decides nothing visible until a C4 asset exists (Q5).
- **3.7 The wind** (G2): ONE calibration body — alfalfa, read at source: Py et al. 2006 (f₀ 1.05 Hz at h 0.69 m, modal mass 4.6 g,
  stiffness 0.17 N/m) and Dupont et al. 2010 (the honami's phase speed 1.4 U_h, 2.0 U_h at his lowest wind; λ = c/f₀ follows, no
  eddy spacing set). The lean from Py's stiffness and mass under the blades' drag (T3's form). One gust field per region with its
  phase anchored in f64 (B10). The canopy wind by FAO-56's grass profile (d = ⅔h, z₀ = 0.123h; Allen et al. 1998 [M], read first).
- **3.8 Other ground plants** (G3): tundra dwarf shrubs by CAVM's subzones (Walker et al. 2005's table read first); the alpine
  dwarf pines (B310); the forest floor's herbs by Q4; desert, scrub, dunes and flowers OUT (no asset or no law).

## 4. The machinery — `bevy_grass`'s, ported (B178 Q6)
Per frame on the GPU: each grass piece near the eye (16 m, its integer face coordinates) a compute dispatch draws its germs by
hash, reads the grass texel word (§5) bilinearly, thins by the law, culls against the view, picks each instance's level by its own
dither in a band and its keep by its fixed rank against the band's `k(d)`, and appends to the variants' indirect draws; the bend
stored per instance (exact motion vectors); hashed alpha testing (Wyman & McGuire 2017) under the reconstruction (no MSAA); the
first cascade casts and receives by T1b's slice rule; past the band the ground's grass term. The details and the price follow the
port study (§8). The 3-D clumps only (Q1).

## 5. The data the ground and the clumps share (client-built, nothing crosses)
A grass texel word in the detail map: the drawn grass share, `g_open` (the height and density), the green window (G1), and the
piece's residency bit (B1, B2) — so the ground knows the clumps' share and where they are missing.

## 6. Phases (each ends in renders at the same poses, before and after; walker, 8 m and 20 m eyes; savanna, a temperate grassland)
- **G0b** — the ported machinery with the leaf law, the residency word and the Boolean handover; the grass term's bake; the blades'
  measured leaf colour; renders and the cost (direct against depth-first; hashed alpha; B27's gate on a still stand and a walk).
- **G1** the season; **G2** the honami; **G3** the tundra and alpine shrubs, the floor's herbs.

## 7. Questions for the owner
- **Q1 — the grass cards (V10).** The packs' `_cross` and single-card prefabs are pictures of a tuft on one or two planes.
  Recommended: draw only the 3-D clumps (Meadow `_detailed`, `grass_meadow_03`, Mountain `grass_01–03`); the cards stay out.
- **Q2 — the reach and its price.** A 0.5 m clump is 14 px at 30 m, 9 px at 50 m and 3 px at 145 m (the reference view). B309
  drew the very trees to 3 px. Recommended: to 3 px, as the trees, priced at G0b (~300 k clumps at the savanna's density); the
  fold beyond.
- **Q3 — the wind's calibration.** No wild grass is measured. Recommended: alfalfa (Py 2006 + Dupont 2010, read at source: one
  body, every number its own).
- **Q4 — herbs under the trees.** No law places them by held fields. Recommended: none under the crowns until a law is read (the
  floor's litter and moss stand); the open gaps between trees keep their grass by the open-ground law.
- **Q5 — a tropical (C4) grass.** None owned. Recommended: the Meadow pack's tall grasses draw every grass for now (named interim),
  a savanna grass bought when you choose.

## 8. The port's price (the study of `bevy_grass` 0.20.6's source, MIT, commit 6e93deb; nothing built or run)
- **What it is**: GPU generation of its OWN Bézier blades (no vertex buffer; opaque, NO alpha test, no hashed alpha anywhere), on
  flat XZ fields over a height map; per-candidate PCG hash of chunk and cell, a progressive blue-noise rank kept where
  `rank < keep`, a dithered per-blade level switch in a 4 m band, the bend packed per instance with last frame's step (exact motion
  vectors), indirect draws per view, the nearest level into cascade 0. Its far material is a colour ramp at a measured ×0.5 of its
  example meadow (no light model); its wind a 0–1 strength over a scrolled noise texture (no law). **Arbitrary mesh clumps are a
  declared non-goal** (`docs/roadmap.md`), the clump-mesh proposal declined.
- **(a) The ruled port for the owner's art clumps**: ~12–18 working days (compute passes 3–4, clump drawing with hashed alpha 2–3,
  the sphere's inputs 3–5, the far term 2–3, motion/shadows/the eye gates 2–3); risks: a non-mesh deferred item is skipped by Bevy
  0.20.1 unless queued in `AlphaMask3dDeferred`; alpha-cut cards cost more than its opaque blades on this GPU; planet-scale
  precision and chart seams; per-clump pops between the pack's levels.
- **(b) Its pieces in our own tree pass**: the clumps placed on the CPU per 16 m tile as G0a does (1–77 ms a tile, cached), the
  instances stored per tile × variant; ITS useful pieces moved in — each clump's fixed rank and level dither tested per instance in
  the vertex stage against the band's curve every frame (no regroup, no ring), hashed alpha in the pass, the bend's previous step;
  plus the same grass texel word, grass term and leaf colour as (a): ~8–10 working days. Amends B178 Q6 (stored instances in place
  of GPU generation).

## 9. The review's findings answered
| Finding | Answer |
|---|---|
| A1 machinery | §4: ported as ruled; the G0a try retired as a measurement |
| A2 the fold | §2.4: the grass term baked from the clumps (colour, gap by view and sun) past the band; Q2 gives the pixel sizes |
| A3 handover | §2.4: `1 − (1 − f_v)^(1−k)` with the view's gap; measured under B27 from a walker's eye and from 30 m |
| A4 knobs | §3.7: one body (alfalfa) read at source, no mean, no eddy spacing, the lean from stiffness and drag; §3.3 no height switch |
| A5 [2]/[N] | §3.5 the 4 °C base read first; §3.6 the crossover marked [N]-derived |
| A6 lattice | §2.2: form and season at each place's own air and bucket; the share interpolated between corners |
| A7 cards | §4 and Q1: the 3-D clumps only, each prefab's own levels, mixed by hash at every distance |
| A8 colour | §3.4: a measured grass leaf with transmittance (B302's rule); far colour from the bake |
| A9 flowers | checked: seed heads only |
| A10 | §3.6 a share; §3.8 the dwarf pines in G3; the CO₂ is the 386 ppm interim (~39 Pa at the surface) |
| B1 texel word | §5 |
| B2 keep on the GPU | §4 and §5 (fixed rank against `k(d)` per instance; the residency bit) |
| B3/B14 density | §3.2: Poisson germs by integer hash placing the leaf area; the cover realised measured |
| B4/B5 cost | §4: placement and batching on the GPU |
| B6 fragments | §6 G0b's bench (direct vs depth-first, hashed alpha, B27's gate) |
| B7 shadows | §4: T1b's slice rule; the bake's sun gap past the band |
| B8 height | §3.3: `g_open`, JULES's domain stated, the octave interim named |
| B9 season | §3.5: from the shader, a tint |
| B10 gust | §3.7 |
| B11 shared fields | §2.2 and §5: the snow and the placed rock read as the ground does; clumps only where the 16 m level is held |
| B12/B13 | Q4; an own instance layout in the port |
