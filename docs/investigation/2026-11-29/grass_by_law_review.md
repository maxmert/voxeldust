# Grass by law — adversarial review of the design (revision 1) and its sources (2026-11-29)

Read-only review of `grass_by_law_design.md` and `grass_sources.md` (beside this file). Read against: CLAUDE.md's hard rules and
standing laws; the rulings B23, B27, B38, B178 (Q6) with the surface design it rules (`docs/investigation/2026-11-02/
surface_design.md` §7), B220, B227, B233, B234, B286, B298, B301–B302, B305, B309, B310; V4 and V10
(`owner_decisions_2026-09-07_voxels.md`); the code: `crates/client/src/ecotone.rs`, `crates/client/src/substance.rs`,
`crates/client-render/src/try_trees.rs`, `tree_pass.rs`, `tree_pass.wesl`, `ladder_fade.wesl`, `terrain.rs`,
`crates/terrain/src/fine/points.rs`, `crates/terrain/src/forest.rs`, `crates/bins/examples/bloom_bench.rs`; the pack probe
`scratchpad/grass_probe/measure.tsv` the design cites. Line numbers are the working tree's on 2026-11-29 (`ecotone.rs` and
`try_trees.rs` were being edited during the review; an untracked `try_grass.rs` appeared — see B14).

Each finding: BLOCKING (answer before the step it names), SHOULD (fix in the design), NOTE.

## A. The owner's rules

**A1 — BLOCKING — B178 Q6 is ruled as the surface design §7, and the design departs from it without saying so.** B178 item 5:
"art clumps and blades instanced at their own detail levels, placed by hash per piece; `bevy_grass`'s machinery ported (MIT)".
Its §7 (ruled "as recommended") names that machinery: no stored instances, compute culling and append, each instance's level
by its own DITHER IN A BAND, density thinned in a FIXED RANK ORDER, a far material carrying the grass colour, the bend per
instance, and HASHED ALPHA TESTING (Wyman & McGuire 2017) because alpha-to-coverage needs MSAA. The design cites B178 Q6 only as
"grass as art clumps" and builds on the tree pass: CPU workers, a binary cutoff (`tree_pass.wesl:46`, `:258`), levels and keeps
decided on the CPU at each regroup (`try_trees.rs:1744`, `:1967–1984`). Fix: adopt §7's items, or put the departure to the
owner as a question with both prices.

**A2 — BLOCKING — B227 / V10 / B298: the far ground is not the clumps' fold.** Rule 4 says "the ground's texture IS the clumps'
fold". It is not. The ground draws the grass kind as a CC0 meadow scan at Lawn_Grass's canopy colour (`client/src/substance.rs:83–91`,
`[0.060, 0.081, 0.028]`). The clumps are a different asset. V10 asks for the far band to be "the CANOPY FOLD … drawn as a
textured surface". The trees' far term is baked from the packs' own meshes at five view and sun zeniths (`try_trees.rs:86–87`)
and read with the view's gap (`ladder_fade.wesl:3255`). Grass has no such term. Numbers: at the reference view (45°, 720 rows,
`geometry.rs:1160–1162`) a clump is `869·h/d` px tall, so a 0.5 m clump is 14 px at 30 m, 9 px at 50 m and 3 px at 145 m. The
band replaces clearly resolved objects with a flat scan. Fix: bake the clump field (colour, cover by view and sun zenith, as
`crown_bake.py` does) into a grass term the ground draws past the band. Give Q1 these pixel sizes beside B309's precedent (the
very trees to 3 px), which would mean ~300 k clumps out to 145 m at λ 4.6 m⁻².

**A3 — BLOCKING — B27 / B298: rule 4's handover formula is wrong, and it only holds straight down.** If the clumps are kept
with chance `k`, they cover `1 − (1 − f)^k`. For the mean to stay `f`, the texture must then draw `1 − (1 − f)^(1 − k)`, not
`f·(1 − k)`. That is the trees' own law (`try_trees.rs:88–91`; `ladder_fade.wesl:3231`). With the design's formula a pixel at
f 0.8 and k 0.5 shows 0.73 grass instead of 0.80: a darker ring in mid-band. Separately, `f` and `a_v` are nadir quantities. A
walker's eye at 1.7 m sees the ground 30 m away at μ ≈ 0.06. There the clumps' gap along the view is about
`(1 − f)^(A(θ)/a_v)`, nearly zero, while the flat texture still shows `1 − f` soil. Fix: use the Boolean formula, plus a view-
and sun-dependent gap in the grass term (from A2's bake), as the trees use Li & Strahler's. Measure the band under B27 from a
walker's eye and from 30 m.

**A4 — SHOULD — B23 / B38: knobs and invented constants.**
- (a) `c ≈ 1.5·U_h` is the mean of Dupont's 1.4 [S] and Finnigan's 1.6 [2]. Use Dupont's [S] values as read (2.0 U_h at his
  lowest wind).
- (b) The eddy spacing "3.5–4·h" is [2] and contradicts Dupont [S] (2.0 h at 1 m/s, 4.4–8.7 h at 3.8 m/s). It also
  over-determines the wave: Py [S] has the honami at `f ≈ f₀`, so `λ = c/f₀` follows and no spacing should be set separately.
- (c) Q3's "their mean" of wheat and alfalfa is an invented constant, and "measure from the owner's look" is a knob turned
  toward a look (B38 item 4). A named calibration is one measured body (B227's precedent).
- (d) §4.2's "h under ~0.4 m" switch between packs is a threshold with no law. It draws a contour line where the look changes
  (B233), and "the variant nearest in its own height" already makes that choice.
- (e) No amplitude law is given. Py's stiffness and modal mass [S] give a deflection under drag, as T3 does for the trees.
  Without it the lean becomes a number tuned by eye.

**A5 — SHOULD — [2]/[N] values used as if read.**
- The green season law's 4 °C base is Rauschkolb et al. 2025, marked "[2], an abstract … to be read at source"
  (`bloom_bench.rs:7–10`, `:50–52`). §1 presents it as an existing law.
- The 22.8 °C C3/C4 crossover is marked [A] but rests on three [N] constants (sources §3). Mark it [N]-derived until they are
  read.
- The Finnigan and Kaimal values are covered in A4.

**A6 — SHOULD — B233: the boundaries between kinds follow the 8 km lattice, not the ground.**
- (a) The open ground's life form is BIOME1 at each NODE's row air (`ecotone.rs:1014–1036`), blended by the four nodes' weights
  (`:1714`). The canopy `c` and the green `g` read the place's own air; the form does not. So G3's grass/heath boundary and the
  alpine belt follow the 8 km bilinear field rather than contours.
- (b) The green season law is computed "per 8 km land node" at the node's annual mean with no lapse (`bloom_bench.rs` header).
  The straw/green line would follow nodes.
- (c) §4.3's "f read once a cell" with no interpolation gives 16 m steps (B292 already saw the 16 m grid as straight bands).
- Fix: decide the form and the season at each place's own air and bucket (as `forest_at` does), and interpolate f between cell
  corners.

**A7 — SHOULD — V10, rule 3 and the cards.** `measure.tsv` shows that `grass_meadow_0x_cross_N` and `grass_meadow_0x_N` are
SEPARATE prefabs, each with its own LOD0 and LOD1 (`grass_meadow_01_cross_3`: 28 → 7 triangles). The `_N` single cards are flat
vertical planes (one size 0.000). Three consequences:
- "`_cross` farther (the pack's own levels)" is a change of variant by distance. That breaks rule 3 and is a pop.
- The trees' code refused the pack's crossed card under V10 (`try_trees.rs:1966`).
- A flat vertical card has zero nadir cover, so §3.2's `λ = −ln(1 − f)/a_v` is infinite for it.
- Fix: use each prefab's own LOD0/LOD1; mix the prefabs by hash at every distance; keep flat cards out of the Boolean density
  (or state the view zenith their cover is taken at). V10 was stated for trees: ask the owner whether it covers grass cards.

**A8 — SHOULD — B302 / B220: the colour basis.** Lawn_Grass GDS91 is a whole-lawn reflectance, and it is darker than a leaf
(PROSPECT's broad leaf 0.075/0.110/0.037 against 0.060/0.081/0.028). Used as the blades' albedo, the 3-D clumps add their own
shadows on top of shading the spectrum already holds, so the near grass reads darker than the far. B302's precedent for meshes'
foliage is a LEAF spectrum with transmittance by band. Fix: give the blades a measured grass leaf (or PROSPECT at a grass's
parameters) with transmittance, and take the far colour from A2's bake.

**A9 — NOTE — B234.** Half the Meadow pack is flowers (cornflower, poppy, chamomile, knapweed, chicory, goldenrod, sunroot in
`measure.tsv`). Check that the `M_grass_meadow_01/02` atlases hold no flower heads before G0: a painted flower is a flower drawn
without a law.

**A10 — NOTE — B310, C4 and CO₂.**
- B310 registered the dwarf pines as T4's rest ("need a shrub layer"). G3 takes them up; say so.
- C3/C4 decides nothing visible until a C4 asset exists (Q2). When it does, the C4 boundary must be a share (Winslow's
  "mixed", read at each place's own air), not a line.
- "The body's own CO₂" is today Earth's named interim (`terrain/src/substance.rs` `AIR_CO2_SHARE` 386 ppm, D-TERRAIN-15): at the surface
  that is ~39 Pa, not the 35 Pa in the example.

## B. Technical

**B1 — BLOCKING — the ground shader cannot do rule 4's per-pixel handover with today's texel words.** The material planes hold:
(a) the cover's precomputed mean law colour and the exposure; (b) the rock; (c) the cover's textured kind's share and kinds;
(d) the second kinds; (e) the canopy word, with all four channels used (`ladder_fade.wesl:613–626`, `:1543–1546`). None holds a
grass share:
- `plant` sums every life form AND the litter (`client/src/substance.rs:703`).
- Only the two strongest cover kinds are textured (`:783–789`); a third kind's grass is only a colour inside the mean.
- The share actually drawn is `forms[Grass]·to_plants·(1 − wet)`, less the beach (`:744`). So the clumps must follow that
  composite (soil-limited, the wet share turned to moss, the beach), not the raw `Forms[Grass]`.
- Fix: a client-built texel word holding the grass share (its colour known, so the shader can move `Δ·(grass − soil)` out of the
  mean colour), with the clumps reading the same composite. Nothing crosses (SL6 untouched).

**B2 — BLOCKING — the keep test cannot be exact on the CPU, and the ground cannot see clumps that are missing.**
- The trees set keep and level per tree at each regroup, every 4 m of the eye's travel (`try_trees.rs:1744`, `:1967–1984`). The
  shader's `dropped` is per pixel, per frame (`ladder_fade.wesl:3207`).
- The trees' band is 240 m wide (`try_trees.rs:92`), so 4 m is 1.7 % of it. A grass band tens of metres wide lags 10–20 %, and
  thousands of clumps toggle together at each regroup: a stepping ring (B27).
- A tile still on the workers leaves the near texture at `1 − (1 − f)^0 = 0`, i.e. bare soil until its clumps arrive.
- A 3 px cull, if reused, is a drop the ground does not know about.
- Fix: run the keep test and the level per instance on the GPU (the instance's hash against the band uniform, the same curve as
  the ground; a dithered fade per clump, §7's "dither in a band"). Give the ground a tile-residency word so it draws the full
  grass term where no clumps are held, as the crown pattern fades "wherever a tile is not here yet" (`ladder_fade.wesl:3236–3240`).
  Allow no drop other than k(d).

**B3 — SHOULD — §3.2 applies the Boolean law to Matérn points.**
- Matérn keeps `(1 − e^(−4))/s² = 0.982/s²` points, so the chance must be `λ·s²/0.982` (`points.rs:7–8`; the trees correct for
  it at `forest.rs:777`).
- The chance can pass one (the trees accept that "the draw saturates", `forest.rs:706`). For grass that is an unstated cap at
  high f: at f 0.9, a_v 0.19 m² and s 0.3 m the chance is 1.1.
- The Boolean coverage law holds for Poisson germs. With a hard core comparable to the clump radius (s 0.25–0.3 m against radii
  0.15–0.5 m), the clumps cover more than `1 − e^(−λa)`.
- Fix: grass is client-only and needs no exact sphere chords. Inhomogeneous Poisson germs from an integer cell hash, thinned
  (Lewis & Shedler), give the law exactly. Measure the realised nadir cover against f in G0.

**B4 — SHOULD — the placement cost.**
- B301's sample of the tree workers: Matérn's gathering (exact integer directions, 128-bit chords) is 69 % of a tile; a near
  256 m tile at 2 m cells takes 253 ms (status file, B301 entries).
- At s 0.25–0.3 m grass holds 44–64× the candidates per square metre. A 50 m reach (7 850 m²) is ~0.5 M candidates, about 0.5 s
  of one worker before the Field is read.
- The workers are half the cores and shared with the trees (`try_trees.rs:1732`).
- The ladder has no sub-metre rung (`ladder.rs:49`, rung 0 = 1 m). State the grass level's `n_l` and check its 31-bit room
  (`points.rs`, `Level::new`).
- Each `Field` starts with cold caches (`ecotone.rs:620–652`, all per-instance maps). Share one Field per worker job.

**B5 — SHOULD — the CPU cost per batch.** B309 measured 33 442 batches for 28 770 trees at 234 ms of CPU (`try_trees.rs:2308–
2309`), about 7 µs a batch. Grass batched as the trees are (16 m sub-tile × variant × level × part, `:2296–2318`) at a 50 m reach
with ~6 variants and 2 levels gives ~500 batches, about 3.5 ms of CPU. Every regroup also rebuilds each batch's buffer
(`tree_pass.rs:643–656`). Fix: the per-instance GPU keep and level of B2 (batches become tile × variant, rebuilt only when a tile
changes), or §7's compute append.

**B6 — SHOULD — the GPU's fragment cost and flicker.**
- The tree pass draws foliage once, with the discard in the G-buffer; depth-first was measured not to pay for trees
  (`tree_pass.rs:69–76`).
- Grass at grazing views stacks many alpha layers over the lower screen. On a tile-based GPU a discard defeats hidden-surface
  removal (on the ground: +9.4 against +4.4 ms, `tree_pass.wesl:8–9`).
- A binary 0.5 cutoff under the 0.67 reconstruction flickers thin blades (B27). The ruled answer is hashed alpha (§7).
- Fix: G0 benches direct against depth-first for grass and hashed alpha, and runs the B27 eye gate on a still stand and a walk.
  It also renders at several heights for straight edges (B233).

**B7 — SHOULD — the shadow cascades.**
- The first cascade ends at 3 500 m / 64 ≈ 55 m (`terrain.rs:116–118`). Clumps beyond ~55 m (less the engine's blend) neither
  cast nor receive clump shadows: a brightness ring inside the clump field.
- Past the band the texture has no grass shading term (only B187's grazing self-shadow), so the field's mutual shading drops at
  the handover.
- §4.4's reason is garbled: the first cascade's texel is ~5 cm, so a 0.5 m shadow spans ~10 texels.
- Fix: use T1b's slice rule (cast wherever the receivers read) or bound the reach by the first cascade; take the sun-dependent
  gap from A2's bake.

**B8 — SHOULD — the height law's input and domain.**
- The inversion `L = −2·ln(1 − f)` agrees with Cai's own definition (`terrain/src/substance.rs:918–922`: with k ½ the gap from above is
  `1 − fAPAR`).
- It must read the OPEN ground's own green `g_open` (`ecotone.rs:1144`), not `Forms[Grass] = Σw·(1 − c)·g_open` (`:1714`), which
  folds in the crowns and the node blend. At c 0.5 and g_open 0.6 that is 0.40 m against 0.75 m.
- JULES's domain is L_b 1–4 (sources §1), so f 0.2 (L 0.45) and f 0.9 (L 4.6) lie outside it. State it as Klein's domain was
  stated (`forest.rs:7–8`).
- An even-canopy height sits badly with Boolean (patchy) clumps: in TRIFFID's terms the cover is `ν·(1 − e^(−kL))`.
- Scaling a clump uniformly to `h` changes its `a_v` by the scale squared, so λ must read the scaled `a_v` (or the clump is
  stretched vertically only, as the trees' `stretch` does).
- One `h` per place gives one variant per place (B215 item 3, repetition); a NAMED scatter (T9) is needed.

**B9 — SHOULD — how the season reaches the drawing.**
- §4.3 rebuilds a tile only when its cells' words change, but the season moves all the time (B155). The clumps' colour must come
  from the shader: a green window per instance and the season uniform, with the same function per texel on the ground (a word
  pair a texel).
- The ground's grass colour is baked into material (a)'s mean on the CPU, so a straw tint needs B1's word.
- A new straw kind does not fit: the 32 kind slots are full (17 materials + 7 forms + 8 extras, `KIND_VEC4S == 8` asserted at
  `detail.rs:663`). Tint the grass kind instead.

**B10 — SHOULD — the travelling gust (G2).**
- The pass carries one `wind` per batch (`tree_pass.wesl:27–28`, `try_trees.rs:1127` `tile_wind`) and places vertices in f32
  relative to the eye (`tree_pass.wesl:175`). A phase `k·(x·d) − ωt` taken from eye-relative `x` slides with the eye.
- With a wind per tile, each tile has its own `c`, so the phase gap between neighbours grows with time: a straight seam in the
  motion along 16 m tile edges.
- Fix: one gust field (d, c, λ = c/f₀) per region; each batch's anchor phase computed on the CPU in f64 (mod 2π); the local term
  from the foot in the batch's frame; the amplitude from A4e.

**B11 — SHOULD — fields the clumps must share with the ground.**
- The snow is decided per pixel in the shader (B279's slope sunlight, B281's deposit word). Clumps placed without it poke
  through the snow.
- The bare rock placed by the soil rank (`ecotone.rs:1541` `placed`) is a bilinear share of 16 m cells. Clumps that read it as
  binary per cell draw a 16 m staircase.
- `canopy_parts` reads the finest book held (`ecotone.rs:918–960`), so f changes when a 16 m tile arrives and rule 3 is not
  literally true.
- Fix: clumps only on ground where the 16 m level is held, with the full grass term elsewhere (B2's residency word).

**B12 — NOTE — the Forms layout is usable.**
- In canopy mode (KINDS = 12), `forms[3]` holds the open grass share; `[5]` and `[6]` are zero (forest forms map to Grass,
  `ecotone.rs:1031`); `[7]`/`[8]` carry the canopy as litter; `[10]`/`[11]` hold the species group and the trunk space.
- Because the forest nodes' gaps count as Grass, clumps would stand between beech trunks. That contradicts §3.1 ("under trees …
  only by law") and Q4; the design must decide.

**B13 — NOTE — the instance budget.** 60 k clumps × 60–186 triangles is 4–11 M triangles plus the shadow pass, which is within
reach. The tree instance has one free float (`stretch.w`, `try_trees.rs:2325`); grass needs its own layout (keep draw, green
window, phase).

**B14 — NOTE — the bench code in the tree already departs from the design.** The untracked `crates/client-render/src/
try_grass.rs` and the new `Field::open_at` (`ecotone.rs:894–914`, which answers B12's missing per-point accessor) differ from
the design in four ways:
- the count is by LEAF AREA (`(1 − c)·share·L` over each variant's one-sided leaf area, a Poisson draw per 1 m cell), not
  §3.2's nadir cover over Matérn points;
- the Field is read on a 4 m lattice;
- level 1 starts at a fixed 15 m, with regroups every 2 m;
- f₀ is Susko's 1.37 Hz [S-f], not Q3's recommendation.
The leaf-area count makes the cover from above `1 − e^(−L·a_v/A_leaf)`, which equals Cai's `g` only if a clump's `a_v/A_leaf`
is ½. Revise the design to the law actually meant before G0's renders are judged.

## Verdict

- **Answer before G0 starts** (each changes G0's code): A1 (the machinery), A3 with B2 (the handover's law, and the keep test on
  the GPU with tile residency), A7 (flat cards and the `_cross` swap), B3 with B14 (which density law and which points), and B8
  (which green and which domain the height reads).
- **Answer before G0's renders go to the owner:** A2 and B1 (the grass term as the clumps' fold, and its texel word), B6 (hashed
  alpha and the B27 flicker gate) and B7 (the reach against the first cascade).
- **The rest at their phases:** G1 takes A5 (the 4 °C base), A6b and B9; G2 takes A4a–e and B10; G3 takes A6a and A10. A8, A9 and
  B11 go into the G0 import and placement.
